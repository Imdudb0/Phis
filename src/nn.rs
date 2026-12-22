//! Briques apprises communes à ℋ_Θ et Π_Θ : MLP à deux couches et attention
//! multi-têtes à adjoint explicite.

use std::ops::Range;
use std::rc::Rc;

use crate::mat::{Mat, Real, dot};
use crate::tape::{Tape, Var};
use crate::theta::{Mha, Mlp};

/// GELU(x·W1 + b1)·W2 + b2
pub fn mlp(t: &Tape, p: &Mlp<Var>, x: Var) -> Var {
    t.affine(t.gelu(t.affine(x, p.w1, p.b1)), p.w2, p.b2)
}

/// Biais de score d'une tête : b_{i−j} + λ_G·1[x_i = x_j] + λ_1·1[|i−j| = 1].
#[derive(Clone, Copy, Debug)]
pub struct HeadBias {
    /// (2n−1) × 1 ; l'écart i − j est à l'indice i − j + n − 1.
    pub offsets: Var,
    pub lambda_g: Var,
    pub lambda_1: Var,
}

/// Clés visibles et biais des scores.
#[derive(Clone, Debug)]
pub enum Scope {
    /// Toutes les clés.
    Full,
    /// Clés j ≤ i.
    Causal,
    /// Auto-attention de ℋ_Θ sur la trace, un biais par tête.
    Relational { trace: Rc<[u8]>, heads: Vec<HeadBias> },
}

/// MHA(x, c, c) = [softmax(scores_h)·(c·W_V)_h]_h · W_O
pub fn mha(t: &Tape, p: &Mha<Var>, x: Var, context: Var, n_heads: usize, scope: Scope) -> Var {
    let q = t.matmul(x, p.q);
    let k = t.matmul(context, p.k);
    let v = t.matmul(context, p.v);
    t.matmul(attend(t, q, k, v, n_heads, scope), p.o)
}

/// Sorties de têtes concaténées (n_q × d_v). Les requêtes sont traitées une à
/// une : la matrice n_q × n_k des scores n'existe jamais en mémoire.
/// Les valeurs peuvent avoir une autre largeur que les clés (P̃_C = A_C·U).
pub fn attend(t: &Tape, q: Var, k: Var, v: Var, n_heads: usize, scope: Scope) -> Var {
    let mut parents = vec![q, k, v];
    if let Scope::Relational { heads, .. } = &scope {
        assert_eq!(heads.len(), n_heads, "un biais par tête");
        parents.extend(heads.iter().flat_map(|b| [b.offsets, b.lambda_g, b.lambda_1]));
    }
    let inputs: Vec<Rc<Mat>> = parents.iter().map(|&p| t.value(p)).collect();
    let (rows, width, span) = (inputs[0].r, inputs[0].c, inputs[2].c);
    assert_eq!(width % n_heads, 0, "d_h non divisible par N_heads");
    assert_eq!(span % n_heads, 0, "valeurs non divisibles par N_heads");
    if let Scope::Relational { trace, .. } = &scope {
        assert!(trace.len() == rows && inputs[1].r == rows, "attention relationnelle : n × n");
    }

    let mut out = Mat::zeros(rows, span);
    let mut p = Vec::new();
    for head in 0..n_heads {
        let cols = columns(width, n_heads, head);
        let vals = columns(span, n_heads, head);
        for i in 0..rows {
            weights(&scope, &inputs, head, cols.clone(), i, &mut p);
            for (j, &pj) in p.iter().enumerate() {
                axpy(&mut out.row_mut(i)[vals.clone()], pj, &inputs[2].row(j)[vals.clone()]);
            }
        }
    }

    t.custom(&parents, out, move |inp, o, g| {
        let (q, k, v) = (&inp[0], &inp[1], &inp[2]);
        let mut grads: Vec<Mat> = inp.iter().map(|m| Mat::zeros(m.r, m.c)).collect();
        let mut p = Vec::new();
        for head in 0..n_heads {
            let cols = columns(q.c, n_heads, head);
            let vals = columns(v.c, n_heads, head);
            let scale = (cols.len() as Real).sqrt().recip();
            for i in 0..q.r {
                weights(&scope, inp, head, cols.clone(), i, &mut p);
                let gi = &g.row(i)[vals.clone()];
                let mean = dot(gi, &o.row(i)[vals.clone()]);
                for (j, &pj) in p.iter().enumerate() {
                    axpy(&mut grads[2].row_mut(j)[vals.clone()], pj, gi);
                    // s̄_ij = p_ij·ḡ_i·(v_j − o_i)
                    let s = pj * (dot(gi, &v.row(j)[vals.clone()]) - mean);
                    axpy(&mut grads[0].row_mut(i)[cols.clone()], s * scale, &k.row(j)[cols.clone()]);
                    axpy(&mut grads[1].row_mut(j)[cols.clone()], s * scale, &q.row(i)[cols.clone()]);
                    if let Scope::Relational { trace, .. } = &scope {
                        let base = 3 + 3 * head;
                        grads[base].d[i + trace.len() - 1 - j] += s;
                        if trace[i] == trace[j] {
                            grads[base + 1].d[0] += s;
                        }
                        if i.abs_diff(j) == 1 {
                            grads[base + 2].d[0] += s;
                        }
                    }
                }
            }
        }
        grads.into_iter().map(Some).collect()
    })
}

fn columns(width: usize, n_heads: usize, head: usize) -> Range<usize> {
    let d_k = width / n_heads;
    head * d_k..(head + 1) * d_k
}

/// y ← y + a·x
fn axpy(y: &mut [Real], a: Real, x: &[Real]) {
    y.iter_mut().zip(x).for_each(|(y, &x)| *y += a * x);
}

/// Poids p_{i,·} d'une tête : softmax sur les clés visibles de la requête i.
fn weights(
    scope: &Scope,
    inp: &[Rc<Mat>],
    head: usize,
    cols: Range<usize>,
    i: usize,
    p: &mut Vec<Real>,
) {
    let (q, k) = (&inp[0], &inp[1]);
    let keys = match scope {
        Scope::Causal => k.r.min(i + 1),
        _ => k.r,
    };
    let query = &q.row(i)[cols.clone()];
    let scale = (cols.len() as Real).sqrt().recip();
    p.clear();
    p.extend((0..keys).map(|j| scale * dot(query, &k.row(j)[cols.clone()])));
    if let Scope::Relational { trace, .. } = scope {
        let bias = &inp[3 + 3 * head..][..3];
        for (j, s) in p.iter_mut().enumerate() {
            *s += bias[0].d[i + trace.len() - 1 - j];
            if trace[i] == trace[j] {
                *s += bias[1].d[0];
            }
            if i.abs_diff(j) == 1 {
                *s += bias[2].d[0];
            }
        }
    }
    let top = p.iter().copied().fold(Real::NEG_INFINITY, Real::max);
    p.iter_mut().for_each(|s| *s = (*s - top).exp());
    let total: Real = p.iter().sum();
    p.iter_mut().for_each(|s| *s /= total);
}