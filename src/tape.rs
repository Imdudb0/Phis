//! Bande d'autodiff en mode inverse.
//!
//! Les opérations prennent `&self` : `t.add(t.mul(a, b), c)` compile sans
//! double emprunt mutable, et `value` rend un `Rc<Mat>` qui ne retient rien.
//! Tout opérateur est un nœud `custom` (valeur + adjoint) : les modules
//! suivants ajoutent les leurs sans modifier ce fichier.

use std::cell::RefCell;
use std::rc::Rc;

use crate::mat::{Mat, Real, dot};

/// H(u) = 1[u > 0]
#[inline]
pub fn heaviside(u: Real) -> Real {
    if u > 0.0 { 1.0 } else { 0.0 }
}

#[inline]
pub fn sigmoid(x: Real) -> Real {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// GELU (forme tanh) et sa dérivée.
fn gelu(x: Real) -> (Real, Real) {
    let k = std::f64::consts::FRAC_2_PI.sqrt() as Real;
    let c: Real = 0.044715;
    let t = (k * (x + c * x * x * x)).tanh();
    let dy = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3.0 * c * x * x);
    (0.5 * x * (1.0 + t), dy)
}

/// argmax sur les indices autorisés, égalités au plus petit indice (§3.0(8)).
pub fn argmax(v: &[Real], ok: impl Fn(usize) -> bool) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (j, &x) in v.iter().enumerate() {
        if ok(j) && best.is_none_or(|b| x > v[b]) {
            best = Some(j);
        }
    }
    best
}

/// Masque r×c, ou 1×c partagé par toutes les lignes.
fn allowed(mask: Option<&Mat>, i: usize, j: usize) -> bool {
    mask.is_none_or(|m| m.at(if m.r == 1 { 0 } else { i }, j) > 0.5)
}

/// softmax_{τ,m} par ligne ; ligne nulle si son masque est vide.
pub fn softmax_mat(z: &Mat, mask: Option<&Mat>, tau: Real) -> Mat {
    let mut p = Mat::zeros(z.r, z.c);
    for i in 0..z.r {
        let Some(top) = argmax(z.row(i), |j| allowed(mask, i, j)) else {
            continue;
        };
        let max = z.at(i, top);
        let mut sum: Real = 0.0;
        for (j, (o, &x)) in p.row_mut(i).iter_mut().zip(z.row(i)).enumerate() {
            if allowed(mask, i, j) {
                *o = ((x - max) / tau).exp();
                sum += *o;
            }
        }
        p.row_mut(i).iter_mut().for_each(|o| *o /= sum);
    }
    p
}

/// z̄ = p ⊙ (p̄ − ⟨p, p̄⟩) / τ
fn softmax_adjoint(p: &Mat, g: &Mat, tau: Real) -> Mat {
    let mut out = g.clone();
    for i in 0..p.r {
        let mean = dot(p.row(i), g.row(i));
        for (o, &pj) in out.row_mut(i).iter_mut().zip(p.row(i)) {
            *o = pj * (*o - mean) / tau;
        }
    }
    out
}

fn one_hot_rows(z: &Mat, mask: Option<&Mat>) -> Mat {
    let mut out = Mat::zeros(z.r, z.c);
    for i in 0..z.r {
        if let Some(j) = argmax(z.row(i), |j| allowed(mask, i, j)) {
            *out.at_mut(i, j) = 1.0;
        }
    }
    out
}

/// Référence d'un nœud.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var(usize);

/// Arrêt « stick-breaking » (§4.1.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stick {
    /// m_r : s = μ·H(u)
    Slots,
    /// m_c : s = 1 − (1 − H(u))·μ (arrêt forcé hors μ)
    Positions,
}

/// (entrées, sortie, ∂L/∂sortie) → ∂L/∂entrées
type Back = Box<dyn Fn(&[Rc<Mat>], &Mat, &Mat) -> Vec<Option<Mat>>>;

struct Node {
    val: Rc<Mat>,
    parents: Vec<Var>,
    back: Option<Back>,
    needs: bool,
}

#[derive(Default)]
pub struct Tape {
    nodes: RefCell<Vec<Node>>,
}

/// Gradients des feuilles après `backward`.
pub struct Grads(Vec<Option<Mat>>);

impl Grads {
    /// `None` si la perte ne dépend pas de `v`.
    pub fn get(&self, v: Var) -> Option<&Mat> {
        self.0[v.0].as_ref()
    }

    pub fn take(&mut self, v: Var) -> Option<Mat> {
        self.0[v.0].take()
    }
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mark(&self) -> usize {
        self.nodes.borrow().len()
    }

    /// Scalaires détenus depuis `mark`, valeurs partagées comptées une fois.
    pub fn footprint(&self, mark: usize) -> usize {
        let nodes = self.nodes.borrow();
        let mut seen = std::collections::HashSet::new();
        nodes[mark..]
            .iter()
            .filter(|n| seen.insert(Rc::as_ptr(&n.val)))
            .map(|n| n.val.d.len())
            .sum()
    }

    fn push(&self, val: Rc<Mat>, parents: Vec<Var>, back: Option<Back>, needs: bool) -> Var {
        let mut nodes = self.nodes.borrow_mut();
        nodes.push(Node { val, parents, back, needs });
        Var(nodes.len() - 1)
    }

    /// Feuille dérivable (un tenseur de Θ).
    pub fn param(&self, m: impl Into<Rc<Mat>>) -> Var {
        self.push(m.into(), Vec::new(), None, true)
    }

    /// Feuille sans gradient.
    pub fn constant(&self, m: impl Into<Rc<Mat>>) -> Var {
        self.push(m.into(), Vec::new(), None, false)
    }

    /// sg(x)
    pub fn detach(&self, a: Var) -> Var {
        self.constant(self.value(a))
    }

    pub fn value(&self, v: Var) -> Rc<Mat> {
        Rc::clone(&self.nodes.borrow()[v.0].val)
    }

    pub fn item(&self, v: Var) -> Real {
        self.value(v).d[0]
    }

    pub fn shape(&self, v: Var) -> (usize, usize) {
        let m = self.value(v);
        (m.r, m.c)
    }

    /// Nœud à adjoint explicite, abandonné si aucune entrée n'en a besoin.
    pub fn custom<F>(&self, parents: &[Var], value: Mat, back: F) -> Var
    where
        F: Fn(&[Rc<Mat>], &Mat, &Mat) -> Vec<Option<Mat>> + 'static,
    {
        let needs = {
            let nodes = self.nodes.borrow();
            parents.iter().any(|p| nodes[p.0].needs)
        };
        let back: Option<Back> = if needs { Some(Box::new(back)) } else { None };
        let parents = if needs { parents.to_vec() } else { Vec::new() };
        self.push(Rc::new(value), parents, back, needs)
    }

    /// Rétropropagation depuis une perte 1×1 ; libère les gradients intermédiaires.
    pub fn backward(&self, loss: Var) -> Grads {
        let nodes = self.nodes.borrow();
        assert_eq!(nodes[loss.0].val.d.len(), 1, "perte non scalaire");
        let mut g: Vec<Option<Mat>> = nodes.iter().map(|_| None).collect();
        g[loss.0] = Some(Mat::scalar(1.0));
        for i in (0..=loss.0).rev() {
            let node = &nodes[i];
            let Some(back) = &node.back else { continue };
            let Some(grad) = g[i].take() else { continue };
            let inputs: Vec<Rc<Mat>> = node.parents.iter().map(|p| nodes[p.0].val.clone()).collect();
            let parts = back(&inputs, &node.val, &grad);
            assert_eq!(parts.len(), node.parents.len(), "arité d'adjoint");
            for (p, part) in node.parents.iter().zip(parts) {
                let (Some(part), true) = (part, nodes[p.0].needs) else {
                    continue;
                };
                let val = &nodes[p.0].val;
                assert_eq!((part.r, part.c), (val.r, val.c), "forme d'adjoint");
                match &mut g[p.0] {
                    Some(acc) => acc.add_assign(&part),
                    slot => *slot = Some(part),
                }
            }
        }
        Grads(g)
    }

    // ───── élément par élément ─────

    /// `df(x, y)` : dérivée en x, avec y = f(x).
    fn unary(&self, a: Var, f: impl Fn(Real) -> Real, df: impl Fn(Real, Real) -> Real + 'static) -> Var {
        let v = self.value(a).map(f);
        self.custom(&[a], v, move |i, o, g| {
            let d = i[0].d.iter().zip(&o.d).zip(&g.d).map(|((&x, &y), &gy)| gy * df(x, y));
            vec![Some(Mat::from_vec(o.r, o.c, d.collect()))]
        })
    }

    pub fn neg(&self, a: Var) -> Var {
        self.unary(a, |x| -x, |_, _| -1.0)
    }

    pub fn scale(&self, a: Var, k: Real) -> Var {
        self.unary(a, move |x| k * x, move |_, _| k)
    }

    pub fn offset(&self, a: Var, k: Real) -> Var {
        self.unary(a, move |x| x + k, |_, _| 1.0)
    }

    pub fn square(&self, a: Var) -> Var {
        self.unary(a, |x| x * x, |x, _| 2.0 * x)
    }

    pub fn exp(&self, a: Var) -> Var {
        self.unary(a, Real::exp, |_, y| y)
    }

    pub fn sin(&self, a: Var) -> Var {
        self.unary(a, Real::sin, |x, _| x.cos())
    }

    pub fn cos(&self, a: Var) -> Var {
        self.unary(a, Real::cos, |x, _| -x.sin())
    }

    pub fn tanh(&self, a: Var) -> Var {
        self.unary(a, Real::tanh, |_, y| 1.0 - y * y)
    }

    pub fn sigmoid(&self, a: Var) -> Var {
        self.unary(a, sigmoid, |_, y| y * (1.0 - y))
    }

    pub fn softplus(&self, a: Var) -> Var {
        self.unary(a, |x| x.max(0.0) + (-x.abs()).exp().ln_1p(), |x, _| sigmoid(x))
    }

    pub fn gelu(&self, a: Var) -> Var {
        self.unary(a, |x| gelu(x).0, |x, _| gelu(x).1)
    }

    pub fn relu(&self, a: Var) -> Var {
        self.unary(a, |x| x.max(0.0), |x, _| heaviside(x))
    }

    /// Avant H(u), arrière σ'_τ(u).
    pub fn heaviside_st(&self, a: Var, tau: Real) -> Var {
        self.unary(a, heaviside, move |x, _| {
            let s = sigmoid(x / tau);
            s * (1.0 - s) / tau
        })
    }

    /// ln(x + ε) ; `floor > 0` borne le dénominateur au retour (option §4.1.1).
    pub fn ln_eps(&self, a: Var, eps: Real, floor: Real) -> Var {
        self.unary(a, move |x| (x + eps).ln(), move |x, _| {
            let den = if floor > 0.0 { x.max(floor) } else { x + eps };
            1.0 / den
        })
    }

    pub fn sqrt_eps(&self, a: Var, eps: Real) -> Var {
        self.unary(a, move |x| (x + eps).sqrt(), |_, y| 0.5 / y)
    }

    // ───── binaires et diffusion ─────

    pub fn add(&self, a: Var, b: Var) -> Var {
        let v = self.value(a).zip(&self.value(b), |x, y| x + y);
        self.custom(&[a, b], v, |_, _, g| vec![Some(g.clone()), Some(g.clone())])
    }

    pub fn sub(&self, a: Var, b: Var) -> Var {
        let v = self.value(a).zip(&self.value(b), |x, y| x - y);
        self.custom(&[a, b], v, |_, _, g| vec![Some(g.clone()), Some(g.map(|u| -u))])
    }

    /// Produit de Hadamard.
    pub fn mul(&self, a: Var, b: Var) -> Var {
        let v = self.value(a).zip(&self.value(b), |x, y| x * y);
        self.custom(&[a, b], v, |i, _, g| {
            vec![Some(g.zip(&i[1], |u, y| u * y)), Some(g.zip(&i[0], |u, x| u * x))]
        })
    }

    pub fn max_elem(&self, a: Var, b: Var) -> Var {
        let v = self.value(a).zip(&self.value(b), Real::max);
        self.custom(&[a, b], v, |i, _, g| {
            let (mut ga, mut gb) = (g.clone(), g.clone());
            for (k, (x, y)) in i[0].d.iter().zip(&i[1].d).enumerate() {
                if x >= y {
                    gb.d[k] = 0.0;
                } else {
                    ga.d[k] = 0.0;
                }
            }
            vec![Some(ga), Some(gb)]
        })
    }

    pub fn min_elem(&self, a: Var, b: Var) -> Var {
        self.neg(self.max_elem(self.neg(a), self.neg(b)))
    }

    /// x + 1·bᵀ
    pub fn add_row(&self, a: Var, b: Var) -> Var {
        let (x, bias) = (self.value(a), self.value(b));
        assert_eq!(bias.d.len(), x.c, "add_row");
        let v = Mat::from_fn(x.r, x.c, |i, j| x.at(i, j) + bias.d[j]);
        self.custom(&[a, b], v, |inp, _, g| {
            let mut gb = Mat::zeros(inp[1].r, inp[1].c);
            for i in 0..g.r {
                gb.d.iter_mut().zip(g.row(i)).for_each(|(s, &u)| *s += u);
            }
            vec![Some(g.clone()), Some(gb)]
        })
    }

    /// x·W + 1·bᵀ
    pub fn affine(&self, x: Var, w: Var, b: Var) -> Var {
        self.add_row(self.matmul(x, w), b)
    }

    /// diag(w)·x
    pub fn scale_rows(&self, a: Var, w: Var) -> Var {
        let (x, k) = (self.value(a), self.value(w));
        assert_eq!(k.d.len(), x.r, "scale_rows");
        let v = Mat::from_fn(x.r, x.c, |i, j| k.d[i] * x.at(i, j));
        self.custom(&[a, w], v, |inp, _, g| {
            let (x, k) = (&inp[0], &inp[1]);
            let gx = Mat::from_fn(g.r, g.c, |i, j| k.d[i] * g.at(i, j));
            let gk: Vec<Real> = (0..g.r).map(|i| dot(g.row(i), x.row(i))).collect();
            vec![Some(gx), Some(Mat::from_vec(k.r, k.c, gk))]
        })
    }

    /// x·diag(w)
    pub fn scale_cols(&self, a: Var, w: Var) -> Var {
        let (x, k) = (self.value(a), self.value(w));
        assert_eq!(k.d.len(), x.c, "scale_cols");
        let v = Mat::from_fn(x.r, x.c, |i, j| x.at(i, j) * k.d[j]);
        self.custom(&[a, w], v, |inp, _, g| {
            let (x, k) = (&inp[0], &inp[1]);
            let gx = Mat::from_fn(g.r, g.c, |i, j| g.at(i, j) * k.d[j]);
            let mut gk = Mat::zeros(k.r, k.c);
            for i in 0..g.r {
                for (j, (&u, &y)) in g.row(i).iter().zip(x.row(i)).enumerate() {
                    gk.d[j] += u * y;
                }
            }
            vec![Some(gx), Some(gk)]
        })
    }

    /// s·x avec s de taille 1×1.
    pub fn scale_by(&self, a: Var, s: Var) -> Var {
        let (x, k) = (self.value(a), self.value(s));
        assert_eq!(k.d.len(), 1, "scale_by");
        let k0 = k.d[0];
        self.custom(&[a, s], x.map(|e| k0 * e), |inp, _, g| {
            let k0 = inp[1].d[0];
            vec![Some(g.map(|u| k0 * u)), Some(Mat::scalar(dot(&g.d, &inp[0].d)))]
        })
    }

    // ───── algèbre linéaire ─────

    pub fn matmul(&self, a: Var, b: Var) -> Var {
        let v = self.value(a).matmul(&self.value(b));
        self.custom(&[a, b], v, |i, _, g| vec![Some(g.matmul_t(&i[1])), Some(i[0].t_matmul(g))])
    }

    /// a·bᵀ
    pub fn matmul_t(&self, a: Var, b: Var) -> Var {
        let v = self.value(a).matmul_t(&self.value(b));
        self.custom(&[a, b], v, |i, _, g| vec![Some(g.matmul(&i[1])), Some(g.t_matmul(&i[0]))])
    }

    /// aᵀ·b
    pub fn t_matmul(&self, a: Var, b: Var) -> Var {
        let v = self.value(a).t_matmul(&self.value(b));
        self.custom(&[a, b], v, |i, _, g| vec![Some(i[1].matmul_t(g)), Some(i[0].matmul(g))])
    }

    pub fn transpose(&self, a: Var) -> Var {
        let v = self.value(a).transpose();
        self.custom(&[a], v, |_, _, g| vec![Some(g.transpose())])
    }

    // ───── réductions ─────

    pub fn sum(&self, a: Var) -> Var {
        let v = Mat::scalar(self.value(a).sum());
        self.custom(&[a], v, |i, _, g| vec![Some(Mat::filled(i[0].r, i[0].c, g.d[0]))])
    }

    /// 1ᵀ·x (1×c)
    pub fn sum_rows(&self, a: Var) -> Var {
        let x = self.value(a);
        let mut v = Mat::zeros(1, x.c);
        for i in 0..x.r {
            v.d.iter_mut().zip(x.row(i)).for_each(|(s, &e)| *s += e);
        }
        self.custom(&[a], v, |i, _, g| vec![Some(Mat::from_fn(i[0].r, i[0].c, |_, j| g.d[j]))])
    }

    /// x·1 (r×1)
    pub fn sum_cols(&self, a: Var) -> Var {
        let x = self.value(a);
        let v = Mat::from_fn(x.r, 1, |i, _| x.row(i).iter().sum());
        self.custom(&[a], v, |i, _, g| vec![Some(Mat::from_fn(i[0].r, i[0].c, |k, _| g.d[k]))])
    }

    /// ⟨a_i, b_i⟩ par ligne (r×1)
    pub fn row_dot(&self, a: Var, b: Var) -> Var {
        self.sum_cols(self.mul(a, b))
    }

    /// ‖x‖₂, gradient nul en 0.
    pub fn norm(&self, a: Var) -> Var {
        let x = self.value(a);
        let n = dot(&x.d, &x.d).sqrt();
        self.custom(&[a], Mat::scalar(n), |i, o, g| {
            let k = if o.d[0] > 0.0 { g.d[0] / o.d[0] } else { 0.0 };
            vec![Some(i[0].map(|e| k * e))]
        })
    }

    /// Maximum des entrées retenues (max ∅ := 0, §4.0(6)).
    pub fn max_all(&self, a: Var, mask: Option<&Mat>) -> Var {
        let x = self.value(a);
        let top = argmax(&x.d, |k| mask.is_none_or(|m| m.d[k] > 0.5));
        let v = Mat::scalar(top.map_or(0.0, |k| x.d[k]));
        self.custom(&[a], v, move |i, _, g| {
            let mut gx = Mat::zeros(i[0].r, i[0].c);
            if let Some(k) = top {
                gx.d[k] = g.d[0];
            }
            vec![Some(gx)]
        })
    }

    // ───── structure ─────

    pub fn concat_cols(&self, parts: &[Var]) -> Var {
        let xs: Vec<Rc<Mat>> = parts.iter().map(|&p| self.value(p)).collect();
        let rows = xs.first().map_or(0, |x| x.r);
        let cols: usize = xs.iter().map(|x| x.c).sum();
        let mut v = Mat::zeros(rows, cols);
        let mut off = 0;
        for x in &xs {
            assert_eq!(x.r, rows, "concat_cols");
            for i in 0..rows {
                v.row_mut(i)[off..off + x.c].copy_from_slice(x.row(i));
            }
            off += x.c;
        }
        self.custom(parts, v, |inputs, _, g| {
            let mut off = 0;
            inputs
                .iter()
                .map(|x| {
                    let part = Mat::from_fn(x.r, x.c, |i, j| g.at(i, off + j));
                    off += x.c;
                    Some(part)
                })
                .collect()
        })
    }

    pub fn concat_rows(&self, parts: &[Var]) -> Var {
        let xs: Vec<Rc<Mat>> = parts.iter().map(|&p| self.value(p)).collect();
        let cols = xs.first().map_or(0, |x| x.c);
        let rows: usize = xs.iter().map(|x| x.r).sum();
        let mut d = Vec::with_capacity(rows * cols);
        for x in &xs {
            assert_eq!(x.c, cols, "concat_rows");
            d.extend_from_slice(&x.d);
        }
        self.custom(parts, Mat::from_vec(rows, cols, d), |inputs, _, g| {
            let mut off = 0;
            inputs
                .iter()
                .map(|x| {
                    let part = g.d[off..off + x.d.len()].to_vec();
                    off += x.d.len();
                    Some(Mat::from_vec(x.r, x.c, part))
                })
                .collect()
        })
    }

    pub fn slice_rows(&self, a: Var, start: usize, len: usize) -> Var {
        let x = self.value(a);
        assert!(start + len <= x.r, "slice_rows");
        let v = Mat::from_vec(len, x.c, x.d[start * x.c..(start + len) * x.c].to_vec());
        self.custom(&[a], v, move |i, _, g| {
            let mut gx = Mat::zeros(i[0].r, i[0].c);
            gx.d[start * i[0].c..(start + len) * i[0].c].copy_from_slice(&g.d);
            vec![Some(gx)]
        })
    }

    pub fn slice_cols(&self, a: Var, start: usize, len: usize) -> Var {
        let x = self.value(a);
        assert!(start + len <= x.c, "slice_cols");
        let v = Mat::from_fn(x.r, len, |i, j| x.at(i, start + j));
        self.custom(&[a], v, move |i, _, g| {
            let mut gx = Mat::zeros(i[0].r, i[0].c);
            for r in 0..g.r {
                gx.row_mut(r)[start..start + len].copy_from_slice(g.row(r));
            }
            vec![Some(gx)]
        })
    }

    /// Extension par zéros vers r×c ; adjoint = bloc actif (𝒢*, §4.1.4).
    pub fn pad(&self, a: Var, r: usize, c: usize) -> Var {
        let x = self.value(a);
        assert!(r >= x.r && c >= x.c, "pad");
        let mut v = Mat::zeros(r, c);
        for i in 0..x.r {
            v.row_mut(i)[..x.c].copy_from_slice(x.row(i));
        }
        self.custom(&[a], v, |i, _, g| {
            vec![Some(Mat::from_fn(i[0].r, i[0].c, |k, j| g.at(k, j)))]
        })
    }

    /// Entrées aux indices à plat `idx`, en colonne.
    pub fn take(&self, a: Var, idx: Vec<usize>) -> Var {
        let x = self.value(a);
        let v = Mat::from_vec(idx.len(), 1, idx.iter().map(|&k| x.d[k]).collect());
        self.custom(&[a], v, move |i, _, g| {
            let mut gx = Mat::zeros(i[0].r, i[0].c);
            for (&k, &u) in idx.iter().zip(&g.d) {
                gx.d[k] += u;
            }
            vec![Some(gx)]
        })
    }

    /// (S^k x)_i = x_{i−k}, zéro si i < k.
    pub fn shift_rows(&self, a: Var, k: usize) -> Var {
        let x = self.value(a);
        let v = Mat::from_fn(x.r, x.c, |i, j| if i >= k { x.at(i - k, j) } else { 0.0 });
        self.custom(&[a], v, move |i, _, g| {
            let rows = i[0].r;
            let back = |r: usize, c: usize| if r + k < rows { g.at(r + k, c) } else { 0.0 };
            vec![Some(Mat::from_fn(rows, i[0].c, back))]
        })
    }

    /// y_i = Σ_{j<i} x_j (préfixe causal strict).
    pub fn prefix_sum_rows(&self, a: Var) -> Var {
        let x = self.value(a);
        let mut v = Mat::zeros(x.r, x.c);
        for i in 1..x.r {
            for j in 0..x.c {
                let s = v.at(i - 1, j) + x.at(i - 1, j);
                *v.at_mut(i, j) = s;
            }
        }
        self.custom(&[a], v, |_, _, g| {
            let mut gx = Mat::zeros(g.r, g.c);
            for i in (0..g.r.saturating_sub(1)).rev() {
                for j in 0..g.c {
                    let s = gx.at(i + 1, j) + g.at(i + 1, j);
                    *gx.at_mut(i, j) = s;
                }
            }
            vec![Some(gx)]
        })
    }

    // ───── normalisation, projections, arrêt ─────

    /// γ ⊙ z_i / √(‖z_i‖²/d + ε), ligne par ligne.
    pub fn rms_norm(&self, a: Var, gamma: Var, eps: Real) -> Var {
        let (z, w) = (self.value(a), self.value(gamma));
        assert_eq!(w.d.len(), z.c, "rms_norm");
        let s: Vec<Real> = (0..z.r)
            .map(|i| (dot(z.row(i), z.row(i)) / z.c as Real + eps).sqrt())
            .collect();
        let v = Mat::from_fn(z.r, z.c, |i, j| w.d[j] * z.at(i, j) / s[i]);
        self.custom(&[a, gamma], v, move |inp, _, g| {
            let (z, w) = (&inp[0], &inp[1]);
            let d = z.c as Real;
            let mut gz = Mat::zeros(z.r, z.c);
            let mut gw = Mat::zeros(w.r, w.c);
            for i in 0..z.r {
                let si = s[i];
                let k: Real = (0..z.c).map(|j| w.d[j] * g.at(i, j) * z.at(i, j)).sum();
                for j in 0..z.c {
                    *gz.at_mut(i, j) =
                        w.d[j] * g.at(i, j) / si - z.at(i, j) * k / (d * si * si * si);
                    gw.d[j] += g.at(i, j) * z.at(i, j) / si;
                }
            }
            vec![Some(gz), Some(gw)]
        })
    }

    pub fn softmax_rows(&self, a: Var, mask: Option<&Mat>, tau: Real) -> Var {
        let p = softmax_mat(&self.value(a), mask, tau);
        self.custom(&[a], p, move |_, p, g| vec![Some(softmax_adjoint(p, g, tau))])
    }

    /// STGumbel : avant one_hot(argmax(z+g)), arrière softmax_{τ,m}(z+g).
    /// `noise = None` en inférence déterministe.
    pub fn st_gumbel_rows(&self, a: Var, noise: Option<&Mat>, mask: Option<&Mat>, tau: Real) -> Var {
        let z = self.value(a);
        let noisy = match noise {
            Some(n) => z.zip(n, |x, g| x + g),
            None => Mat::clone(&z),
        };
        let soft = softmax_mat(&noisy, mask, tau);
        self.custom(&[a], one_hot_rows(&noisy, mask), move |_, _, g| {
            vec![Some(softmax_adjoint(&soft, g, tau))]
        })
    }

    /// one_hot(argmax p) + p − sg(p) : avant discret, arrière identité.
    pub fn st_one_hot_rows(&self, a: Var, mask: Option<&Mat>) -> Var {
        let v = one_hot_rows(&self.value(a), mask);
        self.custom(&[a], v, |_, _, g| vec![Some(g.clone())])
    }

    /// Masque préfixe m_i = Π_{j≤i}(1 − s_j), adjoint O(n) sans division (§4.1.2).
    pub fn stick_break(&self, u: Var, mu: Vec<bool>, kind: Stick, tau_h: Real) -> Var {
        let x = self.value(u);
        assert_eq!(mu.len(), x.d.len(), "stick_break");
        let mut hard = Mat::zeros(x.r, x.c);
        let mut soft: Vec<Real> = Vec::with_capacity(mu.len());
        let mut raw: Vec<Real> = Vec::with_capacity(mu.len());
        let (mut m, mut m_soft): (Real, Real) = (1.0, 1.0);
        for (j, (&uj, &active)) in x.d.iter().zip(&mu).enumerate() {
            let p = sigmoid(uj / tau_h);
            let (s, s_soft) = match (kind, active) {
                (_, true) => (heaviside(uj), p),
                (Stick::Slots, false) => (0.0, 0.0),
                (Stick::Positions, false) => (1.0, 1.0),
            };
            m *= 1.0 - s;
            m_soft *= 1.0 - s_soft;
            hard.d[j] = m;
            soft.push(m_soft);
            raw.push(p);
        }
        self.custom(&[u], hard, move |_, _, g| {
            let mut gu = Mat::zeros(g.r, g.c);
            let mut b: Real = 0.0;
            for j in (0..mu.len()).rev() {
                b += g.d[j] * soft[j];
                if mu[j] {
                    gu.d[j] = -raw[j] * b / tau_h;
                }
            }
            vec![Some(gu)]
        })
    }
}