//! Attention (valeurs et adjoint), stencil Φ0 et ℋ_Θ.

mod common;

use std::rc::Rc;

use common::{check, weigh};
use phisharp::config::{Arch, Config};
use phisharp::hypothesis::{hypothesize, stencil};
use phisharp::mat::{Mat, Real};
use phisharp::memory::ObsMem;
use phisharp::nn::{HeadBias, Scope, attend};
use phisharp::ram::Ram;
use phisharp::rng::Rng;
use phisharp::tape::{Tape, Var};
use phisharp::theta::Weights;

const SMALL: Arch = Arch {
    d: 4, d_h: 8, n_heads: 2, d_abs: 4, d_r: 4, d_v: 4, d_les: 4, d_pos: 4,
    d_rb: 2, k_f: 2, k_h: 2, n_enc: 1, n_ref: 1, m_lag: 2, b_pos: 2, s_pos: 2,
};

fn sample_trace() -> Rc<[u8]> {
    Rc::from(&[0u8, 0, 1, 0, 2][..])
}

/// Forme dense de référence : softmax(Q_h·K_hᵀ/√d_k + biais_h)·V_h, 2 têtes.
fn dense(t: &Tape, [q, k, v]: [Var; 3], mask: Option<&Mat>, bias: impl Fn(usize) -> Mat) -> Var {
    let d_k = t.shape(q).1 / 2;
    let heads: Vec<Var> = (0..2)
        .map(|h| {
            let part = |x| t.slice_cols(x, h * d_k, d_k);
            let scores = t.scale(t.matmul_t(part(q), part(k)), (d_k as Real).sqrt().recip());
            let biased = t.add(scores, t.constant(bias(h)));
            t.matmul(t.softmax_rows(biased, mask, 1.0), part(v))
        })
        .collect();
    t.concat_cols(&heads)
}

#[test]
fn attention_matches_dense_form() {
    let mut rng = Rng::new(20);
    let t = Tape::new();
    let n = 5;
    let [q, k, v] = [(); 3].map(|()| t.constant(rng.normal_mat(n, 4, 1.0)));
    let offsets = [(); 2].map(|()| rng.normal_mat(2 * n - 1, 1, 1.0));
    let (lambda_g, lambda_1): (Real, Real) = (0.7, -0.4);
    let trace = sample_trace();
    let lower = Mat::from_fn(n, n, |i, j| if j <= i { 1.0 } else { 0.0 });
    let none = |_: usize| Mat::zeros(n, n);
    let relative = |h: usize| {
        Mat::from_fn(n, n, |i, j| {
            let same = if trace[i] == trace[j] { lambda_g } else { 0.0 };
            let near = if i.abs_diff(j) == 1 { lambda_1 } else { 0.0 };
            offsets[h].d[i + n - 1 - j] + same + near
        })
    };
    let heads = offsets
        .iter()
        .map(|b| HeadBias {
            offsets: t.constant(b.clone()),
            lambda_g: t.constant(Mat::scalar(lambda_g)),
            lambda_1: t.constant(Mat::scalar(lambda_1)),
        })
        .collect();
    let relational = Scope::Relational { trace: Rc::clone(&trace), heads };
    let cases = [
        (Scope::Full, dense(&t, [q, k, v], None, none)),
        (Scope::Causal, dense(&t, [q, k, v], Some(&lower), none)),
        (relational, dense(&t, [q, k, v], None, relative)),
    ];
    for (scope, reference) in cases {
        let tiled = t.value(attend(&t, q, k, v, 2, scope));
        let gap = tiled.zip(&t.value(reference), |a, b| (a - b).abs());
        assert!(gap.d.iter().all(|&x| x < 1e-5), "écart {gap:?}");
    }
}

#[test]
fn attention_adjoints() {
    let mut rng = Rng::new(21);
    let mut draw = |r, c| rng.normal_mat(r, c, 1.0);
    let own = [draw(5, 4), draw(5, 4), draw(5, 4)];
    let cross = [draw(3, 4), draw(5, 4), draw(5, 4)];
    check("pleine", &own, |t, x| attend(t, x[0], x[1], x[2], 2, Scope::Full));
    check("causale", &own, |t, x| attend(t, x[0], x[1], x[2], 2, Scope::Causal));
    check("croisée", &cross, |t, x| attend(t, x[0], x[1], x[2], 2, Scope::Full));

    let mut inputs = own.to_vec();
    for _ in 0..2 {
        inputs.extend([draw(9, 1), draw(1, 1), draw(1, 1)]);
    }
    let trace = sample_trace();
    check("relationnelle", &inputs, |t, x| {
        let heads = (0..2)
            .map(|h| HeadBias {
                offsets: x[3 + 3 * h],
                lambda_g: x[4 + 3 * h],
                lambda_1: x[5 + 3 * h],
            })
            .collect();
        attend(t, x[0], x[1], x[2], 2, Scope::Relational { trace: Rc::clone(&trace), heads })
    });
}

#[test]
fn stencil_values() {
    // « aaba »
    let phi = stencil(&[0, 0, 1, 0], 2);
    let two_thirds: Real = 2.0 / 3.0;
    let expected = [
        [0.0, 0.0, 1.0, 0.0, 0.75, 0.5, 0.0, 0.0, 0.25, 0.5],
        [1.0, 0.0, 0.0, 1.0, 0.75, two_thirds, 0.25, 0.5, 0.5, 0.5],
        [0.0, 0.0, 1.0, 0.0, 0.25, 0.5, 0.0, 0.0, 0.75, 1.0],
        [0.0, 1.0, 0.0, two_thirds, 0.75, 0.5, 0.5, two_thirds, 1.0, 1.0],
    ];
    assert_eq!((phi.r, phi.c), (4, 10));
    for (i, row) in expected.iter().enumerate() {
        assert_eq!(phi.row(i), row, "ligne {i}");
    }
}

/// Trace de `bytes` écrite par W_pass.
fn trace_of(bytes: &[u8]) -> Vec<u8> {
    let ram = Ram { limit: 1 << 20, layout: Config::REFERENCE.ram, arch: SMALL };
    let mut memory = ObsMem::new();
    memory.absorb(bytes, &ram, 0);
    memory.view().trace().to_vec()
}

#[test]
fn hypotheses_see_only_equalities() {
    let cfg = Config { arch: SMALL, ..Config::REFERENCE };
    let weights = Weights::init(SMALL, &mut Rng::new(22));
    let run = |bytes: &[u8]| {
        let t = Tape::new();
        let (th, _) = weights.bind(&t, false);
        let trace = trace_of(bytes);
        let plain = hypothesize(&t, &th.hyp, &cfg, &trace, None);
        let zero = t.constant(Mat::zeros(1, SMALL.d_les));
        let silent = hypothesize(&t, &th.hyp, &cfg, &trace, Some(zero));
        // hors rollback, la leçon nulle ne change rien
        assert_eq!(t.value(plain.latents), t.value(silent.latents));
        [plain.encoding, plain.summary, plain.latents].map(|v| t.value(v))
    };
    // « abracad » et son image par une permutation de Σ
    let x = run(b"abracad");
    let y = run(&[0x00, 0xFF, 0x07, 0x00, 0x63, 0x00, 0x80]);
    assert_eq!(x, y);
    assert!(x.iter().all(|m| m.is_finite()));
    assert_eq!(x.map(|m| (m.r, m.c)), [(7, 8), (1, 8), (2, 8)]);
    // trace vide : garde du §2.3
    assert_eq!(run(b"").map(|m| (m.r, m.c)), [(0, 8), (1, 8), (2, 8)]);
}

#[test]
#[cfg_attr(not(feature = "f64"), ignore = "précision : cargo test --features f64")]
fn hypothesis_gradients() {
    let cfg = Config { arch: SMALL, ..Config::REFERENCE };
    let mut weights = Weights::init(SMALL, &mut Rng::new(23));
    let trace = trace_of(b"abaacab");
    let loss = |w: &Weights| {
        let t = Tape::new();
        let (th, vars) = w.bind(&t, true);
        let lesson = t.constant(Mat::from_fn(1, SMALL.d_les, |_, j| (1.0 + j as Real).cos()));
        let out = hypothesize(&t, &th.hyp, &cfg, &trace, Some(lesson));
        let pair = t.add(weigh(&t, out.encoding), weigh(&t, out.summary));
        let total = t.add(pair, weigh(&t, out.latents));
        (t, th, vars, total)
    };
    let (t, th, vars, total) = loss(&weights);
    let grads = t.backward(total);
    let at = |v: Var| vars.iter().position(|&x| x == v).unwrap();
    // les tenseurs de Θ_ℋ sont contigus, de W_in à γ_H
    for k in at(th.hyp.w_in)..=at(th.hyp.gamma) {
        for e in 0..weights.tensors[k].d.len() {
            let old = weights.tensors[k].d[e];
            let mut probe = |value: Real| {
                Rc::make_mut(&mut weights.tensors[k]).d[e] = value;
                let (t, _, _, total) = loss(&weights);
                t.item(total)
            };
            let num = (probe(old + 1e-6) - probe(old - 1e-6)) / 2e-6;
            probe(old);
            let ana = grads.get(vars[k]).map_or(0.0, |g| g.d[e]);
            let name = weights.specs[k].name;
            let ok = (ana - num).abs() <= 1e-5 * (1.0 + num.abs());
            assert!(ok, "{name} [{e}] : analytique {ana}, numérique {num}");
        }
    }
}