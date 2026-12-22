//! Π_Θ : synapses (valeurs et adjoint), structure du Moule, adjoints complets.

mod common;

use std::rc::Rc;

use common::{check, weigh};
use phisharp::config::{Arch, Config};
use phisharp::hypothesis::{Hypotheses, hypothesize};
use phisharp::mat::{Mat, Real};
use phisharp::nn::{Scope, attend};
use phisharp::projection::{Candidate, Mode, project, synapse};
use phisharp::rng::Rng;
use phisharp::tape::{Tape, Var, softmax_mat};
use phisharp::theta::{Theta, Weights};

const SMALL: Arch = Arch {
    d: 4, d_h: 8, n_heads: 2, d_abs: 4, d_r: 4, d_v: 4, d_les: 4, d_pos: 4,
    d_rb: 2, k_f: 2, k_h: 2, n_enc: 1, n_ref: 1, m_lag: 2, b_pos: 2, s_pos: 2,
};

/// Trace de « abcabcab ».
const TRACE: [u8; 8] = [0, 1, 2, 0, 1, 2, 0, 1];

/// Place de `pick(Θ)` dans `weights.tensors`.
fn place(w: &Weights, pick: impl Fn(&Theta<Var>) -> Var) -> usize {
    let t = Tape::new();
    let (th, vars) = w.bind(&t, false);
    vars.iter().position(|&v| v == pick(&th)).expect("tenseur absent de Θ")
}

#[test]
fn rectangular_values() {
    let mut rng = Rng::new(30);
    let mut draw = |r, c| rng.normal_mat(r, c, 1.0);
    let inputs = [draw(3, 4), draw(5, 4), draw(5, 7)];
    let t = Tape::new();
    let [q, k, v] = [0, 1, 2].map(|i| t.constant(inputs[i].clone()));
    let got = t.value(attend(&t, q, k, v, 1, Scope::Full));
    let scores = inputs[0].matmul_t(&inputs[1]).map(|x| x * 0.5);
    let want = softmax_mat(&scores, None, 1.0).matmul(&inputs[2]);
    assert!(got.zip(&want, |a, b| (a - b).abs()).d.iter().all(|&x| x < 1e-5));
    check("valeurs rectangulaires", &inputs, |t, x| attend(t, x[0], x[1], x[2], 1, Scope::Full));
}

/// Transcription dense du §2.4(4).
fn dense_synapse(sides: [&Mat; 4], alpha: &Mat, pi: &Mat, m: &Mat) -> Mat {
    let r = m.d.len();
    let mask = Mat::row_vec(&m.d);
    let soft = |q: &Mat, k: &Mat| {
        let scale = (q.c as Real).sqrt().recip();
        softmax_mat(&q.matmul_t(k).map(|x| x * scale), Some(&mask), 1.0)
    };
    let (pos, neg) = (soft(sides[0], sides[1]), soft(sides[2], sides[3]));
    let act = |i: usize, j: usize| if i == j + 1 { m.d[i] * m.d[j] } else { 0.0 };
    let last = |j: usize| m.d[j] - if j + 1 < r { m.d[j + 1] } else { 0.0 };
    Mat::from_fn(r, r, |i, j| {
        let signed = alpha.at(i, 0) * pos.at(i, j) - alpha.at(i, 1) * neg.at(i, j);
        let cyclic = act(i, j) + if i == 0 { last(j) } else { 0.0 };
        pi.d[0] * m.d[i] * m.d[j] * signed
            + pi.d[1] * cyclic
            + pi.d[2] * act(i, j)
            + pi.d[3] * act(j, i)
    })
}

#[test]
fn synapse_matches_spec() {
    let mut rng = Rng::new(31);
    let mut draw = |r, c| rng.normal_mat(r, c, 1.0);
    let sides = [draw(4, 6), draw(4, 6), draw(4, 6), draw(4, 6)];
    let alpha = softmax_mat(&draw(4, 3), None, 1.0);
    let pi = softmax_mat(&draw(1, 4), None, 1.0);
    let m = Mat::col_vec(&[1.0, 1.0, 1.0, 0.0]);

    let t = Tape::new();
    let run = |pi: &Mat| {
        let keys = [0, 1, 2, 3].map(|i| t.constant(sides[i].clone()));
        let (a, w) = (t.constant(alpha.clone()), t.constant(pi.clone()));
        t.value(synapse(&t, keys, a, w, t.constant(m.clone())))
    };
    let got = run(&pi);
    let want = dense_synapse([&sides[0], &sides[1], &sides[2], &sides[3]], &alpha, &pi, &m);
    assert!(got.zip(&want, |a, b| (a - b).abs()).d.iter().all(|&x| x < 1e-5));
    // ‖F‖_∞ ≤ 1 (Prop. 2.1)
    for i in 0..4 {
        assert!(got.row(i).iter().map(|x| x.abs()).sum::<Real>() <= 1.0 + 1e-5);
    }
    // π = (0, 1, 0, 0) : rotation exacte 1 → 2 → 3 → 1
    let cycle = run(&Mat::row_vec(&[0.0, 1.0, 0.0, 0.0]));
    assert_eq!(cycle.d, [0., 0., 1., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.]);
}

#[test]
fn synapse_adjoints() {
    let mut rng = Rng::new(32);
    let mut draw = |r, c| rng.normal_mat(r, c, 1.0);
    let inputs = [
        draw(4, 3),
        draw(4, 3),
        draw(4, 3),
        draw(4, 3),
        draw(4, 3),
        draw(1, 4),
        Mat::col_vec(&[1.0, 1.0, 1.0, 0.0]),
    ];
    check("synapse", &inputs, |t, x| synapse(t, [x[0], x[1], x[2], x[3]], x[4], x[5], x[6]));
}

/// Propriétés du §2.4, vraies pour tout Θ.
fn assert_mold(t: &Tape, m: &Candidate, r: usize, c: usize, h: usize) {
    let prefix = |v: Var, n: usize| {
        let mask = t.value(v);
        mask.d.iter().enumerate().all(|(i, &x)| x == if i < n { 1.0 } else { 0.0 })
    };
    assert!(m.rho >= 1 && m.ell <= c.min(h - 1));
    assert!(prefix(m.m_r, m.rho) && prefix(m.m_c, m.ell), "masques non préfixes");
    assert_eq!(m.f.len(), SMALL.k_f);
    for &f in &m.f {
        let f = t.value(f);
        assert_eq!((f.r, f.c), (r, r));
        for i in 0..r {
            assert!(f.row(i).iter().map(|x| x.abs()).sum::<Real>() <= 1.0 + 1e-5);
            assert!((0..r).all(|j| (i < m.rho && j < m.rho) || f.at(i, j) == 0.0));
        }
    }
    let (q, s0, p) = (t.value(m.q), t.value(m.s0), t.value(m.pointers));
    assert_eq!([(q.r, q.c), (s0.r, s0.c), (p.r, p.c)], [(r, c), (r, SMALL.d), (c, 3)]);
    assert!((0..r).all(|i| (0..c).all(|j| (i < m.rho && j < m.ell) || q.at(i, j) == 0.0)));
    assert!((0..r).all(|i| s0.row(i).iter().all(|&x| x.abs() <= 2.0 && (i < m.rho || x == 0.0))));
    for i in 0..c {
        assert!(p.row(i).iter().all(|&x| x == 0.0 || x == 1.0));
        assert_eq!(p.row(i).iter().sum::<Real>(), 1.0);
    }
}

#[test]
fn mold_structure() {
    let cfg = Config { arch: SMALL, ..Config::REFERENCE };
    let (r, c, h) = (5, 6, TRACE.len());
    let mut stopped = false;
    for seed in 0..12 {
        let mut weights = Weights::init(SMALL, &mut Rng::new(100 + seed));
        // portes rendues tranchées pour que des arrêts se produisent
        for i in [place(&weights, |th| th.proj.w_sr), place(&weights, |th| th.proj.w_st)] {
            Rc::make_mut(&mut weights.tensors[i]).d.iter_mut().for_each(|x| *x *= 100.0);
        }
        for i in [place(&weights, |th| th.proj.b_sr), place(&weights, |th| th.proj.b_st)] {
            Rc::make_mut(&mut weights.tensors[i]).d[0] = 0.0;
        }
        let t = Tape::new();
        let (th, _) = weights.bind(&t, false);
        let hyp = hypothesize(&t, &th.hyp, &cfg, &TRACE, None);
        let tracks = project(&t, &th.proj, &cfg, &hyp, &TRACE, (r, c), &mut Mode::Hard);
        assert_eq!(tracks.len(), SMALL.k_h);
        for track in &tracks {
            stopped |= track.rho < r || track.ell < c;
            assert_mold(&t, track, r, c, h);
        }
    }
    assert!(stopped, "aucune porte ne s'est fermée");
}

#[test]
fn gumbel_pointers_are_hard_and_differentiable() {
    let cfg = Config { arch: SMALL, ..Config::REFERENCE };
    let weights = Weights::init(SMALL, &mut Rng::new(33));
    let t = Tape::new();
    let (th, _) = weights.bind(&t, true);
    let hyp = hypothesize(&t, &th.hyp, &cfg, &TRACE, None);
    let mut noise = Rng::new(34);
    let tracks = project(&t, &th.proj, &cfg, &hyp, &TRACE, (3, 4), &mut Mode::Gumbel(&mut noise));
    let pointers = tracks[0].pointers;
    assert!(t.value(pointers).d.iter().all(|&x| x == 0.0 || x == 1.0));
    let grads = t.backward(weigh(&t, pointers));
    let g = grads.get(th.proj.w_cq).expect("aucun gradient vers W_CQ");
    assert!(g.is_finite() && g.d.iter().any(|&x| x != 0.0));
}

fn close(name: &str, e: usize, ana: Real, num: Real) {
    let ok = (ana - num).abs() <= 1e-5 * (1.0 + num.abs());
    assert!(ok, "{name} [{e}] : analytique {ana}, numérique {num}");
}

#[test]
#[cfg_attr(not(feature = "f64"), ignore = "précision : cargo test --features f64")]
fn projection_gradients() {
    let cfg = Config { arch: SMALL, ..Config::REFERENCE };
    let mut weights = Weights::init(SMALL, &mut Rng::new(35));
    // portes saturées ouvertes : les masques sont localement constants
    for i in [place(&weights, |th| th.proj.b_sr), place(&weights, |th| th.proj.b_st)] {
        Rc::make_mut(&mut weights.tensors[i]).d[0] = -60.0;
    }
    let trace = [0u8, 0, 1, 0, 2];
    let mut rng = Rng::new(36);
    let mut free = [trace.len(), SMALL.k_h].map(|r| rng.normal_mat(r, SMALL.d_h, 1.0));
    let loss = |w: &Weights, x: &[Mat; 2]| {
        let t = Tape::new();
        let (th, vars) = w.bind(&t, true);
        let [e, hs] = [0, 1].map(|i| t.param(x[i].clone()));
        let hyp = Hypotheses { encoding: e, summary: e, latents: hs };
        let mut total = t.constant(Mat::scalar(0.0));
        for m in project(&t, &th.proj, &cfg, &hyp, &trace, (3, 5), &mut Mode::Soft) {
            for part in m.f.into_iter().chain([m.q, m.s0, m.pointers, m.slots, m.mix, m.signs]) {
                total = t.add(total, weigh(&t, part));
            }
        }
        (t, th, vars, [e, hs], total)
    };
    let (t, th, vars, inputs, total) = loss(&weights, &free);
    let grads = t.backward(total);
    let at = |v: Var| vars.iter().position(|&x| x == v).unwrap();
    for k in at(th.proj.omega_r)..=at(th.proj.w_qc) {
        for e in 0..weights.tensors[k].d.len() {
            let old = weights.tensors[k].d[e];
            let mut probe = |value: Real| {
                Rc::make_mut(&mut weights.tensors[k]).d[e] = value;
                let run = loss(&weights, &free);
                run.0.item(run.4)
            };
            let num = (probe(old + 1e-6) - probe(old - 1e-6)) / 2e-6;
            probe(old);
            let ana = grads.get(vars[k]).map_or(0.0, |g| g.d[e]);
            close(weights.specs[k].name, e, ana, num);
        }
    }
    for (i, name) in ["E", "H"].into_iter().enumerate() {
        for e in 0..free[i].d.len() {
            let old = free[i].d[e];
            let mut probe = |value: Real| {
                free[i].d[e] = value;
                let run = loss(&weights, &free);
                run.0.item(run.4)
            };
            let num = (probe(old + 1e-6) - probe(old - 1e-6)) / 2e-6;
            probe(old);
            let ana = grads.get(inputs[i]).map_or(0.0, |g| g.d[e]);
            close(name, e, ana, num);
        }
    }
}