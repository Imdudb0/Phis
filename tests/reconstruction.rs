//! Rec_Θ : adjoint explicite contre la même formule écrite avec les opérations
//! de la bande (T20), checkpoints, Moule engagé et `eval` (T14).

#[allow(dead_code)]
mod common;

use std::rc::Rc;

use common::weigh;
use phisharp::config::{Arch, Config};
use phisharp::hypothesis::hypothesize;
use phisharp::mat::{Mat, Real};
use phisharp::memory::Mold;
use phisharp::projection::{Mode, project};
use phisharp::reconstruction::{
    MoldVars, evaluate, rec_weights, segment_len, unroll, unroll_segmented,
};
use phisharp::rng::Rng;
use phisharp::tape::{Grads, Tape, Var, argmax, softmax_mat};
use phisharp::theta::{RecP, Weights};

const SMALL: Arch = Arch {
    d: 4, d_h: 8, n_heads: 2, d_abs: 4, d_r: 4, d_v: 4, d_les: 4, d_pos: 4,
    d_rb: 2, k_f: 2, k_h: 2, n_enc: 1, n_ref: 1, m_lag: 2, b_pos: 2, s_pos: 2,
};
const CFG: Config = Config { arch: SMALL, ..Config::REFERENCE };
const TOL: Real = if std::mem::size_of::<Real>() == 8 { 1e-9 } else { 1e-4 };
/// Slots et positions du Moule d'essai.
const R: usize = 4;
const C: usize = 5;

struct Fixture {
    t: Tape,
    rec: RecP<Var>,
    theta: Vec<Var>,
    ops: Vec<Var>,
    q: Var,
    s0: Var,
    m_r: Var,
    m_c: Var,
}

impl Fixture {
    /// Moule aléatoire : 3 slots actifs sur `R`, `open` positions sur `C`.
    fn new(seed: u64, open: usize) -> Self {
        let mut rng = Rng::new(seed);
        let weights = Weights::init(SMALL, &mut rng);
        let t = Tape::new();
        let (th, theta) = weights.bind(&t, true);
        let ops: Vec<Var> = (0..SMALL.k_f)
            .map(|_| t.param(softmax_mat(&rng.normal_mat(R, R, 1.0), None, 1.0)))
            .collect();
        let q = t.param(rng.normal_mat(R, C, 1.0));
        let s0 = t.param(rng.normal_mat(R, SMALL.d, 1.0));
        let head = |n: usize, k: usize| Mat::from_fn(n, 1, |i, _| if i < k { 1.0 } else { 0.0 });
        let m_r = t.param(head(R, 3));
        let m_c = t.param(head(C, open));
        Self { t, rec: th.rec, theta, ops, q, s0, m_r, m_c }
    }

    fn mold(&self) -> MoldVars<'_> {
        MoldVars { f: &self.ops, q: self.q, s0: self.s0, m_r: self.m_r, m_c: self.m_c }
    }

    /// Toutes les entrées dérivables hors m_c.
    fn inputs(&self) -> Vec<Var> {
        let mut all = self.theta.clone();
        all.extend(&self.ops);
        all.extend([self.q, self.s0, self.m_r]);
        all
    }
}

fn grad(grads: &Grads, t: &Tape, v: Var) -> Mat {
    let (r, c) = t.shape(v);
    grads.get(v).cloned().unwrap_or_else(|| Mat::zeros(r, c))
}

fn assert_close(what: &str, got: &[Real], want: &[Real]) {
    assert_eq!(got.len(), want.len(), "{what} : tailles");
    for (e, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= TOL * (1.0 + b.abs()), "{what} [{e}] : {a} au lieu de {b}");
    }
}

/// Changement de forme ligne-majeure, pour la seule formule de référence.
fn reshape(t: &Tape, x: Var, r: usize, c: usize) -> Var {
    let v = Mat::from_vec(r, c, t.value(x).d.clone());
    t.custom(&[x], v, |i, _, g| vec![Some(Mat::from_vec(i[0].r, i[0].c, g.d.clone()))])
}

/// Step_Θ récrit sans adjoint explicite.
fn plain_step(t: &Tape, p: &RecP<Var>, m: MoldVars<'_>, s: Var) -> Var {
    let (r, d) = t.shape(s);
    let mut y = vec![s];
    y.extend(m.f.iter().map(|&f| t.matmul(f, s)));
    let mut z = t.constant(Mat::zeros(r, d));
    for (ch, &ym) in p.channels.iter().zip(&y) {
        z = t.add(z, t.matmul(ym, ch.w_ctx));
    }
    let z = t.add_row(z, p.b_ctx);
    let hid = t.tanh(t.affine(z, p.w_z, p.b_z));
    // softmax sur les canaux : une ligne par entrée, une colonne par canal
    let logits: Vec<Var> = p
        .channels
        .iter()
        .map(|ch| t.take(t.affine(hid, ch.w_gamma, ch.b_gamma), (0..r * d).collect()))
        .collect();
    let probs = t.softmax_rows(t.concat_cols(&logits), None, 1.0);
    let mut mix = t.constant(Mat::zeros(r, d));
    for (k, &ym) in y.iter().enumerate() {
        let column = t.slice_cols(probs, k, 1);
        mix = t.add(mix, t.mul(reshape(t, column, r, d), ym));
    }
    let f = t.sigmoid(t.affine(hid, p.w_f, p.b_f));
    let i = t.sigmoid(t.affine(hid, p.w_i, p.b_i));
    let u = t.tanh(t.affine(hid, p.w_u, p.b_u));
    t.scale_rows(t.add(t.mul(f, mix), t.mul(i, u)), m.m_r)
}

/// A_rt de référence ; `noise = None` : mode doux, où m_c est dérivable.
fn plain_unroll(t: &Tape, p: &RecP<Var>, m: MoldVars<'_>, h: usize, noise: Option<&Mat>) -> Var {
    let tau = CFG.hp.tau_s as Real;
    let open = t.transpose(m.m_c);
    let mut s = m.s0;
    let mut rows = Vec::new();
    for pos in 0..h {
        let zeta = t.transpose(t.t_matmul(m.q, t.matmul(s, p.w_q)));
        rows.push(match noise {
            Some(g) => {
                let g = Mat::row_vec(g.row(pos));
                t.st_gumbel_rows(zeta, Some(&g), Some(&t.value(open)), tau)
            }
            None => {
                let w = t.mul(t.exp(t.scale(zeta, 1.0 / tau)), open);
                t.scale_by(w, t.exp(t.neg(t.ln_eps(t.sum(w), 0.0, 0.0))))
            }
        });
        if pos + 1 < h {
            s = plain_step(t, p, m, s);
        }
    }
    t.concat_rows(&rows)
}

#[test]
fn explicit_adjoint_matches_the_tape() {
    for (gumbel, open) in [(false, C), (false, 3), (true, C), (true, 3)] {
        for h in [1, 2, 7] {
            let x = Fixture::new(40 + h as u64, open);
            let t = &x.t;
            let mut rng = Rng::new(99);
            let noise = rng.clone().gumbel_mat(h, C);
            let mut mode = if gumbel { Mode::Gumbel(&mut rng) } else { Mode::Soft };
            let got = unroll(t, &x.rec, &CFG, x.mold(), h, &mut mode);
            let want = plain_unroll(t, &x.rec, x.mold(), h, gumbel.then_some(&noise));
            assert_close("A_rt", &t.value(got).d, &t.value(want).d);
            let (a, b) = (t.backward(weigh(t, got)), t.backward(weigh(t, want)));
            for (k, v) in x.inputs().into_iter().enumerate() {
                let what = format!("entrée {k}, h = {h}");
                assert_close(&what, &grad(&a, t, v).d, &grad(&b, t, v).d);
            }
            if !gumbel {
                // positions ouvertes : dérivée exacte ; fermées : substitut borné
                let (ga, gb) = (grad(&a, t, x.m_c), grad(&b, t, x.m_c));
                assert_close("m_c", &ga.d[..open], &gb.d[..open]);
            }
        }
    }
}

#[test]
fn checkpointing_is_bit_exact() {
    for h in [1, 2, 10, 37] {
        let run = |segment: usize| -> Vec<Mat> {
            let x = Fixture::new(50, 4);
            let mut rng = Rng::new(51);
            let mut mode = Mode::Gumbel(&mut rng);
            let a = unroll_segmented(&x.t, &x.rec, &CFG, x.mold(), h, &mut mode, segment);
            let g = x.t.backward(weigh(&x.t, a));
            x.inputs().into_iter().chain([x.m_c]).map(|v| grad(&g, &x.t, v)).collect()
        };
        let full = run(h);
        assert!(full.iter().flat_map(|m| &m.d).any(|&v| v != 0.0));
        assert_eq!(run(segment_len(h)), full, "h = {h}");
        assert_eq!(run(1), full, "h = {h}");
    }
}

/// Portes d'arrêt tranchées, pour que ρ < r et ℓ < c se produisent.
fn sharpen(w: &mut Weights) {
    let t = Tape::new();
    let (th, vars) = w.bind(&t, false);
    let at = |v: Var| vars.iter().position(|&x| x == v).expect("tenseur de Θ");
    for (gate, bias) in [(th.proj.w_sr, th.proj.b_sr), (th.proj.w_st, th.proj.b_st)] {
        Rc::make_mut(&mut w.tensors[at(gate)]).d.iter_mut().for_each(|x| *x *= 100.0);
        Rc::make_mut(&mut w.tensors[at(bias)]).d[0] = 0.0;
    }
}

/*#[test]
fn committed_mold_replays_the_candidate() {
    let trace = [0u8, 1, 2, 0, 1, 2, 0, 1];
    // lignes de B : l'octet que désigne chaque indice de la trace
    let symbols = *b"abc";
    let (h, mut checked) = (20, 0);
    for seed in 0..8 {
        let mut weights = Weights::init(SMALL, &mut Rng::new(60 + seed));
        // une graine sur deux avec des portes tranchées : étendues variables
        if seed % 2 == 0 {
            sharpen(&mut weights);
        }
        let w = rec_weights(&weights);
        let t = Tape::new();
        let (th, _) = weights.bind(&t, false);
        let hyp = hypothesize(&t, &th.hyp, &CFG, &trace, None);
        // c = 10 > h_vue − 1 = 7 : au moins trois colonnes de Q sont rognées
        for track in project(&t, &th.proj, &CFG, &hyp, &trace, (5, 10), &mut Mode::Hard) {
            let mold_vars = MoldVars::from(&track);
            let a_rt = t.value(unroll(&t, &th.rec, &CFG, mold_vars, h, &mut Mode::Hard));
            let f: Vec<Mat> = track.f.iter().map(|&v| Mat::clone(&t.value(v))).collect();
            let (q, s0) = (t.value(track.q), t.value(track.s0));
            let mold = Mold::trimmed(&f, &q, &s0, track.rho, track.ell, h);
            let pointers = t.value(track.pointers);
            let byte = |row: &[Real]| symbols[argmax(row, |_| true).expect("ligne vide")];
            let conclusion: Vec<u8> = (0..track.ell).map(|j| byte(pointers.row(j))).collect();
            // référence : Û = A_rt·C̃ sur les capacités complètes
            let u_hat = a_rt.matmul(&pointers);
            let read = if track.ell == 0 { 0 } else { h };
            let want: Vec<u8> = (0..read).map(|i| byte(u_hat.row(i))).collect();
            assert_eq!(evaluate(&w, &conclusion, &mold), want, "graine {seed}");
            checked += usize::from(track.ell > 0);
        }
    }
    assert!(checked > 0, "toutes les pistes sont vides");
}*/

/// Θ_Rec réglé à la main (Prop. 2.1(2)) : S_τ = F^(keep)·S_{τ−1}, portes saturées.
fn transport(w: &mut Weights, keep: usize) {
    let t = Tape::new();
    let (th, vars) = w.bind(&t, false);
    let at = |v: Var| vars.iter().position(|&x| x == v).expect("tenseur de Θ");
    for k in at(th.rec.channels[0].w_ctx)..=at(th.rec.w_q) {
        Rc::make_mut(&mut w.tensors[k]).d.fill(0.0);
    }
    let mut set = |v: Var, x: Real| Rc::make_mut(&mut w.tensors[at(v)]).d.fill(x);
    for (m, channel) in th.rec.channels.iter().enumerate() {
        set(channel.b_gamma, if m == keep { 40.0 } else { -40.0 });
    }
    set(th.rec.b_f, 40.0);
    set(th.rec.b_i, -40.0);
    // w_q = e_1
    Rc::make_mut(&mut w.tensors[at(th.rec.w_q)]).d[0] = 1.0;
}

/// Moule périodique de la Prop. 2.1(3) : F^(1) = P_p^cyc, S_0 = e_1·e_1ᵀ, Q = I_p.
fn periodic(p: usize, h_len: usize) -> Mold {
    let bit = |on: bool| -> Real { if on { 1.0 } else { 0.0 } };
    let mut f = vec![Mat::zeros(p, p); SMALL.k_f];
    f[0] = Mat::from_fn(p, p, |i, j| bit(i == (j + 1) % p));
    let q = Mat::from_fn(p, p, |i, j| bit(i == j));
    let s0 = Mat::from_fn(p, SMALL.d, |i, j| bit(i == 0 && j == 0));
    Mold { f, q, s0, h_len }
}

#[test]
fn periodic_law_is_replayed_exactly() {
    let mut weights = Weights::init(SMALL, &mut Rng::new(70));
    transport(&mut weights, 1);
    let w = rec_weights(&weights);
    assert_eq!(evaluate(&w, b"ab", &periodic(2, 8)), b"abababab");
    for p in [1, 3, 7, 16] {
        let conclusion: Vec<u8> = (b'a'..).take(p).collect();
        let want: Vec<u8> = conclusion.iter().copied().cycle().take(1000).collect();
        assert_eq!(evaluate(&w, &conclusion, &periodic(p, 1000)), want, "p = {p}");
    }
}