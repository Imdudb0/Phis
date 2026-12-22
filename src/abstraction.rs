//! ℛ_Θ (§2.7) : abstraction méta-relationnelle d'une trace U (L × c), observée
//! ou relue. Par le Lemme 2.1(2), ℛ(U·B) = ℛ(U) : B n'entre jamais ici.

use crate::config::Config;
use crate::mat::{Mat, Real};
use crate::nn;
use crate::tape::{Tape, Var};
use crate::theta::AbsP;

/// ℛ_Θ(U) : 1 × d_R, nul pour une trace vide.
pub fn embed(t: &Tape, p: &AbsP<Var>, cfg: &Config, u: Var) -> Var {
    let (len, c) = t.shape(u);
    if len == 0 || c == 0 {
        return t.constant(Mat::zeros(1, cfg.arch.d_abs));
    }
    let psi = features(t, p, cfg, u);
    let deep = t.affine(t.gelu(t.affine(psi, p.w1, p.b1)), p.w2, p.b2);
    let out = t.add(t.matmul(psi, p.w0), deep);
    t.rms_norm(out, p.gamma, cfg.hp.eps as Real)
}

/// d_R(z, z') = ‖z − z'‖ / √d_R
pub fn distance(t: &Tape, a: Var, b: Var) -> Var {
    let width = t.shape(a).1 as Real;
    t.scale(t.norm(t.sub(a, b)), width.sqrt().recip())
}

/// ψ(U) : 1 × d_ψ. Aucun poids n'est indexé sur L ni sur c.
fn features(t: &Tape, p: &AbsP<Var>, cfg: &Config, u: Var) -> Var {
    let a = cfg.arch;
    let len = t.shape(u).0;
    let inv = (len as Real).recip();
    let tau_h = cfg.hp.tau_h as Real;

    // (1) auto-égalités x_τ·x_{τ−k} : moyennes ici, ligne par ligne en (4)
    let lags: Vec<Var> = (1..=a.m_lag).map(|k| t.row_dot(u, t.shift_rows(u, k))).collect();
    let mut psi: Vec<Var> = lags
        .iter()
        .zip(1..)
        .map(|(&eq, k)| {
            let weight = if k < len { ((len - k) as Real).recip() } else { 0.0 };
            t.scale(t.sum(eq), weight)
        })
        .collect();

    // (2) marginale v : moments, diversité, constance
    let v = t.scale(t.sum_rows(u), inv);
    let v2 = t.square(v);
    let count = t.sum(t.heaviside_st(v, tau_h));
    let several = t.heaviside_st(t.offset(count, -1.5), tau_h);
    psi.extend([
        t.sum(v2),
        t.sum(t.mul(v2, v)),
        t.sum(t.square(v2)),
        t.max_all(v, None),
        t.scale(count, inv),
        t.offset(t.neg(several), 1.0),
    ]);

    // (3) corrélations de position DCT-II
    let waves = Mat::from_fn(len, a.b_pos, |i, s| {
        let angle = std::f64::consts::PI * (s * (2 * i + 1)) as f64 / (2 * len) as f64;
        (angle.cos() / len as f64) as Real
    });
    let modes = t.t_matmul(t.constant(waves), u);
    let corr = t.matmul_t(modes, modes);
    let n = a.b_pos;
    let upper: Vec<usize> = (0..n).flat_map(|i| (i..n).map(move |j| i * n + j)).collect();
    psi.push(t.transpose(t.take(corr, upper)));

    // (4) pooling relationnel appris
    let seen = t.row_dot(u, t.prefix_sum_rows(u));
    let first = t.heaviside_st(t.offset(t.neg(seen), 0.5), tau_h);
    let earlier = Mat::from_fn(len, 1, |i, _| (i.max(1) as Real).recip());
    let share = t.mul(seen, t.constant(earlier));
    let rank = t.constant(Mat::from_fn(len, 1, |i, _| (i + 1) as Real * inv));
    let mut rows = lags;
    rows.extend([first, share, t.matmul_t(u, v), rank]);
    let rel = nn::mlp(t, &p.rel, t.concat_cols(&rows));
    let by_channel = t.transpose(rel);
    let weights = t.softmax_rows(by_channel, None, (cfg.hp.alpha_mp as Real).recip());
    psi.push(t.scale(t.sum_rows(rel), inv));
    psi.push(t.transpose(t.row_dot(weights, by_channel)));
    t.concat_cols(&psi)
}