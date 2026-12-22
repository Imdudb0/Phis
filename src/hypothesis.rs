//! ℋ_Θ (§2.3) : des statistiques causales de G(X) aux K_H hypothèses latentes.
//!
//! Le module ne reçoit que la trace (indices par ordre de première apparition,
//! donc S_A-invariants) : ni B_t ni X_t ne lui sont accessibles.

use std::rc::Rc;

use crate::config::Config;
use crate::mat::{Mat, Real};
use crate::nn::{self, HeadBias, Scope};
use crate::tape::{Tape, Var};
use crate::theta::HypP;

/// Sorties de ℋ_Θ.
#[derive(Clone, Copy, Debug)]
pub struct Hypotheses {
    /// E : h × d_h
    pub encoding: Var,
    /// s^obs : 1 × d_h
    pub summary: Var,
    /// H : K_H × d_h, ligne k = h^(k)
    pub latents: Var,
}

/// Φ0 (h × d_feat), sans aucun poids. u_τ étant one-hot à l'indice
/// `trace[τ]`, chaque produit scalaire du §2.3 est pris sous sa forme creuse.
pub fn stencil(trace: &[u8], m_lag: usize) -> Mat {
    let c_sym = trace.iter().max().map_or(0, |&k| usize::from(k) + 1);
    let mut total = vec![0usize; c_sym];
    trace.iter().for_each(|&k| total[usize::from(k)] += 1);
    let mut cnt = vec![0usize; c_sym];
    let mut last = vec![0usize; c_sym];
    let (mut run, mut distinct) = (0usize, 0usize);
    let h = trace.len().max(1) as Real;
    let mut phi = Mat::zeros(trace.len(), m_lag + 8);
    for (i, &x) in trace.iter().enumerate() {
        let (k, tau) = (usize::from(x), i + 1);
        let first = cnt[k] == 0;
        distinct += usize::from(first);
        run = if i > 0 && trace[i - 1] == x { run + 1 } else { 1 };
        let gap = if first { 0 } else { tau - last[k] };
        let row = phi.row_mut(i);
        for lag in 1..=m_lag.min(i) {
            row[lag - 1] = if trace[i - lag] == x { 1.0 } else { 0.0 };
        }
        row[m_lag..].copy_from_slice(&[
            if first { 1.0 } else { 0.0 },
            cnt[k] as Real / i.max(1) as Real,
            total[k] as Real / h,
            run as Real / (run + 1) as Real,
            gap as Real / h,
            gap as Real / (gap + 1) as Real,
            tau as Real / h,
            distinct as Real / c_sym as Real,
        ]);
        cnt[k] += 1;
        last[k] = tau;
    }
    phi
}

/// Δ : une ligne par écart k = i − j ∈ [1−h, h−1], dans [−1, 1]^{1+S_pos}.
fn relative_coords(len: usize, s_pos: usize) -> Mat {
    let half: Real = 0.5;
    Mat::from_fn(2 * len - 1, 1 + s_pos, |row, s| {
        let k = row as Real - (len - 1) as Real;
        match s {
            0 => k / len as Real,
            _ => (k * half.powi(s as i32 - 1)).tanh(),
        }
    })
}

/// (E, s^obs, H) à partir de la trace ; `lesson` (1 × d_les) vaut 0 si absente.
pub fn hypothesize(
    t: &Tape,
    p: &HypP<Var>,
    cfg: &Config,
    trace: &[u8],
    lesson: Option<Var>,
) -> Hypotheses {
    let a = cfg.arch;
    let eps = cfg.hp.eps as Real;
    if trace.is_empty() {
        let zeros = |r: usize, c: usize| t.constant(Mat::zeros(r, c));
        return Hypotheses {
            encoding: zeros(0, a.d_h),
            summary: zeros(1, a.d_h),
            latents: zeros(a.k_h, a.d_h),
        };
    }

    // Étape 1 : stencil causal. Étape 2 : encodeur augmenté de Gram.
    let shared: Rc<[u8]> = trace.into();
    let coords = t.constant(relative_coords(trace.len(), a.s_pos));
    let phi = t.constant(stencil(trace, a.m_lag));
    let mut e = t.affine(phi, p.w_in, p.b_in);
    for layer in &p.enc {
        let heads = layer
            .heads
            .iter()
            .map(|head| HeadBias {
                offsets: nn::mlp(t, &head.psi, coords),
                lambda_g: head.lambda_g,
                lambda_1: head.lambda_1,
            })
            .collect();
        let scope = Scope::Relational { trace: Rc::clone(&shared), heads };
        let attended = nn::mha(t, &layer.mha, e, e, a.n_heads, scope);
        let x = t.rms_norm(t.add(e, attended), layer.gamma1, eps);
        e = t.rms_norm(t.add(x, nn::mlp(t, &layer.ffn, x)), layer.gamma2, eps);
    }
    let summary = t.scale(t.sum_rows(e), 1.0 / trace.len() as Real);

    // Étape 3 : K_H requêtes latentes raffinées sur E.
    let mut q = match lesson {
        Some(l) => t.add_row(p.q_hyp, t.matmul(l, p.w_les)),
        None => p.q_hyp,
    };
    for layer in &p.refine {
        let cross = nn::mha(t, &layer.cross, q, e, a.n_heads, Scope::Full);
        let x = t.rms_norm(t.add(q, cross), layer.gamma1, eps);
        let own = nn::mha(t, &layer.self_att, x, x, a.n_heads, Scope::Full);
        q = t.rms_norm(t.add(x, own), layer.gamma2, eps);
    }
    let latents = t.rms_norm(t.add(q, nn::mlp(t, &p.ffn, q)), p.gamma, eps);

    Hypotheses { encoding: e, summary, latents }
}