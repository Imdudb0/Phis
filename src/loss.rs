use crate::ALPHABET_SIZE;
use crate::config::{InfHparams, RamLayout, TrainHparams};
use crate::data::SeqSample;
use crate::mod_g::{g_bwd, g_fwd};
use crate::mod_h::{h_bwd, h_fwd};
use crate::mod_lambda::{build_critic_input, critic_bwd, critic_fwd, l2_diff};
use crate::mod_out::{out_bwd, out_fwd};
use crate::mod_pi::{pi_bwd, pi_fwd};
use crate::mod_r::{r_bwd, r_fwd};
use crate::mod_reabd::{build_delta_diag, lesson_bwd, lesson_fwd};
use crate::mod_rec::{rec_bwd_ckpt, rec_fwd_ckpt};
use crate::params::Theta;
use crate::rng::Rng;
use crate::tensor::{relu, sigmoid};

/// Rapport détaillé des composantes de perte endogène (strictement sans MDL).
#[derive(Clone, Copy, Debug, Default)]
pub struct LossReport {
    pub total: f64,
    pub l_fit: f64,
    pub p_nt1: f64,
    pub l_anti: f64,
    pub l_sep: f64,
    pub l_val: f64,
    pub l_dec: f64,
    pub l_rev_dyn: f64,
    pub l_rb_fit: f64,
    pub l_cons: f64,
    pub l_grow: f64,
}

impl LossReport {
    pub fn add_scaled(&mut self, other: &LossReport, scale: f64) {
        self.total += scale * other.total;
        self.l_fit += scale * other.l_fit;
        self.p_nt1 += scale * other.p_nt1;
        self.l_anti += scale * other.l_anti;
        self.l_sep += scale * other.l_sep;
        self.l_val += scale * other.l_val;
        self.l_dec += scale * other.l_dec;
        self.l_rev_dyn += scale * other.l_rev_dyn;
        self.l_rb_fit += scale * other.l_rb_fit;
        self.l_cons += scale * other.l_cons;
        self.l_grow += scale * other.l_grow;
    }
}

/// Pénalité anti-effondrement variance + covariance hors-diagonale sur un batch de vecteurs r (B x d_R).
pub fn l_anti_batch(r_batch: &[Vec<f64>], gamma_0: f64, eps: f64) -> (f64, Vec<Vec<f64>>) {
    let b = r_batch.len();
    if b < 2 {
        return (0.0, vec![vec![0.0; r_batch.first().map_or(0, |v| v.len())]; b]);
    }
    let dr = r_batch[0].len();
    if dr < 2 {
        return (0.0, vec![vec![0.0; dr]; b]);
    }
    let inv_b = 1.0 / (b as f64);
    let mut mean = vec![0.0; dr];
    for row in r_batch {
        for j in 0..dr {
            mean[j] += row[j];
        }
    }
    for j in 0..dr {
        mean[j] *= inv_b;
    }
    let mut var = vec![0.0; dr];
    let mut std = vec![0.0; dr];
    for row in r_batch {
        for j in 0..dr {
            let d = row[j] - mean[j];
            var[j] += d * d;
        }
    }
    let mut loss_var = 0.0;
    for j in 0..dr {
        var[j] *= inv_b;
        std[j] = (var[j] + eps).sqrt();
        loss_var += relu(gamma_0 - std[j]);
    }
    loss_var /= dr as f64;

    let mut grads = vec![vec![0.0; dr]; b];
    let scale_var = -1.0 / ((dr as f64) * (b as f64));
    for i in 0..b {
        for j in 0..dr {
            if gamma_0 > std[j] {
                grads[i][j] += scale_var * (r_batch[i][j] - mean[j]) / std[j];
            }
        }
    }

    let denom_cov = (dr * (dr - 1)) as f64;
    let mut loss_cov = 0.0;
    for j in 0..dr {
        for k in 0..dr {
            if j == k {
                continue;
            }
            let mut cov = 0.0;
            for i in 0..b {
                cov += (r_batch[i][j] - mean[j]) * (r_batch[i][k] - mean[k]);
            }
            cov *= inv_b;
            loss_cov += cov * cov;
            let dc = (2.0 * cov / denom_cov) * inv_b;
            for i in 0..b {
                grads[i][j] += dc * (r_batch[i][k] - mean[k]);
                grads[i][k] += dc * (r_batch[i][j] - mean[j]);
            }
        }
    }
    loss_cov /= denom_cov;
    (loss_var + loss_cov, grads)
}

/// Passe d'entraînement complète différentiable (forward + backward exact) sur un échantillon
/// et son pair (même famille / permutation S_A ou famille différente / rupture).
/// Accumule les gradients exacts dans `grad` (séparé de `&Theta`).
pub fn train_step_sample(
    theta: &Theta,
    inf: &InfHparams,
    hp: &TrainHparams,
    ram: &RamLayout,
    sample: &SeqSample,
    pair_sample: &SeqSample,
    same_family_pair: bool,
    tau_g: f64,
    tau_s: f64,
    rng: &mut Rng,
    grad: &mut Theta,
    weight: f64,
) -> (LossReport, Vec<f64>) {
    let arch = &theta.arch;
    let mut rep = LossReport::default();
    let len = sample.bytes.len();
    let split = (len / 2).max(2).min(len.saturating_sub(2));
    let ctx_bytes = &sample.bytes[..split];
    let ctx_brk = &sample.nu_brk[..split];
    let fut_bytes = &sample.bytes[split..];
    let h_len = fut_bytes.len();

    // 1. H_Theta (leçon nulle)
    let les_zero = vec![0.0; arch.d_les];
    let (h_out, h_cache) = h_fwd(theta, ctx_bytes, ctx_brk, &les_zero, inf.eps);

    let mut h_bar = vec![0.0; arch.d_h];
    let inv_kh = 1.0 / (arch.k_h as f64);
    for k in 0..arch.k_h {
        for j in 0..arch.d_h {
            h_bar[j] += h_out.h_mat[k * arch.d_h + j] * inv_kh;
        }
    }

    // 2. G_Theta (neurogenèse + L_grow)
    let (g_out, g_cache) = g_fwd(theta, &h_bar, 0, 0, 0, 0, ram, hp.b_ram, ram.beta_work_res(arch));
    let l_grow = relu(hp.eps_gr - g_out.delta_r_soft) + relu(hp.eps_gr - g_out.delta_c_soft);
    rep.l_grow = l_grow;
    let r_cap = (g_out.g_r + 2).clamp(2, 6);

    // 3. Pi_Theta (sur toutes les hypothèses pour L_cons, propagation complète sur k*)
    let mut pi_outs = Vec::with_capacity(arch.k_h);
    let mut pi_caches = Vec::with_capacity(arch.k_h);
    let mut out_results = Vec::with_capacity(arch.k_h);
    let mut ckpts = Vec::with_capacity(arch.k_h);
    let mut mean_nlls = Vec::with_capacity(arch.k_h);

    for k in 0..arch.k_h {
        let hk = &h_out.h_mat[k * arch.d_h..(k + 1) * arch.d_h];
        let (po, pc) = pi_fwd(theta, hk, &h_out.z_enc, ctx_bytes, r_cap, tau_s, tau_g, inf.eps, Some(rng));
        let ores = out_fwd(arch.k_f, arch.d, &po);
        let ck = rec_fwd_ckpt(
            theta,
            &ores.m_rel.s_mat,
            &ores.m_rel.f_mats,
            &ores.m_rel.b_mat,
            &ores.c_mat,
            ores.m_rel.rho,
            ores.m_rel.ell_c,
            fut_bytes,
            inf.eps,
        );
        let mn = if h_len > 0 {
            ck.nlls.iter().sum::<f64>() / (h_len as f64)
        } else {
            -inf.eps.ln()
        };
        mean_nlls.push(mn);
        pi_outs.push(po);
        pi_caches.push(pc);
        out_results.push(ores);
        ckpts.push(ck);
    }

    // Sélection de la meilleure hypothèse k* (argmin NLL)
    let mut k_star = 0usize;
    for k in 1..arch.k_h {
        if mean_nlls[k] < mean_nlls[k_star] {
            k_star = k;
        }
    }

    // L_cons : marge souple entre k* et les autres hypothèses
    let mut l_cons = 0.0;
    let mut d_mn_cons = vec![0.0; arch.k_h];
    if arch.k_h > 1 {
        let scale_c = hp.lambda_cons / ((arch.k_h - 1) as f64);
        for k in 0..arch.k_h {
            if k == k_star {
                continue;
            }
            let diff = mean_nlls[k] - mean_nlls[k_star];
            if hp.m_sigma > diff {
                l_cons += hp.m_sigma - diff;
                d_mn_cons[k_star] += scale_c;
                d_mn_cons[k] -= scale_c;
            }
        }
        l_cons /= (arch.k_h - 1) as f64;
    }
    rep.l_cons = l_cons;

    let ores_s = &out_results[k_star];
    let ck_s = &ckpts[k_star];
    let rho = ores_s.m_rel.rho;
    let ell_c = ores_s.m_rel.ell_c;

    // 4. L_fit & P_NT1 sur le futur (sans aucune pénalité MDL)
    let inv_h = if h_len > 0 { 1.0 / (h_len as f64) } else { 0.0 };
    let mut l_fit = 0.0;
    let mut p_nt1 = 0.0;
    let mut dnlls = vec![0.0; h_len];
    let mut de_bases = vec![0.0; h_len];
    let mut dp_hats = vec![[0.0; ALPHABET_SIZE]; h_len];

    // Seuls les échantillons structurés portent L_fit + P_NT1 strict (§3.1 / §4.3)
    let fit_mask = if sample.is_structured { 1.0 } else { 0.25 };
    for t in 0..h_len {
        l_fit += ck_s.nlls[t];
        let x_t = fut_bytes[t] as usize;
        let p_x = ck_s.p_hats[t][x_t];
        let hing = relu(inf.mu_0 - p_x);
        p_nt1 += hing + hp.eta_exp * ck_s.e_bases[t];

        dnlls[t] = weight * (fit_mask * inv_h + d_mn_cons[k_star] * inv_h);
        if sample.is_structured {
            if inf.mu_0 > p_x {
                dp_hats[t][x_t] -= weight * hp.lambda_nt1 * inv_h;
            }
            de_bases[t] = weight * hp.lambda_nt1 * hp.eta_exp * inv_h;
        }
    }
    l_fit *= inv_h;
    p_nt1 *= if sample.is_structured { inv_h } else { 0.0 };
    rep.l_fit = fit_mask * l_fit;
    rep.p_nt1 = p_nt1;

    // 5. R_Theta sur sample et sur pair_sample (pour L_R_sep et L_rev_dyn)
    let (r_cur, r_cache) = r_fwd(theta, &ores_s.m_rel, &sample.bytes, inf.eps);
    let (r_pair, r_pair_cache) = r_fwd(theta, &ores_s.m_rel, &pair_sample.bytes, inf.eps);
    let r_prev_zero = vec![0.0; arch.d_r_abs];

    let dist_pair = l2_diff(&r_cur, &r_pair);
    let mut l_sep = 0.0;
    let mut l_rev_dyn = 0.0;
    let mut dr_cur = vec![0.0; arch.d_r_abs];
    let mut dr_pair = vec![0.0; arch.d_r_abs];

    if same_family_pair {
        l_sep = dist_pair * dist_pair;
        let sc = weight * hp.lambda_sep * 2.0;
        for j in 0..arch.d_r_abs {
            let d = r_cur[j] - r_pair[j];
            dr_cur[j] += sc * d;
            dr_pair[j] -= sc * d;
        }
        // Invariance sous même structure : delta_r <= eps_r
        if dist_pair > inf.eps_r {
            l_rev_dyn = relu(dist_pair - inf.eps_r);
            let sc_r = weight * hp.lambda_rev_dyn / (dist_pair + inf.eps);
            for j in 0..arch.d_r_abs {
                let d = r_cur[j] - r_pair[j];
                dr_cur[j] += sc_r * d;
                dr_pair[j] -= sc_r * d;
            }
        }
    } else {
        if hp.m_r > dist_pair {
            let diff = hp.m_r - dist_pair;
            l_sep = diff * diff;
            let sc = -weight * hp.lambda_sep * 2.0 * diff / (dist_pair + inf.eps);
            for j in 0..arch.d_r_abs {
                let d = r_cur[j] - r_pair[j];
                dr_cur[j] += sc * d;
                dr_pair[j] -= sc * d;
            }
        }
        if inf.eps_r > dist_pair {
            l_rev_dyn = inf.eps_r - dist_pair;
            let sc_r = -weight * hp.lambda_rev_dyn / (dist_pair + inf.eps);
            for j in 0..arch.d_r_abs {
                let d = r_cur[j] - r_pair[j];
                dr_cur[j] += sc_r * d;
                dr_pair[j] -= sc_r * d;
            }
        }
    }
    rep.l_sep = l_sep;
    rep.l_rev_dyn = l_rev_dyn;

    // 6. Critique V_Theta : L_val (BCE) + L_dec (M4 : sg(pi_t) !)
    let y_surv = if sample.is_structured { 1.0 } else { 0.0 };
    let s_norm = (rho as f64) / (rho as f64 + 1.0);
    let e_cur_norm = mean_nlls[k_star] / (1.0 + mean_nlls[k_star]);
    let z_v = build_critic_input(s_norm, e_cur_norm, 0.0, 0.0, &r_cur, &r_prev_zero);
    let (v_val, v_cache) = critic_fwd(theta, &z_v);
    let l_val = -(y_surv * (v_val + inf.eps).ln() + (1.0 - y_surv) * (1.0 - v_val + inf.eps).ln());
    // M4 : pi_t = sg(y_surv) fixé/détaché ; g_NT4_soft = sigmoid((tau_v - v) / tau_h)
    let g_nt4_soft = sigmoid((inf.tau_v - v_val) / inf.tau_h);
    let l_dec = hp.lambda_miss * y_surv * g_nt4_soft + hp.lambda_rev * (1.0 - y_surv) * (1.0 - g_nt4_soft);
    rep.l_val = l_val;
    rep.l_dec = l_dec;

    let dv_val = weight
        * (hp.lambda_val * (-(y_surv / (v_val + inf.eps)) + (1.0 - y_surv) / (1.0 - v_val + inf.eps))
            + (hp.lambda_rev * (1.0 - y_surv) - hp.lambda_miss * y_surv)
                * g_nt4_soft
                * (1.0 - g_nt4_soft)
                / inf.tau_h);
    let mut dz_v = vec![0.0; z_v.len()];
    critic_bwd(theta, &v_cache, dv_val, grad, &mut dz_v);
    for j in 0..arch.d_r_abs {
        dr_cur[j] += dz_v[4 + j] + dz_v[4 + 2 * arch.d_r_abs + j];
    }

    // 7. ReAbd (Lesson_Theta -> H_Theta -> Pi -> Out -> Rec) : L_rb_fit actif !
    let mut d_les_rb = vec![0.0; arch.d_les];
    let dd = build_delta_diag(
        mean_nlls[k_star],
        0.0,
        v_val,
        if mean_nlls[k_star] > 0.5 { 1.0 } else { 0.0 },
        if !same_family_pair { 1.0 } else { 0.0 },
        if v_val < inf.tau_v { 1.0 } else { 0.0 },
        &r_cur,
        &r_prev_zero,
    );
    let (les_re, les_cache) = lesson_fwd(theta, &dd);
    let (h2_out, h2_cache) = h_fwd(theta, ctx_bytes, ctx_brk, &les_re, inf.eps);
    let (p2_out, p2_cache) = pi_fwd(
        theta,
        &h2_out.h_mat[..arch.d_h],
        &h2_out.z_enc,
        ctx_bytes,
        r_cap,
        tau_s,
        tau_g,
        inf.eps,
        Some(rng),
    );
    let o2 = out_fwd(arch.k_f, arch.d, &p2_out);
    let ck2 = rec_fwd_ckpt(
        theta,
        &o2.m_rel.s_mat,
        &o2.m_rel.f_mats,
        &o2.m_rel.b_mat,
        &o2.c_mat,
        o2.m_rel.rho,
        o2.m_rel.ell_c,
        fut_bytes,
        inf.eps,
    );
    let mn2 = if h_len > 0 {
        ck2.nlls.iter().sum::<f64>() / (h_len as f64)
    } else {
        -inf.eps.ln()
    };
    let l_rb_fit = if sample.is_structured { mn2 } else { 0.0 };
    rep.l_rb_fit = l_rb_fit;

    if sample.is_structured && h_len > 0 {
        let dn2 = vec![weight * hp.lambda_rb * inv_h; h_len];
        let de2 = vec![0.0; h_len];
        let dp2 = vec![[0.0; ALPHABET_SIZE]; h_len];
        let ds2_fin = vec![0.0; o2.m_rel.rho * arch.d];
        let mut ds0_2 = vec![0.0; o2.m_rel.rho * arch.d];
        let mut df_2 = vec![0.0; arch.k_f * o2.m_rel.rho * o2.m_rel.rho];
        let mut db_2 = vec![0.0; o2.m_rel.rho * o2.m_rel.ell_c];
        let mut dc_2 = vec![0.0; o2.m_rel.ell_c * ALPHABET_SIZE];
        rec_bwd_ckpt(
            theta, &ck2, &o2.m_rel.f_mats, &o2.m_rel.b_mat, &o2.c_mat,
            o2.m_rel.rho, o2.m_rel.ell_c, fut_bytes, &ds2_fin, &dp2, &dn2, &de2,
            inf.eps, grad, &mut ds0_2, &mut df_2, &mut db_2, &mut dc_2,
        );
        let (dff2, dbf2, dsf2, dcf2) = out_bwd(
            arch.k_f, arch.d, o2.m_rel.rho, o2.m_rel.ell_c, o2.r_cap, o2.n_uniq,
            &df_2, &db_2, &ds0_2, &dc_2,
        );
        let mut dhk2 = vec![0.0; arch.d_h];
        let mut dz2 = vec![0.0; h2_out.z_enc.len()];
        pi_bwd(theta, &p2_cache, &dff2, &dbf2, &dsf2, &dcf2, &[], &[], grad, &mut dhk2, &mut dz2);
        let mut dh2_mat = vec![0.0; arch.k_h * arch.d_h];
        dh2_mat[..arch.d_h].copy_from_slice(&dhk2);
        h_bwd(theta, &h2_cache, &dh2_mat, &dz2, grad, &mut d_les_rb);
        let mut d_dd = vec![0.0; dd.len()];
        lesson_bwd(theta, &les_cache, &d_les_rb, grad, &mut d_dd);
    }

    // 8. Backward principal : Rec -> R -> Out -> Pi -> G -> H
    let mut ds0 = vec![0.0; rho * arch.d];
    let mut df = vec![0.0; arch.k_f * rho * rho];
    let mut db = vec![0.0; rho * ell_c];
    let mut dc = vec![0.0; ell_c * ALPHABET_SIZE];
    let ds_fin = vec![0.0; rho * arch.d];

    rec_bwd_ckpt(
        theta, ck_s, &ores_s.m_rel.f_mats, &ores_s.m_rel.b_mat, &ores_s.c_mat,
        rho, ell_c, fut_bytes, &ds_fin, &dp_hats, &dnlls, &de_bases,
        inf.eps, grad, &mut ds0, &mut df, &mut db, &mut dc,
    );

    r_bwd(theta, &r_cache, &dr_cur, grad, &mut df, &mut db, &mut ds0);
    r_bwd(theta, &r_pair_cache, &dr_pair, grad, &mut df, &mut db, &mut ds0);

    let (df_full, db_full, ds0_full, dc_full) = out_bwd(
        arch.k_f, arch.d, rho, ell_c, ores_s.r_cap, ores_s.n_uniq, &df, &db, &ds0, &dc,
    );

    let mut dh_mat = vec![0.0; arch.k_h * arch.d_h];
    let mut dz_enc = vec![0.0; h_out.z_enc.len()];
    let mut dhk_star = vec![0.0; arch.d_h];
    pi_bwd(theta, &pi_caches[k_star], &df_full, &db_full, &ds0_full, &dc_full, &[], &[], grad, &mut dhk_star, &mut dz_enc);
    for j in 0..arch.d_h {
        dh_mat[k_star * arch.d_h + j] += dhk_star[j];
    }

    // Propagation L_cons vers les hypothèses non sélectionnées k != k*
    if arch.k_h > 1 && h_len > 0 {
        for k in 0..arch.k_h {
            if k == k_star || d_mn_cons[k] == 0.0 {
                continue;
            }
            let ok = &out_results[k];
            let dn_k = vec![weight * d_mn_cons[k] * inv_h; h_len];
            let de_k = vec![0.0; h_len];
            let dp_k = vec![[0.0; ALPHABET_SIZE]; h_len];
            let ds_fin_k = vec![0.0; ok.m_rel.rho * arch.d];
            let mut ds0_k = vec![0.0; ok.m_rel.rho * arch.d];
            let mut df_k = vec![0.0; arch.k_f * ok.m_rel.rho * ok.m_rel.rho];
            let mut db_k = vec![0.0; ok.m_rel.rho * ok.m_rel.ell_c];
            let mut dc_k = vec![0.0; ok.m_rel.ell_c * ALPHABET_SIZE];
            rec_bwd_ckpt(
                theta, &ckpts[k], &ok.m_rel.f_mats, &ok.m_rel.b_mat, &ok.c_mat,
                ok.m_rel.rho, ok.m_rel.ell_c, fut_bytes, &ds_fin_k, &dp_k, &dn_k, &de_k,
                inf.eps, grad, &mut ds0_k, &mut df_k, &mut db_k, &mut dc_k,
            );
            let (dff_k, dbf_k, dsf_k, dcf_k) = out_bwd(
                arch.k_f, arch.d, ok.m_rel.rho, ok.m_rel.ell_c, ok.r_cap, ok.n_uniq,
                &df_k, &db_k, &ds0_k, &dc_k,
            );
            let mut dhk = vec![0.0; arch.d_h];
            pi_bwd(theta, &pi_caches[k], &dff_k, &dbf_k, &dsf_k, &dcf_k, &[], &[], grad, &mut dhk, &mut dz_enc);
            for j in 0..arch.d_h {
                dh_mat[k * arch.d_h + j] += dhk[j];
            }
        }
    }

    // L_grow backward vers Theta_G et h_bar
    let d_dr_soft = if g_out.delta_r_soft < hp.eps_gr {
        -weight * hp.lambda_grow
    } else {
        0.0
    };
    let d_dc_soft = if g_out.delta_c_soft < hp.eps_gr {
        -weight * hp.lambda_grow
    } else {
        0.0
    };
    let mut dh_bar = vec![0.0; arch.d_h];
    g_bwd(theta, &g_cache, d_dr_soft, d_dc_soft, &mut dh_bar, grad);
    for k in 0..arch.k_h {
        for j in 0..arch.d_h {
            dh_mat[k * arch.d_h + j] += dh_bar[j] * inv_kh;
        }
    }

    let mut d_les_dummy = vec![0.0; arch.d_les];
    h_bwd(theta, &h_cache, &dh_mat, &dz_enc, grad, &mut d_les_dummy);

    rep.total = rep.l_fit
        + hp.lambda_nt1 * rep.p_nt1
        + hp.lambda_sep * rep.l_sep
        + hp.lambda_val * rep.l_val
        + rep.l_dec
        + hp.lambda_rev_dyn * rep.l_rev_dyn
        + hp.lambda_rb * rep.l_rb_fit
        + hp.lambda_cons * rep.l_cons
        + hp.lambda_grow * rep.l_grow;

    let _ = pi_outs;
    (rep, r_cur)
}