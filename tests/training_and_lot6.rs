//! Suite de tests d'integration et de verification analytique exacte (Lot 6) :
//! - Differences finies centrales (et droite exacte sur masque == 0) pour chaque bloc
//!   d'autodiff : tronc RAL^L (w_phi_zero vrai/faux, Eff/Cau), soft_mold, obs_lat,
//!   coherence reflexive C10.6(iii), softmax_tau et log-probabilites REINFORCE/LOO ;
//! - Exactitude de Gumbel-ST (reproductibilite + absence stricte de penalite MDL) ;
//! - Nombres de Bell B_{n,b}, K(M_c), optimum tabulaire T22.3, T24.1(c),
//!   chi-deux exact sur UniformLeaves, esperance exacte CRP(alpha), familles E3 ;
//! - Certificat L23.2 / P23.3 / integrite C23.4 (cas apparié et cas impossible) ;
//! - Gram dense P12.3(b) + spectre Jacobi exact + OLS log-log + SummaryStats ;
//! - Adam pur sans weight decay, boucle d'entrainement, batterie E2-E7 et roundtrip SHA-256.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use phisharp::autodiff::{
    gumbel_st_step, obs_lat_backward, obs_lat_forward, policy_logprob_logit_grads,
    reflexive_coherence_step, sample_policy_and_eval, soft_mold_backward, soft_mold_forward,
    softmax_tau, softmax_tau_backward, trunk_backward, trunk_forward_cached,
};
use phisharp::config::{ModelConfig, ModelFlags, PhiSpec, PhisError, ThetaLayout};
use phisharp::distributions::{
    bell_restricted_u128, canonicalize_bytes, injective_leaf_prob, k_total_u128, t22_3_optimum,
    EvalFamily, LeafDistribution, LeafSampler, Rng,
};
use phisharp::experiments::{
    compute_dense_gram_report, format_lot6_report_json, format_lot6_report_text, ols_log_log,
    run_e2_estimators, run_e3_extrapolation, run_e4_distributions, run_e5_certificate_sweep,
    run_e6_gram_and_invariants, run_e7_profiling, symmetric_jacobi_eigenvalues, E2Config, E3Config,
    E4Config, E5Config, E6Config, E7Config, Lot6Report, SummaryStats,
};
use phisharp::network::Role;
use phisharp::phis::PhisModel;
use phisharp::train::{
    build_eff_coords, build_equiv_relation, init_theta, theta_len_from_layout, train, AdamConfig,
    AdamState, EstimatorKind, HeadSchedule, RewardMode, TempSchedule, TrainConfig,
};

// ============================================================================
// [FRONTIERE LOT 1-5] : seuls constructeurs externes a la livraison 1/3-2/3.
// ============================================================================

fn make_cfg(
    d: usize,
    d_ff: usize,
    layers: usize,
    k_freqs: usize,
    m_c: usize,
    b: usize,
    n_bar: usize,
    lambda_bar: usize,
    w_phi_zero: bool,
    obs_gate: bool,
) -> ModelConfig {
    ModelConfig {
        d,
        d_ff,
        d_phi: 2 * k_freqs,
        layers,
        m_c,
        b,
        n_bar,
        lambda_bar,
        phi: PhiSpec::Fourier { k_freqs },
        flags: ModelFlags {
            w_phi_zero,
            obs_gate,
        },
    }
}

fn make_layout(cfg: &ModelConfig, h: usize) -> ThetaLayout {
    ThetaLayout::build(cfg, h).expect("ThetaLayout::build")
}

// ============================================================================
// Utilitaires de verification numerique stricte
// ============================================================================

fn close(analytic: f64, numeric: f64, abs_tol: f64, rel_tol: f64) -> bool {
    let diff = (analytic - numeric).abs();
    let scale = analytic.abs().max(numeric.abs());
    diff <= abs_tol.max(rel_tol * scale)
}

fn assert_grad_slice_fd<F>(
    label: &str,
    params: &mut [f64],
    analytic: &[f64],
    h: f64,
    abs_tol: f64,
    rel_tol: f64,
    mut eval: F,
) where
    F: FnMut(&[f64]) -> f64,
{
    assert_eq!(params.len(), analytic.len());
    for i in 0..params.len() {
        let orig = params[i];
        params[i] = orig + h;
        let fp = eval(params);
        params[i] = orig - h;
        let fm = eval(params);
        params[i] = orig;
        let fd = (fp - fm) / (2.0 * h);
        assert!(
            close(analytic[i], fd, abs_tol, rel_tol),
            "{label}[{i}]: analytic={:.10e}, fd={:.10e}, diff={:.3e}",
            analytic[i],
            fd,
            (analytic[i] - fd).abs()
        );
    }
}

fn unique_max_err_gap(mu_tau: &[f64], r_c: &[f64], r_t: &[f64], n_eff: usize, n_slots: usize) -> f64 {
    let mut m_mat = vec![0.0_f64; n_eff * n_slots];
    for p in 0..n_eff {
        for q in 0..n_slots {
            let mut acc = 0.0_f64;
            for k in 0..n_slots {
                acc += mu_tau[p * n_slots + k] * r_c[k * n_slots + q];
            }
            m_mat[p * n_slots + q] = acc;
        }
    }
    let mut mx = 0.0_f64;
    let mut mx_i = 0usize;
    let mut mx_j = 0usize;
    let mut errs = Vec::with_capacity(n_eff * n_eff);
    for p in 0..n_eff {
        for pp in 0..n_eff {
            let mut acc = 0.0_f64;
            for q in 0..n_slots {
                acc += m_mat[p * n_slots + q] * mu_tau[pp * n_slots + q];
            }
            let ae = (acc - r_t[p * n_eff + pp]).abs();
            errs.push((ae, p, pp));
            if ae > mx {
                mx = ae;
                mx_i = p;
                mx_j = pp;
            }
        }
    }
    let mut second = 0.0_f64;
    for &(ae, p, pp) in &errs {
        if (p == mx_i && pp == mx_j) || (p == mx_j && pp == mx_i) {
            continue;
        }
        if ae > second {
            second = ae;
        }
    }
    mx - second
}

fn make_weights(len: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.next_f64_signed(1.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

// ============================================================================
// 1. Verifications par differences finies de tous les blocs d'autodiff
// ============================================================================

#[test]
fn test_fd_trunk_backward_all_params_and_inputs_w_phi_zero_true() {
    let cfg = make_cfg(4, 6, 2, 2, 4, 4, 2, 2, true, true);
    let layout = make_layout(&cfg, 2);
    let mut theta = init_theta(&cfg, &layout, 101).unwrap();
    let eff = vec![0u8, 0, 1];
    let (_, mut r) = build_equiv_relation(&eff).unwrap();
    let coords = build_eff_coords(eff.len());
    let mut mask = vec![1.0_f64, 0.7, 0.4];
    let weights = make_weights(eff.len() * cfg.d, 202);

    let cache = trunk_forward_cached(&cfg, &layout, &theta, &r, &coords, &mask, Role::Eff).unwrap();
    let mut grad_theta = vec![0.0_f64; theta.len()];
    let (d_r, d_mask) = trunk_backward(&cfg, &layout, &theta, &cache, &weights, &mut grad_theta);

    let h = 1e-6;
    assert_grad_slice_fd(
        "trunk(w_phi_zero=true).theta",
        &mut theta,
        &grad_theta,
        h,
        1e-6,
        1e-5,
        |th| {
            let c = trunk_forward_cached(&cfg, &layout, th, &r, &coords, &mask, Role::Eff).unwrap();
            dot(&c.output, &weights)
        },
    );

    assert_grad_slice_fd("trunk.r", &mut r, &d_r, h, 1e-6, 1e-5, |rv| {
        let c = trunk_forward_cached(&cfg, &layout, &theta, rv, &coords, &mask, Role::Eff).unwrap();
        dot(&c.output, &weights)
    });

    assert_grad_slice_fd("trunk.mask_interior", &mut mask, &d_mask, h, 1e-6, 1e-5, |mv| {
        let c = trunk_forward_cached(&cfg, &layout, &theta, &r, &coords, mv, Role::Eff).unwrap();
        dot(&c.output, &weights)
    });

    // Branche exacte mask[q] == 0.0 (derivee a droite, car mask >= 0).
    let mask_zero = vec![1.0_f64, 0.0, 0.8];
    let cz = trunk_forward_cached(&cfg, &layout, &theta, &r, &coords, &mask_zero, Role::Eff).unwrap();
    let mut gz = vec![0.0_f64; theta.len()];
    let (_, d_mz) = trunk_backward(&cfg, &layout, &theta, &cz, &weights, &mut gz);
    let f0 = dot(&cz.output, &weights);
    let mut m_plus = mask_zero.clone();
    m_plus[1] = h;
    let fp = dot(
        &trunk_forward_cached(&cfg, &layout, &theta, &r, &coords, &m_plus, Role::Eff)
            .unwrap()
            .output,
        &weights,
    );
    let fd_right = (fp - f0) / h;
    assert!(
        close(d_mz[1], fd_right, 1e-4, 1e-3),
        "trunk.mask[1]==0: analytic={:.10e} fd_right={:.10e}",
        d_mz[1],
        fd_right
    );
}

#[test]
fn test_fd_trunk_backward_full_w_phi_and_full_gamma_cau() {
    let cfg = make_cfg(4, 5, 1, 2, 4, 4, 2, 2, false, true);
    let layout = make_layout(&cfg, 2);
    let mut theta = init_theta(&cfg, &layout, 303).unwrap();
    let eff = vec![0u8, 1, 0];
    let (_, r) = build_equiv_relation(&eff).unwrap();
    let coords: Vec<(usize, usize)> = (1..=3).map(|t| (1, t)).collect();
    let mask = vec![1.0_f64, 0.85, 0.6];
    let weights = make_weights(3 * cfg.d, 404);

    let cache = trunk_forward_cached(&cfg, &layout, &theta, &r, &coords, &mask, Role::Cau).unwrap();
    let mut grad_theta = vec![0.0_f64; theta.len()];
    let _ = trunk_backward(&cfg, &layout, &theta, &cache, &weights, &mut grad_theta);

    assert_grad_slice_fd(
        "trunk(w_phi_zero=false,Cau).theta",
        &mut theta,
        &grad_theta,
        1e-6,
        1e-6,
        1e-5,
        |th| {
            let c = trunk_forward_cached(&cfg, &layout, th, &r, &coords, &mask, Role::Cau).unwrap();
            dot(&c.output, &weights)
        },
    );
    if let Some(s) = layout.w_phi {
        let g_norm2: f64 = grad_theta[s.offset..s.end()].iter().map(|v| v * v).sum();
        assert!(g_norm2 > 0.0, "w_phi doit recevoir un gradient non nul");
    }
}

#[test]
fn test_fd_soft_mold_backward_all_params_and_inputs() {
    let cfg = make_cfg(4, 6, 1, 2, 4, 4, 2, 2, true, true);
    let layout = make_layout(&cfg, 2);
    let mut theta = init_theta(&cfg, &layout, 505).unwrap();
    let n_eff = 3usize;
    let n_slots = 3usize;
    let (_, r_target) = build_equiv_relation(&[0u8, 0, 1]).unwrap();
    let (_, mut r_c) = build_equiv_relation(&[0u8, 1, 2]).unwrap();
    let mut h_c = make_weights(n_slots * cfg.d, 606);
    let mut mask_c = vec![1.0_f64, 0.75, 0.5];
    let target_coords = build_eff_coords(n_eff);
    let tau = 0.6;

    let eval = soft_mold_forward(
        &cfg,
        &layout,
        &theta,
        &h_c,
        &r_c,
        &mask_c,
        n_slots,
        &r_target,
        &target_coords,
        tau,
    )
    .unwrap();
    let gap = unique_max_err_gap(&eval.mu_tau, &r_c, &r_target, n_eff, n_slots);
    assert!(
        gap > 1e-4,
        "ecart trop faible ({gap}) au maximum de |E| pour tester par FD centrale"
    );

    let mut grad_theta = vec![0.0_f64; theta.len()];
    let (d_h_c, d_r_c, d_mask_c) =
        soft_mold_backward(&cfg, &layout, &theta, &h_c, &eval, 1.0, &mut grad_theta);

    let h = 1e-6;
    assert_grad_slice_fd("soft_mold.theta", &mut theta, &grad_theta, h, 1e-6, 1e-5, |th| {
        soft_mold_forward(
            &cfg,
            &layout,
            th,
            &h_c,
            &r_c,
            &mask_c,
            n_slots,
            &r_target,
            &target_coords,
            tau,
        )
        .unwrap()
        .d_tau
    });
    assert_grad_slice_fd("soft_mold.h_c", &mut h_c, &d_h_c, h, 1e-6, 1e-5, |hv| {
        soft_mold_forward(
            &cfg,
            &layout,
            &theta,
            hv,
            &r_c,
            &mask_c,
            n_slots,
            &r_target,
            &target_coords,
            tau,
        )
        .unwrap()
        .d_tau
    });
    assert_grad_slice_fd("soft_mold.r_c", &mut r_c, &d_r_c, h, 1e-6, 1e-5, |rv| {
        soft_mold_forward(
            &cfg,
            &layout,
            &theta,
            &h_c,
            rv,
            &mask_c,
            n_slots,
            &r_target,
            &target_coords,
            tau,
        )
        .unwrap()
        .d_tau
    });
    assert_grad_slice_fd(
        "soft_mold.mask_c_interior",
        &mut mask_c,
        &d_mask_c,
        h,
        1e-6,
        1e-5,
        |mv| {
            soft_mold_forward(
                &cfg,
                &layout,
                &theta,
                &h_c,
                &r_c,
                mv,
                n_slots,
                &r_target,
                &target_coords,
                tau,
            )
            .unwrap()
            .d_tau
        },
    );

    // Verification de mask_c[q] == 0.0 (sans saut discret de phase : gamma_phase neutralise si present).
    if let Some(gp_idx) = layout.gamma_phase {
        theta[gp_idx] = 0.0;
    }
    let m0 = vec![1.0_f64, 0.0, 0.8];
    let e0 = soft_mold_forward(
        &cfg,
        &layout,
        &theta,
        &h_c,
        &r_c,
        &m0,
        n_slots,
        &r_target,
        &target_coords,
        tau,
    )
    .unwrap();
    if unique_max_err_gap(&e0.mu_tau, &r_c, &r_target, n_eff, n_slots) > 1e-4 {
        let mut g0 = vec![0.0_f64; theta.len()];
        let (_, _, dm0) = soft_mold_backward(&cfg, &layout, &theta, &h_c, &e0, 1.0, &mut g0);
        let mut mp = m0.clone();
        mp[1] = h;
        let ep = soft_mold_forward(
            &cfg,
            &layout,
            &theta,
            &h_c,
            &r_c,
            &mp,
            n_slots,
            &r_target,
            &target_coords,
            tau,
        )
        .unwrap();
        let fd_right = (ep.d_tau - e0.d_tau) / h;
        assert!(
            close(dm0[1], fd_right, 1e-4, 1e-3),
            "soft_mold.mask_c[1]==0: analytic={:.10e} fd_right={:.10e}",
            dm0[1],
            fd_right
        );
    }
}

#[test]
fn test_fd_obs_lat_backward_all_params_and_h_eff() {
    let cfg = make_cfg(4, 6, 1, 2, 4, 4, 2, 3, true, true);
    let layout = make_layout(&cfg, 2);
    let mut theta = init_theta(&cfg, &layout, 707).unwrap();
    let n = 3usize;
    let (_, r_eff) = build_equiv_relation(&[0u8, 1, 0]).unwrap();
    let mut h_eff = make_weights(n * cfg.d, 808);
    let head_idx = 1usize;

    let d_psi = make_weights(n * n, 909);
    let d_n = make_weights(cfg.n_bar + 1, 1010);
    let d_z = make_weights(cfg.n_bar * cfg.lambda_bar, 1111);

    let obs = obs_lat_forward(&cfg, &layout, &theta, &h_eff, &r_eff, n, head_idx);
    let mut grad_theta = vec![0.0_f64; theta.len()];
    let d_h_eff = obs_lat_backward(
        &cfg,
        &layout,
        &theta,
        &h_eff,
        &r_eff,
        &obs,
        head_idx,
        &d_psi,
        &d_n,
        &d_z,
        &mut grad_theta,
    );

    // La tete non selectionnee (head 0) doit avoir un gradient exactement nul.
    let eh0 = layout.e_h.offset;
    for j in 0..cfg.d {
        assert_eq!(grad_theta[eh0 + j], 0.0, "e_h[head 0][{j}] doit valoir 0");
    }

    assert_grad_slice_fd("obs_lat.theta", &mut theta, &grad_theta, 1e-6, 1e-6, 1e-5, |th| {
        let c = obs_lat_forward(&cfg, &layout, th, &h_eff, &r_eff, n, head_idx);
        dot(&c.psi_logits, &d_psi) + dot(&c.n_logits, &d_n) + dot(&c.z_logits, &d_z)
    });
    assert_grad_slice_fd("obs_lat.h_eff", &mut h_eff, &d_h_eff, 1e-6, 1e-6, 1e-5, |hv| {
        let c = obs_lat_forward(&cfg, &layout, &theta, hv, &r_eff, n, head_idx);
        dot(&c.psi_logits, &d_psi) + dot(&c.n_logits, &d_n) + dot(&c.z_logits, &d_z)
    });
}

#[test]
fn test_fd_end_to_end_mold_via_cause_trunk_and_reflexive_step() {
    let cfg = make_cfg(4, 5, 1, 2, 4, 4, 2, 2, true, true);
    let layout = make_layout(&cfg, 2);
    let mut theta = init_theta(&cfg, &layout, 1212).unwrap();
    let eff = vec![0u8, 0, 1];
    let (_, r_target) = build_equiv_relation(&eff).unwrap();
    let target_coords = build_eff_coords(eff.len());
    let (r_c_u8, r_c_f64) = build_equiv_relation(&[0u8, 1, 2]).unwrap();
    let cause_coords: Vec<(usize, usize)> = (1..=3).map(|t| (1, t)).collect();
    let mask_c = vec![1.0_f64; 3];
    let tau = 0.65;

    let h_c = trunk_forward_cached(&cfg, &layout, &theta, &r_c_f64, &cause_coords, &mask_c, Role::Cau)
        .unwrap();
    let eval = soft_mold_forward(
        &cfg,
        &layout,
        &theta,
        &h_c.output,
        &r_c_f64,
        &mask_c,
        3,
        &r_target,
        &target_coords,
        tau,
    )
    .unwrap();
    assert!(unique_max_err_gap(&eval.mu_tau, &r_c_f64, &r_target, 3, 3) > 1e-4);

    let mut grad_e2e = vec![0.0_f64; theta.len()];
    let (d_h_c, _, _) =
        soft_mold_backward(&cfg, &layout, &theta, &h_c.output, &eval, 1.0, &mut grad_e2e);
    let _ = trunk_backward(&cfg, &layout, &theta, &h_c, &d_h_c, &mut grad_e2e);

    assert_grad_slice_fd("e2e_cau_mold.theta", &mut theta, &grad_e2e, 1e-6, 1e-6, 1e-5, |th| {
        let hc = trunk_forward_cached(&cfg, &layout, th, &r_c_f64, &cause_coords, &mask_c, Role::Cau)
            .unwrap();
        soft_mold_forward(
            &cfg,
            &layout,
            th,
            &hc.output,
            &r_c_f64,
            &mask_c,
            3,
            &r_target,
            &target_coords,
            tau,
        )
        .unwrap()
        .d_tau
    });

    // Verification FD exacte de la coherence reflexive C10.6(iii).
    let mu_c = [0usize, 1];
    let rc_small = [1u8, 0, 0, 1];
    let mut grad_refl = vec![0.0_f64; theta.len()];
    let (_ce, _ok) = reflexive_coherence_step(
        &cfg,
        &layout,
        &theta,
        &rc_small,
        2,
        &mu_c,
        2,
        0.7,
        1.0,
        &mut grad_refl,
    )
    .unwrap();
    let _ = r_c_u8;
    assert_grad_slice_fd("reflexive.theta", &mut theta, &grad_refl, 1e-6, 1e-6, 1e-5, |th| {
        let mut dummy = vec![0.0_f64; th.len()];
        reflexive_coherence_step(
            &cfg,
            &layout,
            th,
            &rc_small,
            2,
            &mu_c,
            2,
            0.7,
            0.0,
            &mut dummy,
        )
        .unwrap()
        .0
    });
}

#[test]
fn test_fd_softmax_tau_and_policy_logprob_grads() {
    let mut logits = vec![0.3, -0.7, 1.2, 0.05];
    let d_probs = vec![0.4, -0.9, 0.2, 0.8];
    let tau = 0.6;
    let probs = softmax_tau(&logits, tau);
    let mut d_logits = vec![0.0_f64; logits.len()];
    softmax_tau_backward(&probs, &d_probs, tau, &mut d_logits);
    assert_grad_slice_fd("softmax_tau", &mut logits, &d_logits, 1e-6, 1e-6, 1e-5, |lv| {
        dot(&softmax_tau(lv, tau), &d_probs)
    });

    // Verification exacte de policy_logprob_logit_grads = -advantage * grad log pi(a).
    let cfg = make_cfg(4, 5, 1, 2, 4, 4, 2, 3, true, true);
    let layout = make_layout(&cfg, 2);
    let theta = init_theta(&cfg, &layout, 1313).unwrap();
    let eff = vec![0u8, 0, 1];
    let (r_u8, r_f64) = build_equiv_relation(&eff).unwrap();
    let coords = build_eff_coords(3);
    let h_eff =
        trunk_forward_cached(&cfg, &layout, &theta, &r_f64, &coords, &[1.0; 3], Role::Eff).unwrap();
    let obs = obs_lat_forward(&cfg, &layout, &theta, &h_eff.output, &r_f64, 3, 0);
    let mut rng = Rng::new(1414);
    let sample = sample_policy_and_eval(
        &cfg, &layout, &theta, &obs, &eff, &r_u8, &r_f64, &coords, 0.8, 0.3, &mut rng,
    )
    .unwrap();
    let adv = 1.75_f64;
    let tau_pol = 0.8_f64;
    let (dp, dn, dz) =
        policy_logprob_logit_grads(&sample, adv, tau_pol, 3, cfg.n_bar, cfg.lambda_bar);

    let mut psi_l = obs.psi_logits.clone();
    assert_grad_slice_fd("pol.psi", &mut psi_l, &dp, 1e-6, 1e-6, 1e-5, |pl| {
        let mut lp = 0.0_f64;
        for p in 0..3 {
            let pr = softmax_tau(&pl[p * 3..(p + 1) * 3], tau_pol);
            lp += pr[sample.psi[p]].ln();
        }
        -adv * lp
    });

    let mut n_l = obs.n_logits.clone();
    assert_grad_slice_fd("pol.n_lat", &mut n_l, &dn, 1e-6, 1e-6, 1e-5, |nl| {
        -adv * softmax_tau(nl, tau_pol)[sample.n_lat].ln()
    });

    let mut z_l = obs.z_logits.clone();
    let lam = cfg.lambda_bar;
    assert_grad_slice_fd("pol.z", &mut z_l, &dz, 1e-6, 1e-6, 1e-5, |zl| {
        let mut lp = 0.0_f64;
        for s in 0..sample.n_lat {
            let pr = softmax_tau(&zl[s * lam..(s + 1) * lam], tau_pol);
            lp += pr[sample.z_ids[s]].ln();
        }
        -adv * lp
    });
}

#[test]
fn test_gumbel_st_reproducibility_and_no_mdl_penalty_when_feasible() {
    let cfg_a = make_cfg(4, 5, 1, 2, 6, 4, 2, 2, true, true);
    let cfg_b = make_cfg(4, 5, 1, 2, 12, 4, 2, 2, true, true);
    let layout_a = make_layout(&cfg_a, 2);
    let layout_b = make_layout(&cfg_b, 2);
    let theta = init_theta(&cfg_a, &layout_a, 1515).unwrap();
    let eff = vec![0u8, 1, 0];
    let (r_u8, r_f64) = build_equiv_relation(&eff).unwrap();
    let coords = build_eff_coords(3);

    let mut ga1 = vec![0.0_f64; theta.len()];
    let mut ga2 = vec![0.0_f64; theta.len()];
    let mut gb = vec![0.0_f64; theta.len()];

    let oa1 = gumbel_st_step(
        &cfg_a,
        &layout_a,
        &theta,
        &eff,
        &r_u8,
        &r_f64,
        &coords,
        0,
        0.5,
        0.2,
        &mut Rng::new(77),
        &mut ga1,
    )
    .unwrap();
    let oa2 = gumbel_st_step(
        &cfg_a,
        &layout_a,
        &theta,
        &eff,
        &r_u8,
        &r_f64,
        &coords,
        0,
        0.5,
        0.2,
        &mut Rng::new(77),
        &mut ga2,
    )
    .unwrap();
    let ob = gumbel_st_step(
        &cfg_b,
        &layout_b,
        &theta,
        &eff,
        &r_u8,
        &r_f64,
        &coords,
        0,
        0.5,
        0.2,
        &mut Rng::new(77),
        &mut gb,
    )
    .unwrap();

    assert_eq!(oa1.loss.to_bits(), oa2.loss.to_bits());
    assert_eq!(ga1, ga2);
    // Comme n_c <= 5 < 6 = m_c_a < 12 = m_c_b, aucune penalite MDL ne doit agir.
    assert!(oa1.n_c <= cfg_a.m_c);
    assert_eq!(oa1.loss.to_bits(), ob.loss.to_bits());
    assert_eq!(ga1, gb);
    assert!(ga1.iter().all(|v| v.is_finite()));
}

// ============================================================================
// 2. Combinatoire de Bell, T22.3, T24.1(c), UniformLeaves, CRP et familles E3
// ============================================================================

#[test]
fn test_bell_restricted_k_total_and_t22_3_exact() {
    let bell_unrestricted = [1u128, 2, 5, 15, 52, 203, 877, 4140];
    for (idx, &expected) in bell_unrestricted.iter().enumerate() {
        let n = idx + 1;
        assert_eq!(bell_restricted_u128(n, 10).unwrap(), expected);
    }

    assert_eq!(bell_restricted_u128(3, 2).unwrap(), 4);
    assert_eq!(bell_restricted_u128(4, 2).unwrap(), 8);
    assert_eq!(bell_restricted_u128(4, 3).unwrap(), 14);
    assert_eq!(bell_restricted_u128(5, 2).unwrap(), 16);
    assert_eq!(bell_restricted_u128(5, 3).unwrap(), 41);

    assert_eq!(k_total_u128(3, 2).unwrap(), 7);
    assert_eq!(k_total_u128(4, 2).unwrap(), 15);
    assert_eq!(k_total_u128(3, 3).unwrap(), 8);
    assert_eq!(k_total_u128(4, 3).unwrap(), 22);

    assert_eq!(t22_3_optimum(4, 4, 3).unwrap(), (14, 14, 1.0));
    assert_eq!(t22_3_optimum(5, 2, 1).unwrap(), (1, 1, 1.0));
    let (nu1, e1, r1) = t22_3_optimum(4, 3, 3).unwrap();
    assert_eq!((nu1, e1), (6, 14));
    assert!((r1 - 6.0 / 14.0).abs() < 1e-14);
    let (nu2, e2, r2) = t22_3_optimum(5, 3, 2).unwrap();
    assert_eq!((nu2, e2), (5, 16));
    assert!((r2 - 5.0 / 16.0).abs() < 1e-14);
}

#[test]
fn test_t24_1c_uniform_bytes_and_exact_uniform_leaves_chi2() {
    assert!((injective_leaf_prob(1, 256) - 1.0).abs() < 1e-15);
    assert!((injective_leaf_prob(2, 256) - 255.0 / 256.0).abs() < 1e-15);
    assert!((injective_leaf_prob(3, 4) - 0.375).abs() < 1e-15);
    assert_eq!(injective_leaf_prob(5, 4), 0.0);

    let mut rng = Rng::new(241);
    let bytes_sampler = LeafSampler::new(3, 4, LeafDistribution::UniformBytes).unwrap();
    let total_bytes = 20_000usize;
    let mut inj = 0usize;
    for _ in 0..total_bytes {
        let e = bytes_sampler.sample_canonical(&mut rng).unwrap();
        let k = e.iter().copied().max().unwrap() as usize + 1;
        if k == 3 {
            inj += 1;
        }
    }
    let emp = (inj as f64) / (total_bytes as f64);
    assert!(
        (emp - 0.375).abs() < 0.02,
        "T24.1(c) empirique={emp:.4} vs theorie=0.3750"
    );

    // UniformLeaves exact (N=4, b=3 => B_{4,3}=14 partitions canoniques).
    use std::collections::BTreeMap;
    let unif = LeafSampler::new(4, 3, LeafDistribution::UniformLeaves).unwrap();
    assert_eq!(unif.is_exact_u128(), Some(true));
    let n_draws = 14_000usize;
    let mut counts: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
    for _ in 0..n_draws {
        let e = unif.sample_canonical(&mut rng).unwrap();
        assert_eq!(e.len(), 4);
        assert_eq!(e[0], 0);
        let mut mx = 0u8;
        for &v in &e[1..] {
            assert!(v <= mx + 1 && v < 3, "croissance restreinte violee: {e:?}");
            if v > mx {
                mx = v;
            }
        }
        *counts.entry(e).or_insert(0) += 1;
    }
    assert_eq!(counts.len(), 14);
    let expected = (n_draws as f64) / 14.0;
    let chi2: f64 = counts
        .values()
        .map(|&c| {
            let d = (c as f64) - expected;
            (d * d) / expected
        })
        .sum();
    assert!(chi2 < 45.0, "chi-deux trop eleve sur UniformLeaves(4,3): {chi2:.2}");
}

#[test]
fn test_crp_expected_blocks_and_eval_families() {
    let mut rng = Rng::new(2026_40);
    for &alpha in &[0.25_f64, 1.0_f64, 4.0_f64] {
        let sampler = LeafSampler::new(6, 6, LeafDistribution::Crp { alpha }).unwrap();
        let n_draws = 5_000usize;
        let mut sum_k = 0usize;
        for _ in 0..n_draws {
            let e = sampler.sample_canonical(&mut rng).unwrap();
            sum_k += e.iter().copied().max().unwrap() as usize + 1;
        }
        let emp = (sum_k as f64) / (n_draws as f64);
        let theory: f64 = (0..6).map(|i| alpha / (alpha + i as f64)).sum();
        assert!(
            (emp - theory).abs() < 0.08,
            "CRP({alpha}) mean_blocks emp={emp:.4} vs theory={theory:.4}"
        );
    }

    for _ in 0..50 {
        let p = EvalFamily::Periodic { max_period: 3 }
            .sample(9, 5, &mut rng)
            .unwrap();
        assert_eq!(p, canonicalize_bytes(&p));
        assert!((1..=3).any(|per| (0..p.len()).all(|i| p[i] == p[i % per])));

        let pal = EvalFamily::Palindrome.sample(7, 5, &mut rng).unwrap();
        assert!((0..pal.len()).all(|i| pal[i] == pal[pal.len() - 1 - i]));

        let rb = EvalFamily::RepeatedBlocks.sample(8, 5, &mut rng).unwrap();
        assert!((1..=4).any(|k| {
            let bl = (8 + k - 1) / k;
            (0..8).all(|i| rb[i] == rb[i % bl])
        }));
    }
}

// ============================================================================
// 3. Certificat de durcissement L23.2 / P23.3 / integrite C23.4
// ============================================================================

#[test]
fn test_l23_2_p23_3_c23_4_certificate_exact_and_negative_case() {
    let cfg = make_cfg(4, 4, 1, 2, 4, 4, 2, 2, true, true);
    let layout = make_layout(&cfg, 1);
    let mut theta = vec![0.0_f64; theta_len_from_layout(&layout)];
    if let Some(gp) = layout.gamma_phase {
        theta[gp] = 2.0; // Favorise strictement l'alignement identite p -> p.
    }

    let n = 3usize;
    let (_, r_target) = build_equiv_relation(&[0u8, 1, 2]).unwrap();
    let (_, r_match) = build_equiv_relation(&[0u8, 1, 2]).unwrap();
    let (_, r_impossible) = build_equiv_relation(&[0u8, 0, 0]).unwrap();
    let h_c = vec![0.0_f64; n * cfg.d];
    let mask_c = vec![1.0_f64; n];
    let coords = build_eff_coords(n);

    let mut saw_certified = false;
    let mut saw_p23_3 = false;
    for &tau in &[1.0_f64, 0.5, 0.2, 0.05, 0.01] {
        let ev = soft_mold_forward(
            &cfg, &layout, &theta, &h_c, &r_match, &mask_c, n, &r_target, &coords, tau,
        )
        .unwrap();
        let min_row_max = (0..n)
            .map(|p| {
                ev.mu_tau[p * n..(p + 1) * n]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
            })
            .fold(1.0_f64, f64::min);
        assert!((ev.eta_tau - (1.0 - min_row_max)).abs() < 1e-14);
        let expected_bound = ((n - 1) as f64) * (-ev.min_margin / tau).exp();
        assert!((ev.eta_bound - expected_bound).abs() < 1e-13);
        assert_eq!(ev.certified, ev.d_tau < 1.0 - 4.0 * ev.eta_tau);
        assert_eq!(ev.p23_3_ready, ev.eta_bound < 0.125);
        if ev.certified {
            saw_certified = true;
            assert_eq!(ev.d_hard, 0.0, "violation C23.4 a tau={tau}");
        }
        if ev.p23_3_ready {
            saw_p23_3 = true;
        }

        // Cas impossible : aucun durcissement ne peut donner d_hard == 0.
        let ev_bad = soft_mold_forward(
            &cfg,
            &layout,
            &theta,
            &h_c,
            &r_impossible,
            &mask_c,
            n,
            &r_target,
            &coords,
            tau,
        )
        .unwrap();
        assert_eq!(ev_bad.d_hard, 1.0);
        assert!(
            !ev_bad.certified,
            "faux certificat L23.2/C23.4 sur cas impossible a tau={tau}"
        );
    }
    assert!(saw_certified, "le cas apparie doit devenir certifie a petit tau");
    assert!(saw_p23_3, "le cas apparie doit satisfaire P23.3 a petit tau");
}

// ============================================================================
// 4. Gram dense P12.3(b), spectre Jacobi exact, OLS log-log et SummaryStats
// ============================================================================

#[test]
fn test_jacobi_eigenvalues_gram_ols_and_stats() {
    let (e1, ok1, _) = symmetric_jacobi_eigenvalues(&[7.5], 1, 10).unwrap();
    assert!(ok1 && (e1[0] - 7.5).abs() < 1e-14);

    let (e2, ok2, _) = symmetric_jacobi_eigenvalues(&[2.0, 1.0, 1.0, 2.0], 2, 32).unwrap();
    assert!(ok2 && (e2[0] - 3.0).abs() < 1e-12 && (e2[1] - 1.0).abs() < 1e-12);

    // Matrice 3x3 : A + I = v v^T avec v = (2, 1, 2) => spectre exact {8, -1, -1}.
    let a3 = [3.0, 2.0, 4.0, 2.0, 0.0, 2.0, 4.0, 2.0, 3.0];
    let (e3, ok3, _) = symmetric_jacobi_eigenvalues(&a3, 3, 64).unwrap();
    assert!(ok3);
    assert!((e3[0] - 8.0).abs() < 1e-11);
    assert!((e3[1] + 1.0).abs() < 1e-11);
    assert!((e3[2] + 1.0).abs() < 1e-11);

    // Base orthogonale I_4.
    let mut id4 = vec![0.0_f64; 16];
    for i in 0..4 {
        id4[i * 4 + i] = 1.0;
    }
    let g_id = compute_dense_gram_report("id4", &id4, 4, 4, 1e-9).unwrap();
    assert_eq!(g_id.sym_max_err, 0.0);
    assert!((g_id.trace - 4.0).abs() < 1e-12);
    assert!((g_id.frobenius_norm - 2.0).abs() < 1e-12);
    assert_eq!(g_id.numerical_rank, 4);
    assert!((g_id.effective_rank - 4.0).abs() < 1e-12);
    assert!((g_id.condition_number - 1.0).abs() < 1e-12);
    assert_eq!(g_id.mean_abs_offdiag_cos, 0.0);
    assert_eq!(g_id.psd_violation, 0.0);

    // Gram de rang 1 (3 vecteurs colineaires).
    let rows_rk1 = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0];
    let g_rk1 = compute_dense_gram_report("rk1", &rows_rk1, 3, 2, 1e-9).unwrap();
    assert_eq!(g_rk1.numerical_rank, 1);
    assert!((g_rk1.effective_rank - 1.0).abs() < 1e-10);
    assert!(g_rk1.psd_violation <= 1e-11);
    assert!((g_rk1.mean_abs_offdiag_cos - 1.0).abs() < 1e-12);

    // OLS log-log exact : y = 3.0 * x^2.5.
    let xs = [2.0, 4.0, 8.0, 16.0];
    let ys: Vec<f64> = xs.iter().map(|&x| 3.0 * x.powf(2.5)).collect();
    let fit = ols_log_log(&xs, &ys).unwrap();
    assert!((fit.slope - 2.5).abs() < 1e-12);
    assert!((fit.intercept - 3.0_f64.ln()).abs() < 1e-12);
    assert!((fit.r2 - 1.0).abs() < 1e-12);

    let st = SummaryStats::from_samples(&[5.0, 1.0, 3.0, 2.0, 4.0]).unwrap();
    assert_eq!((st.min, st.q1, st.median, st.q3, st.iqr, st.max), (1.0, 2.0, 3.0, 4.0, 2.0, 5.0));
    assert!((st.mean - 3.0).abs() < 1e-14);
    assert!((st.std_sample - 2.5_f64.sqrt()).abs() < 1e-14);
}

// ============================================================================
// 5. Adam pur sans weight decay, boucle train, E2-E7 et roundtrip SHA-256
// ============================================================================

#[test]
fn test_adam_pure_zero_grad_and_clipping() {
    let acfg = AdamConfig {
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        max_grad_norm: Some(1.0),
    };
    let mut adam = AdamState::new(2, acfg).unwrap();
    let mut theta = vec![1.25_f64, -3.5_f64];
    let orig = theta.clone();

    let (n0, c0) = adam.apply_step(&mut theta, &[0.0, 0.0]).unwrap();
    assert_eq!(n0, 0.0);
    assert!(!c0);
    assert_eq!(theta[0].to_bits(), orig[0].to_bits());
    assert_eq!(theta[1].to_bits(), orig[1].to_bits());

    // Premier pas avec gradient clippe : (3, 4) -> norme 5 -> clippe a (0.6, 0.8).
    let mut adam2 = AdamState::new(2, acfg).unwrap();
    let mut t2 = vec![0.0_f64, 0.0_f64];
    let (n1, c1) = adam2.apply_step(&mut t2, &[3.0, 4.0]).unwrap();
    assert!((n1 - 5.0).abs() < 1e-14);
    assert!(c1);
    assert!((t2[0] + 0.01 * (0.6 / (0.6 + 1e-8))).abs() < 1e-12);
    assert!((t2[1] + 0.01 * (0.8 / (0.8 + 1e-8))).abs() < 1e-12);
}

#[test]
fn test_train_all_estimators_e2_to_e7_and_phis_roundtrip() {
    let cfg = make_cfg(4, 6, 1, 2, 5, 4, 2, 2, true, true);
    let layout = make_layout(&cfg, 2);
    let init = init_theta(&cfg, &layout, 2026_11).unwrap();

    let estimators = [
        EstimatorKind::Reinforce {
            k_samples: 2,
            use_ema_baseline: false,
            ema_decay: 0.9,
            tau_pol: 1.0,
            reward_mode: RewardMode::ExactMinusSoftDefect { soft_weight: 1.0 },
        },
        EstimatorKind::Reinforce {
            k_samples: 2,
            use_ema_baseline: true,
            ema_decay: 0.8,
            tau_pol: 1.0,
            reward_mode: RewardMode::BinaryExact,
        },
        EstimatorKind::Loo {
            k_samples: 2,
            tau_pol: 1.0,
            reward_mode: RewardMode::ExactMinusSoftDefect { soft_weight: 1.0 },
        },
        EstimatorKind::GumbelSt { tau_gumbel: 0.5 },
    ];

    let mut trained_theta = init.clone();
    for (idx, est) in estimators.into_iter().enumerate() {
        let tcfg = TrainConfig {
            steps: 3,
            batch_size: 2,
            n_train: 3,
            eval_every: 3,
            eval_samples: 4,
            leaf_dist: LeafDistribution::UniformLeaves,
            estimator: est,
            head_schedule: HeadSchedule::RoundRobin,
            adam: AdamConfig::default(),
            tau_mold: TempSchedule {
                start: 0.5,
                end: 0.2,
            },
            mold_weight_discrete: 1.0,
            reflexive_weight: 0.0,
            seed: 5000 + idx as u64,
            eval_seed: 6000 + idx as u64,
        };
        let res = train(&cfg, &layout, init.clone(), &tcfg).unwrap();
        assert_eq!(res.history.len(), 3);
        assert!(res.best_eval.is_some());
        assert!(res.theta_best.iter().all(|v| v.is_finite()));
        assert!(res.theta_final.iter().all(|v| v.is_finite()));
        if idx == 3 {
            trained_theta = res.theta_best;
        }
    }

    // Batterie E2-E7 complete en format compact.
    let mut e2c = E2Config::default_suite(3, cfg.b);
    e2c.batch_size = 2;
    e2c.n_trials = 3;
    let e2 = run_e2_estimators(&cfg, &layout, &trained_theta, &e2c).unwrap();
    assert_eq!(e2.entries.len(), 4);

    let mut e3c = E3Config::default_suite(vec![3, 4]);
    e3c.samples_per_cell = 4;
    let e3 = run_e3_extrapolation(&cfg, &layout, &trained_theta, &e3c).unwrap();
    assert_eq!(e3.cells.len(), 8);

    let mut e4c = E4Config::default_suite(3);
    e4c.samples_per_dist = 4;
    let e4 = run_e4_distributions(&cfg, &layout, &trained_theta, &e4c).unwrap();
    assert_eq!(e4.entries.len(), 5);

    let mut e5c = E5Config::default_suite(3);
    e5c.n_samples = 6;
    e5c.temperatures = vec![0.5, 0.1, 0.02];
    let e5 = run_e5_certificate_sweep(&cfg, &layout, &trained_theta, &e5c).unwrap();
    assert_eq!(e5.total_c23_4_violations, 0);

    let mut e6c = E6Config::default_suite(3);
    e6c.m_vectors = 6;
    let e6 = run_e6_gram_and_invariants(&cfg, &layout, &trained_theta, &e6c).unwrap();
    assert_eq!(e6.alphabet_perm_violations, 0);
    assert!(e6.gram_rel_flat.jacobi_converged);
    assert!(e6.gram_h_bar.jacobi_converged);
    assert!(e6.gram_rel_flat.psd_violation <= 1e-11);
    assert!(e6.gram_h_bar.psd_violation <= 1e-11);

    let mut e7c = E7Config::default_suite(vec![3, 4]);
    e7c.warmup_runs = 1;
    e7c.timed_runs = 3;
    e7c.gram_m = 4;
    let e7 = run_e7_profiling(&cfg, &layout, &trained_theta, &e7c).unwrap();
    assert_eq!(e7.rows.len(), 2);
    assert!(e7.ols_full_fwd_bwd.is_some());

    let rep = Lot6Report {
        e2: Some(e2),
        e3: Some(e3),
        e4: Some(e4),
        e5: Some(e5),
        e6: Some(e6),
        e7: Some(e7),
    };
    let text = format_lot6_report_text(&rep);
    for tag in ["[E2]", "[E3]", "[E4]", "[E5]", "[E6]", "[E7]"] {
        assert!(text.contains(tag), "tag manquant dans le rapport texte: {tag}");
    }
    let json = format_lot6_report_json(&rep);
    for key in ["\"e2\"", "\"e3\"", "\"e4\"", "\"e5\"", "\"e6\"", "\"e7\""] {
        assert!(json.contains(key), "cle JSON manquante: {key}");
    }
    assert!(!json.contains("NaN") && !json.contains("Infinity"));
    assert_eq!(
        json.bytes().filter(|&b| b == b'{').count(),
        json.bytes().filter(|&b| b == b'}').count()
    );
    assert_eq!(
        json.bytes().filter(|&b| b == b'[').count(),
        json.bytes().filter(|&b| b == b']').count()
    );

    // Verification roundtrip SHA-256 + rejet d'alteration d'un octet du corps.
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("phisharp_lot6_{}_{}.phis", std::process::id(), nonce));
    let model = PhisModel::new(cfg, layout, trained_theta.clone()).unwrap();
    model.save_to_path(&path).unwrap();
    let loaded = PhisModel::load_from_path(&path).unwrap();
    assert_eq!(loaded.theta.len(), trained_theta.len());
    for (a, b) in loaded.theta.iter().zip(trained_theta.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let mut corrupted = fs::read(&path).unwrap();
    corrupted[20] ^= 0x01;
    let err = PhisModel::deserialize(&corrupted).unwrap_err();
    assert!(matches!(err, PhisError::ChecksumMismatch));
    let _ = fs::remove_file(&path);
}
