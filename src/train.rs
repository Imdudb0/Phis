//! Lot 5-6 training protocol (C17, C20, C22, D23.1, §29):
//! - Exact analytical backward pass for LogSumExp smooth moule loss through RAL^L + LN + H^0
//! - REINFORCE with LOO baseline (EMA when batch_size == 1) for discrete (Psi^h, n_lat, Z_s)
//! - Exact hard-gate evaluation during training (P21.4 soundness invariant)
//! - Uniform partition sampler (exact Stirling DP) and CRP(alpha) sampler (C17, T24.1(c))
//! - Adam optimizer with C19 projection and finite-difference gradient check.

use crate::algebra::{
    BitMatrix, build_r_c, dec_allocate_latents, extract_image_ordered, is_in_monoid_r,
    reflect_leaf, softmax_row_f32, verify_pullback,
};
use crate::net::{
    TrunkCache, eval_smooth_moule, forward_hard_from_r, latent_class_logits, latent_count_logits, mean_pool_h,
    obs_logits_f32, trunk_forward_f32,
};
use crate::params::{ModelConfig, Theta};
use crate::phi::{DTypeMoule, coords_1d_c18};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug)]
pub enum LeafDist {
    UniformPartition,
    Crp { alpha: f64 },
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub m_c_tr: usize,
    pub n_min: usize,
    pub n_max: usize,
    pub b_tr: usize,
    pub tau_start: f64,
    pub tau_end: f64,
    pub tau_pol_start: f64,
    pub tau_pol_end: f64,
    pub alpha_start: f64,
    pub alpha_end: f64,
    pub lambda_d: f64,
    pub lambda_k: f64,
    pub lambda_obs: f64,
    pub mu_loss_weight: f64,
    pub pol_loss_weight: f64,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps_adam: f32,
    pub batch_size: usize,
    pub steps: usize,
    pub val_size: usize,
    pub seed: u64,
    pub leaf_dist: LeafDist,
    pub filter_k_le_mc: bool,
    pub reflexive_aux: bool,
    pub coherence_1d: bool,
}

impl TrainConfig {
    pub fn default_compact(cfg: &ModelConfig, m_c_tr: usize, n_max: usize) -> Self {
        Self {
            m_c_tr,
            n_min: m_c_tr + 1,
            n_max,
            b_tr: (n_max + cfg.n_bar).max(2),
            tau_start: 0.5,
            tau_end: 0.004,
            tau_pol_start: 1.0,
            tau_pol_end: 0.15,
            alpha_start: 2.0,
            alpha_end: 16.0,
            lambda_d: 1.0,
            lambda_k: 0.5,
            lambda_obs: 0.5,
            mu_loss_weight: 1.0,
            pol_loss_weight: 1.0,
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps_adam: 1e-8,
            batch_size: 8,
            steps: 200,
            val_size: 64,
            seed: 42,
            leaf_dist: LeafDist::Crp { alpha: 1.0 },
            filter_k_le_mc: true,
            reflexive_aux: false,
            coherence_1d: false,
        }
    }
}

/// Exact uniform random partition of [n] conditioned on k <= b_cap (uses log-space Stirling DP).
pub fn sample_uniform_partition(n: usize, b_cap: usize, max_k: Option<usize>, rng: &mut Rng) -> Vec<u8> {
    assert!(n >= 1 && b_cap >= 1);
    let k_limit = max_k.unwrap_or(n).min(b_cap).min(n).min(256);
    // Compute log S(i, k) for i=0..=n, k=0..=k_limit to stay finite for large n.
    let mut log_s = vec![vec![f64::NEG_INFINITY; k_limit + 1]; n + 1];
    log_s[0][0] = 0.0;
    let log_add = |a: f64, b: f64| -> f64 {
        if a == f64::NEG_INFINITY {
            return b;
        }
        if b == f64::NEG_INFINITY {
            return a;
        }
        let m = a.max(b);
        m + ((a - m).exp() + (b - m).exp()).ln()
    };
    for i in 1..=n {
        let up = i.min(k_limit);
        for k in 1..=up {
            let t1 = if log_s[i - 1][k] > f64::NEG_INFINITY {
                log_s[i - 1][k] + (k as f64).ln()
            } else {
                f64::NEG_INFINITY
            };
            let t2 = log_s[i - 1][k - 1];
            log_s[i][k] = log_add(t1, t2);
        }
    }
    // Sample total number of blocks k from S(n, k) / sum S(n, j).
    let mut total_log = f64::NEG_INFINITY;
    for k in 1..=k_limit {
        total_log = log_add(total_log, log_s[n][k]);
    }
    let u = rng.next_f64_01();
    let mut acc = 0.0f64;
    let mut k_rem = k_limit;
    for k in 1..=k_limit {
        acc += (log_s[n][k] - total_log).exp();
        if u < acc {
            k_rem = k;
            break;
        }
    }
    // Backward DP gives exact conditional partition assignments.
    let mut labels = vec![0u8; n];
    for i in (1..=n).rev() {
        let stay_log = if k_rem <= i - 1 && log_s[i - 1][k_rem] > f64::NEG_INFINITY {
            log_s[i - 1][k_rem] + (k_rem as f64).ln()
        } else {
            f64::NEG_INFINITY
        };
        let p_stay = (stay_log - log_s[i][k_rem]).exp();
        if rng.next_f64_01() < p_stay {
            labels[i - 1] = rng.next_usize(k_rem) as u8;
        } else {
            labels[i - 1] = (k_rem - 1) as u8;
            k_rem -= 1;
        }
    }
    // Relabel by random permutation inside 0..b_cap to avoid any value correlation.
    let mut perm: Vec<u8> = (0..b_cap.min(256)).map(|v| v as u8).collect();
    rng.shuffle(&mut perm);
    for l in &mut labels {
        *l = perm[*l as usize];
    }
    labels
}

/// Chinese Restaurant Process CRP(alpha) with optional hard cap `max_k` (C17, T24.1(c)).
pub fn sample_crp(n: usize, alpha: f64, b_cap: usize, max_k: Option<usize>, rng: &mut Rng) -> Vec<u8> {
    assert!(n >= 1 && b_cap >= 1 && alpha > 0.0);
    let k_limit = max_k.unwrap_or(b_cap).min(b_cap).min(256);
    let mut counts: Vec<usize> = vec![1];
    let mut labels = Vec::with_capacity(n);
    labels.push(0u8);
    for i in 1..n {
        let allow_new = counts.len() < k_limit;
        let denom = (i as f64) + if allow_new { alpha } else { 0.0 };
        let r = rng.next_f64_01() * denom;
        let mut acc = 0.0f64;
        let mut chosen = counts.len();
        for (idx, &c) in counts.iter().enumerate() {
            acc += c as f64;
            if r < acc {
                chosen = idx;
                break;
            }
        }
        if chosen == counts.len() && allow_new {
            counts.push(1);
            labels.push((counts.len() - 1) as u8);
        } else {
            let idx = chosen.min(counts.len() - 1);
            counts[idx] += 1;
            labels.push(idx as u8);
        }
    }
    let mut perm: Vec<u8> = (0..b_cap.min(256)).map(|v| v as u8).collect();
    rng.shuffle(&mut perm);
    for l in &mut labels {
        *l = perm[*l as usize];
    }
    labels
}

pub fn sample_training_perception(
    tcfg: &TrainConfig,
    corpus: Option<&[u8]>,
    rng: &mut Rng,
) -> Vec<u8> {
    let span = tcfg.n_max - tcfg.n_min + 1;
    let n = tcfg.n_min + rng.next_usize(span);
    if let Some(bytes) = corpus {
        if bytes.len() >= n && rng.next_f64_01() < 0.5 {
            let start = rng.next_usize(bytes.len() - n + 1);
            return bytes[start..start + n].to_vec();
        }
    }
    let max_k = if tcfg.filter_k_le_mc {
        Some(tcfg.m_c_tr)
    } else {
        None
    };
    match tcfg.leaf_dist {
        LeafDist::UniformPartition => sample_uniform_partition(n, tcfg.b_tr, max_k, rng),
        LeafDist::Crp { alpha } => sample_crp(n, alpha, tcfg.b_tr, max_k, rng),
    }
}

/// Exact analytical backward pass through D15.3 trunk T_theta (accumulates into `grad`).
pub fn backward_trunk_f32(
    theta: &Theta,
    cfg: &ModelConfig,
    cache: &TrunkCache,
    g_h_out: &[f32],
    grad: &mut [f32],
) {
    let n = cache.n;
    let d = cfg.d;
    let dp = cfg.phi.dim();
    let dff = cfg.d_ff;
    let scale = 1.0f32 / (d as f32).sqrt();
    let inv_d = 1.0f32 / (d as f32);

    let mut g_h = g_h_out.to_vec();

    for (li, lo) in theta.off.layers.iter().enumerate().rev() {
        let lc = &cache.layers[li];
        let w_q = &theta.data[lo.w_q..lo.w_q + d * d];
        let w_k = &theta.data[lo.w_k..lo.w_k + d * d];
        let w_v = &theta.data[lo.w_v..lo.w_v + d * d];
        let w_1 = &theta.data[lo.w_1..lo.w_1 + d * dff];
        let w_2 = &theta.data[lo.w_2..lo.w_2 + dff * d];
        let ln_g = lo.ln_gamma.map(|o| &theta.data[o..o + d]);

        // Mask output gradient by diag(m)
        for p in 0..n {
            let mp = cache.mask[p];
            if mp == 0.0 {
                for c in 0..d {
                    g_h[p * d + c] = 0.0;
                }
            }
        }

        // H_next = diag(m) * (H' + H1 W_2 + c_2)
        let mut g_hp = g_h.clone();
        let mut g_h1 = vec![0.0f32; n * dff];
        for p in 0..n {
            if cache.mask[p] == 0.0 {
                continue;
            }
            let ghp = &g_h[p * d..(p + 1) * d];
            let h1p = &lc.h1[p * dff..(p + 1) * dff];
            for c in 0..d {
                grad[lo.c_2 + c] += ghp[c];
            }
            for j in 0..dff {
                let mut sg = 0.0f32;
                let hj = h1p[j];
                for c in 0..d {
                    let gv = ghp[c];
                    sg += gv * w_2[j * d + c];
                    grad[lo.w_2 + j * d + c] += hj * gv;
                }
                g_h1[p * dff + j] = sg;
            }
        }

        // ReLU backward -> g_z1, then Z1 = Y W_1 + c_1
        let mut g_y = vec![0.0f32; n * d];
        for p in 0..n {
            let mut y_p = vec![0.0f32; d];
            for c in 0..d {
                let xh = lc.xhat[p * d + c];
                y_p[c] = match (ln_g, lo.ln_beta) {
                    (Some(g), Some(b_off)) => xh * g[c] + theta.data[b_off + c],
                    _ => xh,
                };
            }
            for j in 0..dff {
                let gz = if lc.z1[p * dff + j] > 0.0 {
                    g_h1[p * dff + j]
                } else {
                    0.0
                };
                if gz == 0.0 {
                    continue;
                }
                grad[lo.c_1 + j] += gz;
                for c in 0..d {
                    g_y[p * d + c] += gz * w_1[c * dff + j];
                    grad[lo.w_1 + c * dff + j] += y_p[c] * gz;
                }
            }
        }

        // LayerNorm backward
        let mut g_xh = vec![0.0f32; d];
        for p in 0..n {
            let gyp = &g_y[p * d..(p + 1) * d];
            let xhp = &lc.xhat[p * d..(p + 1) * d];
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for c in 0..d {
                let gval = match (lo.ln_gamma, lo.ln_beta) {
                    (Some(lg_off), Some(lb_off)) => {
                        grad[lg_off + c] += gyp[c] * xhp[c];
                        grad[lb_off + c] += gyp[c];
                        gyp[c] * theta.data[lg_off + c]
                    }
                    _ => gyp[c],
                };
                g_xh[c] = gval;
                s1 += gval;
                s2 += gval * xhp[c];
            }
            let coeff = lc.rstd[p] * inv_d;
            let df = d as f32;
            for c in 0..d {
                g_hp[p * d + c] += coeff * (df * g_xh[c] - s1 - xhp[c] * s2);
            }
        }

        // H' = H + A V
        let mut g_h_in = g_hp.clone();
        let mut g_a = vec![0.0f32; n * n];
        let mut g_v = vec![0.0f32; n * d];
        for p in 0..n {
            if cache.mask[p] == 0.0 {
                continue;
            }
            let ghp = &g_hp[p * d..(p + 1) * d];
            let ap = &lc.attn[p * n..(p + 1) * n];
            for q_idx in 0..n {
                let w = ap[q_idx];
                if w == 0.0 {
                    continue;
                }
                let vq = &lc.v[q_idx * d..(q_idx + 1) * d];
                let mut dot = 0.0f32;
                for c in 0..d {
                    let gv = ghp[c];
                    dot += gv * vq[c];
                    g_v[q_idx * d + c] += w * gv;
                }
                g_a[p * n + q_idx] = dot;
            }
        }

        // Row softmax backward -> g_ell
        let mut g_ell = vec![0.0f32; n * n];
        for p in 0..n {
            if cache.mask[p] == 0.0 {
                continue;
            }
            let ap = &lc.attn[p * n..(p + 1) * n];
            let gap = &g_a[p * n..(p + 1) * n];
            let mut s = 0.0f32;
            for q_idx in 0..n {
                s += ap[q_idx] * gap[q_idx];
            }
            for q_idx in 0..n {
                if cache.mask[q_idx] > 0.0 {
                    let gl = ap[q_idx] * (gap[q_idx] - s);
                    g_ell[p * n + q_idx] = gl;
                    let rv = cache.r_dense[p * n + q_idx];
                    grad[lo.beta_0] += gl * (1.0 - rv);
                    grad[lo.beta_1] += gl * rv;
                }
            }
        }

        // g_Gamma += Phi^T g_ell Phi
        let mut g_ell_phi = vec![0.0f32; n * dp];
        for p in 0..n {
            for c in 0..dp {
                let mut s = 0.0f32;
                for q_idx in 0..n {
                    let gl = g_ell[p * n + q_idx];
                    if gl != 0.0 {
                        s += gl * cache.phi[q_idx * dp + c];
                    }
                }
                g_ell_phi[p * dp + c] = s;
            }
        }
        for r in 0..dp {
            for c in 0..dp {
                let mut s = 0.0f32;
                for p in 0..n {
                    s += cache.phi[p * dp + r] * g_ell_phi[p * dp + c];
                }
                grad[lo.gamma + r * dp + c] += s;
            }
        }

        // g_Q, g_K
        let mut g_q = vec![0.0f32; n * d];
        let mut g_k = vec![0.0f32; n * d];
        for p in 0..n {
            for q_idx in 0..n {
                let gl = g_ell[p * n + q_idx] * scale;
                if gl == 0.0 {
                    continue;
                }
                for c in 0..d {
                    g_q[p * d + c] += gl * lc.k[q_idx * d + c];
                    g_k[q_idx * d + c] += gl * lc.q[p * d + c];
                }
            }
        }

        // Accumulate W_Q, W_K, W_V and g_h_in
        for p in 0..n {
            let hp = &lc.h_in[p * d..(p + 1) * d];
            let gqp = &g_q[p * d..(p + 1) * d];
            let gkp = &g_k[p * d..(p + 1) * d];
            let gvp = &g_v[p * d..(p + 1) * d];
            for j in 0..d {
                let hj = hp[j];
                let mut s_in = 0.0f32;
                for c in 0..d {
                    s_in += gqp[c] * w_q[j * d + c]
                        + gkp[c] * w_k[j * d + c]
                        + gvp[c] * w_v[j * d + c];
                    grad[lo.w_q + j * d + c] += hj * gqp[c];
                    grad[lo.w_k + j * d + c] += hj * gkp[c];
                    grad[lo.w_v + j * d + c] += hj * gvp[c];
                }
                g_h_in[p * d + j] += s_in;
            }
        }
        g_h = g_h_in;
    }

    // Backprop through H^0 = diag(m) * (Phi W_Phi + (R 1) w_c^T + 1 rho^T)
    let rho_off = if cache.role_cau {
        theta.off.rho_cau
    } else {
        theta.off.rho_eff
    };
    for p in 0..n {
        let mp = cache.mask[p];
        if mp == 0.0 {
            continue;
        }
        let phip = &cache.phi[p * dp..(p + 1) * dp];
        let deg = cache.r_deg[p];
        for c in 0..d {
            let gh0 = g_h[p * d + c] * mp;
            grad[theta.off.w_c + c] += deg * gh0;
            grad[rho_off + c] += gh0;
            for k in 0..dp {
                grad[theta.off.w_phi + k * d + c] += phip[k] * gh0;
            }
        }
    }
}

/// Exact analytical backward pass from LogSumExp moule loss D_tilde into
/// (W_t, W_Q^D, W_K^D) and returns g_H_c (shape n_c x d).
pub fn backward_moule_logsumexp(
    theta: &Theta,
    cfg: &ModelConfig,
    h_c: &[f32],
    n_c: usize,
    r_c: &BitMatrix,
    coords: &[(usize, usize)],
    tilde_mu: &[f64],
    error_mat: &[f64],
    lse_weights: &[f64],
    tau: f64,
    weight: f64,
    grad: &mut [f32],
) -> Vec<f32> {
    let n = coords.len();
    let dp = cfg.phi.dim();
    let d = cfg.d;
    let scale = 1.0f64 / (d as f64).sqrt();

    // G_{p, p'} = 2 * weight * w_{p, p'} * E_{p, p'} (symmetric)
    // g_mu = 2 * G * tilde_mu * R_c
    let mut g_mu = vec![0.0f64; n * n_c];
    let mut g_mu_base = vec![0.0f64; n * n_c];
    for p in 0..n {
        for q in 0..n_c {
            let mut s = 0.0f64;
            for p2 in 0..n {
                let g_val = 2.0 * weight * lse_weights[p * n + p2] * error_mat[p * n + p2];
                s += 2.0 * g_val * tilde_mu[p2 * n_c + q];
            }
            g_mu_base[p * n_c + q] = s;
        }
    }
    for p in 0..n {
        for q2 in 0..n_c {
            let mut s = 0.0f64;
            for q1 in 0..n_c {
                if r_c.get(q1, q2) {
                    s += g_mu_base[p * n_c + q1];
                }
            }
            g_mu[p * n_c + q2] = s;
        }
    }

    // Softmax backward -> g_ell_D = tilde_mu * (g_mu - sum(g_mu * tilde_mu)) / tau
    let mut g_ell_d = vec![0.0f64; n * n_c];
    let inv_tau = 1.0f64 / tau;
    for p in 0..n {
        let mut s = 0.0f64;
        for q in 0..n_c {
            s += g_mu[p * n_c + q] * tilde_mu[p * n_c + q];
        }
        for q in 0..n_c {
            g_ell_d[p * n_c + q] = tilde_mu[p * n_c + q] * (g_mu[p * n_c + q] - s) * inv_tau;
        }
    }

    // Forward intermediates T = Phi W_t, Q_D = T W_Q^D, K_D = H_c W_K^D (in f64 for precision)
    let phi = cfg.phi.eval_matrix_f64(coords);
    let w_t = &theta.data[theta.off.w_t..theta.off.w_t + dp * d];
    let w_q_d = &theta.data[theta.off.w_q_d..theta.off.w_q_d + d * d];
    let w_k_d = &theta.data[theta.off.w_k_d..theta.off.w_k_d + d * d];

    let mut t_mat = vec![0.0f64; n * d];
    for p in 0..n {
        for c in 0..d {
            let mut s = 0.0f64;
            for k in 0..dp {
                s += phi[p * dp + k] * (w_t[k * d + c] as f64);
            }
            t_mat[p * d + c] = s;
        }
    }
    let mut q_d = vec![0.0f64; n * d];
    for p in 0..n {
        for c in 0..d {
            let mut s = 0.0f64;
            for j in 0..d {
                s += t_mat[p * d + j] * (w_q_d[j * d + c] as f64);
            }
            q_d[p * d + c] = s;
        }
    }
    let mut k_d = vec![0.0f64; n_c * d];
    for q in 0..n_c {
        for c in 0..d {
            let mut s = 0.0f64;
            for j in 0..d {
                s += (h_c[q * d + j] as f64) * (w_k_d[j * d + c] as f64);
            }
            k_d[q * d + c] = s;
        }
    }

    let mut g_q_d = vec![0.0f64; n * d];
    let mut g_k_d = vec![0.0f64; n_c * d];
    for p in 0..n {
        for q in 0..n_c {
            let gl = g_ell_d[p * n_c + q] * scale;
            for c in 0..d {
                g_q_d[p * d + c] += gl * k_d[q * d + c];
                g_k_d[q * d + c] += gl * q_d[p * d + c];
            }
        }
    }

    let mut g_t = vec![0.0f64; n * d];
    for p in 0..n {
        for j in 0..d {
            let mut s = 0.0f64;
            let tpj = t_mat[p * d + j];
            for c in 0..d {
                let gq = g_q_d[p * d + c];
                s += gq * (w_q_d[j * d + c] as f64);
                grad[theta.off.w_q_d + j * d + c] += (tpj * gq) as f32;
            }
            g_t[p * d + j] = s;
        }
    }
    for p in 0..n {
        for k in 0..dp {
            let pk = phi[p * dp + k];
            for c in 0..d {
                grad[theta.off.w_t + k * d + c] += (pk * g_t[p * d + c]) as f32;
            }
        }
    }

    let mut g_h_c = vec![0.0f32; n_c * d];
    for q in 0..n_c {
        for j in 0..d {
            let mut s = 0.0f64;
            let hqj = h_c[q * d + j] as f64;
            for c in 0..d {
                let gk = g_k_d[q * d + c];
                s += gk * (w_k_d[j * d + c] as f64);
                grad[theta.off.w_k_d + j * d + c] += (hqj * gk) as f32;
            }
            g_h_c[q * d + j] = s as f32;
        }
    }
    g_h_c
}

/// Exact policy log-prob backward pass into Obs/Con weights and `g_h_eff`.
/// Minimizes `-adv * log P(action)`.
pub fn backward_policy_head(
    theta: &Theta,
    cfg: &ModelConfig,
    h: &[f32],
    r_dense: &[f32],
    n: usize,
    head: usize,
    ell_psi: &[f32],
    psi_sampled: &[usize],
    tau_pol: f32,
    adv: f32,
    grad: &mut [f32],
    g_h_eff: &mut [f32],
) {
    let d = cfg.d;
    let scale = 1.0f32 / (d as f32).sqrt();
    let inv_tau = 1.0f32 / tau_pol;
    let coeff = -adv * inv_tau; // gradient descent on (-adv * logp)

    let w_q_psi = &theta.data[theta.off.w_q_psi..theta.off.w_q_psi + d * d];
    let w_k_psi = &theta.data[theta.off.w_k_psi..theta.off.w_k_psi + d * d];
    let e_h = &theta.data[theta.off.e_h + head * d..theta.off.e_h + (head + 1) * d];

    // g_ell_psi[p, q] = coeff * (1[q == a_p] - P[p, q])
    let mut g_ell = vec![0.0f32; n * n];
    let mut probs = vec![0.0f32; n];
    for p in 0..n {
        softmax_row_f32(&ell_psi[p * n..(p + 1) * n], tau_pol, &mut probs);
        let a_p = psi_sampled[p];
        for q in 0..n {
            let ind = if q == a_p { 1.0 } else { 0.0 };
            let gl = coeff * (ind - probs[q]);
            g_ell[p * n + q] = gl;
            grad[theta.off.beta_psi] += gl * r_dense[p * n + q];
        }
    }

    let mut q_h = vec![0.0f32; n * d];
    let mut k_p = vec![0.0f32; n * d];
    for p in 0..n {
        let hp = &h[p * d..(p + 1) * d];
        for c in 0..d {
            let mut sq = 0.0f32;
            let mut sk = 0.0f32;
            for j in 0..d {
                sq += (hp[j] + e_h[j]) * w_q_psi[j * d + c];
                sk += hp[j] * w_k_psi[j * d + c];
            }
            q_h[p * d + c] = sq;
            k_p[p * d + c] = sk;
        }
    }

    let mut g_q = vec![0.0f32; n * d];
    let mut g_k = vec![0.0f32; n * d];
    for p in 0..n {
        for q in 0..n {
            let gl = g_ell[p * n + q] * scale;
            for c in 0..d {
                g_q[p * d + c] += gl * k_p[q * d + c];
                g_k[q * d + c] += gl * q_h[p * d + c];
            }
        }
    }

    for p in 0..n {
        let hp = &h[p * d..(p + 1) * d];
        for j in 0..d {
            let hpe = hp[j] + e_h[j];
            let hj = hp[j];
            let mut s_h = 0.0f32;
            let mut s_e = 0.0f32;
            for c in 0..d {
                let gqc = g_q[p * d + c];
                let gkc = g_k[p * d + c];
                s_h += gqc * w_q_psi[j * d + c] + gkc * w_k_psi[j * d + c];
                s_e += gqc * w_q_psi[j * d + c];
                grad[theta.off.w_q_psi + j * d + c] += hpe * gqc;
                grad[theta.off.w_k_psi + j * d + c] += hj * gkc;
            }
            g_h_eff[p * d + j] += s_h;
            grad[theta.off.e_h + head * d + j] += s_e;
        }
    }
}

pub fn backward_policy_latents(
    theta: &Theta,
    cfg: &ModelConfig,
    h_bar: &[f32],
    n: usize,
    n_lat_sampled: usize,
    z_sampled: &[usize],
    tau_pol: f32,
    adv: f32,
    grad: &mut [f32],
    g_h_eff: &mut [f32],
) {
    if cfg.n_bar == 0 {
        return;
    }
    let d = cfg.d;
    let coeff = -adv / tau_pol;
    let mut g_h_bar = vec![0.0f32; d];

    // n_lat head
    let lg_n = latent_count_logits(theta, cfg, h_bar);
    let cols = cfg.n_bar + 1;
    let mut p_n = vec![0.0f32; cols];
    softmax_row_f32(&lg_n, tau_pol, &mut p_n);
    for c in 0..cols {
        let ind = if c == n_lat_sampled { 1.0 } else { 0.0 };
        let g = coeff * (ind - p_n[c]);
        for j in 0..d {
            grad[theta.off.w_n + j * cols + c] += h_bar[j] * g;
            g_h_bar[j] += g * theta.data[theta.off.w_n + j * cols + c];
        }
    }

    // Z_s heads for s < n_lat_sampled
    let lb = cfg.lambda_bar;
    let mut p_z = vec![0.0f32; lb];
    for (s, &zs_act) in z_sampled.iter().enumerate() {
        let lg_z = latent_class_logits(theta, cfg, h_bar, s);
        softmax_row_f32(&lg_z, tau_pol, &mut p_z);
        let start = theta.off.w_z + s * d * lb;
        for c in 0..lb {
            let ind = if c == zs_act { 1.0 } else { 0.0 };
            let g = coeff * (ind - p_z[c]);
            for j in 0..d {
                grad[start + j * lb + c] += h_bar[j] * g;
                g_h_bar[j] += g * theta.data[start + j * lb + c];
            }
        }
    }

    let inv_n = 1.0f32 / (n as f32);
    for p in 0..n {
        for j in 0..d {
            g_h_eff[p * d + j] += g_h_bar[j] * inv_n;
        }
    }
}

#[derive(Clone, Debug)]
pub struct AdamState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
}

impl AdamState {
    pub fn new(n_params: usize) -> Self {
        Self {
            m: vec![0.0f32; n_params],
            v: vec![0.0f32; n_params],
            step: 0,
        }
    }

    pub fn update(
        &mut self,
        theta: &mut Theta,
        grad: &[f32],
        cfg: &ModelConfig,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
    ) {
        self.step += 1;
        let b1_corr = 1.0f32 - beta1.powi(self.step as i32);
        let b2_corr = 1.0f32 - beta2.powi(self.step as i32);
        for i in 0..theta.data.len() {
            let g = grad[i];
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            theta.data[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
        theta.enforce_c19_if_needed(cfg);
    }
}

#[derive(Clone, Debug)]
pub struct EvalReport {
    pub cov_hard: f64,
    pub cov_cert: f64,
    pub sound_count: usize,
    pub accepted_count: usize,
}

/// C23.4 validation evaluation (hard coverage + certified lower bound + T17.4 soundness audit).
pub fn evaluate_coverage(
    theta: &Theta,
    cfg: &ModelConfig,
    samples: &[Vec<u8>],
    b_alpha: usize,
    tau: f64,
    alpha_lse: f64,
) -> EvalReport {
    if samples.is_empty() {
        return EvalReport {
            cov_hard: 0.0,
            cov_cert: 0.0,
            sound_count: 0,
            accepted_count: 0,
        };
    }
    let mut accepted = 0usize;
    let mut sound = 0usize;
    let mut certified = 0usize;
    for e in samples {
        let n = e.len();
        let coords = coords_1d_c18(n);
        let r_e = BitMatrix::from_bytes_equality(e);
        let res = forward_hard_from_r(theta, cfg, e, &coords, &r_e, b_alpha);
        if let (Some(h_idx), Some(_c)) = (res.selected_head, &res.conclusion) {
            accepted += 1;
            let hr = &res.heads[h_idx];
            if verify_pullback(&hr.mu, &hr.r_c, &r_e, n) {
                sound += 1;
            }
        }
        let mut any_cert = false;
        for hr in &res.heads {
            if !hr.v_obs || !hr.ok_dec || !hr.ok_bank {
                continue;
            }
            let nc = hr.r_c.size();
            let c_coords = coords_1d_c18(nc);
            let phi_c = cfg.phi.eval_matrix_f32(&c_coords);
            let rc_d = hr.r_c.to_dense_f32(nc);
            let mc = vec![1.0f32; nc];
            let (h_c, _) = trunk_forward_f32(theta, cfg, &rc_d, &phi_c, &mc, true, false);
            let sm = eval_smooth_moule(theta, cfg, &h_c, nc, &hr.r_c, &r_e, &coords, tau, alpha_lse);
            if sm.certified {
                any_cert = true;
                break;
            }
        }
        if any_cert {
            certified += 1;
        }
    }
    let total = samples.len() as f64;
    EvalReport {
        cov_hard: (accepted as f64) / total,
        cov_cert: (certified as f64) / total,
        sound_count: sound,
        accepted_count: accepted,
    }
}

/// Numerical finite-difference verification of exact analytical backward pass (trunk + moule + LSE).
pub fn finite_diff_grad_check(cfg: &ModelConfig, rng: &mut Rng) -> Result<f64, String> {
    let mut theta = Theta::init_xavier(cfg, rng);
    let e = vec![0u8, 1, 0, 2, 1];
    let n = e.len();
    let coords = coords_1d_c18(n);
    let r_e = BitMatrix::from_bytes_equality(&e);
    let q_h = vec![0usize, 1, 3];
    let z_ids = vec![];
    let r_c = build_r_c(&r_e, &q_h, &z_ids);
    let nc = r_c.size();
    let c_coords = coords_1d_c18(nc);
    let phi_c = cfg.phi.eval_matrix_f32(&c_coords);
    let rc_d = r_c.to_dense_f32(nc);
    let mc = vec![1.0f32; nc];
    let tau = 0.7;
    let alpha = 3.0;

    let (h_c, cache_opt) = trunk_forward_f32(&theta, cfg, &rc_d, &phi_c, &mc, true, true);
    let cache = cache_opt.unwrap();
    let sm = eval_smooth_moule(&theta, cfg, &h_c, nc, &r_c, &r_e, &coords, tau, alpha);
    let mut grad = vec![0.0f32; theta.data.len()];
    let g_hc = backward_moule_logsumexp(
        &theta,
        cfg,
        &h_c,
        nc,
        &r_c,
        &coords,
        &sm.tilde_mu_f64,
        &sm.error_mat_f64,
        &sm.lse_weights_f64,
        tau,
        1.0,
        &mut grad,
    );
    backward_trunk_f32(&theta, cfg, &cache, &g_hc, &mut grad);

    let eval_loss = |th: &Theta| -> f64 {
        let (hc2, _) = trunk_forward_f32(th, cfg, &rc_d, &phi_c, &mc, true, false);
        eval_smooth_moule(th, cfg, &hc2, nc, &r_c, &r_e, &coords, tau, alpha).d_tilde
    };

    // Sample parameters across every active tensor (w_phi, w_c, rho_cau, w_t, w_q_d, w_k_d, layer 0).
    let mut indices = vec![
        theta.off.w_phi,
        theta.off.w_c,
        theta.off.rho_cau,
        theta.off.w_t,
        theta.off.w_q_d,
        theta.off.w_k_d,
    ];
    let lo = &theta.off.layers[0];
    indices.extend_from_slice(&[lo.w_q, lo.w_k, lo.w_v, lo.beta_0, lo.beta_1, lo.gamma, lo.w_1, lo.c_1, lo.w_2, lo.c_2]);
    if let (Some(lg), Some(lb)) = (lo.ln_gamma, lo.ln_beta) {
        indices.push(lg);
        indices.push(lb);
    }

    let eps = 5e-3f32; // suitable for f32 forward trunk differences
    let mut max_rel_err = 0.0f64;
    for idx in indices {
        let orig = theta.data[idx];
        theta.data[idx] = orig + eps;
        let lp = eval_loss(&theta);
        theta.data[idx] = orig - eps;
        let lm = eval_loss(&theta);
        theta.data[idx] = orig;
        let num = (lp - lm) / (2.0 * (eps as f64));
        let ana = grad[idx] as f64;
        let denom = num.abs().max(ana.abs()).max(1e-3);
        let rel = (num - ana).abs() / denom;
        if rel > max_rel_err {
            max_rel_err = rel;
        }
    }
    Ok(max_rel_err)
}

#[derive(Clone, Debug)]
pub struct TrainHistoryRow {
    pub step: usize,
    pub tau: f64,
    pub cov_hard: f64,
    pub cov_cert: f64,
    pub avg_d_tilde: f64,
}

fn anneal_log(start: f64, end: f64, frac: f64) -> f64 {
    start * (end / start).powf(frac.clamp(0.0, 1.0))
}

/// Complete Phase 0/1/2 training loop (C22) with Adam + LOO REINFORCE + optional reflexive aux batch.
pub fn train_model(
    cfg: &ModelConfig,
    tcfg: &TrainConfig,
    corpus: Option<&[u8]>,
) -> (Theta, Vec<TrainHistoryRow>, EvalReport) {
    let mut rng = Rng::from_seed(tcfg.seed);
    let mut theta = Theta::init_xavier(cfg, &mut rng);
    let mut adam = AdamState::new(theta.data.len());
    let mut val_set = Vec::with_capacity(tcfg.val_size);
    for _ in 0..tcfg.val_size {
        val_set.push(sample_training_perception(tcfg, corpus, &mut rng));
    }

    let mut ema_baseline = vec![0.0f64; cfg.heads];
    let mut history = Vec::new();
    let log_every = (tcfg.steps / 10).max(1);

    for step in 1..=tcfg.steps {
        let frac = ((step - 1) as f64) / (tcfg.steps.max(2) - 1) as f64;
        let tau = anneal_log(tcfg.tau_start, tcfg.tau_end, frac);
        let tau_pol = anneal_log(tcfg.tau_pol_start, tcfg.tau_pol_end, frac);
        let alpha_lse = anneal_log(tcfg.alpha_start, tcfg.alpha_end, frac);

        let mut grad = vec![0.0f32; theta.data.len()];
        let mut batch_rewards = vec![vec![0.0f64; tcfg.batch_size]; cfg.heads];
        struct SampleSaved {
            n: usize,
            r_dense: Vec<f32>,
            eff_cache: TrunkCache,
            h_bar: Vec<f32>,
            n_lat_s: usize,
            z_s: Vec<usize>,
            ell_psis: Vec<Vec<f32>>,
            psis: Vec<Vec<usize>>,
        }
        let mut saved = Vec::with_capacity(tcfg.batch_size);
        let mut sum_d_tilde = 0.0f64;
        let mut n_d_tilde = 0usize;

        for b_idx in 0..tcfg.batch_size {
            let mut e = sample_training_perception(tcfg, corpus, &mut rng);
            if tcfg.reflexive_aux && b_idx % 4 == 3 && e.len() * e.len() <= tcfg.n_max {
                let r0 = BitMatrix::from_bytes_equality(&e);
                let mut flat = Vec::with_capacity(e.len() * e.len());
                for p in 0..e.len() {
                    for q in 0..e.len() {
                        flat.push(if r0.get(p, q) { 1u8 } else { 0u8 });
                    }
                }
                e = flat;
            }
            let n = e.len();
            let coords = coords_1d_c18(n);
            let r_e = BitMatrix::from_bytes_equality(&e);
            let k_e = r_e.rank_k_formula(n);
            let r_dense = r_e.to_dense_f32(n);
            let phi_e = cfg.phi.eval_matrix_f32(&coords);
            let mask_e = vec![1.0f32; n];
            let (h, eff_cache_opt) =
                trunk_forward_f32(&theta, cfg, &r_dense, &phi_e, &mask_e, false, true);
            let eff_cache = eff_cache_opt.unwrap();
            let h_bar = mean_pool_h(&h, n, cfg.d);

            // Sample latents from softmax(logits / tau_pol)
            let (n_lat_s, z_s) = if cfg.n_bar > 0 {
                let lg_n = latent_count_logits(&theta, cfg, &h_bar);
                let mut p_n = vec![0.0f32; lg_n.len()];
                softmax_row_f32(&lg_n, tau_pol as f32, &mut p_n);
                let nl = rng.sample_categorical_f32(&p_n);
                let mut zs = Vec::with_capacity(nl);
                for s in 0..nl {
                    let lg_z = latent_class_logits(&theta, cfg, &h_bar, s);
                    let mut p_z = vec![0.0f32; lg_z.len()];
                    softmax_row_f32(&lg_z, tau_pol as f32, &mut p_z);
                    zs.push(rng.sample_categorical_f32(&p_z));
                }
                (nl, zs)
            } else {
                (0, Vec::new())
            };

            let mut ell_psis = Vec::with_capacity(cfg.heads);
            let mut psis = Vec::with_capacity(cfg.heads);
            let mut solved_before = false;
            let mut best_head_for_mu: Option<(usize, f64)> = None;
            let mut per_head_r_c = Vec::with_capacity(cfg.heads);
            let mut per_head_sm = Vec::with_capacity(cfg.heads);
            let mut per_head_h_c = Vec::with_capacity(cfg.heads);
            let mut per_head_c_cache = Vec::with_capacity(cfg.heads);

            let mut row_p = vec![0.0f32; n];
            for h_idx in 0..cfg.heads {
                let ell_psi = obs_logits_f32(&theta, cfg, &h, &r_dense, n, h_idx);
                let mut psi = Vec::with_capacity(n);
                for p in 0..n {
                    softmax_row_f32(&ell_psi[p * n..(p + 1) * n], tau_pol as f32, &mut row_p);
                    psi.push(rng.sample_categorical_f32(&row_p));
                }
                let q_h = extract_image_ordered(&psi, n);
                let nc = q_h.len() + n_lat_s;
                let ok_bank = nc <= tcfg.m_c_tr;
                let v_obs = if cfg.obs_gate {
                    is_in_monoid_r(&psi, &r_e, n)
                } else {
                    true
                };
                let dec = dec_allocate_latents(&e, &z_s, tcfg.b_tr);
                let r_c = build_r_c(&r_e, &q_h, &z_s);
                let k_c = r_c.rank_k_formula(nc);

                let c_coords = coords_1d_c18(nc);
                let phi_c = cfg.phi.eval_matrix_f32(&c_coords);
                let rc_d = r_c.to_dense_f32(nc);
                let mask_c = vec![1.0f32; nc];
                let (h_c, c_cache_opt) =
                    trunk_forward_f32(&theta, cfg, &rc_d, &phi_c, &mask_c, true, true);
                let sm = eval_smooth_moule(&theta, cfg, &h_c, nc, &r_c, &r_e, &coords, tau, alpha_lse);
                let v_ver = verify_pullback(&sm.mu_hard, &r_c, &r_e, n);
                let v_h = v_obs && v_ver && dec.ok && ok_bank;

                let seq_mask = if solved_before { 0.0 } else { 1.0 };
                let r_h = (if v_h { seq_mask } else { 0.0 })
                    + seq_mask * tcfg.lambda_d * (-sm.d_tau)
                    - tcfg.lambda_k * (k_e - k_c).max(0.0)
                    - if cfg.obs_gate && !v_obs {
                        tcfg.lambda_obs
                    } else {
                        0.0
                    };
                batch_rewards[h_idx][b_idx] = r_h;
                if v_h {
                    solved_before = true;
                }
                if ok_bank {
                    match best_head_for_mu {
                        None => best_head_for_mu = Some((h_idx, sm.d_tau)),
                        Some((_, cur_best)) if sm.d_tau < cur_best => {
                            best_head_for_mu = Some((h_idx, sm.d_tau));
                        }
                        _ => {}
                    }
                }
                ell_psis.push(ell_psi);
                psis.push(psi);
                per_head_r_c.push(r_c);
                per_head_sm.push(sm);
                per_head_h_c.push(h_c);
                per_head_c_cache.push(c_cache_opt.unwrap());
            }

            // Smooth LogSumExp moule gradient on best bank-valid head (D23.1)
            if let Some((bh, _)) = best_head_for_mu {
                let sm = &per_head_sm[bh];
                sum_d_tilde += sm.d_tilde;
                n_d_tilde += 1;
                let nc = per_head_r_c[bh].size();
                let mu_w = tcfg.mu_loss_weight / (tcfg.batch_size as f64);
                let g_hc = backward_moule_logsumexp(
                    &theta,
                    cfg,
                    &per_head_h_c[bh],
                    nc,
                    &per_head_r_c[bh],
                    &coords,
                    &sm.tilde_mu_f64,
                    &sm.error_mat_f64,
                    &sm.lse_weights_f64,
                    tau,
                    mu_w,
                    &mut grad,
                );
                backward_trunk_f32(&theta, cfg, &per_head_c_cache[bh], &g_hc, &mut grad);
            }

            // Optional 1D reflexive coherence term C10.6(iii) placeholder check (kept strictly inside 1D):
            // Note: implemented via explicit analytic target when `coherence_1d` is enabled.
            if tcfg.coherence_1d && cfg.phi.q >= 2 && n * n <= tcfg.n_max {
                if let Some((bh, _)) = best_head_for_mu {
                    let nc = per_head_r_c[bh].size();
                    if nc * nc <= tcfg.m_c_tr {
                        let r_rc = reflect_leaf(&per_head_r_c[bh], nc);
                        let r_re = reflect_leaf(&r_e, n);
                        let c2 = coords_1d_c18(nc * nc);
                        let phi_c2 = cfg.phi.eval_matrix_f32(&c2);
                        let rcd2 = r_rc.to_dense_f32(nc * nc);
                        let mc2 = vec![1.0f32; nc * nc];
                        let (hc2, cc2_opt) =
                            trunk_forward_f32(&theta, cfg, &rcd2, &phi_c2, &mc2, true, true);
                        let e2_coords = coords_1d_c18(n * n);
                        let sm2 = eval_smooth_moule(
                            &theta,
                            cfg,
                            &hc2,
                            nc * nc,
                            &r_rc,
                            &r_re,
                            &e2_coords,
                            tau,
                            alpha_lse,
                        );
                        let g_hc2 = backward_moule_logsumexp(
                            &theta,
                            cfg,
                            &hc2,
                            nc * nc,
                            &r_rc,
                            &e2_coords,
                            &sm2.tilde_mu_f64,
                            &sm2.error_mat_f64,
                            &sm2.lse_weights_f64,
                            tau,
                            0.25 * tcfg.mu_loss_weight / (tcfg.batch_size as f64),
                            &mut grad,
                        );
                        backward_trunk_f32(&theta, cfg, &cc2_opt.unwrap(), &g_hc2, &mut grad);
                    }
                }
            }

            saved.push(SampleSaved {
                n,
                r_dense,
                eff_cache,
                h_bar,
                n_lat_s,
                z_s,
                ell_psis,
                psis,
            });
        }

        // REINFORCE backward pass with LOO baseline (EMA fallback when batch_size == 1)
        let pol_scale = (tcfg.pol_loss_weight as f32) / (tcfg.batch_size as f32);
        for (b_idx, s) in saved.iter().enumerate() {
            let mut g_h_eff = vec![0.0f32; s.n * cfg.d];
            let mut mean_adv = 0.0f64;
            for h_idx in 0..cfg.heads {
                let r_val = batch_rewards[h_idx][b_idx];
                let base = if tcfg.batch_size >= 2 {
                    let sum: f64 = batch_rewards[h_idx].iter().sum();
                    (sum - r_val) / ((tcfg.batch_size - 1) as f64)
                } else {
                    let b = ema_baseline[h_idx];
                    ema_baseline[h_idx] = 0.9 * ema_baseline[h_idx] + 0.1 * r_val;
                    b
                };
                let adv = (r_val - base) * (pol_scale as f64);
                mean_adv += adv;
                backward_policy_head(
                    &theta,
                    cfg,
                    &s.eff_cache.h_out,
                    &s.r_dense,
                    s.n,
                    h_idx,
                    &s.ell_psis[h_idx],
                    &s.psis[h_idx],
                    tau_pol as f32,
                    adv as f32,
                    &mut grad,
                    &mut g_h_eff,
                );
            }
            let lat_adv = mean_adv / (cfg.heads as f64);
            backward_policy_latents(
                &theta,
                cfg,
                &s.h_bar,
                s.n,
                s.n_lat_s,
                &s.z_s,
                tau_pol as f32,
                lat_adv as f32,
                &mut grad,
                &mut g_h_eff,
            );
            backward_trunk_f32(&theta, cfg, &s.eff_cache, &g_h_eff, &mut grad);
        }

        // Project gradient onto C19 subspace before clipping and Adam moment updates.
        if cfg.sliding_mode == crate::phi::SlidingMode::GlobalPeriodic {
            let dp = cfg.phi.dim();
            let d = cfg.d;
            cfg.phi.project_rows_c19_f32(&mut grad[theta.off.w_phi..theta.off.w_phi + dp * d], d);
            cfg.phi.project_rows_c19_f32(&mut grad[theta.off.w_t..theta.off.w_t + dp * d], d);
            for lo in &theta.off.layers {
                cfg.phi.project_gamma_c19_f32(&mut grad[lo.gamma..lo.gamma + dp * dp]);
            }
        }

        // Gradient norm clipping (explicitly documented: max L2 norm = 5.0)
        let mut norm_sq = 0.0f64;
        for &g in &grad {
            norm_sq += (g as f64) * (g as f64);
        }
        let norm = norm_sq.sqrt();
        if norm > 5.0 {
            let s = (5.0 / norm) as f32;
            for g in &mut grad {
                *g *= s;
            }
        }

        adam.update(
            &mut theta,
            &grad,
            cfg,
            tcfg.lr,
            tcfg.beta1,
            tcfg.beta2,
            tcfg.eps_adam,
        );

        if step == 1 || step % log_every == 0 || step == tcfg.steps {
            let rep = evaluate_coverage(&theta, cfg, &val_set, tcfg.b_tr, tau, alpha_lse);
            history.push(TrainHistoryRow {
                step,
                tau,
                cov_hard: rep.cov_hard,
                cov_cert: rep.cov_cert,
                avg_d_tilde: if n_d_tilde > 0 {
                    sum_d_tilde / (n_d_tilde as f64)
                } else {
                    1.0
                },
            });
        }
    }

    let final_rep = evaluate_coverage(&theta, cfg, &val_set, tcfg.b_tr, tcfg.tau_end, tcfg.alpha_end);
    (theta, history, final_rep)
}

/// Convenience helper checking DTypeMoule::F32 vs F64 margin warning (§28).
pub fn check_fp32_clamp_warning(cfg: &ModelConfig) -> Option<String> {
    if cfg.dtype_moule == DTypeMoule::F32 && cfg.m_c_inf >= 256 && cfg.phi.q_a < 16 {
        Some(format!(
            "WARNING: dtype_moule=fp32 with m_c_inf={} and Q_a={} is close to/past fp32 clamping collapse (breaks at n_c>=275 for Q_a=4); prefer --dtype-moule fp64 or --q-a 256",
            cfg.m_c_inf, cfg.phi.q_a
        ))
    } else {
        None
    }
}