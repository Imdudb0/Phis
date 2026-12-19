//! Relaxation softmax du moule (D23.1), certificat de durcissement (L23.2, P23.3, C23.4)
//! et retropropagation analytique exacte (sans approximation ni dependance externe)
//! pour :
//! - le tronc relationnel RAL^L (D15.3, R26.2 LN affine, P28.3 translation) ;
//! - le moule lisse D^h_tau = ||mu_tau R_c mu_tau^T - R||_max et la coherence reflexive C10.6(iii) ;
//! - l'etage discret Obs/Con via REINFORCE / LOO (grad log pi) ou Gumbel-Softmax straight-through.

use std::f64::consts::PI;

use crate::canonical::CanonicalScratch;
use crate::config::{LayerLayout, ModelConfig, PhisError, Span, ThetaLayout, LN_EPS};
use crate::distributions::Rng;
use crate::network::{build_cause_leaf, hardmax, Role};

/// Cache complet d'une passe avant du tronc RAL^L necessaire a la retropropagation exacte.
#[derive(Debug, Clone)]
pub struct LayerCache {
    h_in: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    attn: Vec<f64>,
    /// Logits bruts d'attention (n x n), necessaires pour dm_q quand m_q = 0 (Gumbel-ST).
    ell: Vec<f64>,
    max_active: Vec<f64>,
    sum_active: Vec<f64>,
    h_prime: Vec<f64>,
    x_hat: Vec<f64>,
    inv_std: Vec<f64>,
    ln_out: Vec<f64>,
    ffn_pre: Vec<f64>,
    ffn_hid: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct TrunkCache {
    n: usize,
    role: Role,
    r: Vec<f64>,
    mask: Vec<f64>,
    phi_mat: Vec<f64>,
    deg: Vec<f64>,
    h0_unmasked: Vec<f64>,
    layers: Vec<LayerCache>,
    pub output: Vec<f64>,
}

/// Decoupage des gradients par bloc de parametres (utile pour E2 : variance par bloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockGradStats {
    pub norm2_trunk: f64,
    pub norm2_obs: f64,
    pub norm2_lat: f64,
    pub norm2_mold: f64,
    pub norm2_total: f64,
}

pub fn block_grad_stats(grad: &[f64], layout: &ThetaLayout) -> BlockGradStats {
    let sum_sq = |s: Span| -> f64 {
        grad[s.offset..s.end()].iter().map(|v| v * v).sum()
    };
    let mut n_trunk = sum_sq(layout.w_c) + sum_sq(layout.rho_eff) + sum_sq(layout.rho_cau);
    if let Some(s) = layout.w_phi {
        n_trunk += sum_sq(s);
    }
    for l in &layout.layers {
        n_trunk += sum_sq(l.w_q)
            + sum_sq(l.w_k)
            + sum_sq(l.w_v)
            + grad[l.beta_0] * grad[l.beta_0]
            + grad[l.beta_1] * grad[l.beta_1]
            + sum_sq(l.gamma)
            + sum_sq(l.w_1)
            + sum_sq(l.c_1)
            + sum_sq(l.w_2)
            + sum_sq(l.c_2);
        if let Some(s) = l.ln_gamma {
            n_trunk += sum_sq(s);
        }
        if let Some(s) = l.ln_beta {
            n_trunk += sum_sq(s);
        }
    }

    let mut n_obs = sum_sq(layout.e_h)
        + sum_sq(layout.w_psi_q)
        + sum_sq(layout.w_psi_k)
        + grad[layout.beta_psi_0] * grad[layout.beta_psi_0];
    if let Some(idx) = layout.beta_psi_1 {
        n_obs += grad[idx] * grad[idx];
    }

    let n_lat = sum_sq(layout.w_n) + sum_sq(layout.w_z);

    let mut n_mold = sum_sq(layout.w_t) + sum_sq(layout.w_d_q) + sum_sq(layout.w_d_k);
    if let Some(idx) = layout.gamma_phase {
        n_mold += grad[idx] * grad[idx];
    }

    BlockGradStats {
        norm2_trunk: n_trunk,
        norm2_obs: n_obs,
        norm2_lat: n_lat,
        norm2_mold: n_mold,
        norm2_total: n_trunk + n_obs + n_lat + n_mold,
    }
}

/// Passe avant du tronc avec cache analytique. Accepte R et m continus (dans [0, 1])
/// pour le passage exact de Gumbel-ST ; coincide bit-a-bit avec `PhisNetwork::trunk_forward`
/// lorsque R et m sont binaires {0, 1}.
pub fn trunk_forward_cached(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    r: &[f64],
    coords: &[(usize, usize)],
    mask: &[f64],
    role: Role,
) -> Result<TrunkCache, PhisError> {
    let n = coords.len();
    if r.len() != n * n {
        return Err(PhisError::IndexOutOfBounds {
            context: "trunk_forward_cached r.len",
            index: r.len(),
            limit: n * n,
        });
    }
    if mask.len() != n {
        return Err(PhisError::IndexOutOfBounds {
            context: "trunk_forward_cached mask.len",
            index: mask.len(),
            limit: n,
        });
    }
    let d = cfg.d;
    let d_ff = cfg.d_ff;
    let d_phi = cfg.d_phi;
    let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();

    let mut phi_mat = vec![0.0_f64; n * d_phi];
    for p in 0..n {
        let (i, j) = coords[p];
        if i == 0 || j == 0 {
            return Err(PhisError::InvalidCoordinate { i, j });
        }
        cfg.phi.eval_into(i, j, &mut phi_mat[p * d_phi..(p + 1) * d_phi]);
    }

    let w_c = &theta[layout.w_c.offset..layout.w_c.end()];
    let rho = match role {
        Role::Eff => &theta[layout.rho_eff.offset..layout.rho_eff.end()],
        Role::Cau => &theta[layout.rho_cau.offset..layout.rho_cau.end()],
    };
    let w_phi_opt = layout.w_phi.map(|s| &theta[s.offset..s.end()]);

    let mut deg = vec![0.0_f64; n];
    let mut h0_unmasked = vec![0.0_f64; n * d];
    let mut h = vec![0.0_f64; n * d];
    for p in 0..n {
        let mut dp = 0.0_f64;
        for q in 0..n {
            dp += r[p * n + q] * mask[q];
        }
        deg[p] = dp;
        let mp = mask[p];
        let phi_p = &phi_mat[p * d_phi..(p + 1) * d_phi];
        for j in 0..d {
            let mut val = dp * w_c[j] + rho[j];
            if let Some(w_phi) = w_phi_opt {
                for a in 0..d_phi {
                    val += phi_p[a] * w_phi[a * d + j];
                }
            }
            h0_unmasked[p * d + j] = val;
            h[p * d + j] = mp * val;
        }
    }

    let mut layer_caches = Vec::with_capacity(cfg.layers);
    for layer in &layout.layers {
        let h_in = h.clone();
        let w_q = &theta[layer.w_q.offset..layer.w_q.end()];
        let w_k = &theta[layer.w_k.offset..layer.w_k.end()];
        let w_v = &theta[layer.w_v.offset..layer.w_v.end()];
        let beta_0 = theta[layer.beta_0];
        let beta_1 = theta[layer.beta_1];
        let phi_bias = compute_spatial_bias_raw(cfg, theta, layer, &phi_mat, n);

        let q = matmul_dense(&h_in, w_q, n, d, d);
        let k = matmul_dense(&h_in, w_k, n, d, d);
        let v = matmul_dense(&h_in, w_v, n, d, d);

        let mut ell = vec![0.0_f64; n * n];
        let mut attn = vec![0.0_f64; n * n];
        let mut max_active = vec![f64::NEG_INFINITY; n];
        let mut sum_active = vec![0.0_f64; n];
        let mut h_prime = vec![0.0_f64; n * d];

        for p in 0..n {
            let mut mx = f64::NEG_INFINITY;
            for qp in 0..n {
                let mut dot = 0.0_f64;
                for j in 0..d {
                    dot += q[p * d + j] * k[qp * d + j];
                }
                let rpq = r[p * n + qp];
                let eq_bias = beta_0 + rpq * (beta_1 - beta_0);
                let e = dot * inv_sqrt_d + eq_bias + phi_bias[p * n + qp];
                ell[p * n + qp] = e;
                if mask[qp] > 0.0 && e > mx {
                    mx = e;
                }
            }
            if !mx.is_finite() {
                mx = 0.0;
            }
            max_active[p] = mx;

            let mut denom = 0.0_f64;
            for qp in 0..n {
                if mask[qp] > 0.0 {
                    let w = mask[qp] * (ell[p * n + qp] - mx).exp();
                    attn[p * n + qp] = w;
                    denom += w;
                }
            }
            sum_active[p] = denom;
            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            for qp in 0..n {
                attn[p * n + qp] *= inv_denom;
            }

            for j in 0..d {
                let mut acc = h_in[p * d + j];
                for qp in 0..n {
                    acc += attn[p * n + qp] * v[qp * d + j];
                }
                h_prime[p * d + j] = acc;
            }
        }

        // LayerNorm + FFN
        let ln_gamma = layer.ln_gamma.map(|s| &theta[s.offset..s.end()]);
        let ln_beta = layer.ln_beta.map(|s| &theta[s.offset..s.end()]);
        let w_1 = &theta[layer.w_1.offset..layer.w_1.end()];
        let c_1 = &theta[layer.c_1.offset..layer.c_1.end()];
        let w_2 = &theta[layer.w_2.offset..layer.w_2.end()];
        let c_2 = &theta[layer.c_2.offset..layer.c_2.end()];

        let mut x_hat = vec![0.0_f64; n * d];
        let mut inv_std = vec![0.0_f64; n];
        let mut ln_out = vec![0.0_f64; n * d];
        let mut ffn_pre = vec![0.0_f64; n * d_ff];
        let mut ffn_hid = vec![0.0_f64; n * d_ff];
        let mut h_next = vec![0.0_f64; n * d];

        for p in 0..n {
            let hp = &h_prime[p * d..(p + 1) * d];
            let mean = hp.iter().sum::<f64>() / (d as f64);
            let var = hp.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (d as f64);
            let istd = 1.0 / (var + LN_EPS).sqrt();
            inv_std[p] = istd;
            for j in 0..d {
                let xh = (hp[j] - mean) * istd;
                x_hat[p * d + j] = xh;
                let mut y = xh;
                if let Some(g) = ln_gamma {
                    y *= g[j];
                }
                if let Some(b) = ln_beta {
                    y += b[j];
                }
                ln_out[p * d + j] = y;
            }

            for f in 0..d_ff {
                let mut acc = c_1[f];
                for j in 0..d {
                    acc += ln_out[p * d + j] * w_1[j * d_ff + f];
                }
                ffn_pre[p * d_ff + f] = acc;
                ffn_hid[p * d_ff + f] = if acc > 0.0 { acc } else { 0.0 };
            }

            let mp = mask[p];
            for j in 0..d {
                let mut acc = hp[j] + c_2[j];
                for f in 0..d_ff {
                    acc += ffn_hid[p * d_ff + f] * w_2[f * d + j];
                }
                h_next[p * d + j] = mp * acc;
            }
        }

        layer_caches.push(LayerCache {
            h_in,
            q,
            k,
            v,
            attn,
            ell,
            max_active,
            sum_active,
            h_prime,
            x_hat,
            inv_std,
            ln_out,
            ffn_pre,
            ffn_hid,
        });
        h = h_next;
    }

    Ok(TrunkCache {
        n,
        role,
        r: r.to_vec(),
        mask: mask.to_vec(),
        phi_mat,
        deg,
        h0_unmasked,
        layers: layer_caches,
        output: h,
    })
}

/// Retropropagation analytique exacte dans le tronc RAL^L.
/// Accumule dans `grad_theta` et retourne `(grad_r, grad_mask)`.
pub fn trunk_backward(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    cache: &TrunkCache,
    d_out: &[f64],
    grad_theta: &mut [f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = cache.n;
    let d = cfg.d;
    let d_ff = cfg.d_ff;
    let d_phi = cfg.d_phi;
    let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();

    let mut d_h = d_out.to_vec();
    let mut d_r = vec![0.0_f64; n * n];
    let mut d_mask = vec![0.0_f64; n];

    for l_idx in (0..cfg.layers).rev() {
        let layer = &layout.layers[l_idx];
        let lc = &cache.layers[l_idx];

        let ln_gamma = layer.ln_gamma.map(|s| &theta[s.offset..s.end()]);
        let w_1 = &theta[layer.w_1.offset..layer.w_1.end()];
        let w_2 = &theta[layer.w_2.offset..layer.w_2.end()];
        let w_q = &theta[layer.w_q.offset..layer.w_q.end()];
        let w_k = &theta[layer.w_k.offset..layer.w_k.end()];
        let w_v = &theta[layer.w_v.offset..layer.w_v.end()];
        let beta_0 = theta[layer.beta_0];
        let beta_1 = theta[layer.beta_1];
        let c_2 = &theta[layer.c_2.offset..layer.c_2.end()];

        // 1. FFN + LN backward
        let mut d_hp = vec![0.0_f64; n * d];
        let mut d_ln = vec![0.0_f64; d];
        let mut d_xhat = vec![0.0_f64; d];
        let mut d_hid = vec![0.0_f64; d_ff];

        for p in 0..n {
            let mp = cache.mask[p];
            // Reconstruit ffn_out unmasked pour d_mask[p]
            let mut dm_acc = 0.0_f64;
            for j in 0..d {
                let mut unmasked = lc.h_prime[p * d + j] + c_2[j];
                for f in 0..d_ff {
                    unmasked += lc.ffn_hid[p * d_ff + f] * w_2[f * d + j];
                }
                dm_acc += d_h[p * d + j] * unmasked;
            }
            d_mask[p] += dm_acc;

            if mp == 0.0 {
                continue;
            }

            let d_ffn_row = &d_h[p * d..(p + 1) * d];
            // d_out_unmasked = mp * d_h[p]
            for j in 0..d {
                let g = mp * d_ffn_row[j];
                d_hp[p * d + j] += g;
                grad_theta[layer.c_2.offset + j] += g;
            }

            for f in 0..d_ff {
                let mut acc = 0.0_f64;
                let h_f = lc.ffn_hid[p * d_ff + f];
                for j in 0..d {
                    let g = mp * d_ffn_row[j];
                    acc += g * w_2[f * d + j];
                    grad_theta[layer.w_2.offset + f * d + j] += h_f * g;
                }
                d_hid[f] = if lc.ffn_pre[p * d_ff + f] > 0.0 {
                    acc
                } else {
                    0.0
                };
            }

            d_ln.fill(0.0);
            for f in 0..d_ff {
                let g = d_hid[f];
                if g == 0.0 {
                    continue;
                }
                grad_theta[layer.c_1.offset + f] += g;
                for j in 0..d {
                    grad_theta[layer.w_1.offset + j * d_ff + f] += lc.ln_out[p * d + j] * g;
                    d_ln[j] += g * w_1[j * d_ff + f];
                }
            }

            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            for j in 0..d {
                let xh = lc.x_hat[p * d + j];
                if let Some(lg) = layer.ln_gamma {
                    grad_theta[lg.offset + j] += d_ln[j] * xh;
                }
                if let Some(lb) = layer.ln_beta {
                    grad_theta[lb.offset + j] += d_ln[j];
                }
                let dxh = match ln_gamma {
                    Some(g) => d_ln[j] * g[j],
                    None => d_ln[j],
                };
                d_xhat[j] = dxh;
                s1 += dxh;
                s2 += dxh * xh;
            }
            let scale = lc.inv_std[p] / (d as f64);
            let df = d as f64;
            for j in 0..d {
                let xh = lc.x_hat[p * d + j];
                d_hp[p * d + j] += scale * (df * d_xhat[j] - s1 - xh * s2);
            }
        }

        // 2. Attention relationnelle masquee + residuelle backward
        let mut d_h_prev = d_hp.clone();
        let mut d_q = vec![0.0_f64; n * d];
        let mut d_k = vec![0.0_f64; n * d];
        let mut d_v = vec![0.0_f64; n * d];
        let mut d_ell = vec![0.0_f64; n * n];
        let mut d_a_row = vec![0.0_f64; n];

        for p in 0..n {
            let mut dot_ad = 0.0_f64;
            for qp in 0..n {
                let mut g = 0.0_f64;
                for j in 0..d {
                    g += d_hp[p * d + j] * lc.v[qp * d + j];
                }
                d_a_row[qp] = g;
                let a = lc.attn[p * n + qp];
                dot_ad += a * g;
                for j in 0..d {
                    d_v[qp * d + j] += a * d_hp[p * d + j];
                }
            }

            let denom = lc.sum_active[p];
            let mx = lc.max_active[p];
            for qp in 0..n {
                let a = lc.attn[p * n + qp];
                let mq = cache.mask[qp];
                let diff = d_a_row[qp] - dot_ad;

                // d_mask[qp] exact (y compris quand mq == 0 pour Gumbel-ST)
                if denom > 0.0 {
                    if mq > 0.0 {
                        d_mask[qp] += (a / mq) * diff;
                    } else {
                        let e_rel = (lc.ell[p * n + qp] - mx).clamp(-40.0, 40.0).exp();
                        d_mask[qp] += (e_rel / denom) * diff;
                    }
                }

                let de = a * diff;
                d_ell[p * n + qp] = de;

                let rpq = cache.r[p * n + qp];
                grad_theta[layer.beta_1] += de * rpq;
                grad_theta[layer.beta_0] += de * (1.0 - rpq);
                d_r[p * n + qp] += de * (beta_1 - beta_0);

                let s = de * inv_sqrt_d;
                for j in 0..d {
                    d_q[p * d + j] += s * lc.k[qp * d + j];
                    d_k[qp * d + j] += s * lc.q[p * d + j];
                }
            }
        }

        // Biais spatial Gamma backward
        if cfg.flags.w_phi_zero {
            let k_freqs = d_phi / 2;
            for p in 0..n {
                let phi_p = &cache.phi_mat[p * d_phi..(p + 1) * d_phi];
                for qp in 0..n {
                    let de = d_ell[p * n + qp];
                    if de == 0.0 {
                        continue;
                    }
                    let phi_q = &cache.phi_mat[qp * d_phi..(qp + 1) * d_phi];
                    for k in 0..k_freqs {
                        let cp = phi_p[2 * k];
                        let sp = phi_p[2 * k + 1];
                        let cq = phi_q[2 * k];
                        let sq = phi_q[2 * k + 1];
                        grad_theta[layer.gamma.offset + 2 * k] += de * (cp * cq + sp * sq);
                        grad_theta[layer.gamma.offset + 2 * k + 1] += de * (sp * cq - cp * sq);
                    }
                }
            }
        } else {
            // d_Gamma = Phi^T * d_ell * Phi
            let mut tmp = vec![0.0_f64; n * d_phi];
            for p in 0..n {
                for b in 0..d_phi {
                    let mut acc = 0.0_f64;
                    for qp in 0..n {
                        acc += d_ell[p * n + qp] * cache.phi_mat[qp * d_phi + b];
                    }
                    tmp[p * d_phi + b] = acc;
                }
            }
            for a in 0..d_phi {
                for b in 0..d_phi {
                    let mut acc = 0.0_f64;
                    for p in 0..n {
                        acc += cache.phi_mat[p * d_phi + a] * tmp[p * d_phi + b];
                    }
                    grad_theta[layer.gamma.offset + a * d_phi + b] += acc;
                }
            }
        }

        // Projections Q, K, V backward
        accumulate_matmul_bwd(&lc.h_in, w_q, &d_q, n, d, d, &mut d_h_prev, &mut grad_theta[layer.w_q.offset..layer.w_q.end()]);
        accumulate_matmul_bwd(&lc.h_in, w_k, &d_k, n, d, d, &mut d_h_prev, &mut grad_theta[layer.w_k.offset..layer.w_k.end()]);
        accumulate_matmul_bwd(&lc.h_in, w_v, &d_v, n, d, d, &mut d_h_prev, &mut grad_theta[layer.w_v.offset..layer.w_v.end()]);

        d_h = d_h_prev;
    }

    // 3. Initialisation H^0 backward
    let rho_span = match cache.role {
        Role::Eff => layout.rho_eff,
        Role::Cau => layout.rho_cau,
    };
    let w_c = &theta[layout.w_c.offset..layout.w_c.end()];
    for p in 0..n {
        let mut dm = 0.0_f64;
        let mp = cache.mask[p];
        let mut d_deg = 0.0_f64;
        for j in 0..d {
            let g_raw = d_h[p * d + j];
            dm += g_raw * cache.h0_unmasked[p * d + j];
            let g = mp * g_raw;
            d_deg += g * w_c[j];
            grad_theta[layout.w_c.offset + j] += cache.deg[p] * g;
            grad_theta[rho_span.offset + j] += g;
            if let Some(w_phi_span) = layout.w_phi {
                for a in 0..d_phi {
                    grad_theta[w_phi_span.offset + a * d + j] += cache.phi_mat[p * d_phi + a] * g;
                }
            }
        }
        d_mask[p] += dm;
        for qp in 0..n {
            d_r[p * n + qp] += d_deg * cache.mask[qp];
            d_mask[qp] += d_deg * cache.r[p * n + qp];
        }
    }

    (d_r, d_mask)
}

/// Evaluation et certificat du moule lisse a temperature tau (D23.1, L23.2, P23.3, C23.4).
#[derive(Debug, Clone)]
pub struct SoftMoldEval {
    /// Matrice stochastique en lignes mu_tau (n_eff x n_slots).
    pub mu_tau: Vec<f64>,
    /// Logits bruts ell^D (n_eff x n_slots).
    pub logits: Vec<f64>,
    /// Durcissement deterministe mu_h (indices 0-bases dans 0..n_slots).
    pub mu_hard: Vec<usize>,
    /// Defaut lisse D^h_tau = ||mu_tau R_c mu_tau^T - R||_max (D23.1).
    pub d_tau: f64,
    /// Defaut dur D(mu_h) in {0, 1} (0 <=> porte = 1).
    pub d_hard: f64,
    /// Masse maximale hors argmax : eta_tau = 1 - min_p max_q mu_tau[p, q] (L23.2).
    pub eta_tau: f64,
    /// Marge minimale des lignes gamma (f64::INFINITY si 1 seul slot actif).
    pub min_margin: f64,
    /// Borne L16.2 : (n_active - 1) * exp(-gamma / tau).
    pub eta_bound: f64,
    /// Certificat L23.2 : d_tau < 1 - 4 * eta_tau.
    pub certified: bool,
    /// Condition P23.3 : (n_active - 1) * exp(-gamma / tau) < 1/8.
    pub p23_3_ready: bool,
    /// M = mu_tau * R_c (cache pour retropropagation exacte).
    m_mat: Vec<f64>,
    /// E = M * mu_tau^T - R (cache).
    err_mat: Vec<f64>,
    k_d: Vec<f64>,
    t_vecs: Vec<f64>,
    q_vecs: Vec<f64>,
    target_phi: Vec<f64>,
    n_eff: usize,
    n_slots: usize,
    n_active: usize,
    tau: f64,
    r_c: Vec<f64>,
    mask_c: Vec<f64>,
    max_active: Vec<f64>,
    sum_active: Vec<f64>,
    target_coords: Vec<(usize, usize)>,
}

pub fn soft_mold_forward(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    h_c: &[f64],
    r_c: &[f64],
    mask_c: &[f64],
    n_slots: usize,
    r_target: &[f64],
    target_coords: &[(usize, usize)],
    tau: f64,
) -> Result<SoftMoldEval, PhisError> {
    if !tau.is_finite() || tau <= 0.0 {
        return Err(PhisError::InvalidConfig("temperature tau doit etre > 0 finie"));
    }
    let n_eff = target_coords.len();
    let d = cfg.d;
    let d_phi = cfg.d_phi;
    let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();
    let n_active = mask_c.iter().filter(|&&m| m > 0.0).count();
    if n_active == 0 {
        return Err(PhisError::InvalidConfig("moule lisse sans aucune cellule active"));
    }

    let w_t = &theta[layout.w_t.offset..layout.w_t.end()];
    let w_d_q = &theta[layout.w_d_q.offset..layout.w_d_q.end()];
    let w_d_k = &theta[layout.w_d_k.offset..layout.w_d_k.end()];
    let k_d = matmul_dense(h_c, w_d_k, n_slots, d, d);

    let mut target_phi = vec![0.0_f64; n_eff * d_phi];
    let mut t_vecs = vec![0.0_f64; n_eff * d];
    let mut q_vecs = vec![0.0_f64; n_eff * d];
    let mut logits = vec![0.0_f64; n_eff * n_slots];
    let mut mu_tau = vec![0.0_f64; n_eff * n_slots];
    let mut mu_hard = Vec::with_capacity(n_eff);
    let mut max_active = vec![f64::NEG_INFINITY; n_eff];
    let mut sum_active = vec![0.0_f64; n_eff];

    let mut min_prob = 1.0_f64;
    let mut min_margin = f64::INFINITY;

    for p in 0..n_eff {
        let (i, j) = target_coords[p];
        cfg.phi.eval_into(i, j, &mut target_phi[p * d_phi..(p + 1) * d_phi]);
        let phi_p = &target_phi[p * d_phi..(p + 1) * d_phi];
        for c in 0..d {
            let mut acc = 0.0_f64;
            for a in 0..d_phi {
                acc += phi_p[a] * w_t[a * d + c];
            }
            t_vecs[p * d + c] = acc;
        }
        for c in 0..d {
            let mut acc = 0.0_f64;
            for a in 0..d {
                acc += t_vecs[p * d + a] * w_d_q[a * d + c];
            }
            q_vecs[p * d + c] = acc;
        }

        let pm = if layout.gamma_phase.is_some() {
            (i - 1) % n_active
        } else {
            0
        };

        let mut active_rank = 0usize;
        let mut mx = f64::NEG_INFINITY;
        let mut best_q = 0usize;
        let mut second_mx = f64::NEG_INFINITY;
        for q in 0..n_slots {
            let mut dot = 0.0_f64;
            for c in 0..d {
                dot += q_vecs[p * d + c] * k_d[q * d + c];
            }
            let mut score = dot * inv_sqrt_d;
            if let Some(gp_idx) = layout.gamma_phase {
                let qm = active_rank % n_active;
                let diff = (pm + n_active - qm) % n_active;
                let phase = (2.0_f64 * PI * (diff as f64) / (n_active as f64)).cos();
                score += theta[gp_idx] * phase;
                if mask_c[q] > 0.0 {
                    active_rank += 1;
                }
            }
            logits[p * n_slots + q] = score;
            if mask_c[q] > 0.0 {
                if score > mx {
                    second_mx = mx;
                    mx = score;
                    best_q = q;
                } else if score > second_mx {
                    second_mx = score;
                }
            }
        }
        mu_hard.push(best_q);
        max_active[p] = mx;

        if n_active >= 2 {
            let margin = mx - second_mx;
            if margin < min_margin {
                min_margin = margin;
            }
        }

        let mut denom = 0.0_f64;
        for q in 0..n_slots {
            if mask_c[q] > 0.0 {
                let w = mask_c[q] * ((logits[p * n_slots + q] - mx) / tau).exp();
                mu_tau[p * n_slots + q] = w;
                denom += w;
            }
        }
        sum_active[p] = denom;
        let inv_d = 1.0 / denom;
        let mut row_max_prob = 0.0_f64;
        for q in 0..n_slots {
            let pr = mu_tau[p * n_slots + q] * inv_d;
            mu_tau[p * n_slots + q] = pr;
            if pr > row_max_prob {
                row_max_prob = pr;
            }
        }
        if row_max_prob < min_prob {
            min_prob = row_max_prob;
        }
    }

    // M = mu_tau * R_c  (n_eff x n_slots)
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

    // E = M * mu_tau^T - R_target
    let mut err_mat = vec![0.0_f64; n_eff * n_eff];
    let mut d_tau = 0.0_f64;
    let mut d_hard = 0.0_f64;
    for p in 0..n_eff {
        for pp in 0..n_eff {
            let mut acc = 0.0_f64;
            for q in 0..n_slots {
                acc += m_mat[p * n_slots + q] * mu_tau[pp * n_slots + q];
            }
            let e = acc - r_target[p * n_eff + pp];
            err_mat[p * n_eff + pp] = e;
            let ae = e.abs();
            if ae > d_tau {
                d_tau = ae;
            }
            let hard_val = r_c[mu_hard[p] * n_slots + mu_hard[pp]];
            let hard_err = (hard_val - r_target[p * n_eff + pp]).abs();
            if hard_err > d_hard {
                d_hard = hard_err;
            }
        }
    }

    let eta_tau = (1.0 - min_prob).max(0.0);
    let eta_bound = if n_active <= 1 {
        0.0
    } else {
        ((n_active - 1) as f64) * (-min_margin / tau).exp()
    };
    let certified = d_tau < 1.0 - 4.0 * eta_tau;
    let p23_3_ready = eta_bound < 0.125;

    Ok(SoftMoldEval {
        mu_tau,
        logits,
        mu_hard,
        d_tau,
        d_hard,
        eta_tau,
        min_margin,
        eta_bound,
        certified,
        p23_3_ready,
        m_mat,
        err_mat,
        k_d,
        t_vecs,
        q_vecs,
        target_phi,
        n_eff,
        n_slots,
        n_active,
        tau,
        r_c: r_c.to_vec(),
        mask_c: mask_c.to_vec(),
        max_active,
        sum_active,
        target_coords: target_coords.to_vec(),
    })
}

/// Retropropagation analytique exacte depuis D^h_tau (upstream = dL / dD^h_tau).
/// Retourne `(d_h_c, d_r_c, d_mask_c)` et accumule dans `grad_theta`.
pub fn soft_mold_backward(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    h_c: &[f64],
    eval: &SoftMoldEval,
    upstream: f64,
    grad_theta: &mut [f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_eff = eval.n_eff;
    let n_slots = eval.n_slots;
    let d = cfg.d;
    let d_phi = cfg.d_phi;
    let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();

    // Sous-gradient symetrique exact sur les entrees maximales de |E|
    let mut ties = 0usize;
    let tol = 1e-12_f64;
    for &e in &eval.err_mat {
        if (e.abs() - eval.d_tau).abs() <= tol {
            ties += 1;
        }
    }
    let w_tie = if ties > 0 {
        upstream / (ties as f64)
    } else {
        0.0
    };
    let mut d_a = vec![0.0_f64; n_eff * n_eff];
    for i in 0..eval.err_mat.len() {
        let e = eval.err_mat[i];
        if (e.abs() - eval.d_tau).abs() <= tol {
            d_a[i] = if e > 0.0 {
                w_tie
            } else if e < 0.0 {
                -w_tie
            } else {
                0.0
            };
        }
    }

    // d_mu = (dA + dA^T) * M  (car R_c symetrique)
    let mut d_mu = vec![0.0_f64; n_eff * n_slots];
    for p in 0..n_eff {
        for q in 0..n_slots {
            let mut acc = 0.0_f64;
            for pp in 0..n_eff {
                acc += (d_a[p * n_eff + pp] + d_a[pp * n_eff + p]) * eval.m_mat[pp * n_slots + q];
            }
            d_mu[p * n_slots + q] = acc;
        }
    }

    // d_r_c = mu^T * dA * mu
    let mut d_r_c = vec![0.0_f64; n_slots * n_slots];
    let mut tmp_am = vec![0.0_f64; n_eff * n_slots];
    for p in 0..n_eff {
        for b in 0..n_slots {
            let mut acc = 0.0_f64;
            for pp in 0..n_eff {
                acc += d_a[p * n_eff + pp] * eval.mu_tau[pp * n_slots + b];
            }
            tmp_am[p * n_slots + b] = acc;
        }
    }
    for a in 0..n_slots {
        for b in 0..n_slots {
            let mut acc = 0.0_f64;
            for p in 0..n_eff {
                acc += eval.mu_tau[p * n_slots + a] * tmp_am[p * n_slots + b];
            }
            d_r_c[a * n_slots + b] = acc;
        }
    }

    // Softmax(logits / tau) + mask_c backward
    let mut d_ell = vec![0.0_f64; n_eff * n_slots];
    let mut d_mask_c = vec![0.0_f64; n_slots];
    let inv_tau = 1.0 / eval.tau;
    for p in 0..n_eff {
        let mut dot_md = 0.0_f64;
        for q in 0..n_slots {
            dot_md += eval.mu_tau[p * n_slots + q] * d_mu[p * n_slots + q];
        }
        let mx = eval.max_active[p];
        let denom = eval.sum_active[p];
        for q in 0..n_slots {
            let pr = eval.mu_tau[p * n_slots + q];
            let diff = d_mu[p * n_slots + q] - dot_md;
            d_ell[p * n_slots + q] = pr * diff * inv_tau;
            let mq = eval.mask_c[q];
            if denom > 0.0 {
                if mq > 0.0 {
                    d_mask_c[q] += (pr / mq) * diff;
                } else {
                    let e_rel = ((eval.logits[p * n_slots + q] - mx) / eval.tau)
                        .clamp(-40.0, 40.0)
                        .exp();
                    d_mask_c[q] += (e_rel / denom) * diff;
                }
            }
        }
    }

    let mut d_h_c = vec![0.0_f64; n_slots * d];
    let mut d_k_d = vec![0.0_f64; n_slots * d];
    let w_d_q = &theta[layout.w_d_q.offset..layout.w_d_q.end()];
    let w_d_k = &theta[layout.w_d_k.offset..layout.w_d_k.end()];
    let mut d_q_vec = vec![0.0_f64; d];
    let mut d_t_vec = vec![0.0_f64; d];

    for p in 0..n_eff {
        d_q_vec.fill(0.0);
        let pm = if layout.gamma_phase.is_some() {
            (eval.target_coords[p].0 - 1) % eval.n_active
        } else {
            0
        };
        let mut active_rank = 0usize;
        for q in 0..n_slots {
            let de = d_ell[p * n_slots + q];
            if let Some(gp_idx) = layout.gamma_phase {
                let qm = active_rank % eval.n_active;
                let diff = (pm + eval.n_active - qm) % eval.n_active;
                let phase = (2.0_f64 * PI * (diff as f64) / (eval.n_active as f64)).cos();
                grad_theta[gp_idx] += de * phase;
                if eval.mask_c[q] > 0.0 {
                    active_rank += 1;
                }
            }
            let s = de * inv_sqrt_d;
            for c in 0..d {
                d_q_vec[c] += s * eval.k_d[q * d + c];
                d_k_d[q * d + c] += s * eval.q_vecs[p * d + c];
            }
        }

        // q = t W_Q^D, t = Phi(p) W_t
        d_t_vec.fill(0.0);
        for i in 0..d {
            let ti = eval.t_vecs[p * d + i];
            let mut acc = 0.0_f64;
            for j in 0..d {
                grad_theta[layout.w_d_q.offset + i * d + j] += ti * d_q_vec[j];
                acc += d_q_vec[j] * w_d_q[i * d + j];
            }
            d_t_vec[i] = acc;
        }
        let phi_p = &eval.target_phi[p * d_phi..(p + 1) * d_phi];
        for a in 0..d_phi {
            let pa = phi_p[a];
            for i in 0..d {
                grad_theta[layout.w_t.offset + a * d + i] += pa * d_t_vec[i];
            }
        }
    }

    accumulate_matmul_bwd(
        h_c,
        w_d_k,
        &d_k_d,
        n_slots,
        d,
        d,
        &mut d_h_c,
        &mut grad_theta[layout.w_d_k.offset..layout.w_d_k.end()],
    );

    (d_h_c, d_r_c, d_mask_c)
}

/// Perte auxiliaire de coherence reflexive C10.6(iii) sur le moule lisse :
/// compare mu_tau(R_c) sur [sigma]^2 contre la cible mu_c x mu_c (en produit exterieur).
pub fn reflexive_coherence_step(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    r_c: &[u8],
    n_c: usize,
    mu_c: &[usize],
    n_eff: usize,
    tau: f64,
    weight: f64,
    grad_theta: &mut [f64],
) -> Result<(f64, bool), PhisError> {
    let n_c2 = n_c * n_c;
    let mut r_rc = vec![0.0_f64; n_c2 * n_c2];
    let mut rc_flat = Vec::with_capacity(n_c2);
    for a in 0..n_c {
        for b in 0..n_c {
            rc_flat.push(r_c[a * n_c + b]);
        }
    }
    for i in 0..n_c2 {
        for j in 0..n_c2 {
            r_rc[i * n_c2 + j] = if rc_flat[i] == rc_flat[j] { 1.0 } else { 0.0 };
        }
    }
    let mut cause_coords = Vec::with_capacity(n_c2);
    for a in 1..=n_c {
        for b in 1..=n_c {
            cause_coords.push((a, b));
        }
    }
    let mask_rc = vec![1.0_f64; n_c2];
    let h_rc = trunk_forward_cached(cfg, layout, theta, &r_rc, &cause_coords, &mask_rc, Role::Cau)?;

    let mut target_coords = Vec::with_capacity(n_eff * n_eff);
    let mut target_idx = Vec::with_capacity(n_eff * n_eff);
    for p in 0..n_eff {
        for q in 0..n_eff {
            target_coords.push((p + 1, q + 1));
            target_idx.push(mu_c[p] * n_c + mu_c[q]);
        }
    }

    let d = cfg.d;
    let d_phi = cfg.d_phi;
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let w_t = &theta[layout.w_t.offset..layout.w_t.end()];
    let w_d_q = &theta[layout.w_d_q.offset..layout.w_d_q.end()];
    let w_d_k = &theta[layout.w_d_k.offset..layout.w_d_k.end()];
    let k_d = matmul_dense(&h_rc.output, w_d_k, n_c2, d, d);

    let n_pairs = target_coords.len();
    let mut ce_loss = 0.0_f64;
    let mut exact_ok = true;
    let mut d_k_d = vec![0.0_f64; n_c2 * d];
    let mut phi_p = vec![0.0_f64; d_phi];
    let mut t_vec = vec![0.0_f64; d];
    let mut q_vec = vec![0.0_f64; d];
    let mut logits = vec![0.0_f64; n_c2];
    let mut probs = vec![0.0_f64; n_c2];
    let mut d_q_vec = vec![0.0_f64; d];
    let mut d_t_vec = vec![0.0_f64; d];
    let inv_np = weight / (n_pairs as f64);

    for idx in 0..n_pairs {
        let (i, j) = target_coords[idx];
        cfg.phi.eval_into(i, j, &mut phi_p);
        for c in 0..d {
            let mut acc = 0.0_f64;
            for a in 0..d_phi {
                acc += phi_p[a] * w_t[a * d + c];
            }
            t_vec[c] = acc;
        }
        for c in 0..d {
            let mut acc = 0.0_f64;
            for a in 0..d {
                acc += t_vec[a] * w_d_q[a * d + c];
            }
            q_vec[c] = acc;
        }
        let mut mx = f64::NEG_INFINITY;
        for q in 0..n_c2 {
            let mut dot = 0.0_f64;
            for c in 0..d {
                dot += q_vec[c] * k_d[q * d + c];
            }
            let e = dot * inv_sqrt_d;
            logits[q] = e;
            if e > mx {
                mx = e;
            }
        }
        if hardmax(&logits)? != target_idx[idx] {
            exact_ok = false;
        }
        let mut denom = 0.0_f64;
        for q in 0..n_c2 {
            let w = ((logits[q] - mx) / tau).exp();
            probs[q] = w;
            denom += w;
        }
        for q in 0..n_c2 {
            probs[q] /= denom;
        }
        let t_i = target_idx[idx];
        ce_loss += -probs[t_i].max(1e-15).ln();

        if weight != 0.0 {
            d_q_vec.fill(0.0);
            for q in 0..n_c2 {
                let target_ind = if q == t_i { 1.0 } else { 0.0 };
                let de = inv_np * (probs[q] - target_ind) / tau;
                let s = de * inv_sqrt_d;
                for c in 0..d {
                    d_q_vec[c] += s * k_d[q * d + c];
                    d_k_d[q * d + c] += s * q_vec[c];
                }
            }
            d_t_vec.fill(0.0);
            for a in 0..d {
                let mut acc = 0.0_f64;
                for c in 0..d {
                    grad_theta[layout.w_d_q.offset + a * d + c] += t_vec[a] * d_q_vec[c];
                    acc += d_q_vec[c] * w_d_q[a * d + c];
                }
                d_t_vec[a] = acc;
            }
            for a in 0..d_phi {
                for c in 0..d {
                    grad_theta[layout.w_t.offset + a * d + c] += phi_p[a] * d_t_vec[c];
                }
            }
        }
    }

    if weight != 0.0 {
        let mut d_h_rc = vec![0.0_f64; n_c2 * d];
        accumulate_matmul_bwd(
            &h_rc.output,
            w_d_k,
            &d_k_d,
            n_c2,
            d,
            d,
            &mut d_h_rc,
            &mut grad_theta[layout.w_d_k.offset..layout.w_d_k.end()],
        );
        let _ = trunk_backward(cfg, layout, theta, &h_rc, &d_h_rc, grad_theta);
    }

    Ok((ce_loss / (n_pairs as f64), exact_ok))
}

/// Cache des projections Obs et tetes latentes pour une tete `h`.
pub struct ObsLatCache {
    pub h_bar: Vec<f64>,
    pub hq_psi: Vec<f64>,
    pub hk_psi: Vec<f64>,
    pub eh_q: Vec<f64>,
    pub psi_logits: Vec<f64>,
    pub n_logits: Vec<f64>,
    pub z_logits: Vec<f64>,
    n: usize,
}

pub fn obs_lat_forward(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    h_eff: &[f64],
    r_eff: &[f64],
    n: usize,
    head_idx: usize,
) -> ObsLatCache {
    let d = cfg.d;
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let mut h_bar = vec![0.0_f64; d];
    for p in 0..n {
        for j in 0..d {
            h_bar[j] += h_eff[p * d + j];
        }
    }
    let inv_n = 1.0 / (n as f64);
    for v in &mut h_bar {
        *v *= inv_n;
    }

    let n_plus_1 = cfg.n_bar + 1;
    let mut n_logits = vec![0.0_f64; n_plus_1];
    for c in 0..n_plus_1 {
        let mut acc = 0.0_f64;
        for j in 0..d {
            acc += h_bar[j] * theta[layout.w_n.offset + j * n_plus_1 + c];
        }
        n_logits[c] = acc;
    }

    let lam = cfg.lambda_bar;
    let mut z_logits = vec![0.0_f64; cfg.n_bar * lam];
    for s in 0..cfg.n_bar {
        let base = layout.w_z.offset + s * d * lam;
        for c in 0..lam {
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += h_bar[j] * theta[base + j * lam + c];
            }
            z_logits[s * lam + c] = acc;
        }
    }

    let w_psi_q = &theta[layout.w_psi_q.offset..layout.w_psi_q.end()];
    let w_psi_k = &theta[layout.w_psi_k.offset..layout.w_psi_k.end()];
    let hq_psi = matmul_dense(h_eff, w_psi_q, n, d, d);
    let hk_psi = matmul_dense(h_eff, w_psi_k, n, d, d);

    let eh = &theta[layout.e_h.offset + head_idx * d..layout.e_h.offset + (head_idx + 1) * d];
    let mut eh_q = vec![0.0_f64; d];
    for j in 0..d {
        let mut acc = 0.0_f64;
        for i in 0..d {
            acc += eh[i] * w_psi_q[i * d + j];
        }
        eh_q[j] = acc;
    }

    let b0 = theta[layout.beta_psi_0];
    let b1_opt = layout.beta_psi_1.map(|i| theta[i]);
    let mut psi_logits = vec![0.0_f64; n * n];
    for p in 0..n {
        for q in 0..n {
            let mut dot = 0.0_f64;
            for j in 0..d {
                dot += (hq_psi[p * d + j] + eh_q[j]) * hk_psi[q * d + j];
            }
            let rpq = r_eff[p * n + q];
            let eq_bias = match b1_opt {
                Some(b1) => b0 + rpq * (b1 - b0),
                None => rpq * b0,
            };
            psi_logits[p * n + q] = dot * inv_sqrt_d + eq_bias;
        }
    }

    ObsLatCache {
        h_bar,
        hq_psi,
        hk_psi,
        eh_q,
        psi_logits,
        n_logits,
        z_logits,
        n,
    }
}

/// Retropropagation analytique dans les tetes Obs/Latentes -> retourne `d_h_eff`.
pub fn obs_lat_backward(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    h_eff: &[f64],
    r_eff: &[f64],
    cache: &ObsLatCache,
    head_idx: usize,
    d_psi_logits: &[f64],
    d_n_logits: &[f64],
    d_z_logits: &[f64],
    grad_theta: &mut [f64],
) -> Vec<f64> {
    let n = cache.n;
    let d = cfg.d;
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();

    let mut d_hq_psi = vec![0.0_f64; n * d];
    let mut d_hk_psi = vec![0.0_f64; n * d];
    let mut d_eh_q = vec![0.0_f64; d];

    for p in 0..n {
        for q in 0..n {
            let de = d_psi_logits[p * n + q];
            if de == 0.0 {
                continue;
            }
            let rpq = r_eff[p * n + q];
            if let Some(b1_idx) = layout.beta_psi_1 {
                grad_theta[b1_idx] += de * rpq;
                grad_theta[layout.beta_psi_0] += de * (1.0 - rpq);
            } else {
                grad_theta[layout.beta_psi_0] += de * rpq;
            }
            let s = de * inv_sqrt_d;
            for j in 0..d {
                let gq = s * cache.hk_psi[q * d + j];
                d_hq_psi[p * d + j] += gq;
                d_eh_q[j] += gq;
                d_hk_psi[q * d + j] += s * (cache.hq_psi[p * d + j] + cache.eh_q[j]);
            }
        }
    }

    let w_psi_q = &theta[layout.w_psi_q.offset..layout.w_psi_q.end()];
    let w_psi_k = &theta[layout.w_psi_k.offset..layout.w_psi_k.end()];
    let eh_off = layout.e_h.offset + head_idx * d;
    for i in 0..d {
        let ehi = theta[eh_off + i];
        let mut acc = 0.0_f64;
        for j in 0..d {
            grad_theta[layout.w_psi_q.offset + i * d + j] += ehi * d_eh_q[j];
            acc += d_eh_q[j] * w_psi_q[i * d + j];
        }
        grad_theta[eh_off + i] += acc;
    }

    let mut d_h_eff = vec![0.0_f64; n * d];
    accumulate_matmul_bwd(
        h_eff,
        w_psi_q,
        &d_hq_psi,
        n,
        d,
        d,
        &mut d_h_eff,
        &mut grad_theta[layout.w_psi_q.offset..layout.w_psi_q.end()],
    );
    accumulate_matmul_bwd(
        h_eff,
        w_psi_k,
        &d_hk_psi,
        n,
        d,
        d,
        &mut d_h_eff,
        &mut grad_theta[layout.w_psi_k.offset..layout.w_psi_k.end()],
    );

    let mut d_h_bar = vec![0.0_f64; d];
    let n_plus_1 = cfg.n_bar + 1;
    for c in 0..n_plus_1 {
        let g = d_n_logits[c];
        if g == 0.0 {
            continue;
        }
        for j in 0..d {
            grad_theta[layout.w_n.offset + j * n_plus_1 + c] += cache.h_bar[j] * g;
            d_h_bar[j] += g * theta[layout.w_n.offset + j * n_plus_1 + c];
        }
    }
    let lam = cfg.lambda_bar;
    for s in 0..cfg.n_bar {
        let base = layout.w_z.offset + s * d * lam;
        for c in 0..lam {
            let g = d_z_logits[s * lam + c];
            if g == 0.0 {
                continue;
            }
            for j in 0..d {
                grad_theta[base + j * lam + c] += cache.h_bar[j] * g;
                d_h_bar[j] += g * theta[base + j * lam + c];
            }
        }
    }

    let inv_n = 1.0 / (n as f64);
    for p in 0..n {
        for j in 0..d {
            d_h_eff[p * d + j] += d_h_bar[j] * inv_n;
        }
    }
    d_h_eff
}

/// Echantillon discret (Psi, n_lat, Z) et evaluation exacte du moule lisse.
pub struct PolicySample {
    pub psi: Vec<usize>,
    pub psi_probs: Vec<f64>,
    pub n_lat: usize,
    pub n_probs: Vec<f64>,
    pub z_ids: Vec<usize>,
    pub z_probs: Vec<f64>,
    pub reward: f64,
    pub d_tau: f64,
    pub certified: bool,
    pub obs_valid: bool,
    pub bank_ok: bool,
    pub dec_ok: bool,
    pub mold_eval: Option<(TrunkCache, SoftMoldEval, Vec<usize>, Vec<usize>)>,
}

/// Tire une action discrete selon softmax(logits / tau_pol) et evalue la recompense binaire v_h^{tot}.
pub fn sample_policy_and_eval(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    obs_cache: &ObsLatCache,
    eff_bytes: &[u8],
    r_eff_u8: &[u8],
    r_eff_f64: &[f64],
    coords: &[(usize, usize)],
    tau_pol: f64,
    tau_mold: f64,
    rng: &mut Rng,
) -> Result<PolicySample, PhisError> {
    let n = coords.len();
    let mut psi = Vec::with_capacity(n);
    let mut psi_probs = vec![0.0_f64; n * n];
    for p in 0..n {
        let row = &obs_cache.psi_logits[p * n..(p + 1) * n];
        let pr = softmax_tau(row, tau_pol);
        let a = rng.sample_categorical(&pr)?;
        psi.push(a);
        psi_probs[p * n..(p + 1) * n].copy_from_slice(&pr);
    }

    let n_probs = softmax_tau(&obs_cache.n_logits, tau_pol);
    let n_lat = rng.sample_categorical(&n_probs)?;

    let lam = cfg.lambda_bar;
    let mut z_ids = Vec::with_capacity(n_lat);
    let mut z_probs = vec![0.0_f64; cfg.n_bar * lam];
    for s in 0..cfg.n_bar {
        let row = &obs_cache.z_logits[s * lam..(s + 1) * lam];
        let pr = softmax_tau(row, tau_pol);
        z_probs[s * lam..(s + 1) * lam].copy_from_slice(&pr);
        if s < n_lat {
            z_ids.push(rng.sample_categorical(&pr)?);
        }
    }

    let mut scratch = CanonicalScratch::new();
    let obs_valid = scratch.verify_obs_canonical_on(eff_bytes, &psi)?;
    let mut seen = vec![false; n];
    for &t in &psi {
        seen[t] = true;
    }
    let q_indices: Vec<usize> = (0..n).filter(|&i| seen[i]).collect();
    let n_c = q_indices.len() + n_lat;
    let bank_ok = n_c <= cfg.m_c;

    let mut z_uniq = z_ids.clone();
    z_uniq.sort_unstable();
    z_uniq.dedup();
    let k_eff = scratch.distinct_byte_count(eff_bytes);
    let dec_ok = k_eff + z_uniq.len() <= cfg.b;

    let mut reward = 0.0_f64;
    let mut d_tau = 1.0_f64;
    let mut certified = false;
    let mut mold_eval = None;

    if bank_ok && dec_ok && (!cfg.flags.obs_gate || obs_valid) {
        let r_c_u8 = build_cause_leaf(r_eff_u8, n, &q_indices, &z_ids)?;
        let r_c_f64: Vec<f64> = r_c_u8.iter().map(|&v| v as f64).collect();
        let cause_coords: Vec<(usize, usize)> = (1..=n_c).map(|t| (1, t)).collect();
        let mask_c = vec![1.0_f64; n_c];
        let h_c_cache = trunk_forward_cached(
            cfg,
            layout,
            theta,
            &r_c_f64,
            &cause_coords,
            &mask_c,
            Role::Cau,
        )?;
        let eval = soft_mold_forward(
            cfg,
            layout,
            theta,
            &h_c_cache.output,
            &r_c_f64,
            &mask_c,
            n_c,
            r_eff_f64,
            coords,
            tau_mold,
        )?;
        d_tau = eval.d_tau;
        certified = eval.certified;
        if eval.d_hard == 0.0 {
            reward = 1.0;
        }
        mold_eval = Some((h_c_cache, eval, q_indices, z_ids.clone()));
    }

    Ok(PolicySample {
        psi,
        psi_probs,
        n_lat,
        n_probs,
        z_ids,
        z_probs,
        reward,
        d_tau,
        certified,
        obs_valid,
        bank_ok,
        dec_ok,
        mold_eval,
    })
}

/// Construit les gradients des logits -(r - baseline) * grad log pi(action) (exact).
pub fn policy_logprob_logit_grads(
    sample: &PolicySample,
    advantage: f64,
    tau_pol: f64,
    n: usize,
    n_bar: usize,
    lambda_bar: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let scale = advantage / tau_pol;
    let mut d_psi = vec![0.0_f64; n * n];
    for p in 0..n {
        let a = sample.psi[p];
        for q in 0..n {
            let ind = if q == a { 1.0 } else { 0.0 };
            d_psi[p * n + q] = scale * (sample.psi_probs[p * n + q] - ind);
        }
    }

    let n_plus_1 = n_bar + 1;
    let mut d_n = vec![0.0_f64; n_plus_1];
    for c in 0..n_plus_1 {
        let ind = if c == sample.n_lat { 1.0 } else { 0.0 };
        d_n[c] = scale * (sample.n_probs[c] - ind);
    }

    let mut d_z = vec![0.0_f64; n_bar * lambda_bar];
    for s in 0..sample.n_lat {
        let a = sample.z_ids[s];
        for c in 0..lambda_bar {
            let ind = if c == a { 1.0 } else { 0.0 };
            d_z[s * lambda_bar + c] = scale * (sample.z_probs[s * lambda_bar + c] - ind);
        }
    }

    (d_psi, d_n, d_z)
}

/// Resultat d'un pas Gumbel-Softmax straight-through (avant dur, arriere doux).
pub struct GumbelStOutcome {
    pub loss: f64,
    pub d_tau: f64,
    pub reward: f64,
    pub certified: bool,
    pub n_c: usize,
}

/// Execute un pas Gumbel-Softmax straight-through complet (effet -> Obs/Con -> cause -> moule)
/// et accumule le gradient exact dans `grad_theta`.
/// Note : aucune penalite de longueur (pas de MDL) ; seule la faisabilite dure n_c <= M_c (A21.0)
/// active une charniere max(0, n_c - M_c), strictement nulle des que n_c <= M_c.
pub fn gumbel_st_step(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    eff_bytes: &[u8],
    r_eff_u8: &[u8],
    r_eff_f64: &[f64],
    coords: &[(usize, usize)],
    head_idx: usize,
    tau_gumbel: f64,
    tau_mold: f64,
    rng: &mut Rng,
    grad_theta: &mut [f64],
) -> Result<GumbelStOutcome, PhisError> {
    let n = coords.len();
    let n_bar = cfg.n_bar;
    let lam = cfg.lambda_bar;
    let n_slots = n + n_bar;

    let mask_eff = vec![1.0_f64; n];
    let h_eff_cache = trunk_forward_cached(cfg, layout, theta, r_eff_f64, coords, &mask_eff, Role::Eff)?;
    let obs_cache = obs_lat_forward(cfg, layout, theta, &h_eff_cache.output, r_eff_f64, n, head_idx);

    // 1. Tirages Gumbel-Softmax (forward dur one-hot, backward doux)
    let mut u_psi_hard = vec![0.0_f64; n * n];
    let mut u_psi_soft = vec![0.0_f64; n * n];
    let mut psi_idx = Vec::with_capacity(n);
    for p in 0..n {
        let mut noisy = vec![0.0_f64; n];
        for q in 0..n {
            noisy[q] = obs_cache.psi_logits[p * n + q] + rng.next_gumbel();
        }
        let soft = softmax_tau(&noisy, tau_gumbel);
        let a = hardmax(&noisy)?;
        psi_idx.push(a);
        u_psi_soft[p * n..(p + 1) * n].copy_from_slice(&soft);
        u_psi_hard[p * n + a] = 1.0;
    }

    let n_plus_1 = n_bar + 1;
    let mut n_noisy = vec![0.0_f64; n_plus_1];
    for c in 0..n_plus_1 {
        n_noisy[c] = obs_cache.n_logits[c] + rng.next_gumbel();
    }
    let n_soft = softmax_tau(&n_noisy, tau_gumbel);
    let n_lat = hardmax(&n_noisy)?;

    let mut z_soft = vec![0.0_f64; n_bar * lam];
    let mut z_hard = vec![0.0_f64; n_bar * lam];
    let mut z_ids = Vec::with_capacity(n_lat);
    for s in 0..n_bar {
        let mut noisy = vec![0.0_f64; lam];
        for c in 0..lam {
            noisy[c] = obs_cache.z_logits[s * lam + c] + rng.next_gumbel();
        }
        let soft = softmax_tau(&noisy, tau_gumbel);
        let a = hardmax(&noisy)?;
        z_soft[s * lam..(s + 1) * lam].copy_from_slice(&soft);
        z_hard[s * lam + a] = 1.0;
        if s < n_lat {
            z_ids.push(a);
        }
    }

    // 2. Masque des slots de cause m_slots (n + n_bar), binaire exactement en forward
    let mut m_slots = vec![0.0_f64; n_slots];
    let mut prod_not_selected = vec![1.0_f64; n];
    for q in 0..n {
        let mut prod = 1.0_f64;
        for p in 0..n {
            prod *= 1.0 - u_psi_hard[p * n + q];
        }
        prod_not_selected[q] = prod;
        m_slots[q] = 1.0 - prod;
    }
    for s in 0..n_bar {
        m_slots[n + s] = if s < n_lat { 1.0 } else { 0.0 };
    }

    let n_c_f64: f64 = m_slots.iter().sum();
    let n_c = n_c_f64.round() as usize;

    // 3. Feuille de cause etendue (n_slots x n_slots)
    let mut r_c = vec![0.0_f64; n_slots * n_slots];
    for i in 0..n {
        for j in 0..n {
            r_c[i * n_slots + j] = r_eff_f64[i * n + j];
        }
    }
    for s in 0..n_bar {
        for sp in 0..n_bar {
            let mut dot = 0.0_f64;
            for c in 0..lam {
                dot += z_hard[s * lam + c] * z_hard[sp * lam + c];
            }
            r_c[(n + s) * n_slots + (n + sp)] = dot;
        }
    }

    // Coordonnees (1, rang_actif) pour les slots actifs (coincide avec D17.1)
    let mut cause_coords = Vec::with_capacity(n_slots);
    let mut active_rank = 1usize;
    for t in 0..n_slots {
        if m_slots[t] > 0.0 {
            cause_coords.push((1, active_rank));
            active_rank += 1;
        } else {
            cause_coords.push((1, 1));
        }
    }

    let h_c_cache = trunk_forward_cached(cfg, layout, theta, &r_c, &cause_coords, &m_slots, Role::Cau)?;
    let mold_eval = soft_mold_forward(
        cfg,
        layout,
        theta,
        &h_c_cache.output,
        &r_c,
        &m_slots,
        n_slots,
        r_eff_f64,
        coords,
        tau_mold,
    )?;

    // Residu d'observation R26.1 : D_obs = ||U_psi R U_psi^T - R||_max
    let mut obs_err = vec![0.0_f64; n * n];
    let mut d_obs = 0.0_f64;
    let mut m_obs = vec![0.0_f64; n * n];
    for p in 0..n {
        for q in 0..n {
            let mut acc = 0.0_f64;
            for k in 0..n {
                acc += u_psi_hard[p * n + k] * r_eff_f64[k * n + q];
            }
            m_obs[p * n + q] = acc;
        }
    }
    for p in 0..n {
        for pp in 0..n {
            let mut acc = 0.0_f64;
            for q in 0..n {
                acc += m_obs[p * n + q] * u_psi_hard[pp * n + q];
            }
            let e = acc - r_eff_f64[p * n + pp];
            obs_err[p * n + pp] = e;
            if e.abs() > d_obs {
                d_obs = e.abs();
            }
        }
    }

    let mut scratch = CanonicalScratch::new();
    let obs_ok = scratch.verify_obs_canonical_on(eff_bytes, &psi_idx)?;
    let k_eff = scratch.distinct_byte_count(eff_bytes);
    let mut z_uniq = z_ids.clone();
    z_uniq.sort_unstable();
    z_uniq.dedup();
    let dec_ok = k_eff + z_uniq.len() <= cfg.b;
    let bank_ok = n_c <= cfg.m_c;
    let reward = if mold_eval.d_hard == 0.0 && bank_ok && dec_ok && (!cfg.flags.obs_gate || obs_ok) {
        1.0
    } else {
        0.0
    };

    let obs_weight = if cfg.flags.obs_gate { 1.0 } else { 0.0 };
    let bank_penalty = if n_c_f64 > cfg.m_c as f64 {
        n_c_f64 - cfg.m_c as f64
    } else {
        0.0
    };
    let loss = mold_eval.d_tau + obs_weight * d_obs + bank_penalty;

    // 4. Retropropagation : moule -> tronc cause -> (d_r_c, d_m_slots)
    let (d_h_c, d_r_c_mold, d_m_mold) =
        soft_mold_backward(cfg, layout, theta, &h_c_cache.output, &mold_eval, 1.0, grad_theta);
    let (d_r_c_trunk, d_m_trunk) =
        trunk_backward(cfg, layout, theta, &h_c_cache, &d_h_c, grad_theta);

    let mut d_m = vec![0.0_f64; n_slots];
    let bank_grad = if n_c_f64 > cfg.m_c as f64 { 1.0 } else { 0.0 };
    for t in 0..n_slots {
        d_m[t] = d_m_mold[t] + d_m_trunk[t] + bank_grad;
    }

    // d_u_psi depuis m_q = 1 - prod_p (1 - U_{p,q})
    let mut d_u_psi = vec![0.0_f64; n * n];
    for q in 0..n {
        let dmq = d_m[q];
        if dmq == 0.0 {
            continue;
        }
        let mut zero_count = 0usize;
        let mut zero_p = 0usize;
        for p in 0..n {
            if u_psi_hard[p * n + q] == 1.0 {
                zero_count += 1;
                zero_p = p;
            }
        }
        for p in 0..n {
            let factor = if zero_count == 0 {
                prod_not_selected[q]
            } else if zero_count == 1 && p == zero_p {
                1.0
            } else {
                0.0
            };
            d_u_psi[p * n + q] += dmq * factor;
        }
    }

    // Contribution du residu d'observation R26.1
    if obs_weight != 0.0 {
        let mut ties = 0usize;
        let tol = 1e-12;
        for &e in &obs_err {
            if (e.abs() - d_obs).abs() <= tol {
                ties += 1;
            }
        }
        let wt = if ties > 0 {
            obs_weight / (ties as f64)
        } else {
            0.0
        };
        let mut d_a_obs = vec![0.0_f64; n * n];
        for i in 0..obs_err.len() {
            let e = obs_err[i];
            if (e.abs() - d_obs).abs() <= tol {
                d_a_obs[i] = if e > 0.0 {
                    wt
                } else if e < 0.0 {
                    -wt
                } else {
                    0.0
                };
            }
        }
        for p in 0..n {
            for q in 0..n {
                let mut acc = 0.0_f64;
                for pp in 0..n {
                    acc += (d_a_obs[p * n + pp] + d_a_obs[pp * n + p]) * m_obs[pp * n + q];
                }
                d_u_psi[p * n + q] += acc;
            }
        }
    }

    // d_n_hard depuis m_{n+s} = sum_{c = s+1}^{n_bar} y^n_c
    let mut d_n_hard = vec![0.0_f64; n_plus_1];
    for c in 1..=n_bar {
        let mut acc = 0.0_f64;
        for s in 0..c {
            acc += d_m[n + s];
        }
        d_n_hard[c] = acc;
    }

    // d_z_hard depuis R_c[n+s, n+sp] = <z_s, z_sp>
    let mut d_z_hard = vec![0.0_f64; n_bar * lam];
    for s in 0..n_bar {
        for sp in 0..n_bar {
            let g = d_r_c_mold[(n + s) * n_slots + (n + sp)]
                + d_r_c_trunk[(n + s) * n_slots + (n + sp)];
            if g == 0.0 {
                continue;
            }
            for c in 0..lam {
                d_z_hard[s * lam + c] += g * z_hard[sp * lam + c];
                d_z_hard[sp * lam + c] += g * z_hard[s * lam + c];
            }
        }
    }

    // Straight-through Jacobian : passe dans softmax(noisy / tau_gumbel)
    let mut d_psi_logits = vec![0.0_f64; n * n];
    for p in 0..n {
        softmax_tau_backward(
            &u_psi_soft[p * n..(p + 1) * n],
            &d_u_psi[p * n..(p + 1) * n],
            tau_gumbel,
            &mut d_psi_logits[p * n..(p + 1) * n],
        );
    }
    let mut d_n_logits = vec![0.0_f64; n_plus_1];
    softmax_tau_backward(&n_soft, &d_n_hard, tau_gumbel, &mut d_n_logits);

    let mut d_z_logits = vec![0.0_f64; n_bar * lam];
    for s in 0..n_bar {
        softmax_tau_backward(
            &z_soft[s * lam..(s + 1) * lam],
            &d_z_hard[s * lam..(s + 1) * lam],
            tau_gumbel,
            &mut d_z_logits[s * lam..(s + 1) * lam],
        );
    }

    let d_h_eff = obs_lat_backward(
        cfg,
        layout,
        theta,
        &h_eff_cache.output,
        r_eff_f64,
        &obs_cache,
        head_idx,
        &d_psi_logits,
        &d_n_logits,
        &d_z_logits,
        grad_theta,
    );
    let _ = trunk_backward(cfg, layout, theta, &h_eff_cache, &d_h_eff, grad_theta);

    let _ = r_eff_u8;
    Ok(GumbelStOutcome {
        loss,
        d_tau: mold_eval.d_tau,
        reward,
        certified: mold_eval.certified && bank_ok && dec_ok && (!cfg.flags.obs_gate || obs_ok),
        n_c,
    })
}

pub fn softmax_tau(logits: &[f64], tau: f64) -> Vec<f64> {
    let mut mx = f64::NEG_INFINITY;
    for &v in logits {
        if v > mx {
            mx = v;
        }
    }
    let mut out = vec![0.0_f64; logits.len()];
    let mut sum = 0.0_f64;
    for (i, &v) in logits.iter().enumerate() {
        let w = ((v - mx) / tau).exp();
        out[i] = w;
        sum += w;
    }
    let inv = 1.0 / sum;
    for v in &mut out {
        *v *= inv;
    }
    out
}

pub fn softmax_tau_backward(probs: &[f64], d_probs: &[f64], tau: f64, out: &mut [f64]) {
    let mut dot = 0.0_f64;
    for i in 0..probs.len() {
        dot += probs[i] * d_probs[i];
    }
    let inv_tau = 1.0 / tau;
    for i in 0..probs.len() {
        out[i] = probs[i] * (d_probs[i] - dot) * inv_tau;
    }
}

fn compute_spatial_bias_raw(
    cfg: &ModelConfig,
    theta: &[f64],
    layer: &LayerLayout,
    phi_mat: &[f64],
    n: usize,
) -> Vec<f64> {
    let d_phi = cfg.d_phi;
    let gamma = &theta[layer.gamma.offset..layer.gamma.end()];
    let mut out = vec![0.0_f64; n * n];
    if cfg.flags.w_phi_zero {
        let k_freqs = d_phi / 2;
        for p in 0..n {
            let pp = &phi_mat[p * d_phi..(p + 1) * d_phi];
            for q in 0..n {
                let pq = &phi_mat[q * d_phi..(q + 1) * d_phi];
                let mut acc = 0.0_f64;
                for k in 0..k_freqs {
                    let ak = gamma[2 * k];
                    let bk = gamma[2 * k + 1];
                    acc += ak * (pp[2 * k] * pq[2 * k] + pp[2 * k + 1] * pq[2 * k + 1])
                        + bk * (pp[2 * k + 1] * pq[2 * k] - pp[2 * k] * pq[2 * k + 1]);
                }
                out[p * n + q] = acc;
            }
        }
    } else {
        let mut pg = vec![0.0_f64; n * d_phi];
        for p in 0..n {
            for b in 0..d_phi {
                let mut acc = 0.0_f64;
                for a in 0..d_phi {
                    acc += phi_mat[p * d_phi + a] * gamma[a * d_phi + b];
                }
                pg[p * d_phi + b] = acc;
            }
        }
        for p in 0..n {
            for q in 0..n {
                let mut acc = 0.0_f64;
                for b in 0..d_phi {
                    acc += pg[p * d_phi + b] * phi_mat[q * d_phi + b];
                }
                out[p * n + q] = acc;
            }
        }
    }
    out
}

fn matmul_dense(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for p in 0..rows {
        for j in 0..cols {
            let mut acc = 0.0_f64;
            for i in 0..inner {
                acc += a[p * inner + i] * b[i * cols + j];
            }
            out[p * cols + j] = acc;
        }
    }
    out
}

fn accumulate_matmul_bwd(
    a: &[f64],
    b: &[f64],
    d_out: &[f64],
    rows: usize,
    inner: usize,
    cols: usize,
    d_a: &mut [f64],
    d_b: &mut [f64],
) {
    for p in 0..rows {
        for i in 0..inner {
            let api = a[p * inner + i];
            let mut acc = 0.0_f64;
            for j in 0..cols {
                let g = d_out[p * cols + j];
                d_b[i * cols + j] += api * g;
                acc += g * b[i * cols + j];
            }
            d_a[p * inner + i] += acc;
        }
    }
}
