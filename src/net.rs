//! Lot 4-6 neural network N_theta (D15.3, D17.1', D15.1', C18-C21, D18.1', P18.3, D23.1, §30.2).

use crate::algebra::{
    BitMatrix, DecOutput, build_r_c, dec_allocate_latents, extract_image_ordered, hardmax_row_f32,
    hardmax_row_f64, is_in_monoid_r, reflect_leaf, softmax_row_f32, softmax_row_f64,
    verify_pullback, verify_row_incremental,
};
use crate::format::PhisModel;
use crate::memory::OnlineMemory1D;
use crate::params::{LN_EPS_F32, ModelConfig, Theta};
use crate::phi::{DTypeMoule, coords_1d_c18};

/// Intermediate activations saved by `trunk_forward_f32` for exact analytical backpropagation.
#[derive(Clone, Debug)]
pub struct LayerCache {
    pub h_in: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>,
    pub h_p: Vec<f32>,
    pub xhat: Vec<f32>,
    pub rstd: Vec<f32>,
    pub z1: Vec<f32>,
    pub h1: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct TrunkCache {
    pub n: usize,
    pub r_deg: Vec<f32>,
    pub phi: Vec<f32>,
    pub r_dense: Vec<f32>,
    pub mask: Vec<f32>,
    pub role_cau: bool,
    pub layers: Vec<LayerCache>,
    pub h_out: Vec<f32>,
}

/// LayerNorm across feature axis (length d) for each row of x (n x d).
pub fn layer_norm_f32(
    x: &[f32],
    n: usize,
    d: usize,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
    xhat_out: Option<&mut [f32]>,
    rstd_out: Option<&mut [f32]>,
) {
    let mut xhat_opt = xhat_out;
    let mut rstd_opt = rstd_out;
    let inv_d = 1.0f32 / (d as f32);
    for r in 0..n {
        let xr = &x[r * d..(r + 1) * d];
        let mut mean = 0.0f32;
        for &v in xr {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in xr {
            let diff = v - mean;
            var += diff * diff;
        }
        var *= inv_d;
        let rstd = 1.0f32 / (var + eps).sqrt();
        if let Some(rs) = &mut rstd_opt {
            rs[r] = rstd;
        }
        let yr = &mut out[r * d..(r + 1) * d];
        for c in 0..d {
            let xh = (xr[c] - mean) * rstd;
            if let Some(xho) = &mut xhat_opt {
                xho[r * d + c] = xh;
            }
            let yv = match (gamma, beta) {
                (Some(g), Some(b)) => xh * g[c] + b[c],
                _ => xh,
            };
            yr[c] = yv;
        }
    }
}

/// D15.3 relational trunk T_theta(R, Phi, m, r) = RAL^L(H^0).
pub fn trunk_forward_f32(
    theta: &Theta,
    cfg: &ModelConfig,
    r_dense: &[f32],
    phi: &[f32],
    mask: &[f32],
    role_cau: bool,
    save_cache: bool,
) -> (Vec<f32>, Option<TrunkCache>) {
    let n = mask.len();
    let d = cfg.d;
    let dp = cfg.phi.dim();
    let dff = cfg.d_ff;
    let scale = 1.0f32 / (d as f32).sqrt();

    let w_phi = &theta.data[theta.off.w_phi..theta.off.w_phi + dp * d];
    let w_c = &theta.data[theta.off.w_c..theta.off.w_c + d];
    let rho = if role_cau {
        &theta.data[theta.off.rho_cau..theta.off.rho_cau + d]
    } else {
        &theta.data[theta.off.rho_eff..theta.off.rho_eff + d]
    };

    // r_deg[p] = sum_q m[q] * R[p, q] (ignores empty columns, P15.4(c)).
    let mut r_deg = vec![0.0f32; n];
    for p in 0..n {
        let mut s = 0.0f32;
        for q in 0..n {
            s += r_dense[p * n + q] * mask[q];
        }
        r_deg[p] = s;
    }

    // H^0 = diag(m) * (Phi W_Phi + (R 1) w_c^T + 1 rho^T)
    let mut h = vec![0.0f32; n * d];
    for p in 0..n {
        let mp = mask[p];
        if mp == 0.0 {
            continue;
        }
        let phip = &phi[p * dp..(p + 1) * dp];
        let deg = r_deg[p];
        let hp = &mut h[p * d..(p + 1) * d];
        for c in 0..d {
            let mut acc = deg * w_c[c] + rho[c];
            for k in 0..dp {
                acc += phip[k] * w_phi[k * d + c];
            }
            hp[c] = acc * mp;
        }
    }

    let mut layer_caches = if save_cache {
        Vec::with_capacity(cfg.layers)
    } else {
        Vec::new()
    };

    // Precompute Phi * Gamma * Phi^T per layer and run RAL.
    for lo in &theta.off.layers {
        let w_q = &theta.data[lo.w_q..lo.w_q + d * d];
        let w_k = &theta.data[lo.w_k..lo.w_k + d * d];
        let w_v = &theta.data[lo.w_v..lo.w_v + d * d];
        let beta_0 = theta.data[lo.beta_0];
        let beta_1 = theta.data[lo.beta_1];
        let gamma = &theta.data[lo.gamma..lo.gamma + dp * dp];
        let w_1 = &theta.data[lo.w_1..lo.w_1 + d * dff];
        let c_1 = &theta.data[lo.c_1..lo.c_1 + dff];
        let w_2 = &theta.data[lo.w_2..lo.w_2 + dff * d];
        let c_2 = &theta.data[lo.c_2..lo.c_2 + d];
        let ln_g = lo.ln_gamma.map(|o| &theta.data[o..o + d]);
        let ln_b = lo.ln_beta.map(|o| &theta.data[o..o + d]);

        let mut q = vec![0.0f32; n * d];
        let mut k = vec![0.0f32; n * d];
        let mut v = vec![0.0f32; n * d];
        for p in 0..n {
            let hp = &h[p * d..(p + 1) * d];
            for c in 0..d {
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                let mut sv = 0.0f32;
                for j in 0..d {
                    let hj = hp[j];
                    sq += hj * w_q[j * d + c];
                    sk += hj * w_k[j * d + c];
                    sv += hj * w_v[j * d + c];
                }
                q[p * d + c] = sq;
                k[p * d + c] = sk;
                v[p * d + c] = sv;
            }
        }

        // Phi * Gamma (n x dp)
        let mut phi_g = vec![0.0f32; n * dp];
        for p in 0..n {
            let phip = &phi[p * dp..(p + 1) * dp];
            for c in 0..dp {
                let mut s = 0.0f32;
                for j in 0..dp {
                    s += phip[j] * gamma[j * dp + c];
                }
                phi_g[p * dp + c] = s;
            }
        }

        // Masked row softmax over logits
        let mut attn = vec![0.0f32; n * n];
        let mut row_logits = vec![0.0f32; n];
        for p in 0..n {
            if mask[p] == 0.0 {
                continue;
            }
            let qp = &q[p * d..(p + 1) * d];
            let pgp = &phi_g[p * dp..(p + 1) * dp];
            let mut max_l = f32::NEG_INFINITY;
            for q_idx in 0..n {
                if mask[q_idx] == 0.0 {
                    row_logits[q_idx] = f32::NEG_INFINITY;
                    continue;
                }
                let kq = &k[q_idx * d..(q_idx + 1) * d];
                let mut dot = 0.0f32;
                for c in 0..d {
                    dot += qp[c] * kq[c];
                }
                let phiq = &phi[q_idx * dp..(q_idx + 1) * dp];
                let mut pdot = 0.0f32;
                for c in 0..dp {
                    pdot += pgp[c] * phiq[c];
                }
                let rv = r_dense[p * n + q_idx];
                let l = dot * scale + beta_0 * (1.0 - rv) + beta_1 * rv + pdot;
                row_logits[q_idx] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum_e = 0.0f32;
            for q_idx in 0..n {
                if mask[q_idx] > 0.0 {
                    let e = (row_logits[q_idx] - max_l).exp();
                    attn[p * n + q_idx] = e;
                    sum_e += e;
                }
            }
            let inv_s = 1.0f32 / sum_e;
            for q_idx in 0..n {
                attn[p * n + q_idx] *= inv_s;
            }
        }

        // H' = H + A V
        let mut h_p = h.clone();
        for p in 0..n {
            if mask[p] == 0.0 {
                continue;
            }
            let ap = &attn[p * n..(p + 1) * n];
            let hpp = &mut h_p[p * d..(p + 1) * d];
            for q_idx in 0..n {
                let w = ap[q_idx];
                if w == 0.0 {
                    continue;
                }
                let vq = &v[q_idx * d..(q_idx + 1) * d];
                for c in 0..d {
                    hpp[c] += w * vq[c];
                }
            }
        }

        // LN(H')
        let mut y = vec![0.0f32; n * d];
        let mut xhat = if save_cache { vec![0.0f32; n * d] } else { Vec::new() };
        let mut rstd = if save_cache { vec![0.0f32; n] } else { Vec::new() };
        layer_norm_f32(
            &h_p,
            n,
            d,
            ln_g,
            ln_b,
            LN_EPS_F32,
            &mut y,
            if save_cache { Some(&mut xhat) } else { None },
            if save_cache { Some(&mut rstd) } else { None },
        );

        // ReLU(Y W_1 + c_1)
        let mut z1 = vec![0.0f32; n * dff];
        let mut h1 = vec![0.0f32; n * dff];
        for p in 0..n {
            let yp = &y[p * d..(p + 1) * d];
            for j in 0..dff {
                let mut s = c_1[j];
                for c in 0..d {
                    s += yp[c] * w_1[c * dff + j];
                }
                z1[p * dff + j] = s;
                h1[p * dff + j] = if s > 0.0 { s } else { 0.0 };
            }
        }

        // H_next = diag(m) * (H' + H1 W_2 + c_2)
        let mut h_next = vec![0.0f32; n * d];
        for p in 0..n {
            let mp = mask[p];
            if mp == 0.0 {
                continue;
            }
            let h1p = &h1[p * dff..(p + 1) * dff];
            let hpp = &h_p[p * d..(p + 1) * d];
            let hnp = &mut h_next[p * d..(p + 1) * d];
            for c in 0..d {
                let mut s = hpp[c] + c_2[c];
                for j in 0..dff {
                    let hv = h1p[j];
                    if hv != 0.0 {
                        s += hv * w_2[j * d + c];
                    }
                }
                hnp[c] = s * mp;
            }
        }

        if save_cache {
            layer_caches.push(LayerCache {
                h_in: h,
                q,
                k,
                v,
                attn,
                h_p,
                xhat,
                rstd,
                z1,
                h1,
            });
        }
        h = h_next;
    }

    let cache = if save_cache {
        Some(TrunkCache {
            n,
            r_deg,
            phi: phi.to_vec(),
            r_dense: r_dense.to_vec(),
            mask: mask.to_vec(),
            role_cau,
            layers: layer_caches,
            h_out: h.clone(),
        })
    } else {
        None
    };
    (h, cache)
}

/// Compute moule key vectors u_q = (1/sqrt(d)) W_t W_Q^D (H^c_q W_K^D)^T in f32.
/// Output shape: n_c x d_phi (row-major).
pub fn compute_moule_keys_f32(theta: &Theta, cfg: &ModelConfig, h_c: &[f32], n_c: usize) -> Vec<f32> {
    let dp = cfg.phi.dim();
    let d = cfg.d;
    let scale = 1.0f32 / (d as f32).sqrt();
    let w_t = &theta.data[theta.off.w_t..theta.off.w_t + dp * d];
    let w_q_d = &theta.data[theta.off.w_q_d..theta.off.w_q_d + d * d];
    let w_k_d = &theta.data[theta.off.w_k_d..theta.off.w_k_d + d * d];

    // M = W_t W_Q^D (dp x d)
    let mut m_mat = vec![0.0f32; dp * d];
    for r in 0..dp {
        for c in 0..d {
            let mut s = 0.0f32;
            for k in 0..d {
                s += w_t[r * d + k] * w_q_d[k * d + c];
            }
            m_mat[r * d + c] = s * scale;
        }
    }

    let mut u_keys = vec![0.0f32; n_c * dp];
    let mut k_q = vec![0.0f32; d];
    for q in 0..n_c {
        let hq = &h_c[q * d..(q + 1) * d];
        for c in 0..d {
            let mut s = 0.0f32;
            for j in 0..d {
                s += hq[j] * w_k_d[j * d + c];
            }
            k_q[c] = s;
        }
        let uq = &mut u_keys[q * dp..(q + 1) * dp];
        for r in 0..dp {
            let mut s = 0.0f32;
            for c in 0..d {
                s += m_mat[r * d + c] * k_q[c];
            }
            uq[r] = s;
        }
    }
    u_keys
}

/// Compute moule key vectors u_q in f64 (promotes weights & H^c to f64, §28).
pub fn compute_moule_keys_f64(theta: &Theta, cfg: &ModelConfig, h_c: &[f32], n_c: usize) -> Vec<f64> {
    let dp = cfg.phi.dim();
    let d = cfg.d;
    let scale = 1.0f64 / (d as f64).sqrt();
    let w_t = &theta.data[theta.off.w_t..theta.off.w_t + dp * d];
    let w_q_d = &theta.data[theta.off.w_q_d..theta.off.w_q_d + d * d];
    let w_k_d = &theta.data[theta.off.w_k_d..theta.off.w_k_d + d * d];

    let mut m_mat = vec![0.0f64; dp * d];
    for r in 0..dp {
        for c in 0..d {
            let mut s = 0.0f64;
            for k in 0..d {
                s += (w_t[r * d + k] as f64) * (w_q_d[k * d + c] as f64);
            }
            m_mat[r * d + c] = s * scale;
        }
    }

    let mut u_keys = vec![0.0f64; n_c * dp];
    let mut k_q = vec![0.0f64; d];
    for q in 0..n_c {
        let hq = &h_c[q * d..(q + 1) * d];
        for c in 0..d {
            let mut s = 0.0f64;
            for j in 0..d {
                s += (hq[j] as f64) * (w_k_d[j * d + c] as f64);
            }
            k_q[c] = s;
        }
        let uq = &mut u_keys[q * dp..(q + 1) * dp];
        for r in 0..dp {
            let mut s = 0.0f64;
            for c in 0..d {
                s += m_mat[r * d + c] * k_q[c];
            }
            uq[r] = s;
        }
    }
    u_keys
}

pub fn eval_moule_point_f32(phi_p: &[f32], u_keys: &[f32], n_c: usize, dp: usize) -> usize {
    let mut best_q = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for q in 0..n_c {
        let uq = &u_keys[q * dp..(q + 1) * dp];
        let mut s = 0.0f32;
        for k in 0..dp {
            s += phi_p[k] * uq[k];
        }
        if s > best_s {
            best_s = s;
            best_q = q;
        }
    }
    best_q
}

pub fn eval_moule_point_f64(phi_p: &[f64], u_keys: &[f64], n_c: usize, dp: usize) -> usize {
    let mut best_q = 0usize;
    let mut best_s = f64::NEG_INFINITY;
    for q in 0..n_c {
        let uq = &u_keys[q * dp..(q + 1) * dp];
        let mut s = 0.0f64;
        for k in 0..dp {
            s += phi_p[k] * uq[k];
        }
        if s > best_s {
            best_s = s;
            best_q = q;
        }
    }
    best_q
}

/// Compute Obs logits for head h: shape N x N (row-major).
pub fn obs_logits_f32(
    theta: &Theta,
    cfg: &ModelConfig,
    h: &[f32],
    r_dense: &[f32],
    n: usize,
    head: usize,
) -> Vec<f32> {
    let d = cfg.d;
    let scale = 1.0f32 / (d as f32).sqrt();
    let w_q_psi = &theta.data[theta.off.w_q_psi..theta.off.w_q_psi + d * d];
    let w_k_psi = &theta.data[theta.off.w_k_psi..theta.off.w_k_psi + d * d];
    let beta_psi = theta.data[theta.off.beta_psi];
    let e_h = &theta.data[theta.off.e_h + head * d..theta.off.e_h + (head + 1) * d];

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

    let mut ell = vec![0.0f32; n * n];
    for p in 0..n {
        let qp = &q_h[p * d..(p + 1) * d];
        for q_idx in 0..n {
            let kq = &k_p[q_idx * d..(q_idx + 1) * d];
            let mut dot = 0.0f32;
            for c in 0..d {
                dot += qp[c] * kq[c];
            }
            ell[p * n + q_idx] = dot * scale + beta_psi * r_dense[p * n + q_idx];
        }
    }
    ell
}

pub fn mean_pool_h(h: &[f32], n: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    if n == 0 {
        return out;
    }
    let inv_n = 1.0f32 / (n as f32);
    for p in 0..n {
        let hp = &h[p * d..(p + 1) * d];
        for c in 0..d {
            out[c] += hp[c];
        }
    }
    for v in &mut out {
        *v *= inv_n;
    }
    out
}

pub fn latent_count_logits(theta: &Theta, cfg: &ModelConfig, h_bar: &[f32]) -> Vec<f32> {
    let d = cfg.d;
    let cols = cfg.n_bar + 1;
    let w_n = &theta.data[theta.off.w_n..theta.off.w_n + d * cols];
    let mut out = vec![0.0f32; cols];
    for c in 0..cols {
        let mut s = 0.0f32;
        for j in 0..d {
            s += h_bar[j] * w_n[j * cols + c];
        }
        out[c] = s;
    }
    out
}

pub fn latent_class_logits(theta: &Theta, cfg: &ModelConfig, h_bar: &[f32], slot: usize) -> Vec<f32> {
    let d = cfg.d;
    let lb = cfg.lambda_bar;
    let start = theta.off.w_z + slot * d * lb;
    let w_zs = &theta.data[start..start + d * lb];
    let mut out = vec![0.0f32; lb];
    for c in 0..lb {
        let mut s = 0.0f32;
        for j in 0..d {
            s += h_bar[j] * w_zs[j * lb + c];
        }
        out[c] = s;
    }
    out
}

#[derive(Clone, Debug)]
pub struct HeadResult {
    pub psi: Vec<usize>,
    pub q_h: Vec<usize>,
    pub n_lat: usize,
    pub z_ids: Vec<usize>,
    pub r_c: BitMatrix,
    pub dec: DecOutput,
    pub mu: Vec<usize>,
    pub u_keys_f32: Option<Vec<f32>>,
    pub u_keys_f64: Option<Vec<f64>>,
    pub v_obs: bool,
    pub v_ver: bool,
    pub ok_dec: bool,
    pub ok_bank: bool,
    pub v_h: bool,
    pub s_h: bool,
    pub conclusion_bytes: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct AbductionResult {
    pub heads: Vec<HeadResult>,
    pub selected_head: Option<usize>,
    pub conclusion: Option<Vec<u8>>,
    pub r_c: Option<BitMatrix>,
    pub u_keys_f32: Option<Vec<f32>>,
    pub u_keys_f64: Option<Vec<f64>>,
    pub n_lat: usize,
}

/// Complete deterministic hard forward pass (D17.1', D15.1', C21, A21.0, T17.4).
pub fn forward_hard_from_r(
    theta: &Theta,
    cfg: &ModelConfig,
    o_bytes: &[u8],
    coords: &[(usize, usize)],
    r_e: &BitMatrix,
    b_alpha: usize,
) -> AbductionResult {
    let n = o_bytes.len();
    assert_eq!(coords.len(), n);
    if n == 0 {
        return AbductionResult {
            heads: Vec::new(),
            selected_head: None,
            conclusion: None,
            r_c: None,
            u_keys_f32: None,
            u_keys_f64: None,
            n_lat: 0,
        };
    }
    let dp = cfg.phi.dim();
    let r_dense = r_e.to_dense_f32(n);
    let phi_e_f32 = cfg.phi.eval_matrix_f32(coords);
    let phi_e_f64 = if cfg.dtype_moule == DTypeMoule::F64 {
        cfg.phi.eval_matrix_f64(coords)
    } else {
        Vec::new()
    };
    let mask_e = vec![1.0f32; n];
    let (h, _) = trunk_forward_f32(theta, cfg, &r_dense, &phi_e_f32, &mask_e, false, false);
    let h_bar = mean_pool_h(&h, n, cfg.d);

    let (n_lat_shared, z_shared) = if cfg.n_bar > 0 {
        let nl = hardmax_row_f32(&latent_count_logits(theta, cfg, &h_bar));
        let mut zs = Vec::with_capacity(nl);
        for s in 0..nl {
            zs.push(hardmax_row_f32(&latent_class_logits(theta, cfg, &h_bar, s)));
        }
        (nl, zs)
    } else {
        (0, Vec::new())
    };

    let mut heads = Vec::with_capacity(cfg.heads);
    let mut selected_head: Option<usize> = None;

    for h_idx in 0..cfg.heads {
        let ell_psi = obs_logits_f32(theta, cfg, &h, &r_dense, n, h_idx);
        let mut psi = Vec::with_capacity(n);
        for p in 0..n {
            psi.push(hardmax_row_f32(&ell_psi[p * n..(p + 1) * n]));
        }
        let q_h = extract_image_ordered(&psi, n);
        let n_c = q_h.len() + n_lat_shared;
        let ok_bank = n_c <= cfg.m_c_inf;
        let v_obs = if cfg.obs_gate {
            is_in_monoid_r(&psi, r_e, n)
        } else {
            true
        };
        let dec = dec_allocate_latents(o_bytes, &z_shared, b_alpha);
        let ok_dec = dec.ok;
        let r_c = build_r_c(r_e, &q_h, &z_shared);

        // Cause coordinates Phi^c_t = Phi(1, t), t = 1..=n_c (D17.1).
        let cause_coords = coords_1d_c18(n_c);
        let phi_c_f32 = cfg.phi.eval_matrix_f32(&cause_coords);
        let r_c_dense = r_c.to_dense_f32(n_c);
        let mask_c = vec![1.0f32; n_c];
        let (h_c, _) = trunk_forward_f32(theta, cfg, &r_c_dense, &phi_c_f32, &mask_c, true, false);

        let (mu, u_keys_f32, u_keys_f64) = match cfg.dtype_moule {
            DTypeMoule::F32 => {
                let u = compute_moule_keys_f32(theta, cfg, &h_c, n_c);
                let mut mu_out = Vec::with_capacity(n);
                for p in 0..n {
                    mu_out.push(eval_moule_point_f32(&phi_e_f32[p * dp..(p + 1) * dp], &u, n_c, dp));
                }
                (mu_out, Some(u), None)
            }
            DTypeMoule::F64 => {
                let u = compute_moule_keys_f64(theta, cfg, &h_c, n_c);
                let mut mu_out = Vec::with_capacity(n);
                for p in 0..n {
                    mu_out.push(eval_moule_point_f64(&phi_e_f64[p * dp..(p + 1) * dp], &u, n_c, dp));
                }
                (mu_out, None, Some(u))
            }
        };

        let v_ver = verify_pullback(&mu, &r_c, r_e, n);
        let v_h = v_obs && v_ver && ok_dec && ok_bank;
        let s_h = v_h && selected_head.is_none();
        let conclusion_bytes = if ok_dec {
            let mut c = Vec::with_capacity(n_c);
            for &pos in &q_h {
                c.push(o_bytes[pos]);
            }
            c.extend_from_slice(&dec.lat_bytes);
            Some(c)
        } else {
            None
        };
        if s_h {
            selected_head = Some(h_idx);
        }
        heads.push(HeadResult {
            psi,
            q_h,
            n_lat: n_lat_shared,
            z_ids: z_shared.clone(),
            r_c,
            dec,
            mu,
            u_keys_f32,
            u_keys_f64,
            v_obs,
            v_ver,
            ok_dec,
            ok_bank,
            v_h,
            s_h,
            conclusion_bytes,
        });
    }

    let (conclusion, r_c, u_keys_f32, u_keys_f64, n_lat) = match selected_head {
        Some(idx) => {
            let hr = &heads[idx];
            (
                hr.conclusion_bytes.clone(),
                Some(hr.r_c.clone()),
                hr.u_keys_f32.clone(),
                hr.u_keys_f64.clone(),
                hr.n_lat,
            )
        }
        None => (None, None, None, None, 0),
    };

    AbductionResult {
        heads,
        selected_head,
        conclusion,
        r_c,
        u_keys_f32,
        u_keys_f64,
        n_lat,
    }
}

pub fn forward_hard(
    theta: &Theta,
    cfg: &ModelConfig,
    e_bytes: &[u8],
    coords: &[(usize, usize)],
    b_alpha: usize,
) -> AbductionResult {
    let r_e = BitMatrix::from_bytes_equality(e_bytes);
    forward_hard_from_r(theta, cfg, e_bytes, coords, &r_e, b_alpha)
}

/// D23.1 & L23.2 smooth moule evaluation metrics on a fixed cause leaf R_c.
#[derive(Clone, Debug)]
pub struct SmoothMouleMetrics {
    pub d_tau: f64,
    pub d_tilde: f64,
    pub eta_tau: f64,
    pub min_margin: f64,
    pub d_hard: f64,
    pub certified: bool,
    pub mu_hard: Vec<usize>,
    pub tilde_mu_f64: Vec<f64>,
    pub error_mat_f64: Vec<f64>,
    pub lse_weights_f64: Vec<f64>,
}

pub fn eval_smooth_moule(
    theta: &Theta,
    cfg: &ModelConfig,
    h_c: &[f32],
    n_c: usize,
    r_c: &BitMatrix,
    r_e: &BitMatrix,
    coords: &[(usize, usize)],
    tau: f64,
    alpha_lse: f64,
) -> SmoothMouleMetrics {
    let n = coords.len();
    let dp = cfg.phi.dim();
    let mut tilde_mu = vec![0.0f64; n * n_c];
    let mut mu_hard = vec![0usize; n];
    let mut eta_tau = 0.0f64;
    let mut min_margin = f64::INFINITY;
    let mut logits_row = vec![0.0f64; n_c];

    match cfg.dtype_moule {
        DTypeMoule::F32 => {
            let u = compute_moule_keys_f32(theta, cfg, h_c, n_c);
            let phi = cfg.phi.eval_matrix_f32(coords);
            let mut sm_row = vec![0.0f32; n_c];
            let mut lg_f32 = vec![0.0f32; n_c];
            for p in 0..n {
                let phip = &phi[p * dp..(p + 1) * dp];
                for q in 0..n_c {
                    let uq = &u[q * dp..(q + 1) * dp];
                    let mut s = 0.0f32;
                    for k in 0..dp {
                        s += phip[k] * uq[k];
                    }
                    lg_f32[q] = s;
                    logits_row[q] = s as f64;
                }
                let best_q = hardmax_row_f32(&lg_f32);
                mu_hard[p] = best_q;
                let best_l = logits_row[best_q];
                let mut second = f64::NEG_INFINITY;
                for (q, &lv) in logits_row.iter().enumerate() {
                    if q != best_q && lv > second {
                        second = lv;
                    }
                }
                let margin = if n_c > 1 { best_l - second } else { f64::INFINITY };
                if margin < min_margin {
                    min_margin = margin;
                }
                softmax_row_f32(&lg_f32, tau as f32, &mut sm_row);
                let row_eta = 1.0 - (sm_row[best_q] as f64);
                if row_eta > eta_tau {
                    eta_tau = row_eta;
                }
                for q in 0..n_c {
                    tilde_mu[p * n_c + q] = sm_row[q] as f64;
                }
            }
        }
        DTypeMoule::F64 => {
            let u = compute_moule_keys_f64(theta, cfg, h_c, n_c);
            let phi = cfg.phi.eval_matrix_f64(coords);
            let mut sm_row = vec![0.0f64; n_c];
            for p in 0..n {
                let phip = &phi[p * dp..(p + 1) * dp];
                for q in 0..n_c {
                    let uq = &u[q * dp..(q + 1) * dp];
                    let mut s = 0.0f64;
                    for k in 0..dp {
                        s += phip[k] * uq[k];
                    }
                    logits_row[q] = s;
                }
                let best_q = hardmax_row_f64(&logits_row);
                mu_hard[p] = best_q;
                let best_l = logits_row[best_q];
                let mut second = f64::NEG_INFINITY;
                for (q, &lv) in logits_row.iter().enumerate() {
                    if q != best_q && lv > second {
                        second = lv;
                    }
                }
                let margin = if n_c > 1 { best_l - second } else { f64::INFINITY };
                if margin < min_margin {
                    min_margin = margin;
                }
                softmax_row_f64(&logits_row, tau, &mut sm_row);
                let row_eta = 1.0 - sm_row[best_q];
                if row_eta > eta_tau {
                    eta_tau = row_eta;
                }
                tilde_mu[p * n_c..(p + 1) * n_c].copy_from_slice(&sm_row);
            }
        }
    }

    // M = tilde_mu R_c tilde_mu^T
    let mut temp = vec![0.0f64; n * n_c];
    for p in 0..n {
        for q2 in 0..n_c {
            let mut s = 0.0f64;
            for q1 in 0..n_c {
                if r_c.get(q1, q2) {
                    s += tilde_mu[p * n_c + q1];
                }
            }
            temp[p * n_c + q2] = s;
        }
    }
    let mut error_mat = vec![0.0f64; n * n];
    let mut d_tau = 0.0f64;
    let mut d_hard = 0.0f64;
    let mut max_a_s = f64::NEG_INFINITY;
    for p in 0..n {
        for p2 in 0..n {
            let mut mval = 0.0f64;
            for q2 in 0..n_c {
                mval += temp[p * n_c + q2] * tilde_mu[p2 * n_c + q2];
            }
            let r_val = if r_e.get(p, p2) { 1.0 } else { 0.0 };
            let err = mval - r_val;
            error_mat[p * n + p2] = err;
            let abs_e = err.abs();
            if abs_e > d_tau {
                d_tau = abs_e;
            }
            let a_s = alpha_lse * err * err;
            if a_s > max_a_s {
                max_a_s = a_s;
            }
            let h_val = if r_c.get(mu_hard[p], mu_hard[p2]) { 1.0 } else { 0.0 };
            let h_err = (h_val - r_val).abs();
            if h_err > d_hard {
                d_hard = h_err;
            }
        }
    }

    let mut lse_weights = vec![0.0f64; n * n];
    let mut sum_exp = 0.0f64;
    for (w, &err) in lse_weights.iter_mut().zip(error_mat.iter()) {
        let e = (alpha_lse * err * err - max_a_s).exp();
        *w = e;
        sum_exp += e;
    }
    let inv_sum = 1.0f64 / sum_exp;
    for w in &mut lse_weights {
        *w *= inv_sum;
    }
    let d_tilde = (max_a_s + (sum_exp / ((n * n) as f64)).ln()) / alpha_lse;
    let certified = d_tau < 1.0 - 4.0 * eta_tau;

    SmoothMouleMetrics {
        d_tau,
        d_tilde,
        eta_tau,
        min_margin,
        d_hard,
        certified,
        mu_hard,
        tilde_mu_f64: tilde_mu,
        error_mat_f64: error_mat,
        lse_weights_f64: lse_weights,
    }
}

/// D18.1' / P18.2' reflective tour step record.
#[derive(Clone, Debug)]
pub struct ReflectiveRound {
    pub round: usize,
    pub selected_head: usize,
    pub c_bytes: Vec<u8>,
    pub n_lat: usize,
    pub r_joint: BitMatrix,
}

/// Run reflective rounds W_t = W_{t-1} ++ c_t (D18.1', P18.2') stopping on bot or capacity limit.
pub fn run_reflective_rounds(
    theta: &Theta,
    cfg: &ModelConfig,
    e_bytes: &[u8],
    max_rounds: usize,
    b_alpha: usize,
) -> Vec<ReflectiveRound> {
    let cap = cfg.capacity_1d();
    let mut w_bytes = e_bytes.to_vec();
    let mut r_w = BitMatrix::from_bytes_equality(&w_bytes);
    let mut out = Vec::new();
    for round in 1..=max_rounds {
        let coords = coords_1d_c18(w_bytes.len());
        let res = forward_hard_from_r(theta, cfg, &w_bytes, &coords, &r_w, b_alpha);
        let (h_idx, c_bytes) = match (res.selected_head, res.conclusion) {
            (Some(h), Some(c)) => (h, c),
            _ => break,
        };
        if w_bytes.len() + c_bytes.len() > cap {
            break;
        }
        let hr = &res.heads[h_idx];
        let r_joint = crate::algebra::build_r_joint(&r_w, w_bytes.len(), &hr.q_h, &hr.z_ids);
        w_bytes.extend_from_slice(&c_bytes);
        r_w = r_joint.clone();
        out.push(ReflectiveRound {
            round,
            selected_head: h_idx,
            c_bytes,
            n_lat: hr.n_lat,
            r_joint,
        });
    }
    out
}

/// P18.3 / P13.6 meta-leaf execution on r^j(E) checking capacity |sigma|^{2^j} <= kappa_L.
pub fn run_meta_leaf(
    theta: &Theta,
    cfg: &ModelConfig,
    e_bytes: &[u8],
    j_depth: usize,
    b_alpha: usize,
) -> Result<AbductionResult, String> {
    let cap = cfg.capacity_1d();
    let mut side = e_bytes.len();
    for step in 0..j_depth {
        side = side
            .checked_mul(side)
            .filter(|&s| s <= cap)
            .ok_or_else(|| {
                format!(
                    "P13.6 capacity exceeded at reflexive depth {} (side^2 > kappa_L={cap})",
                    step + 1
                )
            })?;
    }
    let mut r_cur = BitMatrix::from_bytes_equality(e_bytes);
    let mut cur_bytes = e_bytes.to_vec();
    for _ in 0..j_depth {
        let n = cur_bytes.len();
        let mut next_bytes = Vec::with_capacity(n * n);
        for p in 0..n {
            for q in 0..n {
                next_bytes.push(if r_cur.get(p, q) { 1u8 } else { 0u8 });
            }
        }
        r_cur = reflect_leaf(&r_cur, n);
        cur_bytes = next_bytes;
    }
    let coords = coords_1d_c18(cur_bytes.len());
    Ok(forward_hard_from_r(
        theta,
        cfg,
        &cur_bytes,
        &coords,
        &r_cur,
        b_alpha,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalSchedule {
    SinglePass,
    GeometricDoubling,
    ByteByByte,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AskStatus {
    Established,
    Conjecture,
    Bot,
}

impl AskStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Established => "ESTABLISHED",
            Self::Conjecture => "CONJECTURE",
            Self::Bot => "BOT",
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Established => 0,
            Self::Conjecture => 2,
            Self::Bot => 3,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OnlineOutcome {
    pub status: AskStatus,
    pub complete: bool,
    pub len_file: usize,
    pub len_seen: usize,
    pub conclusion: Option<Vec<u8>>,
    pub n_c: usize,
    pub n_lat: usize,
    pub selected_head: Option<usize>,
    pub revisions: usize,
}

fn is_eval_point(t: usize, len_seen: usize, schedule: EvalSchedule) -> bool {
    if t == len_seen {
        return true;
    }
    match schedule {
        EvalSchedule::SinglePass => false,
        EvalSchedule::GeometricDoubling => t.is_power_of_two(),
        EvalSchedule::ByteByByte => true,
    }
}

/// D4.4 / C13.5 / C17.6 / §30.2 online 1D ingestion and incremental conjecture verification.
pub fn run_online_1d(
    model: &PhisModel,
    raw_bytes: &[u8],
    schedule: EvalSchedule,
) -> Result<OnlineOutcome, String> {
    let cfg = &model.cfg;
    let theta = &model.theta;
    let cap = cfg.capacity_1d();
    let len_file = raw_bytes.len();
    let len_seen = len_file.min(cap);
    let complete = len_file <= cap;

    if len_seen == 0 {
        return Ok(OnlineOutcome {
            status: AskStatus::Bot,
            complete,
            len_file,
            len_seen: 0,
            conclusion: None,
            n_c: 0,
            n_lat: 0,
            selected_head: None,
            revisions: 0,
        });
    }

    let mut mem = OnlineMemory1D::new(
        &model.keys,
        cfg.d1,
        cfg.d2,
        cfg.fold_1d,
        256,
        Some(len_seen),
    );
    let dp = cfg.phi.dim();

    let mut active_c: Option<Vec<u8>> = None;
    let mut active_r_c: Option<BitMatrix> = None;
    let mut active_u_f32: Option<Vec<f32>> = None;
    let mut active_u_f64: Option<Vec<f64>> = None;
    let mut active_mu: Vec<usize> = Vec::new();
    let mut active_head: Option<usize> = None;
    let mut active_n_lat = 0usize;
    let mut revisions = 0usize;
    let mut active_valid = false;
    let mut phi_buf_f32 = vec![0.0f32; dp];
    let mut phi_buf_f64 = vec![0.0f64; dp];

    for t in 1..=len_seen {
        let ok = mem.push_byte(raw_bytes[t - 1])?;
        if !ok {
            break;
        }
        // §30.2 incremental check for active conjecture on row t-1
        if active_valid {
            let n_c = active_r_c.as_ref().unwrap().size();
            let mu_t = match cfg.dtype_moule {
                DTypeMoule::F32 => {
                    cfg.phi.eval_f32(1, t, &mut phi_buf_f32);
                    eval_moule_point_f32(&phi_buf_f32, active_u_f32.as_ref().unwrap(), n_c, dp)
                }
                DTypeMoule::F64 => {
                    cfg.phi.eval_f64(1, t, &mut phi_buf_f64);
                    eval_moule_point_f64(&phi_buf_f64, active_u_f64.as_ref().unwrap(), n_c, dp)
                }
            };
            active_mu.push(mu_t);
            let s_ref = mem.leaf.as_ref().unwrap();
            if !verify_row_incremental(&active_mu, t - 1, active_r_c.as_ref().unwrap(), s_ref) {
                active_valid = false;
            }
        }

        if is_eval_point(t, len_seen, schedule) && !active_valid {
            let s_prefix = mem.leaf.as_ref().unwrap().submatrix_prefix(t);
            let coords = coords_1d_c18(t);
            let res = forward_hard_from_r(theta, cfg, mem.bytes(), &coords, &s_prefix, 256);
            if active_c.is_some() || res.conclusion.is_some() {
                revisions += 1;
            }
            if let (Some(c), Some(rc), Some(h_idx)) = (res.conclusion, res.r_c, res.selected_head) {
                active_mu = res.heads[h_idx].mu.clone();
                active_c = Some(c);
                active_r_c = Some(rc);
                active_u_f32 = res.u_keys_f32;
                active_u_f64 = res.u_keys_f64;
                active_head = Some(h_idx);
                active_n_lat = res.n_lat;
                active_valid = true;
            } else {
                active_c = None;
                active_r_c = None;
                active_u_f32 = None;
                active_u_f64 = None;
                active_mu.clear();
                active_head = None;
                active_n_lat = 0;
                active_valid = false;
            }
        }
    }

    // Ensure final ingested window is evaluated even if an unexpected overflow broke early.
    let actual_seen = mem.len();
    if actual_seen > 0 && actual_seen < len_seen && !active_valid {
        let s_prefix = mem.leaf.as_ref().unwrap().submatrix_prefix(actual_seen);
        let coords = coords_1d_c18(actual_seen);
        let res = forward_hard_from_r(theta, cfg, mem.bytes(), &coords, &s_prefix, 256);
        if active_c.is_some() || res.conclusion.is_some() {
            revisions += 1;
        }
        if let (Some(c), Some(_rc), Some(h_idx)) = (res.conclusion, res.r_c, res.selected_head) {
            active_c = Some(c);
            active_head = Some(h_idx);
            active_n_lat = res.n_lat;
        } else {
            active_c = None;
            active_head = None;
            active_n_lat = 0;
        }
    }
    let complete_final = complete && !mem.overflow_detected && actual_seen == len_file;
    let status = match &active_c {
        None => AskStatus::Bot,
        Some(_) if complete_final => AskStatus::Established,
        Some(_) => AskStatus::Conjecture,
    };
    let n_c = active_c.as_ref().map_or(0, Vec::len);
    Ok(OnlineOutcome {
        status,
        complete: complete_final,
        len_file,
        len_seen: actual_seen,
        conclusion: active_c,
        n_c,
        n_lat: active_n_lat,
        selected_head: active_head,
        revisions,
    })
}