//! 100% connectionist, S_256-equivariant reflexive abduction network.
//!
//! Architecture overview (single shared `step_core` across `n_steps` reflexive iterations):
//!   1. Workspace encoding: node rel/pos features + error perception `DeltaR = R - R_hat_prev`
//!      + online matrix memory read (`M in R^{D_k x D_v}`) + equality/error message passing
//!      + relational self-attention with learned relative-position and DeltaR biases
//!      + gated residual LayerNorm update -> `H_{t+1}`.
//!   2. Online matrix memory delta-rule update:
//!      `M_d = decay * M_t`, `delta = v_w - M_d^T k_w`, `M_{t+1} = M_d + beta * k_w * delta^T`.
//!   3. Conclusion hypothesis head: positional slots read `M_{t+1}` and cross-attend `H_{t+1}`
//!      via pointer matrix `B in Delta^{L_c x W}`, yielding:
//!      - soft conclusion equality matrix `R_soft(C) = B * R(E) * B^T`,
//!      - cumulative survival gate `alive[k] = prod_{l=1..=k} keep[l]` (`alive[0] = 1`).
//!   4. Anti-leak referential Mold: target queries read ONLY `(pos_feat, M_{t+1})` against
//!      positional slot keys `conc_pos_feat`, producing `A in Delta^{W x L_c}` (alive-gated)
//!      and regenerating `R_hat = A * R_soft(C) * A^T`.
//!   5. Full analytical BPTT across all steps, memory states, and reflexive `R_hat` feedback,
//!      paired with an anti-leak contrastive hinge loss against corrupted `R(C_bad)`.

use crate::linalg::{
    self, LayerNormCache, Rng,
};
use crate::relation::{
    EncodedWindow, POS_DIM, REL_DIM, build_pos_features, corrupt_conclusion_rel,
    is_perm_equal, perm_match_stats, regenerate_effect_discrete, transduce_conclusion,
};

pub const ERR_DIM: usize = 4;
pub const IN_RAW_DIM: usize = REL_DIM + POS_DIM + ERR_DIM;
pub const PAIR_DIM: usize = 10;
const EPS_ABS: f32 = 1e-4;
const EPS_NORM: f32 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub win_len: usize,
    pub win_width: usize,
    pub conc_max: usize,
    pub h_dim: usize,
    pub mem_dk: usize,
    pub mem_dv: usize,
    pub n_steps: usize,
    pub temp_ptr: f32,
    pub temp_mold: f32,
    pub len_penalty: f32,
    pub ent_b_weight: f32,
    pub ent_a_weight: f32,
    pub contrast_weight: f32,
    pub contrast_margin: f32,
    pub step_loss_decay: f32,
}

impl ModelConfig {
    pub fn default_config() -> Self {
        Self {
            win_len: 16,
            win_width: 4,
            conc_max: 16,
            h_dim: 32,
            mem_dk: 16,
            mem_dv: 16,
            n_steps: 3,
            temp_ptr: 0.85,
            temp_mold: 0.85,
            len_penalty: 0.14,
            ent_b_weight: 0.004,
            ent_a_weight: 0.004,
            contrast_weight: 0.35,
            contrast_margin: 0.10,
            step_loss_decay: 0.35,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.win_len < 2 {
            return Err("win_len must be >= 2".into());
        }
        if self.win_width < 1 {
            return Err("win_width must be >= 1".into());
        }
        if self.conc_max < 2 {
            return Err("conc_max must be >= 2".into());
        }
        if self.h_dim < 4 {
            return Err("h_dim must be >= 4".into());
        }
        if self.mem_dk < 2 || self.mem_dv < 2 {
            return Err("mem_dk and mem_dv must be >= 2".into());
        }
        if self.n_steps < 1 {
            return Err("n_steps must be >= 1".into());
        }
        if !self.temp_ptr.is_finite() || self.temp_ptr <= 0.0 {
            return Err("temp_ptr must be finite and > 0".into());
        }
        if !self.temp_mold.is_finite() || self.temp_mold <= 0.0 {
            return Err("temp_mold must be finite and > 0".into());
        }
        Ok(())
    }

    pub fn mem_size(&self) -> usize {
        self.mem_dk * self.mem_dv
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LinearSpan {
    pub w: usize,
    pub b: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl LinearSpan {
    #[inline]
    pub fn w_len(self) -> usize {
        self.out_dim * self.in_dim
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LnSpan {
    pub g: usize,
    pub b: usize,
    pub dim: usize,
}

/// Flat contiguous parameter offset table guaranteeing full coverage by
/// initialization, AdamW, serialization, and finite-difference gradient checking.
#[derive(Clone, Debug)]
pub struct ParamLayout {
    pub total_params: usize,
    pub decay_mask: Vec<bool>,

    // Stage A: reflexive perception + memory read + graph/attention aggregation
    pub l_in: LinearSpan,       // IN_RAW_DIM -> D
    pub ln_u: LnSpan,           // D
    pub l_qm: LinearSpan,       // D -> D_k
    pub l_mout: LinearSpan,     // D_v -> D
    pub l_q: LinearSpan,        // D -> D
    pub l_k: LinearSpan,        // D -> D
    pub l_v: LinearSpan,        // D -> D
    pub s_att_r: usize,         // scalar weight on R[i, j]
    pub s_att_d: usize,         // scalar weight on DeltaR[i, j]
    pub v_att_pair: usize,      // PAIR_DIM vector for relative-position attention bias
    pub l_m_proj: LinearSpan,   // D -> D
    pub l_eq_proj: LinearSpan,  // D -> D
    pub l_er_proj: LinearSpan,  // D -> D
    pub l_at_proj: LinearSpan,  // D -> D
    pub l_g_proj: LinearSpan,   // D -> D
    pub l_zu: LinearSpan,       // D -> D
    pub l_zc: LinearSpan,       // D -> D
    pub ln_h: LnSpan,           // D

    // Stage B: online matrix memory delta-rule write
    pub l_mk: LinearSpan,       // D -> D_k
    pub l_mv: LinearSpan,       // D -> D_v
    pub l_mb: LinearSpan,       // D -> 1
    pub l_md: LinearSpan,       // D -> 1

    // Stage C: conclusion hypothesis head + pointer B + cumulative alive gate
    pub l_cpos: LinearSpan,     // POS_DIM -> D
    pub l_sqm: LinearSpan,      // D -> D_k
    pub l_smout: LinearSpan,    // D_v -> D
    pub l_sq: LinearSpan,       // D -> D
    pub l_chk: LinearSpan,      // D -> D
    pub l_chv: LinearSpan,      // D -> D
    pub ln_slot: LnSpan,        // D
    pub l_keep: LinearSpan,     // D -> 1

    // Stage D: anti-leak referential Mold projection head
    pub l_pq: LinearSpan,       // POS_DIM -> D
    pub l_pqm: LinearSpan,      // D -> D_k
    pub l_pmout: LinearSpan,    // D_v -> D
    pub l_sk: LinearSpan,       // POS_DIM -> D
}

impl ParamLayout {
    pub fn build(cfg: &ModelConfig) -> Self {
        let mut cursor = 0usize;
        let mut decay_mask = Vec::new();

        let alloc_linear = |cur: &mut usize, mask: &mut Vec<bool>, in_d: usize, out_d: usize| {
            let w_off = *cur;
            let w_len = out_d * in_d;
            *cur += w_len;
            mask.extend(std::iter::repeat_n(true, w_len));
            let b_off = *cur;
            *cur += out_d;
            mask.extend(std::iter::repeat_n(false, out_d));
            LinearSpan {
                w: w_off,
                b: b_off,
                in_dim: in_d,
                out_dim: out_d,
            }
        };

        let alloc_ln = |cur: &mut usize, mask: &mut Vec<bool>, dim: usize| {
            let g_off = *cur;
            *cur += dim;
            mask.extend(std::iter::repeat_n(false, dim));
            let b_off = *cur;
            *cur += dim;
            mask.extend(std::iter::repeat_n(false, dim));
            LnSpan {
                g: g_off,
                b: b_off,
                dim,
            }
        };

        let alloc_vec = |cur: &mut usize, mask: &mut Vec<bool>, len: usize, wd: bool| {
            let off = *cur;
            *cur += len;
            mask.extend(std::iter::repeat_n(wd, len));
            off
        };

        let d = cfg.h_dim;
        let dk = cfg.mem_dk;
        let dv = cfg.mem_dv;

        let l_in = alloc_linear(&mut cursor, &mut decay_mask, IN_RAW_DIM, d);
        let ln_u = alloc_ln(&mut cursor, &mut decay_mask, d);
        let l_qm = alloc_linear(&mut cursor, &mut decay_mask, d, dk);
        let l_mout = alloc_linear(&mut cursor, &mut decay_mask, dv, d);
        let l_q = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_k = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_v = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let s_att_r = alloc_vec(&mut cursor, &mut decay_mask, 1, false);
        let s_att_d = alloc_vec(&mut cursor, &mut decay_mask, 1, false);
        let v_att_pair = alloc_vec(&mut cursor, &mut decay_mask, PAIR_DIM, true);
        let l_m_proj = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_eq_proj = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_er_proj = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_at_proj = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_g_proj = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_zu = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_zc = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let ln_h = alloc_ln(&mut cursor, &mut decay_mask, d);

        let l_mk = alloc_linear(&mut cursor, &mut decay_mask, d, dk);
        let l_mv = alloc_linear(&mut cursor, &mut decay_mask, d, dv);
        let l_mb = alloc_linear(&mut cursor, &mut decay_mask, d, 1);
        let l_md = alloc_linear(&mut cursor, &mut decay_mask, d, 1);

        let l_cpos = alloc_linear(&mut cursor, &mut decay_mask, POS_DIM, d);
        let l_sqm = alloc_linear(&mut cursor, &mut decay_mask, d, dk);
        let l_smout = alloc_linear(&mut cursor, &mut decay_mask, dv, d);
        let l_sq = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_chk = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_chv = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let ln_slot = alloc_ln(&mut cursor, &mut decay_mask, d);
        let l_keep = alloc_linear(&mut cursor, &mut decay_mask, d, 1);

        let l_pq = alloc_linear(&mut cursor, &mut decay_mask, POS_DIM, d);
        let l_pqm = alloc_linear(&mut cursor, &mut decay_mask, d, dk);
        let l_pmout = alloc_linear(&mut cursor, &mut decay_mask, dv, d);
        let l_sk = alloc_linear(&mut cursor, &mut decay_mask, POS_DIM, d);

        Self {
            total_params: cursor,
            decay_mask,
            l_in,
            ln_u,
            l_qm,
            l_mout,
            l_q,
            l_k,
            l_v,
            s_att_r,
            s_att_d,
            v_att_pair,
            l_m_proj,
            l_eq_proj,
            l_er_proj,
            l_at_proj,
            l_g_proj,
            l_zu,
            l_zc,
            ln_h,
            l_mk,
            l_mv,
            l_mb,
            l_md,
            l_cpos,
            l_sqm,
            l_smout,
            l_sq,
            l_chk,
            l_chv,
            ln_slot,
            l_keep,
            l_pq,
            l_pqm,
            l_pmout,
            l_sk,
        }
    }
}

#[inline]
fn linear_fwd_span(params: &[f32], span: LinearSpan, x: &[f32], rows: usize) -> Vec<f32> {
    let w = &params[span.w..span.w + span.w_len()];
    let b = &params[span.b..span.b + span.out_dim];
    linalg::linear_fwd(x, w, b, rows, span.in_dim, span.out_dim)
}

#[inline]
fn linear_bwd_span(
    params: &[f32],
    grads: &mut [f32],
    span: LinearSpan,
    x: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    rows: usize,
) {
    let w_len = span.w_len();
    let w = &params[span.w..span.w + w_len];
    let block = &mut grads[span.w..span.w + w_len + span.out_dim];
    let (dw, db) = block.split_at_mut(w_len);
    linalg::linear_bwd(x, w, dy, dx, dw, db, rows, span.in_dim, span.out_dim);
}

#[inline]
fn ln_fwd_span(
    params: &[f32],
    span: LnSpan,
    x: &[f32],
    rows: usize,
) -> (Vec<f32>, LayerNormCache) {
    let gamma = &params[span.g..span.g + span.dim];
    let beta = &params[span.b..span.b + span.dim];
    linalg::layernorm_fwd(x, gamma, beta, rows, span.dim)
}

#[inline]
fn ln_bwd_span(
    params: &[f32],
    grads: &mut [f32],
    span: LnSpan,
    cache: &LayerNormCache,
    dy: &[f32],
    dx: &mut [f32],
    rows: usize,
) {
    let gamma = &params[span.g..span.g + span.dim];
    let block = &mut grads[span.g..span.g + 2 * span.dim];
    let (dg, db) = block.split_at_mut(span.dim);
    linalg::layernorm_bwd(cache, gamma, dy, dx, dg, db, rows, span.dim);
}

fn init_linear(params: &mut [f32], span: LinearSpan, rng: &mut Rng, scale: f32, bias_init: f32) {
    let w_init = rng.xavier_vec(span.out_dim, span.in_dim, scale);
    let w_len = span.w_len();
    params[span.w..span.w + w_len].copy_from_slice(&w_init);
    for slot in &mut params[span.b..span.b + span.out_dim] {
        *slot = bias_init;
    }
}

fn init_ln(params: &mut [f32], span: LnSpan) {
    for slot in &mut params[span.g..span.g + span.dim] {
        *slot = 1.0;
    }
    for slot in &mut params[span.b..span.b + span.dim] {
        *slot = 0.0;
    }
}

/// Pure positional pair basis `phi(i, j)` of dim `PAIR_DIM` for the `(win_len, win_width)` grid.
/// Zero byte content; strictly S_256-invariant.
pub fn build_pair_features(win_len: usize, win_width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; win_len * win_len * PAIR_DIM];
    let w_eff = win_width.max(1);
    let n_rows = win_len.div_ceil(w_eff).max(1);
    let w_denom = win_len.saturating_sub(1).max(1) as f32;
    let c_denom = w_eff.saturating_sub(1).max(1) as f32;
    let r_denom = n_rows.saturating_sub(1).max(1) as f32;
    let w_f = win_len.max(1) as f32;
    let tau = std::f32::consts::TAU;

    for i in 0..win_len {
        let ri = (i / w_eff) as f32;
        let ci = (i % w_eff) as f32;
        for j in 0..win_len {
            let base = (i * win_len + j) * PAIR_DIM;
            let diff = (j as isize - i as isize) as f32;
            let adiff = diff.abs();
            out[base] = diff / w_denom;
            out[base + 1] = adiff / w_denom;
            out[base + 2] = if i == j { 1.0 } else { 0.0 };
            out[base + 3] = if (j as isize - i as isize).abs() == 1 { 1.0 } else { 0.0 };
            out[base + 4] = (tau * diff / w_f).sin();
            out[base + 5] = (tau * diff / w_f).cos();
            out[base + 6] = if n_rows > 1 { ((j / w_eff) as f32 - ri) / r_denom } else { 0.0 };
            out[base + 7] = if w_eff > 1 { ((j % w_eff) as f32 - ci) / c_denom } else { 0.0 };
            out[base + 8] = (tau * diff / 2.0).cos();
            out[base + 9] = (tau * diff / 3.0).cos();
        }
    }
    out
}

/// Row-normalized equality adjacency `P_R[i, j] = m_j * R_ij / max(sum_l m_l * R_il, 1)`.
fn build_eq_norm_adj(rel_mat: &[f32], mask: &[f32], win_len: usize) -> Vec<f32> {
    let mut adj = vec![0.0f32; win_len * win_len];
    for i in 0..win_len {
        if mask[i] <= 0.5 {
            continue;
        }
        let mut deg = 0.0f32;
        for j in 0..win_len {
            if mask[j] > 0.5 && rel_mat[i * win_len + j] > 0.5 {
                deg += 1.0;
            }
        }
        let inv = 1.0 / deg.max(1.0);
        for j in 0..win_len {
            if mask[j] > 0.5 && rel_mat[i * win_len + j] > 0.5 {
                adj[i * win_len + j] = inv;
            }
        }
    }
    adj
}

/// Smooth error perception features per node derived from `DeltaR = R - R_hat_prev`.
fn build_err_features(
    rel_mat: &[f32],
    r_hat_prev: &[f32],
    mask: &[f32],
    win_len: usize,
) -> (Vec<f32>, f32) {
    let mut active = 0.0f32;
    for &m in &mask[..win_len] {
        active += m;
    }
    let inv_d = 1.0 / active.max(1.0);
    let mut feat = vec![0.0f32; win_len * ERR_DIM];
    for i in 0..win_len {
        if mask[i] <= 0.5 {
            continue;
        }
        let mut s_diff = 0.0f32;
        let mut s_sabs = 0.0f32;
        let mut s_rhat = 0.0f32;
        let mut s_sq = 0.0f32;
        for j in 0..win_len {
            if mask[j] <= 0.5 {
                continue;
            }
            let idx = i * win_len + j;
            let rh = r_hat_prev[idx];
            let d = rel_mat[idx] - rh;
            let sq = d * d;
            s_diff += d;
            s_sabs += (sq + EPS_ABS).sqrt();
            s_rhat += rh;
            s_sq += sq;
        }
        let base = i * ERR_DIM;
        feat[base] = s_diff * inv_d;
        feat[base + 1] = s_sabs * inv_d;
        feat[base + 2] = s_rhat * inv_d;
        feat[base + 3] = s_sq * inv_d;
    }
    (feat, inv_d)
}

/// Alive-gated row softmax:
///   `u_norm[i, k] = exp(z[i, k] - max_i) / sum_l alive[l] * exp(z[i, l] - max_i)`
///   `a_probs[i, k] = alive[k] * u_norm[i, k]`
/// Storing `u_norm` yields an exact division-free gradient wrt `alive[k]` even at `alive[k] = 0`.
fn gated_softmax_rows_fwd(
    logits: &[f32],
    alive: &[f32],
    rows: usize,
    cols: usize,
    temp: f32,
) -> (Vec<f32>, Vec<f32>) {
    let inv_t = 1.0 / temp.max(1e-4);
    let mut probs = vec![0.0f32; rows * cols];
    let mut u_norm = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let lr = &logits[r * cols..(r + 1) * cols];
        let pr = &mut probs[r * cols..(r + 1) * cols];
        let ur = &mut u_norm[r * cols..(r + 1) * cols];
        let mut max_v = f32::NEG_INFINITY;
        for c in 0..cols {
            if alive[c] > 0.0 {
                let s = lr[c] * inv_t;
                if s > max_v {
                    max_v = s;
                }
            }
        }
        if !max_v.is_finite() {
            continue;
        }
        let mut sum = 0.0f32;
        for c in 0..cols {
            let e = (lr[c] * inv_t - max_v).exp();
            ur[c] = e;
            sum += alive[c] * e;
        }
        if sum > 0.0 {
            let inv_s = 1.0 / sum;
            for c in 0..cols {
                let u = ur[c] * inv_s;
                ur[c] = u;
                pr[c] = alive[c] * u;
            }
        }
    }
    (probs, u_norm)
}

fn gated_softmax_rows_bwd(
    probs: &[f32],
    u_norm: &[f32],
    dprobs: &[f32],
    dlogits: &mut [f32],
    dalive: &mut [f32],
    rows: usize,
    cols: usize,
    temp: f32,
) {
    let inv_t = 1.0 / temp.max(1e-4);
    for r in 0..rows {
        let pr = &probs[r * cols..(r + 1) * cols];
        let ur = &u_norm[r * cols..(r + 1) * cols];
        let dpr = &dprobs[r * cols..(r + 1) * cols];
        let dlr = &mut dlogits[r * cols..(r + 1) * cols];
        let mut dp = 0.0f32;
        for c in 0..cols {
            dp += pr[c] * dpr[c];
        }
        for c in 0..cols {
            let diff = dpr[c] - dp;
            dlr[c] += pr[c] * diff * inv_t;
            dalive[c] += ur[c] * diff;
        }
    }
}

/// Masked pairwise MSE loss (used for bounded-gradient anti-leak contrastive term).
fn matrix_mse_fwd(pred: &[f32], target: &[f32], mask: &[f32], size: usize) -> (f32, f32) {
    let mut sum = 0.0f32;
    let mut count = 0.0f32;
    for i in 0..size {
        if mask[i] <= 0.5 {
            continue;
        }
        for j in 0..size {
            if mask[j] <= 0.5 {
                continue;
            }
            let d = pred[i * size + j] - target[i * size + j];
            sum += d * d;
            count += 1.0;
        }
    }
    let eff = count.max(1.0);
    (sum / eff, eff)
}

fn matrix_mse_bwd(
    pred: &[f32],
    target: &[f32],
    mask: &[f32],
    d_loss: f32,
    eff_pairs: f32,
    dpred: &mut [f32],
    size: usize,
) {
    let scale = 2.0 * d_loss / eff_pairs;
    for i in 0..size {
        if mask[i] <= 0.5 {
            continue;
        }
        for j in 0..size {
            if mask[j] <= 0.5 {
                continue;
            }
            let idx = i * size + j;
            dpred[idx] += scale * (pred[idx] - target[idx]);
        }
    }
}

/// Count contiguous active conclusion slots (`alive[k] >= 0.5`, min 1).
#[inline]
pub fn count_active_slots(alive: &[f32]) -> usize {
    let mut cnt = 0usize;
    for &a in alive {
        if a >= 0.5 {
            cnt += 1;
        } else {
            break;
        }
    }
    cnt.max(1).min(alive.len())
}

/// Per-step cache saved during forward for exact analytical BPTT (no nested mutable borrows).
pub struct StepCache {
    // Inputs to step
    pub h_prev: Vec<f32>,
    pub m_prev: Vec<f32>,
    pub r_hat_prev: Vec<f32>,

    // Stage A
    pub inv_active: f32,
    pub in_cat: Vec<f32>,
    pub e_in: Vec<f32>,
    pub u_pre: Vec<f32>,
    pub u: Vec<f32>,
    pub ln_u_cache: LayerNormCache,
    pub q_mem: Vec<f32>,
    pub r_mem: Vec<f32>,
    pub m_ctx: Vec<f32>,
    pub q_att: Vec<f32>,
    pub k_att: Vec<f32>,
    pub v_att: Vec<f32>,
    pub attn: Vec<f32>,
    pub att_msg: Vec<f32>,
    pub eq_msg: Vec<f32>,
    pub err_msg: Vec<f32>,
    pub p_delta: Vec<f32>,
    pub g_pool: Vec<f32>,
    pub g_eff: f32,
    pub g_bcast: Vec<f32>,
    pub pre_ff: Vec<f32>,
    pub cand: Vec<f32>,
    pub z_gate: Vec<f32>,
    pub ln_h_cache: LayerNormCache,
    pub h_next: Vec<f32>,

    // Stage B (delta-rule online memory update)
    pub h_pool: Vec<f32>,
    pub h_pool_eff: f32,
    pub k_raw: Vec<f32>,
    pub k_inv_norm: f32,
    pub k_w: Vec<f32>,
    pub v_w: Vec<f32>,
    pub beta: f32,
    pub decay: f32,
    pub m_d: Vec<f32>,
    pub delta: Vec<f32>,
    pub m_next: Vec<f32>,

    // Stage C (conclusion hypothesis head)
    pub s0: Vec<f32>,
    pub sq_m: Vec<f32>,
    pub sm_raw: Vec<f32>,
    pub sm_ctx: Vec<f32>,
    pub sq: Vec<f32>,
    pub hk: Vec<f32>,
    pub hv: Vec<f32>,
    pub b_probs: Vec<f32>,
    pub s_ctx: Vec<f32>,
    pub s_sum: Vec<f32>,
    pub ln_slot_cache: LayerNormCache,
    pub s_slot: Vec<f32>,
    pub keep_p: Vec<f32>,
    pub alive: Vec<f32>,
    pub br_mat: Vec<f32>,
    pub r_soft_c: Vec<f32>,

    // Stage D (anti-leak referential Mold)
    pub pq_raw: Vec<f32>,
    pub pq_m: Vec<f32>,
    pub pm_raw: Vec<f32>,
    pub pm_out: Vec<f32>,
    pub a_q_pre: Vec<f32>,
    pub a_q: Vec<f32>,
    pub a_k: Vec<f32>,
    pub a_probs: Vec<f32>,
    pub a_u_norm: Vec<f32>,
    pub tr_mat: Vec<f32>,
    pub r_hat: Vec<f32>,
}

pub struct ForwardCache {
    pub p_eq: Vec<f32>,
    pub phi_pair: Vec<f32>,
    pub conc_pos_feat: Vec<f32>,
    pub steps: Vec<StepCache>,
}

#[derive(Clone, Debug, Default)]
pub struct LossReport {
    pub total_loss: f32,
    pub final_bce: f32,
    pub final_len_mean: f32,
    pub final_active_conc: usize,
    pub final_contrast_loss: f32,
    pub final_mse_good: f32,
    pub final_mse_bad: f32,
    pub final_ent_b: f32,
    pub final_ent_a: f32,
    pub first_step_bce: f32,
}

#[derive(Clone, Debug)]
pub struct StepTrace {
    pub step: usize,
    pub conc_bytes: Vec<u8>,
    pub conc_src_idx: Vec<usize>,
    pub alive: Vec<f32>,
    pub active_conc_len: usize,
    pub soft_bce: f32,
    pub soft_mse: f32,
    pub discrete_exact_bijection: bool,
    pub discrete_pair_acc: f32,
    pub regen_bytes: Vec<u8>,
    pub r_hat_soft: Vec<f32>,
    pub r_hat_discrete: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct WindowInference {
    pub conc_bytes: Vec<u8>,
    pub conc_src_idx: Vec<usize>,
    pub alive: Vec<f32>,
    pub active_conc_len: usize,
    pub b_probs: Vec<f32>,
    pub a_probs: Vec<f32>,
    pub r_soft_c: Vec<f32>,
    pub r_hat_soft: Vec<f32>,
    pub r_hat_discrete: Vec<f32>,
    pub a_probs_discrete: Vec<f32>,
    pub regen_bytes: Vec<f32>, // unused placeholder avoided below
    pub regen_discrete_bytes: Vec<u8>,
    pub regen_ptrs: Vec<usize>,
    pub m_final: Vec<f32>,
    pub soft_bce: f32,
    pub discrete_exact_bijection: bool,
    pub discrete_pair_acc: f32,
    pub first_conflict_idx: Option<usize>,
    pub step_traces: Vec<StepTrace>,
}

#[derive(Clone, Debug)]
pub struct PhisharpModel {
    pub cfg: ModelConfig,
    pub layout: ParamLayout,
    pub params: Vec<f32>,
}

impl PhisharpModel {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        cfg.validate().expect("invalid ModelConfig");
        let layout = ParamLayout::build(&cfg);
        let mut params = vec![0.0f32; layout.total_params];
        let mut rng = Rng::from_seed(seed);

        init_linear(&mut params, layout.l_in, &mut rng, 1.0, 0.0);
        init_ln(&mut params, layout.ln_u);
        init_linear(&mut params, layout.l_qm, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_mout, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_q, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_k, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_v, &mut rng, 1.0, 0.0);

        params[layout.s_att_r] = 0.5;
        params[layout.s_att_d] = 0.5;
        for i in 0..PAIR_DIM {
            params[layout.v_att_pair + i] = rng.next_normal() * 0.1;
        }

        init_linear(&mut params, layout.l_m_proj, &mut rng, 0.6, 0.0);
        init_linear(&mut params, layout.l_eq_proj, &mut rng, 0.6, 0.0);
        init_linear(&mut params, layout.l_er_proj, &mut rng, 0.6, 0.0);
        init_linear(&mut params, layout.l_at_proj, &mut rng, 0.6, 0.0);
        init_linear(&mut params, layout.l_g_proj, &mut rng, 0.6, 0.0);
        init_linear(&mut params, layout.l_zu, &mut rng, 0.7, 0.0);
        init_linear(&mut params, layout.l_zc, &mut rng, 0.7, 0.0);
        init_ln(&mut params, layout.ln_h);

        init_linear(&mut params, layout.l_mk, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_mv, &mut rng, 0.8, 0.0);
        // Moderate write rate and high retention bias at initialization.
        init_linear(&mut params, layout.l_mb, &mut rng, 0.5, -0.4);
        init_linear(&mut params, layout.l_md, &mut rng, 0.5, 1.6);

        init_linear(&mut params, layout.l_cpos, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_sqm, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_smout, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_sq, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_chk, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_chv, &mut rng, 1.0, 0.0);
        init_ln(&mut params, layout.ln_slot);

        // Initialize cumulative survival gate so roughly half of conc_max starts alive.
        let half_target = (0.5f32).powf(1.0 / ((cfg.conc_max as f32) * 0.55).max(1.0));
        let keep_p0 = half_target.clamp(0.75, 0.96);
        let b_keep_init = (keep_p0 / (1.0 - keep_p0)).ln();
        init_linear(&mut params, layout.l_keep, &mut rng, 0.4, b_keep_init);

        init_linear(&mut params, layout.l_pq, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_pqm, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_pmout, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_sk, &mut rng, 1.0, 0.0);

        Self {
            cfg,
            layout,
            params,
        }
    }

    pub fn from_raw(cfg: ModelConfig, params: Vec<f32>) -> Result<Self, String> {
        cfg.validate()?;
        let layout = ParamLayout::build(&cfg);
        if params.len() != layout.total_params {
            return Err(format!(
                "param count mismatch: expected {}, got {}",
                layout.total_params,
                params.len()
            ));
        }
        Ok(Self {
            cfg,
            layout,
            params,
        })
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.layout.total_params
    }

    pub fn zero_memory(&self) -> Vec<f32> {
        vec![0.0f32; self.cfg.mem_size()]
    }

    pub fn all_params_finite(&self) -> bool {
        self.params.iter().all(|v| v.is_finite())
    }

    /// Evaluate ONLY the anti-leak referential Mold given a memory matrix `m_mem`,
    /// survival gate `alive`, and any conclusion equality matrix `r_c` (soft, discrete,
    /// or corrupted for ablation diagnostics). Returns `(a_probs, r_hat)`.
    pub fn eval_mold_external(&self, m_mem: &[f32], alive: &[f32], r_c: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let d = self.cfg.h_dim;
        let dk = self.cfg.mem_dk;
        let dv = self.cfg.mem_dv;
        let pos_feat = build_pos_features(w, self.cfg.win_width, w);
        let conc_pos = build_pos_features(lc, lc, lc);
        let (a_probs, _u, _tr, r_hat, _pq, _pqm, _pmr, _pmo, _aqp, _aq, _ak) =
            self.mold_fwd(&pos_feat, &conc_pos, m_mem, alive, r_c, w, lc, d, dk, dv);
        (a_probs, r_hat)
    }

    #[allow(clippy::too_many_arguments)]
    fn mold_fwd(
        &self,
        pos_feat: &[f32],
        conc_pos_feat: &[f32],
        m_mem: &[f32],
        alive: &[f32],
        r_c: &[f32],
        w: usize,
        lc: usize,
        d: usize,
        dk: usize,
        dv: usize,
    ) -> (
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
    ) {
        let p = &self.params;
        let lay = &self.layout;
        let pq_raw = linear_fwd_span(p, lay.l_pq, pos_feat, w);
        let pq_m_pre = linear_fwd_span(p, lay.l_pqm, &pq_raw, w);
        let pq_m = linalg::tanh_vec(&pq_m_pre);
        let pm_raw = linalg::matmul_nn_fwd(&pq_m, m_mem, w, dk, dv);
        let pm_out = linear_fwd_span(p, lay.l_pmout, &pm_raw, w);
        let a_q_pre = linalg::vec_add(&pq_raw, &pm_out);
        let a_q = linalg::silu_vec(&a_q_pre);
        let a_k = linear_fwd_span(p, lay.l_sk, conc_pos_feat, lc);
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let mut a_logits = linalg::matmul_nt_fwd(&a_q, &a_k, w, d, lc);
        linalg::vec_scale(&mut a_logits, inv_sqrt_d);
        let (a_probs, a_u_norm) = gated_softmax_rows_fwd(&a_logits, alive, w, lc, self.cfg.temp_mold);
        let tr_mat = linalg::matmul_nn_fwd(&a_probs, r_c, w, lc, lc);
        let r_hat = linalg::matmul_nt_fwd(&tr_mat, &a_probs, w, lc, w);
        (
            a_probs, a_u_norm, tr_mat, r_hat, pq_raw, pq_m, pm_raw, pm_out, a_q_pre, a_q, a_k,
        )
    }

    /// Execute all `n_steps` reflexive iterations and cache every activation for exact BPTT.
    pub fn forward_cache(&self, enc: &EncodedWindow, m_init: &[f32]) -> ForwardCache {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let d = self.cfg.h_dim;
        let dk = self.cfg.mem_dk;
        let dv = self.cfg.mem_dv;
        let p = &self.params;
        let lay = &self.layout;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        let p_eq = build_eq_norm_adj(&enc.rel_mat, &enc.mask, w);
        let phi_pair = build_pair_features(w, self.cfg.win_width);
        let conc_pos_feat = build_pos_features(lc, lc, lc);

        let mut h_prev = vec![0.0f32; w * d];
        let mut m_prev = m_init[..dk * dv].to_vec();
        let mut r_hat_prev = vec![0.0f32; w * w];
        let mut steps = Vec::with_capacity(self.cfg.n_steps);

        for _step_idx in 0..self.cfg.n_steps {
            // --- Stage A: reflexive perception + online memory read + graph/attention ---
            let (err_feat, inv_active) = build_err_features(&enc.rel_mat, &r_hat_prev, &enc.mask, w);
            let mut in_cat = vec![0.0f32; w * IN_RAW_DIM];
            for i in 0..w {
                let dst = i * IN_RAW_DIM;
                in_cat[dst..dst + REL_DIM].copy_from_slice(&enc.node_rel[i * REL_DIM..(i + 1) * REL_DIM]);
                in_cat[dst + REL_DIM..dst + REL_DIM + POS_DIM]
                    .copy_from_slice(&enc.pos_feat[i * POS_DIM..(i + 1) * POS_DIM]);
                in_cat[dst + REL_DIM + POS_DIM..dst + IN_RAW_DIM]
                    .copy_from_slice(&err_feat[i * ERR_DIM..(i + 1) * ERR_DIM]);
            }
            let e_in = linear_fwd_span(p, lay.l_in, &in_cat, w);
            let u_pre = linalg::vec_add(&e_in, &h_prev);
            let (u, ln_u_cache) = ln_fwd_span(p, lay.ln_u, &u_pre, w);

            // Read online matrix memory M_prev
            let q_mem_pre = linear_fwd_span(p, lay.l_qm, &u, w);
            let q_mem = linalg::tanh_vec(&q_mem_pre);
            let r_mem = linalg::matmul_nn_fwd(&q_mem, &m_prev, w, dk, dv);
            let m_ctx = linear_fwd_span(p, lay.l_mout, &r_mem, w);

            // Equality-class aggregation: P_eq * u
            let eq_msg = linalg::matmul_nn_fwd(&p_eq, &u, w, w, d);

            // Direct reflexive error-graph aggregation: P_Delta * u
            let mut p_delta = vec![0.0f32; w * w];
            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    continue;
                }
                for j in 0..w {
                    if enc.mask[j] <= 0.5 {
                        continue;
                    }
                    let idx = i * w + j;
                    p_delta[idx] = inv_active * (enc.rel_mat[idx] - r_hat_prev[idx]);
                }
            }
            let err_msg = linalg::matmul_nn_fwd(&p_delta, &u, w, w, d);

            // Relational self-attention with learned R, DeltaR, and relative-position biases
            let q_att = linear_fwd_span(p, lay.l_q, &u, w);
            let k_att = linear_fwd_span(p, lay.l_k, &u, w);
            let v_att = linear_fwd_span(p, lay.l_v, &u, w);
            let mut att_logits = linalg::matmul_nt_fwd(&q_att, &k_att, w, d, w);
            let wr = p[lay.s_att_r];
            let wd = p[lay.s_att_d];
            let wpair = &p[lay.v_att_pair..lay.v_att_pair + PAIR_DIM];
            for i in 0..w {
                for j in 0..w {
                    let idx = i * w + j;
                    let delta_r = enc.rel_mat[idx] - r_hat_prev[idx];
                    let phi = &phi_pair[idx * PAIR_DIM..(idx + 1) * PAIR_DIM];
                    let mut p_bias = 0.0f32;
                    for q in 0..PAIR_DIM {
                        p_bias += wpair[q] * phi[q];
                    }
                    att_logits[idx] = att_logits[idx] * inv_sqrt_d + wr * enc.rel_mat[idx] + wd * delta_r + p_bias;
                }
            }
            let attn = linalg::softmax_rows_masked_fwd(&att_logits, &enc.mask, w, w, 1.0);
            let mut att_msg = linalg::matmul_nn_fwd(&attn, &v_att, w, w, d);
            for i in 0..w {
                let mi = enc.mask[i];
                if mi == 0.0 {
                    for c in 0..d {
                        att_msg[i * d + c] = 0.0;
                    }
                }
            }

            // Global mean context
            let (g_pool, g_eff) = linalg::masked_mean_pool_fwd(&u, &enc.mask, w, d);
            let mut g_bcast = vec![0.0f32; w * d];
            for i in 0..w {
                g_bcast[i * d..(i + 1) * d].copy_from_slice(&g_pool);
            }

            let pm = linear_fwd_span(p, lay.l_m_proj, &m_ctx, w);
            let peq = linear_fwd_span(p, lay.l_eq_proj, &eq_msg, w);
            let per = linear_fwd_span(p, lay.l_er_proj, &err_msg, w);
            let pat = linear_fwd_span(p, lay.l_at_proj, &att_msg, w);
            let pg = linear_fwd_span(p, lay.l_g_proj, &g_bcast, w);

            let mut pre_ff = vec![0.0f32; w * d];
            for i in 0..(w * d) {
                pre_ff[i] = pm[i] + peq[i] + per[i] + pat[i] + pg[i];
            }
            let cand = linalg::silu_vec(&pre_ff);

            // Gated residual workspace update + LayerNorm
            let zu = linear_fwd_span(p, lay.l_zu, &u, w);
            let zc = linear_fwd_span(p, lay.l_zc, &cand, w);
            let z_pre = linalg::vec_add(&zu, &zc);
            let z_gate = linalg::sigmoid_vec(&z_pre);
            let mut h_raw = vec![0.0f32; w * d];
            for i in 0..(w * d) {
                h_raw[i] = h_prev[i] + z_gate[i] * (cand[i] - h_prev[i]);
            }
            let (mut h_next, ln_h_cache) = ln_fwd_span(p, lay.ln_h, &h_raw, w);
            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    for c in 0..d {
                        h_next[i * d + c] = 0.0;
                    }
                }
            }

            // --- Stage B: Online matrix memory delta-rule update ---
            let (h_pool, h_pool_eff) = linalg::masked_mean_pool_fwd(&h_next, &enc.mask, w, d);
            let k_raw = linear_fwd_span(p, lay.l_mk, &h_pool, 1);
            let k_inv_norm = 1.0 / (linalg::dot(&k_raw, &k_raw) + EPS_NORM).sqrt();
            let k_w: Vec<f32> = k_raw.iter().map(|&v| v * k_inv_norm).collect();
            let v_pre = linear_fwd_span(p, lay.l_mv, &h_pool, 1);
            let v_w = linalg::tanh_vec(&v_pre);
            let beta_pre = linear_fwd_span(p, lay.l_mb, &h_pool, 1);
            let beta = linalg::sigmoid(beta_pre[0]);
            let dec_pre = linear_fwd_span(p, lay.l_md, &h_pool, 1);
            let decay = linalg::sigmoid(dec_pre[0]);

            let mut m_d = vec![0.0f32; dk * dv];
            for idx in 0..(dk * dv) {
                m_d[idx] = decay * m_prev[idx];
            }
            let mut v_old = vec![0.0f32; dv];
            for i in 0..dk {
                let ki = k_w[i];
                for j in 0..dv {
                    v_old[j] += ki * m_d[i * dv + j];
                }
            }
            let mut delta = vec![0.0f32; dv];
            for j in 0..dv {
                delta[j] = v_w[j] - v_old[j];
            }
            let mut m_next = m_d.clone();
            for i in 0..dk {
                let bk = beta * k_w[i];
                for j in 0..dv {
                    m_next[i * dv + j] += bk * delta[j];
                }
            }

            // --- Stage C: Conclusion hypothesis head + pointer B + alive gate ---
            let s0 = linear_fwd_span(p, lay.l_cpos, &conc_pos_feat, lc);
            let sq_m_pre = linear_fwd_span(p, lay.l_sqm, &s0, lc);
            let sq_m = linalg::tanh_vec(&sq_m_pre);
            let sm_raw = linalg::matmul_nn_fwd(&sq_m, &m_next, lc, dk, dv);
            let sm_ctx = linear_fwd_span(p, lay.l_smout, &sm_raw, lc);

            let sq = linear_fwd_span(p, lay.l_sq, &s0, lc);
            let hk = linear_fwd_span(p, lay.l_chk, &h_next, w);
            let hv = linear_fwd_span(p, lay.l_chv, &h_next, w);
            let mut b_logits = linalg::matmul_nt_fwd(&sq, &hk, lc, d, w);
            linalg::vec_scale(&mut b_logits, inv_sqrt_d);
            let b_probs = linalg::softmax_rows_masked_fwd(&b_logits, &enc.mask, lc, w, self.cfg.temp_ptr);
            let s_ctx = linalg::matmul_nn_fwd(&b_probs, &hv, lc, w, d);
            let s_sum = linalg::vec_add(&s_ctx, &sm_ctx);
            let s_act = linalg::silu_vec(&s_sum);
            let s_pre_ln = linalg::vec_add(&s0, &s_act);
            let (s_slot, ln_slot_cache) = ln_fwd_span(p, lay.ln_slot, &s_pre_ln, lc);

            let keep_pre = linear_fwd_span(p, lay.l_keep, &s_slot, lc);
            let mut keep_p = vec![1.0f32; lc];
            let mut alive = vec![1.0f32; lc];
            for k in 1..lc {
                keep_p[k] = linalg::sigmoid(keep_pre[k]);
                alive[k] = alive[k - 1] * keep_p[k];
            }

            // Differentiable expected conclusion equality matrix: R_soft(C) = B * R(E) * B^T
            let br_mat = linalg::matmul_nn_fwd(&b_probs, &enc.rel_mat, lc, w, w);
            let r_soft_c = linalg::matmul_nt_fwd(&br_mat, &b_probs, lc, w, lc);

            // --- Stage D: Anti-leak referential Mold ---
            let (
                a_probs,
                a_u_norm,
                tr_mat,
                r_hat,
                pq_raw,
                pq_m,
                pm_raw,
                pm_out,
                a_q_pre,
                a_q,
                a_k,
            ) = self.mold_fwd(&enc.pos_feat, &conc_pos_feat, &m_next, &alive, &r_soft_c, w, lc, d, dk, dv);

            let next_h_in = h_next.clone();
            let next_m_in = m_next.clone();
            let next_r_hat_in = r_hat.clone();

            steps.push(StepCache {
                h_prev,
                m_prev,
                r_hat_prev,
                inv_active,
                in_cat,
                e_in,
                u_pre,
                u,
                ln_u_cache,
                q_mem,
                r_mem,
                m_ctx,
                q_att,
                k_att,
                v_att,
                attn,
                att_msg,
                eq_msg,
                err_msg,
                p_delta,
                g_pool,
                g_eff,
                g_bcast,
                pre_ff,
                cand,
                z_gate,
                ln_h_cache,
                h_next,
                h_pool,
                h_pool_eff,
                k_raw,
                k_inv_norm,
                k_w,
                v_w,
                beta,
                decay,
                m_d,
                delta,
                m_next,
                s0,
                sq_m,
                sm_raw,
                sm_ctx,
                sq,
                hk,
                hv,
                b_probs,
                s_ctx,
                s_sum,
                ln_slot_cache,
                s_slot,
                keep_p,
                alive,
                br_mat,
                r_soft_c,
                pq_raw,
                pq_m,
                pm_raw,
                pm_out,
                a_q_pre,
                a_q,
                a_k,
                a_probs,
                a_u_norm,
                tr_mat,
                r_hat,
            });

            h_prev = next_h_in;
            m_prev = next_m_in;
            r_hat_prev = next_r_hat_in;
        }

        ForwardCache {
            p_eq,
            phi_pair,
            conc_pos_feat,
            steps,
        }
    }

    /// Sample one corrupted `R(C_bad)` matrix per reflexive step for anti-leak contrastive loss.
    /// Holding these fixed across `+eps`/`-eps` evaluations enables exact finite-diff checks.
    pub fn sample_bad_rels(&self, cache: &ForwardCache, rng: &mut Rng) -> Vec<Vec<f32>> {
        let lc = self.cfg.conc_max;
        let mut out = Vec::with_capacity(cache.steps.len());
        for st in &cache.steps {
            let k_act = count_active_slots(&st.alive);
            out.push(corrupt_conclusion_rel(&st.r_soft_c, lc, k_act, rng));
        }
        out
    }

    fn step_loss_weight(&self, step_idx: usize) -> f32 {
        let n = self.cfg.n_steps;
        let dist = (n - 1 - step_idx) as i32;
        if dist == 0 {
            1.0
        } else if self.cfg.step_loss_decay <= 0.0 {
            0.0
        } else {
            self.cfg.step_loss_decay.powi(dist)
        }
    }

    /// Compute the scalar episode loss matching `loss_and_grads_fixed` exactly (no backward pass).
    pub fn loss_only_fixed(
        &self,
        enc: &EncodedWindow,
        m_init: &[f32],
        bad_rels: Option<&[Vec<f32>]>,
    ) -> f32 {
        if enc.active_len == 0 {
            return 0.0;
        }
        let cache = self.forward_cache(enc, m_init);
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let ones_lc = vec![1.0f32; lc];
        let mut total = 0.0f32;

        for (t, st) in cache.steps.iter().enumerate() {
            let sw = self.step_loss_weight(t);
            if sw == 0.0 {
                continue;
            }
            let (bce, _) = linalg::matrix_bce_fwd(&st.r_hat, &enc.rel_mat, &enc.mask, w);
            let mean_alive: f32 = st.alive.iter().sum::<f32>() / (lc as f32);
            let (ent_b, _) = linalg::row_entropy_fwd(&st.b_probs, &ones_lc, &enc.mask, lc, w);
            let (ent_a, _) = linalg::row_entropy_fwd(&st.a_probs, &enc.mask, &ones_lc, w, lc);

            let mut c_loss = 0.0f32;
            if let Some(brs) = bad_rels
                && self.cfg.contrast_weight > 0.0
                && enc.distinct_count >= 2
                && count_active_slots(&st.alive) >= 2
            {
                let tr_bad = linalg::matmul_nn_fwd(&st.a_probs, &brs[t], w, lc, lc);
                let r_hat_bad = linalg::matmul_nt_fwd(&tr_bad, &st.a_probs, w, lc, w);
                let (mse_good, _) = matrix_mse_fwd(&st.r_hat, &enc.rel_mat, &enc.mask, w);
                let (mse_bad, _) = matrix_mse_fwd(&r_hat_bad, &enc.rel_mat, &enc.mask, w);
                let gap = mse_bad - mse_good;
                if gap < self.cfg.contrast_margin {
                    c_loss = self.cfg.contrast_weight * (self.cfg.contrast_margin - gap);
                }
            }

            total += sw
                * (bce
                    + self.cfg.len_penalty * mean_alive
                    + self.cfg.ent_b_weight * ent_b
                    + self.cfg.ent_a_weight * ent_a
                    + c_loss);
        }
        total
    }

    /// Full forward + exact analytical BPTT accumulating into `grads_out`.
    /// Callers must zero `grads_out` before the first example of a batch.
    pub fn loss_and_grads_fixed(
        &self,
        enc: &EncodedWindow,
        m_init: &[f32],
        bad_rels: Option<&[Vec<f32>]>,
        grads_out: &mut [f32],
    ) -> LossReport {
        assert_eq!(grads_out.len(), self.layout.total_params);
        if enc.active_len == 0 {
            return LossReport::default();
        }
        let cache = self.forward_cache(enc, m_init);
        self.backward_from_cache(enc, &cache, bad_rels, grads_out)
    }

    /// Convenience training helper: runs forward, samples fresh `R(C_bad)` using `rng`,
    /// then accumulates exact analytical gradients into `grads_out`.
    pub fn loss_and_grads_train(
        &self,
        enc: &EncodedWindow,
        m_init: &[f32],
        rng: &mut Rng,
        grads_out: &mut [f32],
    ) -> LossReport {
        assert_eq!(grads_out.len(), self.layout.total_params);
        if enc.active_len == 0 {
            return LossReport::default();
        }
        let cache = self.forward_cache(enc, m_init);
        let bad_rels = if self.cfg.contrast_weight > 0.0 && enc.distinct_count >= 2 {
            Some(self.sample_bad_rels(&cache, rng))
        } else {
            None
        };
        self.backward_from_cache(enc, &cache, bad_rels.as_deref(), grads_out)
    }

    fn backward_from_cache(
        &self,
        enc: &EncodedWindow,
        cache: &ForwardCache,
        bad_rels: Option<&[Vec<f32>]>,
        grads: &mut [f32],
    ) -> LossReport {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let d = self.cfg.h_dim;
        let dk = self.cfg.mem_dk;
        let dv = self.cfg.mem_dv;
        let p = &self.params;
        let lay = &self.layout;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let ones_lc = vec![1.0f32; lc];

        let mut report = LossReport::default();
        let mut d_h_next = vec![0.0f32; w * d];
        let mut d_m_next = vec![0.0f32; dk * dv];
        let mut d_r_hat_next = vec![0.0f32; w * w];

        let last_idx = cache.steps.len() - 1;
        for t in (0..cache.steps.len()).rev() {
            let st = &cache.steps[t];
            let sw = self.step_loss_weight(t);

            let mut d_r_hat = d_r_hat_next;
            let mut d_alive = vec![0.0f32; lc];
            let mut d_b_probs = vec![0.0f32; lc * w];
            let mut d_a_probs = vec![0.0f32; w * lc];

            if sw > 0.0 {
                let (bce, eff_pairs) = linalg::matrix_bce_fwd(&st.r_hat, &enc.rel_mat, &enc.mask, w);
                let mean_alive: f32 = st.alive.iter().sum::<f32>() / (lc as f32);
                let (ent_b, eff_b_rows) = linalg::row_entropy_fwd(&st.b_probs, &ones_lc, &enc.mask, lc, w);
                let (ent_a, eff_a_rows) = linalg::row_entropy_fwd(&st.a_probs, &enc.mask, &ones_lc, w, lc);

                linalg::matrix_bce_bwd(&st.r_hat, &enc.rel_mat, &enc.mask, sw, eff_pairs, &mut d_r_hat, w);

                let len_grad = sw * self.cfg.len_penalty / (lc as f32);
                for slot in d_alive.iter_mut().skip(1) {
                    *slot += len_grad;
                }

                if self.cfg.ent_b_weight > 0.0 {
                    linalg::row_entropy_bwd(
                        &st.b_probs,
                        &ones_lc,
                        &enc.mask,
                        sw * self.cfg.ent_b_weight,
                        eff_b_rows,
                        &mut d_b_probs,
                        lc,
                        w,
                    );
                }
                if self.cfg.ent_a_weight > 0.0 {
                    linalg::row_entropy_bwd(
                        &st.a_probs,
                        &enc.mask,
                        &ones_lc,
                        sw * self.cfg.ent_a_weight,
                        eff_a_rows,
                        &mut d_a_probs,
                        w,
                        lc,
                    );
                }

                let mut c_loss = 0.0f32;
                let mut mse_good = 0.0f32;
                let mut mse_bad = 0.0f32;
                if let Some(brs) = bad_rels
                    && self.cfg.contrast_weight > 0.0
                    && enc.distinct_count >= 2
                    && count_active_slots(&st.alive) >= 2
                {
                    let r_bad = &brs[t];
                    let tr_bad = linalg::matmul_nn_fwd(&st.a_probs, r_bad, w, lc, lc);
                    let r_hat_bad = linalg::matmul_nt_fwd(&tr_bad, &st.a_probs, w, lc, w);
                    let (mg, eff_m) = matrix_mse_fwd(&st.r_hat, &enc.rel_mat, &enc.mask, w);
                    let (mb, _) = matrix_mse_fwd(&r_hat_bad, &enc.rel_mat, &enc.mask, w);
                    mse_good = mg;
                    mse_bad = mb;
                    let gap = mb - mg;
                    if gap < self.cfg.contrast_margin {
                        let cw = sw * self.cfg.contrast_weight;
                        c_loss = self.cfg.contrast_weight * (self.cfg.contrast_margin - gap);
                        matrix_mse_bwd(&st.r_hat, &enc.rel_mat, &enc.mask, cw, eff_m, &mut d_r_hat, w);
                        let mut d_r_hat_bad = vec![0.0f32; w * w];
                        matrix_mse_bwd(&r_hat_bad, &enc.rel_mat, &enc.mask, -cw, eff_m, &mut d_r_hat_bad, w);
                        let mut d_tr_bad = vec![0.0f32; w * lc];
                        linalg::matmul_nt_bwd(&tr_bad, &st.a_probs, &d_r_hat_bad, &mut d_tr_bad, &mut d_a_probs, w, lc, w);
                        let mut d_r_bad_ignore = vec![0.0f32; lc * lc];
                        linalg::matmul_nn_bwd(&st.a_probs, r_bad, &d_tr_bad, &mut d_a_probs, &mut d_r_bad_ignore, w, lc, lc);
                    }
                }

                report.total_loss += sw
                    * (bce
                        + self.cfg.len_penalty * mean_alive
                        + self.cfg.ent_b_weight * ent_b
                        + self.cfg.ent_a_weight * ent_a
                        + c_loss);
                if t == 0 {
                    report.first_step_bce = bce;
                }
                if t == last_idx {
                    report.final_bce = bce;
                    report.final_len_mean = mean_alive;
                    report.final_active_conc = count_active_slots(&st.alive);
                    report.final_contrast_loss = c_loss;
                    report.final_mse_good = mse_good;
                    report.final_mse_bad = mse_bad;
                    report.final_ent_b = ent_b;
                    report.final_ent_a = ent_a;
                }
            } else if t == 0 {
                let (bce0, _) = linalg::matrix_bce_fwd(&st.r_hat, &enc.rel_mat, &enc.mask, w);
                report.first_step_bce = bce0;
            }

            // --- Stage D backward (Mold) ---
            let mut d_tr = vec![0.0f32; w * lc];
            linalg::matmul_nt_bwd(&st.tr_mat, &st.a_probs, &d_r_hat, &mut d_tr, &mut d_a_probs, w, lc, w);
            let mut d_r_soft_c = vec![0.0f32; lc * lc];
            linalg::matmul_nn_bwd(&st.a_probs, &st.r_soft_c, &d_tr, &mut d_a_probs, &mut d_r_soft_c, w, lc, lc);

            let mut d_a_logits = vec![0.0f32; w * lc];
            gated_softmax_rows_bwd(
                &st.a_probs,
                &st.a_u_norm,
                &d_a_probs,
                &mut d_a_logits,
                &mut d_alive,
                w,
                lc,
                self.cfg.temp_mold,
            );
            linalg::vec_scale(&mut d_a_logits, inv_sqrt_d);

            let mut d_a_q = vec![0.0f32; w * d];
            let mut d_a_k = vec![0.0f32; lc * d];
            linalg::matmul_nt_bwd(&st.a_q, &st.a_k, &d_a_logits, &mut d_a_q, &mut d_a_k, w, d, lc);

            let mut d_conc_pos_unused = vec![0.0f32; lc * POS_DIM];
            linear_bwd_span(p, grads, lay.l_sk, &cache.conc_pos_feat, &d_a_k, &mut d_conc_pos_unused, lc);

            let mut d_a_q_pre = vec![0.0f32; w * d];
            linalg::silu_bwd_add(&st.a_q_pre, &d_a_q, &mut d_a_q_pre);

            let mut d_pq_raw = d_a_q_pre.clone();
            let mut d_pm_raw = vec![0.0f32; w * dv];
            linear_bwd_span(p, grads, lay.l_pmout, &st.pm_raw, &d_a_q_pre, &mut d_pm_raw, w);

            let mut d_pq_m = vec![0.0f32; w * dk];
            linalg::matmul_nn_bwd(&st.pq_m, &st.m_next, &d_pm_raw, &mut d_pq_m, &mut d_m_next, w, dk, dv);

            let mut d_pq_m_pre = vec![0.0f32; w * dk];
            linalg::tanh_bwd_add(&st.pq_m, &d_pq_m, &mut d_pq_m_pre);
            linear_bwd_span(p, grads, lay.l_pqm, &st.pq_raw, &d_pq_m_pre, &mut d_pq_raw, w);

            let mut d_pos_unused = vec![0.0f32; w * POS_DIM];
            linear_bwd_span(p, grads, lay.l_pq, &enc.pos_feat, &d_pq_raw, &mut d_pos_unused, w);

            // --- Stage C backward (Conclusion head) ---
            let mut d_br = vec![0.0f32; lc * w];
            linalg::matmul_nt_bwd(&st.br_mat, &st.b_probs, &d_r_soft_c, &mut d_br, &mut d_b_probs, lc, w, lc);
            // br_mat = b_probs * R(E) -> d_b_probs += d_br * R(E)^T
            for k in 0..lc {
                for j in 0..w {
                    let mut acc = 0.0f32;
                    for q in 0..w {
                        acc += d_br[k * w + q] * enc.rel_mat[j * w + q];
                    }
                    d_b_probs[k * w + j] += acc;
                }
            }

            // Cumulative alive product backward: alive[k] = alive[k - 1] * keep_p[k]
            let mut d_keep_pre = vec![0.0f32; lc];
            let mut carry = 0.0f32;
            for k in (1..lc).rev() {
                let g = d_alive[k] + carry;
                let dk_p = g * st.alive[k - 1];
                d_keep_pre[k] = linalg::sigmoid_bwd(st.keep_p[k], dk_p);
                carry = g * st.keep_p[k];
            }

            let mut d_s_slot = vec![0.0f32; lc * d];
            linear_bwd_span(p, grads, lay.l_keep, &st.s_slot, &d_keep_pre, &mut d_s_slot, lc);

            let mut d_s_pre_ln = vec![0.0f32; lc * d];
            ln_bwd_span(p, grads, lay.ln_slot, &st.ln_slot_cache, &d_s_slot, &mut d_s_pre_ln, lc);

            let mut d_s0 = d_s_pre_ln.clone();
            let mut d_s_sum = vec![0.0f32; lc * d];
            linalg::silu_bwd_add(&st.s_sum, &d_s_pre_ln, &mut d_s_sum);

            let mut d_hv = vec![0.0f32; w * d];
            linalg::matmul_nn_bwd(&st.b_probs, &st.hv, &d_s_sum, &mut d_b_probs, &mut d_hv, lc, w, d);

            let mut d_b_logits = vec![0.0f32; lc * w];
            linalg::softmax_rows_masked_bwd(
                &st.b_probs,
                &enc.mask,
                &d_b_probs,
                &mut d_b_logits,
                lc,
                w,
                self.cfg.temp_ptr,
            );
            linalg::vec_scale(&mut d_b_logits, inv_sqrt_d);

            let mut d_sq = vec![0.0f32; lc * d];
            let mut d_hk = vec![0.0f32; w * d];
            linalg::matmul_nt_bwd(&st.sq, &st.hk, &d_b_logits, &mut d_sq, &mut d_hk, lc, d, w);

            linear_bwd_span(p, grads, lay.l_chv, &st.h_next, &d_hv, &mut d_h_next, w);
            linear_bwd_span(p, grads, lay.l_chk, &st.h_next, &d_hk, &mut d_h_next, w);
            linear_bwd_span(p, grads, lay.l_sq, &st.s0, &d_sq, &mut d_s0, lc);

            let mut d_sm_raw = vec![0.0f32; lc * dv];
            linear_bwd_span(p, grads, lay.l_smout, &st.sm_raw, &d_s_sum, &mut d_sm_raw, lc);
            let mut d_sq_m = vec![0.0f32; lc * dk];
            linalg::matmul_nn_bwd(&st.sq_m, &st.m_next, &d_sm_raw, &mut d_sq_m, &mut d_m_next, lc, dk, dv);
            let mut d_sq_m_pre = vec![0.0f32; lc * dk];
            linalg::tanh_bwd_add(&st.sq_m, &d_sq_m, &mut d_sq_m_pre);
            linear_bwd_span(p, grads, lay.l_sqm, &st.s0, &d_sq_m_pre, &mut d_s0, lc);
            linear_bwd_span(p, grads, lay.l_cpos, &cache.conc_pos_feat, &d_s0, &mut d_conc_pos_unused, lc);

            // --- Stage B backward (Delta-rule online matrix memory update) ---
            let mut d_m_d = d_m_next.clone();
            let mut d_beta = 0.0f32;
            let mut d_k_w = vec![0.0f32; dk];
            let mut d_delta = vec![0.0f32; dv];
            for i in 0..dk {
                for j in 0..dv {
                    let g = d_m_next[i * dv + j];
                    d_beta += g * st.k_w[i] * st.delta[j];
                    d_k_w[i] += st.beta * g * st.delta[j];
                    d_delta[j] += st.beta * g * st.k_w[i];
                }
            }
            let d_v_w = d_delta.clone();
            for i in 0..dk {
                let ki = st.k_w[i];
                for j in 0..dv {
                    let dv_old_j = -d_delta[j];
                    d_m_d[i * dv + j] += ki * dv_old_j;
                    d_k_w[i] += st.m_d[i * dv + j] * dv_old_j;
                }
            }

            let mut d_decay = 0.0f32;
            let mut d_m_prev = vec![0.0f32; dk * dv];
            for idx in 0..(dk * dv) {
                d_decay += d_m_d[idx] * st.m_prev[idx];
                d_m_prev[idx] += st.decay * d_m_d[idx];
            }

            // Unit-sphere key normalization backward
            let d_kw_dot_kw = linalg::dot(&d_k_w, &st.k_w);
            let mut d_k_raw = vec![0.0f32; dk];
            for i in 0..dk {
                d_k_raw[i] = st.k_inv_norm * (d_k_w[i] - st.k_w[i] * d_kw_dot_kw);
            }
            let mut d_v_pre = vec![0.0f32; dv];
            linalg::tanh_bwd_add(&st.v_w, &d_v_w, &mut d_v_pre);
            let d_beta_pre = [linalg::sigmoid_bwd(st.beta, d_beta)];
            let d_dec_pre = [linalg::sigmoid_bwd(st.decay, d_decay)];

            let mut d_h_pool = vec![0.0f32; d];
            linear_bwd_span(p, grads, lay.l_md, &st.h_pool, &d_dec_pre, &mut d_h_pool, 1);
            linear_bwd_span(p, grads, lay.l_mb, &st.h_pool, &d_beta_pre, &mut d_h_pool, 1);
            linear_bwd_span(p, grads, lay.l_mv, &st.h_pool, &d_v_pre, &mut d_h_pool, 1);
            linear_bwd_span(p, grads, lay.l_mk, &st.h_pool, &d_k_raw, &mut d_h_pool, 1);

            linalg::masked_mean_pool_bwd(&enc.mask, st.h_pool_eff, &d_h_pool, &mut d_h_next, w, d);

            // --- Stage A backward ---
            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    for c in 0..d {
                        d_h_next[i * d + c] = 0.0;
                    }
                }
            }
            let mut d_h_raw = vec![0.0f32; w * d];
            ln_bwd_span(p, grads, lay.ln_h, &st.ln_h_cache, &d_h_next, &mut d_h_raw, w);

            let mut d_h_prev = vec![0.0f32; w * d];
            let mut d_cand = vec![0.0f32; w * d];
            let mut d_z_gate = vec![0.0f32; w * d];
            for idx in 0..(w * d) {
                let g = d_h_raw[idx];
                let z = st.z_gate[idx];
                d_h_prev[idx] += g * (1.0 - z);
                d_cand[idx] += g * z;
                d_z_gate[idx] += g * (st.cand[idx] - st.h_prev[idx]);
            }

            let mut d_z_pre = vec![0.0f32; w * d];
            linalg::sigmoid_bwd_add(&st.z_gate, &d_z_gate, &mut d_z_pre);
            let mut d_u = vec![0.0f32; w * d];
            linear_bwd_span(p, grads, lay.l_zu, &st.u, &d_z_pre, &mut d_u, w);
            linear_bwd_span(p, grads, lay.l_zc, &st.cand, &d_z_pre, &mut d_cand, w);

            let mut d_pre_ff = vec![0.0f32; w * d];
            linalg::silu_bwd_add(&st.pre_ff, &d_cand, &mut d_pre_ff);

            let mut d_m_ctx = vec![0.0f32; w * d];
            let mut d_eq_msg = vec![0.0f32; w * d];
            let mut d_err_msg = vec![0.0f32; w * d];
            let mut d_att_msg = vec![0.0f32; w * d];
            let mut d_g_bcast = vec![0.0f32; w * d];

            linear_bwd_span(p, grads, lay.l_g_proj, &st.g_bcast, &d_pre_ff, &mut d_g_bcast, w);
            linear_bwd_span(p, grads, lay.l_at_proj, &st.att_msg, &d_pre_ff, &mut d_att_msg, w);
            linear_bwd_span(p, grads, lay.l_er_proj, &st.err_msg, &d_pre_ff, &mut d_err_msg, w);
            linear_bwd_span(p, grads, lay.l_eq_proj, &st.eq_msg, &d_pre_ff, &mut d_eq_msg, w);
            linear_bwd_span(p, grads, lay.l_m_proj, &st.m_ctx, &d_pre_ff, &mut d_m_ctx, w);

            // Global mean pool backward
            let mut d_g_pool = vec![0.0f32; d];
            for i in 0..w {
                for c in 0..d {
                    d_g_pool[c] += d_g_bcast[i * d + c];
                }
            }
            linalg::masked_mean_pool_bwd(&enc.mask, st.g_eff, &d_g_pool, &mut d_u, w, d);

            // Self-attention backward
            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    for c in 0..d {
                        d_att_msg[i * d + c] = 0.0;
                    }
                }
            }
            let mut d_attn = vec![0.0f32; w * w];
            let mut d_v_att = vec![0.0f32; w * d];
            linalg::matmul_nn_bwd(&st.attn, &st.v_att, &d_att_msg, &mut d_attn, &mut d_v_att, w, w, d);

            let mut d_att_logits = vec![0.0f32; w * w];
            linalg::softmax_rows_masked_bwd(&st.attn, &enc.mask, &d_attn, &mut d_att_logits, w, w, 1.0);

            let mut d_r_hat_prev = vec![0.0f32; w * w];
            let wd = p[lay.s_att_d];
            let mut d_wr = 0.0f32;
            let mut d_wd = 0.0f32;
            let mut d_wpair = [0.0f32; PAIR_DIM];
            let mut d_qk_scores = vec![0.0f32; w * w];

            for i in 0..w {
                for j in 0..w {
                    let idx = i * w + j;
                    let g = d_att_logits[idx];
                    let delta_r = enc.rel_mat[idx] - st.r_hat_prev[idx];
                    d_wr += g * enc.rel_mat[idx];
                    d_wd += g * delta_r;
                    d_r_hat_prev[idx] -= g * wd;
                    let phi = &cache.phi_pair[idx * PAIR_DIM..(idx + 1) * PAIR_DIM];
                    for q in 0..PAIR_DIM {
                        d_wpair[q] += g * phi[q];
                    }
                    d_qk_scores[idx] = g * inv_sqrt_d;
                }
            }
            grads[lay.s_att_r] += d_wr;
            grads[lay.s_att_d] += d_wd;
            for q in 0..PAIR_DIM {
                grads[lay.v_att_pair + q] += d_wpair[q];
            }

            let mut d_q_att = vec![0.0f32; w * d];
            let mut d_k_att = vec![0.0f32; w * d];
            linalg::matmul_nt_bwd(&st.q_att, &st.k_att, &d_qk_scores, &mut d_q_att, &mut d_k_att, w, d, w);
            linear_bwd_span(p, grads, lay.l_v, &st.u, &d_v_att, &mut d_u, w);
            linear_bwd_span(p, grads, lay.l_k, &st.u, &d_k_att, &mut d_u, w);
            linear_bwd_span(p, grads, lay.l_q, &st.u, &d_q_att, &mut d_u, w);

            // Error-graph aggregation backward: err_msg = p_delta * u
            let mut d_p_delta = vec![0.0f32; w * w];
            linalg::matmul_nn_bwd(&st.p_delta, &st.u, &d_err_msg, &mut d_p_delta, &mut d_u, w, w, d);
            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    continue;
                }
                for j in 0..w {
                    if enc.mask[j] <= 0.5 {
                        continue;
                    }
                    let idx = i * w + j;
                    d_r_hat_prev[idx] -= st.inv_active * d_p_delta[idx];
                }
            }

            // Equality-class aggregation backward: eq_msg = p_eq * u
            for i in 0..w {
                for j in 0..w {
                    let pij = cache.p_eq[i * w + j];
                    if pij == 0.0 {
                        continue;
                    }
                    for c in 0..d {
                        d_u[j * d + c] += pij * d_eq_msg[i * d + c];
                    }
                }
            }

            // Online matrix memory read backward
            let mut d_r_mem = vec![0.0f32; w * dv];
            linear_bwd_span(p, grads, lay.l_mout, &st.r_mem, &d_m_ctx, &mut d_r_mem, w);
            let mut d_q_mem = vec![0.0f32; w * dk];
            linalg::matmul_nn_bwd(&st.q_mem, &st.m_prev, &d_r_mem, &mut d_q_mem, &mut d_m_prev, w, dk, dv);
            let mut d_q_mem_pre = vec![0.0f32; w * dk];
            linalg::tanh_bwd_add(&st.q_mem, &d_q_mem, &mut d_q_mem_pre);
            linear_bwd_span(p, grads, lay.l_qm, &st.u, &d_q_mem_pre, &mut d_u, w);

            // Workspace input LN + residual backward
            let mut d_u_pre = vec![0.0f32; w * d];
            ln_bwd_span(p, grads, lay.ln_u, &st.ln_u_cache, &d_u, &mut d_u_pre, w);
            linalg::vec_add_inplace(&mut d_h_prev, &d_u_pre);

            let mut d_in_cat = vec![0.0f32; w * IN_RAW_DIM];
            linear_bwd_span(p, grads, lay.l_in, &st.in_cat, &d_u_pre, &mut d_in_cat, w);

            // Smooth error summary backward into d_r_hat_prev
            let inv_a = st.inv_active;
            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    continue;
                }
                let ebase = i * IN_RAW_DIM + REL_DIM + POS_DIM;
                let g0 = d_in_cat[ebase] * inv_a;
                let g1 = d_in_cat[ebase + 1] * inv_a;
                let g2 = d_in_cat[ebase + 2] * inv_a;
                let g3 = d_in_cat[ebase + 3] * inv_a;
                for j in 0..w {
                    if enc.mask[j] <= 0.5 {
                        continue;
                    }
                    let idx = i * w + j;
                    let diff = enc.rel_mat[idx] - st.r_hat_prev[idx];
                    let sabs = (diff * diff + EPS_ABS).sqrt();
                    let d_diff = g0 + g1 * (diff / sabs) + g3 * (2.0 * diff);
                    d_r_hat_prev[idx] += g2 - d_diff;
                }
            }

            d_h_next = d_h_prev;
            d_m_next = d_m_prev;
            d_r_hat_next = d_r_hat_prev;
        }

        report
    }

    /// Run inference over a raw byte window, recording every reflexive step's
    /// transduced conclusion, discrete Mold regeneration, and exact bijection check.
    pub fn infer_window(&self, bytes: &[u8], m_init: &[f32]) -> WindowInference {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let active_len = bytes.len().min(w);

        if active_len == 0 {
            return WindowInference {
                conc_bytes: Vec::new(),
                conc_src_idx: Vec::new(),
                alive: vec![0.0; lc],
                active_conc_len: 0,
                b_probs: vec![0.0; lc * w],
                a_probs: vec![0.0; w * lc],
                r_soft_c: vec![0.0; lc * lc],
                r_hat_soft: vec![0.0; w * w],
                r_hat_discrete: vec![0.0; w * w],
                a_probs_discrete: vec![0.0; w * lc],
                regen_bytes: Vec::new(),
                regen_discrete_bytes: Vec::new(),
                regen_ptrs: Vec::new(),
                m_final: m_init[..self.cfg.mem_size()].to_vec(),
                soft_bce: 0.0,
                discrete_exact_bijection: true,
                discrete_pair_acc: 1.0,
                first_conflict_idx: None,
                step_traces: Vec::new(),
            };
        }

        let eff_slice = &bytes[..active_len];
        let enc = crate::relation::encode_window(eff_slice, w, self.cfg.win_width);
        let cache = self.forward_cache(&enc, m_init);
        let mut step_traces = Vec::with_capacity(cache.steps.len());

        let mut last_a_disc = Vec::new();
        let mut last_r_hat_disc = Vec::new();
        let mut last_regen_bytes = Vec::new();
        let mut last_regen_ptrs = Vec::new();
        let mut last_first_conflict = None;

        for (step_idx, st) in cache.steps.iter().enumerate() {
            let active_conc_len = count_active_slots(&st.alive);
            let (conc_bytes, conc_src_idx) =
                transduce_conclusion(eff_slice, &st.b_probs, lc, active_conc_len, w);
            let r_c_disc = crate::relation::byte_rel_matrix(&conc_bytes, lc);
            let mut alive_disc = vec![0.0f32; lc];
            for slot in alive_disc.iter_mut().take(conc_bytes.len()) {
                *slot = 1.0;
            }
            let (a_disc, r_hat_disc) = self.eval_mold_external(&st.m_next, &alive_disc, &r_c_disc);
            let (regen_bytes, regen_ptrs) =
                regenerate_effect_discrete(&conc_bytes, &a_disc, lc, active_len);
            let (exact_bij, first_conflict) = is_perm_equal(eff_slice, &regen_bytes);
            let stats = perm_match_stats(eff_slice, &regen_bytes);
            let (soft_bce, _) = linalg::matrix_bce_fwd(&st.r_hat, &enc.rel_mat, &enc.mask, w);
            let (soft_mse, _) = matrix_mse_fwd(&st.r_hat, &enc.rel_mat, &enc.mask, w);

            step_traces.push(StepTrace {
                step: step_idx,
                conc_bytes,
                conc_src_idx,
                alive: st.alive.clone(),
                active_conc_len,
                soft_bce,
                soft_mse,
                discrete_exact_bijection: exact_bij,
                discrete_pair_acc: stats.pair_accuracy(),
                regen_bytes: regen_bytes.clone(),
                r_hat_soft: st.r_hat.clone(),
                r_hat_discrete: r_hat_disc.clone(),
            });

            if step_idx + 1 == cache.steps.len() {
                last_a_disc = a_disc;
                last_r_hat_disc = r_hat_disc;
                last_regen_bytes = regen_bytes;
                last_regen_ptrs = regen_ptrs;
                last_first_conflict = first_conflict;
            }
        }

        let last_st = cache.steps.last().expect("at least one reflexive step");
        let last_trace = step_traces.last().expect("at least one trace");

        WindowInference {
            conc_bytes: last_trace.conc_bytes.clone(),
            conc_src_idx: last_trace.conc_src_idx.clone(),
            alive: last_st.alive.clone(),
            active_conc_len: last_trace.active_conc_len,
            b_probs: last_st.b_probs.clone(),
            a_probs: last_st.a_probs.clone(),
            r_soft_c: last_st.r_soft_c.clone(),
            r_hat_soft: last_st.r_hat.clone(),
            r_hat_discrete: last_r_hat_disc,
            a_probs_discrete: last_a_disc,
            regen_bytes: Vec::new(),
            regen_discrete_bytes: last_regen_bytes,
            regen_ptrs: last_regen_ptrs,
            m_final: last_st.m_next.clone(),
            soft_bce: last_trace.soft_bce,
            discrete_exact_bijection: last_trace.discrete_exact_bijection,
            discrete_pair_acc: last_trace.discrete_pair_acc,
            first_conflict_idx: last_first_conflict,
            step_traces,
        }
    }
}

/// Decoupled AdamW optimizer with global L2 gradient clipping.
pub struct AdamW {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
}

impl AdamW {
    pub fn new(n_params: usize, lr: f32) -> Self {
        Self {
            m: vec![0.0f32; n_params],
            v: vec![0.0f32; n_params],
            step: 0,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-4,
            max_grad_norm: 2.0,
        }
    }

    /// Apply one clipped AdamW update; returns the pre-clip gradient L2 norm.
    pub fn step_update(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        decay_mask: &[bool],
    ) -> f32 {
        let norm = linalg::vec_l2_norm(grads);
        let clip_scale = if norm > self.max_grad_norm && norm.is_finite() {
            self.max_grad_norm / norm
        } else {
            1.0
        };
        if !norm.is_finite() {
            return norm;
        }
        self.step += 1;
        let step_f = self.step as f32;
        let bc1 = (1.0 - self.beta1.powf(step_f)).max(1e-8);
        let bc2 = (1.0 - self.beta2.powf(step_f)).max(1e-8);
        let b1 = self.beta1;
        let b2 = self.beta2;
        let lr = self.lr;
        let wd = self.weight_decay;
        let eps = self.eps;

        for i in 0..params.len() {
            let g = grads[i] * clip_scale;
            let mi = b1 * self.m[i] + (1.0 - b1) * g;
            let vi = b2 * self.v[i] + (1.0 - b2) * g * g;
            self.m[i] = mi;
            self.v[i] = vi;
            let m_hat = mi / bc1;
            let v_hat = vi / bc2;
            let mut p = params[i];
            if decay_mask[i] {
                p -= lr * wd * p;
            }
            p -= lr * m_hat / (v_hat.sqrt() + eps);
            params[i] = p;
        }
        norm
    }
}
