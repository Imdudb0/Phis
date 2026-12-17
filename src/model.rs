//! 100% connectionist, S_256-equivariant reflexive abduction network (Option C).
//!
//! Architecture overview:
//!   - Encoder (shared `step_core` across `n_steps` reflexive iterations):
//!       1. Reads minimal complete invariant `R(E)`, `mask`, optional ablated features
//!          (`node_rel`, `pos_feat` per `FeatureMode`), reflexive error `DeltaR = R - R_hat_prev`,
//!          and encoder online matrix memory `M_enc in R^{D_k x D_v}`.
//!       2. Updates `M_enc` via delta rule and proposes hypothesis conclusion slots:
//!          pointer matrix `B in Delta^{L_c x W}`, cumulative survival gate `alive[k]`
//!          (with smooth warmup `alive_floor`), raw collision purity `raw_diag[k] = (B R B^T)_{kk}`,
//!          and reflexive conclusion relation `R_soft(C)` with unit diagonal enforced (`diag = 1.0`).
//!   - Autonomous Blind Mold (Stage D — Option C):
//!       3. NEVER reads `E` and NEVER reads `M_enc`. Starts strictly from `m_mold_0 = 0`
//!          and `prev_ctx_0 = 0`, preparing slot embeddings solely from
//!          `(conc_pos_feat, R(C), alive)`.
//!       4. Unrolls position-by-position over any target horizon `T` using global
//!          continuous dyadic phase features (`build_phase_features(start_phase + t, 1)`),
//!          its own delta-rule matrix memory `m_mold`, and previous emitted slot context
//!          `prev_ctx_t` -> emits `A[t, :] in Delta^{L_c}` and regenerates
//!          `R_hat = A * R(C) * A^T`.
//!       5. At inference/verification (`mold_rollout_discrete`), `prev_ctx` feeds back
//!          strictly the discrete argmax one-hot slot from `C` (zero soft exposure bias).

use crate::linalg::{self, LayerNormCache, Rng};
use crate::relation::{
    EncodedWindow, FeatureMode, PAIR_DIM, PHASE_DIM, POS_DIM, REL_DIM, build_pair_features_mode,
    build_phase_features, build_pos_features_mode, byte_rel_matrix, compute_soft_hard_gaps,
    corrupt_conclusion_rel_weighted, enforce_reflexive_unit_diag, is_perm_equal, perm_match_stats,
    regenerate_effect_discrete, transduce_conclusion_class_map, SoftHardGapStats,
};

pub const ERR_DIM: usize = 4;
pub const IN_RAW_DIM: usize = REL_DIM + POS_DIM + ERR_DIM;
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
    pub feature_mode: FeatureMode,
    pub temp_ptr: f32,
    pub temp_mold: f32,
    pub len_penalty: f32,
    pub purity_weight: f32,
    pub ent_b_weight: f32,
    pub ent_a_weight: f32,
    pub gate_bin_weight: f32,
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
            // Start ablation ladder at LegacyFull to confirm repaired objective first,
            // then step upward: NoPairCos23 -> DyadicPos -> NoNodeRel -> Minimal.
            feature_mode: FeatureMode::LegacyFull,
            temp_ptr: 0.85,
            temp_mold: 0.85,
            len_penalty: 0.08,
            purity_weight: 0.15,
            ent_b_weight: 0.0,
            ent_a_weight: 0.01,
            gate_bin_weight: 0.01,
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
        for (name, val) in [
            ("len_penalty", self.len_penalty),
            ("purity_weight", self.purity_weight),
            ("ent_b_weight", self.ent_b_weight),
            ("ent_a_weight", self.ent_a_weight),
            ("gate_bin_weight", self.gate_bin_weight),
            ("contrast_weight", self.contrast_weight),
            ("contrast_margin", self.contrast_margin),
            ("step_loss_decay", self.step_loss_decay),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(format!("{} must be finite and >= 0", name));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn mem_size(&self) -> usize {
        self.mem_dk * self.mem_dv
    }
}

/// Runtime optimization controls (not persisted in `.phis` weights).
/// Keeping defaults exact (`use_rate_st = false`, `mold_discrete_fb = false`)
/// guarantees analytical BPTT matches central finite differences exactly.
#[derive(Clone, Copy, Debug)]
pub struct RunControls {
    /// Effective floor-aware rate penalty lambda (annealed from 0 via `bij_rate`).
    pub len_penalty_eff: f32,
    /// Smooth warmup survival floor in `[0.0, 0.45]`; strictly `0.0` at inference.
    pub alive_floor: f32,
    /// Effective gate binarization weight (`0.0` during early warmup).
    pub gate_bin_eff: f32,
    /// If true, Mold feeds back hard argmax one-hot slot context with straight-through grad.
    pub mold_discrete_fb: bool,
    /// If true, rate loss forward evaluates hard `alive >= 0.5` count with straight-through grad.
    pub use_rate_st: bool,
}

impl RunControls {
    pub fn from_config_exact(cfg: &ModelConfig) -> Self {
        Self {
            len_penalty_eff: cfg.len_penalty,
            alive_floor: 0.0,
            gate_bin_eff: cfg.gate_bin_weight,
            mold_discrete_fb: false,
            use_rate_st: false,
        }
    }

    pub fn inference() -> Self {
        Self {
            len_penalty_eff: 0.0,
            alive_floor: 0.0,
            gate_bin_eff: 0.0,
            mold_discrete_fb: true,
            use_rate_st: false,
        }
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

/// Flat contiguous parameter offset table guaranteeing 100% coverage across
/// initialization, AdamW, `.phis` persistence, and finite-difference checking.
#[derive(Clone, Debug)]
pub struct ParamLayout {
    pub total_params: usize,
    pub decay_mask: Vec<bool>,

    // Stage A: encoder reflexive perception + M_enc read + graph/attention aggregation
    pub l_in: LinearSpan,       // IN_RAW_DIM -> D
    pub ln_u: LnSpan,           // D
    pub l_qm: LinearSpan,       // D -> D_k
    pub l_mout: LinearSpan,     // D_v -> D
    pub l_q: LinearSpan,        // D -> D
    pub l_k: LinearSpan,        // D -> D
    pub l_v: LinearSpan,        // D -> D
    pub s_att_r: usize,         // scalar bias weight on R[i, j]
    pub s_att_d: usize,         // scalar bias weight on DeltaR[i, j]
    pub v_att_pair: usize,      // PAIR_DIM vector bias on relative-position features
    pub l_m_proj: LinearSpan,   // D -> D
    pub l_eq_proj: LinearSpan,  // D -> D
    pub l_er_proj: LinearSpan,  // D -> D
    pub l_at_proj: LinearSpan,  // D -> D
    pub l_g_proj: LinearSpan,   // D -> D
    pub l_zu: LinearSpan,       // D -> D
    pub l_zc: LinearSpan,       // D -> D
    pub ln_h: LnSpan,           // D

    // Stage B: encoder online matrix memory (M_enc) delta-rule write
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

    // Stage D: autonomous blind stateful Mold (ZERO access to E or M_enc)
    pub l_m_spos: LinearSpan,   // POS_DIM -> D
    pub l_m_src: LinearSpan,    // D -> D
    pub ln_m_slot: LnSpan,      // D
    pub l_m_sk: LinearSpan,     // D -> D
    pub l_m_ph: LinearSpan,     // PHASE_DIM -> D
    pub l_m_prev: LinearSpan,   // D -> D
    pub l_m_meta: LinearSpan,   // 2 -> D  ([alive_sum / lc, prev_has])
    pub ln_m_u: LnSpan,         // D
    pub l_m_qm: LinearSpan,     // D -> D_k
    pub l_m_mout: LinearSpan,   // D_v -> D
    pub l_m_q: LinearSpan,      // D -> D
    pub l_m_wprev: LinearSpan,  // D -> D
    pub l_m_wph: LinearSpan,    // PHASE_DIM -> D
    pub l_m_mk: LinearSpan,     // D -> D_k
    pub l_m_mv: LinearSpan,     // D -> D_v
    pub l_m_mb: LinearSpan,     // D -> 1
    pub l_m_md: LinearSpan,     // D -> 1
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

        // Stage A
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

        // Stage B
        let l_mk = alloc_linear(&mut cursor, &mut decay_mask, d, dk);
        let l_mv = alloc_linear(&mut cursor, &mut decay_mask, d, dv);
        let l_mb = alloc_linear(&mut cursor, &mut decay_mask, d, 1);
        let l_md = alloc_linear(&mut cursor, &mut decay_mask, d, 1);

        // Stage C
        let l_cpos = alloc_linear(&mut cursor, &mut decay_mask, POS_DIM, d);
        let l_sqm = alloc_linear(&mut cursor, &mut decay_mask, d, dk);
        let l_smout = alloc_linear(&mut cursor, &mut decay_mask, dv, d);
        let l_sq = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_chk = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_chv = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let ln_slot = alloc_ln(&mut cursor, &mut decay_mask, d);
        let l_keep = alloc_linear(&mut cursor, &mut decay_mask, d, 1);

        // Stage D (Autonomous blind Mold)
        let l_m_spos = alloc_linear(&mut cursor, &mut decay_mask, POS_DIM, d);
        let l_m_src = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let ln_m_slot = alloc_ln(&mut cursor, &mut decay_mask, d);
        let l_m_sk = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_m_ph = alloc_linear(&mut cursor, &mut decay_mask, PHASE_DIM, d);
        let l_m_prev = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_m_meta = alloc_linear(&mut cursor, &mut decay_mask, 2, d);
        let ln_m_u = alloc_ln(&mut cursor, &mut decay_mask, d);
        let l_m_qm = alloc_linear(&mut cursor, &mut decay_mask, d, dk);
        let l_m_mout = alloc_linear(&mut cursor, &mut decay_mask, dv, d);
        let l_m_q = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_m_wprev = alloc_linear(&mut cursor, &mut decay_mask, d, d);
        let l_m_wph = alloc_linear(&mut cursor, &mut decay_mask, PHASE_DIM, d);
        let l_m_mk = alloc_linear(&mut cursor, &mut decay_mask, d, dk);
        let l_m_mv = alloc_linear(&mut cursor, &mut decay_mask, d, dv);
        let l_m_mb = alloc_linear(&mut cursor, &mut decay_mask, d, 1);
        let l_m_md = alloc_linear(&mut cursor, &mut decay_mask, d, 1);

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
            l_m_spos,
            l_m_src,
            ln_m_slot,
            l_m_sk,
            l_m_ph,
            l_m_prev,
            l_m_meta,
            ln_m_u,
            l_m_qm,
            l_m_mout,
            l_m_q,
            l_m_wprev,
            l_m_wph,
            l_m_mk,
            l_m_mv,
            l_m_mb,
            l_m_md,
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

/// Alive-gated row softmax returning `(probs, u_norm)`.
/// Storing `u_norm` gives an exact division-free gradient wrt `alive[k]` even at `alive[k] = 0`.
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
pub fn matrix_mse_fwd(pred: &[f32], target: &[f32], mask: &[f32], size: usize) -> (f32, f32) {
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

/// Cached position step inside the autonomous blind Mold rollout.
pub struct MoldStepCache {
    pub ph_t: Vec<f32>,          // [PHASE_DIM]
    pub prev_ctx: Vec<f32>,      // [D]
    pub prev_has: f32,
    pub m_prev: Vec<f32>,        // [D_k * D_v]
    pub meta: [f32; 2],          // [alive_sum / lc, prev_has]
    pub u_pre: Vec<f32>,         // [D]
    pub u: Vec<f32>,             // [D]
    pub ln_u_cache: LayerNormCache,
    pub q_m: Vec<f32>,           // [D_k]
    pub r_m: Vec<f32>,           // [D_v]
    pub q_a_pre: Vec<f32>,       // [D]
    pub q_a: Vec<f32>,           // [D]
    pub a_t: Vec<f32>,           // [L_c]
    pub a_u_norm_t: Vec<f32>,    // [L_c]
    pub a_exec_t: Vec<f32>,      // [L_c] (equals a_t unless ST discrete feedback enabled)
    pub prev_ctx_next: Vec<f32>, // [D]
    pub w_u_pre: Vec<f32>,       // [D]
    pub w_u: Vec<f32>,           // [D]
    pub k_raw: Vec<f32>,         // [D_k]
    pub k_inv_norm: f32,
    pub k_w: Vec<f32>,           // [D_k]
    pub v_w: Vec<f32>,           // [D_v]
    pub beta: f32,
    pub decay: f32,
    pub m_d: Vec<f32>,           // [D_k * D_v]
    pub delta: Vec<f32>,         // [D_v]
    pub m_next: Vec<f32>,        // [D_k * D_v]
}

/// Complete cache for an autonomous blind Mold rollout over `exec_len` positions
/// inside a padded output matrix of `out_rows` rows (`out_rows >= exec_len`).
pub struct MoldRolloutCache {
    pub out_rows: usize,
    pub exec_len: usize,
    pub start_phase: usize,
    pub conc_pos_feat: Vec<f32>, // [L_c * POS_DIM]
    pub alive_sum: f32,
    pub inv_alive_sum: f32,
    pub s_pos: Vec<f32>,         // [L_c * D]
    pub r_c_alive: Vec<f32>,     // [L_c * L_c]
    pub s_rc_raw: Vec<f32>,      // [L_c * D]
    pub s_rc_norm: Vec<f32>,     // [L_c * D]
    pub s_rc: Vec<f32>,          // [L_c * D]
    pub s_sum: Vec<f32>,         // [L_c * D]
    pub ln_slot_cache: LayerNormCache,
    pub s_mold: Vec<f32>,        // [L_c * D]
    pub m_sk: Vec<f32>,          // [L_c * D]
    pub steps: Vec<MoldStepCache>,
    pub a_probs: Vec<f32>,       // [out_rows * L_c]
    pub tr_mat: Vec<f32>,        // [out_rows * L_c]
    pub r_hat: Vec<f32>,         // [out_rows * out_rows]
    pub m_final: Vec<f32>,       // [D_k * D_v]
    pub ctx_final: Vec<f32>,     // [D]
}

/// Per-step cache saved during encoder reflexive iterations for exact analytical BPTT.
pub struct StepCache {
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

    // Stage B (encoder online matrix memory delta-rule update)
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

    // Stage C (conclusion hypothesis head + purity diag + reflexive unit-diag R_soft_c)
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
    pub alive_raw: Vec<f32>,
    pub alive: Vec<f32>,
    pub alive_sum: f32,
    pub br_mat: Vec<f32>,
    pub raw_diag: Vec<f32>,   // [L_c], raw (B * R * B^T)[k, k] = sum_v p_k(v)^2
    pub r_soft_c: Vec<f32>,   // [L_c * L_c], diagonal strictly forced to 1.0

    // Stage D (autonomous blind Mold rollout cache; m_mold_0 = 0)
    pub mold: MoldRolloutCache,
}

pub struct ForwardCache {
    pub p_eq: Vec<f32>,
    pub phi_pair: Vec<f32>,
    pub conc_pos_feat: Vec<f32>,
    pub alive_floor: f32,
    pub steps: Vec<StepCache>,
}

#[derive(Clone, Debug, Default)]
pub struct LossReport {
    pub total_loss: f32,
    pub final_bce: f32,
    pub final_rate_loss: f32,
    pub final_purity_loss: f32,
    pub final_gate_bin_loss: f32,
    pub final_len_mean: f32,
    pub final_alive_sum: f32,
    pub final_active_conc: usize,
    pub final_raw_purity_mean: f32,
    pub final_contrast_loss: f32,
    pub final_mse_good: f32,
    pub final_mse_bad: f32,
    pub final_ent_b: f32,
    pub final_ent_a: f32,
    pub first_step_bce: f32,
}

#[derive(Clone, Debug)]
pub struct BlindRolloutResult {
    pub a_probs_soft: Vec<f32>, // [target_len * L_c]
    pub regen_bytes: Vec<u8>,   // [target_len]
    pub regen_ptrs: Vec<usize>, // [target_len]
    pub r_hat_soft: Vec<f32>,   // [target_len * target_len]
    pub r_regen_disc: Vec<f32>, // [target_len * target_len]
    pub m_final: Vec<f32>,      // [D_k * D_v]
    pub ctx_final: Vec<f32>,    // [D]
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
    pub disc_bce: f32,
    pub discrete_exact_bijection: bool,
    pub discrete_pair_acc: f32,
    pub regen_bytes: Vec<u8>,
    pub r_hat_soft: Vec<f32>,
    pub r_regen_discrete: Vec<f32>,
    pub gaps: SoftHardGapStats,
}

#[derive(Clone, Debug)]
pub struct WindowInference {
    pub conc_bytes: Vec<u8>,
    pub conc_src_idx: Vec<usize>,
    pub alive: Vec<f32>,
    pub active_conc_len: usize,
    pub b_probs: Vec<f32>,
    pub a_probs: Vec<f32>,
    pub a_probs_discrete: Vec<f32>,
    pub raw_diag: Vec<f32>,
    pub r_soft_c: Vec<f32>,
    pub r_hat_soft: Vec<f32>,
    pub r_hat_discrete: Vec<f32>,
    pub regen_discrete_bytes: Vec<u8>,
    pub regen_ptrs: Vec<usize>,
    pub m_final: Vec<f32>,      // Encoder online matrix memory
    pub mold_m_final: Vec<f32>, // Autonomous Mold final matrix memory
    pub soft_bce: f32,
    pub disc_bce: f32,
    pub discrete_exact_bijection: bool,
    pub discrete_pair_acc: f32,
    pub first_conflict_idx: Option<usize>,
    pub gaps: SoftHardGapStats,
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

        // Stage A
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

        // Stage B (encoder memory)
        init_linear(&mut params, layout.l_mk, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_mv, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_mb, &mut rng, 0.5, -0.4);
        init_linear(&mut params, layout.l_md, &mut rng, 0.5, 1.6);

        // Stage C (conclusion hypothesis head)
        init_linear(&mut params, layout.l_cpos, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_sqm, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_smout, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_sq, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_chk, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_chv, &mut rng, 1.0, 0.0);
        init_ln(&mut params, layout.ln_slot);

        // Keep cumulative survival well open at init (~65% expected survival across conc_max)
        // so early training explores feasible hypotheses >= distinct(E) without collapsing.
        let keep_target = (0.5f32).powf(1.0 / ((cfg.conc_max as f32) * 0.65).max(1.0));
        let keep_p0 = keep_target.clamp(0.80, 0.97);
        let b_keep_init = (keep_p0 / (1.0 - keep_p0)).ln();
        init_linear(&mut params, layout.l_keep, &mut rng, 0.35, b_keep_init);

        // Stage D (autonomous blind Mold)
        init_linear(&mut params, layout.l_m_spos, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_m_src, &mut rng, 0.7, 0.0);
        init_ln(&mut params, layout.ln_m_slot);
        init_linear(&mut params, layout.l_m_sk, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_m_ph, &mut rng, 0.9, 0.0);
        init_linear(&mut params, layout.l_m_prev, &mut rng, 0.9, 0.0);
        init_linear(&mut params, layout.l_m_meta, &mut rng, 0.7, 0.0);
        init_ln(&mut params, layout.ln_m_u);
        init_linear(&mut params, layout.l_m_qm, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_m_mout, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_m_q, &mut rng, 1.0, 0.0);
        init_linear(&mut params, layout.l_m_wprev, &mut rng, 0.9, 0.0);
        init_linear(&mut params, layout.l_m_wph, &mut rng, 0.9, 0.0);
        init_linear(&mut params, layout.l_m_mk, &mut rng, 0.8, 0.0);
        init_linear(&mut params, layout.l_m_mv, &mut rng, 0.8, 0.0);
        // Active write rate and high retention bias for multi-step phase/counting tracking.
        init_linear(&mut params, layout.l_m_mb, &mut rng, 0.5, 0.0);
        init_linear(&mut params, layout.l_m_md, &mut rng, 0.5, 1.8);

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

    /// Autonomous blind Mold rollout starting from `init_state` (or strictly `m_0 = 0`,
    /// `prev_ctx_0 = 0` when `None`). Reads ONLY `(r_c, alive, start_phase, target_len)` —
    /// ZERO access to `E` and ZERO access to encoder memory `M_enc`.
    pub fn mold_rollout_fwd(
        &self,
        r_c: &[f32],
        alive: &[f32],
        out_rows: usize,
        exec_len: usize,
        start_phase: usize,
        init_state: Option<(&[f32], &[f32])>,
        discrete_fb: bool,
    ) -> MoldRolloutCache {
        let lc = self.cfg.conc_max;
        let d = self.cfg.h_dim;
        let dk = self.cfg.mem_dk;
        let dv = self.cfg.mem_dv;
        let p = &self.params;
        let lay = &self.layout;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let active_exec = exec_len.min(out_rows);

        // Slot representation uses dyadic/mode-controlled positions without period 3/5 bias
        // when FeatureMode >= DyadicPos (raster row/col disabled for 1D conclusion slots).
        let conc_pos_feat =
            build_pos_features_mode(lc, lc, lc, self.cfg.feature_mode);
        let s_pos = linear_fwd_span(p, lay.l_m_spos, &conc_pos_feat, lc);

        let mut alive_sum = 0.0f32;
        for &a in &alive[..lc] {
            alive_sum += a;
        }
        alive_sum = alive_sum.max(1.0);
        let inv_alive_sum = 1.0 / alive_sum;

        let mut r_c_alive = vec![0.0f32; lc * lc];
        for k in 0..lc {
            for l in 0..lc {
                r_c_alive[k * lc + l] = r_c[k * lc + l] * alive[l];
            }
        }
        let s_rc_raw = linalg::matmul_nn_fwd(&r_c_alive, &s_pos, lc, lc, d);
        let mut s_rc_norm = s_rc_raw.clone();
        linalg::vec_scale(&mut s_rc_norm, inv_alive_sum);
        let s_rc = linear_fwd_span(p, lay.l_m_src, &s_rc_norm, lc);
        let s_sum = linalg::vec_add(&s_pos, &s_rc);
        let s_act = linalg::silu_vec(&s_sum);
        let s_pre_ln = linalg::vec_add(&s_pos, &s_act);
        let (s_mold, ln_slot_cache) = ln_fwd_span(p, lay.ln_m_slot, &s_pre_ln, lc);
        let m_sk = linear_fwd_span(p, lay.l_m_sk, &s_mold, lc);

        let (mut m_prev, mut prev_ctx, mut prev_has) = match init_state {
            Some((m_in, c_in)) => (m_in[..dk * dv].to_vec(), c_in[..d].to_vec(), 1.0f32),
            None => (vec![0.0f32; dk * dv], vec![0.0f32; d], 0.0f32),
        };

        let mut a_probs = vec![0.0f32; out_rows * lc];
        let mut steps = Vec::with_capacity(active_exec);
        let len_frac = alive_sum / (lc as f32);

        for t in 0..active_exec {
            let ph_t = build_phase_features(start_phase.saturating_add(t), 1);
            let meta = [len_frac, prev_has];

            let ph_proj = linear_fwd_span(p, lay.l_m_ph, &ph_t, 1);
            let prev_proj = linear_fwd_span(p, lay.l_m_prev, &prev_ctx, 1);
            let meta_proj = linear_fwd_span(p, lay.l_m_meta, &meta, 1);
            let mut u_pre = vec![0.0f32; d];
            for i in 0..d {
                u_pre[i] = ph_proj[i] + prev_proj[i] + meta_proj[i];
            }
            let (u, ln_u_cache) = ln_fwd_span(p, lay.ln_m_u, &u_pre, 1);

            let q_m_pre = linear_fwd_span(p, lay.l_m_qm, &u, 1);
            let q_m = linalg::tanh_vec(&q_m_pre);
            let r_m = linalg::matmul_nn_fwd(&q_m, &m_prev, 1, dk, dv);
            let m_out = linear_fwd_span(p, lay.l_m_mout, &r_m, 1);
            let q_a_pre = linalg::vec_add(&u, &m_out);
            let q_a = linalg::silu_vec(&q_a_pre);

            let mut a_logits = linalg::matmul_nt_fwd(&q_a, &m_sk, 1, d, lc);
            linalg::vec_scale(&mut a_logits, inv_sqrt_d);
            let (a_t, a_u_norm_t) =
                gated_softmax_rows_fwd(&a_logits, alive, 1, lc, self.cfg.temp_mold);
            a_probs[t * lc..(t + 1) * lc].copy_from_slice(&a_t);

            let a_exec_t = if discrete_fb {
                let mut best_k = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for k in 0..lc {
                    if alive[k] > 0.0 && a_t[k] > best_v {
                        best_v = a_t[k];
                        best_k = k;
                    }
                }
                let mut oh = vec![0.0f32; lc];
                oh[best_k] = 1.0;
                oh
            } else {
                a_t.clone()
            };

            let prev_ctx_next = linalg::matmul_nn_fwd(&a_exec_t, &s_mold, 1, lc, d);

            // Delta-rule autonomous memory update driven strictly by emitted slot + phase.
            let wp = linear_fwd_span(p, lay.l_m_wprev, &prev_ctx_next, 1);
            let wf = linear_fwd_span(p, lay.l_m_wph, &ph_t, 1);
            let w_u_pre = linalg::vec_add(&wp, &wf);
            let w_u = linalg::silu_vec(&w_u_pre);

            let k_raw = linear_fwd_span(p, lay.l_m_mk, &w_u, 1);
            let k_inv_norm = 1.0 / (linalg::dot(&k_raw, &k_raw) + EPS_NORM).sqrt();
            let k_w: Vec<f32> = k_raw.iter().map(|&v| v * k_inv_norm).collect();
            let v_pre = linear_fwd_span(p, lay.l_m_mv, &w_u, 1);
            let v_w = linalg::tanh_vec(&v_pre);
            let beta_pre = linear_fwd_span(p, lay.l_m_mb, &w_u, 1);
            let beta = linalg::sigmoid(beta_pre[0]);
            let dec_pre = linear_fwd_span(p, lay.l_m_md, &w_u, 1);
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

            let next_m_in = m_next.clone();
            let next_ctx_in = prev_ctx_next.clone();

            steps.push(MoldStepCache {
                ph_t,
                prev_ctx,
                prev_has,
                m_prev,
                meta,
                u_pre,
                u,
                ln_u_cache,
                q_m,
                r_m,
                q_a_pre,
                q_a,
                a_t,
                a_u_norm_t,
                a_exec_t,
                prev_ctx_next,
                w_u_pre,
                w_u,
                k_raw,
                k_inv_norm,
                k_w,
                v_w,
                beta,
                decay,
                m_d,
                delta,
                m_next,
            });

            m_prev = next_m_in;
            prev_ctx = next_ctx_in;
            prev_has = 1.0;
        }

        let tr_mat = linalg::matmul_nn_fwd(&a_probs, r_c, out_rows, lc, lc);
        let r_hat = linalg::matmul_nt_fwd(&tr_mat, &a_probs, out_rows, lc, out_rows);

        MoldRolloutCache {
            out_rows,
            exec_len: active_exec,
            start_phase,
            conc_pos_feat,
            alive_sum,
            inv_alive_sum,
            s_pos,
            r_c_alive,
            s_rc_raw,
            s_rc_norm,
            s_rc,
            s_sum,
            ln_slot_cache,
            s_mold,
            m_sk,
            steps,
            a_probs,
            tr_mat,
            r_hat,
            m_final: m_prev,
            ctx_final: prev_ctx,
        }
    }

    /// Blind discrete rollout of a candidate conclusion `conc` over `target_len` positions
    /// starting at `start_phase` with `m_mold_0 = 0` (when `init_state` is `None`).
    /// Feeds back strictly argmax one-hot slots from `conc` — zero read of `E` or `M_enc`.
    pub fn mold_rollout_discrete(
        &self,
        conc: &[u8],
        target_len: usize,
        start_phase: usize,
        init_state: Option<(&[f32], &[f32])>,
    ) -> BlindRolloutResult {
        let lc = self.cfg.conc_max;
        if conc.is_empty() || target_len == 0 {
            return BlindRolloutResult {
                a_probs_soft: vec![0.0f32; target_len * lc],
                regen_bytes: Vec::new(),
                regen_ptrs: Vec::new(),
                r_hat_soft: vec![0.0f32; target_len * target_len],
                r_regen_disc: vec![0.0f32; target_len * target_len],
                m_final: self.zero_memory(),
                ctx_final: vec![0.0f32; self.cfg.h_dim],
            };
        }
        let r_c = byte_rel_matrix(conc, lc);
        let mut alive = vec![0.0f32; lc];
        for slot in alive.iter_mut().take(conc.len().min(lc)) {
            *slot = 1.0;
        }
        let cache = self.mold_rollout_fwd(
            &r_c,
            &alive,
            target_len,
            target_len,
            start_phase,
            init_state,
            true,
        );
        let (regen_bytes, regen_ptrs) =
            regenerate_effect_discrete(conc, &cache.a_probs, lc, target_len);
        let r_regen_disc = byte_rel_matrix(&regen_bytes, target_len);

        BlindRolloutResult {
            a_probs_soft: cache.a_probs,
            regen_bytes,
            regen_ptrs,
            r_hat_soft: cache.r_hat,
            r_regen_disc,
            m_final: cache.m_final,
            ctx_final: cache.ctx_final,
        }
    }

    /// Execute all `n_steps` reflexive encoder iterations coupled with the autonomous
    /// blind Mold (`m_mold_0 = 0`, `start_phase = 0`). Saves every activation for exact BPTT.
    pub fn forward_cache(
        &self,
        enc: &EncodedWindow,
        m_init: &[f32],
        ctrl: RunControls,
    ) -> ForwardCache {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let d = self.cfg.h_dim;
        let dk = self.cfg.mem_dk;
        let dv = self.cfg.mem_dv;
        let p = &self.params;
        let lay = &self.layout;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let alive_floor = ctrl.alive_floor.clamp(0.0, 0.45);

        let p_eq = build_eq_norm_adj(&enc.rel_mat, &enc.mask, w);
        let phi_pair = build_pair_features_mode(w, enc.win_width, enc.feature_mode);
        let conc_pos_feat = build_pos_features_mode(lc, lc, lc, enc.feature_mode);

        let mut h_prev = vec![0.0f32; w * d];
        let mut m_prev = m_init[..dk * dv].to_vec();
        let mut r_hat_prev = vec![0.0f32; w * w];
        let mut steps = Vec::with_capacity(self.cfg.n_steps);

        for _step_idx in 0..self.cfg.n_steps {
            // --- Stage A: reflexive perception + M_enc read + graph/attention ---
            let (err_feat, inv_active) =
                build_err_features(&enc.rel_mat, &r_hat_prev, &enc.mask, w);
            let mut in_cat = vec![0.0f32; w * IN_RAW_DIM];
            for i in 0..w {
                let dst = i * IN_RAW_DIM;
                in_cat[dst..dst + REL_DIM]
                    .copy_from_slice(&enc.node_rel[i * REL_DIM..(i + 1) * REL_DIM]);
                in_cat[dst + REL_DIM..dst + REL_DIM + POS_DIM]
                    .copy_from_slice(&enc.pos_feat[i * POS_DIM..(i + 1) * POS_DIM]);
                in_cat[dst + REL_DIM + POS_DIM..dst + IN_RAW_DIM]
                    .copy_from_slice(&err_feat[i * ERR_DIM..(i + 1) * ERR_DIM]);
            }
            let e_in = linear_fwd_span(p, lay.l_in, &in_cat, w);
            let u_pre = linalg::vec_add(&e_in, &h_prev);
            let (u, ln_u_cache) = ln_fwd_span(p, lay.ln_u, &u_pre, w);

            let q_mem_pre = linear_fwd_span(p, lay.l_qm, &u, w);
            let q_mem = linalg::tanh_vec(&q_mem_pre);
            let r_mem = linalg::matmul_nn_fwd(&q_mem, &m_prev, w, dk, dv);
            let m_ctx = linear_fwd_span(p, lay.l_mout, &r_mem, w);

            let eq_msg = linalg::matmul_nn_fwd(&p_eq, &u, w, w, d);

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
                    att_logits[idx] = att_logits[idx] * inv_sqrt_d
                        + wr * enc.rel_mat[idx]
                        + wd * delta_r
                        + p_bias;
                }
            }
            let attn = linalg::softmax_rows_masked_fwd(&att_logits, &enc.mask, w, w, 1.0);
            let mut att_msg = linalg::matmul_nn_fwd(&attn, &v_att, w, w, d);
            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    for c in 0..d {
                        att_msg[i * d + c] = 0.0;
                    }
                }
            }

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

            // --- Stage B: encoder online matrix memory (M_enc) delta-rule update ---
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

            // --- Stage C: conclusion hypothesis head + pointer B + alive gate ---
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
            let b_probs =
                linalg::softmax_rows_masked_fwd(&b_logits, &enc.mask, lc, w, self.cfg.temp_ptr);
            let s_ctx = linalg::matmul_nn_fwd(&b_probs, &hv, lc, w, d);
            let s_sum = linalg::vec_add(&s_ctx, &sm_ctx);
            let s_act = linalg::silu_vec(&s_sum);
            let s_pre_ln = linalg::vec_add(&s0, &s_act);
            let (s_slot, ln_slot_cache) = ln_fwd_span(p, lay.ln_slot, &s_pre_ln, lc);

            let keep_pre = linear_fwd_span(p, lay.l_keep, &s_slot, lc);
            let mut keep_p = vec![1.0f32; lc];
            let mut alive_raw = vec![1.0f32; lc];
            let mut alive = vec![1.0f32; lc];
            for k in 1..lc {
                keep_p[k] = linalg::sigmoid(keep_pre[k]);
                alive_raw[k] = alive_raw[k - 1] * keep_p[k];
                alive[k] = alive_floor + (1.0 - alive_floor) * alive_raw[k];
            }
            let alive_sum: f32 = alive.iter().sum::<f32>().max(1.0);

            // Soft conclusion equality matrix with reflexivity theorem enforced:
            //   raw_diag[k] = sum_v p_k(v)^2  (feeds purity penalty 1 - raw_diag[k])
            //   R_soft(C)[k, k] = 1.0         (prevents illegal C_0 != C_0 shortcut)
            let br_mat = linalg::matmul_nn_fwd(&b_probs, &enc.rel_mat, lc, w, w);
            let mut r_soft_c = linalg::matmul_nt_fwd(&br_mat, &b_probs, lc, w, lc);
            let mut raw_diag = vec![0.0f32; lc];
            for k in 0..lc {
                raw_diag[k] = r_soft_c[k * lc + k];
            }
            enforce_reflexive_unit_diag(&mut r_soft_c, lc);

            // --- Stage D: autonomous blind Mold rollout (m_mold_0 = 0, phase = 0..) ---
            let mold = self.mold_rollout_fwd(
                &r_soft_c,
                &alive,
                w,
                enc.active_len,
                0,
                None,
                ctrl.mold_discrete_fb,
            );

            let next_h_in = h_next.clone();
            let next_m_in = m_next.clone();
            let next_r_hat_in = mold.r_hat.clone();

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
                alive_raw,
                alive,
                alive_sum,
                br_mat,
                raw_diag,
                r_soft_c,
                mold,
            });

            h_prev = next_h_in;
            m_prev = next_m_in;
            r_hat_prev = next_r_hat_in;
        }

        ForwardCache {
            p_eq,
            phi_pair,
            conc_pos_feat,
            alive_floor,
            steps,
        }
    }

    /// Sample one soft-mass-weighted corrupted `R(C_bad)` matrix per reflexive step.
    /// Never gated by hard `count_active_slots >= 2`, so anti-leak contrast remains alive
    /// even when discrete slots shrink.
    pub fn sample_bad_rels(&self, cache: &ForwardCache, rng: &mut Rng) -> Vec<(Vec<f32>, bool)> {
        let lc = self.cfg.conc_max;
        let mut out = Vec::with_capacity(cache.steps.len());
        for st in &cache.steps {
            out.push(corrupt_conclusion_rel_weighted(&st.r_soft_c, &st.alive, lc, rng));
        }
        out
    }
    /// Exact analytical BPTT through the autonomous blind Mold rollout.
    ///
    /// Propagates `(d_r_hat, d_a_probs_extra, d_m_final, d_ctx_final)` backward
    /// across all `cache.exec_len` steps, accumulating parameter gradients into
    /// `grads` and input adjoints into `(d_r_c, d_alive)`.
    /// Returns `(d_m_init, d_ctx_init)` for exact multi-chunk BPTT chaining.
    #[allow(clippy::too_many_arguments)]
    pub fn mold_rollout_bwd(
        &self,
        cache: &MoldRolloutCache,
        r_c: &[f32],
        alive: &[f32],
        d_r_hat: &[f32],
        d_a_probs_extra: Option<&[f32]>,
        d_m_final: Option<&[f32]>,
        d_ctx_final: Option<&[f32]>,
        grads: &mut [f32],
        d_r_c: &mut [f32],
        d_alive: &mut [f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let lc = self.cfg.conc_max;
        let d = self.cfg.h_dim;
        let dk = self.cfg.mem_dk;
        let dv = self.cfg.mem_dv;
        let p = &self.params;
        let lay = &self.layout;
        let out_rows = cache.out_rows;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        // r_hat = tr_mat @ a_probs^T,  tr_mat = a_probs @ r_c
        let mut d_tr_mat = vec![0.0f32; out_rows * lc];
        let mut d_a_probs = match d_a_probs_extra {
            Some(extra) => extra.to_vec(),
            None => vec![0.0f32; out_rows * lc],
        };
        mm_nt_bwd(
            &cache.tr_mat,
            &cache.a_probs,
            d_r_hat,
            &mut d_tr_mat,
            &mut d_a_probs,
            out_rows,
            lc,
            out_rows,
        );
        mm_nn_bwd(
            &cache.a_probs,
            r_c,
            &d_tr_mat,
            &mut d_a_probs,
            d_r_c,
            out_rows,
            lc,
            lc,
        );

        let mut d_m_carry = match d_m_final {
            Some(dm) => dm[..dk * dv].to_vec(),
            None => vec![0.0f32; dk * dv],
        };
        let mut d_ctx_carry = match d_ctx_final {
            Some(dc) => dc[..d].to_vec(),
            None => vec![0.0f32; d],
        };
        let mut d_s_mold = vec![0.0f32; lc * d];
        let mut d_m_sk = vec![0.0f32; lc * d];
        let mut d_alive_sum = 0.0f32;

        // Reusable step scratch buffers
        let mut d_m_prev = vec![0.0f32; dk * dv];
        let mut d_k_raw = vec![0.0f32; dk];
        let mut d_v_pre = vec![0.0f32; dv];
        let mut d_beta_pre = [0.0f32; 1];
        let mut d_dec_pre = [0.0f32; 1];
        let mut d_w_u = vec![0.0f32; d];
        let mut d_w_u_pre = vec![0.0f32; d];
        let mut d_ph_unused = vec![0.0f32; PHASE_DIM];
        let mut d_a_exec_t = vec![0.0f32; lc];
        let mut d_a_logits = vec![0.0f32; lc];
        let mut d_q_a = vec![0.0f32; d];
        let mut d_q_a_pre = vec![0.0f32; d];
        let mut d_r_m = vec![0.0f32; dv];
        let mut d_q_m = vec![0.0f32; dk];
        let mut d_q_m_pre = vec![0.0f32; dk];
        let mut d_u = vec![0.0f32; d];
        let mut d_u_pre = vec![0.0f32; d];
        let mut d_meta = [0.0f32; 2];
        let mut d_prev_ctx_prev = vec![0.0f32; d];

        for (t, st) in cache.steps.iter().enumerate().rev() {
            d_m_prev.fill(0.0);
            d_k_raw.fill(0.0);
            d_v_pre.fill(0.0);
            d_beta_pre[0] = 0.0;
            d_dec_pre[0] = 0.0;

            // Delta-rule Mold memory backward
            delta_mem_bwd(
                &st.m_prev,
                &st.k_raw,
                st.k_inv_norm,
                &st.k_w,
                &st.v_w,
                st.beta,
                st.decay,
                &st.m_d,
                &st.delta,
                &d_m_carry,
                dk,
                dv,
                &mut d_m_prev,
                &mut d_k_raw,
                &mut d_v_pre,
                &mut d_beta_pre[0],
                &mut d_dec_pre[0],
            );

            d_w_u.fill(0.0);
            linear_bwd_span(p, grads, lay.l_m_md, &st.w_u, &d_dec_pre, &mut d_w_u, 1);
            linear_bwd_span(p, grads, lay.l_m_mb, &st.w_u, &d_beta_pre, &mut d_w_u, 1);
            linear_bwd_span(p, grads, lay.l_m_mv, &st.w_u, &d_v_pre, &mut d_w_u, 1);
            linear_bwd_span(p, grads, lay.l_m_mk, &st.w_u, &d_k_raw, &mut d_w_u, 1);

            for i in 0..d {
                d_w_u_pre[i] = d_w_u[i] * silu_bwd_elem(st.w_u_pre[i]);
            }
            d_ph_unused.fill(0.0);
            linear_bwd_span(
                p,
                grads,
                lay.l_m_wph,
                &st.ph_t,
                &d_w_u_pre,
                &mut d_ph_unused,
                1,
            );
            linear_bwd_span(
                p,
                grads,
                lay.l_m_wprev,
                &st.prev_ctx_next,
                &d_w_u_pre,
                &mut d_ctx_carry,
                1,
            );

            // prev_ctx_next = a_exec_t @ s_mold  (ST when mold_discrete_fb=true)
            d_a_exec_t.copy_from_slice(&d_a_probs[t * lc..(t + 1) * lc]);
            mm_nn_bwd(
                &st.a_exec_t,
                &cache.s_mold,
                &d_ctx_carry,
                &mut d_a_exec_t,
                &mut d_s_mold,
                1,
                lc,
                d,
            );

            d_a_logits.fill(0.0);
            gated_softmax_rows_bwd(
                &st.a_t,
                &st.a_u_norm_t,
                &d_a_exec_t,
                &mut d_a_logits,
                d_alive,
                1,
                lc,
                self.cfg.temp_mold,
            );
            linalg::vec_scale(&mut d_a_logits, inv_sqrt_d);

            d_q_a.fill(0.0);
            mm_nt_bwd(
                &st.q_a,
                &cache.m_sk,
                &d_a_logits,
                &mut d_q_a,
                &mut d_m_sk,
                1,
                d,
                lc,
            );
            for i in 0..d {
                d_q_a_pre[i] = d_q_a[i] * silu_bwd_elem(st.q_a_pre[i]);
            }

            // q_a_pre = u + m_out
            d_u.copy_from_slice(&d_q_a_pre);
            d_r_m.fill(0.0);
            linear_bwd_span(p, grads, lay.l_m_mout, &st.r_m, &d_q_a_pre, &mut d_r_m, 1);

            d_q_m.fill(0.0);
            mm_nn_bwd(
                &st.q_m,
                &st.m_prev,
                &d_r_m,
                &mut d_q_m,
                &mut d_m_prev,
                1,
                dk,
                dv,
            );
            for i in 0..dk {
                d_q_m_pre[i] = d_q_m[i] * (1.0 - st.q_m[i] * st.q_m[i]);
            }
            linear_bwd_span(p, grads, lay.l_m_qm, &st.u, &d_q_m_pre, &mut d_u, 1);

            d_u_pre.fill(0.0);
            ln_bwd_span(p, grads, lay.ln_m_u, &st.ln_u_cache, &d_u, &mut d_u_pre, 1);

            d_meta[0] = 0.0;
            d_meta[1] = 0.0;
            linear_bwd_span(p, grads, lay.l_m_meta, &st.meta, &d_u_pre, &mut d_meta, 1);
            d_alive_sum += d_meta[0] / (lc as f32);

            d_prev_ctx_prev.fill(0.0);
            linear_bwd_span(
                p,
                grads,
                lay.l_m_prev,
                &st.prev_ctx,
                &d_u_pre,
                &mut d_prev_ctx_prev,
                1,
            );
            d_ph_unused.fill(0.0);
            linear_bwd_span(
                p,
                grads,
                lay.l_m_ph,
                &st.ph_t,
                &d_u_pre,
                &mut d_ph_unused,
                1,
            );

            std::mem::swap(&mut d_m_carry, &mut d_m_prev);
            std::mem::swap(&mut d_ctx_carry, &mut d_prev_ctx_prev);
        }

        // Slot preparation backward (runs once per rollout)
        linear_bwd_span(
            p,
            grads,
            lay.l_m_sk,
            &cache.s_mold,
            &d_m_sk,
            &mut d_s_mold,
            lc,
        );
        let mut d_s_pre_ln = vec![0.0f32; lc * d];
        ln_bwd_span(
            p,
            grads,
            lay.ln_m_slot,
            &cache.ln_slot_cache,
            &d_s_mold,
            &mut d_s_pre_ln,
            lc,
        );
        let mut d_s_pos = d_s_pre_ln.clone();
        let mut d_s_sum = vec![0.0f32; lc * d];
        for i in 0..(lc * d) {
            d_s_sum[i] = d_s_pre_ln[i] * silu_bwd_elem(cache.s_sum[i]);
            d_s_pos[i] += d_s_sum[i];
        }
        let mut d_s_rc_norm = vec![0.0f32; lc * d];
        linear_bwd_span(
            p,
            grads,
            lay.l_m_src,
            &cache.s_rc_norm,
            &d_s_sum,
            &mut d_s_rc_norm,
            lc,
        );
        let mut d_s_rc_raw = vec![0.0f32; lc * d];
        let inv_as = cache.inv_alive_sum;
        for i in 0..(lc * d) {
            d_s_rc_raw[i] = d_s_rc_norm[i] * inv_as;
        }
        let d_inv_as = linalg::dot(&d_s_rc_norm, &cache.s_rc_raw);
        d_alive_sum += -d_inv_as * inv_as * inv_as;

        let mut d_r_c_alive = vec![0.0f32; lc * lc];
        mm_nn_bwd(
            &cache.r_c_alive,
            &cache.s_pos,
            &d_s_rc_raw,
            &mut d_r_c_alive,
            &mut d_s_pos,
            lc,
            lc,
            d,
        );
        for k in 0..lc {
            for l in 0..lc {
                let g = d_r_c_alive[k * lc + l];
                d_r_c[k * lc + l] += g * alive[l];
                d_alive[l] += g * r_c[k * lc + l];
            }
        }
        let mut d_cpos_unused = vec![0.0f32; lc * POS_DIM];
        linear_bwd_span(
            p,
            grads,
            lay.l_m_spos,
            &cache.conc_pos_feat,
            &d_s_pos,
            &mut d_cpos_unused,
            lc,
        );

        if cache.alive_sum > 1.0 {
            for slot in d_alive.iter_mut().take(lc) {
                *slot += d_alive_sum;
            }
        }

        (d_m_carry, d_ctx_carry)
    }

    /// Exact forward scalar loss matching `loss_and_grads_fixed` term-for-term
    /// (used for central finite-difference gradient verification).
    pub fn loss_only_fixed(
        &self,
        enc: &EncodedWindow,
        m_init: &[f32],
        bad_rels: Option<&[(Vec<f32>, bool)]>,
        ctrl: RunControls,
    ) -> f32 {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let n_steps = self.cfg.n_steps;
        let floor = (enc.distinct_count.min(lc).max(1)) as f32;
        let cache = self.forward_cache(enc, m_init, ctrl);
        let mut total = 0.0f32;
        let mut dummy_b = vec![0.0f32; lc * w];
        let mut dummy_a = vec![0.0f32; lc];
        let mut dummy_ap = vec![0.0f32; w * lc];

        for (s, st) in cache.steps.iter().enumerate() {
            let w_s = step_weight_for(s, n_steps, self.cfg.step_loss_decay);
            let (bce, _) = matrix_bce_fwd(&st.mold.r_hat, &enc.rel_mat, &enc.mask, w);
            total += w_s * bce;

            if ctrl.len_penalty_eff > 0.0 {
                let len_val = if ctrl.use_rate_st {
                    count_active_slots(&st.alive) as f32
                } else {
                    st.alive.iter().take(lc).sum::<f32>()
                };
                let excess = (len_val - floor).max(0.0);
                total += w_s * ctrl.len_penalty_eff * excess / (lc as f32);
            }

            if self.cfg.purity_weight > 0.0 {
                let mut num = 0.0f32;
                for k in 0..lc {
                    num += st.alive[k] * (1.0 - st.raw_diag[k]);
                }
                total += w_s * self.cfg.purity_weight * (num / st.alive_sum);
            }

            if lc > 1 && ctrl.gate_bin_eff > 0.0 {
                let mut gb = 0.0f32;
                for k in 1..lc {
                    gb += st.alive[k] * (1.0 - st.alive[k]);
                }
                total += w_s * ctrl.gate_bin_eff * (gb / ((lc - 1) as f32));
            }

            if self.cfg.ent_b_weight > 0.0 {
                let eb = pointer_entropy_b_fwd_bwd(
                    &st.b_probs,
                    &st.alive,
                    st.alive_sum,
                    &enc.mask,
                    lc,
                    w,
                    0.0,
                    &mut dummy_b,
                    &mut dummy_a,
                );
                total += w_s * self.cfg.ent_b_weight * eb;
            }

            if self.cfg.ent_a_weight > 0.0 {
                let ea = row_entropy_masked_fwd_bwd(
                    &st.mold.a_probs,
                    &enc.mask,
                    w,
                    lc,
                    0.0,
                    &mut dummy_ap,
                );
                total += w_s * self.cfg.ent_a_weight * ea;
            }

            if self.cfg.contrast_weight > 0.0 {
                if let Some(brs) = bad_rels {
                    if let Some((r_bad, true)) = brs.get(s) {
                        let (mse_g, _) = matrix_mse_fwd(&st.mold.r_hat, &enc.rel_mat, &enc.mask, w);
                        let bad_mold = self.mold_rollout_fwd(
                            r_bad,
                            &st.alive,
                            w,
                            enc.active_len,
                            0,
                            None,
                            ctrl.mold_discrete_fb,
                        );
                        let (mse_b, _) =
                            matrix_mse_fwd(&bad_mold.r_hat, &enc.rel_mat, &enc.mask, w);
                        let hinge = self.cfg.contrast_margin - (mse_b - mse_g);
                        if hinge > 0.0 {
                            total += w_s * self.cfg.contrast_weight * hinge;
                        }
                    }
                }
            }
        }
        total
    }

    /// Exact analytical BPTT through a cached encoder+Mold forward pass.
    /// Accumulates gradients into `grads` (caller zeroes `grads` before batch).
    #[allow(clippy::too_many_arguments)]
    pub fn backward_from_cache(
        &self,
        enc: &EncodedWindow,
        cache: &ForwardCache,
        bad_rels: Option<&[(Vec<f32>, bool)]>,
        ctrl: RunControls,
        final_bce_weight: f32,
        extra_final_d_mold_m: Option<&[f32]>,
        extra_final_d_mold_ctx: Option<&[f32]>,
        extra_final_d_r_soft_c: Option<&[f32]>,
        extra_final_d_alive: Option<&[f32]>,
        grads: &mut [f32],
    ) -> LossReport {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let d = self.cfg.h_dim;
        let dk = self.cfg.mem_dk;
        let dv = self.cfg.mem_dv;
        let n_steps = cache.steps.len();
        let p = &self.params;
        let lay = &self.layout;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let floor = (enc.distinct_count.min(lc).max(1)) as f32;
        let scale_floor = 1.0 - cache.alive_floor;

        let mut rep = LossReport::default();
        let mut total_loss = 0.0f32;

        let mut d_h_from_next = vec![0.0f32; w * d];
        let mut d_m_from_next = vec![0.0f32; dk * dv];
        let mut d_r_hat_from_next = vec![0.0f32; w * w];

        for (s, st) in cache.steps.iter().enumerate().rev() {
            let is_last = s + 1 == n_steps;
            let w_s = step_weight_for(s, n_steps, self.cfg.step_loss_decay);
            let bce_w = if is_last { final_bce_weight } else { w_s };

            let mut d_r_hat_total = d_r_hat_from_next.clone();
            let mut d_r_soft_c = if is_last {
                match extra_final_d_r_soft_c {
                    Some(ex) => ex[..lc * lc].to_vec(),
                    None => vec![0.0f32; lc * lc],
                }
            } else {
                vec![0.0f32; lc * lc]
            };
            let mut d_alive = if is_last {
                match extra_final_d_alive {
                    Some(ex) => ex[..lc].to_vec(),
                    None => vec![0.0f32; lc],
                }
            } else {
                vec![0.0f32; lc]
            };

            // 1. Soft relational reconstruction BCE
            let (bce, eff_bce) = matrix_bce_fwd(&st.mold.r_hat, &enc.rel_mat, &enc.mask, w);
            total_loss += bce_w * bce;
            matrix_bce_bwd(
                &st.mold.r_hat,
                &enc.rel_mat,
                &enc.mask,
                bce_w,
                eff_bce,
                &mut d_r_hat_total,
                w,
            );

            // 2. Regeneration sharpness entropy H(A)
            let mut d_a_extra = vec![0.0f32; w * lc];
            let ent_a = row_entropy_masked_fwd_bwd(
                &st.mold.a_probs,
                &enc.mask,
                w,
                lc,
                bce_w * self.cfg.ent_a_weight,
                &mut d_a_extra,
            );
            total_loss += bce_w * self.cfg.ent_a_weight * ent_a;

            // 3. Anti-leak contrastive hinge (always active on soft mass; r_bad detached)
            let (mse_g, eff_mse) = matrix_mse_fwd(&st.mold.r_hat, &enc.rel_mat, &enc.mask, w);
            let mut mse_b = mse_g;
            let mut contrast_loss = 0.0f32;
            if let Some(brs) = bad_rels {
                if let Some((r_bad, true)) = brs.get(s) {
                    let bad_mold = self.mold_rollout_fwd(
                        r_bad,
                        &st.alive,
                        w,
                        enc.active_len,
                        0,
                        None,
                        ctrl.mold_discrete_fb,
                    );
                    let (mb, _) = matrix_mse_fwd(&bad_mold.r_hat, &enc.rel_mat, &enc.mask, w);
                    mse_b = mb;
                    let raw_hinge = self.cfg.contrast_margin - (mse_b - mse_g);
                    if raw_hinge > 0.0 && self.cfg.contrast_weight > 0.0 {
                        contrast_loss = raw_hinge;
                        let cw = w_s * self.cfg.contrast_weight;
                        total_loss += cw * raw_hinge;
                        matrix_mse_bwd(
                            &st.mold.r_hat,
                            &enc.rel_mat,
                            &enc.mask,
                            cw,
                            eff_mse,
                            &mut d_r_hat_total,
                            w,
                        );
                        let mut d_bad_r_hat = vec![0.0f32; w * w];
                        matrix_mse_bwd(
                            &bad_mold.r_hat,
                            &enc.rel_mat,
                            &enc.mask,
                            -cw,
                            eff_mse,
                            &mut d_bad_r_hat,
                            w,
                        );
                        let mut d_r_bad_unused = vec![0.0f32; lc * lc];
                        let _ = self.mold_rollout_bwd(
                            &bad_mold,
                            r_bad,
                            &st.alive,
                            &d_bad_r_hat,
                            None,
                            None,
                            None,
                            grads,
                            &mut d_r_bad_unused,
                            &mut d_alive,
                        );
                    }
                }
            }

            // 4. Stage D: autonomous blind Mold backward
            let d_m_ext = if is_last { extra_final_d_mold_m } else { None };
            let d_c_ext = if is_last {
                extra_final_d_mold_ctx
            } else {
                None
            };
            let _ = self.mold_rollout_bwd(
                &st.mold,
                &st.r_soft_c,
                &st.alive,
                &d_r_hat_total,
                if self.cfg.ent_a_weight > 0.0 {
                    Some(&d_a_extra)
                } else {
                    None
                },
                d_m_ext,
                d_c_ext,
                grads,
                &mut d_r_soft_c,
                &mut d_alive,
            );

            // 5. Enforce reflexivity axiom backward: R_soft(C)[k, k] = 1.0 (constant)
            for k in 0..lc {
                d_r_soft_c[k * lc + k] = 0.0;
            }

            // 6. Floor-aware rate loss: lambda_eff * (|C| - distinct(E))_+ / L_c
            let alive_sum_raw: f32 = st.alive.iter().take(lc).sum();
            let active_conc = count_active_slots(&st.alive);
            let len_val = if ctrl.use_rate_st {
                active_conc as f32
            } else {
                alive_sum_raw
            };
            let excess = (len_val - floor).max(0.0);
            let rate_loss = excess / (lc as f32);
            if excess > 0.0 && ctrl.len_penalty_eff > 0.0 {
                let dr = w_s * ctrl.len_penalty_eff / (lc as f32);
                total_loss += dr * excess;
                for slot in d_alive.iter_mut().take(lc).skip(1) {
                    *slot += dr;
                }
            }

            // 7. Value purity loss: sum_k alive_k * (1 - raw_diag_k) / sum_k alive_k
            let mut p_num = 0.0f32;
            for k in 0..lc {
                p_num += st.alive[k] * (1.0 - st.raw_diag[k]);
            }
            let purity_loss = p_num / st.alive_sum;
            total_loss += w_s * self.cfg.purity_weight * purity_loss;
            if self.cfg.purity_weight > 0.0 {
                let ps = w_s * self.cfg.purity_weight / st.alive_sum;
                let sub = if st.alive_sum > 1.0 {
                    purity_loss
                } else {
                    0.0
                };
                for k in 0..lc {
                    d_r_soft_c[k * lc + k] += -ps * st.alive[k];
                    d_alive[k] += ps * ((1.0 - st.raw_diag[k]) - sub);
                }
            }

            // 8. Gate binarization loss (closes soft/hard gate gap)
            let mut gate_bin_loss = 0.0f32;
            if lc > 1 {
                let inv_gm = 1.0 / ((lc - 1) as f32);
                let mut gb = 0.0f32;
                for k in 1..lc {
                    let ak = st.alive[k];
                    gb += ak * (1.0 - ak);
                    if ctrl.gate_bin_eff > 0.0 {
                        d_alive[k] += w_s * ctrl.gate_bin_eff * inv_gm * (1.0 - 2.0 * ak);
                    }
                }
                gate_bin_loss = gb * inv_gm;
                total_loss += w_s * ctrl.gate_bin_eff * gate_bin_loss;
            }

            // 9. Optional pointer entropy H(B) (default weight 0.0; purity supersedes it)
            let mut d_b_probs = vec![0.0f32; lc * w];
            let ent_b = pointer_entropy_b_fwd_bwd(
                &st.b_probs,
                &st.alive,
                st.alive_sum,
                &enc.mask,
                lc,
                w,
                w_s * self.cfg.ent_b_weight,
                &mut d_b_probs,
                &mut d_alive,
            );
            total_loss += w_s * self.cfg.ent_b_weight * ent_b;

            if s == 0 {
                rep.first_step_bce = bce;
            }
            if is_last {
                let mut raw_p_sum = 0.0f32;
                for &rd in st.raw_diag.iter().take(active_conc) {
                    raw_p_sum += rd;
                }
                rep.final_bce = bce;
                rep.final_rate_loss = rate_loss;
                rep.final_purity_loss = purity_loss;
                rep.final_gate_bin_loss = gate_bin_loss;
                rep.final_alive_sum = alive_sum_raw;
                rep.final_len_mean = alive_sum_raw / (lc as f32);
                rep.final_active_conc = active_conc;
                rep.final_raw_purity_mean = raw_p_sum / (active_conc as f32);
                rep.final_contrast_loss = contrast_loss;
                rep.final_mse_good = mse_g;
                rep.final_mse_bad = mse_b;
                rep.final_ent_b = ent_b;
                rep.final_ent_a = ent_a;
            }

            // 10. Stage C backward: R_soft(C) + raw_diag -> B -> alive gate -> slot head
            let mut d_br_mat = vec![0.0f32; lc * w];
            mm_nt_bwd(
                &st.br_mat,
                &st.b_probs,
                &d_r_soft_c,
                &mut d_br_mat,
                &mut d_b_probs,
                lc,
                w,
                lc,
            );
            let mut d_rel_unused = vec![0.0f32; w * w];
            mm_nn_bwd(
                &st.b_probs,
                &enc.rel_mat,
                &d_br_mat,
                &mut d_b_probs,
                &mut d_rel_unused,
                lc,
                w,
                w,
            );

            // alive[k] = alive_floor + (1 - alive_floor) * alive_raw[k],  alive_raw[k] = prod_{j<=k} keep_p[j]
            let mut d_alive_raw = vec![0.0f32; lc];
            for k in 1..lc {
                d_alive_raw[k] = d_alive[k] * scale_floor;
            }
            let mut d_keep_pre = vec![0.0f32; lc];
            for k in (1..lc).rev() {
                let dar = d_alive_raw[k];
                d_alive_raw[k - 1] += dar * st.keep_p[k];
                let d_kp = dar * st.alive_raw[k - 1];
                d_keep_pre[k] = d_kp * st.keep_p[k] * (1.0 - st.keep_p[k]);
            }
            let mut d_s_slot = vec![0.0f32; lc * d];
            linear_bwd_span(p, grads, lay.l_keep, &st.s_slot, &d_keep_pre, &mut d_s_slot, lc);

            let mut d_s_pre_ln = vec![0.0f32; lc * d];
            ln_bwd_span(
                p,
                grads,
                lay.ln_slot,
                &st.ln_slot_cache,
                &d_s_slot,
                &mut d_s_pre_ln,
                lc,
            );
            let mut d_s0 = d_s_pre_ln.clone();
            let mut d_s_sum = vec![0.0f32; lc * d];
            for i in 0..(lc * d) {
                d_s_sum[i] = d_s_pre_ln[i] * silu_bwd_elem(st.s_sum[i]);
            }

            let mut d_hv = vec![0.0f32; w * d];
            mm_nn_bwd(
                &st.b_probs,
                &st.hv,
                &d_s_sum,
                &mut d_b_probs,
                &mut d_hv,
                lc,
                w,
                d,
            );
            let mut d_b_logits = vec![0.0f32; lc * w];
            softmax_rows_masked_bwd(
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
            mm_nt_bwd(&st.sq, &st.hk, &d_b_logits, &mut d_sq, &mut d_hk, lc, d, w);

            let mut d_h_next = d_h_from_next.clone();
            linear_bwd_span(p, grads, lay.l_chv, &st.h_next, &d_hv, &mut d_h_next, w);
            linear_bwd_span(p, grads, lay.l_chk, &st.h_next, &d_hk, &mut d_h_next, w);
            linear_bwd_span(p, grads, lay.l_sq, &st.s0, &d_sq, &mut d_s0, lc);

            let mut d_sm_raw = vec![0.0f32; lc * dv];
            linear_bwd_span(p, grads, lay.l_smout, &st.sm_raw, &d_s_sum, &mut d_sm_raw, lc);
            let mut d_m_next = d_m_from_next.clone();
            let mut d_sq_m = vec![0.0f32; lc * dk];
            mm_nn_bwd(
                &st.sq_m,
                &st.m_next,
                &d_sm_raw,
                &mut d_sq_m,
                &mut d_m_next,
                lc,
                dk,
                dv,
            );
            let mut d_sq_m_pre = vec![0.0f32; lc * dk];
            for i in 0..(lc * dk) {
                d_sq_m_pre[i] = d_sq_m[i] * (1.0 - st.sq_m[i] * st.sq_m[i]);
            }
            linear_bwd_span(p, grads, lay.l_sqm, &st.s0, &d_sq_m_pre, &mut d_s0, lc);
            let mut d_cpos_unused = vec![0.0f32; lc * POS_DIM];
            linear_bwd_span(
                p,
                grads,
                lay.l_cpos,
                &cache.conc_pos_feat,
                &d_s0,
                &mut d_cpos_unused,
                lc,
            );

            // 11. Stage B backward: encoder online matrix memory delta-rule update
            let mut d_m_prev = vec![0.0f32; dk * dv];
            let mut d_k_raw = vec![0.0f32; dk];
            let mut d_v_pre = vec![0.0f32; dv];
            let mut d_beta_pre = [0.0f32; 1];
            let mut d_dec_pre = [0.0f32; 1];
            delta_mem_bwd(
                &st.m_prev,
                &st.k_raw,
                st.k_inv_norm,
                &st.k_w,
                &st.v_w,
                st.beta,
                st.decay,
                &st.m_d,
                &st.delta,
                &d_m_next,
                dk,
                dv,
                &mut d_m_prev,
                &mut d_k_raw,
                &mut d_v_pre,
                &mut d_beta_pre[0],
                &mut d_dec_pre[0],
            );
            let mut d_h_pool = vec![0.0f32; d];
            linear_bwd_span(p, grads, lay.l_md, &st.h_pool, &d_dec_pre, &mut d_h_pool, 1);
            linear_bwd_span(p, grads, lay.l_mb, &st.h_pool, &d_beta_pre, &mut d_h_pool, 1);
            linear_bwd_span(p, grads, lay.l_mv, &st.h_pool, &d_v_pre, &mut d_h_pool, 1);
            linear_bwd_span(p, grads, lay.l_mk, &st.h_pool, &d_k_raw, &mut d_h_pool, 1);
            masked_mean_pool_bwd(&enc.mask, st.h_pool_eff, &d_h_pool, &mut d_h_next, w, d);

            // 12. Stage A backward: encoder perception, attention, graph/error messages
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
            let mut d_z_pre = vec![0.0f32; w * d];
            for i in 0..(w * d) {
                let z = st.z_gate[i];
                let dr = d_h_raw[i];
                d_h_prev[i] = dr * (1.0 - z);
                d_cand[i] = dr * z;
                let dz = dr * (st.cand[i] - st.h_prev[i]);
                d_z_pre[i] = dz * z * (1.0 - z);
            }
            let mut d_u = vec![0.0f32; w * d];
            linear_bwd_span(p, grads, lay.l_zc, &st.cand, &d_z_pre, &mut d_cand, w);
            linear_bwd_span(p, grads, lay.l_zu, &st.u, &d_z_pre, &mut d_u, w);

            let mut d_pre_ff = vec![0.0f32; w * d];
            for i in 0..(w * d) {
                d_pre_ff[i] = d_cand[i] * silu_bwd_elem(st.pre_ff[i]);
            }
            let mut d_g_bcast = vec![0.0f32; w * d];
            let mut d_att_msg = vec![0.0f32; w * d];
            let mut d_err_msg = vec![0.0f32; w * d];
            let mut d_eq_msg = vec![0.0f32; w * d];
            let mut d_m_ctx = vec![0.0f32; w * d];
            linear_bwd_span(p, grads, lay.l_g_proj, &st.g_bcast, &d_pre_ff, &mut d_g_bcast, w);
            linear_bwd_span(p, grads, lay.l_at_proj, &st.att_msg, &d_pre_ff, &mut d_att_msg, w);
            linear_bwd_span(p, grads, lay.l_er_proj, &st.err_msg, &d_pre_ff, &mut d_err_msg, w);
            linear_bwd_span(p, grads, lay.l_eq_proj, &st.eq_msg, &d_pre_ff, &mut d_eq_msg, w);
            linear_bwd_span(p, grads, lay.l_m_proj, &st.m_ctx, &d_pre_ff, &mut d_m_ctx, w);

            let mut d_g_pool = vec![0.0f32; d];
            for i in 0..w {
                for c in 0..d {
                    d_g_pool[c] += d_g_bcast[i * d + c];
                }
            }
            masked_mean_pool_bwd(&enc.mask, st.g_eff, &d_g_pool, &mut d_u, w, d);

            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    for c in 0..d {
                        d_att_msg[i * d + c] = 0.0;
                    }
                }
            }
            let mut d_attn = vec![0.0f32; w * w];
            let mut d_v_att = vec![0.0f32; w * d];
            mm_nn_bwd(
                &st.attn,
                &st.v_att,
                &d_att_msg,
                &mut d_attn,
                &mut d_v_att,
                w,
                w,
                d,
            );
            let mut d_att_logits = vec![0.0f32; w * w];
            softmax_rows_masked_bwd(
                &st.attn,
                &enc.mask,
                &d_attn,
                &mut d_att_logits,
                w,
                w,
                1.0,
            );

            let mut d_r_hat_prev = vec![0.0f32; w * w];
            let wd = p[lay.s_att_d];
            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    continue;
                }
                for j in 0..w {
                    if enc.mask[j] <= 0.5 {
                        continue;
                    }
                    let idx = i * w + j;
                    let dal = d_att_logits[idx];
                    grads[lay.s_att_r] += dal * enc.rel_mat[idx];
                    grads[lay.s_att_d] += dal * (enc.rel_mat[idx] - st.r_hat_prev[idx]);
                    d_r_hat_prev[idx] -= dal * wd;
                    let phi = &cache.phi_pair[idx * PAIR_DIM..(idx + 1) * PAIR_DIM];
                    for q in 0..PAIR_DIM {
                        grads[lay.v_att_pair + q] += dal * phi[q];
                    }
                }
            }
            linalg::vec_scale(&mut d_att_logits, inv_sqrt_d);
            let mut d_q_att = vec![0.0f32; w * d];
            let mut d_k_att = vec![0.0f32; w * d];
            mm_nt_bwd(
                &st.q_att,
                &st.k_att,
                &d_att_logits,
                &mut d_q_att,
                &mut d_k_att,
                w,
                d,
                w,
            );
            linear_bwd_span(p, grads, lay.l_v, &st.u, &d_v_att, &mut d_u, w);
            linear_bwd_span(p, grads, lay.l_k, &st.u, &d_k_att, &mut d_u, w);
            linear_bwd_span(p, grads, lay.l_q, &st.u, &d_q_att, &mut d_u, w);

            let mut d_p_delta = vec![0.0f32; w * w];
            mm_nn_bwd(
                &st.p_delta,
                &st.u,
                &d_err_msg,
                &mut d_p_delta,
                &mut d_u,
                w,
                w,
                d,
            );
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

            let mut d_p_eq_unused = vec![0.0f32; w * w];
            mm_nn_bwd(
                &cache.p_eq,
                &st.u,
                &d_eq_msg,
                &mut d_p_eq_unused,
                &mut d_u,
                w,
                w,
                d,
            );

            let mut d_r_mem = vec![0.0f32; w * dv];
            linear_bwd_span(p, grads, lay.l_mout, &st.r_mem, &d_m_ctx, &mut d_r_mem, w);
            let mut d_q_mem = vec![0.0f32; w * dk];
            mm_nn_bwd(
                &st.q_mem,
                &st.m_prev,
                &d_r_mem,
                &mut d_q_mem,
                &mut d_m_prev,
                w,
                dk,
                dv,
            );
            let mut d_q_mem_pre = vec![0.0f32; w * dk];
            for i in 0..(w * dk) {
                d_q_mem_pre[i] = d_q_mem[i] * (1.0 - st.q_mem[i] * st.q_mem[i]);
            }
            linear_bwd_span(p, grads, lay.l_qm, &st.u, &d_q_mem_pre, &mut d_u, w);

            let mut d_u_pre = vec![0.0f32; w * d];
            ln_bwd_span(p, grads, lay.ln_u, &st.ln_u_cache, &d_u, &mut d_u_pre, w);
            for i in 0..(w * d) {
                d_h_prev[i] += d_u_pre[i];
            }
            let mut d_in_cat = vec![0.0f32; w * IN_RAW_DIM];
            linear_bwd_span(p, grads, lay.l_in, &st.in_cat, &d_u_pre, &mut d_in_cat, w);

            for i in 0..w {
                if enc.mask[i] <= 0.5 {
                    continue;
                }
                let base = i * IN_RAW_DIM + REL_DIM + POS_DIM;
                let de0 = d_in_cat[base] * st.inv_active;
                let de1 = d_in_cat[base + 1] * st.inv_active;
                let de2 = d_in_cat[base + 2] * st.inv_active;
                let de3 = d_in_cat[base + 3] * st.inv_active;
                for j in 0..w {
                    if enc.mask[j] <= 0.5 {
                        continue;
                    }
                    let idx = i * w + j;
                    let diff = enc.rel_mat[idx] - st.r_hat_prev[idx];
                    let sabs = (diff * diff + EPS_ABS).sqrt();
                    d_r_hat_prev[idx] += -de0 - de1 * (diff / sabs) + de2 - 2.0 * de3 * diff;
                }
            }

            d_h_from_next = d_h_prev;
            d_m_from_next = d_m_prev;
            d_r_hat_from_next = d_r_hat_prev;
        }

        rep.total_loss = total_loss;
        rep
    }

    /// Forward + exact analytical BPTT with externally supplied fixed `bad_rels`.
    /// Accumulates gradients into `grads` (caller zeroes `grads`).
    pub fn loss_and_grads_fixed(
        &self,
        enc: &EncodedWindow,
        m_init: &[f32],
        bad_rels: Option<&[(Vec<f32>, bool)]>,
        ctrl: RunControls,
        grads: &mut [f32],
    ) -> LossReport {
        let cache = self.forward_cache(enc, m_init, ctrl);
        self.backward_from_cache(
            enc,
            &cache,
            bad_rels,
            ctrl,
            1.0,
            None,
            None,
            None,
            None,
            grads,
        )
    }

    /// Single-window training step: forward, soft-weighted corruption sampling,
    /// and exact analytical BPTT. Accumulates gradients into `grads`.
    pub fn loss_and_grads_train(
        &self,
        enc: &EncodedWindow,
        m_init: &[f32],
        ctrl: RunControls,
        rng: &mut Rng,
        grads: &mut [f32],
    ) -> (LossReport, Vec<f32>) {
        let cache = self.forward_cache(enc, m_init, ctrl);
        let bad_rels = self.sample_bad_rels(&cache, rng);
        let rep = self.backward_from_cache(
            enc,
            &cache,
            Some(&bad_rels),
            ctrl,
            1.0,
            None,
            None,
            None,
            None,
            grads,
        );
        let m_final = cache
            .steps
            .last()
            .map(|s| s.m_next.clone())
            .unwrap_or_else(|| m_init.to_vec());
        (rep, m_final)
    }

    /// Multi-chunk Option C training: infers ONE conclusion `(R_soft(C), alive)` from
    /// `chunks[0]`, then unrolls the autonomous blind Mold continuously across all
    /// chunks `chunks[0..]` carrying `(m_mold, prev_ctx)` and global phase
    /// `0, len_0, len_0 + len_1, ...` — ZERO reads of future `E` chunks by the Mold.
    /// Reduces bit-for-bit to `loss_and_grads_fixed` when `chunks.len() == 1`.
    pub fn loss_and_grads_stream(
        &self,
        chunks: &[EncodedWindow],
        m_init: &[f32],
        ctrl: RunControls,
        rng: &mut Rng,
        grads: &mut [f32],
    ) -> (LossReport, Vec<f32>) {
        if chunks.is_empty() {
            return (LossReport::default(), m_init.to_vec());
        }
        let cache0 = self.forward_cache(&chunks[0], m_init, ctrl);
        let bad_rels = self.sample_bad_rels(&cache0, rng);
        self.stream_backward_impl(chunks, &cache0, Some(&bad_rels), ctrl, m_init, grads)
    }

    /// Deterministic multi-chunk loss + BPTT with fixed `bad_rels` (for DIAG 1 checks).
    pub fn loss_and_grads_stream_fixed(
        &self,
        chunks: &[EncodedWindow],
        m_init: &[f32],
        bad_rels: Option<&[(Vec<f32>, bool)]>,
        ctrl: RunControls,
        grads: &mut [f32],
    ) -> (LossReport, Vec<f32>) {
        if chunks.is_empty() {
            return (LossReport::default(), m_init.to_vec());
        }
        let cache0 = self.forward_cache(&chunks[0], m_init, ctrl);
        self.stream_backward_impl(chunks, &cache0, bad_rels, ctrl, m_init, grads)
    }

    fn stream_backward_impl(
        &self,
        chunks: &[EncodedWindow],
        cache0: &ForwardCache,
        bad_rels: Option<&[(Vec<f32>, bool)]>,
        ctrl: RunControls,
        m_init: &[f32],
        grads: &mut [f32],
    ) -> (LossReport, Vec<f32>) {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let d = self.cfg.h_dim;
        let dk = self.cfg.mem_dk;
        let dv = self.cfg.mem_dv;
        let n_chunks = chunks.len();
        let chunk_w = 1.0 / (n_chunks as f32);

        if n_chunks == 1 {
            let rep = self.backward_from_cache(
                &chunks[0],
                cache0,
                bad_rels,
                ctrl,
                1.0,
                None,
                None,
                None,
                None,
                grads,
            );
            let m_final = cache0
                .steps
                .last()
                .map(|s| s.m_next.clone())
                .unwrap_or_else(|| m_init.to_vec());
            return (rep, m_final);
        }

        let last_st = cache0
            .steps
            .last()
            .expect("ForwardCache must contain at least one step");
        let mut stream_caches = Vec::with_capacity(n_chunks - 1);
        let mut prev_m = last_st.mold.m_final.clone();
        let mut prev_ctx = last_st.mold.ctx_final.clone();
        let mut start_phase = chunks[0].active_len;

        for enc_c in &chunks[1..] {
            let mc = self.mold_rollout_fwd(
                &last_st.r_soft_c,
                &last_st.alive,
                w,
                enc_c.active_len,
                start_phase,
                Some((&prev_m, &prev_ctx)),
                ctrl.mold_discrete_fb,
            );
            prev_m = mc.m_final.clone();
            prev_ctx = mc.ctx_final.clone();
            start_phase = start_phase.saturating_add(enc_c.active_len);
            stream_caches.push(mc);
        }

        let mut d_m_carry = vec![0.0f32; dk * dv];
        let mut d_ctx_carry = vec![0.0f32; d];
        let mut d_r_soft_c_extra = vec![0.0f32; lc * lc];
        let mut d_alive_extra = vec![0.0f32; lc];
        let mut stream_bce_sum = 0.0f32;
        let mut stream_ent_a_sum = 0.0f32;

        for idx in (0..stream_caches.len()).rev() {
            let enc_c = &chunks[idx + 1];
            let mc = &stream_caches[idx];
            let (bce_c, eff_c) = matrix_bce_fwd(&mc.r_hat, &enc_c.rel_mat, &enc_c.mask, w);
            stream_bce_sum += chunk_w * bce_c;
            let mut d_r_hat_c = vec![0.0f32; w * w];
            matrix_bce_bwd(
                &mc.r_hat,
                &enc_c.rel_mat,
                &enc_c.mask,
                chunk_w,
                eff_c,
                &mut d_r_hat_c,
                w,
            );
            let mut d_a_extra_c = vec![0.0f32; w * lc];
            let ea_c = row_entropy_masked_fwd_bwd(
                &mc.a_probs,
                &enc_c.mask,
                w,
                lc,
                chunk_w * self.cfg.ent_a_weight,
                &mut d_a_extra_c,
            );
            stream_ent_a_sum += chunk_w * self.cfg.ent_a_weight * ea_c;

            let (dm, dc) = self.mold_rollout_bwd(
                mc,
                &last_st.r_soft_c,
                &last_st.alive,
                &d_r_hat_c,
                if self.cfg.ent_a_weight > 0.0 {
                    Some(&d_a_extra_c)
                } else {
                    None
                },
                Some(&d_m_carry),
                Some(&d_ctx_carry),
                grads,
                &mut d_r_soft_c_extra,
                &mut d_alive_extra,
            );
            d_m_carry = dm;
            d_ctx_carry = dc;
        }

        let mut rep = self.backward_from_cache(
            &chunks[0],
            cache0,
            bad_rels,
            ctrl,
            chunk_w,
            Some(&d_m_carry),
            Some(&d_ctx_carry),
            Some(&d_r_soft_c_extra),
            Some(&d_alive_extra),
            grads,
        );
        rep.final_bce = chunk_w * rep.final_bce + stream_bce_sum;
        rep.total_loss += stream_bce_sum + stream_ent_a_sum;
        let m_final = last_st.m_next.clone();
        (rep, m_final)
    }

    /// Full reflexive window inference using the autonomous blind Mold (`m_mold_0 = 0`)
    /// and class-MAP conclusion transduction aligned with value purity.
    /// Reports all three soft/hard gaps plus discrete blind-rollout verification.
    pub fn infer_window(
        &self,
        enc: &EncodedWindow,
        effect_bytes: &[u8],
        m_init: &[f32],
    ) -> WindowInference {
        let w = self.cfg.win_len;
        let lc = self.cfg.conc_max;
        let ctrl_soft = RunControls {
            mold_discrete_fb: false,
            ..RunControls::inference()
        };
        let cache = self.forward_cache(enc, m_init, ctrl_soft);
        let mut step_traces = Vec::with_capacity(cache.steps.len());

        let mut last_a_disc_pad = vec![0.0f32; w * lc];
        let mut last_r_regen_pad = vec![0.0f32; w * w];
        let mut last_regen_bytes = Vec::new();
        let mut last_regen_ptrs = Vec::new();
        let mut last_first_conflict = None;

        for (s, st) in cache.steps.iter().enumerate() {
            let active_conc_len = count_active_slots(&st.alive);
            let (conc_bytes, conc_src_idx) = transduce_conclusion_class_map(
                effect_bytes,
                &st.b_probs,
                lc,
                active_conc_len,
                w,
            );
            let blind = self.mold_rollout_discrete(&conc_bytes, enc.active_len, 0, None);

            let mut a_disc_pad = vec![0.0f32; w * lc];
            let mut r_regen_pad = vec![0.0f32; w * w];
            for i in 0..enc.active_len {
                a_disc_pad[i * lc..(i + 1) * lc]
                    .copy_from_slice(&blind.a_probs_soft[i * lc..(i + 1) * lc]);
                for j in 0..enc.active_len {
                    r_regen_pad[i * w + j] = blind.r_regen_disc[i * enc.active_len + j];
                }
            }

            let stats = perm_match_stats(&effect_bytes[..enc.active_len], &blind.regen_bytes);
            let gaps = compute_soft_hard_gaps(
                &st.alive,
                &st.b_probs,
                &st.mold.a_probs,
                &enc.rel_mat,
                &enc.mask,
                &st.mold.r_hat,
                &r_regen_pad,
                w,
                lc,
            );
            let (soft_mse, _) = matrix_mse_fwd(&st.mold.r_hat, &enc.rel_mat, &enc.mask, w);

            if s + 1 == cache.steps.len() {
                last_a_disc_pad = a_disc_pad;
                last_r_regen_pad = r_regen_pad.clone();
                last_regen_bytes = blind.regen_bytes.clone();
                last_regen_ptrs = blind.regen_ptrs;
                last_first_conflict = stats.first_conflict_idx;
            }

            step_traces.push(StepTrace {
                step: s,
                conc_bytes,
                conc_src_idx,
                alive: st.alive.clone(),
                active_conc_len,
                soft_bce: gaps.bce_soft,
                soft_mse,
                disc_bce: gaps.bce_disc,
                discrete_exact_bijection: stats.exact_bijection,
                discrete_pair_acc: stats.pair_accuracy(),
                regen_bytes: blind.regen_bytes,
                r_hat_soft: st.mold.r_hat.clone(),
                r_regen_discrete: r_regen_pad,
                gaps,
            });
        }

        let last_st = cache.steps.last().expect("n_steps >= 1");
        let last_tr = step_traces.last().expect("n_steps >= 1");

        WindowInference {
            conc_bytes: last_tr.conc_bytes.clone(),
            conc_src_idx: last_tr.conc_src_idx.clone(),
            alive: last_st.alive.clone(),
            active_conc_len: last_tr.active_conc_len,
            b_probs: last_st.b_probs.clone(),
            a_probs: last_st.mold.a_probs.clone(),
            a_probs_discrete: last_a_disc_pad,
            raw_diag: last_st.raw_diag.clone(),
            r_soft_c: last_st.r_soft_c.clone(),
            r_hat_soft: last_st.mold.r_hat.clone(),
            r_hat_discrete: last_r_regen_pad,
            regen_discrete_bytes: last_regen_bytes,
            regen_ptrs: last_regen_ptrs,
            m_final: last_st.m_next.clone(),
            mold_m_final: last_st.mold.m_final.clone(),
            soft_bce: last_tr.soft_bce,
            disc_bce: last_tr.disc_bce,
            discrete_exact_bijection: last_tr.discrete_exact_bijection,
            discrete_pair_acc: last_tr.discrete_pair_acc,
            first_conflict_idx: last_first_conflict,
            gaps: last_tr.gaps.clone(),
            step_traces,
        }
    }

    /// Autonomous blind Mold evaluation from `m_mold_0 = 0` (ZERO access to `E` or `M_enc`).
    /// Returns `(a_probs, r_hat)` over `target_len` positions starting at `start_phase`.
    pub fn eval_mold_external(
        &self,
        r_c: &[f32],
        alive: &[f32],
        target_len: usize,
        start_phase: usize,
        discrete_fb: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let mc = self.mold_rollout_fwd(
            r_c,
            alive,
            target_len,
            target_len,
            start_phase,
            None,
            discrete_fb,
        );
        (mc.a_probs, mc.r_hat)
    }

    /// Direct algebraic evaluation `R_hat = A * R(C) * A^T` holding emission matrix `a_probs`
    /// fixed (isolates direct relational dependence on `R(C)` from Mold routing shifts).
    pub fn eval_mold_fixed_a(&self, a_probs: &[f32], r_c: &[f32], rows: usize) -> Vec<f32> {
        let lc = self.cfg.conc_max;
        let tr_mat = linalg::matmul_nn_fwd(a_probs, r_c, rows, lc, lc);
        linalg::matmul_nt_fwd(&tr_mat, a_probs, rows, lc, rows)
    }
}

/// Decoupled AdamW optimizer with global L2 gradient-norm clipping.
/// Refuses non-finite gradient batches without corrupting model weights.
pub struct AdamW {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub wd: f32,
}

impl AdamW {
    pub fn new(n_params: usize, wd: f32) -> Self {
        Self {
            m: vec![0.0f32; n_params],
            v: vec![0.0f32; n_params],
            t: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            wd,
        }
    }

    /// Applies one AdamW update and returns the pre-clip global L2 gradient norm.
    /// If any gradient is non-finite, skips the parameter update and returns the
    /// non-finite norm so callers detect instability immediately.
    pub fn step(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        decay_mask: &[bool],
        lr: f32,
        max_grad_norm: f32,
    ) -> f32 {
        let mut sq_sum = 0.0f64;
        for &g in grads {
            if !g.is_finite() {
                return f32::NAN;
            }
            sq_sum += (g as f64) * (g as f64);
        }
        let raw_norm = sq_sum.sqrt() as f32;
        if !raw_norm.is_finite() {
            return raw_norm;
        }
        let clip_scale = if max_grad_norm > 0.0 && raw_norm > max_grad_norm {
            max_grad_norm / raw_norm
        } else {
            1.0
        };

        self.t = self.t.saturating_add(1);
        let t_f = self.t as f64;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = (1.0 - (b1 as f64).powf(t_f)) as f32;
        let bc2 = (1.0 - (b2 as f64).powf(t_f)) as f32;
        let wd = self.wd;
        let eps = self.eps;

        for i in 0..params.len() {
            let g = grads[i] * clip_scale;
            let mi = b1 * self.m[i] + (1.0 - b1) * g;
            let vi = b2 * self.v[i] + (1.0 - b2) * g * g;
            self.m[i] = mi;
            self.v[i] = vi;

            if decay_mask[i] && wd > 0.0 {
                params[i] *= 1.0 - lr * wd;
            }
            let m_hat = mi / bc1;
            let v_hat = (vi / bc2).max(0.0);
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
        raw_norm
    }
}

// ============================================================================
// Private exact mathematical helpers (accumulating adjoints `+=`)
// ============================================================================

const BCE_EPS: f32 = 1e-6;
const ENT_EPS: f32 = 1e-6;

#[inline]
fn step_weight_for(step_idx: usize, n_steps: usize, step_loss_decay: f32) -> f32 {
    if n_steps <= 1 || step_idx + 1 == n_steps {
        1.0
    } else {
        step_loss_decay / ((n_steps - 1) as f32)
    }
}

#[inline]
fn silu_bwd_elem(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

/// Backward for `C = A @ B` where `A: [m, k]`, `B: [k, n]`, `C: [m, n]`.
#[allow(clippy::too_many_arguments)]
fn mm_nn_bwd(
    a: &[f32],
    b: &[f32],
    dc: &[f32],
    da: &mut [f32],
    db: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let dc_row = &dc[i * n..(i + 1) * n];
        let da_row = &mut da[i * k..(i + 1) * k];
        for p in 0..k {
            let b_row = &b[p * n..(p + 1) * n];
            let db_row = &mut db[p * n..(p + 1) * n];
            let a_ip = a_row[p];
            let mut acc = 0.0f32;
            for j in 0..n {
                let dcij = dc_row[j];
                acc += dcij * b_row[j];
                db_row[j] += a_ip * dcij;
            }
            da_row[p] += acc;
        }
    }
}

/// Backward for `C = A @ B^T` where `A: [m, k]`, `B: [n, k]`, `C: [m, n]`.
#[allow(clippy::too_many_arguments)]
fn mm_nt_bwd(
    a: &[f32],
    b: &[f32],
    dc: &[f32],
    da: &mut [f32],
    db: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let dc_row = &dc[i * n..(i + 1) * n];
        let da_row = &mut da[i * k..(i + 1) * k];
        for j in 0..n {
            let dcij = dc_row[j];
            if dcij == 0.0 {
                continue;
            }
            let b_row = &b[j * k..(j + 1) * k];
            let db_row = &mut db[j * k..(j + 1) * k];
            for p in 0..k {
                da_row[p] += dcij * b_row[p];
                db_row[p] += dcij * a_row[p];
            }
        }
    }
}

/// Backward for masked row-wise softmax with temperature `temp`.
fn softmax_rows_masked_bwd(
    probs: &[f32],
    col_mask: &[f32],
    dprobs: &[f32],
    dlogits: &mut [f32],
    rows: usize,
    cols: usize,
    temp: f32,
) {
    let inv_t = 1.0 / temp.max(1e-4);
    for r in 0..rows {
        let pr = &probs[r * cols..(r + 1) * cols];
        let dpr = &dprobs[r * cols..(r + 1) * cols];
        let dlr = &mut dlogits[r * cols..(r + 1) * cols];
        let mut dp = 0.0f32;
        for c in 0..cols {
            if col_mask[c] > 0.5 {
                dp += pr[c] * dpr[c];
            }
        }
        for c in 0..cols {
            if col_mask[c] > 0.5 {
                dlr[c] += pr[c] * (dpr[c] - dp) * inv_t;
            }
        }
    }
}

/// Backward for masked mean pooling along rows.
fn masked_mean_pool_bwd(
    mask: &[f32],
    eff_count: f32,
    d_pool: &[f32],
    d_x: &mut [f32],
    rows: usize,
    cols: usize,
) {
    if eff_count <= 0.0 {
        return;
    }
    let inv = 1.0 / eff_count;
    for r in 0..rows {
        if mask[r] <= 0.5 {
            continue;
        }
        let dst = &mut d_x[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c] += d_pool[c] * inv;
        }
    }
}

/// Exact adjoint for delta-rule matrix memory update shared by encoder & blind Mold.
#[allow(clippy::too_many_arguments)]
fn delta_mem_bwd(
    m_prev: &[f32],
    k_raw: &[f32],
    k_inv_norm: f32,
    k_w: &[f32],
    v_w: &[f32],
    beta: f32,
    decay: f32,
    m_d: &[f32],
    delta: &[f32],
    d_m_next: &[f32],
    dk: usize,
    dv: usize,
    d_m_prev: &mut [f32],
    d_k_raw: &mut [f32],
    d_v_pre: &mut [f32],
    d_beta_pre: &mut f32,
    d_dec_pre: &mut f32,
) {
    let mut d_m_d = d_m_next.to_vec();
    let mut d_k_w = vec![0.0f32; dk];
    let mut d_delta = vec![0.0f32; dv];
    let mut d_beta = 0.0f32;

    for i in 0..dk {
        let ki = k_w[i];
        let bki = beta * ki;
        let row_off = i * dv;
        let mut dki = 0.0f32;
        for j in 0..dv {
            let dm = d_m_next[row_off + j];
            let dj = delta[j];
            d_beta += dm * ki * dj;
            dki += dm * beta * dj;
            d_delta[j] += dm * bki;
        }
        d_k_w[i] += dki;
    }

    // delta = v_w - v_old,  v_old[j] = sum_i k_w[i] * m_d[i, j]
    for j in 0..dv {
        let dv_j = d_delta[j];
        d_v_pre[j] += dv_j * (1.0 - v_w[j] * v_w[j]);
        let d_vold_j = -dv_j;
        for i in 0..dk {
            let idx = i * dv + j;
            d_k_w[i] += d_vold_j * m_d[idx];
            d_m_d[idx] += d_vold_j * k_w[i];
        }
    }

    let mut d_decay = 0.0f32;
    for idx in 0..(dk * dv) {
        let dm = d_m_d[idx];
        d_decay += dm * m_prev[idx];
        d_m_prev[idx] += decay * dm;
    }

    // L2 key normalization backward (exact with EPS_NORM)
    let _ = k_raw;
    let mut dot_dk_kw = 0.0f32;
    for i in 0..dk {
        dot_dk_kw += d_k_w[i] * k_w[i];
    }
    for i in 0..dk {
        d_k_raw[i] += k_inv_norm * (d_k_w[i] - k_w[i] * dot_dk_kw);
    }

    *d_beta_pre += d_beta * beta * (1.0 - beta);
    *d_dec_pre += d_decay * decay * (1.0 - decay);
}

fn matrix_bce_fwd(pred: &[f32], target: &[f32], mask: &[f32], size: usize) -> (f32, f32) {
    let mut sum = 0.0f32;
    let mut cnt = 0.0f32;
    for i in 0..size {
        if mask[i] <= 0.5 {
            continue;
        }
        for j in 0..size {
            if mask[j] <= 0.5 {
                continue;
            }
            let idx = i * size + j;
            let t = target[idx];
            let p = pred[idx].clamp(BCE_EPS, 1.0 - BCE_EPS);
            sum -= t * p.ln() + (1.0 - t) * (1.0 - p).ln();
            cnt += 1.0;
        }
    }
    let eff = cnt.max(1.0);
    (sum / eff, eff)
}

fn matrix_bce_bwd(
    pred: &[f32],
    target: &[f32],
    mask: &[f32],
    d_loss: f32,
    eff_pairs: f32,
    dpred: &mut [f32],
    size: usize,
) {
    let scale = d_loss / eff_pairs;
    for i in 0..size {
        if mask[i] <= 0.5 {
            continue;
        }
        for j in 0..size {
            if mask[j] <= 0.5 {
                continue;
            }
            let idx = i * size + j;
            let p = pred[idx];
            if p <= BCE_EPS || p >= 1.0 - BCE_EPS {
                continue;
            }
            let t = target[idx];
            dpred[idx] += scale * (p - t) / (p * (1.0 - p));
        }
    }
}

/// Smooth row entropy `-(p * ln(p + eps))` averaged over active rows.
fn row_entropy_masked_fwd_bwd(
    probs: &[f32],
    row_mask: &[f32],
    rows: usize,
    cols: usize,
    scale: f32,
    d_probs: &mut [f32],
) -> f32 {
    let mut active = 0.0f32;
    for &m in &row_mask[..rows] {
        if m > 0.5 {
            active += 1.0;
        }
    }
    if active == 0.0 {
        return 0.0;
    }
    let inv_r = 1.0 / active;
    let mut sum = 0.0f32;
    for r in 0..rows {
        if row_mask[r] <= 0.5 {
            continue;
        }
        let base = r * cols;
        for c in 0..cols {
            let p = probs[base + c];
            let lp = (p + ENT_EPS).ln();
            sum -= p * lp;
            if scale != 0.0 {
                d_probs[base + c] += -scale * inv_r * (lp + p / (p + ENT_EPS));
            }
        }
    }
    sum * inv_r
}

/// Alive-weighted smooth pointer entropy `H(B)` (optional; purity supersedes it).
#[allow(clippy::too_many_arguments)]
fn pointer_entropy_b_fwd_bwd(
    b_probs: &[f32],
    alive: &[f32],
    alive_sum: f32,
    col_mask: &[f32],
    lc: usize,
    w: usize,
    scale: f32,
    d_b_probs: &mut [f32],
    d_alive: &mut [f32],
) -> f32 {
    let mut h_rows = vec![0.0f32; lc];
    let mut num = 0.0f32;
    for k in 0..lc {
        let base = k * w;
        let mut hk = 0.0f32;
        for j in 0..w {
            if col_mask[j] <= 0.5 {
                continue;
            }
            let p = b_probs[base + j];
            hk -= p * (p + ENT_EPS).ln();
        }
        h_rows[k] = hk;
        num += alive[k] * hk;
    }
    let mean_ent = num / alive_sum;
    if scale != 0.0 {
        let inv_s = scale / alive_sum;
        let sub = if alive_sum > 1.0 { mean_ent } else { 0.0 };
        for k in 0..lc {
            d_alive[k] += inv_s * (h_rows[k] - sub);
            let ak_scale = inv_s * alive[k];
            let base = k * w;
            for j in 0..w {
                if col_mask[j] <= 0.5 {
                    continue;
                }
                let p = b_probs[base + j];
                let lp = (p + ENT_EPS).ln();
                d_b_probs[base + j] += -ak_scale * (lp + p / (p + ENT_EPS));
            }
        }
    }
    mean_ent
}