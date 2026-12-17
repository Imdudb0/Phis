//! Minimal and complete S_256-equivariant relational interface.
//!
//! Theorem: for every byte sequence `E` with `|E| <= 256`,
//!   `R(E') = R(E)  <=>  exists pi in S_256 such that E' = pi o E`,
//! where `R(E)_{ij} = 1[E_i == E_j]`. Thus `R(E)` is the exact minimal and
//! complete content-free perception interface (no raw byte identity ever enters
//! neural weights). Likewise, emitting bytes in `E`'s alphabet without an
//! arbitrary canonical labeling requires pointer transduction from `E`.
//!
//! Note: `S_256` equivariance is guaranteed by construction (regression check,
//! NOT proof of learning). `FeatureMode` provides a strict step-by-step
//! ablation ladder to measure the optimization bias of every derived feature
//! after the objective is repaired.

use crate::linalg::Rng;

pub const REL_DIM: usize = 12;
pub const POS_DIM: usize = 16;
pub const PAIR_DIM: usize = 10;
pub const PHASE_DIM: usize = 16;

/// Controlled ablation ladder for derived relational/positional features.
/// All modes share identical tensor dimensions (`REL_DIM`, `POS_DIM`, `PAIR_DIM`)
/// so comparisons isolate feature bias rather than changing parameter count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureMode {
    /// Baseline with all legacy derived features enabled (periods [2,3,4,5,8,16],
    /// cos(tau*d/2) and cos(tau*d/3) attention biases, node_rel, row/col).
    /// Keep solely to validate the repaired objective before ablating upward.
    LegacyFull = 0,
    /// Step (a): zero out cos(tau*d/2) and cos(tau*d/3) pair-attention shortcuts.
    NoPairCos23 = 1,
    /// Step (b): also replace hardcoded periods [2,3,4,5,8,16] with pure dyadic bits.
    DyadicPos = 2,
    /// Step (c): also zero out handcrafted `node_rel` features (R + err_feat only).
    NoNodeRel = 3,
    /// Step (d): also zero out hardcoded raster row/col coordinates.
    Minimal = 4,
}

impl FeatureMode {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(FeatureMode::LegacyFull),
            1 => Ok(FeatureMode::NoPairCos23),
            2 => Ok(FeatureMode::DyadicPos),
            3 => Ok(FeatureMode::NoNodeRel),
            4 => Ok(FeatureMode::Minimal),
            other => Err(format!("invalid FeatureMode tag: {}", other)),
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "legacy" | "full" | "legacy-full" => Ok(FeatureMode::LegacyFull),
            "no-pair-cos" | "no-pair-cos23" | "a" => Ok(FeatureMode::NoPairCos23),
            "dyadic" | "dyadic-pos" | "b" => Ok(FeatureMode::DyadicPos),
            "no-node-rel" | "c" => Ok(FeatureMode::NoNodeRel),
            "minimal" | "d" => Ok(FeatureMode::Minimal),
            other => Err(format!(
                "unknown feature mode '{}' (expected: legacy, no-pair-cos, dyadic, no-node-rel, minimal)",
                other
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FeatureMode::LegacyFull => "legacy_full",
            FeatureMode::NoPairCos23 => "no_pair_cos23",
            FeatureMode::DyadicPos => "dyadic_pos",
            FeatureMode::NoNodeRel => "no_node_rel",
            FeatureMode::Minimal => "minimal",
        }
    }

    #[inline]
    pub fn use_pair_cos23(self) -> bool {
        (self as u8) < (FeatureMode::NoPairCos23 as u8)
    }

    #[inline]
    pub fn use_periods_35(self) -> bool {
        (self as u8) < (FeatureMode::DyadicPos as u8)
    }

    #[inline]
    pub fn use_node_rel(self) -> bool {
        (self as u8) < (FeatureMode::NoNodeRel as u8)
    }

    #[inline]
    pub fn use_row_col(self) -> bool {
        (self as u8) < (FeatureMode::Minimal as u8)
    }
}

#[derive(Clone, Debug)]
pub struct EncodedWindow {
    pub active_len: usize,
    pub win_len: usize,
    pub win_width: usize,
    pub feature_mode: FeatureMode,
    pub mask: Vec<f32>,      // [win_len]
    pub rel_mat: Vec<f32>,   // [win_len * win_len], R_ij = 1[E_i == E_j]
    pub node_rel: Vec<f32>,  // [win_len * REL_DIM] (zeroed in NoNodeRel / Minimal)
    pub pos_feat: Vec<f32>,  // [win_len * POS_DIM]
    pub distinct_count: usize,
}

#[derive(Clone, Debug)]
pub struct ConclusionCandidate {
    pub bytes: Vec<u8>,
    pub src_idx: Vec<usize>,
    pub log_prob: f32,
    pub is_greedy: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SoftHardGapStats {
    /// Gap 1 (length gate): soft sum, hard count (`alive >= 0.5`), max distance from {0,1}.
    pub alive_soft_sum: f32,
    pub alive_hard_count: usize,
    pub gate_fuzziness: f32,
    /// Gap 2 (transduction purity): raw `diag_k(B * R * B^T)` over active slots (1.0 = pure value).
    pub b_purity_mean: f32,
    pub b_purity_min: f32,
    /// Gap 3 (regeneration sharpness): `max_k A[i, k]` over active effect positions (1.0 = sharp).
    pub a_sharpness_mean: f32,
    pub a_sharpness_min: f32,
    /// Soft vs discrete relational BCE (strictly diagnostic; NEVER fed into gradients).
    pub bce_soft: f32,
    pub bce_disc: f32,
}

/// Candidate raster widths for abducting 2D topology from a raw 1D byte stream
/// instead of imposing an arbitrary hardcoded `win_width`.
/// Returns `1` plus every exact divisor of `len` in `2..=max_width.min(len)`.
pub fn candidate_raster_widths(len: usize, max_width: usize) -> Vec<usize> {
    if len == 0 {
        return vec![1];
    }
    let cap = max_width.max(1).min(len);
    let mut out = vec![1usize];
    for w in 2..=cap {
        if len % w == 0 {
            out.push(w);
        }
    }
    out
}

/// Pure positional encoding for a `(win_len, win_width)` viewport under `mode`.
/// Contains zero byte content.
/// - `LegacyFull` / `NoPairCos23`: slots `4..16` use harmonics `[2, 3, 4, 5, 8, 16]`.
/// - `DyadicPos` / `NoNodeRel` / `Minimal`: slots `4..16` use 12 centered binary bits of `i`
///   (`-1.0` for bit 0, `+1.0` for bit 1), eliminating linear period-3 and period-5 shortcuts.
/// - `Minimal`: slots `2..4` (raster `col`/`row`) are zeroed.
pub fn build_pos_features_mode(
    win_len: usize,
    win_width: usize,
    active_len: usize,
    mode: FeatureMode,
) -> Vec<f32> {
    let mut out = vec![0.0f32; win_len * POS_DIM];
    let w_eff = win_width.max(1);
    let n_rows = win_len.div_ceil(w_eff).max(1);
    let w_denom = win_len.saturating_sub(1).max(1) as f32;
    let a_denom = active_len.saturating_sub(1).max(1) as f32;
    let c_denom = w_eff.saturating_sub(1).max(1) as f32;
    let r_denom = n_rows.saturating_sub(1).max(1) as f32;
    let use_rc = mode.use_row_col();
    let use_p35 = mode.use_periods_35();
    const LEGACY_PERIODS: [f32; 6] = [2.0, 3.0, 4.0, 5.0, 8.0, 16.0];

    for i in 0..win_len {
        let base = i * POS_DIM;
        let fi = i as f32;
        out[base] = fi / w_denom;
        out[base + 1] = if i < active_len { fi / a_denom } else { 0.0 };
        if use_rc {
            out[base + 2] = if w_eff > 1 {
                ((i % w_eff) as f32) / c_denom
            } else {
                0.0
            };
            out[base + 3] = if n_rows > 1 {
                ((i / w_eff) as f32) / r_denom
            } else {
                0.0
            };
        }
        if use_p35 {
            for (k, &p) in LEGACY_PERIODS.iter().enumerate() {
                let angle = std::f32::consts::TAU * fi / p;
                out[base + 4 + 2 * k] = angle.sin();
                out[base + 5 + 2 * k] = angle.cos();
            }
        } else {
            for b in 0..12 {
                out[base + 4 + b] = if ((i >> b) & 1) == 1 { 1.0 } else { -1.0 };
            }
        }
    }
    out
}

/// Pure positional pair basis `phi(i, j)` of dim `PAIR_DIM` under `mode`.
/// - `0`: signed relative order `diff / w_denom` (enables learning `is_first` via 1 attention hop).
/// - `1`: `|diff| / w_denom`.
/// - `2`: `1[i == j]`.
/// - `3`: `1[|i - j| == 1]` (1D stream adjacency).
/// - `4..6`: `sin/cos(tau * diff / win_len)`.
/// - `6..8`: raster `row`/`col` deltas (zeroed in `Minimal`).
/// - `8..10`: `cos(tau * diff / 2)`, `cos(tau * diff / 3)` (zeroed in `NoPairCos23` and higher).
pub fn build_pair_features_mode(
    win_len: usize,
    win_width: usize,
    mode: FeatureMode,
) -> Vec<f32> {
    let mut out = vec![0.0f32; win_len * win_len * PAIR_DIM];
    let w_eff = win_width.max(1);
    let n_rows = win_len.div_ceil(w_eff).max(1);
    let w_denom = win_len.saturating_sub(1).max(1) as f32;
    let c_denom = w_eff.saturating_sub(1).max(1) as f32;
    let r_denom = n_rows.saturating_sub(1).max(1) as f32;
    let w_f = win_len.max(1) as f32;
    let tau = std::f32::consts::TAU;
    let use_rc = mode.use_row_col();
    let use_cos23 = mode.use_pair_cos23();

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
            out[base + 3] = if (j as isize - i as isize).abs() == 1 {
                1.0
            } else {
                0.0
            };
            out[base + 4] = (tau * diff / w_f).sin();
            out[base + 5] = (tau * diff / w_f).cos();
            if use_rc {
                out[base + 6] = if n_rows > 1 {
                    ((j / w_eff) as f32 - ri) / r_denom
                } else {
                    0.0
                };
                out[base + 7] = if w_eff > 1 {
                    ((j % w_eff) as f32 - ci) / c_denom
                } else {
                    0.0
                };
            }
            if use_cos23 {
                out[base + 8] = (tau * diff / 2.0).cos();
                out[base + 9] = (tau * diff / 3.0).cos();
            }
        }
    }
    out
}

/// Global continuous dyadic phase features for Option C's autonomous blind Mold rollout.
/// Never chunk-local (no `% win_len` and no `active_len`), no period-3/5 bias, and
/// integer-reduced before float conversion so large stream offsets stay accurate.
pub fn build_phase_features(start_phase: usize, count: usize) -> Vec<f32> {
    const DYADIC_PERIODS: [usize; 7] = [2, 4, 8, 16, 32, 64, 128];
    let mut out = vec![0.0f32; count * PHASE_DIM];
    let tau = std::f32::consts::TAU;
    for k in 0..count {
        let t = start_phase.saturating_add(k);
        let tf = t as f32;
        let base = k * PHASE_DIM;
        out[base] = tf / (tf + 16.0);
        out[base + 1] = tf / (tf + 64.0);
        for (p_idx, &p) in DYADIC_PERIODS.iter().enumerate() {
            let phase = ((t % p) as f32) / (p as f32);
            let angle = tau * phase;
            out[base + 2 + 2 * p_idx] = angle.sin();
            out[base + 3 + 2 * p_idx] = angle.cos();
        }
    }
    out
}

/// Exact number of equivalence classes in equality matrix `rel_mat` over active `mask`.
/// Strictly independent of `extract_node_rel_features` so `distinct_count` remains
/// available in `NoNodeRel` and `Minimal` ablation modes.
pub fn count_classes(rel_mat: &[f32], mask: &[f32], win_len: usize) -> usize {
    let mut classes = 0usize;
    for i in 0..win_len {
        if mask[i] <= 0.5 {
            continue;
        }
        let mut seen_before = false;
        for j in 0..i {
            if mask[j] > 0.5 && rel_mat[i * win_len + j] > 0.5 {
                seen_before = true;
                break;
            }
        }
        if !seen_before {
            classes += 1;
        }
    }
    classes
}

/// Intrinsic graph-topology node features derived solely from equality matrix `R`.
/// Disabled (zeroed) when `FeatureMode` reaches `NoNodeRel` or `Minimal`.
pub fn extract_node_rel_features(rel_mat: &[f32], mask: &[f32], win_len: usize) -> (Vec<f32>, usize) {
    let mut active_len = 0usize;
    for &m in &mask[..win_len] {
        if m > 0.5 {
            active_len += 1;
        }
    }
    let mut out = vec![0.0f32; win_len * REL_DIM];
    if active_len == 0 {
        return (out, 0);
    }
    let n_f = active_len as f32;
    let w_f = win_len.max(1) as f32;
    let w_span = win_len.saturating_sub(1).max(1) as f32;

    let mut distinct_so_far = 0usize;
    for i in 0..win_len {
        if mask[i] <= 0.5 {
            continue;
        }
        let mut first_idx = i;
        let mut prev_same: Option<usize> = None;
        let mut next_same: Option<usize> = None;
        let mut degree = 0.0f32;
        let mut count_before = 0.0f32;

        for j in 0..win_len {
            if mask[j] <= 0.5 {
                continue;
            }
            if rel_mat[i * win_len + j] > 0.5 {
                degree += 1.0;
                if j < first_idx {
                    first_idx = j;
                }
                if j < i {
                    count_before += 1.0;
                    prev_same = Some(j);
                } else if j > i && next_same.is_none() {
                    next_same = Some(j);
                }
            }
        }
        let is_first = if first_idx == i {
            distinct_so_far += 1;
            1.0
        } else {
            0.0
        };
        let prev_eq = if i > 0 && mask[i - 1] > 0.5 {
            rel_mat[i * win_len + (i - 1)]
        } else {
            0.0
        };
        let next_eq = if i + 1 < win_len && mask[i + 1] > 0.5 {
            rel_mat[i * win_len + (i + 1)]
        } else {
            0.0
        };
        let (prev_has, prev_dist) = match prev_same {
            Some(p) => (1.0, ((i - p) as f32) / w_f),
            None => (0.0, 0.0),
        };
        let (next_has, next_dist) = match next_same {
            Some(nx) => (1.0, ((nx - i) as f32) / w_f),
            None => (0.0, 0.0),
        };

        let base = i * REL_DIM;
        out[base] = 1.0;
        out[base + 1] = degree / n_f;
        out[base + 2] = is_first;
        out[base + 3] = (first_idx as f32) / w_span;
        out[base + 4] = prev_eq;
        out[base + 5] = next_eq;
        out[base + 6] = prev_dist;
        out[base + 7] = next_dist;
        out[base + 8] = count_before / n_f;
        out[base + 9] = (distinct_so_far as f32) / n_f;
        out[base + 10] = prev_has;
        out[base + 11] = next_has;
    }
    (out, distinct_so_far)
}

/// Encode up to `win_len` raw bytes into the minimal, complete S_256-equivariant view.
pub fn encode_window(
    bytes: &[u8],
    win_len: usize,
    win_width: usize,
    mode: FeatureMode,
) -> EncodedWindow {
    let active_len = bytes.len().min(win_len);
    let mut mask = vec![0.0f32; win_len];
    for m in mask.iter_mut().take(active_len) {
        *m = 1.0;
    }
    let mut rel_mat = vec![0.0f32; win_len * win_len];
    for i in 0..active_len {
        for j in 0..active_len {
            if bytes[i] == bytes[j] {
                rel_mat[i * win_len + j] = 1.0;
            }
        }
    }
    let (node_rel, distinct_count) = if mode.use_node_rel() {
        extract_node_rel_features(&rel_mat, &mask, win_len)
    } else {
        (
            vec![0.0f32; win_len * REL_DIM],
            count_classes(&rel_mat, &mask, win_len),
        )
    };
    let pos_feat = build_pos_features_mode(win_len, win_width, active_len, mode);
    EncodedWindow {
        active_len,
        win_len,
        win_width,
        feature_mode: mode,
        mask,
        rel_mat,
        node_rel,
        pos_feat,
        distinct_count,
    }
}

/// Enforce the reflexivity axiom `R(C)[k, k] = 1.0` across a square matrix.
#[inline]
pub fn enforce_reflexive_unit_diag(r_mat: &mut [f32], size: usize) {
    for k in 0..size {
        r_mat[k * size + k] = 1.0;
    }
}

/// Build a pure reflexive identity matrix `I` of size `padded_len x padded_len`
/// (diagonal `1.0` on all slots so reflexivity holds everywhere).
pub fn identity_rel_matrix(padded_len: usize) -> Vec<f32> {
    let mut r = vec![0.0f32; padded_len * padded_len];
    enforce_reflexive_unit_diag(&mut r, padded_len);
    r
}

/// Exact equality matrix `R(C)` for raw byte slice `c`, padded with reflexive unit diagonal
/// (inactive padded slots are masked out downstream by `alive`).
pub fn byte_rel_matrix(c: &[u8], padded_len: usize) -> Vec<f32> {
    let mut r = vec![0.0f32; padded_len * padded_len];
    let n = c.len().min(padded_len);
    for i in 0..n {
        for j in 0..n {
            if c[i] == c[j] {
                r[i * padded_len + j] = 1.0;
            }
        }
    }
    enforce_reflexive_unit_diag(&mut r, padded_len);
    r
}

/// Compute raw `diag_k(B * R(E) * B^T) = sum_v p_k(v)^2` (value purity per slot).
/// Theorem: `diag_k == 1.0` iff row `k` places all probability mass on a single byte
/// equivalence class, making `B * R(E) * B^T == R(C_discrete)` exactly on active slots.
pub fn raw_pointer_diag(
    b_probs: &[f32],
    rel_mat: &[f32],
    conc_max: usize,
    win_len: usize,
) -> Vec<f32> {
    let mut diag = vec![0.0f32; conc_max];
    for k in 0..conc_max {
        let bk = &b_probs[k * win_len..(k + 1) * win_len];
        let mut acc = 0.0f32;
        for i in 0..win_len {
            let bi = bk[i];
            if bi == 0.0 {
                continue;
            }
            let ri = &rel_mat[i * win_len..(i + 1) * win_len];
            let mut inner = 0.0f32;
            for j in 0..win_len {
                inner += ri[j] * bk[j];
            }
            acc += bi * inner;
        }
        diag[k] = acc;
    }
    diag
}

/// Build equivalence-class partition of `bytes`: `(class_of_pos, class_rep_pos, n_classes)`.
/// Tie-breaking uses first appearance, keeping all downstream transduction S_256-equivariant.
fn byte_equivalence_classes(bytes: &[u8]) -> (Vec<usize>, Vec<usize>, usize) {
    let mut first_pos = [None::<usize>; 256];
    let mut class_of_pos = Vec::with_capacity(bytes.len());
    let mut class_rep_pos = Vec::new();
    for (i, &b) in bytes.iter().enumerate() {
        let bi = b as usize;
        let cid = match first_pos[bi] {
            Some(c) => c,
            None => {
                let c = class_rep_pos.len();
                first_pos[bi] = Some(c);
                class_rep_pos.push(i);
                c
            }
        };
        class_of_pos.push(cid);
    }
    let n_cls = class_rep_pos.len();
    (class_of_pos, class_rep_pos, n_cls)
}

/// Transduce conclusion bytes via raw per-position argmax of `b_probs`.
/// Strictly S_256-equivariant; kept explicit for comparison against class-MAP transduction.
pub fn transduce_conclusion(
    effect_bytes: &[u8],
    b_probs: &[f32],
    conc_max: usize,
    active_conc_len: usize,
    win_len: usize,
) -> (Vec<u8>, Vec<usize>) {
    let n_eff = effect_bytes.len().min(win_len);
    let k_out = active_conc_len.min(conc_max);
    let mut bytes_out = Vec::with_capacity(k_out);
    let mut src_idx = Vec::with_capacity(k_out);
    if n_eff == 0 {
        return (bytes_out, src_idx);
    }
    for k in 0..k_out {
        let row = &b_probs[k * win_len..(k + 1) * win_len];
        let mut best_j = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (j, &val) in row.iter().enumerate().take(n_eff) {
            if val > best_v {
                best_v = val;
                best_j = j;
            }
        }
        src_idx.push(best_j);
        bytes_out.push(effect_bytes[best_j]);
    }
    (bytes_out, src_idx)
}

/// Transduce conclusion bytes via equivalence-class mass marginalization:
/// `p_k(v) = sum_{j: E_j = v} B_{k, j}`, picking the class with maximal mass.
/// Strictly S_256-equivariant and directly aligned with the purity theorem `sum_v p_k(v)^2`.
pub fn transduce_conclusion_class_map(
    effect_bytes: &[u8],
    b_probs: &[f32],
    conc_max: usize,
    active_conc_len: usize,
    win_len: usize,
) -> (Vec<u8>, Vec<usize>) {
    let n_eff = effect_bytes.len().min(win_len);
    let k_out = active_conc_len.min(conc_max);
    let mut bytes_out = Vec::with_capacity(k_out);
    let mut src_idx = Vec::with_capacity(k_out);
    if n_eff == 0 || k_out == 0 {
        return (bytes_out, src_idx);
    }
    let eff = &effect_bytes[..n_eff];
    let (class_of_pos, class_rep_pos, n_cls) = byte_equivalence_classes(eff);
    for k in 0..k_out {
        let row = &b_probs[k * win_len..(k + 1) * win_len];
        let mut mass = vec![0.0f32; n_cls];
        for j in 0..n_eff {
            mass[class_of_pos[j]] += row[j];
        }
        let mut best_c = 0usize;
        let mut best_m = f32::NEG_INFINITY;
        for (c, &m) in mass.iter().enumerate() {
            if m > best_m {
                best_m = m;
                best_c = c;
            }
        }
        let rep = class_rep_pos[best_c];
        src_idx.push(rep);
        bytes_out.push(eff[rep]);
    }
    (bytes_out, src_idx)
}

/// Generate deduplicated hypothesis candidates from `b_probs` for inference-time search
/// ("observe hypotheses, then verify via blind Mold rollout and select argmin |C|").
/// Respects the bijection floor `|C| >= distinct(E)` whenever `distinct(E) <= conc_max`.
pub fn sample_conclusion_candidates(
    effect_bytes: &[u8],
    b_probs: &[f32],
    conc_max: usize,
    active_conc_len: usize,
    win_len: usize,
    max_candidates: usize,
    rng: &mut Rng,
) -> Vec<ConclusionCandidate> {
    let n_eff = effect_bytes.len().min(win_len);
    if n_eff == 0 || conc_max == 0 || max_candidates == 0 {
        return Vec::new();
    }
    let eff = &effect_bytes[..n_eff];
    let (class_of_pos, class_rep_pos, n_cls) = byte_equivalence_classes(eff);
    let max_len_cap = conc_max.min(n_eff).max(1);
    let min_feasible = n_cls.min(max_len_cap).max(1);
    let base_len = active_conc_len.clamp(1, max_len_cap);

    // Precompute equivalence-class probability matrix [conc_max, n_cls].
    let mut cls_probs = vec![0.0f32; conc_max * n_cls];
    let mut greedy_cls_idx = vec![0usize; conc_max];
    let mut greedy_cls_lp = vec![0.0f32; conc_max];
    for k in 0..conc_max {
        let row = &b_probs[k * win_len..(k + 1) * win_len];
        let c_row = &mut cls_probs[k * n_cls..(k + 1) * n_cls];
        for j in 0..n_eff {
            c_row[class_of_pos[j]] += row[j];
        }
        let mut best_c = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        for (c, &p) in c_row.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }
        greedy_cls_idx[k] = best_c;
        greedy_cls_lp[k] = best_p.max(1e-7).ln();
    }

    let mut out: Vec<ConclusionCandidate> = Vec::with_capacity(max_candidates);
    let push_unique = |list: &mut Vec<ConclusionCandidate>,
                       bytes: Vec<u8>,
                       src_idx: Vec<usize>,
                       log_prob: f32,
                       is_greedy: bool| {
        if !bytes.is_empty() && !list.iter().any(|c| c.bytes == bytes) {
            list.push(ConclusionCandidate {
                bytes,
                src_idx,
                log_prob,
                is_greedy,
            });
        }
    };

    // 1. Greedy class-MAP at the network's proposed length.
    {
        let mut bytes = Vec::with_capacity(base_len);
        let mut src_idx = Vec::with_capacity(base_len);
        let mut lp = 0.0f32;
        for k in 0..base_len {
            let rep = class_rep_pos[greedy_cls_idx[k]];
            src_idx.push(rep);
            bytes.push(eff[rep]);
            lp += greedy_cls_lp[k];
        }
        push_unique(&mut out, bytes, src_idx, lp, true);
    }

    // 2. Greedy per-position argmax at proposed length (if distinct from class-MAP).
    if out.len() < max_candidates {
        let (bytes, src_idx) = transduce_conclusion(eff, b_probs, conc_max, base_len, win_len);
        let mut lp = 0.0f32;
        for (k, &s) in src_idx.iter().enumerate() {
            let p = cls_probs[k * n_cls + class_of_pos[s]];
            lp += p.max(1e-7).ln();
        }
        push_unique(&mut out, bytes, src_idx, lp, true);
    }

    // 3. Greedy class-MAP across every feasible length [min_feasible..=max_len_cap]
    //    so shorter MDL conclusions are always tested.
    for len in min_feasible..=max_len_cap {
        if out.len() >= max_candidates {
            break;
        }
        let mut bytes = Vec::with_capacity(len);
        let mut src_idx = Vec::with_capacity(len);
        let mut lp = 0.0f32;
        for k in 0..len {
            let rep = class_rep_pos[greedy_cls_idx[k]];
            src_idx.push(rep);
            bytes.push(eff[rep]);
            lp += greedy_cls_lp[k];
        }
        push_unique(&mut out, bytes, src_idx, lp, false);
    }

    // 4. Temperature-sampled class hypotheses spanning feasible lengths.
    let n_lens = max_len_cap - min_feasible + 1;
    let max_attempts = max_candidates.saturating_mul(10);
    let mut attempts = 0usize;
    let mut scratch = vec![0.0f32; n_cls];
    while out.len() < max_candidates && attempts < max_attempts {
        attempts += 1;
        let len = if attempts % 3 == 1 {
            base_len.max(min_feasible)
        } else {
            min_feasible + rng.next_usize(n_lens)
        };
        let temp = if attempts < max_attempts / 2 {
            0.75f32
        } else {
            1.25f32
        };
        let inv_t = 1.0 / temp;
        let mut bytes = Vec::with_capacity(len);
        let mut src_idx = Vec::with_capacity(len);
        let mut lp = 0.0f32;
        for k in 0..len {
            let c_row = &cls_probs[k * n_cls..(k + 1) * n_cls];
            let mut max_l = f32::NEG_INFINITY;
            for c in 0..n_cls {
                let l = c_row[c].max(1e-7).ln() * inv_t;
                scratch[c] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum = 0.0f32;
            for val in &mut scratch {
                let e = (*val - max_l).exp();
                *val = e;
                sum += e;
            }
            let chosen = if sum > 0.0 && sum.is_finite() {
                let r = rng.next_f32() * sum;
                let mut acc = 0.0f32;
                let mut pick = n_cls - 1;
                for (c, &w) in scratch.iter().enumerate() {
                    acc += w;
                    if acc >= r {
                        pick = c;
                        break;
                    }
                }
                pick
            } else {
                greedy_cls_idx[k]
            };
            let rep = class_rep_pos[chosen];
            src_idx.push(rep);
            bytes.push(eff[rep]);
            lp += c_row[chosen].max(1e-7).ln();
        }
        push_unique(&mut out, bytes, src_idx, lp, false);
    }

    out
}

/// Regenerate discrete effect byte sequence from conclusion `conc` and Mold matrix `a_probs`.
pub fn regenerate_effect_discrete(
    conc: &[u8],
    a_probs: &[f32],
    conc_max: usize,
    target_len: usize,
) -> (Vec<u8>, Vec<usize>) {
    let mut e_hat = Vec::with_capacity(target_len);
    let mut ptrs = Vec::with_capacity(target_len);
    let kc = conc.len().min(conc_max);
    if kc == 0 {
        return (e_hat, ptrs);
    }
    for t in 0..target_len {
        let row = &a_probs[t * conc_max..(t + 1) * conc_max];
        let mut best_k = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (k, &val) in row.iter().enumerate().take(kc) {
            if val > best_v {
                best_v = val;
                best_k = k;
            }
        }
        ptrs.push(best_k);
        e_hat.push(conc[best_k]);
    }
    (e_hat, ptrs)
}

#[derive(Clone, Debug)]
pub struct PermMatchStats {
    pub exact_bijection: bool,
    pub first_conflict_idx: Option<usize>,
    pub pair_matches: usize,
    pub total_pairs: usize,
    pub exact_byte_matches: usize,
    pub distinct_effect: usize,
    pub distinct_regen: usize,
}

impl PermMatchStats {
    pub fn pair_accuracy(&self) -> f32 {
        if self.total_pairs == 0 {
            return 0.0;
        }
        (self.pair_matches as f32) / (self.total_pairs as f32)
    }
}

/// Exact O(n) check verifying whether there exists a bijection `pi: u8 -> u8`
/// such that `regen[t] == pi(effect[t])` for every `t` (equivalent to `R(regen) == R(effect)`).
pub fn is_perm_equal(effect: &[u8], regen: &[u8]) -> (bool, Option<usize>) {
    if effect.len() != regen.len() {
        return (false, Some(effect.len().min(regen.len())));
    }
    let mut fwd = [None::<u8>; 256];
    let mut rev = [None::<u8>; 256];
    for i in 0..effect.len() {
        let e = effect[i];
        let r = regen[i];
        let ei = e as usize;
        let ri = r as usize;
        match fwd[ei] {
            Some(mapped) if mapped != r => return (false, Some(i)),
            Some(_) => {}
            None => {
                if rev[ri].is_some() {
                    return (false, Some(i));
                }
                fwd[ei] = Some(r);
                rev[ri] = Some(e);
            }
        }
    }
    (true, None)
}

pub fn count_distinct_bytes(bytes: &[u8]) -> usize {
    let mut seen = [false; 256];
    let mut cnt = 0usize;
    for &b in bytes {
        let i = b as usize;
        if !seen[i] {
            seen[i] = true;
            cnt += 1;
        }
    }
    cnt
}

/// Full relational + alphabet-aligned verification diagnostics.
pub fn perm_match_stats(effect: &[u8], regen: &[u8]) -> PermMatchStats {
    let (exact_bijection, first_conflict_idx) = is_perm_equal(effect, regen);
    let n = effect.len().min(regen.len());
    let mut pair_matches = 0usize;
    let total_pairs = n * n;
    for i in 0..n {
        for j in 0..n {
            let re = effect[i] == effect[j];
            let rr = regen[i] == regen[j];
            if re == rr {
                pair_matches += 1;
            }
        }
    }
    let mut exact_byte_matches = 0usize;
    for i in 0..n {
        if effect[i] == regen[i] {
            exact_byte_matches += 1;
        }
    }
    PermMatchStats {
        exact_bijection,
        first_conflict_idx,
        pair_matches,
        total_pairs,
        exact_byte_matches,
        distinct_effect: count_distinct_bytes(effect),
        distinct_regen: count_distinct_bytes(regen),
    }
}

/// Measure all three soft/hard gaps independently:
///   1. Gate (`alive` continuous vs `alive >= 0.5`)
///   2. Conclusion transduction (`diag_k(B * R * B^T)` value purity)
///   3. Mold regeneration (`max_k A[i, k]` sharpness)
/// plus soft vs discrete relational BCE (diagnostic only).
#[allow(clippy::too_many_arguments)]
pub fn compute_soft_hard_gaps(
    alive: &[f32],
    b_probs: &[f32],
    a_probs: &[f32],
    rel_mat: &[f32],
    mask: &[f32],
    r_hat_soft: &[f32],
    r_regen_discrete: &[f32],
    win_len: usize,
    conc_max: usize,
) -> SoftHardGapStats {
    let mut alive_soft_sum = 0.0f32;
    let mut alive_hard_count = 0usize;
    let mut gate_fuzziness = 0.0f32;
    for &a in &alive[..conc_max] {
        alive_soft_sum += a;
        if a >= 0.5 {
            alive_hard_count += 1;
        }
        let d = a.min(1.0 - a);
        if d > gate_fuzziness {
            gate_fuzziness = d;
        }
    }

    let raw_diag = raw_pointer_diag(b_probs, rel_mat, conc_max, win_len);
    let active_k = alive_hard_count.max(1).min(conc_max);
    let mut p_sum = 0.0f32;
    let mut p_min = 1.0f32;
    for &d in raw_diag.iter().take(active_k) {
        p_sum += d;
        if d < p_min {
            p_min = d;
        }
    }

    let mut a_sum = 0.0f32;
    let mut a_min = 1.0f32;
    let mut active_rows = 0usize;
    for i in 0..win_len {
        if mask[i] <= 0.5 {
            continue;
        }
        let row = &a_probs[i * conc_max..(i + 1) * conc_max];
        let mut mx = 0.0f32;
        for &v in row {
            if v > mx {
                mx = v;
            }
        }
        a_sum += mx;
        if mx < a_min {
            a_min = mx;
        }
        active_rows += 1;
    }

    let eps = 1e-6f32;
    let mut s_bce_soft = 0.0f32;
    let mut s_bce_disc = 0.0f32;
    let mut cnt = 0.0f32;
    for i in 0..win_len {
        if mask[i] <= 0.5 {
            continue;
        }
        for j in 0..win_len {
            if mask[j] <= 0.5 {
                continue;
            }
            let idx = i * win_len + j;
            let t = rel_mat[idx];
            let ps = r_hat_soft[idx].clamp(eps, 1.0 - eps);
            let pd = r_regen_discrete[idx].clamp(eps, 1.0 - eps);
            s_bce_soft -= t * ps.ln() + (1.0 - t) * (1.0 - ps).ln();
            s_bce_disc -= t * pd.ln() + (1.0 - t) * (1.0 - pd).ln();
            cnt += 1.0;
        }
    }
    let eff = cnt.max(1.0);

    SoftHardGapStats {
        alive_soft_sum,
        alive_hard_count,
        gate_fuzziness,
        b_purity_mean: p_sum / (active_k as f32),
        b_purity_min: p_min,
        a_sharpness_mean: if active_rows > 0 {
            a_sum / (active_rows as f32)
        } else {
            0.0
        },
        a_sharpness_min: if active_rows > 0 { a_min } else { 0.0 },
        bce_soft: s_bce_soft / eff,
        bce_disc: s_bce_disc / eff,
    }
}

/// Build a corrupted conclusion equality matrix `R(C_bad)` for discrete anti-leak ablation.
/// Never breaks the reflexivity axiom (`diag == 1.0`).
pub fn corrupt_conclusion_rel(
    r_c: &[f32],
    conc_max: usize,
    active_len: usize,
    rng: &mut Rng,
) -> Vec<f32> {
    let mut bad = r_c.to_vec();
    enforce_reflexive_unit_diag(&mut bad, conc_max);
    if active_len < 2 {
        return bad;
    }
    let i = rng.next_usize(active_len);
    let mut j = rng.next_usize(active_len - 1);
    if j >= i {
        j += 1;
    }
    let cur = bad[i * conc_max + j];
    let flipped = if cur >= 0.5 { 0.0 } else { 1.0 };
    bad[i * conc_max + j] = flipped;
    bad[j * conc_max + i] = flipped;

    if active_len >= 3 {
        let k = (i + 1 + rng.next_usize(active_len - 1)) % active_len;
        if k != j {
            let ck = bad[i * conc_max + k];
            let fk = if ck >= 0.5 { 0.0 } else { 1.0 };
            bad[i * conc_max + k] = fk;
            bad[k * conc_max + i] = fk;
        }
    }
    bad
}

/// Corrupt at least one off-diagonal equivalence pair weighted by soft `alive[i] * alive[j]`.
/// Active whenever `conc_max >= 2` and off-diagonal soft mass exceeds `1e-8`, so the
/// anti-leak contrastive term cannot be silenced by hard-threshold gate collapse.
pub fn corrupt_conclusion_rel_weighted(
    r_c: &[f32],
    alive: &[f32],
    conc_max: usize,
    rng: &mut Rng,
) -> (Vec<f32>, bool) {
    let mut bad = r_c.to_vec();
    enforce_reflexive_unit_diag(&mut bad, conc_max);
    if conc_max < 2 {
        return (bad, false);
    }

    let mut total_w = 0.0f32;
    for i in 0..conc_max {
        let ai = alive[i].max(0.0);
        for j in (i + 1)..conc_max {
            total_w += ai * alive[j].max(0.0);
        }
    }
    if total_w <= 1e-8 {
        return (bad, false);
    }

    let pick = rng.next_f32() * total_w;
    let mut acc = 0.0f32;
    let mut sel_i = 0usize;
    let mut sel_j = 1usize;
    'search: for i in 0..conc_max {
        let ai = alive[i].max(0.0);
        for j in (i + 1)..conc_max {
            acc += ai * alive[j].max(0.0);
            if acc >= pick {
                sel_i = i;
                sel_j = j;
                break 'search;
            }
        }
    }

    let cur = bad[sel_i * conc_max + sel_j];
    let flipped = if cur >= 0.5 { 0.0 } else { 1.0 };
    bad[sel_i * conc_max + sel_j] = flipped;
    bad[sel_j * conc_max + sel_i] = flipped;

    // Optionally perturb a second partner weighted by `alive[k]` for sharper separation.
    let mut partner_w = 0.0f32;
    for (k, &ak) in alive.iter().enumerate().take(conc_max) {
        if k != sel_i && k != sel_j {
            partner_w += ak.max(0.0);
        }
    }
    if partner_w > 1e-4 {
        let pk = rng.next_f32() * partner_w;
        let mut p_acc = 0.0f32;
        let mut sel_k = sel_j;
        for (k, &ak) in alive.iter().enumerate().take(conc_max) {
            if k != sel_i && k != sel_j {
                p_acc += ak.max(0.0);
                if p_acc >= pk {
                    sel_k = k;
                    break;
                }
            }
        }
        if sel_k != sel_j {
            let ck = bad[sel_i * conc_max + sel_k];
            let fk = if ck >= 0.5 { 0.0 } else { 1.0 };
            bad[sel_i * conc_max + sel_k] = fk;
            bad[sel_k * conc_max + sel_i] = fk;
        }
    }
    (bad, true)
}

/// Fisher-Yates uniform random bijection over all 256 byte values.
pub fn random_byte_perm(rng: &mut Rng) -> [u8; 256] {
    let mut p = [0u8; 256];
    for (i, slot) in p.iter_mut().enumerate() {
        *slot = i as u8;
    }
    for i in (1..256).rev() {
        let j = rng.next_usize(i + 1);
        p.swap(i, j);
    }
    p
}

pub fn apply_perm(bytes: &[u8], perm: &[u8; 256]) -> Vec<u8> {
    bytes.iter().map(|&b| perm[b as usize]).collect()
}

/// Display-safe byte preview (shows ASCII printable literally, hex otherwise).
pub fn format_bytes_diagnostic(bytes: &[u8]) -> String {
    let mut out = String::new();
    for &b in bytes {
        if (0x20..=0x7E).contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("\\x{:02X}", b));
        }
    }
    out
}

/// Canonical equivalence-class signature (`A, B, C, ...`) for humans reading diagnostics.
/// Strictly derived from first appearance; never fed to the neural network.
pub fn canonical_pattern_label(bytes: &[u8]) -> String {
    let mut map = [None::<usize>; 256];
    let mut next_id = 0usize;
    let mut out = String::new();
    for (pos, &b) in bytes.iter().enumerate() {
        let id = match map[b as usize] {
            Some(v) => v,
            None => {
                let v = next_id;
                map[b as usize] = Some(v);
                next_id += 1;
                v
            }
        };
        if id < 26 {
            out.push((b'A' + (id as u8)) as char);
        } else {
            if pos > 0 {
                out.push('.');
            }
            out.push_str(&format!("[{}]", id));
        }
    }
    out
}