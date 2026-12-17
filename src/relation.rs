//! Strictly S_256 permutation-equivariant byte perception encoding.
//!
//! Mathematical invariant: for every bijection `pi: [0..256) -> [0..256)`,
//! `encode_window(&apply_perm(bytes, pi), ...)` yields the EXACT same `rel_mat`,
//! `node_rel`, `pos_feat`, and `mask`. Byte identities never enter any feature;
//! output bytes are retrieved strictly by pointer argmax into the observed effect.

use crate::linalg::Rng;

pub const REL_DIM: usize = 12;
pub const POS_DIM: usize = 16;

#[derive(Clone, Debug)]
pub struct EncodedWindow {
    pub active_len: usize,
    pub win_len: usize,
    pub mask: Vec<f32>,      // [win_len]
    pub rel_mat: Vec<f32>,   // [win_len * win_len], R_ij = 1[E_i == E_j]
    pub node_rel: Vec<f32>,  // [win_len * REL_DIM]
    pub pos_feat: Vec<f32>,  // [win_len * POS_DIM]
    pub distinct_count: usize,
}

/// Pure positional encoding for a `(win_len, win_width)` online memory viewport.
/// Contains zero byte content.
pub fn build_pos_features(win_len: usize, win_width: usize, active_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; win_len * POS_DIM];
    let w_eff = win_width.max(1);
    let n_rows = win_len.div_ceil(w_eff).max(1);
    let w_denom = win_len.saturating_sub(1).max(1) as f32;
    let a_denom = active_len.saturating_sub(1).max(1) as f32;
    let c_denom = w_eff.saturating_sub(1).max(1) as f32;
    let r_denom = n_rows.saturating_sub(1).max(1) as f32;
    // Harmonic periods allow the neural projector to represent periodic/mirroring phases.
    const PERIODS: [f32; 6] = [2.0, 3.0, 4.0, 5.0, 8.0, 16.0];

    for i in 0..win_len {
        let base = i * POS_DIM;
        let fi = i as f32;
        out[base] = fi / w_denom;
        out[base + 1] = if i < active_len { fi / a_denom } else { 0.0 };
        out[base + 2] = if w_eff > 1 { ((i % w_eff) as f32) / c_denom } else { 0.0 };
        out[base + 3] = if n_rows > 1 { ((i / w_eff) as f32) / r_denom } else { 0.0 };
        for (k, &p) in PERIODS.iter().enumerate() {
            let angle = std::f32::consts::TAU * fi / p;
            out[base + 4 + 2 * k] = angle.sin();
            out[base + 5 + 2 * k] = angle.cos();
        }
    }
    out
}

/// Intrinsic graph-topology node features derived solely from equality matrix `R`.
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

    let mut is_first = vec![0.0f32; win_len];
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
        if first_idx == i {
            is_first[i] = 1.0;
            distinct_so_far += 1;
        }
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
        out[base + 2] = is_first[i];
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

/// Encode up to `win_len` raw bytes into a strictly permutation-equivariant view.
pub fn encode_window(bytes: &[u8], win_len: usize, win_width: usize) -> EncodedWindow {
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
    let (node_rel, distinct_count) = extract_node_rel_features(&rel_mat, &mask, win_len);
    let pos_feat = build_pos_features(win_len, win_width, active_len);
    EncodedWindow {
        active_len,
        win_len,
        mask,
        rel_mat,
        node_rel,
        pos_feat,
        distinct_count,
    }
}

/// Exact equality matrix `R(C)` for any raw byte slice `c`.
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
    r
}

/// Transduce conclusion bytes strictly from `effect_bytes` using argmax of pointer rows `b_probs`.
/// Guarantees `output` uses only the alphabet present in `effect_bytes` and is S_256-equivariant.
/// Tie-breaking favors the lowest index (first appearance), which is strictly S_256-invariant.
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

/// Build a corrupted conclusion equality matrix `R(C_bad)` for anti-leak contrastive training
/// and diagnostic ablation. Always alters at least one equivalence relation when `active_len >= 2`.
pub fn corrupt_conclusion_rel(
    r_c: &[f32],
    conc_max: usize,
    active_len: usize,
    rng: &mut Rng,
) -> Vec<f32> {
    let mut bad = r_c.to_vec();
    if active_len < 2 {
        return bad;
    }
    let i = rng.next_usize(active_len);
    let mut j = rng.next_usize(active_len - 1);
    if j >= i {
        j += 1;
    }
    // Flip relation between i and j (merge unequal or split equal) symmetrically
    // and propagate simple inconsistency break so R(C_bad) genuinely differs from R(C).
    let cur = bad[i * conc_max + j];
    let flipped = if cur > 0.5 { 0.0 } else { 1.0 };
    bad[i * conc_max + j] = flipped;
    bad[j * conc_max + i] = flipped;

    // Also alter a second independent pair if active_len >= 3 to make corruption unambiguous.
    if active_len >= 3 {
        let k = (i + 1 + rng.next_usize(active_len - 1)) % active_len;
        if k != j {
            let ck = bad[i * conc_max + k];
            let fk = if ck > 0.5 { 0.0 } else { 1.0 };
            bad[i * conc_max + k] = fk;
            bad[k * conc_max + i] = fk;
        }
    }
    bad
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

/// Canonical equivalence-class signature (`a, b, c, ...`) for humans reading diagnostics.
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
