use crate::{D_GEOM, D_IN};

/// Tranche de perception encodée de manière strictement sans contenu.
#[derive(Clone, Debug)]
pub struct PerceptionFrame {
    pub len: usize,
    pub v_count: usize,
    /// Alphabet observé dans cette tranche (uniquement pour transduire la conclusion finale).
    pub alphabet: Vec<u8>,
    /// Indice de rôle dynamique (0..v_count) par position (invariant à toute permutation de valeurs).
    pub slots: Vec<usize>,
    /// Nombre d'occurrences par rôle dynamique (0..v_count).
    pub slot_counts: Vec<f32>,
    /// Matrice d'incidence binaire U [len * v_count].
    pub u_mat: Vec<f32>,
    /// Matrice d'égalité E^(0) = U U^T [len * len].
    pub e_mat: Vec<f32>,
    /// Traits relationnels invariants par position [len * D_IN].
    pub node_feats: Vec<f32>,
    /// Traits géométriques relatifs par paire (i, j) [len * len * D_GEOM].
    pub geom_feats: Vec<f32>,
}

/// Détermine la longueur maximale du préfixe de `bytes` tenant simultanément dans
/// la capacité de longueur `l_cap` et la capacité de largeur `w_cap`.
pub fn fit_frame_len(bytes: &[u8], l_cap: usize, w_cap: usize) -> usize {
    let max_n = bytes.len().min(l_cap);
    let mut seen: Vec<u8> = Vec::with_capacity(w_cap);
    for (idx, &b) in bytes.iter().take(max_n).enumerate() {
        if !seen.contains(&b) {
            if seen.len() >= w_cap {
                return idx;
            }
            seen.push(b);
        }
    }
    max_n
}

/// Construit une trame de perception sans contenu à partir d'un sous-flux borné par `(l_cap, w_cap)`.
pub fn encode_perception(bytes: &[u8], l_cap: usize, w_cap: usize) -> PerceptionFrame {
    let n = fit_frame_len(bytes, l_cap, w_cap);
    let slice = &bytes[..n];

    let mut alphabet: Vec<u8> = Vec::new();
    let mut slots = Vec::with_capacity(n);
    for &b in slice {
        if let Some(pos) = alphabet.iter().position(|&x| x == b) {
            slots.push(pos);
        } else {
            let idx = alphabet.len();
            alphabet.push(b);
            slots.push(idx);
        }
    }
    let v_count = alphabet.len().max(1);
    let mut slot_counts = vec![0.0f32; v_count];
    let mut u_mat = vec![0.0f32; n * v_count];
    for i in 0..n {
        let s = slots[i];
        slot_counts[s] += 1.0;
        u_mat[i * v_count + s] = 1.0;
    }

    let mut e_mat = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            if slots[i] == slots[j] {
                e_mat[i * n + j] = 1.0;
            }
        }
    }

    let node_feats = compute_invariant_node_feats(&e_mat, n);
    let geom_feats = compute_relative_geom_feats(n);

    PerceptionFrame {
        len: n,
        v_count,
        alphabet,
        slots,
        slot_counts,
        u_mat,
        e_mat,
        node_feats,
        geom_feats,
    }
}

/// Traits nodaux strictement invariants par permutation de valeurs (calculés depuis E uniquement).
fn compute_invariant_node_feats(e: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * D_IN];
    if n == 0 {
        return out;
    }
    let nf = n as f32;
    let denom_pos = (n.saturating_sub(1)).max(1) as f32;

    for i in 0..n {
        let mut total_match = 0.0f32;
        let mut earlier_match = 0.0f32;
        let mut nearest_prev: Option<usize> = None;
        let mut nearest_next: Option<usize> = None;

        for j in 0..n {
            let eq = e[i * n + j];
            total_match += eq;
            if j < i && eq > 0.5 {
                earlier_match += 1.0;
                nearest_prev = Some(j);
            } else if j > i && eq > 0.5 && nearest_next.is_none() {
                nearest_next = Some(j);
            }
        }

        let is_first = if earlier_match == 0.0 { 1.0 } else { 0.0 };
        let prev_dist = match nearest_prev {
            Some(j) => ((i - j) as f32) / nf,
            None => 0.0,
        };
        let next_dist = match nearest_next {
            Some(j) => ((j - i) as f32) / nf,
            None => 0.0,
        };

        // Cohérence contextuelle avec la correspondance précédente la plus proche
        let (prev_ctx_left, prev_ctx_right) = match nearest_prev {
            Some(j) => {
                let l = if i > 0 && j > 0 {
                    e[(i - 1) * n + (j - 1)]
                } else {
                    0.0
                };
                let r = if i + 1 < n && j + 1 < n {
                    e[(i + 1) * n + (j + 1)]
                } else {
                    0.0
                };
                (l, r)
            }
            None => (0.0, 0.0),
        };

        let eq_m1 = if i >= 1 { e[i * n + (i - 1)] } else { 0.0 };
        let eq_m2 = if i >= 2 { e[i * n + (i - 2)] } else { 0.0 };
        let eq_p1 = if i + 1 < n { e[i * n + (i + 1)] } else { 0.0 };
        let eq_p2 = if i + 2 < n { e[i * n + (i + 2)] } else { 0.0 };
        let eq_mirror = e[i * n + (n - 1 - i)];

        let pos_norm = (i as f32) / denom_pos;
        let near_start = 1.0 / (1.0 + i as f32);
        let near_end = 1.0 / (1.0 + (n - 1 - i) as f32);

        let base = i * D_IN;
        out[base] = total_match / nf;
        out[base + 1] = if i > 0 { earlier_match / (i as f32) } else { 0.0 };
        out[base + 2] = is_first;
        out[base + 3] = prev_dist;
        out[base + 4] = next_dist;
        out[base + 5] = prev_ctx_left;
        out[base + 6] = prev_ctx_right;
        out[base + 7] = eq_m1;
        out[base + 8] = eq_m2;
        out[base + 9] = eq_p1;
        out[base + 10] = eq_p2;
        out[base + 11] = eq_mirror;
        out[base + 12] = pos_norm;
        out[base + 13] = near_start;
        out[base + 14] = near_end;
        out[base + 15] = if prev_dist > 0.0 && (prev_dist - next_dist).abs() < 1e-5 {
            1.0
        } else {
            0.0
        };
    }
    out
}

/// Traits géométriques relatifs par paire (i, j) sans dépendance à la longueur absolue.
pub fn compute_relative_geom_feats(n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n * D_GEOM];
    if n == 0 {
        return out;
    }
    let nf = (n as f32).max(1.0);
    let log_n = (1.0 + nf).ln();

    for i in 0..n {
        for j in 0..n {
            let diff = (i as isize - j as isize) as f32;
            let sum = (i + j) as f32;
            let abs_diff = diff.abs();
            let base = (i * n + j) * D_GEOM;
            out[base] = diff / nf;
            out[base + 1] = sum / (2.0 * nf);
            out[base + 2] = (1.0 + abs_diff).ln() / log_n;
            out[base + 3] = if j < i { 1.0 } else { 0.0 };
            out[base + 4] = if i == j { 1.0 } else { 0.0 };
            out[base + 5] = if i + j + 1 == n { 1.0 } else { 0.0 };
            // Harmoniques relatives pour détecter toute période/symétrie arbitraire
            let w1 = std::f32::consts::TAU * diff / nf;
            let w2 = std::f32::consts::TAU * sum / (2.0 * nf);
            let w3 = std::f32::consts::TAU * diff / 8.0;
            out[base + 6] = w1.sin();
            out[base + 7] = w1.cos();
            out[base + 8] = w2.sin();
            out[base + 9] = w2.cos();
            out[base + 10] = w3.sin();
            out[base + 11] = w3.cos();
        }
    }
    out
}