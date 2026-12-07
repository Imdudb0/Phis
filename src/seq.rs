//! Représentation relationnelle strictement invariante à l'alphabet :
//! seules l'égalité (A_eq = B B^T) et l'adjacence (A_adj) existent.
//!
//! Inclut :
//! - `SeqData` : encodage octet-invariant et dénominateur fixe octet (verrou anti-méga-span),
//! - `SoftSeq` / `HardSoftSeq` : opérateurs O(L*C) d'égalité et d'adjacence différentiables
//!   (utilisés identiquement sur E brut et sur B_{Y \oplus E} dans Projection),
//! - `SpanUnitSeq` : segmentation exacte par DP en O(L * M_span) à partir de P_end(T),
//!   pureté multi-octets, et profils auto-spécifiés Q_E(m) pour le readout de `ask`.

use std::collections::HashMap;

use crate::autodiff::{Tape, Var};

pub const SPAN_MIN_PURITY: f64 = 0.85;
pub const SPAN_MIN_ANCHOR: f64 = 0.35;

#[derive(Clone)]
pub struct SeqData {
    pub y: Vec<usize>,
    pub c: usize,
    pub class_to_byte: Vec<u8>,
    pub l0: f64,
    pub l_bi: f64,
    pub byte_denom_bits: f64, // -l_bi * (L - 1), invariant à la segmentation en spans
    pub p_bi: Vec<Vec<f64>>,
    pub p_bi_2step: Vec<Vec<f64>>,
}

#[inline]
pub fn log2_safe_f64(x: f64) -> f64 {
    x.max(1e-300).log2()
}

pub fn build_seq_data(eff: &[u8]) -> SeqData {
    assert!(
        eff.len() >= 2,
        "perceived.eff doit contenir au moins 2 octets pour définir une relation d'adjacence"
    );
    let mut map: HashMap<u8, usize> = HashMap::new();
    let mut y = Vec::with_capacity(eff.len());
    let mut class_to_byte = Vec::new();
    for &b in eff {
        let id = *map.entry(b).or_insert_with(|| {
            let cur = class_to_byte.len();
            class_to_byte.push(b);
            cur
        });
        y.push(id);
    }
    let c = class_to_byte.len();
    build_seq_data_from_classes(y, c, class_to_byte)
}

pub fn build_seq_data_from_classes(y: Vec<usize>, c: usize, class_to_byte: Vec<u8>) -> SeqData {
    assert!(y.len() >= 2);
    assert!(c >= 1);
    let n_trans = y.len() - 1;

    let mut uni_cnt = vec![0usize; c];
    for &yt in &y[1..] {
        uni_cnt[yt] += 1;
    }
    let mut l0 = 0.0;
    for &cnt in &uni_cnt {
        if cnt > 0 {
            let p = cnt as f64 / n_trans as f64;
            l0 += p * p.log2();
        }
    }

    let mut bi_cnt = vec![vec![0usize; c]; c];
    let mut row_cnt = vec![0usize; c];
    for t in 0..n_trans {
        bi_cnt[y[t]][y[t + 1]] += 1;
        row_cnt[y[t]] += 1;
    }
    let mut p_bi = vec![vec![0.0; c]; c];
    for i in 0..c {
        if row_cnt[i] > 0 {
            for j in 0..c {
                p_bi[i][j] = bi_cnt[i][j] as f64 / row_cnt[i] as f64;
            }
        } else {
            for j in 0..c {
                p_bi[i][j] = 1.0 / c as f64;
            }
        }
    }

    let mut l_bi = 0.0;
    for t in 0..n_trans {
        l_bi += log2_safe_f64(p_bi[y[t]][y[t + 1]]);
    }
    l_bi /= n_trans as f64;
    let byte_denom_bits = (-l_bi * n_trans as f64).max(1e-12);

    let mut p_bi_2step = vec![vec![0.0; c]; c];
    for i in 0..c {
        for j in 0..c {
            let mut s = 0.0;
            for k in 0..c {
                s += p_bi[i][k] * p_bi[k][j];
            }
            p_bi_2step[i][j] = s;
        }
    }

    SeqData {
        y,
        c,
        class_to_byte,
        l0,
        l_bi,
        byte_denom_bits,
        p_bi,
        p_bi_2step,
    }
}

/// Séquence d'unités segmentée à partir de la couche d'ancrage P(T) = (P_start, P_end).
/// Les unités 0..c_bytes sont les octets élémentaires (longueur 1) ;
/// les unités c_bytes..m_e sont les spans multi-octets cristallisés par conjonction.
#[derive(Clone)]
pub struct SpanUnitSeq {
    pub u: Vec<usize>,                     // Suite d'unités segmentées u_0..u_{L'-1}
    pub adj_valid: Vec<bool>,              // Validité de l'adjacence u_k -> u_{k+1} (false à la coupure Y|E)
    pub intervals: Vec<(usize, usize)>,    // Intervalles inclusifs (start, end) en octets
    pub m_e: usize,                        // Total nœuds ancrés = c_bytes + m_span
    pub c_bytes: usize,                    // Nombre de classes d'octets de base
    pub p_bi: Vec<Vec<f64>>,               // Bigramme empirique au niveau unités (plancher de surface)
    pub p_bi_2step: Vec<Vec<f64>>,         // Bigramme 2 pas au niveau unités (pour T_abs)
    pub l_bi_units: f64,                   // Log-vraisemblance bigramme par transition d'unité
    pub byte_denom_bits: f64,              // Dénominateur fixe octet -l_bi_byte * (L-1) (anti-méga-span)
    pub unit_lens: Vec<usize>,             // Longueur en octets de chaque nœud m in V_E
    pub unit_profiles: Vec<Vec<Vec<f64>>>, // Q_E[m][offset][c] : profil auto-spécifié sans poids appris
    pub unit_occ_ends: Vec<Vec<usize>>,    // Positions de fin où m est sélectionné dans `u`
    pub num_multi_byte_used: usize,        // Nombre d'occurrences multi-octets effectivement utilisées
}

/// Extrait les profils auto-spécifiés Q_E[m] (longueur `unit_lens[m]`, distribution sur 0..c_bytes)
/// directement depuis B_E et P_end, sans aucun paramètre appris.
pub fn extract_unit_profiles(
    byte_rows: &[Vec<f64>],
    adj_valid: &[bool],
    p_end: &[Vec<f64>],
    unit_lens: &[usize],
    c_bytes: usize,
) -> Vec<Vec<Vec<f64>>> {
    let l = byte_rows.len();
    let m_e = unit_lens.len();
    let mut profiles = Vec::with_capacity(m_e);

    for m in 0..c_bytes {
        let mut v = vec![0.0; c_bytes];
        v[m] = 1.0;
        profiles.push(vec![v]);
    }

    for m in c_bytes..m_e {
        let len_m = unit_lens[m].max(1);
        let mut prof = vec![vec![0.0; c_bytes]; len_m];
        let mut w_sum = 0.0;
        if len_m <= l {
            for end_pos in (len_m - 1)..l {
                let start_pos = end_pos + 1 - len_m;
                let mut internal_ok = true;
                for p in start_pos..end_pos {
                    if !adj_valid[p] {
                        internal_ok = false;
                        break;
                    }
                }
                if !internal_ok {
                    continue;
                }
                let w = p_end[m][end_pos].max(0.0);
                if w <= 1e-12 {
                    continue;
                }
                w_sum += w;
                for off in 0..len_m {
                    let bp = start_pos + off;
                    for c in 0..c_bytes {
                        prof[off][c] += w * byte_rows[bp][c];
                    }
                }
            }
        }
        if w_sum > 1e-12 {
            for off in 0..len_m {
                let s: f64 = prof[off].iter().sum();
                if s > 1e-12 {
                    for c in 0..c_bytes {
                        prof[off][c] /= s;
                    }
                } else {
                    for c in 0..c_bytes {
                        prof[off][c] = 1.0 / c_bytes as f64;
                    }
                }
            }
        } else {
            for off in 0..len_m {
                for c in 0..c_bytes {
                    prof[off][c] = 1.0 / c_bytes as f64;
                }
            }
        }
        profiles.push(prof);
    }

    profiles
}

/// Segmentation exacte par programmation dynamique O(L * M_span) à partir de P_end(T),
/// de la pureté multi-octets et du masque d'adjacence (ne franchit jamais une coupure Y|E).
pub fn segment_from_anchors(
    byte_rows: &[Vec<f64>],
    byte_adj_valid: &[bool],
    p_end: &[Vec<f64>],
    unit_lens: &[usize],
    span_purity: &[f64],
    c_bytes: usize,
    byte_denom_bits: f64,
) -> SpanUnitSeq {
    let l = byte_rows.len();
    let m_e = unit_lens.len();
    assert!(l >= 2);
    assert_eq!(p_end.len(), m_e);
    assert_eq!(span_purity.len(), m_e);

    // Classe d'octet dominante par position (repli garanti de longueur 1)
    let mut base_class = vec![0usize; l];
    for pos in 0..l {
        let mut best_c = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for c in 0..c_bytes {
            if byte_rows[pos][c] > best_v {
                best_v = byte_rows[pos][c];
                best_c = c;
            }
        }
        base_class[pos] = best_c;
    }

    // DP arrière : dp[pos] = meilleur score cumulé sur pos..l
    let mut dp = vec![0.0f64; l + 1];
    let mut choice_node = vec![0usize; l];
    let mut choice_len = vec![1usize; l];

    for pos in (0..l).rev() {
        // Option par défaut : octet élémentaire
        let mut best_sc = dp[pos + 1];
        let mut best_m = base_class[pos];
        let mut best_len = 1usize;

        for m in c_bytes..m_e {
            let lm = unit_lens[m];
            if lm < 2 || lm >= l || pos + lm > l {
                continue;
            }
            if span_purity[m] < SPAN_MIN_PURITY {
                continue;
            }
            let end_pos = pos + lm - 1;
            let anchor = p_end[m][end_pos];
            if anchor < SPAN_MIN_ANCHOR {
                continue;
            }
            // Vérifie que toutes les adjacences internes au span sont valides
            let mut ok = true;
            for p in pos..end_pos {
                if !byte_adj_valid[p] {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let gain = ((lm - 1) as f64) * span_purity[m] * anchor;
            let cand = gain + dp[pos + lm];
            if cand > best_sc + 1e-12 {
                best_sc = cand;
                best_m = m;
                best_len = lm;
            }
        }

        dp[pos] = best_sc;
        choice_node[pos] = best_m;
        choice_len[pos] = best_len;
    }

    // Reconstitution de la séquence d'unités
    let mut u = Vec::new();
    let mut intervals = Vec::new();
    let mut unit_occ_ends = vec![Vec::new(); m_e];
    let mut num_multi_byte_used = 0usize;

    let mut pos = 0usize;
    while pos < l {
        let m = choice_node[pos];
        let lm = choice_len[pos];
        let end_pos = pos + lm - 1;
        u.push(m);
        intervals.push((pos, end_pos));
        unit_occ_ends[m].push(end_pos);
        if m >= c_bytes {
            num_multi_byte_used += 1;
        }
        pos += lm;
    }

    // Adjacence entre unités consécutives
    let n_u = u.len();
    let mut adj_valid = Vec::with_capacity(n_u.saturating_sub(1));
    for k in 0..n_u.saturating_sub(1) {
        let end_cur = intervals[k].1;
        adj_valid.push(byte_adj_valid[end_cur]);
    }

    // Bigramme empirique exact au niveau des M_E unités (plancher de surface)
    let mut bi_cnt = vec![vec![0usize; m_e]; m_e];
    let mut row_cnt = vec![0usize; m_e];
    let mut valid_trans = 0usize;
    for k in 0..adj_valid.len() {
        if !adj_valid[k] {
            continue;
        }
        bi_cnt[u[k]][u[k + 1]] += 1;
        row_cnt[u[k]] += 1;
        valid_trans += 1;
    }
    let mut p_bi = vec![vec![0.0; m_e]; m_e];
    for i in 0..m_e {
        if row_cnt[i] > 0 {
            for j in 0..m_e {
                p_bi[i][j] = bi_cnt[i][j] as f64 / row_cnt[i] as f64;
            }
        } else {
            for j in 0..m_e {
                p_bi[i][j] = 1.0 / m_e as f64;
            }
        }
    }

    let mut l_bi_units = 0.0;
    if valid_trans > 0 {
        for k in 0..adj_valid.len() {
            if adj_valid[k] {
                l_bi_units += log2_safe_f64(p_bi[u[k]][u[k + 1]]);
            }
        }
        l_bi_units /= valid_trans as f64;
    }

    let mut p_bi_2step = vec![vec![0.0; m_e]; m_e];
    for i in 0..m_e {
        for j in 0..m_e {
            let mut s = 0.0;
            for mid in 0..m_e {
                s += p_bi[i][mid] * p_bi[mid][j];
            }
            p_bi_2step[i][j] = s;
        }
    }

    let unit_profiles = extract_unit_profiles(byte_rows, byte_adj_valid, p_end, unit_lens, c_bytes);

    SpanUnitSeq {
        u,
        adj_valid,
        intervals,
        m_e,
        c_bytes,
        p_bi,
        p_bi_2step,
        l_bi_units,
        byte_denom_bits: byte_denom_bits.max(1e-12),
        unit_lens: unit_lens.to_vec(),
        unit_profiles,
        unit_occ_ends,
        num_multi_byte_used,
    }
}

/// Séquence d'incidence douce différentiable B in [0, 1]^{L x C},
/// exposant directement les primitives d'ancrage minimal A_eq et A_adj en O(L * C).
pub struct SoftSeq {
    pub rows: Vec<Vec<Var>>,
    pub raw_rows: Vec<Vec<f64>>,
    pub adj_valid: Vec<bool>,
    pub p_bi: Vec<Vec<f64>>,
    pub byte_denom_bits: f64,
    pub c: usize,
}

/// Version f64 rapide (pour inférence `ask` et baselines détachées)
#[derive(Clone)]
pub struct HardSoftSeq {
    pub rows: Vec<Vec<f64>>,
    pub adj_valid: Vec<bool>,
    pub p_bi: Vec<Vec<f64>>,
    pub byte_denom_bits: f64,
    pub c: usize,
}

pub fn compute_soft_bigram(rows: &[Vec<f64>], adj_valid: &[bool], c: usize) -> (Vec<Vec<f64>>, f64) {
    let mut cnt = vec![vec![0.0; c]; c];
    let mut row_sum = vec![0.0; c];
    for t in 0..adj_valid.len() {
        if !adj_valid[t] {
            continue;
        }
        for i in 0..c {
            let ri = rows[t][i];
            if ri <= 1e-12 {
                continue;
            }
            for j in 0..c {
                let prod = ri * rows[t + 1][j];
                cnt[i][j] += prod;
                row_sum[i] += prod;
            }
        }
    }
    let mut p_bi = vec![vec![0.0; c]; c];
    let mut total_bits = 0.0;
    for i in 0..c {
        if row_sum[i] > 1e-12 {
            for j in 0..c {
                p_bi[i][j] = cnt[i][j] / row_sum[i];
                if cnt[i][j] > 1e-12 {
                    total_bits -= cnt[i][j] * log2_safe_f64(p_bi[i][j]);
                }
            }
        } else {
            for j in 0..c {
                p_bi[i][j] = 1.0 / c as f64;
            }
        }
    }
    (p_bi, total_bits.max(1e-12))
}

impl SoftSeq {
    pub fn from_seq_data(tape: &mut Tape, seq: &SeqData) -> Self {
        let mut rows = Vec::with_capacity(seq.y.len());
        let mut raw_rows = Vec::with_capacity(seq.y.len());
        for &yt in &seq.y {
            let mut r = Vec::with_capacity(seq.c);
            let mut rr = vec![0.0; seq.c];
            rr[yt] = 1.0;
            for k in 0..seq.c {
                r.push(tape.constant(rr[k]));
            }
            rows.push(r);
            raw_rows.push(rr);
        }
        let adj_valid = vec![true; seq.y.len().saturating_sub(1)];
        Self {
            rows,
            raw_rows,
            adj_valid,
            p_bi: seq.p_bi.clone(),
            byte_denom_bits: seq.byte_denom_bits,
            c: seq.c,
        }
    }

    /// Construit B_{Y \oplus E} en coupant strictement l'arête d'adjacence entre Y et E.
    pub fn concat_with_cut(tape: &mut Tape, b_y: Vec<Vec<Var>>, seq_e: &SeqData) -> Self {
        let ly = b_y.len();
        let le = seq_e.y.len();
        let c = seq_e.c;
        let mut rows = Vec::with_capacity(ly + le);
        for row in b_y {
            assert_eq!(row.len(), c);
            rows.push(row);
        }
        for &yt in &seq_e.y {
            let mut r = Vec::with_capacity(c);
            for k in 0..c {
                r.push(tape.constant(if k == yt { 1.0 } else { 0.0 }));
            }
            rows.push(r);
        }
        let mut adj_valid = vec![true; (ly + le).saturating_sub(1)];
        if ly > 0 && le > 0 {
            adj_valid[ly - 1] = false;
        }
        let raw_rows: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| r.iter().map(|&v| tape.val(v)).collect())
            .collect();
        let (p_bi, _) = compute_soft_bigram(&raw_rows, &adj_valid, c);
        Self {
            rows,
            raw_rows,
            adj_valid,
            p_bi,
            byte_denom_bits: seq_e.byte_denom_bits,
            c,
        }
    }

    /// Opérateur d'égalité A_eq v = B (B^T v) en O(L * C) sans matérialiser L x L.
    pub fn apply_eq(&self, tape: &mut Tape, v: &[Var]) -> Vec<Var> {
        let l = self.rows.len();
        assert_eq!(v.len(), l);
        let mut proj = Vec::with_capacity(self.c);
        for k in 0..self.c {
            let mut acc = tape.constant(0.0);
            for i in 0..l {
                if self.raw_rows[i][k] == 0.0 && tape.val(v[i]) == 0.0 {
                    continue;
                }
                let p = tape.mul(self.rows[i][k], v[i]);
                acc = tape.add(acc, p);
            }
            proj.push(acc);
        }
        let mut out = Vec::with_capacity(l);
        for i in 0..l {
            let mut acc = tape.constant(0.0);
            for k in 0..self.c {
                let p = tape.mul(self.rows[i][k], proj[k]);
                acc = tape.add(acc, p);
            }
            out.push(acc);
        }
        out
    }

    /// Opérateur d'adjacence (A_adj v)_i = v_{i-1} si adj_valid[i-1], sinon 0.
    pub fn apply_adj(&self, tape: &mut Tape, v: &[Var]) -> Vec<Var> {
        let l = self.rows.len();
        assert_eq!(v.len(), l);
        let zero = tape.constant(0.0);
        let mut out = Vec::with_capacity(l);
        out.push(zero);
        for i in 1..l {
            if self.adj_valid[i - 1] {
                out.push(v[i - 1]);
            } else {
                out.push(zero);
            }
        }
        out
    }
}

impl HardSoftSeq {
    pub fn from_seq_data(seq: &SeqData) -> Self {
        let mut rows = Vec::with_capacity(seq.y.len());
        for &yt in &seq.y {
            let mut r = vec![0.0; seq.c];
            r[yt] = 1.0;
            rows.push(r);
        }
        let adj_valid = vec![true; seq.y.len().saturating_sub(1)];
        Self {
            rows,
            adj_valid,
            p_bi: seq.p_bi.clone(),
            byte_denom_bits: seq.byte_denom_bits,
            c: seq.c,
        }
    }

    pub fn concat_with_cut(b_y: Vec<Vec<f64>>, seq_e: &SeqData) -> Self {
        let ly = b_y.len();
        let le = seq_e.y.len();
        let c = seq_e.c;
        let mut rows = Vec::with_capacity(ly + le);
        for row in b_y {
            assert_eq!(row.len(), c);
            rows.push(row);
        }
        for &yt in &seq_e.y {
            let mut r = vec![0.0; c];
            r[yt] = 1.0;
            rows.push(r);
        }
        let mut adj_valid = vec![true; (ly + le).saturating_sub(1)];
        if ly > 0 && le > 0 {
            adj_valid[ly - 1] = false;
        }
        let (p_bi, _) = compute_soft_bigram(&rows, &adj_valid, c);
        Self {
            rows,
            adj_valid,
            p_bi,
            byte_denom_bits: seq_e.byte_denom_bits,
            c,
        }
    }

    pub fn apply_eq(&self, v: &[f64]) -> Vec<f64> {
        let l = self.rows.len();
        let mut proj = vec![0.0; self.c];
        for i in 0..l {
            let vi = v[i];
            if vi == 0.0 {
                continue;
            }
            for k in 0..self.c {
                proj[k] += self.rows[i][k] * vi;
            }
        }
        let mut out = vec![0.0; l];
        for i in 0..l {
            let mut acc = 0.0;
            for k in 0..self.c {
                acc += self.rows[i][k] * proj[k];
            }
            out[i] = acc;
        }
        out
    }

    pub fn apply_adj(&self, v: &[f64]) -> Vec<f64> {
        let l = self.rows.len();
        let mut out = vec![0.0; l];
        for i in 1..l {
            if self.adj_valid[i - 1] {
                out[i] = v[i - 1];
            }
        }
        out
    }
}
