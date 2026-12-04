//! Représentation relationnelle strictement invariante à l'alphabet :
//! seules l'égalité (e_i == e_j) et l'adjacence (i -> i+1) existent.

use std::collections::HashMap;

use crate::autodiff::{Tape, Var};

#[derive(Clone)]
pub struct SeqData {
    pub y: Vec<usize>,
    pub c: usize,
    pub class_to_byte: Vec<u8>,
    pub l0: f64,
    pub l_bi: f64,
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
        p_bi,
        p_bi_2step,
    }
}

/// Séquence d'incidence douce différentiable B in [0, 1]^{L x C},
/// avec masque d'adjacence adj_valid[t] = false à la coupure entre Y et E.
pub struct SoftSeq {
    pub rows: Vec<Vec<Var>>,
    pub adj_valid: Vec<bool>,
    pub p_bi: Vec<Vec<f64>>,
    pub c: usize,
}

/// Version f64 rapide (pour inférence `ask` et calcul de baselines détachées)
#[derive(Clone)]
pub struct HardSoftSeq {
    pub rows: Vec<Vec<f64>>,
    pub adj_valid: Vec<bool>,
    pub p_bi: Vec<Vec<f64>>,
    pub c: usize,
}

pub fn compute_soft_bigram(rows: &[Vec<f64>], adj_valid: &[bool], c: usize) -> Vec<Vec<f64>> {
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
    for i in 0..c {
        if row_sum[i] > 1e-12 {
            for j in 0..c {
                p_bi[i][j] = cnt[i][j] / row_sum[i];
            }
        } else {
            for j in 0..c {
                p_bi[i][j] = 1.0 / c as f64;
            }
        }
    }
    p_bi
}

impl SoftSeq {
    pub fn from_seq_data(tape: &mut Tape, seq: &SeqData) -> Self {
        let mut rows = Vec::with_capacity(seq.y.len());
        for &yt in &seq.y {
            let mut r = Vec::with_capacity(seq.c);
            for k in 0..seq.c {
                r.push(tape.constant(if k == yt { 1.0 } else { 0.0 }));
            }
            rows.push(r);
        }
        let adj_valid = vec![true; seq.y.len().saturating_sub(1)];
        Self {
            rows,
            adj_valid,
            p_bi: seq.p_bi.clone(),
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
            adj_valid[ly - 1] = false; // Coupure stricte entre Y et E
        }
        let raw_rows: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| r.iter().map(|&v| tape.val(v)).collect())
            .collect();
        let p_bi = compute_soft_bigram(&raw_rows, &adj_valid, c);
        Self {
            rows,
            adj_valid,
            p_bi,
            c,
        }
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
        let p_bi = compute_soft_bigram(&rows, &adj_valid, c);
        Self {
            rows,
            adj_valid,
            p_bi,
            c,
        }
    }
}