//! Signal d'entraînement exact phi_sharp^excl v4 :
//! - IIT 4.0 résidualisée par la surface (plancher p_bi + protection continue par déficit)
//! - Exclusion autonome par pas (zéro contrebande de fond)
//! - Déplacement et masquage en O(L * D) sans biais de préfixe ni de suffixe
//! - Verrou anti-méga-span (dénominateur fixe octet) + correctif denom_bi_ens (S_abs <= 1)
//! - Fenêtrage causal pour M_H > 4 ou M_E > 8 (classe résiduelle bot + marginalisation bg_h)
//! - Rejeu exact par théorème de l'enveloppe (Danskin) sur `Tape` pour BPTT CPU.

use std::collections::BTreeSet;

use crate::autodiff::{Tape, Var};
use crate::model::{ModelConfig, SculptedCauseF64, SculptedCauseVar};
use crate::seq::{log2_safe_f64, SpanUnitSeq};

const EPS_REF: f64 = 0.25;
const DELTA_REF: f64 = 0.30;
const EPS: f64 = 1e-15;

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn entropy2_f64(p: f64) -> f64 {
    let p = p.clamp(0.0, 1.0);
    let mut h = 0.0;
    if p > 1e-15 {
        h -= p * p.log2();
    }
    if 1.0 - p > 1e-15 {
        h -= (1.0 - p) * (1.0 - p).log2();
    }
    h
}

#[inline]
fn jsd_bernoulli_f64(p: f64, q: f64) -> f64 {
    let m = 0.5 * (p + q);
    (entropy2_f64(m) - 0.5 * (entropy2_f64(p) + entropy2_f64(q))).max(0.0)
}

#[inline]
fn intrinsic_info_f64(selectivity: f64, fwd_prob: f64, fwd_unc: f64) -> f64 {
    if selectivity <= EPS || fwd_prob <= EPS {
        0.0
    } else {
        selectivity * (fwd_prob / fwd_unc.max(1e-300)).log2()
    }
}

#[inline]
fn id_pos_fwd_f64(selectivity: f64, fwd_intact: f64, fwd_cut: f64) -> f64 {
    if selectivity <= EPS || fwd_intact <= EPS {
        return 0.0;
    }
    let ratio = fwd_intact / fwd_cut.max(1e-300);
    if ratio > 1.0 {
        selectivity * ratio.log2()
    } else {
        0.0
    }
}

fn softmax_f64(logits: &[f64], out: &mut [f64]) {
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        if x > m {
            m = x;
        }
    }
    let mut s = 0.0;
    for (i, &x) in logits.iter().enumerate() {
        let e = (x - m).exp();
        out[i] = e;
        s += e;
    }
    let inv = 1.0 / s.max(1e-300);
    for v in out.iter_mut() {
        *v *= inv;
    }
}

// ============================================================================
// FENETRAGE CAUSAL (M_H > max_win_mh OU M_E > max_win_me)
// ============================================================================
#[derive(Clone, Debug)]
pub struct CausalWindow {
    pub h_nodes: Vec<usize>,       // Latents inclus dans la fenêtre (taille <= max_win_mh)
    pub bg_h_nodes: Vec<usize>,    // Latents hors fenêtre (marginalisés)
    pub kept_units: Vec<usize>,    // Unités V_E explicites (taille <= max_win_me)
    pub collapsed_units: Vec<usize>, // Unités regroupées dans la classe résiduelle bot
    pub collapsed_weights: Vec<f64>, // Poids empiriques normalisés des unités dans bot
    pub win_c: usize,              // kept_units.len() + (1 si collapsed_units non vide)
    pub unit_map: Vec<usize>,      // Mapping unit_id global -> [0..win_c)
}

#[derive(Clone)]
struct WindowSeq {
    y: Vec<usize>,           // Suite mappée dans [0..win_c) sur la portion évaluée
    adj_valid: Vec<bool>,    // Validité d'adjacence
    win_c: usize,
    p_bi: Vec<Vec<f64>>,
    p_bi_2step: Vec<Vec<f64>>,
    byte_denom_bits: f64,
    valid_trans_count: usize,
}

#[derive(Clone)]
struct WindowTpmF64 {
    c: usize,
    m_h: usize,
    n_h: usize,
    p_y: Vec<Vec<f64>>,      // [y * n_h + h][y_next]
    p_h1: Vec<Vec<f64>>,     // [y * n_h + h][i]
    p_h_dist: Vec<Vec<f64>>, // [y * n_h + h][h_next]
}

struct WindowTpmVar {
    c: usize,
    m_h: usize,
    n_h: usize,
    p_y: Vec<Vec<Var>>,
    p_h1: Vec<Vec<Var>>,
    p_h_dist: Vec<Vec<Var>>,
}

/// Construit les fenêtres causales couvrant tout H(T) :
/// - 1 fenêtre exacte unique si M_H <= max_win_mh et unités actives <= max_win_me,
/// - sinon, fenêtres chevauchantes couvrant chaque latent + lumping exact vers classe bot.
pub fn build_causal_windows(
    cause: &SculptedCauseF64,
    cfg: &ModelConfig,
    eval_start_unit: usize,
) -> Vec<CausalWindow> {
    let m_h = cause.m_h;
    let m_e = cause.m_e;
    let u_seq = &cause.unit_seq;
    let eval_slice = if eval_start_unit < u_seq.u.len() {
        &u_seq.u[eval_start_unit..]
    } else {
        &[]
    };

    // Fréquence et entropie résiduelle par unité sur la zone évaluée
    let mut unit_freq = vec![0usize; m_e];
    for &uid in eval_slice {
        if uid < m_e {
            unit_freq[uid] += 1;
        }
    }
    let mut unit_unc = vec![0.0; m_e];
    for k in eval_start_unit..u_seq.adj_valid.len() {
        if !u_seq.adj_valid[k] {
            continue;
        }
        let a = u_seq.u[k];
        let b = u_seq.u[k + 1];
        if a < m_e && b < m_e {
            let bits = -log2_safe_f64(u_seq.p_bi[a][b]);
            unit_unc[a] += bits;
            unit_unc[b] += 0.5 * bits;
        }
    }
    let active_units: Vec<usize> = (0..m_e).filter(|&m| unit_freq[m] > 0).collect();

    // 1. Groupes de latents (taille <= cfg.max_win_mh)
    let mut h_groups: Vec<Vec<usize>> = Vec::new();
    if m_h == 0 {
        h_groups.push(Vec::new());
    } else if m_h <= cfg.max_win_mh {
        h_groups.push((0..m_h).collect());
    } else {
        let mut covered = vec![false; m_h];
        let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();

        // Ordonner les graines latentes par force de couplage avec V_E
        let mut seeds: Vec<usize> = (0..m_h).collect();
        seeds.sort_by(|&a, &b| {
            let sa: f64 = (0..m_e)
                .map(|m| cause.k_eh[m][a].abs() + cause.k_he[a][m].abs())
                .sum();
            let sb: f64 = (0..m_e)
                .map(|m| cause.k_eh[m][b].abs() + cause.k_he[b][m].abs())
                .sum();
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        for &seed in &seeds {
            if covered[seed] && h_groups.len() >= 2 {
                continue;
            }
            let mut grp = vec![seed];
            let mut in_grp = vec![false; m_h];
            in_grp[seed] = true;
            while grp.len() < cfg.max_win_mh {
                let mut best_j = None;
                let mut best_sc = -1.0f64;
                for j in 0..m_h {
                    if in_grp[j] {
                        continue;
                    }
                    let mut sc = 0.0;
                    for &g in &grp {
                        sc += cause.k_hh[j][g].abs() + cause.k_hh[g][j].abs();
                        // Couplage partagé sur les mêmes unités V_E
                        for m in 0..m_e {
                            sc += 0.25 * (cause.k_eh[m][j].abs() * cause.k_eh[m][g].abs()).sqrt();
                        }
                    }
                    if !covered[j] {
                        sc += 0.1;
                    }
                    if sc > best_sc {
                        best_sc = sc;
                        best_j = Some(j);
                    }
                }
                if let Some(j) = best_j {
                    in_grp[j] = true;
                    grp.push(j);
                } else {
                    break;
                }
            }
            grp.sort_unstable();
            if seen.insert(grp.clone()) {
                for &g in &grp {
                    covered[g] = true;
                }
                h_groups.push(grp);
            }
        }
    }

    // 2. Pour chaque groupe latent, sélection des unités explicites + classe résiduelle bot
    let mut windows = Vec::with_capacity(h_groups.len());
    for h_nodes in h_groups {
        let mut in_h = vec![false; m_h];
        for &hi in &h_nodes {
            in_h[hi] = true;
        }
        let bg_h_nodes: Vec<usize> = (0..m_h).filter(|&i| !in_h[i]).collect();

        let (kept_units, collapsed_units) = if active_units.len() <= cfg.max_win_me {
            let mut kept = active_units.clone();
            if kept.is_empty() && m_e > 0 {
                kept.push(0);
            }
            let mut in_k = vec![false; m_e];
            for &u in &kept {
                in_k[u] = true;
            }
            let coll: Vec<usize> = (0..m_e).filter(|&m| !in_k[m] && unit_freq[m] > 0).collect();
            (kept, coll)
        } else {
            let keep_n = cfg.max_win_me.saturating_sub(1).max(1);
            let mut scored: Vec<(usize, f64)> = active_units
                .iter()
                .map(|&m| {
                    let coup: f64 = h_nodes
                        .iter()
                        .map(|&hi| cause.k_eh[m][hi].abs() + cause.k_he[hi][m].abs())
                        .sum();
                    let sc = unit_unc[m] + 0.5 * coup + 0.01 * unit_freq[m] as f64;
                    (m, sc)
                })
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut kept: Vec<usize> = scored.iter().take(keep_n).map(|&(m, _)| m).collect();
            kept.sort_unstable();
            let mut in_k = vec![false; m_e];
            for &u in &kept {
                in_k[u] = true;
            }
            let coll: Vec<usize> = active_units.iter().copied().filter(|&m| !in_k[m]).collect();
            (kept, coll)
        };

        let has_bot = !collapsed_units.is_empty();
        let win_c = kept_units.len() + if has_bot { 1 } else { 0 };
        let bot_idx = kept_units.len();

        let mut unit_map = vec![if has_bot { bot_idx } else { 0 }; m_e];
        for (loc, &u) in kept_units.iter().enumerate() {
            unit_map[u] = loc;
        }

        let mut collapsed_weights = Vec::with_capacity(collapsed_units.len());
        if has_bot {
            let tot: usize = collapsed_units.iter().map(|&m| unit_freq[m]).sum();
            for &m in &collapsed_units {
                let w = if tot > 0 {
                    unit_freq[m] as f64 / tot as f64
                } else {
                    1.0 / collapsed_units.len() as f64
                };
                collapsed_weights.push(w);
            }
        }

        windows.push(CausalWindow {
            h_nodes,
            bg_h_nodes,
            kept_units,
            collapsed_units,
            collapsed_weights,
            win_c,
            unit_map,
        });
    }

    windows
}

fn build_window_seq(
    u_seq: &SpanUnitSeq,
    win: &CausalWindow,
    eval_start_unit: usize,
) -> WindowSeq {
    let start = eval_start_unit.min(u_seq.u.len());
    let y: Vec<usize> = u_seq.u[start..].iter().map(|&u| win.unit_map[u]).collect();
    let adj_valid: Vec<bool> = if start < u_seq.adj_valid.len() {
        u_seq.adj_valid[start..].to_vec()
    } else {
        Vec::new()
    };
    let c = win.win_c.max(1);

    let mut bi_cnt = vec![vec![0usize; c]; c];
    let mut row_cnt = vec![0usize; c];
    let mut valid_trans_count = 0usize;
    for k in 0..adj_valid.len() {
        if !adj_valid[k] {
            continue;
        }
        bi_cnt[y[k]][y[k + 1]] += 1;
        row_cnt[y[k]] += 1;
        valid_trans_count += 1;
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

    let mut p_bi_2step = vec![vec![0.0; c]; c];
    for i in 0..c {
        for j in 0..c {
            let mut s = 0.0;
            for m in 0..c {
                s += p_bi[i][m] * p_bi[m][j];
            }
            p_bi_2step[i][j] = s;
        }
    }

    WindowSeq {
        y,
        adj_valid,
        win_c: c,
        p_bi,
        p_bi_2step,
        byte_denom_bits: u_seq.byte_denom_bits,
        valid_trans_count,
    }
}

/// Construit la TPM exacte (f64) d'une fenêtre (avec lumping exact de bot et marginalisation bg_h).
fn build_window_tpm_f64(
    cause: &SculptedCauseF64,
    win: &CausalWindow,
    scale_k: f64,
    delta_bh: f64,
) -> WindowTpmF64 {
    let c = win.win_c;
    let k_h = win.h_nodes.len();
    let n_h = 1usize << k_h;
    let n_s = c * n_h;
    let has_bot = !win.collapsed_units.is_empty();
    let bot_idx = win.kept_units.len();

    // Marginalisation exacte sur au plus 4 bits de fond bg_h (au-delà: champ moyen 0.5)
    let exact_bg_n = win.bg_h_nodes.len().min(4);
    let n_bg = 1usize << exact_bg_n;
    let inv_bg = 1.0 / n_bg as f64;

    let mut p_y = vec![vec![0.0; c]; n_s];
    let mut p_h1 = vec![vec![0.0; k_h]; n_s];
    let mut p_h_dist = vec![vec![0.0; n_h]; n_s];
    let mut full_logits = vec![0.0; cause.m_e];
    let mut full_probs = vec![0.0; cause.m_e];

    for yc in 0..c {
        let src_pairs: Vec<(usize, f64)> = if has_bot && yc == bot_idx {
            win.collapsed_units
                .iter()
                .copied()
                .zip(win.collapsed_weights.iter().copied())
                .collect()
        } else {
            vec![(win.kept_units[yc], 1.0)]
        };

        for h in 0..n_h {
            let s = yc * n_h + h;
            for &(src_u, w_u) in &src_pairs {
                for bg in 0..n_bg {
                    let wt = w_u * inv_bg;
                    // Logits sur toutes les unités M_E, puis lumping exact des probabilités softmax
                    for dst_u in 0..cause.m_e {
                        let mut l = cause.b_e[dst_u] + scale_k * cause.k_ee[dst_u][src_u];
                        for (loc_j, &gj) in win.h_nodes.iter().enumerate() {
                            if ((h >> loc_j) & 1) == 1 {
                                l += scale_k * cause.k_eh[dst_u][gj];
                            }
                        }
                        for (bp, &gj) in win.bg_h_nodes.iter().enumerate() {
                            let bit = if bp < exact_bg_n {
                                ((bg >> bp) & 1) as f64
                            } else {
                                0.5
                            };
                            l += scale_k * cause.k_eh[dst_u][gj] * bit;
                        }
                        full_logits[dst_u] = l;
                    }
                    softmax_f64(&full_logits, &mut full_probs);

                    for (loc_r, &ru) in win.kept_units.iter().enumerate() {
                        p_y[s][loc_r] += wt * full_probs[ru];
                    }
                    if has_bot {
                        let mut sum_kept = 0.0;
                        for &ru in &win.kept_units {
                            sum_kept += full_probs[ru];
                        }
                        p_y[s][bot_idx] += wt * (1.0 - sum_kept).max(0.0);
                    }

                    // Probabilités latentes h'_i pour les latents de la fenêtre
                    for (loc_i, &gi) in win.h_nodes.iter().enumerate() {
                        let mut l = cause.b_h[gi] + delta_bh + scale_k * cause.k_he[gi][src_u];
                        for (loc_j, &gj) in win.h_nodes.iter().enumerate() {
                            if ((h >> loc_j) & 1) == 1 {
                                l += scale_k * cause.k_hh[gi][gj];
                            }
                        }
                        for (bp, &gj) in win.bg_h_nodes.iter().enumerate() {
                            let bit = if bp < exact_bg_n {
                                ((bg >> bp) & 1) as f64
                            } else {
                                0.5
                            };
                            l += scale_k * cause.k_hh[gi][gj] * bit;
                        }
                        p_h1[s][loc_i] += wt * sigmoid_f64(l);
                    }
                }
            }

            // Normalisation de sécurité sur p_y[s]
            let sy: f64 = p_y[s].iter().sum();
            if sy > 1e-30 {
                for v in &mut p_y[s] {
                    *v /= sy;
                }
            }

            // Distribution factorisée sur h'
            p_h_dist[s][0] = 1.0;
            for i in 0..k_h {
                let p1 = p_h1[s][i];
                let p0 = 1.0 - p1;
                let span = 1usize << i;
                for sub in 0..span {
                    let base = p_h_dist[s][sub];
                    p_h_dist[s][sub] = base * p0;
                    p_h_dist[s][sub | span] = base * p1;
                }
            }
        }
    }

    WindowTpmF64 {
        c,
        m_h: k_h,
        n_h,
        p_y,
        p_h1,
        p_h_dist,
    }
}

/// Version `Tape` strictement identique à `build_window_tpm_f64` (pour rejeu Danskin).
fn build_window_tpm_var(
    tape: &mut Tape,
    cause: &SculptedCauseVar,
    win: &CausalWindow,
    scale_k: f64,
    delta_bh: f64,
) -> WindowTpmVar {
    let c = win.win_c;
    let k_h = win.h_nodes.len();
    let n_h = 1usize << k_h;
    let n_s = c * n_h;
    let has_bot = !win.collapsed_units.is_empty();
    let bot_idx = win.kept_units.len();
    let exact_bg_n = win.bg_h_nodes.len().min(4);
    let n_bg = 1usize << exact_bg_n;
    let inv_bg = 1.0 / n_bg as f64;
    let zero = tape.constant(0.0);
    let one = tape.constant(1.0);

    let mut p_y = vec![vec![zero; c]; n_s];
    let mut p_h1 = vec![vec![zero; k_h]; n_s];
    let mut p_h_dist = vec![vec![zero; n_h]; n_s];

    for yc in 0..c {
        let src_pairs: Vec<(usize, f64)> = if has_bot && yc == bot_idx {
            win.collapsed_units
                .iter()
                .copied()
                .zip(win.collapsed_weights.iter().copied())
                .collect()
        } else {
            vec![(win.kept_units[yc], 1.0)]
        };

        for h in 0..n_h {
            let s = yc * n_h + h;
            for &(src_u, w_u) in &src_pairs {
                for bg in 0..n_bg {
                    let wt = w_u * inv_bg;
                    let mut full_logits = Vec::with_capacity(cause.m_e);
                    for dst_u in 0..cause.m_e {
                        let k_ee_s = tape.scale(cause.k_ee[dst_u][src_u], scale_k);
                        let mut l = tape.add(cause.b_e[dst_u], k_ee_s);
                        for (loc_j, &gj) in win.h_nodes.iter().enumerate() {
                            if ((h >> loc_j) & 1) == 1 {
                                let t = tape.scale(cause.k_eh[dst_u][gj], scale_k);
                                l = tape.add(l, t);
                            }
                        }
                        for (bp, &gj) in win.bg_h_nodes.iter().enumerate() {
                            let bit = if bp < exact_bg_n {
                                ((bg >> bp) & 1) as f64
                            } else {
                                0.5
                            };
                            if bit > 0.0 {
                                let t = tape.scale(cause.k_eh[dst_u][gj], scale_k * bit);
                                l = tape.add(l, t);
                            }
                        }
                        full_logits.push(l);
                    }
                    let full_probs = tape.softmax(&full_logits);

                    let mut sum_kept = zero;
                    for (loc_r, &ru) in win.kept_units.iter().enumerate() {
                        let contrib = tape.scale(full_probs[ru], wt);
                        p_y[s][loc_r] = tape.add(p_y[s][loc_r], contrib);
                        sum_kept = tape.add(sum_kept, full_probs[ru]);
                    }
                    if has_bot {
                        let rem = tape.sub(one, sum_kept);
                        let rem_pos = tape.relu(rem);
                        let contrib = tape.scale(rem_pos, wt);
                        p_y[s][bot_idx] = tape.add(p_y[s][bot_idx], contrib);
                    }

                    for (loc_i, &gi) in win.h_nodes.iter().enumerate() {
                        let k_he_s = tape.scale(cause.k_he[gi][src_u], scale_k);
                        let b_shifted = tape.add_const(cause.b_h[gi], delta_bh);
                        let mut l = tape.add(b_shifted, k_he_s);
                        for (loc_j, &gj) in win.h_nodes.iter().enumerate() {
                            if ((h >> loc_j) & 1) == 1 {
                                let t = tape.scale(cause.k_hh[gi][gj], scale_k);
                                l = tape.add(l, t);
                            }
                        }
                        for (bp, &gj) in win.bg_h_nodes.iter().enumerate() {
                            let bit = if bp < exact_bg_n {
                                ((bg >> bp) & 1) as f64
                            } else {
                                0.5
                            };
                            if bit > 0.0 {
                                let t = tape.scale(cause.k_hh[gi][gj], scale_k * bit);
                                l = tape.add(l, t);
                            }
                        }
                        let sig = tape.sigmoid(l);
                        let contrib = tape.scale(sig, wt);
                        p_h1[s][loc_i] = tape.add(p_h1[s][loc_i], contrib);
                    }
                }
            }

            let sy = tape.sum(&p_y[s]);
            if tape.val(sy) > 1e-30 {
                for yc2 in 0..c {
                    p_y[s][yc2] = tape.div(p_y[s][yc2], sy);
                }
            }

            p_h_dist[s][0] = one;
            for i in 0..k_h {
                let p1 = p_h1[s][i];
                let p0 = tape.sub(one, p1);
                let span = 1usize << i;
                for sub in 0..span {
                    let base = p_h_dist[s][sub];
                    p_h_dist[s][sub] = tape.mul(base, p0);
                    p_h_dist[s][sub | span] = tape.mul(base, p1);
                }
            }
        }
    }

    WindowTpmVar {
        c,
        m_h: k_h,
        n_h,
        p_y,
        p_h1,
        p_h_dist,
    }
}

/// TPM autonome d'un complexe U = {Y} U H_U (marginalisation uniforme exacte de U_bar).
fn build_autonomous_tpm_f64(full: &WindowTpmF64, u_mask: usize) -> WindowTpmF64 {
    let c = full.c;
    let mut u_nodes = Vec::new();
    let mut bg_nodes = Vec::new();
    for i in 0..full.m_h {
        if ((u_mask >> i) & 1) == 1 {
            u_nodes.push(i);
        } else {
            bg_nodes.push(i);
        }
    }
    let k = u_nodes.len();
    let n_hu = 1usize << k;
    let n_bg = 1usize << bg_nodes.len();
    let inv_bg = 1.0 / n_bg as f64;
    let n_u = c * n_hu;

    let mut p_y = vec![vec![0.0; c]; n_u];
    let mut p_h1 = vec![vec![0.0; k]; n_u];
    let mut p_h_dist = vec![vec![0.0; n_hu]; n_u];

    for y in 0..c {
        for hu in 0..n_hu {
            let su = y * n_hu + hu;
            let mut h_u_base = 0usize;
            for (loc_i, &gi) in u_nodes.iter().enumerate() {
                if ((hu >> loc_i) & 1) == 1 {
                    h_u_base |= 1usize << gi;
                }
            }
            for bg in 0..n_bg {
                let mut full_h = h_u_base;
                for (bp, &gi) in bg_nodes.iter().enumerate() {
                    if ((bg >> bp) & 1) == 1 {
                        full_h |= 1usize << gi;
                    }
                }
                let fs = y * full.n_h + full_h;
                for yn in 0..c {
                    p_y[su][yn] += full.p_y[fs][yn] * inv_bg;
                }
                for (loc_i, &gi) in u_nodes.iter().enumerate() {
                    p_h1[su][loc_i] += full.p_h1[fs][gi] * inv_bg;
                }
            }
            p_h_dist[su][0] = 1.0;
            for loc_i in 0..k {
                let p1 = p_h1[su][loc_i];
                let p0 = 1.0 - p1;
                let span = 1usize << loc_i;
                for sub in 0..span {
                    let base = p_h_dist[su][sub];
                    p_h_dist[su][sub] = base * p0;
                    p_h_dist[su][sub | span] = base * p1;
                }
            }
        }
    }

    WindowTpmF64 {
        c,
        m_h: k,
        n_h: n_hu,
        p_y,
        p_h1,
        p_h_dist,
    }
}

fn build_autonomous_tpm_var(tape: &mut Tape, full: &WindowTpmVar, u_mask: usize) -> WindowTpmVar {
    let c = full.c;
    let mut u_nodes = Vec::new();
    let mut bg_nodes = Vec::new();
    for i in 0..full.m_h {
        if ((u_mask >> i) & 1) == 1 {
            u_nodes.push(i);
        } else {
            bg_nodes.push(i);
        }
    }
    let k = u_nodes.len();
    let n_hu = 1usize << k;
    let n_bg = 1usize << bg_nodes.len();
    let inv_bg = 1.0 / n_bg as f64;
    let n_u = c * n_hu;
    let zero = tape.constant(0.0);
    let one = tape.constant(1.0);

    let mut p_y = vec![vec![zero; c]; n_u];
    let mut p_h1 = vec![vec![zero; k]; n_u];
    let mut p_h_dist = vec![vec![zero; n_hu]; n_u];

    for y in 0..c {
        for hu in 0..n_hu {
            let su = y * n_hu + hu;
            let mut h_u_base = 0usize;
            for (loc_i, &gi) in u_nodes.iter().enumerate() {
                if ((hu >> loc_i) & 1) == 1 {
                    h_u_base |= 1usize << gi;
                }
            }
            for bg in 0..n_bg {
                let mut full_h = h_u_base;
                for (bp, &gi) in bg_nodes.iter().enumerate() {
                    if ((bg >> bp) & 1) == 1 {
                        full_h |= 1usize << gi;
                    }
                }
                let fs = y * full.n_h + full_h;
                for yn in 0..c {
                    let t = tape.scale(full.p_y[fs][yn], inv_bg);
                    p_y[su][yn] = tape.add(p_y[su][yn], t);
                }
                for (loc_i, &gi) in u_nodes.iter().enumerate() {
                    let t = tape.scale(full.p_h1[fs][gi], inv_bg);
                    p_h1[su][loc_i] = tape.add(p_h1[su][loc_i], t);
                }
            }
            p_h_dist[su][0] = one;
            for loc_i in 0..k {
                let p1 = p_h1[su][loc_i];
                let p0 = tape.sub(one, p1);
                let span = 1usize << loc_i;
                for sub in 0..span {
                    let base = p_h_dist[su][sub];
                    p_h_dist[su][sub] = tape.mul(base, p0);
                    p_h_dist[su][sub | span] = tape.mul(base, p1);
                }
            }
        }
    }

    WindowTpmVar {
        c,
        m_h: k,
        n_h: n_hu,
        p_y,
        p_h1,
        p_h_dist,
    }
}

// ============================================================================
// ENSEMBLES DE TRAJECTOIRES O(L * D) (f64 ET Tape) RESPECTANT adj_valid
// ============================================================================
#[derive(Clone, Copy, PartialEq, Eq)]
enum EnsKind {
    Id,
    Dep,
    Abs,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RegimeKind {
    Id,
    Dep,
    Abs,
    RefPos,
    RefNeg,
}

enum StepStateF64 {
    Obs { y: usize, pi: Vec<f64> },
    Masked { q_yh: Vec<f64> },
}

struct StepEntryF64 {
    w: f64,
    state: StepStateF64,
    y_next: usize,
    p_bi_ref: f64,
    pi_marg: Vec<f64>,
    pi_next_marg: Vec<f64>,
}

enum StepStateVar {
    Obs { y: usize, pi: Vec<Var> },
    Masked { q_yh: Vec<Var> },
}

struct StepEntryVar {
    w: f64,
    state: StepStateVar,
    y_next: usize,
    p_bi_ref: f64,
    pi_marg: Vec<Var>,
    pi_next_marg: Vec<Var>,
}

fn filter_step_obs_f64(tpm: &WindowTpmF64, y_cur: usize, y_next: usize, pi: &[f64]) -> Vec<f64> {
    let n_h = tpm.n_h;
    let mut next = vec![0.0; n_h];
    for h in 0..n_h {
        let s = y_cur * n_h + h;
        let w = pi[h] * tpm.p_y[s][y_next];
        for hn in 0..n_h {
            next[hn] += w * tpm.p_h_dist[s][hn];
        }
    }
    let z: f64 = next.iter().sum();
    if z > 1e-300 {
        for v in &mut next {
            *v /= z;
        }
    } else {
        for v in &mut next {
            *v = 1.0 / n_h as f64;
        }
    }
    next
}

fn filter_step_obs_var(
    tape: &mut Tape,
    tpm: &WindowTpmVar,
    y_cur: usize,
    y_next: usize,
    pi: &[Var],
) -> Vec<Var> {
    let n_h = tpm.n_h;
    let zero = tape.constant(0.0);
    let mut next = vec![zero; n_h];
    for h in 0..n_h {
        let s = y_cur * n_h + h;
        let w = tape.mul(pi[h], tpm.p_y[s][y_next]);
        for hn in 0..n_h {
            let t = tape.mul(w, tpm.p_h_dist[s][hn]);
            next[hn] = tape.add(next[hn], t);
        }
    }
    let z = tape.sum(&next);
    if tape.val(z) > 1e-30 {
        for hn in 0..n_h {
            next[hn] = tape.div(next[hn], z);
        }
        next
    } else {
        vec![tape.constant(1.0 / n_h as f64); n_h]
    }
}

fn build_ensemble_f64(
    tpm: &WindowTpmF64,
    wseq: &WindowSeq,
    kind: EnsKind,
    dep_depth: usize,
) -> Vec<StepEntryF64> {
    let n_h = tpm.n_h;
    let l = wseq.y.len();
    if l < 2 || wseq.valid_trans_count == 0 {
        return Vec::new();
    }
    let n_trans = wseq.adj_valid.len();

    match kind {
        EnsKind::Id => {
            let w = 1.0 / wseq.valid_trans_count as f64;
            let mut pi = vec![1.0 / n_h as f64; n_h];
            let mut out = Vec::with_capacity(wseq.valid_trans_count);
            for t in 0..n_trans {
                if !wseq.adj_valid[t] {
                    pi.fill(1.0 / n_h as f64);
                    continue;
                }
                let pi_next = filter_step_obs_f64(tpm, wseq.y[t], wseq.y[t + 1], &pi);
                out.push(StepEntryF64 {
                    w,
                    state: StepStateF64::Obs {
                        y: wseq.y[t],
                        pi: pi.clone(),
                    },
                    y_next: wseq.y[t + 1],
                    p_bi_ref: wseq.p_bi[wseq.y[t]][wseq.y[t + 1]],
                    pi_marg: pi,
                    pi_next_marg: pi_next.clone(),
                });
                pi = pi_next;
            }
            out
        }
        EnsKind::Dep => {
            // Comptage du nombre de démarrages atteignant chaque transition valide
            let mut hits = vec![0usize; n_trans];
            for t0 in 0..n_trans {
                if !wseq.adj_valid[t0] {
                    continue;
                }
                let t_end = (t0 + dep_depth).min(n_trans);
                for t in t0..t_end {
                    if !wseq.adj_valid[t] {
                        break;
                    }
                    hits[t] += 1;
                }
            }
            let mut out = Vec::with_capacity(wseq.valid_trans_count * dep_depth);
            for t0 in 0..n_trans {
                if !wseq.adj_valid[t0] {
                    continue;
                }
                let mut pi = vec![1.0 / n_h as f64; n_h];
                let t_end = (t0 + dep_depth).min(n_trans);
                for t in t0..t_end {
                    if !wseq.adj_valid[t] {
                        break;
                    }
                    let w = 1.0 / ((wseq.valid_trans_count * hits[t].max(1)) as f64);
                    let pi_next = filter_step_obs_f64(tpm, wseq.y[t], wseq.y[t + 1], &pi);
                    out.push(StepEntryF64 {
                        w,
                        state: StepStateF64::Obs {
                            y: wseq.y[t],
                            pi: pi.clone(),
                        },
                        y_next: wseq.y[t + 1],
                        p_bi_ref: wseq.p_bi[wseq.y[t]][wseq.y[t + 1]],
                        pi_marg: pi,
                        pi_next_marg: pi_next.clone(),
                    });
                    pi = pi_next;
                }
            }
            out
        }
        EnsKind::Abs => {
            let mut valid_masks = Vec::new();
            for tm in 1..(l - 1) {
                if wseq.adj_valid[tm - 1] && wseq.adj_valid[tm] {
                    valid_masks.push(tm);
                }
            }
            if valid_masks.is_empty() {
                return build_ensemble_f64(tpm, wseq, EnsKind::Id, dep_depth);
            }
            let c = tpm.c;
            let mut pi_id = vec![vec![1.0 / n_h as f64; n_h]; l];
            for t in 0..n_trans {
                if !wseq.adj_valid[t] {
                    pi_id[t + 1].fill(1.0 / n_h as f64);
                } else {
                    pi_id[t + 1] = filter_step_obs_f64(tpm, wseq.y[t], wseq.y[t + 1], &pi_id[t]);
                }
            }

            let n_masks = valid_masks.len();
            let mut out = Vec::with_capacity(n_masks * dep_depth);
            for &tm in &valid_masks {
                let mut extra_valid = 0usize;
                for step in 0..(dep_depth - 1) {
                    let t = tm + 1 + step;
                    if t < n_trans && wseq.adj_valid[t] {
                        extra_valid += 1;
                    } else {
                        break;
                    }
                }
                let win_len = 1 + extra_valid;
                let w = 1.0 / ((n_masks * win_len) as f64);

                let pi_prev = &pi_id[tm - 1];
                let mut q_yh = vec![0.0; c * n_h];
                let mut pi_m = vec![0.0; n_h];
                for h in 0..n_h {
                    let s = wseq.y[tm - 1] * n_h + h;
                    for ym in 0..c {
                        let pw = pi_prev[h] * tpm.p_y[s][ym];
                        for hm in 0..n_h {
                            let val = pw * tpm.p_h_dist[s][hm];
                            q_yh[ym * n_h + hm] += val;
                            pi_m[hm] += val;
                        }
                    }
                }
                let mut pi_next = vec![0.0; n_h];
                for ym in 0..c {
                    for hm in 0..n_h {
                        let s = ym * n_h + hm;
                        let pw = q_yh[s] * tpm.p_y[s][wseq.y[tm + 1]];
                        for hn in 0..n_h {
                            pi_next[hn] += pw * tpm.p_h_dist[s][hn];
                        }
                    }
                }
                let z: f64 = pi_next.iter().sum();
                if z > 1e-300 {
                    for v in &mut pi_next {
                        *v /= z;
                    }
                } else {
                    pi_next.fill(1.0 / n_h as f64);
                }

                out.push(StepEntryF64 {
                    w,
                    state: StepStateF64::Masked { q_yh },
                    y_next: wseq.y[tm + 1],
                    p_bi_ref: wseq.p_bi_2step[wseq.y[tm - 1]][wseq.y[tm + 1]],
                    pi_marg: pi_m,
                    pi_next_marg: pi_next.clone(),
                });

                let mut pi = pi_next;
                for step in 0..extra_valid {
                    let t = tm + 1 + step;
                    let pi_n = filter_step_obs_f64(tpm, wseq.y[t], wseq.y[t + 1], &pi);
                    out.push(StepEntryF64 {
                        w,
                        state: StepStateF64::Obs {
                            y: wseq.y[t],
                            pi: pi.clone(),
                        },
                        y_next: wseq.y[t + 1],
                        p_bi_ref: wseq.p_bi[wseq.y[t]][wseq.y[t + 1]],
                        pi_marg: pi,
                        pi_next_marg: pi_n.clone(),
                    });
                    pi = pi_n;
                }
            }
            out
        }
    }
}

fn build_ensemble_var(
    tape: &mut Tape,
    tpm: &WindowTpmVar,
    wseq: &WindowSeq,
    kind: EnsKind,
    dep_depth: usize,
) -> Vec<StepEntryVar> {
    let n_h = tpm.n_h;
    let l = wseq.y.len();
    if l < 2 || wseq.valid_trans_count == 0 {
        return Vec::new();
    }
    let n_trans = wseq.adj_valid.len();
    let unif_h = vec![tape.constant(1.0 / n_h as f64); n_h];
    let zero = tape.constant(0.0);

    match kind {
        EnsKind::Id => {
            let w = 1.0 / wseq.valid_trans_count as f64;
            let mut pi = unif_h.clone();
            let mut out = Vec::with_capacity(wseq.valid_trans_count);
            for t in 0..n_trans {
                if !wseq.adj_valid[t] {
                    pi = unif_h.clone();
                    continue;
                }
                let pi_next = filter_step_obs_var(tape, tpm, wseq.y[t], wseq.y[t + 1], &pi);
                out.push(StepEntryVar {
                    w,
                    state: StepStateVar::Obs {
                        y: wseq.y[t],
                        pi: pi.clone(),
                    },
                    y_next: wseq.y[t + 1],
                    p_bi_ref: wseq.p_bi[wseq.y[t]][wseq.y[t + 1]],
                    pi_marg: pi,
                    pi_next_marg: pi_next.clone(),
                });
                pi = pi_next;
            }
            out
        }
        EnsKind::Dep => {
            let mut hits = vec![0usize; n_trans];
            for t0 in 0..n_trans {
                if !wseq.adj_valid[t0] {
                    continue;
                }
                let t_end = (t0 + dep_depth).min(n_trans);
                for t in t0..t_end {
                    if !wseq.adj_valid[t] {
                        break;
                    }
                    hits[t] += 1;
                }
            }
            let mut out = Vec::with_capacity(wseq.valid_trans_count * dep_depth);
            for t0 in 0..n_trans {
                if !wseq.adj_valid[t0] {
                    continue;
                }
                let mut pi = unif_h.clone();
                let t_end = (t0 + dep_depth).min(n_trans);
                for t in t0..t_end {
                    if !wseq.adj_valid[t] {
                        break;
                    }
                    let w = 1.0 / ((wseq.valid_trans_count * hits[t].max(1)) as f64);
                    let pi_next = filter_step_obs_var(tape, tpm, wseq.y[t], wseq.y[t + 1], &pi);
                    out.push(StepEntryVar {
                        w,
                        state: StepStateVar::Obs {
                            y: wseq.y[t],
                            pi: pi.clone(),
                        },
                        y_next: wseq.y[t + 1],
                        p_bi_ref: wseq.p_bi[wseq.y[t]][wseq.y[t + 1]],
                        pi_marg: pi,
                        pi_next_marg: pi_next.clone(),
                    });
                    pi = pi_next;
                }
            }
            out
        }
        EnsKind::Abs => {
            let mut valid_masks = Vec::new();
            for tm in 1..(l - 1) {
                if wseq.adj_valid[tm - 1] && wseq.adj_valid[tm] {
                    valid_masks.push(tm);
                }
            }
            if valid_masks.is_empty() {
                return build_ensemble_var(tape, tpm, wseq, EnsKind::Id, dep_depth);
            }
            let c = tpm.c;
            let mut pi_id = vec![unif_h.clone(); l];
            for t in 0..n_trans {
                if !wseq.adj_valid[t] {
                    pi_id[t + 1] = unif_h.clone();
                } else {
                    pi_id[t + 1] = filter_step_obs_var(tape, tpm, wseq.y[t], wseq.y[t + 1], &pi_id[t]);
                }
            }

            let n_masks = valid_masks.len();
            let mut out = Vec::with_capacity(n_masks * dep_depth);
            for &tm in &valid_masks {
                let mut extra_valid = 0usize;
                for step in 0..(dep_depth - 1) {
                    let t = tm + 1 + step;
                    if t < n_trans && wseq.adj_valid[t] {
                        extra_valid += 1;
                    } else {
                        break;
                    }
                }
                let win_len = 1 + extra_valid;
                let w = 1.0 / ((n_masks * win_len) as f64);

                let pi_prev = &pi_id[tm - 1];
                let mut q_yh = vec![zero; c * n_h];
                let mut pi_m = vec![zero; n_h];
                for h in 0..n_h {
                    let s = wseq.y[tm - 1] * n_h + h;
                    for ym in 0..c {
                        let pw = tape.mul(pi_prev[h], tpm.p_y[s][ym]);
                        for hm in 0..n_h {
                            let val = tape.mul(pw, tpm.p_h_dist[s][hm]);
                            q_yh[ym * n_h + hm] = tape.add(q_yh[ym * n_h + hm], val);
                            pi_m[hm] = tape.add(pi_m[hm], val);
                        }
                    }
                }
                let mut pi_next = vec![zero; n_h];
                for ym in 0..c {
                    for hm in 0..n_h {
                        let s = ym * n_h + hm;
                        let pw = tape.mul(q_yh[s], tpm.p_y[s][wseq.y[tm + 1]]);
                        for hn in 0..n_h {
                            let val = tape.mul(pw, tpm.p_h_dist[s][hn]);
                            pi_next[hn] = tape.add(pi_next[hn], val);
                        }
                    }
                }
                let z = tape.sum(&pi_next);
                if tape.val(z) > 1e-30 {
                    for hn in 0..n_h {
                        pi_next[hn] = tape.div(pi_next[hn], z);
                    }
                } else {
                    pi_next = unif_h.clone();
                }

                out.push(StepEntryVar {
                    w,
                    state: StepStateVar::Masked { q_yh },
                    y_next: wseq.y[tm + 1],
                    p_bi_ref: wseq.p_bi_2step[wseq.y[tm - 1]][wseq.y[tm + 1]],
                    pi_marg: pi_m,
                    pi_next_marg: pi_next.clone(),
                });

                let mut pi = pi_next;
                for step in 0..extra_valid {
                    let t = tm + 1 + step;
                    let pi_n = filter_step_obs_var(tape, tpm, wseq.y[t], wseq.y[t + 1], &pi);
                    out.push(StepEntryVar {
                        w,
                        state: StepStateVar::Obs {
                            y: wseq.y[t],
                            pi: pi.clone(),
                        },
                        y_next: wseq.y[t + 1],
                        p_bi_ref: wseq.p_bi[wseq.y[t]][wseq.y[t + 1]],
                        pi_marg: pi,
                        pi_next_marg: pi_n.clone(),
                    });
                    pi = pi_n;
                }
            }
            out
        }
    }
}

// ============================================================================
// IIT 4.0 RESIDUALISEE AUTONOME (f64) + TRACE DANSKIN
// ============================================================================
struct AutonomousComplexF64 {
    u_mask: usize,
    tpm: WindowTpmF64,
    num_cuts: usize,
    cut_meta: Vec<(usize, usize)>,
    se_star: Vec<usize>,
    sc_star: Vec<usize>,
    phi_e: Vec<Vec<f64>>,
    phi_c: Vec<Vec<f64>>,
}

fn precompute_autonomous_complexes_f64(
    full: &WindowTpmF64,
    wseq: &WindowSeq,
) -> Vec<AutonomousComplexF64> {
    if full.m_h == 0 {
        return Vec::new();
    }
    let c = full.c;
    let mut complexes = Vec::with_capacity(full.n_h - 1);

    for u_mask in 1..full.n_h {
        let tpm_u = build_autonomous_tpm_f64(full, u_mask);
        let k = tpm_u.m_h;
        let n_hu = tpm_u.n_h;
        let n_u = c * n_hu;
        let inv_u = 1.0 / n_u as f64;
        let inv_hu = 1.0 / n_hu as f64;
        let num_cuts = (n_hu - 1) * 3;

        let mut cut_meta = Vec::with_capacity(num_cuts);
        for a_sub in 1..n_hu {
            for ct in 0..3 {
                cut_meta.push((a_sub, ct));
            }
        }

        let mut deficit = vec![vec![0.0; c]; c];
        for yp in 0..c {
            for yc in 0..c {
                let mut p_bar = 0.0;
                for hu in 0..n_hu {
                    p_bar += tpm_u.p_y[yp * n_hu + hu][yc] * inv_hu;
                }
                deficit[yp][yc] = (wseq.p_bi[yp][yc] - p_bar).max(0.0);
            }
        }

        let mut pe = vec![vec![0.0; n_u]; n_u];
        let mut p_den = vec![vec![0.0; n_u]; n_u];
        let mut pe_unc = vec![0.0; n_u];

        for sp in 0..n_u {
            let yp = sp / n_hu;
            for yn in 0..c {
                let py = tpm_u.p_y[sp][yn];
                let py_den = py + deficit[yp][yn];
                for hun in 0..n_hu {
                    let ph = tpm_u.p_h_dist[sp][hun];
                    let sun = yn * n_hu + hun;
                    let p = py * ph;
                    pe[sp][sun] = p;
                    p_den[sp][sun] = py_den * ph;
                    pe_unc[sun] += p * inv_u;
                }
            }
        }

        let mut se_star = vec![0usize; n_u];
        let mut pe_star = vec![0.0; n_u];
        let mut sc_star = vec![0usize; n_u];
        let mut pc_star = vec![0.0; n_u];
        let mut fwd_sc = vec![0.0; n_u];

        for su in 0..n_u {
            let mut best_ie = f64::NEG_INFINITY;
            for sun in 0..n_u {
                let ie = intrinsic_info_f64(pe[su][sun], pe[su][sun], pe_unc[sun]);
                if ie > best_ie {
                    best_ie = ie;
                    se_star[su] = sun;
                }
            }
            pe_star[su] = pe[su][se_star[su]];

            let col_sum_den: f64 = (0..n_u).map(|sp| p_den[sp][su]).sum();
            let unc_s_den = col_sum_den * inv_u;
            let mut best_ic = f64::NEG_INFINITY;
            for sp in 0..n_u {
                let pc = pe[sp][su] / col_sum_den.max(1e-300);
                let ic = intrinsic_info_f64(pc, pe[sp][su], unc_s_den);
                if ic > best_ic {
                    best_ic = ic;
                    sc_star[su] = sp;
                    pc_star[su] = pc;
                    fwd_sc[su] = pe[sp][su];
                }
            }
        }

        let mut phi_e = vec![vec![0.0; n_u]; num_cuts];
        let mut phi_c = vec![vec![0.0; n_u]; num_cuts];

        for a_sub in 1..n_hu {
            let b_h_sub = (n_hu - 1) ^ a_sub;
            let size_a = a_sub.count_ones() as usize;
            let size_bh = b_h_sub.count_ones() as usize;
            let scale_a = 1.0 / (1usize << size_a) as f64;
            let scale_b = 1.0 / (c * (1usize << size_bh)) as f64;

            let mut cut_a2b_y = vec![vec![0.0; c]; n_u];
            let mut cut_a2b_h = vec![vec![0.0; k]; n_u];
            for y in 0..c {
                for hu in 0..n_hu {
                    let su = y * n_hu + hu;
                    let hb = hu & b_h_sub;
                    let mut sub = a_sub;
                    loop {
                        let st = y * n_hu + (sub | hb);
                        for yn in 0..c {
                            cut_a2b_y[su][yn] += tpm_u.p_y[st][yn] * scale_a;
                        }
                        for loc_i in 0..k {
                            if ((b_h_sub >> loc_i) & 1) == 1 {
                                cut_a2b_h[su][loc_i] += tpm_u.p_h1[st][loc_i] * scale_a;
                            }
                        }
                        if sub == 0 {
                            break;
                        }
                        sub = (sub - 1) & a_sub;
                    }
                    for yn in 0..c {
                        if wseq.p_bi[y][yn] > cut_a2b_y[su][yn] {
                            cut_a2b_y[su][yn] = wseq.p_bi[y][yn];
                        }
                    }
                }
            }

            let mut cut_b2a_h = vec![vec![0.0; k]; n_hu];
            let mut sub_a = a_sub;
            loop {
                for yt in 0..c {
                    let mut sub_b = b_h_sub;
                    loop {
                        let st = yt * n_hu + (sub_a | sub_b);
                        for loc_i in 0..k {
                            if ((a_sub >> loc_i) & 1) == 1 {
                                cut_b2a_h[sub_a][loc_i] += tpm_u.p_h1[st][loc_i] * scale_b;
                            }
                        }
                        if sub_b == 0 {
                            break;
                        }
                        sub_b = (sub_b - 1) & b_h_sub;
                    }
                }
                if sub_a == 0 {
                    break;
                }
                sub_a = (sub_a - 1) & a_sub;
            }

            for ct in 0..3 {
                let cut_idx = (a_sub - 1) * 3 + ct;
                let cut_b = ct == 0 || ct == 2;
                let cut_a = ct == 1 || ct == 2;

                for su in 0..n_u {
                    let y_cur = su / n_hu;
                    let hu_cur = su % n_hu;
                    let ha_cur = hu_cur & a_sub;

                    let sun = se_star[su];
                    let yn = sun / n_hu;
                    let hun = sun % n_hu;
                    let mut p_cut_e = if cut_b {
                        cut_a2b_y[su][yn]
                    } else {
                        tpm_u.p_y[su][yn]
                    };
                    for loc_i in 0..k {
                        let in_a = ((a_sub >> loc_i) & 1) == 1;
                        let p1 = if in_a && cut_a {
                            cut_b2a_h[ha_cur][loc_i]
                        } else if !in_a && cut_b {
                            cut_a2b_h[su][loc_i]
                        } else {
                            tpm_u.p_h1[su][loc_i]
                        };
                        p_cut_e *= if ((hun >> loc_i) & 1) == 1 { p1 } else { 1.0 - p1 };
                    }
                    phi_e[cut_idx][su] = id_pos_fwd_f64(pe_star[su], pe_star[su], p_cut_e);

                    let sp = sc_star[su];
                    let hp = sp % n_hu;
                    let ha_p = hp & a_sub;
                    let mut p_cut_c = if cut_b {
                        cut_a2b_y[sp][y_cur]
                    } else {
                        tpm_u.p_y[sp][y_cur]
                    };
                    for loc_i in 0..k {
                        let in_a = ((a_sub >> loc_i) & 1) == 1;
                        let p1 = if in_a && cut_a {
                            cut_b2a_h[ha_p][loc_i]
                        } else if !in_a && cut_b {
                            cut_a2b_h[sp][loc_i]
                        } else {
                            tpm_u.p_h1[sp][loc_i]
                        };
                        p_cut_c *= if ((hu_cur >> loc_i) & 1) == 1 { p1 } else { 1.0 - p1 };
                    }
                    phi_c[cut_idx][su] = id_pos_fwd_f64(pc_star[su], fwd_sc[su], p_cut_c);
                }
            }
        }

        complexes.push(AutonomousComplexF64 {
            u_mask,
            tpm: tpm_u,
            num_cuts,
            cut_meta,
            se_star,
            sc_star,
            phi_e,
            phi_c,
        });
    }
    complexes
}

fn predictive_prob_f64(tpm: &WindowTpmF64, e: &StepEntryF64) -> f64 {
    let n_h = tpm.n_h;
    match &e.state {
        StepStateF64::Obs { y, pi } => {
            let mut acc = 0.0;
            for h in 0..n_h {
                acc += pi[h] * tpm.p_y[y * n_h + h][e.y_next];
            }
            acc
        }
        StepStateF64::Masked { q_yh } => {
            let mut acc = 0.0;
            for ym in 0..tpm.c {
                for hm in 0..n_h {
                    let s = ym * n_h + hm;
                    acc += q_yh[s] * tpm.p_y[s][e.y_next];
                }
            }
            acc
        }
    }
}

fn cut_prob_f64(tpm_u: &WindowTpmF64, e: &StepEntryF64) -> f64 {
    let n_h = tpm_u.n_h;
    let inv_h = 1.0 / n_h as f64;
    match &e.state {
        StepStateF64::Obs { y, .. } => {
            let mut acc = 0.0;
            for h in 0..n_h {
                acc += tpm_u.p_y[y * n_h + h][e.y_next];
            }
            acc * inv_h
        }
        StepStateF64::Masked { q_yh } => {
            let mut acc = 0.0;
            for ym in 0..tpm_u.c {
                let mut q_y = 0.0;
                let mut avg_y = 0.0;
                for hm in 0..n_h {
                    q_y += q_yh[ym * n_h + hm];
                    avg_y += tpm_u.p_y[ym * n_h + hm][e.y_next];
                }
                acc += q_y * (avg_y * inv_h);
            }
            acc
        }
    }
}

fn predictive_prob_var(tape: &mut Tape, tpm: &WindowTpmVar, e: &StepEntryVar) -> Var {
    let n_h = tpm.n_h;
    let mut acc = tape.constant(0.0);
    match &e.state {
        StepStateVar::Obs { y, pi } => {
            for h in 0..n_h {
                let t = tape.mul(pi[h], tpm.p_y[y * n_h + h][e.y_next]);
                acc = tape.add(acc, t);
            }
        }
        StepStateVar::Masked { q_yh } => {
            for ym in 0..tpm.c {
                for hm in 0..n_h {
                    let s = ym * n_h + hm;
                    let t = tape.mul(q_yh[s], tpm.p_y[s][e.y_next]);
                    acc = tape.add(acc, t);
                }
            }
        }
    }
    acc
}

fn cut_prob_var(tape: &mut Tape, tpm_u: &WindowTpmVar, e: &StepEntryVar) -> Var {
    let n_h = tpm_u.n_h;
    let inv_h = 1.0 / n_h as f64;
    let zero = tape.constant(0.0);
    match &e.state {
        StepStateVar::Obs { y, .. } => {
            let mut acc = zero;
            for h in 0..n_h {
                acc = tape.add(acc, tpm_u.p_y[y * n_h + h][e.y_next]);
            }
            tape.scale(acc, inv_h)
        }
        StepStateVar::Masked { q_yh } => {
            let mut acc = zero;
            for ym in 0..tpm_u.c {
                let mut q_y = zero;
                let mut avg_y = zero;
                for hm in 0..n_h {
                    let s = ym * n_h + hm;
                    q_y = tape.add(q_y, q_yh[s]);
                    avg_y = tape.add(avg_y, tpm_u.p_y[s][e.y_next]);
                }
                let avg_s = tape.scale(avg_y, inv_h);
                let prod = tape.mul(q_y, avg_s);
                acc = tape.add(acc, prod);
            }
            acc
        }
    }
}

/// Trace exacte des décisions discrètes d'un complexe actif pour rejeu Danskin sur `Tape`.
#[derive(Clone)]
struct ComplexDanskinTrace {
    u_mask: usize,
    a_sub: usize,
    cut_type: usize,
    use_phi_e: bool,
    cal_floor_val: f64,
    se_star: Vec<usize>,
    sc_star: Vec<usize>,
    dead: bool,
}

#[derive(Clone)]
struct ModeDanskinTrace {
    kind: EnsKind,
    scale_k: f64,
    delta_bh: f64,
    denom_bits: f64,
    win_u_by_step: Vec<Option<usize>>,       // Index dans `active_complexes`
    active_complexes: Vec<ComplexDanskinTrace>,
}

struct ModeEvalF64 {
    score: f64,
    g_abd: f64,
    eta_max: f64,
    cal_by_complex: Vec<Vec<f64>>,
    trace: ModeDanskinTrace,
}

fn eval_mode_f64(
    full_tpm: &WindowTpmF64,
    wseq: &WindowSeq,
    complexes: &[AutonomousComplexF64],
    kind: EnsKind,
    scale_k: f64,
    delta_bh: f64,
    dep_depth: usize,
    cal_floor: Option<&[Vec<f64>]>,
) -> ModeEvalF64 {
    let full_ens = build_ensemble_f64(full_tpm, wseq, kind, dep_depth);
    let n_steps = full_ens.len();
    if n_steps == 0 || wseq.valid_trans_count == 0 {
        return ModeEvalF64 {
            score: 0.0,
            g_abd: 0.0,
            eta_max: 0.0,
            cal_by_complex: Vec::new(),
            trace: ModeDanskinTrace {
                kind,
                scale_k,
                delta_bh,
                denom_bits: 1.0,
                win_u_by_step: Vec::new(),
                active_complexes: Vec::new(),
            },
        };
    }

    // Dénominateur unifié (correctif denom_bi_ens + verrou anti-méga-span octet fixe)
    let mut ens_bi_per_step = 0.0;
    let mut p_full = vec![0.0; n_steps];
    let mut delta_abd = vec![0.0; n_steps];
    for (idx, e) in full_ens.iter().enumerate() {
        let pf = predictive_prob_f64(full_tpm, e);
        p_full[idx] = pf;
        let l_ref = log2_safe_f64(e.p_bi_ref);
        ens_bi_per_step += e.w * (-l_ref);
        delta_abd[idx] = log2_safe_f64(pf) - l_ref;
    }
    let valid_f = wseq.valid_trans_count as f64;
    let denom_bits = (ens_bi_per_step * valid_f).max(wseq.byte_denom_bits).max(1e-12);
    let l_trans_f = valid_f.max(1.0);
    let b_y = (full_tpm.c.max(2) as f64).log2();

    if complexes.is_empty() || full_tpm.c < 2 {
        let mut s = 0.0;
        for (idx, e) in full_ens.iter().enumerate() {
            s -= e.w * (-delta_abd[idx]).max(0.0);
        }
        return ModeEvalF64 {
            score: (s * valid_f) / denom_bits,
            g_abd: 0.0,
            eta_max: 0.0,
            cal_by_complex: Vec::new(),
            trace: ModeDanskinTrace {
                kind,
                scale_k,
                delta_bh,
                denom_bits,
                win_u_by_step: vec![None; n_steps],
                active_complexes: Vec::new(),
            },
        };
    }

    let num_u = complexes.len();
    let mut delta_read = vec![vec![0.0; n_steps]; num_u];
    let mut eta_u = vec![0.0; num_u];
    let mut cal_by_complex = Vec::with_capacity(num_u);
    let mut raw_traces = Vec::with_capacity(num_u);

    for (u_idx, comp) in complexes.iter().enumerate() {
        let tpm_u = &comp.tpm;
        let k = tpm_u.m_h;
        let n_hu = tpm_u.n_h;
        let u_ens = build_ensemble_f64(tpm_u, wseq, kind, dep_depth);

        let mut pi_bar = vec![0.0; k];
        let mut jsd_sum = vec![0.0; k];
        for e in &u_ens {
            for loc_i in 0..k {
                let mut p_cur = 0.0;
                let mut p_nxt = 0.0;
                for hu in 0..n_hu {
                    if ((hu >> loc_i) & 1) == 1 {
                        p_cur += e.pi_marg[hu];
                        p_nxt += e.pi_next_marg[hu];
                    }
                }
                pi_bar[loc_i] += e.w * p_cur;
                jsd_sum[loc_i] += e.w * jsd_bernoulli_f64(p_nxt, p_cur);
            }
        }
        let mut s_sw = vec![0.0; k];
        for loc_i in 0..k {
            s_sw[loc_i] = entropy2_f64(pi_bar[loc_i]) / l_trans_f + jsd_sum[loc_i];
        }

        let mut d_u = 0.0;
        for (e_idx, e_u) in u_ens.iter().enumerate() {
            let pf = p_full[e_idx];
            if pf <= e_u.p_bi_ref + 1e-15 {
                continue;
            }
            let p_auto = predictive_prob_f64(tpm_u, e_u);
            let p_eff = pf.min(p_auto);
            if p_eff <= e_u.p_bi_ref + 1e-15 {
                continue;
            }
            let p_cut = cut_prob_f64(tpm_u, e_u);
            let denom = p_cut.max(e_u.p_bi_ref);
            let dr = (log2_safe_f64(p_eff) - log2_safe_f64(denom)).max(0.0);
            delta_read[u_idx][e_idx] = dr;
            d_u += e_u.w * dr;
        }

        let mut bar_e = vec![0.0; comp.num_cuts];
        let mut bar_c = vec![0.0; comp.num_cuts];
        for e_u in &u_ens {
            match &e_u.state {
                StepStateF64::Obs { y, pi } => {
                    for hu in 0..n_hu {
                        let w = e_u.w * pi[hu];
                        if w <= 1e-15 {
                            continue;
                        }
                        let su = y * n_hu + hu;
                        for ci in 0..comp.num_cuts {
                            bar_e[ci] += w * comp.phi_e[ci][su];
                        }
                    }
                }
                StepStateF64::Masked { q_yh } => {
                    for ym in 0..tpm_u.c {
                        for hu in 0..n_hu {
                            let su = ym * n_hu + hu;
                            let w = e_u.w * q_yh[su];
                            if w <= 1e-15 {
                                continue;
                            }
                            for ci in 0..comp.num_cuts {
                                bar_e[ci] += w * comp.phi_e[ci][su];
                            }
                        }
                    }
                }
            }
            for hun in 0..n_hu {
                let w = e_u.w * e_u.pi_next_marg[hun];
                if w <= 1e-15 {
                    continue;
                }
                let sun = e_u.y_next * n_hu + hun;
                for ci in 0..comp.num_cuts {
                    bar_c[ci] += w * comp.phi_c[ci][sun];
                }
            }
        }

        let denom_read_scale = (k as f64).min(b_y).max(1e-12);
        let mut cal_vec = vec![0.0; comp.num_cuts];
        for ci in 0..comp.num_cuts {
            let (a_sub, cut_type) = comp.cut_meta[ci];
            let size_a = a_sub.count_ones() as f64;
            let c_a2b = (size_a.min(b_y) / denom_read_scale) * d_u;
            let mut c_b2a = 0.0;
            for loc_i in 0..k {
                if ((a_sub >> loc_i) & 1) == 1 {
                    c_b2a += s_sw[loc_i];
                }
            }
            cal_vec[ci] = match cut_type {
                0 => c_a2b,
                1 => c_b2a,
                _ => c_a2b + c_b2a,
            };
        }

        let any_dead = s_sw.iter().any(|&v| v <= 1e-12);
        let mut best_ci = 0usize;
        let mut best_use_e = true;
        let mut best_floor = 0.0;
        let dead = d_u <= 1e-12 || any_dead;
        if dead {
            eta_u[u_idx] = 0.0;
        } else {
            let mut min_ratio = f64::INFINITY;
            for ci in 0..comp.num_cuts {
                let fl = cal_floor.map_or(0.0, |f| f[u_idx][ci]);
                let cal = cal_vec[ci].max(fl);
                let use_e = bar_e[ci] <= bar_c[ci];
                let phi_cut = if use_e { bar_e[ci] } else { bar_c[ci] };
                let ratio = if cal > 1e-12 { phi_cut / cal } else { 0.0 };
                if ratio < min_ratio {
                    min_ratio = ratio;
                    best_ci = ci;
                    best_use_e = use_e;
                    best_floor = fl;
                }
            }
            eta_u[u_idx] = min_ratio.clamp(0.0, 1.0);
        }

        let (a_sub, cut_type) = comp.cut_meta[best_ci];
        raw_traces.push(ComplexDanskinTrace {
            u_mask: comp.u_mask,
            a_sub,
            cut_type,
            use_phi_e: best_use_e,
            cal_floor_val: best_floor,
            se_star: comp.se_star.clone(),
            sc_star: comp.sc_star.clone(),
            dead,
        });
        cal_by_complex.push(cal_vec);
    }

    // Exclusion par pas + compression des seuls complexes gagnants pour le rejeu Tape
    let mut score_num = 0.0;
    let mut raw_gain_sum = 0.0;
    let mut u_remap: Vec<Option<usize>> = vec![None; num_u];
    let mut active_complexes: Vec<ComplexDanskinTrace> = Vec::new();
    let mut win_u_by_step: Vec<Option<usize>> = vec![None; n_steps];

    for (e_idx, e) in full_ens.iter().enumerate() {
        let mut best_v = 0.0f64;
        let mut best_u: Option<usize> = None;
        for u_idx in 0..num_u {
            let v = delta_read[u_idx][e_idx] * eta_u[u_idx];
            if v > best_v + 1e-15 {
                best_v = v;
                best_u = Some(u_idx);
            }
        }
        if let Some(uid) = best_u {
            let compact_id = match u_remap[uid] {
                Some(cid) => cid,
                None => {
                    let cid = active_complexes.len();
                    u_remap[uid] = Some(cid);
                    active_complexes.push(raw_traces[uid].clone());
                    cid
                }
            };
            win_u_by_step[e_idx] = Some(compact_id);
        }
        let loss = (-delta_abd[e_idx]).max(0.0);
        score_num += e.w * (best_v - loss);
        raw_gain_sum += e.w * delta_abd[e_idx];
    }

    let eta_max = eta_u.iter().copied().fold(0.0f64, f64::max);
    ModeEvalF64 {
        score: (score_num * valid_f) / denom_bits,
        g_abd: (raw_gain_sum * valid_f) / denom_bits,
        eta_max,
        cal_by_complex,
        trace: ModeDanskinTrace {
            kind,
            scale_k,
            delta_bh,
            denom_bits,
            win_u_by_step,
            active_complexes,
        },
    }
}

// ============================================================================
// REJEU EXACT PAR THEOREME DE L'ENVELOPPE (DANSKIN) SUR Tape
// ============================================================================
fn replay_window_on_tape(
    tape: &mut Tape,
    cause: &SculptedCauseVar,
    win: &CausalWindow,
    wseq: &WindowSeq,
    trace: &ModeDanskinTrace,
    dep_depth: usize,
) -> Var {
    let zero = tape.constant(0.0);
    if wseq.valid_trans_count == 0 {
        return zero;
    }

    let full_tpm = build_window_tpm_var(tape, cause, win, trace.scale_k, trace.delta_bh);
    let full_ens = build_ensemble_var(tape, &full_tpm, wseq, trace.kind, dep_depth);
    let n_steps = full_ens.len();
    if n_steps == 0 {
        return zero;
    }

    let valid_f = wseq.valid_trans_count as f64;
    let l_trans_f = valid_f.max(1.0);
    let b_y = (full_tpm.c.max(2) as f64).log2();

    let mut p_full = Vec::with_capacity(n_steps);
    let mut delta_abd = Vec::with_capacity(n_steps);
    for e in &full_ens {
        let pf = predictive_prob_var(tape, &full_tpm, e);
        let l_pf = tape.log2_safe(pf);
        let l_ref = log2_safe_f64(e.p_bi_ref);
        let da = tape.add_const(l_pf, -l_ref);
        p_full.push(pf);
        delta_abd.push(da);
    }

    // Rejeu uniquement des complexes ayant gagné au moins un pas + leur coupure minimale theta*
    let num_act = trace.active_complexes.len();
    let mut delta_read_act = vec![vec![zero; n_steps]; num_act];
    let mut eta_act = vec![zero; num_act];
    let one = tape.constant(1.0);

    for (cid, ct) in trace.active_complexes.iter().enumerate() {
        if ct.dead {
            continue;
        }
        let tpm_u = build_autonomous_tpm_var(tape, &full_tpm, ct.u_mask);
        let k = tpm_u.m_h;
        let n_hu = tpm_u.n_h;
        let c = tpm_u.c;
        let n_u = c * n_hu;
        let inv_hu = 1.0 / n_hu as f64;
        let u_ens = build_ensemble_var(tape, &tpm_u, wseq, trace.kind, dep_depth);

        // 1. s_sw(h_i) sur Tape
        let mut pi_bar = vec![zero; k];
        let mut jsd_sum = vec![zero; k];
        for e in &u_ens {
            for loc_i in 0..k {
                let mut p_cur = zero;
                let mut p_nxt = zero;
                for hu in 0..n_hu {
                    if ((hu >> loc_i) & 1) == 1 {
                        p_cur = tape.add(p_cur, e.pi_marg[hu]);
                        p_nxt = tape.add(p_nxt, e.pi_next_marg[hu]);
                    }
                }
                let wc = tape.scale(p_cur, e.w);
                pi_bar[loc_i] = tape.add(pi_bar[loc_i], wc);
                let jsd = tape.jsd_bernoulli(p_nxt, p_cur);
                let wj = tape.scale(jsd, e.w);
                jsd_sum[loc_i] = tape.add(jsd_sum[loc_i], wj);
            }
        }
        let mut s_sw = Vec::with_capacity(k);
        for loc_i in 0..k {
            let h_b = tape.entropy2(pi_bar[loc_i]);
            let h_s = tape.scale(h_b, 1.0 / l_trans_f);
            s_sw.push(tape.add(h_s, jsd_sum[loc_i]));
        }

        // 2. Delta_read^auto(e; U) et D(U) sur Tape
        let mut d_u = zero;
        for (e_idx, e_u) in u_ens.iter().enumerate() {
            let pf = p_full[e_idx];
            if tape.val(pf) <= e_u.p_bi_ref + 1e-15 {
                continue;
            }
            let p_auto = predictive_prob_var(tape, &tpm_u, e_u);
            let p_eff = tape.min2(pf, p_auto);
            if tape.val(p_eff) <= e_u.p_bi_ref + 1e-15 {
                continue;
            }
            let p_cut = cut_prob_var(tape, &tpm_u, e_u);
            let p_bi_v = tape.constant(e_u.p_bi_ref);
            let denom = tape.max2(p_cut, p_bi_v);
            let l_num = tape.log2_safe(p_eff);
            let l_den = tape.log2_safe(denom);
            let diff = tape.sub(l_num, l_den);
            let dr = tape.relu(diff);
            delta_read_act[cid][e_idx] = dr;
            let wdr = tape.scale(dr, e_u.w);
            d_u = tape.add(d_u, wdr);
        }

        // 3. Rejeu de la SEULE coupure minimale (a_sub, cut_type) dans la direction (use_phi_e)
        let a_sub = ct.a_sub;
        let b_h_sub = (n_hu - 1) ^ a_sub;
        let size_a = a_sub.count_ones() as usize;
        let size_bh = b_h_sub.count_ones() as usize;
        let scale_a = 1.0 / (1usize << size_a) as f64;
        let scale_b = 1.0 / (c * (1usize << size_bh)) as f64;
        let cut_b = ct.cut_type == 0 || ct.cut_type == 2;
        let cut_a = ct.cut_type == 1 || ct.cut_type == 2;

        // Coupure A -/-> B (avec plancher p_bi sur Y) si cut_b
        let mut cut_a2b_y = vec![vec![zero; c]; n_u];
        let mut cut_a2b_h = vec![vec![zero; k]; n_u];
        if cut_b {
            for y in 0..c {
                for hu in 0..n_hu {
                    let su = y * n_hu + hu;
                    let hb = hu & b_h_sub;
                    let mut sub = a_sub;
                    loop {
                        let st = y * n_hu + (sub | hb);
                        for yn in 0..c {
                            let t = tape.scale(tpm_u.p_y[st][yn], scale_a);
                            cut_a2b_y[su][yn] = tape.add(cut_a2b_y[su][yn], t);
                        }
                        for loc_i in 0..k {
                            if ((b_h_sub >> loc_i) & 1) == 1 {
                                let t = tape.scale(tpm_u.p_h1[st][loc_i], scale_a);
                                cut_a2b_h[su][loc_i] = tape.add(cut_a2b_h[su][loc_i], t);
                            }
                        }
                        if sub == 0 {
                            break;
                        }
                        sub = (sub - 1) & a_sub;
                    }
                    for yn in 0..c {
                        let pb = tape.constant(wseq.p_bi[y][yn]);
                        cut_a2b_y[su][yn] = tape.max2(cut_a2b_y[su][yn], pb);
                    }
                }
            }
        }

        // Coupure B -/-> A si cut_a
        let mut cut_b2a_h = vec![vec![zero; k]; n_hu];
        if cut_a {
            let mut sub_a = a_sub;
            loop {
                for yt in 0..c {
                    let mut sub_b = b_h_sub;
                    loop {
                        let st = yt * n_hu + (sub_a | sub_b);
                        for loc_i in 0..k {
                            if ((a_sub >> loc_i) & 1) == 1 {
                                let t = tape.scale(tpm_u.p_h1[st][loc_i], scale_b);
                                cut_b2a_h[sub_a][loc_i] = tape.add(cut_b2a_h[sub_a][loc_i], t);
                            }
                        }
                        if sub_b == 0 {
                            break;
                        }
                        sub_b = (sub_b - 1) & b_h_sub;
                    }
                }
                if sub_a == 0 {
                    break;
                }
                sub_a = (sub_a - 1) & a_sub;
            }
        }

        let phi_cut = if ct.use_phi_e {
            let mut phi_e_s = vec![zero; n_u];
            for su in 0..n_u {
                let hu_cur = su % n_hu;
                let ha_cur = hu_cur & a_sub;
                let sun = ct.se_star[su];
                let yn = sun / n_hu;
                let hun = sun % n_hu;
                let p_intact = tape.mul(tpm_u.p_y[su][yn], tpm_u.p_h_dist[su][hun]);
                if tape.val(p_intact) <= 1e-15 {
                    continue;
                }
                let mut p_cut = if cut_b {
                    cut_a2b_y[su][yn]
                } else {
                    tpm_u.p_y[su][yn]
                };
                for loc_i in 0..k {
                    let in_a = ((a_sub >> loc_i) & 1) == 1;
                    let p1 = if in_a && cut_a {
                        cut_b2a_h[ha_cur][loc_i]
                    } else if !in_a && cut_b {
                        cut_a2b_h[su][loc_i]
                    } else {
                        tpm_u.p_h1[su][loc_i]
                    };
                    let fac = if ((hun >> loc_i) & 1) == 1 {
                        p1
                    } else {
                        tape.sub(one, p1)
                    };
                    p_cut = tape.mul(p_cut, fac);
                }
                let l_num = tape.log2_safe(p_intact);
                let l_den = tape.log2_safe(p_cut);
                let diff = tape.sub(l_num, l_den);
                let pos_diff = tape.relu(diff);
                phi_e_s[su] = tape.mul(p_intact, pos_diff);
            }
            let mut bar_e = zero;
            for e_u in &u_ens {
                match &e_u.state {
                    StepStateVar::Obs { y, pi } => {
                        for hu in 0..n_hu {
                            let su = y * n_hu + hu;
                            let wv = tape.scale(pi[hu], e_u.w);
                            let t = tape.mul(wv, phi_e_s[su]);
                            bar_e = tape.add(bar_e, t);
                        }
                    }
                    StepStateVar::Masked { q_yh } => {
                        for ym in 0..c {
                            for hu in 0..n_hu {
                                let su = ym * n_hu + hu;
                                let wv = tape.scale(q_yh[su], e_u.w);
                                let t = tape.mul(wv, phi_e_s[su]);
                                bar_e = tape.add(bar_e, t);
                            }
                        }
                    }
                }
            }
            bar_e
        } else {
            // Direction cause (avec protection continue par déficit de surface sur col_sum_den)
            let mut deficit = vec![vec![zero; c]; c];
            for yp in 0..c {
                for yc in 0..c {
                    let mut p_bar = zero;
                    for hu in 0..n_hu {
                        let t = tape.scale(tpm_u.p_y[yp * n_hu + hu][yc], inv_hu);
                        p_bar = tape.add(p_bar, t);
                    }
                    let pb = tape.constant(wseq.p_bi[yp][yc]);
                    let d = tape.sub(pb, p_bar);
                    deficit[yp][yc] = tape.relu(d);
                }
            }

            let mut phi_c_s = vec![zero; n_u];
            for su in 0..n_u {
                let y_cur = su / n_hu;
                let hu_cur = su % n_hu;
                let sp = ct.sc_star[su];
                let hp = sp % n_hu;
                let ha_p = hp & a_sub;

                let fwd_sc = tape.mul(tpm_u.p_y[sp][y_cur], tpm_u.p_h_dist[sp][hu_cur]);
                if tape.val(fwd_sc) <= 1e-15 {
                    continue;
                }
                let mut col_sum_den = tape.constant(1e-30);
                for st in 0..n_u {
                    let yt = st / n_hu;
                    let py_den = tape.add(tpm_u.p_y[st][y_cur], deficit[yt][y_cur]);
                    let term = tape.mul(py_den, tpm_u.p_h_dist[st][hu_cur]);
                    col_sum_den = tape.add(col_sum_den, term);
                }
                let pc_star = tape.div(fwd_sc, col_sum_den);

                let mut p_cut = if cut_b {
                    cut_a2b_y[sp][y_cur]
                } else {
                    tpm_u.p_y[sp][y_cur]
                };
                for loc_i in 0..k {
                    let in_a = ((a_sub >> loc_i) & 1) == 1;
                    let p1 = if in_a && cut_a {
                        cut_b2a_h[ha_p][loc_i]
                    } else if !in_a && cut_b {
                        cut_a2b_h[sp][loc_i]
                    } else {
                        tpm_u.p_h1[sp][loc_i]
                    };
                    let fac = if ((hu_cur >> loc_i) & 1) == 1 {
                        p1
                    } else {
                        tape.sub(one, p1)
                    };
                    p_cut = tape.mul(p_cut, fac);
                }
                let l_num = tape.log2_safe(fwd_sc);
                let l_den = tape.log2_safe(p_cut);
                let diff = tape.sub(l_num, l_den);
                let pos_diff = tape.relu(diff);
                phi_c_s[su] = tape.mul(pc_star, pos_diff);
            }

            let mut bar_c = zero;
            for e_u in &u_ens {
                for hun in 0..n_hu {
                    let sun = e_u.y_next * n_hu + hun;
                    let wv = tape.scale(e_u.pi_next_marg[hun], e_u.w);
                    let t = tape.mul(wv, phi_c_s[sun]);
                    bar_c = tape.add(bar_c, t);
                }
            }
            bar_c
        };

        // 4. Calibration de la coupure minimale + plancher T_ref
        let denom_read_scale = (k as f64).min(b_y).max(1e-12);
        let c_a2b = tape.scale(d_u, (size_a as f64).min(b_y) / denom_read_scale);
        let mut c_b2a = zero;
        for loc_i in 0..k {
            if ((a_sub >> loc_i) & 1) == 1 {
                c_b2a = tape.add(c_b2a, s_sw[loc_i]);
            }
        }
        let cal_raw = match ct.cut_type {
            0 => c_a2b,
            1 => c_b2a,
            _ => tape.add(c_a2b, c_b2a),
        };
        let fl_v = tape.constant(ct.cal_floor_val);
        let cal = tape.max2(cal_raw, fl_v);
        if tape.val(cal) > 1e-12 {
            let ratio = tape.div(phi_cut, cal);
            eta_act[cid] = tape.clamp(ratio, 0.0, 1.0);
        }
    }

    // 5. Exclusion par pas + perte intégrale sous le bigramme
    let mut score_num = zero;
    for (e_idx, e) in full_ens.iter().enumerate() {
        let best_u = match trace.win_u_by_step[e_idx] {
            Some(cid) => tape.mul(delta_read_act[cid][e_idx], eta_act[cid]),
            None => zero,
        };
        let neg_da = tape.neg(delta_abd[e_idx]);
        let loss = tape.relu(neg_da);
        let net = tape.sub(best_u, loss);
        let wn = tape.scale(net, e.w);
        score_num = tape.add(score_num, wn);
    }

    tape.scale(score_num, valid_f / trace.denom_bits)
}

// ============================================================================
// INTERFACES PUBLIQUES : EVALUATION f64 ET DIFFERENTIABLE (MULTI-FENETRES)
// ============================================================================
#[derive(Clone, Debug)]
pub struct PhiSharpReport {
    pub phi_sharp: f64,
    pub weakest_window_score: f64,
    pub weakest_window_idx: usize,
    pub window_scores: Vec<f64>,
    pub s_id_avg: f64,
    pub s_dep_avg: f64,
    pub s_abs_avg: f64,
    pub s_ref_avg: f64,
    pub g_abd_avg: f64,
    pub eta_max_avg: f64,
    pub num_windows: usize,
}

struct WindowFullEval {
    window: CausalWindow,
    wseq: WindowSeq,
    phi_sharp: f64,
    s_id: f64,
    s_dep: f64,
    s_abs: f64,
    s_ref: f64,
    g_abd_id: f64,
    eta_max_id: f64,
    worst_trace: ModeDanskinTrace,
}

fn eval_single_window_f64(
    cause: &SculptedCauseF64,
    win: CausalWindow,
    cfg: &ModelConfig,
    eval_start_unit: usize,
) -> WindowFullEval {
    let wseq = build_window_seq(&cause.unit_seq, &win, eval_start_unit);
    let full_tpm = build_window_tpm_f64(cause, &win, 1.0, 0.0);
    let complexes = precompute_autonomous_complexes_f64(&full_tpm, &wseq);

    let ev_id = eval_mode_f64(
        &full_tpm,
        &wseq,
        &complexes,
        EnsKind::Id,
        1.0,
        0.0,
        cfg.dep_depth,
        None,
    );
    let ev_dep = eval_mode_f64(
        &full_tpm,
        &wseq,
        &complexes,
        EnsKind::Dep,
        1.0,
        0.0,
        cfg.dep_depth,
        None,
    );
    let ev_abs = eval_mode_f64(
        &full_tpm,
        &wseq,
        &complexes,
        EnsKind::Abs,
        1.0,
        0.0,
        cfg.dep_depth,
        None,
    );

    let tpm_ref_p = build_window_tpm_f64(cause, &win, 1.0 - EPS_REF, DELTA_REF);
    let comp_ref_p = precompute_autonomous_complexes_f64(&tpm_ref_p, &wseq);
    let ev_ref_p = eval_mode_f64(
        &tpm_ref_p,
        &wseq,
        &comp_ref_p,
        EnsKind::Id,
        1.0 - EPS_REF,
        DELTA_REF,
        cfg.dep_depth,
        Some(&ev_id.cal_by_complex),
    );

    let tpm_ref_n = build_window_tpm_f64(cause, &win, 1.0 - EPS_REF, -DELTA_REF);
    let comp_ref_n = precompute_autonomous_complexes_f64(&tpm_ref_n, &wseq);
    let ev_ref_n = eval_mode_f64(
        &tpm_ref_n,
        &wseq,
        &comp_ref_n,
        EnsKind::Id,
        1.0 - EPS_REF,
        -DELTA_REF,
        cfg.dep_depth,
        Some(&ev_id.cal_by_complex),
    );

    let (s_ref, ref_kind, ref_trace) = if ev_ref_p.score <= ev_ref_n.score {
        (ev_ref_p.score, RegimeKind::RefPos, ev_ref_p.trace)
    } else {
        (ev_ref_n.score, RegimeKind::RefNeg, ev_ref_n.trace)
    };

    let mut worst_sc = ev_id.score;
    let mut worst_kind = RegimeKind::Id;
    if ev_dep.score < worst_sc {
        worst_sc = ev_dep.score;
        worst_kind = RegimeKind::Dep;
    }
    if ev_abs.score < worst_sc {
        worst_sc = ev_abs.score;
        worst_kind = RegimeKind::Abs;
    }
    if s_ref < worst_sc {
        worst_sc = s_ref;
        worst_kind = ref_kind;
    }

    let worst_trace = match worst_kind {
        RegimeKind::Id => ev_id.trace,
        RegimeKind::Dep => ev_dep.trace,
        RegimeKind::Abs => ev_abs.trace,
        RegimeKind::RefPos | RegimeKind::RefNeg => ref_trace,
    };

    WindowFullEval {
        window: win,
        wseq,
        phi_sharp: worst_sc,
        s_id: ev_id.score,
        s_dep: ev_dep.score,
        s_abs: ev_abs.score,
        s_ref,
        g_abd_id: ev_id.g_abd,
        eta_max_id: ev_id.eta_max,
        worst_trace,
    }
}

fn summarize_windows(evals: &[WindowFullEval]) -> PhiSharpReport {
    if evals.is_empty() {
        return PhiSharpReport {
            phi_sharp: 0.0,
            weakest_window_score: 0.0,
            weakest_window_idx: 0,
            window_scores: Vec::new(),
            s_id_avg: 0.0,
            s_dep_avg: 0.0,
            s_abs_avg: 0.0,
            s_ref_avg: 0.0,
            g_abd_avg: 0.0,
            eta_max_avg: 0.0,
            num_windows: 0,
        };
    }
    let nw = evals.len() as f64;
    let mut sum_phi = 0.0;
    let mut sum_id = 0.0;
    let mut sum_dep = 0.0;
    let mut sum_abs = 0.0;
    let mut sum_ref = 0.0;
    let mut sum_g = 0.0;
    let mut sum_eta = 0.0;
    let mut weak_sc = f64::INFINITY;
    let mut weak_idx = 0usize;
    let mut window_scores = Vec::with_capacity(evals.len());

    for (idx, ev) in evals.iter().enumerate() {
        sum_phi += ev.phi_sharp;
        sum_id += ev.s_id;
        sum_dep += ev.s_dep;
        sum_abs += ev.s_abs;
        sum_ref += ev.s_ref;
        sum_g += ev.g_abd_id;
        sum_eta += ev.eta_max_id;
        window_scores.push(ev.phi_sharp);
        if ev.phi_sharp < weak_sc {
            weak_sc = ev.phi_sharp;
            weak_idx = idx;
        }
    }

    PhiSharpReport {
        phi_sharp: sum_phi / nw,
        weakest_window_score: weak_sc,
        weakest_window_idx: weak_idx,
        window_scores,
        s_id_avg: sum_id / nw,
        s_dep_avg: sum_dep / nw,
        s_abs_avg: sum_abs / nw,
        s_ref_avg: sum_ref / nw,
        g_abd_avg: sum_g / nw,
        eta_max_avg: sum_eta / nw,
        num_windows: evals.len(),
    }
}

/// Évaluation exacte f64 (utilisée pour évaluation post-hoc et baselines de Projection).
pub fn eval_phi_sharp_f64(
    cause: &SculptedCauseF64,
    cfg: &ModelConfig,
    eval_start_unit: usize,
) -> PhiSharpReport {
    let windows = build_causal_windows(cause, cfg, eval_start_unit);
    let evals: Vec<WindowFullEval> = windows
        .into_iter()
        .map(|w| eval_single_window_f64(cause, w, cfg, eval_start_unit))
        .collect();
    summarize_windows(&evals)
}

/// Évaluation différentiable exacte (rejeu Danskin sur `Tape`) retournant à la fois
/// la moyenne multi-fenêtres `phi_sharp_var` et le score de la fenêtre la plus faible
/// `weakest_win_var` (utilisé par Projection pour la fermeture de la boucle ouverte).
pub fn eval_phi_sharp_differentiable(
    tape: &mut Tape,
    cause: &SculptedCauseVar,
    cfg: &ModelConfig,
    eval_start_unit: usize,
) -> (Var, Var, PhiSharpReport) {
    let cause_f64 = cause.to_f64(tape);
    let windows = build_causal_windows(&cause_f64, cfg, eval_start_unit);
    let evals: Vec<WindowFullEval> = windows
        .into_iter()
        .map(|w| eval_single_window_f64(&cause_f64, w, cfg, eval_start_unit))
        .collect();
    let report = summarize_windows(&evals);

    if evals.is_empty() {
        let z = tape.constant(0.0);
        return (z, z, report);
    }

    let mut win_vars = Vec::with_capacity(evals.len());
    for ev in &evals {
        let v = replay_window_on_tape(
            tape,
            cause,
            &ev.window,
            &ev.wseq,
            &ev.worst_trace,
            cfg.dep_depth,
        );
        win_vars.push(v);
    }

    let sum_v = tape.sum(&win_vars);
    let avg_v = tape.scale(sum_v, 1.0 / evals.len() as f64);
    let weak_v = win_vars[report.weakest_window_idx];
    (avg_v, weak_v, report)
}
