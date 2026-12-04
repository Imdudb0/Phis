use std::collections::HashMap;

// ============================================================================
// CONSTANTES GLOBALES (ZERO MDL, ZERO SEUIL MAGIQUE, ZERO PLANCHER 0.05)
// ============================================================================
const W_MAX_L1: f64 = 12.0;  // Budget L1 entrant par nœud cible
const DEP_DEPTH: usize = 5;  // Profondeur fixe O(L*D) pour T_dep et T_abs
const EPS_REF: f64 = 0.25;   // Atténuation des poids sous T_ref
const DELTA_REF: f64 = 0.30; // Décalage antagoniste des biais latents sous T_ref
const EPS: f64 = 1e-15;

// ============================================================================
// OUTILS MATHEMATIQUES EXACTS
// ============================================================================
#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn log2_safe(x: f64) -> f64 {
    x.max(1e-300).log2()
}

#[inline]
fn entropy2(p: f64) -> f64 {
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
fn jsd_bernoulli(p: f64, q: f64) -> f64 {
    let m = 0.5 * (p + q);
    (entropy2(m) - 0.5 * (entropy2(p) + entropy2(q))).max(0.0)
}

#[inline]
fn intrinsic_info(selectivity: f64, fwd_prob: f64, fwd_unc: f64) -> f64 {
    if selectivity <= EPS || fwd_prob <= EPS {
        0.0
    } else {
        selectivity * (fwd_prob / fwd_unc.max(1e-300)).log2()
    }
}

#[inline]
fn id_pos_fwd(selectivity: f64, fwd_intact: f64, fwd_cut: f64) -> f64 {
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

fn softmax(logits: &[f64], out: &mut [f64]) {
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        if x > m {
            m = x;
        }
    }
    let mut sum = 0.0;
    for (i, &x) in logits.iter().enumerate() {
        let e = (x - m).exp();
        out[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-300);
    for v in out.iter_mut() {
        *v *= inv;
    }
}

// ============================================================================
// ENCODAGE INVARIANT A L'ALPHABET (EGALITE + ORDRE) & ALPHABET AUTO-SPECIFIE
// ============================================================================
#[derive(Clone)]
struct SeqData {
    y: Vec<usize>,
    c: usize,
    class_to_byte: Vec<u8>,
    byte_to_class: HashMap<u8, usize>,
    l0: f64,
    l_bi: f64,
    p_bi: Vec<Vec<f64>>,
    p_bi_2step: Vec<Vec<f64>>,
}

fn compute_seq_stats(
    y: Vec<usize>,
    c: usize,
    class_to_byte: Vec<u8>,
    byte_to_class: HashMap<u8, usize>,
) -> SeqData {
    let n_trans = y.len().saturating_sub(1);
    let mut uni_cnt = vec![0usize; c];
    if n_trans > 0 {
        for &yt in &y[1..] {
            uni_cnt[yt] += 1;
        }
    }
    let mut l0 = 0.0;
    if n_trans > 0 {
        for &cnt in &uni_cnt {
            if cnt > 0 {
                let p = cnt as f64 / n_trans as f64;
                l0 += p * p.log2();
            }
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
        } else if c > 0 {
            for j in 0..c {
                p_bi[i][j] = 1.0 / c as f64;
            }
        }
    }
    let mut l_bi = 0.0;
    if n_trans > 0 {
        for t in 0..n_trans {
            l_bi += log2_safe(p_bi[y[t]][y[t + 1]]);
        }
        l_bi /= n_trans as f64;
    }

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
        byte_to_class,
        l0,
        l_bi,
        p_bi,
        p_bi_2step,
    }
}

fn build_seq_data(eff: &[u8]) -> SeqData {
    let mut byte_to_class: HashMap<u8, usize> = HashMap::new();
    let mut class_to_byte: Vec<u8> = Vec::new();
    let mut y = Vec::with_capacity(eff.len());
    for &b in eff {
        let id = *byte_to_class.entry(b).or_insert_with(|| {
            let cur = class_to_byte.len();
            class_to_byte.push(b);
            cur
        });
        y.push(id);
    }
    let c = class_to_byte.len();
    compute_seq_stats(y, c, class_to_byte, byte_to_class)
}

/// Encode une séquence candidate Y dans l'alphabet auto-spécifié de E (mêmes indices de classes)
fn build_seq_data_in_vocab(cand: &[u8], ref_seq: &SeqData) -> Option<SeqData> {
    let mut y = Vec::with_capacity(cand.len());
    for &b in cand {
        let &id = ref_seq.byte_to_class.get(&b)?;
        y.push(id);
    }
    Some(compute_seq_stats(
        y,
        ref_seq.c,
        ref_seq.class_to_byte.clone(),
        ref_seq.byte_to_class.clone(),
    ))
}

fn encode_in_vocab(cand: &[u8], ref_seq: &SeqData) -> Option<Vec<usize>> {
    let mut out = Vec::with_capacity(cand.len());
    for &b in cand {
        out.push(*ref_seq.byte_to_class.get(&b)?);
    }
    Some(out)
}

fn decode_classes(classes: &[usize], ref_seq: &SeqData) -> Vec<u8> {
    classes.iter().map(|&c| ref_seq.class_to_byte[c]).collect()
}

// ============================================================================
// MODELE DYNAMIQUE ASYMETRIQUE (TPM FACTORISEE UNIQUE)
// ============================================================================
#[derive(Clone)]
struct DynModel {
    c: usize,
    m_h: usize,
    k_yy: Vec<Vec<f64>>, // [c_next][c_prev]
    k_yh: Vec<Vec<f64>>, // [c_next][h_idx]
    b_y: Vec<f64>,       // [c_next]
    k_hy: Vec<Vec<f64>>, // [h_idx][c_prev]
    k_hh: Vec<Vec<f64>>, // [h_dst][h_src]
    b_h: Vec<f64>,       // [h_idx]
}

impl DynModel {
    fn zeros(c: usize, m_h: usize) -> Self {
        Self {
            c,
            m_h,
            k_yy: vec![vec![0.0; c]; c],
            k_yh: vec![vec![0.0; m_h]; c],
            b_y: vec![0.0; c],
            k_hy: vec![vec![0.0; c]; m_h],
            k_hh: vec![vec![0.0; m_h]; m_h],
            b_h: vec![0.0; m_h],
        }
    }

    fn n_h(&self) -> usize {
        1usize << self.m_h
    }

    fn project_budget_l1(&mut self, w_max: f64) {
        for r in 0..self.c {
            self.b_y[r] = self.b_y[r].clamp(-w_max, w_max);
            for col in 0..self.c {
                self.k_yy[r][col] = self.k_yy[r][col].clamp(-w_max, w_max);
            }
            let sum_yh: f64 = self.k_yh[r].iter().map(|x| x.abs()).sum();
            if sum_yh > w_max {
                let sc = w_max / sum_yh;
                for v in &mut self.k_yh[r] {
                    *v *= sc;
                }
            }
        }
        for i in 0..self.m_h {
            self.b_h[i] = self.b_h[i].clamp(-w_max, w_max);
            let sum_hh: f64 = self.k_hh[i].iter().map(|x| x.abs()).sum();
            let max_hy: f64 = self.k_hy[i].iter().map(|x| x.abs()).fold(0.0, f64::max);
            let total = sum_hh + max_hy;
            if total > w_max {
                let sc = w_max / total;
                for v in &mut self.k_hh[i] {
                    *v *= sc;
                }
                for v in &mut self.k_hy[i] {
                    *v *= sc;
                }
            }
        }
    }

    fn perturbed_ref(&self, sign: f64) -> Self {
        let mut out = self.clone();
        let sc = 1.0 - EPS_REF;
        for r in 0..out.c {
            for col in 0..out.c {
                out.k_yy[r][col] *= sc;
            }
            for j in 0..out.m_h {
                out.k_yh[r][j] *= sc;
            }
        }
        for i in 0..out.m_h {
            out.b_h[i] += sign * DELTA_REF;
            for col in 0..out.c {
                out.k_hy[i][col] *= sc;
            }
            for j in 0..out.m_h {
                out.k_hh[i][j] *= sc;
            }
        }
        out
    }

    fn set_bigram_surface(&mut self, seq: &SeqData, strength: f64) {
        let floor = 1e-5f64;
        for prev in 0..self.c {
            let mut sum = 0.0;
            let mut probs = vec![0.0; self.c];
            for next in 0..self.c {
                probs[next] = seq.p_bi[prev][next].max(floor);
                sum += probs[next];
            }
            for p in &mut probs {
                *p /= sum;
            }
            let mean_log: f64 = probs.iter().map(|p| p.ln()).sum::<f64>() / self.c as f64;
            for next in 0..self.c {
                let l = (probs[next].ln() - mean_log).clamp(-strength, strength);
                self.k_yy[next][prev] = l;
            }
        }
    }

    fn build_tpm(&self) -> FullTpm {
        let c = self.c;
        let m_h = self.m_h;
        let n_h = self.n_h();
        let n_s = c * n_h;
        let mut p_y = vec![vec![0.0; c]; n_s];
        let mut p_h1 = vec![vec![0.0; m_h]; n_s];
        let mut p_h_dist = vec![vec![0.0; n_h]; n_s];
        let mut logits = vec![0.0; c];

        for y in 0..c {
            for h in 0..n_h {
                let s = y * n_h + h;
                for yn in 0..c {
                    let mut l = self.b_y[yn] + self.k_yy[yn][y];
                    for j in 0..m_h {
                        if ((h >> j) & 1) == 1 {
                            l += self.k_yh[yn][j];
                        }
                    }
                    logits[yn] = l;
                }
                softmax(&logits, &mut p_y[s]);

                for i in 0..m_h {
                    let mut l = self.b_h[i] + self.k_hy[i][y];
                    for j in 0..m_h {
                        if ((h >> j) & 1) == 1 {
                            l += self.k_hh[i][j];
                        }
                    }
                    p_h1[s][i] = sigmoid(l);
                }

                p_h_dist[s][0] = 1.0;
                for i in 0..m_h {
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
        FullTpm {
            c,
            m_h,
            n_h,
            p_y,
            p_h1,
            p_h_dist,
        }
    }
}

struct FullTpm {
    c: usize,
    m_h: usize,
    n_h: usize,
    p_y: Vec<Vec<f64>>,
    p_h1: Vec<Vec<f64>>,
    p_h_dist: Vec<Vec<f64>>,
}

fn build_autonomous_tpm(full: &FullTpm, u_mask: usize) -> FullTpm {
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

    FullTpm {
        c,
        m_h: k,
        n_h: n_hu,
        p_y,
        p_h1,
        p_h_dist,
    }
}

// ============================================================================
// ENSEMBLES DE TRAJECTOIRES (COMPLETS & INTERIEURS INVARIANTS AUX REPETITIONS)
// ============================================================================
#[derive(Clone, Copy)]
enum EnsKind {
    Id,
    Dep,
    Abs,
    IdInt,  // Intérieur (saute le rodage t < D-1 -> invariant à Y -> Y^k)
    DepInt, // Déplacement intérieur (t >= D-1, exactement D retards partout)
    AbsInt, // Masquage intérieur (tm >= D-1)
}

enum StepState {
    Obs { y: usize, pi: Vec<f64> },
    Masked { q_yh: Vec<f64> },
}

struct StepEntry {
    w: f64,
    state: StepState,
    y_next: usize,
    p_bi_ref: f64,
    pi_marg: Vec<f64>,
    pi_next_marg: Vec<f64>,
}

fn filter_step_obs(tpm: &FullTpm, y_cur: usize, y_next: usize, pi: &[f64]) -> Vec<f64> {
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

fn build_ensemble(tpm: &FullTpm, seq: &SeqData, kind: EnsKind) -> Vec<StepEntry> {
    let l = seq.y.len();
    if l < 2 {
        return Vec::new();
    }
    let n_trans = l - 1;
    let n_h = tpm.n_h;
    let c = tpm.c;
    let int_start = if n_trans > DEP_DEPTH { DEP_DEPTH - 1 } else { 0 };

    match kind {
        EnsKind::Id | EnsKind::IdInt => {
            let start = if matches!(kind, EnsKind::IdInt) { int_start } else { 0 };
            let count = (n_trans - start).max(1);
            let w = 1.0 / count as f64;
            let mut pi = vec![1.0 / n_h as f64; n_h];
            let mut out = Vec::with_capacity(count);
            for t in 0..n_trans {
                let pi_next = filter_step_obs(tpm, seq.y[t], seq.y[t + 1], &pi);
                if t >= start {
                    out.push(StepEntry {
                        w,
                        state: StepState::Obs {
                            y: seq.y[t],
                            pi: pi.clone(),
                        },
                        y_next: seq.y[t + 1],
                        p_bi_ref: seq.p_bi[seq.y[t]][seq.y[t + 1]],
                        pi_marg: pi,
                        pi_next_marg: pi_next.clone(),
                    });
                }
                pi = pi_next;
            }
            out
        }
        EnsKind::Dep | EnsKind::DepInt => {
            let start = if matches!(kind, EnsKind::DepInt) { int_start } else { 0 };
            let count_t = (n_trans - start).max(1);
            let mut out = Vec::with_capacity(count_t * DEP_DEPTH);
            for t0 in 0..n_trans {
                let mut pi = vec![1.0 / n_h as f64; n_h];
                let t_end = (t0 + DEP_DEPTH).min(n_trans);
                for t in t0..t_end {
                    let pi_next = filter_step_obs(tpm, seq.y[t], seq.y[t + 1], &pi);
                    if t >= start {
                        let denom_lags = (t + 1).min(DEP_DEPTH);
                        let w = 1.0 / ((count_t * denom_lags) as f64);
                        out.push(StepEntry {
                            w,
                            state: StepState::Obs {
                                y: seq.y[t],
                                pi: pi.clone(),
                            },
                            y_next: seq.y[t + 1],
                            p_bi_ref: seq.p_bi[seq.y[t]][seq.y[t + 1]],
                            pi_marg: pi,
                            pi_next_marg: pi_next.clone(),
                        });
                    }
                    pi = pi_next;
                }
            }
            out
        }
        EnsKind::Abs | EnsKind::AbsInt => {
            if l < 3 {
                return build_ensemble(tpm, seq, EnsKind::Id);
            }
            let start_m = if matches!(kind, EnsKind::AbsInt) && l > DEP_DEPTH + 2 {
                DEP_DEPTH - 1
            } else {
                1
            };
            let mut pi_id = vec![vec![0.0; n_h]; l];
            for h in 0..n_h {
                pi_id[0][h] = 1.0 / n_h as f64;
            }
            for t in 0..n_trans {
                pi_id[t + 1] = filter_step_obs(tpm, seq.y[t], seq.y[t + 1], &pi_id[t]);
            }

            let n_masks = (l - 1 - start_m).max(1);
            let mut out = Vec::with_capacity(n_masks * DEP_DEPTH);
            for tm in start_m..(l - 1) {
                let extra_steps = (n_trans - (tm + 1)).min(DEP_DEPTH - 1);
                let win_len = 1 + extra_steps;
                let w = 1.0 / ((n_masks * win_len) as f64);

                let pi_prev = &pi_id[tm - 1];
                let mut q_yh = vec![0.0; c * n_h];
                let mut pi_m = vec![0.0; n_h];
                for h in 0..n_h {
                    let s = seq.y[tm - 1] * n_h + h;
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
                        let pw = q_yh[s] * tpm.p_y[s][seq.y[tm + 1]];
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
                    for v in &mut pi_next {
                        *v = 1.0 / n_h as f64;
                    }
                }
                out.push(StepEntry {
                    w,
                    state: StepState::Masked { q_yh },
                    y_next: seq.y[tm + 1],
                    p_bi_ref: seq.p_bi_2step[seq.y[tm - 1]][seq.y[tm + 1]],
                    pi_marg: pi_m,
                    pi_next_marg: pi_next.clone(),
                });

                let mut pi = pi_next;
                for step in 0..extra_steps {
                    let t = tm + 1 + step;
                    let pi_n = filter_step_obs(tpm, seq.y[t], seq.y[t + 1], &pi);
                    out.push(StepEntry {
                        w,
                        state: StepState::Obs {
                            y: seq.y[t],
                            pi: pi.clone(),
                        },
                        y_next: seq.y[t + 1],
                        p_bi_ref: seq.p_bi[seq.y[t]][seq.y[t + 1]],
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
// IIT 4.0 RESIDUALISEE AUTONOME (PROTECTION CONTINUE PAR DEFICIT DE SURFACE)
// ============================================================================
struct AutonomousComplex {
    u_mask: usize,
    tpm: FullTpm,
    num_cuts: usize,
    cut_meta: Vec<(usize, usize)>,
    phi_e: Vec<Vec<f64>>,
    phi_c: Vec<Vec<f64>>,
}

fn precompute_autonomous_complexes(full: &FullTpm, seq: &SeqData) -> Vec<AutonomousComplex> {
    if full.m_h == 0 {
        return Vec::new();
    }
    let c = full.c;
    let mut complexes = Vec::with_capacity(full.n_h - 1);

    for u_mask in 1..full.n_h {
        let tpm_u = build_autonomous_tpm(full, u_mask);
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
                deficit[yp][yc] = (seq.p_bi[yp][yc] - p_bar).max(0.0);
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
                let ie = intrinsic_info(pe[su][sun], pe[su][sun], pe_unc[sun]);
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
                let ic = intrinsic_info(pc, pe[sp][su], unc_s_den);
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
                        if seq.p_bi[y][yn] > cut_a2b_y[su][yn] {
                            cut_a2b_y[su][yn] = seq.p_bi[y][yn];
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
                    phi_e[cut_idx][su] = id_pos_fwd(pe_star[su], pe_star[su], p_cut_e);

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
                    phi_c[cut_idx][su] = id_pos_fwd(pc_star[su], fwd_sc[su], p_cut_c);
                }
            }
        }

        complexes.push(AutonomousComplex {
            u_mask,
            tpm: tpm_u,
            num_cuts,
            cut_meta,
            phi_e,
            phi_c,
        });
    }
    complexes
}

fn predictive_prob_of_entry(tpm: &FullTpm, e: &StepEntry) -> f64 {
    let n_h = tpm.n_h;
    match &e.state {
        StepState::Obs { y, pi } => {
            let mut acc = 0.0;
            for h in 0..n_h {
                acc += pi[h] * tpm.p_y[y * n_h + h][e.y_next];
            }
            acc
        }
        StepState::Masked { q_yh } => {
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

fn cut_prob_of_entry(tpm_u: &FullTpm, e: &StepEntry) -> f64 {
    let n_h = tpm_u.n_h;
    let inv_h = 1.0 / n_h as f64;
    match &e.state {
        StepState::Obs { y, .. } => {
            let mut acc = 0.0;
            for h in 0..n_h {
                acc += tpm_u.p_y[y * n_h + h][e.y_next];
            }
            acc * inv_h
        }
        StepState::Masked { q_yh } => {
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

struct ModeEval {
    score: f64,
    g_abd: f64,
    eta_u: Vec<f64>,
    delta_read: Vec<Vec<f64>>,
    cal_by_complex: Vec<Vec<f64>>,
    final_pi: Vec<f64>,
}

fn eval_score_on_mode(
    full_tpm: &FullTpm,
    seq: &SeqData,
    complexes: &[AutonomousComplex],
    kind: EnsKind,
    cal_floor: Option<&[Vec<f64>]>,
) -> ModeEval {
    let full_ens = build_ensemble(full_tpm, seq, kind);
    let n_steps = full_ens.len();
    if n_steps == 0 {
        return ModeEval {
            score: 0.0,
            g_abd: 0.0,
            eta_u: vec![0.0; complexes.len()],
            delta_read: vec![Vec::new(); complexes.len()],
            cal_by_complex: Vec::new(),
            final_pi: vec![1.0 / full_tpm.n_h as f64; full_tpm.n_h],
        };
    }

    let l_trans = (seq.y.len() - 1) as f64;
    let b_y = (full_tpm.c as f64).log2();

    // Correctif denom_bi_ens : borne strictement S_abs <= 1.0 sur les pas masqués 2-pas
    let mut denom_bi_ens = 0.0;
    let mut p_full = vec![0.0; n_steps];
    let mut delta_abd = vec![0.0; n_steps];
    for (idx, e) in full_ens.iter().enumerate() {
        let pf = predictive_prob_of_entry(full_tpm, e);
        p_full[idx] = pf;
        let h_bi = -log2_safe(e.p_bi_ref);
        denom_bi_ens += e.w * h_bi;
        delta_abd[idx] = log2_safe(pf) - log2_safe(e.p_bi_ref);
    }
    let denom_bi = denom_bi_ens.max(1e-12);
    let final_pi = full_ens.last().unwrap().pi_next_marg.clone();

    if complexes.is_empty() {
        let mut s = 0.0;
        for (idx, e) in full_ens.iter().enumerate() {
            s -= e.w * (-delta_abd[idx]).max(0.0);
        }
        return ModeEval {
            score: s / denom_bi,
            g_abd: 0.0,
            eta_u: Vec::new(),
            delta_read: Vec::new(),
            cal_by_complex: Vec::new(),
            final_pi,
        };
    }

    let num_u = complexes.len();
    let mut delta_read = vec![vec![0.0; n_steps]; num_u];
    let mut eta_u = vec![0.0; num_u];
    let mut cal_by_complex = Vec::with_capacity(num_u);

    for (u_idx, comp) in complexes.iter().enumerate() {
        let tpm_u = &comp.tpm;
        let k = tpm_u.m_h;
        let n_hu = tpm_u.n_h;
        let u_ens = build_ensemble(tpm_u, seq, kind);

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
                jsd_sum[loc_i] += e.w * jsd_bernoulli(p_nxt, p_cur);
            }
        }
        let mut s_sw = vec![0.0; k];
        for loc_i in 0..k {
            s_sw[loc_i] = entropy2(pi_bar[loc_i]) / l_trans + jsd_sum[loc_i];
        }

        let mut d_u = 0.0;
        for (e_idx, e_u) in u_ens.iter().enumerate() {
            let pf = p_full[e_idx];
            if pf <= e_u.p_bi_ref + 1e-15 {
                continue;
            }
            let p_auto = predictive_prob_of_entry(tpm_u, e_u);
            let p_eff = pf.min(p_auto);
            if p_eff <= e_u.p_bi_ref + 1e-15 {
                continue;
            }
            let p_cut = cut_prob_of_entry(tpm_u, e_u);
            let denom = p_cut.max(e_u.p_bi_ref);
            let dr = (log2_safe(p_eff) - log2_safe(denom)).max(0.0);
            delta_read[u_idx][e_idx] = dr;
            d_u += e_u.w * dr;
        }

        let mut bar_e = vec![0.0; comp.num_cuts];
        let mut bar_c = vec![0.0; comp.num_cuts];
        for e_u in &u_ens {
            match &e_u.state {
                StepState::Obs { y, pi } => {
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
                StepState::Masked { q_yh } => {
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
        if d_u <= 1e-12 || any_dead {
            eta_u[u_idx] = 0.0;
        } else {
            let mut min_ratio = f64::INFINITY;
            for ci in 0..comp.num_cuts {
                let cal = match cal_floor {
                    Some(fl) => cal_vec[ci].max(fl[u_idx][ci]),
                    None => cal_vec[ci],
                };
                let phi_cut = bar_e[ci].min(bar_c[ci]);
                let ratio = if cal > 1e-12 { phi_cut / cal } else { 0.0 };
                if ratio < min_ratio {
                    min_ratio = ratio;
                }
            }
            eta_u[u_idx] = min_ratio.min(1.0).max(0.0);
        }
        cal_by_complex.push(cal_vec);
    }

    let mut score_num = 0.0;
    let mut raw_gain_sum = 0.0;
    for (e_idx, e) in full_ens.iter().enumerate() {
        let mut best_u = 0.0f64;
        for u_idx in 0..num_u {
            let v = delta_read[u_idx][e_idx] * eta_u[u_idx];
            if v > best_u {
                best_u = v;
            }
        }
        let loss = (-delta_abd[e_idx]).max(0.0);
        score_num += e.w * (best_u - loss);
        raw_gain_sum += e.w * delta_abd[e_idx];
    }

    ModeEval {
        score: score_num / denom_bi,
        g_abd: raw_gain_sum / denom_bi,
        eta_u,
        delta_read,
        cal_by_complex,
        final_pi,
    }
}

#[allow(dead_code)]
struct ExclReport {
    phi_sharp: f64,
    s_id: f64,
    s_dep: f64,
    s_abs: f64,
    s_ref: f64,
    g_abd_id: f64,
    eta_max_id: f64,
    eta_min_u: Vec<f64>,
    step_credit_u: Vec<Vec<f64>>,
    final_pi: Vec<f64>,
}

fn eval_phi_sharp_internal(model: &DynModel, seq: &SeqData, interior: bool) -> ExclReport {
    let full_tpm = model.build_tpm();
    let complexes = precompute_autonomous_complexes(&full_tpm, seq);

    let (k_id, k_dep, k_abs) = if interior {
        (EnsKind::IdInt, EnsKind::DepInt, EnsKind::AbsInt)
    } else {
        (EnsKind::Id, EnsKind::Dep, EnsKind::Abs)
    };

    let ev_id = eval_score_on_mode(&full_tpm, seq, &complexes, k_id, None);
    let ev_dep = eval_score_on_mode(&full_tpm, seq, &complexes, k_dep, None);
    let ev_abs = eval_score_on_mode(&full_tpm, seq, &complexes, k_abs, None);

    let mut s_ref = f64::INFINITY;
    let mut eta_ref_min = vec![1.0; complexes.len()];
    for &sgn in &[1.0, -1.0] {
        let m_ref = model.perturbed_ref(sgn);
        let t_ref = m_ref.build_tpm();
        let c_ref = precompute_autonomous_complexes(&t_ref, seq);
        let ev_ref = eval_score_on_mode(&t_ref, seq, &c_ref, k_id, Some(&ev_id.cal_by_complex));
        if ev_ref.score < s_ref {
            s_ref = ev_ref.score;
        }
        for u in 0..complexes.len() {
            eta_ref_min[u] = eta_ref_min[u].min(ev_ref.eta_u[u]);
        }
    }

    let mut eta_min_u = vec![0.0; complexes.len()];
    let mut step_credit_u = Vec::with_capacity(complexes.len());
    for u in 0..complexes.len() {
        eta_min_u[u] = ev_id.eta_u[u]
            .min(ev_dep.eta_u[u])
            .min(ev_abs.eta_u[u])
            .min(eta_ref_min[u]);
        let cr: Vec<f64> = ev_id.delta_read[u]
            .iter()
            .map(|&dr| dr * eta_min_u[u])
            .collect();
        step_credit_u.push(cr);
    }

    let phi_sharp = ev_id.score.min(ev_dep.score).min(ev_abs.score).min(s_ref);
    let eta_max_id = ev_id.eta_u.iter().copied().fold(0.0f64, f64::max);

    ExclReport {
        phi_sharp,
        s_id: ev_id.score,
        s_dep: ev_dep.score,
        s_abs: ev_abs.score,
        s_ref,
        g_abd_id: ev_id.g_abd,
        eta_max_id,
        eta_min_u,
        step_credit_u,
        final_pi: ev_id.final_pi,
    }
}

fn eval_phi_sharp_excl(model: &DynModel, seq: &SeqData) -> ExclReport {
    eval_phi_sharp_internal(model, seq, false)
}

fn eval_phi_sharp_excl_int(model: &DynModel, seq: &SeqData) -> ExclReport {
    eval_phi_sharp_internal(model, seq, true)
}
