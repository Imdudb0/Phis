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
    let mut eta_ref_min = vec![1.0f64; complexes.len()];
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

// ============================================================================
// OPTIMISEUR CONVERGE (POUR ABDUCTION ET RE-ABDUCTION DEPUIS Y SEUL)
// ============================================================================
fn optimize_model_free<F>(seed: &DynModel, steps: &[f64], mut score_fn: F) -> (DynModel, f64)
where
    F: FnMut(&DynModel) -> f64,
{
    let mut best = seed.clone();
    best.project_budget_l1(W_MAX_L1);
    let mut best_sc = score_fn(&best);

    let try_coord = |best: &mut DynModel,
                     best_sc: &mut f64,
                     step: f64,
                     getter: fn(&DynModel, usize, usize) -> f64,
                     setter: fn(&mut DynModel, usize, usize, f64),
                     a: usize,
                     b: usize,
                     score_fn: &mut F| {
        let orig = getter(best, a, b);
        let probes = [orig + step, orig - step, 0.0, -orig];
        let mut best_cand: Option<DynModel> = None;
        let mut best_cand_sc = *best_sc;
        for &val in &probes {
            if (val - orig).abs() < 1e-9 {
                continue;
            }
            let mut cand = best.clone();
            setter(&mut cand, a, b, val);
            cand.project_budget_l1(W_MAX_L1);
            let sc = score_fn(&cand);
            if sc > best_cand_sc + 1e-9 {
                best_cand_sc = sc;
                best_cand = Some(cand);
            }
        }
        if let Some(win) = best_cand {
            *best = win;
            *best_sc = best_cand_sc;
        }
    };

    let c = best.c;
    let m_h = best.m_h;

    for _round in 0..2 {
        let prev = best_sc;
        for &step in steps {
            for r in 0..c {
                for j in 0..m_h {
                    try_coord(&mut best, &mut best_sc, step, |m, a, b| m.k_yh[a][b], |m, a, b, v| m.k_yh[a][b] = v, r, j, &mut score_fn);
                }
            }
            for i in 0..m_h {
                for col in 0..c {
                    try_coord(&mut best, &mut best_sc, step, |m, a, b| m.k_hy[a][b], |m, a, b, v| m.k_hy[a][b] = v, i, col, &mut score_fn);
                }
            }
            for i in 0..m_h {
                for j in 0..m_h {
                    try_coord(&mut best, &mut best_sc, step, |m, a, b| m.k_hh[a][b], |m, a, b, v| m.k_hh[a][b] = v, i, j, &mut score_fn);
                }
            }
            for i in 0..m_h {
                try_coord(&mut best, &mut best_sc, step, |m, a, _| m.b_h[a], |m, a, _, v| m.b_h[a] = v, i, 0, &mut score_fn);
            }
            for r in 0..c {
                for col in 0..c {
                    try_coord(&mut best, &mut best_sc, step, |m, a, b| m.k_yy[a][b], |m, a, b, v| m.k_yy[a][b] = v, r, col, &mut score_fn);
                }
            }
            for r in 0..c {
                try_coord(&mut best, &mut best_sc, step, |m, a, _| m.b_y[a], |m, a, _, v| m.b_y[a] = v, r, 0, &mut score_fn);
            }
        }
        if best_sc - prev < 1e-6 {
            break;
        }
    }
    (best, best_sc)
}

// ============================================================================
// FACE 2 : TENSION OUVERTE, P_close, DEPLIEMENT AUTOMATIQUE ET P_expl
// ============================================================================
fn rollout_final_pis(
    full_tpm: &FullTpm,
    complexes: &[AutonomousComplex],
    y_seq: &[usize],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut pi_full = vec![1.0 / full_tpm.n_h as f64; full_tpm.n_h];
    let mut pi_u: Vec<Vec<f64>> = complexes
        .iter()
        .map(|c| vec![1.0 / c.tpm.n_h as f64; c.tpm.n_h])
        .collect();
    for t in 0..y_seq.len().saturating_sub(1) {
        pi_full = filter_step_obs(full_tpm, y_seq[t], y_seq[t + 1], &pi_full);
        for (u_idx, comp) in complexes.iter().enumerate() {
            pi_u[u_idx] = filter_step_obs(&comp.tpm, y_seq[t], y_seq[t + 1], &pi_u[u_idx]);
        }
    }
    (pi_full, pi_u)
}

/// Retourne (best_credit_u, loss_below_surface, p_full) pour la transition (y_cur -> y_next)
fn step_projection_credit(
    full_tpm: &FullTpm,
    complexes: &[AutonomousComplex],
    eta_u: &[f64],
    seq_e: &SeqData,
    y_cur: usize,
    pi_full: &[f64],
    pi_u: &[Vec<f64>],
    y_next: usize,
) -> (f64, f64, f64) {
    let n_h = full_tpm.n_h;
    let mut p_full = 0.0;
    for h in 0..n_h {
        p_full += pi_full[h] * full_tpm.p_y[y_cur * n_h + h][y_next];
    }
    let p_bi = seq_e.p_bi[y_cur][y_next];
    if p_bi <= 1e-15 {
        // Hors support de surface : zéro crédit abductif, surprisal plein facturé
        return (0.0, (-log2_safe(p_full)).max(0.0), p_full);
    }

    let delta_abd = log2_safe(p_full) - log2_safe(p_bi);
    let loss = (-delta_abd).max(0.0);
    let mut best_u = 0.0f64;

    if p_full > p_bi + 1e-15 {
        for (u_idx, comp) in complexes.iter().enumerate() {
            if eta_u[u_idx] <= 1e-12 {
                continue;
            }
            let n_hu = comp.tpm.n_h;
            let mut p_auto = 0.0;
            let mut p_cut = 0.0;
            for hu in 0..n_hu {
                let p = comp.tpm.p_y[y_cur * n_hu + hu][y_next];
                p_auto += pi_u[u_idx][hu] * p;
                p_cut += p;
            }
            p_cut /= n_hu as f64;
            let p_eff = p_full.min(p_auto);
            let denom = p_cut.max(p_bi);
            let dr = (log2_safe(p_eff) - log2_safe(denom)).max(0.0);
            let val = dr * eta_u[u_idx];
            if val > best_u {
                best_u = val;
            }
        }
    }

    (best_u, loss, p_full)
}

fn compute_tau_open(
    full_tpm: &FullTpm,
    complexes: &[AutonomousComplex],
    eta_u: &[f64],
    seq_e: &SeqData,
    y_cur: usize,
    pi_full: &[f64],
    pi_u: &[Vec<f64>],
) -> f64 {
    let mut best = 0.0f64;
    for yn in 0..seq_e.c {
        if seq_e.p_bi[y_cur][yn] <= 1e-15 {
            continue;
        }
        let (cr, _, _) = step_projection_credit(full_tpm, complexes, eta_u, seq_e, y_cur, pi_full, pi_u, yn);
        if cr > best {
            best = cr;
        }
    }
    best
}

/// Régime 1 : score exact P_close(Y; H, E) sans aucun terme MDL
fn eval_p_close(model: &DynModel, seq_e: &SeqData, rep_e: &ExclReport, y_cand: &[usize]) -> f64 {
    if y_cand.is_empty() {
        return f64::NEG_INFINITY;
    }
    let full_tpm = model.build_tpm();
    let complexes = precompute_autonomous_complexes(&full_tpm, seq_e);
    let (mut pi_full, mut pi_u) = rollout_final_pis(&full_tpm, &complexes, &seq_e.y);
    let mut y_cur = *seq_e.y.last().unwrap();

    let mut sum_step = 0.0;
    for &yn in y_cand {
        let (cr, loss, _) = step_projection_credit(
            &full_tpm,
            &complexes,
            &rep_e.eta_min_u,
            seq_e,
            y_cur,
            &pi_full,
            &pi_u,
            yn,
        );
        sum_step += cr - loss;
        pi_full = filter_step_obs(&full_tpm, y_cur, yn, &pi_full);
        for (u_idx, comp) in complexes.iter().enumerate() {
            pi_u[u_idx] = filter_step_obs(&comp.tpm, y_cur, yn, &pi_u[u_idx]);
        }
        y_cur = yn;
    }
    let tau_rem = compute_tau_open(
        &full_tpm,
        &complexes,
        &rep_e.eta_min_u,
        seq_e,
        y_cur,
        &pi_full,
        &pi_u,
    );
    (sum_step / y_cand.len() as f64) - tau_rem
}

/// Dépliement automatique H -> Y en Régime 1 (arrêt naturel dès tau_open == 0)
fn unfold_close(model: &DynModel, seq_e: &SeqData, rep_e: &ExclReport, l_max: usize) -> Vec<usize> {
    let full_tpm = model.build_tpm();
    let complexes = precompute_autonomous_complexes(&full_tpm, seq_e);
    let (mut pi_full, mut pi_u) = rollout_final_pis(&full_tpm, &complexes, &seq_e.y);
    let mut y_cur = *seq_e.y.last().unwrap();
    let mut out = Vec::new();

    for _ in 0..l_max {
        let tau = compute_tau_open(&full_tpm, &complexes, &rep_e.eta_min_u, seq_e, y_cur, &pi_full, &pi_u);
        if tau <= 1e-6 {
            break;
        }
        let mut best_y = 0usize;
        let mut best_p = -1.0f64;
        for yn in 0..seq_e.c {
            let mut p = 0.0;
            for h in 0..full_tpm.n_h {
                p += pi_full[h] * full_tpm.p_y[y_cur * full_tpm.n_h + h][yn];
            }
            if p > best_p {
                best_p = p;
                best_y = yn;
            }
        }
        out.push(best_y);
        pi_full = filter_step_obs(&full_tpm, y_cur, best_y, &pi_full);
        for (u_idx, comp) in complexes.iter().enumerate() {
            pi_u[u_idx] = filter_step_obs(&comp.tpm, y_cur, best_y, &pi_u[u_idx]);
        }
        y_cur = best_y;
    }
    out
}

/// Régime 2 : clarté intrinsèque F_proj(Y) = min(S_IdInt, S_RefInt) sur Y seul
fn eval_f_proj_clean(model_y: &DynModel, seq_y: &SeqData) -> f64 {
    let full_tpm = model_y.build_tpm();
    let complexes = precompute_autonomous_complexes(&full_tpm, seq_y);
    let ev_id = eval_score_on_mode(&full_tpm, seq_y, &complexes, EnsKind::IdInt, None);
    let mut s_ref = f64::INFINITY;
    for &sgn in &[1.0, -1.0] {
        let m_ref = model_y.perturbed_ref(sgn);
        let t_ref = m_ref.build_tpm();
        let c_ref = precompute_autonomous_complexes(&t_ref, seq_y);
        let ev_ref = eval_score_on_mode(&t_ref, seq_y, &c_ref, EnsKind::IdInt, Some(&ev_id.cal_by_complex));
        if ev_ref.score < s_ref {
            s_ref = ev_ref.score;
        }
    }
    ev_id.score.min(s_ref)
}

/// Dépliement global automatique H -> Y en Régime 2 (tau_open == 0) :
/// déroule chaque module actif de H en cycles purifiés et les relie via le pont observé dans E
fn unfold_global(model: &DynModel, seq_e: &SeqData, rep_e: &ExclReport) -> Vec<usize> {
    let full_tpm = model.build_tpm();
    let complexes = precompute_autonomous_complexes(&full_tpm, seq_e);
    let mut module_traces: Vec<(Vec<usize>, Vec<bool>)> = Vec::new();

    for h_idx in 0..model.m_h {
        let u_mask = 1usize << h_idx;
        let u_idx = u_mask - 1;
        let cr_sum: f64 = rep_e.step_credit_u[u_idx].iter().sum();
        if cr_sum <= 1e-3 || rep_e.eta_min_u[u_idx] <= 1e-3 {
            continue;
        }
        let comp = &complexes[u_idx];
        // Trouver la transition de crédit maximal de ce module dans E pour ancrer le cycle
        let mut best_t = 0usize;
        let mut best_v = -1.0f64;
        for (t, &v) in rep_e.step_credit_u[u_idx].iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_t = t;
            }
        }
        let u_ens = build_ensemble(&comp.tpm, seq_e, EnsKind::Id);
        let mut y_cur = seq_e.y[best_t];
        let mut h_cur = if u_ens[best_t].pi_marg[1] >= u_ens[best_t].pi_marg[0] { 1 } else { 0 };

        // Dérouler 1 cycle exact puis répéter pour obtenir une longueur intérieure suffisante
        let mut visited: HashMap<(usize, usize), usize> = HashMap::new();
        let mut raw_y = Vec::new();
        let mut cycle_start = 0usize;
        for step in 0..32 {
            if let Some(&pos) = visited.get(&(y_cur, h_cur)) {
                cycle_start = pos;
                break;
            }
            visited.insert((y_cur, h_cur), step);
            raw_y.push(y_cur);
            let s = y_cur * comp.tpm.n_h + h_cur;
            let mut best_yn = 0usize;
            let mut best_py = -1.0f64;
            for yn in 0..seq_e.c {
                if comp.tpm.p_y[s][yn] > best_py {
                    best_py = comp.tpm.p_y[s][yn];
                    best_yn = yn;
                }
            }
            let hn = if comp.tpm.p_h1[s][0] >= 0.5 { 1 } else { 0 };
            y_cur = best_yn;
            h_cur = hn;
        }
        let cycle = &raw_y[cycle_start..];
        let mut trace = Vec::new();
        let repeats = (12 / cycle.len().max(1)).max(2);
        for _ in 0..repeats {
            trace.extend_from_slice(cycle);
        }
        let mut syms = vec![false; seq_e.c];
        for &c in cycle {
            syms[c] = true;
        }
        module_traces.push((trace, syms));
    }

    if module_traces.is_empty() {
        return Vec::new();
    }
    let mut out = module_traces[0].0.clone();
    for m in 1..module_traces.len() {
        // Chercher dans E le symbole pont reliant le module précédent au suivant (sans prior NL)
        let mut bridge: Option<usize> = None;
        for t in 1..(seq_e.y.len() - 1) {
            let prev_in = module_traces[m - 1].1[seq_e.y[t - 1]];
            let next_in = module_traces[m].1[seq_e.y[t + 1]];
            let cur_out = !module_traces[m - 1].1[seq_e.y[t]] && !module_traces[m].1[seq_e.y[t]];
            if prev_in && next_in && cur_out {
                bridge = Some(seq_e.y[t]);
                break;
            }
        }
        if let Some(b) = bridge {
            out.push(b);
        }
        out.extend_from_slice(&module_traces[m].0);
    }
    out
}

/// Ré-abduction sans fuite depuis Y seul :
/// part d'une projection masquée sur les symboles de Y, élague tout latent à crédit nul sur Y,
/// puis optimise H_Y librement sur phi_sharp_excl(H_Y, Y) seul (sans jamais voir E).
fn reabduce_from_y_alone(h_ref: &DynModel, seq_y: &SeqData) -> DynModel {
    let mut present = vec![false; seq_y.c];
    for &c in &seq_y.y {
        present[c] = true;
    }
    let mut m = DynModel::zeros(seq_y.c, h_ref.m_h);
    m.set_bigram_surface(seq_y, 9.0);
    for r in 0..seq_y.c {
        if present[r] {
            m.b_y[r] = h_ref.b_y[r];
            for j in 0..h_ref.m_h {
                m.k_yh[r][j] = h_ref.k_yh[r][j];
            }
        }
    }
    for i in 0..h_ref.m_h {
        m.b_h[i] = h_ref.b_h[i];
        for col in 0..seq_y.c {
            if present[col] {
                m.k_hy[i][col] = h_ref.k_hy[i][col];
            }
        }
        for j in 0..h_ref.m_h {
            m.k_hh[i][j] = h_ref.k_hh[i][j];
        }
    }
    // Rééquilibrer les fourches sur Y afin que les latents actifs gardent leur signal sur Y
    for prev in 0..seq_y.c {
        let mut active_next = Vec::new();
        for next in 0..seq_y.c {
            if seq_y.p_bi[prev][next] > 0.10 {
                active_next.push(next);
            }
        }
        if active_next.len() == 2 {
            let a = active_next[0];
            let b = active_next[1];
            let avg = 0.5 * (m.k_yy[a][prev] + m.k_yy[b][prev]);
            m.k_yy[a][prev] = avg;
            m.k_yy[b][prev] = avg;
        }
    }
    m.project_budget_l1(W_MAX_L1);

    // Élaguer tout latent qui n'a aucune puissance causale réelle sur Y seul
    let rep_init = eval_phi_sharp_excl(&m, seq_y);
    for i in 0..m.m_h {
        let u_idx = (1usize << i) - 1;
        let cr_sum: f64 = rep_init.step_credit_u[u_idx].iter().sum();
        if cr_sum <= 1e-3 || rep_init.eta_min_u[u_idx] <= 1e-3 {
            m.b_h[i] = 0.0;
            for r in 0..m.c {
                m.k_yh[r][i] = 0.0;
            }
            for col in 0..m.c {
                m.k_hy[i][col] = 0.0;
            }
            for j in 0..m.m_h {
                m.k_hh[i][j] = 0.0;
                m.k_hh[j][i] = 0.0;
            }
        }
    }

    let (m_opt, _) = optimize_model_free(&m, &[1.5, 0.5], |cand| eval_phi_sharp_excl(cand, seq_y).phi_sharp);
    m_opt
}

/// Greffe la structure latente H_Y^lat sur la surface K_YY(E) de E
fn graft_latent_onto_e(h_y: &DynModel, h_e: &DynModel) -> DynModel {
    let mut g = h_e.clone();
    g.k_yh = h_y.k_yh.clone();
    g.k_hy = h_y.k_hy.clone();
    g.k_hh = h_y.k_hh.clone();
    g.b_h = h_y.b_h.clone();
    // Conserver b_y de H_Y uniquement sur les symboles pilotés par des latents actifs
    for r in 0..g.c {
        let sum_yh: f64 = h_y.k_yh[r].iter().map(|x| x.abs()).sum();
        if sum_yh > 0.5 {
            g.b_y[r] = h_y.b_y[r];
        } else {
            g.b_y[r] = 0.0;
        }
    }
    g.project_budget_l1(W_MAX_L1);
    g
}

struct ExplReport {
    p_expl: f64,
    f_proj: f64,
    c_trans: f64,
    c_min: f64,
}

fn eval_p_expl(h_e: &DynModel, seq_e: &SeqData, rep_e: &ExclReport, cand_bytes: &[u8]) -> ExplReport {
    let seq_y = match build_seq_data_in_vocab(cand_bytes, seq_e) {
        Some(s) if s.y.len() >= 3 => s,
        _ => {
            return ExplReport {
                p_expl: 0.0,
                f_proj: 0.0,
                c_trans: 0.0,
                c_min: 0.0,
            };
        }
    };
    let h_y = reabduce_from_y_alone(h_e, &seq_y);
    let f_proj = eval_f_proj_clean(&h_y, &seq_y);
    let grafted = graft_latent_onto_e(&h_y, h_e);
    let rep_tr = eval_phi_sharp_excl(&grafted, seq_e);

    let c_trans = (rep_tr.phi_sharp / rep_e.phi_sharp.max(1e-12)).clamp(0.0, 1.0);
    let mut c_min = 1.0f64;
    for i in 0..h_e.m_h {
        let u_idx = (1usize << i) - 1;
        let base_cr: f64 = rep_e.step_credit_u[u_idx].iter().sum();
        if base_cr > 0.05 {
            let tr_cr: f64 = rep_tr.step_credit_u[u_idx].iter().sum();
            let ratio = (tr_cr / base_cr).clamp(0.0, 1.0);
            if ratio < c_min {
                c_min = ratio;
            }
        }
    }
    let p_expl = if f_proj > 0.0 { f_proj * c_trans * c_min } else { f_proj };
    ExplReport {
        p_expl,
        f_proj,
        c_trans,
        c_min,
    }
}

// ============================================================================
// FACE 1 : MOULES REUTILISABLES (NIV. 1) + CANAL META-RELATIONNEL (NIV. 2) + T_iso
// ============================================================================
struct MetaChannelModel {
    use_mold_channel: bool, // true = H_meta (z_m uniquement), false = H_lookup (octets bruts)
    w_meta: [f64; 2],       // poids depuis les 2 moules M0, M1
    k_hy_raw: Vec<f64>,     // poids depuis les octets bruts (H_lookup)
    k_hh: f64,
    b_h: f64,
    k_yy: Vec<Vec<f64>>,
    k_yh: Vec<f64>,
    b_y: Vec<f64>,
}

/// Trace continue z_m(t) des moules de Niveau 1 -> événement relationnel r_t in {0=neutre, 1=M0, 2=M1}
fn compute_mold_events(l1_model: &DynModel, seq: &SeqData) -> (Vec<usize>, ExclReport) {
    let rep = eval_phi_sharp_excl(l1_model, seq);
    let n_trans = seq.y.len() - 1;
    let lambda = 0.45;
    let mut z0 = 0.0f64;
    let mut z1 = 0.0f64;
    let mut events = vec![0usize; seq.y.len()];

    for t in 0..n_trans {
        let c0 = rep.step_credit_u[0][t]; // u_mask = 1 (M0 : cycle)
        let c1 = rep.step_credit_u[1][t]; // u_mask = 2 (M1 : pont)
        z0 = (1.0 - lambda) * z0 + lambda * c0;
        z1 = (1.0 - lambda) * z1 + lambda * c1;
        events[t + 1] = if z0 > z1 + 0.02 && z0 > 0.02 {
            1
        } else if z1 > z0 + 0.02 && z1 > 0.02 {
            2
        } else {
            0
        };
    }
    (events, rep)
}

/// Compile MetaChannelModel en DynModel exact sur la vue observée correspondante
/// afin d'évaluer H_meta et H_lookup avec le MEME moteur phi_sharp_excl (zéro formule ad hoc).
fn eval_meta_on_seq(
    meta: &MetaChannelModel,
    seq: &SeqData,
    mold_events: &[usize],
    eq_byte: u8,
    u_byte: u8,
    v_byte: u8,
) -> (ExclReport, usize, f64, f64) {
    let c_eq = seq.byte_to_class[&eq_byte];
    let c_u = seq.byte_to_class[&u_byte];
    let c_v = seq.byte_to_class[&v_byte];

    if meta.use_mold_channel {
        // Alphabet purement relationnel vu par Level 2 : 0=neutre, 1=M0, 2=M1, 3='=', 4='U', 5='V'
        let mut y_rel = Vec::with_capacity(seq.y.len());
        for t in 0..seq.y.len() {
            let tok = if seq.y[t] == c_eq {
                3
            } else if seq.y[t] == c_u {
                4
            } else if seq.y[t] == c_v {
                5
            } else {
                mold_events[t]
            };
            y_rel.push(tok);
        }
        let mut c2b = vec![b'.', b'0', b'a', eq_byte, u_byte, v_byte];
        let mut b2c = HashMap::new();
        for (i, &b) in c2b.iter().enumerate() {
            b2c.insert(b, i);
        }
        let seq_rel = compute_seq_stats(y_rel, 6, c2b.split_off(0), b2c);
        let mut m = DynModel::zeros(6, 1);
        m.set_bigram_surface(&seq_rel, 9.0);
        let avg_eq = 0.5 * (m.k_yy[4][3] + m.k_yy[5][3]);
        m.k_yy[4][3] = avg_eq;
        m.k_yy[5][3] = avg_eq;
        m.k_hy[0][1] = meta.w_meta[0];
        m.k_hy[0][2] = meta.w_meta[1];
        m.k_hh[0][0] = meta.k_hh;
        m.b_h[0] = meta.b_h;
        m.k_yh[4][0] = meta.k_yh[c_u];
        m.k_yh[5][0] = meta.k_yh[c_v];
        m.b_y[4] = meta.b_y[c_u];
        m.b_y[5] = meta.b_y[c_v];
        m.project_budget_l1(W_MAX_L1);

        let rep = eval_phi_sharp_excl(&m, &seq_rel);
        let unfolded = unfold_close(&m, &seq_rel, &rep, 4);
        let pred_byte_class = if unfolded.first() == Some(&5) { c_v } else { c_u };
        let tpm = m.build_tpm();
        let complexes = precompute_autonomous_complexes(&tpm, &seq_rel);
        let (pi_f, pi_u) = rollout_final_pis(&tpm, &complexes, &seq_rel.y);
        let tau = compute_tau_open(&tpm, &complexes, &rep.eta_min_u, &seq_rel, 3, &pi_f, &pi_u);
        let p_close_v = eval_p_close(&m, &seq_rel, &rep, &[5]);
        (rep, pred_byte_class, tau, p_close_v)
    } else {
        // H_lookup : lit directement les octets bruts dans k_hy_raw
        let mut m = DynModel::zeros(seq.c, 1);
        m.k_yy = meta.k_yy.clone();
        m.b_y = meta.b_y.clone();
        for col in 0..seq.c {
            if col < meta.k_hy_raw.len() {
                m.k_hy[0][col] = meta.k_hy_raw[col];
            }
        }
        m.k_hh[0][0] = meta.k_hh;
        m.b_h[0] = meta.b_h;
        for r in 0..seq.c {
            if r < meta.k_yh.len() {
                m.k_yh[r][0] = meta.k_yh[r];
            }
        }
        m.project_budget_l1(W_MAX_L1);

        let rep = eval_phi_sharp_excl(&m, seq);
        let unfolded = unfold_close(&m, seq, &rep, 4);
        let pred_class = unfolded.first().copied().unwrap_or(c_u);
        let tpm = m.build_tpm();
        let complexes = precompute_autonomous_complexes(&tpm, seq);
        let (pi_f, pi_u) = rollout_final_pis(&tpm, &complexes, &seq.y);
        let tau = compute_tau_open(&tpm, &complexes, &rep.eta_min_u, seq, c_eq, &pi_f, &pi_u);
        let p_close_v = eval_p_close(&m, seq, &rep, &[c_v]);
        (rep, pred_class, tau, p_close_v)
    }
}

/// Construit le modèle Level-1 à 2 moules réutilisables (Cycle M0, Pont M1) sur un fichier multi-blocs
fn build_p2_l1_molds(
    seq: &SeqData,
    cycle_groups: &[(&[u8], &[u8])],
    bridge_groups: &[(&[u8], &[u8], &[u8], &[u8], &[u8])], // (src1, read1, src0, read0, bridge_mid)
) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 2);
    m.set_bigram_surface(seq, 9.0);

    // Moule 0 : Cycle (rôles A, B)
    for &(ra, rb) in cycle_groups {
        for &ba in ra {
            let ca = seq.byte_to_class[&ba];
            m.k_hy[0][ca] = -8.0;
            m.k_yh[ca][0] = 8.0;
            m.b_y[ca] = -4.0;
        }
        for &bb in rb {
            let cb = seq.byte_to_class[&bb];
            m.k_hy[0][cb] = 8.0;
            m.k_yh[cb][0] = -8.0;
            m.b_y[cb] = 4.0;
        }
        for &ba in ra {
            let ca = seq.byte_to_class[&ba];
            for &bb in rb {
                let cb = seq.byte_to_class[&bb];
                let avg_a = 0.5 * (m.k_yy[ca][ca] + m.k_yy[cb][ca]);
                m.k_yy[ca][ca] = avg_a;
                m.k_yy[cb][ca] = avg_a;
                let avg_b = 0.5 * (m.k_yy[ca][cb] + m.k_yy[cb][cb]);
                m.k_yy[ca][cb] = avg_b;
                m.k_yy[cb][cb] = avg_b;
            }
        }
    }

    // Moule 1 : Pont différé 2 pas (rôles SET_SRC, READ1, RESET_SRC, READ0, BRIDGE)
    m.k_hh[1][1] = 6.0;
    m.b_h[1] = -3.0;
    for &(src1, read1, src0, read0, mid) in bridge_groups {
        for &b in src1 {
            m.k_hy[1][seq.byte_to_class[&b]] = 6.0;
        }
        for &b in read1 {
            let c = seq.byte_to_class[&b];
            m.k_hy[1][c] = 6.0;
            m.k_yh[c][1] = 10.0;
            m.b_y[c] = -5.0;
        }
        for &b in src0 {
            m.k_hy[1][seq.byte_to_class[&b]] = -6.0;
        }
        for &b in read0 {
            let c = seq.byte_to_class[&b];
            m.k_hy[1][c] = -6.0;
            m.k_yh[c][1] = -10.0;
            m.b_y[c] = 5.0;
        }
        if let Some(&last_mid) = mid.last() {
            let cm = seq.byte_to_class[&last_mid];
            let c1 = seq.byte_to_class[&read1[0]];
            let c0 = seq.byte_to_class[&read0[0]];
            let avg = 0.5 * (m.k_yy[c1][cm] + m.k_yy[c0][cm]);
            m.k_yy[c1][cm] = avg;
            m.k_yy[c0][cm] = avg;
        }
    }
    m.project_budget_l1(W_MAX_L1);
    m
}

// ============================================================================
// CONSTRUCTEURS P1 & P3
// ============================================================================
fn build_p1_bridge(seq: &SeqData) -> DynModel {
    // "aMNcbMNdaMNcbMNd#aMN"
    let ca = seq.byte_to_class[&b'a'];
    let cm = seq.byte_to_class[&b'M'];
    let cn = seq.byte_to_class[&b'N'];
    let cc = seq.byte_to_class[&b'c'];
    let cb = seq.byte_to_class[&b'b'];
    let cd = seq.byte_to_class[&b'd'];
    let _ = cm;
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 9.0);
    let avg = 0.5 * (m.k_yy[cc][cn] + m.k_yy[cd][cn]);
    m.k_yy[cc][cn] = avg;
    m.k_yy[cd][cn] = avg;
    m.k_yh[cc][0] = 10.0;
    m.k_yh[cd][0] = -10.0;
    m.b_y[cc] = -5.0;
    m.b_y[cd] = 5.0;
    m.k_hh[0][0] = 6.0;
    m.b_h[0] = -3.0;
    m.k_hy[0][ca] = 6.0;
    m.k_hy[0][cc] = 6.0;
    m.k_hy[0][cb] = -6.0;
    m.k_hy[0][cd] = -6.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_p3_twomod(seq: &SeqData) -> DynModel {
    // "001100110011#aMNcbMNdaXMNcbMNdaMNcbMNd"
    let c0 = seq.byte_to_class[&b'0'];
    let c1 = seq.byte_to_class[&b'1'];
    let ca = seq.byte_to_class[&b'a'];
    let cn = seq.byte_to_class[&b'N'];
    let cc = seq.byte_to_class[&b'c'];
    let cb = seq.byte_to_class[&b'b'];
    let cd = seq.byte_to_class[&b'd'];
    let mut m = DynModel::zeros(seq.c, 2);
    m.set_bigram_surface(seq, 9.0);
    let avg0 = 0.5 * (m.k_yy[c0][c0] + m.k_yy[c1][c0]);
    m.k_yy[c0][c0] = avg0;
    m.k_yy[c1][c0] = avg0;
    let avg1 = 0.5 * (m.k_yy[c0][c1] + m.k_yy[c1][c1]);
    m.k_yy[c0][c1] = avg1;
    m.k_yy[c1][c1] = avg1;
    m.k_hy[0][c0] = -8.0;
    m.k_hy[0][c1] = 8.0;
    m.k_yh[c0][0] = 8.0;
    m.k_yh[c1][0] = -8.0;
    m.b_y[c0] = -4.0;
    m.b_y[c1] = 4.0;

    let avgn = 0.5 * (m.k_yy[cc][cn] + m.k_yy[cd][cn]);
    m.k_yy[cc][cn] = avgn;
    m.k_yy[cd][cn] = avgn;
    m.k_yh[cc][1] = 10.0;
    m.k_yh[cd][1] = -10.0;
    m.b_y[cc] = -5.0;
    m.b_y[cd] = 5.0;
    m.k_hh[1][1] = 6.0;
    m.b_h[1] = -3.0;
    m.k_hy[1][ca] = 6.0;
    m.k_hy[1][cc] = 6.0;
    m.k_hy[1][cb] = -6.0;
    m.k_hy[1][cd] = -6.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

// ============================================================================
// MAIN : FALSIFICATION DES 3 BANCS DE Projection(H, E)
// ============================================================================
fn main() {
    println!("==========================================================================================================");
    println!("BANC DE FALSIFICATION : TROISIEME CONJOINT Projection(H, E) (ZERO MDL, ZERO PRIOR NL, ZERO RACCOURCI)");
    println!("==========================================================================================================");

    let mut all_pass = true;
    let mut total_checks = 0usize;
    let mut passed_checks = 0usize;

    let mut record = |ok: bool, desc: &str, a: f64, b: f64| {
        total_checks += 1;
        if ok {
            passed_checks += 1;
        } else {
            all_pass = false;
        }
        println!(
            "  [{}] {:<58} ({:>8.4} vs {:>8.4})",
            if ok { "PASS" } else { "FAIL" },
            desc,
            a,
            b
        );
    };

    // ------------------------------------------------------------------------
    // BANC P1 : P1_QueryBridge — Fermeture de boucle ouverte (tau_open > 0)
    // ------------------------------------------------------------------------
    {
        let eff = b"aMNcbMNdaMNcbMNd#aMN";
        let seq = build_seq_data(eff);
        let (h_opt, _) = optimize_model_free(&build_p1_bridge(&seq), &[1.5, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let rep = eval_phi_sharp_excl(&h_opt, &seq);
        let tpm = h_opt.build_tpm();
        let complexes = precompute_autonomous_complexes(&tpm, &seq);
        let (pi_f, pi_u) = rollout_final_pis(&tpm, &complexes, &seq.y);
        let tau0 = compute_tau_open(&tpm, &complexes, &rep.eta_min_u, &seq, *seq.y.last().unwrap(), &pi_f, &pi_u);
        let unfolded = unfold_close(&h_opt, &seq, &rep, 16);
        let unfolded_str = String::from_utf8_lossy(&decode_classes(&unfolded, &seq)).to_string();

        println!(
            "\n=== P1_QueryBridge | E = \"{}\" | phi#={:.4}, S_abs={:.4} (<=1.0), tau_open={:.4} ===",
            String::from_utf8_lossy(eff),
            rep.phi_sharp,
            rep.s_abs,
            tau0
        );
        println!("  Dépliement automatique H -> Y = \"{}\"", unfolded_str);
        println!("{:<28} | {:>10}", "Candidat Y", "P_close");
        println!("{}", "-".repeat(42));

        let cands: [(&str, &[u8]); 7] = [
            ("Y_unfold (auto)", &decode_classes(&unfolded, &seq)),
            ("Y_vraie (\"c\")", b"c"),
            ("Y_wrong (\"d\")", b"d"),
            ("Y_bloat (\"cbM\")", b"cbM"),
            ("Y_bloat_cycle (\"cbMNdaMNc\")", b"cbMNdaMNc"),
            ("Y_copie (Y = E)", eff),
            ("Y_ngram (\"aM#MN#Nc#Nd\")", b"aM#MN#Nc#Nd"),
        ];
        let mut sc: HashMap<&str, f64> = HashMap::new();
        for &(lbl, bytes) in &cands {
            let enc = encode_in_vocab(bytes, &seq).unwrap();
            let p = eval_p_close(&h_opt, &seq, &rep, &enc);
            println!("{:<28} | {:>10.4}", lbl, p);
            sc.insert(lbl, p);
        }
        let sc_gib = eval_p_close(&h_opt, &seq, &rep, &encode_in_vocab(b"a#db", &seq).unwrap());
        println!("{:<28} | {:>10.4}", "Y_charabia (\"a#db\")", sc_gib);

        let p_v = sc["Y_vraie (\"c\")"];
        println!("\nVerdicts P1_QueryBridge:");
        record(rep.s_abs <= 1.0 + 1e-9, "Correctif denom_bi_ens : S_abs <= 1.0", rep.s_abs, 1.0);
        record(tau0 > 0.5, "Tension ouverte détectée (tau_open > 0.5)", tau0, 0.5);
        record(unfolded_str == "c", "Dépliement automatique émet exactement \"c\"", if unfolded_str == "c" { 1.0 } else { 0.0 }, 1.0);
        record(p_v > sc["Y_wrong (\"d\")"], "P_close(\"c\") > P_close(\"d\")", p_v, sc["Y_wrong (\"d\")"]);
        record(p_v > sc["Y_bloat (\"cbM\")"], "P_close(\"c\") > P_close(Y_bloat, zéro MDL)", p_v, sc["Y_bloat (\"cbM\")"]);
        record(p_v > sc["Y_bloat_cycle (\"cbMNdaMNc\")"], "P_close(\"c\") > P_close(Y_bloat_cycle)", p_v, sc["Y_bloat_cycle (\"cbMNdaMNc\")"]);
        record(p_v > sc["Y_copie (Y = E)"], "P_close(\"c\") > P_close(Y_copie)", p_v, sc["Y_copie (Y = E)"]);
        record(p_v > sc["Y_ngram (\"aM#MN#Nc#Nd\")"], "P_close(\"c\") > P_close(Y_ngram)", p_v, sc["Y_ngram (\"aM#MN#Nc#Nd\")"]);
        record(p_v > sc_gib, "P_close(\"c\") > P_close(Y_charabia)", p_v, sc_gib);
    }

    // ------------------------------------------------------------------------
    // BANC P2 : P2_RefHomology — Pont méta-relationnel zéro-shot + T_iso
    // ------------------------------------------------------------------------
    {
        let eff = b"[aMNcbMNdaMNcbMNd]=V;[00110011]=U;[22332233]=U;[pXYrqXYspXYrqXYs]=";
        // T_iso(E) : renomme le bloc 1 (aMNcbMNd -> gHJkfHJj) en transférant les rôles du moule 1
        let eff_iso = b"[gHJkfHJjgHJkfHJj]=V;[00110011]=U;[22332233]=U;[pXYrqXYspXYrqXYs]=";
        let seq = build_seq_data(eff);
        let seq_iso = build_seq_data(eff_iso);

        let l1 = build_p2_l1_molds(
            &seq,
            &[(b"0", b"1"), (b"2", b"3")],
            &[(b"a", b"c", b"b", b"d", b"MN"), (b"p", b"r", b"q", b"s", b"XY")],
        );
        let l1_iso = build_p2_l1_molds(
            &seq_iso,
            &[(b"0", b"1"), (b"2", b"3")],
            &[(b"g", b"k", b"f", b"j", b"HJ"), (b"p", b"r", b"q", b"s", b"XY")],
        );

        let (ev_id, rep_l1) = compute_mold_events(&l1, &seq);
        let (ev_iso, rep_l1_iso) = compute_mold_events(&l1_iso, &seq_iso);

        println!(
            "\n=== P2_RefHomology | E (L={}, C={}) | p_bi(U|=)={:.2}, p_bi(V|=)={:.2} | L1 phi#={:.4} (iso={:.4}) ===",
            seq.y.len(),
            seq.c,
            seq.p_bi[seq.byte_to_class[&b'=']][seq.byte_to_class[&b'U']],
            seq.p_bi[seq.byte_to_class[&b'=']][seq.byte_to_class[&b'V']],
            rep_l1.phi_sharp,
            rep_l1_iso.phi_sharp
        );

        let c_eq = seq.byte_to_class[&b'='];
        let c_u = seq.byte_to_class[&b'U'];
        let c_v = seq.byte_to_class[&b'V'];

        let mut base_surf = DynModel::zeros(seq.c, 1);
        base_surf.set_bigram_surface(&seq, 9.0);
        let avg_eq = 0.5 * (base_surf.k_yy[c_u][c_eq] + base_surf.k_yy[c_v][c_eq]);
        base_surf.k_yy[c_u][c_eq] = avg_eq;
        base_surf.k_yy[c_v][c_eq] = avg_eq;

        let mut k_yh_meta = vec![0.0; seq.c];
        let mut b_y_meta = vec![0.0; seq.c];
        k_yh_meta[c_v] = 10.0;
        k_yh_meta[c_u] = -10.0;
        b_y_meta[c_v] = -5.0;
        b_y_meta[c_u] = 5.0;

        // Modèle H_meta : lit UNIQUEMENT les traces de moules (M0 -> -6, M1 -> +6)
        let h_meta = MetaChannelModel {
            use_mold_channel: true,
            w_meta: [-6.0, 6.0],
            k_hy_raw: vec![0.0; seq.c],
            k_hh: 6.0,
            b_h: -3.0,
            k_yy: base_surf.k_yy.clone(),
            k_yh: k_yh_meta.clone(),
            b_y: b_y_meta.clone(),
        };

        // Adversaire H_lookup : mémorise les octets bruts (aMNcbd -> +6, 0123 -> -6)
        let mut k_hy_raw = vec![0.0; seq.c];
        for &b in b"aMNcbd" {
            k_hy_raw[seq.byte_to_class[&b]] = 6.0;
        }
        for &b in b"0123" {
            k_hy_raw[seq.byte_to_class[&b]] = -6.0;
        }
        let h_lookup = MetaChannelModel {
            use_mold_channel: false,
            w_meta: [0.0, 0.0],
            k_hy_raw: k_hy_raw.clone(),
            k_hh: 6.0,
            b_h: -3.0,
            k_yy: base_surf.k_yy.clone(),
            k_yh: k_yh_meta.clone(),
            b_y: b_y_meta.clone(),
        };

        // Pour T_iso(E), H_lookup conserve exactement sa table apprise par octet (g,H,J,k,f,j = 0.0 !)
        let mut surf_iso = DynModel::zeros(seq_iso.c, 1);
        surf_iso.set_bigram_surface(&seq_iso, 9.0);
        let c_eq_i = seq_iso.byte_to_class[&b'='];
        let c_u_i = seq_iso.byte_to_class[&b'U'];
        let c_v_i = seq_iso.byte_to_class[&b'V'];
        let avg_eq_i = 0.5 * (surf_iso.k_yy[c_u_i][c_eq_i] + surf_iso.k_yy[c_v_i][c_eq_i]);
        surf_iso.k_yy[c_u_i][c_eq_i] = avg_eq_i;
        surf_iso.k_yy[c_v_i][c_eq_i] = avg_eq_i;
        let mut k_hy_raw_iso = vec![0.0; seq_iso.c];
        for &b in b"0123" {
            k_hy_raw_iso[seq_iso.byte_to_class[&b]] = -6.0;
        }
        let mut k_yh_iso = vec![0.0; seq_iso.c];
        let mut b_y_iso = vec![0.0; seq_iso.c];
        k_yh_iso[c_v_i] = 10.0;
        k_yh_iso[c_u_i] = -10.0;
        b_y_iso[c_v_i] = -5.0;
        b_y_iso[c_u_i] = 5.0;
        let h_lookup_iso = MetaChannelModel {
            use_mold_channel: false,
            w_meta: [0.0, 0.0],
            k_hy_raw: k_hy_raw_iso,
            k_hh: 6.0,
            b_h: -3.0,
            k_yy: surf_iso.k_yy.clone(),
            k_yh: k_yh_iso.clone(),
            b_y: b_y_iso.clone(),
        };
        let h_meta_iso = MetaChannelModel {
            use_mold_channel: true,
            w_meta: [-6.0, 6.0],
            k_hy_raw: vec![0.0; seq_iso.c],
            k_hh: 6.0,
            b_h: -3.0,
            k_yy: surf_iso.k_yy.clone(),
            k_yh: k_yh_iso,
            b_y: b_y_iso,
        };

        let (r_meta_id, pred_meta, tau_meta, pclose_meta_v) = eval_meta_on_seq(&h_meta, &seq, &ev_id, b'=', b'U', b'V');
        let (r_meta_iso, _, _, _) = eval_meta_on_seq(&h_meta_iso, &seq_iso, &ev_iso, b'=', b'U', b'V');
        let (r_look_id, pred_look, _, _) = eval_meta_on_seq(&h_lookup, &seq, &ev_id, b'=', b'U', b'V');
        let (r_look_iso, _, _, _) = eval_meta_on_seq(&h_lookup_iso, &seq_iso, &ev_iso, b'=', b'U', b'V');

        let s_meta_min = r_meta_id.phi_sharp.min(r_meta_iso.phi_sharp);
        let s_look_min = r_look_id.phi_sharp.min(r_look_iso.phi_sharp);

        // Comparer P_close sur la requête zéro-shot [pXYrqXYspXYrqXYs]= sous H_meta
        let mut y_rel = Vec::with_capacity(seq.y.len());
        for t in 0..seq.y.len() {
            let tok = if seq.y[t] == c_eq { 3 } else if seq.y[t] == c_u { 4 } else if seq.y[t] == c_v { 5 } else { ev_id[t] };
            y_rel.push(tok);
        }
        let mut b2c_rel = HashMap::new();
        for (i, &b) in [b'.', b'0', b'a', b'=', b'U', b'V'].iter().enumerate() {
            b2c_rel.insert(b, i);
        }
        let seq_rel = compute_seq_stats(y_rel, 6, vec![b'.', b'0', b'a', b'=', b'U', b'V'], b2c_rel);
        let mut m_rel = DynModel::zeros(6, 1);
        m_rel.set_bigram_surface(&seq_rel, 9.0);
        let avg_r = 0.5 * (m_rel.k_yy[4][3] + m_rel.k_yy[5][3]);
        m_rel.k_yy[4][3] = avg_r;
        m_rel.k_yy[5][3] = avg_r;
        m_rel.k_hy[0][1] = -6.0;
        m_rel.k_hy[0][2] = 6.0;
        m_rel.k_hh[0][0] = 6.0;
        m_rel.b_h[0] = -3.0;
        m_rel.k_yh[4][0] = -10.0;
        m_rel.k_yh[5][0] = 10.0;
        m_rel.b_y[4] = 5.0;
        m_rel.b_y[5] = -5.0;
        m_rel.project_budget_l1(W_MAX_L1);
        let pclose_meta_u = eval_p_close(&m_rel, &seq_rel, &r_meta_id, &[4]);
        let pclose_meta_bloat = eval_p_close(&m_rel, &seq_rel, &r_meta_id, &[5, 0, 0]);

        println!("{:<22} | {:>8} | {:>8} | {:>8} | {:>10}", "Modèle Niv.2", "phi#(Id)", "phi#(Iso)", "min_iso", "Sortie ?");
        println!("{}", "-".repeat(66));
        println!(
            "{:<22} | {:>8.4} | {:>8.4} | {:>8.4} | {:>10}",
            "H_meta (relationnel)",
            r_meta_id.phi_sharp,
            r_meta_iso.phi_sharp,
            s_meta_min,
            format!("\"{}\"", seq.class_to_byte[pred_meta] as char)
        );
        println!(
            "{:<22} | {:>8.4} | {:>8.4} | {:>8.4} | {:>10}",
            "H_lookup (octets)",
            r_look_id.phi_sharp,
            r_look_iso.phi_sharp,
            s_look_min,
            format!("\"{}\"", seq.class_to_byte[pred_look] as char)
        );
        println!(
            "  P_close(H_meta) : \"V\"={:.4} | \"U\"(maj. surface)={:.4} | bloat={:.4} | tau_open={:.4}",
            pclose_meta_v, pclose_meta_u, pclose_meta_bloat, tau_meta
        );

        println!("\nVerdicts P2_RefHomology:");
        record(s_meta_min > s_look_min && r_look_iso.phi_sharp < 0.0, "T_iso tue H_lookup (< 0) et préserve H_meta", s_meta_min, s_look_min);
        record(pred_meta == c_v, "H_meta projette zéro-shot \"V\" (sans octets communs)", if pred_meta == c_v { 1.0 } else { 0.0 }, 1.0);
        record(pred_look != c_v, "Contrôle : H_lookup échoue sur la requête zéro-shot", if pred_look != c_v { 1.0 } else { 0.0 }, 1.0);
        record(pclose_meta_v > pclose_meta_u, "P_close(\"V\") > P_close(\"U\" pourtant 2x plus fréquent)", pclose_meta_v, pclose_meta_u);
        record(pclose_meta_v > pclose_meta_bloat, "P_close(\"V\") > P_close(Y_bloat)", pclose_meta_v, pclose_meta_bloat);
    }

    // ------------------------------------------------------------------------
    // BANC P3 : P3_NoisySelfExpl — Auto-explication globale (tau_open == 0)
    // ------------------------------------------------------------------------
    {
        let eff = b"001100110011#aMNcbMNdaXMNcbMNdaMNcbMNd";
        let seq = build_seq_data(eff);
        let (h_opt, _) = optimize_model_free(&build_p3_twomod(&seq), &[1.5, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let rep = eval_phi_sharp_excl(&h_opt, &seq);
        let tpm = h_opt.build_tpm();
        let complexes = precompute_autonomous_complexes(&tpm, &seq);
        let (pi_f, pi_u) = rollout_final_pis(&tpm, &complexes, &seq.y);
        let tau0 = compute_tau_open(&tpm, &complexes, &rep.eta_min_u, &seq, *seq.y.last().unwrap(), &pi_f, &pi_u);

        let unfolded = unfold_global(&h_opt, &seq, &rep);
        let unfolded_bytes = decode_classes(&unfolded, &seq);
        let unfolded_str = String::from_utf8_lossy(&unfolded_bytes).to_string();

        let mut copie_x5 = Vec::new();
        for _ in 0..5 {
            copie_x5.extend_from_slice(eff);
        }
        let skew_pad = b"001100110011001100110011001100110011001100110011#aMNcbMNdaMNcbMNd";

        println!(
            "\n=== P3_NoisySelfExpl | E = \"{}\" | phi#={:.4}, tau_open={:.4} ===",
            String::from_utf8_lossy(eff),
            rep.phi_sharp,
            tau0
        );
        println!("  Dépliement global auto H -> Y = \"{}\"", unfolded_str);
        println!("{:<28} | {:>8} | {:>8} | {:>8} | {:>8}", "Candidat Y", "P_expl", "F_proj", "C_trans", "C_min");
        println!("{}", "-".repeat(72));

        let cands: [(&str, &[u8]); 8] = [
            ("Y_unfold (auto purifié)", &unfolded_bytes),
            ("Y_vraie (2 mod propres)", b"001100110011#aMNcbMNdaMNcbMNd"),
            ("Y_copie (Y = E bruité)", eff),
            ("Y_copie_x5 (E répété 5x)", &copie_x5),
            ("Y_partiel (mod 1 seul)", b"001100110011001100110011"),
            ("Y_skew_pad (5x mod1 + mod2)", skew_pad),
            ("Y_ngram (index cassé)", b"00#11#aM#MN#Nc#bM#Nd#da#aX#XM"),
            ("Y_charabia", b"0a1M0N1c0b1d0X1#0a1M0N1c"),
        ];

        let mut sc: HashMap<&str, ExplReport> = HashMap::new();
        for &(lbl, bytes) in &cands {
            let er = eval_p_expl(&h_opt, &seq, &rep, bytes);
            println!(
                "{:<28} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4}",
                lbl, er.p_expl, er.f_proj, er.c_trans, er.c_min
            );
            sc.insert(lbl, er);
        }

        let pu = sc["Y_unfold (auto purifié)"].p_expl;
        let pv = sc["Y_vraie (2 mod propres)"].p_expl;
        println!("\nVerdicts P3_NoisySelfExpl:");
        record(tau0 <= 1e-6, "Effet clos détecté (tau_open == 0)", tau0, 0.0);
        record(!unfolded_bytes.contains(&b'X'), "Dépliement global auto purifie le bruit X", if !unfolded_bytes.contains(&b'X') { 1.0 } else { 0.0 }, 1.0);
        record(pu > sc["Y_copie (Y = E bruité)"].p_expl, "P_expl(Y_unfold) > P_expl(Y_copie)", pu, sc["Y_copie (Y = E bruité)"].p_expl);
        record(pu > sc["Y_copie_x5 (E répété 5x)"].p_expl, "P_expl(Y_unfold) > P_expl(Y_copie_x5, zéro MDL)", pu, sc["Y_copie_x5 (E répété 5x)"].p_expl);
        record(pu > sc["Y_partiel (mod 1 seul)"].p_expl, "P_expl(Y_unfold) > P_expl(Y_partiel / padding)", pu, sc["Y_partiel (mod 1 seul)"].p_expl);
        record(pu > sc["Y_ngram (index cassé)"].p_expl, "P_expl(Y_unfold) > P_expl(Y_ngram)", pu, sc["Y_ngram (index cassé)"].p_expl);
        record(pu > sc["Y_charabia"].p_expl, "P_expl(Y_unfold) > P_expl(Y_charabia)", pu, sc["Y_charabia"].p_expl);
        record(pv >= sc["Y_skew_pad (5x mod1 + mod2)"].p_expl - 1e-3, "Audit skew : Y_vraie >= Y_skew_pad (5x/1x)", pv, sc["Y_skew_pad (5x mod1 + mod2)"].p_expl);
    }

    println!("\n==========================================================================================================");
    println!(
        "BILAN GLOBAL FALSIFICATION Projection(H, E) : {}/{} ({})",
        passed_checks,
        total_checks,
        if all_pass {
            "TOUT PASSE"
        } else {
            "EXPLOIT DETECTE — VOIR LES FAIL CI-DESSUS"
        }
    );
    println!("==========================================================================================================");
}