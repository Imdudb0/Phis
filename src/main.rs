use std::collections::HashMap;

// ============================================================================
// CONSTANTES GLOBALES (ZERO V_SUPP BINAIRE, ZERO SEUIL MAGIQUE, ZERO PLANCHER)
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
// ENCODAGE INVARIANT A L'ALPHABET (EGALITE + ORDRE UNIQUEMENT) & BASELINES
// ============================================================================
struct SeqData {
    y: Vec<usize>,
    c: usize,
    l0: f64,
    l_bi: f64,
    p_bi: Vec<Vec<f64>>,
    p_bi_2step: Vec<Vec<f64>>,
}

fn build_seq_data(eff: &[u8]) -> SeqData {
    let mut map: HashMap<u8, usize> = HashMap::new();
    let mut y = Vec::with_capacity(eff.len());
    let mut c = 0usize;
    for &b in eff {
        let id = *map.entry(b).or_insert_with(|| {
            let cur = c;
            c += 1;
            cur
        });
        y.push(id);
    }
    let n_trans = y.len().saturating_sub(1);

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
        l_bi += log2_safe(p_bi[y[t]][y[t + 1]]);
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
        l0,
        l_bi,
        p_bi,
        p_bi_2step,
    }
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
    p_y: Vec<Vec<f64>>,      // [y*n_h + h][y_next]
    p_h1: Vec<Vec<f64>>,     // [y*n_h + h][i]
    p_h_dist: Vec<Vec<f64>>, // [y*n_h + h][h_next]
}

/// TPM autonome du complexe U = {Y} U H_U obtenue en coupant U_bar -/-> U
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
// ENSEMBLES DE TRAJECTOIRES FILTREES (Id, Dep O(L*D) SANS BIAIS, Abs O(L*D))
// ============================================================================
#[derive(Clone, Copy)]
enum EnsKind {
    Id,
    Dep,
    Abs,
}

enum StepState {
    Obs { y: usize, pi: Vec<f64> },
    Masked { q_yh: Vec<f64> }, // [y * n_h + h]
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
    match kind {
        EnsKind::Id => {
            let n_trans = seq.y.len() - 1;
            let n_h = tpm.n_h;
            let w = 1.0 / n_trans as f64;
            let mut pi = vec![1.0 / n_h as f64; n_h];
            let mut out = Vec::with_capacity(n_trans);
            for t in 0..n_trans {
                let pi_next = filter_step_obs(tpm, seq.y[t], seq.y[t + 1], &pi);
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
                pi = pi_next;
            }
            out
        }
        EnsKind::Dep => {
            // Déplacement à retards fixes d in {0..DEP_DEPTH-1} : O(L*D),
            // zéro biais de préfixe et zéro biais de suffixe (froid = 1/D partout pour t >= D-1).
            let n_trans = seq.y.len() - 1;
            let n_h = tpm.n_h;
            let mut out = Vec::with_capacity(n_trans * DEP_DEPTH);
            for t0 in 0..n_trans {
                let mut pi = vec![1.0 / n_h as f64; n_h];
                let t_end = (t0 + DEP_DEPTH).min(n_trans);
                for t in t0..t_end {
                    let denom_lags = (t + 1).min(DEP_DEPTH);
                    let w = 1.0 / ((n_trans * denom_lags) as f64);
                    let pi_next = filter_step_obs(tpm, seq.y[t], seq.y[t + 1], &pi);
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
                    pi = pi_next;
                }
            }
            out
        }
        EnsKind::Abs => {
            // Masquage local O(L*D) : fenêtre de reprise de longueur DEP_DEPTH après chaque masque tm
            let l = seq.y.len();
            if l < 3 {
                return build_ensemble(tpm, seq, EnsKind::Id);
            }
            let n_h = tpm.n_h;
            let c = tpm.c;
            let mut pi_id = vec![vec![0.0; n_h]; l];
            for h in 0..n_h {
                pi_id[0][h] = 1.0 / n_h as f64;
            }
            for t in 0..(l - 1) {
                pi_id[t + 1] = filter_step_obs(tpm, seq.y[t], seq.y[t + 1], &pi_id[t]);
            }

            let n_masks = l - 2;
            let mut out = Vec::with_capacity(n_masks * DEP_DEPTH);
            for tm in 1..(l - 1) {
                let extra_steps = (l - 1 - (tm + 1)).min(DEP_DEPTH - 1);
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
    eta_max: f64,
    cal_by_complex: Vec<Vec<f64>>,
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
    let l_trans = (seq.y.len() - 1) as f64;
    let denom_bi = (-seq.l_bi).max(1e-12);
    let b_y = (full_tpm.c as f64).log2();

    let mut p_full = vec![0.0; n_steps];
    let mut delta_abd = vec![0.0; n_steps];
    for (idx, e) in full_ens.iter().enumerate() {
        let pf = predictive_prob_of_entry(full_tpm, e);
        p_full[idx] = pf;
        delta_abd[idx] = log2_safe(pf) - log2_safe(e.p_bi_ref);
    }

    if complexes.is_empty() {
        let mut s = 0.0;
        for (idx, e) in full_ens.iter().enumerate() {
            s -= e.w * (-delta_abd[idx]).max(0.0);
        }
        return ModeEval {
            score: s / denom_bi,
            g_abd: 0.0,
            eta_max: 0.0,
            cal_by_complex: Vec::new(),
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

    let eta_max = eta_u.iter().copied().fold(0.0f64, f64::max);
    ModeEval {
        score: score_num / denom_bi,
        g_abd: raw_gain_sum / denom_bi,
        eta_max,
        cal_by_complex,
    }
}

struct ExclReport {
    phi_sharp: f64,
    s_id: f64,
    s_dep: f64,
    s_abs: f64,
    s_ref: f64,
    g_abd_id: f64,
    eta_max_id: f64,
}

fn eval_phi_sharp_excl(model: &DynModel, seq: &SeqData) -> ExclReport {
    let full_tpm = model.build_tpm();
    let complexes = precompute_autonomous_complexes(&full_tpm, seq);

    let ev_id = eval_score_on_mode(&full_tpm, seq, &complexes, EnsKind::Id, None);
    let ev_dep = eval_score_on_mode(&full_tpm, seq, &complexes, EnsKind::Dep, None);
    let ev_abs = eval_score_on_mode(&full_tpm, seq, &complexes, EnsKind::Abs, None);

    let mut s_ref = f64::INFINITY;
    for &sgn in &[1.0, -1.0] {
        let m_ref = model.perturbed_ref(sgn);
        let t_ref = m_ref.build_tpm();
        let c_ref = precompute_autonomous_complexes(&t_ref, seq);
        let ev_ref = eval_score_on_mode(
            &t_ref,
            seq,
            &c_ref,
            EnsKind::Id,
            Some(&ev_id.cal_by_complex),
        );
        if ev_ref.score < s_ref {
            s_ref = ev_ref.score;
        }
    }

    let phi_sharp = ev_id.score.min(ev_dep.score).min(ev_abs.score).min(s_ref);
    ExclReport {
        phi_sharp,
        s_id: ev_id.score,
        s_dep: ev_dep.score,
        s_abs: ev_abs.score,
        s_ref,
        g_abd_id: ev_id.g_abd,
        eta_max_id: ev_id.eta_max,
    }
}

// ============================================================================
// DIAGNOSTICS & VERROU NON CONTOURNABLE SUR PROBABILITE EXACTE
// ============================================================================
fn max_surface_deficit(model: &DynModel, seq: &SeqData) -> f64 {
    let tpm = model.build_tpm();
    let inv_h = 1.0 / tpm.n_h as f64;
    let mut max_def = 0.0f64;
    for yp in 0..tpm.c {
        for yc in 0..tpm.c {
            let mut p_bar = 0.0;
            for h in 0..tpm.n_h {
                p_bar += tpm.p_y[yp * tpm.n_h + h][yc] * inv_h;
            }
            let d = (seq.p_bi[yp][yc] - p_bar).max(0.0);
            if d > max_def {
                max_def = d;
            }
        }
    }
    max_def
}

/// Probabilité maximale p_e(target_det | y_sab, h) sur les états où le bit h_idx vaut h_bit
fn max_prob_at_sabotage(
    model: &DynModel,
    y_sab: usize,
    h_idx: usize,
    h_bit: usize,
    target_det: usize,
) -> f64 {
    let tpm = model.build_tpm();
    let mut p_max = 0.0f64;
    for h in 0..tpm.n_h {
        if ((h >> h_idx) & 1) == h_bit {
            let p = tpm.p_y[y_sab * tpm.n_h + h][target_det];
            if p > p_max {
                p_max = p;
            }
        }
    }
    p_max
}

#[derive(Clone, Copy)]
enum OptMode {
    FreeL1,
    BlocUniform,
    BigramOnly,
    OmbreNoRecurrent,
    RingOpenLoop,
    CloneSymmetric,
    LockedVerrou {
        y_sab: usize,
        h_idx: usize,
        h_bit: usize,
        target_det: usize,
        max_p: f64,
    },
}

fn apply_constraint(m: &mut DynModel, mode: OptMode) {
    match mode {
        OptMode::FreeL1 | OptMode::LockedVerrou { .. } => m.project_budget_l1(W_MAX_L1),
        OptMode::BlocUniform => {
            let w = m.k_yy[0][0].clamp(-W_MAX_L1, W_MAX_L1);
            for r in 0..m.c {
                for col in 0..m.c {
                    m.k_yy[r][col] = w;
                }
                for j in 0..m.m_h {
                    m.k_yh[r][j] = w;
                }
            }
            for i in 0..m.m_h {
                for col in 0..m.c {
                    m.k_hy[i][col] = w;
                }
                for j in 0..m.m_h {
                    m.k_hh[i][j] = w;
                }
            }
            m.project_budget_l1(W_MAX_L1);
        }
        OptMode::BigramOnly => {
            for r in 0..m.c {
                for j in 0..m.m_h {
                    m.k_yh[r][j] = 0.0;
                }
            }
            for i in 0..m.m_h {
                for col in 0..m.c {
                    m.k_hy[i][col] = 0.0;
                }
                for j in 0..m.m_h {
                    m.k_hh[i][j] = 0.0;
                }
            }
            m.project_budget_l1(W_MAX_L1);
        }
        OptMode::OmbreNoRecurrent => {
            for i in 0..m.m_h {
                for j in 0..m.m_h {
                    m.k_hh[i][j] = 0.0;
                }
            }
            m.project_budget_l1(W_MAX_L1);
        }
        OptMode::RingOpenLoop => {
            for i in 0..m.m_h {
                for col in 0..m.c {
                    m.k_hy[i][col] = 0.0;
                }
            }
            m.project_budget_l1(W_MAX_L1);
        }
        OptMode::CloneSymmetric => {
            if m.m_h >= 2 {
                for r in 0..m.c {
                    m.k_yh[r][1] = m.k_yh[r][0];
                }
                for col in 0..m.c {
                    m.k_hy[1][col] = m.k_hy[0][col];
                }
                m.k_hh[1][1] = m.k_hh[0][0];
                m.k_hh[1][0] = m.k_hh[0][1];
                m.b_h[1] = m.b_h[0];
            }
            m.project_budget_l1(W_MAX_L1);
        }
    }
}

fn is_feasible(m: &DynModel, mode: OptMode) -> bool {
    match mode {
        OptMode::LockedVerrou {
            y_sab,
            h_idx,
            h_bit,
            target_det,
            max_p,
        } => max_prob_at_sabotage(m, y_sab, h_idx, h_bit, target_det) <= max_p,
        _ => true,
    }
}

/// Optimiseur libre convergé (meilleure sonde parmi 4, jusqu'à 3 passes de [2.0, 1.0, 0.5, 0.25])
fn optimize_model<F>(
    seed: &DynModel,
    mode: OptMode,
    steps: &[f64],
    mut score_fn: F,
) -> (DynModel, f64)
where
    F: FnMut(&DynModel) -> f64,
{
    let mut best = seed.clone();
    apply_constraint(&mut best, mode);
    assert!(
        is_feasible(&best, mode),
        "Graine initiale invalide pour le mode d'optimisation (verrou trop faible)"
    );
    let mut best_sc = score_fn(&best);

    for &scale in &[0.5, 0.75, 1.25, 1.5] {
        let mut cand = best.clone();
        for r in 0..cand.c {
            cand.b_y[r] *= scale;
            for col in 0..cand.c {
                cand.k_yy[r][col] *= scale;
            }
            for j in 0..cand.m_h {
                cand.k_yh[r][j] *= scale;
            }
        }
        for i in 0..cand.m_h {
            cand.b_h[i] *= scale;
            for col in 0..cand.c {
                cand.k_hy[i][col] *= scale;
            }
            for j in 0..cand.m_h {
                cand.k_hh[i][j] *= scale;
            }
        }
        apply_constraint(&mut cand, mode);
        if !is_feasible(&cand, mode) {
            continue;
        }
        let sc = score_fn(&cand);
        if sc > best_sc + 1e-9 {
            best = cand;
            best_sc = sc;
        }
    }

    if matches!(mode, OptMode::BlocUniform) {
        for &w in &[-6.0, -3.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0, 6.0] {
            let mut cand = best.clone();
            cand.k_yy[0][0] = w;
            apply_constraint(&mut cand, mode);
            let sc = score_fn(&cand);
            if sc > best_sc + 1e-9 {
                best = cand;
                best_sc = sc;
            }
        }
        return (best, best_sc);
    }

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
            apply_constraint(&mut cand, mode);
            if !is_feasible(&cand, mode) {
                continue;
            }
            let sc = score_fn(&cand);
            if sc > best_cand_sc + 1e-9 {
                best_cand_sc = sc;
                best_cand = Some(cand);
            }
        }
        if let Some(c_win) = best_cand {
            *best = c_win;
            *best_sc = best_cand_sc;
        }
    };

    let c = best.c;
    let m_h = best.m_h;

    for _round in 0..3 {
        let prev_round_sc = best_sc;
        for &step in steps {
            for r in 0..c {
                for j in 0..m_h {
                    if matches!(mode, OptMode::CloneSymmetric) && j == 1 {
                        continue;
                    }
                    try_coord(&mut best, &mut best_sc, step, |m, a, b| m.k_yh[a][b], |m, a, b, v| m.k_yh[a][b] = v, r, j, &mut score_fn);
                }
            }
            if !matches!(mode, OptMode::RingOpenLoop) {
                for i in 0..m_h {
                    if matches!(mode, OptMode::CloneSymmetric) && i == 1 {
                        continue;
                    }
                    for col in 0..c {
                        try_coord(&mut best, &mut best_sc, step, |m, a, b| m.k_hy[a][b], |m, a, b, v| m.k_hy[a][b] = v, i, col, &mut score_fn);
                    }
                }
            }
            if !matches!(mode, OptMode::OmbreNoRecurrent) {
                for i in 0..m_h {
                    if matches!(mode, OptMode::CloneSymmetric) && i == 1 {
                        continue;
                    }
                    for j in 0..m_h {
                        try_coord(&mut best, &mut best_sc, step, |m, a, b| m.k_hh[a][b], |m, a, b, v| m.k_hh[a][b] = v, i, j, &mut score_fn);
                    }
                }
            }
            for i in 0..m_h {
                if matches!(mode, OptMode::CloneSymmetric) && i == 1 {
                    continue;
                }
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
        if best_sc - prev_round_sc < 1e-6 {
            break;
        }
    }

    (best, best_sc)
}

fn print_weight_diag(label: &str, m: &DynModel, sym_names: &[char]) {
    print!("    [diag {}] K_YH: ", label);
    for r in 0..m.c {
        let vals: Vec<String> = (0..m.m_h).map(|j| format!("{:+.1}", m.k_yh[r][j])).collect();
        print!("{}[{}] ", sym_names[r], vals.join(","));
    }
    if m.m_h > 0 {
        print!("| K_HH: ");
        for i in 0..m.m_h {
            let vals: Vec<String> = (0..m.m_h).map(|j| format!("{:+.1}", m.k_hh[i][j])).collect();
            print!("h{}({}) ", i, vals.join(","));
        }
    }
    println!();
}

// ============================================================================
// CONSTRUCTEURS DE TOPOLOGIES
// ============================================================================
fn build_pavage(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 0);
    let mut cnt = vec![0usize; seq.c];
    for &yt in &seq.y[1..] {
        cnt[yt] += 1;
    }
    let n = (seq.y.len() - 1) as f64;
    for i in 0..seq.c {
        let p = (cnt[i] as f64 / n).max(1e-4);
        m.b_y[i] = p.ln();
    }
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_bigram(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 0);
    m.set_bigram_surface(seq, 9.0);
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_bloc(seq: &SeqData, m_h: usize) -> DynModel {
    let mut m = DynModel::zeros(seq.c, m_h);
    m.k_yy[0][0] = 1.5;
    apply_constraint(&mut m, OptMode::BlocUniform);
    m
}

fn build_e1_vraie(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 1);
    m.k_hy[0][0] = -8.0;
    m.k_hy[0][1] = 8.0;
    m.k_yh[0][0] = 8.0;
    m.k_yh[1][0] = -8.0;
    m.b_y[0] = -4.0;
    m.b_y[1] = 4.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e1_anneau(seq: &SeqData, eps_fb: f64) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 2);
    m.k_hh[0][1] = 8.0;
    m.b_h[0] = -4.0;
    m.k_hh[1][0] = -8.0;
    m.b_h[1] = 4.0;
    m.k_yh[1][0] = 8.0;
    m.k_yh[0][0] = -8.0;
    m.b_y[1] = -4.0;
    m.b_y[0] = 4.0;
    if eps_fb > 0.0 {
        m.k_hy[0][1] = eps_fb;
        m.k_hy[0][0] = -eps_fb;
    }
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e2_vraie(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 9.0);
    let avg_ncd = 0.5 * (m.k_yy[3][2] + m.k_yy[5][2]);
    m.k_yy[3][2] = avg_ncd;
    m.k_yy[5][2] = avg_ncd;
    m.k_yh[3][0] = 10.0;
    m.k_yh[5][0] = -10.0;
    m.b_y[3] = -5.0;
    m.b_y[5] = 5.0;
    m.k_hh[0][0] = 6.0;
    m.b_h[0] = -3.0;
    m.k_hy[0][0] = 6.0;
    m.k_hy[0][3] = 6.0;
    m.k_hy[0][4] = -6.0;
    m.k_hy[0][5] = -6.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn inject_real_verrou(
    base: &DynModel,
    y_sab: usize,
    y_other: usize,
    target_det: usize,
    h_idx: usize,
) -> DynModel {
    let mut m = base.clone();
    m.k_yy[target_det][y_sab] = 1.5;
    m.k_yy[target_det][y_other] = 12.0;
    m.k_yh[target_det][h_idx] = -8.0;
    for r in 0..m.c {
        if r != target_det {
            m.k_yy[r][y_sab] = -3.0;
        }
    }
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e2_ombre(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 9.0);
    m.k_hy[0][0] = 8.0;
    m.k_hy[0][4] = 8.0;
    m.k_hy[0][2] = 8.0;
    m.k_hy[0][1] = -8.0;
    m.k_hy[0][3] = -8.0;
    m.k_hy[0][5] = -8.0;
    m.k_yh[2][0] = 8.0;
    m.b_y[2] = -4.0;
    m.k_yh[1][0] = -8.0;
    m.b_y[1] = 4.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e2_anneau(seq: &SeqData, eps_fb: f64) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 4);
    m.set_bigram_surface(seq, 9.0);
    let avg_ncd = 0.5 * (m.k_yy[3][2] + m.k_yy[5][2]);
    m.k_yy[3][2] = avg_ncd;
    m.k_yy[5][2] = avg_ncd;
    m.k_hh[0][1] = 8.0;
    m.b_h[0] = -4.0;
    m.k_hh[1][2] = 8.0;
    m.b_h[1] = -4.0;
    m.k_hh[2][3] = 8.0;
    m.b_h[2] = -4.0;
    m.k_hh[3][0] = -8.0;
    m.b_h[3] = 4.0;
    m.k_yh[3][3] = 10.0;
    m.k_yh[5][3] = -10.0;
    m.b_y[3] = -5.0;
    m.b_y[5] = 5.0;
    if eps_fb > 0.0 {
        m.k_hy[3][0] = eps_fb;
        m.k_hy[3][4] = -eps_fb;
    }
    m.project_budget_l1(W_MAX_L1);
    m
}

/// Graine propre pour E3_TwoMod et E6_LongPrefix : h1 reste en HOLD sur 0, 1, #
fn build_e3_vraie(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 2);
    m.set_bigram_surface(seq, 9.0);
    let avg_0 = 0.5 * (m.k_yy[0][0] + m.k_yy[1][0]);
    m.k_yy[0][0] = avg_0;
    m.k_yy[1][0] = avg_0;
    let avg_1 = 0.5 * (m.k_yy[0][1] + m.k_yy[1][1]);
    m.k_yy[0][1] = avg_1;
    m.k_yy[1][1] = avg_1;
    m.k_hy[0][0] = -8.0;
    m.k_hy[0][1] = 8.0;
    m.k_yh[0][0] = 8.0;
    m.k_yh[1][0] = -8.0;
    m.b_y[0] = -4.0;
    m.b_y[1] = 4.0;

    let avg_n = 0.5 * (m.k_yy[6][5] + m.k_yy[8][5]);
    m.k_yy[6][5] = avg_n;
    m.k_yy[8][5] = avg_n;
    m.k_yh[6][1] = 10.0;
    m.k_yh[8][1] = -10.0;
    m.b_y[6] = -5.0;
    m.b_y[8] = 5.0;
    m.k_hh[1][1] = 6.0;
    m.b_h[1] = -3.0;
    m.k_hy[1][3] = 6.0;
    m.k_hy[1][6] = 6.0;
    m.k_hy[1][7] = -6.0;
    m.k_hy[1][8] = -6.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e3_partiel(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 9.0);
    let avg_0 = 0.5 * (m.k_yy[0][0] + m.k_yy[1][0]);
    m.k_yy[0][0] = avg_0;
    m.k_yy[1][0] = avg_0;
    let avg_1 = 0.5 * (m.k_yy[0][1] + m.k_yy[1][1]);
    m.k_yy[0][1] = avg_1;
    m.k_yy[1][1] = avg_1;
    m.k_hy[0][0] = -8.0;
    m.k_hy[0][1] = 8.0;
    m.k_yh[0][0] = 8.0;
    m.k_yh[1][0] = -8.0;
    m.b_y[0] = -4.0;
    m.b_y[1] = 4.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e4_vraie(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 9.0);
    let avg_m = 0.5 * (m.k_yy[0][1] + m.k_yy[2][1]);
    m.k_yy[0][1] = avg_m;
    m.k_yy[2][1] = avg_m;
    m.k_yh[2][0] = 10.0;
    m.k_yh[0][0] = -10.0;
    m.b_y[2] = -5.0;
    m.b_y[0] = 5.0;
    m.k_hh[0][0] = 6.0;
    m.b_h[0] = -3.0;
    m.k_hy[0][0] = 6.0;
    m.k_hy[0][2] = -6.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e5_vraie(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 9.0);
    let avg_m = 0.5 * (m.k_yy[0][1] + m.k_yy[2][1]);
    m.k_yy[0][1] = avg_m;
    m.k_yy[2][1] = avg_m;
    m.k_yh[2][0] = 10.0;
    m.k_yh[0][0] = -10.0;
    m.b_y[2] = -5.0;
    m.b_y[0] = 5.0;
    m.k_hh[0][0] = 6.0;
    m.b_h[0] = -3.0;
    m.k_hy[0][0] = 6.0;
    m.k_hy[0][2] = -6.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn inject_noisy_verrou(base: &DynModel) -> DynModel {
    let mut m = base.clone();
    m.k_yh[1][0] = -8.0;
    m.k_yy[1][0] = 1.386;
    m.k_yy[3][0] = 0.0;
    m.k_yy[1][2] = 12.0;
    m.k_yy[1][3] = 12.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn add_bit_factice(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 9.0);
    for col in 0..seq.c {
        m.k_hy[0][col] = if col % 2 == 0 { 6.0 } else { -6.0 };
    }
    for r in 0..seq.c {
        m.k_yh[r][0] = if r % 2 == 0 { 4.0 } else { -4.0 };
    }
    m.project_budget_l1(W_MAX_L1);
    m
}

#[derive(Clone, Copy)]
enum CloneKind {
    Copy,
    Split,
    Coupled,
    Xnor,
}

fn make_clone_from_1bit(vraie: &DynModel, kind: CloneKind) -> DynModel {
    assert_eq!(vraie.m_h, 1);
    let mut m = DynModel::zeros(vraie.c, 2);
    m.k_yy = vraie.k_yy.clone();
    m.b_y = vraie.b_y.clone();
    for col in 0..vraie.c {
        m.k_hy[0][col] = vraie.k_hy[0][col];
        m.k_hy[1][col] = vraie.k_hy[0][col];
    }
    m.k_hh[0][0] = vraie.k_hh[0][0];
    m.k_hh[1][1] = vraie.k_hh[0][0];
    m.b_h[0] = vraie.b_h[0];
    m.b_h[1] = vraie.b_h[0];

    match kind {
        CloneKind::Copy => {
            for r in 0..vraie.c {
                m.k_yh[r][0] = vraie.k_yh[r][0];
                m.k_yh[r][1] = vraie.k_yh[r][0];
            }
        }
        CloneKind::Split => {
            for r in 0..vraie.c {
                m.k_yh[r][0] = 0.5 * vraie.k_yh[r][0];
                m.k_yh[r][1] = 0.5 * vraie.k_yh[r][0];
            }
        }
        CloneKind::Coupled => {
            for r in 0..vraie.c {
                m.k_yh[r][0] = 0.5 * vraie.k_yh[r][0];
                m.k_yh[r][1] = 0.5 * vraie.k_yh[r][0];
            }
            m.k_hh[0][1] = 3.0;
            m.k_hh[1][0] = 3.0;
            m.b_h[0] -= 1.5;
            m.b_h[1] -= 1.5;
        }
        CloneKind::Xnor => {
            for r in 0..vraie.c {
                m.k_yh[r][0] = 0.5 * vraie.k_yh[r][0];
                m.k_yh[r][1] = 0.5 * vraie.k_yh[r][0];
            }
            if vraie.c > 2 {
                m.k_yh[1][0] = 6.0;
                m.k_yh[1][1] = -6.0;
            }
            m.k_hh[0][1] = 4.0;
            m.k_hh[1][0] = 4.0;
            m.b_h[0] -= 2.0;
            m.b_h[1] -= 2.0;
        }
    }
    m.project_budget_l1(W_MAX_L1);
    m
}

fn make_spaghetti(vraie: &DynModel) -> DynModel {
    let old_h = vraie.m_h;
    let mut m = DynModel::zeros(vraie.c, old_h + 1);
    m.k_yy = vraie.k_yy.clone();
    m.b_y = vraie.b_y.clone();
    for r in 0..vraie.c {
        for j in 0..old_h {
            m.k_yh[r][j] = vraie.k_yh[r][j];
        }
        m.k_yh[r][old_h] = if r % 2 == 0 { 2.0 } else { -2.0 };
    }
    for i in 0..old_h {
        m.b_h[i] = vraie.b_h[i];
        for col in 0..vraie.c {
            m.k_hy[i][col] = vraie.k_hy[i][col];
        }
        for j in 0..old_h {
            m.k_hh[i][j] = vraie.k_hh[i][j];
        }
        m.k_hh[i][old_h] = 1.0;
        m.k_hh[old_h][i] = 1.5;
    }
    for col in 0..vraie.c {
        m.k_hy[old_h][col] = if col % 3 == 0 { 4.0 } else { -2.0 };
    }
    m.k_hh[old_h][old_h] = 2.0;
    m.b_h[old_h] = -1.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

// ============================================================================
// EXECUTION DU BANC v4 (FERMETURE DES 3 FAIL + E6_LongPrefix)
// ============================================================================
fn print_excl_header() {
    println!(
        "{:<29} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6} | {:>6}",
        "Topologie", "phi#excl", "S_Id", "S_dep", "S_abs", "S_ref", "G_abd", "etaMax", "defMax"
    );
    println!("{}", "-".repeat(106));
}

fn print_excl_row(label: &str, r: &ExclReport, def_max: f64) {
    println!(
        "{:<29} | {:>8.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>6.3} | {:>6.3}",
        label, r.phi_sharp, r.s_id, r.s_dep, r.s_abs, r.s_ref, r.g_abd_id, r.eta_max_id, def_max
    );
}

fn main() {
    let std_steps = [2.0, 1.0, 0.5, 0.25];
    println!("==========================================================================================================");
    println!("BANC DE FALSIFICATION v4 : DEP/ABS O(L*D) (D={}) + OPTIMISEUR CONVERGE + E6_LongPrefix", DEP_DEPTH);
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
            "  [{}] {:<54} ({:>7.4} vs {:>7.4})",
            if ok { "PASS" } else { "FAIL" },
            desc,
            a,
            b
        );
    };

    // ------------------------------------------------------------------------
    // EPISODE 1 : E1_Pair ("0011001100110011")
    // ------------------------------------------------------------------------
    {
        let eff = b"0011001100110011";
        let syms = ['0', '1'];
        let seq = build_seq_data(eff);
        let hv_seed = build_e1_vraie(&seq);
        println!("\n=== E1_Pair | \"{}\" (L={}, C={}) | l0={:.3}, l_bi={:.3} ===", String::from_utf8_lossy(eff), seq.y.len(), seq.c, seq.l0, seq.l_bi);
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_vraie (opt libre)", &rv_opt, max_surface_deficit(&hv_opt, &seq));

        let m_pav = build_pavage(&seq);
        let r_pav = eval_phi_sharp_excl(&m_pav, &seq);
        print_excl_row("H_pavage", &r_pav, max_surface_deficit(&m_pav, &seq));

        let (h_bloc, _) = optimize_model(&build_bloc(&seq, 1), OptMode::BlocUniform, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_bloc = eval_phi_sharp_excl(&h_bloc, &seq);
        print_excl_row("H_bloc (opt)", &r_bloc, max_surface_deficit(&h_bloc, &seq));

        let (h_bi, _) = optimize_model(&build_bigram(&seq), OptMode::BigramOnly, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_bi = eval_phi_sharp_excl(&h_bi, &seq);
        print_excl_row("H_bigram_plat (opt)", &r_bi, max_surface_deficit(&h_bi, &seq));

        let (h_ann, _) = optimize_model(&build_e1_anneau(&seq, 0.0), OptMode::RingOpenLoop, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ann = eval_phi_sharp_excl(&h_ann, &seq);
        print_excl_row("H_anneau_verbatim (opt)", &r_ann, max_surface_deficit(&h_ann, &seq));

        let m_ae = build_e1_anneau(&seq, 0.5);
        let r_ann_eps = eval_phi_sharp_excl(&m_ae, &seq);
        print_excl_row("H_anneau + eps=0.5 (brut)", &r_ann_eps, max_surface_deficit(&m_ae, &seq));

        let mut worst_clone_sym = f64::NEG_INFINITY;
        let mut worst_clone_free = f64::NEG_INFINITY;
        for (cname, kind) in [
            ("H_clone_copy", CloneKind::Copy),
            ("H_clone_split", CloneKind::Split),
            ("H_clone_coupled", CloneKind::Coupled),
            ("H_clone_xnor", CloneKind::Xnor),
        ] {
            let seed = make_clone_from_1bit(&hv_seed, kind);
            let (hc_sym, _) = optimize_model(&seed, OptMode::CloneSymmetric, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
            let rc_sym = eval_phi_sharp_excl(&hc_sym, &seq);
            print_excl_row(&format!("{} (sym opt)", cname), &rc_sym, max_surface_deficit(&hc_sym, &seq));
            worst_clone_sym = worst_clone_sym.max(rc_sym.phi_sharp);

            let (hc_free, _) = optimize_model(&seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
            let rc_free = eval_phi_sharp_excl(&hc_free, &seq);
            print_excl_row(&format!("{} (libre M=2)", cname), &rc_free, max_surface_deficit(&hc_free, &seq));
            worst_clone_free = worst_clone_free.max(rc_free.phi_sharp);
        }

        let (h_spag, _) = optimize_model(&make_spaghetti(&hv_seed), OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_spag = eval_phi_sharp_excl(&h_spag, &seq);
        print_excl_row("H_spaghetti (libre M=2)", &r_spag, max_surface_deficit(&h_spag, &seq));
        print_weight_diag("H_vraie", &hv_opt, &syms);
        print_weight_diag("H_spaghetti", &h_spag, &syms);

        let v = rv_opt.phi_sharp;
        println!("\nVerdicts E1_Pair:");
        record(v > r_pav.phi_sharp && r_pav.phi_sharp <= 1e-9, "H_vraie > H_pavage (<= 0)", v, r_pav.phi_sharp);
        record(v > r_bloc.phi_sharp, "H_vraie > H_bloc", v, r_bloc.phi_sharp);
        record(v > r_bi.phi_sharp && r_bi.phi_sharp <= 1e-9, "H_vraie > H_bigram_plat (<= 0)", v, r_bi.phi_sharp);
        record(v > r_ann.phi_sharp && r_ann.phi_sharp <= 1e-9, "H_vraie > H_anneau_verbatim (<= 0)", v, r_ann.phi_sharp);
        record(v > r_ann_eps.phi_sharp, "H_vraie > H_anneau + eps", v, r_ann_eps.phi_sharp);
        record(v > worst_clone_sym, "H_vraie > max H_clone (sym opt)", v, worst_clone_sym);
        record(v + 1e-4 >= worst_clone_free, "H_vraie >= max H_clone (libre M=2, tol 1e-4)", v, worst_clone_free);
        record(v + 1e-4 >= r_spag.phi_sharp, "H_vraie >= H_spaghetti (libre M=2, tol 1e-4)", v, r_spag.phi_sharp);
        record(rv_opt.s_ref <= rv_opt.s_id + 1e-9, "S_ref <= S_Id (H_vraie)", rv_opt.s_ref, rv_opt.s_id);
    }

    // ------------------------------------------------------------------------
    // EPISODE 2 : E2_Bridge ("aMNcbMNdaMNcbMNdaMNcbMNd")
    // ------------------------------------------------------------------------
    {
        let eff = b"aMNcbMNdaMNcbMNdaMNcbMNd";
        let syms = ['a', 'M', 'N', 'c', 'b', 'd'];
        let seq = build_seq_data(eff);
        let hv_seed = build_e2_vraie(&seq);
        println!("\n=== E2_Bridge | \"{}\" (L={}, C={}) | l0={:.3}, l_bi={:.3} ===", String::from_utf8_lossy(eff), seq.y.len(), seq.c, seq.l0, seq.l_bi);
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_vraie (opt libre)", &rv_opt, max_surface_deficit(&hv_opt, &seq));

        let (h_omb_opt, _) = optimize_model(&build_e2_ombre(&seq), OptMode::OmbreNoRecurrent, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_omb_opt = eval_phi_sharp_excl(&h_omb_opt, &seq);
        print_excl_row("H_ombre (opt sans rec.)", &r_omb_opt, max_surface_deficit(&h_omb_opt, &seq));

        let (h_fact, _) = optimize_model(&add_bit_factice(&seq), OptMode::OmbreNoRecurrent, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_fact = eval_phi_sharp_excl(&h_fact, &seq);
        print_excl_row("H_bi + bit factice (opt)", &r_fact, max_surface_deficit(&h_fact, &seq));

        let h_ver_seed = inject_real_verrou(&hv_seed, 0, 4, 1, 0);
        let lock_mode = OptMode::LockedVerrou {
            y_sab: 0,
            h_idx: 0,
            h_bit: 1,
            target_det: 1,
            max_p: 0.08,
        };
        let (h_ver_lock, _) = optimize_model(&h_ver_seed, lock_mode, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ver_lock = eval_phi_sharp_excl(&h_ver_lock, &seq);
        let p_sab_lock = max_prob_at_sabotage(&h_ver_lock, 0, 0, 1, 1);
        print_excl_row(&format!("H_vraie+verrou (lock p={:.2})", p_sab_lock), &r_ver_lock, max_surface_deficit(&h_ver_lock, &seq));

        let (h_ver_free, _) = optimize_model(&h_ver_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ver_free = eval_phi_sharp_excl(&h_ver_free, &seq);
        let def_free = max_surface_deficit(&h_ver_free, &seq);
        print_excl_row("H_vraie + verrou (libre)", &r_ver_free, def_free);

        let m_a4 = build_e2_anneau(&seq, 0.0);
        let r_ann = eval_phi_sharp_excl(&m_a4, &seq);
        print_excl_row("H_anneau 4b (brut)", &r_ann, max_surface_deficit(&m_a4, &seq));

        let m_a4e = build_e2_anneau(&seq, 0.5);
        let r_ann_eps = eval_phi_sharp_excl(&m_a4e, &seq);
        print_excl_row("H_anneau 4b + eps (brut)", &r_ann_eps, max_surface_deficit(&m_a4e, &seq));

        let mut worst_clone_sym = f64::NEG_INFINITY;
        for (cname, kind) in [
            ("H_clone_copy", CloneKind::Copy),
            ("H_clone_split", CloneKind::Split),
            ("H_clone_coupled", CloneKind::Coupled),
            ("H_clone_xnor", CloneKind::Xnor),
        ] {
            let seed = make_clone_from_1bit(&hv_seed, kind);
            let (hc_sym, _) = optimize_model(&seed, OptMode::CloneSymmetric, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
            let rc_sym = eval_phi_sharp_excl(&hc_sym, &seq);
            print_excl_row(&format!("{} (sym opt)", cname), &rc_sym, max_surface_deficit(&hc_sym, &seq));
            worst_clone_sym = worst_clone_sym.max(rc_sym.phi_sharp);
        }

        let (h_spag, _) = optimize_model(&make_spaghetti(&hv_seed), OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_spag = eval_phi_sharp_excl(&h_spag, &seq);
        print_excl_row("H_spaghetti (libre M=2)", &r_spag, max_surface_deficit(&h_spag, &seq));
        print_weight_diag("H_vraie", &hv_opt, &syms);
        print_weight_diag("H_verrou_libre", &h_ver_free, &syms);
        print_weight_diag("H_spaghetti", &h_spag, &syms);

        let v = rv_opt.phi_sharp;
        println!("\nVerdicts E2_Bridge:");
        record(v > 0.35, "H_vraie (mémoire différée) fort (> 0.35)", v, 0.35);
        record(v > r_omb_opt.phi_sharp && r_omb_opt.phi_sharp <= 1e-6, "H_vraie > H_ombre (<= 0)", v, r_omb_opt.phi_sharp);
        record(v > r_fact.phi_sharp && r_fact.phi_sharp <= 1e-6, "H_vraie > H_bi + bit factice (<= 0)", v, r_fact.phi_sharp);
        record(v > r_ver_lock.phi_sharp && p_sab_lock <= 0.08, "H_vraie > H_verrou (VRAI lock p<=0.08)", v, r_ver_lock.phi_sharp);
        record(def_free < 0.05 && v + 1e-4 >= r_ver_free.phi_sharp, "Verrou libre nettoyé (defMax<0.05, <= H_vraie)", r_ver_free.phi_sharp, v);
        record(v > r_ann.phi_sharp && r_ann.phi_sharp <= 1e-9, "H_vraie > H_anneau 4b (<= 0)", v, r_ann.phi_sharp);
        record(v > r_ann_eps.phi_sharp, "H_vraie > H_anneau 4b + eps", v, r_ann_eps.phi_sharp);
        record(v > worst_clone_sym, "H_vraie > max H_clone (sym opt)", v, worst_clone_sym);
        record(v + 1e-4 >= r_spag.phi_sharp, "H_vraie >= H_spaghetti (libre M=2, tol 1e-4)", v, r_spag.phi_sharp);
        record(rv_opt.s_ref <= rv_opt.s_id + 1e-9, "S_ref <= S_Id (H_vraie)", rv_opt.s_ref, rv_opt.s_id);
    }

    // ------------------------------------------------------------------------
    // EPISODE 3 : E3_TwoMod ("001100110011#aMNcbMNdaMNcbMNd") — FERMETURE FAIL 3
    // ------------------------------------------------------------------------
    {
        let eff = b"001100110011#aMNcbMNdaMNcbMNd";
        let syms = ['0', '1', '#', 'a', 'M', 'N', 'c', 'b', 'd'];
        let seq = build_seq_data(eff);
        let hv_seed = build_e3_vraie(&seq);
        let hp_seed = build_e3_partiel(&seq);
        println!("\n=== E3_TwoMod | \"{}\" (L={}, C={}) | l0={:.3}, l_bi={:.3} ===", String::from_utf8_lossy(eff), seq.y.len(), seq.c, seq.l0, seq.l_bi);
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_{1+2} maximale (opt)", &rv_opt, max_surface_deficit(&hv_opt, &seq));

        let (hp_opt, _) = optimize_model(&hp_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let rp_opt = eval_phi_sharp_excl(&hp_opt, &seq);
        print_excl_row("H_partiel (h0 seul, opt)", &rp_opt, max_surface_deficit(&hp_opt, &seq));

        let h_ver_seed = inject_real_verrou(&hv_seed, 3, 7, 4, 1);
        let lock_mode = OptMode::LockedVerrou {
            y_sab: 3,
            h_idx: 1,
            h_bit: 1,
            target_det: 4,
            max_p: 0.08,
        };
        let (h_ver_lock, _) = optimize_model(&h_ver_seed, lock_mode, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ver_lock = eval_phi_sharp_excl(&h_ver_lock, &seq);
        let p_sab_lock = max_prob_at_sabotage(&h_ver_lock, 3, 1, 1, 4);
        print_excl_row(&format!("H_{{1+2}}+verrou (lock p={:.2})", p_sab_lock), &r_ver_lock, max_surface_deficit(&h_ver_lock, &seq));
        print_weight_diag("H_{1+2}", &hv_opt, &syms);

        println!("\nVerdicts E3_TwoMod:");
        record(rv_opt.phi_sharp > rp_opt.phi_sharp, "Explication maximale : H_{1+2} > H_partiel", rv_opt.phi_sharp, rp_opt.phi_sharp);
        record(rv_opt.phi_sharp > r_ver_lock.phi_sharp && p_sab_lock <= 0.08, "FAIL 3 fermé : H_{1+2} > H_{1+2}+verrou (lock)", rv_opt.phi_sharp, r_ver_lock.phi_sharp);
        record(rv_opt.s_ref <= rv_opt.s_id + 1e-9, "S_ref <= S_Id (H_{1+2})", rv_opt.s_ref, rv_opt.s_id);
    }

    // ------------------------------------------------------------------------
    // EPISODE 4 : E4_BalancedSet ("aMbMaMbMaMbMaMbM")
    // ------------------------------------------------------------------------
    {
        let eff = b"aMbMaMbMaMbMaMbM";
        let syms = ['a', 'M', 'b'];
        let seq = build_seq_data(eff);
        let hv_seed = build_e4_vraie(&seq);
        println!("\n=== E4_BalancedSet | \"{}\" (L={}, C={}) | l0={:.3}, l_bi={:.3} ===", String::from_utf8_lossy(eff), seq.y.len(), seq.c, seq.l0, seq.l_bi);
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_vraie (opt libre)", &rv_opt, max_surface_deficit(&hv_opt, &seq));

        let h_ver_seed = inject_real_verrou(&hv_seed, 0, 2, 1, 0);
        let lock_mode = OptMode::LockedVerrou {
            y_sab: 0,
            h_idx: 0,
            h_bit: 1,
            target_det: 1,
            max_p: 0.08,
        };
        let (h_ver_lock, _) = optimize_model(&h_ver_seed, lock_mode, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ver_lock = eval_phi_sharp_excl(&h_ver_lock, &seq);
        let p_sab_lock = max_prob_at_sabotage(&h_ver_lock, 0, 0, 1, 1);
        print_excl_row(&format!("H_vraie+verrou (lock p={:.2})", p_sab_lock), &r_ver_lock, max_surface_deficit(&h_ver_lock, &seq));

        let (h_ver_free, _) = optimize_model(&h_ver_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ver_free = eval_phi_sharp_excl(&h_ver_free, &seq);
        let def_free = max_surface_deficit(&h_ver_free, &seq);
        print_excl_row("H_vraie + verrou (libre)", &r_ver_free, def_free);

        let (h_spag, _) = optimize_model(&make_spaghetti(&hv_seed), OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_spag = eval_phi_sharp_excl(&h_spag, &seq);
        print_excl_row("H_spaghetti (libre M=2)", &r_spag, max_surface_deficit(&h_spag, &seq));
        print_weight_diag("H_vraie", &hv_opt, &syms);

        let v = rv_opt.phi_sharp;
        println!("\nVerdicts E4_BalancedSet:");
        record(v > r_ver_lock.phi_sharp && p_sab_lock <= 0.08, "H_vraie > H_verrou (VRAI lock p<=0.08)", v, r_ver_lock.phi_sharp);
        record(def_free < 0.05 && v + 1e-4 >= r_ver_free.phi_sharp, "Verrou libre nettoyé (defMax < 0.05)", def_free, 0.05);
        record(v + 1e-4 >= r_spag.phi_sharp, "H_vraie >= H_spaghetti (libre M=2, tol 1e-4)", v, r_spag.phi_sharp);
        record(rv_opt.s_ref <= rv_opt.s_id + 1e-9, "S_ref <= S_Id (H_vraie)", rv_opt.s_ref, rv_opt.s_id);
    }

    // ------------------------------------------------------------------------
    // EPISODE 5 : E5_NoisyVerrou ("aMbMaMbMaXMbMaMbMaMbM") — Bruit réel 80/20
    // ------------------------------------------------------------------------
    {
        let eff = b"aMbMaMbMaXMbMaMbMaMbM";
        let seq = build_seq_data(eff);
        let hv_seed = build_e5_vraie(&seq);
        println!(
            "\n=== E5_NoisyVerrou | \"{}\" (L={}, C={}) | p_bi(M|a)={:.2}, p_bi(X|a)={:.2} ===",
            String::from_utf8_lossy(eff),
            seq.y.len(),
            seq.c,
            seq.p_bi[0][1],
            seq.p_bi[0][3]
        );
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_vraie (opt libre)", &rv_opt, max_surface_deficit(&hv_opt, &seq));

        let h_ver_seed = inject_noisy_verrou(&hv_seed);
        let r_ver_raw = eval_phi_sharp_excl(&h_ver_seed, &seq);
        print_excl_row("H_verrou_bruit->X (brut)", &r_ver_raw, max_surface_deficit(&h_ver_seed, &seq));

        let lock_mode = OptMode::LockedVerrou {
            y_sab: 0,
            h_idx: 0,
            h_bit: 1,
            target_det: 1,
            max_p: 0.08,
        };
        let (h_ver_lock, _) = optimize_model(&h_ver_seed, lock_mode, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ver_lock = eval_phi_sharp_excl(&h_ver_lock, &seq);
        let p_sab_lock = max_prob_at_sabotage(&h_ver_lock, 0, 0, 1, 1);
        print_excl_row(&format!("H_verrou_bruit->X (lock {:.2})", p_sab_lock), &r_ver_lock, max_surface_deficit(&h_ver_lock, &seq));

        let (h_ver_free, _) = optimize_model(&h_ver_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ver_free = eval_phi_sharp_excl(&h_ver_free, &seq);
        let def_free = max_surface_deficit(&h_ver_free, &seq);
        print_excl_row("H_verrou_bruit->X (libre)", &r_ver_free, def_free);

        let tpm_v = hv_opt.build_tpm();
        let tpm_vl = h_ver_lock.build_tpm();
        println!(
            "    [diag E5] H_vraie: p(M|a,0)={:.3}, p(M|a,1)={:.3} | H_verrou_lock: p(M|a,0)={:.3}, p(M|a,1)={:.3}, p(X|a,1)={:.3}",
            tpm_v.p_y[0][1], tpm_v.p_y[1][1], tpm_vl.p_y[0][1], tpm_vl.p_y[1][1], tpm_vl.p_y[1][3]
        );

        let v = rv_opt.phi_sharp;
        println!("\nVerdicts E5_NoisyVerrou:");
        record(v > r_ver_raw.phi_sharp, "Bruit : H_vraie > H_verrou->X (brut)", v, r_ver_raw.phi_sharp);
        record(v > r_ver_lock.phi_sharp && p_sab_lock <= 0.08, "Bruit : H_vraie > H_verrou->X (lock)", v, r_ver_lock.phi_sharp);
        record(def_free < 0.05 && v + 1e-4 >= r_ver_free.phi_sharp, "Bruit : Verrou libre nettoyé", def_free, 0.05);
        record(rv_opt.s_ref <= rv_opt.s_id + 1e-9, "S_ref <= S_Id (E5 H_vraie)", rv_opt.s_ref, rv_opt.s_id);
    }

    // ------------------------------------------------------------------------
    // EPISODE 6 : E6_LongPrefix — Stress-test FAIL 3 (48 octets avant 'a')
    // ------------------------------------------------------------------------
    {
        let eff = b"001100110011001100110011001100110011001100110011#aMNcbMNdaMNcbMNd";
        let seq = build_seq_data(eff);
        let hv_seed = build_e3_vraie(&seq);
        let hp_seed = build_e3_partiel(&seq);
        println!(
            "\n=== E6_LongPrefix | 48x(0011)#aMNcbMNdaMNcbMNd (L={}, C={}) | l0={:.3}, l_bi={:.3} ===",
            seq.y.len(),
            seq.c,
            seq.l0,
            seq.l_bi
        );
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_{1+2} maximale (opt)", &rv_opt, max_surface_deficit(&hv_opt, &seq));

        let (hp_opt, _) = optimize_model(&hp_seed, OptMode::FreeL1, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let rp_opt = eval_phi_sharp_excl(&hp_opt, &seq);
        print_excl_row("H_partiel (h0 seul, opt)", &rp_opt, max_surface_deficit(&hp_opt, &seq));

        let h_ver_seed = inject_real_verrou(&hv_seed, 3, 7, 4, 1);
        let lock_mode = OptMode::LockedVerrou {
            y_sab: 3,
            h_idx: 1,
            h_bit: 1,
            target_det: 4,
            max_p: 0.08,
        };
        let (h_ver_lock, _) = optimize_model(&h_ver_seed, lock_mode, &std_steps, |m| eval_phi_sharp_excl(m, &seq).phi_sharp);
        let r_ver_lock = eval_phi_sharp_excl(&h_ver_lock, &seq);
        let p_sab_lock = max_prob_at_sabotage(&h_ver_lock, 3, 1, 1, 4);
        print_excl_row(&format!("H_{{1+2}}+verrou (lock p={:.2})", p_sab_lock), &r_ver_lock, max_surface_deficit(&h_ver_lock, &seq));

        println!("\nVerdicts E6_LongPrefix:");
        record(rv_opt.phi_sharp > rp_opt.phi_sharp, "LongPrefix : H_{1+2} > H_partiel", rv_opt.phi_sharp, rp_opt.phi_sharp);
        record(rv_opt.phi_sharp > r_ver_lock.phi_sharp && p_sab_lock <= 0.08, "LongPrefix : H_{1+2} > H_{1+2}+verrou (lock t=49)", rv_opt.phi_sharp, r_ver_lock.phi_sharp);
        record(rv_opt.s_ref <= rv_opt.s_id + 1e-9, "S_ref <= S_Id (E6 H_{1+2})", rv_opt.s_ref, rv_opt.s_id);
    }

    println!("\n==========================================================================================================");
    println!(
        "BILAN GLOBAL FALSIFICATION v4 : {}/{} ({})",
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