use std::collections::HashMap;
use std::time::Instant;

const W_MAX_L1: f64 = 12.0;
const G_MAX: f64 = 4.0;
const DEP_DEPTH: usize = 5;
const EPS_REF: f64 = 0.25;
const DELTA_REF: f64 = 0.30;
const EPS: f64 = 1e-15;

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

#[inline]
fn inhib_mod(a: f64, sgn: f64) -> f64 {
    a * sgn - a.abs()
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

#[derive(Clone)]
struct SeqData {
    y: Vec<usize>,
    c: usize,
    class_to_byte: Vec<u8>,
    bi_cnt: Vec<Vec<usize>>,
    p_bi: Vec<Vec<f64>>,
    p_bi_2step: Vec<Vec<f64>>,
    k_yy0: Vec<Vec<f64>>,
}

fn compute_seq_stats(y: Vec<usize>, c: usize, class_to_byte: Vec<u8>) -> SeqData {
    let n_trans = y.len().saturating_sub(1);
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
    let off_floor = -(6.0 + (c.max(2) as f64).ln());
    let mut k_yy0 = vec![vec![off_floor; c]; c];
    for prev in 0..c {
        for next in 0..c {
            let p = p_bi[prev][next];
            if p > 1e-12 {
                k_yy0[next][prev] = (4.0 + p.ln()).clamp(off_floor, W_MAX_L1);
            }
        }
    }
    SeqData {
        y,
        c,
        class_to_byte,
        bi_cnt,
        p_bi,
        p_bi_2step,
        k_yy0,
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
    compute_seq_stats(y, c, class_to_byte)
}

#[derive(Clone)]
struct CondModel {
    c: usize,
    m_h: usize,
    k_yy: Vec<Vec<f64>>,
    k_yh: Vec<Vec<f64>>,
    g_src: Vec<Vec<f64>>,
    k_hy: Vec<Vec<f64>>,
    k_hh: Vec<Vec<f64>>,
    r_self: Vec<Vec<f64>>,
    b_h: Vec<f64>,
}

impl CondModel {
    fn from_seq(seq: &SeqData, m_h: usize) -> Self {
        let c = seq.c;
        Self {
            c,
            m_h,
            k_yy: seq.k_yy0.clone(),
            k_yh: vec![vec![0.0; m_h]; c],
            g_src: vec![vec![0.0; c]; m_h],
            k_hy: vec![vec![0.0; c]; m_h],
            k_hh: vec![vec![0.0; m_h]; m_h],
            r_self: vec![vec![0.0; c]; m_h],
            b_h: vec![0.0; m_h],
        }
    }

    fn zero_slot(&mut self, j: usize) {
        for r in 0..self.c {
            self.k_yh[r][j] = 0.0;
        }
        for col in 0..self.c {
            self.g_src[j][col] = 0.0;
            self.k_hy[j][col] = 0.0;
            self.r_self[j][col] = 0.0;
        }
        for k in 0..self.m_h {
            self.k_hh[j][k] = 0.0;
            self.k_hh[k][j] = 0.0;
        }
        self.b_h[j] = 0.0;
    }

    fn extract_solo(&self, seq: &SeqData, j: usize) -> CondModel {
        let mut solo = CondModel::from_seq(seq, 1);
        for r in 0..self.c {
            solo.k_yh[r][0] = self.k_yh[r][j];
        }
        for col in 0..self.c {
            solo.g_src[0][col] = self.g_src[j][col];
            solo.k_hy[0][col] = self.k_hy[j][col];
            solo.r_self[0][col] = self.r_self[j][col];
        }
        solo.k_hh[0][0] = self.k_hh[j][j];
        solo.b_h[0] = self.b_h[j];
        solo
    }

    fn project_budget_l1(&mut self, w_max: f64) {
        for r in 0..self.c {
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
            for col in 0..self.c {
                self.g_src[i][col] = self.g_src[i][col].clamp(-G_MAX, G_MAX);
            }
            let off_hh: f64 = (0..self.m_h)
                .filter(|&j| j != i)
                .map(|j| self.k_hh[i][j].abs())
                .sum();
            let mut max_row = 0.0f64;
            for col in 0..self.c {
                let v = self.k_hy[i][col].abs() + (self.k_hh[i][i] + self.r_self[i][col]).abs();
                if v > max_row {
                    max_row = v;
                }
            }
            let total = off_hh + max_row;
            if total > w_max {
                let sc = w_max / total;
                for j in 0..self.m_h {
                    self.k_hh[i][j] *= sc;
                }
                for col in 0..self.c {
                    self.k_hy[i][col] *= sc;
                    self.r_self[i][col] *= sc;
                }
            }
        }
    }

    fn perturbed_ref(&self, sign: f64) -> Self {
        let mut out = self.clone();
        let sc = 1.0 - EPS_REF;
        for r in 0..out.c {
            for j in 0..out.m_h {
                out.k_yh[r][j] *= sc;
            }
        }
        for i in 0..out.m_h {
            out.b_h[i] += sign * DELTA_REF;
            for col in 0..out.c {
                out.k_hy[i][col] *= sc;
                out.r_self[i][col] *= sc;
            }
            for j in 0..out.m_h {
                out.k_hh[i][j] *= sc;
            }
        }
        out
    }
}

struct FullTpm {
    c: usize,
    n_h: usize,
    p_y: Vec<Vec<f64>>,
    p_h1: Vec<Vec<f64>>,
    p_h_dist: Vec<Vec<f64>>,
}

struct FastModelCache {
    g_tanh: Vec<Vec<f64>>,
    active_y_lat: Vec<Vec<usize>>,
    active_h_par: Vec<Vec<Vec<usize>>>,
}

impl FastModelCache {
    fn build(m: &CondModel) -> Self {
        let mut g_tanh = vec![vec![0.0; m.c]; m.m_h];
        let mut max_kyh = vec![0.0f64; m.m_h];
        for j in 0..m.m_h {
            for r in 0..m.c {
                if m.k_yh[r][j].abs() > max_kyh[j] {
                    max_kyh[j] = m.k_yh[r][j].abs();
                }
            }
            for y in 0..m.c {
                g_tanh[j][y] = m.g_src[j][y].tanh();
            }
        }
        let mut active_y_lat = vec![Vec::new(); m.c];
        for y in 0..m.c {
            for j in 0..m.m_h {
                if g_tanh[j][y].abs() * max_kyh[j] > 1e-6 {
                    active_y_lat[y].push(j);
                }
            }
        }
        let mut active_h_par = vec![vec![Vec::new(); m.m_h]; m.c];
        for y in 0..m.c {
            for i in 0..m.m_h {
                for j in 0..m.m_h {
                    let w = if i == j {
                        m.k_hh[i][j] + m.r_self[i][y]
                    } else {
                        m.k_hh[i][j]
                    };
                    if w.abs() > 1e-6 {
                        active_h_par[y][i].push(j);
                    }
                }
            }
        }
        Self {
            g_tanh,
            active_y_lat,
            active_h_par,
        }
    }
}

fn fast_predict_dist_and_post(
    m: &CondModel,
    cache: &FastModelCache,
    y_cur: usize,
    y_next: Option<usize>,
    q_cur: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let c = m.c;
    let act = &cache.active_y_lat[y_cur];
    let mut dist = vec![0.0; c];
    let mut q_post = q_cur.to_vec();
    let mut logits = vec![0.0; c];
    let mut probs = vec![0.0; c];
    if act.is_empty() {
        for yn in 0..c {
            logits[yn] = m.k_yy[yn][y_cur];
        }
        softmax(&logits, &mut dist);
        return (dist, q_post);
    }
    if act.len() <= 3 {
        let r = act.len();
        let n_comb = 1usize << r;
        let mut p_tot_obs = 0.0;
        let mut p_one = vec![0.0; r];
        for mask in 0..n_comb {
            let mut pr = 1.0;
            for (bp, &j) in act.iter().enumerate() {
                pr *= if ((mask >> bp) & 1) == 1 {
                    q_cur[j]
                } else {
                    1.0 - q_cur[j]
                };
            }
            for yn in 0..c {
                let mut l = m.k_yy[yn][y_cur];
                for (bp, &j) in act.iter().enumerate() {
                    let sgn = if ((mask >> bp) & 1) == 1 { 1.0 } else { -1.0 };
                    l += inhib_mod(cache.g_tanh[j][y_cur] * m.k_yh[yn][j], sgn);
                }
                logits[yn] = l;
            }
            softmax(&logits, &mut probs);
            for yn in 0..c {
                dist[yn] += pr * probs[yn];
            }
            if let Some(y_obs) = y_next {
                let w = pr * probs[y_obs];
                p_tot_obs += w;
                for bp in 0..r {
                    if ((mask >> bp) & 1) == 1 {
                        p_one[bp] += w;
                    }
                }
            }
        }
        if y_next.is_some() && p_tot_obs > 1e-300 {
            for (bp, &j) in act.iter().enumerate() {
                q_post[j] = (p_one[bp] / p_tot_obs).clamp(0.0, 1.0);
            }
        }
        return (dist, q_post);
    }
    let r = act.len();
    let inv_s = 1.0 / 32.0;
    let mut p_tot_obs = 0.0;
    let mut p_one = vec![0.0; r];
    let mut sgns = vec![1.0; r];
    for s_idx in 0..32usize {
        for (bp, &j) in act.iter().enumerate() {
            let perm = ((s_idx.wrapping_mul(2 * bp + 3) + bp * 5) & 31) as f64;
            let u = (perm + 0.5) / 32.0;
            sgns[bp] = if u < q_cur[j] { 1.0 } else { -1.0 };
        }
        for yn in 0..c {
            let mut l = m.k_yy[yn][y_cur];
            for (bp, &j) in act.iter().enumerate() {
                l += inhib_mod(cache.g_tanh[j][y_cur] * m.k_yh[yn][j], sgns[bp]);
            }
            logits[yn] = l;
        }
        softmax(&logits, &mut probs);
        for yn in 0..c {
            dist[yn] += inv_s * probs[yn];
        }
        if let Some(y_obs) = y_next {
            let w = inv_s * probs[y_obs];
            p_tot_obs += w;
            for bp in 0..r {
                if sgns[bp] > 0.0 {
                    p_one[bp] += w;
                }
            }
        }
    }
    if y_next.is_some() && p_tot_obs > 1e-300 {
        for (bp, &j) in act.iter().enumerate() {
            q_post[j] = (p_one[bp] / p_tot_obs).clamp(0.0, 1.0);
        }
    }
    (dist, q_post)
}

fn fast_transition_q(
    m: &CondModel,
    cache: &FastModelCache,
    y_cur: usize,
    q_post: &[f64],
) -> Vec<f64> {
    let m_h = m.m_h;
    let mut q_next = vec![0.0; m_h];
    for i in 0..m_h {
        let pars = &cache.active_h_par[y_cur][i];
        let base = m.b_h[i] + m.k_hy[i][y_cur];
        if pars.is_empty() {
            q_next[i] = sigmoid(base);
        } else if pars.len() <= 3 {
            let r = pars.len();
            let n_comb = 1usize << r;
            let mut acc = 0.0;
            for mask in 0..n_comb {
                let mut pr = 1.0;
                let mut l = base;
                for (bp, &j) in pars.iter().enumerate() {
                    let w = if i == j {
                        m.k_hh[i][j] + m.r_self[i][y_cur]
                    } else {
                        m.k_hh[i][j]
                    };
                    if ((mask >> bp) & 1) == 1 {
                        pr *= q_post[j];
                        l += w;
                    } else {
                        pr *= 1.0 - q_post[j];
                        l -= w;
                    }
                }
                acc += pr * sigmoid(l);
            }
            q_next[i] = acc;
        } else {
            let mut mu = base;
            let mut var = 0.0;
            for &j in pars {
                let w = if i == j {
                    m.k_hh[i][j] + m.r_self[i][y_cur]
                } else {
                    m.k_hh[i][j]
                };
                mu += w * (2.0 * q_post[j] - 1.0);
                var += w * w * 4.0 * q_post[j] * (1.0 - q_post[j]);
            }
            q_next[i] = sigmoid(mu / (1.0 + (std::f64::consts::PI / 8.0) * var).sqrt());
        }
    }
    q_next
}

fn fast_filter_step(
    m: &CondModel,
    cache: &FastModelCache,
    y_cur: usize,
    y_next: usize,
    q_cur: &[f64],
) -> (f64, Vec<f64>, Vec<f64>) {
    let (dist, q_post) = fast_predict_dist_and_post(m, cache, y_cur, Some(y_next), q_cur);
    let q_next = fast_transition_q(m, cache, y_cur, &q_post);
    (dist[y_next], dist, q_next)
}

#[derive(Clone, Copy)]
enum EnsKind {
    Id,
    Dep,
    Abs,
}

fn compute_fast_p_full(m: &CondModel, seq: &SeqData, kind: EnsKind) -> Vec<(f64, f64, f64)> {
    let cache = FastModelCache::build(m);
    let l = seq.y.len();
    let n_trans = l - 1;
    let m_h = m.m_h;
    match kind {
        EnsKind::Id => {
            let w = 1.0 / n_trans as f64;
            let mut q = vec![0.5; m_h];
            let mut out = Vec::with_capacity(n_trans);
            for t in 0..n_trans {
                let (p, _, qn) = fast_filter_step(m, &cache, seq.y[t], seq.y[t + 1], &q);
                out.push((w, p, seq.p_bi[seq.y[t]][seq.y[t + 1]]));
                q = qn;
            }
            out
        }
        EnsKind::Dep => {
            let mut out = Vec::with_capacity(n_trans * DEP_DEPTH);
            for t0 in 0..n_trans {
                let mut q = vec![0.5; m_h];
                let t_end = (t0 + DEP_DEPTH).min(n_trans);
                for t in t0..t_end {
                    let denom_lags = (t + 1).min(DEP_DEPTH);
                    let w = 1.0 / ((n_trans * denom_lags) as f64);
                    let (p, _, qn) = fast_filter_step(m, &cache, seq.y[t], seq.y[t + 1], &q);
                    out.push((w, p, seq.p_bi[seq.y[t]][seq.y[t + 1]]));
                    q = qn;
                }
            }
            out
        }
        EnsKind::Abs => {
            if l < 3 {
                return compute_fast_p_full(m, seq, EnsKind::Id);
            }
            let mut q_id = vec![vec![0.5; m_h]; l];
            for t in 0..n_trans {
                let (_, _, qn) = fast_filter_step(m, &cache, seq.y[t], seq.y[t + 1], &q_id[t]);
                q_id[t + 1] = qn;
            }
            let n_masks = l - 2;
            let mut out = Vec::with_capacity(n_masks * DEP_DEPTH);
            for tm in 1..(l - 1) {
                let extra = (n_trans - (tm + 1)).min(DEP_DEPTH - 1);
                let w = 1.0 / ((n_masks * (1 + extra)) as f64);
                let q_prev = &q_id[tm - 1];
                let y_prev = seq.y[tm - 1];
                let (py_m, _) = fast_predict_dist_and_post(m, &cache, y_prev, None, q_prev);
                let mut p_2step = 0.0;
                let mut q_mix = vec![0.0; m_h];
                for ym in 0..m.c {
                    if py_m[ym] <= 1e-6 {
                        continue;
                    }
                    let (_, _, q_after_ym) = fast_filter_step(m, &cache, y_prev, ym, q_prev);
                    let (p_nxt, _, q_after_nxt) =
                        fast_filter_step(m, &cache, ym, seq.y[tm + 1], &q_after_ym);
                    let wt = py_m[ym] * p_nxt;
                    p_2step += wt;
                    for i in 0..m_h {
                        q_mix[i] += wt * q_after_nxt[i];
                    }
                }
                let mut q = vec![0.5; m_h];
                if p_2step > 1e-300 {
                    for i in 0..m_h {
                        q[i] = (q_mix[i] / p_2step).clamp(0.0, 1.0);
                    }
                }
                out.push((w, p_2step, seq.p_bi_2step[seq.y[tm - 1]][seq.y[tm + 1]]));
                for step in 0..extra {
                    let t = tm + 1 + step;
                    let (p, _, qn) = fast_filter_step(m, &cache, seq.y[t], seq.y[t + 1], &q);
                    out.push((w, p, seq.p_bi[seq.y[t]][seq.y[t + 1]]));
                    q = qn;
                }
            }
            out
        }
    }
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

fn filter_step_tpm(tpm: &FullTpm, y_cur: usize, y_next: usize, pi: &[f64]) -> Vec<f64> {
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

fn build_ensemble_tpm(tpm: &FullTpm, seq: &SeqData, kind: EnsKind) -> Vec<StepEntry> {
    let l = seq.y.len();
    let n_trans = l - 1;
    let n_h = tpm.n_h;
    let c = tpm.c;
    match kind {
        EnsKind::Id => {
            let w = 1.0 / n_trans as f64;
            let mut pi = vec![1.0 / n_h as f64; n_h];
            let mut out = Vec::with_capacity(n_trans);
            for t in 0..n_trans {
                let pi_next = filter_step_tpm(tpm, seq.y[t], seq.y[t + 1], &pi);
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
            let mut out = Vec::with_capacity(n_trans * DEP_DEPTH);
            for t0 in 0..n_trans {
                let mut pi = vec![1.0 / n_h as f64; n_h];
                let t_end = (t0 + DEP_DEPTH).min(n_trans);
                for t in t0..t_end {
                    let denom_lags = (t + 1).min(DEP_DEPTH);
                    let w = 1.0 / ((n_trans * denom_lags) as f64);
                    let pi_next = filter_step_tpm(tpm, seq.y[t], seq.y[t + 1], &pi);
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
            if l < 3 {
                return build_ensemble_tpm(tpm, seq, EnsKind::Id);
            }
            let mut pi_id = vec![vec![0.0; n_h]; l];
            for h in 0..n_h {
                pi_id[0][h] = 1.0 / n_h as f64;
            }
            for t in 0..n_trans {
                pi_id[t + 1] = filter_step_tpm(tpm, seq.y[t], seq.y[t + 1], &pi_id[t]);
            }
            let n_masks = l - 2;
            let mut out = Vec::with_capacity(n_masks * DEP_DEPTH);
            for tm in 1..(l - 1) {
                let extra = (n_trans - (tm + 1)).min(DEP_DEPTH - 1);
                let w = 1.0 / ((n_masks * (1 + extra)) as f64);
                let pi_prev = &pi_id[tm - 1];
                let mut q_yh = vec![0.0; c * n_h];
                let mut pi_m = vec![0.0; n_h];
                for h in 0..n_h {
                    let s = seq.y[tm - 1] * n_h + h;
                    for ym in 0..c {
                        let pw = pi_prev[h] * tpm.p_y[s][ym];
                        if pw <= 1e-12 {
                            continue;
                        }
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
                        if q_yh[s] <= 1e-12 {
                            continue;
                        }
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
                for step in 0..extra {
                    let t = tm + 1 + step;
                    let pi_n = filter_step_tpm(tpm, seq.y[t], seq.y[t + 1], &pi);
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

fn pred_prob_entry(tpm: &FullTpm, e: &StepEntry) -> f64 {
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
                    if q_yh[s] > 1e-12 {
                        acc += q_yh[s] * tpm.p_y[s][e.y_next];
                    }
                }
            }
            acc
        }
    }
}

fn cut_prob_entry(tpm_u: &FullTpm, e: &StepEntry) -> f64 {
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
                if q_y > 1e-12 {
                    acc += q_y * (avg_y * inv_h);
                }
            }
            acc
        }
    }
}

fn build_autonomous_tpm_scalable(m: &CondModel, u_nodes: &[usize]) -> FullTpm {
    let c = m.c;
    let k = u_nodes.len();
    let n_hu = 1usize << k;
    let n_u = c * n_hu;
    let mut in_u = vec![false; m.m_h];
    for &gi in u_nodes {
        in_u[gi] = true;
    }
    let bg_nodes: Vec<usize> = (0..m.m_h).filter(|&i| !in_u[i]).collect();
    let mut g_tanh = vec![vec![0.0; c]; m.m_h];
    let mut max_kyh = vec![0.0f64; m.m_h];
    for j in 0..m.m_h {
        for r in 0..c {
            if m.k_yh[r][j].abs() > max_kyh[j] {
                max_kyh[j] = m.k_yh[r][j].abs();
            }
        }
        for y in 0..c {
            g_tanh[j][y] = m.g_src[j][y].tanh();
        }
    }
    let mut p_y = vec![vec![0.0; c]; n_u];
    let mut p_h1 = vec![vec![0.0; k]; n_u];
    let mut p_h_dist = vec![vec![0.0; n_hu]; n_u];
    let mut logits = vec![0.0; c];
    let mut probs = vec![0.0; c];
    for y in 0..c {
        let act_bg_y: Vec<usize> = bg_nodes
            .iter()
            .copied()
            .filter(|&j| g_tanh[j][y].abs() * max_kyh[j] > 1e-8)
            .collect();
        for hu in 0..n_hu {
            let su = y * n_hu + hu;
            let mut base_l = vec![0.0; c];
            for yn in 0..c {
                let mut l = m.k_yy[yn][y];
                for (loc_j, &gj) in u_nodes.iter().enumerate() {
                    let sgn = if ((hu >> loc_j) & 1) == 1 { 1.0 } else { -1.0 };
                    l += inhib_mod(g_tanh[gj][y] * m.k_yh[yn][gj], sgn);
                }
                base_l[yn] = l;
            }
            if act_bg_y.is_empty() {
                softmax(&base_l, &mut p_y[su]);
            } else if act_bg_y.len() <= 4 {
                let nb = act_bg_y.len();
                let n_comb = 1usize << nb;
                let inv = 1.0 / n_comb as f64;
                for mask in 0..n_comb {
                    for yn in 0..c {
                        let mut l = base_l[yn];
                        for (bp, &gj) in act_bg_y.iter().enumerate() {
                            let sgn = if ((mask >> bp) & 1) == 1 { 1.0 } else { -1.0 };
                            l += inhib_mod(g_tanh[gj][y] * m.k_yh[yn][gj], sgn);
                        }
                        logits[yn] = l;
                    }
                    softmax(&logits, &mut probs);
                    for yn in 0..c {
                        p_y[su][yn] += probs[yn] * inv;
                    }
                }
            } else {
                let inv = 1.0 / 64.0;
                for s_idx in 0..32usize {
                    for &flip in &[1.0f64, -1.0f64] {
                        for yn in 0..c {
                            let mut l = base_l[yn];
                            for (bp, &gj) in act_bg_y.iter().enumerate() {
                                let col = (bp % 31) + 1;
                                let walsh = if (s_idx & col).count_ones() % 2 == 0 {
                                    1.0
                                } else {
                                    -1.0
                                };
                                l += inhib_mod(g_tanh[gj][y] * m.k_yh[yn][gj], flip * walsh);
                            }
                            logits[yn] = l;
                        }
                        softmax(&logits, &mut probs);
                        for yn in 0..c {
                            p_y[su][yn] += probs[yn] * inv;
                        }
                    }
                }
            }
            for (loc_i, &gi) in u_nodes.iter().enumerate() {
                let mut mu = m.b_h[gi] + m.k_hy[gi][y];
                for (loc_j, &gj) in u_nodes.iter().enumerate() {
                    let sgn = if ((hu >> loc_j) & 1) == 1 { 1.0 } else { -1.0 };
                    let w = if gi == gj {
                        m.k_hh[gi][gj] + m.r_self[gi][y]
                    } else {
                        m.k_hh[gi][gj]
                    };
                    mu += w * sgn;
                }
                let act_bg_h: Vec<usize> = bg_nodes
                    .iter()
                    .copied()
                    .filter(|&gj| m.k_hh[gi][gj].abs() > 1e-8)
                    .collect();
                if act_bg_h.is_empty() {
                    p_h1[su][loc_i] = sigmoid(mu);
                } else if act_bg_h.len() <= 4 {
                    let nb = act_bg_h.len();
                    let n_comb = 1usize << nb;
                    let mut acc = 0.0;
                    for mask in 0..n_comb {
                        let mut l = mu;
                        for (bp, &gj) in act_bg_h.iter().enumerate() {
                            let sgn = if ((mask >> bp) & 1) == 1 { 1.0 } else { -1.0 };
                            l += m.k_hh[gi][gj] * sgn;
                        }
                        acc += sigmoid(l);
                    }
                    p_h1[su][loc_i] = acc / n_comb as f64;
                } else {
                    let var: f64 = act_bg_h.iter().map(|&gj| m.k_hh[gi][gj].powi(2)).sum();
                    p_h1[su][loc_i] =
                        sigmoid(mu / (1.0 + (std::f64::consts::PI / 8.0) * var).sqrt());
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
        n_h: n_hu,
        p_y,
        p_h1,
        p_h_dist,
    }
}

struct LocalComplexIIT {
    u_nodes: Vec<usize>,
    tpm_full_c: FullTpm,
    class_to_red: Vec<usize>,
    has_bot: bool,
    bot_idx: usize,
    n_hu: usize,
    num_cuts: usize,
    cut_meta: Vec<(usize, usize)>,
    phi_e: Vec<Vec<f64>>,
    phi_c: Vec<Vec<f64>>,
}

fn adaptive_c_max(k: usize) -> usize {
    match k {
        1 => 32,
        2 => 16,
        _ => 8,
    }
}

fn select_active_vocab(m: &CondModel, seq: &SeqData, u_nodes: &[usize], c_max: usize) -> Vec<usize> {
    if m.c <= c_max {
        return (0..m.c).collect();
    }
    let mut scores = vec![0.0f64; m.c];
    for c in 0..m.c {
        let mut s = 0.0;
        for &gi in u_nodes {
            s += m.k_hy[gi][c].abs()
                + m.k_yh[c][gi].abs()
                + m.g_src[gi][c].abs()
                + m.r_self[gi][c].abs();
        }
        scores[c] = s;
    }
    let active_core: Vec<usize> = (0..m.c).filter(|&c| scores[c] > 1e-6).collect();
    for c in 0..m.c {
        if scores[c] <= 1e-6 {
            let mut neigh = 0.0f64;
            for &ac in &active_core {
                neigh = neigh.max(seq.p_bi[ac][c]).max(seq.p_bi[c][ac]);
            }
            scores[c] += 1e-3 * neigh;
        }
    }
    let mut idx: Vec<usize> = (0..m.c).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(c_max);
    idx.sort_unstable();
    idx
}

fn build_local_complex_iit(m: &CondModel, seq: &SeqData, u_nodes: Vec<usize>) -> LocalComplexIIT {
    let k = u_nodes.len();
    let c_max = adaptive_c_max(k);
    let tpm_u = build_autonomous_tpm_scalable(m, &u_nodes);
    let c_full = m.c;
    let n_hu = tpm_u.n_h;
    let inv_hu = 1.0 / n_hu as f64;
    let active_v = select_active_vocab(m, seq, &u_nodes, c_max);
    let m_act = active_v.len();
    let has_bot = m_act < c_full;
    let c_red = if has_bot { m_act + 1 } else { m_act };
    let bot_idx = m_act;
    let mut class_to_red = vec![bot_idx; c_full];
    for (loc, &orig_c) in active_v.iter().enumerate() {
        class_to_red[orig_c] = loc;
    }
    let bot_classes: Vec<usize> = (0..c_full).filter(|&c| class_to_red[c] == bot_idx).collect();
    let n_bot = bot_classes.len();
    let mut mult = vec![1.0f64; c_red];
    if has_bot {
        mult[bot_idx] = n_bot as f64;
    }
    let n_u = c_red * n_hu;
    let inv_full_s = 1.0 / (c_full * n_hu) as f64;
    let mut p_bi_red = vec![vec![0.0; c_red]; c_red];
    for a in 0..m_act {
        let ca = active_v[a];
        for b in 0..m_act {
            p_bi_red[a][b] = seq.p_bi[ca][active_v[b]];
        }
        if has_bot {
            let s: f64 = bot_classes.iter().map(|&cb| seq.p_bi[ca][cb]).sum();
            p_bi_red[a][bot_idx] = s / n_bot as f64;
        }
    }
    let mut p_bi_self_bot = 0.0f64;
    let mut p_unc_self_bot = 0.0f64;
    let mut p_bi_in_bot = 0.0f64;
    let mut p_col_in_bot = 0.0f64;
    if has_bot {
        for b in 0..m_act {
            let cb = active_v[b];
            let s: f64 = bot_classes.iter().map(|&ca| seq.p_bi[ca][cb]).sum();
            p_bi_red[bot_idx][b] = s / n_bot as f64;
        }
        let mut s_bb = 0.0;
        for &ca in &bot_classes {
            let mut best_out = 0.0f64;
            let mut best_tgt = bot_classes[0];
            for &cb in &bot_classes {
                let p = seq.p_bi[ca][cb];
                s_bb += p;
                if p > best_out {
                    best_out = p;
                    best_tgt = cb;
                }
            }
            p_bi_self_bot += best_out;
            let col_tgt: f64 = (0..c_full).map(|c0| seq.p_bi[c0][best_tgt]).sum();
            p_unc_self_bot += col_tgt / c_full as f64;
            let mut best_in = 0.0f64;
            for &c0 in &bot_classes {
                if seq.p_bi[c0][ca] > best_in {
                    best_in = seq.p_bi[c0][ca];
                }
            }
            let col_ca: f64 = (0..c_full).map(|c0| seq.p_bi[c0][ca]).sum();
            p_bi_in_bot += best_in;
            p_col_in_bot += col_ca;
        }
        p_bi_self_bot /= n_bot as f64;
        p_unc_self_bot /= n_bot as f64;
        p_bi_in_bot /= n_bot as f64;
        p_col_in_bot /= n_bot as f64;
        p_bi_red[bot_idx][bot_idx] = s_bb / (n_bot * n_bot) as f64;
    }
    let mut tpm_y = vec![vec![0.0; c_red]; n_u];
    let mut tpm_h = vec![vec![0.0; k]; n_u];
    let mut tpm_hd = vec![vec![0.0; n_hu]; n_u];
    for a in 0..m_act {
        let ca = active_v[a];
        for hu in 0..n_hu {
            let su = a * n_hu + hu;
            let fs = ca * n_hu + hu;
            for b in 0..m_act {
                tpm_y[su][b] = tpm_u.p_y[fs][active_v[b]];
            }
            if has_bot {
                let s: f64 = bot_classes.iter().map(|&cb| tpm_u.p_y[fs][cb]).sum();
                tpm_y[su][bot_idx] = s / n_bot as f64;
            }
            tpm_h[su].copy_from_slice(&tpm_u.p_h1[fs]);
            tpm_hd[su].copy_from_slice(&tpm_u.p_h_dist[fs]);
        }
    }
    if has_bot {
        let inv_nb = 1.0 / n_bot as f64;
        for hu in 0..n_hu {
            let su = bot_idx * n_hu + hu;
            for &ca in &bot_classes {
                let fs = ca * n_hu + hu;
                for b in 0..m_act {
                    tpm_y[su][b] += tpm_u.p_y[fs][active_v[b]] * inv_nb;
                }
                for loc_i in 0..k {
                    tpm_h[su][loc_i] += tpm_u.p_h1[fs][loc_i] * inv_nb;
                }
            }
            tpm_y[su][bot_idx] = p_bi_self_bot;
            tpm_hd[su][0] = 1.0;
            for loc_i in 0..k {
                let p1 = tpm_h[su][loc_i];
                let p0 = 1.0 - p1;
                let span = 1usize << loc_i;
                for sub in 0..span {
                    let base = tpm_hd[su][sub];
                    tpm_hd[su][sub] = base * p0;
                    tpm_hd[su][sub | span] = base * p1;
                }
            }
        }
    }
    let mut deficit = vec![vec![0.0; c_red]; c_red];
    for a in 0..c_red {
        for b in 0..c_red {
            if has_bot && a == bot_idx && b == bot_idx {
                continue;
            }
            let mut p_bar = 0.0;
            for hu in 0..n_hu {
                p_bar += tpm_y[a * n_hu + hu][b] * inv_hu;
            }
            deficit[a][b] = (p_bi_red[a][b] - p_bar).max(0.0);
        }
    }
    let mut pe = vec![vec![0.0; n_u]; n_u];
    let mut p_den = vec![vec![0.0; n_u]; n_u];
    let mut pe_unc = vec![0.0; n_u];
    let mut ph_unc = vec![0.0; n_hu];
    for sp in 0..n_u {
        let ap = sp / n_hu;
        let w_sp = mult[ap] * inv_full_s;
        for hun in 0..n_hu {
            ph_unc[hun] += w_sp * tpm_hd[sp][hun];
        }
        for an in 0..c_red {
            let py = tpm_y[sp][an];
            let py_den = py + deficit[ap][an];
            for hun in 0..n_hu {
                let ph = tpm_hd[sp][hun];
                let sun = an * n_hu + hun;
                let p = py * ph;
                pe[sp][sun] = p;
                p_den[sp][sun] = py_den * ph;
                if !(has_bot && an == bot_idx) {
                    pe_unc[sun] += w_sp * p;
                }
            }
        }
    }
    if has_bot {
        for hun in 0..n_hu {
            pe_unc[bot_idx * n_hu + hun] = p_unc_self_bot * ph_unc[hun];
        }
    }
    let mut se_star = vec![0usize; n_u];
    let mut pe_star = vec![0.0; n_u];
    let mut sc_star = vec![0usize; n_u];
    let mut pc_star = vec![0.0; n_u];
    let mut fwd_sc = vec![0.0; n_u];
    for su in 0..n_u {
        let a_cur = su / n_hu;
        let hu_cur = su % n_hu;
        let mut best_ie = f64::NEG_INFINITY;
        for sun in 0..n_u {
            let ie = intrinsic_info(pe[su][sun], pe[su][sun], pe_unc[sun]);
            if ie > best_ie {
                best_ie = ie;
                se_star[su] = sun;
            }
        }
        pe_star[su] = pe[su][se_star[su]];
        if has_bot && a_cur == bot_idx {
            let mut col_sum_den = 0.0;
            for h_prev in 0..n_hu {
                let sp = bot_idx * n_hu + h_prev;
                col_sum_den += p_col_in_bot * tpm_hd[sp][hu_cur];
            }
            let unc_s = col_sum_den * inv_full_s;
            let mut best_ic = f64::NEG_INFINITY;
            for h_prev in 0..n_hu {
                let sp = bot_idx * n_hu + h_prev;
                let fwd = p_bi_in_bot * tpm_hd[sp][hu_cur];
                let pc = fwd / col_sum_den.max(1e-300);
                let ic = intrinsic_info(pc, fwd, unc_s);
                if ic > best_ic {
                    best_ic = ic;
                    sc_star[su] = sp;
                    pc_star[su] = pc;
                    fwd_sc[su] = fwd;
                }
            }
        } else {
            let mut col_sum_den = 0.0;
            for sp in 0..n_u {
                let ap = sp / n_hu;
                col_sum_den += mult[ap] * p_den[sp][su];
            }
            let unc_s = col_sum_den * inv_full_s;
            let mut best_ic = f64::NEG_INFINITY;
            for sp in 0..n_u {
                let pc = pe[sp][su] / col_sum_den.max(1e-300);
                let ic = intrinsic_info(pc, pe[sp][su], unc_s);
                if ic > best_ic {
                    best_ic = ic;
                    sc_star[su] = sp;
                    pc_star[su] = pc;
                    fwd_sc[su] = pe[sp][su];
                }
            }
        }
    }
    let num_cuts = (n_hu - 1) * 3;
    let mut cut_meta = Vec::with_capacity(num_cuts);
    for a_sub in 1..n_hu {
        for ct in 0..3 {
            cut_meta.push((a_sub, ct));
        }
    }
    let mut phi_e = vec![vec![0.0; n_u]; num_cuts];
    let mut phi_c = vec![vec![0.0; n_u]; num_cuts];
    for a_sub in 1..n_hu {
        let b_h_sub = (n_hu - 1) ^ a_sub;
        let size_a = a_sub.count_ones() as usize;
        let size_bh = b_h_sub.count_ones() as usize;
        let scale_a = 1.0 / (1usize << size_a) as f64;
        let scale_b_h = 1.0 / (1usize << size_bh) as f64;
        let inv_c = 1.0 / c_full as f64;
        let mut cut_a2b_y = vec![vec![0.0; c_red]; n_u];
        let mut cut_a2b_h = vec![vec![0.0; k]; n_u];
        for a in 0..c_red {
            for hu in 0..n_hu {
                let su = a * n_hu + hu;
                let hb = hu & b_h_sub;
                let mut sub = a_sub;
                loop {
                    let st = a * n_hu + (sub | hb);
                    for an in 0..c_red {
                        cut_a2b_y[su][an] += tpm_y[st][an] * scale_a;
                    }
                    for loc_i in 0..k {
                        if ((b_h_sub >> loc_i) & 1) == 1 {
                            cut_a2b_h[su][loc_i] += tpm_h[st][loc_i] * scale_a;
                        }
                    }
                    if sub == 0 {
                        break;
                    }
                    sub = (sub - 1) & a_sub;
                }
                for an in 0..c_red {
                    let floor = if has_bot && a == bot_idx && an == bot_idx {
                        p_bi_self_bot
                    } else {
                        p_bi_red[a][an]
                    };
                    if floor > cut_a2b_y[su][an] {
                        cut_a2b_y[su][an] = floor;
                    }
                }
            }
        }
        let mut cut_b2a_h = vec![vec![0.0; k]; n_hu];
        let mut sub_a = a_sub;
        loop {
            for at in 0..c_red {
                let w_at = mult[at] * inv_c * scale_b_h;
                let mut sub_b = b_h_sub;
                loop {
                    let st = at * n_hu + (sub_a | sub_b);
                    for loc_i in 0..k {
                        if ((a_sub >> loc_i) & 1) == 1 {
                            cut_b2a_h[sub_a][loc_i] += tpm_h[st][loc_i] * w_at;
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
                let a_cur = su / n_hu;
                let hu_cur = su % n_hu;
                let ha_cur = hu_cur & a_sub;
                let sun = se_star[su];
                let an = sun / n_hu;
                let hun = sun % n_hu;
                let mut p_cut_e = if cut_b {
                    cut_a2b_y[su][an]
                } else {
                    tpm_y[su][an]
                };
                for loc_i in 0..k {
                    let in_a = ((a_sub >> loc_i) & 1) == 1;
                    let p1 = if in_a && cut_a {
                        cut_b2a_h[ha_cur][loc_i]
                    } else if !in_a && cut_b {
                        cut_a2b_h[su][loc_i]
                    } else {
                        tpm_h[su][loc_i]
                    };
                    p_cut_e *= if ((hun >> loc_i) & 1) == 1 {
                        p1
                    } else {
                        1.0 - p1
                    };
                }
                phi_e[cut_idx][su] = id_pos_fwd(pe_star[su], pe_star[su], p_cut_e);
                let sp = sc_star[su];
                let hp = sp % n_hu;
                let ha_p = hp & a_sub;
                let mut p_cut_c = if has_bot && a_cur == bot_idx {
                    p_bi_in_bot
                } else if cut_b {
                    cut_a2b_y[sp][a_cur]
                } else {
                    tpm_y[sp][a_cur]
                };
                for loc_i in 0..k {
                    let in_a = ((a_sub >> loc_i) & 1) == 1;
                    let p1 = if in_a && cut_a {
                        cut_b2a_h[ha_p][loc_i]
                    } else if !in_a && cut_b {
                        cut_a2b_h[sp][loc_i]
                    } else {
                        tpm_h[sp][loc_i]
                    };
                    p_cut_c *= if ((hu_cur >> loc_i) & 1) == 1 {
                        p1
                    } else {
                        1.0 - p1
                    };
                }
                phi_c[cut_idx][su] = id_pos_fwd(pc_star[su], fwd_sc[su], p_cut_c);
            }
        }
    }
    LocalComplexIIT {
        u_nodes,
        tpm_full_c: tpm_u,
        class_to_red,
        has_bot,
        bot_idx,
        n_hu,
        num_cuts,
        cut_meta,
        phi_e,
        phi_c,
    }
}

fn select_candidate_complexes(m: &CondModel) -> Vec<Vec<usize>> {
    let m_h = m.m_h;
    if m_h == 0 {
        return Vec::new();
    }
    let mut out: Vec<Vec<usize>> = (0..m_h).map(|i| vec![i]).collect();
    if m_h >= 2 {
        let mut pair_w = vec![vec![0.0; m_h]; m_h];
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for i in 0..m_h {
            for j in (i + 1)..m_h {
                let mut coup = m.k_hh[i][j].abs() + m.k_hh[j][i].abs();
                for c in 0..m.c {
                    coup += (m.k_yh[c][i].abs() * m.k_yh[c][j].abs()).sqrt();
                }
                pair_w[i][j] = coup;
                pair_w[j][i] = coup;
                if coup > 1e-6 {
                    pairs.push((coup, i, j));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        pairs.truncate(2 * m_h);
        for &(_, i, j) in &pairs {
            out.push(vec![i, j]);
        }
        if m_h >= 3 {
            let mut trips: Vec<(f64, usize, usize, usize)> = Vec::new();
            for i in 0..m_h {
                for j in (i + 1)..m_h {
                    for k in (j + 1)..m_h {
                        let s = pair_w[i][j] + pair_w[j][k] + pair_w[i][k];
                        if s > 1e-6 {
                            trips.push((s, i, j, k));
                        }
                    }
                }
            }
            trips.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            trips.truncate(m_h);
            for (_, i, j, k) in trips {
                out.push(vec![i, j, k]);
            }
        }
    }
    out
}

struct ModeEval {
    score: f64,
    g_abd: f64,
    eta_u: Vec<f64>,
    cal_by_complex: Vec<Vec<f64>>,
}

fn eval_mode_loc(
    m: &CondModel,
    seq: &SeqData,
    complexes: &[LocalComplexIIT],
    kind: EnsKind,
    gamma: f64,
    cal_floor: Option<&[Vec<f64>]>,
) -> ModeEval {
    let l_trans = (seq.y.len() - 1) as f64;
    let b_y = (m.c as f64).log2();
    let base_steps = compute_fast_p_full(m, seq, kind);
    let n_steps = base_steps.len();
    let mut denom_bi_ens = 0.0;
    let mut delta_abd = vec![0.0; n_steps];
    for (idx, &(w, pf, pbi)) in base_steps.iter().enumerate() {
        denom_bi_ens += w * (-log2_safe(pbi));
        delta_abd[idx] = log2_safe(pf) - log2_safe(pbi);
    }
    let denom_bi = denom_bi_ens.max(1e-12);
    let num_u = complexes.len();
    let mut delta_read = vec![vec![0.0; n_steps]; num_u];
    let mut eta_u = vec![0.0; num_u];
    let mut cal_by_complex = Vec::with_capacity(num_u);
    for (u_idx, comp) in complexes.iter().enumerate() {
        let tpm_u = &comp.tpm_full_c;
        let k = comp.u_nodes.len();
        let n_hu = comp.n_hu;
        let u_ens = build_ensemble_tpm(tpm_u, seq, kind);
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
            if comp.has_bot {
                let out_of_vu = match &e_u.state {
                    StepState::Obs { y, .. } => {
                        comp.class_to_red[*y] == comp.bot_idx
                            || comp.class_to_red[e_u.y_next] == comp.bot_idx
                    }
                    StepState::Masked { .. } => comp.class_to_red[e_u.y_next] == comp.bot_idx,
                };
                if out_of_vu {
                    continue;
                }
            }
            let pf = base_steps[e_idx].1;
            if pf <= e_u.p_bi_ref + 1e-15 {
                continue;
            }
            let p_auto = pred_prob_entry(tpm_u, e_u);
            let p_eff = pf.min(p_auto);
            if p_eff <= e_u.p_bi_ref + 1e-15 {
                continue;
            }
            let p_cut = cut_prob_entry(tpm_u, e_u);
            let dr = (log2_safe(p_eff) - log2_safe(p_cut.max(e_u.p_bi_ref))).max(0.0);
            delta_read[u_idx][e_idx] = dr;
            d_u += e_u.w * dr;
        }
        let mut bar_e = vec![0.0; comp.num_cuts];
        let mut bar_c = vec![0.0; comp.num_cuts];
        for e_u in &u_ens {
            match &e_u.state {
                StepState::Obs { y, pi } => {
                    let y_red = comp.class_to_red[*y];
                    for hu in 0..n_hu {
                        let w = e_u.w * pi[hu];
                        if w <= 1e-15 {
                            continue;
                        }
                        let su = y_red * n_hu + hu;
                        for ci in 0..comp.num_cuts {
                            bar_e[ci] += w * comp.phi_e[ci][su];
                        }
                    }
                }
                StepState::Masked { q_yh } => {
                    for ym in 0..tpm_u.c {
                        let ym_red = comp.class_to_red[ym];
                        for hu in 0..n_hu {
                            let w = e_u.w * q_yh[ym * n_hu + hu];
                            if w <= 1e-15 {
                                continue;
                            }
                            let su = ym_red * n_hu + hu;
                            for ci in 0..comp.num_cuts {
                                bar_e[ci] += w * comp.phi_e[ci][su];
                            }
                        }
                    }
                }
            }
            let yn_red = comp.class_to_red[e_u.y_next];
            for hun in 0..n_hu {
                let w = e_u.w * e_u.pi_next_marg[hun];
                if w <= 1e-15 {
                    continue;
                }
                let sun = yn_red * n_hu + hun;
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
    for (e_idx, &(w, _, _)) in base_steps.iter().enumerate() {
        let mut best_u = 0.0f64;
        for u_idx in 0..num_u {
            let eta_eff = (1.0 - gamma) + gamma * eta_u[u_idx];
            let v = delta_read[u_idx][e_idx] * eta_eff;
            if v > best_u {
                best_u = v;
            }
        }
        let loss = (-delta_abd[e_idx]).max(0.0);
        score_num += w * (best_u - loss);
        raw_gain_sum += w * delta_abd[e_idx];
    }
    ModeEval {
        score: score_num / denom_bi,
        g_abd: raw_gain_sum / denom_bi,
        eta_u,
        cal_by_complex,
    }
}

#[allow(dead_code)]
struct LocReport {
    phi_sharp: f64,
    s_id: f64,
    s_dep: f64,
    s_abs: f64,
    s_ref: f64,
    g_abd_id: f64,
    eta_max_id: f64,
}

fn eval_localized_gamma(m: &CondModel, seq: &SeqData, gamma: f64) -> LocReport {
    let cand_sets = select_candidate_complexes(m);
    let complexes: Vec<LocalComplexIIT> = cand_sets
        .iter()
        .map(|nodes| build_local_complex_iit(m, seq, nodes.clone()))
        .collect();
    let ev_id = eval_mode_loc(m, seq, &complexes, EnsKind::Id, gamma, None);
    let ev_dep = eval_mode_loc(m, seq, &complexes, EnsKind::Dep, gamma, None);
    let ev_abs = eval_mode_loc(m, seq, &complexes, EnsKind::Abs, gamma, None);
    let mut s_ref = f64::INFINITY;
    for &sgn in &[1.0, -1.0] {
        let m_ref = m.perturbed_ref(sgn);
        let c_ref: Vec<LocalComplexIIT> = cand_sets
            .iter()
            .map(|nodes| build_local_complex_iit(&m_ref, seq, nodes.clone()))
            .collect();
        let ev_ref = eval_mode_loc(
            &m_ref,
            seq,
            &c_ref,
            EnsKind::Id,
            gamma,
            Some(&ev_id.cal_by_complex),
        );
        if ev_ref.score < s_ref {
            s_ref = ev_ref.score;
        }
    }
    let phi_sharp = ev_id.score.min(ev_dep.score).min(ev_abs.score).min(s_ref);
    let eta_max_id = ev_id.eta_u.iter().copied().fold(0.0f64, f64::max);
    LocReport {
        phi_sharp,
        s_id: ev_id.score,
        s_dep: ev_dep.score,
        s_abs: ev_abs.score,
        s_ref,
        g_abd_id: ev_id.g_abd,
        eta_max_id,
    }
}

fn eval_localized(m: &CondModel, seq: &SeqData) -> LocReport {
    eval_localized_gamma(m, seq, 1.0)
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn sign(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }
}

// =========================================================================
// CHERCHEUR CONNEXIONNISTE ASYMETRIQUE F_THETA (BANC S2 : 20 PARAMETRES)
// =========================================================================
const N_THETA: usize = 20;

#[derive(Clone)]
struct SeekerTheta {
    p: [f64; N_THETA],
}

impl SeekerTheta {
    fn init() -> Self {
        Self {
            p: [
                0.85, // 0: eta_kyh
                0.95, // 1: eta_khy
                1.20, // 2: eta_g
                1.15, // 3: eta_r_hold
                1.05, // 4: eta_r_phase
                0.08, // 5: decay_w
                0.35, // 6: beta_u
                0.35, // 7: gamma_u
                1.20, // 8: kappa_riv
                0.30, // 9: kappa_idle
                0.45, // 10: alpha_asym
                0.25, // 11: alpha_sym
                1.00, // 12: w_m0 (lag court)
                1.20, // 13: w_m1 (lag moyen)
                0.80, // 14: w_m2 (lag long)
                1.25, // 15: w_order (trace bilineaire antisymetrique d'ordre)
                1.15, // 16: w_phase (trace de phase par symbole)
                0.05, // 17: lambda_span (attenuation a travers frontiere de fourche)
                0.20, // 18: th_bridge
                0.18, // 19: th_reset
            ],
        }
    }

    #[inline]
    fn pos(&self, idx: usize) -> f64 {
        self.p[idx].max(0.0)
    }
}

struct RecurrentTraces {
    zeta: Vec<Vec<Vec<f64>>>,         // [3][n_trans][c]
    pres_tr: Vec<Vec<f64>>,           // [n_trans][c]
    order_tr: Vec<Vec<Vec<Vec<f64>>>>, // [2][n_trans][c][c]
    phase_tr: Vec<Vec<f64>>,          // [n_trans][c]
    max_phase_flips: Vec<usize>,      // [c]
    is_fork_src: Vec<bool>,           // [c]
}

fn compute_recurrent_traces(seq: &SeqData, lambda_span: f64) -> RecurrentTraces {
    let c = seq.c;
    let n_trans = seq.y.len().saturating_sub(1);

    let mut is_fork_src = vec![false; c];
    for y in 0..c {
        let mut n_succ = 0usize;
        for yn in 0..c {
            if seq.p_bi[y][yn] > 1e-6 {
                n_succ += 1;
            }
        }
        if n_succ >= 2 {
            is_fork_src[y] = true;
        }
    }

    let alphas = [0.0f64, 0.55, 0.85];
    let mut zeta = vec![vec![vec![0.0f64; c]; n_trans]; 3];
    for d in 0..3 {
        let mut tr = vec![0.0f64; c];
        for t in 0..n_trans {
            if t > 0 {
                let y_prev = seq.y[t - 1];
                let cross_span = t >= 2 && is_fork_src[seq.y[t - 2]] && !is_fork_src[y_prev];
                let att = if cross_span { lambda_span } else { 1.0 };
                for k in 0..c {
                    tr[k] *= alphas[d] * att;
                }
                tr[y_prev] += (1.0 - alphas[d]) * att;
            }
            zeta[d][t].copy_from_slice(&tr);
        }
    }

    let mut pres_tr = vec![vec![0.0f64; c]; n_trans];
    {
        let mut cur_pres = vec![0.0f64; c];
        for t in 0..n_trans {
            if t > 0 {
                let y_prev = seq.y[t - 1];
                let cross_span = t >= 2 && is_fork_src[seq.y[t - 2]] && !is_fork_src[y_prev];
                if cross_span {
                    for k in 0..c {
                        cur_pres[k] *= lambda_span;
                    }
                }
                cur_pres[y_prev] = (cur_pres[y_prev] + 1.0).min(1.0);
            }
            pres_tr[t].copy_from_slice(&cur_pres);
        }
    }

    let order_alphas = [0.55f64, 0.85];
    let mut order_tr = vec![vec![vec![vec![0.0f64; c]; c]; n_trans]; 2];
    for d in 0..2 {
        let a = order_alphas[d];
        let mut lin = vec![0.0f64; c];
        let mut mat = vec![vec![vec![0.0f64; c]; c]; 1];
        for t in 0..n_trans {
            if t > 0 {
                let y_prev = seq.y[t - 1];
                let cross_span = t >= 2 && is_fork_src[seq.y[t - 2]] && !is_fork_src[y_prev];
                let att = if cross_span { lambda_span } else { 1.0 };
                for u in 0..c {
                    for v in 0..c {
                        mat[0][u][v] *= a * att;
                    }
                    if u != y_prev {
                        let d_uv = lin[u] * att;
                        mat[0][u][y_prev] += d_uv;
                        mat[0][y_prev][u] -= d_uv;
                    }
                }
                for u in 0..c {
                    lin[u] *= a * att;
                }
                lin[y_prev] += (1.0 - a) * att;
            }
            for u in 0..c {
                order_tr[d][t][u].copy_from_slice(&mat[0][u]);
            }
        }
    }

    let mut phase_tr = vec![vec![1.0f64; c]; n_trans];
    let mut max_phase_flips = vec![0usize; c];
    {
        let mut cur_phase = vec![1.0f64; c];
        let mut cur_flips = vec![0usize; c];
        for t in 0..n_trans {
            let yt = seq.y[t];
            let post_fork_outcome = t >= 2 && is_fork_src[seq.y[t - 2]] && !is_fork_src[seq.y[t - 1]];
            if post_fork_outcome {
                for k in 0..c {
                    cur_phase[k] = 1.0;
                    cur_flips[k] = 0;
                }
            }
            phase_tr[t].copy_from_slice(&cur_phase);
            cur_phase[yt] = -cur_phase[yt];
            cur_flips[yt] += 1;
            if cur_flips[yt] > max_phase_flips[yt] {
                max_phase_flips[yt] = cur_flips[yt];
            }
        }
    }

    RecurrentTraces {
        zeta,
        pres_tr,
        order_tr,
        phase_tr,
        max_phase_flips,
        is_fork_src,
    }
}

fn fork_explainability(
    seq: &SeqData,
    traces: &RecurrentTraces,
    yf: usize,
    min_br_cnt: usize,
    w_m: &[f64; 3],
    w_order: f64,
    w_phase: f64,
) -> f64 {
    let c = seq.c;
    let n_trans = seq.y.len().saturating_sub(1);
    let mut br: Vec<(usize, usize)> = (0..c)
        .filter(|&ct| seq.p_bi[yf][ct] > 0.05 && seq.bi_cnt[yf][ct] >= min_br_cnt)
        .map(|ct| (seq.bi_cnt[yf][ct], ct))
        .collect();
    br.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    if br.len() < 2 {
        return 0.0;
    }
    let cp_pos = br[0].1;
    let neg_branches: Vec<usize> = br[1..].iter().map(|&(_, ct)| ct).collect();
    let neg_share = 1.0 / neg_branches.len() as f64;

    let mut corr_lag = vec![0.0f64; c];
    let mut corr_ord = vec![vec![0.0f64; c]; c];
    let mut corr_phs = vec![0.0f64; c];
    let mut cnt_f = 0.0;
    for t in 0..n_trans {
        if seq.y[t] != yf {
            continue;
        }
        let yn = seq.y[t + 1];
        let sgn_t = if yn == cp_pos {
            1.0
        } else if neg_branches.contains(&yn) {
            -neg_share
        } else {
            continue;
        };
        cnt_f += 1.0;
        for cp in 0..c {
            let tr_val = w_m[0] * traces.zeta[0][t][cp]
                + w_m[1] * traces.zeta[1][t][cp]
                + w_m[2] * traces.zeta[2][t][cp];
            corr_lag[cp] += sgn_t * tr_val;
            corr_phs[cp] += sgn_t * traces.phase_tr[t][cp];
            for cq in 0..c {
                let o_val =
                    0.5 * (traces.order_tr[0][t][cp][cq] + traces.order_tr[1][t][cp][cq]);
                corr_ord[cp][cq] += sgn_t * o_val;
            }
        }
    }
    if cnt_f < 1.0 {
        return 0.0;
    }
    let max_lag = corr_lag.iter().map(|x| (x / cnt_f).abs()).fold(0.0f64, f64::max);
    let max_phs = (0..c)
        .filter(|&cp| traces.max_phase_flips[cp] >= 2)
        .map(|cp| (corr_phs[cp] / cnt_f).abs() * w_phase)
        .fold(0.0f64, f64::max);
    let mut max_ord = 0.0f64;
    for u in 0..c {
        for v in 0..c {
            let val = (corr_ord[u][v] / cnt_f) * w_order;
            if val > max_ord {
                max_ord = val;
            }
        }
    }
    max_lag.max(max_phs).max(max_ord)
}

fn run_seeker(theta: &SeekerTheta, seq: &SeqData, m_h: usize, t_steps: usize) -> CondModel {
    let c = seq.c;
    let l = seq.y.len();
    let n_trans = l.saturating_sub(1);
    let mut m = CondModel::from_seq(seq, m_h);
    if n_trans == 0 || m_h == 0 {
        return m;
    }

    let mut z_slot = vec![0.0f64; m_h];
    for j in 0..m_h {
        z_slot[j] = 1.0 - 0.15 * j as f64;
    }
    let mut u_fat = vec![0.0f64; m_h];

    let eta_kyh = theta.pos(0);
    let eta_khy = theta.pos(1);
    let eta_g = theta.pos(2);
    let eta_r_hold = theta.pos(3);
    let eta_r_phase = theta.pos(4);
    let decay_w = theta.p[5].clamp(0.0, 0.4);
    let beta_u = theta.pos(6).min(1.5);
    let gamma_u = theta.p[7].clamp(0.05, 0.9);
    let kappa_riv = theta.pos(8);
    let kappa_idle = theta.pos(9);
    let alpha_asym = theta.p[10].clamp(-1.5, 1.5);
    let alpha_sym = theta.p[11].clamp(-1.0, 1.0);
    let w_m = [theta.pos(12), theta.pos(13), theta.pos(14)];
    let w_order = theta.pos(15);
    let w_phase = theta.pos(16);
    let lambda_span = theta.pos(17).clamp(0.0, 0.8);
    let th_bridge = theta.pos(18).clamp(0.02, 0.8);
    let th_reset = theta.pos(19).clamp(0.02, 0.8);

    let traces = compute_recurrent_traces(seq, lambda_span);
    let min_br_cnt = if n_trans >= 10 { 2 } else { 1 };
    let mut fork_exp = vec![0.0f64; c];
    for yf in 0..c {
        if traces.is_fork_src[yf] {
            fork_exp[yf] =
                fork_explainability(seq, &traces, yf, min_br_cnt, &w_m, w_order, w_phase);
        }
    }

    for _tau in 0..t_steps {
        let cache = FastModelCache::build(&m);
        let mut q = vec![0.5; m_h];
        let mut dists = vec![Vec::new(); n_trans];
        let mut r_miss = vec![0.0; n_trans];
        for t in 0..n_trans {
            let y_cur = seq.y[t];
            let y_nxt = seq.y[t + 1];
            let (p_obs, dist, qn) = fast_filter_step(&m, &cache, y_cur, y_nxt, &q);
            let p_bi = seq.p_bi[y_cur][y_nxt];
            dists[t] = dist;
            if p_bi < 0.999 {
                r_miss[t] = (-log2_safe(p_obs)).max(0.0);
            }
            q = qn;
        }

        let mut solo_cr = vec![vec![0.0; n_trans]; m_h];
        let mut slot_cr_sum = vec![0.0; m_h];
        let mut slot_cont_sum = vec![0.0; m_h];
        for j in 0..m_h {
            let m_solo = m.extract_solo(seq, j);
            let c_solo = FastModelCache::build(&m_solo);
            let mut qs = vec![0.5; 1];
            for t in 0..n_trans {
                let (ps, _, qsn) = fast_filter_step(&m_solo, &c_solo, seq.y[t], seq.y[t + 1], &qs);
                let p_bi = seq.p_bi[seq.y[t]][seq.y[t + 1]];
                let cr = (log2_safe(ps) - log2_safe(p_bi)).max(0.0);
                let ct = (log2_safe(p_bi) - log2_safe(ps)).max(0.0);
                solo_cr[j][t] = cr;
                slot_cr_sum[j] += cr / n_trans as f64;
                slot_cont_sum[j] += ct / n_trans as f64;
                qs = qsn;
            }
        }

        let mut fork_err = vec![0.0; c];
        let mut branch_unexpl = vec![vec![0.0; c]; c];
        for t in 0..n_trans {
            let yf = seq.y[t];
            let yn = seq.y[t + 1];
            if traces.is_fork_src[yf] && seq.bi_cnt[yf][yn] >= min_br_cnt && r_miss[t] > 1e-4 {
                let resid = (r_miss[t] * (1.0 - dists[t][yn]).max(0.0)) / n_trans as f64;
                fork_err[yf] += resid;
                branch_unexpl[yf][yn] += resid;
            }
        }

        let mut rival = vec![0.0; m_h];
        for j in 0..m_h {
            let mut mx = 0.0f64;
            for k in 0..m_h {
                if k == j {
                    continue;
                }
                let mut ov = 0.0;
                for t in 0..n_trans {
                    ov += solo_cr[j][t].min(solo_cr[k][t]);
                }
                ov /= n_trans as f64;
                if j > k && ov > mx {
                    mx = ov;
                }
            }
            rival[j] = mx;
        }

        let mut z_next = vec![0.0; m_h];
        for j in 0..m_h {
            let w_norm: f64 = (0..c)
                .map(|r| m.k_yh[r][j].abs() + m.k_hy[j][r].abs() + m.r_self[j][r].abs())
                .sum::<f64>()
                / (c as f64);
            let idle = sigmoid(10.0 * (0.02 - slot_cr_sum[j])) * w_norm;
            let omega_j = slot_cont_sum[j] + kappa_riv * rival[j] + kappa_idle * idle;
            u_fat[j] = (1.0 - gamma_u) * u_fat[j] + gamma_u * omega_j;
            let mut msg = 0.0;
            for k in 0..m_h {
                if k == j {
                    continue;
                }
                let asym = if j > k { -alpha_asym } else { alpha_asym };
                msg += (alpha_sym + asym) * z_slot[k] * (1.0 + slot_cr_sum[k]);
            }
            z_next[j] =
                (0.7 * z_slot[j] + 0.3 * (msg - beta_u * u_fat[j]).tanh()).clamp(-2.0, 2.0);
        }
        z_slot = z_next;

        let mut open_forks: Vec<(f64, usize)> = (0..c)
            .filter(|&yf| traces.is_fork_src[yf] && fork_err[yf] > 2e-3)
            .map(|yf| (fork_err[yf] * (0.05 + fork_exp[yf]), yf))
            .collect();
        open_forks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));

        let mut free_slot: Option<usize> = None;
        for j in 0..m_h {
            if slot_cr_sum[j] < 0.03 {
                free_slot = Some(j);
                break;
            }
        }

        for j in 0..m_h {
            let erod = (1.0 - decay_w - beta_u * u_fat[j]).clamp(0.1, 1.0);
            for r in 0..c {
                m.k_yh[r][j] *= erod;
            }
            for col in 0..c {
                m.k_hy[j][col] *= erod;
                m.r_self[j][col] *= erod;
                m.g_src[j][col] *= erod;
            }
            m.b_h[j] *= erod;

            let target_yf = if slot_cr_sum[j] >= 0.03 {
                let mut best_y = None;
                let mut best_g = 0.1f64;
                for y in 0..c {
                    if m.g_src[j][y].abs() > best_g && traces.is_fork_src[y] {
                        best_g = m.g_src[j][y].abs();
                        best_y = Some(y);
                    }
                }
                best_y
            } else if free_slot == Some(j) {
                open_forks.first().map(|&(_, yf)| yf)
            } else {
                None
            };

            let Some(yf) = target_yf else {
                continue;
            };

            let mut active_br: Vec<(f64, usize)> = (0..c)
                .filter(|&ct| seq.p_bi[yf][ct] > 0.05 && seq.bi_cnt[yf][ct] >= min_br_cnt)
                .map(|ct| {
                    let score_br = if slot_cr_sum[j] >= 0.03 {
                        m.k_yh[ct][j].abs() + branch_unexpl[yf][ct]
                    } else {
                        branch_unexpl[yf][ct]
                    };
                    (score_br, ct)
                })
                .collect();
            active_br.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            if active_br.len() < 2 {
                continue;
            }

            let cp_pos = active_br[0].1;
            let neg_branches: Vec<usize> = active_br[1..].iter().map(|&(_, ct)| ct).collect();
            let neg_share = 1.0 / neg_branches.len() as f64;

            let mut corr_lag = vec![0.0f64; c];
            let mut corr_pres = vec![0.0f64; c];
            let mut corr_ord = vec![vec![0.0f64; c]; c];
            let mut corr_phs = vec![0.0f64; c];
            let mut cnt_f = 0.0;

            for t in 0..n_trans {
                if seq.y[t] != yf {
                    continue;
                }
                let yn = seq.y[t + 1];
                let sgn_t = if yn == cp_pos {
                    1.0
                } else if neg_branches.contains(&yn) {
                    -neg_share
                } else {
                    continue;
                };
                cnt_f += 1.0;
                for cp in 0..c {
                    let tr_val = w_m[0] * traces.zeta[0][t][cp]
                        + w_m[1] * traces.zeta[1][t][cp]
                        + w_m[2] * traces.zeta[2][t][cp];
                    corr_lag[cp] += sgn_t * tr_val;
                    corr_pres[cp] += sgn_t * traces.pres_tr[t][cp];
                    corr_phs[cp] += sgn_t * traces.phase_tr[t][cp];
                    for cq in 0..c {
                        let o_val = 0.5
                            * (traces.order_tr[0][t][cp][cq] + traces.order_tr[1][t][cp][cq]);
                        corr_ord[cp][cq] += sgn_t * o_val;
                    }
                }
            }
            if cnt_f < 1.0 {
                continue;
            }

            for cp in 0..c {
                corr_lag[cp] /= cnt_f;
                corr_pres[cp] /= cnt_f;
                corr_phs[cp] = if traces.max_phase_flips[cp] >= 2 {
                    corr_phs[cp] / cnt_f
                } else {
                    0.0
                };
                for cq in 0..c {
                    corr_ord[cp][cq] /= cnt_f;
                }
            }

            let max_lag = corr_lag.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            let max_pres = corr_pres.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            let max_phs = corr_phs.iter().map(|x| x.abs()).fold(0.0f64, f64::max) * w_phase;
            let mut max_ord = 0.0f64;
            let mut best_u = 0usize;
            let mut best_v = 0usize;
            for u in 0..c {
                for v in 0..c {
                    let val = corr_ord[u][v] * w_order;
                    if val > max_ord {
                        max_ord = val;
                        best_u = u;
                        best_v = v;
                    }
                }
            }

            m.g_src[j][yf] += eta_g * (1.0 + fork_err[yf]);
            m.k_yh[cp_pos][j] += eta_kyh * 2.5;
            for &cn in &neg_branches {
                m.k_yh[cn][j] -= eta_kyh * 2.5 * neg_share;
            }

            let mut cooc_before = vec![0.0f64; c];
            let mut after_fork = vec![0.0f64; c];
            for t in 1..n_trans {
                if seq.y[t] == yf {
                    cooc_before[seq.y[t - 1]] += 1.0 / cnt_f;
                    if t >= 2 {
                        cooc_before[seq.y[t - 2]] += 1.0 / cnt_f;
                    }
                }
                if seq.y[t - 1] == cp_pos || neg_branches.contains(&seq.y[t - 1]) {
                    after_fork[seq.y[t]] += 1.0 / cnt_f;
                }
            }

            if max_phs > max_lag * 1.15 && max_phs > max_ord && max_phs > 0.25 {
                let mut best_phs_c = 0usize;
                let mut best_phs_v = -1.0f64;
                for cp in 0..c {
                    if cp != yf
                        && traces.max_phase_flips[cp] >= 2
                        && corr_phs[cp].abs() > best_phs_v + 1e-9
                    {
                        best_phs_v = corr_phs[cp].abs();
                        best_phs_c = cp;
                    }
                }
                if corr_phs[best_phs_c] < 0.0 {
                    m.k_yh[cp_pos][j] -= eta_kyh * 5.0;
                    for &cn in &neg_branches {
                        m.k_yh[cn][j] += eta_kyh * 5.0 * neg_share;
                    }
                }
                for cp in 0..c {
                    if cp == yf {
                        continue;
                    }
                    if cp == best_phs_c {
                        m.r_self[j][cp] -= eta_r_phase * 3.0;
                    } else if after_fork[cp] > th_reset {
                        m.k_hy[j][cp] -= eta_khy * 3.0;
                    } else if cooc_before[cp] > th_bridge {
                        m.r_self[j][cp] += eta_r_hold * 2.5;
                    }
                }
                m.r_self[j][yf] += eta_r_hold * 2.5;
            } else if max_ord > max_pres * 1.15 && max_ord > 0.10 {
                m.k_hy[j][best_v] += eta_khy * 3.5;
                m.k_hy[j][best_u] -= eta_khy * 3.5;
                for cp in 0..c {
                    if cp == best_u || cp == best_v {
                        continue;
                    }
                    if cooc_before[cp] > th_bridge || cp == yf {
                        m.r_self[j][cp] += eta_r_hold * 2.5;
                    }
                }
            } else if max_lag > 0.05 {
                for cp in 0..c {
                    let v = corr_lag[cp];
                    if v.abs() > 0.15 * max_lag {
                        m.k_hy[j][cp] += eta_khy * 3.5 * (v / max_lag);
                    }
                }
                if traces.is_fork_src[cp_pos] && seq.p_bi[cp_pos][yf] > 0.05 {
                    m.g_src[j][cp_pos] += eta_g * (1.0 + fork_err[cp_pos]);
                }
                for &cn in &neg_branches {
                    if traces.is_fork_src[cn] && seq.p_bi[cn][yf] > 0.05 {
                        m.g_src[j][cn] += eta_g * (1.0 + fork_err[cn]);
                    }
                }
                let mut bridge_freq = vec![0.0f64; c];
                for t in 1..n_trans {
                    if seq.y[t] == yf {
                        bridge_freq[seq.y[t - 1]] += 1.0 / cnt_f;
                    }
                }
                for cp in 0..c {
                    if (bridge_freq[cp] > th_bridge || cp == yf)
                        && corr_lag[cp].abs() < 0.15 * max_lag
                    {
                        m.r_self[j][cp] += eta_r_hold * 2.5;
                    }
                }
            }
        }
        m.project_budget_l1(W_MAX_L1);
    }

    for j in 0..m_h {
        let active_w: f64 = (0..c)
            .map(|r| m.k_yh[r][j].abs() + m.k_hy[j][r].abs() + m.g_src[j][r].abs())
            .sum();
        if active_w > 1e-6 {
            let solo = m.extract_solo(seq, j);
            let rep_solo = eval_localized(&solo, seq);
            if rep_solo.phi_sharp <= 1e-4 {
                m.zero_slot(j);
            }
        }
    }

    m
}

fn permute_blocks_and_bytes(eff: &[u8]) -> Vec<u8> {
    let half = eff.len() / 2;
    let mut swapped = Vec::with_capacity(eff.len());
    swapped.extend_from_slice(&eff[half..]);
    swapped.extend_from_slice(&eff[..half]);
    swapped
        .into_iter()
        .map(|b| b.wrapping_mul(179).wrapping_add(43))
        .collect()
}

fn main() {
    println!("==========================================================================================================");
    println!("BANC S2 : CHERCHEUR CONNEXIONNISTE ASYMETRIQUE F_THETA + TRACES BILINEAIRES/PHASE + FALSIFICATION OOD");
    println!("==========================================================================================================");

    let episodes: [(&str, &[u8], usize); 4] = [
        ("E1_Pair", b"0011001100110011", 2),
        ("E2_Bridge", b"aMNcbMNdaMNcbMNdaMNcbMNd", 2),
        ("L3_Parity", b"s00pEs01pOs10pOs11pEs00pEs01pOs10pOs11pE", 3),
        ("E3_TwoMod", b"001100110011#aMNcbMNdaMNcbMNd", 3),
    ];

    let seqs: Vec<SeqData> = episodes.iter().map(|&(_, b, _)| build_seq_data(b)).collect();
    let t_steps = 8usize;

    let eval_suite = |th: &SeekerTheta, gamma: f64| -> (f64, Vec<LocReport>) {
        let mut sum = 0.0;
        let mut reps = Vec::with_capacity(episodes.len());
        for (i, &(_, _, mh)) in episodes.iter().enumerate() {
            let h = run_seeker(th, &seqs[i], mh, t_steps);
            let r = eval_localized_gamma(&h, &seqs[i], gamma);
            sum += r.phi_sharp;
            reps.push(r);
        }
        (sum / episodes.len() as f64, reps)
    };

    let mut theta = SeekerTheta::init();
    let (init_mean, init_reps) = eval_suite(&theta, 1.0);
    println!(
        "\n--- Etat initial (avant entrainement, gamma=1.0) | Moyenne phi# = {:.4} ---",
        init_mean
    );
    for (i, &(name, _, _)) in episodes.iter().enumerate() {
        println!(
            "  {:<12} | phi#={:>7.4} | S_Id={:>7.4} | S_dep={:>7.4} | S_abs={:>7.4} | S_ref={:>7.4} | G_abd={:>7.4}",
            name,
            init_reps[i].phi_sharp,
            init_reps[i].s_id,
            init_reps[i].s_dep,
            init_reps[i].s_abs,
            init_reps[i].s_ref,
            init_reps[i].g_abd_id
        );
    }

    let n_iters = 30usize;
    let n_pairs = 6usize;
    let sigma = 0.08f64;
    let lr = 0.06f64;
    let mut m_adam = [0.0f64; N_THETA];
    let mut v_adam = [0.0f64; N_THETA];
    let mut rng = SplitMix64(0x5EED_2026_CAFE_0002);
    let mut best_theta = theta.clone();
    let mut best_val = init_mean;
    let t_train = Instant::now();

    println!(
        "\n--- Entrainement F_Theta ({} pas Adam/NES, homotopie gamma 0.0 -> 1.0) ---",
        n_iters
    );
    for it in 1..=n_iters {
        let gamma = ((it as f64) / (n_iters as f64 * 0.4)).min(1.0);
        let mut grad = [0.0f64; N_THETA];
        for _ in 0..n_pairs {
            let mut eps = [0.0f64; N_THETA];
            for k in 0..N_THETA {
                eps[k] = rng.sign();
            }
            let mut th_p = theta.clone();
            let mut th_m = theta.clone();
            for k in 0..N_THETA {
                th_p.p[k] += sigma * eps[k];
                th_m.p[k] -= sigma * eps[k];
            }
            let (fp, _) = eval_suite(&th_p, gamma);
            let (fm, _) = eval_suite(&th_m, gamma);
            let diff = (fp - fm) / (2.0 * sigma * n_pairs as f64);
            for k in 0..N_THETA {
                grad[k] += diff * eps[k];
            }
        }
        let b1 = 0.9;
        let b2 = 0.999;
        for k in 0..N_THETA {
            m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * grad[k];
            v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * grad[k] * grad[k];
            let mh = m_adam[k] / (1.0 - b1.powi(it as i32));
            let vh = v_adam[k] / (1.0 - b2.powi(it as i32));
            theta.p[k] += lr * mh / (vh.sqrt() + 1e-8);
        }
        let (val_exact, _) = eval_suite(&theta, 1.0);
        if val_exact > best_val {
            best_val = val_exact;
            best_theta = theta.clone();
        }
        if it == 1 || it % 5 == 0 || it == n_iters {
            println!(
                "  iter {:>2}/{} | gamma={:.2} | phi#(gamma=1)={:.4} | best={:.4}",
                it, n_iters, gamma, val_exact, best_val
            );
        }
    }

    let dt_train = t_train.elapsed().as_secs_f64();
    let t_inf = Instant::now();
    let (fin_mean, fin_reps) = eval_suite(&best_theta, 1.0);
    let dt_inf_ms = t_inf.elapsed().as_secs_f64() * 1e3 / episodes.len() as f64;

    println!(
        "\n--- Bilan Entrainement F_Theta ({:.2}s | inference moyenne {:.2} ms/episode) ---",
        dt_train, dt_inf_ms
    );
    println!(
        "{:<12} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6}",
        "Episode", "phi#", "S_Id", "S_dep", "S_abs", "S_ref", "G_abd", "etaMax"
    );
    println!("{}", "-".repeat(82));
    for (i, &(name, _, _)) in episodes.iter().enumerate() {
        let r = &fin_reps[i];
        println!(
            "{:<12} | {:>8.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>6.3}",
            name, r.phi_sharp, r.s_id, r.s_dep, r.s_abs, r.s_ref, r.g_abd_id, r.eta_max_id
        );
    }

    println!("\n--- Batterie Hors-Distribution Zero-Shot (best_theta fige) ---");

    let seq_null = build_seq_data(b"ababcbcacbacababcbcacbacababcbcacbacab");
    let h_null = run_seeker(&best_theta, &seq_null, 2, t_steps);
    let r_null = eval_localized(&h_null, &seq_null);

    let seq_order = build_seq_data(b"ABMNcBAMNdABMNcBAMNdABMNcBAMNd");
    let h_order = run_seeker(&best_theta, &seq_order, 2, t_steps);
    let r_order = eval_localized(&h_order, &seq_order);

    let seq_tern = build_seq_data(b"aMNcbMNdeMNfaMNcbMNdeMNfaMNcbMNdeMNf");
    let h_tern = run_seeker(&best_theta, &seq_tern, 2, t_steps);
    let r_tern = eval_localized(&h_tern, &seq_tern);

    let seq_nonalt = build_seq_data(b"aMNcaMNcbMNdbMNdaMNcaMNcbMNdbMNd");
    let h_nonalt = run_seeker(&best_theta, &seq_nonalt, 2, t_steps);
    let r_nonalt = eval_localized(&h_nonalt, &seq_nonalt);
    let mut leak_cd = 0.0f64;
    for (idx, &b) in seq_nonalt.class_to_byte.iter().enumerate() {
        if b == b'c' || b == b'd' {
            for j in 0..h_nonalt.m_h {
                if h_nonalt.k_hy[j][idx] > leak_cd {
                    leak_cd = h_nonalt.k_hy[j][idx];
                }
            }
        }
    }

    let perm_bytes = permute_blocks_and_bytes(b"aMNcbMNdaMNcbMNdaMNcbMNd");
    let seq_perm = build_seq_data(&perm_bytes);
    let h_perm = run_seeker(&best_theta, &seq_perm, 2, t_steps);
    let r_perm = eval_localized(&h_perm, &seq_perm);
    let eq_err = (r_perm.phi_sharp - fin_reps[1].phi_sharp).abs();

    let ood_list = [
        ("T1_NullMarkov1", &r_null),
        ("T2_NonCommOrder", &r_order),
        ("T3_TernaryFork", &r_tern),
        ("T4_NonAltBlocks", &r_nonalt),
        ("T5_PermOrderApp", &r_perm),
    ];
    println!(
        "{:<16} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6}",
        "Test OOD", "phi#", "S_Id", "S_dep", "S_abs", "S_ref", "G_abd", "etaMax"
    );
    println!("{}", "-".repeat(86));
    for &(name, r) in &ood_list {
        println!(
            "{:<16} | {:>8.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>6.3}",
            name, r.phi_sharp, r.s_id, r.s_dep, r.s_abs, r.s_ref, r.g_abd_id, r.eta_max_id
        );
    }

    println!("\n--- Diagnostic poids F_Theta sur T4_NonAltBlocks (aMNcaMNcbMNdbMNd) ---");
    for j in 0..h_nonalt.m_h {
        println!("  Slot h{}: b_h={:+.2}", j, h_nonalt.b_h[j]);
        for c in 0..seq_nonalt.c {
            let ch = seq_nonalt.class_to_byte[c] as char;
            println!(
                "    '{}' | k_hy={:+6.2} | r_self={:+6.2} | g_src={:+6.2} | k_yh={:+6.2}",
                ch, h_nonalt.k_hy[j][c], h_nonalt.r_self[j][c], h_nonalt.g_src[j][c], h_nonalt.k_yh[c][j]
            );
        }
    }

    let mut passed = 0usize;
    let mut total = 0usize;
    let mut record = |ok: bool, desc: &str, a: f64, b: f64| {
        total += 1;
        if ok {
            passed += 1;
        }
        println!(
            "  [{}] {:<58} ({:>8.4} vs {:>8.4})",
            if ok { "PASS" } else { "FAIL" },
            desc,
            a,
            b
        );
    };

    println!("\nVerdicts Banc S2 (Entrainement + 5 Tests Adversariaux Zero-Shot):");
    record(fin_reps[0].phi_sharp > 0.50, "E1_Pair abduit par F_Theta (> 0.50)", fin_reps[0].phi_sharp, 0.50);
    record(fin_reps[1].phi_sharp > 0.40, "E2_Bridge abduit par F_Theta (> 0.40)", fin_reps[1].phi_sharp, 0.40);
    record(fin_reps[2].phi_sharp > 0.05, "L3_Parity (XOR sans xi_tog) (> 0.05)", fin_reps[2].phi_sharp, 0.05);
    record(fin_reps[3].phi_sharp > 0.40, "E3_TwoMod (2 modules) (> 0.40)", fin_reps[3].phi_sharp, 0.40);
    record(fin_mean >= init_mean - 1e-9, "Entrainement monotone (best >= init)", fin_mean, init_mean);
    record(r_null.phi_sharp <= 1e-4, "T1_NullMarkov1 zero hallucination (<= 0.0001)", r_null.phi_sharp, 0.0001);
    record(r_order.phi_sharp > 0.30, "T2_NonCommOrder AB vs BA (> 0.30)", r_order.phi_sharp, 0.30);
    record(r_tern.phi_sharp > 0.25, "T3_TernaryFork K=3 multi-slots (> 0.25)", r_tern.phi_sharp, 0.25);
    record(r_nonalt.phi_sharp > 0.28 && leak_cd <= 1e-6, "T4_NonAltBlocks sans fuite 'c'/'d' (> 0.28)", r_nonalt.phi_sharp, 0.28);
    record(eq_err < 1e-6, "T5_PermOrderApp equivariance stricte (< 1e-6)", eq_err, 1e-6);

    println!("==========================================================================================================");
    println!(
        "BILAN GLOBAL BANC S2 : {}/{} ({})",
        passed,
        total,
        if passed == total { "TOUT PASSE" } else { "ECHEC DETECTE" }
    );
    println!("==========================================================================================================");
}
