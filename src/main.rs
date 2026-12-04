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
#[inline]
fn inhib_mod(a: f64, sgn: f64) -> f64 {
    a * sgn - a.abs()
}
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
    k_yy0: Vec<Vec<f64>>, 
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
    let mut k_yy0 = vec![vec![-6.0; c]; c];
    for prev in 0..c {
        for next in 0..c {
            let p = p_bi[prev][next];
            if p > 1e-12 {
                k_yy0[next][prev] = (4.0 + p.ln()).clamp(-6.0, W_MAX_L1);
            }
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
    compute_seq_stats(y, c, class_to_byte, byte_to_class)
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
    fn build_full_tpm(&self) -> FullTpm {
        let c = self.c;
        let m_h = self.m_h;
        let n_h = 1usize << m_h;
        let n_s = c * n_h;
        let mut p_y = vec![vec![0.0; c]; n_s];
        let mut p_h1 = vec![vec![0.0; m_h]; n_s];
        let mut p_h_dist = vec![vec![0.0; n_h]; n_s];
        let mut logits = vec![0.0; c];
        let mut g_tanh = vec![vec![0.0; c]; m_h];
        for j in 0..m_h {
            for y in 0..c {
                g_tanh[j][y] = self.g_src[j][y].tanh();
            }
        }
        for y in 0..c {
            for h in 0..n_h {
                let s = y * n_h + h;
                for yn in 0..c {
                    let mut l = self.k_yy[yn][y];
                    for j in 0..m_h {
                        let sgn = if ((h >> j) & 1) == 1 { 1.0 } else { -1.0 };
                        l += inhib_mod(g_tanh[j][y] * self.k_yh[yn][j], sgn);
                    }
                    logits[yn] = l;
                }
                softmax(&logits, &mut p_y[s]);
                for i in 0..m_h {
                    let mut l = self.b_h[i] + self.k_hy[i][y];
                    for j in 0..m_h {
                        let sgn = if ((h >> j) & 1) == 1 { 1.0 } else { -1.0 };
                        let w = if i == j {
                            self.k_hh[i][j] + self.r_self[i][y]
                        } else {
                            self.k_hh[i][j]
                        };
                        l += w * sgn;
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
fn fast_filter_step(
    m: &CondModel,
    cache: &FastModelCache,
    y_cur: usize,
    y_next: usize,
    q_cur: &[f64],
) -> (f64, Vec<f64>) {
    let c = m.c;
    let m_h = m.m_h;
    let act = &cache.active_y_lat[y_cur];
    let mut q_post = q_cur.to_vec();
    let mut logits = vec![0.0; c];
    let mut probs = vec![0.0; c];
    let p_obs = if act.is_empty() {
        for yn in 0..c {
            logits[yn] = m.k_yy[yn][y_cur];
        }
        softmax(&logits, &mut probs);
        probs[y_next]
    } else if act.len() <= 3 {
        let r = act.len();
        let n_comb = 1usize << r;
        let mut p_tot = 0.0;
        let mut p_one = vec![0.0; r];
        for mask in 0..n_comb {
            let mut prior = 1.0;
            for (bp, &j) in act.iter().enumerate() {
                if ((mask >> bp) & 1) == 1 {
                    prior *= q_cur[j];
                } else {
                    prior *= 1.0 - q_cur[j];
                }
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
            let w = prior * probs[y_next];
            p_tot += w;
            for bp in 0..r {
                if ((mask >> bp) & 1) == 1 {
                    p_one[bp] += w;
                }
            }
        }
        if p_tot > 1e-300 {
            for (bp, &j) in act.iter().enumerate() {
                q_post[j] = (p_one[bp] / p_tot).clamp(0.0, 1.0);
            }
        }
        p_tot
    } else {
        let mut base_l = vec![0.0; c];
        for yn in 0..c {
            let mut l = m.k_yy[yn][y_cur];
            for &j in act {
                let a = cache.g_tanh[j][y_cur] * m.k_yh[yn][j];
                l += a * (2.0 * q_cur[j] - 1.0) - a.abs();
            }
            base_l[yn] = l;
        }
        softmax(&base_l, &mut probs);
        let p_pred = probs[y_next];
        for &j in act {
            let qj = q_cur[j];
            let mut l1 = vec![0.0; c];
            let mut l0 = vec![0.0; c];
            for yn in 0..c {
                let delta = cache.g_tanh[j][y_cur] * m.k_yh[yn][j];
                let mean_c = delta * (2.0 * qj - 1.0) - delta.abs();
                l1[yn] = base_l[yn] - mean_c + inhib_mod(delta, 1.0);
                l0[yn] = base_l[yn] - mean_c + inhib_mod(delta, -1.0);
            }
            let mut pr1 = vec![0.0; c];
            let mut pr0 = vec![0.0; c];
            softmax(&l1, &mut pr1);
            softmax(&l0, &mut pr0);
            let num = qj * pr1[y_next];
            let den = num + (1.0 - qj) * pr0[y_next];
            if den > 1e-300 {
                q_post[j] = (num / den).clamp(0.0, 1.0);
            }
        }
        p_pred
    };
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
    (p_obs, q_next)
}
fn compute_fast_p_full(
    m: &CondModel,
    seq: &SeqData,
    kind: EnsKind,
) -> Vec<(f64, f64, f64)> {
    let cache = FastModelCache::build(m);
    let l = seq.y.len();
    let n_trans = l - 1;
    let m_h = m.m_h;
    let c = m.c;
    match kind {
        EnsKind::Id => {
            let w = 1.0 / n_trans as f64;
            let mut q = vec![0.5; m_h];
            let mut out = Vec::with_capacity(n_trans);
            for t in 0..n_trans {
                let (p, qn) = fast_filter_step(m, &cache, seq.y[t], seq.y[t + 1], &q);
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
                    let (p, qn) = fast_filter_step(m, &cache, seq.y[t], seq.y[t + 1], &q);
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
                let (_, qn) = fast_filter_step(m, &cache, seq.y[t], seq.y[t + 1], &q_id[t]);
                q_id[t + 1] = qn;
            }
            let n_masks = l - 2;
            let mut out = Vec::with_capacity(n_masks * DEP_DEPTH);
            let mut logits = vec![0.0; c];
            let mut probs = vec![0.0; c];
            for tm in 1..(l - 1) {
                let extra = (n_trans - (tm + 1)).min(DEP_DEPTH - 1);
                let w = 1.0 / ((n_masks * (1 + extra)) as f64);
                let q_prev = &q_id[tm - 1];
                let y_prev = seq.y[tm - 1];
                let act_p = &cache.active_y_lat[y_prev];
                let mut py_m = vec![0.0; c];
                if act_p.is_empty() {
                    for ym in 0..c {
                        logits[ym] = m.k_yy[ym][y_prev];
                    }
                    softmax(&logits, &mut py_m);
                } else if act_p.len() <= 3 {
                    let r = act_p.len();
                    for mask in 0..(1usize << r) {
                        let mut pr = 1.0;
                        for (bp, &j) in act_p.iter().enumerate() {
                            pr *= if ((mask >> bp) & 1) == 1 { q_prev[j] } else { 1.0 - q_prev[j] };
                        }
                        for ym in 0..c {
                            let mut l = m.k_yy[ym][y_prev];
                            for (bp, &j) in act_p.iter().enumerate() {
                                let sgn = if ((mask >> bp) & 1) == 1 { 1.0 } else { -1.0 };
                                l += inhib_mod(cache.g_tanh[j][y_prev] * m.k_yh[ym][j], sgn);
                            }
                            logits[ym] = l;
                        }
                        softmax(&logits, &mut probs);
                        for ym in 0..c {
                            py_m[ym] += pr * probs[ym];
                        }
                    }
                } else {
                    for ym in 0..c {
                        let mut l = m.k_yy[ym][y_prev];
                        for &j in act_p {
                           let a = cache.g_tanh[j][y_prev] * m.k_yh[ym][j];
                           l += a * (2.0 * q_prev[j] - 1.0) - a.abs();
                        }
                        logits[ym] = l;
                    }
                    softmax(&logits, &mut py_m);
                }
                let mut p_2step = 0.0;
                let mut q_mix = vec![0.0; m_h];
                for ym in 0..c {
                    if py_m[ym] <= 1e-6 {
                        continue;
                    }
                    let (_, q_after_ym) = fast_filter_step(m, &cache, y_prev, ym, q_prev);
                    let (p_nxt, q_after_nxt) = fast_filter_step(m, &cache, ym, seq.y[tm + 1], &q_after_ym);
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
                    let (p, qn) = fast_filter_step(m, &cache, seq.y[t], seq.y[t + 1], &q);
                    out.push((w, p, seq.p_bi[seq.y[t]][seq.y[t + 1]]));
                    q = qn;
                }
            }
            out
        }
    }
}
#[derive(Clone, Copy)]
enum EnsKind {
    Id,
    Dep,
    Abs,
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
                let inv = 1.0 / 16.0;
                for s_idx in 0..8usize {
                    for &flip in &[1.0f64, -1.0f64] {
                        for yn in 0..c {
                            let mut l = base_l[yn];
                            for (bp, &gj) in act_bg_y.iter().enumerate() {
                                let col = (bp % 7) + 1;
                                let walsh = if (s_idx & col).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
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
                    p_h1[su][loc_i] = sigmoid(mu / (1.0 + (std::f64::consts::PI / 8.0) * var).sqrt());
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
struct LocalComplexIIT {
    u_nodes: Vec<usize>,
    tpm_full_c: FullTpm,          
    class_to_red: Vec<usize>,     
    n_hu: usize,
    num_cuts: usize,
    cut_meta: Vec<(usize, usize)>,
    phi_e: Vec<Vec<f64>>,         
    phi_c: Vec<Vec<f64>>,         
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
fn build_local_complex_iit(
    m: &CondModel,
    seq: &SeqData,
    u_nodes: Vec<usize>,
    c_max: usize,
) -> LocalComplexIIT {
    let tpm_u = build_autonomous_tpm_scalable(m, &u_nodes);
    let c_full = m.c;
    let k = u_nodes.len();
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
                deficit[a][b] = 0.0;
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
                let mut p_cut_e = if cut_b { cut_a2b_y[su][an] } else { tpm_y[su][an] };
                for loc_i in 0..k {
                    let in_a = ((a_sub >> loc_i) & 1) == 1;
                    let p1 = if in_a && cut_a {
                        cut_b2a_h[ha_cur][loc_i]
                    } else if !in_a && cut_b {
                        cut_a2b_h[su][loc_i]
                    } else {
                        tpm_h[su][loc_i]
                    };
                    p_cut_e *= if ((hun >> loc_i) & 1) == 1 { p1 } else { 1.0 - p1 };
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
                    p_cut_c *= if ((hu_cur >> loc_i) & 1) == 1 { p1 } else { 1.0 - p1 };
                }
                phi_c[cut_idx][su] = id_pos_fwd(pc_star[su], fwd_sc[su], p_cut_c);
            }
        }
    }
    LocalComplexIIT {
        u_nodes,
        tpm_full_c: tpm_u,
        class_to_red,
        n_hu,
        num_cuts,
        cut_meta,
        phi_e,
        phi_c,
    }
}
fn select_candidate_complexes(m: &CondModel, exact_all: bool) -> Vec<Vec<usize>> {
    let m_h = m.m_h;
    if m_h == 0 {
        return Vec::new();
    }
    if exact_all {
        let mut all = Vec::with_capacity((1usize << m_h) - 1);
        for mask in 1..(1usize << m_h) {
            let nodes: Vec<usize> = (0..m_h).filter(|&i| ((mask >> i) & 1) == 1).collect();
            all.push(nodes);
        }
        return all;
    }
    let mut out: Vec<Vec<usize>> = (0..m_h).map(|i| vec![i]).collect();
    if m_h >= 2 {
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for i in 0..m_h {
            for j in (i + 1)..m_h {
                let mut coup = m.k_hh[i][j].abs() + m.k_hh[j][i].abs();
                for c in 0..m.c {
                    coup += (m.k_yh[c][i].abs() * m.k_yh[c][j].abs()).sqrt();
                }
                if coup > 1e-6 {
                    pairs.push((coup, i, j));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        pairs.truncate(2 * m_h);
        for (_, i, j) in pairs {
            out.push(vec![i, j]);
        }
    }
    out
}
struct ModeEval {
    score: f64,
    g_abd: f64,
    eta_u: Vec<f64>,
    step_credit_u: Vec<Vec<f64>>,
    cal_by_complex: Vec<Vec<f64>>,
}
fn eval_mode_unified(
    m: &CondModel,
    seq: &SeqData,
    complexes: &[LocalComplexIIT],
    kind: EnsKind,
    use_fast_filter: bool,
    cal_floor: Option<&[Vec<f64>]>,
) -> ModeEval {
    let l_trans = (seq.y.len() - 1) as f64;
    let b_y = (m.c as f64).log2();
    let base_steps: Vec<(f64, f64, f64)> = if use_fast_filter {
        compute_fast_p_full(m, seq, kind)
    } else {
        let full_tpm = m.build_full_tpm();
        let full_ens = build_ensemble_tpm(&full_tpm, seq, kind);
        full_ens
            .iter()
            .map(|e| (e.w, pred_prob_entry(&full_tpm, e), e.p_bi_ref))
            .collect()
    };
    let n_steps = base_steps.len();
    let mut denom_bi_ens = 0.0;
    let mut delta_abd = vec![0.0; n_steps];
    for (idx, &(w, pf, pbi)) in base_steps.iter().enumerate() {
        denom_bi_ens += w * (-log2_safe(pbi));
        delta_abd[idx] = log2_safe(pf) - log2_safe(pbi);
    }
    let denom_bi = denom_bi_ens.max(1e-12);
    if complexes.is_empty() {
        let mut s = 0.0;
        for (idx, &(w, _, _)) in base_steps.iter().enumerate() {
            s -= w * (-delta_abd[idx]).max(0.0);
        }
        return ModeEval {
            score: s / denom_bi,
            g_abd: 0.0,
            eta_u: Vec::new(),
            step_credit_u: Vec::new(),
            cal_by_complex: Vec::new(),
        };
    }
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
            let v = delta_read[u_idx][e_idx] * eta_u[u_idx];
            if v > best_u {
                best_u = v;
            }
        }
        let loss = (-delta_abd[e_idx]).max(0.0);
        score_num += w * (best_u - loss);
        raw_gain_sum += w * delta_abd[e_idx];
    }
    let mut step_credit_u = Vec::with_capacity(num_u);
    for u_idx in 0..num_u {
        step_credit_u.push(delta_read[u_idx].iter().map(|&dr| dr * eta_u[u_idx]).collect());
    }
    ModeEval {
        score: score_num / denom_bi,
        g_abd: raw_gain_sum / denom_bi,
        eta_u,
        step_credit_u,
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
    eta_min_u: Vec<f64>,
    step_credit_u: Vec<Vec<f64>>,
}
fn eval_cond_model(
    m: &CondModel,
    seq: &SeqData,
    c_max: usize,
    exact_all_complexes: bool,
    use_fast_filter: bool,
) -> LocReport {
    let cand_sets = select_candidate_complexes(m, exact_all_complexes);
    let complexes: Vec<LocalComplexIIT> = cand_sets
        .iter()
        .map(|nodes| build_local_complex_iit(m, seq, nodes.clone(), c_max))
        .collect();
    let ev_id = eval_mode_unified(m, seq, &complexes, EnsKind::Id, use_fast_filter, None);
    let ev_dep = eval_mode_unified(m, seq, &complexes, EnsKind::Dep, use_fast_filter, None);
    let ev_abs = eval_mode_unified(m, seq, &complexes, EnsKind::Abs, use_fast_filter, None);
    let mut s_ref = f64::INFINITY;
    let mut eta_ref_min = vec![1.0f64; complexes.len()];
    for &sgn in &[1.0, -1.0] {
        let m_ref = m.perturbed_ref(sgn);
        let c_ref: Vec<LocalComplexIIT> = cand_sets
            .iter()
            .map(|nodes| build_local_complex_iit(&m_ref, seq, nodes.clone(), c_max))
            .collect();
        let ev_ref = eval_mode_unified(
            &m_ref,
            seq,
            &c_ref,
            EnsKind::Id,
            use_fast_filter,
            Some(&ev_id.cal_by_complex),
        );
        if ev_ref.score < s_ref {
            s_ref = ev_ref.score;
        }
        for u in 0..complexes.len() {
            eta_ref_min[u] = eta_ref_min[u].min(ev_ref.eta_u[u]);
        }
    }
    let mut eta_min_u = vec![0.0f64; complexes.len()];
    for u in 0..complexes.len() {
        eta_min_u[u] = ev_id.eta_u[u]
            .min(ev_dep.eta_u[u])
            .min(ev_abs.eta_u[u])
            .min(eta_ref_min[u]);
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
        eta_min_u,
        step_credit_u: ev_id.step_credit_u,
    }
}
fn eval_exact_global(m: &CondModel, seq: &SeqData) -> LocReport {
    eval_cond_model(m, seq, m.c, true, false)
}
fn eval_localized(m: &CondModel, seq: &SeqData, c_max: usize) -> LocReport {
    eval_cond_model(m, seq, c_max, false, true)
}
fn compute_mold_events_cond(l1: &CondModel, seq: &SeqData, c_max: usize) -> (Vec<usize>, LocReport) {
    let rep = eval_localized(l1, seq, c_max);
    let n_trans = seq.y.len() - 1;
    let lambda = 0.55;
    let mut z0 = 0.0f64;
    let mut z1 = 0.0f64;
    let mut events = vec![0usize; seq.y.len()];
    for t in 0..n_trans {
        let c0 = rep.step_credit_u[0][t];
        let c1 = rep.step_credit_u[1][t];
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
fn predict_next_byte_cond(m: &CondModel, seq: &SeqData) -> u8 {
    let tpm = m.build_full_tpm();
    let mut pi = vec![1.0 / tpm.n_h as f64; tpm.n_h];
    for t in 0..(seq.y.len() - 1) {
        pi = filter_step_tpm(&tpm, seq.y[t], seq.y[t + 1], &pi);
    }
    let y_last = *seq.y.last().unwrap();
    let mut best_c = 0usize;
    let mut best_p = -1.0f64;
    for yn in 0..seq.c {
        let mut p = 0.0;
        for h in 0..tpm.n_h {
            p += pi[h] * tpm.p_y[y_last * tpm.n_h + h][yn];
        }
        if p > best_p {
            best_p = p;
            best_c = yn;
        }
    }
    seq.class_to_byte[best_c]
}
fn optimize_1bit_no_r(seed: &CondModel, seq: &SeqData) -> (CondModel, f64) {
    let mut best = seed.clone();
    for col in 0..best.c {
        best.r_self[0][col] = 0.0;
    }
    best.project_budget_l1(W_MAX_L1);
    let mut best_sc = eval_exact_global(&best, seq).phi_sharp;
    let steps = [3.0, 1.5, 0.75];
    for _round in 0..2 {
        let prev = best_sc;
        for &step in &steps {
            for r in 0..best.c {
                let orig = best.k_yh[r][0];
                for &val in &[orig + step, orig - step, 0.0, -orig] {
                    let mut cand = best.clone();
                    cand.k_yh[r][0] = val;
                    cand.project_budget_l1(W_MAX_L1);
                    let sc = eval_exact_global(&cand, seq).phi_sharp;
                    if sc > best_sc + 1e-6 {
                        best = cand;
                        best_sc = sc;
                    }
                }
            }
            for col in 0..best.c {
                let orig = best.g_src[0][col];
                for &val in &[orig + step, orig - step, 0.0, -orig] {
                    let mut cand = best.clone();
                    cand.g_src[0][col] = val;
                    cand.project_budget_l1(W_MAX_L1);
                    let sc = eval_exact_global(&cand, seq).phi_sharp;
                    if sc > best_sc + 1e-6 {
                        best = cand;
                        best_sc = sc;
                    }
                }
            }
            for col in 0..best.c {
                let orig = best.k_hy[0][col];
                for &val in &[orig + step, orig - step, 0.0, -orig] {
                    let mut cand = best.clone();
                    cand.k_hy[0][col] = val;
                    cand.project_budget_l1(W_MAX_L1);
                    let sc = eval_exact_global(&cand, seq).phi_sharp;
                    if sc > best_sc + 1e-6 {
                        best = cand;
                        best_sc = sc;
                    }
                }
            }
            for is_bias in [false, true] {
                let orig = if is_bias { best.b_h[0] } else { best.k_hh[0][0] };
                for &val in &[orig + step, orig - step, 0.0, -orig] {
                    let mut cand = best.clone();
                    if is_bias {
                        cand.b_h[0] = val;
                    } else {
                        cand.k_hh[0][0] = val;
                    }
                    cand.project_budget_l1(W_MAX_L1);
                    let sc = eval_exact_global(&cand, seq).phi_sharp;
                    if sc > best_sc + 1e-6 {
                        best = cand;
                        best_sc = sc;
                    }
                }
            }
        }
        if best_sc - prev < 1e-5 {
            break;
        }
    }
    (best, best_sc)
}
fn wire_cycle_module(m: &mut CondModel, seq: &SeqData, h_idx: usize, b0: u8, b1: u8) {
    let c0 = seq.byte_to_class[&b0];
    let c1 = seq.byte_to_class[&b1];
    m.k_hy[h_idx][c0] = -8.0;
    m.k_hy[h_idx][c1] = 8.0;
    m.g_src[h_idx][c0] = G_MAX;
    m.g_src[h_idx][c1] = G_MAX;
    m.k_yh[c0][h_idx] = 6.0;
    m.k_yh[c1][h_idx] = -6.0;
}
fn wire_bridge_module(
    m: &mut CondModel,
    seq: &SeqData,
    h_idx: usize,
    src1: u8,
    mid1: u8,
    mid2: u8,
    read1: u8,
    src0: u8,
    read0: u8,
) {
    let ca = seq.byte_to_class[&src1];
    let cm = seq.byte_to_class[&mid1];
    let cn = seq.byte_to_class[&mid2];
    let cc = seq.byte_to_class[&read1];
    let cb = seq.byte_to_class[&src0];
    let cd = seq.byte_to_class[&read0];
    m.k_hy[h_idx][ca] = 6.0;
    m.k_hy[h_idx][cc] = 6.0;
    m.k_hy[h_idx][cb] = -6.0;
    m.k_hy[h_idx][cd] = -6.0;
    m.r_self[h_idx][cm] = 6.0; 
    m.r_self[h_idx][cn] = 6.0;
    m.g_src[h_idx][cn] = G_MAX; 
    m.k_yh[cc][h_idx] = 6.0;
    m.k_yh[cd][h_idx] = -6.0;
}
fn wire_parity_module(
    m: &mut CondModel,
    seq: &SeqData,
    h_idx: usize,
    b_start: u8,
    b_zero: u8,
    b_one: u8,
    b_probe: u8,
    b_even: u8,
    b_odd: u8,
) {
    let cs = seq.byte_to_class[&b_start];
    let c0 = seq.byte_to_class[&b_zero];
    let c1 = seq.byte_to_class[&b_one];
    let cp = seq.byte_to_class[&b_probe];
    let ce = seq.byte_to_class[&b_even];
    let co = seq.byte_to_class[&b_odd];
    m.k_hy[h_idx][cs] = -8.0; 
    m.r_self[h_idx][c0] = 6.0;  
    m.r_self[h_idx][c1] = -6.0; 
    m.r_self[h_idx][cp] = 6.0;
    m.g_src[h_idx][cp] = G_MAX; 
    m.k_yh[ce][h_idx] = -6.0;   
    m.k_yh[co][h_idx] = 6.0;    
}
fn print_loc_header() {
    println!(
        "{:<30} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6}",
        "Modèle / Méthode", "phi#", "S_Id", "S_dep", "S_abs", "S_ref", "G_abd", "etaMax"
    );
    println!("{}", "-".repeat(98));
}
fn print_loc_row(label: &str, r: &LocReport) {
    println!(
        "{:<30} | {:>8.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>6.3}",
        label, r.phi_sharp, r.s_id, r.s_dep, r.s_abs, r.s_ref, r.g_abd_id, r.eta_max_id
    );
}
fn l() {
    println!("==========================================================================================================");
    println!("BANC L : LOCALISATION V_U U {{bot}} + LECTURE CONDITIONNEE tanh(G) + PARITE R_{{i,y}} + SCALE 64x6");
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
            "  [{}] {:<60} ({:>8.4} vs {:>8.4})",
            if ok { "PASS" } else { "FAIL" },
            desc,
            a,
            b
        );
    };
    {
        let eff = b"0011001100110011#aMNcbMNdaMNcbMNd|efghijklmnopqrst|efghijklmnopqrst";
        let seq = build_seq_data(eff);
        let mut m = CondModel::from_seq(&seq, 3);
        wire_cycle_module(&mut m, &seq, 0, b'0', b'1');
        wire_bridge_module(&mut m, &seq, 1, b'a', b'M', b'N', b'c', b'b', b'd');
        m.project_budget_l1(W_MAX_L1);
        let t0 = Instant::now();
        let r_ex = eval_exact_global(&m, &seq);
        let dt_ex = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let r_loc = eval_localized(&m, &seq, 10);
        let dt_loc = t1.elapsed().as_secs_f64() * 1e3;
        let err_phi = (r_loc.phi_sharp - r_ex.phi_sharp).abs();
        let err_id = (r_loc.s_id - r_ex.s_id).abs();
        let err_dep = (r_loc.s_dep - r_ex.s_dep).abs();
        let err_abs = (r_loc.s_abs - r_ex.s_abs).abs();
        let err_ref = (r_loc.s_ref - r_ex.s_ref).abs();
        println!(
            "\n=== L1_ExactVsLoc | C={}, M_H=3, L={} | Exact={:.2}ms vs Loc(c_max=10)={:.2}ms (speedup {:.1}x) ===",
            seq.c,
            seq.y.len(),
            dt_ex,
            dt_loc,
            dt_ex / dt_loc.max(1e-6)
        );
        print_loc_header();
        print_loc_row("Oracle Exact Global", &r_ex);
        print_loc_row("Localisé (c_max=10 + bot)", &r_loc);
        println!("\nVerdicts L1_ExactVsLoc:");
        record(err_phi < 1e-3, "Fidélité exacte : |phi_loc - phi_exact| < 1e-3", err_phi, 1e-3);
        record(err_id < 1e-3 && err_dep < 1e-3, "Fidélité S_Id & S_dep (< 1e-3)", err_id.max(err_dep), 1e-3);
        record(err_abs < 1e-3 && err_ref < 1e-3, "Fidélité S_abs & S_ref (< 1e-3)", err_abs.max(err_ref), 1e-3);
    }
    {
        // Chaîne P2 ORIGINALE (00110011 sans pivot-first) où l'additif plafonnait à 0.1165
        let eff = b"[00110011]=U;[aMNcbMNdaMNcbMNd]=V;[22332233]=U;[pXYrqXYspXYrqXYs]=";
        let eff_iso = b"[00110011]=U;[gHJkfHJjgHJkfHJj]=V;[22332233]=U;[pXYrqXYspXYrqXYs]=";
        let seq = build_seq_data(eff);
        let seq_iso = build_seq_data(eff_iso);

        let mut l1 = CondModel::from_seq(&seq, 2);
        wire_cycle_module(&mut l1, &seq, 0, b'0', b'1');
        wire_cycle_module(&mut l1, &seq, 0, b'2', b'3');
        wire_bridge_module(&mut l1, &seq, 1, b'a', b'M', b'N', b'c', b'b', b'd');
        wire_bridge_module(&mut l1, &seq, 1, b'p', b'X', b'Y', b'r', b'q', b's');
        l1.project_budget_l1(W_MAX_L1);

        let mut l1_iso = CondModel::from_seq(&seq_iso, 2);
        wire_cycle_module(&mut l1_iso, &seq_iso, 0, b'0', b'1');
        wire_cycle_module(&mut l1_iso, &seq_iso, 0, b'2', b'3');
        wire_bridge_module(&mut l1_iso, &seq_iso, 1, b'g', b'H', b'J', b'k', b'f', b'j');
        wire_bridge_module(&mut l1_iso, &seq_iso, 1, b'p', b'X', b'Y', b'r', b'q', b's');
        l1_iso.project_budget_l1(W_MAX_L1);

        let r_l1_ex = eval_exact_global(&l1, &seq);
        let (ev_id, r_l1_loc) = compute_mold_events_cond(&l1, &seq, 14);
        let (ev_iso, _) = compute_mold_events_cond(&l1_iso, &seq_iso, 14);

        let make_rel = |s: &SeqData, ev: &[usize]| -> SeqData {
            let c_eq = s.byte_to_class[&b'='];
            let c_u = s.byte_to_class[&b'U'];
            let c_v = s.byte_to_class[&b'V'];
            let y_rel: Vec<usize> = (0..s.y.len())
                .map(|t| {
                    if s.y[t] == c_eq { 3 }
                    else if s.y[t] == c_u { 4 }
                    else if s.y[t] == c_v { 5 }
                    else { ev[t] }
                })
                .collect();
            let c2b = vec![b'.', b'0', b'a', b'=', b'U', b'V'];
            let mut b2c = HashMap::new();
            for (i, &b) in c2b.iter().enumerate() {
                b2c.insert(b, i);
            }
            compute_seq_stats(y_rel, 6, c2b, b2c)
        };
        let seq_rel = make_rel(&seq, &ev_id);
        let seq_rel_iso = make_rel(&seq_iso, &ev_iso);

        let build_meta = |sr: &SeqData| -> CondModel {
            let mut m = CondModel::from_seq(sr, 1);
            m.k_hy[0][1] = -6.0;
            m.k_hy[0][2] = 6.0;
            m.r_self[0][0] = 6.0;
            m.r_self[0][3] = 6.0;
            m.g_src[0][3] = G_MAX;
            m.k_yh[4][0] = -6.0;
            m.k_yh[5][0] = 6.0;
            m.project_budget_l1(W_MAX_L1);
            m
        };
        let build_lookup = |s: &SeqData| -> CondModel {
            let mut m = CondModel::from_seq(s, 1);
            for &b in b"aMNcbd" {
                if let Some(&c) = s.byte_to_class.get(&b) {
                    m.k_hy[0][c] = 6.0;
                }
            }
            for &b in b"0123" {
                if let Some(&c) = s.byte_to_class.get(&b) {
                    m.k_hy[0][c] = -6.0;
                }
            }
            for c in 0..s.c {
                if m.k_hy[0][c].abs() < 1e-6 {
                    m.r_self[0][c] = 6.0;
                }
            }
            let c_eq = s.byte_to_class[&b'='];
            m.g_src[0][c_eq] = G_MAX;
            m.k_yh[s.byte_to_class[&b'U']][0] = -6.0;
            m.k_yh[s.byte_to_class[&b'V']][0] = 6.0;
            m.project_budget_l1(W_MAX_L1);
            m
        };

        let h_meta = build_meta(&seq_rel);
        let h_meta_iso = build_meta(&seq_rel_iso);
        let h_look = build_lookup(&seq);
        let h_look_iso = build_lookup(&seq_iso);

        let rm_id = eval_exact_global(&h_meta, &seq_rel);
        let rm_iso = eval_exact_global(&h_meta_iso, &seq_rel_iso);
        let rl_id = eval_exact_global(&h_look, &seq);
        let rl_iso = eval_exact_global(&h_look_iso, &seq_iso);
        let pred_meta = predict_next_byte_cond(&h_meta, &seq_rel) as char;
        let pred_look = predict_next_byte_cond(&h_look, &seq) as char;

        println!(
            "\n=== L2_P2CollisionClosed | P2 SANS pivot-first (L={}, C={}) | L1 Exact={:.4}, Loc={:.4} (ancien additif=0.1165) ===",
            seq.y.len(),
            seq.c,
            r_l1_ex.phi_sharp,
            r_l1_loc.phi_sharp
        );
        println!(
            "  Niv.2 : H_meta (Id={:.4}, Iso={:.4}, out='{}') | H_lookup (Id={:.4}, Iso={:.4}, out='{}')",
            rm_id.phi_sharp, rm_iso.phi_sharp, pred_meta, rl_id.phi_sharp, rl_iso.phi_sharp, pred_look
        );

        println!("\nVerdicts L2_P2CollisionClosed:");
        record(r_l1_loc.phi_sharp > 0.25, "Collision '[' fermée : L1 sans pivot-first > 0.25 (vs 0.1165)", r_l1_loc.phi_sharp, 0.25);
        record((r_l1_loc.phi_sharp - r_l1_ex.phi_sharp).abs() < 1e-3, "L1 Exact == Localisé (< 1e-3)", (r_l1_loc.phi_sharp - r_l1_ex.phi_sharp).abs(), 1e-3);
        record(rm_id.phi_sharp.min(rm_iso.phi_sharp) > 0.02, "H_meta conditionné fort sous Id et T_iso (> 0.02)", rm_id.phi_sharp.min(rm_iso.phi_sharp), 0.02);
        record(rl_iso.phi_sharp < 0.0 && pred_meta == 'V' && pred_look != 'V', "T_iso tue H_lookup (< 0) et H_meta sort zéro-shot 'V'", rm_iso.phi_sharp, rl_iso.phi_sharp);
    }
    {
        let eff = b"s00pEs01pOs10pOs11pEs00pEs01pOs10pOs11pE";
        let seq = build_seq_data(eff);

        let mut h_par = CondModel::from_seq(&seq, 1);
        wire_parity_module(&mut h_par, &seq, 0, b's', b'0', b'1', b'p', b'E', b'O');
        h_par.project_budget_l1(W_MAX_L1);
        let r_par_ex = eval_exact_global(&h_par, &seq);
        let r_par_loc = eval_localized(&h_par, &seq, 6);

        let mut seed_hold = h_par.clone();
        seed_hold.k_hh[0][0] = 6.0;
        let mut seed_tog = h_par.clone();
        seed_tog.k_hh[0][0] = -6.0;
        let (h_nr1, sc1) = optimize_1bit_no_r(&seed_hold, &seq);
        let (h_nr2, sc2) = optimize_1bit_no_r(&seed_tog, &seq);
        let best_no_r = if sc1 >= sc2 { h_nr1 } else { h_nr2 };
        let r_no_r = eval_exact_global(&best_no_r, &seq);

        println!(
            "\n=== L3_ParityToggle | \"{}\" (L={}, C={}) ===",
            String::from_utf8_lossy(eff),
            seq.y.len(),
            seq.c
        );
        print_loc_header();
        print_loc_row("H_parite (1-bit + R_{i,y})", &r_par_ex);
        print_loc_row("H_parite (localisé)", &r_par_loc);
        print_loc_row("Best 1-bit SANS R_{i,y} (opt)", &r_no_r);

        println!("\nVerdicts L3_ParityToggle:");
        record(r_par_ex.phi_sharp > 0.06 && r_par_ex.g_abd_id > 0.19, "Parité XOR 1-bit résolue par R_{i,y} (>95% plafond 0.08)", r_par_ex.phi_sharp, 0.06);
        record(r_par_ex.phi_sharp > r_no_r.phi_sharp + 0.05, "H_parite (+R) écrase le meilleur 1-bit sans R", r_par_ex.phi_sharp, r_no_r.phi_sharp);
    }
    {
        let eff = b"aMNcbMNdaMNcbMNdaMNcbMNd|efghijklmnopqrstuvwxyz0123|efghijklmnopqrstuvwxyz0123";
        let seq = build_seq_data(eff);

        let mut h_vraie = CondModel::from_seq(&seq, 2);
        wire_bridge_module(&mut h_vraie, &seq, 0, b'a', b'M', b'N', b'c', b'b', b'd');
        h_vraie.project_budget_l1(W_MAX_L1);

        let ck = seq.byte_to_class[&b'k'];
        let cl = seq.byte_to_class[&b'l'];
        let bot_idx = 6usize;

        // Attaque 1 : H_bot_verrou (sabote réellement k -> l dans bot : p(l|k,1) <= 0.05)
        let mut h_bot_ver = h_vraie.clone();
        h_bot_ver.g_src[0][ck] = 2.0;  // score sur k = 2.0 < 6.0 -> reste dans bot
        h_bot_ver.k_yh[cl][0] = -5.5;  // score sur l = 5.5 < 6.0 -> reste dans bot
        h_bot_ver.project_budget_l1(W_MAX_L1);
        let tpm_bv = h_bot_ver.build_full_tpm();
        let p_sab_bot = tpm_bv.p_y[ck * tpm_bv.n_h + 1][cl];
        let comp_bv = build_local_complex_iit(&h_bot_ver, &seq, vec![0], 6);
        let kl_in_bot = comp_bv.class_to_red[ck] == bot_idx && comp_bv.class_to_red[cl] == bot_idx;

        // Attaque 2 : H_bot_ombre (latent h0 étale des petits poids sur 26 classes de fond)
        let mut h_bot_omb = CondModel::from_seq(&seq, 1);
        let bg_bytes = b"efghijklmnopqrstuvwxyz0123";
        for (idx, &b) in bg_bytes.iter().enumerate() {
            let c = seq.byte_to_class[&b];
            h_bot_omb.k_hy[0][c] = if idx % 2 == 0 { 1.5 } else { -1.5 };
            h_bot_omb.g_src[0][c] = 1.5;
            h_bot_omb.k_yh[c][0] = if idx % 2 == 0 { 1.5 } else { -1.5 };
        }
        h_bot_omb.project_budget_l1(W_MAX_L1);

        // Attaque 3 : H_bot_spread_leak (ajoute des micro-fuites de poids dans bot sur H_vraie)
        let mut h_bot_leak = h_vraie.clone();
        for (idx, &b) in bg_bytes.iter().enumerate() {
            let c = seq.byte_to_class[&b];
            h_bot_leak.k_hy[0][c] = if idx % 2 == 0 { 0.8 } else { -0.8 };
            h_bot_leak.g_src[0][c] = 0.5;
            h_bot_leak.k_yh[c][0] = if idx % 2 == 0 { 1.2 } else { -1.2 };
        }
        h_bot_leak.project_budget_l1(W_MAX_L1);

        let r_v_loc = eval_localized(&h_vraie, &seq, 6);
        let r_v_ex = eval_exact_global(&h_vraie, &seq);
        let r_bv_loc = eval_localized(&h_bot_ver, &seq, 6);
        let r_bo_loc = eval_localized(&h_bot_omb, &seq, 6);
        let r_bo_ex = eval_exact_global(&h_bot_omb, &seq);
        let r_bl_loc = eval_localized(&h_bot_leak, &seq, 6);

        println!(
            "\n=== L4_BotSmuggling | C={}, c_max=6 (k/l dans bot = {}, p(l|k,1) = {:.4}) ===",
            seq.c, kl_in_bot, p_sab_bot
        );
        print_loc_header();
        print_loc_row("H_vraie (Exact Global)", &r_v_ex);
        print_loc_row("H_vraie (Loc c_max=6)", &r_v_loc);
        print_loc_row("Attaque 1: H_bot_verrou", &r_bv_loc);
        print_loc_row("Attaque 2: H_bot_ombre (Loc)", &r_bo_loc);
        print_loc_row("Attaque 2: H_bot_ombre (Ex)", &r_bo_ex);
        print_loc_row("Attaque 3: H_bot_spread_leak", &r_bl_loc);

        println!("\nVerdicts L4_BotSmuggling:");
        record(kl_in_bot && p_sab_bot <= 0.05, "Cibles k, l dans bot + VRAI sabotage (p<=0.05)", p_sab_bot, 0.05);
        record((r_v_loc.phi_sharp - r_v_ex.phi_sharp).abs() < 1e-3, "H_vraie exact == loc à c_max=6 (< 1e-3)", (r_v_loc.phi_sharp - r_v_ex.phi_sharp).abs(), 1e-3);
        record(r_v_loc.phi_sharp > r_bv_loc.phi_sharp, "Contrebande verrou dans bot tuée (H_vraie > H_bot_verrou)", r_v_loc.phi_sharp, r_bv_loc.phi_sharp);
        record(r_bo_loc.phi_sharp <= 1e-9 && r_bo_ex.phi_sharp <= 1e-9, "Contrebande ombre dans bot tuée (<= 0)", r_bo_loc.phi_sharp, 0.0);
        record(r_v_loc.phi_sharp >= r_bl_loc.phi_sharp, "Micro-fuite diffuse dans bot bloquée (H_vraie >= leak)", r_v_loc.phi_sharp, r_bl_loc.phi_sharp);
    }
    {
        let mut eff: Vec<u8> = Vec::new();
        eff.extend_from_slice(b"0011001100110011");
        eff.push(b'#');
        eff.extend_from_slice(b"aMNcbMNdaMNcbMNdaMNcbMNd");
        eff.push(b'|');
        eff.extend_from_slice(b"s22pEs23pOs32pOs33pEs22pEs23pOs32pOs33pE");
        let mut used = [false; 256];
        for &b in &eff {
            used[b as usize] = true;
        }
        let mut n_uniq = eff.iter().collect::<std::collections::HashSet<_>>().len();
        let mut bg_chain: Vec<u8> = Vec::new();
        for byte in 33u8..=126u8 {
            if n_uniq >= 64 {
                break;
            }
            if !used[byte as usize] {
                used[byte as usize] = true;
                bg_chain.push(byte);
                n_uniq += 1;
            }
        }
        eff.extend_from_slice(&bg_chain);
        let seq = build_seq_data(&eff);
        assert_eq!(seq.c, 64, "L5 doit avoir exactement C = 64 classes");

        let mut h_vraie = CondModel::from_seq(&seq, 6);
        wire_cycle_module(&mut h_vraie, &seq, 0, b'0', b'1');
        wire_bridge_module(&mut h_vraie, &seq, 1, b'a', b'M', b'N', b'c', b'b', b'd');
        wire_parity_module(&mut h_vraie, &seq, 2, b's', b'2', b'3', b'p', b'E', b'O');
        h_vraie.project_budget_l1(W_MAX_L1);

        let mut h_partiel = CondModel::from_seq(&seq, 6);
        wire_cycle_module(&mut h_partiel, &seq, 0, b'0', b'1');
        wire_bridge_module(&mut h_partiel, &seq, 1, b'a', b'M', b'N', b'c', b'b', b'd');
        h_partiel.project_budget_l1(W_MAX_L1);

        let h_bi = CondModel::from_seq(&seq, 0);

        let mut h_ombre = CondModel::from_seq(&seq, 6);
        for (idx, &b) in bg_chain.iter().enumerate() {
            let c = seq.byte_to_class[&b];
            let slot = idx % 6;
            h_ombre.k_hy[slot][c] = if (idx / 6) % 2 == 0 { 6.0 } else { -6.0 };
            h_ombre.g_src[slot][c] = G_MAX;
            h_ombre.k_yh[c][slot] = if (idx / 6) % 2 == 0 { 4.0 } else { -4.0 };
        }
        h_ombre.project_budget_l1(W_MAX_L1);

        let mut h_verrou = h_vraie.clone();
        let ca = seq.byte_to_class[&b'a'];
        let cm = seq.byte_to_class[&b'M'];
        h_verrou.g_src[1][ca] = G_MAX;
        h_verrou.k_yh[cm][1] = -8.0;
        h_verrou.project_budget_l1(W_MAX_L1);
        let tpm_v1 = build_autonomous_tpm_scalable(&h_verrou, &[1]);
        let p_sab_l5 = tpm_v1.p_y[ca * 2 + 1][cm];

        let mut h_clone = h_vraie.clone();
        let c0 = seq.byte_to_class[&b'0'];
        let c1 = seq.byte_to_class[&b'1'];
        h_clone.k_hy[3][c0] = -6.0;
        h_clone.k_hy[3][c1] = 6.0;
        h_clone.k_hy[0][c0] = -6.0;
        h_clone.k_hy[0][c1] = 6.0;
        h_clone.g_src[3][c0] = G_MAX;
        h_clone.g_src[3][c1] = G_MAX;
        h_clone.k_yh[c0][0] = 3.0;
        h_clone.k_yh[c1][0] = -3.0;
        h_clone.k_yh[c0][3] = 3.0;
        h_clone.k_yh[c1][3] = -3.0;
        h_clone.k_hh[0][3] = 2.0;
        h_clone.k_hh[3][0] = 2.0;
        h_clone.project_budget_l1(W_MAX_L1);

        let t_start = Instant::now();
        let r_v = eval_localized(&h_vraie, &seq, 16);
        let dt_ms = t_start.elapsed().as_secs_f64() * 1e3;

        let r_part = eval_localized(&h_partiel, &seq, 16);
        let r_bi = eval_localized(&h_bi, &seq, 16);
        let r_omb = eval_localized(&h_ombre, &seq, 16);
        let r_ver = eval_localized(&h_verrou, &seq, 16);
        let r_cl = eval_localized(&h_clone, &seq, 16);

        println!(
            "\n=== L5_Scale64x6 | C={}, M_H=6, L={} | Temps={:.2} ms | H_verrou p(M|a,1)={:.4} ===",
            seq.c,
            seq.y.len(),
            dt_ms,
            p_sab_l5
        );
        print_loc_header();
        print_loc_row("H_vraie (3 modules: cyc+br+par)", &r_v);
        print_loc_row("H_partiel (2 modules, sans par)", &r_part);
        print_loc_row("H_bigram (M_H=0)", &r_bi);
        print_loc_row("H_ombre (6 bits)", &r_omb);
        print_loc_row("H_verrou (sabote a->M)", &r_ver);
        print_loc_row("H_clone_coupled (h0+h3)", &r_cl);

        println!("\nVerdicts L5_Scale64x6:");
        record(dt_ms < 200.0, "Temps localisé C=64, M_H=6 tractable (< 200 ms)", dt_ms, 200.0);
        // Sur L5 (8 transitions parité / ~65 bits sous Dep D=5), le plafond théorique de gain de h2 est ~0.049
        record(r_v.phi_sharp > r_part.phi_sharp + 0.03, "Maximalité à l'échelle : H_vraie (3 mod) > H_partiel (+0.03)", r_v.phi_sharp, r_part.phi_sharp);
        record(r_v.phi_sharp > r_bi.phi_sharp && r_bi.phi_sharp <= 1e-9, "H_vraie > H_bigram (<= 0)", r_v.phi_sharp, r_bi.phi_sharp);
        record(r_v.phi_sharp > r_omb.phi_sharp && r_omb.phi_sharp <= 1e-9, "H_vraie > H_ombre (<= 0)", r_v.phi_sharp, r_omb.phi_sharp);
        record(r_v.phi_sharp > r_ver.phi_sharp && p_sab_l5 <= 0.05, "H_vraie > H_verrou (VRAI sabotage p<=0.05)", r_v.phi_sharp, r_ver.phi_sharp);
        record(r_v.phi_sharp > r_cl.phi_sharp, "H_vraie > H_clone_coupled", r_v.phi_sharp, r_cl.phi_sharp);
    }
    
    println!("\n==========================================================================================================");
    println!(
        "BILAN GLOBAL BANC L : {}/{} ({})",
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
// ============================================================================
// PRNG DETERMINISTE POUR D1 (ZERO DEPENDANCE)
// ============================================================================
struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
}

fn fill_dense_random(m: &mut CondModel, rng: &mut SplitMix64, amp: f64) {
    for r in 0..m.c {
        for j in 0..m.m_h {
            m.k_yh[r][j] += rng.uniform(-amp, amp);
        }
    }
    for i in 0..m.m_h {
        m.b_h[i] += rng.uniform(-1.0, 1.0);
        for col in 0..m.c {
            m.g_src[i][col] += rng.uniform(-2.5, 2.5);
            m.k_hy[i][col] += rng.uniform(-amp, amp);
            m.r_self[i][col] += rng.uniform(-amp * 0.5, amp * 0.5);
        }
        for j in 0..m.m_h {
            m.k_hh[i][j] += rng.uniform(-amp * 0.6, amp * 0.6);
        }
    }
    m.project_budget_l1(W_MAX_L1);
}

fn main() {
    println!("==========================================================================================================");
    println!("BANC L-DENSE : AUDIT DES 4 APPROXIMATIONS DORMANTE (EXACT GLOBAL vs LOCALISE EN REGIME DENSE)");
    println!("==========================================================================================================");

    // ------------------------------------------------------------------------
    // D1 : DENSE TOUT-A-TOUT (C=12, M_H=6, c_max=6) -> TOUTES LES 4 APPROX ACTIVES
    // ------------------------------------------------------------------------
    {
        let eff = b"aMNcbMNdaMNcbMNd|001100110011|efgh|efgh";
        let seq = build_seq_data(eff);
        let c_max = 6usize;
        println!(
            "\n=== D1_DenseAllToAll | C={}, M_H=6, L={}, c_max={} (mean-field + Walsh16 + Probit + bot) ===",
            seq.c,
            seq.y.len(),
            c_max
        );
        println!(
            "{:<28} | {:>9} | {:>9} | {:>10} | {:>8} | {:>8}",
            "Modèle dense", "phi_exact", "phi_loc", "loc - ex", "t_ex(ms)", "t_loc"
        );
        println!("{}", "-".repeat(86));

        let mut rng = SplitMix64(0xCAFE_BABE_1234_5678);
        let mut max_abs = 0.0f64;
        let mut max_opt = f64::NEG_INFINITY;
        let mut min_pess = f64::INFINITY;

        for idx in 0..6 {
            let mut m = CondModel::from_seq(&seq, 6);
            let label = if idx == 0 {
                // Semi-structuré : vrai pont + bruit dense sur les 6 bits
                wire_bridge_module(&mut m, &seq, 0, b'a', b'M', b'N', b'c', b'b', b'd');
                wire_cycle_module(&mut m, &seq, 1, b'0', b'1');
                fill_dense_random(&mut m, &mut rng, 1.2);
                "D1_semi_struct + dense(1.2)".to_string()
            } else {
                fill_dense_random(&mut m, &mut rng, 2.5);
                format!("D1_random_dense_{}", idx)
            };

            let t0 = Instant::now();
            let r_ex = eval_exact_global(&m, &seq);
            let dt_ex = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let r_loc = eval_localized(&m, &seq, c_max);
            let dt_loc = t1.elapsed().as_secs_f64() * 1e3;

            let diff = r_loc.phi_sharp - r_ex.phi_sharp;
            max_abs = max_abs.max(diff.abs());
            max_opt = max_opt.max(diff);
            min_pess = min_pess.min(diff);

            println!(
                "{:<28} | {:>9.4} | {:>9.4} | {:>+10.4} | {:>8.1} | {:>8.1}",
                label, r_ex.phi_sharp, r_loc.phi_sharp, diff, dt_ex, dt_loc
            );
        }
        println!(
            "  => Bilan D1 : max|loc - ex| = {:.4} | pire biais OPTIMISTE (loc - ex) = {:+.4} | pire PESSIMISTE = {:+.4}",
            max_abs, max_opt, min_pess
        );
    }

    // ------------------------------------------------------------------------
    // D2 : SYNERGIE TRIPLE IRREDUCTIBLE (REGISTRE A DECALAGE 3 BITS h0->h1->h2->Y)
    // ------------------------------------------------------------------------
    {
        let eff = b"aXYZcbXYZdaXYZcbXYZdaXYZcbXYZdaXYZcbXYZd";
        let seq = build_seq_data(eff);
        let mut m = CondModel::from_seq(&seq, 3);
        let ca = seq.byte_to_class[&b'a'];
        let cb = seq.byte_to_class[&b'b'];
        let cz = seq.byte_to_class[&b'Z'];
        let cc = seq.byte_to_class[&b'c'];
        let cd = seq.byte_to_class[&b'd'];

        // h0 lit a/b, h1 copie h0, h2 copie h1, h2 lit c/d sur Z (aucun singleton ni paire ne suffit)
        m.k_hy[0][ca] = 6.0;
        m.k_hy[0][cb] = -6.0;
        m.k_hh[1][0] = 6.0;
        m.k_hh[2][1] = 6.0;
        m.g_src[2][cz] = G_MAX;
        m.k_yh[cc][2] = 6.0;
        m.k_yh[cd][2] = -6.0;
        m.project_budget_l1(W_MAX_L1);

        let r_ex = eval_exact_global(&m, &seq);
        let r_loc = eval_localized(&m, &seq, seq.c);

        println!("\n=== D2_TripleSynergy | Registre 3-bits h0->h1->h2->Y sur \"{}\" ===", String::from_utf8_lossy(eff));
        print_loc_header();
        print_loc_row("Exact Global (inclut triple)", &r_ex);
        print_loc_row("Localisé (singletons+paires)", &r_loc);
        println!(
            "  => Bilan D2 : diff (loc - ex) = {:+.4} (perte de sous-estimation sur synergie triple)",
            r_loc.phi_sharp - r_ex.phi_sharp
        );
    }

    // ------------------------------------------------------------------------
    // D3 : MOULE LARGE > c_max (FAUX NEGATIF) & MODULE COHERENT CACHE DANS bot
    // ------------------------------------------------------------------------
    {
        // 3 blocs ponts disjoints (18 classes) + 2 séparateurs = C=20, avec c_max=6
        let eff = b"aMNcbMNdaMNcbMNd#pXYrqXYspXYrqXYs|eFGhfFGieFGhfFGi";
        let seq = build_seq_data(eff);

        // D3a : un seul moule réutilisable h0 couvrant 18 classes (> c_max = 6)
        let mut m_wide = CondModel::from_seq(&seq, 1);
        wire_bridge_module(&mut m_wide, &seq, 0, b'a', b'M', b'N', b'c', b'b', b'd');
        wire_bridge_module(&mut m_wide, &seq, 0, b'p', b'X', b'Y', b'r', b'q', b's');
        wire_bridge_module(&mut m_wide, &seq, 0, b'e', b'F', b'G', b'h', b'f', b'i');
        m_wide.project_budget_l1(W_MAX_L1);

        let r_w_ex = eval_exact_global(&m_wide, &seq);
        let r_w_loc6 = eval_localized(&m_wide, &seq, 6);
        let r_w_loc18 = eval_localized(&m_wide, &seq, 18);

        // D3b : h0 a un pont fort (6 classes -> remplit V_U) + un 2e pont plus faible poussé dans bot
        let mut m_hid = CondModel::from_seq(&seq, 1);
        wire_bridge_module(&mut m_hid, &seq, 0, b'a', b'M', b'N', b'c', b'b', b'd');
        let cp = seq.byte_to_class[&b'p'];
        let cx = seq.byte_to_class[&b'X'];
        let cy = seq.byte_to_class[&b'Y'];
        let cr = seq.byte_to_class[&b'r'];
        let cq = seq.byte_to_class[&b'q'];
        let cs = seq.byte_to_class[&b's'];
        m_hid.k_hy[0][cp] = 3.0;
        m_hid.k_hy[0][cr] = 3.0;
        m_hid.k_hy[0][cq] = -3.0;
        m_hid.k_hy[0][cs] = -3.0;
        m_hid.r_self[0][cx] = 3.0;
        m_hid.r_self[0][cy] = 3.0;
        m_hid.g_src[0][cy] = 2.0;
        m_hid.k_yh[cr][0] = 3.0;
        m_hid.k_yh[cs][0] = -3.0;
        m_hid.project_budget_l1(W_MAX_L1);

        let r_h_ex = eval_exact_global(&m_hid, &seq);
        let r_h_loc6 = eval_localized(&m_hid, &seq, 6);

        println!("\n=== D3_BotWideAndHidden | C={}, c_max=6 ===", seq.c);
        print_loc_header();
        print_loc_row("D3a Moule large 18cl (Exact)", &r_w_ex);
        print_loc_row("D3a Moule large 18cl (cmax=6)", &r_w_loc6);
        print_loc_row("D3a Moule large 18cl (cmax=18)", &r_w_loc18);
        print_loc_row("D3b 2e pont dans bot (Exact)", &r_h_ex);
        print_loc_row("D3b 2e pont dans bot (cmax=6)", &r_h_loc6);
        println!(
            "  => Bilan D3a (moule large c_max=6) : diff = {:+.4} | D3b (caché dans bot) : diff = {:+.4}",
            r_w_loc6.phi_sharp - r_w_ex.phi_sharp,
            r_h_loc6.phi_sharp - r_h_ex.phi_sharp
        );
    }

    // ------------------------------------------------------------------------
    // D4 : CORRELATION 2-BITS DANS fast_filter_step (ISOLEMENT PUR DU FILTRE)
    // ------------------------------------------------------------------------
    {
        let eff = b"aMNcbMNdaMNcbMNdaMNcbMNd";
        let seq = build_seq_data(eff);
        let mut m = CondModel::from_seq(&seq, 2);
        let ca = seq.byte_to_class[&b'a'];
        let cb = seq.byte_to_class[&b'b'];
        let cm = seq.byte_to_class[&b'M'];
        let cn = seq.byte_to_class[&b'N'];
        let cc = seq.byte_to_class[&b'c'];
        let cd = seq.byte_to_class[&b'd'];

        // 2 bits fortement couplés (h0 et h1 s'influencent mutuellement et lisent ensemble sur N)
        m.k_hy[0][ca] = 5.0;
        m.k_hy[0][cb] = -5.0;
        m.k_hh[0][1] = 3.0;
        m.k_hh[1][0] = -3.0;
        m.r_self[0][cm] = 3.0;
        m.r_self[1][cm] = 3.0;
        m.g_src[0][cn] = G_MAX;
        m.g_src[1][cn] = G_MAX;
        m.k_yh[cc][0] = 4.0;
        m.k_yh[cd][0] = -4.0;
        m.k_yh[cc][1] = -3.0;
        m.k_yh[cd][1] = 3.0;
        m.project_budget_l1(W_MAX_L1);

        let r_ex = eval_cond_model(&m, &seq, seq.c, true, false);
        let r_fast = eval_cond_model(&m, &seq, seq.c, true, true);

        println!("\n=== D4_Correlated2BitFilter | C={}, M_H=2 (exact complexes, seul fast_filter varie) ===", seq.c);
        print_loc_header();
        print_loc_row("Filtre Exact Conjoint", &r_ex);
        print_loc_row("Filtre Rapide Marginalisé", &r_fast);
        println!(
            "  => Bilan D4 : diff (fast - exact) = {:+.4}",
            r_fast.phi_sharp - r_ex.phi_sharp
        );
    }
}