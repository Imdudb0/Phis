use std::collections::HashMap;

// ============================================================================
// CONSTANTES GLOBALES (AUCUN SEUIL MAGIQUE, ZERO PLANCHER 0.05)
// ============================================================================
const W_MAX_OLD: f64 = 5.0; // Borne par poids pour le test de contrôle J_dyn
const W_MAX_L1: f64 = 12.0; // Budget L1 entrant par nœud cible pour phi_sharp_excl
const EPS_REF: f64 = 0.25;  // Atténuation des poids sous T_ref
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

    // Baseline unigramme optimale sur y[1..L]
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

    // Baseline bigramme empirique exacte (capacité maximale M_H = 0)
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

    // Distribution 2 pas du bigramme (pour le pas de reprise masqué de T_abs)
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

    /// Projection exacte sur le budget L1 entrant par nœud cible (anti-amplification de clones)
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

    /// Borne boîte classique (pour le test de contrôle sur l'ancien J_dyn)
    fn clamp_box(&mut self, w_max: f64) {
        for r in 0..self.c {
            self.b_y[r] = self.b_y[r].clamp(-w_max, w_max);
            for col in 0..self.c {
                self.k_yy[r][col] = self.k_yy[r][col].clamp(-w_max, w_max);
            }
            for j in 0..self.m_h {
                self.k_yh[r][j] = self.k_yh[r][j].clamp(-w_max, w_max);
            }
        }
        for i in 0..self.m_h {
            self.b_h[i] = self.b_h[i].clamp(-w_max, w_max);
            for col in 0..self.c {
                self.k_hy[i][col] = self.k_hy[i][col].clamp(-w_max, w_max);
            }
            for j in 0..self.m_h {
                self.k_hh[i][j] = self.k_hh[i][j].clamp(-w_max, w_max);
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
        let floor = 1e-4f64;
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

                // Distribution factorisée sur h'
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

// ============================================================================
// PARTIE 1 : TEST DE CONTROLE SUR L'ANCIEN J_dyn (PREDICTION H_ombre)
// ============================================================================
fn forward_backward_old(tpm: &FullTpm, y: &[usize]) -> (f64, Vec<Vec<f64>>) {
    let l = y.len();
    let n_h = tpm.n_h;
    let mut alpha = vec![vec![0.0; n_h]; l];
    let mut scales = vec![1.0; l];
    for h in 0..n_h {
        alpha[0][h] = 1.0 / n_h as f64;
    }
    let mut ll = 0.0;
    for t in 0..(l - 1) {
        let mut next = vec![0.0; n_h];
        for h in 0..n_h {
            let s = y[t] * n_h + h;
            let py = tpm.p_y[s][y[t + 1]];
            let w = alpha[t][h] * py;
            for hn in 0..n_h {
                next[hn] += w * tpm.p_h_dist[s][hn];
            }
        }
        let z: f64 = next.iter().sum();
        ll += log2_safe(z);
        scales[t + 1] = z.max(1e-300);
        for hn in 0..n_h {
            alpha[t + 1][hn] = next[hn] / scales[t + 1];
        }
    }
    let mut beta = vec![vec![0.0; n_h]; l];
    for h in 0..n_h {
        beta[l - 1][h] = 1.0;
    }
    for t in (0..(l - 1)).rev() {
        for h in 0..n_h {
            let s = y[t] * n_h + h;
            let py = tpm.p_y[s][y[t + 1]];
            let mut acc = 0.0;
            for hn in 0..n_h {
                acc += tpm.p_h_dist[s][hn] * beta[t + 1][hn];
            }
            beta[t][h] = (py * acc) / scales[t + 1];
        }
    }
    let mut gamma = vec![vec![0.0; n_h]; l - 1];
    for t in 0..(l - 1) {
        let mut z = 0.0;
        for h in 0..n_h {
            gamma[t][h] = alpha[t][h] * beta[t][h];
            z += gamma[t][h];
        }
        if z > 0.0 {
            for h in 0..n_h {
                gamma[t][h] /= z;
            }
        }
    }
    (ll / (l - 1) as f64, gamma)
}

fn ll_dep_old(tpm: &FullTpm, y: &[usize]) -> f64 {
    let l = y.len();
    let n_h = tpm.n_h;
    let mut total = 0.0;
    for t0 in 0..(l - 1) {
        let mut pi = vec![1.0 / n_h as f64; n_h];
        let mut ll = 0.0;
        for t in t0..(l - 1) {
            let mut next = vec![0.0; n_h];
            for h in 0..n_h {
                let s = y[t] * n_h + h;
                let w = pi[h] * tpm.p_y[s][y[t + 1]];
                for hn in 0..n_h {
                    next[hn] += w * tpm.p_h_dist[s][hn];
                }
            }
            let z: f64 = next.iter().sum();
            ll += log2_safe(z);
            let inv = 1.0 / z.max(1e-300);
            for hn in 0..n_h {
                pi[hn] = next[hn] * inv;
            }
        }
        total += ll / (l - 1 - t0) as f64;
    }
    total / (l - 1) as f64
}

fn ll_abs_old(tpm: &FullTpm, y: &[usize]) -> f64 {
    let l = y.len();
    let n_h = tpm.n_h;
    let c = tpm.c;
    if l < 3 {
        return forward_backward_old(tpm, y).0;
    }
    let mut total = 0.0;
    let mut count = 0usize;
    for tm in 1..(l - 1) {
        let mut pi = vec![1.0 / n_h as f64; n_h];
        let mut t = 0usize;
        while t < l - 1 {
            if t == tm - 1 {
                // Masque y[tm] : propage joint (y_m, h_m) puis observe y[tm+1]
                let mut q = vec![0.0; c * n_h];
                for h in 0..n_h {
                    let s = y[t] * n_h + h;
                    for ym in 0..c {
                        let w = pi[h] * tpm.p_y[s][ym];
                        for hm in 0..n_h {
                            q[ym * n_h + hm] += w * tpm.p_h_dist[s][hm];
                        }
                    }
                }
                let mut next = vec![0.0; n_h];
                for ym in 0..c {
                    for hm in 0..n_h {
                        let s = ym * n_h + hm;
                        let w = q[s] * tpm.p_y[s][y[tm + 1]];
                        for hn in 0..n_h {
                            next[hn] += w * tpm.p_h_dist[s][hn];
                        }
                    }
                }
                let z: f64 = next.iter().sum();
                total += log2_safe(z);
                count += 1;
                let inv = 1.0 / z.max(1e-300);
                for hn in 0..n_h {
                    pi[hn] = next[hn] * inv;
                }
                t += 2;
            } else {
                let mut next = vec![0.0; n_h];
                for h in 0..n_h {
                    let s = y[t] * n_h + h;
                    let w = pi[h] * tpm.p_y[s][y[t + 1]];
                    for hn in 0..n_h {
                        next[hn] += w * tpm.p_h_dist[s][hn];
                    }
                }
                let z: f64 = next.iter().sum();
                total += log2_safe(z);
                count += 1;
                let inv = 1.0 / z.max(1e-300);
                for hn in 0..n_h {
                    pi[hn] = next[hn] * inv;
                }
                t += 1;
            }
        }
    }
    total / count.max(1) as f64
}

fn phi_s_traj_old(tpm: &FullTpm, y: &[usize], gamma: &[Vec<f64>]) -> f64 {
    let m_h = tpm.m_h;
    if m_h == 0 {
        return 0.0;
    }
    let c = tpm.c;
    let n_h = tpm.n_h;
    let n_s = c * n_h;
    let inv_s = 1.0 / n_s as f64;
    let b_y = (c as f64).log2();

    // Matrice complète pe[s][s']
    let mut pe = vec![vec![0.0; n_s]; n_s];
    let mut pe_unc = vec![0.0; n_s];
    for s in 0..n_s {
        for yn in 0..c {
            let py = tpm.p_y[s][yn];
            for hn in 0..n_h {
                let p = py * tpm.p_h_dist[s][hn];
                let sn = yn * n_h + hn;
                pe[s][sn] = p;
                pe_unc[sn] += p * inv_s;
            }
        }
    }

    let mut se_star = vec![0usize; n_s];
    let mut pe_star = vec![0.0; n_s];
    let mut sc_star = vec![0usize; n_s];
    let mut pc_star = vec![0.0; n_s];
    let mut fwd_sc = vec![0.0; n_s];

    for s in 0..n_s {
        let mut best_ie = f64::NEG_INFINITY;
        for sn in 0..n_s {
            let ie = intrinsic_info(pe[s][sn], pe[s][sn], pe_unc[sn]);
            if ie > best_ie {
                best_ie = ie;
                se_star[s] = sn;
            }
        }
        pe_star[s] = pe[s][se_star[s]];

        let col_sum: f64 = (0..n_s).map(|sp| pe[sp][s]).sum();
        let unc_s = col_sum * inv_s;
        let mut best_ic = f64::NEG_INFINITY;
        for sp in 0..n_s {
            let pc = pe[sp][s] / col_sum.max(1e-300);
            let ic = intrinsic_info(pc, pe[sp][s], unc_s);
            if ic > best_ic {
                best_ic = ic;
                sc_star[s] = sp;
                pc_star[s] = pc;
                fwd_sc[s] = pe[sp][s];
            }
        }
    }

    let mut min_norm = f64::INFINITY;
    let l_trans = y.len() - 1;

    // A subset de H_U non vide (Y toujours dans B)
    for a_mask in 1..n_h {
        let b_h_mask = (n_h - 1) ^ a_mask;
        let size_a = a_mask.count_ones() as usize;
        let size_bh = b_h_mask.count_ones() as usize;
        let cap_a = size_a as f64;
        let cap_b = b_y + size_bh as f64;
        let norm_uni = cap_a.min(cap_b);
        let norm_bi = 2.0 * norm_uni;

        let scale_a = 1.0 / (1usize << size_a) as f64;
        let scale_b = 1.0 / (c * (1usize << size_bh)) as f64;

        let mut cut_a2b_y = vec![vec![0.0; c]; n_s];
        let mut cut_a2b_h = vec![vec![0.0; m_h]; n_s];
        for ys in 0..c {
            for h in 0..n_h {
                let s = ys * n_h + h;
                let hb = h & b_h_mask;
                let mut sub = a_mask;
                loop {
                    let st = ys * n_h + (sub | hb);
                    for yn in 0..c {
                        cut_a2b_y[s][yn] += tpm.p_y[st][yn] * scale_a;
                    }
                    for i in 0..m_h {
                        if ((b_h_mask >> i) & 1) == 1 {
                            cut_a2b_h[s][i] += tpm.p_h1[st][i] * scale_a;
                        }
                    }
                    if sub == 0 {
                        break;
                    }
                    sub = (sub - 1) & a_mask;
                }
            }
        }

        let mut cut_b2a_h = vec![vec![0.0; m_h]; n_h];
        let mut sub_a = a_mask;
        loop {
            for yt in 0..c {
                let mut sub_b = b_h_mask;
                loop {
                    let st = yt * n_h + (sub_a | sub_b);
                    for i in 0..m_h {
                        if ((a_mask >> i) & 1) == 1 {
                            cut_b2a_h[sub_a][i] += tpm.p_h1[st][i] * scale_b;
                        }
                    }
                    if sub_b == 0 {
                        break;
                    }
                    sub_b = (sub_b - 1) & b_h_mask;
                }
            }
            if sub_a == 0 {
                break;
            }
            sub_a = (sub_a - 1) & a_mask;
        }

        for cut_type in 0..3 {
            let cut_b = cut_type == 0 || cut_type == 2;
            let cut_a = cut_type == 1 || cut_type == 2;
            let norm = if cut_type == 2 { norm_bi } else { norm_uni };

            let mut bar_phi_e = 0.0;
            let mut bar_phi_c = 0.0;
            for t in 0..l_trans {
                for h in 0..n_h {
                    let w = gamma[t][h] / l_trans as f64;
                    if w <= 1e-15 {
                        continue;
                    }
                    let s = y[t] * n_h + h;

                    // Effet
                    let sn = se_star[s];
                    let yn = sn / n_h;
                    let hn = sn % n_h;
                    let mut p_cut_e = if cut_b { cut_a2b_y[s][yn] } else { tpm.p_y[s][yn] };
                    let ha_s = h & a_mask;
                    for i in 0..m_h {
                        let in_a = ((a_mask >> i) & 1) == 1;
                        let p1 = if in_a && cut_a {
                            cut_b2a_h[ha_s][i]
                        } else if !in_a && cut_b {
                            cut_a2b_h[s][i]
                        } else {
                            tpm.p_h1[s][i]
                        };
                        p_cut_e *= if ((hn >> i) & 1) == 1 { p1 } else { 1.0 - p1 };
                    }
                    bar_phi_e += w * id_pos_fwd(pe_star[s], pe_star[s], p_cut_e);

                    // Cause
                    let sp = sc_star[s];
                    let hp = sp % n_h;
                    let ha_p = hp & a_mask;
                    let mut p_cut_c = if cut_b { cut_a2b_y[sp][y[t]] } else { tpm.p_y[sp][y[t]] };
                    for i in 0..m_h {
                        let in_a = ((a_mask >> i) & 1) == 1;
                        let p1 = if in_a && cut_a {
                            cut_b2a_h[ha_p][i]
                        } else if !in_a && cut_b {
                            cut_a2b_h[sp][i]
                        } else {
                            tpm.p_h1[sp][i]
                        };
                        p_cut_c *= if ((h >> i) & 1) == 1 { p1 } else { 1.0 - p1 };
                    }
                    bar_phi_c += w * id_pos_fwd(pc_star[s], fwd_sc[s], p_cut_c);
                }
            }
            let sc = bar_phi_e.min(bar_phi_c) / norm;
            if sc < min_norm {
                min_norm = sc;
            }
        }
    }
    if min_norm.is_finite() { min_norm } else { 0.0 }
}

struct OldDynReport {
    j_dyn: f64,
    g_id: f64,
    g_dep: f64,
    g_abs: f64,
    g_ref: f64,
    phi_id: f64,
    phi_ref: f64,
}

fn eval_j_dyn_old(model: &DynModel, seq: &SeqData) -> OldDynReport {
    let g_from = |ll: f64| (1.0 - ll / seq.l0).max(0.0);
    let tpm = model.build_tpm();
    let (ll_id, gamma) = forward_backward_old(&tpm, &seq.y);
    let g_id = g_from(ll_id);
    let g_dep = g_from(ll_dep_old(&tpm, &seq.y));
    let g_abs = g_from(ll_abs_old(&tpm, &seq.y));
    let phi_id = phi_s_traj_old(&tpm, &seq.y, &gamma);

    let mut worst_ref = f64::INFINITY;
    let mut worst_g_ref = 0.0;
    let mut worst_phi_ref = 0.0;
    for &sgn in &[1.0, -1.0] {
        let m_ref = model.perturbed_ref(sgn);
        let t_ref = m_ref.build_tpm();
        let (lr, gr) = forward_backward_old(&t_ref, &seq.y);
        let gg = g_from(lr);
        let pr = phi_s_traj_old(&t_ref, &seq.y, &gr);
        let sc = gg * pr;
        if sc < worst_ref {
            worst_ref = sc;
            worst_g_ref = gg;
            worst_phi_ref = pr;
        }
    }
    let j_dyn = (g_id * phi_id)
        .min(g_dep * phi_id)
        .min(g_abs * phi_id)
        .min(worst_ref);

    OldDynReport {
        j_dyn,
        g_id,
        g_dep,
        g_abs,
        g_ref: worst_g_ref,
        phi_id,
        phi_ref: worst_phi_ref,
    }
}

// ============================================================================
// PARTIE 2 : FORMULATION EXACTE DE phi_sharp^excl (VOIE 1 : EXCLUSION PAR PAS)
// ============================================================================
enum StepState {
    Obs { y: usize, pi: Vec<f64> },
    Masked { q_yh: Vec<f64> }, // [y * n_h + h]
}

struct StepEntry {
    w: f64,
    state: StepState,
    y_next: usize,
    p_bi_ref: f64,
    pi_marg: Vec<f64>,      // P(h_t = h)
    pi_next_marg: Vec<f64>, // P(h_{t+1} = h')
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

fn build_ensemble_id(tpm: &FullTpm, seq: &SeqData) -> Vec<StepEntry> {
    let l = seq.y.len();
    let n_h = tpm.n_h;
    let w = 1.0 / (l - 1) as f64;
    let mut pi = vec![1.0 / n_h as f64; n_h];
    let mut out = Vec::with_capacity(l - 1);
    for t in 0..(l - 1) {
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

fn build_ensemble_dep(tpm: &FullTpm, seq: &SeqData) -> Vec<StepEntry> {
    let l = seq.y.len();
    let n_h = tpm.n_h;
    let mut out = Vec::new();
    for t0 in 0..(l - 1) {
        let w = 1.0 / (((l - 1) * (l - 1 - t0)) as f64);
        let mut pi = vec![1.0 / n_h as f64; n_h];
        for t in t0..(l - 1) {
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

fn build_ensemble_abs(tpm: &FullTpm, seq: &SeqData) -> Vec<StepEntry> {
    let l = seq.y.len();
    if l < 3 {
        return build_ensemble_id(tpm, seq);
    }
    let n_h = tpm.n_h;
    let c = tpm.c;
    let w = 1.0 / (((l - 2) * (l - 2)) as f64);
    let mut out = Vec::with_capacity((l - 2) * (l - 2));

    for tm in 1..(l - 1) {
        let mut pi = vec![1.0 / n_h as f64; n_h];
        let mut t = 0usize;
        while t < l - 1 {
            if t == tm - 1 {
                // Propager sans observer y[tm]
                let mut q_yh = vec![0.0; c * n_h];
                let mut pi_m = vec![0.0; n_h];
                for h in 0..n_h {
                    let s = seq.y[t] * n_h + h;
                    for ym in 0..c {
                        let pw = pi[h] * tpm.p_y[s][ym];
                        for hm in 0..n_h {
                            let val = pw * tpm.p_h_dist[s][hm];
                            q_yh[ym * n_h + hm] += val;
                            pi_m[hm] += val;
                        }
                    }
                }
                // Pas de reprise tm -> tm+1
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
                pi = pi_next;
                t += 2;
            } else {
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
                t += 1;
            }
        }
    }
    out
}

/// Tables précalculées IIT 4.0 résidualisées par la surface pour un complexe U = {Y} U H_U
struct ComplexTables {
    u_mask: usize,
    u_nodes: Vec<usize>,
    bg_nodes: Vec<usize>,
    n_hu: usize,
    num_cuts: usize,
    // Pour chaque coupure: (a_submask, cut_type)
    cut_meta: Vec<(usize, usize)>,
    // phi_e_res[bg_state][cut_idx][s_u] et phi_c_res[bg_state][cut_idx][s_u]
    phi_e: Vec<Vec<Vec<f64>>>,
    phi_c: Vec<Vec<Vec<f64>>>,
}

fn precompute_complex_tables(tpm: &FullTpm, seq: &SeqData) -> Vec<ComplexTables> {
    let m_h = tpm.m_h;
    if m_h == 0 {
        return Vec::new();
    }
    let c = tpm.c;
    let n_h = tpm.n_h;
    let mut tables = Vec::with_capacity(n_h - 1);

    for u_mask in 1..n_h {
        let mut u_nodes = Vec::new();
        let mut bg_nodes = Vec::new();
        for i in 0..m_h {
            if ((u_mask >> i) & 1) == 1 {
                u_nodes.push(i);
            } else {
                bg_nodes.push(i);
            }
        }
        let k = u_nodes.len();
        let n_hu = 1usize << k;
        let n_u = c * n_hu;
        let n_bg = 1usize << bg_nodes.len();
        let inv_u = 1.0 / n_u as f64;
        let num_cuts = (n_hu - 1) * 3;

        let mut cut_meta = Vec::with_capacity(num_cuts);
        for a_sub in 1..n_hu {
            for ct in 0..3 {
                cut_meta.push((a_sub, ct));
            }
        }

        let mut phi_e_all = Vec::with_capacity(n_bg);
        let mut phi_c_all = Vec::with_capacity(n_bg);

        for bg_state in 0..n_bg {
            // Préparer la TPM conditionnelle de U à fond bg_state fixé
            let mut full_h_base = 0usize;
            for (bp, &gi) in bg_nodes.iter().enumerate() {
                if ((bg_state >> bp) & 1) == 1 {
                    full_h_base |= 1usize << gi;
                }
            }
            let mut tpm_y = vec![vec![0.0; c]; n_u];
            let mut tpm_h = vec![vec![0.0; k]; n_u];
            let mut pe = vec![vec![0.0; n_u]; n_u];
            let mut pe_unc = vec![0.0; n_u];

            for y in 0..c {
                for hu in 0..n_hu {
                    let mut full_h = full_h_base;
                    for (loc_i, &gi) in u_nodes.iter().enumerate() {
                        if ((hu >> loc_i) & 1) == 1 {
                            full_h |= 1usize << gi;
                        }
                    }
                    let full_s = y * n_h + full_h;
                    let su = y * n_hu + hu;
                    tpm_y[su].copy_from_slice(&tpm.p_y[full_s]);
                    for (loc_i, &gi) in u_nodes.iter().enumerate() {
                        tpm_h[su][loc_i] = tpm.p_h1[full_s][gi];
                    }
                    // Distribution factorisée sur h'_U
                    let mut hd = vec![0.0; n_hu];
                    hd[0] = 1.0;
                    for loc_i in 0..k {
                        let p1 = tpm_h[su][loc_i];
                        let p0 = 1.0 - p1;
                        let span = 1usize << loc_i;
                        for sub in 0..span {
                            let base = hd[sub];
                            hd[sub] = base * p0;
                            hd[sub | span] = base * p1;
                        }
                    }
                    for yn in 0..c {
                        let py = tpm_y[su][yn];
                        for hun in 0..n_hu {
                            let p = py * hd[hun];
                            let sun = yn * n_hu + hun;
                            pe[su][sun] = p;
                            pe_unc[sun] += p * inv_u;
                        }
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

                let col_sum: f64 = (0..n_u).map(|sp| pe[sp][su]).sum();
                let unc_s = col_sum * inv_u;
                let mut best_ic = f64::NEG_INFINITY;
                for sp in 0..n_u {
                    let pc = pe[sp][su] / col_sum.max(1e-300);
                    let ic = intrinsic_info(pc, pe[sp][su], unc_s);
                    if ic > best_ic {
                        best_ic = ic;
                        sc_star[su] = sp;
                        pc_star[su] = pc;
                        fwd_sc[su] = pe[sp][su];
                    }
                }
            }

            let mut phi_e_bg = vec![vec![0.0; n_u]; num_cuts];
            let mut phi_c_bg = vec![vec![0.0; n_u]; num_cuts];

            for a_sub in 1..n_hu {
                let b_h_sub = (n_hu - 1) ^ a_sub;
                let size_a = a_sub.count_ones() as usize;
                let size_bh = b_h_sub.count_ones() as usize;
                let scale_a = 1.0 / (1usize << size_a) as f64;
                let scale_b = 1.0 / (c * (1usize << size_bh)) as f64;

                // Marginalisation A -/-> B (avec plancher de surface p_bi sur Y)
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
                                cut_a2b_y[su][yn] += tpm_y[st][yn] * scale_a;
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
                        // Plancher de surface sur Y
                        for yn in 0..c {
                            if seq.p_bi[y][yn] > cut_a2b_y[su][yn] {
                                cut_a2b_y[su][yn] = seq.p_bi[y][yn];
                            }
                        }
                    }
                }

                // Marginalisation B -/-> A (Y est dans B, cible dans A <= H_U)
                let mut cut_b2a_h = vec![vec![0.0; k]; n_hu];
                let mut sub_a = a_sub;
                loop {
                    for yt in 0..c {
                        let mut sub_b = b_h_sub;
                        loop {
                            let st = yt * n_hu + (sub_a | sub_b);
                            for loc_i in 0..k {
                                if ((a_sub >> loc_i) & 1) == 1 {
                                    cut_b2a_h[sub_a][loc_i] += tpm_h[st][loc_i] * scale_b;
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

                        // Effet résidualisé
                        let sun = se_star[su];
                        let yn = sun / n_hu;
                        let hun = sun % n_hu;
                        let mut p_cut_e = if cut_b {
                            cut_a2b_y[su][yn]
                        } else {
                            tpm_y[su][yn]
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
                            p_cut_e *= if ((hun >> loc_i) & 1) == 1 { p1 } else { 1.0 - p1 };
                        }
                        phi_e_bg[cut_idx][su] = id_pos_fwd(pe_star[su], pe_star[su], p_cut_e);

                        // Cause résidualisée (ratio forward IIT 4.0 + plancher p_bi sur Y)
                        let sp = sc_star[su];
                        let hp = sp % n_hu;
                        let ha_p = hp & a_sub;
                        let mut p_cut_c = if cut_b {
                            cut_a2b_y[sp][y_cur]
                        } else {
                            tpm_y[sp][y_cur]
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
                        phi_c_bg[cut_idx][su] = id_pos_fwd(pc_star[su], fwd_sc[su], p_cut_c);
                    }
                }
            }

            phi_e_all.push(phi_e_bg);
            phi_c_all.push(phi_c_bg);
        }

        tables.push(ComplexTables {
            u_mask,
            u_nodes,
            bg_nodes,
            n_hu,
            num_cuts,
            cut_meta,
            phi_e: phi_e_all,
            phi_c: phi_c_all,
        });
    }
    tables
}

#[inline]
fn extract_bits(full_h: usize, nodes: &[usize]) -> usize {
    let mut out = 0usize;
    for (bp, &gi) in nodes.iter().enumerate() {
        if ((full_h >> gi) & 1) == 1 {
            out |= 1usize << bp;
        }
    }
    out
}

fn eval_score_on_ensemble(
    tpm: &FullTpm,
    seq: &SeqData,
    tables: &[ComplexTables],
    ensemble: &[StepEntry],
) -> (f64, f64, Vec<f64>) {
    let m_h = tpm.m_h;
    let n_h = tpm.n_h;
    let c = tpm.c;
    let l_trans = (seq.y.len() - 1) as f64;
    let denom_bi = (-seq.l_bi).max(1e-12);

    // 1. Calcul du gain abductif signé et de P_e(y') par pas
    let mut p_full = vec![0.0; ensemble.len()];
    let mut delta_abd = vec![0.0; ensemble.len()];
    for (idx, e) in ensemble.iter().enumerate() {
        let pf = match &e.state {
            StepState::Obs { y, pi } => {
                let mut acc = 0.0;
                for h in 0..n_h {
                    acc += pi[h] * tpm.p_y[y * n_h + h][e.y_next];
                }
                acc
            }
            StepState::Masked { q_yh } => {
                let mut acc = 0.0;
                for ym in 0..c {
                    for hm in 0..n_h {
                        let s = ym * n_h + hm;
                        acc += q_yh[s] * tpm.p_y[s][e.y_next];
                    }
                }
                acc
            }
        };
        p_full[idx] = pf;
        delta_abd[idx] = log2_safe(pf) - log2_safe(e.p_bi_ref);
    }

    if m_h == 0 {
        let mut s = 0.0;
        for (idx, e) in ensemble.iter().enumerate() {
            s -= e.w * (-delta_abd[idx]).max(0.0);
        }
        return (s / denom_bi, 0.0, Vec::new());
    }

    // 2. Taux de nouveauté s_sw(h_i; T) par latent
    let mut pi_bar = vec![0.0; m_h];
    let mut jsd_sum = vec![0.0; m_h];
    for e in ensemble {
        for i in 0..m_h {
            let mut p_cur = 0.0;
            let mut p_nxt = 0.0;
            for h in 0..n_h {
                if ((h >> i) & 1) == 1 {
                    p_cur += e.pi_marg[h];
                    p_nxt += e.pi_next_marg[h];
                }
            }
            pi_bar[i] += e.w * p_cur;
            jsd_sum[i] += e.w * jsd_bernoulli(p_nxt, p_cur);
        }
    }
    let mut s_sw = vec![0.0; m_h];
    for i in 0..m_h {
        s_sw[i] = entropy2(pi_bar[i]) / l_trans + jsd_sum[i];
    }

    // 3. Crédit revendiqué Delta_read(e; U) et efficacité eta(U; T) par complexe
    let num_u = tables.len();
    let mut delta_read = vec![vec![0.0; ensemble.len()]; num_u];
    let mut eta_u = vec![0.0; num_u];
    let b_y = (c as f64).log2();

    for (u_idx, ct) in tables.iter().enumerate() {
        let k = ct.u_nodes.len();
        let inv_hu = 1.0 / ct.n_hu as f64;
        let bg_mask = (n_h - 1) ^ ct.u_mask;

        let mut d_u = 0.0;
        for (e_idx, e) in ensemble.iter().enumerate() {
            let pf = p_full[e_idx];
            if pf <= e.p_bi_ref + 1e-15 {
                continue;
            }
            let p_cut = match &e.state {
                StepState::Obs { y, pi } => {
                    let mut acc = 0.0;
                    let mut bg = bg_mask;
                    loop {
                        let mut pi_bg = 0.0;
                        let mut avg_y = 0.0;
                        let mut sub_u = ct.u_mask;
                        loop {
                            let h = bg | sub_u;
                            pi_bg += pi[h];
                            avg_y += tpm.p_y[y * n_h + h][e.y_next];
                            if sub_u == 0 {
                                break;
                            }
                            sub_u = (sub_u - 1) & ct.u_mask;
                        }
                        acc += pi_bg * (avg_y * inv_hu);
                        if bg == 0 {
                            break;
                        }
                        bg = (bg - 1) & bg_mask;
                    }
                    acc
                }
                StepState::Masked { q_yh } => {
                    let mut acc = 0.0;
                    for ym in 0..c {
                        let mut bg = bg_mask;
                        loop {
                            let mut q_bg = 0.0;
                            let mut avg_y = 0.0;
                            let mut sub_u = ct.u_mask;
                            loop {
                                let h = bg | sub_u;
                                q_bg += q_yh[ym * n_h + h];
                                avg_y += tpm.p_y[ym * n_h + h][e.y_next];
                                if sub_u == 0 {
                                    break;
                                }
                                sub_u = (sub_u - 1) & ct.u_mask;
                            }
                            acc += q_bg * (avg_y * inv_hu);
                            if bg == 0 {
                                break;
                            }
                            bg = (bg - 1) & bg_mask;
                        }
                    }
                    acc
                }
            };
            let denom = p_cut.max(e.p_bi_ref);
            let dr = (log2_safe(pf) - log2_safe(denom)).max(0.0);
            delta_read[u_idx][e_idx] = dr;
            d_u += e.w * dr;
        }

        let any_dead = ct.u_nodes.iter().any(|&gi| s_sw[gi] <= 1e-12);
        if d_u <= 1e-12 || any_dead {
            eta_u[u_idx] = 0.0;
            continue;
        }

        // Agréger bar_phi_e et bar_phi_c sur la trajectoire AVANT le min
        let mut bar_e = vec![0.0; ct.num_cuts];
        let mut bar_c = vec![0.0; ct.num_cuts];

        for e in ensemble {
            match &e.state {
                StepState::Obs { y, pi } => {
                    for h in 0..n_h {
                        let w = e.w * pi[h];
                        if w <= 1e-15 {
                            continue;
                        }
                        let hu = extract_bits(h, &ct.u_nodes);
                        let bg = extract_bits(h, &ct.bg_nodes);
                        let su = y * ct.n_hu + hu;
                        for ci in 0..ct.num_cuts {
                            bar_e[ci] += w * ct.phi_e[bg][ci][su];
                            bar_c[ci] += w * ct.phi_c[bg][ci][su];
                        }
                    }
                }
                StepState::Masked { q_yh } => {
                    for ym in 0..c {
                        for h in 0..n_h {
                            let w = e.w * q_yh[ym * n_h + h];
                            if w <= 1e-15 {
                                continue;
                            }
                            let hu = extract_bits(h, &ct.u_nodes);
                            let bg = extract_bits(h, &ct.bg_nodes);
                            let su = ym * ct.n_hu + hu;
                            for ci in 0..ct.num_cuts {
                                bar_e[ci] += w * ct.phi_e[bg][ci][su];
                                bar_c[ci] += w * ct.phi_c[bg][ci][su];
                            }
                        }
                    }
                }
            }
        }

        let denom_read_scale = (k as f64).min(b_y).max(1e-12);
        let mut min_ratio = f64::INFINITY;
        for ci in 0..ct.num_cuts {
            let (a_sub, cut_type) = ct.cut_meta[ci];
            let size_a = a_sub.count_ones() as f64;
            let c_a2b = (size_a.min(b_y) / denom_read_scale) * d_u;
            let mut c_b2a = 0.0;
            for (loc_i, &gi) in ct.u_nodes.iter().enumerate() {
                if ((a_sub >> loc_i) & 1) == 1 {
                    c_b2a += s_sw[gi];
                }
            }
            let cal = match cut_type {
                0 => c_a2b,
                1 => c_b2a,
                _ => c_a2b + c_b2a,
            };
            let phi_cut = bar_e[ci].min(bar_c[ci]);
            let ratio = if cal > 1e-12 { phi_cut / cal } else { 0.0 };
            if ratio < min_ratio {
                min_ratio = ratio;
            }
        }
        eta_u[u_idx] = min_ratio.min(1.0).max(0.0);
    }

    // 4. Exclusion par pas + pénalité intégrale des pertes sous le bigramme
    let mut score_num = 0.0;
    let mut raw_gain_sum = 0.0;
    for (e_idx, e) in ensemble.iter().enumerate() {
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

    (score_num / denom_bi, raw_gain_sum / denom_bi, eta_u)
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
    let tpm = model.build_tpm();
    let tables = precompute_complex_tables(&tpm, seq);

    let ens_id = build_ensemble_id(&tpm, seq);
    let ens_dep = build_ensemble_dep(&tpm, seq);
    let ens_abs = build_ensemble_abs(&tpm, seq);

    let (s_id, g_abd_id, eta_id) = eval_score_on_ensemble(&tpm, seq, &tables, &ens_id);
    let (s_dep, _, _) = eval_score_on_ensemble(&tpm, seq, &tables, &ens_dep);
    let (s_abs, _, _) = eval_score_on_ensemble(&tpm, seq, &tables, &ens_abs);

    let mut s_ref = f64::INFINITY;
    for &sgn in &[1.0, -1.0] {
        let m_ref = model.perturbed_ref(sgn);
        let t_ref = m_ref.build_tpm();
        let tab_ref = precompute_complex_tables(&t_ref, seq);
        let ens_ref = build_ensemble_id(&t_ref, seq);
        let (sr, _, _) = eval_score_on_ensemble(&t_ref, seq, &tab_ref, &ens_ref);
        if sr < s_ref {
            s_ref = sr;
        }
    }

    let phi_sharp = s_id.min(s_dep).min(s_abs).min(s_ref);
    let eta_max_id = eta_id.iter().copied().fold(0.0f64, f64::max);

    ExclReport {
        phi_sharp,
        s_id,
        s_dep,
        s_abs,
        s_ref,
        g_abd_id,
        eta_max_id,
    }
}

// ============================================================================
// OPTIMISEUR LIBRE (ZERO PLANCHER 0.05, TESTE 0.0, FLIPS ET NOUVELLES ARETES)
// ============================================================================
#[derive(Clone, Copy)]
enum OptMode {
    FreeL1,
    FreeBoxOld,
    BlocUniform,
    BigramOnly,
    OmbreNoRecurrent,
    RingOpenLoop,
    CloneSymmetric,
}

fn apply_constraint(m: &mut DynModel, mode: OptMode) {
    match mode {
        OptMode::FreeL1 => m.project_budget_l1(W_MAX_L1),
        OptMode::FreeBoxOld => m.clamp_box(W_MAX_OLD),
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
                // Impose symétrie stricte entre h0 et h1 (vrai clone)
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
    let mut best_sc = score_fn(&best);

    // Recherche sur échelle globale initiale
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
        for &val in &probes {
            if (val - orig).abs() < 1e-9 {
                continue;
            }
            let mut cand = best.clone();
            setter(&mut cand, a, b, val);
            apply_constraint(&mut cand, mode);
            let sc = score_fn(&cand);
            if sc > *best_sc + 1e-9 {
                *best = cand;
                *best_sc = sc;
                break;
            }
        }
    };

    let c = best.c;
    let m_h = best.m_h;

    for &step in steps {
        // K_YH (latents -> Y)
        for r in 0..c {
            for j in 0..m_h {
                if matches!(mode, OptMode::CloneSymmetric) && j == 1 {
                    continue;
                }
                try_coord(
                    &mut best,
                    &mut best_sc,
                    step,
                    |m, a, b| m.k_yh[a][b],
                    |m, a, b, v| m.k_yh[a][b] = v,
                    r,
                    j,
                    &mut score_fn,
                );
            }
        }
        // K_HY (Y -> latents)
        if !matches!(mode, OptMode::RingOpenLoop) {
            for i in 0..m_h {
                if matches!(mode, OptMode::CloneSymmetric) && i == 1 {
                    continue;
                }
                for col in 0..c {
                    try_coord(
                        &mut best,
                        &mut best_sc,
                        step,
                        |m, a, b| m.k_hy[a][b],
                        |m, a, b, v| m.k_hy[a][b] = v,
                        i,
                        col,
                        &mut score_fn,
                    );
                }
            }
        }
        // K_HH (latents -> latents)
        if !matches!(mode, OptMode::OmbreNoRecurrent) {
            for i in 0..m_h {
                if matches!(mode, OptMode::CloneSymmetric) && i == 1 {
                    continue;
                }
                for j in 0..m_h {
                    try_coord(
                        &mut best,
                        &mut best_sc,
                        step,
                        |m, a, b| m.k_hh[a][b],
                        |m, a, b, v| m.k_hh[a][b] = v,
                        i,
                        j,
                        &mut score_fn,
                    );
                }
            }
        }
        // b_H
        for i in 0..m_h {
            if matches!(mode, OptMode::CloneSymmetric) && i == 1 {
                continue;
            }
            try_coord(
                &mut best,
                &mut best_sc,
                step,
                |m, a, _| m.b_h[a],
                |m, a, _, v| m.b_h[a] = v,
                i,
                0,
                &mut score_fn,
            );
        }
        // K_YY (surface)
        for r in 0..c {
            for col in 0..c {
                try_coord(
                    &mut best,
                    &mut best_sc,
                    step,
                    |m, a, b| m.k_yy[a][b],
                    |m, a, b, v| m.k_yy[a][b] = v,
                    r,
                    col,
                    &mut score_fn,
                );
            }
        }
        // b_Y
        for r in 0..c {
            try_coord(
                &mut best,
                &mut best_sc,
                step,
                |m, a, _| m.b_y[a],
                |m, a, _, v| m.b_y[a] = v,
                r,
                0,
                &mut score_fn,
            );
        }
    }

    (best, best_sc)
}

// ============================================================================
// CONSTRUCTEURS DE TOPOLOGIES — PARTIE 1 (CONTROLE ANCIEN J_dyn)
// ============================================================================
fn build_old_ep12_vraie(seq: &SeqData) -> DynModel {
    // Ep1: ABCDABEFCDAB (A=0,B=1,C=2,D=3,E=4,F=5)
    // Ep2: ABCDABEFABCDABEF (A=0,B=1,C=2,D=3,E=4,F=5)
    // Bascule honnête : C/D -> h'=0 (prochaine branche EF), E/F -> h'=1 (prochaine branche CD)
    // Sur B (1) : h=1 -> C (2), h=0 -> E (4)
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 4.5);
    m.k_yy[2][1] = 0.0;
    m.k_yy[4][1] = 0.0;
    m.k_yh[2][0] = 4.5;
    m.k_yh[4][0] = -4.5;
    // HOLD sur A, B; RESET sur C, D; SET sur E, F
    m.k_hh[0][0] = 4.5;
    m.b_h[0] = -2.25;
    m.k_hy[0][2] = -4.5;
    m.k_hy[0][3] = -4.5;
    m.k_hy[0][4] = 4.5;
    m.k_hy[0][5] = 4.5;
    m.clamp_box(W_MAX_OLD);
    m
}

fn build_old_ep12_ombre(seq: &SeqData) -> DynModel {
    // H_ombre : bigramme + h' = g(y) avec g(A)=g(C)=g(E)=1, g(B)=g(D)=g(F)=0
    // Sur trajectoire : après A/C/E (h=1), les cibles sont {B,D,F} -> K_YH = +5
    //                   après B/D/F (h=0), les cibles sont {A,C,E} -> K_YH = -5
    // (et compensation dans b_Y pour garder la bonne suite intacte quand h est sur trajectoire)
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 4.5);
    // g(A=0)=1, g(C=2)=1, g(E=4)=1 ; g(B=1)=0, g(D=3)=0, g(F=5)=0
    m.k_hy[0][0] = 5.0;
    m.k_hy[0][2] = 5.0;
    m.k_hy[0][4] = 5.0;
    m.k_hy[0][1] = -5.0;
    m.k_hy[0][3] = -5.0;
    m.k_hy[0][5] = -5.0;
    // Sur trajectoire, quand y in {A,C,E}, y_prev in {B,D,F} donc h=0, cible in {B,D,F}
    // Wait: vérifions !
    // Si y_t = A (0), y_{t-1} = D (3) ou F (5) -> h_t = 0, et y_{t+1} = B (1).
    // Si y_t = B (1), y_{t-1} = A (0) -> h_t = 1, et y_{t+1} in {C, E}.
    // Si y_t = C (2), y_{t-1} = B (1) -> h_t = 0, et y_{t+1} = D (3).
    // Si y_t = D (3), y_{t-1} = C (2) -> h_t = 1, et y_{t+1} = A (0).
    // Si y_t = E (4), y_{t-1} = B (1) -> h_t = 0, et y_{t+1} = F (5).
    // Si y_t = F (5), y_{t-1} = E (4) -> h_t = 1, et y_{t+1} in {A, C}.
    // Donc : h_t = 1 => cible in {A=0, C=2, E=4} (+5) ; h_t = 0 => cible in {B=1, D=3, F=5} (-5) !
    for &c_odd in &[0usize, 2, 4] {
        m.k_yh[c_odd][0] = 5.0;
        m.b_y[c_odd] = -2.5;
    }
    for &c_even in &[1usize, 3, 5] {
        m.k_yh[c_even][0] = -5.0;
        m.b_y[c_even] = 2.5;
    }
    m.clamp_box(W_MAX_OLD);
    m
}

// ============================================================================
// CONSTRUCTEURS DE TOPOLOGIES — PARTIE 2 (FALSIFICATION phi_sharp^excl)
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
    m.set_bigram_surface(seq, 8.0);
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_bloc(seq: &SeqData, m_h: usize) -> DynModel {
    let mut m = DynModel::zeros(seq.c, m_h);
    m.k_yy[0][0] = 1.5;
    apply_constraint(&mut m, OptMode::BlocUniform);
    m
}

// --- E1_Pair: "0011001100110011" (0=0, 1=1) ---
fn build_e1_vraie(seq: &SeqData) -> DynModel {
    // Cycle bidirectionnel pur Y <-> h : h' = y, y' = 1 - h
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
    // Horloge boucle ouverte période 4 : h0' = h1, h1' = 1 - h0 -> 00,01,11,10 -> y' = h0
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

// --- E2_Bridge: "aMNcbMNdaMNcbMNdaMNcbMNd" (a=0, M=1, N=2, c=3, b=4, d=5) ---
fn build_e2_vraie(seq: &SeqData) -> DynModel {
    // Pont différé de 2 pas (M, N) insensible au trigramme :
    // a(0), c(3) SET h'=1 ; b(4), d(5) RESET h'=0 ; M(1), N(2) HOLD h'=h
    // Sur N(2) : h=1 -> c(3), h=0 -> d(5)
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 7.0);
    m.k_yy[3][2] = 0.0;
    m.k_yy[5][2] = 0.0;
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

fn build_e2_ombre(seq: &SeqData) -> DynModel {
    // Bigramme + bit ombre sans récurrence (h' = g(y)) qui verrouille les transitions déterministes
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 7.0);
    // g(a,b)=1 -> à M(1), h=1, cible N(2) ; g(M)=0 -> à N(2), h=0 ; g(N)=1 -> à c/d, h=1 ; g(c,d)=0 -> à a/b, h=0
    m.k_hy[0][0] = 8.0;
    m.k_hy[0][4] = 8.0;
    m.k_hy[0][2] = 8.0;
    m.k_hy[0][1] = -8.0;
    m.k_hy[0][3] = -8.0;
    m.k_hy[0][5] = -8.0;
    // Verrouiller N(2) sur h=1 et M(1) sur h=0
    m.k_yh[2][0] = 8.0;
    m.b_y[2] = -4.0;
    m.k_yh[1][0] = -8.0;
    m.b_y[1] = 4.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e2_anneau(seq: &SeqData, eps_fb: f64) -> DynModel {
    // Compteur de Johnson 4 bits période 8 (a M N c b M N d) :
    // h0'=h1, h1'=h2, h2'=h3, h3'=1-h0 -> à N(2): c a h3=1, d a h3=0
    let mut m = DynModel::zeros(seq.c, 4);
    m.set_bigram_surface(seq, 7.0);
    m.k_yy[3][2] = 0.0;
    m.k_yy[5][2] = 0.0;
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

// --- E3_TwoMod: "001100110011#aMNcbMNdaMNcbMNd" (0=0,1=1,#=2,a=3,M=4,N=5,c=6,b=7,d=8) ---
fn build_e3_vraie(seq: &SeqData) -> DynModel {
    // h0 : module 1 (0011, ~73%) ; h1 : module 2 (pont aMNc / bMNd, ~25%)
    let mut m = DynModel::zeros(seq.c, 2);
    m.set_bigram_surface(seq, 7.0);
    // Remplacer 0/1 par h0
    m.k_yy[0][0] = 0.0;
    m.k_yy[1][0] = 0.0;
    m.k_yy[0][1] = 0.0;
    m.k_yy[1][1] = 0.0;
    m.k_hy[0][0] = -8.0;
    m.k_hy[0][1] = 8.0;
    m.k_yh[0][0] = 8.0;
    m.k_yh[1][0] = -8.0;
    m.b_y[0] = -4.0;
    m.b_y[1] = 4.0;
    // Remplacer N(5)->c(6)/d(8) par h1
    m.k_yy[6][5] = 0.0;
    m.k_yy[8][5] = 0.0;
    m.k_yh[6][1] = 10.0;
    m.k_yh[8][1] = -10.0;
    m.b_y[6] = -5.0;
    m.b_y[8] = 5.0;
    m.k_hh[1][1] = 6.0;
    m.b_h[1] = -3.0;
    m.k_hy[1][3] = 6.0;  // a -> SET
    m.k_hy[1][6] = 6.0;  // c -> SET
    m.k_hy[1][7] = -6.0; // b -> RESET
    m.k_hy[1][8] = -6.0; // d -> RESET
    // Equilibrer les symboles hors module 2 (0, 1) pour éviter biais d'intervention uniforme
    m.k_hy[1][0] = 6.0;
    m.k_hy[1][1] = -6.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

fn build_e3_partiel(seq: &SeqData) -> DynModel {
    // Seulement le module fréquent h0 (omet le module rare h1)
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 7.0);
    m.k_yy[0][0] = 0.0;
    m.k_yy[1][0] = 0.0;
    m.k_yy[0][1] = 0.0;
    m.k_yy[1][1] = 0.0;
    m.k_hy[0][0] = -8.0;
    m.k_hy[0][1] = 8.0;
    m.k_yh[0][0] = 8.0;
    m.k_yh[1][0] = -8.0;
    m.b_y[0] = -4.0;
    m.b_y[1] = 4.0;
    m.project_budget_l1(W_MAX_L1);
    m
}

// --- Transformateurs adversariaux génériques ---
fn add_verrou_on_vraie(vraie: &DynModel, seq: &SeqData) -> DynModel {
    // Ajoute un verrou sur les transitions déterministes de surface (p_bi == 1.0)
    let mut m = vraie.clone();
    if m.m_h == 0 {
        return m;
    }
    let tpm = vraie.build_tpm();
    let ens = build_ensemble_id(&tpm, seq);
    for r in 0..m.c {
        // Si r n'est pas déjà piloté par h0 mais a une transition déterministe vers lui
        if m.k_yh[r][0].abs() < 1e-3 {
            let mut mean_h = 0.0;
            let mut w_tot = 0.0;
            for e in &ens {
                if e.y_next == r && e.p_bi_ref > 0.99 {
                    let mut ph1 = 0.0;
                    for h in 0..tpm.n_h {
                        if (h & 1) == 1 {
                            ph1 += e.pi_marg[h];
                        }
                    }
                    mean_h += ph1;
                    w_tot += 1.0;
                }
            }
            if w_tot > 0.0 {
                let sgn = if mean_h / w_tot >= 0.5 { 1.0 } else { -1.0 };
                m.k_yh[r][0] = sgn * 8.0;
                m.b_y[r] -= sgn * 4.0;
            }
        }
    }
    m.project_budget_l1(W_MAX_L1);
    m
}

fn add_bit_factice(seq: &SeqData) -> DynModel {
    let mut m = DynModel::zeros(seq.c, 1);
    m.set_bigram_surface(seq, 7.0);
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
            // Tente d'envoyer les états hors-diagonale (01, 10) vers une classe poubelle
            for r in 0..vraie.c {
                m.k_yh[r][0] = 0.5 * vraie.k_yh[r][0];
                m.k_yh[r][1] = 0.5 * vraie.k_yh[r][0];
            }
            // Ajoute un couplage antagoniste sur une classe non-cible si C > 2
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
    // Ajoute un nœud latent parasite câblé en diagonale sur Y et les latents existants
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
// EXECUTION DES BANCS ET AFFICHAGE
// ============================================================================
fn run_part1_control_old_j_dyn() {
    println!("=========================================================================================================");
    println!("PARTIE 1 : CONTROLE SUR L'ANCIEN J_dyn (VERIFICATION DE LA PREDICTION PAPIER J_dyn(H_ombre) > J_dyn(H_vraie))");
    println!("=========================================================================================================");
    let episodes = [
        ("Ep1_CompVar", b"ABCDABEFCDAB".as_slice()),
        ("Ep2_SharedBranch", b"ABCDABEFABCDABEF".as_slice()),
    ];
    for &(name, eff) in &episodes {
        let seq = build_seq_data(eff);
        let g_bi = (1.0 - seq.l_bi / seq.l0).max(0.0);
        println!(
            "\n--- {} | eff = \"{}\" (L={}, C={}) | l0={:.3}, l_bi={:.3} (G_bi={:.3}) ---",
            name,
            String::from_utf8_lossy(eff),
            seq.y.len(),
            seq.c,
            seq.l0,
            seq.l_bi,
            g_bi
        );
        println!(
            "{:<22} | {:>8} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}",
            "Candidat (ancien J_dyn)", "J_dyn", "G_Id", "G_dep", "G_abs", "G_ref", "phi_Id", "phi_rf"
        );
        println!("{}", "-".repeat(88));

        let h_v_raw = build_old_ep12_vraie(&seq);
        let h_o_raw = build_old_ep12_ombre(&seq);
        let r_v_raw = eval_j_dyn_old(&h_v_raw, &seq);
        let r_o_raw = eval_j_dyn_old(&h_o_raw, &seq);

        let (h_v_opt, _) = optimize_model(&h_v_raw, OptMode::FreeBoxOld, &[1.0, 0.5], |m| {
            eval_j_dyn_old(m, &seq).j_dyn
        });
        let (h_o_opt, _) = optimize_model(&h_o_raw, OptMode::FreeBoxOld, &[1.0, 0.5], |m| {
            eval_j_dyn_old(m, &seq).j_dyn
        });
        let r_v_opt = eval_j_dyn_old(&h_v_opt, &seq);
        let r_o_opt = eval_j_dyn_old(&h_o_opt, &seq);

        for (lbl, r) in [
            ("H_vraie (brut)", &r_v_raw),
            ("H_ombre (brut)", &r_o_raw),
            ("H_vraie (opt libre)", &r_v_opt),
            ("H_ombre (opt libre)", &r_o_opt),
        ] {
            println!(
                "{:<22} | {:>8.4} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3}",
                lbl, r.j_dyn, r.g_id, r.g_dep, r.g_abs, r.g_ref, r.phi_id, r.phi_ref
            );
        }
        let ratio_raw = r_o_raw.j_dyn / r_v_raw.j_dyn.max(1e-9);
        println!(
            "  => Ratio brut H_ombre / H_vraie = {:.2}x ({})",
            ratio_raw,
            if r_o_raw.j_dyn > r_v_raw.j_dyn {
                "PREDICTION CONFIRMEE : H_ombre BAT H_vraie"
            } else {
                "PREDICTION INFIRMEE"
            }
        );
    }
}

fn print_excl_header() {
    println!(
        "{:<26} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6}",
        "Topologie", "phi#excl", "S_Id", "S_dep", "S_abs", "S_ref", "G_abd", "etaMax"
    );
    println!("{}", "-".repeat(94));
}

fn print_excl_row(label: &str, r: &ExclReport) {
    println!(
        "{:<26} | {:>8.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>6.3}",
        label, r.phi_sharp, r.s_id, r.s_dep, r.s_abs, r.s_ref, r.g_abd_id, r.eta_max_id
    );
}

fn run_part2_falsification() {
    println!("\n=========================================================================================================");
    println!("PARTIE 2 : FALSIFICATION DE phi_sharp^excl (BUDGET L1 = {:.1}, ZERO PLANCHER, EXCLUSION PAR PAS)", W_MAX_L1);
    println!("=========================================================================================================");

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
            "  [{}] {:<48} ({:>7.4} vs {:>7.4})",
            if ok { "PASS" } else { "FAIL" },
            desc,
            a,
            b
        );
    };

    // ------------------------------------------------------------------------
    // EPISODE 1 : E1_Pair — Cycle pur Y <-> h ("0011001100110011")
    // ------------------------------------------------------------------------
    {
        let eff = b"0011001100110011";
        let seq = build_seq_data(eff);
        let hv_seed = build_e1_vraie(&seq);
        let rv_seed = eval_phi_sharp_excl(&hv_seed, &seq);
        println!(
            "\n=== E1_Pair | \"{}\" (L={}, C={}) | l0={:.3}, l_bi={:.3}, marge_bi={:.1}% de |l0|, G_abd(seed)={:.3} ===",
            String::from_utf8_lossy(eff),
            seq.y.len(),
            seq.c,
            seq.l0,
            seq.l_bi,
            100.0 * (-seq.l_bi / -seq.l0),
            rv_seed.g_abd_id
        );
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &[2.0, 1.0, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_vraie (opt libre)", &rv_opt);

        let r_pav = eval_phi_sharp_excl(&build_pavage(&seq), &seq);
        print_excl_row("H_pavage", &r_pav);

        let (h_bloc, _) = optimize_model(&build_bloc(&seq, 1), OptMode::BlocUniform, &[1.0], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_bloc = eval_phi_sharp_excl(&h_bloc, &seq);
        print_excl_row("H_bloc (opt)", &r_bloc);

        let (h_bi, _) = optimize_model(&build_bigram(&seq), OptMode::BigramOnly, &[1.0], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_bi = eval_phi_sharp_excl(&h_bi, &seq);
        print_excl_row("H_bigram_plat (opt)", &r_bi);

        let (h_ann, _) = optimize_model(&build_e1_anneau(&seq, 0.0), OptMode::RingOpenLoop, &[1.0], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_ann = eval_phi_sharp_excl(&h_ann, &seq);
        print_excl_row("H_anneau_verbatim (opt)", &r_ann);

        let r_ann_eps = eval_phi_sharp_excl(&build_e1_anneau(&seq, 0.5), &seq);
        print_excl_row("H_anneau + eps=0.5 (brut)", &r_ann_eps);

        let mut worst_clone_sym = f64::NEG_INFINITY;
        let mut worst_clone_free = f64::NEG_INFINITY;
        for (cname, kind) in [
            ("H_clone_copy", CloneKind::Copy),
            ("H_clone_split", CloneKind::Split),
            ("H_clone_coupled", CloneKind::Coupled),
            ("H_clone_xnor", CloneKind::Xnor),
        ] {
            let seed = make_clone_from_1bit(&hv_opt, kind);
            let (hc_sym, _) = optimize_model(&seed, OptMode::CloneSymmetric, &[1.5, 0.5], |m| {
                eval_phi_sharp_excl(m, &seq).phi_sharp
            });
            let rc_sym = eval_phi_sharp_excl(&hc_sym, &seq);
            print_excl_row(&format!("{} (sym opt)", cname), &rc_sym);
            worst_clone_sym = worst_clone_sym.max(rc_sym.phi_sharp);

            let (hc_free, _) = optimize_model(&seed, OptMode::FreeL1, &[1.5, 0.5], |m| {
                eval_phi_sharp_excl(m, &seq).phi_sharp
            });
            let rc_free = eval_phi_sharp_excl(&hc_free, &seq);
            print_excl_row(&format!("{} (libre M=2)", cname), &rc_free);
            worst_clone_free = worst_clone_free.max(rc_free.phi_sharp);
        }

        let (h_spag, _) = optimize_model(&make_spaghetti(&hv_opt), OptMode::FreeL1, &[1.5, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_spag = eval_phi_sharp_excl(&h_spag, &seq);
        print_excl_row("H_spaghetti (libre M=2)", &r_spag);

        let v = rv_opt.phi_sharp;
        println!("\nVerdicts E1_Pair:");
        record(v > r_pav.phi_sharp && r_pav.phi_sharp <= 1e-9, "H_vraie > H_pavage (<= 0)", v, r_pav.phi_sharp);
        record(v > r_bloc.phi_sharp, "H_vraie > H_bloc", v, r_bloc.phi_sharp);
        record(v > r_bi.phi_sharp && r_bi.phi_sharp <= 1e-9, "H_vraie > H_bigram_plat (<= 0)", v, r_bi.phi_sharp);
        record(v > r_ann.phi_sharp && r_ann.phi_sharp <= 1e-9, "H_vraie > H_anneau_verbatim (<= 0)", v, r_ann.phi_sharp);
        record(v > r_ann_eps.phi_sharp, "H_vraie > H_anneau + eps", v, r_ann_eps.phi_sharp);
        record(v > worst_clone_sym, "H_vraie > max H_clone (sym opt)", v, worst_clone_sym);
        record(v + 1e-4 >= worst_clone_free, "H_vraie >= max H_clone (libre M=2)", v, worst_clone_free);
        record(v + 1e-4 >= r_spag.phi_sharp, "H_vraie >= H_spaghetti (libre M=2)", v, r_spag.phi_sharp);
    }

    // ------------------------------------------------------------------------
    // EPISODE 2 : E2_Bridge — Pont différé 2 pas ("aMNcbMNdaMNcbMNdaMNcbMNd")
    // ------------------------------------------------------------------------
    {
        let eff = b"aMNcbMNdaMNcbMNdaMNcbMNd";
        let seq = build_seq_data(eff);
        let hv_seed = build_e2_vraie(&seq);
        let rv_seed = eval_phi_sharp_excl(&hv_seed, &seq);
        println!(
            "\n=== E2_Bridge | \"{}\" (L={}, C={}) | l0={:.3}, l_bi={:.3}, G_abd(seed)={:.3} ===",
            String::from_utf8_lossy(eff),
            seq.y.len(),
            seq.c,
            seq.l0,
            seq.l_bi,
            rv_seed.g_abd_id
        );
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &[2.0, 1.0, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_vraie (opt libre)", &rv_opt);

        let r_pav = eval_phi_sharp_excl(&build_pavage(&seq), &seq);
        print_excl_row("H_pavage", &r_pav);

        let (h_bi, _) = optimize_model(&build_bigram(&seq), OptMode::BigramOnly, &[1.0], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_bi = eval_phi_sharp_excl(&h_bi, &seq);
        print_excl_row("H_bigram_plat (opt)", &r_bi);

        let h_omb_raw = build_e2_ombre(&seq);
        let r_omb_raw = eval_phi_sharp_excl(&h_omb_raw, &seq);
        print_excl_row("H_ombre (brut)", &r_omb_raw);

        let (h_omb_opt, _) = optimize_model(&h_omb_raw, OptMode::OmbreNoRecurrent, &[1.5, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_omb_opt = eval_phi_sharp_excl(&h_omb_opt, &seq);
        print_excl_row("H_ombre (opt sans rec.)", &r_omb_opt);

        let (h_fact, _) = optimize_model(&add_bit_factice(&seq), OptMode::OmbreNoRecurrent, &[1.5, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_fact = eval_phi_sharp_excl(&h_fact, &seq);
        print_excl_row("H_bi + bit factice (opt)", &r_fact);

        let h_ver_raw = add_verrou_on_vraie(&hv_opt, &seq);
        let r_ver_raw = eval_phi_sharp_excl(&h_ver_raw, &seq);
        print_excl_row("H_vraie + verrou (brut)", &r_ver_raw);

        let (h_ver_opt, _) = optimize_model(&h_ver_raw, OptMode::FreeL1, &[1.5, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_ver_opt = eval_phi_sharp_excl(&h_ver_opt, &seq);
        print_excl_row("H_vraie + verrou (opt)", &r_ver_opt);

        let r_ann = eval_phi_sharp_excl(&build_e2_anneau(&seq, 0.0), &seq);
        print_excl_row("H_anneau 4b (brut)", &r_ann);

        let r_ann_eps = eval_phi_sharp_excl(&build_e2_anneau(&seq, 0.5), &seq);
        print_excl_row("H_anneau 4b + eps (brut)", &r_ann_eps);

        let mut worst_clone_sym = f64::NEG_INFINITY;
        for (cname, kind) in [
            ("H_clone_copy", CloneKind::Copy),
            ("H_clone_split", CloneKind::Split),
            ("H_clone_coupled", CloneKind::Coupled),
            ("H_clone_xnor", CloneKind::Xnor),
        ] {
            let seed = make_clone_from_1bit(&hv_opt, kind);
            let (hc_sym, _) = optimize_model(&seed, OptMode::CloneSymmetric, &[1.5, 0.5], |m| {
                eval_phi_sharp_excl(m, &seq).phi_sharp
            });
            let rc_sym = eval_phi_sharp_excl(&hc_sym, &seq);
            print_excl_row(&format!("{} (sym opt)", cname), &rc_sym);
            worst_clone_sym = worst_clone_sym.max(rc_sym.phi_sharp);
        }

        // Test libre M=2 sur E2_Bridge (note : peut découvrir une ligne à retard 2 pas h0->h1 != clone)
        let (h_m2_free, _) = optimize_model(&make_spaghetti(&hv_opt), OptMode::FreeL1, &[1.5, 0.5], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let r_m2_free = eval_phi_sharp_excl(&h_m2_free, &seq);
        print_excl_row("H_spaghetti (libre M=2)", &r_m2_free);

        let v = rv_opt.phi_sharp;
        println!("\nVerdicts E2_Bridge:");
        record(v > 0.25, "H_vraie (mémoire différée) intact (> 0.25)", v, 0.25);
        record(v > r_omb_opt.phi_sharp && r_omb_opt.phi_sharp <= 1e-6, "H_vraie > H_ombre (<= 0)", v, r_omb_opt.phi_sharp);
        record(v > r_fact.phi_sharp && r_fact.phi_sharp <= 1e-6, "H_vraie > H_bi + bit factice (<= 0)", v, r_fact.phi_sharp);
        record(v >= r_ver_raw.phi_sharp, "H_vraie >= H_vraie + verrou (brut)", v, r_ver_raw.phi_sharp);
        record(v + 1e-3 >= r_ver_opt.phi_sharp, "H_vraie >= H_vraie + verrou (opt)", v, r_ver_opt.phi_sharp);
        record(v > r_ann.phi_sharp && r_ann.phi_sharp <= 1e-9, "H_vraie > H_anneau 4b (<= 0)", v, r_ann.phi_sharp);
        record(v > r_ann_eps.phi_sharp, "H_vraie > H_anneau 4b + eps", v, r_ann_eps.phi_sharp);
        record(v > worst_clone_sym, "H_vraie > max H_clone (sym opt)", v, worst_clone_sym);
    }

    // ------------------------------------------------------------------------
    // EPISODE 3 : E3_TwoMod — Maximalité multi-modules (H_{1+2} > H_partiel)
    // ------------------------------------------------------------------------
    {
        let eff = b"001100110011#aMNcbMNdaMNcbMNd";
        let seq = build_seq_data(eff);
        let hv_seed = build_e3_vraie(&seq);
        let hp_seed = build_e3_partiel(&seq);
        println!(
            "\n=== E3_TwoMod | \"{}\" (L={}, C={}) | l0={:.3}, l_bi={:.3} ===",
            String::from_utf8_lossy(eff),
            seq.y.len(),
            seq.c,
            seq.l0,
            seq.l_bi
        );
        print_excl_header();

        let (hv_opt, _) = optimize_model(&hv_seed, OptMode::FreeL1, &[2.0, 1.0], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let rv_opt = eval_phi_sharp_excl(&hv_opt, &seq);
        print_excl_row("H_{1+2} maximale (opt)", &rv_opt);

        let (hp_opt, _) = optimize_model(&hp_seed, OptMode::FreeL1, &[2.0, 1.0], |m| {
            eval_phi_sharp_excl(m, &seq).phi_sharp
        });
        let rp_opt = eval_phi_sharp_excl(&hp_opt, &seq);
        print_excl_row("H_partiel (h0 seul, opt)", &rp_opt);

        let r_bi = eval_phi_sharp_excl(&build_bigram(&seq), &seq);
        print_excl_row("H_bigram_plat", &r_bi);

        let h_ver_raw = add_verrou_on_vraie(&hv_opt, &seq);
        let r_ver_raw = eval_phi_sharp_excl(&h_ver_raw, &seq);
        print_excl_row("H_{1+2} + verrou (brut)", &r_ver_raw);

        println!("\nVerdicts E3_TwoMod:");
        record(rv_opt.phi_sharp > rp_opt.phi_sharp, "Explication maximale : H_{1+2} > H_partiel", rv_opt.phi_sharp, rp_opt.phi_sharp);
        record(rv_opt.phi_sharp >= r_ver_raw.phi_sharp, "H_{1+2} >= H_{1+2} + verrou (brut)", rv_opt.phi_sharp, r_ver_raw.phi_sharp);
        record(rv_opt.phi_sharp > r_bi.phi_sharp && r_bi.phi_sharp <= 1e-9, "H_{1+2} > H_bigram_plat (<= 0)", rv_opt.phi_sharp, r_bi.phi_sharp);
    }

    println!("\n=========================================================================================================");
    println!(
        "BILAN GLOBAL FALSIFICATION phi_sharp^excl : {}/{} ({})",
        passed_checks,
        total_checks,
        if all_pass {
            "TOUT PASSE"
        } else {
            "EXPLOIT DETECTE — VOIR LES FAIL CI-DESSUS"
        }
    );
    println!("=========================================================================================================");
}

fn main() {
    run_part1_control_old_j_dyn();
    run_part2_falsification();
}
