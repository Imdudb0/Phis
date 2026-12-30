use std::collections::{HashMap, HashSet};

use crate::model::{
    BND_DIM, D_ATT, D_H, D_S, D_SC, FEAT_DIM, GRU_CAT_DIM, IN_DIM, K_LIN, LnCache, N_BM, N_DIFF,
    N_ITER, N_MOLD, PhisharpModel, QRY_DIM, STRUCT_DIM, T_DENSE_MAX, layer_norm_forward, sigmoid,
    softplus,
};
use crate::primitives::{
    EmergentDelimiters, Perception, SpanMotifs, UnitSpan, discover_delimiters, extract_span_motifs,
    split_units, unit_token_spans,
};

#[derive(Clone, Debug)]
pub struct AbductionResult {
    pub start: usize,
    pub end: usize,
    pub confidence: f32,
    pub n_units: usize,
    pub n_candidates: usize,
    pub mode_gen: f32,
    pub mode_rel: f32,
    pub mode_conv: f32,
    pub delims: (Option<u8>, Option<u8>, Option<u8>),
    pub query_span: Option<(usize, usize)>,
}

#[derive(Clone)]
pub struct GruStepCache {
    pub cat_u: Vec<f32>,
    pub u: Vec<f32>,
    pub r: Vec<f32>,
    pub htilde: Vec<f32>,
    pub ln: Vec<LnCache>,
}

#[derive(Clone)]
pub struct GruCache {
    pub states: Vec<Vec<f32>>,
    pub steps: Vec<GruStepCache>,
}

impl GruCache {
    pub fn final_states(&self) -> &[f32] {
        &self.states[N_ITER]
    }
}

#[derive(Clone)]
pub struct DenseWmCache {
    pub t: usize,
    pub e_mat: Vec<f32>,
    pub b_hist: Vec<Vec<f32>>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub r_mat: Vec<f32>,
    pub m_mat: Vec<f32>,
}

#[derive(Clone)]
pub struct BoundaryCache {
    pub feats: Vec<f32>,
    pub probs: Vec<f32>,
}

#[derive(Clone)]
pub struct MoldEval {
    pub c_ext_n: f32,
    pub c_tot: f32,
    pub f_rel: f32,
    pub f_state: f32,
    pub i_irr: f32,
    pub exact_prim: f32,
    pub is_whole: f32,
    pub p_hist: Vec<Vec<f32>>,
    pub row_sum: Vec<f32>,
    pub row_max_idx: Vec<usize>,
    pub row_max_val: Vec<f32>,
    pub h_start: usize,
    pub h_end: usize,
    pub dense_tracked: bool,
}

#[derive(Clone)]
pub struct StructEncCache {
    pub raw: Vec<f32>,
    pub z: Vec<f32>,
    pub cause: Vec<f32>,
    pub eff: Vec<f32>,
}

#[derive(Clone)]
pub struct DiffusionGraph {
    pub n_units: usize,
    pub cols: Vec<Vec<(usize, f32, f32)>>,
    pub col_sums_1: Vec<f32>,
    pub w1_cols: Vec<Vec<(usize, f32)>>,
    pub col_sums_s: Vec<f32>,
    pub ws_cols: Vec<Vec<(usize, f32)>>,
}

#[derive(Clone)]
pub struct DiffusionCache {
    pub graph: DiffusionGraph,
    pub q_hist: Vec<Vec<f32>>,
    pub bg_hist: Vec<Vec<f32>>,
    pub a1: Vec<f32>,
    pub b1: Vec<f32>,
    pub sum_q1: f32,
    pub sum_b1: f32,
    pub am: Vec<f32>,
    pub bm: Vec<f32>,
    pub sum_qm: f32,
    pub sum_bm: f32,
    pub m_not0: Vec<f32>,
    pub g_q: Vec<f32>,
    pub ch_nodes: Vec<usize>,
    pub alpha: Vec<f32>,
    pub f1: Vec<f32>,
    pub f1_n: Vec<f32>,
    pub f1_sum: Vec<f32>,
    pub f1_den: Vec<f32>,
    pub b1_h: Vec<f32>,
    pub b1_n: Vec<f32>,
    pub sum_b1_h: f32,
    pub f2: Vec<f32>,
    pub f2_n: Vec<f32>,
    pub f2_sum: Vec<f32>,
    pub f2_den: Vec<f32>,
    pub b2_h: Vec<f32>,
    pub b2_n: Vec<f32>,
    pub sum_b2_h: f32,
    pub r1: Vec<f32>,
    pub e1: Vec<f32>,
    pub s1_1: Vec<f32>,
    pub r2: Vec<f32>,
    pub e2: Vec<f32>,
    pub s1_2: Vec<f32>,
    pub raw_pmi_1: Vec<f32>,
    pub pmi_1: Vec<f32>,
    pub raw_pmi_m: Vec<f32>,
    pub pmi_m: Vec<f32>,
    pub conv_2: Vec<f32>,
    pub conv_3: Vec<f32>,
    pub raw_act_m: Vec<f32>,
    pub direct: Vec<f32>,
    pub max_dir_idx: usize,
    pub max_dir_val: f32,
    pub a1_sharpness: f32,
    pub max_conv: f32,
    pub q_seed: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct CandidateSpan {
    pub start: usize,
    pub end: usize,
    pub unit_idx: Option<usize>,
}

#[derive(Clone)]
pub struct ScorerCache {
    pub hidden: Vec<f32>,
    pub logit: f32,
}

#[inline]
pub fn smooth_relu(r: f32) -> f32 {
    0.5 * (r + (r * r + 1e-4).sqrt())
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
pub fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut num = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        num += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let den = (na.max(0.0) * nb.max(0.0)).sqrt();
    if den <= 1e-8 {
        0.0
    } else {
        (num / den).clamp(-1.0, 1.0)
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mut mx = logits[0];
    for &v in &logits[1..] {
        if v > mx {
            mx = v;
        }
    }
    let mut out = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = (v - mx).clamp(-40.0, 40.0).exp();
        out[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for v in &mut out {
        *v *= inv;
    }
    out
}

pub fn gru_forward(model: &PhisharpModel, p: &Perception) -> GruCache {
    let t = p.len;
    let v = p.vocab_size;
    let mut h0 = vec![0.0f32; t * D_H];
    for i in 0..t {
        let x = &p.features[i * IN_DIM..(i + 1) * IN_DIM];
        let h_out = &mut h0[i * D_H..(i + 1) * D_H];
        for o in 0..D_H {
            let w_row = &model.w_in[o * IN_DIM..(o + 1) * IN_DIM];
            h_out[o] = (dot(w_row, x) + model.b_in[o]).tanh();
        }
    }
    let mut states = Vec::with_capacity(N_ITER + 1);
    states.push(h0);
    let mut steps = Vec::with_capacity(N_ITER);
    let mut eq_mean = vec![0.0f32; v * D_H];
    let mut cat_h = vec![0.0f32; GRU_CAT_DIM];
    let mut z = vec![0.0f32; D_H];
    for l in 0..N_ITER {
        let h_prev = &states[l];
        eq_mean.fill(0.0);
        for i in 0..t {
            let c = p.classes[i];
            let src = &h_prev[i * D_H..(i + 1) * D_H];
            let dst = &mut eq_mean[c * D_H..(c + 1) * D_H];
            for d in 0..D_H {
                dst[d] += src[d];
            }
        }
        for c in 0..v {
            let inv = 1.0 / (p.class_counts[c].max(1) as f32);
            let dst = &mut eq_mean[c * D_H..(c + 1) * D_H];
            for d in 0..D_H {
                dst[d] *= inv;
            }
        }
        let mut h_next = vec![0.0f32; t * D_H];
        let mut cat_u_all = vec![0.0f32; t * GRU_CAT_DIM];
        let mut u_all = vec![0.0f32; t * D_H];
        let mut r_all = vec![0.0f32; t * D_H];
        let mut htilde_all = vec![0.0f32; t * D_H];
        let mut ln_all = Vec::with_capacity(t);
        for i in 0..t {
            let c = p.classes[i];
            let h_cur = &h_prev[i * D_H..(i + 1) * D_H];
            let h_eq = &eq_mean[c * D_H..(c + 1) * D_H];
            let cu = &mut cat_u_all[i * GRU_CAT_DIM..(i + 1) * GRU_CAT_DIM];
            for d in 0..D_H {
                let hf = if i + 1 < t {
                    h_prev[(i + 1) * D_H + d]
                } else {
                    0.0
                };
                let hb = if i > 0 {
                    h_prev[(i - 1) * D_H + d]
                } else {
                    0.0
                };
                let hc = h_cur[d];
                let he = h_eq[d];
                cu[d] = hc;
                cu[D_H + d] = hf;
                cu[2 * D_H + d] = hb;
                cu[3 * D_H + d] = he;
                cu[4 * D_H + d] = hc - he;
                cu[5 * D_H + d] = hc * he;
            }
            let u_row = &mut u_all[i * D_H..(i + 1) * D_H];
            let r_row = &mut r_all[i * D_H..(i + 1) * D_H];
            for o in 0..D_H {
                let wu = &model.w_u[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                let wr = &model.w_r[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                u_row[o] = sigmoid(dot(wu, cu) + model.b_u[o]);
                r_row[o] = sigmoid(dot(wr, cu) + model.b_r[o]);
            }
            for d in 0..D_H {
                cat_h[d] = r_row[d] * h_cur[d];
            }
            cat_h[D_H..GRU_CAT_DIM].copy_from_slice(&cu[D_H..GRU_CAT_DIM]);
            let ht_row = &mut htilde_all[i * D_H..(i + 1) * D_H];
            for o in 0..D_H {
                let wh = &model.w_h[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                let ht = (dot(wh, &cat_h) + model.b_h[o]).tanh();
                ht_row[o] = ht;
                z[o] = (1.0 - u_row[o]) * h_cur[o] + u_row[o] * ht;
            }
            let lc = layer_norm_forward(
                &z,
                &model.ln_gamma,
                &model.ln_beta,
                &mut h_next[i * D_H..(i + 1) * D_H],
            );
            ln_all.push(lc);
        }
        states.push(h_next);
        steps.push(GruStepCache {
            cat_u: cat_u_all,
            u: u_all,
            r: r_all,
            htilde: htilde_all,
            ln: ln_all,
        });
    }
    GruCache { states, steps }
}

pub fn dense_wm_forward(model: &PhisharpModel, p: &Perception, h: &[f32]) -> DenseWmCache {
    let t = p.len;
    let mut e_mat = vec![0.0f32; t * t];
    for i in 0..t {
        let ci = p.classes[i];
        let row = &mut e_mat[i * t..(i + 1) * t];
        for j in 0..t {
            if ci == p.classes[j] {
                row[j] = 1.0;
            }
        }
    }
    let mut b_hist = Vec::with_capacity(N_BM + 1);
    b_hist.push(e_mat.clone());
    let w = &model.bm_w;
    for k in 0..N_BM {
        let prev = &b_hist[k];
        let mut next = vec![0.0f32; t * t];
        for i in 0..t {
            for j in 0..t {
                let idx = i * t + j;
                let e = e_mat[idx];
                let b = prev[idx];
                let bf = if i + 1 < t && j + 1 < t {
                    prev[(i + 1) * t + (j + 1)]
                } else {
                    0.0
                };
                let bb = if i > 0 && j > 0 {
                    prev[(i - 1) * t + (j - 1)]
                } else {
                    0.0
                };
                let pre = w[0] * e
                    + w[1] * b
                    + w[2] * bf
                    + w[3] * bb
                    + w[4] * (e * bf)
                    + w[5] * (e * bb)
                    + w[6] * (b * (1.0 - bf))
                    + w[7];
                next[idx] = sigmoid(pre);
            }
        }
        b_hist.push(next);
    }
    let mut q_proj = vec![0.0f32; t * D_ATT];
    let mut k_proj = vec![0.0f32; t * D_ATT];
    for i in 0..t {
        let hi = &h[i * D_H..(i + 1) * D_H];
        let qi = &mut q_proj[i * D_ATT..(i + 1) * D_ATT];
        let ki = &mut k_proj[i * D_ATT..(i + 1) * D_ATT];
        for a in 0..D_ATT {
            qi[a] = dot(&model.w_q[a * D_H..(a + 1) * D_H], hi);
            ki[a] = dot(&model.w_k[a * D_H..(a + 1) * D_H], hi);
        }
    }
    let inv_sqrt = 1.0 / (D_ATT as f32).sqrt();
    let gamma = model.att_scale[0];
    let delta = model.att_scale[1];
    let lam = sigmoid(model.lambda_b[0]);
    let b_final = &b_hist[N_BM];
    let mut r_mat = vec![0.0f32; t * t];
    let mut m_mat = vec![0.0f32; t * t];
    for i in 0..t {
        let qi = &q_proj[i * D_ATT..(i + 1) * D_ATT];
        for j in 0..t {
            let kj = &k_proj[j * D_ATT..(j + 1) * D_ATT];
            let s = dot(qi, kj) * inv_sqrt;
            let r = sigmoid(gamma * s + delta);
            let idx = i * t + j;
            r_mat[idx] = r;
            m_mat[idx] = lam * b_final[idx] + (1.0 - lam) * r;
        }
    }
    DenseWmCache {
        t,
        e_mat,
        b_hist,
        q_proj,
        k_proj,
        r_mat,
        m_mat,
    }
}

pub fn boundary_forward(model: &PhisharpModel, p: &Perception, h: &[f32]) -> BoundaryCache {
    let t = p.len;
    let mut feats = vec![0.0f32; t * BND_DIM];
    let mut probs = vec![0.0f32; t];
    for i in 0..t {
        let f = &mut feats[i * BND_DIM..(i + 1) * BND_DIM];
        let hi = &h[i * D_H..(i + 1) * D_H];
        f[..D_H].copy_from_slice(hi);
        for d in 0..D_H {
            let dl = if i > 0 {
                (hi[d] - h[(i - 1) * D_H + d]).abs()
            } else {
                0.0
            };
            let dr = if i + 1 < t {
                (h[(i + 1) * D_H + d] - hi[d]).abs()
            } else {
                0.0
            };
            f[D_H + d] = match (i > 0, i + 1 < t) {
                (true, true) => 0.5 * (dl + dr),
                (true, false) => dl,
                (false, true) => dr,
                (false, false) => 0.0,
            };
        }
        let pf = &p.features[i * IN_DIM..(i + 1) * IN_DIM];
        f[2 * D_H] = pf[2];
        f[2 * D_H + 1] = pf[13];
        f[2 * D_H + 2] = pf[14];
        f[2 * D_H + 3] = 0.5 * (pf[7] + pf[8]);
        f[2 * D_H + 4] = 0.5 * (pf[3] + pf[4]);
        probs[i] = sigmoid(dot(&model.w_bnd, f) + model.b_bnd[0]);
    }
    BoundaryCache { feats, probs }
}

pub fn compute_exact_primitivity(p: &Perception, s: usize, e: usize) -> f32 {
    let l = e.saturating_sub(s);
    if l <= 1 {
        return 1.0;
    }
    for d in 1..=(l / 2) {
        if l % d != 0 {
            continue;
        }
        let mut all_eq = true;
        for r in 0..l {
            if p.classes[s + r] != p.classes[s + (r + d) % l] {
                all_eq = false;
                break;
            }
        }
        if all_eq {
            return 0.0;
        }
    }
    1.0
}

pub fn compute_internal_irreducibility(p: &Perception, s: usize, e: usize) -> f32 {
    let l = e.saturating_sub(s);
    if l <= 1 {
        return 1.0;
    }
    let max_d = l.min(256);
    let mut best_red = 0.0f32;
    let lf = l as f32;
    if l <= 192 {
        for d in 1..max_d {
            let mut m = 0usize;
            for r in 0..l {
                let r1 = (r + 1) % l;
                let rd = (r + d) % l;
                let rd1 = (r + d + 1) % l;
                if p.classes[s + r] == p.classes[s + rd]
                    && p.classes[s + r1] == p.classes[s + rd1]
                {
                    m += 1;
                }
            }
            let red = (m as f32) / lf;
            if red > best_red {
                best_red = red;
                if best_red >= 0.9999 {
                    return 0.0;
                }
            }
        }
    } else {
        let c0 = p.classes[s];
        let mut tested = 0usize;
        for d in 1..l {
            if p.classes[s + d] != c0 {
                continue;
            }
            tested += 1;
            let mut m = 0usize;
            for r in 0..l {
                let r1 = (r + 1) % l;
                let rd = (r + d) % l;
                let rd1 = (r + d + 1) % l;
                if p.classes[s + r] == p.classes[s + rd]
                    && p.classes[s + r1] == p.classes[s + rd1]
                {
                    m += 1;
                }
            }
            let red = (m as f32) / lf;
            if red > best_red {
                best_red = red;
                if best_red >= 0.9999 {
                    return 0.0;
                }
            }
            if tested >= 64 {
                break;
            }
        }
    }
    (1.0 - best_red).clamp(0.0, 1.0)
}

pub fn evaluate_generative_mold(
    model: &PhisharpModel,
    p: &Perception,
    h_states: &[f32],
    h_start: usize,
    h_end: usize,
    track_for_grad: bool,
) -> MoldEval {
    let t = p.len;
    let l = h_end.saturating_sub(h_start);
    let i_irr = compute_internal_irreducibility(p, h_start, h_end);
    let exact_prim = compute_exact_primitivity(p, h_start, h_end);
    if t == 0 || l == 0 {
        return MoldEval {
            c_ext_n: 0.0,
            c_tot: 0.0,
            f_rel: 0.0,
            f_state: 0.0,
            i_irr: 0.0,
            exact_prim: 0.0,
            is_whole: 0.0,
            p_hist: Vec::new(),
            row_sum: Vec::new(),
            row_max_idx: Vec::new(),
            row_max_val: Vec::new(),
            h_start,
            h_end,
            dense_tracked: false,
        };
    }
    if h_start == 0 && h_end == t {
        return MoldEval {
            c_ext_n: 0.0,
            c_tot: 1.0,
            f_rel: 1.0,
            f_state: 1.0,
            i_irr,
            exact_prim,
            is_whole: 1.0,
            p_hist: Vec::new(),
            row_sum: Vec::new(),
            row_max_idx: Vec::new(),
            row_max_val: Vec::new(),
            h_start,
            h_end,
            dense_tracked: false,
        };
    }
    let ext_denom = t.saturating_sub(l).max(1) as f32;
    let tf = t as f32;
    if t.saturating_mul(l) <= 65_536 {
        let mut p_cur = vec![0.0f32; t * l];
        for i in 0..t {
            let ci = p.classes[i];
            let row = &mut p_cur[i * l..(i + 1) * l];
            for r in 0..l {
                if ci == p.classes[h_start + r] {
                    row[r] = 1.0;
                }
            }
        }
        let mut p_hist = if track_for_grad {
            let mut v = Vec::with_capacity(N_MOLD + 1);
            v.push(p_cur.clone());
            v
        } else {
            Vec::new()
        };
        let mw = &model.mold_p_w;
        let mut p_next = vec![0.0f32; t * l];
        for _step in 0..N_MOLD {
            p_next.fill(0.0);
            for i in 0..t {
                let ci = p.classes[i];
                for r in 0..l {
                    if ci != p.classes[h_start + r] {
                        continue;
                    }
                    let sv = p_cur[i * l + r];
                    let fv = if i + 1 < t {
                        p_cur[(i + 1) * l + ((r + 1) % l)]
                    } else if i > 0 {
                        p_cur[(i - 1) * l + ((r + l - 1) % l)]
                    } else {
                        sv
                    };
                    let bv = if i > 0 {
                        p_cur[(i - 1) * l + ((r + l - 1) % l)]
                    } else if i + 1 < t {
                        p_cur[(i + 1) * l + ((r + 1) % l)]
                    } else {
                        sv
                    };
                    p_next[i * l + r] = sigmoid(mw[0] * sv + mw[1] * fv + mw[2] * bv + mw[3]);
                }
            }
            std::mem::swap(&mut p_cur, &mut p_next);
            if track_for_grad {
                p_hist.push(p_cur.clone());
            }
        }
        let mut row_max_idx = vec![0usize; t];
        let mut row_max_val = vec![0.0f32; t];
        let mut row_sum = vec![0.0f32; t];
        let mut c_ext_sum = 0.0f32;
        let mut c_tot_sum = 0.0f32;
        for i in 0..t {
            let row = &p_cur[i * l..(i + 1) * l];
            let mut mx = 0.0f32;
            let mut mi = 0usize;
            let mut sm = 0.0f32;
            for (r, &val) in row.iter().enumerate() {
                sm += val;
                if val > mx {
                    mx = val;
                    mi = r;
                }
            }
            row_max_idx[i] = mi;
            row_max_val[i] = mx;
            row_sum[i] = sm;
            c_tot_sum += mx;
            if i < h_start || i >= h_end {
                c_ext_sum += mx;
            }
        }
        let c_ext_n = (c_ext_sum / ext_denom).clamp(0.0, 1.0);
        let c_tot = (c_tot_sum / tf).clamp(0.0, 1.0);
        let mut local_map = [usize::MAX; 256];
        let mut loc_classes = vec![0usize; l];
        let mut vh = 0usize;
        for r in 0..l {
            let c = p.classes[h_start + r];
            let lc = if local_map[c] == usize::MAX {
                let id = vh;
                local_map[c] = id;
                vh += 1;
                id
            } else {
                local_map[c]
            };
            loc_classes[r] = lc;
        }
        let mut z_proj = vec![0.0f32; t * vh];
        for i in 0..t {
            let sm = row_sum[i];
            if sm <= 1e-6 {
                continue;
            }
            let scale = row_max_val[i] / sm;
            let p_row = &p_cur[i * l..(i + 1) * l];
            let z_row = &mut z_proj[i * vh..(i + 1) * vh];
            for r in 0..l {
                z_row[loc_classes[r]] += p_row[r] * scale;
            }
        }
        let f_rel = if t <= 160 {
            let mut err = 0.0f32;
            for i in 0..t {
                let ci = p.classes[i];
                let zi = &z_proj[i * vh..(i + 1) * vh];
                for j in 0..t {
                    let e_true = if ci == p.classes[j] { 1.0 } else { 0.0 };
                    let e_hat = dot(zi, &z_proj[j * vh..(j + 1) * vh]);
                    err += (e_hat - e_true).abs();
                }
            }
            (1.0 - err / ((t * t) as f32)).clamp(0.0, 1.0)
        } else {
            let n_samp = 1024usize;
            let mut err = 0.0f32;
            for k in 0..n_samp {
                let i = (k.wrapping_mul(131)) % t;
                let j = (k.wrapping_mul(257).wrapping_add(17)) % t;
                let e_true = if p.classes[i] == p.classes[j] { 1.0 } else { 0.0 };
                let e_hat = dot(&z_proj[i * vh..(i + 1) * vh], &z_proj[j * vh..(j + 1) * vh]);
                err += (e_hat - e_true).abs();
            }
            (1.0 - err / (n_samp as f32)).clamp(0.0, 1.0)
        };
        let mut h_hat = vec![0.0f32; D_H];
        let mut state_sum = 0.0f32;
        for i in 0..t {
            let sm = row_sum[i];
            if sm <= 1e-6 {
                continue;
            }
            h_hat.fill(0.0);
            let inv = 1.0 / sm;
            let p_row = &p_cur[i * l..(i + 1) * l];
            for r in 0..l {
                let w = p_row[r] * inv;
                if w <= 1e-6 {
                    continue;
                }
                let src = &h_states[(h_start + r) * D_H..(h_start + r + 1) * D_H];
                for d in 0..D_H {
                    h_hat[d] += w * src[d];
                }
            }
            let cs = cosine_sim(&h_hat, &h_states[i * D_H..(i + 1) * D_H]).max(0.0);
            state_sum += row_max_val[i] * cs;
        }
        let f_state = (state_sum / tf).clamp(0.0, 1.0);
        MoldEval {
            c_ext_n,
            c_tot,
            f_rel,
            f_state,
            i_irr,
            exact_prim,
            is_whole: 0.0,
            p_hist,
            row_sum: if track_for_grad { row_sum } else { Vec::new() },
            row_max_idx,
            row_max_val,
            h_start,
            h_end,
            dense_tracked: track_for_grad,
        }
    } else {
        let mw = &model.mold_p_w;
        let full_w = sigmoid(mw[0] + mw[1] + mw[2] + mw[3]);
        let half_w = 0.5 * (sigmoid(mw[0] + mw[1] + mw[3]) + sigmoid(mw[0] + mw[2] + mw[3]));
        let mut explained = vec![0.0f32; t];
        let mut phase = vec![usize::MAX; t];
        for r in 0..l {
            explained[h_start + r] = full_w;
            phase[h_start + r] = r;
        }
        let anchor_c = p.classes[h_start];
        let mut pos_i = 0usize;
        for &start_cand in &p.class_positions[anchor_c] {
            if start_cand < pos_i {
                continue;
            }
            if start_cand >= h_start && start_cand < h_end {
                pos_i = h_end;
                continue;
            }
            let mut k = 0usize;
            while k < l
                && start_cand + k < t
                && p.classes[start_cand + k] == p.classes[h_start + k]
            {
                k += 1;
            }
            let complete = k == l || start_cand + k == t;
            if complete || k * 2 >= l {
                for r in 0..k {
                    let idx = start_cand + r;
                    let w = if (r > 0 && r + 1 < k) || complete {
                        full_w
                    } else {
                        half_w
                    };
                    if w > explained[idx] {
                        explained[idx] = w;
                        phase[idx] = r;
                    }
                }
                pos_i = start_cand + if complete { k.max(1) } else { 1 };
            }
        }
        let mut c_ext_sum = 0.0f32;
        let mut c_tot_sum = 0.0f32;
        let mut state_sum = 0.0f32;
        for i in 0..t {
            let ex = explained[i];
            c_tot_sum += ex;
            if i < h_start || i >= h_end {
                c_ext_sum += ex;
            }
            if phase[i] != usize::MAX {
                let hr = &h_states[(h_start + phase[i]) * D_H..(h_start + phase[i] + 1) * D_H];
                let hi = &h_states[i * D_H..(i + 1) * D_H];
                state_sum += ex * cosine_sim(hr, hi).max(0.0);
            }
        }
        let n_samp = 1024usize;
        let mut err = 0.0f32;
        for k in 0..n_samp {
            let i = (k.wrapping_mul(131)) % t;
            let j = (k.wrapping_mul(257).wrapping_add(17)) % t;
            let e_true = if p.classes[i] == p.classes[j] { 1.0 } else { 0.0 };
            let e_hat = if phase[i] != usize::MAX && phase[j] != usize::MAX {
                if p.classes[h_start + phase[i]] == p.classes[h_start + phase[j]] {
                    explained[i] * explained[j]
                } else {
                    0.0
                }
            } else {
                0.0
            };
            err += (e_hat - e_true).abs();
        }
        MoldEval {
            c_ext_n: (c_ext_sum / ext_denom).clamp(0.0, 1.0),
            c_tot: (c_tot_sum / tf).clamp(0.0, 1.0),
            f_rel: (1.0 - err / (n_samp as f32)).clamp(0.0, 1.0),
            f_state: (state_sum / tf).clamp(0.0, 1.0),
            i_irr,
            exact_prim,
            is_whole: 0.0,
            p_hist: Vec::new(),
            row_sum: Vec::new(),
            row_max_idx: Vec::new(),
            row_max_val: Vec::new(),
            h_start,
            h_end,
            dense_tracked: false,
        }
    }
}

pub fn compute_lag_resonance(p: &Perception, wm: Option<&DenseWmCache>) -> Vec<(usize, f32)> {
    let t = p.len;
    if t <= 1 {
        return Vec::new();
    }
    let half = t / 2;
    let mut scores = Vec::new();
    if let Some(w) = wm {
        for d in 1..=half {
            let n = t - d;
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += w.m_mat[i * t + (i + d)];
            }
            scores.push((d, sum / (n as f32)));
        }
    } else {
        let dense_cap = half.min(256);
        let mut seen = HashSet::new();
        for d in 1..=dense_cap {
            let n = t - d;
            let mut eq = 0usize;
            for i in 0..n {
                if p.classes[i] == p.classes[i + d] {
                    eq += 1;
                }
            }
            scores.push((d, (eq as f32) / (n as f32)));
            seen.insert(d);
        }
        let c0 = p.classes[0];
        for &pos in &p.class_positions[c0] {
            if pos > dense_cap && pos <= half && seen.insert(pos) {
                let n = t - pos;
                let mut eq = 0usize;
                let step = (n / 512).max(1);
                let mut cnt = 0usize;
                let mut i = 0usize;
                while i < n {
                    if p.classes[i] == p.classes[i + pos] {
                        eq += 1;
                    }
                    cnt += 1;
                    i += step;
                }
                scores.push((pos, (eq as f32) / (cnt.max(1) as f32)));
            }
        }
    }
    scores
}

pub fn propose_generative_candidates(
    p: &Perception,
    wm: Option<&DenseWmCache>,
    max_lags: usize,
) -> (Vec<CandidateSpan>, f32) {
    let t = p.len;
    if t <= 1 {
        return (
            vec![CandidateSpan {
                start: 0,
                end: t,
                unit_idx: None,
            }],
            0.0,
        );
    }
    let lag_scores = compute_lag_resonance(p, wm);
    let mut best_lag_score = 0.0f32;
    for &(_, s) in &lag_scores {
        if s > best_lag_score {
            best_lag_score = s;
        }
    }
    let mut selected_lags = Vec::new();
    let mut ranked = lag_scores.clone();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut chosen = HashSet::new();
    for i in 0..lag_scores.len() {
        let (d, s) = lag_scores[i];
        if s < 0.25 {
            continue;
        }
        let left_ok = i == 0 || s >= lag_scores[i - 1].1;
        let right_ok = i + 1 == lag_scores.len() || s >= lag_scores[i + 1].1;
        if left_ok && right_ok && chosen.insert(d) {
            selected_lags.push(d);
        }
        if selected_lags.len() >= max_lags / 2 {
            break;
        }
    }
    for (d, s) in ranked {
        if s < 0.22 && !selected_lags.is_empty() {
            break;
        }
        if chosen.insert(d) {
            selected_lags.push(d);
        }
        if selected_lags.len() >= max_lags {
            break;
        }
    }
    let mut seen_spans = HashSet::new();
    let mut cands = Vec::new();
    for d in selected_lags {
        if d < t && seen_spans.insert((0, d)) {
            cands.push(CandidateSpan {
                start: 0,
                end: d,
                unit_idx: None,
            });
        }
        if 2 * d <= t {
            let mut best_a = 0usize;
            let mut best_m = 0usize;
            let limit = (t - 2 * d).min(64);
            for a in 0..=limit {
                let mut m = 0usize;
                for r in 0..d {
                    if p.classes[a + r] == p.classes[a + d + r] {
                        m += 1;
                    }
                }
                if m > best_m {
                    best_m = m;
                    best_a = a;
                    if best_m == d {
                        break;
                    }
                }
            }
            if best_m > 0 && seen_spans.insert((best_a, best_a + d)) {
                cands.push(CandidateSpan {
                    start: best_a,
                    end: best_a + d,
                    unit_idx: None,
                });
            }
        }
    }
    if seen_spans.insert((0, t)) {
        cands.push(CandidateSpan {
            start: 0,
            end: t,
            unit_idx: None,
        });
    }
    (cands, best_lag_score)
}

pub fn extract_structural_features(
    _p: &Perception,
    h_states: &[f32],
    spans: &[(usize, usize)],
    loc: &[usize],
) -> [f32; STRUCT_DIM] {
    let mut out = [0.0f32; STRUCT_DIM];
    let ul = loc.len();
    if ul == 0 || spans.len() != ul {
        return out;
    }
    let ul_f = ul as f32;
    let lv = loc.iter().copied().max().unwrap_or(0) + 1;
    let mut counts = vec![0usize; lv];
    for &id in loc {
        counts[id] += 1;
    }

    let mut self_rep = 0usize;
    let mut in_run = 0usize;
    for i in 0..ul {
        let eq_l = i > 0 && loc[i] == loc[i - 1];
        let eq_r = i + 1 < ul && loc[i] == loc[i + 1];
        if eq_r {
            self_rep += 1;
        }
        if eq_l || eq_r {
            in_run += 1;
        }
    }
    let denom_adj = ul.saturating_sub(1).max(1) as f32;
    out[0] = (self_rep as f32) / denom_adj;
    out[15] = if ul > 1 { (in_run as f32) / ul_f } else { 0.0 };

    let mut off_eq = 0.0f32;
    let mut sum_p2 = 0.0f32;
    let mut pair_twice = 0usize;
    for &cnt in &counts {
        let cf = cnt as f32;
        off_eq += cf * (cf - 1.0);
        let pr = cf / ul_f;
        sum_p2 += pr * pr;
        if cnt == 2 {
            pair_twice += 1;
        }
    }
    out[1] = if ul > 1 {
        off_eq / (ul_f * (ul_f - 1.0))
    } else {
        0.0
    };
    out[2] = (lv as f32) / ul_f;
    out[3] = (1.0 - sum_p2).clamp(0.0, 1.0);

    let mut max_p = 0.0f32;
    let d_cap = (ul / 2).min(16);
    for d in 1..=d_cap {
        let n = ul - d;
        if n == 0 {
            continue;
        }
        let mut m = 0usize;
        for r in 0..n {
            if loc[r] == loc[r + d] {
                m += 1;
            }
        }
        let c = (m as f32) / (n as f32);
        if c > max_p {
            max_p = c;
        }
    }
    out[4] = max_p;

    let mut fwd_map: Vec<HashMap<usize, usize>> = vec![HashMap::new(); lv];
    let mut bwd_map: Vec<HashMap<usize, usize>> = vec![HashMap::new(); lv];
    let mut out_tot = vec![0usize; lv];
    let mut in_tot = vec![0usize; lv];
    for i in 0..ul.saturating_sub(1) {
        let a = loc[i];
        let b = loc[i + 1];
        *fwd_map[a].entry(b).or_insert(0) += 1;
        *bwd_map[b].entry(a).or_insert(0) += 1;
        out_tot[a] += 1;
        in_tot[b] += 1;
    }
    let mut rep_classes_fwd = 0usize;
    let mut rep_branch_fwd = 0usize;
    let mut rep_classes_bwd = 0usize;
    let mut rep_branch_bwd = 0usize;
    let mut ent_fwd_sum = 0.0f32;
    let mut ent_bwd_sum = 0.0f32;
    let log_lv = if lv > 1 { (lv as f32).ln() } else { 1.0 };
    for v in 0..lv {
        let ot = out_tot[v];
        if ot >= 2 {
            rep_classes_fwd += 1;
            if fwd_map[v].len() >= 2 {
                rep_branch_fwd += 1;
            }
        }
        if ot > 0 {
            let mut ent = 0.0f32;
            let otf = ot as f32;
            for &cnt in fwd_map[v].values() {
                let pr = (cnt as f32) / otf;
                ent -= pr * pr.max(1e-12).ln();
            }
            ent_fwd_sum += otf * (if lv > 1 { ent / log_lv } else { 0.0 });
        }
        let it = in_tot[v];
        if it >= 2 {
            rep_classes_bwd += 1;
            if bwd_map[v].len() >= 2 {
                rep_branch_bwd += 1;
            }
        }
        if it > 0 {
            let mut ent = 0.0f32;
            let itf = it as f32;
            for &cnt in bwd_map[v].values() {
                let pr = (cnt as f32) / itf;
                ent -= pr * pr.max(1e-12).ln();
            }
            ent_bwd_sum += itf * (if lv > 1 { ent / log_lv } else { 0.0 });
        }
    }
    out[5] = if rep_classes_fwd > 0 {
        (rep_branch_fwd as f32) / (rep_classes_fwd as f32)
    } else {
        0.0
    };
    out[6] = if rep_classes_bwd > 0 {
        (rep_branch_bwd as f32) / (rep_classes_bwd as f32)
    } else {
        0.0
    };
    out[7] = (ent_fwd_sum / denom_adj).clamp(0.0, 1.0);
    out[8] = (ent_bwd_sum / denom_adj).clamp(0.0, 1.0);

    let mut def_fwd_sum = 0.0f32;
    let mut def_bwd_sum = 0.0f32;
    for i in 0..ul {
        let v = loc[i];
        if i + 1 < ul && out_tot[v] > 1 {
            let nxt = loc[i + 1];
            let agree = (*fwd_map[v].get(&nxt).unwrap_or(&1) - 1) as f32;
            def_fwd_sum += 1.0 - agree / ((out_tot[v] - 1) as f32);
        }
        if i > 0 && in_tot[v] > 1 {
            let prv = loc[i - 1];
            let agree = (*bwd_map[v].get(&prv).unwrap_or(&1) - 1) as f32;
            def_bwd_sum += 1.0 - agree / ((in_tot[v] - 1) as f32);
        }
    }
    out[9] = (def_fwd_sum / denom_adj).clamp(0.0, 1.0);
    out[10] = (def_bwd_sum / denom_adj).clamp(0.0, 1.0);

    if ul > 1 {
        let half = ul / 2;
        let mut pal = 0usize;
        for r in 0..half {
            if loc[r] == loc[ul - 1 - r] {
                pal += 1;
            }
        }
        out[11] = (pal as f32) / (half.max(1) as f32);
    }

    if ul >= 2 {
        let mut bg_cnt: HashMap<u32, usize> = HashMap::new();
        let mut bg_next: HashMap<u32, HashSet<usize>> = HashMap::new();
        for i in 0..(ul - 1) {
            let key = ((loc[i] as u32) << 16) | (loc[i + 1] as u32);
            *bg_cnt.entry(key).or_insert(0) += 1;
            if i + 2 < ul {
                bg_next.entry(key).or_default().insert(loc[i + 2]);
            }
        }
        let mut rep_bg_pos = 0usize;
        let mut rep_bg_keys = 0usize;
        let mut fork_bg_keys = 0usize;
        for (&k, &cnt) in &bg_cnt {
            if cnt >= 2 {
                rep_bg_pos += cnt;
                rep_bg_keys += 1;
                if let Some(nxts) = bg_next.get(&k) {
                    if nxts.len() >= 2 {
                        fork_bg_keys += 1;
                    }
                }
            }
        }
        out[12] = (rep_bg_pos as f32) / ((ul - 1) as f32);
        out[13] = if rep_bg_keys > 0 {
            (fork_bg_keys as f32) / (rep_bg_keys as f32)
        } else {
            0.0
        };
    }

    if pair_twice > 0 && lv > 0 {
        let mut first_pos = vec![usize::MAX; lv];
        let mut non_triv = 0usize;
        for i in 0..ul {
            let v = loc[i];
            if counts[v] == 2 {
                if first_pos[v] == usize::MAX {
                    first_pos[v] = i;
                } else if i - first_pos[v] >= 2 {
                    non_triv += 1;
                }
            }
        }
        out[14] = (non_triv as f32) / (lv as f32);
    }
    out[16] = out[9] - out[10];

    let mut tok_h = vec![0.0f32; ul * D_H];
    for (k, &(s, e)) in spans.iter().enumerate() {
        let inv = 1.0 / (e.saturating_sub(s).max(1) as f32);
        let dst = &mut tok_h[k * D_H..(k + 1) * D_H];
        for pos in s..e {
            let src = &h_states[pos * D_H..(pos + 1) * D_H];
            for d in 0..D_H {
                dst[d] += src[d] * inv;
            }
        }
    }

    let mut h_mean = [0.0f32; D_H];
    for k in 0..ul {
        let hk = &tok_h[k * D_H..(k + 1) * D_H];
        for d in 0..D_H {
            h_mean[d] += hk[d];
        }
    }
    let inv_ul = 1.0 / ul_f;
    for d in 0..D_H {
        h_mean[d] *= inv_ul;
    }
    let inv_norm = 1.0 / (2.0 * (D_H as f32).sqrt());
    let mut disp_sum = 0.0f32;
    for k in 0..ul {
        let hk = &tok_h[k * D_H..(k + 1) * D_H];
        let mut sq = 0.0f32;
        for d in 0..D_H {
            let diff = hk[d] - h_mean[d];
            sq += diff * diff;
        }
        disp_sum += (sq + 1e-8).sqrt() * inv_norm;
    }
    out[17] = (disp_sum * inv_ul).clamp(0.0, 2.0);

    if ul > 1 {
        let mut jump_sum = 0.0f32;
        for k in 0..(ul - 1) {
            let h0 = &tok_h[k * D_H..(k + 1) * D_H];
            let h1 = &tok_h[(k + 1) * D_H..(k + 2) * D_H];
            let mut sq = 0.0f32;
            for d in 0..D_H {
                let diff = h1[d] - h0[d];
                sq += diff * diff;
            }
            jump_sum += (sq + 1e-8).sqrt() * inv_norm;
        }
        out[18] = (jump_sum / ((ul - 1) as f32)).clamp(0.0, 2.0);
    }

    let mut loc_eq_mean = vec![0.0f32; lv * D_H];
    for k in 0..ul {
        let v = loc[k];
        let hk = &tok_h[k * D_H..(k + 1) * D_H];
        let dst = &mut loc_eq_mean[v * D_H..(v + 1) * D_H];
        for d in 0..D_H {
            dst[d] += hk[d];
        }
    }
    for v in 0..lv {
        let inv = 1.0 / (counts[v].max(1) as f32);
        let dst = &mut loc_eq_mean[v * D_H..(v + 1) * D_H];
        for d in 0..D_H {
            dst[d] *= inv;
        }
    }
    let mut split_sum = 0.0f32;
    for k in 0..ul {
        let v = loc[k];
        let hk = &tok_h[k * D_H..(k + 1) * D_H];
        let em = &loc_eq_mean[v * D_H..(v + 1) * D_H];
        let mut sq = 0.0f32;
        for d in 0..D_H {
            let diff = hk[d] - em[d];
            sq += diff * diff;
        }
        split_sum += (sq + 1e-8).sqrt() * inv_norm;
    }
    out[19] = (split_sum * inv_ul).clamp(0.0, 2.0);
    out
}

pub fn encode_structural_mold(model: &PhisharpModel, raw: &[f32; STRUCT_DIM]) -> StructEncCache {
    let mut z = vec![0.0f32; D_S];
    for i in 0..D_S {
        z[i] = (dot(&model.w_s[i * STRUCT_DIM..(i + 1) * STRUCT_DIM], raw) + model.b_s[i]).tanh();
    }
    let mut cause = vec![0.0f32; D_S];
    let mut eff = vec![0.0f32; D_S];
    for i in 0..D_S {
        cause[i] = (dot(&model.w_cause[i * D_S..(i + 1) * D_S], &z) + model.b_cause[i]).tanh();
        eff[i] = (dot(&model.w_eff[i * D_S..(i + 1) * D_S], &z) + model.b_eff[i]).tanh();
    }
    StructEncCache {
        raw: raw.to_vec(),
        z,
        cause,
        eff,
    }
}

pub fn build_diffusion_graph(span_motifs: &[SpanMotifs]) -> DiffusionGraph {
    let n = span_motifs.len();
    if n <= 1 {
        return DiffusionGraph {
            n_units: n,
            cols: vec![Vec::new(); n],
            col_sums_1: vec![0.0; n],
            w1_cols: vec![Vec::new(); n],
            col_sums_s: vec![0.0; n],
            ws_cols: vec![Vec::new(); n],
        };
    }
    let mut inv_idx: HashMap<u64, Vec<(usize, f32, f32)>> = HashMap::new();
    for (u, sm) in span_motifs.iter().enumerate() {
        for (&mk, &tf) in &sm.weights {
            let htf = *sm.head_weights.get(&mk).unwrap_or(&0.0);
            let tf_sub = (1.0 + tf.max(0.0)).ln();
            let htf_sub = if htf > 0.0 { (1.0 + htf).ln() } else { 0.0 };
            inv_idx.entry(mk).or_default().push((u, tf_sub, htf_sub));
        }
    }
    let nf = n as f32;
    let mut unit_norm = vec![0.0f32; n];
    let mut sym_maps: Vec<HashMap<usize, f32>> = vec![HashMap::new(); n];
    let mut head_maps: Vec<HashMap<usize, f32>> = vec![HashMap::new(); n];
    for postings in inv_idx.values() {
        let df = postings.len();
        if df == 0 || df >= n || df > 160 {
            continue;
        }
        if n >= 8 && df * 4 > n * 3 {
            continue;
        }
        let idf = ((nf + 1.0) / ((df as f32) + 1.0)).ln().max(0.0);
        if idf <= 1e-6 {
            continue;
        }
        let idf2 = idf * idf;
        for &(u, tf, _) in postings {
            unit_norm[u] += tf * tf * idf2;
        }
        if df == 1 {
            continue;
        }
        for i in 0..df {
            let (src, tf_s, _) = postings[i];
            for j in 0..df {
                if i == j {
                    continue;
                }
                let (dst, tf_d, htf_d) = postings[j];
                let ws = tf_s * tf_d * idf2;
                *sym_maps[src].entry(dst).or_insert(0.0) += ws;
                if htf_d > 0.0 {
                    let wh = tf_s * htf_d * idf2;
                    *head_maps[src].entry(dst).or_insert(0.0) += wh;
                }
            }
        }
    }
    let mut cols = vec![Vec::new(); n];
    for src in 0..n {
        let ns = unit_norm[src].max(1e-8).sqrt();
        for (&dst, &ws) in &sym_maps[src] {
            let nd = unit_norm[dst].max(1e-8).sqrt();
            let denom = (ns * nd).max(1e-8);
            let sym_n = ws / denom;
            let head_n = (*head_maps[src].get(&dst).unwrap_or(&0.0)) / denom;
            cols[src].push((dst, sym_n, head_n));
        }
    }
    DiffusionGraph {
        n_units: n,
        cols,
        col_sums_1: vec![0.0; n],
        w1_cols: vec![Vec::new(); n],
        col_sums_s: vec![0.0; n],
        ws_cols: vec![Vec::new(); n],
    }
}

pub fn run_diffusion(
    model: &PhisharpModel,
    mut graph: DiffusionGraph,
    q_seed: &[f32],
) -> DiffusionCache {
    let n = graph.n_units;
    let nf = n as f32;
    let hw = softplus(model.diff_head_w[0]);
    let hs_gate = sigmoid(model.diff_hop_head_w[0]);
    let hs = hw * hs_gate;
    let beta = softplus(model.diff_bg_beta[0]);
    let conv_beta = softplus(model.diff_conv_beta[0]);
    let damp = softplus(model.diff_damp[0]);

    // w1_cols: saut 1 (orienté head) | ws_cols: sauts >= 2 (sémantique quasi-symétrique)
    let mut col_sums_1 = vec![0.0f32; n];
    let mut w1_cols = vec![Vec::new(); n];
    let mut col_sums_s = vec![0.0f32; n];
    let mut ws_cols = vec![Vec::new(); n];
    for src in 0..n {
        let mut s1 = 0.0f32;
        let mut ss = 0.0f32;
        for &(_, sym_n, head_n) in &graph.cols[src] {
            s1 += sym_n + hw * head_n;
            ss += sym_n + hs * head_n;
        }
        col_sums_1[src] = s1;
        col_sums_s[src] = ss;
        if s1 > 1e-8 {
            let inv = 1.0 / s1;
            let mut wc = Vec::with_capacity(graph.cols[src].len());
            for &(dst, sym_n, head_n) in &graph.cols[src] {
                wc.push((dst, (sym_n + hw * head_n) * inv));
            }
            w1_cols[src] = wc;
        }
        if ss > 1e-8 {
            let inv = 1.0 / ss;
            let mut wc = Vec::with_capacity(graph.cols[src].len());
            for &(dst, sym_n, head_n) in &graph.cols[src] {
                wc.push((dst, (sym_n + hs * head_n) * inv));
            }
            ws_cols[src] = wc;
        }
    }
    graph.col_sums_1 = col_sums_1;
    graph.w1_cols = w1_cols;
    graph.col_sums_s = col_sums_s;
    graph.ws_cols = ws_cols;

    let bg_seed = vec![1.0 / (n.max(1) as f32); n];
    let mut q_hist = Vec::with_capacity(N_DIFF + 1);
    let mut bg_hist = Vec::with_capacity(N_DIFF + 1);
    q_hist.push(q_seed.to_vec());
    bg_hist.push(bg_seed);

    // Saut 1 pur via w1_cols
    let mut q1 = vec![0.0f32; n];
    let mut b1_raw = vec![0.0f32; n];
    for src in 0..n {
        let aq = q_hist[0][src];
        let ab = bg_hist[0][src];
        if aq <= 1e-12 && ab <= 1e-12 {
            continue;
        }
        for &(dst, w) in &graph.w1_cols[src] {
            q1[dst] += w * aq;
            b1_raw[dst] += w * ab;
        }
    }
    q_hist.push(q1);
    bg_hist.push(b1_raw);

    // Sauts 2..=N_DIFF via ws_cols
    for step in 1..N_DIFF {
        let eta = sigmoid(model.diff_eta[step - 1]);
        let one_m = 1.0 - eta;
        let prev_q = &q_hist[step];
        let prev_bg = &bg_hist[step];
        let mut next_q = vec![0.0f32; n];
        let mut next_bg = vec![0.0f32; n];
        for i in 0..n {
            next_q[i] = one_m * prev_q[i];
            next_bg[i] = one_m * prev_bg[i];
        }
        for src in 0..n {
            let aq = prev_q[src];
            let ab = prev_bg[src];
            if aq <= 1e-12 && ab <= 1e-12 {
                continue;
            }
            for &(dst, w) in &graph.ws_cols[src] {
                next_q[dst] += eta * w * aq;
                next_bg[dst] += eta * w * ab;
            }
        }
        q_hist.push(next_q);
        bg_hist.push(next_bg);
    }

    let mut m_not0 = vec![0.0f32; n];
    for i in 0..n {
        m_not0[i] = (1.0 - q_seed[i]).clamp(0.0, 1.0);
    }
    let mut a1 = vec![0.0f32; n];
    let mut b1 = vec![0.0f32; n];
    let mut sum_q1 = 0.0f32;
    let mut sum_b1 = 0.0f32;
    for i in 0..n {
        a1[i] = q_hist[1][i] * m_not0[i];
        b1[i] = bg_hist[1][i] * m_not0[i];
        sum_q1 += a1[i];
        sum_b1 += b1[i];
    }
    let inv_q1 = if sum_q1 > 1e-8 { 1.0 / sum_q1 } else { 0.0 };
    let inv_b1 = if sum_b1 > 1e-8 { 1.0 / sum_b1 } else { 0.0 };
    for i in 0..n {
        a1[i] *= inv_q1;
        b1[i] *= inv_b1;
    }

    let inv_m = 1.0 / ((N_DIFF - 1).max(1) as f32);
    let mut am = vec![0.0f32; n];
    let mut bm = vec![0.0f32; n];
    let mut sum_qm = 0.0f32;
    let mut sum_bm = 0.0f32;
    for i in 0..n {
        let mut sq = 0.0f32;
        let mut sb = 0.0f32;
        for step in 2..=N_DIFF {
            sq += q_hist[step][i];
            sb += bg_hist[step][i];
        }
        am[i] = sq * inv_m * m_not0[i];
        bm[i] = sb * inv_m * m_not0[i];
        sum_qm += am[i];
        sum_bm += bm[i];
    }
    let inv_qm = if sum_qm > 1e-8 { 1.0 / sum_qm } else { 0.0 };
    let inv_bm = if sum_bm > 1e-8 { 1.0 / sum_bm } else { 0.0 };
    for i in 0..n {
        am[i] *= inv_qm;
        bm[i] *= inv_bm;
    }

    let mut g_q = vec![0.0f32; n];
    for i in 0..n {
        g_q[i] = (-damp * nf * a1[i]).clamp(-20.0, 0.0).exp() * m_not0[i];
    }

    let mut order: Vec<(usize, f32)> = a1
        .iter()
        .copied()
        .enumerate()
        .filter(|&(i, v)| v > 1e-6 && q_seed[i] <= 0.5)
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    order.truncate(K_LIN.min(n));
    let k_lin = order.len();
    let ch_nodes: Vec<usize> = order.iter().map(|&(idx, _)| idx).collect();
    let alpha: Vec<f32> = order.iter().map(|&(_, v)| v).collect();

    // Saut 2 par canal sur ws_cols + renormalisation F1 -> F1_n (compense la coupe query & g_q)
    let mut f1 = vec![0.0f32; k_lin * n];
    let mut f1_n = vec![0.0f32; k_lin * n];
    let mut f1_sum = vec![0.0f32; k_lin];
    let mut f1_den = vec![0.0f32; k_lin];
    for c in 0..k_lin {
        let base = c * n;
        let src = ch_nodes[c];
        let ac = alpha[c];
        let mut sm = 0.0f32;
        for &(dst, w) in &graph.ws_cols[src] {
            let v = g_q[dst] * ac * w;
            f1[base + dst] += v;
            sm += v;
        }
        let den_c = sm + 0.05 * ac;
        f1_sum[c] = sm;
        f1_den[c] = den_c;
        if den_c > 1e-8 {
            let scale = ac / den_c;
            for i in 0..n {
                f1_n[base + i] = f1[base + i] * scale;
            }
        }
    }

    let mut b1_h = vec![0.0f32; n];
    for src in 0..n {
        let ab = b1[src];
        if ab <= 1e-12 {
            continue;
        }
        for &(dst, w) in &graph.ws_cols[src] {
            b1_h[dst] += m_not0[dst] * ab * w;
        }
    }
    let sum_b1_h: f32 = b1_h.iter().sum();
    let mut b1_n = vec![0.0f32; n];
    if sum_b1_h > 1e-8 {
        let inv = 1.0 / sum_b1_h;
        for i in 0..n {
            b1_n[i] = b1_h[i] * inv;
        }
    }

    let mut r1 = vec![0.0f32; k_lin * n];
    let mut e1 = vec![0.0f32; k_lin * n];
    let mut s1_1 = vec![0.0f32; n];
    let mut conv_2 = vec![0.0f32; n];
    for i in 0..n {
        let bi = b1_n[i];
        let den = (bi + 1e-4).sqrt();
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for c in 0..k_lin {
            let idx = c * n + i;
            let r = (f1_n[idx] - conv_beta * alpha[c] * bi) / den;
            let e = smooth_relu(r);
            r1[idx] = r;
            e1[idx] = e;
            s1 += e;
            s2 += e * e;
        }
        s1_1[i] = s1;
        conv_2[i] = (4.0 * (s1 * s1 - s2).max(0.0)).tanh();
    }

    // Saut 3 par canal depuis F1_n sur ws_cols + renormalisation F2 -> F2_n
    let mut f2 = vec![0.0f32; k_lin * n];
    let mut f2_n = vec![0.0f32; k_lin * n];
    let mut f2_sum = vec![0.0f32; k_lin];
    let mut f2_den = vec![0.0f32; k_lin];
    for c in 0..k_lin {
        let base = c * n;
        let mut sm = 0.0f32;
        for src in 0..n {
            let fs = f1_n[base + src];
            if fs <= 1e-12 {
                continue;
            }
            for &(dst, w) in &graph.ws_cols[src] {
                f2[base + dst] += g_q[dst] * fs * w;
            }
        }
        for i in 0..n {
            sm += f2[base + i];
        }
        let ac = alpha[c];
        let den_c = sm + 0.05 * ac;
        f2_sum[c] = sm;
        f2_den[c] = den_c;
        if den_c > 1e-8 {
            let scale = ac / den_c;
            for i in 0..n {
                f2_n[base + i] = f2[base + i] * scale;
            }
        }
    }

    let mut b2_h = vec![0.0f32; n];
    for src in 0..n {
        let ab = b1_n[src];
        if ab <= 1e-12 {
            continue;
        }
        for &(dst, w) in &graph.ws_cols[src] {
            b2_h[dst] += m_not0[dst] * ab * w;
        }
    }
    let sum_b2_h: f32 = b2_h.iter().sum();
    let mut b2_n = vec![0.0f32; n];
    if sum_b2_h > 1e-8 {
        let inv = 1.0 / sum_b2_h;
        for i in 0..n {
            b2_n[i] = b2_h[i] * inv;
        }
    }

    let mut r2 = vec![0.0f32; k_lin * n];
    let mut e2 = vec![0.0f32; k_lin * n];
    let mut s1_2 = vec![0.0f32; n];
    let mut conv_3 = vec![0.0f32; n];
    for i in 0..n {
        let bi = b2_n[i];
        let den = (bi + 1e-4).sqrt();
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for c in 0..k_lin {
            let idx = c * n + i;
            let r = (f2_n[idx] - conv_beta * alpha[c] * bi) / den;
            let e = smooth_relu(r);
            r2[idx] = r;
            e2[idx] = e;
            s1 += e;
            s2 += e * e;
        }
        s1_2[i] = s1;
        conv_3[i] = (4.0 * (s1 * s1 - s2).max(0.0)).tanh();
    }

    let mut raw_pmi_1 = vec![0.0f32; n];
    let mut pmi_1 = vec![0.0f32; n];
    let mut raw_pmi_m = vec![0.0f32; n];
    let mut pmi_m = vec![0.0f32; n];
    let mut raw_act_m = vec![0.0f32; n];
    let mut max_conv = 0.0f32;
    for i in 0..n {
        let rp1 = (a1[i] - beta * b1[i]) / (b1[i] + 1e-4).sqrt();
        raw_pmi_1[i] = rp1;
        pmi_1[i] = rp1.tanh();

        let rpm = (am[i] - beta * bm[i]) / (bm[i] + 1e-4).sqrt();
        raw_pmi_m[i] = rpm;
        pmi_m[i] = rpm.tanh();

        raw_act_m[i] = (am[i] * nf).tanh();
        if conv_2[i] > max_conv {
            max_conv = conv_2[i];
        }
        if conv_3[i] > max_conv {
            max_conv = conv_3[i];
        }
    }

    let mut direct = vec![0.0f32; n];
    for src in 0..n {
        let qs = q_seed[src];
        if qs <= 1e-8 {
            continue;
        }
        for &(dst, sym_n, head_n) in &graph.cols[src] {
            direct[dst] += qs * (sym_n + hw * head_n);
        }
    }
    let mut max_dir_idx = 0usize;
    let mut max_dir_val = 0.0f32;
    for (i, &v) in direct.iter().enumerate() {
        if v > max_dir_val {
            max_dir_val = v;
            max_dir_idx = i;
        }
    }
    if max_dir_val > 1e-8 {
        let inv = 1.0 / max_dir_val;
        for v in &mut direct {
            *v *= inv;
        }
    }

    let mut a1_top1 = 0.0f32;
    let mut a1_top2 = 0.0f32;
    for &v in &a1 {
        if v > a1_top1 {
            a1_top2 = a1_top1;
            a1_top1 = v;
        } else if v > a1_top2 {
            a1_top2 = v;
        }
    }
    let a1_sharpness = ((a1_top1 - a1_top2) / (a1_top1 + 1e-6)).clamp(0.0, 1.0);

    DiffusionCache {
        graph,
        q_hist,
        bg_hist,
        a1,
        b1,
        sum_q1,
        sum_b1,
        am,
        bm,
        sum_qm,
        sum_bm,
        m_not0,
        g_q,
        ch_nodes,
        alpha,
        f1,
        f1_n,
        f1_sum,
        f1_den,
        b1_h,
        b1_n,
        sum_b1_h,
        f2,
        f2_n,
        f2_sum,
        f2_den,
        b2_h,
        b2_n,
        sum_b2_h,
        r1,
        e1,
        s1_1,
        r2,
        e2,
        s1_2,
        raw_pmi_1,
        pmi_1,
        raw_pmi_m,
        pmi_m,
        conv_2,
        conv_3,
        raw_act_m,
        direct,
        max_dir_idx,
        max_dir_val,
        a1_sharpness,
        max_conv,
        q_seed: q_seed.to_vec(),
    }
}

pub fn build_query_features(
    units: &[UnitSpan],
    struct_raws: &[[f32; STRUCT_DIM]],
    struct_encs: &[StructEncCache],
    bnd_probs: &[f32],
    span_motifs: &[SpanMotifs],
) -> Vec<[f32; QRY_DIM]> {
    let n = units.len();
    if n == 0 {
        return Vec::new();
    }
    let nf = n as f32;
    let frac_fs = (units.iter().filter(|u| u.has_field_sep).count() as f32) / nf;
    let mut lens: Vec<usize> = units.iter().map(|u| u.end.saturating_sub(u.start)).collect();
    lens.sort_unstable();
    let med_len = lens[lens.len() / 2] as f32;
    let mut head_df: HashMap<u64, usize> = HashMap::new();
    for sm in span_motifs {
        for &mk in sm.head_weights.keys() {
            *head_df.entry(mk).or_insert(0) += 1;
        }
    }
    let mut out = Vec::with_capacity(n);
    let denom_pos = (n.saturating_sub(1)).max(1) as f32;
    for i in 0..n {
        let u = &units[i];
        let ul = u.end.saturating_sub(u.start) as f32;
        let no_fs = if u.has_field_sep { 0.0 } else { frac_fs };
        let mut cos_sum = 0.0f32;
        if n > 1 {
            for j in 0..n {
                if i != j {
                    cos_sum += cosine_sim(&struct_encs[i].z, &struct_encs[j].z);
                }
            }
            cos_sum /= (n - 1) as f32;
        }
        let frame_outlier = (1.0 - cos_sum).clamp(0.0, 2.0) * 0.5;
        let len_z_outlier = ((ul - med_len).abs() / (med_len + 1.0)).min(1.0);
        let pos_is_last = if i + 1 == n { 1.0 } else { 0.0 };
        let pos_is_first = if i == 0 { 1.0 } else { 0.0 };
        let pos_norm = (i as f32) / denom_pos;
        let head_uniq = if u.has_field_sep && !span_motifs[i].head_weights.is_empty() {
            let mut uniq = 0usize;
            let tot = span_motifs[i].head_weights.len();
            for &mk in span_motifs[i].head_weights.keys() {
                if *head_df.get(&mk).unwrap_or(&0) == 1 {
                    uniq += 1;
                }
            }
            (uniq as f32) / (tot as f32)
        } else {
            0.0
        };
        let mut bnd_sum = 0.0f32;
        for pos in u.start..u.end {
            bnd_sum += bnd_probs[pos];
        }
        let mean_bnd = bnd_sum / ul.max(1.0);
        let h_split_u = struct_raws[i][19];
        let defect_u = 0.5 * (struct_raws[i][9] + struct_raws[i][10]);
        out.push([
            no_fs,
            frame_outlier,
            len_z_outlier,
            pos_is_last,
            pos_is_first,
            pos_norm,
            head_uniq,
            mean_bnd,
            h_split_u,
            defect_u,
        ]);
    }
    out
}

pub fn query_focus_forward(
    model: &PhisharpModel,
    qfeats: &[[f32; QRY_DIM]],
) -> (Vec<f32>, Vec<f32>) {
    let mut logits = Vec::with_capacity(qfeats.len());
    for qf in qfeats {
        logits.push(dot(&model.w_qry, qf) + model.b_qry[0]);
    }
    let probs = softmax(&logits);
    (logits, probs)
}

pub fn scorer_forward(model: &PhisharpModel, feat: &[f32; FEAT_DIM]) -> ScorerCache {
    let mut hidden = vec![0.0f32; D_SC];
    for j in 0..D_SC {
        hidden[j] =
            (dot(&model.w_sc1[j * FEAT_DIM..(j + 1) * FEAT_DIM], feat) + model.b_sc1[j]).tanh();
    }
    let logit = dot(&model.w_sc2, &hidden) + model.b_sc2[0];
    ScorerCache { hidden, logit }
}

pub fn mean_h_vector(h_states: &[f32], s: usize, e: usize) -> [f32; D_H] {
    let mut m = [0.0f32; D_H];
    let n = e.saturating_sub(s);
    if n == 0 {
        return m;
    }
    for i in s..e {
        let hi = &h_states[i * D_H..(i + 1) * D_H];
        for d in 0..D_H {
            m[d] += hi[d];
        }
    }
    let inv = 1.0 / (n as f32);
    for d in 0..D_H {
        m[d] *= inv;
    }
    m
}

pub fn h_divergence(a: &[f32; D_H], b: &[f32; D_H]) -> f32 {
    let mut sq = 0.0f32;
    for d in 0..D_H {
        let diff = a[d] - b[d];
        sq += diff * diff;
    }
    ((sq + 1e-8).sqrt() / (D_H as f32).sqrt()).tanh()
}

pub fn assemble_candidate_features(
    t: usize,
    n_units: usize,
    cands: &[CandidateSpan],
    molds: &[MoldEval],
    units: &[UnitSpan],
    h_states: &[f32],
    struct_encs: &[StructEncCache],
    z_eff_query: &[f32],
    diff_opt: Option<&DiffusionCache>,
    q_probs: &[f32],
) -> (Vec<[f32; FEAT_DIM]>, f32, f32, f32) {
    let mut max_c_ext_n = 0.0f32;
    for m in molds {
        if m.is_whole < 0.5 && m.c_ext_n > max_c_ext_n {
            max_c_ext_n = m.c_ext_n;
        }
    }
    let multi_span_ctx = 1.0 - 1.0 / (1.0 + (n_units.saturating_sub(1) as f32));
    let (a1_sharp, max_conv_ctx) = if let Some(dc) = diff_opt {
        (dc.a1_sharpness, dc.max_conv)
    } else {
        (0.0, 0.0)
    };
    let h_global = mean_h_vector(h_states, 0, t);
    let gen_gate = max_c_ext_n * (1.0 - multi_span_ctx);
    let mut feats = Vec::with_capacity(cands.len());
    for (ci, cand) in cands.iter().enumerate() {
        let m = &molds[ci];
        let phase0_gen = (1.0 / (1.0 + (cand.start as f32))) * gen_gate;
        let (
            psi_struct,
            psi_pmi_1,
            psi_pmi_m,
            psi_conv_2,
            psi_conv_3,
            psi_raw_m,
            psi_dir,
            self_q,
            head_coh,
        ) = if n_units >= 2 {
            if let Some(ui) = cand.unit_idx {
                let ps = cosine_sim(&struct_encs[ui].cause, z_eff_query);
                let (p1, pm, c2, c3, rm, dr) = if let Some(dc) = diff_opt {
                    (
                        dc.pmi_1[ui],
                        dc.pmi_m[ui],
                        dc.conv_2[ui],
                        dc.conv_3[ui],
                        dc.raw_act_m[ui],
                        dc.direct[ui],
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                };
                let sq = q_probs[ui];
                let hc = if units[ui].has_field_sep { 1.0 } else { 0.0 };
                (ps, p1, pm, c2, c3, rm, dr, sq, hc)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };
        let h_cand = mean_h_vector(h_states, cand.start, cand.end);
        let div = h_divergence(&h_cand, &h_global);
        feats.push([
            m.c_ext_n,      // 0
            m.c_tot,        // 1
            m.f_rel,        // 2
            m.f_state,      // 3
            m.i_irr,        // 4
            m.exact_prim,   // 5
            m.is_whole,     // 6
            phase0_gen,     // 7
            max_c_ext_n,    // 8
            multi_span_ctx, // 9
            psi_struct,     // 10
            psi_pmi_1,      // 11
            psi_pmi_m,      // 12
            psi_conv_2,     // 13
            psi_conv_3,     // 14
            psi_raw_m,      // 15
            psi_dir,        // 16
            a1_sharp,       // 17
            self_q,         // 18
            head_coh,       // 19
            max_conv_ctx,   // 20
            div,            // 21
        ]);
    }
    (feats, max_c_ext_n, multi_span_ctx, max_conv_ctx)
}

pub fn abduce(model: &PhisharpModel, input: &[u8]) -> AbductionResult {
    let t = input.len();
    if t == 0 {
        return AbductionResult {
            start: 0,
            end: 0,
            confidence: 1.0,
            n_units: 0,
            n_candidates: 0,
            mode_gen: 0.0,
            mode_rel: 0.0,
            mode_conv: 0.0,
            delims: (None, None, None),
            query_span: None,
        };
    }
    if t == 1 {
        return AbductionResult {
            start: 0,
            end: 1,
            confidence: 1.0,
            n_units: 1,
            n_candidates: 1,
            mode_gen: 0.0,
            mode_rel: 0.0,
            mode_conv: 0.0,
            delims: (None, None, None),
            query_span: None,
        };
    }
    let p = Perception::build(input);
    let gru = gru_forward(model, &p);
    let h = gru.final_states();
    let wm_opt = if t <= T_DENSE_MAX {
        Some(dense_wm_forward(model, &p, h))
    } else {
        None
    };
    let bnd = boundary_forward(model, &p, h);
    let (mut cands, _best_lag) = propose_generative_candidates(&p, wm_opt.as_ref(), 16);
    let mut molds = Vec::with_capacity(cands.len());
    let mut max_gen_c_ext_n = 0.0f32;
    for &c in &cands {
        let me = evaluate_generative_mold(model, &p, h, c.start, c.end, false);
        if me.is_whole < 0.5 && me.c_ext_n > max_gen_c_ext_n {
            max_gen_c_ext_n = me.c_ext_n;
        }
        molds.push(me);
    }
    let mw = &model.mold_p_w;
    let full_mold_w = sigmoid(mw[0] + mw[1] + mw[2] + mw[3]);
    let delims: EmergentDelimiters =
        discover_delimiters(&p, &bnd.probs, max_gen_c_ext_n, full_mold_w);
    let delim_bytes = (
        delims.record_sep.map(|c| p.vocab_bytes[c]),
        delims.field_sep.map(|c| p.vocab_bytes[c]),
        delims.word_sep.map(|c| p.vocab_bytes[c]),
    );
    let units = split_units(&p, &delims);
    let n_units = units.len();
    let (struct_encs, diff_opt, q_probs, z_eff_query, query_span) = if n_units >= 2 {
        let span_motifs = extract_span_motifs(&p, &delims, &units);
        let mut s_raws = Vec::with_capacity(n_units);
        let mut s_encs = Vec::with_capacity(n_units);
        for u in &units {
            let (spans, loc) = unit_token_spans(&p, &delims, u);
            let sr = extract_structural_features(&p, h, &spans, &loc);
            s_encs.push(encode_structural_mold(model, &sr));
            s_raws.push(sr);
        }
        let qfeats = build_query_features(&units, &s_raws, &s_encs, &bnd.probs, &span_motifs);
        let (_qlogits, q_probs) = query_focus_forward(model, &qfeats);
        let mut best_q = 0usize;
        for i in 1..n_units {
            if q_probs[i] > q_probs[best_q] {
                best_q = i;
            }
        }
        let qspan = Some((units[best_q].start, units[best_q].end));
        let mut z_eff_q = vec![0.0f32; D_S];
        for i in 0..n_units {
            let w = q_probs[i];
            for d in 0..D_S {
                z_eff_q[d] += w * s_encs[i].eff[d];
            }
        }
        let graph = build_diffusion_graph(&span_motifs);
        let dc = run_diffusion(model, graph, &q_probs);
        let mut existing: HashSet<(usize, usize)> =
            cands.iter().map(|c| (c.start, c.end)).collect();
        for (ui, u) in units.iter().enumerate() {
            if existing.contains(&(u.start, u.end)) {
                if let Some(pos) = cands
                    .iter()
                    .position(|c| c.start == u.start && c.end == u.end)
                {
                    cands[pos].unit_idx = Some(ui);
                }
            } else {
                existing.insert((u.start, u.end));
                let cand = CandidateSpan {
                    start: u.start,
                    end: u.end,
                    unit_idx: Some(ui),
                };
                let me = evaluate_generative_mold(model, &p, h, cand.start, cand.end, false);
                cands.push(cand);
                molds.push(me);
            }
        }
        (s_encs, Some(dc), q_probs, z_eff_q, qspan)
    } else {
        (Vec::new(), None, Vec::new(), vec![0.0f32; D_S], None)
    };
    let (feats, mode_gen, mode_rel, mode_conv) = assemble_candidate_features(
        t,
        n_units,
        &cands,
        &molds,
        &units,
        h,
        &struct_encs,
        &z_eff_query,
        diff_opt.as_ref(),
        &q_probs,
    );
    let mut logits = Vec::with_capacity(cands.len());
    for f in &feats {
        logits.push(scorer_forward(model, f).logit);
    }
    let probs = softmax(&logits);
    let mut best_idx = 0usize;
    for i in 1..probs.len() {
        if probs[i] > probs[best_idx] {
            best_idx = i;
        }
    }
    let winner = cands[best_idx];
    AbductionResult {
        start: winner.start,
        end: winner.end,
        confidence: probs[best_idx],
        n_units,
        n_candidates: cands.len(),
        mode_gen,
        mode_rel,
        mode_conv,
        delims: delim_bytes,
        query_span,
    }
}