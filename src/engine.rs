use std::collections::{HashMap, HashSet};
use crate::model::{
    BND_DIM, D_ATT, D_H, D_ROLE, D_S, D_SC, D_S_HID, FEAT_DIM, FLD_DIM, GRU_CAT_DIM, IN_DIM,
    K_LIN, LnCache, N_BM, N_DIFF, N_ITER, N_MOLD, PhisharpModel, QRY_DIM, ROLE_DIM, STRUCT_DIM,
    T_DENSE_MAX, layer_norm_forward, sigmoid, softplus,
};
use crate::primitives::{
    EmergentDelimiters, Perception, SpanMotifs, UnitSpan, decode_edge_trim,
    extract_class_role_features, extract_field_features, extract_span_motifs,
    non_adjacent_clusters, split_units, unit_token_spans,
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
    pub probs: Vec<[f32; 3]>,
}

#[derive(Clone)]
pub struct RoleCache {
    pub feats: Vec<[f32; ROLE_DIM]>,
    pub hidden: Vec<Vec<f32>>,
    pub probs: Vec<[f32; 3]>,
}

#[derive(Clone)]
pub struct FieldCache {
    pub feats: Vec<[f32; FLD_DIM]>,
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
    pub col_ext: f32,
    pub seam: f32,
    pub lag_m: f32,
    pub p_hist: Vec<Vec<f32>>,
    pub row_sum: Vec<f32>,
    pub row_max_idx: Vec<usize>,
    pub row_max_val: Vec<f32>,
    pub col_max_idx: Vec<usize>,
    pub seam_pairs: Vec<usize>,
    pub seam_max_r: Vec<usize>,
    pub h_start: usize,
    pub h_end: usize,
    pub dense_tracked: bool,
}

#[derive(Clone)]
pub struct StructEncCache {
    pub raw: Vec<f32>,
    pub hid: Vec<f32>,
    pub z: Vec<f32>,
    pub cause: Vec<f32>,
    pub eff: Vec<f32>,
}

#[derive(Clone)]
pub struct BipartitePosting {
    pub unit: usize,
    pub tf: f32,
    pub btf: f32,
    pub htf: f32,
}

#[derive(Clone)]
pub struct BipartiteMotif {
    pub log_idf: f32,
    pub is_head: bool,
    pub posts: Vec<BipartitePosting>,
    pub base_w: f32, // base_idf^idf_exp / (df - 1)
}

#[derive(Clone)]
pub struct BipartiteGraph {
    pub n_units: usize,
    pub motifs: Vec<BipartiteMotif>,
    pub base_idfs: Vec<f32>,
    pub inv_dfs: Vec<f32>,
}

#[derive(Clone)]
pub struct BipartiteStepCache {
    pub na: Vec<f32>,
    pub acc: Vec<f32>,
    pub hop1: bool,
}

#[derive(Clone)]
pub struct DiffusionCache {
    pub graph: BipartiteGraph,
    pub wm: Vec<f32>,
    pub sp_m: Vec<f32>,
    pub r1_arr: Vec<f32>,
    pub rs_arr: Vec<f32>,
    pub z1: Vec<f32>,
    pub zs: Vec<f32>,
    pub q_hist: Vec<Vec<f32>>,
    pub bg_hist: Vec<Vec<f32>>,
    pub q_raw_hist: Vec<Vec<f32>>,
    pub b_raw_hist: Vec<Vec<f32>>,
    pub step_caches_q: Vec<BipartiteStepCache>,
    pub step_caches_b: Vec<BipartiteStepCache>,
    pub a1_r: Vec<f32>,
    pub a1: Vec<f32>,
    pub b1: Vec<f32>,
    pub sum_q1: f32,
    pub sum_b1: f32,
    pub am: Vec<f32>,
    pub bm: Vec<f32>,
    pub sum_qm: f32,
    pub sum_bm: f32,
    pub m_not0: Vec<f32>,
    pub mx_a1_idx: usize,
    pub mx_a1: f32,
    pub g_raw: Vec<f32>,
    pub g_q: Vec<f32>,
    pub ch_nodes: Vec<usize>,
    pub alpha: Vec<f32>,
    pub f1_raw: Vec<Vec<f32>>,
    pub f1_caches: Vec<BipartiteStepCache>,
    pub f1_n: Vec<Vec<f32>>,
    pub f1_sum: Vec<f32>,
    pub f1_den: Vec<f32>,
    pub gc_raw_all: Vec<Vec<f32>>,
    pub gc_all: Vec<Vec<f32>>,
    pub mx1_idx_all: Vec<usize>,
    pub mx1_all: Vec<f32>,
    pub f2_raw: Vec<Vec<f32>>,
    pub f2_caches: Vec<BipartiteStepCache>,
    pub f2_n: Vec<Vec<f32>>,
    pub f2_sum: Vec<f32>,
    pub f2_den: Vec<f32>,
    pub fcum_n: Vec<Vec<f32>>,
    pub s1_2: Vec<f32>,
    pub s1_3: Vec<f32>,
    pub s1_cum: Vec<f32>,
    pub raw_pmi_1: Vec<f32>,
    pub pmi_1: Vec<f32>,
    pub raw_pmi_m: Vec<f32>,
    pub pmi_m: Vec<f32>,
    pub conv_2: Vec<f32>,
    pub conv_3: Vec<f32>,
    pub conv_cum: Vec<f32>,
    pub raw_act_m: Vec<f32>,
    pub direct: Vec<f32>,
    pub max_dir_idx: usize,
    pub max_dir_val: f32,
    pub q_cov_raw: Vec<f32>,
    pub q_cov: Vec<f32>,
    pub max_qcov_idx: usize,
    pub max_qcov_val: f32,
    pub q_tot_m: Vec<f32>,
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
    let mut probs = vec![[0.0f32; 3]; t];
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
        for ch in 0..3 {
            let w_row = &model.w_bnd[ch * BND_DIM..(ch + 1) * BND_DIM];
            probs[i][ch] = sigmoid(dot(w_row, f) + model.b_bnd[ch]);
        }
    }
    BoundaryCache { feats, probs }
}

pub fn role_forward(model: &PhisharpModel, feats: &[[f32; ROLE_DIM]]) -> RoleCache {
    let mut hidden = Vec::with_capacity(feats.len());
    let mut probs = Vec::with_capacity(feats.len());
    for f in feats {
        let mut hid = vec![0.0f32; D_ROLE];
        for j in 0..D_ROLE {
            hid[j] =
                (dot(&model.w_role1[j * ROLE_DIM..(j + 1) * ROLE_DIM], f) + model.b_role1[j])
                    .tanh();
        }
        let mut logits = [0.0f32; 3];
        for k in 0..3 {
            logits[k] = dot(&model.w_role2[k * D_ROLE..(k + 1) * D_ROLE], &hid) + model.b_role2[k];
        }
        let pr = softmax(&logits);
        probs.push([pr[0], pr[1], pr[2]]);
        hidden.push(hid);
    }
    RoleCache {
        feats: feats.to_vec(),
        hidden,
        probs,
    }
}

pub fn field_forward(model: &PhisharpModel, feats: &[[f32; FLD_DIM]]) -> FieldCache {
    let mut probs = Vec::with_capacity(feats.len());
    for f in feats {
        probs.push(sigmoid(dot(&model.w_fld, f) + model.b_fld[0]));
    }
    FieldCache {
        feats: feats.to_vec(),
        probs,
    }
}

/// Decouverte 100% connexioniste des delimiteurs emergents (RoleHead + FieldHead).
pub fn discover_delimiters_neural(
    model: &PhisharpModel,
    p: &Perception,
    bnd_probs: &[[f32; 3]],
    max_gen_c_ext_n: f32,
) -> EmergentDelimiters {
    let v = p.vocab_size;
    let empty = EmergentDelimiters {
        record_sep: None,
        field_sep: None,
        word_sep: None,
        edge_trim: vec![false; v],
    };
    if p.len < 6 || v < 3 {
        return empty;
    }
    let rfeats = extract_class_role_features(p, bnd_probs, max_gen_c_ext_n);
    let rcache = role_forward(model, &rfeats);

    let mut word_sep: Option<usize> = None;
    let mut best_ws_p = 0.50f32;
    for c in 0..v {
        if p.class_counts[c] < 3 || p.deg_in[c] < 2 || p.deg_out[c] < 2 {
            continue;
        }
        let pw = rcache.probs[c][1];
        if pw > best_ws_p {
            best_ws_p = pw;
            word_sep = Some(c);
        }
    }

    let mut record_sep: Option<usize> = None;
    let mut best_rs_p = 0.50f32;
    for c in 0..v {
        if Some(c) == word_sep {
            continue;
        }
        let pr = rcache.probs[c][2];
        if pr > best_rs_p {
            let clusters = non_adjacent_clusters(&p.class_positions[c]);
            if clusters.len() >= 2 {
                best_rs_p = pr;
                record_sep = Some(c);
            }
        }
    }

    let mut field_sep: Option<usize> = None;
    if record_sep.is_some() {
        let ffeats = extract_field_features(p, record_sep, word_sep, bnd_probs, max_gen_c_ext_n);
        let fcache = field_forward(model, &ffeats);
        let mut best_fs_p = 0.50f32;
        for c in 0..v {
            if Some(c) == word_sep || Some(c) == record_sep {
                continue;
            }
            if p.class_counts[c] < 2 {
                continue;
            }
            let pf = fcache.probs[c];
            if pf > best_fs_p {
                best_fs_p = pf;
                field_sep = Some(c);
            }
        }
    }

    let edge_trim = decode_edge_trim(p, record_sep, field_sep, word_sep);
    EmergentDelimiters {
        record_sep,
        field_sep,
        word_sep,
        edge_trim,
    }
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
    let mut best_red = 0.0f32;
    let lf = l as f32;
    if l <= 192 {
        for d in 1..l {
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
            if tested >= 96 {
                break;
            }
        }
    }
    (1.0 - best_red).clamp(0.0, 1.0)
}

#[inline]
fn compute_lag_match(p: &Perception, l: usize) -> f32 {
    let t = p.len;
    if l == 0 || l >= t {
        return 0.0;
    }
    let n = t - l;
    if n <= 2048 {
        let mut eq = 0usize;
        for i in 0..n {
            if p.classes[i] == p.classes[i + l] {
                eq += 1;
            }
        }
        (eq as f32) / (n as f32)
    } else {
        let n_samp = 2048usize;
        let mut eq = 0usize;
        for k in 0..n_samp {
            let mut h = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let i = (h as usize) % n;
            if p.classes[i] == p.classes[i + l] {
                eq += 1;
            }
        }
        (eq as f32) / (n_samp as f32)
    }
}

#[inline]
fn sample_pair(k: usize, t: usize) -> (usize, usize) {
    let mut h1 = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h1 = (h1 ^ (h1 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mut h2 = (k as u64)
        .wrapping_add(0xD1B5_4A32_D192_ED03)
        .wrapping_mul(0x94D0_49BB_1331_11EB);
    h2 = (h2 ^ (h2 >> 29)).wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((h1 as usize) % t, (h2 as usize) % t)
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
            col_ext: 0.0,
            seam: 0.0,
            lag_m: 0.0,
            p_hist: Vec::new(),
            row_sum: Vec::new(),
            row_max_idx: Vec::new(),
            row_max_val: Vec::new(),
            col_max_idx: Vec::new(),
            seam_pairs: Vec::new(),
            seam_max_r: Vec::new(),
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
            col_ext: 0.0,
            seam: 0.0,
            lag_m: 0.0,
            p_hist: Vec::new(),
            row_sum: Vec::new(),
            row_max_idx: Vec::new(),
            row_max_val: Vec::new(),
            col_max_idx: Vec::new(),
            seam_pairs: Vec::new(),
            seam_max_r: Vec::new(),
            h_start,
            h_end,
            dense_tracked: false,
        };
    }
    let ext_denom = t.saturating_sub(l).max(1) as f32;
    let tf = t as f32;
    let lag_m = compute_lag_match(p, l);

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
            let mut mx = -1.0f32;
            let mut mi = 0usize;
            let mut sm = 0.0f32;
            for (r, &val) in row.iter().enumerate() {
                sm += val;
                if val > mx {
                    mx = val;
                    mi = r;
                }
            }
            let mx_c = mx.max(0.0);
            row_max_idx[i] = mi;
            row_max_val[i] = mx_c;
            row_sum[i] = sm;
            c_tot_sum += mx_c;
            if i < h_start || i >= h_end {
                c_ext_sum += mx_c;
            }
        }
        let c_ext_n = (c_ext_sum / ext_denom).clamp(0.0, 1.0);
        let c_tot = (c_tot_sum / tf).clamp(0.0, 1.0);

        // Surjectivite externe (chaque phase r de H doit expliquer l'exterieur)
        let first_ext = if h_start > 0 { 0 } else { h_end };
        let mut col_max_idx = vec![first_ext; l];
        let mut col_sum = 0.0f32;
        for r in 0..l {
            let mut mx = -1.0f32;
            let mut mi = first_ext;
            for i in 0..t {
                if i >= h_start && i < h_end {
                    continue;
                }
                let val = p_cur[i * l + r];
                if val > mx {
                    mx = val;
                    mi = i;
                }
            }
            col_max_idx[r] = mi;
            col_sum += mx.max(0.0);
        }
        let col_ext = (col_sum / (l as f32)).clamp(0.0, 1.0);

        // Continuite diagonale de couture (pas de teleportation entre phases r)
        let mut seam_pairs = Vec::new();
        let mut seam_max_r = Vec::new();
        let mut seam_sum = 0.0f32;
        for i in 0..t.saturating_sub(1) {
            let touches_ext = (i < h_start || i >= h_end) || (i + 1 < h_start || i + 1 >= h_end);
            if !touches_ext {
                continue;
            }
            let mut mx = -1.0f32;
            let mut mr = 0usize;
            for r in 0..l {
                let r1 = (r + 1) % l;
                let prod = p_cur[i * l + r] * p_cur[(i + 1) * l + r1];
                if prod > mx {
                    mx = prod;
                    mr = r;
                }
            }
            seam_sum += mx.max(0.0);
            if track_for_grad {
                seam_pairs.push(i);
                seam_max_r.push(mr);
            }
        }
        let seam_cnt = if track_for_grad {
            seam_pairs.len()
        } else {
            (0..t.saturating_sub(1))
                .filter(|&i| (i < h_start || i >= h_end) || (i + 1 < h_start || i + 1 >= h_end))
                .count()
        };
        let seam = if seam_cnt > 0 {
            (seam_sum / (seam_cnt as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        };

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
                let (i, j) = sample_pair(k, t);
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
            col_ext,
            seam,
            lag_m,
            p_hist,
            row_sum: if track_for_grad { row_sum } else { Vec::new() },
            row_max_idx,
            row_max_val,
            col_max_idx: if track_for_grad { col_max_idx } else { Vec::new() },
            seam_pairs,
            seam_max_r,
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
        let mut col_hit = vec![0.0f32; l];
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
                    if (idx < h_start || idx >= h_end) && w > col_hit[r] {
                        col_hit[r] = w;
                    }
                }
                pos_i = start_cand + if complete { k.max(1) } else { 1 };
            }
        }
        let col_ext = (col_hit.iter().sum::<f32>() / (l as f32)).clamp(0.0, 1.0);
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
        let mut seam_sum = 0.0f32;
        let mut seam_cnt = 0usize;
        for i in 0..t.saturating_sub(1) {
            if (i < h_start || i >= h_end) || (i + 1 < h_start || i + 1 >= h_end) {
                seam_cnt += 1;
                if phase[i] != usize::MAX && phase[i + 1] == (phase[i] + 1) % l {
                    seam_sum += explained[i] * explained[i + 1];
                }
            }
        }
        let seam = if seam_cnt > 0 {
            (seam_sum / (seam_cnt as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let n_samp = 1024usize;
        let mut err = 0.0f32;
        for k in 0..n_samp {
            let (i, j) = sample_pair(k, t);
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
            col_ext,
            seam,
            lag_m,
            p_hist: Vec::new(),
            row_sum: Vec::new(),
            row_max_idx: Vec::new(),
            row_max_val: Vec::new(),
            col_max_idx: Vec::new(),
            seam_pairs: Vec::new(),
            seam_max_r: Vec::new(),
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
            scores.push((d, compute_lag_match(p, d)));
            seen.insert(d);
        }
        // Inclut egalement les decalages issus de positions repetees au debut ou vers le milieu
        let anchors = [0usize, t / 4, t / 2];
        for &anc in &anchors {
            if anc >= t {
                continue;
            }
            let ca = p.classes[anc];
            for &pos in &p.class_positions[ca] {
                if pos > anc {
                    let d = pos - anc;
                    if d > dense_cap && d <= half && seen.insert(d) {
                        scores.push((d, compute_lag_match(p, d)));
                    }
                }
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
        // Recherche du premier decalage de phase exact sans troncature artificielle a 64
        if 2 * d <= t {
            let mut eq = 0usize;
            for r in 0..d {
                if p.classes[r] == p.classes[d + r] {
                    eq += 1;
                }
            }
            let mut best_a = 0usize;
            let mut best_m = eq;
            let limit = (t - 2 * d).min(256);
            for a in 0..limit {
                if p.classes[a] == p.classes[a + d] {
                    eq -= 1;
                }
                if p.classes[a + d] == p.classes[a + 2 * d] {
                    eq += 1;
                }
                if eq > best_m {
                    best_m = eq;
                    best_a = a + 1;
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

/// 28 invariants meta-relationnels purs (position + egalite + dynamique GRU).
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
    let mut run_count = 0usize;
    let mut max_run = 1usize;
    let mut cur_run = 1usize;
    for i in 0..ul {
        let eq_l = i > 0 && loc[i] == loc[i - 1];
        let eq_r = i + 1 < ul && loc[i] == loc[i + 1];
        if eq_r {
            self_rep += 1;
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            cur_run = 1;
        }
        if eq_l || eq_r {
            in_run += 1;
        }
        if i == 0 || loc[i] != loc[i - 1] {
            run_count += 1;
        }
    }
    let denom_adj = ul.saturating_sub(1).max(1) as f32;
    out[0] = (self_rep as f32) / denom_adj;
    out[15] = if ul > 1 { (in_run as f32) / ul_f } else { 0.0 };
    out[26] = (run_count as f32) / ul_f;
    out[27] = if ul > 1 {
        ((max_run - 1) as f32) / denom_adj
    } else {
        0.0
    };

    let mut off_eq = 0.0f32;
    let mut sum_p2 = 0.0f32;
    let mut pair_twice = 0usize;
    let mut multi_cls = 0usize;
    let mut max_cnt = 0usize;
    for &cnt in &counts {
        let cf = cnt as f32;
        off_eq += cf * (cf - 1.0);
        let pr = cf / ul_f;
        sum_p2 += pr * pr;
        if cnt == 2 {
            pair_twice += 1;
        }
        if cnt >= 2 {
            multi_cls += 1;
        }
        if cnt > max_cnt {
            max_cnt = cnt;
        }
    }
    out[1] = if ul > 1 {
        off_eq / (ul_f * (ul_f - 1.0))
    } else {
        0.0
    };
    out[2] = (lv as f32) / ul_f;
    out[3] = (1.0 - sum_p2).clamp(0.0, 1.0);
    out[24] = (max_cnt as f32) / ul_f;
    out[25] = (multi_cls as f32) / (lv.max(1) as f32);

    // Periodicite lag-resonance sur l'unite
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
    out[16] = out[9] - out[10];

    // Symetrie globale (palindrome) + symetrie locale (imbrication / miroir)
    if ul > 1 {
        let half = ul / 2;
        let mut pal = 0usize;
        for r in 0..half {
            if loc[r] == loc[ul - 1 - r] {
                pal += 1;
            }
        }
        out[11] = (pal as f32) / (half.max(1) as f32);

        let mut anti_diag_hits = 0usize;
        for i in 0..ul {
            for j in (i + 2)..ul {
                if loc[i] == loc[j] && i + 1 < j - 1 && loc[i + 1] == loc[j - 1] {
                    anti_diag_hits += 1;
                }
            }
        }
        out[22] = (anti_diag_hits as f32 / (ul_f * 0.5).max(1.0)).min(1.0);
    }

    // Bigrammes repetes et fourches d'ordre 2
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

    // Paires distantes (emboitement / parenthesage / retour d'identite) + croisement
    if pair_twice > 0 && lv > 0 {
        let mut first_pos = vec![usize::MAX; lv];
        let mut non_triv = 0usize;
        let mut pair_spans: Vec<(usize, usize)> = Vec::new();
        for i in 0..ul {
            let v = loc[i];
            if counts[v] == 2 {
                if first_pos[v] == usize::MAX {
                    first_pos[v] = i;
                } else {
                    if i - first_pos[v] >= 2 {
                        non_triv += 1;
                    }
                    pair_spans.push((first_pos[v], i));
                }
            }
        }
        out[14] = (non_triv as f32) / (lv as f32);
        let mut cross = 0usize;
        let mut nest = 0usize;
        let mut tot_pp = 0usize;
        for a in 0..pair_spans.len() {
            let (s1, e1) = pair_spans[a];
            for b in (a + 1)..pair_spans.len() {
                let (s2, e2) = pair_spans[b];
                tot_pp += 1;
                if (s1 < s2 && s2 < e1 && e1 < e2) || (s2 < s1 && s1 < e2 && e2 < e1) {
                    cross += 1;
                } else if (s1 < s2 && e2 < e1) || (s2 < s1 && e1 < e2) {
                    nest += 1;
                }
            }
        }
        if tot_pp > 0 {
            out[20] = (cross as f32) / (tot_pp as f32);
            out[21] = (nest as f32) / (tot_pp as f32);
        }
    }

    // Traits neuronaux GRU (differentiables)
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
    let mut split_max = 0.0f32;
    for k in 0..ul {
        let v = loc[k];
        let hk = &tok_h[k * D_H..(k + 1) * D_H];
        let em = &loc_eq_mean[v * D_H..(v + 1) * D_H];
        let mut sq = 0.0f32;
        for d in 0..D_H {
            let diff = hk[d] - em[d];
            sq += diff * diff;
        }
        let dist = (sq + 1e-8).sqrt() * inv_norm;
        split_sum += dist;
        if dist > split_max {
            split_max = dist;
        }
    }
    out[19] = (split_sum * inv_ul).clamp(0.0, 2.0);
    out[23] = split_max.clamp(0.0, 2.0);
    out
}

pub fn encode_structural_mold(model: &PhisharpModel, raw: &[f32; STRUCT_DIM]) -> StructEncCache {
    let mut hid = vec![0.0f32; D_S_HID];
    for i in 0..D_S_HID {
        hid[i] =
            (dot(&model.w_s1[i * STRUCT_DIM..(i + 1) * STRUCT_DIM], raw) + model.b_s1[i]).tanh();
    }
    let mut z = vec![0.0f32; D_S];
    for i in 0..D_S {
        z[i] = (dot(&model.w_s2[i * D_S_HID..(i + 1) * D_S_HID], &hid) + model.b_s2[i]).tanh();
    }
    let mut cause = vec![0.0f32; D_S];
    let mut eff = vec![0.0f32; D_S];
    for i in 0..D_S {
        cause[i] = (dot(&model.w_cause[i * D_S..(i + 1) * D_S], &z) + model.b_cause[i]).tanh();
        eff[i] = (dot(&model.w_eff[i * D_S..(i + 1) * D_S], &z) + model.b_eff[i]).tanh();
    }
    StructEncCache {
        raw: raw.to_vec(),
        hid,
        z,
        cause,
        eff,
    }
}

pub fn build_bipartite_graph(span_motifs: &[SpanMotifs]) -> BipartiteGraph {
    let n = span_motifs.len();
    if n <= 1 {
        return BipartiteGraph {
            n_units: n,
            motifs: Vec::new(),
            base_idfs: Vec::new(),
            inv_dfs: Vec::new(),
        };
    }
    let mut inv_idx: HashMap<u64, Vec<BipartitePosting>> = HashMap::new();
    for (u, sm) in span_motifs.iter().enumerate() {
        for (&mk, &tf) in &sm.weights {
            let htf = *sm.head_weights.get(&mk).unwrap_or(&0.0);
            let tf_sub = (1.0 + tf.max(0.0)).ln();
            let htf_sub = if htf > 0.0 { (1.0 + htf).ln() } else { 0.0 };
            let btf_sub = (tf_sub - htf_sub).max(0.0);
            if tf_sub > 1e-8 {
                inv_idx.entry(mk).or_default().push(BipartitePosting {
                    unit: u,
                    tf: tf_sub,
                    btf: btf_sub,
                    htf: htf_sub,
                });
            }
        }
    }
    let nf = n as f32;
    let mut motifs = Vec::new();
    let mut base_idfs = Vec::new();
    let mut inv_dfs = Vec::new();
    for posts in inv_idx.into_values() {
        let df = posts.len();
        if df < 2 || df >= n {
            continue;
        }
        let log_idf = ((nf + 1.0) / ((df as f32) + 1.0)).ln().max(0.0);
        if log_idf <= 1e-6 {
            continue;
        }
        let is_head = posts.iter().any(|p| p.htf > 0.0);
        base_idfs.push(log_idf);
        inv_dfs.push(1.0 / ((df - 1) as f32));
        motifs.push(BipartiteMotif {
            log_idf,
            is_head,
            posts,
            base_w: 0.0,
        });
    }
    BipartiteGraph {
        n_units: n,
        motifs,
        base_idfs,
        inv_dfs,
    }
}

/// Propagation bipartite exacte O(|E|) sans auto-boucle u->m->u.
pub fn bip_prop_forward(
    graph: &BipartiteGraph,
    wm: &[f32],
    sp_m: &[f32],
    r_arr: &[f32],
    z_arr: &[f32],
    x: &[f32],
    hop1: bool,
) -> (Vec<f32>, BipartiteStepCache) {
    let n = graph.n_units;
    let mut acc = vec![0.0f32; n];
    let mut na = vec![0.0f32; n];
    for (mi, m) in graph.motifs.iter().enumerate() {
        let w = wm[mi];
        let mut s_tf = 0.0f32;
        let mut s_b = 0.0f32;
        let mut s_h = 0.0f32;
        for p in &m.posts {
            let xu = x[p.unit];
            if xu > 1e-12 {
                s_tf += xu * p.tf;
                if m.is_head {
                    s_b += xu * p.btf;
                    s_h += xu * p.htf;
                }
            }
        }
        if s_tf <= 1e-12 {
            continue;
        }
        if m.is_head {
            let sp = sp_m[mi];
            let r = r_arr[mi];
            for p in &m.posts {
                let xu = x[p.unit];
                let d_btf = p.btf;
                let d_htf = p.htf;
                let d_tf = p.tf;
                let val_tf = d_tf * (s_tf - xu * d_tf);
                let val_bh = d_htf * (s_b - xu * d_btf);
                let val_hb = d_btf * (s_h - xu * d_htf);
                let val_hh = d_htf * (s_h - xu * d_htf);
                let mut term = val_tf;
                if hop1 {
                    term += r * val_bh + sp * val_hb + (sp - 1.0) * val_hh;
                } else {
                    term += r * val_bh + sp * (val_hb + val_hh);
                }
                if term > 0.0 {
                    acc[p.unit] += w * term;
                }
            }
        } else {
            for p in &m.posts {
                let xu = x[p.unit];
                let term = p.tf * (s_tf - xu * p.tf);
                if term > 0.0 {
                    acc[p.unit] += w * term;
                }
            }
        }
    }
    for i in 0..n {
        let zi = z_arr[i];
        if zi > 1e-12 {
            na[i] = acc[i] / zi;
        }
    }
    (na.clone(), BipartiteStepCache { na, acc, hop1 })
}

pub fn run_diffusion(
    model: &PhisharpModel,
    mut graph: BipartiteGraph,
    q_seed: &[f32],
) -> DiffusionCache {
    let n = graph.n_units;
    let nf = n as f32;
    let idf_exp = 0.5 + softplus(model.diff_idf_exp[0]);
    let hw = softplus(model.diff_head_w[0]);
    let hs_gate = sigmoid(model.diff_hop_head_w[0]);
    let hs = hw * hs_gate;
    let sp = softplus(model.diff_head_sym_w[0]);
    let beta = softplus(model.diff_bg_beta[0]);
    let damp_thr = softplus(model.diff_damp_thr[0]);
    let ab_thr = softplus(model.diff_ab_thr[0]);
    let conv_gain = softplus(model.diff_conv_gain[0]);

    let m_len = graph.motifs.len();
    let mut wm = vec![0.0f32; m_len];
    let mut sp_m = vec![0.0f32; m_len];
    let mut r1_arr = vec![0.0f32; m_len];
    let mut rs_arr = vec![0.0f32; m_len];
    for mi in 0..m_len {
        let bw = graph.base_idfs[mi].powf(idf_exp) * graph.inv_dfs[mi];
        graph.motifs[mi].base_w = bw;
        wm[mi] = bw;
        if graph.motifs[mi].is_head {
            sp_m[mi] = sp;
            r1_arr[mi] = hw;
            rs_arr[mi] = hs;
        }
    }

    // Normalisations exactes par source (equivalentes a sum_{d != s} W_sd)
    let mut z1 = vec![0.0f32; n];
    let mut zs = vec![0.0f32; n];
    for (mi, m) in graph.motifs.iter().enumerate() {
        let w = wm[mi];
        let mut s_tf = 0.0f32;
        let mut s_b = 0.0f32;
        let mut s_h = 0.0f32;
        for p in &m.posts {
            s_tf += p.tf;
            if m.is_head {
                s_b += p.btf;
                s_h += p.htf;
            }
        }
        if m.is_head {
            let r1 = r1_arr[mi];
            let rs = rs_arr[mi];
            let spv = sp_m[mi];
            for p in &m.posts {
                let d_tf = p.tf;
                let d_b = p.btf;
                let d_h = p.htf;
                let base = d_tf * (s_tf - d_tf);
                let out_hb = d_b * (s_h - d_h);
                let out_bh = d_h * (s_b - d_b);
                let out_hh = d_h * (s_h - d_h);
                z1[p.unit] += w * (base + r1 * out_hb + spv * out_bh + (spv - 1.0) * out_hh);
                zs[p.unit] += w * (base + rs * out_hb + spv * (out_bh + out_hh));
            }
        } else {
            for p in &m.posts {
                z1[p.unit] += w * p.tf * (s_tf - p.tf);
            }
            for p in &m.posts {
                zs[p.unit] += w * p.tf * (s_tf - p.tf);
            }
        }
    }
    for i in 0..n {
        if z1[i] < 1e-8 {
            z1[i] = 1.0;
        }
        if zs[i] < 1e-8 {
            zs[i] = 1.0;
        }
    }

    let bg_seed = vec![1.0 / (n.max(1) as f32); n];
    let mut q_hist = Vec::with_capacity(N_DIFF + 1);
    let mut bg_hist = Vec::with_capacity(N_DIFF + 1);
    let mut q_raw_hist = Vec::with_capacity(N_DIFF);
    let mut b_raw_hist = Vec::with_capacity(N_DIFF);
    let mut step_caches_q = Vec::with_capacity(N_DIFF);
    let mut step_caches_b = Vec::with_capacity(N_DIFF);
    q_hist.push(q_seed.to_vec());
    bg_hist.push(bg_seed);

    let (q1, scq0) = bip_prop_forward(&graph, &wm, &sp_m, &r1_arr, &z1, &q_hist[0], true);
    let (b1_raw, scb0) = bip_prop_forward(&graph, &wm, &sp_m, &r1_arr, &z1, &bg_hist[0], true);
    q_raw_hist.push(q1.clone());
    b_raw_hist.push(b1_raw.clone());
    step_caches_q.push(scq0);
    step_caches_b.push(scb0);
    q_hist.push(q1);
    bg_hist.push(b1_raw);

    for step in 1..N_DIFF {
        let eta = sigmoid(model.diff_eta[step - 1]);
        let one_m = 1.0 - eta;
        let (pq, scq) = bip_prop_forward(&graph, &wm, &sp_m, &rs_arr, &zs, &q_hist[step], false);
        let (pb, scb) = bip_prop_forward(&graph, &wm, &sp_m, &rs_arr, &zs, &bg_hist[step], false);
        let mut next_q = vec![0.0f32; n];
        let mut next_bg = vec![0.0f32; n];
        for i in 0..n {
            next_q[i] = one_m * q_hist[step][i] + eta * pq[i];
            next_bg[i] = one_m * bg_hist[step][i] + eta * pb[i];
        }
        q_raw_hist.push(pq);
        b_raw_hist.push(pb);
        step_caches_q.push(scq);
        step_caches_b.push(scb);
        q_hist.push(next_q);
        bg_hist.push(next_bg);
    }

    let mut m_not0 = vec![0.0f32; n];
    for i in 0..n {
        m_not0[i] = (1.0 - q_seed[i]).clamp(0.0, 1.0);
    }
    let mut a1_r = vec![0.0f32; n];
    let mut a1 = vec![0.0f32; n];
    let mut b1 = vec![0.0f32; n];
    let mut sum_q1 = 0.0f32;
    let mut sum_b1 = 0.0f32;
    for i in 0..n {
        a1_r[i] = q_hist[1][i] * m_not0[i];
        b1[i] = bg_hist[1][i] * m_not0[i];
        sum_q1 += a1_r[i];
        sum_b1 += b1[i];
    }
    let inv_q1 = if sum_q1 > 1e-12 { 1.0 / sum_q1 } else { 0.0 };
    let inv_b1 = if sum_b1 > 1e-12 { 1.0 / sum_b1 } else { 0.0 };
    for i in 0..n {
        a1[i] = a1_r[i] * inv_q1;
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
    let inv_qm = if sum_qm > 1e-12 { 1.0 / sum_qm } else { 0.0 };
    let inv_bm = if sum_bm > 1e-12 { 1.0 / sum_bm } else { 0.0 };
    for i in 0..n {
        am[i] *= inv_qm;
        bm[i] *= inv_bm;
    }

    // Amortissement relatif a max(a1): elimine l'auto-fuite des ancres sans tuer la cible
    let mut mx_a1_idx = 0usize;
    let mut mx_a1 = 0.0f32;
    for i in 0..n {
        if a1[i] > mx_a1 {
            mx_a1 = a1[i];
            mx_a1_idx = i;
        }
    }
    let mx_a1_safe = mx_a1.max(1e-8);
    let mut g_raw = vec![0.0f32; n];
    let mut g_q = vec![0.0f32; n];
    for i in 0..n {
        let gr = 8.0 * (damp_thr - a1[i] / mx_a1_safe);
        g_raw[i] = gr;
        g_q[i] = sigmoid(gr) * m_not0[i];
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

    // Canaux de lignees independantes (1 saut -> f1, 2 sauts -> f2)
    let mut f1_raw = Vec::with_capacity(k_lin);
    let mut f1_caches = Vec::with_capacity(k_lin);
    let mut f1_n = Vec::with_capacity(k_lin);
    let mut f1_sum = vec![0.0f32; k_lin];
    let mut f1_den = vec![0.0f32; k_lin];
    let mut seed_c = vec![0.0f32; n];
    for c in 0..k_lin {
        seed_c.fill(0.0);
        seed_c[ch_nodes[c]] = 1.0;
        let (pr, sc) = bip_prop_forward(&graph, &wm, &sp_m, &rs_arr, &zs, &seed_c, false);
        let mut sm = 0.0f32;
        for i in 0..n {
            sm += pr[i] * g_q[i];
        }
        let den = sm + 1e-4;
        let mut fn_c = vec![0.0f32; n];
        let inv = 1.0 / den;
        for i in 0..n {
            fn_c[i] = pr[i] * g_q[i] * inv;
        }
        f1_raw.push(pr);
        f1_caches.push(sc);
        f1_n.push(fn_c);
        f1_sum[c] = sm;
        f1_den[c] = den;
    }

    // Anti-backtrack relatif par canal pour le 2e saut
    let mut gc_raw_all = Vec::with_capacity(k_lin);
    let mut gc_all = Vec::with_capacity(k_lin);
    let mut mx1_idx_all = vec![0usize; k_lin];
    let mut mx1_all = vec![0.0f32; k_lin];
    let mut f2_raw = Vec::with_capacity(k_lin);
    let mut f2_caches = Vec::with_capacity(k_lin);
    let mut f2_n = Vec::with_capacity(k_lin);
    let mut f2_sum = vec![0.0f32; k_lin];
    let mut f2_den = vec![0.0f32; k_lin];
    let mut fcum_n = Vec::with_capacity(k_lin);

    for c in 0..k_lin {
        let mut mi = 0usize;
        let mut mv = 0.0f32;
        for i in 0..n {
            if f1_n[c][i] > mv {
                mv = f1_n[c][i];
                mi = i;
            }
        }
        mx1_idx_all[c] = mi;
        mx1_all[c] = mv;
        let mv_safe = mv.max(1e-8);
        let mut gcr = vec![0.0f32; n];
        let mut gc = vec![0.0f32; n];
        for i in 0..n {
            gcr[i] = 8.0 * (ab_thr - f1_n[c][i] / mv_safe);
            gc[i] = g_q[i] * sigmoid(gcr[i]);
        }
        let (pr2, sc2) = bip_prop_forward(&graph, &wm, &sp_m, &rs_arr, &zs, &f1_n[c], false);
        let mut sm2 = 0.0f32;
        for i in 0..n {
            sm2 += pr2[i] * gc[i];
        }
        let den2 = sm2 + 1e-4;
        let mut f2_c = vec![0.0f32; n];
        let mut fc_c = vec![0.0f32; n];
        let inv2 = 1.0 / den2;
        for i in 0..n {
            let v2 = pr2[i] * gc[i] * inv2;
            f2_c[i] = v2;
            fc_c[i] = f1_n[c][i] + v2;
        }
        gc_raw_all.push(gcr);
        gc_all.push(gc);
        f2_raw.push(pr2);
        f2_caches.push(sc2);
        f2_n.push(f2_c);
        f2_sum[c] = sm2;
        f2_den[c] = den2;
        fcum_n.push(fc_c);
    }

    // Convergences multi-lignees (paire de canaux distincts, sans penalite anti-hub!)
    let mut s1_2 = vec![0.0f32; n];
    let mut s1_3 = vec![0.0f32; n];
    let mut s1_cum = vec![0.0f32; n];
    let mut conv_2 = vec![0.0f32; n];
    let mut conv_3 = vec![0.0f32; n];
    let mut conv_cum = vec![0.0f32; n];
    let mut max_conv = 0.0f32;
    for i in 0..n {
        let mut p1 = 0.0f32;
        let mut p2 = 0.0f32;
        let mut q1 = 0.0f32;
        let mut q2 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        for c in 0..k_lin {
            let v1 = alpha[c] * f1_n[c][i];
            let v2 = alpha[c] * f2_n[c][i];
            let vc = alpha[c] * fcum_n[c][i];
            p1 += v1;
            p2 += v1 * v1;
            q1 += v2;
            q2 += v2 * v2;
            u1 += vc;
            u2 += vc * vc;
        }
        s1_2[i] = p1;
        s1_3[i] = q1;
        s1_cum[i] = u1;
        let c2 = (conv_gain * (p1 * p1 - p2).max(0.0).sqrt()).tanh();
        let c3 = (conv_gain * (q1 * q1 - q2).max(0.0).sqrt()).tanh();
        let cc = (conv_gain * (u1 * u1 - u2).max(0.0).sqrt()).tanh();
        conv_2[i] = c2;
        conv_3[i] = c3;
        conv_cum[i] = cc;
        if c2 > max_conv {
            max_conv = c2;
        }
        if c3 > max_conv {
            max_conv = c3;
        }
        if cc > max_conv {
            max_conv = cc;
        }
    }

    let mut raw_pmi_1 = vec![0.0f32; n];
    let mut pmi_1 = vec![0.0f32; n];
    let mut raw_pmi_m = vec![0.0f32; n];
    let mut pmi_m = vec![0.0f32; n];
    let mut raw_act_m = vec![0.0f32; n];
    for i in 0..n {
        let rp1 = (a1[i] - beta * b1[i]) / (b1[i] + 1e-4).sqrt();
        raw_pmi_1[i] = rp1;
        pmi_1[i] = rp1.tanh();
        let rpm = (am[i] - beta * bm[i]) / (bm[i] + 1e-4).sqrt();
        raw_pmi_m[i] = rpm;
        pmi_m[i] = rpm.tanh();
        raw_act_m[i] = (am[i] * nf).tanh();
    }

    // Resonance directe et couverture directe de motifs rares de la requete (q_cov)
    let mut direct_raw = vec![0.0f32; n];
    let mut q_cov_raw = vec![0.0f32; n];
    let mut q_tot_m = vec![0.0f32; m_len];
    for (mi, m) in graph.motifs.iter().enumerate() {
        let w = wm[mi];
        let mut s_tf = 0.0f32;
        let mut s_b = 0.0f32;
        let mut s_h = 0.0f32;
        for p in &m.posts {
            let qs = q_seed[p.unit];
            if qs > 1e-8 {
                s_tf += qs * p.tf;
                if m.is_head {
                    s_b += qs * p.btf;
                    s_h += qs * p.htf;
                }
            }
        }
        q_tot_m[mi] = s_tf;
        if s_tf <= 1e-8 {
            continue;
        }
        for p in &m.posts {
            let qs = q_seed[p.unit];
            let q_excl = (s_tf - qs * p.tf).max(0.0);
            q_cov_raw[p.unit] += w * q_excl * p.tf;
            if m.is_head {
                let r1 = r1_arr[mi];
                let spv = sp_m[mi];
                let d_tf = p.tf;
                let d_b = p.btf;
                let d_h = p.htf;
                let term = d_tf * (s_tf - qs * d_tf)
                    + r1 * d_h * (s_b - qs * d_b)
                    + spv * d_b * (s_h - qs * d_h)
                    + (spv - 1.0) * d_h * (s_h - qs * d_h);
                if term > 0.0 {
                    direct_raw[p.unit] += w * term;
                }
            } else {
                let term = p.tf * (s_tf - qs * p.tf);
                if term > 0.0 {
                    direct_raw[p.unit] += w * term;
                }
            }
        }
    }
    for i in 0..n {
        q_cov_raw[i] *= m_not0[i];
    }

    let mut max_dir_idx = 0usize;
    let mut max_dir_val = 0.0f32;
    let mut max_qcov_idx = 0usize;
    let mut max_qcov_val = 0.0f32;
    for i in 0..n {
        if direct_raw[i] > max_dir_val {
            max_dir_val = direct_raw[i];
            max_dir_idx = i;
        }
        if q_cov_raw[i] > max_qcov_val {
            max_qcov_val = q_cov_raw[i];
            max_qcov_idx = i;
        }
    }
    let mut direct = vec![0.0f32; n];
    if max_dir_val > 1e-12 {
        let inv = 1.0 / max_dir_val;
        for i in 0..n {
            direct[i] = direct_raw[i] * inv;
        }
    }
    let mut q_cov = vec![0.0f32; n];
    if max_qcov_val > 1e-12 {
        let inv = 1.0 / max_qcov_val;
        for i in 0..n {
            q_cov[i] = q_cov_raw[i] * inv;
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
        wm,
        sp_m,
        r1_arr,
        rs_arr,
        z1,
        zs,
        q_hist,
        bg_hist,
        q_raw_hist,
        b_raw_hist,
        step_caches_q,
        step_caches_b,
        a1_r,
        a1,
        b1,
        sum_q1,
        sum_b1,
        am,
        bm,
        sum_qm,
        sum_bm,
        m_not0,
        mx_a1_idx,
        mx_a1,
        g_raw,
        g_q,
        ch_nodes,
        alpha,
        f1_raw,
        f1_caches,
        f1_n,
        f1_sum,
        f1_den,
        gc_raw_all,
        gc_all,
        mx1_idx_all,
        mx1_all,
        f2_raw,
        f2_caches,
        f2_n,
        f2_sum,
        f2_den,
        fcum_n,
        s1_2,
        s1_3,
        s1_cum,
        raw_pmi_1,
        pmi_1,
        raw_pmi_m,
        pmi_m,
        conv_2,
        conv_3,
        conv_cum,
        raw_act_m,
        direct,
        max_dir_idx,
        max_dir_val,
        q_cov_raw,
        q_cov,
        max_qcov_idx,
        max_qcov_val,
        q_tot_m,
        a1_sharpness,
        max_conv,
        q_seed: q_seed.to_vec(),
    }
}

pub fn build_query_features(
    units: &[UnitSpan],
    struct_raws: &[[f32; STRUCT_DIM]],
    struct_encs: &[StructEncCache],
    bnd_probs: &[[f32; 3]],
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
            bnd_sum += bnd_probs[pos][0];
        }
        let mean_bnd = bnd_sum / ul.max(1.0);
        let h_split_u = struct_raws[i][19];
        let h_max_split_u = struct_raws[i][23];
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
            h_max_split_u,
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
            psi_conv_cum,
            psi_raw_m,
            psi_dir,
            psi_q_cov,
            self_q,
            head_coh,
        ) = if n_units >= 2 {
            if let Some(ui) = cand.unit_idx {
                let ps = cosine_sim(&struct_encs[ui].cause, z_eff_query);
                let (p1, pm, c2, c3, cc, rm, dr, qc) = if let Some(dc) = diff_opt {
                    (
                        dc.pmi_1[ui],
                        dc.pmi_m[ui],
                        dc.conv_2[ui],
                        dc.conv_3[ui],
                        dc.conv_cum[ui],
                        dc.raw_act_m[ui],
                        dc.direct[ui],
                        dc.q_cov[ui],
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                };
                let sq = q_probs[ui];
                let hc = if units[ui].has_field_sep { 1.0 } else { 0.0 };
                (ps, p1, pm, c2, c3, cc, rm, dr, qc, sq, hc)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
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
            m.col_ext,      // 7  (surjectivite externe de H)
            m.seam,         // 8  (continuite diagonale sans couture)
            m.lag_m,        // 9  (invariance E[i, i+L])
            phase0_gen,     // 10
            max_c_ext_n,    // 11
            multi_span_ctx, // 12
            psi_struct,     // 13
            psi_pmi_1,      // 14
            psi_pmi_m,      // 15
            psi_conv_2,     // 16
            psi_conv_3,     // 17
            psi_conv_cum,   // 18 (convergence mixte 1+2 sauts)
            psi_raw_m,      // 19
            psi_dir,        // 20
            psi_q_cov,      // 21 (couverture directe de motifs rares requete)
            a1_sharp,       // 22
            self_q,         // 23
            head_coh,       // 24
            max_conv_ctx,   // 25
            div,            // 26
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

    let delims = discover_delimiters_neural(model, &p, &bnd.probs, max_gen_c_ext_n);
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
        let graph = build_bipartite_graph(&span_motifs);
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