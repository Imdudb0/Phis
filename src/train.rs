use std::collections::HashSet;
use std::io::{self, Write};

use crate::engine::{
    CandidateSpan, DiffusionCache, GruCache, MoldEval, StructEncCache, assemble_candidate_features,
    boundary_forward, build_diffusion_graph, build_query_features, compute_exact_primitivity,
    compute_internal_irreducibility, cosine_sim, dense_wm_forward, dot, encode_structural_mold,
    evaluate_generative_mold, extract_structural_features, gru_forward, query_focus_forward,
    run_diffusion, scorer_forward, softmax,
};
use crate::model::{
    BND_DIM, D_ATT, D_H, D_S, D_SC, FEAT_DIM, GRU_CAT_DIM, IN_DIM, N_BM, N_DIFF, N_ITER, N_MOLD,
    PhisharpModel, QRY_DIM, STRUCT_DIM, d_softplus, layer_norm_backward, sigmoid, softplus,
};
use crate::primitives::{
    EmergentDelimiters, Perception, Rng, UnitSpan, extract_span_motifs, unit_token_spans,
};

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub seed: u64,
    pub lr: f32,
}

fn scorer_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    feat: &[f32; FEAT_DIM],
    hidden: &[f32],
    d_logit: f32,
    d_feat: &mut [f32; FEAT_DIM],
) {
    grad.b_sc2[0] += d_logit;
    for j in 0..D_SC {
        let h = hidden[j];
        grad.w_sc2[j] += d_logit * h;
        let dh = d_logit * model.w_sc2[j];
        let pre = dh * (1.0 - h * h);
        grad.b_sc1[j] += pre;
        let row = &mut grad.w_sc1[j * FEAT_DIM..(j + 1) * FEAT_DIM];
        let w_row = &model.w_sc1[j * FEAT_DIM..(j + 1) * FEAT_DIM];
        for k in 0..FEAT_DIM {
            row[k] += pre * feat[k];
            d_feat[k] += pre * w_row[k];
        }
    }
}

fn gru_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    p: &Perception,
    cache: &GruCache,
    d_h_final: &[f32],
) {
    let t = p.len;
    let v = p.vocab_size;
    let mut d_h_cur_step = d_h_final.to_vec();
    let mut d_h_prev = vec![0.0f32; t * D_H];
    let mut d_eq_class = vec![0.0f32; v * D_H];
    let mut d_cat_u = vec![0.0f32; GRU_CAT_DIM];
    let mut d_cat_h = vec![0.0f32; GRU_CAT_DIM];
    let mut d_z = vec![0.0f32; D_H];
    let mut d_u = vec![0.0f32; D_H];
    let mut d_r = vec![0.0f32; D_H];
    let mut d_ht = vec![0.0f32; D_H];
    for l in (0..N_ITER).rev() {
        let st = &cache.steps[l];
        let h_prev = &cache.states[l];
        d_h_prev.fill(0.0);
        d_eq_class.fill(0.0);
        for i in 0..t {
            let c = p.classes[i];
            let hc = &h_prev[i * D_H..(i + 1) * D_H];
            let cu = &st.cat_u[i * GRU_CAT_DIM..(i + 1) * GRU_CAT_DIM];
            let u = &st.u[i * D_H..(i + 1) * D_H];
            let r = &st.r[i * D_H..(i + 1) * D_H];
            let ht = &st.htilde[i * D_H..(i + 1) * D_H];
            d_z.fill(0.0);
            layer_norm_backward(
                &d_h_cur_step[i * D_H..(i + 1) * D_H],
                &st.ln[i],
                &model.ln_gamma,
                &mut d_z,
                &mut grad.ln_gamma,
                &mut grad.ln_beta,
            );
            for d in 0..D_H {
                d_h_prev[i * D_H + d] += (1.0 - u[d]) * d_z[d];
                d_u[d] = d_z[d] * (ht[d] - hc[d]) * u[d] * (1.0 - u[d]);
                d_ht[d] = d_z[d] * u[d] * (1.0 - ht[d] * ht[d]);
            }
            d_cat_h.fill(0.0);
            for o in 0..D_H {
                let pre = d_ht[o];
                grad.b_h[o] += pre;
                let gw = &mut grad.w_h[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                let mw = &model.w_h[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                for k in 0..D_H {
                    let ch_k = r[k] * hc[k];
                    gw[k] += pre * ch_k;
                    d_cat_h[k] += pre * mw[k];
                }
                for k in D_H..GRU_CAT_DIM {
                    gw[k] += pre * cu[k];
                    d_cat_h[k] += pre * mw[k];
                }
            }
            for d in 0..D_H {
                d_h_prev[i * D_H + d] += d_cat_h[d] * r[d];
                d_r[d] = d_cat_h[d] * hc[d] * r[d] * (1.0 - r[d]);
            }
            d_cat_u.fill(0.0);
            for o in 0..D_H {
                let du = d_u[o];
                let dr = d_r[o];
                grad.b_u[o] += du;
                grad.b_r[o] += dr;
                let gwu = &mut grad.w_u[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                let gwr = &mut grad.w_r[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                let mwu = &model.w_u[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                let mwr = &model.w_r[o * GRU_CAT_DIM..(o + 1) * GRU_CAT_DIM];
                for k in 0..GRU_CAT_DIM {
                    let ck = cu[k];
                    gwu[k] += du * ck;
                    gwr[k] += dr * ck;
                    d_cat_u[k] += du * mwu[k] + dr * mwr[k];
                }
            }
            for d in 0..D_H {
                let he = cu[3 * D_H + d];
                let d_cur = d_cat_u[d];
                let d_fwd = d_cat_u[D_H + d] + d_cat_h[D_H + d];
                let d_bwd = d_cat_u[2 * D_H + d] + d_cat_h[2 * D_H + d];
                let d_eq_c = d_cat_u[3 * D_H + d] + d_cat_h[3 * D_H + d];
                let d_diff = d_cat_u[4 * D_H + d] + d_cat_h[4 * D_H + d];
                let d_had = d_cat_u[5 * D_H + d] + d_cat_h[5 * D_H + d];
                d_h_prev[i * D_H + d] += d_cur + d_diff + d_had * he;
                if i + 1 < t {
                    d_h_prev[(i + 1) * D_H + d] += d_fwd;
                }
                if i > 0 {
                    d_h_prev[(i - 1) * D_H + d] += d_bwd;
                }
                d_eq_class[c * D_H + d] += d_eq_c - d_diff + d_had * hc[d];
            }
        }
        for i in 0..t {
            let c = p.classes[i];
            let inv = 1.0 / (p.class_counts[c].max(1) as f32);
            for d in 0..D_H {
                d_h_prev[i * D_H + d] += d_eq_class[c * D_H + d] * inv;
            }
        }
        std::mem::swap(&mut d_h_cur_step, &mut d_h_prev);
    }
    let h0 = &cache.states[0];
    for i in 0..t {
        let x = &p.features[i * IN_DIM..(i + 1) * IN_DIM];
        for o in 0..D_H {
            let y = h0[i * D_H + o];
            let pre = d_h_cur_step[i * D_H + o] * (1.0 - y * y);
            grad.b_in[o] += pre;
            let row = &mut grad.w_in[o * IN_DIM..(o + 1) * IN_DIM];
            for k in 0..IN_DIM {
                row[k] += pre * x[k];
            }
        }
    }
}

fn mold_p_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    p: &Perception,
    me: &MoldEval,
    d_c_ext_n: f32,
    d_c_tot: f32,
) {
    if !me.dense_tracked || me.p_hist.len() != N_MOLD + 1 {
        return;
    }
    let t = p.len;
    let l = me.h_end.saturating_sub(me.h_start);
    if t == 0 || l == 0 {
        return;
    }
    let inv_t = 1.0 / (t as f32);
    let inv_ext = 1.0 / (t.saturating_sub(l).max(1) as f32);
    let mut d_p = vec![0.0f32; t * l];
    for i in 0..t {
        let r = me.row_max_idx[i];
        let mut g = d_c_tot * inv_t;
        if i < me.h_start || i >= me.h_end {
            g += d_c_ext_n * inv_ext;
        }
        d_p[i * l + r] += g;
    }
    let mw = &model.mold_p_w;
    let mut d_prev = vec![0.0f32; t * l];
    for step in (0..N_MOLD).rev() {
        let prev = &me.p_hist[step];
        let cur = &me.p_hist[step + 1];
        d_prev.fill(0.0);
        for i in 0..t {
            let ci = p.classes[i];
            for r in 0..l {
                if ci != p.classes[me.h_start + r] {
                    continue;
                }
                let idx = i * l + r;
                let y = cur[idx];
                let pre = d_p[idx] * y * (1.0 - y);
                if pre.abs() <= 1e-12 {
                    continue;
                }
                let sv = prev[idx];
                let (fv, fi) = if i + 1 < t {
                    let ni = (i + 1) * l + ((r + 1) % l);
                    (prev[ni], ni)
                } else if i > 0 {
                    let ni = (i - 1) * l + ((r + l - 1) % l);
                    (prev[ni], ni)
                } else {
                    (sv, idx)
                };
                let (bv, bi) = if i > 0 {
                    let ni = (i - 1) * l + ((r + l - 1) % l);
                    (prev[ni], ni)
                } else if i + 1 < t {
                    let ni = (i + 1) * l + ((r + 1) % l);
                    (prev[ni], ni)
                } else {
                    (sv, idx)
                };
                grad.mold_p_w[0] += pre * sv;
                grad.mold_p_w[1] += pre * fv;
                grad.mold_p_w[2] += pre * bv;
                grad.mold_p_w[3] += pre;
                d_prev[idx] += pre * mw[0];
                d_prev[fi] += pre * mw[1];
                d_prev[bi] += pre * mw[2];
            }
        }
        std::mem::swap(&mut d_p, &mut d_prev);
    }
}

fn f_state_h_backward(
    p: &Perception,
    h_states: &[f32],
    me: &MoldEval,
    d_f_state: f32,
    d_h: &mut [f32],
) {
    if !me.dense_tracked || d_f_state.abs() <= 1e-9 || me.p_hist.len() != N_MOLD + 1 {
        return;
    }
    let t = p.len;
    let l = me.h_end.saturating_sub(me.h_start);
    if t == 0 || l == 0 || me.row_sum.len() != t {
        return;
    }
    let p_cur = &me.p_hist[N_MOLD];
    let inv_t = 1.0 / (t as f32);
    let mut h_hat = [0.0f32; D_H];
    let mut d_h_hat = [0.0f32; D_H];
    let mut d_hi = [0.0f32; D_H];
    for i in 0..t {
        let sm = me.row_sum[i];
        if sm <= 1e-6 {
            continue;
        }
        let inv = 1.0 / sm;
        h_hat.fill(0.0);
        let p_row = &p_cur[i * l..(i + 1) * l];
        for r in 0..l {
            let w = p_row[r] * inv;
            if w <= 1e-6 {
                continue;
            }
            let src = &h_states[(me.h_start + r) * D_H..(me.h_start + r + 1) * D_H];
            for d in 0..D_H {
                h_hat[d] += w * src[d];
            }
        }
        let hi = &h_states[i * D_H..(i + 1) * D_H];
        if cosine_sim(&h_hat, hi) <= 0.0 {
            continue;
        }
        let g = d_f_state * inv_t * me.row_max_val[i];
        d_h_hat.fill(0.0);
        d_hi.fill(0.0);
        cosine_backward(&h_hat, hi, g, &mut d_h_hat, &mut d_hi);
        for d in 0..D_H {
            d_h[i * D_H + d] += d_hi[d];
        }
        for r in 0..l {
            let w = p_row[r] * inv;
            if w <= 1e-6 {
                continue;
            }
            let dst = &mut d_h[(me.h_start + r) * D_H..(me.h_start + r + 1) * D_H];
            for d in 0..D_H {
                dst[d] += w * d_h_hat[d];
            }
        }
    }
}

fn struct_enc_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    sc: &StructEncCache,
    d_cause: &[f32],
    d_eff: &[f32],
) -> [f32; STRUCT_DIM] {
    let mut d_z = [0.0f32; D_S];
    for i in 0..D_S {
        let yc = sc.cause[i];
        let pc = d_cause[i] * (1.0 - yc * yc);
        grad.b_cause[i] += pc;
        let gwc = &mut grad.w_cause[i * D_S..(i + 1) * D_S];
        let mwc = &model.w_cause[i * D_S..(i + 1) * D_S];
        for j in 0..D_S {
            gwc[j] += pc * sc.z[j];
            d_z[j] += pc * mwc[j];
        }
        let ye = sc.eff[i];
        let pe = d_eff[i] * (1.0 - ye * ye);
        grad.b_eff[i] += pe;
        let gwe = &mut grad.w_eff[i * D_S..(i + 1) * D_S];
        let mwe = &model.w_eff[i * D_S..(i + 1) * D_S];
        for j in 0..D_S {
            gwe[j] += pe * sc.z[j];
            d_z[j] += pe * mwe[j];
        }
    }
    let mut d_raw = [0.0f32; STRUCT_DIM];
    for i in 0..D_S {
        let yz = sc.z[i];
        let pz = d_z[i] * (1.0 - yz * yz);
        grad.b_s[i] += pz;
        let gws = &mut grad.w_s[i * STRUCT_DIM..(i + 1) * STRUCT_DIM];
        let mws = &model.w_s[i * STRUCT_DIM..(i + 1) * STRUCT_DIM];
        for j in 0..STRUCT_DIM {
            gws[j] += pz * sc.raw[j];
            d_raw[j] += pz * mws[j];
        }
    }
    d_raw
}

fn cosine_backward(a: &[f32], b: &[f32], d_cos: f32, d_a: &mut [f32], d_b: &mut [f32]) {
    let mut num = 0.0f32;
    let mut na2 = 0.0f32;
    let mut nb2 = 0.0f32;
    for i in 0..a.len() {
        num += a[i] * b[i];
        na2 += a[i] * a[i];
        nb2 += b[i] * b[i];
    }
    let na = (na2 + 1e-8).sqrt();
    let nb = (nb2 + 1e-8).sqrt();
    let inv_nanb = 1.0 / (na * nb);
    let c = num * inv_nanb;
    let inv_na2 = 1.0 / (na2 + 1e-8);
    let inv_nb2 = 1.0 / (nb2 + 1e-8);
    for i in 0..a.len() {
        d_a[i] += d_cos * (b[i] * inv_nanb - c * a[i] * inv_na2);
        d_b[i] += d_cos * (a[i] * inv_nanb - c * b[i] * inv_nb2);
    }
}

fn structural_h_backward(
    h_states: &[f32],
    spans: &[(usize, usize)],
    loc: &[usize],
    d_raw: &[f32; STRUCT_DIM],
    d_h: &mut [f32],
) {
    let ul = loc.len();
    if ul == 0 || spans.len() != ul {
        return;
    }
    if d_raw[17].abs() <= 1e-9 && d_raw[18].abs() <= 1e-9 && d_raw[19].abs() <= 1e-9 {
        return;
    }
    let mut tok_h = vec![0.0f32; ul * D_H];
    for (k, &(s, e)) in spans.iter().enumerate() {
        let inv = 1.0 / (e.saturating_sub(s).max(1) as f32);
        for pos in s..e {
            for d in 0..D_H {
                tok_h[k * D_H + d] += h_states[pos * D_H + d] * inv;
            }
        }
    }
    let mut d_tok_h = vec![0.0f32; ul * D_H];
    let inv_ul = 1.0 / (ul as f32);
    let inv_norm = 1.0 / (2.0 * (D_H as f32).sqrt());

    if d_raw[17].abs() > 1e-9 {
        let mut h_mean = [0.0f32; D_H];
        for k in 0..ul {
            for d in 0..D_H {
                h_mean[d] += tok_h[k * D_H + d];
            }
        }
        for d in 0..D_H {
            h_mean[d] *= inv_ul;
        }
        let mut d_mean = [0.0f32; D_H];
        for k in 0..ul {
            let mut sq = 0.0f32;
            for d in 0..D_H {
                let diff = tok_h[k * D_H + d] - h_mean[d];
                sq += diff * diff;
            }
            let dist = (sq + 1e-8).sqrt();
            let scale = d_raw[17] * inv_ul * inv_norm / dist;
            for d in 0..D_H {
                let g = scale * (tok_h[k * D_H + d] - h_mean[d]);
                d_tok_h[k * D_H + d] += g;
                d_mean[d] -= g;
            }
        }
        for k in 0..ul {
            for d in 0..D_H {
                d_tok_h[k * D_H + d] += d_mean[d] * inv_ul;
            }
        }
    }
    if d_raw[18].abs() > 1e-9 && ul > 1 {
        let inv_adj = 1.0 / ((ul - 1) as f32);
        for k in 0..(ul - 1) {
            let mut sq = 0.0f32;
            for d in 0..D_H {
                let diff = tok_h[(k + 1) * D_H + d] - tok_h[k * D_H + d];
                sq += diff * diff;
            }
            let dist = (sq + 1e-8).sqrt();
            let scale = d_raw[18] * inv_adj * inv_norm / dist;
            for d in 0..D_H {
                let g = scale * (tok_h[(k + 1) * D_H + d] - tok_h[k * D_H + d]);
                d_tok_h[(k + 1) * D_H + d] += g;
                d_tok_h[k * D_H + d] -= g;
            }
        }
    }
    if d_raw[19].abs() > 1e-9 {
        let lv = loc.iter().copied().max().unwrap_or(0) + 1;
        let mut counts = vec![0usize; lv];
        let mut eq_mean = vec![0.0f32; lv * D_H];
        for k in 0..ul {
            let v = loc[k];
            counts[v] += 1;
            for d in 0..D_H {
                eq_mean[v * D_H + d] += tok_h[k * D_H + d];
            }
        }
        for v in 0..lv {
            let inv = 1.0 / (counts[v].max(1) as f32);
            for d in 0..D_H {
                eq_mean[v * D_H + d] *= inv;
            }
        }
        let mut d_eq = vec![0.0f32; lv * D_H];
        for k in 0..ul {
            let v = loc[k];
            let mut sq = 0.0f32;
            for d in 0..D_H {
                let diff = tok_h[k * D_H + d] - eq_mean[v * D_H + d];
                sq += diff * diff;
            }
            let dist = (sq + 1e-8).sqrt();
            let scale = d_raw[19] * inv_ul * inv_norm / dist;
            for d in 0..D_H {
                let g = scale * (tok_h[k * D_H + d] - eq_mean[v * D_H + d]);
                d_tok_h[k * D_H + d] += g;
                d_eq[v * D_H + d] -= g;
            }
        }
        for k in 0..ul {
            let v = loc[k];
            let inv = 1.0 / (counts[v].max(1) as f32);
            for d in 0..D_H {
                d_tok_h[k * D_H + d] += d_eq[v * D_H + d] * inv;
            }
        }
    }
    for (k, &(s, e)) in spans.iter().enumerate() {
        let inv = 1.0 / (e.saturating_sub(s).max(1) as f32);
        for pos in s..e {
            for d in 0..D_H {
                d_h[pos * D_H + d] += d_tok_h[k * D_H + d] * inv;
            }
        }
    }
}

fn boundary_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    feats: &[f32],
    probs: &[f32],
    targets: &[f32],
    h_states: &[f32],
    weight: f32,
    d_h: &mut [f32],
) {
    let t = probs.len();
    if t == 0 {
        return;
    }
    let scale = weight / (t as f32);
    for i in 0..t {
        let g = (probs[i] - targets[i]) * scale;
        grad.b_bnd[0] += g;
        let f = &feats[i * BND_DIM..(i + 1) * BND_DIM];
        for k in 0..BND_DIM {
            grad.w_bnd[k] += g * f[k];
        }
        for d in 0..D_H {
            d_h[i * D_H + d] += g * model.w_bnd[d];
            let dj = g * model.w_bnd[D_H + d];
            let hi = h_states[i * D_H + d];
            match (i > 0, i + 1 < t) {
                (true, true) => {
                    let sl = if hi >= h_states[(i - 1) * D_H + d] {
                        0.5
                    } else {
                        -0.5
                    };
                    let sr = if h_states[(i + 1) * D_H + d] >= hi {
                        0.5
                    } else {
                        -0.5
                    };
                    d_h[i * D_H + d] += dj * (sl - sr);
                    d_h[(i - 1) * D_H + d] -= dj * sl;
                    d_h[(i + 1) * D_H + d] += dj * sr;
                }
                (true, false) => {
                    let sl = if hi >= h_states[(i - 1) * D_H + d] {
                        1.0
                    } else {
                        -1.0
                    };
                    d_h[i * D_H + d] += dj * sl;
                    d_h[(i - 1) * D_H + d] -= dj * sl;
                }
                (false, true) => {
                    let sr = if h_states[(i + 1) * D_H + d] >= hi {
                        1.0
                    } else {
                        -1.0
                    };
                    d_h[(i + 1) * D_H + d] += dj * sr;
                    d_h[i * D_H + d] -= dj * sr;
                }
                (false, false) => {}
            }
        }
    }
}

fn diffusion_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    dc: &DiffusionCache,
    d_pmi_1: &[f32],
    d_pmi_m: &[f32],
    d_conv_2: &[f32],
    d_conv_3: &[f32],
    d_raw_m: &[f32],
    d_dir: &[f32],
) {
    let n = dc.graph.n_units;
    if n <= 1 {
        return;
    }
    let nf = n as f32;
    let k_lin = dc.ch_nodes.len();
    let hw = softplus(model.diff_head_w[0]);
    let hs_gate = sigmoid(model.diff_hop_head_w[0]);
    let beta = softplus(model.diff_bg_beta[0]);
    let conv_beta = softplus(model.diff_conv_beta[0]);
    let damp = softplus(model.diff_damp[0]);

    let mut d_a1 = vec![0.0f32; n];
    let mut d_b1 = vec![0.0f32; n];
    let mut d_am = vec![0.0f32; n];
    let mut d_bm = vec![0.0f32; n];
    let mut d_beta = 0.0f32;
    let mut d_conv_beta = 0.0f32;
    let mut d_damp = 0.0f32;
    let mut d_hw = 0.0f32;
    let mut d_hs = 0.0f32;

    for i in 0..n {
        let dp1 = d_pmi_1[i] * (1.0 - dc.pmi_1[i] * dc.pmi_1[i]);
        let den1 = (dc.b1[i] + 1e-4).sqrt();
        d_a1[i] += dp1 / den1;
        d_beta -= dp1 * dc.b1[i] / den1;
        d_b1[i] += dp1 * (-beta / den1 - 0.5 * dc.raw_pmi_1[i] / (dc.b1[i] + 1e-4));

        let drm = d_raw_m[i] * (1.0 - dc.raw_act_m[i] * dc.raw_act_m[i]);
        d_am[i] += drm * nf;

        let dpm = d_pmi_m[i] * (1.0 - dc.pmi_m[i] * dc.pmi_m[i]);
        let denm = (dc.bm[i] + 1e-4).sqrt();
        d_am[i] += dpm / denm;
        d_beta -= dpm * dc.bm[i] / denm;
        d_bm[i] += dpm * (-beta / denm - 0.5 * dc.raw_pmi_m[i] / (dc.bm[i] + 1e-4));
    }

    let mut d_w1_cols: Vec<Vec<f32>> = dc
        .graph
        .w1_cols
        .iter()
        .map(|v| vec![0.0f32; v.len()])
        .collect();
    let mut d_ws_cols: Vec<Vec<f32>> = dc
        .graph
        .ws_cols
        .iter()
        .map(|v| vec![0.0f32; v.len()])
        .collect();

    if k_lin > 0 {
        let mut d_alpha = vec![0.0f32; k_lin];
        let mut d_gq = vec![0.0f32; n];
        let mut d_f2_n = vec![0.0f32; k_lin * n];
        let mut d_b2_n = vec![0.0f32; n];
        let mut d_f1_n = vec![0.0f32; k_lin * n];
        let mut d_b1_n = vec![0.0f32; n];

        // 1. Convergence 3-saut -> d_f2_n, d_b2_n
        for i in 0..n {
            let d_lin = d_conv_3[i] * (1.0 - dc.conv_3[i] * dc.conv_3[i]) * 4.0;
            if d_lin.abs() <= 1e-12 {
                continue;
            }
            let bi = dc.b2_n[i];
            let den = (bi + 1e-4).sqrt();
            let s1 = dc.s1_2[i];
            for c in 0..k_lin {
                let idx = c * n + i;
                let ec = dc.e2[idx];
                let d_ec = d_lin * 2.0 * (s1 - ec);
                let r = dc.r2[idx];
                let d_sr = 0.5 * (1.0 + r / (r * r + 1e-4).sqrt());
                let d_r = d_ec * d_sr;
                d_f2_n[idx] += d_r / den;
                d_conv_beta -= d_r * dc.alpha[c] * bi / den;
                d_alpha[c] -= d_r * conv_beta * bi / den;
                d_b2_n[i] += d_r * (-conv_beta * dc.alpha[c] / den - 0.5 * r / (bi + 1e-4));
            }
        }

        // 2. Normalisation F2 -> F2_n et B2_h -> B2_n
        let mut d_f2 = vec![0.0f32; k_lin * n];
        for c in 0..k_lin {
            let base = c * n;
            let den_c = dc.f2_den[c];
            if den_c <= 1e-8 {
                continue;
            }
            let ac = dc.alpha[c];
            let mut dot_c = 0.0f32;
            for i in 0..n {
                dot_c += d_f2_n[base + i] * dc.f2_n[base + i];
            }
            let inv_den = 1.0 / den_c;
            for i in 0..n {
                d_f2[base + i] += (d_f2_n[base + i] * ac - dot_c) * inv_den;
            }
            d_alpha[c] += dot_c * (dc.f2_sum[c] / (ac.max(1e-8) * den_c));
        }

        let mut d_b2_h = vec![0.0f32; n];
        if dc.sum_b2_h > 1e-8 {
            let mut dot_b2 = 0.0f32;
            for i in 0..n {
                dot_b2 += d_b2_n[i] * dc.b2_n[i];
            }
            let inv = 1.0 / dc.sum_b2_h;
            for i in 0..n {
                d_b2_h[i] += (d_b2_n[i] - dot_b2) * inv;
            }
        }

        // 3. Propagation F1_n -> F2 et B1_n -> B2_h (ws_cols)
        for c in 0..k_lin {
            let base = c * n;
            for src in 0..n {
                let fs = dc.f1_n[base + src];
                if fs <= 1e-12 {
                    continue;
                }
                for (ei, &(dst, w)) in dc.graph.ws_cols[src].iter().enumerate() {
                    let df = d_f2[base + dst];
                    d_gq[dst] += df * fs * w;
                    let d_u2 = df * dc.g_q[dst];
                    d_ws_cols[src][ei] += d_u2 * fs;
                    d_f1_n[base + src] += d_u2 * w;
                }
            }
        }
        for src in 0..n {
            let ab = dc.b1_n[src];
            if ab <= 1e-12 {
                continue;
            }
            for (ei, &(dst, w)) in dc.graph.ws_cols[src].iter().enumerate() {
                let d_u2b = d_b2_h[dst] * dc.m_not0[dst];
                d_ws_cols[src][ei] += d_u2b * ab;
                d_b1_n[src] += d_u2b * w;
            }
        }

        // 4. Convergence 2-saut -> d_f1_n, d_b1_n
        for i in 0..n {
            let d_lin = d_conv_2[i] * (1.0 - dc.conv_2[i] * dc.conv_2[i]) * 4.0;
            if d_lin.abs() <= 1e-12 {
                continue;
            }
            let bi = dc.b1_n[i];
            let den = (bi + 1e-4).sqrt();
            let s1 = dc.s1_1[i];
            for c in 0..k_lin {
                let idx = c * n + i;
                let ec = dc.e1[idx];
                let d_ec = d_lin * 2.0 * (s1 - ec);
                let r = dc.r1[idx];
                let d_sr = 0.5 * (1.0 + r / (r * r + 1e-4).sqrt());
                let d_r = d_ec * d_sr;
                d_f1_n[idx] += d_r / den;
                d_conv_beta -= d_r * dc.alpha[c] * bi / den;
                d_alpha[c] -= d_r * conv_beta * bi / den;
                d_b1_n[i] += d_r * (-conv_beta * dc.alpha[c] / den - 0.5 * r / (bi + 1e-4));
            }
        }

        // 5. Normalisation F1 -> F1_n et B1_h -> B1_n
        let mut d_f1 = vec![0.0f32; k_lin * n];
        for c in 0..k_lin {
            let base = c * n;
            let den_c = dc.f1_den[c];
            if den_c <= 1e-8 {
                continue;
            }
            let ac = dc.alpha[c];
            let mut dot_c = 0.0f32;
            for i in 0..n {
                dot_c += d_f1_n[base + i] * dc.f1_n[base + i];
            }
            let inv_den = 1.0 / den_c;
            for i in 0..n {
                d_f1[base + i] += (d_f1_n[base + i] * ac - dot_c) * inv_den;
            }
            d_alpha[c] += dot_c * (dc.f1_sum[c] / (ac.max(1e-8) * den_c));
        }

        let mut d_b1_h = vec![0.0f32; n];
        if dc.sum_b1_h > 1e-8 {
            let mut dot_b1 = 0.0f32;
            for i in 0..n {
                dot_b1 += d_b1_n[i] * dc.b1_n[i];
            }
            let inv = 1.0 / dc.sum_b1_h;
            for i in 0..n {
                d_b1_h[i] += (d_b1_n[i] - dot_b1) * inv;
            }
        }

        // 6. Propagation ch_nodes -> F1 et b1 -> B1_h (ws_cols)
        for c in 0..k_lin {
            let src = dc.ch_nodes[c];
            let ac = dc.alpha[c];
            let base = c * n;
            for (ei, &(dst, w)) in dc.graph.ws_cols[src].iter().enumerate() {
                let df = d_f1[base + dst];
                d_gq[dst] += df * ac * w;
                let d_u1 = df * dc.g_q[dst];
                d_alpha[c] += d_u1 * w;
                d_ws_cols[src][ei] += d_u1 * ac;
            }
        }
        for src in 0..n {
            let ab = dc.b1[src];
            if ab <= 1e-12 {
                continue;
            }
            for (ei, &(dst, w)) in dc.graph.ws_cols[src].iter().enumerate() {
                let d_u1b = d_b1_h[dst] * dc.m_not0[dst];
                d_ws_cols[src][ei] += d_u1b * ab;
                d_b1[src] += d_u1b * w;
            }
        }

        // 7. d_alpha et d_gq -> d_a1, d_damp
        for c in 0..k_lin {
            d_a1[dc.ch_nodes[c]] += d_alpha[c];
        }
        for i in 0..n {
            if damp * nf * dc.a1[i] < 20.0 {
                let dg = d_gq[i] * dc.g_q[i];
                d_damp -= dg * nf * dc.a1[i];
                d_a1[i] -= dg * damp * nf;
            }
        }
    }

    let mut d_qh = vec![vec![0.0f32; n]; N_DIFF + 1];
    let mut d_bh = vec![vec![0.0f32; n]; N_DIFF + 1];
    if dc.sum_q1 > 1e-8 {
        let mut dq1_dot = 0.0f32;
        for i in 0..n {
            dq1_dot += d_a1[i] * dc.a1[i];
        }
        let inv = 1.0 / dc.sum_q1;
        for i in 0..n {
            d_qh[1][i] += (d_a1[i] - dq1_dot) * dc.m_not0[i] * inv;
        }
    }
    if dc.sum_b1 > 1e-8 {
        let mut db1_dot = 0.0f32;
        for i in 0..n {
            db1_dot += d_b1[i] * dc.b1[i];
        }
        let inv = 1.0 / dc.sum_b1;
        for i in 0..n {
            d_bh[1][i] += (d_b1[i] - db1_dot) * dc.m_not0[i] * inv;
        }
    }
    let inv_m = 1.0 / ((N_DIFF - 1).max(1) as f32);
    if dc.sum_qm > 1e-8 {
        let mut dqm_dot = 0.0f32;
        for i in 0..n {
            dqm_dot += d_am[i] * dc.am[i];
        }
        let inv = 1.0 / dc.sum_qm;
        for i in 0..n {
            let g = (d_am[i] - dqm_dot) * dc.m_not0[i] * inv * inv_m;
            for step in 2..=N_DIFF {
                d_qh[step][i] += g;
            }
        }
    }
    if dc.sum_bm > 1e-8 {
        let mut dbm_dot = 0.0f32;
        for i in 0..n {
            dbm_dot += d_bm[i] * dc.bm[i];
        }
        let inv = 1.0 / dc.sum_bm;
        for i in 0..n {
            let g = (d_bm[i] - dbm_dot) * dc.m_not0[i] * inv * inv_m;
            for step in 2..=N_DIFF {
                d_bh[step][i] += g;
            }
        }
    }

    // Sauts N_DIFF -> 2 via ws_cols
    for step in (1..N_DIFF).rev() {
        let eta = sigmoid(model.diff_eta[step - 1]);
        let one_m = 1.0 - eta;
        let prev_q = &dc.q_hist[step];
        let prev_bg = &dc.bg_hist[step];
        let (q_lo, q_hi) = d_qh.split_at_mut(step + 1);
        let dq_cur = &q_hi[0];
        let dq_prev = &mut q_lo[step];
        let (b_lo, b_hi) = d_bh.split_at_mut(step + 1);
        let db_cur = &b_hi[0];
        let db_prev = &mut b_lo[step];
        let mut d_eta = 0.0f32;
        for i in 0..n {
            d_eta -= dq_cur[i] * prev_q[i];
            d_eta -= db_cur[i] * prev_bg[i];
            dq_prev[i] += one_m * dq_cur[i];
            db_prev[i] += one_m * db_cur[i];
        }
        for src in 0..n {
            let aq = prev_q[src];
            let ab = prev_bg[src];
            for (ei, &(dst, w)) in dc.graph.ws_cols[src].iter().enumerate() {
                let mq = dq_cur[dst];
                let mb = db_cur[dst];
                d_eta += mq * w * aq + mb * w * ab;
                d_ws_cols[src][ei] += eta * (mq * aq + mb * ab);
                dq_prev[src] += eta * w * mq;
                db_prev[src] += eta * w * mb;
            }
        }
        grad.diff_eta[step - 1] += d_eta * eta * (1.0 - eta);
    }

    // Saut 1 via w1_cols
    for src in 0..n {
        let aq = dc.q_hist[0][src];
        let ab = dc.bg_hist[0][src];
        for (ei, &(dst, _w)) in dc.graph.w1_cols[src].iter().enumerate() {
            d_w1_cols[src][ei] += d_qh[1][dst] * aq + d_bh[1][dst] * ab;
        }
    }

    for src in 0..n {
        let cs1 = dc.graph.col_sums_1[src];
        if cs1 > 1e-8 {
            let mut dot1 = 0.0f32;
            for (ei, &(_, w)) in dc.graph.w1_cols[src].iter().enumerate() {
                dot1 += d_w1_cols[src][ei] * w;
            }
            let inv_cs = 1.0 / cs1;
            for (ei, &(_, _sym_n, head_n)) in dc.graph.cols[src].iter().enumerate() {
                let d_raw = (d_w1_cols[src][ei] - dot1) * inv_cs;
                d_hw += d_raw * head_n;
            }
        }
        let css = dc.graph.col_sums_s[src];
        if css > 1e-8 {
            let mut dots = 0.0f32;
            for (ei, &(_, w)) in dc.graph.ws_cols[src].iter().enumerate() {
                dots += d_ws_cols[src][ei] * w;
            }
            let inv_cs = 1.0 / css;
            for (ei, &(_, _sym_n, head_n)) in dc.graph.cols[src].iter().enumerate() {
                let d_raw = (d_ws_cols[src][ei] - dots) * inv_cs;
                d_hs += d_raw * head_n;
            }
        }
    }

    if dc.max_dir_val > 1e-8 {
        let mut d_raw_dir = vec![0.0f32; n];
        let inv = 1.0 / dc.max_dir_val;
        let mut d_max = 0.0f32;
        for i in 0..n {
            d_raw_dir[i] += d_dir[i] * inv;
            d_max -= d_dir[i] * dc.direct[i] * inv;
        }
        d_raw_dir[dc.max_dir_idx] += d_max;
        for src in 0..n {
            let qs = dc.q_seed[src];
            if qs <= 1e-8 {
                continue;
            }
            for &(dst, _sym_n, head_n) in &dc.graph.cols[src] {
                d_hw += d_raw_dir[dst] * qs * head_n;
            }
        }
    }

    // hs = hw * hs_gate
    d_hw += d_hs * hs_gate;
    let d_hs_gate = d_hs * hw;

    grad.diff_head_w[0] += d_hw * d_softplus(model.diff_head_w[0]);
    grad.diff_hop_head_w[0] += d_hs_gate * hs_gate * (1.0 - hs_gate);
    grad.diff_bg_beta[0] += d_beta * d_softplus(model.diff_bg_beta[0]);
    grad.diff_conv_beta[0] += d_conv_beta * d_softplus(model.diff_conv_beta[0]);
    grad.diff_damp[0] += d_damp * d_softplus(model.diff_damp[0]);
}

fn sample_distinct_bytes(rng: &mut Rng, k: usize) -> Vec<u8> {
    let mut pool: Vec<u8> = (0u8..=255).collect();
    rng.shuffle(&mut pool);
    pool.truncate(k.min(256));
    pool
}

fn step_task_generative(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let mut bytes = Vec::new();
    let motif_len: usize;
    let mut p_off = 0usize;
    loop {
        let r_len = rng.next_f32();
        let ml = if r_len < 0.14 {
            1 + rng.usize_range(2)
        } else if r_len < 0.42 {
            8 + rng.usize_range(9)
        } else {
            2 + rng.usize_range(6)
        };
        let alpha_k = if ml == 1 {
            1
        } else {
            (2 + rng.usize_range(ml)).min(ml)
        };
        let alpha = sample_distinct_bytes(rng, alpha_k);
        let mut motif = Vec::with_capacity(ml);
        let kind = rng.usize_range(5);
        if ml == 4 && kind == 0 {
            motif.extend_from_slice(&[
                alpha[0],
                alpha[0],
                alpha[1 % alpha.len()],
                alpha[1 % alpha.len()],
            ]);
        } else if ml == 3 && kind == 1 {
            motif.extend_from_slice(&[alpha[0], alpha[0], alpha[1 % alpha.len()]]);
        } else if ml == 6 && kind == 2 && alpha.len() >= 2 {
            motif.extend_from_slice(&[alpha[0]; 5]);
            motif.push(alpha[1]);
        } else if ml == 8 && kind == 3 && alpha.len() >= 4 {
            motif.extend_from_slice(&[
                alpha[0], alpha[1], alpha[0], alpha[1], alpha[2], alpha[3], alpha[2], alpha[3],
            ]);
        } else {
            for r in 0..ml {
                if r < alpha.len() && rng.next_f32() < 0.65 {
                    motif.push(alpha[r]);
                } else {
                    motif.push(alpha[rng.usize_range(alpha.len())]);
                }
            }
        }
        let p_tmp = Perception::build(&motif);
        if compute_exact_primitivity(&p_tmp, 0, ml) < 0.5 {
            continue;
        }
        motif_len = ml;
        if rng.next_f32() < 0.18 {
            let np = 1 + rng.usize_range(2);
            let mset: HashSet<u8> = motif.iter().copied().collect();
            for cand in 0u8..=255 {
                let b = cand.wrapping_add(rng.next_u64() as u8);
                if !mset.contains(&b) {
                    bytes.push(b);
                    if bytes.len() >= np {
                        break;
                    }
                }
            }
            p_off = bytes.len();
        }
        let reps = if ml <= 4 {
            2 + rng.usize_range(5)
        } else {
            2 + rng.usize_range(3)
        };
        for _ in 0..reps {
            bytes.extend_from_slice(&motif);
        }
        if ml >= 2 && rng.next_f32() < 0.35 {
            let cut = 1 + rng.usize_range(ml - 1);
            bytes.extend_from_slice(&motif[..cut]);
        }
        if bytes.len() >= 6 && rng.next_f32() < 0.30 {
            let used: HashSet<u8> = bytes.iter().copied().collect();
            for cand in 0u8..=255 {
                let b = cand.wrapping_add(rng.next_u64() as u8);
                if !used.contains(&b) {
                    bytes.push(b);
                    break;
                }
            }
        }
        break;
    }

    let t = bytes.len();
    let p = Perception::build(&bytes);
    let gru = gru_forward(model, &p);
    let h = gru.final_states();
    let bnd = boundary_forward(model, &p, h);

    let mut seen = HashSet::new();
    let mut cands = Vec::new();
    let mut add = |s: usize, e: usize| {
        if s < e && e <= t && seen.insert((s, e)) {
            cands.push(CandidateSpan {
                start: s,
                end: e,
                unit_idx: None,
            });
        }
    };
    let target_start = p_off;
    let target_end = target_start + motif_len;
    add(target_start, target_end);
    if target_start > 0 {
        add(0, motif_len);
    }
    if target_start + 2 * motif_len <= t {
        add(target_start, target_start + 2 * motif_len);
    }
    if target_start + 3 * motif_len <= t {
        add(target_start, target_start + 3 * motif_len);
    }
    if motif_len >= 2 && target_start + 1 + motif_len <= t {
        add(target_start + 1, target_start + 1 + motif_len);
    }
    if motif_len >= 4 && motif_len % 2 == 0 {
        add(target_start, target_start + motif_len / 2);
    }
    if motif_len >= 2 {
        add(target_start, target_start + 1);
        if motif_len >= 3 {
            add(target_start, target_start + motif_len - 1);
            if target_start + motif_len + 1 <= t {
                add(target_start, target_start + motif_len + 1);
            }
        }
    }
    add(0, t);

    let mut molds = Vec::with_capacity(cands.len());
    for &c in &cands {
        molds.push(evaluate_generative_mold(model, &p, h, c.start, c.end, true));
    }
    let (feats, _, _, _) =
        assemble_candidate_features(t, 1, &cands, &molds, &[], h, &[], &[], None, &[]);
    let mut caches = Vec::with_capacity(cands.len());
    let mut logits = Vec::with_capacity(cands.len());
    for f in &feats {
        let sc = scorer_forward(model, f);
        logits.push(sc.logit);
        caches.push(sc);
    }
    let probs = softmax(&logits);
    let loss_ce = -probs[0].max(1e-12).ln();
    let ok = probs[0] == probs.iter().copied().fold(0.0f32, |a, b| a.max(b));

    let mut d_h = vec![0.0f32; t * D_H];
    for i in 0..cands.len() {
        let target_p = if i == 0 { 1.0 } else { 0.0 };
        let d_logit = probs[i] - target_p;
        let mut d_feat = [0.0f32; FEAT_DIM];
        scorer_backward(model, grad, &feats[i], &caches[i].hidden, d_logit, &mut d_feat);
        mold_p_backward(model, grad, &p, &molds[i], d_feat[0], d_feat[1]);
        f_state_h_backward(&p, h, &molds[i], d_feat[3], &mut d_h);
    }

    if t <= 64 {
        let wm = dense_wm_forward(model, &p, h);
        let mut b_target = vec![0.0f32; t * t];
        for i in 0..t {
            for j in 0..t {
                let idx = i * t + j;
                if wm.e_mat[idx] < 0.5 {
                    continue;
                }
                let f_ok = i + 1 < t && j + 1 < t && wm.e_mat[(i + 1) * t + (j + 1)] > 0.5;
                let b_ok = i > 0 && j > 0 && wm.e_mat[(i - 1) * t + (j - 1)] > 0.5;
                if f_ok || b_ok {
                    b_target[idx] = 1.0;
                }
            }
        }
        let n_pairs = (t * t) as f32;
        let inv_np = 0.25 / n_pairs;
        let inv_aux = 0.05 / n_pairs;
        let lam = sigmoid(model.lambda_b[0]);
        let mut d_b = vec![0.0f32; t * t];
        let mut d_q_proj = vec![0.0f32; t * D_ATT];
        let mut d_k_proj = vec![0.0f32; t * D_ATT];
        let inv_sqrt = 1.0 / (D_ATT as f32).sqrt();
        let gamma = model.att_scale[0];
        let mut d_lam = 0.0f32;
        for i in 0..t {
            for j in 0..t {
                let idx = i * t + j;
                let y = b_target[idx];
                let d_m = (wm.m_mat[idx] - y) * inv_np;
                d_lam += d_m * (wm.b_hist[N_BM][idx] - wm.r_mat[idx]);
                d_b[idx] += d_m * lam + (wm.b_hist[N_BM][idx] - y) * inv_aux;
                let d_r = d_m * (1.0 - lam) * wm.r_mat[idx] * (1.0 - wm.r_mat[idx]);
                let s = dot(
                    &wm.q_proj[i * D_ATT..(i + 1) * D_ATT],
                    &wm.k_proj[j * D_ATT..(j + 1) * D_ATT],
                ) * inv_sqrt;
                grad.att_scale[0] += d_r * s;
                grad.att_scale[1] += d_r;
                let ds = d_r * gamma * inv_sqrt;
                for a in 0..D_ATT {
                    d_q_proj[i * D_ATT + a] += ds * wm.k_proj[j * D_ATT + a];
                    d_k_proj[j * D_ATT + a] += ds * wm.q_proj[i * D_ATT + a];
                }
            }
        }
        grad.lambda_b[0] += d_lam * lam * (1.0 - lam);
        for i in 0..t {
            for a in 0..D_ATT {
                let dq = d_q_proj[i * D_ATT + a];
                let dk = d_k_proj[i * D_ATT + a];
                for d in 0..D_H {
                    let hi = h[i * D_H + d];
                    grad.w_q[a * D_H + d] += dq * hi;
                    grad.w_k[a * D_H + d] += dk * hi;
                    d_h[i * D_H + d] +=
                        dq * model.w_q[a * D_H + d] + dk * model.w_k[a * D_H + d];
                }
            }
        }
        let w = &model.bm_w;
        let mut d_b_prev = vec![0.0f32; t * t];
        for k in (0..N_BM).rev() {
            let prev = &wm.b_hist[k];
            let cur = &wm.b_hist[k + 1];
            d_b_prev.fill(0.0);
            for i in 0..t {
                for j in 0..t {
                    let idx = i * t + j;
                    let pre = d_b[idx] * cur[idx] * (1.0 - cur[idx]);
                    if pre.abs() <= 1e-12 {
                        continue;
                    }
                    let e = wm.e_mat[idx];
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
                    grad.bm_w[0] += pre * e;
                    grad.bm_w[1] += pre * b;
                    grad.bm_w[2] += pre * bf;
                    grad.bm_w[3] += pre * bb;
                    grad.bm_w[4] += pre * (e * bf);
                    grad.bm_w[5] += pre * (e * bb);
                    grad.bm_w[6] += pre * (b * (1.0 - bf));
                    grad.bm_w[7] += pre;
                    d_b_prev[idx] += pre * (w[1] + w[6] * (1.0 - bf));
                    if i + 1 < t && j + 1 < t {
                        d_b_prev[(i + 1) * t + (j + 1)] += pre * (w[2] + w[4] * e - w[6] * b);
                    }
                    if i > 0 && j > 0 {
                        d_b_prev[(i - 1) * t + (j - 1)] += pre * (w[3] + w[5] * e);
                    }
                }
            }
            std::mem::swap(&mut d_b, &mut d_b_prev);
        }
    }

    let bnd_targets = vec![0.0f32; t];
    boundary_backward(
        model,
        grad,
        &bnd.feats,
        &bnd.probs,
        &bnd_targets,
        h,
        0.15,
        &mut d_h,
    );
    gru_backward(model, grad, &p, &gru, &d_h);
    (loss_ce, ok)
}

fn step_task_irreducible(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let t = 3 + rng.usize_range(16);
    let bytes = if rng.next_f32() < 0.55 {
        sample_distinct_bytes(rng, t)
    } else if rng.next_f32() < 0.5 {
        let alpha = sample_distinct_bytes(rng, 14);
        let ws = alpha[0];
        let sym = &alpha[1..];
        let mut seq = Vec::new();
        let n_words = 3 + rng.usize_range(4);
        for wi in 0..n_words {
            if wi > 0 {
                seq.push(ws);
            }
            let wl = 2 + rng.usize_range(4);
            for _ in 0..wl {
                seq.push(sym[rng.usize_range(sym.len())]);
            }
        }
        seq
    } else {
        let ur = rng.usize_range(3);
        let alpha = sample_distinct_bytes(rng, (2 + ur).min(t));
        let mut seq = Vec::with_capacity(t);
        for _ in 0..t {
            seq.push(alpha[rng.usize_range(alpha.len())]);
        }
        let p_tmp = Perception::build(&seq);
        if compute_internal_irreducibility(&p_tmp, 0, t) < 0.60 {
            sample_distinct_bytes(rng, t)
        } else {
            seq
        }
    };
    let len = bytes.len();
    let p = Perception::build(&bytes);
    let gru = gru_forward(model, &p);
    let h = gru.final_states();
    let bnd = boundary_forward(model, &p, h);
    let mut seen = HashSet::new();
    let mut cands = Vec::new();
    let mut add = |s: usize, e: usize| {
        if s < e && e <= len && seen.insert((s, e)) {
            cands.push(CandidateSpan {
                start: s,
                end: e,
                unit_idx: None,
            });
        }
    };
    add(0, len);
    add(0, 1);
    if len >= 4 {
        add(0, 2);
        add(0, len / 2);
        add(1, len);
    }
    let mut molds = Vec::with_capacity(cands.len());
    for &c in &cands {
        molds.push(evaluate_generative_mold(model, &p, h, c.start, c.end, true));
    }
    let (feats, _, _, _) =
        assemble_candidate_features(len, 1, &cands, &molds, &[], h, &[], &[], None, &[]);
    let mut caches = Vec::with_capacity(cands.len());
    let mut logits = Vec::with_capacity(cands.len());
    for f in &feats {
        let sc = scorer_forward(model, f);
        logits.push(sc.logit);
        caches.push(sc);
    }
    let probs = softmax(&logits);
    let loss_ce = -probs[0].max(1e-12).ln();
    let ok = probs[0] == probs.iter().copied().fold(0.0f32, |a, b| a.max(b));
    let mut d_h = vec![0.0f32; len * D_H];
    for i in 0..cands.len() {
        let d_logit = probs[i] - if i == 0 { 1.0 } else { 0.0 };
        let mut d_feat = [0.0f32; FEAT_DIM];
        scorer_backward(model, grad, &feats[i], &caches[i].hidden, d_logit, &mut d_feat);
        mold_p_backward(model, grad, &p, &molds[i], d_feat[0], d_feat[1]);
        f_state_h_backward(&p, h, &molds[i], d_feat[3], &mut d_h);
    }
    let bnd_targets = vec![0.0f32; len];
    boundary_backward(
        model,
        grad,
        &bnd.feats,
        &bnd.probs,
        &bnd_targets,
        h,
        0.10,
        &mut d_h,
    );
    gru_backward(model, grad, &p, &gru, &d_h);
    (loss_ce, ok)
}

fn synthesize_prototype(kind: usize, rng: &mut Rng) -> Vec<usize> {
    match kind {
        0 => {
            if rng.next_f32() < 0.5 {
                vec![0, 1, 3, 0, 2, 4]
            } else {
                vec![0, 1, 0, 2, 3, 0, 4]
            }
        }
        1 => {
            let n = 6 + rng.usize_range(3);
            (0..n).collect()
        }
        2 => {
            if rng.next_f32() < 0.5 {
                vec![0, 1, 0, 1, 0, 1, 0, 1]
            } else {
                vec![0, 1, 2, 0, 1, 2, 0, 1, 2]
            }
        }
        3 => {
            let k = 3 + rng.usize_range(2);
            let mut out: Vec<usize> = (0..k).collect();
            if rng.next_f32() < 0.5 {
                out.push(k);
            }
            for i in (0..k).rev() {
                out.push(i);
            }
            out
        }
        4 => {
            let r1 = 3 + rng.usize_range(2);
            let r2 = 2 + rng.usize_range(2);
            let mut out = vec![0usize; r1];
            out.extend(std::iter::repeat_n(1usize, r2));
            out
        }
        5 => vec![0, 1, 2, 3, 0, 1, 4, 5],
        6 => vec![0, 1, 0, 1, 2, 3, 2, 3],
        _ => vec![0; 5 + rng.usize_range(3)],
    }
}

fn realize_sequence(
    pattern: &[usize],
    token_mode: bool,
    ws: u8,
    alpha: &[u8],
    rng: &mut Rng,
) -> Vec<u8> {
    if !token_mode {
        return pattern.iter().map(|&id| alpha[id % alpha.len()]).collect();
    }
    let max_id = pattern.iter().copied().max().unwrap_or(0) + 1;
    let mut used: HashSet<Vec<u8>> = HashSet::new();
    let mut dict: Vec<Vec<u8>> = Vec::with_capacity(max_id);
    for _ in 0..max_id {
        loop {
            let wl = 2 + rng.usize_range(3);
            let mut w = Vec::with_capacity(wl);
            for _ in 0..wl {
                w.push(alpha[rng.usize_range(alpha.len())]);
            }
            if used.insert(w.clone()) {
                dict.push(w);
                break;
            }
        }
    }
    let mut out = Vec::new();
    for (k, &id) in pattern.iter().enumerate() {
        if k > 0 {
            out.push(ws);
        }
        out.extend_from_slice(&dict[id]);
    }
    out
}

fn step_task_structural_analogy(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let n_defs = 3 + rng.usize_range(4);
    let mut protos: Vec<usize> = (0..8).collect();
    rng.shuffle(&mut protos);
    protos.truncate(n_defs);
    let target_def_pos = rng.usize_range(n_defs);
    let target_proto = protos[target_def_pos];
    let token_mode = rng.next_f32() < 0.35;

    let pool = sample_distinct_bytes(rng, 256);
    let rs = pool[0];
    let fs = pool[1];
    let ws = pool[2];
    let sym = &pool[3..];
    let mut sym_cur = 0usize;
    let mut next_alpha = |k: usize| -> Vec<u8> {
        let mut a = Vec::with_capacity(k);
        for _ in 0..k {
            a.push(sym[sym_cur % sym.len()]);
            sym_cur += 1;
        }
        a
    };

    let q_slot = match rng.usize_range(4) {
        0 => 0,
        1 => rng.usize_range(n_defs + 1),
        _ => n_defs,
    };
    let mut bytes = Vec::new();
    let mut units = Vec::new();
    let mut bnd_targets = Vec::new();
    let mut target_unit_idx = 0usize;
    let mut query_unit_idx = 0usize;
    let mut def_idx = 0usize;

    for slot in 0..=n_defs {
        if slot > 0 {
            bytes.push(rs);
            bnd_targets.push(1.0);
        }
        if slot == q_slot {
            let qa = next_alpha(12);
            let pat = synthesize_prototype(target_proto, rng);
            let qbody = realize_sequence(&pat, token_mode, ws, &qa, rng);
            let s = bytes.len();
            bytes.extend_from_slice(&qbody);
            bnd_targets.resize(bytes.len(), 0.0);
            let e = bytes.len();
            query_unit_idx = units.len();
            units.push(UnitSpan {
                start: s,
                end: e,
                body_start: s,
                has_field_sep: false,
            });
        } else {
            let ha = next_alpha(4);
            let ba = next_alpha(12);
            let pat = synthesize_prototype(protos[def_idx], rng);
            let body = realize_sequence(&pat, token_mode, ws, &ba, rng);
            let s = bytes.len();
            bytes.extend_from_slice(&ha);
            bytes.push(fs);
            let bs = bytes.len();
            bytes.extend_from_slice(&body);
            bnd_targets.resize(bytes.len(), 0.0);
            let e = bytes.len();
            if def_idx == target_def_pos {
                target_unit_idx = units.len();
            }
            units.push(UnitSpan {
                start: s,
                end: e,
                body_start: bs,
                has_field_sep: true,
            });
            def_idx += 1;
        }
    }

    let t = bytes.len();
    let n_u = units.len();
    let p = Perception::build(&bytes);
    let gru = gru_forward(model, &p);
    let h = gru.final_states();
    let bnd = boundary_forward(model, &p, h);
    let rs_c = p.classes[bytes.iter().position(|&b| b == rs).unwrap_or(0)];
    let fs_c = p.classes[bytes.iter().position(|&b| b == fs).unwrap_or(0)];
    let ws_c = if token_mode {
        bytes.iter().position(|&b| b == ws).map(|i| p.classes[i])
    } else {
        None
    };
    let delims = EmergentDelimiters {
        record_sep: Some(rs_c),
        field_sep: Some(fs_c),
        word_sep: ws_c,
        edge_trim: vec![false; p.vocab_size],
    };
    let span_motifs = extract_span_motifs(&p, &delims, &units);
    let mut token_data = Vec::with_capacity(n_u);
    let mut s_raws = Vec::with_capacity(n_u);
    let mut s_encs = Vec::with_capacity(n_u);
    for u in &units {
        let (spans, loc) = unit_token_spans(&p, &delims, u);
        let sr = extract_structural_features(&p, h, &spans, &loc);
        s_encs.push(encode_structural_mold(model, &sr));
        s_raws.push(sr);
        token_data.push((spans, loc));
    }
    let qfeats = build_query_features(&units, &s_raws, &s_encs, &bnd.probs, &span_motifs);
    let (_ql, q_probs) = query_focus_forward(model, &qfeats);
    let mut z_eff_q = vec![0.0f32; D_S];
    for i in 0..n_u {
        let w = q_probs[i];
        for d in 0..D_S {
            z_eff_q[d] += w * s_encs[i].eff[d];
        }
    }
    let graph = build_diffusion_graph(&span_motifs);
    let dc = run_diffusion(model, graph, &q_probs);

    let mut cands = Vec::with_capacity(n_u + 1);
    let mut molds = Vec::with_capacity(n_u + 1);
    for (ui, u) in units.iter().enumerate() {
        cands.push(CandidateSpan {
            start: u.start,
            end: u.end,
            unit_idx: Some(ui),
        });
        molds.push(evaluate_generative_mold(model, &p, h, u.start, u.end, false));
    }
    cands.push(CandidateSpan {
        start: 0,
        end: t,
        unit_idx: None,
    });
    molds.push(evaluate_generative_mold(model, &p, h, 0, t, false));

    let (feats, _, _, _) = assemble_candidate_features(
        t,
        n_u,
        &cands,
        &molds,
        &units,
        h,
        &s_encs,
        &z_eff_q,
        Some(&dc),
        &q_probs,
    );
    let mut caches = Vec::with_capacity(cands.len());
    let mut logits = Vec::with_capacity(cands.len());
    for f in &feats {
        let sc = scorer_forward(model, f);
        logits.push(sc.logit);
        caches.push(sc);
    }
    let probs = softmax(&logits);
    let loss_ce = -probs[target_unit_idx].max(1e-12).ln();
    let ok = probs[target_unit_idx] == probs.iter().copied().fold(0.0f32, |a, b| a.max(b));

    let mut d_cause_all = vec![vec![0.0f32; D_S]; n_u];
    let mut d_eff_all = vec![vec![0.0f32; D_S]; n_u];
    let mut d_z_eff_q = vec![0.0f32; D_S];
    for i in 0..cands.len() {
        let d_logit = probs[i] - if i == target_unit_idx { 1.0 } else { 0.0 };
        let mut d_feat = [0.0f32; FEAT_DIM];
        scorer_backward(model, grad, &feats[i], &caches[i].hidden, d_logit, &mut d_feat);
        if let Some(ui) = cands[i].unit_idx {
            cosine_backward(
                &s_encs[ui].cause,
                &z_eff_q,
                d_feat[10],
                &mut d_cause_all[ui],
                &mut d_z_eff_q,
            );
        }
    }
    let mut s_logits = Vec::with_capacity(n_u);
    let mut s_map = Vec::with_capacity(n_u);
    for ui in 0..n_u {
        if ui == query_unit_idx {
            continue;
        }
        s_logits.push(4.0 * cosine_sim(&s_encs[ui].cause, &s_encs[query_unit_idx].eff));
        s_map.push(ui);
    }
    let s_probs = softmax(&s_logits);
    for (k, &ui) in s_map.iter().enumerate() {
        let g = (s_probs[k] - if ui == target_unit_idx { 1.0 } else { 0.0 }) * 0.8 * 4.0;
        cosine_backward(
            &s_encs[ui].cause,
            &s_encs[query_unit_idx].eff,
            g,
            &mut d_cause_all[ui],
            &mut d_eff_all[query_unit_idx],
        );
    }
    for i in 0..n_u {
        for d in 0..D_S {
            d_eff_all[i][d] += d_z_eff_q[d] * q_probs[i];
        }
    }
    let mut d_h = vec![0.0f32; t * D_H];
    for i in 0..n_u {
        let d_raw = struct_enc_backward(model, grad, &s_encs[i], &d_cause_all[i], &d_eff_all[i]);
        structural_h_backward(h, &token_data[i].0, &token_data[i].1, &d_raw, &mut d_h);
    }
    for i in 0..n_u {
        let g = (q_probs[i] - if i == query_unit_idx { 1.0 } else { 0.0 }) * 0.6;
        grad.b_qry[0] += g;
        for k in 0..QRY_DIM {
            grad.w_qry[k] += g * qfeats[i][k];
        }
    }
    boundary_backward(
        model,
        grad,
        &bnd.feats,
        &bnd.probs,
        &bnd_targets,
        h,
        0.5,
        &mut d_h,
    );
    gru_backward(model, grad, &p, &gru, &d_h);
    (loss_ce, ok)
}

fn step_task_multihop_dict(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool, usize) {
    let alpha = sample_distinct_bytes(rng, 22);
    let rs = alpha[0];
    let fs = alpha[1];
    let ws = alpha[2];
    let sym = &alpha[3..];
    let make_word = |rng: &mut Rng, used: &mut HashSet<Vec<u8>>| -> Vec<u8> {
        loop {
            let l = 3 + rng.usize_range(4);
            let mut w = Vec::with_capacity(l);
            for _ in 0..l {
                w.push(sym[rng.usize_range(sym.len())]);
            }
            if used.insert(w.clone()) {
                return w;
            }
        }
    };

    let mut used_words = HashSet::new();
    let n_defs = 9 + rng.usize_range(6);
    let heads: Vec<Vec<u8>> = (0..n_defs).map(|_| make_word(rng, &mut used_words)).collect();
    let stops: Vec<Vec<u8>> = (0..3).map(|_| make_word(rng, &mut used_words)).collect();
    let bridge_terms: Vec<Vec<u8>> = (0..6).map(|_| make_word(rng, &mut used_words)).collect();
    let noise_terms: Vec<Vec<u8>> = (0..20).map(|_| make_word(rng, &mut used_words)).collect();

    let r_mode = rng.next_f32();
    let mode = if r_mode < 0.22 {
        0
    } else if r_mode < 0.44 {
        1
    } else if r_mode < 0.72 {
        2
    } else {
        3
    };
    let use_fs = rng.next_f32() < 0.82;

    let target_def = 0usize;
    let h1 = 1usize;
    let h2 = 2usize;
    let m1 = 3usize;
    let m2 = 4usize;

    let mut def_bodies: Vec<Vec<Vec<u8>>> = vec![Vec::new(); n_defs];
    let query_words: Vec<Vec<u8>>;

    match mode {
        0 => {
            query_words = vec![heads[target_def].clone(), stops[0].clone()];
        }
        1 => {
            let shared = [
                bridge_terms[0].clone(),
                bridge_terms[1].clone(),
                bridge_terms[2].clone(),
            ];
            for w in &shared {
                def_bodies[target_def].push(w.clone());
            }
            query_words = vec![
                shared[0].clone(),
                shared[1].clone(),
                shared[2].clone(),
                stops[0].clone(),
            ];
        }
        2 => {
            def_bodies[h1].push(bridge_terms[0].clone());
            def_bodies[h2].push(bridge_terms[1].clone());
            def_bodies[target_def].push(bridge_terms[0].clone());
            def_bodies[target_def].push(bridge_terms[1].clone());
            def_bodies[5].push(bridge_terms[0].clone());
            def_bodies[6].push(bridge_terms[1].clone());
            if rng.next_f32() < 0.45 {
                def_bodies[m1].push(bridge_terms[2].clone());
                def_bodies[target_def].push(bridge_terms[2].clone());
                query_words = vec![
                    heads[h1].clone(),
                    heads[h2].clone(),
                    heads[m1].clone(),
                    stops[0].clone(),
                ];
            } else {
                query_words = vec![heads[h1].clone(), heads[h2].clone(), stops[0].clone()];
            }
        }
        _ => {
            def_bodies[h1].push(bridge_terms[0].clone());
            def_bodies[m1].push(bridge_terms[0].clone());
            def_bodies[m1].push(bridge_terms[1].clone());
            def_bodies[target_def].push(bridge_terms[1].clone());
            def_bodies[5].push(bridge_terms[0].clone());

            def_bodies[h2].push(bridge_terms[2].clone());
            def_bodies[m2].push(bridge_terms[2].clone());
            def_bodies[m2].push(bridge_terms[3].clone());
            def_bodies[target_def].push(bridge_terms[3].clone());
            def_bodies[6].push(bridge_terms[2].clone());

            query_words = vec![heads[h1].clone(), heads[h2].clone(), stops[0].clone()];
        }
    }

    for d in 0..n_defs {
        let n_sw = 1 + rng.usize_range(2);
        for _ in 0..n_sw {
            def_bodies[d].push(stops[rng.usize_range(stops.len())].clone());
        }
        let n_nt = 2 + rng.usize_range(3);
        for _ in 0..n_nt {
            def_bodies[d].push(noise_terms[rng.usize_range(noise_terms.len())].clone());
        }
        rng.shuffle(&mut def_bodies[d]);
    }

    let mut def_order: Vec<usize> = (0..n_defs).collect();
    rng.shuffle(&mut def_order);
    let q_slot = if use_fs {
        match rng.usize_range(4) {
            0 => 0,
            1 => rng.usize_range(n_defs + 1),
            _ => n_defs,
        }
    } else if rng.next_f32() < 0.70 {
        n_defs
    } else {
        0
    };

    let mut bytes = Vec::new();
    let mut units = Vec::new();
    let mut bnd_targets = Vec::new();
    let mut target_unit_idx = 0usize;
    let mut query_unit_idx = 0usize;
    let mut di = 0usize;
    for slot in 0..=n_defs {
        if slot > 0 {
            bytes.push(rs);
            bnd_targets.push(1.0);
        }
        if slot == q_slot {
            let s = bytes.len();
            for (k, w) in query_words.iter().enumerate() {
                if k > 0 {
                    bytes.push(ws);
                }
                bytes.extend_from_slice(w);
            }
            bnd_targets.resize(bytes.len(), 0.0);
            let e = bytes.len();
            query_unit_idx = units.len();
            units.push(UnitSpan {
                start: s,
                end: e,
                body_start: s,
                has_field_sep: false,
            });
        } else {
            let did = def_order[di];
            di += 1;
            let s = bytes.len();
            bytes.extend_from_slice(&heads[did]);
            let bs = if use_fs {
                bytes.push(ws);
                bytes.push(fs);
                bytes.push(ws);
                bytes.len()
            } else {
                bytes.push(ws);
                s
            };
            for (k, w) in def_bodies[did].iter().enumerate() {
                if k > 0 {
                    bytes.push(ws);
                }
                bytes.extend_from_slice(w);
            }
            bnd_targets.resize(bytes.len(), 0.0);
            let e = bytes.len();
            if did == target_def {
                target_unit_idx = units.len();
            }
            units.push(UnitSpan {
                start: s,
                end: e,
                body_start: bs,
                has_field_sep: use_fs,
            });
        }
    }

    let t = bytes.len();
    let n_u = units.len();
    let p = Perception::build(&bytes);
    let gru = gru_forward(model, &p);
    let h = gru.final_states();
    let bnd = boundary_forward(model, &p, h);
    let rs_c = p.classes[bytes.iter().position(|&b| b == rs).unwrap_or(0)];
    let fs_c = if use_fs {
        bytes.iter().position(|&b| b == fs).map(|i| p.classes[i])
    } else {
        None
    };
    let ws_c = p.classes[bytes.iter().position(|&b| b == ws).unwrap_or(0)];
    let delims = EmergentDelimiters {
        record_sep: Some(rs_c),
        field_sep: fs_c,
        word_sep: Some(ws_c),
        edge_trim: vec![false; p.vocab_size],
    };
    let span_motifs = extract_span_motifs(&p, &delims, &units);
    let mut s_raws = Vec::with_capacity(n_u);
    let mut s_encs = Vec::with_capacity(n_u);
    for u in &units {
        let (spans, loc) = unit_token_spans(&p, &delims, u);
        let sr = extract_structural_features(&p, h, &spans, &loc);
        s_encs.push(encode_structural_mold(model, &sr));
        s_raws.push(sr);
    }
    let qfeats = build_query_features(&units, &s_raws, &s_encs, &bnd.probs, &span_motifs);
    let (_ql, q_probs) = query_focus_forward(model, &qfeats);
    let mut z_eff_q = vec![0.0f32; D_S];
    for i in 0..n_u {
        for d in 0..D_S {
            z_eff_q[d] += q_probs[i] * s_encs[i].eff[d];
        }
    }
    let graph = build_diffusion_graph(&span_motifs);
    let dc = run_diffusion(model, graph, &q_probs);

    let mut cands = Vec::with_capacity(n_u + 1);
    let mut molds = Vec::with_capacity(n_u + 1);
    for (ui, u) in units.iter().enumerate() {
        cands.push(CandidateSpan {
            start: u.start,
            end: u.end,
            unit_idx: Some(ui),
        });
        molds.push(MoldEval {
            c_ext_n: 0.0,
            c_tot: 0.0,
            f_rel: 0.0,
            f_state: 0.0,
            i_irr: 1.0,
            exact_prim: 1.0,
            is_whole: 0.0,
            p_hist: Vec::new(),
            row_sum: Vec::new(),
            row_max_idx: Vec::new(),
            row_max_val: Vec::new(),
            h_start: u.start,
            h_end: u.end,
            dense_tracked: false,
        });
    }
    cands.push(CandidateSpan {
        start: 0,
        end: t,
        unit_idx: None,
    });
    molds.push(MoldEval {
        c_ext_n: 0.0,
        c_tot: 1.0,
        f_rel: 1.0,
        f_state: 1.0,
        i_irr: 1.0,
        exact_prim: 1.0,
        is_whole: 1.0,
        p_hist: Vec::new(),
        row_sum: Vec::new(),
        row_max_idx: Vec::new(),
        row_max_val: Vec::new(),
        h_start: 0,
        h_end: t,
        dense_tracked: false,
    });

    let (feats, _, _, _) = assemble_candidate_features(
        t,
        n_u,
        &cands,
        &molds,
        &units,
        h,
        &s_encs,
        &z_eff_q,
        Some(&dc),
        &q_probs,
    );
    let mut caches = Vec::with_capacity(cands.len());
    let mut logits = Vec::with_capacity(cands.len());
    for f in &feats {
        let sc = scorer_forward(model, f);
        logits.push(sc.logit);
        caches.push(sc);
    }
    let probs = softmax(&logits);
    let loss_ce = -probs[target_unit_idx].max(1e-12).ln();
    let ok = probs[target_unit_idx] == probs.iter().copied().fold(0.0f32, |a, b| a.max(b));

    let mut d_pmi_1 = vec![0.0f32; n_u];
    let mut d_pmi_m = vec![0.0f32; n_u];
    let mut d_conv_2 = vec![0.0f32; n_u];
    let mut d_conv_3 = vec![0.0f32; n_u];
    let mut d_raw_m = vec![0.0f32; n_u];
    let mut d_dir = vec![0.0f32; n_u];
    for i in 0..cands.len() {
        let d_logit = probs[i] - if i == target_unit_idx { 1.0 } else { 0.0 };
        let mut d_feat = [0.0f32; FEAT_DIM];
        scorer_backward(model, grad, &feats[i], &caches[i].hidden, d_logit, &mut d_feat);
        if let Some(ui) = cands[i].unit_idx {
            d_pmi_1[ui] += d_feat[11];
            d_pmi_m[ui] += d_feat[12];
            d_conv_2[ui] += d_feat[13];
            d_conv_3[ui] += d_feat[14];
            d_raw_m[ui] += d_feat[15];
            d_dir[ui] += d_feat[16];
        }
    }

    let mut aux_logits = Vec::with_capacity(n_u);
    let mut aux_map = Vec::with_capacity(n_u);
    for ui in 0..n_u {
        if ui == query_unit_idx {
            continue;
        }
        let s = match mode {
            0 | 1 => dc.pmi_1[ui],
            2 => dc.conv_2[ui],
            _ => dc.conv_3[ui],
        };
        aux_logits.push(6.0 * s);
        aux_map.push(ui);
    }
    let aux_probs = softmax(&aux_logits);
    for (k, &ui) in aux_map.iter().enumerate() {
        let g = (aux_probs[k] - if ui == target_unit_idx { 1.0 } else { 0.0 }) * 0.45 * 6.0;
        match mode {
            0 | 1 => d_pmi_1[ui] += g,
            2 => d_conv_2[ui] += g,
            _ => d_conv_3[ui] += g,
        }
    }

    diffusion_backward(
        model, grad, &dc, &d_pmi_1, &d_pmi_m, &d_conv_2, &d_conv_3, &d_raw_m, &d_dir,
    );
    for i in 0..n_u {
        let g = (q_probs[i] - if i == query_unit_idx { 1.0 } else { 0.0 }) * 0.6;
        grad.b_qry[0] += g;
        for k in 0..QRY_DIM {
            grad.w_qry[k] += g * qfeats[i][k];
        }
    }
    let mut d_h = vec![0.0f32; t * D_H];
    boundary_backward(
        model,
        grad,
        &bnd.feats,
        &bnd.probs,
        &bnd_targets,
        h,
        0.5,
        &mut d_h,
    );
    gru_backward(model, grad, &p, &gru, &d_h);
    (loss_ce, ok, mode)
}

pub fn train_model(cfg: &TrainConfig) -> PhisharpModel {
    let mut rng = Rng::new(cfg.seed);
    let mut model = PhisharpModel::init_random(cfg.seed ^ 0xA5A5_5A5A_1234_5678);
    let n_params = model.param_count();
    let mut w_flat = model.to_flat();
    let mut m_flat = vec![0.0f32; n_params];
    let mut v_flat = vec![0.0f32; n_params];
    let mut grad = PhisharpModel::zeros();
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let mut b1_pow = 1.0f32;
    let mut b2_pow = 1.0f32;
    let mut loss_acc = [0.0f32; 4];
    let mut ok_acc = [0usize; 4];
    let mut cnt_acc = [0usize; 4];
    let mut hop_ok = [0usize; 4];
    let mut hop_cnt = [0usize; 4];
    let log_every = (cfg.steps / 10).max(1);

    for step in 1..=cfg.steps {
        grad.zero_out();
        for family in 0..4 {
            let (loss, ok) = match family {
                0 => step_task_generative(&model, &mut grad, &mut rng),
                1 => step_task_irreducible(&model, &mut grad, &mut rng),
                2 => step_task_structural_analogy(&model, &mut grad, &mut rng),
                _ => {
                    let (l, o, md) = step_task_multihop_dict(&model, &mut grad, &mut rng);
                    hop_cnt[md] += 1;
                    if o {
                        hop_ok[md] += 1;
                    }
                    (l, o)
                }
            };
            loss_acc[family] += loss;
            if ok {
                ok_acc[family] += 1;
            }
            cnt_acc[family] += 1;
        }
        let mut g_flat = grad.to_flat();
        let mut norm_sq = 0.0f32;
        for g in &mut g_flat {
            if !g.is_finite() {
                *g = 0.0;
            } else {
                *g *= 0.25;
                norm_sq += *g * *g;
            }
        }
        let norm = norm_sq.sqrt();
        let max_norm = 5.0f32;
        if norm > max_norm {
            let scale = max_norm / norm;
            for g in &mut g_flat {
                *g *= scale;
            }
        }
        let prog = (step as f32) / (cfg.steps as f32);
        let lr_t = cfg.lr * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
        b1_pow *= b1;
        b2_pow *= b2;
        let inv_b1 = 1.0 / (1.0 - b1_pow);
        let inv_b2 = 1.0 / (1.0 - b2_pow);
        for i in 0..n_params {
            let g = g_flat[i];
            m_flat[i] = b1 * m_flat[i] + (1.0 - b1) * g;
            v_flat[i] = b2 * v_flat[i] + (1.0 - b2) * g * g;
            let mh = m_flat[i] * inv_b1;
            let vh = v_flat[i] * inv_b2;
            w_flat[i] -= lr_t * mh / (vh.max(0.0).sqrt() + eps);
        }
        let _ = model.from_flat(&w_flat);
        if step % log_every == 0 || step == cfg.steps {
            let fmt_f = |f: usize| -> (f32, f32) {
                let c = cnt_acc[f].max(1) as f32;
                (loss_acc[f] / c, (ok_acc[f] as f32) / c)
            };
            let pct_h = |m: usize| -> f32 {
                (hop_ok[m] as f32) * 100.0 / (hop_cnt[m].max(1) as f32)
            };
            let (l0, a0) = fmt_f(0);
            let (l1, a1) = fmt_f(1);
            let (l2, a2) = fmt_f(2);
            let (l3, a3) = fmt_f(3);
            let _ = writeln!(
                io::stderr(),
                "[train {step:>4}/{}] lr={:.5} | gen={:.3}({:.0}%) irr={:.3}({:.0}%) ana={:.3}({:.0}%) hop={:.3}({:.0}%) [h0:{:.0} h1:{:.0} h2:{:.0} h3:{:.0}]",
                cfg.steps,
                lr_t,
                l0,
                a0 * 100.0,
                l1,
                a1 * 100.0,
                l2,
                a2 * 100.0,
                l3,
                a3 * 100.0,
                pct_h(0),
                pct_h(1),
                pct_h(2),
                pct_h(3),
            );
            loss_acc = [0.0; 4];
            ok_acc = [0; 4];
            cnt_acc = [0; 4];
            hop_ok = [0; 4];
            hop_cnt = [0; 4];
        }
    }
    model
}