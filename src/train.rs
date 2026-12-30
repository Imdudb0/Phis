use std::collections::HashSet;
use std::io::{self, Write};
use crate::engine::{
    BipartiteGraph, BipartiteStepCache, CandidateSpan, DiffusionCache, FieldCache, GruCache,
    MoldEval, RoleCache, StructEncCache, abduce, assemble_candidate_features, boundary_forward,
    build_bipartite_graph, build_query_features, compute_exact_primitivity,
    compute_internal_irreducibility, cosine_sim, dense_wm_forward, dot, encode_structural_mold,
    evaluate_generative_mold, extract_structural_features, field_forward, gru_forward,
    query_focus_forward, role_forward, run_diffusion, scorer_forward, softmax,
};
use crate::model::{
    BND_DIM, D_ATT, D_H, D_ROLE, D_S, D_SC, D_S_HID, FEAT_DIM, FLD_DIM, GRU_CAT_DIM, IN_DIM,
    N_BM, N_DIFF, N_ITER, N_MOLD, PhisharpModel, QRY_DIM, ROLE_DIM, STRUCT_DIM, d_softplus,
    layer_norm_backward, sigmoid, softplus,
};
use crate::primitives::{
    EmergentDelimiters, Perception, Rng, UnitSpan, extract_class_role_features,
    extract_field_features, extract_span_motifs, unit_token_spans,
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
    d_col_ext: f32,
    d_seam: f32,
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
    if d_col_ext.abs() > 1e-12 && me.col_max_idx.len() == l {
        let inv_l = d_col_ext / (l as f32);
        for r in 0..l {
            let i = me.col_max_idx[r];
            d_p[i * l + r] += inv_l;
        }
    }
    if d_seam.abs() > 1e-12 && !me.seam_pairs.is_empty() {
        let p_fin = &me.p_hist[N_MOLD];
        let scale = d_seam / (me.seam_pairs.len() as f32);
        for (k, &i) in me.seam_pairs.iter().enumerate() {
            let r = me.seam_max_r[k];
            let r1 = (r + 1) % l;
            let idx0 = i * l + r;
            let idx1 = (i + 1) * l + r1;
            d_p[idx0] += scale * p_fin[idx1];
            d_p[idx1] += scale * p_fin[idx0];
        }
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
    let mut d_hid = [0.0f32; D_S_HID];
    for i in 0..D_S {
        let yz = sc.z[i];
        let pz = d_z[i] * (1.0 - yz * yz);
        grad.b_s2[i] += pz;
        let gws = &mut grad.w_s2[i * D_S_HID..(i + 1) * D_S_HID];
        let mws = &model.w_s2[i * D_S_HID..(i + 1) * D_S_HID];
        for j in 0..D_S_HID {
            gws[j] += pz * sc.hid[j];
            d_hid[j] += pz * mws[j];
        }
    }
    let mut d_raw = [0.0f32; STRUCT_DIM];
    for i in 0..D_S_HID {
        let yh = sc.hid[i];
        let ph = d_hid[i] * (1.0 - yh * yh);
        grad.b_s1[i] += ph;
        let gws = &mut grad.w_s1[i * STRUCT_DIM..(i + 1) * STRUCT_DIM];
        let mws = &model.w_s1[i * STRUCT_DIM..(i + 1) * STRUCT_DIM];
        for j in 0..STRUCT_DIM {
            gws[j] += ph * sc.raw[j];
            d_raw[j] += ph * mws[j];
        }
    }
    d_raw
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
    if d_raw[17].abs() <= 1e-9
        && d_raw[18].abs() <= 1e-9
        && d_raw[19].abs() <= 1e-9
        && d_raw[23].abs() <= 1e-9
    {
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
    if d_raw[19].abs() > 1e-9 || d_raw[23].abs() > 1e-9 {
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
        let mut max_k = 0usize;
        let mut max_dist = -1.0f32;
        let mut dists = vec![0.0f32; ul];
        for k in 0..ul {
            let v = loc[k];
            let mut sq = 0.0f32;
            for d in 0..D_H {
                let diff = tok_h[k * D_H + d] - eq_mean[v * D_H + d];
                sq += diff * diff;
            }
            let dist = (sq + 1e-8).sqrt();
            dists[k] = dist;
            if dist > max_dist {
                max_dist = dist;
                max_k = k;
            }
        }
        let mut d_eq = vec![0.0f32; lv * D_H];
        for k in 0..ul {
            let v = loc[k];
            let mut coeff = d_raw[19] * inv_ul;
            if k == max_k {
                coeff += d_raw[23];
            }
            if coeff.abs() <= 1e-12 {
                continue;
            }
            let scale = coeff * inv_norm / dists[k];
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
    probs: &[[f32; 3]],
    targets: &[[f32; 3]],
    h_states: &[f32],
    weight: f32,
    d_h: &mut [f32],
) {
    let t = probs.len();
    if t == 0 {
        return;
    }
    // Ponderation equilibree par canal pour compenser la rarete des separateurs
    let mut pos_cnt = [0.0f32; 3];
    for tg in targets {
        for ch in 0..3 {
            if tg[ch] > 0.5 {
                pos_cnt[ch] += 1.0;
            }
        }
    }
    let tf = t as f32;
    let base_scale = weight / (3.0 * tf);
    for i in 0..t {
        let f = &feats[i * BND_DIM..(i + 1) * BND_DIM];
        for ch in 0..3 {
            let pos_w = if targets[i][ch] > 0.5 && pos_cnt[ch] > 0.0 {
                (tf / (4.0 * pos_cnt[ch])).clamp(1.0, 20.0)
            } else {
                1.0
            };
            let g = (probs[i][ch] - targets[i][ch]) * base_scale * pos_w;
            grad.b_bnd[ch] += g;
            let gw = &mut grad.w_bnd[ch * BND_DIM..(ch + 1) * BND_DIM];
            let mw = &model.w_bnd[ch * BND_DIM..(ch + 1) * BND_DIM];
            for k in 0..BND_DIM {
                gw[k] += g * f[k];
            }
            for d in 0..D_H {
                d_h[i * D_H + d] += g * mw[d];
                let dj = g * mw[D_H + d];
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
}

fn role_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    cache: &RoleCache,
    targets: &[usize],
    weight: f32,
) {
    let v = targets.len();
    if v == 0 {
        return;
    }
    let vf = v as f32;
    let mut sum_w = 0.0f32;
    let mut cls_w = vec![1.0f32; v];
    for i in 0..v {
        cls_w[i] = if targets[i] == 0 { 1.0 } else { (vf * 0.45).clamp(2.0, 14.0) };
        sum_w += cls_w[i];
    }
    let scale = weight / sum_w.max(1.0);
    for i in 0..v {
        let f = &cache.feats[i];
        let hid = &cache.hidden[i];
        let pr = &cache.probs[i];
        let mut d_hid = [0.0f32; D_ROLE];
        for k in 0..3 {
            let g = (pr[k] - if targets[i] == k { 1.0 } else { 0.0 }) * scale * cls_w[i];
            grad.b_role2[k] += g;
            let gw = &mut grad.w_role2[k * D_ROLE..(k + 1) * D_ROLE];
            let mw = &model.w_role2[k * D_ROLE..(k + 1) * D_ROLE];
            for j in 0..D_ROLE {
                gw[j] += g * hid[j];
                d_hid[j] += g * mw[j];
            }
        }
        for j in 0..D_ROLE {
            let pre = d_hid[j] * (1.0 - hid[j] * hid[j]);
            grad.b_role1[j] += pre;
            let gw = &mut grad.w_role1[j * ROLE_DIM..(j + 1) * ROLE_DIM];
            for m in 0..ROLE_DIM {
                gw[m] += pre * f[m];
            }
        }
    }
}

fn field_backward(
    grad: &mut PhisharpModel,
    cache: &FieldCache,
    target_fs: Option<usize>,
    weight: f32,
) {
    let v = cache.probs.len();
    if v == 0 {
        return;
    }
    let vf = v as f32;
    let pos_w = (vf * 0.45).clamp(2.0, 14.0);
    let mut sum_w = 0.0f32;
    for c in 0..v {
        sum_w += if Some(c) == target_fs { pos_w } else { 1.0 };
    }
    let scale = weight / sum_w.max(1.0);
    for c in 0..v {
        let is_fs = Some(c) == target_fs;
        let t = if is_fs { 1.0 } else { 0.0 };
        let w = if is_fs { pos_w } else { 1.0 };
        let g = (cache.probs[c] - t) * scale * w;
        grad.b_fld[0] += g;
        for k in 0..FLD_DIM {
            grad.w_fld[k] += g * cache.feats[c][k];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bip_prop_backward(
    graph: &BipartiteGraph,
    wm: &[f32],
    sp_m: &[f32],
    r_arr: &[f32],
    z_arr: &[f32],
    x: &[f32],
    cache: &BipartiteStepCache,
    d_out: &[f32],
    d_wm: &mut [f32],
    d_sp_m: &mut [f32],
    d_r_arr: &mut [f32],
    d_z_arr: &mut [f32],
    d_x: &mut [f32],
) {
    let n = graph.n_units;
    let mut d_acc = vec![0.0f32; n];
    for i in 0..n {
        let zi = z_arr[i];
        if zi > 1e-12 {
            d_acc[i] = d_out[i] / zi;
            d_z_arr[i] -= d_out[i] * cache.na[i] / zi;
        }
    }
    let hop1 = cache.hop1;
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
            let mut sum_atf = 0.0f32;
            let mut sum_ab = 0.0f32;
            let mut sum_ah = 0.0f32;
            for p in &m.posts {
                let xu = x[p.unit];
                let d_btf = p.btf;
                let d_htf = p.htf;
                let d_tf = p.tf;
                let val_tf = d_tf * (s_tf - xu * d_tf);
                let val_bh = d_htf * (s_b - xu * d_btf);
                let val_hb = d_btf * (s_h - xu * d_htf);
                let val_hh = d_htf * (s_h - xu * d_htf);
                let term = if hop1 {
                    val_tf + r * val_bh + sp * val_hb + (sp - 1.0) * val_hh
                } else {
                    val_tf + r * val_bh + sp * (val_hb + val_hh)
                };
                if term > 0.0 {
                    let da = d_acc[p.unit];
                    let g = da * w;
                    d_wm[mi] += da * term;
                    d_r_arr[mi] += g * val_bh;
                    d_sp_m[mi] += g * (val_hb + val_hh);
                    sum_atf += g * d_tf;
                    sum_ab += g * r * d_htf;
                    if hop1 {
                        sum_ah += g * (sp * d_btf + (sp - 1.0) * d_htf);
                    } else {
                        sum_ah += g * sp * (d_btf + d_htf);
                    }
                    // Correction exacte de la soustraction du terme diagonal p==p
                    let self_c = d_tf * d_tf
                        + r * d_htf * d_btf
                        + if hop1 {
                            sp * d_btf * d_htf + (sp - 1.0) * d_htf * d_htf
                        } else {
                            sp * (d_btf * d_htf + d_htf * d_htf)
                        };
                    d_x[p.unit] -= g * self_c;
                }
            }
            for p in &m.posts {
                if x[p.unit] > 1e-12 {
                    d_x[p.unit] += sum_atf * p.tf + sum_ab * p.btf + sum_ah * p.htf;
                }
            }
        } else {
            let mut sum_atf = 0.0f32;
            for p in &m.posts {
                let xu = x[p.unit];
                let d_tf = p.tf;
                let term = d_tf * (s_tf - xu * d_tf);
                if term > 0.0 {
                    let da = d_acc[p.unit];
                    let g = da * w;
                    d_wm[mi] += da * term;
                    sum_atf += g * d_tf;
                    d_x[p.unit] -= g * d_tf * d_tf;
                }
            }
            for p in &m.posts {
                if x[p.unit] > 1e-12 {
                    d_x[p.unit] += sum_atf * p.tf;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn diffusion_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    dc: &DiffusionCache,
    d_pmi_1: &[f32],
    d_pmi_m: &[f32],
    d_conv_2: &[f32],
    d_conv_3: &[f32],
    d_conv_cum: &[f32],
    d_raw_m: &[f32],
    d_dir: &[f32],
    d_q_cov: &[f32],
) {
    let n = dc.graph.n_units;
    let m_len = dc.graph.motifs.len();
    if n <= 1 || m_len == 0 {
        return;
    }
    let nf = n as f32;
    let k_lin = dc.ch_nodes.len();
    let idf_exp = 0.5 + softplus(model.diff_idf_exp[0]);
    let hw = softplus(model.diff_head_w[0]);
    let hs_gate = sigmoid(model.diff_hop_head_w[0]);
    let beta = softplus(model.diff_bg_beta[0]);
    let damp_thr = softplus(model.diff_damp_thr[0]);
    let ab_thr = softplus(model.diff_ab_thr[0]);
    let conv_gain = softplus(model.diff_conv_gain[0]);

    let mut d_wm = vec![0.0f32; m_len];
    let mut d_sp_m = vec![0.0f32; m_len];
    let mut d_r1_arr = vec![0.0f32; m_len];
    let mut d_rs_arr = vec![0.0f32; m_len];
    let mut d_z1 = vec![0.0f32; n];
    let mut d_zs = vec![0.0f32; n];

    let mut d_a1 = vec![0.0f32; n];
    let mut d_b1 = vec![0.0f32; n];
    let mut d_am = vec![0.0f32; n];
    let mut d_bm = vec![0.0f32; n];
    let mut d_beta = 0.0f32;
    let mut d_damp_thr = 0.0f32;
    let mut d_ab_thr = 0.0f32;
    let mut d_conv_gain = 0.0f32;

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

    // Adjoint exact des trois convergences multi-lignees
    if k_lin > 0 {
        let mut d_alpha = vec![0.0f32; k_lin];
        let mut d_f1_n = vec![vec![0.0f32; n]; k_lin];
        let mut d_f2_n = vec![vec![0.0f32; n]; k_lin];
        let mut d_gq = vec![0.0f32; n];

        let mut bwd_conv =
            |cv: &[f32], d_cv: &[f32], fmat: &[Vec<f32>], s1v: &[f32], d_fmat: &mut [Vec<f32>]| {
                for i in 0..n {
                    if d_cv[i].abs() <= 1e-12 {
                        continue;
                    }
                    let mut p2 = 0.0f32;
                    for c in 0..k_lin {
                        let v = dc.alpha[c] * fmat[c][i];
                        p2 += v * v;
                    }
                    let disc = (s1v[i] * s1v[i] - p2).max(0.0);
                    let rt = disc.sqrt();
                    if rt <= 1e-7 {
                        continue;
                    }
                    let dt = d_cv[i] * (1.0 - cv[i] * cv[i]);
                    d_conv_gain += dt * rt;
                    let d_disc = dt * conv_gain * 0.5 / rt;
                    for c in 0..k_lin {
                        let v = dc.alpha[c] * fmat[c][i];
                        let dv = d_disc * 2.0 * (s1v[i] - v);
                        d_alpha[c] += dv * fmat[c][i];
                        d_fmat[c][i] += dv * dc.alpha[c];
                    }
                }
            };

        let mut d_fcum_n = vec![vec![0.0f32; n]; k_lin];
        bwd_conv(&dc.conv_2, d_conv_2, &dc.f1_n, &dc.s1_2, &mut d_f1_n);
        bwd_conv(&dc.conv_3, d_conv_3, &dc.f2_n, &dc.s1_3, &mut d_f2_n);
        bwd_conv(&dc.conv_cum, d_conv_cum, &dc.fcum_n, &dc.s1_cum, &mut d_fcum_n);
        for c in 0..k_lin {
            for i in 0..n {
                d_f1_n[c][i] += d_fcum_n[c][i];
                d_f2_n[c][i] += d_fcum_n[c][i];
            }
        }

        // Adjoint des 2e sauts par canal (y compris anti-backtrack relatif)
        for c in 0..k_lin {
            let den2 = dc.f2_den[c];
            let mut dot2 = 0.0f32;
            for i in 0..n {
                dot2 += d_f2_n[c][i] * dc.f2_n[c][i];
            }
            let inv2 = 1.0 / den2;
            let mut d_pr2 = vec![0.0f32; n];
            let mut d_gc = vec![0.0f32; n];
            for i in 0..n {
                let du = (d_f2_n[c][i] - dot2) * inv2;
                d_pr2[i] = du * dc.gc_all[c][i];
                d_gc[i] = du * dc.f2_raw[c][i];
            }
            let mut d_f1_from_prop = vec![0.0f32; n];
            bip_prop_backward(
                &dc.graph,
                &dc.wm,
                &dc.sp_m,
                &dc.r1_arr.iter().zip(dc.rs_arr.iter()).map(|(_, &r)| r).collect::<Vec<_>>(),
                &dc.zs,
                &dc.f1_n[c],
                &dc.f2_caches[c],
                &d_pr2,
                &mut d_wm,
                &mut d_sp_m,
                &mut d_rs_arr,
                &mut d_zs,
                &mut d_f1_from_prop,
            );
            for i in 0..n {
                d_f1_n[c][i] += d_f1_from_prop[i];
            }
            let mv_safe = dc.mx1_all[c].max(1e-8);
            let mut d_mv = 0.0f32;
            for i in 0..n {
                let sig = sigmoid(dc.gc_raw_all[c][i]);
                d_gq[i] += d_gc[i] * sig;
                let d_gr = d_gc[i] * dc.g_q[i] * sig * (1.0 - sig) * 8.0;
                d_ab_thr += d_gr;
                d_f1_n[c][i] -= d_gr / mv_safe;
                d_mv += d_gr * dc.f1_n[c][i] / (mv_safe * mv_safe);
            }
            if dc.mx1_all[c] > 1e-8 {
                d_f1_n[c][dc.mx1_idx_all[c]] += d_mv;
            }
        }

        // Adjoint des 1ers sauts par canal
        let mut seed_c = vec![0.0f32; n];
        let mut dummy_dx = vec![0.0f32; n];
        for c in 0..k_lin {
            let den1 = dc.f1_den[c];
            let mut dot1 = 0.0f32;
            for i in 0..n {
                dot1 += d_f1_n[c][i] * dc.f1_n[c][i];
            }
            let inv1 = 1.0 / den1;
            let mut d_pr1 = vec![0.0f32; n];
            for i in 0..n {
                let du = (d_f1_n[c][i] - dot1) * inv1;
                d_pr1[i] = du * dc.g_q[i];
                d_gq[i] += du * dc.f1_raw[c][i];
            }
            seed_c.fill(0.0);
            seed_c[dc.ch_nodes[c]] = 1.0;
            dummy_dx.fill(0.0);
            bip_prop_backward(
                &dc.graph,
                &dc.wm,
                &dc.sp_m,
                &dc.rs_arr,
                &dc.zs,
                &seed_c,
                &dc.f1_caches[c],
                &d_pr1,
                &mut d_wm,
                &mut d_sp_m,
                &mut d_rs_arr,
                &mut d_zs,
                &mut dummy_dx,
            );
            d_a1[dc.ch_nodes[c]] += d_alpha[c];
        }

        // Adjoint de l'amortissement relatif g_q(a1)
        let mx_safe = dc.mx_a1.max(1e-8);
        let mut d_mx_a1 = 0.0f32;
        for i in 0..n {
            let sig = sigmoid(dc.g_raw[i]);
            let d_gr = d_gq[i] * dc.m_not0[i] * sig * (1.0 - sig) * 8.0;
            d_damp_thr += d_gr;
            d_a1[i] -= d_gr / mx_safe;
            d_mx_a1 += d_gr * dc.a1[i] / (mx_safe * mx_safe);
        }
        if dc.mx_a1 > 1e-8 {
            d_a1[dc.mx_a1_idx] += d_mx_a1;
        }
    }

    // Adjoint de a1, b1, am, bm vers q_hist, bg_hist
    let mut d_qh = vec![vec![0.0f32; n]; N_DIFF + 1];
    let mut d_bh = vec![vec![0.0f32; n]; N_DIFF + 1];
    if dc.sum_q1 > 1e-12 {
        let mut dq1_dot = 0.0f32;
        for i in 0..n {
            dq1_dot += d_a1[i] * dc.a1[i];
        }
        let inv = 1.0 / dc.sum_q1;
        for i in 0..n {
            d_qh[1][i] += (d_a1[i] - dq1_dot) * dc.m_not0[i] * inv;
        }
    }
    if dc.sum_b1 > 1e-12 {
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
    if dc.sum_qm > 1e-12 {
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
    if dc.sum_bm > 1e-12 {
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

    // Adjoint temporel de la diffusion
    for step in (1..N_DIFF).rev() {
        let eta = sigmoid(model.diff_eta[step - 1]);
        let one_m = 1.0 - eta;
        let mut d_pq = vec![0.0f32; n];
        let mut d_pb = vec![0.0f32; n];
        let mut d_eta = 0.0f32;
        for i in 0..n {
            let dq = d_qh[step + 1][i];
            let db = d_bh[step + 1][i];
            d_eta += dq * (dc.q_raw_hist[step][i] - dc.q_hist[step][i])
                + db * (dc.b_raw_hist[step][i] - dc.bg_hist[step][i]);
            d_qh[step][i] += one_m * dq;
            d_bh[step][i] += one_m * db;
            d_pq[i] = eta * dq;
            d_pb[i] = eta * db;
        }
        grad.diff_eta[step - 1] += d_eta * eta * (1.0 - eta);
        let mut dxq = vec![0.0f32; n];
        let mut dxb = vec![0.0f32; n];
        bip_prop_backward(
            &dc.graph,
            &dc.wm,
            &dc.sp_m,
            &dc.rs_arr,
            &dc.zs,
            &dc.q_hist[step],
            &dc.step_caches_q[step],
            &d_pq,
            &mut d_wm,
            &mut d_sp_m,
            &mut d_rs_arr,
            &mut d_zs,
            &mut dxq,
        );
        bip_prop_backward(
            &dc.graph,
            &dc.wm,
            &dc.sp_m,
            &dc.rs_arr,
            &dc.zs,
            &dc.bg_hist[step],
            &dc.step_caches_b[step],
            &d_pb,
            &mut d_wm,
            &mut d_sp_m,
            &mut d_rs_arr,
            &mut d_zs,
            &mut dxb,
        );
        for i in 0..n {
            d_qh[step][i] += dxq[i];
            d_bh[step][i] += dxb[i];
        }
    }

    let mut dxq0 = vec![0.0f32; n];
    let mut dxb0 = vec![0.0f32; n];
    bip_prop_backward(
        &dc.graph,
        &dc.wm,
        &dc.sp_m,
        &dc.r1_arr,
        &dc.z1,
        &dc.q_hist[0],
        &dc.step_caches_q[0],
        &d_qh[1],
        &mut d_wm,
        &mut d_sp_m,
        &mut d_r1_arr,
        &mut d_z1,
        &mut dxq0,
    );
    bip_prop_backward(
        &dc.graph,
        &dc.wm,
        &dc.sp_m,
        &dc.r1_arr,
        &dc.z1,
        &dc.bg_hist[0],
        &dc.step_caches_b[0],
        &d_bh[1],
        &mut d_wm,
        &mut d_sp_m,
        &mut d_r1_arr,
        &mut d_z1,
        &mut dxb0,
    );

    // Adjoint de direct et q_cov
    if dc.max_dir_val > 1e-12 {
        let mut d_dir_raw = vec![0.0f32; n];
        let inv = 1.0 / dc.max_dir_val;
        let mut d_mx = 0.0f32;
        for i in 0..n {
            d_dir_raw[i] = d_dir[i] * inv;
            d_mx -= d_dir[i] * dc.direct[i] * inv;
        }
        d_dir_raw[dc.max_dir_idx] += d_mx;
        for (mi, m) in dc.graph.motifs.iter().enumerate() {
            let w = dc.wm[mi];
            let mut s_tf = 0.0f32;
            let mut s_b = 0.0f32;
            let mut s_h = 0.0f32;
            for p in &m.posts {
                let qs = dc.q_seed[p.unit];
                if qs > 1e-8 {
                    s_tf += qs * p.tf;
                    if m.is_head {
                        s_b += qs * p.btf;
                        s_h += qs * p.htf;
                    }
                }
            }
            if s_tf <= 1e-8 {
                continue;
            }
            for p in &m.posts {
                let qs = dc.q_seed[p.unit];
                if m.is_head {
                    let r1 = dc.r1_arr[mi];
                    let spv = dc.sp_m[mi];
                    let val_tf = p.tf * (s_tf - qs * p.tf);
                    let val_bh = p.htf * (s_b - qs * p.btf);
                    let val_hb = p.btf * (s_h - qs * p.htf);
                    let val_hh = p.htf * (s_h - qs * p.htf);
                    let term = val_tf + r1 * val_bh + spv * val_hb + (spv - 1.0) * val_hh;
                    if term > 0.0 {
                        let da = d_dir_raw[p.unit];
                        d_wm[mi] += da * term;
                        d_r1_arr[mi] += da * w * val_bh;
                        d_sp_m[mi] += da * w * (val_hb + val_hh);
                    }
                } else {
                    let term = p.tf * (s_tf - qs * p.tf);
                    if term > 0.0 {
                        d_wm[mi] += d_dir_raw[p.unit] * term;
                    }
                }
            }
        }
    }

    if dc.max_qcov_val > 1e-12 {
        let mut d_qcr = vec![0.0f32; n];
        let inv = 1.0 / dc.max_qcov_val;
        let mut d_mx = 0.0f32;
        for i in 0..n {
            d_qcr[i] = d_q_cov[i] * inv;
            d_mx -= d_q_cov[i] * dc.q_cov[i] * inv;
        }
        d_qcr[dc.max_qcov_idx] += d_mx;
        for (mi, m) in dc.graph.motifs.iter().enumerate() {
            let s_tf = dc.q_tot_m[mi];
            if s_tf <= 1e-8 {
                continue;
            }
            for p in &m.posts {
                let q_excl = (s_tf - dc.q_seed[p.unit] * p.tf).max(0.0);
                d_wm[mi] += d_qcr[p.unit] * dc.m_not0[p.unit] * q_excl * p.tf;
            }
        }
    }

    // Adjoint des normalisations de source z1 et zs
    for (mi, m) in dc.graph.motifs.iter().enumerate() {
        let w = dc.wm[mi];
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
            let r1 = dc.r1_arr[mi];
            let rs = dc.rs_arr[mi];
            let spv = dc.sp_m[mi];
            for p in &m.posts {
                let dz1 = if dc.z1[p.unit] > 1e-8 {
                    d_z1[p.unit]
                } else {
                    0.0
                };
                let dzs = if dc.zs[p.unit] > 1e-8 {
                    d_zs[p.unit]
                } else {
                    0.0
                };
                let base = p.tf * (s_tf - p.tf);
                let out_hb = p.btf * (s_h - p.htf);
                let out_bh = p.htf * (s_b - p.btf);
                let out_hh = p.htf * (s_h - p.htf);
                d_wm[mi] += dz1 * (base + r1 * out_hb + spv * out_bh + (spv - 1.0) * out_hh);
                d_wm[mi] += dzs * (base + rs * out_hb + spv * (out_bh + out_hh));
                d_r1_arr[mi] += dz1 * w * out_hb;
                d_rs_arr[mi] += dzs * w * out_hb;
                d_sp_m[mi] += dz1 * w * (out_bh + out_hh) + dzs * w * (out_bh + out_hh);
            }
        } else {
            for p in &m.posts {
                let base = p.tf * (s_tf - p.tf);
                d_wm[mi] += (d_z1[p.unit] + d_zs[p.unit]) * base;
            }
        }
    }

    // Accumulation vers les parametres scalaires de diffusion
    let mut d_idf_exp = 0.0f32;
    let mut d_hw = 0.0f32;
    let mut d_hs = 0.0f32;
    let mut d_sp = 0.0f32;
    for (mi, m) in dc.graph.motifs.iter().enumerate() {
        let log_b = m.log_idf.max(1e-8).ln();
        let _ = idf_exp;
        d_idf_exp += d_wm[mi] * dc.wm[mi] * log_b;
        if m.is_head {
            d_hw += d_r1_arr[mi];
            d_hs += d_rs_arr[mi];
            d_sp += d_sp_m[mi];
        }
    }
    d_hw += d_hs * hs_gate;
    let d_hs_gate = d_hs * hw;

    grad.diff_idf_exp[0] += d_idf_exp * d_softplus(model.diff_idf_exp[0]);
    grad.diff_head_w[0] += d_hw * d_softplus(model.diff_head_w[0]);
    grad.diff_hop_head_w[0] += d_hs_gate * hs_gate * (1.0 - hs_gate);
    grad.diff_head_sym_w[0] += d_sp * d_softplus(model.diff_head_sym_w[0]);
    grad.diff_bg_beta[0] += d_beta * d_softplus(model.diff_bg_beta[0]);
    grad.diff_damp_thr[0] += d_damp_thr * d_softplus(model.diff_damp_thr[0]);
    grad.diff_ab_thr[0] += d_ab_thr * d_softplus(model.diff_ab_thr[0]);
    grad.diff_conv_gain[0] += d_conv_gain * d_softplus(model.diff_conv_gain[0]);
}

fn sample_distinct_bytes(rng: &mut Rng, k: usize) -> Vec<u8> {
    let mut pool: Vec<u8> = (0u8..=255).collect();
    rng.shuffle(&mut pool);
    pool.truncate(k.min(256));
    pool
}

fn sample_zipf_bytes(rng: &mut Rng, alpha: &[u8], len: usize) -> Vec<u8> {
    // Distribution de caracteres tres asymetrique (ex: type NL) sans separateur reel
    let k = alpha.len().max(1);
    let mut cdf = Vec::with_capacity(k);
    let mut tot = 0.0f32;
    for r in 0..k {
        tot += 1.0 / ((r + 1) as f32).powf(1.1);
        cdf.push(tot);
    }
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let u = rng.next_f32() * tot;
        let mut idx = 0usize;
        while idx + 1 < k && cdf[idx] < u {
            idx += 1;
        }
        out.push(alpha[idx]);
    }
    out
}

fn build_generative_sample(rng: &mut Rng) -> (Vec<u8>, usize, usize) {
    loop {
        let r_len = rng.next_f32();
        let ml = if r_len < 0.14 {
            1 + rng.usize_range(2)
        } else if r_len < 0.45 {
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
        let mut bytes = Vec::new();
        let mut p_off = 0usize;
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
        return (bytes, p_off, ml);
    }
}

fn step_task_generative(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let (bytes, p_off, motif_len) = build_generative_sample(rng);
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
            if motif_len >= 5 && target_start + motif_len + 2 <= t {
                add(target_start, target_start + motif_len + 2);
            }
        }
    }
    add(0, t);

    let mut molds = Vec::with_capacity(cands.len());
    for &c in &cands {
        molds.push(evaluate_generative_mold(model, &p, h, c.start, c.end, true));
    }
    let (feats, max_c_ext_n, _, _) =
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
        mold_p_backward(
            model,
            grad,
            &p,
            &molds[i],
            d_feat[0],
            d_feat[1],
            d_feat[7],
            d_feat[8],
        );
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
                    d_h[i * D_H + d] += dq * model.w_q[a * D_H + d] + dk * model.w_k[a * D_H + d];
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

    // Supervise RoleHead a predire 0 (aucun delimiteur) sur les sequences generatives
    let rfeats = extract_class_role_features(&p, &bnd.probs, max_c_ext_n);
    let rcache = role_forward(model, &rfeats);
    let rtargets = vec![0usize; p.vocab_size];
    role_backward(model, grad, &rcache, &rtargets, 0.35);

    let bnd_targets = vec![[0.0f32; 3]; t];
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
    let t = 4 + rng.usize_range(28);
    let mut bnd_targets: Vec<[f32; 3]> = Vec::new();
    let mut ws_byte: Option<u8> = None;
    let r_kind = rng.next_f32();
    let bytes = if r_kind < 0.38 {
        let seq = sample_distinct_bytes(rng, t);
        bnd_targets = vec![[0.0; 3]; seq.len()];
        seq
    } else if r_kind < 0.65 {
        // Texte plat avec separateur de mots emergent (aucun record_sep)
        let alpha = sample_distinct_bytes(rng, 18);
        let ws = alpha[0];
        let sym = &alpha[1..];
        let mut seq = Vec::new();
        let n_words = 5 + rng.usize_range(7);
        for wi in 0..n_words {
            if wi > 0 {
                seq.push(ws);
                bnd_targets.push([0.0, 0.0, 1.0]);
            }
            let wl = 2 + rng.usize_range(4);
            for _ in 0..wl {
                seq.push(sym[rng.usize_range(sym.len())]);
                bnd_targets.push([0.0, 0.0, 0.0]);
            }
        }
        ws_byte = Some(ws);
        seq
    } else if r_kind < 0.85 {
        // Distribution asymetrique type Zipf sans aucun separateur
        let ur = rng.usize_range(8);
        let alpha = sample_distinct_bytes(rng, 10 + ur);
        let seq = sample_zipf_bytes(rng, &alpha, t + 12);
        bnd_targets = vec![[0.0; 3]; seq.len()];
        seq
    } else {
        let ur = rng.usize_range(3);
        let alpha = sample_distinct_bytes(rng, (2 + ur).min(t));
        let mut seq = Vec::with_capacity(t);
        for _ in 0..t {
            seq.push(alpha[rng.usize_range(alpha.len())]);
        }
        let p_tmp = Perception::build(&seq);
        let out = if compute_internal_irreducibility(&p_tmp, 0, t) < 0.60 {
            sample_distinct_bytes(rng, t)
        } else {
            seq
        };
        bnd_targets = vec![[0.0; 3]; out.len()];
        out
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
    let (feats, max_c_ext_n, _, _) =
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
        mold_p_backward(
            model,
            grad,
            &p,
            &molds[i],
            d_feat[0],
            d_feat[1],
            d_feat[7],
            d_feat[8],
        );
        f_state_h_backward(&p, h, &molds[i], d_feat[3], &mut d_h);
    }

    let rfeats = extract_class_role_features(&p, &bnd.probs, max_c_ext_n);
    let rcache = role_forward(model, &rfeats);
    let mut rtargets = vec![0usize; p.vocab_size];
    if let Some(ws) = ws_byte {
        if let Some(pos) = bytes.iter().position(|&b| b == ws) {
            rtargets[p.classes[pos]] = 1;
        }
    }
    role_backward(model, grad, &rcache, &rtargets, 0.35);

    boundary_backward(
        model,
        grad,
        &bnd.feats,
        &bnd.probs,
        &bnd_targets,
        h,
        0.20,
        &mut d_h,
    );
    gru_backward(model, grad, &p, &gru, &d_h);
    (loss_ce, ok)
}

/// 12 familles relationnelles randomisees (zero memorisation de patrons fixes).
fn synthesize_prototype(kind: usize, rng: &mut Rng) -> Vec<usize> {
    match kind {
        0 => {
            // Ambiguite / fourche avant (un meme noeud mene a >=2 successeurs differents)
            let n = 6 + rng.usize_range(5);
            let mut out: Vec<usize> = (1..=n).collect();
            let p1 = rng.usize_range(n - 3);
            let p2 = p1 + 2 + rng.usize_range(n - p1 - 2);
            out[p1] = 0;
            out[p2] = 0;
            if rng.next_f32() < 0.35 && n >= 8 {
                out.push(0);
                out.push(n + 1);
            }
            out
        }
        1 => {
            // Tout distinct (bijection / nouveaute pure)
            let n = 5 + rng.usize_range(6);
            (0..n).collect()
        }
        2 => {
            // Cycle periodique strict (periode 2, 3 ou 4)
            let per = 2 + rng.usize_range(3);
            let reps = 2 + rng.usize_range(3);
            (0..per * reps).map(|i| i % per).collect()
        }
        3 => {
            // Symetrie globale (palindrome pair ou impair)
            let k = 3 + rng.usize_range(3);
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
            // Plateaux adjacents (deux ou trois runs contigus)
            let mut out = Vec::new();
            let n_runs = 2 + rng.usize_range(2);
            for rid in 0..n_runs {
                let rlen = 2 + rng.usize_range(3);
                out.extend(std::iter::repeat_n(rid, rlen));
            }
            out
        }
        5 => {
            // Fourche d'ordre 2 (meme bigramme mene a deux suites distinctes)
            let mut out = vec![0, 1, 2];
            let mid = 1 + rng.usize_range(2);
            for m in 0..mid {
                out.push(3 + m);
            }
            out.push(0);
            out.push(1);
            out.push(3 + mid);
            out.push(4 + mid);
            out
        }
        6 => {
            // Changement de regime (cycle A puis cycle B)
            let p1 = 2;
            let r1 = 2 + rng.usize_range(2);
            let r2 = 2 + rng.usize_range(2);
            let mut out = Vec::new();
            for i in 0..(p1 * r1) {
                out.push(i % p1);
            }
            for i in 0..(2 * r2) {
                out.push(2 + (i % 2));
            }
            out
        }
        7 => {
            // Saturation uniforme (tout identique)
            vec![0; 5 + rng.usize_range(5)]
        }
        8 => {
            // Imbrication locale (type parentheses / Dyck sans miroir global)
            let k = 2 + rng.usize_range(2);
            let mut out = Vec::new();
            for i in 0..k {
                out.push(i);
            }
            for i in (0..k).rev() {
                out.push(i);
            }
            for j in 0..2 {
                out.push(k + j);
            }
            for j in (0..2).rev() {
                out.push(k + j);
            }
            out
        }
        9 => {
            // Croisement ABAB non adjacent (dependances croisees)
            let base = 3 + rng.usize_range(2);
            let mut out = Vec::new();
            for i in 0..base {
                out.push(i);
            }
            out.push(base);
            for i in 0..base {
                out.push(i);
            }
            out.push(base + 1);
            out
        }
        10 => {
            // Convergence / entonnoir arriere (bwd branch: deux predecesseurs distincts -> X)
            let mut out = vec![1, 2, 0, 3, 4, 0, 5];
            if rng.next_f32() < 0.5 {
                out.push(6);
            }
            out
        }
        _ => {
            // Repetition dispersee d'un ancrage unique avec long intervalle
            let n = 7 + rng.usize_range(4);
            let mut out: Vec<usize> = (1..=n).collect();
            out[0] = 0;
            out[n - 1] = 0;
            out
        }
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
            let wl = 2 + rng.usize_range(4);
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

fn build_structural_analogy_sample(
    rng: &mut Rng,
) -> (Vec<u8>, Vec<UnitSpan>, usize, usize, Option<u8>, u8, u8, Vec<[f32; 3]>) {
    let n_defs = 4 + rng.usize_range(4);
    let mut protos: Vec<usize> = (0..12).collect();
    rng.shuffle(&mut protos);
    protos.truncate(n_defs);
    let target_def_pos = rng.usize_range(n_defs);
    let target_proto = protos[target_def_pos];
    let token_mode = rng.next_f32() < 0.45;
    let add_distractor_words = token_mode && rng.next_f32() < 0.35;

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

    // Optionnel: un mot piege partage entre requete et MAUVAISE definition
    let trap_word = if add_distractor_words {
        let ta = next_alpha(4);
        Some(vec![ta[0], ta[1], ta[2], ta[3]])
    } else {
        None
    };
    let trap_def_pos = (target_def_pos + 1 + rng.usize_range(n_defs - 1)) % n_defs;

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
            bnd_targets.push([1.0, 0.0, 0.0]);
        }
        if slot == q_slot {
            let qa = next_alpha(12);
            let pat = synthesize_prototype(target_proto, rng);
            let qbody = realize_sequence(&pat, token_mode, ws, &qa, rng);
            let s = bytes.len();
            if let Some(tw) = &trap_word {
                bytes.extend_from_slice(tw);
                bnd_targets.resize(bytes.len(), [0.0, 0.0, 0.0]);
                bytes.push(ws);
                bnd_targets.push([0.0, 0.0, 1.0]);
            }
            for &b in &qbody {
                bytes.push(b);
                bnd_targets.push([0.0, 0.0, if token_mode && b == ws { 1.0 } else { 0.0 }]);
            }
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
            bnd_targets.resize(bytes.len(), [0.0, 0.0, 0.0]);
            bytes.push(fs);
            bnd_targets.push([0.0, 1.0, 0.0]);
            let bs = bytes.len();
            if def_idx == trap_def_pos {
                if let Some(tw) = &trap_word {
                    bytes.extend_from_slice(tw);
                    bnd_targets.resize(bytes.len(), [0.0, 0.0, 0.0]);
                    bytes.push(ws);
                    bnd_targets.push([0.0, 0.0, 1.0]);
                }
            }
            for &b in &body {
                bytes.push(b);
                bnd_targets.push([0.0, 0.0, if token_mode && b == ws { 1.0 } else { 0.0 }]);
            }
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
    let ws_opt = if token_mode { Some(ws) } else { None };
    (
        bytes,
        units,
        target_unit_idx,
        query_unit_idx,
        ws_opt,
        rs,
        fs,
        bnd_targets,
    )
}

fn step_task_structural_analogy(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let (bytes, units, target_unit_idx, query_unit_idx, ws_opt, rs, fs, bnd_targets) =
        build_structural_analogy_sample(rng);
    let t = bytes.len();
    let n_u = units.len();
    let p = Perception::build(&bytes);
    let gru = gru_forward(model, &p);
    let h = gru.final_states();
    let bnd = boundary_forward(model, &p, h);

    let rs_c = p.classes[bytes.iter().position(|&b| b == rs).unwrap_or(0)];
    let fs_c = p.classes[bytes.iter().position(|&b| b == fs).unwrap_or(0)];
    let ws_c = ws_opt.and_then(|wb| bytes.iter().position(|&b| b == wb).map(|i| p.classes[i]));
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
    let graph = build_bipartite_graph(&span_motifs);
    let dc = run_diffusion(model, graph, &q_probs);

    let mut cands = Vec::with_capacity(n_u + 1);
    let mut molds = Vec::with_capacity(n_u + 1);
    let mut max_gen_c_ext_n = 0.0f32;
    for (ui, u) in units.iter().enumerate() {
        cands.push(CandidateSpan {
            start: u.start,
            end: u.end,
            unit_idx: Some(ui),
        });
        let me = evaluate_generative_mold(model, &p, h, u.start, u.end, false);
        if me.is_whole < 0.5 && me.c_ext_n > max_gen_c_ext_n {
            max_gen_c_ext_n = me.c_ext_n;
        }
        molds.push(me);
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
                d_feat[13],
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

    // Apprentissage connexioniste des roles de delimiteurs (sans triche)
    let rfeats = extract_class_role_features(&p, &bnd.probs, max_gen_c_ext_n);
    let rcache = role_forward(model, &rfeats);
    let mut rtargets = vec![0usize; p.vocab_size];
    rtargets[rs_c] = 2;
    if let Some(wc) = ws_c {
        rtargets[wc] = 1;
    }
    role_backward(model, grad, &rcache, &rtargets, 0.50);

    let ffeats = extract_field_features(&p, Some(rs_c), ws_c, &bnd.probs, max_gen_c_ext_n);
    let fcache = field_forward(model, &ffeats);
    field_backward(grad, &fcache, Some(fs_c), 0.50);

    boundary_backward(
        model,
        grad,
        &bnd.feats,
        &bnd.probs,
        &bnd_targets,
        h,
        0.50,
        &mut d_h,
    );
    gru_backward(model, grad, &p, &gru, &d_h);
    (loss_ce, ok)
}

/// 6 modes bien poses de raisonnement sur dictionnaire/graphe (zero collision insurmontable):
/// 0: direct_head, 1: paraphrase (overlap rare), 2: conv_2 (2 sauts), 3: conv_3 (3 sauts),
/// 4: mixed_conv (1+2 sauts), 5: chain_rev_cite (chaine directionnelle corps->tete + co-citation)
fn build_multihop_sample(
    rng: &mut Rng,
    forced_mode: Option<usize>,
) -> (
    Vec<u8>,
    Vec<UnitSpan>,
    usize,
    usize,
    usize,
    bool,
    u8,
    Option<u8>,
    u8,
    Vec<[f32; 3]>,
) {
    let alpha = sample_distinct_bytes(rng, 26);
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
    let n_defs = 9 + rng.usize_range(8);
    let heads: Vec<Vec<u8>> = (0..n_defs).map(|_| make_word(rng, &mut used_words)).collect();
    let stops: Vec<Vec<u8>> = (0..3).map(|_| make_word(rng, &mut used_words)).collect();
    let bridge_terms: Vec<Vec<u8>> = (0..8).map(|_| make_word(rng, &mut used_words)).collect();
    // Vocabulaire de bruit proportionnel pour que le graphe soit bien pose (sans collisions massives)
    let n_noise = 50 + rng.usize_range(35);
    let noise_terms: Vec<Vec<u8>> = (0..n_noise).map(|_| make_word(rng, &mut used_words)).collect();

    let mode = forced_mode.unwrap_or_else(|| {
        let r = rng.next_f32();
        if r < 0.16 {
            0
        } else if r < 0.32 {
            1
        } else if r < 0.52 {
            2
        } else if r < 0.72 {
            3
        } else if r < 0.86 {
            4
        } else {
            5
        }
    });
    let use_fs = rng.next_f32() < 0.85;

    let target_def = 0usize;
    let h1 = 1usize;
    let h2 = 2usize;
    let m1 = 3usize;
    let m2 = 4usize;
    let d1 = 5usize;
    let d2 = 6usize;

    let mut def_bodies: Vec<Vec<Vec<u8>>> = vec![Vec::new(); n_defs];
    let query_words: Vec<Vec<u8>>;
    match mode {
        0 => {
            // Requete directe par mot-tete
            query_words = vec![heads[target_def].clone(), stops[0].clone()];
        }
        1 => {
            // Paraphrase par chevauchement de termes rares
            let shared = [
                bridge_terms[0].clone(),
                bridge_terms[1].clone(),
                bridge_terms[2].clone(),
            ];
            for w in &shared {
                def_bodies[target_def].push(w.clone());
            }
            def_bodies[d1].push(shared[0].clone());
            query_words = vec![
                shared[0].clone(),
                shared[1].clone(),
                shared[2].clone(),
                stops[0].clone(),
            ];
        }
        2 => {
            // Convergence 2 sauts (h1 et h2 partagent chacun un pont avec target)
            def_bodies[h1].push(bridge_terms[0].clone());
            def_bodies[h2].push(bridge_terms[1].clone());
            def_bodies[target_def].push(bridge_terms[0].clone());
            def_bodies[target_def].push(bridge_terms[1].clone());
            def_bodies[d1].push(bridge_terms[0].clone());
            def_bodies[d2].push(bridge_terms[1].clone());
            if rng.next_f32() < 0.40 {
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
        3 => {
            // Convergence 3 sauts (h1 -> m1 -> target ET h2 -> m2 -> target)
            def_bodies[h1].push(bridge_terms[0].clone());
            def_bodies[m1].push(bridge_terms[0].clone());
            def_bodies[m1].push(bridge_terms[1].clone());
            def_bodies[target_def].push(bridge_terms[1].clone());
            def_bodies[d1].push(bridge_terms[0].clone());

            def_bodies[h2].push(bridge_terms[2].clone());
            def_bodies[m2].push(bridge_terms[2].clone());
            def_bodies[m2].push(bridge_terms[3].clone());
            def_bodies[target_def].push(bridge_terms[3].clone());
            def_bodies[d2].push(bridge_terms[2].clone());
            query_words = vec![heads[h1].clone(), heads[h2].clone(), stops[0].clone()];
        }
        4 => {
            // Convergence mixte: branche 1 (h1 -> target, 1 saut) + branche 2 (h2 -> m2 -> target, 2 sauts)
            def_bodies[h1].push(bridge_terms[0].clone());
            def_bodies[target_def].push(bridge_terms[0].clone());
            def_bodies[d1].push(bridge_terms[0].clone());

            def_bodies[h2].push(bridge_terms[1].clone());
            def_bodies[m2].push(bridge_terms[1].clone());
            def_bodies[m2].push(bridge_terms[2].clone());
            def_bodies[target_def].push(bridge_terms[2].clone());
            def_bodies[d2].push(bridge_terms[1].clone());
            query_words = vec![heads[h1].clone(), heads[h2].clone(), stops[0].clone()];
        }
        _ => {
            // Chaine directionnelle corps->tete (ex: query cite h1 et h2; target definit ce qui relie h1 et h2)
            def_bodies[target_def].push(heads[h1].clone());
            def_bodies[target_def].push(heads[h2].clone());
            def_bodies[d1].push(heads[h1].clone());
            def_bodies[d2].push(heads[h2].clone());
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
            bnd_targets.push([1.0, 0.0, 0.0]);
        }
        if slot == q_slot {
            let s = bytes.len();
            for (k, w) in query_words.iter().enumerate() {
                if k > 0 {
                    bytes.push(ws);
                    bnd_targets.push([0.0, 0.0, 1.0]);
                }
                bytes.extend_from_slice(w);
                bnd_targets.resize(bytes.len(), [0.0, 0.0, 0.0]);
            }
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
            bnd_targets.resize(bytes.len(), [0.0, 0.0, 0.0]);
            let bs = if use_fs {
                bytes.push(ws);
                bnd_targets.push([0.0, 0.0, 1.0]);
                bytes.push(fs);
                bnd_targets.push([0.0, 1.0, 0.0]);
                bytes.push(ws);
                bnd_targets.push([0.0, 0.0, 1.0]);
                bytes.len()
            } else {
                bytes.push(ws);
                bnd_targets.push([0.0, 0.0, 1.0]);
                s
            };
            for (k, w) in def_bodies[did].iter().enumerate() {
                if k > 0 {
                    bytes.push(ws);
                    bnd_targets.push([0.0, 0.0, 1.0]);
                }
                bytes.extend_from_slice(w);
                bnd_targets.resize(bytes.len(), [0.0, 0.0, 0.0]);
            }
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

    let fs_opt = if use_fs { Some(fs) } else { None };
    (
        bytes,
        units,
        target_unit_idx,
        query_unit_idx,
        mode,
        use_fs,
        rs,
        fs_opt,
        ws,
        bnd_targets,
    )
}

fn step_task_multihop_dict(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool, usize) {
    let (bytes, units, target_unit_idx, query_unit_idx, mode, use_fs, rs, fs_opt, ws, bnd_targets) =
        build_multihop_sample(rng, None);
    let t = bytes.len();
    let n_u = units.len();
    let p = Perception::build(&bytes);
    let gru = gru_forward(model, &p);
    let h = gru.final_states();
    let bnd = boundary_forward(model, &p, h);

    let rs_c = p.classes[bytes.iter().position(|&b| b == rs).unwrap_or(0)];
    let fs_c = fs_opt.and_then(|fb| bytes.iter().position(|&b| b == fb).map(|i| p.classes[i]));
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
    let graph = build_bipartite_graph(&span_motifs);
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
        h_start: 0,
        h_end: t,
        dense_tracked: false,
    });

    let (feats, max_gen_c_ext_n, _, _) = assemble_candidate_features(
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
    let mut d_conv_cum = vec![0.0f32; n_u];
    let mut d_raw_m = vec![0.0f32; n_u];
    let mut d_dir = vec![0.0f32; n_u];
    let mut d_q_cov = vec![0.0f32; n_u];

    for i in 0..cands.len() {
        let d_logit = probs[i] - if i == target_unit_idx { 1.0 } else { 0.0 };
        let mut d_feat = [0.0f32; FEAT_DIM];
        scorer_backward(model, grad, &feats[i], &caches[i].hidden, d_logit, &mut d_feat);
        if let Some(ui) = cands[i].unit_idx {
            d_pmi_1[ui] += d_feat[14];
            d_pmi_m[ui] += d_feat[15];
            d_conv_2[ui] += d_feat[16];
            d_conv_3[ui] += d_feat[17];
            d_conv_cum[ui] += d_feat[18];
            d_raw_m[ui] += d_feat[19];
            d_dir[ui] += d_feat[20];
            d_q_cov[ui] += d_feat[21];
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
            3 => dc.conv_3[ui],
            4 => dc.conv_cum[ui],
            _ => dc.q_cov[ui],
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
            3 => d_conv_3[ui] += g,
            4 => d_conv_cum[ui] += g,
            _ => d_q_cov[ui] += g,
        }
    }
    diffusion_backward(
        model,
        grad,
        &dc,
        &d_pmi_1,
        &d_pmi_m,
        &d_conv_2,
        &d_conv_3,
        &d_conv_cum,
        &d_raw_m,
        &d_dir,
        &d_q_cov,
    );

    for i in 0..n_u {
        let g = (q_probs[i] - if i == query_unit_idx { 1.0 } else { 0.0 }) * 0.6;
        grad.b_qry[0] += g;
        for k in 0..QRY_DIM {
            grad.w_qry[k] += g * qfeats[i][k];
        }
    }

    let rfeats = extract_class_role_features(&p, &bnd.probs, max_gen_c_ext_n);
    let rcache = role_forward(model, &rfeats);
    let mut rtargets = vec![0usize; p.vocab_size];
    rtargets[rs_c] = 2;
    rtargets[ws_c] = 1;
    role_backward(model, grad, &rcache, &rtargets, 0.50);

    let ffeats = extract_field_features(&p, Some(rs_c), Some(ws_c), &bnd.probs, max_gen_c_ext_n);
    let fcache = field_forward(model, &ffeats);
    field_backward(grad, &fcache, if use_fs { fs_c } else { None }, 0.45);

    let mut d_h = vec![0.0f32; t * D_H];
    boundary_backward(
        model,
        grad,
        &bnd.feats,
        &bnd.probs,
        &bnd_targets,
        h,
        0.50,
        &mut d_h,
    );
    gru_backward(model, grad, &p, &gru, &d_h);
    (loss_ce, ok, mode)
}

/// Evaluation 100% honnete de bout en bout via abduce(model, raw_bytes) (ZERO oracle).
pub fn eval_model(model: &PhisharpModel, seed: u64) {
    let mut rng = Rng::new(seed ^ 0xE7A1_5EED_CAFE_BABE);
    let n_gen = 40;
    let n_irr = 40;
    let n_ana = 40;
    let n_hop_each = 20;

    let mut gen_ok = 0usize;
    for _ in 0..n_gen {
        let (bytes, p_off, ml) = build_generative_sample(&mut rng);
        let res = abduce(model, &bytes);
        let got = &bytes[res.start..res.end];
        let want = &bytes[p_off..p_off + ml];
        if got == want {
            gen_ok += 1;
        }
    }

    let mut irr_ok = 0usize;
    for _ in 0..n_irr {
        let t = 8 + rng.usize_range(24);
        let bytes = if rng.next_f32() < 0.5 {
            sample_distinct_bytes(&mut rng, t)
        } else {
            let alpha = sample_distinct_bytes(&mut rng, 12);
            sample_zipf_bytes(&mut rng, &alpha, t + 10)
        };
        let res = abduce(model, &bytes);
        if res.start == 0 && res.end == bytes.len() {
            irr_ok += 1;
        }
    }

    let mut ana_ok = 0usize;
    for _ in 0..n_ana {
        let (bytes, units, target_idx, _, _, _, _, _) = build_structural_analogy_sample(&mut rng);
        let res = abduce(model, &bytes);
        if res.start == units[target_idx].start && res.end == units[target_idx].end {
            ana_ok += 1;
        }
    }

    let mut hop_ok = [0usize; 6];
    let mut hop_tot = 0usize;
    for mode in 0..6 {
        for _ in 0..n_hop_each {
            let (bytes, units, target_idx, _, _, _, _, _, _, _) =
                build_multihop_sample(&mut rng, Some(mode));
            let res = abduce(model, &bytes);
            if res.start == units[target_idx].start && res.end == units[target_idx].end {
                hop_ok[mode] += 1;
            }
            hop_tot += 1;
        }
    }
    let hop_sum: usize = hop_ok.iter().sum();
    let _ = writeln!(
        io::stderr(),
        "[eval end-to-end ZERO-oracle] gen={}/{} ({:.0}%) irr={}/{} ({:.0}%) ana={}/{} ({:.0}%) hop={}/{} ({:.0}%) [h0:{:.0} h1:{:.0} h2:{:.0} h3:{:.0} h4:{:.0} h5:{:.0}]",
        gen_ok,
        n_gen,
        100.0 * (gen_ok as f32) / (n_gen as f32),
        irr_ok,
        n_irr,
        100.0 * (irr_ok as f32) / (n_irr as f32),
        ana_ok,
        n_ana,
        100.0 * (ana_ok as f32) / (n_ana as f32),
        hop_sum,
        hop_tot,
        100.0 * (hop_sum as f32) / (hop_tot as f32),
        100.0 * (hop_ok[0] as f32) / (n_hop_each as f32),
        100.0 * (hop_ok[1] as f32) / (n_hop_each as f32),
        100.0 * (hop_ok[2] as f32) / (n_hop_each as f32),
        100.0 * (hop_ok[3] as f32) / (n_hop_each as f32),
        100.0 * (hop_ok[4] as f32) / (n_hop_each as f32),
        100.0 * (hop_ok[5] as f32) / (n_hop_each as f32),
    );
}

pub fn train_model(cfg: &TrainConfig) -> PhisharpModel {
    let mut rng = Rng::new(cfg.seed);
    let mut model = PhisharpModel::init_random(cfg.seed ^ 0xA5A5_5A5A_1234_5678);
    let n_params = model.param_count();
    let decay_mask = model.weight_decay_mask();
    let mut w_flat = model.to_flat();
    let mut m_flat = vec![0.0f32; n_params];
    let mut v_flat = vec![0.0f32; n_params];
    let mut grad = PhisharpModel::zeros();
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let wd = 1e-3f32;
    let mut b1_pow = 1.0f32;
    let mut b2_pow = 1.0f32;

    let mut loss_acc = [0.0f32; 4];
    let mut ok_acc = [0usize; 4];
    let mut cnt_acc = [0usize; 4];
    let mut hop_ok = [0usize; 6];
    let mut hop_cnt = [0usize; 6];
    let log_every = (cfg.steps / 10).max(1);
    let warmup = (cfg.steps / 20).max(1);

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
        let lr_t = if step < warmup {
            cfg.lr * (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f32) / ((cfg.steps.saturating_sub(warmup)).max(1) as f32);
            cfg.lr * (0.08 + 0.92 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        };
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
            if decay_mask[i] {
                w_flat[i] *= 1.0 - lr_t * wd;
            }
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
                "[train {step:>4}/{}] lr={:.5} | gen={:.3}({:.0}%) irr={:.3}({:.0}%) ana={:.3}({:.0}%) hop={:.3}({:.0}%) [h0:{:.0} h1:{:.0} h2:{:.0} h3:{:.0} h4:{:.0} h5:{:.0}]",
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
                pct_h(4),
                pct_h(5),
            );
            loss_acc = [0.0; 4];
            ok_acc = [0; 4];
            cnt_acc = [0; 4];
            hop_ok = [0; 6];
            hop_cnt = [0; 6];
        }
    }
    eval_model(&model, cfg.seed.wrapping_add(1337));
    model
}