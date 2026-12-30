use std::collections::HashSet;
use std::io::{self, Write};

use crate::engine::{
    CandidateSpan, DiffusionCache, GruCache, MoldEval, StructEncCache, assemble_candidate_features,
    boundary_forward, build_diffusion_graph, build_query_features, compute_internal_irreducibility,
    cosine_sim, dense_wm_forward, dot, encode_structural_mold, evaluate_generative_mold,
    extract_structural_features, gru_forward, query_focus_forward, run_diffusion, scorer_forward,
    softmax,
};
use crate::model::{
    BND_DIM, D_ATT, D_H, D_S, D_SC, FEAT_DIM, GRU_CAT_DIM, IN_DIM, N_BM, N_DIFF, N_ITER, N_MOLD,
    PhisharpModel, QRY_DIM, STRUCT_DIM, d_softplus, layer_norm_backward, sigmoid, softplus,
};
use crate::primitives::{EmergentDelimiters, Perception, Rng, UnitSpan, extract_span_motifs};

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub seed: u64,
    pub lr: f32,
}

/// Retropropagation analytique exacte a travers le MLP evaluateur unifie.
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

/// Retropropagation exacte a travers la cellule GRU de bisimulation temporelle (BPTT).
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

    // Backprop vers W_in, b_in.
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

/// Retropropagation exacte sur l'operateur de projection temporelle Mold P_h^{(t)}.
fn mold_p_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    p: &Perception,
    me: &MoldEval,
    d_c_ext: f32,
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
    let mut d_p = vec![0.0f32; t * l];
    for i in 0..t {
        let r = me.row_max_idx[i];
        let mut g = d_c_tot * inv_t;
        if i < me.h_start || i >= me.h_end {
            g += d_c_ext * inv_t;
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
                let fv = if i + 1 < t {
                    prev[(i + 1) * l + ((r + 1) % l)]
                } else {
                    1.0
                };
                let bv = if i > 0 {
                    prev[(i - 1) * l + ((r + l - 1) % l)]
                } else {
                    1.0
                };
                grad.mold_p_w[0] += pre * sv;
                grad.mold_p_w[1] += pre * fv;
                grad.mold_p_w[2] += pre * bv;
                grad.mold_p_w[3] += pre;

                d_prev[idx] += pre * mw[0];
                if i + 1 < t {
                    d_prev[(i + 1) * l + ((r + 1) % l)] += pre * mw[1];
                }
                if i > 0 {
                    d_prev[(i - 1) * l + ((r + l - 1) % l)] += pre * mw[2];
                }
            }
        }
        std::mem::swap(&mut d_p, &mut d_prev);
    }
}

/// Retropropagation exacte sur l'encodeur Mold structurel asymetrique (Cause -> Effet).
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

/// Derives de cosine_sim(a, b) par rapport a `a` et `b`.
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

/// Retropropagation des gradients depuis les 3 invariants neuronaux de `extract_structural_features`
/// (indices 17=h_disp, 18=h_jump, 19=h_split) jusque dans les etats GRU `d_h`.
fn structural_h_backward(
    p: &Perception,
    h_states: &[f32],
    s: usize,
    e: usize,
    d_raw: &[f32; STRUCT_DIM],
    d_h: &mut [f32],
) {
    let ul = e.saturating_sub(s);
    if ul == 0 {
        return;
    }
    let ul_f = ul as f32;
    let inv_ul = 1.0 / ul_f;
    let inv_norm = 1.0 / (2.0 * (D_H as f32).sqrt());

    // 17. h_disp
    if d_raw[17].abs() > 1e-9 {
        let mut h_mean = [0.0f32; D_H];
        for i in s..e {
            for d in 0..D_H {
                h_mean[d] += h_states[i * D_H + d];
            }
        }
        for d in 0..D_H {
            h_mean[d] *= inv_ul;
        }
        let mut d_mean = [0.0f32; D_H];
        for i in s..e {
            let mut sq = 0.0f32;
            for d in 0..D_H {
                let diff = h_states[i * D_H + d] - h_mean[d];
                sq += diff * diff;
            }
            let dist = (sq + 1e-8).sqrt();
            let scale = d_raw[17] * inv_ul * inv_norm / dist;
            for d in 0..D_H {
                let g = scale * (h_states[i * D_H + d] - h_mean[d]);
                d_h[i * D_H + d] += g;
                d_mean[d] -= g;
            }
        }
        for i in s..e {
            for d in 0..D_H {
                d_h[i * D_H + d] += d_mean[d] * inv_ul;
            }
        }
    }

    // 18. h_jump
    if d_raw[18].abs() > 1e-9 && ul > 1 {
        let inv_adj = 1.0 / ((ul - 1) as f32);
        for i in s..(e - 1) {
            let mut sq = 0.0f32;
            for d in 0..D_H {
                let diff = h_states[(i + 1) * D_H + d] - h_states[i * D_H + d];
                sq += diff * diff;
            }
            let dist = (sq + 1e-8).sqrt();
            let scale = d_raw[18] * inv_adj * inv_norm / dist;
            for d in 0..D_H {
                let g = scale * (h_states[(i + 1) * D_H + d] - h_states[i * D_H + d]);
                d_h[(i + 1) * D_H + d] += g;
                d_h[i * D_H + d] -= g;
            }
        }
    }

    // 19. h_split
    if d_raw[19].abs() > 1e-9 {
        let mut loc_map = [usize::MAX; 256];
        let mut loc = vec![0usize; ul];
        let mut counts = Vec::new();
        for i in 0..ul {
            let c = p.classes[s + i];
            let lc = if loc_map[c] == usize::MAX {
                let id = counts.len();
                loc_map[c] = id;
                counts.push(0usize);
                id
            } else {
                loc_map[c]
            };
            loc[i] = lc;
            counts[lc] += 1;
        }
        let lv = counts.len();
        let mut eq_mean = vec![0.0f32; lv * D_H];
        for i in 0..ul {
            let v = loc[i];
            for d in 0..D_H {
                eq_mean[v * D_H + d] += h_states[(s + i) * D_H + d];
            }
        }
        for v in 0..lv {
            let inv = 1.0 / (counts[v].max(1) as f32);
            for d in 0..D_H {
                eq_mean[v * D_H + d] *= inv;
            }
        }
        let mut d_eq = vec![0.0f32; lv * D_H];
        for i in 0..ul {
            let v = loc[i];
            let mut sq = 0.0f32;
            for d in 0..D_H {
                let diff = h_states[(s + i) * D_H + d] - eq_mean[v * D_H + d];
                sq += diff * diff;
            }
            let dist = (sq + 1e-8).sqrt();
            let scale = d_raw[19] * inv_ul * inv_norm / dist;
            for d in 0..D_H {
                let g = scale * (h_states[(s + i) * D_H + d] - eq_mean[v * D_H + d]);
                d_h[(s + i) * D_H + d] += g;
                d_eq[v * D_H + d] -= g;
            }
        }
        for i in 0..ul {
            let v = loc[i];
            let inv = 1.0 / (counts[v].max(1) as f32);
            for d in 0..D_H {
                d_h[(s + i) * D_H + d] += d_eq[v * D_H + d] * inv;
            }
        }
    }
}

/// Retropropagation exacte sur l'unite de frontiere `W_bnd, b_bnd` (propage dans `d_h`).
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
                    let sl = if hi >= h_states[(i - 1) * D_H + d] { 0.5 } else { -0.5 };
                    let sr = if h_states[(i + 1) * D_H + d] >= hi { 0.5 } else { -0.5 };
                    d_h[i * D_H + d] += dj * (sl - sr);
                    d_h[(i - 1) * D_H + d] -= dj * sl;
                    d_h[(i + 1) * D_H + d] += dj * sr;
                }
                (true, false) => {
                    let sl = if hi >= h_states[(i - 1) * D_H + d] { 1.0 } else { -1.0 };
                    d_h[i * D_H + d] += dj * sl;
                    d_h[(i - 1) * D_H + d] -= dj * sl;
                }
                (false, true) => {
                    let sr = if h_states[(i + 1) * D_H + d] >= hi { 1.0 } else { -1.0 };
                    d_h[(i + 1) * D_H + d] += dj * sr;
                    d_h[i * D_H + d] -= dj * sr;
                }
                (false, false) => {}
            }
        }
    }
}

/// Retropropagation exacte sur la diffusion multi-sauts centree sur le fond.
fn diffusion_backward(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    dc: &DiffusionCache,
    d_pmi: &[f32],
    d_raw_act: &[f32],
) {
    let n = dc.graph.n_units;
    if n <= 1 {
        return;
    }
    let beta = softplus(model.diff_bg_beta[0]);
    let nf = n as f32;

    let mut d_act_q = vec![0.0f32; n];
    let mut d_act_bg = vec![0.0f32; n];
    let mut d_beta = 0.0f32;

    for i in 0..n {
        let dr = d_raw_act[i] * (1.0 - dc.raw_act[i] * dc.raw_act[i]);
        d_act_q[i] += dr * nf;

        let dp = d_pmi[i] * (1.0 - dc.pmi[i] * dc.pmi[i]);
        let denom = (dc.act_bg[i] + 1e-4).sqrt();
        let inv_d = 1.0 / denom;
        d_act_q[i] += dp * inv_d;
        d_beta -= dp * dc.act_bg[i] * inv_d;
        d_act_bg[i] += dp * (-beta * inv_d - 0.5 * dc.raw_pmi[i] / (dc.act_bg[i] + 1e-4));
    }
    grad.diff_bg_beta[0] += d_beta * d_softplus(model.diff_bg_beta[0]);

    let inv_steps = 1.0 / (N_DIFF as f32);
    let mut d_q = vec![0.0f32; n];
    let mut d_bg = vec![0.0f32; n];
    let mut d_q_prev = vec![0.0f32; n];
    let mut d_bg_prev = vec![0.0f32; n];
    let mut d_w_cols: Vec<Vec<f32>> = dc
        .graph
        .w_cols
        .iter()
        .map(|v| vec![0.0f32; v.len()])
        .collect();

    let bg_seed = 1.0 / nf;

    for step in (0..N_DIFF).rev() {
        for i in 0..n {
            d_q[i] += d_act_q[i] * inv_steps;
            d_bg[i] += d_act_bg[i] * inv_steps;
        }
        let eta = sigmoid(model.diff_eta[step]);
        let prev_q = &dc.q_hist[step];
        let prev_bg = &dc.bg_hist[step];

        d_q_prev.fill(0.0);
        d_bg_prev.fill(0.0);
        let mut d_eta = 0.0f32;

        for i in 0..n {
            d_eta -= d_q[i] * dc.q_seed[i];
            d_eta -= d_bg[i] * bg_seed;
        }
        for src in 0..n {
            let aq = prev_q[src];
            let ab = prev_bg[src];
            for (ei, &(dst, w)) in dc.graph.w_cols[src].iter().enumerate() {
                let mq = d_q[dst];
                let mb = d_bg[dst];
                d_eta += mq * w * aq + mb * w * ab;
                d_w_cols[src][ei] += eta * (mq * aq + mb * ab);
                d_q_prev[src] += eta * w * mq;
                d_bg_prev[src] += eta * w * mb;
            }
        }
        grad.diff_eta[step] += d_eta * eta * (1.0 - eta);
        std::mem::swap(&mut d_q, &mut d_q_prev);
        std::mem::swap(&mut d_bg, &mut d_bg_prev);
    }

    // Backprop dans diff_head_w via la normalisation par colonne.
    let mut d_hw = 0.0f32;
    for src in 0..n {
        let cs = dc.graph.col_sums[src];
        if cs <= 1e-8 {
            continue;
        }
        let mut dot_dw_w = 0.0f32;
        for (ei, &(_, w)) in dc.graph.w_cols[src].iter().enumerate() {
            dot_dw_w += d_w_cols[src][ei] * w;
        }
        let inv_cs = 1.0 / cs;
        for (ei, &(_, _sym_n, head_n)) in dc.graph.cols[src].iter().enumerate() {
            let d_raw = (d_w_cols[src][ei] - dot_dw_w) * inv_cs;
            d_hw += d_raw * head_n;
        }
    }
    grad.diff_head_w[0] += d_hw * d_softplus(model.diff_head_w[0]);
}

/// Tire `k` octets strictement distincts uniformement dans 0..=255 (zero biais ASCII).
fn sample_distinct_bytes(rng: &mut Rng, k: usize) -> Vec<u8> {
    let mut pool: Vec<u8> = (0u8..=255).collect();
    rng.shuffle(&mut pool);
    pool.truncate(k.min(256));
    pool
}

/// Genere une tache generative periodique invariante d'echelle (ex: ab*4, abc*3, aabb*2, ababa, ab*4+bruit).
fn step_task_generative(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let mut bytes = Vec::new();
    let motif_len;
    let target_start = 0usize;

    loop {
        let ml = if rng.next_f32() < 0.15 {
            1 + rng.usize_range(2) // motifs tres courts (1..2)
        } else if rng.next_f32() < 0.25 {
            8 + rng.usize_range(9) // motifs longs (invariance d'echelle!)
        } else {
            2 + rng.usize_range(6) // motifs moyens (2..7)
        };
        let alpha_k = if ml == 1 {
            1
        } else {
            (2 + rng.usize_range(ml)).min(ml)
        };
        let alpha = sample_distinct_bytes(rng, alpha_k);
        let mut motif = Vec::with_capacity(ml);

        let kind = rng.usize_range(4);
        if ml == 4 && kind == 0 {
            // Cas delicat aabb (aucun sous-cycle exact).
            motif.push(alpha[0]);
            motif.push(alpha[0]);
            motif.push(alpha[1 % alpha.len()]);
            motif.push(alpha[1 % alpha.len()]);
        } else if ml == 3 && kind == 1 {
            // Cas aab.
            motif.push(alpha[0]);
            motif.push(alpha[0]);
            motif.push(alpha[1 % alpha.len()]);
        } else if ml == 6 && kind == 2 && alpha.len() >= 2 {
            // Cas tres asymetrique aaaaab.
            for _ in 0..5 {
                motif.push(alpha[0]);
            }
            motif.push(alpha[1]);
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
        if compute_internal_irreducibility(&p_tmp, 0, ml) < 0.90 {
            continue;
        }
        motif_len = ml;
        let reps = if ml <= 4 {
            2 + rng.usize_range(4)
        } else {
            2 + rng.usize_range(3)
        };
        for _ in 0..reps {
            bytes.extend_from_slice(&motif);
        }
        // Parfois une derniere repetition partielle (ex: ababa, abcabcab).
        if ml >= 2 && rng.next_f32() < 0.35 {
            let cut = 1 + rng.usize_range(ml - 1);
            bytes.extend_from_slice(&motif[..cut]);
        }
        // Parfois un octet terminal unique (simule \n ou rupture en fin de perception).
        if bytes.len() >= 6 && rng.next_f32() < 0.22 {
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

    // Construire un pool de candidats exigeant (cible + multiples + rotation + fragment + tout).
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

    let target_end = target_start + motif_len;
    add(target_start, target_end); // cible = index 0
    if 2 * motif_len <= t {
        add(0, 2 * motif_len);
    }
    if 3 * motif_len <= t {
        add(0, 3 * motif_len);
    }
    if motif_len >= 2 && motif_len + 1 < t {
        add(1, 1 + motif_len); // rotation de phase
    }
    if motif_len >= 2 {
        add(0, 1); // sous-fragment incomplet
        if motif_len >= 3 {
            add(0, motif_len - 1);
            add(0, motif_len + 1);
        }
    }
    add(0, t); // tautologie entiere

    let mut molds = Vec::with_capacity(cands.len());
    for &c in &cands {
        molds.push(evaluate_generative_mold(model, &p, h, c.start, c.end, true));
    }

    let (feats, _, _) = assemble_candidate_features(
        t,
        1,
        &cands,
        &molds,
        &[],
        h,
        &[],
        &[],
        None,
        &[],
    );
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

    for i in 0..cands.len() {
        let target_p = if i == 0 { 1.0 } else { 0.0 };
        let d_logit = probs[i] - target_p;
        let mut d_feat = [0.0f32; FEAT_DIM];
        scorer_backward(model, grad, &feats[i], &caches[i].hidden, d_logit, &mut d_feat);
        // Gradients directs vers l'operateur temporel Mold P_h^{(t)}.
        mold_p_backward(model, grad, &p, &molds[i], d_feat[0], d_feat[1]);
    }

    let mut d_h = vec![0.0f32; t * D_H];

    // Perte auxiliaire auto-supervisee sur la memoire de travail matricielle B et R.
    if t <= 64 {
        let wm = dense_wm_forward(model, &p, h);
        let n_pairs = (t * t) as f32;
        let inv_np = 0.25 / n_pairs;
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
                let y = wm.e_mat[idx];
                let d_m = (wm.m_mat[idx] - y) * inv_np;
                d_lam += d_m * (wm.b_hist[N_BM][idx] - wm.r_mat[idx]);
                d_b[idx] += d_m * lam;
                let d_r = d_m * (1.0 - lam) * wm.r_mat[idx] * (1.0 - wm.r_mat[idx]);
                let s = dot(&wm.q_proj[i * D_ATT..(i + 1) * D_ATT], &wm.k_proj[j * D_ATT..(j + 1) * D_ATT]) * inv_sqrt;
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

        // Backprop exacte sur bm_w (N_BM pas).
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

    // Frontiere basse dans une sequence periodique homogene.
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

/// Genere une perception irreductible (doit s'auto-expliquer par elle-meme sans halluciner de fragment).
fn step_task_irreducible(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let t = 3 + rng.usize_range(12);
    let bytes = if rng.next_f32() < 0.65 {
        sample_distinct_bytes(rng, t)
    } else {
        // Sequence non periodique avec repetitions asymetriques (ex: aaab, aabbc).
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

    add(0, t); // cible = index 0 (tout)
    add(0, 1);
    if t >= 4 {
        add(0, 2);
        add(0, t / 2);
        add(1, t);
    }

    let mut molds = Vec::with_capacity(cands.len());
    for &c in &cands {
        molds.push(evaluate_generative_mold(model, &p, h, c.start, c.end, true));
    }

    let (feats, _, _) = assemble_candidate_features(
        t,
        1,
        &cands,
        &molds,
        &[],
        h,
        &[],
        &[],
        None,
        &[],
    );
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

    for i in 0..cands.len() {
        let d_logit = probs[i] - if i == 0 { 1.0 } else { 0.0 };
        let mut d_feat = [0.0f32; FEAT_DIM];
        scorer_backward(model, grad, &feats[i], &caches[i].hidden, d_logit, &mut d_feat);
        mold_p_backward(model, grad, &p, &molds[i], d_feat[0], d_feat[1]);
    }

    let mut d_h = vec![0.0f32; t * D_H];
    let bnd_targets = vec![0.0f32; t];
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

/// Construit le corps d'un prototype structurel abstrait avec des octets entierement disjoints.
fn synthesize_prototype(kind: usize, alpha: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::new();
    match kind {
        0 => {
            // Branchement / Ambiguite : p q ... p r (un signifiant bifurque vers 2 suites distinctes).
            let p = alpha[0];
            let q = alpha[1];
            let r = alpha[2];
            let s = alpha[3];
            let t = alpha[4];
            if rng.next_f32() < 0.5 {
                out.extend_from_slice(&[p, q, s, p, r, t]);
            } else {
                out.extend_from_slice(&[p, q, p, r, s, p, t]);
            }
        }
        1 => {
            // Chaine lineaire injective : zero repetition, zero defaut.
            let n = 6 + rng.usize_range(3);
            for i in 0..n.min(alpha.len()) {
                out.push(alpha[i]);
            }
        }
        2 => {
            // Cycle pur periodique sans defaut.
            if rng.next_f32() < 0.5 {
                for _ in 0..4 {
                    out.push(alpha[0]);
                    out.push(alpha[1]);
                }
            } else {
                for _ in 0..3 {
                    out.push(alpha[0]);
                    out.push(alpha[1]);
                    out.push(alpha[2]);
                }
            }
        }
        3 => {
            // Symetrie / Palindrome.
            let k = 3 + rng.usize_range(2);
            for i in 0..k {
                out.push(alpha[i]);
            }
            if rng.next_f32() < 0.5 {
                out.push(alpha[k]);
            }
            for i in (0..k).rev() {
                out.push(alpha[i]);
            }
        }
        4 => {
            // Rafales / Constance locale.
            let r1 = 3 + rng.usize_range(2);
            let r2 = 2 + rng.usize_range(2);
            for _ in 0..r1 {
                out.push(alpha[0]);
            }
            for _ in 0..r2 {
                out.push(alpha[1]);
            }
        }
        _ => {
            // Paires imbriquees / dualite.
            out.extend_from_slice(&[alpha[0], alpha[1], alpha[2], alpha[3], alpha[2], alpha[1], alpha[0]]);
        }
    }
    out
}

/// Tache d'analogie meta-relationnelle : ZERO octet commun entre requete et definition cible !
fn step_task_structural_analogy(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let n_defs = 4;
    let mut protos: Vec<usize> = (0..6).collect();
    rng.shuffle(&mut protos);
    protos.truncate(n_defs);
    let target_def_pos = rng.usize_range(n_defs);
    let target_proto = protos[target_def_pos];

    // Separateurs aleatoires non-ASCII et alphabets strictement disjoints pour chaque ligne.
    let total_bytes = 3 + (n_defs + 1) * 14;
    let pool = sample_distinct_bytes(rng, total_bytes.min(256));
    let rs = pool[0];
    let fs = pool[1];
    let mut cursor = 2usize;

    let mut next_alpha = |k: usize| -> Vec<u8> {
        let mut a = Vec::with_capacity(k);
        for _ in 0..k {
            a.push(pool[cursor % pool.len()]);
            cursor += 1;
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
            let qa = next_alpha(10);
            let qbody = synthesize_prototype(target_proto, &qa, rng);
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
            let ha = next_alpha(3);
            let ba = next_alpha(10);
            let body = synthesize_prototype(protos[def_idx], &ba, rng);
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

    let delims = EmergentDelimiters {
        record_sep: Some(p.classes[bytes.iter().position(|&b| b == rs).unwrap_or(0)]),
        field_sep: Some(p.classes[bytes.iter().position(|&b| b == fs).unwrap_or(0)]),
        word_sep: None,
        edge_trim: vec![false; p.vocab_size],
    };
    let span_motifs = extract_span_motifs(&p, &delims, &units);

    let mut s_raws = Vec::with_capacity(n_u);
    let mut s_encs = Vec::with_capacity(n_u);
    for u in &units {
        let sr = extract_structural_features(&p, h, u.body_start, u.end);
        s_encs.push(encode_structural_mold(model, &sr));
        s_raws.push(sr);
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
    // Ajouter la perception entiere comme distracteur.
    cands.push(CandidateSpan {
        start: 0,
        end: t,
        unit_idx: None,
    });
    molds.push(evaluate_generative_mold(model, &p, h, 0, t, false));

    let (feats, _, _) = assemble_candidate_features(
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
                d_feat[9],
                &mut d_cause_all[ui],
                &mut d_z_eff_q,
            );
        }
    }

    // Perte contrastive directe sur le Mold structurel (cause def vs effet query).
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
        structural_h_backward(&p, h, units[i].body_start, units[i].end, &d_raw, &mut d_h);
    }

    // Perte directe sur le reseau de focus requete (W_qry, b_qry).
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

/// Construit un dictionnaire relationnel synthetique multi-sauts (sans aucun mot NL) :
/// 70% requetes implicites 2/3 sauts (ZERO mot commun direct avec la cible),
/// 30% requetes explicites 1 saut (reference directe a la tete cible).
fn step_task_multihop_dict(
    model: &PhisharpModel,
    grad: &mut PhisharpModel,
    rng: &mut Rng,
) -> (f32, bool) {
    let alpha = sample_distinct_bytes(rng, 22);
    let rs = alpha[0];
    let fs = alpha[1];
    let ws = alpha[2];
    let sym = &alpha[3..]; // 19 symboles non-separateurs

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
    let n_defs = 8 + rng.usize_range(5);
    let heads: Vec<Vec<u8>> = (0..n_defs).map(|_| make_word(rng, &mut used_words)).collect();
    let stops: Vec<Vec<u8>> = (0..3).map(|_| make_word(rng, &mut used_words)).collect();
    let bridge_terms: Vec<Vec<u8>> = (0..4).map(|_| make_word(rng, &mut used_words)).collect();
    let noise_terms: Vec<Vec<u8>> = (0..14).map(|_| make_word(rng, &mut used_words)).collect();

    let implicit = rng.next_f32() < 0.70;
    let target_def = 0usize;
    let bridge_a = 1usize;
    let bridge_b = 2usize;
    let bridge_c = 3usize;

    let mut def_bodies: Vec<Vec<Vec<u8>>> = vec![Vec::new(); n_defs];
    if implicit {
        // Requete -> (heads[bridge_a], heads[bridge_b], heads[bridge_c]) -> bridge_terms -> target_def !
        // ZERO mot commun entre la requete et target_def !
        def_bodies[bridge_a].push(bridge_terms[0].clone());
        def_bodies[bridge_a].push(bridge_terms[1].clone());
        def_bodies[bridge_b].push(bridge_terms[1].clone());
        def_bodies[bridge_b].push(bridge_terms[2].clone());
        def_bodies[bridge_c].push(bridge_terms[2].clone());
        def_bodies[bridge_c].push(bridge_terms[3].clone());

        def_bodies[target_def].push(bridge_terms[0].clone());
        def_bodies[target_def].push(bridge_terms[1].clone());
        def_bodies[target_def].push(bridge_terms[2].clone());
        def_bodies[target_def].push(bridge_terms[3].clone());
    } else {
        // Requete explicite : vise la tete de target_def.
        for _ in 0..3 {
            def_bodies[target_def].push(noise_terms[rng.usize_range(noise_terms.len())].clone());
        }
    }

    // Ajouter des mots-outils (hubs) partout et du bruit dans les distracteurs.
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

    let query_words: Vec<Vec<u8>> = if implicit {
        vec![
            heads[bridge_a].clone(),
            heads[bridge_b].clone(),
            heads[bridge_c].clone(),
            stops[0].clone(),
        ]
    } else {
        vec![heads[target_def].clone(), stops[0].clone()]
    };

    // Melanger l'ordre des definitions et placer la requete aleatoirement.
    let mut def_order: Vec<usize> = (0..n_defs).collect();
    rng.shuffle(&mut def_order);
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
            bytes.push(ws);
            bytes.push(fs);
            bytes.push(ws);
            let bs = bytes.len();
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
                has_field_sep: true,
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
    let fs_c = p.classes[bytes.iter().position(|&b| b == fs).unwrap_or(0)];
    let ws_c = p.classes[bytes.iter().position(|&b| b == ws).unwrap_or(0)];
    let delims = EmergentDelimiters {
        record_sep: Some(rs_c),
        field_sep: Some(fs_c),
        word_sep: Some(ws_c),
        edge_trim: vec![false; p.vocab_size],
    };
    let span_motifs = extract_span_motifs(&p, &delims, &units);

    let mut s_raws = Vec::with_capacity(n_u);
    let mut s_encs = Vec::with_capacity(n_u);
    for u in &units {
        let sr = extract_structural_features(&p, h, u.body_start, u.end);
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
            c_ext: 0.0,
            c_tot: 0.0,
            f_rel: 0.0,
            f_state: 0.0,
            i_irr: 1.0,
            is_whole: 0.0,
            p_hist: Vec::new(),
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
        c_ext: 0.0,
        c_tot: 1.0,
        f_rel: 1.0,
        f_state: 1.0,
        i_irr: 1.0,
        is_whole: 1.0,
        p_hist: Vec::new(),
        row_max_idx: Vec::new(),
        row_max_val: Vec::new(),
        h_start: 0,
        h_end: t,
        dense_tracked: false,
    });

    let (feats, _, _) = assemble_candidate_features(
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

    let mut d_pmi = vec![0.0f32; n_u];
    let mut d_raw_act = vec![0.0f32; n_u];
    for i in 0..cands.len() {
        let d_logit = probs[i] - if i == target_unit_idx { 1.0 } else { 0.0 };
        let mut d_feat = [0.0f32; FEAT_DIM];
        scorer_backward(model, grad, &feats[i], &caches[i].hidden, d_logit, &mut d_feat);
        if let Some(ui) = cands[i].unit_idx {
            d_pmi[ui] += d_feat[10];
            d_raw_act[ui] += d_feat[11];
        }
    }

    // Perte auxiliaire directe sur la diffusion PMI (hors requete).
    let mut diff_logits = Vec::with_capacity(n_u);
    let mut diff_map = Vec::with_capacity(n_u);
    for ui in 0..n_u {
        if ui == query_unit_idx {
            continue;
        }
        diff_logits.push(4.0 * dc.pmi[ui]);
        diff_map.push(ui);
    }
    let diff_probs = softmax(&diff_logits);
    for (k, &ui) in diff_map.iter().enumerate() {
        d_pmi[ui] += (diff_probs[k] - if ui == target_unit_idx { 1.0 } else { 0.0 }) * 0.6 * 4.0;
    }
    diffusion_backward(model, grad, &dc, &d_pmi, &d_raw_act);

    // Focus requete.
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

    (loss_ce, ok)
}

/// Boucle d'entrainement procedural (Adam + clipping global + decroissance cosinus).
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
    let log_every = (cfg.steps / 10).max(1);

    for step in 1..=cfg.steps {
        grad.zero_out();

        // Chaque pas accumule un mini-batch equilibre couvrant les 4 familles procedurales.
        for family in 0..4 {
            let (loss, ok) = match family {
                0 => step_task_generative(&model, &mut grad, &mut rng),
                1 => step_task_irreducible(&model, &mut grad, &mut rng),
                2 => step_task_structural_analogy(&model, &mut grad, &mut rng),
                _ => step_task_multihop_dict(&model, &mut grad, &mut rng),
            };
            loss_acc[family] += loss;
            if ok {
                ok_acc[family] += 1;
            }
            cnt_acc[family] += 1;
        }

        let mut g_flat = grad.to_flat();
        // Moyenne du mini-batch de taille 4 + nettoyage NaN/Inf eventuel.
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

        // Decroissance cosinus de `lr` vers `0.12 * lr`.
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
            let (l0, a0) = fmt_f(0);
            let (l1, a1) = fmt_f(1);
            let (l2, a2) = fmt_f(2);
            let (l3, a3) = fmt_f(3);
            let _ = writeln!(
                io::stderr(),
                "[train {step:>4}/{}] lr={:.5} | gen={:.3}({:.0}%) irr={:.3}({:.0}%) ana={:.3}({:.0}%) hop={:.3}({:.0}%)",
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
            );
            loss_acc = [0.0; 4];
            ok_acc = [0; 4];
            cnt_acc = [0; 4];
        }
    }

    model
}