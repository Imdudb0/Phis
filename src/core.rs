use crate::math::{
    sigmoid, silu, silu_grad, softmax_backward, softmax_inplace, LayerNormCache, LayerNormGrads,
    LayerNormParams, LinearGrads, LinearParams, Rng,
};
use crate::{D_FF, D_GEOM, D_HEAD, D_IN, D_MODEL, D_STATE, N_HEADS, REFLEXIVE_STEPS};

#[derive(Clone, Debug)]
pub struct EncoderParams {
    pub in_proj: LinearParams, // D_IN -> D_MODEL
    pub in_ln: LayerNormParams,
}

#[derive(Clone, Debug)]
pub struct EncoderGrads {
    pub in_proj: LinearGrads,
    pub in_ln: LayerNormGrads,
}

impl EncoderParams {
    pub fn new(rng: &mut Rng) -> Self {
        Self {
            in_proj: LinearParams::new(D_IN, D_MODEL, rng, 1.0),
            in_ln: LayerNormParams::new(D_MODEL),
        }
    }

    pub fn zeros_grad(&self) -> EncoderGrads {
        EncoderGrads {
            in_proj: self.in_proj.zeros_grad(),
            in_ln: self.in_ln.zeros_grad(),
        }
    }

    pub fn forward(&self, node_feats: &[f32], n: usize) -> (Vec<f32>, Vec<f32>, LayerNormCache) {
        let mut proj = vec![0.0; n * D_MODEL];
        self.in_proj.forward(node_feats, n, &mut proj);
        let (ln_out, ln_cache) = self.in_ln.forward(&proj, n);
        let h0: Vec<f32> = ln_out.iter().map(|&v| silu(v)).collect();
        (h0, proj, ln_cache)
    }

    pub fn backward(
        &self,
        node_feats: &[f32],
        proj: &[f32],
        ln_cache: &LayerNormCache,
        n: usize,
        d_h0: &[f32],
        grads: &mut EncoderGrads,
    ) {
        let mut d_ln = vec![0.0; n * D_MODEL];
        // Note: ln_out = silu^{-1}(h0) n'est pas stocké; recompute depuis xhat*gamma+beta
        for r in 0..n {
            for i in 0..D_MODEL {
                let ln_val =
                    ln_cache.xhat[r * D_MODEL + i] * self.in_ln.gamma[i] + self.in_ln.beta[i];
                d_ln[r * D_MODEL + i] = d_h0[r * D_MODEL + i] * silu_grad(ln_val);
            }
        }
        let mut d_proj = vec![0.0; n * D_MODEL];
        self.in_ln
            .backward(ln_cache, &d_ln, &mut d_proj, &mut grads.in_ln);
        let mut d_feats = vec![0.0; n * D_IN];
        let _ = proj;
        self.in_proj
            .backward(node_feats, n, &d_proj, &mut d_feats, &mut grads.in_proj);
    }
}

impl EncoderGrads {
    pub fn zero(&mut self) {
        self.in_proj.zero();
        self.in_ln.zero();
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.in_proj.add_assign(&other.in_proj);
        self.in_ln.add_assign(&other.in_ln);
    }
}

/// Cœur neuronal réflexif unique (poids identiques appliqués à la perception et à l'espace de travail).
#[derive(Clone, Debug)]
pub struct ReflexiveCoreParams {
    // Projection de similarité relationnelle de l'espace de travail E^(t)
    pub sim_proj: LinearParams, // D_MODEL -> D_STATE
    // Attention relationnelle multi-têtes
    pub ln1: LayerNormParams,
    pub q_proj: LinearParams,    // D_MODEL -> D_MODEL
    pub k_proj: LinearParams,    // D_MODEL -> D_MODEL
    pub v_proj: LinearParams,    // D_MODEL -> D_MODEL
    pub geom_proj: LinearParams, // D_GEOM -> N_HEADS
    pub w_e: Vec<f32>,           // [N_HEADS]
    pub w_pa: Vec<f32>,          // [N_HEADS]
    pub w_causal: Vec<f32>,      // [N_HEADS]
    pub o_proj: LinearParams,    // D_MODEL -> D_MODEL
    // Interaction équivariante sur rôles dynamiques (poids partagés par tous les rôles)
    pub slot_ln: LayerNormParams,
    pub slot_fc1: LinearParams, // D_MODEL -> D_MODEL
    pub slot_fc2: LinearParams, // D_MODEL -> D_MODEL
    pub slot_gate: LinearParams, // D_MODEL -> D_MODEL
    // FFN résiduel
    pub ln2: LayerNormParams,
    pub ff1: LinearParams, // D_MODEL -> D_FF
    pub ff2: LinearParams, // D_FF -> D_MODEL
}

#[derive(Clone, Debug)]
pub struct ReflexiveCoreGrads {
    pub sim_proj: LinearGrads,
    pub ln1: LayerNormGrads,
    pub q_proj: LinearGrads,
    pub k_proj: LinearGrads,
    pub v_proj: LinearGrads,
    pub geom_proj: LinearGrads,
    pub dw_e: Vec<f32>,
    pub dw_pa: Vec<f32>,
    pub dw_causal: Vec<f32>,
    pub o_proj: LinearGrads,
    pub slot_ln: LayerNormGrads,
    pub slot_fc1: LinearGrads,
    pub slot_fc2: LinearGrads,
    pub slot_gate: LinearGrads,
    pub ln2: LayerNormGrads,
    pub ff1: LinearGrads,
    pub ff2: LinearGrads,
}

impl ReflexiveCoreParams {
    pub fn new(rng: &mut Rng) -> Self {
        Self {
            sim_proj: LinearParams::new(D_MODEL, D_STATE, rng, 1.0),
            ln1: LayerNormParams::new(D_MODEL),
            q_proj: LinearParams::new(D_MODEL, D_MODEL, rng, 1.0),
            k_proj: LinearParams::new(D_MODEL, D_MODEL, rng, 1.0),
            v_proj: LinearParams::new(D_MODEL, D_MODEL, rng, 1.0),
            geom_proj: LinearParams::new(D_GEOM, N_HEADS, rng, 0.5),
            w_e: vec![1.5; N_HEADS],
            w_pa: vec![1.0; N_HEADS],
            w_causal: vec![0.3, -0.3, 0.0, 0.5],
            o_proj: LinearParams::new(D_MODEL, D_MODEL, rng, 0.7),
            slot_ln: LayerNormParams::new(D_MODEL),
            slot_fc1: LinearParams::new(D_MODEL, D_MODEL, rng, 1.0),
            slot_fc2: LinearParams::new(D_MODEL, D_MODEL, rng, 0.7),
            slot_gate: LinearParams::new(D_MODEL, D_MODEL, rng, 0.7),
            ln2: LayerNormParams::new(D_MODEL),
            ff1: LinearParams::new(D_MODEL, D_FF, rng, 1.0),
            ff2: LinearParams::new(D_FF, D_MODEL, rng, 0.7),
        }
    }

    pub fn zeros_grad(&self) -> ReflexiveCoreGrads {
        ReflexiveCoreGrads {
            sim_proj: self.sim_proj.zeros_grad(),
            ln1: self.ln1.zeros_grad(),
            q_proj: self.q_proj.zeros_grad(),
            k_proj: self.k_proj.zeros_grad(),
            v_proj: self.v_proj.zeros_grad(),
            geom_proj: self.geom_proj.zeros_grad(),
            dw_e: vec![0.0; N_HEADS],
            dw_pa: vec![0.0; N_HEADS],
            dw_causal: vec![0.0; N_HEADS],
            o_proj: self.o_proj.zeros_grad(),
            slot_ln: self.slot_ln.zeros_grad(),
            slot_fc1: self.slot_fc1.zeros_grad(),
            slot_fc2: self.slot_fc2.zeros_grad(),
            slot_gate: self.slot_gate.zeros_grad(),
            ln2: self.ln2.zeros_grad(),
            ff1: self.ff1.zeros_grad(),
            ff2: self.ff2.zeros_grad(),
        }
    }
}

impl ReflexiveCoreGrads {
    pub fn zero(&mut self) {
        self.sim_proj.zero();
        self.ln1.zero();
        self.q_proj.zero();
        self.k_proj.zero();
        self.v_proj.zero();
        self.geom_proj.zero();
        self.dw_e.fill(0.0);
        self.dw_pa.fill(0.0);
        self.dw_causal.fill(0.0);
        self.o_proj.zero();
        self.slot_ln.zero();
        self.slot_fc1.zero();
        self.slot_fc2.zero();
        self.slot_gate.zero();
        self.ln2.zero();
        self.ff1.zero();
        self.ff2.zero();
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.sim_proj.add_assign(&other.sim_proj);
        self.ln1.add_assign(&other.ln1);
        self.q_proj.add_assign(&other.q_proj);
        self.k_proj.add_assign(&other.k_proj);
        self.v_proj.add_assign(&other.v_proj);
        self.geom_proj.add_assign(&other.geom_proj);
        for h in 0..N_HEADS {
            self.dw_e[h] += other.dw_e[h];
            self.dw_pa[h] += other.dw_pa[h];
            self.dw_causal[h] += other.dw_causal[h];
        }
        self.o_proj.add_assign(&other.o_proj);
        self.slot_ln.add_assign(&other.slot_ln);
        self.slot_fc1.add_assign(&other.slot_fc1);
        self.slot_fc2.add_assign(&other.slot_fc2);
        self.slot_gate.add_assign(&other.slot_gate);
        self.ln2.add_assign(&other.ln2);
        self.ff1.add_assign(&other.ff1);
        self.ff2.add_assign(&other.ff2);
    }
}

#[derive(Clone, Debug)]
pub struct CoreStepCache {
    pub n: usize,
    pub v_count: usize,
    pub compute_sim: bool,
    pub h_in: Vec<f32>,
    pub sim_vec: Vec<f32>, // [n * D_STATE]
    pub e_used: Vec<f32>,  // [n * n]
    pub pa_mat: Vec<f32>,  // [n * n]
    pub h_ln1: Vec<f32>,
    pub ln1_cache: LayerNormCache,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>, // [N_HEADS * n * n]
    pub attn_out: Vec<f32>,
    pub h_mid: Vec<f32>,
    pub s_raw: Vec<f32>,
    pub s_ln: Vec<f32>,
    pub slot_ln_cache: LayerNormCache,
    pub s_fc1_pre: Vec<f32>,
    pub s_fc1_act: Vec<f32>,
    pub s_msg: Vec<f32>,
    pub h_post_slot: Vec<f32>,
    pub h_ln2: Vec<f32>,
    pub ln2_cache: LayerNormCache,
    pub ff1_pre: Vec<f32>,
    pub ff1_act: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct ReflexiveTrajectoryCache {
    pub steps: Vec<CoreStepCache>,
}

impl ReflexiveCoreParams {
    /// Exécute un seul pas réflexif de la procédure partagée.
    pub fn forward_step(
        &self,
        h_in: &[f32],
        e_raw: &[f32],
        geom_feats: &[f32],
        slots: &[usize],
        slot_counts: &[f32],
        n: usize,
        v_count: usize,
        step_idx: usize,
    ) -> (Vec<f32>, Vec<f32>, CoreStepCache) {
        let compute_sim = step_idx > 0;
        let mut sim_vec = Vec::new();
        let mut e_used = vec![0.0; n * n];
        let inv_sim_scale = 1.0 / (D_STATE as f32).sqrt();

        if compute_sim {
            sim_vec = vec![0.0; n * D_STATE];
            self.sim_proj.forward(h_in, n, &mut sim_vec);
            for i in 0..n {
                for j in 0..n {
                    let mut dot = 0.0;
                    for d in 0..D_STATE {
                        dot += sim_vec[i * D_STATE + d] * sim_vec[j * D_STATE + d];
                    }
                    // Perception réflexive: similarité des hypothèses dans l'espace de travail
                    e_used[i * n + j] = sigmoid(dot * inv_sim_scale);
                }
            }
        } else {
            e_used.copy_from_slice(e_raw);
        }

        // Alignement contextuel local E[i, j] * E[i-1, j-1]
        let mut pa_mat = vec![0.0; n * n];
        for i in 1..n {
            for j in 1..n {
                pa_mat[i * n + j] = e_used[i * n + j] * e_used[(i - 1) * n + (j - 1)];
            }
        }

        let (h_ln1, ln1_cache) = self.ln1.forward(h_in, n);
        let mut q = vec![0.0; n * D_MODEL];
        let mut k = vec![0.0; n * D_MODEL];
        let mut v = vec![0.0; n * D_MODEL];
        self.q_proj.forward(&h_ln1, n, &mut q);
        self.k_proj.forward(&h_ln1, n, &mut k);
        self.v_proj.forward(&h_ln1, n, &mut v);

        let mut geom_bias = vec![0.0; n * n * N_HEADS];
        self.geom_proj.forward(geom_feats, n * n, &mut geom_bias);

        let mut attn = vec![0.0; N_HEADS * n * n];
        let mut attn_out = vec![0.0; n * D_MODEL];
        let inv_dh = 1.0 / (D_HEAD as f32).sqrt();
        let mut logits_row = vec![0.0; n];

        for head in 0..N_HEADS {
            let hd_off = head * D_HEAD;
            for i in 0..n {
                let qi = &q[i * D_MODEL + hd_off..i * D_MODEL + hd_off + D_HEAD];
                for j in 0..n {
                    let kj = &k[j * D_MODEL + hd_off..j * D_MODEL + hd_off + D_HEAD];
                    let mut dot = 0.0;
                    for d in 0..D_HEAD {
                        dot += qi[d] * kj[d];
                    }
                    let causal_flag = if j < i { 1.0 } else { 0.0 };
                    let gb = geom_bias[(i * n + j) * N_HEADS + head];
                    logits_row[j] = dot * inv_dh
                        + self.w_e[head] * e_used[i * n + j]
                        + self.w_pa[head] * pa_mat[i * n + j]
                        + self.w_causal[head] * causal_flag
                        + gb;
                }
                let attn_slice = &mut attn[(head * n + i) * n..(head * n + i + 1) * n];
                softmax_inplace(&logits_row, attn_slice);

                let out_i = &mut attn_out[i * D_MODEL + hd_off..i * D_MODEL + hd_off + D_HEAD];
                for j in 0..n {
                    let a = attn_slice[j];
                    let vj = &v[j * D_MODEL + hd_off..j * D_MODEL + hd_off + D_HEAD];
                    for d in 0..D_HEAD {
                        out_i[d] += a * vj[d];
                    }
                }
            }
        }

        let mut o_proj_out = vec![0.0; n * D_MODEL];
        self.o_proj.forward(&attn_out, n, &mut o_proj_out);
        let mut h_mid = vec![0.0; n * D_MODEL];
        for i in 0..(n * D_MODEL) {
            h_mid[i] = h_in[i] + o_proj_out[i];
        }

        // Agrégation et interaction équivariante sur rôles dynamiques
        let mut s_raw = vec![0.0; v_count * D_MODEL];
        for i in 0..n {
            let s = slots[i];
            let denom = slot_counts[s].max(1.0);
            for d in 0..D_MODEL {
                s_raw[s * D_MODEL + d] += h_mid[i * D_MODEL + d] / denom;
            }
        }
        let (s_ln, slot_ln_cache) = self.slot_ln.forward(&s_raw, v_count);
        let mut s_fc1_pre = vec![0.0; v_count * D_MODEL];
        self.slot_fc1.forward(&s_ln, v_count, &mut s_fc1_pre);
        let s_fc1_act: Vec<f32> = s_fc1_pre.iter().map(|&x| silu(x)).collect();
        let mut s_fc2_out = vec![0.0; v_count * D_MODEL];
        self.slot_fc2.forward(&s_fc1_act, v_count, &mut s_fc2_out);

        let mut s_msg = vec![0.0; n * D_MODEL];
        for i in 0..n {
            let s = slots[i];
            s_msg[i * D_MODEL..(i + 1) * D_MODEL]
                .copy_from_slice(&s_fc2_out[s * D_MODEL..(s + 1) * D_MODEL]);
        }
        let mut s_gated = vec![0.0; n * D_MODEL];
        self.slot_gate.forward(&s_msg, n, &mut s_gated);
        let mut h_post_slot = vec![0.0; n * D_MODEL];
        for i in 0..(n * D_MODEL) {
            h_post_slot[i] = h_mid[i] + s_gated[i];
        }

        // FFN résiduel
        let (h_ln2, ln2_cache) = self.ln2.forward(&h_post_slot, n);
        let mut ff1_pre = vec![0.0; n * D_FF];
        self.ff1.forward(&h_ln2, n, &mut ff1_pre);
        let ff1_act: Vec<f32> = ff1_pre.iter().map(|&x| silu(x)).collect();
        let mut ff2_out = vec![0.0; n * D_MODEL];
        self.ff2.forward(&ff1_act, n, &mut ff2_out);
        let mut h_out = vec![0.0; n * D_MODEL];
        for i in 0..(n * D_MODEL) {
            h_out[i] = h_post_slot[i] + ff2_out[i];
        }

        let cache = CoreStepCache {
            n,
            v_count,
            compute_sim,
            h_in: h_in.to_vec(),
            sim_vec,
            e_used,
            pa_mat,
            h_ln1,
            ln1_cache,
            q,
            k,
            v,
            attn,
            attn_out,
            h_mid,
            s_raw,
            s_ln,
            slot_ln_cache,
            s_fc1_pre,
            s_fc1_act,
            s_msg,
            h_post_slot,
            h_ln2,
            ln2_cache,
            ff1_pre,
            ff1_act,
        };
        (h_out, cache.e_used.clone(), cache)
    }

    /// Exécute T itérations réflexives de la même procédure.
    pub fn forward_reflexive(
        &self,
        h0: &[f32],
        e_raw: &[f32],
        geom_feats: &[f32],
        slots: &[usize],
        slot_counts: &[f32],
        n: usize,
        v_count: usize,
    ) -> (Vec<f32>, Vec<f32>, ReflexiveTrajectoryCache) {
        let mut h = h0.to_vec();
        let mut last_e = e_raw.to_vec();
        let mut steps = Vec::with_capacity(REFLEXIVE_STEPS);
        for t in 0..REFLEXIVE_STEPS {
            let (h_next, e_step, step_cache) =
                self.forward_step(&h, e_raw, geom_feats, slots, slot_counts, n, v_count, t);
            h = h_next;
            last_e = e_step;
            steps.push(step_cache);
        }
        (h, last_e, ReflexiveTrajectoryCache { steps })
    }

    /// Rétropropagation d'un pas réflexif vers `d_h_in` et accumulateur `grads`.
    pub fn backward_step(
        &self,
        cache: &CoreStepCache,
        geom_feats: &[f32],
        slots: &[usize],
        slot_counts: &[f32],
        d_h_out: &[f32],
        d_e_out: Option<&[f32]>,
        d_h_in: &mut [f32],
        grads: &mut ReflexiveCoreGrads,
    ) {
        let n = cache.n;
        let v_count = cache.v_count;
        let inv_dh = 1.0 / (D_HEAD as f32).sqrt();
        let inv_sim_scale = 1.0 / (D_STATE as f32).sqrt();

        // FFN résiduel backward
        let mut d_h_post_slot = d_h_out.to_vec();
        let mut d_ff1_act = vec![0.0; n * D_FF];
        self.ff2
            .backward(&cache.ff1_act, n, d_h_out, &mut d_ff1_act, &mut grads.ff2);
        let mut d_ff1_pre = vec![0.0; n * D_FF];
        for i in 0..(n * D_FF) {
            d_ff1_pre[i] = d_ff1_act[i] * silu_grad(cache.ff1_pre[i]);
        }
        let mut d_h_ln2 = vec![0.0; n * D_MODEL];
        self.ff1
            .backward(&cache.h_ln2, n, &d_ff1_pre, &mut d_h_ln2, &mut grads.ff1);
        self.ln2.backward(
            &cache.ln2_cache,
            &d_h_ln2,
            &mut d_h_post_slot,
            &mut grads.ln2,
        );

        // Slot interaction backward
        let mut d_h_mid = d_h_post_slot.clone();
        let mut d_s_msg = vec![0.0; n * D_MODEL];
        self.slot_gate.backward(
            &cache.s_msg,
            n,
            &d_h_post_slot,
            &mut d_s_msg,
            &mut grads.slot_gate,
        );
        let mut d_s_fc2_out = vec![0.0; v_count * D_MODEL];
        for i in 0..n {
            let s = slots[i];
            for d in 0..D_MODEL {
                d_s_fc2_out[s * D_MODEL + d] += d_s_msg[i * D_MODEL + d];
            }
        }
        let mut d_s_fc1_act = vec![0.0; v_count * D_MODEL];
        self.slot_fc2.backward(
            &cache.s_fc1_act,
            v_count,
            &d_s_fc2_out,
            &mut d_s_fc1_act,
            &mut grads.slot_fc2,
        );
        let mut d_s_fc1_pre = vec![0.0; v_count * D_MODEL];
        for i in 0..(v_count * D_MODEL) {
            d_s_fc1_pre[i] = d_s_fc1_act[i] * silu_grad(cache.s_fc1_pre[i]);
        }
        let mut d_s_ln = vec![0.0; v_count * D_MODEL];
        self.slot_fc1.backward(
            &cache.s_ln,
            v_count,
            &d_s_fc1_pre,
            &mut d_s_ln,
            &mut grads.slot_fc1,
        );
        let mut d_s_raw = vec![0.0; v_count * D_MODEL];
        self.slot_ln.backward(
            &cache.slot_ln_cache,
            &d_s_ln,
            &mut d_s_raw,
            &mut grads.slot_ln,
        );
        for i in 0..n {
            let s = slots[i];
            let denom = slot_counts[s].max(1.0);
            for d in 0..D_MODEL {
                d_h_mid[i * D_MODEL + d] += d_s_raw[s * D_MODEL + d] / denom;
            }
        }

        // Attention backward
        for i in 0..(n * D_MODEL) {
            d_h_in[i] += d_h_mid[i];
        }
        let mut d_attn_out = vec![0.0; n * D_MODEL];
        self.o_proj.backward(
            &cache.attn_out,
            n,
            &d_h_mid,
            &mut d_attn_out,
            &mut grads.o_proj,
        );

        let mut d_q = vec![0.0; n * D_MODEL];
        let mut d_k = vec![0.0; n * D_MODEL];
        let mut d_v = vec![0.0; n * D_MODEL];
        let mut d_geom_bias = vec![0.0; n * n * N_HEADS];
        let mut d_e_used = vec![0.0; n * n];
        if let Some(de) = d_e_out {
            for i in 0..(n * n) {
                d_e_used[i] += de[i];
            }
        }
        let mut d_pa_mat = vec![0.0; n * n];
        let mut d_attn_row = vec![0.0; n];
        let mut d_logits_row = vec![0.0; n];

        for head in 0..N_HEADS {
            let hd_off = head * D_HEAD;
            for i in 0..n {
                d_attn_row.fill(0.0);
                let d_out_i = &d_attn_out[i * D_MODEL + hd_off..i * D_MODEL + hd_off + D_HEAD];
                let attn_slice = &cache.attn[(head * n + i) * n..(head * n + i + 1) * n];
                for j in 0..n {
                    let vj = &cache.v[j * D_MODEL + hd_off..j * D_MODEL + hd_off + D_HEAD];
                    let dvj = &mut d_v[j * D_MODEL + hd_off..j * D_MODEL + hd_off + D_HEAD];
                    let a = attn_slice[j];
                    let mut da = 0.0;
                    for d in 0..D_HEAD {
                        da += d_out_i[d] * vj[d];
                        dvj[d] += d_out_i[d] * a;
                    }
                    d_attn_row[j] = da;
                }

                d_logits_row.fill(0.0);
                softmax_backward(attn_slice, &d_attn_row, &mut d_logits_row);

                let qi = &cache.q[i * D_MODEL + hd_off..i * D_MODEL + hd_off + D_HEAD];
                let dqi = &mut d_q[i * D_MODEL + hd_off..i * D_MODEL + hd_off + D_HEAD];
                for j in 0..n {
                    let g = d_logits_row[j];
                    let kj = &cache.k[j * D_MODEL + hd_off..j * D_MODEL + hd_off + D_HEAD];
                    let dkj = &mut d_k[j * D_MODEL + hd_off..j * D_MODEL + hd_off + D_HEAD];
                    for d in 0..D_HEAD {
                        dqi[d] += g * inv_dh * kj[d];
                        dkj[d] += g * inv_dh * qi[d];
                    }
                    let idx = i * n + j;
                    grads.dw_e[head] += g * cache.e_used[idx];
                    grads.dw_pa[head] += g * cache.pa_mat[idx];
                    if j < i {
                        grads.dw_causal[head] += g;
                    }
                    d_e_used[idx] += g * self.w_e[head];
                    d_pa_mat[idx] += g * self.w_pa[head];
                    d_geom_bias[idx * N_HEADS + head] += g;
                }
            }
        }

        let mut d_geom_feats = vec![0.0; n * n * D_GEOM];
        self.geom_proj.backward(
            geom_feats,
            n * n,
            &d_geom_bias,
            &mut d_geom_feats,
            &mut grads.geom_proj,
        );

        let mut d_h_ln1 = vec![0.0; n * D_MODEL];
        self.q_proj
            .backward(&cache.h_ln1, n, &d_q, &mut d_h_ln1, &mut grads.q_proj);
        self.k_proj
            .backward(&cache.h_ln1, n, &d_k, &mut d_h_ln1, &mut grads.k_proj);
        self.v_proj
            .backward(&cache.h_ln1, n, &d_v, &mut d_h_ln1, &mut grads.v_proj);
        self.ln1
            .backward(&cache.ln1_cache, &d_h_ln1, d_h_in, &mut grads.ln1);

        // Alignement pa_mat[i, j] = e_used[i, j] * e_used[i-1, j-1]
        for i in 1..n {
            for j in 1..n {
                let g = d_pa_mat[i * n + j];
                if g != 0.0 {
                    d_e_used[i * n + j] += g * cache.e_used[(i - 1) * n + (j - 1)];
                    d_e_used[(i - 1) * n + (j - 1)] += g * cache.e_used[i * n + j];
                }
            }
        }

        // Similarité réflexive E^(t) -> d_h_in
        if cache.compute_sim {
            let mut d_sim_vec = vec![0.0; n * D_STATE];
            for i in 0..n {
                for j in 0..n {
                    let e = cache.e_used[i * n + j];
                    let g = d_e_used[i * n + j] * e * (1.0 - e) * inv_sim_scale;
                    if g != 0.0 {
                        for d in 0..D_STATE {
                            d_sim_vec[i * D_STATE + d] += g * cache.sim_vec[j * D_STATE + d];
                            d_sim_vec[j * D_STATE + d] += g * cache.sim_vec[i * D_STATE + d];
                        }
                    }
                }
            }
            self.sim_proj
                .backward(&cache.h_in, n, &d_sim_vec, d_h_in, &mut grads.sim_proj);
        }
    }

    pub fn backward_reflexive(
        &self,
        traj: &ReflexiveTrajectoryCache,
        geom_feats: &[f32],
        slots: &[usize],
        slot_counts: &[f32],
        d_h_final: &[f32],
        d_e_final: Option<&[f32]>,
        d_h0_out: &mut [f32],
        grads: &mut ReflexiveCoreGrads,
    ) {
        let mut cur_dh = d_h_final.to_vec();
        let mut first = true;
        for step_cache in traj.steps.iter().rev() {
            let mut next_dh = vec![0.0; step_cache.n * D_MODEL];
            let de = if first {
                first = false;
                d_e_final
            } else {
                None
            };
            self.backward_step(
                step_cache,
                geom_feats,
                slots,
                slot_counts,
                &cur_dh,
                de,
                &mut next_dh,
                grads,
            );
            cur_dh = next_dh;
        }
        for i in 0..d_h0_out.len() {
            d_h0_out[i] += cur_dh[i];
        }
    }
}