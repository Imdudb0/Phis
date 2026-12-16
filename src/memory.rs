use crate::math::{
    softmax_backward, softmax_inplace, tanh_grad, LayerNormGrads, LayerNormParams, LinearGrads,
    LinearParams, Rng,
};
use crate::{D_MODEL, D_MOLD, D_STATE, L_SUB};

#[derive(Clone, Debug)]
pub struct MemoryProjectorParams {
    pub k_proj: LinearParams,       // D_MODEL -> D_STATE
    pub v_proj: LinearParams,       // D_MODEL -> D_STATE
    pub op_q: LinearParams,         // D_MODEL -> D_STATE
    pub op_k: LinearParams,         // D_MODEL -> D_STATE
    pub sub_q: Vec<LinearParams>,   // L_SUB * (D_MODEL -> D_STATE)
    pub sub_k: LinearParams,        // D_MODEL -> D_STATE
    pub sub_stop: LinearParams,     // D_MODEL -> L_SUB
    pub mold_ctx_proj: LinearParams, // D_MODEL -> D_MOLD
    pub mold_ctx_ln: LayerNormParams,
}

#[derive(Clone, Debug)]
pub struct MemoryProjectorGrads {
    pub k_proj: LinearGrads,
    pub v_proj: LinearGrads,
    pub op_q: LinearGrads,
    pub op_k: LinearGrads,
    pub sub_q: Vec<LinearGrads>,
    pub sub_k: LinearGrads,
    pub sub_stop: LinearGrads,
    pub mold_ctx_proj: LinearGrads,
    pub mold_ctx_ln: LayerNormGrads,
}

impl MemoryProjectorParams {
    pub fn new(rng: &mut Rng) -> Self {
        let mut sub_q = Vec::with_capacity(L_SUB);
        for _ in 0..L_SUB {
            sub_q.push(LinearParams::new(D_MODEL, D_STATE, rng, 1.0));
        }
        Self {
            k_proj: LinearParams::new(D_MODEL, D_STATE, rng, 1.0),
            v_proj: LinearParams::new(D_MODEL, D_STATE, rng, 1.0),
            op_q: LinearParams::new(D_MODEL, D_STATE, rng, 1.0),
            op_k: LinearParams::new(D_MODEL, D_STATE, rng, 1.0),
            sub_q,
            sub_k: LinearParams::new(D_MODEL, D_STATE, rng, 1.0),
            sub_stop: LinearParams::new(D_MODEL, L_SUB, rng, 0.5),
            mold_ctx_proj: LinearParams::new(D_MODEL, D_MOLD, rng, 1.0),
            mold_ctx_ln: LayerNormParams::new(D_MOLD),
        }
    }

    pub fn zeros_grad(&self) -> MemoryProjectorGrads {
        MemoryProjectorGrads {
            k_proj: self.k_proj.zeros_grad(),
            v_proj: self.v_proj.zeros_grad(),
            op_q: self.op_q.zeros_grad(),
            op_k: self.op_k.zeros_grad(),
            sub_q: self.sub_q.iter().map(|l| l.zeros_grad()).collect(),
            sub_k: self.sub_k.zeros_grad(),
            sub_stop: self.sub_stop.zeros_grad(),
            mold_ctx_proj: self.mold_ctx_proj.zeros_grad(),
            mold_ctx_ln: self.mold_ctx_ln.zeros_grad(),
        }
    }
}

impl MemoryProjectorGrads {
    pub fn zero(&mut self) {
        self.k_proj.zero();
        self.v_proj.zero();
        self.op_q.zero();
        self.op_k.zero();
        for l in &mut self.sub_q {
            l.zero();
        }
        self.sub_k.zero();
        self.sub_stop.zero();
        self.mold_ctx_proj.zero();
        self.mold_ctx_ln.zero();
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.k_proj.add_assign(&other.k_proj);
        self.v_proj.add_assign(&other.v_proj);
        self.op_q.add_assign(&other.op_q);
        self.op_k.add_assign(&other.op_k);
        for (a, b) in self.sub_q.iter_mut().zip(&other.sub_q) {
            a.add_assign(b);
        }
        self.sub_k.add_assign(&other.sub_k);
        self.sub_stop.add_assign(&other.sub_stop);
        self.mold_ctx_proj.add_assign(&other.mold_ctx_proj);
        self.mold_ctx_ln.add_assign(&other.mold_ctx_ln);
    }
}

/// État en ligne de la mémoire matricielle associé à une perception active.
#[derive(Clone, Debug)]
pub struct OnlineMatrixMemory {
    pub l_cap: usize,
    pub w_cap: usize,
    pub v_count: usize,
    /// Transition causale rapide [D_STATE * D_STATE]
    pub m_struct: Vec<f32>,
    /// Liaison équivariante état -> rôle [D_STATE * v_count]
    pub m_slot: Vec<f32>,
    /// Opérateur de permutation/morphisme entre rôles [v_count * v_count]
    pub m_op: Vec<f32>,
    /// Tenseur de substitution / expansion [v_count * L_SUB * v_count]
    pub m_sub: Vec<f32>,
    /// Probabilité d'arrêt d'expansion par rôle [v_count * L_SUB]
    pub m_sub_stop: Vec<f32>,
    /// Descripteur global du Moule projeté depuis M [D_MOLD]
    pub z_mold: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct MemoryCache {
    pub n: usize,
    pub v_count: usize,
    pub temp: f32,
    pub h_in: Vec<f32>,
    pub k_pre: Vec<f32>,
    pub k_vec: Vec<f32>,
    pub v_pre: Vec<f32>,
    pub v_vec: Vec<f32>,
    pub op_q: Vec<f32>,
    pub op_k: Vec<f32>,
    pub op_attn: Vec<f32>,     // [n * n]
    pub sub_q: Vec<Vec<f32>>,  // L_SUB * [n * D_STATE]
    pub sub_k: Vec<f32>,       // [n * D_STATE]
    pub sub_attn: Vec<Vec<f32>>, // L_SUB * [n * n]
    pub stop_logits: Vec<f32>, // [n * L_SUB]
    pub h_mean: Vec<f32>,      // [D_MODEL]
    pub z_pre: Vec<f32>,       // [D_MOLD]
    pub z_ln_cache: crate::math::LayerNormCache,
}

#[derive(Clone, Debug)]
pub struct MemoryGradsOut {
    pub d_m_struct: Vec<f32>,
    pub d_m_slot: Vec<f32>,
    pub d_m_op: Vec<f32>,
    pub d_m_sub: Vec<f32>,
    pub d_m_sub_stop: Vec<f32>,
    pub d_z_mold: Vec<f32>,
}

impl OnlineMatrixMemory {
    pub fn empty(l_cap: usize, w_cap: usize, v_count: usize) -> Self {
        let vc = v_count.max(1);
        Self {
            l_cap,
            w_cap,
            v_count: vc,
            m_struct: vec![0.0; D_STATE * D_STATE],
            m_slot: vec![0.0; D_STATE * vc],
            m_op: vec![0.0; vc * vc],
            m_sub: vec![0.0; vc * L_SUB * vc],
            m_sub_stop: vec![0.0; vc * L_SUB],
            z_mold: vec![0.0; D_MOLD],
        }
    }

    pub fn zeros_grad_out(&self) -> MemoryGradsOut {
        MemoryGradsOut {
            d_m_struct: vec![0.0; self.m_struct.len()],
            d_m_slot: vec![0.0; self.m_slot.len()],
            d_m_op: vec![0.0; self.m_op.len()],
            d_m_sub: vec![0.0; self.m_sub.len()],
            d_m_sub_stop: vec![0.0; self.m_sub_stop.len()],
            d_z_mold: vec![0.0; self.z_mold.len()],
        }
    }

    /// Projette et met à jour en ligne la mémoire matricielle depuis l'espace de travail final `h`.
    pub fn build_from_workspace(
        params: &MemoryProjectorParams,
        h: &[f32],
        slots: &[usize],
        slot_counts: &[f32],
        n: usize,
        v_count: usize,
        l_cap: usize,
        w_cap: usize,
        temp: f32,
        prev_struct: Option<&[f32]>,
    ) -> (Self, MemoryCache) {
        let mut mem = Self::empty(l_cap, w_cap, v_count);
        let inv_scale = 1.0 / (D_STATE as f32).sqrt();
        let norm_n = (n.max(1) as f32).sqrt();

        // 1. Clés et valeurs causales pour M_struct & M_slot
        let mut k_pre = vec![0.0; n * D_STATE];
        let mut v_pre = vec![0.0; n * D_STATE];
        params.k_proj.forward(h, n, &mut k_pre);
        params.v_proj.forward(h, n, &mut v_pre);

        let k_vec: Vec<f32> = k_pre.iter().map(|&x| x.tanh()).collect();
        let v_vec: Vec<f32> = v_pre.iter().map(|&x| x.tanh()).collect();

        if let Some(prev) = prev_struct {
            for i in 0..mem.m_struct.len() {
                mem.m_struct[i] = 0.25 * prev[i];
            }
        }
        if n > 1 {
            let step_scale = 1.0 / ((n - 1) as f32);
            for i in 0..(n - 1) {
                let ki = &k_vec[i * D_STATE..(i + 1) * D_STATE];
                let vp = &v_vec[(i + 1) * D_STATE..(i + 2) * D_STATE];
                for r in 0..D_STATE {
                    for c in 0..D_STATE {
                        mem.m_struct[r * D_STATE + c] += step_scale * vp[r] * ki[c];
                    }
                }
            }
        }

        for i in 0..n {
            let s = slots[i];
            let denom = slot_counts[s].max(1.0);
            let ki = &k_vec[i * D_STATE..(i + 1) * D_STATE];
            for r in 0..D_STATE {
                mem.m_slot[r * v_count + s] += ki[r] / denom;
            }
        }
        let _ = norm_n;

        // 2. Opérateur équivariant M_op [v_count x v_count]
        let mut op_q = vec![0.0; n * D_STATE];
        let mut op_k = vec![0.0; n * D_STATE];
        params.op_q.forward(h, n, &mut op_q);
        params.op_k.forward(h, n, &mut op_k);

        let mut op_attn = vec![0.0; n * n];
        let mut logits_row = vec![0.0; n];
        for i in 0..n {
            let qi = &op_q[i * D_STATE..(i + 1) * D_STATE];
            for j in 0..n {
                let kj = &op_k[j * D_STATE..(j + 1) * D_STATE];
                let mut dot = 0.0;
                for d in 0..D_STATE {
                    dot += qi[d] * kj[d];
                }
                logits_row[j] = dot * inv_scale;
            }
            softmax_inplace(&logits_row, &mut op_attn[i * n..(i + 1) * n]);
        }

        let mut raw_op = vec![0.0; v_count * v_count];
        for i in 0..n {
            let a = slots[i];
            let denom = slot_counts[a].max(1.0);
            for j in 0..n {
                let b = slots[j];
                raw_op[a * v_count + b] += op_attn[i * n + j] / denom;
            }
        }
        let mut row_tmp = vec![0.0; v_count];
        for a in 0..v_count {
            for b in 0..v_count {
                row_tmp[b] = raw_op[a * v_count + b] * temp;
            }
            softmax_inplace(&row_tmp, &mut mem.m_op[a * v_count..(a + 1) * v_count]);
        }

        // 3. Tenseur équivariant d'expansion / substitution M_sub [v_count x L_SUB x v_count]
        let mut sub_k = vec![0.0; n * D_STATE];
        params.sub_k.forward(h, n, &mut sub_k);
        let mut sub_q = Vec::with_capacity(L_SUB);
        let mut sub_attn = Vec::with_capacity(L_SUB);

        for r in 0..L_SUB {
            let mut sq = vec![0.0; n * D_STATE];
            params.sub_q[r].forward(h, n, &mut sq);
            let mut sa = vec![0.0; n * n];
            for i in 0..n {
                let qi = &sq[i * D_STATE..(i + 1) * D_STATE];
                for j in 0..n {
                    let kj = &sub_k[j * D_STATE..(j + 1) * D_STATE];
                    let mut dot = 0.0;
                    for d in 0..D_STATE {
                        dot += qi[d] * kj[d];
                    }
                    logits_row[j] = dot * inv_scale;
                }
                softmax_inplace(&logits_row, &mut sa[i * n..(i + 1) * n]);
            }
            let mut raw_sub_r = vec![0.0; v_count * v_count];
            for i in 0..n {
                let a = slots[i];
                let denom = slot_counts[a].max(1.0);
                for j in 0..n {
                    let b = slots[j];
                    raw_sub_r[a * v_count + b] += sa[i * n + j] / denom;
                }
            }
            for a in 0..v_count {
                for b in 0..v_count {
                    row_tmp[b] = raw_sub_r[a * v_count + b] * temp;
                }
                let offset = (a * L_SUB + r) * v_count;
                softmax_inplace(&row_tmp, &mut mem.m_sub[offset..offset + v_count]);
            }
            sub_q.push(sq);
            sub_attn.push(sa);
        }

        // 4. Arrêt d'expansion par rôle
        let mut stop_logits = vec![0.0; n * L_SUB];
        params.sub_stop.forward(h, n, &mut stop_logits);
        let mut raw_stop = vec![0.0; v_count * L_SUB];
        for i in 0..n {
            let a = slots[i];
            let denom = slot_counts[a].max(1.0);
            for r in 0..L_SUB {
                raw_stop[a * L_SUB + r] += stop_logits[i * L_SUB + r] / denom;
            }
        }
        for a in 0..v_count {
            softmax_inplace(
                &raw_stop[a * L_SUB..(a + 1) * L_SUB],
                &mut mem.m_sub_stop[a * L_SUB..(a + 1) * L_SUB],
            );
        }

        // 5. Descripteur global z_mold
        let mut h_mean = vec![0.0; D_MODEL];
        let inv_n = 1.0 / (n.max(1) as f32);
        for i in 0..n {
            for d in 0..D_MODEL {
                h_mean[d] += h[i * D_MODEL + d] * inv_n;
            }
        }
        let mut z_pre = vec![0.0; D_MOLD];
        params.mold_ctx_proj.forward(&h_mean, 1, &mut z_pre);
        let (z_ln, z_ln_cache) = params.mold_ctx_ln.forward(&z_pre, 1);
        mem.z_mold = z_ln;

        let cache = MemoryCache {
            n,
            v_count,
            temp,
            h_in: h.to_vec(),
            k_pre,
            k_vec,
            v_pre,
            v_vec,
            op_q,
            op_k,
            op_attn,
            sub_q,
            sub_k,
            sub_attn,
            stop_logits,
            h_mean,
            z_pre,
            z_ln_cache,
        };
        (mem, cache)
    }

    /// Rétropropagation exacte à travers la construction de la mémoire matricielle.
    pub fn backward(
        &self,
        params: &MemoryProjectorParams,
        cache: &MemoryCache,
        slots: &[usize],
        slot_counts: &[f32],
        g_out: &MemoryGradsOut,
        d_h_out: &mut [f32],
        grads: &mut MemoryProjectorGrads,
    ) {
        let n = cache.n;
        let v_count = cache.v_count;
        let inv_scale = 1.0 / (D_STATE as f32).sqrt();

        // 5. z_mold backward
        let mut d_z_pre = vec![0.0; D_MOLD];
        params.mold_ctx_ln.backward(
            &cache.z_ln_cache,
            &g_out.d_z_mold,
            &mut d_z_pre,
            &mut grads.mold_ctx_ln,
        );
        let mut d_h_mean = vec![0.0; D_MODEL];
        params.mold_ctx_proj.backward(
            &cache.h_mean,
            1,
            &d_z_pre,
            &mut d_h_mean,
            &mut grads.mold_ctx_proj,
        );
        let inv_n = 1.0 / (n.max(1) as f32);
        for i in 0..n {
            for d in 0..D_MODEL {
                d_h_out[i * D_MODEL + d] += d_h_mean[d] * inv_n;
            }
        }

        // 4. m_sub_stop backward
        let mut d_raw_stop = vec![0.0; v_count * L_SUB];
        for a in 0..v_count {
            softmax_backward(
                &self.m_sub_stop[a * L_SUB..(a + 1) * L_SUB],
                &g_out.d_m_sub_stop[a * L_SUB..(a + 1) * L_SUB],
                &mut d_raw_stop[a * L_SUB..(a + 1) * L_SUB],
            );
        }
        let mut d_stop_logits = vec![0.0; n * L_SUB];
        for i in 0..n {
            let a = slots[i];
            let denom = slot_counts[a].max(1.0);
            for r in 0..L_SUB {
                d_stop_logits[i * L_SUB + r] = d_raw_stop[a * L_SUB + r] / denom;
            }
        }
        params.sub_stop.backward(
            &cache.h_in,
            n,
            &d_stop_logits,
            d_h_out,
            &mut grads.sub_stop,
        );

        // 3. m_sub backward
        let mut d_sub_k = vec![0.0; n * D_STATE];
        for r in 0..L_SUB {
            let mut d_raw_sub = vec![0.0; v_count * v_count];
            for a in 0..v_count {
                let offset = (a * L_SUB + r) * v_count;
                let mut d_row = vec![0.0; v_count];
                softmax_backward(
                    &self.m_sub[offset..offset + v_count],
                    &g_out.d_m_sub[offset..offset + v_count],
                    &mut d_row,
                );
                for b in 0..v_count {
                    d_raw_sub[a * v_count + b] = d_row[b] * cache.temp;
                }
            }

            let mut d_sa = vec![0.0; n * n];
            for i in 0..n {
                let a = slots[i];
                let denom = slot_counts[a].max(1.0);
                for j in 0..n {
                    let b = slots[j];
                    d_sa[i * n + j] += d_raw_sub[a * v_count + b] / denom;
                }
            }

            let mut d_sub_q_r = vec![0.0; n * D_STATE];
            let mut d_logits_row = vec![0.0; n];
            for i in 0..n {
                d_logits_row.fill(0.0);
                softmax_backward(
                    &cache.sub_attn[r][i * n..(i + 1) * n],
                    &d_sa[i * n..(i + 1) * n],
                    &mut d_logits_row,
                );
                let qi = &cache.sub_q[r][i * D_STATE..(i + 1) * D_STATE];
                let dqi = &mut d_sub_q_r[i * D_STATE..(i + 1) * D_STATE];
                for j in 0..n {
                    let g = d_logits_row[j] * inv_scale;
                    let kj = &cache.sub_k[j * D_STATE..(j + 1) * D_STATE];
                    let dkj = &mut d_sub_k[j * D_STATE..(j + 1) * D_STATE];
                    for d in 0..D_STATE {
                        dqi[d] += g * kj[d];
                        dkj[d] += g * qi[d];
                    }
                }
            }
            params.sub_q[r].backward(
                &cache.h_in,
                n,
                &d_sub_q_r,
                d_h_out,
                &mut grads.sub_q[r],
            );
        }
        params
            .sub_k
            .backward(&cache.h_in, n, &d_sub_k, d_h_out, &mut grads.sub_k);

        // 2. m_op backward
        let mut d_raw_op = vec![0.0; v_count * v_count];
        for a in 0..v_count {
            let mut d_row = vec![0.0; v_count];
            softmax_backward(
                &self.m_op[a * v_count..(a + 1) * v_count],
                &g_out.d_m_op[a * v_count..(a + 1) * v_count],
                &mut d_row,
            );
            for b in 0..v_count {
                d_raw_op[a * v_count + b] = d_row[b] * cache.temp;
            }
        }
        let mut d_op_attn = vec![0.0; n * n];
        for i in 0..n {
            let a = slots[i];
            let denom = slot_counts[a].max(1.0);
            for j in 0..n {
                let b = slots[j];
                d_op_attn[i * n + j] += d_raw_op[a * v_count + b] / denom;
            }
        }
        let mut d_op_q = vec![0.0; n * D_STATE];
        let mut d_op_k = vec![0.0; n * D_STATE];
        let mut d_logits_row = vec![0.0; n];
        for i in 0..n {
            d_logits_row.fill(0.0);
            softmax_backward(
                &cache.op_attn[i * n..(i + 1) * n],
                &d_op_attn[i * n..(i + 1) * n],
                &mut d_logits_row,
            );
            let qi = &cache.op_q[i * D_STATE..(i + 1) * D_STATE];
            let dqi = &mut d_op_q[i * D_STATE..(i + 1) * D_STATE];
            for j in 0..n {
                let g = d_logits_row[j] * inv_scale;
                let kj = &cache.op_k[j * D_STATE..(j + 1) * D_STATE];
                let dkj = &mut d_op_k[j * D_STATE..(j + 1) * D_STATE];
                for d in 0..D_STATE {
                    dqi[d] += g * kj[d];
                    dkj[d] += g * qi[d];
                }
            }
        }
        params
            .op_q
            .backward(&cache.h_in, n, &d_op_q, d_h_out, &mut grads.op_q);
        params
            .op_k
            .backward(&cache.h_in, n, &d_op_k, d_h_out, &mut grads.op_k);

        // 1. m_struct & m_slot backward
        let mut d_k_vec = vec![0.0; n * D_STATE];
        let mut d_v_vec = vec![0.0; n * D_STATE];

        for i in 0..n {
            let s = slots[i];
            let denom = slot_counts[s].max(1.0);
            for r in 0..D_STATE {
                d_k_vec[i * D_STATE + r] += g_out.d_m_slot[r * v_count + s] / denom;
            }
        }

        if n > 1 {
            let step_scale = 1.0 / ((n - 1) as f32);
            for i in 0..(n - 1) {
                let ki = &cache.k_vec[i * D_STATE..(i + 1) * D_STATE];
                let vp = &cache.v_vec[(i + 1) * D_STATE..(i + 2) * D_STATE];
                for r in 0..D_STATE {
                    for c in 0..D_STATE {
                        let g = g_out.d_m_struct[r * D_STATE + c] * step_scale;
                        d_v_vec[(i + 1) * D_STATE + r] += g * ki[c];
                        d_k_vec[i * D_STATE + c] += g * vp[r];
                    }
                }
            }
        }

        let mut d_k_pre = vec![0.0; n * D_STATE];
        let mut d_v_pre = vec![0.0; n * D_STATE];
        for i in 0..(n * D_STATE) {
            d_k_pre[i] = d_k_vec[i] * tanh_grad(cache.k_vec[i]);
            d_v_pre[i] = d_v_vec[i] * tanh_grad(cache.v_vec[i]);
        }
        params
            .k_proj
            .backward(&cache.h_in, n, &d_k_pre, d_h_out, &mut grads.k_proj);
        params
            .v_proj
            .backward(&cache.h_in, n, &d_v_pre, d_h_out, &mut grads.v_proj);
    }
}