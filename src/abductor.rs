use crate::memory::{
    EncoderCache, EquivariantEncoder, MemoryWriteCache, OnlineMatrixMemory, RelationalView,
    ALPHABET_SIZE,
};
use crate::tensor::{
    gelu, gelu_backward, matmul, matmul_backward, matmul_nt, matmul_nt_backward, read_f64,
    read_f64_vec, read_u64, row_softmax, row_softmax_backward, sigmoid, sigmoid_backward,
    write_f64, write_f64_slice, write_u64, LayerNorm, LayerNormCache, Linear, Rng, Tensor2D,
};

#[derive(Clone, Debug)]
pub struct HypothesisCoreCache {
    pub queries_in: Tensor2D,
    pub workspace: Tensor2D,
    pub q_norm: Tensor2D,
    pub ln_q_cache: LayerNormCache,
    pub kv_norm: Tensor2D,
    pub ln_kv_cache: LayerNormCache,
    pub q: Tensor2D,
    pub k: Tensor2D,
    pub v: Tensor2D,
    pub attn: Tensor2D,
    pub ctx: Tensor2D,
    pub u1_norm: Tensor2D,
    pub ln_ffn_cache: LayerNormCache,
    pub ffn_pre: Tensor2D,
    pub ffn_act: Tensor2D,
}

/// Noyau neuronal partagé de la procédure d'abduction.
/// Appliqué récursivement / réflexivement :
/// - Passe 0 : observe des hypothèses H^(1) depuis l'espace de travail [Z_obs ; M_read].
/// - Passe 1+ : l'espace de travail élargi [Z_obs ; M_read ; H^(1)] redevient une perception
///   pour cette MÊME procédure, produisant des méta-hypothèses H^(2) (hypothèses sur les hypothèses).
#[derive(Clone, Debug)]
pub struct AbductiveProcedureCore {
    pub dim: usize,
    pub ln_q: LayerNorm,
    pub ln_kv: LayerNorm,
    pub w_q: Linear,
    pub w_k: Linear,
    pub w_v: Linear,
    pub w_o: Linear,
    pub ln_ffn: LayerNorm,
    pub w_ffn1: Linear,
    pub w_ffn2: Linear,
}

impl AbductiveProcedureCore {
    pub fn new(dim: usize, rng: &mut Rng) -> Self {
        Self {
            dim,
            ln_q: LayerNorm::new(dim),
            ln_kv: LayerNorm::new(dim),
            w_q: Linear::new(dim, dim, rng),
            w_k: Linear::new(dim, dim, rng),
            w_v: Linear::new(dim, dim, rng),
            w_o: Linear::new(dim, dim, rng),
            ln_ffn: LayerNorm::new(dim),
            w_ffn1: Linear::new(dim, dim * 2, rng),
            w_ffn2: Linear::new(dim * 2, dim, rng),
        }
    }

    pub fn forward(
        &self,
        workspace: &Tensor2D,
        queries_in: &Tensor2D,
    ) -> (Tensor2D, HypothesisCoreCache) {
        let (q_norm, ln_q_cache) = self.ln_q.forward(queries_in);
        let (kv_norm, ln_kv_cache) = self.ln_kv.forward(workspace);

        let q = self.w_q.forward(&q_norm);
        let k = self.w_k.forward(&kv_norm);
        let v = self.w_v.forward(&kv_norm);

        let scale = 1.0 / (self.dim as f64).sqrt();
        let mut scores = matmul_nt(&q, &k);
        scores.scale_inplace(scale);

        let attn = row_softmax(&scores, 1.0);
        let ctx = matmul(&attn, &v);
        let attn_out = self.w_o.forward(&ctx);

        let mut u1 = queries_in.clone();
        u1.add_inplace(&attn_out);

        let (u1_norm, ln_ffn_cache) = self.ln_ffn.forward(&u1);
        let ffn_pre = self.w_ffn1.forward(&u1_norm);
        let ffn_act = gelu(&ffn_pre);
        let ffn_out = self.w_ffn2.forward(&ffn_act);

        let mut queries_out = u1;
        queries_out.add_inplace(&ffn_out);

        let cache = HypothesisCoreCache {
            queries_in: queries_in.clone(),
            workspace: workspace.clone(),
            q_norm,
            ln_q_cache,
            kv_norm,
            ln_kv_cache,
            q,
            k,
            v,
            attn,
            ctx,
            u1_norm,
            ln_ffn_cache,
            ffn_pre,
            ffn_act,
        };
        (queries_out, cache)
    }
    
    /// Rétropropagation analytique retournant `(grad_conclusion, grad_mem_read)`.
    pub fn backward(
        &mut self,
        cache: &MoldCache,
        total_mem_rows: usize,
        grad_regen_g: &Tensor2D,
    ) -> (Tensor2D, Tensor2D) {
        let scale = 1.0 / (self.dim as f64).sqrt();
        let mut grad_logits_g = sigmoid_backward(&cache.regen_g, grad_regen_g);
        grad_logits_g.scale_inplace(scale);

        let mut grad_phi = Tensor2D::zeros(cache.phi.rows, cache.phi.cols);
        let mut grad_phi_b = Tensor2D::zeros(cache.phi.rows, cache.phi.cols);
        matmul_nt_backward(
            &cache.phi,
            &cache.phi,
            &grad_logits_g,
            &mut grad_phi,
            &mut grad_phi_b,
        );
        grad_phi.add_inplace(&grad_phi_b);

        let grad_phi_pre = gelu_backward(&cache.phi_pre, &grad_phi);
        let grad_mold = self.w_regen.backward(&cache.mold, &grad_phi_pre);
        let grad_mold_raw = self.ln_mold.backward(&cache.ln_mold_cache, &grad_mold);

        let mut grad_mem_slice = self.w_mself.backward(&cache.mem_slice, &grad_mold_raw);

        let mut grad_ref_weights =
            Tensor2D::zeros(cache.ref_weights.rows, cache.ref_weights.cols);
        let mut grad_cv = Tensor2D::zeros(cache.cv.rows, cache.cv.cols);
        matmul_backward(
            &cache.ref_weights,
            &cache.cv,
            &grad_mold_raw,
            &mut grad_ref_weights,
            &mut grad_cv,
        );

        let mut grad_m_scores = row_softmax_backward(&cache.ref_weights, &grad_ref_weights, 1.0);
        grad_m_scores.scale_inplace(scale);

        let mut grad_mq = Tensor2D::zeros(cache.mq.rows, cache.mq.cols);
        let mut grad_ck = Tensor2D::zeros(cache.ck.rows, cache.ck.cols);
        matmul_nt_backward(
            &cache.mq,
            &cache.ck,
            &grad_m_scores,
            &mut grad_mq,
            &mut grad_ck,
        );

        grad_mem_slice.add_inplace(&self.w_mq.backward(&cache.mem_slice, &grad_mq));

        let mut grad_conclusion = self.w_ck.backward(&cache.conclusion, &grad_ck);
        grad_conclusion.add_inplace(&self.w_cv.backward(&cache.conclusion, &grad_cv));

        let mut grad_mem_read = Tensor2D::zeros(total_mem_rows, self.dim);
        for r in 0..cache.effect_len {
            grad_mem_read
                .row_mut(r)
                .copy_from_slice(grad_mem_slice.row(r));
        }

        (grad_conclusion, grad_mem_read)
    }

    pub fn zero_grad(&mut self) {
        self.ln_q.zero_grad();
        self.ln_kv.zero_grad();
        self.w_q.zero_grad();
        self.w_k.zero_grad();
        self.w_v.zero_grad();
        self.w_o.zero_grad();
        self.ln_ffn.zero_grad();
        self.w_ffn1.zero_grad();
        self.w_ffn2.zero_grad();
    }

    pub fn step_adamw(
        &mut self,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: usize,
    ) {
        self.ln_q.step_adamw(lr, beta1, beta2, eps, step);
        self.ln_kv.step_adamw(lr, beta1, beta2, eps, step);
        self.w_q.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_k.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_v.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_o.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.ln_ffn.step_adamw(lr, beta1, beta2, eps, step);
        self.w_ffn1.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_ffn2.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_u64(buf, self.dim as u64);
        self.ln_q.write_to(buf);
        self.ln_kv.write_to(buf);
        self.w_q.write_to(buf);
        self.w_k.write_to(buf);
        self.w_v.write_to(buf);
        self.w_o.write_to(buf);
        self.ln_ffn.write_to(buf);
        self.w_ffn1.write_to(buf);
        self.w_ffn2.write_to(buf);
    }

    pub fn read_from(data: &[u8], offset: &mut usize) -> Result<Self, String> {
        let dim = read_u64(data, offset)? as usize;
        let ln_q = LayerNorm::read_from(data, offset)?;
        let ln_kv = LayerNorm::read_from(data, offset)?;
        let w_q = Linear::read_from(data, offset)?;
        let w_k = Linear::read_from(data, offset)?;
        let w_v = Linear::read_from(data, offset)?;
        let w_o = Linear::read_from(data, offset)?;
        let ln_ffn = LayerNorm::read_from(data, offset)?;
        let w_ffn1 = Linear::read_from(data, offset)?;
        let w_ffn2 = Linear::read_from(data, offset)?;
        Ok(Self {
            dim,
            ln_q,
            ln_kv,
            w_q,
            w_k,
            w_v,
            w_o,
            ln_ffn,
            w_ffn1,
            w_ffn2,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SynthesizerCache {
    pub h_all: Tensor2D,
    pub cq_norm: Tensor2D,
    pub ln_cq_cache: LayerNormCache,
    pub hk_norm: Tensor2D,
    pub ln_hk_cache: LayerNormCache,
    pub cq: Tensor2D,
    pub hk: Tensor2D,
    pub hv: Tensor2D,
    pub c_attn: Tensor2D,
    pub c_ctx: Tensor2D,
    pub c_norm: Tensor2D,
    pub ln_cout_cache: LayerNormCache,
    pub ffn_pre: Tensor2D,
    pub ffn_act: Tensor2D,
}

/// Synthétiseur de conclusion causale : tire une conclusion compacte (rang K_c)
/// à partir des hypothèses de 1er ordre H^(1) et des méta-hypothèses H^(2).
#[derive(Clone, Debug)]
pub struct ConclusionSynthesizer {
    pub dim: usize,
    pub cause_rank: usize,
    pub cause_slots: Tensor2D,
    pub grad_cause_slots: Tensor2D,
    m_slots: Tensor2D,
    v_slots: Tensor2D,
    pub ln_cq: LayerNorm,
    pub ln_hk: LayerNorm,
    pub w_cq: Linear,
    pub w_hk: Linear,
    pub w_hv: Linear,
    pub w_co: Linear,
    pub ln_cout: LayerNorm,
    pub w_c1: Linear,
    pub w_c2: Linear,
}

impl ConclusionSynthesizer {
    pub fn new(dim: usize, cause_rank: usize, rng: &mut Rng) -> Self {
        Self {
            dim,
            cause_rank,
            cause_slots: Tensor2D::xavier_uniform(cause_rank, dim, rng),
            grad_cause_slots: Tensor2D::zeros(cause_rank, dim),
            m_slots: Tensor2D::zeros(cause_rank, dim),
            v_slots: Tensor2D::zeros(cause_rank, dim),
            ln_cq: LayerNorm::new(dim),
            ln_hk: LayerNorm::new(dim),
            w_cq: Linear::new(dim, dim, rng),
            w_hk: Linear::new(dim, dim, rng),
            w_hv: Linear::new(dim, dim, rng),
            w_co: Linear::new(dim, dim, rng),
            ln_cout: LayerNorm::new(dim),
            w_c1: Linear::new(dim, dim * 2, rng),
            w_c2: Linear::new(dim * 2, dim, rng),
        }
    }

    pub fn forward(&self, h1: &Tensor2D, h2: &Tensor2D) -> (Tensor2D, SynthesizerCache) {
        let h_all = Tensor2D::concat_rows(h1, h2);
        let (cq_norm, ln_cq_cache) = self.ln_cq.forward(&self.cause_slots);
        let (hk_norm, ln_hk_cache) = self.ln_hk.forward(&h_all);

        let cq = self.w_cq.forward(&cq_norm);
        let hk = self.w_hk.forward(&hk_norm);
        let hv = self.w_hv.forward(&hk_norm);

        let scale = 1.0 / (self.dim as f64).sqrt();
        let mut c_scores = matmul_nt(&cq, &hk);
        c_scores.scale_inplace(scale);
        let c_attn = row_softmax(&c_scores, 1.0);
        let c_ctx = matmul(&c_attn, &hv);

        let mut c_pre = self.cause_slots.clone();
        c_pre.add_inplace(&self.w_co.forward(&c_ctx));

        let (c_norm, ln_cout_cache) = self.ln_cout.forward(&c_pre);
        let ffn_pre = self.w_c1.forward(&c_norm);
        let ffn_act = gelu(&ffn_pre);
        let mut conclusion = c_norm.clone();
        conclusion.add_inplace(&self.w_c2.forward(&ffn_act));

        let cache = SynthesizerCache {
            h_all,
            cq_norm,
            ln_cq_cache,
            hk_norm,
            ln_hk_cache,
            cq,
            hk,
            hv,
            c_attn,
            c_ctx,
            c_norm,
            ln_cout_cache,
            ffn_pre,
            ffn_act,
        };
        (conclusion, cache)
    }

    /// Rétropropagation analytique retournant `(grad_h1, grad_h2)`.
    pub fn backward(
        &mut self,
        h1_rows: usize,
        h2_rows: usize,
        cache: &SynthesizerCache,
        grad_conclusion: &Tensor2D,
    ) -> (Tensor2D, Tensor2D) {
        let mut grad_c_norm = grad_conclusion.clone();
        let grad_ffn_act = self.w_c2.backward(&cache.ffn_act, grad_conclusion);
        let grad_ffn_pre = gelu_backward(&cache.ffn_pre, &grad_ffn_act);
        grad_c_norm.add_inplace(&self.w_c1.backward(&cache.c_norm, &grad_ffn_pre));

        let grad_c_pre = self.ln_cout.backward(&cache.ln_cout_cache, &grad_c_norm);
        self.grad_cause_slots.add_inplace(&grad_c_pre);

        let grad_c_ctx = self.w_co.backward(&cache.c_ctx, &grad_c_pre);
        let mut grad_c_attn = Tensor2D::zeros(cache.c_attn.rows, cache.c_attn.cols);
        let mut grad_hv = Tensor2D::zeros(cache.hv.rows, cache.hv.cols);
        matmul_backward(
            &cache.c_attn,
            &cache.hv,
            &grad_c_ctx,
            &mut grad_c_attn,
            &mut grad_hv,
        );

        let scale = 1.0 / (self.dim as f64).sqrt();
        let mut grad_c_scores = row_softmax_backward(&cache.c_attn, &grad_c_attn, 1.0);
        grad_c_scores.scale_inplace(scale);

        let mut grad_cq = Tensor2D::zeros(cache.cq.rows, cache.cq.cols);
        let mut grad_hk = Tensor2D::zeros(cache.hk.rows, cache.hk.cols);
        matmul_nt_backward(
            &cache.cq,
            &cache.hk,
            &grad_c_scores,
            &mut grad_cq,
            &mut grad_hk,
        );

        let grad_cq_norm = self.w_cq.backward(&cache.cq_norm, &grad_cq);
        self.grad_cause_slots
            .add_inplace(&self.ln_cq.backward(&cache.ln_cq_cache, &grad_cq_norm));

        let mut grad_hk_norm = self.w_hk.backward(&cache.hk_norm, &grad_hk);
        grad_hk_norm.add_inplace(&self.w_hv.backward(&cache.hk_norm, &grad_hv));

        let grad_h_all = self.ln_hk.backward(&cache.ln_hk_cache, &grad_hk_norm);
        let grad_h1 = grad_h_all.slice_rows(0, h1_rows);
        let grad_h2 = grad_h_all.slice_rows(h1_rows, h2_rows);
        (grad_h1, grad_h2)
    }

    pub fn zero_grad(&mut self) {
        self.grad_cause_slots.fill_zero();
        self.ln_cq.zero_grad();
        self.ln_hk.zero_grad();
        self.w_cq.zero_grad();
        self.w_hk.zero_grad();
        self.w_hv.zero_grad();
        self.w_co.zero_grad();
        self.ln_cout.zero_grad();
        self.w_c1.zero_grad();
        self.w_c2.zero_grad();
    }

    pub fn step_adamw(&mut self, lr: f64, step: usize) {
        let beta1: f64 = 0.9;
        let beta2: f64 = 0.999;
        let eps: f64 = 1e-8;
        let weight_decay: f64 = 1e-4;

        let t = step.max(1) as f64;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);

        for i in 0..self.cause_slots.data.len() {
            let g = self.grad_cause_slots.data[i].clamp(-5.0, 5.0);
            self.m_slots.data[i] = beta1 * self.m_slots.data[i] + (1.0 - beta1) * g;
            self.v_slots.data[i] = beta2 * self.v_slots.data[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m_slots.data[i] / bc1;
            let v_hat = self.v_slots.data[i] / bc2;
            let w = self.cause_slots.data[i];
            self.cause_slots.data[i] = w - lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * w);
        }

        self.ln_cq.step_adamw(lr, beta1, beta2, eps, step);
        self.ln_hk.step_adamw(lr, beta1, beta2, eps, step);
        self.w_cq.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_hk.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_hv.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_co.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.ln_cout.step_adamw(lr, beta1, beta2, eps, step);
        self.w_c1.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_c2.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_u64(buf, self.dim as u64);
        write_u64(buf, self.cause_rank as u64);
        write_f64_slice(buf, &self.cause_slots.data);
        self.ln_cq.write_to(buf);
        self.ln_hk.write_to(buf);
        self.w_cq.write_to(buf);
        self.w_hk.write_to(buf);
        self.w_hv.write_to(buf);
        self.w_co.write_to(buf);
        self.ln_cout.write_to(buf);
        self.w_c1.write_to(buf);
        self.w_c2.write_to(buf);
    }

    pub fn read_from(data: &[u8], offset: &mut usize) -> Result<Self, String> {
        let dim = read_u64(data, offset)? as usize;
        let cause_rank = read_u64(data, offset)? as usize;
        let slots_data = read_f64_vec(data, offset, cause_rank * dim)?;
        let ln_cq = LayerNorm::read_from(data, offset)?;
        let ln_hk = LayerNorm::read_from(data, offset)?;
        let w_cq = Linear::read_from(data, offset)?;
        let w_hk = Linear::read_from(data, offset)?;
        let w_hv = Linear::read_from(data, offset)?;
        let w_co = Linear::read_from(data, offset)?;
        let ln_cout = LayerNorm::read_from(data, offset)?;
        let w_c1 = Linear::read_from(data, offset)?;
        let w_c2 = Linear::read_from(data, offset)?;
        Ok(Self {
            dim,
            cause_rank,
            cause_slots: Tensor2D::from_vec(cause_rank, dim, slots_data),
            grad_cause_slots: Tensor2D::zeros(cause_rank, dim),
            m_slots: Tensor2D::zeros(cause_rank, dim),
            v_slots: Tensor2D::zeros(cause_rank, dim),
            ln_cq,
            ln_hk,
            w_cq,
            w_hk,
            w_hv,
            w_co,
            ln_cout,
            w_c1,
            w_c2,
        })
    }
}

#[derive(Clone, Debug)]
pub struct MoldCache {
    pub effect_len: usize,
    pub mem_slice: Tensor2D,
    pub conclusion: Tensor2D,
    pub mq: Tensor2D,
    pub ck: Tensor2D,
    pub cv: Tensor2D,
    pub ref_weights: Tensor2D,
    pub ln_mold_cache: LayerNormCache,
    pub mold: Tensor2D,
    pub phi_pre: Tensor2D,
    pub phi: Tensor2D,
    pub regen_g: Tensor2D,
}

/// Projecteur de Moule (Mold) : calcule un Moule par projection référentielle
/// de la Conclusion sur la mémoire matricielle en ligne M, puis régénère
/// la structure méta-relationnelle abstraite de l'effet pour vérification.
#[derive(Clone, Debug)]
pub struct MoldProjector {
    pub dim: usize,
    pub w_mq: Linear,
    pub w_ck: Linear,
    pub w_cv: Linear,
    pub w_mself: Linear,
    pub ln_mold: LayerNorm,
    pub w_regen: Linear,
}

impl MoldProjector {
    pub fn new(dim: usize, rng: &mut Rng) -> Self {
        Self {
            dim,
            w_mq: Linear::new(dim, dim, rng),
            w_ck: Linear::new(dim, dim, rng),
            w_cv: Linear::new(dim, dim, rng),
            w_mself: Linear::new(dim, dim, rng),
            ln_mold: LayerNorm::new(dim),
            w_regen: Linear::new(dim, dim, rng),
        }
    }

    pub fn forward(
        &self,
        conclusion: &Tensor2D,
        mem_read: &Tensor2D,
        effect_len: usize,
    ) -> (Tensor2D, MoldCache) {
        assert!(
            effect_len <= mem_read.rows,
            "effect_len ({}) dépasse la capacité L_m ({}) de la mémoire matricielle",
            effect_len,
            mem_read.rows
        );
        let mem_slice = mem_read.slice_rows(0, effect_len);
        let mq = self.w_mq.forward(&mem_slice);
        let ck = self.w_ck.forward(conclusion);
        let cv = self.w_cv.forward(conclusion);

        let scale = 1.0 / (self.dim as f64).sqrt();
        let mut m_scores = matmul_nt(&mq, &ck);
        m_scores.scale_inplace(scale);
        let ref_weights = row_softmax(&m_scores, 1.0);
        let projected_cause = matmul(&ref_weights, &cv);

        let mut mold_raw = self.w_mself.forward(&mem_slice);
        mold_raw.add_inplace(&projected_cause);

        let (mold, ln_mold_cache) = self.ln_mold.forward(&mold_raw);
        let phi_pre = self.w_regen.forward(&mold);
        let phi = gelu(&phi_pre);

        let mut logits_g = matmul_nt(&phi, &phi);
        logits_g.scale_inplace(scale);
        let regen_g = sigmoid(&logits_g);

        let cache = MoldCache {
            effect_len,
            mem_slice,
            conclusion: conclusion.clone(),
            mq,
            ck,
            cv,
            ref_weights,
            ln_mold_cache,
            mold,
            phi_pre,
            phi,
            regen_g: regen_g.clone(),
        };
        (regen_g, cache)
    }

    /// Rétropropagation analytique retournant `(grad_conclusion, grad_mem_read)`.
    pub fn backward(
        &mut self,
        cache: &MoldCache,
        total_mem_rows: usize,
        grad_regen_g: &Tensor2D,
    ) -> (Tensor2D, Tensor2D) {
        let scale = 1.0 / (self.dim as f64).sqrt();
        let mut grad_logits_g = sigmoid_backward(&cache.regen_g, grad_regen_g);
        grad_logits_g.scale_inplace(scale);

        let mut grad_phi = Tensor2D::zeros(cache.phi.rows, cache.phi.cols);
        matmul_nt_backward(
            &cache.phi,
            &cache.phi,
            &grad_logits_g,
            &mut grad_phi,
            &mut grad_phi,
        );

        let grad_phi_pre = gelu_backward(&cache.phi_pre, &grad_phi);
        let grad_mold = self.w_regen.backward(&cache.mold, &grad_phi_pre);
        let grad_mold_raw = self.ln_mold.backward(&cache.ln_mold_cache, &grad_mold);

        let mut grad_mem_slice = self.w_mself.backward(&cache.mem_slice, &grad_mold_raw);

        let mut grad_ref_weights =
            Tensor2D::zeros(cache.ref_weights.rows, cache.ref_weights.cols);
        let mut grad_cv = Tensor2D::zeros(cache.cv.rows, cache.cv.cols);
        matmul_backward(
            &cache.ref_weights,
            &cache.cv,
            &grad_mold_raw,
            &mut grad_ref_weights,
            &mut grad_cv,
        );

        let mut grad_m_scores = row_softmax_backward(&cache.ref_weights, &grad_ref_weights, 1.0);
        grad_m_scores.scale_inplace(scale);

        let mut grad_mq = Tensor2D::zeros(cache.mq.rows, cache.mq.cols);
        let mut grad_ck = Tensor2D::zeros(cache.ck.rows, cache.ck.cols);
        matmul_nt_backward(
            &cache.mq,
            &cache.ck,
            &grad_m_scores,
            &mut grad_mq,
            &mut grad_ck,
        );

        grad_mem_slice.add_inplace(&self.w_mq.backward(&cache.mem_slice, &grad_mq));

        let mut grad_conclusion = self.w_ck.backward(&cache.conclusion, &grad_ck);
        grad_conclusion.add_inplace(&self.w_cv.backward(&cache.conclusion, &grad_cv));

        let mut grad_mem_read = Tensor2D::zeros(total_mem_rows, self.dim);
        for r in 0..cache.effect_len {
            grad_mem_read
                .row_mut(r)
                .copy_from_slice(grad_mem_slice.row(r));
        }

        (grad_conclusion, grad_mem_read)
    }

    pub fn zero_grad(&mut self) {
        self.w_mq.zero_grad();
        self.w_ck.zero_grad();
        self.w_cv.zero_grad();
        self.w_mself.zero_grad();
        self.ln_mold.zero_grad();
        self.w_regen.zero_grad();
    }

    pub fn step_adamw(
        &mut self,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: usize,
    ) {
        self.w_mq.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_ck.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_cv.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.w_mself.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.ln_mold.step_adamw(lr, beta1, beta2, eps, step);
        self.w_regen.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_u64(buf, self.dim as u64);
        self.w_mq.write_to(buf);
        self.w_ck.write_to(buf);
        self.w_cv.write_to(buf);
        self.w_mself.write_to(buf);
        self.ln_mold.write_to(buf);
        self.w_regen.write_to(buf);
    }

    pub fn read_from(data: &[u8], offset: &mut usize) -> Result<Self, String> {
        let dim = read_u64(data, offset)? as usize;
        let w_mq = Linear::read_from(data, offset)?;
        let w_ck = Linear::read_from(data, offset)?;
        let w_cv = Linear::read_from(data, offset)?;
        let w_mself = Linear::read_from(data, offset)?;
        let ln_mold = LayerNorm::read_from(data, offset)?;
        let w_regen = Linear::read_from(data, offset)?;
        Ok(Self {
            dim,
            w_mq,
            w_ck,
            w_cv,
            w_mself,
            ln_mold,
            w_regen,
        })
    }
}

#[derive(Clone, Debug)]
pub struct StepForwardTrace {
    pub z_obs: Tensor2D,
    pub enc_cache: EncoderCache,
    pub mem_write_cache: MemoryWriteCache,
    pub mem_read: Tensor2D,
    pub mem_read_cache: LayerNormCache,
    pub z_mean: Tensor2D,
    pub h1: Tensor2D,
    pub core_cache_0: HypothesisCoreCache,
    pub h2: Tensor2D,
    pub core_cache_1: HypothesisCoreCache,
    pub conclusion: Tensor2D,
    pub synth_cache: SynthesizerCache,
    pub regen_g: Tensor2D,
    pub mold_cache: MoldCache,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConjectureStatus {
    /// Perception incomplète (fenêtre perçue < longueur réelle) : conjecture provisoire.
    Conjecture,
    /// Perception complète et Moule régénérant l'effet sous le seuil de fidélité.
    VerifiedConclusion,
    /// Perception complète mais le Moule n'atteint pas le seuil de régénération exact.
    UnverifiedConjecture,
}

#[derive(Clone, Debug)]
pub struct WideningStepReport {
    pub step_index: usize,
    pub range_start: usize,
    pub range_end: usize,
    pub perceived_len: usize,
    pub total_len: usize,
    pub prior_conjecture_preserved: Option<bool>,
    pub prior_conjecture_mold_mse: Option<f64>,
    pub refinement_cycles: usize,
    pub mold_mse: f64,
    pub regeneration_fidelity: f64,
    pub status: ConjectureStatus,
    pub conclusion: Tensor2D,
    pub hypotheses_l1: Tensor2D,
    pub meta_hypotheses_l2: Tensor2D,
}

#[derive(Clone, Debug)]
pub struct AbductionReport {
    pub total_bytes: usize,
    pub capacity_len: usize,
    pub capacity_width: usize,
    pub mold_threshold: f64,
    pub steps: Vec<WideningStepReport>,
    pub final_status: ConjectureStatus,
    pub final_mold_mse: f64,
    pub final_fidelity: f64,
    pub permutation_equivariance_error: f64,
    pub final_conclusion: Tensor2D,
}

/// Agent connexioniste complet Phisharp :
/// - Équivariant aux permutations de valeurs Sigma_256 (sans contenu)
/// - Mémoire matricielle en ligne M in R^{L_m x W_m} fixant littéralement la capacité d'un coup
/// - Abduction réflexive (hypothèses -> méta-hypothèses sur le même espace de travail)
/// - Vérification par projection de Moule (Mold) sur la mémoire matricielle
/// - Gestion des conjectures lors de l'élargissement progressif de la perception.
#[derive(Clone, Debug)]
pub struct PhisharpAgent {
    pub encoder: EquivariantEncoder,
    pub memory: OnlineMatrixMemory,
    pub num_hypotheses: usize,
    pub cause_rank: usize,
    pub mold_threshold: f64,
    pub hyp_slots: Tensor2D,
    pub grad_hyp_slots: Tensor2D,
    m_hyp_slots: Tensor2D,
    v_hyp_slots: Tensor2D,
    pub seed_obs_proj: Linear,
    pub core: AbductiveProcedureCore,
    pub synthesizer: ConclusionSynthesizer,
    pub mold_projector: MoldProjector,
}

impl PhisharpAgent {
    pub fn new(
        capacity_len: usize,
        capacity_width: usize,
        sym_dim: usize,
        num_hypotheses: usize,
        cause_rank: usize,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        Self {
            encoder: EquivariantEncoder::new(sym_dim, capacity_width, &mut rng),
            memory: OnlineMatrixMemory::new(capacity_len, capacity_width, &mut rng),
            num_hypotheses,
            cause_rank,
            mold_threshold: 0.045,
            hyp_slots: Tensor2D::xavier_uniform(num_hypotheses, capacity_width, &mut rng),
            grad_hyp_slots: Tensor2D::zeros(num_hypotheses, capacity_width),
            m_hyp_slots: Tensor2D::zeros(num_hypotheses, capacity_width),
            v_hyp_slots: Tensor2D::zeros(num_hypotheses, capacity_width),
            seed_obs_proj: Linear::new(capacity_width, capacity_width, &mut rng),
            core: AbductiveProcedureCore::new(capacity_width, &mut rng),
            synthesizer: ConclusionSynthesizer::new(capacity_width, cause_rank, &mut rng),
            mold_projector: MoldProjector::new(capacity_width, &mut rng),
        }
    }

    pub fn parameter_count(&self) -> usize {
        let l_size = |l: &Linear| l.weight.data.len() + l.bias.len();
        let ln_size = |ln: &LayerNorm| ln.gamma.len() + ln.beta.len();
        l_size(&self.encoder.sym_self1)
            + l_size(&self.encoder.sym_pool1)
            + ln_size(&self.encoder.sym_ln1)
            + l_size(&self.encoder.sym_self2)
            + l_size(&self.encoder.sym_pool2)
            + ln_size(&self.encoder.sym_ln2)
            + l_size(&self.encoder.fuse_proj)
            + ln_size(&self.encoder.out_ln)
            + l_size(&self.memory.key_proj)
            + l_size(&self.memory.val_proj)
            + ln_size(&self.memory.read_ln)
            + self.hyp_slots.data.len()
            + l_size(&self.seed_obs_proj)
            + ln_size(&self.core.ln_q)
            + ln_size(&self.core.ln_kv)
            + l_size(&self.core.w_q)
            + l_size(&self.core.w_k)
            + l_size(&self.core.w_v)
            + l_size(&self.core.w_o)
            + ln_size(&self.core.ln_ffn)
            + l_size(&self.core.w_ffn1)
            + l_size(&self.core.w_ffn2)
            + self.synthesizer.cause_slots.data.len()
            + ln_size(&self.synthesizer.ln_cq)
            + ln_size(&self.synthesizer.ln_hk)
            + l_size(&self.synthesizer.w_cq)
            + l_size(&self.synthesizer.w_hk)
            + l_size(&self.synthesizer.w_hv)
            + l_size(&self.synthesizer.w_co)
            + ln_size(&self.synthesizer.ln_cout)
            + l_size(&self.synthesizer.w_c1)
            + l_size(&self.synthesizer.w_c2)
            + l_size(&self.mold_projector.w_mq)
            + l_size(&self.mold_projector.w_ck)
            + l_size(&self.mold_projector.w_cv)
            + l_size(&self.mold_projector.w_mself)
            + ln_size(&self.mold_projector.ln_mold)
            + l_size(&self.mold_projector.w_regen)
    }

    fn compute_mean_row(z: &Tensor2D) -> Tensor2D {
        let mut mean = vec![0.0; z.cols];
        for r in 0..z.rows {
            let zr = z.row(r);
            for c in 0..z.cols {
                mean[c] += zr[c];
            }
        }
        let inv = 1.0 / (z.rows.max(1) as f64);
        for v in &mut mean {
            *v *= inv;
        }
        Tensor2D::from_vec(1, z.cols, mean)
    }

    fn build_initial_queries(&self, z_mean: &Tensor2D) -> Tensor2D {
        let seed_bias = self.seed_obs_proj.forward(z_mean);
        let bias_row = seed_bias.row(0);
        let mut q0 = self.hyp_slots.clone();
        for h in 0..self.num_hypotheses {
            let row = q0.row_mut(h);
            for c in 0..self.memory.capacity_width {
                row[c] += bias_row[c];
            }
        }
        q0
    }

    /// Exécute un cycle complet d'abduction sur une fenêtre `view` (len <= L_m) :
    /// 1. Encodage relationnel invariant aux permutations Sigma_256
    /// 2. Écriture associative en ligne dans la mémoire matricielle M
    /// 3. Observation d'hypothèses H^(1) sur [Z_obs ; M_read]
    /// 4. Ré-application réflexive sur [Z_obs ; M_read ; H^(1)] -> méta-hypothèses H^(2)
    /// 5. Synthèse de la conclusion causale C
    /// 6. Projection référentielle de Moule sur M et régénération méta-relationnelle G_hat.
    pub fn forward_step(
        &mut self,
        view: &RelationalView,
        decay: f64,
        plasticity: f64,
    ) -> StepForwardTrace {
        let (z_obs, _u_sym, enc_cache) = self.encoder.forward(view);
        let mem_write_cache = self.memory.write_perception(&z_obs, decay, plasticity);
        let (mem_read, mem_read_cache) = self.memory.read_context();

        let z_mean = Self::compute_mean_row(&z_obs);
        let q0 = self.build_initial_queries(&z_mean);

        // Espace de travail initial W^(0) = [Z_obs ; M_read]
        let w0 = Tensor2D::concat_rows(&z_obs, &mem_read);

        // Passe 0 : observation des hypothèses H^(1)
        let (h1, core_cache_0) = self.core.forward(&w0, &q0);

        // Passe 1 (réflexive) : l'espace de travail élargi [W^(0) ; H^(1)] est perçu par la même procédure
        let w1 = Tensor2D::concat_rows(&w0, &h1);
        let (h2, core_cache_1) = self.core.forward(&w1, &h1);

        // Synthèse de la conclusion causale
        let (conclusion, synth_cache) = self.synthesizer.forward(&h1, &h2);

        // Calcul du Moule par projection référentielle sur la mémoire matricielle
        let (regen_g, mold_cache) =
            self.mold_projector
                .forward(&conclusion, &mem_read, view.len);

        StepForwardTrace {
            z_obs,
            enc_cache,
            mem_write_cache,
            mem_read,
            mem_read_cache,
            z_mean,
            h1,
            core_cache_0,
            h2,
            core_cache_1,
            conclusion,
            synth_cache,
            regen_g,
            mold_cache,
        }
    }

    /// Rétropropagation analytique de bout en bout pour un cycle d'abduction.
    /// Retourne `(loss_regen, loss_diversity)`.
    pub fn backward_step(
        &mut self,
        view: &RelationalView,
        trace: &StepForwardTrace,
        diversity_weight: f64,
    ) -> (f64, f64) {
        let target_g = view.target_meta_relation();
        let k = view.len;
        let elems = (k * k) as f64;

        let mut sum_sq = 0.0;
        let mut grad_regen_g = Tensor2D::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let diff = trace.regen_g.get(i, j) - target_g.get(i, j);
                sum_sq += diff * diff;
                grad_regen_g.set(i, j, (2.0 / elems) * diff);
            }
        }
        let loss_regen = sum_sq / elems;

        // Régularisation de diversité des hypothèses (évite l'effondrement sur un mode unique)
        let (loss_div_h1, mut grad_h1_div) =
            Self::hypothesis_diversity_grad(&trace.h1, diversity_weight);
        let (loss_div_h2, grad_h2_div) =
            Self::hypothesis_diversity_grad(&trace.h2, diversity_weight);

        // 1. Backward Moule -> Conclusion & Mémoire
        let (grad_conclusion, grad_mem_from_mold) =
            self.mold_projector
                .backward(&trace.mold_cache, self.memory.capacity_len, &grad_regen_g);

        // 2. Backward Synthétiseur de Conclusion -> H^(1) & H^(2)
        let (grad_h1_synth, mut grad_h2_total) = self.synthesizer.backward(
            trace.h1.rows,
            trace.h2.rows,
            &trace.synth_cache,
            &grad_conclusion,
        );
        grad_h2_total.add_inplace(&grad_h2_div);

        // 3. Backward Passe Réflexive 1 (méta-hypothèses)
        let (grad_h1_from_q1, grad_w1) = self.core.backward(&trace.core_cache_1, &grad_h2_total);
        let w0_rows = trace.z_obs.rows + self.memory.capacity_len;
        let grad_w0_from_r1 = grad_w1.slice_rows(0, w0_rows);
        let grad_h1_from_w1 = grad_w1.slice_rows(w0_rows, trace.h1.rows);

        let mut grad_h1_total = grad_h1_synth;
        grad_h1_total.add_inplace(&grad_h1_from_q1);
        grad_h1_total.add_inplace(&grad_h1_from_w1);
        grad_h1_total.add_inplace(&grad_h1_div);

        // 4. Backward Passe Réflexive 0 (hypothèses de 1er ordre)
        let (grad_q0, mut grad_w0_total) = self.core.backward(&trace.core_cache_0, &grad_h1_total);
        grad_w0_total.add_inplace(&grad_w0_from_r1);

        // Gradients vers les slots initiaux d'hypothèses et la projection moyenne
        self.grad_hyp_slots.add_inplace(&grad_q0);
        let mut grad_seed_bias = Tensor2D::zeros(1, self.memory.capacity_width);
        for h in 0..grad_q0.rows {
            let gr = grad_q0.row(h);
            let dst = grad_seed_bias.row_mut(0);
            for c in 0..self.memory.capacity_width {
                dst[c] += gr[c];
            }
        }
        let grad_z_mean = self.seed_obs_proj.backward(&trace.z_mean, &grad_seed_bias);

        // Séparation du gradient de W^(0) en Z_obs et M_read
        let mut grad_z_total = grad_w0_total.slice_rows(0, trace.z_obs.rows);
        let mut grad_mem_total = grad_w0_total.slice_rows(trace.z_obs.rows, self.memory.capacity_len);
        grad_mem_total.add_inplace(&grad_mem_from_mold);

        // 5. Backward Mémoire Matricielle en Ligne
        let grad_z_from_mem = self.memory.backward_read_and_write(
            &trace.z_obs,
            &trace.mem_read_cache,
            &trace.mem_write_cache,
            &grad_mem_total,
        );
        grad_z_total.add_inplace(&grad_z_from_mem);

        let inv_k = 1.0 / (trace.z_obs.rows.max(1) as f64);
        let gz_mean_row = grad_z_mean.row(0);
        for r in 0..grad_z_total.rows {
            let dst = grad_z_total.row_mut(r);
            for c in 0..self.memory.capacity_width {
                dst[c] += gz_mean_row[c] * inv_k;
            }
        }

        // 6. Backward Encodeur Équivariant Sigma_256
        let zero_u_sym = Tensor2D::zeros(ALPHABET_SIZE, self.encoder.sym_dim);
        self.encoder
            .backward(view, &trace.enc_cache, &grad_z_total, &zero_u_sym);

        (loss_regen, loss_div_h1 + loss_div_h2)
    }

    fn hypothesis_diversity_grad(h: &Tensor2D, weight: f64) -> (f64, Tensor2D) {
        let n = h.rows;
        let d = h.cols;
        let mut grad = Tensor2D::zeros(n, d);
        if n <= 1 || weight <= 0.0 {
            return (0.0, grad);
        }
        let inv_d = 1.0 / (d as f64);
        let pairs = (n * (n - 1)) as f64;
        let mut loss = 0.0;

        for i in 0..n {
            for j in (i + 1)..n {
                let ri = h.row(i);
                let rj = h.row(j);
                let mut dot = 0.0;
                for c in 0..d {
                    dot += ri[c] * rj[c];
                }
                let cos_proxy = (dot * inv_d).tanh();
                let sq = cos_proxy * cos_proxy;
                loss += weight * (2.0 * sq / pairs);

                let d_loss_d_cos = weight * (4.0 * cos_proxy / pairs);
                let sech2 = 1.0 - cos_proxy * cos_proxy;
                let coeff = d_loss_d_cos * sech2 * inv_d;

                for c in 0..d {
                    let vi = ri[c];
                    let vj = rj[c];
                    grad.add_at(i, c, coeff * vj);
                    grad.add_at(j, c, coeff * vi);
                }
            }
        }
        (loss, grad)
    }

    /// Vérifie si une conclusion existante `candidate_conclusion` régénère encore
    /// l'effet `view` par projection référentielle de Moule sur l'état courant
    /// de la mémoire matricielle en ligne.
    pub fn verify_conclusion_with_mold(
        &self,
        candidate_conclusion: &Tensor2D,
        view: &RelationalView,
    ) -> f64 {
        let (mem_read, _) = self.memory.read_context();
        let (regen_g, _) = self
            .mold_projector
            .forward(candidate_conclusion, &mem_read, view.len);
        regen_g.mse_to(&view.target_meta_relation())
    }

    /// Exécute une abduction complète sur un flux d'octets quelconque `bytes` :
    /// - Si `bytes.len() <= capacity_len`, la perception tient d'un coup dans la capacité
    ///   de la mémoire matricielle en ligne.
    /// - Si `bytes.len() > capacity_len`, l'effet s'élargit progressivement : chaque conclusion
    ///   intermédiaire est une CONJECTURE ré-évaluée par projection de Moule sur l'effet élargi,
    ///   et révisée dès que le Moule ne régénère plus l'effet élargi.
    pub fn abduce_stream(&mut self, bytes: &[u8]) -> AbductionReport {
        assert!(!bytes.is_empty(), "La perception (perceived.eff) est vide");
        self.memory.reset_online_state();

        let cap_len = self.memory.capacity_len;
        let cap_width = self.memory.capacity_width;
        let total_bytes = bytes.len();

        // Construction des fenêtres d'élargissement progressif dictées par L_m
        let mut windows: Vec<(usize, usize)> = Vec::new();
        if total_bytes <= cap_len {
            windows.push((0, total_bytes));
        } else {
            let stride = (cap_len / 2).max(1);
            let mut start = 0usize;
            while start < total_bytes {
                let end = (start + cap_len).min(total_bytes);
                windows.push((start, end));
                if end == total_bytes {
                    break;
                }
                start += stride;
            }
        }

        let mut steps: Vec<WideningStepReport> = Vec::with_capacity(windows.len());
        let mut active_conclusion: Option<Tensor2D> = None;

        for (step_idx, &(start, end)) in windows.iter().enumerate() {
            let chunk = &bytes[start..end];
            let view = RelationalView::from_bytes(chunk);
            let target_g = view.target_meta_relation();
            let is_complete_perception = end == total_bytes;

            // Phase 1 : écriture de la nouvelle perception dans la mémoire matricielle en ligne
            let trace = self.forward_step(&view, 0.72, 0.45);
            let mut best_conclusion = trace.conclusion.clone();
            let mut best_h1 = trace.h1.clone();
            let mut best_h2 = trace.h2.clone();
            let mut best_mse = trace.regen_g.mse_to(&target_g);

            // Si une conjecture antérieure existait avant l'élargissement,
            // vérifier si son Moule régénère encore l'effet élargi.
            let (prior_preserved, prior_mse) = if let Some(ref prev_c) = active_conclusion {
                let mse_prev = self.verify_conclusion_with_mold(prev_c, &view);
                if mse_prev <= self.mold_threshold {
                    // La conjecture précédente survit à l'élargissement de l'effet
                    if mse_prev <= best_mse {
                        best_conclusion = prev_c.clone();
                        best_mse = mse_prev;
                    }
                    (Some(true), Some(mse_prev))
                } else {
                    // Le Moule de la conjecture précédente ne régénère plus l'effet élargi :
                    // la conclusion doit changer !
                    (Some(false), Some(mse_prev))
                }
            } else {
                (None, None)
            };

            // Phase 2 : raffinement abductif itératif si le Moule ne régénère pas encore l'effet
            let mut refinement_cycles = 0usize;
            let max_refinements = 3usize;
            while best_mse > self.mold_threshold && refinement_cycles < max_refinements {
                refinement_cycles += 1;
                // Injection du résidu relationnel dans la mémoire en ligne et ré-abduction réflexive
                let ref_trace = self.forward_step(&view, 0.85, 0.25);
                let cand_mse = ref_trace.regen_g.mse_to(&target_g);
                if cand_mse < best_mse {
                    best_mse = cand_mse;
                    best_conclusion = ref_trace.conclusion;
                    best_h1 = ref_trace.h1;
                    best_h2 = ref_trace.h2;
                }
            }

            let fidelity = (1.0 - best_mse.sqrt()).clamp(0.0, 1.0);
            let status = if !is_complete_perception {
                ConjectureStatus::Conjecture
            } else if best_mse <= self.mold_threshold {
                ConjectureStatus::VerifiedConclusion
            } else {
                ConjectureStatus::UnverifiedConjecture
            };

            active_conclusion = Some(best_conclusion.clone());
            steps.push(WideningStepReport {
                step_index: step_idx + 1,
                range_start: start,
                range_end: end,
                perceived_len: end,
                total_len: total_bytes,
                prior_conjecture_preserved: prior_preserved,
                prior_conjecture_mold_mse: prior_mse,
                refinement_cycles,
                mold_mse: best_mse,
                regeneration_fidelity: fidelity,
                status,
                conclusion: best_conclusion,
                hypotheses_l1: best_h1,
                meta_hypotheses_l2: best_h2,
            });
        }

        // Vérification expérimentale d'équivariance aux permutations Sigma_256 sur la dernière fenêtre
        let &(last_s, last_e) = windows.last().unwrap();
        let perm_error = self.measure_permutation_invariance(&bytes[last_s..last_e]);

        // Restauration de l'état mémoire final propre sur le flux original
        self.memory.reset_online_state();
        for &(s, e) in &windows {
            let v = RelationalView::from_bytes(&bytes[s..e]);
            let _ = self.forward_step(&v, 0.72, 0.45);
        }

        let last_step = steps.last().unwrap();
        AbductionReport {
            total_bytes,
            capacity_len: cap_len,
            capacity_width: cap_width,
            mold_threshold: self.mold_threshold,
            final_status: last_step.status.clone(),
            final_mold_mse: last_step.mold_mse,
            final_fidelity: last_step.regeneration_fidelity,
            permutation_equivariance_error: perm_error,
            final_conclusion: last_step.conclusion.clone(),
            steps,
        }
    }

    /// Mesure l'écart maximal sous une permutation aléatoire bijective pi in Sigma_256
    /// appliquée aux octets de la perception.
    pub fn measure_permutation_invariance(&mut self, slice: &[u8]) -> f64 {
        let saved_matrix = self.memory.matrix.clone();
        let saved_trace = self.memory.slot_trace.clone();

        self.memory.reset_online_state();
        let view_orig = RelationalView::from_bytes(slice);
        let trace_orig = self.forward_step(&view_orig, 0.72, 0.45);

        let mut perm = [0u8; 256];
        for (i, slot) in perm.iter_mut().enumerate() {
            *slot = i as u8;
        }
        let mut rng = Rng::new(0x5A17_C0DE_2026_0001);
        rng.shuffle(&mut perm);
        let permuted_bytes: Vec<u8> = slice.iter().map(|&b| perm[b as usize]).collect();

        self.memory.reset_online_state();
        let view_perm = RelationalView::from_bytes(&permuted_bytes);
        let trace_perm = self.forward_step(&view_perm, 0.72, 0.45);

        self.memory.matrix = saved_matrix;
        self.memory.slot_trace = saved_trace;

        let err_conclusion = trace_orig.conclusion.max_abs_diff(&trace_perm.conclusion);
        let err_mold = trace_orig.regen_g.max_abs_diff(&trace_perm.regen_g);
        err_conclusion.max(err_mold)
    }

    pub fn zero_grad(&mut self) {
        self.encoder.zero_grad();
        self.memory.zero_grad();
        self.grad_hyp_slots.fill_zero();
        self.seed_obs_proj.zero_grad();
        self.core.zero_grad();
        self.synthesizer.zero_grad();
        self.mold_projector.zero_grad();
    }

    pub fn step_adamw(&mut self, lr: f64, step: usize) {
        let beta1 = 0.9;
        let beta2 = 0.999;
        let eps = 1e-8;
        let weight_decay = 1e-4;

        let t = step.max(1) as f64;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);
        for i in 0..self.hyp_slots.data.len() {
            let g = self.grad_hyp_slots.data[i].clamp(-5.0, 5.0);
            self.m_hyp_slots.data[i] = beta1 * self.m_hyp_slots.data[i] + (1.0 - beta1) * g;
            self.v_hyp_slots.data[i] = beta2 * self.v_hyp_slots.data[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m_hyp_slots.data[i] / bc1;
            let v_hat = self.v_hyp_slots.data[i] / bc2;
            let w = self.hyp_slots.data[i];
            self.hyp_slots.data[i] = w - lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * w);
        }

        self.encoder
            .step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.memory
            .step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.seed_obs_proj
            .step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.core
            .step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.synthesizer
            .step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.mold_projector
            .step_adamw(lr, beta1, beta2, eps, weight_decay, step);
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_u64(buf, self.num_hypotheses as u64);
        write_u64(buf, self.cause_rank as u64);
        write_f64(buf, self.mold_threshold);
        self.encoder.write_to(buf);
        self.memory.write_to(buf);
        write_f64_slice(buf, &self.hyp_slots.data);
        self.seed_obs_proj.write_to(buf);
        self.core.write_to(buf);
        self.synthesizer.write_to(buf);
        self.mold_projector.write_to(buf);
    }

    pub fn read_from(data: &[u8], offset: &mut usize) -> Result<Self, String> {
        let num_hypotheses = read_u64(data, offset)? as usize;
        let cause_rank = read_u64(data, offset)? as usize;
        let mold_threshold = read_f64(data, offset)?;
        let encoder = EquivariantEncoder::read_from(data, offset)?;
        let memory = OnlineMatrixMemory::read_from(data, offset)?;
        let cap_w = memory.capacity_width;
        let hyp_data = read_f64_vec(data, offset, num_hypotheses * cap_w)?;
        let seed_obs_proj = Linear::read_from(data, offset)?;
        let core = AbductiveProcedureCore::read_from(data, offset)?;
        let synthesizer = ConclusionSynthesizer::read_from(data, offset)?;
        let mold_projector = MoldProjector::read_from(data, offset)?;
        Ok(Self {
            encoder,
            memory,
            num_hypotheses,
            cause_rank,
            mold_threshold,
            hyp_slots: Tensor2D::from_vec(num_hypotheses, cap_w, hyp_data),
            grad_hyp_slots: Tensor2D::zeros(num_hypotheses, cap_w),
            m_hyp_slots: Tensor2D::zeros(num_hypotheses, cap_w),
            v_hyp_slots: Tensor2D::zeros(num_hypotheses, cap_w),
            seed_obs_proj,
            core,
            synthesizer,
            mold_projector,
        })
    }
}