use crate::core::{EncoderGrads, EncoderParams, ReflexiveCoreGrads, ReflexiveCoreParams, ReflexiveTrajectoryCache};
use crate::math::{
    sigmoid, silu, silu_grad, softmax_backward, softmax_inplace, tanh_grad, LinearGrads,
    LinearParams, Rng,
};
use crate::memory::{MemoryCache, MemoryGradsOut, MemoryProjectorGrads, MemoryProjectorParams, OnlineMatrixMemory};
use crate::relation::PerceptionFrame;
use crate::{D_MODEL, D_MOLD, D_STATE, L_SUB};

pub const STEP_HIDDEN: usize = 32;
pub const STEP_IN_DIM: usize = D_STATE + 3 + D_MOLD + L_SUB;
pub const STEP_OUT_DIM: usize = 4 + 3 + 3 + D_STATE; // delta(4) + mix(3) + gates(3) + s_gate(D_STATE)

#[derive(Clone, Debug)]
pub struct ConclusionHeadParams {
    pub origin_proj: LinearParams,   // D_MODEL -> 1
    pub parent_q: LinearParams,      // D_MODEL -> D_STATE
    pub parent_k: LinearParams,      // D_MODEL -> D_STATE
}

#[derive(Clone, Debug)]
pub struct ConclusionHeadGrads {
    pub origin_proj: LinearGrads,
    pub parent_q: LinearGrads,
    pub parent_k: LinearGrads,
}

impl ConclusionHeadParams {
    pub fn new(rng: &mut Rng) -> Self {
        Self {
            origin_proj: LinearParams::new(D_MODEL, 1, rng, 0.7),
            parent_q: LinearParams::new(D_MODEL, D_STATE, rng, 1.0),
            parent_k: LinearParams::new(D_MODEL, D_STATE, rng, 1.0),
        }
    }

    pub fn zeros_grad(&self) -> ConclusionHeadGrads {
        ConclusionHeadGrads {
            origin_proj: self.origin_proj.zeros_grad(),
            parent_q: self.parent_q.zeros_grad(),
            parent_k: self.parent_k.zeros_grad(),
        }
    }
}

impl ConclusionHeadGrads {
    pub fn zero(&mut self) {
        self.origin_proj.zero();
        self.parent_q.zero();
        self.parent_k.zero();
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.origin_proj.add_assign(&other.origin_proj);
        self.parent_q.add_assign(&other.parent_q);
        self.parent_k.add_assign(&other.parent_k);
    }
}

#[derive(Clone, Debug)]
pub struct MoldStepParams {
    pub init_state_proj: LinearParams, // D_MOLD -> D_STATE
    pub mode_hist_proj: LinearParams,  // D_MOLD -> 1
    pub state_in_proj: LinearParams,   // (3 + D_MOLD) -> D_STATE
    pub step_fc1: LinearParams,        // STEP_IN_DIM -> STEP_HIDDEN
    pub step_fc2: LinearParams,        // STEP_HIDDEN -> STEP_OUT_DIM
}

#[derive(Clone, Debug)]
pub struct MoldStepGrads {
    pub init_state_proj: LinearGrads,
    pub mode_hist_proj: LinearGrads,
    pub state_in_proj: LinearGrads,
    pub step_fc1: LinearGrads,
    pub step_fc2: LinearGrads,
}

impl MoldStepParams {
    pub fn new(rng: &mut Rng) -> Self {
        let mut step_fc2 = LinearParams::new(STEP_HIDDEN, STEP_OUT_DIM, rng, 0.5);
        step_fc2.b[1] = 1.5;  // Prior doux de lecture séquentielle (+1)
        step_fc2.b[4] = 1.5;  // Prior doux branche directe
        step_fc2.b[7] = -2.0; // Prior op_adv fermé par défaut
        step_fc2.b[8] = -2.0; // Prior sub_adv fermé par défaut
        step_fc2.b[9] = 1.0;  // Prior sub_reset ouvert par défaut
        Self {
            init_state_proj: LinearParams::new(D_MOLD, D_STATE, rng, 0.7),
            mode_hist_proj: LinearParams::new(D_MOLD, 1, rng, 0.5),
            state_in_proj: LinearParams::new(3 + D_MOLD, D_STATE, rng, 0.7),
            step_fc1: LinearParams::new(STEP_IN_DIM, STEP_HIDDEN, rng, 1.0),
            step_fc2,
        }
    }

    pub fn zeros_grad(&self) -> MoldStepGrads {
        MoldStepGrads {
            init_state_proj: self.init_state_proj.zeros_grad(),
            mode_hist_proj: self.mode_hist_proj.zeros_grad(),
            state_in_proj: self.state_in_proj.zeros_grad(),
            step_fc1: self.step_fc1.zeros_grad(),
            step_fc2: self.step_fc2.zeros_grad(),
        }
    }
}

impl MoldStepGrads {
    pub fn zero(&mut self) {
        self.init_state_proj.zero();
        self.mode_hist_proj.zero();
        self.state_in_proj.zero();
        self.step_fc1.zero();
        self.step_fc2.zero();
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.init_state_proj.add_assign(&other.init_state_proj);
        self.mode_hist_proj.add_assign(&other.mode_hist_proj);
        self.state_in_proj.add_assign(&other.state_in_proj);
        self.step_fc1.add_assign(&other.step_fc1);
        self.step_fc2.add_assign(&other.step_fc2);
    }
}

/// Architecture neuronale complète de Phisharp (procédure pure, sans contenu).
#[derive(Clone, Debug)]
pub struct PhisharpParams {
    pub l_cap: usize,
    pub w_cap: usize,
    pub encoder: EncoderParams,
    pub core: ReflexiveCoreParams,
    pub memory: MemoryProjectorParams,
    pub conclusion: ConclusionHeadParams,
    pub mold_step: MoldStepParams,
}

#[derive(Clone, Debug)]
pub struct PhisharpGrads {
    pub encoder: EncoderGrads,
    pub core: ReflexiveCoreGrads,
    pub memory: MemoryProjectorGrads,
    pub conclusion: ConclusionHeadGrads,
    pub mold_step: MoldStepGrads,
}

impl PhisharpParams {
    pub fn new(l_cap: usize, w_cap: usize, seed: u64) -> Self {
        let mut rng = Rng::from_seed(seed);
        Self {
            l_cap,
            w_cap,
            encoder: EncoderParams::new(&mut rng),
            core: ReflexiveCoreParams::new(&mut rng),
            memory: MemoryProjectorParams::new(&mut rng),
            conclusion: ConclusionHeadParams::new(&mut rng),
            mold_step: MoldStepParams::new(&mut rng),
        }
    }

    pub fn zeros_grad(&self) -> PhisharpGrads {
        PhisharpGrads {
            encoder: self.encoder.zeros_grad(),
            core: self.core.zeros_grad(),
            memory: self.memory.zeros_grad(),
            conclusion: self.conclusion.zeros_grad(),
            mold_step: self.mold_step.zeros_grad(),
        }
    }

    /// Retourne des références mutables plates vers tous les poids pour AdamW.
    pub fn collect_mut_ptrs<'a>(&'a mut self, out: &mut Vec<&'a mut f32>) {
        push_linear_mut(&mut self.encoder.in_proj, out);
        push_ln_mut(&mut self.encoder.in_ln, out);

        push_linear_mut(&mut self.core.sim_proj, out);
        push_ln_mut(&mut self.core.ln1, out);
        push_linear_mut(&mut self.core.q_proj, out);
        push_linear_mut(&mut self.core.k_proj, out);
        push_linear_mut(&mut self.core.v_proj, out);
        push_linear_mut(&mut self.core.geom_proj, out);
        for v in &mut self.core.w_e {
            out.push(v);
        }
        for v in &mut self.core.w_pa {
            out.push(v);
        }
        for v in &mut self.core.w_causal {
            out.push(v);
        }
        push_linear_mut(&mut self.core.o_proj, out);
        push_ln_mut(&mut self.core.slot_ln, out);
        push_linear_mut(&mut self.core.slot_fc1, out);
        push_linear_mut(&mut self.core.slot_fc2, out);
        push_linear_mut(&mut self.core.slot_gate, out);
        push_ln_mut(&mut self.core.ln2, out);
        push_linear_mut(&mut self.core.ff1, out);
        push_linear_mut(&mut self.core.ff2, out);

        push_linear_mut(&mut self.memory.k_proj, out);
        push_linear_mut(&mut self.memory.v_proj, out);
        push_linear_mut(&mut self.memory.op_q, out);
        push_linear_mut(&mut self.memory.op_k, out);
        for l in &mut self.memory.sub_q {
            push_linear_mut(l, out);
        }
        push_linear_mut(&mut self.memory.sub_k, out);
        push_linear_mut(&mut self.memory.sub_stop, out);
        push_linear_mut(&mut self.memory.mold_ctx_proj, out);
        push_ln_mut(&mut self.memory.mold_ctx_ln, out);

        push_linear_mut(&mut self.conclusion.origin_proj, out);
        push_linear_mut(&mut self.conclusion.parent_q, out);
        push_linear_mut(&mut self.conclusion.parent_k, out);

        push_linear_mut(&mut self.mold_step.init_state_proj, out);
        push_linear_mut(&mut self.mold_step.mode_hist_proj, out);
        push_linear_mut(&mut self.mold_step.state_in_proj, out);
        push_linear_mut(&mut self.mold_step.step_fc1, out);
        push_linear_mut(&mut self.mold_step.step_fc2, out);
    }

    pub fn param_count(&self) -> usize {
        let mut c = self.encoder.in_proj.param_count() + self.encoder.in_ln.param_count();
        c += self.core.sim_proj.param_count()
            + self.core.ln1.param_count()
            + self.core.q_proj.param_count()
            + self.core.k_proj.param_count()
            + self.core.v_proj.param_count()
            + self.core.geom_proj.param_count()
            + self.core.w_e.len()
            + self.core.w_pa.len()
            + self.core.w_causal.len()
            + self.core.o_proj.param_count()
            + self.core.slot_ln.param_count()
            + self.core.slot_fc1.param_count()
            + self.core.slot_fc2.param_count()
            + self.core.slot_gate.param_count()
            + self.core.ln2.param_count()
            + self.core.ff1.param_count()
            + self.core.ff2.param_count();
        c += self.memory.k_proj.param_count()
            + self.memory.v_proj.param_count()
            + self.memory.op_q.param_count()
            + self.memory.op_k.param_count()
            + self.memory.sub_q.iter().map(|l| l.param_count()).sum::<usize>()
            + self.memory.sub_k.param_count()
            + self.memory.sub_stop.param_count()
            + self.memory.mold_ctx_proj.param_count()
            + self.memory.mold_ctx_ln.param_count();
        c += self.conclusion.origin_proj.param_count()
            + self.conclusion.parent_q.param_count()
            + self.conclusion.parent_k.param_count();
        c += self.mold_step.init_state_proj.param_count()
            + self.mold_step.mode_hist_proj.param_count()
            + self.mold_step.state_in_proj.param_count()
            + self.mold_step.step_fc1.param_count()
            + self.mold_step.step_fc2.param_count();
        c
    }
}

impl PhisharpGrads {
    pub fn zero(&mut self) {
        self.encoder.zero();
        self.core.zero();
        self.memory.zero();
        self.conclusion.zero();
        self.mold_step.zero();
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.encoder.add_assign(&other.encoder);
        self.core.add_assign(&other.core);
        self.memory.add_assign(&other.memory);
        self.conclusion.add_assign(&other.conclusion);
        self.mold_step.add_assign(&other.mold_step);
    }

    pub fn collect_flat(&self, out: &mut Vec<f32>) {
        out.clear();
        push_linear_g(&self.encoder.in_proj, out);
        push_ln_g(&self.encoder.in_ln, out);

        push_linear_g(&self.core.sim_proj, out);
        push_ln_g(&self.core.ln1, out);
        push_linear_g(&self.core.q_proj, out);
        push_linear_g(&self.core.k_proj, out);
        push_linear_g(&self.core.v_proj, out);
        push_linear_g(&self.core.geom_proj, out);
        out.extend_from_slice(&self.core.dw_e);
        out.extend_from_slice(&self.core.dw_pa);
        out.extend_from_slice(&self.core.dw_causal);
        push_linear_g(&self.core.o_proj, out);
        push_ln_g(&self.core.slot_ln, out);
        push_linear_g(&self.core.slot_fc1, out);
        push_linear_g(&self.core.slot_fc2, out);
        push_linear_g(&self.core.slot_gate, out);
        push_ln_g(&self.core.ln2, out);
        push_linear_g(&self.core.ff1, out);
        push_linear_g(&self.core.ff2, out);

        push_linear_g(&self.memory.k_proj, out);
        push_linear_g(&self.memory.v_proj, out);
        push_linear_g(&self.memory.op_q, out);
        push_linear_g(&self.memory.op_k, out);
        for l in &self.memory.sub_q {
            push_linear_g(l, out);
        }
        push_linear_g(&self.memory.sub_k, out);
        push_linear_g(&self.memory.sub_stop, out);
        push_linear_g(&self.memory.mold_ctx_proj, out);
        push_ln_g(&self.memory.mold_ctx_ln, out);

        push_linear_g(&self.conclusion.origin_proj, out);
        push_linear_g(&self.conclusion.parent_q, out);
        push_linear_g(&self.conclusion.parent_k, out);

        push_linear_g(&self.mold_step.init_state_proj, out);
        push_linear_g(&self.mold_step.mode_hist_proj, out);
        push_linear_g(&self.mold_step.state_in_proj, out);
        push_linear_g(&self.mold_step.step_fc1, out);
        push_linear_g(&self.mold_step.step_fc2, out);
    }
}

fn push_linear_mut<'a>(l: &'a mut LinearParams, out: &mut Vec<&'a mut f32>) {
    for v in &mut l.w {
        out.push(v);
    }
    for v in &mut l.b {
        out.push(v);
    }
}

fn push_ln_mut<'a>(ln: &'a mut crate::math::LayerNormParams, out: &mut Vec<&'a mut f32>) {
    for v in &mut ln.gamma {
        out.push(v);
    }
    for v in &mut ln.beta {
        out.push(v);
    }
}

fn push_linear_g(g: &LinearGrads, out: &mut Vec<f32>) {
    out.extend_from_slice(&g.dw);
    out.extend_from_slice(&g.db);
}

fn push_ln_g(g: &crate::math::LayerNormGrads, out: &mut Vec<f32>) {
    out.extend_from_slice(&g.dgamma);
    out.extend_from_slice(&g.dbeta);
}

// ---------------------------------------------------------------------------
// Condensation causale différentiable + Dépliage du Moule (BPTT exact)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct StepUnrollCache {
    pub alpha: Vec<f32>,         // [buf_len]
    pub sub_phase_w: Vec<f32>,   // [L_SUB]
    pub s_t: Vec<f32>,           // [D_STATE]
    pub p_run: Vec<f32>,         // [v_count * v_count]
    pub b_eff: Vec<f32>,         // [buf_len * v_count]
    pub u_cur: Vec<f32>,         // [v_count]
    pub at_start: f32,
    pub at_end: f32,
    pub sub_stop_cur: f32,
    pub step_in: Vec<f32>,       // [STEP_IN_DIM]
    pub fc1_pre: Vec<f32>,       // [STEP_HIDDEN]
    pub fc1_act: Vec<f32>,       // [STEP_HIDDEN]
    pub out_raw: Vec<f32>,       // [STEP_OUT_DIM]
    pub delta_p: Vec<f32>,       // [4]
    pub mix_p: Vec<f32>,         // [3]
    pub op_adv: f32,
    pub sub_adv: f32,
    pub sub_reset: f32,
    pub s_gate: Vec<f32>,        // [D_STATE]
    pub branch0: Vec<f32>,       // [v_count]
    pub branch1_logits: Vec<f32>, // [v_count]
    pub branch1: Vec<f32>,       // [v_count]
    pub branch2: Vec<f32>,       // [v_count]
    pub u_hat: Vec<f32>,         // [v_count]
    pub state_in_vec: Vec<f32>,  // [3 + D_MOLD]
    pub s_cand_pre: Vec<f32>,    // [D_STATE]
    pub s_cand: Vec<f32>,        // [D_STATE]
    pub p_mul: Vec<f32>,         // [v_count * v_count]
}

#[derive(Clone, Debug)]
pub struct MoldUnrollCache {
    pub steps: usize,
    pub buf_len: usize,
    pub v_count: usize,
    pub c_mat: Vec<f32>,
    pub end_gate: Vec<f32>,
    pub mode_hist_logit: f32,
    pub mode_hist: f32,
    pub s0_pre: Vec<f32>,
    pub s0: Vec<f32>,
    pub step_caches: Vec<StepUnrollCache>,
}

/// Déplie un Moule pour `steps` pas à partir de `c_mat`, `end_gate` et de la mémoire `mem`.
pub fn unroll_mold(
    mold_step: &MoldStepParams,
    mem: &OnlineMatrixMemory,
    c_mat: &[f32],
    end_gate: &[f32],
    buf_len: usize,
    steps: usize,
    hist_override: Option<f32>,
) -> (Vec<f32>, MoldUnrollCache) {
    let v_count = mem.v_count;
    let mut s0_pre = vec![0.0; D_STATE];
    mold_step.init_state_proj.forward(&mem.z_mold, 1, &mut s0_pre);
    let mut s_t: Vec<f32> = s0_pre.iter().map(|&x| x.tanh()).collect();
    let s0 = s_t.clone();

    let mut mh_arr = [0.0f32; 1];
    mold_step.mode_hist_proj.forward(&mem.z_mold, 1, &mut mh_arr);
    let mode_hist_logit = mh_arr[0];
    let mode_hist = hist_override.unwrap_or_else(|| sigmoid(mode_hist_logit));

    let mut alpha = vec![0.0; buf_len];
    if buf_len > 0 {
        alpha[0] = 1.0;
    }
    let mut sub_phase_w = vec![0.0; L_SUB];
    sub_phase_w[0] = 1.0;

    let mut p_run = vec![0.0; v_count * v_count];
    for a in 0..v_count {
        p_run[a * v_count + a] = 1.0;
    }

    let mut u_hats = vec![0.0; steps * v_count];
    let mut step_caches = Vec::with_capacity(steps);

    for t in 0..steps {
        // Buffer effectif: c_mat ou auto-lecture de l'historique émis
        let mut b_eff = c_mat.to_vec();
        let hist_limit = t.min(buf_len);
        for k in 0..hist_limit {
            for a in 0..v_count {
                let c_val = c_mat[k * v_count + a];
                let h_val = u_hats[k * v_count + a];
                b_eff[k * v_count + a] = (1.0 - mode_hist) * c_val + mode_hist * h_val;
            }
        }

        let mut u_cur = vec![0.0; v_count];
        for k in 0..buf_len {
            let ak = alpha[k];
            if ak != 0.0 {
                for a in 0..v_count {
                    u_cur[a] += ak * b_eff[k * v_count + a];
                }
            }
        }

        let at_start = if buf_len > 0 { alpha[0] } else { 0.0 };
        let mut at_end = 0.0;
        for k in 0..buf_len {
            at_end += alpha[k] * end_gate[k];
        }

        let mut sub_stop_cur = 0.0;
        for a in 0..v_count {
            let ua = u_cur[a];
            for r in 0..L_SUB {
                sub_stop_cur += ua * sub_phase_w[r] * mem.m_sub_stop[a * L_SUB + r];
            }
        }

        let mut step_in = Vec::with_capacity(STEP_IN_DIM);
        step_in.extend_from_slice(&s_t);
        step_in.push(at_start);
        step_in.push(at_end);
        step_in.push(sub_stop_cur);
        step_in.extend_from_slice(&mem.z_mold);
        step_in.extend_from_slice(&sub_phase_w);

        let mut fc1_pre = vec![0.0; STEP_HIDDEN];
        mold_step.step_fc1.forward(&step_in, 1, &mut fc1_pre);
        let fc1_act: Vec<f32> = fc1_pre.iter().map(|&x| silu(x)).collect();
        let mut out_raw = vec![0.0; STEP_OUT_DIM];
        mold_step.step_fc2.forward(&fc1_act, 1, &mut out_raw);

        let mut delta_p = vec![0.0; 4];
        softmax_inplace(&out_raw[0..4], &mut delta_p);
        let mut mix_p = vec![0.0; 3];
        softmax_inplace(&out_raw[4..7], &mut mix_p);
        let op_adv = sigmoid(out_raw[7]);
        let sub_adv = sigmoid(out_raw[8]);
        let sub_reset = sigmoid(out_raw[9]);
        let s_gate: Vec<f32> = out_raw[10..10 + D_STATE]
            .iter()
            .map(|&x| sigmoid(x))
            .collect();

        // Branche 0: u_cur @ P_run
        let mut branch0 = vec![0.0; v_count];
        for a in 0..v_count {
            let ua = u_cur[a];
            for b in 0..v_count {
                branch0[b] += ua * p_run[a * v_count + b];
            }
        }

        // Branche 1: lecture associative M_slot^T @ s_t
        let mut branch1_logits = vec![0.0; v_count];
        for b in 0..v_count {
            let mut acc = 0.0;
            for d in 0..D_STATE {
                acc += mem.m_slot[d * v_count + b] * s_t[d];
            }
            branch1_logits[b] = acc * 2.5;
        }
        let mut branch1 = vec![0.0; v_count];
        softmax_inplace(&branch1_logits, &mut branch1);

        // Branche 2: expansion équivariante M_sub
        let mut branch2 = vec![0.0; v_count];
        for a in 0..v_count {
            let ua = u_cur[a];
            for r in 0..L_SUB {
                let w = ua * sub_phase_w[r];
                let off = (a * L_SUB + r) * v_count;
                for b in 0..v_count {
                    branch2[b] += w * mem.m_sub[off + b];
                }
            }
        }

        let mut u_hat = vec![0.0; v_count];
        for b in 0..v_count {
            u_hat[b] = mix_p[0] * branch0[b] + mix_p[1] * branch1[b] + mix_p[2] * branch2[b];
        }
        u_hats[t * v_count..(t + 1) * v_count].copy_from_slice(&u_hat);

        // Mise à jour de l'état rapide de contrôle s_{t+1} via M_struct
        let mut state_in_vec = Vec::with_capacity(3 + D_MOLD);
        state_in_vec.push(at_start);
        state_in_vec.push(at_end);
        state_in_vec.push(sub_stop_cur);
        state_in_vec.extend_from_slice(&mem.z_mold);
        let mut in_proj = vec![0.0; D_STATE];
        mold_step
            .state_in_proj
            .forward(&state_in_vec, 1, &mut in_proj);
        let mut s_cand_pre = vec![0.0; D_STATE];
        for r in 0..D_STATE {
            let mut acc = in_proj[r];
            for c in 0..D_STATE {
                acc += mem.m_struct[r * D_STATE + c] * s_t[c];
            }
            s_cand_pre[r] = acc;
        }
        let s_cand: Vec<f32> = s_cand_pre.iter().map(|&x| x.tanh()).collect();
        let mut s_next = vec![0.0; D_STATE];
        for d in 0..D_STATE {
            s_next[d] = (1.0 - s_gate[d]) * s_t[d] + s_gate[d] * s_cand[d];
        }

        // Mise à jour P_run <- (1 - op_adv) P_run + op_adv * (P_run @ M_op)
        let mut p_mul = vec![0.0; v_count * v_count];
        for a in 0..v_count {
            for c in 0..v_count {
                let mut acc = 0.0;
                for b in 0..v_count {
                    acc += p_run[a * v_count + b] * mem.m_op[b * v_count + c];
                }
                p_mul[a * v_count + c] = acc;
            }
        }
        let mut p_next = vec![0.0; v_count * v_count];
        for idx in 0..(v_count * v_count) {
            p_next[idx] = (1.0 - op_adv) * p_run[idx] + op_adv * p_mul[idx];
        }

        // Mise à jour du curseur alpha_{t+1}
        let mut alpha_next = vec![0.0; buf_len];
        if buf_len > 0 {
            for k in 0..buf_len {
                let ak = alpha[k];
                alpha_next[k] += delta_p[0] * ak;
                let fwd_k = (k + 1).min(buf_len - 1);
                alpha_next[fwd_k] += delta_p[1] * ak;
                let bwd_k = k.saturating_sub(1);
                alpha_next[bwd_k] += delta_p[2] * ak;
                alpha_next[0] += delta_p[3] * ak;
            }
        }

        // Mise à jour de sub_phase_w
        let mut sp_shift = vec![0.0; L_SUB];
        for r in 0..L_SUB {
            let nxt = (r + 1) % L_SUB;
            sp_shift[nxt] += sub_adv * sub_phase_w[r];
            sp_shift[r] += (1.0 - sub_adv) * sub_phase_w[r];
        }
        let mut sp_next = vec![0.0; L_SUB];
        for r in 0..L_SUB {
            sp_next[r] = (1.0 - sub_reset) * sp_shift[r];
        }
        sp_next[0] += sub_reset;

        step_caches.push(StepUnrollCache {
            alpha: alpha.clone(),
            sub_phase_w: sub_phase_w.clone(),
            s_t: s_t.clone(),
            p_run: p_run.clone(),
            b_eff,
            u_cur,
            at_start,
            at_end,
            sub_stop_cur,
            step_in,
            fc1_pre,
            fc1_act,
            out_raw,
            delta_p,
            mix_p,
            op_adv,
            sub_adv,
            sub_reset,
            s_gate,
            branch0,
            branch1_logits,
            branch1,
            branch2,
            u_hat,
            state_in_vec,
            s_cand_pre,
            s_cand,
            p_mul,
        });

        alpha = alpha_next;
        sub_phase_w = sp_next;
        s_t = s_next;
        p_run = p_next;
    }

    let cache = MoldUnrollCache {
        steps,
        buf_len,
        v_count,
        c_mat: c_mat.to_vec(),
        end_gate: end_gate.to_vec(),
        mode_hist_logit,
        mode_hist,
        s0_pre,
        s0,
        step_caches,
    };
    (u_hats, cache)
}

/// Rétropropagation exacte (BPTT) à travers `unroll_mold`.
pub fn unroll_mold_backward(
    mold_step: &MoldStepParams,
    mem: &OnlineMatrixMemory,
    cache: &MoldUnrollCache,
    d_u_hats_ext: &[f32],
    d_c_mat: &mut [f32],
    d_end_gate: &mut [f32],
    d_mem: &mut MemoryGradsOut,
    grads: &mut MoldStepGrads,
) {
    let steps = cache.steps;
    let buf_len = cache.buf_len;
    let v_count = cache.v_count;

    let mut d_u_hats = d_u_hats_ext.to_vec();
    let mut d_alpha_next = vec![0.0; buf_len];
    let mut d_sp_next = vec![0.0; L_SUB];
    let mut d_s_next = vec![0.0; D_STATE];
    let mut d_p_next = vec![0.0; v_count * v_count];
    let mut d_mode_hist = 0.0f32;

    for t in (0..steps).rev() {
        let sc = &cache.step_caches[t];
        let d_u_hat = &d_u_hats[t * v_count..(t + 1) * v_count];

        let mut d_alpha = vec![0.0; buf_len];
        let mut d_sp = vec![0.0; L_SUB];
        let mut d_s = vec![0.0; D_STATE];
        let mut d_p_run = vec![0.0; v_count * v_count];
        let mut d_out_raw = vec![0.0; STEP_OUT_DIM];

        // 1. Sub_phase update backward
        let mut d_sp_shift = vec![0.0; L_SUB];
        let mut d_sub_reset = d_sp_next[0];
        for r in 0..L_SUB {
            let sp_sh_r = (1.0 - sc.sub_adv) * sc.sub_phase_w[r]
                + sc.sub_adv * sc.sub_phase_w[(r + L_SUB - 1) % L_SUB];
            d_sub_reset -= d_sp_next[r] * sp_sh_r;
            d_sp_shift[r] += d_sp_next[r] * (1.0 - sc.sub_reset);
        }
        let mut d_sub_adv = 0.0f32;
        for r in 0..L_SUB {
            let nxt = (r + 1) % L_SUB;
            d_sub_adv += d_sp_shift[nxt] * sc.sub_phase_w[r] - d_sp_shift[r] * sc.sub_phase_w[r];
            d_sp[r] += d_sp_shift[nxt] * sc.sub_adv + d_sp_shift[r] * (1.0 - sc.sub_adv);
        }
        d_out_raw[8] += d_sub_adv * sc.sub_adv * (1.0 - sc.sub_adv);
        d_out_raw[9] += d_sub_reset * sc.sub_reset * (1.0 - sc.sub_reset);

        // 2. Cursor update backward
        let mut d_delta_p = [0.0f32; 4];
        if buf_len > 0 {
            for k in 0..buf_len {
                let ak = sc.alpha[k];
                let fwd_k = (k + 1).min(buf_len - 1);
                let bwd_k = k.saturating_sub(1);
                d_delta_p[0] += d_alpha_next[k] * ak;
                d_delta_p[1] += d_alpha_next[fwd_k] * ak;
                d_delta_p[2] += d_alpha_next[bwd_k] * ak;
                d_delta_p[3] += d_alpha_next[0] * ak;

                d_alpha[k] += sc.delta_p[0] * d_alpha_next[k]
                    + sc.delta_p[1] * d_alpha_next[fwd_k]
                    + sc.delta_p[2] * d_alpha_next[bwd_k]
                    + sc.delta_p[3] * d_alpha_next[0];
            }
        }
        softmax_backward(&sc.delta_p, &d_delta_p, &mut d_out_raw[0..4]);

        // 3. P_run update backward
        let mut d_op_adv = 0.0f32;
        let mut d_p_mul = vec![0.0; v_count * v_count];
        for idx in 0..(v_count * v_count) {
            let g = d_p_next[idx];
            d_op_adv += g * (sc.p_mul[idx] - sc.p_run[idx]);
            d_p_run[idx] += g * (1.0 - sc.op_adv);
            d_p_mul[idx] = g * sc.op_adv;
        }
        d_out_raw[7] += d_op_adv * sc.op_adv * (1.0 - sc.op_adv);
        for a in 0..v_count {
            for c in 0..v_count {
                let g = d_p_mul[a * v_count + c];
                if g != 0.0 {
                    for b in 0..v_count {
                        d_p_run[a * v_count + b] += g * mem.m_op[b * v_count + c];
                        d_mem.d_m_op[b * v_count + c] += sc.p_run[a * v_count + b] * g;
                    }
                }
            }
        }

        // 4. Control state s_{t+1} backward
        let mut d_s_cand = vec![0.0; D_STATE];
        for d in 0..D_STATE {
            let g = d_s_next[d];
            d_s[d] += g * (1.0 - sc.s_gate[d]);
            d_s_cand[d] = g * sc.s_gate[d];
            let d_sg = g * (sc.s_cand[d] - sc.s_t[d]);
            d_out_raw[10 + d] += d_sg * sc.s_gate[d] * (1.0 - sc.s_gate[d]);
        }
        let mut d_s_cand_pre = vec![0.0; D_STATE];
        for d in 0..D_STATE {
            d_s_cand_pre[d] = d_s_cand[d] * tanh_grad(sc.s_cand[d]);
        }
        for r in 0..D_STATE {
            let g = d_s_cand_pre[r];
            for c in 0..D_STATE {
                d_mem.d_m_struct[r * D_STATE + c] += g * sc.s_t[c];
                d_s[c] += g * mem.m_struct[r * D_STATE + c];
            }
        }
        let mut d_state_in_vec = vec![0.0; 3 + D_MOLD];
        mold_step.state_in_proj.backward(
            &sc.state_in_vec,
            1,
            &d_s_cand_pre,
            &mut d_state_in_vec,
            &mut grads.state_in_proj,
        );
        let mut d_at_start = d_state_in_vec[0];
        let mut d_at_end = d_state_in_vec[1];
        let mut d_sub_stop_cur = d_state_in_vec[2];
        for d in 0..D_MOLD {
            d_mem.d_z_mold[d] += d_state_in_vec[3 + d];
        }

        // 5. Emission branches backward
        let mut d_mix_p = [0.0f32; 3];
        let mut d_b0 = vec![0.0; v_count];
        let mut d_b1 = vec![0.0; v_count];
        let mut d_b2 = vec![0.0; v_count];
        for b in 0..v_count {
            let gu = d_u_hat[b];
            d_mix_p[0] += gu * sc.branch0[b];
            d_mix_p[1] += gu * sc.branch1[b];
            d_mix_p[2] += gu * sc.branch2[b];
            d_b0[b] = gu * sc.mix_p[0];
            d_b1[b] = gu * sc.mix_p[1];
            d_b2[b] = gu * sc.mix_p[2];
        }
        softmax_backward(&sc.mix_p, &d_mix_p, &mut d_out_raw[4..7]);

        let mut d_u_cur = vec![0.0; v_count];
        // Branch 2
        for a in 0..v_count {
            let ua = sc.u_cur[a];
            for r in 0..L_SUB {
                let off = (a * L_SUB + r) * v_count;
                let mut acc = 0.0;
                for b in 0..v_count {
                    let g = d_b2[b];
                    acc += g * mem.m_sub[off + b];
                    d_mem.d_m_sub[off + b] += g * ua * sc.sub_phase_w[r];
                }
                d_u_cur[a] += acc * sc.sub_phase_w[r];
                d_sp[r] += acc * ua;
            }
        }
        // Branch 1
        let mut d_b1_logits = vec![0.0; v_count];
        softmax_backward(&sc.branch1, &d_b1, &mut d_b1_logits);
        for b in 0..v_count {
            let g = d_b1_logits[b] * 2.5;
            for d in 0..D_STATE {
                d_mem.d_m_slot[d * v_count + b] += g * sc.s_t[d];
                d_s[d] += g * mem.m_slot[d * v_count + b];
            }
        }
        // Branch 0
        for a in 0..v_count {
            let ua = sc.u_cur[a];
            for b in 0..v_count {
                let g = d_b0[b];
                d_u_cur[a] += g * sc.p_run[a * v_count + b];
                d_p_run[a * v_count + b] += g * ua;
            }
        }

        // 6. Step MLP backward
        let mut d_fc1_act = vec![0.0; STEP_HIDDEN];
        mold_step.step_fc2.backward(
            &sc.fc1_act,
            1,
            &d_out_raw,
            &mut d_fc1_act,
            &mut grads.step_fc2,
        );
        let mut d_fc1_pre = vec![0.0; STEP_HIDDEN];
        for i in 0..STEP_HIDDEN {
            d_fc1_pre[i] = d_fc1_act[i] * silu_grad(sc.fc1_pre[i]);
        }
        let mut d_step_in = vec![0.0; STEP_IN_DIM];
        mold_step.step_fc1.backward(
            &sc.step_in,
            1,
            &d_fc1_pre,
            &mut d_step_in,
            &mut grads.step_fc1,
        );
        for d in 0..D_STATE {
            d_s[d] += d_step_in[d];
        }
        d_at_start += d_step_in[D_STATE];
        d_at_end += d_step_in[D_STATE + 1];
        d_sub_stop_cur += d_step_in[D_STATE + 2];
        for d in 0..D_MOLD {
            d_mem.d_z_mold[d] += d_step_in[D_STATE + 3 + d];
        }
        for r in 0..L_SUB {
            d_sp[r] += d_step_in[D_STATE + 3 + D_MOLD + r];
        }

        // 7. sub_stop_cur, at_start, at_end, u_cur backward
        for a in 0..v_count {
            let ua = sc.u_cur[a];
            for r in 0..L_SUB {
                let g = d_sub_stop_cur;
                d_u_cur[a] += g * sc.sub_phase_w[r] * mem.m_sub_stop[a * L_SUB + r];
                d_sp[r] += g * ua * mem.m_sub_stop[a * L_SUB + r];
                d_mem.d_m_sub_stop[a * L_SUB + r] += g * ua * sc.sub_phase_w[r];
            }
        }
        if buf_len > 0 {
            d_alpha[0] += d_at_start;
        }
        for k in 0..buf_len {
            d_alpha[k] += d_at_end * cache.end_gate[k];
            d_end_gate[k] += d_at_end * sc.alpha[k];
        }

        let mut d_b_eff = vec![0.0; buf_len * v_count];
        for k in 0..buf_len {
            let ak = sc.alpha[k];
            for a in 0..v_count {
                d_alpha[k] += d_u_cur[a] * sc.b_eff[k * v_count + a];
                d_b_eff[k * v_count + a] += d_u_cur[a] * ak;
            }
        }

        let hist_limit = t.min(buf_len);
        for k in 0..buf_len {
            for a in 0..v_count {
                let db = d_b_eff[k * v_count + a];
                if k < hist_limit {
                    d_c_mat[k * v_count + a] += db * (1.0 - cache.mode_hist);
                    d_u_hats[k * v_count + a] += db * cache.mode_hist;
                    d_mode_hist += db * (cache.u_hats_val_fallback(k, a, v_count) - cache.c_mat[k * v_count + a]);
                } else {
                    d_c_mat[k * v_count + a] += db;
                }
            }
        }

        // Clippage doux pour stabilité sur longues trajectoires
        for v in &mut d_s {
            *v = v.clamp(-5.0, 5.0);
        }
        for v in &mut d_alpha {
            *v = v.clamp(-5.0, 5.0);
        }

        d_alpha_next = d_alpha;
        d_sp_next = d_sp;
        d_s_next = d_s;
        d_p_next = d_p_run;
    }

    // s0 et mode_hist backward
    let mut d_s0_pre = vec![0.0; D_STATE];
    for d in 0..D_STATE {
        d_s0_pre[d] = d_s_next[d] * tanh_grad(cache.s0[d]);
    }
    mold_step.init_state_proj.backward(
        &mem.z_mold,
        1,
        &d_s0_pre,
        &mut d_mem.d_z_mold,
        &mut grads.init_state_proj,
    );

    let d_mh_logit = [d_mode_hist * cache.mode_hist * (1.0 - cache.mode_hist)];
    mold_step.mode_hist_proj.backward(
        &mem.z_mold,
        1,
        &d_mh_logit,
        &mut d_mem.d_z_mold,
        &mut grads.mode_hist_proj,
    );
}

trait CacheHistHelper {
    fn u_hats_val_fallback(&self, k: usize, a: usize, v_count: usize) -> f32;
}

impl CacheHistHelper for MoldUnrollCache {
    #[inline]
    fn u_hats_val_fallback(&self, k: usize, a: usize, _v_count: usize) -> f32 {
        self.step_caches[k].u_hat[a]
    }
}

// ---------------------------------------------------------------------------
// Passe complète d'entraînement (Forward + Pertes + Backward bout-en-bout)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TrainingLosses {
    pub total: f32,
    pub recon_ce: f32,
    pub origin_bce: f32,
    pub parent_ce: f32,
    pub rel_mse: f32,
}

pub fn train_episode_step(
    params: &PhisharpParams,
    frame: &PerceptionFrame,
    g_true: &[f32],
    parent_true: &[usize],
    mode_hist_true: f32,
    grads: &mut PhisharpGrads,
) -> TrainingLosses {
    let n = frame.len;
    let v_count = frame.v_count;
    if n == 0 {
        return TrainingLosses {
            total: 0.0,
            recon_ce: 0.0,
            origin_bce: 0.0,
            parent_ce: 0.0,
            rel_mse: 0.0,
        };
    }

    // 1. Encodage & Réflexion
    let (h0, h0_proj, in_ln_cache) = params.encoder.forward(&frame.node_feats, n);
    let (h_final, _e_final, traj_cache) = params.core.forward_reflexive(
        &h0,
        &frame.e_mat,
        &frame.geom_feats,
        &frame.slots,
        &frame.slot_counts,
        n,
        v_count,
    );

    // 2. Projection mémoire matricielle en ligne
    let (mem, mem_cache) = OnlineMatrixMemory::build_from_workspace(
        &params.memory,
        &h_final,
        &frame.slots,
        &frame.slot_counts,
        n,
        v_count,
        params.l_cap,
        params.w_cap,
        4.0,
        None,
    );

    // 3. Observation des hypothèses (parent_attn) puis tirage de conclusion (origin g_i)
    let mut origin_logits = vec![0.0; n];
    params.conclusion.origin_proj.forward(&h_final, n, &mut origin_logits);
    let g_pred: Vec<f32> = origin_logits.iter().map(|&x| sigmoid(x)).collect();

    let mut pq = vec![0.0; n * D_STATE];
    let mut pk = vec![0.0; n * D_STATE];
    params.conclusion.parent_q.forward(&h_final, n, &mut pq);
    params.conclusion.parent_k.forward(&h_final, n, &mut pk);

    let inv_ds = 1.0 / (D_STATE as f32).sqrt();
    let mut parent_attn = vec![0.0; n * n];
    let mut logits_row = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            if j <= i {
                let mut dot = 0.0;
                for d in 0..D_STATE {
                    dot += pq[i * D_STATE + d] * pk[j * D_STATE + d];
                }
                logits_row[j] = dot * inv_ds;
            } else {
                logits_row[j] = -1e9;
            }
        }
        softmax_inplace(&logits_row, &mut parent_attn[i * n..(i + 1) * n]);
    }

    // 4. Condensation causale différentiable C_mat & end_gate
    let kappa = 3.0f32;
    let mut rank = vec![0.0; n];
    let mut acc_r = 0.0;
    for i in 0..n {
        rank[i] = acc_r;
        acc_r += g_pred[i];
    }
    let total_g = acc_r;

    let mut cond_w = vec![0.0; n * n];
    let mut c_mat = vec![0.0; n * v_count];
    for r in 0..n {
        for i in 0..n {
            let diff = rank[i] - (r as f32);
            logits_row[i] = -kappa * diff * diff + (g_pred[i] + 1e-4).ln();
        }
        softmax_inplace(&logits_row, &mut cond_w[r * n..(r + 1) * n]);
        for i in 0..n {
            let w = cond_w[r * n + i];
            for a in 0..v_count {
                c_mat[r * v_count + a] += w * frame.u_mat[i * v_count + a];
            }
        }
    }

    let mut end_gate = vec![0.0; n];
    for r in 0..n {
        end_gate[r] = sigmoid(8.0 * ((r as f32) + 1.5 - total_g));
    }

    // 5. Dépliage du Moule
    let (u_hats, unroll_cache) =
        unroll_mold(&params.mold_step, &mem, &c_mat, &end_gate, n, n, None);

    // 6. Calcul des pertes & gradients initiaux
    let inv_n = 1.0 / (n as f32);
    let mut recon_ce = 0.0f32;
    let mut d_u_hats = vec![0.0; n * v_count];
    for t in 0..n {
        let target_slot = frame.slots[t];
        let p = u_hats[t * v_count + target_slot].clamp(1e-6, 1.0);
        recon_ce -= p.ln() * inv_n;
        d_u_hats[t * v_count + target_slot] -= inv_n / p;
    }

    // Perte relationnelle méta-abstraite MSE(U_hat U_hat^T, E)
    let mut rel_mse = 0.0f32;
    let inv_n2 = 1.0 / ((n * n) as f32);
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0;
            for a in 0..v_count {
                dot += u_hats[i * v_count + a] * u_hats[j * v_count + a];
            }
            let diff = dot - frame.e_mat[i * n + j];
            rel_mse += 0.5 * diff * diff * inv_n2;
            let g_rel = 0.35 * diff * inv_n2;
            for a in 0..v_count {
                d_u_hats[i * v_count + a] += g_rel * u_hats[j * v_count + a];
                d_u_hats[j * v_count + a] += g_rel * u_hats[i * v_count + a];
            }
        }
    }

    // Perte auxiliaire sur hypothèses (parent_ce) et conclusion (origin_bce + mode_hist)
    let mut parent_ce = 0.0f32;
    let mut d_parent_attn = vec![0.0; n * n];
    for i in 0..n {
        let pt = parent_true[i].min(i);
        let p = parent_attn[i * n + pt].clamp(1e-6, 1.0);
        parent_ce -= p.ln() * inv_n;
        d_parent_attn[i * n + pt] -= 0.4 * inv_n / p;
    }

    let mut origin_bce = 0.0f32;
    let mut d_g = vec![0.0; n];
    for i in 0..n {
        let gp = g_pred[i].clamp(1e-6, 1.0 - 1e-6);
        let gt = g_true[i];
        origin_bce -= (gt * gp.ln() + (1.0 - gt) * (1.0 - gp).ln()) * inv_n;
        d_g[i] += 0.8 * inv_n * (gp - gt) / (gp * (1.0 - gp));
    }

    let mh_p = unroll_cache.mode_hist.clamp(1e-6, 1.0 - 1e-6);
    let mh_bce = -(mode_hist_true * mh_p.ln() + (1.0 - mode_hist_true) * (1.0 - mh_p).ln());
    let d_mh_logit_sup = 0.3 * (mh_p - mode_hist_true);
    grads.mold_step.mode_hist_proj.db[0] += d_mh_logit_sup;
    for d in 0..D_MOLD {
        grads.mold_step.mode_hist_proj.dw[d] += d_mh_logit_sup * mem.z_mold[d];
    }

    let total = recon_ce + 0.35 * rel_mse + 0.4 * parent_ce + 0.8 * origin_bce + 0.3 * mh_bce;

    // 7. Backward BPTT du Moule
    let mut d_c_mat = vec![0.0; n * v_count];
    let mut d_end_gate = vec![0.0; n];
    let mut d_mem = mem.zeros_grad_out();
    unroll_mold_backward(
        &params.mold_step,
        &mem,
        &unroll_cache,
        &d_u_hats,
        &mut d_c_mat,
        &mut d_end_gate,
        &mut d_mem,
        &mut grads.mold_step,
    );

    // 8. Backward condensation -> d_g -> d_h_final
    let mut d_total_g = 0.0f32;
    for r in 0..n {
        let eg = end_gate[r];
        d_total_g += d_end_gate[r] * eg * (1.0 - eg) * (-8.0);
    }

    let mut d_rank = vec![0.0; n];
    let mut d_cw_row = vec![0.0; n];
    let mut d_clog_row = vec![0.0; n];
    for r in 0..n {
        d_cw_row.fill(0.0);
        d_clog_row.fill(0.0);
        for i in 0..n {
            let mut acc = 0.0;
            for a in 0..v_count {
                acc += d_c_mat[r * v_count + a] * frame.u_mat[i * v_count + a];
            }
            d_cw_row[i] = acc;
        }
        softmax_backward(&cond_w[r * n..(r + 1) * n], &d_cw_row, &mut d_clog_row);
        for i in 0..n {
            let dl = d_clog_row[i];
            d_g[i] += dl / (g_pred[i] + 1e-4);
            d_rank[i] += dl * (-2.0 * kappa * (rank[i] - r as f32));
        }
    }

    let mut suffix_dr = 0.0f32;
    for j in (0..n).rev() {
        d_g[j] += suffix_dr + d_total_g;
        suffix_dr += d_rank[j];
    }

    let mut d_origin_logits = vec![0.0; n];
    for i in 0..n {
        d_origin_logits[i] = d_g[i] * g_pred[i] * (1.0 - g_pred[i]);
    }
    let mut d_h_final = vec![0.0; n * D_MODEL];
    params.conclusion.origin_proj.backward(
        &h_final,
        n,
        &d_origin_logits,
        &mut d_h_final,
        &mut grads.conclusion.origin_proj,
    );

    // Parent attention backward
    let mut d_pq = vec![0.0; n * D_STATE];
    let mut d_pk = vec![0.0; n * D_STATE];
    let mut d_plog_row = vec![0.0; n];
    for i in 0..n {
        d_plog_row.fill(0.0);
        softmax_backward(
            &parent_attn[i * n..(i + 1) * n],
            &d_parent_attn[i * n..(i + 1) * n],
            &mut d_plog_row,
        );
        for j in 0..=i {
            let g = d_plog_row[j] * inv_ds;
            for d in 0..D_STATE {
                d_pq[i * D_STATE + d] += g * pk[j * D_STATE + d];
                d_pk[j * D_STATE + d] += g * pq[i * D_STATE + d];
            }
        }
    }
    params.conclusion.parent_q.backward(
        &h_final,
        n,
        &d_pq,
        &mut d_h_final,
        &mut grads.conclusion.parent_q,
    );
    params.conclusion.parent_k.backward(
        &h_final,
        n,
        &d_pk,
        &mut d_h_final,
        &mut grads.conclusion.parent_k,
    );

    // 9. Backward mémoire matricielle + cœur réflexif + encodeur
    mem.backward(
        &params.memory,
        &mem_cache,
        &frame.slots,
        &frame.slot_counts,
        &d_mem,
        &mut d_h_final,
        &mut grads.memory,
    );

    let mut d_h0 = vec![0.0; n * D_MODEL];
    params.core.backward_reflexive(
        &traj_cache,
        &frame.geom_feats,
        &frame.slots,
        &frame.slot_counts,
        &d_h_final,
        None,
        &mut d_h0,
        &mut grads.core,
    );

    params.encoder.backward(
        &frame.node_feats,
        &h0_proj,
        &in_ln_cache,
        n,
        &d_h0,
        &mut grads.encoder,
    );

    TrainingLosses {
        total,
        recon_ce,
        origin_bce,
        parent_ce,
        rel_mse,
    }
}

// ---------------------------------------------------------------------------
// Évaluation mentale des Moules et affinage en ligne sur M (zéro règle codée)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MentalMold {
    pub conclusion_slots: Vec<usize>,
    pub c_mat: Vec<f32>,
    pub end_gate: Vec<f32>,
    pub buf_len: usize,
    pub mem: OnlineMatrixMemory,
    pub mode_hist_override: Option<f32>,
    pub verbatim: bool,
}

impl MentalMold {
    /// Exécute mentalement le Moule sur `target_len` pas et retourne la séquence de rôles prédits.
    pub fn generate_slots(&self, mold_step: &MoldStepParams, target_len: usize) -> Vec<usize> {
        if self.verbatim {
            if target_len <= self.buf_len {
                return self.conclusion_slots[..target_len].to_vec();
            }
            return Vec::new();
        }
        let (u_hats, _) = unroll_mold(
            mold_step,
            &self.mem,
            &self.c_mat,
            &self.end_gate,
            self.buf_len,
            target_len,
            self.mode_hist_override,
        );
        let vc = self.mem.v_count;
        let mut pred = Vec::with_capacity(target_len);
        for t in 0..target_len {
            let row = &u_hats[t * vc..(t + 1) * vc];
            let mut best_a = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (a, &val) in row.iter().enumerate() {
                if val > best_v {
                    best_v = val;
                    best_a = a;
                }
            }
            pred.push(best_a);
        }
        pred
    }
}

/// Vérifie exactement si `pred_slots[0..len]` régénère `actual_bytes[0..len]` à bijection près.
pub fn is_relationally_isomorphic(pred_slots: &[usize], actual_bytes: &[u8]) -> bool {
    if pred_slots.len() != actual_bytes.len() {
        return false;
    }
    let mut slot_to_byte: Vec<(usize, u8)> = Vec::new();
    let mut byte_to_slot: [Option<usize>; 256] = [None; 256];

    for (&s, &b) in pred_slots.iter().zip(actual_bytes.iter()) {
        let existing_s = byte_to_slot[b as usize];
        let existing_b = slot_to_byte.iter().find(|(sl, _)| *sl == s).map(|(_, by)| *by);

        match (existing_s, existing_b) {
            (Some(es), Some(eb)) => {
                if es != s || eb != b {
                    return false;
                }
            }
            (None, None) => {
                byte_to_slot[b as usize] = Some(s);
                slot_to_byte.push((s, b));
            }
            _ => return false,
        }
    }
    true
}

/// Calcule mentalement les Moules par projection sur `OnlineMatrixMemory` à partir des
/// hypothèses et probabilités d'origine `g`, avec adaptation rapide en ligne de `M` seule.
pub fn abduce_frame_mental(
    params: &PhisharpParams,
    frame: &PerceptionFrame,
    raw_bytes: &[u8],
    prev_struct: Option<&[f32]>,
) -> (MentalMold, Vec<f32>) {
    let n = frame.len;
    let vc = frame.v_count;
    let (h0, _, _) = params.encoder.forward(&frame.node_feats, n);
    let (h_final, _, _) = params.core.forward_reflexive(
        &h0,
        &frame.e_mat,
        &frame.geom_feats,
        &frame.slots,
        &frame.slot_counts,
        n,
        vc,
    );

    let (base_mem, _) = OnlineMatrixMemory::build_from_workspace(
        &params.memory,
        &h_final,
        &frame.slots,
        &frame.slot_counts,
        n,
        vc,
        params.l_cap,
        params.w_cap,
        6.0,
        prev_struct,
    );

    let mut origin_logits = vec![0.0; n];
    params.conclusion.origin_proj.forward(&h_final, n, &mut origin_logits);
    let g_scores: Vec<f32> = origin_logits.iter().map(|&x| sigmoid(x)).collect();

    // Construction de candidats de conclusion strictement ordonnés par la géométrie de g_scores
    let mut candidate_masks: Vec<Vec<usize>> = Vec::new();

    // 1. Coupes par seuils neuronaux décroissants sur g_scores
    for &tau in &[0.85, 0.65, 0.5, 0.35] {
        let idxs: Vec<usize> = (0..n).filter(|&i| g_scores[i] >= tau).collect();
        if !idxs.is_empty() && !candidate_masks.contains(&idxs) {
            candidate_masks.push(idxs);
        }
    }

    // 2. Préfixes classés par chute de score g_scores[m-1] - g_scores[m]
    let mut prefix_ranks: Vec<(usize, f32)> = (1..=n)
        .map(|m| {
            let mut score = 0.0f32;
            for i in 0..m {
                score += g_scores[i];
            }
            for i in m..n {
                score += 1.0 - g_scores[i];
            }
            // Pénalité de longueur douce (rasoir d'Occam neuronal)
            (m, score - 0.08 * (m as f32))
        })
        .collect();
    prefix_ranks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (m, _) in prefix_ranks.into_iter().take(8) {
        let idxs: Vec<usize> = (0..m).collect();
        if !candidate_masks.contains(&idxs) {
            candidate_masks.push(idxs);
        }
    }

    // Ajout des petites longueurs restantes au cas où la chute neuronale serait ambiguë,
    // toujours ordonnées de la plus parcimonieuse à la plus longue.
    for m in 1..=n {
        let idxs: Vec<usize> = (0..m).collect();
        if !candidate_masks.contains(&idxs) {
            candidate_masks.push(idxs);
        }
    }

    // Tri par parcimonie (longueur croissante) puis score neuronal moyen
    candidate_masks.sort_by(|a, b| {
        a.len().cmp(&b.len()).then_with(|| {
            let sa: f32 = a.iter().map(|&i| g_scores[i]).sum::<f32>();
            let sb: f32 = b.iter().map(|&i| g_scores[i]).sum::<f32>();
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    let hist_default = {
        let mut mh = [0.0f32; 1];
        params
            .mold_step
            .mode_hist_proj
            .forward(&base_mem.z_mold, 1, &mut mh);
        sigmoid(mh[0])
    };
    let hist_modes = if hist_default >= 0.5 {
        [Some(1.0f32), Some(0.0f32)]
    } else {
        [Some(0.0f32), Some(1.0f32)]
    };

    // Recherche mentale: on retient le premier Moule qui régénère exactement l'effet relationnellement
    for idxs in &candidate_masks {
        let m = idxs.len();
        if m == n {
            break;
        }
        let mut c_mat = vec![0.0; m * vc];
        let mut end_gate = vec![0.0; m];
        let mut conc_slots = Vec::with_capacity(m);
        for (pos, &orig_i) in idxs.iter().enumerate() {
            let s = frame.slots[orig_i];
            conc_slots.push(s);
            c_mat[pos * vc + s] = 1.0;
            end_gate[pos] = if pos + 1 == m { 1.0 } else { 0.0 };
        }

        for &h_mode in &hist_modes {
            // Test direct sur la mémoire matricielle projetée
            let direct_mold = MentalMold {
                conclusion_slots: conc_slots.clone(),
                c_mat: c_mat.clone(),
                end_gate: end_gate.clone(),
                buf_len: m,
                mem: base_mem.clone(),
                mode_hist_override: h_mode,
                verbatim: false,
            };
            let pred = direct_mold.generate_slots(&params.mold_step, n);
            if is_relationally_isomorphic(&pred, raw_bytes) {
                return (direct_mold, g_scores);
            }

            // Sinon, affinage rapide en ligne uniquement sur les matrices rapides de `mem`
            // (poids statiques `params.mold_step` totalement gelés)
            if let Some(settled) = settle_fast_memory_mold(
                &params.mold_step,
                &base_mem,
                &c_mat,
                &end_gate,
                &conc_slots,
                m,
                frame,
                raw_bytes,
                h_mode,
            ) {
                return (settled, g_scores);
            }
        }
    }

    // Repli rigoureux: si aucun Moule réduit ne régénère exactement l'effet, la perception entière
    // est retenue comme sa propre cause irréductible (aucune fausse conclusion).
    let mut c_full = vec![0.0; n * vc];
    let mut end_full = vec![0.0; n];
    for i in 0..n {
        c_full[i * vc + frame.slots[i]] = 1.0;
        if i + 1 == n {
            end_full[i] = 1.0;
        }
    }
    let fallback = MentalMold {
        conclusion_slots: frame.slots.clone(),
        c_mat: c_full,
        end_gate: end_full,
        buf_len: n,
        mem: base_mem,
        mode_hist_override: Some(0.0),
        verbatim: true,
    };
    (fallback, g_scores)
}

/// Adaptation rapide en ligne sur la mémoire matricielle `M` seule (sans toucher aux poids statiques).
fn settle_fast_memory_mold(
    mold_step: &MoldStepParams,
    base_mem: &OnlineMatrixMemory,
    c_mat: &[f32],
    end_gate: &[f32],
    conc_slots: &[usize],
    buf_len: usize,
    frame: &PerceptionFrame,
    raw_bytes: &[u8],
    hist_override: Option<f32>,
) -> Option<MentalMold> {
    let n = frame.len;
    let vc = frame.v_count;
    let mut mem = base_mem.clone();
    let mut dummy_grads = mold_step.zeros_grad();
    let mut d_c_mat = vec![0.0; buf_len * vc];
    let mut d_end_gate = vec![0.0; buf_len];

    // Logits sous-jacents pour optimiser proprement m_op, m_sub, m_sub_stop dans le simplexe
    let mut z_logits = mem.z_mold.clone();
    let mut struct_w = mem.m_struct.clone();
    let mut slot_w = mem.m_slot.clone();
    let mut op_logits: Vec<f32> = mem.m_op.iter().map(|&p| (p + 1e-4).ln()).collect();
    let mut sub_logits: Vec<f32> = mem.m_sub.iter().map(|&p| (p + 1e-4).ln()).collect();
    let mut stop_logits: Vec<f32> = mem.m_sub_stop.iter().map(|&p| (p + 1e-4).ln()).collect();

    let lr = 0.35f32;
    for iter in 0..14 {
        // Projection softmax des matrices stochastiques de mémoire rapide
        for a in 0..vc {
            softmax_inplace(
                &op_logits[a * vc..(a + 1) * vc],
                &mut mem.m_op[a * vc..(a + 1) * vc],
            );
            for r in 0..L_SUB {
                let off = (a * L_SUB + r) * vc;
                softmax_inplace(&sub_logits[off..off + vc], &mut mem.m_sub[off..off + vc]);
            }
            softmax_inplace(
                &stop_logits[a * L_SUB..(a + 1) * L_SUB],
                &mut mem.m_sub_stop[a * L_SUB..(a + 1) * L_SUB],
            );
        }
        mem.z_mold.copy_from_slice(&z_logits);
        mem.m_struct.copy_from_slice(&struct_w);
        mem.m_slot.copy_from_slice(&slot_w);

        let (u_hats, cache) = unroll_mold(
            mold_step,
            &mem,
            c_mat,
            end_gate,
            buf_len,
            n,
            hist_override,
        );

        let mut pred = Vec::with_capacity(n);
        let mut d_u_hats = vec![0.0; n * vc];
        let mut ce = 0.0f32;
        for t in 0..n {
            let target = frame.slots[t];
            let row = &u_hats[t * vc..(t + 1) * vc];
            let p = row[target].clamp(1e-6, 1.0);
            ce -= p.ln();
            d_u_hats[t * vc + target] -= 1.0 / (p * (n as f32));
            let mut best_a = 0;
            let mut best_v = f32::NEG_INFINITY;
            for (a, &val) in row.iter().enumerate() {
                if val > best_v {
                    best_v = val;
                    best_a = a;
                }
            }
            pred.push(best_a);
        }
        if is_relationally_isomorphic(&pred, raw_bytes) {
            return Some(MentalMold {
                conclusion_slots: conc_slots.to_vec(),
                c_mat: c_mat.to_vec(),
                end_gate: end_gate.to_vec(),
                buf_len,
                mem,
                mode_hist_override: hist_override,
                verbatim: false,
            });
        }
        if iter == 0 && ce > 1.8 * (n as f32) {
            // Candidat manifestement incompatible: abandon précoce
            return None;
        }

        let mut d_mem = mem.zeros_grad_out();
        d_c_mat.fill(0.0);
        d_end_gate.fill(0.0);
        dummy_grads.zero();
        unroll_mold_backward(
            mold_step,
            &mem,
            &cache,
            &d_u_hats,
            &mut d_c_mat,
            &mut d_end_gate,
            &mut d_mem,
            &mut dummy_grads,
        );

        for i in 0..z_logits.len() {
            z_logits[i] -= lr * d_mem.d_z_mold[i].clamp(-2.0, 2.0);
        }
        for i in 0..struct_w.len() {
            struct_w[i] -= lr * d_mem.d_m_struct[i].clamp(-2.0, 2.0);
        }
        for i in 0..slot_w.len() {
            slot_w[i] -= lr * d_mem.d_m_slot[i].clamp(-2.0, 2.0);
        }

        let mut d_op_l = vec![0.0; op_logits.len()];
        for a in 0..vc {
            softmax_backward(
                &mem.m_op[a * vc..(a + 1) * vc],
                &d_mem.d_m_op[a * vc..(a + 1) * vc],
                &mut d_op_l[a * vc..(a + 1) * vc],
            );
            for r in 0..L_SUB {
                let off = (a * L_SUB + r) * vc;
                let mut d_sub_l = vec![0.0; vc];
                softmax_backward(
                    &mem.m_sub[off..off + vc],
                    &d_mem.d_m_sub[off..off + vc],
                    &mut d_sub_l,
                );
                for b in 0..vc {
                    sub_logits[off + b] -= lr * 2.0 * d_sub_l[b].clamp(-2.0, 2.0);
                }
            }
            let mut d_st_l = vec![0.0; L_SUB];
            softmax_backward(
                &mem.m_sub_stop[a * L_SUB..(a + 1) * L_SUB],
                &d_mem.d_m_sub_stop[a * L_SUB..(a + 1) * L_SUB],
                &mut d_st_l,
            );
            for r in 0..L_SUB {
                stop_logits[a * L_SUB + r] -= lr * 2.0 * d_st_l[r].clamp(-2.0, 2.0);
            }
        }
        for i in 0..op_logits.len() {
            op_logits[i] -= lr * 2.0 * d_op_l[i].clamp(-2.0, 2.0);
        }
    }
    None
}