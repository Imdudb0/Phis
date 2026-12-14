#![forbid(unsafe_code)]

use crate::autograd::{NodeId, Param, Tape};
use crate::memory::{
    MemoryParams, NODE_REL_DIM, PAIR_REL_DIM, RelationalPerception,
};
use crate::tensor::{Rng, Tensor, sigmoid};

/// Architectural configuration of the Phisharp abductive agent.
#[derive(Clone, Copy, Debug)]
pub struct ModelConfig {
    /// Literal row capacity W_cap of the online matrix memory M in R^{W_cap x D}.
    pub w_cap: usize,
    /// Latent workspace dimension D.
    pub d_model: usize,
    /// Hidden dimension H of the reflexive neural blocks.
    pub d_hidden: usize,
    /// Maximum number of reflexive passes K (step 1 = observe hypotheses, steps 2..K = meta-hypotheses).
    pub refl_steps: usize,
    /// Fixed-point convergence threshold for reflexive workspace stabilization.
    pub conv_eps: f32,
    /// Minimum relational fidelity required for a Mold to be accepted as regenerating the effect.
    pub mold_threshold: f32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            w_cap: 32,
            d_model: 32,
            d_hidden: 64,
            refl_steps: 4,
            conv_eps: 1e-3,
            mold_threshold: 0.90,
        }
    }
}

/// Abduced causal explanation (Conclusion) together with its online matrix memory reference.
#[derive(Clone, Debug)]
pub struct AbductiveConclusion {
    /// Generative causal operator C in R^{D x D} expressing the cause of the perceived effect.
    pub operator: Tensor,
    /// Initial causal state c_0 in R^{1 x D}.
    pub seed: Tensor,
    /// Snapshot of the online matrix memory M in R^{W_cap x D} bound during abduction.
    pub memory_snapshot: Tensor,
    /// Perceived effect width w <= W_cap from which this conclusion was abduced.
    pub active_width: usize,
    /// Number of reflexive passes executed until stabilization.
    pub reflexive_steps: usize,
    /// Final normalized workspace delta ||W^(K) - W^(K-1)||_F / ||W^(K-1)||_F.
    pub convergence_delta: f32,
    /// True while the perception stream is still open/incomplete or awaiting validation on wider effects.
    pub is_conjecture: bool,
}

/// Evaluation of a referentially projected Mold against a target relational effect R(E).
#[derive(Clone, Debug)]
pub struct MoldReport {
    /// Regenerated relational probability matrix R_hat in [0, 1]^{L x L}.
    pub mold_probs: Tensor,
    /// Pre-sigmoid relational logits of shape (L, L).
    pub mold_logits: Tensor,
    /// Exact binary match ratio between (R_hat >= 0.5) and R(E).
    pub relational_accuracy: f32,
    /// F1 score on off-diagonal equivalence links (prevents degenerate trivial molds).
    pub relational_f1: f32,
    /// Mean binary cross-entropy divergence between R_hat and R(E).
    pub bce_loss: f32,
    /// True iff the Mold regenerates the effect up to value permutation and relational structure.
    pub regenerates_effect: bool,
}

/// Differentiable tape handles produced during a forward abductive & mold pass (used by trainer).
#[derive(Clone, Copy, Debug)]
pub struct AbductionTrace {
    pub workspace_final: NodeId,
    pub workspace_prev: NodeId,
    pub memory_final: NodeId,
    pub causal_operator: NodeId,
    pub causal_seed: NodeId,
    pub mold_logits: NodeId,
    pub mold_probs: NodeId,
}

/// Complete 100% connectionist parameter set of Phisharp.
#[derive(Clone, Debug)]
pub struct PhisharpModel {
    pub config: ModelConfig,
    pub params: Vec<Param>,

    // Online Matrix Memory parameters
    pub mem: MemoryParams,

    // Content-free relational perception encoder (S_256 invariant -> W^(0) in R^{w x D})
    pub w_node1: usize,
    pub b_node1: usize,
    pub w_node2: usize,
    pub b_node2: usize,
    pub w_edge1: usize,
    pub b_edge1: usize,
    pub w_edge_bias: usize,
    pub b_edge_bias: usize,
    pub w_edge_msg: usize,
    pub b_edge_msg: usize,
    pub gamma_init: usize,

    // Shared Reflexive Abductive Operator Phi_theta (applied identically at k=1 and k>=2)
    pub gamma_refl1: usize,
    pub w_qw: usize,
    pub w_kw: usize,
    pub w_vw: usize,
    pub w_qm: usize,
    pub w_km: usize,
    pub w_vm: usize,
    pub w_attn_out: usize,
    pub b_attn_out: usize,
    pub gamma_refl2: usize,
    pub w_ff1: usize,
    pub b_ff1: usize,
    pub w_ff2: usize,
    pub b_ff2: usize,
    pub w_ff3: usize,
    pub b_ff3: usize,

    // Causal Conclusion Synthesizer (distills C in R^{D x D} and c_0 in R^{1 x D})
    pub gamma_cause: usize,
    pub w_cause_u: usize,
    pub w_cause_v: usize,
    pub w_cause_glob: usize,
    pub b_cause: usize,
    pub w_seed_q: usize,
    pub b_seed_q: usize,
    pub gamma_seed: usize,

    // Referential Mold Projector (unfolds C via M to regenerate relational effect R_hat)
    pub w_proj_b: usize,
    pub gamma_proj: usize,
    pub w_mold_q: usize,
    pub b_mold: usize,
}

impl PhisharpModel {
    pub fn new(config: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::from_seed(seed);
        let mut params = Vec::with_capacity(48);

        let d = config.d_model;
        let h = config.d_hidden;
        let s_node = (1.0 / (NODE_REL_DIM as f32)).sqrt();
        let s_pair = (1.0 / (PAIR_REL_DIM as f32)).sqrt();
        let s_d = (1.0 / (d as f32)).sqrt();
        let s_h = (1.0 / (h as f32)).sqrt();

        let mem = MemoryParams::register(&mut params, config.w_cap, d, &mut rng);

        // Perception encoder
        let w_node1 = push_param(&mut params, Tensor::randn(NODE_REL_DIM, h, s_node, &mut rng));
        let b_node1 = push_param(&mut params, Tensor::zeros(1, h));
        let w_node2 = push_param(&mut params, Tensor::randn(h, d, s_h, &mut rng));
        let b_node2 = push_param(&mut params, Tensor::zeros(1, d));

        let w_edge1 = push_param(&mut params, Tensor::randn(PAIR_REL_DIM, h, s_pair, &mut rng));
        let b_edge1 = push_param(&mut params, Tensor::zeros(1, h));
        let w_edge_bias = push_param(&mut params, Tensor::randn(h, 1, s_h, &mut rng));
        let b_edge_bias = push_param(&mut params, Tensor::zeros(1, 1));
        let w_edge_msg = push_param(&mut params, Tensor::randn(h, d, s_h, &mut rng));
        let b_edge_msg = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_init = push_param(&mut params, Tensor::ones(1, d));

        // Reflexive operator Phi_theta
        let gamma_refl1 = push_param(&mut params, Tensor::ones(1, d));
        let w_qw = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_kw = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_vw = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_qm = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_km = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_vm = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_attn_out = push_param(&mut params, Tensor::randn(2 * d, d, s_d * 0.7, &mut rng));
        let b_attn_out = push_param(&mut params, Tensor::zeros(1, d));

        let gamma_refl2 = push_param(&mut params, Tensor::ones(1, d));
        let w_ff1 = push_param(&mut params, Tensor::randn(d, h, s_d, &mut rng));
        let b_ff1 = push_param(&mut params, Tensor::zeros(1, h));
        let w_ff2 = push_param(&mut params, Tensor::randn(d, h, s_d, &mut rng));
        let b_ff2 = push_param(&mut params, Tensor::zeros(1, h));
        let w_ff3 = push_param(&mut params, Tensor::randn(h, d, s_h * 0.7, &mut rng));
        let b_ff3 = push_param(&mut params, Tensor::zeros(1, d));

        // Conclusion synthesizer
        let gamma_cause = push_param(&mut params, Tensor::ones(1, d));
        let w_cause_u = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_v = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_glob = push_param(&mut params, Tensor::randn(d, d, s_d * 0.5, &mut rng));
        let b_cause = push_param(&mut params, Tensor::zeros(d, d));
        let w_seed_q = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let b_seed_q = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_seed = push_param(&mut params, Tensor::ones(1, d));

        // Referential Mold projector
        let w_proj_b = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_proj = push_param(&mut params, Tensor::ones(1, d));
        let w_mold_q = push_param(&mut params, Tensor::orthogonal(d, d, 1.0, &mut rng));
        let b_mold = push_param(&mut params, Tensor::from_vec(1, 1, vec![-0.5]));

        Self {
            config,
            params,
            mem,
            w_node1,
            b_node1,
            w_node2,
            b_node2,
            w_edge1,
            b_edge1,
            w_edge_bias,
            b_edge_bias,
            w_edge_msg,
            b_edge_msg,
            gamma_init,
            gamma_refl1,
            w_qw,
            w_kw,
            w_vw,
            w_qm,
            w_km,
            w_vm,
            w_attn_out,
            b_attn_out,
            gamma_refl2,
            w_ff1,
            b_ff1,
            w_ff2,
            b_ff2,
            w_ff3,
            b_ff3,
            gamma_cause,
            w_cause_u,
            w_cause_v,
            w_cause_glob,
            b_cause,
            w_seed_q,
            b_seed_q,
            gamma_seed,
            w_proj_b,
            gamma_proj,
            w_mold_q,
            b_mold,
        }
    }

    pub fn zero_grad(&mut self) {
        for p in &mut self.params {
            p.zero_grad();
        }
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        self.params.iter_mut().collect()
    }

    /// Encodes a content-free relational perception into the initial workspace W^(0) in R^{w x D}
    /// and its relational affinity matrix B_rel^(0) in R^{w x w}.
    fn encode_perception(
        &self,
        tape: &mut Tape,
        perc: &RelationalPerception,
        m_node: NodeId,
    ) -> (NodeId, NodeId) {
        let w = perc.width;
        let d = self.config.d_model;

        let x_node = tape.push_const(perc.node_features.clone());
        let x_pair = tape.push_const(perc.pair_features.clone());

        // Node relational MLP
        let wn1 = tape.push_param(self.w_node1, &self.params[self.w_node1]);
        let bn1 = tape.push_param(self.b_node1, &self.params[self.b_node1]);
        let wn2 = tape.push_param(self.w_node2, &self.params[self.w_node2]);
        let bn2 = tape.push_param(self.b_node2, &self.params[self.b_node2]);

        let nh = tape.matmul(x_node, wn1);
        let nh = tape.add_row_bias(nh, bn1);
        let nh = tape.silu(nh);
        let node_emb = tape.matmul(nh, wn2);
        let node_emb = tape.add_row_bias(node_emb, bn2);

        // Pairwise relational MLP -> edge affinity logits (w*w, 1) & edge messages (w*w, D)
        let we1 = tape.push_param(self.w_edge1, &self.params[self.w_edge1]);
        let be1 = tape.push_param(self.b_edge1, &self.params[self.b_edge1]);
        let web = tape.push_param(self.w_edge_bias, &self.params[self.w_edge_bias]);
        let beb = tape.push_param(self.b_edge_bias, &self.params[self.b_edge_bias]);
        let wem = tape.push_param(self.w_edge_msg, &self.params[self.w_edge_msg]);
        let bem = tape.push_param(self.b_edge_msg, &self.params[self.b_edge_msg]);

        let eh = tape.matmul(x_pair, we1);
        let eh = tape.add_row_bias(eh, be1);
        let eh = tape.silu(eh);

        let edge_logits_flat = tape.matmul(eh, web);
        let edge_logits_flat = tape.add_row_bias(edge_logits_flat, beb);

        let edge_msgs_flat = tape.matmul(eh, wem);
        let edge_msgs_flat = tape.add_row_bias(edge_msgs_flat, bem);

        // Reshape edge_logits_flat (w*w, 1) -> B_rel^(0) (w, w)
        let b_rel0 = reshape_flat_to_square(tape, edge_logits_flat, w);

        // Aggregate pairwise relational messages per position via softmax(B_rel^(0))
        let edge_attn = tape.row_softmax(b_rel0);
        let rel_ctx = aggregate_edge_messages(tape, edge_attn, edge_msgs_flat, w, d);

        // Bind with active memory substrate M_0[0..w, :] to form W^(0) in R^{w x D}
        let m_active = self.mem.read_active(tape, m_node, w, self.config.w_cap);
        let combined = tape.add(node_emb, rel_ctx);
        let combined = tape.add(combined, m_active);
        let gamma0 = tape.push_param(self.gamma_init, &self.params[self.gamma_init]);
        let w0 = tape.rms_norm(combined, gamma0, 1e-5);

        (w0, b_rel0)
    }

    /// Unified reflexive operator Phi_theta:
    /// Maps (W^(k-1), M^(k-1), B_rel^(k-1)) -> (W^(k), M^(k)) in the exact same workspace geometry.
    fn reflexive_step(
        &self,
        tape: &mut Tape,
        workspace: NodeId,
        m_node: NodeId,
        rel_bias: NodeId,
        w: usize,
    ) -> (NodeId, NodeId) {
        let d = self.config.d_model;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        let g1 = tape.push_param(self.gamma_refl1, &self.params[self.gamma_refl1]);
        let w_norm = tape.rms_norm(workspace, g1, 1e-5);
        let m_active = self.mem.read_active(tape, m_node, w, self.config.w_cap);

        // 1. Relational self-interaction across the workspace
        let wqw = tape.push_param(self.w_qw, &self.params[self.w_qw]);
        let wkw = tape.push_param(self.w_kw, &self.params[self.w_kw]);
        let wvw = tape.push_param(self.w_vw, &self.params[self.w_vw]);

        let qw = tape.matmul(w_norm, wqw);
        let kw = tape.matmul(w_norm, wkw);
        let vw = tape.matmul(w_norm, wvw);

        let self_scores = tape.matmul_t(qw, kw);
        let self_scores = tape.scale(self_scores, inv_sqrt_d);
        let self_scores = tape.add(self_scores, rel_bias);
        let self_attn = tape.row_softmax(self_scores);
        let h_self = tape.matmul(self_attn, vw);

        // 2. Referential grounding against online matrix memory M_active
        let wqm = tape.push_param(self.w_qm, &self.params[self.w_qm]);
        let wkm = tape.push_param(self.w_km, &self.params[self.w_km]);
        let wvm = tape.push_param(self.w_vm, &self.params[self.w_vm]);

        let qm = tape.matmul(w_norm, wqm);
        let km = tape.matmul(m_active, wkm);
        let vm = tape.matmul(m_active, wvm);

        let mem_scores = tape.matmul_t(qm, km);
        let mem_scores = tape.scale(mem_scores, inv_sqrt_d);
        let mem_attn = tape.row_softmax(mem_scores);
        let h_mem = tape.matmul(mem_attn, vm);

        // 3. Fuse relational hypotheses with memory references
        let h_cat = tape.concat_cols(h_self, h_mem);
        let w_ao = tape.push_param(self.w_attn_out, &self.params[self.w_attn_out]);
        let b_ao = tape.push_param(self.b_attn_out, &self.params[self.b_attn_out]);
        let delta_attn = tape.matmul(h_cat, w_ao);
        let delta_attn = tape.add_row_bias(delta_attn, b_ao);
        let w_mid = tape.add(workspace, delta_attn);

        // 4. SwiGLU reflexive hypothesis refinement
        let g2 = tape.push_param(self.gamma_refl2, &self.params[self.gamma_refl2]);
        let w_mid_norm = tape.rms_norm(w_mid, g2, 1e-5);

        let wff1 = tape.push_param(self.w_ff1, &self.params[self.w_ff1]);
        let bff1 = tape.push_param(self.b_ff1, &self.params[self.b_ff1]);
        let wff2 = tape.push_param(self.w_ff2, &self.params[self.w_ff2]);
        let bff2 = tape.push_param(self.b_ff2, &self.params[self.b_ff2]);
        let wff3 = tape.push_param(self.w_ff3, &self.params[self.w_ff3]);
        let bff3 = tape.push_param(self.b_ff3, &self.params[self.b_ff3]);

        let gate_pre = tape.matmul(w_mid_norm, wff1);
        let gate_pre = tape.add_row_bias(gate_pre, bff1);
        let gate = tape.silu(gate_pre);

        let up = tape.matmul(w_mid_norm, wff2);
        let up = tape.add_row_bias(up, bff2);

        let gated = tape.mul(gate, up);
        let ff_out = tape.matmul(gated, wff3);
        let ff_out = tape.add_row_bias(ff_out, bff3);

        let w_next = tape.add(w_mid, ff_out);

        // 5. Update online matrix memory M with newly formed hypotheses
        let m_next = self.mem.update_online(
            tape,
            &self.params,
            m_node,
            w_next,
            w,
            self.config.w_cap,
            d,
        );

        (w_next, m_next)
    }

    /// Distills the generative causal operator C in R^{D x D} and initial causal state c_0 in R^{1 x D}
    /// from the stabilized reflexive workspace W^(K) and online matrix memory M^(K).
    fn synthesize_conclusion(
        &self,
        tape: &mut Tape,
        workspace: NodeId,
        m_node: NodeId,
        w: usize,
    ) -> (NodeId, NodeId) {
        let d = self.config.d_model;
        let inv_w = 1.0 / (w as f32);
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        let gc = tape.push_param(self.gamma_cause, &self.params[self.gamma_cause]);
        let w_norm = tape.rms_norm(workspace, gc, 1e-5);

        let wcu = tape.push_param(self.w_cause_u, &self.params[self.w_cause_u]);
        let wcv = tape.push_param(self.w_cause_v, &self.params[self.w_cause_v]);
        let wcg = tape.push_param(self.w_cause_glob, &self.params[self.w_cause_glob]);
        let bc = tape.push_param(self.b_cause, &self.params[self.b_cause]);

        // Bilinear causal law synthesis: C = tanh((1/w) U^T V + diag(mean(W_norm) W_glob) + b_cause)
        let u = tape.matmul(w_norm, wcu); // (w, D)
        let v = tape.matmul(w_norm, wcv); // (w, D)
        let u_t = tape.transpose(u); // (D, w)
        let outer_acc = tape.matmul(u_t, v); // (D, D)
        let outer_mean = tape.scale(outer_acc, inv_w);

        let ones_row = tape.push_const(Tensor::from_vec(1, w, vec![inv_w; w]));
        let w_mean = tape.matmul(ones_row, w_norm); // (1, D)
        let glob_vec = tape.matmul(w_mean, wcg); // (1, D)
        let glob_outer = tape.outer_product(glob_vec, glob_vec); // (D, D)

        let c_raw = tape.add(outer_mean, glob_outer);
        let c_raw = tape.add(c_raw, bc);
        let causal_op = tape.tanh(c_raw);

        // Initial causal seed c_0 anchored on the onset of the workspace and matrix memory
        let w_first = tape.slice_rows(w_norm, 0, 1); // (1, D)
        let wsq = tape.push_param(self.w_seed_q, &self.params[self.w_seed_q]);
        let bsq = tape.push_param(self.b_seed_q, &self.params[self.b_seed_q]);
        let seed_q = tape.matmul(w_first, wsq);
        let seed_q = tape.add_row_bias(seed_q, bsq);

        let m_active = self.mem.read_active(tape, m_node, w, self.config.w_cap);
        let seed_scores = tape.matmul_t(seed_q, m_active);
        let seed_scores = tape.scale(seed_scores, inv_sqrt_d);
        let seed_attn = tape.row_softmax(seed_scores);
        let seed_mem = tape.matmul(seed_attn, m_active);

        let seed_sum = tape.add(w_first, seed_mem);
        let gs = tape.push_param(self.gamma_seed, &self.params[self.gamma_seed]);
        let causal_seed = tape.rms_norm(seed_sum, gs, 1e-5);

        (causal_op, causal_seed)
    }

    /// Referentially projects a Conclusion (C, c_0) onto the online Matrix Memory M
    /// over `target_len` steps to regenerate the abstract relational Mold R_hat in [0, 1]^{L x L}.
    /// Never accesses ground-truth bytes during generation.
    pub fn project_mold_on_tape(
        &self,
        tape: &mut Tape,
        causal_op: NodeId,
        causal_seed: NodeId,
        m_node: NodeId,
        active_w: usize,
        target_len: usize,
    ) -> (NodeId, NodeId) {
        let d = self.config.d_model;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        let m_active = self.mem.read_active(tape, m_node, active_w, self.config.w_cap);
        let b_proj = tape.push_param(self.w_proj_b, &self.params[self.w_proj_b]);
        let g_proj = tape.push_param(self.gamma_proj, &self.params[self.gamma_proj]);

        let mut states: Vec<NodeId> = Vec::with_capacity(target_len);
        let mut z_t = causal_seed; // (1, D)
        states.push(z_t);

        for _step in 1..target_len {
            // Advance latent causal trajectory under Conclusion operator C
            let z_lin = tape.matmul(z_t, causal_op);
            let z_lin = tape.add_row_bias(z_lin, b_proj);
            let z_act = tape.silu(z_lin);

            // Referential projection onto matrix memory M_active
            let mem_scores = tape.matmul_t(z_act, m_active);
            let mem_scores = tape.scale(mem_scores, inv_sqrt_d);
            let mem_attn = tape.row_softmax(mem_scores);
            let mem_ref = tape.matmul(mem_attn, m_active);

            let z_combined = tape.add(z_act, mem_ref);
            z_t = tape.rms_norm(z_combined, g_proj, 1e-5);
            states.push(z_t);
        }

        // Stack trajectory states [z_0; ...; z_{L-1}] into Z of shape (L, D)
        let z_traj = stack_row_vectors(tape, &states);

        // Compute pairwise relational Mold logits L_hat_ij = <W_mold z_i, W_mold z_j> / sqrt(D) + b_mold
        let w_mq = tape.push_param(self.w_mold_q, &self.params[self.w_mold_q]);
        let b_m = tape.push_param(self.b_mold, &self.params[self.b_mold]);

        let z_proj = tape.matmul(z_traj, w_mq);
        let raw_sim = tape.matmul_t(z_proj, z_proj);
        let scaled_sim = tape.scale(raw_sim, inv_sqrt_d);
        let mold_logits = tape.add_row_bias_2d(scaled_sim, b_m, target_len);
        let mold_probs = tape.sigmoid(mold_logits);

        (mold_logits, mold_probs)
    }

    /// Full differentiable forward pass used during procedural training:
    /// 1. Encodes perception (S_256 invariant)
    /// 2. Step k=1: observes hypotheses from perception
    /// 3. Steps k=2..K: reflexively applies the exact same Phi_theta to its own workspace
    /// 4. Distills causal conclusion (C, c_0)
    /// 5. Referentially projects Mold over `target_len` steps
    pub fn forward_trace(
        &self,
        tape: &mut Tape,
        perc: &RelationalPerception,
        target_len: usize,
    ) -> AbductionTrace {
        let w = perc.width;
        let inv_sqrt_d = 1.0 / (self.config.d_model as f32).sqrt();

        let m0 = self.mem.init_memory(tape, &self.params);
        let (w0, b_rel0) = self.encode_perception(tape, perc, m0);

        // Step k = 1: Observe hypotheses from perception
        let (mut w_curr, mut m_curr) = self.reflexive_step(tape, w0, m0, b_rel0, w);
        let mut w_prev = w0;

        // Steps k = 2..K: Reflexive meta-hypotheses (workspace becomes its own perception)
        let steps = self.config.refl_steps.max(2);
        for _k in 1..steps {
            w_prev = w_curr;
            let self_rel_bias = tape.matmul_t(w_curr, w_curr);
            let self_rel_bias = tape.scale(self_rel_bias, inv_sqrt_d);
            let (w_next, m_next) = self.reflexive_step(tape, w_curr, m_curr, self_rel_bias, w);
            w_curr = w_next;
            m_curr = m_next;
        }

        let (causal_op, causal_seed) = self.synthesize_conclusion(tape, w_curr, m_curr, w);
        let (mold_logits, mold_probs) =
            self.project_mold_on_tape(tape, causal_op, causal_seed, m_curr, w, target_len);

        AbductionTrace {
            workspace_final: w_curr,
            workspace_prev: w_prev,
            memory_final: m_curr,
            causal_operator: causal_op,
            causal_seed,
            mold_logits,
            mold_probs,
        }
    }

    /// Inference-time reflexive abduction over an observed window `bytes` (len <= W_cap).
    /// Supports early fixed-point halting when reflexive meta-hypotheses stabilize.
    pub fn abduce_window(&self, bytes: &[u8], is_conjecture: bool) -> AbductiveConclusion {
        let perc = RelationalPerception::from_bytes(bytes, self.config.w_cap);
        let w = perc.width;
        let inv_sqrt_d = 1.0 / (self.config.d_model as f32).sqrt();

        let mut tape = Tape::new();
        let m0 = self.mem.init_memory(&mut tape, &self.params);
        let (w0, b_rel0) = self.encode_perception(&mut tape, &perc, m0);

        // Step k = 1: Hypothesis observation
        let (mut w_curr, mut m_curr) = self.reflexive_step(&mut tape, w0, m0, b_rel0, w);
        let mut executed_steps = 1usize;
        let mut delta = relative_frob_diff(tape.tensor(w_curr), tape.tensor(w0));

        // Steps k = 2..K: Reflexive meta-hypotheses on hypotheses
        let max_steps = self.config.refl_steps.max(2);
        for _k in 1..max_steps {
            let self_rel_bias = tape.matmul_t(w_curr, w_curr);
            let self_rel_bias = tape.scale(self_rel_bias, inv_sqrt_d);
            let (w_next, m_next) =
                self.reflexive_step(&mut tape, w_curr, m_curr, self_rel_bias, w);
            executed_steps += 1;
            delta = relative_frob_diff(tape.tensor(w_next), tape.tensor(w_curr));
            w_curr = w_next;
            m_curr = m_next;
            if delta < self.config.conv_eps {
                break;
            }
        }

        let (causal_op, causal_seed) = self.synthesize_conclusion(&mut tape, w_curr, m_curr, w);

        AbductiveConclusion {
            operator: tape.tensor(causal_op).clone(),
            seed: tape.tensor(causal_seed).clone(),
            memory_snapshot: tape.tensor(m_curr).clone(),
            active_width: w,
            reflexive_steps: executed_steps,
            convergence_delta: delta,
            is_conjecture,
        }
    }

    /// Projects a Mold from an existing Conclusion via referential lookup on its Matrix Memory
    /// and verifies whether the Mold regenerates the relational structure of `target_effect`.
    pub fn verify_conclusion(
        &self,
        conclusion: &AbductiveConclusion,
        target_effect: &[u8],
    ) -> MoldReport {
        let target_len = target_effect.len();
        assert!(target_len > 0, "Target effect must be non-empty");

        let mut tape = Tape::new();
        let c_node = tape.push_const(conclusion.operator.clone());
        let s_node = tape.push_const(conclusion.seed.clone());
        let m_node = tape.push_const(conclusion.memory_snapshot.clone());

        let (logits_id, probs_id) = self.project_mold_on_tape(
            &mut tape,
            c_node,
            s_node,
            m_node,
            conclusion.active_width,
            target_len,
        );

        let mold_logits = tape.tensor(logits_id).clone();
        let mold_probs = tape.tensor(probs_id).clone();
        let target_inc = RelationalPerception::incidence_only(target_effect);

        evaluate_mold(&mold_logits, &mold_probs, &target_inc, self.config.mold_threshold)
    }
}

/// Evaluates relational regeneration fidelity between a projected Mold and the ground-truth
/// equivalence incidence matrix R(E).
pub fn evaluate_mold(
    mold_logits: &Tensor,
    mold_probs: &Tensor,
    target_incidence: &Tensor,
    threshold: f32,
) -> MoldReport {
    let n = target_incidence.rows;
    assert_eq!((n, n), (mold_probs.rows, mold_probs.cols));

    let mut correct = 0usize;
    let mut total = 0usize;
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_count = 0usize;
    let mut bce_sum = 0.0f32;

    for i in 0..n {
        for j in 0..n {
            let z = mold_logits.get(i, j);
            let p = mold_probs.get(i, j);
            let t = target_incidence.get(i, j);

            let bce = z.max(0.0) - z * t + (1.0 + (-z.abs()).exp()).ln();
            bce_sum += bce;

            let pred_bin = p >= 0.5;
            let true_bin = t >= 0.5;
            if pred_bin == true_bin {
                correct += 1;
            }
            total += 1;

            if i != j {
                match (pred_bin, true_bin) {
                    (true, true) => tp += 1,
                    (true, false) => fp += 1,
                    (false, true) => fn_count += 1,
                    (false, false) => {}
                }
            }
        }
    }

    let relational_accuracy = (correct as f32) / (total.max(1) as f32);
    let denom_f1 = 2 * tp + fp + fn_count;
    let relational_f1 = if denom_f1 == 0 {
        // When there are zero off-diagonal equivalences (all distinct bytes), F1 is 1.0 iff fp == 0
        if fp == 0 { 1.0 } else { 0.0 }
    } else {
        (2 * tp) as f32 / (denom_f1 as f32)
    };
    let bce_loss = bce_sum / (total.max(1) as f32);

    let regenerates_effect =
        relational_accuracy >= threshold && relational_f1 >= (threshold * 0.90);

    MoldReport {
        mold_probs: mold_probs.clone(),
        mold_logits: mold_logits.clone(),
        relational_accuracy,
        relational_f1,
        bce_loss,
        regenerates_effect,
    }
}

fn push_param(params: &mut Vec<Param>, value: Tensor) -> usize {
    let idx = params.len();
    params.push(Param::new(value));
    idx
}

fn relative_frob_diff(a: &Tensor, b: &Tensor) -> f32 {
    let mut diff_sq = 0.0f32;
    let mut norm_sq = 0.0f32;
    for (&x, &y) in a.data.iter().zip(&b.data) {
        let d = x - y;
        diff_sq += d * d;
        norm_sq += y * y;
    }
    diff_sq.sqrt() / (norm_sq.sqrt() + 1e-8)
}

/// Reshapes a (w * w, 1) flat tensor into a (w, w) square matrix on the autograd tape.
fn reshape_flat_to_square(tape: &mut Tape, flat: NodeId, w: usize) -> NodeId {
    let mut cols_as_rows: Vec<NodeId> = Vec::with_capacity(w);
    for i in 0..w {
        let col_i = tape.slice_rows(flat, i * w, (i + 1) * w); // (w, 1)
        cols_as_rows.push(col_i);
    }
    let mut acc = cols_as_rows[0];
    for &col in &cols_as_rows[1..] {
        acc = tape.concat_cols(acc, col); // (w, k)
    }
    tape.transpose(acc) // (w, w)
}

/// Aggregates pairwise edge messages (w * w, D) weighted by attention matrix (w, w) -> (w, D).
fn aggregate_edge_messages(
    tape: &mut Tape,
    attn: NodeId,
    edge_msgs_flat: NodeId,
    w: usize,
    _d: usize,
) -> NodeId {
    let mut row_vecs: Vec<NodeId> = Vec::with_capacity(w);
    for i in 0..w {
        let a_i = tape.slice_rows(attn, i, i + 1); // (1, w)
        let e_i = tape.slice_rows(edge_msgs_flat, i * w, (i + 1) * w); // (w, D)
        let msg_i = tape.matmul(a_i, e_i); // (1, D)
        row_vecs.push(msg_i);
    }
    stack_row_vectors(tape, &row_vecs)
}

/// Stacks `L` row vectors of shape (1, D) into a single tensor of shape (L, D) on the tape.
fn stack_row_vectors(tape: &mut Tape, rows: &[NodeId]) -> NodeId {
    assert!(!rows.is_empty());
    let first_t = tape.transpose(rows[0]); // (D, 1)
    let mut acc = first_t;
    for &r in &rows[1..] {
        let r_t = tape.transpose(r); // (D, 1)
        acc = tape.concat_cols(acc, r_t); // (D, k)
    }
    tape.transpose(acc) // (L, D)
}

trait TapeScalarBiasExt {
    fn add_row_bias_2d(&mut self, mat: NodeId, scalar_1x1: NodeId, dim: usize) -> NodeId;
}

impl TapeScalarBiasExt for Tape {
    fn add_row_bias_2d(&mut self, mat: NodeId, scalar_1x1: NodeId, dim: usize) -> NodeId {
        let ones = self.push_const(Tensor::ones(1, dim));
        let bias_row = self.matmul(scalar_1x1, ones); // (1, dim)
        self.add_row_bias(mat, bias_row)
    }
}

/// Computes element-wise sigmoid on a standalone Tensor (utility for diagnostics).
pub fn tensor_sigmoid(t: &Tensor) -> Tensor {
    let data = t.data.iter().map(|&v| sigmoid(v)).collect();
    Tensor::from_vec(t.rows, t.cols, data)
}
