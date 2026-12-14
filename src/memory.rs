#![forbid(unsafe_code)]

use crate::autograd::{NodeId, Param, Tape};
use crate::tensor::{Rng, Tensor};

/// Number of content-free structural features per position (invariant under S_256).
pub const NODE_REL_DIM: usize = 8;

/// Number of content-free pairwise relational features per pair (i, j) (invariant under S_256).
pub const PAIR_REL_DIM: usize = 10;

/// Applies a random bijection pi in S_256 to a byte slice.
/// Used to verify and enforce strict content-free permutation equivariance.
pub fn permute_bytes(bytes: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut table: [u8; 256] = core::array::from_fn(|i| i as u8);
    rng.shuffle(&mut table);
    bytes.iter().map(|&b| table[b as usize]).collect()
}

/// Purely relational, content-free representation of a byte window of length `w <= w_cap`.
/// Strictly invariant under every value permutation pi in S_256.
#[derive(Clone, Debug)]
pub struct RelationalPerception {
    pub width: usize,
    /// Binary equivalence incidence matrix R_ij = 1[x_i == x_j] of shape (w, w).
    pub incidence: Tensor,
    /// Per-position relational features of shape (w, NODE_REL_DIM).
    pub node_features: Tensor,
    /// Pairwise relational features of shape (w * w, PAIR_REL_DIM).
    pub pair_features: Tensor,
}

impl RelationalPerception {
    /// Extracts the S_256-invariant relational graph from an observed byte slice.
    pub fn from_bytes(bytes: &[u8], w_cap: usize) -> Self {
        let w = bytes.len();
        assert!(w > 0, "Perception window must be non-empty");
        assert!(
            w <= w_cap,
            "Perception width ({w}) exceeds literal matrix memory capacity ({w_cap})"
        );

        let inv_w = 1.0 / (w as f32);
        let inv_cap = 1.0 / (w_cap as f32);

        // 1. Equivalence incidence matrix R_ij = I[x_i == x_j]
        let mut incidence = Tensor::zeros(w, w);
        for i in 0..w {
            for j in 0..w {
                if bytes[i] == bytes[j] {
                    incidence.set(i, j, 1.0);
                }
            }
        }

        // 2. First-appearance equivalence class ranks (0, 1, 2, ...), invariant under S_256
        let mut class_rank = vec![0usize; w];
        let mut seen_bytes: Vec<u8> = Vec::with_capacity(w);
        let mut is_first_occurrence = vec![false; w];
        for (i, &b) in bytes.iter().enumerate() {
            if let Some(rank) = seen_bytes.iter().position(|&s| s == b) {
                class_rank[i] = rank;
            } else {
                let rank = seen_bytes.len();
                seen_bytes.push(b);
                class_rank[i] = rank;
                is_first_occurrence[i] = true;
            }
        }

        // 3. Previous and next recurrence indices for each position
        let mut prev_same: Vec<Option<usize>> = vec![None; w];
        let mut next_same: Vec<Option<usize>> = vec![None; w];
        for i in 0..w {
            for j in (0..i).rev() {
                if bytes[j] == bytes[i] {
                    prev_same[i] = Some(j);
                    break;
                }
            }
            for j in (i + 1)..w {
                if bytes[j] == bytes[i] {
                    next_same[i] = Some(j);
                    break;
                }
            }
        }

        // 4. Per-position structural features (w, NODE_REL_DIM)
        let mut node_features = Tensor::zeros(w, NODE_REL_DIM);
        for i in 0..w {
            let mut multiplicity = 0.0f32;
            for j in 0..w {
                multiplicity += incidence.get(i, j);
            }
            let prev_dist = prev_same[i].map(|p| (i - p) as f32 * inv_w).unwrap_or(0.0);
            let next_dist = next_same[i].map(|n| (n - i) as f32 * inv_w).unwrap_or(0.0);
            let immediate_repeat = if i > 0 && bytes[i] == bytes[i - 1] {
                1.0
            } else {
                0.0
            };
            let stride2_repeat = if i > 1 && bytes[i] == bytes[i - 2] {
                1.0
            } else {
                0.0
            };

            let row = node_features.row_mut(i);
            row[0] = (i as f32) * inv_cap;
            row[1] = multiplicity * inv_w;
            row[2] = (class_rank[i] as f32) * inv_w;
            row[3] = if is_first_occurrence[i] { 1.0 } else { 0.0 };
            row[4] = prev_dist;
            row[5] = next_dist;
            row[6] = immediate_repeat;
            row[7] = stride2_repeat;
        }

        // 5. Pairwise relational features (w * w, PAIR_REL_DIM)
        let mut pair_features = Tensor::zeros(w * w, PAIR_REL_DIM);
        for i in 0..w {
            for j in 0..w {
                let r_ij = incidence.get(i, j);
                let is_next_rec = if next_same[i] == Some(j) { 1.0 } else { 0.0 };
                let is_prev_rec = if prev_same[i] == Some(j) { 1.0 } else { 0.0 };
                let pred_eq = if i > 0 && j > 0 && bytes[i - 1] == bytes[j - 1] {
                    1.0
                } else {
                    0.0
                };
                let succ_eq = if i + 1 < w && j + 1 < w && bytes[i + 1] == bytes[j + 1] {
                    1.0
                } else {
                    0.0
                };
                let causal_dir = if j < i { 1.0 } else { 0.0 };
                let causal_adj = if j + 1 == i { 1.0 } else { 0.0 };
                let delta = (j as f32) - (i as f32);
                let rel_offset = delta * inv_cap;
                let phase = delta * (std::f32::consts::PI * 0.25);

                let row = pair_features.row_mut(i * w + j);
                row[0] = r_ij;
                row[1] = is_next_rec;
                row[2] = is_prev_rec;
                row[3] = pred_eq;
                row[4] = succ_eq;
                row[5] = causal_dir;
                row[6] = causal_adj;
                row[7] = rel_offset;
                row[8] = phase.sin();
                row[9] = phase.cos();
            }
        }

        Self {
            width: w,
            incidence,
            node_features,
            pair_features,
        }
    }

    /// Computes only the ground-truth incidence matrix R(E) of shape (L, L) for an effect slice
    /// of arbitrary length L (used when verifying a Mold against an expanded effect).
    pub fn incidence_only(bytes: &[u8]) -> Tensor {
        let n = bytes.len();
        let mut inc = Tensor::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                if bytes[i] == bytes[j] {
                    inc.set(i, j, 1.0);
                }
            }
        }
        inc
    }
}

/// Parameter indices for the online Matrix Memory M in R^{W_cap x D}.
#[derive(Clone, Copy, Debug)]
pub struct MemoryParams {
    /// Initial orthogonal substrate M_0 of shape (w_cap, d_model).
    pub m0: usize,
    /// Key projection W_k of shape (d_model, d_model).
    pub w_key: usize,
    /// Value projection W_v of shape (d_model, d_model).
    pub w_val: usize,
    /// Value bias b_v of shape (1, d_model).
    pub b_val: usize,
    /// Write gate projection W_g of shape (d_model, d_model).
    pub w_gate: usize,
    /// Write gate bias b_g of shape (1, d_model).
    pub b_gate: usize,
}

impl MemoryParams {
    pub fn register(params: &mut Vec<Param>, w_cap: usize, d_model: usize, rng: &mut Rng) -> Self {
        let scale = (1.0 / (d_model as f32)).sqrt();

        let m0 = params.len();
        params.push(Param::new(Tensor::orthogonal(w_cap, d_model, 0.5, rng)));

        let w_key = params.len();
        params.push(Param::new(Tensor::orthogonal(d_model, d_model, scale, rng)));

        let w_val = params.len();
        params.push(Param::new(Tensor::orthogonal(d_model, d_model, scale, rng)));

        let b_val = params.len();
        params.push(Param::new(Tensor::zeros(1, d_model)));

        let w_gate = params.len();
        params.push(Param::new(Tensor::randn(d_model, d_model, scale * 0.5, rng)));

        let b_gate = params.len();
        // Initialize gate bias slightly negative so memory updates smoothly without overwriting substrate
        params.push(Param::new(Tensor::from_vec(
            1,
            d_model,
            vec![-0.5; d_model],
        )));

        Self {
            m0,
            w_key,
            w_val,
            b_val,
            w_gate,
            b_gate,
        }
    }

    /// Initializes the matrix memory M in R^{W_cap x D} on the computation tape.
    pub fn init_memory(&self, tape: &mut Tape, params: &[Param]) -> NodeId {
        tape.push_param(self.m0, &params[self.m0])
    }

    /// Reads the active prefix M[0..w, :] of shape (w, d_model).
    /// Literally enforces the capacity bound w <= w_cap.
    pub fn read_active(
        &self,
        tape: &mut Tape,
        m_node: NodeId,
        w: usize,
        w_cap: usize,
    ) -> NodeId {
        assert!(
            w > 0 && w <= w_cap,
            "Active window ({w}) must satisfy 1 <= w <= w_cap ({w_cap})"
        );
        tape.slice_rows(m_node, 0, w)
    }

    /// Performs a differentiable online associative matrix memory update M -> M' in R^{W_cap x D}
    /// driven by the workspace state W in R^{w x D}.
    pub fn update_online(
        &self,
        tape: &mut Tape,
        params: &[Param],
        m_node: NodeId,
        workspace: NodeId,
        w: usize,
        w_cap: usize,
        d_model: usize,
    ) -> NodeId {
        let m_active = self.read_active(tape, m_node, w, w_cap);

        let wk = tape.push_param(self.w_key, &params[self.w_key]);
        let wv = tape.push_param(self.w_val, &params[self.w_val]);
        let bv = tape.push_param(self.b_val, &params[self.b_val]);
        let wg = tape.push_param(self.w_gate, &params[self.w_gate]);
        let bg = tape.push_param(self.b_gate, &params[self.b_gate]);

        // Keys K (w, D), Values V (w, D), Write gates Beta (w, D)
        let k = tape.matmul(workspace, wk);
        let v_lin = tape.matmul(workspace, wv);
        let v_biased = tape.add_row_bias(v_lin, bv);
        let v = tape.tanh(v_biased);

        let g_lin = tape.matmul(workspace, wg);
        let g_biased = tape.add_row_bias(g_lin, bg);
        let beta = tape.sigmoid(g_biased);

        // Content-addressed associative slot binding: A = softmax(K * M_active^T / sqrt(D))
        let inv_sqrt_d = 1.0 / (d_model as f32).sqrt();
        let scores = tape.matmul_t(k, m_active);
        let scaled_scores = tape.scale(scores, inv_sqrt_d);
        let attn = tape.row_softmax(scaled_scores);
        let bound_values = tape.matmul(attn, v);

        // Gated delta-rule interpolation: M_active' = (1 - beta) * M_active + beta * bound_values
        let ones = tape.push_const(Tensor::ones(w, d_model));
        let keep_gate = tape.sub(ones, beta);
        let kept = tape.mul(keep_gate, m_active);
        let written = tape.mul(beta, bound_values);
        let m_active_next = tape.add(kept, written);

        if w == w_cap {
            m_active_next
        } else {
            // Reassemble (w_cap, D) via transpose -> concat_cols -> transpose
            let m_tail = tape.slice_rows(m_node, w, w_cap);
            let head_t = tape.transpose(m_active_next);
            let tail_t = tape.transpose(m_tail);
            let full_t = tape.concat_cols(head_t, tail_t);
            tape.transpose(full_t)
        }
    }
}
