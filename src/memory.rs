#![forbid(unsafe_code)]

use crate::autograd::{NodeId, Param, Tape};
use crate::tensor::{Rng, Tensor, sigmoid};

/// Number of content-free structural features per position (strictly invariant under S_256).
pub const NODE_REL_DIM: usize = 8;
/// Number of content-free pairwise relational features per pair (i, j) (strictly invariant under S_256).
pub const PAIR_REL_DIM: usize = 10;

/// Applies a random bijection pi in S_256 to a byte slice.
/// Used to verify and enforce strict content-free permutation invariance.
pub fn permute_bytes(bytes: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut table: [u8; 256] = core::array::from_fn(|i| i as u8);
    rng.shuffle(&mut table);
    bytes.iter().map(|&b| table[b as usize]).collect()
}

/// Purely relational, content-free representation of a byte window of length `w <= W_cap(M)`.
/// Strictly invariant under every value permutation pi in S_256: no byte identity ever enters
/// any tensor; every coordinate is a pure function of the equality partition `bytes[i] == bytes[j]`.
#[derive(Clone, Debug)]
pub struct RelationalPerception {
    pub width: usize,
    /// Binary equivalence incidence matrix R_ij = I[x_i == x_j] of shape (w, w).
    pub incidence: Tensor,
    /// Per-position relational features of shape (w, NODE_REL_DIM).
    pub node_features: Tensor,
    /// Pairwise relational features of shape (w * w, PAIR_REL_DIM).
    pub pair_features: Tensor,
}

impl RelationalPerception {
    /// Extracts the S_256-invariant relational graph from an observed byte slice
    /// normalized by the current literal matrix memory capacity `w_cap`.
    pub fn from_bytes(bytes: &[u8], w_cap: usize) -> Self {
        let w = bytes.len();
        assert!(w > 0, "Perception window must be non-empty");
        assert!(
            w <= w_cap,
            "Perception width ({w}) exceeds literal matrix memory capacity ({w_cap})"
        );
        let inv_w = 1.0 / (w as f32);
        let inv_cap = 1.0 / (w_cap.max(1) as f32);

        // 1. Equivalence incidence matrix R_ij = I[x_i == x_j]
        let mut incidence = Tensor::zeros(w, w);
        for i in 0..w {
            for j in 0..w {
                if bytes[i] == bytes[j] {
                    incidence.set(i, j, 1.0);
                }
            }
        }

        // 2. First-appearance equivalence class ranks (0, 1, 2, ...), strictly invariant under S_256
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
        let mut current_run = 0usize;
        for i in 0..w {
            if i > 0 && bytes[i] == bytes[i - 1] {
                current_run += 1;
            } else {
                current_run = 1;
            }
            let mut multiplicity = 0.0f32;
            for j in 0..w {
                multiplicity += incidence.get(i, j);
            }
            let prev_dist = prev_same[i].map(|p| (i - p) as f32 * inv_w).unwrap_or(0.0);
            let next_dist = next_same[i].map(|n| (n - i) as f32 * inv_w).unwrap_or(0.0);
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
            row[6] = (current_run as f32) * inv_w;
            row[7] = stride2_repeat;
        }

        // 5. Pairwise relational & geometric features (w * w, PAIR_REL_DIM)
        // Includes both shift-equivariant offset (j - i) and reflection-equivariant sum (i + j)
        // without injecting hardcoded harmonic frequencies.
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
                let anti_diag = ((i + j) as f32) * inv_w;

                let row = pair_features.row_mut(i * w + j);
                row[0] = r_ij;
                row[1] = is_next_rec;
                row[2] = is_prev_rec;
                row[3] = pred_eq;
                row[4] = succ_eq;
                row[5] = causal_dir;
                row[6] = causal_adj;
                row[7] = delta * inv_cap;
                row[8] = anti_diag;
                row[9] = delta * inv_w;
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

/// Live dynamic state of the Online Matrix Memory M in R^{R(t) x D}.
///
/// The literal single-shot perception capacity W_cap(M) is computed directly from the
/// incoherent frame slot count r_eff(M) modulated by its neural capacity readout gate,
/// scaling dynamically up to `max_mem_rows` without being artificially capped at `d_model`.
#[derive(Clone, Debug)]
pub struct DynamicMatrixMemory {
    /// Current matrix substrate M in R^{R x D}, where R grows dynamically as novel roles appear.
    pub matrix: Tensor,
    /// Calculated literal perception capacity W_cap(M) in [min(2, R), R].
    pub literal_capacity: usize,
    /// Continuous effective incoherent slot count r_eff(M) in [1.0, R].
    pub effective_rank: f32,
}

/// Parameter indices for the dynamic online Matrix Memory M in R^{R(t) x D}.
#[derive(Clone, Copy, Debug)]
pub struct MemoryParams {
    /// Initial orthonormal substrate M_0 of shape (init_rows, d_model).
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
    /// Neural capacity readout vector W_cap of shape (d_model, 1).
    pub w_cap_gate: usize,
    /// Neural capacity readout bias b_cap of shape (1, 1).
    pub b_cap_gate: usize,
}

impl MemoryParams {
    pub fn register(
        params: &mut Vec<Param>,
        init_rows: usize,
        d_model: usize,
        rng: &mut Rng,
    ) -> Self {
        let scale = (1.0 / (d_model as f32)).sqrt();
        let m0 = params.len();
        params.push(Param::new(Tensor::orthogonal(init_rows, d_model, 1.0, rng)));
        let w_key = params.len();
        params.push(Param::new(Tensor::orthogonal(d_model, d_model, scale, rng)));
        let w_val = params.len();
        params.push(Param::new(Tensor::orthogonal(d_model, d_model, scale, rng)));
        let b_val = params.len();
        params.push(Param::new(Tensor::zeros(1, d_model)));
        let w_gate = params.len();
        params.push(Param::new(Tensor::randn(d_model, d_model, scale * 0.4, rng)));
        let b_gate = params.len();
        params.push(Param::new(Tensor::from_vec(
            1,
            d_model,
            vec![-1.75; d_model],
        )));
        let w_cap_gate = params.len();
        params.push(Param::new(Tensor::randn(d_model, 1, scale * 0.2, rng)));
        let b_cap_gate = params.len();
        params.push(Param::new(Tensor::from_vec(1, 1, vec![3.0])));
        Self {
            m0,
            w_key,
            w_val,
            b_val,
            w_gate,
            b_gate,
            w_cap_gate,
            b_cap_gate,
        }
    }

    /// Instantiates the initial dynamic matrix memory from the learned substrate M_0.
    pub fn spawn_dynamic(&self, params: &[Param]) -> DynamicMatrixMemory {
        let m = params[self.m0].value.clone();
        self.wrap_with_capacity(params, m)
    }

    /// Calculates the literal single-shot perception capacity W_cap(M) directly from M
    /// via Welch-excess frame incoherence:
    ///   welch_floor = 1 / D
    ///   redundancy(M) = (1 / R) * sum_{i != j} max(0, cos^2(M_i, M_j) - welch_floor)
    ///   r_eff(M) = R / (1 + redundancy(M))
    ///   mod_factor(M) = 0.5 + 0.5 * sigmoid(mean_row(M) * W_cap + b_cap) in [0.5, 1.0]
    ///   W_cap(M) = clamp(round(r_eff(M) * mod_factor(M)), min(2, R), R)
    ///
    /// Properties:
    /// - Equals R exactly when rows are orthonormal (R <= D).
    /// - Scales all the way up to `max_mem_rows` (e.g. 128 > D) when rows form a spread spherical frame.
    /// - Drops toward 1.0 if rows collapse into colinear duplicates.
    pub fn calculate_capacity(&self, params: &[Param], m: &Tensor) -> (usize, f32) {
        let r = m.rows;
        let d = m.cols;
        if r == 0 {
            return (0, 0.0);
        }
        let gram = m.matmul_t(m);
        let welch_floor = 1.0 / (d.max(1) as f32);
        let mut excess_coherence = 0.0f32;
        for i in 0..r {
            let ni = gram.get(i, i).max(1e-8);
            for j in 0..r {
                if i == j {
                    continue;
                }
                let nj = gram.get(j, j).max(1e-8);
                let g_ij = gram.get(i, j);
                let cos_sq = (g_ij * g_ij) / (ni * nj);
                if cos_sq > welch_floor {
                    excess_coherence += cos_sq - welch_floor;
                }
            }
        }
        let redundancy = excess_coherence / (r as f32);
        let effective_rank = (r as f32) / (1.0 + redundancy);

        let w_cg = &params[self.w_cap_gate].value;
        let b_cg = params[self.b_cap_gate].value.get(0, 0);
        let mut mean_row = vec![0.0f32; d];
        let inv_r = 1.0 / (r as f32);
        for row_idx in 0..r {
            let row = m.row(row_idx);
            for c in 0..d {
                mean_row[c] += row[c] * inv_r;
            }
        }
        let mut gate_logit = b_cg;
        for c in 0..d {
            gate_logit += mean_row[c] * w_cg.get(c, 0);
        }
        let mod_factor = 0.5 + 0.5 * sigmoid(gate_logit);
        let raw_cap = (effective_rank * mod_factor).round() as usize;
        let min_cap = 2.min(r);
        let literal_cap = raw_cap.clamp(min_cap, r);
        (literal_cap, effective_rank)
    }

    pub fn wrap_with_capacity(&self, params: &[Param], m: Tensor) -> DynamicMatrixMemory {
        let (literal_capacity, effective_rank) = self.calculate_capacity(params, &m);
        DynamicMatrixMemory {
            matrix: m,
            literal_capacity,
            effective_rank,
        }
    }

    /// Dynamically allocates new unit-norm slots in M when workspace vectors exhibit
    /// structural novelty relative to existing slots (up to `max_rows`, even when `max_rows > D`):
    /// - For `M.rows < D`: extracts exact orthogonal residual via two-pass Modified Gram-Schmidt.
    /// - For `D <= M.rows < max_rows`: checks spherical frame coherence `max_r |<M_r, u>| < 1 - novelty_threshold`
    ///   and performs two-step angular repulsion from existing slots before L2 normalization.
    pub fn grow_on_novelty(
        &self,
        params: &[Param],
        mem: &DynamicMatrixMemory,
        workspace: &Tensor,
        max_rows: usize,
        novelty_threshold: f32,
    ) -> DynamicMatrixMemory {
        let mut m = mem.matrix.clone();
        let d = m.cols;
        if m.rows >= max_rows || d == 0 {
            return self.wrap_with_capacity(params, m);
        }

        for w_idx in 0..workspace.rows {
            if m.rows >= max_rows {
                break;
            }
            let cand = workspace.row(w_idx);
            let cand_norm: f32 = cand.iter().map(|v| v * v).sum::<f32>().sqrt();
            if cand_norm < 1e-6 {
                continue;
            }

            if m.rows < d {
                // Orthogonal subspace regime (R < D)
                let mut residual: Vec<f32> = cand.to_vec();
                for _pass in 0..2 {
                    for r in 0..m.rows {
                        let basis = m.row(r);
                        let b_norm_sq: f32 = basis.iter().map(|v| v * v).sum();
                        if b_norm_sq < 1e-8 {
                            continue;
                        }
                        let dot: f32 = residual.iter().zip(basis.iter()).map(|(a, b)| a * b).sum();
                        let coeff = dot / b_norm_sq;
                        for c in 0..d {
                            residual[c] -= coeff * basis[c];
                        }
                    }
                }
                let res_norm: f32 = residual.iter().map(|v| v * v).sum::<f32>().sqrt();
                if res_norm / cand_norm > novelty_threshold {
                    let scale = 1.0 / res_norm;
                    for v in &mut residual {
                        *v *= scale;
                    }
                    let new_rows = m.rows + 1;
                    let mut next_data = Vec::with_capacity(new_rows * d);
                    next_data.extend_from_slice(&m.data);
                    next_data.extend_from_slice(&residual);
                    m = Tensor::from_vec(new_rows, d, next_data);
                }
            } else {
                // Spherical frame regime (D <= R < max_rows)
                let inv_cand = 1.0 / cand_norm;
                let mut unit_cand: Vec<f32> = cand.iter().map(|&v| v * inv_cand).collect();
                let mut max_abs_cos = 0.0f32;
                for r in 0..m.rows {
                    let basis = m.row(r);
                    let dot: f32 = unit_cand.iter().zip(basis.iter()).map(|(a, b)| a * b).sum();
                    max_abs_cos = max_abs_cos.max(dot.abs());
                }
                let max_allowed_cos = (1.0 - novelty_threshold).max(1.0 / (d as f32).sqrt());
                if max_abs_cos < max_allowed_cos {
                    // Two-step Welch frame repulsion to minimize cross-slot coherence
                    let step = 0.25 / (m.rows as f32);
                    for _pass in 0..2 {
                        let mut grad = vec![0.0f32; d];
                        for r in 0..m.rows {
                            let basis = m.row(r);
                            let dot: f32 =
                                unit_cand.iter().zip(basis.iter()).map(|(a, b)| a * b).sum();
                            for c in 0..d {
                                grad[c] += dot * basis[c];
                            }
                        }
                        for c in 0..d {
                            unit_cand[c] -= step * grad[c];
                        }
                        let norm = unit_cand
                            .iter()
                            .map(|v| v * v)
                            .sum::<f32>()
                            .sqrt()
                            .max(1e-8);
                        for v in &mut unit_cand {
                            *v /= norm;
                        }
                    }
                    let new_rows = m.rows + 1;
                    let mut next_data = Vec::with_capacity(new_rows * d);
                    next_data.extend_from_slice(&m.data);
                    next_data.extend_from_slice(&unit_cand);
                    m = Tensor::from_vec(new_rows, d, next_data);
                }
            }
        }

        self.wrap_with_capacity(params, m)
    }

    /// Reads the active prefix M[0..w, :] of shape (w, d_model), enforcing w <= M.rows.
    pub fn read_active(&self, tape: &mut Tape, m_node: NodeId, w: usize) -> NodeId {
        let m_rows = tape.tensor(m_node).rows;
        assert!(
            w > 0 && w <= m_rows,
            "Active window ({w}) must satisfy 1 <= w <= memory rows ({m_rows})"
        );
        tape.slice_rows(m_node, 0, w)
    }

    /// Differentiable slot-addressed online associative matrix memory update M -> M' in R^{R x D}
    /// with sharp slot routing (temperature 4.0 / sqrt(D)), Stiefel orthogonal repulsion, and
    /// exact unit-L2 row normalization so distinct positions never collapse slots into colinearity.
    pub fn update_online(
        &self,
        tape: &mut Tape,
        params: &[Param],
        m_node: NodeId,
        workspace: NodeId,
        w: usize,
        d_model: usize,
    ) -> NodeId {
        let m_rows = tape.tensor(m_node).rows;
        let m_active = self.read_active(tape, m_node, w);

        let wk = tape.push_param(self.w_key, &params[self.w_key]);
        let wv = tape.push_param(self.w_val, &params[self.w_val]);
        let bv = tape.push_param(self.b_val, &params[self.b_val]);
        let wg = tape.push_param(self.w_gate, &params[self.w_gate]);
        let bg = tape.push_param(self.b_gate, &params[self.b_gate]);

        let k = tape.matmul(workspace, wk);
        let v_lin = tape.matmul(workspace, wv);
        let v_biased = tape.add_row_bias(v_lin, bv);
        let v = tape.tanh(v_biased);

        let g_lin = tape.matmul(workspace, wg);
        let g_biased = tape.add_row_bias(g_lin, bg);
        let beta = tape.sigmoid(g_biased);

        // Temperature-sharpened slot addressing to prevent cross-slot smearing on acyclic inputs
        let inv_sqrt_d = 1.0 / (d_model as f32).sqrt();
        let slot_scores = tape.matmul_t(m_active, k);
        let scaled_scores = tape.scale(slot_scores, 4.0 * inv_sqrt_d);
        let slot_attn = tape.row_softmax(scaled_scores);
        let slot_updates = tape.matmul(slot_attn, v);

        // Gated delta-rule interpolation
        let ones = tape.push_const(Tensor::ones(w, d_model));
        let keep_gate = tape.sub(ones, beta);
        let kept = tape.mul(keep_gate, m_active);
        let written = tape.mul(beta, slot_updates);
        let m_cand = tape.add(kept, written);

        // Stiefel orthogonal attraction toward unit Gram matrix I_w
        let m_orth = if w > 1 {
            let mut eye_data = vec![0.0f32; w * w];
            for i in 0..w {
                eye_data[i * w + i] = 1.0;
            }
            let target_gram = tape.push_const(Tensor::from_vec(w, w, eye_data));
            let gram = tape.matmul_t(m_cand, m_cand);
            let overlap = tape.sub(gram, target_gram);
            let repulsion = tape.matmul(overlap, m_cand);
            let scaled_rep = tape.scale(repulsion, 0.50 / (w as f32));
            tape.sub(m_cand, scaled_rep)
        } else {
            m_cand
        };

        // Exact unit-L2 row normalization: rms_norm(x, 1 / sqrt(D)) == x / ||x||_2
        let unit_gamma = tape.push_const(Tensor::from_vec(1, d_model, vec![inv_sqrt_d; d_model]));
        let m_active_next = tape.rms_norm(m_orth, unit_gamma, 1e-6);

        if w == m_rows {
            m_active_next
        } else {
            let m_tail = tape.slice_rows(m_node, w, m_rows);
            let head_t = tape.transpose(m_active_next);
            let tail_t = tape.transpose(m_tail);
            let full_t = tape.concat_cols(head_t, tail_t);
            tape.transpose(full_t)
        }
    }
}
