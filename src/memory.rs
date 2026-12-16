#![forbid(unsafe_code)]
use crate::autograd::{NodeId, Param, Tape};
use crate::tensor::{Rng, Tensor, sigmoid};

pub const NODE_REL_DIM: usize = 10;
pub const PAIR_REL_DIM: usize = 12;

pub fn permute_bytes(bytes: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut table: [u8; 256] = core::array::from_fn(|i| i as u8);
    rng.shuffle(&mut table);
    bytes.iter().map(|&b| table[b as usize]).collect()
}

#[derive(Clone, Debug)]
pub struct RelationalPerception {
    pub width: usize,
    pub positions: Vec<usize>,
    pub total_span: usize,
    pub incidence: Tensor,
    pub node_features: Tensor,
    pub pair_features: Tensor,
}

impl RelationalPerception {
    pub fn from_bytes(bytes: &[u8], w_cap: usize) -> Self {
        let positions: Vec<usize> = (0..bytes.len()).collect();
        Self::from_indexed_bytes(bytes, &positions, bytes.len(), w_cap)
    }

    pub fn from_indexed_bytes(
        bytes: &[u8],
        positions: &[usize],
        total_span: usize,
        w_cap: usize,
    ) -> Self {
        let w = bytes.len();
        assert!(w > 0, "Perception window must be non-empty");
        assert_eq!(
            w,
            positions.len(),
            "Byte slice length ({w}) must match positions length ({})",
            positions.len()
        );
        assert!(
            w <= w_cap,
            "Perception width ({w}) exceeds literal matrix memory capacity ({w_cap})"
        );
        for k in 1..w {
            assert!(
                positions[k] > positions[k - 1],
                "Temporal coordinates must be strictly increasing"
            );
        }
        let span = total_span.max(positions[w - 1] + 1).max(w);
        assert!(
            positions[w - 1] < span,
            "Last coordinate ({}) must lie within total_span ({span})",
            positions[w - 1]
        );

        let inv_w = 1.0 / (w as f32);
        let inv_span = 1.0 / (span as f32);
        let pos_scale = 1.0 / (w_cap.max(span).max(1) as f32);

        let mut incidence = Tensor::zeros(w, w);
        for i in 0..w {
            for j in 0..w {
                if bytes[i] == bytes[j] {
                    incidence.set(i, j, 1.0);
                }
            }
        }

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

        let mut prev_same: Vec<Option<usize>> = vec![None; w];
        let mut next_same: Vec<Option<usize>> = vec![None; w];
        let mut prev_ctx2: Vec<Option<usize>> = vec![None; w];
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
            if i >= 1 && positions[i] == positions[i - 1] + 1 {
                for j in (1..i).rev() {
                    if positions[j] == positions[j - 1] + 1
                        && bytes[j] == bytes[i]
                        && bytes[j - 1] == bytes[i - 1]
                    {
                        prev_ctx2[i] = Some(j);
                        break;
                    }
                }
            }
        }

        let mut node_features = Tensor::zeros(w, NODE_REL_DIM);
        let mut current_run = 0usize;
        for i in 0..w {
            let t_i = positions[i];
            if i > 0 && t_i == positions[i - 1] + 1 && bytes[i] == bytes[i - 1] {
                current_run += 1;
            } else {
                current_run = 1;
            }

            let mut multiplicity = 0.0f32;
            for j in 0..w {
                multiplicity += incidence.get(i, j);
            }

            let prev_dist = prev_same[i]
                .map(|p| (t_i - positions[p]) as f32 * inv_span)
                .unwrap_or(0.0);
            let next_dist = next_same[i]
                .map(|nxt| (positions[nxt] - t_i) as f32 * inv_span)
                .unwrap_or(0.0);
            let ctx2_dist = prev_ctx2[i]
                .map(|p| (t_i - positions[p]) as f32 * inv_span)
                .unwrap_or(0.0);

            let mut stride2_repeat = 0.0f32;
            for p in (0..i).rev() {
                let dt = t_i - positions[p];
                if dt == 2 {
                    if bytes[i] == bytes[p] {
                        stride2_repeat = 1.0;
                    }
                    break;
                } else if dt > 2 {
                    break;
                }
            }

            let prev_pair_eq = if i >= 2
                && t_i == positions[i - 1] + 1
                && positions[i - 1] == positions[i - 2] + 1
                && bytes[i - 1] == bytes[i - 2]
            {
                1.0
            } else {
                0.0
            };

            let row = node_features.row_mut(i);
            row[0] = (t_i as f32) * pos_scale;
            row[1] = multiplicity * inv_w;
            row[2] = (class_rank[i] as f32) * inv_w;
            row[3] = if is_first_occurrence[i] { 1.0 } else { 0.0 };
            row[4] = prev_dist;
            row[5] = next_dist;
            row[6] = (current_run as f32) * inv_w;
            row[7] = stride2_repeat;
            row[8] = ctx2_dist;
            row[9] = prev_pair_eq;
        }

        let mut pair_features = Tensor::zeros(w * w, PAIR_REL_DIM);
        for i in 0..w {
            let t_i = positions[i];
            let has_pred1_i = i > 0 && positions[i - 1] + 1 == t_i;
            let has_succ1_i = i + 1 < w && positions[i + 1] == t_i + 1;
            let has_pred2_i = i > 1 && positions[i - 2] + 2 == t_i;
            let has_succ2_i = i + 2 < w && positions[i + 2] == t_i + 2;

            for j in 0..w {
                let t_j = positions[j];
                let r_ij = incidence.get(i, j);
                let is_next_rec = if next_same[i] == Some(j) { 1.0 } else { 0.0 };
                let is_prev_rec = if prev_same[i] == Some(j) { 1.0 } else { 0.0 };

                let pred_eq = if has_pred1_i
                    && j > 0
                    && positions[j - 1] + 1 == t_j
                    && bytes[i - 1] == bytes[j - 1]
                {
                    1.0
                } else {
                    0.0
                };
                let succ_eq = if has_succ1_i
                    && j + 1 < w
                    && positions[j + 1] == t_j + 1
                    && bytes[i + 1] == bytes[j + 1]
                {
                    1.0
                } else {
                    0.0
                };
                let pred2_eq = if has_pred2_i
                    && j > 1
                    && positions[j - 2] + 2 == t_j
                    && bytes[i - 2] == bytes[j - 2]
                {
                    1.0
                } else {
                    0.0
                };
                let succ2_eq = if has_succ2_i
                    && j + 2 < w
                    && positions[j + 2] == t_j + 2
                    && bytes[i + 2] == bytes[j + 2]
                {
                    1.0
                } else {
                    0.0
                };

                let causal_dir = if t_j < t_i { 1.0 } else { 0.0 };
                let causal_adj = if t_j + 1 == t_i { 1.0 } else { 0.0 };
                let delta = (t_j as f32) - (t_i as f32);
                let anti_diag = ((t_i + t_j) as f32) * inv_span;

                let row = pair_features.row_mut(i * w + j);
                row[0] = r_ij;
                row[1] = is_next_rec;
                row[2] = is_prev_rec;
                row[3] = pred_eq;
                row[4] = succ_eq;
                row[5] = causal_dir;
                row[6] = causal_adj;
                row[7] = delta * pos_scale;
                row[8] = anti_diag;
                row[9] = delta * inv_span;
                row[10] = pred2_eq;
                row[11] = succ2_eq;
            }
        }

        Self {
            width: w,
            positions: positions.to_vec(),
            total_span: span,
            incidence,
            node_features,
            pair_features,
        }
    }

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

#[derive(Clone, Debug)]
pub struct DynamicMatrixMemory {
    pub matrix: Tensor,
    pub literal_capacity: usize,
    pub effective_rank: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryParams {
    pub m0: usize,
    pub w_key: usize,
    pub w_val: usize,
    pub b_val: usize,
    pub w_gate: usize,
    pub b_gate: usize,
    pub w_cap_gate: usize,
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

    pub fn spawn_dynamic(&self, params: &[Param]) -> DynamicMatrixMemory {
        let m = params[self.m0].value.clone();
        self.wrap_with_capacity(params, m)
    }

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

    pub fn read_active(&self, tape: &mut Tape, m_node: NodeId, w: usize) -> NodeId {
        let m_rows = tape.tensor(m_node).rows;
        assert!(
            w > 0 && w <= m_rows,
            "Active window ({w}) must satisfy 1 <= w <= memory rows ({m_rows})"
        );
        tape.slice_rows(m_node, 0, w)
    }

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

        let inv_sqrt_d = 1.0 / (d_model as f32).sqrt();
        let slot_scores = tape.matmul_t(m_active, k);
        let scaled_scores = tape.scale(slot_scores, 4.0 * inv_sqrt_d);
        let slot_attn = tape.row_softmax(scaled_scores);
        let slot_updates = tape.matmul(slot_attn, v);

        let ones = tape.push_const(Tensor::ones(w, d_model));
        let keep_gate = tape.sub(ones, beta);
        let kept = tape.mul(keep_gate, m_active);
        let written = tape.mul(beta, slot_updates);
        let m_cand = tape.add(kept, written);

        let m_orth_local = if w > 1 {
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

        let (m_orth, opt_tail) = if m_rows > w {
            let m_tail = tape.slice_rows(m_node, w, m_rows);
            let cross_gram = tape.matmul_t(m_orth_local, m_tail);
            let tail_repulsion = tape.matmul(cross_gram, m_tail);
            let scaled_tail_rep = tape.scale(tail_repulsion, 0.50 / (m_rows as f32));
            (tape.sub(m_orth_local, scaled_tail_rep), Some(m_tail))
        } else {
            (m_orth_local, None)
        };

        let unit_gamma = tape.push_const(Tensor::from_vec(1, d_model, vec![inv_sqrt_d; d_model]));
        let m_active_next = tape.rms_norm(m_orth, unit_gamma, 1e-6);

        match opt_tail {
            None => m_active_next,
            Some(m_tail) => {
                let head_t = tape.transpose(m_active_next);
                let tail_t = tape.transpose(m_tail);
                let full_t = tape.concat_cols(head_t, tail_t);
                tape.transpose(full_t)
            }
        }
    }
}