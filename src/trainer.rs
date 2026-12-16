#![forbid(unsafe_code)]
use crate::abductor::{AbductiveConclusion, ModelConfig, MoldReport, PhisharpModel};
use crate::autograd::{NodeId, Param, Tape};
use crate::engine::select_witness_positions;
use crate::memory::{RelationalPerception, permute_bytes};
use crate::tensor::{Rng, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub episodes_per_epoch: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub max_horizon: usize,
    pub min_horizon: usize,
    pub seed: u64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 24,
            episodes_per_epoch: 32,
            lr: 2.2e-3,
            min_lr: 2.0e-4,
            weight_decay: 1e-4,
            grad_clip_norm: 1.5,
            max_horizon: 64,
            min_horizon: 8,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub lr: f32,
    pub mean_loss: f32,
    pub mean_mold_acc: f32,
    pub mean_mold_f1: f32,
    pub long_horizon_f1: f32,
    pub memory_rows: usize,
    pub literal_capacity: usize,
}

#[derive(Clone, Debug)]
struct TrainingEpisode {
    bytes: Vec<u8>,
    is_palindrome: bool,
}

struct AdamState {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: usize,
}

impl AdamState {
    fn new(params: &[Param]) -> Self {
        let m = params.iter().map(|p| vec![0.0f32; p.value.data.len()]).collect();
        let v = params.iter().map(|p| vec![0.0f32; p.value.data.len()]).collect();
        Self { m, v, step: 0 }
    }

    fn step(
        &mut self,
        params: &mut [Param],
        lr: f32,
        weight_decay: f32,
        grad_clip_norm: f32,
    ) {
        self.step += 1;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;

        let mut global_sq = 0.0f32;
        for p in params.iter() {
            for &g in &p.grad.data {
                if g.is_finite() {
                    global_sq += g * g;
                }
            }
        }
        let global_norm = global_sq.sqrt();
        let clip_scale = if global_norm > grad_clip_norm && global_norm > 1e-12 {
            grad_clip_norm / global_norm
        } else {
            1.0
        };

        let bias_corr1 = 1.0 - beta1.powi(self.step as i32);
        let bias_corr2 = 1.0 - beta2.powi(self.step as i32);

        for (idx, p) in params.iter_mut().enumerate() {
            let is_matrix = p.value.rows > 1 && p.value.cols > 1;
            let m_buf = &mut self.m[idx];
            let v_buf = &mut self.v[idx];
            for k in 0..p.value.data.len() {
                let raw_g = p.grad.data[k];
                let g = if raw_g.is_finite() {
                    raw_g * clip_scale
                } else {
                    0.0
                };
                m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g;
                v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * g * g;

                let m_hat = m_buf[k] / bias_corr1;
                let v_hat = v_buf[k] / bias_corr2;
                let denom = v_hat.sqrt() + eps;

                if is_matrix && weight_decay > 0.0 {
                    p.value.data[k] *= 1.0 - lr * weight_decay;
                }
                p.value.data[k] -= lr * (m_hat / denom);
            }
        }
    }
}

pub struct PhisharpTrainer {
    pub config: TrainingConfig,
    rng: Rng,
    prng_state: u64,
    adam: AdamState,
}

impl PhisharpTrainer {
    pub fn new(model: &PhisharpModel, config: TrainingConfig) -> Self {
        let adam = AdamState::new(&model.params);
        let prng_state = config.seed ^ 0x9E37_79B9_7F4A_7C15;
        Self {
            config,
            rng: Rng::from_seed(config.seed),
            prng_state: if prng_state == 0 { 1 } else { prng_state },
            adam,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.prng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.prng_state = x;
        x
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn next_range(&mut self, low: usize, high_inclusive: usize) -> usize {
        if high_inclusive <= low {
            low
        } else {
            low + self.next_usize(high_inclusive - low + 1)
        }
    }

    pub fn train(&mut self, model: &mut PhisharpModel) -> Vec<EpochMetrics> {
        let mut history = Vec::with_capacity(self.config.epochs);
        let mut mem = model.spawn_memory();

        for epoch in 0..self.config.epochs {
            let progress = if self.config.epochs <= 1 {
                1.0
            } else {
                (epoch as f32) / ((self.config.epochs - 1) as f32)
            };
            let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            let lr = self.config.min_lr + (self.config.lr - self.config.min_lr) * cosine;

            let mut loss_sum = 0.0f32;
            let mut acc_sum = 0.0f32;
            let mut f1_sum = 0.0f32;
            let mut long_f1_sum = 0.0f32;
            let mut long_count = 0usize;

            for ep_idx in 0..self.config.episodes_per_epoch {
                let force_long = ep_idx % 2 == 1;
                let episode = self.sample_episode(force_long);
                let (loss_val, report) = self.train_episode(model, &mut mem, &episode, lr);

                loss_sum += loss_val;
                acc_sum += report.relational_accuracy;
                f1_sum += report.relational_f1;
                if episode.bytes.len() > mem.literal_capacity {
                    long_f1_sum += report.relational_f1;
                    long_count += 1;
                }
            }

            let denom = self.config.episodes_per_epoch.max(1) as f32;
            let long_horizon_f1 = if long_count > 0 {
                long_f1_sum / (long_count as f32)
            } else {
                f1_sum / denom
            };

            history.push(EpochMetrics {
                epoch,
                lr,
                mean_loss: loss_sum / denom,
                mean_mold_acc: acc_sum / denom,
                mean_mold_f1: f1_sum / denom,
                long_horizon_f1,
                memory_rows: mem.matrix.rows,
                literal_capacity: mem.literal_capacity,
            });
        }

        history
    }

    pub fn train_episode(
        &mut self,
        model: &mut PhisharpModel,
        mem: &mut crate::memory::DynamicMatrixMemory,
        episode: &TrainingEpisode,
        lr: f32,
    ) -> (f32, MoldReport) {
        let target_bytes = &episode.bytes;
        let l_total = target_bytes.len();
        let cap = mem.literal_capacity.min(l_total).max(2);

        let positions = if l_total <= cap {
            (0..l_total).collect()
        } else {
            select_witness_positions(target_bytes, cap, None, cap)
        };
        let obs_bytes: Vec<u8> = positions.iter().map(|&p| target_bytes[p]).collect();
        let w = obs_bytes.len();

        let perc = RelationalPerception::from_indexed_bytes(&obs_bytes, &positions, l_total, cap);
        let full_inc = RelationalPerception::incidence_only(target_bytes);
        let sub_inc = RelationalPerception::incidence_only(&obs_bytes);

        model.zero_grad();
        let mut tape = Tape::new();
        let trace = model.forward_trace(&mut tape, &perc, &mem.matrix, l_total);

        let loss_node = build_abductive_loss(
            &mut tape,
            &trace,
            &full_inc,
            &sub_inc,
            w,
            l_total,
            model.config.d_model,
            episode.is_palindrome,
        );
        let loss_val = tape.tensor(loss_node).get(0, 0);

        tape.backward(loss_node, &mut model.params);
        self.adam.step(
            &mut model.params,
            lr,
            self.config.weight_decay,
            self.config.grad_clip_norm,
        );

        let mold_logits = tape.tensor(trace.mold_logits).clone();
        let mold_probs = tape.tensor(trace.mold_probs).clone();
        let m_final = tape.tensor(trace.memory_final).clone();
        let ws_final = tape.tensor(trace.workspace_final).clone();

        let updated_mem = model.mem.wrap_with_capacity(&model.params, m_final);
        *mem = model.mem.grow_on_novelty(
            &model.params,
            &updated_mem,
            &ws_final,
            model.config.max_mem_rows,
            0.28,
        );
        if mem.matrix.rows > model.config.initial_mem_rows + 24 {
            let trimmed = mem.matrix.slice_rows(0, model.config.initial_mem_rows + 12);
            *mem = model.mem.wrap_with_capacity(&model.params, trimmed);
        }

        let report = crate::abductor::evaluate_mold_since(
            &mold_logits,
            &mold_probs,
            &full_inc,
            model.config.mold_threshold,
            w.min(l_total),
        );
        (loss_val, report)
    }

    fn sample_episode(&mut self, force_long: bool) -> TrainingEpisode {
        let min_l = if force_long {
            20.min(self.config.max_horizon)
        } else {
            self.config.min_horizon.max(6)
        };
        let max_l = self.config.max_horizon.max(min_l);
        let len = self.next_range(min_l, max_l);
        let kind = self.next_usize(6);

        let (raw_bytes, is_palindrome) = match kind {
            0 => {
                // Pure periodic cycle (periods 2..=9, including period 8 like "ABCDEFGH" * 5 + "A")
                let periods = [2usize, 3, 4, 5, 6, 7, 8, 9];
                let p = periods[self.next_usize(periods.len())];
                let seq: Vec<u8> = (0..len).map(|t| (t % p) as u8).collect();
                (seq, false)
            }
            1 => {
                // Mirror palindrome (involutive symmetry)
                let pal_len = len.min(48);
                let alpha = self.next_range(3, 8);
                let half = pal_len.div_ceil(2);
                let mut half_seq = Vec::with_capacity(half);
                for _ in 0..half {
                    half_seq.push(self.next_usize(alpha) as u8);
                }
                let mut seq = Vec::with_capacity(pal_len);
                for t in 0..pal_len {
                    let mirror = pal_len - 1 - t;
                    let idx = t.min(mirror);
                    seq.push(half_seq[idx]);
                }
                (seq, true)
            }
            2 => {
                // Contiguous run-length blocks (e.g. AAABBBCCCDDD...)
                let block_len = self.next_range(2, 5);
                let alpha = self.next_range(3, 7);
                let seq: Vec<u8> = (0..len).map(|t| ((t / block_len) % alpha) as u8).collect();
                (seq, false)
            }
            3 => {
                // Stride-2 interlaced sequence (e.g. A B A C A D A E...)
                let period = self.next_range(3, 6);
                let seq: Vec<u8> = (0..len)
                    .map(|t| {
                        if t % 2 == 0 {
                            0u8
                        } else {
                            1 + (((t / 2) % period) as u8)
                        }
                    })
                    .collect();
                (seq, false)
            }
            4 => {
                // Hierarchical / Fibonacci substitution word
                let mut word = vec![0u8, 1u8];
                while word.len() < len {
                    let mut next_w = Vec::with_capacity(word.len() * 2);
                    for &sym in &word {
                        if sym == 0 {
                            next_w.push(0);
                            next_w.push(1);
                        } else {
                            next_w.push(0);
                        }
                    }
                    word = next_w;
                }
                word.truncate(len);
                (word, false)
            }
            _ => {
                // Periodic cycle with localized structural defect / regime shift
                let p = self.next_range(4, 8);
                let mut seq: Vec<u8> = (0..len).map(|t| (t % p) as u8).collect();
                let defect_pos = self.next_range(len / 2, len - 1);
                seq[defect_pos] = p as u8;
                (seq, false)
            }
        };

        let permuted = permute_bytes(&raw_bytes, &mut self.rng);
        TrainingEpisode {
            bytes: permuted,
            is_palindrome,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_abductive_loss(
    tape: &mut Tape,
    trace: &crate::abductor::AbductionTrace,
    full_inc: &Tensor,
    sub_inc: &Tensor,
    w: usize,
    l_total: usize,
    d_model: usize,
    is_palindrome: bool,
) -> NodeId {
    let target_prob_node = tape.push_const(full_inc.clone());

    let mut target_logit_data = vec![0.0f32; l_total * l_total];
    let mut weight_data = vec![0.0f32; l_total * l_total];
    let mut weight_sum = 0.0f32;
    for i in 0..l_total {
        for j in 0..l_total {
            let t = full_inc.get(i, j);
            target_logit_data[i * l_total + j] = if t >= 0.5 { 4.5 } else { -4.5 };
            let mut w_ij = if i == j { 0.35 } else { 1.0 };
            if t >= 0.5 && i != j {
                w_ij *= 1.35;
            }
            if i.max(j) >= w {
                w_ij *= 1.50;
            }
            weight_data[i * l_total + j] = w_ij;
            weight_sum += w_ij;
        }
    }
    let weight_node = tape.push_const(Tensor::from_vec(l_total, l_total, weight_data));
    let target_logit_node = tape.push_const(Tensor::from_vec(l_total, l_total, target_logit_data));

    let prob_err = tape.sub(trace.mold_probs, target_prob_node);
    let prob_sq = tape.mul(prob_err, prob_err);
    let weighted_prob_sq = tape.mul(prob_sq, weight_node);
    let brier_loss = mean_weighted_matrix(tape, weighted_prob_sq, l_total, l_total, weight_sum);

    let logit_err = tape.sub(trace.mold_logits, target_logit_node);
    let logit_sq = tape.mul(logit_err, logit_err);
    let weighted_logit_sq = tape.mul(logit_sq, weight_node);
    let logit_loss_raw = mean_weighted_matrix(tape, weighted_logit_sq, l_total, l_total, weight_sum);
    let logit_loss = tape.scale(logit_loss_raw, 0.045);

    let sub_target_node = tape.push_const(sub_inc.clone());
    let ws_probs = tape.sigmoid(trace.ws_align_logits);
    let ws_err = tape.sub(ws_probs, sub_target_node);
    let ws_sq = tape.mul(ws_err, ws_err);
    let ws_loss_raw = mean_weighted_matrix(tape, ws_sq, w, w, (w * w).max(1) as f32);
    let ws_loss = tape.scale(ws_loss_raw, 0.35);

    let sym_target = if is_palindrome { 4.0 } else { -4.0 };
    let sym_target_node = tape.push_const(Tensor::from_vec(1, 1, vec![sym_target]));
    let sym_err = tape.sub(trace.sym_alpha_logit, sym_target_node);
    let sym_sq = tape.mul(sym_err, sym_err);
    let sym_loss = tape.scale(sym_sq, 0.03);

    let fp_diff = tape.sub(trace.workspace_final, trace.workspace_prev);
    let fp_sq = tape.mul(fp_diff, fp_diff);
    let fp_loss_raw = mean_weighted_matrix(tape, fp_sq, w, d_model, (w * d_model).max(1) as f32);
    let fp_loss = tape.scale(fp_loss_raw, 0.05);

    let l1 = tape.add(brier_loss, logit_loss);
    let l2 = tape.add(l1, ws_loss);
    let l3 = tape.add(l2, sym_loss);
    tape.add(l3, fp_loss)
}

fn mean_weighted_matrix(
    tape: &mut Tape,
    mat: NodeId,
    rows: usize,
    cols: usize,
    denom: f32,
) -> NodeId {
    let ones_r = tape.push_const(Tensor::ones(1, rows));
    let ones_c = tape.push_const(Tensor::ones(cols, 1));
    let col_sums = tape.matmul(ones_r, mat);
    let total = tape.matmul(col_sums, ones_c);
    tape.scale(total, 1.0 / denom.max(1e-6))
}

pub fn evaluate_dataset_generalization(
    model: &PhisharpModel,
    sequences: &[&[u8]],
) -> (f32, f32) {
    if sequences.is_empty() {
        return (0.0, 0.0);
    }
    let mut acc_sum = 0.0f32;
    let mut f1_sum = 0.0f32;
    for &seq in sequences {
        let mut engine = crate::engine::AbductiveEngine::new(model.clone());
        let (_conc, rep) = engine.abduce_complete(seq);
        acc_sum += rep.relational_accuracy;
        f1_sum += rep.relational_f1;
    }
    let denom = sequences.len() as f32;
    (acc_sum / denom, f1_sum / denom)
}

pub fn format_conclusion_summary(conc: &AbductiveConclusion, rep: &MoldReport) -> String {
    format!(
        "W={} (cap={}, r_eff={:.2}) | steps={} delta={:.4} | inv_gate={:.3} | acc={:.2}% F1={:.2}% (inc_F1={:.2}%) | ok={}",
        conc.active_width,
        conc.calculated_capacity,
        conc.effective_memory_rank,
        conc.reflexive_steps,
        conc.convergence_delta,
        conc.involution_gate,
        rep.relational_accuracy * 100.0,
        rep.relational_f1 * 100.0,
        rep.incremental_f1 * 100.0,
        rep.regenerates_effect
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trainer_runs_short_and_long_segmented_episodes_cleanly() {
        let model_cfg = ModelConfig {
            initial_mem_rows: 10,
            max_mem_rows: 32,
            ..ModelConfig::default()
        };
        let mut model = PhisharpModel::new(model_cfg, 123);
        let train_cfg = TrainingConfig {
            epochs: 2,
            episodes_per_epoch: 6,
            max_horizon: 42,
            min_horizon: 10,
            seed: 123,
            ..TrainingConfig::default()
        };
        let mut trainer = PhisharpTrainer::new(&model, train_cfg);
        let metrics = trainer.train(&mut model);
        assert_eq!(metrics.len(), 2);
        for m in &metrics {
            assert!(m.mean_loss.is_finite());
            assert!(m.mean_mold_acc >= 0.0 && m.mean_mold_acc <= 1.0);
            assert!(m.mean_mold_f1 >= 0.0 && m.mean_mold_f1 <= 1.0);
        }
    }
}
