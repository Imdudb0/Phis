#![forbid(unsafe_code)]

use crate::abductor::{ModelConfig, PhisharpModel, evaluate_mold};
use crate::autograd::{AdamW, Tape};
use crate::memory::{RelationalPerception, permute_bytes};
use crate::tensor::{Rng, Tensor};

/// Procedural training configuration for learning the pure abduction procedure.
#[derive(Clone, Copy, Debug)]
pub struct TrainConfig {
    /// Number of AdamW optimizer updates.
    pub steps: usize,
    /// Number of independent abstract causal laws accumulated per optimizer step.
    pub batch_size: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub seed: u64,
    pub log_every: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 2000,
            batch_size: 4,
            lr: 4.2e-3,
            weight_decay: 1e-4,
            max_grad_norm: 1.0,
            seed: 0x5048_4953_4841_5250,
            log_every: 400,
        }
    }
}

/// Abstract, content-free causal process synthesized on the fly.
/// Every generated sequence is scrambled by an independent random bijection pi in S_256
/// so the agent can never rely on byte identity or literal memorization.
struct ProceduralLaw;

impl ProceduralLaw {
    /// Synthesizes an abstract causal effect of length `len` for a specific family index `0..9`,
    /// scrambled by an independent random bijection pi in S_256.
    /// Returns `(scrambled_effect, is_prefix_deterministic)`.
    fn sample_family(family: usize, len: usize, rng: &mut Rng) -> (Vec<u8>, bool) {
        let (raw, prefix_det) = match family % 9 {
            0 => (Self::periodic_law(len, rng), true),
            1 => (Self::order2_alternating_law(len, rng), true),
            2 => (Self::block_run_law(len, rng), true),
            3 => (Self::mirror_symmetry_law(len, rng), false),
            4 => (Self::modular_recurrence_law(len, rng), true),
            5 => (Self::recursive_substitution_law(len, rng), true),
            6 => (Self::interleaved_dual_law(len, rng), true),
            7 => (Self::constant_law(len), true),
            _ => (Self::acyclic_distinct_law(len), true),
        };
        (permute_bytes(&raw, rng), prefix_det)
    }

    /// Family 0: Strict periodic cycle of period p in [2, min(6, len/2)] with random phase.
    fn periodic_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let max_p = (len / 2).clamp(2, 6);
        let period = 2 + rng.next_usize(max_p - 1);
        let alphabet = period.min(5).max(2);
        let mut motif: Vec<u8> = (0..period)
            .map(|_| rng.next_usize(alphabet) as u8)
            .collect();
        if motif.iter().all(|&x| x == motif[0]) {
            motif[1] = (motif[0] + 1) % (alphabet as u8);
        }
        let phase = rng.next_usize(period);
        (0..len).map(|i| motif[(i + phase) % period]).collect()
    }

    /// Family 1: Non-Markovian order-2 alternating motifs (e.g., A B A C A B A C)
    /// where the same state transitions to distinct successors depending on causal context.
    fn order2_alternating_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let variant = rng.next_usize(3);
        let motif: &[u8] = match variant {
            0 => &[0, 1, 0, 2],       // A B A C
            1 => &[0, 0, 1, 0, 0, 2], // A A B A A C
            _ => &[0, 1, 2, 1],       // A B C B
        };
        let phase = rng.next_usize(motif.len());
        (0..len).map(|i| motif[(i + phase) % motif.len()]).collect()
    }

    /// Family 2: Piecewise constant causal regimes with structured run lengths.
    fn block_run_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let max_run = (len / 3).clamp(2, 5);
        let run_len = 2 + rng.next_usize(max_run - 1);
        let alphabet = 2 + rng.next_usize(3);
        let step = 1 + rng.next_usize(alphabet - 1);
        let mut state = rng.next_usize(alphabet);
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            for _ in 0..run_len {
                if out.len() == len {
                    break;
                }
                out.push(state as u8);
            }
            state = (state + step) % alphabet;
        }
        out
    }

    /// Family 3: Palindromic / mirror symmetry around an internal causal axis.
    fn mirror_symmetry_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let half = len.div_ceil(2);
        let alphabet = 2 + rng.next_usize(4);
        let mut left: Vec<u8> = (0..half)
            .map(|_| rng.next_usize(alphabet) as u8)
            .collect();
        if half >= 2 && left.iter().all(|&x| x == left[0]) {
            left[half - 1] = (left[0] + 1) % (alphabet as u8);
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let idx = if i < half { i } else { len - 1 - i };
            out.push(left[idx]);
        }
        out
    }

    /// Family 4: Second-order modular recurrence automaton.
    fn modular_recurrence_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let m = 2 + rng.next_usize(4);
        let a = 1 + rng.next_usize(m - 1);
        let b = rng.next_usize(m);
        let c = rng.next_usize(m);
        let mut out = Vec::with_capacity(len);
        let mut s0 = rng.next_usize(m);
        let mut s1 = rng.next_usize(m);
        out.push(s0 as u8);
        if len > 1 {
            out.push(s1 as u8);
        }
        while out.len() < len {
            let next = (a * s1 + b * s0 + c) % m;
            out.push(next as u8);
            s0 = s1;
            s1 = next;
        }
        out
    }

    /// Family 5: Self-similar substitution morphism (Thue-Morse / Fibonacci style).
    fn recursive_substitution_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let variant = rng.next_usize(3);
        let mut seq = vec![0u8];
        while seq.len() < len {
            let mut next = Vec::with_capacity(seq.len() * 2);
            for &sym in &seq {
                match variant {
                    0 => {
                        if sym == 0 {
                            next.extend_from_slice(&[0, 1]);
                        } else {
                            next.extend_from_slice(&[1, 0]);
                        }
                    }
                    1 => {
                        if sym == 0 {
                            next.extend_from_slice(&[0, 1]);
                        } else {
                            next.push(0);
                        }
                    }
                    _ => {
                        let nxt = (sym + 1) % 3;
                        next.extend_from_slice(&[sym, nxt]);
                    }
                }
            }
            seq = next;
        }
        seq.truncate(len);
        seq
    }

    /// Family 6: Two independent causal sub-processes interleaved by parity.
    fn interleaved_dual_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let half = len.div_ceil(2);
        let stream_a = Self::periodic_law(half, rng);
        let stream_b = Self::block_run_law(half, rng);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            if i % 2 == 0 {
                out.push((stream_a[i / 2] % 3) * 2);
            } else {
                out.push((stream_b[i / 2] % 3) * 2 + 1);
            }
        }
        out
    }

    /// Family 7: Single-class invariant persistence (all-equal relational incidence).
    fn constant_law(len: usize) -> Vec<u8> {
        vec![0u8; len]
    }

    /// Family 8: Strictly acyclic / all-distinct relational structure (zero off-diagonal links).
    fn acyclic_distinct_law(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i & 0xFF) as u8).collect()
    }
}

/// Ensures a memory substrate has at least `req_rows` unit-norm slots by extending
/// `base_m` via two-pass modified Gram-Schmidt (for r < D) and Welch frame repulsion (for r >= D).
fn pad_frame_rows(base_m: &Tensor, req_rows: usize, max_rows: usize, rng: &mut Rng) -> Tensor {
    let d = base_m.cols;
    let rows = req_rows.max(base_m.rows).min(max_rows);
    if rows <= base_m.rows || d == 0 {
        return base_m.clone();
    }
    let mut data = Vec::with_capacity(rows * d);
    data.extend_from_slice(&base_m.data);
    for r in base_m.rows..rows {
        let mut vec: Vec<f32> = (0..d).map(|_| rng.next_normal()).collect();
        if r < d {
            for _pass in 0..2 {
                for prev in 0..r {
                    let basis = &data[prev * d..(prev + 1) * d];
                    let b_norm_sq: f32 = basis.iter().map(|v| v * v).sum();
                    if b_norm_sq < 1e-8 {
                        continue;
                    }
                    let dot: f32 = vec.iter().zip(basis.iter()).map(|(a, b)| a * b).sum();
                    let coeff = dot / b_norm_sq;
                    for c in 0..d {
                        vec[c] -= coeff * basis[c];
                    }
                }
            }
        } else {
            let init_norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for v in &mut vec {
                *v /= init_norm;
            }
            let step = 0.25 / (r as f32);
            for _pass in 0..2 {
                let mut grad = vec![0.0f32; d];
                for prev in 0..r {
                    let basis = &data[prev * d..(prev + 1) * d];
                    let dot: f32 = vec.iter().zip(basis.iter()).map(|(a, b)| a * b).sum();
                    for c in 0..d {
                        grad[c] += dot * basis[c];
                    }
                }
                for c in 0..d {
                    vec[c] -= step * grad[c];
                }
                let nrm = vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                for v in &mut vec {
                    *v /= nrm;
                }
            }
        }
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        let scale = 1.0 / norm;
        for v in &mut vec {
            *v *= scale;
        }
        data.extend_from_slice(&vec);
    }
    Tensor::from_vec(rows, d, data)
}

/// Computes tempered square-root positive class weight for off-diagonal entries of `R(E)`,
/// balancing recall and precision alongside Soft-Dice loss.
fn compute_offdiag_pos_weight(inc: &Tensor) -> f32 {
    let n = inc.rows;
    let mut pos = 0.0f32;
    let mut neg = 0.0f32;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            if inc.get(i, j) > 0.5 {
                pos += 1.0;
            } else {
                neg += 1.0;
            }
        }
    }
    if pos < 1.0 {
        1.0
    } else {
        (neg / pos).sqrt().clamp(1.0, 2.0)
    }
}

/// Trains a `PhisharpModel` purely on the procedural mechanics of abduction using a 3-stage
/// horizon curriculum, stratified 9-family sampling, and genuine multi-pass streaming memory
/// evolution:
/// - Stage 1 (0..25%): short horizons (4..8) to lock in S_256 equivalence subspaces & transitions;
/// - Stage 2 (25..60%): medium horizons (6..14) including conjecture revision passes;
/// - Stage 3 (60..100%): full horizons (6..20) with organic `grow_on_novelty` streaming passes.
pub fn train_procedural_abductor(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    verbose: bool,
) -> PhisharpModel {
    let mut model = PhisharpModel::new(model_cfg, train_cfg.seed);
    let mut optimizer = AdamW::new(train_cfg.lr, train_cfg.weight_decay);
    let mut rng = Rng::from_seed(train_cfg.seed ^ 0xA5A5_5A5A_1234_5678);
    let mut tape = Tape::new();

    let hard_max_w = 20
        .min(model_cfg.max_mem_rows)
        .max(model_cfg.initial_mem_rows);
    let min_w = 4.min(hard_max_w);
    let batch_size = train_cfg.batch_size.max(1);
    let inv_batch = 1.0 / (batch_size as f32);
    let warmup_steps = (train_cfg.steps / 16).max(1);
    let stage1_end = train_cfg.steps / 4;
    let stage2_end = (train_cfg.steps * 3) / 5;

    // Stratified deck guaranteeing exact 1/9 balanced exposure across all 9 causal families
    let mut family_deck: [usize; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    rng.shuffle(&mut family_deck);
    let mut deck_cursor = 0usize;

    let mut ema_loss = 0.0f32;
    let mut ema_acc = 0.0f32;
    let mut ema_f1 = 0.0f32;
    let mut ema_rank = 0.0f32;

    for step in 1..=train_cfg.steps {
        // Linear warmup followed by cosine learning rate schedule
        optimizer.lr = if step <= warmup_steps {
            train_cfg.lr * (step as f32) / (warmup_steps as f32)
        } else {
            let progress = ((step - warmup_steps) as f32)
                / ((train_cfg.steps - warmup_steps).max(1) as f32);
            let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            train_cfg.lr * (0.08 + 0.92 * cosine)
        };

        // Progressive horizon curriculum bounds
        let (cur_min_w, cur_max_w) = if step <= stage1_end {
            (min_w, 8.min(hard_max_w).max(min_w))
        } else if step <= stage2_end {
            (6.min(hard_max_w), 14.min(hard_max_w).max(min_w))
        } else {
            (6.min(hard_max_w), hard_max_w)
        };

        model.zero_grad();
        let mut batch_loss = 0.0f32;
        let mut batch_acc = 0.0f32;
        let mut batch_f1 = 0.0f32;
        let mut batch_rank = 0.0f32;

        for b_idx in 0..batch_size {
            if deck_cursor >= family_deck.len() {
                rng.shuffle(&mut family_deck);
                deck_cursor = 0;
            }
            let family = family_deck[deck_cursor];
            deck_cursor += 1;

            let target_len = if cur_max_w > cur_min_w {
                cur_min_w + rng.next_usize(cur_max_w - cur_min_w + 1)
            } else {
                cur_max_w
            };
            let (effect, prefix_det) = ProceduralLaw::sample_family(family, target_len, &mut rng);

            // Auto-explanation on full observed effect (65%) and prefix-to-full extrapolation
            // verification on prefix-deterministic laws (35%)
            let obs_w = if prefix_det && target_len > cur_min_w && ((step + b_idx) % 3 == 0) {
                let low = ((target_len * 2) / 3).max(cur_min_w);
                low + rng.next_usize(target_len - low + 1)
            } else {
                target_len
            };

            // On 40% of samples with obs_w >= 8 (past stage 1), simulate an authentic
            // prior streaming pass so M undergoes real online slot updates + grow_on_novelty,
            // matching the exact memory geometry encountered during a conjecture REVISION pass.
            let m_init = if step > stage1_end && obs_w >= 8 && ((step + b_idx) % 5 < 2) {
                let mut live_mem = model.spawn_memory();
                let prefix_w = ((obs_w * 3) / 4)
                    .max(min_w)
                    .min(live_mem.literal_capacity)
                    .min(obs_w - 1);
                if prefix_w >= 2 && prefix_w <= live_mem.literal_capacity {
                    let _ = model.abduce_with_memory(&effect[..prefix_w], &mut live_mem, true);
                }
                pad_frame_rows(&live_mem.matrix, obs_w, model_cfg.max_mem_rows, &mut rng)
            } else {
                pad_frame_rows(
                    &model.params[model.mem.m0].value,
                    obs_w,
                    model_cfg.max_mem_rows,
                    &mut rng,
                )
            };

            let (calc_cap, _) = model.calculate_memory_capacity(&m_init);
            let norm_cap = calc_cap.max(obs_w);
            let perc = RelationalPerception::from_bytes(&effect[..obs_w], norm_cap);
            let target_inc = RelationalPerception::incidence_only(&effect[..target_len]);
            let pos_weight = compute_offdiag_pos_weight(&target_inc);
            let prefix_pos_weight = compute_offdiag_pos_weight(&perc.incidence);

            tape.clear();
            let trace = model.forward_trace(&mut tape, &perc, &m_init, target_len);

            // 1. Primary Mold regeneration loss (exact zero-smoothing weighted BCE + off-diagonal Soft-Dice)
            let wbce_loss = tape.weighted_bce_with_logits_loss(
                trace.mold_logits,
                target_inc.clone(),
                pos_weight,
                0.0,
            );
            let dice_loss = tape.offdiag_dice_loss(trace.mold_logits, target_inc.clone());
            let wbce_scaled = tape.scale(wbce_loss, 0.55);
            let dice_scaled = tape.scale(dice_loss, 0.45);
            let mold_loss = tape.add(wbce_scaled, dice_scaled);

            // 2. Direct O(1)-depth cross-alignment between rolled-out causal prefix Z[0..w]
            //    and the stabilized reflexive workspace W^(K)[0..w]
            let align_wbce = tape.weighted_bce_with_logits_loss(
                trace.ws_align_logits,
                perc.incidence.clone(),
                prefix_pos_weight,
                0.0,
            );
            let align_dice = tape.offdiag_dice_loss(trace.ws_align_logits, perc.incidence.clone());
            let align_wbce_s = tape.scale(align_wbce, 0.55);
            let align_dice_s = tape.scale(align_dice, 0.45);
            let align_raw = tape.add(align_wbce_s, align_dice_s);
            let align_loss = tape.scale(align_raw, 0.35);

            // 3. Reflexive workspace fixed-point contraction loss ||W^(K) - W^(K-1)||_F^2
            let ws_diff = tape.sub(trace.workspace_final, trace.workspace_prev);
            let refl_loss = tape.mean_sq_norm(ws_diff);
            let scaled_refl = tape.scale(refl_loss, 0.10);

            // 4. Causal operator conditioning regularization
            let op_reg = tape.mean_sq_norm(trace.causal_operator);
            let scaled_reg = tape.scale(op_reg, 0.002);

            let primary_plus_align = tape.add(mold_loss, align_loss);
            let aux_loss = tape.add(scaled_refl, scaled_reg);
            let sample_loss = tape.add(primary_plus_align, aux_loss);
            let normalized_loss = tape.scale(sample_loss, inv_batch);

            let raw_loss_val = tape.tensor(sample_loss).data[0];
            let (_, r_eff_final) = model.calculate_memory_capacity(tape.tensor(trace.memory_final));
            let report = evaluate_mold(
                tape.tensor(trace.mold_logits),
                tape.tensor(trace.mold_probs),
                &target_inc,
                model_cfg.mold_threshold,
            );

            batch_loss += raw_loss_val * inv_batch;
            batch_acc += report.relational_accuracy * inv_batch;
            batch_f1 += report.relational_f1 * inv_batch;
            batch_rank += r_eff_final * inv_batch;

            let mut params_slice = model.params_mut();
            tape.backward(normalized_loss, &mut params_slice);
        }

        {
            let mut params_slice = model.params_mut();
            optimizer.step(&mut params_slice, train_cfg.max_grad_norm);
        }

        if step == 1 {
            ema_loss = batch_loss;
            ema_acc = batch_acc;
            ema_f1 = batch_f1;
            ema_rank = batch_rank;
        } else {
            ema_loss = 0.94 * ema_loss + 0.06 * batch_loss;
            ema_acc = 0.94 * ema_acc + 0.06 * batch_acc;
            ema_f1 = 0.94 * ema_f1 + 0.06 * batch_f1;
            ema_rank = 0.94 * ema_rank + 0.06 * batch_rank;
        }

        if verbose && (step % train_cfg.log_every == 0 || step == train_cfg.steps) {
            eprintln!(
                "[phisharp:train] step {step:>4}/{} | loss={ema_loss:.4} | mold_acc={:.2}% | mold_F1={:.2}% | r_eff(M)={ema_rank:.2}",
                train_cfg.steps,
                ema_acc * 100.0,
                ema_f1 * 100.0
            );
        }
    }

    model
}