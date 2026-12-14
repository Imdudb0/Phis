#![forbid(unsafe_code)]

use crate::abductor::{ModelConfig, PhisharpModel, evaluate_mold};
use crate::autograd::{AdamW, Tape};
use crate::memory::{RelationalPerception, permute_bytes};
use crate::tensor::Rng;

/// Procedural training configuration for learning the pure abduction procedure.
#[derive(Clone, Copy, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub seed: u64,
    pub log_every: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 640,
            lr: 3.5e-3,
            weight_decay: 1e-4,
            max_grad_norm: 1.0,
            seed: 0x5048_4953_4841_5250,
            log_every: 160,
        }
    }
}

/// Abstract, content-free causal process synthesized on the fly.
/// Values are subsequently scrambled by an independent random bijection pi in S_256
/// so the agent can never rely on byte identity or pattern matching.
struct ProceduralLaw;

impl ProceduralLaw {
    /// Generates an abstract causal effect sequence of length `len` according to a randomly
    /// parameterized generative mechanism, then applies a fresh S_256 value permutation.
    fn sample_effect(len: usize, rng: &mut Rng) -> Vec<u8> {
        let family = rng.next_usize(7);
        let raw = match family {
            0 => Self::periodic_law(len, rng),
            1 => Self::block_run_law(len, rng),
            2 => Self::mirror_symmetry_law(len, rng),
            3 => Self::modular_recurrence_law(len, rng),
            4 => Self::recursive_substitution_law(len, rng),
            5 => Self::interleaved_dual_law(len, rng),
            _ => Self::composed_law(len, rng),
        };
        permute_bytes(&raw, rng)
    }

    /// Family 0: Periodic causal cycle of arbitrary period p in [1, len/2] and phase offset.
    fn periodic_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let max_p = (len / 2).max(1);
        let period = 1 + rng.next_usize(max_p);
        let mut motif: Vec<u8> = (0..period)
            .map(|_| rng.next_usize(period.min(8).max(2)) as u8)
            .collect();
        // Ensure non-triviality when period >= 2
        if period >= 2 && motif.iter().all(|&x| x == motif[0]) {
            motif[1] = motif[0].wrapping_add(1);
        }
        let phase = rng.next_usize(period);
        (0..len).map(|i| motif[(i + phase) % period]).collect()
    }

    /// Family 1: Piecewise constant causal regimes with structured run lengths.
    fn block_run_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let run_len = 2 + rng.next_usize(((len / 3).max(2)).min(6));
        let alphabet = 2 + rng.next_usize(4);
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

    /// Family 2: Palindromic / mirror symmetry around an internal causal axis.
    fn mirror_symmetry_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let half = len.div_ceil(2);
        let alphabet = 2 + rng.next_usize(5);
        let left: Vec<u8> = (0..half)
            .map(|_| rng.next_usize(alphabet) as u8)
            .collect();
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let idx = if i < half { i } else { len - 1 - i };
            out.push(left[idx]);
        }
        out
    }

    /// Family 3: First- or second-order modular recurrence automaton.
    fn modular_recurrence_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let m = 2 + rng.next_usize(5);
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

    /// Family 4: Self-similar substitution morphism (Lindenmayer / Thue-Morse style).
    fn recursive_substitution_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let variant = rng.next_usize(3);
        let mut seq = vec![0u8];
        while seq.len() < len {
            let mut next = Vec::with_capacity(seq.len() * 2);
            for &sym in &seq {
                match variant {
                    0 => {
                        // Thue-Morse: 0 -> 01, 1 -> 10
                        if sym == 0 {
                            next.extend_from_slice(&[0, 1]);
                        } else {
                            next.extend_from_slice(&[1, 0]);
                        }
                    }
                    1 => {
                        // Fibonacci morphism: 0 -> 01, 1 -> 0
                        if sym == 0 {
                            next.extend_from_slice(&[0, 1]);
                        } else {
                            next.push(0);
                        }
                    }
                    _ => {
                        // Ternary rotation: 0 -> 01, 1 -> 12, 2 -> 20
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

    /// Family 5: Two independent causal sub-processes interleaved by parity/stride.
    fn interleaved_dual_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let half = len.div_ceil(2);
        let stream_a = Self::periodic_law(half, rng);
        let stream_b = Self::block_run_law(half, rng);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            if i % 2 == 0 {
                out.push((stream_a[i / 2] % 4) * 2);
            } else {
                out.push((stream_b[i / 2] % 4) * 2 + 1);
            }
        }
        out
    }

    /// Family 6: Hierarchical composition of a block carrier with a periodic modulator.
    fn composed_law(len: usize, rng: &mut Rng) -> Vec<u8> {
        let outer = Self::block_run_law(len, rng);
        let inner = Self::periodic_law(len, rng);
        outer
            .iter()
            .zip(inner.iter())
            .map(|(&a, &b)| (a % 3) * 3 + (b % 3))
            .collect()
    }
}

/// Trains a `PhisharpModel` purely on the procedural mechanics of abduction:
/// 1. Observing relational hypotheses from S_256-scrambled effects;
/// 2. Reflexively refining hypotheses on hypotheses toward a fixed point;
/// 3. Distilling a generative causal operator C whose referential Mold regenerates
///    both the observed window and its causal continuation.
pub fn train_procedural_abductor(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    verbose: bool,
) -> PhisharpModel {
    let mut model = PhisharpModel::new(model_cfg, train_cfg.seed);
    let mut optimizer = AdamW::new(train_cfg.lr, train_cfg.weight_decay);
    let mut rng = Rng::from_seed(train_cfg.seed ^ 0xA5A5_5A5A_1234_5678);
    let mut tape = Tape::new();

    let w_cap = model_cfg.w_cap;
    let min_w = 4.min(w_cap);

    let mut ema_loss = 0.0f32;
    let mut ema_acc = 0.0f32;

    for step in 1..=train_cfg.steps {
        // Cosine learning rate schedule
        let progress = (step as f32) / (train_cfg.steps as f32);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        optimizer.lr = train_cfg.lr * (0.1 + 0.9 * cosine);

        // Sample an abstract causal effect of length L in [min_w, w_cap]
        let target_len = if w_cap > min_w {
            min_w + rng.next_usize(w_cap - min_w + 1)
        } else {
            w_cap
        };
        let effect = ProceduralLaw::sample_effect(target_len, &mut rng);

        // Alternate between full auto-explanation (w == target_len) and
        // prefix-to-expanded-effect abduction (w < target_len)
        let obs_w = if target_len > min_w && (step % 2 == 0) {
            let low = (target_len / 2).max(min_w);
            low + rng.next_usize(target_len - low + 1)
        } else {
            target_len
        };

        let perc = RelationalPerception::from_bytes(&effect[..obs_w], w_cap);
        let target_inc = RelationalPerception::incidence_only(&effect[..target_len]);

        tape.clear();
        let trace = model.forward_trace(&mut tape, &perc, target_len);

        // 1. Primary Mold regeneration loss (BCE against R(E_{0..target_len}))
        let mold_loss = tape.bce_with_logits_loss(trace.mold_logits, target_inc.clone());

        // 2. Reflexive workspace stabilization loss ||W^(K) - W^(K-1)||_F^2
        let ws_diff = tape.sub(trace.workspace_final, trace.workspace_prev);
        let refl_loss = tape.mean_sq_norm(ws_diff);

        // 3. Causal operator conditioning regularization
        let op_reg = tape.mean_sq_norm(trace.causal_operator);

        let scaled_refl = tape.scale(refl_loss, 0.05);
        let scaled_reg = tape.scale(op_reg, 0.01);
        let aux_loss = tape.add(scaled_refl, scaled_reg);
        let total_loss = tape.add(mold_loss, aux_loss);

        let loss_val = tape.tensor(total_loss).data[0];
        let report = evaluate_mold(
            tape.tensor(trace.mold_logits),
            tape.tensor(trace.mold_probs),
            &target_inc,
            model_cfg.mold_threshold,
        );

        model.zero_grad();
        {
            let mut params_slice = model.params_mut();
            tape.backward(total_loss, &mut params_slice);
            optimizer.step(&mut params_slice, train_cfg.max_grad_norm);
        }

        if step == 1 {
            ema_loss = loss_val;
            ema_acc = report.relational_accuracy;
        } else {
            ema_loss = 0.95 * ema_loss + 0.05 * loss_val;
            ema_acc = 0.95 * ema_acc + 0.05 * report.relational_accuracy;
        }

        if verbose && (step % train_cfg.log_every == 0 || step == train_cfg.steps) {
            eprintln!(
                "[phisharp:train] step {step:>4}/{} | loss={ema_loss:.4} | mold_rel_acc={:.2}%",
                train_cfg.steps,
                ema_acc * 100.0
            );
        }
    }

    model
}
