#![forbid(unsafe_code)]
use std::fmt::Write as _;

use crate::abductor::{
    AbductiveConclusion, MoldReport, PhisharpModel, SelfExplanationTransduction,
};
use crate::memory::{DynamicMatrixMemory, RelationalPerception};

#[derive(Clone, Debug)]
pub struct EngineStepTrace {
    pub step_index: usize,
    pub effect_len: usize,
    pub active_width: usize,
    pub literal_capacity: usize,
    pub effective_rank: f32,
    pub memory_rows: usize,
    pub witness_positions: Vec<usize>,
    pub witness_segments: Vec<(usize, usize)>,
    pub revisions_executed: usize,
    pub relational_accuracy: f32,
    pub relational_f1: f32,
    pub incremental_accuracy: f32,
    pub incremental_f1: f32,
    pub regenerates_effect: bool,
}

impl EngineStepTrace {
    pub fn format_summary(&self) -> String {
        let mut seg_str = String::new();
        for (idx, &(s, e)) in self.witness_segments.iter().enumerate() {
            if idx > 0 {
                seg_str.push('+');
            }
            let _ = write!(seg_str, "[{s}..{e})");
        }
        format!(
            "Pas {:>2} | n={:>2} | W={:>2}/{} (r_eff={:.2}, rows={}) | segs={} | rev={} | acc={:.2}% F1={:.2}% | inc_acc={:.2}% inc_F1={:.2}% | ok={}",
            self.step_index,
            self.effect_len,
            self.active_width,
            self.literal_capacity,
            self.effective_rank,
            self.memory_rows,
            seg_str,
            self.revisions_executed,
            self.relational_accuracy * 100.0,
            self.relational_f1 * 100.0,
            self.incremental_accuracy * 100.0,
            self.incremental_f1 * 100.0,
            self.regenerates_effect
        )
    }
}

#[derive(Clone, Debug)]
pub struct AbductiveEngine {
    pub model: PhisharpModel,
    pub memory: DynamicMatrixMemory,
    pub buffer: Vec<u8>,
    pub conclusion: Option<AbductiveConclusion>,
    pub last_report: Option<MoldReport>,
    pub verified_len: usize,
    pub max_revisions: usize,
    pub history: Vec<EngineStepTrace>,
}

impl AbductiveEngine {
    pub fn new(model: PhisharpModel) -> Self {
        let memory = model.spawn_memory();
        Self {
            model,
            memory,
            buffer: Vec::new(),
            conclusion: None,
            last_report: None,
            verified_len: 0,
            max_revisions: 3,
            history: Vec::new(),
        }
    }

    pub fn with_max_revisions(mut self, max_revisions: usize) -> Self {
        self.max_revisions = max_revisions.max(1);
        self
    }

    pub fn reset(&mut self) {
        self.memory = self.model.spawn_memory();
        self.buffer.clear();
        self.conclusion = None;
        self.last_report = None;
        self.verified_len = 0;
        self.history.clear();
    }

    pub fn observe_byte(&mut self, byte: u8) -> &EngineStepTrace {
        self.buffer.push(byte);
        self.run_abductive_cycle(true);
        self.history.last().expect("Step trace must be recorded")
    }

    pub fn observe_bytes(&mut self, chunk: &[u8]) -> Option<&EngineStepTrace> {
        for &b in chunk {
            self.buffer.push(b);
            self.run_abductive_cycle(true);
        }
        self.history.last()
    }

    pub fn abduce_complete(&mut self, effect: &[u8]) -> (&AbductiveConclusion, &MoldReport) {
        assert!(!effect.is_empty(), "Target effect must be non-empty");
        self.reset();
        self.buffer.extend_from_slice(effect);
        self.run_abductive_cycle(false);
        (
            self.conclusion.as_ref().expect("Conclusion must exist"),
            self.last_report.as_ref().expect("Report must exist"),
        )
    }

    pub fn transduce(&self, horizon: usize) -> Option<SelfExplanationTransduction> {
        let conc = self.conclusion.as_ref()?;
        if self.buffer.is_empty() || horizon == 0 {
            return None;
        }
        Some(
            self.model
                .transduce_self_explanation(conc, &self.buffer, horizon),
        )
    }

    fn run_abductive_cycle(&mut self, is_conjecture: bool) {
        let n = self.buffer.len();
        assert!(n > 0, "Buffer must be non-empty during abduction");

        let mut working_report: Option<MoldReport> = self.conclusion.as_ref().map(|prev_conc| {
            self.model
                .verify_conclusion_since(prev_conc, &self.buffer, self.verified_len)
        });

        let mut best_conc: Option<AbductiveConclusion> = None;
        let mut best_report: Option<MoldReport> = None;
        let mut best_positions: Vec<usize> = Vec::new();
        let mut best_score = f32::NEG_INFINITY;
        let mut revisions_executed = 0usize;

        let max_passes = if n > self.memory.literal_capacity {
            self.max_revisions.max(2)
        } else {
            self.max_revisions
        };

        for pass in 0..max_passes {
            revisions_executed = pass + 1;
            let cap = self.memory.literal_capacity.min(n).max(1);
            let positions = select_witness_positions(
                &self.buffer,
                cap,
                working_report.as_ref(),
                self.verified_len,
            );
            let sub_bytes: Vec<u8> = positions.iter().map(|&idx| self.buffer[idx]).collect();

            let prev_error = working_report
                .as_ref()
                .map(|rep| {
                    let min_f1 = rep.relational_f1.min(rep.incremental_f1);
                    (1.0 - min_f1).clamp(0.0, 1.0)
                })
                .unwrap_or(1.0);

            let prev_conc_ref = if pass == 0 {
                self.conclusion.as_ref()
            } else {
                best_conc.as_ref().or(self.conclusion.as_ref())
            };

            let candidate_conc = self.model.abduce_indexed_with_memory(
                &sub_bytes,
                &positions,
                n,
                &mut self.memory,
                is_conjecture,
                prev_conc_ref,
                prev_error,
            );
            let candidate_report = self.model.verify_conclusion_since(
                &candidate_conc,
                &self.buffer,
                self.verified_len,
            );

            let score = candidate_report.relational_f1
                + candidate_report.incremental_f1
                + 0.25 * candidate_report.relational_accuracy
                - 0.10 * candidate_report.bce_loss;

            if score >= best_score {
                best_score = score;
                best_conc = Some(candidate_conc);
                best_report = Some(candidate_report.clone());
                best_positions = positions;
            }

            let converged = best_report
                .as_ref()
                .map(|r| r.regenerates_effect)
                .unwrap_or(false);
            working_report = Some(candidate_report);

            if converged {
                break;
            }
        }

        let final_conc = best_conc.expect("At least one abductive pass must run");
        let final_report = best_report.expect("At least one mold verification must run");
        let segments = extract_contiguous_segments(&best_positions);

        let trace = EngineStepTrace {
            step_index: self.history.len(),
            effect_len: n,
            active_width: final_conc.active_width,
            literal_capacity: self.memory.literal_capacity,
            effective_rank: self.memory.effective_rank,
            memory_rows: self.memory.matrix.rows,
            witness_positions: best_positions,
            witness_segments: segments,
            revisions_executed,
            relational_accuracy: final_report.relational_accuracy,
            relational_f1: final_report.relational_f1,
            incremental_accuracy: final_report.incremental_accuracy,
            incremental_f1: final_report.incremental_f1,
            regenerates_effect: final_report.regenerates_effect,
        };

        self.conclusion = Some(final_conc);
        self.last_report = Some(final_report);
        self.verified_len = n;
        self.history.push(trace);
    }
}

pub fn select_witness_positions(
    buffer: &[u8],
    cap: usize,
    prev_report: Option<&MoldReport>,
    prev_len: usize,
) -> Vec<usize> {
    let n = buffer.len();
    assert!(n > 0, "Cannot select witness positions from empty buffer");
    let budget = cap.min(n).max(1);
    if budget == n {
        return (0..n).collect();
    }
    if budget <= 3 {
        return (0..budget).collect();
    }

    let w_anc = (budget / 3).clamp(2, budget.saturating_sub(2).max(2));
    let rem = budget - w_anc;
    let tail_len = n - w_anc;

    let mut selected = vec![false; n];
    for flag in selected.iter_mut().take(w_anc) {
        *flag = true;
    }

    let raw_priority = compute_position_priority(buffer, w_anc, prev_report, prev_len);
    let smooth_priority = smooth_signal_3tap(&raw_priority);

    if rem >= 6 && tail_len >= rem + 2 {
        let len1 = rem / 2;
        let len2 = rem - len1;
        let s1 = find_best_segment_start(&smooth_priority, w_anc, n, len1, &selected);
        for flag in selected.iter_mut().skip(s1).take(len1) {
            *flag = true;
        }
        let s2 = find_best_segment_start(&smooth_priority, w_anc, n, len2, &selected);
        for flag in selected.iter_mut().skip(s2).take(len2) {
            *flag = true;
        }
    } else {
        let s1 = find_best_segment_start(&smooth_priority, w_anc, n, rem, &selected);
        for flag in selected.iter_mut().skip(s1).take(rem) {
            *flag = true;
        }
    }

    let mut current_count = selected.iter().filter(|&&b| b).count();
    while current_count < budget {
        let mut best_cand: Option<(f32, usize)> = None;
        for t in w_anc..n {
            if selected[t] {
                continue;
            }
            let adj_left = t > 0 && selected[t - 1];
            let adj_right = t + 1 < n && selected[t + 1];
            if adj_left || adj_right {
                let score = smooth_priority[t];
                match best_cand {
                    None => best_cand = Some((score, t)),
                    Some((best_s, _)) if score > best_s => best_cand = Some((score, t)),
                    _ => {}
                }
            }
        }
        if let Some((_, idx)) = best_cand {
            selected[idx] = true;
            current_count += 1;
        } else if let Some(idx) = selected.iter().position(|&b| !b) {
            selected[idx] = true;
            current_count += 1;
        } else {
            break;
        }
    }

    let mut positions = Vec::with_capacity(budget);
    for (t, &is_sel) in selected.iter().enumerate() {
        if is_sel {
            positions.push(t);
        }
    }
    positions
}

fn compute_position_priority(
    buffer: &[u8],
    anchor_end: usize,
    prev_report: Option<&MoldReport>,
    prev_len: usize,
) -> Vec<f32> {
    let n = buffer.len();
    let inv_n = 1.0 / (n as f32);
    let target_inc = RelationalPerception::incidence_only(buffer);
    let mut priority = vec![0.0f32; n];

    let mut anchor_classes: Vec<u8> = Vec::with_capacity(anchor_end);
    for &b in buffer.iter().take(anchor_end) {
        if !anchor_classes.contains(&b) {
            anchor_classes.push(b);
        }
    }

    let mut seen_tail_classes: Vec<u8> = Vec::new();
    for t in 0..n {
        let residual = if let Some(rep) = prev_report {
            if rep.mold_probs.rows == n && rep.mold_probs.cols == n {
                let mut err_sum = 0.0f32;
                for j in 0..n {
                    let truth = target_inc.get(t, j);
                    let pred = rep.mold_probs.get(t, j);
                    err_sum += (truth - pred).abs();
                }
                err_sum * inv_n
            } else {
                0.25
            }
        } else {
            0.25 + 0.35 * ((t as f32) * inv_n)
        };

        let b = buffer[t];
        let novelty_bonus = if !anchor_classes.contains(&b) && !seen_tail_classes.contains(&b) {
            seen_tail_classes.push(b);
            0.85
        } else if !anchor_classes.contains(&b) {
            0.25
        } else {
            0.0
        };

        let frontier_bonus = if t >= prev_len.min(n) { 0.20 } else { 0.0 };
        let recency_grad = 0.15 * ((t as f32) * inv_n);
        priority[t] = residual + novelty_bonus + frontier_bonus + recency_grad;
    }
    priority
}

fn smooth_signal_3tap(signal: &[f32]) -> Vec<f32> {
    let n = signal.len();
    if n <= 2 {
        return signal.to_vec();
    }
    let mut out = vec![0.0f32; n];
    out[0] = 0.75 * signal[0] + 0.25 * signal[1];
    for t in 1..(n - 1) {
        out[t] = 0.25 * signal[t - 1] + 0.50 * signal[t] + 0.25 * signal[t + 1];
    }
    out[n - 1] = 0.25 * signal[n - 2] + 0.75 * signal[n - 1];
    out
}

fn find_best_segment_start(
    priority: &[f32],
    min_start: usize,
    n: usize,
    seg_len: usize,
    already_selected: &[bool],
) -> usize {
    let max_start = n.saturating_sub(seg_len);
    if max_start <= min_start {
        return min_start.min(max_start);
    }
    let mut best_start = min_start;
    let mut best_score = f32::NEG_INFINITY;
    for start in min_start..=max_start {
        let mut score = 0.0f32;
        for offset in 0..seg_len {
            let idx = start + offset;
            if !already_selected[idx] {
                score += priority[idx];
            } else {
                score -= 0.50;
            }
        }
        if score > best_score {
            best_score = score;
            best_start = start;
        }
    }
    best_start
}

pub fn extract_contiguous_segments(positions: &[usize]) -> Vec<(usize, usize)> {
    if positions.is_empty() {
        return Vec::new();
    }
    let mut segs = Vec::new();
    let mut start = positions[0];
    let mut prev = positions[0];
    for &t in &positions[1..] {
        if t == prev + 1 {
            prev = t;
        } else {
            segs.push((start, prev + 1));
            start = t;
            prev = t;
        }
    }
    segs.push((start, prev + 1));
    segs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abductor::ModelConfig;
    use crate::memory::permute_bytes;
    use crate::tensor::Rng;

    #[test]
    fn test_witness_selection_is_coherent_and_s256_invariant() {
        let seq = b"ABCDEFGHABCDEFGHABCDEFGHABCDEFGHABCDEFGHA";
        let mut rng = Rng::from_seed(2026);
        let perm_seq = permute_bytes(seq, &mut rng);

        let pos_a = select_witness_positions(seq, 14, None, 32);
        let pos_b = select_witness_positions(&perm_seq, 14, None, 32);

        assert_eq!(pos_a, pos_b);
        assert_eq!(pos_a.len(), 14);
        assert_eq!(pos_a[0], 0);
        assert!(*pos_a.last().unwrap() < seq.len());
        for w in pos_a.windows(2) {
            assert!(w[1] > w[0]);
        }

        let segs = extract_contiguous_segments(&pos_a);
        assert!(segs.len() >= 2);
        for (s, e) in segs {
            assert!(e - s >= 2, "Every witness segment must have length >= 2");
        }
    }

    #[test]
    fn test_streaming_engine_enforces_capacity_and_s256_invariance_over_41_bytes() {
        let cfg = ModelConfig {
            initial_mem_rows: 10,
            max_mem_rows: 64,
            ..ModelConfig::default()
        };
        let model_a = PhisharpModel::new(cfg, 77);
        let model_b = PhisharpModel::new(cfg, 77);
        let mut engine_a = AbductiveEngine::new(model_a);
        let mut engine_b = AbductiveEngine::new(model_b);

        let stream = b"ABCDEFGHABCDEFGHABCDEFGHABCDEFGHABCDEFGHA";
        let mut rng = Rng::from_seed(909);
        let perm_stream = permute_bytes(stream, &mut rng);

        for (&ba, &bb) in stream.iter().zip(perm_stream.iter()) {
            let ta = engine_a.observe_byte(ba).clone();
            let tb = engine_b.observe_byte(bb).clone();
            assert!(ta.active_width <= ta.literal_capacity);
            assert_eq!(ta.witness_positions, tb.witness_positions);
            assert!((ta.relational_f1 - tb.relational_f1).abs() < 1e-5);
            assert!((ta.incremental_f1 - tb.incremental_f1).abs() < 1e-5);
        }

        let ca = engine_a.conclusion.as_ref().unwrap();
        let cb = engine_b.conclusion.as_ref().unwrap();
        for (va, vb) in ca.operator.data.iter().zip(cb.operator.data.iter()) {
            assert!((va - vb).abs() < 1e-5);
        }
    }
}
