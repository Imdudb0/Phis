#![forbid(unsafe_code)]

use crate::abductor::{AbductiveConclusion, MoldReport, PhisharpModel};
use crate::memory::DynamicMatrixMemory;
use crate::Tensor;

/// Action taken by the streaming abductive engine when perception expands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConjectureTransition {
    /// Initial hypothesis observation and first conjecture formed.
    InitialConjecture,
    /// Existing conjecture's projected Mold still regenerates the widened effect.
    RetainedConjecture,
    /// Existing conjecture's projected Mold failed on the widened effect -> revised conjecture.
    RevisedConjecture,
}

/// Trace of a single widening/streaming perception step, including the live calculated
/// literal capacity W_cap(M) derived from the online Matrix Memory M.
#[derive(Clone, Debug)]
pub struct ConjectureEvent {
    pub observed_len: usize,
    pub window_start: usize,
    pub window_end: usize,
    /// Literal single-shot capacity W_cap(M) calculated from M at this step.
    pub calculated_capacity: usize,
    /// Effective incoherent slot count r_eff(M) of the matrix memory.
    pub effective_memory_rank: f32,
    pub transition: ConjectureTransition,
    pub relational_accuracy: f32,
    pub relational_f1: f32,
    pub mold_regenerates: bool,
    pub still_conjecture: bool,
}

/// Complete abductive outcome over a perceived byte stream or file.
#[derive(Clone, Debug)]
pub struct AbductionOutcome {
    /// Final active conclusion (remains a conjecture whenever `is_conjecture == true`).
    pub conclusion: AbductiveConclusion,
    /// Mold verification report against the full perceived effect horizon.
    pub final_mold_report: MoldReport,
    /// Total length of the perceived effect in bytes.
    pub total_perceived_len: usize,
    /// Initial calculated capacity W_cap(M_0) before online adaptation.
    pub initial_memory_capacity: usize,
    /// Final calculated capacity W_cap(M_T) derived from the online matrix memory.
    pub final_memory_capacity: usize,
    /// Final matrix memory row count R(T).
    pub final_memory_rows: usize,
    /// Number of distinct equivalence classes observed in the stream (S_256 invariant).
    pub equivalence_classes: usize,
    /// Chronological trace of conjecture retention and revision events as the effect expanded.
    pub history: Vec<ConjectureEvent>,
}

pub struct StreamingAbductionEngine<'a> {
    model: &'a PhisharpModel,
    memory: DynamicMatrixMemory,
    initial_capacity: usize,
    buffer: Vec<u8>,
    last_verified_len: usize,
    consecutive_inc_failures: usize,
    current: Option<AbductiveConclusion>,
    latest_report: Option<MoldReport>,
    history: Vec<ConjectureEvent>,
    eof_reached: bool,
}

impl<'a> StreamingAbductionEngine<'a> {
    pub fn new(model: &'a PhisharpModel) -> Self {
        let memory = model.spawn_memory();
        let initial_capacity = memory.literal_capacity;
        Self {
            model,
            memory,
            initial_capacity,
            buffer: Vec::new(),
            last_verified_len: 0,
            consecutive_inc_failures: 0,
            current: None,
            latest_report: None,
            history: Vec::new(),
            eof_reached: false,
        }
    }

    pub fn current_capacity(&self) -> usize {
        self.memory.literal_capacity
    }

    pub fn push_perception(&mut self, chunk: &[u8], is_final_chunk: bool) {
        self.buffer.extend_from_slice(chunk);
        if is_final_chunk {
            self.eof_reached = true;
        }
        let n = self.buffer.len();
        if n == 0 {
            return;
        }

        let cap_before = self.memory.literal_capacity.max(1);
        let win_start = n.saturating_sub(cap_before);
        let active_slice = &self.buffer[win_start..n];
        let full_effect = &self.buffer[..n];

        match self.current.take() {
            None => {
                let mut conc =
                    self.model
                        .abduce_with_memory(active_slice, &mut self.memory, true);
                let cap_after = self.memory.literal_capacity;
                let report = self.model.verify_conclusion(&conc, full_effect);

                let capacity_exceeded = n > cap_after;
                let must_remain_conjecture = !self.eof_reached || capacity_exceeded;
                conc.is_conjecture = must_remain_conjecture || !report.regenerates_effect;

                self.consecutive_inc_failures = 0;
                self.history.push(ConjectureEvent {
                    observed_len: n,
                    window_start: win_start,
                    window_end: n,
                    calculated_capacity: cap_after,
                    effective_memory_rank: self.memory.effective_rank,
                    transition: ConjectureTransition::InitialConjecture,
                    relational_accuracy: report.relational_accuracy,
                    relational_f1: report.relational_f1,
                    mold_regenerates: report.regenerates_effect,
                    still_conjecture: conc.is_conjecture,
                });
                self.current = Some(conc);
                self.latest_report = Some(report);
            }
            Some(mut prev_conc) => {
                let check_report = self.model.verify_conclusion_since(
                    &prev_conc,
                    full_effect,
                    self.last_verified_len,
                );
                let cap_now = self.memory.literal_capacity;
                let capacity_exceeded = n > cap_now;
                let must_remain_conjecture = !self.eof_reached || capacity_exceeded;

                let threshold = self.model.config.mold_threshold;
                let global_ok = check_report.relational_accuracy >= threshold
                    && check_report.relational_f1 >= (threshold * 0.90);
                let absorb_isolated_glitch = !check_report.regenerates_effect
                    && global_ok
                    && self.consecutive_inc_failures == 0
                    && is_isolated_singleton_outlier(
                        &check_report.mold_probs,
                        full_effect,
                        self.last_verified_len,
                    );

                if check_report.regenerates_effect || absorb_isolated_glitch {
                    if check_report.regenerates_effect {
                        self.consecutive_inc_failures = 0;
                    } else {
                        self.consecutive_inc_failures += 1;
                    }
                    prev_conc.is_conjecture = must_remain_conjecture || !check_report.regenerates_effect;
                    self.history.push(ConjectureEvent {
                        observed_len: n,
                        window_start: win_start,
                        window_end: n,
                        calculated_capacity: cap_now,
                        effective_memory_rank: self.memory.effective_rank,
                        transition: ConjectureTransition::RetainedConjecture,
                        relational_accuracy: check_report.relational_accuracy,
                        relational_f1: check_report.relational_f1,
                        mold_regenerates: check_report.regenerates_effect,
                        still_conjecture: prev_conc.is_conjecture,
                    });
                    self.current = Some(prev_conc);
                    self.latest_report = Some(check_report);
                } else {
                    let mut revised =
                        self.model
                            .abduce_with_memory(active_slice, &mut self.memory, true);
                    let cap_after = self.memory.literal_capacity;
                    let rev_report = self.model.verify_conclusion(&revised, full_effect);
                    let cap_exceeded_after = n > cap_after;
                    let must_stay_conj_after = !self.eof_reached || cap_exceeded_after;
                    revised.is_conjecture =
                        must_stay_conj_after || !rev_report.regenerates_effect;

                    self.consecutive_inc_failures = 0;
                    self.history.push(ConjectureEvent {
                        observed_len: n,
                        window_start: win_start,
                        window_end: n,
                        calculated_capacity: cap_after,
                        effective_memory_rank: self.memory.effective_rank,
                        transition: ConjectureTransition::RevisedConjecture,
                        relational_accuracy: rev_report.relational_accuracy,
                        relational_f1: rev_report.relational_f1,
                        mold_regenerates: rev_report.regenerates_effect,
                        still_conjecture: revised.is_conjecture,
                    });
                    self.current = Some(revised);
                    self.latest_report = Some(rev_report);
                }
            }
        }
        self.last_verified_len = n;
    }

    /// Processes a complete perceived effect buffer progressively as a widening stream,
    /// paced by the agent's live calculated matrix memory capacity W_cap(M).
    pub fn process_progressive_effect(
        model: &'a PhisharpModel,
        effect: &[u8],
    ) -> Result<AbductionOutcome, String> {
        if effect.is_empty() {
            return Err("Perceived effect is empty (0 bytes): nothing to abduce.".to_string());
        }
        let mut engine = Self::new(model);
        let n = effect.len();
        // Start within the initial calculated capacity W_cap(M_0)
        let init_cap = engine.current_capacity().max(2);
        let initial_w = n.min(init_cap);
        let mut cursor = initial_w;
        engine.push_perception(&effect[..cursor], cursor == n);

        while cursor < n {
            // Step width adapts dynamically to the newly calculated capacity W_cap(M)
            let stride = (engine.current_capacity() / 2).max(2);
            let next_cursor = (cursor + stride).min(n);
            engine.push_perception(&effect[cursor..next_cursor], next_cursor == n);
            cursor = next_cursor;
        }
        engine.finalize()
    }

    pub fn finalize(self) -> Result<AbductionOutcome, String> {
        let conclusion = self
            .current
            .ok_or_else(|| "No perception was processed".to_string())?;
        let final_mold_report = self
            .latest_report
            .ok_or_else(|| "No Mold verification report available".to_string())?;
        let equivalence_classes = count_equivalence_classes(&self.buffer);
        Ok(AbductionOutcome {
            conclusion,
            final_mold_report,
            total_perceived_len: self.buffer.len(),
            initial_memory_capacity: self.initial_capacity,
            final_memory_capacity: self.memory.literal_capacity,
            final_memory_rows: self.memory.matrix.rows,
            equivalence_classes,
            history: self.history,
        })
    }
}

/// Counts distinct byte values in `bytes` (invariant under all permutations pi in S_256).
pub fn count_equivalence_classes(bytes: &[u8]) -> usize {
    let mut seen = [false; 256];
    let mut count = 0usize;
    for &b in bytes {
        if !seen[b as usize] {
            seen[b as usize] = true;
            count += 1;
        }
    }
    count
}

fn is_isolated_singleton_outlier(
    mold_probs: &Tensor,
    target_effect: &[u8],
    prev_len: usize,
) -> bool {
    let n = target_effect.len();
    if prev_len == 0 || prev_len >= n {
        return false;
    }
    let mut faulty_positions = 0usize;
    let mut single_fault_pos = 0usize;
    for t in prev_len..n {
        let mut has_mismatch = false;
        for j in 0..n {
            if t == j {
                continue;
            }
            let pred_bin = mold_probs.get(t, j) >= 0.5;
            let true_bin = target_effect[t] == target_effect[j];
            if pred_bin != true_bin {
                has_mismatch = true;
                break;
            }
        }
        if has_mismatch {
            faulty_positions += 1;
            single_fault_pos = t;
            if faulty_positions > 1 {
                return false;
            }
        }
    }
    if faulty_positions != 1 {
        return false;
    }
    let sym = target_effect[single_fault_pos];
    let class_size = target_effect.iter().filter(|&&b| b == sym).count();
    class_size == 1
}