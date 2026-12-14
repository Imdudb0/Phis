#![forbid(unsafe_code)]

use crate::abductor::{AbductiveConclusion, MoldReport, PhisharpModel};
use crate::memory::DynamicMatrixMemory;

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
    /// Effective spectral orthogonal rank r_eff(M) of the matrix memory.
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
    /// Mold verification report against the latest verified effect horizon.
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

/// Continuous perception & conjecture engine with dynamic Matrix Memory capacity W_cap(M).
///
/// Enforces the core epistemic rules of Phisharp:
/// - The literal perception capacity W_cap(M) is computed directly from the effective
///   orthogonal rank of M and its neural capacity gate, and evolves dynamically online.
/// - While perception is incomplete (`!eof_reached`) OR real effect width exceeds the
///   agent's current calculated capacity (`n > W_cap(M)`), every drawn conclusion remains
///   strictly a **Conjecture**.
/// - Whenever the effect expands, the agent tests whether its current conjecture's
///   referentially projected Mold still regenerates the expanded effect.
/// - The instant the Mold no longer regenerates the expanded effect, the conjecture changes.
pub struct StreamingAbductionEngine<'a> {
    model: &'a PhisharpModel,
    memory: DynamicMatrixMemory,
    initial_capacity: usize,
    buffer: Vec<u8>,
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
            current: None,
            latest_report: None,
            history: Vec::new(),
            eof_reached: false,
        }
    }

    pub fn current_capacity(&self) -> usize {
        self.memory.literal_capacity
    }

    /// Feeds a new chunk of perceived bytes into the continuous stream.
    /// `is_final_chunk` indicates whether the perception stream has closed (EOF).
    pub fn push_perception(&mut self, chunk: &[u8], is_final_chunk: bool) {
        self.buffer.extend_from_slice(chunk);
        if is_final_chunk {
            self.eof_reached = true;
        }

        let n = self.buffer.len();
        if n == 0 {
            return;
        }

        // Current literal single-shot capacity calculated from M
        let cap_before = self.memory.literal_capacity;
        let win_start = n.saturating_sub(cap_before);
        let active_slice = &self.buffer[win_start..n];

        // Verification horizon up to 2 * cap_before recent effect bytes
        let verify_start = n.saturating_sub(cap_before * 2);
        let verify_slice = &self.buffer[verify_start..n];

        match self.current.take() {
            None => {
                // First perception: observe hypotheses, update M online, and form initial conjecture
                let mut conc =
                    self.model
                        .abduce_with_memory(active_slice, &mut self.memory, true);
                let cap_after = self.memory.literal_capacity;
                let report = self.model.verify_conclusion(&conc, verify_slice);

                let capacity_exceeded = n > cap_after;
                let must_remain_conjecture = !self.eof_reached || capacity_exceeded;
                conc.is_conjecture = must_remain_conjecture || !report.regenerates_effect;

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
                // Effect has expanded: re-verify whether the existing conjecture's Mold
                // still regenerates the widened effect!
                let check_report = self.model.verify_conclusion(&prev_conc, verify_slice);
                let cap_now = self.memory.literal_capacity;
                let capacity_exceeded = n > cap_now;
                let must_remain_conjecture = !self.eof_reached || capacity_exceeded;

                if check_report.regenerates_effect {
                    // Existing conjecture still explains the widened effect -> retain it
                    prev_conc.is_conjecture = must_remain_conjecture;
                    self.history.push(ConjectureEvent {
                        observed_len: n,
                        window_start: win_start,
                        window_end: n,
                        calculated_capacity: cap_now,
                        effective_memory_rank: self.memory.effective_rank,
                        transition: ConjectureTransition::RetainedConjecture,
                        relational_accuracy: check_report.relational_accuracy,
                        relational_f1: check_report.relational_f1,
                        mold_regenerates: true,
                        still_conjecture: prev_conc.is_conjecture,
                    });
                    self.current = Some(prev_conc);
                    self.latest_report = Some(check_report);
                } else {
                    // Mold no longer regenerates the widened effect -> conjecture MUST change!
                    let mut revised =
                        self.model
                            .abduce_with_memory(active_slice, &mut self.memory, true);
                    let cap_after = self.memory.literal_capacity;
                    let verify_after_start = n.saturating_sub(cap_after * 2);
                    let verify_after_slice = &self.buffer[verify_after_start..n];
                    let rev_report = self.model.verify_conclusion(&revised, verify_after_slice);

                    let cap_exceeded_after = n > cap_after;
                    let must_stay_conj_after = !self.eof_reached || cap_exceeded_after;
                    revised.is_conjecture =
                        must_stay_conj_after || !rev_report.regenerates_effect;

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
