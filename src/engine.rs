#![forbid(unsafe_code)]

use crate::abductor::{AbductiveConclusion, MoldReport, PhisharpModel};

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

/// Trace of a single widening/streaming perception step.
#[derive(Clone, Debug)]
pub struct ConjectureEvent {
    pub observed_len: usize,
    pub window_start: usize,
    pub window_end: usize,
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
    /// Literal row capacity W_cap of the agent's online matrix memory.
    pub memory_capacity: usize,
    /// Number of distinct equivalence classes observed in the stream (S_256 invariant).
    pub equivalence_classes: usize,
    /// Chronological trace of conjecture retention and revision events as the effect expanded.
    pub history: Vec<ConjectureEvent>,
}

/// Continuous perception & conjecture engine.
///
/// Enforces the core epistemic rules of Phisharp:
/// - While perception is incomplete (or exceeds the literal matrix memory capacity W_cap),
///   every drawn conclusion remains strictly a **Conjecture**.
/// - Whenever the effect expands, the agent tests whether its current conjecture's
///   referentially projected Mold still regenerates the expanded effect.
/// - The instant the Mold no longer regenerates the expanded effect, the conjecture changes.
pub struct StreamingAbductionEngine<'a> {
    model: &'a PhisharpModel,
    buffer: Vec<u8>,
    current: Option<AbductiveConclusion>,
    latest_report: Option<MoldReport>,
    history: Vec<ConjectureEvent>,
    eof_reached: bool,
}

impl<'a> StreamingAbductionEngine<'a> {
    pub fn new(model: &'a PhisharpModel) -> Self {
        Self {
            model,
            buffer: Vec::new(),
            current: None,
            latest_report: None,
            history: Vec::new(),
            eof_reached: false,
        }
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

        let w_cap = self.model.config.w_cap;
        let capacity_exceeded = n > w_cap;
        // A conclusion remains a conjecture if:
        // 1. The stream is still open (!eof_reached), OR
        // 2. The real effect width exceeds the agent's literal single-shot capacity (n > w_cap).
        let must_remain_conjecture = !self.eof_reached || capacity_exceeded;

        // Active window of length <= W_cap (literal matrix memory bound)
        let win_start = n.saturating_sub(w_cap);
        let active_slice = &self.buffer[win_start..n];

        // Verification horizon: up to 2 * W_cap recent effect bytes so Mold projection tests
        // relational regeneration across widening horizons while bounding O(L^2) cost.
        let verify_start = n.saturating_sub(w_cap * 2);
        let verify_slice = &self.buffer[verify_start..n];

        match self.current.take() {
            None => {
                // First perception: observe hypotheses and form initial conjecture
                let mut conc = self.model.abduce_window(active_slice, true);
                let report = self.model.verify_conclusion(&conc, verify_slice);
                conc.is_conjecture = must_remain_conjecture || !report.regenerates_effect;

                self.history.push(ConjectureEvent {
                    observed_len: n,
                    window_start: win_start,
                    window_end: n,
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
                if check_report.regenerates_effect {
                    // Existing conjecture still explains the widened effect -> retain it
                    prev_conc.is_conjecture = must_remain_conjecture;
                    self.history.push(ConjectureEvent {
                        observed_len: n,
                        window_start: win_start,
                        window_end: n,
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
                    let mut revised = self.model.abduce_window(active_slice, true);
                    let rev_report = self.model.verify_conclusion(&revised, verify_slice);
                    revised.is_conjecture =
                        must_remain_conjecture || !rev_report.regenerates_effect;

                    self.history.push(ConjectureEvent {
                        observed_len: n,
                        window_start: win_start,
                        window_end: n,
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

    /// Processes a complete perceived effect buffer progressively as a widening stream
    /// so that conjecture formation, Mold verification on widening effects, and revisions
    /// are explicitly exercised across the entire effect.
    pub fn process_progressive_effect(
        model: &'a PhisharpModel,
        effect: &[u8],
    ) -> Result<AbductionOutcome, String> {
        if effect.is_empty() {
            return Err("Perceived effect is empty (0 bytes): nothing to abduce.".to_string());
        }

        let mut engine = Self::new(model);
        let n = effect.len();
        let w_cap = model.config.w_cap;

        // Progressive widening step size
        let initial_w = n.min(4.max(w_cap / 4));
        let stride = 1.max(w_cap / 4);

        let mut cursor = initial_w;
        engine.push_perception(&effect[..cursor], cursor == n);

        while cursor < n {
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
            memory_capacity: self.model.config.w_cap,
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
