#![forbid(unsafe_code)]
use crate::abductor::{AbductiveConclusion, MoldReport, PhisharpModel};
use crate::memory::DynamicMatrixMemory;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConjectureTransition {
    InitialConjecture,
    RetainedConjecture,
    RevisedConjecture,
}

#[derive(Clone, Debug)]
pub struct ConjectureEvent {
    pub observed_len: usize,
    pub window_start: usize,
    pub window_end: usize,
    pub calculated_capacity: usize,
    pub effective_memory_rank: f32,
    pub transition: ConjectureTransition,
    pub relational_accuracy: f32,
    pub relational_f1: f32,
    pub mold_regenerates: bool,
    pub still_conjecture: bool,
}

#[derive(Clone, Debug)]
pub struct AbductionOutcome {
    pub conclusion: AbductiveConclusion,
    pub final_mold_report: MoldReport,
    pub total_perceived_len: usize,
    pub initial_memory_capacity: usize,
    pub final_memory_capacity: usize,
    pub final_memory_rows: usize,
    pub equivalence_classes: usize,
    pub history: Vec<ConjectureEvent>,
}

pub struct StreamingAbductionEngine<'a> {
    model: &'a PhisharpModel,
    memory: DynamicMatrixMemory,
    initial_capacity: usize,
    buffer: Vec<u8>,
    last_verified_len: usize,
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
                conc.anchor_offset = win_start;
                let cap_after = self.memory.literal_capacity;
                let report = self.model.verify_conclusion(&conc, full_effect);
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
                let check_report = self.model.verify_conclusion_since(
                    &prev_conc,
                    full_effect,
                    self.last_verified_len,
                );
                let cap_now = self.memory.literal_capacity;
                let capacity_exceeded = n > cap_now;
                let must_remain_conjecture = !self.eof_reached || capacity_exceeded;
                if check_report.regenerates_effect {
                    prev_conc.is_conjecture = must_remain_conjecture;
                    self.history.push(ConjectureEvent {
                        observed_len: n,
                        window_start: prev_conc.anchor_offset,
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
                    let mut revised =
                        self.model
                            .abduce_with_memory(active_slice, &mut self.memory, true);
                    revised.anchor_offset = win_start;
                    let cap_after = self.memory.literal_capacity;
                    let rev_report = self.model.verify_conclusion(&revised, full_effect);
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
        self.last_verified_len = n;
    }

    pub fn process_progressive_effect(
        model: &'a PhisharpModel,
        effect: &[u8],
    ) -> Result<AbductionOutcome, String> {
        if effect.is_empty() {
            return Err("Perceived effect is empty (0 bytes): nothing to abduce.".to_string());
        }
        let mut engine = Self::new(model);
        let n = effect.len();
        let init_cap = engine.current_capacity().max(2);
        let initial_w = n.min(init_cap);
        let mut cursor = initial_w;
        engine.push_perception(&effect[..cursor], cursor == n);
        while cursor < n {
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