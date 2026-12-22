use std::rc::Rc;

use crate::config::Arch;
use crate::mat::{Mat, Real};
use crate::memory::Mold;
use crate::projection::Candidate;
use crate::tape::{Tape, argmax};
use crate::verification::{Report, Verdict};

/// Registre unique d'AbdLoop_Θ, détaché de la bande.
#[derive(Clone, Debug)]
pub struct Best {
    pub pointers: Vec<u8>,
    pub mold: Mold,
    pub summary: Vec<Real>,
    pub score: Real,
    pub emit: bool,
}

impl Best {
    fn capture(t: &Tape, k: &Candidate, report: &Report, emit: bool, h_len: usize) -> Self {
        let hard = t.value(k.pointers);
        let f: Vec<Rc<Mat>> = k.f.iter().map(|&v| t.value(v)).collect();
        Self {
            pointers: (0..k.ell)
                .map(|j| argmax(hard.row(j), |_| true).unwrap_or(0) as u8)
                .collect(),
            mold: Mold::trimmed(&f, &t.value(k.q), &t.value(k.s0), k.rho, k.ell, h_len),
            summary: t.value(report.summary).d.clone(),
            score: report.score,
            emit,
        }
    }
}

/// g_upd (§3.1.1) : admissible, strictement meilleur, budget accordé par `fits(ρ, ℓ)`.
pub fn retain(
    slot: &mut Option<Best>,
    t: &Tape,
    tracks: &[Candidate],
    verdict: &Verdict,
    h_len: usize,
    fits: impl FnOnce(usize, usize) -> bool,
) {
    let (k, report) = (&tracks[verdict.winner], &verdict.reports[verdict.winner]);
    let better = slot.as_ref().is_none_or(|b| report.score > b.score);
    if report.admissible && better && fits(k.rho, k.ell) {
        *slot = Some(Best::capture(t, k, report, verdict.emit, h_len));
    }
}

/// C_t, M_t^rel et le résumé μ gelé avec eux.
#[derive(Clone, Debug, PartialEq)]
pub struct Conclusion {
    pub bytes: Vec<u8>,
    pub mold: Mold,
    pub summary: Vec<Real>,
}

impl Conclusion {
    pub fn empty(arch: Arch, h_len: usize) -> Self {
        Self { bytes: Vec::new(), mold: Mold::empty(arch.k_f, arch.d, h_len), summary: Vec::new() }
    }

    /// α = 1.
    pub fn active(&self) -> bool {
        !self.bytes.is_empty()
    }

    /// C̃ = C Bᵀ sur les symboles courants (ordre de première apparition).
    pub fn pointers(&self, symbols: &[u8]) -> Mat {
        Mat::from_fn(self.bytes.len(), symbols.len(), |j, k| {
            if self.bytes[j] == symbols[k] { 1.0 } else { 0.0 }
        })
    }
}

/// Out_Θ : invoqué une seule fois, sans poids propre ; Σ(C) ⊆ Σ(E) par construction.
pub fn emit(best: Option<Best>, symbols: &[u8], arch: Arch, h_len: usize) -> Conclusion {
    match best {
        Some(b) if b.emit => Conclusion {
            bytes: b.pointers.iter().map(|&k| symbols[usize::from(k)]).collect(),
            mold: b.mold,
            summary: b.summary,
        },
        _ => Conclusion::empty(arch, h_len),
    }
}