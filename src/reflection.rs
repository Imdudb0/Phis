use crate::config::Arch;
use crate::mat::Mat;
use crate::nn;
use crate::output::Conclusion;
use crate::tape::{Tape, Var};
use crate::theta::Mlp;
use crate::verification::Frozen;

/// Snap_{t−1} : B et U restent dans M^obs, écrite en ajout seul.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub seen: usize,
    pub symbols: usize,
    pub conclusion: Conclusion,
    pub embedding: Mat,
}

impl Snapshot {
    pub fn initial(arch: Arch) -> Self {
        Self {
            seen: 0,
            symbols: 0,
            conclusion: Conclusion::empty(arch, 0),
            embedding: Mat::zeros(1, arch.d_abs),
        }
    }

    /// Conjecture gelée pour `verification::survive` (à n'appeler que si α = 1).
    pub fn freeze(&self, t: &Tape, symbols: &[u8]) -> Frozen {
        Frozen {
            pointers: t.constant(self.conclusion.pointers(symbols)),
            summary: t.constant(Mat::row_vec(&self.conclusion.summary)),
            embedding: t.constant(self.embedding.clone()),
            ell: self.conclusion.bytes.len(),
            seen: self.seen,
            symbols: self.symbols,
        }
    }
}

/// ℓ_t = g_rev · tanh(MLP_les(sg δ_t)) ; `None` vaut ℓ = 0.
pub fn reflect(t: &Tape, p: &Mlp<Var>, diagnostic: Var, revise: bool) -> Option<Var> {
    revise.then(|| t.tanh(nn::mlp(t, p, t.detach(diagnostic))))
}