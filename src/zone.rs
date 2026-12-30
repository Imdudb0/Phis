//! Mémoire matricielle : deux zones, deux capacités (§4).
//! Vide à chaque ask ; croissance dynamique bornée seulement par la RAM.

use crate::moule::Conclusion;
use crate::obs::Obs;

pub struct Matrix {
    /// Zone Trace : accumulation passive non-abductive. Réservoir de témoins.
    pub trace: Obs,
    /// Capacité bindable (rang de la zone Moules) = slots amorcis passivement (P6).
    /// Nulle au départ ; croît par accumulation ; le stockage alloué croît géométriquement.
    pub cap: usize,
    /// Seule borne : RAM (en octets de trace).
    pub ram_limit: usize,
    /// Zone Moules : candidats en compétition pré-émission, puis promotion unique (§8.1).
    pub candidates: Vec<Conclusion>,
    pub current: Option<Conclusion>,
}

impl Matrix {
    pub fn new(ram_limit: usize) -> Self {
        Matrix { trace: Obs::new(), cap: 0, ram_limit, candidates: Vec::new(), current: None }
    }

    /// Écriture passive. Retourne le nombre d'octets effectivement accumulés.
    pub fn accumulate(&mut self, delta: &[u8]) -> usize {
        let room = self.ram_limit.saturating_sub(self.trace.len());
        let k = delta.len().min(room);
        for &b in &delta[..k] { self.trace.push(b); }
        self.cap = self.trace.len();
        k
    }

    /// Vide intra-épisode (appelé à chaque ask). Les poids, eux, persistent ailleurs.
    pub fn reset(&mut self) {
        self.trace = Obs::new();
        self.cap = 0;
        self.candidates.clear();
        self.current = None;
    }
}