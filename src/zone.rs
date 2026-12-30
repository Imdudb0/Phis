use crate::moule::Conclusion;
use crate::obs::Obs;
pub struct Matrix {
    pub trace: Obs,
    pub cap_verif: usize,      // portée de vérification (passive)
    pub cap_bind: usize,       // slots bindables : départ NUL, croît par accumulation
    pub bind_per_accum: usize, // biais d'ingénierie déclaré (§0, à mesurer)
    pub ram_limit: usize,
    pub candidates: Vec<Conclusion>,
    pub current: Option<Conclusion>,
}
impl Matrix {
    pub fn new(ram_limit: usize, bind_per_accum: usize) -> Self {
        Matrix { trace: Obs::new(), cap_verif: 0, cap_bind: 0, bind_per_accum,
                 ram_limit, candidates: Vec::new(), current: None }
    }
    pub fn accumulate(&mut self, delta: &[u8]) -> usize {
        let room = self.ram_limit.saturating_sub(self.trace.len());
        let k = delta.len().min(room);
        for &b in &delta[..k] { self.trace.push(b); }
        self.cap_verif = self.trace.len();
        if k > 0 {
            self.cap_bind = self.cap_bind.saturating_add(self.bind_per_accum).min(self.ram_limit);
        }
        k
    }
    pub fn reset(&mut self) {
        self.trace = Obs::new(); self.cap_verif = 0; self.cap_bind = 0;
        self.candidates.clear(); self.current = None;
    }
}