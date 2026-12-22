use crate::config::{A, Arch};
use crate::mat::{Mat, Real};
use crate::ram::Ram;
use std::rc::Rc;
#[derive(Clone, Debug, Default)]
pub struct ObsMem {
    symbols: Vec<u8>,
    trace: Vec<u8>,
    rows: usize,
    seen: usize,
    saturated: bool,
}
impl ObsMem {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn h_len(&self) -> usize {
        self.seen
    }
    pub fn h_obs(&self) -> usize {
        self.trace.len()
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn c_sym(&self) -> usize {
        self.symbols.len()
    }
    pub fn saturated(&self) -> bool {
        self.saturated
    }
    pub fn sufficient(&self, eos: bool) -> bool {
        let least = if eos { 3 } else { 2 };
        !self.saturated && self.rows.min(self.h_obs()) >= least
    }
    pub fn absorb(&mut self, delta: &[u8], ram: &Ram, other: u64) {
        for &x in delta {
            self.seen += 1;
            if !self.saturated {
                self.write(x, ram, other);
            }
        }
    }
    fn write(&mut self, x: u8, ram: &Ram, other: u64) {
        let hit = self.symbols.iter().position(|&s| s == x);
        let c = self.symbols.len() + usize::from(hit.is_none());
        let full = self.trace.len() == self.rows;
        let step = if full { self.rows.max(1).min(ram.obs_room(self.rows, c, other)) } else { 0 };
        let rows = self.rows + step;
        let fits = self.trace.len() < rows && ram.fits(ram.obs(rows, c).saturating_add(other));
        if (full || hit.is_none()) && !fits {
            self.saturated = true;
            return;
        }
        if hit.is_none() {
            self.symbols.push(x);
        }
        self.trace.reserve_exact(step);
        self.rows = rows;
        self.trace.push(hit.unwrap_or(c - 1) as u8);
    }
    pub fn view(&self) -> View<'_> {
        View { trace: &self.trace, symbols: &self.symbols }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    trace: &'a [u8],
    symbols: &'a [u8],
}
impl<'a> View<'a> {
    pub fn len(&self) -> usize {
        self.trace.len()
    }
    pub fn is_empty(&self) -> bool {
        self.trace.is_empty()
    }
    pub fn c_sym(&self) -> usize {
        self.symbols.len()
    }
    pub fn trace(&self) -> &'a [u8] {
        self.trace
    }
    pub fn prefix(self, len: usize) -> View<'a> {
        let trace = &self.trace[..len];
        let c = trace.iter().max().map_or(0, |&k| usize::from(k) + 1);
        View { trace, symbols: &self.symbols[..c] }
    }
    pub fn u(&self) -> Mat {
        let mut u = Mat::zeros(self.len(), self.c_sym());
        for (i, &k) in self.trace.iter().enumerate() {
            *u.at_mut(i, usize::from(k)) = 1.0;
        }
        u
    }
    pub fn b(&self) -> Mat {
        let mut b = Mat::zeros(self.c_sym(), A);
        for (k, &x) in self.symbols.iter().enumerate() {
            *b.at_mut(k, usize::from(x)) = 1.0;
        }
        b
    }
    pub fn gram(&self, i: usize, j: usize) -> Real {
        if self.trace[i] == self.trace[j] { 1.0 } else { 0.0 }
    }
    pub fn frequencies(&self) -> Vec<Real> {
        let mut p = vec![0.0; self.c_sym()];
        for &k in self.trace {
            p[usize::from(k)] += 1.0;
        }
        let h = self.len().max(1) as Real;
        p.iter_mut().for_each(|x| *x /= h);
        p
    }
    pub fn baseline(&self) -> Real {
        let top = self.frequencies().into_iter().fold(0.0, Real::max);
        let constant = if self.c_sym() == 1 { 1.0 - 1.0 / A as Real } else { 0.0 };
        1.0 - top + constant
    }
    pub fn symbols(&self) -> &'a [u8] {
        self.symbols
    }
}
pub fn probe_len(h: usize) -> usize {
    match h {
        0..=2 => h,
        _ => (3 * h / 4).clamp(2, h - 1),
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Mold {
    pub f: Vec<Mat>,
    pub q: Mat,
    pub s0: Mat,
    pub h_len: usize,
}
impl Mold {
    pub fn empty(k_f: usize, d: usize, h_len: usize) -> Self {
        Self { f: vec![Mat::zeros(0, 0); k_f], q: Mat::zeros(0, 0), s0: Mat::zeros(0, d), h_len }
    }
    pub fn trimmed(f: &[Rc<Mat>], q: &Mat, s0: &Mat, rho: usize, ell: usize, h_len: usize) -> Self {
    let block = |m: &Mat, r: usize, c: usize| Mat::from_fn(r, c, |i, j| m.at(i, j));
    Self {
        f: f.iter().map(|m| block(m, rho, rho)).collect(),
        q: block(q, rho, ell),
        s0: block(s0, rho, s0.c),
        h_len,
        }
    }
    pub fn rho(&self) -> usize {
        self.s0.r
    }
    pub fn ell(&self) -> usize {
        self.q.c
    }
}
#[derive(Clone, Debug)]
pub struct Memory {
    pub obs: ObsMem,
    pub rel: Mold,
}
impl Memory {
    pub fn new(arch: Arch) -> Self {
        Self { obs: ObsMem::new(), rel: Mold::empty(arch.k_f, arch.d, 0) }
    }
    pub fn kappa(&self) -> (usize, usize, usize) {
        (self.obs.rows(), self.rel.rho(), self.rel.ell())
    }
}
