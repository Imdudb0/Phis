//! M_t : la mémoire matricielle, modifiée en ligne et vide à chaque `ask`.
//!
//! Les lignes de B et de U sont one-hot : seul l'indice du 1 est stocké,
//! et les matrices denses du spec sont restituées à la demande.

use crate::config::{A, Arch};
use crate::mat::{Mat, Real};
use crate::ram::Ram;

/// M^obs (§2.1), écrite en ajout seul par W_pass, qui n'a aucun poids.
#[derive(Clone, Debug, Default)]
pub struct ObsMem {
    /// B : la ligne k est e_{symbols[k]}, par ordre de première apparition.
    symbols: Vec<u8>,
    /// U : la ligne τ est e_{trace[τ]}.
    trace: Vec<u8>,
    /// r^obs : lignes allouées.
    rows: usize,
    /// h^len : octets reçus, mémorisés ou non.
    seen: usize,
    /// o^ram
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

    /// γ_t^eff (§3.0(4)) : assez de perception mémorisée pour abduire.
    pub fn sufficient(&self, eos: bool) -> bool {
        let least = if eos { 3 } else { 2 };
        !self.saturated && self.rows.min(self.h_obs()) >= least
    }

    /// W_pass sur ΔX_t ; `other` : octets réservés hors de M^obs.
    pub fn absorb(&mut self, delta: &[u8], ram: &Ram, other: u64) {
        for &x in delta {
            self.seen += 1;
            if !self.saturated {
                self.write(x, ram, other);
            }
        }
    }

    fn write(&mut self, x: u8, ram: &Ram, other: u64) {
        // u = B·x ; ν = H(½ − 1ᵀu)
        let hit = self.symbols.iter().position(|&s| s == x);
        let c = self.symbols.len() + usize::from(hit.is_none());
        let full = self.trace.len() == self.rows;
        // 0 → 1 → 2 → 4 → 8…, dans la limite de la RAM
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

    /// Toute la perception mémorisée.
    pub fn view(&self) -> View<'_> {
        View { trace: &self.trace, symbols: &self.symbols }
    }
}

/// Préfixe de M^obs : rien au-delà de sa longueur n'est accessible. Il sert
/// la sonde causale s_t et la vue t−1 sans rien dupliquer.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    trace: &'a [u8],
    symbols: &'a [u8],
}

impl<'a> View<'a> {
    /// h : octets visibles.
    pub fn len(&self) -> usize {
        self.trace.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trace.is_empty()
    }

    pub fn c_sym(&self) -> usize {
        self.symbols.len()
    }

    /// Indices des lignes de U.
    pub fn trace(&self) -> &'a [u8] {
        self.trace
    }

    /// Les `len` premiers octets. Par l'ordre de première apparition, leurs
    /// symboles sont les premières lignes de B.
    pub fn prefix(self, len: usize) -> View<'a> {
        let trace = &self.trace[..len];
        let c = trace.iter().max().map_or(0, |&k| usize::from(k) + 1);
        View { trace, symbols: &self.symbols[..c] }
    }

    /// U (h × c)
    pub fn u(&self) -> Mat {
        let mut u = Mat::zeros(self.len(), self.c_sym());
        for (i, &k) in self.trace.iter().enumerate() {
            *u.at_mut(i, usize::from(k)) = 1.0;
        }
        u
    }

    /// B (c × A)
    pub fn b(&self) -> Mat {
        let mut b = Mat::zeros(self.c_sym(), A);
        for (k, &x) in self.symbols.iter().enumerate() {
            *b.at_mut(k, usize::from(x)) = 1.0;
        }
        b
    }

    /// G_ij = u_i·u_j = 1[x_i = x_j]
    pub fn gram(&self, i: usize, j: usize) -> Real {
        if self.trace[i] == self.trace[j] { 1.0 } else { 0.0 }
    }

    /// p̂ = Uᵀ1 / h
    pub fn frequencies(&self) -> Vec<Real> {
        let mut p = vec![0.0; self.c_sym()];
        for &k in self.trace {
            p[usize::from(k)] += 1.0;
        }
        let h = self.len().max(1) as Real;
        p.iter_mut().for_each(|x| *x /= h);
        p
    }

    /// e_base (§2.8.1), S_A-invariante : erreur de la réponse majoritaire,
    /// relevée de 1 − 1/A sur un flux constant.
    pub fn baseline(&self) -> Real {
        let top = self.frequencies().into_iter().fold(0.0, Real::max);
        let constant = if self.c_sym() == 1 { 1.0 - 1.0 / A as Real } else { 0.0 };
        1.0 - top + constant
    }
}

/// s_t = min(h − 1, max(2, ⌊3h/4⌋)) (§2.8.2) ; s = h sans queue (h ≤ 2).
pub fn probe_len(h: usize) -> usize {
    match h {
        0..=2 => h,
        _ => (3 * h / 4).clamp(2, h - 1),
    }
}

/// M^rel : le Moule (F, Q, S_0, h^len), sans aucune identité d'octet (§1.4).
#[derive(Clone, Debug, PartialEq)]
pub struct Mold {
    /// K_F opérateurs ρ × ρ.
    pub f: Vec<Mat>,
    /// ρ × ℓ
    pub q: Mat,
    /// ρ × d
    pub s0: Mat,
    pub h_len: usize,
}

impl Mold {
    pub fn empty(k_f: usize, d: usize, h_len: usize) -> Self {
        Self { f: vec![Mat::zeros(0, 0); k_f], q: Mat::zeros(0, 0), s0: Mat::zeros(0, d), h_len }
    }

    /// Découpage aux étendues actives (J_{ρ,r}, J_{ℓ,c} du §2.5).
    pub fn trimmed(f: &[Mat], q: &Mat, s0: &Mat, rho: usize, ell: usize, h_len: usize) -> Self {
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

/// M_t = (M^obs, M^rel)
#[derive(Clone, Debug)]
pub struct Memory {
    pub obs: ObsMem,
    pub rel: Mold,
}

impl Memory {
    /// M_0 = (∅, ∅)
    pub fn new(arch: Arch) -> Self {
        Self { obs: ObsMem::new(), rel: Mold::empty(arch.k_f, arch.d, 0) }
    }

    /// κ(M_t) = (r^obs, r^rel, c^rel)
    pub fn kappa(&self) -> (usize, usize, usize) {
        (self.obs.rows(), self.rel.rho(), self.rel.ell())
    }
}