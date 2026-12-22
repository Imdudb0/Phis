//! Budget B_RAM et comptage des octets stockés (§2.0, §3.0(3), §4.0(3)).

use crate::config::{Arch, RamLayout};

/// B_RAM quand ni `PHISHARP_RAM` ni `/proc/meminfo` ne la donnent.
const FALLBACK: u64 = 1 << 30;

#[derive(Clone, Copy, Debug)]
pub struct Ram {
    pub limit: u64,
    pub layout: RamLayout,
    pub arch: Arch,
}

impl Ram {
    fn widths(&self) -> (u64, u64, u64) {
        let RamLayout { bin, flt, idx, .. } = self.layout;
        (bin.into(), flt.into(), idx.into())
    }

    /// H(B_RAM − total + ½) : l'égalité exacte est admise.
    pub fn fits(&self, total: u64) -> bool {
        total <= self.limit
    }

    /// β_obs : un indice par ligne de U et de B, cinq compteurs.
    pub fn obs(&self, rows: usize, c_sym: usize) -> u64 {
        let (bin, _, idx) = self.widths();
        bin * (rows as u64 + c_sym as u64) + 5 * idx
    }

    /// Plus grand Δr tel que β_obs(r + Δr, c) + other ≤ B_RAM.
    pub fn obs_room(&self, rows: usize, c_sym: usize, other: u64) -> usize {
        let used = self.obs(rows, c_sym).saturating_add(other);
        let room = self.limit.saturating_sub(used) / self.widths().0;
        usize::try_from(room).unwrap_or(usize::MAX)
    }

    /// β_rel(r, c) = flt·(K_F r² + r(c + d)) + idx
    pub fn rel(&self, r: usize, c: usize) -> u64 {
        let (_, flt, idx) = self.widths();
        let (r, c) = (r as u64, c as u64);
        let squares = r.saturating_mul(r).saturating_mul(self.arch.k_f as u64);
        let cells = squares.saturating_add(r.saturating_mul(c + self.arch.d as u64));
        cells.saturating_mul(flt).saturating_add(idx)
    }

    /// β_snap(ρ, ℓ) : M^rel, C, ℛ et le résumé du Moule.
    pub fn snap(&self, rho: usize, ell: usize) -> u64 {
        let (bin, flt, idx) = self.widths();
        let kept = (self.arch.d_abs + self.arch.d_h + 7) as u64;
        self.rel(rho, ell) + bin * (ell as u64 + 1) + flt * kept + 2 * idx
    }

    /// β_best(ρ, ℓ) : le registre unique d'AbdLoop_Θ, résumé compris.
    pub fn best(&self, rho: usize, ell: usize) -> u64 {
        let (bin, flt, _) = self.widths();
        let summary = flt * (self.arch.d_h + 7) as u64;
        self.rel(rho, ell) + bin * ell as u64 + summary
    }

    /// Arbitrage de 𝒢_Θ (§3.0(3)) : premier incrément admissible parmi
    /// (Δr, Δc), (Δr, 0), (0, Δc), (Δr_max, 0), (0, Δc_max) ;
    /// `rem` est le budget restant pour le tampon β_rel.
    pub fn growth(&self, size: (usize, usize), step: (usize, usize), rem: u64) -> (usize, usize) {
        let ((r, c), (dr, dc)) = (size, step);
        let ok = |a: usize, b: usize| self.rel(r + a, c + b) <= rem;
        for (a, b) in [(dr, dc), (dr, 0), (0, dc)] {
            if a + b > 0 && ok(a, b) {
                return (a, b);
            }
        }
        match (1..dr).rev().find(|&a| ok(a, 0)) {
            Some(a) => (a, 0),
            None => (0, (1..dc).rev().find(|&b| ok(0, b)).unwrap_or(0)),
        }
    }
}

/// « 65536 », « 64M », « 2G ».
pub fn parse_size(text: &str) -> Option<u64> {
    let text = text.trim();
    let shift = match text.chars().last()? {
        'K' | 'k' => 10,
        'M' | 'm' => 20,
        'G' | 'g' => 30,
        _ => 0,
    };
    let digits = if shift == 0 { text } else { &text[..text.len() - 1] };
    digits.trim().parse::<u64>().ok()?.checked_mul(1 << shift)
}

/// B_RAM, la CLI n'ayant pas de drapeau (correction M2) : `PHISHARP_RAM`,
/// sinon la moitié de `MemAvailable`, sinon 1 Gio.
pub fn detect_limit() -> Result<u64, String> {
    if let Ok(text) = std::env::var("PHISHARP_RAM") {
        return parse_size(&text).ok_or_else(|| format!("PHISHARP_RAM invalide : {text}"));
    }
    let kib = std::fs::read_to_string("/proc/meminfo").ok().and_then(|info| {
        let value = info.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?;
        value.split_whitespace().next()?.parse::<u64>().ok()
    });
    Ok(kib.map_or(FALLBACK, |kib| kib.saturating_mul(512)))
}