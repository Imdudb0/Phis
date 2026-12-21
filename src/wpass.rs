use crate::ALPHABET_SIZE;
use crate::config::RamLayout;

/// Erreur signalée uniquement lorsqu'une croissance de M_obs franchirait le budget B_RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamExhausted;

/// Matrice binaire compacte supportant à la fois le mode octet (1 o/él.)
/// et le mode bit-packed (1 bit/él., flag bit 0 de ram_elem_layout).
#[derive(Clone, Debug)]
pub struct BinMatrix {
    pub rows: usize,
    pub cols: usize,
    pub bitpack: bool,
    pub data: Vec<u8>,
}

impl BinMatrix {
    pub fn new(rows: usize, cols: usize, bitpack: bool) -> Self {
        let len = storage_len(rows.saturating_mul(cols), bitpack);
        Self {
            rows,
            cols,
            bitpack,
            data: vec![0u8; len],
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> u8 {
        debug_assert!(r < self.rows && c < self.cols);
        let idx = r * self.cols + c;
        if self.bitpack {
            (self.data[idx >> 3] >> (idx & 7)) & 1
        } else {
            self.data[idx] & 1
        }
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: u8) {
        debug_assert!(r < self.rows && c < self.cols);
        let idx = r * self.cols + c;
        if self.bitpack {
            let mask = 1u8 << (idx & 7);
            if (val & 1) != 0 {
                self.data[idx >> 3] |= mask;
            } else {
                self.data[idx >> 3] &= !mask;
            }
        } else {
            self.data[idx] = val & 1;
        }
    }

    pub fn resize_zero_pad(&mut self, new_rows: usize, new_cols: usize) {
        if new_rows == self.rows && new_cols == self.cols {
            return;
        }
        let mut next = BinMatrix::new(new_rows, new_cols, self.bitpack);
        let copy_r = self.rows.min(new_rows);
        let copy_c = self.cols.min(new_cols);
        if !self.bitpack {
            for r in 0..copy_r {
                let src = r * self.cols;
                let dst = r * new_cols;
                next.data[dst..dst + copy_c].copy_from_slice(&self.data[src..src + copy_c]);
            }
        } else {
            for r in 0..copy_r {
                for c in 0..copy_c {
                    if self.get(r, c) != 0 {
                        next.set(r, c, 1);
                    }
                }
            }
        }
        *self = next;
    }

    /// Renvoie le premier indice de colonne égal à 1 dans la ligne r.
    pub fn first_one_in_row(&self, r: usize) -> Option<usize> {
        for c in 0..self.cols {
            if self.get(r, c) != 0 {
                return Some(c);
            }
        }
        None
    }

    /// Applique une permutation pi in S_256 sur les colonnes (suppose cols == 256).
    pub fn permute_cols_sa(&mut self, perm: &[u8; ALPHABET_SIZE]) {
        assert_eq!(self.cols, ALPHABET_SIZE);
        let mut next = BinMatrix::new(self.rows, self.cols, self.bitpack);
        for r in 0..self.rows {
            if let Some(a) = self.first_one_in_row(r) {
                for c in 0..ALPHABET_SIZE {
                    if self.get(r, c) != 0 {
                        next.set(r, perm[c] as usize, 1);
                    }
                }
                let _ = a;
            }
        }
        *self = next;
    }
}

/// Vecteur binaire compact (mode octet ou bit-packed).
#[derive(Clone, Debug)]
pub struct BinVec {
    pub len: usize,
    pub bitpack: bool,
    pub data: Vec<u8>,
}

impl BinVec {
    pub fn new(len: usize, bitpack: bool) -> Self {
        Self {
            len,
            bitpack,
            data: vec![0u8; storage_len(len, bitpack)],
        }
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u8 {
        debug_assert!(idx < self.len);
        if self.bitpack {
            (self.data[idx >> 3] >> (idx & 7)) & 1
        } else {
            self.data[idx] & 1
        }
    }

    #[inline]
    pub fn set(&mut self, idx: usize, val: u8) {
        debug_assert!(idx < self.len);
        if self.bitpack {
            let mask = 1u8 << (idx & 7);
            if (val & 1) != 0 {
                self.data[idx >> 3] |= mask;
            } else {
                self.data[idx >> 3] &= !mask;
            }
        } else {
            self.data[idx] = val & 1;
        }
    }

    pub fn resize_zero_pad(&mut self, new_len: usize) {
        if new_len == self.len {
            return;
        }
        let target_bytes = storage_len(new_len, self.bitpack);
        if new_len < self.len && self.bitpack {
            self.data.resize(target_bytes, 0);
            let rem = new_len & 7;
            if rem != 0 && !self.data.is_empty() {
                let keep_mask = (1u8 << rem) - 1;
                let last = self.data.len() - 1;
                self.data[last] &= keep_mask;
            }
        } else {
            self.data.resize(target_bytes, 0);
        }
        self.len = new_len;
    }
}

#[inline]
fn storage_len(elems: usize, bitpack: bool) -> usize {
    if bitpack {
        (elems + 7) / 8
    } else {
        elems
    }
}

/// Mémoire d'observation passive M_t^{obs} = (E, U, u_obs, u_brk, b, n) (§2.1).
/// Strictement isolée de Eval (inaccessible par type dans eval_isolated).
#[derive(Clone, Debug)]
pub struct MObs {
    pub e_mat: BinMatrix, // c x 256 (lignes = colonnes temporelles/capacité)
    pub u_mat: BinMatrix, // r x c
    pub u_obs: BinVec,    // r
    pub u_brk: BinVec,    // r
    pub b_slot: usize,    // 0 = aucun slot ouvert, 1..=r = slot actif (b_slot - 1)
    pub n_seen: usize,    // nombre d'octets effectivement observés
    pub bitpack: bool,
}

impl MObs {
    pub fn empty(ram: &RamLayout) -> Self {
        let bp = ram.is_bitpacked();
        Self {
            e_mat: BinMatrix::new(0, ALPHABET_SIZE, bp),
            u_mat: BinMatrix::new(0, 0, bp),
            u_obs: BinVec::new(0, bp),
            u_brk: BinVec::new(0, bp),
            b_slot: 0,
            n_seen: 0,
            bitpack: bp,
        }
    }

    #[inline]
    pub fn r(&self) -> usize {
        self.u_mat.rows
    }

    #[inline]
    pub fn c(&self) -> usize {
        self.e_mat.rows
    }

    #[inline]
    pub fn bytes_used(&self, ram: &RamLayout) -> u64 {
        ram.beta_obs(self.r(), self.c())
    }

    /// Nombre de slots ayant effectivement reçu au moins un octet (invariant S_A).
    pub fn observed_slots(&self) -> usize {
        let mut cnt = 0usize;
        for i in 0..self.r() {
            if self.u_obs.get(i) != 0 {
                cnt += 1;
            }
        }
        cnt
    }

    /// Premier slot libre (u_obs == 0), s'il en existe un pré-alloué par G_Theta.
    fn first_unused_slot(&self) -> Option<usize> {
        for i in 0..self.r() {
            if self.u_obs.get(i) == 0 {
                return Some(i);
            }
        }
        None
    }

    /// Symbole observé à la colonne j (None si colonne de réserve vide).
    #[inline]
    pub fn symbol_at(&self, j: usize) -> Option<u8> {
        if j >= self.n_seen || j >= self.c() {
            return None;
        }
        self.e_mat.first_one_in_row(j).map(|a| a as u8)
    }

    /// Flux d'octets observés x_1..x_{n_seen} reconstruit depuis E_t (sans cache parallèle).
    pub fn observed_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.n_seen);
        for j in 0..self.n_seen {
            if let Some(a) = self.symbol_at(j) {
                out.push(a);
            }
        }
        out
    }

    /// Indice du slot (0-indexé) contenant la colonne observée j.
    pub fn slot_of_col(&self, j: usize) -> Option<usize> {
        for i in 0..self.r() {
            if self.u_mat.get(i, j) != 0 {
                return Some(i);
            }
        }
        None
    }

    /// Vecteur des bornes de rupture nu_j^{brk} pour j in 0..n_seen.
    /// Une colonne j porte nu_j = 1 si c'est la dernière colonne d'un slot marqué u_brk == 1.
    pub fn break_flags(&self) -> Vec<u8> {
        let mut flags = vec![0u8; self.n_seen];
        for i in 0..self.r() {
            if self.u_brk.get(i) != 0 {
                let mut last = None;
                for j in 0..self.n_seen.min(self.c()) {
                    if self.u_mat.get(i, j) != 0 {
                        last = Some(j);
                    }
                }
                if let Some(j_last) = last {
                    flags[j_last] = 1;
                }
            }
        }
        flags
    }

    /// Observation passive W_pass(M_{t-1}^{obs}, x_t, nu_t^{brk}) avec garde RAM stricte.
    pub fn observe(
        &mut self,
        x_t: u8,
        nu_brk: bool,
        ram: &RamLayout,
        b_ram: u64,
        beta_other: u64,
    ) -> Result<(), RamExhausted> {
        let cur_r = self.r();
        let cur_c = self.c();
        let col_idx = self.n_seen;
        let need_new_col = col_idx >= cur_c;
        let target_c = if need_new_col { col_idx + 1 } else { cur_c };

        let (slot_idx, need_new_row) = if self.b_slot >= 1 && self.b_slot <= cur_r {
            (self.b_slot - 1, false)
        } else if let Some(free) = self.first_unused_slot() {
            (free, false)
        } else {
            (cur_r, true)
        };
        let target_r = if need_new_row { cur_r + 1 } else { cur_r };

        if need_new_row || need_new_col {
            let projected = ram.beta_obs(target_r, target_c).saturating_add(beta_other);
            if projected > b_ram {
                return Err(RamExhausted);
            }
        }

        if need_new_col {
            self.e_mat.resize_zero_pad(target_c, ALPHABET_SIZE);
        }
        if need_new_row || need_new_col {
            self.u_mat.resize_zero_pad(target_r, target_c);
        }
        if need_new_row {
            self.u_obs.resize_zero_pad(target_r);
            self.u_brk.resize_zero_pad(target_r);
        }

        self.e_mat.set(col_idx, x_t as usize, 1);
        self.u_mat.set(slot_idx, col_idx, 1);
        self.u_obs.set(slot_idx, 1);
        if nu_brk {
            self.u_brk.set(slot_idx, 1);
            self.b_slot = 0;
        } else {
            self.b_slot = slot_idx + 1;
        }
        self.n_seen += 1;
        Ok(())
    }

    /// Extension de capacité (zéro-padding) demandée par G_Theta sous garde RAM stricte.
    pub fn grow_capacity(
        &mut self,
        add_r: usize,
        add_c: usize,
        ram: &RamLayout,
        b_ram: u64,
        beta_other: u64,
    ) -> Result<(), RamExhausted> {
        if add_r == 0 && add_c == 0 {
            return Ok(());
        }
        let target_r = self.r().saturating_add(add_r);
        let target_c = self.c().saturating_add(add_c);
        if ram.beta_obs(target_r, target_c).saturating_add(beta_other) > b_ram {
            return Err(RamExhausted);
        }
        if add_c > 0 {
            self.e_mat.resize_zero_pad(target_c, ALPHABET_SIZE);
        }
        self.u_mat.resize_zero_pad(target_r, target_c);
        if add_r > 0 {
            self.u_obs.resize_zero_pad(target_r);
            self.u_brk.resize_zero_pad(target_r);
        }
        Ok(())
    }

    /// Permutation de jauge pi in S_256 sur E_t uniquement (pour tests T03 / T12).
    pub fn apply_perm_sa(&mut self, perm: &[u8; ALPHABET_SIZE]) {
        self.e_mat.permute_cols_sa(perm);
    }
}

/// Mémoire relationnelle interne M_t^{rel} = (F, B, S) (§2.2).
/// Totalement découplée des symboles bruts : invariante par S_A.
#[derive(Clone, Debug)]
pub struct MRel {
    pub k_f: usize,
    pub rho: usize,
    pub ell_c: usize,
    pub d: usize,
    pub f_mats: Vec<f64>, // k_f * rho * rho
    pub b_mat: Vec<f64>,  // rho * ell_c
    pub s_mat: Vec<f64>,  // rho * d
}

impl MRel {
    pub fn empty(k_f: usize, d: usize) -> Self {
        Self {
            k_f,
            rho: 0,
            ell_c: 0,
            d,
            f_mats: Vec::new(),
            b_mat: Vec::new(),
            s_mat: Vec::new(),
        }
    }

    pub fn zeros(k_f: usize, rho: usize, ell_c: usize, d: usize) -> Self {
        Self {
            k_f,
            rho,
            ell_c,
            d,
            f_mats: vec![0.0; k_f * rho * rho],
            b_mat: vec![0.0; rho * ell_c],
            s_mat: vec![0.0; rho * d],
        }
    }

    #[inline]
    pub fn f_mode(&self, m: usize) -> &[f64] {
        let sz = self.rho * self.rho;
        &self.f_mats[m * sz..(m + 1) * sz]
    }

    #[inline]
    pub fn f_mode_mut(&mut self, m: usize) -> &mut [f64] {
        let sz = self.rho * self.rho;
        &mut self.f_mats[m * sz..(m + 1) * sz]
    }

    #[inline]
    pub fn bytes_used(&self, arch: &crate::config::ArchDims, ram: &RamLayout) -> u64 {
        ram.beta_rel(arch, self.rho, self.ell_c)
    }

    pub fn all_finite(&self) -> bool {
        self.f_mats.iter().all(|v| v.is_finite())
            && self.b_mat.iter().all(|v| v.is_finite())
            && self.s_mat.iter().all(|v| v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn wpass_byte_and_bitpack_and_sa_invariance() {
        let mut rng = Rng::from_seed(9);
        let perm = rng.random_perm_sa();
        let lay_b = RamLayout::reference_f32();
        let lay_p = RamLayout::reference_f32_bitpacked();
        let mut mb = MObs::empty(&lay_b);
        let mut mp = MObs::empty(&lay_p);
        let mut mp_perm = MObs::empty(&lay_p);

        let seq = [(b'A', false), (b'B', true), (b'C', false), (b'A', true)];
        for &(x, brk) in &seq {
            mb.observe(x, brk, &lay_b, 1 << 20, 0).unwrap();
            mp.observe(x, brk, &lay_p, 1 << 20, 0).unwrap();
            mp_perm.observe(perm[x as usize], brk, &lay_p, 1 << 20, 0).unwrap();
        }
        assert_eq!(mb.r(), 2);
        assert_eq!(mb.c(), 4);
        assert_eq!(mp.r(), 2);
        assert_eq!(mp.c(), 4);
        assert_eq!(mb.observed_bytes(), b"ABCA");
        assert_eq!(mp.observed_bytes(), b"ABCA");
        assert_eq!(mb.break_flags(), vec![0, 1, 0, 1]);
        assert_eq!(mp.break_flags(), vec![0, 1, 0, 1]);

        mp.apply_perm_sa(&perm);
        assert_eq!(mp.observed_bytes(), mp_perm.observed_bytes());
        assert_eq!(mp.observed_slots(), mp_perm.observed_slots());

        // Garde RAM stricte
        let mut tiny = MObs::empty(&lay_b);
        let res = tiny.observe(1, false, &lay_b, 100, 0);
        assert_eq!(res, Err(RamExhausted));
    }
}