//! Memoire matricielle en ligne a cles orthogonales (D12.1, P12.2, T13.1)
//! et feuille binaire append-only en ligne S = O O^T (P12.3(a),(d)).

use crate::config::{KeyMode, PhisError, Precision, ALPHABET_SIZE};
use crate::phis::OrthogonalKeys;

/// Coordonnee 1-basee repliee pour un fichier 1D (T13.1(iii)).
pub fn folded_coord(t_one_based: usize, d1: usize, d2: usize) -> Result<(usize, usize), PhisError> {
    if t_one_based == 0 {
        return Err(PhisError::InvalidCoordinate { i: 0, j: 1 });
    }
    if d1 == 0 {
        return Err(PhisError::InvalidDimension("d1"));
    }
    if d2 == 0 {
        return Err(PhisError::InvalidDimension("d2"));
    }
    let z = t_one_based - 1;
    let i = (z % d1) + 1;
    let j = ((z / d1) % d2) + 1;
    Ok((i, j))
}

/// Adresse periodique alpha(i, j) = (((i-1) mod d1)+1, ((j-1) mod d2)+1) en 0-base.
fn wrap_zero_based(i_one_based: usize, j_one_based: usize, d1: usize, d2: usize) -> Result<(usize, usize), PhisError> {
    if i_one_based == 0 || j_one_based == 0 {
        return Err(PhisError::InvalidCoordinate { i: i_one_based, j: j_one_based });
    }
    Ok(((i_one_based - 1) % d1, (j_one_based - 1) % d2))
}

/// Stockage dense exact de M = (M_x)_{x in Sigma} dans la precision du modele (P27.1).
pub enum DenseStorage {
    Fp32(Vec<f32>),
    Fp64(Vec<f64>),
}

impl DenseStorage {
    fn zeros(len: usize, prec: Precision) -> Self {
        match prec {
            Precision::Fp32 => DenseStorage::Fp32(vec![0.0_f32; len]),
            Precision::Fp64 => DenseStorage::Fp64(vec![0.0_f64; len]),
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> f64 {
        match self {
            DenseStorage::Fp32(v) => v[idx] as f64,
            DenseStorage::Fp64(v) => v[idx],
        }
    }

    #[inline]
    fn add(&mut self, idx: usize, delta: f64) {
        match self {
            DenseStorage::Fp32(v) => v[idx] = (v[idx] as f64 + delta) as f32,
            DenseStorage::Fp64(v) => v[idx] += delta,
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            DenseStorage::Fp32(v) => v.len() * 4,
            DenseStorage::Fp64(v) => v.len() * 8,
        }
    }
}

/// Memoire matricielle D12.1 : M = (M_x)_{x in {0..255}}, M_x in R^{d1 x d2}.
pub struct MatrixMemory {
    d1: usize,
    d2: usize,
    m: usize,
    keys: OrthogonalKeys,
    storage: DenseStorage,
    mem_tol: f64,
}

impl MatrixMemory {
    pub fn new(keys: OrthogonalKeys, precision: Precision) -> Result<Self, PhisError> {
        let tol = precision.ortho_tol();
        keys.validate(tol)?;
        let d1 = keys.d1;
        let d2 = keys.d2;
        let m = d1.checked_mul(d2).ok_or(PhisError::Overflow("d1*d2"))?;
        let total = m
            .checked_mul(ALPHABET_SIZE)
            .ok_or(PhisError::Overflow("256*d1*d2"))?;
        Ok(Self {
            d1,
            d2,
            m,
            keys,
            storage: DenseStorage::zeros(total, precision),
            mem_tol: precision.mem_tol(),
        })
    }

    #[inline]
    pub fn capacity(&self) -> (usize, usize) {
        (self.d1, self.d2)
    }

    #[inline]
    pub fn storage_bytes(&self) -> usize {
        self.storage.byte_len()
    }

    /// Lecture rd(i, j)_x = a_i^T M_x b_j pour tout x in Sigma (D12.1).
    pub fn rd(&self, i_one_based: usize, j_one_based: usize) -> Result<[f64; ALPHABET_SIZE], PhisError> {
        let (r, c) = wrap_zero_based(i_one_based, j_one_based, self.d1, self.d2)?;
        let mut out = [0.0_f64; ALPHABET_SIZE];

        match self.keys.mode {
            KeyMode::CanonId => {
                let offset = r * self.d2 + c;
                for x in 0..ALPHABET_SIZE {
                    out[x] = self.storage.get(x * self.m + offset);
                }
            }
            KeyMode::Explicit => {
                let a_i = &self.keys.a[r * self.d1..(r + 1) * self.d1];
                let b_j = &self.keys.b[c * self.d2..(c + 1) * self.d2];
                for x in 0..ALPHABET_SIZE {
                    let base = x * self.m;
                    let mut acc = 0.0_f64;
                    for u in 0..self.d1 {
                        let row_base = base + u * self.d2;
                        let mut row_dot = 0.0_f64;
                        for v in 0..self.d2 {
                            row_dot += self.storage.get(row_base + v) * b_j[v];
                        }
                        acc += a_i[u] * row_dot;
                    }
                    out[x] = acc;
                }
            }
        }
        Ok(out)
    }

    /// Ecriture additive rang un wr^+_{o_byte}(i, j) (D12.1, P12.2(a)).
    pub fn wr_add_one_hot(&mut self, i_one_based: usize, j_one_based: usize, byte: u8) -> Result<(), PhisError> {
        let (r, c) = wrap_zero_based(i_one_based, j_one_based, self.d1, self.d2)?;
        let base = (byte as usize) * self.m;
        match self.keys.mode {
            KeyMode::CanonId => {
                self.storage.add(base + r * self.d2 + c, 1.0);
            }
            KeyMode::Explicit => {
                let a_i = &self.keys.a[r * self.d1..(r + 1) * self.d1];
                let b_j = &self.keys.b[c * self.d2..(c + 1) * self.d2];
                for u in 0..self.d1 {
                    let au = a_i[u];
                    let row_base = base + u * self.d2;
                    for v in 0..self.d2 {
                        self.storage.add(row_base + v, au * b_j[v]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Ecriture additive generale wr^+_t(i, j) (D12.1).
    pub fn wr_add_dense(
        &mut self,
        i_one_based: usize,
        j_one_based: usize,
        target: &[f64; ALPHABET_SIZE],
    ) -> Result<(), PhisError> {
        let (r, c) = wrap_zero_based(i_one_based, j_one_based, self.d1, self.d2)?;
        match self.keys.mode {
            KeyMode::CanonId => {
                let offset = r * self.d2 + c;
                for x in 0..ALPHABET_SIZE {
                    let tx = target[x];
                    if tx != 0.0 {
                        self.storage.add(x * self.m + offset, tx);
                    }
                }
            }
            KeyMode::Explicit => {
                let a_i = &self.keys.a[r * self.d1..(r + 1) * self.d1];
                let b_j = &self.keys.b[c * self.d2..(c + 1) * self.d2];
                for x in 0..ALPHABET_SIZE {
                    let tx = target[x];
                    if tx == 0.0 {
                        continue;
                    }
                    let base = x * self.m;
                    for u in 0..self.d1 {
                        let tau = tx * a_i[u];
                        let row_base = base + u * self.d2;
                        for v in 0..self.d2 {
                            self.storage.add(row_base + v, tau * b_j[v]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Ecriture delta wr^delta_t(i, j) (D12.1, P12.2(f)).
    pub fn wr_delta_dense(
        &mut self,
        i_one_based: usize,
        j_one_based: usize,
        target: &[f64; ALPHABET_SIZE],
    ) -> Result<(), PhisError> {
        let cur = self.rd(i_one_based, j_one_based)?;
        let mut diff = [0.0_f64; ALPHABET_SIZE];
        for x in 0..ALPHABET_SIZE {
            diff[x] = target[x] - cur[x];
        }
        self.wr_add_dense(i_one_based, j_one_based, &diff)
    }

    /// Stockage st(i, j, x) = wr^delta_{o_x}(i, j) (D12.1).
    pub fn st(&mut self, i_one_based: usize, j_one_based: usize, byte: u8) -> Result<(), PhisError> {
        let mut target = [0.0_f64; ALPHABET_SIZE];
        target[byte as usize] = 1.0;
        self.wr_delta_dense(i_one_based, j_one_based, &target)
    }

    /// Effacement er(i, j) = wr^delta_0(i, j) (D12.1, P12.2(f)-(g)).
    pub fn er(&mut self, i_one_based: usize, j_one_based: usize) -> Result<(), PhisError> {
        let target = [0.0_f64; ALPHABET_SIZE];
        self.wr_delta_dense(i_one_based, j_one_based, &target)
    }

    /// Lit et certifie un one-hot exact en (i, j) avec detection d'alias P12.2(b).
    pub fn read_exact_byte(&self, i_one_based: usize, j_one_based: usize) -> Result<u8, PhisError> {
        let vec = self.rd(i_one_based, j_one_based)?;
        let mut mass = 0.0_f64;
        let mut best_x = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for x in 0..ALPHABET_SIZE {
            let v = vec[x];
            if !v.is_finite() {
                return Err(PhisError::NonFiniteValue("lecture memoire"));
            }
            mass += v;
            if v > best_val {
                best_val = v;
                best_x = x;
            }
        }
        if mass > 1.0 + self.mem_tol {
            return Err(PhisError::MemoryOverflow {
                i: i_one_based,
                j: j_one_based,
                mass,
            });
        }
        if (mass - 1.0).abs() > self.mem_tol || (best_val - 1.0).abs() > self.mem_tol {
            return Err(PhisError::MemoryReadInvalid {
                i: i_one_based,
                j: j_one_based,
                mass,
                best_val,
            });
        }
        for x in 0..ALPHABET_SIZE {
            if x != best_x && vec[x].abs() > self.mem_tol {
                return Err(PhisError::MemoryReadInvalid {
                    i: i_one_based,
                    j: j_one_based,
                    mass,
                    best_val,
                });
            }
        }
        Ok(best_x as u8)
    }

    /// Calcule le Gram des lectures <rd(c_p), rd(c_q)> (P12.2(c)).
    pub fn gram_from_reads(reads: &[[f64; ALPHABET_SIZE]]) -> Vec<f64> {
        let n = reads.len();
        let mut g = vec![0.0_f64; n * n];
        for p in 0..n {
            for q in p..n {
                let mut dot = 0.0_f64;
                for x in 0..ALPHABET_SIZE {
                    dot += reads[p][x] * reads[q][x];
                }
                g[p * n + q] = dot;
                g[q * n + p] = dot;
            }
        }
        g
    }
}

/// Feuille binaire compacte S = O O^T maintenue en ligne (P12.3(a),(c),(d)).
///
/// Note : pour `ask` sur une fenetre perçue de taille N <= M, instancier `OnlineLeaf::new(N)`
/// ne materialise que la sous-feuille active N x N (exactement identique par P12.3(d)).
pub struct OnlineLeaf {
    cap: usize,
    words_per_row: usize,
    bits: Vec<u64>,
    occupied_byte: Vec<Option<u8>>,
}

impl OnlineLeaf {
    pub fn new(capacity_cells: usize) -> Result<Self, PhisError> {
        if capacity_cells == 0 {
            return Err(PhisError::InvalidDimension("online_leaf capacity"));
        }
        let words_per_row = (capacity_cells - 1) / 64 + 1;
        let total_words = capacity_cells
            .checked_mul(words_per_row)
            .ok_or(PhisError::Overflow("feuille binaire S"))?;
        Ok(Self {
            cap: capacity_cells,
            words_per_row,
            bits: vec![0u64; total_words],
            occupied_byte: vec![None; capacity_cells],
        })
    }

    pub fn byte_len(&self) -> usize {
        self.bits.len() * 8
    }

    #[inline]
    fn set_bit(&mut self, r: usize, c: usize) {
        let word = r * self.words_per_row + (c / 64);
        self.bits[word] |= 1u64 << (c % 64);
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> u8 {
        let word = r * self.words_per_row + (c / 64);
        ((self.bits[word] >> (c % 64)) & 1) as u8
    }

    /// Mise a jour append-only exacte P12.3(a) : S <- S + e_a r^T + r e_a^T + e_a e_a^T.
    pub fn write_new(&mut self, addr: usize, byte: u8) -> Result<(), PhisError> {
        if addr >= self.cap {
            return Err(PhisError::IndexOutOfBounds {
                context: "adresse feuille",
                index: addr,
                limit: self.cap,
            });
        }
        if self.occupied_byte[addr].is_some() {
            return Err(PhisError::AddressAlreadyOccupied(addr));
        }

        // r = O o_x (avant ecriture)
        for prev in 0..self.cap {
            if self.occupied_byte[prev] == Some(byte) {
                self.set_bit(addr, prev);
                self.set_bit(prev, addr);
            }
        }
        self.set_bit(addr, addr);
        self.occupied_byte[addr] = Some(byte);
        Ok(())
    }

    /// Extrait la sous-feuille principale S[addrs, addrs] en O(N^2) (P12.3(d)).
    pub fn extract_submatrix(&self, addrs: &[usize]) -> Result<Vec<u8>, PhisError> {
        let n = addrs.len();
        for &a in addrs {
            if a >= self.cap {
                return Err(PhisError::IndexOutOfBounds {
                    context: "extraction feuille",
                    index: a,
                    limit: self.cap,
                });
            }
            if self.occupied_byte[a].is_none() {
                return Err(PhisError::AddressUnoccupied(a));
            }
        }
        let mut r_mat = vec![0u8; n * n];
        for i in 0..n {
            let ai = addrs[i];
            for j in i..n {
                let v = self.get(ai, addrs[j]);
                r_mat[i * n + j] = v;
                r_mat[j * n + i] = v;
            }
        }
        Ok(r_mat)
    }
}