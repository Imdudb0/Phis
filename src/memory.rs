//! Lot 3 online matrix memory (D12.1, P12.2, P12.3, P12.4, T13.1).
//! Supports both:
//! - `KeyMatrices::Identity` (key_mode=0): exact sparse 1-byte/cell state equivalent to M (P12.4(b), §30.3).
//! - `KeyMatrices::Orthogonal` (key_mode=1): full dense M_x in R^{d1 x d2} with rank-1 updates,
//!   overflow detection (mass >= 2, P12.2(b)), wr_delta/er/st (P12.2(f)), sliding window (P12.2(g)),
//!   and Gram cache C = K^T R K (P12.3(b)).

use crate::algebra::BitMatrix;

#[derive(Clone, Debug)]
pub enum KeyMatrices {
    Identity,
    Orthogonal {
        a: Vec<f64>,
        b: Vec<f64>,
        d1: usize,
        d2: usize,
    },
}

/// T13.1(iii) folded 1D address for 1-indexed t >= 1 -> 0-indexed (i_bar, j_bar).
pub fn addr_fold_1d(t: usize, d1: usize, d2: usize) -> (usize, usize) {
    assert!(t >= 1 && d1 >= 1 && d2 >= 1);
    let tm1 = t - 1;
    (tm1 % d1, (tm1 / d1) % d2)
}

/// Coordinate 2D address for 1-indexed (i, j) -> 0-indexed (i_bar, j_bar).
pub fn addr_coord_2d(i: usize, j: usize, d1: usize, d2: usize) -> (usize, usize) {
    assert!(i >= 1 && j >= 1 && d1 >= 1 && d2 >= 1);
    ((i - 1) % d1, (j - 1) % d2)
}

/// Full dense D12.1 matrix memory M = (M_x)_{x=0..b-1}, each d1 x d2 in f64.
/// Vectorization convention (explicit, §27.3 / P12.3(b)): vec(a b^T) = a \otimes b (row-major).
#[derive(Clone, Debug)]
pub struct DenseMatrixMemory {
    pub d1: usize,
    pub d2: usize,
    pub b_alpha: usize,
    pub a: Vec<f64>, // d1 x d1 row-major; row i is a_i^T
    pub b: Vec<f64>, // d2 x d2 row-major; row j is b_j^T
    pub slabs: Vec<f64>, // b_alpha * d1 * d2
}

impl DenseMatrixMemory {
    pub fn new(a: Vec<f64>, b: Vec<f64>, d1: usize, d2: usize, b_alpha: usize) -> Self {
        assert_eq!(a.len(), d1 * d1);
        assert_eq!(b.len(), d2 * d2);
        Self {
            d1,
            d2,
            b_alpha,
            a,
            b,
            slabs: vec![0.0f64; b_alpha * d1 * d2],
        }
    }

    pub fn new_identity(d1: usize, d2: usize, b_alpha: usize) -> Self {
        let mut a = vec![0.0f64; d1 * d1];
        for i in 0..d1 {
            a[i * d1 + i] = 1.0;
        }
        let mut b = vec![0.0f64; d2 * d2];
        for j in 0..d2 {
            b[j * d2 + j] = 1.0;
        }
        Self::new(a, b, d1, d2, b_alpha)
    }

    fn key_a(&self, i_bar: usize) -> &[f64] {
        &self.a[i_bar * self.d1..(i_bar + 1) * self.d1]
    }

    fn key_b(&self, j_bar: usize) -> &[f64] {
        &self.b[j_bar * self.d2..(j_bar + 1) * self.d2]
    }

    /// Kronecker key k_{ij} = a_i \otimes b_j in row-major order (length d1*d2).
    pub fn kron_key(&self, i_bar: usize, j_bar: usize) -> Vec<f64> {
        let ai = self.key_a(i_bar);
        let bj = self.key_b(j_bar);
        let mut k = Vec::with_capacity(self.d1 * self.d2);
        for &av in ai {
            for &bv in bj {
                k.push(av * bv);
            }
        }
        k
    }

    /// Read rd(i_bar, j_bar)_x = a_i^T M_x b_j for all x in 0..b_alpha.
    pub fn rd(&self, i_bar: usize, j_bar: usize) -> Vec<f64> {
        let ai = self.key_a(i_bar);
        let bj = self.key_b(j_bar);
        let stride = self.d1 * self.d2;
        let mut out = vec![0.0f64; self.b_alpha];
        for x in 0..self.b_alpha {
            let m = &self.slabs[x * stride..(x + 1) * stride];
            let mut sum = 0.0f64;
            for r in 0..self.d1 {
                let mut row_dot = 0.0f64;
                let mr = &m[r * self.d2..(r + 1) * self.d2];
                for c in 0..self.d2 {
                    row_dot += mr[c] * bj[c];
                }
                sum += ai[r] * row_dot;
            }
            out[x] = sum;
        }
        out
    }

    /// Single-slab read a_i^T M_x b_j.
    pub fn rd_one(&self, i_bar: usize, j_bar: usize, x: usize) -> f64 {
        let ai = self.key_a(i_bar);
        let bj = self.key_b(j_bar);
        let stride = self.d1 * self.d2;
        let m = &self.slabs[x * stride..(x + 1) * stride];
        let mut sum = 0.0f64;
        for r in 0..self.d1 {
            let mut row_dot = 0.0f64;
            let mr = &m[r * self.d2..(r + 1) * self.d2];
            for c in 0..self.d2 {
                row_dot += mr[c] * bj[c];
            }
            sum += ai[r] * row_dot;
        }
        sum
    }

    /// Additive rank-1 write wr^+_t(i_bar, j_bar) for one-hot target o_x.
    pub fn wr_plus_onehot(&mut self, i_bar: usize, j_bar: usize, x: usize) {
        assert!(x < self.b_alpha);
        let stride = self.d1 * self.d2;
        let a_row_start = i_bar * self.d1;
        let b_row_start = j_bar * self.d2;
        let base = x * stride;
        for r in 0..self.d1 {
            let av = self.a[a_row_start + r];
            for c in 0..self.d2 {
                self.slabs[base + r * self.d2 + c] += av * self.b[b_row_start + c];
            }
        }
    }

    /// Delta rank-1 write wr^delta_t(i_bar, j_bar).
    pub fn wr_delta(&mut self, i_bar: usize, j_bar: usize, target: &[f64]) {
        assert_eq!(target.len(), self.b_alpha);
        let current = self.rd(i_bar, j_bar);
        let stride = self.d1 * self.d2;
        let a_row_start = i_bar * self.d1;
        let b_row_start = j_bar * self.d2;
        for x in 0..self.b_alpha {
            let diff = target[x] - current[x];
            if diff == 0.0 {
                continue;
            }
            let base = x * stride;
            for r in 0..self.d1 {
                let dv = diff * self.a[a_row_start + r];
                for c in 0..self.d2 {
                    self.slabs[base + r * self.d2 + c] += dv * self.b[b_row_start + c];
                }
            }
        }
    }

    /// st(i, j, x) := wr^delta_{o_x}(i, j).
    pub fn st(&mut self, i_bar: usize, j_bar: usize, x: usize) {
        let mut t = vec![0.0f64; self.b_alpha];
        t[x] = 1.0;
        self.wr_delta(i_bar, j_bar, &t);
    }

    /// er(i, j) := wr^delta_0(i, j).
    pub fn er(&mut self, i_bar: usize, j_bar: usize) {
        let t = vec![0.0f64; self.b_alpha];
        self.wr_delta(i_bar, j_bar, &t);
    }

    /// Total mass sum_x rd(i, j)_x (detects aliasing overflow when >= 1.5, P12.2(b)).
    pub fn rd_mass(&self, i_bar: usize, j_bar: usize) -> f64 {
        self.rd(i_bar, j_bar).iter().sum()
    }

    /// Read byte via argmax (valid when injective, P12.2(c)).
    pub fn read_byte(&self, i_bar: usize, j_bar: usize) -> (u8, f64) {
        let r = self.rd(i_bar, j_bar);
        let mut best_x = 0usize;
        let mut best_v = r[0];
        let mut mass = r[0];
        for (x, &v) in r.iter().enumerate().skip(1) {
            mass += v;
            if v > best_v {
                best_v = v;
                best_x = x;
            }
        }
        (best_x as u8, mass)
    }

    /// P12.2(d) / P12.3(b): G-invariant Gram C(M) = sum_x vec(M_x) vec(M_x)^T (size M x M).
    pub fn gram_c(&self) -> Vec<f64> {
        let m = self.d1 * self.d2;
        let mut c = vec![0.0f64; m * m];
        for x in 0..self.b_alpha {
            let v = &self.slabs[x * m..(x + 1) * m];
            for p in 0..m {
                let vp = v[p];
                if vp == 0.0 {
                    continue;
                }
                for q in p..m {
                    let val = vp * v[q];
                    c[p * m + q] += val;
                }
            }
        }
        for p in 0..m {
            for q in 0..p {
                c[p * m + q] = c[q * m + p];
            }
        }
        c
    }

    /// P12.3(b) incremental update of C(M) before wr^+_{o_x} at key k:
    /// C <- C + k v^T + v k^T + k k^T with v = vec(M_x) prior to write.
    pub fn gram_c_rank1_update(&self, c: &mut [f64], i_bar: usize, j_bar: usize, x: usize) {
        let m = self.d1 * self.d2;
        let k = self.kron_key(i_bar, j_bar);
        let v = &self.slabs[x * m..(x + 1) * m];
        for p in 0..m {
            let kp = k[p];
            let vp = v[p];
            for q in 0..m {
                c[p * m + q] += kp * v[q] + vp * k[q] + kp * k[q];
            }
        }
    }
}

/// Online 1D ingestion memory combining KeyMode::Identity (sparse 1B/cell) or
/// KeyMode::Orthogonal (full D12.1 dense slabs) with an append-only bit-packed leaf S (P12.3(a)).
#[derive(Clone, Debug)]
pub struct OnlineMemory1D {
    pub d1: usize,
    pub d2: usize,
    pub fold_1d: bool,
    pub b_alpha: usize,
    bytes: Vec<u8>,
    dense: Option<DenseMatrixMemory>,
    pos_by_byte: Vec<Vec<usize>>,
    occ_addrs: Vec<bool>,
    pub leaf: Option<BitMatrix>,
    pub overflow_detected: bool,
}

impl OnlineMemory1D {
    pub fn new(
        keys: &KeyMatrices,
        d1: usize,
        d2: usize,
        fold_1d: bool,
        b_alpha: usize,
        initial_leaf_cap: Option<usize>,
    ) -> Self {
        let cap = if fold_1d { d1 * d2 } else { d2 };
        let dense = match keys {
            KeyMatrices::Identity => None,
            KeyMatrices::Orthogonal { a, b, d1: kd1, d2: kd2 } => {
                assert_eq!((*kd1, *kd2), (d1, d2));
                Some(DenseMatrixMemory::new(a.clone(), b.clone(), d1, d2, b_alpha))
            }
        };
        let leaf = initial_leaf_cap.map(BitMatrix::new);
        Self {
            d1,
            d2,
            fold_1d,
            b_alpha,
            bytes: Vec::new(),
            dense,
            pos_by_byte: vec![Vec::new(); b_alpha],
            occ_addrs: vec![false; cap],
            leaf,
            overflow_detected: false,
        }
    }

    pub fn capacity(&self) -> usize {
        if self.fold_1d {
            self.d1 * self.d2
        } else {
            self.d2
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn map_addr(&self, t_1based: usize) -> (usize, usize, usize) {
        if self.fold_1d {
            let (ib, jb) = addr_fold_1d(t_1based, self.d1, self.d2);
            (ib, jb, ib * self.d2 + jb)
        } else {
            let (ib, jb) = addr_coord_2d(1, t_1based, self.d1, self.d2);
            (ib, jb, jb)
        }
    }

    /// Push one byte in online mode. Returns Ok(true) if stored, Ok(false) if overflow detected (P12.2(b)).
    pub fn push_byte(&mut self, x: u8) -> Result<bool, String> {
        let xi = x as usize;
        if xi >= self.b_alpha {
            return Err(format!("byte {xi} outside alphabet size {}", self.b_alpha));
        }
        let t_1based = self.bytes.len() + 1;
        let (ib, jb, linear_addr) = self.map_addr(t_1based);

        if let Some(dm) = &mut self.dense {
            dm.wr_plus_onehot(ib, jb, xi);
            let mass = dm.rd_mass(ib, jb);
            if mass >= 1.5 {
                self.overflow_detected = true;
                return Ok(false);
            }
            // Read back through orthogonal keys (P12.2(c)).
            let (rb, _) = dm.read_byte(ib, jb);
            let idx = self.bytes.len();
            self.bytes.push(rb);
            if let Some(leaf) = &mut self.leaf {
                if idx >= leaf.size() {
                    let next_cap = (leaf.size() * 2).max(idx + 1);
                    leaf.grow_to(next_cap);
                }
                leaf.append_at_with_matches(idx, &self.pos_by_byte[rb as usize]);
            }
            self.pos_by_byte[rb as usize].push(idx);
            self.occ_addrs[linear_addr] = true;
            Ok(true)
        } else {
            // Identity keys: sparse exact equivalent of D12.1 (P12.2(b): collision iff already occupied).
            if self.occ_addrs[linear_addr] {
                self.overflow_detected = true;
                return Ok(false);
            }
            let idx = self.bytes.len();
            self.occ_addrs[linear_addr] = true;
            self.bytes.push(x);
            if let Some(leaf) = &mut self.leaf {
                if idx >= leaf.size() {
                    let next_cap = (leaf.size() * 2).max(idx + 1);
                    leaf.grow_to(next_cap);
                }
                leaf.append_at_with_matches(idx, &self.pos_by_byte[xi]);
            }
            self.pos_by_byte[xi].push(idx);
            Ok(true)
        }
    }
}
