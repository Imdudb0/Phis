//! Specification of coordinate embedding Phi_{(Q, Q_c)} (Lot 6, §26, D26.5, T26.7, C18, C19).
//! Explicit parameter `q_a` allows separating the rational anchor scale psi_{Q_a} from Q
//! (default normative: q_a == q, see §28).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlidingMode {
    /// Mode ancre (C4, `ask`): full Phi_{(Q, Q_c)} with free Gamma.
    Anchored = 0,
    /// Sliding window with local re-anchoring (i - a + 1, j - b + 1).
    LocalReanchor = 1,
    /// Global coordinates with Gamma restricted to block-diagonal Gamma_per and
    /// W_Phi / W_t masked outside Phi_per (C19).
    GlobalPeriodic = 2,
}

impl SlidingMode {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Anchored),
            1 => Ok(Self::LocalReanchor),
            2 => Ok(Self::GlobalPeriodic),
            _ => Err(format!("invalid sliding_mode flag: {v}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DTypeMoule {
    F32 = 0,
    F64 = 1,
}

impl DTypeMoule {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F64),
            _ => Err(format!("invalid dtype_moule flag: {v}")),
        }
    }
}

pub fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2usize;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 1;
    }
    true
}

/// Returns sorted prime powers p^e <= max_val (P_M in D26.5).
pub fn prime_powers(max_val: usize) -> Vec<usize> {
    let mut res = Vec::new();
    for p in 2..=max_val {
        if is_prime(p) {
            let mut pe = p;
            while pe <= max_val {
                res.push(pe);
                match pe.checked_mul(p) {
                    Some(next) => pe = next,
                    None => break,
                }
            }
        }
    }
    res.sort_unstable();
    res
}

/// Prime-power factorization of q >= 2 as maximal p^e dividing q.
pub fn prime_power_factors(mut q: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut d = 2usize;
    while d * d <= q {
        if q % d == 0 {
            let mut pe = 1usize;
            while q % d == 0 {
                q /= d;
                pe *= d;
            }
            out.push(pe);
        }
        d += 1;
    }
    if q > 1 {
        out.push(q);
    }
    out
}

pub fn d_phi(q: usize, q_c: usize) -> Result<usize, String> {
    if q < 2 {
        return Err(format!("Q must be >= 2, got {q}"));
    }
    if q_c > q {
        return Err(format!("Q_c ({q_c}) must be <= Q ({q})"));
    }
    let pq = prime_powers(q);
    let pqc = if q_c >= 2 {
        prime_powers(q_c)
    } else {
        Vec::new()
    };
    let mut dim = 3 + 4 * pq.len();
    if q_c >= 2 {
        dim += 1;
    }
    if q_c >= 3 {
        dim += 4 * (pqc.len() - 1);
    }
    Ok(dim)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhiSpec {
    pub q: usize,
    pub q_c: usize,
    pub q_a: usize,
    pub p_q: Vec<usize>,
    pub p_qc: Vec<usize>,
    dim: usize,
}

impl PhiSpec {
    pub fn new(q: usize, q_c: usize, q_a: usize) -> Result<Self, String> {
        let dim = d_phi(q, q_c)?;
        if q_a < 1 {
            return Err(format!("Q_a must be >= 1, got {q_a}"));
        }
        let p_q = prime_powers(q);
        let p_qc = if q_c >= 2 {
            prime_powers(q_c)
        } else {
            Vec::new()
        };
        Ok(Self {
            q,
            q_c,
            q_a,
            p_q,
            p_qc,
            dim,
        })
    }

    /// Normative Phi_16 = Phi_{(4, 2)} with Q_a = Q = 4 (D26.5).
    pub fn phi_16() -> Self {
        Self::new(4, 2, 4).expect("valid Phi_16")
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Offset where Phi_sep starts: [Phi_0 (1), Phi_anc (2), Phi_sep..., Phi_coupl..., Phi_ord (2)].
    pub fn sep_i_start(&self) -> usize {
        3
    }

    pub fn sep_j_start(&self) -> usize {
        let per_axis = 1 + 2 * (self.p_q.len() - 1);
        3 + per_axis
    }

    pub fn coupl_start(&self) -> usize {
        let per_axis = 1 + 2 * (self.p_q.len() - 1);
        3 + 2 * per_axis
    }

    pub fn ord_start(&self) -> usize {
        self.dim - 2
    }

    /// Returns `(offset, len)` for every single harmonic block inside Phi_per (Phi_sep + Phi_coupl).
    /// len == 1 corresponds to m == 2; len == 2 corresponds to m >= 3.
    pub fn periodic_blocks(&self) -> Vec<(usize, usize)> {
        let mut blocks = Vec::new();
        let mut off = self.sep_i_start();
        for _axis in 0..2 {
            for &m in &self.p_q {
                let len = if m == 2 { 1 } else { 2 };
                blocks.push((off, len));
                off += len;
            }
        }
        if self.q_c >= 2 {
            blocks.push((off, 1));
            off += 1;
        }
        if self.q_c >= 3 {
            for &m in &self.p_qc {
                if m == 2 {
                    continue;
                }
                // chi_m(i - j), chi_m(i + j)
                blocks.push((off, 2));
                off += 2;
                blocks.push((off, 2));
                off += 2;
            }
        }
        debug_assert_eq!(off, self.ord_start());
        blocks
    }

    pub fn periodic_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.dim];
        for (off, len) in self.periodic_blocks() {
            for k in off..off + len {
                mask[k] = true;
            }
        }
        mask
    }

    /// C19 projection of Gamma (row-major d_phi x d_phi) onto translation-invariant Gamma_per.
    pub fn project_gamma_c19_f32(&self, gamma: &mut [f32]) {
        let d = self.dim;
        assert_eq!(gamma.len(), d * d);
        let blocks = self.periodic_blocks();
        let mut out = vec![0.0f32; d * d];
        for (off, len) in blocks {
            if len == 1 {
                out[off * d + off] = gamma[off * d + off];
            } else {
                let g00 = gamma[off * d + off];
                let g01 = gamma[off * d + off + 1];
                let g10 = gamma[(off + 1) * d + off];
                let g11 = gamma[(off + 1) * d + off + 1];
                let a = 0.5 * (g00 + g11);
                let b = 0.5 * (g10 - g01);
                out[off * d + off] = a;
                out[off * d + off + 1] = -b;
                out[(off + 1) * d + off] = b;
                out[(off + 1) * d + off + 1] = a;
            }
        }
        gamma.copy_from_slice(&out);
    }

    /// C19 projection of W_Phi or W_t (row-major d_phi x cols): zero rows outside Phi_per.
    pub fn project_rows_c19_f32(&self, mat: &mut [f32], cols: usize) {
        let d = self.dim;
        assert_eq!(mat.len(), d * cols);
        let mask = self.periodic_mask();
        for (r, &keep) in mask.iter().enumerate() {
            if !keep {
                let row = &mut mat[r * cols..(r + 1) * cols];
                for v in row {
                    *v = 0.0;
                }
            }
        }
    }

    /// Evaluates Phi_{(Q, Q_c)}(i, j) in f64 (1-indexed i >= 1, j >= 1).
    pub fn eval_f64(&self, i: usize, j: usize, out: &mut [f64]) {
        assert!(i >= 1 && j >= 1, "coordinates must be 1-indexed (>= 1)");
        assert_eq!(out.len(), self.dim);
        let qa = self.q_a as f64;
        let im1 = (i - 1) as f64;
        let jm1 = (j - 1) as f64;
        let fi = i as f64;
        let fj = j as f64;

        let mut off = 0usize;
        // 1. Phi_0
        out[off] = 1.0;
        off += 1;
        // 2. Phi_anc
        out[off] = im1 / (im1 + qa);
        out[off + 1] = jm1 / (jm1 + qa);
        off += 2;
        // 3. Phi_sep (axis i, then axis j)
        for &m in &self.p_q {
            if m == 2 {
                out[off] = if i % 2 == 0 { 1.0 } else { -1.0 };
                off += 1;
            } else {
                let angle = std::f64::consts::TAU * ((i % m) as f64) / (m as f64);
                out[off] = angle.cos();
                out[off + 1] = angle.sin();
                off += 2;
            }
        }
        for &m in &self.p_q {
            if m == 2 {
                out[off] = if j % 2 == 0 { 1.0 } else { -1.0 };
                off += 1;
            } else {
                let angle = std::f64::consts::TAU * ((j % m) as f64) / (m as f64);
                out[off] = angle.cos();
                out[off + 1] = angle.sin();
                off += 2;
            }
        }
        // 4. Phi_coupl
        if self.q_c >= 2 {
            out[off] = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            off += 1;
        }
        if self.q_c >= 3 {
            let diff = (i as i64) - (j as i64);
            let sum = i + j;
            for &m in &self.p_qc {
                if m == 2 {
                    continue;
                }
                let mi = m as i64;
                let d_mod = ((diff % mi) + mi) % mi;
                let a_d = std::f64::consts::TAU * (d_mod as f64) / (m as f64);
                out[off] = a_d.cos();
                out[off + 1] = a_d.sin();
                off += 2;
                let a_s = std::f64::consts::TAU * ((sum % m) as f64) / (m as f64);
                out[off] = a_s.cos();
                out[off + 1] = a_s.sin();
                off += 2;
            }
        }
        // 5. Phi_ord
        out[off] = if i == j { 1.0 } else { 0.0 };
        out[off + 1] = if fi < fj {
            -1.0
        } else if fi > fj {
            1.0
        } else {
            0.0
        };
        off += 2;
        debug_assert_eq!(off, self.dim);
    }

    /// Evaluates Phi_{(Q, Q_c)}(i, j) natively in f32 (preserving f32 rounding behavior of §28).
    pub fn eval_f32(&self, i: usize, j: usize, out: &mut [f32]) {
        assert!(i >= 1 && j >= 1, "coordinates must be 1-indexed (>= 1)");
        assert_eq!(out.len(), self.dim);
        let qa = self.q_a as f32;
        let im1 = (i - 1) as f32;
        let jm1 = (j - 1) as f32;

        let mut off = 0usize;
        out[off] = 1.0;
        off += 1;
        out[off] = im1 / (im1 + qa);
        out[off + 1] = jm1 / (jm1 + qa);
        off += 2;
        for &m in &self.p_q {
            if m == 2 {
                out[off] = if i % 2 == 0 { 1.0 } else { -1.0 };
                off += 1;
            } else {
                let angle = std::f32::consts::TAU * ((i % m) as f32) / (m as f32);
                out[off] = angle.cos();
                out[off + 1] = angle.sin();
                off += 2;
            }
        }
        for &m in &self.p_q {
            if m == 2 {
                out[off] = if j % 2 == 0 { 1.0 } else { -1.0 };
                off += 1;
            } else {
                let angle = std::f32::consts::TAU * ((j % m) as f32) / (m as f32);
                out[off] = angle.cos();
                out[off + 1] = angle.sin();
                off += 2;
            }
        }
        if self.q_c >= 2 {
            out[off] = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            off += 1;
        }
        if self.q_c >= 3 {
            let diff = (i as i64) - (j as i64);
            let sum = i + j;
            for &m in &self.p_qc {
                if m == 2 {
                    continue;
                }
                let mi = m as i64;
                let d_mod = ((diff % mi) + mi) % mi;
                let a_d = std::f32::consts::TAU * (d_mod as f32) / (m as f32);
                out[off] = a_d.cos();
                out[off + 1] = a_d.sin();
                off += 2;
                let a_s = std::f32::consts::TAU * ((sum % m) as f32) / (m as f32);
                out[off] = a_s.cos();
                out[off + 1] = a_s.sin();
                off += 2;
            }
        }
        out[off] = if i == j { 1.0 } else { 0.0 };
        out[off + 1] = if i < j {
            -1.0
        } else if i > j {
            1.0
        } else {
            0.0
        };
        off += 2;
        debug_assert_eq!(off, self.dim);
    }

    pub fn eval_matrix_f32(&self, coords: &[(usize, usize)]) -> Vec<f32> {
        let mut out = vec![0.0f32; coords.len() * self.dim];
        for (idx, &(i, j)) in coords.iter().enumerate() {
            self.eval_f32(i, j, &mut out[idx * self.dim..(idx + 1) * self.dim]);
        }
        out
    }

    pub fn eval_matrix_f64(&self, coords: &[(usize, usize)]) -> Vec<f64> {
        let mut out = vec![0.0f64; coords.len() * self.dim];
        for (idx, &(i, j)) in coords.iter().enumerate() {
            self.eval_f64(i, j, &mut out[idx * self.dim..(idx + 1) * self.dim]);
        }
        out
    }

    pub fn sep_block_offset(&self, m_target: usize, axis_j: bool) -> Option<usize> {
        let mut off = if axis_j {
            self.sep_j_start()
        } else {
            self.sep_i_start()
        };
        for &m in &self.p_q {
            if m == m_target {
                return Some(off);
            }
            off += if m == 2 { 1 } else { 2 };
        }
        None
    }

    pub fn coupl_block_offset(&self, m_target: usize, anti: bool) -> Option<usize> {
        if m_target == 2 {
            return if self.q_c >= 2 {
                Some(self.coupl_start())
            } else {
                None
            };
        }
        if self.q_c < 3 {
            return None;
        }
        let mut off = self.coupl_start() + 1;
        for &m in &self.p_qc {
            if m == 2 {
                continue;
            }
            if m == m_target {
                return Some(if anti { off + 2 } else { off });
            }
            off += 4;
        }
        None
    }

    /// Norm bounds squared from D26.5: (min_norm_sq, sup_norm_sq).
    pub fn norm_sq_bounds(&self) -> (f64, f64) {
        let base = 2.0
            + 2.0 * (self.p_q.len() as f64)
            + if self.q_c >= 2 { 1.0 } else { 0.0 }
            + if self.q_c >= 3 {
                2.0 * ((self.p_qc.len() - 1) as f64)
            } else {
                0.0
            };
        (base, base + 2.0)
    }

    // ---- Analytic T26.7 constructions (returns u_q vectors and exact margin gamma) ----

    fn write_periodic_axis_vec(&self, vec: &mut [f64], t: usize, factors: &[usize], axis_j: bool) -> Result<(), String> {
        for &pe in factors {
            let off = self
                .sep_block_offset(pe, axis_j)
                .ok_or_else(|| format!("prime power {pe} not covered by Q={}", self.q))?;
            if pe == 2 {
                vec[off] = if t % 2 == 0 { 1.0 } else { -1.0 };
            } else {
                let angle = std::f64::consts::TAU * ((t % pe) as f64) / (pe as f64);
                vec[off] = angle.cos();
                vec[off + 1] = angle.sin();
            }
        }
        Ok(())
    }

    /// T26.7(1): Periodic 1D modulo q (1-indexed output ((t-1) % q) + 1 -> 0-indexed r in 0..q).
    pub fn moule_periodic_1d_crt(&self, period: usize, axis_j: bool) -> Result<(Vec<Vec<f64>>, f64), String> {
        if period < 2 {
            return Err("period must be >= 2".to_string());
        }
        let factors = prime_power_factors(period);
        for &pe in &factors {
            if !self.p_q.contains(&pe) {
                return Err(format!(
                    "prime power {pe} of period {period} is outside P_Q={:?}",
                    self.p_q
                ));
            }
        }
        let mut vecs = Vec::with_capacity(period);
        for r in 0..period {
            let mut v = vec![0.0f64; self.dim];
            self.write_periodic_axis_vec(&mut v, r + 1, &factors, axis_j)?;
            vecs.push(v);
        }
        let max_pe = *factors.iter().max().unwrap() as f64;
        let margin = 1.0 - (std::f64::consts::TAU / max_pe).cos();
        Ok((vecs, margin))
    }

    /// T26.7(2): Separable 2D grid ((i-1) % q1, (j-1) % q2) -> q = r1 * q2 + r2.
    pub fn moule_periodic_2d(&self, q1: usize, q2: usize) -> Result<(Vec<Vec<f64>>, f64), String> {
        let (v1, g1) = self.moule_periodic_1d_crt(q1, false)?;
        let (v2, g2) = self.moule_periodic_1d_crt(q2, true)?;
        let mut vecs = Vec::with_capacity(q1 * q2);
        for a in &v1 {
            for b in &v2 {
                let mut u = vec![0.0f64; self.dim];
                for k in 0..self.dim {
                    u[k] = a[k] + b[k];
                }
                vecs.push(u);
            }
        }
        Ok((vecs, g1.min(g2)))
    }

    /// T26.7(3a): Checkerboard (i + j) mod 2.
    pub fn moule_checkerboard(&self) -> Result<(Vec<Vec<f64>>, f64), String> {
        if self.q_c < 2 {
            return Err("Q_c must be >= 2 for checkerboard".to_string());
        }
        let off = self.coupl_start();
        let mut u0 = vec![0.0f64; self.dim];
        let mut u1 = vec![0.0f64; self.dim];
        u0[off] = 1.0; // even (i+j)
        u1[off] = -1.0; // odd (i+j)
        Ok((vec![u0, u1], 2.0))
    }

    /// T26.7(3b): Diagonal (i - j) mod q or anti-diagonal (i + j) mod q.
    pub fn moule_diagonal_band(&self, period: usize, anti: bool) -> Result<(Vec<Vec<f64>>, f64), String> {
        if period < 2 {
            return Err("period must be >= 2".to_string());
        }
        let factors = prime_power_factors(period);
        for &pe in &factors {
            if self.coupl_block_offset(pe, anti).is_none() {
                return Err(format!(
                    "prime power {pe} of period {period} not covered by Q_c={}",
                    self.q_c
                ));
            }
        }
        let mut vecs = Vec::with_capacity(period);
        for r in 0..period {
            let mut v = vec![0.0f64; self.dim];
            for &pe in &factors {
                let off = self.coupl_block_offset(pe, anti).unwrap();
                if pe == 2 {
                    v[off] = if r % 2 == 0 { 1.0 } else { -1.0 };
                } else {
                    let angle = std::f64::consts::TAU * ((r % pe) as f64) / (pe as f64);
                    v[off] = angle.cos();
                    v[off + 1] = angle.sin();
                }
            }
            vecs.push(v);
        }
        let max_pe = *factors.iter().max().unwrap() as f64;
        let margin = 1.0 - (std::f64::consts::TAU / max_pe).cos();
        Ok((vecs, margin))
    }

    /// T26.7(4a): Clamping mu(t) = min(t, n_c) (0-indexed cause slot min(t-1, n_c-1)).
    pub fn moule_clamp_1d(&self, n_c: usize, axis_j: bool) -> Result<(Vec<Vec<f64>>, f64), String> {
        if n_c < 2 {
            return Err("n_c must be >= 2 for clamping".to_string());
        }
        let cuts: Vec<usize> = (1..=n_c).collect();
        self.moule_step_1d(&cuts, axis_j)
    }

    /// T26.7(4b): Arbitrary monotone step function defined by cutpoints 1 = t_1 < t_2 < ... < t_K.
    pub fn moule_step_1d(&self, cutpoints: &[usize], axis_j: bool) -> Result<(Vec<Vec<f64>>, f64), String> {
        if cutpoints.len() < 2 || cutpoints[0] != 1 {
            return Err("cutpoints must start with 1 and have length >= 2".to_string());
        }
        for w in cutpoints.windows(2) {
            if w[1] <= w[0] {
                return Err("cutpoints must be strictly increasing".to_string());
            }
        }
        let qa = self.q_a as f64;
        let psi = |t: usize| -> f64 {
            let tm1 = (t - 1) as f64;
            tm1 / (tm1 + qa)
        };
        let anc_idx = if axis_j { 2 } else { 1 };
        let k = cutpoints.len();
        let mut midpoints = Vec::with_capacity(k - 1);
        let mut min_delta = f64::INFINITY;
        for r in 0..k - 1 {
            let t_left = cutpoints[r + 1] - 1;
            let t_right = cutpoints[r + 1];
            let sl = psi(t_left);
            let sr = psi(t_right);
            let delta = sr - sl;
            if delta < min_delta {
                min_delta = delta;
            }
            midpoints.push(0.5 * (sl + sr));
        }
        let mut vecs = Vec::with_capacity(k);
        let mut sum_m = 0.0f64;
        for q in 1..=k {
            let mut u = vec![0.0f64; self.dim];
            u[0] = -sum_m;
            u[anc_idx] = q as f64;
            vecs.push(u);
            if q - 1 < midpoints.len() {
                sum_m += midpoints[q - 1];
            }
        }
        Ok((vecs, 0.5 * min_delta))
    }

    /// T26.7(5): Prefix of length `prefix_len` mapped verbatim to cause 0..prefix_len,
    /// followed by periodic tail of period `period` mapped to prefix_len..prefix_len+period.
    pub fn moule_piecewise_prefix_periodic(
        &self,
        prefix_len: usize,
        period: usize,
        axis_j: bool,
    ) -> Result<(Vec<Vec<f64>>, f64), String> {
        if prefix_len == 0 {
            return self.moule_periodic_1d_crt(period, axis_j);
        }
        let (per_vecs, per_gamma) = self.moule_periodic_1d_crt(period, axis_j)?;
        let mut cuts: Vec<usize> = (1..=prefix_len).collect();
        cuts.push(prefix_len + 1);
        let (step_vecs, step_gamma) = self.moule_step_1d(&cuts, axis_j)?;
        let d_per = prime_power_factors(period).len() as f64;
        let delta_min = 2.0 * step_gamma;
        let lam = (4.0 * d_per / delta_min) + 1.0;

        let mut out = Vec::with_capacity(prefix_len + period);
        for k in 0..prefix_len {
            let mut u = vec![0.0f64; self.dim];
            for idx in 0..self.dim {
                u[idx] = lam * step_vecs[k][idx];
            }
            out.push(u);
        }
        let tail_step = &step_vecs[prefix_len];
        for pv in &per_vecs {
            let mut u = vec![0.0f64; self.dim];
            for idx in 0..self.dim {
                u[idx] = lam * tail_step[idx] + pv[idx];
            }
            out.push(u);
        }
        Ok((out, per_gamma.min(step_gamma)))
    }

    /// T26.7(6): Triangular/diagonal partition {i < j}, {i == j}, {i > j} (margin >= 1).
    pub fn moule_triangular(&self) -> (Vec<Vec<f64>>, f64) {
        let ord = self.ord_start();
        let mut u_lt = vec![0.0f64; self.dim];
        let mut u_eq = vec![0.0f64; self.dim];
        let mut u_gt = vec![0.0f64; self.dim];
        u_lt[ord + 1] = -1.0;
        u_eq[ord] = 2.0;
        u_gt[ord + 1] = 1.0;
        (vec![u_lt, u_eq, u_gt], 1.0)
    }
}

/// C18 alignment for 1D files: coordinates (1, 1), ..., (1, len).
pub fn coords_1d_c18(len: usize) -> Vec<(usize, usize)> {
    (1..=len).map(|t| (1, t)).collect()
}

/// 2D row-major coordinates starting at (row_off + 1, col_off + 1).
pub fn coords_2d(rows: usize, cols: usize, row_off: usize, col_off: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            out.push((row_off + i + 1, col_off + j + 1));
        }
    }
    out
}

pub fn eval_linear_moule_f64(phi_vec: &[f64], u_vecs: &[Vec<f64>]) -> usize {
    let mut best_q = 0usize;
    let mut best_s = f64::NEG_INFINITY;
    for (q, u) in u_vecs.iter().enumerate() {
        let mut s = 0.0f64;
        for (a, b) in phi_vec.iter().zip(u.iter()) {
            s += a * b;
        }
        if s > best_s {
            best_s = s;
            best_q = q;
        }
    }
    best_q
}