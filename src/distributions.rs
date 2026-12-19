//! PRNG deterministe, comptage exact de Bell B_{n,b}, plafond T22.3,
//! lois de feuilles (uniforme exacte, CRP(alpha) exacte, octets uniformes T24.1(c))
//! et familles structurees pour l'extrapolation E3.

use crate::config::PhisError;

/// PRNG deterministe Xorshift64* (reproductibilite stricte par graine fixe).
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9e3779b97f4a7c15 } else { seed };
        Self { state: s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Entier uniforme dans 0..limit sans biais modulo (rejection sampling).
    pub fn gen_range_usize(&mut self, limit: usize) -> usize {
        debug_assert!(limit > 0);
        let lim = limit as u64;
        let zone = u64::MAX - (u64::MAX % lim);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % lim) as usize;
            }
        }
    }

    /// Entier u128 uniforme dans 0..limit sans biais modulo.
    pub fn gen_range_u128(&mut self, limit: u128) -> u128 {
        debug_assert!(limit > 0);
        if limit <= u64::MAX as u128 {
            return self.gen_range_usize(limit as usize) as u128;
        }
        let zone = u128::MAX - (u128::MAX % limit);
        loop {
            let hi = self.next_u64() as u128;
            let lo = self.next_u64() as u128;
            let v = (hi << 64) | lo;
            if v < zone {
                return v % limit;
            }
        }
    }

    /// Flottant uniforme dans [0, 1) (53 bits de mantisse).
    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    /// Flottant uniforme dans (0, 1) strictement (utile pour Gumbel).
    #[inline]
    pub fn next_f64_open_unit(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11).max(1);
        (bits as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    /// Flottant uniforme dans [-scale, scale].
    #[inline]
    pub fn next_f64_signed(&mut self, scale: f64) -> f64 {
        (self.next_f64_unit() * 2.0 - 1.0) * scale
    }

    /// Echantillon Gumbel(0, 1) : -ln(-ln(U)).
    #[inline]
    pub fn next_gumbel(&mut self) -> f64 {
        let u = self.next_f64_open_unit();
        -((-u.ln()).ln())
    }

    /// Echantillon gaussien standard par Box-Muller.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open_unit();
        let u2 = self.next_f64_unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Echantillon categoriel d'apres un vecteur de probabilites (somme = 1).
    pub fn sample_categorical(&mut self, probs: &[f64]) -> Result<usize, PhisError> {
        if probs.is_empty() {
            return Err(PhisError::InvalidDimension("sample_categorical vide"));
        }
        let u = self.next_f64_unit();
        let mut cdf = 0.0_f64;
        for (i, &p) in probs.iter().enumerate() {
            if !p.is_finite() || p < 0.0 {
                return Err(PhisError::NumericalFault("probabilite categorielle invalide"));
            }
            cdf += p;
            if u < cdf {
                return Ok(i);
            }
        }
        Ok(probs.len() - 1)
    }

    /// Permutation uniforme Fisher-Yates de 0..n.
    pub fn random_perm(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.gen_range_usize(i + 1);
            p.swap(i, j);
        }
        p
    }
}

/// Nombre de Bell restreint B_{n, b} = sum_{k=1}^{min(n, b)} S(n, k) en u128 exact (C1.2(c)).
pub fn bell_restricted_u128(n: usize, b: usize) -> Result<u128, PhisError> {
    if n == 0 || b == 0 {
        return Err(PhisError::InvalidDimension("bell_restricted exige n >= 1 et b >= 1"));
    }
    let max_k = n.min(b);
    let mut prev = vec![0u128; max_k + 1];
    let mut cur = vec![0u128; max_k + 1];
    prev[1] = 1;
    for i in 2..=n {
        let lim = i.min(b);
        cur[0] = 0;
        for k in 1..=lim {
            let a = (k as u128)
                .checked_mul(prev[k])
                .ok_or(PhisError::Overflow("bell_restricted mul"))?;
            let sum = a
                .checked_add(prev[k - 1])
                .ok_or(PhisError::Overflow("bell_restricted add"))?;
            cur[k] = sum;
        }
        for k in (lim + 1)..=max_k {
            cur[k] = 0;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let mut total = 0u128;
    for k in 1..=max_k {
        total = total
            .checked_add(prev[k])
            .ok_or(PhisError::Overflow("bell_restricted sum"))?;
    }
    Ok(total)
}

/// K(M_c) = sum_{n=1}^{M_c} B_{n, b} en u128 exact (T22.1).
pub fn k_total_u128(m_c: usize, b: usize) -> Result<u128, PhisError> {
    if m_c == 0 || b == 0 {
        return Err(PhisError::InvalidDimension("k_total exige m_c >= 1 et b >= 1"));
    }
    let mut total = 0u128;
    for n in 1..=m_c {
        let bn = bell_restricted_u128(n, b)?;
        total = total
            .checked_add(bn)
            .ok_or(PhisError::Overflow("k_total"))?;
    }
    Ok(total)
}

/// Optimum tabulaire exact nu de T22.3 (sans cellules latentes) et ratio nu / |E_N|.
pub fn t22_3_optimum(n: usize, m_c: usize, b: usize) -> Result<(u128, u128, f64), PhisError> {
    let e_n = bell_restricted_u128(n, b)?;
    let nu = if m_c >= n {
        e_n
    } else if b == 1 {
        1
    } else {
        let k = k_total_u128(m_c, b)?;
        k.checked_sub(m_c as u128)
            .and_then(|v| v.checked_add(1))
            .ok_or(PhisError::Overflow("T22.3 nu"))?
    };
    let ratio = (nu as f64) / (e_n as f64);
    Ok((nu, e_n, ratio))
}

/// Probabilite exacte qu'une feuille de taille N tiree d'octets uniformes sur b
/// soit injective (T24.1(c)) : prod_{i=0}^{N-1} (1 - i/b).
pub fn injective_leaf_prob(n: usize, b: usize) -> f64 {
    if n > b {
        return 0.0;
    }
    let mut p = 1.0_f64;
    let bf = b as f64;
    for i in 0..n {
        p *= 1.0 - (i as f64) / bf;
    }
    p
}

/// Table DP pour tirage uniforme exact sur les partitions de [n] en <= b blocs.
#[derive(Debug, Clone)]
enum BellDp {
    ExactU128 { n: usize, b: usize, stride: usize, table: Vec<u128> },
    LogF64 { n: usize, b: usize, stride: usize, table: Vec<f64> },
}

impl BellDp {
    fn build(n: usize, b: usize) -> Result<Self, PhisError> {
        if n == 0 || b == 0 {
            return Err(PhisError::InvalidDimension("BellDp exige n >= 1 et b >= 1"));
        }
        let max_k = n.min(b);
        let stride = max_k + 1;
        let len = (n + 1)
            .checked_mul(stride)
            .ok_or(PhisError::Overflow("BellDp taille"))?;

        // Tentative exacte u128 (couvre exactement n <= 40 environ).
        let mut exact_ok = true;
        let mut table = vec![0u128; len];
        for k in 0..=max_k {
            table[n * stride + k] = 1;
        }
        'outer: for i in (0..n).rev() {
            let lim = i.min(b);
            for k in 0..=lim {
                let stay = (k as u128).checked_mul(table[(i + 1) * stride + k]);
                let open = if k < b {
                    table[(i + 1) * stride + (k + 1)]
                } else {
                    0
                };
                match stay.and_then(|s| s.checked_add(open)) {
                    Some(v) => table[i * stride + k] = v,
                    None => {
                        exact_ok = false;
                        break 'outer;
                    }
                }
            }
        }
        if exact_ok {
            return Ok(BellDp::ExactU128 { n, b, stride, table });
        }

        // Repli documente en log-espace f64 si u128 deborde (n grand).
        let mut ltable = vec![f64::NEG_INFINITY; len];
        for k in 0..=max_k {
            ltable[n * stride + k] = 0.0;
        }
        for i in (0..n).rev() {
            let lim = i.min(b);
            for k in 0..=lim {
                let log_stay = if k == 0 {
                    f64::NEG_INFINITY
                } else {
                    (k as f64).ln() + ltable[(i + 1) * stride + k]
                };
                let log_open = if k < b {
                    ltable[(i + 1) * stride + (k + 1)]
                } else {
                    f64::NEG_INFINITY
                };
                ltable[i * stride + k] = log_add_exp(log_stay, log_open);
            }
        }
        Ok(BellDp::LogF64 {
            n,
            b,
            stride,
            table: ltable,
        })
    }

    fn is_exact_u128(&self) -> bool {
        matches!(self, BellDp::ExactU128 { .. })
    }

    fn sample(&self, rng: &mut Rng) -> Vec<u8> {
        match self {
            BellDp::ExactU128 { n, b, stride, table } => {
                let mut out = Vec::with_capacity(*n);
                let mut k = 0usize;
                for i in 0..*n {
                    let total = table[i * stride + k];
                    let r = rng.gen_range_u128(total);
                    let open = if k < *b {
                        table[(i + 1) * stride + (k + 1)]
                    } else {
                        0
                    };
                    if r < open {
                        out.push(k as u8);
                        k += 1;
                    } else {
                        let stay_unit = table[(i + 1) * stride + k];
                        let chosen = ((r - open) / stay_unit) as usize;
                        out.push(chosen as u8);
                    }
                }
                out
            }
            BellDp::LogF64 { n, b, stride, table } => {
                let mut out = Vec::with_capacity(*n);
                let mut k = 0usize;
                for i in 0..*n {
                    let log_tot = table[i * stride + k];
                    let p_open = if k < *b {
                        (table[(i + 1) * stride + (k + 1)] - log_tot).exp()
                    } else {
                        0.0
                    };
                    let u = rng.next_f64_unit();
                    if u < p_open || k == 0 {
                        out.push(k as u8);
                        k += 1;
                    } else {
                        let frac = ((u - p_open) / (1.0 - p_open).max(1e-15)).clamp(0.0, 1.0);
                        let chosen = ((frac * k as f64).floor() as usize).min(k - 1);
                        out.push(chosen as u8);
                    }
                }
                out
            }
        }
    }
}

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Loi de feuilles (T24.1(c), C17).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LeafDistribution {
    /// Loi uniforme sur l'ensemble des feuilles de taille N (<= b blocs).
    UniformLeaves,
    /// Processus du restaurant chinois CRP(alpha), conditionne a <= b blocs par rejet.
    Crp { alpha: f64 },
    /// Octets i.i.d. uniformes sur {0, ..., b-1} (temoin negatif T24.1(c)).
    UniformBytes,
}

impl LeafDistribution {
    pub fn name(&self) -> String {
        match self {
            LeafDistribution::UniformLeaves => "uniform_leaves".to_string(),
            LeafDistribution::Crp { alpha } => format!("crp({alpha})"),
            LeafDistribution::UniformBytes => "uniform_bytes".to_string(),
        }
    }
}

/// Echantillonneur precalcule pour une paire (n, b) et une loi de feuilles.
pub struct LeafSampler {
    n: usize,
    b: usize,
    dist: LeafDistribution,
    bell_dp: Option<BellDp>,
}

impl LeafSampler {
    pub fn new(n: usize, b: usize, dist: LeafDistribution) -> Result<Self, PhisError> {
        if n == 0 {
            return Err(PhisError::EmptyPerception);
        }
        if b == 0 || b > 256 {
            return Err(PhisError::InvalidDimension("b doit etre dans 1..=256"));
        }
        if let LeafDistribution::Crp { alpha } = dist {
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(PhisError::InvalidConfig("CRP exige alpha > 0 fini"));
            }
        }
        let bell_dp = match dist {
            LeafDistribution::UniformLeaves => Some(BellDp::build(n, b)?),
            _ => None,
        };
        Ok(Self { n, b, dist, bell_dp })
    }

    pub fn is_exact_u128(&self) -> Option<bool> {
        self.bell_dp.as_ref().map(|dp| dp.is_exact_u128())
    }

    /// Retourne une perception canonique nu(E) dans {0..b-1}^n (croissance restreinte L2.2(iv)).
    pub fn sample_canonical(&self, rng: &mut Rng) -> Result<Vec<u8>, PhisError> {
        match self.dist {
            LeafDistribution::UniformLeaves => Ok(self.bell_dp.as_ref().unwrap().sample(rng)),
            LeafDistribution::Crp { alpha } => {
                // Rejet exact si k > b (si b >= n, jamais rejete).
                for _attempt in 0..10_000 {
                    let mut out = Vec::with_capacity(self.n);
                    let mut counts = Vec::<usize>::with_capacity(self.n.min(self.b));
                    out.push(0);
                    counts.push(1);
                    let mut ok = true;
                    for i in 1..self.n {
                        let denom = (i as f64) + alpha;
                        let u = rng.next_f64_unit() * denom;
                        let mut acc = 0.0_f64;
                        let mut placed = false;
                        for (c, &cnt) in counts.iter().enumerate() {
                            acc += cnt as f64;
                            if u < acc {
                                out.push(c as u8);
                                counts[c] += 1;
                                placed = true;
                                break;
                            }
                        }
                        if !placed {
                            let new_c = counts.len();
                            if new_c >= self.b {
                                ok = false;
                                break;
                            }
                            out.push(new_c as u8);
                            counts.push(1);
                        }
                    }
                    if ok {
                        return Ok(out);
                    }
                }
                Err(PhisError::NumericalFault(
                    "trop de rejets CRP conditionne a <= b blocs",
                ))
            }
            LeafDistribution::UniformBytes => {
                let mut raw = Vec::with_capacity(self.n);
                for _ in 0..self.n {
                    raw.push(rng.gen_range_usize(self.b) as u8);
                }
                Ok(canonicalize_bytes(&raw))
            }
        }
    }

    /// Applique une permutation uniforme dans S(b) au tableau canonique (pour test d'alphabet).
    pub fn sample_permuted(&self, rng: &mut Rng) -> Result<Vec<u8>, PhisError> {
        let canon = self.sample_canonical(rng)?;
        let perm = rng.random_perm(self.b);
        Ok(canon.into_iter().map(|v| perm[v as usize] as u8).collect())
    }
}

/// Canonicalisation autonome nu(raw) en O(N).
pub fn canonicalize_bytes(raw: &[u8]) -> Vec<u8> {
    let mut map = [u32::MAX; 256];
    let mut next_r = 0u32;
    let mut out = Vec::with_capacity(raw.len());
    for &x in raw {
        let idx = x as usize;
        let r = map[idx];
        if r == u32::MAX {
            map[idx] = next_r;
            out.push(next_r as u8);
            next_r += 1;
        } else {
            out.push(r as u8);
        }
    }
    out
}

/// Familles de perceptions structurees pour l'extrapolation E3 (§30).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalFamily {
    /// Motifs periodiques de periode p in 1..=max_period.
    Periodic { max_period: usize },
    /// Deux blocs identiques repetes (p = ceil(n / 2) ou sous-blocs repetes).
    RepeatedBlocks,
    /// Palindromes E[i] == E[n - 1 - i].
    Palindrome,
    /// Feuilles aleatoires uniformes (avec <= b blocs).
    RandomLeaves,
}

impl EvalFamily {
    pub fn name(self) -> &'static str {
        match self {
            EvalFamily::Periodic { .. } => "periodic",
            EvalFamily::RepeatedBlocks => "repeated_blocks",
            EvalFamily::Palindrome => "palindrome",
            EvalFamily::RandomLeaves => "random_leaves",
        }
    }

    pub fn sample(
        self,
        n: usize,
        b: usize,
        rng: &mut Rng,
    ) -> Result<Vec<u8>, PhisError> {
        if n == 0 {
            return Err(PhisError::EmptyPerception);
        }
        match self {
            EvalFamily::Periodic { max_period } => {
                let p_max = max_period.max(1).min(b).min(n);
                let p = 1 + rng.gen_range_usize(p_max);
                let mut motif = Vec::with_capacity(p);
                for _ in 0..p {
                    motif.push(rng.gen_range_usize(b) as u8);
                }
                let seq: Vec<u8> = (0..n).map(|i| motif[i % p]).collect();
                Ok(canonicalize_bytes(&seq))
            }
            EvalFamily::RepeatedBlocks => {
                // Nombre de blocs k in {2, 3, 4} (borne par n).
                let max_k = 4usize.min(n).max(1);
                let k_blocks = if max_k <= 2 {
                    max_k
                } else {
                    2 + rng.gen_range_usize(max_k - 1)
                };
                let block_len = (n + k_blocks - 1) / k_blocks;
                let mut block = Vec::with_capacity(block_len);
                for _ in 0..block_len {
                    block.push(rng.gen_range_usize(b) as u8);
                }
                let seq: Vec<u8> = (0..n).map(|i| block[i % block_len]).collect();
                Ok(canonicalize_bytes(&seq))
            }
            EvalFamily::Palindrome => {
                let half = (n + 1) / 2;
                let mut seq = vec![0u8; n];
                for i in 0..half {
                    let v = rng.gen_range_usize(b) as u8;
                    seq[i] = v;
                    seq[n - 1 - i] = v;
                }
                Ok(canonicalize_bytes(&seq))
            }
            EvalFamily::RandomLeaves => {
                let sampler = LeafSampler::new(n, b, LeafDistribution::UniformLeaves)?;
                sampler.sample_canonical(rng)
            }
        }
    }
}