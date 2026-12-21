/// PRNG déterministe xoshiro256++ + SplitMix64 (zéro dépendance, zéro mot-clé réservé).
#[derive(Clone, Debug)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        let mut s = seed;
        let state = [
            splitmix64(&mut s),
            splitmix64(&mut s),
            splitmix64(&mut s),
            splitmix64(&mut s),
        ];
        Self { state }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Flottant uniforme dans [0, 1).
    #[inline]
    pub fn next_f64_01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Flottant uniforme strictement dans (eps, 1 - eps) pour ln() sûr.
    #[inline]
    pub fn next_f64_open01(&mut self) -> f64 {
        let u = self.next_f64_01();
        u.clamp(1e-15, 1.0 - 1e-15)
    }

    /// Uniforme dans [lo, hi].
    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64_01()
    }

    /// Entier uniforme sans biais dans [0, bound).
    pub fn usize_below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "bound doit être > 0");
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let x = self.next_u64();
            if x >= threshold {
                return (x % b) as usize;
            }
        }
    }

    /// Entier uniforme dans [lo, hi] inclus.
    #[inline]
    pub fn usize_range(&mut self, lo: usize, hi: usize) -> usize {
        assert!(lo <= hi);
        lo + self.usize_below(hi - lo + 1)
    }

    /// Normale standard par Box-Muller.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Loi Gumbel(0, 1) : -ln(-ln(U)).
    #[inline]
    pub fn gumbel(&mut self) -> f64 {
        let u = self.next_f64_open01();
        -(-u.ln()).ln()
    }

    /// Remplit un slice de bruits Gumbel(0, 1) indépendants.
    pub fn fill_gumbel(&mut self, out: &mut [f64]) {
        for v in out.iter_mut() {
            *v = self.gumbel();
        }
    }

    /// Permutation aléatoire uniforme par Fisher-Yates.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        let mut i = n - 1;
        while i > 0 {
            let j = self.usize_below(i + 1);
            slice.swap(i, j);
            i -= 1;
        }
    }

    /// Tire une permutation uniforme pi dans S_256.
    pub fn random_perm_sa(&mut self) -> [u8; 256] {
        let mut perm = [0u8; 256];
        for (i, slot) in perm.iter_mut().enumerate() {
            *slot = i as u8;
        }
        self.shuffle(&mut perm);
        perm
    }

    /// Fork déterministe pour isoler des flux stochastiques.
    pub fn fork(&mut self) -> Self {
        let s = self.next_u64();
        Self::from_seed(s)
    }
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_determinism_and_perm() {
        let mut r1 = Rng::from_seed(42);
        let mut r2 = Rng::from_seed(42);
        for _ in 0..100 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }
        let p = r1.random_perm_sa();
        let mut seen = [false; 256];
        for b in p {
            assert!(!seen[b as usize]);
            seen[b as usize] = true;
        }
    }

    #[test]
    fn rng_gumbel_finite() {
        let mut r = Rng::from_seed(123);
        for _ in 0..10_000 {
            assert!(r.gumbel().is_finite());
        }
    }
}