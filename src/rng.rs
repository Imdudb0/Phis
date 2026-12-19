//! Deterministic zero-dependency PRNG: SplitMix64 seeding + Xoshiro256**.

#[derive(Clone, Debug)]
pub struct Rng {
    state: [u64; 4],
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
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

    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1]
            .wrapping_mul(5)
            .rotate_left(7)
            .wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform float in [0, 1).
    pub fn next_f64_01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform float in [0, 1).
    pub fn next_f32_01(&mut self) -> f32 {
        let bits = self.next_u64() >> 40;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Uniform integer in 0..upper (upper > 0). Rejection-sampled to avoid modulo bias.
    pub fn next_usize(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "next_usize upper bound must be > 0");
        let bound = upper as u64;
        let zone = u64::MAX - (u64::MAX % bound);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % bound) as usize;
            }
        }
    }

    /// Standard normal N(0, 1) via Box-Muller transform.
    pub fn next_normal_f64(&mut self) -> f64 {
        let u1 = self.next_f64_01().max(1e-300);
        let u2 = self.next_f64_01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Sample an index from a normalized probability vector (f32).
    pub fn sample_categorical_f32(&mut self, probs: &[f32]) -> usize {
        assert!(!probs.is_empty(), "empty categorical distribution");
        let u = self.next_f32_01();
        let mut acc = 0.0f32;
        for (idx, &p) in probs.iter().enumerate() {
            acc += p;
            if u < acc {
                return idx;
            }
        }
        probs.len() - 1
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}
