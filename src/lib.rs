pub mod calib;
pub mod judge;
pub mod model;
pub mod moule;
pub mod search;
pub mod theta;

pub const MAX_N: usize = 4096;

/// π(E) : θ, la recherche et la calibration ne voient que ceci.
pub fn canon(e: &[u8]) -> Vec<u32> {
    let mut rank = [u32::MAX; 256];
    let mut next = 0;
    e.iter()
        .map(|&b| {
            let r = &mut rank[b as usize];
            if *r == u32::MAX {
                *r = next;
                next += 1;
            }
            *r
        })
        .collect()
}

/// SplitMix64
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
    pub fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            xs.swap(i, self.below(i + 1));
        }
    }
}

/// La mémoire est locale à l'appel, donc vide à chaque ask.
pub fn ask(model: &model::Model, e: &[u8]) -> Vec<u8> {
    let n = e.len();
    if n < 2 || n > MAX_N {
        return Vec::new();
    }
    let x = canon(e);
    let moule = if x.iter().all(|&v| v == 0) {
        // orbite dégénérée : le test de permutation serait vide
        vec![moule::Clause::Run { p: 1, lo: 0, hi: moule::OPEN }]
    } else {
        let found = search::abduce(&model.theta, &x);
        if !calib::accept(&model.theta, &model.cfg, &x, &found) {
            return Vec::new();
        }
        found.moule
    };
    judge::judge(&moule, e).map(|v| v.c).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn m() -> model::Model {
        model::Model::new(theta::Theta::prior(1))
    }

    #[test]
    fn smoke() {
        assert_eq!(ask(&m(), &b"ab".repeat(8)), b"ab");
        assert_eq!(ask(&m(), b"aaaaaaaa"), b"a");
        assert!(ask(&m(), b"x").is_empty());
        assert!(ask(&m(), b"0123456789").is_empty());
    }

    #[test]
    fn m3_hadamard() {
        let cl = moule::Clause::Run { p: 2, lo: 0, hi: moule::OPEN };
        let (pos, rho) = judge::compile(&[cl], 3);
        assert_eq!(pos, [0]);
        assert_eq!(rho, [Some(0), None, Some(0)]);
    }
}