pub mod calib;
pub mod judge;
pub mod loss;
pub mod model;
pub mod moule;
pub mod search;
pub mod stream;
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
    if x.iter().all(|&v| v == 0) {
        // orbite dégénérée : le test de permutation serait vide
        let one = moule::Clause::Run { p: 1, lo: 0, hi: moule::OPEN };
        return judge::judge(&[one], e).map(|v| v.c).unwrap_or_default();
    }
    let deltas = stream::schedule(n);
    let mut best = search::Found::default();
    for fam in search::LADDER {
        let f = |u: &[u32]| stream::conclude(&model.theta, fam, u, &deltas);
        let h = f(&x);
        if h.key > best.key && calib::accept(&model.cfg, &x, &h, &f) {
            best = h;
        }
    }
    judge::judge(&best.moule, e).map(|v| v.c).unwrap_or_default()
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

    #[test]
    fn rupture() {
        let e = [b"ab".repeat(8), b"c".repeat(16)].concat();
        assert_eq!(ask(&m(), &e), b"abc");
    }

    #[test]
    fn noise_is_silent() {
        let (model, mut rng) = (m(), Rng(42));
        let loud = (0..50)
            .filter(|_| {
                let e: Vec<u8> = (0..24).map(|_| (rng.next() & 1) as u8).collect();
                !ask(&model, &e).is_empty()
            })
            .count();
        assert!(loud <= 2, "{loud}/50");
    }

    #[test]
    fn first_write_is_passive() {
        let (model, x) = (m(), canon(&b"ab".repeat(8)));
        let d = stream::schedule(x.len());
        let traj = stream::run(&x, &d, &mut |v: &[u32], b: &[Vec<moule::Clause>]| {
            search::abduce(&model.theta, v, search::Family::One, b)
        });
        assert!(!traj[0].abduced && traj[0].cur.is_none());
        assert!(traj[1..].iter().all(|s| s.abduced));
    }
}