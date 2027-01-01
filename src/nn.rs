//! MLP 7-16-16-1 + Adam, zéro dépendance.
pub const FEATS: usize = 7;
const HIDDEN: usize = 16;

/// SplitMix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Uniforme dans [-1, 1).
    pub fn signed(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

#[derive(Clone)]
struct Param {
    v: Vec<f32>,
    g: Vec<f32>,
    m: Vec<f32>,
    s: Vec<f32>,
}

impl Param {
    fn new(v: Vec<f32>) -> Self {
        let zero = vec![0.0; v.len()];
        Param { g: zero.clone(), m: zero.clone(), s: zero, v }
    }

    fn adam(&mut self, lr: f32, t: i32) {
        let (b1, b2) = (0.9_f32, 0.999_f32);
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        for i in 0..self.v.len() {
            let g = self.g[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.s[i] = b2 * self.s[i] + (1.0 - b2) * g * g;
            self.v[i] -= lr * (self.m[i] / c1) / ((self.s[i] / c2).sqrt() + 1e-8);
            self.g[i] = 0.0;
        }
    }
}

#[derive(Clone)]
struct Dense {
    w: Param,
    b: Param,
    n_in: usize,
}

impl Dense {
    fn new(n_in: usize, n_out: usize, rng: &mut Rng) -> Self {
        let r = (6.0 / (n_in + n_out) as f32).sqrt();
        let w = (0..n_in * n_out).map(|_| r * rng.signed()).collect();
        Dense { w: Param::new(w), b: Param::new(vec![0.0; n_out]), n_in }
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        self.w
            .v
            .chunks(self.n_in)
            .zip(&self.b.v)
            .map(|(row, b)| b + row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>())
            .collect()
    }

    /// Accumule les gradients et renvoie dL/dx.
    fn backward(&mut self, x: &[f32], dz: &[f32]) -> Vec<f32> {
        let mut dx = vec![0.0; self.n_in];
        for (o, &d) in dz.iter().enumerate() {
            self.b.g[o] += d;
            for i in 0..self.n_in {
                let k = o * self.n_in + i;
                self.w.g[k] += d * x[i];
                dx[i] += d * self.w.v[k];
            }
        }
        dx
    }
}

pub struct Activation {
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    pub p: f32,
}

#[derive(Clone)]
pub struct Policy {
    l1: Dense,
    l2: Dense,
    l3: Dense,
    t: i32,
}

impl Policy {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let l1 = Dense::new(FEATS, HIDDEN, &mut rng);
        let l2 = Dense::new(HIDDEN, HIDDEN, &mut rng);
        let l3 = Dense::new(HIDDEN, 1, &mut rng);
        Policy { l1, l2, l3, t: 0 }
    }

    pub fn eval(&self, x: &[f32; FEATS]) -> Activation {
        let h1: Vec<f32> = self.l1.forward(x).into_iter().map(f32::tanh).collect();
        let h2: Vec<f32> = self.l2.forward(&h1).into_iter().map(f32::tanh).collect();
        let z = self.l3.forward(&h2)[0];
        Activation { h1, h2, p: 1.0 / (1.0 + (-z).exp()) }
    }

    /// Entropie croisée sur des couples (situation, issue de SA simulation).
    pub fn learn(&mut self, batch: &[([f32; FEATS], f32)], lr: f32) {
        if batch.is_empty() {
            return;
        }
        let scale = 1.0 / batch.len() as f32;
        for (x, target) in batch {
            let a = self.eval(x);
            let mut d2 = self.l3.backward(&a.h2, &[(a.p - target) * scale]);
            d2.iter_mut().zip(&a.h2).for_each(|(d, h)| *d *= 1.0 - h * h);
            let mut d1 = self.l2.backward(&a.h1, &d2);
            d1.iter_mut().zip(&a.h1).for_each(|(d, h)| *d *= 1.0 - h * h);
            self.l1.backward(x, &d1);
        }
        self.t += 1;
        for layer in [&mut self.l1, &mut self.l2, &mut self.l3] {
            layer.w.adam(lr, self.t);
            layer.b.adam(lr, self.t);
        }
    }
}