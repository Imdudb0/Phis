use crate::Rng;

pub const F: usize = 9;
pub const H: usize = 12;
pub const LEN: usize = F + H * F + H + H;

#[derive(Clone)]
pub struct Theta(pub Vec<f32>);

impl Theta {
    pub fn prior(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut w = vec![0.0; LEN];
        w[0] = 4.0; // a priori : la clause qui explique le plus
        for v in &mut w[F..F + H * F] {
            *v = rng.unit() - 0.5;
        }
        for v in &mut w[F + H * F + H..] {
            *v = 0.2 * (rng.unit() - 0.5);
        }
        Theta(w)
    }

    /// (score, couche cachée) ; la seconde servira au gradient.
    pub fn forward(&self, x: &[f32; F]) -> (f32, [f32; H]) {
        let (lin, rest) = self.0.split_at(F);
        let (w1, rest) = rest.split_at(H * F);
        let (b1, v) = rest.split_at(H);
        let mut h = [0.0; H];
        let mut s: f32 = lin.iter().zip(x).map(|(a, b)| a * b).sum();
        for k in 0..H {
            let z: f32 = w1[k * F..(k + 1) * F].iter().zip(x).map(|(a, b)| a * b).sum();
            h[k] = (z + b1[k]).tanh();
            s += v[k] * h[k];
        }
        (s, h)
    }

    /// g += coef · ∂score/∂θ
    pub fn add_grad(&self, g: &mut [f32], x: &[f32; F], h: &[f32; H], coef: f32) {
        let v = &self.0[F + H * F + H..];
        for i in 0..F {
            g[i] += coef * x[i];
        }
        for k in 0..H {
            let d = coef * v[k] * (1.0 - h[k] * h[k]);
            for i in 0..F {
                g[F + k * F + i] += d * x[i];
            }
            g[F + H * F + k] += d;
            g[F + H * F + H + k] += coef * h[k];
        }
    }
}