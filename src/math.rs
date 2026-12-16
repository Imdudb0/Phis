/// Générateur pseudo-aléatoire SplitMix64 + Xoroshiro128+ (aucun mot-clé `gen`).
#[derive(Clone, Debug)]
pub struct Rng {
    s0: u64,
    s1: u64,
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let s0 = splitmix64(&mut z);
        let s1 = splitmix64(&mut z);
        Self {
            s0: if s0 == 0 && s1 == 0 { 1 } else { s0 },
            s1,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s0 = self.s0;
        let mut s1 = self.s1;
        let result = s0.wrapping_add(s1);
        s1 ^= s0;
        self.s0 = s0.rotate_left(24) ^ s1 ^ (s1 << 16);
        self.s1 = s1.rotate_left(37);
        result
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Uniforme sur [0, 1)
        let v = (self.next_u64() >> 40) as f32;
        v * (1.0 / ((1u64 << 24) as f32))
    }

    #[inline]
    pub fn range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        if hi_excl <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }

    pub fn normal_f32(&mut self, std_dev: f32) -> f32 {
        let u1 = (self.next_f32()).max(1e-7);
        let u2 = self.next_f32();
        let z0 = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        z0 * std_dev
    }

    pub fn shuffle_slice<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.range_usize(0, i + 1);
            slice.swap(i, j);
        }
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
pub fn tanh_grad(y: f32) -> f32 {
    1.0 - y * y
}

/// Softmax en place sur une tranche, retourne l'indice max.
pub fn softmax_inplace(logits: &[f32], out: &mut [f32]) {
    let n = logits.len();
    debug_assert_eq!(n, out.len());
    if n == 0 {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let e = (logits[i] - max_v).exp();
        out[i] = e;
        sum += e;
    }
    let inv = if sum > 1e-12 { 1.0 / sum } else { 1.0 / (n as f32) };
    for v in out.iter_mut() {
        *v *= inv;
    }
}

pub fn softmax_backward(probs: &[f32], d_probs: &[f32], d_logits: &mut [f32]) {
    let mut dot = 0.0f32;
    for i in 0..probs.len() {
        dot += probs[i] * d_probs[i];
    }
    for i in 0..probs.len() {
        d_logits[i] += probs[i] * (d_probs[i] - dot);
    }
}

/// Normalisation L2 d'un vecteur. Retourne la norme utilisée.
pub fn l2_normalize(x: &[f32], out: &mut [f32], eps: f32) -> f32 {
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let norm = (sq + eps).sqrt();
    let inv = 1.0 / norm;
    for i in 0..x.len() {
        out[i] = x[i] * inv;
    }
    norm
}

pub fn l2_normalize_backward(out: &[f32], norm: f32, d_out: &[f32], d_x: &mut [f32]) {
    let mut dot = 0.0f32;
    for i in 0..out.len() {
        dot += out[i] * d_out[i];
    }
    let inv = 1.0 / norm;
    for i in 0..out.len() {
        d_x[i] += (d_out[i] - out[i] * dot) * inv;
    }
}

// ---------------------------------------------------------------------------
// Couches linéaires et LayerNorm explicites (poids séparés des gradients)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LinearParams {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>, // [out_dim * in_dim]
    pub b: Vec<f32>, // [out_dim]
}

#[derive(Clone, Debug)]
pub struct LinearGrads {
    pub dw: Vec<f32>,
    pub db: Vec<f32>,
}

impl LinearParams {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng, scale: f32) -> Self {
        let std_dev = scale / (in_dim as f32).sqrt();
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            w.push(rng.normal_f32(std_dev));
        }
        let b = vec![0.0; out_dim];
        Self { in_dim, out_dim, w, b }
    }

    pub fn zeros_grad(&self) -> LinearGrads {
        LinearGrads {
            dw: vec![0.0; self.w.len()],
            db: vec![0.0; self.b.len()],
        }
    }

    /// Forward sur `rows` vecteurs contigus (`x`: `[rows * in_dim]`, `y`: `[rows * out_dim]`).
    pub fn forward(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        debug_assert_eq!(x.len(), rows * self.in_dim);
        debug_assert_eq!(y.len(), rows * self.out_dim);
        for r in 0..rows {
            let xr = &x[r * self.in_dim..(r + 1) * self.in_dim];
            let yr = &mut y[r * self.out_dim..(r + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let wr = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = self.b[o];
                for i in 0..self.in_dim {
                    acc += xr[i] * wr[i];
                }
                yr[o] = acc;
            }
        }
    }

    /// Backward accumulant dans `d_x` et `grads`.
    pub fn backward(
        &self,
        x: &[f32],
        rows: usize,
        d_y: &[f32],
        d_x: &mut [f32],
        grads: &mut LinearGrads,
    ) {
        debug_assert_eq!(x.len(), rows * self.in_dim);
        debug_assert_eq!(d_y.len(), rows * self.out_dim);
        debug_assert_eq!(d_x.len(), rows * self.in_dim);
        for r in 0..rows {
            let xr = &x[r * self.in_dim..(r + 1) * self.in_dim];
            let dyr = &d_y[r * self.out_dim..(r + 1) * self.out_dim];
            let dxr = &mut d_x[r * self.in_dim..(r + 1) * self.in_dim];
            for o in 0..self.out_dim {
                let go = dyr[o];
                grads.db[o] += go;
                let wr = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
                let dwr = &mut grads.dw[o * self.in_dim..(o + 1) * self.in_dim];
                for i in 0..self.in_dim {
                    dwr[i] += go * xr[i];
                    dxr[i] += go * wr[i];
                }
            }
        }
    }

    pub fn param_count(&self) -> usize {
        self.w.len() + self.b.len()
    }
}

impl LinearGrads {
    pub fn zero(&mut self) {
        self.dw.fill(0.0);
        self.db.fill(0.0);
    }

    pub fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.dw.iter_mut().zip(&other.dw) {
            *a += *b;
        }
        for (a, b) in self.db.iter_mut().zip(&other.db) {
            *a += *b;
        }
    }
}

#[derive(Clone, Debug)]
pub struct LayerNormParams {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LayerNormGrads {
    pub dgamma: Vec<f32>,
    pub dbeta: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LayerNormCache {
    pub rows: usize,
    pub dim: usize,
    pub xhat: Vec<f32>,
    pub inv_std: Vec<f32>,
}

impl LayerNormParams {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
        }
    }

    pub fn zeros_grad(&self) -> LayerNormGrads {
        LayerNormGrads {
            dgamma: vec![0.0; self.dim],
            dbeta: vec![0.0; self.dim],
        }
    }

    pub fn forward(&self, x: &[f32], rows: usize) -> (Vec<f32>, LayerNormCache) {
        let d = self.dim;
        debug_assert_eq!(x.len(), rows * d);
        let mut y = vec![0.0; rows * d];
        let mut xhat = vec![0.0; rows * d];
        let mut inv_std = vec![0.0; rows];
        let inv_d = 1.0 / (d as f32);

        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            let yr = &mut y[r * d..(r + 1) * d];
            let xhr = &mut xhat[r * d..(r + 1) * d];

            let mut mean = 0.0f32;
            for &v in xr {
                mean += v;
            }
            mean *= inv_d;

            let mut var = 0.0f32;
            for &v in xr {
                let diff = v - mean;
                var += diff * diff;
            }
            var *= inv_d;
            let inv_s = 1.0 / (var + 1e-5).sqrt();
            inv_std[r] = inv_s;

            for i in 0..d {
                let xh = (xr[i] - mean) * inv_s;
                xhr[i] = xh;
                yr[i] = xh * self.gamma[i] + self.beta[i];
            }
        }
        (
            y,
            LayerNormCache {
                rows,
                dim: d,
                xhat,
                inv_std,
            },
        )
    }

    pub fn backward(
        &self,
        cache: &LayerNormCache,
        d_y: &[f32],
        d_x: &mut [f32],
        grads: &mut LayerNormGrads,
    ) {
        let d = self.dim;
        let inv_d = 1.0 / (d as f32);
        for r in 0..cache.rows {
            let dyr = &d_y[r * d..(r + 1) * d];
            let xhr = &cache.xhat[r * d..(r + 1) * d];
            let dxr = &mut d_x[r * d..(r + 1) * d];
            let inv_s = cache.inv_std[r];

            let mut sum_dxhat = 0.0f32;
            let mut sum_dxhat_xhat = 0.0f32;
            for i in 0..d {
                let g = dyr[i];
                grads.dgamma[i] += g * xhr[i];
                grads.dbeta[i] += g;
                let dxhat = g * self.gamma[i];
                sum_dxhat += dxhat;
                sum_dxhat_xhat += dxhat * xhr[i];
            }
            let mean_dxhat = sum_dxhat * inv_d;
            let mean_dxhat_xhat = sum_dxhat_xhat * inv_d;

            for i in 0..d {
                let dxhat = dyr[i] * self.gamma[i];
                dxr[i] += inv_s * (dxhat - mean_dxhat - xhr[i] * mean_dxhat_xhat);
            }
        }
    }

    pub fn param_count(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }
}

impl LayerNormGrads {
    pub fn zero(&mut self) {
        self.dgamma.fill(0.0);
        self.dbeta.fill(0.0);
    }

    pub fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.dgamma.iter_mut().zip(&other.dgamma) {
            *a += *b;
        }
        for (a, b) in self.dbeta.iter_mut().zip(&other.dbeta) {
            *a += *b;
        }
    }
}

// ---------------------------------------------------------------------------
// Optimiseur AdamW sur vecteurs plats
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct AdamState {
    pub step: u64,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamState {
    pub fn new(total_params: usize) -> Self {
        Self {
            step: 0,
            m: vec![0.0; total_params],
            v: vec![0.0; total_params],
        }
    }

    pub fn step_update(
        &mut self,
        params: &mut [&mut f32],
        grads: &[f32],
        lr: f32,
        weight_decay: f32,
        grad_clip_norm: f32,
    ) {
        debug_assert_eq!(params.len(), grads.len());
        debug_assert_eq!(params.len(), self.m.len());
        self.step += 1;

        let mut g_sq = 0.0f32;
        for &g in grads {
            if g.is_finite() {
                g_sq += g * g;
            }
        }
        let g_norm = g_sq.sqrt();
        let clip_scale = if g_norm > grad_clip_norm && g_norm > 0.0 {
            grad_clip_norm / g_norm
        } else {
            1.0
        };

        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);

        for i in 0..params.len() {
            let g = if grads[i].is_finite() {
                grads[i] * clip_scale
            } else {
                0.0
            };
            let m_new = b1 * self.m[i] + (1.0 - b1) * g;
            let v_new = b2 * self.v[i] + (1.0 - b2) * g * g;
            self.m[i] = m_new;
            self.v[i] = v_new;
            let m_hat = m_new / bc1;
            let v_hat = v_new / bc2;
            let p = *params[i];
            let updated = p * (1.0 - lr * weight_decay) - lr * m_hat / (v_hat.sqrt() + eps);
            *params[i] = updated;
        }
    }
}