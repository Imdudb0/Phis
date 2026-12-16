use std::f64::consts::PI;

/// Générateur pseudo-aléatoire déterministe Xoshiro256** (zéro dépendance).
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut sm = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut s = [0u64; 4];
        for slot in &mut s {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    #[inline]
    pub fn index_below(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() as usize) % upper
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.index_below(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Tenseur dense 2D en ligne (row-major) en précision f64.
#[derive(Clone, Debug)]
pub struct Tensor2D {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Tensor2D {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len(), "Dimension mismatch in Tensor2D::from_vec");
        Self { rows, cols, data }
    }

    pub fn xavier_uniform(rows: usize, cols: usize, rng: &mut Rng) -> Self {
        let limit = (6.0 / (rows + cols).max(1) as f64).sqrt();
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            data.push((rng.next_f64() * 2.0 - 1.0) * limit);
        }
        Self { rows, cols, data }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn add_at(&mut self, r: usize, c: usize, delta: f64) {
        self.data[r * self.cols + c] += delta;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    pub fn fill_zero(&mut self) {
        self.data.fill(0.0);
    }

    pub fn add_inplace(&mut self, other: &Tensor2D) {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += *b;
        }
    }

    pub fn add_scaled_inplace(&mut self, other: &Tensor2D, scale: f64) {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += *b * scale;
        }
    }

    pub fn scale_inplace(&mut self, scale: f64) {
        for a in &mut self.data {
            *a *= scale;
        }
    }

    pub fn l2_norm(&self) -> f64 {
        self.data.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    pub fn mse_to(&self, target: &Tensor2D) -> f64 {
        assert_eq!((self.rows, self.cols), (target.rows, target.cols));
        if self.data.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = self
            .data
            .iter()
            .zip(target.data.iter())
            .map(|(a, b)| {
                let d = a - b;
                d * d
            })
            .sum();
        sum_sq / (self.data.len() as f64)
    }

    pub fn max_abs_diff(&self, other: &Tensor2D) -> f64 {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    pub fn slice_rows(&self, start_row: usize, num_rows: usize) -> Tensor2D {
        assert!(start_row + num_rows <= self.rows);
        let start = start_row * self.cols;
        let end = (start_row + num_rows) * self.cols;
        Tensor2D {
            rows: num_rows,
            cols: self.cols,
            data: self.data[start..end].to_vec(),
        }
    }

    pub fn concat_rows(a: &Tensor2D, b: &Tensor2D) -> Tensor2D {
        assert_eq!(a.cols, b.cols);
        let mut data = Vec::with_capacity((a.rows + b.rows) * a.cols);
        data.extend_from_slice(&a.data);
        data.extend_from_slice(&b.data);
        Tensor2D {
            rows: a.rows + b.rows,
            cols: a.cols,
            data,
        }
    }
}

/// C = A * B
pub fn matmul(a: &Tensor2D, b: &Tensor2D) -> Tensor2D {
    assert_eq!(a.cols, b.rows, "matmul shape mismatch: ({},{}) * ({},{})", a.rows, a.cols, b.rows, b.cols);
    let mut out = Tensor2D::zeros(a.rows, b.cols);
    for i in 0..a.rows {
        let a_row = a.row(i);
        let o_row = out.row_mut(i);
        for k in 0..a.cols {
            let aik = a_row[k];
            if aik == 0.0 {
                continue;
            }
            let b_row = b.row(k);
            for j in 0..b.cols {
                o_row[j] += aik * b_row[j];
            }
        }
    }
    out
}

/// Rétropropagation analytique pour C = A * B :
/// grad_a += grad_out * B^T, grad_b += A^T * grad_out
pub fn matmul_backward(
    a: &Tensor2D,
    b: &Tensor2D,
    grad_out: &Tensor2D,
    grad_a: &mut Tensor2D,
    grad_b: &mut Tensor2D,
) {
    assert_eq!((a.rows, b.cols), (grad_out.rows, grad_out.cols));
    for i in 0..a.rows {
        let go_row = grad_out.row(i);
        let ga_row = grad_a.row_mut(i);
        let a_row = a.row(i);
        for k in 0..a.cols {
            let b_row = b.row(k);
            let gb_row = grad_b.row_mut(k);
            let aik = a_row[k];
            let mut sum_ga = 0.0;
            for j in 0..b.cols {
                let g = go_row[j];
                sum_ga += g * b_row[j];
                gb_row[j] += aik * g;
            }
            ga_row[k] += sum_ga;
        }
    }
}

/// C = A * B^T
pub fn matmul_nt(a: &Tensor2D, b: &Tensor2D) -> Tensor2D {
    assert_eq!(a.cols, b.cols, "matmul_nt shape mismatch");
    let mut out = Tensor2D::zeros(a.rows, b.rows);
    for i in 0..a.rows {
        let a_row = a.row(i);
        let o_row = out.row_mut(i);
        for j in 0..b.rows {
            let b_row = b.row(j);
            let mut acc = 0.0;
            for k in 0..a.cols {
                acc += a_row[k] * b_row[k];
            }
            o_row[j] = acc;
        }
    }
    out
}

/// Rétropropagation analytique pour C = A * B^T :
/// grad_a += grad_out * B, grad_b += grad_out^T * A
pub fn matmul_nt_backward(
    a: &Tensor2D,
    b: &Tensor2D,
    grad_out: &Tensor2D,
    grad_a: &mut Tensor2D,
    grad_b: &mut Tensor2D,
) {
    for i in 0..a.rows {
        let a_row = a.row(i);
        let go_row = grad_out.row(i);
        let ga_row = grad_a.row_mut(i);
        for j in 0..b.rows {
            let g = go_row[j];
            let b_row = b.row(j);
            let gb_row = grad_b.row_mut(j);
            for k in 0..a.cols {
                ga_row[k] += g * b_row[k];
                gb_row[k] += g * a_row[k];
            }
        }
    }
}

/// C = A^T * B
pub fn matmul_tn(a: &Tensor2D, b: &Tensor2D) -> Tensor2D {
    assert_eq!(a.rows, b.rows, "matmul_tn shape mismatch");
    let mut out = Tensor2D::zeros(a.cols, b.cols);
    for r in 0..a.rows {
        let a_row = a.row(r);
        let b_row = b.row(r);
        for i in 0..a.cols {
            let ari = a_row[i];
            let o_row = out.row_mut(i);
            for j in 0..b.cols {
                o_row[j] += ari * b_row[j];
            }
        }
    }
    out
}

/// Rétropropagation analytique pour C = A^T * B :
/// grad_a += B * grad_out^T, grad_b += A * grad_out
pub fn matmul_tn_backward(
    a: &Tensor2D,
    b: &Tensor2D,
    grad_out: &Tensor2D,
    grad_a: &mut Tensor2D,
    grad_b: &mut Tensor2D,
) {
    for r in 0..a.rows {
        let a_row = a.row(r);
        let b_row = b.row(r);
        let ga_row = grad_a.row_mut(r);
        let gb_row = grad_b.row_mut(r);
        for i in 0..a.cols {
            let ari = a_row[i];
            let go_row = grad_out.row(i);
            let mut acc_a = 0.0;
            for j in 0..b.cols {
                let g = go_row[j];
                acc_a += b_row[j] * g;
                gb_row[j] += ari * g;
            }
            ga_row[i] += acc_a;
        }
    }
}

#[inline]
pub fn gelu_scalar(x: f64) -> f64 {
    let c = (2.0 / PI).sqrt();
    let inner = c * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
pub fn gelu_grad_scalar(x: f64) -> f64 {
    let c = (2.0 / PI).sqrt();
    let x2 = x * x;
    let x3 = x2 * x;
    let inner = c * (x + 0.044_715 * x3);
    let th = inner.tanh();
    let sech2 = 1.0 - th * th;
    let d_inner = c * (1.0 + 3.0 * 0.044_715 * x2);
    0.5 * (1.0 + th) + 0.5 * x * sech2 * d_inner
}

pub fn gelu(x: &Tensor2D) -> Tensor2D {
    let data = x.data.iter().map(|&v| gelu_scalar(v)).collect();
    Tensor2D::from_vec(x.rows, x.cols, data)
}

pub fn gelu_backward(x: &Tensor2D, grad_out: &Tensor2D) -> Tensor2D {
    let data = x
        .data
        .iter()
        .zip(grad_out.data.iter())
        .map(|(&v, &g)| g * gelu_grad_scalar(v))
        .collect();
    Tensor2D::from_vec(x.rows, x.cols, data)
}

pub fn tanh_act(x: &Tensor2D) -> Tensor2D {
    let data = x.data.iter().map(|&v| v.tanh()).collect();
    Tensor2D::from_vec(x.rows, x.cols, data)
}

pub fn tanh_backward(out: &Tensor2D, grad_out: &Tensor2D) -> Tensor2D {
    let data = out
        .data
        .iter()
        .zip(grad_out.data.iter())
        .map(|(&y, &g)| g * (1.0 - y * y))
        .collect();
    Tensor2D::from_vec(out.rows, out.cols, data)
}

pub fn sigmoid(x: &Tensor2D) -> Tensor2D {
    let data = x
        .data
        .iter()
        .map(|&v| {
            if v >= 0.0 {
                1.0 / (1.0 + (-v).exp())
            } else {
                let e = v.exp();
                e / (1.0 + e)
            }
        })
        .collect();
    Tensor2D::from_vec(x.rows, x.cols, data)
}

pub fn sigmoid_backward(out: &Tensor2D, grad_out: &Tensor2D) -> Tensor2D {
    let data = out
        .data
        .iter()
        .zip(grad_out.data.iter())
        .map(|(&s, &g)| g * s * (1.0 - s))
        .collect();
    Tensor2D::from_vec(out.rows, out.cols, data)
}

pub fn row_softmax(x: &Tensor2D, temperature: f64) -> Tensor2D {
    let mut out = Tensor2D::zeros(x.rows, x.cols);
    let inv_t = 1.0 / temperature.max(1e-6);
    for r in 0..x.rows {
        let xr = x.row(r);
        let or = out.row_mut(r);
        let max_v = xr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for (c, &v) in xr.iter().enumerate() {
            let e = ((v - max_v) * inv_t).exp();
            or[c] = e;
            sum += e;
        }
        let inv_s = 1.0 / sum.max(1e-12);
        for val in or.iter_mut() {
            *val *= inv_s;
        }
    }
    out
}

pub fn row_softmax_backward(probs: &Tensor2D, grad_out: &Tensor2D, temperature: f64) -> Tensor2D {
    let mut grad_in = Tensor2D::zeros(probs.rows, probs.cols);
    let inv_t = 1.0 / temperature.max(1e-6);
    for r in 0..probs.rows {
        let pr = probs.row(r);
        let gr = grad_out.row(r);
        let gir = grad_in.row_mut(r);
        let dot: f64 = pr.iter().zip(gr.iter()).map(|(&p, &g)| p * g).sum();
        for c in 0..probs.cols {
            gir[c] = pr[c] * (gr[c] - dot) * inv_t;
        }
    }
    grad_in
}

/// Couche linéaire entièrement différentiable avec optimiseur AdamW intégré.
#[derive(Clone, Debug)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Tensor2D, // (in_dim, out_dim)
    pub bias: Vec<f64>,   // (out_dim)
    pub grad_w: Tensor2D,
    pub grad_b: Vec<f64>,
    m_w: Tensor2D,
    v_w: Tensor2D,
    m_b: Vec<f64>,
    v_b: Vec<f64>,
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        Self {
            in_dim,
            out_dim,
            weight: Tensor2D::xavier_uniform(in_dim, out_dim, rng),
            bias: vec![0.0; out_dim],
            grad_w: Tensor2D::zeros(in_dim, out_dim),
            grad_b: vec![0.0; out_dim],
            m_w: Tensor2D::zeros(in_dim, out_dim),
            v_w: Tensor2D::zeros(in_dim, out_dim),
            m_b: vec![0.0; out_dim],
            v_b: vec![0.0; out_dim],
        }
    }

    pub fn forward(&self, x: &Tensor2D) -> Tensor2D {
        let mut out = matmul(x, &self.weight);
        for r in 0..out.rows {
            let row = out.row_mut(r);
            for (c, val) in row.iter_mut().enumerate() {
                *val += self.bias[c];
            }
        }
        out
    }

    pub fn backward(&mut self, x: &Tensor2D, grad_out: &Tensor2D) -> Tensor2D {
        let mut grad_x = Tensor2D::zeros(x.rows, x.cols);
        matmul_backward(x, &self.weight, grad_out, &mut grad_x, &mut self.grad_w);
        for r in 0..grad_out.rows {
            let gr = grad_out.row(r);
            for (c, &g) in gr.iter().enumerate() {
                self.grad_b[c] += g;
            }
        }
        grad_x
    }

    pub fn zero_grad(&mut self) {
        self.grad_w.fill_zero();
        self.grad_b.fill(0.0);
    }

    pub fn step_adamw(
        &mut self,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: usize,
    ) {
        let t = step.max(1) as f64;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);

        for i in 0..self.weight.data.len() {
            let g = self.grad_w.data[i].clamp(-5.0, 5.0);
            self.m_w.data[i] = beta1 * self.m_w.data[i] + (1.0 - beta1) * g;
            self.v_w.data[i] = beta2 * self.v_w.data[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m_w.data[i] / bc1;
            let v_hat = self.v_w.data[i] / bc2;
            let w = self.weight.data[i];
            self.weight.data[i] = w - lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * w);
        }

        for c in 0..self.out_dim {
            let g = self.grad_b[c].clamp(-5.0, 5.0);
            self.m_b[c] = beta1 * self.m_b[c] + (1.0 - beta1) * g;
            self.v_b[c] = beta2 * self.v_b[c] + (1.0 - beta2) * g * g;
            let m_hat = self.m_b[c] / bc1;
            let v_hat = self.v_b[c] / bc2;
            self.bias[c] -= lr * (m_hat / (v_hat.sqrt() + eps));
        }
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_u64(buf, self.in_dim as u64);
        write_u64(buf, self.out_dim as u64);
        write_f64_slice(buf, &self.weight.data);
        write_f64_slice(buf, &self.bias);
    }

    pub fn read_from(data: &[u8], offset: &mut usize) -> Result<Self, String> {
        let in_dim = read_u64(data, offset)? as usize;
        let out_dim = read_u64(data, offset)? as usize;
        let w_data = read_f64_vec(data, offset, in_dim * out_dim)?;
        let bias = read_f64_vec(data, offset, out_dim)?;
        Ok(Self {
            in_dim,
            out_dim,
            weight: Tensor2D::from_vec(in_dim, out_dim, w_data),
            bias,
            grad_w: Tensor2D::zeros(in_dim, out_dim),
            grad_b: vec![0.0; out_dim],
            m_w: Tensor2D::zeros(in_dim, out_dim),
            v_w: Tensor2D::zeros(in_dim, out_dim),
            m_b: vec![0.0; out_dim],
            v_b: vec![0.0; out_dim],
        })
    }
}

#[derive(Clone, Debug)]
pub struct LayerNormCache {
    pub x_hat: Tensor2D,
    pub inv_std: Vec<f64>,
}

/// Normalisation de couche (LayerNorm) différentiable avec AdamW.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub dim: usize,
    pub gamma: Vec<f64>,
    pub beta: Vec<f64>,
    pub grad_gamma: Vec<f64>,
    pub grad_beta: Vec<f64>,
    m_g: Vec<f64>,
    v_g: Vec<f64>,
    m_b: Vec<f64>,
    v_b: Vec<f64>,
}

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
            grad_gamma: vec![0.0; dim],
            grad_beta: vec![0.0; dim],
            m_g: vec![0.0; dim],
            v_g: vec![0.0; dim],
            m_b: vec![0.0; dim],
            v_b: vec![0.0; dim],
        }
    }

    pub fn forward(&self, x: &Tensor2D) -> (Tensor2D, LayerNormCache) {
        assert_eq!(x.cols, self.dim);
        let mut out = Tensor2D::zeros(x.rows, x.cols);
        let mut x_hat = Tensor2D::zeros(x.rows, x.cols);
        let mut inv_std = vec![0.0; x.rows];
        let d = self.dim as f64;
        let eps = 1e-6;

        for r in 0..x.rows {
            let xr = x.row(r);
            let mean = xr.iter().sum::<f64>() / d;
            let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / d;
            let istd = 1.0 / (var + eps).sqrt();
            inv_std[r] = istd;

            let xh_r = x_hat.row_mut(r);
            let out_r = out.row_mut(r);
            for c in 0..self.dim {
                let norm_v = (xr[c] - mean) * istd;
                xh_r[c] = norm_v;
                out_r[c] = norm_v * self.gamma[c] + self.beta[c];
            }
        }
        (out, LayerNormCache { x_hat, inv_std })
    }

    pub fn backward(&mut self, cache: &LayerNormCache, grad_out: &Tensor2D) -> Tensor2D {
        let mut grad_x = Tensor2D::zeros(grad_out.rows, grad_out.cols);
        let d = self.dim as f64;

        for r in 0..grad_out.rows {
            let go = grad_out.row(r);
            let xh = cache.x_hat.row(r);
            let istd = cache.inv_std[r];
            let gx = grad_x.row_mut(r);

            let mut sum_dy = 0.0;
            let mut sum_dy_xh = 0.0;
            for c in 0..self.dim {
                self.grad_gamma[c] += go[c] * xh[c];
                self.grad_beta[c] += go[c];
                let dy = go[c] * self.gamma[c];
                sum_dy += dy;
                sum_dy_xh += dy * xh[c];
            }
            for c in 0..self.dim {
                let dy = go[c] * self.gamma[c];
                gx[c] = (istd / d) * (d * dy - sum_dy - xh[c] * sum_dy_xh);
            }
        }
        grad_x
    }

    pub fn zero_grad(&mut self) {
        self.grad_gamma.fill(0.0);
        self.grad_beta.fill(0.0);
    }

    pub fn step_adamw(&mut self, lr: f64, beta1: f64, beta2: f64, eps: f64, step: usize) {
        let t = step.max(1) as f64;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);
        for c in 0..self.dim {
            let gg = self.grad_gamma[c].clamp(-5.0, 5.0);
            self.m_g[c] = beta1 * self.m_g[c] + (1.0 - beta1) * gg;
            self.v_g[c] = beta2 * self.v_g[c] + (1.0 - beta2) * gg * gg;
            self.gamma[c] -= lr * ((self.m_g[c] / bc1) / ((self.v_g[c] / bc2).sqrt() + eps));

            let gb = self.grad_beta[c].clamp(-5.0, 5.0);
            self.m_b[c] = beta1 * self.m_b[c] + (1.0 - beta1) * gb;
            self.v_b[c] = beta2 * self.v_b[c] + (1.0 - beta2) * gb * gb;
            self.beta[c] -= lr * ((self.m_b[c] / bc1) / ((self.v_b[c] / bc2).sqrt() + eps));
        }
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_u64(buf, self.dim as u64);
        write_f64_slice(buf, &self.gamma);
        write_f64_slice(buf, &self.beta);
    }

    pub fn read_from(data: &[u8], offset: &mut usize) -> Result<Self, String> {
        let dim = read_u64(data, offset)? as usize;
        let gamma = read_f64_vec(data, offset, dim)?;
        let beta = read_f64_vec(data, offset, dim)?;
        Ok(Self {
            dim,
            gamma,
            beta,
            grad_gamma: vec![0.0; dim],
            grad_beta: vec![0.0; dim],
            m_g: vec![0.0; dim],
            v_g: vec![0.0; dim],
            m_b: vec![0.0; dim],
            v_b: vec![0.0; dim],
        })
    }
}

pub fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn read_u64(data: &[u8], offset: &mut usize) -> Result<u64, String> {
    if *offset + 8 > data.len() {
        return Err("Fin de fichier inattendue lors de la lecture u64".to_string());
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&data[*offset..*offset + 8]);
    *offset += 8;
    Ok(u64::from_le_bytes(arr))
}

pub fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn read_f64(data: &[u8], offset: &mut usize) -> Result<f64, String> {
    if *offset + 8 > data.len() {
        return Err("Fin de fichier inattendue lors de la lecture f64".to_string());
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&data[*offset..*offset + 8]);
    *offset += 8;
    Ok(f64::from_le_bytes(arr))
}

pub fn write_f64_slice(buf: &mut Vec<u8>, slice: &[f64]) {
    for &v in slice {
        write_f64(buf, v);
    }
}

pub fn read_f64_vec(data: &[u8], offset: &mut usize, count: usize) -> Result<Vec<f64>, String> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(read_f64(data, offset)?);
    }
    Ok(out)
}