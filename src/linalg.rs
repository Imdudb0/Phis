//! Flat zero-dependency tensor math and analytical backward primitives.
//! Design rule: forward functions borrow `&[f32]` and write to fresh `Vec<f32>`
//! or disjoint `&mut [f32]`; backward functions accumulate into `&mut [f32]`
//! without nested mutable borrows or dynamic tapes.

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut next_split = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut r = z;
            r = (r ^ (r >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            r = (r ^ (r >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            r ^ (r >> 31)
        };
        let s0 = next_split();
        let s1 = next_split();
        let s2 = next_split();
        let s3 = next_split();
        Self { s: [s0, s1, s2, s3] }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let res = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline]
    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    /// Uniform float in [0, 1).
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Approximate standard normal via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        r * theta.cos()
    }

    pub fn xavier_vec(&mut self, out_dim: usize, in_dim: usize, scale: f32) -> Vec<f32> {
        let bound = scale * (2.0 / ((out_dim + in_dim).max(1) as f32)).sqrt();
        let mut v = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            v.push(self.next_normal() * bound);
        }
        v
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn sigmoid_bwd(y: f32, dy: f32) -> f32 {
    dy * y * (1.0 - y)
}

#[inline]
pub fn tanh_vec(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v.tanh()).collect()
}

#[inline]
pub fn tanh_bwd_add(y: &[f32], dy: &[f32], dx: &mut [f32]) {
    for i in 0..y.len() {
        dx[i] += dy[i] * (1.0 - y[i] * y[i]);
    }
}

#[inline]
pub fn sigmoid_vec(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| sigmoid(v)).collect()
}

#[inline]
pub fn sigmoid_bwd_add(y: &[f32], dy: &[f32], dx: &mut [f32]) {
    for i in 0..y.len() {
        dx[i] += dy[i] * y[i] * (1.0 - y[i]);
    }
}

#[inline]
pub fn silu_vec(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v * sigmoid(v)).collect()
}

#[inline]
pub fn silu_bwd_add(x: &[f32], dy: &[f32], dx: &mut [f32]) {
    for i in 0..x.len() {
        let s = sigmoid(x[i]);
        dx[i] += dy[i] * (s + x[i] * s * (1.0 - s));
    }
}

#[inline]
pub fn vec_add(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; a.len()];
    for i in 0..a.len() {
        out[i] = a[i] + b[i];
    }
    out
}

#[inline]
pub fn vec_add_inplace(dst: &mut [f32], src: &[f32]) {
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Linear layer over `rows` vectors: `y[r, o] = b[o] + sum_i x[r, i] * w[o, i]`.
/// `w` is stored row-major as `[out_dim, in_dim]`.
pub fn linear_fwd(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = b[o];
            for i in 0..in_dim {
                acc += xr[i] * wo[i];
            }
            yr[o] = acc;
        }
    }
    y
}

pub fn linear_bwd(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) {
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let dxr = &mut dx[r * in_dim..(r + 1) * in_dim];
        let dyr = &dy[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let g = dyr[o];
            db[o] += g;
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let dwo = &mut dw[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                dwo[i] += g * xr[i];
                dxr[i] += g * wo[i];
            }
        }
    }
}

/// Matrix multiply `C = A * B`, A: [m, k], B: [k, n], C: [m, n].
pub fn matmul_nn_fwd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            let bp = &b[p * n..(p + 1) * n];
            let ci = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                ci[j] += aip * bp[j];
            }
        }
    }
    c
}

pub fn matmul_nn_bwd(
    a: &[f32],
    b: &[f32],
    dc: &[f32],
    da: &mut [f32],
    db: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        let dci = &dc[i * n..(i + 1) * n];
        for p in 0..k {
            let aip = a[i * k + p];
            let bp = &b[p * n..(p + 1) * n];
            let dbp = &mut db[p * n..(p + 1) * n];
            let mut acc = 0.0f32;
            for j in 0..n {
                acc += dci[j] * bp[j];
                dbp[j] += aip * dci[j];
            }
            da[i * k + p] += acc;
        }
    }
}

/// Matrix multiply `C = A * B^T`, A: [m, k], B: [n, k], C: [m, n].
pub fn matmul_nt_fwd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        let ai = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let bj = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += ai[p] * bj[p];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

pub fn matmul_nt_bwd(
    a: &[f32],
    b: &[f32],
    dc: &[f32],
    da: &mut [f32],
    db: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        let ai = &a[i * k..(i + 1) * k];
        let dai = &mut da[i * k..(i + 1) * k];
        for j in 0..n {
            let g = dc[i * n + j];
            let bj = &b[j * k..(j + 1) * k];
            let dbj = &mut db[j * k..(j + 1) * k];
            for p in 0..k {
                dai[p] += g * bj[p];
                dbj[p] += g * ai[p];
            }
        }
    }
}

/// Matrix multiply `C = A^T * B`, A: [k, m], B: [k, n], C: [m, n].
pub fn matmul_tn_fwd(a: &[f32], b: &[f32], k: usize, m: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for p in 0..k {
        let ap = &a[p * m..(p + 1) * m];
        let bp = &b[p * n..(p + 1) * n];
        for i in 0..m {
            let api = ap[i];
            let ci = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                ci[j] += api * bp[j];
            }
        }
    }
    c
}

pub fn matmul_tn_bwd(
    a: &[f32],
    b: &[f32],
    dc: &[f32],
    da: &mut [f32],
    db: &mut [f32],
    k: usize,
    m: usize,
    n: usize,
) {
    for p in 0..k {
        let ap = &a[p * m..(p + 1) * m];
        let bp = &b[p * n..(p + 1) * n];
        let dap = &mut da[p * m..(p + 1) * m];
        let dbp = &mut db[p * n..(p + 1) * n];
        for i in 0..m {
            let dci = &dc[i * n..(i + 1) * n];
            let api = ap[i];
            let mut acc = 0.0f32;
            for j in 0..n {
                acc += bp[j] * dci[j];
                dbp[j] += api * dci[j];
            }
            dap[i] += acc;
        }
    }
}

/// Softmax over rows with binary mask (`mask[j] == 0.0` sets logit to masked out).
/// If all entries in a row are masked out, outputs all zeros (avoids NaN).
pub fn softmax_rows_masked_fwd(
    logits: &[f32],
    mask: &[f32],
    rows: usize,
    cols: usize,
    temp: f32,
) -> Vec<f32> {
    let inv_t = 1.0 / temp.max(1e-4);
    let mut probs = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let lr = &logits[r * cols..(r + 1) * cols];
        let pr = &mut probs[r * cols..(r + 1) * cols];
        let mut max_v = f32::NEG_INFINITY;
        for c in 0..cols {
            if mask[c] > 0.5 {
                let s = lr[c] * inv_t;
                if s > max_v {
                    max_v = s;
                }
            }
        }
        if !max_v.is_finite() {
            continue;
        }
        let mut sum = 0.0f32;
        for c in 0..cols {
            if mask[c] > 0.5 {
                let e = (lr[c] * inv_t - max_v).exp();
                pr[c] = e;
                sum += e;
            }
        }
        if sum > 0.0 {
            let inv_s = 1.0 / sum;
            for c in 0..cols {
                pr[c] *= inv_s;
            }
        }
    }
    probs
}

pub fn softmax_rows_masked_bwd(
    probs: &[f32],
    mask: &[f32],
    dprobs: &[f32],
    dlogits: &mut [f32],
    rows: usize,
    cols: usize,
    temp: f32,
) {
    let inv_t = 1.0 / temp.max(1e-4);
    for r in 0..rows {
        let pr = &probs[r * cols..(r + 1) * cols];
        let dpr = &dprobs[r * cols..(r + 1) * cols];
        let dlr = &mut dlogits[r * cols..(r + 1) * cols];
        let mut dp = 0.0f32;
        for c in 0..cols {
            if mask[c] > 0.5 {
                dp += pr[c] * dpr[c];
            }
        }
        for c in 0..cols {
            if mask[c] > 0.5 {
                dlr[c] += pr[c] * (dpr[c] - dp) * inv_t;
            }
        }
    }
}

/// Row-wise LayerNorm cache and ops (`gamma`, `beta` length `dim`).
pub struct LayerNormCache {
    pub x_hat: Vec<f32>,
    pub inv_std: Vec<f32>,
}

pub fn layernorm_fwd(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    rows: usize,
    dim: usize,
) -> (Vec<f32>, LayerNormCache) {
    let eps = 1e-5f32;
    let mut y = vec![0.0f32; rows * dim];
    let mut x_hat = vec![0.0f32; rows * dim];
    let mut inv_std = vec![0.0f32; rows];
    let inv_d = 1.0 / (dim.max(1) as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut y[r * dim..(r + 1) * dim];
        let xhr = &mut x_hat[r * dim..(r + 1) * dim];
        let mut mu = 0.0f32;
        for &v in xr {
            mu += v;
        }
        mu *= inv_d;
        let mut var = 0.0f32;
        for &v in xr {
            let d = v - mu;
            var += d * d;
        }
        var *= inv_d;
        let s = 1.0 / (var + eps).sqrt();
        inv_std[r] = s;
        for i in 0..dim {
            let h = (xr[i] - mu) * s;
            xhr[i] = h;
            yr[i] = gamma[i] * h + beta[i];
        }
    }
    (y, LayerNormCache { x_hat, inv_std })
}

pub fn layernorm_bwd(
    cache: &LayerNormCache,
    gamma: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    dgamma: &mut [f32],
    dbeta: &mut [f32],
    rows: usize,
    dim: usize,
) {
    let d_f = dim.max(1) as f32;
    for r in 0..rows {
        let xhr = &cache.x_hat[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let s = cache.inv_std[r];
        let mut sum1 = 0.0f32;
        let mut sum2 = 0.0f32;
        for i in 0..dim {
            dgamma[i] += dyr[i] * xhr[i];
            dbeta[i] += dyr[i];
            let dxh = dyr[i] * gamma[i];
            sum1 += dxh;
            sum2 += dxh * xhr[i];
        }
        let scale = s / d_f;
        for i in 0..dim {
            let dxh = dyr[i] * gamma[i];
            dxr[i] += scale * (d_f * dxh - sum1 - xhr[i] * sum2);
        }
    }
}

/// Mean-pool rows masked by `mask: [rows]`, returning `[dim]`.
pub fn masked_mean_pool_fwd(x: &[f32], mask: &[f32], rows: usize, dim: usize) -> (Vec<f32>, f32) {
    let mut denom = 0.0f32;
    for &m in &mask[..rows] {
        denom += m;
    }
    let eff = denom.max(1.0);
    let mut out = vec![0.0f32; dim];
    for r in 0..rows {
        let m = mask[r];
        if m == 0.0 {
            continue;
        }
        let xr = &x[r * dim..(r + 1) * dim];
        for i in 0..dim {
            out[i] += m * xr[i];
        }
    }
    let inv = 1.0 / eff;
    for v in &mut out {
        *v *= inv;
    }
    (out, eff)
}

pub fn masked_mean_pool_bwd(
    mask: &[f32],
    eff: f32,
    dout: &[f32],
    dx: &mut [f32],
    rows: usize,
    dim: usize,
) {
    let inv = 1.0 / eff;
    for r in 0..rows {
        let m = mask[r];
        if m == 0.0 {
            continue;
        }
        let scale = m * inv;
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        for i in 0..dim {
            dxr[i] += scale * dout[i];
        }
    }
}

/// Shannon entropy row average over valid masked rows (for pointer sharpness reg).
pub fn row_entropy_fwd(probs: &[f32], row_mask: &[f32], col_mask: &[f32], rows: usize, cols: usize) -> (f32, f32) {
    let mut total_rows = 0.0f32;
    let mut sum_ent = 0.0f32;
    let eps = 1e-7f32;
    for r in 0..rows {
        if row_mask[r] <= 0.5 {
            continue;
        }
        total_rows += 1.0;
        let pr = &probs[r * cols..(r + 1) * cols];
        for c in 0..cols {
            if col_mask[c] > 0.5 {
                let p = pr[c].max(eps);
                sum_ent -= pr[c] * p.ln();
            }
        }
    }
    let eff = total_rows.max(1.0);
    (sum_ent / eff, eff)
}

pub fn row_entropy_bwd(
    probs: &[f32],
    row_mask: &[f32],
    col_mask: &[f32],
    d_loss: f32,
    eff_rows: f32,
    dprobs: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let scale = d_loss / eff_rows;
    let eps = 1e-7f32;
    for r in 0..rows {
        if row_mask[r] <= 0.5 {
            continue;
        }
        let pr = &probs[r * cols..(r + 1) * cols];
        let dpr = &mut dprobs[r * cols..(r + 1) * cols];
        for c in 0..cols {
            if col_mask[c] > 0.5 {
                let p = pr[c].max(eps);
                dpr[c] -= scale * (p.ln() + 1.0);
            }
        }
    }
}

/// Pairwise BCE loss on symmetric/full matrix `pred` in [0, 1] against `target` in {0, 1}.
/// Masked by `mask[i] * mask[j]` for valid perception coordinates.
pub fn matrix_bce_fwd(
    pred: &[f32],
    target: &[f32],
    mask: &[f32],
    size: usize,
) -> (f32, f32) {
    let eps = 1e-6f32;
    let mut sum = 0.0f32;
    let mut count = 0.0f32;
    for i in 0..size {
        if mask[i] <= 0.5 {
            continue;
        }
        for j in 0..size {
            if mask[j] <= 0.5 {
                continue;
            }
            let p = pred[i * size + j].clamp(eps, 1.0 - eps);
            let t = target[i * size + j];
            sum -= t * p.ln() + (1.0 - t) * (1.0 - p).ln();
            count += 1.0;
        }
    }
    let eff = count.max(1.0);
    (sum / eff, eff)
}

pub fn matrix_bce_bwd(
    pred: &[f32],
    target: &[f32],
    mask: &[f32],
    d_loss: f32,
    eff_pairs: f32,
    dpred: &mut [f32],
    size: usize,
) {
    let eps = 1e-6f32;
    let scale = d_loss / eff_pairs;
    for i in 0..size {
        if mask[i] <= 0.5 {
            continue;
        }
        for j in 0..size {
            if mask[j] <= 0.5 {
                continue;
            }
            let idx = i * size + j;
            let p = pred[idx].clamp(eps, 1.0 - eps);
            let t = target[idx];
            // d(-t ln p - (1-t) ln(1-p))/dp = (p - t) / (p * (1 - p)),
            // clamped softly on denominator for numerical stability.
            let denom = (p * (1.0 - p)).max(1e-4);
            dpred[idx] += scale * ((p - t) / denom).clamp(-50.0, 50.0);
        }
    }
}

/// Global L2 norm of a gradient vector slice.
pub fn vec_l2_norm(v: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for &x in v {
        s += x * x;
    }
    s.sqrt()
}

pub fn vec_scale(v: &mut [f32], factor: f32) {
    for x in v {
        *x *= factor;
    }
}
