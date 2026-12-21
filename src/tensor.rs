use crate::rng::Rng;

/// Opérateurs tensoriels plats (ligne-majeure) appartenant strictement à C_NN,
/// avec passe forward et équations adjointes exactes (zéro emprunt mutable imbriqué).

#[inline]
pub fn heaviside(u: f64) -> f64 {
    if u > 0.0 { 1.0 } else { 0.0 }
}

#[inline]
pub fn sigmoid(u: f64) -> f64 {
    if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        let e = u.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn d_heaviside_st(u: f64, tau_h: f64) -> f64 {
    let s = sigmoid(u / tau_h);
    s * (1.0 - s) / tau_h
}

#[inline]
pub fn softplus(u: f64) -> f64 {
    if u > 20.0 {
        u
    } else if u < -20.0 {
        u.exp()
    } else {
        u.exp().ln_1p()
    }
}

/// GELU C^infini (approximation tanh exacte avec sa dérivée analytique exacte).
#[inline]
pub fn gelu(u: f64) -> f64 {
    let k = (2.0 / std::f64::consts::PI).sqrt();
    let inner = k * (u + 0.044715 * u * u * u);
    0.5 * u * (1.0 + inner.tanh())
}

#[inline]
pub fn d_gelu(u: f64) -> f64 {
    let k = (2.0 / std::f64::consts::PI).sqrt();
    let inner = k * (u + 0.044715 * u * u * u);
    let t = inner.tanh();
    0.5 * (1.0 + t) + 0.5 * u * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * u * u)
}

#[inline]
pub fn relu(u: f64) -> f64 {
    if u > 0.0 { u } else { 0.0 }
}

/// max(u, v) = v + (u - v) * H(u - v) (exact même à égalité, dans C_NN).
#[inline]
pub fn nn_max(u: f64, v: f64) -> f64 {
    v + (u - v) * heaviside(u - v)
}

/// Arbre binaire de max sur un slice (M8 : réalisable dans C_NN, exact à égalité).
pub fn tree_max(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    if vals.len() == 1 {
        return vals[0];
    }
    let mut cur = vals.to_vec();
    let mut next = Vec::with_capacity((cur.len() + 1) / 2);
    while cur.len() > 1 {
        next.clear();
        let mut i = 0;
        while i + 1 < cur.len() {
            next.push(nn_max(cur[i], cur[i + 1]));
            i += 2;
        }
        if i < cur.len() {
            next.push(cur[i]);
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur[0]
}

/// C = A * B (m x k) * (k x n) -> (m x n), ajout dans out.
pub fn matmul_add(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, out: &mut [f64]) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let o_row = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                o_row[j] += av * b_row[j];
            }
        }
    }
}

pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    matmul_add(a, b, m, k, n, &mut out);
    out
}

/// Adjoint exact de C += A * B : dA += dC * B^T, dB += A^T * dC.
pub fn matmul_bwd(
    a: &[f64],
    b: &[f64],
    dc: &[f64],
    m: usize,
    k: usize,
    n: usize,
    da: &mut [f64],
    db: &mut [f64],
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    for i in 0..m {
        let dc_row = &dc[i * n..(i + 1) * n];
        let a_row = &a[i * k..(i + 1) * k];
        let da_row = &mut da[i * k..(i + 1) * k];
        for p in 0..k {
            let b_row = &b[p * n..(p + 1) * n];
            let mut acc = 0.0;
            for j in 0..n {
                acc += dc_row[j] * b_row[j];
            }
            da_row[p] += acc;
            let av = a_row[p];
            if av != 0.0 {
                let db_row = &mut db[p * n..(p + 1) * n];
                for j in 0..n {
                    db_row[j] += av * dc_row[j];
                }
            }
        }
    }
}

/// Affine par ligne : Y = X * W + 1 * b^T (m x k) * (k x n) + (n).
pub fn linear_fwd(x: &[f64], w: &[f64], b: Option<&[f64]>, m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut y = vec![0.0; m * n];
    if let Some(bias) = b {
        for i in 0..m {
            y[i * n..(i + 1) * n].copy_from_slice(bias);
        }
    }
    matmul_add(x, w, m, k, n, &mut y);
    y
}

pub fn linear_bwd(
    x: &[f64],
    w: &[f64],
    dy: &[f64],
    m: usize,
    k: usize,
    n: usize,
    dx: &mut [f64],
    dw: &mut [f64],
    db: Option<&mut [f64]>,
) {
    matmul_bwd(x, w, dy, m, k, n, dx, dw);
    if let Some(db_out) = db {
        for i in 0..m {
            let dy_row = &dy[i * n..(i + 1) * n];
            for j in 0..n {
                db_out[j] += dy_row[j];
            }
        }
    }
}

/// RMSNorm par ligne : Y_{i,:} = gamma * Z_{i,:} / sqrt(mean(Z_{i,:}^2) + eps).
pub fn rmsnorm_fwd(z: &[f64], gamma: &[f64], rows: usize, d: usize, eps: f64) -> (Vec<f64>, Vec<f64>) {
    if rows == 0 || d == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut y = vec![0.0; rows * d];
    let mut inv_rms = vec![0.0; rows];
    let inv_d = 1.0 / (d as f64);
    for i in 0..rows {
        let row = &z[i * d..(i + 1) * d];
        let mut sq = 0.0;
        for &v in row {
            sq += v * v;
        }
        let inv = 1.0 / (sq * inv_d + eps).sqrt();
        inv_rms[i] = inv;
        let out_row = &mut y[i * d..(i + 1) * d];
        for j in 0..d {
            out_row[j] = gamma[j] * row[j] * inv;
        }
    }
    (y, inv_rms)
}

pub fn rmsnorm_bwd(
    z: &[f64],
    gamma: &[f64],
    inv_rms: &[f64],
    dy: &[f64],
    rows: usize,
    d: usize,
    dz: &mut [f64],
    dgamma: &mut [f64],
) {
    if rows == 0 || d == 0 {
        return;
    }
    let inv_d = 1.0 / (d as f64);
    for i in 0..rows {
        let row = &z[i * d..(i + 1) * d];
        let dy_row = &dy[i * d..(i + 1) * d];
        let dz_row = &mut dz[i * d..(i + 1) * d];
        let inv = inv_rms[i];
        let mut dot = 0.0;
        for j in 0..d {
            let g = dy_row[j] * gamma[j];
            dot += g * row[j];
            dgamma[j] += dy_row[j] * row[j] * inv;
        }
        let coeff = inv * inv * inv_d * dot;
        for j in 0..d {
            let g = dy_row[j] * gamma[j];
            dz_row[j] += inv * (g - row[j] * coeff);
        }
    }
}

/// Softmax masqué 1D (§2.0) : 0 si sum(m)==0, one-hot exact si sum(m)==1.
pub fn softmax_masked_fwd(z: &[f64], mask: &[f64], tau: f64, eps: f64, out: &mut [f64]) -> (usize, f64, f64) {
    let n = z.len();
    let mut count = 0usize;
    let mut only_idx = 0usize;
    let mut zmax = f64::NEG_INFINITY;
    for j in 0..n {
        if mask[j] > 0.5 {
            count += 1;
            only_idx = j;
            if z[j] > zmax {
                zmax = z[j];
            }
        }
    }
    out.fill(0.0);
    if count == 0 {
        return (0, 0.0, 0.0);
    }
    if count == 1 {
        out[only_idx] = 1.0;
        return (1, zmax, 1.0 + eps);
    }
    let inv_tau = 1.0 / tau;
    let mut sum = eps;
    for j in 0..n {
        if mask[j] > 0.5 {
            let w = ((z[j] - zmax) * inv_tau).exp();
            out[j] = w;
            sum += w;
        }
    }
    let inv_sum = 1.0 / sum;
    for j in 0..n {
        out[j] *= inv_sum;
    }
    (count, zmax, sum)
}

/// Adjoint exact de softmax_masked (valide même avec +eps au dénominateur).
pub fn softmax_masked_bwd(p: &[f64], count: usize, tau: f64, dp: &[f64], dz: &mut [f64]) {
    if count <= 1 {
        return;
    }
    let inv_tau = 1.0 / tau;
    let mut dot = 0.0;
    for j in 0..p.len() {
        dot += p[j] * dp[j];
    }
    for j in 0..p.len() {
        if p[j] != 0.0 {
            dz[j] += inv_tau * p[j] * (dp[j] - dot);
        }
    }
}

/// Projection ST-Gumbel / ST-argmax masquée (bris d'égalité par plus petit indice, §3.0(8)).
/// Renvoie (q_hard_out, q_soft, chosen_idx, active_count, zmax, sum_denom).
pub fn stgumbel_masked_fwd(
    z: &[f64],
    mask: &[f64],
    tau: f64,
    rng: Option<&mut Rng>,
    eps: f64,
    q_out: &mut [f64],
    q_soft: &mut [f64],
    logits_noisy: &mut [f64],
) -> (Option<usize>, usize, f64, f64) {
    let n = z.len();
    q_out.fill(0.0);
    q_soft.fill(0.0);
    match rng {
        Some(r) => {
            for j in 0..n {
                logits_noisy[j] = z[j] + if mask[j] > 0.5 { r.gumbel() } else { 0.0 };
            }
        }
        None => {
            logits_noisy.copy_from_slice(z);
        }
    }
    let (count, zmax, denom) = softmax_masked_fwd(logits_noisy, mask, tau, eps, q_soft);
    if count == 0 {
        return (None, 0, 0.0, 0.0);
    }
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let mut found = false;
    for j in 0..n {
        if mask[j] > 0.5 {
            if !found || logits_noisy[j] > best_val {
                best_val = logits_noisy[j];
                best_idx = j;
                found = true;
            }
        }
    }
    q_out[best_idx] = 1.0;
    (Some(best_idx), count, zmax, denom)
}

#[derive(Clone, Debug)]
pub struct FfnCache {
    pub x: Vec<f64>,
    pub pre: Vec<f64>,
    pub act: Vec<f64>,
    pub rows: usize,
    pub d_h: usize,
}

pub fn ffn_fwd(
    x: &[f64],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
    rows: usize,
    d_h: usize,
) -> (Vec<f64>, FfnCache) {
    let d_ff = 4 * d_h;
    if rows == 0 {
        return (
            Vec::new(),
            FfnCache {
                x: Vec::new(),
                pre: Vec::new(),
                act: Vec::new(),
                rows: 0,
                d_h,
            },
        );
    }
    let pre = linear_fwd(x, w1, Some(b1), rows, d_h, d_ff);
    let act: Vec<f64> = pre.iter().map(|&u| gelu(u)).collect();
    let out = linear_fwd(&act, w2, Some(b2), rows, d_ff, d_h);
    (
        out,
        FfnCache {
            x: x.to_vec(),
            pre,
            act,
            rows,
            d_h,
        },
    )
}

pub fn ffn_bwd(
    cache: &FfnCache,
    w1: &[f64],
    w2: &[f64],
    dout: &[f64],
    dx: &mut [f64],
    dw1: &mut [f64],
    db1: &mut [f64],
    dw2: &mut [f64],
    db2: &mut [f64],
) {
    if cache.rows == 0 {
        return;
    }
    let d_ff = 4 * cache.d_h;
    let mut dact = vec![0.0; cache.rows * d_ff];
    linear_bwd(&cache.act, w2, dout, cache.rows, d_ff, cache.d_h, &mut dact, dw2, Some(db2));
    let mut dpre = vec![0.0; cache.rows * d_ff];
    for idx in 0..dpre.len() {
        dpre[idx] = dact[idx] * d_gelu(cache.pre[idx]);
    }
    linear_bwd(&cache.x, w1, &dpre, cache.rows, cache.d_h, d_ff, dx, dw1, Some(db1));
}

#[derive(Clone, Debug)]
pub struct MhaCache {
    pub q: Vec<f64>,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub q_proj: Vec<f64>,
    pub k_proj: Vec<f64>,
    pub v_proj: Vec<f64>,
    pub attn: Vec<f64>,       // n_heads * n_q * n_k
    pub counts: Vec<usize>,   // n_heads * n_q
    pub o_cat: Vec<f64>,      // n_q * d_h
    pub n_q: usize,
    pub n_k: usize,
    pub d_h: usize,
    pub n_heads: usize,
}

/// MHA standard sans biais (§2.0). W_Q, W_K, W_V : [head 0 | head 1 | ...] en colonnes (d_h x d_h).
pub fn mha_fwd(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    mask: &[f64], // n_q x n_k
    wq: &[f64],
    wk: &[f64],
    wv: &[f64],
    wo: &[f64],
    n_q: usize,
    n_k: usize,
    d_h: usize,
    n_heads: usize,
    eps: f64,
) -> (Vec<f64>, MhaCache) {
    if n_q == 0 || n_k == 0 {
        return (
            vec![0.0; n_q * d_h],
            MhaCache {
                q: q.to_vec(),
                k: k.to_vec(),
                v: v.to_vec(),
                q_proj: Vec::new(),
                k_proj: Vec::new(),
                v_proj: Vec::new(),
                attn: Vec::new(),
                counts: Vec::new(),
                o_cat: vec![0.0; n_q * d_h],
                n_q,
                n_k,
                d_h,
                n_heads,
            },
        );
    }
    let d_k = d_h / n_heads;
    let scale = 1.0 / (d_k as f64).sqrt();
    let q_proj = matmul(q, wq, n_q, d_h, d_h);
    let k_proj = matmul(k, wk, n_k, d_h, d_h);
    let v_proj = matmul(v, wv, n_k, d_h, d_h);
    let mut attn = vec![0.0; n_heads * n_q * n_k];
    let mut counts = vec![0usize; n_heads * n_q];
    let mut o_cat = vec![0.0; n_q * d_h];
    let mut scores = vec![0.0; n_k];

    for h in 0..n_heads {
        let col0 = h * d_k;
        for i in 0..n_q {
            let qi = &q_proj[i * d_h + col0..i * d_h + col0 + d_k];
            for j in 0..n_k {
                let kj = &k_proj[j * d_h + col0..j * d_h + col0 + d_k];
                let mut dot = 0.0;
                for c in 0..d_k {
                    dot += qi[c] * kj[c];
                }
                scores[j] = dot * scale;
            }
            let a_off = (h * n_q + i) * n_k;
            let (cnt, _, _) = softmax_masked_fwd(
                &scores,
                &mask[i * n_k..(i + 1) * n_k],
                1.0,
                eps,
                &mut attn[a_off..a_off + n_k],
            );
            counts[h * n_q + i] = cnt;
            let oi = &mut o_cat[i * d_h + col0..i * d_h + col0 + d_k];
            for j in 0..n_k {
                let aij = attn[a_off + j];
                if aij == 0.0 {
                    continue;
                }
                let vj = &v_proj[j * d_h + col0..j * d_h + col0 + d_k];
                for c in 0..d_k {
                    oi[c] += aij * vj[c];
                }
            }
        }
    }
    let out = matmul(&o_cat, wo, n_q, d_h, d_h);
    (
        out,
        MhaCache {
            q: q.to_vec(),
            k: k.to_vec(),
            v: v.to_vec(),
            q_proj,
            k_proj,
            v_proj,
            attn,
            counts,
            o_cat,
            n_q,
            n_k,
            d_h,
            n_heads,
        },
    )
}

pub fn mha_bwd(
    cache: &MhaCache,
    wq: &[f64],
    wk: &[f64],
    wv: &[f64],
    wo: &[f64],
    dout: &[f64],
    dq: &mut [f64],
    dk: &mut [f64],
    dv: &mut [f64],
    dwq: &mut [f64],
    dwk: &mut [f64],
    dwv: &mut [f64],
    dwo: &mut [f64],
) {
    if cache.n_q == 0 || cache.n_k == 0 {
        return;
    }
    let n_q = cache.n_q;
    let n_k = cache.n_k;
    let d_h = cache.d_h;
    let n_heads = cache.n_heads;
    let d_k = d_h / n_heads;
    let scale = 1.0 / (d_k as f64).sqrt();

    let mut do_cat = vec![0.0; n_q * d_h];
    matmul_bwd(&cache.o_cat, wo, dout, n_q, d_h, d_h, &mut do_cat, dwo);

    let mut dq_proj = vec![0.0; n_q * d_h];
    let mut dk_proj = vec![0.0; n_k * d_h];
    let mut dv_proj = vec![0.0; n_k * d_h];
    let mut da_row = vec![0.0; n_k];
    let mut ds_row = vec![0.0; n_k];

    for h in 0..n_heads {
        let col0 = h * d_k;
        for i in 0..n_q {
            let a_off = (h * n_q + i) * n_k;
            let a_row = &cache.attn[a_off..a_off + n_k];
            let doi = &do_cat[i * d_h + col0..i * d_h + col0 + d_k];
            for j in 0..n_k {
                let aij = a_row[j];
                let vj = &cache.v_proj[j * d_h + col0..j * d_h + col0 + d_k];
                let dvj = &mut dv_proj[j * d_h + col0..j * d_h + col0 + d_k];
                let mut acc = 0.0;
                for c in 0..d_k {
                    acc += doi[c] * vj[c];
                    dvj[c] += aij * doi[c];
                }
                da_row[j] = acc;
            }
            ds_row.fill(0.0);
            softmax_masked_bwd(a_row, cache.counts[h * n_q + i], 1.0, &da_row, &mut ds_row);
            let qi = &cache.q_proj[i * d_h + col0..i * d_h + col0 + d_k];
            let dqi = &mut dq_proj[i * d_h + col0..i * d_h + col0 + d_k];
            for j in 0..n_k {
                let g = ds_row[j] * scale;
                if g == 0.0 {
                    continue;
                }
                let kj = &cache.k_proj[j * d_h + col0..j * d_h + col0 + d_k];
                let dkj = &mut dk_proj[j * d_h + col0..j * d_h + col0 + d_k];
                for c in 0..d_k {
                    dqi[c] += g * kj[c];
                    dkj[c] += g * qi[c];
                }
            }
        }
    }

    matmul_bwd(&cache.q, wq, &dq_proj, n_q, d_h, d_h, dq, dwq);
    matmul_bwd(&cache.k, wk, &dk_proj, n_k, d_h, d_h, dk, dwk);
    matmul_bwd(&cache.v, wv, &dv_proj, n_k, d_h, d_h, dv, dwv);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_gelu_and_rmsnorm_and_softmax_bwd() {
        let h = 1e-6;
        for u in [-3.0, -0.7, 0.0, 0.5, 2.1] {
            let num = (gelu(u + h) - gelu(u - h)) / (2.0 * h);
            assert!((num - d_gelu(u)).abs() < 1e-8);
        }

        let z = [0.5, -1.2, 2.0, 0.3];
        let g = [1.1, 0.8, 1.3, 0.9];
        let dy = [0.2, -0.5, 0.7, -0.1];
        let (_y, inv) = rmsnorm_fwd(&z, &g, 1, 4, 1e-6);
        let mut dz = [0.0; 4];
        let mut dg = [0.0; 4];
        rmsnorm_bwd(&z, &g, &inv, &dy, 1, 4, &mut dz, &mut dg);
        for i in 0..4 {
            let mut zp = z;
            let mut zm = z;
            zp[i] += h;
            zm[i] -= h;
            let (yp, _) = rmsnorm_fwd(&zp, &g, 1, 4, 1e-6);
            let (ym, _) = rmsnorm_fwd(&zm, &g, 1, 4, 1e-6);
            let num: f64 = (0..4).map(|k| dy[k] * (yp[k] - ym[k]) / (2.0 * h)).sum();
            assert!((num - dz[i]).abs() < 1e-7);
        }

        let mask = [1.0, 1.0, 0.0, 1.0];
        let mut p = [0.0; 4];
        let (cnt, _, _) = softmax_masked_fwd(&z, &mask, 0.7, 1e-6, &mut p);
        let mut dz2 = [0.0; 4];
        softmax_masked_bwd(&p, cnt, 0.7, &dy, &mut dz2);
        for i in 0..4 {
            let mut zp = z;
            let mut zm = z;
            zp[i] += h;
            zm[i] -= h;
            let mut pp = [0.0; 4];
            let mut pm = [0.0; 4];
            softmax_masked_fwd(&zp, &mask, 0.7, 1e-6, &mut pp);
            softmax_masked_fwd(&zm, &mask, 0.7, 1e-6, &mut pm);
            let num: f64 = (0..4).map(|k| dy[k] * (pp[k] - pm[k]) / (2.0 * h)).sum();
            assert!((num - dz2[i]).abs() < 1e-7);
        }
        assert_eq!(dz2[2], 0.0);
    }

    #[test]
    fn check_tree_max() {
        assert_eq!(tree_max(&[0.2, 0.5, 0.5, 0.1, 0.3]), 0.5);
        assert_eq!(tree_max(&[0.7]), 0.7);
    }
}