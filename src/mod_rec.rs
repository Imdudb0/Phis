use crate::ALPHABET_SIZE;
use crate::params::Theta;
use crate::safe_denom;
use crate::tensor::{linear_bwd, linear_fwd, matmul, matmul_bwd, sigmoid, softmax_masked_bwd, softmax_masked_fwd, tree_max};

/// Cache incrémental O(rho*d + ell_C) pour la Phase C (inclus dans beta_snap, C3).
#[derive(Clone, Debug)]
pub struct PhaseCCache {
    pub s_state: Vec<f64>, // rho * d
    pub e_sum: f64,
    pub n_steps: usize,
    pub rho: usize,
    pub ell_c: usize,
}

impl PhaseCCache {
    pub fn from_init(s0: &[f64], rho: usize, ell_c: usize) -> Self {
        Self {
            s_state: s0.to_vec(),
            e_sum: 0.0,
            n_steps: 0,
            rho,
            ell_c,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StepOut {
    pub s_next: Vec<f64>,
    pub p_hat: [f64; ALPHABET_SIZE],
    pub p_x: f64,
    pub p_inf: f64,
    pub inf_idx: usize,
    pub e_base: f64,
    pub nll: f64,
}

#[derive(Clone, Debug)]
pub struct StepCache {
    pub x_t: u8,
    pub rho: usize,
    pub ell_c: usize,
    pub d: usize,
    pub k_f: usize,
    pub s_prev: Vec<f64>,
    pub alpha_prev: Vec<f64>,
    pub alpha_cnt: usize,
    pub w_obs: Vec<f64>,
    pub deg: Vec<f64>,
    pub inv_deg: Vec<f64>,
    pub c_col: Vec<f64>,
    pub g_b: Vec<f64>,
    pub fs_list: Vec<Vec<f64>>,    // k_f + 1
    pub ctx_list: Vec<Vec<f64>>,   // k_f + 1
    pub gamma_list: Vec<Vec<f64>>, // k_f + 1
    pub m_src: Vec<f64>,
    pub z_term: Vec<f64>,
    pub f_gate: Vec<f64>,
    pub i_gate: Vec<f64>,
    pub u_cand: Vec<f64>,
    pub comb: Vec<f64>,
    pub inf_idx: usize,
    pub p_x: f64,
}

/// Un pas récurrent Step_Theta (compatible C_{t-1} * B_t^T corrigé en C4 : b = B * (C * e_{x_t})).
/// Mode dense différentiable (pour l'entraînement et vérification C_NN).
pub fn step_fwd(
    theta: &Theta,
    s_prev: &[f64],
    f_mats: &[f64], // k_f * rho * rho
    b_mat: &[f64],  // rho * ell_c
    c_mat: &[f64],  // ell_c * 256
    rho: usize,
    ell_c: usize,
    x_t: u8,
    eps: f64,
) -> (StepOut, StepCache) {
    let arch = &theta.arch;
    let d = arch.d;
    let k_f = arch.k_f;

    if rho == 0 || ell_c == 0 {
        let p_hat = [0.0; ALPHABET_SIZE];
        let p_x = 0.0;
        let p_inf = 0.0;
        let nll = -eps.ln();
        let empty_cache = StepCache {
            x_t,
            rho,
            ell_c,
            d,
            k_f,
            s_prev: s_prev.to_vec(),
            alpha_prev: Vec::new(),
            alpha_cnt: 0,
            w_obs: Vec::new(),
            deg: Vec::new(),
            inv_deg: Vec::new(),
            c_col: Vec::new(),
            g_b: Vec::new(),
            fs_list: Vec::new(),
            ctx_list: Vec::new(),
            gamma_list: Vec::new(),
            m_src: Vec::new(),
            z_term: Vec::new(),
            f_gate: Vec::new(),
            i_gate: Vec::new(),
            u_cand: Vec::new(),
            comb: Vec::new(),
            inf_idx: 0,
            p_x,
        };
        return (
            StepOut {
                s_next: s_prev.to_vec(),
                p_hat,
                p_x,
                p_inf,
                inf_idx: 0,
                e_base: 0.0,
                nll,
            },
            empty_cache,
        );
    }

    // 1. Distribution prédictive p_hat (strictement S_A-équivariante, somme <= 1)
    let q_logits = linear_fwd(s_prev, theta.slice(theta.off.w_q), None, rho, d, 1);
    let mask_ones = vec![1.0; rho];
    let mut alpha_prev = vec![0.0; rho];
    let (alpha_cnt, _, _) = softmax_masked_fwd(&q_logits, &mask_ones, 1.0, eps, &mut alpha_prev);
    let w_obs = matmul(&alpha_prev, b_mat, 1, rho, ell_c);

    let mut deg = vec![0.0; ell_c];
    let mut inv_deg = vec![0.0; ell_c];
    for c in 0..ell_c {
        let row = &c_mat[c * ALPHABET_SIZE..(c + 1) * ALPHABET_SIZE];
        let mut s = 0.0;
        for &v in row {
            s += v;
        }
        deg[c] = s;
        inv_deg[c] = 1.0 / safe_denom(s);
    }

    let mut p_hat = [0.0f64; ALPHABET_SIZE];
    for c in 0..ell_c {
        let coeff = w_obs[c] * inv_deg[c];
        if coeff == 0.0 {
            continue;
        }
        let row = &c_mat[c * ALPHABET_SIZE..(c + 1) * ALPHABET_SIZE];
        for a in 0..ALPHABET_SIZE {
            p_hat[a] += coeff * row[a];
        }
    }
    let p_x = p_hat[x_t as usize];
    let p_inf = tree_max(&p_hat);
    let mut inf_idx = 0usize;
    for a in 0..ALPHABET_SIZE {
        if p_hat[a] > p_hat[inf_idx] {
            inf_idx = a;
        }
    }
    let e_base = p_inf - p_x;
    let nll = -(p_x + eps).ln();

    // 2. Vecteur de compatibilité observationnelle g_b = B * (C * e_{x_t}) (C4 corrigé)
    let mut c_col = vec![0.0; ell_c];
    for c in 0..ell_c {
        c_col[c] = c_mat[c * ALPHABET_SIZE + (x_t as usize)];
    }
    let g_b = matmul(b_mat, &c_col, rho, ell_c, 1);

    // 3. Agrégation multi-modes m = 0..=K_F
    let b_ctx = theta.slice(theta.off.b_ctx);
    let mut m_src = vec![0.0; rho * d];
    for r in 0..rho {
        m_src[r * d..(r + 1) * d].copy_from_slice(b_ctx);
    }
    let mut fs_list = Vec::with_capacity(k_f + 1);
    let mut ctx_list = Vec::with_capacity(k_f + 1);
    let mut gamma_list = Vec::with_capacity(k_f + 1);

    for m in 0..=k_f {
        let fs_m = if m == 0 {
            s_prev.to_vec()
        } else {
            let f_off = (m - 1) * rho * rho;
            matmul(&f_mats[f_off..f_off + rho * rho], s_prev, rho, rho, d)
        };
        let rm = &theta.off.rec_modes[m];
        let ctx_m = linear_fwd(&fs_m, theta.slice(rm.w_ctx), None, rho, d, d);
        let gz_m = linear_fwd(&fs_m, theta.slice(rm.w_gamma), Some(theta.slice(rm.b_gamma)), rho, d, d);
        let gamma_m: Vec<f64> = gz_m.iter().map(|&v| sigmoid(v)).collect();
        for idx in 0..rho * d {
            m_src[idx] += gamma_m[idx] * ctx_m[idx];
        }
        fs_list.push(fs_m);
        ctx_list.push(ctx_m);
        gamma_list.push(gamma_m);
    }

    // 4. Portes et mise à jour résiduelle
    let z_pre = linear_fwd(s_prev, theta.slice(theta.off.w_z), Some(theta.slice(theta.off.b_z)), rho, d, d);
    let z_term: Vec<f64> = z_pre.iter().map(|&v| v.tanh()).collect();
    let f_pre = linear_fwd(&m_src, theta.slice(theta.off.w_f), Some(theta.slice(theta.off.b_f)), rho, d, d);
    let f_gate: Vec<f64> = f_pre.iter().map(|&v| sigmoid(v)).collect();
    let i_pre = linear_fwd(&m_src, theta.slice(theta.off.w_i), Some(theta.slice(theta.off.b_i)), rho, d, d);
    let i_gate: Vec<f64> = i_pre.iter().map(|&v| sigmoid(v)).collect();
    let u_pre = linear_fwd(&m_src, theta.slice(theta.off.w_u), Some(theta.slice(theta.off.b_u)), rho, d, d);
    let u_cand: Vec<f64> = u_pre.iter().map(|&v| v.tanh()).collect();

    let mut comb = vec![0.0; rho * d];
    let mut s_next = vec![0.0; rho * d];
    for r in 0..rho {
        let gb_r = g_b[r];
        for k in 0..d {
            let idx = r * d + k;
            let cv = u_cand[idx] + gb_r * z_term[idx];
            comb[idx] = cv;
            s_next[idx] = f_gate[idx] * s_prev[idx] + i_gate[idx] * cv;
        }
    }

    (
        StepOut {
            s_next,
            p_hat,
            p_x,
            p_inf,
            inf_idx,
            e_base,
            nll,
        },
        StepCache {
            x_t,
            rho,
            ell_c,
            d,
            k_f,
            s_prev: s_prev.to_vec(),
            alpha_prev,
            alpha_cnt,
            w_obs,
            deg,
            inv_deg,
            c_col,
            g_b,
            fs_list,
            ctx_list,
            gamma_list,
            m_src,
            z_term,
            f_gate,
            i_gate,
            u_cand,
            comb,
            inf_idx,
            p_x,
        },
    )
}

/// Adjoint exact d'un pas Step_Theta (C5 complet).
pub fn step_bwd(
    theta: &Theta,
    cache: &StepCache,
    f_mats: &[f64],
    b_mat: &[f64],
    c_mat: &[f64],
    ds_next: &[f64],
    dp_hat_in: &[f64; ALPHABET_SIZE],
    dnll: f64,
    de_base: f64,
    eps: f64,
    grad: &mut Theta,
    ds_prev: &mut [f64],
    df_mats: &mut [f64],
    db_mat: &mut [f64],
    dc_mat: &mut [f64],
) {
    let rho = cache.rho;
    let ell_c = cache.ell_c;
    let d = cache.d;
    let k_f = cache.k_f;
    if rho == 0 || ell_c == 0 {
        for i in 0..ds_prev.len() {
            ds_prev[i] += ds_next[i];
        }
        return;
    }

    let mut dp_hat = *dp_hat_in;
    if dnll != 0.0 {
        dp_hat[cache.x_t as usize] += -dnll / (cache.p_x + eps);
    }
    if de_base != 0.0 {
        dp_hat[cache.inf_idx] += de_base;
        dp_hat[cache.x_t as usize] -= de_base;
    }

    let sz = rho * d;
    let mut df_gate = vec![0.0; sz];
    let mut di_gate = vec![0.0; sz];
    let mut dcomb = vec![0.0; sz];
    for idx in 0..sz {
        df_gate[idx] = ds_next[idx] * cache.s_prev[idx];
        ds_prev[idx] += ds_next[idx] * cache.f_gate[idx];
        di_gate[idx] = ds_next[idx] * cache.comb[idx];
        dcomb[idx] = ds_next[idx] * cache.i_gate[idx];
    }

    let mut dg_b = vec![0.0; rho];
    let mut dz_term = vec![0.0; sz];
    for r in 0..rho {
        let gb_r = cache.g_b[r];
        let mut g_acc = 0.0;
        for k in 0..d {
            let idx = r * d + k;
            g_acc += dcomb[idx] * cache.z_term[idx];
            dz_term[idx] = dcomb[idx] * gb_r;
        }
        dg_b[r] += g_acc;
    }

    let mut dm_src = vec![0.0; sz];
    let mut du_pre = vec![0.0; sz];
    let mut di_pre = vec![0.0; sz];
    let mut df_pre = vec![0.0; sz];
    let mut dz_pre = vec![0.0; sz];
    for idx in 0..sz {
        du_pre[idx] = dcomb[idx] * (1.0 - cache.u_cand[idx] * cache.u_cand[idx]);
        di_pre[idx] = di_gate[idx] * cache.i_gate[idx] * (1.0 - cache.i_gate[idx]);
        df_pre[idx] = df_gate[idx] * cache.f_gate[idx] * (1.0 - cache.f_gate[idx]);
        dz_pre[idx] = dz_term[idx] * (1.0 - cache.z_term[idx] * cache.z_term[idx]);
    }

    let mut dw_dd = vec![0.0; d * d];
    let mut db_d = vec![0.0; d];

    linear_bwd(&cache.m_src, theta.slice(theta.off.w_u), &du_pre, rho, d, d, &mut dm_src, &mut dw_dd, Some(&mut db_d));
    grad.add_at(theta.off.w_u, &dw_dd);
    grad.add_at(theta.off.b_u, &db_d);

    dw_dd.fill(0.0);
    db_d.fill(0.0);
    linear_bwd(&cache.m_src, theta.slice(theta.off.w_i), &di_pre, rho, d, d, &mut dm_src, &mut dw_dd, Some(&mut db_d));
    grad.add_at(theta.off.w_i, &dw_dd);
    grad.add_at(theta.off.b_i, &db_d);

    dw_dd.fill(0.0);
    db_d.fill(0.0);
    linear_bwd(&cache.m_src, theta.slice(theta.off.w_f), &df_pre, rho, d, d, &mut dm_src, &mut dw_dd, Some(&mut db_d));
    grad.add_at(theta.off.w_f, &dw_dd);
    grad.add_at(theta.off.b_f, &db_d);

    dw_dd.fill(0.0);
    db_d.fill(0.0);
    linear_bwd(&cache.s_prev, theta.slice(theta.off.w_z), &dz_pre, rho, d, d, ds_prev, &mut dw_dd, Some(&mut db_d));
    grad.add_at(theta.off.w_z, &dw_dd);
    grad.add_at(theta.off.b_z, &db_d);

    // b_ctx
    let mut db_ctx = vec![0.0; d];
    for r in 0..rho {
        for k in 0..d {
            db_ctx[k] += dm_src[r * d + k];
        }
    }
    grad.add_at(theta.off.b_ctx, &db_ctx);

    // Modes m = 0..=K_F
    let mut dctx_m = vec![0.0; sz];
    let mut dgz_m = vec![0.0; sz];
    let mut dfs_m = vec![0.0; sz];
    for m in 0..=k_f {
        let rm = &theta.off.rec_modes[m];
        let fs_m = &cache.fs_list[m];
        let ctx_m = &cache.ctx_list[m];
        let gamma_m = &cache.gamma_list[m];
        for idx in 0..sz {
            dctx_m[idx] = dm_src[idx] * gamma_m[idx];
            let dg = dm_src[idx] * ctx_m[idx];
            dgz_m[idx] = dg * gamma_m[idx] * (1.0 - gamma_m[idx]);
        }
        dfs_m.fill(0.0);
        dw_dd.fill(0.0);
        linear_bwd(fs_m, theta.slice(rm.w_ctx), &dctx_m, rho, d, d, &mut dfs_m, &mut dw_dd, None);
        grad.add_at(rm.w_ctx, &dw_dd);

        dw_dd.fill(0.0);
        db_d.fill(0.0);
        linear_bwd(fs_m, theta.slice(rm.w_gamma), &dgz_m, rho, d, d, &mut dfs_m, &mut dw_dd, Some(&mut db_d));
        grad.add_at(rm.w_gamma, &dw_dd);
        grad.add_at(rm.b_gamma, &db_d);

        if m == 0 {
            for idx in 0..sz {
                ds_prev[idx] += dfs_m[idx];
            }
        } else {
            let f_off = (m - 1) * rho * rho;
            matmul_bwd(
                &f_mats[f_off..f_off + rho * rho],
                &cache.s_prev,
                &dfs_m,
                rho,
                rho,
                d,
                &mut df_mats[f_off..f_off + rho * rho],
                ds_prev,
            );
        }
    }

    // g_b = B * c_col
    let mut dc_col = vec![0.0; ell_c];
    matmul_bwd(b_mat, &cache.c_col, &dg_b, rho, ell_c, 1, db_mat, &mut dc_col);
    for c in 0..ell_c {
        dc_mat[c * ALPHABET_SIZE + (cache.x_t as usize)] += dc_col[c];
    }

    // p_hat = sum_c w_obs[c] * inv_deg[c] * C[c, :]
    let mut dw_obs = vec![0.0; ell_c];
    for c in 0..ell_c {
        let row = &c_mat[c * ALPHABET_SIZE..(c + 1) * ALPHABET_SIZE];
        let mut sum_dp_c = 0.0;
        for a in 0..ALPHABET_SIZE {
            sum_dp_c += dp_hat[a] * row[a];
        }
        let inv_d = cache.inv_deg[c];
        dw_obs[c] += sum_dp_c * inv_d;
        let coeff = cache.w_obs[c] * inv_d;
        let d_deg_c = if cache.deg[c] > 0.5 {
            -cache.w_obs[c] * sum_dp_c * inv_d * inv_d
        } else {
            0.0
        };
        let dc_row = &mut dc_mat[c * ALPHABET_SIZE..(c + 1) * ALPHABET_SIZE];
        for a in 0..ALPHABET_SIZE {
            dc_row[a] += dp_hat[a] * coeff + d_deg_c;
        }
    }

    // w_obs = alpha_prev^T * B
    let mut dalpha_prev = vec![0.0; rho];
    matmul_bwd(&cache.alpha_prev, b_mat, &dw_obs, 1, rho, ell_c, &mut dalpha_prev, db_mat);

    // alpha_prev = softmax(S_prev * w_q)
    let mut dq_logits = vec![0.0; rho];
    softmax_masked_bwd(&cache.alpha_prev, cache.alpha_cnt, 1.0, &dalpha_prev, &mut dq_logits);
    let mut dw_q = vec![0.0; d];
    linear_bwd(&cache.s_prev, theta.slice(theta.off.w_q), &dq_logits, rho, d, 1, ds_prev, &mut dw_q, None);
    grad.add_at(theta.off.w_q, &dw_q);
}

/// Résultat complet d'une exécution streaming de Rec_Theta (Eval ou Phase C).
#[derive(Clone, Debug)]
pub struct RecStreamOut {
    pub s_final: Vec<f64>,
    pub nll_sum: f64,
    pub err01_sum: f64,
    pub last_p_hat: [f64; ALPHABET_SIZE],
    pub last_e_base: f64,
    pub last_p_x: f64,
    pub last_p_inf: f64,
    pub n_steps: usize,
}

/// Streaming pur O(rho*d + ell_C) pour Eval isolé (§4.0(5) : zéro rétention d'historique).
pub fn rec_stream_eval(
    theta: &Theta,
    s0: &[f64],
    f_mats: &[f64],
    b_mat: &[f64],
    c_mat: &[f64],
    rho: usize,
    ell_c: usize,
    bytes: &[u8],
    eps: f64,
) -> RecStreamOut {
    let mut s_cur = s0.to_vec();
    let mut nll_sum = 0.0;
    let mut err01_sum = 0.0;
    let mut last_p_hat = [0.0f64; ALPHABET_SIZE];
    let mut last_e_base = 0.0;
    let mut last_p_x = 0.0;
    let mut last_p_inf = 0.0;

    for &x in bytes {
        let (out, _) = step_fwd(theta, &s_cur, f_mats, b_mat, c_mat, rho, ell_c, x, eps);
        nll_sum += out.nll;
        if out.inf_idx != (x as usize) {
            err01_sum += 1.0;
        }
        last_p_hat = out.p_hat;
        last_e_base = out.e_base;
        last_p_x = out.p_x;
        last_p_inf = out.p_inf;
        s_cur = out.s_next;
    }

    RecStreamOut {
        s_final: s_cur,
        nll_sum,
        err01_sum,
        last_p_hat,
        last_e_base,
        last_p_x,
        last_p_inf,
        n_steps: bytes.len(),
    }
}

/// Checkpoints BPTT espacés de B_ckpt = ceil(sqrt(h)) (§4.0(4) : mémoire O(sqrt(h) * rho * d)).
#[derive(Clone, Debug)]
pub struct RecCkptOut {
    pub b_ckpt: usize,
    pub checkpoints: Vec<Vec<f64>>, // S au début de chaque bloc
    pub p_hats: Vec<[f64; ALPHABET_SIZE]>,
    pub nlls: Vec<f64>,
    pub e_bases: Vec<f64>,
    pub s_final: Vec<f64>,
}

pub fn rec_fwd_ckpt(
    theta: &Theta,
    s0: &[f64],
    f_mats: &[f64],
    b_mat: &[f64],
    c_mat: &[f64],
    rho: usize,
    ell_c: usize,
    bytes: &[u8],
    eps: f64,
) -> RecCkptOut {
    let h = bytes.len();
    let b_ckpt = if h == 0 {
        1
    } else {
        (h as f64).sqrt().ceil() as usize
    };
    let mut checkpoints = Vec::with_capacity((h + b_ckpt - 1) / b_ckpt + 1);
    let mut p_hats = Vec::with_capacity(h);
    let mut nlls = Vec::with_capacity(h);
    let mut e_bases = Vec::with_capacity(h);
    let mut s_cur = s0.to_vec();

    for (t, &x) in bytes.iter().enumerate() {
        if t % b_ckpt == 0 {
            checkpoints.push(s_cur.clone());
        }
        let (out, _) = step_fwd(theta, &s_cur, f_mats, b_mat, c_mat, rho, ell_c, x, eps);
        p_hats.push(out.p_hat);
        nlls.push(out.nll);
        e_bases.push(out.e_base);
        s_cur = out.s_next;
    }

    RecCkptOut {
        b_ckpt,
        checkpoints,
        p_hats,
        nlls,
        e_bases,
        s_final: s_cur,
    }
}

/// Backward BPTT exact avec recalcul local par bloc de longueur <= ceil(sqrt(h)).
pub fn rec_bwd_ckpt(
    theta: &Theta,
    ckpt: &RecCkptOut,
    f_mats: &[f64],
    b_mat: &[f64],
    c_mat: &[f64],
    rho: usize,
    ell_c: usize,
    bytes: &[u8],
    ds_final: &[f64],
    dp_hats: &[[f64; ALPHABET_SIZE]],
    dnlls: &[f64],
    de_bases: &[f64],
    eps: f64,
    grad: &mut Theta,
    ds0: &mut [f64],
    df_mats: &mut [f64],
    db_mat: &mut [f64],
    dc_mat: &mut [f64],
) {
    let h = bytes.len();
    if h == 0 {
        for i in 0..ds0.len() {
            ds0[i] += ds_final[i];
        }
        return;
    }
    let b_ckpt = ckpt.b_ckpt;
    let n_blocks = ckpt.checkpoints.len();
    let mut ds_carry = ds_final.to_vec();
    let mut ds_prev = vec![0.0; ds_carry.len()];

    for blk in (0..n_blocks).rev() {
        let start = blk * b_ckpt;
        let end = (start + b_ckpt).min(h);
        // Recomputation locale du bloc [start..end] uniquement
        let mut s_cur = ckpt.checkpoints[blk].clone();
        let mut caches = Vec::with_capacity(end - start);
        for t in start..end {
            let (out, cache) = step_fwd(theta, &s_cur, f_mats, b_mat, c_mat, rho, ell_c, bytes[t], eps);
            caches.push(cache);
            s_cur = out.s_next;
        }
        // Rétropropagation locale en ordre inverse
        for local in (0..(end - start)).rev() {
            let t = start + local;
            ds_prev.fill(0.0);
            step_bwd(
                theta,
                &caches[local],
                f_mats,
                b_mat,
                c_mat,
                &ds_carry,
                &dp_hats[t],
                dnlls[t],
                de_bases[t],
                eps,
                grad,
                &mut ds_prev,
                df_mats,
                db_mat,
                dc_mat,
            );
            std::mem::swap(&mut ds_carry, &mut ds_prev);
        }
    }
    for i in 0..ds0.len() {
        ds0[i] += ds_carry[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchDims;
    use crate::rng::Rng;

    #[test]
    fn rec_bptt_ckpt_matches_finite_diff_and_sa() {
        let arch = ArchDims::reference();
        let mut rng = Rng::from_seed(19);
        let th = Theta::init_canonical(arch, &mut rng);
        let rho = 3;
        let ell_c = 2;
        let bytes = [b'a', b'b', b'a', b'c', b'b'];
        let mut s0 = vec![0.0; rho * arch.d];
        for v in &mut s0 {
            *v = rng.uniform(-0.3, 0.3);
        }
        let mut f_mats = vec![0.0; arch.k_f * rho * rho];
        for v in &mut f_mats {
            *v = rng.uniform(0.0, 0.5);
        }
        let mut b_mat = vec![0.0; rho * ell_c];
        for v in &mut b_mat {
            *v = rng.uniform(0.1, 0.9);
        }
        let mut c_mat = vec![0.0; ell_c * ALPHABET_SIZE];
        c_mat[b'a' as usize] = 1.0;
        c_mat[b'c' as usize] = 1.0;
        c_mat[ALPHABET_SIZE + b'b' as usize] = 1.0;

        let ckpt = rec_fwd_ckpt(&th, &s0, &f_mats, &b_mat, &c_mat, rho, ell_c, &bytes, 1e-6);
        assert_eq!(ckpt.b_ckpt, 3);
        assert_eq!(ckpt.checkpoints.len(), 2);

        let stream = rec_stream_eval(&th, &s0, &f_mats, &b_mat, &c_mat, rho, ell_c, &bytes, 1e-6);
        assert!((stream.nll_sum - ckpt.nlls.iter().sum::<f64>()).abs() < 1e-12);

        // Équivariance S_A exacte
        let perm = rng.random_perm_sa();
        let bytes_p: Vec<u8> = bytes.iter().map(|&x| perm[x as usize]).collect();
        let mut c_perm = vec![0.0; ell_c * ALPHABET_SIZE];
        for c in 0..ell_c {
            for a in 0..ALPHABET_SIZE {
                c_perm[c * ALPHABET_SIZE + perm[a] as usize] = c_mat[c * ALPHABET_SIZE + a];
            }
        }
        let stream_p = rec_stream_eval(&th, &s0, &f_mats, &b_mat, &c_perm, rho, ell_c, &bytes_p, 1e-6);
        assert!((stream.nll_sum - stream_p.nll_sum).abs() < 1e-12);

        // Vérification gradient analytique vs différences finies centrées (T20 style)
        let dnlls = vec![1.0; bytes.len()];
        let de_bases = vec![0.0; bytes.len()];
        let dp_hats = vec![[0.0; ALPHABET_SIZE]; bytes.len()];
        let ds_fin = vec![0.0; rho * arch.d];
        let mut grad = Theta::zeros(arch);
        let mut ds0 = vec![0.0; rho * arch.d];
        let mut df = vec![0.0; f_mats.len()];
        let mut db = vec![0.0; b_mat.len()];
        let mut dc = vec![0.0; c_mat.len()];
        rec_bwd_ckpt(
            &th, &ckpt, &f_mats, &b_mat, &c_mat, rho, ell_c, &bytes,
            &ds_fin, &dp_hats, &dnlls, &de_bases, 1e-6,
            &mut grad, &mut ds0, &mut df, &mut db, &mut dc,
        );

        let h = 1e-6;
        let eval_fn = |th_x: &Theta, f_x: &[f64], b_x: &[f64], c_x: &[f64], s_x: &[f64]| -> f64 {
            rec_stream_eval(th_x, s_x, f_x, b_x, c_x, rho, ell_c, &bytes, 1e-6).nll_sum
        };
        for idx in [
            th.off.w_q.start + 3,
            th.off.w_f.start + 5,
            th.off.w_i.start + 1,
            th.off.w_u.start + 2,
            th.off.w_z.start + 4,
            th.off.rec_modes[0].w_ctx.start + 1,
            th.off.rec_modes[1].w_gamma.start + 7,
        ] {
            let mut tp = th.clone();
            let mut tm = th.clone();
            tp.data[idx] += h;
            tm.data[idx] -= h;
            let num = (eval_fn(&tp, &f_mats, &b_mat, &c_mat, &s0) - eval_fn(&tm, &f_mats, &b_mat, &c_mat, &s0)) / (2.0 * h);
            let ana = grad.data[idx];
            assert!((num - ana).abs() < 1e-6, "idx={idx} num={num} ana={ana}");
        }
        // Check gradient wrt B and C (incluant dépendance de deg[c]!)
        let mut bp = b_mat.clone();
        let mut bm = b_mat.clone();
        bp[1] += h;
        bm[1] -= h;
        let num_b = (eval_fn(&th, &f_mats, &bp, &c_mat, &s0) - eval_fn(&th, &f_mats, &bm, &c_mat, &s0)) / (2.0 * h);
        assert!((num_b - db[1]).abs() < 1e-6, "num_b={num_b} db={}", db[1]);

        let mut cp = c_mat.clone();
        let mut cm = c_mat.clone();
        let ci = b'a' as usize;
        cp[ci] += h;
        cm[ci] -= h;
        let num_c = (eval_fn(&th, &f_mats, &b_mat, &cp, &s0) - eval_fn(&th, &f_mats, &b_mat, &cm, &s0)) / (2.0 * h);
        assert!((num_c - dc[ci]).abs() < 1e-6, "num_c={num_c} dc={}", dc[ci]);
    }
}