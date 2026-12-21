use crate::ALPHABET_SIZE;
use crate::params::Theta;
use crate::tensor::{d_gelu, gelu, linear_bwd, linear_fwd, rmsnorm_bwd, rmsnorm_fwd, tree_max};
use crate::wpass::MRel;

#[derive(Clone, Debug)]
pub struct RCache {
    pub psi: Vec<f64>,       // d_psi
    pub rho: usize,
    pub ell_c: usize,
    pub u_rel: Vec<f64>,     // rho * d_rel_feat
    pub h1_pre: Vec<f64>,    // rho * d_r
    pub h1_act: Vec<f64>,    // rho * d_r
    pub h2_pre: Vec<f64>,    // rho * d_r
    pub h2_act: Vec<f64>,    // rho * d_r
    pub mu_r: Vec<f64>,      // d_r
    pub sig_r: Vec<f64>,     // d_r
    pub r_mid_pre: Vec<f64>, // d_R
    pub r_mid_act: Vec<f64>, // d_R
    pub r_res: Vec<f64>,     // d_R
    pub inv_rms: Vec<f64>,   // 1
    pub s_rms: Vec<f64>,     // rho (norms of S_mat rows)
    pub f_mats: Vec<f64>,
    pub b_mat: Vec<f64>,
    pub s_mat: Vec<f64>,
}

/// Calcule les caractéristiques d'observation strictement S_A-invariantes (§2.7) :
/// M_lag auto-égalités + 6 moments marginaux/densités + triangle sup de la matrice de Gram DCT-II.
pub fn obs_spectral_features(
    bytes: &[u8],
    rho: usize,
    ell_c: usize,
    m_lag: usize,
    b_pos: usize,
) -> Vec<f64> {
    let n_tri = b_pos * (b_pos + 1) / 2;
    let mut out = vec![0.0; m_lag + 6 + n_tri];
    let n = bytes.len();

    // 1. M_lag taux d'auto-égalité (invariants S_A : pi(x)==pi(y) <=> x==y)
    if n > 1 {
        for ell in 1..=m_lag {
            if n > ell {
                let mut eq = 0usize;
                for j in ell..n {
                    if bytes[j] == bytes[j - ell] {
                        eq += 1;
                    }
                }
                out[ell - 1] = (eq as f64) / ((n - ell) as f64);
            }
        }
    }

    // 2. Moments marginaux (invariants S_A)
    let mut counts = [0usize; ALPHABET_SIZE];
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let mut freqs = [0.0f64; ALPHABET_SIZE];
    let mut p2 = 0.0;
    let mut ent = 0.0;
    let mut uniq = 0usize;
    if n > 0 {
        let inv_n = 1.0 / (n as f64);
        for a in 0..ALPHABET_SIZE {
            let c = counts[a];
            if c > 0 {
                uniq += 1;
                let p = (c as f64) * inv_n;
                freqs[a] = p;
                p2 += p * p;
                ent -= p * p.ln();
            }
        }
        ent /= (ALPHABET_SIZE as f64).ln();
    }
    let p_max = tree_max(&freqs); // arbre binaire max (M8)

    let m0 = m_lag;
    out[m0] = p2;
    out[m0 + 1] = ent;
    out[m0 + 2] = (uniq as f64) / (ALPHABET_SIZE as f64);
    out[m0 + 3] = p_max;
    out[m0 + 4] = (rho as f64) / (rho as f64 + 1.0);
    out[m0 + 5] = (ell_c as f64) / (ell_c as f64 + 1.0);

    // 3. Gram DCT-II pondérée par p_a : C_pos = sum_a p_a * phi_a * phi_a^T (strictement S_A-invariante)
    if n > 0 && b_pos > 0 {
        // phi_sum[a * b_pos + b] pour chaque symbole présent.
        let mut phi = vec![0.0; ALPHABET_SIZE * b_pos];
        let inv_n = 1.0 / (n as f64);
        let pi_inv_n = std::f64::consts::PI * inv_n;
        for (j, &sym) in bytes.iter().enumerate() {
            let a_off = (sym as usize) * b_pos;
            let pos = (j as f64) + 0.5;
            for b in 0..b_pos {
                phi[a_off + b] += (pi_inv_n * (b as f64) * pos).cos();
            }
        }
        let mut c_pos = vec![0.0; b_pos * b_pos];
        for a in 0..ALPHABET_SIZE {
            let c = counts[a];
            if c == 0 {
                continue;
            }
            let p_a = (c as f64) * inv_n;
            let inv_c = 1.0 / (c as f64);
            let a_off = a * b_pos;
            for b in 0..b_pos {
                phi[a_off + b] *= inv_c;
            }
            for i in 0..b_pos {
                let pi_v = p_a * phi[a_off + i];
                for j in i..b_pos {
                    c_pos[i * b_pos + j] += pi_v * phi[a_off + j];
                }
            }
        }
        let mut t = m0 + 6;
        for i in 0..b_pos {
            for j in i..b_pos {
                out[t] = c_pos[i * b_pos + j];
                t += 1;
            }
        }
    }
    out
}

/// Forward complet de R_Theta : (M_rel, bytes_obs) -> (r_abs in R^{d_R}, RCache).
pub fn r_fwd(theta: &Theta, m_rel: &MRel, bytes: &[u8], eps: f64) -> (Vec<f64>, RCache) {
    let arch = &theta.arch;
    let m_lag = arch.m_lag;
    let b_pos = arch.b_pos;
    let dr = arch.d_r_pool;
    let dr_abs = arch.d_r_abs;
    let d_rel = arch.d_rel_feat();
    let d_psi = arch.d_psi();
    let rho = m_rel.rho;
    let ell_c = m_rel.ell_c;

    let mut psi = vec![0.0; d_psi];
    let obs_feats = obs_spectral_features(bytes, rho, ell_c, m_lag, b_pos);
    psi[..obs_feats.len()].copy_from_slice(&obs_feats);

    let mut u_rel = Vec::new();
    let mut h1_pre = Vec::new();
    let mut h1_act = Vec::new();
    let mut h2_pre = Vec::new();
    let mut h2_act = Vec::new();
    let mut mu_r = vec![0.0; dr];
    let mut sig_r = vec![0.0; dr];
    let mut s_rms = Vec::new();

    if rho > 0 && ell_c > 0 {
        u_rel = vec![0.0; rho * d_rel];
        s_rms = vec![0.0; rho];
        let inv_kf = 1.0 / (arch.k_f as f64);
        let inv_ell = 1.0 / (ell_c as f64);
        let inv_d = 1.0 / (arch.d as f64);
        for i in 0..rho {
            let u_row = &mut u_rel[i * d_rel..(i + 1) * d_rel];
            for lag in 0..m_lag {
                let target = (i + lag + 1) % rho;
                let mut acc = 0.0;
                for m in 0..arch.k_f {
                    acc += m_rel.f_mode(m)[i * rho + target];
                }
                u_row[lag] = acc * inv_kf;
            }
            let mut out_mass = 0.0;
            let mut in_mass = 0.0;
            for m in 0..arch.k_f {
                let fm = m_rel.f_mode(m);
                for j in 0..rho {
                    out_mass += fm[i * rho + j];
                    in_mass += fm[j * rho + i];
                }
            }
            u_row[m_lag] = out_mass * inv_kf;
            u_row[m_lag + 1] = in_mass * inv_kf;
            let mut b_mass = 0.0;
            for c in 0..ell_c {
                b_mass += m_rel.b_mat[i * ell_c + c];
            }
            u_row[m_lag + 2] = b_mass * inv_ell;
            let mut sq = 0.0;
            for k in 0..arch.d {
                let sv = m_rel.s_mat[i * arch.d + k];
                sq += sv * sv;
            }
            let rms = (sq * inv_d + eps).sqrt();
            s_rms[i] = rms;
            u_row[m_lag + 3] = rms;
        }

        h1_pre = linear_fwd(
            &u_rel,
            theta.slice(theta.off.w_r1),
            Some(theta.slice(theta.off.b_r1)),
            rho,
            d_rel,
            dr,
        );
        h1_act = h1_pre.iter().map(|&v| gelu(v)).collect();
        h2_pre = linear_fwd(
            &h1_act,
            theta.slice(theta.off.w_r2),
            Some(theta.slice(theta.off.b_r2)),
            rho,
            dr,
            dr,
        );
        h2_act = h2_pre.iter().map(|&v| gelu(v)).collect();

        let inv_rho = 1.0 / (rho as f64);
        for i in 0..rho {
            for k in 0..dr {
                mu_r[k] += h2_act[i * dr + k];
            }
        }
        for k in 0..dr {
            mu_r[k] *= inv_rho;
        }
        for i in 0..rho {
            for k in 0..dr {
                let diff = h2_act[i * dr + k] - mu_r[k];
                sig_r[k] += diff * diff;
            }
        }
        for k in 0..dr {
            sig_r[k] = (sig_r[k] * inv_rho + eps).sqrt();
        }
    }

    let pool_off = obs_feats.len();
    psi[pool_off..pool_off + dr].copy_from_slice(&mu_r);
    psi[pool_off + dr..pool_off + 2 * dr].copy_from_slice(&sig_r);

    let r_lin = linear_fwd(&psi, theta.slice(theta.off.w_r0_out), None, 1, d_psi, dr_abs);
    let r_mid_pre = linear_fwd(
        &psi,
        theta.slice(theta.off.w_r1_out),
        Some(theta.slice(theta.off.b_r1_out)),
        1,
        d_psi,
        dr_abs,
    );
    let r_mid_act: Vec<f64> = r_mid_pre.iter().map(|&v| gelu(v)).collect();
    let r_upd = linear_fwd(
        &r_mid_act,
        theta.slice(theta.off.w_r2_out),
        Some(theta.slice(theta.off.b_r2_out)),
        1,
        dr_abs,
        dr_abs,
    );
    let mut r_res = vec![0.0; dr_abs];
    for k in 0..dr_abs {
        r_res[k] = r_lin[k] + r_upd[k];
    }
    let (r_abs, inv_rms) = rmsnorm_fwd(&r_res, theta.slice(theta.off.gamma_r_norm), 1, dr_abs, eps);

    (
        r_abs,
        RCache {
            psi,
            rho,
            ell_c,
            u_rel,
            h1_pre,
            h1_act,
            h2_pre,
            h2_act,
            mu_r,
            sig_r,
            r_mid_pre,
            r_mid_act,
            r_res,
            inv_rms,
            s_rms,
            f_mats: m_rel.f_mats.clone(),
            b_mat: m_rel.b_mat.clone(),
            s_mat: m_rel.s_mat.clone(),
        },
    )
}

/// Backward exact de R_Theta vers Theta et M_rel = (df, db, ds).
pub fn r_bwd(
    theta: &Theta,
    cache: &RCache,
    dr_abs_out: &[f64],
    grad: &mut Theta,
    df_out: &mut [f64],
    db_out: &mut [f64],
    ds_out: &mut [f64],
) {
    let arch = &theta.arch;
    let m_lag = arch.m_lag;
    let dr = arch.d_r_pool;
    let dr_abs = arch.d_r_abs;
    let d_rel = arch.d_rel_feat();
    let d_psi = arch.d_psi();
    let rho = cache.rho;
    let ell_c = cache.ell_c;

    let mut dr_res = vec![0.0; dr_abs];
    let mut dgamma = vec![0.0; dr_abs];
    rmsnorm_bwd(
        &cache.r_res,
        theta.slice(theta.off.gamma_r_norm),
        &cache.inv_rms,
        dr_abs_out,
        1,
        dr_abs,
        &mut dr_res,
        &mut dgamma,
    );
    grad.add_at(theta.off.gamma_r_norm, &dgamma);

    let mut dpsi = vec![0.0; d_psi];
    let mut dw_r0 = vec![0.0; d_psi * dr_abs];
    linear_bwd(&cache.psi, theta.slice(theta.off.w_r0_out), &dr_res, 1, d_psi, dr_abs, &mut dpsi, &mut dw_r0, None);
    grad.add_at(theta.off.w_r0_out, &dw_r0);

    let mut dr_mid_act = vec![0.0; dr_abs];
    let mut dw_r2o = vec![0.0; dr_abs * dr_abs];
    let mut db_r2o = vec![0.0; dr_abs];
    linear_bwd(
        &cache.r_mid_act,
        theta.slice(theta.off.w_r2_out),
        &dr_res,
        1,
        dr_abs,
        dr_abs,
        &mut dr_mid_act,
        &mut dw_r2o,
        Some(&mut db_r2o),
    );
    grad.add_at(theta.off.w_r2_out, &dw_r2o);
    grad.add_at(theta.off.b_r2_out, &db_r2o);

    let dr_mid_pre: Vec<f64> = (0..dr_abs)
        .map(|k| dr_mid_act[k] * d_gelu(cache.r_mid_pre[k]))
        .collect();
    let mut dw_r1o = vec![0.0; d_psi * dr_abs];
    let mut db_r1o = vec![0.0; dr_abs];
    linear_bwd(
        &cache.psi,
        theta.slice(theta.off.w_r1_out),
        &dr_mid_pre,
        1,
        d_psi,
        dr_abs,
        &mut dpsi,
        &mut dw_r1o,
        Some(&mut db_r1o),
    );
    grad.add_at(theta.off.w_r1_out, &dw_r1o);
    grad.add_at(theta.off.b_r1_out, &db_r1o);

    if rho == 0 || ell_c == 0 {
        return;
    }

    let pool_off = m_lag + 6 + arch.b_pos * (arch.b_pos + 1) / 2;
    let dmu = &dpsi[pool_off..pool_off + dr];
    let dsig = &dpsi[pool_off + dr..pool_off + 2 * dr];

    let inv_rho = 1.0 / (rho as f64);
    let mut dh2_act = vec![0.0; rho * dr];
    for i in 0..rho {
        for k in 0..dr {
            let diff = cache.h2_act[i * dr + k] - cache.mu_r[k];
            let d_from_sig = dsig[k] * diff * inv_rho / cache.sig_r[k];
            dh2_act[i * dr + k] = dmu[k] * inv_rho + d_from_sig;
        }
    }

    let dh2_pre: Vec<f64> = (0..rho * dr)
        .map(|idx| dh2_act[idx] * d_gelu(cache.h2_pre[idx]))
        .collect();
    let mut dh1_act = vec![0.0; rho * dr];
    let mut dw_r2 = vec![0.0; dr * dr];
    let mut db_r2 = vec![0.0; dr];
    linear_bwd(
        &cache.h1_act,
        theta.slice(theta.off.w_r2),
        &dh2_pre,
        rho,
        dr,
        dr,
        &mut dh1_act,
        &mut dw_r2,
        Some(&mut db_r2),
    );
    grad.add_at(theta.off.w_r2, &dw_r2);
    grad.add_at(theta.off.b_r2, &db_r2);

    let dh1_pre: Vec<f64> = (0..rho * dr)
        .map(|idx| dh1_act[idx] * d_gelu(cache.h1_pre[idx]))
        .collect();
    let mut du_rel = vec![0.0; rho * d_rel];
    let mut dw_r1 = vec![0.0; d_rel * dr];
    let mut db_r1 = vec![0.0; dr];
    linear_bwd(
        &cache.u_rel,
        theta.slice(theta.off.w_r1),
        &dh1_pre,
        rho,
        d_rel,
        dr,
        &mut du_rel,
        &mut dw_r1,
        Some(&mut db_r1),
    );
    grad.add_at(theta.off.w_r1, &dw_r1);
    grad.add_at(theta.off.b_r1, &db_r1);

    // Remonter du_rel -> df_out, db_out, ds_out
    let inv_kf = 1.0 / (arch.k_f as f64);
    let inv_ell = 1.0 / (ell_c as f64);
    let inv_d = 1.0 / (arch.d as f64);
    for i in 0..rho {
        let du_row = &du_rel[i * d_rel..(i + 1) * d_rel];
        for lag in 0..m_lag {
            let target = (i + lag + 1) % rho;
            let g = du_row[lag] * inv_kf;
            for m in 0..arch.k_f {
                df_out[m * rho * rho + i * rho + target] += g;
            }
        }
        let g_out = du_row[m_lag] * inv_kf;
        let g_in = du_row[m_lag + 1] * inv_kf;
        for m in 0..arch.k_f {
            let m_off = m * rho * rho;
            for j in 0..rho {
                df_out[m_off + i * rho + j] += g_out;
                df_out[m_off + j * rho + i] += g_in;
            }
        }
        let g_b = du_row[m_lag + 2] * inv_ell;
        for c in 0..ell_c {
            db_out[i * ell_c + c] += g_b;
        }
        let g_s = du_row[m_lag + 3] * inv_d / cache.s_rms[i];
        for k in 0..arch.d {
            ds_out[i * arch.d + k] += g_s * cache.s_mat[i * arch.d + k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchDims;
    use crate::rng::Rng;

    #[test]
    fn r_sa_invariance_and_grad_check() {
        let arch = ArchDims::reference();
        let mut rng = Rng::from_seed(11);
        let th = Theta::init_canonical(arch, &mut rng);
        let perm = rng.random_perm_sa();
        let bytes = b"ABRACADABRA_ABRACADABRA";
        let bytes_p: Vec<u8> = bytes.iter().map(|&b| perm[b as usize]).collect();

        let mut m = MRel::zeros(arch.k_f, 3, 2, arch.d);
        for v in &mut m.f_mats {
            *v = rng.uniform(0.0, 0.5);
        }
        for v in &mut m.b_mat {
            *v = rng.uniform(0.0, 0.8);
        }
        for v in &mut m.s_mat {
            *v = rng.uniform(-0.5, 0.5);
        }

        let (r1, c1) = r_fwd(&th, &m, bytes, 1e-6);
        let (r2, _) = r_fwd(&th, &m, &bytes_p, 1e-6);
        for k in 0..arch.d_r_abs {
            assert!((r1[k] - r2[k]).abs() < 1e-12);
        }

        let w: Vec<f64> = (0..arch.d_r_abs).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut grad = Theta::zeros(arch);
        let mut df = vec![0.0; m.f_mats.len()];
        let mut db = vec![0.0; m.b_mat.len()];
        let mut ds = vec![0.0; m.s_mat.len()];
        r_bwd(&th, &c1, &w, &mut grad, &mut df, &mut db, &mut ds);

        let h = 1e-6;
        let eval_loss = |th_x: &Theta, m_x: &MRel| -> f64 {
            let (rx, _) = r_fwd(th_x, m_x, bytes, 1e-6);
            (0..rx.len()).map(|k| rx[k] * w[k]).sum()
        };
        for idx in [th.off.w_r1.start, th.off.w_r2.start + 3, th.off.w_r0_out.start + 5, th.off.gamma_r_norm.start + 2] {
            let mut tp = th.clone();
            let mut tm = th.clone();
            tp.data[idx] += h;
            tm.data[idx] -= h;
            let num = (eval_loss(&tp, &m) - eval_loss(&tm, &m)) / (2.0 * h);
            let ana = grad.data[idx];
            assert!((num - ana).abs() < 1e-6, "idx={idx} num={num} ana={ana}");
        }
        // Check gradient wrt S_mat
        let mut mp = m.clone();
        let mut mm = m.clone();
        mp.s_mat[2] += h;
        mm.s_mat[2] -= h;
        let num_s = (eval_loss(&th, &mp) - eval_loss(&th, &mm)) / (2.0 * h);
        assert!((num_s - ds[2]).abs() < 1e-6, "num_s={num_s} ds={}", ds[2]);
    }
}