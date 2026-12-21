use crate::ALPHABET_SIZE;
use crate::params::Theta;
use crate::rng::Rng;
use crate::safe_denom_usize;
use crate::tensor::{
    MhaCache, linear_bwd, linear_fwd, matmul, matmul_bwd, mha_bwd, mha_fwd, rmsnorm_bwd,
    rmsnorm_fwd, sigmoid, softmax_masked_bwd, softmax_masked_fwd, stgumbel_masked_fwd,
};

/// Sortie brute de Pi_Theta avant troncature par Out_Theta.
#[derive(Clone, Debug)]
pub struct PiOut {
    pub r_cap: usize,
    pub rho: usize,
    pub n_uniq: usize,
    pub ell_c: usize,
    pub c_obs: usize,
    pub f_full: Vec<f64>,   // k_f * r_cap * r_cap
    pub b_full: Vec<f64>,   // r_cap * n_uniq
    pub s0_full: Vec<f64>,  // r_cap * d
    pub c_full: Vec<f64>,   // n_uniq * 256
    pub m_r_soft: Vec<f64>, // r_cap
    pub m_r_hard: Vec<f64>, // r_cap
    pub m_c_soft: Vec<f64>, // n_uniq
    pub m_c_hard: Vec<f64>, // n_uniq
    pub uniq_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct ModeCache {
    q_pos: Vec<f64>,
    k_pos: Vec<f64>,
    q_neg: Vec<f64>,
    k_neg: Vec<f64>,
    s_act: Vec<f64>,
    s_act_cnt: Vec<usize>,
    s_act_t: Vec<f64>,
    s_act_t_cnt: Vec<usize>,
    alpha: Vec<f64>,    // r_cap * 3
    a_bilin: Vec<f64>,  // r_cap * r_cap
    pi_f: Vec<f64>,     // 4
    f_unmasked: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct PiCache {
    pub r_cap: usize,
    pub rho: usize,
    pub c_obs: usize,
    pub n_uniq: usize,
    pub ell_c: usize,
    pub tau_s: f64,
    pub tau_g: f64,
    pub h_k: Vec<f64>,
    pub z_enc: Vec<f64>,
    pub slot_feat: Vec<f64>,
    pub e_sl: Vec<f64>,
    pub mha_r: MhaCache,
    pub zr_pre: Vec<f64>,
    pub inv_rms_r: Vec<f64>,
    pub z_r: Vec<f64>,
    pub s_r: Vec<f64>,
    pub m_r_soft: Vec<f64>,
    pub m_r_hard: Vec<f64>,
    pub s0_raw: Vec<f64>,
    pub p_cyc: Vec<f64>,
    pub modes: Vec<ModeCache>,
    pub con_feat: Vec<f64>,
    pub e_cn: Vec<f64>,
    pub mha_c1: MhaCache,
    pub zc1_pre: Vec<f64>,
    pub inv_rms_c1: Vec<f64>,
    pub z_c1: Vec<f64>,
    pub mha_c2: MhaCache,
    pub zc_pre: Vec<f64>,
    pub inv_rms_c2: Vec<f64>,
    pub z_c: Vec<f64>,
    pub uniq_cols: Vec<usize>,
    pub uniq_bytes: Vec<u8>,
    pub s_c: Vec<f64>,
    pub m_c_soft: Vec<f64>,
    pub m_c_hard: Vec<f64>,
    pub cq_u: Vec<f64>,   // n_uniq * d_h
    pub ck_u: Vec<f64>,   // n_uniq * d_h
    pub a_c_soft: Vec<f64>,
    pub a_c_cnt: Vec<usize>,
    pub qr: Vec<f64>,     // r_cap * d_h
    pub qc_u: Vec<f64>,   // n_uniq * d_h
    pub b_attn: Vec<f64>, // r_cap * n_uniq
    pub b_cnt: Vec<usize>,
}

/// Forward complet de Pi_Theta (§2.4, avec A_bilin, P_cyc, stick-breaking, pointeurs ST-Gumbel).
pub fn pi_fwd(
    theta: &Theta,
    h_k: &[f64],
    z_enc: &[f64],
    bytes: &[u8],
    r_cap: usize,
    tau_s: f64,
    tau_g: f64,
    eps: f64,
    mut rng_gumbel: Option<&mut Rng>,
) -> (PiOut, PiCache) {
    let arch = &theta.arch;
    let d = arch.d;
    let d_h = arch.d_h;
    let k_f = arch.k_f;
    let c_obs = bytes.len();
    let half_pos = arch.d_pos / 2;
    let d_sf = arch.d_slot_feat();

    // Symboles uniques strictement ordonnés par première apparition (100% S_A-invariant)
    let mut seen = [false; ALPHABET_SIZE];
    let mut uniq_cols = Vec::new();
    let mut uniq_bytes = Vec::new();
    for (j, &b) in bytes.iter().enumerate() {
        let idx = b as usize;
        if !seen[idx] {
            seen[idx] = true;
            uniq_cols.push(j);
            uniq_bytes.push(b);
        }
    }
    let n_uniq = uniq_cols.len();

    if r_cap == 0 || c_obs == 0 || n_uniq == 0 {
        let empty = PiOut {
            r_cap: 0,
            rho: 0,
            n_uniq: 0,
            ell_c: 0,
            c_obs,
            f_full: Vec::new(),
            b_full: Vec::new(),
            s0_full: Vec::new(),
            c_full: Vec::new(),
            m_r_soft: Vec::new(),
            m_r_hard: Vec::new(),
            m_c_soft: Vec::new(),
            m_c_hard: Vec::new(),
            uniq_bytes: Vec::new(),
        };
        let empty_mha = MhaCache {
            q: Vec::new(), k: Vec::new(), v: Vec::new(),
            q_proj: Vec::new(), k_proj: Vec::new(), v_proj: Vec::new(),
            attn: Vec::new(), counts: Vec::new(), o_cat: Vec::new(),
            n_q: 0, n_k: 0, d_h, n_heads: arch.n_heads,
        };
        let cache = PiCache {
            r_cap: 0, rho: 0, c_obs, n_uniq: 0, ell_c: 0, tau_s, tau_g,
            h_k: h_k.to_vec(), z_enc: z_enc.to_vec(),
            slot_feat: Vec::new(), e_sl: Vec::new(), mha_r: empty_mha.clone(),
            zr_pre: Vec::new(), inv_rms_r: Vec::new(), z_r: Vec::new(),
            s_r: Vec::new(), m_r_soft: Vec::new(), m_r_hard: Vec::new(),
            s0_raw: Vec::new(), p_cyc: Vec::new(), modes: Vec::new(),
            con_feat: Vec::new(), e_cn: Vec::new(), mha_c1: empty_mha.clone(),
            zc1_pre: Vec::new(), inv_rms_c1: Vec::new(), z_c1: Vec::new(),
            mha_c2: empty_mha, zc_pre: Vec::new(), inv_rms_c2: Vec::new(), z_c: Vec::new(),
            uniq_cols, uniq_bytes: Vec::new(),
            s_c: Vec::new(), m_c_soft: Vec::new(), m_c_hard: Vec::new(),
            cq_u: Vec::new(), ck_u: Vec::new(), a_c_soft: Vec::new(), a_c_cnt: Vec::new(),
            qr: Vec::new(), qc_u: Vec::new(), b_attn: Vec::new(), b_cnt: Vec::new(),
        };
        return (empty, cache);
    }

    // 1. Coordonnées et embeddings de slots Z_r (r_cap x d_h)
    let omega_r = theta.slice(theta.off.omega_r);
    let mut slot_feat = vec![0.0; r_cap * d_sf];
    let inv_r = 1.0 / safe_denom_usize(r_cap);
    for i in 0..r_cap {
        let row = &mut slot_feat[i * d_sf..(i + 1) * d_sf];
        row[0] = (i as f64) * inv_r;
        row[1] = ((i + 1) as f64) / ((i + 1) as f64 + 1.0);
        for p in 0..half_pos {
            let ang = omega_r[p] * (i as f64);
            row[2 + 2 * p] = ang.sin();
            row[2 + 2 * p + 1] = ang.cos();
        }
    }
    let h_sl = matmul(h_k, theta.slice(theta.off.w_hl), 1, d_h, d_h);
    let mut e_sl = matmul(&slot_feat, theta.slice(theta.off.w_sl), r_cap, d_sf, d_h);
    for i in 0..r_cap {
        for j in 0..d_h {
            e_sl[i * d_h + j] += h_sl[j];
        }
    }
    let mask_r_enc = vec![1.0; r_cap * c_obs];
    let (ar_out, mha_r) = mha_fwd(
        &e_sl, z_enc, z_enc, &mask_r_enc,
        theta.slice(theta.off.mha_proj_r.w_q),
        theta.slice(theta.off.mha_proj_r.w_k),
        theta.slice(theta.off.mha_proj_r.w_v),
        theta.slice(theta.off.mha_proj_r.w_o),
        r_cap, c_obs, d_h, arch.n_heads, eps,
    );
    let mut zr_pre = vec![0.0; r_cap * d_h];
    for idx in 0..r_cap * d_h {
        zr_pre[idx] = e_sl[idx] + ar_out[idx];
    }
    let (z_r, inv_rms_r) = rmsnorm_fwd(&zr_pre, theta.slice(theta.off.gamma_r), r_cap, d_h, eps);

    // 2. Masque stick-breaking slots m_r et rho actif
    let sr_logits = linear_fwd(&z_r, theta.slice(theta.off.w_sr), Some(theta.slice(theta.off.b_sr)), r_cap, d_h, 1);
    let s_r: Vec<f64> = sr_logits.iter().map(|&u| sigmoid(u)).collect();
    let mut m_r_soft = vec![0.0; r_cap];
    let mut m_r_hard = vec![0.0; r_cap];
    m_r_soft[0] = 1.0;
    m_r_hard[0] = 1.0;
    let mut rho = 1usize;
    for i in 1..r_cap {
        m_r_soft[i] = m_r_soft[i - 1] * (1.0 - s_r[i - 1]);
        if m_r_hard[i - 1] > 0.5 && m_r_soft[i] > 0.5 {
            m_r_hard[i] = 1.0;
            rho += 1;
        }
    }

    // 3. Etat initial S_0 (r_cap x d)
    let s0_lin = linear_fwd(&z_r, theta.slice(theta.off.w_init), Some(theta.slice(theta.off.b_init)), r_cap, d_h, d);
    let s0_raw: Vec<f64> = s0_lin.iter().map(|&v| v.tanh()).collect();
    let mut s0_full = vec![0.0; r_cap * d];
    for i in 0..r_cap {
        if m_r_hard[i] > 0.5 {
            s0_full[i * d..(i + 1) * d].copy_from_slice(&s0_raw[i * d..(i + 1) * d]);
        }
    }

    // 4. Opérateur cyclique déterministe P_cyc sur [0..rho)
    let mut p_cyc = vec![0.0; r_cap * r_cap];
    for i in 0..rho {
        p_cyc[i * r_cap + ((i + 1) % rho)] = 1.0;
    }

    // 5. K_F modes de transition F^(m) (convexes ligne-stochastiques sur [0..rho))
    let inv_sqrt_dh = 1.0 / (d_h as f64).sqrt();
    let mut f_full = vec![0.0; k_f * r_cap * r_cap];
    let mut modes = Vec::with_capacity(k_f);
    let mut scores_r = vec![0.0; r_cap];

    for m in 0..k_f {
        let pm = &theta.off.pi_modes[m];
        let q_pos = matmul(&z_r, theta.slice(pm.w_fq_pos), r_cap, d_h, d_h);
        let k_pos = matmul(&z_r, theta.slice(pm.w_fk_pos), r_cap, d_h, d_h);
        let q_neg = matmul(&z_r, theta.slice(pm.w_fq_neg), r_cap, d_h, d_h);
        let k_neg = matmul(&z_r, theta.slice(pm.w_fk_neg), r_cap, d_h, d_h);

        let mut s_act = vec![0.0; r_cap * r_cap];
        let mut s_act_cnt = vec![0usize; r_cap];
        let mut s_act_t = vec![0.0; r_cap * r_cap];
        let mut s_act_t_cnt = vec![0usize; r_cap];

        for i in 0..r_cap {
            for j in 0..r_cap {
                let mut dp = 0.0;
                let mut dn = 0.0;
                for t in 0..d_h {
                    dp += q_pos[i * d_h + t] * k_pos[j * d_h + t];
                    dn += q_neg[i * d_h + t] * k_neg[j * d_h + t];
                }
                scores_r[j] = dp * inv_sqrt_dh;
            }
            let (cp, _, _) = softmax_masked_fwd(&scores_r, &m_r_hard, tau_s, eps, &mut s_act[i * r_cap..(i + 1) * r_cap]);
            s_act_cnt[i] = cp;

            for j in 0..r_cap {
                let mut dn = 0.0;
                for t in 0..d_h {
                    dn += q_neg[i * d_h + t] * k_neg[j * d_h + t];
                }
                scores_r[j] = dn * inv_sqrt_dh;
            }
            let (cn, _, _) = softmax_masked_fwd(&scores_r, &m_r_hard, tau_s, eps, &mut s_act_t[i * r_cap..(i + 1) * r_cap]);
            s_act_t_cnt[i] = cn;
        }

        let alpha_logits = linear_fwd(&z_r, theta.slice(pm.w_alpha), Some(theta.slice(pm.b_alpha)), r_cap, d_h, 3);
        let mask3 = [1.0, 1.0, 1.0];
        let mut alpha = vec![0.0; r_cap * 3];
        for i in 0..r_cap {
            softmax_masked_fwd(&alpha_logits[i * 3..(i + 1) * 3], &mask3, 1.0, eps, &mut alpha[i * 3..(i + 1) * 3]);
        }

        let w_pi_f = theta.slice(pm.w_pi_f); // 4 x d_h
        let b_pi_f = theta.slice(pm.b_pi_f); // 4
        let mut pi_logits = [0.0; 4];
        for q in 0..4 {
            let mut acc = b_pi_f[q];
            for t in 0..d_h {
                acc += w_pi_f[q * d_h + t] * h_k[t];
            }
            pi_logits[q] = acc;
        }
        let mask4 = [1.0, 1.0, 1.0, 1.0];
        let mut pi_f = vec![0.0; 4];
        softmax_masked_fwd(&pi_logits, &mask4, 1.0, eps, &mut pi_f);

        let mut a_bilin = vec![0.0; r_cap * r_cap];
        let mut f_unmasked = vec![0.0; r_cap * r_cap];
        let m_off = m * r_cap * r_cap;
        for i in 0..r_cap {
            let a0 = alpha[i * 3];
            let a1 = alpha[i * 3 + 1];
            let a2 = alpha[i * 3 + 2];
            for j in 0..r_cap {
                let idx = i * r_cap + j;
                let ab = a0 * p_cyc[idx] + a1 * s_act[idx] + a2 * s_act_t[idx];
                a_bilin[idx] = ab;
                let id_ij = if i == j { 1.0 } else { 0.0 };
                let fu = pi_f[0] * id_ij + pi_f[1] * p_cyc[idx] + pi_f[2] * s_act[idx] + pi_f[3] * ab;
                f_unmasked[idx] = fu;
                f_full[m_off + idx] = m_r_hard[i] * fu;
            }
        }

        modes.push(ModeCache {
            q_pos, k_pos, q_neg, k_neg, s_act, s_act_cnt, s_act_t, s_act_t_cnt,
            alpha, a_bilin, pi_f, f_unmasked,
        });
    }

    // 6. Embeddings de concepts Z_c (c_obs x d_h)
    let omega_c = theta.slice(theta.off.omega_c);
    let mut con_feat = vec![0.0; c_obs * d_sf];
    let inv_c = 1.0 / safe_denom_usize(c_obs);
    for j in 0..c_obs {
        let row = &mut con_feat[j * d_sf..(j + 1) * d_sf];
        row[0] = (j as f64) * inv_c;
        row[1] = ((j + 1) as f64) / ((j + 1) as f64 + 1.0);
        for p in 0..half_pos {
            let ang = omega_c[p] * (j as f64);
            row[2 + 2 * p] = ang.sin();
            row[2 + 2 * p + 1] = ang.cos();
        }
    }
    let h_cn = matmul(h_k, theta.slice(theta.off.w_hc), 1, d_h, d_h);
    let mut e_cn = matmul(&con_feat, theta.slice(theta.off.w_cn), c_obs, d_sf, d_h);
    for j in 0..c_obs {
        for t in 0..d_h {
            e_cn[j * d_h + t] += h_cn[t];
        }
    }
    let mask_c_enc = vec![1.0; c_obs * c_obs];
    let (ac1_out, mha_c1) = mha_fwd(
        &e_cn, z_enc, z_enc, &mask_c_enc,
        theta.slice(theta.off.mha_proj_c.w_q),
        theta.slice(theta.off.mha_proj_c.w_k),
        theta.slice(theta.off.mha_proj_c.w_v),
        theta.slice(theta.off.mha_proj_c.w_o),
        c_obs, c_obs, d_h, arch.n_heads, eps,
    );
    let mut zc1_pre = vec![0.0; c_obs * d_h];
    for idx in 0..c_obs * d_h {
        zc1_pre[idx] = e_cn[idx] + ac1_out[idx];
    }
    let (z_c1, inv_rms_c1) = rmsnorm_fwd(&zc1_pre, theta.slice(theta.off.gamma_c1), c_obs, d_h, eps);

    let mut mask_cau = vec![0.0; c_obs * c_obs];
    for i in 0..c_obs {
        for j in 0..=i {
            mask_cau[i * c_obs + j] = 1.0;
        }
    }
    let (ac2_out, mha_c2) = mha_fwd(
        &z_c1, &z_c1, &z_c1, &mask_cau,
        theta.slice(theta.off.mha_cau_c.w_q),
        theta.slice(theta.off.mha_cau_c.w_k),
        theta.slice(theta.off.mha_cau_c.w_v),
        theta.slice(theta.off.mha_cau_c.w_o),
        c_obs, c_obs, d_h, arch.n_heads, eps,
    );
    let mut zc_pre = vec![0.0; c_obs * d_h];
    for idx in 0..c_obs * d_h {
        zc_pre[idx] = z_c1[idx] + ac2_out[idx];
    }
    let (z_c, inv_rms_c2) = rmsnorm_fwd(&zc_pre, theta.slice(theta.off.gamma_c2), c_obs, d_h, eps);

    // 7. Stick-breaking concepts m_c sur les n_uniq classes (cap m_c^cap garanti <= 256)
    let mut z_cu = vec![0.0; n_uniq * d_h];
    for (p, &col) in uniq_cols.iter().enumerate() {
        z_cu[p * d_h..(p + 1) * d_h].copy_from_slice(&z_c[col * d_h..(col + 1) * d_h]);
    }
    let sc_logits = linear_fwd(&z_cu, theta.slice(theta.off.w_st), Some(theta.slice(theta.off.b_st)), n_uniq, d_h, 1);
    let s_c: Vec<f64> = sc_logits.iter().map(|&u| sigmoid(u)).collect();
    let mut m_c_soft = vec![0.0; n_uniq];
    let mut m_c_hard = vec![0.0; n_uniq];
    m_c_soft[0] = 1.0;
    m_c_hard[0] = 1.0;
    let mut ell_c = 1usize;
    for p in 1..n_uniq {
        m_c_soft[p] = m_c_soft[p - 1] * (1.0 - s_c[p - 1]);
        if m_c_hard[p - 1] > 0.5 && m_c_soft[p] > 0.5 {
            m_c_hard[p] = 1.0;
            ell_c += 1;
        }
    }

    // 8. Pointeurs A_C via ST-Gumbel sur concepts actifs (col-stochastique garanti dans C_full)
    let cq_u = matmul(&z_cu, theta.slice(theta.off.w_cq), n_uniq, d_h, d_h);
    let ck_u = matmul(&z_cu, theta.slice(theta.off.w_ck), n_uniq, d_h, d_h);
    let mut a_c_soft = vec![0.0; n_uniq * n_uniq];
    let mut a_c_cnt = vec![0usize; n_uniq];
    let mut c_full = vec![0.0; n_uniq * ALPHABET_SIZE];
    let mut lc_row = vec![0.0; n_uniq];
    let mut q_out = vec![0.0; n_uniq];
    let mut noisy = vec![0.0; n_uniq];

    for p in 0..n_uniq {
        for u in 0..n_uniq {
            let mut dot = 0.0;
            for t in 0..d_h {
                dot += cq_u[p * d_h + t] * ck_u[u * d_h + t];
            }
            lc_row[u] = dot * inv_sqrt_dh;
        }
        let r_opt = rng_gumbel.as_deref_mut();
        let (chosen, cnt, _, _) = stgumbel_masked_fwd(
            &lc_row,
            &m_c_hard,
            tau_g,
            r_opt,
            eps,
            &mut q_out,
            &mut a_c_soft[p * n_uniq..(p + 1) * n_uniq],
            &mut noisy,
        );
        a_c_cnt[p] = cnt;
        if let Some(u_star) = chosen {
            c_full[u_star * ALPHABET_SIZE + (uniq_bytes[p] as usize)] = 1.0;
        }
    }

    // 9. Matrice de liaison B (r_cap x n_uniq, ligne-stochastique sur [0..ell_c))
    let qr = matmul(&z_r, theta.slice(theta.off.w_qr), r_cap, d_h, d_h);
    let qc_u = matmul(&z_cu, theta.slice(theta.off.w_qc), n_uniq, d_h, d_h);
    let mut b_attn = vec![0.0; r_cap * n_uniq];
    let mut b_cnt = vec![0usize; r_cap];
    let mut b_full = vec![0.0; r_cap * n_uniq];
    let mut sb_row = vec![0.0; n_uniq];
    for i in 0..r_cap {
        for u in 0..n_uniq {
            let mut dot = 0.0;
            for t in 0..d_h {
                dot += qr[i * d_h + t] * qc_u[u * d_h + t];
            }
            sb_row[u] = dot * inv_sqrt_dh;
        }
        let (cnt, _, _) = softmax_masked_fwd(&sb_row, &m_c_hard, tau_s, eps, &mut b_attn[i * n_uniq..(i + 1) * n_uniq]);
        b_cnt[i] = cnt;
        if m_r_hard[i] > 0.5 {
            b_full[i * n_uniq..(i + 1) * n_uniq].copy_from_slice(&b_attn[i * n_uniq..(i + 1) * n_uniq]);
        }
    }

    (
        PiOut {
            r_cap,
            rho,
            n_uniq,
            ell_c,
            c_obs,
            f_full,
            b_full,
            s0_full,
            c_full,
            m_r_soft: m_r_soft.clone(),
            m_r_hard: m_r_hard.clone(),
            m_c_soft: m_c_soft.clone(),
            m_c_hard: m_c_hard.clone(),
            uniq_bytes: uniq_bytes.clone(),
        },
        PiCache {
            r_cap, rho, c_obs, n_uniq, ell_c, tau_s, tau_g,
            h_k: h_k.to_vec(), z_enc: z_enc.to_vec(),
            slot_feat, e_sl, mha_r, zr_pre, inv_rms_r, z_r,
            s_r, m_r_soft, m_r_hard, s0_raw, p_cyc, modes,
            con_feat, e_cn, mha_c1, zc1_pre, inv_rms_c1, z_c1,
            mha_c2, zc_pre, inv_rms_c2, z_c, uniq_cols, uniq_bytes,
            s_c, m_c_soft, m_c_hard, cq_u, ck_u, a_c_soft, a_c_cnt,
            qr, qc_u, b_attn, b_cnt,
        },
    )
}

/// Backward exact complet de Pi_Theta (C5 corrigé : pi_F, S_act, S_act^T, A_bilin, S_0, q_soft).
pub fn pi_bwd(
    theta: &Theta,
    cache: &PiCache,
    df_full: &[f64],
    db_full: &[f64],
    ds0_full: &[f64],
    dc_full: &[f64],
    dm_r_ext: &[f64],
    dm_c_ext: &[f64],
    grad: &mut Theta,
    dh_k: &mut [f64],
    dz_enc: &mut [f64],
) {
    let r_cap = cache.r_cap;
    let c_obs = cache.c_obs;
    let n_uniq = cache.n_uniq;
    if r_cap == 0 || c_obs == 0 || n_uniq == 0 {
        return;
    }
    let arch = &theta.arch;
    let d = arch.d;
    let d_h = arch.d_h;
    let k_f = arch.k_f;
    let half_pos = arch.d_pos / 2;
    let d_sf = arch.d_slot_feat();
    let inv_sqrt_dh = 1.0 / (d_h as f64).sqrt();

    let mut dz_r = vec![0.0; r_cap * d_h];
    let mut dz_cu = vec![0.0; n_uniq * d_h];
    let mut dm_r_soft = dm_r_ext.to_vec();
    if dm_r_soft.is_empty() {
        dm_r_soft = vec![0.0; r_cap];
    }
    let mut dm_c_soft = dm_c_ext.to_vec();
    if dm_c_soft.is_empty() {
        dm_c_soft = vec![0.0; n_uniq];
    }

    // 9. Backward B
    let mut dqr = vec![0.0; r_cap * d_h];
    let mut dqc_u = vec![0.0; n_uniq * d_h];
    let mut dsb_row = vec![0.0; n_uniq];
    let mut db_attn_row = vec![0.0; n_uniq];
    for i in 0..r_cap {
        let mut mr_dot = 0.0;
        for u in 0..n_uniq {
            mr_dot += db_full[i * n_uniq + u] * cache.b_attn[i * n_uniq + u];
            db_attn_row[u] = cache.m_r_hard[i] * db_full[i * n_uniq + u];
        }
        dm_r_soft[i] += mr_dot;
        dsb_row.fill(0.0);
        softmax_masked_bwd(&cache.b_attn[i * n_uniq..(i + 1) * n_uniq], cache.b_cnt[i], cache.tau_s, &db_attn_row, &mut dsb_row);
        for u in 0..n_uniq {
            let g = dsb_row[u] * inv_sqrt_dh;
            if g == 0.0 {
                continue;
            }
            for t in 0..d_h {
                dqr[i * d_h + t] += g * cache.qc_u[u * d_h + t];
                dqc_u[u * d_h + t] += g * cache.qr[i * d_h + t];
            }
        }
    }
    let mut dw_dd = vec![0.0; d_h * d_h];
    matmul_bwd(&cache.z_r, theta.slice(theta.off.w_qr), &dqr, r_cap, d_h, d_h, &mut dz_r, &mut dw_dd);
    grad.add_at(theta.off.w_qr, &dw_dd);

    let mut z_cu = vec![0.0; n_uniq * d_h];
    for (p, &col) in cache.uniq_cols.iter().enumerate() {
        z_cu[p * d_h..(p + 1) * d_h].copy_from_slice(&cache.z_c[col * d_h..(col + 1) * d_h]);
    }
    dw_dd.fill(0.0);
    matmul_bwd(&z_cu, theta.slice(theta.off.w_qc), &dqc_u, n_uniq, d_h, d_h, &mut dz_cu, &mut dw_dd);
    grad.add_at(theta.off.w_qc, &dw_dd);

    // 8. Backward ST-Gumbel C via q_soft (a_c_soft, C5)
    let mut dcq_u = vec![0.0; n_uniq * d_h];
    let mut dck_u = vec![0.0; n_uniq * d_h];
    let mut da_row = vec![0.0; n_uniq];
    let mut dlc_row = vec![0.0; n_uniq];
    for p in 0..n_uniq {
        let byte_a = cache.uniq_bytes[p] as usize;
        for u in 0..n_uniq {
            da_row[u] = dc_full[u * ALPHABET_SIZE + byte_a];
        }
        dlc_row.fill(0.0);
        softmax_masked_bwd(&cache.a_c_soft[p * n_uniq..(p + 1) * n_uniq], cache.a_c_cnt[p], cache.tau_g, &da_row, &mut dlc_row);
        for u in 0..n_uniq {
            let g = dlc_row[u] * inv_sqrt_dh;
            if g == 0.0 {
                continue;
            }
            for t in 0..d_h {
                dcq_u[p * d_h + t] += g * cache.ck_u[u * d_h + t];
                dck_u[u * d_h + t] += g * cache.cq_u[p * d_h + t];
            }
        }
    }
    dw_dd.fill(0.0);
    matmul_bwd(&z_cu, theta.slice(theta.off.w_cq), &dcq_u, n_uniq, d_h, d_h, &mut dz_cu, &mut dw_dd);
    grad.add_at(theta.off.w_cq, &dw_dd);
    dw_dd.fill(0.0);
    matmul_bwd(&z_cu, theta.slice(theta.off.w_ck), &dck_u, n_uniq, d_h, d_h, &mut dz_cu, &mut dw_dd);
    grad.add_at(theta.off.w_ck, &dw_dd);
    
    // ST surrogate sur m_c_soft depuis B_full et C_full (C5 : garde w_st/b_st vivants)
    for u in 0..n_uniq {
        let mut mc_dot = 0.0;
        for i in 0..r_cap {
            mc_dot += db_full[i * n_uniq + u] * cache.b_attn[i * n_uniq + u];
        }
        for p in 0..n_uniq {
            let byte_a = cache.uniq_bytes[p] as usize;
            mc_dot += dc_full[u * ALPHABET_SIZE + byte_a] * cache.a_c_soft[p * n_uniq + u];
        }
        dm_c_soft[u] += mc_dot;
    }

    // 7. Backward stick-breaking m_c -> s_c -> w_st, b_st, Z_cu
    let mut dmc_acc = dm_c_soft;
    let mut dsc_logits = vec![0.0; n_uniq];
    for p in (1..n_uniq).rev() {
        let g = dmc_acc[p];
        dmc_acc[p - 1] += g * (1.0 - cache.s_c[p - 1]);
        let dsc = -g * cache.m_c_soft[p - 1];
        dsc_logits[p - 1] += dsc * cache.s_c[p - 1] * (1.0 - cache.s_c[p - 1]);
    }
    let mut dw_st = vec![0.0; d_h];
    let mut db_st = vec![0.0; 1];
    linear_bwd(&z_cu, theta.slice(theta.off.w_st), &dsc_logits, n_uniq, d_h, 1, &mut dz_cu, &mut dw_st, Some(&mut db_st));
    grad.add_at(theta.off.w_st, &dw_st);
    grad.add_at(theta.off.b_st, &db_st);

    // Scatter dz_cu vers dz_c
    let mut dz_c = vec![0.0; c_obs * d_h];
    for (p, &col) in cache.uniq_cols.iter().enumerate() {
        for t in 0..d_h {
            dz_c[col * d_h + t] += dz_cu[p * d_h + t];
        }
    }

    // 6. Backward Z_c
    let mut dzc_pre = vec![0.0; c_obs * d_h];
    let mut dg = vec![0.0; d_h];
    rmsnorm_bwd(&cache.zc_pre, theta.slice(theta.off.gamma_c2), &cache.inv_rms_c2, &dz_c, c_obs, d_h, &mut dzc_pre, &mut dg);
    grad.add_at(theta.off.gamma_c2, &dg);

    let mut dz_c1 = dzc_pre.clone();
    let mut dk_c = vec![0.0; c_obs * d_h];
    let mut dv_c = vec![0.0; c_obs * d_h];
    let mut dwq = vec![0.0; d_h * d_h];
    let mut dwk = vec![0.0; d_h * d_h];
    let mut dwv = vec![0.0; d_h * d_h];
    let mut dwo = vec![0.0; d_h * d_h];
    mha_bwd(
        &cache.mha_c2,
        theta.slice(theta.off.mha_cau_c.w_q),
        theta.slice(theta.off.mha_cau_c.w_k),
        theta.slice(theta.off.mha_cau_c.w_v),
        theta.slice(theta.off.mha_cau_c.w_o),
        &dzc_pre,
        &mut dz_c1,
        &mut dk_c,
        &mut dv_c,
        &mut dwq, &mut dwk, &mut dwv, &mut dwo,
    );
    for idx in 0..c_obs * d_h {
        dz_c1[idx] += dk_c[idx] + dv_c[idx];
    }
    grad.add_at(theta.off.mha_cau_c.w_q, &dwq);
    grad.add_at(theta.off.mha_cau_c.w_k, &dwk);
    grad.add_at(theta.off.mha_cau_c.w_v, &dwv);
    grad.add_at(theta.off.mha_cau_c.w_o, &dwo);

    let mut dzc1_pre = vec![0.0; c_obs * d_h];
    dg.fill(0.0);
    rmsnorm_bwd(&cache.zc1_pre, theta.slice(theta.off.gamma_c1), &cache.inv_rms_c1, &dz_c1, c_obs, d_h, &mut dzc1_pre, &mut dg);
    grad.add_at(theta.off.gamma_c1, &dg);

    let mut de_cn = dzc1_pre.clone();
    dk_c.fill(0.0); dv_c.fill(0.0);
    dwq.fill(0.0); dwk.fill(0.0); dwv.fill(0.0); dwo.fill(0.0);
    mha_bwd(
        &cache.mha_c1,
        theta.slice(theta.off.mha_proj_c.w_q),
        theta.slice(theta.off.mha_proj_c.w_k),
        theta.slice(theta.off.mha_proj_c.w_v),
        theta.slice(theta.off.mha_proj_c.w_o),
        &dzc1_pre,
        &mut de_cn,
        &mut dk_c,
        &mut dv_c,
        &mut dwq, &mut dwk, &mut dwv, &mut dwo,
    );
    for idx in 0..c_obs * d_h {
        dz_enc[idx] += dk_c[idx] + dv_c[idx];
    }
    grad.add_at(theta.off.mha_proj_c.w_q, &dwq);
    grad.add_at(theta.off.mha_proj_c.w_k, &dwk);
    grad.add_at(theta.off.mha_proj_c.w_v, &dwv);
    grad.add_at(theta.off.mha_proj_c.w_o, &dwo);

    let mut dcon_feat = vec![0.0; c_obs * d_sf];
    let mut dw_cn = vec![0.0; d_sf * d_h];
    matmul_bwd(&cache.con_feat, theta.slice(theta.off.w_cn), &de_cn, c_obs, d_sf, d_h, &mut dcon_feat, &mut dw_cn);
    grad.add_at(theta.off.w_cn, &dw_cn);

    let mut dh_cn = vec![0.0; d_h];
    for j in 0..c_obs {
        for t in 0..d_h {
            dh_cn[t] += de_cn[j * d_h + t];
        }
    }
    dw_dd.fill(0.0);
    matmul_bwd(&cache.h_k, theta.slice(theta.off.w_hc), &dh_cn, 1, d_h, d_h, dh_k, &mut dw_dd);
    grad.add_at(theta.off.w_hc, &dw_dd);

    let omega_c = theta.slice(theta.off.omega_c);
    for j in 0..c_obs {
        let jf = j as f64;
        for p in 0..half_pos {
            let ang = omega_c[p] * jf;
            let ds = dcon_feat[j * d_sf + 2 + 2 * p];
            let dc = dcon_feat[j * d_sf + 2 + 2 * p + 1];
            grad.add_scalar(theta.off.omega_c, p, (ds * ang.cos() - dc * ang.sin()) * jf);
        }
    }

    // 5. Backward K_F modes F^(m) (C5 : pi_F, alpha, S_act, S_act_t, A_bilin)
    let mut d_s_act = vec![0.0; r_cap * r_cap];
    let mut d_s_act_t = vec![0.0; r_cap * r_cap];
    let mut d_alpha = vec![0.0; r_cap * 3];
    let mut d_alpha_logits = vec![0.0; r_cap * 3];
    let mut dq_pos = vec![0.0; r_cap * d_h];
    let mut dk_pos = vec![0.0; r_cap * d_h];
    let mut dq_neg = vec![0.0; r_cap * d_h];
    let mut dk_neg = vec![0.0; r_cap * d_h];
    let mut dscores = vec![0.0; r_cap];

    for m in 0..k_f {
        let pm = &theta.off.pi_modes[m];
        let mc = &cache.modes[m];
        let m_off = m * r_cap * r_cap;

        let mut d_pi_f = [0.0; 4];
        d_s_act.fill(0.0);
        d_s_act_t.fill(0.0);
        d_alpha.fill(0.0);

        for i in 0..r_cap {
            let mut mr_dot = 0.0;
            let a0 = mc.alpha[i * 3];
            let a1 = mc.alpha[i * 3 + 1];
            let a2 = mc.alpha[i * 3 + 2];
            for j in 0..r_cap {
                let idx = i * r_cap + j;
                let dfij = df_full[m_off + idx];
                mr_dot += dfij * mc.f_unmasked[idx];
                let dfu = cache.m_r_hard[i] * dfij;
                if dfu == 0.0 {
                    continue;
                }
                let id_ij = if i == j { 1.0 } else { 0.0 };
                d_pi_f[0] += dfu * id_ij;
                d_pi_f[1] += dfu * cache.p_cyc[idx];
                d_pi_f[2] += dfu * mc.s_act[idx];
                d_pi_f[3] += dfu * mc.a_bilin[idx];

                let dab = dfu * mc.pi_f[3];
                d_alpha[i * 3] += dab * cache.p_cyc[idx];
                d_alpha[i * 3 + 1] += dab * mc.s_act[idx];
                d_alpha[i * 3 + 2] += dab * mc.s_act_t[idx];

                d_s_act[idx] += dfu * mc.pi_f[2] + dab * a1;
                d_s_act_t[idx] += dab * a2;
            }
            dm_r_soft[i] += mr_dot;
        }

        // Backward pi_f -> W_pi_f, b_pi_f, h_k
        let mut d_pi_logits = [0.0; 4];
        softmax_masked_bwd(&mc.pi_f, 4, 1.0, &d_pi_f, &mut d_pi_logits);
        let w_pi_f = theta.slice(pm.w_pi_f);
        let mut dw_pif = vec![0.0; 4 * d_h];
        for q in 0..4 {
            let g = d_pi_logits[q];
            grad.add_scalar(pm.b_pi_f, q, g);
            for t in 0..d_h {
                dw_pif[q * d_h + t] = g * cache.h_k[t];
                dh_k[t] += g * w_pi_f[q * d_h + t];
            }
        }
        grad.add_at(pm.w_pi_f, &dw_pif);

        // Backward alpha -> W_alpha, b_alpha, Z_r
        d_alpha_logits.fill(0.0);
        for i in 0..r_cap {
            softmax_masked_bwd(&mc.alpha[i * 3..(i + 1) * 3], 3, 1.0, &d_alpha[i * 3..(i + 1) * 3], &mut d_alpha_logits[i * 3..(i + 1) * 3]);
        }
        let mut dw_a = vec![0.0; d_h * 3];
        let mut db_a = vec![0.0; 3];
        linear_bwd(&cache.z_r, theta.slice(pm.w_alpha), &d_alpha_logits, r_cap, d_h, 3, &mut dz_r, &mut dw_a, Some(&mut db_a));
        grad.add_at(pm.w_alpha, &dw_a);
        grad.add_at(pm.b_alpha, &db_a);

        // Backward S_act & S_act_t
        dq_pos.fill(0.0); dk_pos.fill(0.0);
        dq_neg.fill(0.0); dk_neg.fill(0.0);
        for i in 0..r_cap {
            dscores.fill(0.0);
            softmax_masked_bwd(&mc.s_act[i * r_cap..(i + 1) * r_cap], mc.s_act_cnt[i], cache.tau_s, &d_s_act[i * r_cap..(i + 1) * r_cap], &mut dscores);
            for j in 0..r_cap {
                let g = dscores[j] * inv_sqrt_dh;
                if g != 0.0 {
                    for t in 0..d_h {
                        dq_pos[i * d_h + t] += g * mc.k_pos[j * d_h + t];
                        dk_pos[j * d_h + t] += g * mc.q_pos[i * d_h + t];
                    }
                }
            }
            dscores.fill(0.0);
            softmax_masked_bwd(&mc.s_act_t[i * r_cap..(i + 1) * r_cap], mc.s_act_t_cnt[i], cache.tau_s, &d_s_act_t[i * r_cap..(i + 1) * r_cap], &mut dscores);
            for j in 0..r_cap {
                let g = dscores[j] * inv_sqrt_dh;
                if g != 0.0 {
                    for t in 0..d_h {
                        dq_neg[i * d_h + t] += g * mc.k_neg[j * d_h + t];
                        dk_neg[j * d_h + t] += g * mc.q_neg[i * d_h + t];
                    }
                }
            }
        }
        dw_dd.fill(0.0);
        matmul_bwd(&cache.z_r, theta.slice(pm.w_fq_pos), &dq_pos, r_cap, d_h, d_h, &mut dz_r, &mut dw_dd);
        grad.add_at(pm.w_fq_pos, &dw_dd);
        dw_dd.fill(0.0);
        matmul_bwd(&cache.z_r, theta.slice(pm.w_fk_pos), &dk_pos, r_cap, d_h, d_h, &mut dz_r, &mut dw_dd);
        grad.add_at(pm.w_fk_pos, &dw_dd);
        dw_dd.fill(0.0);
        matmul_bwd(&cache.z_r, theta.slice(pm.w_fq_neg), &dq_neg, r_cap, d_h, d_h, &mut dz_r, &mut dw_dd);
        grad.add_at(pm.w_fq_neg, &dw_dd);
        dw_dd.fill(0.0);
        matmul_bwd(&cache.z_r, theta.slice(pm.w_fk_neg), &dk_neg, r_cap, d_h, d_h, &mut dz_r, &mut dw_dd);
        grad.add_at(pm.w_fk_neg, &dw_dd);
    }

    // 3. Backward S_0 (C5)
    let mut ds0_lin = vec![0.0; r_cap * d];
    for i in 0..r_cap {
        let mut mr_dot = 0.0;
        for t in 0..d {
            let idx = i * d + t;
            let raw = cache.s0_raw[idx];
            mr_dot += ds0_full[idx] * raw;
            let d_raw = cache.m_r_hard[i] * ds0_full[idx];
            ds0_lin[idx] = d_raw * (1.0 - raw * raw);
        }
        dm_r_soft[i] += mr_dot;
    }
    let mut dw_init = vec![0.0; d_h * d];
    let mut db_init = vec![0.0; d];
    linear_bwd(&cache.z_r, theta.slice(theta.off.w_init), &ds0_lin, r_cap, d_h, d, &mut dz_r, &mut dw_init, Some(&mut db_init));
    grad.add_at(theta.off.w_init, &dw_init);
    grad.add_at(theta.off.b_init, &db_init);

    // 2. Backward stick-breaking m_r -> s_r -> w_sr, b_sr, Z_r
    let mut dmr_acc = dm_r_soft;
    let mut dsr_logits = vec![0.0; r_cap];
    for i in (1..r_cap).rev() {
        let g = dmr_acc[i];
        dmr_acc[i - 1] += g * (1.0 - cache.s_r[i - 1]);
        let dsr = -g * cache.m_r_soft[i - 1];
        dsr_logits[i - 1] += dsr * cache.s_r[i - 1] * (1.0 - cache.s_r[i - 1]);
    }
    let mut dw_sr = vec![0.0; d_h];
    let mut db_sr = vec![0.0; 1];
    linear_bwd(&cache.z_r, theta.slice(theta.off.w_sr), &dsr_logits, r_cap, d_h, 1, &mut dz_r, &mut dw_sr, Some(&mut db_sr));
    grad.add_at(theta.off.w_sr, &dw_sr);
    grad.add_at(theta.off.b_sr, &db_sr);

    // 1. Backward Z_r
    let mut dzr_pre = vec![0.0; r_cap * d_h];
    dg.fill(0.0);
    rmsnorm_bwd(&cache.zr_pre, theta.slice(theta.off.gamma_r), &cache.inv_rms_r, &dz_r, r_cap, d_h, &mut dzr_pre, &mut dg);
    grad.add_at(theta.off.gamma_r, &dg);

    let mut de_sl = dzr_pre.clone();
    let mut dk_r = vec![0.0; c_obs * d_h];
    let mut dv_r = vec![0.0; c_obs * d_h];
    dwq.fill(0.0); dwk.fill(0.0); dwv.fill(0.0); dwo.fill(0.0);
    mha_bwd(
        &cache.mha_r,
        theta.slice(theta.off.mha_proj_r.w_q),
        theta.slice(theta.off.mha_proj_r.w_k),
        theta.slice(theta.off.mha_proj_r.w_v),
        theta.slice(theta.off.mha_proj_r.w_o),
        &dzr_pre,
        &mut de_sl,
        &mut dk_r,
        &mut dv_r,
        &mut dwq, &mut dwk, &mut dwv, &mut dwo,
    );
    for idx in 0..c_obs * d_h {
        dz_enc[idx] += dk_r[idx] + dv_r[idx];
    }
    grad.add_at(theta.off.mha_proj_r.w_q, &dwq);
    grad.add_at(theta.off.mha_proj_r.w_k, &dwk);
    grad.add_at(theta.off.mha_proj_r.w_v, &dwv);
    grad.add_at(theta.off.mha_proj_r.w_o, &dwo);

    let mut dslot_feat = vec![0.0; r_cap * d_sf];
    let mut dw_sl = vec![0.0; d_sf * d_h];
    matmul_bwd(&cache.slot_feat, theta.slice(theta.off.w_sl), &de_sl, r_cap, d_sf, d_h, &mut dslot_feat, &mut dw_sl);
    grad.add_at(theta.off.w_sl, &dw_sl);

    let mut dh_sl = vec![0.0; d_h];
    for i in 0..r_cap {
        for t in 0..d_h {
            dh_sl[t] += de_sl[i * d_h + t];
        }
    }
    dw_dd.fill(0.0);
    matmul_bwd(&cache.h_k, theta.slice(theta.off.w_hl), &dh_sl, 1, d_h, d_h, dh_k, &mut dw_dd);
    grad.add_at(theta.off.w_hl, &dw_dd);

    let omega_r = theta.slice(theta.off.omega_r);
    for i in 0..r_cap {
        let ir = i as f64;
        for p in 0..half_pos {
            let ang = omega_r[p] * ir;
            let ds = dslot_feat[i * d_sf + 2 + 2 * p];
            let dc = dslot_feat[i * d_sf + 2 + 2 * p + 1];
            grad.add_scalar(theta.off.omega_r, p, (ds * ang.cos() - dc * ang.sin()) * ir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchDims;
    use crate::mod_h::h_fwd;
    use crate::rng::Rng;

    #[test]
    fn pi_sa_equivariance_and_grad_check() {
        let arch = ArchDims::reference();
        let mut rng = Rng::from_seed(31);
        let th = Theta::init_canonical(arch, &mut rng);
        let perm = rng.random_perm_sa();
        let bytes = b"ABABCA";
        let bytes_p: Vec<u8> = bytes.iter().map(|&x| perm[x as usize]).collect();
        let brk = [0u8, 1, 0, 1, 0, 1];
        let les = vec![0.0; arch.d_les];

        let (ho1, _) = h_fwd(&th, bytes, &brk, &les, 1e-6);
        let (ho2, _) = h_fwd(&th, &bytes_p, &brk, &les, 1e-6);
        let hk1 = &ho1.h_mat[..arch.d_h];
        let hk2 = &ho2.h_mat[..arch.d_h];

        let (po1, pc1) = pi_fwd(&th, hk1, &ho1.z_enc, bytes, 3, 0.8, 0.9, 1e-6, None);
        let (po2, _) = pi_fwd(&th, hk2, &ho2.z_enc, &bytes_p, 3, 0.8, 0.9, 1e-6, None);

        assert_eq!(po1.rho, po2.rho);
        assert_eq!(po1.ell_c, po2.ell_c);
        for i in 0..po1.f_full.len() {
            assert!((po1.f_full[i] - po2.f_full[i]).abs() < 1e-12);
        }
        for i in 0..po1.b_full.len() {
            assert!((po1.b_full[i] - po2.b_full[i]).abs() < 1e-12);
        }
        // C_full strictement S_A-équivariante
        for u in 0..po1.n_uniq {
            for a in 0..ALPHABET_SIZE {
                assert_eq!(
                    po1.c_full[u * ALPHABET_SIZE + a],
                    po2.c_full[u * ALPHABET_SIZE + perm[a] as usize]
                );
            }
        }

        // Vérification gradient analytique sur F, B, S0 (C5 complet)
        let wf: Vec<f64> = (0..po1.f_full.len()).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let wb: Vec<f64> = (0..po1.b_full.len()).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let ws: Vec<f64> = (0..po1.s0_full.len()).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let wc = vec![0.0; po1.c_full.len()];
        let mut grad = Theta::zeros(arch);
        let mut dhk = vec![0.0; arch.d_h];
        let mut dz = vec![0.0; ho1.z_enc.len()];
        pi_bwd(&th, &pc1, &wf, &wb, &ws, &wc, &[], &[], &mut grad, &mut dhk, &mut dz);

        let h = 1e-6;
        let eval_fn = |tx: &Theta| -> f64 {
            let (px, _) = pi_fwd(tx, hk1, &ho1.z_enc, bytes, 3, 0.8, 0.9, 1e-6, None);
            let s1: f64 = (0..px.f_full.len()).map(|i| px.f_full[i] * wf[i]).sum();
            let s2: f64 = (0..px.b_full.len()).map(|i| px.b_full[i] * wb[i]).sum();
            let s3: f64 = (0..px.s0_full.len()).map(|i| px.s0_full[i] * ws[i]).sum();
            s1 + s2 + s3
        };
        // (a) Paramètres continus (hors ST m_r_soft)
        for idx in [
            th.off.pi_modes[0].w_fq_pos.start + 1,
            th.off.pi_modes[0].w_fq_neg.start + 2,
            th.off.pi_modes[0].w_alpha.start + 1,
            th.off.pi_modes[0].w_pi_f.start + 3,
            th.off.w_init.start + 4,
            th.off.w_qr.start + 5,
            th.off.w_qc.start + 2,
        ] {
            let mut tp = th.clone();
            let mut tm = th.clone();
            tp.data[idx] += h;
            tm.data[idx] -= h;
            let num = (eval_fn(&tp) - eval_fn(&tm)) / (2.0 * h);
            let ana = grad.data[idx];
            assert!((num - ana).abs() < 1e-5, "idx={idx} num={num} ana={ana}");
        }
        // (b) Chemin stick-breaking exact (m_r_soft -> s_r -> w_sr, b_sr, omega_r)
        let wr: Vec<f64> = (0..po1.m_r_soft.len()).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let zf = vec![0.0; po1.f_full.len()];
        let zb = vec![0.0; po1.b_full.len()];
        let zs = vec![0.0; po1.s0_full.len()];
        let zc = vec![0.0; po1.c_full.len()];
        let mut grad_mr = Theta::zeros(arch);
        let mut dhk_mr = vec![0.0; arch.d_h];
        let mut dz_mr = vec![0.0; ho1.z_enc.len()];
        pi_bwd(&th, &pc1, &zf, &zb, &zs, &zc, &wr, &[], &mut grad_mr, &mut dhk_mr, &mut dz_mr);
        let eval_mr = |tx: &Theta| -> f64 {
            let (px, _) = pi_fwd(tx, hk1, &ho1.z_enc, bytes, 3, 0.8, 0.9, 1e-6, None);
            (0..px.m_r_soft.len()).map(|i| px.m_r_soft[i] * wr[i]).sum()
        };
        for idx in [th.off.omega_r.start + 1, th.off.w_sr.start + 3, th.off.b_sr.start] {
            let mut tp = th.clone();
            let mut tm = th.clone();
            tp.data[idx] += h;
            tm.data[idx] -= h;
            let num = (eval_mr(&tp) - eval_mr(&tm)) / (2.0 * h);
            let ana = grad_mr.data[idx];
            assert!((num - ana).abs() < 1e-5, "mr idx={idx} num={num} ana={ana}");
        }
    }
}