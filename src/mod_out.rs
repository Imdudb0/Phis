use crate::ALPHABET_SIZE;
use crate::mod_pi::PiOut;
use crate::wpass::MRel;

/// Sortie compacte de Out_Theta (invoquée une seule fois par hypothèse candidate, §2.5).
#[derive(Clone, Debug)]
pub struct OutResult {
    pub m_rel: MRel,
    pub c_mat: Vec<f64>, // ell_c * 256
    pub r_cap: usize,
    pub n_uniq: usize,
}

/// Tronque la sortie de Pi_Theta exactement aux dimensions actives (rho, ell_c).
pub fn out_fwd(k_f: usize, d: usize, pi: &PiOut) -> OutResult {
    let rho = pi.rho;
    let ell_c = pi.ell_c;
    let r_cap = pi.r_cap;
    let n_uniq = pi.n_uniq;

    if rho == 0 || ell_c == 0 {
        return OutResult {
            m_rel: MRel::empty(k_f, d),
            c_mat: Vec::new(),
            r_cap,
            n_uniq,
        };
    }

    let mut m_rel = MRel::zeros(k_f, rho, ell_c, d);
    for m in 0..k_f {
        let src_off = m * r_cap * r_cap;
        let dst = m_rel.f_mode_mut(m);
        for i in 0..rho {
            dst[i * rho..(i + 1) * rho]
                .copy_from_slice(&pi.f_full[src_off + i * r_cap..src_off + i * r_cap + rho]);
        }
    }
    for i in 0..rho {
        m_rel.b_mat[i * ell_c..(i + 1) * ell_c]
            .copy_from_slice(&pi.b_full[i * n_uniq..i * n_uniq + ell_c]);
        m_rel.s_mat[i * d..(i + 1) * d]
            .copy_from_slice(&pi.s0_full[i * d..(i + 1) * d]);
    }
    let c_mat = pi.c_full[..ell_c * ALPHABET_SIZE].to_vec();

    OutResult {
        m_rel,
        c_mat,
        r_cap,
        n_uniq,
    }
}

/// Adjoint exact de Out_Theta : zéro-padding inverse vers les buffers de Pi_Theta.
pub fn out_bwd(
    k_f: usize,
    d: usize,
    rho: usize,
    ell_c: usize,
    r_cap: usize,
    n_uniq: usize,
    df: &[f64],
    db: &[f64],
    ds0: &[f64],
    dc: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut df_full = vec![0.0; k_f * r_cap * r_cap];
    let mut db_full = vec![0.0; r_cap * n_uniq];
    let mut ds0_full = vec![0.0; r_cap * d];
    let mut dc_full = vec![0.0; n_uniq * ALPHABET_SIZE];

    if rho == 0 || ell_c == 0 {
        return (df_full, db_full, ds0_full, dc_full);
    }

    for m in 0..k_f {
        let dst_off = m * r_cap * r_cap;
        let src_off = m * rho * rho;
        for i in 0..rho {
            df_full[dst_off + i * r_cap..dst_off + i * r_cap + rho]
                .copy_from_slice(&df[src_off + i * rho..src_off + (i + 1) * rho]);
        }
    }
    for i in 0..rho {
        db_full[i * n_uniq..i * n_uniq + ell_c]
            .copy_from_slice(&db[i * ell_c..(i + 1) * ell_c]);
        ds0_full[i * d..(i + 1) * d]
            .copy_from_slice(&ds0[i * d..(i + 1) * d]);
    }
    dc_full[..ell_c * ALPHABET_SIZE].copy_from_slice(&dc[..ell_c * ALPHABET_SIZE]);

    (df_full, db_full, ds0_full, dc_full)
}