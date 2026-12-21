use crate::config::{ArchDims, RamLayout};
use crate::params::Theta;
use crate::tensor::{heaviside, relu, sigmoid, softplus};
use crate::wpass::MRel;

#[derive(Clone, Debug)]
pub struct GOut {
    pub g_r: usize,
    pub g_c: usize,
    pub delta_r_soft: f64,
    pub delta_c_soft: f64,
    pub saturated_r: bool,
    pub saturated_c: bool,
}

#[derive(Clone, Debug)]
pub struct GCache {
    pub h_star: Vec<f64>,
    pub s_gr: f64,
    pub s_gc: f64,
    pub alpha_gr: f64,
    pub alpha_gc: f64,
    pub alpha_gr_tilde: f64,
    pub alpha_gc_tilde: f64,
    pub saturated_r: bool,
    pub saturated_c: bool,
}

/// Module de neurogenèse dynamique G_Theta (§2.2bis) avec repli séquentiel RAM (§3.0(3)).
pub fn g_fwd(
    theta: &Theta,
    h_star: &[f64],
    cur_r_obs: usize,
    cur_c_obs: usize,
    cur_r_rel: usize,
    cur_c_rel: usize,
    ram: &RamLayout,
    b_ram: u64,
    beta_rest: u64,
) -> (GOut, GCache) {
    let arch = &theta.arch;
    let w_gr = theta.slice(theta.off.w_gr);
    let w_gc = theta.slice(theta.off.w_gc);
    let b_gr = theta.slice(theta.off.b_gr)[0];
    let b_gc = theta.slice(theta.off.b_gc)[0];
    let agr_t = theta.slice(theta.off.alpha_gr_tilde)[0];
    let agc_t = theta.slice(theta.off.alpha_gc_tilde)[0];

    let mut s_gr = b_gr;
    let mut s_gc = b_gc;
    for i in 0..arch.d_h {
        let hi = h_star[i];
        s_gr += w_gr[i] * hi;
        s_gc += w_gc[i] * hi;
    }

    let alpha_gr = softplus(agr_t);
    let alpha_gc = softplus(agc_t);
    let delta_r_soft = alpha_gr * relu(s_gr);
    let delta_c_soft = alpha_gc * relu(s_gc);

    let g_r_raw = if delta_r_soft > 0.0 {
        delta_r_soft.floor().min(u32::MAX as f64) as usize
    } else {
        0
    };
    let g_c_raw = if delta_c_soft > 0.0 {
        delta_c_soft.floor().min(u32::MAX as f64) as usize
    } else {
        0
    };

    // Repli séquentiel strict (§3.0(3)) : borner g_r puis g_c sous budget B_RAM.
    let fits = |gr: usize, gc: usize| -> bool {
        let obs_b = ram.beta_obs(cur_r_obs.saturating_add(gr), cur_c_obs.saturating_add(gc));
        let rel_b = ram.beta_rel(arch, cur_r_rel.saturating_add(gr), cur_c_rel.saturating_add(gc));
        obs_b.saturating_add(rel_b).saturating_add(beta_rest) <= b_ram
    };

    let (g_r, g_c) = if fits(g_r_raw, g_c_raw) {
        (g_r_raw, g_c_raw)
    } else {
        let gr_max = max_feasible_step(g_r_raw, |gr| fits(gr, 0));
        let gc_max = max_feasible_step(g_c_raw, |gc| fits(gr_max, gc));
        (gr_max, gc_max)
    };

    let saturated_r = g_r < g_r_raw;
    let saturated_c = g_c < g_c_raw;

    (
        GOut {
            g_r,
            g_c,
            delta_r_soft,
            delta_c_soft,
            saturated_r,
            saturated_c,
        },
        GCache {
            h_star: h_star.to_vec(),
            s_gr,
            s_gc,
            alpha_gr,
            alpha_gc,
            alpha_gr_tilde: agr_t,
            alpha_gc_tilde: agc_t,
            saturated_r,
            saturated_c,
        },
    )
}

/// Recherche dichotomique exacte du plus grand pas faisable dans [0, upper].
fn max_feasible_step<F: Fn(usize) -> bool>(upper: usize, ok: F) -> usize {
    if upper == 0 || !ok(0) {
        return 0;
    }
    if ok(upper) {
        return upper;
    }
    let mut lo = 0usize;
    let mut hi = upper;
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if ok(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Backward exact ST de G_Theta (via d_delta_r_soft, d_delta_c_soft provenant de L_grow ou ST).
pub fn g_bwd(
    theta: &Theta,
    cache: &GCache,
    d_delta_r_soft: f64,
    d_delta_c_soft: f64,
    dh_star: &mut [f64],
    grad: &mut Theta,
) {
    let arch = &theta.arch;
    let w_gr = theta.slice(theta.off.w_gr);
    let w_gc = theta.slice(theta.off.w_gc);

    let hr = heaviside(cache.s_gr);
    let hc = heaviside(cache.s_gc);

    if d_delta_r_soft != 0.0 && hr > 0.0 {
        let ds_gr = d_delta_r_soft * cache.alpha_gr;
        let dagr_t = d_delta_r_soft * cache.s_gr * sigmoid(cache.alpha_gr_tilde);
        grad.add_scalar(theta.off.b_gr, 0, ds_gr);
        grad.add_scalar(theta.off.alpha_gr_tilde, 0, dagr_t);
        for i in 0..arch.d_h {
            grad.add_scalar(theta.off.w_gr, i, ds_gr * cache.h_star[i]);
            dh_star[i] += ds_gr * w_gr[i];
        }
    }
    if d_delta_c_soft != 0.0 && hc > 0.0 {
        let ds_gc = d_delta_c_soft * cache.alpha_gc;
        let dagc_t = d_delta_c_soft * cache.s_gc * sigmoid(cache.alpha_gc_tilde);
        grad.add_scalar(theta.off.b_gc, 0, ds_gc);
        grad.add_scalar(theta.off.alpha_gc_tilde, 0, dagc_t);
        for i in 0..arch.d_h {
            grad.add_scalar(theta.off.w_gc, i, ds_gc * cache.h_star[i]);
            dh_star[i] += ds_gc * w_gc[i];
        }
    }
}

/// Concaténation par blocs de zéro-extension sur M_rel (§2.2bis).
pub fn grow_m_rel(m: &MRel, g_r: usize, g_c: usize) -> MRel {
    if g_r == 0 && g_c == 0 {
        return m.clone();
    }
    let nr = m.rho + g_r;
    let nc = m.ell_c + g_c;
    let mut out = MRel::zeros(m.k_f, nr, nc, m.d);
    for mode in 0..m.k_f {
        let src = m.f_mode(mode);
        let dst = out.f_mode_mut(mode);
        for i in 0..m.rho {
            dst[i * nr..i * nr + m.rho].copy_from_slice(&src[i * m.rho..(i + 1) * m.rho]);
        }
    }
    for i in 0..m.rho {
        out.b_mat[i * nc..i * nc + m.ell_c].copy_from_slice(&m.b_mat[i * m.ell_c..(i + 1) * m.ell_c]);
        out.s_mat[i * m.d..(i + 1) * m.d].copy_from_slice(&m.s_mat[i * m.d..(i + 1) * m.d]);
    }
    out
}

/// Opérateur adjoint exact G^* : tronque les gradients aux lignes/colonnes préexistantes.
pub fn grow_m_rel_bwd(
    arch: &ArchDims,
    prev_rho: usize,
    prev_ell_c: usize,
    df_grown: &[f64],
    db_grown: &[f64],
    ds_grown: &[f64],
    grown_rho: usize,
    grown_ell_c: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut df = vec![0.0; arch.k_f * prev_rho * prev_rho];
    let mut db = vec![0.0; prev_rho * prev_ell_c];
    let mut ds = vec![0.0; prev_rho * arch.d];

    for mode in 0..arch.k_f {
        let s_off = mode * grown_rho * grown_rho;
        let d_off = mode * prev_rho * prev_rho;
        for i in 0..prev_rho {
            df[d_off + i * prev_rho..d_off + (i + 1) * prev_rho]
                .copy_from_slice(&df_grown[s_off + i * grown_rho..s_off + i * grown_rho + prev_rho]);
        }
    }
    for i in 0..prev_rho {
        db[i * prev_ell_c..(i + 1) * prev_ell_c]
            .copy_from_slice(&db_grown[i * grown_ell_c..i * grown_ell_c + prev_ell_c]);
        ds[i * arch.d..(i + 1) * arch.d]
            .copy_from_slice(&ds_grown[i * arch.d..(i + 1) * arch.d]);
    }
    (df, db, ds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn g_sequential_fallback_and_adjoint() {
        let arch = ArchDims::reference();
        let mut rng = Rng::from_seed(5);
        let th = Theta::init_canonical(arch, &mut rng);
        let lay = RamLayout::reference_f32();
        let h_star = vec![0.0; arch.d_h]; // s_gr = s_gc = +2.0, softplus(0.55) ~ 1.005 -> raw = 2

        let (out_ok, _) = g_fwd(&th, &h_star, 0, 0, 0, 0, &lay, 1 << 20, 0);
        assert_eq!(out_ok.g_r, 2);
        assert_eq!(out_ok.g_c, 2);
        assert!(!out_ok.saturated_r && !out_ok.saturated_c);

        // Budget trop serré -> saturation exacte à 0 sans dépassement
        let (out_sat, _) = g_fwd(&th, &h_star, 0, 0, 0, 0, &lay, 10, 0);
        assert_eq!(out_sat.g_r, 0);
        assert_eq!(out_sat.g_c, 0);
        assert!(out_sat.saturated_r && out_sat.saturated_c);

        // Adjoint G^* exact
        let mut m = MRel::zeros(arch.k_f, 2, 3, arch.d);
        m.f_mats[0] = 1.5;
        let mg = grow_m_rel(&m, 2, 1);
        assert_eq!(mg.rho, 4);
        assert_eq!(mg.ell_c, 4);
        let (df, db, ds) = grow_m_rel_bwd(
            &arch,
            2,
            3,
            &mg.f_mats,
            &mg.b_mat,
            &mg.s_mat,
            4,
            4,
        );
        assert_eq!(df[0], 1.5);
        assert_eq!(db.len(), 6);
        assert_eq!(ds.len(), 2 * arch.d);
    }
}