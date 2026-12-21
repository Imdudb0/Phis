use crate::mod_rec::PhaseCCache;
use crate::params::Theta;
use crate::tensor::{d_gelu, gelu, linear_bwd, linear_fwd};
use crate::wpass::MRel;

/// Snapshot profondeur 1 avant étape t (§2.9, comptabilité exacte beta_snap incluant PhaseCCache C3).
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub m_rel: MRel,
    pub c_mat: Vec<f64>,
    pub r_abs: Vec<f64>,
    pub phase_c: PhaseCCache,
    pub step_t: usize,
    pub e_prev: f64,
}

/// Construit le vecteur diagnostique delta_diag in R^{6 + 2*d_R} (§2.9).
pub fn build_delta_diag(
    e_cur: f64,
    e_prev: f64,
    v_cur: f64,
    g_nt1: f64,
    g_nt2: f64,
    g_nt4: f64,
    r_cur: &[f64],
    r_prev: &[f64],
) -> Vec<f64> {
    let dr = r_cur.len();
    debug_assert_eq!(dr, r_prev.len());
    let mut out = Vec::with_capacity(6 + 2 * dr);
    out.push(e_cur);
    out.push(e_prev);
    out.push(v_cur);
    out.push(g_nt1);
    out.push(g_nt2);
    out.push(g_nt4);
    out.extend_from_slice(r_cur);
    for i in 0..dr {
        out.push(r_cur[i] - r_prev[i]);
    }
    out
}

#[derive(Clone, Debug)]
pub struct LessonCache {
    pub delta_diag: Vec<f64>,
    pub h1_pre: Vec<f64>,
    pub h1_act: Vec<f64>,
    pub les: Vec<f64>,
}

/// Générateur de leçon Lesson_Theta(delta_diag) -> les in (-1, 1)^{d_les}.
pub fn lesson_fwd(theta: &Theta, delta_diag: &[f64]) -> (Vec<f64>, LessonCache) {
    let d_in = theta.arch.d_diag();
    let d_les = theta.arch.d_les;
    debug_assert_eq!(delta_diag.len(), d_in);

    let h1_pre = linear_fwd(
        delta_diag,
        theta.slice(theta.off.w_les1),
        Some(theta.slice(theta.off.b_les1)),
        1,
        d_in,
        d_les,
    );
    let h1_act: Vec<f64> = h1_pre.iter().map(|&u| gelu(u)).collect();
    let h2_pre = linear_fwd(
        &h1_act,
        theta.slice(theta.off.w_les2),
        Some(theta.slice(theta.off.b_les2)),
        1,
        d_les,
        d_les,
    );
    let les: Vec<f64> = h2_pre.iter().map(|&u| u.tanh()).collect();
    (
        les.clone(),
        LessonCache {
            delta_diag: delta_diag.to_vec(),
            h1_pre,
            h1_act,
            les,
        },
    )
}

/// Backward exact de Lesson_Theta.
pub fn lesson_bwd(
    theta: &Theta,
    cache: &LessonCache,
    dles_out: &[f64],
    grad: &mut Theta,
    d_delta_diag: &mut [f64],
) {
    let d_in = theta.arch.d_diag();
    let d_les = theta.arch.d_les;
    let dh2_pre: Vec<f64> = (0..d_les)
        .map(|i| dles_out[i] * (1.0 - cache.les[i] * cache.les[i]))
        .collect();
    let mut dh1_act = vec![0.0; d_les];
    let mut dw2 = vec![0.0; d_les * d_les];
    let mut db2 = vec![0.0; d_les];
    linear_bwd(
        &cache.h1_act,
        theta.slice(theta.off.w_les2),
        &dh2_pre,
        1,
        d_les,
        d_les,
        &mut dh1_act,
        &mut dw2,
        Some(&mut db2),
    );
    grad.add_at(theta.off.w_les2, &dw2);
    grad.add_at(theta.off.b_les2, &db2);

    let dh1_pre: Vec<f64> = (0..d_les)
        .map(|i| dh1_act[i] * d_gelu(cache.h1_pre[i]))
        .collect();
    let mut dw1 = vec![0.0; d_in * d_les];
    let mut db1 = vec![0.0; d_les];
    linear_bwd(
        &cache.delta_diag,
        theta.slice(theta.off.w_les1),
        &dh1_pre,
        1,
        d_in,
        d_les,
        d_delta_diag,
        &mut dw1,
        Some(&mut db1),
    );
    grad.add_at(theta.off.w_les1, &dw1);
    grad.add_at(theta.off.b_les1, &db1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchDims;
    use crate::rng::Rng;

    #[test]
    fn lesson_grad_check() {
        let arch = ArchDims::reference();
        let mut rng = Rng::from_seed(41);
        let th = Theta::init_canonical(arch, &mut rng);
        let r1: Vec<f64> = (0..arch.d_r_abs).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let r2: Vec<f64> = (0..arch.d_r_abs).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let dd = build_delta_diag(0.4, 0.1, 0.2, 1.0, 1.0, 0.0, &r1, &r2);
        let (les, cache) = lesson_fwd(&th, &dd);
        let w: Vec<f64> = (0..arch.d_les).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let mut grad = Theta::zeros(arch);
        let mut ddd = vec![0.0; dd.len()];
        lesson_bwd(&th, &cache, &w, &mut grad, &mut ddd);

        let h = 1e-6;
        for idx in [th.off.w_les1.start + 5, th.off.b_les1.start + 2, th.off.w_les2.start + 7, th.off.b_les2.start + 1] {
            let mut tp = th.clone();
            let mut tm = th.clone();
            tp.data[idx] += h;
            tm.data[idx] -= h;
            let (lp, _) = lesson_fwd(&tp, &dd);
            let (lm, _) = lesson_fwd(&tm, &dd);
            let num: f64 = (0..les.len()).map(|i| w[i] * (lp[i] - lm[i]) / (2.0 * h)).sum();
            assert!((num - grad.data[idx]).abs() < 1e-6);
        }
    }
}