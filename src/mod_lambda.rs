use crate::config::InfHparams;
use crate::params::Theta;
use crate::tensor::{d_gelu, gelu, heaviside, linear_bwd, linear_fwd, sigmoid};

/// Vecteur d'entrée z_t in R^{4 + 3*d_R} du critique V_Theta (§2.8).
pub fn build_critic_input(
    s_norm: f64,
    e_cur_norm: f64,
    err_norm: f64,
    mem_norm: f64,
    r_cur: &[f64],
    r_prev: &[f64],
) -> Vec<f64> {
    let dr = r_cur.len();
    debug_assert_eq!(dr, r_prev.len());
    let mut z = Vec::with_capacity(4 + 3 * dr);
    z.push(s_norm);
    z.push(e_cur_norm);
    z.push(err_norm);
    z.push(mem_norm);
    z.extend_from_slice(r_cur);
    z.extend_from_slice(r_prev);
    for i in 0..dr {
        z.push(r_cur[i] - r_prev[i]);
    }
    z
}

#[derive(Clone, Debug)]
pub struct CriticCache {
    pub z_in: Vec<f64>,
    pub h_pre: Vec<f64>,
    pub h_act: Vec<f64>,
    pub v_val: f64,
}

/// Forward du critique V_Theta(z) -> proba de survie dans (0, 1).
pub fn critic_fwd(theta: &Theta, z_in: &[f64]) -> (f64, CriticCache) {
    let d_z = theta.arch.d_z_critic();
    let d_v = theta.arch.d_v;
    debug_assert_eq!(z_in.len(), d_z);
    let h_pre = linear_fwd(
        z_in,
        theta.slice(theta.off.w_v1),
        Some(theta.slice(theta.off.b_v1)),
        1,
        d_z,
        d_v,
    );
    let h_act: Vec<f64> = h_pre.iter().map(|&u| gelu(u)).collect();
    let w_v2 = theta.slice(theta.off.w_v2);
    let b_v2 = theta.slice(theta.off.b_v2)[0];
    let mut logit = b_v2;
    for i in 0..d_v {
        logit += h_act[i] * w_v2[i];
    }
    let v_val = sigmoid(logit);
    (
        v_val,
        CriticCache {
            z_in: z_in.to_vec(),
            h_pre,
            h_act,
            v_val,
        },
    )
}

/// Backward exact du critique V_Theta.
pub fn critic_bwd(
    theta: &Theta,
    cache: &CriticCache,
    dv_val: f64,
    grad: &mut Theta,
    dz_in: &mut [f64],
) {
    let d_z = theta.arch.d_z_critic();
    let d_v = theta.arch.d_v;
    let d_logit = dv_val * cache.v_val * (1.0 - cache.v_val);
    grad.add_scalar(theta.off.b_v2, 0, d_logit);
    let w_v2 = theta.slice(theta.off.w_v2);
    let mut dh_pre = vec![0.0; d_v];
    for i in 0..d_v {
        grad.add_scalar(theta.off.w_v2, i, d_logit * cache.h_act[i]);
        dh_pre[i] = d_logit * w_v2[i] * d_gelu(cache.h_pre[i]);
    }
    let mut dw_v1 = vec![0.0; d_z * d_v];
    let mut db_v1 = vec![0.0; d_v];
    linear_bwd(
        &cache.z_in,
        theta.slice(theta.off.w_v1),
        &dh_pre,
        1,
        d_z,
        d_v,
        dz_in,
        &mut dw_v1,
        Some(&mut db_v1),
    );
    grad.add_at(theta.off.w_v1, &dw_v1);
    grad.add_at(theta.off.b_v1, &db_v1);
}

#[derive(Clone, Copy, Debug)]
pub struct ProbeOut {
    pub delta_r: f64,
    pub g_nt1: f64,
    pub g_nt2: f64,
    pub g_nt4: f64,
    pub g_nt1_soft: f64,
    pub g_nt2_soft: f64,
    pub g_nt4_soft: f64,
    pub need_abd: bool,
    pub survived: bool,
}

#[inline]
pub fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut sq = 0.0;
    for i in 0..a.len().min(b.len()) {
        let d = a[i] - b[i];
        sq += d * d;
    }
    sq.sqrt()
}

/// Portes diagnostiques NT1/NT2/NT4 et substituts lisses ST (§2.8).
pub fn causal_probe(
    p_x: f64,
    r_cur: &[f64],
    r_prev: &[f64],
    v_val: f64,
    inf: &InfHparams,
) -> ProbeOut {
    let delta_r = l2_diff(r_cur, r_prev);
    let u1 = inf.mu_0 - p_x;
    let u2 = delta_r - inf.eps_r;
    let u4 = inf.tau_v - v_val;

    let g_nt1 = heaviside(u1);
    let g_nt2 = heaviside(u2);
    let g_nt4 = heaviside(u4);
    let g_nt1_soft = sigmoid(u1 / inf.tau_h);
    let g_nt2_soft = sigmoid(u2 / inf.tau_h);
    let g_nt4_soft = sigmoid(u4 / inf.tau_h);

    let need_abd = g_nt1 > 0.5 || g_nt2 > 0.5 || g_nt4 > 0.5;
    let survived = g_nt4 < 0.5;
    ProbeOut {
        delta_r,
        g_nt1,
        g_nt2,
        g_nt4,
        g_nt1_soft,
        g_nt2_soft,
        g_nt4_soft,
        need_abd,
        survived,
    }
}

/// Score de sélection sigma_k (plus petit = meilleur, bris d'égalité par plus petit indice k).
#[inline]
pub fn candidate_score(
    e_norm: f64,
    v_val: f64,
    delta_r: f64,
    admissible: bool,
    inf: &InfHparams,
) -> f64 {
    let pen_adm = if admissible { 0.0 } else { inf.m_big };
    inf.beta_err * e_norm + inf.beta_v * (1.0 - v_val) + inf.beta_r * delta_r + pen_adm
}

/// Sélection déterministe k* = argmin_k sigma_k (bris d'égalité au plus petit indice).
pub fn select_best_hypothesis(scores: &[f64]) -> usize {
    assert!(!scores.is_empty());
    let mut best = 0usize;
    let mut best_val = scores[0];
    for (k, &s) in scores.iter().enumerate().skip(1) {
        if s < best_val {
            best_val = s;
            best = k;
        }
    }
    best
}

/// Vérification de survie temporelle (g_NT4 == 0 <=> v_val >= tau_v).
#[inline]
pub fn survival_detect(v_val: f64, inf: &InfHparams) -> bool {
    v_val >= inf.tau_v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchDims;
    use crate::rng::Rng;

    #[test]
    fn critic_grad_and_selection_rules() {
        let arch = ArchDims::reference();
        let inf = InfHparams::reference();
        let mut rng = Rng::from_seed(37);
        let th = Theta::init_canonical(arch, &mut rng);

        let r1: Vec<f64> = (0..arch.d_r_abs).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let r2: Vec<f64> = (0..arch.d_r_abs).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let z = build_critic_input(0.3, 0.2, 0.1, 0.05, &r1, &r2);
        let (v, cache) = critic_fwd(&th, &z);
        assert!(v > 0.0 && v < 1.0);

        let mut grad = Theta::zeros(arch);
        let mut dz = vec![0.0; z.len()];
        critic_bwd(&th, &cache, 1.0, &mut grad, &mut dz);

        let h = 1e-6;
        for idx in [th.off.w_v1.start + 3, th.off.b_v1.start + 1, th.off.w_v2.start + 2, th.off.b_v2.start] {
            let mut tp = th.clone();
            let mut tm = th.clone();
            tp.data[idx] += h;
            tm.data[idx] -= h;
            let (vp, _) = critic_fwd(&tp, &z);
            let (vm, _) = critic_fwd(&tm, &z);
            let num = (vp - vm) / (2.0 * h);
            assert!((num - grad.data[idx]).abs() < 1e-6);
        }

        // Un candidat admissible bat toujours un non-admissible grâce à beta_adm/m_big
        let s_adm = candidate_score(1.0, 0.0, 1.0, true, &inf);
        let s_bad = candidate_score(0.0, 1.0, 0.0, false, &inf);
        assert!(s_adm < s_bad);
        assert_eq!(select_best_hypothesis(&[0.5, 0.2, 0.2, 0.9]), 1);
    }
}