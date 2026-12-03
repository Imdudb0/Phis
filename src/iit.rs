use crate::grounding::{
    compute_continuous_grounding, continuous_in_context, continuous_relational_residual, f_sat,
    relu, sigmoid, CausalGraph, ContinuousGrounding, EPS,
};
use crate::ptgrs::Episode;

// ============================================================================
// Constantes J_v2 (identiques au banc continu falsifié 4/4)
// ============================================================================
pub const TAU: f64 = 0.50;
pub const B_OBS_COEFF: f64 = 0.35;
pub const B_OBS_BASE: f64 = 0.35;
pub const KAPPA_PHI: f64 = 0.02;
pub const BETA_VER: f64 = 0.65;
pub const LAMBDA_REL: f64 = 0.25;
pub const EPS_REF: f64 = 0.20;
pub const DELTA_DEP: f64 = 0.35;
pub const MAX_WIN: usize = 10;

const INV_LN2: f64 = std::f64::consts::LOG2_E;

#[inline]
pub fn phi_gate(phi_s_norm: f64) -> f64 {
    if phi_s_norm <= 0.0 {
        0.0
    } else {
        phi_s_norm / (phi_s_norm + KAPPA_PHI)
    }
}

#[inline]
fn intrinsic_info(p: f64, q: f64) -> f64 {
    if p <= 1e-15 {
        return 0.0;
    }
    let ratio = p / q.max(1e-30);
    if ratio <= 1.0 { 0.0 } else { p * ratio.log2() }
}

#[inline]
fn partition_diff(p: f64, q: f64) -> f64 {
    if p <= 1e-15 {
        return 0.0;
    }
    p * (p / q.max(1e-30)).log2().abs()
}

/// Dérivées exactes (d/dp, d/dq) de p * |log2(p / q)|.
#[inline]
fn partition_diff_grad(p: f64, q: f64) -> (f64, f64) {
    if p <= 1e-15 {
        return (0.0, 0.0);
    }
    let qs = q.max(1e-30);
    let l = (p / qs).log2();
    if l.abs() < 1e-14 {
        return (0.0, 0.0);
    }
    let sgn = if l >= 0.0 { 1.0 } else { -1.0 };
    let dp = l.abs() + sgn * INV_LN2;
    let dq = -sgn * p * INV_LN2 / qs;
    (dp, dq)
}

#[inline]
fn bernoulli_kl(p: f64, q: f64) -> f64 {
    let mut kl = 0.0;
    if p > 1e-15 {
        kl += p * (p / q.max(1e-300)).log2();
    }
    let p0 = 1.0 - p;
    let q0 = 1.0 - q;
    if p0 > 1e-15 {
        kl += p0 * (p0 / q0.max(1e-300)).log2();
    }
    kl.max(0.0)
}

#[inline]
fn bernoulli_kl_grad(p: f64, q: f64) -> (f64, f64) {
    let pc = p.clamp(1e-15, 1.0 - 1e-15);
    let qc = q.clamp(1e-15, 1.0 - 1e-15);
    let dp = (pc / qc).log2() - ((1.0 - pc) / (1.0 - qc)).log2();
    let dq = (-(pc / qc) + (1.0 - pc) / (1.0 - qc)) * INV_LN2;
    (dp, dq)
}

// ============================================================================
// Rapports d'évaluation et gradient Danskin
// ============================================================================

#[derive(Clone, Debug)]
pub struct EvalReport {
    pub veracity: f64,
    pub gen_excess: f64,
    pub phi_s_norm: f64,
    pub gate_phi: f64,
    pub phi_2_2: f64,
    pub phi_sharp: f64,
    pub worst_transform: &'static str,
    pub r_rel: f64,
    pub j_v2: f64,
    pub max_r_fork: f64,
}

#[derive(Clone, Debug)]
pub struct DanskinGrad {
    pub d_k: Vec<Vec<f64>>,
    pub d_b: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
enum Transform {
    Id,
    Ref,
    Dep,
    Abs,
}

impl Transform {
    fn label(self) -> &'static str {
        match self {
            Transform::Id => "Id",
            Transform::Ref => "T_ref",
            Transform::Dep => "T_dep",
            Transform::Abs => "T_abs",
        }
    }
}

// ============================================================================
// Fenêtre locale et TPM binaire exacte
// ============================================================================

#[derive(Clone)]
struct Window {
    nodes: Vec<usize>,
    is_obs: Vec<bool>,
    k_s: Vec<Vec<f64>>,
    b_s: Vec<f64>,
    err_s: Vec<Vec<f64>>,
    ext_ver_err: f64,
    in_ctx_soft: Vec<f64>,
    obs_just_soft: Vec<f64>,
    obs_verified_in: Vec<f64>,
    obs_purity: Vec<f64>,
    obs_target: Vec<bool>,
    /// Indice local retiré par T_abs dans la fenêtre de base (pour rétropropager 0.5*k).
    abs_dropped_local: Option<usize>,
    /// Correspondance local_tw -> local_base.
    base_map: Vec<usize>,
}

struct Tpm {
    n: usize,
    p_on: Vec<Vec<f64>>,
    pe_unc_node: Vec<f64>,
}

impl Tpm {
    fn build(k_s: &[Vec<f64>], b_s: &[f64]) -> Self {
        let n = b_s.len();
        assert!(n <= MAX_WIN);
        let num_states = 1usize << n;
        let mut p_on = vec![vec![0.0; n]; num_states];
        let mut pe_unc_node = vec![0.0; n];

        for s in 0..num_states {
            for i in 0..n {
                let mut logit = b_s[i];
                for j in 0..n {
                    if ((s >> j) & 1) == 1 {
                        logit += k_s[i][j];
                    }
                }
                let p = sigmoid(logit / TAU);
                p_on[s][i] = p;
                pe_unc_node[i] += p;
            }
        }
        let inv = 1.0 / (num_states as f64);
        for v in &mut pe_unc_node {
            *v *= inv;
        }
        Self {
            n,
            p_on,
            pe_unc_node,
        }
    }

    #[inline]
    fn node_prob(&self, s: usize, i: usize, target_bit: usize) -> f64 {
        let p = self.p_on[s][i];
        if target_bit == 1 { p } else { 1.0 - p }
    }

    #[inline]
    fn state_prob(&self, s: usize, s_next: usize) -> f64 {
        let mut prod = 1.0;
        for i in 0..self.n {
            prod *= self.node_prob(s, i, (s_next >> i) & 1);
        }
        prod
    }
}

/// Rétropropage `d_p_on[s][i]` vers `(d_k_s, d_b_s)` via `p = sigmoid((b_i + sum_j k_ij s_j) / TAU)`.
fn backprop_tpm(tpm: &Tpm, d_p_on: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = tpm.n;
    let num_states = 1usize << n;
    let mut d_k_s = vec![vec![0.0; n]; n];
    let mut d_b_s = vec![0.0; n];

    for s in 0..num_states {
        for i in 0..n {
            let g = d_p_on[s][i];
            if g == 0.0 {
                continue;
            }
            let p = tpm.p_on[s][i];
            let d_logit = g * p * (1.0 - p) / TAU;
            d_b_s[i] += d_logit;
            for j in 0..n {
                if ((s >> j) & 1) == 1 {
                    d_k_s[i][j] += d_logit;
                }
            }
        }
    }
    (d_k_s, d_b_s)
}

// ============================================================================
// Inférence s*_H dans la TPM, G_E+ et son gradient Danskin
// ============================================================================

fn infer_latent_state(win: &Window, tpm: &Tpm) -> (usize, f64, f64) {
    let obs_indices: Vec<usize> = (0..tpm.n).filter(|&i| win.is_obs[i]).collect();
    let lat_indices: Vec<usize> = (0..tpm.n).filter(|&i| !win.is_obs[i]).collect();
    if obs_indices.is_empty() {
        return (0, 0.0, 0.0);
    }

    let mut base_obs_state = 0usize;
    let mut ctx_mass = 0.0;
    for &i in &obs_indices {
        ctx_mass += win.in_ctx_soft[i];
        if win.obs_target[i] {
            base_obs_state |= 1 << i;
        }
    }

    let mut best_state = base_obs_state;
    let mut best_self_prob = -1.0f64;
    let num_lat = 1usize << lat_indices.len();
    for h_bits in 0..num_lat {
        let mut s = base_obs_state;
        for (bp, &node_i) in lat_indices.iter().enumerate() {
            if ((h_bits >> bp) & 1) == 1 {
                s |= 1 << node_i;
            }
        }
        let sp = tpm.state_prob(s, s);
        if sp > best_self_prob {
            best_self_prob = sp;
            best_state = s;
        }
    }

    if ctx_mass < 1e-9 {
        return (best_state, 0.0, 0.0);
    }

    let mut prod = 1.0;
    for &i in &obs_indices {
        let c = win.in_ctx_soft[i];
        let j = win.obs_just_soft[i];
        let p_i = c * (j * tpm.node_prob(best_state, i, 1))
            + (1.0 - c) * tpm.node_prob(best_state, i, 0);
        prod *= p_i;
    }
    let geo = prod.powf(1.0 / (obs_indices.len() as f64));
    let g_excess = ((geo - 0.5).max(0.0) * 2.0).clamp(0.0, 1.0);
    (best_state, g_excess, geo)
}

fn backprop_g_excess(
    win: &Window,
    tpm: &Tpm,
    s_star: usize,
    geo: f64,
    d_g_excess: f64,
    d_p_on: &mut [Vec<f64>],
    d_obs_just: &mut [f64],
) {
    if d_g_excess == 0.0 || geo <= 0.5 || geo >= 1.0 {
        return;
    }
    let obs_indices: Vec<usize> = (0..tpm.n).filter(|&i| win.is_obs[i]).collect();
    let k = obs_indices.len() as f64;
    let d_geo = 2.0 * d_g_excess;
    let factor = d_geo * geo / k;

    for &i in &obs_indices {
        let c = win.in_ctx_soft[i];
        let j = win.obs_just_soft[i];
        let p1 = tpm.p_on[s_star][i];
        let p_i = c * j * p1 + (1.0 - c) * (1.0 - p1);
        if p_i > 1e-15 {
            let d_pi = factor / p_i;
            d_p_on[s_star][i] += d_pi * (c * j - (1.0 - c));
            d_obs_just[i] += d_pi * (c * p1);
        }
    }
}

// ============================================================================
// phi_s normalisé exact (D_KL directionnel) + gradient Danskin à coupure fixée
// ============================================================================

struct PhiSEnvelope {
    mask_a: usize,
    cut_type: usize,
    use_phi_e: bool,
    cap: f64,
}

fn exact_phi_s_norm_with_env(tpm: &Tpm, s_star: usize) -> (f64, Option<PhiSEnvelope>) {
    let n = tpm.n;
    if n < 2 {
        return (0.0, None);
    }
    let num_states = 1usize << n;
    let full_mask = num_states - 1;

    let mut col_star = vec![0.0; num_states];
    let mut col_sum = 0.0;
    for s_past in 0..num_states {
        let p = tpm.state_prob(s_past, s_star);
        col_star[s_past] = p;
        col_sum += p;
    }
    let pc_star: Vec<f64> = col_star
        .iter()
        .map(|&p| p / col_sum.max(1e-300))
        .collect();

    let mut p_hit_star = vec![vec![0.0; n]; num_states];
    for s in 0..num_states {
        for i in 0..n {
            p_hit_star[s][i] = tpm.node_prob(s, i, (s_star >> i) & 1);
        }
    }

    let marg_table = |src_mask: usize, i: usize| -> Vec<f64> {
        let keep_mask = full_mask ^ src_mask;
        let mut sums = vec![0.0; num_states];
        let mut counts = vec![0u32; num_states];
        for s in 0..num_states {
            let key = s & keep_mask;
            sums[key] += p_hit_star[s][i];
            counts[key] += 1;
        }
        let mut out = vec![0.0; num_states];
        for s in 0..num_states {
            let key = s & keep_mask;
            out[s] = sums[key] / (counts[key] as f64);
        }
        out
    };

    let marg_on_star = |src_mask: usize, i: usize| -> f64 {
        let keep_mask = full_mask ^ src_mask;
        let fixed_bits = s_star & keep_mask;
        let mut sum = 0.0;
        let mut cnt = 0u32;
        for s in 0..num_states {
            if (s & keep_mask) == fixed_bits {
                sum += tpm.p_on[s][i];
                cnt += 1;
            }
        }
        sum / (cnt as f64)
    };

    let mut min_phi_norm = f64::INFINITY;
    let mut best_env: Option<PhiSEnvelope> = None;

    for mask_a in (1..full_mask).step_by(2) {
        let mask_b = full_mask ^ mask_a;
        let size_a = mask_a.count_ones() as usize;
        let size_b = mask_b.count_ones() as usize;
        let cap_uni = size_a.min(size_b) as f64;
        let cap_bi = 2.0 * cap_uni;

        let mut marg_on_b = vec![0.0; n];
        let mut marg_on_a = vec![0.0; n];
        let mut marg_st_b: Vec<Option<Vec<f64>>> = vec![None; n];
        let mut marg_st_a: Vec<Option<Vec<f64>>> = vec![None; n];

        for i in 0..n {
            if ((mask_b >> i) & 1) == 1 {
                marg_on_b[i] = marg_on_star(mask_a, i);
                marg_st_b[i] = Some(marg_table(mask_a, i));
            } else {
                marg_on_a[i] = marg_on_star(mask_b, i);
                marg_st_a[i] = Some(marg_table(mask_b, i));
            }
        }

        for cut_type in 0..3 {
            let cap = if cut_type == 2 { cap_bi } else { cap_uni };

            let mut phi_e = 0.0;
            for i in 0..n {
                let in_b = ((mask_b >> i) & 1) == 1;
                let use_marg = (cut_type == 0 && in_b)
                    || (cut_type == 1 && !in_b)
                    || (cut_type == 2);
                if use_marg {
                    let q = if in_b { marg_on_b[i] } else { marg_on_a[i] };
                    phi_e += bernoulli_kl(tpm.p_on[s_star][i], q);
                }
            }

            let mut denom = 0.0;
            let mut cross = 0.0;
            for s_past in 0..num_states {
                let mut prod = 1.0;
                for i in 0..n {
                    let in_b = ((mask_b >> i) & 1) == 1;
                    let use_marg = (cut_type == 0 && in_b)
                        || (cut_type == 1 && !in_b)
                        || (cut_type == 2);
                    let p = if use_marg {
                        if in_b {
                            marg_st_b[i].as_ref().unwrap()[s_past]
                        } else {
                            marg_st_a[i].as_ref().unwrap()[s_past]
                        }
                    } else {
                        p_hit_star[s_past][i]
                    };
                    prod *= p;
                }
                denom += prod;
                let pc = pc_star[s_past];
                if pc > 1e-15 {
                    cross += pc * (pc / prod.max(1e-300)).log2();
                }
            }
            let phi_c = (cross + denom.max(1e-300).log2()).max(0.0);

            let use_phi_e = phi_e <= phi_c;
            let phi_norm = if use_phi_e { phi_e } else { phi_c } / cap;
            if phi_norm < min_phi_norm {
                min_phi_norm = phi_norm;
                best_env = Some(PhiSEnvelope {
                    mask_a,
                    cut_type,
                    use_phi_e,
                    cap,
                });
            }
        }
    }

    (min_phi_norm, best_env)
}

/// Rétropropagation exacte (Danskin) de `phi_s_norm` à coupure MIP fixée -> `d_p_on`.
fn backprop_phi_s_norm(
    tpm: &Tpm,
    s_star: usize,
    env: &PhiSEnvelope,
    d_phi_s_norm: f64,
    d_p_on: &mut [Vec<f64>],
) {
    if d_phi_s_norm == 0.0 {
        return;
    }
    let n = tpm.n;
    let num_states = 1usize << n;
    let full_mask = num_states - 1;
    let mask_a = env.mask_a;
    let mask_b = full_mask ^ mask_a;
    let cut_type = env.cut_type;

    if env.use_phi_e {
        let d_phi_e = d_phi_s_norm / env.cap;
        for i in 0..n {
            let in_b = ((mask_b >> i) & 1) == 1;
            let use_marg = (cut_type == 0 && in_b)
                || (cut_type == 1 && !in_b)
                || (cut_type == 2);
            if !use_marg {
                continue;
            }
            let src_mask = if in_b { mask_a } else { mask_b };
            let keep_mask = full_mask ^ src_mask;
            let fixed_bits = s_star & keep_mask;

            let mut sum = 0.0;
            let mut cnt = 0u32;
            for s in 0..num_states {
                if (s & keep_mask) == fixed_bits {
                    sum += tpm.p_on[s][i];
                    cnt += 1;
                }
            }
            let q = sum / (cnt as f64);
            let p = tpm.p_on[s_star][i];
            let (dp, dq) = bernoulli_kl_grad(p, q);
            d_p_on[s_star][i] += d_phi_e * dp;
            let share = d_phi_e * dq / (cnt as f64);
            for s in 0..num_states {
                if (s & keep_mask) == fixed_bits {
                    d_p_on[s][i] += share;
                }
            }
        }
        return;
    }

    // Côté Cause : D_KL(pc_star || pc_cut)
    let d_phi_c = d_phi_s_norm / env.cap;
    let mut p_hit = vec![vec![0.0; n]; num_states];
    let mut col_star = vec![0.0; num_states];
    let mut col_sum = 0.0;
    for s in 0..num_states {
        let mut prod = 1.0;
        for i in 0..n {
            let ph = tpm.node_prob(s, i, (s_star >> i) & 1);
            p_hit[s][i] = ph;
            prod *= ph;
        }
        col_star[s] = prod;
        col_sum += prod;
    }
    let pc_star: Vec<f64> = col_star
        .iter()
        .map(|&p| p / col_sum.max(1e-300))
        .collect();

    // Tables marginalisées uniquement pour les nœuds coupés
    let mut p_eff = vec![vec![0.0; n]; num_states];
    let mut node_marg_info: Vec<Option<(usize, usize)>> = vec![None; n]; // (keep_mask, cnt_per_bucket)
    for i in 0..n {
        let in_b = ((mask_b >> i) & 1) == 1;
        let use_marg = (cut_type == 0 && in_b)
            || (cut_type == 1 && !in_b)
            || (cut_type == 2);
        if use_marg {
            let src_mask = if in_b { mask_a } else { mask_b };
            let keep_mask = full_mask ^ src_mask;
            let cnt = 1usize << src_mask.count_ones();
            node_marg_info[i] = Some((keep_mask, cnt));

            let mut sums = vec![0.0; num_states];
            for s in 0..num_states {
                sums[s & keep_mask] += p_hit[s][i];
            }
            let inv_c = 1.0 / (cnt as f64);
            for s in 0..num_states {
                p_eff[s][i] = sums[s & keep_mask] * inv_c;
            }
        } else {
            for s in 0..num_states {
                p_eff[s][i] = p_hit[s][i];
            }
        }
    }

    let mut u_cut = vec![0.0; num_states];
    let mut z_cut = 0.0;
    for s in 0..num_states {
        let mut prod = 1.0;
        for i in 0..n {
            prod *= p_eff[s][i];
        }
        u_cut[s] = prod;
        z_cut += prod;
    }
    let pc_cut: Vec<f64> = u_cut.iter().map(|&u| u / z_cut.max(1e-300)).collect();

    // Jacobien exact de KL(pc_star || pc_cut)
    let mut g_pc_star = vec![0.0; num_states];
    let mut g_pc_cut = vec![0.0; num_states];
    let mut dot_star = 0.0;
    let mut dot_cut = 0.0;
    for s in 0..num_states {
        let ps = pc_star[s];
        let qc = pc_cut[s].max(1e-300);
        if ps > 1e-15 {
            g_pc_star[s] = d_phi_c * ((ps / qc).log2() + INV_LN2);
            g_pc_cut[s] = -d_phi_c * ps * INV_LN2 / qc;
        }
        dot_star += ps * g_pc_star[s];
        dot_cut += pc_cut[s] * g_pc_cut[s];
    }

    let mut d_p_hit = vec![vec![0.0; n]; num_states];
    let mut d_p_eff = vec![vec![0.0; n]; num_states];

    for s in 0..num_states {
        let d_log_col = pc_star[s] * (g_pc_star[s] - dot_star);
        let d_log_ucut = pc_cut[s] * (g_pc_cut[s] - dot_cut);
        for i in 0..n {
            if d_log_col != 0.0 {
                d_p_hit[s][i] += d_log_col / p_hit[s][i].max(1e-15);
            }
            if d_log_ucut != 0.0 {
                d_p_eff[s][i] += d_log_ucut / p_eff[s][i].max(1e-15);
            }
        }
    }

    // Rétropropage d_p_eff -> d_p_hit (moyenne sur src_mask si coupé)
    for i in 0..n {
        if let Some((keep_mask, cnt)) = node_marg_info[i] {
            let mut bucket = vec![0.0; num_states];
            for s in 0..num_states {
                bucket[s & keep_mask] += d_p_eff[s][i];
            }
            let inv_c = 1.0 / (cnt as f64);
            for s in 0..num_states {
                d_p_hit[s][i] += bucket[s & keep_mask] * inv_c;
            }
        } else {
            for s in 0..num_states {
                d_p_hit[s][i] += d_p_eff[s][i];
            }
        }
    }

    // Convertit d_p_hit -> d_p_on
    for i in 0..n {
        let sgn = if ((s_star >> i) & 1) == 1 { 1.0 } else { -1.0 };
        for s in 0..num_states {
            d_p_on[s][i] += sgn * d_p_hit[s][i];
        }
    }
}

// ============================================================================
// Phi^(2,2) exact + gradient Danskin à purviews/coupures fixés
// ============================================================================

struct Phi22Cache {
    subsets: Vec<Vec<usize>>,
    pe_node_given_m: Vec<Vec<f64>>,
    pm_given_z: Vec<Vec<Vec<f64>>>,
    /// Par mécanisme mi : (use_e, zi, z_star, cut_idx)
    choices: Vec<(bool, usize, usize, usize)>,
}

fn eval_pe_dist(
    pe_node_given_m: &[Vec<f64>],
    pe_unc_node: &[f64],
    mi_opt: Option<usize>,
    z: &[usize],
) -> Vec<f64> {
    let z_states = 1usize << z.len();
    let mut dist = vec![1.0; z_states];
    for zv in 0..z_states {
        let mut prod = 1.0;
        for (bp, &j) in z.iter().enumerate() {
            let p1 = match mi_opt {
                Some(mi) => pe_node_given_m[mi][j],
                None => pe_unc_node[j],
            };
            prod *= if ((zv >> bp) & 1) == 1 { p1 } else { 1.0 - p1 };
        }
        dist[zv] = prod;
    }
    dist
}

fn add_grad_pe_dist(
    pe_node_given_m: &[Vec<f64>],
    pe_unc_node: &[f64],
    mi_opt: Option<usize>,
    z: &[usize],
    zv: usize,
    grad_val: f64,
    d_pe_m: &mut [Vec<f64>],
    d_pe_unc: &mut [f64],
) {
    if grad_val == 0.0 {
        return;
    }
    let m_len = z.len();
    let mut terms = [0.0f64; 2];
    let mut signs = [0.0f64; 2];
    for bp in 0..m_len {
        let j = z[bp];
        let p1 = match mi_opt {
            Some(mi) => pe_node_given_m[mi][j],
            None => pe_unc_node[j],
        };
        if ((zv >> bp) & 1) == 1 {
            terms[bp] = p1;
            signs[bp] = 1.0;
        } else {
            terms[bp] = 1.0 - p1;
            signs[bp] = -1.0;
        }
    }
    for bp in 0..m_len {
        let j = z[bp];
        let other = if m_len == 1 { 1.0 } else { terms[1 - bp] };
        let g = grad_val * other * signs[bp];
        match mi_opt {
            Some(mi) => d_pe_m[mi][j] += g,
            None => d_pe_unc[j] += g,
        }
    }
}

fn eval_pc_dist(pm_given_z: &[Vec<Vec<f64>>], mech: &[usize], zi: usize) -> Vec<f64> {
    let z_states = pm_given_z[zi].len();
    if mech.is_empty() {
        return vec![1.0 / (z_states as f64); z_states];
    }
    let mut unnorm = vec![1.0; z_states];
    let mut sum = 0.0;
    for zv in 0..z_states {
        let mut prod = 1.0;
        for &i in mech {
            prod *= pm_given_z[zi][zv][i];
        }
        unnorm[zv] = prod;
        sum += prod;
    }
    let denom = sum.max(1e-30);
    for v in &mut unnorm {
        *v /= denom;
    }
    unnorm
}

fn add_grad_pc_dist(
    pm_given_z: &[Vec<Vec<f64>>],
    mech: &[usize],
    zi: usize,
    zv_target: usize,
    grad_val: f64,
    d_pm_z: &mut [Vec<Vec<f64>>],
) {
    if grad_val == 0.0 || mech.is_empty() {
        return;
    }
    let z_states = pm_given_z[zi].len();
    let mut unnorm = [0.0f64; 4];
    let mut sum = 0.0;
    for zv in 0..z_states {
        let mut prod = 1.0;
        for &i in mech {
            prod *= pm_given_z[zi][zv][i];
        }
        unnorm[zv] = prod;
        sum += prod;
    }
    let denom = sum.max(1e-30);
    let p_target = unnorm[zv_target] / denom;

    for zv in 0..z_states {
        let delta = if zv == zv_target { 1.0 } else { 0.0 };
        let d_u = grad_val * (delta - p_target) / denom;
        if mech.len() == 1 {
            d_pm_z[zi][zv][mech[0]] += d_u;
        } else {
            let a = pm_given_z[zi][zv][mech[0]];
            let b = pm_given_z[zi][zv][mech[1]];
            d_pm_z[zi][zv][mech[0]] += d_u * b;
            d_pm_z[zi][zv][mech[1]] += d_u * a;
        }
    }
}

fn exact_phi_2_2_with_cache(tpm: &Tpm, s_star: usize) -> (f64, Phi22Cache) {
    let n = tpm.n;
    let num_states = 1usize << n;

    let mut subsets: Vec<Vec<usize>> = Vec::with_capacity(n + n * (n - 1) / 2);
    for i in 0..n {
        subsets.push(vec![i]);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            subsets.push(vec![i, j]);
        }
    }
    let k_sub = subsets.len();

    let mut pe_node_given_m = vec![vec![0.0; n]; k_sub];
    for (mi, mech) in subsets.iter().enumerate() {
        let mut mask = 0usize;
        let mut target = 0usize;
        for &u in mech {
            mask |= 1 << u;
            if ((s_star >> u) & 1) == 1 {
                target |= 1 << u;
            }
        }
        let mut cnt = 0usize;
        for s in 0..num_states {
            if (s & mask) == target {
                cnt += 1;
                for j in 0..n {
                    pe_node_given_m[mi][j] += tpm.p_on[s][j];
                }
            }
        }
        let inv = 1.0 / (cnt as f64);
        for j in 0..n {
            pe_node_given_m[mi][j] *= inv;
        }
    }

    let mut pm_given_z: Vec<Vec<Vec<f64>>> = Vec::with_capacity(k_sub);
    for z in &subsets {
        let z_states = 1usize << z.len();
        let mut table = vec![vec![0.0; n]; z_states];
        let mut mask = 0usize;
        for &u in z {
            mask |= 1 << u;
        }
        for zv in 0..z_states {
            let mut target = 0usize;
            for (bp, &u) in z.iter().enumerate() {
                if ((zv >> bp) & 1) == 1 {
                    target |= 1 << u;
                }
            }
            let mut cnt = 0usize;
            for s in 0..num_states {
                if (s & mask) == target {
                    cnt += 1;
                    for i in 0..n {
                        table[zv][i] += tpm.node_prob(s, i, (s_star >> i) & 1);
                    }
                }
            }
            let inv = 1.0 / (cnt as f64);
            for i in 0..n {
                table[zv][i] *= inv;
            }
        }
        pm_given_z.push(table);
    }

    let mut total_phi_2_2 = 0.0;
    let mut choices: Vec<(bool, usize, usize, usize)> = Vec::with_capacity(k_sub);

    for (mi, mech) in subsets.iter().enumerate() {
        let mut best_phi_e = -1.0f64;
        let mut best_e_info = (0usize, 0usize, 0usize);
        let mut best_phi_c = -1.0f64;
        let mut best_c_info = (0usize, 0usize, 0usize);

        for (zi, z) in subsets.iter().enumerate() {
            let z_states = 1usize << z.len();

            // --- Effet ---
            let pe = eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(mi), z);
            let pe_u = eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, None, z);
            let mut ze_star = 0usize;
            let mut best_ii = -1.0;
            for zv in 0..z_states {
                let ii = intrinsic_info(pe[zv], pe_u[zv]);
                if ii > best_ii {
                    best_ii = ii;
                    ze_star = zv;
                }
            }
            let pe_star = pe[ze_star];
            let (phi_e_mz, cut_e) = match (mech.len(), z.len()) {
                (1, 1) => (partition_diff(pe_star, pe_u[ze_star]), 0usize),
                (1, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let vals = [
                        partition_diff(
                            pe_star,
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, None, &[z[0]])[b0]
                                * eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, None, &[z[1]])[b1],
                        ) / 2.0,
                        partition_diff(
                            pe_star,
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(mi), &[z[0]])[b0]
                                * eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, None, &[z[1]])[b1],
                        ),
                        partition_diff(
                            pe_star,
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, None, &[z[0]])[b0]
                                * eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(mi), &[z[1]])[b1],
                        ),
                    ];
                    let mut bi = 0;
                    for k in 1..3 {
                        if vals[k] < vals[bi] {
                            bi = k;
                        }
                    }
                    (vals[bi], bi)
                }
                (2, 1) => {
                    let vals = [
                        partition_diff(pe_star, pe_u[ze_star]),
                        partition_diff(
                            pe_star,
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(mech[0]), z)[ze_star],
                        ),
                        partition_diff(
                            pe_star,
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(mech[1]), z)[ze_star],
                        ),
                    ];
                    let mut bi = 0;
                    for k in 1..3 {
                        if vals[k] < vals[bi] {
                            bi = k;
                        }
                    }
                    (vals[bi], bi)
                }
                (2, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let (m0, m1, z0, z1) = (mech[0], mech[1], z[0], z[1]);
                    let cuts = [
                        (pe_u[ze_star], 2.0),
                        (
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(m0), &[z0])[b0]
                                * eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(m1), &[z1])[b1],
                            2.0,
                        ),
                        (
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(m0), &[z1])[b1]
                                * eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(m1), &[z0])[b0],
                            2.0,
                        ),
                        (
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(m0), z)[ze_star],
                            2.0,
                        ),
                        (
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(m1), z)[ze_star],
                            2.0,
                        ),
                        (
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(mi), &[z0])[b0]
                                * eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, None, &[z1])[b1],
                            1.0,
                        ),
                        (
                            eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, None, &[z0])[b0]
                                * eval_pe_dist(&pe_node_given_m, &tpm.pe_unc_node, Some(mi), &[z1])[b1],
                            1.0,
                        ),
                    ];
                    let mut bi = 0;
                    let mut bv = f64::INFINITY;
                    for (k, &(q, cap)) in cuts.iter().enumerate() {
                        let v = partition_diff(pe_star, q) / cap;
                        if v < bv {
                            bv = v;
                            bi = k;
                        }
                    }
                    (bv, bi)
                }
                _ => unreachable!(),
            };
            if phi_e_mz > best_phi_e {
                best_phi_e = phi_e_mz;
                best_e_info = (zi, ze_star, cut_e);
            }

            // --- Cause ---
            let pc = eval_pc_dist(&pm_given_z, mech, zi);
            let pc_u = 1.0 / (z_states as f64);
            let mut zc_star = 0usize;
            let mut best_ii_c = -1.0;
            for zv in 0..z_states {
                let ii = intrinsic_info(pc[zv], pc_u);
                if ii > best_ii_c {
                    best_ii_c = ii;
                    zc_star = zv;
                }
            }
            let pc_star = pc[zc_star];
            let (phi_c_mz, cut_c) = match (mech.len(), z.len()) {
                (1, 1) => (partition_diff(pc_star, pc_u), 0usize),
                (1, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let vals = [
                        partition_diff(pc_star, 0.25) / 2.0,
                        partition_diff(pc_star, eval_pc_dist(&pm_given_z, mech, z[0])[b0] * 0.5),
                        partition_diff(pc_star, 0.5 * eval_pc_dist(&pm_given_z, mech, z[1])[b1]),
                    ];
                    let mut bi = 0;
                    for k in 1..3 {
                        if vals[k] < vals[bi] {
                            bi = k;
                        }
                    }
                    (vals[bi], bi)
                }
                (2, 1) => {
                    let vals = [
                        partition_diff(pc_star, 0.5),
                        partition_diff(pc_star, eval_pc_dist(&pm_given_z, &[mech[0]], zi)[zc_star]),
                        partition_diff(pc_star, eval_pc_dist(&pm_given_z, &[mech[1]], zi)[zc_star]),
                    ];
                    let mut bi = 0;
                    for k in 1..3 {
                        if vals[k] < vals[bi] {
                            bi = k;
                        }
                    }
                    (vals[bi], bi)
                }
                (2, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let (m0, m1, z0, z1) = (&[mech[0]], &[mech[1]], z[0], z[1]);
                    let cuts = [
                        (0.25, 2.0),
                        (
                            eval_pc_dist(&pm_given_z, m0, z0)[b0]
                                * eval_pc_dist(&pm_given_z, m1, z1)[b1],
                            2.0,
                        ),
                        (
                            eval_pc_dist(&pm_given_z, m0, z1)[b1]
                                * eval_pc_dist(&pm_given_z, m1, z0)[b0],
                            2.0,
                        ),
                        (eval_pc_dist(&pm_given_z, m0, zi)[zc_star], 2.0),
                        (eval_pc_dist(&pm_given_z, m1, zi)[zc_star], 2.0),
                        (eval_pc_dist(&pm_given_z, mech, z0)[b0] * 0.5, 1.0),
                        (0.5 * eval_pc_dist(&pm_given_z, mech, z1)[b1], 1.0),
                    ];
                    let mut bi = 0;
                    let mut bv = f64::INFINITY;
                    for (k, &(q, cap)) in cuts.iter().enumerate() {
                        let v = partition_diff(pc_star, q) / cap;
                        if v < bv {
                            bv = v;
                            bi = k;
                        }
                    }
                    (bv, bi)
                }
                _ => unreachable!(),
            };
            if phi_c_mz > best_phi_c {
                best_phi_c = phi_c_mz;
                best_c_info = (zi, zc_star, cut_c);
            }
        }

        let pe_pos = best_phi_e.max(0.0);
        let pc_pos = best_phi_c.max(0.0);
        if pe_pos <= pc_pos {
            total_phi_2_2 += pe_pos;
            choices.push((true, best_e_info.0, best_e_info.1, best_e_info.2));
        } else {
            total_phi_2_2 += pc_pos;
            choices.push((false, best_c_info.0, best_c_info.1, best_c_info.2));
        }
    }

    (
        total_phi_2_2,
        Phi22Cache {
            subsets,
            pe_node_given_m,
            pm_given_z,
            choices,
        },
    )
}

/// Rétropropagation exacte (Danskin) de `Phi^(2,2)` à purviews/coupures fixés -> `d_p_on`.
fn backprop_phi_2_2(
    tpm: &Tpm,
    s_star: usize,
    cache: &Phi22Cache,
    d_phi_22: f64,
    d_p_on: &mut [Vec<f64>],
) {
    if d_phi_22 == 0.0 {
        return;
    }
    let n = tpm.n;
    let num_states = 1usize << n;
    let k_sub = cache.subsets.len();
    let mut d_pe_m = vec![vec![0.0; n]; k_sub];
    let mut d_pe_unc = vec![0.0; n];
    let mut d_pm_z: Vec<Vec<Vec<f64>>> = cache
        .subsets
        .iter()
        .map(|z| vec![vec![0.0; n]; 1usize << z.len()])
        .collect();

    for (mi, &(use_e, zi, z_star, cut_idx)) in cache.choices.iter().enumerate() {
        let mech = &cache.subsets[mi];
        let z = &cache.subsets[zi];

        if use_e {
            let p_star = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z)[z_star];
            let b0 = z_star & 1;
            let b1 = (z_star >> 1) & 1;

            // Calcule q_cut et cap pour la coupure gagnante, puis rétropropage
            match (mech.len(), z.len(), cut_idx) {
                (1, 1, _) | (2, 1, 0) | (2, 2, 0) => {
                    let cap = if z.len() == 2 { 2.0 } else { 1.0 };
                    let q = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, z)[z_star];
                    let (dp, dq) = partition_diff_grad(p_star, q);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z, z_star, d_phi_22 * dp / cap, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, z, z_star, d_phi_22 * dq / cap, &mut d_pe_m, &mut d_pe_unc);
                }
                (1, 2, 0) => {
                    let q0 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, &[z[0]])[b0];
                    let q1 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, &[z[1]])[b1];
                    let (dp, dq) = partition_diff_grad(p_star, q0 * q1);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z, z_star, d_phi_22 * dp / 2.0, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, &[z[0]], b0, d_phi_22 * dq * q1 / 2.0, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, &[z[1]], b1, d_phi_22 * dq * q0 / 2.0, &mut d_pe_m, &mut d_pe_unc);
                }
                (1, 2, 1) | (2, 2, 5) => {
                    let q0 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), &[z[0]])[b0];
                    let q1 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, &[z[1]])[b1];
                    let (dp, dq) = partition_diff_grad(p_star, q0 * q1);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z, z_star, d_phi_22 * dp, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), &[z[0]], b0, d_phi_22 * dq * q1, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, &[z[1]], b1, d_phi_22 * dq * q0, &mut d_pe_m, &mut d_pe_unc);
                }
                (1, 2, 2) | (2, 2, 6) => {
                    let q0 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, &[z[0]])[b0];
                    let q1 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), &[z[1]])[b1];
                    let (dp, dq) = partition_diff_grad(p_star, q0 * q1);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z, z_star, d_phi_22 * dp, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, None, &[z[0]], b0, d_phi_22 * dq * q1, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), &[z[1]], b1, d_phi_22 * dq * q0, &mut d_pe_m, &mut d_pe_unc);
                }
                (2, 1, 1) | (2, 1, 2) => {
                    let m_sub = mech[cut_idx - 1];
                    let q = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m_sub), z)[z_star];
                    let (dp, dq) = partition_diff_grad(p_star, q);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z, z_star, d_phi_22 * dp, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m_sub), z, z_star, d_phi_22 * dq, &mut d_pe_m, &mut d_pe_unc);
                }
                (2, 2, 1) => {
                    let (m0, m1, z0, z1) = (mech[0], mech[1], z[0], z[1]);
                    let q0 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m0), &[z0])[b0];
                    let q1 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m1), &[z1])[b1];
                    let (dp, dq) = partition_diff_grad(p_star, q0 * q1);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z, z_star, d_phi_22 * dp / 2.0, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m0), &[z0], b0, d_phi_22 * dq * q1 / 2.0, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m1), &[z1], b1, d_phi_22 * dq * q0 / 2.0, &mut d_pe_m, &mut d_pe_unc);
                }
                (2, 2, 2) => {
                    let (m0, m1, z0, z1) = (mech[0], mech[1], z[0], z[1]);
                    let q0 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m0), &[z1])[b1];
                    let q1 = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m1), &[z0])[b0];
                    let (dp, dq) = partition_diff_grad(p_star, q0 * q1);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z, z_star, d_phi_22 * dp / 2.0, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m0), &[z1], b1, d_phi_22 * dq * q1 / 2.0, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m1), &[z0], b0, d_phi_22 * dq * q0 / 2.0, &mut d_pe_m, &mut d_pe_unc);
                }
                (2, 2, 3) | (2, 2, 4) => {
                    let m_sub = mech[cut_idx - 3];
                    let q = eval_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m_sub), z)[z_star];
                    let (dp, dq) = partition_diff_grad(p_star, q);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(mi), z, z_star, d_phi_22 * dp / 2.0, &mut d_pe_m, &mut d_pe_unc);
                    add_grad_pe_dist(&cache.pe_node_given_m, &tpm.pe_unc_node, Some(m_sub), z, z_star, d_phi_22 * dq / 2.0, &mut d_pe_m, &mut d_pe_unc);
                }
                _ => {}
            }
        } else {
            // Côté Cause
            let p_star = eval_pc_dist(&cache.pm_given_z, mech, zi)[z_star];
            let b0 = z_star & 1;
            let b1 = (z_star >> 1) & 1;

            match (mech.len(), z.len(), cut_idx) {
                (1, 1, _) | (2, 1, 0) | (1, 2, 0) | (2, 2, 0) => {
                    let cap = if z.len() == 2 { 2.0 } else { 1.0 };
                    let q = 1.0 / ((1usize << z.len()) as f64);
                    let (dp, _) = partition_diff_grad(p_star, q);
                    add_grad_pc_dist(&cache.pm_given_z, mech, zi, z_star, d_phi_22 * dp / cap, &mut d_pm_z);
                }
                (1, 2, 1) | (2, 2, 5) => {
                    let q0 = eval_pc_dist(&cache.pm_given_z, mech, z[0])[b0];
                    let (dp, dq) = partition_diff_grad(p_star, q0 * 0.5);
                    add_grad_pc_dist(&cache.pm_given_z, mech, zi, z_star, d_phi_22 * dp, &mut d_pm_z);
                    add_grad_pc_dist(&cache.pm_given_z, mech, z[0], b0, d_phi_22 * dq * 0.5, &mut d_pm_z);
                }
                (1, 2, 2) | (2, 2, 6) => {
                    let q1 = eval_pc_dist(&cache.pm_given_z, mech, z[1])[b1];
                    let (dp, dq) = partition_diff_grad(p_star, 0.5 * q1);
                    add_grad_pc_dist(&cache.pm_given_z, mech, zi, z_star, d_phi_22 * dp, &mut d_pm_z);
                    add_grad_pc_dist(&cache.pm_given_z, mech, z[1], b1, d_phi_22 * dq * 0.5, &mut d_pm_z);
                }
                (2, 1, 1) | (2, 1, 2) => {
                    let m_sub = &[mech[cut_idx - 1]];
                    let q = eval_pc_dist(&cache.pm_given_z, m_sub, zi)[z_star];
                    let (dp, dq) = partition_diff_grad(p_star, q);
                    add_grad_pc_dist(&cache.pm_given_z, mech, zi, z_star, d_phi_22 * dp, &mut d_pm_z);
                    add_grad_pc_dist(&cache.pm_given_z, m_sub, zi, z_star, d_phi_22 * dq, &mut d_pm_z);
                }
                (2, 2, 1) => {
                    let (m0, m1, z0, z1) = (&[mech[0]], &[mech[1]], z[0], z[1]);
                    let q0 = eval_pc_dist(&cache.pm_given_z, m0, z0)[b0];
                    let q1 = eval_pc_dist(&cache.pm_given_z, m1, z1)[b1];
                    let (dp, dq) = partition_diff_grad(p_star, q0 * q1);
                    add_grad_pc_dist(&cache.pm_given_z, mech, zi, z_star, d_phi_22 * dp / 2.0, &mut d_pm_z);
                    add_grad_pc_dist(&cache.pm_given_z, m0, z0, b0, d_phi_22 * dq * q1 / 2.0, &mut d_pm_z);
                    add_grad_pc_dist(&cache.pm_given_z, m1, z1, b1, d_phi_22 * dq * q0 / 2.0, &mut d_pm_z);
                }
                (2, 2, 2) => {
                    let (m0, m1, z0, z1) = (&[mech[0]], &[mech[1]], z[0], z[1]);
                    let q0 = eval_pc_dist(&cache.pm_given_z, m0, z1)[b1];
                    let q1 = eval_pc_dist(&cache.pm_given_z, m1, z0)[b0];
                    let (dp, dq) = partition_diff_grad(p_star, q0 * q1);
                    add_grad_pc_dist(&cache.pm_given_z, mech, zi, z_star, d_phi_22 * dp / 2.0, &mut d_pm_z);
                    add_grad_pc_dist(&cache.pm_given_z, m0, z1, b1, d_phi_22 * dq * q1 / 2.0, &mut d_pm_z);
                    add_grad_pc_dist(&cache.pm_given_z, m1, z0, b0, d_phi_22 * dq * q0 / 2.0, &mut d_pm_z);
                }
                (2, 2, 3) | (2, 2, 4) => {
                    let m_sub = &[mech[cut_idx - 3]];
                    let q = eval_pc_dist(&cache.pm_given_z, m_sub, zi)[z_star];
                    let (dp, dq) = partition_diff_grad(p_star, q);
                    add_grad_pc_dist(&cache.pm_given_z, mech, zi, z_star, d_phi_22 * dp / 2.0, &mut d_pm_z);
                    add_grad_pc_dist(&cache.pm_given_z, m_sub, zi, z_star, d_phi_22 * dq / 2.0, &mut d_pm_z);
                }
                _ => {}
            }
        }
    }

    // Rétropropage d_pe_unc -> d_p_on
    let inv_all = 1.0 / (num_states as f64);
    for j in 0..n {
        if d_pe_unc[j] != 0.0 {
            let share = d_pe_unc[j] * inv_all;
            for s in 0..num_states {
                d_p_on[s][j] += share;
            }
        }
    }

    // Rétropropage d_pe_m -> d_p_on
    for (mi, mech) in cache.subsets.iter().enumerate() {
        if d_pe_m[mi].iter().all(|&x| x == 0.0) {
            continue;
        }
        let mut mask = 0usize;
        let mut target = 0usize;
        for &u in mech {
            mask |= 1 << u;
            if ((s_star >> u) & 1) == 1 {
                target |= 1 << u;
            }
        }
        let inv_c = 1.0 / ((1usize << (n - mech.len())) as f64);
        for s in 0..num_states {
            if (s & mask) == target {
                for j in 0..n {
                    d_p_on[s][j] += d_pe_m[mi][j] * inv_c;
                }
            }
        }
    }

    // Rétropropage d_pm_z -> d_p_on
    for (zi, z) in cache.subsets.iter().enumerate() {
        let z_states = 1usize << z.len();
        let mut mask = 0usize;
        for &u in z {
            mask |= 1 << u;
        }
        let inv_c = 1.0 / ((1usize << (n - z.len())) as f64);
        for zv in 0..z_states {
            if d_pm_z[zi][zv].iter().all(|&x| x == 0.0) {
                continue;
            }
            let mut target = 0usize;
            for (bp, &u) in z.iter().enumerate() {
                if ((zv >> bp) & 1) == 1 {
                    target |= 1 << u;
                }
            }
            for s in 0..num_states {
                if (s & mask) == target {
                    for i in 0..n {
                        let sgn = if ((s_star >> i) & 1) == 1 { 1.0 } else { -1.0 };
                        d_p_on[s][i] += sgn * d_pm_z[zi][zv][i] * inv_c;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Détecteur de fourche OU par suffisance individuelle (3e canal de résidu)
// ============================================================================

/// Calcule r_fork[m] par suffisance individuelle sur les nœuds latents V_H (0 sur V_E).
pub fn compute_node_r_fork(graph: &CausalGraph) -> Vec<f64> {
    let m = graph.nodes.len();
    let mut out = vec![0.0; m];
    for i in 0..m {
        if graph.nodes[i].is_obs {
            continue;
        }
        let suff: Vec<f64> = (0..m)
            .filter(|&p| p != i && graph.k[i][p] > 0.25)
            .map(|p| sigmoid((graph.k[i][p] + graph.b[i]) / TAU))
            .collect();
        let mut best = 0.0f64;
        for a in 0..suff.len() {
            for b in (a + 1)..suff.len() {
                best = best.max(suff[a].min(suff[b]));
            }
        }
        out[i] = best;
    }
    out
}

fn window_max_fork(win: &Window, s_star: usize) -> f64 {
    let n = win.is_obs.len();
    let mut max_fork = 0.0f64;
    for m in 0..n {
        if win.is_obs[m] {
            continue;
        }
        let active_pos: Vec<usize> = (0..n)
            .filter(|&p| p != m && ((s_star >> p) & 1) == 1 && win.k_s[m][p] > 0.0)
            .collect();
        if active_pos.len() < 2 {
            continue;
        }
        let suff: Vec<f64> = active_pos
            .iter()
            .map(|&p| sigmoid((win.k_s[m][p] + win.b_s[m]) / TAU))
            .collect();
        for a in 0..suff.len() {
            for b in (a + 1)..suff.len() {
                max_fork = max_fork.max(suff[a].min(suff[b]));
            }
        }
    }
    max_fork
}

// ============================================================================
// Construction de fenêtres, Transformations T et Évaluation + Gradient Danskin
// ============================================================================

fn build_window(
    graph: &CausalGraph,
    gr: &ContinuousGrounding,
    idxs: &[usize],
    ctx: (usize, usize),
) -> Window {
    let n = idxs.len();
    let m = graph.nodes.len();
    let mut in_win = vec![false; m];
    for &gi in idxs {
        in_win[gi] = true;
    }

    let mut k_s = vec![vec![0.0; n]; n];
    let mut b_s = vec![0.0; n];
    let mut err_s = vec![vec![0.0; n]; n];
    let mut is_obs = vec![false; n];
    let mut in_ctx_soft = vec![0.0; n];
    let mut obs_just_soft = vec![0.0; n];
    let mut obs_verified_in = vec![0.0; n];
    let mut obs_purity = vec![0.0; n];
    let mut obs_target = vec![false; n];
    let mut ext_ver_err = 0.0;

    for (li, &gi) in idxs.iter().enumerate() {
        is_obs[li] = graph.nodes[gi].is_obs;
        in_ctx_soft[li] = continuous_in_context(&gr.spans[gi], ctx);

        if is_obs[li] {
            let pos_in: f64 = idxs.iter().map(|&gj| relu(graph.k[gi][gj])).sum();
            b_s[li] = -B_OBS_COEFF * pos_in - B_OBS_BASE;

            let purity = gr.node_purity[gi];
            let verified_in: f64 = (0..m)
                .filter(|&gj| gj != gi)
                .map(|gj| {
                    relu(graph.k[gi][gj]) * gr.tau_pos[gi][gj]
                        + relu(-graph.k[gi][gj]) * gr.tau_neg[gi][gj]
                })
                .sum();
            obs_purity[li] = purity;
            obs_verified_in[li] = verified_in;
            obs_just_soft[li] = purity * f_sat(verified_in);
            obs_target[li] = (in_ctx_soft[li] * obs_just_soft[li]) > 0.5;
        } else {
            let mut ext_bias = graph.b[gi];
            for gj in 0..m {
                if !in_win[gj] {
                    ext_bias += graph.k[gi][gj] * continuous_in_context(&gr.spans[gj], ctx);
                }
            }
            b_s[li] = ext_bias;
        }

        for gj in 0..m {
            if !in_win[gj] {
                ext_ver_err += gr.edge_err[gi][gj] + gr.edge_err[gj][gi];
            }
        }

        for (lj, &gj) in idxs.iter().enumerate() {
            k_s[li][lj] = graph.k[gi][gj];
            err_s[li][lj] = gr.edge_err[gi][gj];
        }
    }

    Window {
        nodes: idxs.to_vec(),
        is_obs,
        k_s,
        b_s,
        err_s,
        ext_ver_err,
        in_ctx_soft,
        obs_just_soft,
        obs_verified_in,
        obs_purity,
        obs_target,
        abs_dropped_local: None,
        base_map: (0..n).collect(),
    }
}

fn apply_transform(win: &Window, tr: Transform) -> Window {
    let n = win.nodes.len();
    match tr {
        Transform::Id => win.clone(),
        Transform::Ref => {
            let mut out = win.clone();
            for i in 0..n {
                for j in 0..n {
                    out.k_s[i][j] *= 1.0 - EPS_REF;
                    out.err_s[i][j] *= 1.0 - EPS_REF;
                }
            }
            out.ext_ver_err *= 1.0 - EPS_REF;
            out
        }
        Transform::Dep => {
            let mut out = win.clone();
            for i in 0..n {
                if !out.is_obs[i] {
                    out.b_s[i] += if i % 2 == 0 { -DELTA_DEP } else { DELTA_DEP };
                }
            }
            out
        }
        Transform::Abs => {
            let obs_idxs: Vec<usize> = (0..n).filter(|&i| win.is_obs[i]).collect();
            if obs_idxs.len() < 3 {
                return win.clone();
            }
            let drop_i = *obs_idxs
                .iter()
                .min_by(|&&a, &&b| {
                    let deg = |u: usize| -> f64 {
                        (0..n)
                            .map(|v| {
                                (win.k_s[u][v].abs() - win.err_s[u][v]).max(0.0)
                                    + (win.k_s[v][u].abs() - win.err_s[v][u]).max(0.0)
                            })
                            .sum()
                    };
                    deg(a).partial_cmp(&deg(b)).unwrap()
                })
                .unwrap();

            let keep: Vec<usize> = (0..n).filter(|&i| i != drop_i).collect();
            let nk = keep.len();
            let mut k_s = vec![vec![0.0; nk]; nk];
            let mut err_s = vec![vec![0.0; nk]; nk];
            let mut b_s = vec![0.0; nk];
            let mut is_obs = vec![false; nk];
            let mut in_ctx_soft = vec![0.0; nk];
            let mut obs_just_soft = vec![0.0; nk];
            let mut obs_verified_in = vec![0.0; nk];
            let mut obs_purity = vec![0.0; nk];
            let mut obs_target = vec![false; nk];
            let mut nodes = vec![0usize; nk];

            for (ni, &oi) in keep.iter().enumerate() {
                nodes[ni] = win.nodes[oi];
                is_obs[ni] = win.is_obs[oi];
                in_ctx_soft[ni] = win.in_ctx_soft[oi];
                obs_just_soft[ni] = win.obs_just_soft[oi];
                obs_verified_in[ni] = win.obs_verified_in[oi];
                obs_purity[ni] = win.obs_purity[oi];
                obs_target[ni] = win.obs_target[oi];
                b_s[ni] = win.b_s[oi] + 0.5 * win.k_s[oi][drop_i];
                for (nj, &oj) in keep.iter().enumerate() {
                    k_s[ni][nj] = win.k_s[oi][oj];
                    err_s[ni][nj] = win.err_s[oi][oj];
                }
            }
            Window {
                nodes,
                is_obs,
                k_s,
                b_s,
                err_s,
                ext_ver_err: win.ext_ver_err,
                in_ctx_soft,
                obs_just_soft,
                obs_verified_in,
                obs_purity,
                obs_target,
                abs_dropped_local: Some(drop_i),
                base_map: keep,
            }
        }
    }
}

struct WinEvalFull {
    v: f64,
    g: f64,
    geo: f64,
    phi_s: f64,
    gate: f64,
    phi_22: f64,
    score: f64,
    s_star: usize,
    tpm: Tpm,
    phi_s_env: Option<PhiSEnvelope>,
    phi_22_cache: Phi22Cache,
    tw: Window,
    tr: Transform,
}

fn eval_single_window_full(win: &Window, tr: Transform) -> WinEvalFull {
    let tw = apply_transform(win, tr);
    let n = tw.nodes.len();
    let mut err_sum = tw.ext_ver_err;
    for i in 0..n {
        for j in 0..n {
            err_sum += tw.err_s[i][j];
        }
    }
    let v = (-BETA_VER * err_sum).exp();
    let tpm = Tpm::build(&tw.k_s, &tw.b_s);
    let (s_star, g, geo) = infer_latent_state(&tw, &tpm);
    let (phi_s, phi_s_env) = exact_phi_s_norm_with_env(&tpm, s_star);
    let gate = phi_gate(phi_s);
    let (phi_22, phi_22_cache) = exact_phi_2_2_with_cache(&tpm, s_star);
    let score = v * g * gate * phi_22;

    WinEvalFull {
        v,
        g,
        geo,
        phi_s,
        gate,
        phi_22,
        score,
        s_star,
        tpm,
        phi_s_env,
        phi_22_cache,
        tw,
        tr,
    }
}

fn select_windows(graph: &CausalGraph, gr: &ContinuousGrounding) -> Vec<Vec<usize>> {
    let m = graph.nodes.len();
    if m <= MAX_WIN {
        return vec![(0..m).collect()];
    }
    let mut scored: Vec<(usize, f64)> = (0..m)
        .map(|i| {
            let err: f64 = (0..m).map(|j| gr.edge_err[i][j] + gr.edge_err[j][i]).sum();
            (i, err)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut w1: Vec<usize> = scored.iter().take(MAX_WIN).map(|&(i, _)| i).collect();
    w1.sort_unstable();
    let w2: Vec<usize> = (0..MAX_WIN).collect();
    if w1 == w2 { vec![w1] } else { vec![w1, w2] }
}

/// Évalue J_v2 et calcule son gradient analytique exact de Danskin par rapport à (K, b).
pub fn evaluate_graph_with_danskin_grad(
    graph: &CausalGraph,
    ep: &Episode,
) -> (EvalReport, DanskinGrad) {
    graph.enforce_invariants();
    let m = graph.nodes.len();
    let mut d_k = vec![vec![0.0; m]; m];
    let mut d_b = vec![0.0; m];

    if m < 2 {
        return (
            EvalReport {
                veracity: 1.0,
                gen_excess: 0.0,
                phi_s_norm: 0.0,
                gate_phi: 0.0,
                phi_2_2: 0.0,
                phi_sharp: 0.0,
                worst_transform: "Id",
                r_rel: 1.0,
                j_v2: -LAMBDA_REL,
                max_r_fork: 0.0,
            },
            DanskinGrad { d_k, d_b },
        );
    }

    let gr = compute_continuous_grounding(graph, ep);
    let (r_rel, link_support) = continuous_relational_residual(graph, &gr, ep);
    let windows = select_windows(graph, &gr);
    let transforms = [Transform::Id, Transform::Ref, Transform::Dep, Transform::Abs];

    let mut sum_v = 0.0;
    let mut sum_g = 0.0;
    let mut sum_ps = 0.0;
    let mut sum_gate = 0.0;
    let mut sum_p22 = 0.0;
    let mut sum_phi_sharp = 0.0;
    let mut worst_label = "Id";
    let mut global_min_sc = f64::INFINITY;
    let mut max_fork = 0.0f64;

    // Stocke les vainqueurs (T*, fenêtre) pour appliquer dJ/d(phi_sharp) = (1 - r_rel) / N_evals
    let mut winners: Vec<(Window, (usize, usize), WinEvalFull)> = Vec::new();

    for w_idxs in &windows {
        for &ctx in &ep.contexts {
            let base_win = build_window(graph, &gr, w_idxs, ctx);
            let base_tpm = Tpm::build(&base_win.k_s, &base_win.b_s);
            let (base_s_star, _, _) = infer_latent_state(&base_win, &base_tpm);
            max_fork = max_fork.max(window_max_fork(&base_win, base_s_star));

            let mut best: Option<WinEvalFull> = None;
            for &tr in &transforms {
                let res = eval_single_window_full(&base_win, tr);
                if best.as_ref().map_or(true, |b| res.score < b.score) {
                    best = Some(res);
                }
            }
            let win_res = best.unwrap();
            if win_res.score < global_min_sc {
                global_min_sc = win_res.score;
                worst_label = win_res.tr.label();
            }
            sum_v += win_res.v;
            sum_g += win_res.g;
            sum_ps += win_res.phi_s;
            sum_gate += win_res.gate;
            sum_p22 += win_res.phi_22;
            sum_phi_sharp += win_res.score;
            winners.push((base_win, ctx, win_res));
        }
    }

    let n_evals = winners.len().max(1) as f64;
    let phi_sharp = sum_phi_sharp / n_evals;
    let j_v2 = (1.0 - r_rel) * phi_sharp - LAMBDA_REL * r_rel;

    let d_phi_sharp_each = (1.0 - r_rel) / n_evals;
    let d_r_rel = -phi_sharp - LAMBDA_REL;

    // 1) Rétropropagation Danskin à travers chaque fenêtre gagnante (T*, s*, MIP*, Z*)
    for (base_win, ctx, res) in &winners {
        if d_phi_sharp_each == 0.0 || res.score <= 1e-15 {
            continue;
        }
        let d_sc = d_phi_sharp_each;
        let d_v = d_sc * res.g * res.gate * res.phi_22;
        let d_g = d_sc * res.v * res.gate * res.phi_22;
        let d_gate = d_sc * res.v * res.g * res.phi_22;
        let d_phi_s = d_gate * KAPPA_PHI / (res.phi_s + KAPPA_PHI).powi(2);
        let d_phi_22 = d_sc * res.v * res.g * res.gate;

        let nt = res.tw.nodes.len();
        let num_states = 1usize << nt;
        let mut d_p_on = vec![vec![0.0; nt]; num_states];
        let mut d_obs_just = vec![0.0; nt];

        backprop_g_excess(
            &res.tw,
            &res.tpm,
            res.s_star,
            res.geo,
            d_g,
            &mut d_p_on,
            &mut d_obs_just,
        );
        if let Some(ref env) = res.phi_s_env {
            backprop_phi_s_norm(&res.tpm, res.s_star, env, d_phi_s, &mut d_p_on);
        }
        backprop_phi_2_2(&res.tpm, res.s_star, &res.phi_22_cache, d_phi_22, &mut d_p_on);

        let (d_k_tw, d_b_tw) = backprop_tpm(&res.tpm, &d_p_on);

        // Ramène (d_k_tw, d_b_tw) vers la fenêtre de base `base_win` (selon T*)
        let nb = base_win.nodes.len();
        let mut d_k_base = vec![vec![0.0; nb]; nb];
        let mut d_b_base = vec![0.0; nb];
        let mut d_obs_just_base = vec![0.0; nb];

        match res.tr {
            Transform::Id | Transform::Dep => {
                d_k_base = d_k_tw;
                d_b_base = d_b_tw;
                d_obs_just_base = d_obs_just;
            }
            Transform::Ref => {
                let s = 1.0 - EPS_REF;
                for i in 0..nb {
                    d_b_base[i] = d_b_tw[i];
                    d_obs_just_base[i] = d_obs_just[i];
                    for j in 0..nb {
                        d_k_base[i][j] = s * d_k_tw[i][j];
                    }
                }
            }
            Transform::Abs => {
                for (ni, &oi) in res.tw.base_map.iter().enumerate() {
                    d_b_base[oi] += d_b_tw[ni];
                    d_obs_just_base[oi] += d_obs_just[ni];
                    if let Some(drop_i) = res.tw.abs_dropped_local {
                        d_k_base[oi][drop_i] += 0.5 * d_b_tw[ni];
                    }
                    for (nj, &oj) in res.tw.base_map.iter().enumerate() {
                        d_k_base[oi][oj] += d_k_tw[ni][nj];
                    }
                }
            }
        }

        // Ramène (d_k_base, d_b_base) vers le graphe global (d_k, d_b)
        let mut in_win = vec![false; m];
        for &gi in &base_win.nodes {
            in_win[gi] = true;
        }
        for (li, &gi) in base_win.nodes.iter().enumerate() {
            if base_win.is_obs[li] {
                // Terme homéostatique : b_s[li] = -B_OBS_COEFF * sum_lj relu(k[gi][gj]) - B_OBS_BASE
                if d_b_base[li] != 0.0 {
                    for &gj in &base_win.nodes {
                        if graph.k[gi][gj] > 0.0 {
                            d_k[gi][gj] += -B_OBS_COEFF * d_b_base[li];
                        }
                    }
                }
                // Terme obs_just_soft = purity * f_sat(verified_in)
                if d_obs_just_base[li] != 0.0 && base_win.obs_verified_in[li] < 1.0 {
                    let df = 2.0 * (1.0 - base_win.obs_verified_in[li].max(0.0));
                    let c = d_obs_just_base[li] * base_win.obs_purity[li] * df;
                    for gj in 0..m {
                        if gj == gi {
                            continue;
                        }
                        let w = graph.k[gi][gj];
                        if w > 0.0 {
                            d_k[gi][gj] += c * gr.tau_pos[gi][gj];
                        } else if w < 0.0 {
                            d_k[gi][gj] -= c * gr.tau_neg[gi][gj];
                        }
                    }
                }
            } else {
                d_b[gi] += d_b_base[li];
                for gj in 0..m {
                    if !in_win[gj] {
                        d_k[gi][gj] += d_b_base[li] * continuous_in_context(&gr.spans[gj], *ctx);
                    }
                }
            }

            for (lj, &gj) in base_win.nodes.iter().enumerate() {
                d_k[gi][gj] += d_k_base[li][lj];
            }
        }

        // Terme de véracité V = exp(-BETA_VER * err_sum)
        let ref_scale = if matches!(res.tr, Transform::Ref) {
            1.0 - EPS_REF
        } else {
            1.0
        };
        let d_err_sum = d_v * (-BETA_VER * res.v) * ref_scale;
        for &gi in &res.tw.nodes {
            for &gj in &res.tw.nodes {
                let w = graph.k[gi][gj];
                if w > 0.0 {
                    d_k[gi][gj] += d_err_sum * (1.0 - gr.tau_pos[gi][gj]);
                } else if w < 0.0 {
                    d_k[gi][gj] -= d_err_sum * (1.0 - gr.tau_neg[gi][gj]);
                }
            }
        }
        // Arêtes fausses incidentes hors fenêtre (ext_ver_err)
        for &gi in &base_win.nodes {
            for gj in 0..m {
                if !in_win[gj] {
                    let w1 = graph.k[gi][gj];
                    if w1 > 0.0 {
                        d_k[gi][gj] += d_err_sum * (1.0 - gr.tau_pos[gi][gj]);
                    } else if w1 < 0.0 {
                        d_k[gi][gj] -= d_err_sum * (1.0 - gr.tau_neg[gi][gj]);
                    }
                    let w2 = graph.k[gj][gi];
                    if w2 > 0.0 {
                        d_k[gj][gi] += d_err_sum * (1.0 - gr.tau_pos[gj][gi]);
                    } else if w2 < 0.0 {
                        d_k[gj][gi] -= d_err_sum * (1.0 - gr.tau_neg[gj][gi]);
                    }
                }
            }
        }
    }

    // 2) Rétropropagation directe du résidu relationnel R_rel -> d_k
    let l_links = link_support.len();
    if l_links > 0 && d_r_rel != 0.0 {
        // R_rel = 1 - (1/L_links) * sum_p (1 - exp(-2 * s_p))
        // => d(R_rel)/d(s_p) = -(2 / L_links) * exp(-2 * s_p)
        let d_link_sup: Vec<f64> = link_support
            .iter()
            .map(|&s| d_r_rel * (-2.0 / (l_links as f64)) * (-2.0 * s).exp())
            .collect();

        // 2a) Arêtes K_EE
        for eff in 0..m {
            if !graph.nodes[eff].is_obs {
                continue;
            }
            for cause in 0..m {
                if !graph.nodes[cause].is_obs || cause == eff {
                    continue;
                }
                let w = graph.k[eff][cause];
                if w >= 0.0 && w < 1.0 {
                    let tau3 = gr.tau_pos[eff][cause].powi(3);
                    if tau3 > 0.0 {
                        let df_sat = 2.0 * (1.0 - w);
                        let mut dot = 0.0;
                        for p in 0..l_links {
                            dot += d_link_sup[p] * gr.p_end[cause][p] * gr.p_start[eff][p + 1];
                        }
                        d_k[eff][cause] += dot * df_sat * tau3;
                    }
                }
            }
        }

        // 2b) Nœuds latents composites récurrents
        for h in 0..m {
            if graph.nodes[h].is_obs || gr.rho[h] < EPS {
                continue;
            }
            let plinks = gr.spans[h].p_links();
            let dot_h: f64 = (0..l_links).map(|p| d_link_sup[p] * plinks[p]).sum();
            if dot_h == 0.0 {
                continue;
            }
            let mut w_sum = 0.0;
            let mut w_tau_sum = 0.0;
            for c in 0..m {
                if c == h {
                    continue;
                }
                let whc = relu(graph.k[h][c]);
                let wch = relu(graph.k[c][h]);
                w_sum += whc + wch;
                w_tau_sum += whc * gr.tau_pos[h][c] + wch * gr.tau_pos[c][h];
            }
            if w_sum < EPS {
                continue;
            }
            let avg_tau = w_tau_sum / (w_sum + EPS);
            let x = w_sum / 2.0;
            let f_w = f_sat(x);
            let df_w = if x > 0.0 && x < 1.0 {
                2.0 * (1.0 - x) * 0.5
            } else {
                0.0
            };
            let d_lat_ver = dot_h * gr.rho[h];
            let d_avg_tau = d_lat_ver * 3.0 * avg_tau * avg_tau * f_w;
            let d_wsum_direct = d_lat_ver * avg_tau.powi(3) * df_w;

            for c in 0..m {
                if c == h {
                    continue;
                }
                if graph.k[h][c] > 0.0 {
                    let d_av = (gr.tau_pos[h][c] - avg_tau) / (w_sum + EPS);
                    d_k[h][c] += d_avg_tau * d_av + d_wsum_direct;
                }
                if graph.k[c][h] > 0.0 {
                    let d_av = (gr.tau_pos[c][h] - avg_tau) / (w_sum + EPS);
                    d_k[c][h] += d_avg_tau * d_av + d_wsum_direct;
                }
            }
        }
    }

    let report = EvalReport {
        veracity: sum_v / n_evals,
        gen_excess: sum_g / n_evals,
        phi_s_norm: sum_ps / n_evals,
        gate_phi: sum_gate / n_evals,
        phi_2_2: sum_p22 / n_evals,
        phi_sharp,
        worst_transform: worst_label,
        r_rel,
        j_v2,
        max_r_fork: max_fork,
    };

    (report, DanskinGrad { d_k, d_b })
}

pub fn evaluate_graph(graph: &CausalGraph, ep: &Episode) -> EvalReport {
    evaluate_graph_with_danskin_grad(graph, ep).0
}

/// Baselines de contrôle (pavage trivial K=0 et bloc excitateur dense) pour les rapports.
pub fn make_pavage_baseline(graph: &CausalGraph) -> CausalGraph {
    let obs_nodes: Vec<_> = graph.nodes.iter().filter(|n| n.is_obs).cloned().collect();
    CausalGraph::new(obs_nodes)
}

pub fn make_bloc_baseline(graph: &CausalGraph) -> CausalGraph {
    let mut g = CausalGraph::new(graph.nodes.clone());
    let m = g.nodes.len();
    for i in 0..m {
        for j in 0..m {
            if i != j {
                g.k[i][j] = 1.8;
            }
        }
        if !g.nodes[i].is_obs {
            g.b[i] = -1.0;
        }
    }
    g
}

// ============================================================================
// Évaluateur exact sur fenêtre projective brute (réutilise Tpm, phi_s~, Phi2,2)
// ============================================================================

#[derive(Clone, Debug)]
pub struct RawWindow {
    pub is_obs: Vec<bool>,
    pub k_s: Vec<Vec<f64>>,
    pub b_s: Vec<f64>,
    pub tau_s: Vec<Vec<f64>>,
    pub obs_target: Vec<bool>,
    pub dep_swap_pairs: Vec<(usize, usize)>,
}

fn infer_raw_latent_state(win: &RawWindow, tpm: &Tpm) -> (usize, f64) {
    let obs_indices: Vec<usize> = (0..tpm.n).filter(|&i| win.is_obs[i]).collect();
    let lat_indices: Vec<usize> = (0..tpm.n).filter(|&i| !win.is_obs[i]).collect();
    if obs_indices.is_empty() {
        return (0, 0.0);
    }

    let mut base_obs_state = 0usize;
    for &i in &obs_indices {
        if win.obs_target[i] {
            base_obs_state |= 1 << i;
        }
    }

    let mut best_state = base_obs_state;
    let mut best_self_prob = -1.0f64;
    let num_lat = 1usize << lat_indices.len();
    for h_bits in 0..num_lat {
        let mut s = base_obs_state;
        for (bp, &node_i) in lat_indices.iter().enumerate() {
            if ((h_bits >> bp) & 1) == 1 {
                s |= 1 << node_i;
            }
        }
        let sp = tpm.state_prob(s, s);
        if sp > best_self_prob {
            best_self_prob = sp;
            best_state = s;
        }
    }

    let mut prod = 1.0;
    for &i in &obs_indices {
        let target = if win.obs_target[i] { 1 } else { 0 };
        prod *= tpm.node_prob(best_state, i, target);
    }
    let geo = prod.powf(1.0 / (obs_indices.len() as f64));
    let g_excess = ((geo - 0.5).max(0.0) * 2.0).clamp(0.0, 1.0);
    (best_state, g_excess)
}

fn apply_raw_transform(win: &RawWindow, tr: Transform) -> RawWindow {
    let n = win.is_obs.len();
    match tr {
        Transform::Id => win.clone(),
        Transform::Ref => {
            let mut out = win.clone();
            for i in 0..n {
                for j in 0..n {
                    out.k_s[i][j] *= 1.0 - EPS_REF;
                }
            }
            out
        }
        Transform::Dep => {
            let mut out = win.clone();
            for &(a, b) in &out.dep_swap_pairs {
                out.b_s.swap(a, b);
            }
            for i in 0..n {
                if !out.is_obs[i] {
                    out.b_s[i] += if i % 2 == 0 { -DELTA_DEP } else { DELTA_DEP };
                }
            }
            out
        }
        Transform::Abs => {
            let obs_idxs: Vec<usize> = (0..n).filter(|&i| win.is_obs[i]).collect();
            if obs_idxs.len() < 4 {
                return win.clone();
            }
            let drop_i = *obs_idxs
                .iter()
                .min_by(|&&a, &&b| {
                    let deg = |u: usize| -> f64 {
                        (0..n)
                            .map(|v| win.k_s[u][v].abs() + win.k_s[v][u].abs())
                            .sum()
                    };
                    deg(a).partial_cmp(&deg(b)).unwrap()
                })
                .unwrap();

            let keep: Vec<usize> = (0..n).filter(|&i| i != drop_i).collect();
            let nk = keep.len();
            let mut k_s = vec![vec![0.0; nk]; nk];
            let mut tau_s = vec![vec![1.0; nk]; nk];
            let mut b_s = vec![0.0; nk];
            let mut is_obs = vec![false; nk];
            let mut obs_target = vec![false; nk];

            for (ni, &oi) in keep.iter().enumerate() {
                is_obs[ni] = win.is_obs[oi];
                obs_target[ni] = win.obs_target[oi];
                b_s[ni] = win.b_s[oi] + 0.5 * win.k_s[oi][drop_i];
                for (nj, &oj) in keep.iter().enumerate() {
                    k_s[ni][nj] = win.k_s[oi][oj];
                    tau_s[ni][nj] = win.tau_s[oi][oj];
                }
            }
            RawWindow {
                is_obs,
                k_s,
                b_s,
                tau_s,
                obs_target,
                dep_swap_pairs: Vec::new(),
            }
        }
    }
}

/// Évalue phi_sharp exact sur une fenêtre projective brute (pire cas sur {Id, T_ref, T_dep, T_abs}).
pub fn eval_raw_window_phi_sharp(win: &RawWindow) -> (f64, f64, f64, f64, f64, &'static str) {
    let transforms = [Transform::Id, Transform::Ref, Transform::Dep, Transform::Abs];
    let mut worst_score = f64::INFINITY;
    let mut worst_metrics = (0.0, 0.0, 0.0, 0.0);
    let mut worst_tr = "Id";

    for &tr in &transforms {
        let tw = apply_raw_transform(win, tr);
        let n = tw.is_obs.len();
        let mut err_sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                err_sum += tw.k_s[i][j].abs() * (1.0 - tw.tau_s[i][j]);
            }
        }
        let veracity = (-BETA_VER * err_sum).exp();
        let tpm = Tpm::build(&tw.k_s, &tw.b_s);
        let (s_star, g_excess) = infer_raw_latent_state(&tw, &tpm);
        let (phi_s, _) = exact_phi_s_norm_with_env(&tpm, s_star);
        let gate = phi_gate(phi_s);
        let (phi_22, _) = exact_phi_2_2_with_cache(&tpm, s_star);
        let score = veracity * g_excess * gate * phi_22;

        if score < worst_score {
            worst_score = score;
            worst_metrics = (veracity, g_excess, phi_s, phi_22);
            worst_tr = tr.label();
        }
    }

    (
        worst_metrics.0,
        worst_metrics.1,
        worst_metrics.2,
        worst_metrics.3,
        worst_score,
        worst_tr,
    )
}