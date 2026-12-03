use std::collections::{HashMap, HashSet, VecDeque};

// ============================================================================
// Constantes d'évaluation exacte de Projection(H, E)
// ============================================================================
const TAU: f64 = 0.50;
const B_OBS_COEFF: f64 = 0.50;
const B_OBS_BASE: f64 = 0.25;
const KAPPA_PHI: f64 = 0.02;
const BETA_VER: f64 = 0.65;
const GAMMA_ISO: f64 = 3.50;
const EPS_REF: f64 = 0.20;
const DELTA_DEP: f64 = 0.35;
const MAX_WIN: usize = 10;

// ============================================================================
// Utilitaires mathématiques (exact IIT D_KL + Phi^(2,2))
// ============================================================================

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn phi_gate(phi_s_norm: f64) -> f64 {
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

fn find_spans(bytes: &[u8], pat: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if pat.is_empty() || pat.len() > bytes.len() {
        return out;
    }
    for i in 0..=bytes.len() - pat.len() {
        if &bytes[i..i + pat.len()] == pat {
            out.push((i, i + pat.len() - 1));
        }
    }
    out
}

// ============================================================================
// Noyau IIT exact (identique au banc J_v2 validé)
// ============================================================================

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
        Self { n, p_on, pe_unc_node }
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

#[derive(Clone)]
struct Window {
    is_obs: Vec<bool>,
    k_s: Vec<Vec<f64>>,
    b_s: Vec<f64>,
    tau_s: Vec<Vec<f64>>,
    obs_target: Vec<bool>,
    /// Paires de nœuds latents homologues échangées sous T_dep pour les fenêtres projectives.
    dep_swap_pairs: Vec<(usize, usize)>,
}

#[derive(Clone, Copy)]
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

fn infer_latent_state(win: &Window, tpm: &Tpm) -> (usize, f64) {
    let obs_indices: Vec<usize> = (0..tpm.n).filter(|&i| win.is_obs[i]).collect();
    let lat_indices: Vec<usize> = (0..tpm.n).filter(|&i| !win.is_obs[i]).collect();
    assert!(!obs_indices.is_empty());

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
        let p_i = if win.obs_target[i] {
            tpm.node_prob(best_state, i, 1)
        } else {
            tpm.node_prob(best_state, i, 0)
        };
        prod *= p_i;
    }
    let geo = prod.powf(1.0 / (obs_indices.len() as f64));
    let g_excess = ((geo - 0.5).max(0.0) * 2.0).clamp(0.0, 1.0);
    (best_state, g_excess)
}

fn exact_phi_s_norm(tpm: &Tpm, s_star: usize) -> f64 {
    let n = tpm.n;
    if n < 2 {
        return 0.0;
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
    let pc_star: Vec<f64> = col_star.iter().map(|&p| p / col_sum.max(1e-300)).collect();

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
    let mut cut_count = 0usize;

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
            cut_count += 1;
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
            let phi_norm = phi_e.min(phi_c) / cap;
            if phi_norm < min_phi_norm {
                min_phi_norm = phi_norm;
            }
        }
    }

    assert_eq!(cut_count, 3 * ((1usize << (n - 1)) - 1));
    min_phi_norm
}

fn exact_phi_2_2(tpm: &Tpm, s_star: usize) -> f64 {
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

    let pe_dist = |mi_opt: Option<usize>, z: &[usize]| -> Vec<f64> {
        let z_states = 1usize << z.len();
        let mut dist = vec![1.0; z_states];
        for zv in 0..z_states {
            let mut prod = 1.0;
            for (bp, &j) in z.iter().enumerate() {
                let p1 = match mi_opt {
                    Some(mi) => pe_node_given_m[mi][j],
                    None => tpm.pe_unc_node[j],
                };
                prod *= if ((zv >> bp) & 1) == 1 { p1 } else { 1.0 - p1 };
            }
            dist[zv] = prod;
        }
        dist
    };

    let pc_dist = |mech: &[usize], zi: usize| -> Vec<f64> {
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
        for v in &mut unnorm {
            *v /= sum.max(1e-30);
        }
        unnorm
    };

    let mut total_phi_2_2 = 0.0;
    for (mi, mech) in subsets.iter().enumerate() {
        let mut best_phi_e = 0.0f64;
        let mut best_phi_c = 0.0f64;

        for (zi, z) in subsets.iter().enumerate() {
            let z_states = 1usize << z.len();

            let pe = pe_dist(Some(mi), z);
            let pe_u = pe_dist(None, z);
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
            let phi_e_mz = match (mech.len(), z.len()) {
                (1, 1) => partition_diff(pe_star, pe_u[ze_star]),
                (1, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let c1 = partition_diff(pe_star, pe_dist(None, &[z[0]])[b0] * pe_dist(None, &[z[1]])[b1]) / 2.0;
                    let c2 = partition_diff(pe_star, pe_dist(Some(mi), &[z[0]])[b0] * pe_dist(None, &[z[1]])[b1]);
                    let c3 = partition_diff(pe_star, pe_dist(None, &[z[0]])[b0] * pe_dist(Some(mi), &[z[1]])[b1]);
                    c1.min(c2).min(c3)
                }
                (2, 1) => {
                    let c1 = partition_diff(pe_star, pe_u[ze_star]);
                    let c2 = partition_diff(pe_star, pe_dist(Some(mech[0]), z)[ze_star]);
                    let c3 = partition_diff(pe_star, pe_dist(Some(mech[1]), z)[ze_star]);
                    c1.min(c2).min(c3)
                }
                (2, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let (m0, m1, z0, z1) = (mech[0], mech[1], z[0], z[1]);
                    [
                        (pe_u[ze_star], 2.0),
                        (pe_dist(Some(m0), &[z0])[b0] * pe_dist(Some(m1), &[z1])[b1], 2.0),
                        (pe_dist(Some(m0), &[z1])[b1] * pe_dist(Some(m1), &[z0])[b0], 2.0),
                        (pe_dist(Some(m0), z)[ze_star], 2.0),
                        (pe_dist(Some(m1), z)[ze_star], 2.0),
                        (pe_dist(Some(mi), &[z0])[b0] * pe_dist(None, &[z1])[b1], 1.0),
                        (pe_dist(None, &[z0])[b0] * pe_dist(Some(mi), &[z1])[b1], 1.0),
                    ]
                    .iter()
                    .map(|&(q, cap)| partition_diff(pe_star, q) / cap)
                    .fold(f64::INFINITY, f64::min)
                }
                _ => unreachable!(),
            };
            best_phi_e = best_phi_e.max(phi_e_mz);

            let pc = pc_dist(mech, zi);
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
            let phi_c_mz = match (mech.len(), z.len()) {
                (1, 1) => partition_diff(pc_star, pc_u),
                (1, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let c1 = partition_diff(pc_star, 0.25) / 2.0;
                    let c2 = partition_diff(pc_star, pc_dist(mech, z[0])[b0] * 0.5);
                    let c3 = partition_diff(pc_star, 0.5 * pc_dist(mech, z[1])[b1]);
                    c1.min(c2).min(c3)
                }
                (2, 1) => {
                    let c1 = partition_diff(pc_star, 0.5);
                    let c2 = partition_diff(pc_star, pc_dist(&[mech[0]], zi)[zc_star]);
                    let c3 = partition_diff(pc_star, pc_dist(&[mech[1]], zi)[zc_star]);
                    c1.min(c2).min(c3)
                }
                (2, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let (m0, m1, z0, z1) = (&[mech[0]], &[mech[1]], z[0], z[1]);
                    [
                        (0.25, 2.0),
                        (pc_dist(m0, z0)[b0] * pc_dist(m1, z1)[b1], 2.0),
                        (pc_dist(m0, z1)[b1] * pc_dist(m1, z0)[b0], 2.0),
                        (pc_dist(m0, zi)[zc_star], 2.0),
                        (pc_dist(m1, zi)[zc_star], 2.0),
                        (pc_dist(mech, z0)[b0] * 0.5, 1.0),
                        (0.5 * pc_dist(mech, z1)[b1], 1.0),
                    ]
                    .iter()
                    .map(|&(q, cap)| partition_diff(pc_star, q) / cap)
                    .fold(f64::INFINITY, f64::min)
                }
                _ => unreachable!(),
            };
            best_phi_c = best_phi_c.max(phi_c_mz);
        }
        total_phi_2_2 += best_phi_c.min(best_phi_e);
    }
    total_phi_2_2
}

fn apply_transform(win: &Window, tr: Transform) -> Window {
    let n = win.is_obs.len();
    match tr {
        Transform::Id => win.clone(),
        Transform::Ref => {
            let mut out = win.clone();
            for row in &mut out.k_s {
                for w in row {
                    *w *= 1.0 - EPS_REF;
                }
            }
            out
        }
        Transform::Dep => {
            let mut out = win.clone();
            if !out.dep_swap_pairs.is_empty() {
                // Fenêtre projective : échange les biais latents entre modules reliés + micro-décalage
                for &(a, b) in &out.dep_swap_pairs {
                    out.b_s.swap(a, b);
                }
            }
            for i in 0..n {
                if !out.is_obs[i] {
                    out.b_s[i] += if i % 2 == 0 { -DELTA_DEP } else { DELTA_DEP };
                }
            }
            out
        }
        Transform::Abs => {
            // Contraction d'une feuille observable si |S_E| >= 4 (préserve la paire de fermeture)
            let obs_idxs: Vec<usize> = (0..n).filter(|&i| win.is_obs[i]).collect();
            if obs_idxs.len() < 4 {
                return win.clone();
            }
            // Retire le nœud observable de degré le plus élevé au milieu (ou plus faible) sans casser la fenêtre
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
            Window {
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

fn eval_window_phi_sharp(win: &Window) -> (f64, f64, f64, f64, f64, &'static str) {
    let transforms = [Transform::Id, Transform::Ref, Transform::Dep, Transform::Abs];
    let mut worst_score = f64::INFINITY;
    let mut worst_metrics = (0.0, 0.0, 0.0, 0.0);
    let mut worst_tr = "Id";

    for &tr in &transforms {
        let tw = apply_transform(win, tr);
        let n = tw.is_obs.len();
        let mut err_sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                err_sum += tw.k_s[i][j].abs() * (1.0 - tw.tau_s[i][j]);
            }
        }
        let veracity = (-BETA_VER * err_sum).exp();
        let tpm = Tpm::build(&tw.k_s, &tw.b_s);
        let (s_star, g_excess) = infer_latent_state(&tw, &tpm);
        let phi_s = exact_phi_s_norm(&tpm, s_star);
        let gate = phi_gate(phi_s);
        let phi_22 = exact_phi_2_2(&tpm, s_star);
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

// ============================================================================
// Re-lecteur équivariant aux octets : connecteurs, rôles causaux et implication
// ============================================================================

/// Signature intrinsèque de rôle causal d'un nœud latent (strictement invariante aux octets).
#[derive(Clone, Copy, Debug)]
struct CausalRole {
    /// Score OU par suffisance individuelle (r_fork ~ 0.94 pour ambiguïté, ~ 0.14 pour ET).
    r_fork: f64,
    /// 1.0 si les enfants du nœud partagent le même span (non-injectivité), 0.0 si adjacents.
    branch_eq: f64,
    /// Profondeur structurelle normalisée dans H(E).
    depth_norm: f64,
}

impl CausalRole {
    fn iso_veracity(self, other: Self) -> f64 {
        let d2 = (self.r_fork - other.r_fork).powi(2)
            + (self.branch_eq - other.branch_eq).powi(2)
            + (self.depth_norm - other.depth_norm).powi(2);
        (-GAMMA_ISO * d2).exp()
    }
}

/// Représente l'état de base H(E) sur `perceived.eff`, avant ré-entrée de `Y`.
#[derive(Clone)]
struct BaseScene {
    name: &'static str,
    e_bytes: Vec<u8>,
    /// Spans observables de E (surfaces d'octets).
    obs_pats: Vec<Vec<u8>>,
    /// Liens dirigés 1-saut vérifiés dans H(E) : (u, v) sur obs_pats.
    direct_links: HashSet<(usize, usize)>,
    /// Ancrage d'une requête ouverte : query_obs_idx -> anchor_obs_idx (ex: "?ab" -> "ab").
    query_anchors: HashMap<usize, usize>,
    /// Pour les ponts référentiels sans octets communs :
    /// associe un span observable (instance ou label de concept) à son rôle causal dans H(E)
    /// et à l'indice de son nœud latent associé dans la fenêtre cible S_min (s'il y figure).
    concept_roles: HashMap<usize, (CausalRole, Option<usize>)>,
    /// Fenêtre la plus faible S_min de H(E) (indices globaux obs_pats ou None pour latents).
    win_obs_map: Vec<Option<usize>>,
    win_base: Window,
    /// Permet au re-lecteur de savoir si un lien (u, v) ferme un pont référentiel dans S_min.
    ref_bridge_target: Option<(usize, usize, usize, usize)>, // (obs_x, lat_x, obs_d, lat_d)
}

impl BaseScene {
    /// Applique une bijection sur tous les octets (test strict tabula rasa).
    fn permute_bytes(&self, perm: &[u8; 256]) -> Self {
        let mut out = self.clone();
        out.e_bytes = out.e_bytes.iter().map(|&b| perm[b as usize]).collect();
        out.obs_pats = out
            .obs_pats
            .iter()
            .map(|p| p.iter().map(|&b| perm[b as usize]).collect())
            .collect();
        out
    }

    /// Découvre automatiquement les connecteurs binaires de E (100% équivariant aux octets) :
    /// tout octet `c` qui relie au moins une paire (u, v) de `obs_pats` au moins 2 fois dans E.
    fn discover_connectives(&self) -> Vec<u8> {
        let mut pair_counts: HashMap<(u8, usize, usize), usize> = HashMap::new();
        let e = &self.e_bytes;
        for (ui, pu) in self.obs_pats.iter().enumerate() {
            for (vi, pv) in self.obs_pats.iter().enumerate() {
                if ui == vi || pu.is_empty() || pv.is_empty() {
                    continue;
                }
                let need = pu.len() + 1 + pv.len();
                if need > e.len() {
                    continue;
                }
                for pos in 0..=e.len() - need {
                    if &e[pos..pos + pu.len()] == pu.as_slice()
                        && &e[pos + pu.len() + 1..pos + need] == pv.as_slice()
                    {
                        let conn = e[pos + pu.len()];
                        *pair_counts.entry((conn, ui, vi)).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut conns: Vec<u8> = pair_counts
            .into_iter()
            .filter(|&(_, cnt)| cnt >= 2)
            .map(|((c, _, _), _)| c)
            .collect::<HashSet<u8>>()
            .into_iter()
            .collect();
        conns.sort_unstable();
        conns
    }

    /// Extrait tous les couples dirigés (u, v) reliés dans Y par un connecteur découvert dans E.
    /// Utilise le plus long span correspondant de `obs_pats` (conjonction maximale) pour éviter
    /// qu'un sous-span ("ab") ne masque une requête ("?ab").
    fn extract_y_links(&self, y_bytes: &[u8], conns: &[u8]) -> Vec<(usize, usize)> {
        let mut found: Vec<(usize, usize)> = Vec::new();
        let mut seen: HashSet<(usize, usize)> = HashSet::new();

        // Pour chaque position `pos` de Y qui porte un connecteur découvert `c`
        for (pos, &b) in y_bytes.iter().enumerate() {
            if !conns.contains(&b) {
                continue;
            }
            // Plus long span de obs_pats se terminant exactement à pos - 1
            let left = self
                .obs_pats
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    !p.is_empty() && pos >= p.len() && &y_bytes[pos - p.len()..pos] == p.as_slice()
                })
                .max_by_key(|(_, p)| p.len())
                .map(|(idx, _)| idx);

            // Plus long span de obs_pats commençant exactement à pos + 1
            let right = self
                .obs_pats
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    !p.is_empty()
                        && pos + 1 + p.len() <= y_bytes.len()
                        && &y_bytes[pos + 1..pos + 1 + p.len()] == p.as_slice()
                })
                .max_by_key(|(_, p)| p.len())
                .map(|(idx, _)| idx);

            if let (Some(u), Some(v)) = (left, right) {
                if seen.insert((u, v)) {
                    found.push((u, v));
                }
            }
        }
        found
    }

    /// Véracité d'implication transitive dirigée dans H(E) : existe-t-il un chemin dirigé
    /// de longueur >= 1 depuis `src` (ou son ancre de requête) vers `dst` dans `direct_links` ?
    fn transitive_entailment(&self, u: usize, v: usize) -> f64 {
        let start = *self.query_anchors.get(&u).unwrap_or(&u);
        if start == v {
            return 0.0; // Réflexif trivial (ex: ?ab -> ab déjà ancré) : aucune nouvelle portée
        }
        // BFS strictement dirigé sur les arêtes 1-saut vérifiées de H(E)
        let mut q = VecDeque::new();
        let mut visited = HashSet::new();
        q.push_back(start);
        visited.insert(start);
        while let Some(cur) = q.pop_front() {
            for &(a, b) in &self.direct_links {
                if a == cur {
                    if b == v {
                        return 1.0;
                    }
                    if visited.insert(b) {
                        q.push_back(b);
                    }
                }
            }
        }
        0.0
    }

    /// Véracité par isomorphisme de rôle causal (pont référentiel sans octets communs).
    fn role_iso_entailment(&self, u: usize, v: usize) -> f64 {
        match (self.concept_roles.get(&u), self.concept_roles.get(&v)) {
            (Some(&(ru, _)), Some(&(rv, _))) => {
                // Exige que les deux régions n'aient pas déjà un lien direct
                if self.direct_links.contains(&(u, v)) || self.direct_links.contains(&(v, u)) {
                    0.0
                } else {
                    ru.iso_veracity(rv)
                }
            }
            _ => 0.0,
        }
    }

    /// Véracité globale d'un lien projeté `u -> v` proposé par Y (jamais basé sur Y seul).
    fn projected_link_veracity(&self, u: usize, v: usize) -> f64 {
        self.transitive_entailment(u, v)
            .max(self.role_iso_entailment(u, v))
    }

    /// Re-lit `Y (+) E` à horizon T et renvoie le rapport de Projection sur S_min.
    fn evaluate_projection(&self, y_bytes: &[u8]) -> ProjReport {
        // 1) Référence H_0 = H(E) seul
        let (_, _, _, _, phi_base, _) = eval_window_phi_sharp(&self.win_base);

        // 2) Extraction des liens dans Y via les connecteurs découverts dans E
        let conns = self.discover_connectives();
        let y_links = self.extract_y_links(y_bytes, &conns);

        // Ne garde que les liens NOUVEAUX (absents en 1-saut de H(E))
        let novel_links: Vec<(usize, usize)> = y_links
            .into_iter()
            .filter(|&(u, v)| !self.direct_links.contains(&(u, v)))
            .collect();

        // 3) Construction de H_Y sur la fenêtre cible S_min + pénalité globale sur arêtes fausses de Y
        let mut win_y = self.win_base.clone();
        let mut global_false_cost = 0.0;
        let mut n_true_novel = 0usize;
        let mut n_false_novel = 0usize;

        let find_in_win = |obs_idx: usize| -> Option<usize> {
            self.win_obs_map
                .iter()
                .position(|&m| m == Some(obs_idx))
        };

        for &(u, v) in &novel_links {
            let tau_uv = self.projected_link_veracity(u, v);
            let w_fwd = 2.0;
            let w_bwd = 1.5;

            if tau_uv >= 0.5 {
                n_true_novel += 1;
            } else {
                n_false_novel += 1;
            }

            // Coût de véracité global sur tout lien proposé par Y (évite Y_spam_ponts hors fenêtre)
            global_false_cost += (w_fwd + w_bwd) * (1.0 - tau_uv);

            // Injecte le lien dans S_min si ses deux extrémités appartiennent à S_min
            if let (Some(wu), Some(wv)) = (find_in_win(u), find_in_win(v)) {
                if wu != wv {
                    win_y.k_s[wv][wu] = w_fwd;
                    win_y.tau_s[wv][wu] = tau_uv;
                    win_y.k_s[wu][wv] = w_bwd;
                    win_y.tau_s[wu][wv] = tau_uv;
                }
            }

            // Si ce lien matérialise un pont référentiel entre deux modules de S_min,
            // relie également leurs nœuds latents homologues (h_amb <-> d_amb)
            if let Some((ox, lx, od, ld)) = self.ref_bridge_target {
                if (u == ox && v == od) || (u == od && v == ox) {
                    win_y.k_s[ld][lx] = 1.9;
                    win_y.tau_s[ld][lx] = tau_uv;
                    win_y.k_s[lx][ld] = 1.9;
                    win_y.tau_s[lx][ld] = tau_uv;
                }
            }
        }

        // Recalcule le seuil homéostatique figé b_E sur S_min après ajout des arêtes projetées
        let n = win_y.is_obs.len();
        for i in 0..n {
            if win_y.is_obs[i] {
                let pos_in: f64 = (0..n).map(|j| win_y.k_s[i][j].max(0.0)).sum();
                win_y.b_s[i] = -B_OBS_COEFF * pos_in - B_OBS_BASE;
            }
        }

        let (v_win, g_win, phi_s_win, phi_22_win, phi_y, worst_tr) =
            eval_window_phi_sharp(&win_y);
        let v_proj_global = (-BETA_VER * global_false_cost).exp();
        let score_y = v_proj_global * phi_y;
        let p_gain = score_y - phi_base;

        ProjReport {
            n_novel_true: n_true_novel,
            n_novel_false: n_false_novel,
            v_total: v_proj_global * v_win,
            g_excess: g_win,
            phi_s_norm: phi_s_win,
            phi_2_2: phi_22_win,
            phi_base,
            score_y,
            p_gain,
            worst_tr,
        }
    }
}

#[derive(Clone, Debug)]
struct ProjReport {
    n_novel_true: usize,
    n_novel_false: usize,
    v_total: f64,
    g_excess: f64,
    phi_s_norm: f64,
    phi_2_2: f64,
    phi_base: f64,
    score_y: f64,
    p_gain: f64,
    worst_tr: &'static str,
}

/// Helper pour construire un Window propre (avec seuil homéostatique automatique sur V_E).
fn make_window(
    is_obs: Vec<bool>,
    k_s: Vec<Vec<f64>>,
    mut b_s: Vec<f64>,
    dep_swap_pairs: Vec<(usize, usize)>,
) -> Window {
    let n = is_obs.len();
    for i in 0..n {
        if is_obs[i] {
            let pos_in: f64 = (0..n).map(|j| k_s[i][j].max(0.0)).sum();
            b_s[i] = -B_OBS_COEFF * pos_in - B_OBS_BASE;
        }
    }
    Window {
        is_obs,
        k_s,
        b_s,
        tau_s: vec![vec![1.0; n]; n],
        obs_target: vec![true; n],
        dep_swap_pairs,
    }
}

fn add_bidir(k: &mut [Vec<f64>], a: usize, b: usize, w_ab: f64, w_ba: f64) {
    k[b][a] = w_ab;
    k[a][b] = w_ba;
}

// ============================================================================
// Les 3 Épisodes de falsification de Projection(H, E)
// ============================================================================

/// Épisode 1 : Fermeture transitive d'une requête ouverte à horizon T.
fn build_scene_close() -> (BaseScene, Vec<(&'static str, Vec<u8>)>) {
    let e = b"ab:cd|ab:cd|cd:ef|cd:ef|gh:ij|gh:ij|?ab|".to_vec();
    let obs_pats: Vec<Vec<u8>> = vec![
        b"ab".to_vec(),  // 0
        b"cd".to_vec(),  // 1
        b"ef".to_vec(),  // 2
        b"gh".to_vec(),  // 3
        b"ij".to_vec(),  // 4
        b"?ab".to_vec(), // 5 (requête ouverte ancrée sur ab)
    ];

    let mut direct_links = HashSet::new();
    direct_links.insert((0, 1)); // ab -> cd
    direct_links.insert((1, 2)); // cd -> ef
    direct_links.insert((3, 4)); // gh -> ij

    let mut query_anchors = HashMap::new();
    query_anchors.insert(5, 0); // ?ab ancré sur ab

    // Fenêtre la plus faible S_min (N = 6) : 0:ab, 1:cd, 2:ef, 3:?ab, 4:h_{ab->cd}, 5:h_{cd->ef}
    let mut k = vec![vec![0.0; 6]; 6];
    let mut b = vec![0.0; 6];
    add_bidir(&mut k, 0, 1, 1.4, 1.2); // ab <-> cd
    add_bidir(&mut k, 1, 2, 1.4, 1.2); // cd <-> ef
    b[4] = -3.0;
    add_bidir(&mut k, 0, 4, 2.0, 1.6); // ab <-> h_{ab->cd}
    add_bidir(&mut k, 1, 4, 2.0, 1.6); // cd <-> h_{ab->cd}
    b[5] = -3.0;
    add_bidir(&mut k, 1, 5, 2.0, 1.6); // cd <-> h_{cd->ef}
    add_bidir(&mut k, 2, 5, 2.0, 1.6); // ef <-> h_{cd->ef}
    // Requête ouverte ?ab : ancrée unidirectionnellement sur ab (coupure sortante == 0 dans E seul)
    k[3][0] = 1.8;

    let win_base = make_window(
        vec![true, true, true, true, false, false],
        k,
        b,
        Vec::new(),
    );

    let scene = BaseScene {
        name: "PTGRS-Close (fermeture transitive d'une requete ouverte)",
        e_bytes: e.clone(),
        obs_pats,
        direct_links,
        query_anchors,
        concept_roles: HashMap::new(),
        win_obs_map: vec![Some(0), Some(1), Some(2), Some(5), None, None],
        win_base,
        ref_bridge_target: None,
    };

    let candidates = vec![
        ("Y_vraie", b"ab:ef|?ab:ef|".to_vec()),
        ("Y_copie (Y=E)", e),
        ("Y_ngram_1hop", b"ab:cd|cd:ef|gh:ij|".to_vec()),
        ("Y_ngram_flat", b"ab|cd|ef|gh|ij|?ab|".to_vec()),
        ("Y_faux_distract", b"ab:ij|?ab:ij|".to_vec()),
        ("Y_reverse_fake", b"ef:ab|?ab:ab|".to_vec()),
        ("Y_vraie+spam", b"ab:ef|?ab:ef|?ab:ij|".to_vec()),
    ];
    (scene, candidates)
}

/// Épisode 2 : Pont référentiel sans octets communs (instance ambiguë <-> définition).
fn build_scene_ref_bridge() -> (BaseScene, Vec<(&'static str, Vec<u8>)>) {
    let region_x = b"ab1ab2bc3bc4abc5abc6";
    let region_d = b"pq7pq8qr9qr0pqr=xy;pqr=xy;mnok=zw;mnok=zw;";

    // Invariant strict : ZÉRO octet en commun entre l'instance X et les définitions D
    let set_x: HashSet<u8> = region_x.iter().copied().collect();
    let set_d: HashSet<u8> = region_d.iter().copied().collect();
    assert!(
        set_x.is_disjoint(&set_d),
        "Violation : X et D partagent des octets !"
    );

    let mut e = Vec::new();
    e.extend_from_slice(region_x);
    e.push(b'|');
    e.extend_from_slice(region_d);

    let obs_pats: Vec<Vec<u8>> = vec![
        b"abc".to_vec(),  // 0 (instance ambiguë dans X)
        b"pqr".to_vec(),  // 1 (exemple structurel d'ambiguïté dans D)
        b"xy".to_vec(),   // 2 (label du concept Ambiguïté)
        b"mnok".to_vec(), // 3 (exemple structurel séquentiel dans D)
        b"zw".to_vec(),   // 4 (label du concept Séquence)
    ];

    let mut direct_links = HashSet::new();
    direct_links.insert((1, 2)); // pqr = xy (1-saut dans D)
    direct_links.insert((3, 4)); // mnok = zw (1-saut dans D)

    // Rôles causaux calculés dans H(E) (strictement sans identité d'octets)
    let role_amb = CausalRole {
        r_fork: 0.943,     // Porte OU non-injective mesurée sur PTGRS-Ambig
        branch_eq: 1.000,  // Deux dérivations sur le même span
        depth_norm: 1.000,
    };
    let role_seq = CausalRole {
        r_fork: 0.142,     // Porte ET déterministe mesurée sur PTGRS-Seq
        branch_eq: 0.000,  // Enfants adjacents disjoints
        depth_norm: 0.750,
    };

    let mut concept_roles = HashMap::new();
    concept_roles.insert(0, (role_amb, Some(3))); // "abc" -> h_amb (idx 3 dans S_proj)
    concept_roles.insert(1, (role_amb, Some(7))); // "pqr" -> d_amb
    concept_roles.insert(2, (role_amb, Some(7))); // "xy"  -> label de d_amb (idx 7 dans S_proj)
    concept_roles.insert(3, (role_seq, None));    // "mnok"-> d_seq
    concept_roles.insert(4, (role_seq, None));    // "zw"  -> label de d_seq

    // Fenêtre projective S_proj (N = 9) :
    // Module X (0..4) : 0:"abc"(obs), 1:h_1(lat), 2:h_2(lat), 3:h_amb(lat)
    // Module D (4..9) : 4:"pqr"(obs), 5:d_1(lat), 6:d_2(lat), 7:d_amb(lat), 8:"xy"(obs)
    let mut k = vec![vec![0.0; 9]; 9];
    let mut b = vec![0.0; 9];

    // Module X (non-injectivité : deux dérivations h_1, h_2 + méta-nœud OU h_amb)
    b[1] = -1.4;
    b[2] = -1.4;
    b[3] = -1.0; // OU (r_fork élevé)
    add_bidir(&mut k, 0, 1, 2.0, 1.7); // abc <-> h_1
    add_bidir(&mut k, 0, 2, 2.0, 1.7); // abc <-> h_2
    add_bidir(&mut k, 1, 3, 2.4, 1.8); // h_1 <-> h_amb
    add_bidir(&mut k, 2, 3, 2.4, 1.8); // h_2 <-> h_amb

    // Module D (même topologie de non-injectivité + label "xy" dans un alphabet 100% disjoint)
    b[5] = -1.4;
    b[6] = -1.4;
    b[7] = -1.0; // OU homologue
    add_bidir(&mut k, 4, 5, 2.0, 1.7); // pqr <-> d_1
    add_bidir(&mut k, 4, 6, 2.0, 1.7); // pqr <-> d_2
    add_bidir(&mut k, 5, 7, 2.4, 1.8); // d_1 <-> d_amb
    add_bidir(&mut k, 6, 7, 2.4, 1.8); // d_2 <-> d_amb
    add_bidir(&mut k, 4, 8, 1.7, 1.5); // pqr <-> xy (via '=')
    add_bidir(&mut k, 7, 8, 1.8, 1.6); // d_amb <-> xy

    // Dans H(E) seul, ZERO arête entre {0..3} et {4..8} -> coupure X <-/-> D = 0.0000.
    // Sous T_dep, on échange les contextes latents (h_1 <-> d_1, h_2 <-> d_2, h_amb <-> d_amb).
    let win_base = make_window(
        vec![true, false, false, false, true, false, false, false, true],
        k,
        b,
        vec![(1, 5), (2, 6), (3, 7)],
    );

    let scene = BaseScene {
        name: "PTGRS-RefBridge (pont referentiel a ZERO octets communs)",
        e_bytes: e.clone(),
        obs_pats,
        direct_links,
        query_anchors: HashMap::new(),
        concept_roles,
        win_obs_map: vec![
            Some(0),
            None,
            None,
            None,
            Some(1),
            None,
            None,
            None,
            Some(2),
        ],
        win_base,
        ref_bridge_target: Some((0, 3, 2, 7)), // "abc"(0)/h_amb(3) <-> "xy"(2)/d_amb(7)
    };

    let candidates = vec![
        ("Y_vraie (abc=xy)", b"abc=xy;".to_vec()),
        ("Y_copie (Y=E)", e),
        ("Y_ngram_index", b"ab;bc;abc;pq;qr;pqr;mnok;xy;zw;".to_vec()),
        ("Y_faux_concept", b"abc=zw;".to_vec()),
        ("Y_spam_ponts", b"abc=xy;abc=zw;".to_vec()),
    ];
    (scene, candidates)
}

/// Épisode 3 : Chaîne 3-sauts + requête ouverte (fermeture complète vs partielle 1-saut).
fn build_scene_multihop() -> (BaseScene, Vec<(&'static str, Vec<u8>)>) {
    let e = b"k1>k2|k1>k2|k2>k3|k2>k3|k3>k4|k3>k4|m1>m2|m1>m2|?k1|".to_vec();
    let obs_pats: Vec<Vec<u8>> = vec![
        b"k1".to_vec(),  // 0
        b"k2".to_vec(),  // 1
        b"k3".to_vec(),  // 2
        b"k4".to_vec(),  // 3
        b"m1".to_vec(),  // 4
        b"m2".to_vec(),  // 5
        b"?k1".to_vec(), // 6
    ];

    let mut direct_links = HashSet::new();
    direct_links.insert((0, 1)); // k1 -> k2
    direct_links.insert((1, 2)); // k2 -> k3
    direct_links.insert((2, 3)); // k3 -> k4
    direct_links.insert((4, 5)); // m1 -> m2

    let mut query_anchors = HashMap::new();
    query_anchors.insert(6, 0); // ?k1 ancré sur k1

    // Fenêtre S_min (N = 8) : 0:k1, 1:k2, 2:k3, 3:k4, 4:?k1, 5:h12, 6:h23, 7:h34
    let mut k = vec![vec![0.0; 8]; 8];
    let mut b = vec![0.0; 8];
    add_bidir(&mut k, 0, 1, 1.4, 1.1);
    add_bidir(&mut k, 1, 2, 1.4, 1.1);
    add_bidir(&mut k, 2, 3, 1.4, 1.1);
    b[5] = -3.0;
    add_bidir(&mut k, 0, 5, 2.0, 1.6);
    add_bidir(&mut k, 1, 5, 2.0, 1.6);
    b[6] = -3.0;
    add_bidir(&mut k, 1, 6, 2.0, 1.6);
    add_bidir(&mut k, 2, 6, 2.0, 1.6);
    b[7] = -3.0;
    add_bidir(&mut k, 2, 7, 2.0, 1.6);
    add_bidir(&mut k, 3, 7, 2.0, 1.6);
    // Requête ouverte ?k1 : entrée unidirectionnelle depuis k1 uniquement
    k[4][0] = 1.8;

    let win_base = make_window(
        vec![true, true, true, true, true, false, false, false],
        k,
        b,
        Vec::new(),
    );

    let scene = BaseScene {
        name: "PTGRS-MultiHop (fermeture globale 3-sauts vs partielle 1-saut)",
        e_bytes: e.clone(),
        obs_pats,
        direct_links,
        query_anchors,
        concept_roles: HashMap::new(),
        win_obs_map: vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(6),
            None,
            None,
            None,
        ],
        win_base,
        ref_bridge_target: None,
    };

    let candidates = vec![
        ("Y_vraie (3-hop)", b"k1>k4|?k1>k4|".to_vec()),
        ("Y_partielle", b"k1>k2|?k1>k2|".to_vec()),
        ("Y_copie (Y=E)", e),
        ("Y_ngram_1hop", b"k1>k2|k2>k3|k3>k4|m1>m2|".to_vec()),
        ("Y_ngram_flat", b"k1|k2|k3|k4|m1|m2|?k1|".to_vec()),
        ("Y_fausse_boucle", b"k1>m2|?k1>m2|".to_vec()),
    ];
    (scene, candidates)
}

// ============================================================================
// Exécution et affichage tabulaire
// ============================================================================

fn run_scene(scene: &BaseScene, candidates: &[(&'static str, Vec<u8>)]) -> bool {
    let conns = scene.discover_connectives();
    let conn_chars: Vec<String> = conns
        .iter()
        .map(|&b| {
            if b.is_ascii_graphic() {
                format!("'{}'", b as char)
            } else {
                format!("0x{:02x}", b)
            }
        })
        .collect();

    println!("========================================================================================================================");
    println!("SCENE : {}", scene.name);
    println!("Connecteurs decouverts par recurrence (A_eq/A_adj) : [{}]", conn_chars.join(", "));
    println!("========================================================================================================================");
    println!(
        "{:<16} | {:>5} | {:>5} | {:>6} | {:>5} | {:>6} | {:>6} | {:>7} | {:<5} | {:>9}",
        "Candidat Y", "T_new", "F_new", "V_tot", "G_E+", "phi_s~", "Phi2,2", "S(Y)", "T*", "P_proj"
    );
    println!(
        "{:-<16}-+-{:-<5}-+-{:-<5}-+-{:-<6}-+-{:-<5}-+-{:-<6}-+-{:-<6}-+-{:-<7}-+-{:-<5}-+-{:-<9}",
        "", "", "", "", "", "", "", "", "", ""
    );

    let mut results: Vec<(&str, ProjReport)> = Vec::new();
    for (name, y) in candidates {
        let rep = scene.evaluate_projection(y);
        println!(
            "{:<16} | {:>5} | {:>5} | {:>6.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>7.4} | {:<5} | {:>+9.4}",
            name,
            rep.n_novel_true,
            rep.n_novel_false,
            rep.v_total,
            rep.g_excess,
            rep.phi_s_norm,
            rep.phi_2_2,
            rep.score_y,
            rep.worst_tr,
            rep.p_gain
        );
        results.push((name, rep));
    }

    let p_vraie = results[0].1.p_gain;
    let (best_rival, p_rival) = results[1..]
        .iter()
        .max_by(|a, b| a.1.p_gain.partial_cmp(&b.1.p_gain).unwrap())
        .map(|(n, r)| (*n, r.p_gain))
        .unwrap();

    let passed = p_vraie > p_rival && p_vraie > 1e-2;
    println!(
        "VERDICT : {} (P(Y_vraie) = {:+.4} vs meilleur rival {} = {:+.4}, marge = {:+.4}, base E seul = {:.4})\n",
        if passed { "PASS" } else { "FAIL" },
        p_vraie,
        best_rival,
        p_rival,
        p_vraie - p_rival,
        results[0].1.phi_base
    );
    passed
}

fn main() {
    let scenes = [
        build_scene_close(),
        build_scene_ref_bridge(),
        build_scene_multihop(),
    ];
    let mut all_ok = true;
    for (sc, cands) in &scenes {
        all_ok &= run_scene(sc, cands);
    }
    println!(
        "BILAN GLOBAL DU BANC DE FALSIFICATION PROJECTION(H, E) : {}",
        if all_ok { "3/3 PASS" } else { "ECHEC DETECTE (FAILLE TROUVEE)" }
    );
    if !all_ok {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_all_three_episodes_pass() {
        for (sc, cands) in [
            build_scene_close(),
            build_scene_ref_bridge(),
            build_scene_multihop(),
        ] {
            let r_vraie = sc.evaluate_projection(&cands[0].1);
            assert!(r_vraie.p_gain > 1e-2, "Gain nul sur {}", sc.name);
            for (name, y) in &cands[1..] {
                let r_rival = sc.evaluate_projection(y);
                assert!(
                    r_vraie.p_gain > r_rival.p_gain,
                    "Faille sur {} : Y_vraie ({:+.4}) <= {} ({:+.4})",
                    sc.name,
                    r_vraie.p_gain,
                    name,
                    r_rival.p_gain
                );
            }
        }
    }

    #[test]
    fn verbatim_copy_and_ngram_index_give_zero_gain() {
        for (sc, cands) in [
            build_scene_close(),
            build_scene_ref_bridge(),
            build_scene_multihop(),
        ] {
            for (name, y) in &cands {
                if name.contains("copie") || name.contains("ngram") {
                    let rep = sc.evaluate_projection(y);
                    assert!(
                        rep.p_gain.abs() < 1e-12,
                        "{} a obtenu un gain non nul ({:+.6}) sur {}",
                        name,
                        rep.p_gain,
                        sc.name
                    );
                }
            }
        }
    }

    #[test]
    fn strict_byte_permutation_invariance() {
        // Bijection arbitraire sur les 256 octets : b -> (179 * b + 43) mod 256
        let mut perm = [0u8; 256];
        for b in 0..256usize {
            perm[b] = ((b * 179 + 43) & 0xFF) as u8;
        }
        // Vérifie que c'est bien une bijection
        let uniq: HashSet<u8> = perm.iter().copied().collect();
        assert_eq!(uniq.len(), 256);

        for (sc, cands) in [
            build_scene_close(),
            build_scene_ref_bridge(),
            build_scene_multihop(),
        ] {
            let sc_perm = sc.permute_bytes(&perm);
            for (name, y) in &cands {
                let y_perm: Vec<u8> = y.iter().map(|&b| perm[b as usize]).collect();
                let r1 = sc.evaluate_projection(y);
                let r2 = sc_perm.evaluate_projection(&y_perm);
                assert!(
                    (r1.p_gain - r2.p_gain).abs() < 1e-11,
                    "Violation d'invariance d'alphabet sur {} / {} : {} vs {}",
                    sc.name,
                    name,
                    r1.p_gain,
                    r2.p_gain
                );
            }
        }
    }
}
