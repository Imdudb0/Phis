use crate::grounding::{
    compute_continuous_grounding, compute_node_residuals, continuous_relational_residual,
    cosine_vec, f_sat, init_tabula_rasa_graph, relu, sigmoid, CausalGraph, ContinuousGrounding,
    SpanMatrix, EPS,
};
use crate::iit::compute_node_r_fork;
use crate::ptgrs::{Episode, Rng};

// ============================================================================
// Cellule connexionniste équivariante partagée F_Theta (26 paramètres scalaires)
// Strictement tabula rasa : zéro table d'octets, invariant aux 256! bijections
// ============================================================================

pub const NUM_PARAMS: usize = 26;
pub const K_MAX: f64 = 3.2;
pub const B_MAX: f64 = 6.0;

// Indices des 26 paramètres de Theta
pub const W_ADJ_FWD: usize = 0;
pub const W_ADJ_BWD: usize = 1;
pub const W_REC_BU: usize = 2;
pub const W_REC_TD: usize = 3;
pub const W_VER_BU: usize = 4;
pub const W_VER_TD: usize = 5;
pub const W_REV_K: usize = 6;
pub const W_MISS_MOD: usize = 7;
pub const W_INH_CTX: usize = 8;
pub const W_INH_CLONE: usize = 9;
pub const W_DECAY: usize = 10;
pub const W_ERR_PRUNE: usize = 11;
pub const W_U_PRUNE: usize = 12;
pub const W_CONT_PRUNE: usize = 13;
pub const W_FORK_PRUNE: usize = 14;
pub const W_STEP_K: usize = 15;
pub const W_U_DECAY: usize = 16;
pub const W_U_RATE: usize = 17;
pub const B_BASE: usize = 18;
pub const B_DEG_IN: usize = 19;
pub const B_EQ_SHIFT: usize = 20;
pub const B_CTX_SHIFT: usize = 21;
pub const B_FORK_SHIFT: usize = 22;
pub const B_MISS_SHIFT: usize = 23;
pub const B_RHO_SHIFT: usize = 24;
pub const B_RATE: usize = 25;

pub const PARAM_NAMES: [&str; NUM_PARAMS] = [
    "w_adj_fwd",
    "w_adj_bwd",
    "w_rec_bu",
    "w_rec_td",
    "w_ver_bu",
    "w_ver_td",
    "w_rev_k",
    "w_miss_mod",
    "w_inh_ctx",
    "w_inh_clone",
    "w_decay",
    "w_err_prune",
    "w_u_prune",
    "w_cont_prune",
    "w_fork_prune",
    "w_step_k",
    "w_u_decay",
    "w_u_rate",
    "b_base",
    "b_deg_in",
    "b_eq_shift",
    "b_ctx_shift",
    "b_fork_shift",
    "b_miss_shift",
    "b_rho_shift",
    "b_rate",
];

#[inline]
pub fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[derive(Clone, Debug)]
pub struct ResearcherParams {
    pub w: [f64; NUM_PARAMS],
}

impl ResearcherParams {
    /// Initialisation faible et neutre (strictement tabula rasa, non calibrée sur les épisodes tests) :
    /// laisse le BPTT + Danskin apprendre les vrais poids asymétriques, l'élagage et les biais.
    pub fn init_weak(rng: &mut Rng) -> Self {
        let mut w = [0.0; NUM_PARAMS];
        w[W_ADJ_FWD] = 0.65;
        w[W_ADJ_BWD] = 0.65;
        w[W_REC_BU] = 1.05;
        w[W_REC_TD] = 1.05;
        w[W_VER_BU] = 0.70;
        w[W_VER_TD] = 0.70;
        w[W_REV_K] = 0.10;
        w[W_MISS_MOD] = 0.25;
        w[W_INH_CTX] = 0.30;
        w[W_INH_CLONE] = 0.30;
        w[W_DECAY] = -0.60;     // softplus ~ 0.44
        w[W_ERR_PRUNE] = 0.80;
        w[W_U_PRUNE] = 0.40;
        w[W_CONT_PRUNE] = 0.20;
        w[W_FORK_PRUNE] = 0.00;
        w[W_STEP_K] = 0.00;     // dt = 0.325
        w[W_U_DECAY] = -1.00;   // u_decay ~ 0.27
        w[W_U_RATE] = 0.00;     // u_rate ~ 0.69
        w[B_BASE] = -1.00;
        w[B_DEG_IN] = -0.45;
        w[B_EQ_SHIFT] = 0.40;
        w[B_CTX_SHIFT] = 0.20;
        w[B_FORK_SHIFT] = 0.00;
        w[B_MISS_SHIFT] = 0.00;
        w[B_RHO_SHIFT] = -0.10;
        w[B_RATE] = 0.00;

        // Petite perturbation aléatoire pour prouver que la convergence ne dépend pas d'un point magique
        for v in &mut w {
            *v += 0.04 * rng.normal();
        }
        Self { w }
    }
}

#[derive(Clone, Debug)]
pub struct ResearcherState {
    pub graph: CausalGraph,
    /// Fatigue / tension de réfutation par arête dirigée u[eff][cause] >= 0.
    pub u: Vec<Vec<f64>>,
}

/// Initialise le chercheur en tabula rasa pur depuis A_eq(E) :
/// sélectionne les classes d'octets récurrentes (freq >= 2, max 6) + slots latents (total <= 10).
pub fn init_researcher_state(ep: &Episode) -> ResearcherState {
    let mut counts = [0usize; 256];
    for &b in &ep.bytes {
        counts[b as usize] += 1;
    }
    let recurrent_bytes = counts.iter().filter(|&&c| c >= 2).count();
    let max_obs = recurrent_bytes.clamp(2, 6);
    let n_latents = (10usize.saturating_sub(max_obs)).min(5);

    let graph = init_tabula_rasa_graph(ep, max_obs, n_latents);
    let m = graph.nodes.len();
    ResearcherState {
        graph,
        u: vec![vec![0.0; m]; m],
    }
}

// ============================================================================
// Recrutement relationnel équivariant des slots latents libres
// (Strictement basé sur A_eq, A_adj, r_miss et pi_profile : zéro identité d'octet)
// ============================================================================

struct RecruitSignal {
    /// recruit[h][c] in [0, 1] : pression pour lier le slot latent `h` au constituant `c`.
    matrix: Vec<Vec<f64>>,
    /// eq_hint[h] : 1.0 si le slot `h` est recruté sur une non-injectivité (exact_eq).
    eq_hint: Vec<f64>,
    /// ctx_hint[h] : 1.0 si le slot `h` est recruté sur une classe contextuelle.
    ctx_hint: Vec<f64>,
}

fn compute_recruitment(
    graph: &CausalGraph,
    gr: &ContinuousGrounding,
    r_miss: &[f64],
) -> RecruitSignal {
    let m = graph.nodes.len();
    let mut matrix = vec![vec![0.0; m]; m];
    let mut eq_hint = vec![0.0; m];
    let mut ctx_hint = vec![0.0; m];

    let mut free_slots: Vec<usize> = Vec::new();
    let mut warming_slots: Vec<usize> = Vec::new();
    let mut bound_slots: Vec<usize> = Vec::new();

    for h in 0..m {
        if graph.nodes[h].is_obs {
            continue;
        }
        let pos_deg: f64 = (0..m)
            .filter(|&c| c != h)
            .map(|c| f_sat(0.5 * (relu(graph.k[h][c]) + relu(graph.k[c][h]))))
            .sum();
        if gr.g_node[h] >= 0.25 {
            bound_slots.push(h);
        } else if pos_deg >= 0.15 {
            warming_slots.push(h);
        } else {
            free_slots.push(h);
        }
    }

    // 1) Tout slot en cours de chauffage continue de renforcer ses propres constituants engagés
    for &h in &warming_slots {
        for c in 0..m {
            if c != h && 0.5 * (relu(graph.k[h][c]) + relu(graph.k[c][h])) > 0.10 {
                matrix[h][c] = 1.0;
            }
        }
    }

    // Synchronisation par vagues : attend que la vague en chauffage s'ancre avant d'en ouvrir une autre
    if free_slots.is_empty() || !warming_slots.is_empty() {
        return RecruitSignal {
            matrix,
            eq_hint,
            ctx_hint,
        };
    }

    let grounded: Vec<usize> = (0..m)
        .filter(|&i| gr.g_node[i] > 0.75 && gr.rho[i] > 0.60)
        .collect();

    let is_tuple_taken = |tuple: &[usize], extra_taken: &[Vec<usize>]| -> bool {
        for &h in &bound_slots {
            let covered_all = tuple.iter().all(|&c| {
                0.5 * (relu(graph.k[h][c]) + relu(graph.k[c][h])) > 0.35
            });
            if covered_all {
                return true;
            }
        }
        extra_taken.iter().any(|t| t == tuple)
    };

    // Candidats : (score, kind: 0=adj, 1=eq, 2=ctx, constituents_sorted)
    let mut candidates: Vec<(f64, u8, Vec<usize>)> = Vec::new();

    for ai in 0..grounded.len() {
        let c1 = grounded[ai];
        for bi in (ai + 1)..grounded.len() {
            let c2 = grounded[bi];
            let inv12 = &gr.pair_inv[c2][c1];
            let distinct = 1.0 - cosine_vec(&gr.pi_profile[c1], &gr.pi_profile[c2]);
            let miss_boost = 0.55 + 0.45 * (r_miss[c1] + r_miss[c2]) * 0.5;
            let lat_bonus = if !graph.nodes[c1].is_obs || !graph.nodes[c2].is_obs {
                1.08
            } else {
                1.00
            };

            // 1) Non-injectivité (deux dérivations distinctes sur le même span exact)
            if inv12.exact_eq > 0.65 && distinct > 0.30 {
                let sc = 1.75 * inv12.exact_eq * distinct;
                candidates.push((sc, 1, vec![c1, c2]));
            }

            // 2) Classe d'équivalence contextuelle bilatérale (disjointe, même contexte gauche+droit)
            if inv12.ctx_sim > 0.80 && inv12.overlap < 0.05 && distinct > 0.30 {
                let sc = 1.45 * inv12.ctx_sim * distinct * miss_boost;
                candidates.push((sc, 2, vec![c1, c2]));
            }

            // 3) Composition par chaîne adjacente (score par adjacence mutuelle symétrique)
            let af_12 = inv12.adj_fwd;
            let af_21 = gr.pair_inv[c1][c2].adj_fwd;
            let best_adj = af_12.max(af_21);
            if best_adj > 0.35 && inv12.overlap < 0.15 {
                let (left, right) = if af_12 >= af_21 { (c1, c2) } else { (c2, c1) };
                let mutual_adj = 0.5 * (gr.pair_inv[right][left].adj_fwd + gr.pair_inv[left][right].adj_bwd);
                let comp = SpanMatrix::compose_adj(&gr.spans[left], &gr.spans[right]);
                let cnt = comp.l1_norm();
                if cnt >= 1.5 {
                    let rec = f_sat(cnt * cnt / 4.0);
                    let sc = (0.35 + 0.65 * mutual_adj) * rec * miss_boost * lat_bonus;
                    candidates.push((sc, 0, vec![c1, c2]));

                    // Extension ternaire autorisée dès qu'un constituant est déjà latent (évite les 3-grammes plats)
                    if !graph.nodes[left].is_obs || !graph.nodes[right].is_obs {
                        for &c3 in &grounded {
                            if c3 == c1 || c3 == c2 {
                                continue;
                            }
                            let m3 = 0.5
                                * (gr.pair_inv[c3][right].adj_fwd
                                    + gr.pair_inv[right][c3].adj_bwd);
                            if m3 > 0.75 {
                                let comp3 = SpanMatrix::compose_adj(&comp, &gr.spans[c3]);
                                let cnt3 = comp3.l1_norm();
                                if cnt3 >= 1.5 {
                                    let mut tri = vec![c1, c2, c3];
                                    tri.sort_unstable();
                                    let rec3 = f_sat(cnt3 * cnt3 / 4.0);
                                    let sc3 = 1.35 * mutual_adj.min(m3) * rec3 * miss_boost;
                                    candidates.push((sc3, 0, tri));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Tri purement par score DESC puis indices ASC (aucun biais arity DESC)
    candidates.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap()
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut assigned_tuples: Vec<Vec<usize>> = Vec::new();
    let mut used_in_wave: Vec<usize> = vec![0; m];
    let max_new_per_wave = 2usize;
    let mut recruited_in_wave = 0usize;

    // Passe disjointe uniquement : au plus 2 nouveaux slots par vague pour construire couche par couche
    for &(sc, kind, ref tuple) in &candidates {
        if recruited_in_wave >= max_new_per_wave || recruited_in_wave >= free_slots.len() {
            break;
        }
        if is_tuple_taken(tuple, &assigned_tuples) {
            continue;
        }
        if tuple.iter().any(|&c| used_in_wave[c] > 0) {
            continue;
        }

        let h = free_slots[recruited_in_wave];
        recruited_in_wave += 1;
        let strength = sc.clamp(0.45, 1.0);
        for &c in tuple {
            matrix[h][c] = strength;
            used_in_wave[c] += 1;
        }
        if kind == 1 {
            eq_hint[h] = 1.0;
        } else if kind == 2 {
            ctx_hint[h] = 1.0;
        }
        assigned_tuples.push(tuple.clone());
        if kind != 0 {
            break;
        }
    }

    RecruitSignal {
        matrix,
        eq_hint,
        ctx_hint,
    }
}

// ============================================================================
// Cache de pas avant et passes avant / arrière exactes pour BPTT
// ============================================================================

#[derive(Clone, Default)]
struct EdgeStepCache {
    f_af: f64,
    f_ab: f64,
    f_rbu: f64,
    f_rtd: f64,
    f_vbu: f64,
    f_vtd: f64,
    f_rev: f64,
    f_miss: f64,
    f_inh: f64,
    f_clone: f64,
    f_err: f64,
    f_cont: f64,
    f_fork_lat: f64,
    k_mn: f64,
    k_nm: f64,
    u_mn: f64,
    exc_raw: f64,
    miss_raw: f64,
    inh_raw: f64,
    prune_raw: f64,
    gamma: f64,
    delta: f64,
    t_k: f64,
}

#[derive(Clone, Default)]
struct BiasStepCache {
    is_obs: bool,
    b_h: f64,
    pos_in: f64,
    f_eq: f64,
    f_ctx: f64,
    f_fork: f64,
    f_miss: f64,
    f_rho: f64,
    b_target: f64,
    t_b: f64,
}

#[derive(Clone)]
pub struct StepCache {
    m: usize,
    k_prev: Vec<Vec<f64>>,
    edges: Vec<Vec<EdgeStepCache>>,
    biases: Vec<BiasStepCache>,
}

/// Exécute un pas dynamique t -> t+1 de F_Theta et conserve le cache exact pour BPTT.
pub fn step_forward(
    params: &ResearcherParams,
    state: &ResearcherState,
    ep: &Episode,
) -> (ResearcherState, StepCache) {
    let w = &params.w;
    let g = &state.graph;
    let m = g.nodes.len();

    let gr = compute_continuous_grounding(g, ep);
    let (_r_rel, link_support) = continuous_relational_residual(g, &gr, ep);
    let (r_miss, r_cont) = compute_node_residuals(g, &gr, &link_support);
    let r_fork = compute_node_r_fork(g);
    let recruit = compute_recruitment(g, &gr, &r_miss);

    let sig_step = sigmoid(w[W_STEP_K]);
    let dt = 0.65 * sig_step;
    let u_decay = sigmoid(w[W_U_DECAY]);
    let u_rate = softplus(w[W_U_RATE]);
    let sig_br = sigmoid(w[B_RATE]);
    let br = 0.65 * sig_br;

    let mut next_graph = g.clone();
    let mut next_u = vec![vec![0.0; m]; m];
    let mut edge_caches = vec![vec![EdgeStepCache::default(); m]; m];
    let mut bias_caches = vec![BiasStepCache::default(); m];

    // 1) Mise à jour de toutes les arêtes dirigées n -> m (k[m][n]) et fatigue u[m][n]
    for eff in 0..m {
        for cause in 0..m {
            if eff == cause {
                next_graph.k[eff][cause] = 0.0;
                next_u[eff][cause] = 0.0;
                continue;
            }
            let obs_e = g.nodes[eff].is_obs;
            let obs_c = g.nodes[cause].is_obs;
            let obs_both = if obs_e && obs_c { 1.0 } else { 0.0 };
            let lat_both = if !obs_e && !obs_c { 1.0 } else { 0.0 };
            let inv = &gr.pair_inv[eff][cause];

            // Vérification de hiérarchie parent/enfant (évite les raccourcis H_clique_vraie)
            let is_parent = !obs_e && gr.pi_profile[eff][cause] > 1e-6;
            let is_child = !obs_c && gr.pi_profile[cause][eff] > 1e-6;
            let ver_lat =
                gr.tau_pos[eff][cause] * gr.rho[eff] * gr.rho[cause] * (1.0 - inv.clone_sim);
                
            let sym_fwd = inv.adj_fwd.min(gr.pair_inv[cause][eff].adj_bwd);
            let sym_bwd = inv.adj_bwd.min(gr.pair_inv[cause][eff].adj_fwd);
            let f_af = obs_both * inv.adj_fwd * f_sat(relu(sym_fwd - 0.70) / 0.25);
            let f_ab = obs_both * inv.adj_bwd * f_sat(relu(sym_bwd - 0.70) / 0.25);
            let f_rbu = recruit.matrix[eff][cause];
            let f_rtd = recruit.matrix[cause][eff];
            let f_vbu = if is_parent { ver_lat } else { 0.0 };
            let f_vtd = if is_child { ver_lat } else { 0.0 };
            let f_rev = (f_af.max(f_ab) + f_rbu + f_rtd + f_vbu + f_vtd).clamp(0.0, 1.0);
            let f_miss = 0.5 * (r_miss[eff] + r_miss[cause]);
            let ctx_excl_gate = f_sat(relu(inv.ctx_sim - 0.75) / 0.20);
            let f_inh = lat_both
                * ctx_excl_gate
                * gr.tau_neg[eff][cause].powi(3)
                * gr.g_node[eff]
                * gr.g_node[cause];
            let f_clone = lat_both * inv.clone_sim;
            let f_err = gr.edge_err[eff][cause];
            let f_cont = r_cont[eff];
            let f_fork_lat = if !obs_e { r_fork[eff] } else { 0.0 };
            let k_mn = g.k[eff][cause];
            let k_nm = g.k[cause][eff];
            let u_mn = state.u[eff][cause];

            let exc_raw = w[W_ADJ_FWD] * f_af
                + w[W_ADJ_BWD] * f_ab
                + w[W_REC_BU] * f_rbu
                + w[W_REC_TD] * f_rtd
                + w[W_VER_BU] * f_vbu
                + w[W_VER_TD] * f_vtd
                + w[W_REV_K] * relu(k_nm) * f_rev;
            let miss_raw = 1.0 + w[W_MISS_MOD] * f_miss;
            let g_exc = relu(exc_raw) * relu(miss_raw);

            let inh_raw = w[W_INH_CTX] * f_inh + w[W_INH_CLONE] * f_clone;
            let g_inh = relu(inh_raw);

            let prune_raw = w[W_DECAY]
                + w[W_ERR_PRUNE] * f_err
                + w[W_U_PRUNE] * u_mn
                + w[W_CONT_PRUNE] * f_cont
                + w[W_FORK_PRUNE] * f_fork_lat;
            let gamma = softplus(prune_raw);

            let delta = g_exc - g_inh - gamma * k_mn;
            let k_lin = k_mn + dt * delta;
            let t_k = (k_lin / K_MAX).tanh();
            next_graph.k[eff][cause] = K_MAX * t_k;

            // Fatigue d'arête (intégrateur fuyant de l'erreur de véracité)
            next_u[eff][cause] = (1.0 - u_decay) * u_mn + u_rate * f_err;

            edge_caches[eff][cause] = EdgeStepCache {
                f_af,
                f_ab,
                f_rbu,
                f_rtd,
                f_vbu,
                f_vtd,
                f_rev,
                f_miss,
                f_inh,
                f_clone,
                f_err,
                f_cont,
                f_fork_lat,
                k_mn,
                k_nm,
                u_mn,
                exc_raw,
                miss_raw,
                inh_raw,
                prune_raw,
                gamma,
                delta,
                t_k,
            };
        }
    }

    // 2) Mise à jour des biais latents b_H (b_E reste strictement nul par invariant)
    for h in 0..m {
        if g.nodes[h].is_obs {
            next_graph.b[h] = 0.0;
            bias_caches[h].is_obs = true;
            continue;
        }
        let pos_in: f64 = (0..m)
            .filter(|&c| c != h)
            .map(|c| relu(g.k[h][c]))
            .sum();

        // Détecte si les constituants de h forment une non-injectivité (exact_eq) ou une classe (ctx_sim)
        let mut f_eq = recruit.eq_hint[h];
        let mut f_ctx = recruit.ctx_hint[h];
        for c1 in 0..m {
            if c1 == h {
                continue;
            }
            let a1 = f_sat(relu(g.k[h][c1]));
            if a1 < 1e-6 {
                continue;
            }
            for c2 in (c1 + 1)..m {
                if c2 == h {
                    continue;
                }
                let a2 = f_sat(relu(g.k[h][c2]));
                if a2 < 1e-6 {
                    continue;
                }
                let inv = &gr.pair_inv[c2][c1];
                let distinct = 1.0 - cosine_vec(&gr.pi_profile[c1], &gr.pi_profile[c2]);
                f_eq = f_eq.max(a1 * a2 * inv.exact_eq * distinct);
                f_ctx = f_ctx.max(a1 * a2 * inv.ctx_sim * (1.0 - inv.overlap) * distinct);
            }
        }

        let f_fork = r_fork[h];
        let f_miss = r_miss[h];
        let f_rho = gr.rho[h];
        let b_h = g.b[h];

        let b_target = w[B_BASE]
            + w[B_DEG_IN] * pos_in
            + w[B_EQ_SHIFT] * f_eq
            + w[B_CTX_SHIFT] * f_ctx
            + w[B_FORK_SHIFT] * f_fork
            + w[B_MISS_SHIFT] * f_miss
            + w[B_RHO_SHIFT] * f_rho;
        let b_lin = b_h + br * (b_target - b_h);
        let t_b = (b_lin / B_MAX).tanh();
        next_graph.b[h] = B_MAX * t_b;

        bias_caches[h] = BiasStepCache {
            is_obs: false,
            b_h,
            pos_in,
            f_eq,
            f_ctx,
            f_fork,
            f_miss,
            f_rho,
            b_target,
            t_b,
        };
    }

    let cache = StepCache {
        m,
        k_prev: g.k.clone(),
        edges: edge_caches,
        biases: bias_caches,
    };

    (
        ResearcherState {
            graph: next_graph,
            u: next_u,
        },
        cache,
    )
}

/// Passe arrière analytique exacte d'un pas t+1 -> t (pour BPTT dans src/train.rs).
pub fn step_backward(
    params: &ResearcherParams,
    cache: &StepCache,
    d_k_next: &[Vec<f64>],
    d_b_next: &[f64],
    d_u_next: &[Vec<f64>],
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>, [f64; NUM_PARAMS]) {
    let w = &params.w;
    let m = cache.m;

    let mut d_k_prev = vec![vec![0.0; m]; m];
    let mut d_b_prev = vec![0.0; m];
    let mut d_u_prev = vec![vec![0.0; m]; m];
    let mut d_w = [0.0; NUM_PARAMS];

    let sig_step = sigmoid(w[W_STEP_K]);
    let dt = 0.65 * sig_step;
    let d_dt_dw = dt * (1.0 - sig_step);

    let u_decay = sigmoid(w[W_U_DECAY]);
    let d_udec_dw = u_decay * (1.0 - u_decay);
    let d_urate_dw = sigmoid(w[W_U_RATE]);

    let sig_br = sigmoid(w[B_RATE]);
    let br = 0.65 * sig_br;
    let d_br_dw = br * (1.0 - sig_br);

    // 1) Rétropropagation sur les arêtes K[eff][cause] et la fatigue u[eff][cause]
    for eff in 0..m {
        for cause in 0..m {
            if eff == cause {
                continue;
            }
            let ec = &cache.edges[eff][cause];

            let g_k = d_k_next[eff][cause];
            if g_k != 0.0 {
                let d_k_lin = g_k * (1.0 - ec.t_k * ec.t_k);
                d_k_prev[eff][cause] += d_k_lin * (1.0 - dt * ec.gamma);
                d_w[W_STEP_K] += d_k_lin * ec.delta * d_dt_dw;

                let d_delta = d_k_lin * dt;
                let d_g_exc = d_delta;
                let d_g_inh = -d_delta;
                let d_gamma = -d_delta * ec.k_mn;

                if ec.exc_raw > 0.0 && ec.miss_raw > 0.0 {
                    let d_exc_raw = d_g_exc * ec.miss_raw;
                    let d_miss_raw = d_g_exc * ec.exc_raw;

                    d_w[W_MISS_MOD] += d_miss_raw * ec.f_miss;
                    d_w[W_ADJ_FWD] += d_exc_raw * ec.f_af;
                    d_w[W_ADJ_BWD] += d_exc_raw * ec.f_ab;
                    d_w[W_REC_BU] += d_exc_raw * ec.f_rbu;
                    d_w[W_REC_TD] += d_exc_raw * ec.f_rtd;
                    d_w[W_VER_BU] += d_exc_raw * ec.f_vbu;
                    d_w[W_VER_TD] += d_exc_raw * ec.f_vtd;
                    d_w[W_REV_K] += d_exc_raw * relu(ec.k_nm) * ec.f_rev;
                    if ec.k_nm > 0.0 {
                        d_k_prev[cause][eff] += d_exc_raw * w[W_REV_K] * ec.f_rev;
                    }
                }

                if ec.inh_raw > 0.0 {
                    d_w[W_INH_CTX] += d_g_inh * ec.f_inh;
                    d_w[W_INH_CLONE] += d_g_inh * ec.f_clone;
                }

                let d_prune_raw = d_gamma * sigmoid(ec.prune_raw);
                d_w[W_DECAY] += d_prune_raw;
                d_w[W_ERR_PRUNE] += d_prune_raw * ec.f_err;
                d_w[W_U_PRUNE] += d_prune_raw * ec.u_mn;
                d_u_prev[eff][cause] += d_prune_raw * w[W_U_PRUNE];
                d_w[W_CONT_PRUNE] += d_prune_raw * ec.f_cont;
                d_w[W_FORK_PRUNE] += d_prune_raw * ec.f_fork_lat;
            }

            let g_u = d_u_next[eff][cause];
            if g_u != 0.0 {
                d_u_prev[eff][cause] += g_u * (1.0 - u_decay);
                d_w[W_U_DECAY] += g_u * (-ec.u_mn) * d_udec_dw;
                d_w[W_U_RATE] += g_u * ec.f_err * d_urate_dw;
            }
        }
    }

    // 2) Rétropropagation sur les biais latents b_H
    for h in 0..m {
        let bc = &cache.biases[h];
        if bc.is_obs {
            continue;
        }
        let g_b = d_b_next[h];
        if g_b == 0.0 {
            continue;
        }
        let d_b_lin = g_b * (1.0 - bc.t_b * bc.t_b);
        d_b_prev[h] += d_b_lin * (1.0 - br);
        d_w[B_RATE] += d_b_lin * (bc.b_target - bc.b_h) * d_br_dw;

        let d_bt = d_b_lin * br;
        d_w[B_BASE] += d_bt;
        d_w[B_DEG_IN] += d_bt * bc.pos_in;
        for c in 0..m {
            if c != h && cache.k_prev[h][c] > 0.0 {
                d_k_prev[h][c] += d_bt * w[B_DEG_IN];
            }
        }
        d_w[B_EQ_SHIFT] += d_bt * bc.f_eq;
        d_w[B_CTX_SHIFT] += d_bt * bc.f_ctx;
        d_w[B_FORK_SHIFT] += d_bt * bc.f_fork;
        d_w[B_MISS_SHIFT] += d_bt * bc.f_miss;
        d_w[B_RHO_SHIFT] += d_bt * bc.f_rho;
    }

    (d_k_prev, d_b_prev, d_u_prev, d_w)
}

/// Déroule la trajectoire t = 0..=steps de F_Theta sur un épisode brut E.
pub fn rollout(
    params: &ResearcherParams,
    ep: &Episode,
    steps: usize,
) -> (Vec<ResearcherState>, Vec<StepCache>) {
    let mut states = Vec::with_capacity(steps + 1);
    let mut caches = Vec::with_capacity(steps);
    let mut cur = init_researcher_state(ep);
    states.push(cur.clone());
    for _ in 0..steps {
        let (next, cache) = step_forward(params, &cur, ep);
        caches.push(cache);
        states.push(next.clone());
        cur = next;
    }
    (states, caches)
}