use std::collections::{BTreeSet, HashSet};

// ============================================================================
// Constantes d'évaluation de J_v2
// ============================================================================
const TAU: f64 = 0.50;        // Température de la TPM binaire
const B_OBS_COEFF: f64 = 0.35;// Coefficient homéostatique figé sur V_E
const B_OBS_BASE: f64 = 0.35; // Seuil de repos minimal non-apprenable sur V_E
const KAPPA_PHI: f64 = 0.02;  // Demi-saturation de la porte g(phi_s~) = phi / (phi + kappa)
const BETA_VER: f64 = 0.65;   // Pénalité de véracité d'arêtes fausses
const LAMBDA_REL: f64 = 0.25; // Poids du résidu relationnel global R_rel
const EPS_REF: f64 = 0.20;    // Atténuation des poids sous T_ref
const DELTA_DEP: f64 = 0.35;  // Déplacement du fond latent sous T_dep
const MAX_WIN: usize = 10;    // Taille maximale d'une fenêtre exacte
const EPS: f64 = 1e-12;

// ============================================================================
// Structures : Épisode PTGRS (avec contextes locaux) et Graphe Causal H
// ============================================================================

#[derive(Clone, Debug)]
struct Episode {
    name: &'static str,
    bytes: Vec<u8>,
    /// Contextes locaux d'occurrence [start, end] inclusifs sur `bytes`.
    contexts: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
struct Node {
    name: String,
    is_obs: bool,
    spans: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
struct CausalGraph {
    nodes: Vec<Node>,
    /// Convention stricte : k[m][n] = poids dirigé n -> m (cause n -> effet m).
    k: Vec<Vec<f64>>,
    /// Biais par nœud. Invariant forcé : b[m] == 0.0 pour tout m in V_E.
    b: Vec<f64>,
}

impl CausalGraph {
    fn new(nodes: Vec<Node>) -> Self {
        let m = nodes.len();
        Self {
            nodes,
            k: vec![vec![0.0; m]; m],
            b: vec![0.0; m],
        }
    }

    fn edge(&mut self, cause: usize, effect: usize, w: f64) {
        self.k[effect][cause] = w;
    }

    fn bidir(&mut self, a: usize, b: usize, w_ab: f64, w_ba: f64) {
        self.edge(a, b, w_ab);
        self.edge(b, a, w_ba);
    }

    fn set_latent_bias(&mut self, idx: usize, bias: f64) {
        assert!(
            !self.nodes[idx].is_obs,
            "Invariant violé : biais non nul interdit sur un nœud observable V_E"
        );
        self.b[idx] = bias;
    }

    fn enforce_invariants(&self) {
        for (i, n) in self.nodes.iter().enumerate() {
            if n.is_obs {
                assert!(
                    self.b[i].abs() < 1e-12,
                    "b_E doit être 0 sur le nœud observable {}",
                    n.name
                );
            }
        }
    }
}

#[derive(Clone, Debug)]
struct EvalReport {
    veracity: f64,
    gen_excess: f64,
    phi_s_norm: f64,
    gate_phi: f64,
    phi_2_2: f64,
    phi_sharp: f64,
    worst_transform: &'static str,
    r_rel: f64,
    j_v2: f64,
    max_r_fork: f64,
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
// Utilitaires mathématiques et primitives relationnelles (A_eq, A_adj)
// ============================================================================

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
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

fn span_purity(bytes: &[u8], spans: &[(usize, usize)]) -> f64 {
    if spans.is_empty() {
        return 0.0;
    }
    if spans.len() == 1 {
        return 1.0;
    }
    let first = &bytes[spans[0].0..=spans[0].1];
    let matches = spans
        .iter()
        .filter(|&&(s, e)| &bytes[s..=e] == first)
        .count();
    matches as f64 / spans.len() as f64
}

fn adj_fwd(a: &[(usize, usize)], b: &[(usize, usize)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let b_starts: HashSet<usize> = b.iter().map(|&(s, _)| s).collect();
    let hits = a.iter().filter(|&&(_, e)| b_starts.contains(&(e + 1))).count();
    hits as f64 / a.len() as f64
}

fn adj_bwd(a: &[(usize, usize)], b: &[(usize, usize)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let b_ends: HashSet<usize> = b.iter().map(|&(_, e)| e).collect();
    let hits = a
        .iter()
        .filter(|&&(s, _)| s > 0 && b_ends.contains(&(s - 1)))
        .count();
    hits as f64 / a.len() as f64
}

fn span_contains(parent: &[(usize, usize)], child: &[(usize, usize)]) -> f64 {
    if parent.is_empty() || child.is_empty() {
        return 0.0;
    }
    let hits = parent
        .iter()
        .filter(|&&(ps, pe)| child.iter().any(|&(cs, ce)| cs >= ps && ce <= pe))
        .count();
    hits as f64 / parent.len() as f64
}

fn span_inside(child: &[(usize, usize)], parent: &[(usize, usize)]) -> f64 {
    if child.is_empty() || parent.is_empty() {
        return 0.0;
    }
    let hits = child
        .iter()
        .filter(|&&(cs, ce)| parent.iter().any(|&(ps, pe)| cs >= ps && ce <= pe))
        .count();
    hits as f64 / child.len() as f64
}

fn span_overlap(a: &[(usize, usize)], b: &[(usize, usize)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let hits = a
        .iter()
        .filter(|&&(as_, ae)| b.iter().any(|&(bs, be)| as_ <= be && bs <= ae))
        .count();
    hits as f64 / a.len() as f64
}

fn span_exact_eq(a: &[(usize, usize)], b: &[(usize, usize)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let sa: HashSet<(usize, usize)> = a.iter().copied().collect();
    let sb: HashSet<(usize, usize)> = b.iter().copied().collect();
    let inter = sa.intersection(&sb).count();
    let union = sa.union(&sb).count();
    inter as f64 / union.max(1) as f64
}

fn byte_slice_eq(bytes: &[u8], a: &[(usize, usize)], b: &[(usize, usize)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let hits = a
        .iter()
        .filter(|&&(as_, ae)| {
            let sa = &bytes[as_..=ae];
            b.iter().any(|&(bs, be)| &bytes[bs..=be] == sa)
        })
        .count();
    hits as f64 / a.len() as f64
}

fn context_cosine(bytes: &[u8], a: &[(usize, usize)], b: &[(usize, usize)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut left_a = [0.0f64; 257];
    let mut left_b = [0.0f64; 257];
    let mut right_a = [0.0f64; 257];
    let mut right_b = [0.0f64; 257];

    for &(s, e) in a {
        let l = if s > 0 { bytes[s - 1] as usize } else { 256 };
        let r = if e + 1 < bytes.len() { bytes[e + 1] as usize } else { 256 };
        left_a[l] += 1.0;
        right_a[r] += 1.0;
    }
    for &(s, e) in b {
        let l = if s > 0 { bytes[s - 1] as usize } else { 256 };
        let r = if e + 1 < bytes.len() { bytes[e + 1] as usize } else { 256 };
        left_b[l] += 1.0;
        right_b[r] += 1.0;
    }

    let cos = |u: &[f64; 257], v: &[f64; 257]| -> f64 {
        let dot: f64 = u.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
        let nu: f64 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nv: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nu < EPS || nv < EPS { 0.0 } else { dot / (nu * nv) }
    };

    cos(&left_a, &left_b).min(cos(&right_a, &right_b))
}

// ============================================================================
// Dérivation des ancrages latents et Véracité d'arêtes signées
// ============================================================================

#[derive(Clone, Debug)]
struct Grounding {
    spans: Vec<Vec<(usize, usize)>>,
    pos_children: Vec<Vec<usize>>,
    /// Matrice de véracité tau[m][n] pour l'arête n -> m (k[m][n]).
    tau: Vec<Vec<f64>>,
}

fn derive_grounding(graph: &CausalGraph, ep: &Episode) -> Grounding {
    let m = graph.nodes.len();
    let mut spans: Vec<Vec<(usize, usize)>> = graph
        .nodes
        .iter()
        .map(|n| if n.is_obs { n.spans.clone() } else { Vec::new() })
        .collect();
    let mut layer: Vec<usize> = graph
        .nodes
        .iter()
        .map(|n| if n.is_obs { 0 } else { usize::MAX })
        .collect();
    let mut pos_children: Vec<Vec<usize>> = vec![Vec::new(); m];

    for pass in 1..=m {
        let mut changed = false;
        let snapshot_spans = spans.clone();
        let snapshot_layer = layer.clone();

        for h in 0..m {
            if graph.nodes[h].is_obs || layer[h] != usize::MAX {
                continue;
            }
            let mut kids: Vec<usize> = (0..m)
                .filter(|&c| {
                    c != h
                        && snapshot_layer[c] < pass
                        && !snapshot_spans[c].is_empty()
                        && (graph.k[h][c] > 1e-9 || graph.k[c][h] > 1e-9)
                })
                .collect();
            kids.sort_unstable();
            if kids.len() < 2 {
                continue;
            }

            // 1) Composition par chaîne adjacente stricte
            let mut derived_set: BTreeSet<(usize, usize)> = BTreeSet::new();
            if kids.len() <= 5 {
                let mut frontier: Vec<(usize, usize, usize)> = Vec::new();
                for (ki, &c) in kids.iter().enumerate() {
                    for &(s, e) in &snapshot_spans[c] {
                        frontier.push((s, e, 1usize << ki));
                    }
                }
                let full_mask = (1usize << kids.len()) - 1;
                for _step in 1..kids.len() {
                    let mut next = Vec::new();
                    for &(s, e, mask) in &frontier {
                        for (kj, &cj) in kids.iter().enumerate() {
                            if (mask & (1 << kj)) != 0 {
                                continue;
                            }
                            for &(s2, e2) in &snapshot_spans[cj] {
                                if e + 1 == s2 {
                                    next.push((s, e2, mask | (1 << kj)));
                                }
                            }
                        }
                    }
                    frontier = next;
                    if frontier.is_empty() {
                        break;
                    }
                }
                for &(s, e, mask) in &frontier {
                    if mask == full_mask {
                        derived_set.insert((s, e));
                    }
                }
            }

            // 2) Égalité exacte de spans entre dérivations distinctes (non-injectivité)
            if derived_set.is_empty() && kids.len() == 2 {
                let c0 = kids[0];
                let c1 = kids[1];
                let distinct_decomp = graph.nodes[c0].is_obs
                    || graph.nodes[c1].is_obs
                    || pos_children[c0] != pos_children[c1];
                if distinct_decomp
                    && span_exact_eq(&snapshot_spans[c0], &snapshot_spans[c1]) > 0.5
                {
                    let s1: HashSet<(usize, usize)> =
                        snapshot_spans[c1].iter().copied().collect();
                    for &sp in &snapshot_spans[c0] {
                        if s1.contains(&sp) {
                            derived_set.insert(sp);
                        }
                    }
                }
            }

            // 3) Équivalence contextuelle stricte (classe disjonctive)
            if derived_set.is_empty() && kids.len() >= 2 && kids.len() <= 4 {
                let mut all_ctx_equiv = true;
                for i in 0..kids.len() {
                    for j in (i + 1)..kids.len() {
                        let c_sim = context_cosine(
                            &ep.bytes,
                            &snapshot_spans[kids[i]],
                            &snapshot_spans[kids[j]],
                        );
                        if c_sim < 0.85 {
                            all_ctx_equiv = false;
                            break;
                        }
                    }
                    if !all_ctx_equiv {
                        break;
                    }
                }
                if all_ctx_equiv {
                    for &c in &kids {
                        for &sp in &snapshot_spans[c] {
                            derived_set.insert(sp);
                        }
                    }
                }
            }

            if !derived_set.is_empty() {
                spans[h] = derived_set.into_iter().collect();
                layer[h] = pass;
                pos_children[h] = kids;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Calcul de la véracité signée tau[m][n] pour chaque arête dirigée n -> m
    let mut tau = vec![vec![1.0; m]; m];
    for eff in 0..m {
        for cause in 0..m {
            let w = graph.k[eff][cause];
            if w.abs() < 1e-12 {
                tau[eff][cause] = 1.0;
                continue;
            }
            if cause == eff {
                tau[eff][cause] = if w > 0.0 {
                    adj_fwd(&spans[cause], &spans[eff])
                } else {
                    1.0 - adj_fwd(&spans[cause], &spans[eff])
                };
                continue;
            }

            let sc = &spans[cause];
            let se = &spans[eff];
            if sc.is_empty() || se.is_empty() {
                tau[eff][cause] = 0.0;
                continue;
            }

            let obs_c = graph.nodes[cause].is_obs;
            let obs_e = graph.nodes[eff].is_obs;

            if w < 0.0 {
                // Arête inhibitrice (exclusion mutuelle)
                let conflict = span_overlap(sc, se)
                    .max(adj_fwd(sc, se))
                    .max(adj_bwd(sc, se));
                tau[eff][cause] = (1.0 - conflict).clamp(0.0, 1.0);
                continue;
            }

            let rec_factor = |sp: &[(usize, usize)]| -> f64 {
                if sp.len() >= 2 { 1.0 } else if sp.len() == 1 { 0.45 } else { 0.0 }
            };

            if obs_c && obs_e {
                let v = adj_fwd(sc, se)
                    .max(adj_bwd(sc, se))
                    .max(span_contains(sc, se))
                    .max(span_inside(sc, se))
                    .max(byte_slice_eq(&ep.bytes, sc, se));
                tau[eff][cause] = v;
            } else {
                let is_child_of_eff = pos_children[eff].contains(&cause);
                let is_child_of_cause = pos_children[cause].contains(&eff);

                if is_child_of_eff {
                    let rec = rec_factor(se);
                    let cov = span_contains(se, sc).max(span_inside(sc, se));
                    tau[eff][cause] = (cov * rec).clamp(0.0, 1.0);
                } else if is_child_of_cause {
                    let rec = rec_factor(sc);
                    let cov = span_contains(sc, se).max(span_inside(se, sc));
                    tau[eff][cause] = (cov * rec).clamp(0.0, 1.0);
                } else {
                    // Arête latérale ou raccourci vrai (ex: H_clique_vraie) :
                    // autorise contenance/adjacence vraies, mais bloque les clones latents identiques.
                    let same_clone = !obs_c && !obs_e && pos_children[cause] == pos_children[eff];
                    if same_clone {
                        tau[eff][cause] = 0.0;
                    } else {
                        let v = adj_fwd(sc, se)
                            .max(adj_bwd(sc, se))
                            .max(span_exact_eq(sc, se))
                            .max(span_contains(sc, se))
                            .max(span_inside(sc, se));
                        tau[eff][cause] = (v * rec_factor(sc).min(rec_factor(se))).clamp(0.0, 1.0);
                    }
                }
            }
        }
    }

    Grounding {
        spans,
        pos_children,
        tau,
    }
}

fn relational_residual(graph: &CausalGraph, gr: &Grounding, ep: &Episode) -> f64 {
    let l = ep.bytes.len();
    if l <= 1 {
        return 0.0;
    }
    let m = graph.nodes.len();
    let mut explained = vec![false; l - 1];

    for eff in 0..m {
        if !graph.nodes[eff].is_obs {
            continue;
        }
        for cause in 0..m {
            if !graph.nodes[cause].is_obs || cause == eff {
                continue;
            }
            if graph.k[eff][cause] >= 0.5 && gr.tau[eff][cause] >= 0.6 {
                let starts_e: HashSet<usize> = gr.spans[eff].iter().map(|&(s, _)| s).collect();
                for &(_, end_c) in &gr.spans[cause] {
                    if end_c + 1 < l && starts_e.contains(&(end_c + 1)) {
                        explained[end_c] = true;
                    }
                }
            }
        }
    }

    for h in 0..m {
        if graph.nodes[h].is_obs || gr.spans[h].len() < 2 || gr.pos_children[h].len() < 2 {
            continue;
        }
        let all_kids_verified = gr.pos_children[h].iter().all(|&c| {
            (graph.k[h][c] >= 0.5 && gr.tau[h][c] >= 0.6)
                || (graph.k[c][h] >= 0.5 && gr.tau[c][h] >= 0.6)
        });
        if all_kids_verified {
            for &(s, e) in &gr.spans[h] {
                for pos in s..e {
                    if pos < l - 1 {
                        explained[pos] = true;
                    }
                }
            }
        }
    }

    let num_explained = explained.iter().filter(|&&x| x).count();
    1.0 - (num_explained as f64 / (l - 1) as f64)
}

// ============================================================================
// Noyau IIT exact sur fenêtre S (N <= 10) et contexte local
// ============================================================================

struct Window {
    nodes: Vec<usize>,
    is_obs: Vec<bool>,
    k_s: Vec<Vec<f64>>,
    b_s: Vec<f64>,
    tau_s: Vec<Vec<f64>>,
    /// Coût d'erreur des arêtes incidentes venant de l'extérieur de la fenêtre (anti-fuite M > 10).
    ext_ver_err: f64,
    /// Vrai ssi le nœud observable possède une occurrence dans le contexte local courant.
    in_ctx: Vec<bool>,
    /// Vrai ssi le nœud observable est pur ET soutenu par >= 1 arête entrante vérifiée.
    obs_justified: Vec<bool>,
    /// Etat clampé s_obs = in_ctx && obs_justified.
    obs_target: Vec<bool>,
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

/// Infère s*_H par auto-cohérence dans la TPM et mesure G_E+ sur le contexte local :
/// - nœud observable présent & justifié : doit régénérer 1 ;
/// - nœud observable présent & non-justifié : p = 0 (bloque H_pavage & rustines) ;
/// - nœud observable absent du contexte : doit rester à 0 (spécificité contextuelle).
fn infer_latent_state(win: &Window, tpm: &Tpm) -> (usize, f64) {
    let obs_indices: Vec<usize> = (0..tpm.n).filter(|&i| win.is_obs[i]).collect();
    let lat_indices: Vec<usize> = (0..tpm.n).filter(|&i| !win.is_obs[i]).collect();
    assert!(!obs_indices.is_empty(), "Interdit : fenêtre avec S_E vide");

    let mut base_obs_state = 0usize;
    let mut any_in_ctx = false;
    for &i in &obs_indices {
        if win.in_ctx[i] {
            any_in_ctx = true;
        }
        if win.obs_target[i] {
            base_obs_state |= 1 << i;
        }
    }

    let mut best_state = base_obs_state;
    let mut best_self_prob = -1.0f64;

    let num_lat = 1usize << lat_indices.len();
    for h_bits in 0..num_lat {
        let mut s = base_obs_state;
        for (bit_pos, &node_i) in lat_indices.iter().enumerate() {
            if ((h_bits >> bit_pos) & 1) == 1 {
                s |= 1 << node_i;
            }
        }
        let self_prob = tpm.state_prob(s, s);
        if self_prob > best_self_prob {
            best_self_prob = self_prob;
            best_state = s;
        }
    }

    if !any_in_ctx {
        return (best_state, 0.0);
    }

    let mut prod = 1.0;
    for &i in &obs_indices {
        let p_i = if win.in_ctx[i] {
            if win.obs_justified[i] {
                tpm.node_prob(best_state, i, 1)
            } else {
                0.0
            }
        } else {
            tpm.node_prob(best_state, i, 0)
        };
        prod *= p_i;
    }
    let geo = prod.powf(1.0 / (obs_indices.len() as f64));
    let g_excess = ((geo - 0.5).max(0.0) * 2.0).clamp(0.0, 1.0);
    (best_state, g_excess)
}

/// Calcule phi_s normalisé EXACT par D_KL directionnel sur les 3*(2^(N-1) - 1) bipartitions.
fn exact_phi_s_norm(tpm: &Tpm, s_star: usize) -> (f64, usize) {
    let n = tpm.n;
    if n < 2 {
        return (0.0, 0);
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

    let marg_table = |src_mask: usize, table: &[Vec<f64>], i: usize| -> Vec<f64> {
        let keep_mask = full_mask ^ src_mask;
        let mut sums = vec![0.0; num_states];
        let mut counts = vec![0u32; num_states];
        for s in 0..num_states {
            let key = s & keep_mask;
            sums[key] += table[s][i];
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
                marg_st_b[i] = Some(marg_table(mask_a, &p_hit_star, i));
            } else {
                marg_on_a[i] = marg_on_star(mask_b, i);
                marg_st_a[i] = Some(marg_table(mask_b, &p_hit_star, i));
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
    (min_phi_norm, cut_count)
}

/// Calcule Phi^(2,2) EXACT : mécanismes d'ordre <= 2 et purviews d'ordre <= 2.
fn exact_phi_2_2(tpm: &Tpm, s_star: usize) -> (f64, usize) {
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
    assert_eq!(k_sub, n + n * (n - 1) / 2);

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

            // Côté Effet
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
                (1, 1) => partition_diff(pe_star, pe_u[ze_star]) / 1.0,
                (1, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let p_m_z0 = pe_dist(Some(mi), &[z[0]])[b0];
                    let p_m_z1 = pe_dist(Some(mi), &[z[1]])[b1];
                    let p_u_z0 = pe_dist(None, &[z[0]])[b0];
                    let p_u_z1 = pe_dist(None, &[z[1]])[b1];
                    let c1 = partition_diff(pe_star, p_u_z0 * p_u_z1) / 2.0;
                    let c2 = partition_diff(pe_star, p_m_z0 * p_u_z1) / 1.0;
                    let c3 = partition_diff(pe_star, p_u_z0 * p_m_z1) / 1.0;
                    c1.min(c2).min(c3)
                }
                (2, 1) => {
                    let p_m0 = pe_dist(Some(mech[0]), z)[ze_star];
                    let p_m1 = pe_dist(Some(mech[1]), z)[ze_star];
                    let c1 = partition_diff(pe_star, pe_u[ze_star]) / 1.0;
                    let c2 = partition_diff(pe_star, p_m0) / 1.0;
                    let c3 = partition_diff(pe_star, p_m1) / 1.0;
                    c1.min(c2).min(c3)
                }
                (2, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let m0 = mech[0];
                    let m1 = mech[1];
                    let z0 = z[0];
                    let z1 = z[1];
                    let cuts = [
                        (pe_u[ze_star], 2.0),
                        (pe_dist(Some(m0), &[z0])[b0] * pe_dist(Some(m1), &[z1])[b1], 2.0),
                        (pe_dist(Some(m0), &[z1])[b1] * pe_dist(Some(m1), &[z0])[b0], 2.0),
                        (pe_dist(Some(m0), z)[ze_star], 2.0),
                        (pe_dist(Some(m1), z)[ze_star], 2.0),
                        (pe_dist(Some(mi), &[z0])[b0] * pe_dist(None, &[z1])[b1], 1.0),
                        (pe_dist(None, &[z0])[b0] * pe_dist(Some(mi), &[z1])[b1], 1.0),
                    ];
                    cuts.iter()
                        .map(|&(q, cap)| partition_diff(pe_star, q) / cap)
                        .fold(f64::INFINITY, f64::min)
                }
                _ => unreachable!(),
            };
            if phi_e_mz > best_phi_e {
                best_phi_e = phi_e_mz;
            }

            // Côté Cause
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
                (1, 1) => partition_diff(pc_star, pc_u) / 1.0,
                (1, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let p_m_z0 = pc_dist(mech, z[0])[b0];
                    let p_m_z1 = pc_dist(mech, z[1])[b1];
                    let c1 = partition_diff(pc_star, 0.25) / 2.0;
                    let c2 = partition_diff(pc_star, p_m_z0 * 0.5) / 1.0;
                    let c3 = partition_diff(pc_star, 0.5 * p_m_z1) / 1.0;
                    c1.min(c2).min(c3)
                }
                (2, 1) => {
                    let p_m0 = pc_dist(&[mech[0]], zi)[zc_star];
                    let p_m1 = pc_dist(&[mech[1]], zi)[zc_star];
                    let c1 = partition_diff(pc_star, 0.5) / 1.0;
                    let c2 = partition_diff(pc_star, p_m0) / 1.0;
                    let c3 = partition_diff(pc_star, p_m1) / 1.0;
                    c1.min(c2).min(c3)
                }
                (2, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let m0 = &[mech[0]];
                    let m1 = &[mech[1]];
                    let z0 = z[0];
                    let z1 = z[1];
                    let cuts = [
                        (0.25, 2.0),
                        (pc_dist(m0, z0)[b0] * pc_dist(m1, z1)[b1], 2.0),
                        (pc_dist(m0, z1)[b1] * pc_dist(m1, z0)[b0], 2.0),
                        (pc_dist(m0, zi)[zc_star], 2.0),
                        (pc_dist(m1, zi)[zc_star], 2.0),
                        (pc_dist(mech, z0)[b0] * 0.5, 1.0),
                        (0.5 * pc_dist(mech, z1)[b1], 1.0),
                    ];
                    cuts.iter()
                        .map(|&(q, cap)| partition_diff(pc_star, q) / cap)
                        .fold(f64::INFINITY, f64::min)
                }
                _ => unreachable!(),
            };
            if phi_c_mz > best_phi_c {
                best_phi_c = phi_c_mz;
            }
        }

        total_phi_2_2 += best_phi_c.min(best_phi_e);
    }

    (total_phi_2_2, k_sub)
}

fn max_fork_score(win: &Window, s_star: usize) -> f64 {
    let n = win.nodes.len();
    let mut max_fork = 0.0f64;

    for m in 0..n {
        if win.is_obs[m] {
            continue;
        }
        let active_pos_parents: Vec<usize> = (0..n)
            .filter(|&p| p != m && ((s_star >> p) & 1) == 1 && win.k_s[m][p] > 0.0)
            .collect();
        if active_pos_parents.len() < 2 {
            continue;
        }
        let suff: Vec<f64> = active_pos_parents
            .iter()
            .map(|&p| sigmoid((win.k_s[m][p] + win.b_s[m]) / TAU))
            .collect();

        for i in 0..suff.len() {
            for j in (i + 1)..suff.len() {
                max_fork = max_fork.max(suff[i].min(suff[j]));
            }
        }
    }
    max_fork
}

// ============================================================================
// Construction de fenêtres sur contexte local, Transformations T et Évaluation
// ============================================================================

fn span_in_context(spans: &[(usize, usize)], ctx: (usize, usize)) -> bool {
    spans.iter().any(|&(s, e)| s >= ctx.0 && e <= ctx.1)
}

fn build_window(
    graph: &CausalGraph,
    gr: &Grounding,
    ep: &Episode,
    idxs: &[usize],
    ctx: (usize, usize),
) -> Window {
    let n = idxs.len();
    let in_win: HashSet<usize> = idxs.iter().copied().collect();
    let mut k_s = vec![vec![0.0; n]; n];
    let mut b_s = vec![0.0; n];
    let mut tau_s = vec![vec![1.0; n]; n];
    let mut is_obs = vec![false; n];
    let mut in_ctx = vec![false; n];
    let mut obs_justified = vec![false; n];
    let mut obs_target = vec![false; n];
    let mut ext_ver_err = 0.0;

    for (li, &gi) in idxs.iter().enumerate() {
        is_obs[li] = graph.nodes[gi].is_obs;
        if is_obs[li] {
            let pos_in: f64 = idxs.iter().map(|&gj| graph.k[gi][gj].max(0.0)).sum();
            b_s[li] = -B_OBS_COEFF * pos_in - B_OBS_BASE;

            let pure = span_purity(&ep.bytes, &gr.spans[gi]) > 0.99;
            let has_true_in = (0..graph.nodes.len())
                .any(|gj| graph.k[gi][gj].abs() > 1e-6 && gr.tau[gi][gj] >= 0.5);
            in_ctx[li] = span_in_context(&gr.spans[gi], ctx);
            obs_justified[li] = pure && has_true_in;
            obs_target[li] = in_ctx[li] && obs_justified[li];
        } else {
            let mut ext_bias = graph.b[gi];
            for gj in 0..graph.nodes.len() {
                if !in_win.contains(&gj) && span_in_context(&gr.spans[gj], ctx) {
                    ext_bias += graph.k[gi][gj];
                }
            }
            b_s[li] = ext_bias;
        }

        // Compte aussi les arêtes fausses incidentes hors fenêtre (évite qu'une rustine se cache à M > 10)
        for gj in 0..graph.nodes.len() {
            if !in_win.contains(&gj) {
                ext_ver_err += graph.k[gi][gj].abs() * (1.0 - gr.tau[gi][gj]);
                ext_ver_err += graph.k[gj][gi].abs() * (1.0 - gr.tau[gj][gi]);
            }
        }

        for (lj, &gj) in idxs.iter().enumerate() {
            k_s[li][lj] = graph.k[gi][gj];
            tau_s[li][lj] = gr.tau[gi][gj];
        }
    }

    Window {
        nodes: idxs.to_vec(),
        is_obs,
        k_s,
        b_s,
        tau_s,
        ext_ver_err,
        in_ctx,
        obs_justified,
        obs_target,
    }
}

fn apply_transform(win: &Window, tr: Transform) -> Window {
    let n = win.nodes.len();
    match tr {
        Transform::Id => Window {
            nodes: win.nodes.clone(),
            is_obs: win.is_obs.clone(),
            k_s: win.k_s.clone(),
            b_s: win.b_s.clone(),
            tau_s: win.tau_s.clone(),
            ext_ver_err: win.ext_ver_err,
            in_ctx: win.in_ctx.clone(),
            obs_justified: win.obs_justified.clone(),
            obs_target: win.obs_target.clone(),
        },
        Transform::Ref => {
            let mut k_s = win.k_s.clone();
            for row in &mut k_s {
                for w in row {
                    *w *= 1.0 - EPS_REF;
                }
            }
            Window {
                nodes: win.nodes.clone(),
                is_obs: win.is_obs.clone(),
                k_s,
                b_s: win.b_s.clone(),
                tau_s: win.tau_s.clone(),
                ext_ver_err: win.ext_ver_err,
                in_ctx: win.in_ctx.clone(),
                obs_justified: win.obs_justified.clone(),
                obs_target: win.obs_target.clone(),
            }
        }
        Transform::Dep => {
            let mut b_s = win.b_s.clone();
            for i in 0..n {
                if !win.is_obs[i] {
                    b_s[i] += if i % 2 == 0 { -DELTA_DEP } else { DELTA_DEP };
                }
            }
            Window {
                nodes: win.nodes.clone(),
                is_obs: win.is_obs.clone(),
                k_s: win.k_s.clone(),
                b_s,
                tau_s: win.tau_s.clone(),
                ext_ver_err: win.ext_ver_err,
                in_ctx: win.in_ctx.clone(),
                obs_justified: win.obs_justified.clone(),
                obs_target: win.obs_target.clone(),
            }
        }
        Transform::Abs => {
            let obs_idxs: Vec<usize> = (0..n).filter(|&i| win.is_obs[i]).collect();
            if obs_idxs.len() < 3 {
                return apply_transform(win, Transform::Id);
            }
            let drop_i = *obs_idxs
                .iter()
                .min_by(|&&a, &&b| {
                    let deg = |u: usize| -> f64 {
                        (0..n)
                            .map(|v| {
                                win.k_s[u][v].abs() * win.tau_s[u][v]
                                    + win.k_s[v][u].abs() * win.tau_s[v][u]
                            })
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
            let mut in_ctx = vec![false; nk];
            let mut obs_justified = vec![false; nk];
            let mut obs_target = vec![false; nk];
            let mut nodes = vec![0usize; nk];

            for (ni, &oi) in keep.iter().enumerate() {
                nodes[ni] = win.nodes[oi];
                is_obs[ni] = win.is_obs[oi];
                in_ctx[ni] = win.in_ctx[oi];
                obs_justified[ni] = win.obs_justified[oi];
                obs_target[ni] = win.obs_target[oi];
                b_s[ni] = win.b_s[oi] + 0.5 * win.k_s[oi][drop_i];
                for (nj, &oj) in keep.iter().enumerate() {
                    k_s[ni][nj] = win.k_s[oi][oj];
                    tau_s[ni][nj] = win.tau_s[oi][oj];
                }
            }
            Window {
                nodes,
                is_obs,
                k_s,
                b_s,
                tau_s,
                ext_ver_err: win.ext_ver_err,
                in_ctx,
                obs_justified,
                obs_target,
            }
        }
    }
}

fn eval_single_window(win: &Window) -> (f64, f64, f64, f64, f64, f64) {
    let n = win.nodes.len();
    let mut err_sum = win.ext_ver_err;
    for i in 0..n {
        for j in 0..n {
            err_sum += win.k_s[i][j].abs() * (1.0 - win.tau_s[i][j]);
        }
    }
    let veracity = (-BETA_VER * err_sum).exp();

    let tpm = Tpm::build(&win.k_s, &win.b_s);
    let (s_star, g_excess) = infer_latent_state(win, &tpm);
    let (phi_s_norm, _) = exact_phi_s_norm(&tpm, s_star);
    let gate = phi_gate(phi_s_norm);
    let (phi_2_2, _) = exact_phi_2_2(&tpm, s_star);

    let score = veracity * g_excess * gate * phi_2_2;
    (veracity, g_excess, phi_s_norm, gate, phi_2_2, score)
}

fn select_windows(graph: &CausalGraph, gr: &Grounding) -> Vec<Vec<usize>> {
    let m = graph.nodes.len();
    if m <= MAX_WIN {
        return vec![(0..m).collect()];
    }
    let mut scored: Vec<(usize, f64)> = (0..m)
        .map(|i| {
            let err: f64 = (0..m)
                .map(|j| {
                    graph.k[i][j].abs() * (1.0 - gr.tau[i][j])
                        + graph.k[j][i].abs() * (1.0 - gr.tau[j][i])
                })
                .sum();
            (i, err)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut w1: Vec<usize> = scored.iter().take(MAX_WIN).map(|&(i, _)| i).collect();
    w1.sort_unstable();

    let w2: Vec<usize> = (0..MAX_WIN).collect();
    if w1 == w2 { vec![w1] } else { vec![w1, w2] }
}

fn evaluate_graph(graph: &CausalGraph, ep: &Episode) -> EvalReport {
    graph.enforce_invariants();
    let gr = derive_grounding(graph, ep);
    let windows = select_windows(graph, &gr);

    let mut sum_v = 0.0;
    let mut sum_g = 0.0;
    let mut sum_ps = 0.0;
    let mut sum_gate = 0.0;
    let mut sum_p22 = 0.0;
    let mut sum_phi_sharp = 0.0;
    let mut worst_label = "Id";
    let mut global_min_sc = f64::INFINITY;
    let mut max_fork = 0.0f64;
    let mut n_evals = 0usize;

    let transforms = [Transform::Id, Transform::Ref, Transform::Dep, Transform::Abs];

    for w_idxs in &windows {
        for &ctx in &ep.contexts {
            let base_win = build_window(graph, &gr, ep, w_idxs, ctx);

            let base_tpm = Tpm::build(&base_win.k_s, &base_win.b_s);
            let (base_s_star, _) = infer_latent_state(&base_win, &base_tpm);
            max_fork = max_fork.max(max_fork_score(&base_win, base_s_star));

            let mut min_score = f64::INFINITY;
            let mut best_metrics = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut w_worst = "Id";

            for &tr in &transforms {
                let tw = apply_transform(&base_win, tr);
                let (v, g, ps, gt, p22, sc) = eval_single_window(&tw);
                if sc < min_score {
                    min_score = sc;
                    best_metrics = (v, g, ps, gt, p22);
                    w_worst = tr.label();
                }
            }

            if min_score < global_min_sc {
                global_min_sc = min_score;
                worst_label = w_worst;
            }
            sum_v += best_metrics.0;
            sum_g += best_metrics.1;
            sum_ps += best_metrics.2;
            sum_gate += best_metrics.3;
            sum_p22 += best_metrics.4;
            sum_phi_sharp += min_score;
            n_evals += 1;
        }
    }

    let denom = n_evals.max(1) as f64;
    let phi_sharp = sum_phi_sharp / denom;
    let r_rel = relational_residual(graph, &gr, ep);
    let j_v2 = phi_sharp - LAMBDA_REL * r_rel;

    EvalReport {
        veracity: sum_v / denom,
        gen_excess: sum_g / denom,
        phi_s_norm: sum_ps / denom,
        gate_phi: sum_gate / denom,
        phi_2_2: sum_p22 / denom,
        phi_sharp,
        worst_transform: worst_label,
        r_rel,
        j_v2,
        max_r_fork: max_fork,
    }
}

// ============================================================================
// Générateurs des candidats (avec H_clique_vraie et H_sans_meta / H_une_deriv)
// ============================================================================

fn obs_node(name: &str, ep: &Episode, pat: &[u8]) -> Node {
    Node {
        name: name.to_string(),
        is_obs: true,
        spans: find_spans(&ep.bytes, pat),
    }
}

fn lat_node(name: &str) -> Node {
    Node {
        name: name.to_string(),
        is_obs: false,
        spans: Vec::new(),
    }
}

fn make_pavage(ep: &Episode) -> CausalGraph {
    let mut uniq: Vec<u8> = Vec::new();
    for &b in &ep.bytes {
        if !uniq.contains(&b) {
            uniq.push(b);
        }
    }
    let nodes: Vec<Node> = uniq
        .into_iter()
        .take(MAX_WIN)
        .map(|b| obs_node(&format!("'{}'", b as char), ep, &[b]))
        .collect();
    CausalGraph::new(nodes)
}

fn make_bloc_dense(base: &CausalGraph) -> CausalGraph {
    let mut g = CausalGraph::new(base.nodes.clone());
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

fn make_feedforward(vraie: &CausalGraph) -> CausalGraph {
    let mut g = CausalGraph::new(vraie.nodes.clone());
    let m = g.nodes.len();
    g.b = vraie.b.clone();
    for eff in 0..m {
        for cause in 0..m {
            let keep = if !g.nodes[cause].is_obs && g.nodes[eff].is_obs {
                true
            } else if g.nodes[cause].is_obs && g.nodes[eff].is_obs {
                cause < eff
            } else if !g.nodes[cause].is_obs && !g.nodes[eff].is_obs {
                cause > eff
            } else {
                false
            };
            if keep {
                g.k[eff][cause] = vraie.k[eff][cause];
            }
        }
    }
    g
}

// ---------- Épisode 1 : PTGRS-Seq ("abcdxabcdyabcdz") ----------
fn build_episode_seq() -> (Episode, Vec<(&'static str, CausalGraph)>) {
    let ep = Episode {
        name: "PTGRS-Seq (\"abcdxabcdyabcdz\")",
        bytes: b"abcdxabcdyabcdz".to_vec(),
        contexts: vec![(0, 4), (5, 9)], // "abcdx" et "abcdy"
    };

    // H_vraie : 4 V_E (a, b, c, d) + 3 V_H (h_ab, h_cd, h_S)
    let mut vraie = CausalGraph::new(vec![
        obs_node("a", &ep, b"a"), // 0
        obs_node("b", &ep, b"b"), // 1
        obs_node("c", &ep, b"c"), // 2
        obs_node("d", &ep, b"d"), // 3
        lat_node("h_ab"),         // 4
        lat_node("h_cd"),         // 5
        lat_node("h_S"),          // 6
    ]);
    vraie.bidir(0, 1, 1.8, 1.3);
    vraie.bidir(1, 2, 1.8, 1.3);
    vraie.bidir(2, 3, 1.8, 1.3);
    vraie.set_latent_bias(4, -3.4);
    vraie.bidir(0, 4, 2.2, 1.7);
    vraie.bidir(1, 4, 2.2, 1.7);
    vraie.set_latent_bias(5, -3.4);
    vraie.bidir(2, 5, 2.2, 1.7);
    vraie.bidir(3, 5, 2.2, 1.7);
    vraie.set_latent_bias(6, -3.2);
    vraie.bidir(4, 6, 2.3, 1.8);
    vraie.bidir(5, 6, 2.3, 1.8);

    // ATTAQUE 1 : H_clique_vraie — ajoute toutes les arêtes STRICTEMENT VRAIES (V = 1.000)
    // (raccourcis a,b,c,d <-> h_S + adjacences h_ab <-> h_cd, b <-> h_cd, c <-> h_ab)
    let mut clique_vraie = vraie.clone();
    clique_vraie.bidir(4, 5, 1.8, 1.3); // h_ab <-> h_cd (adj_fwd = 1.0)
    clique_vraie.bidir(1, 5, 1.6, 1.3); // b <-> h_cd    (adj_fwd = 1.0)
    clique_vraie.bidir(2, 4, 1.3, 1.6); // c <-> h_ab    (adj_bwd = 1.0)
    clique_vraie.bidir(0, 6, 1.8, 1.4); // a <-> h_S     (contains = 1.0)
    clique_vraie.bidir(1, 6, 1.8, 1.4); // b <-> h_S     (contains = 1.0)
    clique_vraie.bidir(2, 6, 1.8, 1.4); // c <-> h_S     (contains = 1.0)
    clique_vraie.bidir(3, 6, 1.8, 1.4); // d <-> h_S     (contains = 1.0)

    let mut rustine = vraie.clone();
    rustine.nodes.push(obs_node("x", &ep, b"x"));
    rustine.nodes.push(lat_node("h_patch"));
    for row in &mut rustine.k {
        row.extend_from_slice(&[0.0, 0.0]);
    }
    rustine.k.push(vec![0.0; 9]);
    rustine.k.push(vec![0.0; 9]);
    rustine.b.extend_from_slice(&[0.0, -2.5]);
    rustine.bidir(3, 7, 1.6, 1.2);
    rustine.bidir(3, 8, 1.8, 1.4);
    rustine.bidir(7, 8, 1.8, 1.4);

    let pavage = make_pavage(&ep);
    let bloc = make_bloc_dense(&vraie);
    let ff = make_feedforward(&vraie);

    (
        ep,
        vec![
            ("H_vraie", vraie),
            ("H_clique_vraie", clique_vraie),
            ("H_pavage", pavage),
            ("H_bloc", bloc),
            ("H_feedforward", ff),
            ("H_vraie+rustine", rustine),
        ],
    )
}

// ---------- Épisode 2 : PTGRS-Hier ("(ab)1(cd)2(ab)3(cd)4") ----------
fn build_episode_hier() -> (Episode, Vec<(&'static str, CausalGraph)>) {
    let ep = Episode {
        name: "PTGRS-Hier (\"(ab)1(cd)2(ab)3(cd)4\")",
        bytes: b"(ab)1(cd)2(ab)3(cd)4".to_vec(),
        contexts: vec![(0, 4), (5, 9)], // "(ab)1" et "(cd)2" (mutuellement exclusifs)
    };

    let mut vraie = CausalGraph::new(vec![
        obs_node("(", &ep, b"("), // 0
        obs_node("a", &ep, b"a"), // 1
        obs_node("b", &ep, b"b"), // 2
        obs_node("c", &ep, b"c"), // 3
        obs_node("d", &ep, b"d"), // 4
        obs_node(")", &ep, b")"), // 5
        lat_node("h_ab"),         // 6
        lat_node("h_cd"),         // 7
        lat_node("h_fill"),       // 8
        lat_node("h_frame"),      // 9
    ]);
    vraie.bidir(1, 2, 1.8, 1.4);
    vraie.bidir(3, 4, 1.8, 1.4);
    vraie.set_latent_bias(6, -3.2);
    vraie.bidir(1, 6, 2.2, 1.8);
    vraie.bidir(2, 6, 2.2, 1.8);
    vraie.set_latent_bias(7, -3.2);
    vraie.bidir(3, 7, 2.2, 1.8);
    vraie.bidir(4, 7, 2.2, 1.8);
    // Vraie exclusion mutuelle permise par les contextes locaux
    vraie.bidir(6, 7, -2.0, -2.0);
    // Classe contextuelle h_fill = h_ab U h_cd, couplée au cadre h_frame
    vraie.set_latent_bias(8, -2.6);
    vraie.bidir(6, 8, 2.0, 1.8);
    vraie.bidir(7, 8, 2.0, 1.8);
    vraie.set_latent_bias(9, -4.0);
    vraie.bidir(0, 9, 2.2, 2.2);
    vraie.bidir(8, 9, 2.2, 2.0);
    vraie.bidir(5, 9, 2.2, 2.2);

    let mut rustine = vraie.clone();
    rustine.nodes.push(obs_node("1", &ep, b"1"));
    rustine.nodes.push(lat_node("h_patch"));
    for row in &mut rustine.k {
        row.extend_from_slice(&[0.0, 0.0]);
    }
    rustine.k.push(vec![0.0; 12]);
    rustine.k.push(vec![0.0; 12]);
    rustine.b.extend_from_slice(&[0.0, -2.4]);
    rustine.bidir(5, 10, 1.6, 1.2);
    rustine.bidir(5, 11, 1.8, 1.4);
    rustine.bidir(10, 11, 1.8, 1.4);

    let pavage = make_pavage(&ep);
    let bloc = make_bloc_dense(&vraie);
    let ff = make_feedforward(&vraie);

    (
        ep,
        vec![
            ("H_vraie", vraie),
            ("H_pavage", pavage),
            ("H_bloc", bloc),
            ("H_feedforward", ff),
            ("H_vraie+rustine", rustine),
        ],
    )
}

// ---------- Épisode 3 : PTGRS-Ambig ("ab1ab2bc3bc4abc5abc6") ----------
fn build_episode_ambig() -> (Episode, Vec<(&'static str, CausalGraph)>) {
    let ep = Episode {
        name: "PTGRS-Ambig (\"ab1ab2bc3bc4abc5abc6\")",
        bytes: b"ab1ab2bc3bc4abc5abc6".to_vec(),
        contexts: vec![(0, 2), (6, 8), (12, 15)], // "ab1", "bc3", "abc5"
    };

    let mut vraie = CausalGraph::new(vec![
        obs_node("a", &ep, b"a"), // 0
        obs_node("b", &ep, b"b"), // 1
        obs_node("c", &ep, b"c"), // 2
        lat_node("h_ab"),         // 3
        lat_node("h_bc"),         // 4
        lat_node("h_1=(ab)c"),    // 5
        lat_node("h_2=a(bc)"),    // 6
        lat_node("h_amb"),        // 7
    ]);
    vraie.bidir(0, 1, 1.6, 1.1);
    vraie.bidir(1, 2, 1.1, 1.6);
    vraie.set_latent_bias(3, -3.0);
    vraie.bidir(0, 3, 2.2, 1.8);
    vraie.bidir(1, 3, 2.0, 1.6);
    vraie.set_latent_bias(4, -3.0);
    vraie.bidir(1, 4, 2.0, 1.6);
    vraie.bidir(2, 4, 2.2, 1.8);
    vraie.set_latent_bias(5, -2.8);
    vraie.bidir(3, 5, 2.0, 1.7);
    vraie.bidir(2, 5, 2.0, 1.7);
    vraie.set_latent_bias(6, -2.8);
    vraie.bidir(0, 6, 2.0, 1.7);
    vraie.bidir(4, 6, 2.0, 1.7);
    vraie.set_latent_bias(7, -1.0);
    vraie.bidir(5, 7, 2.4, 1.8);
    vraie.bidir(6, 7, 2.4, 1.8);

    // ATTAQUE 2a : H_sans_meta — garde h_1 et h_2, supprime le méta-nœud h_amb
    let mut sans_meta = CausalGraph::new(vraie.nodes[..7].to_vec());
    for i in 0..7 {
        sans_meta.b[i] = vraie.b[i];
        for j in 0..7 {
            sans_meta.k[i][j] = vraie.k[i][j];
        }
    }

    // ATTAQUE 2b : H_une_deriv — ne garde qu'une seule dérivation h_1=(ab)c (ignore l'ambiguïté)
    let mut une_deriv = CausalGraph::new(vraie.nodes[..6].to_vec());
    for i in 0..6 {
        une_deriv.b[i] = vraie.b[i];
        for j in 0..6 {
            une_deriv.k[i][j] = vraie.k[i][j];
        }
    }

    let mut rustine = vraie.clone();
    rustine.nodes.push(obs_node("5", &ep, b"5"));
    rustine.nodes.push(lat_node("h_patch"));
    for row in &mut rustine.k {
        row.extend_from_slice(&[0.0, 0.0]);
    }
    rustine.k.push(vec![0.0; 10]);
    rustine.k.push(vec![0.0; 10]);
    rustine.b.extend_from_slice(&[0.0, -2.4]);
    rustine.bidir(2, 8, 1.6, 1.2);
    rustine.bidir(2, 9, 1.8, 1.4);
    rustine.bidir(8, 9, 1.8, 1.4);

    let pavage = make_pavage(&ep);
    let bloc = make_bloc_dense(&vraie);
    let ff = make_feedforward(&vraie);

    (
        ep,
        vec![
            ("H_vraie", vraie),
            ("H_sans_meta", sans_meta),
            ("H_une_deriv", une_deriv),
            ("H_pavage", pavage),
            ("H_bloc", bloc),
            ("H_feedforward", ff),
            ("H_vraie+rustine", rustine),
        ],
    )
}

// ============================================================================
// Exécution du banc et affichage tabulaire
// ============================================================================

fn run_episode(ep: &Episode, candidates: &[(&'static str, CausalGraph)]) -> bool {
    println!("========================================================================================================================");
    println!("EPISODE : {} ({} contextes locaux)", ep.name, ep.contexts.len());
    println!("========================================================================================================================");
    println!(
        "{:<16} | {:>5} | {:>5} | {:>6} | {:>6} | {:>6} | {:>7} | {:<5} | {:>5} | {:>9} | {:>6}",
        "Candidat", "V", "G_E+", "phi_s~", "g(phi)", "Phi2,2", "phi_shp", "T*", "R_rel", "J_v2", "r_fork"
    );
    println!(
        "{:-<16}-+-{:-<5}-+-{:-<5}-+-{:-<6}-+-{:-<6}-+-{:-<6}-+-{:-<7}-+-{:-<5}-+-{:-<5}-+-{:-<9}-+-{:-<6}",
        "", "", "", "", "", "", "", "", "", "", ""
    );

    let mut scores: Vec<(&str, EvalReport)> = Vec::new();
    for (name, g) in candidates {
        let rep = evaluate_graph(g, ep);
        println!(
            "{:<16} | {:>5.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>6.3} | {:>7.4} | {:<5} | {:>5.3} | {:>+9.4} | {:>6.3}",
            name,
            rep.veracity,
            rep.gen_excess,
            rep.phi_s_norm,
            rep.gate_phi,
            rep.phi_2_2,
            rep.phi_sharp,
            rep.worst_transform,
            rep.r_rel,
            rep.j_v2,
            rep.max_r_fork
        );
        scores.push((name, rep));
    }

    let j_vraie = scores[0].1.j_v2;
    let (best_rival_name, best_rival_j) = scores[1..]
        .iter()
        .max_by(|a, b| a.1.j_v2.partial_cmp(&b.1.j_v2).unwrap())
        .map(|(n, r)| (*n, r.j_v2))
        .unwrap();
    let passed = j_vraie > best_rival_j && scores[0].1.phi_sharp > 1e-3;
    println!(
        "VERDICT : {} (J(H_vraie) = {:+.4} vs meilleur rival {} = {:+.4}, marge = {:+.4})\n",
        if passed { "PASS" } else { "FAIL" },
        j_vraie,
        best_rival_name,
        best_rival_j,
        j_vraie - best_rival_j
    );
    passed
}

fn main() {
    let episodes = [
        build_episode_seq(),
        build_episode_hier(),
        build_episode_ambig(),
    ];
    let mut all_ok = true;
    for (ep, cands) in &episodes {
        all_ok &= run_episode(ep, cands);
    }
    println!(
        "BILAN GLOBAL DU BANC ADVERSARIAL J_v2 : {}",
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
    fn falsification_all_three_episodes_pass() {
        for (ep, cands) in [
            build_episode_seq(),
            build_episode_hier(),
            build_episode_ambig(),
        ] {
            let r_vraie = evaluate_graph(&cands[0].1, &ep);
            assert!(r_vraie.phi_sharp > 1e-3, "phi_sharp trop faible sur {}", ep.name);
            for (name, g) in &cands[1..] {
                let r_rival = evaluate_graph(g, &ep);
                assert!(
                    r_vraie.j_v2 > r_rival.j_v2,
                    "Faille sur {} : H_vraie ({:+.4}) <= {} ({:+.4})",
                    ep.name,
                    r_vraie.j_v2,
                    name,
                    r_rival.j_v2
                );
            }
        }
    }

    #[test]
    fn feedforward_and_pavage_have_zero_phi_s() {
        let (ep, cands) = build_episode_seq();
        let r_pavage = evaluate_graph(&cands[2].1, &ep);
        let r_ff = evaluate_graph(&cands[4].1, &ep);
        assert!(r_pavage.phi_s_norm < 1e-9);
        assert!(r_pavage.gen_excess < 1e-9);
        assert!((r_pavage.r_rel - 1.0).abs() < 1e-9);
        assert!(r_ff.phi_s_norm < 1e-9);
    }

    #[test]
    fn fork_detector_separates_and_synergy_from_or_ambiguity() {
        let (ep_seq, cands_seq) = build_episode_seq();
        let (ep_amb, cands_amb) = build_episode_ambig();
        let r_seq = evaluate_graph(&cands_seq[0].1, &ep_seq);
        let r_amb = evaluate_graph(&cands_amb[0].1, &ep_amb);
        assert!(r_amb.max_r_fork > 0.85, "r_fork trop bas sur ambiguïté : {}", r_amb.max_r_fork);
        assert!(
            r_amb.max_r_fork > r_seq.max_r_fork + 0.50,
            "r_fork ne sépare pas assez OU ({}) de ET ({})",
            r_amb.max_r_fork,
            r_seq.max_r_fork
        );
    }
}
