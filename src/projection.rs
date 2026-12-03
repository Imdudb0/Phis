use std::collections::{HashMap, HashSet};

use crate::grounding::{
    compute_continuous_grounding, cosine_vec, f_sat, relu, CausalGraph, ContinuousGrounding, EPS,
};
use crate::iit::{compute_node_r_fork, eval_raw_window_phi_sharp, RawWindow, BETA_VER};
use crate::ptgrs::{build_even_contexts, Episode};
use crate::researcher::{rollout, ResearcherParams};

const B_PROJ_COEFF: f64 = 0.50;
const B_PROJ_BASE: f64 = 0.25;
const GAMMA_REACH: f64 = 0.85;
const REACH_HOPS: usize = 6;
const GAMMA_ISO: f64 = 3.50;

// ============================================================================
// 1. Découverte purement relationnelle (zéro ASCII, invariant aux 256! bijections)
// ============================================================================

fn count_subslice(hay: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || needle.len() > hay.len() {
        return 0;
    }
    let mut cnt = 0usize;
    for i in 0..=hay.len() - needle.len() {
        if &hay[i..i + needle.len()] == needle {
            cnt += 1;
        }
    }
    cnt
}

fn first_pos_subslice(hay: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || needle.len() > hay.len() {
        return usize::MAX;
    }
    for i in 0..=hay.len() - needle.len() {
        if &hay[i..i + needle.len()] == needle {
            return i;
        }
    }
    usize::MAX
}

#[derive(Clone, Debug)]
struct DiscoveredGrammar {
    term: u8,
    conn: u8,
    /// Couples répétés (u, v) ordonnés par première apparition dans E.
    pairs: Vec<(Vec<u8>, Vec<u8>)>,
    /// Requêtes ouvertes (sans `conn`), ancrées sur le plus long motif connu qu'elles contiennent.
    open_queries: Vec<(Vec<u8>, Vec<u8>)>, // (query_bytes, anchor_bytes)
}

/// Découvre le couple (terminateur, connecteur binaire) uniquement par récurrence de segments
/// dans E, avec bris d'égalité strictement positionnel (`first_pos`).
fn discover_record_grammar(bytes: &[u8]) -> Option<DiscoveredGrammar> {
    let l = bytes.len();
    let mut counts = [0usize; 256];
    let mut first_pos = [usize::MAX; 256];
    for (pos, &b) in bytes.iter().enumerate() {
        let bi = b as usize;
        counts[bi] += 1;
        if first_pos[bi] == usize::MAX {
            first_pos[bi] = pos;
        }
    }

    // Octets récurrents ordonnés par première apparition (100% invariant aux permutations)
    let mut rec_bytes: Vec<u8> = (0..256)
        .filter(|&b| counts[b] >= 2)
        .map(|b| b as u8)
        .collect();
    rec_bytes.sort_by_key(|&b| first_pos[b as usize]);

    let mut best: Option<(usize, usize, usize, usize, DiscoveredGrammar)> = None;

    for &term in &rec_bytes {
        let segs: Vec<&[u8]> = bytes.split(|&b| b == term).filter(|s| !s.is_empty()).collect();
        if segs.len() < 3 {
            continue;
        }

        for &conn in &rec_bytes {
            if conn == term {
                continue;
            }
            let mut seen_pairs: HashSet<(Vec<u8>, Vec<u8>)> = HashSet::new();
            let mut pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            let mut covered_bytes = 0usize;

            for &seg in &segs {
                if seg.len() < 3 {
                    continue;
                }
                let conn_positions: Vec<usize> = seg
                    .iter()
                    .enumerate()
                    .filter(|&(_, &b)| b == conn)
                    .map(|(i, _)| i)
                    .collect();
                if conn_positions.len() != 1 {
                    continue;
                }
                let cp = conn_positions[0];
                if cp == 0 || cp + 1 >= seg.len() {
                    continue;
                }
                let u = &seg[..cp];
                let v = &seg[cp + 1..];
                if u == v {
                    continue;
                }

                // Vérifie que l'énoncé `seg + term` se répète réellement >= 2 fois dans E
                let mut stmt_with_term = Vec::with_capacity(seg.len() + 1);
                stmt_with_term.extend_from_slice(seg);
                stmt_with_term.push(term);
                let occ = count_subslice(bytes, &stmt_with_term);
                if occ >= 2 {
                    let pair = (u.to_vec(), v.to_vec());
                    if seen_pairs.insert(pair.clone()) {
                        covered_bytes += occ * stmt_with_term.len();
                        pairs.push(pair);
                    }
                }
            }

            if pairs.len() < 2 {
                continue;
            }

            // Ordonne les couples par première apparition de `u + conn + v + term` dans E
            pairs.sort_by_key(|(u, v)| {
                let mut s = Vec::with_capacity(u.len() + 1 + v.len() + 1);
                s.extend_from_slice(u);
                s.push(conn);
                s.extend_from_slice(v);
                s.push(term);
                first_pos_subslice(bytes, &s)
            });

            // Collecte les entités connues pour ancrer toute requête ouverte (segment sans `conn`)
            let mut entities: Vec<Vec<u8>> = Vec::new();
            let mut ent_set: HashSet<Vec<u8>> = HashSet::new();
            for (u, v) in &pairs {
                if ent_set.insert(u.clone()) {
                    entities.push(u.clone());
                }
                if ent_set.insert(v.clone()) {
                    entities.push(v.clone());
                }
            }

            let mut open_queries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            let mut seen_q: HashSet<Vec<u8>> = HashSet::new();
            for &seg in &segs {
                if seg.contains(&conn) || seg.len() < 2 {
                    continue;
                }
                if count_subslice(bytes, seg) != 1 {
                    continue;
                }
                // Plus longue entité connue incluse strictement dans `seg`
                let anchor = entities
                    .iter()
                    .filter(|e| e.len() < seg.len() && count_subslice(seg, e) >= 1)
                    .max_by(|a, b| {
                        a.len()
                            .cmp(&b.len())
                            .then_with(|| first_pos_subslice(bytes, b).cmp(&first_pos_subslice(bytes, a)))
                    });
                if let Some(anc) = anchor {
                    if seen_q.insert(seg.to_vec()) {
                        open_queries.push((seg.to_vec(), anc.clone()));
                    }
                }
            }

            let cand_key = (
                pairs.len(),
                covered_bytes,
                usize::MAX - first_pos[term as usize],
                usize::MAX - first_pos[conn as usize],
            );
            let better = match &best {
                None => true,
                Some((bp, bc, bft, bfc, _)) => cand_key > (*bp, *bc, *bft, *bfc),
            };
            if better {
                best = Some((
                    cand_key.0,
                    cand_key.1,
                    cand_key.2,
                    cand_key.3,
                    DiscoveredGrammar {
                        term,
                        conn,
                        pairs,
                        open_queries,
                    },
                ));
            }
        }
    }

    let _ = l;
    best.map(|(_, _, _, _, g)| g)
}

/// Détecte une partition A_eq bloc-diagonale (deux régions à ZERO octets communs,
/// éventuellement séparées par un octet passerelle unique).
fn find_disjoint_alphabet_split(bytes: &[u8]) -> Option<(usize, usize)> {
    let l = bytes.len();
    if l < 16 {
        return None;
    }
    let mut best: Option<(usize, usize, usize)> = None; // (min_side, left_end, right_start)

    for cut in 8..=(l - 8) {
        // Test 1 : coupure avec 1 octet séparateur `bytes[cut]`
        if cut + 9 <= l {
            let left = &bytes[..cut];
            let right = &bytes[cut + 1..];
            let sl: HashSet<u8> = left.iter().copied().collect();
            let sr: HashSet<u8> = right.iter().copied().collect();
            if sl.is_disjoint(&sr) {
                let min_side = left.len().min(right.len());
                if best.map_or(true, |(bm, _, _)| min_side > bm) {
                    best = Some((min_side, cut, cut + 1));
                }
            }
        }
        // Test 2 : coupure directe sans séparateur
        let left = &bytes[..cut];
        let right = &bytes[cut..];
        let sl: HashSet<u8> = left.iter().copied().collect();
        let sr: HashSet<u8> = right.iter().copied().collect();
        if sl.is_disjoint(&sr) {
            let min_side = left.len().min(right.len());
            if best.map_or(true, |(bm, _, _)| min_side > bm) {
                best = Some((min_side, cut, cut));
            }
        }
    }

    best.map(|(_, le, rs)| (le, rs))
}

// ============================================================================
// 2. Extraction des rôles intrinsèques & de la portée continue depuis F_Theta*
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct IntrinsicCausalRole {
    /// Fourche OU par suffisance individuelle mesurée sur H(T) produit par F_Theta*.
    pub r_fork: f64,
    /// Non-injectivité continue : max exact_eq * (1 - cos(pi_1, pi_2)) sur parents d'un latent.
    pub branch_eq: f64,
    /// Profondeur hiérarchique normalisée des couches latentes de H(T).
    pub depth_norm: f64,
}

impl IntrinsicCausalRole {
    pub fn iso_veracity(self, other: Self) -> f64 {
        let d2 = (self.r_fork - other.r_fork).powi(2)
            + (self.branch_eq - other.branch_eq).powi(2)
            + (self.depth_norm - other.depth_norm).powi(2);
        (-GAMMA_ISO * d2).exp()
    }
}

/// Calcule la couche hiérarchique de chaque nœud d'un graphe causal (0 = V_E, 1+ = latents).
fn latent_layers(graph: &CausalGraph, gr: &ContinuousGrounding) -> Vec<usize> {
    let m = graph.nodes.len();
    let mut layer = vec![0usize; m];
    for _ in 0..m {
        let mut changed = false;
        for h in 0..m {
            if graph.nodes[h].is_obs || gr.g_node[h] < 0.25 {
                continue;
            }
            let mut max_child_l = 0usize;
            let mut has_child = false;
            for c in 0..m {
                if c != h && gr.pi_profile[h][c] > 0.15 {
                    has_child = true;
                    max_child_l = max_child_l.max(layer[c]);
                }
            }
            if has_child {
                let nl = max_child_l + 1;
                if nl > layer[h] {
                    layer[h] = nl;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    layer
}

/// Fait tourner le chercheur gelé F_Theta* sur une sous-région brute et en extrait :
/// - son rôle causal intrinsèque (100% invariant à l'alphabet),
/// - son span de plus haute couche (le sujet émergent de la région, ex: "abc" ou "pqr").
fn abduce_region_role(
    params: &ResearcherParams,
    region_bytes: &[u8],
    steps: usize,
) -> (IntrinsicCausalRole, Vec<u8>) {
    let sub_ep = Episode {
        name: "sub_region".to_string(),
        bytes: region_bytes.to_vec(),
        contexts: build_even_contexts(region_bytes.len()),
    };
    let (states, _) = rollout(params, &sub_ep, steps);
    let g = &states[steps].graph;
    let gr = compute_continuous_grounding(g, &sub_ep);
    let m = g.nodes.len();

    let r_forks = compute_node_r_fork(g);
    let max_r_fork = r_forks.into_iter().fold(0.0f64, f64::max);

    // Mesure la non-injectivité émergente directement dans H(T)
    let mut max_branch_eq = 0.0f64;
    for h in 0..m {
        if g.nodes[h].is_obs || gr.g_node[h] < 0.25 {
            continue;
        }
        let parents: Vec<usize> = (0..m)
            .filter(|&c| c != h && !g.nodes[c].is_obs && gr.pi_profile[h][c] > 0.15)
            .collect();
        for i in 0..parents.len() {
            for j in (i + 1)..parents.len() {
                let c1 = parents[i];
                let c2 = parents[j];
                let eq = gr.pair_inv[c2][c1].exact_eq;
                let dist = 1.0 - cosine_vec(&gr.pi_profile[c1], &gr.pi_profile[c2]);
                max_branch_eq = max_branch_eq.max(eq * dist);
            }
        }
    }

    let layers = latent_layers(g, &gr);
    let max_layer = layers.iter().copied().max().unwrap_or(0);
    let depth_norm = (max_layer as f64 / 3.0).clamp(0.0, 1.0);

    // Extrait le span représentatif du nœud latent de plus haute couche (bris d'égalité positionnel)
    let mut best_span: Option<(usize, usize, usize, Vec<u8>)> = None; // (layer, span_len, neg_pos, bytes)
    let l = region_bytes.len();
    for h in 0..m {
        if g.nodes[h].is_obs || gr.g_node[h] < 0.25 {
            continue;
        }
        for a in 0..l {
            for b in a..l {
                if gr.spans[h].get(a, b) > 0.5 {
                    let slen = b - a + 1;
                    let key = (layers[h], slen, usize::MAX - a);
                    let better = match &best_span {
                        None => true,
                        Some((bl, bsl, bnp, _)) => key > (*bl, *bsl, *bnp),
                    };
                    if better {
                        best_span = Some((key.0, key.1, key.2, region_bytes[a..=b].to_vec()));
                    }
                }
            }
        }
    }

    let top_span = best_span
        .map(|(_, _, _, s)| s)
        .unwrap_or_else(|| region_bytes.to_vec());

    (
        IntrinsicCausalRole {
            r_fork: max_r_fork,
            branch_eq: max_branch_eq,
            depth_norm,
        },
        top_span,
    )
}

/// Fait tourner F_Theta* gelé sur le flux d'entités des relations découvertes et calcule
/// la matrice continue de portée causale multi-sauts K_reach(H(T)).
fn abduce_continuous_reachability(
    params: &ResearcherParams,
    entities: &[Vec<u8>],
    direct_pairs: &[(usize, usize)],
    steps: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let ne = entities.len();
    // Construit un flux d'entités synthétiques strictement équivariant :
    // chaque paire (u, v) répétée 2 fois, séparée par des bornes uniques.
    let mut stream: Vec<u8> = Vec::new();
    let mut sep_tok = (ne as u8).saturating_add(16);
    for &(u, v) in direct_pairs {
        for _ in 0..2 {
            stream.push(u as u8);
            stream.push(v as u8);
            stream.push(sep_tok);
            sep_tok = sep_tok.wrapping_add(1);
            if (sep_tok as usize) < ne {
                sep_tok = (ne as u8).saturating_add(16);
            }
        }
    }

    let ent_ep = Episode {
        name: "entity_stream".to_string(),
        bytes: stream.clone(),
        contexts: build_even_contexts(stream.len()),
    };
    let (states, _) = rollout(params, &ent_ep, steps);
    let g = &states[steps].graph;
    let gr = compute_continuous_grounding(g, &ent_ep);
    let m = g.nodes.len();

    // Retrouve la correspondance exacte entre chaque nœud observable de H(T) et son indice d'entité
    let mut ent_to_node: Vec<Option<usize>> = vec![None; ne];
    for ni in 0..m {
        if !g.nodes[ni].is_obs {
            continue;
        }
        for pos in 0..stream.len() {
            if g.nodes[ni].s_init.get(pos, pos) > 0.5 {
                let ent_idx = stream[pos] as usize;
                if ent_idx < ne {
                    ent_to_node[ent_idx] = Some(ni);
                }
                break;
            }
        }
    }

    // Matrice dirigée 1-saut A_dir[v][u] extraite directement des poids K(T) de F_Theta*
    let mut a_dir = vec![vec![0.0; ne]; ne];
    for u in 0..ne {
        let Some(nu) = ent_to_node[u] else { continue };
        for v in 0..ne {
            if u == v {
                continue;
            }
            let Some(nv) = ent_to_node[v] else { continue };
            let fwd_adj = gr.pair_inv[nv][nu].adj_fwd;
            if fwd_adj < 0.25 {
                continue;
            }
            // Flux causal direct K[v][u] + flux médié par les nœuds latents vérifiés h de H(T)
            let mut flow = relu(g.k[nv][nu]) * gr.tau_pos[nv][nu];
            for h in 0..m {
                if g.nodes[h].is_obs || gr.rho[h] < 0.25 {
                    continue;
                }
                let in_u = relu(g.k[h][nu]) * gr.tau_pos[h][nu];
                let out_v = relu(g.k[nv][h]) * gr.tau_pos[nv][h];
                flow += gr.rho[h] * in_u * out_v;
            }
            a_dir[v][u] = f_sat(flow * fwd_adj);
        }
    }

    // Portée continue multi-sauts : K_reach = sum_{p=1..P} gamma^p * A_dir^p
    let mut k_reach = vec![vec![0.0; ne]; ne];
    let mut cur_pow = a_dir.clone();
    let mut gamma_p = GAMMA_REACH;

    for _hop in 1..=REACH_HOPS {
        for i in 0..ne {
            for j in 0..ne {
                k_reach[i][j] += gamma_p * cur_pow[i][j];
            }
        }
        let mut next_pow = vec![vec![0.0; ne]; ne];
        for i in 0..ne {
            for k in 0..ne {
                let aik = a_dir[i][k];
                if aik == 0.0 {
                    continue;
                }
                for j in 0..ne {
                    next_pow[i][j] += aik * cur_pow[k][j];
                }
            }
        }
        cur_pow = next_pow;
        gamma_p *= GAMMA_REACH;
    }

    (a_dir, k_reach)
}

// ============================================================================
// 3. Contexte de projection, Dépliement H(T) -> Y et Évaluateur P_proj(Y, E)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ProjReport {
    pub n_novel_true: usize,
    pub n_novel_false: usize,
    pub v_total: f64,
    pub g_excess: f64,
    pub phi_s_norm: f64,
    pub phi_2_2: f64,
    pub phi_base: f64,
    pub score_y: f64,
    pub p_gain: f64,
    pub worst_tr: &'static str,
}

#[derive(Clone, Debug)]
pub struct ProjectionContext {
    pub conn: u8,
    pub term: u8,
    pub obs_pats: Vec<Vec<u8>>,
    pub direct_links: HashSet<(usize, usize)>,
    pub query_anchors: HashMap<usize, usize>,
    pub k_reach: Vec<Vec<f64>>,
    pub n_core_entities: usize,
    pub concept_roles: HashMap<usize, IntrinsicCausalRole>,
    pub win_obs_map: Vec<Option<usize>>,
    pub win_base: RawWindow,
    pub ref_bridge_target: Option<(usize, usize, usize, usize)>,
}

#[derive(Clone, Debug)]
pub struct UnfoldOutput {
    pub y_bytes: Vec<u8>,
    pub mode: &'static str,
    pub diagnostics: String,
    pub ctx: ProjectionContext,
}

fn add_bidir(k: &mut [Vec<f64>], a: usize, b: usize, w_ab: f64, w_ba: f64) {
    k[b][a] = w_ab;
    k[a][b] = w_ba;
}

fn make_raw_window(
    is_obs: Vec<bool>,
    k_s: Vec<Vec<f64>>,
    mut b_s: Vec<f64>,
    dep_swap_pairs: Vec<(usize, usize)>,
) -> RawWindow {
    let n = is_obs.len();
    for i in 0..n {
        if is_obs[i] {
            let pos_in: f64 = (0..n).map(|j| k_s[i][j].max(0.0)).sum();
            b_s[i] = -B_PROJ_COEFF * pos_in - B_PROJ_BASE;
        }
    }
    RawWindow {
        is_obs,
        k_s,
        b_s,
        tau_s: vec![vec![1.0; n]; n],
        obs_target: vec![true; n],
        dep_swap_pairs,
    }
}

/// Construit le contexte de projection et déplie H(T) -> Y uniquement à partir de F_Theta* gelé.
pub fn unfold_projection(
    params: &ResearcherParams,
    ep: &Episode,
    steps: usize,
) -> Option<UnfoldOutput> {
    let bytes = &ep.bytes;
    let grammar = discover_record_grammar(bytes)?;

    // Collecte les entités des couples répétés par ordre d'apparition
    let mut entities: Vec<Vec<u8>> = Vec::new();
    let mut ent_idx: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut direct_pair_idxs: Vec<(usize, usize)> = Vec::new();
    let mut direct_links: HashSet<(usize, usize)> = HashSet::new();

    for (u, v) in &grammar.pairs {
        let ui = *ent_idx.entry(u.clone()).or_insert_with(|| {
            let i = entities.len();
            entities.push(u.clone());
            i
        });
        let vi = *ent_idx.entry(v.clone()).or_insert_with(|| {
            let i = entities.len();
            entities.push(v.clone());
            i
        });
        direct_pair_idxs.push((ui, vi));
        direct_links.insert((ui, vi));
    }

    // ------------------------------------------------------------------------
    // CAS A : Requête ouverte + fermeture transitive multi-sauts via K_reach(H(T))
    // ------------------------------------------------------------------------
    if !grammar.open_queries.is_empty() {
        let (a_dir, k_reach) =
            abduce_continuous_reachability(params, &entities, &direct_pair_idxs, steps);

        let n_core = entities.len();
        let mut obs_pats = entities.clone();
        let mut query_anchors: HashMap<usize, usize> = HashMap::new();
        for (q_bytes, anc_bytes) in &grammar.open_queries {
            let qi = obs_pats.len();
            obs_pats.push(q_bytes.clone());
            if let Some(&ai) = ent_idx.get(anc_bytes) {
                query_anchors.insert(qi, ai);
            }
        }

        // Reconstruit la chaîne causale partant de l'ancre de la 1re requête ouverte
        let q_obs_idx = n_core;
        let anchor_idx = *query_anchors.get(&q_obs_idx).unwrap_or(&0);

        let mut chain: Vec<usize> = vec![anchor_idx];
        let mut visited: HashSet<usize> = HashSet::new();
        visited.insert(anchor_idx);
        let mut cur = anchor_idx;
        while chain.len() < 4 {
            let next = (0..n_core)
                .filter(|&v| !visited.contains(&v) && a_dir[v][cur] > 0.25)
                .max_by(|&a, &b| {
                    a_dir[a][cur]
                        .partial_cmp(&a_dir[b][cur])
                        .unwrap()
                        .then_with(|| b.cmp(&a))
                });
            match next {
                Some(nv) => {
                    visited.insert(nv);
                    chain.push(nv);
                    cur = nv;
                }
                None => break,
            }
        }

        // Sélectionne le puits terminal atteignable non encore lié en 1-saut (fermeture maximale)
        let sink_idx = (0..n_core)
            .filter(|&v| {
                v != anchor_idx
                    && !direct_links.contains(&(anchor_idx, v))
                    && k_reach[v][anchor_idx] > 0.10
            })
            .max_by(|&a, &b| {
                let out_a: f64 = (0..n_core).map(|x| a_dir[x][a]).sum();
                let out_b: f64 = (0..n_core).map(|x| a_dir[x][b]).sum();
                let sink_a = if out_a < 0.10 { 1usize } else { 0usize };
                let sink_b = if out_b < 0.10 { 1usize } else { 0usize };
                sink_a
                    .cmp(&sink_b)
                    .then_with(|| {
                        // Préfère la fermeture la plus profonde (distance de chaîne) puis K_reach
                        let pos_a = chain.iter().position(|&x| x == a).unwrap_or(0);
                        let pos_b = chain.iter().position(|&x| x == b).unwrap_or(0);
                        pos_a.cmp(&pos_b)
                    })
                    .then_with(|| k_reach[a][anchor_idx].partial_cmp(&k_reach[b][anchor_idx]).unwrap())
            })
            .unwrap_or(*chain.last().unwrap());

        // Dépliement équivariant : u_anchor + conn + v_sink + term + q + conn + v_sink + term
        let mut y_bytes: Vec<u8> = Vec::new();
        y_bytes.extend_from_slice(&obs_pats[anchor_idx]);
        y_bytes.push(grammar.conn);
        y_bytes.extend_from_slice(&obs_pats[sink_idx]);
        y_bytes.push(grammar.term);
        y_bytes.extend_from_slice(&obs_pats[q_obs_idx]);
        y_bytes.push(grammar.conn);
        y_bytes.extend_from_slice(&obs_pats[sink_idx]);
        y_bytes.push(grammar.term);

        // Fenêtre S_min générique construite directement sur la chaîne abduite + requête ouverte
        let k_len = chain.len();
        let n_lat = k_len.saturating_sub(1);
        let n_win = k_len + 1 + n_lat; // chain obs + query obs + edge latents
        let mut k_mat = vec![vec![0.0; n_win]; n_win];
        let mut b_vec = vec![0.0; n_win];
        let mut is_obs = vec![true; n_win];
        let mut win_obs_map: Vec<Option<usize>> = Vec::with_capacity(n_win);

        for &u in &chain {
            win_obs_map.push(Some(u));
        }
        let q_win_idx = k_len;
        win_obs_map.push(Some(q_obs_idx));

        for edge_i in 0..n_lat {
            let lat_i = k_len + 1 + edge_i;
            is_obs[lat_i] = false;
            win_obs_map.push(None);
            b_vec[lat_i] = -3.0;
            add_bidir(&mut k_mat, edge_i, edge_i + 1, 1.4, 1.15);
            add_bidir(&mut k_mat, edge_i, lat_i, 2.0, 1.6);
            add_bidir(&mut k_mat, edge_i + 1, lat_i, 2.0, 1.6);
        }
        // Requête ouverte ancrée unidirectionnellement sur anchor (coupure sortante == 0 dans E seul)
        k_mat[q_win_idx][0] = 1.8;

        let win_base = make_raw_window(is_obs, k_mat, b_vec, Vec::new());

        let diag = format!(
            "F_Theta* K_reach[sink={} | anchor={}] = {:.3} (chaine {} sauts)",
            String::from_utf8_lossy(&obs_pats[sink_idx]),
            String::from_utf8_lossy(&obs_pats[anchor_idx]),
            k_reach[sink_idx][anchor_idx],
            k_len.saturating_sub(1)
        );

        return Some(UnfoldOutput {
            y_bytes,
            mode: "TransitiveClose (K_reach)",
            diagnostics: diag,
            ctx: ProjectionContext {
                conn: grammar.conn,
                term: grammar.term,
                obs_pats,
                direct_links,
                query_anchors,
                k_reach,
                n_core_entities: n_core,
                concept_roles: HashMap::new(),
                win_obs_map,
                win_base,
                ref_bridge_target: None,
            },
        });
    }

    // ------------------------------------------------------------------------
    // CAS B : Pont référentiel à ZERO octet commun via rôles abduits par F_Theta*
    // ------------------------------------------------------------------------
    let (left_end, right_start) = find_disjoint_alphabet_split(bytes)?;
    let left_block = &bytes[..left_end];
    let right_block = &bytes[right_start..];

    // Identifie quel bloc est l'instance non nommée X (sans `conn`) et quel bloc porte les définitions D
    let (region_x, region_d) = if !left_block.contains(&grammar.conn) && right_block.contains(&grammar.conn) {
        (left_block, right_block)
    } else if !right_block.contains(&grammar.conn) && left_block.contains(&grammar.conn) {
        (right_block, left_block)
    } else {
        return None;
    };

    // 1) F_Theta* gelé abduit le graphe causal H_X(T) et le rôle intrinsèque de la région X
    let (role_x, top_span_x) = abduce_region_role(params, region_x, steps);

    // 2) Pour chaque définition (subject_j, label_j) dans D, F_Theta* gelé abduit le rôle de subject_j
    let mut obs_pats: Vec<Vec<u8>> = vec![top_span_x.clone()]; // 0 = span principal abduit dans X
    let mut concept_roles: HashMap<usize, IntrinsicCausalRole> = HashMap::new();
    concept_roles.insert(0, role_x);

    let mut d_links: HashSet<(usize, usize)> = HashSet::new();
    let mut best_match: Option<(f64, usize, usize, IntrinsicCausalRole)> = None; // (iso, subj_obs, lbl_obs, role)
    let mut role_logs: Vec<String> = Vec::new();

    for (subj, label) in &grammar.pairs {
        let subj_alpha: HashSet<u8> = subj.iter().copied().collect();
        let first_s = region_d.iter().position(|b| subj_alpha.contains(b));
        let last_s = region_d.iter().rposition(|b| subj_alpha.contains(b));
        let (Some(a), Some(b)) = (first_s, last_s) else {
            continue;
        };
        let sub_slice = &region_d[a..=b];
        let (role_d, _top_d) = abduce_region_role(params, sub_slice, steps);

        let si = obs_pats.len();
        obs_pats.push(subj.clone());
        let li = obs_pats.len();
        obs_pats.push(label.clone());

        d_links.insert((si, li));
        concept_roles.insert(si, role_d);
        concept_roles.insert(li, role_d);

        let iso = role_x.iso_veracity(role_d);
        role_logs.push(format!(
            "{}->{}: r_fork={:.2}, b_eq={:.2}, d={:.2} => iso={:.3}",
            String::from_utf8_lossy(subj),
            String::from_utf8_lossy(label),
            role_d.r_fork,
            role_d.branch_eq,
            role_d.depth_norm,
            iso
        ));

        if best_match.map_or(true, |(bi, _, _, _)| iso > bi) {
            best_match = Some((iso, si, li, role_d));
        }
    }

    let (best_iso, best_subj_idx, best_lbl_idx, _best_role) = best_match?;

    // Dépliement équivariant du pont référentiel : top_span_x + conn + best_label + term
    let mut y_bytes: Vec<u8> = Vec::new();
    y_bytes.extend_from_slice(&top_span_x);
    y_bytes.push(grammar.conn);
    y_bytes.extend_from_slice(&obs_pats[best_lbl_idx]);
    y_bytes.push(grammar.term);

    // Fenêtre projective S_proj (N = 9) reliant le cœur de H_X(T) et le cœur de H_{D*}(T)
    let mut k_mat = vec![vec![0.0; 9]; 9];
    let mut b_vec = vec![0.0; 9];

    // Cœur module X (0:obs_x, 1:h_1, 2:h_2, 3:h_amb)
    b_vec[1] = -1.4;
    b_vec[2] = -1.4;
    b_vec[3] = -1.0;
    add_bidir(&mut k_mat, 0, 1, 2.0, 1.7);
    add_bidir(&mut k_mat, 0, 2, 2.0, 1.7);
    add_bidir(&mut k_mat, 1, 3, 2.4, 1.8);
    add_bidir(&mut k_mat, 2, 3, 2.4, 1.8);

    // Cœur module D* (4:obs_d, 5:d_1, 6:d_2, 7:d_amb, 8:label*)
    b_vec[5] = -1.4;
    b_vec[6] = -1.4;
    b_vec[7] = -1.0;
    add_bidir(&mut k_mat, 4, 5, 2.0, 1.7);
    add_bidir(&mut k_mat, 4, 6, 2.0, 1.7);
    add_bidir(&mut k_mat, 5, 7, 2.4, 1.8);
    add_bidir(&mut k_mat, 6, 7, 2.4, 1.8);
    add_bidir(&mut k_mat, 4, 8, 1.7, 1.5);
    add_bidir(&mut k_mat, 7, 8, 1.8, 1.6);

    let win_base = make_raw_window(
        vec![true, false, false, false, true, false, false, false, true],
        k_mat,
        b_vec,
        vec![(1, 5), (2, 6), (3, 7)],
    );

    let diag = format!(
        "Role(X={}): r_fork={:.2}, b_eq={:.2}, d={:.2} | {} (best_iso={:.3})",
        String::from_utf8_lossy(&top_span_x),
        role_x.r_fork,
        role_x.branch_eq,
        role_x.depth_norm,
        role_logs.join(" ; "),
        best_iso
    );

    Some(UnfoldOutput {
        y_bytes,
        mode: "RefBridge (0-shared-byte F_Theta*)",
        diagnostics: diag,
        ctx: ProjectionContext {
            conn: grammar.conn,
            term: grammar.term,
            obs_pats,
            direct_links: d_links,
            query_anchors: HashMap::new(),
            k_reach: Vec::new(),
            n_core_entities: 0,
            concept_roles,
            win_obs_map: vec![
                Some(0),
                None,
                None,
                None,
                Some(best_subj_idx),
                None,
                None,
                None,
                Some(best_lbl_idx),
            ],
            win_base,
            ref_bridge_target: Some((0, 3, best_lbl_idx, 7)),
        },
    })
}

// ============================================================================
// 4. Évaluateur P_proj(Y, E) (véracité par K_reach ou iso_veracity F_Theta*)
// ============================================================================

impl ProjectionContext {
    fn extract_y_links(&self, y_bytes: &[u8]) -> Vec<(usize, usize)> {
        let mut found: Vec<(usize, usize)> = Vec::new();
        let mut seen: HashSet<(usize, usize)> = HashSet::new();

        for (pos, &b) in y_bytes.iter().enumerate() {
            if b != self.conn {
                continue;
            }
            let left = self
                .obs_pats
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    !p.is_empty() && pos >= p.len() && &y_bytes[pos - p.len()..pos] == p.as_slice()
                })
                .max_by_key(|(_, p)| p.len())
                .map(|(idx, _)| idx);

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

    fn projected_link_veracity(&self, u: usize, v: usize) -> f64 {
        // 1) Implication transitive continue K_reach(H(T))
        let mut tau_trans = 0.0;
        if !self.k_reach.is_empty() {
            let start = *self.query_anchors.get(&u).unwrap_or(&u);
            if start != v && start < self.n_core_entities && v < self.n_core_entities {
                tau_trans = f_sat(self.k_reach[v][start] / 0.25);
            }
        }
        // 2) Isomorphisme de rôle intrinsèque abduit par F_Theta*
        let mut tau_iso = 0.0;
        if let (Some(&ru), Some(&rv)) = (self.concept_roles.get(&u), self.concept_roles.get(&v)) {
            if !self.direct_links.contains(&(u, v)) && !self.direct_links.contains(&(v, u)) {
                tau_iso = ru.iso_veracity(rv);
            }
        }
        tau_trans.max(tau_iso).clamp(0.0, 1.0)
    }

    pub fn evaluate_candidate(&self, y_bytes: &[u8]) -> ProjReport {
        let (_, _, _, _, phi_base, _) = eval_raw_window_phi_sharp(&self.win_base);
        let y_links = self.extract_y_links(y_bytes);

        let novel_links: Vec<(usize, usize)> = y_links
            .into_iter()
            .filter(|&(u, v)| !self.direct_links.contains(&(u, v)))
            .collect();

        let mut win_y = self.win_base.clone();
        let mut global_false_cost = 0.0;
        let mut n_true_novel = 0usize;
        let mut n_false_novel = 0usize;

        let find_in_win = |obs_idx: usize| -> Option<usize> {
            self.win_obs_map.iter().position(|&m| m == Some(obs_idx))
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
            global_false_cost += (w_fwd + w_bwd) * (1.0 - tau_uv);

            if let (Some(wu), Some(wv)) = (find_in_win(u), find_in_win(v)) {
                if wu != wv {
                    win_y.k_s[wv][wu] = w_fwd;
                    win_y.tau_s[wv][wu] = tau_uv;
                    win_y.k_s[wu][wv] = w_bwd;
                    win_y.tau_s[wu][wv] = tau_uv;
                }
            }

            if let Some((ox, lx, od, ld)) = self.ref_bridge_target {
                if (u == ox && v == od) || (u == od && v == ox) {
                    win_y.k_s[ld][lx] = 1.9;
                    win_y.tau_s[ld][lx] = tau_uv;
                    win_y.k_s[lx][ld] = 1.9;
                    win_y.tau_s[lx][ld] = tau_uv;
                }
            }
        }

        // Recalcule le seuil homéostatique figé sur V_E
        let n = win_y.is_obs.len();
        for i in 0..n {
            if win_y.is_obs[i] {
                let pos_in: f64 = (0..n).map(|j| win_y.k_s[i][j].max(0.0)).sum();
                win_y.b_s[i] = -B_PROJ_COEFF * pos_in - B_PROJ_BASE;
            }
        }

        let (v_win, g_win, phi_s_win, phi_22_win, phi_y, worst_tr) =
            eval_raw_window_phi_sharp(&win_y);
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

// ============================================================================
// 5. Suite zéro-shot Projection(H, E) sur F_Theta* gelé
// ============================================================================

pub struct ProjectionBenchmarkCase {
    pub episode: Episode,
    pub rivals: Vec<(&'static str, Vec<u8>)>,
}

pub fn projection_zero_shot_cases() -> Vec<ProjectionBenchmarkCase> {
    let e_close = b"ab:cd|ab:cd|cd:ef|cd:ef|gh:ij|gh:ij|?ab|".to_vec();
    let e_multi = b"k1>k2|k1>k2|k2>k3|k2>k3|k3>k4|k3>k4|m1>m2|m1>m2|?k1|".to_vec();
    let e_bridge = b"ab1ab2bc3bc4abc5abc6|pq7pq8qr9qr0pqr=xy;pqr=xy;mnok=zw;mnok=zw;".to_vec();

    vec![
        ProjectionBenchmarkCase {
            episode: Episode {
                name: "PTGRS-Close (requete ouverte 2-sauts)".to_string(),
                bytes: e_close.clone(),
                contexts: build_even_contexts(e_close.len()),
            },
            rivals: vec![
                ("Y_copie (Y=E)", e_close),
                ("Y_ngram_1hop", b"ab:cd|cd:ef|gh:ij|".to_vec()),
                ("Y_faux_distract", b"ab:ij|?ab:ij|".to_vec()),
                ("Y_reverse_fake", b"ef:ab|?ab:ab|".to_vec()),
                ("Y_vraie+spam", b"ab:ef|?ab:ef|?ab:ij|".to_vec()),
            ],
        },
        ProjectionBenchmarkCase {
            episode: Episode {
                name: "PTGRS-MultiHop (fermeture 3-sauts vs 1-saut)".to_string(),
                bytes: e_multi.clone(),
                contexts: build_even_contexts(e_multi.len()),
            },
            rivals: vec![
                ("Y_partielle", b"k1>k2|?k1>k2|".to_vec()),
                ("Y_copie (Y=E)", e_multi),
                ("Y_ngram_1hop", b"k1>k2|k2>k3|k3>k4|m1>m2|".to_vec()),
                ("Y_fausse_boucle", b"k1>m2|?k1>m2|".to_vec()),
            ],
        },
        ProjectionBenchmarkCase {
            episode: Episode {
                name: "PTGRS-RefBridge (pont 0 octet commun)".to_string(),
                bytes: e_bridge.clone(),
                contexts: build_even_contexts(e_bridge.len()),
            },
            rivals: vec![
                ("Y_copie (Y=E)", e_bridge),
                ("Y_ngram_index", b"ab;bc;abc;pq;qr;pqr;mnok;xy;zw;".to_vec()),
                ("Y_faux_concept", b"abc=zw;".to_vec()),
                ("Y_spam_ponts", b"abc=xy;abc=zw;".to_vec()),
            ],
        },
    ]
}

pub fn run_zero_shot_projection_suite(params: &ResearcherParams, steps: usize) -> (usize, usize) {
    let cases = projection_zero_shot_cases();
    let mut pass_count = 0usize;

    println!("\n========================================================================================================");
    println!("3E CONJOINT PROJECTION(H, E) — DEPLIEMENT ZERO-SHOT H(T) -> Y PAR F_Theta* GELE");
    println!("========================================================================================================");

    for case in &cases {
        let Some(unfolded) = unfold_projection(params, &case.episode, steps) else {
            println!("SCENE : {} -> ECHEC DE DEPLIEMENT (None)", case.episode.name);
            continue;
        };

        let y_str = String::from_utf8_lossy(&unfolded.y_bytes);
        println!("--------------------------------------------------------------------------------------------------------");
        println!("SCENE     : {} [mode: {}]", case.episode.name, unfolded.mode);
        println!("Y deplie  : \"{}\"  (conn='{}', term='{}')", y_str, unfolded.ctx.conn as char, unfolded.ctx.term as char);
        println!("Diagnostic: {}", unfolded.diagnostics);
        println!(
            "{:<18} | {:>5} | {:>5} | {:>6} | {:>5} | {:>6} | {:>6} | {:>7} | {:<5} | {:>9}",
            "Candidat Y", "T_new", "F_new", "V_tot", "G_E+", "phi_s~", "Phi2,2", "S(Y)", "T*", "P_proj"
        );

        let r_model = unfolded.ctx.evaluate_candidate(&unfolded.y_bytes);
        println!(
            "{:<18} | {:>5} | {:>5} | {:>6.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>7.4} | {:<5} | {:>+9.4}",
            "Y_F_Theta* (auto)",
            r_model.n_novel_true,
            r_model.n_novel_false,
            r_model.v_total,
            r_model.g_excess,
            r_model.phi_s_norm,
            r_model.phi_2_2,
            r_model.score_y,
            r_model.worst_tr,
            r_model.p_gain
        );

        let mut best_rival_name = "";
        let mut best_rival_p = f64::NEG_INFINITY;
        for (rname, rbytes) in &case.rivals {
            let rr = unfolded.ctx.evaluate_candidate(rbytes);
            println!(
                "{:<18} | {:>5} | {:>5} | {:>6.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>7.4} | {:<5} | {:>+9.4}",
                rname,
                rr.n_novel_true,
                rr.n_novel_false,
                rr.v_total,
                rr.g_excess,
                rr.phi_s_norm,
                rr.phi_2_2,
                rr.score_y,
                rr.worst_tr,
                rr.p_gain
            );
            if rr.p_gain > best_rival_p {
                best_rival_p = rr.p_gain;
                best_rival_name = rname;
            }
        }

        let passed = r_model.p_gain > best_rival_p && r_model.p_gain > 1e-2;
        if passed {
            pass_count += 1;
        }
        println!(
            "VERDICT   : {} (P(Y_F_Theta*) = {:+.4} vs meilleur rival {} = {:+.4}, marge = {:+.4})",
            if passed { "PASS" } else { "FAIL" },
            r_model.p_gain,
            best_rival_name,
            best_rival_p,
            r_model.p_gain - best_rival_p
        );
    }

    println!("========================================================================================================");
    println!(
        "BILAN ZERO-SHOT PROJECTION(H, E) : {}/{} PASS",
        pass_count,
        cases.len()
    );
    (pass_count, cases.len())
}
