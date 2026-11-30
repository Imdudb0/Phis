#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use crate::hypothesis_graph::{
    AddNodeKind, Block, Edge, EdgeKind, ForwardAction, HypothesisGraph, NodeId, NodeKind, RelId,
};
use crate::projector::{
    ObsEdge, ObservationGraph, ProjectionOutcome, ProjectorConfig, ResidualGraph, ResidualWeights,
    TerminationReason, compute_residual, project_and_residual,
};
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParsimonyWeights {
    pub conc_node: f64,
    pub var_node: f64,
    pub rule_hub: f64,
    pub membership_edge: f64,
    pub struct_edge: f64,
    pub same_as_edge: f64,
    pub orphan_node: f64,
    pub skipped_rule: f64,
}
impl Default for ParsimonyWeights {
    fn default() -> Self {
        Self {
            conc_node: 1.0,
            var_node: 0.45,
            rule_hub: 0.5,
            membership_edge: 0.2,
            struct_edge: 0.35,
            same_as_edge: 0.15,
            orphan_node: 1.5,
            skipped_rule: 1.5,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefutationConfig {
    pub alpha: f64,
    pub beta: f64,
    pub lambda: f64,
    pub mask_weight: f64,
    pub ablation_weight: f64,
    pub parasitic_rule_penalty: f64,
    pub dead_element_penalty: f64,
    pub non_normal_penalty: f64,
    pub max_masks: usize,
    pub mask_radius: usize,
    pub ablation_epsilon: f64,
    pub parsimony: ParsimonyWeights,
    pub projector_cfg: ProjectorConfig,
    pub residual_weights: ResidualWeights,
    pub non_generative_penalty: f64,
}

impl Default for RefutationConfig {
    fn default() -> Self {
        Self {
            alpha: 2.5,
            beta: 9.0,
            lambda: 0.15,
            mask_weight: 0.55,
            ablation_weight: 0.45,
            parasitic_rule_penalty: 0.15, // beta * 0.15 = -1.5 par règle parasite (au lieu de -6.0)
            dead_element_penalty: 0.5,    // détruit les spaghettis sans terrifier les règles naissantes
            non_normal_penalty: 0.3,      // beta * 0.3 = -3.0 (au lieu de -10.0)
            max_masks: 8,
            mask_radius: 0,
            ablation_epsilon: 1e-6,
            parsimony: ParsimonyWeights::default(),
            projector_cfg: ProjectorConfig::default(),
            residual_weights: ResidualWeights {
                conflict_node: 2.2,
                ..ResidualWeights::default()
            },
            non_generative_penalty: 3.5,
        }
    }
}
fn count_refuted_elements(h: &HypothesisGraph, rule_reports: &[RuleAblationReport]) -> usize {
    let bad_rules: BTreeSet<NodeId> = rule_reports
        .iter()
        .filter(|r| r.status != RuleStatus::Necessary)
        .map(|r| r.rule_node)
        .collect();
    let mut bad_nodes: BTreeSet<NodeId> = bad_rules.clone();
    for v in 1..h.node_count() {
        if let Some(r) = h.owner_rule(v) {
            if bad_rules.contains(&r) {
                bad_nodes.insert(v);
            }
        } else if h.total_degree(v) == 0 {
            bad_nodes.insert(v);
        }
    }
    let bad_edges = h
        .edges()
        .iter()
        .filter(|e| bad_nodes.contains(&e.src) || bad_nodes.contains(&e.dst))
        .count();
    bad_nodes.len() + bad_edges
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleStatus {
    Necessary,
    Parasitic,
    MalformedOrSkipped,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuleAblationReport {
    pub rule_node: NodeId,
    pub status: RuleStatus,
    pub delta_residual: f64,
    pub necessity_score: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct RefutationReport {
    pub outcome: ProjectionOutcome,
    pub residual: ResidualGraph,
    pub mask_score: f64,
    pub masks_tested: usize,
    pub ablation_score: f64,
    pub rule_reports: Vec<RuleAblationReport>,
    pub structural_complexity: f64,
    pub stab_ref: f64,
    pub log_phi_sharp: f64,
    pub phi_sharp: f64,
}
impl RefutationReport {
    pub fn nogood_rule_nodes(&self) -> Vec<NodeId> {
        self.rule_reports
            .iter()
            .filter(|r| r.status != RuleStatus::Necessary)
            .map(|r| r.rule_node)
            .collect()
    }
    pub fn necessary_rule_count(&self) -> usize {
        self.rule_reports
            .iter()
            .filter(|r| r.status == RuleStatus::Necessary)
            .count()
    }
    pub fn parasitic_rule_count(&self) -> usize {
        self.rule_reports
            .iter()
            .filter(|r| r.status != RuleStatus::Necessary)
            .count()
    }
}
pub fn evaluate_phi_sharp(
    h: &HypothesisGraph,
    obs: &ObservationGraph,
    cfg: RefutationConfig,
) -> RefutationReport {
    let (outcome, residual) =
        project_and_residual(h, obs, cfg.projector_cfg, cfg.residual_weights);
    let (mask_score, masks_tested) = evaluate_masked_reconstruction(obs, &outcome, cfg);
    let (ablation_score, rule_reports) = evaluate_rule_ablations(h, obs, residual.norm, cfg);
    let structural_complexity =
        compute_structural_complexity(h, outcome.skipped_rules, cfg.parsimony);
    let parasitic_count = rule_reports
        .iter()
        .filter(|r| r.status != RuleStatus::Necessary)
        .count();
    let term_penalty = if outcome.termination == TerminationReason::NormalForm {
        0.0
    } else {
        cfg.non_normal_penalty
    };
    let positive_stab = cfg.mask_weight * mask_score + cfg.ablation_weight * ablation_score;
    let fidelity_gate = 1.0 / (1.0 + residual.norm);
    let stab_ref = fidelity_gate * positive_stab
        - (parasitic_count as f64) * cfg.parasitic_rule_penalty
        - term_penalty;
    let refuted_elems = count_refuted_elements(h, &rule_reports);
    let max_eff_res = 2.0 * (obs.node_count() + obs.edge_count()).max(1) as f64 + 4.0;
    let effective_res = residual.norm.min(max_eff_res);
    let non_gen_pen = if outcome.steps_executed == 0 {
        cfg.non_generative_penalty
    } else {
        0.0
    };
    let log_phi_sharp = -cfg.alpha * effective_res
        + cfg.beta * stab_ref
        - cfg.lambda * structural_complexity
        - cfg.dead_element_penalty * (refuted_elems as f64)
        - non_gen_pen;
    let phi_sharp = log_phi_sharp.clamp(-500.0, 500.0).exp();
    RefutationReport {
        outcome,
        residual,
        mask_score,
        masks_tested,
        ablation_score,
        rule_reports,
        structural_complexity,
        stab_ref,
        log_phi_sharp,
        phi_sharp,
    }
}
pub fn compute_structural_complexity(
    h: &HypothesisGraph,
    skipped_rules: usize,
    w: ParsimonyWeights,
) -> f64 {
    // Un VAR n'est une vraie abstraction que si sa classe SameAs traverse LHS <-> RHS.
    let mut projected_vars: BTreeSet<NodeId> = BTreeSet::new();
    let mut same_adj: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for &edge in h.edges() {
        if edge.kind == EdgeKind::SameAs {
            same_adj.entry(edge.src).or_default().push(edge.dst);
            same_adj.entry(edge.dst).or_default().push(edge.src);
        }
    }
    let mut visited_var = vec![false; h.node_count()];
    for v in 1..h.node_count() {
        if h.nodes()[v] != NodeKind::Var || visited_var[v] {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        let mut in_lhs = false;
        let mut in_rhs = false;
        visited_var[v] = true;
        queue.push_back(v);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            match h.membership(u) {
                Some(Block::RuleLhs(_)) => in_lhs = true,
                Some(Block::RuleRhs(_)) => in_rhs = true,
                _ => {}
            }
            if let Some(nbs) = same_adj.get(&u) {
                for &nb in nbs {
                    if !visited_var[nb] {
                        visited_var[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }
        if in_lhs && in_rhs {
            projected_vars.extend(comp);
        }
    }

    let mut complexity = 0.0;
    for (v, &kind) in h.nodes().iter().enumerate().skip(1) {
        complexity += match kind {
            NodeKind::Conc(_) => w.conc_node,
            NodeKind::Var => {
                if projected_vars.contains(&v) {
                    w.var_node
                } else {
                    4.0
                }
            }
            NodeKind::Rule => w.rule_hub,
            NodeKind::Seed => 0.0,
        };
        if h.total_degree(v) == 0 {
            complexity += w.orphan_node;
        }
    }
    for &edge in h.edges() {
        complexity += match edge.kind {
            EdgeKind::InSeed | EdgeKind::InLhs | EdgeKind::InRhs => w.membership_edge,
            EdgeKind::Struct(_) => w.struct_edge,
            EdgeKind::SameAs => w.same_as_edge,
        };
    }
    complexity += (skipped_rules as f64) * w.skipped_rule;
    complexity
}
fn evaluate_masked_reconstruction(
    obs: &ObservationGraph,
    outcome: &ProjectionOutcome,
    cfg: RefutationConfig,
) -> (f64, usize) {
    let pred = &outcome.predicted;
    let from_rule = &outcome.node_origin_from_rule;
    let n_obs = obs.node_count();
    if n_obs == 0 {
        let score = if pred.node_count() == 0 { 1.0 } else { 0.0 };
        return (score, 0);
    }
    // Une copie verbatim (aucune règle exécutée) n'a aucune générativité causale.
    if outcome.steps_executed == 0 || !from_rule.iter().any(|&b| b) {
        return (0.0, 0);
    }
    if n_obs == 1 || cfg.max_masks == 0 {
        let res = compute_residual(obs, pred, cfg.residual_weights);
        let score = if res.is_zero() { 1.0 } else { 0.0 };
        return (score, 0);
    }
    if pred.node_count() == 0 {
        return (0.0, n_obs.min(cfg.max_masks));
    }
    let mut obs_out: Vec<Vec<(NodeId, RelId)>> = vec![Vec::new(); n_obs];
    let mut obs_in: Vec<Vec<(NodeId, RelId)>> = vec![Vec::new(); n_obs];
    for &e in &obs.edges {
        obs_out[e.src].push((e.dst, e.rel));
        obs_in[e.dst].push((e.src, e.rel));
    }
    let mask_count = n_obs.min(cfg.max_masks);
    let mut centers = Vec::with_capacity(mask_count);
    for k in 0..mask_count {
        centers.push((k * n_obs) / mask_count);
    }
    let mut total_score = 0.0;
    let mut tested = 0usize;
    for center in centers {
        let masked = collect_masked_region(center, n_obs, &obs_out, &obs_in, cfg.mask_radius);
        if masked.is_empty() || masked.len() >= n_obs {
            continue;
        }
        let score = score_single_mask(
            obs,
            pred,
            from_rule,
            center,
            &masked,
            &obs_out,
            &obs_in,
            cfg.residual_weights,
        );
        total_score += score;
        tested += 1;
    }
    if tested == 0 {
        (0.0, 0)
    } else {
        (total_score / (tested as f64), tested)
    }
}

#[allow(clippy::too_many_arguments)]
fn score_single_mask(
    obs: &ObservationGraph,
    pred: &ObservationGraph,
    from_rule: &[bool],
    center: NodeId,
    masked: &BTreeSet<NodeId>,
    obs_out: &[Vec<(NodeId, RelId)>],
    obs_in: &[Vec<(NodeId, RelId)>],
    weights: ResidualWeights,
) -> f64 {
    let n_obs = obs.node_count();
    let n_pred = pred.node_count();
    let mut pred_out: Vec<Vec<(NodeId, RelId)>> = vec![Vec::new(); n_pred];
    let mut pred_in: Vec<Vec<(NodeId, RelId)>> = vec![Vec::new(); n_pred];
    for &e in &pred.edges {
        pred_out[e.src].push((e.dst, e.rel));
        pred_in[e.dst].push((e.src, e.rel));
    }
    let mut best_map = align_visible_fallback(obs, pred, masked, obs_out, obs_in, weights);
    let mut best_blind_cost = blind_alignment_cost(obs, pred, masked, &best_map, weights);
    if (!obs_out[center].is_empty() || !obs_in[center].is_empty()) && best_blind_cost > 0.0 {
        for cand in 0..n_pred {
            let map = propagate_blind_from_hole(
                obs, pred, center, cand, masked, obs_out, obs_in, &pred_out, &pred_in,
            );
            let cost = blind_alignment_cost(obs, pred, masked, &map, weights);
            if cost < best_blind_cost - 1e-12 {
                best_blind_cost = cost;
                best_map = map;
                if best_blind_cost == 0.0 {
                    break;
                }
            }
        }
    }
    let mut total_items = 0usize;
    let mut correct_items = 0usize;
    for &w in masked {
        total_items += 1;
        if let Some(pw) = best_map[w] {
            if pred.nodes[pw] == obs.nodes[w] && from_rule.get(pw).copied().unwrap_or(false) {
                correct_items += 1;
            }
        }
    }
    for &e in &obs.edges {
        if masked.contains(&e.src) || masked.contains(&e.dst) {
            total_items += 1;
            if let (Some(ps), Some(pd)) = (best_map[e.src], best_map[e.dst]) {
                let rule_backed = from_rule.get(ps).copied().unwrap_or(false)
                    || from_rule.get(pd).copied().unwrap_or(false);
                if rule_backed && pred.edges.contains(&ObsEdge::new(ps, pd, e.rel)) {
                    correct_items += 1;
                }
            }
        }
    }
    if total_items == 0 {
        1.0
    } else {
        (correct_items as f64) / (total_items as f64)
    }
}
fn collect_masked_region(
    center: NodeId,
    n_obs: usize,
    obs_out: &[Vec<(NodeId, RelId)>],
    obs_in: &[Vec<(NodeId, RelId)>],
    radius: usize,
) -> BTreeSet<NodeId> {
    let mut masked = BTreeSet::new();
    let mut queue = VecDeque::new();
    masked.insert(center);
    queue.push_back((center, 0usize));
    while let Some((u, dist)) = queue.pop_front() {
        if dist >= radius || masked.len() + 1 >= n_obs {
            continue;
        }
        let neighbors = obs_out[u]
            .iter()
            .chain(obs_in[u].iter())
            .map(|&(v, _)| v);
        for v in neighbors {
            if masked.len() + 1 >= n_obs {
                break;
            }
            if masked.insert(v) {
                queue.push_back((v, dist + 1));
            }
        }
    }
    masked
}
fn align_visible_fallback(
    obs: &ObservationGraph,
    pred: &ObservationGraph,
    masked: &BTreeSet<NodeId>,
    obs_out: &[Vec<(NodeId, RelId)>],
    obs_in: &[Vec<(NodeId, RelId)>],
    weights: ResidualWeights,
) -> Vec<Option<NodeId>> {
    let n_obs = obs.node_count();
    let n_pred = pred.node_count();
    let mut obs_to_vis: Vec<Option<NodeId>> = vec![None; n_obs];
    let mut vis_to_obs: Vec<NodeId> = Vec::with_capacity(n_obs - masked.len());
    let mut vis_nodes = Vec::with_capacity(n_obs - masked.len());
    for (u, &sym) in obs.nodes.iter().enumerate() {
        if !masked.contains(&u) {
            obs_to_vis[u] = Some(vis_nodes.len());
            vis_to_obs.push(u);
            vis_nodes.push(sym);
        }
    }
    let mut vis_edges = Vec::new();
    for &e in &obs.edges {
        if let (Some(vs), Some(vd)) = (obs_to_vis[e.src], obs_to_vis[e.dst]) {
            vis_edges.push(ObsEdge::new(vs, vd, e.rel));
        }
    }
    let visible_obs = ObservationGraph::new(vis_nodes, vis_edges);
    let vis_residual = compute_residual(&visible_obs, pred, weights);
    let mut obs_to_pred: Vec<Option<NodeId>> = vec![None; n_obs];
    let mut pred_used = vec![false; n_pred];
    for aligned in &vis_residual.aligned_nodes {
        let orig_u = vis_to_obs[aligned.obs_node];
        obs_to_pred[orig_u] = Some(aligned.pred_node);
        pred_used[aligned.pred_node] = true;
    }
    let mut unpredicted: BTreeSet<NodeId> = masked.clone();
    loop {
        let mut best_choice: Option<(usize, NodeId, NodeId)> = None;
        for &w in &unpredicted {
            for cand in 0..n_pred {
                if pred_used[cand] {
                    continue;
                }
                let mut matches = 0usize;
                for &(u, rel) in &obs_in[w] {
                    if let Some(pu) = obs_to_pred[u] {
                        if pred.edges.contains(&ObsEdge::new(pu, cand, rel)) {
                            matches += 1;
                        }
                    }
                }
                for &(v, rel) in &obs_out[w] {
                    if let Some(pv) = obs_to_pred[v] {
                        if pred.edges.contains(&ObsEdge::new(cand, pv, rel)) {
                            matches += 1;
                        }
                    }
                }
                if matches == 0 {
                    continue;
                }
                let is_better = match best_choice {
                    None => true,
                    Some((bm, bw, bc)) => matches > bm || (matches == bm && (w, cand) < (bw, bc)),
                };
                if is_better {
                    best_choice = Some((matches, w, cand));
                }
            }
        }
        match best_choice {
            Some((_, w, cand)) => {
                obs_to_pred[w] = Some(cand);
                pred_used[cand] = true;
                unpredicted.remove(&w);
            }
            None => break,
        }
    }
    obs_to_pred
}
#[allow(clippy::too_many_arguments)]
fn propagate_blind_from_hole(
    obs: &ObservationGraph,
    pred: &ObservationGraph,
    center: NodeId,
    center_cand: NodeId,
    masked: &BTreeSet<NodeId>,
    obs_out: &[Vec<(NodeId, RelId)>],
    obs_in: &[Vec<(NodeId, RelId)>],
    pred_out: &[Vec<(NodeId, RelId)>],
    pred_in: &[Vec<(NodeId, RelId)>],
) -> Vec<Option<NodeId>> {
    let n_obs = obs.node_count();
    let n_pred = pred.node_count();
    let mut map: Vec<Option<NodeId>> = vec![None; n_obs];
    let mut pred_used = vec![false; n_pred];
    let mut queue = VecDeque::new();
    map[center] = Some(center_cand);
    pred_used[center_cand] = true;
    queue.push_back(center);
    while let Some(u) = queue.pop_front() {
        let pu = map[u].unwrap();
        for &(v, rel) in &obs_out[u] {
            if map[v].is_some() {
                continue;
            }
            let best_pv = pred_out[pu]
                .iter()
                .filter(|&&(pv, pr)| pr == rel && !pred_used[pv])
                .max_by_key(|&&(pv, _)| {
                    let sym_hit = usize::from(!masked.contains(&v) && pred.nodes[pv] == obs.nodes[v]);
                    let edge_hits = count_anchored_edge_hits(v, pv, obs_out, obs_in, &map, pred);
                    (sym_hit, edge_hits, usize::MAX - pv)
                })
                .map(|&(pv, _)| pv);
            if let Some(pv) = best_pv {
                map[v] = Some(pv);
                pred_used[pv] = true;
                queue.push_back(v);
            }
        }
        for &(v, rel) in &obs_in[u] {
            if map[v].is_some() {
                continue;
            }
            let best_pv = pred_in[pu]
                .iter()
                .filter(|&&(pv, pr)| pr == rel && !pred_used[pv])
                .max_by_key(|&&(pv, _)| {
                    let sym_hit = usize::from(!masked.contains(&v) && pred.nodes[pv] == obs.nodes[v]);
                    let edge_hits = count_anchored_edge_hits(v, pv, obs_out, obs_in, &map, pred);
                    (sym_hit, edge_hits, usize::MAX - pv)
                })
                .map(|&(pv, _)| pv);
            if let Some(pv) = best_pv {
                map[v] = Some(pv);
                pred_used[pv] = true;
                queue.push_back(v);
            }
        }
    }
    for u in 0..n_obs {
        if map[u].is_some() || masked.contains(&u) {
            continue;
        }
        if let Some(pv) = (0..n_pred).find(|&p| !pred_used[p] && pred.nodes[p] == obs.nodes[u]) {
            map[u] = Some(pv);
            pred_used[pv] = true;
        }
    }
    map
}
fn count_anchored_edge_hits(
    v: NodeId,
    pv: NodeId,
    obs_out: &[Vec<(NodeId, RelId)>],
    obs_in: &[Vec<(NodeId, RelId)>],
    map: &[Option<NodeId>],
    pred: &ObservationGraph,
) -> usize {
    let mut hits = 0usize;
    for &(nb, rel) in &obs_out[v] {
        if let Some(pnb) = map[nb] {
            if pred.edges.contains(&ObsEdge::new(pv, pnb, rel)) {
                hits += 1;
            }
        }
    }
    for &(nb, rel) in &obs_in[v] {
        if let Some(pnb) = map[nb] {
            if pred.edges.contains(&ObsEdge::new(pnb, pv, rel)) {
                hits += 1;
            }
        }
    }
    hits
}
fn blind_alignment_cost(
    obs: &ObservationGraph,
    pred: &ObservationGraph,
    masked: &BTreeSet<NodeId>,
    obs_to_pred: &[Option<NodeId>],
    w: ResidualWeights,
) -> f64 {
    let mut pred_used = vec![false; pred.node_count()];
    let mut cost = 0.0;
    for (u, &mapped) in obs_to_pred.iter().enumerate() {
        match mapped {
            Some(pu) => {
                pred_used[pu] = true;
                if !masked.contains(&u) && obs.nodes[u] != pred.nodes[pu] {
                    cost += w.conflict_node;
                }
            }
            None => cost += w.missing_node,
        }
    }
    for &used in &pred_used {
        if !used {
            cost += w.excess_node;
        }
    }
    let mut matched_pred_edges: BTreeSet<ObsEdge> = BTreeSet::new();
    for &e in &obs.edges {
        match (obs_to_pred[e.src], obs_to_pred[e.dst]) {
            (Some(ps), Some(pd)) => {
                let pe = ObsEdge::new(ps, pd, e.rel);
                if pred.edges.contains(&pe) {
                    matched_pred_edges.insert(pe);
                } else {
                    cost += w.missing_edge;
                }
            }
            _ => cost += w.missing_edge,
        }
    }
    let excess_edges = pred.edges.len().saturating_sub(matched_pred_edges.len());
    cost += (excess_edges as f64) * w.excess_edge;
    cost
}
fn evaluate_rule_ablations(
    h: &HypothesisGraph,
    obs: &ObservationGraph,
    base_residual_norm: f64,
    cfg: RefutationConfig,
) -> (f64, Vec<RuleAblationReport>) {
    let rule_nodes: Vec<NodeId> = h
        .nodes()
        .iter()
        .enumerate()
        .filter_map(|(id, &k)| (k == NodeKind::Rule).then_some(id))
        .collect();
    if rule_nodes.is_empty() {
        return (0.0, Vec::new());
    }
    let mut reports = Vec::with_capacity(rule_nodes.len());
    let mut necessity_sum = 0.0;
    for rule_id in rule_nodes {
        if !is_rule_executable(h, rule_id) {
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::MalformedOrSkipped,
                delta_residual: 0.0,
                necessity_score: 0.0,
            });
            continue;
        }
        let ablated = build_ablated_hypothesis(h, rule_id);
        let (_, ablated_res) =
            project_and_residual(&ablated, obs, cfg.projector_cfg, cfg.residual_weights);
        let delta = ablated_res.norm - base_residual_norm;
        if delta > cfg.ablation_epsilon {
            let score = delta / (delta + 1.0);
            necessity_sum += score;
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::Necessary,
                delta_residual: delta,
                necessity_score: score,
            });
        } else {
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::Parasitic,
                delta_residual: delta,
                necessity_score: 0.0,
            });
        }
    }
    let ablation_score = necessity_sum / (reports.len() as f64);
    (ablation_score, reports)
}
fn is_rule_executable(h: &HypothesisGraph, rule_id: NodeId) -> bool {
    let mut lhs_vars = BTreeSet::new();
    let mut rhs_vars = Vec::new();
    let mut has_lhs = false;
    let mut has_rhs = false;
    for v in 1..h.node_count() {
        match h.membership(v) {
            Some(Block::RuleLhs(r)) if r == rule_id => {
                has_lhs = true;
                if h.nodes()[v] == NodeKind::Var {
                    lhs_vars.insert(v);
                }
            }
            Some(Block::RuleRhs(r)) if r == rule_id => {
                has_rhs = true;
                if h.nodes()[v] == NodeKind::Var {
                    rhs_vars.push(v);
                }
            }
            _ => {}
        }
    }
    if !has_lhs || !has_rhs {
        return false;
    }
    if rhs_vars.is_empty() {
        return true;
    }
    let mut same_adj: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for &e in h.edges() {
        if e.kind == EdgeKind::SameAs
            && h.owner_rule(e.src) == Some(rule_id)
            && h.owner_rule(e.dst) == Some(rule_id)
        {
            same_adj.entry(e.src).or_default().push(e.dst);
            same_adj.entry(e.dst).or_default().push(e.src);
        }
    }
    let mut bound = lhs_vars.clone();
    let mut queue: VecDeque<NodeId> = lhs_vars.into_iter().collect();
    while let Some(u) = queue.pop_front() {
        if let Some(neighbors) = same_adj.get(&u) {
            for &v in neighbors {
                if bound.insert(v) {
                    queue.push_back(v);
                }
            }
        }
    }
    rhs_vars.iter().all(|v| bound.contains(v))
}
fn build_ablated_hypothesis(h: &HypothesisGraph, drop_rule: NodeId) -> HypothesisGraph {
    let cfg = h.config().clone();
    let fallback_sym = cfg.alphabet[0];
    let mut ablated = HypothesisGraph::new(cfg);
    let mut old_to_new: Vec<Option<NodeId>> = vec![None; h.node_count()];
    old_to_new[0] = Some(0);
    // Passe 1 : hubs RULE survivants
    for v in 1..h.node_count() {
        if v == drop_rule || h.nodes()[v] != NodeKind::Rule {
            continue;
        }
        let new_id = ablated.node_count();
        ablated = ablated
            .apply_forward(&ForwardAction::AddNode(AddNodeKind::Rule))
            .expect("Ajout RULE valide lors de l'ablation");
        old_to_new[v] = Some(new_id);
    }
    // Passe 2 : tous les nœuds en tant que CONC dans leur bloc
    let mut lhs_vars_to_abs = Vec::new();
    let mut rhs_vars_to_abs = Vec::new();
    for v in 1..h.node_count() {
        if v == drop_rule || h.owner_rule(v) == Some(drop_rule) || h.nodes()[v] == NodeKind::Rule {
            continue;
        }
        let block = match h.membership(v) {
            Some(Block::Seed) => Block::Seed,
            Some(Block::RuleLhs(r)) => Block::RuleLhs(old_to_new[r].expect("Rule mappée")),
            Some(Block::RuleRhs(r)) => Block::RuleRhs(old_to_new[r].expect("Rule mappée")),
            None => continue,
        };
        let new_id = ablated.node_count();
        let symbol = match h.nodes()[v] {
            NodeKind::Conc(s) => s,
            NodeKind::Var => {
                match block {
                    Block::RuleLhs(_) => lhs_vars_to_abs.push(new_id),
                    Block::RuleRhs(_) => rhs_vars_to_abs.push(new_id),
                    Block::Seed => {}
                }
                fallback_sym
            }
            NodeKind::Seed | NodeKind::Rule => continue,
        };
        ablated = ablated
            .apply_forward(&ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }))
            .expect("Ajout CONC valide lors de l'ablation");
        old_to_new[v] = Some(new_id);
    }
    // Passe 3 : abstraction LHS puis RHS (respecte l'invariant rhs_vars > 0 => lhs_vars > 0)
    for id in lhs_vars_to_abs.into_iter().chain(rhs_vars_to_abs) {
        ablated = ablated
            .apply_forward(&ForwardAction::Abstract(id))
            .expect("Abstraction VAR valide lors de l'ablation");
    }
    // Passe 4 : arêtes internes Struct / SameAs
    for &e in h.edges() {
        if !e.kind.is_membership() {
            if let (Some(ns), Some(nd)) = (old_to_new[e.src], old_to_new[e.dst]) {
                ablated = ablated
                    .apply_forward(&ForwardAction::Connect(Edge::new(ns, nd, e.kind)))
                    .expect("Arête interne valide lors de l'ablation");
            }
        }
    }
    ablated
}