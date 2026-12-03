#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use crate::hypothesis_graph::{Block, EdgeKind, HypothesisGraph, NodeId, NodeKind};
use crate::projector::{
    CompiledPtgrs, ElementProvenance, ObsEdge, ObservationGraph, ProjectionOutcome,
    ProjectorConfig, ResidualGraph, ResidualWeights, TerminationReason, compute_residual,
    obs_weight, populate_residual_summary,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefutationConfig {
    pub alpha: f64,
    pub beta: f64,
    pub non_generative_penalty: f64,
    pub max_norm_residual: f64,
    pub fidelity_slope: f64,
    pub non_normal_penalty: f64,
    pub dead_structure_penalty: f64,
    pub unbound_var_penalty: f64,
    pub skipped_rule_penalty: f64,
    pub seed_bloat_penalty: f64,
    pub max_proj_tests: usize,
    pub ablation_epsilon: f64,
    pub projector_cfg: ProjectorConfig,
    pub residual_weights: ResidualWeights,
}

impl Default for RefutationConfig {
    fn default() -> Self {
        Self {
            alpha: 5.0,
            beta: 10.0,
            non_generative_penalty: 4.0,
            max_norm_residual: 2.5,
            fidelity_slope: 3.5,
            non_normal_penalty: 3.0,
            dead_structure_penalty: 2.0,
            unbound_var_penalty: 1.5,
            skipped_rule_penalty: 1.0,
            seed_bloat_penalty: 8.0,
            max_proj_tests: 8,
            ablation_epsilon: 1e-6,
            projector_cfg: ProjectorConfig::default(),
            residual_weights: ResidualWeights::default(),
        }
    }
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
    pub r0: f64,
    pub normalized_residual: f64,
    pub fidelity_gate: f64,
    pub generativity: f64,
    pub discrimination: f64,
    pub projection: f64,
    pub proj_local: f64,
    pub proj_transport: f64,
    pub proj_tests: usize,
    pub active_purity: f64,
    pub integrated_score: f64,
    pub rule_reports: Vec<RuleAblationReport>,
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

pub fn count_unbound_vars(h: &HypothesisGraph) -> usize {
    let n = h.node_count();
    let mut same_adj: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for &edge in h.edges() {
        if edge.kind == EdgeKind::SameAs {
            same_adj.entry(edge.src).or_default().push(edge.dst);
            same_adj.entry(edge.dst).or_default().push(edge.src);
        }
    }
    let mut visited = vec![false; n];
    let mut unbound = 0usize;
    for v in 1..n {
        if h.nodes()[v] != NodeKind::Var || visited[v] {
            continue;
        }
        let mut comp_size = 0usize;
        let mut in_lhs = false;
        let mut in_rhs = false;
        let mut queue = VecDeque::new();
        visited[v] = true;
        queue.push_back(v);
        while let Some(u) = queue.pop_front() {
            comp_size += 1;
            match h.membership(u) {
                Some(Block::RuleLhs(_)) => in_lhs = true,
                Some(Block::RuleRhs(_)) => in_rhs = true,
                _ => {}
            }
            if let Some(nbs) = same_adj.get(&u) {
                for &nb in nbs {
                    if !visited[nb] {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }
        if !(in_lhs && in_rhs) {
            unbound += comp_size;
        }
    }
    unbound
}

pub fn compute_active_purity(h: &HypothesisGraph, active_rules: &BTreeSet<NodeId>) -> f64 {
    let n = h.node_count();
    let total_elems = n.saturating_sub(1) + h.edges().len();
    if total_elems == 0 {
        return 1.0;
    }
    let mut active_nodes = vec![false; n];
    active_nodes[0] = true;
    let mut active_count = 0usize;
    for v in 1..n {
        let is_active = match h.nodes()[v] {
            NodeKind::Seed => true,
            NodeKind::Rule => active_rules.contains(&v),
            NodeKind::Conc(_) | NodeKind::Var => match h.membership(v) {
                Some(Block::Seed) => true,
                Some(Block::RuleLhs(r) | Block::RuleRhs(r)) => active_rules.contains(&r),
                None => false,
            },
        };
        if is_active {
            active_nodes[v] = true;
            active_count += 1;
        }
    }
    for &e in h.edges() {
        let is_active = match e.kind {
            EdgeKind::InSeed => true,
            _ => active_nodes[e.src] && active_nodes[e.dst],
        };
        if is_active {
            active_count += 1;
        }
    }
    (active_count as f64 / total_elems as f64).clamp(0.0, 1.0)
}

fn evaluate_discrimination(
    h: &HypothesisGraph,
    compiled: &CompiledPtgrs,
    obs: &ObservationGraph,
    base_residual_norm: f64,
    r0: f64,
    active_purity: f64,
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

    let seed_weight = obs_weight(compiled.seed(), cfg.residual_weights);
    let self_bloat = (seed_weight - r0).max(0.0);
    let omega_s = if seed_weight <= r0 {
        1.0
    } else {
        (r0 / seed_weight).clamp(0.0, 1.0)
    };

    let base_capped = base_residual_norm.min(r0);
    let seed_res_norm = compute_residual(obs, compiled.seed(), cfg.residual_weights)
        .norm
        .min(r0);
    let genuine_delta = (seed_res_norm - base_capped - self_bloat).max(0.0);
    let delta_mech = (genuine_delta / r0).clamp(0.0, 1.0);

    let m = rule_nodes.len() as f64;
    let mut reports = Vec::with_capacity(rule_nodes.len());
    let mut min_rho = 1.0_f64;

    for rule_id in rule_nodes {
        if !compiled.has_compiled_rule(rule_id) {
            min_rho = 0.0;
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::MalformedOrSkipped,
                delta_residual: 0.0,
                necessity_score: 0.0,
            });
            continue;
        }
        let ablated_out = compiled.execute_without_rule(rule_id, cfg.projector_cfg);
        let ablated_res = compute_residual(obs, &ablated_out.predicted, cfg.residual_weights);
        let ablated_capped = ablated_res.norm.min(r0);
        let delta = (ablated_capped - base_capped).max(0.0);
        if delta > cfg.ablation_epsilon {
            let rho = (m * (delta / r0) / (delta_mech + 1e-9)).clamp(0.0, 1.0);
            min_rho = min_rho.min(rho);
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::Necessary,
                delta_residual: delta,
                necessity_score: rho,
            });
        } else {
            min_rho = 0.0;
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::Parasitic,
                delta_residual: ablated_capped - base_capped,
                necessity_score: 0.0,
            });
        }
    }

    let discrimination = (omega_s * delta_mech * min_rho * active_purity).clamp(0.0, 1.0);
    (discrimination, reports)
}

pub fn forward_looking_energy(
    state: &HypothesisGraph,
    residual: &ResidualGraph,
    cfg: RefutationConfig,
) -> f64 {
    let r0 = residual.summary.r0.max(1e-9);
    let norm_res = residual.norm / r0;
    let fidelity_gate = (-cfg.fidelity_slope * norm_res).exp();
    let seed_weight = residual.summary.seed_weight;
    let seed_compression = if seed_weight <= r0 {
        1.0
    } else {
        (r0 / seed_weight).powi(3)
    };
    let generativity = (residual.summary.generativity * seed_compression).clamp(0.0, 1.0);
    let firing_clean = residual.summary.exec_steps > 0
        && !residual.summary.non_normal_term
        && residual.norm < r0 - 1e-9;
    let non_gen_pen = if firing_clean {
        0.0
    } else {
        cfg.non_generative_penalty
    };
    let extra_inactive = state
        .rule_count()
        .saturating_sub(residual.summary.active_rule_count)
        .saturating_sub(1);
    let extra_dead_pen = 1.0 * (extra_inactive as f64);
    let unbound_excess = count_unbound_vars(state).saturating_sub(2);
    let unbound_pen = 0.8 * (unbound_excess as f64);
    let term_pen = if residual.summary.non_normal_term {
        cfg.non_normal_penalty
    } else {
        0.0
    };
    let seed_excess = ((seed_weight - r0).max(0.0) / r0).min(2.5);
    let bloat_pen = cfg.seed_bloat_penalty * seed_excess;

    -cfg.alpha * norm_res.min(cfg.max_norm_residual)
        + 0.5 * cfg.beta * fidelity_gate * generativity
        - non_gen_pen
        - term_pen
        - extra_dead_pen
        - unbound_pen
        - bloat_pen
}

pub fn evaluate_phi_sharp(
    h: &HypothesisGraph,
    obs: &ObservationGraph,
    cfg: RefutationConfig,
) -> RefutationReport {
    let compiled = CompiledPtgrs::compile(h);
    let outcome = compiled.execute(cfg.projector_cfg);
    let mut residual = compute_residual(obs, &outcome.predicted, cfg.residual_weights);
    populate_residual_summary(&mut residual, &compiled, &outcome, obs, cfg.residual_weights);

    let r0 = residual.summary.r0.max(1e-9);
    let normalized_residual = residual.norm / r0;
    let fidelity_gate = (-cfg.fidelity_slope * normalized_residual).exp();
    let seed_weight = residual.summary.seed_weight;
    let seed_compression = if seed_weight <= r0 {
        1.0
    } else {
        (r0 / seed_weight).powi(3)
    };
    let generativity = (residual.summary.generativity * seed_compression).clamp(0.0, 1.0);
    let active_purity = compute_active_purity(h, &outcome.active_rule_nodes);

    let (discrimination, rule_reports) =
        evaluate_discrimination(h, &compiled, obs, residual.norm, r0, active_purity, cfg);

    let necessary_count = rule_reports
        .iter()
        .filter(|r| r.status == RuleStatus::Necessary)
        .count();
    let is_normal = outcome.termination == TerminationReason::NormalForm;
    let has_necessary_firing = is_normal && outcome.steps_executed > 0 && necessary_count > 0;

    let (projection, proj_local, proj_transport, proj_tests) =
        if has_necessary_firing && generativity > 1e-9 && discrimination > 1e-9 {
            let (p_loc, n_loc) = eval_local_projection(&compiled, obs, cfg);
            let (p_trans, n_trans) = eval_transport_projection(&compiled, obs, cfg);
            let combined = (1.0 - (1.0 - p_loc) * (1.0 - p_trans)).clamp(0.0, 1.0);
            (combined, p_loc, p_trans, n_loc + n_trans)
        } else {
            (0.0, 0.0, 0.0, 0)
        };

    let integrated_score = if has_necessary_firing {
        (generativity * discrimination * projection).max(0.0).cbrt()
    } else {
        0.0
    };

    let non_gen_pen = if has_necessary_firing {
        0.0
    } else {
        cfg.non_generative_penalty
    };
    let term_pen = if is_normal {
        0.0
    } else {
        cfg.non_normal_penalty
    };
    let dead_pen = if h.node_count() > 1 {
        cfg.dead_structure_penalty * (1.0 - active_purity)
    } else {
        0.0
    };
    let unbound_pen = cfg.unbound_var_penalty * (count_unbound_vars(h) as f64);
    let skipped_pen = cfg.skipped_rule_penalty * (outcome.skipped_rules as f64);
    let seed_excess = ((seed_weight - r0).max(0.0) / r0).min(2.5);
    let bloat_pen = cfg.seed_bloat_penalty * seed_excess;

    let log_phi_sharp = -cfg.alpha * normalized_residual.min(cfg.max_norm_residual)
        + cfg.beta * fidelity_gate * integrated_score
        - non_gen_pen
        - term_pen
        - dead_pen
        - unbound_pen
        - skipped_pen
        - bloat_pen;
    let phi_sharp = log_phi_sharp.clamp(-500.0, 500.0).exp();

    RefutationReport {
        outcome,
        residual,
        r0,
        normalized_residual,
        fidelity_gate,
        generativity,
        discrimination,
        projection,
        proj_local,
        proj_transport,
        proj_tests,
        active_purity,
        integrated_score,
        rule_reports,
        log_phi_sharp,
        phi_sharp,
    }
}
fn remove_seed_node(seed: &ObservationGraph, drop_v: NodeId) -> ObservationGraph {
    let n = seed.node_count();
    let mut nodes = Vec::with_capacity(n.saturating_sub(1));
    for (u, &sym) in seed.nodes.iter().enumerate() {
        if u != drop_v {
            nodes.push(sym);
        }
    }
    let remap = |u: NodeId| if u > drop_v { u - 1 } else { u };
    let edges = seed
        .edges
        .iter()
        .filter(|e| e.src != drop_v && e.dst != drop_v)
        .map(|e| ObsEdge::new(remap(e.src), remap(e.dst), e.rel));
    ObservationGraph::new(nodes, edges)
}

fn eval_local_projection(
    compiled: &CompiledPtgrs,
    obs: &ObservationGraph,
    cfg: RefutationConfig,
) -> (f64, usize) {
    let seed = compiled.seed();
    let n_seed = seed.node_count();
    if n_seed <= 1 || cfg.max_proj_tests == 0 {
        return (0.0, 0);
    }
    let k = n_seed.min(cfg.max_proj_tests);
    let mut score_sum = 0.0;
    for i in 0..k {
        let drop_v = (i * n_seed) / k;
        let sub_seed = remove_seed_node(seed, drop_v);
        let sub_out = compiled.execute_with_seed(&sub_seed, cfg.projector_cfg);
        if sub_out.steps_executed == 0
            || sub_out.termination != TerminationReason::NormalForm
            || sub_out.predicted.node_count() == 0
        {
            continue;
        }
        let sub_res = compute_residual(obs, &sub_out.predicted, cfg.residual_weights);
        let matched_w = sub_res.summary.matched_nodes as f64 * cfg.residual_weights.missing_node
            + sub_res.summary.matched_edges as f64 * cfg.residual_weights.missing_edge;
        let pred_w = obs_weight(&sub_out.predicted, cfg.residual_weights);
        if pred_w > 0.0 {
            score_sum += (matched_w / pred_w).clamp(0.0, 1.0);
        }
    }
    ((score_sum / k as f64).clamp(0.0, 1.0), k)
}

fn eval_transport_projection(
    compiled: &CompiledPtgrs,
    obs: &ObservationGraph,
    cfg: RefutationConfig,
) -> (f64, usize) {
    let seed = compiled.seed();
    let n_seed = seed.node_count();
    if !compiled.has_any_var_rule() || n_seed == 0 || cfg.max_proj_tests == 0 {
        return (0.0, 0);
    }
    let mut used = [false; 256];
    for &s in &obs.nodes {
        used[usize::from(s)] = true;
    }
    for s in compiled.concrete_symbols() {
        used[usize::from(s)] = true;
    }
    let Some(star) = (0u8..=255u8).find(|&b| !used[usize::from(b)]) else {
        return (0.0, 0);
    };

    let k = n_seed.min(cfg.max_proj_tests);
    let mut hits = 0.0;
    for i in 0..k {
        let v = (i * n_seed) / k;
        let orig_sym = seed.nodes[v];
        let mut mod_seed = seed.clone();
        mod_seed.nodes[v] = star;
        let mod_out = compiled.execute_with_seed(&mod_seed, cfg.projector_cfg);
        if mod_out.steps_executed == 0 || mod_out.termination != TerminationReason::NormalForm {
            continue;
        }
        let transported_by_var = mod_out
            .predicted
            .nodes
            .iter()
            .zip(mod_out.node_provenance.iter())
            .any(|(&sym, &prov)| sym == star && matches!(prov, ElementProvenance::RuleVar { .. }));
        if !transported_by_var {
            continue;
        }
        let mut reverted = mod_out.predicted;
        for sym in &mut reverted.nodes {
            if *sym == star {
                *sym = orig_sym;
            }
        }
        if compute_residual(obs, &reverted, cfg.residual_weights).is_zero() {
            hits += 1.0;
        }
    }
    ((hits / k as f64).clamp(0.0, 1.0), k)
}