#![forbid(unsafe_code)]
use crate::hypothesis_graph::{
    AddNodeKind, Block, Edge, ForwardAction, HypothesisGraph, NodeId, NodeKind,
};
use crate::projector::{
    CompiledPtgrs, NodeOrigin, ObsEdge, ObservationGraph, ProjectionOutcome, ProjectorConfig,
    ResidualGraph, ResidualWeights, TerminationReason, compute_residual, empty_residual_norm,
    execute_and_residual, project_and_residual,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefutationConfig {
    pub alpha: f64,
    pub beta: f64,
    pub fidelity_k: f64,
    pub non_normal_penalty: f64,
    pub max_interventions: usize,
    pub ablation_epsilon: f64,
    pub projector_cfg: ProjectorConfig,
    pub residual_weights: ResidualWeights,
}
impl Default for RefutationConfig {
    fn default() -> Self {
        Self {
            alpha: 6.0,
            beta: 10.0,
            fidelity_k: 3.0,
            non_normal_penalty: 3.0,
            max_interventions: 8,
            ablation_epsilon: 1e-6,
            projector_cfg: ProjectorConfig::default(),
            residual_weights: ResidualWeights {
                conflict_node: 2.2,
                ..ResidualWeights::default()
            },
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
    pub relative_residual: f64,
    pub fidelity_gate: f64,
    pub generativity: f64,
    pub discrimination: f64,
    pub projection: f64,
    pub projection_local: f64,
    pub projection_transport: f64,
    pub interventions_tested: usize,
    pub active_purity: f64,
    pub integrated_sense: f64,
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

pub fn evaluate_phi_sharp(
    h: &HypothesisGraph,
    obs: &ObservationGraph,
    cfg: RefutationConfig,
) -> RefutationReport {
    let compiled = CompiledPtgrs::compile(h);
    let (outcome, residual) =
        execute_and_residual(h, &compiled, obs, cfg.projector_cfg, cfg.residual_weights);

    let r0 = empty_residual_norm(obs, cfg.residual_weights).max(1e-9);
    let relative_residual = residual.norm / r0;
    let fidelity_gate = 1.0 / (1.0 + cfg.fidelity_k * relative_residual);
    let generativity = residual.generative_score;
    let active_purity = residual.active_purity;

    let (discrimination, rule_reports) = evaluate_discrimination(
        h,
        &compiled,
        obs,
        &outcome,
        residual.norm,
        r0,
        active_purity,
        cfg,
    );
    let (projection, projection_local, projection_transport, interventions_tested) =
        evaluate_projection(&compiled, obs, &outcome, cfg);

    let is_normal = outcome.termination == TerminationReason::NormalForm;
    let integrated_sense =
        if is_normal && generativity > 0.0 && discrimination > 0.0 && projection > 0.0 {
            (generativity * discrimination * projection).cbrt()
        } else {
            0.0
        };

    let term_penalty = if is_normal { 0.0 } else { cfg.non_normal_penalty };
    let log_phi_sharp = -cfg.alpha * relative_residual.min(2.5)
        + cfg.beta * fidelity_gate * integrated_sense
        - term_penalty;
    let phi_sharp = log_phi_sharp.clamp(-500.0, 500.0).exp();

    RefutationReport {
        outcome,
        residual,
        relative_residual,
        fidelity_gate,
        generativity,
        discrimination,
        projection,
        projection_local,
        projection_transport,
        interventions_tested,
        active_purity,
        integrated_sense,
        rule_reports,
        log_phi_sharp,
        phi_sharp,
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_discrimination(
    h: &HypothesisGraph,
    compiled: &CompiledPtgrs,
    obs: &ObservationGraph,
    outcome: &ProjectionOutcome,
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

    let base_capped = base_residual_norm.min(r0);
    let seed_res = compute_residual(obs, compiled.seed(), cfg.residual_weights);
    let seed_capped = seed_res.norm.min(r0);
    let delta_mech = (seed_capped - base_capped).max(0.0) / r0;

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
        if outcome.rule_applications.get(&rule_id).copied().unwrap_or(0) == 0 {
            min_rho = 0.0;
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::Parasitic,
                delta_residual: 0.0,
                necessity_score: 0.0,
            });
            continue;
        }

        let ablated = build_ablated_hypothesis(h, rule_id);
        let (_, ablated_res) =
            project_and_residual(&ablated, obs, cfg.projector_cfg, cfg.residual_weights);
        let ablated_capped = ablated_res.norm.min(r0);
        let delta_raw = ablated_capped - base_capped;

        if delta_raw > cfg.ablation_epsilon {
            let delta_norm = delta_raw / r0;
            let rho = if delta_mech <= 1e-12 {
                0.0
            } else {
                ((m * delta_norm) / delta_mech).min(1.0)
            };
            min_rho = min_rho.min(rho);
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::Necessary,
                delta_residual: delta_raw,
                necessity_score: rho,
            });
        } else {
            min_rho = 0.0;
            reports.push(RuleAblationReport {
                rule_node: rule_id,
                status: RuleStatus::Parasitic,
                delta_residual: delta_raw,
                necessity_score: 0.0,
            });
        }
    }

    let discrimination = (delta_mech * min_rho * active_purity).clamp(0.0, 1.0);
    (discrimination, reports)
}

fn evaluate_projection(
    compiled: &CompiledPtgrs,
    obs: &ObservationGraph,
    outcome: &ProjectionOutcome,
    cfg: RefutationConfig,
) -> (f64, f64, f64, usize) {
    if outcome.steps_executed == 0 || outcome.termination != TerminationReason::NormalForm {
        return (0.0, 0.0, 0.0, 0);
    }
    let seed = compiled.seed();
    let n_seed = seed.node_count();
    if n_seed == 0 || obs.node_count() == 0 {
        return (0.0, 0.0, 0.0, 0);
    }

    let count = n_seed.min(cfg.max_interventions.max(1));
    let mut used_bytes = [false; 256];
    for &b in &obs.nodes {
        used_bytes[usize::from(b)] = true;
    }
    for b in compiled.concrete_symbols() {
        used_bytes[usize::from(b)] = true;
    }
    let sentinel = (0u8..=255u8).find(|&b| !used_bytes[usize::from(b)]);

    let mut sum_loc = 0.0;
    let mut sum_trans = 0.0;

    for k in 0..count {
        let v = (k * n_seed) / count;

        // 1. Survie compositionnelle (ablation locale S_{-v})
        if n_seed >= 2 {
            let seed_minus_v = remove_seed_node(seed, v);
            let out_loc = compiled.execute_with_seed(seed_minus_v, cfg.projector_cfg);
            if out_loc.steps_executed > 0
                && out_loc.termination == TerminationReason::NormalForm
                && out_loc.predicted.node_count() > 0
            {
                let res_loc = compute_residual(obs, &out_loc.predicted, cfg.residual_weights);
                let matched_w = (res_loc.summary.matched_nodes as f64)
                    * cfg.residual_weights.missing_node
                    + (res_loc.summary.matched_edges as f64) * cfg.residual_weights.missing_edge;
                let pred_w = (out_loc.predicted.node_count() as f64)
                    * cfg.residual_weights.excess_node
                    + (out_loc.predicted.edge_count() as f64) * cfg.residual_weights.excess_edge;
                if pred_w > 0.0 {
                    sum_loc += (matched_w / pred_w).clamp(0.0, 1.0);
                }
            }
        }

        // 2. Transport symbolique (substitution par sentinelle fraîche S[v -> *])
        if let Some(star) = sentinel {
            let mut seed_star = seed.clone();
            let orig_sym = seed_star.nodes[v];
            seed_star.nodes[v] = star;
            let out_star = compiled.execute_with_seed(seed_star, cfg.projector_cfg);
            if out_star.steps_executed > 0 && out_star.termination == TerminationReason::NormalForm
            {
                let transported_by_var = out_star
                    .predicted
                    .nodes
                    .iter()
                    .zip(out_star.node_origins.iter())
                    .any(|(&sym, &orig)| sym == star && matches!(orig, NodeOrigin::RuleVar { .. }));
                if transported_by_var {
                    let mut restored = out_star.predicted.clone();
                    for sym in &mut restored.nodes {
                        if *sym == star {
                            *sym = orig_sym;
                        }
                    }
                    if compute_residual(obs, &restored, cfg.residual_weights).is_zero() {
                        sum_trans += 1.0;
                    }
                }
            }
        }
    }

    let p_loc = (sum_loc / (count as f64)).clamp(0.0, 1.0);
    let p_trans = (sum_trans / (count as f64)).clamp(0.0, 1.0);
    let p_comb = (1.0 - (1.0 - p_loc) * (1.0 - p_trans)).clamp(0.0, 1.0);
    (p_comb, p_loc, p_trans, count)
}

fn remove_seed_node(seed: &ObservationGraph, drop_idx: usize) -> ObservationGraph {
    let mut nodes = Vec::with_capacity(seed.node_count().saturating_sub(1));
    for (i, &sym) in seed.nodes.iter().enumerate() {
        if i != drop_idx {
            nodes.push(sym);
        }
    }
    let remap = |i: NodeId| if i > drop_idx { i - 1 } else { i };
    let edges = seed
        .edges
        .iter()
        .filter(|e| e.src != drop_idx && e.dst != drop_idx)
        .map(|e| ObsEdge::new(remap(e.src), remap(e.dst), e.rel));
    ObservationGraph::new(nodes, edges)
}

fn build_ablated_hypothesis(h: &HypothesisGraph, drop_rule: NodeId) -> HypothesisGraph {
    let cfg = h.config().clone();
    let fallback_sym = cfg.alphabet[0];
    let mut ablated = HypothesisGraph::new(cfg);
    let mut old_to_new: Vec<Option<NodeId>> = vec![None; h.node_count()];
    old_to_new[0] = Some(0);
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
    for id in lhs_vars_to_abs.into_iter().chain(rhs_vars_to_abs) {
        ablated = ablated
            .apply_forward(&ForwardAction::Abstract(id))
            .expect("Abstraction VAR valide lors de l'ablation");
    }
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
