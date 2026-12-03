#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use crate::hypothesis_graph::{
    AddNodeKind, BackwardAction, BackwardMask, Block, CanonicalKey, Edge, EdgeKind, ForwardAction,
    ForwardMask, GraphConfig, HypothesisGraph, NodeId, NodeKind, SymbolId,
};
use crate::memory_controller::{AbductivePolicy, MaskedForwardView, ResidualGuidedHeuristicPolicy};
use crate::projector::{
    CompiledPtgrs, NodeAlignmentStatus, ObservationGraph, ResidualEdgeKind, ResidualGraph,
    TerminationReason, project_and_residual,
};
use crate::ptgrs_synth::TrainingSample;
use crate::refutation::{RefutationConfig, evaluate_phi_sharp, forward_looking_energy};

pub const NODE_FEAT_DIM: usize = 14;
pub const GLOBAL_RES_DIM: usize = 5;
pub const NUM_TRIPARTITE_EDGE_TYPES: usize = 18;
pub const NUM_CONNECT_CATS: usize = 6;
pub const PAIR_FEAT_DIM: usize = 11;
const NUM_PAIR_SLOTS: usize = 7;

#[inline]
fn pair_slot(state: &HypothesisGraph, edge: Edge) -> usize {
    match edge.kind {
        EdgeKind::SameAs => 6,
        EdgeKind::Struct(rel) => {
            let base = if rel == 0 { 0 } else { 3 };
            let block_off = match state.membership(edge.src) {
                Some(Block::Seed) | None => 0,
                Some(Block::RuleLhs(_)) => 1,
                Some(Block::RuleRhs(_)) => 2,
            };
            base + block_off
        }
        EdgeKind::InSeed | EdgeKind::InLhs | EdgeKind::InRhs => 0,
    }
}

#[inline]
fn connect_category(kind: EdgeKind) -> usize {
    match kind {
        EdgeKind::InSeed => 0,
        EdgeKind::InLhs => 1,
        EdgeKind::InRhs => 2,
        EdgeKind::Struct(0) => 3,
        EdgeKind::Struct(_) => 4,
        EdgeKind::SameAs => 5,
    }
}

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn uniform_sym(&mut self, limit: f64) -> f64 {
        (2.0 * self.next_f64() - 1.0) * limit
    }
}
fn compute_bound_vars(state: &HypothesisGraph) -> Vec<bool> {
    let n = state.node_count();
    let mut same_adj: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for &edge in state.edges() {
        if edge.kind == EdgeKind::SameAs {
            same_adj.entry(edge.src).or_default().push(edge.dst);
            same_adj.entry(edge.dst).or_default().push(edge.src);
        }
    }
    let mut visited = vec![false; n];
    let mut bound = vec![false; n];
    for v in 1..n {
        if state.nodes()[v] != NodeKind::Var || visited[v] {
            continue;
        }
        let mut comp = Vec::new();
        let mut in_lhs = false;
        let mut in_rhs = false;
        let mut queue = VecDeque::new();
        visited[v] = true;
        queue.push_back(v);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            match state.membership(u) {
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
        if in_lhs && in_rhs {
            for u in comp {
                bound[u] = true;
            }
        }
    }
    bound
}
fn sample_hierarchical_uniform_index(
    state: &HypothesisGraph,
    mask: &ForwardMask,
    legal: &[ForwardAction],
    abstract_boost: bool,
    rng: &mut SplitMix64,
) -> usize {
    debug_assert!(!legal.is_empty());
    let fam_weights = if abstract_boost {
        [0.35, 0.40, 0.25]
    } else {
        [0.45_f64, 0.45, 0.10]
    };
    let active: Vec<(usize, f64)> = (0..3)
        .filter(|&f| mask.family_mask[f])
        .map(|f| (f, fam_weights[f]))
        .collect();
    let chosen_fam = if active.is_empty() {
        3
    } else {
        let total: f64 = active.iter().map(|&(_, w)| w).sum();
        let mut u = rng.next_f64() * total;
        let mut picked = active[active.len() - 1].0;
        for &(f, w) in &active {
            if u <= w {
                picked = f;
                break;
            }
            u -= w;
        }
        picked
    };
    let mut bucket: Vec<usize> = Vec::new();
    match chosen_fam {
        0 => {
            let mut slots: Vec<Option<Block>> = Vec::new();
            if mask.allow_add_rule {
                slots.push(None);
            }
            for &(block, _) in &mask.add_conc {
                if !slots.contains(&Some(block)) {
                    slots.push(Some(block));
                }
            }
            let chosen_slot = slots[(rng.next_u64() as usize) % slots.len()];
            for (idx, a) in legal.iter().enumerate() {
                match (chosen_slot, *a) {
                    (None, ForwardAction::AddNode(AddNodeKind::Rule)) => bucket.push(idx),
                    (Some(b), ForwardAction::AddNode(AddNodeKind::ConcIn { block, .. }))
                        if block == b =>
                    {
                        bucket.push(idx);
                    }
                    _ => {}
                }
            }
            if abstract_boost
                && state.config().alphabet.len() >= 3
                && chosen_slot == Some(Block::Seed)
                && bucket.len() > 1
            {
                let mut in_seed: BTreeSet<SymbolId> = BTreeSet::new();
                for v in 1..state.node_count() {
                    if state.membership(v) == Some(Block::Seed) {
                        if let NodeKind::Conc(s) = state.nodes()[v] {
                            in_seed.insert(s);
                        }
                    }
                }
                let novel: Vec<usize> = bucket
                    .iter()
                    .copied()
                    .filter(|&idx| match legal[idx] {
                        ForwardAction::AddNode(AddNodeKind::ConcIn { symbol, .. }) => {
                            !in_seed.contains(&symbol)
                        }
                        _ => false,
                    })
                    .collect();
                if !novel.is_empty() && rng.next_f64() < 0.70 {
                    return novel[(rng.next_u64() as usize) % novel.len()];
                }
            }
        }
        1 => {
            let mut active_slots: Vec<usize> = Vec::new();
            for &edge in &mask.connect_edges {
                let s = pair_slot(state, edge);
                if !active_slots.contains(&s) {
                    active_slots.push(s);
                }
            }
            let chosen_slot = active_slots[(rng.next_u64() as usize) % active_slots.len()];
            for (idx, a) in legal.iter().enumerate() {
                if let ForwardAction::Connect(edge) = *a {
                    if pair_slot(state, edge) == chosen_slot {
                        bucket.push(idx);
                    }
                }
            }
        }
        2 => {
            for (idx, a) in legal.iter().enumerate() {
                if matches!(a, ForwardAction::Abstract(_)) {
                    bucket.push(idx);
                }
            }
        }
        _ => {
            for (idx, a) in legal.iter().enumerate() {
                if matches!(a, ForwardAction::Stop) {
                    bucket.push(idx);
                }
            }
        }
    }
    if bucket.is_empty() {
        (rng.next_u64() as usize) % legal.len()
    } else {
        bucket[(rng.next_u64() as usize) % bucket.len()]
    }
}
#[allow(clippy::too_many_arguments)]
fn sample_forward_action_index(
    state: &HypothesisGraph,
    mask: &ForwardMask,
    legal: &[ForwardAction],
    log_probs: &[f64],
    temperature: f64,
    epsilon_hier: f64,
    abstract_boost: bool,
    rng: &mut SplitMix64,
) -> usize {
    if legal.len() == 1 {
        return 0;
    }
    if abstract_boost && epsilon_hier > 0.05 && state.var_count() > 0 {
        let bound = compute_bound_vars(state);
        let binding_same_as: Vec<usize> = legal
            .iter()
            .enumerate()
            .filter_map(|(idx, a)| match *a {
                ForwardAction::Connect(e) if e.kind == EdgeKind::SameAs => {
                    let cross = matches!(
                        (state.membership(e.src), state.membership(e.dst)),
                        (Some(Block::RuleLhs(_)), Some(Block::RuleRhs(_)))
                            | (Some(Block::RuleRhs(_)), Some(Block::RuleLhs(_)))
                    );
                    (cross && (!bound[e.src] || !bound[e.dst])).then_some(idx)
                }
                _ => None,
            })
            .collect();
        if !binding_same_as.is_empty() && rng.next_f64() < 0.65 {
            return binding_same_as[(rng.next_u64() as usize) % binding_same_as.len()];
        }

        let mut rules_needing_rhs_var: BTreeSet<NodeId> = BTreeSet::new();
        let mut rules_with_unbound_rhs_var: BTreeSet<NodeId> = BTreeSet::new();
        for v in 1..state.node_count() {
            if state.nodes()[v] == NodeKind::Var && !bound[v] {
                match state.membership(v) {
                    Some(Block::RuleLhs(r)) => {
                        rules_needing_rhs_var.insert(r);
                    }
                    Some(Block::RuleRhs(r)) => {
                        rules_with_unbound_rhs_var.insert(r);
                    }
                    _ => {}
                }
            }
        }
        rules_needing_rhs_var.retain(|r| !rules_with_unbound_rhs_var.contains(r));

        if !rules_needing_rhs_var.is_empty() {
            let rhs_abs: Vec<usize> = legal
                .iter()
                .enumerate()
                .filter_map(|(idx, a)| match *a {
                    ForwardAction::Abstract(v) => match state.membership(v) {
                        Some(Block::RuleRhs(r)) if rules_needing_rhs_var.contains(&r) => Some(idx),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            if !rhs_abs.is_empty() && rng.next_f64() < 0.55 {
                return rhs_abs[(rng.next_u64() as usize) % rhs_abs.len()];
            }
        }
    }
    if epsilon_hier > 0.0 && rng.next_f64() < epsilon_hier {
        return sample_hierarchical_uniform_index(state, mask, legal, abstract_boost, rng);
    }
    sample_from_log_probs(log_probs, temperature, 0.0, rng)
}
fn classify_var_abstraction(
    terminal_h: &HypothesisGraph,
    report: &crate::refutation::RefutationReport,
) -> (bool, bool, bool) {
    let has_bound_var =
        terminal_h.var_count() > 0 && compute_bound_vars(terminal_h).iter().any(|&b| b);
    let has_transport_var = terminal_h.var_count() > 0 && report.proj_transport > 1e-6;
    let has_poly_binding = report
        .outcome
        .var_distinct_bindings
        .values()
        .any(|syms| syms.len() >= 2);
    let has_dup_var = report.outcome.node_provenance.iter().any(|p| {
        matches!(
            p,
            crate::projector::ElementProvenance::RuleVar { rhs_copies, .. } if *rhs_copies >= 2
        )
    });
    let is_poly_abstract = has_transport_var
        && terminal_h.config().alphabet.len() >= 3
        && (has_poly_binding || has_dup_var);
    (has_bound_var, has_transport_var, is_poly_abstract)
}
#[allow(clippy::too_many_arguments)]
pub fn sample_on_policy_trajectory(
    backbone: &RelationalBackbone,
    obs: &ObservationGraph,
    graph_cfg: GraphConfig,
    ref_cfg: RefutationConfig,
    max_steps: usize,
    temperature: f64,
    epsilon_uniform: f64,
    rng_seed: u64,
) -> AbductiveTrajectory {
    sample_on_policy_with_boost(
        backbone,
        obs,
        graph_cfg,
        ref_cfg,
        max_steps,
        temperature,
        epsilon_uniform,
        false,
        rng_seed,
    )
}
#[allow(clippy::too_many_arguments)]
fn sample_on_policy_with_boost(
    backbone: &RelationalBackbone,
    obs: &ObservationGraph,
    graph_cfg: GraphConfig,
    ref_cfg: RefutationConfig,
    max_steps: usize,
    temperature: f64,
    epsilon_uniform: f64,
    abstract_boost: bool,
    rng_seed: u64,
) -> AbductiveTrajectory {
    let mut rng = SplitMix64::new(rng_seed);
    let mut state = HypothesisGraph::new(graph_cfg);
    let mut states = Vec::new();
    let mut residuals = Vec::new();
    let mut actions = Vec::new();
    let step_limit = max_steps.max(2);
    for step in 0..step_limit {
        let (_, residual) =
            project_and_residual(&state, obs, ref_cfg.projector_cfg, ref_cfg.residual_weights);
        let mask = state.forward_mask();
        let legal = mask.to_actions(&state.config().alphabet);
        let hit_exact_causal = mask.allow_stop
            && residual.is_zero()
            && residual.summary.generativity > 0.20
            && !residual.summary.exec_warning;
        let chosen = if (step + 1 == step_limit && mask.allow_stop) || hit_exact_causal {
            ForwardAction::Stop
        } else {
            let lps = backbone.forward_log_probs(&state, obs, &residual, &mask);
            let idx = sample_forward_action_index(
                &state,
                &mask,
                &legal,
                &lps,
                temperature,
                epsilon_uniform,
                abstract_boost,
                &mut rng,
            );
            legal[idx]
        };
        states.push(state.clone());
        residuals.push(residual);
        actions.push(chosen);
        if matches!(chosen, ForwardAction::Stop) {
            break;
        }
        state = state
            .apply_forward(&chosen)
            .expect("Action issue de ForwardMask toujours légale");
        if state
            .forward_mask()
            .to_actions(&state.config().alphabet)
            .is_empty()
        {
            break;
        }
    }
    if actions.last() != Some(&ForwardAction::Stop) {
        let (_, residual) =
            project_and_residual(&state, obs, ref_cfg.projector_cfg, ref_cfg.residual_weights);
        states.push(state);
        residuals.push(residual);
        actions.push(ForwardAction::Stop);
    }
    let terminal_h = states.last().expect("Au moins H_1 présent");
    let report = evaluate_phi_sharp(terminal_h, obs, ref_cfg);
    let fires_necessary = report.outcome.termination == TerminationReason::NormalForm
        && report.outcome.steps_executed > 0
        && report.necessary_rule_count() > 0;
    let (has_bound_var, has_transport_var, is_poly_abstract) =
        classify_var_abstraction(terminal_h, &report);
    let is_clean_causal = fires_necessary
        && report.residual.is_zero()
        && report.parasitic_rule_count() == 0
        && report.integrated_score > 0.05
        && report.log_phi_sharp > 0.5;
    AbductiveTrajectory {
        obs: obs.clone(),
        states,
        residuals,
        actions,
        log_phi_sharp: report.log_phi_sharp,
        terminal_residual_norm: report.residual.norm,
        generativity: report.generativity,
        fires_necessary,
        has_bound_var,
        has_transport_var,
        is_poly_abstract,
        is_clean_causal,
    }
}
fn fast_find_forward_to_key(
    state: &HypothesisGraph,
    target_key: &CanonicalKey,
) -> Option<ForwardAction> {
    if target_key.stopped && !state.is_stopped() {
        return state
            .is_legal_forward(&ForwardAction::Stop)
            .then_some(ForwardAction::Stop);
    }
    if target_key.nodes.len() == state.node_count() + 1 {
        let mut cur_counts: BTreeMap<NodeKind, usize> = BTreeMap::new();
        for &k in state.nodes() {
            *cur_counts.entry(k).or_insert(0) += 1;
        }
        for &k in &target_key.nodes {
            let c = cur_counts.entry(k).or_insert(0);
            if *c == 0 {
                match k {
                    NodeKind::Rule => {
                        let fa = ForwardAction::AddNode(AddNodeKind::Rule);
                        if state
                            .apply_forward(&fa)
                            .is_ok_and(|next| &next.canonical_key() == target_key)
                        {
                            return Some(fa);
                        }
                    }
                    NodeKind::Conc(sym) => {
                        let mask = state.forward_mask();
                        for (block, s) in mask.add_conc {
                            if s == sym {
                                let fa = ForwardAction::AddNode(AddNodeKind::ConcIn {
                                    block,
                                    symbol: s,
                                });
                                if state
                                    .apply_forward(&fa)
                                    .is_ok_and(|next| &next.canonical_key() == target_key)
                                {
                                    return Some(fa);
                                }
                            }
                        }
                    }
                    NodeKind::Seed | NodeKind::Var => {}
                }
                break;
            } else {
                *c -= 1;
            }
        }
    } else if target_key.edges.len() == state.edges().len() + 1 {
        let mut cur_ek: BTreeMap<EdgeKind, usize> = BTreeMap::new();
        for &e in state.edges() {
            *cur_ek.entry(e.kind).or_insert(0) += 1;
        }
        let mut added_ek: Option<EdgeKind> = None;
        for &e in &target_key.edges {
            let c = cur_ek.entry(e.kind).or_insert(0);
            if *c == 0 {
                added_ek = Some(e.kind);
                break;
            }
            *c -= 1;
        }
        if let Some(ek) = added_ek {
            let mask = state.forward_mask();
            for edge in mask.connect_edges {
                if edge.kind == ek {
                    let fa = ForwardAction::Connect(edge);
                    if state
                        .apply_forward(&fa)
                        .is_ok_and(|next| &next.canonical_key() == target_key)
                    {
                        return Some(fa);
                    }
                }
            }
        }
    } else {
        let mut target_conc: BTreeMap<SymbolId, usize> = BTreeMap::new();
        for &k in &target_key.nodes {
            if let NodeKind::Conc(sym) = k {
                *target_conc.entry(sym).or_insert(0) += 1;
            }
        }
        let mut removed_sym: Option<SymbolId> = None;
        for &k in state.nodes() {
            if let NodeKind::Conc(sym) = k {
                let c = target_conc.entry(sym).or_insert(0);
                if *c == 0 {
                    removed_sym = Some(sym);
                    break;
                }
                *c -= 1;
            }
        }
        let mask = state.forward_mask();
        for (v, &ok) in mask.abstract_nodes.iter().enumerate() {
            if ok && removed_sym.is_none_or(|s| state.nodes()[v] == NodeKind::Conc(s)) {
                let fa = ForwardAction::Abstract(v);
                if state
                    .apply_forward(&fa)
                    .is_ok_and(|next| &next.canonical_key() == target_key)
                {
                    return Some(fa);
                }
            }
        }
    }
    state.legal_forward_actions().into_iter().find(|a| {
        state
            .apply_forward(a)
            .is_ok_and(|next| &next.canonical_key() == target_key)
    })
}

#[allow(clippy::too_many_arguments)]
fn sample_back_and_forth_with_rng(
    backbone: &RelationalBackbone,
    base: &AbductiveTrajectory,
    back_steps: usize,
    max_total_steps: usize,
    ref_cfg: RefutationConfig,
    temperature: f64,
    epsilon_uniform: f64,
    rng: &mut SplitMix64,
    abstract_boost: bool,
) -> Option<AbductiveTrajectory> {
    let start_h = base.states.last()?.clone();
    let cfg = start_h.config().clone();
    let mut pivot = start_h;
    let steps_to_take = back_steps.min(pivot.potential().saturating_sub(1));
    for _ in 0..steps_to_take {
        if pivot.is_initial() {
            break;
        }
        let legal_b = pivot.legal_backward_actions();
        let idx = (rng.next_u64() as usize) % legal_b.len();
        pivot = pivot.apply_backward(&legal_b[idx]).ok()?;
    }
    let mut keys_rev = vec![pivot.canonical_key()];
    let mut cur = pivot;
    while !cur.is_initial() {
        let legal_b = cur.legal_backward_actions();
        let idx = (rng.next_u64() as usize) % legal_b.len();
        cur = cur.apply_backward(&legal_b[idx]).ok()?;
        keys_rev.push(cur.canonical_key());
    }
    keys_rev.reverse();
    let mut state = HypothesisGraph::new(cfg);
    let mut states = Vec::new();
    let mut residuals = Vec::new();
    let mut actions = Vec::new();
    for target_key in keys_rev.iter().skip(1) {
        let (_, res) = project_and_residual(
            &state,
            &base.obs,
            ref_cfg.projector_cfg,
            ref_cfg.residual_weights,
        );
        let fa = fast_find_forward_to_key(&state, target_key)?;
        let next = state.apply_forward(&fa).ok()?;
        states.push(state);
        residuals.push(res);
        actions.push(fa);
        state = next;
    }
    let prefix_len = states.len();
    let limit = max_total_steps.max(prefix_len + 4);
    while states.len() < limit {
        let (_, res) = project_and_residual(
            &state,
            &base.obs,
            ref_cfg.projector_cfg,
            ref_cfg.residual_weights,
        );
        let mask = state.forward_mask();
        let legal = mask.to_actions(&state.config().alphabet);
        if legal.is_empty() {
            break;
        }
        let hit_exact_causal = mask.allow_stop
            && res.is_zero()
            && res.summary.generativity > 0.20
            && !res.summary.exec_warning;
        let chosen = if (states.len() + 1 == limit && mask.allow_stop) || hit_exact_causal {
            ForwardAction::Stop
        } else {
            let mut lps = backbone.forward_log_probs(&state, &base.obs, &res, &mask);
            if back_steps == 0 && states.len() == prefix_len && legal.len() > 1 {
                if let Some(stop_pos) = legal.iter().position(|a| matches!(a, ForwardAction::Stop))
                {
                    lps[stop_pos] = -1e9;
                }
            }
            let idx = sample_forward_action_index(
                &state,
                &mask,
                &legal,
                &lps,
                temperature,
                epsilon_uniform,
                abstract_boost,
                rng,
            );
            legal[idx]
        };
        states.push(state.clone());
        residuals.push(res);
        actions.push(chosen);
        if matches!(chosen, ForwardAction::Stop) {
            break;
        }
        state = state.apply_forward(&chosen).ok()?;
    }
    if actions.last() != Some(&ForwardAction::Stop) {
        if state.is_initial() {
            return None;
        }
        let (_, res) = project_and_residual(
            &state,
            &base.obs,
            ref_cfg.projector_cfg,
            ref_cfg.residual_weights,
        );
        states.push(state);
        residuals.push(res);
        actions.push(ForwardAction::Stop);
    }
    let terminal_h = states.last()?;
    let report = evaluate_phi_sharp(terminal_h, &base.obs, ref_cfg);
    let fires_necessary = report.outcome.termination == TerminationReason::NormalForm
        && report.outcome.steps_executed > 0
        && report.necessary_rule_count() > 0;
    let is_clean_causal = fires_necessary
        && report.residual.is_zero()
        && report.parasitic_rule_count() == 0
        && report.integrated_score > 0.05
        && report.log_phi_sharp > 0.5;
    let (has_bound_var, has_transport_var, is_poly_abstract) =
        classify_var_abstraction(terminal_h, &report);
    Some(AbductiveTrajectory {
        obs: base.obs.clone(),
        states,
        residuals,
        actions,
        log_phi_sharp: report.log_phi_sharp,
        terminal_residual_norm: report.residual.norm,
        generativity: report.generativity,
        fires_necessary,
        has_bound_var,
        has_transport_var,
        is_poly_abstract,
        is_clean_causal,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn sample_back_and_forth_trajectory(
    backbone: &RelationalBackbone,
    base: &AbductiveTrajectory,
    back_steps: usize,
    max_total_steps: usize,
    ref_cfg: RefutationConfig,
    temperature: f64,
    epsilon_uniform: f64,
    rng_seed: u64,
) -> Option<AbductiveTrajectory> {
    let mut rng = SplitMix64::new(rng_seed);
    sample_back_and_forth_with_rng(
        backbone,
        base,
        back_steps,
        max_total_steps,
        ref_cfg,
        temperature,
        epsilon_uniform,
        &mut rng,
        false
    )
}

#[allow(clippy::too_many_arguments)]
fn run_local_search_gfn(
    backbone: &RelationalBackbone,
    initial: &AbductiveTrajectory,
    iterations: usize,
    proposals_per_iter: usize,
    max_back_steps: usize,
    max_total_steps: usize,
    ref_cfg: RefutationConfig,
    temperature: f64,
    epsilon_uniform: f64,
    abstract_boost: bool,
    metropolis_temp: f64,
    rng: &mut SplitMix64,
) -> Option<AbductiveTrajectory> {
    let mut current = initial.clone();
    let mut best = initial.clone();
    let mut improved = false;
    for iter in 0..iterations {
        let cur_pot = current
            .states
            .last()
            .map_or(1, HypothesisGraph::potential)
            .saturating_sub(1);
        if cur_pot == 0 {
            break;
        }
        let mut best_prop: Option<AbductiveTrajectory> = None;
        for p in 0..proposals_per_iter.max(1) {
            let eff_back =
                if current.terminal_residual_norm > 1e-9 && current.fires_necessary && p == 0 {
                    0
                } else {
                    let deep = match iter % 3 {
                        0 => 1 + ((rng.next_u64() as usize) % cur_pot.min(3).max(1)),
                        1 => 1 + ((rng.next_u64() as usize) % max_back_steps.min(cur_pot).max(1)),
                        _ => {
                            let lo = (cur_pot / 3).max(1);
                            let hi = cur_pot.max(lo);
                            lo + ((rng.next_u64() as usize) % (hi - lo + 1))
                        }
                    };
                    let radii = [1usize, 2.min(cur_pot).max(1), 3.min(cur_pot).max(1), deep];
                    radii[(rng.next_u64() as usize) % radii.len()]
                };
            if let Some(cand) = sample_back_and_forth_with_rng(
                backbone,
                &current,
                eff_back,
                max_total_steps,
                ref_cfg,
                temperature,
                epsilon_uniform,
                rng,
                abstract_boost,
            ) {
                if best_prop
                    .as_ref()
                    .is_none_or(|b| cand.log_phi_sharp > b.log_phi_sharp)
                {
                    best_prop = Some(cand);
                }
            }
        }
        let Some(cand) = best_prop else {
            continue;
        };
        if cand.log_phi_sharp > best.log_phi_sharp + 1e-12 {
            best = cand.clone();
            improved = true;
        }
        let delta = cand.log_phi_sharp - current.log_phi_sharp;
        let accept = if delta >= 0.0 {
            true
        } else if metropolis_temp > 1e-6 {
            let p = (delta / metropolis_temp).clamp(-50.0, 0.0).exp();
            rng.next_f64() < p
        } else {
            false
        };
        if accept {
            current = cand;
        }
    }
    improved.then_some(best)
}

fn sample_from_log_probs(
    log_probs: &[f64],
    temperature: f64,
    epsilon_uniform: f64,
    rng: &mut SplitMix64,
) -> usize {
    debug_assert!(!log_probs.is_empty());
    if log_probs.len() == 1 {
        return 0;
    }
    if epsilon_uniform > 0.0 && rng.next_f64() < epsilon_uniform {
        return (rng.next_u64() as usize) % log_probs.len();
    }
    let temp = temperature.max(1e-6);
    let max_lp = log_probs
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut weights = Vec::with_capacity(log_probs.len());
    let mut sum = 0.0;
    for &lp in log_probs {
        let w = if lp.is_finite() {
            ((lp - max_lp) / temp).clamp(-500.0, 0.0).exp()
        } else {
            0.0
        };
        weights.push(w);
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return (rng.next_u64() as usize) % log_probs.len();
    }
    let mut target = rng.next_f64() * sum;
    for (idx, &w) in weights.iter().enumerate() {
        target -= w;
        if target <= 0.0 {
            return idx;
        }
    }
    log_probs.len() - 1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParamSlice {
    offset: usize,
    len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParamMat {
    offset: usize,
    rows: usize,
    cols: usize,
}

type TapeNode = usize;

enum TapeOp {
    Const,
    Param(ParamSlice),
    Add(TapeNode, TapeNode),
    AddBias(TapeNode, ParamSlice),
    Tanh(TapeNode),
    MatVec {
        mat: ParamMat,
        x: TapeNode,
    },
    Dot(TapeNode, TapeNode),
    Bilinear {
        mat: ParamMat,
        u: TapeNode,
        v: TapeNode,
    },
    MeanPool(Vec<TapeNode>),
    Concat(Vec<TapeNode>),
    LogSoftmax(TapeNode),
    Index(TapeNode, usize),
    LogSumExp(Vec<TapeNode>),
    LinearComb {
        const_bias: f64,
        terms: Vec<(f64, TapeNode)>,
    },
    Huber {
        x: TapeNode,
        delta: f64,
    },
}

struct TensorTape {
    values: Vec<Vec<f64>>,
    ops: Vec<TapeOp>,
}

impl TensorTape {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            ops: Vec::new(),
        }
    }

    fn push(&mut self, val: Vec<f64>, op: TapeOp) -> TapeNode {
        let id = self.values.len();
        self.values.push(val);
        self.ops.push(op);
        id
    }

    #[inline]
    fn val(&self, node: TapeNode) -> &[f64] {
        &self.values[node]
    }

    #[inline]
    fn scalar(&self, node: TapeNode) -> f64 {
        debug_assert_eq!(self.values[node].len(), 1);
        self.values[node][0]
    }

    fn const_vec(&mut self, v: Vec<f64>) -> TapeNode {
        self.push(v, TapeOp::Const)
    }

    fn const_scalar(&mut self, c: f64) -> TapeNode {
        self.push(vec![c], TapeOp::Const)
    }

    fn param(&mut self, params: &[f64], s: ParamSlice) -> TapeNode {
        self.push(params[s.offset..s.offset + s.len].to_vec(), TapeOp::Param(s))
    }

    fn add(&mut self, a: TapeNode, b: TapeNode) -> TapeNode {
        let va = &self.values[a];
        let vb = &self.values[b];
        debug_assert_eq!(va.len(), vb.len());
        let out: Vec<f64> = va.iter().zip(vb.iter()).map(|(&x, &y)| x + y).collect();
        self.push(out, TapeOp::Add(a, b))
    }

    fn add_bias(&mut self, params: &[f64], x: TapeNode, bias: ParamSlice) -> TapeNode {
        let vx = &self.values[x];
        debug_assert_eq!(vx.len(), bias.len);
        let b = &params[bias.offset..bias.offset + bias.len];
        let out: Vec<f64> = vx.iter().zip(b.iter()).map(|(&xi, &bi)| xi + bi).collect();
        self.push(out, TapeOp::AddBias(x, bias))
    }

    fn tanh(&mut self, x: TapeNode) -> TapeNode {
        let out: Vec<f64> = self.values[x].iter().map(|&v| v.tanh()).collect();
        self.push(out, TapeOp::Tanh(x))
    }

    fn matvec(&mut self, params: &[f64], mat: ParamMat, x: TapeNode) -> TapeNode {
        let vx = &self.values[x];
        debug_assert_eq!(vx.len(), mat.cols);
        let w = &params[mat.offset..mat.offset + mat.rows * mat.cols];
        let mut out = vec![0.0; mat.rows];
        for r in 0..mat.rows {
            let row = &w[r * mat.cols..(r + 1) * mat.cols];
            let mut acc = 0.0;
            for c in 0..mat.cols {
                acc += row[c] * vx[c];
            }
            out[r] = acc;
        }
        self.push(out, TapeOp::MatVec { mat, x })
    }

    fn linear(&mut self, params: &[f64], mat: ParamMat, bias: ParamSlice, x: TapeNode) -> TapeNode {
        let mv = self.matvec(params, mat, x);
        self.add_bias(params, mv, bias)
    }

    fn dot(&mut self, a: TapeNode, b: TapeNode) -> TapeNode {
        let va = &self.values[a];
        let vb = &self.values[b];
        debug_assert_eq!(va.len(), vb.len());
        let s: f64 = va.iter().zip(vb.iter()).map(|(&x, &y)| x * y).sum();
        self.push(vec![s], TapeOp::Dot(a, b))
    }

    fn bilinear(&mut self, params: &[f64], mat: ParamMat, u: TapeNode, v: TapeNode) -> TapeNode {
        let vu = &self.values[u];
        let vv = &self.values[v];
        debug_assert_eq!(vu.len(), mat.rows);
        debug_assert_eq!(vv.len(), mat.cols);
        let w = &params[mat.offset..mat.offset + mat.rows * mat.cols];
        let mut acc = 0.0;
        for r in 0..mat.rows {
            let ur = vu[r];
            let row = &w[r * mat.cols..(r + 1) * mat.cols];
            let mut inner = 0.0;
            for c in 0..mat.cols {
                inner += row[c] * vv[c];
            }
            acc += ur * inner;
        }
        self.push(vec![acc], TapeOp::Bilinear { mat, u, v })
    }

    fn mean_pool(&mut self, nodes: Vec<TapeNode>, dim: usize) -> TapeNode {
        if nodes.is_empty() {
            return self.const_vec(vec![0.0; dim]);
        }
        let inv_k = 1.0 / (nodes.len() as f64);
        let mut out = vec![0.0; dim];
        for &nid in &nodes {
            let v = &self.values[nid];
            debug_assert_eq!(v.len(), dim);
            for i in 0..dim {
                out[i] += v[i] * inv_k;
            }
        }
        self.push(out, TapeOp::MeanPool(nodes))
    }

    fn concat(&mut self, nodes: Vec<TapeNode>) -> TapeNode {
        let total: usize = nodes.iter().map(|&n| self.values[n].len()).sum();
        let mut out = Vec::with_capacity(total);
        for &nid in &nodes {
            out.extend_from_slice(&self.values[nid]);
        }
        self.push(out, TapeOp::Concat(nodes))
    }

    fn log_softmax(&mut self, x: TapeNode) -> TapeNode {
        let vx = &self.values[x];
        debug_assert!(!vx.is_empty());
        let max_v = vx.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = vx.iter().map(|&v| (v - max_v).exp()).sum();
        let lse = max_v + sum_exp.ln();
        let out: Vec<f64> = vx.iter().map(|&v| v - lse).collect();
        self.push(out, TapeOp::LogSoftmax(x))
    }

    fn index(&mut self, x: TapeNode, idx: usize) -> TapeNode {
        let v = self.values[x][idx];
        self.push(vec![v], TapeOp::Index(x, idx))
    }

    fn log_sum_exp(&mut self, scalars: Vec<TapeNode>) -> TapeNode {
        debug_assert!(!scalars.is_empty());
        if scalars.len() == 1 {
            return scalars[0];
        }
        let max_v = scalars
            .iter()
            .map(|&n| self.values[n][0])
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = scalars
            .iter()
            .map(|&n| (self.values[n][0] - max_v).exp())
            .sum();
        let out = max_v + sum_exp.ln();
        self.push(vec![out], TapeOp::LogSumExp(scalars))
    }

    fn linear_comb(&mut self, const_bias: f64, terms: Vec<(f64, TapeNode)>) -> TapeNode {
        let mut acc = const_bias;
        for &(c, n) in &terms {
            acc += c * self.values[n][0];
        }
        self.push(vec![acc], TapeOp::LinearComb { const_bias, terms })
    }

    fn huber(&mut self, x: TapeNode, delta: f64) -> TapeNode {
        let v = self.values[x][0];
        let av = v.abs();
        let out = if av <= delta {
            0.5 * v * v
        } else {
            delta * (av - 0.5 * delta)
        };
        self.push(vec![out], TapeOp::Huber { x, delta })
    }

    fn backward(&self, loss_node: TapeNode, params: &[f64], param_grads: &mut [f64]) {
        debug_assert_eq!(self.values[loss_node].len(), 1);
        debug_assert_eq!(params.len(), param_grads.len());
        let mut grads: Vec<Vec<f64>> = self.values.iter().map(|v| vec![0.0; v.len()]).collect();
        grads[loss_node][0] = 1.0;
        for node_id in (0..=loss_node).rev() {
            let gy = grads[node_id].clone();
            if gy.iter().all(|&g| g == 0.0) {
                continue;
            }
            match &self.ops[node_id] {
                TapeOp::Const => {}
                TapeOp::Param(s) => {
                    for i in 0..s.len {
                        param_grads[s.offset + i] += gy[i];
                    }
                }
                TapeOp::Add(a, b) => {
                    for i in 0..gy.len() {
                        grads[*a][i] += gy[i];
                        grads[*b][i] += gy[i];
                    }
                }
                TapeOp::AddBias(x, bias) => {
                    for i in 0..bias.len {
                        grads[*x][i] += gy[i];
                        param_grads[bias.offset + i] += gy[i];
                    }
                }
                TapeOp::Tanh(x) => {
                    let y = &self.values[node_id];
                    for i in 0..gy.len() {
                        grads[*x][i] += gy[i] * (1.0 - y[i] * y[i]);
                    }
                }
                TapeOp::MatVec { mat, x } => {
                    let vx = &self.values[*x];
                    let w = &params[mat.offset..mat.offset + mat.rows * mat.cols];
                    let gx = &mut grads[*x];
                    for r in 0..mat.rows {
                        let gyr = gy[r];
                        let row_off = mat.offset + r * mat.cols;
                        let row_w = &w[r * mat.cols..(r + 1) * mat.cols];
                        for c in 0..mat.cols {
                            param_grads[row_off + c] += gyr * vx[c];
                            gx[c] += gyr * row_w[c];
                        }
                    }
                }
                TapeOp::Dot(a, b) => {
                    let g = gy[0];
                    let va = &self.values[*a];
                    let vb = &self.values[*b];
                    for i in 0..va.len() {
                        grads[*a][i] += g * vb[i];
                        grads[*b][i] += g * va[i];
                    }
                }
                TapeOp::Bilinear { mat, u, v } => {
                    let g = gy[0];
                    let vu = &self.values[*u];
                    let vv = &self.values[*v];
                    let w = &params[mat.offset..mat.offset + mat.rows * mat.cols];
                    let mut gu_add = vec![0.0; mat.rows];
                    let mut gv_add = vec![0.0; mat.cols];
                    for r in 0..mat.rows {
                        let ur = vu[r];
                        let row_off = mat.offset + r * mat.cols;
                        let row_w = &w[r * mat.cols..(r + 1) * mat.cols];
                        let mut acc_u = 0.0;
                        for c in 0..mat.cols {
                            let vc = vv[c];
                            param_grads[row_off + c] += g * ur * vc;
                            acc_u += row_w[c] * vc;
                            gv_add[c] += g * ur * row_w[c];
                        }
                        gu_add[r] = g * acc_u;
                    }
                    for r in 0..mat.rows {
                        grads[*u][r] += gu_add[r];
                    }
                    for c in 0..mat.cols {
                        grads[*v][c] += gv_add[c];
                    }
                }
                TapeOp::MeanPool(nodes) => {
                    let inv_k = 1.0 / (nodes.len() as f64);
                    for &nid in nodes {
                        for i in 0..gy.len() {
                            grads[nid][i] += gy[i] * inv_k;
                        }
                    }
                }
                TapeOp::Concat(nodes) => {
                    let mut pos = 0usize;
                    for &nid in nodes {
                        let len = self.values[nid].len();
                        for i in 0..len {
                            grads[nid][i] += gy[pos + i];
                        }
                        pos += len;
                    }
                }
                TapeOp::LogSoftmax(x) => {
                    let y = &self.values[node_id];
                    let sum_gy: f64 = gy.iter().sum();
                    for i in 0..gy.len() {
                        grads[*x][i] += gy[i] - y[i].exp() * sum_gy;
                    }
                }
                TapeOp::Index(x, idx) => {
                    grads[*x][*idx] += gy[0];
                }
                TapeOp::LogSumExp(scalars) => {
                    let g = gy[0];
                    let lse = self.values[node_id][0];
                    for &nid in scalars {
                        let p = (self.values[nid][0] - lse).exp();
                        grads[nid][0] += g * p;
                    }
                }
                TapeOp::LinearComb {
                    const_bias: _,
                    terms,
                } => {
                    let g = gy[0];
                    for &(c, nid) in terms {
                        grads[nid][0] += g * c;
                    }
                }
                TapeOp::Huber { x, delta } => {
                    let vx = self.values[*x][0];
                    grads[*x][0] += vx.clamp(-*delta, *delta) * gy[0];
                }
            }
        }
    }
}

struct TripartiteGraph {
    node_feats: Vec<Vec<f64>>,
    global_res: Vec<f64>,
    obs_range: (usize, usize),
    hyp_range: (usize, usize),
    sym_range: (usize, usize),
    edges: Vec<(usize, usize, usize)>,
}

fn build_tripartite_graph(
    state: &HypothesisGraph,
    obs: &ObservationGraph,
    residual: &ResidualGraph,
) -> TripartiteGraph {
    let n_obs = obs.node_count();
    let n_hyp = state.node_count();
    let alphabet = &state.config().alphabet;
    let n_sym = alphabet.len();
    let obs_offset = 0usize;
    let hyp_offset = n_obs;
    let sym_offset = n_obs + n_hyp;
    let total_nodes = n_obs + n_hyp + n_sym;
    let mut sym_to_local: BTreeMap<SymbolId, usize> = BTreeMap::new();
    for (idx, &sym) in alphabet.iter().enumerate() {
        sym_to_local.insert(sym, idx);
    }
    let mut obs_matched = vec![false; n_obs];
    let mut obs_conflict = vec![false; n_obs];
    let mut obs_missing = vec![false; n_obs];
    for al in &residual.aligned_nodes {
        match al.status {
            NodeAlignmentStatus::Matched(_) => obs_matched[al.obs_node] = true,
            NodeAlignmentStatus::Conflict { .. } => obs_conflict[al.obs_node] = true,
        }
    }
    for &(u, _) in &residual.missing_nodes {
        obs_missing[u] = true;
    }
    let mut sym_missing_cnt = vec![0usize; n_sym];
    for &(_, sym) in &residual.missing_nodes {
        if let Some(&idx) = sym_to_local.get(&sym) {
            sym_missing_cnt[idx] += 1;
        }
    }
    let mut sym_excess_cnt = vec![0usize; n_sym];
    for &(_, sym) in &residual.excess_nodes {
        if let Some(&idx) = sym_to_local.get(&sym) {
            sym_excess_cnt[idx] += 1;
        }
    }
    let mut obs_err_edges = vec![0usize; n_obs];
    let mut edges: Vec<(usize, usize, usize)> = Vec::new();
    for &e in &obs.edges {
        let et = if e.rel == 0 { 0 } else { 1 };
        edges.push((obs_offset + e.src, obs_offset + e.dst, et));
    }
    for re in &residual.edges {
        if let Some((u, v)) = re.obs_endpoints {
            match re.kind {
                ResidualEdgeKind::Missing(_) => {
                    edges.push((obs_offset + u, obs_offset + v, 2));
                    obs_err_edges[u] += 1;
                    obs_err_edges[v] += 1;
                }
                ResidualEdgeKind::Conflict { .. } => {
                    edges.push((obs_offset + u, obs_offset + v, 3));
                    obs_err_edges[u] += 1;
                    obs_err_edges[v] += 1;
                }
                ResidualEdgeKind::Matched(_) | ResidualEdgeKind::Excess(_) => {}
            }
        }
    }
    for &e in state.edges() {
        let u = hyp_offset + e.src;
        let v = hyp_offset + e.dst;
        match e.kind {
            EdgeKind::InSeed => edges.push((u, v, 4)),
            EdgeKind::InLhs => edges.push((u, v, 5)),
            EdgeKind::InRhs => edges.push((u, v, 6)),
            EdgeKind::Struct(0) => edges.push((u, v, 7)),
            EdgeKind::Struct(_) => edges.push((u, v, 8)),
            EdgeKind::SameAs => {
                edges.push((u, v, 9));
                edges.push((v, u, 9));
            }
        }
    }
    for (u, &sym) in obs.nodes.iter().enumerate() {
        if let Some(&s_idx) = sym_to_local.get(&sym) {
            edges.push((obs_offset + u, sym_offset + s_idx, 10));
        }
    }
    let mut sym_seed_cnt = vec![0usize; n_sym];
    let mut sym_lhs_cnt = vec![0usize; n_sym];
    let mut sym_rhs_cnt = vec![0usize; n_sym];
    for (v, &kind) in state.nodes().iter().enumerate() {
        if let NodeKind::Conc(sym) = kind {
            if let Some(&s_idx) = sym_to_local.get(&sym) {
                match state.membership(v) {
                    Some(Block::Seed) => {
                        sym_seed_cnt[s_idx] += 1;
                        edges.push((hyp_offset + v, sym_offset + s_idx, 11));
                    }
                    Some(Block::RuleLhs(_)) => {
                        sym_lhs_cnt[s_idx] += 1;
                        edges.push((hyp_offset + v, sym_offset + s_idx, 16));
                    }
                    Some(Block::RuleRhs(_)) => {
                        sym_rhs_cnt[s_idx] += 1;
                        edges.push((hyp_offset + v, sym_offset + s_idx, 17));
                    }
                    None => {
                        edges.push((hyp_offset + v, sym_offset + s_idx, 11));
                    }
                }
            }
        }
    }
    let mut sym_obs_r0: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut sym_obs_r1: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &e in &obs.edges {
        if let (Some(&su), Some(&sv)) = (
            sym_to_local.get(&obs.nodes[e.src]),
            sym_to_local.get(&obs.nodes[e.dst]),
        ) {
            if e.rel == 0 {
                sym_obs_r0.insert((su, sv));
            } else {
                sym_obs_r1.insert((su, sv));
            }
        }
    }
    let mut sym_miss_r0: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut sym_miss_r1: BTreeSet<(usize, usize)> = BTreeSet::new();
    for re in &residual.edges {
        if let Some((u, v)) = re.obs_endpoints {
            let expected_rel = match re.kind {
                ResidualEdgeKind::Missing(r) => Some(r),
                ResidualEdgeKind::Conflict { expected_rel, .. } => Some(expected_rel),
                ResidualEdgeKind::Matched(_) | ResidualEdgeKind::Excess(_) => None,
            };
            if let Some(rel) = expected_rel {
                if let (Some(&su), Some(&sv)) = (
                    sym_to_local.get(&obs.nodes[u]),
                    sym_to_local.get(&obs.nodes[v]),
                ) {
                    if rel == 0 {
                        sym_miss_r0.insert((su, sv));
                    } else {
                        sym_miss_r1.insert((su, sv));
                    }
                }
            }
        }
    }
    for (su, sv) in sym_obs_r0 {
        edges.push((sym_offset + su, sym_offset + sv, 12));
    }
    for (su, sv) in sym_obs_r1 {
        edges.push((sym_offset + su, sym_offset + sv, 13));
    }
    for (su, sv) in sym_miss_r0 {
        edges.push((sym_offset + su, sym_offset + sv, 14));
    }
    for (su, sv) in sym_miss_r1 {
        edges.push((sym_offset + su, sym_offset + sv, 15));
    }
    let mut in_deg = vec![0usize; total_nodes];
    let mut out_deg = vec![0usize; total_nodes];
    for &(u, v, _) in &edges {
        out_deg[u] += 1;
        in_deg[v] += 1;
    }
    let r0 = residual.summary.r0.max(1.0);
    let norm_res = residual.norm / r0;
    let norm_scaled = norm_res / (norm_res + 1.0);
    let denom_obs = (n_obs.max(1)) as f64;
    let mut node_feats = vec![vec![0.0; NODE_FEAT_DIM]; total_nodes];
    for u in 0..n_obs {
        let f = &mut node_feats[obs_offset + u];
        f[0] = 1.0;
        f[6] = f64::from(u8::from(obs_matched[u]));
        f[7] = f64::from(u8::from(obs_missing[u]));
        f[8] = f64::from(u8::from(obs_conflict[u]));
        let err_e = obs_err_edges[u] as f64;
        f[9] = err_e / (err_e + 1.0);
        f[11] = (in_deg[obs_offset + u] as f64) / ((in_deg[obs_offset + u] + 1) as f64);
        f[12] = (out_deg[obs_offset + u] as f64) / ((out_deg[obs_offset + u] + 1) as f64);
        f[13] = norm_scaled;
    }
    let mut rule_lhs_cnt = vec![0usize; n_hyp];
    let mut rule_rhs_cnt = vec![0usize; n_hyp];
    for &e in state.edges() {
        match e.kind {
            EdgeKind::InLhs => rule_lhs_cnt[e.src] += 1,
            EdgeKind::InRhs => rule_rhs_cnt[e.src] += 1,
            _ => {}
        }
    }
    let rule_diag = CompiledPtgrs::compile(state).rule_diagnostics();
    let bound_vars = compute_bound_vars(state);
    for (v, &kind) in state.nodes().iter().enumerate() {
        let gid = hyp_offset + v;
        let f = &mut node_feats[gid];
        match kind {
            NodeKind::Seed => {
                f[1] = 1.0;
                f[6] = f64::from(u8::from(residual.summary.exec_steps > 0));
                f[7] = (residual.summary.rule_generated_nodes as f64)
                    / (residual.summary.predicted_nodes.max(1) as f64);
                f[8] = f64::from(u8::from(residual.summary.exec_warning));
                f[9] = residual.summary.generativity;
            }
            NodeKind::Rule => {
                f[2] = 1.0;
                let lc = rule_lhs_cnt[v] as f64;
                let rc = rule_rhs_cnt[v] as f64;
                f[6] = lc / (lc + 2.0);
                f[7] = rc / (rc + 2.0);
                let is_compiled = rule_diag.contains_key(&v);
                let matches_seed = rule_diag.get(&v).copied().unwrap_or(false);
                f[8] = f64::from(u8::from(is_compiled));
                f[9] = f64::from(u8::from(matches_seed));
            }
            NodeKind::Conc(_) | NodeKind::Var => {
                if kind == NodeKind::Var {
                    f[4] = 1.0;
                } else {
                    f[3] = 1.0;
                }
                let mem = state.membership(v);
                match mem {
                    Some(Block::Seed) => f[6] = 1.0,
                    Some(Block::RuleLhs(_)) => f[7] = 1.0,
                    Some(Block::RuleRhs(_)) => f[8] = 1.0,
                    None => {}
                }
                f[9] = if kind == NodeKind::Var {
                    f64::from(u8::from(bound_vars[v]))
                } else {
                    f64::from(u8::from(mem.is_some()))
                };
            }
        }
        let deg_h = state.total_degree(v) as f64;
        f[10] = deg_h / (deg_h + 1.0);
        f[11] = (in_deg[gid] as f64) / ((in_deg[gid] + 1) as f64);
        f[12] = (out_deg[gid] as f64) / ((out_deg[gid] + 1) as f64);
        f[13] = norm_scaled;
    }
    for s in 0..n_sym {
        let gid = sym_offset + s;
        let f = &mut node_feats[gid];
        f[5] = 1.0;
        f[6] = (sym_seed_cnt[s] as f64) / denom_obs;
        f[7] = (sym_lhs_cnt[s] as f64) / denom_obs;
        f[8] = (sym_rhs_cnt[s] as f64) / denom_obs;
        f[9] = (sym_missing_cnt[s] as f64) / denom_obs;
        f[10] = (sym_excess_cnt[s] as f64) / denom_obs;
        f[11] = (in_deg[gid] as f64) / ((in_deg[gid] + 1) as f64);
        f[12] = (out_deg[gid] as f64) / ((out_deg[gid] + 1) as f64);
        f[13] = norm_scaled;
    }
    let s = &residual.summary;
    let global_res = vec![
        norm_scaled,
        (s.missing_nodes as f64) / denom_obs,
        (s.excess_nodes as f64) / denom_obs,
        (s.conflict_nodes as f64) / denom_obs,
        ((s.missing_edges + s.excess_edges + s.conflict_edges) as f64)
            / ((obs.edge_count().max(1)) as f64),
    ];
    TripartiteGraph {
        node_feats,
        global_res,
        obs_range: (obs_offset, obs_offset + n_obs),
        hyp_range: (hyp_offset, hyp_offset + n_hyp),
        sym_range: (sym_offset, sym_offset + n_sym),
        edges,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackboneConfig {
    pub hidden_dim: usize,
    pub num_layers: usize,
}

impl Default for BackboneConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 24,
            num_layers: 3,
        }
    }
}

#[derive(Clone, Debug)]
struct LayerLayout {
    w_fwd: [ParamMat; NUM_TRIPARTITE_EDGE_TYPES],
    w_bwd: [ParamMat; NUM_TRIPARTITE_EDGE_TYPES],
    w_self: ParamMat,
    b_layer: ParamSlice,
}

#[derive(Clone, Debug)]
struct ParamLayout {
    in_w: ParamMat,
    in_b: ParamSlice,
    layers: Vec<LayerLayout>,
    global_w: ParamMat,
    global_b: ParamSlice,
    flow_w1: ParamMat,
    flow_b1: ParamSlice,
    flow_w2: ParamSlice,
    flow_b2: ParamSlice,
    flow_param_range: (usize, usize),
    pf_fam_w: ParamMat,
    pf_fam_b: ParamSlice,
    pf_add_rule_w: ParamSlice,
    pf_add_rule_b: ParamSlice,
    pf_add_sym_w: [ParamSlice; 3],
    pf_add_conc_b: ParamSlice,
    pf_add_slot_w: [ParamSlice; 3],
    pf_add_slot_ctx_w: ParamMat,
    pf_add_slot_ctx_b: ParamSlice,
    pf_add_sym_bilin: [ParamMat; 3],
    pf_conn_type_w: ParamMat,
    pf_conn_type_b: ParamSlice,
    pf_conn_bilin: [ParamMat; NUM_CONNECT_CATS],
    pf_conn_pair_w: [ParamSlice; NUM_PAIR_SLOTS],
    pb_del_edge_pair_w: [ParamSlice; NUM_PAIR_SLOTS],
    pf_abs_w: ParamSlice,
    pf_abs_b: ParamSlice,
    pb_fam_w: ParamMat,
    pb_fam_b: ParamSlice,
    pb_del_node_w: ParamSlice,
    pb_del_node_b: ParamSlice,
    pb_del_edge_bilin: [ParamMat; NUM_CONNECT_CATS],
    pb_del_edge_b: ParamSlice,
    pb_unabs_node_w: ParamSlice,
    pb_unabs_sym_bilin: ParamMat,
    total_params: usize,
}

struct ParamAllocator {
    offset: usize,
}

impl ParamAllocator {
    fn new() -> Self {
        Self { offset: 0 }
    }

    fn slice(&mut self, len: usize) -> ParamSlice {
        let s = ParamSlice {
            offset: self.offset,
            len,
        };
        self.offset += len;
        s
    }

    fn mat(&mut self, rows: usize, cols: usize) -> ParamMat {
        let m = ParamMat {
            offset: self.offset,
            rows,
            cols,
        };
        self.offset += rows * cols;
        m
    }
}

impl ParamLayout {
    fn build(cfg: BackboneConfig) -> Self {
        let d = cfg.hidden_dim;
        let mut a = ParamAllocator::new();
        let in_w = a.mat(d, NODE_FEAT_DIM);
        let in_b = a.slice(d);
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let w_fwd = std::array::from_fn(|_| a.mat(d, d));
            let w_bwd = std::array::from_fn(|_| a.mat(d, d));
            let w_self = a.mat(d, d);
            let b_layer = a.slice(d);
            layers.push(LayerLayout {
                w_fwd,
                w_bwd,
                w_self,
                b_layer,
            });
        }
        let global_w = a.mat(d, 3 * d + GLOBAL_RES_DIM);
        let global_b = a.slice(d);
        let flow_start = a.offset;
        let flow_w1 = a.mat(d, d);
        let flow_b1 = a.slice(d);
        let flow_w2 = a.slice(d);
        let flow_b2 = a.slice(1);
        let flow_param_range = (flow_start, a.offset);
        let pf_fam_w = a.mat(4, d);
        let pf_fam_b = a.slice(4);
        let pf_add_rule_w = a.slice(d);
        let pf_add_rule_b = a.slice(1);
        let pf_add_sym_w = std::array::from_fn(|_| a.slice(d));
        let pf_add_conc_b = a.slice(1);
        let pf_add_slot_w = std::array::from_fn(|_| a.slice(d));
        let pf_add_slot_ctx_w = a.mat(3, d);
        let pf_add_slot_ctx_b = a.slice(3);
        let pf_add_sym_bilin = std::array::from_fn(|_| a.mat(d, d));
        let pf_conn_type_w = a.mat(NUM_CONNECT_CATS, d);
        let pf_conn_type_b = a.slice(NUM_CONNECT_CATS);
        let pf_conn_bilin = std::array::from_fn(|_| a.mat(d, d));
        let pf_conn_pair_w = std::array::from_fn(|_| a.slice(PAIR_FEAT_DIM));
        let pb_del_edge_pair_w = std::array::from_fn(|_| a.slice(PAIR_FEAT_DIM));
        let pf_abs_w = a.slice(d);
        let pf_abs_b = a.slice(1);
        let pb_fam_w = a.mat(4, d);
        let pb_fam_b = a.slice(4);
        let pb_del_node_w = a.slice(d);
        let pb_del_node_b = a.slice(1);
        let pb_del_edge_bilin = std::array::from_fn(|_| a.mat(d, d));
        let pb_del_edge_b = a.slice(NUM_CONNECT_CATS);
        let pb_unabs_node_w = a.slice(d);
        let pb_unabs_sym_bilin = a.mat(d, d);
        Self {
            in_w,
            in_b,
            layers,
            global_w,
            global_b,
            flow_w1,
            flow_b1,
            flow_w2,
            flow_b2,
            flow_param_range,
            pf_fam_w,
            pf_fam_b,
            pf_add_rule_w,
            pf_add_rule_b,
            pf_add_sym_w,
            pf_add_conc_b,
            pf_add_slot_w,
            pf_add_slot_ctx_w,
            pf_add_slot_ctx_b,
            pf_add_sym_bilin,
            pf_conn_type_w,
            pf_conn_type_b,
            pf_conn_bilin,
            pf_conn_pair_w,
            pb_del_edge_pair_w,
            pf_abs_w,
            pf_abs_b,
            pb_fam_w,
            pb_fam_b,
            pb_del_node_w,
            pb_del_node_b,
            pb_del_edge_bilin,
            pb_del_edge_b,
            pb_unabs_node_w,
            pb_unabs_sym_bilin,
            total_params: a.offset,
        }
    }
}

struct PairRelationContext {
    obs_rel_counts: BTreeMap<(SymbolId, SymbolId, u8), usize>,
    missing_rel_set: BTreeSet<(SymbolId, SymbolId, u8)>,
    seed_rel_set: BTreeSet<(SymbolId, SymbolId, u8)>,
    lhs_rel_set: BTreeSet<(SymbolId, SymbolId, u8)>,
    max_obs_edge_count: f64,
    struct_out_deg: Vec<usize>,
    struct_in_deg: Vec<usize>,
    weak_comp: Vec<usize>,
    var_is_bound: Vec<bool>,
}

impl PairRelationContext {
    fn build(state: &HypothesisGraph, obs: &ObservationGraph, residual: &ResidualGraph) -> Self {
        let mut obs_rel_counts: BTreeMap<(SymbolId, SymbolId, u8), usize> = BTreeMap::new();
        let mut max_cnt = 1usize;
        for &e in &obs.edges {
            let key = (obs.nodes[e.src], obs.nodes[e.dst], e.rel);
            let c = obs_rel_counts.entry(key).or_insert(0);
            *c += 1;
            if *c > max_cnt {
                max_cnt = *c;
            }
        }
        let mut missing_rel_set: BTreeSet<(SymbolId, SymbolId, u8)> = BTreeSet::new();
        for re in &residual.edges {
            if let Some((u, v)) = re.obs_endpoints {
                let rel = match re.kind {
                    ResidualEdgeKind::Missing(r) => Some(r),
                    ResidualEdgeKind::Conflict { expected_rel, .. } => Some(expected_rel),
                    ResidualEdgeKind::Matched(_) | ResidualEdgeKind::Excess(_) => None,
                };
                if let Some(r) = rel {
                    missing_rel_set.insert((obs.nodes[u], obs.nodes[v], r));
                }
            }
        }
        let n = state.node_count();
        let mut struct_out_deg = vec![0usize; n];
        let mut struct_in_deg = vec![0usize; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut seed_rel_set: BTreeSet<(SymbolId, SymbolId, u8)> = BTreeSet::new();
        let mut lhs_rel_set: BTreeSet<(SymbolId, SymbolId, u8)> = BTreeSet::new();
        for &e in state.edges() {
            if let EdgeKind::Struct(rel) = e.kind {
                struct_out_deg[e.src] += 1;
                struct_in_deg[e.dst] += 1;
                adj[e.src].push(e.dst);
                adj[e.dst].push(e.src);
                if let (NodeKind::Conc(su), NodeKind::Conc(sv)) =
                    (state.nodes()[e.src], state.nodes()[e.dst])
                {
                    match state.membership(e.src) {
                        Some(Block::Seed) => {
                            seed_rel_set.insert((su, sv, rel));
                        }
                        Some(Block::RuleLhs(_)) => {
                            lhs_rel_set.insert((su, sv, rel));
                        }
                        Some(Block::RuleRhs(_)) | None => {}
                    }
                }
            }
        }
        let mut weak_comp = vec![usize::MAX; n];
        let mut next_comp = 0usize;
        for start in 0..n {
            if weak_comp[start] != usize::MAX {
                continue;
            }
            weak_comp[start] = next_comp;
            let mut stack = vec![start];
            while let Some(u) = stack.pop() {
                for &v in &adj[u] {
                    if weak_comp[v] == usize::MAX {
                        weak_comp[v] = next_comp;
                        stack.push(v);
                    }
                }
            }
            next_comp += 1;
        }
        let var_is_bound = compute_bound_vars(state);
        Self {
            obs_rel_counts,
            missing_rel_set,
            seed_rel_set,
            lhs_rel_set,
            max_obs_edge_count: max_cnt as f64,
            struct_out_deg,
            struct_in_deg,
            weak_comp,
            var_is_bound,
        }
    }

    fn edge_pair_features(&self, state: &HypothesisGraph, edge: Edge) -> Vec<f64> {
        let mut f = vec![0.0; PAIR_FEAT_DIM];
        let ku = state.nodes()[edge.src];
        let kv = state.nodes()[edge.dst];
        if let (NodeKind::Conc(su), NodeKind::Conc(sv)) = (ku, kv) {
            if su == sv {
                f[3] = 1.0;
            }
            if let EdgeKind::Struct(rel) = edge.kind {
                let fwd = self.obs_rel_counts.get(&(su, sv, rel)).copied().unwrap_or(0) as f64;
                let rev = self.obs_rel_counts.get(&(sv, su, rel)).copied().unwrap_or(0) as f64;
                f[0] = (fwd / self.max_obs_edge_count).min(1.0);
                f[1] = f64::from(u8::from(self.missing_rel_set.contains(&(su, sv, rel))));
                f[2] = (rev / self.max_obs_edge_count).min(1.0);
                f[7] = f64::from(u8::from(self.seed_rel_set.contains(&(su, sv, rel))));
                f[8] = f64::from(u8::from(self.lhs_rel_set.contains(&(su, sv, rel))));
            }
        }
        match edge.kind {
            EdgeKind::Struct(rel) => {
                let rev_exists = state
                    .edges()
                    .contains(&Edge::new(edge.dst, edge.src, EdgeKind::Struct(rel)));
                f[4] = f64::from(u8::from(rev_exists));
                let od = self.struct_out_deg[edge.src] as f64;
                let id = self.struct_in_deg[edge.dst] as f64;
                f[5] = od / (od + 1.0);
                f[6] = id / (id + 1.0);
                f[9] = f64::from(u8::from(
                    self.weak_comp[edge.src] == self.weak_comp[edge.dst],
                ));
            }
            EdgeKind::SameAs => {
                let cross = matches!(
                    (state.membership(edge.src), state.membership(edge.dst)),
                    (Some(Block::RuleLhs(_)), Some(Block::RuleRhs(_)))
                        | (Some(Block::RuleRhs(_)), Some(Block::RuleLhs(_)))
                );
                let needs_bind =
                    !self.var_is_bound[edge.src] || !self.var_is_bound[edge.dst];
                f[7] = f64::from(u8::from(needs_bind));
                f[8] = f64::from(u8::from(!cross));
                f[9] = f64::from(u8::from(cross));
            }
            EdgeKind::InSeed | EdgeKind::InLhs | EdgeKind::InRhs => {}
        }
        f[10] = 1.0;
        f
    }
}

struct EncodedState {
    hyp_nodes: Vec<TapeNode>,
    sym_nodes: Vec<TapeNode>,
    global_ctx: TapeNode,
    pair_ctx: PairRelationContext,
}

#[derive(Clone, Debug)]
pub struct RelationalBackbone {
    cfg: BackboneConfig,
    layout: ParamLayout,
    params: Vec<f64>,
}

impl RelationalBackbone {
    pub fn new(cfg: BackboneConfig, seed: u64) -> Result<Self, &'static str> {
        if cfg.hidden_dim < 2 {
            return Err("hidden_dim doit être >= 2");
        }
        if cfg.num_layers == 0 {
            return Err("num_layers doit être >= 1");
        }
        let layout = ParamLayout::build(cfg);
        let mut params = vec![0.0; layout.total_params];
        let mut rng = SplitMix64::new(seed);
        let init_mat = |params: &mut [f64], m: ParamMat, rng: &mut SplitMix64, scale: f64| {
            let limit = scale * (6.0 / ((m.rows + m.cols) as f64)).sqrt();
            for i in 0..(m.rows * m.cols) {
                params[m.offset + i] = rng.uniform_sym(limit);
            }
        };
        let init_vec = |params: &mut [f64], s: ParamSlice, rng: &mut SplitMix64, scale: f64| {
            let limit = scale / (s.len as f64).sqrt();
            for i in 0..s.len {
                params[s.offset + i] = rng.uniform_sym(limit);
            }
        };
        init_mat(&mut params, layout.in_w, &mut rng, 1.0);
        for layer in &layout.layers {
            for &m in &layer.w_fwd {
                init_mat(&mut params, m, &mut rng, 0.5);
            }
            for &m in &layer.w_bwd {
                init_mat(&mut params, m, &mut rng, 0.5);
            }
            init_mat(&mut params, layer.w_self, &mut rng, 0.7);
        }
        init_mat(&mut params, layout.global_w, &mut rng, 1.0);
        init_mat(&mut params, layout.flow_w1, &mut rng, 1.0);
        init_vec(&mut params, layout.flow_w2, &mut rng, 0.5);
        init_mat(&mut params, layout.pf_fam_w, &mut rng, 0.5);
        init_vec(&mut params, layout.pf_add_rule_w, &mut rng, 0.5);
        init_mat(&mut params, layout.pf_conn_type_w, &mut rng, 0.5);
        init_mat(&mut params, layout.pf_add_slot_ctx_w, &mut rng, 0.5);
        for &m in &layout.pf_conn_bilin {
            init_mat(&mut params, m, &mut rng, 0.5);
        }
        for &m in &layout.pf_add_sym_bilin {
            init_mat(&mut params, m, &mut rng, 0.5);
        }
        init_vec(&mut params, layout.pf_abs_w, &mut rng, 0.5);
        init_mat(&mut params, layout.pb_fam_w, &mut rng, 0.5);
        init_vec(&mut params, layout.pb_del_node_w, &mut rng, 0.5);
        for &m in &layout.pb_del_edge_bilin {
            init_mat(&mut params, m, &mut rng, 0.5);
        }
        init_vec(&mut params, layout.pb_unabs_node_w, &mut rng, 0.5);
        init_mat(&mut params, layout.pb_unabs_sym_bilin, &mut rng, 0.5);
        for &s in &layout.pf_conn_pair_w {
            init_vec(&mut params, s, &mut rng, 0.5);
        }
        for &s in &layout.pb_del_edge_pair_w {
            init_vec(&mut params, s, &mut rng, 0.5);
        }
        for &s in &layout.pf_add_slot_w {
            init_vec(&mut params, s, &mut rng, 0.5);
        }
        for &s in &layout.pf_add_sym_w {
            init_vec(&mut params, s, &mut rng, 0.5);
        }
        params[layout.pf_fam_b.offset + 3] = -2.2;
        params[layout.pf_fam_b.offset + 2] = -1.1;
        params[layout.flow_b2.offset] = 0.0;
        Ok(Self {
            cfg,
            layout,
            params,
        })
    }

    pub fn from_params(cfg: BackboneConfig, params: Vec<f64>) -> Result<Self, &'static str> {
        if cfg.hidden_dim < 2 || cfg.num_layers == 0 {
            return Err("BackboneConfig invalide");
        }
        let layout = ParamLayout::build(cfg);
        if params.len() != layout.total_params {
            return Err("Nombre de paramètres incompatible avec BackboneConfig");
        }
        Ok(Self {
            cfg,
            layout,
            params,
        })
    }

    #[inline]
    pub fn config(&self) -> BackboneConfig {
        self.cfg
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    #[inline]
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    #[inline]
    pub fn params_mut(&mut self) -> &mut [f64] {
        &mut self.params
    }

    fn encode_on_tape(
        &self,
        tape: &mut TensorTape,
        state: &HypothesisGraph,
        obs: &ObservationGraph,
        residual: &ResidualGraph,
    ) -> EncodedState {
        let d = self.cfg.hidden_dim;
        let tri = build_tripartite_graph(state, obs, residual);
        let n = tri.node_feats.len();
        let mut h: Vec<TapeNode> = Vec::with_capacity(n);
        for feat in tri.node_feats {
            let x = tape.const_vec(feat);
            let lin = tape.linear(&self.params, self.layout.in_w, self.layout.in_b, x);
            h.push(tape.tanh(lin));
        }
        for layer in &self.layout.layers {
            let mut inbox: Vec<Vec<TapeNode>> = vec![Vec::new(); n];
            for &(u, v, et) in &tri.edges {
                let msg_fwd = tape.matvec(&self.params, layer.w_fwd[et], h[u]);
                inbox[v].push(msg_fwd);
                let msg_bwd = tape.matvec(&self.params, layer.w_bwd[et], h[v]);
                inbox[u].push(msg_bwd);
            }
            let mut next_h = Vec::with_capacity(n);
            for (u, msgs) in inbox.into_iter().enumerate() {
                let self_term = tape.matvec(&self.params, layer.w_self, h[u]);
                let pre = if msgs.is_empty() {
                    tape.add_bias(&self.params, self_term, layer.b_layer)
                } else {
                    let agg = tape.mean_pool(msgs, d);
                    let sum = tape.add(self_term, agg);
                    tape.add_bias(&self.params, sum, layer.b_layer)
                };
                let delta = tape.tanh(pre);
                next_h.push(tape.add(h[u], delta));
            }
            h = next_h;
        }
        let obs_pool = tape.mean_pool(h[tri.obs_range.0..tri.obs_range.1].to_vec(), d);
        let hyp_pool = tape.mean_pool(h[tri.hyp_range.0..tri.hyp_range.1].to_vec(), d);
        let sym_pool = tape.mean_pool(h[tri.sym_range.0..tri.sym_range.1].to_vec(), d);
        let res_vec = tape.const_vec(tri.global_res);
        let concat_ctx = tape.concat(vec![obs_pool, hyp_pool, sym_pool, res_vec]);
        let g_lin = tape.linear(
            &self.params,
            self.layout.global_w,
            self.layout.global_b,
            concat_ctx,
        );
        let global_ctx = tape.tanh(g_lin);
        EncodedState {
            hyp_nodes: h[tri.hyp_range.0..tri.hyp_range.1].to_vec(),
            sym_nodes: h[tri.sym_range.0..tri.sym_range.1].to_vec(),
            global_ctx,
            pair_ctx: PairRelationContext::build(state, obs, residual),
        }
    }

    fn log_flow_on_tape(&self, tape: &mut TensorTape, enc: &EncodedState) -> TapeNode {
        let h1_lin = tape.linear(
            &self.params,
            self.layout.flow_w1,
            self.layout.flow_b1,
            enc.global_ctx,
        );
        let h1 = tape.tanh(h1_lin);
        let w2 = tape.param(&self.params, self.layout.flow_w2);
        let dot = tape.dot(w2, h1);
        tape.add_bias(&self.params, dot, self.layout.flow_b2)
    }

    fn forward_log_probs_on_tape(
        &self,
        tape: &mut TensorTape,
        enc: &EncodedState,
        mask: &ForwardMask,
        state: &HypothesisGraph,
    ) -> Vec<TapeNode> {
        let alphabet = &state.config().alphabet;
        let active_fams: Vec<usize> = (0..4).filter(|&i| mask.family_mask[i]).collect();
        if active_fams.is_empty() {
            return Vec::new();
        }
        let fam_all = tape.linear(
            &self.params,
            self.layout.pf_fam_w,
            self.layout.pf_fam_b,
            enc.global_ctx,
        );
        let fam_active_logits: Vec<TapeNode> = active_fams
            .iter()
            .map(|&f| tape.index(fam_all, f))
            .collect();
        let fam_concat = tape.concat(fam_active_logits);
        let fam_log_probs = tape.log_softmax(fam_concat);
        let mut fam_lp: [Option<TapeNode>; 4] = [None; 4];
        for (pos, &f) in active_fams.iter().enumerate() {
            fam_lp[f] = Some(tape.index(fam_log_probs, pos));
        }
        let mut action_log_probs = Vec::new();
        if let Some(lp_fam0) = fam_lp[0] {
            let mut by_block: BTreeMap<Block, Vec<(usize, SymbolId)>> = BTreeMap::new();
            for (orig_idx, &(block, sym)) in mask.add_conc.iter().enumerate() {
                by_block.entry(block).or_default().push((orig_idx, sym));
            }
            let active_blocks: Vec<Block> = by_block.keys().copied().collect();
            let mut slot_scores: Vec<TapeNode> =
                Vec::with_capacity(usize::from(mask.allow_add_rule) + active_blocks.len());
            if mask.allow_add_rule {
                let w = tape.param(&self.params, self.layout.pf_add_rule_w);
                let dot = tape.dot(w, enc.global_ctx);
                slot_scores.push(tape.add_bias(&self.params, dot, self.layout.pf_add_rule_b));
            }
            let cat_all = tape.linear(
                &self.params,
                self.layout.pf_add_slot_ctx_w,
                self.layout.pf_add_slot_ctx_b,
                enc.global_ctx,
            );
            for &block in &active_blocks {
                let (hub_id, cat) = match block {
                    Block::Seed => (0usize, 0usize),
                    Block::RuleLhs(r) => (r, 1usize),
                    Block::RuleRhs(r) => (r, 2usize),
                };
                let w_slot = tape.param(&self.params, self.layout.pf_add_slot_w[cat]);
                let cat_bias = tape.index(cat_all, cat);
                let hub_score = tape.dot(w_slot, enc.hyp_nodes[hub_id]);
                let sum = tape.add(hub_score, cat_bias);
                slot_scores.push(tape.add_bias(&self.params, sum, self.layout.pf_add_conc_b));
            }
            let slot_vec = tape.concat(slot_scores);
            let slot_lps = tape.log_softmax(slot_vec);
            let mut slot_cursor = 0usize;
            if mask.allow_add_rule {
                let lp_rule = tape.index(slot_lps, slot_cursor);
                action_log_probs.push(tape.add(lp_fam0, lp_rule));
                slot_cursor += 1;
            }
            let mut sym_to_idx: BTreeMap<SymbolId, usize> = BTreeMap::new();
            for (i, &s) in alphabet.iter().enumerate() {
                sym_to_idx.insert(s, i);
            }
            let mut scattered: Vec<Option<TapeNode>> = vec![None; mask.add_conc.len()];
            for &block in &active_blocks {
                let lp_slot = tape.index(slot_lps, slot_cursor);
                slot_cursor += 1;
                let lp_prefix = tape.add(lp_fam0, lp_slot);
                let (hub_id, cat) = match block {
                    Block::Seed => (0usize, 0usize),
                    Block::RuleLhs(r) => (r, 1usize),
                    Block::RuleRhs(r) => (r, 2usize),
                };
                let w_sym = tape.param(&self.params, self.layout.pf_add_sym_w[cat]);
                let entries = &by_block[&block];
                let sym_scores: Vec<TapeNode> = entries
                    .iter()
                    .map(|&(_, sym)| {
                        let s_idx = sym_to_idx[&sym];
                        let bil = tape.bilinear(
                            &self.params,
                            self.layout.pf_add_sym_bilin[cat],
                            enc.hyp_nodes[hub_id],
                            enc.sym_nodes[s_idx],
                        );
                        let lin = tape.dot(w_sym, enc.sym_nodes[s_idx]);
                        tape.add(bil, lin)
                    })
                    .collect();
                let sym_vec = tape.concat(sym_scores);
                let sym_lps = tape.log_softmax(sym_vec);
                for (pos, &(orig_idx, _)) in entries.iter().enumerate() {
                    let lp_sym = tape.index(sym_lps, pos);
                    scattered[orig_idx] = Some(tape.add(lp_prefix, lp_sym));
                }
            }
            for lp in scattered {
                action_log_probs.push(lp.expect("Chaque action ADD_CONC possède un log_p"));
            }
        }
        if let Some(lp_fam1) = fam_lp[1] {
            let pair_ws: [TapeNode; NUM_PAIR_SLOTS] =
                std::array::from_fn(|i| tape.param(&self.params, self.layout.pf_conn_pair_w[i]));
            let mut by_cat: [Vec<(usize, Edge)>; NUM_CONNECT_CATS] =
                std::array::from_fn(|_| Vec::new());
            for (orig_idx, &edge) in mask.connect_edges.iter().enumerate() {
                by_cat[connect_category(edge.kind)].push((orig_idx, edge));
            }
            let active_cats: Vec<usize> = (0..NUM_CONNECT_CATS)
                .filter(|&c| !by_cat[c].is_empty())
                .collect();
            let cat_all = tape.linear(
                &self.params,
                self.layout.pf_conn_type_w,
                self.layout.pf_conn_type_b,
                enc.global_ctx,
            );
            let cat_logits: Vec<TapeNode> = active_cats
                .iter()
                .map(|&c| tape.index(cat_all, c))
                .collect();
            let cat_vec = tape.concat(cat_logits);
            let cat_lps = tape.log_softmax(cat_vec);
            let mut scattered: Vec<Option<TapeNode>> = vec![None; mask.connect_edges.len()];
            for (cat_pos, &cat) in active_cats.iter().enumerate() {
                let lp_cat = tape.index(cat_lps, cat_pos);
                let lp_prefix = tape.add(lp_fam1, lp_cat);
                let pair_scores: Vec<TapeNode> = by_cat[cat]
                    .iter()
                    .map(|&(_, edge)| {
                        let bil = tape.bilinear(
                            &self.params,
                            self.layout.pf_conn_bilin[cat],
                            enc.hyp_nodes[edge.src],
                            enc.hyp_nodes[edge.dst],
                        );
                        let pf = tape.const_vec(enc.pair_ctx.edge_pair_features(state, edge));
                        let pair_term = tape.dot(pair_ws[pair_slot(state, edge)], pf);
                        tape.add(bil, pair_term)
                    })
                    .collect();
                let pair_vec = tape.concat(pair_scores);
                let pair_lps = tape.log_softmax(pair_vec);
                for (p_idx, &(orig_idx, _)) in by_cat[cat].iter().enumerate() {
                    let lp_pair = tape.index(pair_lps, p_idx);
                    scattered[orig_idx] = Some(tape.add(lp_prefix, lp_pair));
                }
            }
            for lp in scattered {
                action_log_probs.push(lp.expect("Chaque arête légale CONNECT possède un log_p"));
            }
        }
        if let Some(lp_fam2) = fam_lp[2] {
            let w_abs = tape.param(&self.params, self.layout.pf_abs_w);
            let mut abs_scores = Vec::new();
            for (node, &allowed) in mask.abstract_nodes.iter().enumerate() {
                if allowed {
                    let dot = tape.dot(w_abs, enc.hyp_nodes[node]);
                    abs_scores.push(tape.add_bias(&self.params, dot, self.layout.pf_abs_b));
                }
            }
            let abs_vec = tape.concat(abs_scores);
            let abs_lps = tape.log_softmax(abs_vec);
            let count = tape.val(abs_lps).len();
            for i in 0..count {
                let lp_i = tape.index(abs_lps, i);
                action_log_probs.push(tape.add(lp_fam2, lp_i));
            }
        }
        if let Some(lp_fam3) = fam_lp[3] {
            action_log_probs.push(lp_fam3);
        }
        action_log_probs
    }

    fn backward_log_probs_on_tape(
        &self,
        tape: &mut TensorTape,
        enc: &EncodedState,
        state: &HypothesisGraph,
        mask: &BackwardMask,
    ) -> Vec<TapeNode> {
        let active_fams: Vec<usize> = (0..4).filter(|&i| mask.family_mask[i]).collect();
        if active_fams.is_empty() {
            return Vec::new();
        }
        if mask.allow_un_stop && active_fams.len() == 1 {
            return vec![tape.const_scalar(0.0)];
        }
        let fam_all = tape.linear(
            &self.params,
            self.layout.pb_fam_w,
            self.layout.pb_fam_b,
            enc.global_ctx,
        );
        let fam_active_logits: Vec<TapeNode> = active_fams
            .iter()
            .map(|&f| tape.index(fam_all, f))
            .collect();
        let fam_concat = tape.concat(fam_active_logits);
        let fam_log_probs = tape.log_softmax(fam_concat);
        let mut fam_lp: [Option<TapeNode>; 4] = [None; 4];
        for (pos, &f) in active_fams.iter().enumerate() {
            fam_lp[f] = Some(tape.index(fam_log_probs, pos));
        }
        let mut action_log_probs = Vec::new();
        if let Some(lp_fam0) = fam_lp[0] {
            let w_dn = tape.param(&self.params, self.layout.pb_del_node_w);
            let mut scores = Vec::new();
            for (node, &allowed) in mask.del_nodes.iter().enumerate() {
                if allowed {
                    let dot = tape.dot(w_dn, enc.hyp_nodes[node]);
                    scores.push(tape.add_bias(&self.params, dot, self.layout.pb_del_node_b));
                }
            }
            let vec_s = tape.concat(scores);
            let lps = tape.log_softmax(vec_s);
            let count = tape.val(lps).len();
            for i in 0..count {
                let lp_i = tape.index(lps, i);
                action_log_probs.push(tape.add(lp_fam0, lp_i));
            }
        }
        if let Some(lp_fam1) = fam_lp[1] {
            let pair_ws: [TapeNode; NUM_PAIR_SLOTS] = std::array::from_fn(|i| {
                tape.param(&self.params, self.layout.pb_del_edge_pair_w[i])
            });
            let b_all = tape.param(&self.params, self.layout.pb_del_edge_b);
            let mut scores = Vec::new();
            for (&edge, &allowed) in state.edges().iter().zip(mask.del_edges.iter()) {
                if allowed {
                    let cat = connect_category(edge.kind);
                    let bil = tape.bilinear(
                        &self.params,
                        self.layout.pb_del_edge_bilin[cat],
                        enc.hyp_nodes[edge.src],
                        enc.hyp_nodes[edge.dst],
                    );
                    let pf = tape.const_vec(enc.pair_ctx.edge_pair_features(state, edge));
                    let pair_term = tape.dot(pair_ws[pair_slot(state, edge)], pf);
                    let bil_pair = tape.add(bil, pair_term);
                    let b_cat = tape.index(b_all, cat);
                    scores.push(tape.add(bil_pair, b_cat));
                }
            }
            let vec_s = tape.concat(scores);
            let lps = tape.log_softmax(vec_s);
            let count = tape.val(lps).len();
            for i in 0..count {
                let lp_i = tape.index(lps, i);
                action_log_probs.push(tape.add(lp_fam1, lp_i));
            }
        }
        if let Some(lp_fam2) = fam_lp[2] {
            let active_vars: Vec<NodeId> = mask
                .un_abstract_nodes
                .iter()
                .enumerate()
                .filter_map(|(v, &ok)| ok.then_some(v))
                .collect();
            let w_un = tape.param(&self.params, self.layout.pb_unabs_node_w);
            let node_scores: Vec<TapeNode> = active_vars
                .iter()
                .map(|&v| tape.dot(w_un, enc.hyp_nodes[v]))
                .collect();
            let node_vec = tape.concat(node_scores);
            let node_lps = tape.log_softmax(node_vec);
            let n_sym = enc.sym_nodes.len();
            for (v_pos, &v) in active_vars.iter().enumerate() {
                let lp_v = tape.index(node_lps, v_pos);
                let lp_prefix = tape.add(lp_fam2, lp_v);
                let sym_scores: Vec<TapeNode> = (0..n_sym)
                    .map(|s_idx| {
                        tape.bilinear(
                            &self.params,
                            self.layout.pb_unabs_sym_bilin,
                            enc.hyp_nodes[v],
                            enc.sym_nodes[s_idx],
                        )
                    })
                    .collect();
                let sym_vec = tape.concat(sym_scores);
                let sym_lps = tape.log_softmax(sym_vec);
                for s_idx in 0..n_sym {
                    let lp_c = tape.index(sym_lps, s_idx);
                    action_log_probs.push(tape.add(lp_prefix, lp_c));
                }
            }
        }
        if let Some(lp_fam3) = fam_lp[3] {
            action_log_probs.push(lp_fam3);
        }
        action_log_probs
    }

    pub fn predict_log_flow(
        &self,
        state: &HypothesisGraph,
        obs: &ObservationGraph,
        residual: &ResidualGraph,
    ) -> f64 {
        let mut tape = TensorTape::new();
        let enc = self.encode_on_tape(&mut tape, state, obs, residual);
        let lf = self.log_flow_on_tape(&mut tape, &enc);
        tape.scalar(lf)
    }

    pub fn forward_log_probs(
        &self,
        state: &HypothesisGraph,
        obs: &ObservationGraph,
        residual: &ResidualGraph,
        mask: &ForwardMask,
    ) -> Vec<f64> {
        let mut tape = TensorTape::new();
        let enc = self.encode_on_tape(&mut tape, state, obs, residual);
        let lps = self.forward_log_probs_on_tape(&mut tape, &enc, mask, state);
        lps.into_iter().map(|n| tape.scalar(n)).collect()
    }

    pub fn backward_log_probs(
        &self,
        state: &HypothesisGraph,
        obs: &ObservationGraph,
        residual: &ResidualGraph,
        mask: &BackwardMask,
    ) -> Vec<f64> {
        let mut tape = TensorTape::new();
        let enc = self.encode_on_tape(&mut tape, state, obs, residual);
        let lps = self.backward_log_probs_on_tape(&mut tape, &enc, state, mask);
        lps.into_iter().map(|n| tape.scalar(n)).collect()
    }
}

impl AbductivePolicy for RelationalBackbone {
    fn score_forward(
        &mut self,
        state: &HypothesisGraph,
        obs: &ObservationGraph,
        residual: &ResidualGraph,
        masked: &MaskedForwardView,
    ) -> Vec<f64> {
        self.forward_log_probs(state, obs, residual, &masked.mask)
    }

    fn score_backward(
        &mut self,
        state: &HypothesisGraph,
        _obs: &ObservationGraph,
        residual: &ResidualGraph,
        _mask: &BackwardMask,
        legal_backward: &[BackwardAction],
    ) -> Vec<f64> {
        let excess_syms: BTreeSet<u8> = residual.excess_nodes.iter().map(|&(_, s)| s).collect();
        let has_excess_nodes = residual.summary.excess_nodes > 0;
        let has_excess_edges = residual.summary.excess_edges > 0;
        legal_backward
            .iter()
            .map(|action| match *action {
                BackwardAction::UnStop => 4.0,
                BackwardAction::DelNode(v) => match state.nodes()[v] {
                    NodeKind::Conc(s)
                        if state.membership(v) == Some(Block::Seed) && excess_syms.contains(&s) =>
                    {
                        3.2
                    }
                    NodeKind::Conc(_) if has_excess_nodes => 1.2,
                    NodeKind::Rule => 1.5,
                    _ => 0.0,
                },
                BackwardAction::DelEdge(edge) => {
                    if has_excess_edges {
                        if matches!(edge.kind, EdgeKind::Struct(_))
                            && state.membership(edge.src) == Some(Block::Seed)
                        {
                            1.8
                        } else {
                            0.3
                        }
                    } else {
                        0.0
                    }
                }
                BackwardAction::UnAbstract { .. } => 0.0,
            })
            .collect()
    }
}
#[derive(Clone, Debug)]
pub struct AbductiveTrajectory {
    pub obs: ObservationGraph,
    pub states: Vec<HypothesisGraph>,
    pub residuals: Vec<ResidualGraph>,
    pub actions: Vec<ForwardAction>,
    pub log_phi_sharp: f64,
    pub terminal_residual_norm: f64,
    pub generativity: f64,
    pub fires_necessary: bool,
    pub has_bound_var: bool,
    pub has_transport_var: bool,
    pub is_poly_abstract: bool,
    pub is_clean_causal: bool,
}
fn canonical_forward_equivalence_indices(
    state: &HypothesisGraph,
    legal_actions: &[ForwardAction],
    chosen: &ForwardAction,
    next_state: &HypothesisGraph,
) -> Vec<usize> {
    match *chosen {
        ForwardAction::AddNode(AddNodeKind::Rule) | ForwardAction::Stop => legal_actions
            .iter()
            .position(|a| a == chosen)
            .into_iter()
            .collect(),
        ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }) => {
            if block == Block::Seed {
                return legal_actions
                    .iter()
                    .position(|a| a == chosen)
                    .into_iter()
                    .collect();
            }
            let is_lhs = matches!(block, Block::RuleLhs(_));
            let target_key = next_state.canonical_key();
            let mut indices = Vec::new();
            for (idx, a) in legal_actions.iter().enumerate() {
                if let ForwardAction::AddNode(AddNodeKind::ConcIn {
                    block: b2,
                    symbol: s2,
                }) = *a
                {
                    if s2 == symbol
                        && b2 != Block::Seed
                        && matches!(b2, Block::RuleLhs(_)) == is_lhs
                    {
                        if b2 == block {
                            indices.push(idx);
                        } else if let Ok(cand) = state.apply_forward(a) {
                            if cand.canonical_key() == target_key {
                                indices.push(idx);
                            }
                        }
                    }
                }
            }
            indices
        }
        ForwardAction::Connect(target_edge) => {
            let target_key = next_state.canonical_key();
            let mut indices = Vec::new();
            for (idx, a) in legal_actions.iter().enumerate() {
                if let ForwardAction::Connect(e) = *a {
                    if e == target_edge {
                        indices.push(idx);
                    } else if e.kind == target_edge.kind {
                        if let Ok(cand) = state.apply_forward(a) {
                            if cand.canonical_key() == target_key {
                                indices.push(idx);
                            }
                        }
                    }
                }
            }
            indices
        }
        ForwardAction::Abstract(target_node) => {
            let target_kind = state.nodes()[target_node];
            let target_key = next_state.canonical_key();
            let mut indices = Vec::new();
            for (idx, a) in legal_actions.iter().enumerate() {
                if let ForwardAction::Abstract(v) = *a {
                    if v == target_node {
                        indices.push(idx);
                    } else if state.nodes()[v] == target_kind {
                        if let Ok(cand) = state.apply_forward(a) {
                            if cand.canonical_key() == target_key {
                                indices.push(idx);
                            }
                        }
                    }
                }
            }
            indices
        }
    }
}

fn canonical_backward_equivalence_indices(
    prev_state: &HypothesisGraph,
    next_state: &HypothesisGraph,
    chosen_forward: &ForwardAction,
    legal_backward: &[BackwardAction],
) -> Vec<usize> {
    let prev_key = prev_state.canonical_key();
    let mut indices = Vec::new();
    match *chosen_forward {
        ForwardAction::AddNode(kind) => {
            let expected_node_kind = match kind {
                AddNodeKind::Rule => NodeKind::Rule,
                AddNodeKind::ConcIn { symbol, .. } => NodeKind::Conc(symbol),
            };
            for (idx, ba) in legal_backward.iter().enumerate() {
                if let BackwardAction::DelNode(v) = *ba {
                    if next_state.nodes()[v] == expected_node_kind {
                        if let Ok(cand) = next_state.apply_backward(ba) {
                            if cand.canonical_key() == prev_key {
                                indices.push(idx);
                            }
                        }
                    }
                }
            }
        }
        ForwardAction::Connect(target_edge) => {
            for (idx, ba) in legal_backward.iter().enumerate() {
                if let BackwardAction::DelEdge(e) = *ba {
                    if e == target_edge {
                        indices.push(idx);
                    } else if e.kind == target_edge.kind {
                        if let Ok(cand) = next_state.apply_backward(ba) {
                            if cand.canonical_key() == prev_key {
                                indices.push(idx);
                            }
                        }
                    }
                }
            }
        }
        ForwardAction::Abstract(target_node) => {
            let NodeKind::Conc(orig_sym) = prev_state.nodes()[target_node] else {
                return indices;
            };
            for (idx, ba) in legal_backward.iter().enumerate() {
                if let BackwardAction::UnAbstract { node, symbol } = *ba {
                    if symbol == orig_sym {
                        if node == target_node {
                            indices.push(idx);
                        } else if let Ok(cand) = next_state.apply_backward(ba) {
                            if cand.canonical_key() == prev_key {
                                indices.push(idx);
                            }
                        }
                    }
                }
            }
        }
        ForwardAction::Stop => {}
    }
    indices
}

pub fn subtb_loss_and_accumulate_grad(
    backbone: &RelationalBackbone,
    traj: &AbductiveTrajectory,
    subtb_lambda: f64,
    reward_beta: f64,
    ref_cfg: RefutationConfig,
    loss_scale: f64,
    param_grads: &mut [f64],
) -> f64 {
    let m = traj.states.len();
    assert!(
        m >= 2,
        "Une trajectoire SubTB doit contenir au moins H_0 et H_1"
    );
    assert_eq!(traj.residuals.len(), m);
    assert_eq!(traj.actions.len(), m);
    assert_eq!(traj.actions[m - 1], ForwardAction::Stop);
    let energies: Vec<f64> = traj
        .states
        .iter()
        .zip(traj.residuals.iter())
        .map(|(s, r)| forward_looking_energy(s, r, ref_cfg))
        .collect();
    let mut tape = TensorTape::new();
    let mut log_f_tilde: Vec<TapeNode> = Vec::with_capacity(m);
    let mut log_pf: Vec<TapeNode> = Vec::with_capacity(m);
    let mut log_pb: Vec<f64> = Vec::with_capacity(m - 1);
    for t in 0..m {
        let state = &traj.states[t];
        let residual = &traj.residuals[t];
        let enc = backbone.encode_on_tape(&mut tape, state, &traj.obs, residual);
        log_f_tilde.push(backbone.log_flow_on_tape(&mut tape, &enc));
        let f_mask = state.forward_mask();
        let f_actions = f_mask.to_actions(&state.config().alphabet);
        let f_lps = backbone.forward_log_probs_on_tape(&mut tape, &enc, &f_mask, state);
        debug_assert_eq!(f_actions.len(), f_lps.len());
        let chosen_f = &traj.actions[t];
        let eq_f = if t + 1 < m {
            canonical_forward_equivalence_indices(state, &f_actions, chosen_f, &traj.states[t + 1])
        } else {
            f_actions
                .iter()
                .position(|a| a == &ForwardAction::Stop)
                .into_iter()
                .collect()
        };
        assert!(
            !eq_f.is_empty(),
            "Action avant {:?} introuvable à l'étape {t}",
            chosen_f
        );
        let f_nodes: Vec<TapeNode> = eq_f.into_iter().map(|i| f_lps[i]).collect();
        log_pf.push(tape.log_sum_exp(f_nodes));
        if t >= 1 {
            let b_mask = state.backward_mask();
            let b_actions = b_mask.to_actions(state.edges(), &state.config().alphabet);
            let eq_b = canonical_backward_equivalence_indices(
                &traj.states[t - 1],
                state,
                &traj.actions[t - 1],
                &b_actions,
            );
            assert!(
                !eq_b.is_empty(),
                "Inverse arrière introuvable à l'étape {t} pour {:?}",
                traj.actions[t - 1]
            );
            log_pb.push((eq_b.len() as f64).ln() - (b_actions.len() as f64).ln());
        }
    }
    let inv_beta = 1.0 / reward_beta.max(1e-3);
    let lam = subtb_lambda.clamp(1e-4, 1.0);
    let mut weight_sum = 0.0;
    let mut weighted_terms: Vec<(f64, TapeNode)> = Vec::with_capacity((m * (m + 1)) / 2);
    for i in 0..m {
        for j in (i + 1)..=m {
            let w_ij = lam.powi((j - i) as i32);
            weight_sum += w_ij;
            let mut terms: Vec<(f64, TapeNode)> = Vec::with_capacity((j - i) + 2);
            terms.push((1.0, log_f_tilde[i]));
            for &lp in &log_pf[i..j] {
                terms.push((inv_beta, lp));
            }
            let pb_end = j.min(m - 1);
            let pb_sum: f64 = log_pb[i..pb_end].iter().sum();
            let const_bias = if j < m {
                terms.push((-1.0, log_f_tilde[j]));
                (energies[i] - energies[j]) - inv_beta * pb_sum
            } else {
                (energies[i] - traj.log_phi_sharp) - inv_beta * pb_sum
            };
            let delta = tape.linear_comb(const_bias, terms);
            let hub = tape.huber(delta, 8.0);
            weighted_terms.push((w_ij, hub));
        }
    }
    let inv_w = 1.0 / weight_sum.max(1e-12);
    let scaled_terms: Vec<(f64, TapeNode)> = weighted_terms
        .into_iter()
        .map(|(w, n)| (w * inv_w * loss_scale, n))
        .collect();
    let scaled_loss = tape.linear_comb(0.0, scaled_terms);
    let raw_loss = tape.scalar(scaled_loss) / loss_scale.max(1e-12);
    tape.backward(scaled_loss, backbone.params(), param_grads);
    raw_loss
}

pub fn eval_subtb_loss(
    backbone: &RelationalBackbone,
    traj: &AbductiveTrajectory,
    subtb_lambda: f64,
) -> f64 {
    let mut scratch = vec![0.0; backbone.param_count()];
    subtb_loss_and_accumulate_grad(
        backbone,
        traj,
        subtb_lambda,
        SubTbTrainConfig::default().reward_beta,
        RefutationConfig::default(),
        1.0,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sample_trajectory_with_guide(
    backbone: &RelationalBackbone,
    obs: &ObservationGraph,
    graph_cfg: GraphConfig,
    ref_cfg: RefutationConfig,
    max_steps: usize,
    temperature: f64,
    epsilon_uniform: f64,
    guide_weight: f64,
    rng_seed: u64,
) -> AbductiveTrajectory {
    let mut rng = SplitMix64::new(rng_seed);
    let mut heuristic = ResidualGuidedHeuristicPolicy;
    let mut state = HypothesisGraph::new(graph_cfg);
    let mut states = Vec::new();
    let mut residuals = Vec::new();
    let mut actions = Vec::new();
    let step_limit = max_steps.max(2);
    for step in 0..step_limit {
        let (_, residual) =
            project_and_residual(&state, obs, ref_cfg.projector_cfg, ref_cfg.residual_weights);
        let mask = state.forward_mask();
        let legal = mask.to_actions(&state.config().alphabet);
        let chosen = if step + 1 == step_limit && mask.allow_stop {
            ForwardAction::Stop
        } else {
            let mut lps = backbone.forward_log_probs(&state, obs, &residual, &mask);
            if guide_weight > 1e-6 {
                let view = MaskedForwardView {
                    mask: mask.clone(),
                    legal_actions: legal.clone(),
                    blocked_count: 0,
                };
                let bonus = heuristic.score_forward(&state, obs, &residual, &view);
                for (lp, b) in lps.iter_mut().zip(bonus.iter()) {
                    *lp += guide_weight * b;
                }
            }
            let idx = sample_from_log_probs(&lps, temperature, epsilon_uniform, &mut rng);
            legal[idx]
        };
        states.push(state.clone());
        residuals.push(residual);
        actions.push(chosen);
        if matches!(chosen, ForwardAction::Stop) {
            break;
        }
        state = state
            .apply_forward(&chosen)
            .expect("Action issue de ForwardMask toujours légale");
        if state
            .forward_mask()
            .to_actions(&state.config().alphabet)
            .is_empty()
        {
            break;
        }
    }
    if actions.last() != Some(&ForwardAction::Stop) {
        let (_, residual) =
            project_and_residual(&state, obs, ref_cfg.projector_cfg, ref_cfg.residual_weights);
        states.push(state);
        residuals.push(residual);
        actions.push(ForwardAction::Stop);
    }
    let terminal_h = states.last().expect("Au moins H_1 présent");
    let report = evaluate_phi_sharp(terminal_h, obs, ref_cfg);
    let fires_necessary = report.outcome.termination == TerminationReason::NormalForm
        && report.outcome.steps_executed > 0
        && report.necessary_rule_count() > 0;
    let is_clean_causal = fires_necessary
        && report.residual.is_zero()
        && report.parasitic_rule_count() == 0
        && report.integrated_score > 0.05
        && report.log_phi_sharp > 0.5;
    let (has_bound_var, has_transport_var, is_poly_abstract) =
        classify_var_abstraction(terminal_h, &report);
    AbductiveTrajectory {
        obs: obs.clone(),
        states,
        residuals,
        actions,
        log_phi_sharp: report.log_phi_sharp,
        terminal_residual_norm: report.residual.norm,
        generativity: report.generativity,
        fires_necessary,
        has_bound_var,
        has_transport_var,
        is_poly_abstract,
        is_clean_causal,
    }
}
#[derive(Clone, Debug)]
pub struct TrajectoryReplayBuffer {
    max_elite: usize,
    max_recent: usize,
    causal_elite: Vec<AbductiveTrajectory>,
    elite: Vec<AbductiveTrajectory>,
    recent: VecDeque<AbductiveTrajectory>,
    bridge_elite: Vec<AbductiveTrajectory>,
    multi_sym_bridge: Vec<AbductiveTrajectory>,
}
impl TrajectoryReplayBuffer {
    pub fn new(max_elite: usize, max_recent: usize) -> Self {
        Self {
            max_elite: max_elite.max(1),
            max_recent: max_recent.max(1),
            causal_elite: Vec::new(),
            elite: Vec::new(),
            recent: VecDeque::new(),
            bridge_elite: Vec::new(),
            multi_sym_bridge: Vec::new(),
        }
    }
    pub fn multi_sym_bridge_len(&self) -> usize {
        self.multi_sym_bridge.len()
    }

    fn sample_multi_sym_bridge(&self, rng: &mut SplitMix64) -> Option<&AbductiveTrajectory> {
        if self.multi_sym_bridge.is_empty() {
            return None;
        }
        let lps: Vec<f64> = self
            .multi_sym_bridge
            .iter()
            .map(Self::multi_bridge_score)
            .collect();
        let idx = sample_from_log_probs(&lps, 2.5, 0.25, rng);
        Some(&self.multi_sym_bridge[idx])
    }

    pub fn bridge_len(&self) -> usize {
        self.bridge_elite.len()
    }
    fn sample_bridge(&self, rng: &mut SplitMix64) -> Option<&AbductiveTrajectory> {
        if self.bridge_elite.is_empty() {
            return None;
        }
        let lps: Vec<f64> = self
            .bridge_elite
            .iter()
            .map(|t| Self::bridge_score(t))
            .collect();
        let idx = sample_from_log_probs(&lps, 2.5, 0.25, rng);
        Some(&self.bridge_elite[idx])
    }

    pub fn len(&self) -> usize {
        self.elite.len() + self.recent.len()
    }

    pub fn causal_len(&self) -> usize {
        self.causal_elite.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elite.is_empty() && self.recent.is_empty()
    }
    pub fn abstract_causal_len(&self) -> usize {
        self.causal_elite
            .iter()
            .filter(|t| t.has_transport_var)
            .count()
    }

    fn sample_abstract_causal(&self, rng: &mut SplitMix64) -> Option<&AbductiveTrajectory> {
        let abs_indices: Vec<usize> = self
            .causal_elite
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.has_transport_var.then_some(i))
            .collect();
        if abs_indices.is_empty() {
            return None;
        }
        let pick = abs_indices[(rng.next_u64() as usize) % abs_indices.len()];
        Some(&self.causal_elite[pick])
    }
    pub fn poly_causal_len(&self) -> usize {
        self.causal_elite
            .iter()
            .filter(|t| t.is_poly_abstract)
            .count()
    }

    fn sample_poly_causal(&self, rng: &mut SplitMix64) -> Option<&AbductiveTrajectory> {
        let poly_indices: Vec<usize> = self
            .causal_elite
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.is_poly_abstract.then_some(i))
            .collect();
        if poly_indices.is_empty() {
            return None;
        }
        let pick = poly_indices[(rng.next_u64() as usize) % poly_indices.len()];
        Some(&self.causal_elite[pick])
    }
    pub fn concrete_causal_len(&self) -> usize {
        self.causal_elite
            .iter()
            .filter(|t| !t.has_bound_var)
            .count()
    }

    fn sample_concrete_causal(&self, rng: &mut SplitMix64) -> Option<&AbductiveTrajectory> {
        let conc_indices: Vec<usize> = self
            .causal_elite
            .iter()
            .enumerate()
            .filter_map(|(i, t)| (!t.has_bound_var).then_some(i))
            .collect();
        if conc_indices.is_empty() {
            return None;
        }
        let pick = conc_indices[(rng.next_u64() as usize) % conc_indices.len()];
        Some(&self.causal_elite[pick])
    }

    fn bridge_score(t: &AbductiveTrajectory) -> f64 {
        t.log_phi_sharp + 2.5 * t.generativity
    }

    fn multi_bridge_score(t: &AbductiveTrajectory) -> f64 {
        let var_bonus = if t.has_bound_var { 2.5 } else { 0.0 };
        t.log_phi_sharp + 2.5 * t.generativity + var_bonus
    }

    fn elite_priority(t: &AbductiveTrajectory) -> f64 {
        let abs_bonus = if t.is_poly_abstract {
            0.5
        } else if t.has_transport_var {
            0.2
        } else {
            0.0
        };
        t.log_phi_sharp + 0.25 * (t.obs.node_count() as f64) + abs_bonus
    }
    pub fn push(&mut self, traj: AbductiveTrajectory) {
        if self.recent.len() >= self.max_recent {
            self.recent.pop_front();
        }
        self.recent.push_back(traj.clone());
        let causal_cap = self.max_elite.max(128);
        let is_concrete_verbatim =
            traj.terminal_residual_norm <= 1e-9 && traj.generativity <= 1e-6 && !traj.has_bound_var;
        if traj.is_clean_causal {
            self.bridge_elite.retain(|b| b.obs != traj.obs);
            self.multi_sym_bridge.retain(|b| b.obs != traj.obs);
            if let Some(ex) = self.causal_elite.iter_mut().find(|e| e.obs == traj.obs) {
                if traj.log_phi_sharp > ex.log_phi_sharp {
                    *ex = traj.clone();
                }
            } else if self.causal_elite.len() < causal_cap {
                self.causal_elite.push(traj.clone());
            } else if let Some((w_idx, worst)) = self
                .causal_elite
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| Self::elite_priority(a).total_cmp(&Self::elite_priority(b)))
            {
                if Self::elite_priority(&traj) > Self::elite_priority(worst) {
                    self.causal_elite[w_idx] = traj.clone();
                }
            }
        } else if traj.fires_necessary
            && !is_concrete_verbatim
            && !self.causal_elite.iter().any(|c| c.obs == traj.obs)
        {
            const BRIDGE_CAP: usize = 32;
            let score = |t: &AbductiveTrajectory| Self::bridge_score(t);
            if let Some(ex) = self.bridge_elite.iter_mut().find(|b| b.obs == traj.obs) {
                if score(&traj) > score(ex) {
                    *ex = traj.clone();
                }
            } else if self.bridge_elite.len() < BRIDGE_CAP {
                self.bridge_elite.push(traj.clone());
            } else if let Some((w_idx, worst)) = self
                .bridge_elite
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| score(a).total_cmp(&score(b)))
            {
                if score(&traj) > score(worst) {
                    self.bridge_elite[w_idx] = traj.clone();
                }
            }
        }
        if traj.obs.alphabet().len() >= 3
            && !traj.is_clean_causal
            && (traj.fires_necessary || traj.has_bound_var)
            && !is_concrete_verbatim
            && !self.causal_elite.iter().any(|c| c.obs == traj.obs)
        {
            const MULTI_BRIDGE_CAP: usize = 24;
            let mscore = Self::multi_bridge_score;
            if let Some(ex) = self.multi_sym_bridge.iter_mut().find(|b| b.obs == traj.obs) {
                if mscore(&traj) > mscore(ex) {
                    *ex = traj.clone();
                }
            } else if self.multi_sym_bridge.len() < MULTI_BRIDGE_CAP {
                self.multi_sym_bridge.push(traj.clone());
            } else if let Some((w_idx, worst)) = self
                .multi_sym_bridge
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| mscore(a).total_cmp(&mscore(b)))
            {
                if mscore(&traj) > mscore(worst) {
                    self.multi_sym_bridge[w_idx] = traj.clone();
                }
            }
        }
        if let Some(existing) = self.elite.iter_mut().find(|e| e.obs == traj.obs) {
            if traj.log_phi_sharp > existing.log_phi_sharp {
                *existing = traj;
                self.sort_elite();
            }
            return;
        }
        if self.elite.len() < self.max_elite {
            self.elite.push(traj);
            self.sort_elite();
        } else if let Some(worst) = self.elite.last() {
            if Self::elite_priority(&traj) > Self::elite_priority(worst) {
                let last = self.elite.len() - 1;
                self.elite[last] = traj;
                self.sort_elite();
            }
        }
    }

    fn sort_elite(&mut self) {
        self.elite
            .sort_by(|a, b| Self::elite_priority(b).total_cmp(&Self::elite_priority(a)));
    }

    fn sample_causal(&self, rng: &mut SplitMix64) -> Option<&AbductiveTrajectory> {
        if self.causal_elite.is_empty() {
            return None;
        }
        let idx = (rng.next_u64() as usize) % self.causal_elite.len();
        Some(&self.causal_elite[idx])
    }

    fn sample(&self, rng: &mut SplitMix64) -> Option<&AbductiveTrajectory> {
        if self.is_empty() {
            return None;
        }
        let use_elite =
            !self.elite.is_empty() && (self.recent.is_empty() || rng.next_f64() < 0.5);
        if use_elite {
            let lps: Vec<f64> = self.elite.iter().map(|t| t.log_phi_sharp).collect();
            let idx = sample_from_log_probs(&lps, 4.0, 0.25, rng);
            Some(&self.elite[idx])
        } else {
            let idx = (rng.next_u64() as usize) % self.recent.len();
            self.recent.get(idx)
        }
    }
}

#[derive(Clone, Debug)]
pub struct AdamOptimizer {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    step: u64,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl AdamOptimizer {
    pub fn new(param_count: usize, lr: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-4,
            max_grad_norm: 3.0,
            step: 0,
            m: vec![0.0; param_count],
            v: vec![0.0; param_count],
        }
    }

    pub fn step(&mut self, params: &mut [f64], grads: &[f64]) -> f64 {
        debug_assert_eq!(params.len(), grads.len());
        debug_assert_eq!(params.len(), self.m.len());
        let norm_sq: f64 = grads.iter().map(|&g| g * g).sum();
        let grad_norm = norm_sq.sqrt();
        let clip_scale = if grad_norm > self.max_grad_norm && grad_norm > 0.0 {
            self.max_grad_norm / grad_norm
        } else {
            1.0
        };
        self.step += 1;
        let bc1 = 1.0 - self.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.beta2.powi(self.step as i32);
        for i in 0..params.len() {
            let g = grads[i] * clip_scale;
            if !g.is_finite() {
                continue;
            }
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -=
                self.lr * (m_hat / (v_hat.sqrt() + self.eps) + self.weight_decay * params[i]);
        }
        grad_norm
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainStepMetrics {
    pub mean_subtb_loss: f64,
    pub mean_log_phi_sharp: f64,
    pub best_log_phi_sharp: f64,
    pub mean_terminal_residual: f64,
    pub exact_trajectories: usize,
    pub grad_norm: f64,
    pub trajectories_used: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SubTbTrainConfig {
    pub learning_rate: f64,
    pub subtb_lambda: f64,
    pub max_trajectory_steps: usize,
    pub sample_temperature: f64,
    pub epsilon_uniform: f64,
    pub replay_samples_per_step: usize,
    pub use_back_and_forth: bool,
    pub back_and_forth_steps: usize,
    pub ls_iterations: usize,
    pub ls_proposals_per_iter: usize,
    pub ls_metropolis_temp: f64,
    pub refutation_cfg: RefutationConfig,
    pub reward_beta: f64,
}

impl Default for SubTbTrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-3,
            subtb_lambda: 0.9,
            max_trajectory_steps: 26,
            sample_temperature: 1.05,
            epsilon_uniform: 0.03,
            replay_samples_per_step: 2,
            use_back_and_forth: true,
            back_and_forth_steps: 8,
            ls_iterations: 6,
            ls_proposals_per_iter: 2,
            ls_metropolis_temp: 1.5,
            refutation_cfg: RefutationConfig::default(),
            reward_beta: 3.8,
        }
    }
}
pub struct SubTbTrainer {
    cfg: SubTbTrainConfig,
    optimizer: AdamOptimizer,
    replay: TrajectoryReplayBuffer,
    rng: SplitMix64,
    current_difficulty: u8,
}
impl SubTbTrainer {
    pub fn new(
        backbone: &RelationalBackbone,
        cfg: SubTbTrainConfig,
        replay_elite: usize,
        replay_recent: usize,
        seed: u64,
    ) -> Self {
        Self {
            cfg,
            optimizer: AdamOptimizer::new(backbone.param_count(), cfg.learning_rate),
            replay: TrajectoryReplayBuffer::new(replay_elite, replay_recent),
            rng: SplitMix64::new(seed),
            current_difficulty: 0,
        }
    }
    
    pub fn concrete_causal_replay_len(&self) -> usize {
        self.replay.concrete_causal_len()
    }

    pub fn poly_causal_replay_len(&self) -> usize {
        self.replay.poly_causal_len()
    }

    pub fn set_difficulty(&mut self, difficulty: u8) {
        self.current_difficulty = difficulty.min(3);
    }

    pub fn abstract_causal_replay_len(&self) -> usize {
        self.replay.abstract_causal_len()
    }

    pub fn bridge_replay_len(&self) -> usize {
        self.replay.bridge_len()
    }

    pub fn causal_replay_len(&self) -> usize {
        self.replay.causal_len()
    }

    pub fn replay_len(&self) -> usize {
        self.replay.len()
    }

    pub fn set_max_trajectory_steps(&mut self, max_steps: usize) {
        self.cfg.max_trajectory_steps = max_steps.max(4);
    }

    pub fn set_learning_rate(&mut self, lr: f64) {
        self.optimizer.lr = lr.max(1e-6);
    }
    
    pub fn train_step(
        &mut self,
        backbone: &mut RelationalBackbone,
        batch: &[TrainingSample],
    ) -> TrainStepMetrics {
        assert!(
            !batch.is_empty(),
            "Le batch d'entraînement ne peut pas être vide"
        );
        let mut trajectories =
            Vec::with_capacity(2 * batch.len() + self.cfg.replay_samples_per_step + 8);
        let abstract_boost = self.current_difficulty >= 1;

        for sample in batch {
            let is_multi_sym = sample.effect.alphabet().len() >= 3;
            let c_len_start = self.replay.causal_len();
            let p_len_start = self.replay.poly_causal_len();
            let conc_len_start = self.replay.concrete_causal_len();
            let need_poly = abstract_boost && p_len_start < 24;
            let need_conc = conc_len_start < 24;
            let sample_abs_boost = if !is_multi_sym && need_conc {
                false
            } else {
                abstract_boost
            };

            let s_seed = self.rng.next_u64();
            let traj = sample_on_policy_with_boost(
                backbone,
                &sample.effect,
                sample.recommended_graph_cfg.clone(),
                self.cfg.refutation_cfg,
                self.cfg.max_trajectory_steps,
                self.cfg.sample_temperature,
                self.cfg.epsilon_uniform,
                sample_abs_boost,
                s_seed,
            );
            self.replay.push(traj.clone());

            let mut eps_explore = if c_len_start == 0 {
                0.35
            } else if c_len_start < 15 {
                0.20
            } else {
                0.14
            };
            let mut eps_ls = if c_len_start == 0 { 0.22 } else { 0.12 };
            let mut temp_explore = (self.cfg.sample_temperature * 1.65).max(1.75);
            if need_poly && is_multi_sym {
                if p_len_start == 0 {
                    eps_explore = 0.35;
                    eps_ls = 0.24;
                    temp_explore = 2.0;
                } else if p_len_start < 12 {
                    eps_explore = 0.26;
                    eps_ls = 0.18;
                    temp_explore = 1.8;
                } else {
                    eps_explore = 0.18;
                    eps_ls = 0.14;
                    temp_explore = 1.65;
                }
            } else if need_conc && !is_multi_sym {
                if conc_len_start == 0 {
                    eps_explore = 0.35;
                    eps_ls = 0.24;
                    temp_explore = 2.0;
                } else if conc_len_start < 12 {
                    eps_explore = 0.24;
                    eps_ls = 0.16;
                    temp_explore = 1.75;
                } else {
                    eps_explore = 0.16;
                    eps_ls = 0.12;
                    temp_explore = 1.6;
                }
            }

            let t_seed = self.rng.next_u64();
            let tempered = sample_on_policy_with_boost(
                backbone,
                &sample.effect,
                sample.recommended_graph_cfg.clone(),
                self.cfg.refutation_cfg,
                self.cfg.max_trajectory_steps,
                temp_explore,
                eps_explore,
                sample_abs_boost,
                t_seed,
            );
            self.replay.push(tempered.clone());

            let traj_is_dead_verbatim = traj.terminal_residual_norm <= 1e-9
                && traj.generativity <= 1e-6
                && !traj.has_bound_var;
            let seed_for_ls =
                if traj_is_dead_verbatim || tempered.log_phi_sharp > traj.log_phi_sharp {
                    &tempered
                } else {
                    &traj
                };
            let ls_iters =
                if c_len_start == 0 || (need_poly && is_multi_sym) || (need_conc && !is_multi_sym) {
                    self.cfg.ls_iterations.max(8)
                } else {
                    self.cfg.ls_iterations
                };
            if self.cfg.use_back_and_forth && self.cfg.ls_iterations > 0 {
                if let Some(ls_best) = run_local_search_gfn(
                    backbone,
                    seed_for_ls,
                    ls_iters,
                    self.cfg.ls_proposals_per_iter,
                    self.cfg.back_and_forth_steps,
                    self.cfg.max_trajectory_steps,
                    self.cfg.refutation_cfg,
                    1.35,
                    eps_ls,
                    sample_abs_boost,
                    self.cfg.ls_metropolis_temp,
                    &mut self.rng,
                ) {
                    self.replay.push(ls_best.clone());
                    trajectories.push(ls_best);
                }
            }
            trajectories.push(traj);
            trajectories.push(tempered);
        }

        if self.cfg.use_back_and_forth && self.cfg.ls_iterations > 0 {
            let p_now = self.replay.poly_causal_len();
            let conc_now = self.replay.concrete_causal_len();
            let use_multi_bridge = abstract_boost
                && p_now < 20
                && p_now <= conc_now
                && self.replay.multi_sym_bridge_len() > 0;
            let use_bridge = self.replay.bridge_len() > 0 && self.rng.next_f64() < 0.75;
            let (base_opt, iters, replay_abs_boost, eps_ls_replay) = if use_multi_bridge {
                (
                    self.replay.sample_multi_sym_bridge(&mut self.rng).cloned(),
                    6usize,
                    true,
                    0.22,
                )
            } else if use_bridge {
                let want_conc = conc_now < 20 && conc_now <= p_now;
                (
                    self.replay.sample_bridge(&mut self.rng).cloned(),
                    if want_conc { 6usize } else { 4usize },
                    !want_conc && abstract_boost,
                    if want_conc { 0.22 } else { 0.12 },
                )
            } else {
                (
                    self.replay.sample(&mut self.rng).cloned(),
                    2usize,
                    abstract_boost,
                    0.10,
                )
            };
            if let Some(base) = base_opt {
                if let Some(bf_traj) = run_local_search_gfn(
                    backbone,
                    &base,
                    iters,
                    self.cfg.ls_proposals_per_iter,
                    self.cfg.back_and_forth_steps,
                    self.cfg.max_trajectory_steps,
                    self.cfg.refutation_cfg,
                    1.35,
                    eps_ls_replay,
                    replay_abs_boost,
                    self.cfg.ls_metropolis_temp,
                    &mut self.rng,
                ) {
                    self.replay.push(bf_traj.clone());
                    trajectories.push(bf_traj);
                }
            }
        }

        let mut replay_seen: Vec<ObservationGraph> = Vec::new();
        let p_len = self.replay.poly_causal_len();
        let conc_len = self.replay.concrete_causal_len();

        if abstract_boost && p_len > 0 {
            let poly_draws = if p_len >= 4 { 2 } else { 1 };
            for _ in 0..poly_draws {
                if let Some(p_traj) = self.replay.sample_poly_causal(&mut self.rng).cloned() {
                    if !replay_seen.contains(&p_traj.obs) {
                        replay_seen.push(p_traj.obs.clone());
                        trajectories.push(p_traj);
                    }
                }
            }
        }

        if conc_len > 0 {
            let conc_draws = if conc_len >= 4 { 2 } else { 1 };
            for _ in 0..conc_draws {
                if let Some(k_traj) = self.replay.sample_concrete_causal(&mut self.rng).cloned() {
                    if !replay_seen.contains(&k_traj.obs) {
                        replay_seen.push(k_traj.obs.clone());
                        trajectories.push(k_traj);
                    }
                }
            }
        }

        let c_len = self.replay.causal_len();
        if c_len > 0 {
            if let Some(c_traj) = self.replay.sample_causal(&mut self.rng).cloned() {
                if !replay_seen.contains(&c_traj.obs) {
                    replay_seen.push(c_traj.obs.clone());
                    trajectories.push(c_traj);
                }
            }
        }

        if conc_len < 6 || (abstract_boost && p_len < 6) {
            if p_len <= conc_len {
                if let Some(mb_traj) = self.replay.sample_multi_sym_bridge(&mut self.rng).cloned()
                {
                    if !replay_seen.contains(&mb_traj.obs) {
                        replay_seen.push(mb_traj.obs.clone());
                        trajectories.push(mb_traj);
                    }
                }
            }
            if let Some(b_traj) = self.replay.sample_bridge(&mut self.rng).cloned() {
                if !replay_seen.contains(&b_traj.obs) {
                    replay_seen.push(b_traj.obs.clone());
                    trajectories.push(b_traj);
                }
            }
        }

        for _ in 0..self.cfg.replay_samples_per_step {
            for _attempt in 0..4 {
                if let Some(t) = self.replay.sample(&mut self.rng).cloned() {
                    if !replay_seen.contains(&t.obs) {
                        replay_seen.push(t.obs.clone());
                        trajectories.push(t);
                        break;
                    }
                }
            }
        }

        self.update_on_trajectories(backbone, &trajectories)
    }

    pub fn update_on_trajectories(
        &mut self,
        backbone: &mut RelationalBackbone,
        trajectories: &[AbductiveTrajectory],
    ) -> TrainStepMetrics {
        assert!(!trajectories.is_empty());
        let n = trajectories.len() as f64;
        let inv_n = 1.0 / n;
        let mut grads = vec![0.0; backbone.param_count()];
        let mut total_loss = 0.0;
        let mut total_log_phi = 0.0;
        let mut total_res = 0.0;
        let mut best_log_phi = f64::NEG_INFINITY;
        let mut exact_trajectories = 0;
        let c_len = self.replay.causal_len();
        let eff_beta = if c_len == 0 {
            2.0
        } else {
            let frac = ((c_len as f64) / 8.0).min(1.0);
            2.2 + frac * (self.cfg.reward_beta - 2.2)
        };
        for traj in trajectories {
            let loss = subtb_loss_and_accumulate_grad(
                backbone,
                traj,
                self.cfg.subtb_lambda,
                eff_beta,
                self.cfg.refutation_cfg,
                inv_n,
                &mut grads,
            );
            total_loss += loss;
            total_log_phi += traj.log_phi_sharp;
            total_res += traj.terminal_residual_norm;
            best_log_phi = best_log_phi.max(traj.log_phi_sharp);
            if traj.terminal_residual_norm <= 1e-9 {
                exact_trajectories += 1;
            }
        }
        let (f_start, f_end) = backbone.layout.flow_param_range;
        for g in &mut grads[f_start..f_end] {
            *g *= 1.5;
        }
        let grad_norm = self.optimizer.step(backbone.params_mut(), &grads);
        TrainStepMetrics {
            mean_subtb_loss: total_loss * inv_n,
            best_log_phi_sharp: best_log_phi,
            mean_log_phi_sharp: total_log_phi * inv_n,
            mean_terminal_residual: total_res * inv_n,
            exact_trajectories,
            grad_norm,
            trajectories_used: trajectories.len(),
        }
    }
}