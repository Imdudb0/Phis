#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet};
use crate::hypothesis_graph::{
    AddNodeKind, BackwardAction, BackwardMask, Block, CanonicalKey, Edge, EdgeKind, ForwardAction,
    ForwardMask, GraphConfig, HypothesisGraph, NodeId, NodeKind,
};
use crate::projector::{
    ObservationGraph, ProjectionOutcome, ResidualGraph, TerminationReason, project_and_residual,
};
use crate::refutation::{RefutationConfig, RefutationReport, RuleStatus, evaluate_phi_sharp};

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
}

fn sample_softmax(logits: &[f64], temperature: f64, rng: &mut SplitMix64) -> usize {
    debug_assert!(!logits.is_empty());
    if logits.len() == 1 {
        return 0;
    }
    let temp = temperature.max(1e-6);
    let max_val = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut weights = Vec::with_capacity(logits.len());
    let mut sum = 0.0;
    for &l in logits {
        let w = if l.is_finite() {
            ((l - max_val) / temp).clamp(-500.0, 0.0).exp()
        } else {
            0.0
        };
        weights.push(w);
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return (rng.next_u64() as usize) % logits.len();
    }
    let mut target = rng.next_f64() * sum;
    for (idx, &w) in weights.iter().enumerate() {
        target -= w;
        if target <= 0.0 {
            return idx;
        }
    }
    logits.len() - 1
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub residual_hits: usize,
    pub residual_misses: usize,
    pub refutation_hits: usize,
    pub refutation_misses: usize,
}

#[derive(Clone, Debug)]
struct CachedResidualEntry {
    outcome: ProjectionOutcome,
    residual: ResidualGraph,
}

#[derive(Clone, Debug, Default)]
pub struct CanonicalCache {
    residuals: BTreeMap<CanonicalKey, CachedResidualEntry>,
    refutations: BTreeMap<CanonicalKey, RefutationReport>,
    pub stats: CacheStats,
}

impl CanonicalCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_compute_residual(
        &mut self,
        h: &HypothesisGraph,
        key: &CanonicalKey,
        obs: &ObservationGraph,
        ref_cfg: RefutationConfig,
    ) -> (ProjectionOutcome, ResidualGraph) {
        if let Some(entry) = self.residuals.get(key) {
            self.stats.residual_hits += 1;
            return (entry.outcome.clone(), entry.residual.clone());
        }
        self.stats.residual_misses += 1;
        let (outcome, residual) =
            project_and_residual(h, obs, ref_cfg.projector_cfg, ref_cfg.residual_weights);
        self.residuals.insert(
            key.clone(),
            CachedResidualEntry {
                outcome: outcome.clone(),
                residual: residual.clone(),
            },
        );
        (outcome, residual)
    }

    pub fn get_or_compute_refutation(
        &mut self,
        h: &HypothesisGraph,
        key: &CanonicalKey,
        obs: &ObservationGraph,
        ref_cfg: RefutationConfig,
    ) -> RefutationReport {
        if let Some(report) = self.refutations.get(key) {
            self.stats.refutation_hits += 1;
            return report.clone();
        }
        self.stats.refutation_misses += 1;
        let report = evaluate_phi_sharp(h, obs, ref_cfg);
        self.residuals
            .entry(key.clone())
            .or_insert_with(|| CachedResidualEntry {
                outcome: report.outcome.clone(),
                residual: report.residual.clone(),
            });
        self.refutations.insert(key.clone(), report.clone());
        report
    }

    pub fn cached_residual_count(&self) -> usize {
        self.residuals.len()
    }

    pub fn cached_refutation_count(&self) -> usize {
        self.refutations.len()
    }
}

pub fn extract_rule_pattern_key(h: &HypothesisGraph, rule_id: NodeId) -> Option<CanonicalKey> {
    if rule_id >= h.node_count() || h.nodes()[rule_id] != NodeKind::Rule {
        return None;
    }
    let cfg = h.config().clone();
    let fallback_sym = cfg.alphabet[0];
    let mut mini = HypothesisGraph::new(cfg);
    mini = mini
        .apply_forward(&ForwardAction::AddNode(AddNodeKind::Rule))
        .ok()?;
    let mut map: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    map.insert(rule_id, 1);
    let mut lhs_vars = Vec::new();
    let mut rhs_vars = Vec::new();
    for v in 1..h.node_count() {
        let block = match h.membership(v) {
            Some(Block::RuleLhs(r)) if r == rule_id => Block::RuleLhs(1),
            Some(Block::RuleRhs(r)) if r == rule_id => Block::RuleRhs(1),
            _ => continue,
        };
        let new_id = mini.node_count();
        let symbol = match h.nodes()[v] {
            NodeKind::Conc(s) => s,
            NodeKind::Var => {
                match block {
                    Block::RuleLhs(_) => lhs_vars.push(new_id),
                    Block::RuleRhs(_) => rhs_vars.push(new_id),
                    Block::Seed => {}
                }
                fallback_sym
            }
            NodeKind::Seed | NodeKind::Rule => continue,
        };
        mini = mini
            .apply_forward(&ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }))
            .ok()?;
        map.insert(v, new_id);
    }
    for id in lhs_vars.into_iter().chain(rhs_vars) {
        mini = mini.apply_forward(&ForwardAction::Abstract(id)).ok()?;
    }
    for &e in h.edges() {
        if !e.kind.is_membership() {
            if let (Some(&ns), Some(&nd)) = (map.get(&e.src), map.get(&e.dst)) {
                mini = mini
                    .apply_forward(&ForwardAction::Connect(Edge::new(ns, nd, e.kind)))
                    .ok()?;
            }
        }
    }
    Some(mini.canonical_key())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedForwardView {
    pub mask: ForwardMask,
    pub legal_actions: Vec<ForwardAction>,
    pub blocked_count: usize,
}

#[derive(Clone, Debug, Default)]
pub struct NogoodRegistry {
    dead_states: BTreeSet<CanonicalKey>,
    parasitic_rule_patterns: BTreeSet<CanonicalKey>,
    evaluated_terminals: BTreeSet<CanonicalKey>,
}

impl NogoodRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mark_dead_state(&mut self, key: CanonicalKey) {
        self.dead_states.insert(key);
    }

    pub fn mark_evaluated_terminal(&mut self, key: CanonicalKey) {
        self.evaluated_terminals.insert(key);
    }

    pub fn record_from_refutation(
        &mut self,
        h: &HypothesisGraph,
        report: &RefutationReport,
    ) -> usize {
        let mut added = 0usize;
        for rr in &report.rule_reports {
            if rr.status == RuleStatus::Parasitic {
                if let Some(pattern_key) = extract_rule_pattern_key(h, rr.rule_node) {
                    if self.parasitic_rule_patterns.insert(pattern_key) {
                        added += 1;
                    }
                }
            }
        }
        added
    }

    pub fn dead_state_count(&self) -> usize {
        self.dead_states.len()
    }

    pub fn parasitic_pattern_count(&self) -> usize {
        self.parasitic_rule_patterns.len()
    }

    fn contains_parasitic_pattern(&self, candidate: &HypothesisGraph) -> bool {
        if self.parasitic_rule_patterns.is_empty() {
            return false;
        }
        for (v, &kind) in candidate.nodes().iter().enumerate() {
            if kind == NodeKind::Rule {
                if let Some(pat) = extract_rule_pattern_key(candidate, v) {
                    if self.parasitic_rule_patterns.contains(&pat) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn is_action_blocked(&self, state: &HypothesisGraph, action: &ForwardAction) -> bool {
        let Ok(next) = state.apply_forward(action) else {
            return true;
        };
        let next_key = next.canonical_key();
        if self.dead_states.contains(&next_key) {
            return true;
        }
        if matches!(action, ForwardAction::Stop) && self.evaluated_terminals.contains(&next_key) {
            return true;
        }
        if !matches!(action, ForwardAction::AddNode(_)) && self.contains_parasitic_pattern(&next) {
            return true;
        }
        false
    }

    pub fn apply_mask(
        &self,
        state: &HypothesisGraph,
        raw_mask: &ForwardMask,
    ) -> MaskedForwardView {
        let alphabet = &state.config().alphabet;
        let mut mask = raw_mask.clone();
        let mut blocked_count = 0usize;
        if mask.allow_add_rule
            && self.is_action_blocked(state, &ForwardAction::AddNode(AddNodeKind::Rule))
        {
            mask.allow_add_rule = false;
            blocked_count += 1;
        }
        let mut kept_add_conc = Vec::with_capacity(mask.add_conc.len());
        for &(block, symbol) in &mask.add_conc {
            if self.is_action_blocked(
                state,
                &ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }),
            ) {
                blocked_count += 1;
            } else {
                kept_add_conc.push((block, symbol));
            }
        }
        mask.add_conc = kept_add_conc;
        let mut kept_edges = Vec::with_capacity(mask.connect_edges.len());
        for &edge in &mask.connect_edges {
            if self.is_action_blocked(state, &ForwardAction::Connect(edge)) {
                blocked_count += 1;
            } else {
                kept_edges.push(edge);
            }
        }
        mask.connect_edges = kept_edges;
        for (node, allowed) in mask.abstract_nodes.iter_mut().enumerate() {
            if *allowed && self.is_action_blocked(state, &ForwardAction::Abstract(node)) {
                *allowed = false;
                blocked_count += 1;
            }
        }
        if mask.allow_stop && self.is_action_blocked(state, &ForwardAction::Stop) {
            mask.allow_stop = false;
            blocked_count += 1;
        }
        mask.family_mask = [
            mask.allow_add_rule || !mask.add_conc.is_empty(),
            !mask.connect_edges.is_empty(),
            mask.abstract_nodes.iter().any(|&b| b),
            mask.allow_stop,
        ];
        let legal_actions = mask.to_actions(alphabet);
        MaskedForwardView {
            mask,
            legal_actions,
            blocked_count,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum StructuralFeature {
    SeedNode(NodeKind),
    SeedEdge(NodeKind, u8, NodeKind),
    RulePattern(CanonicalKey),
}

fn extract_structural_multiset(h: &HypothesisGraph) -> BTreeMap<StructuralFeature, usize> {
    let mut bag: BTreeMap<StructuralFeature, usize> = BTreeMap::new();
    for (v, &kind) in h.nodes().iter().enumerate().skip(1) {
        if h.membership(v) == Some(Block::Seed) {
            *bag.entry(StructuralFeature::SeedNode(kind)).or_insert(0) += 1;
        } else if kind == NodeKind::Rule {
            if let Some(pat) = extract_rule_pattern_key(h, v) {
                *bag.entry(StructuralFeature::RulePattern(pat)).or_insert(0) += 1;
            }
        }
    }
    for &e in h.edges() {
        if let EdgeKind::Struct(rel) = e.kind {
            if h.membership(e.src) == Some(Block::Seed) && h.membership(e.dst) == Some(Block::Seed)
            {
                let feat = StructuralFeature::SeedEdge(h.nodes()[e.src], rel, h.nodes()[e.dst]);
                *bag.entry(feat).or_insert(0) += 1;
            }
        }
    }
    bag
}

pub fn structural_distance(h1: &HypothesisGraph, h2: &HypothesisGraph) -> f64 {
    let k1 = h1.canonical_key();
    let k2 = h2.canonical_key();
    if k1 == k2 {
        return 0.0;
    }
    let m1 = extract_structural_multiset(h1);
    let m2 = extract_structural_multiset(h2);
    let mut inter = 0usize;
    let mut union = 0usize;
    let mut all_keys: BTreeSet<&StructuralFeature> = BTreeSet::new();
    all_keys.extend(m1.keys());
    all_keys.extend(m2.keys());
    for feat in all_keys {
        let c1 = m1.get(feat).copied().unwrap_or(0);
        let c2 = m2.get(feat).copied().unwrap_or(0);
        inter += c1.min(c2);
        union += c1.max(c2);
    }
    if union == 0 {
        return 0.05;
    }
    let jaccard = 1.0 - (inter as f64) / (union as f64);
    jaccard.max(0.05)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajectoryStep {
    Forward(ForwardAction),
    Backward(BackwardAction),
}

#[derive(Clone, Debug)]
pub struct ArchivedMode {
    pub graph: HypothesisGraph,
    pub canonical_key: CanonicalKey,
    pub trajectory: Vec<TrajectoryStep>,
    pub report: RefutationReport,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AmbiguityReport {
    pub is_ambiguous: bool,
    pub mode_count: usize,
    pub mode_weights: Vec<f64>,
    pub normalized_entropy: f64,
    pub effective_modes: f64,
    pub top_score_gap: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct MultiModeArchive {
    max_modes: usize,
    min_distance: f64,
    ambiguity_margin: f64,
    ambiguity_temperature: f64,
    modes: Vec<ArchivedMode>,
}

impl MultiModeArchive {
    pub fn new(
        max_modes: usize,
        min_distance: f64,
        ambiguity_margin: f64,
        ambiguity_temperature: f64,
    ) -> Self {
        Self {
            max_modes: max_modes.max(1),
            min_distance: min_distance.clamp(0.0, 1.0),
            ambiguity_margin: ambiguity_margin.max(0.0),
            ambiguity_temperature: ambiguity_temperature.max(1e-6),
            modes: Vec::new(),
        }
    }

    pub fn modes(&self) -> &[ArchivedMode] {
        &self.modes
    }

    pub fn best(&self) -> Option<&ArchivedMode> {
        self.modes.first()
    }

    pub fn consider(
        &mut self,
        graph: HypothesisGraph,
        canonical_key: CanonicalKey,
        trajectory: Vec<TrajectoryStep>,
        report: RefutationReport,
    ) -> bool {
        let mut nearest: Option<(usize, f64)> = None;
        for (idx, existing) in self.modes.iter().enumerate() {
            let d = structural_distance(&existing.graph, &graph);
            if nearest.is_none_or(|(_, best_d)| d < best_d) {
                nearest = Some((idx, d));
            }
        }
        if let Some((idx, d)) = nearest {
            if d < self.min_distance {
                if report.log_phi_sharp > self.modes[idx].report.log_phi_sharp + 1e-12 {
                    self.modes[idx] = ArchivedMode {
                        graph,
                        canonical_key,
                        trajectory,
                        report,
                    };
                    self.sort_modes();
                    return true;
                }
                return false;
            }
        }
        let entry = ArchivedMode {
            graph,
            canonical_key,
            trajectory,
            report,
        };
        if self.modes.len() < self.max_modes {
            self.modes.push(entry);
            self.sort_modes();
            true
        } else if let Some(worst) = self.modes.last() {
            if entry.report.log_phi_sharp > worst.report.log_phi_sharp + 1e-12 {
                let last_idx = self.modes.len() - 1;
                self.modes[last_idx] = entry;
                self.sort_modes();
                true
            } else {
                false
            }
        } else {
            false
        }
    }

    fn sort_modes(&mut self) {
        self.modes.sort_by(|a, b| {
            b.report
                .log_phi_sharp
                .total_cmp(&a.report.log_phi_sharp)
                .then_with(|| a.canonical_key.cmp(&b.canonical_key))
        });
    }

    pub fn ambiguity_report(&self) -> AmbiguityReport {
        let m = self.modes.len();
        if m == 0 {
            return AmbiguityReport {
                is_ambiguous: false,
                mode_count: 0,
                mode_weights: Vec::new(),
                normalized_entropy: 0.0,
                effective_modes: 0.0,
                top_score_gap: None,
            };
        }
        if m == 1 {
            return AmbiguityReport {
                is_ambiguous: false,
                mode_count: 1,
                mode_weights: vec![1.0],
                normalized_entropy: 0.0,
                effective_modes: 1.0,
                top_score_gap: None,
            };
        }
        let max_log = self.modes[0].report.log_phi_sharp;
        let mut raw_w = Vec::with_capacity(m);
        let mut sum = 0.0;
        for mode in &self.modes {
            let scaled = ((mode.report.log_phi_sharp - max_log) / self.ambiguity_temperature)
                .clamp(-500.0, 0.0);
            let w = scaled.exp();
            raw_w.push(w);
            sum += w;
        }
        let mode_weights: Vec<f64> = raw_w.into_iter().map(|w| w / sum).collect();
        let entropy: f64 = mode_weights
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * p.ln())
            .sum();
        let normalized_entropy = (entropy / (m as f64).ln()).clamp(0.0, 1.0);
        let effective_modes = entropy.exp();
        let top_gap = self.modes[0].report.log_phi_sharp - self.modes[1].report.log_phi_sharp;
        let is_ambiguous = top_gap <= self.ambiguity_margin && effective_modes >= 1.5;
        AmbiguityReport {
            is_ambiguous,
            mode_count: m,
            mode_weights,
            normalized_entropy,
            effective_modes,
            top_score_gap: Some(top_gap),
        }
    }
}

pub trait AbductivePolicy {
    fn score_forward(
        &mut self,
        state: &HypothesisGraph,
        obs: &ObservationGraph,
        residual: &ResidualGraph,
        masked: &MaskedForwardView,
    ) -> Vec<f64>;

    fn score_backward(
        &mut self,
        state: &HypothesisGraph,
        obs: &ObservationGraph,
        residual: &ResidualGraph,
        mask: &BackwardMask,
        legal_backward: &[BackwardAction],
    ) -> Vec<f64>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UniformPolicy;

impl AbductivePolicy for UniformPolicy {
    fn score_forward(
        &mut self,
        _state: &HypothesisGraph,
        _obs: &ObservationGraph,
        _residual: &ResidualGraph,
        masked: &MaskedForwardView,
    ) -> Vec<f64> {
        vec![0.0; masked.legal_actions.len()]
    }

    fn score_backward(
        &mut self,
        _state: &HypothesisGraph,
        _obs: &ObservationGraph,
        _residual: &ResidualGraph,
        _mask: &BackwardMask,
        legal_backward: &[BackwardAction],
    ) -> Vec<f64> {
        vec![0.0; legal_backward.len()]
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ResidualGuidedHeuristicPolicy;

impl AbductivePolicy for ResidualGuidedHeuristicPolicy {
    fn score_forward(
        &mut self,
        state: &HypothesisGraph,
        _obs: &ObservationGraph,
        residual: &ResidualGraph,
        masked: &MaskedForwardView,
    ) -> Vec<f64> {
        let missing_syms: BTreeSet<u8> = residual.missing_nodes.iter().map(|&(_, s)| s).collect();
        masked
            .legal_actions
            .iter()
            .map(|action| match *action {
                ForwardAction::Stop => {
                    if residual.is_zero() && residual.summary.generativity > 0.20 {
                        6.0
                    } else if residual.norm < 2.0 && residual.summary.generativity > 0.20 {
                        1.5
                    } else {
                        -2.0
                    }
                }
                ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }) => match block {
                    Block::Seed => {
                        if missing_syms.contains(&symbol) {
                            3.5
                        } else {
                            -0.5
                        }
                    }
                    Block::RuleLhs(_) | Block::RuleRhs(_) => {
                        if missing_syms.contains(&symbol) {
                            1.2
                        } else {
                            0.2
                        }
                    }
                },
                ForwardAction::AddNode(AddNodeKind::Rule) => {
                    if !residual.is_zero() && state.rule_count() == 0 {
                        1.0
                    } else {
                        -0.5
                    }
                }
                ForwardAction::Connect(edge) => match edge.kind {
                    EdgeKind::Struct(_) => {
                        if residual.summary.missing_edges > 0 {
                            3.2
                        } else {
                            0.0
                        }
                    }
                    EdgeKind::SameAs => 1.0,
                    EdgeKind::InSeed | EdgeKind::InLhs | EdgeKind::InRhs => 0.0,
                },
                ForwardAction::Abstract(_) => 0.4,
            })
            .collect()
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
        legal_backward
            .iter()
            .map(|action| match *action {
                BackwardAction::UnStop => 5.0,
                BackwardAction::DelNode(v) => match state.nodes()[v] {
                    NodeKind::Conc(s) if excess_syms.contains(&s) => 2.5,
                    _ => 1.0,
                },
                BackwardAction::DelEdge(_) => 1.2,
                BackwardAction::UnAbstract { .. } => 0.3,
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AskConfig {
    pub budget_steps: usize,
    pub max_forward_run: usize,
    pub min_backtrack_steps: usize,
    pub max_backtrack_steps: usize,
    pub residual_backtrack_scale: f64,
    pub forward_temperature: f64,
    pub backward_temperature: f64,
    pub max_modes: usize,
    pub mode_min_distance: f64,
    pub ambiguity_margin: f64,
    pub ambiguity_temperature: f64,
    pub early_stop_after_modes: Option<usize>,
    pub refutation_cfg: RefutationConfig,
}

impl Default for AskConfig {
    fn default() -> Self {
        Self {
            budget_steps: 120,
            max_forward_run: 24,
            min_backtrack_steps: 2,
            max_backtrack_steps: 12,
            residual_backtrack_scale: 0.5,
            forward_temperature: 1.0,
            backward_temperature: 1.0,
            max_modes: 4,
            mode_min_distance: 0.25,
            ambiguity_margin: 0.75,
            ambiguity_temperature: 1.0,
            early_stop_after_modes: None,
            refutation_cfg: RefutationConfig::default(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionStats {
    pub steps_used: usize,
    pub forward_steps: usize,
    pub backward_steps: usize,
    pub cycles_completed: usize,
    pub full_restarts: usize,
    pub actions_masked_by_nogoods: usize,
    pub parasitic_patterns_learned: usize,
    pub dead_states_recorded: usize,
    pub cache_stats: CacheStats,
}

#[derive(Clone, Debug)]
pub struct AskResult {
    pub modes: Vec<ArchivedMode>,
    pub ambiguity: AmbiguityReport,
    pub stats: SessionStats,
}

pub struct AskController {
    cfg: AskConfig,
}

impl AskController {
    pub fn new(cfg: AskConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> AskConfig {
        self.cfg
    }

    pub fn ask<P: AbductivePolicy>(
        &self,
        obs: &ObservationGraph,
        graph_cfg: GraphConfig,
        policy: &mut P,
        seed: u64,
    ) -> AskResult {
        let mut rng = SplitMix64::new(seed);
        let mut cache = CanonicalCache::new();
        let mut nogoods = NogoodRegistry::new();
        let mut archive = MultiModeArchive::new(
            self.cfg.max_modes,
            self.cfg.mode_min_distance,
            self.cfg.ambiguity_margin,
            self.cfg.ambiguity_temperature,
        );
        let mut stats = SessionStats::default();
        let mut state = HypothesisGraph::new(graph_cfg.clone());
        let mut trajectory: Vec<TrajectoryStep> = Vec::new();
        let mut stagnant_cycles = 0usize;
        let mut anchor_state: Option<HypothesisGraph> = None;
        let mut anchor_traj: Vec<TrajectoryStep> = Vec::new();
        let mut anchor_phi = f64::NEG_INFINITY;
        let mut cycles_on_anchor = 0usize;
        let mut anchor_fires = false;

        while stats.steps_used < self.cfg.budget_steps {
            let mut forward_in_cycle = 0usize;
            let mut hit_dead_end = false;
            while stats.steps_used < self.cfg.budget_steps
                && forward_in_cycle < self.cfg.max_forward_run
                && !state.is_stopped()
            {
                let key = state.canonical_key();
                let (_, residual) =
                    cache.get_or_compute_residual(&state, &key, obs, self.cfg.refutation_cfg);
                if !state.is_initial()
                    && residual.is_zero()
                    && residual.summary.generativity > 0.20
                    && !residual.summary.exec_warning
                {
                    let report = cache.get_or_compute_refutation(
                        &state,
                        &key,
                        obs,
                        self.cfg.refutation_cfg,
                    );
                    if report.log_phi_sharp > 0.5 {
                        archive.consider(state.clone(), key.clone(), trajectory.clone(), report);
                        if state.is_legal_forward(&ForwardAction::Stop) {
                            let stop_action = ForwardAction::Stop;
                            state = state.apply_forward(&stop_action).expect("STOP légal");
                            trajectory.push(TrajectoryStep::Forward(stop_action));
                            stats.steps_used += 1;
                            stats.forward_steps += 1;
                            break;
                        }
                    }
                }
                let raw_mask = state.forward_mask();
                let masked = nogoods.apply_mask(&state, &raw_mask);
                stats.actions_masked_by_nogoods += masked.blocked_count;
                if masked.legal_actions.is_empty() {
                    hit_dead_end = true;
                    break;
                }
                let logits = policy.score_forward(&state, obs, &residual, &masked);
                debug_assert_eq!(logits.len(), masked.legal_actions.len());
                let eff_temp = if anchor_phi > 0.5 {
                    (self.cfg.forward_temperature * 0.75).max(0.45)
                } else {
                    self.cfg.forward_temperature
                };
                let chosen_idx = sample_softmax(&logits, eff_temp, &mut rng);
                let action = masked.legal_actions[chosen_idx];
                state = state
                    .apply_forward(&action)
                    .expect("Action issue de MaskedForwardView toujours légale");
                trajectory.push(TrajectoryStep::Forward(action));
                stats.steps_used += 1;
                stats.forward_steps += 1;
                forward_in_cycle += 1;
                if matches!(action, ForwardAction::Stop) {
                    break;
                }
            }
            let (eval_norm_res, eval_phi, eval_is_verbatim, eval_fires, eval_graph_opt) =
                if !state.is_initial() {
                    let eval_graph = if state.is_stopped() {
                        state
                            .apply_backward(&BackwardAction::UnStop)
                            .expect("UnStop toujours valide sur un état STOP")
                    } else {
                        state.clone()
                    };
                    let eval_key = eval_graph.canonical_key();
                    let report = cache.get_or_compute_refutation(
                        &eval_graph,
                        &eval_key,
                        obs,
                        self.cfg.refutation_cfg,
                    );
                    let norm_res = report.normalized_residual;
                    let phi = report.log_phi_sharp;
                    let fires = report.outcome.termination == TerminationReason::NormalForm
                        && report.outcome.steps_executed > 0
                        && report.necessary_rule_count() > 0;
                    let is_verb = report.residual.is_zero()
                        && report.generativity <= 1e-6
                        && eval_graph.var_count() == 0;
                    stats.parasitic_patterns_learned +=
                        nogoods.record_from_refutation(&eval_graph, &report);
                    if state.is_stopped() {
                        nogoods.mark_evaluated_terminal(state.canonical_key());
                    }
                    if hit_dead_end {
                        nogoods.mark_dead_state(eval_key.clone());
                    }
                    archive.consider(eval_graph.clone(), eval_key, trajectory.clone(), report);
                    stats.cycles_completed += 1;
                    (norm_res, phi, is_verb, fires, Some(eval_graph))
                } else {
                    if hit_dead_end {
                        break;
                    }
                    (1.0, f64::NEG_INFINITY, false, false, None)
                };
            if let Some(target_modes) = self.cfg.early_stop_after_modes {
                let perfect_modes = archive
                    .modes()
                    .iter()
                    .filter(|m| m.report.residual.is_zero() && m.report.log_phi_sharp > 0.5)
                    .count();
                if perfect_modes >= target_modes {
                    break;
                }
            }
            if stats.steps_used >= self.cfg.budget_steps {
                break;
            }
            if eval_is_verbatim {
                state = HypothesisGraph::new(graph_cfg.clone());
                trajectory.clear();
                anchor_state = None;
                anchor_traj.clear();
                anchor_phi = f64::NEG_INFINITY;
                anchor_fires = false;
                stagnant_cycles = 0;
                cycles_on_anchor = 0;
                stats.full_restarts += 1;
                continue;
            }
            if let Some(eg) = eval_graph_opt {
                cycles_on_anchor += 1;
                let meaningful_gain = eval_phi > anchor_phi + 0.15;
                if eval_phi > anchor_phi + 1e-9 {
                    anchor_state = Some(eg);
                    anchor_traj = trajectory.clone();
                    if anchor_traj.last() == Some(&TrajectoryStep::Forward(ForwardAction::Stop)) {
                        anchor_traj.pop();
                    }
                    anchor_phi = eval_phi;
                    anchor_fires = eval_fires;
                    if meaningful_gain {
                        stagnant_cycles = 0;
                    } else {
                        stagnant_cycles += 1;
                    }
                } else {
                    stagnant_cycles += 1;
                }
                let solved_here = eval_norm_res <= 1e-9 && eval_phi > 0.5;
                let dead_anchor = (!anchor_fires && cycles_on_anchor >= 3)
                    || (anchor_phi <= 0.0 && cycles_on_anchor >= 4);
                if stagnant_cycles >= 3 || dead_anchor || (solved_here && cycles_on_anchor >= 2) {
                    state = HypothesisGraph::new(graph_cfg.clone());
                    trajectory.clear();
                    anchor_state = None;
                    anchor_traj.clear();
                    anchor_phi = f64::NEG_INFINITY;
                    anchor_fires = false;
                    stagnant_cycles = 0;
                    cycles_on_anchor = 0;
                    stats.full_restarts += 1;
                    continue;
                }
                if stagnant_cycles > 0 {
                    if let Some(ref anc) = anchor_state {
                        state = anc.clone();
                        trajectory = anchor_traj.clone();
                    }
                }
            }
            let base_back = self
                .compute_backtrack_depth(eval_norm_res, &state, hit_dead_end)
                .min(self.cfg.max_backtrack_steps.max(1));
            let target_back = if eval_norm_res > 0.0 && eval_norm_res <= 0.25 && stagnant_cycles == 0
            {
                if state.is_stopped() { 2 } else { 1 }
            } else {
                match stagnant_cycles {
                    0 => base_back.min(3).max(2),
                    1 => base_back.min(5).max(3),
                    _ => base_back.max(4),
                }
            }
            .min(state.potential().saturating_sub(1).max(1));
            let mut stepped_back = 0usize;
            while stepped_back < target_back
                && stats.steps_used < self.cfg.budget_steps
                && !state.is_initial()
            {
                let b_mask = state.backward_mask();
                let legal_b = b_mask.to_actions(state.edges(), &state.config().alphabet);
                if legal_b.is_empty() {
                    break;
                }
                let action = if state.is_stopped() {
                    BackwardAction::UnStop
                } else {
                    let key = state.canonical_key();
                    let (_, residual) =
                        cache.get_or_compute_residual(&state, &key, obs, self.cfg.refutation_cfg);
                    let logits =
                        policy.score_backward(&state, obs, &residual, &b_mask, &legal_b);
                    debug_assert_eq!(logits.len(), legal_b.len());
                    let idx = sample_softmax(&logits, self.cfg.backward_temperature, &mut rng);
                    legal_b[idx]
                };
                state = state
                    .apply_backward(&action)
                    .expect("Action P_B légale garantie par BackwardMask");
                trajectory.push(TrajectoryStep::Backward(action));
                stats.steps_used += 1;
                stats.backward_steps += 1;
                stepped_back += 1;
                if !state.is_stopped() && !state.is_initial() && !matches!(action, BackwardAction::UnStop) {
                    let key = state.canonical_key();
                    let (_, res) =
                        cache.get_or_compute_residual(&state, &key, obs, self.cfg.refutation_cfg);
                    if res.is_zero() && res.summary.generativity > 0.20 && !res.summary.exec_warning {
                        break;
                    }
                }
            }
            if state.is_initial() {
                stats.full_restarts += 1;
                trajectory.clear();
                anchor_state = None;
                anchor_traj.clear();
                anchor_phi = f64::NEG_INFINITY;
                stagnant_cycles = 0;
                cycles_on_anchor = 0;
                anchor_fires = false;
            } else if hit_dead_end {
                let cur_mask = nogoods.apply_mask(&state, &state.forward_mask());
                if cur_mask.legal_actions.is_empty() {
                    nogoods.mark_dead_state(state.canonical_key());
                    state = HypothesisGraph::new(graph_cfg.clone());
                    trajectory.clear();
                    anchor_state = None;
                    anchor_traj.clear();
                    anchor_phi = f64::NEG_INFINITY;
                    stagnant_cycles = 0;
                    stats.full_restarts += 1;
                    cycles_on_anchor = 0;
                    anchor_fires = false;
                }
            }
        }
        stats.dead_states_recorded = nogoods.dead_state_count();
        stats.cache_stats = cache.stats;
        let ambiguity = archive.ambiguity_report();
        AskResult {
            modes: archive.modes().to_vec(),
            ambiguity,
            stats,
        }
    }

    fn compute_backtrack_depth(
        &self,
        normalized_residual: f64,
        state: &HypothesisGraph,
        hit_dead_end: bool,
    ) -> usize {
        let max_possible = state.potential().saturating_sub(1);
        if max_possible == 0 {
            return 0;
        }
        if hit_dead_end {
            return self.cfg.max_backtrack_steps.min(max_possible).max(1);
        }
        let scale = self.cfg.residual_backtrack_scale.max(1e-6);
        let ratio = (normalized_residual / (normalized_residual + scale)).clamp(0.0, 1.0);
        let span = self
            .cfg
            .max_backtrack_steps
            .saturating_sub(self.cfg.min_backtrack_steps) as f64;
        let raw = (self.cfg.min_backtrack_steps as f64 + span * ratio).ceil() as usize;
        raw.clamp(1, max_possible)
    }
}