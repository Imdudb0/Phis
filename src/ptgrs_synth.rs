#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet};
use crate::hypothesis_graph::{
    AddNodeKind, Block, Edge, EdgeKind, ForwardAction, GraphConfig, HypothesisGraph, NodeId,
    NodeKind, RelId, SymbolId,
};
use crate::projector::{ObservationGraph, TerminationReason, project};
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

    fn range_usize(&mut self, low: usize, high_inclusive: usize) -> usize {
        if high_inclusive <= low {
            return low;
        }
        let span = high_inclusive - low + 1;
        low + ((self.next_u64() as usize) % span)
    }

    fn next_bool(&mut self, num: u64, den: u64) -> bool {
        debug_assert!(den > 0);
        (self.next_u64() % den) < num
    }

    fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        debug_assert!(!slice.is_empty());
        let idx = (self.next_u64() as usize) % slice.len();
        &slice[idx]
    }

    fn pick_distinct<T: Copy>(&mut self, slice: &[T], k: usize) -> Option<Vec<T>> {
        if k > slice.len() {
            return None;
        }
        let mut pool = slice.to_vec();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let idx = (self.next_u64() as usize) % pool.len();
            out.push(pool.swap_remove(idx));
        }
        Some(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RuleArchetype {
    PrimitiveRewrite,
    PrimitiveAbstract,
    ConcreteExpansion,
    AbstractDuplication,
    AbstractSwap,
    AbstractBracketing,
    MultiRelTransform,
    ChainedRules,
    FreeRandom,
}

#[derive(Clone, Debug)]
pub struct SynthConfig {
    pub alphabet_pool: Vec<SymbolId>,
    pub num_struct_rels: u8,
    pub min_effect_nodes: usize,
    pub max_effect_nodes: usize,
    pub min_rewrite_steps: usize,
    pub difficulty: u8,
    pub require_self_specified: bool,
    pub require_all_rules_necessary: bool,
    pub require_beats_verbatim: bool,
    pub max_attempts_per_sample: usize,
    pub headroom_nodes: usize,
    pub headroom_rules: usize,
    pub headroom_edges: usize,
    pub refutation_cfg: RefutationConfig,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            alphabet_pool: b"abcdefgh".to_vec(),
            num_struct_rels: 2,
            min_effect_nodes: 3,
            max_effect_nodes: 12,
            min_rewrite_steps: 1,
            difficulty: 3,
            require_self_specified: true,
            require_all_rules_necessary: true,
            require_beats_verbatim: true,
            max_attempts_per_sample: 240,
            headroom_nodes: 2,
            headroom_rules: 1,
            headroom_edges: 5,
            refutation_cfg: RefutationConfig::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrainingSample {
    pub sample_id: u64,
    pub effect: ObservationGraph,
    pub recommended_graph_cfg: GraphConfig,
    pub difficulty: u8,
}

#[derive(Clone, Debug)]
pub struct EvalSample {
    pub training: TrainingSample,
    pub hidden_cause: HypothesisGraph,
    pub hidden_report: RefutationReport,
    pub archetype: RuleArchetype,
    pub rewrite_steps: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SynthStats {
    pub accepted: usize,
    pub rejected_construction: usize,
    pub rejected_non_normal: usize,
    pub rejected_too_few_steps: usize,
    pub rejected_effect_size: usize,
    pub rejected_not_self_specified: usize,
    pub rejected_parasitic_rule: usize,
    pub rejected_not_beating_verbatim: usize,
    pub by_archetype: BTreeMap<RuleArchetype, usize>,
}

struct GraphBuilder {
    graph: HypothesisGraph,
}

impl GraphBuilder {
    fn new(cfg: GraphConfig) -> Self {
        Self {
            graph: HypothesisGraph::new(cfg),
        }
    }

    fn finish(self) -> HypothesisGraph {
        self.graph
    }

    fn add_rule(&mut self) -> Option<NodeId> {
        let id = self.graph.node_count();
        self.graph = self
            .graph
            .apply_forward(&ForwardAction::AddNode(AddNodeKind::Rule))
            .ok()?;
        Some(id)
    }

    fn add_seed_conc(&mut self, symbol: SymbolId) -> Option<NodeId> {
        let id = self.graph.node_count();
        self.graph = self
            .graph
            .apply_forward(&ForwardAction::AddNode(AddNodeKind::ConcIn {
                block: Block::Seed,
                symbol,
            }))
            .ok()?;
        Some(id)
    }

    fn add_rule_conc(&mut self, rule: NodeId, in_lhs: bool, symbol: SymbolId) -> Option<NodeId> {
        let id = self.graph.node_count();
        let block = if in_lhs {
            Block::RuleLhs(rule)
        } else {
            Block::RuleRhs(rule)
        };
        self.graph = self
            .graph
            .apply_forward(&ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }))
            .ok()?;
        Some(id)
    }

    fn add_rule_var(&mut self, rule: NodeId, in_lhs: bool) -> Option<NodeId> {
        let fallback = self.graph.config().alphabet[0];
        let id = self.add_rule_conc(rule, in_lhs, fallback)?;
        self.graph = self
            .graph
            .apply_forward(&ForwardAction::Abstract(id))
            .ok()?;
        Some(id)
    }

    fn connect_struct(&mut self, src: NodeId, dst: NodeId, rel: RelId) -> Option<()> {
        self.graph = self
            .graph
            .apply_forward(&ForwardAction::Connect(Edge::new(
                src,
                dst,
                EdgeKind::Struct(rel),
            )))
            .ok()?;
        Some(())
    }

    fn try_connect_struct(&mut self, src: NodeId, dst: NodeId, rel: RelId) -> bool {
        let action = ForwardAction::Connect(Edge::new(src, dst, EdgeKind::Struct(rel)));
        if let Ok(next) = self.graph.apply_forward(&action) {
            self.graph = next;
            true
        } else {
            false
        }
    }

    fn connect_chain(&mut self, nodes: &[NodeId], rel: RelId) -> Option<()> {
        for pair in nodes.windows(2) {
            self.connect_struct(pair[0], pair[1], rel)?;
        }
        Some(())
    }

    fn connect_same_as(&mut self, u: NodeId, v: NodeId) -> Option<()> {
        self.graph = self
            .graph
            .apply_forward(&ForwardAction::Connect(Edge::new(u, v, EdgeKind::SameAs)))
            .ok()?;
        Some(())
    }
}

pub struct PtgrsSynthesizer {
    cfg: SynthConfig,
    rng: SplitMix64,
    next_id: u64,
    stats: SynthStats,
}

impl PtgrsSynthesizer {
    pub fn new(mut cfg: SynthConfig, seed: u64) -> Result<Self, &'static str> {
        cfg.alphabet_pool.sort_unstable();
        cfg.alphabet_pool.dedup();
        if cfg.alphabet_pool.len() < 2 {
            return Err("alphabet_pool doit contenir au moins 2 symboles distincts");
        }
        if cfg.num_struct_rels == 0 {
            return Err("num_struct_rels doit être >= 1");
        }
        if cfg.min_effect_nodes == 0 || cfg.min_effect_nodes > cfg.max_effect_nodes {
            return Err("Bornes min_effect_nodes / max_effect_nodes invalides");
        }
        Ok(Self {
            cfg,
            rng: SplitMix64::new(seed),
            next_id: 0,
            stats: SynthStats::default(),
        })
    }

    pub fn config(&self) -> &SynthConfig {
        &self.cfg
    }

    pub fn stats(&self) -> &SynthStats {
        &self.stats
    }

    pub fn set_difficulty(&mut self, difficulty: u8) {
        self.cfg.difficulty = difficulty.min(3);
    }
    pub fn set_stage(&mut self, difficulty: u8, num_struct_rels: u8, max_effect_nodes: usize) {
        self.cfg.difficulty = difficulty.min(3);
        self.cfg.num_struct_rels = num_struct_rels.max(1);
        self.cfg.max_effect_nodes = max_effect_nodes.max(self.cfg.min_effect_nodes);
    }

    pub fn next_training_sample(&mut self) -> Option<TrainingSample> {
        self.next_eval_sample().map(|eval| eval.training)
    }

    pub fn next_training_batch(&mut self, batch_size: usize) -> Vec<TrainingSample> {
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            if let Some(sample) = self.next_training_sample() {
                batch.push(sample);
            } else {
                break;
            }
        }
        batch
    }

    pub fn next_eval_sample(&mut self) -> Option<EvalSample> {
        for _ in 0..self.cfg.max_attempts_per_sample {
            let archetype = self.choose_archetype();
            if let Some(sample) = self.try_single_sample(archetype) {
                return Some(sample);
            }
        }
        None
    }

    pub fn next_eval_batch(&mut self, batch_size: usize) -> Vec<EvalSample> {
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            if let Some(sample) = self.next_eval_sample() {
                batch.push(sample);
            } else {
                break;
            }
        }
        batch
    }

    pub fn sample_archetype(&mut self, archetype: RuleArchetype) -> Option<EvalSample> {
        for _ in 0..self.cfg.max_attempts_per_sample {
            if let Some(sample) = self.try_single_sample(archetype) {
                return Some(sample);
            }
        }
        None
    }

    fn choose_archetype(&mut self) -> RuleArchetype {
        let allow_multi_rel = self.cfg.num_struct_rels >= 2;
        let allow_chain = self.cfg.alphabet_pool.len() >= 3 && self.cfg.max_effect_nodes >= 5;
        let mut pool = Vec::new();
        match self.cfg.difficulty {
            0 => {
                pool.push(RuleArchetype::PrimitiveRewrite);
                pool.push(RuleArchetype::PrimitiveRewrite);
                pool.push(RuleArchetype::ConcreteExpansion);
            }
            1 => {
                pool.push(RuleArchetype::PrimitiveRewrite);
                pool.push(RuleArchetype::PrimitiveAbstract);
                pool.push(RuleArchetype::PrimitiveAbstract);
                pool.push(RuleArchetype::ConcreteExpansion);
                pool.push(RuleArchetype::AbstractDuplication);
            }
            2 => {
                pool.push(RuleArchetype::PrimitiveAbstract);
                pool.push(RuleArchetype::ConcreteExpansion);
                pool.push(RuleArchetype::AbstractDuplication);
                pool.push(RuleArchetype::AbstractSwap);
                pool.push(RuleArchetype::AbstractBracketing);
                if allow_multi_rel {
                    pool.push(RuleArchetype::MultiRelTransform);
                }
                if allow_chain {
                    pool.push(RuleArchetype::ChainedRules);
                }
            }
            _ => {
                pool.push(RuleArchetype::PrimitiveAbstract);
                pool.push(RuleArchetype::ConcreteExpansion);
                pool.push(RuleArchetype::AbstractDuplication);
                pool.push(RuleArchetype::AbstractSwap);
                pool.push(RuleArchetype::AbstractBracketing);
                if allow_multi_rel {
                    pool.push(RuleArchetype::MultiRelTransform);
                }
                if allow_chain {
                    pool.push(RuleArchetype::ChainedRules);
                }
                pool.push(RuleArchetype::FreeRandom);
            }
        }
        *self.rng.pick(&pool)
    }

    fn internal_graph_cfg(&self) -> GraphConfig {
        GraphConfig::new(
            self.cfg.alphabet_pool.clone(),
            self.cfg.num_struct_rels,
            32,
            4,
            64,
        )
        .expect("SynthConfig déjà validée")
    }

    fn try_single_sample(&mut self, archetype: RuleArchetype) -> Option<EvalSample> {
        let raw_cause = match archetype {
            RuleArchetype::PrimitiveRewrite => self.build_primitive_rewrite(),
            RuleArchetype::PrimitiveAbstract => self.build_primitive_abstract(),
            RuleArchetype::ConcreteExpansion => self.build_concrete_expansion(),
            RuleArchetype::AbstractDuplication => self.build_abstract_duplication(),
            RuleArchetype::AbstractSwap => self.build_abstract_swap(),
            RuleArchetype::AbstractBracketing => self.build_abstract_bracketing(),
            RuleArchetype::MultiRelTransform => self.build_multi_rel_transform(),
            RuleArchetype::ChainedRules => self.build_chained_rules(),
            RuleArchetype::FreeRandom => self.build_free_random(),
        };
        let Some(raw_cause) = raw_cause else {
            self.stats.rejected_construction += 1;
            return None;
        };
        let outcome = project(&raw_cause, self.cfg.refutation_cfg.projector_cfg);
        if outcome.termination != TerminationReason::NormalForm {
            self.stats.rejected_non_normal += 1;
            return None;
        }
        if outcome.steps_executed < self.cfg.min_rewrite_steps {
            self.stats.rejected_too_few_steps += 1;
            return None;
        }
        let effect = outcome.predicted;
        if effect.node_count() < self.cfg.min_effect_nodes
            || effect.node_count() > self.cfg.max_effect_nodes
        {
            self.stats.rejected_effect_size += 1;
            return None;
        }
        let effect_alpha = effect.alphabet();
        let effect_alpha_set: BTreeSet<SymbolId> = effect_alpha.iter().copied().collect();
        let cause_symbols = collect_concrete_symbols(&raw_cause);
        let is_self_specified = cause_symbols.is_subset(&effect_alpha_set);
        if self.cfg.require_self_specified && !is_self_specified {
            self.stats.rejected_not_self_specified += 1;
            return None;
        }
        let rec_alpha = if self.cfg.require_self_specified {
            effect_alpha
        } else {
            let mut merged: BTreeSet<SymbolId> = effect_alpha_set;
            merged.extend(cause_symbols);
            merged.into_iter().collect()
        };
        let max_nodes =
            raw_cause.node_count().max(effect.node_count() + 1) + self.cfg.headroom_nodes;
        let max_rules = raw_cause.rule_count().max(1) + self.cfg.headroom_rules;
        let max_edges = raw_cause
            .edges()
            .len()
            .max(effect.edge_count() + effect.node_count())
            + self.cfg.headroom_edges;
        let recommended_graph_cfg = GraphConfig::new(
            rec_alpha,
            self.cfg.num_struct_rels,
            max_nodes,
            max_rules,
            max_edges,
        )
        .ok()?;
        let hidden_cause = rebuild_with_config(&raw_cause, recommended_graph_cfg.clone())?;
        let hidden_report = evaluate_phi_sharp(&hidden_cause, &effect, self.cfg.refutation_cfg);
        if !hidden_report.residual.is_zero() {
            self.stats.rejected_non_normal += 1;
            return None;
        }
        if self.cfg.require_all_rules_necessary {
            let all_necessary = !hidden_report.rule_reports.is_empty()
                && hidden_report
                    .rule_reports
                    .iter()
                    .all(|r| r.status == RuleStatus::Necessary);
            if !all_necessary {
                self.stats.rejected_parasitic_rule += 1;
                return None;
            }
        }
        if self.cfg.require_beats_verbatim {
            let verbatim = build_verbatim_copy(&effect, recommended_graph_cfg.clone())?;
            let verbatim_report = evaluate_phi_sharp(&verbatim, &effect, self.cfg.refutation_cfg);
            if hidden_report.log_phi_sharp <= verbatim_report.log_phi_sharp + 0.1 {
                self.stats.rejected_not_beating_verbatim += 1;
                return None;
            }
        }
        let sample_id = self.next_id;
        self.next_id += 1;
        self.stats.accepted += 1;
        *self.stats.by_archetype.entry(archetype).or_insert(0) += 1;
        let training = TrainingSample {
            sample_id,
            effect,
            recommended_graph_cfg,
            difficulty: self.cfg.difficulty,
        };
        Some(EvalSample {
            training,
            hidden_cause,
            hidden_report,
            archetype,
            rewrite_steps: outcome.steps_executed,
        })
    }

    fn build_concrete_expansion(&mut self) -> Option<HypothesisGraph> {
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        if self.cfg.alphabet_pool.len() < 3
            || self.cfg.difficulty == 0
            || self.cfg.max_effect_nodes < 6
        {
            let syms = self.rng.pick_distinct(&self.cfg.alphabet_pool, 2)?;
            let (sym_a, sym_b) = (syms[0], syms[1]);
            let use_separated = self.cfg.max_effect_nodes >= 7 && self.rng.next_bool(1, 2);
            let mut seed_ids = Vec::new();
            if use_separated {
                let max_k = ((self.cfg.max_effect_nodes + 1) / 4).clamp(2, 3);
                let k = if self.cfg.difficulty == 0 {
                    2
                } else {
                    self.rng.range_usize(2, max_k)
                };
                for block in 0..k {
                    if block > 0 {
                        seed_ids.push(b.add_seed_conc(sym_b)?);
                    }
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                }
            } else {
                let max_seed = ((self.cfg.max_effect_nodes + 1) / 2).clamp(3, 5);
                let seed_len = if self.cfg.difficulty == 0 {
                    self.rng.range_usize(3, max_seed.min(4))
                } else {
                    self.rng.range_usize(3, max_seed)
                };
                for _ in 0..seed_len {
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                }
            }
            b.connect_chain(&seed_ids, 0)?;
            let rule = b.add_rule()?;
            let l0 = b.add_rule_conc(rule, true, sym_a)?;
            let l1 = b.add_rule_conc(rule, true, sym_a)?;
            b.connect_struct(l0, l1, 0)?;
            let r0 = b.add_rule_conc(rule, false, sym_a)?;
            let r1 = b.add_rule_conc(rule, false, sym_b)?;
            let r2 = b.add_rule_conc(rule, false, sym_a)?;
            b.connect_chain(&[r0, r1, r2], 0)?;
            return Some(b.finish());
        }
        if self.cfg.alphabet_pool.len() >= 4
            && self.cfg.max_effect_nodes >= 6
            && self.rng.next_bool(1, 2)
        {
            let syms = self.rng.pick_distinct(&self.cfg.alphabet_pool, 4)?;
            let (m, s0, s1, s2) = (syms[0], syms[1], syms[2], syms[3]);
            let max_k = (self.cfg.max_effect_nodes / 3).clamp(2, 4);
            let min_k = self.cfg.min_effect_nodes.div_ceil(3).clamp(2, max_k);
            let k = self.rng.range_usize(min_k, max_k);
            let mut seed_ids = Vec::with_capacity(k);
            for _ in 0..k {
                seed_ids.push(b.add_seed_conc(m)?);
            }
            b.connect_chain(&seed_ids, 0)?;
            let rule = b.add_rule()?;
            let _lhs = b.add_rule_conc(rule, true, m)?;
            let r0 = b.add_rule_conc(rule, false, s0)?;
            let r1 = b.add_rule_conc(rule, false, s1)?;
            let r2 = b.add_rule_conc(rule, false, s2)?;
            b.connect_chain(&[r0, r1, r2], 0)?;
            return Some(b.finish());
        }
        let use_len4 = self.cfg.alphabet_pool.len() >= 4
            && self.cfg.max_effect_nodes >= 8
            && self.cfg.difficulty >= 1
            && self.rng.next_bool(1, 2);
        let syms = self
            .rng
            .pick_distinct(&self.cfg.alphabet_pool, if use_len4 { 4 } else { 3 })?;
        let (sym_a, sym_b, sym_c) = (syms[0], syms[1], syms[2]);
        let rhs_len = if use_len4 { 4 } else { 3 };
        let max_k = (self.cfg.max_effect_nodes / rhs_len).clamp(2, 3);
        let min_k = self.cfg.min_effect_nodes.div_ceil(rhs_len).clamp(2, max_k);
        let k = self.rng.range_usize(min_k, max_k);
        let mut seed_ids = Vec::with_capacity(2 * k);
        for _ in 0..k {
            seed_ids.push(b.add_seed_conc(sym_a)?);
            seed_ids.push(b.add_seed_conc(sym_b)?);
        }
        b.connect_chain(&seed_ids, 0)?;
        let rule = b.add_rule()?;
        let l0 = b.add_rule_conc(rule, true, sym_a)?;
        let l1 = b.add_rule_conc(rule, true, sym_b)?;
        b.connect_struct(l0, l1, 0)?;
        let mut rhs_ids = Vec::with_capacity(rhs_len);
        rhs_ids.push(b.add_rule_conc(rule, false, sym_c)?);
        if use_len4 {
            rhs_ids.push(b.add_rule_conc(rule, false, syms[3])?);
        }
        rhs_ids.push(b.add_rule_conc(rule, false, sym_b)?);
        rhs_ids.push(b.add_rule_conc(rule, false, sym_a)?);
        b.connect_chain(&rhs_ids, 0)?;
        Some(b.finish())
    }
    fn build_abstract_duplication(&mut self) -> Option<HypothesisGraph> {
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        if self.cfg.alphabet_pool.len() >= 3
            && self.cfg.max_effect_nodes >= 5
            && self.rng.next_bool(3, 4)
        {
            let syms = self.rng.pick_distinct(&self.cfg.alphabet_pool, 3)?;
            let (sym_a, p1, p2) = (syms[0], syms[1], syms[2]);
            let s0 = b.add_seed_conc(sym_a)?;
            let s1 = b.add_seed_conc(p1)?;
            let s2 = b.add_seed_conc(p2)?;
            b.connect_chain(&[s0, s1, s2], 0)?;
            let rule = b.add_rule()?;
            let la = b.add_rule_conc(rule, true, sym_a)?;
            let lx = b.add_rule_var(rule, true)?;
            b.connect_struct(la, lx, 0)?;
            let rx1 = b.add_rule_var(rule, false)?;
            let rx2 = b.add_rule_var(rule, false)?;
            let ra = b.add_rule_conc(rule, false, sym_a)?;
            b.connect_chain(&[rx1, rx2, ra], 0)?;
            b.connect_same_as(lx, rx1)?;
            b.connect_same_as(rx1, rx2)?;
            return Some(b.finish());
        }
        let syms = self.rng.pick_distinct(&self.cfg.alphabet_pool, 2)?;
        let (sym_a, sym_b) = (syms[0], syms[1]);
        let payload_candidates: Vec<SymbolId> = self
            .cfg
            .alphabet_pool
            .iter()
            .copied()
            .filter(|&s| s != sym_a && s != sym_b)
            .collect();
        if payload_candidates.is_empty() {
            return None;
        }
        let max_k = (self.cfg.max_effect_nodes / 4).clamp(1, 3);
        let min_k = 1;
        let k = self.rng.range_usize(min_k, max_k);
        let payloads = if k <= payload_candidates.len() {
            self.rng.pick_distinct(&payload_candidates, k)?
        } else {
            (0..k)
                .map(|_| *self.rng.pick(&payload_candidates))
                .collect()
        };
        let mut seed_ids = Vec::with_capacity(3 * k);
        for payload in payloads {
            seed_ids.push(b.add_seed_conc(sym_a)?);
            seed_ids.push(b.add_seed_conc(sym_b)?);
            seed_ids.push(b.add_seed_conc(payload)?);
        }
        b.connect_chain(&seed_ids, 0)?;
        let rule = b.add_rule()?;
        let l0 = b.add_rule_conc(rule, true, sym_a)?;
        let l1 = b.add_rule_conc(rule, true, sym_b)?;
        let lx = b.add_rule_var(rule, true)?;
        b.connect_chain(&[l0, l1, lx], 0)?;
        let r0 = b.add_rule_conc(rule, false, sym_b)?;
        let r1 = b.add_rule_conc(rule, false, sym_a)?;
        let rx1 = b.add_rule_var(rule, false)?;
        let rx2 = b.add_rule_var(rule, false)?;
        b.connect_chain(&[r0, r1, rx1, rx2], 0)?;
        b.connect_same_as(lx, rx1)?;
        b.connect_same_as(rx1, rx2)?;
        Some(b.finish())
    }

    fn build_abstract_swap(&mut self) -> Option<HypothesisGraph> {
        if self.cfg.alphabet_pool.len() < 3 || self.cfg.max_effect_nodes < 5 {
            return None;
        }
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        let sym_a = *self.rng.pick(&self.cfg.alphabet_pool);
        let payload_pool: Vec<SymbolId> = self
            .cfg
            .alphabet_pool
            .iter()
            .copied()
            .filter(|&s| s != sym_a)
            .collect();
        if payload_pool.len() < 2 {
            return None;
        }
        let max_k = (self.cfg.max_effect_nodes / 5).clamp(1, 2);
        let k = self.rng.range_usize(1, max_k);
        let mut seed_ids = Vec::with_capacity(4 * k);
        for _ in 0..k {
            let pair = self.rng.pick_distinct(&payload_pool, 2)?;
            seed_ids.push(b.add_seed_conc(sym_a)?);
            seed_ids.push(b.add_seed_conc(sym_a)?);
            seed_ids.push(b.add_seed_conc(pair[0])?);
            seed_ids.push(b.add_seed_conc(pair[1])?);
        }
        b.connect_chain(&seed_ids, 0)?;
        let rule = b.add_rule()?;
        let l0 = b.add_rule_conc(rule, true, sym_a)?;
        let l1 = b.add_rule_conc(rule, true, sym_a)?;
        let lx = b.add_rule_var(rule, true)?;
        let ly = b.add_rule_var(rule, true)?;
        b.connect_chain(&[l0, l1, lx, ly], 0)?;
        let rx1 = b.add_rule_var(rule, false)?;
        let ry1 = b.add_rule_var(rule, false)?;
        let ra = b.add_rule_conc(rule, false, sym_a)?;
        let ry2 = b.add_rule_var(rule, false)?;
        let rx2 = b.add_rule_var(rule, false)?;
        b.connect_chain(&[rx1, ry1, ra, ry2, rx2], 0)?;
        b.connect_same_as(lx, rx1)?;
        b.connect_same_as(rx1, rx2)?;
        b.connect_same_as(ly, ry1)?;
        b.connect_same_as(ry1, ry2)?;
        Some(b.finish())
    }

    fn build_abstract_bracketing(&mut self) -> Option<HypothesisGraph> {
        if self.cfg.alphabet_pool.len() < 3 || self.cfg.max_effect_nodes < 4 {
            return None;
        }
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        let frame = self.rng.pick_distinct(&self.cfg.alphabet_pool, 3)?;
        let (sym_a, sym_b, sym_c) = (frame[0], frame[1], frame[2]);
        let payload_pool: Vec<SymbolId> = self
            .cfg
            .alphabet_pool
            .iter()
            .copied()
            .filter(|&s| s != sym_b)
            .collect();
        let max_k = (self.cfg.max_effect_nodes / 4).clamp(1, 3);
        let min_k = if max_k >= 2 && self.cfg.difficulty >= 1 {
            2
        } else {
            1
        };
        let k = self.rng.range_usize(min_k, max_k);
        let payloads = if k <= payload_pool.len() {
            self.rng.pick_distinct(&payload_pool, k)?
        } else {
            (0..k).map(|_| *self.rng.pick(&payload_pool)).collect()
        };
        let mut seed_ids = Vec::with_capacity(3 * k);
        for payload in payloads {
            seed_ids.push(b.add_seed_conc(sym_a)?);
            seed_ids.push(b.add_seed_conc(sym_b)?);
            seed_ids.push(b.add_seed_conc(payload)?);
        }
        b.connect_chain(&seed_ids, 0)?;
        let rule = b.add_rule()?;
        let l0 = b.add_rule_conc(rule, true, sym_a)?;
        let l1 = b.add_rule_conc(rule, true, sym_b)?;
        let lx = b.add_rule_var(rule, true)?;
        b.connect_chain(&[l0, l1, lx], 0)?;
        let r0 = b.add_rule_conc(rule, false, sym_c)?;
        let rx = b.add_rule_var(rule, false)?;
        let r2 = b.add_rule_conc(rule, false, sym_b)?;
        let r3 = b.add_rule_conc(rule, false, sym_a)?;
        b.connect_chain(&[r0, rx, r2, r3], 0)?;
        b.connect_same_as(lx, rx)?;
        Some(b.finish())
    }

    fn build_multi_rel_transform(&mut self) -> Option<HypothesisGraph> {
        if self.cfg.num_struct_rels < 2 || self.cfg.max_effect_nodes < 3 {
            return None;
        }
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        let syms = self.rng.pick_distinct(&self.cfg.alphabet_pool, 2)?;
        let sym_a = syms[0];
        let payload_pool: Vec<SymbolId> = self
            .cfg
            .alphabet_pool
            .iter()
            .copied()
            .filter(|&s| s != sym_a)
            .collect();
        if payload_pool.is_empty() {
            return None;
        }
        let max_k = (self.cfg.max_effect_nodes / 3).clamp(1, 3);
        let k = self.rng.range_usize(1, max_k);
        let mut prev_tail: Option<NodeId> = None;
        for _ in 0..k {
            let payload = *self.rng.pick(&payload_pool);
            let na = b.add_seed_conc(sym_a)?;
            let nx = b.add_seed_conc(payload)?;
            b.connect_struct(na, nx, 0)?;
            if let Some(pt) = prev_tail {
                b.connect_struct(pt, na, 1)?;
            }
            prev_tail = Some(nx);
        }
        let rule = b.add_rule()?;
        let la = b.add_rule_conc(rule, true, sym_a)?;
        let lx = b.add_rule_var(rule, true)?;
        b.connect_struct(la, lx, 0)?;
        let ra = b.add_rule_conc(rule, false, sym_a)?;
        let rx1 = b.add_rule_var(rule, false)?;
        let rx2 = b.add_rule_var(rule, false)?;
        b.connect_struct(ra, rx1, 1)?;
        b.connect_struct(ra, rx2, 1)?;
        b.connect_struct(rx1, rx2, 0)?;
        b.connect_same_as(lx, rx1)?;
        b.connect_same_as(rx1, rx2)?;
        Some(b.finish())
    }

    fn build_chained_rules(&mut self) -> Option<HypothesisGraph> {
        if self.cfg.alphabet_pool.len() < 3 || self.cfg.max_effect_nodes < 5 {
            return None;
        }
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        let base = self.rng.pick_distinct(&self.cfg.alphabet_pool, 3)?;
        let (sym_a, sym_b, sym_c) = (base[0], base[1], base[2]);
        let payload_pool: Vec<SymbolId> = self
            .cfg
            .alphabet_pool
            .iter()
            .copied()
            .filter(|&s| s != sym_a && s != sym_c)
            .collect();
        let payload = *self.rng.pick(&payload_pool);
        let max_k = (self.cfg.max_effect_nodes / 5).clamp(1, 2);
        let k = self.rng.range_usize(1, max_k);
        let mut seed_ids = Vec::with_capacity(3 * k);
        for _ in 0..k {
            seed_ids.push(b.add_seed_conc(sym_a)?);
            seed_ids.push(b.add_seed_conc(sym_a)?);
            seed_ids.push(b.add_seed_conc(payload)?);
        }
        b.connect_chain(&seed_ids, 0)?;
        let r1 = b.add_rule()?;
        let r1_l0 = b.add_rule_conc(r1, true, sym_a)?;
        let r1_l1 = b.add_rule_conc(r1, true, sym_a)?;
        b.connect_struct(r1_l0, r1_l1, 0)?;
        let r1_r0 = b.add_rule_conc(r1, false, sym_a)?;
        let r1_r1 = b.add_rule_conc(r1, false, sym_b)?;
        let r1_r2 = b.add_rule_conc(r1, false, sym_c)?;
        b.connect_chain(&[r1_r0, r1_r1, r1_r2], 0)?;
        let r2 = b.add_rule()?;
        let r2_l0 = b.add_rule_conc(r2, true, sym_b)?;
        let r2_l1 = b.add_rule_conc(r2, true, sym_c)?;
        let r2_lx = b.add_rule_var(r2, true)?;
        b.connect_chain(&[r2_l0, r2_l1, r2_lx], 0)?;
        let r2_r0 = b.add_rule_conc(r2, false, sym_c)?;
        let r2_rx1 = b.add_rule_var(r2, false)?;
        let r2_r2 = b.add_rule_conc(r2, false, sym_b)?;
        let r2_rx2 = b.add_rule_var(r2, false)?;
        b.connect_chain(&[r2_r0, r2_rx1, r2_r2, r2_rx2], 0)?;
        b.connect_same_as(r2_lx, r2_rx1)?;
        b.connect_same_as(r2_rx1, r2_rx2)?;
        Some(b.finish())
    }

    fn build_free_random(&mut self) -> Option<HypothesisGraph> {
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        let sub_size = self.cfg.alphabet_pool.len().min(4);
        let local_alpha = self.rng.pick_distinct(&self.cfg.alphabet_pool, sub_size)?;
        let seed_len = self.rng.range_usize(2, 5);
        let mut seed_ids = Vec::with_capacity(seed_len);
        for _ in 0..seed_len {
            let sym = *self.rng.pick(&local_alpha);
            seed_ids.push(b.add_seed_conc(sym)?);
        }
        for i in 1..seed_len {
            let parent = if self.rng.next_bool(2, 3) {
                i - 1
            } else {
                self.rng.range_usize(0, i - 1)
            };
            let rel = self.rng.range_usize(0, usize::from(self.cfg.num_struct_rels - 1)) as RelId;
            b.connect_struct(seed_ids[parent], seed_ids[i], rel)?;
        }
        if seed_len >= 3 && self.rng.next_bool(1, 3) {
            let u = self.rng.range_usize(0, seed_len - 2);
            let v = self.rng.range_usize(u + 1, seed_len - 1);
            let rel = self.rng.range_usize(0, usize::from(self.cfg.num_struct_rels - 1)) as RelId;
            let _ = b.try_connect_struct(seed_ids[u], seed_ids[v], rel);
        }
        let num_rules = if self.rng.next_bool(3, 4) { 1 } else { 2 };
        for _ in 0..num_rules {
            let rule = b.add_rule()?;
            let lhs_len = self.rng.range_usize(1, 3);
            let rhs_len = self.rng.range_usize(1, 4);
            let mut lhs_ids = Vec::with_capacity(lhs_len);
            let mut lhs_vars = Vec::new();
            for i in 0..lhs_len {
                let make_var = i > 0 && self.rng.next_bool(1, 2);
                if make_var {
                    let v = b.add_rule_var(rule, true)?;
                    lhs_ids.push(v);
                    lhs_vars.push(v);
                } else {
                    let sym = *self.rng.pick(&local_alpha);
                    lhs_ids.push(b.add_rule_conc(rule, true, sym)?);
                }
            }
            for i in 1..lhs_len {
                let rel =
                    self.rng.range_usize(0, usize::from(self.cfg.num_struct_rels - 1)) as RelId;
                b.connect_struct(lhs_ids[i - 1], lhs_ids[i], rel)?;
            }
            let mut rhs_ids = Vec::with_capacity(rhs_len);
            for _ in 0..rhs_len {
                let make_var = !lhs_vars.is_empty() && self.rng.next_bool(1, 2);
                if make_var {
                    let rv = b.add_rule_var(rule, false)?;
                    let anchor = *self.rng.pick(&lhs_vars);
                    b.connect_same_as(anchor, rv)?;
                    rhs_ids.push(rv);
                } else {
                    let sym = *self.rng.pick(&local_alpha);
                    rhs_ids.push(b.add_rule_conc(rule, false, sym)?);
                }
            }
            for i in 1..rhs_len {
                let parent = if self.rng.next_bool(3, 4) {
                    i - 1
                } else {
                    self.rng.range_usize(0, i - 1)
                };
                let rel =
                    self.rng.range_usize(0, usize::from(self.cfg.num_struct_rels - 1)) as RelId;
                b.connect_struct(rhs_ids[parent], rhs_ids[i], rel)?;
            }
        }
        Some(b.finish())
    }
    fn build_primitive_rewrite(&mut self) -> Option<HypothesisGraph> {
        if self.cfg.max_effect_nodes < 3 {
            return None;
        }
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        let syms = self.rng.pick_distinct(&self.cfg.alphabet_pool, 2)?;
        let (sym_a, sym_b) = (syms[0], syms[1]);
        let max_len = self.cfg.max_effect_nodes.clamp(3, 6);
        let min_len = self.cfg.min_effect_nodes.clamp(3, max_len);
        let target_len = self.rng.range_usize(min_len, max_len);
        let mut seed_ids = Vec::with_capacity(target_len);
        let mut cascade_rhs = false;
        match target_len {
            3 => {
                for _ in 0..3 {
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                }
                cascade_rhs = true;
            }
            4 => {
                for _ in 0..4 {
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                }
                cascade_rhs = self.rng.next_bool(1, 2);
            }
            5 => {
                if self.rng.next_bool(1, 2) {
                    seed_ids.push(b.add_seed_conc(sym_b)?);
                    for _ in 0..4 {
                        seed_ids.push(b.add_seed_conc(sym_a)?);
                    }
                } else {
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                    seed_ids.push(b.add_seed_conc(sym_b)?);
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                }
            }
            _ => {
                for _ in 0..6 {
                    seed_ids.push(b.add_seed_conc(sym_a)?);
                }
            }
        }
        b.connect_chain(&seed_ids, 0)?;
        let rule = b.add_rule()?;
        let l0 = b.add_rule_conc(rule, true, sym_a)?;
        let l1 = b.add_rule_conc(rule, true, sym_a)?;
        b.connect_struct(l0, l1, 0)?;
        let (rhs0, rhs1) = if cascade_rhs {
            (sym_b, sym_a)
        } else {
            (sym_a, sym_b)
        };
        let r0 = b.add_rule_conc(rule, false, rhs0)?;
        let r1 = b.add_rule_conc(rule, false, rhs1)?;
        b.connect_struct(r0, r1, 0)?;
        Some(b.finish())
    }
    fn build_primitive_abstract(&mut self) -> Option<HypothesisGraph> {
        let mut b = GraphBuilder::new(self.internal_graph_cfg());
        let sym_a = *self.rng.pick(&self.cfg.alphabet_pool);
        let payloads: Vec<SymbolId> = self
            .cfg
            .alphabet_pool
            .iter()
            .copied()
            .filter(|&s| s != sym_a)
            .collect();
        if payloads.is_empty() {
            return None;
        }
        let max_len = self.cfg.max_effect_nodes.clamp(2, 4);
        let min_len = self.cfg.min_effect_nodes.clamp(2, max_len);
        let target_len = self.rng.range_usize(min_len, max_len);
        let mut seed_ids = Vec::with_capacity(target_len);
        let picked = self.rng.pick_distinct(&payloads, target_len - 1)?;
        seed_ids.push(b.add_seed_conc(sym_a)?);
        for p in picked {
            seed_ids.push(b.add_seed_conc(p)?);
        }
        b.connect_chain(&seed_ids, 0)?;
        let rule = b.add_rule()?;
        let la = b.add_rule_conc(rule, true, sym_a)?;
        let lx = b.add_rule_var(rule, true)?;
        b.connect_struct(la, lx, 0)?;
        let rx = b.add_rule_var(rule, false)?;
        let ra = b.add_rule_conc(rule, false, sym_a)?;
        b.connect_struct(rx, ra, 0)?;
        b.connect_same_as(lx, rx)?;
        Some(b.finish())
    }
}

fn collect_concrete_symbols(h: &HypothesisGraph) -> BTreeSet<SymbolId> {
    let mut set = BTreeSet::new();
    for &kind in h.nodes() {
        if let NodeKind::Conc(sym) = kind {
            set.insert(sym);
        }
    }
    set
}

fn rebuild_with_config(h: &HypothesisGraph, target_cfg: GraphConfig) -> Option<HypothesisGraph> {
    let fallback = target_cfg.alphabet[0];
    let mut out = HypothesisGraph::new(target_cfg);
    let mut old_to_new: Vec<Option<NodeId>> = vec![None; h.node_count()];
    old_to_new[0] = Some(0);
    for v in 1..h.node_count() {
        if h.nodes()[v] == NodeKind::Rule {
            let new_id = out.node_count();
            out = out
                .apply_forward(&ForwardAction::AddNode(AddNodeKind::Rule))
                .ok()?;
            old_to_new[v] = Some(new_id);
        }
    }
    let mut lhs_vars = Vec::new();
    let mut rhs_vars = Vec::new();
    for v in 1..h.node_count() {
        if h.nodes()[v] == NodeKind::Rule {
            continue;
        }
        let block = match h.membership(v)? {
            Block::Seed => Block::Seed,
            Block::RuleLhs(r) => Block::RuleLhs(old_to_new[r]?),
            Block::RuleRhs(r) => Block::RuleRhs(old_to_new[r]?),
        };
        let new_id = out.node_count();
        let symbol = match h.nodes()[v] {
            NodeKind::Conc(s) => s,
            NodeKind::Var => {
                match block {
                    Block::RuleLhs(_) => lhs_vars.push(new_id),
                    Block::RuleRhs(_) => rhs_vars.push(new_id),
                    Block::Seed => return None,
                }
                fallback
            }
            NodeKind::Seed | NodeKind::Rule => return None,
        };
        out = out
            .apply_forward(&ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }))
            .ok()?;
        old_to_new[v] = Some(new_id);
    }
    for id in lhs_vars.into_iter().chain(rhs_vars) {
        out = out.apply_forward(&ForwardAction::Abstract(id)).ok()?;
    }
    for &e in h.edges() {
        if !e.kind.is_membership() {
            let ns = old_to_new[e.src]?;
            let nd = old_to_new[e.dst]?;
            out = out
                .apply_forward(&ForwardAction::Connect(Edge::new(ns, nd, e.kind)))
                .ok()?;
        }
    }
    Some(out)
}

pub fn build_verbatim_copy(obs: &ObservationGraph, cfg: GraphConfig) -> Option<HypothesisGraph> {
    let mut b = GraphBuilder::new(cfg);
    let mut ids = Vec::with_capacity(obs.node_count());
    for &sym in &obs.nodes {
        ids.push(b.add_seed_conc(sym)?);
    }
    for &e in &obs.edges {
        if e.src != e.dst {
            b.connect_struct(ids[e.src], ids[e.dst], e.rel)?;
        }
    }
    Some(b.finish())
}