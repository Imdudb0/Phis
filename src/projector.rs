#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet};
use crate::hypothesis_graph::{Block, EdgeKind, HypothesisGraph, NodeId, NodeKind, RelId, SymbolId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObsEdge {
    pub src: NodeId,
    pub dst: NodeId,
    pub rel: RelId,
}

impl ObsEdge {
    #[inline]
    pub const fn new(src: NodeId, dst: NodeId, rel: RelId) -> Self {
        Self { src, dst, rel }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObservationGraph {
    pub nodes: Vec<SymbolId>,
    pub edges: BTreeSet<ObsEdge>,
}

impl ObservationGraph {
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            edges: BTreeSet::new(),
        }
    }

    pub fn new(nodes: Vec<SymbolId>, edges: impl IntoIterator<Item = ObsEdge>) -> Self {
        let mut set = BTreeSet::new();
        for e in edges {
            debug_assert!(e.src < nodes.len() && e.dst < nodes.len());
            set.insert(e);
        }
        Self { nodes, edges: set }
    }

    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut edges = BTreeSet::new();
        for i in 0..bytes.len().saturating_sub(1) {
            edges.insert(ObsEdge::new(i, i + 1, 0));
        }
        Self {
            nodes: bytes.to_vec(),
            edges,
        }
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn alphabet(&self) -> Vec<SymbolId> {
        let mut alpha = self.nodes.clone();
        alpha.sort_unstable();
        alpha.dedup();
        alpha
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ElementProvenance {
    Seed,
    RuleConc {
        rule_node: NodeId,
    },
    RuleVar {
        rule_node: NodeId,
        var_class: usize,
        rhs_copies: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PatternAtom {
    Conc(SymbolId),
    Var(usize),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CompiledPattern {
    atoms: Vec<PatternAtom>,
    edges: Vec<ObsEdge>,
    entries: Vec<usize>,
    exits: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CompiledRule {
    rule_node: NodeId,
    lhs: CompiledPattern,
    rhs: CompiledPattern,
    rhs_var_positions: BTreeMap<usize, Vec<usize>>,
}

#[derive(Clone, Debug)]
pub struct CompiledPtgrs {
    seed: ObservationGraph,
    rules: Vec<CompiledRule>,
    pub skipped_rules: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectorConfig {
    pub max_steps: usize,
    pub max_nodes: usize,
    pub max_edges: usize,
    pub stop_on_cycle: bool,
}

impl Default for ProjectorConfig {
    fn default() -> Self {
        Self {
            max_steps: 24,
            max_nodes: 28,
            max_edges: 48,
            stop_on_cycle: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminationReason {
    NormalForm,
    CycleDetected,
    MaxStepsReached,
    MaxNodesReached,
    MaxEdgesReached,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionOutcome {
    pub predicted: ObservationGraph,
    pub node_origin_from_rule: Vec<bool>,
    pub node_provenance: Vec<ElementProvenance>,
    pub edge_provenance: BTreeMap<ObsEdge, ElementProvenance>,
    pub rule_fire_counts: BTreeMap<NodeId, usize>,
    pub var_distinct_bindings: BTreeMap<(NodeId, usize), BTreeSet<SymbolId>>,
    pub active_rule_nodes: BTreeSet<NodeId>,
    pub steps_executed: usize,
    pub skipped_rules: usize,
    pub termination: TerminationReason,
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

fn compute_boundary_nodes(n: usize, edges: &[ObsEdge]) -> (Vec<usize>, Vec<usize>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut in_deg = vec![0usize; n];
    let mut out_deg = vec![0usize; n];
    for e in edges {
        out_deg[e.src] += 1;
        in_deg[e.dst] += 1;
    }
    let min_in = *in_deg.iter().min().unwrap_or(&0);
    let min_out = *out_deg.iter().min().unwrap_or(&0);
    let entries: Vec<usize> = (0..n).filter(|&i| in_deg[i] == min_in).collect();
    let exits: Vec<usize> = (0..n).filter(|&i| out_deg[i] == min_out).collect();
    (entries, exits)
}

fn is_pattern_connected(num_nodes: usize, edges: &[ObsEdge]) -> bool {
    if num_nodes <= 1 {
        return true;
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
    for e in edges {
        adj[e.src].push(e.dst);
        adj[e.dst].push(e.src);
    }
    let mut seen = vec![false; num_nodes];
    let mut stack = vec![0usize];
    seen[0] = true;
    let mut visited = 1usize;
    while let Some(u) = stack.pop() {
        for &v in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                visited += 1;
                stack.push(v);
            }
        }
    }
    visited == num_nodes
}

impl CompiledPtgrs {
    #[inline]
    pub fn seed(&self) -> &ObservationGraph {
        &self.seed
    }

    pub fn has_compiled_rule(&self, rule_id: NodeId) -> bool {
        self.rules.iter().any(|r| r.rule_node == rule_id)
    }

    #[inline]
    pub fn compiled_rule_count(&self) -> usize {
        self.rules.len()
    }

    pub fn has_any_var_rule(&self) -> bool {
        self.rules.iter().any(|r| !r.rhs_var_positions.is_empty())
    }

    pub fn concrete_symbols(&self) -> BTreeSet<SymbolId> {
        let mut syms = BTreeSet::new();
        for &s in &self.seed.nodes {
            syms.insert(s);
        }
        for rule in &self.rules {
            for &atom in rule.lhs.atoms.iter().chain(rule.rhs.atoms.iter()) {
                if let PatternAtom::Conc(c) = atom {
                    syms.insert(c);
                }
            }
        }
        syms
    }

    pub fn compile(h: &HypothesisGraph) -> Self {
        let n = h.node_count();
        let memberships: Vec<Option<Block>> = (0..n).map(|v| h.membership(v)).collect();
        let mut seed_map: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut seed_nodes: Vec<SymbolId> = Vec::new();
        for (v, &m) in memberships.iter().enumerate() {
            if m == Some(Block::Seed) {
                if let NodeKind::Conc(sym) = h.nodes()[v] {
                    seed_map.insert(v, seed_nodes.len());
                    seed_nodes.push(sym);
                }
            }
        }
        let mut seed_edges = BTreeSet::new();
        for &e in h.edges() {
            if let EdgeKind::Struct(rel) = e.kind {
                if let (Some(&s), Some(&d)) = (seed_map.get(&e.src), seed_map.get(&e.dst)) {
                    seed_edges.insert(ObsEdge::new(s, d, rel));
                }
            }
        }
        let seed = ObservationGraph {
            nodes: seed_nodes,
            edges: seed_edges,
        };
        let mut rules = Vec::new();
        let mut skipped_rules = 0usize;
        for (rule_id, &kind) in h.nodes().iter().enumerate() {
            if kind != NodeKind::Rule {
                continue;
            }
            let mut lhs_ids: Vec<NodeId> = Vec::new();
            let mut rhs_ids: Vec<NodeId> = Vec::new();
            for (v, &m) in memberships.iter().enumerate() {
                match m {
                    Some(Block::RuleLhs(r)) if r == rule_id => lhs_ids.push(v),
                    Some(Block::RuleRhs(r)) if r == rule_id => rhs_ids.push(v),
                    _ => {}
                }
            }
            if lhs_ids.is_empty() || rhs_ids.is_empty() {
                skipped_rules += 1;
                continue;
            }
            let mut all_rule_nodes: Vec<NodeId> = Vec::with_capacity(lhs_ids.len() + rhs_ids.len());
            all_rule_nodes.extend_from_slice(&lhs_ids);
            all_rule_nodes.extend_from_slice(&rhs_ids);
            let mut local_idx: BTreeMap<NodeId, usize> = BTreeMap::new();
            for (i, &nid) in all_rule_nodes.iter().enumerate() {
                local_idx.insert(nid, i);
            }
            let mut dsu = DisjointSet::new(all_rule_nodes.len());
            for &e in h.edges() {
                if e.kind == EdgeKind::SameAs {
                    if let (Some(&a), Some(&b)) = (local_idx.get(&e.src), local_idx.get(&e.dst)) {
                        dsu.union(a, b);
                    }
                }
            }
            let mut root_to_class: BTreeMap<usize, usize> = BTreeMap::new();
            let mut lhs_atoms = Vec::with_capacity(lhs_ids.len());
            let mut lhs_pos: BTreeMap<NodeId, usize> = BTreeMap::new();
            for (pos, &nid) in lhs_ids.iter().enumerate() {
                lhs_pos.insert(nid, pos);
                match h.nodes()[nid] {
                    NodeKind::Conc(sym) => lhs_atoms.push(PatternAtom::Conc(sym)),
                    NodeKind::Var => {
                        let root = dsu.find(local_idx[&nid]);
                        let next_id = root_to_class.len();
                        let class_id = *root_to_class.entry(root).or_insert(next_id);
                        lhs_atoms.push(PatternAtom::Var(class_id));
                    }
                    NodeKind::Seed | NodeKind::Rule => {}
                }
            }
            let mut rhs_atoms = Vec::with_capacity(rhs_ids.len());
            let mut rhs_pos: BTreeMap<NodeId, usize> = BTreeMap::new();
            let mut rhs_var_positions: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            let mut has_unbound_var = false;
            for (pos, &nid) in rhs_ids.iter().enumerate() {
                rhs_pos.insert(nid, pos);
                match h.nodes()[nid] {
                    NodeKind::Conc(sym) => rhs_atoms.push(PatternAtom::Conc(sym)),
                    NodeKind::Var => {
                        let root = dsu.find(local_idx[&nid]);
                        if let Some(&class_id) = root_to_class.get(&root) {
                            rhs_atoms.push(PatternAtom::Var(class_id));
                            rhs_var_positions.entry(class_id).or_default().push(pos);
                        } else {
                            has_unbound_var = true;
                            break;
                        }
                    }
                    NodeKind::Seed | NodeKind::Rule => {}
                }
            }
            if has_unbound_var || rhs_var_positions.len() < root_to_class.len() {
                skipped_rules += 1;
                continue;
            }
            let mut lhs_edges = Vec::new();
            let mut rhs_edges = Vec::new();
            for &e in h.edges() {
                if let EdgeKind::Struct(rel) = e.kind {
                    if let (Some(&s), Some(&d)) = (lhs_pos.get(&e.src), lhs_pos.get(&e.dst)) {
                        lhs_edges.push(ObsEdge::new(s, d, rel));
                    } else if let (Some(&s), Some(&d)) = (rhs_pos.get(&e.src), rhs_pos.get(&e.dst))
                    {
                        rhs_edges.push(ObsEdge::new(s, d, rel));
                    }
                }
            }
            lhs_edges.sort_unstable();
            rhs_edges.sort_unstable();
            if !is_pattern_connected(lhs_atoms.len(), &lhs_edges)
                || !is_pattern_connected(rhs_atoms.len(), &rhs_edges)
            {
                skipped_rules += 1;
                continue;
            }
            let has_rhs_conc = rhs_ids
                .iter()
                .any(|&id| matches!(h.nodes()[id], NodeKind::Conc(_)));
            let expands_structure =
                rhs_ids.len() > lhs_ids.len() || rhs_edges.len() > lhs_edges.len();
            if !has_rhs_conc && !expands_structure {
                skipped_rules += 1;
                continue;
            }
            let (lhs_entries, lhs_exits) = compute_boundary_nodes(lhs_atoms.len(), &lhs_edges);
            let (rhs_entries, rhs_exits) = compute_boundary_nodes(rhs_atoms.len(), &rhs_edges);
            rules.push(CompiledRule {
                rule_node: rule_id,
                lhs: CompiledPattern {
                    atoms: lhs_atoms,
                    edges: lhs_edges,
                    entries: lhs_entries,
                    exits: lhs_exits,
                },
                rhs: CompiledPattern {
                    atoms: rhs_atoms,
                    edges: rhs_edges,
                    entries: rhs_entries,
                    exits: rhs_exits,
                },
                rhs_var_positions,
            });
        }
        rules.sort_by(|a, b| {
            b.lhs
                .atoms
                .len()
                .cmp(&a.lhs.atoms.len())
                .then_with(|| b.lhs.edges.len().cmp(&a.lhs.edges.len()))
                .then_with(|| a.lhs.cmp(&b.lhs))
                .then_with(|| a.rhs.cmp(&b.rhs))
                .then_with(|| a.rule_node.cmp(&b.rule_node))
        });
        Self {
            seed,
            rules,
            skipped_rules,
        }
    }

    pub fn execute(&self, cfg: ProjectorConfig) -> ProjectionOutcome {
        self.execute_internal(&self.seed, None, cfg)
    }

    pub fn execute_with_seed(
        &self,
        custom_seed: &ObservationGraph,
        cfg: ProjectorConfig,
    ) -> ProjectionOutcome {
        self.execute_internal(custom_seed, None, cfg)
    }

    pub fn execute_without_rule(
        &self,
        drop_rule: NodeId,
        cfg: ProjectorConfig,
    ) -> ProjectionOutcome {
        self.execute_internal(&self.seed, Some(drop_rule), cfg)
    }

    pub fn execute_seed_only(&self) -> ProjectionOutcome {
        let n = self.seed.node_count();
        let edge_provenance = self
            .seed
            .edges
            .iter()
            .map(|&e| (e, ElementProvenance::Seed))
            .collect();
        ProjectionOutcome {
            predicted: self.seed.clone(),
            node_origin_from_rule: vec![false; n],
            node_provenance: vec![ElementProvenance::Seed; n],
            edge_provenance,
            rule_fire_counts: BTreeMap::new(),
            var_distinct_bindings: BTreeMap::new(),
            active_rule_nodes: BTreeSet::new(),
            steps_executed: 0,
            skipped_rules: self.skipped_rules,
            termination: TerminationReason::NormalForm,
        }
    }

    fn execute_internal(
        &self,
        custom_seed: &ObservationGraph,
        drop_rule: Option<NodeId>,
        cfg: ProjectorConfig,
    ) -> ProjectionOutcome {
        let mut host = custom_seed.clone();
        let mut node_origin_from_rule = vec![false; host.node_count()];
        let mut node_provenance = vec![ElementProvenance::Seed; host.node_count()];
        let mut edge_provenance: BTreeMap<ObsEdge, ElementProvenance> = host
            .edges
            .iter()
            .map(|&e| (e, ElementProvenance::Seed))
            .collect();
        let mut rule_fire_counts: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut var_distinct_bindings: BTreeMap<(NodeId, usize), BTreeSet<SymbolId>> =
            BTreeMap::new();

        if host.node_count() > cfg.max_nodes {
            return ProjectionOutcome {
                predicted: host,
                node_origin_from_rule,
                node_provenance,
                edge_provenance,
                rule_fire_counts,
                var_distinct_bindings,
                active_rule_nodes: BTreeSet::new(),
                steps_executed: 0,
                skipped_rules: self.skipped_rules,
                termination: TerminationReason::MaxNodesReached,
            };
        }

        let mut visited: BTreeSet<ObservationGraph> = BTreeSet::new();
        if cfg.stop_on_cycle {
            visited.insert(host.clone());
        }

        let mut steps = 0usize;
        while steps < cfg.max_steps {
            let mut applied = false;
            for rule in &self.rules {
                if drop_rule == Some(rule.rule_node) {
                    continue;
                }
                if let Some((mapping, bindings)) = find_first_match(&host, &rule.lhs) {
                    let projected_size =
                        host.node_count() - rule.lhs.atoms.len() + rule.rhs.atoms.len();
                    if projected_size > cfg.max_nodes {
                        let active_rule_nodes = rule_fire_counts.keys().copied().collect();
                        return ProjectionOutcome {
                            predicted: host,
                            node_origin_from_rule,
                            node_provenance,
                            edge_provenance,
                            rule_fire_counts,
                            var_distinct_bindings,
                            active_rule_nodes,
                            steps_executed: steps,
                            skipped_rules: self.skipped_rules,
                            termination: TerminationReason::MaxNodesReached,
                        };
                    }
                    let (next_host, next_origins, next_node_prov, next_edge_prov) = apply_rewrite(
                        &host,
                        &node_origin_from_rule,
                        &node_provenance,
                        &edge_provenance,
                        rule,
                        &mapping,
                        &bindings,
                    );
                    if next_host.edge_count() > cfg.max_edges {
                        let active_rule_nodes = rule_fire_counts.keys().copied().collect();
                        return ProjectionOutcome {
                            predicted: host,
                            node_origin_from_rule,
                            node_provenance,
                            edge_provenance,
                            rule_fire_counts,
                            var_distinct_bindings,
                            active_rule_nodes,
                            steps_executed: steps,
                            skipped_rules: self.skipped_rules,
                            termination: TerminationReason::MaxEdgesReached,
                        };
                    }
                    *rule_fire_counts.entry(rule.rule_node).or_insert(0) += 1;
                    for (&cid, &sym) in &bindings {
                        var_distinct_bindings
                            .entry((rule.rule_node, cid))
                            .or_default()
                            .insert(sym);
                    }
                    host = next_host;
                    node_origin_from_rule = next_origins;
                    node_provenance = next_node_prov;
                    edge_provenance = next_edge_prov;
                    steps += 1;
                    applied = true;
                    if cfg.stop_on_cycle && !visited.insert(host.clone()) {
                        let active_rule_nodes = rule_fire_counts.keys().copied().collect();
                        return ProjectionOutcome {
                            predicted: host,
                            node_origin_from_rule,
                            node_provenance,
                            edge_provenance,
                            rule_fire_counts,
                            var_distinct_bindings,
                            active_rule_nodes,
                            steps_executed: steps,
                            skipped_rules: self.skipped_rules,
                            termination: TerminationReason::CycleDetected,
                        };
                    }
                    break;
                }
            }
            if !applied {
                let active_rule_nodes = rule_fire_counts.keys().copied().collect();
                return ProjectionOutcome {
                    predicted: host,
                    node_origin_from_rule,
                    node_provenance,
                    edge_provenance,
                    rule_fire_counts,
                    var_distinct_bindings,
                    active_rule_nodes,
                    steps_executed: steps,
                    skipped_rules: self.skipped_rules,
                    termination: TerminationReason::NormalForm,
                };
            }
        }
        let active_rule_nodes = rule_fire_counts.keys().copied().collect();
        ProjectionOutcome {
            predicted: host,
            node_origin_from_rule,
            node_provenance,
            edge_provenance,
            rule_fire_counts,
            var_distinct_bindings,
            active_rule_nodes,
            steps_executed: steps,
            skipped_rules: self.skipped_rules,
            termination: TerminationReason::MaxStepsReached,
        }
    }

    pub fn rule_diagnostics(&self) -> BTreeMap<NodeId, bool> {
        let mut out = BTreeMap::new();
        for rule in &self.rules {
            let matches_seed = find_first_match(&self.seed, &rule.lhs).is_some();
            out.insert(rule.rule_node, matches_seed);
        }
        out
    }
}

pub fn project(h: &HypothesisGraph, cfg: ProjectorConfig) -> ProjectionOutcome {
    CompiledPtgrs::compile(h).execute(cfg)
}

fn find_first_match(
    host: &ObservationGraph,
    lhs: &CompiledPattern,
) -> Option<(Vec<NodeId>, BTreeMap<usize, SymbolId>)> {
    let k = lhs.atoms.len();
    if k == 0 || k > host.node_count() {
        return None;
    }
    let mut mapping = vec![usize::MAX; k];
    let mut used = vec![false; host.node_count()];
    let mut bindings: BTreeMap<usize, SymbolId> = BTreeMap::new();
    if backtrack_match(0, host, lhs, &mut mapping, &mut used, &mut bindings) {
        Some((mapping, bindings))
    } else {
        None
    }
}

fn backtrack_match(
    idx: usize,
    host: &ObservationGraph,
    lhs: &CompiledPattern,
    mapping: &mut [NodeId],
    used: &mut [bool],
    bindings: &mut BTreeMap<usize, SymbolId>,
) -> bool {
    if idx == lhs.atoms.len() {
        return true;
    }
    for h_node in 0..host.node_count() {
        if used[h_node] {
            continue;
        }
        let h_sym = host.nodes[h_node];
        let mut inserted_var: Option<usize> = None;
        match lhs.atoms[idx] {
            PatternAtom::Conc(expected) => {
                if h_sym != expected {
                    continue;
                }
            }
            PatternAtom::Var(class_id) => {
                if let Some(&bound) = bindings.get(&class_id) {
                    if bound != h_sym {
                        continue;
                    }
                } else {
                    bindings.insert(class_id, h_sym);
                    inserted_var = Some(class_id);
                }
            }
        }
        let mut edges_ok = true;
        for e in &lhs.edges {
            if e.src == idx && e.dst < idx {
                if !host.edges.contains(&ObsEdge::new(h_node, mapping[e.dst], e.rel)) {
                    edges_ok = false;
                    break;
                }
            } else if e.dst == idx && e.src < idx {
                if !host.edges.contains(&ObsEdge::new(mapping[e.src], h_node, e.rel)) {
                    edges_ok = false;
                    break;
                }
            } else if e.src == idx && e.dst == idx {
                if !host.edges.contains(&ObsEdge::new(h_node, h_node, e.rel)) {
                    edges_ok = false;
                    break;
                }
            }
        }
        if edges_ok {
            mapping[idx] = h_node;
            used[h_node] = true;
            if backtrack_match(idx + 1, host, lhs, mapping, used, bindings) {
                return true;
            }
            used[h_node] = false;
            mapping[idx] = usize::MAX;
        }
        if let Some(cid) = inserted_var {
            bindings.remove(&cid);
        }
    }
    false
}

#[allow(clippy::type_complexity)]
fn apply_rewrite(
    host: &ObservationGraph,
    origins: &[bool],
    node_prov: &[ElementProvenance],
    edge_prov: &BTreeMap<ObsEdge, ElementProvenance>,
    rule: &CompiledRule,
    mapping: &[NodeId],
    bindings: &BTreeMap<usize, SymbolId>,
) -> (
    ObservationGraph,
    Vec<bool>,
    Vec<ElementProvenance>,
    BTreeMap<ObsEdge, ElementProvenance>,
) {
    let n = host.node_count();
    let mut host_to_lhs: Vec<Option<usize>> = vec![None; n];
    for (lhs_idx, &h_node) in mapping.iter().enumerate() {
        host_to_lhs[h_node] = Some(lhs_idx);
    }
    let cap = n - mapping.len() + rule.rhs.atoms.len();
    let mut new_nodes: Vec<SymbolId> = Vec::with_capacity(cap);
    let mut new_origins: Vec<bool> = Vec::with_capacity(cap);
    let mut new_node_prov: Vec<ElementProvenance> = Vec::with_capacity(cap);
    let mut old_to_new: Vec<Option<NodeId>> = vec![None; n];
    for (h_node, &sym) in host.nodes.iter().enumerate() {
        if host_to_lhs[h_node].is_none() {
            old_to_new[h_node] = Some(new_nodes.len());
            new_nodes.push(sym);
            new_origins.push(origins[h_node]);
            new_node_prov.push(node_prov[h_node]);
        }
    }
    let rhs_offset = new_nodes.len();
    for atom in &rule.rhs.atoms {
        match *atom {
            PatternAtom::Conc(c) => {
                new_nodes.push(c);
                new_origins.push(true);
                new_node_prov.push(ElementProvenance::RuleConc {
                    rule_node: rule.rule_node,
                });
            }
            PatternAtom::Var(cid) => {
                let rhs_copies = rule.rhs_var_positions.get(&cid).map_or(1, Vec::len);
                new_nodes.push(bindings[&cid]);
                new_origins.push(true);
                new_node_prov.push(ElementProvenance::RuleVar {
                    rule_node: rule.rule_node,
                    var_class: cid,
                    rhs_copies,
                });
            }
        }
    }
    let mut new_edges: BTreeSet<ObsEdge> = BTreeSet::new();
    let mut new_edge_prov: BTreeMap<ObsEdge, ElementProvenance> = BTreeMap::new();
    for e in &rule.rhs.edges {
        let ne = ObsEdge::new(rhs_offset + e.src, rhs_offset + e.dst, e.rel);
        let prov = match (rule.rhs.atoms[e.src], rule.rhs.atoms[e.dst]) {
            (PatternAtom::Var(cid), _) | (_, PatternAtom::Var(cid)) => {
                let rhs_copies = rule.rhs_var_positions.get(&cid).map_or(1, Vec::len);
                ElementProvenance::RuleVar {
                    rule_node: rule.rule_node,
                    var_class: cid,
                    rhs_copies,
                }
            }
            _ => ElementProvenance::RuleConc {
                rule_node: rule.rule_node,
            },
        };
        new_edges.insert(ne);
        new_edge_prov.insert(ne, prov);
    }
    let lhs_entry_set: BTreeSet<usize> = rule.lhs.entries.iter().copied().collect();
    let lhs_exit_set: BTreeSet<usize> = rule.lhs.exits.iter().copied().collect();
    for &e in &host.edges {
        let old_p = edge_prov
            .get(&e)
            .copied()
            .unwrap_or(ElementProvenance::Seed);
        match (host_to_lhs[e.src], host_to_lhs[e.dst]) {
            (None, None) => {
                let ns = old_to_new[e.src].unwrap();
                let nd = old_to_new[e.dst].unwrap();
                let ne = ObsEdge::new(ns, nd, e.rel);
                new_edges.insert(ne);
                new_edge_prov.entry(ne).or_insert(old_p);
            }
            (Some(_), Some(_)) => {}
            (None, Some(lhs_idx)) => {
                if rule.rhs.atoms.is_empty() {
                    continue;
                }
                let ns = old_to_new[e.src].unwrap();
                let targets = resolve_incoming_targets(rule, lhs_idx, &lhs_entry_set);
                for &rhs_idx in targets {
                    let ne = ObsEdge::new(ns, rhs_offset + rhs_idx, e.rel);
                    new_edges.insert(ne);
                    new_edge_prov.entry(ne).or_insert(old_p);
                }
            }
            (Some(lhs_idx), None) => {
                if rule.rhs.atoms.is_empty() {
                    continue;
                }
                let nd = old_to_new[e.dst].unwrap();
                let sources = resolve_outgoing_sources(rule, lhs_idx, &lhs_exit_set);
                for &rhs_idx in sources {
                    let ne = ObsEdge::new(rhs_offset + rhs_idx, nd, e.rel);
                    new_edges.insert(ne);
                    new_edge_prov.entry(ne).or_insert(old_p);
                }
            }
        }
    }
    (
        ObservationGraph {
            nodes: new_nodes,
            edges: new_edges,
        },
        new_origins,
        new_node_prov,
        new_edge_prov,
    )
}

fn resolve_incoming_targets<'a>(
    rule: &'a CompiledRule,
    lhs_idx: usize,
    lhs_entry_set: &BTreeSet<usize>,
) -> &'a [usize] {
    if lhs_entry_set.contains(&lhs_idx) {
        return &rule.rhs.entries;
    }
    if let PatternAtom::Var(cid) = rule.lhs.atoms[lhs_idx] {
        if let Some(pos) = rule.rhs_var_positions.get(&cid) {
            if pos.len() == 1 {
                return pos.as_slice();
            }
        }
    }
    &rule.rhs.entries
}

fn resolve_outgoing_sources<'a>(
    rule: &'a CompiledRule,
    lhs_idx: usize,
    lhs_exit_set: &BTreeSet<usize>,
) -> &'a [usize] {
    if lhs_exit_set.contains(&lhs_idx) {
        return &rule.rhs.exits;
    }
    if let PatternAtom::Var(cid) = rule.lhs.atoms[lhs_idx] {
        if let Some(pos) = rule.rhs_var_positions.get(&cid) {
            if pos.len() == 1 {
                return pos.as_slice();
            }
        }
    }
    &rule.rhs.exits
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualWeights {
    pub missing_node: f64,
    pub excess_node: f64,
    pub conflict_node: f64,
    pub missing_edge: f64,
    pub excess_edge: f64,
    pub conflict_edge: f64,
}

impl Default for ResidualWeights {
    fn default() -> Self {
        Self {
            missing_node: 1.0,
            excess_node: 1.0,
            conflict_node: 2.2,
            missing_edge: 1.0,
            excess_edge: 1.0,
            conflict_edge: 1.2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeAlignmentStatus {
    Matched(SymbolId),
    Conflict {
        expected: SymbolId,
        predicted: SymbolId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedNode {
    pub obs_node: NodeId,
    pub pred_node: NodeId,
    pub status: NodeAlignmentStatus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualEdgeKind {
    Matched(RelId),
    Missing(RelId),
    Excess(RelId),
    Conflict {
        expected_rel: RelId,
        predicted_rel: RelId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidualEdge {
    pub kind: ResidualEdgeKind,
    pub obs_endpoints: Option<(NodeId, NodeId)>,
    pub pred_endpoints: Option<(NodeId, NodeId)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResidualSummary {
    pub matched_nodes: usize,
    pub missing_nodes: usize,
    pub excess_nodes: usize,
    pub conflict_nodes: usize,
    pub matched_edges: usize,
    pub missing_edges: usize,
    pub excess_edges: usize,
    pub conflict_edges: usize,
    pub exec_steps: usize,
    pub rule_generated_nodes: usize,
    pub predicted_nodes: usize,
    pub exec_warning: bool,
    pub non_normal_term: bool,
    pub active_rule_count: usize,
    pub compiled_rule_count: usize,
    pub r0: f64,
    pub seed_weight: f64,
    pub generativity: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResidualGraph {
    pub aligned_nodes: Vec<AlignedNode>,
    pub missing_nodes: Vec<(NodeId, SymbolId)>,
    pub excess_nodes: Vec<(NodeId, SymbolId)>,
    pub edges: Vec<ResidualEdge>,
    pub summary: ResidualSummary,
    pub norm: f64,
}

impl ResidualGraph {
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.summary.missing_nodes == 0
            && self.summary.excess_nodes == 0
            && self.summary.conflict_nodes == 0
            && self.summary.missing_edges == 0
            && self.summary.excess_edges == 0
            && self.summary.conflict_edges == 0
    }
}

#[inline]
pub fn obs_weight(obs: &ObservationGraph, weights: ResidualWeights) -> f64 {
    obs.node_count() as f64 * weights.missing_node + obs.edge_count() as f64 * weights.missing_edge
}

#[inline]
fn provenance_credit(prov: ElementProvenance, outcome: &ProjectionOutcome) -> f64 {
    match prov {
        ElementProvenance::Seed => 0.0,
        ElementProvenance::RuleConc { rule_node } => {
            let c = outcome.rule_fire_counts.get(&rule_node).copied().unwrap_or(0);
            if c <= 1 {
                0.0
            } else {
                1.0 - 1.0 / (c as f64)
            }
        }
        ElementProvenance::RuleVar {
            rule_node,
            var_class,
            rhs_copies,
        } => {
            let c = outcome.rule_fire_counts.get(&rule_node).copied().unwrap_or(0);
            if c == 0 {
                return 0.0;
            }
            let u = outcome
                .var_distinct_bindings
                .get(&(rule_node, var_class))
                .map_or(0, BTreeSet::len);
            if u >= 2 {
                1.0
            } else if rhs_copies >= 2 {
                0.55
            } else if c >= 2 {
                1.0 - 1.0 / (c as f64)
            } else {
                0.0
            }
        }
    }
}

pub fn compute_generativity(
    outcome: &ProjectionOutcome,
    residual: &ResidualGraph,
    r0: f64,
    seed_weight: f64,
    weights: ResidualWeights,
) -> f64 {
    if r0 <= 1e-12 || outcome.steps_executed == 0 {
        return 0.0;
    }
    let omega_s = if seed_weight <= r0 {
        1.0
    } else {
        (r0 / seed_weight).clamp(0.0, 1.0)
    };
    let mut credit_sum = 0.0;
    for al in &residual.aligned_nodes {
        if matches!(al.status, NodeAlignmentStatus::Matched(_)) {
            if let Some(&prov) = outcome.node_provenance.get(al.pred_node) {
                credit_sum += weights.missing_node * provenance_credit(prov, outcome);
            }
        }
    }
    for re in &residual.edges {
        if let (ResidualEdgeKind::Matched(rel), Some((pu, pv))) = (re.kind, re.pred_endpoints) {
            if let Some(&prov) = outcome.edge_provenance.get(&ObsEdge::new(pu, pv, rel)) {
                credit_sum += weights.missing_edge * provenance_credit(prov, outcome);
            }
        }
    }
    (omega_s * (credit_sum / r0)).clamp(0.0, 1.0)
}

pub fn populate_residual_summary(
    residual: &mut ResidualGraph,
    compiled: &CompiledPtgrs,
    outcome: &ProjectionOutcome,
    obs: &ObservationGraph,
    weights: ResidualWeights,
) {
    let r0 = obs_weight(obs, weights);
    let seed_weight = obs_weight(compiled.seed(), weights);
    let generativity = compute_generativity(outcome, residual, r0, seed_weight, weights);
    let non_normal_term = outcome.termination != TerminationReason::NormalForm;
    residual.summary.exec_steps = outcome.steps_executed;
    residual.summary.rule_generated_nodes =
        outcome.node_origin_from_rule.iter().filter(|&&b| b).count();
    residual.summary.predicted_nodes = outcome.predicted.node_count();
    residual.summary.exec_warning = outcome.skipped_rules > 0 || non_normal_term;
    residual.summary.non_normal_term = non_normal_term;
    residual.summary.active_rule_count = outcome.active_rule_nodes.len();
    residual.summary.compiled_rule_count = compiled.compiled_rule_count();
    residual.summary.r0 = r0;
    residual.summary.seed_weight = seed_weight;
    residual.summary.generativity = generativity;
}

pub fn compute_residual(
    obs: &ObservationGraph,
    pred: &ObservationGraph,
    weights: ResidualWeights,
) -> ResidualGraph {
    let mapping = align_graphs(obs, pred, weights);
    build_residual_from_mapping(obs, pred, &mapping, weights)
}

pub fn project_and_residual(
    h: &HypothesisGraph,
    obs: &ObservationGraph,
    proj_cfg: ProjectorConfig,
    weights: ResidualWeights,
) -> (ProjectionOutcome, ResidualGraph) {
    let compiled = CompiledPtgrs::compile(h);
    let outcome = compiled.execute(proj_cfg);
    let mut residual = compute_residual(obs, &outcome.predicted, weights);
    populate_residual_summary(&mut residual, &compiled, &outcome, obs, weights);
    (outcome, residual)
}

fn build_residual_from_mapping(
    obs: &ObservationGraph,
    pred: &ObservationGraph,
    obs_to_pred: &[Option<NodeId>],
    weights: ResidualWeights,
) -> ResidualGraph {
    let n_obs = obs.node_count();
    let n_pred = pred.node_count();
    let mut pred_to_obs: Vec<Option<NodeId>> = vec![None; n_pred];
    let mut aligned_nodes = Vec::new();
    let mut missing_nodes = Vec::new();
    let mut summary = ResidualSummary::default();
    for u in 0..n_obs {
        match obs_to_pred[u] {
            Some(pu) => {
                pred_to_obs[pu] = Some(u);
                let expected = obs.nodes[u];
                let predicted = pred.nodes[pu];
                let status = if expected == predicted {
                    summary.matched_nodes += 1;
                    NodeAlignmentStatus::Matched(expected)
                } else {
                    summary.conflict_nodes += 1;
                    NodeAlignmentStatus::Conflict {
                        expected,
                        predicted,
                    }
                };
                aligned_nodes.push(AlignedNode {
                    obs_node: u,
                    pred_node: pu,
                    status,
                });
            }
            None => {
                summary.missing_nodes += 1;
                missing_nodes.push((u, obs.nodes[u]));
            }
        }
    }
    let mut excess_nodes = Vec::new();
    for pu in 0..n_pred {
        if pred_to_obs[pu].is_none() {
            summary.excess_nodes += 1;
            excess_nodes.push((pu, pred.nodes[pu]));
        }
    }
    let mut obs_pair_rels: BTreeMap<(NodeId, NodeId), Vec<RelId>> = BTreeMap::new();
    for &e in &obs.edges {
        obs_pair_rels.entry((e.src, e.dst)).or_default().push(e.rel);
    }
    let mut pred_pair_rels: BTreeMap<(NodeId, NodeId), Vec<RelId>> = BTreeMap::new();
    for &e in &pred.edges {
        pred_pair_rels.entry((e.src, e.dst)).or_default().push(e.rel);
    }
    let mut edges = Vec::new();
    let mut consumed_pred_pairs: BTreeSet<(NodeId, NodeId)> = BTreeSet::new();
    for (&(u, v), o_rels) in &obs_pair_rels {
        match (obs_to_pred[u], obs_to_pred[v]) {
            (Some(pu), Some(pv)) => {
                consumed_pred_pairs.insert((pu, pv));
                let empty = Vec::new();
                let p_rels = pred_pair_rels.get(&(pu, pv)).unwrap_or(&empty);
                let mut only_obs = Vec::new();
                let mut only_pred = Vec::new();
                for &r in o_rels {
                    if p_rels.binary_search(&r).is_ok() {
                        summary.matched_edges += 1;
                        edges.push(ResidualEdge {
                            kind: ResidualEdgeKind::Matched(r),
                            obs_endpoints: Some((u, v)),
                            pred_endpoints: Some((pu, pv)),
                        });
                    } else {
                        only_obs.push(r);
                    }
                }
                for &r in p_rels {
                    if o_rels.binary_search(&r).is_err() {
                        only_pred.push(r);
                    }
                }
                let conflicts = only_obs.len().min(only_pred.len());
                for i in 0..conflicts {
                    summary.conflict_edges += 1;
                    edges.push(ResidualEdge {
                        kind: ResidualEdgeKind::Conflict {
                            expected_rel: only_obs[i],
                            predicted_rel: only_pred[i],
                        },
                        obs_endpoints: Some((u, v)),
                        pred_endpoints: Some((pu, pv)),
                    });
                }
                for &r in &only_obs[conflicts..] {
                    summary.missing_edges += 1;
                    edges.push(ResidualEdge {
                        kind: ResidualEdgeKind::Missing(r),
                        obs_endpoints: Some((u, v)),
                        pred_endpoints: None,
                    });
                }
                for &r in &only_pred[conflicts..] {
                    summary.excess_edges += 1;
                    edges.push(ResidualEdge {
                        kind: ResidualEdgeKind::Excess(r),
                        obs_endpoints: None,
                        pred_endpoints: Some((pu, pv)),
                    });
                }
            }
            _ => {
                for &r in o_rels {
                    summary.missing_edges += 1;
                    edges.push(ResidualEdge {
                        kind: ResidualEdgeKind::Missing(r),
                        obs_endpoints: Some((u, v)),
                        pred_endpoints: None,
                    });
                }
            }
        }
    }
    for (&(pu, pv), p_rels) in &pred_pair_rels {
        if consumed_pred_pairs.contains(&(pu, pv)) {
            continue;
        }
        for &r in p_rels {
            summary.excess_edges += 1;
            edges.push(ResidualEdge {
                kind: ResidualEdgeKind::Excess(r),
                obs_endpoints: None,
                pred_endpoints: Some((pu, pv)),
            });
        }
    }
    let norm = summary.missing_nodes as f64 * weights.missing_node
        + summary.excess_nodes as f64 * weights.excess_node
        + summary.conflict_nodes as f64 * weights.conflict_node
        + summary.missing_edges as f64 * weights.missing_edge
        + summary.excess_edges as f64 * weights.excess_edge
        + summary.conflict_edges as f64 * weights.conflict_edge;
    ResidualGraph {
        aligned_nodes,
        missing_nodes,
        excess_nodes,
        edges,
        summary,
        norm,
    }
}

struct IndexedGraph {
    nodes: Vec<SymbolId>,
    out_adj: Vec<Vec<(NodeId, RelId)>>,
    in_adj: Vec<Vec<(NodeId, RelId)>>,
    pair_rels: BTreeMap<(NodeId, NodeId), Vec<RelId>>,
}

impl IndexedGraph {
    fn from_obs(g: &ObservationGraph) -> Self {
        let n = g.node_count();
        let mut out_adj = vec![Vec::new(); n];
        let mut in_adj = vec![Vec::new(); n];
        let mut pair_rels: BTreeMap<(NodeId, NodeId), Vec<RelId>> = BTreeMap::new();
        for &e in &g.edges {
            out_adj[e.src].push((e.dst, e.rel));
            in_adj[e.dst].push((e.src, e.rel));
            pair_rels.entry((e.src, e.dst)).or_default().push(e.rel);
        }
        Self {
            nodes: g.nodes.clone(),
            out_adj,
            in_adj,
            pair_rels,
        }
    }

    fn rels_between(&self, u: NodeId, v: NodeId) -> &[RelId] {
        self.pair_rels.get(&(u, v)).map_or(&[], Vec::as_slice)
    }
}

fn evaluate_alignment_cost(
    obs: &IndexedGraph,
    pred: &IndexedGraph,
    obs_to_pred: &[Option<NodeId>],
    w: ResidualWeights,
) -> f64 {
    let mut pred_used = vec![false; pred.nodes.len()];
    let mut cost = 0.0;
    for (u, &mapped) in obs_to_pred.iter().enumerate() {
        match mapped {
            Some(pu) => {
                pred_used[pu] = true;
                if obs.nodes[u] != pred.nodes[pu] {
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
    let mut consumed_pred_pairs: BTreeSet<(NodeId, NodeId)> = BTreeSet::new();
    for (&(u, v), o_rels) in &obs.pair_rels {
        match (obs_to_pred[u], obs_to_pred[v]) {
            (Some(pu), Some(pv)) => {
                consumed_pred_pairs.insert((pu, pv));
                let p_rels = pred.rels_between(pu, pv);
                cost += pair_edge_cost(o_rels, p_rels, w);
            }
            _ => {
                cost += o_rels.len() as f64 * w.missing_edge;
            }
        }
    }
    for (&(pu, pv), p_rels) in &pred.pair_rels {
        if !consumed_pred_pairs.contains(&(pu, pv)) {
            cost += p_rels.len() as f64 * w.excess_edge;
        }
    }
    cost
}

#[inline]
fn pair_edge_cost(o_rels: &[RelId], p_rels: &[RelId], w: ResidualWeights) -> f64 {
    let mut matched = 0usize;
    for &r in o_rels {
        if p_rels.binary_search(&r).is_ok() {
            matched += 1;
        }
    }
    let only_o = o_rels.len() - matched;
    let only_p = p_rels.len() - matched;
    let conflicts = only_o.min(only_p);
    conflicts as f64 * w.conflict_edge
        + (only_o - conflicts) as f64 * w.missing_edge
        + (only_p - conflicts) as f64 * w.excess_edge
}

fn align_graphs(
    obs: &ObservationGraph,
    pred: &ObservationGraph,
    w: ResidualWeights,
) -> Vec<Option<NodeId>> {
    let n_obs = obs.node_count();
    let n_pred = pred.node_count();
    if n_obs == 0 {
        return Vec::new();
    }
    if n_pred == 0 {
        return vec![None; n_obs];
    }
    let i_obs = IndexedGraph::from_obs(obs);
    let i_pred = IndexedGraph::from_obs(pred);
    let (mut best_map, mut best_cost) = heuristic_align(&i_obs, &i_pred, w);
    if best_cost == 0.0 {
        return best_map;
    }
    if n_obs <= 6 && n_pred <= 6 {
        let mut ctx = ExactAlignCtx {
            obs: &i_obs,
            pred: &i_pred,
            w,
            best_cost,
            best_map: best_map.clone(),
            budget_left: 12_000,
        };
        let mut current = vec![None; n_obs];
        let mut pred_used = vec![false; n_pred];
        ctx.search(0, 0.0, &mut current, &mut pred_used);
        if ctx.best_cost < best_cost {
            best_map = ctx.best_map;
            best_cost = ctx.best_cost;
        }
    }
    let _ = best_cost;
    best_map
}

struct ExactAlignCtx<'a> {
    obs: &'a IndexedGraph,
    pred: &'a IndexedGraph,
    w: ResidualWeights,
    best_cost: f64,
    best_map: Vec<Option<NodeId>>,
    budget_left: usize,
}

impl<'a> ExactAlignCtx<'a> {
    fn remaining_node_lower_bound(&self, obs_idx: usize, pred_used: &[bool]) -> f64 {
        let rem_o = self.obs.nodes.len() - obs_idx;
        let rem_p = pred_used.iter().filter(|&&u| !u).count();
        let mut o_counts = [0usize; 256];
        for &sym in &self.obs.nodes[obs_idx..] {
            o_counts[usize::from(sym)] += 1;
        }
        let mut p_counts = [0usize; 256];
        for (pu, &used) in pred_used.iter().enumerate() {
            if !used {
                p_counts[usize::from(self.pred.nodes[pu])] += 1;
            }
        }
        let max_exact: usize = o_counts
            .iter()
            .zip(p_counts.iter())
            .map(|(&a, &b)| a.min(b))
            .sum();
        let max_k = rem_o.min(rem_p);
        let candidates = [0usize, max_exact.min(max_k), max_k];
        let mut min_lb = f64::INFINITY;
        for k in candidates {
            let conflicts = k.saturating_sub(max_exact);
            let lb = (rem_o - k) as f64 * self.w.missing_node
                + (rem_p - k) as f64 * self.w.excess_node
                + conflicts as f64 * self.w.conflict_node;
            if lb < min_lb {
                min_lb = lb;
            }
        }
        min_lb
    }

    fn incremental_edge_cost(&self, u: usize, current: &[Option<NodeId>]) -> f64 {
        let mut delta = 0.0;
        let pu_opt = current[u];
        let o_self = self.obs.rels_between(u, u);
        match pu_opt {
            Some(pu) => {
                let p_self = self.pred.rels_between(pu, pu);
                if !o_self.is_empty() || !p_self.is_empty() {
                    delta += pair_edge_cost(o_self, p_self, self.w);
                }
            }
            None => {
                delta += o_self.len() as f64 * self.w.missing_edge;
            }
        }
        for v in 0..u {
            let pv_opt = current[v];
            let o_uv = self.obs.rels_between(u, v);
            let o_vu = self.obs.rels_between(v, u);
            match (pu_opt, pv_opt) {
                (Some(pu), Some(pv)) => {
                    let p_uv = self.pred.rels_between(pu, pv);
                    let p_vu = self.pred.rels_between(pv, pu);
                    if !o_uv.is_empty() || !p_uv.is_empty() {
                        delta += pair_edge_cost(o_uv, p_uv, self.w);
                    }
                    if !o_vu.is_empty() || !p_vu.is_empty() {
                        delta += pair_edge_cost(o_vu, p_vu, self.w);
                    }
                }
                _ => {
                    delta += (o_uv.len() + o_vu.len()) as f64 * self.w.missing_edge;
                }
            }
        }
        delta
    }

    fn search(
        &mut self,
        u: usize,
        acc_cost: f64,
        current: &mut [Option<NodeId>],
        pred_used: &mut [bool],
    ) {
        if self.budget_left == 0 {
            return;
        }
        self.budget_left -= 1;
        if acc_cost + self.remaining_node_lower_bound(u, pred_used) >= self.best_cost - 1e-12 {
            return;
        }
        if u == self.obs.nodes.len() {
            let total = evaluate_alignment_cost(self.obs, self.pred, current, self.w);
            if total < self.best_cost - 1e-12 {
                self.best_cost = total;
                self.best_map = current.to_vec();
            }
            return;
        }
        let mut candidates: Vec<NodeId> = (0..self.pred.nodes.len())
            .filter(|&pu| !pred_used[pu])
            .collect();
        let target_sym = self.obs.nodes[u];
        candidates.sort_by_key(|&pu| usize::from(self.pred.nodes[pu] != target_sym));
        for pu in candidates {
            pred_used[pu] = true;
            current[u] = Some(pu);
            let node_delta = if self.pred.nodes[pu] == target_sym {
                0.0
            } else {
                self.w.conflict_node
            };
            let edge_delta = self.incremental_edge_cost(u, current);
            self.search(u + 1, acc_cost + node_delta + edge_delta, current, pred_used);
            current[u] = None;
            pred_used[pu] = false;
            if self.best_cost == 0.0 || self.budget_left == 0 {
                return;
            }
        }
        current[u] = None;
        let edge_delta = self.incremental_edge_cost(u, current);
        self.search(
            u + 1,
            acc_cost + self.w.missing_node + edge_delta,
            current,
            pred_used,
        );
    }
}

fn heuristic_align(
    obs: &IndexedGraph,
    pred: &IndexedGraph,
    w: ResidualWeights,
) -> (Vec<Option<NodeId>>, f64) {
    let n_obs = obs.nodes.len();
    let n_pred = pred.nodes.len();
    let mut affinity = vec![vec![0.0f64; n_pred]; n_obs];
    for u in 0..n_obs {
        for pu in 0..n_pred {
            let mut score = if obs.nodes[u] == pred.nodes[pu] {
                3.0
            } else {
                0.2
            };
            let mut o_out: Vec<(RelId, SymbolId)> = obs.out_adj[u]
                .iter()
                .map(|&(v, r)| (r, obs.nodes[v]))
                .collect();
            let mut p_out: Vec<(RelId, SymbolId)> = pred.out_adj[pu]
                .iter()
                .map(|&(v, r)| (r, pred.nodes[v]))
                .collect();
            score += multiset_overlap(&mut o_out, &mut p_out) as f64 * 1.5;
            let mut o_in: Vec<(RelId, SymbolId)> = obs.in_adj[u]
                .iter()
                .map(|&(v, r)| (r, obs.nodes[v]))
                .collect();
            let mut p_in: Vec<(RelId, SymbolId)> = pred.in_adj[pu]
                .iter()
                .map(|&(v, r)| (r, pred.nodes[v]))
                .collect();
            score += multiset_overlap(&mut o_in, &mut p_in) as f64 * 1.5;
            affinity[u][pu] = score;
        }
    }
    let mut best_map = vec![None; n_obs];
    let mut best_cost = evaluate_alignment_cost(obs, pred, &best_map, w);
    let mut pairs: Vec<(f64, NodeId, NodeId)> = Vec::with_capacity(n_obs * n_pred);
    for (u, row) in affinity.iter().enumerate() {
        for (pu, &s) in row.iter().enumerate() {
            pairs.push((s, u, pu));
        }
    }
    pairs.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut greedy_map = vec![None; n_obs];
    let mut used_p = vec![false; n_pred];
    for &(_, u, pu) in &pairs {
        if greedy_map[u].is_none() && !used_p[pu] {
            greedy_map[u] = Some(pu);
            used_p[pu] = true;
        }
    }
    let greedy_cost = refine_local_search(obs, pred, &mut greedy_map, w);
    if greedy_cost < best_cost {
        best_cost = greedy_cost;
        best_map = greedy_map;
    }
    let max_anchors = 16.min(pairs.len());
    for &(_, anchor_u, anchor_pu) in pairs.iter().take(max_anchors) {
        if best_cost == 0.0 {
            break;
        }
        let mut map = seed_and_extend(obs, pred, anchor_u, anchor_pu, &affinity);
        let cost = refine_local_search(obs, pred, &mut map, w);
        if cost < best_cost {
            best_cost = cost;
            best_map = map;
        }
    }
    (best_map, best_cost)
}

fn multiset_overlap(a: &mut [(RelId, SymbolId)], b: &mut [(RelId, SymbolId)]) -> usize {
    a.sort_unstable();
    b.sort_unstable();
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    count
}

fn seed_and_extend(
    obs: &IndexedGraph,
    pred: &IndexedGraph,
    anchor_u: NodeId,
    anchor_pu: NodeId,
    affinity: &[Vec<f64>],
) -> Vec<Option<NodeId>> {
    let n_obs = obs.nodes.len();
    let n_pred = pred.nodes.len();
    let mut map = vec![None; n_obs];
    let mut used_p = vec![false; n_pred];
    let mut frontier = std::collections::VecDeque::new();
    map[anchor_u] = Some(anchor_pu);
    used_p[anchor_pu] = true;
    frontier.push_back((anchor_u, anchor_pu));
    while let Some((u, pu)) = frontier.pop_front() {
        for &(v, rel) in &obs.out_adj[u] {
            if map[v].is_some() {
                continue;
            }
            let best_pv = pred.out_adj[pu]
                .iter()
                .filter(|&&(pv, prel)| prel == rel && !used_p[pv])
                .max_by(|&&(pv1, _), &&(pv2, _)| {
                    affinity[v][pv1]
                        .total_cmp(&affinity[v][pv2])
                        .then_with(|| pv2.cmp(&pv1))
                })
                .map(|&(pv, _)| pv);
            if let Some(pv) = best_pv {
                map[v] = Some(pv);
                used_p[pv] = true;
                frontier.push_back((v, pv));
            }
        }
        for &(v, rel) in &obs.in_adj[u] {
            if map[v].is_some() {
                continue;
            }
            let best_pv = pred.in_adj[pu]
                .iter()
                .filter(|&&(pv, prel)| prel == rel && !used_p[pv])
                .max_by(|&&(pv1, _), &&(pv2, _)| {
                    affinity[v][pv1]
                        .total_cmp(&affinity[v][pv2])
                        .then_with(|| pv2.cmp(&pv1))
                })
                .map(|&(pv, _)| pv);
            if let Some(pv) = best_pv {
                map[v] = Some(pv);
                used_p[pv] = true;
                frontier.push_back((v, pv));
            }
        }
    }
    for u in 0..n_obs {
        if map[u].is_some() {
            continue;
        }
        let best_pv = (0..n_pred)
            .filter(|&pv| !used_p[pv])
            .max_by(|&a, &b| affinity[u][a].total_cmp(&affinity[u][b]).then_with(|| b.cmp(&a)));
        if let Some(pv) = best_pv {
            map[u] = Some(pv);
            used_p[pv] = true;
        }
    }
    map
}

fn refine_local_search(
    obs: &IndexedGraph,
    pred: &IndexedGraph,
    map: &mut [Option<NodeId>],
    w: ResidualWeights,
) -> f64 {
    let n_obs = obs.nodes.len();
    let n_pred = pred.nodes.len();
    let mut best_cost = evaluate_alignment_cost(obs, pred, map, w);
    loop {
        let mut improved = false;
        for u1 in 0..n_obs {
            for u2 in (u1 + 1)..n_obs {
                if map[u1] == map[u2] {
                    continue;
                }
                map.swap(u1, u2);
                let c = evaluate_alignment_cost(obs, pred, map, w);
                if c < best_cost - 1e-12 {
                    best_cost = c;
                    improved = true;
                } else {
                    map.swap(u1, u2);
                }
            }
        }
        let mut used_p = vec![false; n_pred];
        for &opt in map.iter() {
            if let Some(pu) = opt {
                used_p[pu] = true;
            }
        }
        for u in 0..n_obs {
            let old = map[u];
            if let Some(pu) = old {
                map[u] = None;
                let c = evaluate_alignment_cost(obs, pred, map, w);
                if c < best_cost - 1e-12 {
                    best_cost = c;
                    used_p[pu] = false;
                    improved = true;
                    continue;
                } else {
                    map[u] = old;
                }
            }
            for pu in 0..n_pred {
                if used_p[pu] {
                    continue;
                }
                map[u] = Some(pu);
                let c = evaluate_alignment_cost(obs, pred, map, w);
                if c < best_cost - 1e-12 {
                    best_cost = c;
                    if let Some(old_pu) = old {
                        used_p[old_pu] = false;
                    }
                    used_p[pu] = true;
                    improved = true;
                    break;
                } else {
                    map[u] = old;
                }
            }
        }
        if !improved || best_cost == 0.0 {
            break;
        }
    }
    best_cost
}