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
pub enum NodeOrigin {
    Seed,
    RuleConc { rule_node: NodeId },
    RuleVar { rule_node: NodeId, var_class: usize },
}
impl NodeOrigin {
    #[inline]
    pub fn is_from_rule(self) -> bool {
        !matches!(self, NodeOrigin::Seed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeOrigin {
    Seed,
    RuleConc { rule_node: NodeId },
    RuleVar {
        rule_node: NodeId,
        var_a: usize,
        var_b: Option<usize>,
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
    pub node_origins: Vec<NodeOrigin>,
    pub edge_origins: BTreeMap<ObsEdge, EdgeOrigin>,
    pub rule_applications: BTreeMap<NodeId, usize>,
    pub var_distinct_bindings: BTreeMap<(NodeId, usize), usize>,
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

    pub fn concrete_symbols(&self) -> BTreeSet<SymbolId> {
        let mut syms: BTreeSet<SymbolId> = self.seed.nodes.iter().copied().collect();
        for rule in &self.rules {
            for atom in rule.lhs.atoms.iter().chain(rule.rhs.atoms.iter()) {
                if let PatternAtom::Conc(c) = *atom {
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
        self.execute_with_seed(self.seed.clone(), cfg)
    }

    pub fn execute_with_seed(&self, seed: ObservationGraph, cfg: ProjectorConfig) -> ProjectionOutcome {
        let mut host = seed;
        let mut node_origins = vec![NodeOrigin::Seed; host.node_count()];
        let mut edge_origins: BTreeMap<ObsEdge, EdgeOrigin> = host
            .edges
            .iter()
            .map(|&e| (e, EdgeOrigin::Seed))
            .collect();
        let mut rule_applications: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut var_bindings_seen: BTreeMap<(NodeId, usize), BTreeSet<SymbolId>> = BTreeMap::new();

        let finalize_vars = |seen: BTreeMap<(NodeId, usize), BTreeSet<SymbolId>>| -> BTreeMap<(NodeId, usize), usize> {
            seen.into_iter().map(|(k, s)| (k, s.len())).collect()
        };

        if host.node_count() > cfg.max_nodes {
            return ProjectionOutcome {
                predicted: host,
                node_origins,
                edge_origins,
                rule_applications,
                var_distinct_bindings: finalize_vars(var_bindings_seen),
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
                if let Some((mapping, bindings)) = find_first_match(&host, &rule.lhs) {
                    let projected_size =
                        host.node_count() - rule.lhs.atoms.len() + rule.rhs.atoms.len();
                    if projected_size > cfg.max_nodes {
                        return ProjectionOutcome {
                            predicted: host,
                            node_origins,
                            edge_origins,
                            rule_applications,
                            var_distinct_bindings: finalize_vars(var_bindings_seen),
                            steps_executed: steps,
                            skipped_rules: self.skipped_rules,
                            termination: TerminationReason::MaxNodesReached,
                        };
                    }
                    let (next_host, next_node_origins, next_edge_origins) = apply_rewrite(
                        &host,
                        &node_origins,
                        &edge_origins,
                        rule,
                        &mapping,
                        &bindings,
                    );
                    if next_host.edge_count() > cfg.max_edges {
                        return ProjectionOutcome {
                            predicted: host,
                            node_origins,
                            edge_origins,
                            rule_applications,
                            var_distinct_bindings: finalize_vars(var_bindings_seen),
                            steps_executed: steps,
                            skipped_rules: self.skipped_rules,
                            termination: TerminationReason::MaxEdgesReached,
                        };
                    }
                    host = next_host;
                    node_origins = next_node_origins;
                    edge_origins = next_edge_origins;
                    *rule_applications.entry(rule.rule_node).or_insert(0) += 1;
                    for (&cid, &sym) in &bindings {
                        var_bindings_seen
                            .entry((rule.rule_node, cid))
                            .or_default()
                            .insert(sym);
                    }
                    steps += 1;
                    applied = true;
                    if cfg.stop_on_cycle && !visited.insert(host.clone()) {
                        return ProjectionOutcome {
                            predicted: host,
                            node_origins,
                            edge_origins,
                            rule_applications,
                            var_distinct_bindings: finalize_vars(var_bindings_seen),
                            steps_executed: steps,
                            skipped_rules: self.skipped_rules,
                            termination: TerminationReason::CycleDetected,
                        };
                    }
                    break;
                }
            }
            if !applied {
                return ProjectionOutcome {
                    predicted: host,
                    node_origins,
                    edge_origins,
                    rule_applications,
                    var_distinct_bindings: finalize_vars(var_bindings_seen),
                    steps_executed: steps,
                    skipped_rules: self.skipped_rules,
                    termination: TerminationReason::NormalForm,
                };
            }
        }
        ProjectionOutcome {
            predicted: host,
            node_origins,
            edge_origins,
            rule_applications,
            var_distinct_bindings: finalize_vars(var_bindings_seen),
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

fn apply_rewrite(
    host: &ObservationGraph,
    node_origins: &[NodeOrigin],
    edge_origins: &BTreeMap<ObsEdge, EdgeOrigin>,
    rule: &CompiledRule,
    mapping: &[NodeId],
    bindings: &BTreeMap<usize, SymbolId>,
) -> (ObservationGraph, Vec<NodeOrigin>, BTreeMap<ObsEdge, EdgeOrigin>) {
    let n = host.node_count();
    let mut host_to_lhs: Vec<Option<usize>> = vec![None; n];
    for (lhs_idx, &h_node) in mapping.iter().enumerate() {
        host_to_lhs[h_node] = Some(lhs_idx);
    }
    let cap = n - mapping.len() + rule.rhs.atoms.len();
    let mut new_nodes: Vec<SymbolId> = Vec::with_capacity(cap);
    let mut new_node_origins: Vec<NodeOrigin> = Vec::with_capacity(cap);
    let mut old_to_new: Vec<Option<NodeId>> = vec![None; n];
    for (h_node, &sym) in host.nodes.iter().enumerate() {
        if host_to_lhs[h_node].is_none() {
            old_to_new[h_node] = Some(new_nodes.len());
            new_nodes.push(sym);
            new_node_origins.push(node_origins[h_node]);
        }
    }
    let rhs_offset = new_nodes.len();
    for atom in &rule.rhs.atoms {
        match *atom {
            PatternAtom::Conc(c) => {
                new_nodes.push(c);
                new_node_origins.push(NodeOrigin::RuleConc {
                    rule_node: rule.rule_node,
                });
            }
            PatternAtom::Var(cid) => {
                new_nodes.push(bindings[&cid]);
                new_node_origins.push(NodeOrigin::RuleVar {
                    rule_node: rule.rule_node,
                    var_class: cid,
                });
            }
        }
    }
    let mut new_edges: BTreeSet<ObsEdge> = BTreeSet::new();
    let mut new_edge_origins: BTreeMap<ObsEdge, EdgeOrigin> = BTreeMap::new();
    for e in &rule.rhs.edges {
        let ne = ObsEdge::new(rhs_offset + e.src, rhs_offset + e.dst, e.rel);
        let origin = match (rule.rhs.atoms[e.src], rule.rhs.atoms[e.dst]) {
            (PatternAtom::Var(a), PatternAtom::Var(b)) => EdgeOrigin::RuleVar {
                rule_node: rule.rule_node,
                var_a: a,
                var_b: Some(b),
            },
            (PatternAtom::Var(a), _) | (_, PatternAtom::Var(a)) => EdgeOrigin::RuleVar {
                rule_node: rule.rule_node,
                var_a: a,
                var_b: None,
            },
            (PatternAtom::Conc(_), PatternAtom::Conc(_)) => EdgeOrigin::RuleConc {
                rule_node: rule.rule_node,
            },
        };
        new_edges.insert(ne);
        new_edge_origins.insert(ne, origin);
    }
    let lhs_entry_set: BTreeSet<usize> = rule.lhs.entries.iter().copied().collect();
    let lhs_exit_set: BTreeSet<usize> = rule.lhs.exits.iter().copied().collect();
    for &e in &host.edges {
        let prev_origin = edge_origins.get(&e).copied().unwrap_or(EdgeOrigin::Seed);
        match (host_to_lhs[e.src], host_to_lhs[e.dst]) {
            (None, None) => {
                let ns = old_to_new[e.src].unwrap();
                let nd = old_to_new[e.dst].unwrap();
                let ne = ObsEdge::new(ns, nd, e.rel);
                new_edges.insert(ne);
                new_edge_origins.entry(ne).or_insert(prev_origin);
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
                    new_edge_origins.entry(ne).or_insert(prev_origin);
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
                    new_edge_origins.entry(ne).or_insert(prev_origin);
                }
            }
        }
    }
    (
        ObservationGraph {
            nodes: new_nodes,
            edges: new_edges,
        },
        new_node_origins,
        new_edge_origins,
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
    pub non_normal_termination: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualGraph {
    pub aligned_nodes: Vec<AlignedNode>,
    pub missing_nodes: Vec<(NodeId, SymbolId)>,
    pub excess_nodes: Vec<(NodeId, SymbolId)>,
    pub edges: Vec<ResidualEdge>,
    pub summary: ResidualSummary,
    pub norm: f64,
    pub generative_score: f64,
    pub active_purity: f64,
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
pub fn empty_residual_norm(obs: &ObservationGraph, w: ResidualWeights) -> f64 {
    (obs.node_count() as f64) * w.missing_node + (obs.edge_count() as f64) * w.missing_edge
}

pub fn compute_generative_score(
    h: &HypothesisGraph,
    obs: &ObservationGraph,
    outcome: &ProjectionOutcome,
    residual: &ResidualGraph,
    w: ResidualWeights,
) -> f64 {
    let r0 = empty_residual_norm(obs, w);
    if r0 <= 1e-12 || outcome.steps_executed == 0 {
        return 0.0;
    }
    let seed_nodes = (1..h.node_count())
        .filter(|&v| h.membership(v) == Some(Block::Seed))
        .count();
    let seed_edges = h
        .edges()
        .iter()
        .filter(|e| {
            matches!(e.kind, EdgeKind::Struct(_))
                && h.membership(e.src) == Some(Block::Seed)
                && h.membership(e.dst) == Some(Block::Seed)
        })
        .count();
    let seed_w = (seed_nodes as f64) * w.missing_node + (seed_edges as f64) * w.missing_edge;
    if seed_w <= 1e-12 {
        return 0.0;
    }
    let omega_s = (r0 / seed_w).min(1.0);

    let conc_credit = |rule_node: NodeId| -> f64 {
        let c = outcome.rule_applications.get(&rule_node).copied().unwrap_or(0);
        if c <= 1 {
            0.0
        } else {
            1.0 - 1.0 / (c as f64)
        }
    };
    let var_credit = |rule_node: NodeId, var_a: usize, var_b: Option<usize>| -> f64 {
        let c = outcome.rule_applications.get(&rule_node).copied().unwrap_or(0);
        if c == 0 {
            return 0.0;
        }
        let ua = outcome
            .var_distinct_bindings
            .get(&(rule_node, var_a))
            .copied()
            .unwrap_or(0);
        let ub = var_b.map_or(0, |b| {
            outcome
                .var_distinct_bindings
                .get(&(rule_node, b))
                .copied()
                .unwrap_or(0)
        });
        if c >= 2 || ua >= 2 || ub >= 2 {
            1.0
        } else {
            0.5
        }
    };

    let mut gen_sum = 0.0;
    for al in &residual.aligned_nodes {
        if matches!(al.status, NodeAlignmentStatus::Matched(_)) {
            let credit = match outcome.node_origins.get(al.pred_node).copied() {
                Some(NodeOrigin::RuleConc { rule_node }) => conc_credit(rule_node),
                Some(NodeOrigin::RuleVar {
                    rule_node,
                    var_class,
                }) => var_credit(rule_node, var_class, None),
                Some(NodeOrigin::Seed) | None => 0.0,
            };
            gen_sum += w.missing_node * credit;
        }
    }
    for re in &residual.edges {
        if let ResidualEdgeKind::Matched(rel) = re.kind {
            if let Some((pu, pv)) = re.pred_endpoints {
                let credit = match outcome.edge_origins.get(&ObsEdge::new(pu, pv, rel)).copied() {
                    Some(EdgeOrigin::RuleConc { rule_node }) => conc_credit(rule_node),
                    Some(EdgeOrigin::RuleVar {
                        rule_node,
                        var_a,
                        var_b,
                    }) => var_credit(rule_node, var_a, var_b),
                    Some(EdgeOrigin::Seed) | None => 0.0,
                };
                gen_sum += w.missing_edge * credit;
            }
        }
    }
    (omega_s * (gen_sum / r0)).clamp(0.0, 1.0)
}

pub fn compute_active_purity(h: &HypothesisGraph, outcome: &ProjectionOutcome) -> f64 {
    let n = h.node_count();
    let mut node_active = vec![false; n];
    node_active[0] = true;
    let mut total = 0usize;
    let mut active = 0usize;
    for v in 1..n {
        total += 1;
        let is_act = match h.nodes()[v] {
            NodeKind::Rule => outcome.rule_applications.get(&v).copied().unwrap_or(0) > 0,
            NodeKind::Conc(_) | NodeKind::Var => match h.membership(v) {
                Some(Block::Seed) => true,
                Some(Block::RuleLhs(r) | Block::RuleRhs(r)) => {
                    outcome.rule_applications.get(&r).copied().unwrap_or(0) > 0
                }
                None => false,
            },
            NodeKind::Seed => true,
        };
        node_active[v] = is_act;
        if is_act {
            active += 1;
        }
    }
    for &e in h.edges() {
        total += 1;
        if node_active[e.src] && node_active[e.dst] {
            active += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        (active as f64) / (total as f64)
    }
}

pub fn compute_residual(
    obs: &ObservationGraph,
    pred: &ObservationGraph,
    weights: ResidualWeights,
) -> ResidualGraph {
    let mapping = align_graphs(obs, pred, weights);
    build_residual_from_mapping(obs, pred, &mapping, weights)
}

pub fn execute_and_residual(
    h: &HypothesisGraph,
    compiled: &CompiledPtgrs,
    obs: &ObservationGraph,
    proj_cfg: ProjectorConfig,
    weights: ResidualWeights,
) -> (ProjectionOutcome, ResidualGraph) {
    let outcome = compiled.execute(proj_cfg);
    let mut residual = compute_residual(obs, &outcome.predicted, weights);
    residual.summary.exec_steps = outcome.steps_executed;
    residual.summary.rule_generated_nodes = outcome
        .node_origins
        .iter()
        .filter(|o| o.is_from_rule())
        .count();
    residual.summary.predicted_nodes = outcome.predicted.node_count();
    residual.summary.non_normal_termination = outcome.termination != TerminationReason::NormalForm;
    residual.summary.exec_warning =
        outcome.skipped_rules > 0 || residual.summary.non_normal_termination;
    residual.generative_score = compute_generative_score(h, obs, &outcome, &residual, weights);
    residual.active_purity = compute_active_purity(h, &outcome);
    (outcome, residual)
}

pub fn project_and_residual(
    h: &HypothesisGraph,
    obs: &ObservationGraph,
    proj_cfg: ProjectorConfig,
    weights: ResidualWeights,
) -> (ProjectionOutcome, ResidualGraph) {
    let compiled = CompiledPtgrs::compile(h);
    execute_and_residual(h, &compiled, obs, proj_cfg, weights)
}
