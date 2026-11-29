//! Phisharp V1 — Représentation DAG des hypothèses causales PTGRS à actions atomiques attachées.
//!
//! Bijection exacte P_F / P_B sans aucun nœud orphelin :
//!   - AddRule                      <-> DelNode(rule isolé, degré 0)
//!   - AddToSeed(c)                 <-> DelNode(Conc feuille dans SEED + son arête InSeed)
//!   - AddToLhs { rule, symbol }    <-> DelNode(Conc feuille dans LHS  + son arête InLhs)
//!   - AddToRhs { rule, symbol }    <-> DelNode(Conc feuille dans RHS  + son arête InRhs)
//!   - Connect(Struct(r) | SameAs)  <-> DelEdge(Struct(r) | SameAs)
//!   - Abstract(v)                  <-> UnAbstract { node: v, symbol: c }
//!   - Stop                         <-> UnStop

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub type NodeId = usize;
pub type SymbolId = u8;
pub type RelId = u8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeKind {
    Seed,
    Rule,
    Conc(SymbolId),
    Var,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeKind {
    InSeed,
    InLhs,
    InRhs,
    Struct(RelId),
    SameAs,
}

impl EdgeKind {
    #[inline]
    pub fn is_membership(self) -> bool {
        matches!(self, EdgeKind::InSeed | EdgeKind::InLhs | EdgeKind::InRhs)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Edge {
    pub src: NodeId,
    pub dst: NodeId,
    pub kind: EdgeKind,
}

impl Edge {
    #[inline]
    pub const fn new(src: NodeId, dst: NodeId, kind: EdgeKind) -> Self {
        Self { src, dst, kind }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Block {
    Seed,
    RuleLhs(NodeId),
    RuleRhs(NodeId),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphConfig {
    pub alphabet: Vec<SymbolId>,
    pub num_struct_rels: u8,
    pub max_nodes: usize,
    pub max_rules: usize,
    pub max_edges: usize,
}

impl GraphConfig {
    pub fn new(
        mut alphabet: Vec<SymbolId>,
        num_struct_rels: u8,
        max_nodes: usize,
        max_rules: usize,
        max_edges: usize,
    ) -> Result<Self, &'static str> {
        alphabet.sort_unstable();
        alphabet.dedup();
        if alphabet.is_empty() {
            return Err("L'alphabet ne peut pas être vide");
        }
        if num_struct_rels == 0 {
            return Err("num_struct_rels doit être >= 1");
        }
        if max_nodes < 2 {
            return Err("max_nodes doit être >= 2");
        }
        Ok(Self {
            alphabet,
            num_struct_rels,
            max_nodes,
            max_rules,
            max_edges,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ForwardAction {
    /// Ajoute un nouveau hub RULE vide.
    AddRule,
    /// Ajoute un nœud concret directement attaché au germe SEED (0 --InSeed--> v).
    AddToSeed(SymbolId),
    /// Ajoute un nœud concret directement attaché au LHS de `rule`.
    AddToLhs { rule: NodeId, symbol: SymbolId },
    /// Ajoute un nœud concret directement attaché au RHS de `rule`.
    AddToRhs { rule: NodeId, symbol: SymbolId },
    /// Ajoute une arête Struct(r) ou SameAs (jamais d'arête d'appartenance).
    Connect(Edge),
    /// Abstrait un nœud concret appartenant à une règle (LHS ou RHS) en VAR.
    Abstract(NodeId),
    /// Termine la trajectoire de construction.
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackwardAction {
    /// Supprime un hub RULE isolé (degré 0) ou une feuille CONC (et son arête d'appartenance).
    DelNode(NodeId),
    /// Supprime une arête Struct(r) ou SameAs.
    DelEdge(Edge),
    /// Concrétise un nœud VAR sans arête SameAs vers un symbole de l'alphabet.
    UnAbstract { node: NodeId, symbol: SymbolId },
    /// Annule STOP.
    UnStop,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardMask {
    /// [0: Création de nœuds attachés, 1: Connect(Struct/SameAs), 2: Abstract, 3: Stop]
    pub family_mask: [bool; 4],
    pub allow_add_rule: bool,
    /// Aligné sur `cfg.alphabet`.
    pub allow_add_to_seed: Vec<bool>,
    /// Paires légales `(rule_node, sym_idx)` pour `AddToLhs`, triées canoniquement.
    pub add_to_lhs: Vec<(NodeId, usize)>,
    /// Paires légales `(rule_node, sym_idx)` pour `AddToRhs`, triées canoniquement.
    pub add_to_rhs: Vec<(NodeId, usize)>,
    /// Arêtes légales `Struct(rel)` et `SameAs` uniquement, triées canoniquement.
    pub connect_edges: Vec<Edge>,
    /// Aligné sur `0..node_count()`.
    pub abstract_nodes: Vec<bool>,
    pub allow_stop: bool,
}

impl ForwardMask {
    pub fn recompute_family_mask(&mut self) {
        self.family_mask = [
            self.allow_add_rule
                || self.allow_add_to_seed.iter().any(|&b| b)
                || !self.add_to_lhs.is_empty()
                || !self.add_to_rhs.is_empty(),
            !self.connect_edges.is_empty(),
            self.abstract_nodes.iter().any(|&b| b),
            self.allow_stop,
        ];
    }

    /// Convertit le masque en liste ordonnée d'actions alignée 1-à-1 avec la tête P_F.
    pub fn to_actions(&self, alphabet: &[SymbolId]) -> Vec<ForwardAction> {
        let mut out = Vec::new();
        if self.family_mask[0] {
            if self.allow_add_rule {
                out.push(ForwardAction::AddRule);
            }
            for (idx, &ok) in self.allow_add_to_seed.iter().enumerate() {
                if ok {
                    out.push(ForwardAction::AddToSeed(alphabet[idx]));
                }
            }
            for &(rule, sym_idx) in &self.add_to_lhs {
                out.push(ForwardAction::AddToLhs {
                    rule,
                    symbol: alphabet[sym_idx],
                });
            }
            for &(rule, sym_idx) in &self.add_to_rhs {
                out.push(ForwardAction::AddToRhs {
                    rule,
                    symbol: alphabet[sym_idx],
                });
            }
        }
        if self.family_mask[1] {
            for &e in &self.connect_edges {
                out.push(ForwardAction::Connect(e));
            }
        }
        if self.family_mask[2] {
            for (v, &ok) in self.abstract_nodes.iter().enumerate() {
                if ok {
                    out.push(ForwardAction::Abstract(v));
                }
            }
        }
        if self.family_mask[3] && self.allow_stop {
            out.push(ForwardAction::Stop);
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackwardMask {
    /// [0: DelNode, 1: DelEdge, 2: UnAbstract, 3: UnStop]
    pub family_mask: [bool; 4],
    /// Aligné sur `0..node_count()`.
    pub del_nodes: Vec<bool>,
    /// Aligné sur `state.edges()`.
    pub del_edges: Vec<bool>,
    /// Aligné sur `0..node_count()`.
    pub un_abstract_nodes: Vec<bool>,
    pub allow_un_stop: bool,
}

impl BackwardMask {
    pub fn to_actions(&self, edges: &[Edge], alphabet: &[SymbolId]) -> Vec<BackwardAction> {
        let mut out = Vec::new();
        if self.family_mask[0] {
            for (v, &ok) in self.del_nodes.iter().enumerate() {
                if ok {
                    out.push(BackwardAction::DelNode(v));
                }
            }
        }
        if self.family_mask[1] {
            for (&e, &ok) in edges.iter().zip(self.del_edges.iter()) {
                if ok {
                    out.push(BackwardAction::DelEdge(e));
                }
            }
        }
        if self.family_mask[2] {
            for (v, &ok) in self.un_abstract_nodes.iter().enumerate() {
                if ok {
                    for &sym in alphabet {
                        out.push(BackwardAction::UnAbstract {
                            node: v,
                            symbol: sym,
                        });
                    }
                }
            }
        }
        if self.family_mask[3] && self.allow_un_stop {
            out.push(BackwardAction::UnStop);
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalKey {
    pub stopped: bool,
    pub nodes: Vec<NodeKind>,
    pub edges: Vec<Edge>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    AlreadyStopped,
    NotStopped,
    NodeLimitReached,
    RuleLimitReached,
    EdgeLimitReached,
    InvalidNode(NodeId),
    InvalidSymbol(SymbolId),
    InvalidRelation(RelId),
    IllegalAction(&'static str),
    InvariantViolation(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::AlreadyStopped => write!(f, "Le graphe est déjà stoppé"),
            GraphError::NotStopped => write!(f, "Le graphe n'est pas stoppé"),
            GraphError::NodeLimitReached => write!(f, "Limite max_nodes atteinte"),
            GraphError::RuleLimitReached => write!(f, "Limite max_rules atteinte"),
            GraphError::EdgeLimitReached => write!(f, "Limite max_edges atteinte"),
            GraphError::InvalidNode(v) => write!(f, "Nœud invalide : {v}"),
            GraphError::InvalidSymbol(s) => write!(f, "Symbole hors alphabet : 0x{s:02X}"),
            GraphError::InvalidRelation(r) => write!(f, "Relation hors borne : {r}"),
            GraphError::IllegalAction(msg) => write!(f, "Action illégale : {msg}"),
            GraphError::InvariantViolation(msg) => write!(f, "Invariant DAG violé : {msg}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HypothesisGraph {
    cfg: GraphConfig,
    nodes: Vec<NodeKind>,
    edges: Vec<Edge>,
    stopped: bool,
}

impl HypothesisGraph {
    pub fn new(cfg: GraphConfig) -> Self {
        Self {
            cfg,
            nodes: vec![NodeKind::Seed],
            edges: Vec::new(),
            stopped: false,
        }
    }

    #[inline]
    pub fn config(&self) -> &GraphConfig {
        &self.cfg
    }

    #[inline]
    pub fn nodes(&self) -> &[NodeKind] {
        &self.nodes
    }

    #[inline]
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn rule_count(&self) -> usize {
        self.nodes.iter().filter(|&&k| k == NodeKind::Rule).count()
    }

    #[inline]
    pub fn var_count(&self) -> usize {
        self.nodes.iter().filter(|&&k| k == NodeKind::Var).count()
    }

    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    #[inline]
    pub fn is_initial(&self) -> bool {
        self.nodes.len() == 1 && self.edges.is_empty() && !self.stopped
    }

    /// Potentiel strictement gradué (+1 par action P_F, -1 par action P_B).
    #[inline]
    pub fn potential(&self) -> usize {
        let non_mem_edges = self
            .edges
            .iter()
            .filter(|e| !e.kind.is_membership())
            .count();
        self.nodes.len() + non_mem_edges + self.var_count() + usize::from(self.stopped)
    }

    #[inline]
    pub fn total_degree(&self, node: NodeId) -> usize {
        self.edges
            .iter()
            .filter(|e| e.src == node || e.dst == node)
            .count()
    }

    #[inline]
    fn non_membership_degree(&self, node: NodeId) -> usize {
        self.edges
            .iter()
            .filter(|e| !e.kind.is_membership() && (e.src == node || e.dst == node))
            .count()
    }

    #[inline]
    fn has_same_as_edge(&self, node: NodeId) -> bool {
        self.edges
            .iter()
            .any(|e| e.kind == EdgeKind::SameAs && (e.src == node || e.dst == node))
    }

    pub fn membership(&self, node: NodeId) -> Option<Block> {
        for &e in &self.edges {
            if e.dst == node {
                match e.kind {
                    EdgeKind::InSeed => return Some(Block::Seed),
                    EdgeKind::InLhs => return Some(Block::RuleLhs(e.src)),
                    EdgeKind::InRhs => return Some(Block::RuleRhs(e.src)),
                    EdgeKind::Struct(_) | EdgeKind::SameAs => {}
                }
            }
        }
        None
    }

    pub fn owner_rule(&self, node: NodeId) -> Option<NodeId> {
        match self.membership(node) {
            Some(Block::RuleLhs(r) | Block::RuleRhs(r)) => Some(r),
            _ => None,
        }
    }

    pub fn check_invariants(&self) -> Result<(), GraphError> {
        if self.nodes.is_empty() || self.nodes[0] != NodeKind::Seed {
            return Err(GraphError::InvariantViolation(
                "Le nœud 0 doit être NodeKind::Seed".into(),
            ));
        }
        if self.nodes.len() > self.cfg.max_nodes {
            return Err(GraphError::InvariantViolation("max_nodes dépassé".into()));
        }
        if self.rule_count() > self.cfg.max_rules {
            return Err(GraphError::InvariantViolation("max_rules dépassé".into()));
        }
        if self.edges.len() > self.cfg.max_edges {
            return Err(GraphError::InvariantViolation("max_edges dépassé".into()));
        }

        let mut mem_count = vec![0usize; self.nodes.len()];
        for (idx, &e) in self.edges.iter().enumerate() {
            if idx > 0 && self.edges[idx - 1] >= e {
                return Err(GraphError::InvariantViolation(
                    "Arêtes non strictement triées/uniques".into(),
                ));
            }
            if e.src >= self.nodes.len() || e.dst >= self.nodes.len() {
                return Err(GraphError::InvariantViolation("Arête hors bornes".into()));
            }
            match e.kind {
                EdgeKind::InSeed => {
                    if e.src != 0 || !matches!(self.nodes[e.dst], NodeKind::Conc(_)) {
                        return Err(GraphError::InvariantViolation(
                            "InSeed doit relier Seed(0) à un Conc".into(),
                        ));
                    }
                    mem_count[e.dst] += 1;
                }
                EdgeKind::InLhs | EdgeKind::InRhs => {
                    if self.nodes[e.src] != NodeKind::Rule
                        || !matches!(self.nodes[e.dst], NodeKind::Conc(_) | NodeKind::Var)
                    {
                        return Err(GraphError::InvariantViolation(
                            "InLhs/InRhs doit relier Rule à Conc/Var".into(),
                        ));
                    }
                    mem_count[e.dst] += 1;
                }
                EdgeKind::Struct(r) => {
                    if r >= self.cfg.num_struct_rels || e.src == e.dst {
                        return Err(GraphError::InvariantViolation(
                            "Struct invalide ou boucle réflexive".into(),
                        ));
                    }
                    let bu = self.membership(e.src);
                    let bv = self.membership(e.dst);
                    if bu.is_none() || bu != bv {
                        return Err(GraphError::InvariantViolation(
                            "Struct doit relier deux nœuds d'un même bloc".into(),
                        ));
                    }
                }
                EdgeKind::SameAs => {
                    if e.src >= e.dst
                        || self.nodes[e.src] != NodeKind::Var
                        || self.nodes[e.dst] != NodeKind::Var
                    {
                        return Err(GraphError::InvariantViolation(
                            "SameAs doit relier deux Var avec src < dst".into(),
                        ));
                    }
                    let ru = self.owner_rule(e.src);
                    let rv = self.owner_rule(e.dst);
                    if ru.is_none() || ru != rv {
                        return Err(GraphError::InvariantViolation(
                            "SameAs doit rester interne à une même règle".into(),
                        ));
                    }
                }
            }
        }

        for (v, &kind) in self.nodes.iter().enumerate() {
            match kind {
                NodeKind::Seed => {
                    if v != 0 || mem_count[v] != 0 {
                        return Err(GraphError::InvariantViolation(
                            "Seed unique en 0 sans appartenance entrante".into(),
                        ));
                    }
                }
                NodeKind::Rule => {
                    if mem_count[v] != 0 {
                        return Err(GraphError::InvariantViolation(
                            "Un hub Rule ne peut pas avoir d'appartenance entrante".into(),
                        ));
                    }
                }
                NodeKind::Conc(sym) => {
                    if !self.cfg.alphabet.contains(&sym) {
                        return Err(GraphError::InvariantViolation(
                            "Symbole Conc hors alphabet".into(),
                        ));
                    }
                    if mem_count[v] != 1 {
                        return Err(GraphError::InvariantViolation(format!(
                            "Nœud Conc {v} doit avoir exactement 1 arête d'appartenance (trouvé {})",
                            mem_count[v]
                        )));
                    }
                }
                NodeKind::Var => {
                    if mem_count[v] != 1 || self.owner_rule(v).is_none() {
                        return Err(GraphError::InvariantViolation(format!(
                            "Nœud Var {v} doit appartenir exactement à une règle"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn forward_mask(&self) -> ForwardMask {
        let n = self.nodes.len();
        let n_sym = self.cfg.alphabet.len();
        if self.stopped {
            return ForwardMask {
                family_mask: [false; 4],
                allow_add_rule: false,
                allow_add_to_seed: vec![false; n_sym],
                add_to_lhs: Vec::new(),
                add_to_rhs: Vec::new(),
                connect_edges: Vec::new(),
                abstract_nodes: vec![false; n],
                allow_stop: false,
            };
        }

        let can_add_node = n < self.cfg.max_nodes;
        let can_add_edge = self.edges.len() < self.cfg.max_edges;
        let can_add_attached = can_add_node && can_add_edge;

        let allow_add_rule = can_add_node && self.rule_count() < self.cfg.max_rules;
        let allow_add_to_seed = vec![can_add_attached; n_sym];

        let mut add_to_lhs = Vec::new();
        let mut add_to_rhs = Vec::new();
        if can_add_attached {
            for (v, &k) in self.nodes.iter().enumerate() {
                if k == NodeKind::Rule {
                    for s_idx in 0..n_sym {
                        add_to_lhs.push((v, s_idx));
                        add_to_rhs.push((v, s_idx));
                    }
                }
            }
        }

        let mut connect_edges = Vec::new();
        if can_add_edge {
            let memberships: Vec<Option<Block>> = (0..n).map(|v| self.membership(v)).collect();
            let owners: Vec<Option<NodeId>> = (0..n).map(|v| self.owner_rule(v)).collect();
            let existing: BTreeSet<Edge> = self.edges.iter().copied().collect();

            for u in 1..n {
                let Some(bu) = memberships[u] else { continue };
                for v in 1..n {
                    if u == v || memberships[v] != Some(bu) {
                        continue;
                    }
                    for rel in 0..self.cfg.num_struct_rels {
                        let e = Edge::new(u, v, EdgeKind::Struct(rel));
                        if !existing.contains(&e) {
                            connect_edges.push(e);
                        }
                    }
                }
            }

            for u in 1..n {
                if self.nodes[u] != NodeKind::Var {
                    continue;
                }
                let Some(ru) = owners[u] else { continue };
                for v in (u + 1)..n {
                    if self.nodes[v] == NodeKind::Var && owners[v] == Some(ru) {
                        let e = Edge::new(u, v, EdgeKind::SameAs);
                        if !existing.contains(&e) {
                            connect_edges.push(e);
                        }
                    }
                }
            }
            connect_edges.sort_unstable();
        }

        let mut abstract_nodes = vec![false; n];
        for v in 1..n {
            if matches!(self.nodes[v], NodeKind::Conc(_)) && self.owner_rule(v).is_some() {
                abstract_nodes[v] = true;
            }
        }

        let allow_stop = !self.is_initial();

        let mut mask = ForwardMask {
            family_mask: [false; 4],
            allow_add_rule,
            allow_add_to_seed,
            add_to_lhs,
            add_to_rhs,
            connect_edges,
            abstract_nodes,
            allow_stop,
        };
        mask.recompute_family_mask();
        mask
    }

    pub fn legal_forward_actions(&self) -> Vec<ForwardAction> {
        self.forward_mask().to_actions(&self.cfg.alphabet)
    }

    pub fn apply_forward(&self, action: &ForwardAction) -> Result<Self, GraphError> {
        if self.stopped {
            return Err(GraphError::AlreadyStopped);
        }
        let mut next = self.clone();

        match *action {
            ForwardAction::AddRule => {
                if next.nodes.len() >= next.cfg.max_nodes {
                    return Err(GraphError::NodeLimitReached);
                }
                if next.rule_count() >= next.cfg.max_rules {
                    return Err(GraphError::RuleLimitReached);
                }
                next.nodes.push(NodeKind::Rule);
            }
            ForwardAction::AddToSeed(sym) => {
                if next.nodes.len() >= next.cfg.max_nodes {
                    return Err(GraphError::NodeLimitReached);
                }
                if next.edges.len() >= next.cfg.max_edges {
                    return Err(GraphError::EdgeLimitReached);
                }
                if !next.cfg.alphabet.contains(&sym) {
                    return Err(GraphError::InvalidSymbol(sym));
                }
                let id = next.nodes.len();
                next.nodes.push(NodeKind::Conc(sym));
                next.edges.push(Edge::new(0, id, EdgeKind::InSeed));
                next.edges.sort_unstable();
            }
            ForwardAction::AddToLhs { rule, symbol } => {
                if next.nodes.len() >= next.cfg.max_nodes {
                    return Err(GraphError::NodeLimitReached);
                }
                if next.edges.len() >= next.cfg.max_edges {
                    return Err(GraphError::EdgeLimitReached);
                }
                if rule >= next.nodes.len() || next.nodes[rule] != NodeKind::Rule {
                    return Err(GraphError::InvalidNode(rule));
                }
                if !next.cfg.alphabet.contains(&symbol) {
                    return Err(GraphError::InvalidSymbol(symbol));
                }
                let id = next.nodes.len();
                next.nodes.push(NodeKind::Conc(symbol));
                next.edges.push(Edge::new(rule, id, EdgeKind::InLhs));
                next.edges.sort_unstable();
            }
            ForwardAction::AddToRhs { rule, symbol } => {
                if next.nodes.len() >= next.cfg.max_nodes {
                    return Err(GraphError::NodeLimitReached);
                }
                if next.edges.len() >= next.cfg.max_edges {
                    return Err(GraphError::EdgeLimitReached);
                }
                if rule >= next.nodes.len() || next.nodes[rule] != NodeKind::Rule {
                    return Err(GraphError::InvalidNode(rule));
                }
                if !next.cfg.alphabet.contains(&symbol) {
                    return Err(GraphError::InvalidSymbol(symbol));
                }
                let id = next.nodes.len();
                next.nodes.push(NodeKind::Conc(symbol));
                next.edges.push(Edge::new(rule, id, EdgeKind::InRhs));
                next.edges.sort_unstable();
            }
            ForwardAction::Connect(edge) => {
                if next.edges.len() >= next.cfg.max_edges {
                    return Err(GraphError::EdgeLimitReached);
                }
                if edge.src >= next.nodes.len() {
                    return Err(GraphError::InvalidNode(edge.src));
                }
                if edge.dst >= next.nodes.len() {
                    return Err(GraphError::InvalidNode(edge.dst));
                }
                if next.edges.binary_search(&edge).is_ok() {
                    return Err(GraphError::IllegalAction("Arête déjà présente"));
                }
                match edge.kind {
                    EdgeKind::Struct(rel) => {
                        if rel >= next.cfg.num_struct_rels {
                            return Err(GraphError::InvalidRelation(rel));
                        }
                        if edge.src == edge.dst {
                            return Err(GraphError::IllegalAction("Boucle réflexive interdite"));
                        }
                        let bu = next.membership(edge.src);
                        let bv = next.membership(edge.dst);
                        if bu.is_none() || bu != bv {
                            return Err(GraphError::IllegalAction(
                                "Struct doit rester dans un même bloc",
                            ));
                        }
                    }
                    EdgeKind::SameAs => {
                        if edge.src >= edge.dst {
                            return Err(GraphError::IllegalAction("SameAs exige src < dst"));
                        }
                        if next.nodes[edge.src] != NodeKind::Var
                            || next.nodes[edge.dst] != NodeKind::Var
                        {
                            return Err(GraphError::IllegalAction(
                                "SameAs exige deux nœuds Var",
                            ));
                        }
                        let ru = next.owner_rule(edge.src);
                        let rv = next.owner_rule(edge.dst);
                        if ru.is_none() || ru != rv {
                            return Err(GraphError::IllegalAction(
                                "SameAs doit rester interne à une règle",
                            ));
                        }
                    }
                    EdgeKind::InSeed | EdgeKind::InLhs | EdgeKind::InRhs => {
                        return Err(GraphError::IllegalAction(
                            "Utiliser AddToSeed/AddToLhs/AddToRhs pour l'appartenance",
                        ));
                    }
                }
                next.edges.push(edge);
                next.edges.sort_unstable();
            }
            ForwardAction::Abstract(node) => {
                if node >= next.nodes.len() {
                    return Err(GraphError::InvalidNode(node));
                }
                if !matches!(next.nodes[node], NodeKind::Conc(_))
                    || next.owner_rule(node).is_none()
                {
                    return Err(GraphError::IllegalAction(
                        "Abstract requiert un nœud Conc dans une règle",
                    ));
                }
                next.nodes[node] = NodeKind::Var;
            }
            ForwardAction::Stop => {
                if next.is_initial() {
                    return Err(GraphError::IllegalAction("Impossible de stopper H_0"));
                }
                next.stopped = true;
            }
        }

        Ok(next)
    }

    pub fn backward_mask(&self) -> BackwardMask {
        let n = self.nodes.len();
        let e_len = self.edges.len();
        if self.stopped {
            return BackwardMask {
                family_mask: [false, false, false, true],
                del_nodes: vec![false; n],
                del_edges: vec![false; e_len],
                un_abstract_nodes: vec![false; n],
                allow_un_stop: true,
            };
        }
        if self.is_initial() {
            return BackwardMask {
                family_mask: [false; 4],
                del_nodes: vec![false; n],
                del_edges: vec![false; e_len],
                un_abstract_nodes: vec![false; n],
                allow_un_stop: false,
            };
        }

        let mut del_nodes = vec![false; n];
        let mut un_abstract_nodes = vec![false; n];
        for v in 1..n {
            match self.nodes[v] {
                NodeKind::Rule => {
                    if self.total_degree(v) == 0 {
                        del_nodes[v] = true;
                    }
                }
                NodeKind::Conc(_) => {
                    // Feuille supprimable atomiquement avec son unique arête d'appartenance.
                    if self.non_membership_degree(v) == 0 {
                        del_nodes[v] = true;
                    }
                }
                NodeKind::Var => {
                    if !self.has_same_as_edge(v) {
                        un_abstract_nodes[v] = true;
                    }
                }
                NodeKind::Seed => {}
            }
        }

        let del_edges: Vec<bool> = self
            .edges
            .iter()
            .map(|e| !e.kind.is_membership())
            .collect();

        let family_mask = [
            del_nodes.iter().any(|&b| b),
            del_edges.iter().any(|&b| b),
            un_abstract_nodes.iter().any(|&b| b),
            false,
        ];

        BackwardMask {
            family_mask,
            del_nodes,
            del_edges,
            un_abstract_nodes,
            allow_un_stop: false,
        }
    }

    pub fn legal_backward_actions(&self) -> Vec<BackwardAction> {
        self.backward_mask()
            .to_actions(&self.edges, &self.cfg.alphabet)
    }

    pub fn apply_backward(&self, action: &BackwardAction) -> Result<Self, GraphError> {
        match *action {
            BackwardAction::UnStop => {
                if !self.stopped {
                    return Err(GraphError::NotStopped);
                }
                let mut prev = self.clone();
                prev.stopped = false;
                return Ok(prev);
            }
            _ if self.stopped => return Err(GraphError::AlreadyStopped),
            _ => {}
        }

        let mut prev = self.clone();
        match *action {
            BackwardAction::DelNode(v) => {
                if v == 0 || v >= prev.nodes.len() {
                    return Err(GraphError::InvalidNode(v));
                }
                match prev.nodes[v] {
                    NodeKind::Rule => {
                        if prev.total_degree(v) != 0 {
                            return Err(GraphError::IllegalAction(
                                "Impossible de supprimer un Rule non vide",
                            ));
                        }
                    }
                    NodeKind::Conc(_) => {
                        if prev.non_membership_degree(v) != 0 {
                            return Err(GraphError::IllegalAction(
                                "Impossible de supprimer un Conc portant des arêtes Struct",
                            ));
                        }
                    }
                    NodeKind::Var | NodeKind::Seed => {
                        return Err(GraphError::IllegalAction(
                            "DelNode interdit sur Seed ou Var (utiliser UnAbstract)",
                        ));
                    }
                }

                prev.nodes.remove(v);
                let mut new_edges = Vec::with_capacity(prev.edges.len());
                for e in prev.edges {
                    // Supprime l'unique arête d'appartenance de la feuille `v`.
                    if e.dst == v && e.kind.is_membership() {
                        continue;
                    }
                    debug_assert!(e.src != v && e.dst != v);
                    let src = if e.src > v { e.src - 1 } else { e.src };
                    let dst = if e.dst > v { e.dst - 1 } else { e.dst };
                    new_edges.push(Edge::new(src, dst, e.kind));
                }
                new_edges.sort_unstable();
                prev.edges = new_edges;
            }
            BackwardAction::DelEdge(edge) => {
                if edge.kind.is_membership() {
                    return Err(GraphError::IllegalAction(
                        "Arête d'appartenance supprimable uniquement via DelNode",
                    ));
                }
                let pos = prev
                    .edges
                    .binary_search(&edge)
                    .map_err(|_| GraphError::IllegalAction("Arête absente"))?;
                prev.edges.remove(pos);
            }
            BackwardAction::UnAbstract { node, symbol } => {
                if node == 0 || node >= prev.nodes.len() {
                    return Err(GraphError::InvalidNode(node));
                }
                if prev.nodes[node] != NodeKind::Var {
                    return Err(GraphError::IllegalAction("UnAbstract requiert un Var"));
                }
                if prev.has_same_as_edge(node) {
                    return Err(GraphError::IllegalAction(
                        "UnAbstract interdit tant qu'une arête SameAs existe",
                    ));
                }
                if !prev.cfg.alphabet.contains(&symbol) {
                    return Err(GraphError::InvalidSymbol(symbol));
                }
                prev.nodes[node] = NodeKind::Conc(symbol);
            }
            BackwardAction::UnStop => unreachable!(),
        }

        Ok(prev)
    }

    /// Forme canonique exacte invariante par permutation des identifiants `1..n`
    /// (raffinement 1-WL + backtracking avec élagage exact des jumeaux structuraux).
    pub fn canonical_key(&self) -> CanonicalKey {
        let n = self.nodes.len();
        let mut out_adj: Vec<Vec<(NodeId, EdgeKind)>> = vec![Vec::new(); n];
        let mut in_adj: Vec<Vec<(NodeId, EdgeKind)>> = vec![Vec::new(); n];
        for &e in &self.edges {
            out_adj[e.src].push((e.dst, e.kind));
            in_adj[e.dst].push((e.src, e.kind));
            if e.kind == EdgeKind::SameAs {
                out_adj[e.dst].push((e.src, e.kind));
                in_adj[e.src].push((e.dst, e.kind));
            }
        }
        for v in 0..n {
            out_adj[v].sort_unstable();
            in_adj[v].sort_unstable();
        }

        let init_colors = self.initial_colors();
        let refined = refine_colors(init_colors, &out_adj, &in_adj);

        let mut best: Option<(Vec<NodeKind>, Vec<Edge>)> = None;
        self.search_canonical(&refined, &out_adj, &in_adj, &mut best);
        let (nodes, edges) = best.expect("Au moins un étiquetage canonique existe");
        CanonicalKey {
            stopped: self.stopped,
            nodes,
            edges,
        }
    }

    fn initial_colors(&self) -> Vec<usize> {
        let mut uniq: Vec<NodeKind> = self.nodes.clone();
        uniq.sort_unstable();
        uniq.dedup();
        self.nodes
            .iter()
            .map(|k| uniq.binary_search(k).unwrap())
            .collect()
    }

    fn search_canonical(
        &self,
        colors: &[usize],
        out_adj: &[Vec<(NodeId, EdgeKind)>],
        in_adj: &[Vec<(NodeId, EdgeKind)>],
        best: &mut Option<(Vec<NodeKind>, Vec<Edge>)>,
    ) {
        let n = colors.len();
        let mut classes: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
        for (v, &c) in colors.iter().enumerate() {
            classes.entry(c).or_default().push(v);
        }

        // Si toutes les classes sont des singletons, la bijection est complète.
        if classes.len() == n {
            let mut old_to_new = vec![0usize; n];
            let mut new_nodes = Vec::with_capacity(n);
            for (new_id, (_, members)) in classes.into_iter().enumerate() {
                let old_id = members[0];
                old_to_new[old_id] = new_id;
                new_nodes.push(self.nodes[old_id]);
            }
            let mut new_edges: Vec<Edge> = self
                .edges
                .iter()
                .map(|&e| {
                    let mut u = old_to_new[e.src];
                    let mut v = old_to_new[e.dst];
                    if e.kind == EdgeKind::SameAs && u > v {
                        std::mem::swap(&mut u, &mut v);
                    }
                    Edge::new(u, v, e.kind)
                })
                .collect();
            new_edges.sort_unstable();

            let cand = (new_nodes, new_edges);
            match best {
                None => *best = Some(cand),
                Some(cur) if cand < *cur => *best = Some(cand),
                _ => {}
            }
            return;
        }

        // Choisit la première classe non-singleton (la plus petite taille >= 2).
        let target_class = classes
            .values()
            .filter(|m| m.len() >= 2)
            .min_by_key(|m| m.len())
            .unwrap();

        // Élagage exact des jumeaux : deux nœuds sans arête entre eux ayant les mêmes voisins
        // sont automorphes -> on ne branche que sur un seul représentant par classe de jumeaux.
        let mut seen_twins: BTreeSet<(Vec<(NodeId, EdgeKind)>, Vec<(NodeId, EdgeKind)>)> =
            BTreeSet::new();
        let max_color = colors.iter().copied().max().unwrap_or(0);

        for &v in target_class {
            let sig = (out_adj[v].clone(), in_adj[v].clone());
            if !seen_twins.insert(sig) {
                continue;
            }
            let mut branched = colors.to_vec();
            // Individualise `v` en lui attribuant une couleur dédiée.
            for (u, c) in branched.iter_mut().enumerate() {
                if u == v {
                    *c = max_color + 1;
                }
            }
            let next_colors = refine_colors(branched, out_adj, in_adj);
            self.search_canonical(&next_colors, out_adj, in_adj, best);
        }
    }
}

fn refine_colors(
    mut colors: Vec<usize>,
    out_adj: &[Vec<(NodeId, EdgeKind)>],
    in_adj: &[Vec<(NodeId, EdgeKind)>],
) -> Vec<usize> {
    let n = colors.len();
    loop {
        let mut sigs: Vec<(usize, Vec<(EdgeKind, usize)>, Vec<(EdgeKind, usize)>)> =
            Vec::with_capacity(n);
        for v in 0..n {
            let mut out_s: Vec<(EdgeKind, usize)> = out_adj[v]
                .iter()
                .map(|&(dst, k)| (k, colors[dst]))
                .collect();
            let mut in_s: Vec<(EdgeKind, usize)> = in_adj[v]
                .iter()
                .map(|&(src, k)| (k, colors[src]))
                .collect();
            out_s.sort_unstable();
            in_s.sort_unstable();
            sigs.push((colors[v], out_s, in_s));
        }

        let mut uniq = sigs.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let next_colors: Vec<usize> = sigs
            .iter()
            .map(|s| uniq.binary_search(s).unwrap())
            .collect();
        if next_colors == colors {
            return colors;
        }
        colors = next_colors;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_forward_backward_bijection_and_no_orphans() {
        let cfg = GraphConfig::new(vec![b'a', b'b'], 2, 8, 2, 14).unwrap();
        let mut h = HypothesisGraph::new(cfg);

        // Construit un graphe complet avec SEED, RULE, LHS/RHS, Struct, Abstract, SameAs.
        let actions = vec![
            ForwardAction::AddToSeed(b'a'),
            ForwardAction::AddToSeed(b'b'),
            ForwardAction::Connect(Edge::new(1, 2, EdgeKind::Struct(0))),
            ForwardAction::AddRule,
            ForwardAction::AddToLhs {
                rule: 3,
                symbol: b'a',
            },
            ForwardAction::AddToRhs {
                rule: 3,
                symbol: b'b',
            },
            ForwardAction::AddToRhs {
                rule: 3,
                symbol: b'a',
            },
            ForwardAction::Connect(Edge::new(5, 6, EdgeKind::Struct(1))),
            ForwardAction::Abstract(4),
            ForwardAction::Abstract(5),
            ForwardAction::Connect(Edge::new(4, 5, EdgeKind::SameAs)),
            ForwardAction::Stop,
        ];

        for &a in &actions {
            let p_before = h.potential();
            let key_before = h.canonical_key();
            let h2 = h.apply_forward(&a).expect("Action P_F valide");
            h2.check_invariants().expect("Invariants DAG valides");
            assert_eq!(h2.potential(), p_before + 1);

            // Vérifie l'existence d'un inverse arrière exact.
            let legal_b = h2.legal_backward_actions();
            let has_inverse = legal_b.iter().any(|ba| {
                h2.apply_backward(ba)
                    .is_ok_and(|back| back.canonical_key() == key_before)
            });
            assert!(has_inverse, "Aucun inverse P_B trouvé pour {a:?}");

            // Vérifie que TOUTE action arrière légale sur h2 possède un inverse avant exact.
            let key_h2 = h2.canonical_key();
            for ba in &legal_b {
                let back = h2.apply_backward(ba).expect("Action P_B légale");
                back.check_invariants().expect("Invariants après P_B");
                assert_eq!(back.potential(), h2.potential() - 1);
                let rev_ok = back.legal_forward_actions().iter().any(|fa| {
                    back.apply_forward(fa)
                        .is_ok_and(|fwd| fwd.canonical_key() == key_h2)
                });
                assert!(rev_ok, "Aucun inverse P_F trouvé pour {ba:?}");
            }

            h = h2;
        }
    }

    #[test]
    fn test_canonical_key_invariant_to_insertion_order() {
        let cfg = GraphConfig::new(vec![b'a', b'b'], 1, 8, 2, 14).unwrap();

        let h1 = HypothesisGraph::new(cfg.clone())
            .apply_forward(&ForwardAction::AddToSeed(b'a'))
            .unwrap()
            .apply_forward(&ForwardAction::AddToSeed(b'b'))
            .unwrap()
            .apply_forward(&ForwardAction::Connect(Edge::new(1, 2, EdgeKind::Struct(0))))
            .unwrap();

        let h2 = HypothesisGraph::new(cfg)
            .apply_forward(&ForwardAction::AddToSeed(b'b'))
            .unwrap()
            .apply_forward(&ForwardAction::AddToSeed(b'a'))
            .unwrap()
            .apply_forward(&ForwardAction::Connect(Edge::new(2, 1, EdgeKind::Struct(0))))
            .unwrap();

        assert_eq!(h1.canonical_key(), h2.canonical_key());
    }
}
