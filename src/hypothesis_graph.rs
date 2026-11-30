#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub type NodeId = usize;
pub type SymbolId = u8;
pub type RelId = u8;

/// Configuration bornée du DAG d'hypothèses pour un fichier `perceived.eff`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphConfig {
    /// Alphabet Sigma_E trié et dédupliqué (octets observés dans E).
    pub alphabet: Vec<SymbolId>,
    /// Nombre de relations structurelles internes `Struct(0..num_struct_rels)`.
    pub num_struct_rels: u8,
    /// Borne supérieure V_max (inclut le nœud SEED fixe).
    pub max_nodes: usize,
    /// Borne supérieure R_max sur le nombre de hubs RULE.
    pub max_rules: usize,
    /// Borne supérieure E_max sur le nombre total d'arêtes.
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
            return Err("L'alphabet Sigma_E ne peut pas être vide");
        }
        if max_nodes < 2 {
            return Err("max_nodes doit être >= 2 (SEED + au moins un nœud)");
        }
        Ok(Self {
            alphabet,
            num_struct_rels,
            max_nodes,
            max_rules,
            max_edges,
        })
    }

    #[inline]
    pub fn has_symbol(&self, sym: SymbolId) -> bool {
        self.alphabet.binary_search(&sym).is_ok()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeKind {
    Seed,
    Rule,
    Conc(SymbolId),
    Var,
}

impl NodeKind {
    fn tag(self) -> u32 {
        match self {
            NodeKind::Seed => 0,
            NodeKind::Rule => 1,
            NodeKind::Var => 2,
            NodeKind::Conc(c) => 3 + u32::from(c),
        }
    }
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
    fn tag(self) -> u32 {
        match self {
            EdgeKind::InSeed => 0,
            EdgeKind::InLhs => 1,
            EdgeKind::InRhs => 2,
            EdgeKind::SameAs => 3,
            EdgeKind::Struct(r) => 4 + u32::from(r),
        }
    }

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
    /// Construit une arête canonique (`src < dst` pour `SameAs`).
    #[inline]
    pub fn new(src: NodeId, dst: NodeId, kind: EdgeKind) -> Self {
        if kind == EdgeKind::SameAs && src > dst {
            Self {
                src: dst,
                dst: src,
                kind,
            }
        } else {
            Self { src, dst, kind }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Block {
    Seed,
    RuleLhs(NodeId),
    RuleRhs(NodeId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddNodeKind {
    Rule,
    ConcIn { block: Block, symbol: SymbolId },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardMask {
    pub family_mask: [bool; 4],
    pub allow_add_rule: bool,
    pub add_conc: Vec<(Block, SymbolId)>,
    pub connect_edges: Vec<Edge>,
    pub abstract_nodes: Vec<bool>,
    pub allow_stop: bool,
}

impl ForwardMask {
    pub fn to_actions(&self, _alphabet: &[SymbolId]) -> Vec<ForwardAction> {
        let mut actions = Vec::new();
        if self.allow_add_rule {
            actions.push(ForwardAction::AddNode(AddNodeKind::Rule));
        }
        for &(block, symbol) in &self.add_conc {
            actions.push(ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }));
        }
        for &edge in &self.connect_edges {
            actions.push(ForwardAction::Connect(edge));
        }
        for (node, &allowed) in self.abstract_nodes.iter().enumerate() {
            if allowed {
                actions.push(ForwardAction::Abstract(node));
            }
        }
        if self.allow_stop {
            actions.push(ForwardAction::Stop);
        }
        actions
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ForwardAction {
    AddNode(AddNodeKind),
    Connect(Edge),
    Abstract(NodeId),
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackwardAction {
    DelNode(NodeId),
    DelEdge(Edge),
    UnAbstract { node: NodeId, symbol: SymbolId },
    UnStop,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActionError {
    IllegalForwardAction(ForwardAction),
    IllegalBackwardAction(BackwardAction),
}

impl fmt::Display for ActionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ActionError::IllegalForwardAction(a) => write!(f, "Action P_F illégale : {a:?}"),
            ActionError::IllegalBackwardAction(a) => write!(f, "Action P_B illégale : {a:?}"),
        }
    }
}

/// Masques factorisés prêts pour les têtes neuronales de P_B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackwardMask {
    /// Ordre : `[DEL_NODE, DEL_EDGE, UN_ABSTRACT, UN_STOP]`.
    pub family_mask: [bool; 4],
    /// Aligné sur `0..graph.node_count()`.
    pub del_nodes: Vec<bool>,
    /// Aligné sur l'ordre déterministe de `graph.edges()`.
    pub del_edges: Vec<bool>,
    /// Aligné sur `0..graph.node_count()` (chaque nœud vrai accepte tout `c` de `alphabet`).
    pub un_abstract_nodes: Vec<bool>,
    pub allow_un_stop: bool,
}

impl BackwardMask {
    pub fn to_actions(&self, edges: &BTreeSet<Edge>, alphabet: &[SymbolId]) -> Vec<BackwardAction> {
        let mut actions = Vec::new();
        for (node, &allowed) in self.del_nodes.iter().enumerate() {
            if allowed {
                actions.push(BackwardAction::DelNode(node));
            }
        }
        for (&edge, &allowed) in edges.iter().zip(self.del_edges.iter()) {
            if allowed {
                actions.push(BackwardAction::DelEdge(edge));
            }
        }
        for (node, &allowed) in self.un_abstract_nodes.iter().enumerate() {
            if allowed {
                for &symbol in alphabet {
                    actions.push(BackwardAction::UnAbstract { node, symbol });
                }
            }
        }
        if self.allow_un_stop {
            actions.push(BackwardAction::UnStop);
        }
        actions
    }
}

/// Clé canonique invariante par isomorphisme de graphe (pour cache, nogoods et SubTB).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalKey {
    pub stopped: bool,
    pub nodes: Vec<NodeKind>,
    pub edges: Vec<Edge>,
}

/// Graphe d'hypothèse PTGRS H_t de Phisharp V1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HypothesisGraph {
    config: GraphConfig,
    nodes: Vec<NodeKind>,
    edges: BTreeSet<Edge>,
    stopped: bool,
}

impl HypothesisGraph {
    /// Crée l'état initial minimal H_0 = ({SEED}, ∅).
    pub fn new(config: GraphConfig) -> Self {
        Self {
            config,
            nodes: vec![NodeKind::Seed],
            edges: BTreeSet::new(),
            stopped: false,
        }
    }

    #[inline]
    pub fn config(&self) -> &GraphConfig {
        &self.config
    }

    #[inline]
    pub fn nodes(&self) -> &[NodeKind] {
        &self.nodes
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn edges(&self) -> &BTreeSet<Edge> {
        &self.edges
    }

    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    #[inline]
    pub fn is_initial(&self) -> bool {
        !self.stopped && self.nodes.len() == 1 && self.edges.is_empty()
    }

    pub fn rule_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|&&k| k == NodeKind::Rule)
            .count()
    }

    pub fn var_count(&self) -> usize {
        self.nodes.iter().filter(|&&k| k == NodeKind::Var).count()
    }

    /// Retourne le bloc unique d'appartenance d'un nœud (`SEED`, `LHS(r)` ou `RHS(r)`).
    pub fn membership(&self, node: NodeId) -> Option<Block> {
        for edge in &self.edges {
            if edge.dst == node {
                match edge.kind {
                    EdgeKind::InSeed => return Some(Block::Seed),
                    EdgeKind::InLhs => return Some(Block::RuleLhs(edge.src)),
                    EdgeKind::InRhs => return Some(Block::RuleRhs(edge.src)),
                    EdgeKind::Struct(_) | EdgeKind::SameAs => {}
                }
            }
        }
        None
    }

    /// Retourne l'identifiant du hub `RULE` propriétaire si `node` est dans un `LHS` ou `RHS`.
    pub fn owner_rule(&self, node: NodeId) -> Option<NodeId> {
        match self.membership(node) {
            Some(Block::RuleLhs(r) | Block::RuleRhs(r)) => Some(r),
            _ => None,
        }
    }

    pub fn total_degree(&self, node: NodeId) -> usize {
        self.edges
            .iter()
            .filter(|e| e.src == node || e.dst == node)
            .count()
    }

    pub fn struct_degree(&self, node: NodeId) -> usize {
        self.edges
            .iter()
            .filter(|e| matches!(e.kind, EdgeKind::Struct(_)) && (e.src == node || e.dst == node))
            .count()
    }

    pub fn same_as_degree(&self, node: NodeId) -> usize {
        self.edges
            .iter()
            .filter(|e| e.kind == EdgeKind::SameAs && (e.src == node || e.dst == node))
            .count()
    }

    pub fn legal_forward_actions(&self) -> Vec<ForwardAction> {
        self.forward_mask().to_actions(&self.config.alphabet)
    }

    pub fn legal_backward_actions(&self) -> Vec<BackwardAction> {
        self.backward_mask()
            .to_actions(&self.edges, &self.config.alphabet)
    }

        pub fn internal_edge_count(&self) -> usize {
        self.edges.iter().filter(|e| !e.kind.is_membership()).count()
    }

    pub fn potential(&self) -> usize {
        self.nodes.len() + self.internal_edge_count() + self.var_count() + usize::from(self.stopped)
    }

    pub fn is_legal_forward(&self, action: &ForwardAction) -> bool {
        if self.stopped {
            return false;
        }
        match *action {
            ForwardAction::AddNode(AddNodeKind::Rule) => {
                self.nodes.len() < self.config.max_nodes
                    && self.rule_count() < self.config.max_rules
            }
            ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }) => {
                let block_ok = match block {
                    Block::Seed => true,
                    Block::RuleLhs(r) | Block::RuleRhs(r) => {
                        r < self.nodes.len() && self.nodes[r] == NodeKind::Rule
                    }
                };
                self.nodes.len() < self.config.max_nodes
                    && self.edges.len() < self.config.max_edges
                    && block_ok
                    && self.config.has_symbol(symbol)
            }
            ForwardAction::Connect(edge) => self.is_legal_connect(edge),
            self.can_abstract_node(node) => {
                node < self.nodes.len()
                    && matches!(self.nodes[node], NodeKind::Conc(_))
                    && matches!(
                        self.membership(node),
                        Some(Block::RuleLhs(_) | Block::RuleRhs(_))
                    )
            }
            ForwardAction::Stop => !self.is_initial(),
        }
    }

    fn is_legal_connect(&self, edge: Edge) -> bool {
        if edge.kind.is_membership() || self.edges.len() >= self.config.max_edges {
            return false;
        }
        if edge.src >= self.nodes.len() || edge.dst >= self.nodes.len() {
            return false;
        }
        if edge.kind == EdgeKind::SameAs && edge.src >= edge.dst {
            return false;
        }
        if self.edges.contains(&edge) {
            return false;
        }
        match edge.kind {
            EdgeKind::InSeed | EdgeKind::InLhs | EdgeKind::InRhs => false,
            EdgeKind::Struct(rel) => {
                rel < self.config.num_struct_rels
                    && edge.src != edge.dst
                    && matches!(self.nodes[edge.src], NodeKind::Conc(_) | NodeKind::Var)
                    && matches!(self.nodes[edge.dst], NodeKind::Conc(_) | NodeKind::Var)
                    && matches!(
                        (self.membership(edge.src), self.membership(edge.dst)),
                        (Some(b1), Some(b2)) if b1 == b2
                    )
            }
            EdgeKind::SameAs => {
                edge.src < edge.dst
                    && self.nodes[edge.src] == NodeKind::Var
                    && self.nodes[edge.dst] == NodeKind::Var
                    && matches!(
                        (self.owner_rule(edge.src), self.owner_rule(edge.dst)),
                        (Some(r1), Some(r2)) if r1 == r2
                    )
            }
        }
    }

    pub fn is_legal_backward(&self, action: &BackwardAction) -> bool {
        if self.stopped {
            return matches!(action, BackwardAction::UnStop);
        }
        match *action {
            BackwardAction::UnStop => false,
            BackwardAction::DelNode(node) => {
                if node == 0 || node >= self.nodes.len() {
                    return false;
                }
                match self.nodes[node] {
                    NodeKind::Rule => self.total_degree(node) == 0,
                    NodeKind::Conc(_) => {
                        self.struct_degree(node) == 0 && self.same_as_degree(node) == 0
                    }
                    NodeKind::Seed | NodeKind::Var => false,
                }
            }
            BackwardAction::DelEdge(edge) => {
                !edge.kind.is_membership() && self.edges.contains(&edge)
            }
            self.can_un_abstract_node(node) && self.config.has_symbol(symbol) => {
                node < self.nodes.len()
                    && self.nodes[node] == NodeKind::Var
                    && self.same_as_degree(node) == 0
                    && self.config.has_symbol(symbol)
            }
        }
    }

    pub fn forward_mask(&self) -> ForwardMask {
        let n = self.nodes.len();
        if self.stopped {
            return ForwardMask {
                family_mask: [false; 4],
                allow_add_rule: false,
                add_conc: Vec::new(),
                connect_edges: Vec::new(),
                abstract_nodes: vec![false; n],
                allow_stop: false,
            };
        }
        let can_add_node = n < self.config.max_nodes;
        let allow_add_rule = can_add_node && self.rule_count() < self.config.max_rules;
        let mut add_conc = Vec::new();
        if can_add_node && self.edges.len() < self.config.max_edges {
            for &sym in &self.config.alphabet {
                add_conc.push((Block::Seed, sym));
            }
            for (r, &rk) in self.nodes.iter().enumerate().skip(1) {
                if rk == NodeKind::Rule {
                    for &sym in &self.config.alphabet {
                        add_conc.push((Block::RuleLhs(r), sym));
                    }
                    for &sym in &self.config.alphabet {
                        add_conc.push((Block::RuleRhs(r), sym));
                    }
                }
            }
        }

        let mut connect_edges = Vec::new();
        if self.edges.len() < self.config.max_edges {
            let memberships: Vec<Option<Block>> = (0..n).map(|v| self.membership(v)).collect();
            let owners: Vec<Option<NodeId>> = memberships
                .iter()
                .map(|m| match *m {
                    Some(Block::RuleLhs(r) | Block::RuleRhs(r)) => Some(r),
                    _ => None,
                })
                .collect();
            for u in 1..n {
                let Some(bu) = memberships[u] else {
                    continue;
                };
                for v in 1..n {
                    if u == v || memberships[v] != Some(bu) {
                        continue;
                    }
                    for rel in 0..self.config.num_struct_rels {
                        let e = Edge::new(u, v, EdgeKind::Struct(rel));
                        if !self.edges.contains(&e) {
                            connect_edges.push(e);
                        }
                    }
                }
            }
            for u in 1..n {
                if self.nodes[u] != NodeKind::Var {
                    continue;
                }
                let Some(ru) = owners[u] else {
                    continue;
                };
                for v in (u + 1)..n {
                    if self.nodes[v] == NodeKind::Var && owners[v] == Some(ru) {
                        let e = Edge::new(u, v, EdgeKind::SameAs);
                        if !self.edges.contains(&e) {
                            connect_edges.push(e);
                        }
                    }
                }
            }
        }

        let abstract_nodes: Vec<bool> = (0..n).map(|v| self.can_abstract_node(v)).collect();
        let allow_stop = !self.is_initial();
        let family_mask = [
            allow_add_rule || !add_conc.is_empty(),
            !connect_edges.is_empty(),
            abstract_nodes.iter().any(|&b| b),
            allow_stop,
        ];
        ForwardMask {
            family_mask,
            allow_add_rule,
            add_conc,
            connect_edges,
            abstract_nodes,
            allow_stop,
        }
    }

    pub fn backward_mask(&self) -> BackwardMask {
        let n = self.nodes.len();
        if self.stopped {
            return BackwardMask {
                family_mask: [false, false, false, true],
                del_nodes: vec![false; n],
                del_edges: vec![false; self.edges.len()],
                un_abstract_nodes: vec![false; n],
                allow_un_stop: true,
            };
        }
        let del_nodes: Vec<bool> = (0..n)
            .map(|v| match self.nodes[v] {
                NodeKind::Rule => v > 0 && self.total_degree(v) == 0,
                NodeKind::Conc(_) => {
                    v > 0 && self.struct_degree(v) == 0 && self.same_as_degree(v) == 0
                }
                NodeKind::Seed | NodeKind::Var => false,
            })
            .collect();
        let del_edges: Vec<bool> = self
            .edges
            .iter()
            .map(|e| !e.kind.is_membership())
            .collect();
        let un_abstract_nodes: Vec<bool> = (0..n).map(|v| self.can_un_abstract_node(v)).collect();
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

    pub fn apply_forward(&self, action: &ForwardAction) -> Result<Self, ActionError> {
        if !self.is_legal_forward(action) {
            return Err(ActionError::IllegalForwardAction(*action));
        }
        let mut next = self.clone();
        match *action {
            ForwardAction::AddNode(AddNodeKind::Rule) => next.nodes.push(NodeKind::Rule),
            ForwardAction::AddNode(AddNodeKind::ConcIn { block, symbol }) => {
                let id = next.nodes.len();
                next.nodes.push(NodeKind::Conc(symbol));
                let mem_edge = match block {
                    Block::Seed => Edge::new(0, id, EdgeKind::InSeed),
                    Block::RuleLhs(r) => Edge::new(r, id, EdgeKind::InLhs),
                    Block::RuleRhs(r) => Edge::new(r, id, EdgeKind::InRhs),
                };
                next.edges.insert(mem_edge);
            }
            ForwardAction::Connect(edge) => {
                next.edges.insert(edge);
            }
            ForwardAction::Abstract(node) => {
                next.nodes[node] = NodeKind::Var;
            }
            ForwardAction::Stop => {
                next.stopped = true;
            }
        }
        Ok(next)
    }

    pub fn apply_backward(&self, action: &BackwardAction) -> Result<Self, ActionError> {
        if !self.is_legal_backward(action) {
            return Err(ActionError::IllegalBackwardAction(*action));
        }
        let mut next = self.clone();
        match *action {
            BackwardAction::UnStop => {
                next.stopped = false;
            }
            BackwardAction::DelNode(node) => {
                next.nodes.remove(node);
                let remap = |id: NodeId| if id > node { id - 1 } else { id };
                next.edges = next
                    .edges
                    .into_iter()
                    .filter(|e| e.src != node && e.dst != node)
                    .map(|e| Edge::new(remap(e.src), remap(e.dst), e.kind))
                    .collect();
            }
            BackwardAction::DelEdge(edge) => {
                next.edges.remove(&edge);
            }
            BackwardAction::UnAbstract { node, symbol } => {
                next.nodes[node] = NodeKind::Conc(symbol);
            }
        }
        Ok(next)
    }

    /// Vérifie tous les invariants structurels du graphe (utile en test/debug).
    pub fn check_invariants(&self) -> Result<(), String> {
        if self.nodes.is_empty() || self.nodes.len() > self.config.max_nodes {
            return Err(format!("Nombre de nœuds hors bornes : {}", self.nodes.len()));
        }
        if self.nodes[0] != NodeKind::Seed {
            return Err("Le nœud 0 doit toujours être SEED".into());
        }
        for (i, &k) in self.nodes.iter().enumerate().skip(1) {
            if k == NodeKind::Seed {
                return Err(format!("Nœud SEED dupliqué à l'indice {i}"));
            }
            if let NodeKind::Conc(c) = k {
                if !self.config.has_symbol(c) {
                    return Err(format!("Symbole {c} absent de l'alphabet"));
                }
            }
        }
        if self.rule_count() > self.config.max_rules {
            return Err("Nombre de règles > max_rules".into());
        }
        if self.edges.len() > self.config.max_edges {
            return Err("Nombre d'arêtes > max_edges".into());
        }
        if self.stopped && self.nodes.len() == 1 {
            return Err("L'état H_0 ne peut pas être dans l'état STOP".into());
        }

        // Chaque nœud possède au plus une arête d'appartenance.
        let mut membership_counts = vec![0usize; self.nodes.len()];
        for &edge in &self.edges {
            if edge.src >= self.nodes.len() || edge.dst >= self.nodes.len() {
                return Err(format!("Arête hors bornes : {edge:?}"));
            }
            if edge.kind.is_membership() {
                membership_counts[edge.dst] += 1;
            }
        }
        if let Some((v, &cnt)) = membership_counts.iter().enumerate().find(|(_, c)| **c > 1) {
            return Err(format!("Nœud {v} possède {cnt} arêtes d'appartenance"));
        }
        for (v, &k) in self.nodes.iter().enumerate() {
            match k {
                NodeKind::Conc(_) | NodeKind::Var if membership_counts[v] != 1 => {
                    return Err(format!("Nœud {v} a {} arêtes d'appartenance (attendu 1)", membership_counts[v]));
                }
                NodeKind::Seed | NodeKind::Rule if membership_counts[v] != 0 => {
                    return Err(format!("Nœud hub {v} ne peut pas porter d'arête d'appartenance"));
                }
                _ => {}
            }
        }
        // Validation du typage de chaque arête.
        for &edge in &self.edges {
            match edge.kind {
                EdgeKind::InSeed => {
                    if edge.src != 0 || !matches!(self.nodes[edge.dst], NodeKind::Conc(_)) {
                        return Err(format!("Arête InSeed invalide : {edge:?}"));
                    }
                }
                EdgeKind::InLhs | EdgeKind::InRhs => {
                    if self.nodes[edge.src] != NodeKind::Rule
                        || !matches!(self.nodes[edge.dst], NodeKind::Conc(_) | NodeKind::Var)
                    {
                        return Err(format!("Arête InLhs/InRhs invalide : {edge:?}"));
                    }
                }
                EdgeKind::Struct(rel) => {
                    if rel >= self.config.num_struct_rels
                        || edge.src == edge.dst
                        || self.membership(edge.src).is_none()
                        || self.membership(edge.src) != self.membership(edge.dst)
                    {
                        return Err(format!("Arête Struct invalide : {edge:?}"));
                    }
                }
                EdgeKind::SameAs => {
                    if edge.src >= edge.dst
                        || self.nodes[edge.src] != NodeKind::Var
                        || self.nodes[edge.dst] != NodeKind::Var
                        || self.owner_rule(edge.src).is_none()
                        || self.owner_rule(edge.src) != self.owner_rule(edge.dst)
                    {
                        return Err(format!("Arête SameAs invalide : {edge:?}"));
                    }
                }
            }
        }
        Ok(())
    }

    /// Calcule une représentation canonique exacte (invariante par isomorphisme).
    pub fn canonical_key(&self) -> CanonicalKey {
        let n = self.nodes.len();
        let mut out_adj: Vec<Vec<(NodeId, u32)>> = vec![Vec::new(); n];
        let mut in_adj: Vec<Vec<(NodeId, u32)>> = vec![Vec::new(); n];

        for &edge in &self.edges {
            let tag = edge.kind.tag();
            out_adj[edge.src].push((edge.dst, tag));
            in_adj[edge.dst].push((edge.src, tag));
            if edge.kind == EdgeKind::SameAs {
                // Symétrisation pour le raffinement des arêtes non-orientées.
                out_adj[edge.dst].push((edge.src, tag));
                in_adj[edge.src].push((edge.dst, tag));
            }
        }
        for list in out_adj.iter_mut().chain(in_adj.iter_mut()) {
            list.sort_unstable();
        }

        // Coloration initiale basée uniquement sur NodeKind.
        let mut initial_tags: Vec<u32> = self.nodes.iter().map(|k| k.tag()).collect();
        initial_tags.sort_unstable();
        initial_tags.dedup();
        let colors: Vec<usize> = self
            .nodes
            .iter()
            .map(|k| initial_tags.binary_search(&k.tag()).unwrap())
            .collect();

        let mut best: Option<CanonicalKey> = None;
        self.canonical_search(colors, &out_adj, &in_adj, &mut best);
        best.expect("Le graphe possède au moins un étiquetage canonique")
    }

    fn refine_colors(
        colors: &mut [usize],
        out_adj: &[Vec<(NodeId, u32)>],
        in_adj: &[Vec<(NodeId, u32)>],
    ) {
        let n = colors.len();
        let mut prev_classes = 0usize;
        loop {
            let mut signatures: Vec<(usize, Vec<(u32, usize)>, Vec<(u32, usize)>)> =
                Vec::with_capacity(n);
            for u in 0..n {
                let mut out_sig: Vec<(u32, usize)> = out_adj[u]
                    .iter()
                    .map(|&(v, tag)| (tag, colors[v]))
                    .collect();
                out_sig.sort_unstable();

                let mut in_sig: Vec<(u32, usize)> = in_adj[u]
                    .iter()
                    .map(|&(v, tag)| (tag, colors[v]))
                    .collect();
                in_sig.sort_unstable();

                signatures.push((colors[u], out_sig, in_sig));
            }

            let mut unique = signatures.clone();
            unique.sort();
            unique.dedup();

            for (u, sig) in signatures.iter().enumerate() {
                colors[u] = unique.binary_search(sig).unwrap();
            }

            if unique.len() == prev_classes || unique.len() == n {
                break;
            }
            prev_classes = unique.len();
        }
    }

    /// Vérifie si `u` et `v` sont des jumeaux automorphes (transposition valide).
    fn are_twins(
        u: NodeId,
        v: NodeId,
        out_adj: &[Vec<(NodeId, u32)>],
        in_adj: &[Vec<(NodeId, u32)>],
    ) -> bool {
        let ext_out_u = out_adj[u].iter().copied().filter(|&(w, _)| w != v);
        let ext_out_v = out_adj[v].iter().copied().filter(|&(w, _)| w != u);
        if !ext_out_u.eq(ext_out_v) {
            return false;
        }

        let ext_in_u = in_adj[u].iter().copied().filter(|&(w, _)| w != v);
        let ext_in_v = in_adj[v].iter().copied().filter(|&(w, _)| w != u);
        if !ext_in_u.eq(ext_in_v) {
            return false;
        }

        let uv = out_adj[u]
            .iter()
            .filter(|&&(w, _)| w == v)
            .map(|&(_, tag)| tag);
        let vu = out_adj[v]
            .iter()
            .filter(|&&(w, _)| w == u)
            .map(|&(_, tag)| tag);
        uv.eq(vu)
    }

    fn canonical_search(
        &self,
        mut colors: Vec<usize>,
        out_adj: &[Vec<(NodeId, u32)>],
        in_adj: &[Vec<(NodeId, u32)>],
        best: &mut Option<CanonicalKey>,
    ) {
        Self::refine_colors(&mut colors, out_adj, in_adj);
        let n = colors.len();

        let mut classes: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
        for (u, &c) in colors.iter().enumerate() {
            classes.entry(c).or_default().push(u);
        }

        let target_class = classes
            .into_iter()
            .find(|(_, members)| members.len() > 1);

        let Some((cls_color, members)) = target_class else {
            // Partition discrète : colors[u] est une permutation exacte 0..n.
            let mut relabeled_nodes = vec![NodeKind::Seed; n];
            for (u, &new_id) in colors.iter().enumerate() {
                relabeled_nodes[new_id] = self.nodes[u];
            }
            let mut relabeled_edges: Vec<Edge> = self
                .edges
                .iter()
                .map(|e| Edge::new(colors[e.src], colors[e.dst], e.kind))
                .collect();
            relabeled_edges.sort_unstable();

            let candidate = CanonicalKey {
                stopped: self.stopped,
                nodes: relabeled_nodes,
                edges: relabeled_edges,
            };
            if best.as_ref().is_none_or(|b| &candidate < b) {
                *best = Some(candidate);
            }
            return;
        };

        // Élagage exact des nœuds jumeaux au sein de la classe choisie.
        let mut reps: Vec<NodeId> = Vec::new();
        for u in members {
            if !reps.iter().any(|&r| Self::are_twins(u, r, out_adj, in_adj)) {
                reps.push(u);
            }
        }

        for rep in reps {
            let mut next_colors = colors.clone();
            for (u, c) in next_colors.iter_mut().enumerate() {
                if *c > cls_color {
                    *c += 1;
                } else if *c == cls_color && u != rep {
                    *c = cls_color + 1;
                }
            }
            self.canonical_search(next_colors, out_adj, in_adj, best);
        }
    }
    pub fn rule_side_var_count(&self, rule_id: NodeId, in_lhs: bool) -> usize {
        let target = if in_lhs {
            Block::RuleLhs(rule_id)
        } else {
            Block::RuleRhs(rule_id)
        };
        (1..self.nodes.len())
            .filter(|&v| self.nodes[v] == NodeKind::Var && self.membership(v) == Some(target))
            .count()
    }
    fn can_abstract_node(&self, node: NodeId) -> bool {
        if node >= self.nodes.len() || !matches!(self.nodes[node], NodeKind::Conc(_)) {
            return false;
        }
        match self.membership(node) {
            Some(Block::RuleLhs(_)) => true,
            Some(Block::RuleRhs(r)) => self.rule_side_var_count(r, true) > 0,
            Some(Block::Seed) | None => false,
        }
    }
    fn can_un_abstract_node(&self, node: NodeId) -> bool {
        if node >= self.nodes.len()
            || self.nodes[node] != NodeKind::Var
            || self.same_as_degree(node) != 0
        {
            return false;
        }
        match self.membership(node) {
            Some(Block::RuleLhs(r)) => {
                self.rule_side_var_count(r, true) > 1 || self.rule_side_var_count(r, false) == 0
            }
            Some(Block::RuleRhs(_)) => true,
            Some(Block::Seed) | None => false,
        }
    }
}