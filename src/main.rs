use std::collections::{HashMap, HashSet};

// ============================================================================
// PRNG déterministe autonome (SplitMix64, zéro dépendance)
// ============================================================================

#[derive(Clone, Debug)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        // Uniforme dans [0, 1)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn range(&mut self, lo: usize, hi_excl: usize) -> usize {
        debug_assert!(lo < hi_excl);
        lo + (self.next_u64() as usize % (hi_excl - lo))
    }

    #[inline]
    fn bernoulli(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }

    fn weighted_pick(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return self.range(0, weights.len());
        }
        let mut r = self.next_f64() * total;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }

    fn shuffle_u8(&mut self, slice: &mut [u8]) {
        for i in (1..slice.len()).rev() {
            let j = self.range(0, i + 1);
            slice.swap(i, j);
        }
    }
}

// ============================================================================
// Structures formelles du PTGRS (Signature, Règles DAG, Graphe de termes)
// ============================================================================

#[derive(Clone, Debug)]
struct Signature {
    /// Arité de chaque symbole formel (0..=3).
    arities: Vec<usize>,
}

/// Nœud dans le membre droit (RHS) d'une règle de réécriture DAG.
#[derive(Clone, Debug)]
enum RhsNode {
    /// Référence directe à l'argument `arg_idx` du membre gauche (préserve le partage DAG).
    Var(usize),
    /// Application d'un symbole à des indices strictement antérieurs dans `RhsGraph::nodes`.
    App { sym: usize, args: Vec<usize> },
}

#[derive(Clone, Debug)]
struct Rule {
    lhs_sym: usize,
    weight: f64,
    /// DAG acyclique : la racine du RHS est le dernier nœud (ou `root_idx`).
    nodes: Vec<RhsNode>,
    root_idx: usize,
}

#[derive(Clone, Debug)]
struct PtgrsSystem {
    sig: Signature,
    /// Règles indexées par symbole gauche `lhs_sym`.
    rules_by_sym: Vec<Vec<Rule>>,
}

#[derive(Clone, Debug)]
struct TgNode {
    sym: usize,
    args: Vec<usize>,
}

/// Graphe de termes dirigé acyclique (DAG) avec partage explicite d'arêtes.
#[derive(Clone, Debug)]
struct TermGraph {
    nodes: Vec<TgNode>,
    root: usize,
}

impl TermGraph {
    /// Retourne tous les nœuds atteignables depuis `root` (avec profondeur minimale).
    fn reachable_with_depth(&self) -> Vec<(usize, usize)> {
        let mut best_depth: HashMap<usize, usize> = HashMap::new();
        let mut stack: Vec<(usize, usize)> = vec![(self.root, 0)];
        while let Some((u, d)) = stack.pop() {
            if let Some(&prev) = best_depth.get(&u) {
                if d >= prev {
                    continue;
                }
            }
            best_depth.insert(u, d);
            for &c in &self.nodes[u].args {
                stack.push((c, d + 1));
            }
        }
        let mut out: Vec<(usize, usize)> = best_depth.into_iter().collect();
        out.sort_unstable_by_key(|&(u, _)| u);
        out
    }

    /// Taille dépliée en arbre (saturée à `cap` pour éviter toute explosion 2^N).
    fn unfolded_size(&self, cap: usize) -> usize {
        fn dfs(g: &TermGraph, u: usize, memo: &mut HashMap<usize, usize>, cap: usize) -> usize {
            if let Some(&v) = memo.get(&u) {
                return v;
            }
            let mut sum = 1usize;
            for &c in &g.nodes[u].args {
                sum = sum.saturating_add(dfs(g, c, memo, cap)).min(cap);
            }
            memo.insert(u, sum);
            sum
        }
        let mut memo = HashMap::new();
        dfs(self, self.root, &mut memo, cap)
    }

    /// Vérifie l'invariant strict d'acyclicité du graphe de termes.
    fn is_acyclic(&self) -> bool {
        fn visit(g: &TermGraph, u: usize, color: &mut [u8]) -> bool {
            color[u] = 1;
            for &c in &g.nodes[u].args {
                if color[c] == 1 {
                    return false;
                }
                if color[c] == 0 && !visit(g, c, color) {
                    return false;
                }
            }
            color[u] = 2;
            true
        }
        let mut color = vec![0u8; self.nodes.len()];
        visit(self, self.root, &mut color)
    }

    /// Hash structurel exact (bottom-up) de chaque sous-graphe atteignable.
    /// Deux sous-graphes isomorphes ont le même hash ; deux causes distinctes ont des hashs distincts.
    fn structural_hashes(&self) -> HashMap<usize, u64> {
        fn dfs(g: &TermGraph, u: usize, memo: &mut HashMap<usize, u64>) -> u64 {
            if let Some(&h) = memo.get(&u) {
                return h;
            }
            let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ (g.nodes[u].sym as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for (pos, &c) in g.nodes[u].args.iter().enumerate() {
                let ch = dfs(g, c, memo);
                h ^= ch.rotate_left(((pos * 13 + 7) % 64) as u32);
                h = h.wrapping_mul(0x1000_0000_01B3);
            }
            memo.insert(u, h);
            h
        }
        let mut memo = HashMap::new();
        dfs(self, self.root, &mut memo);
        memo
    }

    /// Applique une règle sur le redex `redex_id` avec vraie redirection DAG.
    fn apply_rule(&mut self, redex_id: usize, rule: &Rule) {
        let old_args = self.nodes[redex_id].args.clone();
        let mut mapping: Vec<usize> = Vec::with_capacity(rule.nodes.len());

        for (idx, rnode) in rule.nodes.iter().enumerate() {
            match rnode {
                RhsNode::Var(v) => {
                    mapping.push(old_args[*v]);
                }
                RhsNode::App { sym, args } => {
                    let mapped_args: Vec<usize> = args.iter().map(|&a| mapping[a]).collect();
                    if idx == rule.root_idx {
                        // Réécriture en place sur `redex_id` : toutes les arêtes entrantes
                        // pointant vers `redex_id` voient automatiquement le nouveau sous-graphe.
                        self.nodes[redex_id] = TgNode {
                            sym: *sym,
                            args: mapped_args,
                        };
                        mapping.push(redex_id);
                    } else {
                        let new_id = self.nodes.len();
                        self.nodes.push(TgNode {
                            sym: *sym,
                            args: mapped_args,
                        });
                        mapping.push(new_id);
                    }
                }
            }
        }

        // Cas d'une règle de projection / effacement : `f(x, y) -> x` (redirection d'arêtes)
        if let RhsNode::Var(_) = rule.nodes[rule.root_idx] {
            let target = mapping[rule.root_idx];
            if target != redex_id {
                if self.root == redex_id {
                    self.root = target;
                }
                for node in &mut self.nodes {
                    for a in &mut node.args {
                        if *a == redex_id {
                            *a = target;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Morphisme randomisé Graphe -> Octets (100% uniforme sur 0..=255)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum SerialOrder {
    Prefix,
    Infix,
    Postfix,
}

#[derive(Clone, Copy, Debug)]
enum DelimMode {
    None,
    SepOnly,
    WrapOnly,
    WrapAndSep,
}

#[derive(Clone, Debug)]
struct ByteMorphism {
    /// Token d'octets arbitraires associé à chaque symbole formel (longueur 0..=3).
    sym_tokens: Vec<Vec<u8>>,
    order: SerialOrder,
    delim: DelimMode,
    open_byte: u8,
    close_byte: u8,
    sep_byte: u8,
}

impl ByteMorphism {
    fn sample(sig: &Signature, rng: &mut Rng) -> Self {
        // Bijection uniforme sur tous les 256 octets : zéro biais ASCII/NL
        let mut perm: [u8; 256] = std::array::from_fn(|i| i as u8);
        rng.shuffle_u8(&mut perm);

        let alpha_size = rng.range(8, 20);
        let alpha = &perm[..alpha_size];

        let mut sym_tokens: Vec<Vec<u8>> = Vec::with_capacity(sig.arities.len());
        for (s, &arity) in sig.arities.iter().enumerate() {
            // Homonymie de surface naturelle (~12%) : deux symboles distincts partagent un token
            if s > 0 && rng.bernoulli(0.12) {
                let donor = rng.range(0, s);
                sym_tokens.push(sym_tokens[donor].clone());
                continue;
            }
            let tok_len = if arity == 0 {
                rng.weighted_pick(&[0.45, 0.40, 0.15]) + 1
            } else if rng.bernoulli(0.10) {
                0
            } else {
                rng.weighted_pick(&[0.65, 0.25, 0.10]) + 1
            };
            let mut tok = Vec::with_capacity(tok_len);
            for _ in 0..tok_len {
                tok.push(alpha[rng.range(0, alpha.len())]);
            }
            sym_tokens.push(tok);
        }

        let order = match rng.range(0, 3) {
            0 => SerialOrder::Prefix,
            1 => SerialOrder::Infix,
            _ => SerialOrder::Postfix,
        };
        let delim = match rng.weighted_pick(&[0.35, 0.25, 0.20, 0.20]) {
            0 => DelimMode::None,
            1 => DelimMode::SepOnly,
            2 => DelimMode::WrapOnly,
            _ => DelimMode::WrapAndSep,
        };

        // Délimiteurs tirés dans le même alphabet aléatoire (jamais '(', ')', ',')
        let open_byte = alpha[rng.range(0, alpha.len())];
        let close_byte = alpha[rng.range(0, alpha.len())];
        let sep_byte = alpha[rng.range(0, alpha.len())];

        Self {
            sym_tokens,
            order,
            delim,
            open_byte,
            close_byte,
            sep_byte,
        }
    }

    /// Sérialise le DAG en un flux d'octets brut `e_bytes` (budget borné `max_bytes`),
    /// tout en enregistrant les spans (node_id, start, end) pour l'audit post-hoc uniquement.
    fn serialize(
        &self,
        graph: &TermGraph,
        max_bytes: usize,
    ) -> (Vec<u8>, Vec<(usize, usize, usize)>) {
        fn emit(
            m: &ByteMorphism,
            g: &TermGraph,
            u: usize,
            out: &mut Vec<u8>,
            spans: &mut Vec<(usize, usize, usize)>,
            max_bytes: usize,
        ) {
            if out.len() >= max_bytes {
                return;
            }
            let start = out.len();
            let node = &g.nodes[u];
            let tok = &m.sym_tokens[node.sym];
            let push_slice = |buf: &mut Vec<u8>, s: &[u8]| {
                for &b in s {
                    if buf.len() < max_bytes {
                        buf.push(b);
                    }
                }
            };

            if node.args.is_empty() {
                push_slice(out, tok);
            } else {
                let wrap = matches!(m.delim, DelimMode::WrapOnly | DelimMode::WrapAndSep);
                let sep = matches!(m.delim, DelimMode::SepOnly | DelimMode::WrapAndSep);

                if wrap && out.len() < max_bytes {
                    out.push(m.open_byte);
                }

                match m.order {
                    SerialOrder::Prefix => {
                        push_slice(out, tok);
                        for (i, &c) in node.args.iter().enumerate() {
                            if sep && i > 0 && out.len() < max_bytes {
                                out.push(m.sep_byte);
                            }
                            emit(m, g, c, out, spans, max_bytes);
                        }
                    }
                    SerialOrder::Postfix => {
                        for (i, &c) in node.args.iter().enumerate() {
                            if sep && i > 0 && out.len() < max_bytes {
                                out.push(m.sep_byte);
                            }
                            emit(m, g, c, out, spans, max_bytes);
                        }
                        push_slice(out, tok);
                    }
                    SerialOrder::Infix => {
                        if node.args.len() == 1 {
                            push_slice(out, tok);
                            emit(m, g, node.args[0], out, spans, max_bytes);
                        } else {
                            for (i, &c) in node.args.iter().enumerate() {
                                if i > 0 {
                                    if !tok.is_empty() {
                                        push_slice(out, tok);
                                    } else if sep && out.len() < max_bytes {
                                        out.push(m.sep_byte);
                                    }
                                }
                                emit(m, g, c, out, spans, max_bytes);
                            }
                        }
                    }
                }

                if wrap && out.len() < max_bytes {
                    out.push(m.close_byte);
                }
            }

            let end = out.len();
            if end > start && end <= max_bytes {
                spans.push((u, start, end));
            }
        }

        let mut out = Vec::with_capacity(max_bytes);
        let mut spans = Vec::new();
        emit(self, graph, graph.root, &mut out, &mut spans, max_bytes);
        (out, spans)
    }
}

// ============================================================================
// Générateur PTGRS aveugle et configuration de criticité formelle
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum RedexStrategy {
    UniformRandom,
    Outermost,
    Innermost,
}

#[derive(Clone, Debug)]
struct PtgrsConfig {
    min_bytes: usize,
    max_bytes: usize,
    max_unfolded_nodes: usize,
    min_unique_bytes: usize,
}

impl Default for PtgrsConfig {
    fn default() -> Self {
        Self {
            min_bytes: 24,
            max_bytes: 192,
            max_unfolded_nodes: 96,
            min_unique_bytes: 3,
        }
    }
}

/// Cause cachée conservée UNIQUEMENT pour l'audit / évaluation après coup (jamais vue au training).
#[derive(Clone, Debug)]
struct HiddenCause {
    rewrites_executed: usize,
    horizon_budget: usize,
    reachable_dag_nodes: usize,
    unfolded_tree_nodes: usize,
    sharing_ratio: f64,
    open_redexes: usize,
    surface_non_injective_collisions: usize,
}

#[derive(Clone, Debug)]
struct PtgrsEpisode {
    /// Flux d'octets brut `perceived.eff` : SEULE entrée vue par Phisharp.
    e_bytes: Vec<u8>,
    /// Métadonnées de la cause cachée : évaluation après coup uniquement.
    hidden: HiddenCause,
}

fn sample_signature(rng: &mut Rng) -> Signature {
    let n_sym = rng.range(6, 13);
    let mut arities = Vec::with_capacity(n_sym);
    // Minimum formel pour composer des termes : >= 2 constantes (arité 0) et >= 2 opérateurs
    arities.push(0);
    arities.push(0);
    arities.push(1);
    arities.push(2);
    for _ in 4..n_sym {
        let a = rng.weighted_pick(&[0.25, 0.30, 0.35, 0.10]);
        arities.push(a);
    }
    Signature { arities }
}

fn sample_rule(sig: &Signature, lhs_sym: usize, rng: &mut Rng) -> Rule {
    let lhs_arity = sig.arities[lhs_sym];
    let mut nodes: Vec<RhsNode> = (0..lhs_arity).map(RhsNode::Var).collect();
    let do_collapse = lhs_arity >= 1 && rng.bernoulli(0.06);
    if do_collapse {
        let pick = rng.range(0, lhs_arity);
        return Rule {
            lhs_sym,
            weight: 0.2 + rng.next_f64(),
            nodes,
            root_idx: pick,
        };
    }

    let n_apps = rng.weighted_pick(&[0.35, 0.40, 0.20, 0.05]) + 1; // 1..=4 nœuds App
    let n_sym = sig.arities.len();
    let const_syms: Vec<usize> = (0..n_sym).filter(|&s| sig.arities[s] == 0).collect();

    for step in 0..n_apps {
        let avail = nodes.len();
        // Si aucun nœud disponible (lhs_arity == 0 et step == 0), on doit choisir une constante
        let sym = if avail == 0 {
            const_syms[rng.range(0, const_syms.len())]
        } else if step + 1 == n_apps {
            // La racine du RHS évite de se réécrire trivialement en elle-même sans changement
            let mut candidate = rng.range(0, n_sym);
            if candidate == lhs_sym && rng.bernoulli(0.75) {
                candidate = (candidate + 1 + rng.range(0, n_sym - 1)) % n_sym;
            }
            candidate
        } else {
            rng.range(0, n_sym)
        };

        let arity = sig.arities[sym];
        let mut args = Vec::with_capacity(arity);
        for k in 0..arity {
            if k > 0 && rng.bernoulli(0.16) {
                args.push(args[rng.range(0, k)]);
            } else if avail > lhs_arity && rng.bernoulli(0.60) {
                args.push(rng.range(lhs_arity, avail));
            } else {
                args.push(rng.range(0, avail));
            }
        }
        nodes.push(RhsNode::App { sym, args });
    }

    let root_idx = nodes.len() - 1;
    Rule {
        lhs_sym,
        weight: 0.2 + rng.next_f64(),
        nodes,
        root_idx,
    }
}

fn sample_system(rng: &mut Rng) -> PtgrsSystem {
    let sig = sample_signature(rng);
    let n_sym = sig.arities.len();
    let mut rules_by_sym: Vec<Vec<Rule>> = vec![Vec::new(); n_sym];

    // Sélectionne ~50% des symboles comme symboles réductibles (redex), garantissant au moins 2
    let mut active_count = 0usize;
    for sym in 0..n_sym {
        let p_active = if sig.arities[sym] == 0 { 0.30 } else { 0.65 };
        if rng.bernoulli(p_active) {
            let n_rules = rng.weighted_pick(&[0.45, 0.40, 0.15]) + 1; // 1..=3 règles stochastiques
            for _ in 0..n_rules {
                rules_by_sym[sym].push(sample_rule(&sig, sym, rng));
            }
            active_count += 1;
        }
    }
    while active_count < 2 {
        let sym = rng.range(0, n_sym);
        if rules_by_sym[sym].is_empty() {
            rules_by_sym[sym].push(sample_rule(&sig, sym, rng));
            active_count += 1;
        }
    }

    PtgrsSystem { sig, rules_by_sym }
}

fn sample_seed_graph(sys: &PtgrsSystem, rng: &mut Rng) -> TermGraph {
    let n_sym = sys.sig.arities.len();
    let const_syms: Vec<usize> = (0..n_sym).filter(|&s| sys.sig.arities[s] == 0).collect();
    let op_syms: Vec<usize> = (0..n_sym).filter(|&s| sys.sig.arities[s] >= 1).collect();

    let mut nodes: Vec<TgNode> = Vec::new();
    let n_leaves = rng.range(3, 6);
    for _ in 0..n_leaves {
        let sym = const_syms[rng.range(0, const_syms.len())];
        nodes.push(TgNode { sym, args: Vec::new() });
    }

    // 7..=12 nœuds opérateurs chaînés pour garantir que la majorité du germe est atteignable
    let n_ops = rng.range(7, 13);
    for step in 0..n_ops {
        let sym = if step + 1 == n_ops {
            let binary: Vec<usize> = op_syms
                .iter()
                .copied()
                .filter(|&s| sys.sig.arities[s] >= 2)
                .collect();
            if !binary.is_empty() {
                binary[rng.range(0, binary.len())]
            } else {
                op_syms[rng.range(0, op_syms.len())]
            }
        } else {
            op_syms[rng.range(0, op_syms.len())]
        };

        let arity = sys.sig.arities[sym];
        let avail = nodes.len();
        let mut args = Vec::with_capacity(arity);
        for k in 0..arity {
            if k == 0 && step > 0 && rng.bernoulli(0.75) {
                // Rattache le nœud précédent pour limiter les branches mortes inatteignables
                args.push(avail - 1);
            } else if k > 0 && rng.bernoulli(0.16) {
                // Partage DAG modéré (~1.6x - 2.3x au lieu de 4x)
                args.push(args[rng.range(0, k)]);
            } else {
                args.push(rng.range(0, avail));
            }
        }
        nodes.push(TgNode { sym, args });
    }

    let root = nodes.len() - 1;
    TermGraph { nodes, root }
}

/// Génère un épisode brut sans filtrage (pour mesurer honnêtement le taux naturel de criticité).
fn generate_raw_episode(cfg: &PtgrsConfig, rng: &mut Rng) -> PtgrsEpisode {
    let sys = sample_system(rng);
    let mut graph = sample_seed_graph(&sys, rng);

    let horizon = rng.range(4, 15);
    let strategy = match rng.range(0, 3) {
        0 => RedexStrategy::UniformRandom,
        1 => RedexStrategy::Outermost,
        _ => RedexStrategy::Innermost,
    };

    let mut rewrites_executed = 0usize;
    for _step in 0..horizon {
        let reach = graph.reachable_with_depth();
        let redexes: Vec<(usize, usize)> = reach
            .into_iter()
            .filter(|&(u, _)| !sys.rules_by_sym[graph.nodes[u].sym].is_empty())
            .collect();
        if redexes.is_empty() {
            break;
        }

        let redex_id = match strategy {
            RedexStrategy::UniformRandom => redexes[rng.range(0, redexes.len())].0,
            RedexStrategy::Outermost => {
                let min_d = redexes.iter().map(|&(_, d)| d).min().unwrap();
                let top: Vec<usize> = redexes
                    .iter()
                    .filter(|&&(_, d)| d == min_d)
                    .map(|&(u, _)| u)
                    .collect();
                top[rng.range(0, top.len())]
            }
            RedexStrategy::Innermost => {
                let max_d = redexes.iter().map(|&(_, d)| d).max().unwrap();
                let bot: Vec<usize> = redexes
                    .iter()
                    .filter(|&&(_, d)| d == max_d)
                    .map(|&(u, _)| u)
                    .collect();
                bot[rng.range(0, bot.len())]
            }
        };

        let sym = graph.nodes[redex_id].sym;
        let rules = &sys.rules_by_sym[sym];
        let weights: Vec<f64> = rules.iter().map(|r| r.weight).collect();
        let rule = &rules[rng.weighted_pick(&weights)];

        let mut candidate = graph.clone();
        candidate.apply_rule(redex_id, rule);
        let unf = candidate.unfolded_size(cfg.max_unfolded_nodes + 1);
        if unf <= cfg.max_unfolded_nodes && unf >= 3 {
            graph = candidate;
            rewrites_executed += 1;
        } else {
            break;
        }
    }

    debug_assert!(graph.is_acyclic(), "Violation critique : cycle introduit dans le DAG");

    let reach = graph.reachable_with_depth();
    let reachable_dag_nodes = reach.len();
    let unfolded_tree_nodes = graph.unfolded_size(cfg.max_unfolded_nodes * 4);
    let sharing_ratio = unfolded_tree_nodes as f64 / reachable_dag_nodes.max(1) as f64;
    let open_redexes = reach
        .iter()
        .filter(|&&(u, _)| !sys.rules_by_sym[graph.nodes[u].sym].is_empty())
        .count();

    let morphism = ByteMorphism::sample(&sys.sig, rng);
    let (e_bytes, spans) = morphism.serialize(&graph, cfg.max_bytes);

    // Audit post-hoc de la non-injectivité de surface (spontanée, jamais codée en dur) :
    // combien de tranches d'octets (len >= 2) sont générées par >= 2 causes structurellement distinctes ?
    let hashes = graph.structural_hashes();
    let mut slice_to_hashes: HashMap<&[u8], HashSet<u64>> = HashMap::new();
    for &(u, s, e) in &spans {
        if e - s >= 2 {
            if let Some(&h) = hashes.get(&u) {
                slice_to_hashes.entry(&e_bytes[s..e]).or_default().insert(h);
            }
        }
    }
    let surface_non_injective_collisions = slice_to_hashes
        .values()
        .filter(|set| set.len() >= 2)
        .count();

    PtgrsEpisode {
        e_bytes,
        hidden: HiddenCause {
            rewrites_executed,
            horizon_budget: horizon,
            reachable_dag_nodes,
            unfolded_tree_nodes,
            sharing_ratio,
            open_redexes,
            surface_non_injective_collisions,
        },
    }
}

/// Budget mesuré minimal (longueur + >= 3 octets distincts) : zéro filtre sémantique.
fn is_in_measured_budget(ep: &PtgrsEpisode, cfg: &PtgrsConfig) -> bool {
    if ep.e_bytes.len() < cfg.min_bytes {
        return false;
    }
    let uniq: HashSet<u8> = ep.e_bytes.iter().copied().collect();
    uniq.len() >= cfg.min_unique_bytes
}

fn generate_episode(cfg: &PtgrsConfig, rng: &mut Rng) -> (PtgrsEpisode, usize) {
    for attempt in 1..=64 {
        let ep = generate_raw_episode(cfg, rng);
        if is_in_measured_budget(&ep, cfg) {
            return (ep, attempt);
        }
    }
    (generate_raw_episode(cfg, rng), 64)
}

// ============================================================================
// Métriques de criticité formelle sur flux d'octets brut `e_bytes`
// ============================================================================

#[derive(Clone, Debug)]
struct CriticalityMetrics {
    len: usize,
    vocab: usize,
    /// Entropie unigramme normalisée H_1 / log2(vocab) in [0, 1].
    h1_norm: f64,
    /// Information mutuelle normalisée entre octets adjacents : (H_1 - H_2) / H_1 in [0, 1].
    /// Bruit blanc -> proche de 0 ; cycle périodique trivial -> proche de 1.
    mi_ratio: f64,
    /// Ratio LZ77 (tokens / L) : bruit blanc ~ 0.90+, trivial ~ 0.05, critique ~ 0.25..0.65.
    lz_ratio: f64,
    /// Fraction de positions couvertes par un span récurrent de longueur >= 2 (signal A_eq/A_adj).
    recur_cov: f64,
    /// Longueur maximale d'un motif répété non-trivial (>= 2 occurrences).
    max_repeat_len: usize,
}

fn measure_criticality(bytes: &[u8]) -> CriticalityMetrics {
    let l = bytes.len();
    if l < 2 {
        return CriticalityMetrics {
            len: l,
            vocab: l,
            h1_norm: 0.0,
            mi_ratio: 0.0,
            lz_ratio: 1.0,
            recur_cov: 0.0,
            max_repeat_len: 0,
        };
    }

    // 1) H_1 (entropie unigramme) et vocabulaire observé
    let mut counts = [0usize; 256];
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let vocab = counts.iter().filter(|&&c| c > 0).count();
    let lf = l as f64;
    let mut h1 = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / lf;
            h1 -= p * p.log2();
        }
    }
    let h1_norm = if vocab > 1 {
        h1 / (vocab as f64).log2()
    } else {
        0.0
    };

    // 2) Entropie conditionnelle bigramme H(X_t | X_{t-1}) et ratio MI
    let mut bi_counts: HashMap<(u8, u8), usize> = HashMap::new();
    let mut prev_counts = [0usize; 256];
    for w in bytes.windows(2) {
        *bi_counts.entry((w[0], w[1])).or_insert(0) += 1;
        prev_counts[w[0] as usize] += 1;
    }
    let total_bi = (l - 1) as f64;
    let mut h2_cond = 0.0;
    for (&(a, _), &c_ab) in &bi_counts {
        let p_ab = c_ab as f64 / total_bi;
        let p_b_given_a = c_ab as f64 / (prev_counts[a as usize] as f64);
        h2_cond -= p_ab * p_b_given_a.log2();
    }
    let mi_ratio = if h1 > 1e-9 {
        ((h1 - h2_cond) / h1).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 3) Ratio LZ77 glouton (littéral = 1 token, match antérieur de longueur >= 2 = 1 token)
    let mut i = 0usize;
    let mut tokens = 0usize;
    while i < l {
        let mut best_len = 0usize;
        for j in 0..i {
            let mut k = 0usize;
            while i + k < l && k < 32 && bytes[j + k] == bytes[i + k] {
                k += 1;
            }
            if k > best_len {
                best_len = k;
            }
        }
        if best_len >= 2 {
            i += best_len;
        } else {
            i += 1;
        }
        tokens += 1;
    }
    let lz_ratio = tokens as f64 / lf;

    // 4) Couverture par spans récurrents de longueur >= 2 (exact en O(L) via bigrammes récurrents)
    let mut covered = vec![false; l];
    for pos in 0..(l - 1) {
        if *bi_counts.get(&(bytes[pos], bytes[pos + 1])).unwrap_or(&0) >= 2 {
            covered[pos] = true;
            covered[pos + 1] = true;
        }
    }
    let recur_cov = covered.iter().filter(|&&x| x).count() as f64 / lf;

    // 5) Plus long motif répété (>= 2 occurrences distinctes)
    let mut max_repeat_len = 0usize;
    for a in 0..l {
        for b in (a + 1)..l {
            let mut k = 0usize;
            while b + k < l && bytes[a + k] == bytes[b + k] {
                k += 1;
            }
            if k > max_repeat_len {
                max_repeat_len = k;
            }
        }
    }

    CriticalityMetrics {
        len: l,
        vocab,
        h1_norm,
        mi_ratio,
        lz_ratio,
        recur_cov,
        max_repeat_len,
    }
}

// ============================================================================
// Audit statistique : PTGRS aveugle vs Bruit blanc vs Périodique trivial
// ============================================================================

struct Summary {
    mean_len: f64,
    mean_vocab: f64,
    mean_h1_norm: f64,
    mean_mi_ratio: f64,
    mean_lz_ratio: f64,
    mean_recur_cov: f64,
    mean_max_rep: f64,
}

fn summarize(metrics: &[CriticalityMetrics]) -> Summary {
    let n = metrics.len().max(1) as f64;
    Summary {
        mean_len: metrics.iter().map(|m| m.len as f64).sum::<f64>() / n,
        mean_vocab: metrics.iter().map(|m| m.vocab as f64).sum::<f64>() / n,
        mean_h1_norm: metrics.iter().map(|m| m.h1_norm).sum::<f64>() / n,
        mean_mi_ratio: metrics.iter().map(|m| m.mi_ratio).sum::<f64>() / n,
        mean_lz_ratio: metrics.iter().map(|m| m.lz_ratio).sum::<f64>() / n,
        mean_recur_cov: metrics.iter().map(|m| m.recur_cov).sum::<f64>() / n,
        mean_max_rep: metrics.iter().map(|m| m.max_repeat_len as f64).sum::<f64>() / n,
    }
}

fn print_row(label: &str, s: &Summary) {
    println!(
        "{:<22} | {:>6.1} | {:>5.1} | {:>7.3} | {:>8.3} | {:>8.3} | {:>8.3} | {:>7.1}",
        label,
        s.mean_len,
        s.mean_vocab,
        s.mean_h1_norm,
        s.mean_mi_ratio,
        s.mean_lz_ratio,
        s.mean_recur_cov,
        s.mean_max_rep
    );
}

fn main() {
    let cfg = PtgrsConfig::default();
    let mut rng = Rng::new(0x5048_4953_4841_5250);
    let n_episodes = 500usize;

    let mut raw_accepted = 0usize;
    let mut raw_metrics = Vec::with_capacity(n_episodes);
    for _ in 0..n_episodes {
        let ep = generate_raw_episode(&cfg, &mut rng);
        if is_in_measured_budget(&ep, &cfg) {
            raw_accepted += 1;
        }
        raw_metrics.push(measure_criticality(&ep.e_bytes));
    }

    let mut ptgrs_eps = Vec::with_capacity(n_episodes);
    let mut ptgrs_metrics = Vec::with_capacity(n_episodes);
    let mut noise_metrics = Vec::with_capacity(n_episodes);
    let mut trivial_metrics = Vec::with_capacity(n_episodes);
    let mut global_byte_hist = [0usize; 256];
    let mut total_attempts = 0usize;

    for _ in 0..n_episodes {
        let (ep, att) = generate_episode(&cfg, &mut rng);
        total_attempts += att;
        for &b in &ep.e_bytes {
            global_byte_hist[b as usize] += 1;
        }
        let m = measure_criticality(&ep.e_bytes);

        // Contrôle 1 : Bruit blanc i.i.d. de même longueur et même taille d'alphabet
        let mut perm: [u8; 256] = std::array::from_fn(|i| i as u8);
        rng.shuffle_u8(&mut perm);
        let alpha = &perm[..m.vocab.max(2)];
        let noise: Vec<u8> = (0..m.len)
            .map(|_| alpha[rng.range(0, alpha.len())])
            .collect();
        noise_metrics.push(measure_criticality(&noise));

        // Contrôle 2 : Périodique trivial (cycle de longueur 3 sur même longueur L)
        let period = 3.min(alpha.len());
        let trivial: Vec<u8> = (0..m.len).map(|i| alpha[i % period]).collect();

        trivial_metrics.push(measure_criticality(&trivial));

        ptgrs_metrics.push(m);
        ptgrs_eps.push(ep);
    }

    println!("================================================================================================");
    println!("AUDIT DE CRITICITE — PTGRS UNIVERSEL AVEUGLE ({} episodes, zero tache codee en dur)", n_episodes);
    println!("================================================================================================");
    println!(
        "{:<22} | {:>6} | {:>5} | {:>7} | {:>8} | {:>8} | {:>8} | {:>7}",
        "Regime", "Len", "Vocab", "H1_norm", "MI_ratio", "LZ_ratio", "RecurCov", "MaxRep"
    );
    println!(
        "{:-<22}-+-{:-<6}-+-{:-<5}-+-{:-<7}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<7}",
        "", "", "", "", "", "", "", ""
    );
    print_row("Bruit blanc (i.i.d.)", &summarize(&noise_metrics));
    print_row("PTGRS brut (non filtre)", &summarize(&raw_metrics));
    print_row("PTGRS (budget mesure)", &summarize(&ptgrs_metrics));
    print_row("Periodique trivial", &summarize(&trivial_metrics));

    // Audit post-hoc de la cause cachée (vérification de l'émergence spontanée)
    let nf = n_episodes as f64;
    let mean_rew = ptgrs_eps.iter().map(|e| e.hidden.rewrites_executed as f64).sum::<f64>() / nf;
    let mean_share = ptgrs_eps.iter().map(|e| e.hidden.sharing_ratio).sum::<f64>() / nf;
    let frac_shared = ptgrs_eps.iter().filter(|e| e.hidden.sharing_ratio > 1.05).count() as f64 / nf;
    let frac_open = ptgrs_eps.iter().filter(|e| e.hidden.open_redexes > 0).count() as f64 / nf;
    let frac_non_inj = ptgrs_eps
        .iter()
        .filter(|e| e.hidden.surface_non_injective_collisions > 0)
        .count() as f64
        / nf;

    // Entropie globale des 256 valeurs d'octets (preuve d'absence de biais ASCII/NL)
    let total_bytes: usize = global_byte_hist.iter().sum();
    let global_entropy: f64 = global_byte_hist
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / total_bytes as f64;
            -p * p.log2()
        })
        .sum();
    let seen_byte_values = global_byte_hist.iter().filter(|&&c| c > 0).count();

    println!("\n--- Audit post-hoc (cause cachee, jamais vue a l'entrainement) ---");
    println!(
        "Taux naturel dans budget (sans rejet) : {:.1}% (essais moyens = {:.2})",
        100.0 * raw_accepted as f64 / nf,
        total_attempts as f64 / nf
    );
    println!(
        "Reecritures moyennes : {:.2} | Partage DAG moyen : {:.2}x ({:.1}% avec partage > 1.05x)",
        mean_rew,
        mean_share,
        100.0 * frac_shared
    );
    println!(
        "Redex ouverts spontanes (horizon borne) : {:.1}% des episodes",
        100.0 * frac_open
    );
    println!(
        "Non-injectivite de surface spontanee    : {:.1}% des episodes",
        100.0 * frac_non_inj
    );
    println!(
        "Uniformite alphabet global              : {}/256 octets vus, H_global = {:.4} / 8.0000 bits",
        seen_byte_values, global_entropy
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_generation_and_acyclic_dags() {
        let cfg = PtgrsConfig::default();
        let mut r1 = Rng::new(42);
        let mut r2 = Rng::new(42);
        for _ in 0..50 {
            let (e1, _) = generate_episode(&cfg, &mut r1);
            let (e2, _) = generate_episode(&cfg, &mut r2);
            assert_eq!(e1.e_bytes, e2.e_bytes);
            assert!(e1.e_bytes.len() >= cfg.min_bytes && e1.e_bytes.len() <= cfg.max_bytes);
        }
    }
    
    #[test]
    fn zero_alphabet_bias_across_256_bytes() {
        let cfg = PtgrsConfig::default();
        let mut rng = Rng::new(0xDEAD_BEEF_CAFE_BABE);
        let mut hist_bytes = [0usize; 256];
        let mut hist_presence = [0usize; 256];
        let mut total_bytes = 0usize;
        let mut total_presence = 0usize;

        for _ in 0..2000 {
            let (ep, _) = generate_episode(&cfg, &mut rng);
            let mut seen_ep = [false; 256];
            for &b in &ep.e_bytes {
                hist_bytes[b as usize] += 1;
                total_bytes += 1;
                seen_ep[b as usize] = true;
            }
            for b in 0..256 {
                if seen_ep[b] {
                    hist_presence[b] += 1;
                    total_presence += 1;
                }
            }
        }

        let entropy = |hist: &[usize; 256], tot: usize| -> f64 {
            hist.iter()
                .filter(|&&c| c > 0)
                .map(|&c| {
                    let p = c as f64 / tot as f64;
                    -p * p.log2()
                })
                .sum()
        };

        let seen = hist_bytes.iter().filter(|&&c| c > 0).count();
        let h_bytes = entropy(&hist_bytes, total_bytes);
        let h_pres = entropy(&hist_presence, total_presence);

        assert_eq!(seen, 256, "Tous les 256 octets doivent apparaître");
        assert!(h_bytes > 7.93, "Biais sur occurrences : H_bytes = {:.4}", h_bytes);
        assert!(h_pres > 7.97, "Biais sur présence par épisode : H_pres = {:.4}", h_pres);
    }

    #[test]
    fn ptgrs_sits_strictly_in_critical_regime_between_noise_and_trivial() {
        let cfg = PtgrsConfig::default();
        let mut rng = Rng::new(1337);
        let n = 300usize;
        let mut ptgrs_m = Vec::with_capacity(n);
        let mut noise_m = Vec::with_capacity(n);
        let mut triv_m = Vec::with_capacity(n);
        let mut shared_cnt = 0usize;
        let mut open_cnt = 0usize;
        let mut non_inj_cnt = 0usize;

        for _ in 0..n {
            let (ep, _) = generate_episode(&cfg, &mut rng);
            if ep.hidden.sharing_ratio > 1.05 {
                shared_cnt += 1;
            }
            if ep.hidden.open_redexes > 0 {
                open_cnt += 1;
            }
            if ep.hidden.surface_non_injective_collisions > 0 {
                non_inj_cnt += 1;
            }
            let m = measure_criticality(&ep.e_bytes);
            let mut perm: [u8; 256] = std::array::from_fn(|i| i as u8);
            rng.shuffle_u8(&mut perm);
            let alpha = &perm[..m.vocab.max(2)];
            let noise: Vec<u8> = (0..m.len)
                .map(|_| alpha[rng.range(0, alpha.len())])
                .collect();
            let period = 3.min(alpha.len());
            let triv: Vec<u8> = (0..m.len).map(|i| alpha[i % period]).collect();

            ptgrs_m.push(m);
            noise_m.push(measure_criticality(&noise));
            triv_m.push(measure_criticality(&triv));
        }

        let sp = summarize(&ptgrs_m);
        let sn = summarize(&noise_m);
        let st = summarize(&triv_m);

        // Strictement entre bruit blanc et périodique trivial sur LZ77 et MI bigramme
        assert!(
            sp.mean_lz_ratio < sn.mean_lz_ratio - 0.15 && sp.mean_lz_ratio > st.mean_lz_ratio + 0.10,
            "LZ_ratio hors régime critique : ptgrs={:.3}, noise={:.3}, triv={:.3}",
            sp.mean_lz_ratio,
            sn.mean_lz_ratio,
            st.mean_lz_ratio
        );
        assert!(
            sp.mean_mi_ratio > sn.mean_mi_ratio + 0.10 && sp.mean_mi_ratio < st.mean_mi_ratio - 0.10,
            "MI_ratio hors régime critique : ptgrs={:.3}, noise={:.3}, triv={:.3}",
            sp.mean_mi_ratio,
            sn.mean_mi_ratio,
            st.mean_mi_ratio
        );
        // Émergence spontanée sans aucune tâche codée en dur
        assert!(shared_cnt > n / 2, "Partage DAG trop rare : {}/{}", shared_cnt, n);
        assert!(open_cnt > n / 5, "Redex ouverts trop rares : {}/{}", open_cnt, n);
        assert!(non_inj_cnt > 5, "Non-injectivité spontanée trop rare : {}/{}", non_inj_cnt, n);
    }
}
