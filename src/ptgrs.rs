use std::collections::{HashMap, HashSet};

// ============================================================================
// PRNG déterministe autonome (SplitMix64, zéro dépendance)
// ============================================================================

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn range(&mut self, lo: usize, hi_excl: usize) -> usize {
        debug_assert!(lo < hi_excl);
        lo + (self.next_u64() as usize % (hi_excl - lo))
    }

    #[inline]
    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }

    /// Normale centrée réduite (Box-Muller) pour l'initialisation de Theta.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    pub fn weighted_pick(&mut self, weights: &[f64]) -> usize {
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

    pub fn shuffle_u8(&mut self, slice: &mut [u8]) {
        for i in (1..slice.len()).rev() {
            let j = self.range(0, i + 1);
            slice.swap(i, j);
        }
    }
}

// ============================================================================
// Épisode brut perceived.eff (seule entrée vue par le chercheur)
// ============================================================================

#[derive(Clone, Debug)]
pub struct Episode {
    pub name: String,
    pub bytes: Vec<u8>,
    /// Contextes locaux d'occurrence [start, end] inclusifs sur `bytes`.
    pub contexts: Vec<(usize, usize)>,
}

pub fn build_even_contexts(l: usize) -> Vec<(usize, usize)> {
    if l == 0 {
        return Vec::new();
    }
    let w = (l / 2).clamp(12, 40).min(l);
    let mid = l.saturating_sub(w) / 2;
    let end = l.saturating_sub(w);
    let mut ctxs = vec![(0, w - 1)];
    if mid > 0 {
        ctxs.push((mid, mid + w - 1));
    }
    if end > mid {
        ctxs.push((end, end + w - 1));
    }
    ctxs
}

/// Applique une bijection arbitraire sur les 256 valeurs d'octets (test tabula rasa).
pub fn permute_episode(ep: &Episode, perm: &[u8; 256]) -> Episode {
    Episode {
        name: ep.name.clone(),
        bytes: ep.bytes.iter().map(|&b| perm[b as usize]).collect(),
        contexts: ep.contexts.clone(),
    }
}

/// Les 3 épisodes post-hoc jamais vus pendant l'entraînement sur PTGRS aveugle.
pub fn zero_shot_episodes() -> Vec<Episode> {
    vec![
        Episode {
            name: "PTGRS-Seq (\"abcdxabcdyabcdz\")".to_string(),
            bytes: b"abcdxabcdyabcdz".to_vec(),
            contexts: vec![(0, 4), (5, 9)],
        },
        Episode {
            name: "PTGRS-Hier (\"(ab)1(cd)2(ab)3(cd)4\")".to_string(),
            bytes: b"(ab)1(cd)2(ab)3(cd)4".to_vec(),
            contexts: vec![(0, 4), (5, 9)],
        },
        Episode {
            name: "PTGRS-Ambig (\"ab1ab2bc3bc4abc5abc6\")".to_string(),
            bytes: b"ab1ab2bc3bc4abc5abc6".to_vec(),
            contexts: vec![(0, 2), (6, 8), (12, 15)],
        },
    ]
}

// ============================================================================
// Générateur PTGRS universel aveugle (zéro tâche, zéro biais ASCII)
// ============================================================================

#[derive(Clone, Debug)]
struct Signature {
    arities: Vec<usize>,
}

#[derive(Clone, Debug)]
enum RhsNode {
    Var(usize),
    App { sym: usize, args: Vec<usize> },
}

#[derive(Clone, Debug)]
struct Rule {
    weight: f64,
    nodes: Vec<RhsNode>,
    root_idx: usize,
}

#[derive(Clone, Debug)]
struct PtgrsSystem {
    sig: Signature,
    rules_by_sym: Vec<Vec<Rule>>,
}

#[derive(Clone, Debug)]
struct TgNode {
    sym: usize,
    args: Vec<usize>,
}

#[derive(Clone, Debug)]
struct TermGraph {
    nodes: Vec<TgNode>,
    root: usize,
}

impl TermGraph {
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

    fn apply_rule(&mut self, redex_id: usize, rule: &Rule) {
        let old_args = self.nodes[redex_id].args.clone();
        let mut mapping: Vec<usize> = Vec::with_capacity(rule.nodes.len());

        for (idx, rnode) in rule.nodes.iter().enumerate() {
            match rnode {
                RhsNode::Var(v) => mapping.push(old_args[*v]),
                RhsNode::App { sym, args } => {
                    let mapped_args: Vec<usize> = args.iter().map(|&a| mapping[a]).collect();
                    if idx == rule.root_idx {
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

#[derive(Clone, Copy)]
enum SerialOrder {
    Prefix,
    Infix,
    Postfix,
}

#[derive(Clone, Copy)]
enum DelimMode {
    None,
    SepOnly,
    WrapOnly,
    WrapAndSep,
}

struct ByteMorphism {
    sym_tokens: Vec<Vec<u8>>,
    order: SerialOrder,
    delim: DelimMode,
    open_byte: u8,
    close_byte: u8,
    sep_byte: u8,
}

impl ByteMorphism {
    fn sample(sig: &Signature, rng: &mut Rng) -> Self {
        let mut perm: [u8; 256] = std::array::from_fn(|i| i as u8);
        rng.shuffle_u8(&mut perm);
        let alpha_size = rng.range(5, 11);
        let alpha = &perm[..alpha_size];

        let mut sym_tokens: Vec<Vec<u8>> = Vec::with_capacity(sig.arities.len());
        for (s, &arity) in sig.arities.iter().enumerate() {
            if s > 0 && rng.bernoulli(0.12) {
                let donor = rng.range(0, s);
                sym_tokens.push(sym_tokens[donor].clone());
                continue;
            }
            let tok_len = if arity == 0 {
                rng.weighted_pick(&[0.55, 0.35, 0.10]) + 1
            } else if rng.bernoulli(0.15) {
                0
            } else {
                rng.weighted_pick(&[0.75, 0.20, 0.05]) + 1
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

        Self {
            sym_tokens,
            order,
            delim,
            open_byte: alpha[rng.range(0, alpha.len())],
            close_byte: alpha[rng.range(0, alpha.len())],
            sep_byte: alpha[rng.range(0, alpha.len())],
        }
    }

    fn serialize(&self, graph: &TermGraph, max_bytes: usize) -> Vec<u8> {
        fn emit(m: &ByteMorphism, g: &TermGraph, u: usize, out: &mut Vec<u8>, max_bytes: usize) {
            if out.len() >= max_bytes {
                return;
            }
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
                return;
            }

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
                        emit(m, g, c, out, max_bytes);
                    }
                }
                SerialOrder::Postfix => {
                    for (i, &c) in node.args.iter().enumerate() {
                        if sep && i > 0 && out.len() < max_bytes {
                            out.push(m.sep_byte);
                        }
                        emit(m, g, c, out, max_bytes);
                    }
                    push_slice(out, tok);
                }
                SerialOrder::Infix => {
                    if node.args.len() == 1 {
                        push_slice(out, tok);
                        emit(m, g, node.args[0], out, max_bytes);
                    } else {
                        for (i, &c) in node.args.iter().enumerate() {
                            if i > 0 {
                                if !tok.is_empty() {
                                    push_slice(out, tok);
                                } else if sep && out.len() < max_bytes {
                                    out.push(m.sep_byte);
                                }
                            }
                            emit(m, g, c, out, max_bytes);
                        }
                    }
                }
            }
            if wrap && out.len() < max_bytes {
                out.push(m.close_byte);
            }
        }

        let mut out = Vec::with_capacity(max_bytes);
        emit(self, graph, graph.root, &mut out, max_bytes);
        out
    }
}

#[derive(Clone, Copy)]
enum RedexStrategy {
    UniformRandom,
    Outermost,
    Innermost,
}

#[derive(Clone, Debug)]
pub struct PtgrsConfig {
    pub min_bytes: usize,
    pub max_bytes: usize,
    pub max_unfolded_nodes: usize,
    pub min_unique_bytes: usize,
}

impl Default for PtgrsConfig {
    fn default() -> Self {
        Self {
            min_bytes: 18,
            max_bytes: 72,
            max_unfolded_nodes: 56,
            min_unique_bytes: 3,
        }
    }
}

fn sample_signature(rng: &mut Rng) -> Signature {
    let n_sym = rng.range(6, 11);
    let mut arities = vec![0, 0, 1, 2];
    for _ in 4..n_sym {
        arities.push(rng.weighted_pick(&[0.25, 0.30, 0.35, 0.10]));
    }
    Signature { arities }
}

fn sample_rule(sig: &Signature, lhs_sym: usize, rng: &mut Rng) -> Rule {
    let lhs_arity = sig.arities[lhs_sym];
    let mut nodes: Vec<RhsNode> = (0..lhs_arity).map(RhsNode::Var).collect();

    if lhs_arity >= 1 && rng.bernoulli(0.06) {
        let pick = rng.range(0, lhs_arity);
        return Rule {
            weight: 0.2 + rng.next_f64(),
            nodes,
            root_idx: pick,
        };
    }

    let n_apps = rng.weighted_pick(&[0.40, 0.40, 0.15, 0.05]) + 1;
    let n_sym = sig.arities.len();
    let const_syms: Vec<usize> = (0..n_sym).filter(|&s| sig.arities[s] == 0).collect();

    for step in 0..n_apps {
        let avail = nodes.len();
        let sym = if avail == 0 {
            const_syms[rng.range(0, const_syms.len())]
        } else if step + 1 == n_apps {
            let mut c = rng.range(0, n_sym);
            if c == lhs_sym && rng.bernoulli(0.75) {
                c = (c + 1 + rng.range(0, n_sym - 1)) % n_sym;
            }
            c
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
        weight: 0.2 + rng.next_f64(),
        nodes,
        root_idx,
    }
}

fn sample_system(rng: &mut Rng) -> PtgrsSystem {
    let sig = sample_signature(rng);
    let n_sym = sig.arities.len();
    let mut rules_by_sym: Vec<Vec<Rule>> = vec![Vec::new(); n_sym];
    let mut active = 0usize;

    for sym in 0..n_sym {
        let p_act = if sig.arities[sym] == 0 { 0.30 } else { 0.65 };
        if rng.bernoulli(p_act) {
            let nr = rng.weighted_pick(&[0.45, 0.40, 0.15]) + 1;
            for _ in 0..nr {
                rules_by_sym[sym].push(sample_rule(&sig, sym, rng));
            }
            active += 1;
        }
    }
    while active < 2 {
        let sym = rng.range(0, n_sym);
        if rules_by_sym[sym].is_empty() {
            rules_by_sym[sym].push(sample_rule(&sig, sym, rng));
            active += 1;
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
        nodes.push(TgNode {
            sym: const_syms[rng.range(0, const_syms.len())],
            args: Vec::new(),
        });
    }

    let n_ops = rng.range(6, 11);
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
                args.push(avail - 1);
            } else if k > 0 && rng.bernoulli(0.16) {
                args.push(args[rng.range(0, k)]);
            } else {
                let hi = if k > 0 && avail > 1 { avail - 1 } else { avail };
                args.push(rng.range(0, hi));
            }
        }
        nodes.push(TgNode { sym, args });
    }
    let root = nodes.len() - 1;
    TermGraph { nodes, root }
}

pub fn generate_ptgrs_episode(cfg: &PtgrsConfig, rng: &mut Rng, id: usize) -> Episode {
    for _ in 0..64 {
        let sys = sample_system(rng);
        let mut graph = sample_seed_graph(&sys, rng);
        let horizon = rng.range(3, 12);
        let strat = match rng.range(0, 3) {
            0 => RedexStrategy::UniformRandom,
            1 => RedexStrategy::Outermost,
            _ => RedexStrategy::Innermost,
        };

        for _ in 0..horizon {
            let reach = graph.reachable_with_depth();
            let redexes: Vec<(usize, usize)> = reach
                .into_iter()
                .filter(|&(u, _)| !sys.rules_by_sym[graph.nodes[u].sym].is_empty())
                .collect();
            if redexes.is_empty() {
                break;
            }
            let redex_id = match strat {
                RedexStrategy::UniformRandom => redexes[rng.range(0, redexes.len())].0,
                RedexStrategy::Outermost => {
                    let md = redexes.iter().map(|&(_, d)| d).min().unwrap();
                    let v: Vec<usize> = redexes
                        .iter()
                        .filter(|&&(_, d)| d == md)
                        .map(|&(u, _)| u)
                        .collect();
                    v[rng.range(0, v.len())]
                }
                RedexStrategy::Innermost => {
                    let md = redexes.iter().map(|&(_, d)| d).max().unwrap();
                    let v: Vec<usize> = redexes
                        .iter()
                        .filter(|&&(_, d)| d == md)
                        .map(|&(u, _)| u)
                        .collect();
                    v[rng.range(0, v.len())]
                }
            };
            let sym = graph.nodes[redex_id].sym;
            let rules = &sys.rules_by_sym[sym];
            let weights: Vec<f64> = rules.iter().map(|r| r.weight).collect();
            let rule = &rules[rng.weighted_pick(&weights)];

            let mut cand = graph.clone();
            cand.apply_rule(redex_id, rule);
            let unf = cand.unfolded_size(cfg.max_unfolded_nodes + 1);
            if unf <= cfg.max_unfolded_nodes && unf >= 3 {
                graph = cand;
            } else {
                break;
            }
        }

        let morph = ByteMorphism::sample(&sys.sig, rng);
        let e_bytes = morph.serialize(&graph, cfg.max_bytes);
        let uniq: HashSet<u8> = e_bytes.iter().copied().collect();
        if e_bytes.len() >= cfg.min_bytes && uniq.len() >= cfg.min_unique_bytes {
            let contexts = build_even_contexts(e_bytes.len());
            return Episode {
                name: format!("PTGRS-train#{}", id),
                bytes: e_bytes,
                contexts,
            };
        }
    }
    unreachable!("Impossible de générer un épisode PTGRS dans le budget")
}
