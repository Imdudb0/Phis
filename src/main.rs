use std::collections::{HashMap, HashSet};

// ============================================================================
// Constantes J_v2 (identiques au banc continu BPTT validé 4/4)
// ============================================================================
const TAU: f64 = 0.50;
const B_OBS_COEFF: f64 = 0.35;
const B_OBS_BASE: f64 = 0.35;
const KAPPA_PHI: f64 = 0.02;
const BETA_VER: f64 = 0.65;
const LAMBDA_REL: f64 = 0.25;
const EPS_REF: f64 = 0.20;
const DELTA_DEP: f64 = 0.35;
const PROP_STEPS: usize = 5;
const MAX_WIN: usize = 10;
const MAX_EXTRACT_NODES: usize = 8;
const EPS: f64 = 1e-12;

// ============================================================================
// PRNG déterministe autonome (SplitMix64)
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
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn range(&mut self, lo: usize, hi_excl: usize) -> usize {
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
// PARTIE 1 : Générateur PTGRS universel aveugle (avec trace d'émission post-hoc)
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
    sym_tokens: Vec<Vec<u8>>,
    order: SerialOrder,
    delim: DelimMode,
    open_byte: u8,
    close_byte: u8,
    sep_byte: u8,
}

/// Trace post-hoc d'une émission complète d'un nœud du DAG et de ses morceaux contigus.
#[derive(Clone, Debug)]
struct EmittedComp {
    start: usize,
    end_excl: usize,
    parts: Vec<(usize, usize)>,
}

impl ByteMorphism {
    fn sample(sig: &Signature, rng: &mut Rng) -> Self {
        let mut perm: [u8; 256] = std::array::from_fn(|i| i as u8);
        rng.shuffle_u8(&mut perm);
        let alpha_size = rng.range(8, 20);
        let alpha = &perm[..alpha_size];

        let mut sym_tokens: Vec<Vec<u8>> = Vec::with_capacity(sig.arities.len());
        for (s, &arity) in sig.arities.iter().enumerate() {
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

        Self {
            sym_tokens,
            order,
            delim,
            open_byte: alpha[rng.range(0, alpha.len())],
            close_byte: alpha[rng.range(0, alpha.len())],
            sep_byte: alpha[rng.range(0, alpha.len())],
        }
    }

    fn serialize(&self, graph: &TermGraph, max_bytes: usize) -> (Vec<u8>, Vec<EmittedComp>) {
        fn emit(
            m: &ByteMorphism,
            g: &TermGraph,
            u: usize,
            out: &mut Vec<u8>,
            comps: &mut Vec<EmittedComp>,
            max_bytes: usize,
        ) -> bool {
            if out.len() >= max_bytes {
                return false;
            }
            let start = out.len();
            let node = &g.nodes[u];
            let tok = &m.sym_tokens[node.sym];
            let mut parts: Vec<(usize, usize)> = Vec::new();
            let mut truncated = false;

            let push_lit = |buf: &mut Vec<u8>, s: &[u8], parts: &mut Vec<(usize, usize)>, trunc: &mut bool| {
                if s.is_empty() {
                    return;
                }
                let p0 = buf.len();
                for &b in s {
                    if buf.len() < max_bytes {
                        buf.push(b);
                    } else {
                        *trunc = true;
                    }
                }
                if buf.len() > p0 {
                    parts.push((p0, buf.len()));
                }
            };

            if node.args.is_empty() {
                push_lit(out, tok, &mut parts, &mut truncated);
            } else {
                let wrap = matches!(m.delim, DelimMode::WrapOnly | DelimMode::WrapAndSep);
                let sep = matches!(m.delim, DelimMode::SepOnly | DelimMode::WrapAndSep);

                if wrap {
                    push_lit(out, &[m.open_byte], &mut parts, &mut truncated);
                }

                match m.order {
                    SerialOrder::Prefix => {
                        push_lit(out, tok, &mut parts, &mut truncated);
                        for (i, &c) in node.args.iter().enumerate() {
                            if sep && i > 0 {
                                push_lit(out, &[m.sep_byte], &mut parts, &mut truncated);
                            }
                            let c0 = out.len();
                            if !emit(m, g, c, out, comps, max_bytes) {
                                truncated = true;
                            }
                            if out.len() > c0 {
                                parts.push((c0, out.len()));
                            }
                        }
                    }
                    SerialOrder::Postfix => {
                        for (i, &c) in node.args.iter().enumerate() {
                            if sep && i > 0 {
                                push_lit(out, &[m.sep_byte], &mut parts, &mut truncated);
                            }
                            let c0 = out.len();
                            if !emit(m, g, c, out, comps, max_bytes) {
                                truncated = true;
                            }
                            if out.len() > c0 {
                                parts.push((c0, out.len()));
                            }
                        }
                        push_lit(out, tok, &mut parts, &mut truncated);
                    }
                    SerialOrder::Infix => {
                        if node.args.len() == 1 {
                            push_lit(out, tok, &mut parts, &mut truncated);
                            let c0 = out.len();
                            if !emit(m, g, node.args[0], out, comps, max_bytes) {
                                truncated = true;
                            }
                            if out.len() > c0 {
                                parts.push((c0, out.len()));
                            }
                        } else {
                            for (i, &c) in node.args.iter().enumerate() {
                                if i > 0 {
                                    if !tok.is_empty() {
                                        push_lit(out, tok, &mut parts, &mut truncated);
                                    } else if sep {
                                        push_lit(out, &[m.sep_byte], &mut parts, &mut truncated);
                                    }
                                }
                                let c0 = out.len();
                                if !emit(m, g, c, out, comps, max_bytes) {
                                    truncated = true;
                                }
                                if out.len() > c0 {
                                    parts.push((c0, out.len()));
                                }
                            }
                        }
                    }
                }

                if wrap {
                    push_lit(out, &[m.close_byte], &mut parts, &mut truncated);
                }
            }

            let end = out.len();
            if !truncated && end > start && parts.len() >= 2 {
                comps.push(EmittedComp {
                    start,
                    end_excl: end,
                    parts,
                });
            }
            !truncated
        }

        let mut out = Vec::with_capacity(max_bytes);
        let mut comps = Vec::new();
        emit(self, graph, graph.root, &mut out, &mut comps, max_bytes);
        (out, comps)
    }
}

#[derive(Clone, Copy)]
enum RedexStrategy {
    UniformRandom,
    Outermost,
    Innermost,
}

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

struct RawPtgrsEpisode {
    e_bytes: Vec<u8>,
    comps: Vec<EmittedComp>,
    rewrites: usize,
}

fn sample_signature(rng: &mut Rng) -> Signature {
    let n_sym = rng.range(6, 13);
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

    let n_apps = rng.weighted_pick(&[0.35, 0.40, 0.20, 0.05]) + 1;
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
                args.push(avail - 1);
            } else if k > 0 && rng.bernoulli(0.16) {
                args.push(args[rng.range(0, k)]);
            } else {
                // Évite l'effet Fibonacci trivial sur k > 0 quand avail > 1
                let hi = if k > 0 && avail > 1 { avail - 1 } else { avail };
                args.push(rng.range(0, hi));
            }
        }
        nodes.push(TgNode { sym, args });
    }
    let root = nodes.len() - 1;
    TermGraph { nodes, root }
}

fn generate_ptgrs_episode(cfg: &PtgrsConfig, rng: &mut Rng) -> RawPtgrsEpisode {
    for _ in 0..64 {
        let sys = sample_system(rng);
        let mut graph = sample_seed_graph(&sys, rng);
        let horizon = rng.range(4, 15);
        let strat = match rng.range(0, 3) {
            0 => RedexStrategy::UniformRandom,
            1 => RedexStrategy::Outermost,
            _ => RedexStrategy::Innermost,
        };

        let mut rewrites = 0usize;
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
                    let v: Vec<usize> = redexes.iter().filter(|&&(_, d)| d == md).map(|&(u, _)| u).collect();
                    v[rng.range(0, v.len())]
                }
                RedexStrategy::Innermost => {
                    let md = redexes.iter().map(|&(_, d)| d).max().unwrap();
                    let v: Vec<usize> = redexes.iter().filter(|&&(_, d)| d == md).map(|&(u, _)| u).collect();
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
                rewrites += 1;
            } else {
                break;
            }
        }

        let morph = ByteMorphism::sample(&sys.sig, rng);
        let (e_bytes, comps) = morph.serialize(&graph, cfg.max_bytes);
        let uniq: HashSet<u8> = e_bytes.iter().copied().collect();
        if e_bytes.len() >= cfg.min_bytes && uniq.len() >= cfg.min_unique_bytes {
            return RawPtgrsEpisode {
                e_bytes,
                comps,
                rewrites,
            };
        }
    }
    unreachable!("Impossible de générer un épisode PTGRS dans le budget")
}

// ============================================================================
// PARTIE 2 : Évaluateur continu J_v2 (exact, O(L^2) via PrefixSum2D)
// ============================================================================

#[inline]
fn relu(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

#[inline]
fn f_sat(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        x * (2.0 - x)
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn phi_gate(phi_s_norm: f64) -> f64 {
    if phi_s_norm <= 0.0 {
        0.0
    } else {
        phi_s_norm / (phi_s_norm + KAPPA_PHI)
    }
}

#[inline]
fn intrinsic_info(p: f64, q: f64) -> f64 {
    if p <= 1e-15 {
        return 0.0;
    }
    let ratio = p / q.max(1e-30);
    if ratio <= 1.0 { 0.0 } else { p * ratio.log2() }
}

#[inline]
fn partition_diff(p: f64, q: f64) -> f64 {
    if p <= 1e-15 {
        return 0.0;
    }
    p * (p / q.max(1e-30)).log2().abs()
}

#[inline]
fn bernoulli_kl(p: f64, q: f64) -> f64 {
    let mut kl = 0.0;
    if p > 1e-15 {
        kl += p * (p / q.max(1e-300)).log2();
    }
    let p0 = 1.0 - p;
    let q0 = 1.0 - q;
    if p0 > 1e-15 {
        kl += p0 * (p0 / q0.max(1e-300)).log2();
    }
    kl.max(0.0)
}

#[inline]
fn soft_or(vals: &[f64]) -> f64 {
    let mut prod = 1.0;
    for &v in vals {
        prod *= (1.0 - v.clamp(0.0, 1.0)).max(0.0);
    }
    (1.0 - prod).clamp(0.0, 1.0)
}

#[derive(Clone, Debug)]
struct Episode {
    bytes: Vec<u8>,
    contexts: Vec<(usize, usize)>,
}

fn build_even_contexts(l: usize) -> Vec<(usize, usize)> {
    let w = (l / 2).clamp(16, 48).min(l);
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

#[derive(Clone, Debug)]
struct SpanMatrix {
    l: usize,
    data: Vec<f64>,
}

impl SpanMatrix {
    fn zeros(l: usize) -> Self {
        Self {
            l,
            data: vec![0.0; l * l],
        }
    }

    #[inline]
    fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.l + j]
    }

    #[inline]
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.l + j] = v;
    }

    #[inline]
    fn add_at(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.l + j] += v;
    }

    fn l1_norm(&self) -> f64 {
        self.data.iter().sum()
    }

    fn diag_l1(&self) -> f64 {
        (0..self.l).map(|i| self.get(i, i)).sum()
    }

    fn p_start(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            let base = i * self.l;
            let mut s = 0.0;
            for j in i..self.l {
                s += self.data[base + j];
            }
            out[i] = s;
        }
        out
    }

    fn p_end(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            let base = i * self.l;
            for j in i..self.l {
                let v = self.data[base + j];
                if v != 0.0 {
                    out[j] += v;
                }
            }
        }
        out
    }

    fn p_cov(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            let base = i * self.l;
            for j in i..self.l {
                let v = self.data[base + j];
                if v > 0.0 {
                    for k in i..=j {
                        out[k] += v;
                    }
                }
            }
        }
        out
    }

    fn p_links(&self) -> Vec<f64> {
        if self.l <= 1 {
            return Vec::new();
        }
        let mut out = vec![0.0; self.l - 1];
        for i in 0..self.l {
            let base = i * self.l;
            for j in (i + 1)..self.l {
                let v = self.data[base + j];
                if v > 0.0 {
                    for p in i..j {
                        out[p] += v;
                    }
                }
            }
        }
        out
    }

    /// Composition exacte (A * J_adj * B) exploitant la parcimonie : O(L^2 + nnz_A * row_nnz_B).
    fn compose_adj(a: &SpanMatrix, b: &SpanMatrix) -> SpanMatrix {
        let l = a.l;
        let mut out = SpanMatrix::zeros(l);
        let mut b_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); l];
        for r in 0..l {
            let base = r * l;
            for c in r..l {
                let v = b.data[base + c];
                if v != 0.0 {
                    b_rows[r].push((c, v));
                }
            }
        }
        for i in 0..l {
            let base = i * l;
            for k in i..l.saturating_sub(1) {
                let aik = a.data[base + k];
                if aik == 0.0 {
                    continue;
                }
                for &(j, bkj) in &b_rows[k + 1] {
                    out.add_at(i, j, aik * bkj);
                }
            }
        }
        out
    }
}

/// Somme préfixe 2D exacte : calcule sub_span_sum et super_span_sum en O(1) par requête (O(L^2) build).
struct PrefixSum2D {
    l: usize,
    p: Vec<f64>,
}

impl PrefixSum2D {
    fn build(s: &SpanMatrix) -> Self {
        let l = s.l;
        let st = l + 1;
        let mut p = vec![0.0; st * st];
        for i in 0..l {
            let mut row_acc = 0.0;
            let s_base = i * l;
            let p_prev = i * st;
            let p_cur = (i + 1) * st;
            for j in 0..l {
                row_acc += s.data[s_base + j];
                p[p_cur + j + 1] = p[p_prev + j + 1] + row_acc;
            }
        }
        Self { l, p }
    }

    #[inline]
    fn rect_sum(&self, r1: usize, r2: usize, c1: usize, c2: usize) -> f64 {
        if r1 > r2 || c1 > c2 || r2 >= self.l || c2 >= self.l {
            return 0.0;
        }
        let st = self.l + 1;
        self.p[(r2 + 1) * st + (c2 + 1)]
            - self.p[r1 * st + (c2 + 1)]
            - self.p[(r2 + 1) * st + c1]
            + self.p[r1 * st + c1]
    }

    #[inline]
    fn sub_span(&self, i: usize, j: usize) -> f64 {
        self.rect_sum(i, j, i, j)
    }

    #[inline]
    fn super_span(&self, i: usize, j: usize) -> f64 {
        self.rect_sum(0, i, j, self.l - 1)
    }
}

#[derive(Clone, Debug)]
struct Node {
    name: String,
    is_obs: bool,
    s_init: SpanMatrix,
}

#[derive(Clone, Debug)]
struct CausalGraph {
    nodes: Vec<Node>,
    k: Vec<Vec<f64>>,
    b: Vec<f64>,
}

impl CausalGraph {
    fn new(nodes: Vec<Node>) -> Self {
        let m = nodes.len();
        Self {
            nodes,
            k: vec![vec![0.0; m]; m],
            b: vec![0.0; m],
        }
    }

    fn edge(&mut self, cause: usize, effect: usize, w: f64) {
        self.k[effect][cause] = w;
    }

    fn bidir(&mut self, a: usize, b: usize, w_ab: f64, w_ba: f64) {
        self.edge(a, b, w_ab);
        self.edge(b, a, w_ba);
    }

    fn set_latent_bias(&mut self, idx: usize, bias: f64) {
        assert!(!self.nodes[idx].is_obs);
        self.b[idx] = bias;
    }

    fn enforce_invariants(&self) {
        for (i, n) in self.nodes.iter().enumerate() {
            if n.is_obs {
                assert!(self.b[i].abs() < 1e-12);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct EvalReport {
    n_nodes: usize,
    n_latents: usize,
    veracity: f64,
    gen_excess: f64,
    phi_s_norm: f64,
    gate_phi: f64,
    phi_2_2: f64,
    phi_sharp: f64,
    r_rel: f64,
    j_v2: f64,
}

#[derive(Clone, Copy)]
enum Transform {
    Id,
    Ref,
    Dep,
    Abs,
}

fn a_eq_bilinear(bytes: &[u8], u: &[f64], v: &[f64]) -> f64 {
    let mut bu = [0.0f64; 256];
    let mut bv = [0.0f64; 256];
    for i in 0..bytes.len() {
        let b = bytes[i] as usize;
        bu[b] += u[i];
        bv[b] += v[i];
    }
    bu.iter().zip(bv.iter()).map(|(x, y)| x * y).sum()
}

fn continuous_purity(bytes: &[u8], p_start: &[f64], p_end: &[f64]) -> f64 {
    let ns: f64 = p_start.iter().sum();
    let ne: f64 = p_end.iter().sum();
    if ns < EPS || ne < EPS {
        return 0.0;
    }
    let ps = (a_eq_bilinear(bytes, p_start, p_start) / (ns * ns + EPS)).clamp(0.0, 1.0);
    let pe = (a_eq_bilinear(bytes, p_end, p_end) / (ne * ne + EPS)).clamp(0.0, 1.0);
    ps * pe
}

fn continuous_context_sim(
    bytes: &[u8],
    start_a: &[f64],
    end_a: &[f64],
    start_b: &[f64],
    end_b: &[f64],
) -> f64 {
    let l = bytes.len();
    let mut la = vec![0.0; l];
    let mut lb = vec![0.0; l];
    for i in 0..l.saturating_sub(1) {
        la[i] = start_a[i + 1];
        lb[i] = start_b[i + 1];
    }
    let bos_a = if l > 0 { start_a[0] } else { 0.0 };
    let bos_b = if l > 0 { start_b[0] } else { 0.0 };
    let dot_l = a_eq_bilinear(bytes, &la, &lb) + bos_a * bos_b;
    let na_l = (a_eq_bilinear(bytes, &la, &la) + bos_a * bos_a).sqrt();
    let nb_l = (a_eq_bilinear(bytes, &lb, &lb) + bos_b * bos_b).sqrt();
    let cos_l = if na_l < EPS || nb_l < EPS { 0.0 } else { (dot_l / (na_l * nb_l)).clamp(0.0, 1.0) };

    let mut ra = vec![0.0; l];
    let mut rb = vec![0.0; l];
    for i in 1..l {
        ra[i] = end_a[i - 1];
        rb[i] = end_b[i - 1];
    }
    let eos_a = if l > 0 { end_a[l - 1] } else { 0.0 };
    let eos_b = if l > 0 { end_b[l - 1] } else { 0.0 };
    let dot_r = a_eq_bilinear(bytes, &ra, &rb) + eos_a * eos_b;
    let na_r = (a_eq_bilinear(bytes, &ra, &ra) + eos_a * eos_a).sqrt();
    let nb_r = (a_eq_bilinear(bytes, &rb, &rb) + eos_b * eos_b).sqrt();
    let cos_r = if na_r < EPS || nb_r < EPS { 0.0 } else { (dot_r / (na_r * nb_r)).clamp(0.0, 1.0) };

    cos_l * cos_r
}

fn v_adj_fwd(end_u: &[f64], start_v: &[f64]) -> f64 {
    let norm_u: f64 = end_u.iter().sum();
    if norm_u < EPS {
        return 0.0;
    }
    let mut dot = 0.0;
    for i in 0..end_u.len().saturating_sub(1) {
        dot += end_u[i] * f_sat(start_v[i + 1]);
    }
    (dot / (norm_u + EPS)).clamp(0.0, 1.0)
}

fn v_adj_bwd(start_u: &[f64], end_v: &[f64]) -> f64 {
    let norm_u: f64 = start_u.iter().sum();
    if norm_u < EPS {
        return 0.0;
    }
    let mut dot = 0.0;
    for i in 1..start_u.len() {
        dot += start_u[i] * f_sat(end_v[i - 1]);
    }
    (dot / (norm_u + EPS)).clamp(0.0, 1.0)
}

fn v_contains_ps(s_u: &SpanMatrix, pref_v: &PrefixSum2D) -> f64 {
    let norm_u = s_u.l1_norm();
    if norm_u < EPS {
        return 0.0;
    }
    let l = s_u.l;
    let mut num = 0.0;
    for i in 0..l {
        let base = i * l;
        for j in i..l {
            let su = s_u.data[base + j];
            if su > 0.0 {
                num += su * f_sat(pref_v.sub_span(i, j));
            }
        }
    }
    (num / (norm_u + EPS)).clamp(0.0, 1.0)
}

fn v_inside_ps(s_u: &SpanMatrix, pref_v: &PrefixSum2D) -> f64 {
    let norm_u = s_u.l1_norm();
    if norm_u < EPS {
        return 0.0;
    }
    let l = s_u.l;
    let mut num = 0.0;
    for i in 0..l {
        let base = i * l;
        for j in i..l {
            let su = s_u.data[base + j];
            if su > 0.0 {
                num += su * f_sat(pref_v.super_span(i, j));
            }
        }
    }
    (num / (norm_u + EPS)).clamp(0.0, 1.0)
}

fn v_exact(s_u: &SpanMatrix, s_v: &SpanMatrix) -> f64 {
    let mut inter = 0.0;
    let mut sum_u = 0.0;
    let mut sum_v = 0.0;
    for idx in 0..s_u.data.len() {
        let a = s_u.data[idx];
        let b = s_v.data[idx];
        inter += a * b;
        sum_u += a;
        sum_v += b;
    }
    let union = (sum_u + sum_v - inter).max(0.0);
    if union < EPS { 0.0 } else { (inter / (union + EPS)).clamp(0.0, 1.0) }
}

fn v_overlap(cov_u: &[f64], cov_v: &[f64]) -> f64 {
    let norm_u: f64 = cov_u.iter().sum();
    if norm_u < EPS {
        return 0.0;
    }
    let dot: f64 = cov_u.iter().zip(cov_v.iter()).map(|(&a, &b)| a * f_sat(b)).sum();
    (dot / (norm_u + EPS)).clamp(0.0, 1.0)
}

fn v_byte_eq(bytes: &[u8], s_u: &SpanMatrix, start_u: &[f64], s_v: &SpanMatrix, start_v: &[f64]) -> f64 {
    let nu = s_u.l1_norm();
    let nv = s_v.l1_norm();
    if nu < EPS || nv < EPS {
        return 0.0;
    }
    let diag_u = (s_u.diag_l1() / (nu + EPS)).clamp(0.0, 1.0);
    let diag_v = (s_v.diag_l1() / (nv + EPS)).clamp(0.0, 1.0);
    let eq = (a_eq_bilinear(bytes, start_u, start_v) / (nu * nv + EPS)).clamp(0.0, 1.0);
    eq * diag_u * diag_v
}

fn cosine_vec(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na < EPS || nb < EPS { 0.0 } else { (dot / (na * nb + EPS)).clamp(0.0, 1.0) }
}

struct ContinuousGrounding {
    spans: Vec<SpanMatrix>,
    p_start: Vec<Vec<f64>>,
    p_end: Vec<Vec<f64>>,
    rho: Vec<f64>,
    tau_pos: Vec<Vec<f64>>,
    tau_neg: Vec<Vec<f64>>,
    edge_err: Vec<Vec<f64>>,
}

fn compute_continuous_grounding(graph: &CausalGraph, ep: &Episode) -> ContinuousGrounding {
    let m = graph.nodes.len();
    let l = ep.bytes.len();

    let mut spans: Vec<SpanMatrix> = graph
        .nodes
        .iter()
        .map(|n| if n.is_obs { n.s_init.clone() } else { SpanMatrix::zeros(l) })
        .collect();
    let mut pi_profile: Vec<Vec<f64>> = vec![vec![0.0; m]; m];
    let mut null_exp: Vec<f64> = vec![0.0; m];
    for i in 0..m {
        if graph.nodes[i].is_obs {
            pi_profile[i][i] = 1.0;
        }
    }

    let mut alpha = vec![vec![0.0; m]; m];
    for h in 0..m {
        for c in 0..m {
            if h != c {
                alpha[h][c] = f_sat(0.5 * (relu(graph.k[h][c]) + relu(graph.k[c][h])));
            }
        }
    }

    for _step in 0..PROP_STEPS {
        let prev_spans = spans.clone();
        let prev_pi = pi_profile.clone();
        let prev_g: Vec<f64> = prev_spans.iter().map(|s| f_sat(s.l1_norm())).collect();
        let prev_start: Vec<Vec<f64>> = prev_spans.iter().map(|s| s.p_start()).collect();
        let prev_end: Vec<Vec<f64>> = prev_spans.iter().map(|s| s.p_end()).collect();

        for h in 0..m {
            if graph.nodes[h].is_obs {
                continue;
            }
            let open_gate = 1.0 - prev_g[h];
            if open_gate < 1e-12 {
                continue;
            }
            let wc: Vec<f64> = (0..m).map(|c| alpha[h][c] * prev_g[c]).collect();
            let d_h: f64 = wc.iter().sum();
            let arity_gate = f_sat(relu(d_h - 1.5) / 0.5);
            if arity_gate < 1e-12 {
                continue;
            }

            let mut a_h = SpanMatrix::zeros(l);
            for c in 0..m {
                if wc[c] > 0.0 {
                    for idx in 0..a_h.data.len() {
                        a_h.data[idx] += wc[c] * prev_spans[c].data[idx];
                    }
                }
            }

            // Opérateur A : chaînes adjacentes continues
            let mut c_k = SpanMatrix::compose_adj(&a_h, &a_h);
            for c in 0..m {
                if wc[c] > 0.0 {
                    let self_c2 = SpanMatrix::compose_adj(&prev_spans[c], &prev_spans[c]);
                    let w2 = wc[c] * wc[c];
                    for idx in 0..c_k.data.len() {
                        c_k.data[idx] = relu(c_k.data[idx] - w2 * self_c2.data[idx]);
                    }
                }
            }
            let mut s_chain = SpanMatrix::zeros(l);
            for k_len in 2..=6usize {
                let w_len = (-12.0 * (d_h - k_len as f64).powi(2)).exp();
                if w_len > 1e-9 {
                    for idx in 0..s_chain.data.len() {
                        s_chain.data[idx] += w_len * c_k.data[idx];
                    }
                }
                if k_len < 6 {
                    c_k = SpanMatrix::compose_adj(&c_k, &a_h);
                }
            }

            // Opérateur B : non-injectivité
            let mut s_eq = SpanMatrix::zeros(l);
            let w_eq_arity = (-12.0 * (d_h - 2.0).powi(2)).exp();
            if w_eq_arity > 1e-9 {
                for c1 in 0..m {
                    if wc[c1] == 0.0 {
                        continue;
                    }
                    for c2 in (c1 + 1)..m {
                        if wc[c2] == 0.0 {
                            continue;
                        }
                        let distinct = 1.0 - cosine_vec(&prev_pi[c1], &prev_pi[c2]);
                        let coef = w_eq_arity * wc[c1] * wc[c2] * distinct;
                        if coef > 1e-12 {
                            for idx in 0..s_eq.data.len() {
                                s_eq.data[idx] +=
                                    coef * prev_spans[c1].data[idx] * prev_spans[c2].data[idx];
                            }
                        }
                    }
                }
            }

            // Opérateur C : classe contextuelle bilatérale
            let mut s_ctx = SpanMatrix::zeros(l);
            let mut pair_w_sum = 0.0;
            let mut ctx_w_sum = 0.0;
            for c1 in 0..m {
                if wc[c1] == 0.0 {
                    continue;
                }
                for c2 in (c1 + 1)..m {
                    if wc[c2] == 0.0 {
                        continue;
                    }
                    let pw = wc[c1] * wc[c2];
                    let csim = continuous_context_sim(
                        &ep.bytes,
                        &prev_start[c1],
                        &prev_end[c1],
                        &prev_start[c2],
                        &prev_end[c2],
                    );
                    let distinct = 1.0 - cosine_vec(&prev_pi[c1], &prev_pi[c2]);
                    pair_w_sum += pw;
                    ctx_w_sum += pw * csim * distinct;
                }
            }
            let mean_ctx = if pair_w_sum > EPS { ctx_w_sum / (pair_w_sum + EPS) } else { 0.0 };
            let ctx_gate = f_sat(relu(mean_ctx - 0.75) / 0.20);
            if ctx_gate > 1e-12 {
                for idx in 0..s_ctx.data.len() {
                    s_ctx.data[idx] = ctx_gate * a_h.data[idx];
                }
            }

            let mut s_cand = SpanMatrix::zeros(l);
            for idx in 0..s_cand.data.len() {
                s_cand.data[idx] =
                    f_sat(arity_gate * (s_chain.data[idx] + s_eq.data[idx] + s_ctx.data[idx]));
            }
            let cand_mass = f_sat(s_cand.l1_norm());
            if cand_mass > 1e-12 {
                // Espérance nulle i.i.d. continue des chaînes (0 pour s_eq et s_ctx)
                let a_mass = a_h.l1_norm();
                let self_sq: f64 = (0..m)
                    .map(|c| {
                        let x = wc[c] * prev_spans[c].l1_norm();
                        x * x
                    })
                    .sum();
                let mut e_null_chain = 0.0;
                for k_len in 2..=6usize {
                    let w_len = (-12.0 * (d_h - k_len as f64).powi(2)).exp();
                    if w_len > 1e-9 {
                        let e_k = if k_len == 2 {
                            relu(a_mass * a_mass - self_sq) / (2.0 * (l as f64).max(1.0))
                        } else {
                            let p_avg = (a_mass / (d_h.max(1.0) * (l as f64).max(1.0))).clamp(0.0, 1.0);
                            (l as f64) * p_avg.powi(k_len as i32)
                        };
                        e_null_chain += w_len * e_k;
                    }
                }
                let m_ch = s_chain.l1_norm();
                let m_tot = m_ch + s_eq.l1_norm() + s_ctx.l1_norm();
                let chain_frac = if m_tot > EPS { m_ch / (m_tot + EPS) } else { 0.0 };
                null_exp[h] += open_gate * cand_mass * chain_frac * e_null_chain;

                for idx in 0..spans[h].data.len() {
                    spans[h].data[idx] = f_sat(spans[h].data[idx] + open_gate * s_cand.data[idx]);
                }
                for c in 0..m {
                    pi_profile[h][c] += open_gate * cand_mass * wc[c];
                }
            }
        }
    }

    let p_start: Vec<Vec<f64>> = spans.iter().map(|s| s.p_start()).collect();
    let p_end: Vec<Vec<f64>> = spans.iter().map(|s| s.p_end()).collect();
    let p_cov: Vec<Vec<f64>> = spans.iter().map(|s| s.p_cov()).collect();
    let prefs: Vec<PrefixSum2D> = spans.iter().map(PrefixSum2D::build).collect();

    let g_node: Vec<f64> = spans.iter().map(|s| f_sat(s.l1_norm())).collect();
    let rho: Vec<f64> = (0..m)
        .map(|i| {
            if graph.nodes[i].is_obs {
                1.0
            } else {
                let cnt = spans[i].l1_norm();
                let base_rec = f_sat(cnt * cnt / 4.0);
                let lift = f_sat(relu(cnt - null_exp[i]) / (0.55 * cnt + EPS));
                base_rec * lift
            }
        })
        .collect();

    let mut tau_pos = vec![vec![1.0; m]; m];
    let mut tau_neg = vec![vec![1.0; m]; m];
    let mut edge_err = vec![vec![0.0; m]; m];

    for eff in 0..m {
        for cause in 0..m {
            let w = graph.k[eff][cause];
            let w_pos = relu(w);
            let w_neg = relu(-w);

            if cause == eff {
                let v_self = v_adj_fwd(&p_end[cause], &p_start[eff]);
                tau_pos[eff][cause] = v_self * rho[cause] * g_node[cause];
                tau_neg[eff][cause] = (1.0 - v_self) * g_node[cause];
            } else {
                let gn_ge = g_node[cause] * g_node[eff];
                let af = v_adj_fwd(&p_end[cause], &p_start[eff]);
                let ab = v_adj_bwd(&p_start[cause], &p_end[eff]);
                let ov = v_overlap(&p_cov[cause], &p_cov[eff]);
                tau_neg[eff][cause] = gn_ge * (1.0 - soft_or(&[ov, af, ab]));

                let obs_c = graph.nodes[cause].is_obs;
                let obs_e = graph.nodes[eff].is_obs;

                let rel_pos = if obs_c && obs_e {
                    let cont = v_contains_ps(&spans[cause], &prefs[eff]);
                    let ins = v_inside_ps(&spans[cause], &prefs[eff]);
                    let beq = v_byte_eq(
                        &ep.bytes,
                        &spans[cause],
                        &p_start[cause],
                        &spans[eff],
                        &p_start[eff],
                    );
                    soft_or(&[af, ab, cont, ins, beq])
                } else {
                    let cont_ce = v_contains_ps(&spans[cause], &prefs[eff]);
                    let cont_ec = v_contains_ps(&spans[eff], &prefs[cause]);
                    let ins_ce = v_inside_ps(&spans[cause], &prefs[eff]);
                    let ins_ec = v_inside_ps(&spans[eff], &prefs[cause]);
                    let eq_sp = v_exact(&spans[cause], &spans[eff]);
                    let is_clone = if !obs_c && !obs_e {
                        cosine_vec(&pi_profile[cause], &pi_profile[eff]) * eq_sp
                    } else {
                        0.0
                    };
                    (1.0 - is_clone)
                        * rho[cause]
                        * rho[eff]
                        * soft_or(&[af, ab, cont_ce, cont_ec, ins_ce, ins_ec, eq_sp])
                };

                tau_pos[eff][cause] = (gn_ge * rel_pos).clamp(0.0, 1.0);
            }

            edge_err[eff][cause] =
                w_pos * (1.0 - tau_pos[eff][cause]) + w_neg * (1.0 - tau_neg[eff][cause]);
        }
    }

    ContinuousGrounding {
        spans,
        p_start,
        p_end,
        rho,
        tau_pos,
        tau_neg,
        edge_err,
    }
}

fn continuous_relational_residual(
    graph: &CausalGraph,
    gr: &ContinuousGrounding,
    ep: &Episode,
) -> f64 {
    let l = ep.bytes.len();
    if l <= 1 {
        return 0.0;
    }
    let m = graph.nodes.len();
    let mut link_support = vec![0.0; l - 1];

    // 1) Support par arêtes vérifiées dans K_EE
    for eff in 0..m {
        if !graph.nodes[eff].is_obs {
            continue;
        }
        for cause in 0..m {
            if !graph.nodes[cause].is_obs || cause == eff {
                continue;
            }
            let w_eff = f_sat(relu(graph.k[eff][cause])) * gr.tau_pos[eff][cause].powi(3);
            if w_eff > 0.0 {
                for p in 0..(l - 1) {
                    link_support[p] += w_eff * gr.p_end[cause][p] * gr.p_start[eff][p + 1];
                }
            }
        }
    }

    // 2) Support par nœuds latents composites récurrents et vérifiés
    for h in 0..m {
        if graph.nodes[h].is_obs || gr.rho[h] < EPS {
            continue;
        }
        let mut w_sum = 0.0;
        let mut w_tau_sum = 0.0;
        for c in 0..m {
            if c == h {
                continue;
            }
            let whc = relu(graph.k[h][c]);
            let wch = relu(graph.k[c][h]);
            w_sum += whc + wch;
            w_tau_sum += whc * gr.tau_pos[h][c] + wch * gr.tau_pos[c][h];
        }
        let avg_tau = if w_sum > EPS { w_tau_sum / (w_sum + EPS) } else { 0.0 };
        let lat_ver = gr.rho[h] * avg_tau.powi(3) * f_sat(w_sum / 2.0);
        if lat_ver > 0.0 {
            let plinks = gr.spans[h].p_links();
            for p in 0..(l - 1) {
                link_support[p] += lat_ver * plinks[p];
            }
        }
    }

    let covered: f64 = link_support
        .iter()
        .map(|&s| 1.0 - (-2.0 * s).exp())
        .sum();
    (1.0 - covered / ((l - 1) as f64)).clamp(0.0, 1.0)
}

// ---------- Noyau IIT exact (identique au banc validé) ----------

#[derive(Clone)]
struct Window {
    is_obs: Vec<bool>,
    k_s: Vec<Vec<f64>>,
    b_s: Vec<f64>,
    err_s: Vec<Vec<f64>>,
    ext_ver_err: f64,
    in_ctx_soft: Vec<f64>,
    obs_just_soft: Vec<f64>,
    obs_target: Vec<bool>,
}

struct Tpm {
    n: usize,
    p_on: Vec<Vec<f64>>,
    pe_unc_node: Vec<f64>,
}

impl Tpm {
    fn build(k_s: &[Vec<f64>], b_s: &[f64]) -> Self {
        let n = b_s.len();
        assert!(n <= MAX_WIN);
        let num_states = 1usize << n;
        let mut p_on = vec![vec![0.0; n]; num_states];
        let mut pe_unc_node = vec![0.0; n];

        for s in 0..num_states {
            for i in 0..n {
                let mut logit = b_s[i];
                for j in 0..n {
                    if ((s >> j) & 1) == 1 {
                        logit += k_s[i][j];
                    }
                }
                let p = sigmoid(logit / TAU);
                p_on[s][i] = p;
                pe_unc_node[i] += p;
            }
        }
        let inv = 1.0 / (num_states as f64);
        for v in &mut pe_unc_node {
            *v *= inv;
        }
        Self { n, p_on, pe_unc_node }
    }

    #[inline]
    fn node_prob(&self, s: usize, i: usize, target_bit: usize) -> f64 {
        let p = self.p_on[s][i];
        if target_bit == 1 { p } else { 1.0 - p }
    }

    #[inline]
    fn state_prob(&self, s: usize, s_next: usize) -> f64 {
        let mut prod = 1.0;
        for i in 0..self.n {
            prod *= self.node_prob(s, i, (s_next >> i) & 1);
        }
        prod
    }
}

fn infer_latent_state(win: &Window, tpm: &Tpm) -> (usize, f64) {
    let obs_indices: Vec<usize> = (0..tpm.n).filter(|&i| win.is_obs[i]).collect();
    let lat_indices: Vec<usize> = (0..tpm.n).filter(|&i| !win.is_obs[i]).collect();
    if obs_indices.is_empty() {
        return (0, 0.0);
    }

    let mut base_obs_state = 0usize;
    let mut ctx_mass = 0.0;
    for &i in &obs_indices {
        ctx_mass += win.in_ctx_soft[i];
        if win.obs_target[i] {
            base_obs_state |= 1 << i;
        }
    }

    let mut best_state = base_obs_state;
    let mut best_self_prob = -1.0f64;
    let num_lat = 1usize << lat_indices.len();
    for h_bits in 0..num_lat {
        let mut s = base_obs_state;
        for (bp, &node_i) in lat_indices.iter().enumerate() {
            if ((h_bits >> bp) & 1) == 1 {
                s |= 1 << node_i;
            }
        }
        let sp = tpm.state_prob(s, s);
        if sp > best_self_prob {
            best_self_prob = sp;
            best_state = s;
        }
    }

    if ctx_mass < 1e-9 {
        return (best_state, 0.0);
    }

    let mut prod = 1.0;
    for &i in &obs_indices {
        let c = win.in_ctx_soft[i];
        let j = win.obs_just_soft[i];
        let p_i = c * (j * tpm.node_prob(best_state, i, 1))
            + (1.0 - c) * tpm.node_prob(best_state, i, 0);
        prod *= p_i;
    }
    let geo = prod.powf(1.0 / (obs_indices.len() as f64));
    let g_excess = ((geo - 0.5).max(0.0) * 2.0).clamp(0.0, 1.0);
    (best_state, g_excess)
}

fn exact_phi_s_norm(tpm: &Tpm, s_star: usize) -> f64 {
    let n = tpm.n;
    if n < 2 {
        return 0.0;
    }
    let num_states = 1usize << n;
    let full_mask = num_states - 1;

    let mut col_star = vec![0.0; num_states];
    let mut col_sum = 0.0;
    for s_past in 0..num_states {
        let p = tpm.state_prob(s_past, s_star);
        col_star[s_past] = p;
        col_sum += p;
    }
    let pc_star: Vec<f64> = col_star.iter().map(|&p| p / col_sum.max(1e-300)).collect();

    let mut p_hit_star = vec![vec![0.0; n]; num_states];
    for s in 0..num_states {
        for i in 0..n {
            p_hit_star[s][i] = tpm.node_prob(s, i, (s_star >> i) & 1);
        }
    }

    let marg_table = |src_mask: usize, i: usize| -> Vec<f64> {
        let keep_mask = full_mask ^ src_mask;
        let mut sums = vec![0.0; num_states];
        let mut counts = vec![0u32; num_states];
        for s in 0..num_states {
            let key = s & keep_mask;
            sums[key] += p_hit_star[s][i];
            counts[key] += 1;
        }
        let mut out = vec![0.0; num_states];
        for s in 0..num_states {
            let key = s & keep_mask;
            out[s] = sums[key] / (counts[key] as f64);
        }
        out
    };

    let marg_on_star = |src_mask: usize, i: usize| -> f64 {
        let keep_mask = full_mask ^ src_mask;
        let fixed_bits = s_star & keep_mask;
        let mut sum = 0.0;
        let mut cnt = 0u32;
        for s in 0..num_states {
            if (s & keep_mask) == fixed_bits {
                sum += tpm.p_on[s][i];
                cnt += 1;
            }
        }
        sum / (cnt as f64)
    };

    let mut min_phi_norm = f64::INFINITY;

    for mask_a in (1..full_mask).step_by(2) {
        let mask_b = full_mask ^ mask_a;
        let size_a = mask_a.count_ones() as usize;
        let size_b = mask_b.count_ones() as usize;
        let cap_uni = size_a.min(size_b) as f64;
        let cap_bi = 2.0 * cap_uni;

        let mut marg_on_b = vec![0.0; n];
        let mut marg_on_a = vec![0.0; n];
        let mut marg_st_b: Vec<Option<Vec<f64>>> = vec![None; n];
        let mut marg_st_a: Vec<Option<Vec<f64>>> = vec![None; n];

        for i in 0..n {
            if ((mask_b >> i) & 1) == 1 {
                marg_on_b[i] = marg_on_star(mask_a, i);
                marg_st_b[i] = Some(marg_table(mask_a, i));
            } else {
                marg_on_a[i] = marg_on_star(mask_b, i);
                marg_st_a[i] = Some(marg_table(mask_b, i));
            }
        }

        for cut_type in 0..3 {
            let cap = if cut_type == 2 { cap_bi } else { cap_uni };

            let mut phi_e = 0.0;
            for i in 0..n {
                let in_b = ((mask_b >> i) & 1) == 1;
                let use_marg = (cut_type == 0 && in_b)
                    || (cut_type == 1 && !in_b)
                    || (cut_type == 2);
                if use_marg {
                    let q = if in_b { marg_on_b[i] } else { marg_on_a[i] };
                    phi_e += bernoulli_kl(tpm.p_on[s_star][i], q);
                }
            }

            let mut denom = 0.0;
            let mut cross = 0.0;
            for s_past in 0..num_states {
                let mut prod = 1.0;
                for i in 0..n {
                    let in_b = ((mask_b >> i) & 1) == 1;
                    let use_marg = (cut_type == 0 && in_b)
                        || (cut_type == 1 && !in_b)
                        || (cut_type == 2);
                    let p = if use_marg {
                        if in_b {
                            marg_st_b[i].as_ref().unwrap()[s_past]
                        } else {
                            marg_st_a[i].as_ref().unwrap()[s_past]
                        }
                    } else {
                        p_hit_star[s_past][i]
                    };
                    prod *= p;
                }
                denom += prod;
                let pc = pc_star[s_past];
                if pc > 1e-15 {
                    cross += pc * (pc / prod.max(1e-300)).log2();
                }
            }
            let phi_c = (cross + denom.max(1e-300).log2()).max(0.0);
            let phi_norm = phi_e.min(phi_c) / cap;
            if phi_norm < min_phi_norm {
                min_phi_norm = phi_norm;
            }
        }
    }
    min_phi_norm
}

fn exact_phi_2_2(tpm: &Tpm, s_star: usize) -> f64 {
    let n = tpm.n;
    let num_states = 1usize << n;

    let mut subsets: Vec<Vec<usize>> = Vec::with_capacity(n + n * (n - 1) / 2);
    for i in 0..n {
        subsets.push(vec![i]);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            subsets.push(vec![i, j]);
        }
    }
    let k_sub = subsets.len();

    let mut pe_node_given_m = vec![vec![0.0; n]; k_sub];
    for (mi, mech) in subsets.iter().enumerate() {
        let mut mask = 0usize;
        let mut target = 0usize;
        for &u in mech {
            mask |= 1 << u;
            if ((s_star >> u) & 1) == 1 {
                target |= 1 << u;
            }
        }
        let mut cnt = 0usize;
        for s in 0..num_states {
            if (s & mask) == target {
                cnt += 1;
                for j in 0..n {
                    pe_node_given_m[mi][j] += tpm.p_on[s][j];
                }
            }
        }
        let inv = 1.0 / (cnt as f64);
        for j in 0..n {
            pe_node_given_m[mi][j] *= inv;
        }
    }

    let mut pm_given_z: Vec<Vec<Vec<f64>>> = Vec::with_capacity(k_sub);
    for z in &subsets {
        let z_states = 1usize << z.len();
        let mut table = vec![vec![0.0; n]; z_states];
        let mut mask = 0usize;
        for &u in z {
            mask |= 1 << u;
        }
        for zv in 0..z_states {
            let mut target = 0usize;
            for (bp, &u) in z.iter().enumerate() {
                if ((zv >> bp) & 1) == 1 {
                    target |= 1 << u;
                }
            }
            let mut cnt = 0usize;
            for s in 0..num_states {
                if (s & mask) == target {
                    cnt += 1;
                    for i in 0..n {
                        table[zv][i] += tpm.node_prob(s, i, (s_star >> i) & 1);
                    }
                }
            }
            let inv = 1.0 / (cnt as f64);
            for i in 0..n {
                table[zv][i] *= inv;
            }
        }
        pm_given_z.push(table);
    }

    let pe_dist = |mi_opt: Option<usize>, z: &[usize]| -> Vec<f64> {
        let z_states = 1usize << z.len();
        let mut dist = vec![1.0; z_states];
        for zv in 0..z_states {
            let mut prod = 1.0;
            for (bp, &j) in z.iter().enumerate() {
                let p1 = match mi_opt {
                    Some(mi) => pe_node_given_m[mi][j],
                    None => tpm.pe_unc_node[j],
                };
                prod *= if ((zv >> bp) & 1) == 1 { p1 } else { 1.0 - p1 };
            }
            dist[zv] = prod;
        }
        dist
    };

    let pc_dist = |mech: &[usize], zi: usize| -> Vec<f64> {
        let z_states = pm_given_z[zi].len();
        if mech.is_empty() {
            return vec![1.0 / (z_states as f64); z_states];
        }
        let mut unnorm = vec![1.0; z_states];
        let mut sum = 0.0;
        for zv in 0..z_states {
            let mut prod = 1.0;
            for &i in mech {
                prod *= pm_given_z[zi][zv][i];
            }
            unnorm[zv] = prod;
            sum += prod;
        }
        for v in &mut unnorm {
            *v /= sum.max(1e-30);
        }
        unnorm
    };

    let mut total_phi_2_2 = 0.0;
    for (mi, mech) in subsets.iter().enumerate() {
        let mut best_phi_e = 0.0f64;
        let mut best_phi_c = 0.0f64;

        for (zi, z) in subsets.iter().enumerate() {
            let z_states = 1usize << z.len();

            let pe = pe_dist(Some(mi), z);
            let pe_u = pe_dist(None, z);
            let mut ze_star = 0usize;
            let mut best_ii = -1.0;
            for zv in 0..z_states {
                let ii = intrinsic_info(pe[zv], pe_u[zv]);
                if ii > best_ii {
                    best_ii = ii;
                    ze_star = zv;
                }
            }
            let pe_star = pe[ze_star];
            let phi_e_mz = match (mech.len(), z.len()) {
                (1, 1) => partition_diff(pe_star, pe_u[ze_star]),
                (1, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let c1 = partition_diff(pe_star, pe_dist(None, &[z[0]])[b0] * pe_dist(None, &[z[1]])[b1]) / 2.0;
                    let c2 = partition_diff(pe_star, pe_dist(Some(mi), &[z[0]])[b0] * pe_dist(None, &[z[1]])[b1]);
                    let c3 = partition_diff(pe_star, pe_dist(None, &[z[0]])[b0] * pe_dist(Some(mi), &[z[1]])[b1]);
                    c1.min(c2).min(c3)
                }
                (2, 1) => {
                    let c1 = partition_diff(pe_star, pe_u[ze_star]);
                    let c2 = partition_diff(pe_star, pe_dist(Some(mech[0]), z)[ze_star]);
                    let c3 = partition_diff(pe_star, pe_dist(Some(mech[1]), z)[ze_star]);
                    c1.min(c2).min(c3)
                }
                (2, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let (m0, m1, z0, z1) = (mech[0], mech[1], z[0], z[1]);
                    [
                        (pe_u[ze_star], 2.0),
                        (pe_dist(Some(m0), &[z0])[b0] * pe_dist(Some(m1), &[z1])[b1], 2.0),
                        (pe_dist(Some(m0), &[z1])[b1] * pe_dist(Some(m1), &[z0])[b0], 2.0),
                        (pe_dist(Some(m0), z)[ze_star], 2.0),
                        (pe_dist(Some(m1), z)[ze_star], 2.0),
                        (pe_dist(Some(mi), &[z0])[b0] * pe_dist(None, &[z1])[b1], 1.0),
                        (pe_dist(None, &[z0])[b0] * pe_dist(Some(mi), &[z1])[b1], 1.0),
                    ]
                    .iter()
                    .map(|&(q, cap)| partition_diff(pe_star, q) / cap)
                    .fold(f64::INFINITY, f64::min)
                }
                _ => unreachable!(),
            };
            best_phi_e = best_phi_e.max(phi_e_mz);

            let pc = pc_dist(mech, zi);
            let pc_u = 1.0 / (z_states as f64);
            let mut zc_star = 0usize;
            let mut best_ii_c = -1.0;
            for zv in 0..z_states {
                let ii = intrinsic_info(pc[zv], pc_u);
                if ii > best_ii_c {
                    best_ii_c = ii;
                    zc_star = zv;
                }
            }
            let pc_star = pc[zc_star];
            let phi_c_mz = match (mech.len(), z.len()) {
                (1, 1) => partition_diff(pc_star, pc_u),
                (1, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let c1 = partition_diff(pc_star, 0.25) / 2.0;
                    let c2 = partition_diff(pc_star, pc_dist(mech, z[0])[b0] * 0.5);
                    let c3 = partition_diff(pc_star, 0.5 * pc_dist(mech, z[1])[b1]);
                    c1.min(c2).min(c3)
                }
                (2, 1) => {
                    let c1 = partition_diff(pc_star, 0.5);
                    let c2 = partition_diff(pc_star, pc_dist(&[mech[0]], zi)[zc_star]);
                    let c3 = partition_diff(pc_star, pc_dist(&[mech[1]], zi)[zc_star]);
                    c1.min(c2).min(c3)
                }
                (2, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let (m0, m1, z0, z1) = (&[mech[0]], &[mech[1]], z[0], z[1]);
                    [
                        (0.25, 2.0),
                        (pc_dist(m0, z0)[b0] * pc_dist(m1, z1)[b1], 2.0),
                        (pc_dist(m0, z1)[b1] * pc_dist(m1, z0)[b0], 2.0),
                        (pc_dist(m0, zi)[zc_star], 2.0),
                        (pc_dist(m1, zi)[zc_star], 2.0),
                        (pc_dist(mech, z0)[b0] * 0.5, 1.0),
                        (0.5 * pc_dist(mech, z1)[b1], 1.0),
                    ]
                    .iter()
                    .map(|&(q, cap)| partition_diff(pc_star, q) / cap)
                    .fold(f64::INFINITY, f64::min)
                }
                _ => unreachable!(),
            };
            best_phi_c = best_phi_c.max(phi_c_mz);
        }
        total_phi_2_2 += best_phi_c.min(best_phi_e);
    }
    total_phi_2_2
}

fn continuous_in_context(s_m: &SpanMatrix, ctx: (usize, usize)) -> f64 {
    let mut mass = 0.0;
    let hi = ctx.1.min(s_m.l.saturating_sub(1));
    for i in ctx.0..=hi {
        let base = i * s_m.l;
        for j in i..=hi {
            mass += s_m.data[base + j];
        }
    }
    f_sat(mass)
}

fn build_window(
    graph: &CausalGraph,
    gr: &ContinuousGrounding,
    ep: &Episode,
    idxs: &[usize],
    ctx: (usize, usize),
) -> Window {
    let n = idxs.len();
    let m = graph.nodes.len();
    let mut in_win = vec![false; m];
    for &gi in idxs {
        in_win[gi] = true;
    }

    let mut k_s = vec![vec![0.0; n]; n];
    let mut b_s = vec![0.0; n];
    let mut err_s = vec![vec![0.0; n]; n];
    let mut is_obs = vec![false; n];
    let mut in_ctx_soft = vec![0.0; n];
    let mut obs_just_soft = vec![0.0; n];
    let mut obs_target = vec![false; n];
    let mut ext_ver_err = 0.0;

    for (li, &gi) in idxs.iter().enumerate() {
        is_obs[li] = graph.nodes[gi].is_obs;
        in_ctx_soft[li] = continuous_in_context(&gr.spans[gi], ctx);

        if is_obs[li] {
            let pos_in: f64 = idxs.iter().map(|&gj| relu(graph.k[gi][gj])).sum();
            b_s[li] = -B_OBS_COEFF * pos_in - B_OBS_BASE;

            let purity = continuous_purity(&ep.bytes, &gr.p_start[gi], &gr.p_end[gi]);
            let verified_in: f64 = (0..m)
                .filter(|&gj| gj != gi)
                .map(|gj| {
                    relu(graph.k[gi][gj]) * gr.tau_pos[gi][gj]
                        + relu(-graph.k[gi][gj]) * gr.tau_neg[gi][gj]
                })
                .sum();
            obs_just_soft[li] = purity * f_sat(verified_in);
            obs_target[li] = (in_ctx_soft[li] * obs_just_soft[li]) > 0.5;
        } else {
            let mut ext_bias = graph.b[gi];
            for gj in 0..m {
                if !in_win[gj] {
                    ext_bias += graph.k[gi][gj] * continuous_in_context(&gr.spans[gj], ctx);
                }
            }
            b_s[li] = ext_bias;
        }

        for gj in 0..m {
            if !in_win[gj] {
                ext_ver_err += gr.edge_err[gi][gj] + gr.edge_err[gj][gi];
            }
        }

        for (lj, &gj) in idxs.iter().enumerate() {
            k_s[li][lj] = graph.k[gi][gj];
            err_s[li][lj] = gr.edge_err[gi][gj];
        }
    }

    Window {
        is_obs,
        k_s,
        b_s,
        err_s,
        ext_ver_err,
        in_ctx_soft,
        obs_just_soft,
        obs_target,
    }
}

fn apply_transform(win: &Window, tr: Transform) -> Window {
    let n = win.is_obs.len();
    match tr {
        Transform::Id => win.clone(),
        Transform::Ref => {
            let mut out = win.clone();
            for i in 0..n {
                for j in 0..n {
                    out.k_s[i][j] *= 1.0 - EPS_REF;
                    out.err_s[i][j] *= 1.0 - EPS_REF;
                }
            }
            out.ext_ver_err *= 1.0 - EPS_REF;
            out
        }
        Transform::Dep => {
            let mut out = win.clone();
            for i in 0..n {
                if !out.is_obs[i] {
                    out.b_s[i] += if i % 2 == 0 { -DELTA_DEP } else { DELTA_DEP };
                }
            }
            out
        }
        Transform::Abs => {
            let obs_idxs: Vec<usize> = (0..n).filter(|&i| win.is_obs[i]).collect();
            if obs_idxs.len() < 3 {
                return win.clone();
            }
            let drop_i = *obs_idxs
                .iter()
                .min_by(|&&a, &&b| {
                    let deg = |u: usize| -> f64 {
                        (0..n)
                            .map(|v| {
                                (win.k_s[u][v].abs() - win.err_s[u][v]).max(0.0)
                                    + (win.k_s[v][u].abs() - win.err_s[v][u]).max(0.0)
                            })
                            .sum()
                    };
                    deg(a).partial_cmp(&deg(b)).unwrap()
                })
                .unwrap();

            let keep: Vec<usize> = (0..n).filter(|&i| i != drop_i).collect();
            let nk = keep.len();
            let mut k_s = vec![vec![0.0; nk]; nk];
            let mut err_s = vec![vec![0.0; nk]; nk];
            let mut b_s = vec![0.0; nk];
            let mut is_obs = vec![false; nk];
            let mut in_ctx_soft = vec![0.0; nk];
            let mut obs_just_soft = vec![0.0; nk];
            let mut obs_target = vec![false; nk];

            for (ni, &oi) in keep.iter().enumerate() {
                is_obs[ni] = win.is_obs[oi];
                in_ctx_soft[ni] = win.in_ctx_soft[oi];
                obs_just_soft[ni] = win.obs_just_soft[oi];
                obs_target[ni] = win.obs_target[oi];
                b_s[ni] = win.b_s[oi] + 0.5 * win.k_s[oi][drop_i];
                for (nj, &oj) in keep.iter().enumerate() {
                    k_s[ni][nj] = win.k_s[oi][oj];
                    err_s[ni][nj] = win.err_s[oi][oj];
                }
            }
            Window {
                is_obs,
                k_s,
                b_s,
                err_s,
                ext_ver_err: win.ext_ver_err,
                in_ctx_soft,
                obs_just_soft,
                obs_target,
            }
        }
    }
}

fn eval_single_window(win: &Window) -> (f64, f64, f64, f64, f64, f64) {
    let n = win.is_obs.len();
    let mut err_sum = win.ext_ver_err;
    for i in 0..n {
        for j in 0..n {
            err_sum += win.err_s[i][j];
        }
    }
    let veracity = (-BETA_VER * err_sum).exp();
    let tpm = Tpm::build(&win.k_s, &win.b_s);
    let (s_star, g_excess) = infer_latent_state(win, &tpm);
    let phi_s = exact_phi_s_norm(&tpm, s_star);
    let gate = phi_gate(phi_s);
    let phi_22 = exact_phi_2_2(&tpm, s_star);
    let score = veracity * g_excess * gate * phi_22;
    (veracity, g_excess, phi_s, gate, phi_22, score)
}

fn evaluate_graph(graph: &CausalGraph, ep: &Episode) -> EvalReport {
    graph.enforce_invariants();
    let m = graph.nodes.len();
    let n_latents = graph.nodes.iter().filter(|n| !n.is_obs).count();
    if m < 2 {
        return EvalReport {
            n_nodes: m,
            n_latents,
            veracity: 1.0,
            gen_excess: 0.0,
            phi_s_norm: 0.0,
            gate_phi: 0.0,
            phi_2_2: 0.0,
            phi_sharp: 0.0,
            r_rel: 1.0,
            j_v2: -LAMBDA_REL,
        };
    }

    let gr = compute_continuous_grounding(graph, ep);
    let w_idxs: Vec<usize> = (0..m.min(MAX_WIN)).collect();

    let mut sum_v = 0.0;
    let mut sum_g = 0.0;
    let mut sum_ps = 0.0;
    let mut sum_gate = 0.0;
    let mut sum_p22 = 0.0;
    let mut sum_phi_sharp = 0.0;
    let transforms = [Transform::Id, Transform::Ref, Transform::Dep, Transform::Abs];

    for &ctx in &ep.contexts {
        let base_win = build_window(graph, &gr, ep, &w_idxs, ctx);
        let mut min_score = f64::INFINITY;
        let mut best_m = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &tr in &transforms {
            let tw = apply_transform(&base_win, tr);
            let (v, g, ps, gt, p22, sc) = eval_single_window(&tw);
            if sc < min_score {
                min_score = sc;
                best_m = (v, g, ps, gt, p22);
            }
        }
        sum_v += best_m.0;
        sum_g += best_m.1;
        sum_ps += best_m.2;
        sum_gate += best_m.3;
        sum_p22 += best_m.4;
        sum_phi_sharp += min_score;
    }

    let denom = ep.contexts.len().max(1) as f64;
    let phi_sharp = sum_phi_sharp / denom;
    let r_rel = continuous_relational_residual(graph, &gr, ep);
    let j_v2 = (1.0 - r_rel) * phi_sharp - LAMBDA_REL * r_rel;

    EvalReport {
        n_nodes: m,
        n_latents,
        veracity: sum_v / denom,
        gen_excess: sum_g / denom,
        phi_s_norm: sum_ps / denom,
        gate_phi: sum_gate / denom,
        phi_2_2: sum_p22 / denom,
        phi_sharp,
        r_rel,
        j_v2,
    }
}

// ============================================================================
// PARTIE 3 : Constructeur symétrique de graphes causaux (PTGRS vs Bruit blanc)
// ============================================================================

fn count_occurrences(bytes: &[u8], pat: &[u8]) -> usize {
    if pat.is_empty() || pat.len() > bytes.len() {
        return 0;
    }
    let mut c = 0;
    for i in 0..=bytes.len() - pat.len() {
        if &bytes[i..i + pat.len()] == pat {
            c += 1;
        }
    }
    c
}

fn obs_node_from_slice(name: String, bytes: &[u8], pat: &[u8]) -> Node {
    let l = bytes.len();
    let mut s = SpanMatrix::zeros(l);
    if !pat.is_empty() && pat.len() <= l {
        for i in 0..=l - pat.len() {
            if &bytes[i..i + pat.len()] == pat {
                s.set(i, i + pat.len() - 1, 1.0);
            }
        }
    }
    Node {
        name,
        is_obs: true,
        s_init: s,
    }
}

fn make_pavage(bytes: &[u8]) -> CausalGraph {
    let mut uniq: Vec<u8> = Vec::new();
    for &b in bytes {
        if !uniq.contains(&b) {
            uniq.push(b);
        }
    }
    let nodes: Vec<Node> = uniq
        .into_iter()
        .take(MAX_EXTRACT_NODES)
        .map(|b| obs_node_from_slice(format!("b_{:02x}", b), bytes, &[b]))
        .collect();
    CausalGraph::new(nodes)
}

fn make_bloc_dense(base: &CausalGraph) -> CausalGraph {
    let mut g = CausalGraph::new(base.nodes.clone());
    let m = g.nodes.len();
    for i in 0..m {
        for j in 0..m {
            if i != j {
                g.k[i][j] = 1.8;
            }
        }
        if !g.nodes[i].is_obs {
            g.b[i] = -1.0;
        }
    }
    g
}

/// Construit une hiérarchie causale compacte (<= MAX_EXTRACT_NODES) à partir d'un catalogue
/// de règles binaires `parent -> (left, right)` strictement récurrentes (>= 2 occurrences).
/// Utilisé de façon IDENTIQUE pour H_ptgrs (règles issues du DAG caché) et H_noise_hier (règles empiriques).
fn build_hierarchy_from_rules(
    bytes: &[u8],
    rules: &HashMap<Vec<u8>, (Vec<u8>, Vec<u8>)>,
) -> CausalGraph {
    if rules.is_empty() {
        return make_pavage(bytes);
    }

    let l = bytes.len();
    let mut best_plan: Option<(usize, usize, Vec<Vec<u8>>, Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>)> = None;

    // Essaie chaque règle candidate comme racine et développe récursivement jusqu'à MAX_EXTRACT_NODES
    let mut roots: Vec<&Vec<u8>> = rules.keys().collect();
    roots.sort_by(|a, b| {
        let sa = count_occurrences(bytes, a) * a.len();
        let sb = count_occurrences(bytes, b) * b.len();
        sb.cmp(&sa)
    });

    for root in roots.into_iter().take(48) {
        let mut latents: Vec<Vec<u8>> = Vec::new();
        let mut leaves: Vec<Vec<u8>> = vec![root.clone()];
        let mut active_rules: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();

        loop {
            // Choisit la feuille la plus longue qui possède une règle sans dépasser le budget
            let mut best_expand: Option<(usize, Vec<u8>, Vec<u8>)> = None;
            for (idx, leaf) in leaves.iter().enumerate() {
                if let Some((left, right)) = rules.get(leaf) {
                    let mut new_leaves: HashSet<Vec<u8>> = leaves
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != idx)
                        .map(|(_, v)| v.clone())
                        .collect();
                    if !latents.contains(left) {
                        new_leaves.insert(left.clone());
                    }
                    if !latents.contains(right) {
                        new_leaves.insert(right.clone());
                    }
                    let total_after = latents.len() + 1 + new_leaves.len();
                    if total_after <= MAX_EXTRACT_NODES {
                        let better = match &best_expand {
                            None => true,
                            Some((prev_idx, _, _)) => leaf.len() > leaves[*prev_idx].len(),
                        };
                        if better {
                            best_expand = Some((idx, left.clone(), right.clone()));
                        }
                    }
                }
            }

            if let Some((idx, left, right)) = best_expand {
                let parent = leaves.remove(idx);
                latents.push(parent.clone());
                active_rules.push((parent, left.clone(), right.clone()));
                if !latents.contains(&left) && !leaves.contains(&left) {
                    leaves.push(left);
                }
                if !latents.contains(&right) && !leaves.contains(&right) {
                    leaves.push(right);
                }
            } else {
                break;
            }
        }

        if latents.is_empty() || leaves.len() < 2 {
            continue;
        }

        // Score de couverture brute en liaisons adjacentes dans `bytes` + profondeur
        let mut cov = vec![false; l.saturating_sub(1)];
        for h_pat in &latents {
            if h_pat.len() >= 2 && h_pat.len() <= l {
                for i in 0..=l - h_pat.len() {
                    if &bytes[i..i + h_pat.len()] == h_pat.as_slice() {
                        for p in i..(i + h_pat.len() - 1) {
                            cov[p] = true;
                        }
                    }
                }
            }
        }
        let cov_links = cov.iter().filter(|&&x| x).count();
        let depth_score = latents.len();

        let is_better = match &best_plan {
            None => true,
            Some((bc, bd, _, _)) => (cov_links, depth_score) > (*bc, *bd),
        };
        if is_better {
            best_plan = Some((cov_links, depth_score, leaves, active_rules));
        }
    }

    let Some((_, _, leaves, active_rules)) = best_plan else {
        return make_pavage(bytes);
    };

    // Assemble le CausalGraph : V_E = leaves, V_H = parents (ordre bottom-up par longueur)
    let mut nodes: Vec<Node> = Vec::new();
    let mut idx_of: HashMap<Vec<u8>, usize> = HashMap::new();

    for (i, pat) in leaves.iter().enumerate() {
        idx_of.insert(pat.clone(), nodes.len());
        nodes.push(obs_node_from_slice(format!("e{}", i), bytes, pat));
    }
    let mut sorted_rules = active_rules;
    sorted_rules.sort_by_key(|(p, _, _)| p.len());
    for (i, (parent, _, _)) in sorted_rules.iter().enumerate() {
        idx_of.insert(parent.clone(), nodes.len());
        nodes.push(Node {
            name: format!("h{}", i),
            is_obs: false,
            s_init: SpanMatrix::zeros(l),
        });
    }

    let mut g = CausalGraph::new(nodes);

    // Câblage asymétrique identique pour PTGRS et bruit blanc (règles ET + K_EE si vrai)
    for (parent, left, right) in &sorted_rules {
        let hp = idx_of[parent];
        let cl = idx_of[left];
        let cr = idx_of[right];
        g.set_latent_bias(hp, -3.4);
        g.bidir(cl, hp, 2.2, 1.7);
        g.bidir(cr, hp, 2.2, 1.7);

        // Ajoute les arêtes adjacentes K_EE uniquement lorsqu'elles tiennent réellement dans `bytes`
        if g.nodes[cl].is_obs && g.nodes[cr].is_obs {
            let end_l = g.nodes[cl].s_init.p_end();
            let start_r = g.nodes[cr].s_init.p_start();
            if v_adj_fwd(&end_l, &start_r) >= 0.75 {
                g.edge(cl, cr, 1.8);
            }
            if v_adj_bwd(&start_r, &end_l) >= 0.75 {
                g.edge(cr, cl, 1.3);
            }
        }
    }

    g
}

/// Extracteur post-hoc sur le DAG caché du PTGRS (uniquement ses compositions binarisées récurrentes).
fn extract_from_ptgrs_dag(raw: &RawPtgrsEpisode) -> CausalGraph {
    let bytes = &raw.e_bytes;
    let mut rules: HashMap<Vec<u8>, (Vec<u8>, Vec<u8>)> = HashMap::new();

    for comp in &raw.comps {
        if comp.parts.len() < 2 {
            continue;
        }
        // Binarisation gauche-droite des morceaux contigus émis par le nœud du DAG
        let mut cur = bytes[comp.parts[0].0..comp.parts[0].1].to_vec();
        for &(p0, p1) in &comp.parts[1..] {
            let next = bytes[p0..p1].to_vec();
            let mut comb = Vec::with_capacity(cur.len() + next.len());
            comb.extend_from_slice(&cur);
            comb.extend_from_slice(&next);

            if cur != next
                && comb.len() <= bytes.len() / 2
                && count_occurrences(bytes, &comb) >= 2
                && count_occurrences(bytes, &cur) >= 2
                && count_occurrences(bytes, &next) >= 2
            {
                rules.entry(comb.clone()).or_insert((cur, next));
            }
            cur = comb;
        }
    }

    build_hierarchy_from_rules(bytes, &rules)
}

/// Contrôle honnête 1 : meilleur extracteur hiérarchique empirique directement sur bruit blanc.
fn extract_best_effort_on_noise(noise_bytes: &[u8]) -> CausalGraph {
    let l = noise_bytes.len();
    let mut counts: HashMap<Vec<u8>, usize> = HashMap::new();
    for len in 1..=8usize.min(l) {
        for i in 0..=l - len {
            *counts.entry(noise_bytes[i..i + len].to_vec()).or_insert(0) += 1;
        }
    }

    let mut rules: HashMap<Vec<u8>, (Vec<u8>, Vec<u8>)> = HashMap::new();
    for (pat, &cnt) in &counts {
        if pat.len() < 2 || cnt < 2 {
            continue;
        }
        // Cherche la meilleure décomposition (L, R) avec L != R et occurrences >= 2
        let mut best_split: Option<(usize, Vec<u8>, Vec<u8>)> = None;
        for sp in 1..pat.len() {
            let left = pat[..sp].to_vec();
            let right = pat[sp..].to_vec();
            if left == right {
                continue;
            }
            let cl = *counts.get(&left).unwrap_or(&0);
            let cr = *counts.get(&right).unwrap_or(&0);
            if cl >= 2 && cr >= 2 {
                // Favorise les splits équilibrés (hiérarchie profonde)
                let balance = sp.min(pat.len() - sp);
                if best_split.as_ref().map_or(true, |(b, _, _)| balance > *b) {
                    best_split = Some((balance, left, right));
                }
            }
        }
        if let Some((_, left, right)) = best_split {
            rules.insert(pat.clone(), (left, right));
        }
    }

    build_hierarchy_from_rules(noise_bytes, &rules)
}

/// Contrôle adversaire 2 : attaque 3-nœuds {a, b, h_ab} (V=1.000 forcé) sur le bigramme le plus fréquent du bruit blanc.
fn extract_adversarial_bigram_on_noise(noise_bytes: &[u8]) -> CausalGraph {
    let mut bi: HashMap<(u8, u8), usize> = HashMap::new();
    for w in noise_bytes.windows(2) {
        if w[0] != w[1] {
            *bi.entry((w[0], w[1])).or_insert(0) += 1;
        }
    }
    let Some((&(a, b), &cnt)) = bi.iter().max_by_key(|&(_, c)| c) else {
        return make_pavage(noise_bytes);
    };
    if cnt < 2 {
        return make_pavage(noise_bytes);
    }

    let l = noise_bytes.len();
    let mut g = CausalGraph::new(vec![
        obs_node_from_slice("a".to_string(), noise_bytes, &[a]),
        obs_node_from_slice("b".to_string(), noise_bytes, &[b]),
        Node {
            name: "h_ab".to_string(),
            is_obs: false,
            s_init: SpanMatrix::zeros(l),
        },
    ]);
    g.set_latent_bias(2, -3.4);
    g.bidir(0, 2, 2.2, 1.7);
    g.bidir(1, 2, 2.2, 1.7);
    g
}

// ============================================================================
// PARTIE 4 : Benchmark PTGRS vs Bruit blanc sur J_v2 continu
// ============================================================================

struct Stats {
    n_nodes: f64,
    n_latents: f64,
    v: f64,
    g: f64,
    phi_s: f64,
    phi_22: f64,
    phi_shp: f64,
    r_rel: f64,
    j_v2: f64,
    median_j: f64,
}

fn summarize_reports(reps: &[EvalReport]) -> Stats {
    let n = reps.len().max(1) as f64;
    let mut js: Vec<f64> = reps.iter().map(|r| r.j_v2).collect();
    js.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_j = js[js.len() / 2];
    Stats {
        n_nodes: reps.iter().map(|r| r.n_nodes as f64).sum::<f64>() / n,
        n_latents: reps.iter().map(|r| r.n_latents as f64).sum::<f64>() / n,
        v: reps.iter().map(|r| r.veracity).sum::<f64>() / n,
        g: reps.iter().map(|r| r.gen_excess).sum::<f64>() / n,
        phi_s: reps.iter().map(|r| r.phi_s_norm).sum::<f64>() / n,
        phi_22: reps.iter().map(|r| r.phi_2_2).sum::<f64>() / n,
        phi_shp: reps.iter().map(|r| r.phi_sharp).sum::<f64>() / n,
        r_rel: reps.iter().map(|r| r.r_rel).sum::<f64>() / n,
        j_v2: reps.iter().map(|r| r.j_v2).sum::<f64>() / n,
        median_j,
    }
}

fn run_benchmark(n_episodes: usize, seed: u64, verbose: bool) -> (Stats, Stats, Stats, Stats, Stats, usize, usize, usize, usize) {
    let cfg = PtgrsConfig::default();
    let mut rng = Rng::new(seed);

    let mut rep_ptgrs = Vec::with_capacity(n_episodes);
    let mut rep_pavage = Vec::with_capacity(n_episodes);
    let mut rep_bloc = Vec::with_capacity(n_episodes);
    let mut rep_noise_hier = Vec::with_capacity(n_episodes);
    let mut rep_noise_bi = Vec::with_capacity(n_episodes);

    let mut wins_vs_noise_hier = 0usize;
    let mut wins_vs_noise_bi = 0usize;
    let mut wins_vs_bloc = 0usize;
    let mut non_trivial_ptgrs = 0usize;

    if verbose {
        println!("--- 5 premiers episodes detailles (L, Vocab, J_v2 de chaque regime) ---");
        println!(
            "{:<4} | {:>3} | {:>3} | {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
            "Ep#", "Len", "Voc", "Rew", "H_ptgrs", "NoiseHier", "NoiseBi3", "H_bloc", "H_pavage"
        );
        println!(
            "{:-<4}-+-{:-<3}-+-{:-<3}-+-{:-<4}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<9}",
            "", "", "", "", "", "", "", "", ""
        );
    }

    for ep_idx in 0..n_episodes {
        let raw = generate_ptgrs_episode(&cfg, &mut rng);
        let l = raw.e_bytes.len();
        let vocab = raw.e_bytes.iter().copied().collect::<HashSet<u8>>().len();
        let ctxs = build_even_contexts(l);

        let ep_ptgrs = Episode {
            bytes: raw.e_bytes.clone(),
            contexts: ctxs.clone(),
        };

        // Bruit blanc i.i.d. strictement apparié (même longueur L et même taille de vocabulaire)
        let mut perm: [u8; 256] = std::array::from_fn(|i| i as u8);
        rng.shuffle_u8(&mut perm);
        let alpha = &perm[..vocab.max(2)];
        let noise_bytes: Vec<u8> = (0..l).map(|_| alpha[rng.range(0, alpha.len())]).collect();
        let ep_noise = Episode {
            bytes: noise_bytes.clone(),
            contexts: ctxs,
        };

        let g_ptgrs = extract_from_ptgrs_dag(&raw);
        let g_pavage = make_pavage(&raw.e_bytes);
        let g_bloc = make_bloc_dense(&g_ptgrs);
        let g_noise_hier = extract_best_effort_on_noise(&noise_bytes);
        let g_noise_bi = extract_adversarial_bigram_on_noise(&noise_bytes);

        let r_pt = evaluate_graph(&g_ptgrs, &ep_ptgrs);
        let r_pv = evaluate_graph(&g_pavage, &ep_ptgrs);
        let r_bl = evaluate_graph(&g_bloc, &ep_ptgrs);
        let r_nh = evaluate_graph(&g_noise_hier, &ep_noise);
        let r_nb = evaluate_graph(&g_noise_bi, &ep_noise);

        if r_pt.n_latents > 0 {
            non_trivial_ptgrs += 1;
        }
        if r_pt.j_v2 > r_nh.j_v2 {
            wins_vs_noise_hier += 1;
        }
        if r_pt.j_v2 > r_nb.j_v2 {
            wins_vs_noise_bi += 1;
        }
        if r_pt.j_v2 > r_bl.j_v2 {
            wins_vs_bloc += 1;
        }

        if verbose && ep_idx < 5 {
            println!(
                "{:<4} | {:>3} | {:>3} | {:>4} | {:>+9.4} | {:>+9.4} | {:>+9.4} | {:>+9.4} | {:>+9.4}",
                ep_idx + 1,
                l,
                vocab,
                raw.rewrites,
                r_pt.j_v2,
                r_nh.j_v2,
                r_nb.j_v2,
                r_bl.j_v2,
                r_pv.j_v2
            );
        }

        rep_ptgrs.push(r_pt);
        rep_pavage.push(r_pv);
        rep_bloc.push(r_bl);
        rep_noise_hier.push(r_nh);
        rep_noise_bi.push(r_nb);
    }

    (
        summarize_reports(&rep_ptgrs),
        summarize_reports(&rep_noise_hier),
        summarize_reports(&rep_noise_bi),
        summarize_reports(&rep_bloc),
        summarize_reports(&rep_pavage),
        wins_vs_noise_hier,
        wins_vs_noise_bi,
        wins_vs_bloc,
        non_trivial_ptgrs,
    )
}

fn print_stat_row(name: &str, s: &Stats) {
    println!(
        "{:<18} | {:>4.1} | {:>4.1} | {:>5.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>7.4} | {:>5.3} | {:>+8.4} | {:>+8.4}",
        name, s.n_nodes, s.n_latents, s.v, s.g, s.phi_s, s.phi_22, s.phi_shp, s.r_rel, s.j_v2, s.median_j
    );
}

fn main() {
    let n_ep = 40usize;
    println!("========================================================================================================================");
    println!("BANC DE SEPARATION PTGRS AVEUGLE vs BRUIT BLANC SUR J_v2 CONTINU ({} episodes)", n_ep);
    println!("========================================================================================================================");

    let (s_pt, s_nh, s_nb, s_bl, s_pv, w_nh, w_nb, w_bl, n_nt) =
        run_benchmark(n_ep, 0x5048_4953_4841_5250, true);

    println!("\n--- Synthese moyenne & mediane sur {} episodes ---", n_ep);
    println!(
        "{:<18} | {:>4} | {:>4} | {:>5} | {:>5} | {:>6} | {:>6} | {:>7} | {:>5} | {:>8} | {:>8}",
        "Regime", "N", "Lat", "V", "G_E+", "phi_s~", "Phi2,2", "phi_shp", "R_rel", "J_moy", "J_med"
    );
    println!(
        "{:-<18}-+-{:-<4}-+-{:-<4}-+-{:-<5}-+-{:-<5}-+-{:-<6}-+-{:-<6}-+-{:-<7}-+-{:-<5}-+-{:-<8}-+-{:-<8}",
        "", "", "", "", "", "", "", "", "", "", ""
    );
    print_stat_row("H_ptgrs (DAG)", &s_pt);
    print_stat_row("H_noise_hier", &s_nh);
    print_stat_row("H_noise_bigram(3)", &s_nb);
    print_stat_row("H_ptgrs_bloc", &s_bl);
    print_stat_row("H_ptgrs_pavage", &s_pv);

    println!("\n--- Taux de victoire sur {} episodes ---", n_ep);
    println!("Episodes PTGRS avec extraction DAG non triviale (Lat >= 1) : {}/{}", n_nt, n_ep);
    println!("J(H_ptgrs) > J(H_noise_hier)       : {}/{} ({:.1}%)", w_nh, n_ep, 100.0 * w_nh as f64 / n_ep as f64);
    println!("J(H_ptgrs) > J(H_noise_bigram_3)   : {}/{} ({:.1}%)", w_nb, n_ep, 100.0 * w_nb as f64 / n_ep as f64);
    println!("J(H_ptgrs) > J(H_ptgrs_bloc)       : {}/{} ({:.1}%)", w_bl, n_ep, 100.0 * w_bl as f64 / n_ep as f64);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_sum_matches_naive_containment_and_inclusion() {
        let mut s = SpanMatrix::zeros(10);
        s.set(1, 2, 0.7);
        s.set(2, 4, 0.9);
        s.set(0, 5, 0.5);
        s.set(6, 8, 1.0);
        let ps = PrefixSum2D::build(&s);

        for i in 0..10 {
            for j in i..10 {
                let mut naive_sub = 0.0;
                for a in i..=j {
                    for b in a..=j {
                        naive_sub += s.get(a, b);
                    }
                }
                let mut naive_sup = 0.0;
                for a in 0..=i {
                    for b in j..10 {
                        naive_sup += s.get(a, b);
                    }
                }
                assert!((ps.sub_span(i, j) - naive_sub).abs() < 1e-12);
                assert!((ps.super_span(i, j) - naive_sup).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn ptgrs_separates_from_white_noise_and_bloc_on_j_v2() {
        let (s_pt, s_nh, _s_nb, s_bl, s_pv, _w_nh, _w_nb, w_bl, _n_nt) =
            run_benchmark(20, 0xCAFE_1337, false);
        assert!(s_pt.j_v2 > s_pv.j_v2, "PTGRS doit battre pavage");
        assert!(s_pt.j_v2 > s_bl.j_v2 && w_bl >= 16, "PTGRS doit battre H_bloc");
        assert!(
            s_pt.j_v2 > s_nh.j_v2,
            "PTGRS ({:+.4}) doit battre H_noise_hier ({:+.4}) en moyenne",
            s_pt.j_v2,
            s_nh.j_v2
        );
    }
}
