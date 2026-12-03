use std::collections::{BTreeSet, HashMap};

const TAU: f64 = 1.0;
const BETA_VER: f64 = 2.0;
const LAMBDA_REL: f64 = 0.5;
const EPS: f64 = 1e-12;

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Terme d'Intrinsic Difference (IIT 4.0) : p * max(0, log2(p / q))
#[inline]
fn id_pos(p: f64, q: f64) -> f64 {
    if p <= 1e-15 {
        0.0
    } else {
        let ratio = p / q.max(1e-300);
        if ratio > 1.0 {
            p * ratio.log2()
        } else {
            0.0
        }
    }
}

/// Terme d'information intrinsèque pour la sélection d'état maximal (arg max)
#[inline]
fn intrinsic_info(p: f64, q: f64) -> f64 {
    if p <= 1e-15 {
        0.0
    } else {
        p * (p / q.max(1e-300)).log2()
    }
}

// ============================================================================
// 1. GÉNÉRATEUR PTGRS MINIMAL (ZÉRO DÉPENDANCE, RÉÉCRITURE PROBABILISTE)
// ============================================================================

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

#[derive(Clone)]
enum Sym {
    NonTerm(&'static str),
    Byte(u8),
}

struct Ptgrs {
    rules: HashMap<&'static str, Vec<(f64, Vec<Sym>)>>,
}

impl Ptgrs {
    fn new() -> Self {
        Self {
            rules: HashMap::new(),
        }
    }
    fn add_rule(&mut self, lhs: &'static str, prob: f64, rhs: Vec<Sym>) {
        self.rules.entry(lhs).or_default().push((prob, rhs));
    }
    fn generate(&self, start: &'static str, rng: &mut Rng64) -> Vec<u8> {
        let mut stack = vec![Sym::NonTerm(start)];
        let mut out = Vec::new();
        while let Some(sym) = stack.pop() {
            match sym {
                Sym::Byte(b) => out.push(b),
                Sym::NonTerm(nt) => {
                    let prods = self.rules.get(nt).expect("Symbole PTGRS inconnu");
                    let u = rng.next_f64();
                    let mut acc = 0.0;
                    let mut chosen = &prods[prods.len() - 1].1;
                    for (p, rhs) in prods {
                        acc += *p;
                        if u <= acc {
                            chosen = rhs;
                            break;
                        }
                    }
                    for s in chosen.iter().rev() {
                        stack.push(s.clone());
                    }
                }
            }
        }
        out
    }
}

struct Episode {
    name: &'static str,
    description: &'static str,
    eff: Vec<u8>,
}

fn generate_episodes() -> Vec<Episode> {
    let mut rng = Rng64(0x5EED_CAFE_BEEF_1234);

    // Episode 1: Composition séquentielle hiérarchique S -> X Y, X -> AB, Y -> CD
    let mut g1 = Ptgrs::new();
    g1.add_rule("Doc", 1.0, vec![Sym::NonTerm("S"), Sym::NonTerm("S")]);
    g1.add_rule("S", 1.0, vec![Sym::NonTerm("X"), Sym::NonTerm("Y")]);
    g1.add_rule("X", 1.0, vec![Sym::Byte(b'A'), Sym::Byte(b'B')]);
    g1.add_rule("Y", 1.0, vec![Sym::Byte(b'C'), Sym::Byte(b'D')]);
    let e1 = g1.generate("Doc", &mut rng);

    // Episode 2: Règle partagée / branchement R1 -> X Y, R2 -> X Z
    let mut g2 = Ptgrs::new();
    g2.add_rule("Doc", 1.0, vec![Sym::NonTerm("R1"), Sym::NonTerm("R2")]);
    g2.add_rule("R1", 1.0, vec![Sym::NonTerm("X"), Sym::NonTerm("Y")]);
    g2.add_rule("R2", 1.0, vec![Sym::NonTerm("X"), Sym::NonTerm("Z")]);
    g2.add_rule("X", 1.0, vec![Sym::Byte(b'A'), Sym::Byte(b'B')]);
    g2.add_rule("Y", 1.0, vec![Sym::Byte(b'C'), Sym::Byte(b'D')]);
    g2.add_rule("Z", 1.0, vec![Sym::Byte(b'E'), Sym::Byte(b'F')]);
    let e2 = g2.generate("Doc", &mut rng);

    // Episode 3: Non-injectivité (ambiguïté) : Amb -> L C  OU  Amb -> A R  => "ABC"
    let mut g3 = Ptgrs::new();
    g3.add_rule(
        "Doc",
        1.0,
        vec![
            Sym::NonTerm("L"),
            Sym::NonTerm("Sep"),
            Sym::NonTerm("R"),
            Sym::NonTerm("Sep"),
            Sym::NonTerm("Amb"),
            Sym::NonTerm("Sep"),
            Sym::NonTerm("Amb"),
        ],
    );
    g3.add_rule("Sep", 1.0, vec![Sym::Byte(b'#')]);
    g3.add_rule("L", 1.0, vec![Sym::Byte(b'A'), Sym::Byte(b'B')]);
    g3.add_rule("R", 1.0, vec![Sym::Byte(b'B'), Sym::Byte(b'C')]);
    g3.add_rule("Amb", 0.5, vec![Sym::NonTerm("L"), Sym::Byte(b'C')]);
    g3.add_rule("Amb", 0.5, vec![Sym::Byte(b'A'), Sym::NonTerm("R")]);
    let e3 = g3.generate("Doc", &mut rng);

    vec![
        Episode {
            name: "Ep1_Comp2x2",
            description: "Composition hiérarchique S -> X Y (ABCDABCD)",
            eff: e1,
        },
        Episode {
            name: "Ep2_Branch2",
            description: "Règle partagée X dans R1->XY et R2->XZ (ABCDABEF)",
            eff: e2,
        },
        Episode {
            name: "Ep3_AmbigFork",
            description: "Non-injectivité (AB)C vs A(BC) (AB#BC#ABC#ABC)",
            eff: e3,
        },
    ]
}

// ============================================================================
// 2. REPRÉSENTATION DU GRAPHE CAUSAL H = (V_E, V_H, anchors, K, b)
// ============================================================================

#[derive(Clone)]
struct GraphH {
    m_e: usize,
    m_h: usize,
    names: Vec<String>,
    /// Spans inclusifs (start, end) sur `eff` pour chaque nœud ancré 0..m_e
    anchors: Vec<Vec<(usize, usize)>>,
    /// Convention stricte: k[dst][src] = poids de l'arête dirigée src -> dst
    k: Vec<Vec<f64>>,
    /// Biais par nœud: DOIT être 0.0 pour tout i < m_e (vérifié par assert!)
    b: Vec<f64>,
}

impl GraphH {
    fn new(m_e: usize, m_h: usize, names: Vec<&str>, anchors: Vec<Vec<(usize, usize)>>) -> Self {
        let m = m_e + m_h;
        assert_eq!(names.len(), m);
        assert_eq!(anchors.len(), m_e);
        Self {
            m_e,
            m_h,
            names: names.into_iter().map(|s| s.to_string()).collect(),
            anchors,
            k: vec![vec![0.0; m]; m],
            b: vec![0.0; m],
        }
    }

    fn m(&self) -> usize {
        self.m_e + self.m_h
    }

    /// Ajoute une arête dirigée src -> dst
    fn set_edge(&mut self, src: usize, dst: usize, w: f64) {
        self.k[dst][src] = w;
    }

    /// Ajoute une boucle bidirectionnelle parent <-> enfant
    fn add_loop(&mut self, parent: usize, child: usize, w_down: f64, w_up: f64) {
        self.set_edge(parent, child, w_down);
        self.set_edge(child, parent, w_up);
    }

    fn set_latent_bias(&mut self, node: usize, bias: f64) {
        assert!(node >= self.m_e, "Interdit de biaiser un nœud observé V_E");
        self.b[node] = bias;
    }
}

// ============================================================================
// 3. ANCRAGE RELATIONNEL PUR (A_adj, A_eq) ET VÉRACITÉ D'ARÊTES SIGNÉES
// ============================================================================

struct RelationalAnalysis {
    levels: Vec<Option<usize>>,
    spans: Vec<Vec<(usize, usize)>>,
    node_ver: Vec<f64>,         // pureté pour V_E, cohérence pour V_H
    children_down: Vec<Vec<usize>>,
    tau: Vec<Vec<f64>>,         // tau[dst][src] = véracité de l'arête src -> dst
    s_obs_ve: Vec<bool>,        // observation binaire vérifiée sur V_E
    r_miss: f64,
    r_cont: f64,
    r_fork_max: f64,            // diagnostic de non-injectivité (suffisance individuelle)
}

fn byte_positions(eff: &[u8], target: u8) -> Vec<(usize, usize)> {
    eff.iter()
        .enumerate()
        .filter_map(|(i, &b)| if b == target { Some((i, i)) } else { None })
        .collect()
}

/// Pureté de classe d'octets d'un nœud ancré (via A_eq uniquement)
fn span_purity(spans: &[(usize, usize)], eff: &[u8]) -> f64 {
    if spans.is_empty() {
        return 0.0;
    }
    let mut eq_pairs = 0usize;
    for &(s1, e1) in spans {
        for &(s2, e2) in spans {
            if eff[s1..=e1] == eff[s2..=e2] {
                eq_pairs += 1;
            }
        }
    }
    eq_pairs as f64 / ((spans.len() * spans.len()) as f64)
}

/// Chevauchement d'adjacence dirigée A_adj : src précède immédiatement dst
fn v_adj_overlap(src_spans: &[(usize, usize)], dst_spans: &[(usize, usize)]) -> (f64, Vec<(usize, usize)>) {
    if src_spans.is_empty() || dst_spans.is_empty() {
        return (0.0, Vec::new());
    }
    let mut joined = Vec::new();
    let mut used_src = BTreeSet::new();
    let mut used_dst = BTreeSet::new();
    for (si, &(s1, e1)) in src_spans.iter().enumerate() {
        for (di, &(s2, e2)) in dst_spans.iter().enumerate() {
            if e1 + 1 == s2 {
                joined.push((s1, e2));
                used_src.insert(si);
                used_dst.insert(di);
            }
        }
    }
    joined.sort_unstable();
    joined.dedup();
    let matched = used_src.len().min(used_dst.len());
    let denom = src_spans.len().min(dst_spans.len()) as f64;
    (matched as f64 / denom.max(EPS), joined)
}

/// Égalité de support exact (même ensemble de spans dans E, ex: deux dérivations d'un span ambigu)
fn v_same_spans(a: &[(usize, usize)], b: &[(usize, usize)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let sa: BTreeSet<(usize, usize)> = a.iter().copied().collect();
    let sb: BTreeSet<(usize, usize)> = b.iter().copied().collect();
    let inter = sa.intersection(&sb).count();
    (2 * inter) as f64 / ((sa.len() + sb.len()) as f64)
}

/// Égalité de contenu d'octets entre deux ensembles de spans (via A_eq)
fn v_eq_content(a: &[(usize, usize)], b: &[(usize, usize)], eff: &[u8]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut eq = 0usize;
    for &(s1, e1) in a {
        for &(s2, e2) in b {
            if eff[s1..=e1] == eff[s2..=e2] {
                eq += 1;
            }
        }
    }
    eq as f64 / ((a.len() * b.len()) as f64)
}

/// Recherche exacte d'une chaîne conjonctive contiguë couvrant tous les enfants de C(h)
fn find_best_conjunctive_chain(
    children: &[usize],
    all_spans: &[Vec<(usize, usize)>],
) -> (f64, Vec<(usize, usize)>) {
    let k = children.len();
    if k < 2 || k > 7 {
        // Au-delà de 7 enfants directs dans une seule règle, une règle plate non hiérarchisée
        // est soit un bloc dense, soit décomposable; on borne la DFS pour éviter k!.
        return (0.0, Vec::new());
    }

    fn dfs(
        children: &[usize],
        all_spans: &[Vec<(usize, usize)>],
        used_mask: usize,
        cur_spans: &[(usize, usize)],
        min_step_score: f64,
        best_score: &mut f64,
        best_spans: &mut Vec<(usize, usize)>,
    ) {
        let k = children.len();
        if used_mask == (1usize << k) - 1 {
            if min_step_score > *best_score {
                *best_score = min_step_score;
                *best_spans = cur_spans.to_vec();
            }
            return;
        }
        if min_step_score <= *best_score {
            return;
        }
        for idx in 0..k {
            if (used_mask >> idx) & 1 == 0 {
                let next_node = children[idx];
                let (step_score, next_spans) = v_adj_overlap(cur_spans, &all_spans[next_node]);
                if step_score > 0.0 && !next_spans.is_empty() {
                    dfs(
                        children,
                        all_spans,
                        used_mask | (1usize << idx),
                        &next_spans,
                        min_step_score.min(step_score),
                        best_score,
                        best_spans,
                    );
                }
            }
        }
    }

    let mut best_score = 0.0;
    let mut best_spans = Vec::new();
    for start_idx in 0..k {
        let start_node = children[start_idx];
        if all_spans[start_node].is_empty() {
            continue;
        }
        dfs(
            children,
            all_spans,
            1usize << start_idx,
            &all_spans[start_node],
            1.0,
            &mut best_score,
            &mut best_spans,
        );
    }
    (best_score, best_spans)
}

fn analyze_relations(h: &GraphH, eff: &[u8]) -> RelationalAnalysis {
    let m = h.m();
    for i in 0..h.m_e {
        assert!(
            h.b[i].abs() < 1e-12,
            "Contrainte violée: b[{}] = {} != 0 sur un nœud observé V_E",
            i,
            h.b[i]
        );
    }

    let mut levels: Vec<Option<usize>> = vec![None; m];
    let mut spans: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m];
    let mut node_ver: Vec<f64> = vec![0.0; m];
    let mut children_down: Vec<Vec<usize>> = vec![Vec::new(); m];

    // Niveau 0 : nœuds ancrés V_E
    for i in 0..h.m_e {
        levels[i] = Some(0);
        spans[i] = h.anchors[i].clone();
        node_ver[i] = span_purity(&spans[i], eff);
    }

    // Propagation ascendante par niveaux (sans aucune étiquette cachée)
    for round in 1..=h.m_h {
        let mut newly_grounded = Vec::new();
        for node in h.m_e..m {
            if levels[node].is_some() {
                continue;
            }
            let mut down = Vec::new();
            for c in 0..m {
                if c != node && h.k[c][node] > 1e-9 {
                    if let Some(lvl) = levels[c] {
                        if lvl < round && !spans[c].is_empty() {
                            down.push(c);
                        }
                    }
                }
            }
            if down.len() < 2 {
                continue;
            }

            // Moule 1 : Composition contiguë par conjonction (A_adj)
            let (coh_comp, spans_comp) = find_best_conjunctive_chain(&down, &spans);

            // Moule 2 : Alternative / Fourche / Équivalence (même span ou même contenu)
            let mut coh_alt = 1.0f64;
            for i in 0..down.len() {
                for j in (i + 1)..down.len() {
                    let c1 = down[i];
                    let c2 = down[j];
                    let s_same = v_same_spans(&spans[c1], &spans[c2]);
                    let s_eq = v_eq_content(&spans[c1], &spans[c2], eff);
                    coh_alt = coh_alt.min(s_same.max(s_eq));
                }
            }
            let mut spans_alt = Vec::new();
            if coh_alt > 0.0 {
                for &c in &down {
                    spans_alt.extend_from_slice(&spans[c]);
                }
                spans_alt.sort_unstable();
                spans_alt.dedup();
            }

            // Véracité héritée des enfants (moyenne géométrique)
            let child_ver_prod: f64 = down.iter().map(|&c| node_ver[c].max(0.0)).product();
            let child_ver = child_ver_prod.powf(1.0 / (down.len() as f64));

            let (raw_coh, chosen_spans) = if coh_comp >= coh_alt {
                (coh_comp, spans_comp)
            } else {
                (coh_alt, spans_alt)
            };
            let ver = raw_coh * child_ver;
            if ver > 0.0 && !chosen_spans.is_empty() {
                newly_grounded.push((node, round, ver, chosen_spans, down));
            }
        }
        if newly_grounded.is_empty() {
            break;
        }
        for (node, lvl, ver, sp, down) in newly_grounded {
            levels[node] = Some(lvl);
            node_ver[node] = ver;
            spans[node] = sp;
            children_down[node] = down;
        }
    }

    // Calcul de la véracité signée tau[dst][src] pour chaque arête src -> dst
    let mut tau = vec![vec![0.0; m]; m];
    for dst in 0..m {
        for src in 0..m {
            let w = h.k[dst][src];
            if w.abs() <= 1e-12 || src == dst {
                continue;
            }
            if w < 0.0 {
                // Arête inhibitrice : vérifiée ssi deux causes latentes distinctes
                // (ensembles d'enfants différents) sont en compétition sur un même span d'effet
                if src >= h.m_e && dst >= h.m_e {
                    let overlap = v_same_spans(&spans[src], &spans[dst]);
                    let distinct_derivations = children_down[src] != children_down[dst]
                        && !children_down[src].is_empty()
                        && !children_down[dst].is_empty();
                    if distinct_derivations {
                        tau[dst][src] = overlap * node_ver[src].min(node_ver[dst]);
                    }
                }
            } else {
                // Arête excitatrice src -> dst
                match (levels[src], levels[dst]) {
                    (Some(ls), Some(ld)) if ls > ld => {
                        // Descendante (générative) : parent src -> enfant dst
                        if children_down[src].contains(&dst) {
                            tau[dst][src] = node_ver[src] * node_ver[dst];
                        }
                    }
                    (Some(ls), Some(ld)) if ls < ld => {
                        // Ascendante (évidence abductive) : enfant src -> parent dst
                        if children_down[dst].contains(&src) && h.k[src][dst] > 1e-9 {
                            let balance = (h.k[src][dst] / w).min(1.0);
                            tau[dst][src] = node_ver[dst] * node_ver[src] * balance;
                        }
                    }
                    (Some(_), Some(_)) => {
                        // Horizontale (même niveau) : adjacence dirigée ou égalité de contenu
                        let (adj, _) = v_adj_overlap(&spans[src], &spans[dst]);
                        let eq = v_eq_content(&spans[src], &spans[dst], eff);
                        tau[dst][src] = adj.max(eq) * node_ver[src].min(node_ver[dst]);
                    }
                    _ => {
                        tau[dst][src] = 0.0;
                    }
                }
            }
        }
    }

    // Observation vérifiée sur V_E : pur ET au moins une arête entrante vérifiée
    let mut s_obs_ve = vec![false; h.m_e];
    for i in 0..h.m_e {
        let mut has_verified_in = false;
        for src in 0..m {
            if h.k[i][src] > 1e-9 && tau[i][src] >= 0.5 {
                has_verified_in = true;
                break;
            }
        }
        s_obs_ve[i] = node_ver[i] >= 0.5 && has_verified_in;
    }

    // Résidu relationnel global :
    // 1) r_miss = fraction des adjacences (i, i+1) de E non expliquées par K vérifié
    let num_adj = eff.len().saturating_sub(1);
    let mut explained_adj = vec![false; num_adj];
    for pos in 0..num_adj {
        let mut ok = false;
        // Explicable par arête horizontale vérifiée n -> m
        'outer: for src in 0..m {
            for dst in 0..m {
                if h.k[dst][src] > 1e-9 && tau[dst][src] >= 0.5 && levels[src] == levels[dst] {
                    let s_ends = spans[src].iter().any(|&(_, e)| e == pos);
                    let d_starts = spans[dst].iter().any(|&(s, _)| s == pos + 1);
                    if s_ends && d_starts {
                        ok = true;
                        break 'outer;
                    }
                }
            }
        }
        // Ou médiée par un parent compositionnel vérifié h in V_H
        if !ok {
            'lat: for node in h.m_e..m {
                if node_ver[node] >= 0.5 {
                    let ch = &children_down[node];
                    for &c1 in ch {
                        for &c2 in ch {
                            if c1 != c2 {
                                let s_ends = spans[c1].iter().any(|&(_, e)| e == pos);
                                let d_starts = spans[c2].iter().any(|&(s, _)| s == pos + 1);
                                if s_ends && d_starts {
                                    ok = true;
                                    break 'lat;
                                }
                            }
                        }
                    }
                }
            }
        }
        explained_adj[pos] = ok;
    }
    let covered_count = explained_adj.iter().filter(|&&x| x).count();
    let r_miss = if num_adj == 0 {
        0.0
    } else {
        1.0 - (covered_count as f64 / num_adj as f64)
    };

    // 2) r_cont = taux pondéré d'arêtes fausses affirmées par K
    let mut sum_abs_k = 0.0;
    let mut sum_false_k = 0.0;
    for dst in 0..m {
        for src in 0..m {
            let aw = h.k[dst][src].abs();
            if aw > 1e-12 {
                sum_abs_k += aw;
                sum_false_k += aw * (1.0 - tau[dst][src]);
            }
        }
    }
    let r_cont = if sum_abs_k <= EPS {
        0.0
    } else {
        sum_false_k / sum_abs_k
    };

    // Diagnostic r_fork (suffisance individuelle : distingue OU de ET)
    let mut r_fork_max = 0.0f64;
    for dst in 0..m {
        let mut suffs = Vec::new();
        for src in 0..m {
            if src != dst && h.k[dst][src] > 1e-9 && tau[dst][src] >= 0.5 {
                let s_ind = sigmoid((h.k[dst][src] + h.b[dst]) / TAU);
                suffs.push(s_ind);
            }
        }
        for i in 0..suffs.len() {
            for j in (i + 1)..suffs.len() {
                r_fork_max = r_fork_max.max(suffs[i].min(suffs[j]));
            }
        }
    }

    RelationalAnalysis {
        levels,
        spans,
        node_ver,
        children_down,
        tau,
        s_obs_ve,
        r_miss,
        r_cont,
        r_fork_max,
    }
}

// ============================================================================
// 4. MOTEUR IIT 4.0 EXACT SUR FENÊTRE (N <= 10) : TPM, phi_s NORMALISÉ, Phi^(2,2)
// ============================================================================

/// Construit la TPM par nœud: tpm[s][i] = P(s'_i = 1 | s) pour s in 0..2^N
fn build_tpm_node(k_sub: &[Vec<f64>], b_sub: &[f64]) -> Vec<Vec<f64>> {
    let n = b_sub.len();
    let num_states = 1usize << n;
    let mut tpm = vec![vec![0.0; n]; num_states];
    for s in 0..num_states {
        for i in 0..n {
            let mut logit = b_sub[i];
            for j in 0..n {
                if ((s >> j) & 1) == 1 {
                    logit += k_sub[i][j];
                }
            }
            tpm[s][i] = sigmoid(logit / TAU);
        }
    }
    tpm
}

/// Marginalisation causale exacte d'un nœud `drop_idx` (pour T_abs)
fn marginalize_node_out(tpm: &[Vec<f64>], n: usize, drop_idx: usize) -> Vec<Vec<f64>> {
    let n_new = n - 1;
    let num_new = 1usize << n_new;
    let mut out = vec![vec![0.0; n_new]; num_new];
    for s_new in 0..num_new {
        // Insère le bit 0 ou 1 à la position drop_idx
        let low = s_new & ((1usize << drop_idx) - 1);
        let high = (s_new >> drop_idx) << (drop_idx + 1);
        let s0 = high | low;
        let s1 = s0 | (1usize << drop_idx);
        let mut dst_i = 0;
        for i in 0..n {
            if i == drop_idx {
                continue;
            }
            out[s_new][dst_i] = 0.5 * (tpm[s0][i] + tpm[s1][i]);
            dst_i += 1;
        }
    }
    out
}

/// Probabilité factorisée P(s_next | s_cur) depuis la TPM par nœud
#[inline]
fn state_trans_prob(tpm_row: &[f64], s_next: usize) -> f64 {
    let mut p = 1.0;
    for (i, &pi1) in tpm_row.iter().enumerate() {
        if ((s_next >> i) & 1) == 1 {
            p *= pi1;
        } else {
            p *= 1.0 - pi1;
        }
    }
    p
}

/// Trouve s_H* par arg max exact de la vraisemblance d'observation P(s'_E = s_obs | s_E, s_H)
fn find_best_state_and_g_plus(
    tpm: &[Vec<f64>],
    n: usize,
    ve_local: &[usize],
    ve_obs: &[bool],
) -> (usize, f64) {
    assert!(!ve_local.is_empty(), "Fenêtre sans nœuds observés S_E interdite");
    let mut is_ve = vec![false; n];
    let mut base_state = 0usize;
    for (&loc, &obs) in ve_local.iter().zip(ve_obs.iter()) {
        is_ve[loc] = true;
        if obs {
            base_state |= 1usize << loc;
        }
    }
    let vh_local: Vec<usize> = (0..n).filter(|&i| !is_ve[i]).collect();
    let num_vh = 1usize << vh_local.len();

    let mut best_state = base_state;
    let mut best_geom = -1.0f64;

    for h_bits in 0..num_vh {
        let mut s = base_state;
        for (bit_pos, &loc) in vh_local.iter().enumerate() {
            if ((h_bits >> bit_pos) & 1) == 1 {
                s |= 1usize << loc;
            }
        }
        let mut prod = 1.0;
        for (&loc, &obs) in ve_local.iter().zip(ve_obs.iter()) {
            let p1 = tpm[s][loc];
            prod *= if obs { p1 } else { 1.0 - p1 };
        }
        let geom = prod.powf(1.0 / (ve_local.len() as f64));
        if geom > best_geom {
            best_geom = geom;
            best_state = s;
        }
    }

    let g_plus = ((best_geom - 0.5).max(0.0)) * 2.0;
    (best_state, g_plus)
}

/// Calcul 100% EXACT de phi_s normalisé (IIT 4.0) sur toutes les 3*(2^(N-1)-1) bipartitions directionnelles
fn compute_phi_s_norm_exact(tpm: &[Vec<f64>], n: usize, s_star: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    let num_states = 1usize << n;
    let full_mask = num_states - 1;

    // 1. Répertoire d'effet intact p_e(s' | s*) et distribution non contrainte p_e(s')
    let mut pe_intact = vec![0.0; num_states];
    let mut pe_unc = vec![0.0; num_states];
    for s_next in 0..num_states {
        pe_intact[s_next] = state_trans_prob(&tpm[s_star], s_next);
    }
    let inv_states = 1.0 / (num_states as f64);
    for s_prev in 0..num_states {
        let row = &tpm[s_prev];
        for s_next in 0..num_states {
            pe_unc[s_next] += state_trans_prob(row, s_next) * inv_states;
        }
    }

    // État effet maximal s'_e
    let mut s_e_star = 0usize;
    let mut best_ie = f64::NEG_INFINITY;
    for s_next in 0..num_states {
        let ie = intrinsic_info(pe_intact[s_next], pe_unc[s_next]);
        if ie > best_ie {
            best_ie = ie;
            s_e_star = s_next;
        }
    }
    let pe_star = pe_intact[s_e_star];

    // 2. Répertoire de cause intact p_c(s_prev | s*) (prior uniforme 1/2^N)
    let mut col_intact = vec![0.0; num_states];
    let mut col_sum = 0.0;
    for s_prev in 0..num_states {
        let p = state_trans_prob(&tpm[s_prev], s_star);
        col_intact[s_prev] = p;
        col_sum += p;
    }
    let mut pc_intact = vec![0.0; num_states];
    for s_prev in 0..num_states {
        pc_intact[s_prev] = col_intact[s_prev] / col_sum.max(1e-300);
    }

    // État cause maximal s'_c
    let mut s_c_star = 0usize;
    let mut best_ic = f64::NEG_INFINITY;
    for s_prev in 0..num_states {
        let ic = intrinsic_info(pc_intact[s_prev], inv_states);
        if ic > best_ic {
            best_ic = ic;
            s_c_star = s_prev;
        }
    }
    let pc_star = pc_intact[s_c_star];

    // Pré-calcul des probabilités intactes par nœud pour s_star (cible cause) et s_e_star (cible effet)
    let mut p_node_to_sstar = vec![vec![0.0; num_states]; n];
    for i in 0..n {
        let bit_star = ((s_star >> i) & 1) == 1;
        for s_prev in 0..num_states {
            let p1 = tpm[s_prev][i];
            p_node_to_sstar[i][s_prev] = if bit_star { p1 } else { 1.0 - p1 };
        }
    }

    // 3. Énumération exacte de toutes les 3*(2^(N-1) - 1) bipartitions directionnelles
    let half = 1usize << (n - 1);
    let mut min_phi_norm = f64::INFINITY;

    let mut acc = vec![0.0; num_states];
    // Tables marginalisées par nœud pour A ↛ B (cibles dans B) et B ↛ A (cibles dans A)
    let mut cut_a_to_b_sstar = vec![vec![0.0; num_states]; n];
    let mut cut_b_to_a_sstar = vec![vec![0.0; num_states]; n];
    let mut cut_a_to_b_e = vec![0.0; n];
    let mut cut_b_to_a_e = vec![0.0; n];

    for mask_a in 1..half {
        let mask_b = full_mask ^ mask_a;
        let size_a = mask_a.count_ones() as usize;
        let size_b = mask_b.count_ones() as usize;
        let norm_uni = size_a.min(size_b) as f64;
        let norm_bi = 2.0 * norm_uni;

        let scale_over_a = 1.0 / ((1usize << size_a) as f64);
        let scale_over_b = 1.0 / ((1usize << size_b) as f64);

        // Marginalisation des cibles i in B sur A (pour A ↛ B)
        for i in 0..n {
            if ((mask_b >> i) & 1) == 1 {
                acc.fill(0.0);
                for s in 0..num_states {
                    acc[s & mask_b] += tpm[s][i];
                }
                let bit_star = ((s_star >> i) & 1) == 1;
                let bit_e = ((s_e_star >> i) & 1) == 1;
                let p1_at_sstar = acc[s_star & mask_b] * scale_over_a;
                cut_a_to_b_e[i] = if bit_e { p1_at_sstar } else { 1.0 - p1_at_sstar };
                for s in 0..num_states {
                    let p1 = acc[s & mask_b] * scale_over_a;
                    cut_a_to_b_sstar[i][s] = if bit_star { p1 } else { 1.0 - p1 };
                }
            } else {
                // Marginalisation des cibles i in A sur B (pour B ↛ A)
                acc.fill(0.0);
                for s in 0..num_states {
                    acc[s & mask_a] += tpm[s][i];
                }
                let bit_star = ((s_star >> i) & 1) == 1;
                let bit_e = ((s_e_star >> i) & 1) == 1;
                let p1_at_sstar = acc[s_star & mask_a] * scale_over_b;
                cut_b_to_a_e[i] = if bit_e { p1_at_sstar } else { 1.0 - p1_at_sstar };
                for s in 0..num_states {
                    let p1 = acc[s & mask_a] * scale_over_b;
                    cut_b_to_a_sstar[i][s] = if bit_star { p1 } else { 1.0 - p1 };
                }
            }
        }

        // Évaluation des 3 coupures directionnelles : (A ↛ B), (B ↛ A), (A ↮ B)
        for cut_type in 0..3 {
            let cut_b = cut_type == 0 || cut_type == 2; // A ↛ B actif
            let cut_a = cut_type == 1 || cut_type == 2; // B ↛ A actif
            let norm = if cut_type == 2 { norm_bi } else { norm_uni };

            // Effet partitionné p_e^theta(s'_e | s*)
            let mut pe_cut = 1.0;
            for i in 0..n {
                let in_b = ((mask_b >> i) & 1) == 1;
                let pi = if in_b && cut_b {
                    cut_a_to_b_e[i]
                } else if !in_b && cut_a {
                    cut_b_to_a_e[i]
                } else {
                    let p1 = tpm[s_star][i];
                    if ((s_e_star >> i) & 1) == 1 { p1 } else { 1.0 - p1 }
                };
                pe_cut *= pi;
            }
            let phi_e = id_pos(pe_star, pe_cut);
            if phi_e / norm >= min_phi_norm {
                // On sait déjà que phi_e/norm >= min_phi_norm, mais phi_c pourrait être plus petit
            }

            // Cause partitionnée p_c^theta(s'_c | s*)
            let mut sum_col = 0.0;
            let mut num_sc = 0.0;
            for s_prev in 0..num_states {
                let mut p = 1.0;
                for i in 0..n {
                    let in_b = ((mask_b >> i) & 1) == 1;
                    let pi = if in_b && cut_b {
                        cut_a_to_b_sstar[i][s_prev]
                    } else if !in_b && cut_a {
                        cut_b_to_a_sstar[i][s_prev]
                    } else {
                        p_node_to_sstar[i][s_prev]
                    };
                    p *= pi;
                }
                sum_col += p;
                if s_prev == s_c_star {
                    num_sc = p;
                }
            }
            let pc_cut = num_sc / sum_col.max(1e-300);
            let phi_c = id_pos(pc_star, pc_cut);

            let score = phi_c.min(phi_e) / norm;
            if score < min_phi_norm {
                min_phi_norm = score;
                if min_phi_norm <= 1e-15 {
                    return 0.0;
                }
            }
        }
    }

    if min_phi_norm.is_finite() {
        min_phi_norm
    } else {
        0.0
    }
}

/// Calcul 100% EXACT de la richesse causale doublement tronquée Phi^(2,2)
/// Mécanismes |M| in {1, 2}, purviews |Z| in {1, 2}, toutes partitions désintégrantes exactes
fn compute_phi_2_2_exact(tpm: &[Vec<f64>], n: usize, s_star: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    let num_states = 1usize << n;

    // Énumère tous les sous-ensembles de taille <= 2 (représentés par Vec<usize>)
    let mut subsets: Vec<Vec<usize>> = Vec::new();
    subsets.push(vec![]); // index 0 = ensemble vide
    for i in 0..n {
        subsets.push(vec![i]);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            subsets.push(vec![i, j]);
        }
    }

    // Table de lookup: mask -> index dans `subsets`
    let mut mask_to_idx: HashMap<usize, usize> = HashMap::new();
    for (idx, sub) in subsets.iter().enumerate() {
        let mut mask = 0usize;
        for &u in sub {
            mask |= 1usize << u;
        }
        mask_to_idx.insert(mask, idx);
    }

    // Pré-calcul exact de p_i(1 | sub = state_bits) pour tout sous-ensemble |sub| <= 2
    // marg[sub_idx][state_bits_0..4][i]
    let mut marg = vec![vec![vec![0.0; n]; 4]; subsets.len()];
    for (sub_idx, sub) in subsets.iter().enumerate() {
        let k = sub.len();
        let num_sub_states = 1usize << k;
        let mut counts = vec![0usize; num_sub_states];
        for s in 0..num_states {
            let mut sb = 0usize;
            for (bp, &u) in sub.iter().enumerate() {
                if ((s >> u) & 1) == 1 {
                    sb |= 1usize << bp;
                }
            }
            counts[sb] += 1;
            for i in 0..n {
                marg[sub_idx][sb][i] += tpm[s][i];
            }
        }
        for sb in 0..num_sub_states {
            let denom = counts[sb].max(1) as f64;
            for i in 0..n {
                marg[sub_idx][sb][i] /= denom;
            }
        }
    }

    // Helper : extrait les bits de s_star sur un sous-ensemble ordonné `sub`
    let state_bits_of = |sub: &[usize], full_s: usize| -> usize {
        let mut sb = 0usize;
        for (bp, &u) in sub.iter().enumerate() {
            if ((full_s >> u) & 1) == 1 {
                sb |= 1usize << bp;
            }
        }
        sb
    };

    // Répertoire d'effet pi_e(z | m_sub = m_bits) de taille 2^|z_sub|
    let effect_rep = |m_sub: &[usize], m_bits: usize, z_sub: &[usize]| -> Vec<f64> {
        let kz = z_sub.len();
        if kz == 0 {
            return vec![1.0];
        }
        let mut m_mask = 0usize;
        for &u in m_sub {
            m_mask |= 1usize << u;
        }
        let m_idx = mask_to_idx[&m_mask];
        let mut rep = vec![1.0; 1usize << kz];
        for zb in 0..(1usize << kz) {
            let mut p = 1.0;
            for (bp, &zi) in z_sub.iter().enumerate() {
                let p1 = marg[m_idx][m_bits][zi];
                p *= if ((zb >> bp) & 1) == 1 { p1 } else { 1.0 - p1 };
            }
            rep[zb] = p;
        }
        rep
    };

    // Répertoire de cause pi_c(z | m_sub = m_bits) de taille 2^|z_sub|
    let cause_rep = |m_sub: &[usize], m_bits: usize, z_sub: &[usize]| -> Vec<f64> {
        let kz = z_sub.len();
        if kz == 0 {
            return vec![1.0];
        }
        let num_z = 1usize << kz;
        if m_sub.is_empty() {
            return vec![1.0 / (num_z as f64); num_z];
        }
        let mut z_mask = 0usize;
        for &u in z_sub {
            z_mask |= 1usize << u;
        }
        let z_idx = mask_to_idx[&z_mask];
        let mut rep = vec![0.0; num_z];
        let mut sum = 0.0;
        for zb in 0..num_z {
            let mut p = 1.0;
            for (bp, &mi) in m_sub.iter().enumerate() {
                let p1 = marg[z_idx][zb][mi];
                p *= if ((m_bits >> bp) & 1) == 1 { p1 } else { 1.0 - p1 };
            }
            rep[zb] = p;
            sum += p;
        }
        let denom = sum.max(1e-300);
        for v in &mut rep {
            *v /= denom;
        }
        rep
    };

    // Produit de deux répertoires sur une partition (z1, z2) évalué à l'état cible `zb_full` de `z_sub`
    let eval_part_prob = |is_effect: bool,
                          m1: &[usize],
                          z1: &[usize],
                          m2: &[usize],
                          z2: &[usize],
                          z_sub: &[usize],
                          zb_full: usize|
     -> f64 {
        let extract_zb = |z_part: &[usize]| -> usize {
            let mut out = 0usize;
            for (bp_p, &u) in z_part.iter().enumerate() {
                let orig_pos = z_sub.iter().position(|&x| x == u).unwrap();
                if ((zb_full >> orig_pos) & 1) == 1 {
                    out |= 1usize << bp_p;
                }
            }
            out
        };
        let mb1 = state_bits_of(m1, s_star);
        let mb2 = state_bits_of(m2, s_star);
        let zb1 = extract_zb(z1);
        let zb2 = extract_zb(z2);
        if is_effect {
            let r1 = effect_rep(m1, mb1, z1);
            let r2 = effect_rep(m2, mb2, z2);
            r1[zb1] * r2[zb2]
        } else {
            let r1 = cause_rep(m1, mb1, z1);
            let r2 = cause_rep(m2, mb2, z2);
            r1[zb1] * r2[zb2]
        }
    };

    // Énumère toutes les partitions désintégrantes d'une paire (M, Z) (|M|,|Z| in {1,2})
    let mechanism_phi_dir = |m_sub: &[usize], z_sub: &[usize], is_effect: bool| -> f64 {
        let mb = state_bits_of(m_sub, s_star);
        let rep = if is_effect {
            effect_rep(m_sub, mb, z_sub)
        } else {
            cause_rep(m_sub, mb, z_sub)
        };
        let unc = if is_effect {
            effect_rep(&[], 0, z_sub)
        } else {
            cause_rep(&[], 0, z_sub)
        };

        // État purview maximal z*
        let mut z_star = 0usize;
        let mut best_ii = f64::NEG_INFINITY;
        for zb in 0..rep.len() {
            let ii = intrinsic_info(rep[zb], unc[zb]);
            if ii > best_ii {
                best_ii = ii;
                z_star = zb;
            }
        }
        let p_star = rep[z_star];
        if p_star <= 1e-15 {
            return 0.0;
        }

        // Bipartitions de l'ensemble combiné (m_sub, z_sub) en 2 blocs non vides
        let total = m_sub.len() + z_sub.len();
        let half_parts = 1usize << (total - 1);
        let mut min_phi = f64::INFINITY;

        for pmask in 1..half_parts {
            let mut m1 = Vec::new();
            let mut z1 = Vec::new();
            let mut m2 = Vec::new();
            let mut z2 = Vec::new();
            for (idx, &u) in m_sub.iter().enumerate() {
                if ((pmask >> idx) & 1) == 1 {
                    m1.push(u);
                } else {
                    m2.push(u);
                }
            }
            for (idx, &u) in z_sub.iter().enumerate() {
                let bit_idx = m_sub.len() + idx;
                if ((pmask >> bit_idx) & 1) == 1 {
                    z1.push(u);
                } else {
                    z2.push(u);
                }
            }
            // Une partition est désintégrante ssi elle coupe au moins une relation M <-> Z
            // (exclut les partitions qui ne séparent pas du tout M de Z)
            let p_cut = eval_part_prob(is_effect, &m1, &z1, &m2, &z2, z_sub, z_star);
            let phi = id_pos(p_star, p_cut);
            if phi < min_phi {
                min_phi = phi;
                if min_phi <= 1e-15 {
                    return 0.0;
                }
            }
        }
        if min_phi.is_finite() { min_phi } else { 0.0 }
    };

    let mut total_phi_2_2 = 0.0;
    for m_idx in 1..subsets.len() {
        let m_sub = &subsets[m_idx];
        let mut max_phi_e = 0.0f64;
        let mut max_phi_c = 0.0f64;
        for z_idx in 1..subsets.len() {
            let z_sub = &subsets[z_idx];
            let pe = mechanism_phi_dir(m_sub, z_sub, true);
            if pe > max_phi_e {
                max_phi_e = pe;
            }
            let pc = mechanism_phi_dir(m_sub, z_sub, false);
            if pc > max_phi_c {
                max_phi_c = pc;
            }
        }
        total_phi_2_2 += max_phi_e.min(max_phi_c);
    }
    total_phi_2_2
}

// ============================================================================
// 5. ÉVALUATION COMPLÈTE DE J_v2 (FENÊTRES <= 10 + TRANSFORMATIONS T)
// ============================================================================

struct WindowScore {
    veracity: f64,
    g_plus: f64,
    phi_s: f64,
    phi_2_2: f64,
    id_score: f64,
    t_ref_score: f64,
    t_dep_score: f64,
    t_abs_score: f64,
    phi_sharp: f64,
}

struct EvalReport {
    j_v2: f64,
    phi_sharp_avg: f64,
    ver_avg: f64,
    g_plus_avg: f64,
    phi_s_avg: f64,
    phi_2_2_avg: f64,
    t_ref_avg: f64,
    t_dep_avg: f64,
    t_abs_avg: f64,
    r_miss: f64,
    r_cont: f64,
    r_fork_max: f64,
    num_windows: usize,
}

fn eval_single_tpm_bundle(
    tpm: &[Vec<f64>],
    n: usize,
    ve_local: &[usize],
    ve_obs: &[bool],
    veracity: f64,
) -> (f64, f64, f64, f64) {
    let (s_star, g_plus) = find_best_state_and_g_plus(tpm, n, ve_local, ve_obs);
    if g_plus <= 1e-15 || veracity <= 1e-15 {
        return (g_plus, 0.0, 0.0, 0.0);
    }
    let phi_s = compute_phi_s_norm_exact(tpm, n, s_star);
    if phi_s <= 1e-15 {
        return (g_plus, 0.0, 0.0, 0.0);
    }
    let phi_2_2 = compute_phi_2_2_exact(tpm, n, s_star);
    let score = veracity * g_plus * phi_s * phi_2_2;
    (g_plus, phi_s, phi_2_2, score)
}

fn window_veracity(h: &GraphH, rel: &RelationalAnalysis, win: &[usize]) -> f64 {
    let mut err = 0.0;
    for &dst in win {
        for &src in win {
            let aw = h.k[dst][src].abs();
            if aw > 1e-12 {
                err += aw * (1.0 - rel.tau[dst][src]);
            }
        }
    }
    (-BETA_VER * err).exp()
}

fn eval_window(
    h: &GraphH,
    rel: &RelationalAnalysis,
    win: &[usize],
    alt_b_ext: Option<&[f64]>,
) -> WindowScore {
    let n = win.len();
    assert!(n <= 10, "Fenêtre > 10 interdite");
    let mut k_sub = vec![vec![0.0; n]; n];
    let mut b_sub = vec![0.0; n];
    let mut ve_local = Vec::new();
    let mut ve_obs = Vec::new();

    let in_win: BTreeSet<usize> = win.iter().copied().collect();

    // Activation externe a_ext pour conditions de bord figées (hors fenêtre)
    let mut a_ext = vec![0.0; h.m()];
    for i in 0..h.m_e {
        a_ext[i] = if rel.s_obs_ve[i] { 1.0 } else { 0.0 };
    }
    for i in h.m_e..h.m() {
        a_ext[i] = if rel.node_ver[i] >= 0.5 { 1.0 } else { 0.0 };
    }

    for (ui, &dst) in win.iter().enumerate() {
        if dst < h.m_e {
            ve_local.push(ui);
            ve_obs.push(rel.s_obs_ve[dst]);
        }
        let mut ext_input = 0.0;
        for src in 0..h.m() {
            if !in_win.contains(&src) {
                ext_input += h.k[dst][src] * a_ext[src];
            }
        }
        // b[dst] est garanti == 0 pour V_E; ext_input n'existe que si S != V
        b_sub[ui] = h.b[dst] + ext_input;
        for (vi, &src) in win.iter().enumerate() {
            k_sub[ui][vi] = h.k[dst][src];
        }
    }

    let veracity = window_veracity(h, rel, win);
    let tpm_id = build_tpm_node(&k_sub, &b_sub);
    let (g_plus, phi_s, phi_2_2, id_score) =
        eval_single_tpm_bundle(&tpm_id, n, &ve_local, &ve_obs, veracity);

    // T_ref : atténuation de 25% des arêtes + dérive antagoniste sur les biais latents
    let mut k_ref = k_sub.clone();
    let mut b_ref = b_sub.clone();
    for ui in 0..n {
        if win[ui] >= h.m_e {
            b_ref[ui] -= 0.30;
        }
        for vi in 0..n {
            k_ref[ui][vi] *= 0.75;
        }
    }
    let tpm_ref = build_tpm_node(&k_ref, &b_ref);
    let (_, _, _, t_ref_score) =
        eval_single_tpm_bundle(&tpm_ref, n, &ve_local, &ve_obs, veracity);

    // T_dep : déplacement de contexte (échange de fond externe ou dérive asymétrique)
    let mut b_dep = b_sub.clone();
    if let Some(alt) = alt_b_ext {
        for ui in 0..n {
            if win[ui] >= h.m_e {
                b_dep[ui] = h.b[win[ui]] + alt[ui % alt.len()];
            }
        }
    } else {
        for ui in 0..n {
            if win[ui] >= h.m_e {
                let shift = if ui % 2 == 0 { 0.25 } else { -0.25 };
                b_dep[ui] += shift;
            }
        }
    }
    let tpm_dep = build_tpm_node(&k_sub, &b_dep);
    let (_, _, _, t_dep_score) =
        eval_single_tpm_bundle(&tpm_dep, n, &ve_local, &ve_obs, veracity);

    // T_abs : pire ablation (marginalisation causale exacte) d'une feuille observée u in S_E
    let t_abs_score = if ve_local.len() < 2 {
        0.0
    } else {
        let mut worst_abs = f64::INFINITY;
        for &drop_loc in &ve_local {
            let tpm_abs = marginalize_node_out(&tpm_id, n, drop_loc);
            let mut win_abs = Vec::with_capacity(n - 1);
            let mut ve_local_abs = Vec::new();
            let mut ve_obs_abs = Vec::new();
            for (orig_loc, &orig_node) in win.iter().enumerate() {
                if orig_loc == drop_loc {
                    continue;
                }
                let new_loc = win_abs.len();
                win_abs.push(orig_node);
                if orig_node < h.m_e {
                    ve_local_abs.push(new_loc);
                    ve_obs_abs.push(rel.s_obs_ve[orig_node]);
                }
            }
            let ver_abs = window_veracity(h, rel, &win_abs);
            let (_, _, _, sc) =
                eval_single_tpm_bundle(&tpm_abs, n - 1, &ve_local_abs, &ve_obs_abs, ver_abs);
            if sc < worst_abs {
                worst_abs = sc;
            }
        }
        if worst_abs.is_finite() { worst_abs } else { 0.0 }
    };

    let phi_sharp = id_score.min(t_ref_score).min(t_dep_score).min(t_abs_score);

    WindowScore {
        veracity,
        g_plus,
        phi_s,
        phi_2_2,
        id_score,
        t_ref_score,
        t_dep_score,
        t_abs_score,
        phi_sharp,
    }
}

/// Construit des fenêtres déterministes de taille <= 10 couvrant tout H
fn build_windows(h: &GraphH) -> Vec<Vec<usize>> {
    let m = h.m();
    if m <= 10 {
        return vec![(0..m).collect()];
    }
    // Lorsque M > 10 : crée une fenêtre par nœud latent (top-10 voisins + au moins 4 nœuds V_E)
    // de manière à couvrir intégralement V_E et V_H sans biais favorable
    let mut windows: Vec<Vec<usize>> = Vec::new();
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();

    for center in 0..m {
        let mut scored: Vec<(f64, usize)> = (0..m)
            .map(|u| {
                let s = if u == center {
                    1e9
                } else {
                    h.k[u][center].abs() + h.k[center][u].abs()
                };
                (s, u)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));

        let mut win: Vec<usize> = scored.iter().take(10).map(|&(_, u)| u).collect();
        // Garantit au moins 2 nœuds observés S_E dans la fenêtre
        let ve_count = win.iter().filter(|&&u| u < h.m_e).count();
        if ve_count < 2 {
            for ve in 0..h.m_e {
                if !win.contains(&ve) {
                    win.pop();
                    win.push(ve);
                    if win.iter().filter(|&&u| u < h.m_e).count() >= 2 {
                        break;
                    }
                }
            }
        }
        win.sort_unstable();
        if seen.insert(win.clone()) {
            windows.push(win);
        }
    }
    windows
}

fn eval_j_v2(h: &GraphH, eff: &[u8]) -> EvalReport {
    let rel = analyze_relations(h, eff);
    let windows = build_windows(h);

    // Pré-calcule les fonds externes de chaque fenêtre pour T_dep multi-fenêtres
    let ext_profiles: Vec<Vec<f64>> = windows
        .iter()
        .map(|win| {
            let in_win: BTreeSet<usize> = win.iter().copied().collect();
            win.iter()
                .map(|&dst| {
                    let mut ext = 0.0;
                    for src in 0..h.m() {
                        if !in_win.contains(&src) {
                            let act = if src < h.m_e {
                                if rel.s_obs_ve[src] { 1.0 } else { 0.0 }
                            } else if rel.node_ver[src] >= 0.5 {
                                1.0
                            } else {
                                0.0
                            };
                            ext += h.k[dst][src] * act;
                        }
                    }
                    ext
                })
                .collect()
        })
        .collect();

    let mut sum_phi_sharp = 0.0;
    let mut sum_ver = 0.0;
    let mut sum_g = 0.0;
    let mut sum_ps = 0.0;
    let mut sum_p22 = 0.0;
    let mut sum_ref = 0.0;
    let mut sum_dep = 0.0;
    let mut sum_abs = 0.0;

    for (idx, win) in windows.iter().enumerate() {
        let alt = if windows.len() > 1 {
            Some(ext_profiles[(idx + 1) % windows.len()].as_slice())
        } else {
            None
        };
        let ws = eval_window(h, &rel, win, alt);
        sum_phi_sharp += ws.phi_sharp;
        sum_ver += ws.veracity;
        sum_g += ws.g_plus;
        sum_ps += ws.phi_s;
        sum_p22 += ws.phi_2_2;
        sum_ref += ws.t_ref_score;
        sum_dep += ws.t_dep_score;
        sum_abs += ws.t_abs_score;
    }

    let nw = windows.len() as f64;
    let phi_sharp_avg = sum_phi_sharp / nw;
    let j_v2 = phi_sharp_avg - LAMBDA_REL * (rel.r_miss + rel.r_cont);

    EvalReport {
        j_v2,
        phi_sharp_avg,
        ver_avg: sum_ver / nw,
        g_plus_avg: sum_g / nw,
        phi_s_avg: sum_ps / nw,
        phi_2_2_avg: sum_p22 / nw,
        t_ref_avg: sum_ref / nw,
        t_dep_avg: sum_dep / nw,
        t_abs_avg: sum_abs / nw,
        r_miss: rel.r_miss,
        r_cont: rel.r_cont,
        r_fork_max: rel.r_fork_max,
        num_windows: windows.len(),
    }
}

// ============================================================================
// 6. CONSTRUCTION DES CANDIDATS PAR ÉPISODE
// ============================================================================

/// Construit H_pavage : 1 nœud par classe d'octets distincte, K = 0
fn make_pavage(eff: &[u8]) -> GraphH {
    let mut uniq: Vec<u8> = eff.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let m_e = uniq.len();
    let anchors: Vec<Vec<(usize, usize)>> = uniq.iter().map(|&b| byte_positions(eff, b)).collect();
    let names: Vec<&str> = vec!["byte"; m_e];
    GraphH::new(m_e, 0, names, anchors)
}

/// Construit H_bloc : bloc excitateur dense K[dst][src] = 2.0 (dst != src)
fn make_bloc_dense(base: &GraphH) -> GraphH {
    let mut h = base.clone();
    let m = h.m();
    for dst in 0..m {
        for src in 0..m {
            if dst != src {
                h.k[dst][src] = 2.0;
            } else {
                h.k[dst][src] = 0.0;
            }
        }
    }
    for i in h.m_e..m {
        h.b[i] = -1.0;
    }
    h
}

/// Construit H_feedforward : garde uniquement les arêtes vraies descendantes et horizontales
/// (supprime toutes les boucles de retour ascendantes)
fn make_feedforward(vraie: &GraphH, eff: &[u8]) -> GraphH {
    let rel = analyze_relations(vraie, eff);
    let mut h = vraie.clone();
    let m = h.m();
    for dst in 0..m {
        for src in 0..m {
            if let (Some(ls), Some(ld)) = (rel.levels[src], rel.levels[dst]) {
                if ls < ld {
                    h.k[dst][src] = 0.0; // Coupe le retour enfant -> parent
                }
            }
        }
    }
    h
}

/// Ajoute une rustine parasite reliant deux nœuds observés non adjacents (raccourci faux)
fn make_rustine_fausse(vraie: &GraphH, bad_c1: usize, bad_c2: usize) -> GraphH {
    let mut h = vraie.clone();
    let m_old = h.m();
    h.m_h += 1;
    h.names.push("R_fausse".to_string());
    for row in &mut h.k {
        row.push(0.0);
    }
    h.k.push(vec![0.0; m_old + 1]);
    h.b.push(-1.5);
    h.add_loop(m_old, bad_c1, 2.0, 2.0);
    h.add_loop(m_old, bad_c2, 2.0, 2.0);
    h
}

/// Ajoute une rustine clone : duplique exactement un nœud latent valide `orig_lat`
/// (zéro mensonge relationnel -> test pur d'anti-redondance IIT!)
fn make_rustine_clone(vraie: &GraphH, orig_lat: usize) -> GraphH {
    let mut h = vraie.clone();
    let m_old = h.m();
    h.m_h += 1;
    h.names.push(format!("{}_clone", h.names[orig_lat]));
    for row in &mut h.k {
        row.push(0.0);
    }
    h.k.push(vec![0.0; m_old + 1]);
    h.b.push(h.b[orig_lat]);
    for u in 0..m_old {
        h.k[u][m_old] = h.k[u][orig_lat];
        h.k[m_old][u] = h.k[orig_lat][u];
    }
    h
}

// --- Episode 1: ABCDABCD ---
fn build_ep1_vraie(eff: &[u8]) -> GraphH {
    // V_E: 0:A, 1:B, 2:C, 3:D | V_H: 4:X(AB), 5:Y(CD), 6:S(XY)
    let anchors = vec![
        byte_positions(eff, b'A'),
        byte_positions(eff, b'B'),
        byte_positions(eff, b'C'),
        byte_positions(eff, b'D'),
    ];
    let mut h = GraphH::new(4, 3, vec!["A", "B", "C", "D", "X", "Y", "S"], anchors);
    // Adjacences de surface
    h.set_edge(0, 1, 1.8); // A -> B
    h.set_edge(1, 2, 1.8); // B -> C
    h.set_edge(2, 3, 1.8); // C -> D
    // Boucles causales synergiques
    h.add_loop(4, 0, 2.2, 2.2); // X <-> A
    h.add_loop(4, 1, 2.2, 2.2); // X <-> B
    h.add_loop(5, 2, 2.2, 2.2); // Y <-> C
    h.add_loop(5, 3, 2.2, 2.2); // Y <-> D
    h.add_loop(6, 4, 2.4, 2.4); // S <-> X
    h.add_loop(6, 5, 2.4, 2.4); // S <-> Y
    h.set_latent_bias(4, -2.2);
    h.set_latent_bias(5, -2.2);
    h.set_latent_bias(6, -2.4);
    h
}

// --- Episode 2: ABCDABEF ---
fn build_ep2_vraie(eff: &[u8]) -> GraphH {
    // V_E: 0:A, 1:B, 2:C, 3:D, 4:E, 5:F | V_H: 6:X(AB), 7:Y(CD), 8:Z(EF), 9:R1(XY), 10:R2(XZ)
    // Total M = 11 > 10 -> teste aussi le fenêtrage multi-fenêtres N = 10 !
    let anchors = vec![
        byte_positions(eff, b'A'),
        byte_positions(eff, b'B'),
        byte_positions(eff, b'C'),
        byte_positions(eff, b'D'),
        byte_positions(eff, b'E'),
        byte_positions(eff, b'F'),
    ];
    let mut h = GraphH::new(
        6,
        5,
        vec!["A", "B", "C", "D", "E", "F", "X", "Y", "Z", "R1", "R2"],
        anchors,
    );
    h.set_edge(0, 1, 1.8); // A -> B
    h.set_edge(1, 2, 1.6); // B -> C
    h.set_edge(2, 3, 1.8); // C -> D
    h.set_edge(3, 0, 1.4); // D -> A (transition R1 -> R2 dans ABCDABEF)
    h.set_edge(1, 4, 1.6); // B -> E
    h.set_edge(4, 5, 1.8); // E -> F

    h.add_loop(6, 0, 2.2, 2.2); // X <-> A
    h.add_loop(6, 1, 2.2, 2.2); // X <-> B
    h.add_loop(7, 2, 2.2, 2.2); // Y <-> C
    h.add_loop(7, 3, 2.2, 2.2); // Y <-> D
    h.add_loop(8, 4, 2.2, 2.2); // Z <-> E
    h.add_loop(8, 5, 2.2, 2.2); // Z <-> F

    h.add_loop(9, 6, 2.2, 2.2);  // R1 <-> X
    h.add_loop(9, 7, 2.2, 2.2);  // R1 <-> Y
    h.add_loop(10, 6, 2.2, 2.2); // R2 <-> X
    h.add_loop(10, 8, 2.2, 2.2); // R2 <-> Z

    for lat in 6..11 {
        h.set_latent_bias(lat, -2.2);
    }
    h
}

// --- Episode 3: AB#BC#ABC#ABC (Non-injectivité / Ambiguïté) ---
fn build_ep3_vraie(eff: &[u8]) -> GraphH {
    // V_E: 0:A, 1:B, 2:C, 3:#
    // V_H: 4:L(AB), 5:R(BC), 6:S1(LC), 7:S2(AR), 8:M_amb(S1|S2), 9:Seg(# M_amb)
    // Total M = 10 exactement!
    let anchors = vec![
        byte_positions(eff, b'A'),
        byte_positions(eff, b'B'),
        byte_positions(eff, b'C'),
        byte_positions(eff, b'#'),
    ];
    let mut h = GraphH::new(
        4,
        6,
        vec!["A", "B", "C", "#", "L", "R", "S1", "S2", "M_amb", "Seg"],
        anchors,
    );
    // Adjacences locales de surface
    h.set_edge(0, 1, 1.5); // A -> B
    h.set_edge(1, 2, 1.5); // B -> C
    h.set_edge(1, 3, 1.2); // B -> #
    h.set_edge(3, 1, 1.2); // # -> B
    h.set_edge(2, 3, 1.5); // C -> #

    // Niveau 1 : L = AB, R = BC
    h.add_loop(4, 0, 2.2, 2.2); // L <-> A
    h.add_loop(4, 1, 2.2, 2.2); // L <-> B
    h.add_loop(5, 1, 2.2, 2.2); // R <-> B
    h.add_loop(5, 2, 2.2, 2.2); // R <-> C

    // Niveau 2 : deux dérivations concurrentes de "ABC"
    h.add_loop(6, 4, 2.2, 2.2); // S1 <-> L
    h.add_loop(6, 2, 2.2, 2.2); // S1 <-> C
    h.add_loop(7, 0, 2.2, 2.2); // S2 <-> A
    h.add_loop(7, 5, 2.2, 2.2); // S2 <-> R

    // Compétition inhibitrice vérifiée entre les deux dérivations concurrentes S1 et S2
    h.set_edge(6, 7, -0.8);
    h.set_edge(7, 6, -0.8);

    // Niveau 3 : méta-nœud de non-injectivité M_amb chapeautant S1 et S2
    h.add_loop(8, 6, 2.5, 2.2); // M_amb <-> S1
    h.add_loop(8, 7, 2.5, 2.2); // M_amb <-> S2

    // Niveau 4 : ancrage du séparateur # avec M_amb
    h.add_loop(9, 3, 2.2, 2.2); // Seg <-> #
    h.add_loop(9, 8, 2.2, 2.2); // Seg <-> M_amb

    h.set_latent_bias(4, -2.0);
    h.set_latent_bias(5, -2.0);
    h.set_latent_bias(6, -1.8);
    h.set_latent_bias(7, -1.8);
    h.set_latent_bias(8, -1.5);
    h.set_latent_bias(9, -2.0);
    h
}

/// Candidat mono-interprétation sur Ep3 : ne retient que S1=(AB)C, ignore S2 et M_amb
fn build_ep3_mono(eff: &[u8]) -> GraphH {
    // V_E: 0:A, 1:B, 2:C, 3:# | V_H: 4:L(AB), 5:R(BC), 6:S1(LC), 7:Seg(# S1)
    let anchors = vec![
        byte_positions(eff, b'A'),
        byte_positions(eff, b'B'),
        byte_positions(eff, b'C'),
        byte_positions(eff, b'#'),
    ];
    let mut h = GraphH::new(
        4,
        4,
        vec!["A", "B", "C", "#", "L", "R", "S1", "Seg"],
        anchors,
    );
    h.set_edge(0, 1, 1.5);
    h.set_edge(1, 2, 1.5);
    h.set_edge(1, 3, 1.2);
    h.set_edge(3, 1, 1.2);
    h.set_edge(2, 3, 1.5);

    h.add_loop(4, 0, 2.2, 2.2);
    h.add_loop(4, 1, 2.2, 2.2);
    h.add_loop(5, 1, 2.2, 2.2);
    h.add_loop(5, 2, 2.2, 2.2);
    h.add_loop(6, 4, 2.2, 2.2);
    h.add_loop(6, 2, 2.2, 2.2);
    h.add_loop(7, 3, 2.2, 2.2);
    h.add_loop(7, 6, 2.2, 2.2);

    h.set_latent_bias(4, -2.0);
    h.set_latent_bias(5, -2.0);
    h.set_latent_bias(6, -1.8);
    h.set_latent_bias(7, -2.0);
    h
}

// ============================================================================
// 7. EXÉCUTION DU BANC DE FALSIFICATION
// ============================================================================

fn print_header() {
    println!(
        "{:<18} | {:>8} | {:>7} | {:>5} | {:>5} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5} | {:>5} | {:>5} | {:>2}",
        "Candidat",
        "J_v2",
        "phi#",
        "Ver",
        "G_E+",
        "phi_s",
        "Phi22",
        "T_ref",
        "T_abs",
        "r_mis",
        "r_cnt",
        "r_frk",
        "W"
    );
    println!("{}", "-".repeat(120));
}

fn print_row(label: &str, r: &EvalReport) {
    println!(
        "{:<18} | {:>8.4} | {:>7.4} | {:>5.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>6.4} | {:>6.4} | {:>5.3} | {:>5.3} | {:>5.3} | {:>2}",
        label,
        r.j_v2,
        r.phi_sharp_avg,
        r.ver_avg,
        r.g_plus_avg,
        r.phi_s_avg,
        r.phi_2_2_avg,
        r.t_ref_avg,
        r.t_abs_avg,
        r.r_miss,
        r.r_cont,
        r.r_fork_max,
        r.num_windows
    );
}

fn main() {
    let episodes = generate_episodes();
    let mut all_core_pass = true;

    for (ep_idx, ep) in episodes.iter().enumerate() {
        println!("\n========================================================================================================================");
        println!(
            "EPISODE {}: {} — {} | eff = \"{}\" ({} octets)",
            ep_idx + 1,
            ep.name,
            ep.description,
            String::from_utf8_lossy(&ep.eff),
            ep.eff.len()
        );
        println!("========================================================================================================================");
        print_header();

        let (h_vraie, bad_pair, clone_idx) = match ep_idx {
            0 => (build_ep1_vraie(&ep.eff), (0, 2), 4),       // faux lien A-C, clone de X
            1 => (build_ep2_vraie(&ep.eff), (0, 4), 6),       // faux lien A-E, clone de X
            _ => (build_ep3_vraie(&ep.eff), (0, 2), 4),       // faux lien A-C, clone de L
        };

        let candidates: Vec<(&str, GraphH)> = {
            let mut v = vec![
                ("H_vraie", h_vraie.clone()),
                ("H_pavage", make_pavage(&ep.eff)),
                ("H_bloc", make_bloc_dense(&h_vraie)),
                ("H_feedforward", make_feedforward(&h_vraie, &ep.eff)),
                (
                    "H_rustine_fausse",
                    make_rustine_fausse(&h_vraie, bad_pair.0, bad_pair.1),
                ),
                ("H_rustine_clone", make_rustine_clone(&h_vraie, clone_idx)),
            ];
            if ep_idx == 2 {
                v.push(("H_mono (sans amb)", build_ep3_mono(&ep.eff)));
            }
            v
        };

        let mut scores: HashMap<&str, EvalReport> = HashMap::new();
        for (label, cand) in &candidates {
            let rep = eval_j_v2(cand, &ep.eff);
            print_row(label, &rep);
            scores.insert(*label, rep);
        }

        let j_v = scores["H_vraie"].j_v2;
        let j_p = scores["H_pavage"].j_v2;
        let j_b = scores["H_bloc"].j_v2;
        let j_ff = scores["H_feedforward"].j_v2;
        let j_rf = scores["H_rustine_fausse"].j_v2;
        let j_rc = scores["H_rustine_clone"].j_v2;

        let pass_pavage = j_v > j_p;
        let pass_bloc = j_v > j_b;
        let pass_ff = j_v > j_ff && scores["H_feedforward"].phi_s_avg <= 1e-12;
        let pass_rf = j_v > j_rf;
        let pass_rc = j_v > j_rc;

        println!("\nVerdicts {}:", ep.name);
        println!("  [{}] J(H_vraie) > J(H_pavage)         ({:.4} vs {:.4})", if pass_pavage { "PASS" } else { "FAIL" }, j_v, j_p);
        println!("  [{}] J(H_vraie) > J(H_bloc)           ({:.4} vs {:.4})", if pass_bloc { "PASS" } else { "FAIL" }, j_v, j_b);
        println!("  [{}] J(H_vraie) > J(H_ff) & phi_s=0   ({:.4} vs {:.4}, phi_s={:.2e})", if pass_ff { "PASS" } else { "FAIL" }, j_v, j_ff, scores["H_feedforward"].phi_s_avg);
        println!("  [{}] J(H_vraie) > J(H_rustine_fausse) ({:.4} vs {:.4})", if pass_rf { "PASS" } else { "FAIL" }, j_v, j_rf);
        println!("  [{}] J(H_vraie) > J(H_rustine_clone)  ({:.4} vs {:.4})  <-- stress-test anti-redondance", if pass_rc { "PASS" } else { "FAIL" }, j_v, j_rc);

        if ep_idx == 2 {
            let j_m = scores["H_mono (sans amb)"].j_v2;
            let pass_amb = j_v > j_m;
            println!(
                "  [{}] J(H_vraie) > J(H_mono)           ({:.4} vs {:.4})  <-- stress-test explication maximale",
                if pass_amb { "PASS" } else { "FAIL" },
                j_v,
                j_m
            );
        }

        if !(pass_pavage && pass_bloc && pass_ff && pass_rf) {
            all_core_pass = false;
        }
    }

    println!("\n========================================================================================================================");
    println!(
        "BILAN NOYAU (pavage, bloc, feedforward, rustine_fausse): {}",
        if all_core_pass { "TOUT PASSE" } else { "ÉCHEC DÉTECTÉ — J_v2 À CORRIGER AVANT ENTRAÎNEMENT" }
    );
}
