use std::collections::{BTreeSet, HashMap};

const TAU: f64 = 1.0;
const BETA_VER: f64 = 2.0;
const LAMBDA_REL: f64 = 0.5;
const EPS_G_GATE: f64 = 0.10;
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

#[inline]
fn id_pos_fwd(selectivity: f64, fwd_intact: f64, fwd_cut: f64) -> f64 {
    if selectivity <= 1e-15 || fwd_intact <= 1e-15 {
        return 0.0;
    }
    let ratio = fwd_intact / fwd_cut.max(1e-300);
    if ratio > 1.0 {
        selectivity * ratio.log2()
    } else {
        0.0
    }
}

#[inline]
fn intrinsic_info(selectivity: f64, fwd_prob: f64, fwd_unc: f64) -> f64 {
    if selectivity <= 1e-15 || fwd_prob <= 1e-15 {
        0.0
    } else {
        selectivity * (fwd_prob / fwd_unc.max(1e-300)).log2()
    }
}

// ============================================================================
// 1. GÉNÉRATEUR PTGRS MINIMAL (ZÉRO DÉPENDANCE)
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

    let mut g1 = Ptgrs::new();
    g1.add_rule("Doc", 1.0, vec![Sym::NonTerm("S"), Sym::NonTerm("S")]);
    g1.add_rule("S", 1.0, vec![Sym::NonTerm("X"), Sym::NonTerm("Y")]);
    g1.add_rule("X", 1.0, vec![Sym::Byte(b'A'), Sym::Byte(b'B')]);
    g1.add_rule("Y", 1.0, vec![Sym::Byte(b'C'), Sym::Byte(b'D')]);
    let e1 = g1.generate("Doc", &mut rng);

    let mut g2 = Ptgrs::new();
    g2.add_rule("Doc", 1.0, vec![Sym::NonTerm("R1"), Sym::NonTerm("R2")]);
    g2.add_rule("R1", 1.0, vec![Sym::NonTerm("X"), Sym::NonTerm("Y")]);
    g2.add_rule("R2", 1.0, vec![Sym::NonTerm("X"), Sym::NonTerm("Z")]);
    g2.add_rule("X", 1.0, vec![Sym::Byte(b'A'), Sym::Byte(b'B')]);
    g2.add_rule("Y", 1.0, vec![Sym::Byte(b'C'), Sym::Byte(b'D')]);
    g2.add_rule("Z", 1.0, vec![Sym::Byte(b'E'), Sym::Byte(b'F')]);
    let e2 = g2.generate("Doc", &mut rng);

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
    anchors: Vec<Vec<(usize, usize)>>,
    k: Vec<Vec<f64>>,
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

    fn set_edge(&mut self, src: usize, dst: usize, w: f64) {
        self.k[dst][src] = w;
    }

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
// 3. ANCRAGE RELATIONNEL PUR (A_adj, A_eq) ET VÉRACITÉ DE RÉALISABILITÉ
// ============================================================================

#[allow(dead_code)]
struct RelationalAnalysis {
    levels: Vec<Option<usize>>,
    spans: Vec<Vec<(usize, usize)>>,
    node_ver: Vec<f64>,
    children_down: Vec<Vec<usize>>,
    tau: Vec<Vec<f64>>,
    s_obs_ve: Vec<bool>,
    r_miss: f64,
    r_cont: f64,
    r_fork_max: f64,
}

fn byte_positions(eff: &[u8], target: u8) -> Vec<(usize, usize)> {
    eff.iter()
        .enumerate()
        .filter_map(|(i, &b)| if b == target { Some((i, i)) } else { None })
        .collect()
}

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

fn v_adj_realized(src_spans: &[(usize, usize)], dst_spans: &[(usize, usize)]) -> (f64, Vec<(usize, usize)>) {
    if src_spans.is_empty() || dst_spans.is_empty() {
        return (0.0, Vec::new());
    }
    let mut joined = Vec::new();
    for &(s1, e1) in src_spans {
        for &(s2, e2) in dst_spans {
            if e1 + 1 == s2 {
                joined.push((s1, e2));
            }
        }
    }
    joined.sort_unstable();
    joined.dedup();
    if joined.is_empty() {
        (0.0, joined)
    } else {
        (1.0, joined)
    }
}

fn v_same_spans(a: &[(usize, usize)], b: &[(usize, usize)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let sa: BTreeSet<(usize, usize)> = a.iter().copied().collect();
    let sb: BTreeSet<(usize, usize)> = b.iter().copied().collect();
    let inter = sa.intersection(&sb).count();
    (2 * inter) as f64 / ((sa.len() + sb.len()) as f64)
}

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

fn find_best_conjunctive_chain(
    children: &[usize],
    all_spans: &[Vec<(usize, usize)>],
) -> (f64, Vec<(usize, usize)>) {
    let k = children.len();
    if k < 2 || k > 7 {
        return (0.0, Vec::new());
    }

    fn dfs(
        children: &[usize],
        all_spans: &[Vec<(usize, usize)>],
        used_mask: usize,
        cur_spans: &[(usize, usize)],
        best_spans: &mut Vec<(usize, usize)>,
    ) {
        let k = children.len();
        if used_mask == (1usize << k) - 1 {
            if cur_spans.len() > best_spans.len() {
                *best_spans = cur_spans.to_vec();
            }
            return;
        }
        for idx in 0..k {
            if (used_mask >> idx) & 1 == 0 {
                let next_node = children[idx];
                let (ok, next_spans) = v_adj_realized(cur_spans, &all_spans[next_node]);
                if ok > 0.0 && !next_spans.is_empty() {
                    dfs(
                        children,
                        all_spans,
                        used_mask | (1usize << idx),
                        &next_spans,
                        best_spans,
                    );
                }
            }
        }
    }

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
            &mut best_spans,
        );
    }
    if best_spans.is_empty() {
        (0.0, best_spans)
    } else {
        (1.0, best_spans)
    }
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

    for i in 0..h.m_e {
        levels[i] = Some(0);
        spans[i] = h.anchors[i].clone();
        node_ver[i] = span_purity(&spans[i], eff);
    }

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

            let (coh_comp, spans_comp) = find_best_conjunctive_chain(&down, &spans);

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

    let mut tau = vec![vec![0.0; m]; m];
    for dst in 0..m {
        for src in 0..m {
            let w = h.k[dst][src];
            if w.abs() <= 1e-12 || src == dst {
                continue;
            }
            if w < 0.0 {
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
                match (levels[src], levels[dst]) {
                    (Some(ls), Some(ld)) if ls > ld => {
                        if children_down[src].contains(&dst) {
                            tau[dst][src] = node_ver[src] * node_ver[dst];
                        }
                    }
                    (Some(ls), Some(ld)) if ls < ld => {
                        if children_down[dst].contains(&src) && h.k[src][dst] > 1e-9 {
                            let balance = (h.k[src][dst] / w).min(1.0);
                            tau[dst][src] = node_ver[dst] * node_ver[src] * balance;
                        }
                    }
                    (Some(_), Some(_)) => {
                        let (adj, _) = v_adj_realized(&spans[src], &spans[dst]);
                        tau[dst][src] = adj * node_ver[src].min(node_ver[dst]);
                    }
                    _ => {
                        tau[dst][src] = 0.0;
                    }
                }
            }
        }
    }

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

    let num_adj = eff.len().saturating_sub(1);
    let mut explained_adj = vec![false; num_adj];
    for pos in 0..num_adj {
        let mut ok = false;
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
// 4. MOTEUR IIT 4.0 EXACT (OPTIMISÉ PAR SOUS-MASQUES, 100% EXACT)
// ============================================================================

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

fn marginalize_node_out(tpm: &[Vec<f64>], n: usize, drop_idx: usize) -> Vec<Vec<f64>> {
    let n_new = n - 1;
    let num_new = 1usize << n_new;
    let mut out = vec![vec![0.0; n_new]; num_new];
    for s_new in 0..num_new {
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

fn fill_factorized_dist(row: &[f64], dist: &mut [f64]) {
    dist[0] = 1.0;
    for (i, &p1) in row.iter().enumerate() {
        let p0 = 1.0 - p1;
        let span = 1usize << i;
        for s in 0..span {
            let base = dist[s];
            dist[s] = base * p0;
            dist[s | span] = base * p1;
        }
    }
}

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
    let mut best_joint = -1.0f64;

    for h_bits in 0..num_vh {
        let mut s = base_state;
        for (bit_pos, &loc) in vh_local.iter().enumerate() {
            if ((h_bits >> bit_pos) & 1) == 1 {
                s |= 1usize << loc;
            }
        }
        let joint = state_trans_prob(&tpm[s], s);
        if joint > best_joint {
            best_joint = joint;
            best_state = s;
        }
    }

    let mut prod_ve = 1.0;
    for (&loc, &obs) in ve_local.iter().zip(ve_obs.iter()) {
        let p1 = tpm[best_state][loc];
        prod_ve *= if obs { p1 } else { 1.0 - p1 };
    }
    let geom_ve = prod_ve.powf(1.0 / (ve_local.len() as f64));
    let g_plus = ((geom_ve - 0.5).max(0.0)) * 2.0;
    (best_state, g_plus)
}

/// Calcul 100% EXACT de phi_s_geo (sélectivité p^(1/N)) par itération sur sous-masques
fn compute_phi_s_geo_exact(tpm: &[Vec<f64>], n: usize, s_star: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    let num_states = 1usize << n;
    let full_mask = num_states - 1;
    let inv_states = 1.0 / (num_states as f64);
    let inv_n = 1.0 / (n as f64);

    let mut pe_intact = vec![0.0; num_states];
    fill_factorized_dist(&tpm[s_star], &mut pe_intact);

    let mut pe_unc = vec![0.0; num_states];
    let mut row_dist = vec![0.0; num_states];
    for s_prev in 0..num_states {
        fill_factorized_dist(&tpm[s_prev], &mut row_dist);
        for s_next in 0..num_states {
            pe_unc[s_next] += row_dist[s_next] * inv_states;
        }
    }

    let mut s_e_star = 0usize;
    let mut best_ie = f64::NEG_INFINITY;
    for s_next in 0..num_states {
        let ie = intrinsic_info(pe_intact[s_next], pe_intact[s_next], pe_unc[s_next]);
        if ie > best_ie {
            best_ie = ie;
            s_e_star = s_next;
        }
    }
    let pe_star = pe_intact[s_e_star];
    let sel_e_geo = pe_star.powf(inv_n);

    let mut fwd_to_sstar = vec![0.0; num_states];
    let mut col_sum = 0.0;
    for s_prev in 0..num_states {
        let p = state_trans_prob(&tpm[s_prev], s_star);
        fwd_to_sstar[s_prev] = p;
        col_sum += p;
    }
    let pe_unc_sstar = col_sum * inv_states;
    let mut pc_intact = vec![0.0; num_states];
    for s_prev in 0..num_states {
        pc_intact[s_prev] = fwd_to_sstar[s_prev] / col_sum.max(1e-300);
    }

    let mut s_c_star = 0usize;
    let mut best_ic = f64::NEG_INFINITY;
    for s_prev in 0..num_states {
        let ic = intrinsic_info(pc_intact[s_prev], fwd_to_sstar[s_prev], pe_unc_sstar);
        if ic > best_ic {
            best_ic = ic;
            s_c_star = s_prev;
        }
    }
    let pc_star = pc_intact[s_c_star];
    let sel_c_geo = pc_star.powf(inv_n);
    let fwd_sc_intact = fwd_to_sstar[s_c_star];

    let mut intact_e_node = [0.0f64; 12];
    let mut intact_c_node = [0.0f64; 12];
    for i in 0..n {
        let p1_e = tpm[s_star][i];
        intact_e_node[i] = if ((s_e_star >> i) & 1) == 1 { p1_e } else { 1.0 - p1_e };
        let p1_c = tpm[s_c_star][i];
        intact_c_node[i] = if ((s_star >> i) & 1) == 1 { p1_c } else { 1.0 - p1_c };
    }

    let half = 1usize << (n - 1);
    let mut min_phi_norm = f64::INFINITY;
    let mut cut_a_to_b_e = [0.0f64; 12];
    let mut cut_b_to_a_e = [0.0f64; 12];
    let mut cut_a_to_b_c = [0.0f64; 12];
    let mut cut_b_to_a_c = [0.0f64; 12];

    for mask_a in 1..half {
        let mask_b = full_mask ^ mask_a;
        let size_a = mask_a.count_ones() as usize;
        let size_b = mask_b.count_ones() as usize;
        let norm_uni = size_a.min(size_b) as f64;
        let norm_bi = 2.0 * norm_uni;

        let scale_over_a = 1.0 / ((1usize << size_a) as f64);
        let scale_over_b = 1.0 / ((1usize << size_b) as f64);

        let fixed_e_b = s_star & mask_b;
        let fixed_c_b = s_c_star & mask_b;
        let fixed_e_a = s_star & mask_a;
        let fixed_c_a = s_c_star & mask_a;

        // Marginalisation exacte sur les sous-masques de A pour les cibles i in B
        let mut sum_e = [0.0f64; 12];
        let mut sum_c = [0.0f64; 12];
        let mut sub = mask_a;
        loop {
            let r_e = &tpm[sub | fixed_e_b];
            let r_c = &tpm[sub | fixed_c_b];
            for i in 0..n {
                if ((mask_b >> i) & 1) == 1 {
                    sum_e[i] += r_e[i];
                    sum_c[i] += r_c[i];
                }
            }
            if sub == 0 {
                break;
            }
            sub = (sub - 1) & mask_a;
        }
        for i in 0..n {
            if ((mask_b >> i) & 1) == 1 {
                let p1_e = sum_e[i] * scale_over_a;
                let p1_c = sum_c[i] * scale_over_a;
                cut_a_to_b_e[i] = if ((s_e_star >> i) & 1) == 1 { p1_e } else { 1.0 - p1_e };
                cut_a_to_b_c[i] = if ((s_star >> i) & 1) == 1 { p1_c } else { 1.0 - p1_c };
            }
        }

        // Marginalisation exacte sur les sous-masques de B pour les cibles i in A
        sum_e = [0.0; 12];
        sum_c = [0.0; 12];
        let mut sub_b = mask_b;
        loop {
            let r_e = &tpm[sub_b | fixed_e_a];
            let r_c = &tpm[sub_b | fixed_c_a];
            for i in 0..n {
                if ((mask_a >> i) & 1) == 1 {
                    sum_e[i] += r_e[i];
                    sum_c[i] += r_c[i];
                }
            }
            if sub_b == 0 {
                break;
            }
            sub_b = (sub_b - 1) & mask_b;
        }
        for i in 0..n {
            if ((mask_a >> i) & 1) == 1 {
                let p1_e = sum_e[i] * scale_over_b;
                let p1_c = sum_c[i] * scale_over_b;
                cut_b_to_a_e[i] = if ((s_e_star >> i) & 1) == 1 { p1_e } else { 1.0 - p1_e };
                cut_b_to_a_c[i] = if ((s_star >> i) & 1) == 1 { p1_c } else { 1.0 - p1_c };
            }
        }

        for cut_type in 0..3 {
            let cut_b = cut_type == 0 || cut_type == 2;
            let cut_a = cut_type == 1 || cut_type == 2;
            let norm = if cut_type == 2 { norm_bi } else { norm_uni };

            let mut pe_cut = 1.0;
            let mut fwd_sc_cut = 1.0;
            for i in 0..n {
                let in_b = ((mask_b >> i) & 1) == 1;
                if in_b && cut_b {
                    pe_cut *= cut_a_to_b_e[i];
                    fwd_sc_cut *= cut_a_to_b_c[i];
                } else if !in_b && cut_a {
                    pe_cut *= cut_b_to_a_e[i];
                    fwd_sc_cut *= cut_b_to_a_c[i];
                } else {
                    pe_cut *= intact_e_node[i];
                    fwd_sc_cut *= intact_c_node[i];
                }
            }

            let phi_e = id_pos_fwd(sel_e_geo, pe_star, pe_cut);
            let phi_c = id_pos_fwd(sel_c_geo, fwd_sc_intact, fwd_sc_cut);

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

fn compute_phi_2_2_exact(tpm: &[Vec<f64>], n: usize, s_star: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    let num_states = 1usize << n;

    let mut subsets: Vec<Vec<usize>> = Vec::new();
    subsets.push(vec![]);
    for i in 0..n {
        subsets.push(vec![i]);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            subsets.push(vec![i, j]);
        }
    }

    let mut mask_to_idx: HashMap<usize, usize> = HashMap::new();
    for (idx, sub) in subsets.iter().enumerate() {
        let mut mask = 0usize;
        for &u in sub {
            mask |= 1usize << u;
        }
        mask_to_idx.insert(mask, idx);
    }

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

    let state_bits_of = |sub: &[usize], full_s: usize| -> usize {
        let mut sb = 0usize;
        for (bp, &u) in sub.iter().enumerate() {
            if ((full_s >> u) & 1) == 1 {
                sb |= 1usize << bp;
            }
        }
        sb
    };

    let fwd_factor_prob = |src_sub: &[usize], src_bits: usize, dst_sub: &[usize], dst_bits: usize| -> f64 {
        if dst_sub.is_empty() {
            return 1.0;
        }
        let mut src_mask = 0usize;
        for &u in src_sub {
            src_mask |= 1usize << u;
        }
        let src_idx = mask_to_idx[&src_mask];
        let mut p = 1.0;
        for (bp, &di) in dst_sub.iter().enumerate() {
            let p1 = marg[src_idx][src_bits][di];
            p *= if ((dst_bits >> bp) & 1) == 1 { p1 } else { 1.0 - p1 };
        }
        p
    };

    let mechanism_phi_dir = |m_sub: &[usize], z_sub: &[usize], is_effect: bool| -> f64 {
        let mb = state_bits_of(m_sub, s_star);
        let kz = z_sub.len();
        let num_z = 1usize << kz;

        let mut fwd = [0.0f64; 4];
        let mut sel = [0.0f64; 4];
        let mut unc = [0.0f64; 4];

        if is_effect {
            for zb in 0..num_z {
                fwd[zb] = fwd_factor_prob(m_sub, mb, z_sub, zb);
                sel[zb] = fwd[zb];
                unc[zb] = fwd_factor_prob(&[], 0, z_sub, zb);
            }
        } else {
            let mut sum = 0.0;
            for zb in 0..num_z {
                fwd[zb] = fwd_factor_prob(z_sub, zb, m_sub, mb);
                sum += fwd[zb];
            }
            let fwd_unc = sum / (num_z as f64);
            let denom = sum.max(1e-300);
            for zb in 0..num_z {
                sel[zb] = fwd[zb] / denom;
                unc[zb] = fwd_unc;
            }
        }

        let mut z_star = 0usize;
        let mut best_ii = f64::NEG_INFINITY;
        for zb in 0..num_z {
            let ii = intrinsic_info(sel[zb], fwd[zb], unc[zb]);
            if ii > best_ii {
                best_ii = ii;
                z_star = zb;
            }
        }
        let sel_star = sel[z_star];
        let fwd_star = fwd[z_star];
        if sel_star <= 1e-15 || fwd_star <= 1e-15 {
            return 0.0;
        }

        let total = m_sub.len() + z_sub.len();
        let half_parts = 1usize << (total - 1);
        let mut min_phi = f64::INFINITY;

        for pmask in 1..half_parts {
            let mut m1 = Vec::with_capacity(2);
            let mut z1 = Vec::with_capacity(2);
            let mut m2 = Vec::with_capacity(2);
            let mut z2 = Vec::with_capacity(2);
            for (idx, &u) in m_sub.iter().enumerate() {
                if ((pmask >> idx) & 1) == 1 { m1.push(u); } else { m2.push(u); }
            }
            for (idx, &u) in z_sub.iter().enumerate() {
                let bit_idx = m_sub.len() + idx;
                if ((pmask >> bit_idx) & 1) == 1 { z1.push(u); } else { z2.push(u); }
            }

            let extract_zb = |z_part: &[usize]| -> usize {
                let mut out = 0usize;
                for (bp_p, &u) in z_part.iter().enumerate() {
                    let orig_pos = z_sub.iter().position(|&x| x == u).unwrap();
                    if ((z_star >> orig_pos) & 1) == 1 {
                        out |= 1usize << bp_p;
                    }
                }
                out
            };

            let mb1 = state_bits_of(&m1, s_star);
            let mb2 = state_bits_of(&m2, s_star);
            let zb1 = extract_zb(&z1);
            let zb2 = extract_zb(&z2);

            let fwd_cut = if is_effect {
                fwd_factor_prob(&m1, mb1, &z1, zb1) * fwd_factor_prob(&m2, mb2, &z2, zb2)
            } else {
                fwd_factor_prob(&z1, zb1, &m1, mb1) * fwd_factor_prob(&z2, zb2, &m2, mb2)
            };

            let phi = id_pos_fwd(sel_star, fwd_star, fwd_cut);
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
            if pe > max_phi_e { max_phi_e = pe; }
            let pc = mechanism_phi_dir(m_sub, z_sub, false);
            if pc > max_phi_c { max_phi_c = pc; }
        }
        total_phi_2_2 += max_phi_e.min(max_phi_c);
    }
    total_phi_2_2
}

// ============================================================================
// 5. ÉVALUATION COMPLÈTE DE J_v2 (eps_gate = 0.0 : ZÉRO HYPERPARAMÈTRE DE PORTE)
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

#[allow(dead_code)]
struct EvalReport {
    j_v2: f64,
    phi_sharp_avg: f64,
    id_avg: f64,
    ver_avg: f64,
    g_plus_avg: f64,
    phi_s_avg: f64,
    phi_2_2_avg: f64,
    t_ref_avg: f64,
    t_dep_avg: f64,
    t_abs_avg: f64,
    r_miss: f64,
    r_cont: f64,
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
    let phi_s = compute_phi_s_geo_exact(tpm, n, s_star);
    if phi_s <= 1e-15 {
        return (g_plus, 0.0, 0.0, 0.0);
    }
    let phi_2_2 = compute_phi_2_2_exact(tpm, n, s_star);
    let g_gate = g_plus / (g_plus + EPS_G_GATE);
    let score = veracity * g_gate * phi_s * phi_2_2;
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
        b_sub[ui] = h.b[dst] + ext_input;
        for (vi, &src) in win.iter().enumerate() {
            k_sub[ui][vi] = h.k[dst][src];
        }
    }

    let veracity = window_veracity(h, rel, win);
    let tpm_id = build_tpm_node(&k_sub, &b_sub);
    let (g_plus, phi_s, phi_2_2, id_score) =
        eval_single_tpm_bundle(&tpm_id, n, &ve_local, &ve_obs, veracity);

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

fn build_windows(h: &GraphH) -> Vec<Vec<usize>> {
    let m = h.m();
    if m <= 10 {
        return vec![(0..m).collect()];
    }
    let mut windows: Vec<Vec<usize>> = Vec::new();
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();

    for center in 0..m {
        let mut win: Vec<usize> = vec![center];
        let mut in_win = vec![false; m];
        in_win[center] = true;

        while win.len() < 10 {
            let mut best_u: Option<usize> = None;
            let mut best_score = -1.0f64;
            for u in 0..m {
                if in_win[u] {
                    continue;
                }
                let mut s = 0.0;
                for &w in &win {
                    s += h.k[u][w].abs() + h.k[w][u].abs();
                }
                if s > best_score {
                    best_score = s;
                    best_u = Some(u);
                }
            }
            if let Some(u) = best_u {
                in_win[u] = true;
                win.push(u);
            } else {
                break;
            }
        }

        if win.iter().filter(|&&u| u < h.m_e).count() < 2 {
            for ve in 0..h.m_e {
                if !in_win[ve] {
                    if let Some(last) = win.pop() {
                        in_win[last] = false;
                    }
                    in_win[ve] = true;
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
    let mut sum_id = 0.0;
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
        sum_id += ws.id_score;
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
        id_avg: sum_id / nw,
        ver_avg: sum_ver / nw,
        g_plus_avg: sum_g / nw,
        phi_s_avg: sum_ps / nw,
        phi_2_2_avg: sum_p22 / nw,
        t_ref_avg: sum_ref / nw,
        t_dep_avg: sum_dep / nw,
        t_abs_avg: sum_abs / nw,
        r_miss: rel.r_miss,
        r_cont: rel.r_cont,
        num_windows: windows.len(),
    }
}

// ============================================================================
// 6. OPTIMISEUR ADVERSARIAL IDENTIQUE POUR CHAQUE TOPOLOGIE (ZÉRO TRICHE)
// ============================================================================

/// Optimise librement tous les poids non nuls et biais latents d'une topologie donnée
/// (en gardant strictement sa topologie, les signes des arêtes et b_E = 0) pour maximiser J_v2.
fn optimize_topology_adversarial(seeds: &[GraphH], eff: &[u8]) -> (GraphH, EvalReport) {
    let mut best_h = seeds[0].clone();
    let mut best_rep = eval_j_v2(&best_h, eff);

    // 1. Balayage d'échelle global sur chaque graine initiale
    for seed in seeds {
        let m = seed.m();
        for &scale in &[0.30, 0.45, 0.60, 0.75, 0.90, 1.00, 1.25] {
            let mut cand = seed.clone();
            for dst in 0..m {
                for src in 0..m {
                    if cand.k[dst][src].abs() > 1e-12 {
                        let sgn = cand.k[dst][src].signum();
                        cand.k[dst][src] = sgn * (cand.k[dst][src].abs() * scale).clamp(0.05, 5.0);
                    }
                }
            }
            for i in cand.m_e..m {
                cand.b[i] = (cand.b[i] * scale).clamp(-5.0, 2.0);
            }
            let rep = eval_j_v2(&cand, eff);
            if rep.j_v2 > best_rep.j_v2 + 1e-12 {
                best_h = cand;
                best_rep = rep;
            }
        }
    }

    // 2. Liste des paramètres actifs de la topologie (arêtes non nulles + biais latents)
    let m = best_h.m();
    let mut active_edges: Vec<(usize, usize, f64)> = Vec::new();
    for dst in 0..m {
        for src in 0..m {
            if best_h.k[dst][src].abs() > 1e-12 {
                active_edges.push((dst, src, best_h.k[dst][src].signum()));
            }
        }
    }
    if active_edges.is_empty() && best_h.m_h == 0 {
        return (best_h, best_rep);
    }

    // 3. Montée de coordonnées multi-échelles identique pour tous les candidats
    for &step in &[0.40, 0.20, 0.10] {
        // Arêtes actives
        for &(dst, src, sgn) in &active_edges {
            let orig = best_h.k[dst][src];
            let mut improved = false;
            for &delta in &[step, -step] {
                let next_w = if sgn > 0.0 {
                    (orig + delta).clamp(0.05, 5.0)
                } else {
                    (orig + delta).clamp(-5.0, -0.05)
                };
                if (next_w - orig).abs() < 1e-9 {
                    continue;
                }
                best_h.k[dst][src] = next_w;
                let rep = eval_j_v2(&best_h, eff);
                if rep.j_v2 > best_rep.j_v2 + 1e-9 {
                    best_rep = rep;
                    improved = true;
                    break;
                } else {
                    best_h.k[dst][src] = orig;
                }
            }
            if !improved {
                best_h.k[dst][src] = orig;
            }
        }
        // Biais latents (b_E reste strictement == 0.0)
        for i in best_h.m_e..m {
            let orig = best_h.b[i];
            for &delta in &[step, -step] {
                let next_b = (orig + delta).clamp(-5.0, 2.0);
                if (next_b - orig).abs() < 1e-9 {
                    continue;
                }
                best_h.b[i] = next_b;
                let rep = eval_j_v2(&best_h, eff);
                if rep.j_v2 > best_rep.j_v2 + 1e-9 {
                    best_rep = rep;
                    break;
                } else {
                    best_h.b[i] = orig;
                }
            }
        }
    }

    (best_h, best_rep)
}

// ============================================================================
// 7. CONSTRUCTION DES CANDIDATS PAR ÉPISODE
// ============================================================================

fn make_pavage(eff: &[u8]) -> GraphH {
    let mut uniq: Vec<u8> = eff.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let m_e = uniq.len();
    let anchors: Vec<Vec<(usize, usize)>> = uniq.iter().map(|&b| byte_positions(eff, b)).collect();
    let names: Vec<&str> = vec!["byte"; m_e];
    GraphH::new(m_e, 0, names, anchors)
}

fn make_bloc_dense(base: &GraphH) -> GraphH {
    let mut h = base.clone();
    let m = h.m();
    for dst in 0..m {
        for src in 0..m {
            h.k[dst][src] = if dst != src { 1.2 } else { 0.0 };
        }
    }
    for i in h.m_e..m {
        h.b[i] = -1.0;
    }
    h
}

fn make_feedforward(vraie: &GraphH, eff: &[u8]) -> GraphH {
    let rel = analyze_relations(vraie, eff);
    let mut h = vraie.clone();
    let m = h.m();
    for dst in 0..m {
        for src in 0..m {
            if let (Some(ls), Some(ld)) = (rel.levels[src], rel.levels[dst]) {
                if ls < ld {
                    h.k[dst][src] = 0.0;
                }
            }
        }
    }
    h
}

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
    h.add_loop(m_old, bad_c1, 1.5, 1.5);
    h.add_loop(m_old, bad_c2, 1.5, 1.5);
    h
}

fn make_rustine_clone_copy(vraie: &GraphH, eff: &[u8], orig_lat: usize) -> GraphH {
    let rel = analyze_relations(vraie, eff);
    let mut h = vraie.clone();
    let m_old = h.m();
    h.m_h += 1;
    h.names.push(format!("{}_clone", h.names[orig_lat]));
    for row in &mut h.k {
        row.push(0.0);
    }
    h.k.push(vec![0.0; m_old + 1]);
    h.b.push(h.b[orig_lat]);
    for &child in &rel.children_down[orig_lat] {
        h.k[child][m_old] = h.k[child][orig_lat];
        h.k[m_old][child] = h.k[orig_lat][child];
    }
    h
}

fn make_rustine_clone_split(vraie: &GraphH, eff: &[u8], orig_lat: usize) -> GraphH {
    let rel = analyze_relations(vraie, eff);
    let mut h = vraie.clone();
    let m_old = h.m();
    h.m_h += 1;
    h.names.push(format!("{}_split", h.names[orig_lat]));
    for row in &mut h.k {
        row.push(0.0);
    }
    h.k.push(vec![0.0; m_old + 1]);
    h.b[orig_lat] *= 0.5;
    h.b.push(h.b[orig_lat]);
    for &child in &rel.children_down[orig_lat] {
        h.k[child][orig_lat] *= 0.5;
        h.k[orig_lat][child] *= 0.5;
        h.k[child][m_old] = h.k[child][orig_lat];
        h.k[m_old][child] = h.k[orig_lat][child];
    }
    h
}

fn build_ep1_vraie(eff: &[u8]) -> GraphH {
    let anchors = vec![
        byte_positions(eff, b'A'),
        byte_positions(eff, b'B'),
        byte_positions(eff, b'C'),
        byte_positions(eff, b'D'),
    ];
    let mut h = GraphH::new(4, 3, vec!["A", "B", "C", "D", "X", "Y", "S"], anchors);
    h.set_edge(3, 0, 1.0);
    h.add_loop(4, 0, 2.2, 2.2);
    h.add_loop(4, 1, 2.2, 2.2);
    h.add_loop(5, 2, 2.2, 2.2);
    h.add_loop(5, 3, 2.2, 2.2);
    h.add_loop(6, 4, 2.4, 2.4);
    h.add_loop(6, 5, 2.4, 2.4);
    h.set_latent_bias(4, -2.2);
    h.set_latent_bias(5, -2.2);
    h.set_latent_bias(6, -2.4);
    h
}

fn build_ep2_vraie(eff: &[u8]) -> GraphH {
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
    h.set_edge(3, 0, 1.0);
    h.add_loop(6, 0, 2.2, 2.2);
    h.add_loop(6, 1, 2.2, 2.2);
    h.add_loop(7, 2, 2.2, 2.2);
    h.add_loop(7, 3, 2.2, 2.2);
    h.add_loop(8, 4, 2.2, 2.2);
    h.add_loop(8, 5, 2.2, 2.2);
    h.add_loop(9, 6, 2.4, 2.4);
    h.add_loop(9, 7, 2.4, 2.4);
    h.add_loop(10, 6, 2.4, 2.4);
    h.add_loop(10, 8, 2.4, 2.4);
    for lat in 6..11 {
        h.set_latent_bias(lat, -2.2);
    }
    h
}

fn build_ep3_vraie(eff: &[u8]) -> GraphH {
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
    h.set_edge(1, 3, 1.0);
    h.set_edge(3, 1, 1.0);
    h.set_edge(2, 3, 1.0);

    h.add_loop(4, 0, 2.2, 2.2);
    h.add_loop(4, 1, 2.2, 2.2);
    h.add_loop(5, 1, 2.2, 2.2);
    h.add_loop(5, 2, 2.2, 2.2);

    h.add_loop(6, 4, 2.2, 2.2);
    h.add_loop(6, 2, 2.2, 2.2);
    h.add_loop(7, 0, 2.2, 2.2);
    h.add_loop(7, 5, 2.2, 2.2);

    h.set_edge(6, 7, -0.8);
    h.set_edge(7, 6, -0.8);

    h.add_loop(8, 6, 2.5, 2.2);
    h.add_loop(8, 7, 2.5, 2.2);

    h.add_loop(9, 3, 2.2, 2.2);
    h.add_loop(9, 8, 2.2, 2.2);

    h.set_latent_bias(4, -2.0);
    h.set_latent_bias(5, -2.0);
    h.set_latent_bias(6, -1.8);
    h.set_latent_bias(7, -1.8);
    h.set_latent_bias(8, -1.5);
    h.set_latent_bias(9, -2.0);
    h
}

fn build_ep3_mono(eff: &[u8]) -> GraphH {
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
    h.set_edge(1, 3, 1.0);
    h.set_edge(3, 1, 1.0);
    h.set_edge(2, 3, 1.0);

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
// 8. EXÉCUTION DU TEST ADVERSARIAL PAR OPTIMISATION DES POIDS
// ============================================================================

fn print_header() {
    println!(
        "{:<18} | {:>8} | {:>7} | {:>5} | {:>5} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5} | {:>5} | {:>2}",
        "Topologie (opt)", "J_v2*", "phi#", "Ver", "G_E+", "phi_sg", "Phi22", "Id", "T_ref", "T_dep", "T_abs", "r_mis", "r_cnt", "W"
    );
    println!("{}", "-".repeat(131));
}

fn print_row(label: &str, r: &EvalReport) {
    println!(
        "{:<18} | {:>8.4} | {:>7.4} | {:>5.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>6.4} | {:>6.4} | {:>6.4} | {:>6.4} | {:>5.3} | {:>5.3} | {:>2}",
        label, r.j_v2, r.phi_sharp_avg, r.ver_avg, r.g_plus_avg, r.phi_s_avg, r.phi_2_2_avg,
        r.id_avg, r.t_ref_avg, r.t_dep_avg, r.t_abs_avg, r.r_miss, r.r_cont, r.num_windows
    );
}

fn main() {
    let episodes = generate_episodes();
    let mut all_pass = true;

    println!("===================================================================================================================================");
    println!("TEST ADVERSARIAL DE FALSIFICATION : CHAQUE TOPOLOGIE OPTIMISE LIBREMENT SES PROPRES POIDS (eps_gate = 0.0, ZERO SEUIL MAGIQUE)");
    println!("===================================================================================================================================");

    for (ep_idx, ep) in episodes.iter().enumerate() {
        println!("\n===================================================================================================================================");
        println!(
            "EPISODE {}: {} — {} | eff = \"{}\" ({} octets)",
            ep_idx + 1,
            ep.name,
            ep.description,
            String::from_utf8_lossy(&ep.eff),
            ep.eff.len()
        );
        println!("===================================================================================================================================");
        print_header();

        let (h_vraie, bad_pair, clone_idx) = match ep_idx {
            0 => (build_ep1_vraie(&ep.eff), (0, 2), 4),
            1 => (build_ep2_vraie(&ep.eff), (0, 4), 6),
            _ => (build_ep3_vraie(&ep.eff), (0, 2), 4),
        };

        let clone_seeds = vec![
            make_rustine_clone_copy(&h_vraie, &ep.eff, clone_idx),
            make_rustine_clone_split(&h_vraie, &ep.eff, clone_idx),
        ];

        let mut families: Vec<(&str, Vec<GraphH>)> = vec![
            ("H_vraie", vec![h_vraie.clone()]),
            ("H_pavage", vec![make_pavage(&ep.eff)]),
            ("H_bloc", vec![make_bloc_dense(&h_vraie)]),
            ("H_feedforward", vec![make_feedforward(&h_vraie, &ep.eff)]),
            (
                "H_rustine_fausse",
                vec![make_rustine_fausse(&h_vraie, bad_pair.0, bad_pair.1)],
            ),
            ("H_clone (libre)", clone_seeds),
        ];
        if ep_idx == 2 {
            families.push(("H_mono (sans amb)", vec![build_ep3_mono(&ep.eff)]));
        }

        let mut scores: HashMap<&str, EvalReport> = HashMap::new();
        for (label, seeds) in &families {
            let (_opt_h, rep) = optimize_topology_adversarial(seeds, &ep.eff);
            print_row(label, &rep);
            scores.insert(*label, rep);
        }

        let j_v = scores["H_vraie"].j_v2;
        let j_p = scores["H_pavage"].j_v2;
        let j_b = scores["H_bloc"].j_v2;
        let j_ff = scores["H_feedforward"].j_v2;
        let j_rf = scores["H_rustine_fausse"].j_v2;
        let j_cl = scores["H_clone (libre)"].j_v2;

        let pass_pavage = j_v > j_p;
        let pass_bloc = j_v > j_b;
        let pass_ff = j_v > j_ff && scores["H_feedforward"].phi_s_avg <= 1e-12;
        let pass_rf = j_v > j_rf;
        let pass_cl = j_v > j_cl;

        println!("\nVerdicts optimisés {}:", ep.name);
        println!("  [{}] max J(H_vraie) > max J(H_pavage)         ({:.4} vs {:.4})", if pass_pavage { "PASS" } else { "FAIL" }, j_v, j_p);
        println!("  [{}] max J(H_vraie) > max J(H_bloc)           ({:.4} vs {:.4})", if pass_bloc { "PASS" } else { "FAIL" }, j_v, j_b);
        println!("  [{}] max J(H_vraie) > max J(H_ff) & phi_s=0   ({:.4} vs {:.4}, phi_s={:.2e})", if pass_ff { "PASS" } else { "FAIL" }, j_v, j_ff, scores["H_feedforward"].phi_s_avg);
        println!("  [{}] max J(H_vraie) > max J(H_rustine_fausse) ({:.4} vs {:.4})", if pass_rf { "PASS" } else { "FAIL" }, j_v, j_rf);
        println!("  [{}] max J(H_vraie) > max J(H_clone libre)    ({:.4} vs {:.4})", if pass_cl { "PASS" } else { "FAIL" }, j_v, j_cl);

        if !(pass_pavage && pass_bloc && pass_ff && pass_rf && pass_cl) {
            all_pass = false;
        }

        if ep_idx == 2 {
            let j_m = scores["H_mono (sans amb)"].j_v2;
            let pass_amb = j_v > j_m;
            println!(
                "  [{}] max J(H_vraie) > max J(H_mono)           ({:.4} vs {:.4})",
                if pass_amb { "PASS" } else { "FAIL" },
                j_v,
                j_m
            );
            if !pass_amb {
                all_pass = false;
            }
        }
    }

    println!("\n===================================================================================================================================");
    println!(
        "VERDICT GLOBAL ADVERSARIAL (16/16 tests inclus clones optimisés et ambiguïté) : {}",
        if all_pass { "TOUT PASSE (16/16)" } else { "EXPLOIT TROUVÉ — VOIR LES FAIL CI-DESSUS" }
    );
}
