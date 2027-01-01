use std::collections::HashSet;
use std::process::ExitCode;

// Dimensions du réseau connexioniste récurrent
const FEAT_DIM: usize = 16;
const CTX_DIM: usize = FEAT_DIM + 4; // mean(phi) + has_eq + has_generalized + is_partial + prev_was_tau
const HID_DIM: usize = 16;
const ATT_DIM: usize = 16;

const MAX_STEPS: usize = 8;
const MAX_TAU: usize = 2;

// ============================================================================
// PRNG déterministe (SplitMix64) — zéro dépendance externe
// ============================================================================

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn next_signed(&mut self, scale: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * scale
    }

    fn range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        if hi_excl <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }

    fn chance(&mut self, prob: f32) -> bool {
        self.next_f32() < prob
    }
}

// ============================================================================
// A-priori innés : Position, Égalité, Plotkin (anti-unification affine),
// Ontologie homogène et Simulation vérificatrice
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct AffineLaw {
    i0: usize,
    j0: usize,
    u: isize,     // >= 0
    v: isize,     // != 0 si généralisée ; (u=0, v=0, steps=1) si témoin isolé
    steps: usize, // >= 1 ; généralisée si steps >= 2 (arité de Plotkin)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VerifiedStep {
    pre_len: usize,
    law: AffineLaw,
}

fn equality_pairs(w: &[u8]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for i in 0..w.len() {
        for j in (i + 1)..w.len() {
            if w[i] == w[j] {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

fn has_internal_eq(w: &[u8]) -> bool {
    for i in 0..w.len() {
        for j in (i + 1)..w.len() {
            if w[i] == w[j] {
                return true;
            }
        }
    }
    false
}

fn law_pairs(law: &AffineLaw) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(law.steps);
    for t in 0..law.steps {
        let ti = t as isize;
        let i = (law.i0 as isize + law.u * ti) as usize;
        let j = (law.j0 as isize + law.v * ti) as usize;
        out.push((i, j));
    }
    out
}

// Anti-unification de Plotkin sur les paires de positions égales :
// extrait toutes les lois affines homogènes causales (i_t < j_t) maximalement étendues,
// ainsi que les liaisons isolées (steps == 1). Tri déterministe indépendant des octets.
fn plotkin_candidates(w: &[u8], eq_pairs: &[(usize, usize)]) -> Vec<AffineLaw> {
    if eq_pairs.is_empty() {
        return Vec::new();
    }
    let ki = w.len() as isize;
    let mut seen: HashSet<(usize, usize, isize, isize, usize)> = HashSet::new();

    for &(i, j) in eq_pairs {
        seen.insert((i, j, 0, 0, 1));
    }

    for a in 0..eq_pairs.len() {
        let (i1, j1) = eq_pairs[a];
        for b in (a + 1)..eq_pairs.len() {
            let (i2, j2) = eq_pairs[b];
            let u = i2 as isize - i1 as isize;
            let mut v = j2 as isize - j1 as isize;
            if v == 0 {
                continue;
            }
            if u == 0 && v < 0 {
                v = -v;
            }

            let mut ci = i1 as isize;
            let mut cj = j1 as isize;
            loop {
                let ni = ci - u;
                let nj = cj - v;
                if ni >= 0 && nj >= 0 && ni < nj && nj < ki && w[ni as usize] == w[nj as usize] {
                    ci = ni;
                    cj = nj;
                } else {
                    break;
                }
            }

            let i0 = ci as usize;
            let j0 = cj as usize;
            let mut steps = 0usize;
            loop {
                if ci >= 0 && cj >= 0 && ci < cj && cj < ki && w[ci as usize] == w[cj as usize] {
                    steps += 1;
                    ci += u;
                    cj += v;
                } else {
                    break;
                }
            }

            if steps >= 2 {
                seen.insert((i0, j0, u, v, steps));
            }
        }
    }

    let mut cands: Vec<AffineLaw> = seen
        .into_iter()
        .map(|(i0, j0, u, v, steps)| AffineLaw {
            i0,
            j0,
            u,
            v,
            steps,
        })
        .collect();
    cands.sort_by_key(|l| (l.i0, l.j0, l.u, l.v, l.steps));
    cands
}

fn apply_law(w: &[u8], law: &AffineLaw) -> Option<Vec<u8>> {
    let k = w.len();
    let pairs = law_pairs(law);
    if pairs.is_empty() {
        return None;
    }
    let mut eliminated = vec![false; k];
    for &(i, j) in &pairs {
        if i >= j || j >= k || eliminated[j] || w[i] != w[j] {
            return None;
        }
        eliminated[j] = true;
    }
    let mut residue = Vec::with_capacity(k);
    for (idx, &byte) in w.iter().enumerate() {
        if !eliminated[idx] {
            residue.push(byte);
        }
    }
    if residue.len() >= k {
        return None;
    }
    Some(residue)
}

fn simulate_step(residue: &[u8], pre_len: usize, law: &AffineLaw) -> Option<Vec<u8>> {
    let mut pairs = law_pairs(law);
    if pairs.is_empty() {
        return None;
    }
    let mut eliminated = vec![false; pre_len];
    for &(i, j) in &pairs {
        if i >= j || j >= pre_len || eliminated[j] {
            return None;
        }
        eliminated[j] = true;
    }
    let expected_res = eliminated.iter().filter(|&&e| !e).count();
    if residue.len() != expected_res {
        return None;
    }
    let mut out = vec![0u8; pre_len];
    let mut filled = vec![false; pre_len];
    let mut r_idx = 0usize;
    for idx in 0..pre_len {
        if !eliminated[idx] {
            out[idx] = residue[r_idx];
            filled[idx] = true;
            r_idx += 1;
        }
    }
    // Tri par cible j croissante : garantit que toute source i < j est déjà reconstituée.
    pairs.sort_unstable_by_key(|&(_, j)| j);
    for (i, j) in pairs {
        if !filled[i] {
            return None;
        }
        out[j] = out[i];
        filled[j] = true;
    }
    if filled.iter().all(|&f| f) {
        Some(out)
    } else {
        None
    }
}

fn simulate_trace(residue: &[u8], steps: &[VerifiedStep]) -> Option<Vec<u8>> {
    let mut cur = residue.to_vec();
    for step in steps.iter().rev() {
        cur = simulate_step(&cur, step.pre_len, &step.law)?;
    }
    Some(cur)
}

fn verify_abduction(perception: &[u8], residue: &[u8], steps: &[VerifiedStep]) -> bool {
    if steps.is_empty() {
        return false;
    }
    if residue == perception {
        return false; // H != x : tautologie refusée
    }
    if !residue.iter().all(|b| perception.contains(b)) {
        return false; // Auto-explication strictement avec les octets perçus
    }
    if has_internal_eq(residue) {
        return false; // Point fixe irréductible exigé (a-priori 2)
    }
    simulate_trace(residue, steps).as_deref() == Some(perception)
}

// ============================================================================
// Extraction des features relationnelles sans terme de longueur ni octet brut
// ============================================================================

fn extract_features(w: &[u8], eq_pairs: &[(usize, usize)], law: &AffineLaw) -> [f32; FEAT_DIM] {
    let k = w.len();
    let pairs = law_pairs(law);
    let is_generalized = law.steps >= 2; // arité minimale de généralisation (Plotkin)

    let dir_shift = is_generalized && law.u > 0 && law.v > 0 && law.u == law.v;
    let dir_reflect = is_generalized && law.u > 0 && law.v < 0 && law.u == -law.v;
    let dir_broadcast = is_generalized && law.u == 0 && law.v > 0;
    let dir_skew = is_generalized && !dir_shift && !dir_reflect && !dir_broadcast;

    let mut min_i = k;
    let mut max_i = 0usize;
    let mut min_j = k;
    let mut max_j = 0usize;
    let mut is_src = vec![false; k];
    let mut is_tgt = vec![false; k];

    for &(i, j) in &pairs {
        if i < min_i {
            min_i = i;
        }
        if i > max_i {
            max_i = i;
        }
        if j < min_j {
            min_j = j;
        }
        if j > max_j {
            max_j = j;
        }
        is_src[i] = true;
        is_tgt[j] = true;
    }

    let unit_u = law.u == 1;
    let unit_v = law.v.abs() == 1;
    let unit_gap = (law.j0 as isize - law.i0 as isize) == 1;
    let starts_left = min_i == 0;
    let touches_right = max_j + 1 == k;
    let overlap = max_i >= min_j;
    let has_gap = min_j > max_i + 1;
    let tgt_span_dense = (min_j..=max_j).all(|p| is_tgt[p]);
    let src_span_dense = (min_i..=max_i).all(|p| is_src[p]);
    let covers_all_eq = pairs.len() == eq_pairs.len() && eq_pairs.iter().all(|ep| pairs.contains(ep));

    // Simulation mentale d'un pas : reste-t-il une égalité interne dans le résidu ?
    let mut post_eq_nonempty = false;
    'outer: for i in 0..k {
        if is_tgt[i] {
            continue;
        }
        for j in (i + 1)..k {
            if !is_tgt[j] && w[i] == w[j] {
                post_eq_nonempty = true;
                break 'outer;
            }
        }
    }

    let b = |flag: bool| -> f32 {
        if flag { 1.0 } else { 0.0 }
    };

    [
        b(dir_shift),
        b(dir_reflect),
        b(dir_broadcast),
        b(dir_skew),
        b(is_generalized),
        b(unit_u),
        b(unit_v),
        b(unit_gap),
        b(starts_left),
        b(touches_right),
        b(overlap),
        b(has_gap),
        b(tgt_span_dense),
        b(covers_all_eq),
        b(post_eq_nonempty),
        b(src_span_dense),
    ]
}

fn build_context(
    cand_feats: &[[f32; FEAT_DIM]],
    has_eq: bool,
    has_generalized: bool,
    is_partial: bool,
    prev_was_tau: bool,
) -> [f32; CTX_DIM] {
    let mut ctx = [0.0f32; CTX_DIM];
    if !cand_feats.is_empty() {
        let inv = 1.0 / (cand_feats.len() as f32);
        for feat in cand_feats {
            for f in 0..FEAT_DIM {
                ctx[f] += feat[f] * inv;
            }
        }
    }
    ctx[FEAT_DIM] = if has_eq { 1.0 } else { 0.0 };
    ctx[FEAT_DIM + 1] = if has_generalized { 1.0 } else { 0.0 };
    ctx[FEAT_DIM + 2] = if is_partial { 1.0 } else { 0.0 };
    ctx[FEAT_DIM + 3] = if prev_was_tau { 1.0 } else { 0.0 };
    ctx
}

// ============================================================================
// Traces LTS & Bisimulation faible (ε-bisimulation par plus grand point fixe)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ObsLabel {
    dir_class: u8, // 0=isolée, 1=shift, 2=reflect, 3=broadcast, 4=skew
    unit_u: bool,
    unit_v: bool,
    unit_gap: bool,
    starts_left: bool,
    touches_right: bool,
    overlap: bool,
    has_gap: bool,
    tgt_span_dense: bool,
    covers_all_eq: bool,
    post_eq_nonempty: bool,
    src_span_dense: bool,
}

impl ObsLabel {
    fn from_features(phi: &[f32; FEAT_DIM]) -> Self {
        let dir_class = if phi[0] > 0.5 {
            1
        } else if phi[1] > 0.5 {
            2
        } else if phi[2] > 0.5 {
            3
        } else if phi[3] > 0.5 {
            4
        } else {
            0
        };
        Self {
            dir_class,
            unit_u: phi[5] > 0.5,
            unit_v: phi[6] > 0.5,
            unit_gap: phi[7] > 0.5,
            starts_left: phi[8] > 0.5,
            touches_right: phi[9] > 0.5,
            overlap: phi[10] > 0.5,
            has_gap: phi[11] > 0.5,
            tgt_span_dense: phi[12] > 0.5,
            covers_all_eq: phi[13] > 0.5,
            post_eq_nonempty: phi[14] > 0.5,
            src_span_dense: phi[15] > 0.5,
        }
    }

    fn dir_name(&self) -> &'static str {
        match self.dir_class {
            1 => "shift",
            2 => "reflect",
            3 => "broadcast",
            4 => "skew",
            _ => "single",
        }
    }
}

#[derive(Clone, Debug)]
enum TraceLabel {
    Tau,
    Obs(ObsLabel, Vec<f32>),
}

#[derive(Clone, Debug)]
struct Lts {
    num_states: usize,
    start: usize,
    // (is_terminal, explained_non_tautological, has_internal_eq)
    state_tags: Vec<(bool, bool, bool)>,
    edges: Vec<(usize, TraceLabel, usize)>,
}

impl Lts {
    fn new_initial() -> Self {
        Self {
            num_states: 1,
            start: 0,
            state_tags: vec![(false, false, false)],
            edges: Vec::new(),
        }
    }

    fn add_state(&mut self) -> usize {
        let id = self.num_states;
        self.num_states += 1;
        self.state_tags.push((false, false, false));
        id
    }
}

fn l_inf_dist(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let mut best = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d.is_nan() {
            return f32::INFINITY;
        }
        if d > best {
            best = d;
        }
    }
    best
}

fn tau_closure(lts: &Lts) -> Vec<Vec<usize>> {
    let mut closures = Vec::with_capacity(lts.num_states);
    for start in 0..lts.num_states {
        let mut visited = vec![false; lts.num_states];
        let mut stack = vec![start];
        visited[start] = true;
        let mut reached = Vec::new();
        while let Some(u) = stack.pop() {
            reached.push(u);
            for &(from, ref lbl, to) in &lts.edges {
                if from == u && matches!(lbl, TraceLabel::Tau) && !visited[to] {
                    visited[to] = true;
                    stack.push(to);
                }
            }
        }
        reached.sort_unstable();
        closures.push(reached);
    }
    closures
}

fn weak_obs_map(lts: &Lts, tclose: &[Vec<usize>]) -> Vec<Vec<(ObsLabel, Vec<f32>, usize)>> {
    let mut out = vec![Vec::new(); lts.num_states];
    for p in 0..lts.num_states {
        for &p2 in &tclose[p] {
            for &(from, ref lbl, mid) in &lts.edges {
                if from != p2 {
                    continue;
                }
                if let TraceLabel::Obs(obs_lbl, obs_vec) = lbl {
                    for &q in &tclose[mid] {
                        out[p].push((obs_lbl.clone(), obs_vec.clone(), q));
                    }
                }
            }
        }
    }
    out
}

fn weak_term_map(lts: &Lts, tclose: &[Vec<usize>]) -> Vec<Vec<(bool, bool)>> {
    let mut out = Vec::with_capacity(lts.num_states);
    for p in 0..lts.num_states {
        let mut tags = Vec::new();
        for &q in &tclose[p] {
            let (is_term, explained, has_eq) = lts.state_tags[q];
            if is_term && !tags.contains(&(explained, has_eq)) {
                tags.push((explained, has_eq));
            }
        }
        tags.sort_unstable();
        out.push(tags);
    }
    out
}

// Bisimulation faible de Milner enrichie de la tolérance métrique ε (distance L_inf).
// Plus grand point fixe coinductif sur la matrice booléenne rel[p][q].
fn weak_eps_bisimilar(a: &Lts, b: &Lts, eps: f32) -> bool {
    let ta_close = tau_closure(a);
    let tb_close = tau_closure(b);
    let wa_obs = weak_obs_map(a, &ta_close);
    let wb_obs = weak_obs_map(b, &tb_close);
    let wa_term = weak_term_map(a, &ta_close);
    let wb_term = weak_term_map(b, &tb_close);

    let mut rel = vec![vec![false; b.num_states]; a.num_states];
    for p in 0..a.num_states {
        for q in 0..b.num_states {
            if wa_term[p] == wb_term[q] {
                rel[p][q] = true;
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for p in 0..a.num_states {
            for q in 0..b.num_states {
                if !rel[p][q] {
                    continue;
                }
                let mut ok = true;

                // 1. Transitions observables faibles de p simulées par q
                for (lbl1, v1, p2) in &wa_obs[p] {
                    let matched = wb_obs[q].iter().any(|(lbl2, v2, q2)| {
                        lbl1 == lbl2 && l_inf_dist(v1, v2) <= eps && rel[*p2][*q2]
                    });
                    if !matched {
                        ok = false;
                        break;
                    }
                }

                // 2. Transitions observables faibles de q simulées par p
                if ok {
                    for (lbl2, v2, q2) in &wb_obs[q] {
                        let matched = wa_obs[p].iter().any(|(lbl1, v1, p2)| {
                            lbl1 == lbl2 && l_inf_dist(v1, v2) <= eps && rel[*p2][*q2]
                        });
                        if !matched {
                            ok = false;
                            break;
                        }
                    }
                }

                // 3. Transitions silencieuses τ de p simulées par τ* depuis q
                if ok {
                    for &(from, ref lbl, to) in &a.edges {
                        if from == p && matches!(lbl, TraceLabel::Tau) {
                            if !tb_close[q].iter().any(|&q2| rel[to][q2]) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }

                // 4. Transitions silencieuses τ de q simulées par τ* depuis p
                if ok {
                    for &(from, ref lbl, to) in &b.edges {
                        if from == q && matches!(lbl, TraceLabel::Tau) {
                            if !ta_close[p].iter().any(|&p2| rel[p2][to]) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }

                if !ok {
                    rel[p][q] = false;
                    changed = true;
                }
            }
        }
    }

    rel[a.start][b.start]
}

fn measure_min_eps(a: &Lts, b: &Lts) -> Option<f32> {
    if weak_eps_bisimilar(a, b, 0.0) {
        return Some(0.0);
    }
    if !weak_eps_bisimilar(a, b, f32::INFINITY) {
        return None;
    }
    let mut lo = 0.0f32;
    let mut hi = 2.0f32;
    if !weak_eps_bisimilar(a, b, hi) {
        return Some(hi);
    }
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if weak_eps_bisimilar(a, b, mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

fn inject_taus(lts: &Lts, prefix: usize, suffix: usize) -> Lts {
    let mut num_states = prefix + lts.num_states;
    let mut state_tags = vec![(false, false, false); num_states];
    let mut edges = Vec::new();

    for i in 0..prefix {
        edges.push((i, TraceLabel::Tau, i + 1));
    }
    let start = 0;

    for &(from, ref lbl, to) in &lts.edges {
        edges.push((from + prefix, lbl.clone(), to + prefix));
    }

    for s in 0..lts.num_states {
        let tag = lts.state_tags[s];
        let shifted = s + prefix;
        if tag.0 && suffix > 0 {
            let mut prev = shifted;
            for _ in 0..suffix {
                let nxt = num_states;
                num_states += 1;
                state_tags.push((false, false, false));
                edges.push((prev, TraceLabel::Tau, nxt));
                prev = nxt;
            }
            state_tags[prev] = tag;
        } else {
            state_tags[shifted] = tag;
        }
    }

    Lts {
        num_states,
        start,
        state_tags,
        edges,
    }
}

fn perturb_obs(lts: &Lts, delta: f32) -> Lts {
    let edges = lts
        .edges
        .iter()
        .map(|(from, lbl, to)| match lbl {
            TraceLabel::Tau => (*from, TraceLabel::Tau, *to),
            TraceLabel::Obs(obs, vec) => {
                let mut v = vec.clone();
                if !v.is_empty() {
                    v[0] += delta;
                }
                (*from, TraceLabel::Obs(obs.clone(), v), *to)
            }
        })
        .collect();
    Lts {
        num_states: lts.num_states,
        start: lts.start,
        state_tags: lts.state_tags.clone(),
        edges,
    }
}

// ============================================================================
// Politique récurrente connexioniste (Elman RNN + attention + BPTT + Adam)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepAction {
    Apply(usize),
    Tau,
    Stop,
}

#[derive(Clone)]
struct PolicyNet {
    w_hh: [[f32; HID_DIM]; HID_DIM],
    w_xh: [[f32; CTX_DIM]; HID_DIM],
    b_h: [f32; HID_DIM],

    w_phi: [[f32; FEAT_DIM]; ATT_DIM],
    w_q: [[f32; HID_DIM]; ATT_DIM],
    b_u: [f32; ATT_DIM],
    v_att: [f32; ATT_DIM],

    w_tau: [f32; HID_DIM],
    b_tau: f32,

    w_stop: [f32; HID_DIM],
    b_stop: f32,

    w_val: [f32; HID_DIM],
    b_val: f32,
}

struct AdamState {
    m: PolicyNet,
    v: PolicyNet,
    step: u32,
}

struct StepCache {
    h_prev: [f32; HID_DIM],
    ctx: [f32; CTX_DIM],
    h: [f32; HID_DIM],
    cand_feats: Vec<[f32; FEAT_DIM]>,
    cand_u: Vec<[f32; ATT_DIM]>,
    probs: Vec<f32>,
    actions: Vec<StepAction>,
    chosen_idx: usize,
    value: f32,
    reward: f32,
}

struct ForwardOutput {
    h_next: [f32; HID_DIM],
    cand_u: Vec<[f32; ATT_DIM]>,
    logits: Vec<f32>,
    actions: Vec<StepAction>,
    value: f32,
}

fn adam_scalar(p: &mut f32, g: f32, m: &mut f32, v: &mut f32, lr: f32, b1c: f32, b2c: f32) {
    *m = 0.9 * *m + 0.1 * g;
    *v = 0.999 * *v + 0.001 * g * g;
    let m_hat = *m / b1c;
    let v_hat = *v / b2c;
    *p -= lr * m_hat / (v_hat.sqrt() + 1e-8);
}

impl PolicyNet {
    fn zeros() -> Self {
        Self {
            w_hh: [[0.0; HID_DIM]; HID_DIM],
            w_xh: [[0.0; CTX_DIM]; HID_DIM],
            b_h: [0.0; HID_DIM],
            w_phi: [[0.0; FEAT_DIM]; ATT_DIM],
            w_q: [[0.0; HID_DIM]; ATT_DIM],
            b_u: [0.0; ATT_DIM],
            v_att: [0.0; ATT_DIM],
            w_tau: [0.0; HID_DIM],
            b_tau: 0.0,
            w_stop: [0.0; HID_DIM],
            b_stop: 0.0,
            w_val: [0.0; HID_DIM],
            b_val: 0.0,
        }
    }

    fn init_random(rng: &mut Rng) -> Self {
        let mut net = Self::zeros();
        let s_hh = (1.0 / HID_DIM as f32).sqrt();
        let s_xh = (1.0 / CTX_DIM as f32).sqrt();
        let s_phi = (1.0 / FEAT_DIM as f32).sqrt();
        let s_q = (1.0 / HID_DIM as f32).sqrt();
        let s_att = (1.0 / ATT_DIM as f32).sqrt();

        for i in 0..HID_DIM {
            for j in 0..HID_DIM {
                net.w_hh[i][j] = rng.next_signed(s_hh);
            }
            for c in 0..CTX_DIM {
                net.w_xh[i][c] = rng.next_signed(s_xh);
            }
            net.w_tau[i] = rng.next_signed(s_q);
            net.w_stop[i] = rng.next_signed(s_q);
            net.w_val[i] = rng.next_signed(s_q);
        }
        for j in 0..ATT_DIM {
            for f in 0..FEAT_DIM {
                net.w_phi[j][f] = rng.next_signed(s_phi);
            }
            for i in 0..HID_DIM {
                net.w_q[j][i] = rng.next_signed(s_q);
            }
            net.v_att[j] = rng.next_signed(s_att);
        }
        net
    }

    fn forward_step(
        &self,
        h_prev: &[f32; HID_DIM],
        ctx: &[f32; CTX_DIM],
        cand_feats: &[[f32; FEAT_DIM]],
        allow_tau: bool,
        allow_stop: bool,
    ) -> ForwardOutput {
        let mut h_next = [0.0f32; HID_DIM];
        for i in 0..HID_DIM {
            let mut acc = self.b_h[i];
            for j in 0..HID_DIM {
                acc += self.w_hh[i][j] * h_prev[j];
            }
            for c in 0..CTX_DIM {
                acc += self.w_xh[i][c] * ctx[c];
            }
            h_next[i] = acc.tanh();
        }

        let mut cand_u = Vec::with_capacity(cand_feats.len());
        let mut logits = Vec::with_capacity(cand_feats.len() + 2);
        let mut actions = Vec::with_capacity(cand_feats.len() + 2);

        for (ci, phi) in cand_feats.iter().enumerate() {
            let mut u = [0.0f32; ATT_DIM];
            let mut logit = 0.0f32;
            for j in 0..ATT_DIM {
                let mut acc = self.b_u[j];
                for f in 0..FEAT_DIM {
                    acc += self.w_phi[j][f] * phi[f];
                }
                for i in 0..HID_DIM {
                    acc += self.w_q[j][i] * h_next[i];
                }
                let act = acc.tanh();
                u[j] = act;
                logit += self.v_att[j] * act;
            }
            cand_u.push(u);
            logits.push(logit);
            actions.push(StepAction::Apply(ci));
        }

        if allow_tau {
            let mut acc = self.b_tau;
            for i in 0..HID_DIM {
                acc += self.w_tau[i] * h_next[i];
            }
            logits.push(acc);
            actions.push(StepAction::Tau);
        }

        if allow_stop {
            let mut acc = self.b_stop;
            for i in 0..HID_DIM {
                acc += self.w_stop[i] * h_next[i];
            }
            logits.push(acc);
            actions.push(StepAction::Stop);
        }

        let mut value = self.b_val;
        for i in 0..HID_DIM {
            value += self.w_val[i] * h_next[i];
        }

        ForwardOutput {
            h_next,
            cand_u,
            logits,
            actions,
            value,
        }
    }

    fn bptt_accumulate(
        &self,
        grads: &mut PolicyNet,
        caches: &[StepCache],
        gamma: f32,
        vf_coef: f32,
        entropy_coef: f32,
    ) {
        let t_len = caches.len();
        if t_len == 0 {
            return;
        }

        let mut returns = vec![0.0f32; t_len];
        let mut g = 0.0f32;
        for t in (0..t_len).rev() {
            g = caches[t].reward + gamma * g;
            returns[t] = g;
        }

        let mut dh_next = [0.0f32; HID_DIM];
        for t in (0..t_len).rev() {
            let cache = &caches[t];
            let adv = returns[t] - cache.value;
            let mut dh = dh_next;

            // Tête de valeur : 0.5 * (value - return)^2
            let dv = -vf_coef * adv;
            grads.b_val += dv;
            for i in 0..HID_DIM {
                grads.w_val[i] += dv * cache.h[i];
                dh[i] += dv * self.w_val[i];
            }

            // Entropie de la politique
            let mut entropy = 0.0f32;
            for &p in &cache.probs {
                let pc = p.max(1e-7);
                entropy -= pc * pc.ln();
            }

            // Gradient sur les logits : policy gradient + bonus d'entropie
            for (k, &action) in cache.actions.iter().enumerate() {
                let p = cache.probs[k];
                let pc = p.max(1e-7);
                let one_hot = if k == cache.chosen_idx { 1.0 } else { 0.0 };
                let dlogit = (p - one_hot) * adv + entropy_coef * p * (pc.ln() + entropy);

                match action {
                    StepAction::Apply(ci) => {
                        let u = &cache.cand_u[ci];
                        let phi = &cache.cand_feats[ci];
                        for j in 0..ATT_DIM {
                            grads.v_att[j] += dlogit * u[j];
                            let du_pre = dlogit * self.v_att[j] * (1.0 - u[j] * u[j]);
                            grads.b_u[j] += du_pre;
                            for f in 0..FEAT_DIM {
                                grads.w_phi[j][f] += du_pre * phi[f];
                            }
                            for i in 0..HID_DIM {
                                grads.w_q[j][i] += du_pre * cache.h[i];
                                dh[i] += du_pre * self.w_q[j][i];
                            }
                        }
                    }
                    StepAction::Tau => {
                        grads.b_tau += dlogit;
                        for i in 0..HID_DIM {
                            grads.w_tau[i] += dlogit * cache.h[i];
                            dh[i] += dlogit * self.w_tau[i];
                        }
                    }
                    StepAction::Stop => {
                        grads.b_stop += dlogit;
                        for i in 0..HID_DIM {
                            grads.w_stop[i] += dlogit * cache.h[i];
                            dh[i] += dlogit * self.w_stop[i];
                        }
                    }
                }
            }

            // Rétropropagation à travers la cellule récurrente
            let mut dh_prev = [0.0f32; HID_DIM];
            for i in 0..HID_DIM {
                let dh_pre = dh[i] * (1.0 - cache.h[i] * cache.h[i]);
                grads.b_h[i] += dh_pre;
                for c in 0..CTX_DIM {
                    grads.w_xh[i][c] += dh_pre * cache.ctx[c];
                }
                for j in 0..HID_DIM {
                    grads.w_hh[i][j] += dh_pre * cache.h_prev[j];
                    dh_prev[j] += dh_pre * self.w_hh[i][j];
                }
            }
            dh_next = dh_prev;
        }
    }

    fn norm_sq(&self) -> f32 {
        let mut s = 0.0f32;
        for i in 0..HID_DIM {
            for j in 0..HID_DIM {
                s += self.w_hh[i][j] * self.w_hh[i][j];
            }
            for c in 0..CTX_DIM {
                s += self.w_xh[i][c] * self.w_xh[i][c];
            }
            s += self.b_h[i] * self.b_h[i];
            s += self.w_tau[i] * self.w_tau[i];
            s += self.w_stop[i] * self.w_stop[i];
            s += self.w_val[i] * self.w_val[i];
        }
        for j in 0..ATT_DIM {
            for f in 0..FEAT_DIM {
                s += self.w_phi[j][f] * self.w_phi[j][f];
            }
            for i in 0..HID_DIM {
                s += self.w_q[j][i] * self.w_q[j][i];
            }
            s += self.b_u[j] * self.b_u[j];
            s += self.v_att[j] * self.v_att[j];
        }
        s += self.b_tau * self.b_tau + self.b_stop * self.b_stop + self.b_val * self.b_val;
        s
    }

    fn scale(&mut self, factor: f32) {
        for i in 0..HID_DIM {
            for j in 0..HID_DIM {
                self.w_hh[i][j] *= factor;
            }
            for c in 0..CTX_DIM {
                self.w_xh[i][c] *= factor;
            }
            self.b_h[i] *= factor;
            self.w_tau[i] *= factor;
            self.w_stop[i] *= factor;
            self.w_val[i] *= factor;
        }
        for j in 0..ATT_DIM {
            for f in 0..FEAT_DIM {
                self.w_phi[j][f] *= factor;
            }
            for i in 0..HID_DIM {
                self.w_q[j][i] *= factor;
            }
            self.b_u[j] *= factor;
            self.v_att[j] *= factor;
        }
        self.b_tau *= factor;
        self.b_stop *= factor;
        self.b_val *= factor;
    }

    fn adam_update_from(&mut self, grads: &PolicyNet, adam: &mut AdamState, lr: f32) {
        adam.step += 1;
        let t = adam.step as i32;
        let b1c = 1.0 - 0.9f32.powi(t);
        let b2c = 1.0 - 0.999f32.powi(t);

        for i in 0..HID_DIM {
            for j in 0..HID_DIM {
                adam_scalar(
                    &mut self.w_hh[i][j],
                    grads.w_hh[i][j],
                    &mut adam.m.w_hh[i][j],
                    &mut adam.v.w_hh[i][j],
                    lr,
                    b1c,
                    b2c,
                );
            }
            for c in 0..CTX_DIM {
                adam_scalar(
                    &mut self.w_xh[i][c],
                    grads.w_xh[i][c],
                    &mut adam.m.w_xh[i][c],
                    &mut adam.v.w_xh[i][c],
                    lr,
                    b1c,
                    b2c,
                );
            }
            adam_scalar(
                &mut self.b_h[i],
                grads.b_h[i],
                &mut adam.m.b_h[i],
                &mut adam.v.b_h[i],
                lr,
                b1c,
                b2c,
            );
            adam_scalar(
                &mut self.w_tau[i],
                grads.w_tau[i],
                &mut adam.m.w_tau[i],
                &mut adam.v.w_tau[i],
                lr,
                b1c,
                b2c,
            );
            adam_scalar(
                &mut self.w_stop[i],
                grads.w_stop[i],
                &mut adam.m.w_stop[i],
                &mut adam.v.w_stop[i],
                lr,
                b1c,
                b2c,
            );
            adam_scalar(
                &mut self.w_val[i],
                grads.w_val[i],
                &mut adam.m.w_val[i],
                &mut adam.v.w_val[i],
                lr,
                b1c,
                b2c,
            );
        }

        for j in 0..ATT_DIM {
            for f in 0..FEAT_DIM {
                adam_scalar(
                    &mut self.w_phi[j][f],
                    grads.w_phi[j][f],
                    &mut adam.m.w_phi[j][f],
                    &mut adam.v.w_phi[j][f],
                    lr,
                    b1c,
                    b2c,
                );
            }
            for i in 0..HID_DIM {
                adam_scalar(
                    &mut self.w_q[j][i],
                    grads.w_q[j][i],
                    &mut adam.m.w_q[j][i],
                    &mut adam.v.w_q[j][i],
                    lr,
                    b1c,
                    b2c,
                );
            }
            adam_scalar(
                &mut self.b_u[j],
                grads.b_u[j],
                &mut adam.m.b_u[j],
                &mut adam.v.b_u[j],
                lr,
                b1c,
                b2c,
            );
            adam_scalar(
                &mut self.v_att[j],
                grads.v_att[j],
                &mut adam.m.v_att[j],
                &mut adam.v.v_att[j],
                lr,
                b1c,
                b2c,
            );
        }

        adam_scalar(
            &mut self.b_tau,
            grads.b_tau,
            &mut adam.m.b_tau,
            &mut adam.v.b_tau,
            lr,
            b1c,
            b2c,
        );
        adam_scalar(
            &mut self.b_stop,
            grads.b_stop,
            &mut adam.m.b_stop,
            &mut adam.v.b_stop,
            lr,
            b1c,
            b2c,
        );
        adam_scalar(
            &mut self.b_val,
            grads.b_val,
            &mut adam.m.b_val,
            &mut adam.v.b_val,
            lr,
            b1c,
            b2c,
        );
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l > max_l {
            max_l = l;
        }
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = (l - max_l).exp();
        exps.push(e);
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

fn sample_index(probs: &[f32], rng: &mut Rng) -> usize {
    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

fn argmax_index(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

// ============================================================================
// Apprentissage auto-supervisé de la politique de recherche (octets 0..=255)
// ============================================================================

fn distinct_bytes(rng: &mut Rng, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let b = (rng.next_u64() & 0xFF) as u8;
        if !out.contains(&b) {
            out.push(b);
        }
    }
    out
}

// Synthèse de perceptions aléatoires sur tout l'espace octet (aucune chaîne T1 codée en dur).
// Retourne (prefixe_percu, longueur_totale).
fn synth_perception(rng: &mut Rng) -> (Vec<u8>, usize) {
    let family = rng.range_usize(0, 6);
    let full = match family {
        // Répétition périodique (incluant constante quand base_len == 1)
        0 => {
            let base_len = rng.range_usize(1, 5);
            let base = distinct_bytes(rng, base_len);
            let max_copies = if base_len == 1 {
                6
            } else if base_len == 2 {
                4
            } else {
                3
            };
            let copies = rng.range_usize(2, max_copies + 1);
            let mut out = Vec::with_capacity(base_len * copies);
            for _ in 0..copies {
                out.extend_from_slice(&base);
            }
            if rng.chance(0.25) && out.len() > base_len + 1 {
                let keep = rng.range_usize(base_len + 1, out.len());
                out.truncate(keep);
            }
            out
        }
        // Symétrie miroir (paire ou impaire)
        1 => {
            let base_len = rng.range_usize(2, 5);
            let base = distinct_bytes(rng, base_len);
            let odd = rng.chance(0.45);
            let mut out = base.clone();
            let rev_take = if odd { base_len - 1 } else { base_len };
            for i in (0..rev_take).rev() {
                out.push(base[i]);
            }
            out
        }
        // Duplication par foulée (stutter)
        2 => {
            let base_len = rng.range_usize(2, 4);
            let base = distinct_bytes(rng, base_len);
            let rep = rng.range_usize(2, 4);
            let mut out = Vec::with_capacity(base_len * rep);
            for &b in &base {
                for _ in 0..rep {
                    out.push(b);
                }
            }
            out
        }
        // Composition de deux transformations homogènes
        3 => {
            let sub = rng.range_usize(0, 3);
            let ru_ = rng.range_usize(1, 6);
            match sub {
                0 => {
                    // Miroir puis duplication locale
                    let ru = rng.range_usize(2, 3);
                    let base = distinct_bytes(rng, ru);
                    let mut pal = base.clone();
                    for i in (0..(base.len() - 1)).rev() {
                        pal.push(base[i]);
                    }
                    let mut out = Vec::with_capacity(pal.len() * 2);
                    for &b in &pal {
                        out.push(b);
                        out.push(b);
                    }
                    out
                }
                1 => {
                    // Duplication locale puis répétition
                    let base = distinct_bytes(rng, 2);
                    let mut block = Vec::with_capacity(4);
                    for &b in &base {
                        block.push(b);
                        block.push(b);
                    }
                    let mut out = block.clone();
                    out.extend_from_slice(&block);
                    out
                }
                _ => {
                    // Répétition puis miroir
                    let base = distinct_bytes(rng, 2);
                    let mut half = base.clone();
                    half.extend_from_slice(&base);
                    let mut out = half.clone();
                    for i in (0..half.len()).rev() {
                        out.push(half[i]);
                    }
                    out
                }
            }
        }
        // Distracteur irréductible (tautologie H == x à rejeter)
        4 => distinct_bytes(rng, ru_),
        // Égalité isolée unique (cas dégénéré)
        _ => {
            let len = rng.range_usize(3, 6);
            let mut out = distinct_bytes(rng, len);
            let src = rng.range_usize(0, len - 1);
            let dst = rng.range_usize(src + 1, len);
            out[dst] = out[src];
            out
        }
    };

    let total_len = full.len();
    if total_len >= 3 && rng.chance(0.25) {
        let p_len = rng.range_usize(1, total_len);
        (full[..p_len].to_vec(), total_len)
    } else {
        (full, total_len)
    }
}

fn run_training_episode(
    net: &PolicyNet,
    rng: &mut Rng,
    perception: &[u8],
    total_len: usize,
) -> (Vec<StepCache>, bool) {
    let is_partial = perception.len() < total_len;
    let mut cur_w = perception.to_vec();
    let mut h = [0.0f32; HID_DIM];
    let mut consec_tau = 0usize;
    let mut prev_was_tau = false;
    let mut steps = Vec::new();
    let mut caches = Vec::new();
    let mut ok = false;

    for _ in 0..MAX_STEPS {
        let eq_pairs = equality_pairs(&cur_w);
        let cands = plotkin_candidates(&cur_w, &eq_pairs);
        let has_eq = !eq_pairs.is_empty();
        let has_generalized = cands.iter().any(|l| l.steps >= 2);
        let allow_tau = consec_tau < MAX_TAU;
        let allow_stop = cands.is_empty(); // a-priori 2 : ne pas s'arrêter tant qu'une réduction existe

        let cand_feats: Vec<[f32; FEAT_DIM]> = cands
            .iter()
            .map(|law| extract_features(&cur_w, &eq_pairs, law))
            .collect();
        let ctx = build_context(&cand_feats, has_eq, has_generalized, is_partial, prev_was_tau);
        let fwd = net.forward_step(&h, &ctx, &cand_feats, allow_tau, allow_stop);
        let probs = softmax(&fwd.logits);
        let chosen_idx = sample_index(&probs, rng);
        let action = fwd.actions[chosen_idx];

        let mut reward = 0.0f32;
        let mut done = false;

        match action {
            StepAction::Apply(ci) => {
                let law = cands[ci].clone();
                if let Some(next_w) = apply_law(&cur_w, &law) {
                    steps.push(VerifiedStep {
                        pre_len: cur_w.len(),
                        law,
                    });
                    cur_w = next_w;
                    consec_tau = 0;
                    prev_was_tau = false;
                    if !has_internal_eq(&cur_w) {
                        ok = verify_abduction(perception, &cur_w, &steps);
                        reward = if ok { 1.0 } else { -1.0 };
                        done = true;
                    }
                } else {
                    reward = -1.0;
                    done = true;
                }
            }
            StepAction::Tau => {
                consec_tau += 1;
                prev_was_tau = true;
                reward = -0.05; // biais de recherche en apprentissage uniquement
            }
            StepAction::Stop => {
                ok = !has_eq;
                reward = 0.0;
                done = true;
            }
        }

        caches.push(StepCache {
            h_prev: h,
            ctx,
            h: fwd.h_next,
            cand_feats,
            cand_u: fwd.cand_u,
            probs,
            actions: fwd.actions,
            chosen_idx,
            value: fwd.value,
            reward,
        });
        h = fwd.h_next;

        if done {
            break;
        }
    }

    if !ok && !caches.is_empty() {
        let last = caches.len() - 1;
        if caches[last].reward >= 0.0 {
            caches[last].reward = -0.5;
        }
    }

    (caches, ok)
}

fn train_agent(rng: &mut Rng) -> PolicyNet {
    let mut net = PolicyNet::init_random(rng);
    let mut adam = AdamState {
        m: PolicyNet::zeros(),
        v: PolicyNet::zeros(),
        step: 0,
    };

    let num_updates = 400usize;
    let batch_size = 16usize;
    let gamma = 0.75f32; // biais de recherche durant l'apprentissage (absent de l'abduction)
    let vf_coef = 0.5f32;
    let max_grad_norm = 5.0f32;

    for u in 0..num_updates {
        let progress = (u as f32) / (num_updates as f32);
        let lr = 0.02 * (1.0 - 0.75 * progress);
        let entropy_coef = 0.025 * (1.0 - 0.85 * progress);
        let mut grads = PolicyNet::zeros();

        for _ in 0..batch_size {
            let (perception, total_len) = synth_perception(rng);
            let (caches, _ok) = run_training_episode(&net, rng, &perception, total_len);
            net.bptt_accumulate(&mut grads, &caches, gamma, vf_coef, entropy_coef);
        }

        grads.scale(1.0 / (batch_size as f32));
        let norm = grads.norm_sq().sqrt();
        if norm > max_grad_norm {
            grads.scale(max_grad_norm / norm);
        }
        net.adam_update_from(&grads, &mut adam, lr);
    }

    net
}

// ============================================================================
// Abduction (sans terme de longueur) & Auto-explication
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AbductionStatus {
    Conjecture,
    Complete,
}

struct AbductionResult {
    status: AbductionStatus,
    verified: bool,
    residue: Vec<u8>,
    steps: Vec<VerifiedStep>,
    obs_labels: Vec<ObsLabel>,
    lts: Lts,
}

fn abduce(net: &PolicyNet, perception: &[u8], total_len: usize) -> AbductionResult {
    let status = if perception.len() < total_len {
        AbductionStatus::Conjecture
    } else {
        AbductionStatus::Complete
    };
    let is_partial = status == AbductionStatus::Conjecture;

    let mut cur_w = perception.to_vec();
    let mut h = [0.0f32; HID_DIM];
    let mut consec_tau = 0usize;
    let mut prev_was_tau = false;
    let mut steps = Vec::new();
    let mut obs_labels = Vec::new();
    let mut lts = Lts::new_initial();
    let mut s_cur = lts.start;
    let mut terminated = false;

    for _ in 0..MAX_STEPS {
        let eq_pairs = equality_pairs(&cur_w);
        let cands = plotkin_candidates(&cur_w, &eq_pairs);
        let has_eq = !eq_pairs.is_empty();
        let has_generalized = cands.iter().any(|l| l.steps >= 2);
        let allow_tau = consec_tau < MAX_TAU;
        let allow_stop = cands.is_empty();

        let cand_feats: Vec<[f32; FEAT_DIM]> = cands
            .iter()
            .map(|law| extract_features(&cur_w, &eq_pairs, law))
            .collect();
        let ctx = build_context(&cand_feats, has_eq, has_generalized, is_partial, prev_was_tau);
        let fwd = net.forward_step(&h, &ctx, &cand_feats, allow_tau, allow_stop);
        let chosen_idx = argmax_index(&fwd.logits);
        let action = fwd.actions[chosen_idx];

        match action {
            StepAction::Tau => {
                let s_new = lts.add_state();
                lts.edges.push((s_cur, TraceLabel::Tau, s_new));
                s_cur = s_new;
                h = fwd.h_next;
                consec_tau += 1;
                prev_was_tau = true;
            }
            StepAction::Apply(ci) => {
                let law = cands[ci].clone();
                let obs = ObsLabel::from_features(&cand_feats[ci]);
                let next_w = match apply_law(&cur_w, &law) {
                    Some(w) => w,
                    None => break,
                };
                steps.push(VerifiedStep {
                    pre_len: cur_w.len(),
                    law,
                });
                let s_new = lts.add_state();
                lts.edges
                    .push((s_cur, TraceLabel::Obs(obs.clone(), fwd.h_next.to_vec()), s_new));
                obs_labels.push(obs);
                s_cur = s_new;
                h = fwd.h_next;
                cur_w = next_w;
                consec_tau = 0;
                prev_was_tau = false;

                if !has_internal_eq(&cur_w) {
                    let verified = verify_abduction(perception, &cur_w, &steps);
                    lts.state_tags[s_cur] = (true, verified, false);
                    terminated = true;
                    break;
                }
            }
            StepAction::Stop => {
                lts.state_tags[s_cur] = (true, false, has_eq);
                terminated = true;
                break;
            }
        }
    }

    let verified = verify_abduction(perception, &cur_w, &steps);
    if !terminated {
        lts.state_tags[s_cur] = (true, verified, has_internal_eq(&cur_w));
    }

    AbductionResult {
        status,
        verified,
        residue: cur_w,
        steps,
        obs_labels,
        lts,
    }
}

fn format_bytes(bytes: &[u8]) -> String {
    if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        let mut s = String::with_capacity(bytes.len());
        for &b in bytes {
            s.push(b as char);
        }
        s
    } else {
        let parts: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
        parts.join(" ")
    }
}

fn format_trace(res: &AbductionResult) -> String {
    if res.obs_labels.is_empty() {
        return "∅ (irréductible)".to_string();
    }
    let parts: Vec<String> = res
        .obs_labels
        .iter()
        .zip(res.steps.iter())
        .map(|(obs, st)| {
            format!(
                "{}(u={},v={},gap1={},ovl={},gap={},post_eq={})",
                obs.dir_name(),
                st.law.u,
                st.law.v,
                obs.unit_gap as u8,
                obs.overlap as u8,
                obs.has_gap as u8,
                obs.post_eq_nonempty as u8
            )
        })
        .collect();
    parts.join(" -> ")
}

fn print_result(label: &str, input: &[u8], res: &AbductionResult) {
    println!(
        "  {label:<10} | x={:<8} | {:?} | verified={:<5} | H={:<6} | trace={}",
        format_bytes(input),
        res.status,
        res.verified,
        format_bytes(&res.residue),
        format_trace(res)
    );
}

// ============================================================================
// Vérification Go/No-go T1 + généralisation + streaming
// ============================================================================

fn main() -> ExitCode {
    let mut rng = Rng::new(0x5048_4953_4841_5250); // "PHISHARP"
    let net = train_agent(&mut rng);
    let eps = 1e-4f32;

    println!("=== Phisharp : Go/No-go T1 (Quotient par renommage & bisimulation ε) ===");

    let r_abab = abduce(&net, b"abab", 4);
    let r_cdcd = abduce(&net, b"cdcd", 4);
    let r_abba = abduce(&net, b"abba", 4);
    let r_cddc = abduce(&net, b"cddc", 4);
    let r_aaaa = abduce(&net, b"aaaa", 4);
    let r_zzzz = abduce(&net, b"zzzz", 4);

    print_result("abab", b"abab", &r_abab);
    print_result("cdcd", b"cdcd", &r_cdcd);
    print_result("abba", b"abba", &r_abba);
    print_result("cddc", b"cddc", &r_cddc);
    print_result("aaaa", b"aaaa", &r_aaaa);
    print_result("zzzz", b"zzzz", &r_zzzz);

    let eq_abab_cdcd = weak_eps_bisimilar(&r_abab.lts, &r_cdcd.lts, eps);
    let eq_abba_cddc = weak_eps_bisimilar(&r_abba.lts, &r_cddc.lts, eps);
    let eq_aaaa_zzzz = weak_eps_bisimilar(&r_aaaa.lts, &r_zzzz.lts, eps);
    let sep_abab_abba = !weak_eps_bisimilar(&r_abab.lts, &r_abba.lts, eps);
    let sep_abab_aaaa = !weak_eps_bisimilar(&r_abab.lts, &r_aaaa.lts, eps);
    let sep_abba_aaaa = !weak_eps_bisimilar(&r_abba.lts, &r_aaaa.lts, eps);

    let abab_ok = r_abab.verified && r_abab.residue == b"ab" && r_abab.residue != b"abab";
    let cdcd_ok = r_cdcd.verified && r_cdcd.residue == b"cd" && r_cdcd.residue != b"cdcd";
    let abba_ok = r_abba.verified && r_abba.residue == b"ab" && r_abba.residue != b"abba";
    let aaaa_ok = r_aaaa.verified && r_aaaa.residue == b"a" && r_aaaa.residue != b"aaaa";

    println!("\n--- Contrôles T1 (ε = {eps}) ---");
    println!("  abab ~ cdcd  : {eq_abab_cdcd}  (résidus ab/cd valides: {})", abab_ok && cdcd_ok);
    println!("  abba ~ cddc  : {eq_abba_cddc}");
    println!("  aaaa ~ zzzz  : {eq_aaaa_zzzz}");
    println!("  abab ≁ abba  : {sep_abab_abba}");
    println!("  abab ≁ aaaa  : {sep_abab_aaaa}");
    println!("  abba ≁ aaaa  : {sep_abba_aaaa}");

    // Stress-test de la bisimulation faible (pas silencieux τ + tolérance métrique ε)
    let cdcd_tau = inject_taus(&r_cdcd.lts, 2, 1);
    let abba_tau = inject_taus(&r_abba.lts, 1, 2);
    let tau_eq = weak_eps_bisimilar(&r_abab.lts, &cdcd_tau, eps);
    let tau_sep = !weak_eps_bisimilar(&r_abab.lts, &abba_tau, eps);

    let cdcd_near = perturb_obs(&r_cdcd.lts, 5e-4);
    let cdcd_far = perturb_obs(&r_cdcd.lts, 5e-2);
    let metric_accept = weak_eps_bisimilar(&r_abab.lts, &cdcd_near, 1e-3);
    let metric_reject = !weak_eps_bisimilar(&r_abab.lts, &cdcd_far, 1e-3);

    println!("\n--- Contrôles bisimulation faible ε ---");
    println!("  abab ~ τ²·cdcd·τ          : {tau_eq}");
    println!("  abab ≁ τ·abba·τ²          : {tau_sep}");
    println!("  tolérance ε=1e-3 (δ=5e-4) : {metric_accept}");
    println!("  rejet     ε=1e-3 (δ=5e-2) : {metric_reject}");

    // Généralisation au-delà de la longueur 4
    println!("\n--- Généralisation & Non-tautologie ---");
    let r_abcabc = abduce(&net, b"abcabc", 6);
    let r_xyzxyz = abduce(&net, b"xyzxyz", 6);
    let r_aabb = abduce(&net, b"aabb", 4);
    let r_mmnn = abduce(&net, b"mmnn", 4);
    let r_aabbaa = abduce(&net, b"aabbaa", 6);
    let r_abccba = abduce(&net, b"abccba", 6);
    let r_pqqp = abduce(&net, b"pqqp", 4);
    let r_abcd = abduce(&net, b"abcd", 4);

    print_result("abcabc", b"abcabc", &r_abcabc);
    print_result("xyzxyz", b"xyzxyz", &r_xyzxyz);
    print_result("aabb", b"aabb", &r_aabb);
    print_result("mmnn", b"mmnn", &r_mmnn);
    print_result("aabbaa", b"aabbaa", &r_aabbaa);
    print_result("abccba", b"abccba", &r_abccba);
    print_result("pqqp", b"pqqp", &r_pqqp);
    print_result("abcd", b"abcd", &r_abcd);

    let eq_abc_xyz = weak_eps_bisimilar(&r_abcabc.lts, &r_xyzxyz.lts, eps);
    let eq_aabb_mmnn = weak_eps_bisimilar(&r_aabb.lts, &r_mmnn.lts, eps);
    let aabbaa_ok = r_aabbaa.verified && r_aabbaa.residue == b"ab";
    let abcd_refused = !r_abcd.verified && r_abcd.residue == b"abcd";

    println!("  abcabc ~ xyzxyz : {eq_abc_xyz}");
    println!("  aabb ~ mmnn     : {eq_aabb_mmnn}");
    println!("  aabbaa -> ab    : {aabbaa_ok}");
    println!("  abcd refusé     : {abcd_refused} (H == x rejeté comme tautologie)");
    match measure_min_eps(&r_abccba.lts, &r_pqqp.lts) {
        Some(min_e) => println!("  abccba ~ pqqp   : ε minimal = {min_e:.6}"),
        None => println!("  abccba ~ pqqp   : étiquettes distinctes"),
    }

    // Streaming : révision des conjectures tant que perçu < longueur réelle
    println!("\n--- Perception continue (conjectures) ---");
    for stream in [b"abab".as_slice(), b"abba".as_slice()] {
        let total = stream.len();
        for t in 1..=total {
            let prefix = &stream[..t];
            let res = abduce(&net, prefix, total);
            print_result(&format!("t={t}/{total}"), prefix, &res);
        }
    }

    let go = eq_abab_cdcd
        && eq_abba_cddc
        && eq_aaaa_zzzz
        && sep_abab_abba
        && sep_abab_aaaa
        && sep_abba_aaaa
        && abab_ok
        && cdcd_ok
        && abba_ok
        && aaaa_ok
        && tau_eq
        && tau_sep
        && metric_accept
        && metric_reject
        && eq_abc_xyz
        && eq_aabb_mmnn
        && aabbaa_ok
        && abcd_refused;

    println!("\n=== RÉSULTAT : {} ===", if go { "GO" } else { "NO-GO" });
    if go {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}