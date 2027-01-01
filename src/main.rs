use std::collections::HashSet;
use std::process::ExitCode;

// Architecture 100% connexioniste — AUCUN terme de longueur / MDL dans ces dimensions ni dans abduce().
const FEAT_DIM: usize = 20;
const CTX_DIM: usize = FEAT_DIM * 2 + 4; // mean(all) + max(homogènes) + [has_eq, has_gen, is_partial, prev_tau]
const HID_DIM: usize = 20;
const ATT_DIM: usize = 16;
const MAX_STEPS: usize = 8;
const MAX_STEPS_M0: usize = 64;
const MAX_TAU: usize = 2;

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
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.range_usize(0, i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AffineLaw {
    i0: usize,
    j0: usize,
    u: isize,
    v: isize,
    steps: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct VerifiedStep {
    pre_len: usize,
    law: AffineLaw,
}

fn is_shift_law(law: &AffineLaw) -> bool {
    law.steps >= 2 && law.u > 0 && law.v > 0 && law.u == law.v
}
fn is_reflect_law(law: &AffineLaw) -> bool {
    law.steps >= 2 && law.u > 0 && law.v < 0 && law.u == -law.v
}
fn is_broadcast_law(law: &AffineLaw) -> bool {
    law.steps >= 2 && law.u == 0 && law.v > 0
}
fn is_skew_law(law: &AffineLaw) -> bool {
    law.steps >= 2 && !is_shift_law(law) && !is_reflect_law(law) && !is_broadcast_law(law)
}
fn law_kind_name(law: &AffineLaw) -> &'static str {
    if law.steps <= 1 {
        "single"
    } else if is_shift_law(law) {
        "shift"
    } else if is_reflect_law(law) {
        "reflect"
    } else if is_broadcast_law(law) {
        "broadcast"
    } else {
        "skew"
    }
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
    if steps.is_empty() || residue == perception {
        return false;
    }
    if !residue.iter().all(|b| perception.contains(b)) {
        return false;
    }
    if has_internal_eq(residue) {
        return false;
    }
    simulate_trace(residue, steps).as_deref() == Some(perception)
}

// Attributs strictement relationnels (Position, Égalité, Généralisation de Plotkin).
// AUCUNE longueur, AUCUN coût en bits, AUCUN ratio de compression.
fn extract_features(w: &[u8], eq_pairs: &[(usize, usize)], law: &AffineLaw) -> [f32; FEAT_DIM] {
    let k = w.len();
    let pairs = law_pairs(law);
    let is_generalized = law.steps >= 2;
    let dir_shift = is_shift_law(law);
    let dir_reflect = is_reflect_law(law);
    let dir_broadcast = is_broadcast_law(law);
    let dir_skew = is_skew_law(law);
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
    let covers_all_eq =
        pairs.len() == eq_pairs.len() && eq_pairs.iter().all(|ep| pairs.contains(ep));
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
    let corroborated = law.steps >= 3; // au-delà d'une droite triviale à 2 points
    let all_pos_covered = (0..k).all(|p| is_src[p] || is_tgt[p]);
    let disjoint_adj = max_i + 1 == min_j;
    let no_outer_margin = starts_left && touches_right;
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
        b(corroborated),
        b(all_pos_covered),
        b(disjoint_adj),
        b(no_outer_margin),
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
        let mut has_hom = false;
        for feat in cand_feats {
            for f in 0..FEAT_DIM {
                ctx[f] += feat[f] * inv;
            }
            // Pooling max uniquement sur les lois homogènes (généralisées et non-skew).
            if feat[4] > 0.5 && feat[3] < 0.5 {
                has_hom = true;
                for f in 0..FEAT_DIM {
                    if f == 14 {
                        let clean = 1.0 - feat[14];
                        if clean > ctx[FEAT_DIM + f] {
                            ctx[FEAT_DIM + f] = clean;
                        }
                    } else if feat[f] > ctx[FEAT_DIM + f] {
                        ctx[FEAT_DIM + f] = feat[f];
                    }
                }
            }
        }
        let _ = has_hom;
    }
    ctx[FEAT_DIM * 2] = if has_eq { 1.0 } else { 0.0 };
    ctx[FEAT_DIM * 2 + 1] = if has_generalized { 1.0 } else { 0.0 };
    ctx[FEAT_DIM * 2 + 2] = if is_partial { 1.0 } else { 0.0 };
    ctx[FEAT_DIM * 2 + 3] = if prev_was_tau { 1.0 } else { 0.0 };
    ctx
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ObsLabel {
    dir_class: u8,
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
    corroborated: bool,
    all_pos_covered: bool,
    disjoint_adj: bool,
    no_outer_margin: bool,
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
            corroborated: phi[16] > 0.5,
            all_pos_covered: phi[17] > 0.5,
            disjoint_adj: phi[18] > 0.5,
            no_outer_margin: phi[19] > 0.5,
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
                for (lbl1, v1, p2) in &wa_obs[p] {
                    let matched = wb_obs[q].iter().any(|(lbl2, v2, q2)| {
                        lbl1 == lbl2 && l_inf_dist(v1, v2) <= eps && rel[*p2][*q2]
                    });
                    if !matched {
                        ok = false;
                        break;
                    }
                }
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
                if ok {
                    for &(from, ref lbl, to) in &a.edges {
                        if from == p
                            && matches!(lbl, TraceLabel::Tau)
                            && !tb_close[q].iter().any(|&q2| rel[to][q2])
                        {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    for &(from, ref lbl, to) in &b.edges {
                        if from == q
                            && matches!(lbl, TraceLabel::Tau)
                            && !ta_close[p].iter().any(|&p2| rel[p2][to])
                        {
                            ok = false;
                            break;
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
        start: 0,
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

// =====================================================================
// Codec binaire préfixe auto-délimité (round-trip vérifié bit à bit)
// UTILISÉ UNIQUEMENT : (1) comme biais de recherche pendant l'entraînement,
//                      (2) pour l'audit externe T2.
// JAMAIS appelé depuis abduce(), verify_abduction() ou PolicyNet.
// =====================================================================

fn ceil_log2(range: usize) -> usize {
    if range <= 1 {
        0
    } else {
        (usize::BITS - (range - 1).leading_zeros()) as usize
    }
}
fn rank_pair_strict(i: usize, j: usize, lim: usize) -> usize {
    debug_assert!(i < j && j < lim);
    let mut rank = 0usize;
    for a in 0..i {
        rank += lim - 1 - a;
    }
    rank + (j - i - 1)
}
fn unrank_pair_strict(mut rank: usize, lim: usize) -> Option<(usize, usize)> {
    for i in 0..lim {
        let row = lim - 1 - i;
        if rank < row {
            return Some((i, i + 1 + rank));
        }
        rank -= row;
    }
    None
}
fn rank_pair_le(i: usize, j: usize, m: usize) -> usize {
    debug_assert!(i <= j && j < m);
    let mut rank = 0usize;
    for a in 0..i {
        rank += m - a;
    }
    rank + (j - i)
}
fn unrank_pair_le(mut rank: usize, m: usize) -> Option<(usize, usize)> {
    for i in 0..m {
        let row = m - i;
        if rank < row {
            return Some((i, i + rank));
        }
        rank -= row;
    }
    None
}

struct BitWriter {
    bits: Vec<bool>,
}
impl BitWriter {
    fn new() -> Self {
        Self { bits: Vec::new() }
    }
    fn write_bit(&mut self, b: bool) {
        self.bits.push(b);
    }
    fn write_gamma(&mut self, v: usize) {
        assert!(v >= 1);
        let k = (usize::BITS - 1 - v.leading_zeros()) as usize;
        for _ in 0..k {
            self.write_bit(false);
        }
        for shift in (0..=k).rev() {
            self.write_bit(((v >> shift) & 1) != 0);
        }
    }
    fn write_bounded(&mut self, val: usize, range: usize) {
        assert!(range >= 1 && val < range);
        let nb = ceil_log2(range);
        for shift in (0..nb).rev() {
            self.write_bit(((val >> shift) & 1) != 0);
        }
    }
    fn write_byte(&mut self, byte: u8) {
        for shift in (0..8).rev() {
            self.write_bit(((byte >> shift) & 1) != 0);
        }
    }
}

struct BitReader<'a> {
    bits: &'a [bool],
    pos: usize,
}
impl<'a> BitReader<'a> {
    fn new(bits: &'a [bool]) -> Self {
        Self { bits, pos: 0 }
    }
    fn read_bit(&mut self) -> Option<bool> {
        let b = *self.bits.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }
    fn read_gamma(&mut self) -> Option<usize> {
        let mut zeros = 0usize;
        while !self.read_bit()? {
            zeros += 1;
            if zeros > 30 {
                return None;
            }
        }
        let mut val = 1usize;
        for _ in 0..zeros {
            val = (val << 1) | (self.read_bit()? as usize);
        }
        Some(val)
    }
    fn read_bounded(&mut self, range: usize) -> Option<usize> {
        if range == 0 {
            return None;
        }
        let nb = ceil_log2(range);
        let mut val = 0usize;
        for _ in 0..nb {
            val = (val << 1) | (self.read_bit()? as usize);
        }
        if val < range { Some(val) } else { None }
    }
    fn read_byte(&mut self) -> Option<u8> {
        let mut val = 0u8;
        for _ in 0..8 {
            val = (val << 1) | (self.read_bit()? as u8);
        }
        Some(val)
    }
}

fn encode_law(bw: &mut BitWriter, pre_len: usize, law: &AffineLaw) {
    if law.steps == 1 {
        assert!(pre_len >= 2);
        bw.write_bit(false);
        bw.write_bit(false);
        let n_pairs = pre_len * (pre_len - 1) / 2;
        bw.write_bounded(rank_pair_strict(law.i0, law.j0, pre_len), n_pairs);
    } else if is_shift_law(law) {
        assert!(pre_len >= 3);
        let s = law.steps;
        let u = law.u as usize;
        bw.write_bit(false);
        bw.write_bit(true);
        bw.write_bounded(s - 2, pre_len - 2);
        let max_u = (pre_len - 2) / (s - 1);
        bw.write_bounded(u - 1, max_u);
        let lim = pre_len - u * (s - 1);
        let n_pairs = lim * (lim - 1) / 2;
        bw.write_bounded(rank_pair_strict(law.i0, law.j0, lim), n_pairs);
    } else if is_reflect_law(law) {
        assert!(pre_len >= 4);
        let s = law.steps;
        let u = law.u as usize;
        bw.write_bit(true);
        bw.write_bit(false);
        bw.write_bounded(s - 2, pre_len / 2 - 1);
        let max_u = (pre_len - 2) / (2 * (s - 1));
        bw.write_bounded(u - 1, max_u);
        let d = 2 * u * (s - 1) + 1;
        let m = pre_len - d;
        let n_pairs = m * (m + 1) / 2;
        bw.write_bounded(rank_pair_le(law.i0, law.j0 - d, m), n_pairs);
    } else if is_broadcast_law(law) {
        assert!(pre_len >= 3);
        let s = law.steps;
        let v = law.v as usize;
        bw.write_bit(true);
        bw.write_bit(true);
        bw.write_bit(false);
        bw.write_bounded(s - 2, pre_len - 2);
        let max_v = (pre_len - 2) / (s - 1);
        bw.write_bounded(v - 1, max_v);
        let lim = pre_len - v * (s - 1);
        let n_pairs = lim * (lim - 1) / 2;
        bw.write_bounded(rank_pair_strict(law.i0, law.j0, lim), n_pairs);
    } else {
        assert!(pre_len >= 3 && law.steps >= 2);
        let s = law.steps;
        let span = (s - 1) as isize;
        let i_last = (law.i0 as isize + law.u * span) as usize;
        let j_last = (law.j0 as isize + law.v * span) as usize;
        bw.write_bit(true);
        bw.write_bit(true);
        bw.write_bit(true);
        bw.write_bounded(s - 2, pre_len - 2);
        let n_pairs = pre_len * (pre_len - 1) / 2;
        bw.write_bounded(rank_pair_strict(law.i0, law.j0, pre_len), n_pairs);
        bw.write_bounded(rank_pair_strict(i_last, j_last, pre_len), n_pairs);
    }
}

fn decode_law(br: &mut BitReader<'_>, pre_len: usize) -> Option<AffineLaw> {
    let b0 = br.read_bit()?;
    let b1 = br.read_bit()?;
    match (b0, b1) {
        (false, false) => {
            if pre_len < 2 {
                return None;
            }
            let n_pairs = pre_len * (pre_len - 1) / 2;
            let (i0, j0) = unrank_pair_strict(br.read_bounded(n_pairs)?, pre_len)?;
            Some(AffineLaw {
                i0,
                j0,
                u: 0,
                v: 0,
                steps: 1,
            })
        }
        (false, true) => {
            if pre_len < 3 {
                return None;
            }
            let s = br.read_bounded(pre_len - 2)? + 2;
            let max_u = (pre_len - 2) / (s - 1);
            let u = br.read_bounded(max_u)? + 1;
            let lim = pre_len - u * (s - 1);
            let n_pairs = lim * (lim - 1) / 2;
            let (i0, j0) = unrank_pair_strict(br.read_bounded(n_pairs)?, lim)?;
            Some(AffineLaw {
                i0,
                j0,
                u: u as isize,
                v: u as isize,
                steps: s,
            })
        }
        (true, false) => {
            if pre_len < 4 {
                return None;
            }
            let s = br.read_bounded(pre_len / 2 - 1)? + 2;
            let max_u = (pre_len - 2) / (2 * (s - 1));
            let u = br.read_bounded(max_u)? + 1;
            let d = 2 * u * (s - 1) + 1;
            let m = pre_len - d;
            let n_pairs = m * (m + 1) / 2;
            let (i0, jp) = unrank_pair_le(br.read_bounded(n_pairs)?, m)?;
            let ui = u as isize;
            Some(AffineLaw {
                i0,
                j0: jp + d,
                u: ui,
                v: -ui,
                steps: s,
            })
        }
        (true, true) => {
            let b2 = br.read_bit()?;
            if pre_len < 3 {
                return None;
            }
            let s = br.read_bounded(pre_len - 2)? + 2;
            if !b2 {
                let max_v = (pre_len - 2) / (s - 1);
                let v = br.read_bounded(max_v)? + 1;
                let lim = pre_len - v * (s - 1);
                let n_pairs = lim * (lim - 1) / 2;
                let (i0, j0) = unrank_pair_strict(br.read_bounded(n_pairs)?, lim)?;
                Some(AffineLaw {
                    i0,
                    j0,
                    u: 0,
                    v: v as isize,
                    steps: s,
                })
            } else {
                let n_pairs = pre_len * (pre_len - 1) / 2;
                let (i0, j0) = unrank_pair_strict(br.read_bounded(n_pairs)?, pre_len)?;
                let (i_last, j_last) = unrank_pair_strict(br.read_bounded(n_pairs)?, pre_len)?;
                let span = (s - 1) as isize;
                let di = i_last as isize - i0 as isize;
                let dj = j_last as isize - j0 as isize;
                if di % span != 0 || dj % span != 0 {
                    return None;
                }
                let u = di / span;
                let v = dj / span;
                if v == 0 || (u == 0 && v < 0) {
                    return None;
                }
                Some(AffineLaw {
                    i0,
                    j0,
                    u,
                    v,
                    steps: s,
                })
            }
        }
    }
}

fn law_codec_bits(pre_len: usize, law: &AffineLaw) -> usize {
    let mut bw = BitWriter::new();
    encode_law(&mut bw, pre_len, law);
    bw.bits.len()
}

fn encode_explanation(perception: &[u8], residue: &[u8], steps: &[VerifiedStep]) -> Vec<bool> {
    let mut bw = BitWriter::new();
    if steps.is_empty() {
        bw.write_bit(false);
        for &b in perception {
            bw.write_byte(b);
        }
        return bw.bits;
    }
    bw.write_bit(true);
    bw.write_gamma(steps.len());
    let mut cur_len = perception.len();
    for step in steps {
        assert_eq!(step.pre_len, cur_len);
        encode_law(&mut bw, step.pre_len, &step.law);
        cur_len -= step.law.steps;
    }
    assert_eq!(cur_len, residue.len());
    for &b in residue {
        bw.write_byte(b);
    }
    bw.bits
}

fn decode_explanation(bits: &[bool], perc_len: usize) -> Option<Vec<u8>> {
    let mut br = BitReader::new(bits);
    let is_explained = br.read_bit()?;
    if !is_explained {
        let mut out = Vec::with_capacity(perc_len);
        for _ in 0..perc_len {
            out.push(br.read_byte()?);
        }
        return if br.pos == bits.len() {
            Some(out)
        } else {
            None
        };
    }
    let step_cnt = br.read_gamma()?;
    if step_cnt > perc_len {
        return None;
    }
    let mut cur_len = perc_len;
    let mut steps = Vec::with_capacity(step_cnt);
    for _ in 0..step_cnt {
        let law = decode_law(&mut br, cur_len)?;
        if law.steps == 0 || law.steps >= cur_len {
            return None;
        }
        steps.push(VerifiedStep {
            pre_len: cur_len,
            law,
        });
        cur_len -= steps.last().unwrap().law.steps;
    }
    let mut residue = Vec::with_capacity(cur_len);
    for _ in 0..cur_len {
        residue.push(br.read_byte()?);
    }
    if br.pos != bits.len() {
        return None;
    }
    simulate_trace(&residue, &steps)
}

fn trace_codec_payload_bits(perc_len: usize, residue: &[u8], steps: &[VerifiedStep]) -> usize {
    if steps.is_empty() {
        return 8 * perc_len;
    }
    let bits = encode_explanation(residue, residue, steps);
    // Note: on évite l'assert(cur_len==res) en codant le vrai flux depuis perc_len.
    let _ = bits;
    let mut bw = BitWriter::new();
    bw.write_gamma(steps.len());
    let mut cur_len = perc_len;
    for step in steps {
        encode_law(&mut bw, cur_len, &step.law);
        cur_len -= step.law.steps;
    }
    debug_assert_eq!(cur_len, residue.len());
    bw.bits.len()
}

fn flatten_to_singles(steps: &[VerifiedStep]) -> Vec<VerifiedStep> {
    let mut out = Vec::new();
    for step in steps {
        let mut pairs = law_pairs(&step.law);
        pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let mut cur_len = step.pre_len;
        for (i, j) in pairs {
            out.push(VerifiedStep {
                pre_len: cur_len,
                law: AffineLaw {
                    i0: i,
                    j0: j,
                    u: 0,
                    v: 0,
                    steps: 1,
                },
            });
            cur_len -= 1;
        }
    }
    out
}

fn log2_comb(n: usize, k: usize) -> f64 {
    if k == 0 || k >= n {
        return 0.0;
    }
    let kk = k.min(n - k);
    let mut acc = 0.0f64;
    for i in 0..kk {
        acc += ((n - i) as f64).log2() - ((i + 1) as f64).log2();
    }
    acc
}

fn palette_ideal_bits(w: &[u8]) -> f64 {
    let n = w.len();
    if n == 0 {
        return 0.0;
    }
    let mut seen: Vec<u8> = Vec::new();
    let mut seq = 0.0f64;
    for &b in w {
        if !seen.contains(&b) {
            seen.push(b);
        } else {
            seq += (seen.len() as f64).log2();
        }
    }
    let m = seen.len();
    let mask = if n > 1 {
        log2_comb(n - 1, m - 1)
    } else {
        0.0
    };
    (ceil_log2(n) as f64) + (8 * m) as f64 + mask + seq
}

struct TraceAudit {
    raw8_bits: usize,
    i_bits: usize,
    t_bits: usize,
    total_payload_bits: usize,
    t_single_bits: usize,
    pal_ideal_bits: f64,
    num_steps: usize,
    removed_bytes: usize,
    single_steps: usize,
    single_bytes: usize,
    skew_steps: usize,
    skew_2pt_steps: usize,
    expanding_steps: usize,
    round_trip_ok: bool,
}

fn audit_trace(perception: &[u8], residue: &[u8], steps: &[VerifiedStep]) -> TraceAudit {
    let raw8_bits = 8 * perception.len();
    let i_bits = 8 * residue.len();
    let pal_bits = palette_ideal_bits(perception);
    if steps.is_empty() {
        return TraceAudit {
            raw8_bits,
            i_bits,
            t_bits: 0,
            total_payload_bits: i_bits,
            t_single_bits: 0,
            pal_ideal_bits: pal_bits,
            num_steps: 0,
            removed_bytes: 0,
            single_steps: 0,
            single_bytes: 0,
            skew_steps: 0,
            skew_2pt_steps: 0,
            expanding_steps: 0,
            round_trip_ok: true,
        };
    }
    let encoded = encode_explanation(perception, residue, steps);
    let rt_main = decode_explanation(&encoded, perception.len()).as_deref() == Some(perception);
    let t_bits = encoded.len() - 1 - i_bits;

    let singles = flatten_to_singles(steps);
    let enc_single = encode_explanation(perception, residue, &singles);
    let rt_single =
        decode_explanation(&enc_single, perception.len()).as_deref() == Some(perception);
    let t_single_bits = enc_single.len() - 1 - i_bits;

    let mut removed_bytes = 0usize;
    let mut single_steps = 0usize;
    let mut single_bytes = 0usize;
    let mut skew_steps = 0usize;
    let mut skew_2pt_steps = 0usize;
    let mut expanding_steps = 0usize;
    for st in steps {
        removed_bytes += st.law.steps;
        let sb = law_codec_bits(st.pre_len, &st.law);
        if sb >= 8 * st.law.steps {
            expanding_steps += 1;
        }
        if st.law.steps == 1 {
            single_steps += 1;
            single_bytes += st.law.steps;
        } else if is_skew_law(&st.law) {
            skew_steps += 1;
            if st.law.steps == 2 {
                skew_2pt_steps += 1;
            }
        }
    }
    TraceAudit {
        raw8_bits,
        i_bits,
        t_bits,
        total_payload_bits: i_bits + t_bits,
        t_single_bits,
        pal_ideal_bits: pal_bits,
        num_steps: steps.len(),
        removed_bytes,
        single_steps,
        single_bytes,
        skew_steps,
        skew_2pt_steps,
        expanding_steps,
        round_trip_ok: rt_main && rt_single,
    }
}

// =====================================================================
// Politique récurrente 100% connexioniste (REINFORCE + BPTT + Adam)
// =====================================================================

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
            let dv = -vf_coef * adv;
            grads.b_val += dv;
            for i in 0..HID_DIM {
                grads.w_val[i] += dv * cache.h[i];
                dh[i] += dv * self.w_val[i];
            }
            let mut entropy = 0.0f32;
            for &p in &cache.probs {
                let pc = p.max(1e-7);
                entropy -= pc * pc.ln();
            }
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

fn is_clean_single_hom(w: &[u8]) -> bool {
    let eq = equality_pairs(w);
    let cands = plotkin_candidates(w, &eq);
    for law in cands {
        if law.steps >= 2 && !is_skew_law(&law) {
            if let Some(next_w) = apply_law(w, &law) {
                if !has_internal_eq(&next_w) {
                    return true;
                }
            }
        }
    }
    false
}

fn synth_perception(rng: &mut Rng) -> (Vec<u8>, usize, bool) {
    const HEX: &[u8] = b"0123456789abcdef";
    const DNA: &[u8] = b"ACGT";
    let family = rng.range_usize(0, 12);
    let (full, mut is_comp) = match family {
        0 | 1 => {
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
            if rng.chance(0.25) && out.len() > base_len + 2 {
                let keep = rng.range_usize(base_len + 2, out.len());
                out.truncate(keep);
            }
            (out, true)
        }
        2 | 3 => {
            let base_len = rng.range_usize(2, 6);
            let base = distinct_bytes(rng, base_len);
            let odd = base_len >= 3 && rng.chance(0.45);
            let mut out = base.clone();
            let rev_take = if odd { base_len - 1 } else { base_len };
            for i in (0..rev_take).rev() {
                out.push(base[i]);
            }
            (out, true)
        }
        4 => {
            if rng.chance(0.65) {
                let base_len = rng.range_usize(2, 5);
                let base = distinct_bytes(rng, base_len);
                let rep = rng.range_usize(2, 4);
                let mut out = Vec::with_capacity(base_len * rep);
                for &b in &base {
                    for _ in 0..rep {
                        out.push(b);
                    }
                }
                (out, true)
            } else {
                let base_len = rng.range_usize(2, 5);
                let base = distinct_bytes(rng, base_len + 1);
                let mut out = Vec::with_capacity(base_len * 2 + 1);
                out.extend_from_slice(&base[..base_len]);
                out.push(base[base_len]);
                out.extend_from_slice(&base[..base_len]);
                (out, true)
            }
        }
        5 => {
            let sub = rng.range_usize(0, 3);
            let out = match sub {
                0 => {
                    let base = distinct_bytes(rng, 2);
                    vec![base[0], base[0], base[1], base[1], base[0], base[0]]
                }
                1 => {
                    let base = distinct_bytes(rng, 2);
                    vec![
                        base[0], base[0], base[1], base[1], base[0], base[0], base[1], base[1],
                    ]
                }
                _ => {
                    let base = distinct_bytes(rng, 2);
                    vec![
                        base[0], base[1], base[0], base[1], base[1], base[0], base[1], base[0],
                    ]
                }
            };
            (out, true)
        }
        6 => {
            let len = rng.range_usize(1, 10);
            (distinct_bytes(rng, len), false)
        }
        7 => {
            let len = rng.range_usize(3, 12);
            let mut out = distinct_bytes(rng, len);
            let src = rng.range_usize(0, len - 1);
            let dst = rng.range_usize(src + 1, len);
            out[dst] = out[src];
            (out, false)
        }
        8 => {
            let len = rng.range_usize(5, 16);
            let mut out = distinct_bytes(rng, len);
            for _ in 0..16 {
                let mut idxs: Vec<usize> = Vec::with_capacity(4);
                while idxs.len() < 4 {
                    let p = rng.range_usize(0, len);
                    if !idxs.contains(&p) {
                        idxs.push(p);
                    }
                }
                let (mut i1, mut j1) = (idxs[0], idxs[1]);
                let (mut i2, mut j2) = (idxs[2], idxs[3]);
                if i1 > j1 {
                    std::mem::swap(&mut i1, &mut j1);
                }
                if i2 > j2 {
                    std::mem::swap(&mut i2, &mut j2);
                }
                let u = i2 as isize - i1 as isize;
                let v = j2 as isize - j1 as isize;
                if u != 0 && v != 0 && u != v && u != -v {
                    out[j1] = out[i1];
                    out[j2] = out[i2];
                    break;
                }
            }
            (out, false)
        }
        9 => {
            let len = rng.range_usize(8, 41);
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                out.push((rng.next_u64() & 0xFF) as u8);
            }
            (out, false)
        }
        10 => {
            let kind = rng.range_usize(0, 3);
            let len = if kind == 2 {
                rng.range_usize(8, 17)
            } else {
                rng.range_usize(8, 21)
            };
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let b = match kind {
                    0 => b'a' + (rng.range_usize(0, 26) as u8),
                    1 => HEX[rng.range_usize(0, HEX.len())],
                    _ => DNA[rng.range_usize(0, DNA.len())],
                };
                out.push(b);
            }
            (out, false)
        }
        _ => {
            let base_len = rng.range_usize(2, 4);
            let base = distinct_bytes(rng, base_len);
            let copies = rng.range_usize(2, 4);
            let mut out = Vec::with_capacity(base_len * copies);
            for _ in 0..copies {
                out.extend_from_slice(&base);
            }
            rng.shuffle(&mut out);
            (out, false)
        }
    };
    if !is_comp && full.len() <= 10 && is_clean_single_hom(&full) {
        is_comp = true;
    }
    let total_len = full.len();
    if is_comp && total_len >= 3 && rng.chance(0.20) {
        let p_len = rng.range_usize(1, total_len);
        (full[..p_len].to_vec(), total_len, false)
    } else {
        (full, total_len, is_comp)
    }
}

fn subsample_for_training(cands: Vec<AffineLaw>, rng: &mut Rng) -> Vec<AffineLaw> {
    if cands.len() <= 128 {
        return cands;
    }
    let mut hom = Vec::new();
    let mut sk = Vec::new();
    let mut singles = Vec::new();
    for law in cands {
        if law.steps >= 2 {
            if is_skew_law(&law) {
                sk.push(law);
            } else {
                hom.push(law);
            }
        } else {
            singles.push(law);
        }
    }
    rng.shuffle(&mut hom);
    rng.shuffle(&mut sk);
    rng.shuffle(&mut singles);
    hom.truncate(64);
    sk.truncate(32);
    singles.truncate(32);
    let mut out = hom;
    out.extend(sk);
    out.extend(singles);
    out
}

fn run_training_episode(
    net: &PolicyNet,
    rng: &mut Rng,
    perception: &[u8],
    total_len: usize,
    is_compressible: bool,
) -> Vec<StepCache> {
    let is_partial = perception.len() < total_len;
    let mut cur_w = perception.to_vec();
    let mut h = [0.0f32; HID_DIM];
    let mut consec_tau = 0usize;
    let mut prev_was_tau = false;
    let mut steps = Vec::new();
    let mut caches = Vec::new();
    for _ in 0..MAX_STEPS {
        let eq_pairs = equality_pairs(&cur_w);
        let raw_cands = plotkin_candidates(&cur_w, &eq_pairs);
        let has_eq = !eq_pairs.is_empty();
        let has_generalized = raw_cands.iter().any(|l| l.steps >= 2);
        let cands = subsample_for_training(raw_cands, rng);
        let allow_tau = consec_tau < MAX_TAU;
        let allow_stop = true;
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
                        law: law.clone(),
                    });
                    cur_w = next_w;
                    consec_tau = 0;
                    prev_was_tau = false;
                    // Biais de recherche (uniquement durant l'apprentissage !).
                    if law.steps == 1 || is_skew_law(&law) {
                        reward -= 0.55;
                    }
                    if !has_internal_eq(&cur_w) {
                        let ok = verify_abduction(perception, &cur_w, &steps);
                        let n_sng = steps.iter().filter(|s| s.law.steps == 1).count();
                        let n_skw = steps.iter().filter(|s| is_skew_law(&s.law)).count();
                        let raw8 = 8.0 * (perception.len() as f32);
                        let t_bits =
                            trace_codec_payload_bits(perception.len(), &cur_w, &steps) as f32;
                        let tot8 = 8.0 * (cur_w.len() as f32) + t_bits;
                        reward = if !ok || !is_compressible {
                            -0.8
                        } else if n_sng == 0 && n_skw == 0 && tot8 < raw8 {
                            1.2 + 0.3 * (raw8 - tot8) / raw8.max(1.0)
                        } else if tot8 < raw8 && n_skw == 0 {
                            0.3 - 0.35 * (n_sng as f32)
                        } else {
                            -0.8
                        };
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
                reward = -0.05;
            }
            StepAction::Stop => {
                if steps.is_empty() {
                    reward = if is_compressible { -1.0 } else { 1.0 };
                } else {
                    reward = -0.7;
                }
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
    if let Some(last) = caches.last_mut() {
        let last_act = last.actions[last.chosen_idx];
        if !matches!(last_act, StepAction::Stop) && has_internal_eq(&cur_w) {
            last.reward = -0.7;
        }
    }
    caches
}

fn train_agent(rng: &mut Rng) -> PolicyNet {
    let mut net = PolicyNet::init_random(rng);
    let mut adam = AdamState {
        m: PolicyNet::zeros(),
        v: PolicyNet::zeros(),
        step: 0,
    };
    let num_updates = 700usize;
    let batch_size = 16usize;
    let gamma = 0.85f32;
    let vf_coef = 0.5f32;
    let max_grad_norm = 5.0f32;
    for u in 0..num_updates {
        let progress = (u as f32) / (num_updates as f32);
        let lr = 0.02 * (1.0 - 0.75 * progress);
        let entropy_coef = 0.03 * (1.0 - 0.85 * progress);
        let mut grads = PolicyNet::zeros();
        for _ in 0..batch_size {
            let (perception, total_len, is_comp) = synth_perception(rng);
            let caches = run_training_episode(&net, rng, &perception, total_len, is_comp);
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AbductionStatus {
    Conjecture,
    Complete,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AbductionVerdict {
    Explained,
    Irreducible,
    AbortedIncomplete,
}
struct AbductionResult {
    status: AbductionStatus,
    verdict: AbductionVerdict,
    verified: bool,
    residue: Vec<u8>,
    steps: Vec<VerifiedStep>,
    obs_labels: Vec<ObsLabel>,
    lts: Lts,
}

// Inférence pure : AUCUN terme de longueur, AUCUNE vérification codec, AUCUN filtre codé en dur.
// Seule la politique connexioniste choisit Apply / Tau / Stop sur les attributs structurels.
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
        let allow_stop = true;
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
    let (verdict, exposed_residue) = if verified {
        (AbductionVerdict::Explained, cur_w)
    } else if steps.is_empty() {
        (AbductionVerdict::Irreducible, perception.to_vec())
    } else {
        // Ne jamais exposer un résidu intermédiaire non vérifié.
        (AbductionVerdict::AbortedIncomplete, perception.to_vec())
    };
    AbductionResult {
        status,
        verdict,
        verified,
        residue: exposed_residue,
        steps,
        obs_labels,
        lts,
    }
}

// Baseline M0 (réducteur forcé façon T1) : interdit Stop tant qu'il existe une égalité.
// Sert uniquement d'ablation pour montrer ce que donne une réduction sans anti-tautologie.
fn forced_m0(perception: &[u8]) -> AbductionResult {
    let mut cur_w = perception.to_vec();
    let mut steps = Vec::new();
    let mut obs_labels = Vec::new();
    let lts = Lts::new_initial();
    for _ in 0..MAX_STEPS_M0 {
        let eq_pairs = equality_pairs(&cur_w);
        if eq_pairs.is_empty() {
            break;
        }
        let cands = plotkin_candidates(&cur_w, &eq_pairs);
        let best = cands
            .iter()
            .enumerate()
            .max_by_key(|&(_, law)| {
                let is_non_skew = if is_skew_law(law) { 0u8 } else { 1u8 };
                (is_non_skew, law.steps)
            })
            .map(|(idx, _)| idx)
            .unwrap();
        let law = cands[best].clone();
        let feat = extract_features(&cur_w, &eq_pairs, &law);
        let obs = ObsLabel::from_features(&feat);
        let next_w = match apply_law(&cur_w, &law) {
            Some(w) => w,
            None => break,
        };
        steps.push(VerifiedStep {
            pre_len: cur_w.len(),
            law,
        });
        obs_labels.push(obs);
        cur_w = next_w;
    }
    let verified = verify_abduction(perception, &cur_w, &steps);
    let (verdict, exposed) = if verified {
        (AbductionVerdict::Explained, cur_w)
    } else if steps.is_empty() {
        (AbductionVerdict::Irreducible, perception.to_vec())
    } else {
        (AbductionVerdict::AbortedIncomplete, perception.to_vec())
    };
    AbductionResult {
        status: AbductionStatus::Complete,
        verdict,
        verified,
        residue: exposed,
        steps,
        obs_labels,
        lts,
    }
}

// =====================================================================
// Affichage & Suites de mesure T1 + T2
// =====================================================================

fn format_bytes_short(bytes: &[u8], max_chars: usize) -> String {
    let raw = if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        let mut s = String::with_capacity(bytes.len());
        for &b in bytes {
            s.push(b as char);
        }
        s
    } else {
        let take = bytes.len().min(max_chars / 2);
        let parts: Vec<String> = bytes.iter().take(take).map(|b| format!("{b:02x}")).collect();
        let mut s = parts.join("");
        if bytes.len() > take {
            s.push_str("..");
        }
        return s;
    };
    if raw.len() > max_chars {
        let mut s = raw[..max_chars.saturating_sub(2)].to_string();
        s.push_str("..");
        s
    } else {
        raw
    }
}

fn format_trace(res: &AbductionResult) -> String {
    if res.verdict == AbductionVerdict::Irreducible {
        return "∅ (irréductible)".to_string();
    }
    if res.verdict == AbductionVerdict::AbortedIncomplete {
        return format!("ABORT ({} pas tentés, non vérifié)", res.steps.len());
    }
    res.obs_labels
        .iter()
        .zip(res.steps.iter())
        .map(|(obs, st)| {
            format!(
                "{}(u={},v={},s={},gap1={},ovl={},gap={},post_eq={})",
                obs.dir_name(),
                st.law.u,
                st.law.v,
                st.law.steps,
                obs.unit_gap as u8,
                obs.overlap as u8,
                obs.has_gap as u8,
                obs.post_eq_nonempty as u8
            )
        })
        .collect::<Vec<_>>()
        .join(" -> ")
}

fn print_result(label: &str, input: &[u8], res: &AbductionResult) {
    let aud = if res.verified {
        let a = audit_trace(input, &res.residue, &res.steps);
        format!(
            " | {:>3}+{:>3}={:>3}/{:>3}b (pal={:>5.1}, sng={}/{})",
            a.i_bits,
            a.t_bits,
            a.total_payload_bits,
            a.raw8_bits,
            a.pal_ideal_bits,
            a.single_steps,
            a.num_steps
        )
    } else {
        format!(
            " | irr={:>3}b (pal={:>5.1})",
            8 * input.len(),
            palette_ideal_bits(input)
        )
    };
    println!(
        "  {label:<18} | x={:<14} | {:<10} | {:<17} | H={:<10}{aud} | {}",
        format_bytes_short(input, 14),
        format!("{:?}", res.status),
        format!("{:?}", res.verdict),
        format_bytes_short(&res.residue, 10),
        format_trace(res)
    );
}

#[derive(Default)]
struct SuiteStats {
    total: usize,
    explained: usize,
    irreducible: usize,
    aborted: usize,
    rt_failures: usize,
    pseudo_explained: usize, // Explained avec payload_bits >= 8*|x|
    pal_expanding: usize,    // Explained avec payload_bits > pal_ideal
    total_raw8: usize,
    total_payload: usize,
    total_t_bits: usize,
    total_t_single_bits: usize,
    total_steps: usize,
    total_removed_bytes: usize,
    single_steps: usize,
    single_bytes: usize,
    skew_steps: usize,
    skew_2pt_steps: usize,
    expanding_steps: usize,
    sum_ratio_explained: f64,
    max_ratio_explained: f64,
}
impl SuiteStats {
    fn record(&mut self, input: &[u8], res: &AbductionResult) {
        self.total += 1;
        match res.verdict {
            AbductionVerdict::Irreducible => {
                self.irreducible += 1;
            }
            AbductionVerdict::AbortedIncomplete => {
                self.aborted += 1;
            }
            AbductionVerdict::Explained => {
                self.explained += 1;
                let a = audit_trace(input, &res.residue, &res.steps);
                if !a.round_trip_ok {
                    self.rt_failures += 1;
                }
                if a.total_payload_bits >= a.raw8_bits {
                    self.pseudo_explained += 1;
                }
                if (a.total_payload_bits as f64) > a.pal_ideal_bits + 1e-9 {
                    self.pal_expanding += 1;
                }
                let ratio = (a.total_payload_bits as f64) / (a.raw8_bits.max(1) as f64);
                self.sum_ratio_explained += ratio;
                if ratio > self.max_ratio_explained {
                    self.max_ratio_explained = ratio;
                }
                self.total_raw8 += a.raw8_bits;
                self.total_payload += a.total_payload_bits;
                self.total_t_bits += a.t_bits;
                self.total_t_single_bits += a.t_single_bits;
                self.total_steps += a.num_steps;
                self.total_removed_bytes += a.removed_bytes;
                self.single_steps += a.single_steps;
                self.single_bytes += a.single_bytes;
                self.skew_steps += a.skew_steps;
                self.skew_2pt_steps += a.skew_2pt_steps;
                self.expanding_steps += a.expanding_steps;
            }
        }
    }
    fn print_summary(&self, name: &str) {
        let pct = |a: usize, b: usize| -> f64 {
            if b == 0 {
                0.0
            } else {
                100.0 * (a as f64) / (b as f64)
            }
        };
        let avg_ratio = if self.explained == 0 {
            0.0
        } else {
            self.sum_ratio_explained / (self.explained as f64)
        };
        let plotkin_sav = if self.total_t_single_bits == 0 {
            0.0
        } else {
            100.0 * (1.0 - (self.total_t_bits as f64) / (self.total_t_single_bits as f64))
        };
        println!(
            "  {name:<16} | n={:>3} | expl={:>3} ({:>5.1}%) | irr={:>3} ({:>5.1}%) | abort={:>2} | raw8_exp={:>3} | pal_exp={:>3} | sng_step={:>5.1}% | sng_b={:>5.1}% | skw={:>5.1}% (2pt={}) | exp_step={:>5.1}% | avg_r={:.3} max_r={:.3} | T_sav={:>+6.1}% | rt_err={}",
            self.total,
            self.explained,
            pct(self.explained, self.total),
            self.irreducible,
            pct(self.irreducible, self.total),
            self.aborted,
            self.pseudo_explained,
            self.pal_expanding,
            pct(self.single_steps, self.total_steps),
            pct(self.single_bytes, self.total_removed_bytes),
            pct(self.skew_steps, self.total_steps),
            self.skew_2pt_steps,
            pct(self.expanding_steps, self.total_steps),
            avg_ratio,
            self.max_ratio_explained,
            plotkin_sav,
            self.rt_failures
        );
    }
}

fn gen_incompressible_suite(rng: &mut Rng) -> (Vec<(&'static str, Vec<u8>)>, usize) {
    const HEX: &[u8] = b"0123456789abcdef";
    const DNA: &[u8] = b"ACGT";
    let mut items = Vec::new();
    let mut accidental_hom_in_shuf = 0usize;

    for _ in 0..30 {
        let ln = rng.range_usize(4, 17);
        items.push(("distinct", distinct_bytes(rng, ln)));
    }
    for _ in 0..30 {
        let ln = rng.range_usize(4, 17);
        let mut w = distinct_bytes(rng, ln);
        let src = rng.range_usize(0, ln - 1);
        let dst = rng.range_usize(src + 1, ln);
        w[dst] = w[src];
        items.push(("trap_1col", w));
    }
    for _ in 0..30 {
        let ln = rng.range_usize(6, 17);
        let mut w = distinct_bytes(rng, ln);
        for _ in 0..16 {
            let mut idxs: Vec<usize> = Vec::with_capacity(4);
            while idxs.len() < 4 {
                let p = rng.range_usize(0, ln);
                if !idxs.contains(&p) {
                    idxs.push(p);
                }
            }
            let (mut i1, mut j1) = (idxs[0], idxs[1]);
            let (mut i2, mut j2) = (idxs[2], idxs[3]);
            if i1 > j1 {
                std::mem::swap(&mut i1, &mut j1);
            }
            if i2 > j2 {
                std::mem::swap(&mut i2, &mut j2);
            }
            let u = i2 as isize - i1 as isize;
            let v = j2 as isize - j1 as isize;
            if u != 0 && v != 0 && u != v && u != -v {
                w[j1] = w[i1];
                w[j2] = w[i2];
                break;
            }
        }
        items.push(("trap_2col_skew", w));
    }
    for &ln in &[16usize, 32, 48, 64, 96] {
        for _ in 0..6 {
            let w: Vec<u8> = (0..ln).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
            items.push(("rand256", w));
        }
    }
    for &ln in &[24usize, 32, 48] {
        for _ in 0..10 {
            let w: Vec<u8> = (0..ln)
                .map(|_| b'a' + (rng.range_usize(0, 26) as u8))
                .collect();
            items.push(("rand_az", w));
        }
    }
    for &ln in &[20usize, 24] {
        for _ in 0..15 {
            let w: Vec<u8> = (0..ln).map(|_| HEX[rng.range_usize(0, HEX.len())]).collect();
            items.push(("rand_hex", w));
        }
    }
    for &ln in &[16usize, 24] {
        for _ in 0..10 {
            let w: Vec<u8> = (0..ln).map(|_| DNA[rng.range_usize(0, DNA.len())]).collect();
            items.push(("rand_dna", w));
        }
    }
    for _ in 0..20 {
        let w: Vec<u8> = (0..16).map(|_| b'0' + (rng.range_usize(0, 2) as u8)).collect();
        items.push(("rand_bin16", w));
    }
    for _ in 0..30 {
        let base_len = rng.range_usize(2, 4);
        let base = distinct_bytes(rng, base_len);
        let copies = rng.range_usize(2, 4);
        let mut w = Vec::with_capacity(base_len * copies);
        for _ in 0..copies {
            w.extend_from_slice(&base);
        }
        rng.shuffle(&mut w);
        if is_clean_single_hom(&w) {
            // Honnêteté expérimentale : un shuffle peut créer par hasard un vrai palindrome/repeat.
            accidental_hom_in_shuf += 1;
        } else {
            items.push(("shuf_struct", w));
        }
    }
    (items, accidental_hom_in_shuf)
}

fn check_renaming_invariance(net: &PolicyNet, a: &[u8], b: &[u8], eps: f32) -> bool {
    let ra = abduce(net, a, a.len());
    let rb = abduce(net, b, b.len());
    ra.verdict == rb.verdict && weak_eps_bisimilar(&ra.lts, &rb.lts, eps)
}

fn main() -> ExitCode {
    let mut rng = Rng::new(0x5048_4953_4841_5250);
    let net = train_agent(&mut rng);
    let eps = 1e-4f32;

    println!("=== Phisharp T1+T2 : Anti-tautologie, compression réelle (|I|+|T| vs |x|) & mémorisation de T ===");
    println!("[Garantie structurelle] abduce(), verify_abduction(), extract_features(), build_context(), PolicyNet :");
    println!("  - Aucun terme de longueur / bit / MDL / compression.");
    println!("  - allow_stop = true partout ; lois single et skew conservées dans plotkin_candidates().");

    // --- 1. Régression T1 complète ---
    println!("\n--- 1. Régression T1 (Quotient par renommage & bisimulation ε) ---");
    let r_abab = abduce(&net, b"abab", 4);
    let r_cdcd = abduce(&net, b"cdcd", 4);
    let r_abba = abduce(&net, b"abba", 4);
    let r_cddc = abduce(&net, b"cddc", 4);
    let r_aaaa = abduce(&net, b"aaaa", 4);
    let r_zzzz = abduce(&net, b"zzzz", 4);
    let r_abcabc = abduce(&net, b"abcabc", 6);
    let r_xyzxyz = abduce(&net, b"xyzxyz", 6);
    let r_aabb = abduce(&net, b"aabb", 4);
    let r_mmnn = abduce(&net, b"mmnn", 4);
    let r_aabbaa = abduce(&net, b"aabbaa", 6);
    let r_abccba = abduce(&net, b"abccba", 6);
    let r_pqqp = abduce(&net, b"pqqp", 4);
    let r_abcd = abduce(&net, b"abcd", 4);

    print_result("abab", b"abab", &r_abab);
    print_result("cdcd", b"cdcd", &r_cdcd);
    print_result("abba", b"abba", &r_abba);
    print_result("cddc", b"cddc", &r_cddc);
    print_result("aaaa", b"aaaa", &r_aaaa);
    print_result("zzzz", b"zzzz", &r_zzzz);
    print_result("abcabc", b"abcabc", &r_abcabc);
    print_result("xyzxyz", b"xyzxyz", &r_xyzxyz);
    print_result("aabb", b"aabb", &r_aabb);
    print_result("mmnn", b"mmnn", &r_mmnn);
    print_result("aabbaa", b"aabbaa", &r_aabbaa);
    print_result("abccba", b"abccba", &r_abccba);
    print_result("pqqp", b"pqqp", &r_pqqp);
    print_result("abcd", b"abcd", &r_abcd);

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
    let cdcd_tau = inject_taus(&r_cdcd.lts, 2, 1);
    let abba_tau = inject_taus(&r_abba.lts, 1, 2);
    let tau_eq = weak_eps_bisimilar(&r_abab.lts, &cdcd_tau, eps);
    let tau_sep = !weak_eps_bisimilar(&r_abab.lts, &abba_tau, eps);
    let cdcd_near = perturb_obs(&r_cdcd.lts, 5e-4);
    let cdcd_far = perturb_obs(&r_cdcd.lts, 5e-2);
    let metric_accept = weak_eps_bisimilar(&r_abab.lts, &cdcd_near, 1e-3);
    let metric_reject = !weak_eps_bisimilar(&r_abab.lts, &cdcd_far, 1e-3);
    let eq_abc_xyz = weak_eps_bisimilar(&r_abcabc.lts, &r_xyzxyz.lts, eps);
    let eq_aabb_mmnn = weak_eps_bisimilar(&r_aabb.lts, &r_mmnn.lts, eps);
    let aabbaa_ok = r_aabbaa.verified && r_aabbaa.residue == b"ab";
    let abcd_refused = r_abcd.verdict == AbductionVerdict::Irreducible && r_abcd.residue == b"abcd";
    let rename_trap_ok = check_renaming_invariance(&net, b"abca", b"xyzk", eps);

    let t1_go = eq_abab_cdcd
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
        && abcd_refused
        && rename_trap_ok;

    match measure_min_eps(&r_abccba.lts, &r_pqqp.lts) {
        Some(min_e) => println!("  abccba ~ pqqp (ε minimal = {min_e:.6}) | abca ~ xyzk (invariance piège) = {rename_trap_ok}"),
        None => println!("  abccba ~ pqqp (étiquettes distinctes) | abca ~ xyzk = {rename_trap_ok}"),
    }
    println!("  T1 régression : {}", if t1_go { "PASS" } else { "FAIL" });

    // --- 2. Suite structurée compressible (in-dist + OOD + compositions) ---
    println!("\n--- 2. Suite structurée compressible (25 cas, dont OOD len=10..20) ---");
    let structured: Vec<(&str, &[u8], &[u8])> = vec![
        ("abab", b"abab", b"ab"),
        ("abba", b"abba", b"ab"),
        ("aaaa", b"aaaa", b"a"),
        ("aabb", b"aabb", b"ab"),
        ("abcabc", b"abcabc", b"abc"),
        ("abccba", b"abccba", b"abc"),
        ("abcba", b"abcba", b"abc"),
        ("ababab", b"ababab", b"ab"),
        ("aaabbb", b"aaabbb", b"ab"),
        ("aabbaa", b"aabbaa", b"ab"),
        ("aabbcc", b"aabbcc", b"abc"),
        ("abcdabcd", b"abcdabcd", b"abcd"),
        ("abcddcba", b"abcddcba", b"abcd"),
        ("abcdedcba", b"abcdedcba", b"abcde"),
        ("abcdeabcde", b"abcdeabcde", b"abcde"),
        ("abcdeedcba", b"abcdeedcba", b"abcde"),
        ("aaaaaaaaaa", b"aaaaaaaaaa", b"a"),
        ("ababababab", b"ababababab", b"ab"),
        ("abcabcabc", b"abcabcabc", b"abc"),
        ("abcdefabcdef", b"abcdefabcdef", b"abcdef"),
        ("abcdeffedcba", b"abcdeffedcba", b"abcdef"),
        ("aabbccddeeff", b"aabbccddeeff", b"abcdef"),
        ("01234567890123456789", b"01234567890123456789", b"0123456789"),
        ("aabbaabb", b"aabbaabb", b"ab"),
        ("ababbaba", b"ababbaba", b"ab"),
    ];
    let mut struct_stats = SuiteStats::default();
    let mut struct_exact_h = 0usize;
    for &(name, inp, exp_h) in &structured {
        let res = abduce(&net, inp, inp.len());
        struct_stats.record(inp, &res);
        if res.verified && res.residue == exp_h {
            struct_exact_h += 1;
        }
        print_result(name, inp, &res);
    }

    // --- 3. Cas pièges et incompressibles explicites (T2 anti-tautologie) ---
    println!("\n--- 3. Cas explicites incompressibles / pièges / non-affines ---");
    let explicit_incomp: Vec<(&str, &[u8])> = vec![
        ("distinct_4", b"abcd"),
        ("distinct_10", b"abcdefghij"),
        ("trap_1col_4", b"abca"),
        ("trap_1col_8", b"abcdefga"),
        ("trap_1col_12", b"aBCDEFGHIJKa"),
        ("trap_2col_skew_a", b"abcdefghaijb"),
        ("trap_2col_skew_b", b"ab012345cd6ae"),
        ("semi_struct_noise", b"abxcdyefg"),
        ("non_affine_zimin", b"abacabadabacaba"), // honnêtement hors de la classe affine à 1 passe !
    ];
    for &(name, inp) in &explicit_incomp {
        let res = abduce(&net, inp, inp.len());
        print_result(name, inp, &res);
    }

    // --- 4. Benchmark incompressible à grande échelle (seed indépendante de l'entraînement) ---
    let mut eval_rng = Rng::new(0xDEAD_BEEF_CAFE_2027);
    let (incomp_items, accidental_hom) = gen_incompressible_suite(&mut eval_rng);
    let mut net_incomp = SuiteStats::default();
    let mut m0_incomp = SuiteStats::default();
    let mut m0_struct = SuiteStats::default();
    for &(_, inp, _) in &structured {
        let r0 = forced_m0(inp);
        m0_struct.record(inp, &r0);
    }
    let mut fam_names: Vec<&'static str> = Vec::new();
    for &(fam, _) in &incomp_items {
        if !fam_names.contains(&fam) {
            fam_names.push(fam);
        }
    }
    println!("\n--- 4. Ablation T2 : Phisharp (PolicyNet) vs M0 (réducteur forcé façon T1) ---");
    println!(
        "  (shuf_struct : {accidental_hom} shuffle(s) aléatoire(s) ont formé par hasard une vraie loi homogène et ont été exclus du jeu incompressible.)"
    );
    struct_stats.print_summary("Net/struct");
    m0_struct.print_summary("M0/struct");
    for &fam in &fam_names {
        let mut s_net = SuiteStats::default();
        let mut s_m0 = SuiteStats::default();
        for &(f, ref w) in &incomp_items {
            if f == fam {
                let rn = abduce(&net, w, w.len());
                let r0 = forced_m0(w);
                s_net.record(w, &rn);
                s_m0.record(w, &r0);
                net_incomp.record(w, &rn);
                m0_incomp.record(w, &r0);
            }
        }
        s_net.print_summary(&format!("Net/{fam}"));
        s_m0.print_summary(&format!("M0/{fam}"));
    }
    net_incomp.print_summary("Net/ALL_INCOMP");
    m0_incomp.print_summary("M0/ALL_INCOMP");

    // --- 5. Perception continue (conjectures) ---
    println!("\n--- 5. Perception continue (conjectures) ---");
    for stream in [b"abab".as_slice(), b"abba".as_slice()] {
        let total = stream.len();
        for t in 1..=total {
            let prefix = &stream[..t];
            let res = abduce(&net, prefix, total);
            print_result(&format!("t={t}/{total}"), prefix, &res);
        }
    }

    // --- 6. Verdict Go/No-go T2 ---
    let false_expl_rate = (net_incomp.explained as f64) / (net_incomp.total.max(1) as f64);
    let irr_recall = (net_incomp.irreducible as f64) / (net_incomp.total.max(1) as f64);
    let abort_rate = (net_incomp.aborted as f64) / (net_incomp.total.max(1) as f64);

    let codec_ok = struct_stats.rt_failures == 0
        && net_incomp.rt_failures == 0
        && m0_struct.rt_failures == 0
        && m0_incomp.rt_failures == 0;
    let struct_ok = struct_exact_h >= 23
        && struct_stats.pseudo_explained == 0
        && struct_stats.skew_steps == 0
        && struct_stats.expanding_steps == 0;
    let anti_taut_ok = false_expl_rate <= 0.02
        && net_incomp.pseudo_explained == 0
        && irr_recall >= 0.95
        && abort_rate <= 0.05;
    let ablation_proves_difficulty = m0_incomp.pseudo_explained > 0 && m0_incomp.single_steps > 0;

    let t2_go = t1_go && codec_ok && struct_ok && anti_taut_ok && ablation_proves_difficulty;

    println!("\n--- Contrôles Go/No-go T2 ---");
    println!("  Codec round-trip 100% vérifié (Net + M0)       : {codec_ok}");
    println!(
        "  Structurés exacts H (≥23/25)                   : {struct_exact_h}/25 (pseudo_expl={}, skew={}, exp_step={})",
        struct_stats.pseudo_explained, struct_stats.skew_steps, struct_stats.expanding_steps
    );
    println!(
        "  Faux expliqués sur incompressibles (≤2%)       : {}/{} ({:.2}%)",
        net_incomp.explained,
        net_incomp.total,
        100.0 * false_expl_rate
    );
    println!(
        "  Expliqués non-compressants |I|+|T|≥|x| (==0)   : {}",
        net_incomp.pseudo_explained
    );
    println!(
        "  Rappel irréductible (≥95%)                     : {}/{} ({:.2}%)",
        net_incomp.irreducible,
        net_incomp.total,
        100.0 * irr_recall
    );
    println!(
        "  Aborts incomplets (≤5%)                        : {}/{} ({:.2}%)",
        net_incomp.aborted,
        net_incomp.total,
        100.0 * abort_rate
    );
    println!(
        "  Ablation M0 (prouve la non-trivialité de T2)   : pseudo_expl={}/{}, sng_steps={}/{}",
        m0_incomp.pseudo_explained, m0_incomp.total, m0_incomp.single_steps, m0_incomp.total_steps
    );
    println!(
        "\n=== RÉSULTAT : {} ===",
        if t2_go { "GO" } else { "NO-GO" }
    );
    if t2_go {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}