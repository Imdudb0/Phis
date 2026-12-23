use crate::config::A;
use crate::mat::Real;
use crate::rng::Rng;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Periodic,
    Automaton,
    Counter,
    Hierarchical,
    Break,
    Noise,
    Hard,
}
#[derive(Clone, Copy, Debug)]
pub struct Curriculum {
    pub len_min: usize,
    pub len_max: usize,
    pub p_max: usize,
    pub allow_breaks: bool,
}
impl Curriculum {
    pub fn phase(phase: usize) -> Self {
        match phase {
            1 => Self { len_min: 3, len_max: 32, p_max: 4, allow_breaks: false },
            2 => Self { len_min: 3, len_max: 128, p_max: 16, allow_breaks: true },
            _ => Self { len_min: 0, len_max: 512, p_max: 48, allow_breaks: true },
        }
    }
    pub fn for_step(step: usize, total: usize) -> (Self, usize, f64) {
        let ratio = step as f64 / total.max(1) as f64;
        if ratio < 0.35 {
            let p = ratio / 0.35;
            (Self::phase(1), 1, 0.30 * (1.0 - p) + 0.05 * p)
        } else if ratio < 0.70 {
            let p = (ratio - 0.35) / 0.35;
            (Self::phase(2), 2, 0.05 * (1.0 - p))
        } else {
            (Self::phase(3), 3, 0.0)
        }
    }
}
pub fn permute_sa(seq: &mut [u8], rng: &mut Rng) {
    let pi = rng.permutation(A);
    for x in seq {
        *x = pi[usize::from(*x)] as u8;
    }
}
pub fn same_gram(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut map_ab = [None::<u8>; A];
    let mut map_ba = [None::<u8>; A];
    for (&x, &y) in a.iter().zip(b) {
        let (ix, iy) = (usize::from(x), usize::from(y));
        match (map_ab[ix], map_ba[iy]) {
            (None, None) => {
                map_ab[ix] = Some(y);
                map_ba[iy] = Some(x);
            }
            (Some(mx), Some(my)) if mx == y && my == x => {}
            _ => return false,
        }
    }
    true
}
pub fn sample_family(rng: &mut Rng, allow_breaks: bool) -> Family {
    let u = rng.uniform();
    if !allow_breaks {
        if u < 0.30 {
            Family::Periodic
        } else if u < 0.50 {
            Family::Automaton
        } else if u < 0.65 {
            Family::Counter
        } else if u < 0.75 {
            Family::Hierarchical
        } else if u < 0.90 {
            Family::Noise
        } else {
            Family::Hard
        }
    } else if u < 0.20 {
        Family::Periodic
    } else if u < 0.35 {
        Family::Automaton
    } else if u < 0.50 {
        Family::Counter
    } else if u < 0.60 {
        Family::Hierarchical
    } else if u < 0.75 {
        Family::Break
    } else if u < 0.90 {
        Family::Noise
    } else {
        Family::Hard
    }
}
pub fn sample(family: Family, len: usize, p_max: usize, rng: &mut Rng) -> Vec<u8> {
    let mut seq = sample_raw(family, len, p_max, rng);
    permute_sa(&mut seq, rng);
    seq
}
pub fn sample_raw(family: Family, len: usize, p_max: usize, rng: &mut Rng) -> Vec<u8> {
    match family {
        Family::Periodic => periodic(len, p_max, rng),
        Family::Automaton => automaton(len, p_max, rng),
        Family::Counter => counter(len, rng),
        Family::Hierarchical => hierarchical(len, rng),
        Family::Break => with_breaks(len, p_max, rng),
        Family::Noise => noise(len, rng),
        Family::Hard => hard_single(len, p_max, rng),
    }
 }
pub fn sample_batch(batch_size: usize, cur: Curriculum, rng: &mut Rng) -> Vec<Vec<u8>> {
    assert!(batch_size >= 2, "batch >= 2 requis pour L_anti");
    let mut out = Vec::with_capacity(batch_size);
    while out.len() < batch_size {
        let len = if rng.chance(0.03) {
            rng.between(0, 3)
        } else {
            rng.between(cur.len_min, cur.len_max)
        };
        let pair_left = batch_size - out.len();
        if pair_left >= 2 && len >= 2 && rng.chance(0.15) {
            let (mut a, mut b) = hard_pair(len, cur.p_max, rng);
            permute_sa(&mut a, rng);
            permute_sa(&mut b, rng);
            out.push(a);
            out.push(b);
            continue;
        }
        let f1 = sample_family(rng, cur.allow_breaks);
        let s1 = sample(f1, len, cur.p_max, rng);
        out.push(s1.clone());
        if out.len() < batch_size {
            let mut s2 = sample(sample_family(rng, cur.allow_breaks), len, cur.p_max, rng);
            if len >= 2 && same_gram(&s1, &s2) {
                for _ in 0..8 {
                    s2 = sample(sample_family(rng, cur.allow_breaks), len, cur.p_max, rng);
                    if !same_gram(&s1, &s2) {
                        break;
                    }
                }
            }
            out.push(s2);
        }
    }
    out
}
pub fn periodic(len: usize, p_max: usize, rng: &mut Rng) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    let p = rng.between(1, p_max.max(1).min(len));
    let alpha = rng.between(1, p.min(A));
    let motif: Vec<u8> = (0..p).map(|_| rng.below(alpha) as u8).collect();
    (0..len).map(|i| motif[i % p]).collect()
}
pub fn periodic_exact(len: usize, period: usize, rng: &mut Rng) -> Vec<u8> {
    let p = period.max(1);
    let alpha = rng.between(1, p.min(A));
    let mut motif: Vec<u8> = (0..p).map(|i| (i % alpha) as u8).collect();
    for i in (1..p).rev() {
        motif.swap(i, rng.below(i + 1));
    }
    let mut seq: Vec<u8> = (0..len).map(|i| motif[i % p]).collect();
    permute_sa(&mut seq, rng);
    seq
}
fn automaton(len: usize, p_max: usize, rng: &mut Rng) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    match rng.below(4) {
        0 => {
            let q = rng.between(2, p_max.max(2).min(A));
            let alpha = rng.between(2, q.min(16));
            let next: Vec<usize> = (0..q).map(|s| (s + 1) % q).collect();
            let emit: Vec<u8> = (0..q).map(|_| rng.below(alpha) as u8).collect();
            let mut state = rng.below(q);
            (0..len)
                .map(|_| {
                    let y = emit[state];
                    state = next[state];
                    y
                })
                .collect()
        }
        1 => {
            let p1 = rng.between(1, p_max.max(2).min(8));
            let p2 = rng.between(1, p_max.max(2).min(8));
            let u: Vec<u8> = (0..p1).map(|_| rng.below(8) as u8).collect();
            let v: Vec<u8> = (0..p2).map(|_| rng.below(8) as u8).collect();
            (0..len).map(|i| if i % 2 == 0 { u[(i / 2) % p1] } else { v[(i / 2) % p2] }).collect()
        }
        2 => {
            let half = rng.between(1, (p_max / 2).max(2).min(8));
            let mut block: Vec<u8> = (0..half).map(|_| rng.below(6) as u8).collect();
            let rev: Vec<u8> = block.iter().rev().copied().collect();
            block.extend(rev);
            (0..len).map(|i| block[i % block.len()]).collect()
        }
        _ => {
            let k1 = rng.between(1, 3);
            let k2 = rng.between(1, 3);
            let mut block = vec![0u8; k1];
            block.extend(std::iter::repeat_n(1u8, k2));
            if rng.chance(0.5) {
                block.push(2u8);
            }
            (0..len).map(|i| block[i % block.len()]).collect()
        }
    }
}
pub fn counter_pattern(len: usize, start: usize, step: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut run = start.max(1);
    while out.len() < len {
        out.push(0);
        for _ in 0..run {
            if out.len() >= len {
                break;
            }
            out.push(1);
        }
        run += step.max(1);
    }
    out
}
pub fn dyck_pattern(len: usize, max_depth: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut depth = 0usize;
    let cap = max_depth.max(2);
    while out.len() < len {
        let open = if depth == 0 {
            true
        } else if depth >= cap {
            false
        } else {
            rng.chance(0.5)
        };
        if open {
            out.push(0);
            depth += 1;
        } else {
            out.push(1);
            depth -= 1;
        }
    }
    out
}
fn counter(len: usize, rng: &mut Rng) -> Vec<u8> {
    match rng.below(3) {
        0 => counter_pattern(len, rng.between(1, 2), rng.between(1, 2)),
        1 => {
            let k = rng.between(1, 6);
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                out.extend(std::iter::repeat_n(0u8, k));
                out.extend(std::iter::repeat_n(1u8, k));
            }
            out.truncate(len);
            out
        }
        _ => dyck_pattern(len, 4, rng),
    }
}
pub fn morphism(len: usize, rules: &[&[u8]]) -> Vec<u8> {
    let mut cur = vec![0u8];
    while cur.len() < len {
        let mut next = Vec::with_capacity(cur.len() * 2);
        for &s in &cur {
            next.extend_from_slice(rules[usize::from(s) % rules.len()]);
            if next.len() >= len {
                break;
            }
        }
        if next.len() <= cur.len() {
            break;
        }
        cur = next;
    }
    cur.truncate(len);
    cur
}
fn hierarchical(len: usize, rng: &mut Rng) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    match rng.below(4) {
        0 => morphism(len, &[&[0, 1], &[0]]),
        1 => morphism(len, &[&[0, 1], &[1, 0]]),
        2 => loop {
            let r0 = [rng.below(2) as u8, rng.below(2) as u8];
            let r1 = [1 - r0[0], rng.below(2) as u8];
            let s = morphism(len, &[&r0, &r1]);
            if len < 4 || s.windows(2).any(|w| w[0] != w[1]) {
                break s;
            }
        },
        _ => {
            let width = rng.between(2, 8.min(len.max(2)));
            let alpha = rng.between(2, 4);
            let sep = alpha as u8;
            let (mut out, mut r) = (Vec::with_capacity(len), 0usize);
            while out.len() < len {
                for c in 0..width {
                    if out.len() >= len {
                        break;
                    }
                    out.push(((r + c) % alpha) as u8);
                }
                if out.len() < len {
                    out.push(sep);
                }
                r += 1;
            }
            out
        }
    }
}
fn with_breaks(len: usize, p_max: usize, rng: &mut Rng) -> Vec<u8> {
    if len < 2 {
        return periodic(len, p_max, rng);
    }
    let n_segs = rng.between(2, 4.min(len));
    let mut cuts = vec![0usize];
    for _ in 1..n_segs {
        cuts.push(rng.between(1, len - 1));
    }
    cuts.push(len);
    cuts.sort_unstable();
    cuts.dedup();
    let pool = [Family::Periodic, Family::Automaton, Family::Counter, Family::Hierarchical];
    let mut out: Vec<u8> = Vec::with_capacity(len);
    let mut used: Vec<u8> = Vec::new();
    let mut seen = [false; A];
    for win in cuts.windows(2) {
        let seg_len = win[1] - win[0];
        let fam = pool[rng.below(pool.len())];
        // Indices bruts : la permutation S_A n'est appliquée qu'une fois, à la fin.
        let mut seg = sample_raw(fam, seg_len, p_max, rng);
        if !used.is_empty() {
            if rng.chance(0.5) {
                let base = used.len();
                for x in &mut seg {
                    *x = ((base + usize::from(*x)).min(A - 1)) as u8;
                }
            } else {
                for x in &mut seg {
                    *x = used[usize::from(*x) % used.len()];
                }
            }
        }
        for &x in &seg {
            if !seen[usize::from(x)] {
                seen[usize::from(x)] = true;
                used.push(x);
            }
        }
        out.extend(seg);
    }
    out.truncate(len);
    out
}
pub fn noise_iid(len: usize, support: usize, p_max: f64, rng: &mut Rng) -> Vec<u8> {
    let k = support.clamp(2, A);
    let uniform = p_max <= 1.0 / k as f64 + 1e-9;
    let mut seq: Vec<u8> = (0..len)
        .map(|_| {
            if uniform {
                rng.below(k) as u8
            } else if rng.uniform() < p_max {
                0
            } else {
                rng.between(1, k - 1) as u8
            }
        })
        .collect();
    permute_sa(&mut seq, rng);
    seq
}
pub fn noise_markov(len: usize, support: usize, rng: &mut Rng) -> Vec<u8> {
    let k = support.clamp(3, 16.min(A));
    let mut cdf = vec![0.0f64; k * k];
    for row in 0..k {
        let weights: Vec<f64> = (0..k).map(|_| 0.8 + 0.2 * rng.uniform()).collect();
        let sum: f64 = weights.iter().sum();
        let mut acc = 0.0;
        for col in 0..k {
            acc += weights[col] / sum;
            cdf[row * k + col] = acc;
        }
        cdf[row * k + k - 1] = 1.0;
    }
    let mut state = rng.below(k);
    let mut seq = Vec::with_capacity(len);
    for _ in 0..len {
        let u = rng.uniform();
        state = cdf[state * k..(state + 1) * k]
            .iter()
            .position(|&c| u <= c)
            .unwrap_or(k - 1);
        seq.push(state as u8);
    }
    permute_sa(&mut seq, rng);
    seq
}
fn noise(len: usize, rng: &mut Rng) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    match rng.below(4) {
        0 => {
            let k = rng.between(2, A);
            noise_iid(len, k, 0.0, rng)
        }
        1 => {
            let k = rng.between(2, 16.min(A));
            let bias = 0.55 + 0.40 * rng.uniform();
            noise_iid(len, k, bias, rng)
        }
        2 => noise_markov(len, rng.between(3, 12), rng),
        _ => {
            let mut s = noise_iid(len, rng.between(2, 8), 0.0, rng);
            if len >= 4 {
                let off = rng.below(len - 2);
                s[off + 1] = s[off];
            }
            s
        }
    }
}
pub fn periodic_mixed(len: usize, p_max: usize, rng: &mut Rng) -> Vec<u8> {
    let p = rng.between(2, p_max.clamp(2, len.max(2)));
    let alpha = rng.between(2, p.min(A));
    let mut motif: Vec<u8> = (0..p).map(|i| (i % alpha) as u8).collect();
    for i in (1..p).rev() {
        motif.swap(i, rng.below(i + 1));
    }
    (0..len).map(|i| motif[i % p]).collect()
}

pub fn hard_pair(len: usize, p_max: usize, rng: &mut Rng) -> (Vec<u8>, Vec<u8>) {
    if len <= 1 {
        return (vec![0; len], vec![0; len]);
    }
    if rng.chance(0.1) {
        let mut a = vec![0u8; len];
        a[len - 1] = 1;
        (a, vec![0u8; len])
    } else {
        let base = periodic_mixed(len, p_max, rng);
        let mut defect = base.clone();
        let pos = rng.below(len);
        defect[pos] = defect[pos].wrapping_add(1);
        (base, defect)
    }
}
fn hard_single(len: usize, p_max: usize, rng: &mut Rng) -> Vec<u8> {
    match rng.below(4) {
        0 => {
            let (a, _) = hard_pair(len, p_max, rng);
            a
        }
        1 => (0..len).map(|i| (i % A) as u8).collect(),
        2 => {
            let mut s = periodic(len, p_max.max(2), rng);
            let start = len * 4 / 5;
            for x in &mut s[start..] {
                *x = rng.below(8) as u8;
            }
            s
        }
        _ => periodic(len, p_max.max(2), rng),
    }
}
pub fn sample_ood(idx: usize, len: usize, rng: &mut Rng) -> (Family, Vec<u8>) {
    let mut seq = match idx % 5 {
        0 => {
            let hi = 64.min(len / 2);
            let p = if hi >= 49 { rng.between(49, hi) } else { rng.between(2, hi.max(2)) };
            return (Family::Periodic, periodic_exact(len, p, rng));
        }
        1 => morphism(len, &[&[0, 1], &[0, 2], &[0]]),
        2 => morphism(len, &[&[0, 1], &[0, 0]]),
        3 => counter_pattern(len, 3, 2),
        _ => {
            let k = if rng.chance(0.5) { 7 } else { 127 };
            let bias = if rng.chance(0.5) { 0.63 } else { 0.82 };
            return (Family::Noise, noise_iid(len, k, bias, rng));
        }
    };
    permute_sa(&mut seq, rng);
    (Family::Hierarchical, seq)
}
pub fn gram_rel_distance(a: &[u8], b: &[u8], base_a: Real, base_b: Real) -> Real {
    let d_g = crate::loss::gram_distance(a, b);
    let denom = base_a.min(base_b).max(1e-6);
    d_g / denom
}