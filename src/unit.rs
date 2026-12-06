//! Cause génératrice : la répétition qui lie le plus d'effets.

use crate::law::smallest_period;

pub fn suffix_array(s: &[u8]) -> Vec<usize> {
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rank: Vec<usize> = s.iter().map(|&b| usize::from(b)).collect();
    let mut tmp = vec![0usize; n];
    let mut k = 1;
    while k < n {
        let key = |i: usize| (rank[i], rank.get(i + k).map_or(0, |&r| r + 1));
        sa.sort_unstable_by_key(|&i| key(i));
        tmp[sa[0]] = 0;
        for w in 1..n {
            tmp[sa[w]] = tmp[sa[w - 1]] + usize::from(key(sa[w - 1]) < key(sa[w]));
        }
        std::mem::swap(&mut rank, &mut tmp);
        if rank[sa[n - 1]] == n - 1 {
            break;
        }
        k *= 2;
    }
    sa
}

fn lcp_array(s: &[u8], sa: &[usize]) -> Vec<usize> {
    let n = s.len();
    let mut rank = vec![0usize; n];
    for (r, &i) in sa.iter().enumerate() {
        rank[i] = r;
    }
    let mut lcp = vec![0usize; n];
    let mut h = 0usize;
    for i in 0..n {
        if rank[i] == 0 {
            h = 0;
            continue;
        }
        let j = sa[rank[i] - 1];
        while i + h < n && j + h < n && s[i + h] == s[j + h] {
            h += 1;
        }
        lcp[rank[i]] = h;
        h = h.saturating_sub(1);
    }
    lcp
}

pub fn richest(s: &[u8]) -> Option<Vec<u8>> {
    let n = s.len();
    if n < 4 {
        return None;
    }
    let sa = suffix_array(s);
    let lcp = lcp_array(s, &sa);
    let mut best: Option<(f64, usize, usize)> = None; // richesse, départ, longueur
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)]; // lcp, borne gauche
    for i in 1..=n {
        let h = lcp.get(i).copied().unwrap_or(0);
        let mut left = i - 1;
        while let Some(&(depth, lb)) = stack.last() {
            if depth <= h {
                break;
            }
            stack.pop();
            weigh(&sa[lb..i], depth, n, &mut best);
            left = lb;
        }
        if stack.last().is_none_or(|&(depth, _)| depth < h) {
            stack.push((h, left));
        }
    }
    best.map(|(_, at, len)| {
        let u = &s[at..at + len];
        let p = smallest_period(u);
        // Une cause elle-même périodique se réduit à sa racine.
        if len % p == 0 { u[..p].to_vec() } else { u.to_vec() }
    })
}

/// Effets au-delà du premier × couverture × cohésion.
fn weigh(occurrences: &[usize], len: usize, n: usize, best: &mut Option<(f64, usize, usize)>) {
    if len < 2 || occurrences.len() > 4096 {
        return;
    }
    let mut at = occurrences.to_vec();
    at.sort_unstable();
    let (mut count, mut free) = (0usize, 0usize);
    for &p in &at {
        if p >= free {
            count += 1;
            free = p + len;
        }
    }
    if count < 2 {
        return;
    }
    let coverage = (count * len) as f64 / n as f64;
    let score = (count - 1) as f64 * coverage * ((len - 1) as f64).sqrt();
    let key = (at[0], len);
    if best.is_none_or(|(b, a, l)| score > b || (score == b && key < (a, l))) {
        *best = Some((score, at[0], len));
    }
}