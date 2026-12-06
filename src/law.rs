//! Auto-causation : une loi unique engendre tout l'observé.

use crate::prior::Prior;

const MAX_STEP: u16 = 32;
const MAX_PERIOD: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LawKind {
    Repetition,
    Progression,
    Mirror,
    SecondOrder,
}

#[derive(Debug, Clone)]
pub struct Law {
    /// L'abduit : la graine, ou l'effet manquant d'une période interrompue.
    pub cause: Vec<u8>,
    /// Effet non encore observé que la loi prédit.
    pub next: Vec<u8>,
    pub kind: LawKind,
}

pub fn explain(prior: &Prior, s: &[u8]) -> Option<Law> {
    repetition(s)
        .or_else(|| progression(prior, s))
        .or_else(|| mirror(s))
        .or_else(|| second_order(prior, s))
}

/// Plus petite période (fonction de préfixe), en O(n).
pub fn smallest_period(s: &[u8]) -> usize {
    let n = s.len();
    if n == 0 {
        return 0;
    }
    let mut pi = vec![0usize; n];
    for i in 1..n {
        let mut k = pi[i - 1];
        while k > 0 && s[i] != s[k] {
            k = pi[k - 1];
        }
        if s[i] == s[k] {
            k += 1;
        }
        pi[i] = k;
    }
    n - pi[n - 1]
}

fn repetition(s: &[u8]) -> Option<Law> {
    let n = s.len();
    let p = smallest_period(s);
    if p == 0 || 2 * p > n {
        return None;
    }
    let next = (n..n + p - n % p).map(|i| s[i % p]).collect();
    Some(Law { cause: s[..p].to_vec(), next, kind: LawKind::Repetition })
}

/// Périodicité arithmétique : s[i] = s[i-p] déplacé de step[i mod p].
fn progression(prior: &Prior, s: &[u8]) -> Option<Law> {
    let n = s.len();
    for p in 1..=(n / 3).min(MAX_PERIOD) {
        let step: Vec<i16> = (0..p).map(|j| prior.delta(s[j], s[p + j])).collect();
        if step.iter().all(|&d| d == 0) || step.iter().any(|d| d.unsigned_abs() > MAX_STEP) {
            continue;
        }
        if !(p..n).all(|i| prior.delta(s[i - p], s[i]) == step[i % p]) {
            continue;
        }
        let open = n % p != 0;
        let missing = if open { p - n % p } else { p };
        let mut ext = s.to_vec();
        for i in n..n + missing {
            let b = prior.shift(ext[i - p], step[i % p]);
            ext.push(b);
        }
        let next = ext.split_off(n);
        let cause = if open {
            // Période interrompue = requête implicite : l'effet attendu,
            // sans les constantes de queue (délimiteurs).
            let mut keep = next.len();
            while keep > 1 && step[(n + keep - 1) % p] == 0 {
                keep -= 1;
            }
            next[..keep].to_vec()
        } else {
            s[..p].to_vec()
        };
        return Some(Law { cause, next, kind: LawKind::Progression });
    }
    None
}

fn mirror(s: &[u8]) -> Option<Law> {
    let n = s.len();
    if n < 4 || !s.iter().eq(s.iter().rev()) {
        return None;
    }
    Some(Law { cause: s[..n.div_ceil(2)].to_vec(), next: Vec::new(), kind: LawKind::Mirror })
}

/// Méta-loi : ce sont les différences elles-mêmes qui obéissent à une loi.
fn second_order(prior: &Prior, s: &[u8]) -> Option<Law> {
    if s.len() < 5 {
        return None;
    }
    let d: Vec<i16> = s.windows(2).map(|w| prior.delta(w[0], w[1])).collect();
    let dd = d[1] - d[0];
    if dd == 0 || dd.unsigned_abs() > MAX_STEP || !d.windows(2).all(|w| w[1] - w[0] == dd) {
        return None;
    }
    let step = d[d.len() - 1] + dd;
    let next = vec![prior.shift(s[s.len() - 1], step)];
    Some(Law { cause: s[..1].to_vec(), next, kind: LawKind::SecondOrder })
}