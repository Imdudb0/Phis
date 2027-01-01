//! Extraction du résidu et vérification causale : l'invariant doit régénérer l'effet.
use crate::core::{ascent, Lts, Phase};
use std::collections::BTreeSet;

pub fn reachable(lts: &Lts) -> Vec<bool> {
    let n = lts.size();
    let mut seen: Vec<bool> = vec![false; n];
    let mut stack: Vec<usize> = vec![lts.origin];
    seen[lts.origin] = true;
    while let Some(u) = stack.pop() {
        for &v in lts.eps[u].iter() {
            if !seen[v] {
                seen[v] = true;
                stack.push(v);
            }
        }
        for &(_, v) in lts.act[u].iter() {
            if !seen[v] {
                seen[v] = true;
                stack.push(v);
            }
        }
    }
    seen
}

/// Fenêtres d'émission atteignables. Singleton attendu (confluence).
pub fn residue_windows(lts: &Lts) -> BTreeSet<(usize, usize)> {
    let seen = reachable(lts);
    let mut out: BTreeSet<(usize, usize)> = BTreeSet::new();
    for s in 0..lts.size() {
        if !seen[s] {
            continue;
        }
        match &lts.tag[s] {
            Phase::Emit { lo, hi, .. } => {
                out.insert((*lo, *hi));
            }
            _ => {}
        }
    }
    out
}

pub fn residue_of(w: &[u8]) -> Result<Vec<u8>, String> {
    let lts = ascent(w);
    let windows = residue_windows(&lts);
    if windows.len() != 1 {
        return Err(format!("résidu non unique : {windows:?}"));
    }
    let (lo, hi) = windows.iter().next().copied().expect("singleton vérifié");
    if lo != 0 || hi > w.len() {
        return Err(format!("fenêtre hors perception : [{lo},{hi}) sur n={}", w.len()));
    }
    Ok(w[lo..hi].to_vec())
}

/// L'effet est-il l'extension périodique de l'invariant ?
pub fn generates(inv: &[u8], effect: &[u8]) -> bool {
    let p = inv.len();
    if p == 0 {
        return effect.is_empty();
    }
    for i in 0..effect.len() {
        if effect[i] != inv[i % p] {
            return false;
        }
    }
    true
}