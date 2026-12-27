//! Perte L, training-only. Seules les révisions évitables coûtent.
use crate::moule::Clause;
use crate::search::{consistent, labels, measure};
use crate::stream::Step;

const W_REV: f32 = 0.25;
const W_EMPTY: f32 = 1.0;
const W_UNEXP: f32 = 1.0;

/// Témoin au seuil même du proposeur.
fn witnessed(c: Clause, n: usize) -> bool {
    let min = match c {
        Clause::Run { p, .. } => p.max(2) as usize,
        _ => 3,
    };
    let mut k = 0;
    c.edges(n, |_, _| {
        k += 1;
        true
    });
    k >= min
}

fn evitable(x: &[u32], a: &Step, b: &Step) -> bool {
    let old = a.cur.as_ref();
    let holds = old
        .filter(|o| consistent(&o.moule, &x[..b.t]))
        .map(|o| measure(o.moule.clone(), b.t).key);
    let Some(new) = b.cur.as_ref() else {
        return holds.is_some_and(|k| k.1 > 0); // abandon
    };
    if old.is_some_and(|o| labels(&o.moule, b.t) == labels(&new.moule, b.t)) {
        return false;
    }
    if holds.is_some_and(|k| new.key < k) {
        return true; // dégradation
    }
    let seen: Vec<Clause> = new.moule.iter().copied().filter(|&c| witnessed(c, a.t)).collect();
    if seen.is_empty() || !consistent(&seen, &x[..a.t]) {
        return false; // vraie rupture : gratuite
    }
    // trou A : tout était témoigné ; trou B : la partie témoignée battait déjà
    seen.len() == new.moule.len()
        || old.is_none_or(|o| measure(o.moule.clone(), a.t).key < measure(seen, a.t).key)
}

pub fn loss(x: &[u32], traj: &[Step]) -> f32 {
    let revisions = traj
        .windows(2)
        .filter(|w| w[0].abduced && evitable(x, &w[0], &w[1]))
        .count();
    let rev = W_REV * revisions as f32;
    let Some(f) = traj.last().and_then(|s| s.cur.as_ref()) else {
        return rev + W_EMPTY + W_UNEXP;
    };
    let n = x.len();
    let l = labels(&f.moule, n);
    let mut size = vec![0usize; n];
    l.iter().for_each(|&r| size[r] += 1);
    let unexp = l.iter().filter(|&&r| size[r] < 2).count();
    rev + W_UNEXP * unexp as f32 / n as f32
}