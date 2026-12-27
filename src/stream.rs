//! Flux en ligne sur π(E) seul : π(E_<t) est un préfixe de π(E).
use crate::moule::Clause;
use crate::search::{Family, Found, abduce, consistent, measure};
use crate::theta::Theta;

const FUEL: usize = 4;

pub struct Step {
    pub t: usize,
    pub cur: Option<Found>,
    pub abduced: bool,
}

/// δ = ⌈reste/3⌉ : rétrécissant. θ ne voit jamais δ.
pub fn schedule(n: usize) -> Vec<usize> {
    let mut rest = n;
    std::iter::from_fn(|| {
        let d = rest.div_ceil(3);
        rest -= d;
        (d > 0).then_some(d)
    })
    .collect()
}

/// M2 : seul un échec définitif (Match, loi préfixe-monotone) est mémorisé.
fn ban(m: Vec<Clause>, lasting: &mut Vec<Vec<Clause>>, step: &mut Vec<Vec<Clause>>) {
    if m.iter().all(|c| c.prefix_monotone()) {
        lasting.push(m)
    } else {
        step.push(m)
    }
}

pub fn run(
    x: &[u32],
    deltas: &[usize],
    propose: &mut dyn FnMut(&[u32], &[Vec<Clause>]) -> Found,
) -> Vec<Step> {
    let mut out = Vec::new();
    let mut refuted: Vec<Vec<Clause>> = Vec::new();
    let (mut t, mut cur, mut abduced) = (0usize, None::<Found>, false);
    for &d in deltas {
        let t1 = (t + d).min(x.len());
        let (prev, now) = (&x[..t], &x[..t1]);
        let mut temp: Vec<Vec<Clause>> = Vec::new(); // purgé à chaque pas
        // écriture passive : capacité nulle ou dépassée
        let active = t > 0 && t1 - t <= t;
        let mut kept: Option<Found> = None;
        if let Some(Found { moule, .. }) = cur.take() {
            if consistent(&moule, now) {
                kept = Some(measure(moule, t1)).filter(|f| f.df > 0);
            } else {
                ban(moule, &mut refuted, &mut temp);
            }
        }
        if active {
            if kept.is_none() && abduced {
                // retour arrière : ne relit que E(t−1) et les réfutés
                for _ in 0..FUEL {
                    let banned = [refuted.as_slice(), temp.as_slice()].concat();
                    let f = propose(prev, &banned);
                    if f.df == 0 || banned.contains(&f.moule) {
                        break;
                    }
                    if consistent(&f.moule, now) {
                        kept = Some(measure(f.moule, t1));
                        break;
                    }
                    ban(f.moule, &mut refuted, &mut temp);
                }
            }
            let banned = [refuted.as_slice(), temp.as_slice()].concat();
            let new = propose(now, &banned);
            if new.df > 0
                && !banned.contains(&new.moule)
                && kept.as_ref().is_none_or(|k| new.key > k.key)
            {
                kept = Some(new);
            }
        }
        (t, cur, abduced) = (t1, kept, active);
        out.push(Step { t, cur: cur.clone(), abduced });
    }
    out
}

pub fn conclude(theta: &Theta, fam: Family, x: &[u32], deltas: &[usize]) -> Found {
    let mut f = |v: &[u32], banned: &[Vec<Clause>]| abduce(theta, v, fam, banned);
    run(x, deltas, &mut f).pop().and_then(|s| s.cur).unwrap_or_default()
}