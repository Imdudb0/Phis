use crate::Rng;
use crate::moule::{Clause, OPEN, Uf, candidates};
use crate::theta::{F, H, Theta};

const DEPTH: usize = 4;
const BEAM: usize = 4;

/// Familles calibrées séparément, chacune contre son propre bruit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    One,     // une clause
    Regimes, // segments périodiques disjoints
    Union,   // union libre
}

pub const LADDER: [Family; 3] = [Family::One, Family::Regimes, Family::Union];

impl Family {
    fn depth(self) -> usize {
        if self == Family::One { 1 } else { DEPTH }
    }
}

#[derive(Clone, Default)]
pub struct Found {
    pub moule: Vec<Clause>,
    pub df: usize,
    /// (tout expliqué, df, plus petite classe)
    pub key: (bool, usize, usize),
}

pub fn consistent(moule: &[Clause], x: &[u32]) -> bool {
    moule.iter().all(|c| c.edges(x.len(), |i, j| x[i] == x[j]))
}

pub fn labels(moule: &[Clause], n: usize) -> Vec<usize> {
    let mut uf = Uf::new(n);
    moule.iter().for_each(|&c| uf.add(c));
    uf.labels()
}

pub fn measure(mut moule: Vec<Clause>, n: usize) -> Found {
    moule.sort();
    let mut size = vec![0usize; n];
    labels(&moule, n).iter().for_each(|&l| size[l] += 1);
    let classes = size.iter().filter(|&&s| s > 0).count();
    let exp: usize = size.iter().filter(|&&s| s >= 2).sum();
    let min = size.iter().copied().filter(|&s| s >= 2).min().unwrap_or(0);
    let df = n - classes;
    Found { moule, df, key: (n > 0 && exp == n, df, min) }
}

fn features(cl: Clause, support: usize, gain: usize, df: usize, n: usize) -> [f32; F] {
    let nf = n as f32;
    let mut x = [0.0; F];
    x[0] = gain as f32 / nf;
    x[1] = support as f32 / nf;
    x[8] = df as f32 / nf;
    match cl {
        Clause::Run { p, lo, hi } => {
            x[2] = p as f32 / nf;
            x[3] = 1.0;
            x[7] = ((hi as usize).min(n) - lo as usize) as f32 / nf;
        }
        Clause::Affine { a, c, .. } => {
            x[2] = a.max(c) as f32 / 4.0;
            x[4] = 1.0;
            x[7] = 1.0;
        }
        Clause::Block { w, .. } => {
            x[2] = w as f32 / nf;
            x[5] = 1.0;
            x[7] = 1.0;
        }
        Clause::Mirror => {
            x[6] = 1.0;
            x[7] = 1.0;
        }
    }
    x
}

/// Un régime est rendu disjoint de ceux déjà choisis.
fn clip(cl: Clause, used: &[Clause], n: usize) -> Option<Clause> {
    let Clause::Run { p, lo, hi } = cl else {
        return None;
    };
    let end = n as u32;
    let (mut lo, mut hi) = (lo, hi.min(end));
    for &u in used {
        let Clause::Run { lo: a, hi: b, .. } = u else {
            continue;
        };
        if lo < b.min(end) && a < hi {
            if lo < a {
                hi = a;
            } else {
                lo = b.min(end);
            }
        }
    }
    let long_enough = hi.saturating_sub(lo) >= (2 * p).max(3);
    long_enough.then_some(Clause::Run { p, lo, hi: if hi == end { OPEN } else { hi } })
}

struct Choice {
    score: f32,
    clause: Clause,
    x: [f32; F],
    h: [f32; H],
}

fn choices(
    theta: &Theta,
    fam: Family,
    cands: &[(Clause, usize)],
    moule: &[Clause],
    uf: &Uf,
    tmp: &mut Uf,
    n: usize,
) -> Vec<Choice> {
    cands
        .iter()
        .filter_map(|&(cl, support)| {
            let clause = if fam == Family::Regimes { clip(cl, moule, n)? } else { cl };
            tmp.copy_from(uf);
            tmp.add(clause);
            let gain = tmp.df - uf.df;
            (gain > 0).then(|| {
                let x = features(clause, support, gain, uf.df, n);
                let (score, h) = theta.forward(&x);
                Choice { score, clause, x, h }
            })
        })
        .collect()
}

/// Proposition déterministe (faisceau), aveugle aux valeurs.
pub fn abduce(theta: &Theta, x: &[u32], fam: Family, banned: &[Vec<Clause>]) -> Found {
    let n = x.len();
    let cands = candidates(x);
    let empty = Uf::new(n);
    let mut tmp = Uf::new(n);
    let mut best: Option<(Found, Vec<usize>)> = None;
    let mut first = choices(theta, fam, &cands, &[], &empty, &mut tmp, n);
    first.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.clause.cmp(&b.clause)));
    for c in first.iter().take(BEAM) {
        let mut uf = empty.clone();
        uf.add(c.clause);
        let mut moule = vec![c.clause];
        while moule.len() < fam.depth() {
            let next = choices(theta, fam, &cands, &moule, &uf, &mut tmp, n)
                .into_iter()
                .max_by(|a, b| a.score.total_cmp(&b.score).then(b.clause.cmp(&a.clause)));
            let Some(c) = next else { break };
            uf.add(c.clause);
            moule.push(c.clause);
        }
        let f = measure(moule, n);
        if banned.contains(&f.moule) {
            continue;
        }
        let l = labels(&f.moule, n);
        if best.as_ref().is_none_or(|(b, bl)| f.key > b.key || (f.key == b.key && l < *bl)) {
            best = Some((f, l));
        }
    }
    best.map(|b| b.0).unwrap_or_default()
}

/// Politique stochastique d'entraînement ; accumule ∇log π dans `grad`.
pub fn sample(theta: &Theta, x: &[u32], fam: Family, rng: &mut Rng, grad: &mut [f32]) -> Found {
    let n = x.len();
    let cands = candidates(x);
    let mut uf = Uf::new(n);
    let mut tmp = Uf::new(n);
    let mut moule = Vec::new();
    while moule.len() < fam.depth() {
        let opts = choices(theta, fam, &cands, &moule, &uf, &mut tmp, n);
        if opts.is_empty() {
            break;
        }
        let top = opts.iter().map(|o| o.score).fold(f32::MIN, f32::max);
        let w: Vec<f32> = opts.iter().map(|o| (o.score - top).exp()).collect();
        let z: f32 = w.iter().sum();
        let mut u = rng.unit() * z;
        let pick = w
            .iter()
            .position(|&p| {
                u -= p;
                u <= 0.0
            })
            .unwrap_or(opts.len() - 1);
        theta.add_grad(grad, &opts[pick].x, &opts[pick].h, 1.0);
        for (o, p) in opts.iter().zip(&w) {
            theta.add_grad(grad, &o.x, &o.h, -p / z);
        }
        uf.add(opts[pick].clause);
        moule.push(opts[pick].clause);
    }
    measure(moule, n)
}