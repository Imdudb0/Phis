use crate::nn::{FEATS, Policy, Rng};
use crate::percept::Perception;
use std::collections::BTreeSet;

/// Symétrie de position répétée à l'identique dans chaque bloc de `width`.
/// Le bloc est une suite d'unités de taille `unit`.
/// `fold`  : l'ordre des unités est replié (sinon chaque unité suit la précédente).
/// `twist` : renversements emboîtés dans l'unité (bit k : par sous-blocs du k-ième diviseur >= 2).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Hypothesis {
    pub width: usize,
    pub unit: usize,
    pub fold: bool,
    pub twist: u128,
}

/// Diviseurs >= 2 (u128 : exact tant que l'unité a au plus 128 tels diviseurs).
pub fn sizes(unit: usize) -> impl Iterator<Item = usize> {
    (2..=unit).filter(move |b| unit % b == 0).take(128)
}

/// Toutes les chaînes de diviseurs b1 | b2 | ... : tous les renversements emboîtés.
pub fn twists(unit: usize) -> Vec<u128> {
    let mut chains = vec![(0u128, 1usize)];
    for (k, b) in sizes(unit).enumerate() {
        let longer: Vec<(u128, usize)> = chains
            .iter()
            .filter(|&&(_, last)| b % last == 0)
            .map(|&(mask, _)| (mask | 1 << k, b))
            .collect();
        chains.extend(longer);
    }
    chains.into_iter().map(|(mask, _)| mask).collect()
}

impl Hypothesis {
    /// La transformation interne, comme permutation de 0..unit.
    fn turns(self) -> Vec<usize> {
        let reversed: Vec<usize> = sizes(self.unit)
            .enumerate()
            .filter(|&(k, _)| self.twist >> k & 1 == 1)
            .map(|(_, b)| b)
            .collect();
        (0..self.unit)
            .map(|r| reversed.iter().fold(r, |r, &b| r - r % b + (b - 1 - r % b)))
            .collect()
    }

    /// (source, image), dans l'ordre temporel des images.
    pub fn pairs(self, n: usize) -> impl Iterator<Item = (usize, usize)> {
        let turn = self.turns();
        (0..n).filter_map(move |k| {
            let origin = k - k % self.width;
            let i = k - origin;
            let (j, r) = (i / self.unit, i % self.unit);
            let source = if self.fold {
                let mirror = (self.width / self.unit - 1 - j) * self.unit + turn[r];
                (mirror < i).then_some(mirror)
            } else {
                (j > 0).then(|| if j % 2 == 1 { turn[r] } else { r })
            };
            source.map(|s| (origin + s, k))
        })
    }

    pub fn sources(self, n: usize) -> Vec<usize> {
        let mut src: Vec<usize> = (0..n).collect();
        for (a, b) in self.pairs(n) {
            src[b] = src[a];
        }
        src
    }

    fn homogeneous(self, n: usize, complete: bool) -> bool {
        let uniform = self.width % self.unit == 0;
        if complete {
            return uniform && n % self.width == 0;
        }
        let mut tested = vec![false; n.div_ceil(self.width)];
        self.pairs(n).for_each(|(_, b)| tested[b / self.width] = true);
        // Unité inachevée : translation seulement ; renversée, il faut deux unités complètes.
        let open = !self.fold && self.width == n && (self.twist == 0 || 2 * self.unit < n);
        (uniform || open) && tested.iter().all(|&t| t)
    }
}

pub fn hypotheses(p: &Perception, view: &[usize]) -> Vec<Hypothesis> {
    let n = view.len();
    let mut found = Vec::new();
    let mut seen = BTreeSet::new();
    for width in (2..=n).filter(|w| !p.complete || n % w == 0) {
        for unit in 1..width {
            let all = twists(unit);
            for fold in [false, true] {
                if fold && width % unit != 0 {
                    continue;
                }
                for &twist in &all {
                    let h = Hypothesis { width, unit, fold, twist };
                    // Généraliser une égalité : la première affirmée doit être observée.
                    let seed = h.pairs(n).next();
                    if seed.is_some_and(|(a, b)| p.same(view[a], view[b]))
                        && h.homogeneous(n, p.complete)
                        && seen.insert(h.sources(n))
                    {
                        found.push(h);
                    }
                }
            }
        }
    }
    found
}

pub fn simulate(p: &Perception, view: &[usize], h: Hypothesis) -> bool {
    h.pairs(view.len()).all(|(a, b)| p.same(view[a], view[b]))
}

pub fn invariant(view: &[usize], h: Hypothesis) -> Vec<usize> {
    let src = h.sources(view.len());
    (0..view.len()).filter(|&k| src[k] == k).map(|k| view[k]).collect()
}

pub fn features(p: &Perception, view: &[usize], h: Hypothesis) -> [f32; FEATS] {
    let n = view.len() as f32;
    let predicted: Vec<(usize, usize)> = h.pairs(view.len()).skip(1).collect();
    let glimpse = |q: Option<&(usize, usize)>| match q {
        Some(&(a, b)) if p.same(view[a], view[b]) => 1.0,
        Some(_) => -1.0,
        None => 0.0,
    };
    [
        if h.fold { -1.0 } else { 1.0 },
        h.turns()[0] as f32 / h.unit as f32,
        h.unit as f32 / n,
        h.width as f32 / n,
        h.unit as f32 / h.width as f32,
        glimpse(predicted.first()),
        glimpse(predicted.get(1)),
        glimpse(predicted.last()),
    ]
}

pub struct Cause {
    pub chain: Vec<Hypothesis>,
    pub residue: Vec<usize>,
    pub simulations: usize,
}

impl Cause {
    pub fn output(&self, p: &Perception) -> Option<Vec<u8>> {
        (!self.chain.is_empty()).then(|| p.express(&self.residue))
    }
}

pub fn ranked(policy: &Policy, p: &Perception, view: &[usize]) -> Vec<Hypothesis> {
    let mut scored: Vec<(f32, Hypothesis)> = hypotheses(p, view)
        .into_iter()
        .map(|h| (policy.eval(&features(p, view, h)).p, h))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, h)| h).collect()
}

pub fn explain(policy: &Policy, p: &Perception) -> Cause {
    let mut view: Vec<usize> = (0..p.len()).collect();
    let mut chain = Vec::new();
    let mut simulations = 0;
    'remount: loop {
        for h in ranked(policy, p, &view) {
            simulations += 1;
            if simulate(p, &view, h) {
                view = invariant(&view, h);
                chain.push(h);
                continue 'remount;
            }
        }
        break;
    }
    Cause { chain, residue: view, simulations }
}

pub fn imagine(rng: &mut Rng) -> Vec<u8> {
    let alphabet = 1 + rng.below(4);
    let len = 1 + rng.below(4);
    let mut x: Vec<u8> = (0..len).map(|_| rng.below(alphabet) as u8).collect();
    for _ in 0..rng.below(3) {
        let divisors: Vec<usize> = (1..=x.len()).filter(|b| x.len() % b == 0).collect();
        let size = divisors[rng.below(divisors.len())];
        let fold = rng.below(2) == 1;
        let units: Vec<usize> = (1..=size).filter(|u| size % u == 0).collect();
        let unit = if fold { units[rng.below(units.len())] } else { size };
        let all = twists(unit);
        let twist = all[rng.below(all.len())];
        let phi = Hypothesis { width: 2 * unit, unit, fold, twist }.turns();
        let odd = twist == 0 && rng.below(2) == 1;
        let times = 2 + rng.below(2);
        x = x
            .chunks(size)
            .flat_map(|c| {
                let turned = |u: &[u8]| -> Vec<u8> { phi.iter().map(|&r| u[r]).collect() };
                let mut out = c.to_vec();
                if fold {
                    for u in c.chunks(unit).rev().skip(usize::from(odd)) {
                        out.extend(turned(u));
                    }
                } else {
                    for j in 1..times {
                        out.extend(if j % 2 == 1 { turned(c) } else { c.to_vec() });
                    }
                }
                out
            })
            .collect();
    }
    x
}

pub fn train(policy: &mut Policy, rng: &mut Rng, episodes: usize) {
    for _ in 0..episodes {
        let p = Perception::whole(&imagine(rng));
        let mut view: Vec<usize> = (0..p.len()).collect();
        let mut batch = Vec::new();
        loop {
            let mut verified = Vec::new();
            for h in hypotheses(&p, &view) {
                let mut target = 0.0;
                if simulate(&p, &view, h) {
                    verified.push(h);
                    let explained = 1.0 - invariant(&view, h).len() as f32 / view.len() as f32;
                    target = 0.5 + 0.5 * explained;
                }
                batch.push((features(&p, &view, h), target));
            }
            if verified.is_empty() {
                break;
            }
            view = invariant(&view, verified[rng.below(verified.len())]);
        }
        policy.learn(&batch, 0.01);
    }
}