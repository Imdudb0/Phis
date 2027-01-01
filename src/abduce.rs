use crate::nn::{FEATS, Policy, Rng};
use crate::percept::Perception;
use std::collections::BTreeSet;

/// Les deux gestes du primitif Position : quand la première extrémité d'une
/// égalité avance, la seconde avance (Next) ou recule (Prev).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Way {
    Next,
    Prev,
}

/// Une égalité observée (0, lag), généralisée.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Hypothesis {
    pub lag: usize,
    pub way: Way,
    pub width: usize, // portée avant de recommencer la même loi
}

impl Hypothesis {
    /// La graine transportée pas à pas à l'intérieur d'une portée.
    fn carried(self) -> impl Iterator<Item = (usize, usize)> {
        (0..)
            .map(move |t: usize| match self.way {
                Way::Next => (t, self.lag + t),
                Way::Prev => (t, self.lag.saturating_sub(t)),
            })
            .take_while(move |&(a, b)| a < b && b < self.width)
    }

    /// Homogénéité : la même loi, portée après portée, depuis l'origine.
    pub fn pairs(self, n: usize) -> impl Iterator<Item = (usize, usize)> {
        (0..n).step_by(self.width).flat_map(move |o| {
            self.carried()
                .map(move |(a, b)| (o + a, o + b))
                .filter(move |&(_, b)| b < n)
        })
    }

    /// D'où vient chaque position (fermeture transitive).
    pub fn sources(self, n: usize) -> Vec<usize> {
        let mut src: Vec<usize> = (0..n).collect();
        for (a, b) in self.pairs(n) {
            src[b] = src[a];
        }
        src
    }

    /// Tout l'invariant subit la même transformation. Aucun compte d'économie.
    fn homogeneous(self, n: usize, complete: bool) -> bool {
        let uniform = self.way == Way::Prev || self.width % self.lag == 0;
        if complete {
            return uniform && n % self.width == 0;
        }
        // Conjecture : la dernière portée peut être en cours, jamais sans épreuve.
        let tested = (0..n)
            .step_by(self.width)
            .all(|o| self.carried().any(|(_, b)| o + b < n));
        tested && (uniform || self.width == n)
    }
}

/// Sélectionner = généraliser une égalité. Pas d'égalité, pas d'hypothèse.
pub fn hypotheses(p: &Perception, view: &[usize]) -> Vec<Hypothesis> {
    let n = view.len();
    let same = |a: usize, b: usize| p.same(view[a], view[b]);
    let mut found = Vec::new();
    for lag in (1..n).filter(|&j| same(0, j)) {
        // La portée vient de l'égalité : aussi loin qu'elle reste vraie.
        let run = (0..n - lag).take_while(|&t| same(t, lag + t)).count();
        for width in lag + 1..=lag + run {
            found.push(Hypothesis { lag, way: Way::Next, width });
        }
        found.push(Hypothesis { lag, way: Way::Prev, width: lag + 1 });
    }
    let mut seen = BTreeSet::new();
    found.retain(|h| h.homogeneous(n, p.complete) && seen.insert(h.sources(n)));
    found
}

pub fn simulate(p: &Perception, view: &[usize], h: Hypothesis) -> bool {
    h.pairs(view.len()).all(|(a, b)| p.same(view[a], view[b]))
}

/// Remonter aux transformés : les positions qui ne viennent d'aucune autre.
pub fn invariant(view: &[usize], h: Hypothesis) -> Vec<usize> {
    let src = h.sources(view.len());
    (0..view.len()).filter(|&k| src[k] == k).map(|k| view[k]).collect()
}

pub fn features(p: &Perception, view: &[usize], h: Hypothesis) -> [f32; FEATS] {
    let n = view.len() as f32;
    let predicted: Vec<(usize, usize)> =
        h.pairs(view.len()).filter(|&q| q != (0, h.lag)).collect();
    let glimpse = |q: Option<&(usize, usize)>| match q {
        Some(&(a, b)) if p.same(view[a], view[b]) => 1.0,
        Some(_) => -1.0,
        None => 0.0,
    };
    [
        if h.way == Way::Next { 1.0 } else { -1.0 },
        h.lag as f32 / n,
        h.width as f32 / n,
        h.lag as f32 / h.width as f32,
        glimpse(predicted.first()),
        glimpse(predicted.get(1)),
        glimpse(predicted.last()),
    ]
}

pub struct Cause {
    pub chain: Vec<Hypothesis>, // de la perception vers l'irréductible (interne)
    pub residue: Vec<usize>,    // positions de l'invariant irréductible
    pub simulations: usize,     // coût de recherche (diagnostic)
}

impl Cause {
    /// Sortie : le résidu vérifié, en octets perçus. Irréductible => rien (H != x).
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

/// Imagination par l'ontologie : invariant aléatoire + transformations homogènes.
pub fn imagine(rng: &mut Rng) -> Vec<u8> {
    let alphabet = 1 + rng.below(4);
    let len = 1 + rng.below(4);
    let mut x: Vec<u8> = (0..len).map(|_| rng.below(alphabet) as u8).collect();
    for _ in 0..rng.below(3) {
        let divisors: Vec<usize> = (1..=x.len()).filter(|b| x.len() % b == 0).collect();
        let size = divisors[rng.below(divisors.len())];
        let kind = rng.below(4);
        x = x
            .chunks(size)
            .flat_map(|c| {
                let tail: Vec<u8> = match kind {
                    0 => c.to_vec(),
                    1 => [c, c].concat(),
                    2 => c.iter().rev().copied().collect(),
                    _ => c.iter().rev().skip(1).copied().collect(),
                };
                [c, &tail].concat()
            })
            .collect();
    }
    x
}

/// Apprend la SEULE procédure de recherche : ses perceptions imaginées,
/// sa simulation pour unique professeur.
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
                    // BIAIS DE RECHERCHE : apprentissage seulement, jamais dans explain().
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