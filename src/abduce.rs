//! Ontologie (x = invariant ∘ π), remonter, généraliser une égalité.
use crate::nn::{FEATS, Policy, Rng};
use crate::percept::Perception;
use std::collections::BTreeSet;

/// Règle locale, identique dans tous les blocs : c'est l'homogénéité.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Local {
    Shift(usize), // recopie de période d
    Mirror,       // réflexion
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Hypothesis {
    pub block: usize,
    pub local: Local,
}

impl Hypothesis {
    /// π : position perçue -> position de l'invariant qui la cause.
    pub fn source(self, k: usize) -> usize {
        let s = k % self.block;
        let rep = match self.local {
            Local::Shift(d) => s % d,
            Local::Mirror => s.min(self.block - 1 - s),
        };
        k - s + rep
    }

    /// H != x : une recopie tronquée appuyée par la seule égalité qui l'a
    /// suggérée ne fait que redire l'observation. Il en faut au moins deux.
    fn admissible(self, n: usize) -> bool {
        match self.local {
            Local::Shift(d) => self.block % d == 0 || (n / self.block) * (self.block - d) >= 2,
            Local::Mirror => true,
        }
    }
}

/// Sélectionner = généraliser une égalité : aucune hypothèse sans égalité observée.
pub fn hypotheses(p: &Perception, view: &[usize]) -> Vec<Hypothesis> {
    let n = view.len();
    let mut found = BTreeSet::new();
    for block in (2..=n).filter(|b| n % b == 0) {
        for start in (0..n).step_by(block) {
            for i in 0..block {
                for j in i + 1..block {
                    if !p.same(view[start + i], view[start + j]) {
                        continue;
                    }
                    found.insert(Hypothesis { block, local: Local::Shift(j - i) });
                    if i + j == block - 1 {
                        found.insert(Hypothesis { block, local: Local::Mirror });
                    }
                }
            }
        }
    }
    found.into_iter().filter(|h| h.admissible(n)).collect()
}

/// Simulation : reconstruit chaque position depuis l'invariant, confronte au perçu.
pub fn simulate(p: &Perception, view: &[usize], h: Hypothesis) -> bool {
    (0..view.len()).all(|k| p.same(view[k], view[h.source(k)]))
}

pub fn invariant(view: &[usize], h: Hypothesis) -> Vec<usize> {
    (0..view.len()).filter(|&k| h.source(k) == k).map(|k| view[k]).collect()
}

/// Entrée de la politique : forme de H + 3 conséquences déduites
/// (+1 égal, -1 différent, 0 inexistante). Jamais d'octet.
pub fn features(p: &Perception, view: &[usize], h: Hypothesis) -> [f32; FEATS] {
    let n = view.len();
    let predicted: Vec<usize> = (0..n).filter(|&k| h.source(k) != k).collect();
    let glimpse = |k: Option<&usize>| match k {
        Some(&k) if p.same(view[k], view[h.source(k)]) => 1.0,
        Some(_) => -1.0,
        None => 0.0,
    };
    let (shift, mirror, offset) = match h.local {
        Local::Shift(d) => (1.0, 0.0, d as f32 / h.block as f32),
        Local::Mirror => (0.0, 1.0, 0.0),
    };
    [
        shift,
        mirror,
        h.block as f32 / n as f32,
        offset,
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