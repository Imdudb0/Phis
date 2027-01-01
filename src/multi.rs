use crate::abduce::{self, Cause, Hypothesis};
use crate::percept::Perception;
use std::collections::BTreeSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Signature {
    Irreducible, // H != x : aucune explication
    Unique,
    Multiple,
}

pub fn signature(causes: &[Cause]) -> Signature {
    match causes.len() {
        0 => Signature::Irreducible,
        1 => Signature::Unique,
        _ => Signature::Multiple,
    }
}

pub fn causes(p: &Perception) -> Vec<Cause> {
    causes_in(p, (0..p.len()).collect())
}
pub fn causes_in(p: &Perception, view: Vec<usize>) -> Vec<Cause> {
    let mut walk = Walk::default();
    walk.descend(p, view);
    walk.found
}

#[derive(Default)]
struct Walk {
    seen: BTreeSet<Vec<usize>>,
    chain: Vec<Hypothesis>,
    simulations: usize,
    found: Vec<Cause>,
}

impl Walk {
    fn descend(&mut self, p: &Perception, view: Vec<usize>) {
        if !self.seen.insert(view.clone()) {
            return;
        }
        let mut reducible = false;
        for h in abduce::hypotheses(p, &view) {
            self.simulations += 1;
            if abduce::simulate(p, &view, h) {
                reducible = true;
                self.chain.push(h);
                self.descend(p, abduce::invariant(&view, h));
                self.chain.pop();
            }
        }
        if !reducible
            && !self.chain.is_empty()
            && !self.found.iter().any(|c| same_word(p, &c.residue, &view))
        {
            self.found.push(Cause {
                chain: self.chain.clone(),
                residue: view,
                simulations: self.simulations,
            });
        }
    }
}

/// Égalité de deux résidus : position et égalité, rien d'autre.
fn same_word(p: &Perception, a: &[usize], b: &[usize]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&i, &j)| p.same(i, j))
}