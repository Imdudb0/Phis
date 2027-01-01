//! Ancrage temporel sur primitifs + ε-bisimulation des traces.
use crate::abduce::{self, Hypothesis};
use crate::nn::Policy;
use crate::percept::Perception;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Label {
    Perceive,
    Compare { i: usize, j: usize, same: bool },
    Abduce,
    Attempt(Hypothesis),
    Remount,
    Effect { first: bool },
    Cause { first: bool },
}

/// LTS acyclique par construction (le temps avance ou l'invariant rétrécit).
/// La racine est l'état 0.
#[derive(Clone, Default)]
pub struct Lts {
    pub obs: Vec<Vec<f32>>,
    succ: Vec<Vec<(Label, usize)>>,
}

impl Lts {
    /// Processus abstrait d'une abduction : restent les effets et leurs causes,
    /// chacun observé par sa seule égalité au premier.
    pub fn of_causes<E: PartialEq, C: PartialEq>(effects: &[(E, Vec<C>)]) -> Lts {
        let mut lts = Lts::default();
        let root = lts.state(Vec::new());
        let first = effects.iter().flat_map(|(_, causes)| causes).next();
        for (effect, causes) in effects {
            let node = lts.step(root, Label::Effect { first: *effect == effects[0].0 });
            for cause in causes {
                lts.step(node, Label::Cause { first: Some(cause) == first });
            }
        }
        lts
    }
}

impl Lts {
    /// Tout ce que l'agent fait en percevant `input`, octet par octet.
    pub fn of(policy: &Policy, input: &[u8]) -> Lts {
        let mut lts = Lts::default();
        let mut memo = HashMap::new();
        let mut p = Perception::default();
        let mut now = lts.state(Vec::new());
        for (j, &byte) in input.iter().enumerate() {
            p.perceive(byte);
            now = lts.step(now, Label::Perceive);
            for i in 0..j {
                now = lts.step(now, Label::Compare { i, j, same: p.same(i, j) });
            }
            let node = lts.abduction(policy, &p, (0..=j).collect(), &mut memo);
            lts.succ[now].push((Label::Abduce, node));
        }
        lts
    }

    fn state(&mut self, obs: Vec<f32>) -> usize {
        self.obs.push(obs);
        self.succ.push(Vec::new());
        self.obs.len() - 1
    }

    fn step(&mut self, from: usize, label: Label) -> usize {
        let to = self.state(Vec::new());
        self.succ[from].push((label, to));
        to
    }

    /// Tout le comportement abductif sur une vue (toutes les hypothèses).
    fn abduction(
        &mut self,
        policy: &Policy,
        p: &Perception,
        view: Vec<usize>,
        memo: &mut HashMap<Vec<usize>, usize>,
    ) -> usize {
        if let Some(&node) = memo.get(&view) {
            return node;
        }
        let node = self.state(Vec::new());
        for h in abduce::hypotheses(p, &view) {
            let a = policy.eval(&abduce::features(p, &view, h));
            let verified = abduce::simulate(p, &view, h);
            // Observation = issue + état interne du réseau.
            let mut obs = vec![f32::from(verified), a.p];
            obs.extend(a.h1);
            obs.extend(a.h2);
            let tried = self.state(obs);
            self.succ[node].push((Label::Attempt(h), tried));
            if verified {
                let child = self.abduction(policy, p, abduce::invariant(&view, h), memo);
                self.succ[tried].push((Label::Remount, child));
            }
        }
        memo.insert(view, node);
        node
    }
}

/// (s,t) liés ssi ‖obs(s) − obs(t)‖∞ ≤ ε et chaque transition de l'un est
/// appariée par l'autre (aller ET retour). Exact car les LTS sont acycliques.
pub fn bisimilar(a: &Lts, b: &Lts, eps: f32) -> bool {
    related(a, b, (0, 0), eps, &mut HashMap::new())
}

fn related(
    a: &Lts,
    b: &Lts,
    (s, t): (usize, usize),
    eps: f32,
    seen: &mut HashMap<(usize, usize), bool>,
) -> bool {
    if let Some(&r) = seen.get(&(s, t)) {
        return r;
    }
    let mut ok = a.obs[s].len() == b.obs[t].len()
        && a.obs[s].iter().zip(&b.obs[t]).all(|(x, y)| (x - y).abs() <= eps);
    for &(l, s2) in &a.succ[s] {
        ok = ok && b.succ[t].iter().any(|&(m, t2)| l == m && related(a, b, (s2, t2), eps, seen));
    }
    for &(m, t2) in &b.succ[t] {
        ok = ok && a.succ[s].iter().any(|&(l, s2)| l == m && related(a, b, (s2, t2), eps, seen));
    }
    seen.insert((s, t), ok);
    ok
}