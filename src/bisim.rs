//! Moteur : saturation ε, raffinement de partition, certificat de stabilité,
//! témoin de séparation (HML faible sur primitifs).
//!
//! Bisimulation faible = bisimulation forte sur la saturée :
//!   ⇒ε⇒ = ε*   et   ⇒a⇒ = ε* a ε*.
//! Le raffinement part de la partition grossière et ne fend que lorsqu'une
//! signature l'exige : la partition stable obtenue est donc la plus grossière.
//! Complexité : saturation O(n·(n+m)) ; raffinement O(tours · m log m).
//! Aucune récursion sur les graphes (piles explicites), sauf la construction du
//! témoin, dont la terminaison est prouvée par décroissance stricte du rang.

use crate::core::{is_acyclic, Label, Lts, Step};
use std::collections::{BTreeMap, BTreeSet};

/// LTS sous forme uniforme : par état, liste triée dédupliquée de pas.
pub type Steps = Vec<Vec<(Step, usize)>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Weak,
    Strong,
}

/// LTS brut : ε est traité comme une étiquette ordinaire, sans fermeture.
pub fn raw(lts: &Lts) -> Steps {
    let mut out: Steps = Vec::with_capacity(lts.size());
    for s in 0..lts.size() {
        let mut v: Vec<(Step, usize)> = Vec::new();
        for &t in lts.eps[s].iter() {
            v.push((Step::Eps, t));
        }
        for &(label, t) in lts.act[s].iter() {
            v.push((Step::Obs(label), t));
        }
        v.sort();
        v.dedup();
        out.push(v);
    }
    out
}

/// Fermeture réflexive-transitive de ε, par état.
pub fn eps_closure(lts: &Lts) -> Vec<BTreeSet<usize>> {
    let n = lts.size();
    let mut out: Vec<BTreeSet<usize>> = Vec::with_capacity(n);
    for s in 0..n {
        let mut seen: BTreeSet<usize> = BTreeSet::new();
        let mut stack: Vec<usize> = vec![s];
        seen.insert(s);
        while let Some(u) = stack.pop() {
            for &v in lts.eps[u].iter() {
                if seen.insert(v) {
                    stack.push(v);
                }
            }
        }
        out.push(seen);
    }
    out
}

/// Saturée : `Eps` = ε*, `Obs(a)` = ε* a ε*.
pub fn saturate(lts: &Lts) -> Steps {
    let clo = eps_closure(lts);
    let mut out: Steps = Vec::with_capacity(lts.size());
    for s in 0..lts.size() {
        let mut set: BTreeSet<(Step, usize)> = BTreeSet::new();
        for &u in clo[s].iter() {
            for &v in clo[u].iter() {
                set.insert((Step::Eps, v));
            }
            for &(label, t) in lts.act[u].iter() {
                for &v in clo[t].iter() {
                    set.insert((Step::Obs(label), v));
                }
            }
        }
        out.push(set.into_iter().collect());
    }
    out
}

pub struct Refinement {
    /// Partition à chaque tour ; `rounds[0]` est la partition grossière.
    pub rounds: Vec<Vec<usize>>,
    pub blocks: usize,
}

impl Refinement {
    pub fn part(&self) -> &[usize] {
        self.rounds.last().expect("raffinement toujours non vide")
    }
}

/// Raffinement itératif par signature (label, bloc cible). fend uniquement à
/// l'intérieur des blocs courants : monotonie ⇒ terminaison ⇒ plus grossière.
pub fn refine(steps: &Steps) -> Refinement {
    let n = steps.len();
    let mut part: Vec<usize> = vec![0; n];
    let mut rounds: Vec<Vec<usize>> = vec![part.clone()];
    let mut count = if n == 0 { 0 } else { 1 };
    loop {
        let mut keys: Vec<(usize, Vec<(Step, usize)>)> = Vec::with_capacity(n);
        for s in 0..n {
            let mut sig: Vec<(Step, usize)> = Vec::new();
            for &(a, t) in steps[s].iter() {
                sig.push((a, part[t]));
            }
            sig.sort();
            sig.dedup();
            keys.push((part[s], sig));
        }
        let mut ids: BTreeMap<(usize, Vec<(Step, usize)>), usize> = BTreeMap::new();
        let mut next: Vec<usize> = vec![0; n];
        for s in 0..n {
            let key = keys[s].clone();
            let free = ids.len();
            let id = *ids.entry(key).or_insert(free);
            next[s] = id;
        }
        let new_count = ids.len();
        rounds.push(next.clone());
        part = next;
        if new_count == count {
            break;
        }
        count = new_count;
    }
    Refinement { rounds, blocks: count }
}

pub fn partition(lts: &Lts, mode: Mode) -> (Steps, Refinement) {
    let steps = match mode {
        Mode::Weak => saturate(lts),
        Mode::Strong => raw(lts),
    };
    let refinement = refine(&steps);
    (steps, refinement)
}

/// Certificat : tous les états d'un même bloc ont la même signature
/// (label, bloc cible). La grossièreté vient de la construction du raffinement.
pub fn certificate(steps: &Steps, part: &[usize]) -> Result<usize, String> {
    let mut sig_of_block: BTreeMap<usize, Vec<(Step, usize)>> = BTreeMap::new();
    for s in 0..steps.len() {
        let mut sig: Vec<(Step, usize)> = Vec::new();
        for &(a, t) in steps[s].iter() {
            sig.push((a, part[t]));
        }
        sig.sort();
        sig.dedup();
        if let Some(prev) = sig_of_block.get(&part[s]) {
            if *prev != sig {
                return Err(format!("bloc {} instable : état {}", part[s], s));
            }
        }
        sig_of_block.insert(part[s], sig);
    }
    Ok(sig_of_block.len())
}

#[derive(Clone, Debug)]
pub enum Formula {
    True,
    Diamond(Step, Box<Formula>),
    And(Vec<Formula>),
    Not(Box<Formula>),
}

pub fn show_step(a: Step) -> String {
    match a {
        Step::Eps => "ε".to_string(),
        Step::Obs(Label::Probe { left, right, holds }) => format!("eq({left},{right})={holds}"),
        Step::Obs(Label::Residue { at }) => format!("residu({at})"),
    }
}

pub fn show_formula(f: &Formula) -> String {
    match f {
        Formula::True => "⊤".to_string(),
        Formula::Diamond(a, sub) => format!("⟨⟨{}⟩⟩{}", show_step(*a), show_formula(sub)),
        Formula::And(v) => {
            let parts: Vec<String> = v.iter().map(show_formula).collect();
            format!("({})", parts.join(" ∧ "))
        }
        Formula::Not(sub) => format!("¬({})", show_formula(sub)),
    }
}

/// Premier tour où deux états cessent d'être dans le même bloc.
fn rank(rounds: &[Vec<usize>], s: usize, t: usize) -> Option<usize> {
    for (r, p) in rounds.iter().enumerate() {
        if p[s] != p[t] {
            return Some(r);
        }
    }
    None
}

/// Direction positive : ⟨⟨a⟩⟩ ⋀ ψ(s',t'), vrai en `s`, faux en `t`.
/// Chaque rival `t'` est séparé de `s'` à un rang ≤ r-1 : décroissance stricte.
fn positive(
    steps: &Steps,
    rounds: &[Vec<usize>],
    s: usize,
    t: usize,
    r: usize,
    memo: &mut BTreeMap<(usize, usize), Formula>,
) -> Option<Formula> {
    let prev = &rounds[r - 1];
    for &(a, s2) in steps[s].iter() {
        let target_block = prev[s2];
        let mut rivals: Vec<usize> = Vec::new();
        let mut blocked = false;
        for &(a2, t2) in steps[t].iter() {
            if a2 != a {
                continue;
            }
            if prev[t2] == target_block {
                blocked = true;
                break;
            }
            rivals.push(t2);
        }
        if blocked {
            continue;
        }
        let mut conj: Vec<Formula> = Vec::new();
        for t2 in rivals {
            let sub = witness(steps, rounds, s2, t2, memo)
                .expect("rang strictement décroissant : séparation interne garantie");
            conj.push(sub);
        }
        let body = match conj.len() {
            0 => Formula::True,
            1 => conj.remove(0),
            _ => Formula::And(conj),
        };
        return Some(Formula::Diamond(a, Box::new(body)));
    }
    None
}

fn witness(
    steps: &Steps,
    rounds: &[Vec<usize>],
    s: usize,
    t: usize,
    memo: &mut BTreeMap<(usize, usize), Formula>,
) -> Option<Formula> {
    let r = rank(rounds, s, t)?;
    if let Some(f) = memo.get(&(s, t)) {
        return Some(f.clone());
    }
    let f = match positive(steps, rounds, s, t, r, memo) {
        Some(f) => f,
        None => {
            // La divergence de signature existe dans au moins une direction.
            let dual = positive(steps, rounds, t, s, r, memo)
                .expect("états séparés : au moins une direction divergente");
            Formula::Not(Box::new(dual))
        }
    };
    memo.insert((s, t), f.clone());
    Some(f)
}

/// Témoin de séparation, ou `None` si les états sont bisimilaires.
pub fn distinguish(steps: &Steps, rounds: &[Vec<usize>], s: usize, t: usize) -> Option<Formula> {
    let mut memo: BTreeMap<(usize, usize), Formula> = BTreeMap::new();
    witness(steps, rounds, s, t, &mut memo)
}

/// Traces maximales ε-effacées. Exact uniquement si le LTS est acyclique ;
/// `None` sinon. Réservé aux contrôles moteur et aux petits cas nommés :
/// le critère de T1 reste la bisimulation, pas l'égalité de traces.
pub fn finite_traces(lts: &Lts) -> Option<BTreeSet<Vec<Label>>> {
    if !is_acyclic(lts) {
        return None;
    }
    let mut out: BTreeSet<Vec<Label>> = BTreeSet::new();
    let mut stack: Vec<(usize, Vec<Label>)> = vec![(lts.origin, Vec::new())];
    while let Some((s, tr)) = stack.pop() {
        let mut leaf = true;
        for &t in lts.eps[s].iter() {
            leaf = false;
            stack.push((t, tr.clone()));
        }
        for &(label, t) in lts.act[s].iter() {
            leaf = false;
            let mut next = tr.clone();
            next.push(label);
            stack.push((t, next));
        }
        if leaf {
            out.insert(tr);
        }
    }
    Some(out)
}