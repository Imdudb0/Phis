//! Noyau : primitifs, perception, LTS de la méta-remontée.
//!
//! Engagements tenus ici :
//!  * aucune valeur d'octet dans une étiquette observable : uniquement des
//!    positions (primitif 4) et des verdicts d'égalité (primitif 5) ;
//!  * aucun terme de longueur explicite : les bornes sont des positions
//!    (`full` = position de fin exclusive de la perception, comme `hi`),
//!    le biais de recherche est l'ordre implicite des décalages, laissé ouvert
//!    (branchement non déterministe = sur-approximation de toute politique) ;
//!  * sondage intégral d'un décalage candidat : aucune égalité licenciée n'est
//!    escamotée, même après un verdict faux ;
//!  * vérification causale (T1c) : un décalage n'est adopté que si ses égalités
//!    sont vérifiées sur TOUTE la perception (borne `full`), pas seulement sur
//!    la fenêtre courante — l'invariant retenu doit régénérer l'effet perçu ;
//!  * aucun identifiant `gen`, aucune imbrication d'emprunts mutables : les
//!    fonctions libres reçoivent des objets disjoints, les phases sont clonées
//!    avant usage, les valeurs sont extraites avant tout appel.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Étiquettes observables. Volontairement dépourvues d'octets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Label {
    /// Primitif Égalité éprouvée entre deux positions, avec son verdict.
    Probe { left: usize, right: usize, holds: bool },
    /// Primitif Position : position déclarée irréductible interne (résidu vérifié).
    Residue { at: usize },
}

/// Un pas du LTS : soit interne (ε), soit observable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    Eps,
    Obs(Label),
}

/// Configuration de la remontée. Sert d'étiquette d'état (documentation des
/// certificats) et de clé d'internage. Ne contient aucun octet.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    /// Choix interne d'un décalage candidat non encore falsifié.
    Choose { lo: usize, hi: usize, full: usize, tried: Vec<bool> },
    /// Sondage des égalités licenciées par le décalage, curseur de position.
    /// Le sondage court jusqu'à la borne `full` (perception entière).
    /// `ok` = conjonction des verdicts déjà obtenus (sondage intégral).
    Probe { lo: usize, hi: usize, full: usize, tried: Vec<bool>, shift: usize, cursor: usize, ok: bool },
    /// Émission du résidu vérifié : plus aucun décalage adoptable.
    Emit { lo: usize, hi: usize, cursor: usize },
    /// Terminaison.
    Done,
    /// État silencieux intercalé (bégaiement) ou état de LTS construit à la main.
    Silent,
}

#[derive(Clone, Debug)]
pub struct Lts {
    pub origin: usize,
    pub eps: Vec<Vec<usize>>,
    pub act: Vec<Vec<(Label, usize)>>,
    pub tag: Vec<Phase>,
}

impl Lts {
    pub fn new() -> Lts {
        Lts { origin: 0, eps: Vec::new(), act: Vec::new(), tag: Vec::new() }
    }
    pub fn size(&self) -> usize {
        self.tag.len()
    }
}

impl Default for Lts {
    fn default() -> Lts {
        Lts::new()
    }
}

/// Crée un état neuf (jamais de fusion).
pub fn fresh(lts: &mut Lts, phase: Phase) -> usize {
    let id = lts.tag.len();
    lts.tag.push(phase);
    lts.eps.push(Vec::new());
    lts.act.push(Vec::new());
    id
}

/// Crée ou réutilise un état selon sa configuration.
pub fn intern(seen: &mut BTreeMap<Phase, usize>, lts: &mut Lts, phase: Phase) -> usize {
    if let Some(&id) = seen.get(&phase) {
        return id;
    }
    let id = fresh(lts, phase.clone());
    seen.insert(phase, id);
    id
}

pub fn link_eps(lts: &mut Lts, from: usize, to: usize) {
    if !lts.eps[from].contains(&to) {
        lts.eps[from].push(to);
    }
}

pub fn link_act(lts: &mut Lts, from: usize, label: Label, to: usize) {
    let edge = (label, to);
    if !lts.act[from].contains(&edge) {
        lts.act[from].push(edge);
    }
}

/// Ajoute une transition vers une configuration, et met l'état au travail.
fn reach(
    lts: &mut Lts,
    seen: &mut BTreeMap<Phase, usize>,
    work: &mut BTreeSet<usize>,
    expanded: &BTreeSet<usize>,
    from: usize,
    step: Step,
    phase: Phase,
) {
    let to = intern(seen, lts, phase);
    match step {
        Step::Eps => link_eps(lts, from, to),
        Step::Obs(label) => link_act(lts, from, label, to),
    }
    if !expanded.contains(&to) {
        work.insert(to);
    }
}

/// Développe un état. Lecture de la phase par clone : aucun emprunt de `lts`
/// n'est vivant pendant les appels qui le mutent.
fn expand(
    bytes: &[u8],
    s: usize,
    lts: &mut Lts,
    seen: &mut BTreeMap<Phase, usize>,
    work: &mut BTreeSet<usize>,
    expanded: &mut BTreeSet<usize>,
) {
    expanded.insert(s);
    let phase = lts.tag[s].clone();
    match phase {
        Phase::Done | Phase::Silent => {}

        Phase::Choose { lo, hi, full, tried } => {
            let width = hi - lo;
            let mut offered = false;
            for shift in 1..width {
                if tried[shift] {
                    continue;
                }
                offered = true;
                let next = Phase::Probe {
                    lo,
                    hi,
                    full,
                    tried: tried.clone(),
                    shift,
                    cursor: lo,
                    ok: true,
                };
                // Le choix du décalage est un acte interne : ε.
                reach(lts, seen, work, expanded, s, Step::Eps, next);
            }
            if !offered {
                // Plus rien d'interne n'est réductible : exposition du résidu.
                let next = Phase::Emit { lo, hi, cursor: lo };
                reach(lts, seen, work, expanded, s, Step::Eps, next);
            }
        }

        Phase::Probe { lo, hi, full, tried, shift, cursor, ok } => {
            if cursor + shift >= full {
                if ok {
                    // Adoption : le décalage est une période GLOBALE vérifiée.
                    // L'invariant est la fenêtre [lo, lo+shift) ; on y redescend,
                    // mais toute adoption future sera re-vérifiée sur `full`.
                    let next = Phase::Choose { lo, hi: lo + shift, full, tried: vec![false; shift] };
                    reach(lts, seen, work, expanded, s, Step::Eps, next);
                } else {
                    // Falsification : le décalage est écarté, choix interne suivant.
                    let mut marked = tried;
                    marked[shift] = true;
                    let next = Phase::Choose { lo, hi, full, tried: marked };
                    reach(lts, seen, work, expanded, s, Step::Eps, next);
                }
            } else {
                let left = cursor;
                let right = cursor + shift;
                let holds = bytes[left] == bytes[right];
                // Sondage intégral : on avance même si le verdict est faux.
                // Le curseur peut dépasser `hi` : c'est voulu (cause globale).
                let next = Phase::Probe {
                    lo,
                    hi,
                    full,
                    tried,
                    shift,
                    cursor: cursor + 1,
                    ok: ok && holds,
                };
                let label = Label::Probe { left, right, holds };
                reach(lts, seen, work, expanded, s, Step::Obs(label), next);
            }
        }

        Phase::Emit { lo, hi, cursor } => {
            if cursor >= hi {
                reach(lts, seen, work, expanded, s, Step::Eps, Phase::Done);
            } else {
                let next = Phase::Emit { lo, hi, cursor: cursor + 1 };
                let label = Label::Residue { at: cursor };
                reach(lts, seen, work, expanded, s, Step::Obs(label), next);
            }
        }
    }
}

/// Méta-remontée d'une perception complète en LTS de primitifs.
///
/// Ontologie : la perception est l'état final d'une transformation homogène
/// (translation de positions) appliquée à un invariant (fenêtre résiduelle).
/// Expliquer = remonter jusqu'à ce qu'aucun décalage ne soit adoptable,
/// chaque adoption étant vérifiée contre l'effet entier.
pub fn ascent(bytes: &[u8]) -> Lts {
    let mut lts = Lts::new();
    let mut seen: BTreeMap<Phase, usize> = BTreeMap::new();
    let mut work: BTreeSet<usize> = BTreeSet::new();
    let mut expanded: BTreeSet<usize> = BTreeSet::new();

    let n = bytes.len();
    let root = Phase::Choose { lo: 0, hi: n, full: n, tried: vec![false; n] };
    let origin = intern(&mut seen, &mut lts, root);
    lts.origin = origin;
    work.insert(origin);

    while let Some(s) = work.iter().next().copied() {
        work.remove(&s);
        if expanded.contains(&s) {
            continue;
        }
        expand(bytes, s, &mut lts, &mut seen, &mut work, &mut expanded);
    }
    lts
}

/// Intercale `k` pas silencieux avant chaque transition. Préserve la
/// bisimulation faible, casse la forte : c'est le contrôle d'ε-abstraction.
pub fn stuttered(src: &Lts, k: usize) -> Lts {
    let mut out = Lts::new();
    for phase in src.tag.iter() {
        fresh(&mut out, phase.clone());
    }
    out.origin = src.origin;
    for s in 0..src.size() {
        for &t in src.eps[s].iter() {
            chain(&mut out, s, Step::Eps, t, k);
        }
        for &(label, t) in src.act[s].iter() {
            chain(&mut out, s, Step::Obs(label), t, k);
        }
    }
    out
}

fn chain(out: &mut Lts, from: usize, step: Step, to: usize, k: usize) {
    let mut cur = from;
    for _ in 0..k {
        let mid = fresh(out, Phase::Silent);
        link_eps(out, cur, mid);
        cur = mid;
    }
    match step {
        Step::Eps => link_eps(out, cur, to),
        Step::Obs(label) => link_act(out, cur, label, to),
    }
}

/// Union disjointe. L'`origin` du résultat n'a pas de sens : utiliser les
/// origines retournées, dans l'ordre des parties.
pub fn disjoint_union(parts: &[&Lts]) -> (Lts, Vec<usize>) {
    let mut out = Lts::new();
    let mut origins: Vec<usize> = Vec::new();
    for part in parts.iter() {
        let base = out.size();
        for phase in part.tag.iter() {
            fresh(&mut out, phase.clone());
        }
        for s in 0..part.size() {
            for &t in part.eps[s].iter() {
                link_eps(&mut out, base + s, base + t);
            }
            for &(label, t) in part.act[s].iter() {
                link_act(&mut out, base + s, label, base + t);
            }
        }
        origins.push(base + part.origin);
    }
    (out, origins)
}

/// Détection de cycle par DFS itératif explicite (couleurs), sans récursion.
pub fn is_acyclic(lts: &Lts) -> bool {
    let n = lts.size();
    let mut color: Vec<u8> = vec![0; n]; // 0 blanc, 1 gris, 2 noir
    for root in 0..n {
        if color[root] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, bool)> = vec![(root, false)];
        while let Some((u, closing)) = stack.pop() {
            if closing {
                color[u] = 2;
                continue;
            }
            if color[u] == 1 {
                return false; // retour vers un ancêtre gris
            }
            if color[u] == 2 {
                continue;
            }
            color[u] = 1;
            stack.push((u, true));
            for &v in lts.eps[u].iter() {
                if color[v] != 2 {
                    stack.push((v, false));
                }
            }
            for &(_, v) in lts.act[s_of(u)].iter() {
                if color[v] != 2 {
                    stack.push((v, false));
                }
            }
        }
    }
    true
}