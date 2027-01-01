//! T3 — Ambiguïté introspective.
//! Concept « ambiguïté » = état opérationnel où la sélection MDL ne peut trancher
//! entre >= 2 causes optimales non-équivalentes (quotient par position + égalité).
//! Signature interne = multiplicité de ces causes. Lien phrase <-> définition
//! paraphrasée = même signature, octets DISJOINTS (ancrage bisimulation T1, pas lexical).
//! Limite assumée : ceci ancre opérationnellement un concept, ne comprend pas le langage.

use crate::bisim::{certificate, distinguish, partition, show_formula, Mode};
use crate::core::{ascent, disjoint_union, Lts};
use crate::t2::{
    body_cost, build_desc, frame_cost, mismatch_positions, raw_cost, replay, Alphabet, Desc,
};
use std::collections::BTreeSet;

/// Renommage canonique par première occurrence (orbite injective).
/// Représentant canonique de la classe de bisimulation faible (théorème T1,
/// re-vérifié par le moteur réel dans le harnais de test).
pub fn orbit_key(w: &[u8]) -> Vec<usize> {
    let mut first: Vec<Option<usize>> = vec![None; 256];
    let mut next = 0usize;
    let mut key: Vec<usize> = Vec::with_capacity(w.len());
    for &v in w {
        let idx = v as usize;
        let id = match first[idx] {
            Some(id) => id,
            None => {
                let id = next;
                first[idx] = Some(id);
                next += 1;
                id
            }
        };
        key.push(id);
    }
    key
}

/// Clé canonique d'une cause : orbite de l'invariant + (position, orbite de la valeur)
/// pour chaque patch. Fondée uniquement sur position + égalité.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CauseKey {
    pub inv: Vec<usize>,
    pub patches: Vec<(usize, usize)>,
}

pub fn cause_key(desc: &Desc) -> CauseKey {
    let d = desc.inv.len();
    let mut combined: Vec<u8> = desc.inv.clone();
    for &(_, v) in &desc.patches {
        combined.push(v);
    }
    let ok = orbit_key(&combined);
    let inv = ok[..d].to_vec();
    let patches = desc
        .patches
        .iter()
        .enumerate()
        .map(|(j, &(i, _))| (i, ok[d + j]))
        .collect();
    CauseKey { inv, patches }
}

#[derive(Clone, Debug)]
pub struct Cause {
    pub desc: Desc,
    pub cost: usize,
}

/// TOUTES les explications optimales (argmin du coût sur d), pas seulement la première.
/// Chaque cause doit régénérer l'effet (garde-fou sémantique T1).
pub fn optimal_causes(x: &[u8], alpha: Alphabet) -> Result<Vec<Cause>, String> {
    alpha.check_word(x)?;
    let n = x.len();
    let frame = frame_cost(n);
    let ds: Vec<usize> = if n == 0 { vec![0] } else { (1..=n).collect() };
    let mut best = usize::MAX;
    let mut costs: Vec<(usize, usize)> = Vec::with_capacity(ds.len());
    for d in ds {
        let mm = mismatch_positions(x, d);
        let c = frame + body_cost(d, &mm, alpha);
        if c < best {
            best = c;
        }
        costs.push((c, d));
    }
    let mut out: Vec<Cause> = Vec::new();
    for (c, d) in costs {
        if c == best {
            let desc = build_desc(x, d);
            let regen = replay(n, &desc, alpha)?;
            if regen != x {
                return Err(format!("cause non génératrice d={d}"));
            }
            out.push(Cause { desc, cost: c });
        }
    }
    if out.is_empty() {
        return Err("aucune cause optimale".to_string());
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct Signature {
    pub explained: bool,
    pub multiplicity: usize,
    pub cost: usize,
    pub raw: usize,
    pub optimal_d: Vec<usize>,
    pub causes: Vec<CauseKey>, // triées, distinctes (quotient par les primitifs)
}

pub fn signature(x: &[u8], alpha: Alphabet) -> Result<Signature, String> {
    let causes = optimal_causes(x, alpha)?;
    let raw = raw_cost(x.len(), alpha);
    let cost = causes[0].cost;
    let explained = cost < raw;
    let mut set: BTreeSet<CauseKey> = BTreeSet::new();
    let mut optimal_d: Vec<usize> = Vec::new();
    for c in &causes {
        set.insert(cause_key(&c.desc));
        optimal_d.push(c.desc.inv.len());
    }
    let keys: Vec<CauseKey> = set.into_iter().collect();
    let multiplicity = keys.len();
    Ok(Signature { explained, multiplicity, cost, raw, optimal_d, causes: keys })
}

/// Verdict d'ambiguïté : explication ACCEPTÉE et multiplicité de causes non-équivalentes.
/// Un ex æquo irréductible (coût >= brut) n'est pas ambigu : aucune explication acceptée.
pub fn ambiguous(s: &Signature) -> bool {
    s.explained && s.multiplicity >= 2
}

/// Signature de concept = l'invariant opérationnel (expliqué, multiplicité).
pub fn concept_sig(s: &Signature) -> (bool, usize) {
    (s.explained, s.multiplicity)
}

/// Lien de concept : même invariant opérationnel, multiplicité >= 2.
pub fn concept_link(a: &Signature, b: &Signature) -> bool {
    a.explained && b.explained && a.multiplicity >= 2 && a.multiplicity == b.multiplicity
}

/// Lien de paraphrase : mêmes classes de causes (identité structurelle fine).
pub fn paraphrase_link(a: &Signature, b: &Signature) -> bool {
    a.explained && b.explained && a.causes == b.causes
}

/// Recouvrement lexical = nombre d'octets communs.
pub fn lexical_overlap(a: &[u8], b: &[u8]) -> usize {
    let sa: BTreeSet<u8> = a.iter().copied().collect();
    let sb: BTreeSet<u8> = b.iter().copied().collect();
    sa.intersection(&sb).count()
}

pub fn nonlexical_concept_link(x: &[u8], y: &[u8], alpha: Alphabet) -> Result<bool, String> {
    let sx = signature(x, alpha)?;
    let sy = signature(y, alpha)?;
    Ok(lexical_overlap(x, y) == 0 && concept_link(&sx, &sy))
}

pub fn nonlexical_paraphrase_link(x: &[u8], y: &[u8], alpha: Alphabet) -> Result<bool, String> {
    let sx = signature(x, alpha)?;
    let sy = signature(y, alpha)?;
    Ok(lexical_overlap(x, y) == 0 && paraphrase_link(&sx, &sy))
}

/// Bisimulation faible des invariants via le moteur RÉEL (ancrage, pas seulement orbite).
pub fn invariant_bisimilar(a: &[u8], b: &[u8]) -> Result<bool, String> {
    let la = ascent(a);
    let lb = ascent(b);
    let refs: Vec<&Lts> = vec![&la, &lb];
    let (union, origins) = disjoint_union(&refs);
    let (steps, refn) = partition(&union, Mode::Weak);
    certificate(&steps, refn.part())?;
    Ok(refn.part()[origins[0]] == refn.part()[origins[1]])
}

/// Témoin HML de séparation de deux invariants (None si bisimilaires).
pub fn invariant_witness(a: &[u8], b: &[u8]) -> Result<Option<String>, String> {
    let la = ascent(a);
    let lb = ascent(b);
    let refs: Vec<&Lts> = vec![&la, &lb];
    let (union, origins) = disjoint_union(&refs);
    let (steps, refn) = partition(&union, Mode::Weak);
    certificate(&steps, refn.part())?;
    let f = distinguish(&steps, &refn.rounds, origins[0], origins[1]);
    Ok(f.map(|f| show_formula(&f)))
}