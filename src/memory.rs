use crate::multi::Signature;
use crate::percept::Perception;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

type Unit = usize;
type Class = BTreeSet<Unit>;
type Reading = Vec<Option<usize>>;

#[derive(Default)]
pub struct Memory {
    stream: Perception,
    lines: Vec<Range<usize>>,
}

impl Memory {
    pub fn hear(&mut self, line: &[u8]) {
        if line.is_empty() {
            return;
        }
        let start = self.stream.len();
        line.iter().for_each(|&b| self.stream.perceive(b));
        self.lines.push(start..self.stream.len());
    }

    pub fn read(&self, line: &[u8]) -> Signature {
        let Some(stop) = self.lines.first().map(|l| l.end - 1) else {
            return Signature::Irreducible;
        };
        let mut p = self.stream.clone();
        let start = p.len();
        line.iter().for_each(|&b| p.perceive(b));
        let mut spans = self.lines.clone();
        spans.push(start..p.len());
        // T2.6 : terminateur = octet final invariant de la mémoire.
        if self.lines.iter().all(|l| p.same(l.end - 1, stop)) {
            for l in &mut spans {
                if l.start < l.end && p.same(l.end - 1, stop) {
                    l.end -= 1;
                }
            }
        }
        let Some(sep) = joiner(&p, &spans[..self.lines.len()]) else {
            return Signature::Irreducible;
        };
        let words = units(&p, &spans, sep);
        let (past, now) = words.split_at(self.lines.len());
        match readings(past, &now[0]) {
            0 => Signature::Irreducible,
            1 => Signature::Unique,
            _ => Signature::Multiple,
        }
    }
}

/// T2.6 : le joncteur est l'unique octet présent dans toute ligne,
/// jamais au bord, jamais doublé. Plusieurs survivants => indécidé.
fn joiner(p: &Perception, lines: &[Range<usize>]) -> Option<usize> {
    let mut found: Vec<usize> = Vec::new();
    for s in lines.first()?.clone() {
        let holds = lines.iter().all(|l| {
            let at = |i: usize| p.same(i, s);
            l.clone().any(|i| at(i))
                && !at(l.start)
                && !at(l.end - 1)
                && (l.start + 1..l.end).all(|i| !(at(i - 1) && at(i)))
        });
        if holds && !found.iter().any(|&f| p.same(f, s)) {
            found.push(s);
        }
    }
    match found[..] {
        [s] => Some(s),
        _ => None,
    }
}

/// Identité d'une unité : position et égalité seulement.
fn intern(p: &Perception, vocab: &mut Vec<Range<usize>>, w: Range<usize>) -> Unit {
    let found = vocab.iter().position(|v| {
        v.len() == w.len() && v.clone().zip(w.clone()).all(|(i, j)| p.same(i, j))
    });
    found.unwrap_or_else(|| {
        vocab.push(w.clone());
        vocab.len() - 1
    })
}

fn units(p: &Perception, lines: &[Range<usize>], sep: usize) -> Vec<Vec<Unit>> {
    let mut vocab = Vec::new();
    lines
        .iter()
        .map(|l| {
            let mut words = Vec::new();
            let mut start = l.start;
            for i in l.start..=l.end {
                if i == l.end || p.same(i, sep) {
                    if start < i {
                        words.push(intern(p, &mut vocab, start..i));
                    }
                    start = i + 1;
                }
            }
            words
        })
        .collect()
}

/// T2.7 : cadre (gauche, droite) -> unités attestées dans le trou.
fn frames(past: &[Vec<Unit>]) -> BTreeMap<(&[Unit], &[Unit]), Class> {
    let mut table: BTreeMap<(&[Unit], &[Unit]), Class> = BTreeMap::new();
    for m in past {
        for i in 0..m.len() {
            table.entry((&m[..i], &m[i + 1..])).or_default().insert(m[i]);
        }
    }
    table
}

/// Sens de w : composantes connexes de ses substituts, w retiré.
fn senses<'a>(classes: impl Iterator<Item = &'a Class>, w: Unit) -> Vec<Class> {
    let mut groups: Vec<Class> = Vec::new();
    for class in classes.filter(|c| c.len() >= 2 && c.contains(&w)) {
        let mut g: Class = class.iter().copied().filter(|&y| y != w).collect();
        groups.retain(|h| {
            let apart = h.is_disjoint(&g);
            if !apart {
                g.extend(h.iter().copied());
            }
            apart
        });
        groups.push(g);
    }
    groups
}

/// T2.8 : nombre d'explications maximales de x par la mémoire.
fn readings(past: &[Vec<Unit>], x: &[Unit]) -> usize {
    let table = frames(past);
    let uses: Vec<Vec<Class>> = x.iter().map(|&w| senses(table.values(), w)).collect();
    let mut all: BTreeSet<Reading> = BTreeSet::new();
    for m in past.iter().filter(|m| m.len() == x.len()) {
        let mut partial: Vec<Reading> = vec![Vec::new()];
        for i in 0..x.len() {
            let slot = &table[&(&m[..i], &m[i + 1..])];
            let mut options: Vec<Option<usize>> = (0..uses[i].len())
                .filter(|&k| !uses[i][k].is_disjoint(slot))
                .map(Some)
                .collect();
            if options.is_empty() && m[i] == x[i] {
                options.push(None);
            }
            partial = partial
                .iter()
                .flat_map(|r| options.iter().map(move |&o| [r.as_slice(), &[o]].concat()))
                .collect();
        }
        all.extend(partial);
    }
    // Une lecture qui ne dit rien de plus qu'une autre n'est pas une autre cause.
    let covered = |a: &Reading, b: &Reading| a.iter().zip(b).all(|(u, v)| u.is_none() || u == v);
    all.iter()
        .filter(|&a| !all.iter().any(|b| a != b && covered(a, b)))
        .count()
}