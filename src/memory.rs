//! D'où vient M : généraliser une égalité, cette fois entre deux percepts.
use crate::multi::Signature;
use std::collections::{BTreeMap, BTreeSet};

type Word = Vec<u8>;
type Frame = (Word, Word); // (ce qui précède le trou, ce qui le suit)
type Frames = BTreeSet<Frame>;

/// Jusqu'où une égalité se généralise depuis un bord.
fn reach<'a>(a: impl Iterator<Item = &'a u8>, b: impl Iterator<Item = &'a u8>) -> usize {
    a.zip(b).take_while(|(x, y)| x == y).count() // `==` équivaut à equality_unit
}

/// p = g·u·d et q = g·v·d : le cadre (g, d) reste, u et v commutent.
fn frame(p: &[u8], q: &[u8]) -> Option<Frame> {
    let g = reach(p.iter(), q.iter());
    let d = reach(p[g..].iter().rev(), q[g..].iter().rev());
    let hole = p.len().min(q.len()) - g - d;
    (g + d > 0 && hole >= 2).then(|| (p[..g].to_vec(), p[p.len() - d..].to_vec()))
}

/// Ce qui remplit le cadre dans x, si x y entre.
fn filler<'a>(x: &'a [u8], (g, d): &Frame) -> Option<&'a [u8]> {
    (x.len() >= g.len() + d.len() + 2 && x.starts_with(g) && x.ends_with(d))
        .then(|| &x[g.len()..x.len() - d.len()])
}

#[derive(Default)]
pub struct Memory {
    words: BTreeMap<Frame, BTreeSet<Word>>,
    frames: BTreeMap<Word, Frames>,
}

impl Memory {
    pub fn of(experience: &[&str]) -> Memory {
        let mut found = Frames::new();
        for (i, p) in experience.iter().enumerate() {
            let rest = experience[i + 1..].iter();
            found.extend(rest.filter_map(|q| frame(p.as_bytes(), q.as_bytes())));
        }
        let mut m = Memory::default();
        for f in found {
            for x in experience {
                if let Some(u) = filler(x.as_bytes(), &f) {
                    m.words.entry(f.clone()).or_default().insert(u.to_vec());
                    m.frames.entry(u.to_vec()).or_default().insert(f.clone());
                }
            }
        }
        m
    }

    /// Nombre de causes de u lu dans le cadre f.
    fn readings(&self, f: &Frame, u: &[u8]) -> usize {
        let mut mine = self.frames.get(u).cloned().unwrap_or_default();
        mine.insert(f.clone());
        // Un témoin partage avec u le cadre courant et au moins un autre.
        let shared: BTreeSet<Frames> = self.words[f]
            .iter()
            .filter(|v| v.as_slice() != u)
            .map(|v| &mine & &self.frames[v])
            .filter(|s| s.len() >= 2)
            .collect();
        let tops = shared
            .iter()
            .filter(|&s| !shared.iter().any(|t| t != s && s.is_subset(t)));
        // Deux familles n'en font qu'une si un tiers habite leurs cadres propres.
        let bridged = |a: &Frames, b: &Frames| {
            let (only_a, only_b) = (a - b, b - a);
            self.frames.iter().any(|(w, c)| {
                w.as_slice() != u && !c.is_disjoint(&only_a) && !c.is_disjoint(&only_b)
            })
        };
        let mut groups: Vec<Vec<&Frames>> = Vec::new();
        for s in tops {
            let (linked, mut rest): (Vec<_>, Vec<_>) = groups
                .into_iter()
                .partition(|g| g.iter().any(|&t| bridged(s, t)));
            let mut merged: Vec<&Frames> = linked.into_iter().flatten().collect();
            merged.push(s);
            rest.push(merged);
            groups = rest;
        }
        groups.len()
    }

    /// M est figée : x n'y entre pas pendant sa lecture.
    pub fn read(&self, x: &str) -> Signature {
        let most = self
            .words
            .keys()
            .filter_map(|f| filler(x.as_bytes(), f).map(|u| self.readings(f, u)))
            .max();
        match most {
            None | Some(0) => Signature::Irreducible,
            Some(1) => Signature::Unique,
            _ => Signature::Multiple,
        }
    }
}

const EXPERIENCE: &[&str] = &[
    "Il casse la glace.", "Il casse la vitre.", "Il casse la tasse.",
    "Le froid la glace.", "Le froid la réveille.",
    "La petite brise la vitre.", "La petite brise la réveille.",
    "La petite casse la vitre.", "La petite casse la tasse.",
    "Marie a vu un juge.", "Marie a vu un melon.",
    "Marie a mangé un melon.", "Marie a mangé un kiwi.",
    "Un juge plaide.", "Un avocat plaide.",
    "Paul a mangé un avocat.", "Paul a mangé un melon.",
    "Jean suit un homme à pied.", "Jean suit un homme à lunettes.",
    "Jean suit un homme en voiture.",
    "Paul court à pied.", "Paul court avec des jumelles.",
    "Paul court à l'aide d'une carte.",
    "Un homme à lunettes entre.", "Un homme avec des jumelles entre.",
    "Un homme à moustache entre.",
];

pub fn run() -> bool {
    use Signature::{Multiple as M, Unique as U};
    let cases = [
        ("La petite brise la glace.", M),
        ("La petite casse la glace.", U),
        ("Marie a vu un avocat.", M),
        ("Marie a mangé un avocat.", U),
        ("Jean suit un homme avec des jumelles.", M),
        ("Jean suit un homme à l'aide d'une carte.", U),
    ];
    let memory = Memory::of(EXPERIENCE);
    let mut go = true;
    println!("M tirée de {} percepts, phrases de test absentes", EXPERIENCE.len());
    for (x, want) in cases {
        assert!(!EXPERIENCE.contains(&x));
        let got = memory.read(x);
        go &= got == want;
        println!("  [{}] {got:?} : {x}", if got == want { "OK" } else { "KO" });
    }
    println!("Limites");
    let mut more = EXPERIENCE.to_vec();
    more.push("Paul a mangé un juge.");
    let x = "Marie a vu un avocat.";
    println!("  une exception ajoutée   : {:?} : {x}", Memory::of(&more).read(x));
    let fewer: Vec<&str> = EXPERIENCE
        .iter()
        .copied()
        .filter(|&s| s != "Jean suit un homme en voiture.")
        .collect();
    let x = "Jean suit un homme avec des jumelles.";
    println!("  sans « en voiture »     : {:?} : {x}", Memory::of(&fewer).read(x));
    go
}