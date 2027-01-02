use crate::abduce::{self, Hypothesis};
use crate::percept::Perception;

/// Codage d'un symbole, identique dans x et dans I.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Symbols {
    /// Octet brut : hypothèse nulle « source d'octets ».
    Octet,
    /// Indice dans l'alphabet du percept : nulle « mêmes symboles, au hasard ».
    Own,
}

/// Premières occurrences : l'alphabet vu par l'agent, par égalité seule.
pub fn alphabet(p: &Perception) -> Vec<usize> {
    (0..p.len()).filter(|&i| (0..i).all(|j| !p.same(i, j))).collect()
}

pub fn width(symbols: Symbols, k: usize) -> usize {
    match symbols {
        Symbols::Octet => 8,
        Symbols::Own => k.saturating_sub(1).max(1).ilog2() as usize + 1,
    }
}

fn put(bits: &mut Vec<bool>, v: usize, width: usize) {
    bits.extend((0..width).rev().map(|i| (v >> i) & 1 == 1));
}

fn put_gamma(bits: &mut Vec<bool>, v: usize) {
    let top = v.ilog2() as usize;
    bits.resize(bits.len() + top, false);
    put(bits, v, top + 1);
}

fn get(r: &mut impl Iterator<Item = bool>, width: usize) -> Option<usize> {
    (0..width).try_fold(0usize, |v, _| Some((v << 1) | usize::from(r.next()?)))
}

fn get_gamma(r: &mut impl Iterator<Item = bool>) -> Option<usize> {
    let mut zeros = 0;
    while !r.next()? {
        zeros += 1;
        if zeros >= usize::BITS {
            return None;
        }
    }
    (0..zeros).try_fold(1usize, |v, _| Some((v << 1) | usize::from(r.next()?)))
}

pub fn encode(symbols: Symbols, dict: &[u8], chain: &[Hypothesis], residue: &[u8]) -> Vec<bool> {
    let mut bits = Vec::new();
    let w = width(symbols, dict.len());
    if symbols == Symbols::Own {
        put_gamma(&mut bits, dict.len() + 1);
        dict.iter().for_each(|&b| put(&mut bits, usize::from(b), 8));
    }
    bits.push(!chain.is_empty());
    for (i, h) in chain.iter().enumerate() {
        bits.push(h.fold);
        put_gamma(&mut bits, h.unit);
        put_gamma(&mut bits, h.width - h.unit);
        abduce::sizes(h.unit)
            .enumerate()
            .for_each(|(k, _)| bits.push(h.twist >> k & 1 == 1));
        bits.push(i + 1 < chain.len());
    }
    for &b in residue {
        let v = match symbols {
            Symbols::Octet => usize::from(b),
            Symbols::Own => dict.iter().position(|&c| c == b).expect("I ⊂ alphabet(x)"),
        };
        put(&mut bits, v, w);
    }
    bits
}

pub fn decode(symbols: Symbols, bits: &[bool], n: usize) -> Option<Vec<u8>> {
    let mut r = bits.iter().copied();
    let mut dict = Vec::new();
    if symbols == Symbols::Own {
        for _ in 1..get_gamma(&mut r)? {
            dict.push(get(&mut r, 8)? as u8);
        }
    }
    let mut levels = Vec::new();
    let mut size = n;
    let mut more = r.next()?;
    while more {
        let fold = r.next()?;
        let unit = get_gamma(&mut r)?;
        let span = unit.checked_add(get_gamma(&mut r)?)?;
        if span > size || (fold && span % unit != 0) {
            return None;
        }
        let mut twist = 0u128;
        for (k, _) in abduce::sizes(unit).enumerate() {
            twist |= u128::from(r.next()?) << k;
        }
        if !abduce::twists(unit).contains(&twist) {
            return None;
        }
        let src = Hypothesis { width: span, unit, fold, twist }.sources(size);
        size = src.iter().enumerate().filter(|&(k, &s)| k == s).count();
        levels.push(src);
        more = r.next()?;
    }
    let w = width(symbols, dict.len());
    let mut x = Vec::with_capacity(size);
    for _ in 0..size {
        let v = get(&mut r, w)?;
        x.push(match symbols {
            Symbols::Octet => v as u8,
            Symbols::Own => *dict.get(v)?,
        });
    }
    for src in levels.iter().rev() {
        let mut child = x.into_iter();
        let mut parent: Vec<u8> = Vec::with_capacity(src.len());
        for (k, &s) in src.iter().enumerate() {
            let byte = if s == k { child.next()? } else { parent[s] };
            parent.push(byte);
        }
        x = parent;
    }
    r.next().is_none().then_some(x)
}