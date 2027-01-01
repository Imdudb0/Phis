//! Code autodélimitant de (T, I), conditionnel à n = |x|.
use crate::abduce::{Hypothesis, Local};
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

/// Coût d'un pas : nature (1) + γ(bloc−1) + γ(d) si Shift + continuation (1).
pub fn step_len(h: Hypothesis) -> usize {
    let gamma = |v: usize| 2 * v.ilog2() as usize + 1;
    let shift = match h.local {
        Local::Shift(d) => gamma(d),
        Local::Mirror => 0,
    };
    2 + gamma(h.block - 1) + shift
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

/// Chaîne vide : `residue` est x lui-même (la copie, la tautologie).
pub fn encode(symbols: Symbols, dict: &[u8], chain: &[Hypothesis], residue: &[u8]) -> Vec<bool> {
    let mut bits = Vec::new();
    let w = width(symbols, dict.len());
    if symbols == Symbols::Own {
        put_gamma(&mut bits, dict.len() + 1);
        dict.iter().for_each(|&b| put(&mut bits, usize::from(b), 8));
    }
    bits.push(!chain.is_empty());
    for (i, h) in chain.iter().enumerate() {
        bits.push(h.local == Local::Mirror);
        put_gamma(&mut bits, h.block - 1);
        if let Local::Shift(d) = h.local {
            put_gamma(&mut bits, d);
        }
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

/// Ne reçoit que les bits et n : rien de x ne peut être caché hors du code.
pub fn decode(symbols: Symbols, bits: &[bool], n: usize) -> Option<Vec<u8>> {
    let mut r = bits.iter().copied();
    let mut dict = Vec::new();
    if symbols == Symbols::Own {
        for _ in 1..get_gamma(&mut r)? {
            dict.push(get(&mut r, 8)? as u8);
        }
    }
    let mut chain = Vec::new();
    let mut size = n;
    let mut more = r.next()?;
    while more {
        let mirror = r.next()?;
        let block = get_gamma(&mut r)? + 1;
        let local = if mirror { Local::Mirror } else { Local::Shift(get_gamma(&mut r)?) };
        let keep = match local {
            Local::Shift(d) if d < block => d,
            Local::Mirror => block.div_ceil(2),
            _ => return None,
        };
        if block > size || size % block != 0 {
            return None;
        }
        chain.push((Hypothesis { block, local }, keep));
        size = size / block * keep;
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
    for &(h, keep) in chain.iter().rev() {
        x = x.chunks(keep).flat_map(|c| (0..h.block).map(move |s| c[h.source(s)])).collect();
    }
    r.next().is_none().then_some(x)
}