//! Unités : les séparateurs sont appris de l'observé, jamais déclarés.

use std::collections::HashSet;

use crate::prior::Prior;

#[derive(Clone)]
pub struct Separators([bool; 256]);

impl Separators {
    pub fn is(&self, b: u8) -> bool {
        self.0[b as usize]
    }

    /// Unités de `s`, avec leur position de départ.
    pub fn units<'a>(&self, s: &'a [u8]) -> Vec<(usize, &'a [u8])> {
        let mut out = Vec::new();
        let mut start = None;
        for (i, &b) in s.iter().enumerate() {
            match (self.is(b), start) {
                (false, None) => start = Some(i),
                (true, Some(a)) => {
                    out.push((a, &s[a..i]));
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(a) = start {
            out.push((a, &s[a..]));
        }
        out
    }

    pub fn trim<'a>(&self, s: &'a [u8]) -> &'a [u8] {
        let first = s.iter().position(|&b| !self.is(b));
        let last = s.iter().rposition(|&b| !self.is(b));
        match (first, last) {
            (Some(a), Some(z)) => &s[a..=z],
            _ => &s[..0],
        }
    }

    /// Une unité qui revient est une cause à effets multiples ;
    /// un octet seul n'intègre rien.
    fn richness(&self, s: &[u8]) -> usize {
        let mut seen = HashSet::new();
        self.units(s)
            .into_iter()
            .filter(|&(_, u)| !seen.insert(u))
            .map(|(_, u)| u.len() - 1)
            .sum()
    }

    pub fn learn(prior: &Prior, s: &[u8]) -> Self {
        let mut count = [0usize; 256];
        for &b in s {
            count[b as usize] += 1;
        }
        let mut candidates: Vec<u8> = (0..=u8::MAX).filter(|&b| count[b as usize] > 1).collect();
        candidates.sort_by_key(|&b| std::cmp::Reverse(count[b as usize]));
        candidates.truncate(48);

        let mut sep = Self([false; 256]);
        let mut best = sep.richness(s);
        loop {
            let mut pick = None;
            for &b in &candidates {
                if sep.is(b) {
                    continue;
                }
                sep.0[b as usize] = true;
                let r = sep.richness(s);
                sep.0[b as usize] = false;
                if r > best {
                    best = r;
                    pick = Some(b);
                }
            }
            match pick {
                Some(b) => sep.0[b as usize] = true,
                None => break,
            }
        }
        sep.attach_punctuation(prior, s, best);
        sep
    }

    /// Un octet toujours accroché en fin d'unité, sans parenté avec
    /// l'intérieur des unités, sépare aussi s'il n'appauvrit rien.
    fn attach_punctuation(&mut self, prior: &Prior, s: &[u8], mut best: usize) {
        let mut interior = [false; 256];
        let mut seen = [false; 256];
        let mut elsewhere = [false; 256];
        for (_, u) in self.units(s) {
            for (i, &b) in u.iter().enumerate() {
                seen[b as usize] = true;
                if u.len() < 2 || i + 1 < u.len() {
                    elsewhere[b as usize] = true;
                }
                if i > 0 && i + 1 < u.len() {
                    interior[b as usize] = true;
                }
            }
        }
        for b in 0..=u8::MAX {
            let k = b as usize;
            if !seen[k] || elsewhere[k] {
                continue;
            }
            if (0..=u8::MAX).any(|c| interior[c as usize] && prior.kin(b, c) <= 2) {
                continue;
            }
            self.0[k] = true;
            let r = self.richness(s);
            if r < best {
                self.0[k] = false;
            } else {
                best = r;
            }
        }
    }
}