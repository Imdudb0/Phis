//! O(E) = (ordre des positions, partition d'égalité). Value-blind.
//! Classes canoniques (numérotation de première apparition) : O(E) est
//! littéralement invariant sous permutation d'octets (équivariance §3.4).
//! Construction O(n), pas de matrice O(n²).

use std::collections::HashMap;

#[derive(Clone)]
pub struct Obs {
    /// Zone Trace : le perçu. Les poids appris ne lisent JAMAIS ces octets.
    pub bytes: Vec<u8>,
    /// class[i] = id canonique de la classe d'égalité de E[i].
    pub class: Vec<u32>,
    /// first[c] = position témoin (première apparition) de la classe c.
    pub first: Vec<usize>,
    map: HashMap<u8, u32>,
}

impl Obs {
    /// Sentinelle de classe étrangère pour do(C) mono-classe (P7). Jamais émise.
    pub const FOREIGN: u32 = u32::MAX;

    pub fn new() -> Self {
        Obs { bytes: Vec::new(), class: Vec::new(), first: Vec::new(), map: HashMap::new() }
    }

    pub fn len(&self) -> usize { self.bytes.len() }
    pub fn is_empty(&self) -> bool { self.bytes.is_empty() }
    pub fn classes(&self) -> usize { self.first.len() }

    /// Écriture passive non-abductive (amorçage §4.3). O(1) amorti.
    pub fn push(&mut self, b: u8) {
        let next = self.first.len() as u32;
        let c = *self.map.entry(b).or_insert(next);
        if c == next {
            self.first.push(self.bytes.len());
        }
        self.class.push(c);
        self.bytes.push(b);
    }

    pub fn extend(&mut self, bs: &[u8]) {
        for &b in bs { self.push(b); }
    }

    /// Égalité via primitif (jamais via valeur).
    pub fn eq(&self, i: usize, j: usize) -> bool { self.class[i] == self.class[j] }

    /// Témoin d'une classe : choix libre = même classe seulement (§4.1).
    pub fn witness(&self, c: u32) -> usize { self.first[c as usize] }

    /// Position d'une AUTRE classe (perturbation do(C) aveugle aux valeurs).
    pub fn foreign_pos(&self, i: usize) -> Option<usize> {
        if self.first.len() < 2 { return None; }
        let c = self.class[i] as usize;
        Some(self.first[if c == 0 { 1 } else { 0 }])
    }

    /// Condition nécessaire de tout atome : une égalité entre positions distinctes.
    pub fn has_repeat(&self) -> bool { self.classes() < self.len() }
}

/// Permutation d'alphabet pour le test d'équivariance (§12.3).
pub fn apply_sigma(bs: &[u8], sigma: &[u8; 256]) -> Vec<u8> {
    bs.iter().map(|&b| sigma[b as usize]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivariance_observation() {
        let mut sigma = [0u8; 256];
        for i in 0..256 { sigma[i] = (255 - i) as u8; }
        let bs = b"abracadabra";
        let mut a = Obs::new(); a.extend(bs);
        let mut b = Obs::new(); b.extend(&apply_sigma(bs, &sigma));
        assert_eq!(a.class, b.class); // O(σE) = O(E), pas seulement à étiquetage près
    }

    #[test]
    fn classes_premiere_apparition() {
        let mut o = Obs::new(); o.extend(b"abab");
        assert_eq!(o.class, vec![0, 1, 0, 1]);
        assert_eq!(o.first, vec![0, 1]);
        assert!(o.eq(0, 2));
        assert!(!o.eq(0, 1));
    }
}