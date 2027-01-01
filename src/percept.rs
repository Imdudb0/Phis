//! Primitifs opératoires innés (poids fixes) et mémoire de travail.
use std::cmp::Ordering;

/// Neurone d'égalité (McCulloch-Pitts) : 8 concordances, poids 1, seuil 8.
fn equality_unit(a: u8, b: u8) -> bool {
    let unit = |v: u8, i: u32| -> i32 { if (v >> i) & 1 == 1 { 1 } else { -1 } };
    (0..8).map(|i| unit(a, i) * unit(b, i)).sum::<i32>() >= 8
}

/// `bytes` est PRIVÉ : la recherche ne voit que position + égalité.
#[derive(Default, Clone)]
pub struct Perception {
    bytes: Vec<u8>,
    rows: Vec<Vec<bool>>, // rows[j][i] = égalité(i, j), i < j
    pub complete: bool,   // false => toute conclusion est une conjecture
}

impl Perception {
    pub fn perceive(&mut self, byte: u8) {
        let row = self.bytes.iter().map(|&old| equality_unit(old, byte)).collect();
        self.rows.push(row);
        self.bytes.push(byte);
        self.complete = false;
    }

    pub fn whole(input: &[u8]) -> Self {
        let mut p = Perception::default();
        input.iter().for_each(|&b| p.perceive(b));
        p.complete = true;
        p
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn same(&self, i: usize, j: usize) -> bool {
        match i.cmp(&j) {
            Ordering::Less => self.rows[j][i],
            Ordering::Greater => self.rows[i][j],
            Ordering::Equal => true,
        }
    }

    /// Unique accès aux octets : exprimer un résidu déjà vérifié.
    pub fn express(&self, positions: &[usize]) -> Vec<u8> {
        positions.iter().map(|&i| self.bytes[i]).collect()
    }
}