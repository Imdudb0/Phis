//! Méta-a-priori : tout l'inné vient d'une observation, 0x00..=0xFF en ordre.

pub struct Prior {
    rank: [u8; 256],
    at: [u8; 256],
}

impl Prior {
    /// La genèse : les 256 valeurs d'un octet, en ordre.
    pub fn genesis() -> Self {
        let mut seq = [0u8; 256];
        for (i, b) in seq.iter_mut().enumerate() {
            *b = i as u8;
        }
        Self::observe(&seq)
    }

    /// L'ordre est appris, pas câblé. `seq` est une permutation des octets.
    pub fn observe(seq: &[u8; 256]) -> Self {
        let mut rank = [0u8; 256];
        for (i, &b) in seq.iter().enumerate() {
            rank[b as usize] = i as u8;
        }
        Self { rank, at: *seq }
    }

    /// Déplacement signé minimal de `a` vers `b`, dans [-128, 127].
    pub fn delta(&self, a: u8, b: u8) -> i16 {
        i16::from(self.rank[b as usize].wrapping_sub(self.rank[a as usize]) as i8)
    }

    /// Octet atteint depuis `a` après `d` pas de succession (cyclique).
    pub fn shift(&self, a: u8, d: i16) -> u8 {
        self.at[self.rank[a as usize].wrapping_add(d as u8) as usize]
    }

    /// Parenté (non cyclique) : les voisins de genèse sont apparentés.
    pub fn kin(&self, a: u8, b: u8) -> u16 {
        u16::from(self.rank[a as usize].abs_diff(self.rank[b as usize]))
    }
}

/// Force d'une relation : l'identité est pleine, le déplacement l'affaiblit.
pub fn weight(d: i16) -> f64 {
    1.0 / (1.0 + f64::from(d.unsigned_abs()))
}

/// Richesse intégrée de `n` octets causés d'un bloc : tous les sous-liens
/// qu'il contient. Le tout dépasse la somme des parties.
pub fn integration(n: usize) -> f64 {
    (n * (n + 1) / 2) as f64
}