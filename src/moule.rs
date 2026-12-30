//! Langage de Moules (inné, gelé) : règles relationnelles engendrées par
//! position + égalité. Portée ≥ 2 (§6.2). Jamais de table par position.
//! Les liaisons sont recalculées par projection sur la trace (§6.3).

/// Loi universelle sur portée engendrée. `w(t)` = témoin direct de t.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Law {
    /// Période : w(t) = t - p. Chaîne décroissante → base → C.
    Period { p: usize },
    /// Miroir : w(t) = axis2 - t (axe en demi-positions, palindromes).
    Mirror { axis2: usize },
    /// Jointure d'égalité existentielle (copie de bloc) : w(t) = src + (t - start).
    Copy { src: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegKind {
    Law(Law),
    /// Vide certifié : composante légitime (§6.7), certifiée par le juge, pas par le proposeur.
    Void,
}

#[derive(Clone, Copy, Debug)]
pub struct Segment { pub start: usize, pub end: usize, pub kind: SegKind }

/// Moule composite : partition de P_E (règles + segments certifiés-vide).
#[derive(Clone, Debug, Default)]
pub struct Moule { pub segs: Vec<Segment> }

/// Conclusion unique (C, M). split = |P_R| ; C ⊆ P_R pointé, trié strict.
#[derive(Clone, Debug)]
pub struct Conclusion { pub split: usize, pub c: Vec<usize>, pub moule: Moule }

impl Law {
    /// Témoin direct de t sous la loi, segment démarrant en s. None = liaison invalide.
    pub fn witness(self, s: usize, t: usize, n: usize) -> Option<usize> {
        match self {
            Law::Period { p } => {
                if p == 0 || t < p { return None; }
                Some(t - p)
            }
            Law::Mirror { axis2 } => {
                if axis2 < t { return None; }
                let w = axis2 - t;
                if w == t || w >= n { return None; }
                Some(w)
            }
            Law::Copy { src } => {
                let w = src + (t - s);
                if w == t || w >= n { return None; } // non-identité
                Some(w)
            }
        }
    }

    /// Loi universelle de période : la portée s'élargit avec le flux (§3.2, §6.6).
    pub fn open_ended(self) -> bool { matches!(self, Law::Period { .. }) }
}

/// Rang = slots bindables occupés : bindings C + atomes de liaison (P6).
pub fn rank(con: &Conclusion) -> usize {
    let mut r = con.c.len();
    for s in &con.moule.segs {
        if let SegKind::Law(_) = s.kind { r += s.end - s.start; }
    }
    r
}