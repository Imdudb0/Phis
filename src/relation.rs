//! L'unique hypothèse élémentaire : « l'effet en p a la valeur perçue auparavant en g(p) »,
//! où g est une isométrie du treillis. C'est la géométrie de la matrice, pas une bibliothèque.

use std::fmt;

use crate::memory::{ABSENT, Grid};

const D4: [[i32; 4]; 8] = [
    [1, 0, 0, 1],
    [1, 0, 0, -1],
    [-1, 0, 0, 1],
    [-1, 0, 0, -1],
    [0, 1, 1, 0],
    [0, -1, -1, 0],
    [0, 1, -1, 0],
    [0, -1, 1, 0],
];

/// g(p) = D4[o]·p + (tr, tc)
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Relation {
    pub o: u8,
    pub tr: i32,
    pub tc: i32,
}

/// Distance maximale entre un effet et sa cause.
#[derive(Clone, Copy)]
pub struct Reach {
    pub r: i32,
    pub c: i32,
}

/// Ordre de lecture : une cause précède son effet.
#[inline]
pub fn before(q: (i32, i32), p: (i32, i32)) -> bool {
    q.0 < p.0 || (q.0 == p.0 && q.1 < p.1)
}

impl Reach {
    #[inline]
    pub fn allows(&self, p: (i32, i32), q: (i32, i32)) -> bool {
        before(q, p) && (p.0 - q.0).abs() <= self.r && (p.1 - q.1).abs() <= self.c
    }
}

impl Relation {
    #[inline]
    fn rotate(o: u8, p: (i32, i32)) -> (i32, i32) {
        let m = D4[o as usize];
        (m[0] * p.0 + m[1] * p.1, m[2] * p.0 + m[3] * p.1)
    }

    #[inline]
    pub fn apply(&self, p: (i32, i32)) -> (i32, i32) {
        let a = Self::rotate(self.o, p);
        (a.0 + self.tr, a.1 + self.tc)
    }

    /// La relation d'orientation `o` qui fait de q la cause de p.
    #[inline]
    pub fn through(o: u8, p: (i32, i32), q: (i32, i32)) -> Self {
        let a = Self::rotate(o, p);
        Self { o, tr: q.0 - a.0, tc: q.1 - a.1 }
    }

    /// Passe du repère d'une fenêtre d'origine `at` au repère de l'effet réel.
    pub fn globalize(&self, at: (i32, i32)) -> Self {
        let a = Self::rotate(self.o, at);
        Self { o: self.o, tr: self.tr + at.0 - a.0, tc: self.tc + at.1 - a.1 }
    }

    /// La cause de p dans la mémoire, si la relation l'atteint.
    #[inline]
    pub fn cause_in(&self, g: &Grid, p: (i32, i32), reach: Reach) -> Option<(i32, i32)> {
        let q = self.apply(p);
        (reach.allows(p, q) && g.get(q.0, q.1) != ABSENT).then_some(q)
    }
}

impl fmt::Display for Relation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shift = |tr: i32, tc: i32| {
            let mut s = String::new();
            if tr < 0 {
                s += &format!(" ↑{}", -tr);
            }
            if tr > 0 {
                s += &format!(" ↓{tr}");
            }
            if tc < 0 {
                s += &format!(" ←{}", -tc);
            }
            if tc > 0 {
                s += &format!(" →{tc}");
            }
            s
        };
        let half = |t: i32| f64::from(t) / 2.0;
        match self.o {
            0 => write!(f, "copie{}", shift(self.tr, self.tc)),
            1 => write!(f, "miroir ↔ (axe colonne {}){}", half(self.tc), shift(self.tr, 0)),
            2 => write!(f, "miroir ↕ (axe ligne {}){}", half(self.tr), shift(0, self.tc)),
            3 => write!(f, "demi-tour (centre {}, {})", half(self.tr), half(self.tc)),
            4 => write!(f, "transposition{}", shift(self.tr, self.tc)),
            5 => write!(f, "anti-transposition{}", shift(self.tr, self.tc)),
            6 => write!(f, "quart de tour (t = {}, {})", self.tr, self.tc),
            _ => write!(f, "quart de tour inverse (t = {}, {})", self.tr, self.tc),
        }
    }
}