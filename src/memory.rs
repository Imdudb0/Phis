//! La mémoire matricielle en ligne et la lecture littérale de l'effet.
//! Longueur = lignes, largeur = octets d'une ligne.

use std::ops::Range;

use crate::relation::Reach;

pub const ABSENT: u16 = u16::MAX;

/// Une matrice perçue. L'effet et la carte des causes ont ce même type :
/// la même procédure s'applique aux deux.
#[derive(Clone, PartialEq)]
pub struct Grid {
    pub h: usize,
    pub w: usize,
    v: Vec<u16>,
}

impl Grid {
    pub fn new(h: usize, w: usize) -> Self {
        Self { h, w, v: vec![ABSENT; h * w] }
    }

    pub fn area(&self) -> usize {
        self.h * self.w
    }

    #[inline]
    pub fn index(&self, r: i32, c: i32) -> usize {
        r as usize * self.w + c as usize
    }

    #[inline]
    pub fn get(&self, r: i32, c: i32) -> u16 {
        if r < 0 || c < 0 || r as usize >= self.h || c as usize >= self.w {
            ABSENT
        } else {
            self.v[self.index(r, c)]
        }
    }

    #[inline]
    pub fn set(&mut self, r: i32, c: i32, x: u16) {
        let i = self.index(r, c);
        self.v[i] = x;
    }

    /// Cellules présentes, dans l'ordre de lecture.
    pub fn cells(&self) -> impl Iterator<Item = (i32, i32, u16)> + '_ {
        let w = self.w;
        self.v
            .iter()
            .enumerate()
            .filter(|&(_, &x)| x != ABSENT)
            .map(move |(i, &x)| ((i / w) as i32, (i % w) as i32, x))
    }

    pub fn count(&self) -> usize {
        self.v.iter().filter(|&&x| x != ABSENT).count()
    }
}

/// L'effet réel, tel qu'il arrive.
pub struct Perception {
    rows: Vec<Vec<u8>>,
    pub width: usize,
    pub bytes: usize,
}

impl Perception {
    pub fn read(data: &[u8]) -> Self {
        let mut rows: Vec<Vec<u8>> = data.split(|&b| b == b'\n').map(<[u8]>::to_vec).collect();
        if rows.last().is_some_and(Vec::is_empty) {
            rows.pop();
        }
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        Self { rows, width, bytes: data.len() }
    }

    pub fn height(&self) -> usize {
        self.rows.len()
    }
}

/// Une prise de mémoire : son origine et la zone qu'elle perçoit pour la première fois.
pub struct Take {
    pub origin: (usize, usize),
    pub rows: Range<usize>,
    pub cols: Range<usize>,
}

/// La capacité de la mémoire borne ce qui est abduit d'un coup.
#[derive(Clone, Copy)]
pub struct Memory {
    pub length: usize,
    pub width: usize,
}

impl Memory {
    pub fn new(length: usize, width: usize) -> Option<Self> {
        ((4..=512).contains(&length) && (6..=512).contains(&width)).then_some(Self { length, width })
    }

    pub fn holds(&self, p: &Perception) -> bool {
        p.height() <= self.length && p.width <= self.width
    }

    /// Portée maximale d'une cause. Quand l'effet déborde, elle se réduit pour que les
    /// causes d'un effet nouveau soient en mémoire au moment de la vérification.
    pub fn reach(&self, p: &Perception) -> Reach {
        let r = if p.height() <= self.length { self.length } else { self.length / 2 };
        let c = if p.width <= self.width { self.width } else { self.width / 3 };
        Reach { r: r as i32, c: c as i32 }
    }

    /// La lecture : des prises successives dont les zones nouvelles partitionnent l'effet.
    pub fn sweep(&self, p: &Perception) -> Vec<Take> {
        let rows = axis(p.height(), self.length, self.length / 2, self.length);
        let step = self.width / 3;
        let cols = axis(p.width, self.width, step, 2 * step);
        let mut takes = Vec::with_capacity(rows.len() * cols.len());
        for (r0, rr) in &rows {
            for (c0, cr) in &cols {
                takes.push(Take { origin: (*r0, *c0), rows: rr.clone(), cols: cr.clone() });
            }
        }
        takes
    }

    /// Charge une fenêtre de l'effet dans la mémoire.
    pub fn load(&self, p: &Perception, origin: (usize, usize)) -> Grid {
        let h = self.length.min(p.height().saturating_sub(origin.0));
        let w = self.width.min(p.width.saturating_sub(origin.1));
        let mut g = Grid::new(h, w);
        for r in 0..h {
            let row = &p.rows[origin.0 + r];
            for (c, &b) in row.iter().skip(origin.1).take(w).enumerate() {
                g.set(r as i32, c as i32, u16::from(b));
            }
        }
        g
    }
}

/// Découpe un axe en (origine, intervalle nouvellement perçu).
fn axis(total: usize, cap: usize, step: usize, lead: usize) -> Vec<(usize, Range<usize>)> {
    if total <= cap {
        return vec![(0, 0..total)];
    }
    let (mut origin, mut done) = (0, 0);
    let mut out = Vec::new();
    loop {
        let last = origin + cap >= total;
        let end = if last { total } else { origin + lead };
        out.push((origin, done..end));
        if last {
            return out;
        }
        done = end;
        origin += step;
    }
}