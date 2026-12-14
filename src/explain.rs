//! L'explication : le Moule, les étages, la description en bits.
//!
//! Le Moule est la projection référentielle de la conclusion sur la mémoire matricielle :
//! chaque cellule renvoie à sa cause, une cellule qui la précède dans l'ordre de lecture,
//! ou n'en a pas et reste une graine. Il ne contient aucune valeur, seulement le motif
//! d'égalités des graines : le régénérer redonne l'effet à permutation de valeurs près,
//! c'est-à-dire sa forme canonique. Une conclusion que l'effet dément n'est pas retenue.
//!
//! Réflexivité : la carte des causes d'un étage est une perception comme une autre, que
//! les mêmes réseaux observent puis concluent. L'étage au-dessus est gardé si son Moule
//! régénère la carte du dessous et raccourcit la description.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

use crate::Model;
use crate::conclude::{self, Field, SEED};
use crate::memory::{ABSENT, Grid};
use crate::observe;
use crate::relation::{Reach, Relation, before};

/// Étages au plus : une carte de causes de carte de causes s'épuise vite.
pub const MAX_STAGES: usize = 6;
/// Relations au plus pour un étage (les causes sont numérotées sur un octet).
pub const MAX_REL: usize = 64;

/// Forme canonique : les valeurs renommées par ordre de première apparition. Deux grilles
/// ont la même forme canonique si et seulement si elles sont égales à permutation de
/// valeurs près.
pub fn canon(g: &Grid) -> Grid {
    let mut names: BTreeMap<u16, u16> = BTreeMap::new();
    let mut out = Grid::new(g.h, g.w);
    for (r, c, x) in g.cells() {
        let fresh = names.len() as u16;
        out.set(r, c, *names.entry(x).or_insert(fresh));
    }
    out
}

/// Un code adaptatif qui ne voit que les égalités. Un symbole déjà vu coûte
/// −log2(n_s / (n + d)) bits, un symbole neuf −log2(d / (n + d)) bits plus de quoi le
/// nommer, soit rien tant qu'on décrit à renommage près (n : symboles lus, d : distincts).
#[derive(Default)]
pub struct Meter {
    count: BTreeMap<u16, u32>,
    n: u32,
}

impl Meter {
    pub fn push(&mut self, s: u16, naming: f64) -> f64 {
        let (n, d) = (f64::from(self.n), self.count.len() as f64);
        let bits = match self.count.get(&s) {
            _ if self.n == 0 => naming,
            Some(&k) => -(f64::from(k) / (n + d)).log2(),
            None => -(d / (n + d)).log2() + naming,
        };
        *self.count.entry(s).or_insert(0) += 1;
        self.n += 1;
        bits
    }
}

/// Coût en bits d'une suite de valeurs lues dans l'ordre, à renommage près.
pub fn bits_of(values: impl Iterator<Item = u16>) -> f64 {
    let mut meter = Meter::default();
    values.map(|v| meter.push(v, 0.0)).sum::<f64>()
}

/// L'effet décrit seul, sans Moule : ses cellules dans l'ordre de lecture.
pub fn raw_bits(g: &Grid) -> f64 {
    bits_of(g.cells().map(|c| c.2))
}

/// La forme : les longueurs de lignes. Elle est la même sous tous les Moules.
pub fn shape_bits(g: &Grid) -> f64 {
    let naming = ((g.w + 1) as f64).log2();
    let mut meter = Meter::default();
    (0..g.h as i32)
        .map(|r| {
            let len = (0..g.w as i32).filter(|&c| g.get(r, c) != ABSENT).count();
            meter.push(len as u16, naming)
        })
        .sum::<f64>()
}

/// La description d'un étage, en trois parts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bits {
    /// Les relations employées.
    pub relations: f64,
    /// La carte des causes.
    pub causes: f64,
    /// Le motif d'égalités des graines.
    pub seeds: f64,
}

impl Bits {
    pub fn total(&self) -> f64 {
        self.relations + self.causes + self.seeds
    }
}

/// Le Moule : une grille de références, sans valeurs.
#[derive(Clone, Debug)]
pub struct Mold {
    pub h: usize,
    pub w: usize,
    /// Les relations employées, numérotées par premier emploi.
    pub rels: Vec<Relation>,
    /// Par cellule : `SEED`, ou l'indice de la relation + 1.
    pub cause: Vec<u8>,
    /// Les cellules présentes de la forme.
    pub present: Vec<bool>,
    /// Les graines dans l'ordre de lecture, nommées par première apparition.
    pub seeds: Vec<u16>,
    /// Cellules que chaque relation explique.
    pub uses: Vec<u32>,
    /// Conclusions que l'effet a démenties : leurs cellules sont redevenues graines.
    pub refuted: Vec<usize>,
}

impl Mold {
    /// La projection référentielle : chaque cellule est renvoyée à sa cause dans la
    /// mémoire. Une conclusion n'est retenue que si l'effet la confirme (la cause est
    /// atteignable, présente, et porte la même valeur) ; sinon la cellule redevient sa
    /// propre origine et la conclusion démentie est consignée.
    pub fn project(g: &Grid, rels: &[Relation], cause: &[u8], reach: Reach) -> Mold {
        let n = g.area();
        let mut present = vec![false; n];
        let mut kept = vec![SEED; n];
        let mut refuted = Vec::new();
        for (r, c, x) in g.cells() {
            let i = g.index(r, c);
            present[i] = true;
            let k = cause.get(i).copied().unwrap_or(SEED);
            if k == SEED {
                continue;
            }
            let sound = rels
                .get(usize::from(k) - 1)
                .and_then(|rel| rel.cause_in(g, (r, c), reach))
                .is_some_and(|q| g.get(q.0, q.1) == x);
            if sound {
                kept[i] = k;
            } else {
                refuted.push(i);
            }
        }

        // Numérotation par premier emploi, relations inutilisées écartées.
        let mut map = [SEED; 256];
        let mut used: Vec<Relation> = Vec::new();
        let mut uses: Vec<u32> = Vec::new();
        for k in kept.iter_mut() {
            if *k == SEED {
                continue;
            }
            let old = usize::from(*k);
            if map[old] == SEED {
                used.push(rels[old - 1]);
                uses.push(0);
                map[old] = used.len() as u8;
            }
            *k = map[old];
            uses[usize::from(*k) - 1] += 1;
        }

        // Le motif d'égalités des graines : leurs valeurs, renommées par première apparition.
        let mut names: BTreeMap<u16, u16> = BTreeMap::new();
        let mut seeds = Vec::new();
        for (r, c, x) in g.cells() {
            let fresh = names.len() as u16;
            let name = *names.entry(x).or_insert(fresh);
            if kept[g.index(r, c)] == SEED {
                seeds.push(name);
            }
        }
        Mold { h: g.h, w: g.w, rels: used, cause: kept, present, seeds, uses, refuted }
    }

    pub fn cells(&self) -> usize {
        self.present.iter().filter(|&&p| p).count()
    }

    /// Régénère l'effet en suivant les références dans l'ordre de lecture. Le résultat est
    /// en forme canonique : les valeurs ne sont connues qu'à permutation près.
    pub fn regenerate(&self) -> Option<Grid> {
        let mut out = Grid::new(self.h, self.w);
        let mut seeds = self.seeds.iter();
        for i in 0..self.h * self.w {
            if !self.present[i] {
                continue;
            }
            let p = ((i / self.w) as i32, (i % self.w) as i32);
            let value = match self.cause[i] {
                SEED => *seeds.next()?,
                k => {
                    let q = self.rels.get(usize::from(k) - 1)?.apply(p);
                    if !before(q, p) {
                        return None;
                    }
                    let y = out.get(q.0, q.1);
                    if y == ABSENT {
                        return None;
                    }
                    y
                }
            };
            out.set(p.0, p.1, value);
        }
        seeds.next().is_none().then_some(out)
    }

    /// Le Moule régénère-t-il cet effet, à permutation de valeurs près et au niveau des
    /// relations (mêmes égalités entre cellules) ?
    pub fn matches(&self, effect: &Grid) -> bool {
        self.regenerate().is_some_and(|r| r == canon(effect))
    }

    /// La carte des causes, vue comme une perception : l'effet de l'étage suivant.
    pub fn cause_grid(&self) -> Grid {
        let mut g = Grid::new(self.h, self.w);
        for i in (0..self.cause.len()).filter(|&i| self.present[i]) {
            g.set((i / self.w) as i32, (i % self.w) as i32, u16::from(self.cause[i]));
        }
        g
    }

    /// La description du Moule : ses relations, sa carte des causes, ses graines.
    pub fn bits(&self) -> Bits {
        let price = 3.0 + ((2 * self.h + 1) as f64).log2() + ((2 * self.w + 1) as f64).log2();
        let labels = (0..self.cause.len())
            .filter(|&i| self.present[i])
            .map(|i| u16::from(self.cause[i]));
        Bits {
            relations: self.rels.len() as f64 * price + ((MAX_REL + 1) as f64).log2(),
            causes: bits_of(labels),
            seeds: bits_of(self.seeds.iter().copied()),
        }
    }

    /// Ce que coûtent les seules cellules d'une zone (repère de la fenêtre) : leurs causes
    /// et leurs graines. Les relations, communes à toute la fenêtre, n'y sont pas comptées.
    pub fn zone_bits(&self, rows: Range<usize>, cols: Range<usize>) -> f64 {
        let (mut by_cause, mut by_seed) = (Meter::default(), Meter::default());
        let (mut total, mut next) = (0.0, 0);
        for i in (0..self.cause.len()).filter(|&i| self.present[i]) {
            let seed = self.cause[i] == SEED;
            let name = if seed {
                next += 1;
                self.seeds[next - 1]
            } else {
                0
            };
            if rows.contains(&(i / self.w)) && cols.contains(&(i % self.w)) {
                total += by_cause.push(u16::from(self.cause[i]), 0.0);
                if seed {
                    total += by_seed.push(name, 0.0);
                }
            }
        }
        total
    }
}

impl fmt::Display for Mold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (j, (rel, n)) in self.rels.iter().zip(&self.uses).enumerate() {
            writeln!(f, "  H{} · {rel} · {n} cellules", j + 1)?;
        }
        write!(
            f,
            "  {} graines sur {} cellules, {} conclusions réfutées",
            self.seeds.len(),
            self.cells(),
            self.refuted.len()
        )
    }
}

/// Un étage gardé : le Moule d'une perception et ce qu'il coûte.
#[derive(Clone, Debug)]
pub struct Stage {
    pub mold: Mold,
    pub bits: Bits,
}

/// L'explication d'une perception : des étages, chacun expliquant la carte des causes du
/// précédent. Le premier étage explique l'effet lui-même.
#[derive(Clone, Debug)]
pub struct Explanation {
    pub stages: Vec<Stage>,
    pub cells: usize,
    /// La forme (longueurs de lignes), commune à toutes les descriptions.
    pub shape: f64,
    /// L'effet décrit sans Moule, en bits.
    pub raw: f64,
    /// L'effet décrit par l'ensemble des étages, en bits.
    pub bits: f64,
}

impl Explanation {
    pub fn saved(&self) -> f64 {
        self.raw - self.bits
    }

    /// Chaque étage régénère la carte du dessous, et le premier régénère l'effet.
    pub fn holds(&self, effect: &Grid) -> bool {
        match self.stages.first() {
            None => true,
            Some(first) => {
                first.mold.matches(effect)
                    && self.stages.windows(2).all(|s| {
                        s[1].mold.regenerate().as_ref() == Some(&s[0].mold.cause_grid())
                    })
            }
        }
    }
}

/// Conclure sous des hypothèses données : lire les causes, puis ne retenir que ce que
/// l'effet confirme.
pub fn conclude_with(model: &Model, grid: &Grid, reach: Reach, rels: &[Relation]) -> Mold {
    let rels = &rels[..rels.len().min(MAX_REL)];
    let field = Field::new(grid, rels, reach);
    let cause = conclude::conclude(&model.concluder, &field);
    Mold::project(grid, rels, &cause, reach)
}

/// Expliquer : observer des hypothèses, tirer la conclusion, vérifier par le Moule, puis
/// recommencer sur la carte des causes tant que l'étage suivant est gardé.
pub fn explain(model: &Model, grid: &Grid, reach: Reach) -> Explanation {
    let first: Vec<Relation> = observe::observe(&model.observer, grid, reach)
        .iter()
        .map(|h| h.rel)
        .collect();
    explain_under(model, grid, reach, &first)
}

/// Comme `explain`, mais le premier étage part d'hypothèses imposées (celles d'une
/// conjecture antérieure). Les étages au-dessus observent les leurs.
pub fn explain_under(model: &Model, grid: &Grid, reach: Reach, first: &[Relation]) -> Explanation {
    let shape = shape_bits(grid);
    let plain = raw_bits(grid);
    let mut stages: Vec<Stage> = Vec::new();
    let mut current = grid.clone();
    // ce que coûte la perception courante décrite sans Moule
    let mut below = plain;
    for depth in 0..MAX_STAGES {
        let rels: Vec<Relation> = if depth == 0 {
            first.to_vec()
        } else {
            observe::observe(&model.observer, &current, reach).iter().map(|h| h.rel).collect()
        };
        if rels.is_empty() {
            break;
        }
        let mold = conclude_with(model, &current, reach, &rels);
        let bits = mold.bits();
        // Gardé si le Moule régénère la perception du dessous et raccourcit sa description.
        if mold.rels.is_empty() || !mold.matches(&current) || bits.total() >= below {
            break;
        }
        below = bits.causes;
        current = mold.cause_grid();
        stages.push(Stage { mold, bits });
    }
    let explained = match stages.last() {
        Some(top) => {
            stages.iter().map(|s| s.bits.relations + s.bits.seeds).sum::<f64>() + top.bits.causes
        }
        None => plain,
    };
    Explanation { cells: grid.count(), shape, raw: shape + plain, bits: shape + explained, stages }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Memory;

    const UP: Relation = Relation { o: 0, tr: -1, tc: 0 };
    const NEAR: Reach = Reach { r: 4, c: 4 };

    fn grid(rows: &[&str]) -> Grid {
        let w = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        let mut g = Grid::new(rows.len(), w);
        for (r, row) in rows.iter().enumerate() {
            for (c, b) in row.bytes().enumerate() {
                g.set(r as i32, c as i32, u16::from(b));
            }
        }
        g
    }

    #[test]
    fn canon_ignores_values() {
        assert!(canon(&grid(&["abca"])) == canon(&grid(&["xyzx"])));
        assert!(canon(&grid(&["abca"])) != canon(&grid(&["xyzy"])));
    }

    #[test]
    fn meter_counts_equalities_only() {
        assert!((bits_of([7u16, 7, 7, 7].into_iter()) - 2.0).abs() < 1e-9);
        assert!((bits_of([1u16, 2, 3, 4].into_iter()) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn mold_regenerates_up_to_permutation() {
        let g = grid(&["abc", "abc"]);
        let cause: [u8; 6] = [0, 0, 0, 1, 1, 1];
        let mold = Mold::project(&g, &[UP], &cause, NEAR);
        assert!(mold.refuted.is_empty());
        assert_eq!(mold.seeds, vec![0, 1, 2]);
        assert!(mold.matches(&g));
        assert!(mold.matches(&grid(&["xyz", "xyz"])));
        assert!(!mold.matches(&grid(&["xyz", "xyy"])));
    }

    #[test]
    fn refuted_conclusions_are_not_retained() {
        let g = grid(&["abc", "abd"]);
        let cause: [u8; 6] = [0, 0, 0, 1, 1, 1];
        let mold = Mold::project(&g, &[UP], &cause, NEAR);
        assert_eq!(mold.refuted, vec![5]);
        assert_eq!(mold.uses, vec![2]);
        assert!(mold.matches(&g));
    }

    #[test]
    fn a_mold_shortens_a_regular_effect() {
        let rows = vec!["abcdefgh"; 20];
        let g = grid(&rows);
        let cause: Vec<u8> = (0..160).map(|i| u8::from(i >= 8)).collect();
        let mold = Mold::project(&g, &[UP], &cause, NEAR);
        assert!(mold.bits().total() < raw_bits(&g));
    }

    #[test]
    fn an_explanation_always_holds() {
        let model = Model::new(Memory::new(8, 16).unwrap(), 7);
        let g = grid(&["abcabcabc", "abcabcabc", "cbacbacba"]);
        let e = explain(&model, &g, Reach { r: 8, c: 16 });
        assert!(e.holds(&g));
        assert!(e.bits <= e.raw);
    }
}