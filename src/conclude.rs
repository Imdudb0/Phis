//! Le concluant : de l'hypothèse à la cause de chaque effet.
//!
//! Pour chaque cellule, il pèse chaque hypothèse retenue qui l'atteint : l'égalité avec la
//! cause, l'accord local de l'hypothèse, ses rivales, ce que les voisines ont déjà conclu.
//! Puis il relit ses propres conclusions jusqu'à ce qu'elles se stabilisent.
//! Il ne voit ni valeur ni octet : seulement des égalités et des positions.

use crate::memory::{ABSENT, Grid};
use crate::net::{Mlp, Trace};
use crate::observe::census;
use crate::relation::{Reach, Relation};

/// Taille de l'entrée du concluant.
pub const CON_IN: usize = 23;
/// Pas de cause : la cellule est sa propre origine.
pub const SEED: u8 = 0;
/// Cellule pas encore tranchée dans la lecture en cours.
pub const UNKNOWN: u8 = u8::MAX;
/// Lectures au plus : la première, puis des relectures.
pub const PASSES: usize = 3;

/// Une grille, ses hypothèses retenues, et ce que chacune dit de chaque cellule.
pub struct Field<'a> {
    pub grid: &'a Grid,
    pub rels: &'a [Relation],
    /// Par hypothèse et par cellule : 0 inatteignable, 1 cause égale, -1 cause différente.
    ev: Vec<Vec<i8>>,
    lift: Vec<f32>,
    cover: Vec<f32>,
}

impl<'a> Field<'a> {
    pub fn new(grid: &'a Grid, rels: &'a [Relation], reach: Reach) -> Self {
        let cen = census(grid.cells().map(|c| c.2));
        let total = cen.n.max(1) as f64;
        let mut ev = Vec::with_capacity(rels.len());
        let mut lift = Vec::with_capacity(rels.len());
        let mut cover = Vec::with_capacity(rels.len());
        for rel in rels {
            let mut e = vec![0i8; grid.area()];
            let (mut support, mut agree) = (0u32, 0u32);
            for (r, c, x) in grid.cells() {
                let q = rel.apply((r, c));
                if !reach.allows((r, c), q) {
                    continue;
                }
                let y = grid.get(q.0, q.1);
                if y == ABSENT {
                    continue;
                }
                support += 1;
                e[grid.index(r, c)] = if x == y {
                    agree += 1;
                    1
                } else {
                    -1
                };
            }
            let ratio = f64::from(agree) / f64::from(support.max(1));
            lift.push(((ratio - cen.chance) / (1.0 - cen.chance + 1e-6)).clamp(-1.0, 1.0) as f32);
            cover.push((f64::from(agree) / total) as f32);
            ev.push(e);
        }
        Self { grid, rels, ev, lift, cover }
    }

    /// Les causes possibles de la cellule `i`, chacune avec son vecteur d'entrée.
    /// `prior` : ce que l'on sait déjà des conclusions (`UNKNOWN` quand rien).
    /// `second` : vrai quand c'est une relecture.
    pub fn at(&self, i: usize, prior: &[u8], second: bool) -> Vec<(usize, [f32; CON_IN])> {
        let g = self.grid;
        let k = self.rels.len();
        let live: Vec<usize> = (0..k).filter(|&j| self.ev[j][i] != 0).collect();
        if live.is_empty() {
            return Vec::new();
        }
        let (h, w) = (g.h as i32, g.w as i32);
        let (r, c) = ((i / g.w) as i32, (i % g.w) as i32);

        // L'accord local de chaque hypothèse : voisinage 5×5, centre exclu.
        let mut local = vec![(0.0f32, 0.0f32); k];
        for (j, slot) in local.iter_mut().enumerate() {
            let (mut reached, mut equal) = (0u32, 0u32);
            for dr in -2..=2 {
                for dc in -2..=2 {
                    let (rr, cc) = (r + dr, c + dc);
                    if (dr == 0 && dc == 0) || rr < 0 || cc < 0 || rr >= h || cc >= w {
                        continue;
                    }
                    let e = self.ev[j][g.index(rr, cc)];
                    if e != 0 {
                        reached += 1;
                        equal += u32::from(e > 0);
                    }
                }
            }
            if reached > 0 {
                *slot = (equal as f32 / reached as f32, reached as f32 / 24.0);
            }
        }

        // Ce que les voisines ont déjà conclu : voisinage 3×3, centre exclu.
        let (mut seen, mut seeds) = (0u32, 0u32);
        let mut votes = vec![0u32; k];
        for dr in -1..=1 {
            for dc in -1..=1 {
                let (rr, cc) = (r + dr, c + dc);
                if (dr == 0 && dc == 0)
                    || rr < 0
                    || cc < 0
                    || rr >= h
                    || cc >= w
                    || g.get(rr, cc) == ABSENT
                {
                    continue;
                }
                match prior[g.index(rr, cc)] {
                    UNKNOWN => {}
                    SEED => {
                        seen += 1;
                        seeds += 1;
                    }
                    v => {
                        seen += 1;
                        if let Some(slot) = votes.get_mut(usize::from(v) - 1) {
                            *slot += 1;
                        }
                    }
                }
            }
        }
        let share = |n: u32| if seen > 0 { n as f32 / seen as f32 } else { 0.0 };

        let equal_here = live.iter().filter(|&&j| self.ev[j][i] > 0).count();
        let mut out = Vec::with_capacity(live.len());
        for &j in &live {
            let rivals = equal_here - usize::from(self.ev[j][i] > 0);
            let rival_agree = (0..k)
                .filter(|&o| o != j)
                .map(|o| local[o].0)
                .fold(f32::NEG_INFINITY, f32::max);
            let margin = if k > 1 { local[j].0 - rival_agree } else { 0.0 };
            let q = self.rels[j].apply((r, c));
            let head = [
                if self.ev[j][i] > 0 { 1.0 } else { 0.0 },
                local[j].0,
                local[j].1,
                self.lift[j],
                self.cover[j],
                rivals as f32 / (k.max(2) - 1) as f32,
                margin,
                j as f32 / 8.0,
                if usize::from(prior[i]) == j + 1 { 1.0 } else { 0.0 },
                share(votes[j]),
                share(seeds),
                share(seen - seeds - votes[j]),
                if second { 1.0 } else { 0.0 },
                (f64::from((r - q.0).abs()) / f64::from(h)).min(2.0) as f32,
                (f64::from((c - q.1).abs()) / f64::from(w)).min(2.0) as f32,
            ];
            let mut x = [0.0f32; CON_IN];
            for (slot, v) in x.iter_mut().zip(head) {
                *slot = v;
            }
            x[15 + usize::from(self.rels[j].o)] = 1.0;
            out.push((j, x));
        }
        out
    }
}

/// Une lecture : chaque cellule reçoit sa cause (indice d'hypothèse + 1) ou reste graine.
/// Sans `prior`, c'est la première lecture, où seules les cellules déjà tranchées guident.
/// Avec `prior`, c'est une relecture : toutes les conclusions précédentes sont visibles.
pub fn pass(net: &Mlp, f: &Field<'_>, prior: Option<&[u8]>) -> Vec<u8> {
    let g = f.grid;
    let n = g.area();
    let mut cur = vec![UNKNOWN; n];
    let mut trace = Trace::default();
    for i in 0..n {
        let (r, c) = ((i / g.w) as i32, (i % g.w) as i32);
        if g.get(r, c) == ABSENT {
            cur[i] = SEED;
            continue;
        }
        let mut best: Option<(f32, usize)> = None;
        let ctx: &[u8] = prior.unwrap_or(&cur);
        for (j, x) in f.at(i, ctx, prior.is_some()) {
            let s = net.forward(&x, &mut trace);
            if best.is_none_or(|b| s > b.0) {
                best = Some((s, j));
            }
        }
        cur[i] = match best {
            Some((s, j)) if s > 0.0 => j as u8 + 1,
            _ => SEED,
        };
    }
    cur
}

/// Conclure : lire, puis relire ses propres conclusions jusqu'à ce qu'elles ne bougent plus.
pub fn conclude(net: &Mlp, f: &Field<'_>) -> Vec<u8> {
    let mut cause = pass(net, f, None);
    for _ in 1..PASSES {
        let again = pass(net, f, Some(cause.as_slice()));
        let stable = again == cause;
        cause = again;
        if stable {
            break;
        }
    }
    cause
}