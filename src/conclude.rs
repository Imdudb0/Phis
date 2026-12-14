//! Conclusion pure. Pour chaque cellule, le masque d'attention est le tenseur d'égalité
//! lui-même : seules les relations dont la source égale la cellule peuvent la causer.
//! Le Moule ne peut donc plus démentir le réseau ; la régénération devient structurelle.
use crate::memory::{ABSENT, Grid};
use crate::net::{Mlp, Trace};
use crate::observe::collision;
use crate::relation::{Reach, Relation};
/// Demi-côté de la fenêtre de preuves lue autour de chaque cellule.
const SIDE: i32 = 2;
const WINDOW: usize = ((2 * SIDE + 1) * (2 * SIDE + 1) - 1) as usize;
const TAPS: usize = WINDOW;
pub const CON_IN: usize = 23 + TAPS;
pub const SEED: u8 = 0;
pub const UNKNOWN: u8 = u8::MAX;
pub const PASSES: usize = 3;
pub struct Field<'a> {
    pub grid: &'a Grid,
    pub rels: &'a [Relation],
    ev: Vec<Vec<i8>>,
    rate: Vec<f32>,
    cover: Vec<f32>,
    collide: f32,
}
impl<'a> Field<'a> {
    pub fn new(grid: &'a Grid, rels: &'a [Relation], reach: Reach) -> Self {
        let total = grid.count().max(1) as f64;
        let collide = collision(grid.cells().map(|c| c.2)) as f32;
        let mut ev = Vec::with_capacity(rels.len());
        let mut rate = Vec::with_capacity(rels.len());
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
            rate.push((f64::from(agree) / f64::from(support.max(1))) as f32);
            cover.push((f64::from(agree) / total) as f32);
            ev.push(e);
        }
        Self { grid, rels, ev, rate, cover, collide }
    }
    pub fn at(&self, i: usize, prior: &[u8], second: bool) -> Vec<(usize, [f32; CON_IN])> {
        let g = self.grid;
        let k = self.rels.len();
        let live: Vec<usize> = (0..k).filter(|&j| self.ev[j][i] > 0).collect();
        if live.is_empty() {
            return Vec::new();
        }
        let (h, w) = (g.h as i32, g.w as i32);
        let (r, c) = ((i / g.w) as i32, (i % g.w) as i32);
        let mut local = vec![(0.0f32, 0.0f32); k];
        let mut taps = vec![0.0f32; k * TAPS];
        for (j, slot) in local.iter_mut().enumerate() {
            let (mut reached, mut equal, mut t) = (0u32, 0u32, 0usize);
            for dr in -SIDE..=SIDE {
                for dc in -SIDE..=SIDE {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let (rr, cc) = (r + dr, c + dc);
                    let e = if rr < 0 || cc < 0 || rr >= h || cc >= w {
                        0
                    } else {
                        self.ev[j][g.index(rr, cc)]
                    };
                    if TAPS > 0 {
                        taps[j * TAPS + t] = f32::from(e);
                    }
                    t += 1;
                    if e != 0 {
                        reached += 1;
                        equal += u32::from(e > 0);
                    }
                }
            }
            if reached > 0 {
                *slot = (equal as f32 / reached as f32, reached as f32 / WINDOW as f32);
            }
        }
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
        let mut out = Vec::with_capacity(live.len());
        for &j in &live {
            let rivals = live.len() - 1;
            let rival_agree = (0..k)
                .filter(|&o| o != j)
                .map(|o| local[o].0)
                .fold(f32::NEG_INFINITY, f32::max);
            let margin = if k > 1 { local[j].0 - rival_agree } else { 0.0 };
            let q = self.rels[j].apply((r, c));
            let head = [
                local[j].0,
                local[j].1,
                self.rate[j],
                self.collide,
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
            if TAPS > 0 {
                x[23..23 + TAPS].copy_from_slice(&taps[j * TAPS..(j + 1) * TAPS]);
            }
            out.push((j, x));
        }
        out
    }
}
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