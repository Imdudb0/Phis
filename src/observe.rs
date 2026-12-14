//! Perception : le réseau ne voit que le tenseur d'égalité E[p,q] = [x_p = x_q] et la géométrie.
//! E n'est jamais stocké : `tally`, `Scan` et `Field` en sont des restrictions (une relation, une cellule).
//! Entrées : comptes bruts (support, accords, gain), taux moyen et dispersion des accords sur toute la
//! famille de relations (normalisation d'instance, sans paramètre), taux de collision (la moyenne de E)
//! et corrélogramme local, c'est-à-dire les taux d'accord des relations voisines.
//! Ni test de signification, ni entropie, ni coût de description : le réseau les reconstruit ou s'en passe.
use std::collections::BTreeMap;
use crate::memory::{ABSENT, Grid};
use crate::net::{Mlp, Trace};
use crate::relation::{Reach, Relation};
/// Demi-côté du corrélogramme : les relations voisines à ±NEAR en translation.
pub const NEAR: i32 = 2;
const RING: usize = ((2 * NEAR + 1) * (2 * NEAR + 1) - 1) as usize;
const HEAD: usize = 11;
pub const OBS_IN: usize = HEAD + 11 + RING;
pub const MAX_HYP: usize = 12;
const POOL: usize = 64;
const PROBE: usize = 2048;
pub fn collision(values: impl Iterator<Item = u16>) -> f64 {
    let mut count: BTreeMap<u16, u64> = BTreeMap::new();
    let mut n = 0u64;
    for v in values {
        *count.entry(v).or_insert(0) += 1;
        n += 1;
    }
    if n == 0 {
        return 0.0;
    }
    let same: u64 = count.values().map(|&k| k * k).sum();
    same as f64 / (n * n) as f64
}
pub type Cells = Vec<(i32, i32, u16)>;
#[derive(Clone, Copy, Debug)]
pub struct Cand {
    pub rel: Relation,
    pub support: u32,
    pub agree: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Hypothesis {
    pub rel: Relation,
    pub support: u32,
    pub agree: u32,
    pub gain: u32,
}
#[derive(Clone, Debug)]
pub struct State {
    pub covered: Vec<bool>,
    pub explained: usize,
    pub taken: usize,
}
impl State {
    pub fn new(n: usize) -> Self {
        Self { covered: vec![false; n], explained: 0, taken: 0 }
    }
    pub fn gain(&self, set: &[u32]) -> usize {
        set.iter().filter(|&&i| !self.covered[i as usize]).count()
    }
    pub fn take(&mut self, set: &[u32]) {
        for &i in set {
            let slot = &mut self.covered[i as usize];
            if !*slot {
                *slot = true;
                self.explained += 1;
            }
        }
        self.taken += 1;
    }
}
struct Plane {
    tr0: i32,
    tc0: i32,
    rows: i32,
    cols: i32,
    cell: Vec<(u32, u32)>,
}
impl Plane {
    fn new(tr: (i32, i32), tc: (i32, i32)) -> Self {
        let rows = (tr.1 - tr.0 + 1).max(0);
        let cols = (tc.1 - tc.0 + 1).max(0);
        Self { tr0: tr.0, tc0: tc.0, rows, cols, cell: vec![(0, 0); (rows * cols) as usize] }
    }
    fn slot(&self, tr: i32, tc: i32) -> Option<usize> {
        let (a, b) = (tr - self.tr0, tc - self.tc0);
        (a >= 0 && b >= 0 && a < self.rows && b < self.cols).then(|| (a * self.cols + b) as usize)
    }
    fn put(&mut self, tr: i32, tc: i32, v: (u32, u32)) {
        if let Some(k) = self.slot(tr, tc) {
            self.cell[k] = v;
        }
    }
    fn at(&self, tr: i32, tc: i32) -> (u32, u32) {
        self.slot(tr, tc).map_or((0, 0), |k| self.cell[k])
    }
}
pub struct Scan {
    pub h: usize,
    pub w: usize,
    pub n: usize,
    pub collide: f64,
    pub null: f64,
    pub spread: f64,
    pub cells: Cells,
    pub cands: Vec<Cand>,
    planes: Vec<Plane>,
}
fn sampled(i: usize, step: u64) -> bool {
    step == 1 || ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % step == 0
}
pub fn tally(cells: &[(i32, i32, u16)], grid: &Grid, reach: Reach, rel: Relation) -> (u32, u32) {
    let (mut support, mut agree) = (0, 0);
    for &(r, c, x) in cells {
        let q = rel.apply((r, c));
        if !reach.allows((r, c), q) {
            continue;
        }
        let y = grid.get(q.0, q.1);
        if y == ABSENT {
            continue;
        }
        support += 1;
        if y == x {
            agree += 1;
        }
    }
    (support, agree)
}
impl Scan {
    pub fn new(grid: &Grid, reach: Reach) -> Self {
        let cells: Cells = grid.cells().collect();
        let n = cells.len();
        let collide = collision(cells.iter().map(|c| c.2));
        let step = n.div_ceil(PROBE).max(1) as u64;
        let probe: Cells = cells
            .iter()
            .enumerate()
            .filter(|&(i, _)| sampled(i, step))
            .map(|(_, &cell)| cell)
            .collect();
        let scale = n as f64 / probe.len().max(1) as f64;
        let (h, w) = (grid.h as i32, grid.w as i32);
        let mut cands = Vec::new();
        let mut planes = Vec::new();
        let (mut sum_s, mut sum_a, mut sum_sq) = (0.0f64, 0.0f64, 0.0f64);
        if n >= 2 {
            for o in 0..8u8 {
                let turn = |p: (i32, i32)| Relation { o, tr: 0, tc: 0 }.apply(p);
                let (mut r0, mut r1, mut c0, mut c1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
                for p in [turn((0, 0)), turn((h - 1, 0)), turn((0, w - 1)), turn((h - 1, w - 1))] {
                    (r0, r1, c0, c1) = (r0.min(p.0), r1.max(p.0), c0.min(p.1), c1.max(p.1));
                }
                let (mut tr_lo, mut tr_hi) = (-r1, h - 1 - r0);
                let (mut tc_lo, mut tc_hi) = (-c1, w - 1 - c0);
                if o == 0 {
                    tr_lo = tr_lo.max(-reach.r);
                    tr_hi = tr_hi.min(0);
                    tc_lo = tc_lo.max(-reach.c);
                    tc_hi = tc_hi.min(reach.c);
                }
                let mut plane = Plane::new((tr_lo, tr_hi), (tc_lo, tc_hi));
                for tr in tr_lo..=tr_hi {
                    for tc in tc_lo..=tc_hi {
                        if o == 0 && tr == 0 && tc >= 0 {
                            continue;
                        }
                        let rel = Relation { o, tr, tc };
                        let (support, agree) = tally(&probe, grid, reach, rel);
                        if support == 0 {
                            continue;
                        }
                        let (s, a) = (f64::from(support) * scale, f64::from(agree) * scale);
                        sum_s += s;
                        sum_a += a;
                        sum_sq += a * a / s;
                        let (si, ai) = (s.round() as u32, a.round() as u32);
                        plane.put(tr, tc, (si, ai));
                        if agree > 0 {
                            cands.push(Cand { rel, support: si, agree: ai });
                        }
                    }
                }
                planes.push(plane);
            }
        }
        let null = if sum_s > 0.0 { sum_a / sum_s } else { 0.0 };
        let spread = if sum_s > 0.0 { (sum_sq / sum_s - null * null).max(0.0).sqrt() } else { 0.0 };
        Self { h: grid.h, w: grid.w, n, collide, null, spread, cells, cands, planes }
    }
    pub fn explained(&self, grid: &Grid, reach: Reach, rel: Relation) -> Vec<u32> {
        let mut set = Vec::new();
        for (i, &(r, c, x)) in self.cells.iter().enumerate() {
            let q = rel.apply((r, c));
            if reach.allows((r, c), q) && grid.get(q.0, q.1) == x {
                set.push(i as u32);
            }
        }
        set
    }
    pub fn features(&self, c: &Cand, gain: usize, st: &State) -> [f32; OBS_IN] {
        let n = self.n.max(1) as f64;
        let (s, a, g) = (f64::from(c.support), f64::from(c.agree), gain as f64);
        let ratio = a / s.max(1.0);
        let mid = ((self.h as i32 - 1) / 2, (self.w as i32 - 1) / 2);
        let far = c.rel.apply(mid);
        let span_r = f64::from((mid.0 - far.0).abs()) / self.h.max(1) as f64;
        let span_c = f64::from((mid.1 - far.1).abs()) / self.w.max(1) as f64;
        let head = [
            s / n,
            ratio,
            self.null,
            self.collide,
            (4.0 * self.spread).min(2.0),
            a / n,
            g / n,
            g / a.max(1.0),
            n.ln() / 8.0,
            span_r.min(2.0),
            span_c.min(2.0),
        ];
        let mut x = [0.0f32; OBS_IN];
        for (slot, v) in x.iter_mut().zip(head) {
            *slot = v as f32;
        }
        x[HEAD + usize::from(c.rel.o)] = 1.0;
        x[HEAD + 8] = (st.taken as f64 / 8.0) as f32;
        x[HEAD + 9] = (st.explained as f64 / n) as f32;
        if let Some(plane) = self.planes.get(usize::from(c.rel.o)) {
            let (mut k, mut seen) = (HEAD + 11, 0u32);
            for dr in -NEAR..=NEAR {
                for dc in -NEAR..=NEAR {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let (ns, na) = plane.at(c.rel.tr + dr, c.rel.tc + dc);
                    if ns > 0 {
                        x[k] = (f64::from(na) / f64::from(ns) - ratio) as f32;
                        seen += 1;
                    }
                    k += 1;
                }
            }
            x[HEAD + 10] = seen as f32 / RING as f32;
        }
        x
    }
}
pub fn observe(net: &Mlp, grid: &Grid, reach: Reach) -> Vec<Hypothesis> {
    let scan = Scan::new(grid, reach);
    let mut trace = Trace::default();
    let blank = State::new(scan.cells.len());
    let mut ranked: Vec<(f32, usize)> = Vec::with_capacity(scan.cands.len());
    for (i, c) in scan.cands.iter().enumerate() {
        let x = scan.features(c, c.agree as usize, &blank);
        ranked.push((net.forward(&x, &mut trace), i));
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.truncate(POOL);
    let pool: Vec<(Cand, Vec<u32>)> = ranked
        .iter()
        .map(|&(_, i)| {
            let rel = scan.cands[i].rel;
            let (support, agree) = tally(&scan.cells, grid, reach, rel);
            (Cand { rel, support, agree }, scan.explained(grid, reach, rel))
        })
        .filter(|(c, _)| c.agree > 0)
        .collect();
    let mut state = State::new(scan.cells.len());
    let mut used = vec![false; pool.len()];
    let mut kept = Vec::new();
    while kept.len() < MAX_HYP {
        let mut best: Option<(f32, usize, usize)> = None;
        for (j, (c, set)) in pool.iter().enumerate() {
            if used[j] {
                continue;
            }
            let gain = state.gain(set);
            if gain == 0 {
                continue;
            }
            let s = net.forward(&scan.features(c, gain, &state), &mut trace);
            if best.is_none_or(|b| s > b.0) {
                best = Some((s, j, gain));
            }
        }
        let Some((s, j, gain)) = best else { break };
        if s <= 0.0 {
            break;
        }
        used[j] = true;
        state.take(&pool[j].1);
        let c = pool[j].0;
        kept.push(Hypothesis { rel: c.rel, support: c.support, agree: c.agree, gain: gain as u32 });
    }
    kept
}