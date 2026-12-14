//! L'observateur : de la mémoire aux hypothèses.
//!
//! Il énumère les hypothèses élémentaires (les isométries du treillis) et lit, pour chacune,
//! ce que la mémoire en dit : des égalités et des positions, jamais une valeur. Un réseau
//! décide de la retenir ou non compte tenu de ce qui l'est déjà, et l'observateur s'arrête
//! quand plus rien ne mérite de l'être.

use std::collections::BTreeMap;

use crate::memory::{ABSENT, Grid};
use crate::net::{Mlp, Trace};
use crate::relation::{Reach, Relation};

/// Taille de l'entrée de l'observateur.
pub const OBS_IN: usize = 22;
/// Hypothèses retenues au plus pour une perception.
pub const MAX_HYP: usize = 12;
/// Hypothèses mises en lice après le premier tri.
const POOL: usize = 64;
/// Cellules sondées au plus pendant le premier balayage.
const PROBE: usize = 2048;

/// Ce qu'on peut dire d'un ensemble de valeurs sans en nommer une seule.
#[derive(Clone, Copy, Debug, Default)]
pub struct Census {
    pub n: usize,
    pub distinct: usize,
    /// Probabilité que deux cellules tirées au hasard soient égales.
    pub chance: f64,
    /// Entropie, en bits par cellule.
    pub entropy: f64,
}

pub fn census(values: impl Iterator<Item = u16>) -> Census {
    let mut count: BTreeMap<u16, usize> = BTreeMap::new();
    let mut n = 0usize;
    for v in values {
        *count.entry(v).or_insert(0) += 1;
        n += 1;
    }
    if n == 0 {
        return Census::default();
    }
    let (mut chance, mut entropy) = (0.0f64, 0.0f64);
    for &k in count.values() {
        let f = k as f64 / n as f64;
        chance += f * f;
        entropy -= f * f.log2();
    }
    Census { n, distinct: count.len(), chance, entropy }
}

/// Les cellules présentes : (ligne, colonne, valeur), dans l'ordre de lecture.
pub type Cells = Vec<(i32, i32, u16)>;

/// Une hypothèse candidate et ce que la mémoire en dit.
#[derive(Clone, Copy, Debug)]
pub struct Cand {
    pub rel: Relation,
    /// Cellules dont la cause existe en mémoire.
    pub support: u32,
    /// Parmi elles, celles qui portent la valeur de leur cause.
    pub agree: u32,
}

/// Une hypothèse retenue.
#[derive(Clone, Copy, Debug)]
pub struct Hypothesis {
    pub rel: Relation,
    pub support: u32,
    pub agree: u32,
    /// Cellules qu'elle a été la première à expliquer.
    pub gain: u32,
}

/// Ce que l'observateur a déjà retenu.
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

    /// Cellules de `set` que rien n'explique encore.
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

/// Le premier balayage : toutes les hypothèses élémentaires, évaluées sur un sondage.
pub struct Scan {
    pub h: usize,
    pub w: usize,
    pub census: Census,
    pub cells: Cells,
    pub cands: Vec<Cand>,
}

fn sampled(i: usize, step: u64) -> bool {
    step == 1 || ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % step == 0
}

/// (soutien, accord) d'une relation sur les cellules données.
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
        let cen = census(cells.iter().map(|c| c.2));
        let step = cells.len().div_ceil(PROBE).max(1) as u64;
        let probe: Cells = cells
            .iter()
            .enumerate()
            .filter(|&(i, _)| sampled(i, step))
            .map(|(_, &cell)| cell)
            .collect();
        let scale = cells.len() as f64 / probe.len().max(1) as f64;
        let (h, w) = (grid.h as i32, grid.w as i32);
        let mut cands = Vec::new();
        if cells.len() >= 2 {
            for o in 0..8u8 {
                // Les translations utiles : celles qui laissent au moins une cellule en mémoire.
                let turn = |p: (i32, i32)| Relation { o, tr: 0, tc: 0 }.apply(p);
                let (mut r0, mut r1, mut c0, mut c1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
                for p in [turn((0, 0)), turn((h - 1, 0)), turn((0, w - 1)), turn((h - 1, w - 1))] {
                    (r0, r1, c0, c1) = (r0.min(p.0), r1.max(p.0), c0.min(p.1), c1.max(p.1));
                }
                let (mut tr_lo, mut tr_hi) = (-r1, h - 1 - r0);
                let (mut tc_lo, mut tc_hi) = (-c1, w - 1 - c0);
                if o == 0 {
                    // translation pure : la distance est la translation elle-même
                    tr_lo = tr_lo.max(-reach.r);
                    tr_hi = tr_hi.min(0);
                    tc_lo = tc_lo.max(-reach.c);
                    tc_hi = tc_hi.min(reach.c);
                }
                for tr in tr_lo..=tr_hi {
                    for tc in tc_lo..=tc_hi {
                        if o == 0 && tr == 0 && tc >= 0 {
                            continue;
                        }
                        let rel = Relation { o, tr, tc };
                        let (support, agree) = tally(&probe, grid, reach, rel);
                        if agree > 0 {
                            cands.push(Cand {
                                rel,
                                support: (f64::from(support) * scale).round() as u32,
                                agree: (f64::from(agree) * scale).round() as u32,
                            });
                        }
                    }
                }
            }
        }
        Self { h: grid.h, w: grid.w, census: cen, cells, cands }
    }

    /// Les cellules (indices dans `cells`) que la relation explique : sa cause existe
    /// et porte la même valeur.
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

    /// L'entrée de l'observateur : rien que des rapports, des égalités et des positions.
    pub fn features(&self, c: &Cand, gain: usize, st: &State) -> [f32; OBS_IN] {
        let n = self.census.n.max(1) as f64;
        let (s, a, g) = (f64::from(c.support), f64::from(c.agree), gain as f64);
        let chance = self.census.chance;
        let ratio = a / s.max(1.0);
        let lift = ((ratio - chance) / (1.0 - chance + 1e-6)).clamp(-1.0, 1.0);
        let z = (a - s * chance) / (s * chance * (1.0 - chance) + 1.0).sqrt();
        // économie en bits : ce que le gain épargne moins le prix de l'hypothèse
        let unit = self.census.entropy + 0.25;
        let price = 3.0 + ((2 * self.h + 1) as f64).log2() + ((2 * self.w + 1) as f64).log2();
        let saving = ((g * unit - price) / (n * unit)).clamp(-1.0, 1.0);
        let mid = ((self.h as i32 - 1) / 2, (self.w as i32 - 1) / 2);
        let far = c.rel.apply(mid);
        let span_r = f64::from((mid.0 - far.0).abs()) / self.h.max(1) as f64;
        let span_c = f64::from((mid.1 - far.1).abs()) / self.w.max(1) as f64;
        let head = [
            s / n,
            ratio,
            lift,
            (z / 10.0).tanh(),
            a / n,
            g / n,
            g / a.max(1.0),
            saving,
            n.ln() / 12.0,
            self.census.entropy / 8.0,
            span_r.min(2.0),
            span_c.min(2.0),
        ];
        let mut x = [0.0f32; OBS_IN];
        for (slot, v) in x.iter_mut().zip(head) {
            *slot = v as f32;
        }
        x[12 + usize::from(c.rel.o)] = 1.0;
        x[20] = (st.taken as f64 / 8.0) as f32;
        x[21] = (st.explained as f64 / n) as f32;
        x
    }
}

/// Observer : retenir des hypothèses, puis s'arrêter.
pub fn observe(net: &Mlp, grid: &Grid, reach: Reach) -> Vec<Hypothesis> {
    let scan = Scan::new(grid, reach);
    let mut trace = Trace::default();

    // Premier tri : chaque hypothèse est jugée seule, devant une mémoire sans explication.
    let blank = State::new(scan.cells.len());
    let mut ranked: Vec<(f32, usize)> = Vec::with_capacity(scan.cands.len());
    for (i, c) in scan.cands.iter().enumerate() {
        let x = scan.features(c, c.agree as usize, &blank);
        ranked.push((net.forward(&x, &mut trace), i));
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.truncate(POOL);

    // Les finalistes sont relus exactement ; leurs cellules expliquées servent au gain marginal.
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