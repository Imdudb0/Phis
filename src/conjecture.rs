//! La conjecture : lire un effet que la mémoire ne tient pas d'un coup.
//!
//! L'agent lit par prises. Chaque prise charge une fenêtre dans la mémoire ; la zone qu'elle
//! perçoit pour la première fois est ce que la conjecture doit expliquer en plus. Les
//! hypothèses sont tenues dans le repère de l'effet réel : ramenées dans la fenêtre, elles
//! concluent sur l'effet élargi, et la vérification est refaite. Si la zone nouvelle coûte
//! plus cher par cellule que ce qui était déjà perçu, l'agent observe à nouveau ; la
//! conclusion change quand la nouvelle description de la zone, prix des relations compris,
//! est plus courte que celle de la conjecture. Quand la mémoire tient tout l'effet, il n'y a
//! qu'une prise et la conclusion est définitive.

use std::fmt;
use std::ops::Range;

use crate::Model;
use crate::conclude::SEED;
use crate::explain::{Explanation, Mold, bits_of, conclude_with, explain, explain_under};
use crate::memory::{ABSENT, Grid, Perception, Take};
use crate::observe::observe;
use crate::relation::{Reach, Relation};

/// Une hypothèse tenue : sa relation dans le repère de l'effet réel, et son bilan.
#[derive(Clone, Debug)]
pub struct Held {
    pub rel: Relation,
    /// La prise où elle a été retenue pour la première fois (à partir de 1).
    pub since: usize,
    /// Les cellules perçues jusqu'ici qu'elle explique.
    pub cells: u64,
}

/// Ce qu'une prise fait de la conjecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// Des hypothèses sont retenues là où il n'y en avait pas.
    Opened,
    /// L'effet élargi ne la dément pas.
    Confirmed,
    /// L'effet élargi la dément : la conclusion change.
    Revised,
    /// Aucune hypothèse, et rien n'en justifie une.
    Idle,
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Move::Opened => "ouverte",
            Move::Confirmed => "confirmée",
            Move::Revised => "révisée",
            Move::Idle => "sans hypothèse",
        })
    }
}

/// Le bilan d'une prise.
#[derive(Clone, Debug)]
pub struct Turn {
    pub take: usize,
    pub origin: (usize, usize),
    pub mv: Move,
    /// L'observateur a été relancé sur la fenêtre.
    pub observed: bool,
    /// Cellules de la zone nouvellement perçue.
    pub cells: usize,
    /// Leur coût sans Moule.
    pub raw: f64,
    /// Leur coût sous la conclusion retenue, prix des relations nouvelles compris.
    pub bits: f64,
    /// Conclusions que la zone a démenties sous les hypothèses héritées.
    pub refuted: usize,
    /// Le Moule retenu régénère la fenêtre.
    pub holds: bool,
}

/// Ce que l'agent conclut d'une perception.
#[derive(Clone, Debug)]
pub struct Conjecture {
    pub height: usize,
    pub width: usize,
    pub bytes: usize,
    /// Capacité de la mémoire : (longueur, largeur).
    pub memory: (usize, usize),
    /// La mémoire tient l'effet d'un coup : la conclusion n'est plus une conjecture.
    pub complete: bool,
    pub held: Vec<Held>,
    pub turns: Vec<Turn>,
    pub cells: u64,
    pub seeds: u64,
    /// Description sans Moule, et description retenue (hors forme quand l'effet déborde).
    pub raw: f64,
    pub bits: f64,
    /// L'explication de la dernière fenêtre, étages compris.
    pub last: Option<Explanation>,
}

/// Prix d'une relation, en bits : le même que dans l'observateur et dans le Moule.
pub fn price(h: usize, w: usize) -> f64 {
    3.0 + ((2 * h + 1) as f64).log2() + ((2 * w + 1) as f64).log2()
}

/// Du repère de l'effet réel au repère d'une fenêtre d'origine `at` (inverse de `globalize`).
fn localize(rel: Relation, at: (i32, i32)) -> Relation {
    let turned = Relation { o: rel.o, tr: 0, tc: 0 }.apply(at);
    Relation { o: rel.o, tr: rel.tr - at.0 + turned.0, tc: rel.tc - at.1 + turned.1 }
}

/// La zone nouvellement perçue, dans le repère de la fenêtre.
struct Zone {
    rows: Range<usize>,
    cols: Range<usize>,
}

impl Zone {
    fn of(take: &Take) -> Self {
        let (r0, c0) = take.origin;
        Self {
            rows: take.rows.start - r0..take.rows.end - r0,
            cols: take.cols.start - c0..take.cols.end - c0,
        }
    }
}

/// Cellules présentes d'un rectangle.
fn present(g: &Grid, rows: &Range<usize>, cols: &Range<usize>) -> usize {
    let mut n = 0;
    for r in rows.clone() {
        for c in cols.clone() {
            if g.get(r as i32, c as i32) != ABSENT {
                n += 1;
            }
        }
    }
    n
}

/// Coût, sans Moule, des cellules d'un rectangle lues dans l'ordre.
fn raw_zone_bits(g: &Grid, rows: &Range<usize>, cols: &Range<usize>) -> f64 {
    bits_of(
        g.cells()
            .filter(|&(r, c, _)| rows.contains(&(r as usize)) && cols.contains(&(c as usize)))
            .map(|cell| cell.2),
    )
}

/// Conclusions démenties dans la zone.
fn refuted_in(m: &Mold, z: &Zone) -> usize {
    m.refuted
        .iter()
        .filter(|&&i| z.rows.contains(&(i / m.w)) && z.cols.contains(&(i % m.w)))
        .count()
}

/// Par relation du Moule, les cellules de la zone qu'elle explique ; et les graines de la zone.
fn zone_uses(m: &Mold, z: &Zone) -> (Vec<u64>, u64) {
    let mut uses = vec![0u64; m.rels.len()];
    let mut seeds = 0;
    for r in z.rows.clone() {
        for c in z.cols.clone() {
            let i = r * m.w + c;
            if r >= m.h || c >= m.w || !m.present[i] {
                continue;
            }
            match m.cause[i] {
                SEED => seeds += 1,
                k => uses[usize::from(k) - 1] += 1,
            }
        }
    }
    (uses, seeds)
}

/// Une fenêtre décrite sous un Moule (ou sans, `None`).
struct Priced<'a> {
    grid: &'a Grid,
    mold: Option<&'a Mold>,
}

impl Priced<'_> {
    fn bits(&self, rows: &Range<usize>, cols: &Range<usize>) -> f64 {
        match self.mold {
            Some(m) => m.zone_bits(rows.clone(), cols.clone()),
            None => raw_zone_bits(self.grid, rows, cols),
        }
    }

    /// Bits par cellule : (zone nouvelle, partie de la fenêtre déjà perçue avant elle).
    fn rates(&self, z: &Zone) -> Option<(f64, f64)> {
        let g = self.grid;
        let (above, all, left) = (0..z.rows.start, 0..g.w, 0..z.cols.start);
        let seen = present(g, &above, &all) + present(g, &z.rows, &left);
        let fresh = present(g, &z.rows, &z.cols);
        if seen == 0 || fresh == 0 {
            return None;
        }
        let old = self.bits(&above, &all) + self.bits(&z.rows, &left);
        Some((self.bits(&z.rows, &z.cols) / fresh as f64, old / seen as f64))
    }
}

/// Le jugement d'une prise.
struct Verdict {
    mold: Option<Mold>,
    mv: Move,
    observed: bool,
    refuted: usize,
    cells: usize,
    raw: f64,
    cost: f64,
}

/// Refait la vérification sur l'effet élargi : la conjecture tient-elle encore la zone nouvelle ?
fn judge(
    model: &Model,
    grid: &Grid,
    reach: Reach,
    zone: &Zone,
    held: &[Held],
    at: (i32, i32),
) -> Verdict {
    let cells = present(grid, &zone.rows, &zone.cols);
    let raw = raw_zone_bits(grid, &zone.rows, &zone.cols);
    let inherited: Vec<Relation> = held.iter().map(|h| localize(h.rel, at)).collect();
    let kept = (!inherited.is_empty()).then(|| conclude_with(model, grid, reach, &inherited));
    let seen = Priced { grid, mold: kept.as_ref() };
    let own = seen.bits(&zone.rows, &zone.cols);
    let refuted = kept.as_ref().map_or(0, |m| refuted_in(m, zone));
    let surprised = cells > 0
        && (kept.is_none() || raw < own || seen.rates(zone).is_none_or(|(new, old)| new > old));
    if !surprised {
        let mv = if kept.is_some() { Move::Confirmed } else { Move::Idle };
        return Verdict { mold: kept, mv, observed: false, refuted, cells, raw, cost: own };
    }

    // L'effet élargi déjoue la conjecture : observer à nouveau, comparer les descriptions.
    let rels: Vec<Relation> = observe(&model.observer, grid, reach).iter().map(|h| h.rel).collect();
    if !rels.is_empty() {
        let fresh = conclude_with(model, grid, reach, &rels);
        let extra = fresh.rels.iter().filter(|r| !inherited.contains(r)).count();
        let cost = Priced { grid, mold: Some(&fresh) }.bits(&zone.rows, &zone.cols)
            + extra as f64 * price(grid.h, grid.w);
        if cost < own.min(raw) {
            let mv = if held.is_empty() { Move::Opened } else { Move::Revised };
            return Verdict { mold: Some(fresh), mv, observed: true, refuted, cells, raw, cost };
        }
    }
    if kept.is_some() && raw < own {
        // les hypothèses héritées coûtent plus que rien : la conclusion tombe
        return Verdict { mold: None, mv: Move::Revised, observed: true, refuted, cells, raw, cost: raw };
    }
    let mv = if kept.is_some() { Move::Confirmed } else { Move::Idle };
    Verdict { mold: kept, mv, observed: true, refuted, cells, raw, cost: own }
}

/// Abduire une perception : la lire par prises, tenir une conjecture, la réviser si l'effet
/// élargi la dément.
pub fn abduce(model: &Model, p: &Perception) -> Conjecture {
    let memory = model.memory;
    let reach = memory.reach(p);
    let mut out = Conjecture {
        height: p.height(),
        width: p.width,
        bytes: p.bytes,
        memory: (memory.length, memory.width),
        complete: memory.holds(p),
        held: Vec::new(),
        turns: Vec::new(),
        cells: 0,
        seeds: 0,
        raw: 0.0,
        bits: 0.0,
        last: None,
    };

    // La mémoire tient tout : une prise, une explication à étages, une conclusion.
    if out.complete {
        let grid = memory.load(p, (0, 0));
        let e = explain(model, &grid, reach);
        out.cells = e.cells as u64;
        out.seeds = e.cells as u64;
        if let Some(top) = e.stages.first() {
            out.seeds = top.mold.seeds.len() as u64;
            out.held = top
                .mold
                .rels
                .iter()
                .zip(&top.mold.uses)
                .map(|(&rel, &n)| Held { rel, since: 1, cells: u64::from(n) })
                .collect();
        }
        (out.raw, out.bits) = (e.raw, e.bits);
        out.last = Some(e);
        return out;
    }

    let mut window: Option<(Grid, (i32, i32))> = None;
    for (t, take) in memory.sweep(p).iter().enumerate() {
        let grid = memory.load(p, take.origin);
        let at = (take.origin.0 as i32, take.origin.1 as i32);
        let zone = Zone::of(take);
        let v = judge(model, &grid, reach, &zone, &out.held, at);

        let (uses, seeds) = match &v.mold {
            Some(m) => zone_uses(m, &zone),
            None => (Vec::new(), v.cells as u64),
        };
        let globals: Vec<Relation> = v
            .mold
            .as_ref()
            .map_or_else(Vec::new, |m| m.rels.iter().map(|r| r.globalize(at)).collect());
        if v.mv == Move::Revised {
            // la conclusion change : ne restent que les hypothèses de la nouvelle
            let old = std::mem::take(&mut out.held);
            out.held = globals
                .iter()
                .map(|&rel| {
                    old.iter()
                        .find(|h| h.rel == rel)
                        .cloned()
                        .unwrap_or(Held { rel, since: t + 1, cells: 0 })
                })
                .collect();
        }
        for (&rel, &n) in globals.iter().zip(&uses) {
            match out.held.iter().position(|h| h.rel == rel) {
                Some(k) => out.held[k].cells += n,
                None => out.held.push(Held { rel, since: t + 1, cells: n }),
            }
        }

        out.cells += v.cells as u64;
        out.seeds += seeds;
        out.raw += v.raw;
        out.bits += v.cost;
        out.turns.push(Turn {
            take: t + 1,
            origin: take.origin,
            mv: v.mv,
            observed: v.observed,
            cells: v.cells,
            raw: v.raw,
            bits: v.cost,
            refuted: v.refuted,
            holds: v.mold.as_ref().is_none_or(|m| m.matches(&grid)),
        });
        window = Some((grid, at));
    }

    // La dernière fenêtre, expliquée sous les hypothèses tenues, avec ses étages.
    if let Some((grid, at)) = window {
        let rels: Vec<Relation> = out.held.iter().map(|h| localize(h.rel, at)).collect();
        out.last = Some(explain_under(model, &grid, reach, &rels));
    }
    out
}

impl fmt::Display for Conjecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "perception  : {} lignes de {} octets au plus, {} octets",
            self.height, self.width, self.bytes
        )?;
        writeln!(
            f,
            "mémoire     : {} × {}, {} prise(s)",
            self.memory.0,
            self.memory.1,
            self.turns.len().max(1)
        )?;
        writeln!(
            f,
            "verdict     : {}",
            if self.complete {
                "conclusion — la mémoire tient l'effet entier et le Moule le régénère"
            } else {
                "conjecture — l'effet déborde la mémoire, un effet plus large peut changer la conclusion"
            }
        )?;
        if self.held.is_empty() {
            writeln!(f, "hypothèses  : aucune")?;
        } else {
            writeln!(f, "hypothèses  :")?;
            for (j, h) in self.held.iter().enumerate() {
                writeln!(f, "  H{} · {} · {} cellules · depuis la prise {}", j + 1, h.rel, h.cells, h.since)?;
            }
        }
        writeln!(f, "cellules    : {} perçues, {} graines", self.cells, self.seeds)?;
        let saved = if self.raw > 0.0 { 100.0 * (self.raw - self.bits) / self.raw } else { 0.0 };
        writeln!(
            f,
            "description : {:.1} bits au lieu de {:.1} ({saved:.1} % économisés)",
            self.bits, self.raw
        )?;
        if !self.turns.is_empty() {
            let count = |m: Move| self.turns.iter().filter(|t| t.mv == m).count();
            writeln!(
                f,
                "prises      : {} confirmées, {} révisées, {} sans hypothèse, {} relances de l'observateur, {} conclusions démenties",
                count(Move::Confirmed),
                count(Move::Revised),
                count(Move::Idle),
                self.turns.iter().filter(|t| t.observed).count(),
                self.turns.iter().map(|t| t.refuted).sum::<usize>()
            )?;
            for t in self.turns.iter().filter(|t| matches!(t.mv, Move::Opened | Move::Revised)) {
                writeln!(
                    f,
                    "  prise {} en ({}, {}) : {} · {:.1} → {:.1} bits sur {} cellules",
                    t.take, t.origin.0, t.origin.1, t.mv, t.raw, t.bits, t.cells
                )?;
            }
        }
        if let Some(e) = &self.last {
            let label = if self.complete { "étage" } else { "dernière fenêtre, étage" };
            for (k, s) in e.stages.iter().enumerate() {
                writeln!(f, "{label} {} · {:.1} bits", k + 1, s.bits.total())?;
                writeln!(f, "{}", s.mold)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Memory;

    #[test]
    fn localize_inverts_globalize() {
        for o in 0..8u8 {
            let rel = Relation { o, tr: 3, tc: -2 };
            assert_eq!(localize(rel.globalize((5, 7)), (5, 7)), rel);
        }
    }

    #[test]
    fn a_perception_that_fits_is_a_conclusion() {
        let model = Model::new(Memory::new(8, 16).unwrap(), 3);
        let c = abduce(&model, &Perception::read(b"abcabc\nabcabc\nabcabc\n"));
        assert!(c.complete && c.turns.is_empty());
    }

    #[test]
    fn a_wide_perception_is_a_conjecture() {
        let model = Model::new(Memory::new(4, 6).unwrap(), 3);
        let row = "abcdef".repeat(8);
        let data = vec![row.as_str(); 20].join("\n");
        let c = abduce(&model, &Perception::read(data.as_bytes()));
        assert!(!c.complete && c.turns.len() > 1);
        assert!(c.turns.iter().all(|t| t.holds));
        assert_eq!(c.cells, 20 * 48);
    }
}