use std::cmp::Reverse;
use std::fmt;

use crate::Model;
use crate::conclude::{self, CON_IN, Field, SEED, UNKNOWN};
+use crate::explain::{Mold, explain, explain_under};
use crate::memory::{ABSENT, Grid};
use crate::net::{Mlp, Rng, Trace, softmax};
use crate::observe::{self, Cand, MAX_HYP, OBS_IN, Scan, State, tally};
use crate::relation::{Reach, Relation};

/// Finalistes mis en lice (comme dans l'observateur).
const POOL: usize = 64;
/// Négatifs les mieux notés, et négatifs tirés au hasard, gardés au criblage.
const HARD: usize = 96;
const EASY: usize = 96;
/// Sous ce nombre de cellules, une relation n'est plus une cause.
const WORTH: usize = 4;
/// Part des lectures où le passé est ce que le réseau a conclu lui-même.
const MIX: f32 = 0.25;

#[derive(Clone, Debug)]
pub struct Config {
    pub rounds: usize,
    pub batch: usize,
    pub lr: f32,
    pub seed: u64,
    pub max_h: usize,
    pub max_w: usize,
    pub min_h: usize,
    pub min_w: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self { rounds: 1500, batch: 8, lr: 2e-3, seed: 1, max_h: 14, max_w: 20, min_h: 4, min_w: 6 }
    }
}

/// Un effet dont on connaît la genèse.
pub struct Sample {
    pub grid: Grid,
    pub reach: Reach,
    /// Longueur de chaque ligne.
    pub lens: Vec<usize>,
    /// Les hypothèses génératrices, de la plus utilisée à la moins utilisée.
    pub rels: Vec<Relation>,
    /// Par cellule : `SEED`, ou l'indice de sa relation + 1.
    pub cause: Vec<u8>,
}

/// La cause de p, si la relation l'atteint dans la forme `lens`.
fn reaches(lens: &[usize], reach: Reach, rel: Relation, p: (i32, i32)) -> Option<(i32, i32)> {
    let q = rel.apply(p);
    let inside = q.0 >= 0
        && q.1 >= 0
        && (q.0 as usize) < lens.len()
        && (q.1 as usize) < lens[q.0 as usize];
    (reach.allows(p, q) && inside).then_some(q)
}

fn support(lens: &[usize], reach: Reach, rel: Relation) -> usize {
    let mut n = 0;
    for (r, &len) in lens.iter().enumerate() {
        for c in 0..len {
            if reaches(lens, reach, rel, (r as i32, c as i32)).is_some() {
                n += 1;
            }
        }
    }
    n
}

/// Une relation génératrice : de préférence courte, parfois lointaine, parfois un miroir,
/// une rotation ou une transposition ; elle doit atteindre au moins un huitième des cellules.
fn draw_relation(rng: &mut Rng, lens: &[usize], reach: Reach, cells: usize) -> Option<Relation> {
    let h = lens.len() as i32;
    let w = lens.iter().copied().max().unwrap_or(0) as i32;
    for _ in 0..40 {
        let o = if rng.chance(0.45) { 0 } else { rng.below(8) as u8 };
        let (rmax, cmax) = if rng.chance(0.7) {
            (i32::min(3, h - 1), i32::min(4, w - 1))
        } else {
            (reach.r.min(h - 1), reach.c.min(w - 1))
        };
        let (dr, dc) = (rng.range(0, rmax), rng.range(-cmax, cmax));
        let rel = if o == 0 {
            Relation { o, tr: -dr, tc: -dc }
        } else {
            let p = (rng.range(h / 3, h - 1), rng.range(0, w - 1));
            Relation::through(o, p, (p.0 - dr, p.1 + dc))
        };
        if support(lens, reach, rel) * 8 >= cells {
            return Some(rel);
        }
    }
    None
}

fn label(rng: &mut Rng, k: usize) -> u8 {
    1 + rng.below(k) as u8
}

/// Qui explique quoi : une carte de régions, elle-même structurée (c'est ce que verront les
/// étages suivants).
fn regions(rng: &mut Rng, h: usize, w: usize, k: usize) -> Vec<u8> {
    let mut map = vec![1u8; h * w];
    match rng.below(6) {
        0 => {
            for l in map.iter_mut() {
                if rng.chance(0.2) {
                    *l = label(rng, k);
                }
            }
        }
        1 => {
            let b = 1 + rng.below(h / 2 + 1);
            let bands: Vec<u8> = (0..h.div_ceil(b)).map(|_| label(rng, k)).collect();
            for (i, l) in map.iter_mut().enumerate() {
                *l = bands[i / w / b];
            }
        }
        2 => {
            let b = 1 + rng.below(w / 2 + 1);
            let bands: Vec<u8> = (0..w.div_ceil(b)).map(|_| label(rng, k)).collect();
            for (i, l) in map.iter_mut().enumerate() {
                *l = bands[i % w / b];
            }
        }
        3 => {
            let (bh, bw) = (1 + rng.below(h / 2 + 1), 1 + rng.below(w / 2 + 1));
            let per = w.div_ceil(bw);
            let blocks: Vec<u8> = (0..h.div_ceil(bh) * per).map(|_| label(rng, k)).collect();
            for (i, l) in map.iter_mut().enumerate() {
                *l = blocks[i / w / bh * per + i % w / bw];
            }
        }
        4 => {
            let (pr, pc) = (1 + rng.below(4), 1 + rng.below(5));
            let tile: Vec<u8> = (0..pr * pc).map(|_| label(rng, k)).collect();
            for (i, l) in map.iter_mut().enumerate() {
                *l = tile[i / w % pr * pc + i % w % pc];
            }
        }
        _ => {
            for l in map.iter_mut() {
                *l = label(rng, k);
            }
        }
    }
    map
}

impl Sample {
    pub fn draw(rng: &mut Rng, cfg: &Config) -> Sample {
        let h = rng.range(cfg.min_h as i32, cfg.max_h as i32) as usize;
        let w = rng.range(cfg.min_w as i32, cfg.max_w as i32) as usize;
        let ragged = rng.chance(0.25);
        let lens: Vec<usize> =
            (0..h).map(|_| if ragged { w - rng.below(w / 3 + 1) } else { w }).collect();
        let cells: usize = lens.iter().sum();
        let reach = if rng.chance(0.7) {
            Reach { r: h as i32, c: w as i32 }
        } else {
            Reach { r: (h / 2).max(1) as i32, c: (w / 3).max(1) as i32 }
        };

        let want = if rng.chance(0.1) { 0 } else { 1 + rng.below(4) };
        let mut rels: Vec<Relation> = Vec::new();
        for _ in 0..want {
            if let Some(rel) = draw_relation(rng, &lens, reach, cells) {
                if !rels.contains(&rel) {
                    rels.push(rel);
                }
            }
        }

        // L'alphabet des graines : les réseaux ne le voient jamais.
        let alpha = [2usize, 3, 5, 10, 26, 64, 200][rng.below(7)];
        let skewed = rng.chance(0.5);
        let noise = [0.0f32, 0.0, 0.03, 0.1, 0.25][rng.below(5)];
        let map = if rels.is_empty() { Vec::new() } else { regions(rng, h, w, rels.len()) };

        let mut grid = Grid::new(h, w);
        let mut cause = vec![SEED; h * w];
        for (r, &len) in lens.iter().enumerate() {
            for c in 0..len {
                let (p, i) = ((r as i32, c as i32), r * w + c);
                let wanted = if rels.is_empty() || rng.chance(noise) { SEED } else { map[i] };
                let source = if wanted == SEED {
                    None
                } else {
                    reaches(&lens, reach, rels[usize::from(wanted) - 1], p)
                };
                if let Some(q) = source {
                    let y = grid.get(q.0, q.1);
                    grid.set(p.0, p.1, y);
                    cause[i] = wanted;
                } else {
                    let u = if skewed { rng.unit() * rng.unit() } else { rng.unit() };
                    let sym = ((u * alpha as f32) as usize).min(alpha - 1);
                    grid.set(p.0, p.1, 32 + sym as u16);
                }
            }
        }

        // Une relation qui explique trop peu n'est pas une cause ; les autres sont rangées
        // de la plus utilisée à la moins utilisée, comme l'observateur les rendra.
        let mut uses = vec![0usize; rels.len()];
        for &l in &cause {
            if l != SEED {
                uses[usize::from(l) - 1] += 1;
            }
        }
        let mut order: Vec<usize> = (0..rels.len()).filter(|&j| uses[j] >= WORTH).collect();
        order.sort_by_key(|&j| Reverse(uses[j]));
        let mut renum = vec![SEED; rels.len()];
        for (new, &old) in order.iter().enumerate() {
            renum[old] = new as u8 + 1;
        }
        for l in cause.iter_mut().filter(|l| **l != SEED) {
            *l = renum[usize::from(*l) - 1];
        }
        let rels: Vec<Relation> = order.iter().map(|&j| rels[j]).collect();
        Sample { grid, reach, lens, rels, cause }
    }

    /// Les hypothèses que reçoit le concluant : les vraies, parfois sans l'une d'elles,
    /// parfois avec des leurres. Les étiquettes suivent.
    fn offered(&self, rng: &mut Rng) -> (Vec<Relation>, Vec<u8>) {
        let (mut rels, mut labels) = (self.rels.clone(), self.cause.clone());
        if rels.len() > 1 && rng.chance(0.15) {
            let gone = rng.below(rels.len());
            rels.remove(gone);
            for l in labels.iter_mut().filter(|l| **l != SEED) {
                let j = usize::from(*l) - 1;
                if j == gone {
                    *l = SEED;
                } else if j > gone {
                    *l -= 1;
                }
            }
        }
        let cells: usize = self.lens.iter().sum();
        for _ in 0..rng.below(3) {
            if let Some(rel) = draw_relation(rng, &self.lens, self.reach, cells) {
                if !rels.contains(&rel) {
                    rels.push(rel);
                }
            }
        }
        (rels, labels)
    }

    /// Les hypothèses que l'observateur retient vraiment, et les étiquettes qui vont avec.
    fn seen_by(&self, net: &Mlp) -> (Vec<Relation>, Vec<u8>) {
        let rels: Vec<Relation> =
            observe::observe(net, &self.grid, self.reach).iter().map(|h| h.rel).collect();
        let labels = self
            .cause
            .iter()
            .map(|&l| {
                if l == SEED {
                    SEED
                } else {
                    let truth = self.rels[usize::from(l) - 1];
                    rels.iter().position(|r| *r == truth).map_or(SEED, |j| j as u8 + 1)
                }
            })
            .collect();
        (rels, labels)
    }
}

#[derive(Default, Clone, Copy)]
struct Acc {
    loss: f64,
    weight: f64,
}

impl Acc {
    fn mean(&self) -> f64 {
        self.loss / self.weight.max(1.0)
    }
}

/// Perte logistique pondérée : positifs et négatifs pèsent autant, le seuil est zéro.
fn fit(net: &mut Mlp, trace: &mut Trace, batch: &[([f32; OBS_IN], bool)], acc: &mut Acc) {
    let pos = batch.iter().filter(|b| b.1).count();
    let w_pos = ((batch.len() - pos) as f32 / pos.max(1) as f32).clamp(1.0, 16.0);
    for (x, positive) in batch {
        let (y, weight) = if *positive { (1.0f32, w_pos) } else { (-1.0, 1.0) };
        let m = y * net.forward(x, trace);
        let loss = if m > 0.0 { (-m).exp().ln_1p() } else { -m + m.exp().ln_1p() };
        net.backward(trace, -weight * y / (1.0 + m.clamp(-30.0, 30.0).exp()));
        acc.loss += f64::from(weight * loss);
        acc.weight += f64::from(weight);
    }
}

/// Une hypothèse en lice : ce qu'elle explique, et ce qu'elle a réellement produit.
struct Finalist {
    cand: Cand,
    set: Vec<u32>,
    truth: Vec<u32>,
}

/// Les cellules (indices dans `scan.cells`) que la relation génératrice `k` a produites.
fn caused(scan: &Scan, s: &Sample, k: usize) -> Vec<u32> {
    let want = k as u8 + 1;
    let mut out = Vec::new();
    for (i, &(r, c, _)) in scan.cells.iter().enumerate() {
        if s.cause[s.grid.index(r, c)] == want {
            out.push(i as u32);
        }
    }
    out
}

/// L'observateur : retenir les hypothèses génératrices, dans l'ordre où elles expliquent
/// encore quelque chose, puis s'arrêter.
fn teach_observer(net: &mut Mlp, s: &Sample, rng: &mut Rng, acc: &mut Acc) {
    let scan = Scan::new(&s.grid, s.reach);
    if scan.cells.len() < 2 {
        return;
    }
    let mut trace = Trace::default();
    let blank = State::new(scan.cells.len());

    // Le criblage : chaque hypothèse, jugée seule devant une mémoire sans explication.
    let (mut hits, mut misses) = (Vec::new(), Vec::new());
    for (i, c) in scan.cands.iter().enumerate() {
        if s.rels.contains(&c.rel) {
            hits.push(i);
        } else {
            let x = scan.features(c, c.agree as usize, &blank);
            misses.push((net.forward(&x, &mut trace), i));
        }
    }
    misses.sort_by(|a, b| b.0.total_cmp(&a.0));
    let blank_x = |i: usize| scan.features(&scan.cands[i], scan.cands[i].agree as usize, &blank);
    let mut batch: Vec<([f32; OBS_IN], bool)> = hits.iter().map(|&i| (blank_x(i), true)).collect();
    batch.extend(misses.iter().take(HARD).map(|m| (blank_x(m.1), false)));
    for _ in 0..EASY.min(misses.len()) {
        batch.push((blank_x(misses[rng.below(misses.len())].1), false));
    }
    fit(net, &mut trace, &batch, acc);

    // Les finalistes : les vraies hypothèses, puis les meilleures rivales selon le réseau.
    let rels: Vec<Relation> = hits
        .iter()
        .map(|&i| scan.cands[i].rel)
        .chain(misses.iter().map(|m| scan.cands[m.1].rel))
        .take(POOL)
        .collect();
    let mut pool: Vec<Finalist> = Vec::new();
    for rel in rels {
        let (support, agree) = tally(&scan.cells, &s.grid, s.reach, rel);
        if agree == 0 {
            continue;
        }
        let truth = s
            .rels
            .iter()
            .position(|r| *r == rel)
            .map_or_else(Vec::new, |k| caused(&scan, s, k));
        pool.push(Finalist {
            cand: Cand { rel, support, agree },
            set: scan.explained(&s.grid, s.reach, rel),
            truth,
        });
    }

    // Le maître retient la vraie hypothèse qui explique encore le plus ; à chaque état, une
    // hypothèse est positive si elle est vraie et a encore de quoi expliquer.
    let mut state = State::new(scan.cells.len());
    let mut used = vec![false; pool.len()];
    for _ in 0..MAX_HYP {
        let left: Vec<usize> = pool
            .iter()
            .enumerate()
            .map(|(j, f)| {
                if used[j] {
                    0
                } else {
                    f.truth.iter().filter(|&&i| !state.covered[i as usize]).count()
                }
            })
            .collect();
        let mut batch: Vec<([f32; OBS_IN], bool)> = Vec::new();
        for (j, f) in pool.iter().enumerate() {
            let gain = state.gain(&f.set);
            if used[j] || gain == 0 {
                continue;
            }
            batch.push((scan.features(&f.cand, gain, &state), left[j] >= WORTH));
        }
        fit(net, &mut trace, &batch, acc);
        let best = (0..pool.len()).filter(|&j| left[j] >= WORTH).max_by_key(|&j| (left[j], Reverse(j)));
        let Some(j) = best else { break };
        used[j] = true;
        state.take(&pool[j].set);
    }
}

/// Un choix de cause : softmax entre « aucune » (logit 0) et chaque hypothèse atteignante.
/// Retourne la conclusion du réseau, comme à l'usage.
fn choose(
    net: &mut Mlp,
    traces: &mut Vec<Trace>,
    options: &[(usize, [f32; CON_IN])],
    truth: u8,
    acc: &mut Acc,
) -> u8 {
    if options.is_empty() {
        return SEED;
    }
    if traces.len() < options.len() {
        traces.resize_with(options.len(), Trace::default);
    }
    let mut z = vec![0.0f32];
    for (t, (_, x)) in options.iter().enumerate() {
        z.push(net.forward(x, &mut traces[t]));
    }
    let target = options.iter().position(|o| o.0 as u8 + 1 == truth).map_or(0, |t| t + 1);
    let top = (1..z.len()).fold(0, |best, t| if z[t] > z[best] { t } else { best });
    softmax(&mut z);
    acc.loss -= f64::from(z[target].max(1e-9).ln());
    acc.weight += 1.0;
    for t in 0..options.len() {
        let hit = if target == t + 1 { 1.0 } else { 0.0 };
        net.backward(&traces[t], z[t + 1] - hit);
    }
    if top == 0 { SEED } else { options[top - 1].0 as u8 + 1 }
}

/// Le concluant : première lecture (le passé est la vérité, parfois sa propre conclusion),
/// puis relecture sur ses propres conclusions.
fn teach_concluder(
    net: &mut Mlp,
    s: &Sample,
    rels: &[Relation],
    labels: &[u8],
    rng: &mut Rng,
    acc: &mut Acc,
) {
    let field = Field::new(&s.grid, rels, s.reach);
    let g = &s.grid;
    let n = g.area();
    let absent = |i: usize| g.get((i / g.w) as i32, (i % g.w) as i32) == ABSENT;
    let mut traces: Vec<Trace> = Vec::new();

    let mut ctx = vec![UNKNOWN; n];
    for i in 0..n {
        if absent(i) {
            ctx[i] = SEED;
            continue;
        }
        let options = field.at(i, &ctx, false);
        let pick = choose(net, &mut traces, &options, labels[i], acc);
        ctx[i] = if rng.chance(MIX) { pick } else { labels[i] };
    }

    let prior = conclude::pass(net, &field, None);
    for i in 0..n {
        if !absent(i) {
            let options = field.at(i, &prior, true);
            choose(net, &mut traces, &options, labels[i], acc);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub round: usize,
    pub rounds: usize,
    pub observer: f64,
    pub concluder: f64,
}

impl fmt::Display for Progress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "tour {}/{} · observateur {:.4} · concluant {:.4}",
            self.round, self.rounds, self.observer, self.concluder
        )
    }
}

/// Entraîne les deux réseaux. À la seconde moitié, le concluant reçoit parfois les
/// hypothèses que l'observateur retient réellement, avec leurs défauts.
pub fn train(model: &mut Model, cfg: &Config, mut report: impl FnMut(&Progress)) {
    let mut rng = Rng::new(cfg.seed);
    for round in 0..cfg.rounds {
        let phase = round as f32 / cfg.rounds.max(1) as f32;
        let lr = cfg.lr * (0.1 + 0.45 * (1.0 + (std::f32::consts::PI * phase).cos()));
        let (mut obs, mut con) = (Acc::default(), Acc::default());
        for _ in 0..cfg.batch {
            let s = Sample::draw(&mut rng, cfg);
            teach_observer(&mut model.observer, &s, &mut rng, &mut obs);
            let (rels, labels) = if phase >= 0.5 && rng.chance(0.5) {
                s.seen_by(&model.observer)
            } else {
                s.offered(&mut rng)
            };
            teach_concluder(&mut model.concluder, &s, &rels, &labels, &mut rng, &mut con);
        }
        model.observer.step(lr, (1.0 / obs.weight.max(1.0)) as f32);
        model.concluder.step(lr, (1.0 / con.weight.max(1.0)) as f32);
        report(&Progress {
            round: round + 1,
            rounds: cfg.rounds,
            observer: obs.mean(),
            concluder: con.mean(),
        });
    }
}

/// Le résultat d'une épreuve sur des effets inédits.
#[derive(Clone, Copy, Debug, Default)]
pub struct Score {
    pub samples: usize,
    pub truth: usize,
    pub found: usize,
    pub spurious: usize,
    pub cells: usize,
    pub right: usize,
    pub seeds: usize,
    pub repaired: usize,
    pub holds: usize,
    pub saved: f64,
    pub oracle: f64,
}

/// Éprouve le modèle : l'observateur retrouve-t-il les hypothèses génératrices, le concluant
/// attribue-t-il les bonnes causes, le Moule régénère-t-il, la description raccourcit-elle ?
pub fn evaluate(model: &Model, samples: usize, cfg: &Config, seed: u64) -> Score {
    let mut rng = Rng::new(seed);
    let mut sc = Score::default();
    for _ in 0..samples {
        let s = Sample::draw(&mut rng, cfg);
        sc.samples += 1;

        let seen = observe::observe(&model.observer, &s.grid, s.reach);
        sc.truth += s.rels.len();
        sc.found += s.rels.iter().filter(|r| seen.iter().any(|h| h.rel == **r)).count();
        sc.spurious += seen.iter().filter(|h| !s.rels.contains(&h.rel)).count();

        let field = Field::new(&s.grid, &s.rels, s.reach);
        let guess = conclude::conclude(&model.concluder, &field);
        for (r, c, _) in s.grid.cells() {
            let i = s.grid.index(r, c);
            sc.cells += 1;
            sc.right += usize::from(guess[i] == s.cause[i]);
            sc.seeds += usize::from(s.cause[i] == SEED);
        }
        sc.repaired += Mold::project(&s.grid, &s.rels, &guess, s.reach).refuted.len();
        let e = explain(model, &s.grid, s.reach);
        sc.holds += usize::from(e.holds(&s.grid));
        if e.raw > 0.0 {
            sc.saved += (e.raw - e.bits) / e.raw;
        }
        let o = explain_under(model, &s.grid, s.reach, &s.rels);
        if o.raw > 0.0 {
            sc.oracle += (o.raw - o.bits) / o.raw;
        }
    }
    sc
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
        writeln!(f, "épreuve sur {} effets inédits", self.samples)?;
        writeln!(
            f,
            "  hypothèses génératrices retrouvées : {}/{} ({:.1} %), retenues à tort : {}",
            self.found,
            self.truth,
            pct(self.found, self.truth),
            self.spurious
        )?;
        writeln!(
            f,
            "  causes justes sous les vraies hypothèses : {}/{} ({:.1} %) · « toujours graine » : {:.1} % · réparées par le Moule : {}",
            self.right,
            self.cells,
            pct(self.right, self.cells),
            pct(self.seeds, self.cells),
            self.repaired
        )?;
        writeln!(f, "  Moules qui régénèrent l'effet : {}/{}", self.holds, self.samples)?;
        write!(
            f,
            "  économie moyenne de description : {:.1} % (sous les vraies hypothèses : {:.1} %)",
            100.0 * self.saved / self.samples.max(1) as f64,
            100.0 * self.oracle / self.samples.max(1) as f64
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Memory;

    #[test]
    fn samples_are_what_they_say() {
        let mut rng = Rng::new(11);
        let cfg = Config::default();
        for _ in 0..50 {
            let s = Sample::draw(&mut rng, &cfg);
            for (r, c, x) in s.grid.cells() {
                match s.cause[s.grid.index(r, c)] {
                    SEED => {}
                    k => {
                        let q = s.rels[usize::from(k) - 1].apply((r, c));
                        assert!(s.reach.allows((r, c), q));
                        assert_eq!(s.grid.get(q.0, q.1), x);
                    }
                }
            }
        }
    }

    #[test]
    fn training_runs_and_the_pipeline_holds() {
        let mut model = Model::new(Memory::new(16, 24).unwrap(), 5);
        let cfg = Config { rounds: 3, batch: 2, ..Config::default() };
        let mut seen = 0;
        train(&mut model, &cfg, |_| seen += 1);
        assert_eq!(seen, 3);
        let score = evaluate(&model, 4, &cfg, 99);
        assert_eq!(score.holds, score.samples);
    }
}