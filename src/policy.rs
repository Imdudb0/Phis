//! Procédure APPRISE (poids de procédure, §1.1) : MLP tanh + softmax, REINFORCE.
//! Entrées 100 % value-blind : dérivées de O(E) par ops gelées (position+égalité).
//! Les poids ne stockent aucun pattern : ils scorrent des hypothèses et décident
//! l'émission. Le menu de candidats est l'instanciation du langage inné ancrée par
//! le primitif d'égalité (P11) ; la sélection/composition/émission sont apprises.
//! Aucun proposeur codé en dur à l'inférence : argmax sur scores appris.

use crate::moule::{Law, SegKind, Segment};
use crate::obs::Obs;
use crate::rng::Rng;
use std::collections::HashMap;

pub const EMIT_F: usize = 12;
pub const BUILD_F: usize = 12;
pub const HIDDEN: usize = 16;
pub const GRAD_CLIP: f64 = 5.0; // hyperparamètre d'optimisation, pas un terme MDL

pub fn softmax(logits: &[f64]) -> Vec<f64> {
    let mut m = f64::NEG_INFINITY;
    for &x in logits { if x > m { m = x; } }
    let mut out: Vec<f64> = logits.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = out.iter().sum();
    for x in &mut out { *x /= s; }
    out
}

pub fn argmax(probs: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..probs.len() { if probs[i] > probs[best] { best = i; } }
    best
}

pub fn sample(probs: &[f64], rng: &mut Rng) -> usize {
    let u = rng.unit();
    let mut acc = 0.0;
    for i in 0..probs.len() {
        acc += probs[i];
        if u < acc { return i; }
    }
    probs.len() - 1
}

pub struct Cache {
    pub x: Vec<f64>,
    pub h: Vec<f64>,
    pub logits: Vec<f64>,
    pub probs: Vec<f64>,
}

impl Cache {
    pub fn score(&self) -> f64 { self.logits[0] }
}

pub struct Mlp {
    pub nin: usize,
    pub nh: usize,
    pub nout: usize,
    pub w1: Vec<f64>, // nh × nin
    pub b1: Vec<f64>,
    pub w2: Vec<f64>, // nout × nh
    pub b2: Vec<f64>,
}

impl Mlp {
    pub fn new(nin: usize, nh: usize, nout: usize, rng: &mut Rng) -> Self {
        let s1 = 1.0 / (nin as f64).sqrt();
        let s2 = 1.0 / (nh as f64).sqrt();
        let mut w1 = Vec::with_capacity(nh * nin);
        for _ in 0..(nh * nin) { let u = rng.unit(); w1.push((2.0 * u - 1.0) * s1); }
        let mut w2 = Vec::with_capacity(nout * nh);
        for _ in 0..(nout * nh) { let u = rng.unit(); w2.push((2.0 * u - 1.0) * s2); }
        Mlp { nin, nh, nout, w1, b1: vec![0.0; nh], w2, b2: vec![0.0; nout] }
    }

    pub fn nparams(&self) -> usize { self.nh * self.nin + self.nh + self.nout * self.nh + self.nout }
    pub fn zeros_grad(&self) -> Vec<f64> { vec![0.0; self.nparams()] }

    pub fn forward(&self, x: &[f64]) -> Cache {
        debug_assert_eq!(x.len(), self.nin);
        let mut h = vec![0.0; self.nh];
        for j in 0..self.nh {
            let mut a = self.b1[j];
            for i in 0..self.nin { a += self.w1[j * self.nin + i] * x[i]; }
            h[j] = a.tanh();
        }
        let mut logits = vec![0.0; self.nout];
        for o in 0..self.nout {
            let mut a = self.b2[o];
            for j in 0..self.nh { a += self.w2[o * self.nh + j] * h[j]; }
            logits[o] = a;
        }
        let probs = softmax(&logits);
        Cache { x: x.to_vec(), h, logits, probs }
    }

    fn offsets(&self) -> (usize, usize, usize) {
        let a = self.nh * self.nin;
        let b = a + self.nh;
        let c = b + self.nout * self.nh;
        (a, b, c)
    }

    fn backprop(&self, c: &Cache, dl: &[f64], scale: f64, g: &mut [f64]) {
        let (a, b, cend) = self.offsets();
        let mut dh = vec![0.0; self.nh];
        for o in 0..self.nout {
            for j in 0..self.nh { dh[j] += dl[o] * self.w2[o * self.nh + j]; }
        }
        for j in 0..self.nh {
            let pre = dh[j] * (1.0 - c.h[j] * c.h[j]);
            g[a + j] += scale * pre;
            for i in 0..self.nin { g[j * self.nin + i] += scale * pre * c.x[i]; }
        }
        for o in 0..self.nout {
            g[cend + o] += scale * dl[o];
            for j in 0..self.nh { g[b + o * self.nh + j] += scale * dl[o] * c.h[j]; }
        }
    }

    /// Grad de ln π(chosen) pour un softmax sur les sorties du réseau.
    pub fn grad_logp(&self, c: &Cache, chosen: usize, scale: f64, g: &mut [f64]) {
        let mut dl = vec![0.0; self.nout];
        for o in 0..self.nout { dl[o] = (if o == chosen { 1.0 } else { 0.0 }) - c.probs[o]; }
        self.backprop(c, &dl, scale, g);
    }

    /// Grad de ln π(chosen) pour un softmax sur un MENU d'items scorés (nout = 1).
    pub fn grad_menu(&self, caches: &[Cache], probs: &[f64], chosen: usize, scale: f64, g: &mut [f64]) {
        debug_assert_eq!(caches.len(), probs.len());
        for i in 0..caches.len() {
            let d = (if i == chosen { 1.0 } else { 0.0 }) - probs[i];
            let dl = [d];
            self.backprop(&caches[i], &dl, scale, g);
        }
    }

    /// Ascension SGD (REINFORCE), clip de norme global.
    pub fn apply(&mut self, g: &[f64], lr: f64) {
        let mut norm = 0.0;
        for &x in g { norm += x * x; }
        let norm = norm.sqrt();
        let k = if norm > GRAD_CLIP { GRAD_CLIP / norm } else { 1.0 };
        let lr = lr * k;
        for (w, gw) in self.w1.iter_mut().zip(&g[..self.nh * self.nin]) { *w += lr * gw; }
        let (a, b, c) = self.offsets();
        for j in 0..self.nh { self.b1[j] += lr * g[a + j]; }
        for (w, gw) in self.w2.iter_mut().zip(&g[b..c]) { *w += lr * gw; }
        for o in 0..self.nout { self.b2[o] += lr * g[c + o]; }
    }

    pub fn param_get(&self, k: usize) -> f64 {
        let (a, b, c) = self.offsets();
        if k < a { self.w1[k] } else if k < b { self.b1[k - a] } else if k < c { self.w2[k - b] } else { self.b2[k - c] }
    }

    pub fn param_set(&mut self, k: usize, v: f64) {
        let (a, b, c) = self.offsets();
        if k < a { self.w1[k] = v; } else if k < b { self.b1[k - a] = v; } else if k < c { self.w2[k - b] = v; } else { self.b2[k - c] = v; }
    }
}

pub struct Policy {
    pub emit: Mlp,  // EMIT_F → 2 : attendre / émettre (§8.4, acte appris)
    pub build: Mlp, // BUILD_F → 1 : score d'item (split, loi, vide)
    pub baseline_emit: f64,
    pub baseline_build: f64,
}

impl Policy {
    pub fn new(rng: &mut Rng) -> Self {
        let emit = Mlp::new(EMIT_F, HIDDEN, 2, rng);
        let build = Mlp::new(BUILD_F, HIDDEN, 1, rng);
        Policy { emit, build, baseline_emit: 0.0, baseline_build: 0.0 }
    }
}

// ---------------------------------------------------------------------------
// Features gelées, value-blind, équivariantes (primitifs position + égalité).
// ---------------------------------------------------------------------------

pub fn emit_features(obs: &Obs, delta_start: usize, has_current: bool, alive: bool, since_emit: usize) -> Vec<f64> {
    let n = obs.len().max(1);
    let nf = n as f64;
    let class_frac = obs.classes() as f64 / nf;
    let mut best = 0.0f64;
    let mut bestp = 0usize;
    let pmax = (n / 2).min(16);
    for p in 1..=pmax {
        let mut hit = 0usize;
        let mut tot = 0usize;
        for t in p..n { tot += 1; if obs.class[t] == obs.class[t - p] { hit += 1; } }
        let r = if tot > 0 { hit as f64 / tot as f64 } else { 0.0 };
        if r > best { best = r; bestp = p; }
    }
    let mut run = 1usize;
    let mut maxrun = 1usize;
    for t in 1..n {
        if obs.class[t] == obs.class[t - 1] { run += 1; if run > maxrun { maxrun = run; } } else { run = 1; }
    }
    let mut seen: HashMap<(u32, u32), ()> = HashMap::new();
    let mut distinct = 0usize;
    for t in 1..n {
        let k = (obs.class[t - 1], obs.class[t]);
        if seen.insert(k, ()).is_none() { distinct += 1; }
    }
    let bigram_rep = if n > 1 { ((n - 1) - distinct) as f64 / (n - 1) as f64 } else { 0.0 };
    let mut nov = 0usize;
    let mut cnt = 0usize;
    for i in delta_start..obs.len() {
        cnt += 1;
        if obs.first[obs.class[i] as usize] == i { nov += 1; }
    }
    let novelty = if cnt > 0 { nov as f64 / cnt as f64 } else { 0.0 };
    vec![
        nf.ln_1p() / 64f64.ln_1p(),
        class_frac,
        best,
        bestp as f64 / 16.0,
        maxrun as f64 / nf,
        bigram_rep,
        novelty,
        if has_current { 1.0 } else { 0.0 },
        if alive { 1.0 } else { 0.0 },
        since_emit as f64 / nf,
        (obs.len() as f64).min(64.0) / 64.0,
        1.0,
    ]
}

pub fn split_features(obs: &Obs, s: usize) -> Vec<f64> {
    let n = obs.len();
    let nf = n.max(1) as f64;
    let suf = n - s;
    let mut seen = vec![false; obs.classes()];
    let mut distinct = 0usize;
    for t in s..n {
        let c = obs.class[t] as usize;
        if !seen[c] { seen[c] = true; distinct += 1; }
    }
    let suf_rep = if suf > 0 { 1.0 - distinct as f64 / suf as f64 } else { 0.0 };
    let mut pseen = vec![false; obs.classes()];
    let mut pdistinct = 0usize;
    for t in 0..s {
        let c = obs.class[t] as usize;
        if !pseen[c] { pseen[c] = true; pdistinct += 1; }
    }
    let mut best = 0.0f64;
    let pmax = (suf / 2).min(8);
    for p in 1..=pmax {
        let mut hit = 0usize;
        let mut tot = 0usize;
        for t in (s + p)..n { tot += 1; if obs.class[t] == obs.class[t - p] { hit += 1; } }
        let r = if tot > 0 { hit as f64 / tot as f64 } else { 0.0 };
        if r > best { best = r; }
    }
    let boundary = if s > 0 && obs.class[s] == obs.class[s - 1] { 1.0 } else { 0.0 };
    let axis2 = 2 * s - 1;
    let mut mhit = 0usize;
    let mut mtot = 0usize;
    for t in s..n.min(2 * s) {
        let w = axis2 - t;
        mtot += 1;
        if obs.class[t] == obs.class[w] { mhit += 1; }
    }
    let mirror = if mtot > 0 { mhit as f64 / mtot as f64 } else { 0.0 };
    let mut chit = 0usize;
    for t in s..n { if obs.class[t] == obs.class[t - s] { chit += 1; } }
    let copyrate = if suf > 0 { chit as f64 / suf as f64 } else { 0.0 };
    let novelty = if obs.first[obs.class[s] as usize] == s { 1.0 } else { 0.0 };
    vec![
        s as f64 / nf,
        pdistinct as f64 / (s.max(1)) as f64,
        suf_rep,
        best,
        boundary,
        if s > pdistinct { 1.0 } else { 0.0 },
        suf as f64 / nf,
        1.0 - (2.0 * s as f64 - nf).abs() / nf,
        mirror,
        copyrate,
        novelty,
        1.0,
    ]
}

/// Chaîne backward via C = 0..split (P8) + segments déjà construits.
/// Feature conservative : le juge, lui, vérifie la conclusion complète.
fn resolves(obs: &Obs, split: usize, built: &[Segment], w: usize) -> bool {
    let n = obs.len();
    let mut cur = w;
    for _ in 0..=n {
        if cur < split { return true; }
        let seg = built.iter().find(|s| s.start <= cur && cur < s.end);
        match seg {
            Some(sg) => match sg.kind {
                SegKind::Law(l) => match l.witness(sg.start, cur, n) {
                    Some(nx) => cur = nx,
                    None => return false,
                },
                SegKind::Void => return false,
            },
            None => return false,
        }
    }
    false
}

pub fn item_features(obs: &Obs, split: usize, seg: &Segment, built: &[Segment]) -> Vec<f64> {
    let n = obs.len();
    let nf = n.max(1) as f64;
    let mut kind = [0.0f64; 4];
    let mut match_rate = 0.0;
    let mut direct = 0.0;
    let mut resolved = 0.0;
    let mut param = 0.0;
    if let SegKind::Law(law) = seg.kind {
        match law {
            Law::Period { p } => { kind[0] = 1.0; param = p as f64 / nf; }
            Law::Mirror { axis2 } => { kind[1] = 1.0; param = axis2 as f64 / (2.0 * nf); }
            Law::Copy { src } => { kind[2] = 1.0; param = src as f64 / nf; }
        }
        let len = seg.end - seg.start;
        let mut hit = 0usize;
        let mut dir = 0usize;
        let mut res = 0usize;
        for t in seg.start..seg.end {
            if let Some(w) = law.witness(seg.start, t, n) {
                if obs.class[w] == obs.class[t] { hit += 1; }
                if w < split { dir += 1; }
                if resolves(obs, split, built, w) { res += 1; }
            }
        }
        match_rate = hit as f64 / len as f64;
        direct = dir as f64 / len as f64;
        resolved = res as f64 / len as f64;
    } else {
        kind[3] = 1.0;
    }
    vec![
        kind[0], kind[1], kind[2], kind[3],
        (seg.end - seg.start) as f64 / ((n - split).max(1)) as f64,
        match_rate,
        direct,
        param,
        seg.start as f64 / nf,
        if seg.end == n { 1.0 } else { 0.0 },
        resolved,
        1.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obs::apply_sigma;

    fn lnprob(m: &Mlp, x: &[f64], chosen: usize) -> f64 {
        let c = m.forward(x);
        c.probs[chosen].ln()
    }

    fn menu_lnprob(m: &Mlp, xs: &[Vec<f64>], chosen: usize) -> f64 {
        let scores: Vec<f64> = xs.iter().map(|x| m.forward(x).score()).collect();
        let p = softmax(&scores);
        p[chosen].ln()
    }

    #[test]
    fn gradient_softmax_diff_fines() {
        let mut rng = Rng::new(11);
        let mut m = Mlp::new(3, 4, 2, &mut rng);
        let x = vec![0.3, -0.7, 1.0];
        let chosen = 1;
        let c = m.forward(&x);
        let mut g = m.zeros_grad();
        m.grad_logp(&c, chosen, 1.0, &mut g);
        let eps = 1e-6;
        for k in 0..m.nparams() {
            let old = m.param_get(k);
            m.param_set(k, old + eps);
            let l1 = lnprob(&m, &x, chosen);
            m.param_set(k, old - eps);
            let l2 = lnprob(&m, &x, chosen);
            m.param_set(k, old);
            let num = (l1 - l2) / (2.0 * eps);
            assert!((num - g[k]).abs() < 1e-4, "param {k}: num={num} ana={}", g[k]);
        }
    }

    #[test]
    fn gradient_menu_diff_fines() {
        let mut rng = Rng::new(12);
        let mut m = Mlp::new(BUILD_F, HIDDEN, 1, &mut rng);
        let xs: Vec<Vec<f64>> = (0..3).map(|i| {
            (0..BUILD_F).map(|j| ((i * 7 + j) as f64 * 0.13).sin()).collect()
        }).collect();
        let chosen = 1;
        let caches: Vec<Cache> = xs.iter().map(|x| m.forward(x)).collect();
        let scores: Vec<f64> = caches.iter().map(|c| c.score()).collect();
        let probs = softmax(&scores);
        let mut g = m.zeros_grad();
        m.grad_menu(&caches, &probs, chosen, 1.0, &mut g);
        let eps = 1e-6;
        for k in 0..m.nparams() {
            let old = m.param_get(k);
            m.param_set(k, old + eps);
            let l1 = menu_lnprob(&m, &xs, chosen);
            m.param_set(k, old - eps);
            let l2 = menu_lnprob(&m, &xs, chosen);
            m.param_set(k, old);
            let num = (l1 - l2) / (2.0 * eps);
            assert!((num - g[k]).abs() < 1e-4, "param {k}: num={num} ana={}", g[k]);
        }
    }

    #[test]
    fn features_equivariantes() {
        let mut sigma = [0u8; 256];
        for i in 0..256 { sigma[i] = (i as u8).wrapping_mul(7).wrapping_add(13); }
        // permutation bijective : multiplier par 7 (impair) + 13 est une bijection de Z/256
        let bs = b"abracadabra";
        let mut a = Obs::new(); a.extend(bs);
        let mut b = Obs::new(); b.extend(&apply_sigma(bs, &sigma));
        assert_eq!(emit_features(&a, 4, true, false, 2), emit_features(&b, 4, true, false, 2));
        assert_eq!(split_features(&a, 3), split_features(&b, 3));
    }

    #[test]
    fn softmax_somme_un() {
        let p = softmax(&[1.0, 2.0, 3.0]);
        let s: f64 = p.iter().sum();
        assert!((s - 1.0).abs() < 1e-12);
    }
}