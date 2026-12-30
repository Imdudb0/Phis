//! Épisode : émission apprise (§8.4), compétition/promotion unique (§8.1),
//! survie couverte (§10.6), test du témoin (§10.3), rejeu scopé entraînement.
//! À l'inférence : argmax, pas de rollback — nouvelles émissions (§8.3, §10.2).

use crate::judge::{self, AcceptInfo, Cert, Reject};
use crate::moule::{Conclusion, Law, Moule, SegKind, Segment};
use crate::obs::Obs;
use crate::policy::{argmax, emit_features, item_features, sample, softmax, split_features, Cache, Policy};
use crate::rng::Rng;
use crate::zone::Matrix;

/// P12 : poids d'échelle du regret (hyperparamètre, pas un terme MDL).
pub const REGRET_W: f64 = 0.25;

#[derive(Clone, Copy)]
pub struct AgentCfg {
    pub ram_limit: usize,
    pub verify_budget: u64,
    pub cert_budget: u64,
    pub chunk: usize,
}

impl Default for AgentCfg {
    fn default() -> Self {
        AgentCfg { ram_limit: 1 << 20, verify_budget: 200_000, cert_budget: 200_000, chunk: 2 }
    }
}

#[derive(Clone, Copy)]
pub enum NetKind { Emit, Build }

/// Grad brut de ln π(choix), stocké par décision (petit : ~225 f64), mis à l'échelle à la fin.
pub struct Decision { pub net: NetKind, pub g: Vec<f64> }

pub struct EpisodeOut {
    pub reward: f64,
    pub covered: usize,
    pub n: usize,
    pub alive: bool,
    pub emissions: usize,
    pub accepted: usize,
    pub witness_revisions: usize,
    pub free_revisions: usize,
    pub terminal_penalty: f64,
    pub void_certified: bool,
    pub final_con: Option<Conclusion>,
    pub decisions: Vec<Decision>,
}

/// Le juge, pas le proposeur, certifie le vide (P15). Sentinelle split=0 ⇒ vide global.
pub fn judge_conclusion(obs: &Obs, con: &Conclusion, cap: usize, vb: &mut u64, cb: &mut u64) -> Result<AcceptInfo, Reject> {
    if con.split == 0 && con.c.is_empty() && con.moule.segs.is_empty() {
        return match judge::certify_global(obs, cap, cb) {
            Cert::Certified => Ok(AcceptInfo {
                terminal: vec![usize::MAX; obs.len()],
                law_covered: vec![false; obs.len()],
            }),
            Cert::Refuted => Err(Reject::VoidRefuted),
            Cert::BudgetOut => Err(Reject::Uncertified),
        };
    }
    judge::verify(obs, con, cap, vb)
}

fn widened_for(con: &Conclusion, n: usize) -> Conclusion {
    if con.split == 0 { return con.clone(); }
    judge::widened(con, n)
}

/// Menu de segments instancié depuis le langage inné, élagué par le primitif
/// d'égalité sur le premier atome (P11). Le choix est appris ; le juge filtre.
fn segment_menu(obs: &Obs, a: usize) -> Vec<Segment> {
    let n = obs.len();
    let mut items = Vec::new();
    for b in (a + 1)..=n {
        items.push(Segment { start: a, end: b, kind: SegKind::Void });
    }
    for p in 1..=a {
        if obs.class[a] != obs.class[a - p] { continue; }
        for b in (a + 2)..=n {
            items.push(Segment { start: a, end: b, kind: SegKind::Law(Law::Period { p }) });
        }
    }
    let hi = (2 * a).min(a + n);
    for axis2 in a..hi {
        let w = axis2 - a;
        if w == a || obs.class[w] != obs.class[a] { continue; }
        let bmax = n.min(axis2 + 1);
        for b in (a + 2)..=bmax {
            items.push(Segment { start: a, end: b, kind: SegKind::Law(Law::Mirror { axis2 }) });
        }
    }
    for src in 0..n {
        if src == a || obs.class[src] != obs.class[a] { continue; }
        let bmax = n.min(a + (n - src));
        for b in (a + 2)..=bmax {
            items.push(Segment { start: a, end: b, kind: SegKind::Law(Law::Copy { src }) });
        }
    }
    items
}

fn choose(probs: &[f64], rng: &mut Rng, infer: bool) -> usize {
    if infer { argmax(probs) } else { sample(probs, rng) }
}

fn build_conclusion(pol: &Policy, obs: &Obs, rng: &mut Rng, infer: bool, collect: bool, decisions: &mut Vec<Decision>) -> Conclusion {
    let n = obs.len();
    let mut feats: Vec<Vec<f64>> = Vec::with_capacity(n);
    feats.push(split_features(obs, 0)); // sentinelle vide global
    for s in 1..n { feats.push(split_features(obs, s)); }
    let caches: Vec<Cache> = feats.iter().map(|x| pol.build.forward(x)).collect();
    let scores: Vec<f64> = caches.iter().map(|c| c.score()).collect();
    let probs = softmax(&scores);
    let split = choose(&probs, rng, infer);
    if collect {
        let mut g = pol.build.zeros_grad();
        pol.build.grad_menu(&caches, &probs, split, 1.0, &mut g);
        decisions.push(Decision { net: NetKind::Build, g });
    }
    if split == 0 {
        return Conclusion { split: 0, c: Vec::new(), moule: Moule { segs: Vec::new() } };
    }
    let mut segs: Vec<Segment> = Vec::new();
    let mut cur = split;
    while cur < n {
        let items = segment_menu(obs, cur);
        let f2: Vec<Vec<f64>> = items.iter().map(|s| item_features(obs, split, s, &segs)).collect();
        let c2: Vec<Cache> = f2.iter().map(|x| pol.build.forward(x)).collect();
        let s2: Vec<f64> = c2.iter().map(|c| c.score()).collect();
        let p2 = softmax(&s2);
        let idx = choose(&p2, rng, infer);
        if collect {
            let mut g = pol.build.zeros_grad();
            pol.build.grad_menu(&c2, &p2, idx, 1.0, &mut g);
            decisions.push(Decision { net: NetKind::Build, g });
        }
        let seg = items[idx];
        cur = seg.end;
        segs.push(seg);
    }
    Conclusion { split, c: (0..split).collect(), moule: Moule { segs } }
}

/// Test du témoin (§10.3) : la nouvelle conclusion rendait-elle DÉJÀ compte de
/// E(t−1), chaque atome y ayant un témoin ? Si oui → l'ancienne était une erreur.
/// Sinon → révision gratuite (vraie rupture). Plancher de regret assumé (§10.4).
pub fn witness_test(trace: &Obs, m: usize, new: &Conclusion, budget: u64) -> bool {
    if m == 0 || new.split == 0 || new.split >= m { return false; }
    let mut pre = Obs::new();
    pre.extend(&trace.bytes[..m]);
    let mut segs = Vec::new();
    for s in &new.moule.segs {
        if s.start >= m { return false; } // atome sans témoin dans le préfixe
        let e = s.end.min(m);
        if let SegKind::Law(_) = s.kind {
            if e - s.start < 2 { return false; }
        }
        segs.push(Segment { start: s.start, end: e, kind: s.kind });
    }
    let con = Conclusion { split: new.split, c: new.c.clone(), moule: Moule { segs } };
    let mut b = budget;
    judge::verify(&pre, &con, m, &mut b).is_ok()
}

pub fn run_episode(pol: &Policy, stream: &[u8], rng: &mut Rng, cfg: &AgentCfg, infer: bool, collect: bool) -> EpisodeOut {
    let mut mat = Matrix::new(cfg.ram_limit);
    let mut decisions: Vec<Decision> = Vec::new();
    let mut pos = 0usize;
    let mut since = 0usize;
    let mut alive = false;
    let mut covered = 0usize;
    let mut emissions = 0usize;
    let mut accepted = 0usize;
    let mut witness_revisions = 0usize;
    let mut free_revisions = 0usize;
    let total = stream.len();

    while pos < total {
        let end = (pos + cfg.chunk.max(1)).min(total);
        let before = mat.trace.len();
        let k = mat.accumulate(&stream[pos..end]);
        pos += k;
        if k == 0 { break; }
        let n = mat.trace.len();

        // Re-vérification sur l'effet élargi : règle figée, liaisons re-projetées (§6.6).
        let mut failed_old: Option<Conclusion> = None;
        if let Some(cur) = mat.current.clone() {
            let w = widened_for(&cur, n);
            let mut vb = cfg.verify_budget;
            let mut cb = cfg.cert_budget;
            match judge_conclusion(&mat.trace, &w, mat.cap, &mut vb, &mut cb) {
                Ok(_) => { alive = true; }
                Err(_) => { alive = false; failed_old = Some(cur); }
            }
        }

        // Émission = acte appris (§8.4). Attendre la fin = survie nulle (§10.7).
        let feats = emit_features(&mat.trace, before, mat.current.is_some(), alive, since);
        let cache = pol.emit.forward(&feats);
        let choice = choose(&cache.probs, rng, infer);
        if collect {
            let mut g = pol.emit.zeros_grad();
            pol.emit.grad_logp(&cache, choice, 1.0, &mut g);
            decisions.push(Decision { net: NetKind::Emit, g });
        }
        since += 1;

        if choice == 1 {
            emissions += 1;
            since = 0;
            let built = build_conclusion(pol, &mat.trace, rng, infer, collect, &mut decisions);
            let mut vb = cfg.verify_budget;
            let mut cb = cfg.cert_budget;
            let res = judge_conclusion(&mat.trace, &built, mat.cap, &mut vb, &mut cb);
            if res.is_ok() {
                if failed_old.is_some() {
                    if witness_test(&mat.trace, before, &built, cfg.verify_budget) {
                        witness_revisions += 1;
                    } else {
                        free_revisions += 1;
                    }
                }
                mat.current = Some(built); // promotion unique (§8.1)
                alive = true;
                accepted += 1;
            }
        }
        if alive { covered += k; }
    }

    // Terminaison (§9.5) : pénalité seulement si vide NON certifié quand structure existe.
    let n = mat.trace.len();
    let mut terminal_penalty = 0.0;
    let mut void_certified = false;
    if alive {
        if let Some(c) = &mat.current {
            if c.split == 0 { void_certified = true; }
        }
    } else {
        let mut cb = cfg.cert_budget;
        match judge::certify_global(&mat.trace, mat.cap, &mut cb) {
            Cert::Certified => { void_certified = true; }
            _ => { terminal_penalty = 1.0; }
        }
    }
    let nf = n.max(1) as f64;
    let reward = covered as f64 / nf - REGRET_W * witness_revisions as f64 - terminal_penalty;

    EpisodeOut {
        reward, covered, n, alive, emissions, accepted,
        witness_revisions, free_revisions, terminal_penalty, void_certified,
        final_con: mat.current, decisions,
    }
}

/// Sortie strictement réduite aux octets de C, pointés dans E (§8.5).
pub fn pointed_output(stream: &[u8], con: &Conclusion) -> Vec<u8> {
    con.c.iter().map(|&p| stream[p]).collect()
}

pub struct InferenceOut {
    pub conclusion: Option<Conclusion>,
    pub output: Vec<u8>,
    pub alive: bool,
    pub void_certified: bool,
    pub covered: usize,
    pub n: usize,
    pub emissions: usize,
}

pub fn infer(pol: &Policy, stream: &[u8], cfg: &AgentCfg) -> InferenceOut {
    let mut rng = Rng::new(0); // argmax : déterministe, rng non consommé
    let ep = run_episode(pol, stream, &mut rng, cfg, true, false);
    let output = match &ep.final_con {
        Some(c) if ep.alive => pointed_output(stream, c),
        _ => Vec::new(),
    };
    InferenceOut {
        conclusion: ep.final_con, output, alive: ep.alive,
        void_certified: ep.void_certified, covered: ep.covered, n: ep.n, emissions: ep.emissions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obs::apply_sigma;

    fn obs_of(bs: &[u8]) -> Obs { let mut o = Obs::new(); o.extend(bs); o }

    #[test]
    fn plancher_regret_temoin() {
        // §10.4 : "ababa" — période 2 et période 3 empiriquement équivalentes.
        let o5 = obs_of(b"ababa");
        let old = Conclusion {
            split: 3, c: vec![0, 1, 2],
            moule: Moule { segs: vec![Segment { start: 3, end: 5, kind: SegKind::Law(Law::Period { p: 3 }) }] },
        };
        let mut b = 1_000_000;
        assert!(judge::verify(&o5, &old, 5, &mut b).is_ok());
        let o6 = obs_of(b"ababab");
        let w = judge::widened(&old, 6);
        let mut b = 1_000_000;
        assert!(judge::verify(&o6, &w, 6, &mut b).is_err());
        let new = Conclusion {
            split: 2, c: vec![0, 1],
            moule: Moule { segs: vec![Segment { start: 2, end: 6, kind: SegKind::Law(Law::Period { p: 2 }) }] },
        };
        let mut b = 1_000_000;
        assert!(judge::verify(&o6, &new, 6, &mut b).is_ok());
        // La nouvelle rendait déjà compte du préfixe ⇒ erreur comptée : plancher > 0.
        assert!(witness_test(&o6, 5, &new, 1_000_000));
    }

    #[test]
    fn rupture_gratuite() {
        let o = obs_of(b"abababcccc");
        let new = Conclusion {
            split: 2, c: vec![0, 1],
            moule: Moule {
                segs: vec![
                    Segment { start: 2, end: 6, kind: SegKind::Law(Law::Period { p: 2 }) },
                    Segment { start: 6, end: 10, kind: SegKind::Void },
                ],
            },
        };
        let mut b = 1_000_000;
        assert!(judge::verify(&o, &new, 10, &mut b).is_ok());
        assert!(!witness_test(&o, 6, &new, 1_000_000)); // atome sans témoin au préfixe ⇒ gratuit
    }

    #[test]
    fn equivariance_bout_en_bout() {
        let mut rng = Rng::new(5);
        let pol = Policy::new(&mut rng);
        let cfg = AgentCfg::default();
        let bs = b"ababababab";
        let mut sigma = [0u8; 256];
        for i in 0..256 { sigma[i] = (i as u8).wrapping_mul(7).wrapping_add(13); }
        let a = infer(&pol, bs, &cfg);
        let b = infer(&pol, &apply_sigma(bs, &sigma), &cfg);
        assert_eq!(a.conclusion, b.conclusion);
        assert_eq!(b.output, apply_sigma(&a.output, &sigma));
    }

    #[test]
    fn void_global_bruit_distinct() {
        let mut rng = Rng::new(6);
        let pol = Policy::new(&mut rng);
        let bs: Vec<u8> = (0..24u8).collect();
        let out = infer(&pol, &bs, &AgentCfg::default());
        assert!(out.void_certified);
        assert!(out.output.is_empty());
    }

    #[test]
    fn sortie_pointee_C() {
        let con = Conclusion {
            split: 2, c: vec![0, 1],
            moule: Moule { segs: vec![Segment { start: 2, end: 8, kind: SegKind::Law(Law::Period { p: 2 }) }] },
        };
        assert_eq!(pointed_output(b"abababab", &con), b"ab".to_vec());
    }
}