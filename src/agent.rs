use crate::judge::{self, AcceptInfo, Cert, Reject};
use crate::obs::Obs;
use crate::rng::Rng;
use crate::zone::Matrix;
use crate::moule::{Conclusion, Join, Law, Moule, SegKind, Segment};
use crate::policy::{cmode_features, cpos_features, join_candidates, join_features};

/// P12 : poids d'échelle du regret (hyperparamètre, pas un terme MDL).
pub const REGRET_W: f64 = 0.25;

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
    pub trace: Vec<String>
}

fn widened_for(con: &Conclusion, n: usize) -> Conclusion {
    if con.split == 0 { return con.clone(); }
    judge::widened(con, n)
}

fn choose(probs: &[f64], rng: &mut Rng, infer: bool) -> usize {
    if infer { argmax(probs) } else { sample(probs, rng) }
}

fn build_conclusion(pol: &Policy, obs: &Obs, rng: &mut Rng, infer: bool, collect: bool,
                    decisions: &mut Vec<Decision>, cap_bind: usize) -> Conclusion {
    let n = obs.len();
    // 1) split
    let feats: Vec<Vec<f64>> = (0..n).map(|s| split_features(obs, s)).collect();
    let caches: Vec<Cache> = feats.iter().map(|x| pol.build.forward(x)).collect();
    let probs = softmax(&caches.iter().map(|c| c.score()).collect::<Vec<f64>>());
    let split = choose(&probs, rng, infer);
    if collect {
        let mut g = pol.build.zeros_grad();
        pol.build.grad_menu(&caches, &probs, split, 1.0, &mut g);
        decisions.push(Decision { net: NetKind::Build, g });
    }
    if split == 0 { return Conclusion { split: 0, c: Vec::new(), moule: Moule { segs: Vec::new(), joins: Vec::new() } }; }
    // 2) mode de C : 0 = plein (C = P_R), 1 = épars (pointage)
    let fm: Vec<Vec<f64>> = (0..2).map(|m| cmode_features(obs, split, m)).collect();
    let cm: Vec<Cache> = fm.iter().map(|x| pol.build.forward(x)).collect();
    let pm = softmax(&cm.iter().map(|c| c.score()).collect::<Vec<f64>>());
    let mode = choose(&pm, rng, infer);
    if collect {
        let mut g = pol.build.zeros_grad();
        pol.build.grad_menu(&cm, &pm, mode, 1.0, &mut g);
        decisions.push(Decision { net: NetKind::Build, g });
    }
    let mut c: Vec<usize> = Vec::new();
    if mode == 0 { c = (0..split).collect(); }
    else {
        for p in 0..split {
            let fp = vec![cpos_features(obs, split, p, &c, 0), cpos_features(obs, split, p, &c, 1)];
            let cp: Vec<Cache> = fp.iter().map(|x| pol.build.forward(x)).collect();
            let pp = softmax(&cp.iter().map(|x| x.score()).collect::<Vec<f64>>());
            let inc = choose(&pp, rng, infer);
            if collect {
                let mut g = pol.build.zeros_grad();
                pol.build.grad_menu(&cp, &pp, inc, 1.0, &mut g);
                decisions.push(Decision { net: NetKind::Build, g });
            }
            if inc == 1 { c.push(p); }
        }
    }
    // 3) joins de transit (menu appris, arrêt appris, borné par slots + borne de recherche)
    let mut joins: Vec<Join> = Vec::new();
    let cands = join_candidates(obs, split);
    while !cands.is_empty() && joins.len() < 8 && c.len() + joins.len() < cap_bind {
        let mut items: Vec<Option<Join>> = vec![None];
        for j in &cands { if !joins.contains(j) { items.push(Some(*j)); } }
        if items.len() == 1 { break; }
        let fj: Vec<Vec<f64>> = items.iter().map(|it| join_features(obs, split, it, &joins)).collect();
        let cj: Vec<Cache> = fj.iter().map(|x| pol.build.forward(x)).collect();
        let pj = softmax(&cj.iter().map(|x| x.score()).collect::<Vec<f64>>());
        let idx = choose(&pj, rng, infer);
        if collect {
            let mut g = pol.build.zeros_grad();
            pol.build.grad_menu(&cj, &pj, idx, 1.0, &mut g);
            decisions.push(Decision { net: NetKind::Build, g });
        }
        match items[idx] { None => break, Some(j) => joins.push(j) }
    }
    // 4) segments de la portion-effet
    let mut segs: Vec<Segment> = Vec::new();
    let mut cur = split;
    while cur < n {
        let items = segment_menu(obs, cur);
        let f2: Vec<Vec<f64>> = items.iter().map(|s| item_features(obs, split, s, &segs)).collect();
        let c2: Vec<Cache> = f2.iter().map(|x| pol.build.forward(x)).collect();
        let p2 = softmax(&c2.iter().map(|c| c.score()).collect::<Vec<f64>>());
        let idx = choose(&p2, rng, infer);
        if collect {
            let mut g = pol.build.zeros_grad();
            pol.build.grad_menu(&c2, &p2, idx, 1.0, &mut g);
            decisions.push(Decision { net: NetKind::Build, g });
        }
        let seg = items[idx]; cur = seg.end; segs.push(seg);
    }
    Conclusion { split, c, moule: Moule { segs, joins } }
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
    pub trace: Vec<String>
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

pub fn judge_conclusion(obs: &Obs, con: &Conclusion, cap_bind: usize, vb: &mut u64, cb: &mut u64) -> Result<AcceptInfo, Reject> {
    if con.split == 0 && con.c.is_empty() && con.moule.segs.is_empty() {
        return match judge::certify_global(obs, cap_bind, cb) {
            Cert::Certified => Ok(AcceptInfo { terminal: vec![usize::MAX; obs.len()],
                                              law_covered: vec![false; obs.len()],
                                              transit: vec![false; 0] }),
            Cert::Refuted => Err(Reject::VoidRefuted),
            Cert::BudgetOut => Err(Reject::Uncertified),
        };
    }
    judge::verify(obs, con, cap_bind, vb, cb)
}

pub fn witness_test(trace: &Obs, m: usize, new: &Conclusion, vb: u64, cb: u64) -> bool {
    if m == 0 || new.split == 0 || new.split >= m { return false; }
    let mut pre = Obs::new(); pre.extend(&trace.bytes[..m]);
    let mut segs = Vec::new();
    for s in &new.moule.segs {
        if s.start >= m { return false; }
        let e = s.end.min(m);
        if let SegKind::Law(_) = s.kind { if e - s.start < 2 { return false; } }
        segs.push(Segment { start: s.start, end: e, kind: s.kind });
    }
    for j in &new.moule.joins { if j.src + j.len > m || j.dst + j.len > m { return false; } }
    let con = Conclusion { split: new.split, c: new.c.clone(),
                           moule: Moule { segs, joins: new.moule.joins.clone() } };
    let mut b1 = vb; let mut b2 = cb;
    judge::verify(&pre, &con, m, &mut b1, &mut b2).is_ok()
}

fn segment_menu(obs: &Obs, a: usize) -> Vec<Segment> {
    let n = obs.len();
    let mut items = Vec::new();
    for b in (a + 1)..=n { items.push(Segment { start: a, end: b, kind: SegKind::Void }); }
    for p in 1..=a {
        if obs.class[a] != obs.class[a - p] { continue; }
        for b in (a + 2)..=n { items.push(Segment { start: a, end: b, kind: SegKind::Law(Law::Period { p }) }); }
    }
    // E5 : aligné sur judge::laws_for (axis2 ∈ [a, a+n)) ; le juge reste la porte de validité.
    for axis2 in a..(a + n) {
        let w = axis2 - a;
        if w >= n || w == a || obs.class[w] != obs.class[a] { continue; }
        let bmax = n.min(axis2 + 1);
        for b in (a + 2)..=bmax { items.push(Segment { start: a, end: b, kind: SegKind::Law(Law::Mirror { axis2 }) }); }
    }
    for src in 0..n {
        if src == a || obs.class[src] != obs.class[a] { continue; }
        let bmax = n.min(a + (n - src));
        for b in (a + 2)..=bmax { items.push(Segment { start: a, end: b, kind: SegKind::Law(Law::Copy { src }) }); }
    }
    items
}

pub fn run_episode(pol: &Policy, stream: &[u8], rng: &mut Rng, cfg: &AgentCfg, infer: bool, collect: bool) -> EpisodeOut {
    let mut mat = Matrix::new(cfg.ram_limit);
    let mut decisions: Vec<Decision> = Vec::new();
    let mut pos = 0usize; let mut since = 0usize;
    let mut alive = false; let mut covered = 0usize;
    let mut emissions = 0usize; let mut accepted = 0usize;
    let mut witness_revisions = 0usize; let mut free_revisions = 0usize;
    let total = stream.len();
    while pos < total {
        let end = (pos + cfg.chunk.max(1)).min(total);
        let before = mat.trace.len();
        let k = mat.accumulate(&stream[pos..end]);
        pos += k;
        if k == 0 { break; }
        let n = mat.trace.len();
        let mut failed_old: Option<Conclusion> = None;
        if let Some(cur) = mat.current.clone() {
            let w = widened_for(&cur, n);
            let mut vb = cfg.verify_budget; let mut cb = cfg.cert_budget;
            match judge_conclusion(&mat.trace, &w, mat.cap_bind, &mut vb, &mut cb) {
                Ok(_) => { alive = true; }
                Err(_) => { alive = false; failed_old = Some(cur); }
            }
        }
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
            emissions += 1; since = 0;
            let built = build_conclusion(pol, &mat.trace, rng, infer, collect, &mut decisions, mat.cap_bind);
            let mut vb = cfg.verify_budget; let mut cb = cfg.cert_budget;
            let res = judge_conclusion(&mat.trace, &built, mat.cap_bind, &mut vb, &mut cb);
            if res.is_ok() {
                if failed_old.is_some() {
                    if witness_test(&mat.trace, before, &built, cfg.verify_budget, cfg.cert_budget) { witness_revisions += 1; }
                    else { free_revisions += 1; }
                }
                mat.current = Some(built); alive = true; accepted += 1;
            }
        }
        if alive { covered += k; }
    }
    let n = mat.trace.len();
    let mut terminal_penalty = 0.0; let mut void_certified = false;
    if alive {
        if let Some(c) = &mat.current { if c.split == 0 { void_certified = true; } }
    } else {
        let mut cb = cfg.cert_budget;
        match judge::certify_global(&mat.trace, mat.cap_bind, &mut cb) {
            Cert::Certified => { void_certified = true; }
            Cert::Refuted => { terminal_penalty = 1.0; }   // §9.5 : structure existe ⇒ non-recevable terminal
            Cert::BudgetOut => { /* E3 : structure non établie ⇒ pas de pénalité, ni vide certifié */ }
        }
    }
    let nf = n.max(1) as f64;
    let reward = covered as f64 / nf - REGRET_W * witness_revisions as f64 - terminal_penalty;
    EpisodeOut { reward, covered, n, alive, emissions, accepted, witness_revisions, free_revisions, terminal_penalty, void_certified, final_con: mat.current, decisions }
}