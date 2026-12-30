use crate::moule::{rank_bind, Conclusion, Join, Law, Moule, SegKind, Segment};
use crate::obs::Obs;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    Split, CSet, Partition, Scope, Capacity, JoinSet, JoinWitness,
    Provenance, NoCross, Bisim, DoC(usize), DoTransit(usize), Coverage,
    VoidRefuted, Uncertified, VerifyBudget,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cert { Certified, Refuted, BudgetOut }
#[derive(Debug, PartialEq)]
pub struct AcceptInfo { pub terminal: Vec<usize>, pub law_covered: Vec<bool>, pub transit: Vec<bool> }

fn tick(b: &mut u64) -> bool { if *b == 0 { false } else { *b -= 1; true } }
fn seg_at(con: &Conclusion, p: usize) -> Option<Segment> {
    con.moule.segs.iter().copied().find(|s| s.start <= p && p < s.end)
}
/// Transit par joins dans P_R, terminaison obligatoire en C.
fn chain_from(obs: &Obs, con: &Conclusion, in_c: &[bool], w: usize, transit: &mut [bool]) -> Result<usize, Reject> {
    let n = obs.len(); let mut cur = w;
    for _ in 0..=n {
        if cur < con.split {
            if in_c[cur] { return Ok(cur); }
            let mut moved = false;
            for j in &con.moule.joins {
                if j.src <= cur && cur < j.src + j.len {
                    transit[cur] = true;
                    cur = j.dst + (cur - j.src);
                    moved = true; break;
                }
            }
            if !moved { return Err(Reject::Provenance); }
        } else {
            let seg = seg_at(con, cur).ok_or(Reject::Provenance)?;
            match seg.kind {
                SegKind::Law(l) => { cur = l.witness(seg.start, cur, n).ok_or(Reject::Provenance)?; }
                SegKind::Void => return Err(Reject::Provenance),
            }
        }
    }
    Err(Reject::Provenance)
}
pub fn verify(obs: &Obs, con: &Conclusion, cap_bind: usize, vb: &mut u64, cb: &mut u64) -> Result<AcceptInfo, Reject> {
    verify_core(obs, con, cap_bind, vb, cb, true)
}
fn verify_core(obs: &Obs, con: &Conclusion, cap_bind: usize, vb: &mut u64, cb: &mut u64, necessity: bool) -> Result<AcceptInfo, Reject> {
    let n = obs.len();
    if con.split == 0 || con.split >= n { return Err(Reject::Split); }
    if con.c.is_empty() { return Err(Reject::CSet); }
    for w in con.c.windows(2) { if w[0] >= w[1] { return Err(Reject::CSet); } }
    if *con.c.last().unwrap() >= con.split { return Err(Reject::CSet); }   // C ⊆ P_R, épars admis
    let mut cur = con.split;
    for s in &con.moule.segs {
        if s.start != cur || s.end <= s.start || s.end > n { return Err(Reject::Partition); }
        if let SegKind::Law(_) = s.kind { if s.end - s.start < 2 { return Err(Reject::Scope); } }
        cur = s.end;
    }
    if cur != n || con.moule.segs.is_empty() { return Err(Reject::Partition); }
    if rank_bind(con) > cap_bind { return Err(Reject::Capacity); }          // E2 : contrainte réelle
    for j in &con.moule.joins {                                            // joins témoignées, portée ≥ 2
        if j.len < 2 { return Err(Reject::Scope); }
        if j.src == j.dst || j.src + j.len > con.split || j.dst + j.len > con.split { return Err(Reject::JoinSet); }
        for i in 0..j.len { if obs.class[j.src + i] != obs.class[j.dst + i] { return Err(Reject::JoinWitness); } }
    }
    let mut in_c = vec![false; con.split];
    for &p in &con.c { in_c[p] = true; }
    let mut terminal = vec![usize::MAX; n];
    let mut law_covered = vec![false; n];
    let mut transit = vec![false; con.split];
    let mut cross = false;
    for s in &con.moule.segs {
        if let SegKind::Law(law) = s.kind {
            for t in s.start..s.end {
                if !tick(vb) { return Err(Reject::VerifyBudget); }
                let w = law.witness(s.start, t, n).ok_or(Reject::Provenance)?;
                terminal[t] = chain_from(obs, con, &in_c, w, &mut transit)?;
                law_covered[t] = true; cross = true;
            }
        }
    }
    if !cross { return Err(Reject::NoCross); }
    for t in 0..n { if law_covered[t] && obs.class[terminal[t]] != obs.class[t] { return Err(Reject::Bisim); } }
    let mut used = vec![false; con.split];
    for t in 0..n { if law_covered[t] { used[terminal[t]] = true; } }
    for &p in &con.c { if !used[p] { return Err(Reject::DoC(p)); } }
    // do-transit : nécessité par retrait. Échec pour raison de budget ⇒ nécessité NON établie.
    let mut necessary: Vec<Join> = Vec::new();
    for (idx, j) in con.moule.joins.iter().enumerate() {
        if !necessity { necessary.push(*j); continue; }
        if !tick(vb) { return Err(Reject::VerifyBudget); }
        let sub = Conclusion {
            split: con.split, c: con.c.clone(),
            moule: Moule { segs: con.moule.segs.clone(),
                           joins: con.moule.joins.iter().enumerate().filter(|&(i,_)| i != idx).map(|(_,&x)| x).collect() },
        };
        match verify_core(obs, &sub, cap_bind, vb, cb, false) {
            Ok(_) => return Err(Reject::DoTransit(idx)),
            Err(Reject::Uncertified) => return Err(Reject::Uncertified),
            Err(Reject::VerifyBudget) => return Err(Reject::VerifyBudget),
            Err(_) => necessary.push(*j),
        }
    }
    let mut implicated = in_c.clone();
    for j in &necessary {
        for i in 0..j.len { implicated[j.src + i] = true; implicated[j.dst + i] = true; }
    }
    for p in 0..con.split { if !implicated[p] { return Err(Reject::Coverage); } }   // P4 : pas de référent mort
    for s in &con.moule.segs {
        if let SegKind::Void = s.kind {
            match certify_span(obs, con, &in_c, s.start, s.end, cb) {
                Cert::Certified => {}
                Cert::Refuted => return Err(Reject::VoidRefuted),
                Cert::BudgetOut => return Err(Reject::Uncertified),
            }
        }
    }
    Ok(AcceptInfo { terminal, law_covered, transit })
}
/// Rapport d'intervention (diagnostic, hors acceptation) : re-pointer un témoin de transit casse-t-il ?
pub fn do_transit_report(obs: &Obs, con: &Conclusion, cap_bind: usize, vb: u64, cb: u64) -> Vec<(usize, bool)> {
    let info = match verify(obs, con, cap_bind, &mut { vb }, &mut { cb }) { Ok(i) => i, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    for p in 0..con.split {
        if !info.transit[p] { continue; }
        let mut pert = obs.clone();
        if let Some(q) = obs.foreign_pos(p) { pert.class[p] = obs.class[q]; } else { continue; }
        let mut b1 = vb; let mut b2 = cb;
        out.push((p, verify(&pert, con, cap_bind, &mut b1, &mut b2).is_err()));
    }
    out
}
pub fn do_c_report(con: &Conclusion, info: &AcceptInfo) -> Vec<bool> {
    con.c.iter().map(|&p| {
        let mut hit = false;
        for t in 0..info.terminal.len() { if info.law_covered[t] && info.terminal[t] == p { hit = true; break; } }
        hit
    }).collect()
}
pub fn widened(con: &Conclusion, n: usize) -> Conclusion {
    let mut c2 = con.clone();
    if let Some(last) = c2.moule.segs.last_mut() {
        if let SegKind::Law(law) = last.kind { if law.open_ended() { last.end = n; return c2; } }
    }
    let end = c2.moule.segs.last().map(|s| s.end).unwrap_or(con.split);
    if end < n { c2.moule.segs.push(Segment { start: end, end: n, kind: SegKind::Void }); }
    c2
}
fn laws_for(n: usize, s: usize, e: usize) -> Vec<Law> {
    let mut v = Vec::new();
    for p in 1..=s { v.push(Law::Period { p }); }
    for axis2 in s..(s + n) { v.push(Law::Mirror { axis2 }); }
    let len = e - s;
    if len <= n { for src in 0..=(n - len) { if src != s { v.push(Law::Copy { src }); } } }
    v
}
fn span_rule_ok(obs: &Obs, con: &Conclusion, in_c: &[bool], a: usize, b: usize, law: Law) -> bool {
    let mut tr = vec![false; con.split];
    for t in a..b {
        let w = match law.witness(a, t, obs.len()) { Some(w) => w, None => return false };
        let term = match chain_from(obs, con, in_c, w, &mut tr) { Ok(x) => x, Err(_) => return false };
        if obs.class[term] != obs.class[t] { return false; }
    }
    true
}
fn certify_span(obs: &Obs, con: &Conclusion, in_c: &[bool], s: usize, e: usize, budget: &mut u64) -> Cert {
    let n = obs.len();
    for a in s..e {
        for b in (a + 2)..=e {
            for law in laws_for(n, a, b) {
                if !tick(budget) { return Cert::BudgetOut; }
                if span_rule_ok(obs, con, in_c, a, b, law) { return Cert::Refuted; }
            }
        }
    }
    Cert::Certified
}
fn search_cover(obs: &Obs, cap: usize, budget: &mut u64, s: usize, n: usize, parts: &mut Vec<Segment>) -> Cert {
    if s == n {
        if parts.is_empty() { return Cert::Certified; }
        let split = parts[0].start;
        let con = Conclusion { split, c: (0..split).collect(), moule: Moule { segs: parts.clone(), joins: Vec::new() } };
        let mut vb = *budget;
        let r = verify(obs, &con, cap, &mut vb, budget);
        *budget = (*budget).min(vb);
        return match r {
            Ok(_) => Cert::Refuted,
            Err(Reject::Uncertified) | Err(Reject::VerifyBudget) => Cert::BudgetOut,
            Err(_) => Cert::Certified,
        };
    }
    let mut worst = Cert::Certified;
    for m in (s + 1)..=n {
        if m >= s + 2 {
            for law in laws_for(n, s, m) {
                if !tick(budget) { return Cert::BudgetOut; }
                parts.push(Segment { start: s, end: m, kind: SegKind::Law(law) });
                let r = search_cover(obs, cap, budget, m, n, parts); parts.pop();
                match r { Cert::Refuted => return Cert::Refuted, Cert::BudgetOut => worst = Cert::BudgetOut, Cert::Certified => {} }
            }
        }
        if !tick(budget) { return Cert::BudgetOut; }
        parts.push(Segment { start: s, end: m, kind: SegKind::Void });
        let r = search_cover(obs, cap, budget, m, n, parts); parts.pop();
        match r { Cert::Refuted => return Cert::Refuted, Cert::BudgetOut => worst = Cert::BudgetOut, Cert::Certified => {} }
    }
    worst
}
/// SCOPE DÉCLARÉ : recherche SANS joins ⇒ « vide certifié » = absence d'explication
/// sans jointure dans le budget. Voir §5 (lacune de portée, à amender).
pub fn certify_global(obs: &Obs, cap: usize, budget: &mut u64) -> Cert {
    let n = obs.len();
    if n < 2 || !obs.has_repeat() { return Cert::Certified; }
    let mut worst = Cert::Certified;
    for split in 1..n {
        let mut parts: Vec<Segment> = Vec::new();
        match search_cover(obs, cap, budget, split, n, &mut parts) {
            Cert::Refuted => return Cert::Refuted,
            Cert::BudgetOut => worst = Cert::BudgetOut,
            Cert::Certified => {}
        }
    }
    worst
}