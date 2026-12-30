use crate::moule::{rank, Conclusion, Law, Moule, SegKind, Segment};
use crate::obs::Obs;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    Split, CSet, Partition, Scope, Capacity,
    Provenance, NoCross, Bisim, DoC(usize), Coverage,
    VoidRefuted, Uncertified, VerifyBudget,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cert { Certified, Refuted, BudgetOut }
#[derive(Debug, PartialEq)]
pub struct AcceptInfo { pub terminal: Vec<usize>, pub law_covered: Vec<bool> }

fn tick(b: &mut u64) -> bool { if *b == 0 { false } else { *b -= 1; true } }
fn seg_at(con: &Conclusion, p: usize) -> Option<Segment> {
    con.moule.segs.iter().copied().find(|s| s.start <= p && p < s.end)
}
fn chain_from(obs: &Obs, con: &Conclusion, in_c: &[bool], w: usize) -> Result<usize, Reject> {
    let n = obs.len(); let mut cur = w;
    for _ in 0..=n {
        if cur < con.split { return if in_c[cur] { Ok(cur) } else { Err(Reject::Provenance) }; }
        let seg = seg_at(con, cur).ok_or(Reject::Provenance)?;
        match seg.kind {
            SegKind::Law(l) => { cur = l.witness(seg.start, cur, n).ok_or(Reject::Provenance)?; }
            SegKind::Void => return Err(Reject::Provenance),
        }
    }
    Err(Reject::Provenance)
}
fn resolve(obs: &Obs, con: &Conclusion, in_c: &[bool], law: Law, s: usize, t: usize) -> Result<usize, Reject> {
    let w = law.witness(s, t, obs.len()).ok_or(Reject::Provenance)?;
    chain_from(obs, con, in_c, w)
}
pub fn verify(obs: &Obs, con: &Conclusion, cap: usize, vb: &mut u64, cb: &mut u64) -> Result<AcceptInfo, Reject> {
    let n = obs.len();
    if con.split == 0 || con.split >= n { return Err(Reject::Split); }
    if con.c.is_empty() { return Err(Reject::CSet); }
    for w in con.c.windows(2) { if w[0] >= w[1] { return Err(Reject::CSet); } }
    if *con.c.last().unwrap() >= con.split { return Err(Reject::CSet); }
    let mut cur = con.split;
    for s in &con.moule.segs {
        if s.start != cur || s.end <= s.start || s.end > n { return Err(Reject::Partition); }
        if let SegKind::Law(_) = s.kind { if s.end - s.start < 2 { return Err(Reject::Scope); } }
        cur = s.end;
    }
    if cur != n || con.moule.segs.is_empty() { return Err(Reject::Partition); }
    if rank(con) > cap { return Err(Reject::Capacity); }
    let mut in_c = vec![false; con.split];
    for &p in &con.c { in_c[p] = true; }
    let mut terminal = vec![usize::MAX; n];
    let mut law_covered = vec![false; n];
    let mut cross = false;
    for s in &con.moule.segs {
        if let SegKind::Law(law) = s.kind {
            for t in s.start..s.end {
                if !tick(vb) { return Err(Reject::VerifyBudget); }   // E4 : vb finance la vérification
                terminal[t] = resolve(obs, con, &in_c, law, s.start, t)?;
                law_covered[t] = true; cross = true;
            }
        }
    }
    if !cross { return Err(Reject::NoCross); }
    for t in 0..n { if law_covered[t] && obs.class[terminal[t]] != obs.class[t] { return Err(Reject::Bisim); } }
    let mut used = vec![false; con.split];
    for t in 0..n { if law_covered[t] { used[terminal[t]] = true; } }
    for &p in &con.c { if !used[p] { return Err(Reject::DoC(p)); } }
    for p in 0..con.split { if !in_c[p] { return Err(Reject::Coverage); } }
    for s in &con.moule.segs {
        if let SegKind::Void = s.kind {
            match certify_span(obs, con, &in_c, s.start, s.end, cb) {   // E4 : cb finance la certification
                Cert::Certified => {}
                Cert::Refuted => return Err(Reject::VoidRefuted),
                Cert::BudgetOut => return Err(Reject::Uncertified),
            }
        }
    }
    Ok(AcceptInfo { terminal, law_covered })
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
    for t in a..b {
        let w = match law.witness(a, t, obs.len()) { Some(w) => w, None => return false };
        let term = match chain_from(obs, con, in_c, w) { Ok(x) => x, Err(_) => return false };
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
        let con = Conclusion { split, c: (0..split).collect(), moule: Moule { segs: parts.clone() } };
        // E4 : la feuille partage le budget de recherche ; comptabilisation conservative (min des restants).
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
                let r = search_cover(obs, cap, budget, m, n, parts);
                parts.pop();
                match r { Cert::Refuted => return Cert::Refuted, Cert::BudgetOut => worst = Cert::BudgetOut, Cert::Certified => {} }
            }
        }
        if !tick(budget) { return Cert::BudgetOut; }
        parts.push(Segment { start: s, end: m, kind: SegKind::Void });
        let r = search_cover(obs, cap, budget, m, n, parts);
        parts.pop();
        match r { Cert::Refuted => return Cert::Refuted, Cert::BudgetOut => worst = Cert::BudgetOut, Cert::Certified => {} }
    }
    worst
}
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