//! Scaffolding GELÉ (§9) : comparaison, zones, do(C), provenance, couverture,
//! certification. Aucun poids appris ici — équivalent opérationnel d'ops
//! neuronales à poids fixes (masques, attention dure). Gradient nul par construction.
//! Le vide est certifié par CE module, jamais par le proposeur (§9.4).

use crate::moule::{Conclusion, Law, Moule, SegKind, Segment, rank};
use crate::obs::Obs;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    Split, CSet, Partition, Scope, Capacity,
    Provenance, NoCross, Bisim, DoC(usize), Coverage,
    VoidRefuted, Uncertified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cert { Certified, Refuted, BudgetOut }

#[derive(Debug, PartialEq)]
pub struct AcceptInfo {
    /// terminal[t] = position de C terminant la chaîne de t (usize::MAX si non couvert).
    pub terminal: Vec<usize>,
    pub law_covered: Vec<bool>,
}

fn tick(b: &mut u64) -> bool {
    if *b == 0 { false } else { *b -= 1; true }
}

fn seg_at(con: &Conclusion, p: usize) -> Option<Segment> {
    con.moule.segs.iter().copied().find(|s| s.start <= p && p < s.end)
}

/// Chaîne de liaison depuis un témoin w : doit terminer en C (§6.4).
/// Bornée à n+1 sauts ⇒ détection de cycle sans allocation.
fn chain_from(obs: &Obs, con: &Conclusion, in_c: &[bool], w: usize) -> Result<usize, Reject> {
    let n = obs.len();
    let mut cur = w;
    for _ in 0..=n {
        if cur < con.split {
            return if in_c[cur] { Ok(cur) } else { Err(Reject::Provenance) };
        }
        let seg = seg_at(con, cur).ok_or(Reject::Provenance)?;
        match seg.kind {
            SegKind::Law(l) => { cur = l.witness(seg.start, cur, n).ok_or(Reject::Provenance)?; }
            SegKind::Void => return Err(Reject::Provenance),
        }
    }
    Err(Reject::Provenance) // cycle
}

fn resolve(obs: &Obs, con: &Conclusion, in_c: &[bool], law: Law, s: usize, t: usize) -> Result<usize, Reject> {
    let w = law.witness(s, t, obs.len()).ok_or(Reject::Provenance)?;
    chain_from(obs, con, in_c, w)
}

/// Acceptation iff (i) bisimulation, (ii) atome croisé non-identité,
/// (iii) do(C) par octet, (iv) couverture intégrale (§9.1, §13).
pub fn verify(obs: &Obs, con: &Conclusion, cap: usize, budget: &mut u64) -> Result<AcceptInfo, Reject> {
    let n = obs.len();
    if con.split == 0 || con.split >= n { return Err(Reject::Split); }
    if con.c.is_empty() { return Err(Reject::CSet); }
    for w in con.c.windows(2) { if w[0] >= w[1] { return Err(Reject::CSet); } }
    if *con.c.last().unwrap() >= con.split { return Err(Reject::CSet); }

    // Partition intégrale de P_E ; portée ≥ 2 pour toute loi (P1).
    let mut cur = con.split;
    for s in &con.moule.segs {
        if s.start != cur || s.end <= s.start || s.end > n { return Err(Reject::Partition); }
        if let SegKind::Law(_) = s.kind {
            if s.end - s.start < 2 { return Err(Reject::Scope); }
        }
        cur = s.end;
    }
    if cur != n || con.moule.segs.is_empty() { return Err(Reject::Partition); }
    if rank(con) > cap { return Err(Reject::Capacity); }

    let mut in_c = vec![false; con.split];
    for &p in &con.c { in_c[p] = true; }

    // Provenance → C (P2) + terminaux.
    let mut terminal = vec![usize::MAX; n];
    let mut law_covered = vec![false; n];
    let mut cross = false;
    for s in &con.moule.segs {
        if let SegKind::Law(law) = s.kind {
            for t in s.start..s.end {
                terminal[t] = resolve(obs, con, &in_c, law, s.start, t)?;
                law_covered[t] = true;
                cross = true; // cible ∈ P_E, terminal ∈ C ⊆ P_R : atome croisé
            }
        }
    }
    if !cross { return Err(Reject::NoCross); }

    // (i) Bisimulation sur primitifs : O(Ê) = O(E|P_E), classes canoniques (§7.5, P5).
    for t in 0..n {
        if law_covered[t] && obs.class[terminal[t]] != obs.class[t] { return Err(Reject::Bisim); }
    }

    // (iii) do(C) par octet : chaque C[i] doit être causalement utilisé (P3, P7).
    let mut used = vec![false; con.split];
    for t in 0..n { if law_covered[t] { used[terminal[t]] = true; } }
    for &p in &con.c { if !used[p] { return Err(Reject::DoC(p)); } }

    // (iv) Couverture intégrale : pas de réservoir mort (P4) + vide certifié par le juge.
    for p in 0..con.split { if !in_c[p] { return Err(Reject::Coverage); } }
    for s in &con.moule.segs {
        if let SegKind::Void = s.kind {
            match certify_span(obs, con, &in_c, s.start, s.end, budget) {
                Cert::Certified => {}
                Cert::Refuted => return Err(Reject::VoidRefuted),
                Cert::BudgetOut => return Err(Reject::Uncertified),
            }
        }
    }
    Ok(AcceptInfo { terminal, law_covered })
}

/// Sensibilité do(C) rapportée par octet de C (métrique §12.3).
pub fn do_c_report(con: &Conclusion, info: &AcceptInfo) -> Vec<bool> {
    con.c.iter().map(|&p| {
        let mut hit = false;
        for t in 0..info.terminal.len() {
            if info.law_covered[t] && info.terminal[t] == p { hit = true; break; }
        }
        hit
    }).collect()
}

/// Re-vérification sur l'effet élargi : règle figée, liaisons re-projetées (§6.6).
/// La loi universelle de période en dernière position s'étend ; le reste devient
/// résidu à certifier (composante vide du composite, pas une nouvelle règle).
pub fn widened(con: &Conclusion, n: usize) -> Conclusion {
    let mut c2 = con.clone();
    if let Some(last) = c2.moule.segs.last_mut() {
        if let SegKind::Law(law) = last.kind {
            if law.open_ended() { last.end = n; return c2; }
        }
    }
    let end = c2.moule.segs.last().map(|s| s.end).unwrap_or(c2.split);
    if end < n {
        c2.moule.segs.push(Segment { start: end, end: n, kind: SegKind::Void });
    }
    c2
}

// ---------------------------------------------------------------------------
// Certification budgétée (§9.4, P9). Exécutée ici, jamais par le proposeur.
// ---------------------------------------------------------------------------

fn laws_for(n: usize, s: usize, e: usize) -> Vec<Law> {
    let mut v = Vec::new();
    for p in 1..=s { v.push(Law::Period { p }); }
    for axis2 in s..(s + n) { v.push(Law::Mirror { axis2 }); }
    let len = e - s;
    if len <= n {
        for src in 0..=(n - len) { if src != s { v.push(Law::Copy { src }); } }
    }
    v
}

/// Une loi candidate couvre-t-elle [a,b) avec provenance → C et bisimulation ?
fn span_rule_ok(obs: &Obs, con: &Conclusion, in_c: &[bool], a: usize, b: usize, law: Law) -> bool {
    for t in a..b {
        let w = match law.witness(a, t, obs.len()) { Some(w) => w, None => return false };
        let term = match chain_from(obs, con, in_c, w) { Ok(x) => x, Err(_) => return false };
        if obs.class[term] != obs.class[t] { return false; }
    }
    true
}

/// Aucune règle du langage ne rend compte d'AUCUNE sous-portée ≥ 2 de [s,e) ?
/// Refuted = une loi réelle existe (même pauvre : égalité accidentelle, §6.8).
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

/// Énumération récursive des segmentations, forme normale C = P_R (P8, P9).
fn search_cover(obs: &Obs, cap: usize, budget: &mut u64, s: usize, n: usize, parts: &mut Vec<Segment>) -> Cert {
    if s == n {
        if parts.is_empty() { return Cert::Certified; }
        let split = parts[0].start;
        let con = Conclusion { split, c: (0..split).collect(), moule: Moule { segs: parts.clone() } };
        return match verify(obs, &con, cap, budget) { Ok(_) => Cert::Refuted, Err(_) => Cert::Certified };
    }
    let mut worst = Cert::Certified;
    for m in (s + 1)..=n {
        if m >= s + 2 {
            for law in laws_for(n, s, m) {
                if !tick(budget) { return Cert::BudgetOut; }
                parts.push(Segment { start: s, end: m, kind: SegKind::Law(law) });
                let r = search_cover(obs, cap, budget, m, n, parts);
                parts.pop();
                match r {
                    Cert::Refuted => return Cert::Refuted,
                    Cert::BudgetOut => worst = Cert::BudgetOut,
                    Cert::Certified => {}
                }
            }
        }
        if !tick(budget) { return Cert::BudgetOut; }
        parts.push(Segment { start: s, end: m, kind: SegKind::Void });
        let r = search_cover(obs, cap, budget, m, n, parts);
        parts.pop();
        match r {
            Cert::Refuted => return Cert::Refuted,
            Cert::BudgetOut => worst = Cert::BudgetOut,
            Cert::Certified => {}
        }
    }
    worst
}

/// Vide global certifié ssi aucune explication recevable dans le langage/budget.
/// Raccourci exact : sans égalité répétée, aucun atome n'est fabricable.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn obs_of(bs: &[u8]) -> Obs { let mut o = Obs::new(); o.extend(bs); o }

    fn period_con(split: usize, p: usize, n: usize) -> Conclusion {
        Conclusion {
            split,
            c: (0..split).collect(),
            moule: Moule { segs: vec![Segment { start: split, end: n, kind: SegKind::Law(Law::Period { p }) }] },
        }
    }

    #[test]
    fn abababab_accept() {
        let o = obs_of(b"abababab");
        let c = period_con(2, 2, 8);
        assert!(verify(&o, &c, 8, &mut 1_000_000).is_ok());
    }

    #[test]
    fn smuggle_c62_reject() {
        // P3 : période 2 mais C = 62 octets → 60 octets non causalement utilisés.
        let bs: Vec<u8> = (0..128).map(|i| if i % 2 == 0 { b'a' } else { b'b' }).collect();
        let o = obs_of(&bs);
        let c = period_con(62, 2, 128);
        assert_eq!(verify(&o, &c, 128, &mut 1_000_000), Err(Reject::DoC(0)));
    }

    #[test]
    fn palindrome_accept() {
        let o = obs_of(b"abccba");
        let c = Conclusion {
            split: 3, c: vec![0, 1, 2],
            moule: Moule { segs: vec![Segment { start: 3, end: 6, kind: SegKind::Law(Law::Mirror { axis2: 5 }) }] },
        };
        assert!(verify(&o, &c, 6, &mut 1_000_000).is_ok());
    }

    #[test]
    fn copie_accept() {
        let o = obs_of(b"abcabc");
        let c = Conclusion {
            split: 3, c: vec![0, 1, 2],
            moule: Moule { segs: vec![Segment { start: 3, end: 6, kind: SegKind::Law(Law::Copy { src: 0 }) }] },
        };
        assert!(verify(&o, &c, 6, &mut 1_000_000).is_ok());
    }

    #[test]
    fn bruit_tout_distinct_vide_global() {
        let bs: Vec<u8> = (0..64u8).collect();
        let o = obs_of(&bs);
        assert_eq!(certify_global(&o, 64, &mut 1_000_000), Cert::Certified);
    }

    #[test]
    fn amorcage_capacite_nulle() {
        let o = obs_of(b"abababab");
        let c = period_con(2, 2, 8);
        assert_eq!(verify(&o, &c, 0, &mut 1_000_000), Err(Reject::Capacity));
    }

    #[test]
    fn gerrymandering_split_reject() {
        // P4 : déclarer 62 octets « référent » pour n'expliquer que 2 octets.
        let mut bs: Vec<u8> = (0..62u8).collect();
        bs.push(b'a'); bs.push(b'b'); // positions 62,63 = classes nouvelles... on force la copie :
        bs[62] = bs[0]; bs[63] = bs[1];
        let o = obs_of(&bs);
        let c = Conclusion {
            split: 62, c: (0..62).collect(),
            moule: Moule { segs: vec![Segment { start: 62, end: 64, kind: SegKind::Law(Law::Copy { src: 0 }) }] },
        };
        assert_eq!(verify(&o, &c, 64, &mut 1_000_000), Err(Reject::DoC(2)));
    }

    #[test]
    fn elargi_survie_periode() {
        let o = obs_of(b"abababababab");
        let c = period_con(2, 2, 8);
        let w = widened(&c, 12);
        assert!(verify(&o, &w, 12, &mut 1_000_000).is_ok());
    }
}