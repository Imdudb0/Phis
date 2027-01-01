use crate::core::{ascent, Label, Lts, Phase};
use crate::residue::{generates, minimal_period};
use crate::t2::{audit, best_fast, replay, Alphabet};
use crate::t3::{
    cause_key, concept_link, invariant_bisimilar, lexical_overlap, optimal_causes, orbit_key,
    paraphrase_link, signature, CauseKey, Signature,
};
use std::collections::{BTreeMap, BTreeSet};

pub const ASCENT_CAP: usize = 10;
pub const TRACE_CAP: usize = 4096;

#[derive(Clone, Debug)]
pub struct OpWalk {
    pub trace: Vec<Label>,
    pub window: (usize, usize),
}

#[derive(Clone, Debug)]
pub struct TraceSig {
    pub periods: BTreeSet<usize>,
    pub emission: (usize, usize),
    pub probes: usize,
    pub holds: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    JeLis,
    Autre,
    Bruit,
}

pub fn verdict_name(v: Verdict) -> &'static str {
    match v {
        Verdict::JeLis => "JeLis",
        Verdict::Autre => "Autre",
        Verdict::Bruit => "Bruit",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    pub i: usize,
    pub j: usize,
    pub paraphrase: bool,
    pub concept: bool,
}

#[derive(Clone, Debug)]
pub struct ReadingCert {
    pub sep: u8,
    pub parts: Vec<Vec<u8>>,
    pub links: Vec<Link>,
    pub traces: Vec<Vec<Label>>,
    pub windows: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub verdict: Verdict,
    pub cert: Option<ReadingCert>,
    pub whole_explained: bool,
    pub articulated: bool,
    pub walk: OpWalk,
    pub sig: TraceSig,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpSig {
    pub whole: Vec<usize>,
    pub parts: Vec<Vec<CauseKey>>,
    pub links: Vec<(u8, Vec<CauseKey>, Vec<CauseKey>)>,
}

enum WalkState {
    Choose,
    Probe,
    Emit,
}

pub fn simulate_walk(bytes: &[u8]) -> Result<OpWalk, String> {
    let n = bytes.len();
    let mut trace: Vec<Label> = Vec::new();
    let mut lo = 0usize;
    let mut hi = n;
    let mut tried: Vec<bool> = vec![false; n.max(1)];
    let mut shift = 0usize;
    let mut cursor = 0usize;
    let mut ok = true;
    let mut state = WalkState::Choose;
    let mut steps = 0usize;
    let budget = 4 * n * n + 64;
    loop {
        steps += 1;
        if steps > budget {
            return Err("budget de marche dépassé".to_string());
        }
        match state {
            WalkState::Choose => {
                let width = hi - lo;
                let mut pick: Option<usize> = None;
                for s in 1..width {
                    if !tried[s] {
                        pick = Some(s);
                        break;
                    }
                }
                match pick {
                    Some(s) => {
                        shift = s;
                        cursor = lo;
                        ok = true;
                        state = WalkState::Probe;
                    }
                    None => {
                        cursor = lo;
                        state = WalkState::Emit;
                    }
                }
            }
            WalkState::Probe => {
                if cursor + shift >= n {
                    if ok {
                        hi = lo + shift;
                        tried = vec![false; shift];
                    } else {
                        tried[shift] = true;
                    }
                    state = WalkState::Choose;
                } else {
                    let left = cursor;
                    let right = cursor + shift;
                    let holds = bytes[left] == bytes[right];
                    trace.push(Label::Probe { left, right, holds });
                    ok = ok && holds;
                    cursor += 1;
                }
            }
            WalkState::Emit => {
                if cursor >= hi {
                    return Ok(OpWalk { trace, window: (lo, hi) });
                }
                trace.push(Label::Residue { at: cursor });
                cursor += 1;
            }
        }
    }
}

fn unique_step(lts: &Lts, s: usize) -> Result<(Option<Label>, usize), String> {
    let mut out: Vec<(Option<Label>, usize)> = Vec::new();
    for &t in lts.eps[s].iter() {
        out.push((None, t));
    }
    for &(lab, t) in lts.act[s].iter() {
        out.push((Some(lab), t));
    }
    if out.len() != 1 {
        return Err(format!("état {} non déterministe ({} sorties)", s, out.len()));
    }
    Ok(out.remove(0))
}

pub fn lts_walk(bytes: &[u8]) -> Result<OpWalk, String> {
    if bytes.len() > ASCENT_CAP {
        return Err(format!("LTS réel borné à n<={} (ascent exponentiel)", ASCENT_CAP));
    }
    let lts = ascent(bytes);
    let mut s = lts.origin;
    let mut trace: Vec<Label> = Vec::new();
    let mut window: Option<(usize, usize)> = None;
    let mut steps = 0usize;
    let budget = 4 * bytes.len() * bytes.len() + 64;
    loop {
        steps += 1;
        if steps > budget {
            return Err("budget de marche LTS dépassé".to_string());
        }
        let phase = lts.tag[s].clone();
        match phase {
            Phase::Done => {
                let w = window.ok_or("marche LTS sans fenêtre")?;
                return Ok(OpWalk { trace, window: w });
            }
            Phase::Choose { lo, hi, tried, .. } => {
                let width = hi - lo;
                let mut pick: Option<usize> = None;
                for sh in 1..width {
                    if !tried[sh] {
                        pick = Some(sh);
                        break;
                    }
                }
                let mut next: Option<usize> = None;
                match pick {
                    Some(sh) => {
                        for &t in lts.eps[s].iter() {
                            if let Phase::Probe { shift, cursor, ok, .. } = &lts.tag[t] {
                                if *shift == sh && *cursor == lo && *ok {
                                    next = Some(t);
                                    break;
                                }
                            }
                        }
                    }
                    None => {
                        for &t in lts.eps[s].iter() {
                            if let Phase::Emit { lo: l2, hi: h2, cursor } = &lts.tag[t] {
                                if *l2 == lo && *h2 == hi && *cursor == lo {
                                    next = Some(t);
                                    break;
                                }
                            }
                        }
                    }
                }
                s = next.ok_or("arête Choose manquante")?;
            }
            Phase::Probe { .. } => {
                let (lab, t) = unique_step(&lts, s)?;
                if let Some(l) = lab {
                    trace.push(l);
                }
                s = t;
            }
            Phase::Emit { lo, hi, .. } => {
                window = Some((lo, hi));
                let (lab, t) = unique_step(&lts, s)?;
                if let Some(l) = lab {
                    trace.push(l);
                }
                s = t;
            }
            Phase::Silent => return Err("phase silencieuse inattendue".to_string()),
        }
    }
}

pub fn bounded_traces(bytes: &[u8], cap: usize) -> Result<Option<BTreeSet<Vec<Label>>>, String> {
    if bytes.len() > ASCENT_CAP {
        return Err(format!("énumération bornée à n<={}", ASCENT_CAP));
    }
    let lts = ascent(bytes);
    let mut out: BTreeSet<Vec<Label>> = BTreeSet::new();
    let mut stack: Vec<(usize, Vec<Label>)> = vec![(lts.origin, Vec::new())];
    let mut leaves = 0usize;
    let mut work = 0usize;
    while let Some((s, tr)) = stack.pop() {
        work += 1;
        if work > 4_000_000 {
            return Err("énumération : budget de travail dépassé".to_string());
        }
        let mut leaf = true;
        for &t in lts.eps[s].iter() {
            leaf = false;
            stack.push((t, tr.clone()));
        }
        for &(lab, t) in lts.act[s].iter() {
            leaf = false;
            let mut nx = tr.clone();
            nx.push(lab);
            stack.push((t, nx));
        }
        if leaf {
            leaves += 1;
            if leaves > cap {
                return Ok(None);
            }
            out.insert(tr);
        }
    }
    Ok(Some(out))
}

pub fn trace_facts(trace: &[Label], bytes: &[u8]) -> Result<(), String> {
    let n = bytes.len();
    for lab in trace {
        match lab {
            Label::Probe { left, right, holds } => {
                if *right >= n || *left >= *right {
                    return Err(format!("probe hors percept : ({left},{right}) n={n}"));
                }
                let real = bytes[*left] == bytes[*right];
                if real != *holds {
                    return Err(format!("fait faux : eq({left},{right})={holds} réel={real}"));
                }
            }
            Label::Residue { at } => {
                if *at >= n {
                    return Err(format!("résidu hors percept : {at} >= {n}"));
                }
            }
        }
    }
    Ok(())
}

pub fn trace_sig(trace: &[Label], n: usize) -> Result<TraceSig, String> {
    let mut by: BTreeMap<usize, (BTreeSet<usize>, bool)> = BTreeMap::new();
    let mut probes = 0usize;
    let mut holds = 0usize;
    let mut res: Vec<usize> = Vec::new();
    for lab in trace {
        match lab {
            Label::Probe { left, right, holds: h } => {
                if *right <= *left || *right >= n {
                    return Err("probe malformée dans la trace".to_string());
                }
                let d = right - left;
                let e = by.entry(d).or_insert_with(|| (BTreeSet::new(), true));
                e.0.insert(*left);
                e.1 = e.1 && *h;
                probes += 1;
                if *h {
                    holds += 1;
                }
            }
            Label::Residue { at } => {
                if *at >= n {
                    return Err("résidu malformé dans la trace".to_string());
                }
                res.push(*at);
            }
        }
    }
    let mut periods: BTreeSet<usize> = BTreeSet::new();
    for (d, (lefts, all)) in by.iter() {
        let need = n - d;
        if *all && lefts.len() == need && lefts.iter().next().copied() == Some(0)
            && lefts.iter().next_back().copied() == Some(need - 1)
        {
            periods.insert(*d);
        }
    }
    let emission = if res.is_empty() {
        (0, 0)
    } else {
        let lo = res[0];
        let hi = res[res.len() - 1] + 1;
        for k in 0..res.len() {
            if res[k] != lo + k {
                return Err("émissions non contiguës/croissantes".to_string());
            }
        }
        (lo, hi)
    };
    Ok(TraceSig { periods, emission, probes, holds })
}

pub fn check_trace(bytes: &[u8], walk: &OpWalk) -> Result<TraceSig, String> {
    trace_facts(&walk.trace, bytes)?;
    let sig = trace_sig(&walk.trace, bytes.len())?;
    let mp = minimal_period(bytes);
    if walk.window != (0, mp) {
        return Err(format!("fenêtre {:?} != période minimale {mp}", walk.window));
    }
    if sig.emission != walk.window {
        return Err(format!("émission {:?} != fenêtre {:?}", sig.emission, walk.window));
    }
    let mut want: BTreeSet<usize> = BTreeSet::new();
    if mp < bytes.len() {
        want.insert(mp);
    }
    if sig.periods != want {
        return Err(format!("périodes certifiées {:?} != T1 {:?}", sig.periods, want));
    }
    if !generates(&bytes[..mp], bytes) {
        return Err("résidu non générateur".to_string());
    }
    Ok(sig)
}

pub fn crosscheck_lts(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() > ASCENT_CAP {
        return Err(format!("crosscheck borné à n<={}", ASCENT_CAP));
    }
    let sim = simulate_walk(bytes)?;
    let real = lts_walk(bytes)?;
    if sim.trace != real.trace || sim.window != real.window {
        return Err("simulate_walk != lts_walk (fidélité rompue)".to_string());
    }
    check_trace(bytes, &real)?;
    let enumed = bounded_traces(bytes, TRACE_CAP)?;
    match enumed {
        Some(set) => {
            if !set.contains(&real.trace) {
                return Err("marche absente des traces énumérées".to_string());
            }
            for tr in set.iter() {
                trace_facts(tr, bytes)?;
                let s = trace_sig(tr, bytes.len())?;
                if s.emission != real.window {
                    return Err(format!("unicité d'émission violée : {:?}", s.emission));
                }
            }
            Ok(format!(
                "simulate==LTS ({} labels), {} traces énumérées : membre + faits + unicité d'émission",
                real.trace.len(),
                set.len()
            ))
        }
        None => Ok(format!(
            "simulate==LTS ({} labels), énumération > cap {TRACE_CAP} : marche réelle vérifiée seule",
            real.trace.len()
        )),
    }
}

fn split_on(x: &[u8], sep: u8) -> Vec<Vec<u8>> {
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    for &v in x {
        if v == sep {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(v);
        }
    }
    parts.push(cur);
    parts
}

pub fn join(parts: &[Vec<u8>], sep: u8) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    for (k, p) in parts.iter().enumerate() {
        if k > 0 {
            out.push(sep);
        }
        out.extend_from_slice(p);
    }
    out
}

fn part_explained(p: &[u8], alpha: Alphabet, full: bool) -> Result<bool, String> {
    if full {
        let a = audit(p, alpha)?;
        if !a.sound() {
            return Err(format!("audit non sain : {}", a.why()));
        }
        Ok(a.plan.explained())
    } else {
        Ok(best_fast(p, alpha)?.explained())
    }
}

fn search(
    x: &[u8],
    alpha: Alphabet,
    full: bool,
) -> Result<(Option<ReadingCert>, bool, bool), String> {
    let whole_explained = part_explained(x, alpha, full)?;
    let seps: BTreeSet<u8> = x.iter().copied().collect();
    let mut cache: BTreeMap<Vec<u8>, Signature> = BTreeMap::new();
    let mut cert: Option<ReadingCert> = None;
    let mut articulated = false;
    for sep in seps {
        let parts = split_on(x, sep);
        if parts.len() < 2 || parts.iter().any(|p| p.is_empty()) {
            continue;
        }
        let mut all = true;
        for p in &parts {
            if !part_explained(p, alpha, full)? {
                all = false;
                break;
            }
        }
        if !all {
            continue;
        }
        articulated = true;
        let mut sigs: Vec<Signature> = Vec::with_capacity(parts.len());
        for p in &parts {
            let s = match cache.get(p) {
                Some(s) => s.clone(),
                None => {
                    let s = signature(p, alpha)?;
                    cache.insert(p.clone(), s.clone());
                    s
                }
            };
            sigs.push(s);
        }
        let mut links: Vec<Link> = Vec::new();
        for i in 0..parts.len() {
            for j in (i + 1)..parts.len() {
                if lexical_overlap(&parts[i], &parts[j]) != 0 {
                    continue;
                }
                let para = paraphrase_link(&sigs[i], &sigs[j]);
                let conc = concept_link(&sigs[i], &sigs[j]);
                if para || conc {
                    links.push(Link { i, j, paraphrase: para, concept: conc });
                }
            }
        }
        if !links.is_empty() && cert.is_none() {
            let mut traces: Vec<Vec<Label>> = Vec::with_capacity(parts.len());
            let mut windows: Vec<(usize, usize)> = Vec::with_capacity(parts.len());
            for p in &parts {
                let w = simulate_walk(p)?;
                check_trace(p, &w)?;
                traces.push(w.trace);
                windows.push(w.window);
            }
            cert = Some(ReadingCert { sep, parts, links, traces, windows });
            break;
        }
    }
    Ok((cert, whole_explained, articulated))
}

pub fn classify(x: &[u8], alpha: Alphabet) -> Result<Decision, String> {
    alpha.check_word(x)?;
    let (cert, whole_explained, articulated) = search(x, alpha, false)?;
    let walk = simulate_walk(x)?;
    let sig = check_trace(x, &walk)?;
    let verdict = if cert.is_some() {
        Verdict::JeLis
    } else if whole_explained || articulated {
        Verdict::Autre
    } else {
        Verdict::Bruit
    };
    Ok(Decision { verdict, cert, whole_explained, articulated, walk, sig })
}

fn cause_at(x: &[u8], alpha: Alphabet, d: usize) -> Result<crate::t2::Desc, String> {
    for c in optimal_causes(x, alpha)? {
        if c.desc.inv.len() == d {
            return Ok(c.desc);
        }
    }
    Err(format!("pas de cause optimale d={d}"))
}

pub fn verify(x: &[u8], alpha: Alphabet, d: &Decision) -> Result<String, String> {
    alpha.check_word(x)?;
    let (cert2, we2, art2) = search(x, alpha, true)?;
    let v2 = if cert2.is_some() {
        Verdict::JeLis
    } else if we2 || art2 {
        Verdict::Autre
    } else {
        Verdict::Bruit
    };
    if v2 != d.verdict {
        return Err(format!("verdict indépendant {} != déclaré {}", verdict_name(v2), verdict_name(d.verdict)));
    }
    if we2 != d.whole_explained || art2 != d.articulated {
        return Err("drapeaux whole/articulé divergents".to_string());
    }
    let walk = simulate_walk(x)?;
    if walk.trace != d.walk.trace || walk.window != d.walk.window {
        return Err("marche whole divergente".to_string());
    }
    let sig = check_trace(x, &walk)?;
    if sig.periods != d.sig.periods || sig.emission != d.sig.emission {
        return Err("signature de trace divergente".to_string());
    }
    let a = audit(x, alpha)?;
    if !a.sound() {
        return Err(format!("audit whole non sain : {}", a.why()));
    }
    if a.plan.explained() != d.whole_explained {
        return Err("expliqué whole divergent".to_string());
    }
    let mut lts_note = String::from("marche simulée seule (n > cap LTS)");
    if x.len() <= ASCENT_CAP {
        lts_note = crosscheck_lts(x)?;
    }
    let mut segs = 0usize;
    let mut links = 0usize;
    let mut bisims = 0usize;
    match (&d.cert, &cert2) {
        (Some(c), Some(c2)) => {
            if c.sep != c2.sep || c.parts != c2.parts || c.links != c2.links {
                return Err("certificat divergent du re-scan indépendant".to_string());
            }
            if c.links.is_empty() {
                return Err("certificat sans lien".to_string());
            }
            if join(&c.parts, c.sep) != x {
                return Err("reconstruction != percept".to_string());
            }
            let mut sigs: Vec<Signature> = Vec::with_capacity(c.parts.len());
            for (k, p) in c.parts.iter().enumerate() {
                let ap = audit(p, alpha)?;
                if !ap.sound() {
                    return Err(format!("audit segment {k} non sain : {}", ap.why()));
                }
                if !ap.plan.explained() {
                    return Err(format!("segment {k} non expliqué"));
                }
                for cc in optimal_causes(p, alpha)? {
                    let r = replay(p.len(), &cc.desc, alpha)?;
                    if r != *p {
                        return Err(format!("cause non génératrice segment {k}"));
                    }
                }
                let w = simulate_walk(p)?;
                if w.trace != c.traces[k] || w.window != c.windows[k] {
                    return Err(format!("trace segment {k} divergente"));
                }
                check_trace(p, &w)?;
                if p.len() <= ASCENT_CAP {
                    crosscheck_lts(p)?;
                }
                sigs.push(signature(p, alpha)?);
                segs += 1;
            }
            for l in &c.links {
                if lexical_overlap(&c.parts[l.i], &c.parts[l.j]) != 0 {
                    return Err("lien avec recouvrement lexical".to_string());
                }
                let para = paraphrase_link(&sigs[l.i], &sigs[l.j]);
                let conc = concept_link(&sigs[l.i], &sigs[l.j]);
                if para != l.paraphrase || conc != l.concept {
                    return Err("nature du lien divergente".to_string());
                }
                if l.paraphrase {
                    if sigs[l.i].optimal_d != sigs[l.j].optimal_d {
                        return Err("paraphrase sans mêmes d optimaux".to_string());
                    }
                    for &dd in &sigs[l.i].optimal_d {
                        let ca = cause_at(&c.parts[l.i], alpha, dd)?;
                        let cb = cause_at(&c.parts[l.j], alpha, dd)?;
                        if cause_key(&ca) != cause_key(&cb) {
                            return Err("paraphrase sans clés égales".to_string());
                        }
                        if ca.inv.len() <= ASCENT_CAP && cb.inv.len() <= ASCENT_CAP {
                            if !invariant_bisimilar(&ca.inv, &cb.inv)? {
                                return Err("invariants de paraphrase non bisimilaires".to_string());
                            }
                            bisims += 1;
                        }
                    }
                }
                links += 1;
            }
        }
        (None, None) => {
            if d.verdict == Verdict::Bruit && (d.whole_explained || d.articulated) {
                return Err("Bruit avec structure expliquée".to_string());
            }
            if d.verdict == Verdict::Autre && !d.whole_explained && !d.articulated {
                return Err("Autre sans aucune structure".to_string());
            }
        }
        _ => return Err("présence de certificat divergente".to_string()),
    }
    Ok(format!(
        "verdict {} re-dérivé (audit complet) ; whole: {} probes, émission {:?}, périodes {:?} ; {} ; segments={segs}, liens={links}, bisims={bisims}",
        verdict_name(d.verdict), sig.probes, sig.emission, sig.periods, lts_note
    ))
}

pub fn op_signature(x: &[u8], cert: &ReadingCert, alpha: Alphabet) -> Result<OpSig, String> {
    let whole = orbit_key(x);
    let mut keys_by_part: Vec<Vec<CauseKey>> = Vec::with_capacity(cert.parts.len());
    for p in &cert.parts {
        keys_by_part.push(signature(p, alpha)?.causes);
    }
    let mut parts = keys_by_part.clone();
    parts.sort();
    let mut links: Vec<(u8, Vec<CauseKey>, Vec<CauseKey>)> = Vec::new();
    for l in &cert.links {
        let ki = keys_by_part[l.i].clone();
        let kj = keys_by_part[l.j].clone();
        if l.paraphrase {
            links.push((0u8, ki.clone(), kj.clone()));
        }
        if l.concept {
            links.push((1u8, ki, kj));
        }
    }
    links.sort();
    Ok(OpSig { whole, parts, links })
}