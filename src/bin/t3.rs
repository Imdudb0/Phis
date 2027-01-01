//! T3 — harnais : ambiguïté introspective.
//! Verdicts sur corpus contrasté, liens concept/paraphrase NON lexicaux (matrices complètes),
//! spécificité/adversariaux, ancrage bisimulation réel (orbite ⟺ bisim faible, clé ⟺ positions+bisim),
//! témoins HML vérifiés vrai/faux, cross-check MDL à trois chemins (formule / flux réel / layout manuel),
//! garde tautologie, conjecture sur préfixes, relativité au codage, sweep exhaustif + aléatoire.

use phisharp::bisim::{certificate, distinguish, partition, show_formula, Formula, Mode, Steps};
use phisharp::core::{ascent, disjoint_union, Lts};
use phisharp::t2::{
    audit, body_cost, build_desc, decode_desc, encode_desc, frame_cost, gamma_len, mismatch_positions,
    raw_cost, replay, write_gamma, Alphabet, Bits, Desc,
};
use phisharp::t3::{
    ambiguous, cause_key, concept_link, invariant_bisimilar, invariant_witness, lexical_overlap,
    nonlexical_concept_link, nonlexical_paraphrase_link, optimal_causes, orbit_key, paraphrase_link,
    signature, CauseKey, Signature,
};
use std::collections::{BTreeMap, BTreeSet};
use std::process::ExitCode;

struct Tally {
    done: usize,
    failed: Vec<String>,
}

impl Tally {
    fn new() -> Tally {
        Tally { done: 0, failed: Vec::new() }
    }
    fn record(&mut self, name: &str, outcome: Result<String, String>) {
        self.done += 1;
        match outcome {
            Ok(detail) => println!("PASS  {name} :: {detail}"),
            Err(reason) => {
                println!("FAIL  {name} :: {reason}");
                self.failed.push(format!("{name} :: {reason}"));
            }
        }
    }
}

fn need(cond: bool, msg: &str) -> Result<(), String> {
    if cond { Ok(()) } else { Err(msg.to_string()) }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

fn show(w: &[u8]) -> String {
    let mut s = String::new();
    for &b in w {
        if b.is_ascii_alphanumeric() {
            s.push(b as char);
        } else {
            s.push_str(&format!("<{b}>"));
        }
    }
    s
}

fn binary_words(n: usize) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = vec![Vec::new()];
    for _ in 0..n {
        let mut next: Vec<Vec<u8>> = Vec::with_capacity(out.len() * 2);
        for prefix in &out {
            for value in 0u8..2 {
                let mut w = prefix.clone();
                w.push(value);
                next.push(w);
            }
        }
        out = next;
    }
    out
}

/// Renommage injectif dans une région [lo, lo+k) — domaine vérifié explicitement.
fn renamed(w: &[u8], lo: usize, size: usize) -> Result<Vec<u8>, String> {
    let ok = orbit_key(w);
    let k = ok.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    need(lo + k <= size, &format!("région de renommage [{lo},{}) hors alphabet A={size}", lo + k))?;
    Ok(ok.iter().map(|&c| (lo + c) as u8).collect())
}

/// Vocabulaire du percept = nombre de symboles distincts (= nombre de classes d'orbite).
fn distinct_symbols(w: &[u8]) -> usize {
    let s: BTreeSet<u8> = w.iter().copied().collect();
    s.len()
}

/// Paraphrase NON lexicale : renommage injectif vers des symboles NON utilisés.
/// Existe ssi A >= 2k (k symboles utilisés, A-k libres, il en faut k).
fn disjoint_rename(w: &[u8], size: usize) -> Option<Vec<u8>> {
    let ok = orbit_key(w);
    let k = distinct_symbols(w);
    let used: BTreeSet<u8> = w.iter().copied().collect();
    let free: Vec<u8> = (0..size).map(|v| v as u8).filter(|v| !used.contains(v)).collect();
    if free.len() < k {
        return None;
    }
    Some(ok.iter().map(|&c| free[c]).collect())
}

/// Permutation de l'alphabet (v -> size-1-v) : bijection, donc invariance testable
/// même quand l'alphabet est saturé — mais recouvrement lexical NON nul.
fn permuted(w: &[u8], size: usize) -> Vec<u8> {
    w.iter().map(|&v| (size - 1 - v as usize) as u8).collect()
}

/// Layout manuel du flux de description : troisième chemin, indépendant de encode_desc.
fn manual_bits(alpha: Alphabet, n: usize, desc: &Desc) -> Bits {
    let mut b = Bits::new();
    write_gamma(&mut b, n + 1);
    let e = desc.patches.len();
    b.push(if e == 0 { 0 } else { 1 });
    write_gamma(&mut b, desc.inv.len() + 1);
    for &v in &desc.inv {
        b.push_bits(v as u64, alpha.width);
    }
    if e > 0 {
        write_gamma(&mut b, e + 1);
        for &(i, v) in &desc.patches {
            write_gamma(&mut b, i + 1);
            b.push_bits(v as u64, alpha.width);
        }
    }
    b
}

struct Argmin {
    cost: usize,
    ds: Vec<usize>,
    gap: Option<usize>,
    paths: usize,
}

/// Argmin calculé sur le FLUX RÉEL (bits poussés), avec triple accord de coût et
/// decode+replay pour CHAQUE candidat d, pas seulement l'optimal.
fn real_argmin(x: &[u8], alpha: Alphabet) -> Result<Argmin, String> {
    let n = x.len();
    let ds: Vec<usize> = if n == 0 { vec![0] } else { (1..=n).collect() };
    let mut costs: Vec<usize> = Vec::with_capacity(ds.len());
    let mut paths = 0usize;
    for &d in &ds {
        let mm = mismatch_positions(x, d);
        let formula = frame_cost(n) + body_cost(d, &mm, alpha);
        let desc = build_desc(x, d);
        let bits = encode_desc(alpha, n, &desc)?;
        let manual = manual_bits(alpha, n, &desc);
        need(bits.len == formula, &format!("formule != flux réel (d={d}, n={n})"))?;
        need(manual.len == formula, &format!("layout manuel != formule (d={d})"))?;
        need(manual.bytes == bits.bytes, &format!("layout manuel != flux (d={d})"))?;
        need(gamma_len(n + 1) == frame_cost(n), "cadre != gamma(n+1)")?;
        let (n2, d2) = decode_desc(alpha, &bits)?;
        need(n2 == n, &format!("n décodé (d={d})"))?;
        need(replay(n2, &d2, alpha)? == x, &format!("replay != percept (d={d})"))?;
        paths += 1;
        costs.push(formula);
    }
    let cost = *costs.iter().min().ok_or("aucun candidat")?;
    let mut opt: Vec<usize> = Vec::new();
    for (k, &c) in costs.iter().enumerate() {
        if c == cost {
            opt.push(ds[k]);
        }
    }
    let mut sorted = costs.clone();
    sorted.sort_unstable();
    let gap = if sorted.len() >= 2 { Some(sorted[1] - sorted[0]) } else { None };
    Ok(Argmin { cost, ds: opt, gap, paths })
}

// ---------------- moteur de bisimulation : analyse + vérification sémantique des témoins ----------------

struct PairOut {
    same: bool,
    blocks: usize,
    witness: Option<Formula>,
    steps: Steps,
    left: usize,
    right: usize,
}

fn analyze(a: &Lts, b: &Lts) -> Result<PairOut, String> {
    let refs: Vec<&Lts> = vec![a, b];
    let (union, origins) = disjoint_union(&refs);
    let (steps, refn) = partition(&union, Mode::Weak);
    let blocks = certificate(&steps, refn.part())?;
    let same = refn.part()[origins[0]] == refn.part()[origins[1]];
    let witness = distinguish(&steps, &refn.rounds, origins[0], origins[1]);
    Ok(PairOut { same, blocks, witness, steps, left: origins[0], right: origins[1] })
}

fn holds(steps: &Steps, s: usize, f: &Formula) -> bool {
    match f {
        Formula::True => true,
        Formula::Diamond(a, sub) => steps[s].iter().any(|&(a2, t)| a2 == *a && holds(steps, t, sub)),
        Formula::And(v) => v.iter().all(|g| holds(steps, s, g)),
        Formula::Not(sub) => !holds(steps, s, sub),
    }
}

fn check_witness(an: &PairOut) -> Result<String, String> {
    let f = an.witness.clone().ok_or("séparé sans témoin HML")?;
    need(holds(&an.steps, an.left, &f), "témoin non vrai à gauche")?;
    need(!holds(&an.steps, an.right, &f), "témoin non faux à droite")?;
    Ok(show_formula(&f))
}

/// Cache d'ascensions par vecteur d'octets (mêmes entrées ⇒ mêmes résultats, déterministe).
struct Anchor {
    words: Vec<Vec<u8>>,
    ltss: Vec<Lts>,
    index: BTreeMap<Vec<u8>, usize>,
}

impl Anchor {
    fn new() -> Anchor {
        Anchor { words: Vec::new(), ltss: Vec::new(), index: BTreeMap::new() }
    }
    fn id(&mut self, w: &[u8]) -> usize {
        if let Some(&k) = self.index.get(w) {
            return k;
        }
        let l = ascent(w);
        let k = self.ltss.len();
        self.ltss.push(l);
        self.words.push(w.to_vec());
        self.index.insert(w.to_vec(), k);
        k
    }
    fn pair(&self, i: usize, j: usize) -> Result<PairOut, String> {
        analyze(&self.ltss[i], &self.ltss[j])
    }
}

// ---------------- corpus (oracles calculés : A=256) ----------------

struct Item {
    name: &'static str,
    bytes: Vec<u8>,
    expl: bool,
    mult: usize,
    cost: usize,
    raw: usize,
    ds: Vec<usize>,
    es: Vec<usize>,
}

fn item(
    name: &'static str,
    bytes: &[u8],
    expl: bool,
    mult: usize,
    cost: usize,
    raw: usize,
    ds: &[usize],
    es: &[usize],
) -> Item {
    Item {
        name,
        bytes: bytes.to_vec(),
        expl,
        mult,
        cost,
        raw,
        ds: ds.to_vec(),
        es: es.to_vec(),
    }
}

fn corpus() -> Vec<Item> {
    vec![
        item("S1", b"ABABBA", true, 2, 51, 53, &[3, 5], &[1, 0]),
        item("S2", b"CDCCDCD", true, 2, 53, 63, &[3, 5], &[1, 0]),
        item("S3", b"FFGFGFG", true, 2, 61, 63, &[1, 4], &[3, 1]),
        item("D1", b"ababba", true, 2, 51, 53, &[3, 5], &[1, 0]),
        item("D2", b"cdccdcd", true, 2, 53, 63, &[3, 5], &[1, 0]),
        item("D3", b"ffgfgfg", true, 2, 61, 63, &[1, 4], &[3, 1]),
        item("REP", b"HIHIHIHI", true, 1, 27, 71, &[2], &[0]),
        item("DREP", b"hihihihi", true, 1, 27, 71, &[2], &[0]),
        item("COR", b"JKJKJKJKJJJKJKJK", true, 1, 47, 137, &[2], &[1]),
        item("DCOR", b"jkjkjkjkjjjkjkjk", true, 1, 47, 137, &[2], &[1]),
        item("U1", b"LMMMLL", true, 1, 51, 53, &[5], &[0]),
        item("NU", b"NONONONO", true, 1, 27, 71, &[2], &[0]),
        item("TIRR", b"PQQQQ", false, 2, 51, 45, &[3, 5], &[1, 0]),
        item("SAME", b"ABABAB", true, 1, 25, 53, &[2], &[0]),
        item("DISJ_U", b"nooonn", true, 1, 51, 53, &[5], &[0]),
    ]
}

const AMBIG: &[&str] = &["S1", "S2", "S3", "D1", "D2", "D3"];

/// Paires paraphrase attendues (clés de causes égales, octets disjoints).
/// La clique {REP,DREP,NU,SAME} partage la forme « 2-cycle pur » : la forme de cause
/// est agnostique à n (le cadre gamma(n+1) s'annule dans le gain) — assumé.
const PARA: &[(&str, &str)] = &[
    ("S1", "D1"),
    ("S2", "D2"),
    ("S3", "D3"),
    ("U1", "DISJ_U"),
    ("COR", "DCOR"),
    ("REP", "DREP"),
    ("REP", "NU"),
    ("REP", "SAME"),
    ("DREP", "NU"),
    ("DREP", "SAME"),
    ("NU", "SAME"),
];

fn find<'a>(items: &'a [Item], name: &str) -> Result<&'a Item, String> {
    items.iter().find(|it| it.name == name).ok_or_else(|| format!("item manquant {name}"))
}

fn bytes_of(items: &[Item], name: &str) -> Result<Vec<u8>, String> {
    Ok(find(items, name)?.bytes.clone())
}

fn sig_of(items: &[Item], name: &str, alpha: Alphabet) -> Result<Signature, String> {
    let it = find(items, name)?;
    signature(&it.bytes, alpha)
}

fn pairset(pairs: &[(&str, &str)]) -> BTreeSet<(String, String)> {
    let mut s: BTreeSet<(String, String)> = BTreeSet::new();
    for &(a, b) in pairs {
        s.insert((a.to_string(), b.to_string()));
        s.insert((b.to_string(), a.to_string()));
    }
    s
}

fn cause_at(x: &[u8], alpha: Alphabet, d: usize) -> Result<Desc, String> {
    for c in optimal_causes(x, alpha)? {
        if c.desc.inv.len() == d {
            return Ok(c.desc);
        }
    }
    Err(format!("pas de cause optimale d={d}"))
}

fn combined(desc: &Desc) -> Vec<u8> {
    let mut w = desc.inv.clone();
    for &(_, v) in &desc.patches {
        w.push(v);
    }
    w
}

fn positions(desc: &Desc) -> Vec<usize> {
    desc.patches.iter().map(|&(i, _)| i).collect()
}

// ---------------- checks ----------------

fn check_verdicts(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut lines: Vec<String> = Vec::new();
    let mut amb: BTreeSet<String> = BTreeSet::new();
    for it in items {
        let s = signature(&it.bytes, alpha)?;
        need(s.explained == it.expl, &format!("{}: expliqué={}", it.name, s.explained))?;
        need(s.multiplicity == it.mult, &format!("{}: mult={} attendu {}", it.name, s.multiplicity, it.mult))?;
        need(s.cost == it.cost && s.raw == it.raw, &format!("{}: coût {}/{} attendu {}/{}", it.name, s.cost, s.raw, it.cost, it.raw))?;
        need(s.optimal_d == it.ds, &format!("{}: d={:?} attendu {:?}", it.name, s.optimal_d, it.ds))?;
        let cs = optimal_causes(&it.bytes, alpha)?;
        let es: Vec<usize> = cs.iter().map(|c| c.desc.patches.len()).collect();
        need(es == it.es, &format!("{}: e={:?} attendu {:?}", it.name, es, it.es))?;
        let a = ambiguous(&s);
        need(a == (it.expl && it.mult >= 2), &format!("{}: verdict incohérent", it.name))?;
        if a {
            amb.insert(it.name.to_string());
        }
        lines.push(format!(
            "{}={} expl={} mult={} {}/{} d={:?} e={:?} amb={}",
            it.name, show(&it.bytes), s.explained as u8, s.multiplicity, s.cost, s.raw, s.optimal_d, es, a as u8
        ));
    }
    let expect: BTreeSet<String> = AMBIG.iter().map(|s| s.to_string()).collect();
    need(amb == expect, &format!("ensemble ambigu {amb:?} != attendu {expect:?}"))?;
    Ok(lines.join("\n      "))
}

fn check_mdl_anchor(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut paths = 0usize;
    let mut causes = 0usize;
    for it in items {
        let s = signature(&it.bytes, alpha)?;
        let ra = real_argmin(&it.bytes, alpha)?;
        paths += ra.paths;
        need(ra.cost == s.cost, &format!("{}: coût flux != signature", it.name))?;
        need(ra.ds == s.optimal_d, &format!("{}: argmin flux {:?} != signature {:?}", it.name, ra.ds, s.optimal_d))?;
        need(s.raw == raw_cost(it.bytes.len(), alpha), &format!("{}: brut", it.name))?;
        let a = audit(&it.bytes, alpha)?;
        need(a.sound(), &format!("{}: audit non sain : {}", it.name, a.why()))?;
        need(a.plan.cost == s.cost, &format!("{}: coût T2 != T3", it.name))?;
        need(a.plan.explained() == s.explained, &format!("{}: expliqué T2 != T3", it.name))?;
        need(s.optimal_d.contains(&a.plan.d()), &format!("{}: gagnant T2 hors argmin T3", it.name))?;
        for c in optimal_causes(&it.bytes, alpha)? {
            causes += 1;
            need(replay(it.bytes.len(), &c.desc, alpha)? == it.bytes, &format!("{}: cause non génératrice", it.name))?;
            let bits = encode_desc(alpha, it.bytes.len(), &c.desc)?;
            need(bits.len == c.cost, &format!("{}: coût cause != flux", it.name))?;
            let (n2, d2) = decode_desc(alpha, &bits)?;
            need(n2 == it.bytes.len() && replay(n2, &d2, alpha)? == it.bytes, &format!("{}: round-trip cause", it.name))?;
            if s.explained {
                need(c.desc.inv.len() < it.bytes.len(), &format!("{}: tautologie optimale acceptée", it.name))?;
            }
        }
    }
    Ok(format!(
        "{paths} candidats : formule=flux réel=layout manuel + decode/replay ; {causes} causes optimales regénératrices ; audit T2 sain et accordé partout ; tautologie exclue si expliqué"
    ))
}

fn check_concept_matrix(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let amb: BTreeSet<&str> = AMBIG.iter().copied().collect();
    let mut pos = 0usize;
    let mut neg = 0usize;
    for a in items {
        for b in items {
            if a.name == b.name {
                continue;
            }
            let got = nonlexical_concept_link(&a.bytes, &b.bytes, alpha)?;
            let want = amb.contains(a.name) && amb.contains(b.name)
                && lexical_overlap(&a.bytes, &b.bytes) == 0;
            need(got == want, &format!("concept {}↔{} = {got}, attendu {want}", a.name, b.name))?;
            let rev = nonlexical_concept_link(&b.bytes, &a.bytes, alpha)?;
            need(rev == got, &format!("asymétrie concept {}↔{}", a.name, b.name))?;
            if got {
                pos += 1;
                let sa = signature(&a.bytes, alpha)?;
                let sb = signature(&b.bytes, alpha)?;
                need(ambiguous(&sa) && ambiguous(&sb), "lien concept sur non-ambiguës")?;
                need(concept_link(&sa, &sb), "concept_link désaccord")?;
            } else {
                neg += 1;
            }
        }
    }
    need(pos == 30, &format!("liens concept ordonnés={pos}, attendu 30 (15 paires)"))?;
    Ok(format!(
        "matrice 15×15 hors diagonale : {pos} liens concept non lexicaux (15 paires, toutes ambiguës), {neg} non-liens ; symétrie ; lien ⟹ deux ambiguës"
    ))
}

fn check_paraphrase_matrix(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let expect = pairset(PARA);
    let mut pos = 0usize;
    let mut neg = 0usize;
    for a in items {
        for b in items {
            if a.name == b.name {
                continue;
            }
            let got = nonlexical_paraphrase_link(&a.bytes, &b.bytes, alpha)?;
            let want = expect.contains(&(a.name.to_string(), b.name.to_string()));
            need(got == want, &format!("paraphrase {}↔{} = {got}, attendu {want}", a.name, b.name))?;
            if got {
                pos += 1;
                let sa = signature(&a.bytes, alpha)?;
                let sb = signature(&b.bytes, alpha)?;
                need(sa.causes == sb.causes, "paraphrase sans clés égales")?;
                need(sa.multiplicity == sb.multiplicity && sa.explained == sb.explained, "paraphrase sans même signature")?;
                need(lexical_overlap(&a.bytes, &b.bytes) == 0, "paraphrase avec recouvrement lexical")?;
                need(paraphrase_link(&sa, &sb), "paraphrase_link désaccord")?;
            } else {
                neg += 1;
            }
        }
    }
    need(pos == 22, &format!("liens paraphrase ordonnés={pos}, attendu 22 (11 paires)"))?;
    Ok(format!(
        "{pos} liens paraphrase non lexicaux (11 paires : S1/D1, S2/D2, S3/D3, U1/DISJ_U, COR/DCOR + clique 2-cycle REP/DREP/NU/SAME), {neg} non-liens ; paraphrase ⟹ mêmes clés de causes"
    ))
}

fn check_specificity(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let s1 = bytes_of(items, "S1")?;
    let mut parts: Vec<String> = Vec::new();
    for name in ["U1", "NU", "TIRR", "SAME", "DISJ_U", "REP", "COR"] {
        let y = bytes_of(items, name)?;
        let bad = nonlexical_concept_link(&s1, &y, alpha)?;
        need(!bad, &format!("S1↔{name} lié comme ambiguïté"))?;
        let sa = sig_of(items, "S1", alpha)?;
        let sb = sig_of(items, name, alpha)?;
        parts.push(format!("{name}(mult={},expl={})", sb.multiplicity, sb.explained as u8));
        need(sa.multiplicity == 2, "S1 mult attendue 2")?;
    }
    let same = bytes_of(items, "SAME")?;
    need(lexical_overlap(&s1, &same) == 2, "recouvrement S1/SAME attendu 2")?;
    need(!ambiguous(&sig_of(items, "SAME", alpha)?), "SAME (mêmes octets que S1) déclaré ambigu")?;
    let d2 = bytes_of(items, "D2")?;
    need(lexical_overlap(&s1, &d2) == 0, "S1/D2 devrait être disjoint")?;
    need(nonlexical_concept_link(&s1, &d2, alpha)?, "S1↔D2 : lien concept attendu")?;
    need(!nonlexical_paraphrase_link(&s1, &d2, alpha)?, "S1↔D2 : paraphrase inattendue (formes distinctes)")?;
    let tirr = sig_of(items, "TIRR", alpha)?;
    need(tirr.multiplicity >= 2 && !tirr.explained && !ambiguous(&tirr), "ex æquo irréductible déclaré ambigu")?;
    need(tirr.optimal_d.contains(&5), "TIRR : la tautologie d=n devrait être dans l'ex æquo")?;
    let rep = sig_of(items, "REP", alpha)?;
    let nu = sig_of(items, "NU", alpha)?;
    need(!concept_link(&rep, &nu), "concept_link sans garde multiplicité")?;
    Ok(format!(
        "S1 non lié à {} ; S1/SAME recouvrement=2 sans lien (non lexical) ; S1/D2 recouvrement=0 avec lien ; TIRR ex æquo irréductible non ambigu ; garde mult≥2 active",
        parts.join(", ")
    ))
}

fn check_invariant_anchor(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut anchor = Anchor::new();
    let mut ids: Vec<usize> = Vec::new();
    let mut invs: Vec<Vec<u8>> = Vec::new();
    for it in items {
        for c in optimal_causes(&it.bytes, alpha)? {
            let inv = c.desc.inv.clone();
            let id = anchor.id(&inv);
            ids.push(id);
            invs.push(inv);
        }
    }
    let m = anchor.words.len();
    let mut checked = 0usize;
    let mut sep = 0usize;
    let mut wit = 0usize;
    for i in 0..m {
        for j in i..m {
            let an = anchor.pair(i, j)?;
            let same_orbit = orbit_key(&anchor.words[i]) == orbit_key(&anchor.words[j]);
            need(an.same == same_orbit, &format!("orbite ≠ bisim faible : {} / {}", show(&anchor.words[i]), show(&anchor.words[j])))?;
            let module = invariant_bisimilar(&anchor.words[i], &anchor.words[j])?;
            need(module == an.same, "t3::invariant_bisimilar ≠ moteur")?;
            let ms = invariant_witness(&anchor.words[i], &anchor.words[j])?;
            match (an.witness.clone(), ms) {
                (None, None) => need(an.same, "séparé sans témoin")?,
                (Some(f), Some(t)) => {
                    need(!an.same, "témoin sur même bloc")?;
                    let shown = check_witness(&an)?;
                    need(shown == t, "témoin t3 ≠ témoin moteur")?;
                    let _ = f;
                    wit += 1;
                }
                _ => return Err("désaccord présence de témoin".to_string()),
            }
            if !an.same {
                sep += 1;
            }
            checked += 1;
        }
    }
    need(invs.len() == 22, &format!("causes du corpus={}, attendu 22", invs.len()))?;
    Ok(format!(
        "{checked} paires d'invariants ({} distincts) : orbite ⟺ bisim faible certifiée, {sep} séparées, {wit} témoins HML vérifiés vrai à gauche / faux à droite",
        m
    ))
}

fn check_cause_anchor(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut anchor = Anchor::new();
    let mut ids: Vec<usize> = Vec::new();
    let mut keys: Vec<CauseKey> = Vec::new();
    let mut pos: Vec<Vec<usize>> = Vec::new();
    let mut owners: Vec<String> = Vec::new();
    for it in items {
        for c in optimal_causes(&it.bytes, alpha)? {
            let w = combined(&c.desc);
            let id = anchor.id(&w);
            ids.push(id);
            keys.push(cause_key(&c.desc));
            pos.push(positions(&c.desc));
            owners.push(format!("{}:d={}", it.name, c.desc.inv.len()));
        }
    }
    let m = ids.len();
    let mut checked = 0usize;
    let mut equal = 0usize;
    let mut finer = 0usize;
    for i in 0..m {
        for j in 0..m {
            if i == j {
                continue;
            }
            let an = anchor.pair(ids[i], ids[j])?;
            let eqk = keys[i] == keys[j];
            let want = pos[i] == pos[j] && an.same;
            need(eqk == want, &format!("clé de cause ≠ (positions + bisim) : {} / {}", owners[i], owners[j]))?;
            if eqk {
                equal += 1;
            }
            if an.same && !eqk {
                finer += 1;
            }
            checked += 1;
        }
    }
    need(finer > 0, "aucun cas où la clé est strictement plus fine que la bisim de l'invariant")?;
    Ok(format!(
        "{checked} paires de causes : clé ⟺ (positions des patchs égales ∧ mots combinés bisimilaires) ; {equal} clés égales ; {finer} paires bisimilaires mais de clés distinctes (les patchs comptent)"
    ))
}

fn check_causes_separated(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut parts: Vec<String> = Vec::new();
    for it in items {
        let s = signature(&it.bytes, alpha)?;
        if !ambiguous(&s) {
            continue;
        }
        let cs = optimal_causes(&it.bytes, alpha)?;
        need(cs.len() >= 2, &format!("{}: ambiguë sans deux causes", it.name))?;
        for i in 0..cs.len() {
            for j in (i + 1)..cs.len() {
                let a = cs[i].desc.inv.clone();
                let b = cs[j].desc.inv.clone();
                need(a.len() != b.len(), &format!("{}: deux causes de même longueur d", it.name))?;
                need(cause_key(&cs[i].desc) != cause_key(&cs[j].desc), &format!("{}: causes non équivalentes attendues", it.name))?;
                let la = ascent(&a);
                let lb = ascent(&b);
                let an = analyze(&la, &lb)?;
                need(!an.same, &format!("{}: causes optimales bisimilaires", it.name))?;
                let f = check_witness(&an)?;
                parts.push(format!("{} d={} vs d={} : {}", it.name, a.len(), b.len(), f));
            }
        }
    }
    need(parts.len() == 6, &format!("paires de causes séparées={}, attendu 6", parts.len()))?;
    Ok(parts.join("\n      "))
}

fn check_paraphrase_bisim(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut parts: Vec<String> = Vec::new();
    for (a, b) in [("S1", "D1"), ("S2", "D2"), ("S3", "D3")] {
        let xa = bytes_of(items, a)?;
        let xb = bytes_of(items, b)?;
        need(lexical_overlap(&xa, &xb) == 0, &format!("{a}/{b} non disjoints"))?;
        let sa = signature(&xa, alpha)?;
        let sb = signature(&xb, alpha)?;
        need(sa.optimal_d == sb.optimal_d, &format!("{a}/{b} : d optimaux différents"))?;
        need(sa.causes == sb.causes, &format!("{a}/{b} : clés différentes"))?;
        for &d in &sa.optimal_d {
            let da = cause_at(&xa, alpha, d)?;
            let db = cause_at(&xb, alpha, d)?;
            let la = ascent(&da.inv);
            let lb = ascent(&db.inv);
            let an = analyze(&la, &lb)?;
            need(an.same, &format!("{a}/{b} d={d} : invariants non bisimilaires"))?;
            need(an.witness.is_none(), "témoin sur invariants bisimilaires")?;
            need(cause_key(&da) == cause_key(&db), "clés divergentes sur paraphrase")?;
            parts.push(format!("{a}/{b} d={d} : {} ~ {} (blocs={})", show(&da.inv), show(&db.inv), an.blocks));
        }
    }
    let x1 = bytes_of(items, "S1")?;
    let x2 = bytes_of(items, "D2")?;
    let d1 = cause_at(&x1, alpha, 5)?;
    let d2 = cause_at(&x2, alpha, 5)?;
    let la = ascent(&d1.inv);
    let lb = ascent(&d2.inv);
    let an = analyze(&la, &lb)?;
    need(!an.same, "S1/D2 d=5 : invariants devraient être séparés")?;
    let f = check_witness(&an)?;
    parts.push(format!("S1/D2 d=5 séparés : {} ≠ {} témoin={}", show(&d1.inv), show(&d2.inv), f));
    Ok(parts.join("\n      "))
}

fn check_near_miss(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut parts: Vec<String> = Vec::new();
    for (name, want_gap, want_amb) in
        [("S1", 0usize, true), ("S2", 0, true), ("S3", 0, true), ("U1", 1, false), ("DISJ_U", 1, false), ("TIRR", 0, false)]
    {
        let x = bytes_of(items, name)?;
        let ra = real_argmin(&x, alpha)?;
        let g = ra.gap.ok_or("écart indéfini")?;
        need(g == want_gap, &format!("{name}: écart={g} attendu {want_gap}"))?;
        let s = signature(&x, alpha)?;
        need(ambiguous(&s) == want_amb, &format!("{name}: verdict attendu {want_amb}"))?;
        parts.push(format!("{name}: écart={g} bits, mult={}, amb={}", s.multiplicity, ambiguous(&s) as u8));
    }
    Ok(format!("{} — U1/DISJ_U à 1 bit de l'ex æquo restent NON ambiguës (le verdict est l'argmin exact, pas la proximité)", parts.join(" ; ")))
}

fn check_prefixes(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let full = bytes_of(items, "S1")?;
    let mut parts: Vec<String> = Vec::new();
    let mut last_mult = 0usize;
    for n in 0..=full.len() {
        let x = full[..n].to_vec();
        let s = signature(&x, alpha)?;
        let a = audit(&x, alpha)?;
        need(a.sound(), &format!("préfixe n={n}: audit non sain : {}", a.why()))?;
        need(a.plan.cost == s.cost, &format!("préfixe n={n}: coût T2 != T3"))?;
        let ra = real_argmin(&x, alpha)?;
        need(ra.ds == s.optimal_d, &format!("préfixe n={n}: argmin flux divergent"))?;
        let amb = ambiguous(&s);
        if n < full.len() {
            need(!amb, &format!("préfixe n={n} déclaré ambigu (conjecture prématurée)"))?;
        } else {
            need(amb, "percept complet non ambigu")?;
        }
        last_mult = s.multiplicity;
        parts.push(format!("n={n}:expl={}:mult={}:amb={}", s.explained as u8, s.multiplicity, amb as u8));
    }
    need(last_mult == 2, "multiplicité finale attendue 2")?;
    Ok(format!("{} — la conclusion est une conjecture révisée par la continuité de la perception (mult 1 → 2)", parts.join(" ")))
}

fn check_relativity() -> Result<String, String> {
    let a2 = Alphabet::new(2)?;
    let a256 = Alphabet::new(256)?;
    let x2: Vec<u8> = vec![0, 1, 0, 1, 1, 0];
    let x8 = b"ABABBA".to_vec();
    need(orbit_key(&x2) == orbit_key(&x8), "structure d'égalité différente")?;
    let s2 = signature(&x2, a2)?;
    let s8 = signature(&x8, a256)?;
    need(!s2.explained && !ambiguous(&s2), "A=2 : devrait être irréductible donc non ambigu")?;
    need(s8.explained && ambiguous(&s8) && s8.multiplicity == 2, "A=256 : ambiguïté attendue")?;
    let au2 = audit(&x2, a2)?;
    let au8 = audit(&x8, a256)?;
    need(au2.sound() && au8.sound(), "audit non sain (relativité)")?;
    Ok(format!(
        "même orbite, A=2 : coût {} >= brut {} (non ambigu) ; A=256 : coût {} < brut {} mult=2 (ambigu) — l'ambiguïté est RELATIVE au codage, pas au « sens »",
        s2.cost, s2.raw, s8.cost, s8.raw
    ))
}

fn check_other_concepts(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut parts: Vec<String> = Vec::new();
    for (a, b) in [("REP", "DREP"), ("COR", "DCOR"), ("U1", "DISJ_U")] {
        let xa = bytes_of(items, a)?;
        let xb = bytes_of(items, b)?;
        need(nonlexical_paraphrase_link(&xa, &xb, alpha)?, &format!("{a}/{b} : lien paraphrase attendu"))?;
        let sa = sig_of(items, a, alpha)?;
        let sb = sig_of(items, b, alpha)?;
        need(!concept_link(&sa, &sb), &format!("{a}/{b} : ne doit pas être un lien d'ambiguïté"))?;
        parts.push(format!("{a}/{b}:mult={}:e={:?}", sa.multiplicity, sa.causes.len()));
    }
    let rep = bytes_of(items, "REP")?;
    let cor = bytes_of(items, "COR")?;
    need(!nonlexical_paraphrase_link(&rep, &cor, alpha)?, "répétition pure et corruption ne doivent pas se confondre")?;
    let sr = signature(&rep, alpha)?;
    let sc = signature(&cor, alpha)?;
    need(sr.causes != sc.causes, "formes de causes identiques entre e=0 et e=1")?;
    for n in 1..=12usize {
        let w = vec![b'A'; n];
        let s = signature(&w, alpha)?;
        need(s.multiplicity == 1, &format!("mot constant n={n} : mult={} != 1", s.multiplicity))?;
    }
    let collapsed = vec![b'A'; 6];
    let s = signature(&collapsed, alpha)?;
    need(!ambiguous(&s), "effondrement non injectif de S1 encore ambigu")?;
    Ok(format!(
        "autres concepts ancrés par le même mécanisme : {} ; répétition(e=0) ≠ corruption(e=1) ; mots constants n=1..12 mult=1 ; effondrement non injectif de S1 → non ambigu",
        parts.join(", ")
    ))
}

fn check_rename_invariance(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut n_ok = 0usize;
    for it in items {
        let y = renamed(&it.bytes, 200, 256)?;
        need(lexical_overlap(&it.bytes, &y) == 0, &format!("{}: renommage non disjoint", it.name))?;
        let sx = signature(&it.bytes, alpha)?;
        let sy = signature(&y, alpha)?;
        need(sx.explained == sy.explained && sx.multiplicity == sy.multiplicity, &format!("{}: signature non invariante", it.name))?;
        need(sx.cost == sy.cost && sx.raw == sy.raw && sx.optimal_d == sy.optimal_d, &format!("{}: coûts non invariants", it.name))?;
        need(sx.causes == sy.causes, &format!("{}: clés non invariantes", it.name))?;
        let a = audit(&y, alpha)?;
        need(a.sound(), &format!("{}: audit renommé non sain : {}", it.name, a.why()))?;
        if sx.explained {
            need(nonlexical_paraphrase_link(&it.bytes, &y, alpha)?, &format!("{}: lien paraphrase renommé absent", it.name))?;
        }
        n_ok += 1;
    }
    Ok(format!(
        "{n_ok} percepts : renommage injectif disjoint préserve expliqué/multiplicité/coût/brut/d/clés — la signature ne dépend que de position+égalité, pas de l'identité des octets"
    ))
}

fn sweep_binary(max_n: usize) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut lines: Vec<String> = Vec::new();
    let mut total = 0usize;
    let mut ties_e = 0usize;
    let mut ties_i = 0usize;
    let mut max_mult = 1usize;
    let mut collisions = 0usize;
    let mut candidates = 0usize;
    for n in 0..=max_n {
        let words = binary_words(n);
        let mut expl = 0usize;
        let mut irr = 0usize;
        let mut te = 0usize;
        let mut ti = 0usize;
        let mut amb = 0usize;
        for x in &words {
            total += 1;
            let s = signature(x, alpha)?;
            let ra = real_argmin(x, alpha)?;
            candidates += ra.paths;
            need(ra.cost == s.cost && ra.ds == s.optimal_d, &format!("n={n} {:?}: argmin flux divergent", x))?;
            need(s.multiplicity == s.optimal_d.len(), &format!("n={n} {:?}: mult != #d optimaux", x))?;
            let cs = optimal_causes(x, alpha)?;
            let ks: BTreeSet<CauseKey> = cs.iter().map(|c| cause_key(&c.desc)).collect();
            if ks.len() != cs.len() {
                collisions += 1;
            }
            need(ks.len() == s.multiplicity, &format!("n={n} {:?}: clés != multiplicité", x))?;
            let a = audit(x, alpha)?;
            need(a.sound(), &format!("n={n} {:?}: audit non sain : {}", x, a.why()))?;
            need(a.plan.cost == s.cost && a.plan.explained() == s.explained, &format!("n={n} {:?}: T2/T3 désaccord", x))?;
            need(s.optimal_d.contains(&a.plan.d()), &format!("n={n} {:?}: gagnant T2 hors argmin", x))?;
            if s.explained {
                expl += 1;
                for c in &cs {
                    need(c.desc.inv.len() < n, &format!("n={n} {:?}: tautologie optimale", x))?;
                    need(replay(n, &c.desc, alpha)? == *x, "cause non génératrice")?;
                }
            } else {
                irr += 1;
            }
            if s.multiplicity >= 2 {
                if s.explained { te += 1; } else { ti += 1; }
            }
            if ambiguous(s_ref(&s)) {
                amb += 1;
            }
            need(ambiguous(&s) == (s.explained && s.multiplicity >= 2), "verdict incohérent")?;
            if s.multiplicity > max_mult {
                max_mult = s.multiplicity;
            }
            let y = renamed(x, 200, 256)?;
            need(lexical_overlap(x, &y) == 0, "renommage non disjoint")?;
            let sy = signature(&y, alpha)?;
            need(sy.explained == s.explained && sy.multiplicity == s.multiplicity && sy.cost == s.cost
                && sy.raw == s.raw && sy.causes == s.causes, &format!("n={n} {:?}: signature non invariante par renommage", x))?;
            if s.explained {
                need(nonlexical_paraphrase_link(x, &y, alpha)?, "lien paraphrase renommé absent")?;
            }
        }
        if n <= 5 {
            need(te == 0, &format!("n={n}: ex æquo expliqués={te}, attendu 0"))?;
        }
        if n == 6 || n == 7 {
            need(te == 4, &format!("n={n}: ex æquo expliqués={te}, attendu 4"))?;
        }
        ties_e += te;
        ties_i += ti;
        lines.push(format!(
            "n={n}: mots={}, expliqués={expl}, irr={irr}, ex æquo expliqués={te}, ex æquo irréductibles={ti}, ambiguës={amb}",
            words.len()
        ));
    }
    need(total == 1023, &format!("mots={total}, attendu 1023"))?;
    need(ties_e == 46, &format!("ex æquo expliqués={ties_e}, attendu 46"))?;
    need(ties_i == 8, &format!("ex æquo irréductibles={ties_i}, attendu 8"))?;
    need(max_mult == 2, &format!("multiplicité max={max_mult}, attendue 2"))?;
    need(collisions == 0, &format!("collisions de clés={collisions}"))?;
    lines.push(format!(
        "TOTAL mots={total}, candidats vérifiés={candidates}, ex æquo expliqués={ties_e}, ex æquo irréductibles={ties_i}, mult_max={max_mult}, collisions=0",
    ));
    Ok(lines.join("\n      "))
}

fn s_ref(s: &Signature) -> &Signature {
    s
}

fn random_family(size: usize, n: usize, count: usize, seed: u64) -> Result<String, String> {
    let alpha = Alphabet::new(size)?;
    let cap = if size == 2 { 2usize } else { 128usize };
    let mut rng = Rng(seed);
    let mut expl = 0usize;
    let mut amb = 0usize;
    let mut ties = 0usize;
    let mut perms = 0usize;
    let mut disjoint = 0usize;
    let mut saturated = 0usize;
    for _ in 0..count {
        let x: Vec<u8> = (0..n).map(|_| (rng.next_u64() % cap as u64) as u8).collect();
        let s = signature(&x, alpha)?;
        let ra = real_argmin(&x, alpha)?;
        need(ra.cost == s.cost && ra.ds == s.optimal_d, "aléatoire : argmin flux divergent")?;
        need(s.multiplicity == s.optimal_d.len(), "aléatoire : mult != #d")?;
        let a = audit(&x, alpha)?;
        need(a.sound(), &format!("aléatoire : audit non sain : {}", a.why()))?;
        need(a.plan.cost == s.cost && a.plan.explained() == s.explained, "aléatoire : T2/T3 désaccord")?;
        let cs = optimal_causes(&x, alpha)?;
        let ks: BTreeSet<CauseKey> = cs.iter().map(|c| cause_key(&c.desc)).collect();
        need(ks.len() == s.multiplicity, "aléatoire : clés != multiplicité")?;
        if s.explained {
            expl += 1;
            for c in &cs {
                need(c.desc.inv.len() < n, "aléatoire : tautologie optimale")?;
            }
        }
        if s.multiplicity >= 2 { ties += 1; }
        if ambiguous(&s) { amb += 1; }

        // (a) invariance par permutation : toujours possible, recouvrement lexical NON nul.
        let p = permuted(&x, size);
        let sp = signature(&p, alpha)?;
        need(sp.explained == s.explained && sp.multiplicity == s.multiplicity && sp.cost == s.cost
            && sp.raw == s.raw && sp.causes == s.causes,
            "aléatoire : signature non invariante par permutation")?;
        perms += 1;

        // (b) paraphrase NON lexicale : existe ssi A >= 2k. Sinon on ASSERT l'impossibilité.
        let k = distinct_symbols(&x);
        match disjoint_rename(&x, size) {
            Some(y) => {
                need(size >= 2 * k, "renommage disjoint admis hors condition A>=2k")?;
                need(lexical_overlap(&x, &y) == 0, "aléatoire : renommage non disjoint")?;
                let sy = signature(&y, alpha)?;
                need(sy.explained == s.explained && sy.multiplicity == s.multiplicity
                    && sy.cost == s.cost && sy.raw == s.raw && sy.causes == s.causes,
                    "aléatoire : signature non invariante par renommage disjoint")?;
                if s.explained {
                    need(nonlexical_paraphrase_link(&x, &y, alpha)?, "aléatoire : lien paraphrase absent")?;
                }
                disjoint += 1;
            }
            None => {
                need(size < 2 * k, "renommage disjoint refusé alors que A>=2k")?;
                saturated += 1;
            }
        }
    }
    Ok(format!(
        "mots={count}, expliqués={expl}, ex æquo={ties}, ambiguës={amb}, permutations_invariantes={perms}, renommages_disjoints={disjoint}, alphabet_saturé={saturated} (A>=2k requis ; sonnerie + invariance, aucun oracle de contenu)"
    ))
}

fn check_lexical_saturation() -> Result<String, String> {
    let mut tested = 0usize;
    let mut possible = 0usize;
    let mut impossible = 0usize;
    let mut links = 0usize;
    let mut lines: Vec<String> = Vec::new();
    for size in [2usize, 3, 4, 5, 256] {
        let alpha = Alphabet::new(size)?;
        let mut ok = 0usize;
        let mut ko = 0usize;
        for n in 0..=5usize {
            for x in binary_words(n) {
                let k = distinct_symbols(&x);
                let got = disjoint_rename(&x, size);
                let want = size >= 2 * k;
                need(got.is_some() == want,
                    &format!("A={size} n={n} k={k} : disjoint={} attendu {want}", got.is_some()))?;
                tested += 1;
                match got {
                    Some(y) => {
                        ok += 1;
                        need(lexical_overlap(&x, &y) == 0, "recouvrement non nul sur renommage disjoint")?;
                        let sx = signature(&x, alpha)?;
                        let sy = signature(&y, alpha)?;
                        need(sx.explained == sy.explained && sx.multiplicity == sy.multiplicity
                            && sx.cost == sy.cost && sx.causes == sy.causes,
                            "signature non invariante par renommage disjoint")?;
                        if sx.explained {
                            need(nonlexical_paraphrase_link(&x, &y, alpha)?, "lien paraphrase absent")?;
                            links += 1;
                        }
                    }
                    None => {
                        ko += 1;
                        need(size - k < k, "alphabet déclaré saturé alors qu'il reste de la place")?;
                    }
                }
            }
        }
        possible += ok;
        impossible += ko;
        lines.push(format!("A={size}:possible={ok}/saturé={ko}"));
    }
    let a2 = Alphabet::new(2)?;
    for n in 1..=6usize {
        for x in binary_words(n) {
            if distinct_symbols(&x) == 2 {
                need(disjoint_rename(&x, 2).is_none(),
                    "A=2 : paraphrase non lexicale devrait être impossible")?;
                let p = permuted(&x, 2);
                need(lexical_overlap(&x, &p) == 2,
                    "A=2 : la permutation devrait recouvrir tout le vocabulaire")?;
                let sx = signature(&x, a2)?;
                let sp = signature(&p, a2)?;
                need(sx.causes == sp.causes && sx.multiplicity == sp.multiplicity,
                    "A=2 : invariance par permutation violée")?;
            }
        }
    }
    Ok(format!(
        "{} ; total={tested}, possibles={possible}, saturés={impossible}, liens non lexicaux vérifiés={links} — CONDITION : paraphrase sans vocabulaire commun possible ssi A >= 2k (k=vocabulaire du percept) ; sous A=2 le but est structurellement IMPOSSIBLE, d'où le corpus A=256",
        lines.join(", ")
    ))
}

fn main() -> ExitCode {
    let items = corpus();
    let mut t = Tally::new();
    t.record("verdicts d'ambiguïté (corpus contrasté)", check_verdicts(&items));
    t.record("ancrage MDL réel (3 chemins + decode/replay + audit T2)", check_mdl_anchor(&items));
    t.record("matrice des liens de concept (non lexicaux)", check_concept_matrix(&items));
    t.record("matrice des liens de paraphrase (non lexicaux)", check_paraphrase_matrix(&items));
    t.record("spécificité / adversariaux", check_specificity(&items));
    t.record("ancrage bisimulation des invariants", check_invariant_anchor(&items));
    t.record("ancrage bisimulation des causes complètes", check_cause_anchor(&items));
    t.record("causes optimales deux-à-deux séparées + témoins HML", check_causes_separated(&items));
    t.record("paraphrase : invariants correspondants bisimilaires", check_paraphrase_bisim(&items));
    t.record("near-miss : écart 1 bit ≠ ex æquo", check_near_miss(&items));
    t.record("conjecture sur préfixes (perception incomplète)", check_prefixes(&items));
    t.record("relativité de l'ambiguïté au codage", check_relativity());
    t.record("saturation lexique : condition A >= 2k", check_lexical_saturation());
    t.record("généralisation à d'autres concepts", check_other_concepts(&items));
    t.record("invariance par renommage injectif disjoint", check_rename_invariance(&items));
    t.record("sweep exhaustif A=256 motifs binaires n=0..9", sweep_binary(9));
    t.record("aléatoire A=256 n=64", random_family(256, 64, 64, 0x5EED_1234));
    t.record("aléatoire A=2 n=64", random_family(2, 64, 64, 0xABCD_9876));
    t.record("aléatoire A=2 n=128", random_family(2, 128, 16, 0x1234_5678));
    println!("---");
    println!("checks={}, échecs={}", t.done, t.failed.len());
    if t.failed.is_empty() {
        println!("VERDICT T3: GO");
        ExitCode::SUCCESS
    } else {
        println!("VERDICT T3: NO-GO");
        for f in &t.failed {
            println!("  - {f}");
        }
        ExitCode::FAILURE
    }
}