use phisharp::core::ascent;
use phisharp::residue::{minimal_period, residue_of};
use phisharp::t2::{best_fast, Alphabet};
use phisharp::t3::{lexical_overlap, nonlexical_concept_link, nonlexical_paraphrase_link};
use phisharp::t4::{
    bounded_traces, check_trace, classify, crosscheck_lts, join, lts_walk, op_signature,
    simulate_walk, trace_facts, trace_sig, verdict_name, verify, Verdict, ASCENT_CAP, TRACE_CAP,
};
use std::collections::BTreeSet;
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
        if b.is_ascii_alphanumeric() || b == b' ' || b == b'-' || b == b'!' {
            s.push(b as char);
        } else {
            s.push_str(&format!("<{b}>"));
        }
    }
    s
}

fn all_words(alphabet: usize, n: usize) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = vec![Vec::new()];
    for _ in 0..n {
        let mut next: Vec<Vec<u8>> = Vec::with_capacity(out.len() * alphabet);
        for prefix in &out {
            for value in 0..alphabet {
                let mut w = prefix.clone();
                w.push(value as u8);
                next.push(w);
            }
        }
        out = next;
    }
    out
}

fn power(base: &[u8], k: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(base.len() * k);
    for _ in 0..k {
        out.extend_from_slice(base);
    }
    out
}

fn split_words(x: &[u8], sep: u8) -> Vec<Vec<u8>> {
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

fn renamed(w: &[u8], lo: usize, size: usize) -> Result<Vec<u8>, String> {
    let ok = phisharp::t3::orbit_key(w);
    let k = ok.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    need(lo + k <= size, "région de renommage hors alphabet")?;
    Ok(ok.iter().map(|&c| (lo + c) as u8).collect())
}

fn permuted(w: &[u8], size: usize) -> Vec<u8> {
    w.iter().map(|&v| (size - 1 - v as usize) as u8).collect()
}

struct Item {
    name: &'static str,
    bytes: Vec<u8>,
    size: usize,
    want: Verdict,
    sep: Option<u8>,
    kind: u8,
}

fn item(name: &'static str, bytes: &[u8], size: usize, want: Verdict, sep: Option<u8>, kind: u8) -> Item {
    Item { name, bytes: bytes.to_vec(), size, want, sep, kind }
}

fn corpus() -> Vec<Item> {
    vec![
        item("TEXT1", b"abab cdcd", 256, Verdict::JeLis, Some(32), 0),
        item("TEXT2", b"ababba cdccdcd", 256, Verdict::JeLis, Some(32), 1),
        item("TEXT3", b"kkkk-llll", 256, Verdict::JeLis, Some(45), 0),
        item("MIX", b"ababba xyxyxy", 256, Verdict::Autre, None, 2),
        item("SAMEW", b"abab abab", 256, Verdict::Autre, None, 2),
        item("SHAREV", b"abab baba", 256, Verdict::Autre, None, 2),
        item("REP", b"ABABABAB", 256, Verdict::Autre, None, 2),
        item("COR", b"JKJKJKJKJJJKJKJK", 256, Verdict::Autre, None, 2),
        item("CONST", b"AAAAAAAA", 256, Verdict::Autre, None, 2),
        item("UNK", b"abab cdcd efgh", 256, Verdict::Bruit, None, 2),
        item("HALF", b"abab efgh", 256, Verdict::Bruit, None, 2),
        item("EMPTY", b"", 256, Verdict::Bruit, None, 2),
        item("ONE", b"A", 256, Verdict::Bruit, None, 2),
        item("TRAIL", b"abab cdcd ", 256, Verdict::Bruit, None, 2),
        item("DOUBLE", b"abab  cdcd", 256, Verdict::Bruit, None, 2),
        item("ABAA2", &[0, 1, 0, 0], 2, Verdict::Bruit, None, 2),
        item("MIN3", &[0, 0, 0, 0, 2, 1, 1, 1, 1], 3, Verdict::JeLis, Some(2), 0),
    ]
}

fn check_corpus(items: &[Item]) -> Result<String, String> {
    let mut lines: Vec<String> = Vec::new();
    for it in items {
        let alpha = Alphabet::new(it.size)?;
        let d = classify(&it.bytes, alpha)?;
        need(d.verdict == it.want,
            &format!("{}: verdict {} attendu {}", it.name, verdict_name(d.verdict), verdict_name(it.want)))?;
        let note = verify(&it.bytes, alpha, &d)?;
        check_trace(&it.bytes, &d.walk)?;
        match it.want {
            Verdict::JeLis => {
                let c = d.cert.as_ref().ok_or("JeLis sans certificat")?;
                need(c.parts.len() >= 2, "certificat à moins de 2 segments")?;
                need(c.parts.iter().all(|p| !p.is_empty()), "segment vide")?;
                need(split_words(&it.bytes, c.sep) == c.parts, "split indépendant divergent")?;
                need(join(&c.parts, c.sep) == it.bytes, "reconstruction != percept")?;
                if let Some(s) = it.sep {
                    need(c.sep == s, &format!("sep abduit {} attendu {s}", c.sep))?;
                }
                need(!c.links.is_empty(), "certificat sans lien")?;
                for (k, p) in c.parts.iter().enumerate() {
                    need(best_fast(p, alpha)?.explained(), &format!("segment {k} non expliqué (best_fast indépendant)"))?;
                    trace_facts(&c.traces[k], p)?;
                    let w = simulate_walk(p)?;
                    need(w.trace == c.traces[k] && w.window == c.windows[k], "trace de segment divergente")?;
                }
                for l in &c.links {
                    need(lexical_overlap(&c.parts[l.i], &c.parts[l.j]) == 0, "lien avec recouvrement lexical")?;
                    need(nonlexical_paraphrase_link(&c.parts[l.i], &c.parts[l.j], alpha)? == l.paraphrase, "t3 paraphrase en désaccord")?;
                    need(nonlexical_concept_link(&c.parts[l.i], &c.parts[l.j], alpha)? == l.concept, "t3 concept en désaccord")?;
                    if it.kind == 0 {
                        need(l.paraphrase && !l.concept, "lien attendu paraphrase seule")?;
                    }
                    if it.kind == 1 {
                        need(l.concept && !l.paraphrase, "lien attendu concept seul")?;
                    }
                }
                lines.push(format!("{}=JeLis sep={} parts={} liens={} ({note})",
                    it.name, c.sep, c.parts.len(), c.links.len()));
            }
            Verdict::Autre => {
                need(d.cert.is_none(), "Autre avec certificat")?;
                need(d.whole_explained || d.articulated, "Autre sans aucune structure")?;
                lines.push(format!("{}=Autre expl={} art={} ({note})", it.name, d.whole_explained as u8, d.articulated as u8));
            }
            Verdict::Bruit => {
                need(d.cert.is_none(), "Bruit avec certificat")?;
                need(!d.whole_explained && !d.articulated, "Bruit avec structure")?;
                lines.push(format!("{}=Bruit ({note})", it.name));
            }
        }
    }
    Ok(lines.join("\n      "))
}

fn check_fidelity() -> Result<String, String> {
    let mut total = 0usize;
    let mut enumed = 0usize;
    let mut skipped = 0usize;
    for (a, nmax) in [(2usize, 7usize), (3usize, 4usize)] {
        for n in 0..=nmax {
            for w in all_words(a, n) {
                total += 1;
                let sim = simulate_walk(&w)?;
                let real = lts_walk(&w)?;
                need(sim.trace == real.trace && sim.window == real.window,
                    &format!("simulate != LTS sur {:?}", w))?;
                check_trace(&w, &sim)?;
                let r = residue_of(&w)?;
                need(sim.window.0 == 0 && r == w[..sim.window.1].to_vec(),
                    &format!("fenêtre != résidu T1 sur {:?}", w))?;
                match bounded_traces(&w, TRACE_CAP)? {
                    Some(set) => {
                        enumed += 1;
                        need(set.contains(&sim.trace), "marche absente des traces énumérées")?;
                        for tr in set.iter() {
                            trace_facts(tr, &w)?;
                            let s = trace_sig(tr, w.len())?;
                            need(s.emission == sim.window, "unicité d'émission violée")?;
                        }
                    }
                    None => {
                        skipped += 1;
                    }
                }
            }
        }
    }
    need(total == 376, &format!("total={total} attendu 376"))?;
    need(enumed == 300, &format!("énumérés={enumed} attendu 300"))?;
    need(skipped == 76, &format!("sautés={skipped} attendu 76"))?;
    Ok(format!(
        "{total} mots : simulate==LTS réel partout, fenêtre==résidu T1 (residue_of), {enumed} énumérés (membre + faits + unicité d'émission sur TOUTES les traces), {skipped} au-delà du cap {TRACE_CAP} (marche réelle vérifiée seule)"
    ))
}

fn check_trace_counts() -> Result<String, String> {
    let mut parts: Vec<String> = Vec::new();
    for (n, want) in [(4usize, 4usize), (6, 16), (8, 64), (10, 256)] {
        let w = power(&[0], n);
        let set = bounded_traces(&w, 100_000)?.ok_or("comptage a^n au-delà du cap large")?;
        need(set.len() == want, &format!("a^{n}: {} traces attendu {want}", set.len()))?;
        parts.push(format!("a^{n}={}", set.len()));
    }
    let irr: Vec<u8> = (0..8u8).collect();
    let set = bounded_traces(&irr, 100_000)?.ok_or("comptage irr8 au-delà du cap large")?;
    need(set.len() == 5040, &format!("irr8: {} traces attendu 5040", set.len()))?;
    need(bounded_traces(&irr, TRACE_CAP)?.is_none(), "irr8 devrait dépasser le cap opérationnel")?;
    crosscheck_lts(&irr)?;
    let a10 = power(&[0], 10);
    let s10 = simulate_walk(&a10)?;
    let r10 = lts_walk(&a10)?;
    need(s10.trace == r10.trace && s10.window == r10.window, "a^10 simulate != LTS")?;
    let si = simulate_walk(&irr)?;
    let ri = lts_walk(&irr)?;
    need(si.trace == ri.trace && si.window == ri.window, "irr8 simulate != LTS")?;
    let n10 = ascent(&a10).size();
    let n8 = ascent(&irr).size();
    Ok(format!(
        "{} (2^(n-2)) ; irr8=5040 (7!) > cap {TRACE_CAP} → None, mais crosscheck LTS réel OK ; frontière mesurée : ascent a^10={n10} états, irr8={n8} états (cap LTS={ASCENT_CAP})",
        parts.join(", ")
    ))
}

fn check_impossible() -> Result<String, String> {
    let alpha = Alphabet::new(2)?;
    let mut total = 0usize;
    let mut jelis = 0usize;
    let mut autre = 0usize;
    let mut bruit = 0usize;
    for n in 0..=8usize {
        for w in all_words(2, n) {
            total += 1;
            let d = classify(&w, alpha)?;
            verify(&w, alpha, &d)?;
            match d.verdict {
                Verdict::JeLis => jelis += 1,
                Verdict::Autre => autre += 1,
                Verdict::Bruit => bruit += 1,
            }
        }
    }
    need(total == 511, &format!("total={total} attendu 511"))?;
    need(jelis == 0, &format!("JeLis sous A=2 : {jelis} (impossibilité structurelle violée)"))?;
    Ok(format!(
        "{total} mots exhaustifs n<=8 : JeLis={jelis}, Autre={autre}, Bruit={bruit} — LEMME : sep∈{{0,1}} ⇒ tous les segments portent l'unique symbole non-sep ⇒ recouvrement lexical ≥1 ⇒ aucun lien non lexical possible ; vérifié indépendant sur chaque mot"
    ))
}

fn check_minimal() -> Result<String, String> {
    let a3 = Alphabet::new(3)?;
    let w: Vec<u8> = vec![0, 0, 0, 0, 2, 1, 1, 1, 1];
    let d = classify(&w, a3)?;
    need(d.verdict == Verdict::JeLis, "témoin minimal A=3 non lu")?;
    verify(&w, a3, &d)?;
    let a2 = Alphabet::new(2)?;
    let collapsed: Vec<u8> = vec![0, 0, 0, 0, 1, 1, 1, 1, 1];
    let dc = classify(&collapsed, a2)?;
    need(dc.verdict != Verdict::JeLis, "effondrement non injectif encore lu")?;
    verify(&collapsed, a2, &dc)?;
    Ok(format!(
        "A=3 suffit (MIN3, sep=2 abduit) ; effondrement non injectif 2→1 vers A=2 : {} — la lecture dépend de la richesse du codage, pas d'un oracle",
        verdict_name(dc.verdict)
    ))
}

fn check_prefixes() -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let full = b"abab cdcd";
    let mut seq: Vec<Verdict> = Vec::new();
    for n in 0..=full.len() {
        let x = &full[..n];
        let d = classify(x, alpha)?;
        verify(x, alpha, &d)?;
        seq.push(d.verdict);
    }
    need(seq[0] == Verdict::Bruit, "préfixe vide non Bruit")?;
    need(seq[8] == Verdict::JeLis, "préfixe n=8 'abab cdc' devrait être JeLis (conjecture légitime)")?;
    need(seq[9] == Verdict::JeLis, "percept complet non JeLis")?;
    let mut changes = 0usize;
    for k in 1..seq.len() {
        if seq[k] != seq[k - 1] {
            changes += 1;
        }
    }
    need(changes >= 2, "aucune révision le long de la continuité")?;
    let names: Vec<&str> = seq.iter().map(|&v| verdict_name(v)).collect();
    Ok(format!(
        "{} — {changes} révisions ; JeLis apparaît dès n=8 ('abab cdc' est lui-même lisible) : conjecture sur perception partielle, pas une erreur ; chaque préfixe vérifié indépendant",
        names.join(" → ")
    ))
}

fn check_flip() -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let cases: Vec<(&[u8], Verdict)> = vec![
        (b"abab cdcd", Verdict::JeLis),
        (b"abab cdcd!", Verdict::Autre),
        (b"abab cdcd! efef", Verdict::JeLis),
    ];
    let mut names: Vec<String> = Vec::new();
    for (x, want) in &cases {
        let d = classify(x, alpha)?;
        need(d.verdict == *want, &format!("flip {}: {} attendu {}", show(x), verdict_name(d.verdict), verdict_name(*want)))?;
        verify(x, alpha, &d)?;
        names.push(format!("{}={}", show(x), verdict_name(d.verdict)));
    }
    Ok(format!("{} — la lecture APPARAÎT, DISPARAÎT, RÉAPPARAÎT avec la continuité (révision CGI, aucune monotonie supposée)", names.join(" ; ")))
}

fn check_anti_story(rng: &mut Rng) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut jelis = 0usize;
    let mut autre = 0usize;
    let mut bruit = 0usize;
    for _ in 0..32usize {
        let mut x: Vec<u8> = (0..64).map(|_| (1 + rng.next_u64() % 255) as u8).collect();
        let mut pos: BTreeSet<usize> = BTreeSet::new();
        while pos.len() < 6 {
            let p = 4 + (rng.next_u64() % 56) as usize;
            pos.insert(p);
        }
        for &p in pos.iter() {
            x[p] = 0;
        }
        let d = classify(&x, alpha)?;
        verify(&x, alpha, &d)?;
        match d.verdict {
            Verdict::JeLis => jelis += 1,
            Verdict::Autre => autre += 1,
            Verdict::Bruit => bruit += 1,
        }
    }
    need(jelis == 0, &format!("anti-récit : {jelis} lectures sur du bruit à séparateurs réels"))?;
    Ok(format!(
        "32 bruits n=64 avec 6 séparateurs zéro injectés : JeLis={jelis}, Autre={autre}, Bruit={bruit} — l'APPARENCE de texte ne suffit pas ; verify indépendant sur chacun"
    ))
}

fn check_noise(rng: &mut Rng) -> Result<String, String> {
    let mut lines: Vec<String> = Vec::new();
    for (size, n, count, seed) in [(256usize, 64usize, 64usize, 0x5EED_1234u64), (2, 64, 64, 0xABCD_9876)] {
        let alpha = Alphabet::new(size)?;
        let mut local = Rng(seed);
        let _ = rng;
        let mut jelis = 0usize;
        let mut autre = 0usize;
        let mut bruit = 0usize;
        let mut expl = 0usize;
        for _ in 0..count {
            let x: Vec<u8> = (0..n).map(|_| (local.next_u64() % size as u64) as u8).collect();
            let d = classify(&x, alpha)?;
            verify(&x, alpha, &d)?;
            if d.whole_explained {
                expl += 1;
            }
            match d.verdict {
                Verdict::JeLis => jelis += 1,
                Verdict::Autre => autre += 1,
                Verdict::Bruit => bruit += 1,
            }
        }
        need(jelis == 0, &format!("A={size}: {jelis} lectures sur bruit pur"))?;
        need(expl == 0, &format!("A={size}: {expl} wholes expliqués (T2 avait 0 sur le même flux)"))?;
        lines.push(format!("A={size}: JeLis={jelis}, Autre={autre}, Bruit={bruit}, expl_whole={expl}"));
    }
    Ok(format!("{} — sonnerie seule : aucun récit, verify indépendant sur les 128 mots", lines.join(" ; ")))
}

fn make_text(rng: &mut Rng) -> (Vec<u8>, u8) {
    let p = 1 + (rng.next_u64() % 3) as usize;
    let k = 2 + (rng.next_u64() % 3) as usize;
    let mut pool: Vec<u8> = (1..=255u8).collect();
    for i in (1..pool.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        pool.swap(i, j);
    }
    let sep = pool.pop().expect("pool non vide");
    let mut words: Vec<Vec<u8>> = Vec::new();
    for w in 0..k {
        let pp = if w < 2 { p } else { 1 + (rng.next_u64() % 3) as usize };
        let r = 2 + (rng.next_u64() % 3) as usize;
        let mut syms: Vec<u8> = Vec::with_capacity(pp);
        for _ in 0..pp {
            syms.push(pool.pop().expect("pool assez grand"));
        }
        let word: Vec<u8> = (0..pp * r).map(|i| syms[i % pp]).collect();
        words.push(word);
    }
    (join(&words, sep), sep)
}

fn check_generated(rng: &mut Rng) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut ok = 0usize;
    let mut sep_ok = 0usize;
    let mut para_ok = 0usize;
    for _ in 0..48usize {
        let (x, sep) = make_text(rng);
        let d = classify(&x, alpha)?;
        need(d.verdict == Verdict::JeLis, &format!("texte engendré non lu : {}", show(&x)))?;
        verify(&x, alpha, &d)?;
        let c = d.cert.as_ref().ok_or("texte engendré sans certificat")?;
        if c.sep == sep {
            sep_ok += 1;
        }
        if c.links.iter().any(|l| l.paraphrase) {
            para_ok += 1;
        }
        ok += 1;
    }
    need(ok == 48, "famille engendrée incomplète")?;
    need(sep_ok == 48, &format!("sep abduit==injecté {sep_ok}/48 (un sep contenu donnerait fragment court non expliqué ou part vide)"))?;
    need(para_ok == 48, &format!("lien paraphrase {para_ok}/48 (mots 0,1 : puissances pures de même p, symboles frais disjoints)"))?;
    Ok(format!(
        "48/48 JeLis, sep abduit==injecté 48/48, lien paraphrase réel 48/48 — famille positive prouvable par construction, verify indépendant sur chacun"
    ))
}

fn check_long(rng: &mut Rng) -> Result<String, String> {
    let a2 = Alphabet::new(2)?;
    let mut lines: Vec<String> = Vec::new();
    let ab = power(&[0, 1], 128);
    let d = classify(&ab, a2)?;
    need(d.verdict == Verdict::Autre && d.whole_explained, "(ab)^128 attendu Autre expliqué")?;
    let mut want2: BTreeSet<usize> = BTreeSet::new();
    want2.insert(2);
    need(d.sig.periods == want2 && d.sig.emission == (0, 2), "(ab)^128 : périodes/émission attendues {2}/(0,2)")?;
    verify(&ab, a2, &d)?;
    lines.push(format!("(ab)^128 n=256 : Autre, périodes={:?}, émission={:?}, probes={}", d.sig.periods, d.sig.emission, d.sig.probes));
    let aa = power(&[0], 200);
    let d = classify(&aa, a2)?;
    let mut want1: BTreeSet<usize> = BTreeSet::new();
    want1.insert(1);
    need(d.verdict == Verdict::Autre && d.sig.periods == want1 && d.sig.emission == (0, 1), "a^200 attendu Autre période 1")?;
    verify(&aa, a2, &d)?;
    lines.push(format!("a^200 : Autre, périodes={:?}, émission={:?}", d.sig.periods, d.sig.emission));
    let mut local = Rng(0x1234_5678);
    let _ = rng;
    let xn: Vec<u8> = (0..256).map(|_| (local.next_u64() % 2) as u8).collect();
    let d = classify(&xn, a2)?;
    need(d.verdict == Verdict::Bruit && !d.whole_explained, "bruit n=256 attendu Bruit non expliqué")?;
    verify(&xn, a2, &d)?;
    lines.push(format!("bruit n=256 : Bruit, mp={}, émission={:?}", minimal_period(&xn), d.sig.emission));
    let mut xc = ab.clone();
    xc[100] ^= 1;
    let d = classify(&xc, a2)?;
    let mp = minimal_period(&xc);
    need(d.verdict == Verdict::Autre && d.whole_explained, "corrompu attendu Autre expliqué (MDL patché)")?;
    need(!d.sig.periods.contains(&2), "corrompu : la période pure 2 ne doit PAS être certifiée par la trace")?;
    need(d.sig.emission == (0, mp), "corrompu : émission != période minimale T1")?;
    verify(&xc, a2, &d)?;
    lines.push(format!(
        "corrompu flip@100 : Autre expliqué SANS période 2 certifiée (mp={mp}, émission={:?}) — périodes de trace (T1 pur) ≠ explication MDL (T2 patchée), les deux vérifiées séparément",
        d.sig.emission
    ));
    Ok(lines.join("\n      "))
}

fn check_invariance(items: &[Item]) -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let mut n_ok = 0usize;
    let mut certs = 0usize;
    for it in items {
        if it.size != 256 || it.bytes.is_empty() {
            continue;
        }
        let d0 = classify(&it.bytes, alpha)?;
        let y = renamed(&it.bytes, 128, 256)?;
        let z = permuted(&it.bytes, 256);
        let dy = classify(&y, alpha)?;
        let dz = classify(&z, alpha)?;
        verify(&y, alpha, &dy)?;
        verify(&z, alpha, &dz)?;
        need(dy.verdict == d0.verdict && dz.verdict == d0.verdict,
            &format!("{}: verdict non invariant", it.name))?;
        if let Some(c0) = &d0.cert {
            let cy = dy.cert.as_ref().ok_or("certificat perdu par renommage")?;
            let cz = dz.cert.as_ref().ok_or("certificat perdu par permutation")?;
            need(lexical_overlap(&it.bytes, &y) == 0, "renommage non disjoint")?;
            let s0 = op_signature(&it.bytes, c0, alpha)?;
            let sy = op_signature(&y, cy, alpha)?;
            let sz = op_signature(&z, cz, alpha)?;
            need(s0 == sy && s0 == sz, &format!("{}: op_sig non invariant", it.name))?;
            certs += 1;
        }
        n_ok += 1;
    }
    let t1 = b"abab cdcd".to_vec();
    let t2 = b"ababba cdccdcd".to_vec();
    let d1 = classify(&t1, alpha)?;
    let d2 = classify(&t2, alpha)?;
    let c1 = d1.cert.as_ref().ok_or("TEXT1 sans certificat")?;
    let c2 = d2.cert.as_ref().ok_or("TEXT2 sans certificat")?;
    let s1 = op_signature(&t1, c1, alpha)?;
    let s2 = op_signature(&t2, c2, alpha)?;
    need(s1 != s2, "TEXT1/TEXT2 : opérations devraient être distinctes")?;
    let yr = renamed(&t1, 128, 256)?;
    let dyr = classify(&yr, alpha)?;
    let cyr = dyr.cert.as_ref().ok_or("TEXT1 renommé sans certificat")?;
    let syr = op_signature(&yr, cyr, alpha)?;
    need(s1 == syr && lexical_overlap(&t1, &yr) == 0,
        "même opération sur matériau neuf non reconnue")?;
    Ok(format!(
        "{n_ok} percepts (dont {certs} certificats) : verdicts + op_sig invariants par renommage injectif disjoint et permutation ; TEXT1≠TEXT2 en op_sig ; TEXT1==TEXT1-renommé avec recouvrement lexical 0 — l'OPÉRATION de lecture est reconnue sur matériau neuf, sans mots communs"
    ))
}

fn check_domain() -> Result<String, String> {
    let a2 = Alphabet::new(2)?;
    let a256 = Alphabet::new(256)?;
    need(classify(b"abab", a2).is_err(), "classify doit rejeter ASCII sous A=2")?;
    let d = classify(b"abab", a256)?;
    need(verify(b"abab", a2, &d).is_err(), "verify doit rejeter le mauvais alphabet")?;
    let de = classify(b"", a2)?;
    need(de.verdict == Verdict::Bruit, "vide sous A=2 attendu Bruit")?;
    verify(b"", a2, &de)?;
    need(Alphabet::new(0).is_err(), "alphabet vide rejeté")?;
    Ok("domaine validé à l'entrée de classify ET verify ; vide traité sans panique ; aucun octet hors alphabet ne franchit la frontière".to_string())
}

fn main() -> ExitCode {
    let items = corpus();
    let mut rng = Rng(0x00C0_FFEE);
    let mut rng_gen = Rng(0x5EED_9876);
    let mut rng_long = Rng(0);
    let mut t = Tally::new();
    t.record("fidélité exhaustive A=2 n<=7 / A=3 n<=4 (simulate==LTS réel)", check_fidelity());
    t.record("comptages de traces + frontière ascent mesurée", check_trace_counts());
    t.record("corpus contrasté 17 verdicts + verify indépendant", check_corpus(&items));
    t.record("impossibilité structurelle JeLis sous A=2 (exhaustif n<=8)", check_impossible());
    t.record("témoin minimal A=3 + effondrement non injectif", check_minimal());
    t.record("conjecture : trajectoire de préfixes TEXT1", check_prefixes());
    t.record("révision par continuité (flip JeLis→Autre→JeLis)", check_flip());
    t.record("anti-récit : bruit + séparateurs réels injectés", check_anti_story(&mut rng));
    t.record("familles aléatoires (sonnerie seule, verify sur 128)", check_noise(&mut rng));
    t.record("texte engendré 48/48 (famille positive prouvable)", check_generated(&mut rng_gen));
    t.record("longs percepts n=256/200 + corrompu (trace≠MDL)", check_long(&mut rng_long));
    t.record("invariance renommage/permutation + op_sig (opération sur matériau neuf)", check_invariance(&items));
    t.record("domaine de symboles (régression)", check_domain());
    println!("---");
    println!("checks={}, échecs={}", t.done, t.failed.len());
    if t.failed.is_empty() {
        println!("VERDICT T4: GO");
        ExitCode::SUCCESS
    } else {
        println!("VERDICT T4: NO-GO");
        for f in &t.failed {
            println!("  - {f}");
        }
        ExitCode::FAILURE
    }
}