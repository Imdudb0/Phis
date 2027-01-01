//! T2 : anti-tautologie.
use crate::abduce::{self, Hypothesis};
use crate::code::{self, Symbols};
use crate::nn::{Policy, Rng};
use crate::percept::Perception;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Irreducible,
    Fragile,
    Explained,
}

pub struct Verdict {
    pub status: Status,
    pub chain: Vec<Hypothesis>, // T (vide si irréductible)
    pub residue: Vec<usize>,    // I (tout x si irréductible)
}

/// Chaîne et bits économisés.
type Found = Option<(Vec<Hypothesis>, i64)>;

struct Search<'a> {
    policy: &'a Policy,
    p: &'a Perception,
    width: usize,
    memo: HashMap<(Vec<usize>, i64), Found>,
}

impl Search<'_> {
    /// Première chaîne (ordre du réseau, la plus profonde d'abord) qui économise
    /// plus de `need` bits. `None` : aucune chaîne vérifiée n'y arrive.
    fn solve(&mut self, view: &[usize], need: i64) -> Found {
        // Borne : même en ne gardant qu'un symbole, ce serait insuffisant.
        if (self.width * view.len().saturating_sub(1)) as i64 <= need {
            return None;
        }
        // Motif par égalité seule : même motif, mêmes causes.
        let p = self.p;
        let pattern: Vec<usize> = (0..view.len())
            .map(|k| (0..k).find(|&j| p.same(view[j], view[k])).unwrap_or(k))
            .collect();
        let key = (pattern, need);
        if let Some(found) = self.memo.get(&key) {
            return found.clone();
        }
        let mut found: Found = None;
        for h in abduce::ranked(self.policy, p, view) {
            if !abduce::simulate(p, view, h) {
                continue;
            }
            let child = abduce::invariant(view, h);
            let removed = self.width * (view.len() - child.len());
            let gain = removed as i64 - code::step_len(h) as i64;
            // La suite doit se payer (> 0) et combler ce que ce pas ne paie pas.
            if let Some((tail, more)) = self.solve(&child, (need - gain).max(0)) {
                found = Some(([vec![h], tail].concat(), gain + more));
                break;
            }
            if gain > need {
                found = Some((vec![h], gain));
                break;
            }
        }
        self.memo.insert(key, found.clone());
        found
    }
}

pub fn judge(policy: &Policy, p: &Perception) -> Verdict {
    let all: Vec<usize> = (0..p.len()).collect();
    let k = code::alphabet(p).len();
    let solve = |symbols| {
        let width = code::width(symbols, k);
        Search { policy, p, width, memo: HashMap::new() }.solve(&all, 0)
    };
    let (status, chain) = if let Some((chain, _)) = solve(Symbols::Own) {
        (Status::Explained, chain)
    } else if let Some((chain, _)) = solve(Symbols::Octet) {
        (Status::Fragile, chain)
    } else {
        (Status::Irreducible, Vec::new())
    };
    let residue = chain.iter().fold(all.clone(), |v, &h| abduce::invariant(&v, h));
    Verdict { status, chain, residue }
}

fn emit(p: &Perception, s: Symbols, chain: &[Hypothesis], residue: &[usize]) -> Vec<bool> {
    let dict = p.express(&code::alphabet(p));
    code::encode(s, &dict, chain, &p.express(residue))
}

fn copy(p: &Perception, s: Symbols) -> Vec<bool> {
    emit(p, s, &[], &(0..p.len()).collect::<Vec<_>>())
}

fn saved(p: &Perception, s: Symbols, chain: &[Hypothesis], residue: &[usize]) -> i64 {
    copy(p, s).len() as i64 - emit(p, s, chain, residue).len() as i64
}

/// Oracle sans réseau, sans mémo, sans élagage : toutes les chaînes vérifiées.
fn oracle(p: &Perception, s: Symbols, view: &[usize], chain: &mut Vec<Hypothesis>) -> bool {
    abduce::hypotheses(p, view).into_iter().any(|h| {
        if !abduce::simulate(p, view, h) {
            return false;
        }
        let child = abduce::invariant(view, h);
        chain.push(h);
        let shorter = saved(p, s, chain, &child) > 0 || oracle(p, s, &child, chain);
        chain.pop();
        shorter
    })
}

/// Percepts sans structure imposée, de longueur min..=64.
fn noise(rng: &mut Rng, count: usize, alphabet: usize, min: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|_| {
            let len = min + rng.below(65 - min);
            (0..len).map(|_| rng.below(alphabet) as u8).collect()
        })
        .collect()
}

/// Non-hypercompression : sur la source du codage, P(gain ≥ s) ≤ 2^(1−s).
fn bounded(policy: &Policy, corpus: &[Vec<u8>], symbols: Symbols, max: i32) -> bool {
    let gains: Vec<i64> = corpus
        .iter()
        .map(|x| {
            let p = Perception::whole(x);
            let v = judge(policy, &p);
            saved(&p, symbols, &v.chain, &v.residue)
        })
        .collect();
    (1..=max).all(|s| {
        let hits = gains.iter().filter(|&&g| g >= i64::from(s)).count();
        hits as f64 <= gains.len() as f64 * 2f64.powi(1 - s)
    })
}

#[derive(Default)]
struct Tally {
    n: usize,
    claimed: usize,         // T1 rend une chaîne
    disguised_octet: usize, // dont |T|+|I| ≥ |x| en octets
    disguised_own: usize,   // idem dans l'alphabet du percept
    t_bits: usize,          // Σ|T| des chaînes T1
    removed: usize,         // Σ(|x|−|I|) des chaînes T1, en bits
    explained: usize,
    fragile: usize,
    code: usize,            // Σ(|T|+|I|) après verdict
    copy: usize,            // Σ|x|
}

fn measure(policy: &Policy, corpus: &[Vec<u8>]) -> Tally {
    let mut t = Tally::default();
    for x in corpus {
        let p = Perception::whole(x);
        let t1 = abduce::explain(policy, &p);
        let v = judge(policy, &p);
        t.n += 1;
        if !t1.chain.is_empty() {
            let disguised = |s| usize::from(saved(&p, s, &t1.chain, &t1.residue) <= 0);
            t.claimed += 1;
            t.disguised_octet += disguised(Symbols::Octet);
            t.disguised_own += disguised(Symbols::Own);
            t.t_bits += t1.chain.iter().map(|&h| code::step_len(h)).sum::<usize>();
            t.removed += 8 * (p.len() - t1.residue.len());
        }
        t.explained += usize::from(v.status == Status::Explained);
        t.fragile += usize::from(v.status == Status::Fragile);
        t.code += emit(&p, Symbols::Octet, &v.chain, &v.residue).len();
        t.copy += copy(&p, Symbols::Octet).len();
    }
    t
}

fn show(policy: &Policy, p: &Perception) {
    let v = judge(policy, p);
    let text = |at: &[usize]| String::from_utf8_lossy(&p.express(at)).into_owned();
    let seen = text(&(0..p.len()).collect::<Vec<_>>());
    let (label, out) = match v.status {
        Status::Irreducible => ("irréductible", String::from("∅")),
        Status::Fragile => ("fragile", text(&v.residue)),
        Status::Explained => ("expliqué", text(&v.residue)),
    };
    println!(
        "  {seen:<31} {} {label:<12} -> {out:<16} {:>3}/{:<3} bits",
        if p.complete { "conclusion" } else { "conjecture" },
        emit(p, Symbols::Octet, &v.chain, &v.residue).len(),
        copy(p, Symbols::Octet).len(),
    );
}

pub fn run(policy: &Policy, untrained: &Policy, words: &[Vec<u8>]) -> bool {
    let mut go = true;
    let mut check = |name: &str, ok: bool| {
        println!("  [{}] {name}", if ok { "OK" } else { "KO" });
        go &= ok;
    };
    let mut rng = Rng::new(72);
    let synthetic: Vec<Vec<u8>> = (0..1000).map(|_| abduce::imagine(&mut rng)).collect();
    let binary = noise(&mut rng, 2000, 2, 8);
    let quaternary = noise(&mut rng, 2000, 4, 8);
    let octets = noise(&mut rng, 20_000, 256, 1);
    let trap: &[u8] = b"abcdefghijklmnopab";
    let chained: &[u8] = b"abcdefghijklmnonmlkjihgfedcbaab";
    let repeated: &[u8] = b"abababababababab";
    println!("\nT2 : anti-tautologie");

    let exact = words.iter().chain(&synthetic).chain(&binary).chain(&quaternary).all(|x| {
        let p = Perception::whole(x);
        let (v, t1) = (judge(policy, &p), abduce::explain(policy, &p));
        [Symbols::Octet, Symbols::Own].into_iter().all(|s| {
            [(&v.chain, &v.residue), (&t1.chain, &t1.residue)]
                .into_iter()
                .all(|(c, i)| code::decode(s, &emit(&p, s, c, i), p.len()).as_ref() == Some(x))
        })
    });
    check("code réel : décodage de (T, I) == x", exact);

    let prefix_free = (1..=6).all(|n| {
        let mut codes: Vec<Vec<bool>> = words
            .iter()
            .filter(|w| w.len() == n)
            .map(|w| {
                let p = Perception::whole(w);
                let v = judge(policy, &p);
                emit(&p, Symbols::Octet, &v.chain, &v.residue)
            })
            .collect();
        codes.sort();
        codes.windows(2).all(|c| !c[1].starts_with(&c[0]))
    });
    check("code préfixe à n fixé", prefix_free);

    let small = synthetic.iter().filter(|x| x.len() <= 12).map(Vec::as_slice);
    let cases = words.iter().map(Vec::as_slice).chain(small).chain([trap, chained, repeated]);
    let agrees = cases.into_iter().all(|x| {
        let p = Perception::whole(x);
        let all: Vec<usize> = (0..p.len()).collect();
        let status = judge(policy, &p).status;
        (status != Status::Irreducible) == oracle(&p, Symbols::Octet, &all, &mut Vec::new())
            && (status == Status::Explained) == oracle(&p, Symbols::Own, &all, &mut Vec::new())
    });
    check("verdict == oracle exhaustif (deux codages)", agrees);

    let blind = synthetic.iter().chain(&binary).chain(&quaternary).all(|x| {
        let p = Perception::whole(x);
        judge(policy, &p).status == judge(untrained, &p).status
    });
    check("verdict indépendant du réseau", blind);

    let renamed = synthetic.iter().all(|x| {
        let a = judge(policy, &Perception::whole(x));
        let b = judge(policy, &Perception::whole(&crate::rename(x, &mut rng)));
        a.status == b.status && a.chain == b.chain
    });
    check("renommage : même verdict, même T", renamed);

    check("bruit 256 (octets) : borne 2^(1−s)", bounded(policy, &octets, Symbols::Octet, 12));
    check("bruit 2 (alphabet) : borne 2^(1−s)", bounded(policy, &binary, Symbols::Own, 10));
    check("bruit 4 (alphabet) : borne 2^(1−s)", bounded(policy, &quaternary, Symbols::Own, 10));

    let status = |x: &[u8]| judge(policy, &Perception::whole(x)).status;
    check(
        "abab fragile | (ab)×8 expliqué | abcd irréductible",
        status(b"abab") == Status::Fragile
            && status(repeated) == Status::Explained
            && status(b"abcd") == Status::Irreducible,
    );
    check(
        "piège : T1 « explique », T2 déclare irréductible",
        !abduce::explain(policy, &Perception::whole(trap)).chain.is_empty()
            && status(trap) == Status::Irreducible,
    );
    check("pas non rentable compensé : expliqué", status(chained) == Status::Explained);

    println!("Mesures (mémorisation déguisée de T)");
    let corpora = [
        ("ontologie", &synthetic),
        ("bruit-2", &binary),
        ("bruit-4", &quaternary),
        ("bruit-256", &octets),
    ];
    for (name, corpus) in corpora {
        let t = measure(policy, corpus);
        let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
        println!("  {name} : {} percepts, T1 « explique » {}", t.n, t.claimed);
        println!(
            "    déguisée {:.1} % (octets) {:.1} % (alphabet) | |T|/(|x|−|I|) {:.2}",
            pct(t.disguised_octet, t.claimed),
            pct(t.disguised_own, t.claimed),
            t.t_bits as f64 / t.removed.max(1) as f64,
        );
        println!(
            "    T2 expliqué {:.1} % fragile {:.1} % | (|T|+|I|)/|x| {:.3}",
            pct(t.explained, t.n),
            pct(t.fragile, t.n),
            t.code as f64 / t.copy.max(1) as f64,
        );
    }

    println!("Sorties T2 (|T|+|I| / |x|, code octet)");
    for x in [b"abab".as_slice(), b"abba", b"aaaa", b"aabbcc", b"abcd", repeated, trap, chained] {
        show(policy, &Perception::whole(x));
    }
    println!("Perception incrémentale");
    let mut p = Perception::default();
    for &b in b"abcabc" {
        p.perceive(b);
        show(policy, &p);
    }
    p.complete = true;
    show(policy, &p);
    go
}