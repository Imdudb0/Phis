//! T1 : quotient par renommage via ε-bisimulation des traces.
mod abduce;
mod bisim;
mod nn;
mod percept;
mod code;
mod t2;
mod multi;
mod t3;
mod memory;
mod ask;
mod t4;

use abduce::{Cause, explain, imagine, train};
use bisim::{Lts, bisimilar};
use nn::{Policy, Rng};
use percept::Perception;
use std::collections::BTreeMap;
use std::process::ExitCode;

const EPS: f32 = 1e-5;

/// Oracle du banc d'essai UNIQUEMENT : l'agent ne l'appelle jamais.
fn canon(s: &[u8]) -> Vec<u8> {
    let mut seen: Vec<u8> = Vec::new();
    s.iter()
        .map(|&b| {
            let found = seen.iter().position(|&c| c == b);
            found.unwrap_or_else(|| {
                seen.push(b);
                seen.len() - 1
            }) as u8
        })
        .collect()
}

/// Bijection aléatoire sur les 256 octets.
fn rename(s: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut table: Vec<u8> = (0..=255).collect();
    for i in 0..table.len() {
        let j = i + rng.below(table.len() - i);
        table.swap(i, j);
    }
    s.iter().map(|&b| table[usize::from(b)]).collect()
}

fn show(p: &Perception, c: &Cause) {
    let all: Vec<usize> = (0..p.len()).collect();
    let seen = String::from_utf8_lossy(&p.express(&all)).into_owned();
    let out = match c.output(p) {
        Some(r) => String::from_utf8_lossy(&r).into_owned(),
        None => String::from("∅"),
    };
    let status = if p.complete { "conclusion" } else { "conjecture" };
    println!("  {seen:<7} {status}  ->  {out:<4}  interne : {:?}", c.chain);
}

fn main() -> ExitCode {
    let untrained = Policy::new(7);
    let mut policy = untrained.clone();
    train(&mut policy, &mut Rng::new(1), 4000);

    let mut go = true;
    let mut check = |name: &str, ok: bool| {
        println!("  [{}] {name}", if ok { "OK" } else { "KO" });
        go &= ok;
    };
    let lts = |s: &str| Lts::of(&policy, s.as_bytes());

    println!("T1 : cas nommés");
    check("abab ~ cdcd", bisimilar(&lts("abab"), &lts("cdcd"), EPS));
    check("abab ≁ abba", !bisimilar(&lts("abab"), &lts("abba"), EPS));
    check("abab ≁ aaaa", !bisimilar(&lts("abab"), &lts("aaaa"), EPS));
    check("abba ≁ aaaa", !bisimilar(&lts("abba"), &lts("aaaa"), EPS));

    println!("T1 : quotient exhaustif (longueurs 1..=6, 4 symboles)");
    let mut layer: Vec<Vec<u8>> = vec![Vec::new()];
    let mut words = Vec::new();
    for _ in 0..6 {
        layer = layer
            .iter()
            .flat_map(|w| (0..4u8).map(move |c| [w.as_slice(), &[c]].concat()))
            .collect();
        words.extend_from_slice(&layer);
    }
    let mut rng = Rng::new(42);
    let mut reps: BTreeMap<Vec<u8>, Lts> = BTreeMap::new();
    let mut quotient = true;
    for w in &words {
        let key = canon(w);
        let other = Lts::of(&policy, &rename(w, &mut rng));
        let rep = reps.entry(key.clone()).or_insert_with(|| Lts::of(&policy, &key));
        quotient &= bisimilar(&other, rep, EPS);
    }
    check("renommage arbitraire => bisimilaire à sa classe", quotient);
    let classes: Vec<&Lts> = reps.values().collect();
    let mut separated = true;
    for (i, a) in classes.iter().enumerate() {
        for b in &classes[i + 1..] {
            separated &= !bisimilar(a, b, EPS);
        }
    }
    check("classes distinctes => séparées", separated);
    println!("  ({} chaînes, {} classes)", words.len(), classes.len());

    println!("T1 : chaînes synthétiques de l'ontologie");
    let (mut same, mut diff, mut tested) = (true, true, 0);
    while tested < 200 {
        let x = imagine(&mut rng);
        if x.len() > 18 {
            continue;
        }
        tested += 1;
        let base = Lts::of(&policy, &x);
        same &= bisimilar(&base, &Lts::of(&policy, &rename(&x, &mut rng)), EPS);
        let mut y = x.clone();
        let k = rng.below(y.len());
        y[k] = (y[k] + 1) % 5;
        if canon(&x) != canon(&y) {
            diff &= !bisimilar(&base, &Lts::of(&policy, &y), EPS);
        }
    }
    check("renommées => bisimilaires", same);
    check("mutées (motif différent) => séparées", diff);

    println!("T1 : contrôle du bisimulateur");
    let base = lts("abab");
    let mut noisy = base.clone();
    let k = noisy
        .obs
        .iter()
        .position(|o| !o.is_empty())
        .expect("abab contient au moins une tentative");
    noisy.obs[k][1] += 0.5 * EPS;
    check("bruit ε/2 toléré", bisimilar(&base, &noisy, EPS));
    noisy.obs[k][1] += 2.0 * EPS;
    check("bruit 2,5ε détecté", !bisimilar(&base, &noisy, EPS));

    println!("Diagnostic (hors T1) : l'apprentissage raccourcit-il la recherche ?");
    let mut rng = Rng::new(2027);
    let (mut before, mut after, mut n) = (0usize, 0usize, 0usize);
    for _ in 0..1000 {
        let p = Perception::whole(&imagine(&mut rng));
        let c = explain(&policy, &p);
        if !c.chain.is_empty() {
            before += explain(&untrained, &p).simulations;
            after += c.simulations;
            n += 1;
        }
    }
    let mean = |total: usize| total as f32 / n.max(1) as f32;
    println!(
        "  simulations/explication : non entraîné {:.2} | entraîné {:.2}",
        mean(before),
        mean(after)
    );

    println!("Sorties (seul le résidu est la sortie ; `interne` sert au test)");
    for s in ["abab", "cdcd", "abba", "aaaa", "aabbcc", "abcd"] {
        let p = Perception::whole(s.as_bytes());
        show(&p, &explain(&policy, &p));
    }
    println!("Perception incrémentale");
    let mut p = Perception::default();
    for &b in b"abcabc" {
        p.perceive(b);
        show(&p, &explain(&policy, &p));
    }
    p.complete = true;
    show(&p, &explain(&policy, &p));

    let ok2 = t2::run(&policy, &untrained, &words);
    println!("\nT2 : {}", if ok2 { "GO" } else { "NO-GO" });
    let ok25 = t3::structural(&policy, &untrained);
    println!("\nT2.5 : {}", if ok25 { "GO" } else { "NO-GO" });
    let okM = memory::run();
    println!("\nT2.8 : {}", if okM { "GO" } else { "NO-GO" });
    let ok3 = t3::language();
    println!("\nT3 : {}", if ok3 { "GO" } else { "NO-GO" });
    let ok4 = t4::run(&policy);
    println!("\nT4 : {}", if ok4 { "GO" } else { "NO-GO" });
    if go && ok2 && ok25 && okM && ok3 && ok4 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}