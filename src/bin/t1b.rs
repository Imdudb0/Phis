//! T1b : le résidu est-il une cause vérifiée ? Attendu NO-GO avant correctif.
use phisharp::residue::{generates, residue_of};
use std::process::ExitCode;

fn words(alphabet: usize, n: usize) -> Vec<Vec<u8>> {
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

fn show(w: &[u8]) -> String {
    w.iter()
        .map(|&b| if b.is_ascii_lowercase() { b as char } else { (b'a' + b) as char })
        .collect()
}

fn named(w: &[u8], expected: &[u8]) -> Result<String, String> {
    let r = residue_of(w)?;
    if r != expected {
        return Err(format!("résidu {} attendu {}", show(&r), show(expected)));
    }
    Ok(format!("{} → {}", show(w), show(&r)))
}

fn family(alphabet: usize, max_n: usize) -> Result<String, String> {
    let mut bad_gen: Vec<String> = Vec::new();
    let mut bad_idem: Vec<String> = Vec::new();
    let mut bad_unique: Vec<String> = Vec::new();
    let mut total = 0usize;
    for n in 0..=max_n {
        for w in words(alphabet, n) {
            total += 1;
            let r = match residue_of(&w) {
                Ok(r) => r,
                Err(e) => {
                    bad_unique.push(format!("{}: {e}", show(&w)));
                    continue;
                }
            };
            if !generates(&r, &w) {
                if bad_gen.len() < 6 {
                    bad_gen.push(format!("{} → {} (régénère {})", show(&w), show(&r), {
                        let p = r.len();
                        let mut g: Vec<u8> = Vec::with_capacity(w.len());
                        for i in 0..w.len() {
                            g.push(if p == 0 { 0 } else { r[i % p] });
                        }
                        show(&g)
                    }));
                } else {
                    bad_gen.push(String::new());
                }
            }
            let rr = residue_of(&r)?;
            if rr != r && bad_idem.len() < 6 {
                bad_idem.push(format!("{} → {} → {}", show(&w), show(&r), show(&rr)));
            }
        }
    }
    let mut report = format!("mots={total}, non-générateurs={}, non-idempotents={}, non-uniques={}",
        bad_gen.len(), bad_idem.len(), bad_unique.len());
    for c in bad_gen.iter().filter(|s| !s.is_empty()) {
        report.push_str(&format!("\n      contre-exemple: {c}"));
    }
    for c in &bad_idem {
        report.push_str(&format!("\n      idempotence: {c}"));
    }
    for c in &bad_unique {
        report.push_str(&format!("\n      unicité: {c}"));
    }
    if bad_gen.is_empty() && bad_idem.is_empty() && bad_unique.is_empty() {
        Ok(report)
    } else {
        Err(report)
    }
}

fn main() -> ExitCode {
    let mut failures = 0usize;
    let mut count = 0usize;
    let cases: Vec<(&[u8], &[u8])> = vec![
        (b"abab", b"ab"),
        (b"cdcd", b"cd"),
        (b"aaaa", b"a"),
        (b"abba", b"abb"),
        (b"ababab", b"ab"),
    ];
    for (w, expected) in cases {
        count += 1;
        match named(w, expected) {
            Ok(d) => println!("PASS  résidu nommė {} :: {d}", show(w)),
            Err(e) => {
                println!("FAIL  résidu nommé {} :: {e}", show(w));
                failures += 1;
            }
        }
    }
    for (a, n) in [(2usize, 6usize), (3usize, 4usize)] {
        count += 1;
        let name = format!("famille A={a} n<= {n}");
        match family(a, n) {
            Ok(d) => println!("PASS  {name} :: {d}"),
            Err(e) => {
                println!("FAIL  {name} :: {e}");
                failures += 1;
            }
        }
    }
    println!("---");
    println!("checks={count}, échecs={failures}");
    if failures == 0 {
        println!("VERDICT T1b: GO");
        ExitCode::SUCCESS
    } else {
        println!("VERDICT T1b: NO-GO");
        ExitCode::FAILURE
    }
}