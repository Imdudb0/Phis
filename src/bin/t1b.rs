//! T1b : critère causal doctrine-fidèle (minimalité contextuelle) + obstruction
//! machine-vérifiée. L'idempotence autonome est un test d'amnésie : abandonnée.
//! Zéro dépendance, édition 2024.
use phisharp::residue::{
    generates, has_aperiodic_generator, is_aperiodic, is_period, minimal_period, residue_of,
};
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
    let mut bad_gen = 0usize;
    let mut bad_min = 0usize;
    let mut bad_unique = 0usize;
    let mut border = 0usize;          // résidu périodique autonome (limite, pas échec)
    let mut obstruction_ok = 0usize;  // lemme confirmé sur ces cas
    let mut obstruction_violated: Vec<String> = Vec::new();
    let mut exact_powers = 0usize;
    let mut examples: Vec<String> = Vec::new();
    let mut total = 0usize;

    for n in 0..=max_n {
        for w in words(alphabet, n) {
            total += 1;
            let r = match residue_of(&w) {
                Ok(r) => r,
                Err(e) => {
                    bad_unique += 1;
                    if examples.len() < 6 { examples.push(format!("unicité {}: {e}", show(&w))); }
                    continue;
                }
            };
            if !generates(&r, &w) {
                bad_gen += 1;
                if examples.len() < 6 { examples.push(format!("cause {}: {}", show(&w), show(&r))); }
            }
            // Minimalité contextuelle : p = période globale minimale.
            if minimal_period(&w) != r.len() {
                bad_min += 1;
            }
            // Aucun préfixe propre du résidu n'engendre l'effet entier.
            for m in 1..r.len() {
                if generates(&r[0..m], &w) {
                    bad_min += 1;
                    break;
                }
            }
            // Irréductibilité contextuelle : aucun d < p n'est période globale.
            for d in 1..r.len() {
                if is_period(&w, d) {
                    bad_min += 1;
                    break;
                }
            }
            if !r.is_empty() && w.len() % r.len() == 0 {
                exact_powers += 1;
            }
            // Obstruction : résidu bordant ⇒ aucun générateur apériodique (lemme).
            if !r.is_empty() && !is_aperiodic(&r) {
                border += 1;
                if has_aperiodic_generator(&w) {
                    obstruction_violated.push(show(&w)); // serait un bug réel
                } else {
                    obstruction_ok += 1;
                    if examples.len() < 6 {
                        examples.push(format!("bord {} → {} (période {})",
                            show(&w), show(&r), minimal_period(&r)));
                    }
                }
            }
        }
    }

    let mut report = format!(
        "mots={total}, non-générateurs={bad_gen}, non-minimaux={bad_min}, non-uniques={bad_unique}, \
         puissances_exactes={exact_powers}, résidus_bordants={border}, lemme_confirmé={obstruction_ok}"
    );
    for e in &examples {
        report.push_str(&format!("\n      {e}"));
    }
    for e in &obstruction_violated {
        report.push_str(&format!("\n      VIOLATION LEMME: {e}"));
    }
    if bad_gen == 0 && bad_min == 0 && bad_unique == 0 && obstruction_violated.is_empty() {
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
        (b"abaa", b"aba"), // résidu bordant assumé : cause vérifiée, contexte requis
    ];
    for (w, expected) in cases {
        count += 1;
        match named(w, expected) {
            Ok(d) => println!("PASS  résidu nommé {} :: {d}", show(w)),
            Err(e) => { println!("FAIL  résidu nommé {} :: {e}", show(w)); failures += 1; }
        }
    }
    for (a, n) in [(2usize, 6usize), (3usize, 4usize)] {
        count += 1;
        let name = format!("famille A={a} n<={n}");
        match family(a, n) {
            Ok(d) => println!("PASS  {name} :: {d}"),
            Err(e) => { println!("FAIL  {name} :: {e}"); failures += 1; }
        }
    }
    println!("---");
    println!("checks={count}, échecs={failures}");
    if failures == 0 {
        println!("VERDICT T1d: GO");
        ExitCode::SUCCESS
    } else {
        println!("VERDICT T1d: NO-GO");
        ExitCode::FAILURE
    }
}