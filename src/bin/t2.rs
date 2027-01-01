use phisharp::residue::{generates, residue_of};
use phisharp::t2::{
    audit, body_cost, decode_desc, encode_desc, frame_cost, gamma_len, mismatch_positions,
    raw_cost, replay, symbol_width, write_gamma, Bits, Desc, Reader,
};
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

fn quadratic(n: usize) -> Vec<u8> {
    (0..n).map(|i| ((i * i + 7 * i + 3) % 256) as u8).collect()
}

// ---------- vérifications nommées ----------

fn check_gamma() -> Result<String, String> {
    for v in 1..=4096usize {
        let mut b = Bits::new();
        write_gamma(&mut b, v);
        need(b.len == gamma_len(v), "longueur gamma != formule")?;
        let mut r = Reader::new(&b);
        let got = r.gamma().map_err(|e| e)?;
        need(got == v, "gamma round-trip")?;
        need(r.exhausted(), "gamma non épuisé")?;
    }
    Ok("v=1..4096 : longueurs exactes, round-trip, épuisement".to_string())
}

fn check_raw_codec() -> Result<String, String> {
    let cases: Vec<(Vec<u8>, usize)> = vec![
        (vec![], 2),
        (vec![0], 2),
        (vec![0, 1, 0, 1], 2),
        (vec![0, 1, 2, 0], 3),
        (vec![0, 255, 128, 7], 256),
    ];
    for (x, a) in &cases {
        let w = symbol_width(*a);
        let bits = phisharp::t2::encode_raw(x, w);
        need(bits.len == raw_cost(x.len(), w), "coût brut != flux réel")?;
        let back = phisharp::t2::decode_raw(&bits, w)?;
        need(&back == x, "raw round-trip")?;
    }
    Ok("5 cas, longueurs == raw_cost, décodage exact".to_string())
}

fn check_desc_codec() -> Result<String, String> {
    let w = symbol_width(2);
    let x = power(b"ab", 4);
    let desc = Desc { inv: b"ab".to_vec(), patches: vec![] };
    let bits = encode_desc(x.len(), &desc, w);
    let (n2, d2) = decode_desc(&bits, w)?;
    need(n2 == x.len() && replay(n2, &d2)? == x, "desc pur round-trip")?;

    let mut xc = x.clone();
    xc[5] = 1; // corruption
    let dc = Desc { inv: b"ab".to_vec(), patches: vec![(5, xc[5])] };
    let bc = encode_desc(xc.len(), &dc, w);
    let (n3, d3) = decode_desc(&bc, w)?;
    need(n3 == xc.len() && replay(n3, &d3)? == xc, "desc patché round-trip")?;

    // rejets structurels du décodeur
    let bad_in = Desc { inv: b"ab".to_vec(), patches: vec![(0, 1)] };
    let bi = encode_desc(8, &bad_in, w);
    need(decode_desc(&bi, w).is_err(), "patch i<d doit être rejeté")?;
    let bad_out = Desc { inv: b"ab".to_vec(), patches: vec![(8, 1)] };
    let bo = encode_desc(8, &bad_out, w);
    need(decode_desc(&bo, w).is_err(), "patch i>=n doit être rejeté")?;
    Ok("pur + patché round-trip ; patchs illégaux rejetés au décodage".to_string())
}

fn check_irreducible(name_x: &[u8], alphabet: usize) -> Result<String, String> {
    let w = symbol_width(alphabet);
    let a = audit(name_x, w);
    need(a.sound(), "audit non sain sur irréductible")?;
    need(!a.plan.explained(), "incompressible déclaré expliqué")?;
    Ok(format!(
        "meilleur_coût={} >= brut={} (écart={}), d={}, e={}",
        a.plan.cost, a.plan.raw, a.plan.cost as isize - a.plan.raw as isize, a.plan.d(), a.plan.e()
    ))
}

fn check_explained(x: &[u8], alphabet: usize, expect_inv: &[u8], expect_e: usize) -> Result<String, String> {
    let w = symbol_width(alphabet);
    let a = audit(x, w);
    need(a.sound(), "audit non sain sur expliqué")?;
    need(a.plan.explained(), "compressible déclaré irréductible")?;
    need(a.plan.desc.inv == expect_inv, "invariant inattendu")?;
    need(a.plan.e() == expect_e, "nombre de patchs inattendu")?;
    need(generates(&a.plan.desc.inv, x) || a.plan.e() > 0, "sémantique T1")?;
    let mem = a.plan.e() as f64 / x.len() as f64;
    Ok(format!(
        "gain={} bits, |I|={}, e={}, mém={:.4}, coût={} < brut={}",
        a.plan.gain(), a.plan.d(), a.plan.e(), mem, a.plan.cost, a.plan.raw
    ))
}

fn check_crossover(base: &[u8], alphabet: usize, k_min: usize, k_max: usize) -> Result<String, String> {
    let w = symbol_width(alphabet);
    for k in 2..=k_max {
        let x = power(base, k);
        let a = audit(&x, w);
        need(a.sound(), "audit non sain (crossover)")?;
        let expected = k >= k_min;
        need(a.plan.explained() == expected, &format!("k={k}: expliqué={} attendu {expected}", a.plan.explained()))?;
        if expected {
            need(a.plan.desc.inv == base && a.plan.e() == 0, "k expliqué: I/base ou e incorrect")?;
        }
    }
    Ok(format!("k=2..{k_max}: expliqué ssi k>={k_min} (horizon de codage universel)"))
}

fn check_corruption(alphabet: usize, pos: usize, literal: u8) -> Result<String, String> {
    let w = symbol_width(alphabet);
    let mut x = power(&[0, 1], 32);
    x[pos] = literal;
    let a = audit(&x, w);
    need(a.sound(), "audit non sain (corruption)")?;
    need(a.plan.explained(), "corruption isolée non expliquée")?;
    need(a.plan.desc.inv == vec![0, 1], "I != [0,1]")?;
    need(a.plan.e() == 1, "e != 1")?;
    need(a.plan.desc.patches[0] == (pos, literal), "patch != (pos,littéral)")?;
    let mem = 1.0 / x.len() as f64;
    Ok(format!("n=64, flip@{pos}: gain={}, e=1, mém={mem:.4}, round-trip exact", a.plan.gain()))
}

fn check_memorization_trap() -> Result<String, String> {
    // Tente explicitement la mémorisation : I=[0], T=patche tout le reste.
    // Le gate doit la rejeter par le coût, pas par indifférence.
    let x = quadratic(64);
    let w = symbol_width(256);
    let mm = mismatch_positions(&x, 1);
    let attempt = frame_cost(64) + body_cost(1, &mm, w);
    let raw = raw_cost(64, w);
    need(attempt > raw, "la tentative de mémorisation ne dépasse pas le brut")?;
    let a = audit(&x, w);
    need(a.sound(), "audit non sain (témoin certifié)")?;
    need(!a.plan.explained(), "témoin incompressible expliqué")?;
    Ok(format!(
        "témoin quadratique n=64 A=256 : tentative I=1+mémorisation={} bits > brut={} ; verdict irréductible (meilleur={})",
        attempt, raw, a.plan.cost
    ))
}

fn check_traps() -> Result<String, String> {
    let w = symbol_width(256);
    let q = quadratic(64);
    let mut t1 = vec![0u8];
    t1.extend_from_slice(&q[1..]);
    let a1 = audit(&t1, w);
    need(a1.sound() && !a1.plan.explained(), "piège tête+queue aléatoire expliqué")?;
    let mut t2 = q[..32].to_vec();
    t2.extend_from_slice(&[0u8; 32]);
    let a2 = audit(&t2, w);
    need(a2.sound() && !a2.plan.explained(), "piège queue constante expliquée")?;
    Ok("tête+queue quadratique et queue constante : irréductibles (scan exhaustif certifie)".to_string())
}

fn random_family(alphabet: usize, n: usize, count: usize, seed: u64) -> Result<String, String> {
    let w = symbol_width(alphabet);
    let mut rng = Rng(seed);
    let mut explained = 0usize;
    let mut literals = 0usize;
    let mut max_gain = 0isize;
    let mut max_mem = 0f64;
    let mut marginal = 0usize;
    for _ in 0..count {
        let x: Vec<u8> = (0..n).map(|_| (rng.next_u64() % alphabet as u64) as u8).collect();
        let a = audit(&x, w);
        need(a.sound(), "audit aléatoire non sain")?;
        if a.plan.explained() {
            explained += 1;
            if a.plan.gain() > max_gain { max_gain = a.plan.gain(); }
            if a.plan.e() > 0 { literals += 1; }
            let mem = a.plan.e() as f64 / n as f64;
            if mem > max_mem { max_mem = mem; }
            if a.plan.gain() <= 2 { marginal += 1; }
        }
    }
    Ok(format!(
        "mots={count}, expliqués={explained}, gain_max={max_gain}, patchs={literals}, mém_max={max_mem:.4}, marginaux={marginal}"
    ))
}

fn sweep_len(alphabet: usize, n: usize) -> Result<String, String> {
    let w = symbol_width(alphabet);
    let words = all_words(alphabet, n);
    let mut explained = 0usize;
    let mut irreducible = 0usize;
    let mut sum_gain = 0i64;
    let mut max_mem = 0f64;
    let mut literals = 0usize;
    let mut marginal = 0usize;
    let mut residue_checks = 0usize;
    for x in &words {
        let a = audit(x, w);
        need(a.sound(), &format!("audit non sain sur {:?}", x))?;
        if a.plan.explained() {
            explained += 1;
            sum_gain += a.plan.gain() as i64;
            if a.plan.e() > 0 {
                literals += 1;
            } else {
                // Lien T1 <-> T2 : l'invariant MDL pur EST le résidu bisimulationnel.
                let r = residue_of(x)?;
                need(r == a.plan.desc.inv, &format!("e=0 mais I != résidu T1 sur {:?}", x))?;
                residue_checks += 1;
            }
            let mem = a.plan.e() as f64 / x.len().max(1) as f64;
            if mem > max_mem { max_mem = mem; }
            if a.plan.gain() <= 2 { marginal += 1; }
        } else {
            irreducible += 1;
        }
    }
    let total = words.len();
    let mean_gain = if explained > 0 { sum_gain as f64 / explained as f64 } else { 0.0 };
    Ok(format!(
        "mots={total}, expliqués={explained}, irréductibles={irréductibles}{} , part_irr={:.3}, gain_moy={mean_gain:.2}, patchs={literals}, mém_max={max_mem:.4}, marginaux={marginal}, liens_T1={residue_checks}",
        "", (irreducible as f64 / total as f64)
    ))
}

fn sweep(alphabet: usize, max_n: usize, tally: &mut Tally) {
    for n in 0..=max_n {
        let name = format!("sweep A={alphabet} n={n}");
        let outcome = sweep_len(alphabet, n);
        tally.record(&name, outcome);
    }
}

fn main() -> ExitCode {
    let mut t = Tally::new();
    t.record("codec gamma", check_gamma());
    t.record("codec brut", check_raw_codec());
    t.record("codec description + rejets", check_desc_codec());
    t.record("tautologie abba -> irréductible", check_irreducible(b"abba", 2));
    t.record("tautologie a (n=1) -> irréductible", check_irreducible(b"a", 2));
    t.record("tautologie vide -> irréductible", check_irreducible(b"", 2));
    t.record("tautologie abc (A=3) -> irréductible", check_irreducible(&[0, 1, 2], 3));
    t.record("horizon abab nu (n=4) -> irréductible", check_irreducible(b"abab", 2));
    t.record("aaaa -> expliqué I=a e=0", check_explained(b"aaaa", 2, b"a", 0));
    t.record("(ab)^4 -> expliqué I=ab e=0", check_explained(&power(b"ab", 4), 2, b"ab", 0));
    t.record("crossover binaire (ab)^k", check_crossover(b"ab", 2, 4, 12));
    t.record("crossover ternaire (ab)^k", check_crossover(&[0, 1], 3, 3, 10));
    t.record("corruption binaire flip@32", check_corruption(2, 32, 1));
    t.record("corruption binaire flip@63", check_corruption(2, 63, 0));
    t.record("corruption A=256 flip@32", check_corruption(256, 32, 200));
    t.record("piège mémorisation I=1 rejeté par coût", check_memorization_trap());
    t.record("pièges structurels irréductibles", check_traps());
    t.record("témoin certifié quadratique", check_irreducible(&quadratic(64), 256));
    t.record("aléatoire A=256 n=64 (sonnerie seule)", random_family(256, 64, 128, 0x5EED_1234));
    t.record("aléatoire A=2 n=64 (sonnerie seule)", random_family(2, 64, 128, 0xABCD_9876));
    sweep(2, 12, &mut t);
    sweep(3, 7, &mut t);
    println!("---");
    println!("checks={}, échecs={}", t.done, t.failed.len());
    if t.failed.is_empty() {
        println!("VERDICT T2: GO");
        ExitCode::SUCCESS
    } else {
        println!("VERDICT T2: NO-GO");
        for f in &t.failed {
            println!("  - {f}");
        }
        ExitCode::FAILURE
    }
}