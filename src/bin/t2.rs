use phisharp::residue::{generates, residue_of};
use phisharp::t2::{
    audit, body_cost, decode_desc, decode_raw, encode_desc, encode_raw, frame_cost, gamma_len,
    mismatch_positions, raw_cost, replay, write_gamma, Alphabet, Bits, Desc, Reader,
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
/// positions paires distinctes dans [lo,hi), tirage déterministe
fn even_positions(count: usize, lo: usize, hi: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng(seed);
    let mut set: BTreeSet<usize> = BTreeSet::new();
    let span = (hi - lo) / 2;
    while set.len() < count.min(span) {
        let p = lo + 2 * ((rng.next_u64() % span as u64) as usize);
        set.insert(p);
    }
    set.into_iter().collect()
}
/// encodeur SANS validation, pour éprouver les rejets du décodeur
fn forge(alpha: Alphabet, n: usize, d: usize, inv: &[u8], patches: &[(usize, u8)]) -> Bits {
    let mut b = Bits::new();
    write_gamma(&mut b, n + 1);
    b.push(if patches.is_empty() { 0 } else { 1 });
    write_gamma(&mut b, d + 1);
    for &v in inv {
        b.push_bits(v as u64, alpha.width);
    }
    if !patches.is_empty() {
        write_gamma(&mut b, patches.len() + 1);
        for &(i, v) in patches {
            write_gamma(&mut b, i + 1);
            b.push_bits(v as u64, alpha.width);
        }
    }
    b
}

// ---------- codecs ----------

fn check_gamma() -> Result<String, String> {
    for v in 1..=4096usize {
        let mut b = Bits::new();
        write_gamma(&mut b, v);
        need(b.len == gamma_len(v), "longueur gamma != formule")?;
        let mut r = Reader::new(&b);
        let got = r.gamma()?;
        need(got == v, "gamma round-trip")?;
        need(r.exhausted(), "gamma non épuisé")?;
    }
    Ok("v=1..4096 : longueurs exactes, round-trip, épuisement".to_string())
}

fn check_raw_codec() -> Result<String, String> {
    let a2 = Alphabet::new(2)?;
    let a3 = Alphabet::new(3)?;
    let a256 = Alphabet::new(256)?;
    let cases: Vec<(Vec<u8>, Alphabet)> = vec![
        (vec![], a2),
        (vec![0], a2),
        (vec![0, 1, 0, 1], a2),
        (vec![0, 1, 2, 0], a3),
        (b"abab".to_vec(), a256),
        (vec![0, 255, 128, 7], a256),
    ];
    for (x, alpha) in &cases {
        let bits = encode_raw(*alpha, x)?;
        need(bits.len == raw_cost(x.len(), *alpha), "coût brut != flux réel")?;
        let back = decode_raw(*alpha, &bits)?;
        need(&back == x, "raw round-trip")?;
    }
    Ok("6 cas (indices ET octets ASCII sous A=256), longueurs == raw_cost".to_string())
}

fn check_desc_codec() -> Result<String, String> {
    let a2 = Alphabet::new(2)?;
    let a3 = Alphabet::new(3)?;
    let x = power(&[0, 1], 4);
    let desc = Desc { inv: vec![0, 1], patches: vec![] };
    let bits = encode_desc(a2, x.len(), &desc)?;
    let (n2, d2) = decode_desc(a2, &bits)?;
    need(n2 == x.len(), "n décodé")?;
    need(replay(n2, &d2, a2)? == x, "desc pur round-trip")?;

    let mut xc = x.clone();
    xc[5] ^= 1;
    let dc = Desc { inv: vec![0, 1], patches: vec![(5, xc[5])] };
    let bc = encode_desc(a2, xc.len(), &dc)?;
    let (n3, d3) = decode_desc(a2, &bc)?;
    need(n3 == xc.len() && replay(n3, &d3, a2)? == xc, "desc patché round-trip")?;

    need(encode_desc(a2, 8, &Desc { inv: vec![0, 1], patches: vec![(0, 1)] }).is_err(),
        "encode doit rejeter patch i<d")?;
    need(decode_desc(a2, &forge(a2, 8, 2, &[0, 1], &[(0, 1)])).is_err(),
        "decode doit rejeter patch i<d")?;
    need(decode_desc(a2, &forge(a2, 8, 2, &[0, 1], &[(8, 1)])).is_err(),
        "decode doit rejeter patch i>=n")?;
    need(decode_desc(a2, &forge(a2, 8, 2, &[0, 1], &[(5, 1), (3, 0)])).is_err(),
        "decode doit rejeter patchs non croissants")?;
    need(decode_desc(a3, &forge(a3, 4, 2, &[0, 3], &[])).is_err(),
        "decode doit rejeter symbole 3 sous A=3")?;

    let mut op0 = Bits::new();
    write_gamma(&mut op0, 9);
    op0.push(1);
    write_gamma(&mut op0, 3);
    op0.push_bits(0, 1);
    op0.push_bits(1, 1);
    write_gamma(&mut op0, 1);
    need(decode_desc(a2, &op0).is_err(), "decode doit rejeter op patché avec e=0")?;
    Ok("pur+patché round-trip ; 6 rejets structurels et de domaine".to_string())
}

fn check_domain() -> Result<String, String> {
    let a2 = Alphabet::new(2)?;
    let a3 = Alphabet::new(3)?;
    let ascii = b"abab".to_vec();
    need(encode_raw(a2, &ascii).is_err(), "encode_raw doit rejeter ASCII sous A=2")?;
    let d = Desc { inv: ascii[..2].to_vec(), patches: vec![] };
    need(encode_desc(a2, 4, &d).is_err(), "encode_desc doit rejeter ASCII sous A=2")?;
    need(audit(&ascii, a2).is_err(), "audit doit rejeter ASCII sous A=2")?;
    need(encode_raw(a3, &[0, 1, 2]).is_ok(), "A=3 accepte 0,1,2")?;
    need(encode_raw(a3, &[0, 1, 3]).is_err(), "A=3 rejette 3 bien que tenant sur 2 bits")?;
    need(Alphabet::new(0).is_err(), "alphabet vide rejeté")?;
    need(Alphabet::new(257).is_err(), "alphabet >256 rejeté")?;
    Ok("RÉGRESSION bug de troncature : domaine validé partout, plus aucune perte silencieuse".to_string())
}

// ---------- gate ----------

fn check_irreducible(x: &[u8], size: usize) -> Result<String, String> {
    let alpha = Alphabet::new(size)?;
    let a = audit(x, alpha)?;
    need(a.sound(), &format!("audit non sain : {}", a.why()))?;
    need(!a.plan.explained(), "incompressible déclaré expliqué")?;
    Ok(format!(
        "meilleur_coût={} >= brut={} (écart={}), d={}, e={}",
        a.plan.cost, a.plan.raw, a.plan.cost as isize - a.plan.raw as isize, a.plan.d(), a.plan.e()
    ))
}

fn check_explained(x: &[u8], size: usize, expect_inv: &[u8], expect_e: usize) -> Result<String, String> {
    let alpha = Alphabet::new(size)?;
    let a = audit(x, alpha)?;
    need(a.sound(), &format!("audit non sain : {}", a.why()))?;
    need(a.plan.explained(), "compressible déclaré irréductible")?;
    need(a.plan.desc.inv == expect_inv, "invariant inattendu")?;
    need(a.plan.e() == expect_e, "nombre de patchs inattendu")?;
    need(a.plan.e() > 0 || generates(&a.plan.desc.inv, x), "sémantique T1")?;
    Ok(format!(
        "gain={} bits, |I|={}, e={}, mém={:.4}, coût={} < brut={}",
        a.plan.gain(), a.plan.d(), a.plan.e(), a.plan.mem_ratio(), a.plan.cost, a.plan.raw
    ))
}

fn check_crossover(base: &[u8], size: usize, k_min: usize, k_max: usize) -> Result<String, String> {
    let alpha = Alphabet::new(size)?;
    for k in 2..=k_max {
        let x = power(base, k);
        let a = audit(&x, alpha)?;
        need(a.sound(), &format!("audit non sain k={k} : {}", a.why()))?;
        let expected = k >= k_min;
        need(a.plan.explained() == expected,
            &format!("k={k}: expliqué={} attendu {expected}", a.plan.explained()))?;
        if expected {
            need(a.plan.desc.inv == base && a.plan.e() == 0, "k expliqué: I/base ou e incorrect")?;
        }
    }
    Ok(format!("k=2..{k_max}: expliqué ssi k>={k_min} (horizon de codage universel)"))
}

fn check_relativity() -> Result<String, String> {
    let a2 = Alphabet::new(2)?;
    let a256 = Alphabet::new(256)?;
    let x2 = audit(&[0, 1, 1, 0], a2)?;
    let x8 = audit(&b"abba".to_vec(), a256)?;
    need(x2.sound() && x8.sound(), "audit non sain (relativité)")?;
    need(!x2.plan.explained(), "abba irréductible sous A=2 attendu")?;
    need(x8.plan.explained() && x8.plan.e() == 0 && x8.plan.d() == 3, "abba A=256: d=3,e=0 attendu")?;
    need(x8.plan.gain() == 2, "gain marginal 2 bits attendu")?;
    Ok(format!(
        "A=2 irréductible (coût {} >= brut {}) ; A=256 expliqué d=3 gain=2 (période de bord) — irréductibilité RELATIVE au codage",
        x2.plan.cost, x2.plan.raw
    ))
}

fn check_corruption(size: usize, pos: usize) -> Result<String, String> {
    let alpha = Alphabet::new(size)?;
    let mut x = power(&[0, 1], 32);
    let lit = x[pos] ^ 1;
    x[pos] = lit;
    let a = audit(&x, alpha)?;
    need(a.sound(), &format!("audit non sain : {}", a.why()))?;
    need(a.plan.explained(), "corruption isolée non expliquée")?;
    need(a.plan.desc.inv == vec![0, 1], "I != [0,1]")?;
    need(a.plan.e() == 1, "e != 1")?;
    need(a.plan.desc.patches[0] == (pos, lit), "patch != (pos,littéral)")?;
    Ok(format!("n=64, flip@{pos}: gain={}, e=1, mém={:.4}, littéral={:.4} des bits",
        a.plan.gain(), a.plan.mem_ratio(), a.plan.literal_ratio()))
}

fn check_memorization_trap() -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let x = quadratic(64);
    let mm = mismatch_positions(&x, 1);
    let attempt = frame_cost(64) + body_cost(1, &mm, alpha);
    let raw = raw_cost(64, alpha);
    need(attempt > raw, "la tentative de mémorisation ne dépasse pas le brut")?;
    let a = audit(&x, alpha)?;
    need(a.sound(), &format!("audit non sain : {}", a.why()))?;
    need(!a.plan.explained(), "témoin incompressible expliqué")?;
    Ok(format!(
        "I=1 + T-mémorisation = {} bits > brut {} ; verdict irréductible (meilleur={})",
        attempt, raw, a.plan.cost
    ))
}

fn check_traps() -> Result<String, String> {
    let alpha = Alphabet::new(256)?;
    let q = quadratic(64);
    let mut t1 = vec![0u8];
    t1.extend_from_slice(&q[1..]);
    let a1 = audit(&t1, alpha)?;
    need(a1.sound() && !a1.plan.explained(), "piège tête+queue expliqué")?;
    let mut t2 = q[..32].to_vec();
    t2.extend_from_slice(&[0u8; 32]);
    let a2 = audit(&t2, alpha)?;
    need(a2.sound() && !a2.plan.explained(), "piège queue constante expliquée")?;
    Ok("tête+queue quadratique et queue constante : irréductibles (scan exhaustif certifie)".to_string())
}

fn check_l2_limit() -> Result<String, String> {
    // 0^128 1^128 : L2 ne connaît que itération+patchs, pas la plage.
    // Irréductible ICI, compressible dans un langage plus riche. Limité assumée.
    let alpha = Alphabet::new(2)?;
    let mut x = vec![0u8; 128];
    x.extend_from_slice(&[1u8; 128]);
    let a = audit(&x, alpha)?;
    need(a.sound(), &format!("audit non sain : {}", a.why()))?;
    need(!a.plan.explained(), "plage 0^128 1^128 devrait être irréductible SOUS L2")?;
    Ok(format!(
        "LIMITE L2 : 0^128·1^128 irréductible (meilleur={} >= brut={}) — pas d'opérateur de plage, causalité relative au langage",
        a.plan.cost, a.plan.raw
    ))
}

// ---------- couverture longue ----------

fn check_long_powers() -> Result<String, String> {
    let alpha = Alphabet::new(2)?;
    let mut parts: Vec<String> = Vec::new();
    let mut max_gain = 0isize;
    for k in [4usize, 8, 16, 32, 64, 128, 256] {
        let x = power(&[0, 1], k);
        let a = audit(&x, alpha)?;
        need(a.sound(), &format!("audit non sain k={k} : {}", a.why()))?;
        need(a.plan.explained(), &format!("k={k} non expliqué"))?;
        need(a.plan.desc.inv == vec![0, 1] && a.plan.e() == 0, "I/base ou e incorrect")?;
        need(a.plan.gain() == x.len() as isize - 6, &format!("k={k}: gain != n-6"))?;
        if a.plan.gain() > max_gain { max_gain = a.plan.gain(); }
        parts.push(format!("n={}:gain={}", x.len(), a.plan.gain()));
    }
    Ok(format!("{} ; gain_max={max_gain} bits (compression RÉELLE, pas marginale)", parts.join(", ")))
}

fn check_corrupted_long() -> Result<String, String> {
    let alpha = Alphabet::new(2)?;
    let base = power(&[0, 1], 128);
    let pos = even_positions(8, 32, 224, 0x00C0_FFEE);
    need(pos.len() == 8, "tirage positions")?;
    let mut parts: Vec<String> = Vec::new();
    let mut patched = 0usize;
    for f in [1usize, 2, 4, 8] {
        let mut x = base.clone();
        for j in 0..f {
            let p = pos[j];
            x[p] ^= 1;
        }
        let a = audit(&x, alpha)?;
        need(a.sound(), &format!("audit non sain f={f} : {}", a.why()))?;
        need(a.plan.explained(), &format!("f={f} non expliqué"))?;
        need(a.plan.e() >= 1, &format!("f={f}: canal patché non exercé"))?;
        need(a.plan.mem_ratio() < 0.25, "borne mémorisation violée")?;
        if a.plan.e() > 0 { patched += 1; }
        parts.push(format!("f={f}:d={},e={},gain={},mém={:.4}", a.plan.d(), a.plan.e(), a.plan.gain(), a.plan.mem_ratio()));
    }
    need(patched == 4, "canal patché non exercé sur les 4 cas")?;
    Ok(format!("n=256, flips épars au cœur : {}", parts.join(" ; ")))
}

fn check_memory_profile() -> Result<String, String> {
    let alpha = Alphabet::new(2)?;
    let base = power(&[0, 1], 128);
    let pos = even_positions(40, 32, 224, 0xDEAD_BEEF);
    need(pos.len() == 40, "tirage positions")?;
    let mut accepted = 0usize;
    let mut max_e = 0usize;
    let mut max_mem = 0f64;
    let mut max_lit = 0f64;
    let mut last_pure_f: Option<usize> = None;
    let mut max_copy = 0f64;
    for f in 0..=40usize {
        let mut x = base.clone();
        for j in 0..f {
            let p = pos[j];
            x[p] ^= 1;
        }
        let a = audit(&x, alpha)?;
        need(a.sound(), &format!("audit non sain f={f} : {}", a.why()))?;
        if f == 0 {
            need(a.plan.explained() && a.plan.e() == 0, "f=0 doit être la puissance pure")?;
        }
        if f == 1 {
            need(a.plan.explained() && a.plan.d() == 2 && a.plan.e() == 1, "f=1: d=2,e=1 attendu")?;
        }
        if a.plan.explained() {
            accepted += 1;
            need(a.plan.mem_ratio() < 0.25, "THÉORÈME violé : e/n >= b/(b+3)")?;
            need(a.plan.literal_ratio() < 1.0, "canal littéral >= flux brut")?;
            if a.plan.e() > max_e { max_e = a.plan.e(); }
            if a.plan.mem_ratio() > max_mem { max_mem = a.plan.mem_ratio(); }
            if a.plan.literal_ratio() > max_lit { max_lit = a.plan.literal_ratio(); }
            if a.plan.e() == f { last_pure_f = Some(f); }
            if a.plan.copy_ratio() > max_copy { max_copy = a.plan.copy_ratio(); }
        }
    }
    need(accepted >= 2, "aucune mémorisation partielle acceptée")?;
    need(max_e >= 1, "canal patché jamais accepté")?;
    Ok(format!(
        "f=0..40 sur n=256 : acceptés={accepted}, e_max={max_e}, mém_max={:.4} (< 0.25 théorique), bits_littéraux_max={:.4} du brut, dernier f avec e=f : {:?}, copie_max={max_copy:.4}",
        max_mem, max_lit, last_pure_f
    ))
}

fn check_coverage() -> Result<String, String> {
    let a2 = Alphabet::new(2)?;
    let a256 = Alphabet::new(256)?;
    let mut pure = 0usize;
    let mut patched = 0usize;
    let mut irr = 0usize;
    let mut max_gain = 0isize;
    let mut samples: Vec<(Vec<u8>, Alphabet)> = Vec::new();
    for k in [4usize, 32, 128] {
        samples.push((power(&[0, 1], k), a2));
    }
    let pos = even_positions(4, 32, 224, 0x00C0_FFEE);
    for f in [1usize, 4] {
        let mut x = power(&[0, 1], 128);
        for j in 0..f { let p = pos[j]; x[p] ^= 1; }
        samples.push((x, a2));
    }
    samples.push((quadratic(64), a256));
    samples.push((vec![0, 1, 1, 0], a2));
    let mut runs = vec![0u8; 128];
    runs.extend_from_slice(&[1u8; 128]);
    samples.push((runs, a2));
    for (x, alpha) in &samples {
        let a = audit(x, *alpha)?;
        need(a.sound(), &format!("audit non sain : {}", a.why()))?;
        if a.plan.explained() {
            if a.plan.e() == 0 { pure += 1; } else { patched += 1; }
            if a.plan.gain() > max_gain { max_gain = a.plan.gain(); }
        } else {
            irr += 1;
        }
    }
    need(pure >= 3, "branche pure sous-exercée")?;
    need(patched >= 2, "branche patchée sous-exercée")?;
    need(irr >= 3, "branche irréductible sous-exercée")?;
    need(max_gain >= 200, "aucune compression substantielle exercée")?;
    Ok(format!("3 branches exercées : pur={pure}, patché={patched}, irréductible={irr}, gain_max={max_gain} bits"))
}

// ---------- familles ----------

fn random_family(size: usize, n: usize, count: usize, seed: u64) -> Result<String, String> {
    let alpha = Alphabet::new(size)?;
    let mut rng = Rng(seed);
    let mut explained = 0usize;
    let mut literals = 0usize;
    let mut max_gain = 0isize;
    let mut max_mem = 0f64;
    let mut marginal = 0usize;
    for _ in 0..count {
        let x: Vec<u8> = (0..n).map(|_| (rng.next_u64() % size as u64) as u8).collect();
        let a = audit(&x, alpha)?;
        need(a.sound(), &format!("audit aléatoire non sain : {}", a.why()))?;
        if a.plan.explained() {
            explained += 1;
            if a.plan.gain() > max_gain { max_gain = a.plan.gain(); }
            if a.plan.e() > 0 { literals += 1; }
            if a.plan.mem_ratio() > max_mem { max_mem = a.plan.mem_ratio(); }
            if a.plan.gain() <= 2 { marginal += 1; }
        }
    }
    Ok(format!(
        "mots={count}, expliqués={explained}, gain_max={max_gain}, patchs={literals}, mém_max={max_mem:.4}, marginaux={marginal}"
    ))
}

fn sweep_len(size: usize, n: usize) -> Result<String, String> {
    let alpha = Alphabet::new(size)?;
    let words = all_words(size, n);
    let mut explained = 0usize;
    let mut irreducible = 0usize;
    let mut sum_gain = 0i64;
    let mut max_mem = 0f64;
    let mut max_lit = 0f64;
    let mut literals = 0usize;
    let mut marginal = 0usize;
    let mut links = 0usize;
    let mut max_inv = 0f64;
    let mut max_copy = 0f64;
    for x in &words {
        let a = audit(x, alpha)?;
        need(a.sound(), &format!("audit non sain sur {:?} : {}", x, a.why()))?;
        if a.plan.explained() {
            explained += 1;
            sum_gain += a.plan.gain() as i64;
            if a.plan.e() > 0 {
                literals += 1;
            } else {
                let r = residue_of(x)?;
                need(r == a.plan.desc.inv, &format!("e=0 mais I != résidu T1 sur {:?}", x))?;
                links += 1;
            }
            if a.plan.mem_ratio() > max_mem { max_mem = a.plan.mem_ratio(); }
            if a.plan.literal_ratio() > max_lit { max_lit = a.plan.literal_ratio(); }
            if a.plan.gain() <= 2 { marginal += 1; }
            if a.plan.inv_ratio() > max_inv { max_inv = a.plan.inv_ratio(); }
            if a.plan.copy_ratio() > max_copy { max_copy = a.plan.copy_ratio(); }
        } else {
            irreducible += 1;
        }
    }
    let total = words.len();
    let mean = if explained > 0 { sum_gain as f64 / explained as f64 } else { 0.0 };
    Ok(format!(
        "mots={total}, expliqués={explained}, irréductibles={irreducible}, part_irr={:.3}, gain_moy={mean:.2}, patchs={literals}, mém_max={max_mem:.4}, littéral_max={max_lit:.4}, marginaux={marginal}, liens_T1={links}, inv_max={max_inv:.4}, copie_max={max_copy:.4}",
        irreducible as f64 / total as f64
    ))
}

fn sweep(size: usize, max_n: usize, tally: &mut Tally) {
    for n in 0..=max_n {
        let name = format!("sweep A={size} n={n}");
        let outcome = sweep_len(size, n);
        tally.record(&name, outcome);
    }
}

fn main() -> ExitCode {
    let mut t = Tally::new();
    t.record("codec gamma", check_gamma());
    t.record("codec brut (indices + octets)", check_raw_codec());
    t.record("codec description + rejets", check_desc_codec());
    t.record("RÉGRESSION domaine de symboles", check_domain());
    t.record("tautologie abba (A=2) -> irréductible", check_irreducible(&[0, 1, 1, 0], 2));
    t.record("tautologie n=1 -> irréductible", check_irreducible(&[0], 2));
    t.record("tautologie vide -> irréductible", check_irreducible(&[], 2));
    t.record("tautologie abc (A=3) -> irréductible", check_irreducible(&[0, 1, 2], 3));
    t.record("horizon abab n=4 -> irréductible", check_irreducible(&[0, 1, 0, 1], 2));
    t.record("horizon aaaa n=4 -> irréductible (corrigé)", check_irreducible(&[0, 0, 0, 0], 2));
    t.record("aaaa n=6 -> expliqué I=[0] e=0", check_explained(&[0; 6], 2, &[0], 0));
    t.record("(ab)^4 -> expliqué I=[0,1] e=0", check_explained(&power(&[0, 1], 4), 2, &[0, 1], 0));
    t.record("crossover binaire (ab)^k", check_crossover(&[0, 1], 2, 4, 12));
    t.record("crossover ternaire (ab)^k", check_crossover(&[0, 1], 3, 3, 10));
    t.record("relativité du codage abba A=2 vs A=256", check_relativity());
    t.record("corruption binaire flip@32", check_corruption(2, 32));
    t.record("corruption binaire flip@63", check_corruption(2, 63));
    t.record("corruption A=256 flip@32", check_corruption(256, 32));
    t.record("piège mémorisation I=1 rejeté par coût", check_memorization_trap());
    t.record("pièges structurels irréductibles", check_traps());
    t.record("témoin certifié quadratique", check_irreducible(&quadratic(64), 256));
    t.record("LIMITE L2 : plage 0^128·1^128", check_l2_limit());
    t.record("longues puissances (compression réelle)", check_long_powers());
    t.record("corruptions longues (canal patché)", check_corrupted_long());
    t.record("profil de mémorisation f=0..40", check_memory_profile());
    t.record("couverture des 3 branches", check_coverage());
    t.record("aléatoire A=256 n=64 (sonnerie seule)", random_family(256, 64, 128, 0x5EED_1234));
    t.record("aléatoire A=2 n=64 (sonnerie seule)", random_family(2, 64, 128, 0xABCD_9876));
    t.record("aléatoire A=2 n=256 (sonnerie seule)", random_family(2, 256, 48, 0x1234_5678));
    t.record("aléatoire A=256 n=128 (sonnerie seule)", random_family(256, 128, 32, 0x8765_4321));
    sweep(2, 14, &mut t);
    sweep(3, 8, &mut t);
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