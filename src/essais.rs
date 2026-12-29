//! Les tests du fil, plus des mesures honnêtes. Aucune valeur n'est affirmée
//! sans avoir été calculée par le programme.

use crate::agent;

pub struct Alea(u64);

impl Alea {
    pub fn new(graine: u64) -> Self {
        Alea(graine | 1)
    }
    pub fn suivant(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn dessous(&mut self, n: usize) -> usize {
        (self.suivant() % n as u64) as usize
    }
}

fn racine_primitive(mot: &[u8]) -> bool {
    let n = mot.len();
    for d in 1..n {
        if n % d == 0 && (d..n).all(|i| mot[i] == mot[i - d]) {
            return false;
        }
    }
    true
}

fn affiche(c: &[u8]) -> String {
    c.iter()
        .map(|&b| {
            if (0x20..0x7f).contains(&b) {
                b as char
            } else {
                '.'
            }
        })
        .collect()
}

pub fn tous() {
    let mut echecs = 0;

    // --- 1. le cas canonique : la boucle sort du quotient, pas d'un a priori.
    for k in 2..=24 {
        let e = b"ab".repeat(k);
        let r = agent::flux(&e);
        let c = r.c(&e);
        if c != b"ab" {
            eprintln!("ÉCHEC canonique : ab x {k} -> {:?}", affiche(&c));
            echecs += 1;
        }
    }
    println!("1. ab x k (k=2..24) -> ab : {}", if echecs == 0 { "ok" } else { "ÉCHEC" });

    // --- 2. équivariance : permuter les valeurs permute la sortie à l'identique.
    let mut a = Alea::new(7);
    let mut ech2 = 0;
    for _ in 0..200 {
        let n = 1 + a.dessous(120);
        let alph = 1 + a.dessous(6);
        let e: Vec<u8> = (0..n).map(|_| a.dessous(alph) as u8).collect();
        let mut perm: Vec<u8> = (0..=255).collect();
        for i in (1..256).rev() {
            let j = a.dessous(i + 1);
            perm.swap(i, j);
        }
        let ep: Vec<u8> = e.iter().map(|&b| perm[b as usize]).collect();
        let c = agent::flux(&e).c(&e);
        let cp = agent::flux(&ep).c(&ep);
        let attendu: Vec<u8> = c.iter().map(|&b| perm[b as usize]).collect();
        if cp != attendu {
            ech2 += 1;
        }
    }
    println!("2. équivariance au renommage (200 tirages) : {ech2} échecs");
    echecs += ech2;

    // --- 3. prolonger selon la même loi ne change pas la sortie.
    let mut ech3 = 0;
    let mut racines: Vec<Vec<u8>> = vec![
        b"ab".to_vec(),
        b"aab".to_vec(),
        b"abc".to_vec(),
        b"abcd".to_vec(),
        b"aabb".to_vec(),
        b"abcab".to_vec(),
        b"abaab".to_vec(),
    ];
    for _ in 0..40 {
        let l = 2 + a.dessous(6);
        let alph = 2 + a.dessous(3);
        let mot: Vec<u8> = (0..l).map(|_| a.dessous(alph) as u8).collect();
        if racine_primitive(&mot) {
            racines.push(mot);
        }
    }
    for mot in &racines {
        let reference = agent::flux(&mot.repeat(2)).c(&mot.repeat(2));
        for k in 3..=9 {
            let e = mot.repeat(k);
            if agent::flux(&e).c(&e) != reference {
                ech3 += 1;
            }
        }
    }
    println!("3. prolongation ({} motifs, k=2..9) : {ech3} échecs", racines.len());
    echecs += ech3;

    // --- 4. remplacer partout le motif désigné par C change la sortie de même.
    let mut ech4 = 0;
    for mot in &racines {
        let e = mot.repeat(6);
        let c = agent::flux(&e).c(&e);
        if c.is_empty() {
            continue;
        }
        let mut table = [u8::MAX; 256];
        let mut frais = 200u8;
        for &b in &c {
            if table[b as usize] == u8::MAX {
                table[b as usize] = frais;
                frais += 1;
            }
        }
        let mut ep = e.clone();
        let mut i = 0;
        while i + c.len() <= ep.len() {
            if &ep[i..i + c.len()] == &c[..] {
                for k in 0..c.len() {
                    ep[i + k] = table[c[k] as usize];
                }
                i += c.len();
            } else {
                i += 1;
            }
        }
        let cp = agent::flux(&ep).c(&ep);
        let attendu: Vec<u8> = c
            .iter()
            .map(|&b| if table[b as usize] == u8::MAX { b } else { table[b as usize] })
            .collect();
        if cp != attendu {
            ech4 += 1;
        }
    }
    println!("4. substitution du motif : {ech4} échecs");
    echecs += ech4;

    // --- 5. cas courts, affichés, non affirmés : à lire, pas à croire.
    println!("\n5. cas courts (dérivés à la main, non vérifiés par moi) :");
    for e in [
        &b""[..],
        b"a",
        b"ab",
        b"aa",
        b"aaaa",
        b"abab",
        b"abaaba",
        b"ababababababaa",
        b"aaababababababab",
        b"aabaa",
        b"abcabcabc",
    ] {
        let r = agent::flux(e);
        println!(
            "   {:>18} -> C={:<8} expliqués {:>3}  ni {:>3}  lois {:>3}  +{} -{}",
            affiche(e),
            affiche(&r.c(e)),
            r.expliques,
            r.ni,
            r.lois,
            r.justes,
            r.fausses
        );
    }

    println!("\nTOTAL : {echecs} échecs d'assertion");
    if echecs > 0 {
        std::process::exit(1);
    }
}

/// Mesures : ce que le protocole fait vraiment sur du hasard et sur du texte.
/// Aucun filtre à bruit n'est appliqué, et on ne cherche pas à en appliquer.
pub fn stats(graine: u64) {
    println!("n | alphabet | expliqué | pointés | ni | lois | +1 | -1 | silences");
    for &alph in &[2usize, 3, 26] {
        for &n in &[64usize, 256, 1024] {
            let mut a = Alea::new(graine ^ (n as u64) << 8 ^ alph as u64);
            let (mut ex, mut po, mut ni, mut lo, mut j, mut f, mut s) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let reps = 8;
            for _ in 0..reps {
                let e: Vec<u8> = (0..n).map(|_| a.dessous(alph) as u8).collect();
                let r = agent::flux(&e);
                ex += r.expliques as f64 / n as f64;
                po += r.pointes.len() as f64;
                ni += r.ni as f64 / n as f64;
                lo += r.lois as f64;
                j += r.justes as f64;
                f += r.fausses as f64;
                s += r.silences as f64;
            }
            println!(
                "{n:5} | {alph:8} | {:7.1}% | {:7.1} | {:5.1}% | {:6.1} | {:6.1} | {:6.1} | {:6.1}",
                100.0 * ex / reps as f64,
                po / reps as f64,
                100.0 * ni / reps as f64,
                lo / reps as f64,
                j / reps as f64,
                f / reps as f64,
                s / reps as f64
            );
        }
    }
}