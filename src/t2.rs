//! T2 : contrôles et mesure externe. Rien ici n'est lu par l'abduction.
use crate::abduce::{self, Cause};
use crate::code::{self, Symbols};
use crate::nn::{Policy, Rng};
use crate::percept::Perception;

fn emit(p: &Perception, s: Symbols, c: &Cause) -> Vec<bool> {
    let dict = p.express(&code::alphabet(p));
    code::encode(s, &dict, &c.chain, &p.express(&c.residue))
}

fn noise(rng: &mut Rng, alphabet: usize) -> Vec<Vec<u8>> {
    (0..2000)
        .map(|_| (0..8 + rng.below(57)).map(|_| rng.below(alphabet) as u8).collect())
        .collect()
}

pub fn run(policy: &Policy, untrained: &Policy, words: &[Vec<u8>]) -> bool {
    let mut go = true;
    let mut check = |name: &str, ok: bool| {
        println!("  [{}] {name}", if ok { "OK" } else { "KO" });
        go &= ok;
    };
    println!("\nT2 : généralisation, homogénéité, NO-MDL");
    for (input, want) in [
        ("aa", Some("a")),
        ("abab", Some("ab")),
        ("abba", Some("ab")),
        ("aaaa", Some("a")),
        ("aabbcc", Some("abc")),
        ("ababcdcd", Some("abcd")),
        ("abcd", None),
        ("abcab", None),
        ("abcdefghijklmnopab", None),
    ] {
        let p = Perception::whole(input.as_bytes());
        let got = abduce::explain(policy, &p).output(&p);
        let name = format!("{input} -> {}", want.unwrap_or("∅"));
        check(&name, got.as_deref() == want.map(str::as_bytes));
    }

    let mut p = Perception::default();
    let stream: Vec<Option<Vec<u8>>> = b"abcabc"
        .iter()
        .map(|&b| {
            p.perceive(b);
            abduce::explain(policy, &p).output(&p)
        })
        .collect();
    let abc = Some(b"abc".to_vec());
    check(
        "flux abcabc : ∅ ∅ ∅ puis conjecture abc",
        stream == [None, None, None, abc.clone(), abc.clone(), abc],
    );

    let mut rng = Rng::new(72);
    let corpora: [(&str, Vec<Vec<u8>>); 5] = [
        ("exhaustif", words.to_vec()),
        ("ontologie", (0..1000).map(|_| abduce::imagine(&mut rng)).collect()),
        ("bruit-2", noise(&mut rng, 2)),
        ("bruit-4", noise(&mut rng, 4)),
        ("bruit-256", noise(&mut rng, 256)),
    ];
    let (mut exact, mut blind, mut renamed) = (true, true, true);
    println!("Mesure externe (ne décide de rien)");
    for (name, corpus) in &corpora {
        let (mut explained, mut coded, mut raw) = (0usize, 0usize, 0usize);
        let mut no_gain = [0usize; 2];
        for x in corpus {
            let p = Perception::whole(x);
            let c = abduce::explain(policy, &p);
            let copy = Cause { chain: Vec::new(), residue: (0..p.len()).collect(), simulations: 0 };
            explained += usize::from(!c.chain.is_empty());
            for (i, s) in [Symbols::Octet, Symbols::Own].into_iter().enumerate() {
                let (t, r) = (emit(&p, s, &c), emit(&p, s, &copy).len());
                exact &= code::decode(s, &t, p.len()).as_ref() == Some(x);
                no_gain[i] += usize::from(!c.chain.is_empty() && t.len() >= r);
                if i == 0 {
                    coded += t.len();
                    raw += r;
                }
            }
            blind &= abduce::explain(untrained, &p).chain.is_empty() == c.chain.is_empty();
            let y = crate::rename(x, &mut rng);
            renamed &= abduce::explain(policy, &Perception::whole(&y)).chain == c.chain;
        }
        println!(
            "  {name} : {} percepts, expliqués {explained}, sans gain {} (octets) {} (alphabet), (|T|+|I|)/|x| {:.3}",
            corpus.len(),
            no_gain[0],
            no_gain[1],
            coded as f64 / raw as f64,
        );
    }
    check("décodage de (T, I) == x", exact);
    check("irréductibilité indépendante du réseau", blind);
    check("renommage : même T", renamed);
    go
}