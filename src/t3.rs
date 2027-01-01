use crate::abduce;
use crate::multi::{Signature, causes, signature};
use crate::nn::{Policy, Rng};
use crate::percept::Perception;
use std::collections::BTreeSet;

fn residues(x: &[u8]) -> BTreeSet<Vec<u8>> {
    let p = Perception::whole(x);
    causes(&p).iter().map(|c| p.express(&c.residue)).collect()
}

fn read(x: &[u8]) -> Signature {
    signature(&causes(&Perception::whole(x)))
}

fn expected(words: &[&str]) -> BTreeSet<Vec<u8>> {
    words.iter().map(|s| s.as_bytes().to_vec()).collect()
}

/// L'ontologie appliquée directement aux octets : ni Hypothesis, ni réseau.
fn oracle(s: &[u8], out: &mut BTreeSet<Vec<u8>>) {
    let n = s.len();
    let mut reducible = false;
    for d in (2..=n).filter(|d| n % d == 0) {
        if s.chunks(d).all(|c| c.iter().eq(c.iter().rev())) {
            reducible = true;
            let r: Vec<u8> = s.chunks(d).flat_map(|c| &c[..d.div_ceil(2)]).copied().collect();
            oracle(&r, out);
        }
        for l in (1..d).filter(|l| d % l == 0) {
            if s.chunks(d).all(|c| c[l..] == c[..d - l]) {
                reducible = true;
                let r: Vec<u8> = s.chunks(d).flat_map(|c| &c[..l]).copied().collect();
                oracle(&r, out);
            }
        }
    }
    if !reducible {
        out.insert(s.to_vec());
    }
}

fn words(symbols: u8, max: usize) -> Vec<Vec<u8>> {
    let mut layer: Vec<Vec<u8>> = vec![Vec::new()];
    let mut all = Vec::new();
    for _ in 0..max {
        layer = layer
            .iter()
            .flat_map(|w| (b'a'..b'a' + symbols).map(move |c| [w.as_slice(), &[c]].concat()))
            .collect();
        all.extend_from_slice(&layer);
    }
    all
}

pub fn structural(policy: &Policy, untrained: &Policy) -> bool {
    let mut go = true;
    let mut check = |name: &str, ok: bool| {
        println!("  [{}] {name}", if ok { "OK" } else { "KO" });
        go &= ok;
    };
    println!("\nT2.5 : multiplicité des causes");
    // Paires contrastées ; alphabets disjoints et mécanismes différents.
    let pairs: [(&str, &[&str], &str, &str); 4] = [
        ("aabbaa", &["aab", "ab"], "aabbbbaa", "ab"),
        ("qrqqrqqrq", &["qr", "qrqqr"], "qrqqrq", "qr"),
        ("mmmnnnmmm", &["mmmnn", "mmn", "mn"], "mmmnnnooo", "mno"),
        ("xxyyxxxxyyxx", &["xxy", "xy"], "xxyyzzxxyyzz", "xyz"),
    ];
    for (amb, wanted, uni, want) in pairs {
        let (a, u) = (amb.as_bytes(), uni.as_bytes());
        check(
            &format!("{amb} : multiple {wanted:?}"),
            read(a) == Signature::Multiple && residues(a) == expected(wanted),
        );
        check(
            &format!("{uni} : unique {want}"),
            read(u) == Signature::Unique && residues(u) == expected(&[want]),
        );
    }
    for x in ["abcd", "aab"] {
        check(&format!("{x} : irréductible"), read(x.as_bytes()) == Signature::Irreducible);
    }

    use Signature::{Irreducible as I, Multiple as M, Unique as U};
    let mut p = Perception::default();
    let stream: Vec<Signature> = b"aabbaa"
        .iter()
        .map(|&b| {
            p.perceive(b);
            signature(&causes(&p))
        })
        .collect();
    check("flux aabbaa : ∅ 1 ∅ 1 1 ≥2 (conjectures)", stream == [I, U, I, U, U, M]);
    p.complete = true;
    check("puis conclusion ≥2", signature(&causes(&p)) == M);

    let corpus: BTreeSet<Vec<u8>> = words(2, 12).into_iter().chain(words(3, 9)).collect();
    let mut rng = Rng::new(25);
    let (mut exact, mut renamed, mut sound, mut only_ambiguous) = (true, true, true, true);
    let (mut ambiguous, mut disagreements) = (0usize, 0usize);
    for x in &corpus {
        let p = Perception::whole(x);
        let found = causes(&p);
        let got: BTreeSet<Vec<u8>> = found.iter().map(|c| p.express(&c.residue)).collect();
        let mut want = BTreeSet::new();
        oracle(x, &mut want);
        want.remove(x);
        exact &= got == want && got.len() == found.len();

        let q = Perception::whole(&crate::rename(x, &mut rng));
        let other = causes(&q);
        renamed &= found.iter().map(|c| &c.residue).eq(other.iter().map(|c| &c.residue));

        let [a, b] = [policy, untrained].map(|net| abduce::explain(net, &p).output(&p));
        sound &= [&a, &b].iter().all(|o| match o {
            Some(r) => got.contains(r),
            None => got.is_empty(),
        });
        if a != b {
            disagreements += 1;
            only_ambiguous &= got.len() >= 2;
        }
        ambiguous += usize::from(got.len() >= 2);
    }
    check("causes() == oracle (exhaustif)", exact);
    check("renommage : mêmes positions résiduelles", renamed);
    check("explain() rend toujours une des causes", sound);
    check("le réseau ne change la sortie que sur les ambigus", only_ambiguous);
    println!(
        "  mesure : {} mots, {ambiguous} ambigus, entraîné ≠ non entraîné sur {disagreements}",
        corpus.len()
    );
    go
}

fn vocabulary(s: &str) -> BTreeSet<String> {
    s.split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// T3 tel que spécifié, sans aménagement.
pub fn language() -> bool {
    const AMBIGUOUS: [&str; 3] = [
        "La petite brise la glace.",
        "Marie a vu un avocat.",
        "Jean suit un homme avec des jumelles.",
    ];
    const CONTROLS: [&str; 3] = [
        "La petite casse la glace.",
        "Marie a mangé un avocat.",
        "Jean suit un homme à l'aide d'une carte.",
    ];
    const DEFINITIONS: [&str; 2] = [
        "Propos autorisant deux compréhensions distinctes.",
        "Formulation dont le sens reste double.",
    ];
    println!("\nT3 : phrases contrastées et définitions");
    for (role, group) in [
        ("ambiguë", &AMBIGUOUS[..]),
        ("contrôle", &CONTROLS[..]),
        ("définition", &DEFINITIONS[..]),
    ] {
        for s in group {
            let p = Perception::whole(s.as_bytes());
            let view: Vec<usize> = (0..p.len()).collect();
            let tried = abduce::hypotheses(&p, &view).len();
            println!("  {role:<10} {:?}, {tried} hypothèse(s) : {s}", signature(&causes(&p)));
        }
    }
    let disjoint = DEFINITIONS.iter().all(|d| {
        AMBIGUOUS
            .iter()
            .chain(&CONTROLS)
            .all(|s| vocabulary(d).is_disjoint(&vocabulary(s)))
    });
    disjoint
        && AMBIGUOUS
            .iter()
            .chain(&DEFINITIONS)
            .all(|s| read(s.as_bytes()) == Signature::Multiple)
        && CONTROLS.iter().all(|s| read(s.as_bytes()) != Signature::Multiple)
}