use crate::abduce;
use crate::multi::{Signature, causes, signature};
use crate::nn::{Policy, Rng};
use crate::percept::Perception;
use crate::ask::{Answer, ask};
use std::collections::{BTreeMap, BTreeSet};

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

fn nested(len: usize) -> Vec<Vec<usize>> {
    let mut all: Vec<(Vec<usize>, usize)> = vec![((0..len).collect(), 1)];
    for b in (2..=len).filter(|b| len % b == 0) {
        let longer: Vec<(Vec<usize>, usize)> = all
            .iter()
            .filter(|(_, last)| b % last == 0)
            .map(|(p, _)| (p.chunks(b).flat_map(|c| c.iter().rev().copied()).collect(), b))
            .collect();
        all.extend(longer);
    }
    all.into_iter().map(|(p, _)| p).collect()
}

fn oracle(s: &[u8], out: &mut BTreeSet<Vec<u8>>) {
    let n = s.len();
    let mut reducible = false;
    for d in (2..=n).filter(|d| n % d == 0) {
        for l in (1..d).filter(|l| d % l == 0) {
            let units = d / l;
            for phi in nested(l) {
                // translation : chaque unité est l'image de la précédente
                if s.chunks(d).all(|c| {
                    let u: Vec<&[u8]> = c.chunks(l).collect();
                    u.windows(2).all(|w| (0..l).all(|r| w[1][r] == w[0][phi[r]]))
                }) {
                    reducible = true;
                    let res: Vec<u8> = s.chunks(d).flat_map(|c| &c[..l]).copied().collect();
                    oracle(&res, out);
                }
                // pli : unités lues en sens inverse
                if s.chunks(d).all(|c| {
                    let u: Vec<&[u8]> = c.chunks(l).collect();
                    (0..units).all(|j| (0..l).all(|r| u[j][r] == u[units - 1 - j][phi[r]]))
                }) {
                    reducible = true;
                    let keep: Vec<usize> = (0..d)
                        .filter(|&i| (units - 1 - i / l) * l + phi[i % l] >= i)
                        .collect();
                    let res: Vec<u8> = s
                        .chunks(d)
                        .flat_map(|c| keep.iter().map(move |&i| c[i]))
                        .collect();
                    oracle(&res, out);
                }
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

/// `perceived.eff`. 1er enregistrement : les séparateurs. Séparateur en tête : ostension
/// (nom, percepts). Sinon : définition. Après la ligne vide : les effets à expliquer.
const LEXICON: &str = r" .
PH SN V_CASSER OBJET
PH FROID CLIT V_GLACER
PH NPR AUX V_VOIR DET VISIBLE
PH NPR AUX V_MANGER DET ALIMENT
PH NPR V_SUIVRE CIBLE
PH NPR V_SUIVRE CIBLE MOYEN
CIBLE SN
CIBLE SN MUNI
SN DET PERSONNE
FROID DET VENT
FROID DET ADJ VENT
OBJET DET MATIERE
VISIBLE PERSONNE
VISIBLE ALIMENT
VISIBLE LIEU
MUNI PREP DET OPTIQUE
MOYEN PREP DET OPTIQUE
MOYEN LOC AIDE DE DOCUMENT
DET La
DET la
DET un
DET des
CLIT la
ADJ petite de faible taille
PERSONNE petite fillette
PERSONNE avocat juriste qui défend en justice
PERSONNE homme adulte de sexe masculin
V_CASSER brise met en pièces
V_CASSER casse met en pièces
V_GLACER glace refroidit vivement
V_VOIR vu perçu par les yeux
V_MANGER mangé avalé comme nourriture
V_SUIVRE suit marche derrière
VENT brise vent léger
MATIERE glace eau gelée
MATIERE vitre panneau de verre
LIEU casse dépôt de véhicules hors d'usage
ALIMENT avocat fruit vert à gros noyau
ALIMENT melon fruit rond et sucré
NPR Marie
NPR Jean
AUX a
PREP avec
LOC à
AIDE l'aide
DE d'une
OPTIQUE jumelles instrument à deux lunettes
DOCUMENT carte plan dessiné d'un lieu
 ambigu aabbaa
 net abab
 opaque abcd
 synonyme abab abba
ambigu Propos autorisant deux compréhensions distinctes.
ambigu Formulation dont le sens reste double.
net Énoncé n'admettant qu'une lecture.
opaque Suite que rien ne permet de saisir.
synonyme Tournures différentes pour une seule idée.

";

fn perceived(lexicon: &str, effects: &[&str]) -> Vec<u8> {
    let mut file = lexicon.as_bytes().to_vec();
    for effect in effects {
        file.extend(effect.bytes().chain([b'\n']));
    }
    file
}

fn ask_on(lexicon: &str, effects: &[&str]) -> Answer {
    ask(&Perception::whole(&perceived(lexicon, effects)))
}

fn texts(lines: &[&str]) -> Vec<Vec<u8>> {
    lines.iter().map(|s| s.as_bytes().to_vec()).collect()
}

/// Oracle indépendant de `ask` : engendre de haut en bas tous les effets et leurs causes.
fn generate(lexicon: &str) -> BTreeMap<String, BTreeSet<String>> {
    fn expand(head: &str, defs: &[Vec<&str>]) -> Vec<(Vec<String>, String)> {
        let mut out = Vec::new();
        for d in defs.iter().filter(|d| d[0] == head) {
            if !defs.iter().any(|e| e[0] == d[1]) {
                let sense = if d.len() > 2 { d[2..].join(" ") } else { d[1].to_string() };
                out.push((vec![d[1].to_string()], format!("({head} {sense})")));
                continue;
            }
            let mut partial: Vec<(Vec<String>, String)> = vec![(Vec::new(), format!("({head}"))];
            for part in &d[1..] {
                let choices = expand(part, defs);
                partial = partial
                    .iter()
                    .flat_map(|(w, t)| {
                        choices
                            .iter()
                            .map(move |(v, u)| ([w.as_slice(), v].concat(), format!("{t}{u}")))
                    })
                    .collect();
            }
            out.extend(partial.into_iter().map(|(w, t)| (w, t + ")")));
        }
        out
    }
    let mut lines = lexicon.lines();
    let marks = lines.next().unwrap_or_default();
    let defs: Vec<Vec<&str>> = lines
        .take_while(|l| !l.is_empty())
        .filter(|l| !l.starts_with(|c: char| marks.contains(c)))
        .map(|l| {
            l.split(|c: char| marks.contains(c))
                .filter(|w| !w.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|d| d.len() > 1)
        .collect();
    let mut all: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for root in defs.iter().map(|d| d[0]).collect::<BTreeSet<_>>() {
        if defs.iter().all(|d| d.len() != 2 || d[1] != root) {
            for (words, tree) in expand(root, &defs) {
                all.entry(words.join(" ")).or_default().insert(tree);
            }
        }
    }
    all
}

pub fn language() -> bool {
    const AMBIGU: [&str; 2] = [
        "Propos autorisant deux compréhensions distinctes.",
        "Formulation dont le sens reste double.",
    ];
    const NET: [&str; 1] = ["Énoncé n'admettant qu'une lecture."];
    const OPAQUE: [&str; 1] = ["Suite que rien ne permet de saisir."];
    const SYNONYME: [&str; 1] = ["Tournures différentes pour une seule idée."];
    let cases: [(&[&str], &[&str]); 9] = [
        (&["La petite brise la glace."], &AMBIGU),
        (&["Marie a vu un avocat."], &AMBIGU),
        (&["Jean suit un homme avec des jumelles."], &AMBIGU),
        (&["La petite casse la glace."], &NET),
        (&["Marie a mangé un avocat."], &NET),
        (&["Jean suit un homme à l'aide d'une carte."], &NET),
        (&["La glace brise petite la."], &OPAQUE),
        (&["La petite brise la vitre.", "La petite casse la vitre."], &SYNONYME),
        (&["La petite casse la vitre.", "La petite casse la glace."], &[]),
    ];
    let mut go = true;
    let mut check = |name: &str, ok: bool| {
        println!("  [{}] {name}", if ok { "OK" } else { "KO" });
        go &= ok;
    };
    println!("\nT3 : notions ancrées par bisimulation");
    let mut rng = Rng::new(3);
    let mut invariant = true;
    for (effects, want) in cases {
        let got = ask_on(LEXICON, effects).definitions;
        check(&format!("{effects:?} -> {want:?}"), got == texts(want));
        // Aucun octet n'a de sens en soi : on renomme tout, délimiteurs compris.
        let file = perceived(LEXICON, effects);
        let renamed = crate::rename(&[file.as_slice(), &got.concat()].concat(), &mut rng);
        let (file2, got2) = renamed.split_at(file.len());
        invariant &= ask(&Perception::whole(file2)).definitions.concat() == got2;
    }
    check("octets renommés => même réponse, renommée", invariant);
    let disjoint = cases.iter().filter(|(_, want)| *want == AMBIGU).all(|(effects, _)| {
        AMBIGU
            .iter()
            .all(|d| effects.iter().all(|s| vocabulary(d).is_disjoint(&vocabulary(s))))
    });
    check("phrases ambiguës et définitions : aucun mot commun", disjoint);
    // Tous les effets du lexique, contre l'oracle.
    let base = Perception::whole(LEXICON.as_bytes());
    let all = generate(LEXICON);
    let mut ambiguous = 0;
    let exact = all.iter().all(|(effect, trees)| {
        let mut p = base.clone();
        effect.bytes().chain([b'\n']).for_each(|b| p.perceive(b));
        p.complete = true;
        let answer = ask(&p);
        ambiguous += usize::from(trees.len() >= 2);
        let want: &[&str] = if trees.len() >= 2 { &AMBIGU } else { &NET };
        answer.causes[0].len() == trees.len() && answer.definitions == texts(want)
    });
    check(&format!("{} effets ({ambiguous} ambigus) == oracle", all.len()), exact);
    // Ablations : la réponse est causée par ce qui est perçu.
    let one: &[&str] = &["La petite brise la glace."];
    let without = |line: &str| ask_on(&LEXICON.replace(line, ""), one).definitions;
    check(
        "sans le sens « vent » : plus d'ambiguïté",
        without("VENT brise vent léger\n") == texts(&NET),
    );
    check("sans l'ostension : aucun lien", without(" ambigu aabbaa\n").is_empty());
    let swapped = LEXICON
        .replace(" ambigu aabbaa\n", " ambigu abab\n")
        .replace(" net abab\n", " net aabbaa\n");
    check(
        "ostensions échangées : le lien suit l'opération, pas le mot",
        ask_on(&swapped, one).definitions == texts(&NET),
    );
    println!("Auto-explication : {one:?}");
    for cause in ask_on(LEXICON, one).causes.concat() {
        println!("  {}", String::from_utf8_lossy(&cause));
    }
    go
}