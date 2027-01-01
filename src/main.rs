//! T1 : Go/No-go. Zéro dépendance, édition 2024.
//! Critère : bisimulation faible (ε) sur primitifs Position/Égalité.
//! Le programme imprime ses verdicts et retourne 0 (GO) ou 1 (NO-GO).

use phisharp::bisim::{
    certificate, distinguish, finite_traces, partition, show_formula, Formula, Mode, Steps,
};
use phisharp::core::{
    ascent, disjoint_union, fresh, link_act, link_eps, stuttered, Label, Lts, Phase,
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

struct PairAnalysis {
    same: bool,
    blocks: usize,
    witness: Option<Formula>,
    steps: Steps,
    left: usize,
    right: usize,
}

fn analyze_pair(a: &Lts, b: &Lts, mode: Mode) -> Result<PairAnalysis, String> {
    let (union, origins) = disjoint_union(&[a, b]);
    let left = origins[0];
    let right = origins[1];
    let (steps, refinement) = partition(&union, mode);
    let part = refinement.part();
    let blocks = certificate(&steps, part)?;
    let same = part[left] == part[right];
    let witness = distinguish(&steps, &refinement.rounds, left, right);
    Ok(PairAnalysis { same, blocks, witness, steps, left, right })
}

/// Évaluation d'un témoin HML sur la saturée (faible) ou le LTS brut (fort).
/// Termine : la profondeur de la formule décroît strictement à chaque appel.
fn holds(steps: &Steps, s: usize, f: &Formula) -> bool {
    match f {
        Formula::True => true,
        Formula::Diamond(a, sub) => {
            steps[s].iter().any(|&(a2, t)| a2 == *a && holds(steps, t, sub))
        }
        Formula::And(v) => v.iter().all(|g| holds(steps, s, g)),
        Formula::Not(sub) => !holds(steps, s, sub),
    }
}

fn check_equivalent(x: &[u8], y: &[u8]) -> Result<String, String> {
    let a = ascent(x);
    let b = ascent(y);
    let an = analyze_pair(&a, &b, Mode::Weak)?;
    need(an.same, "devrait être bisimilaire (faible)")?;
    need(an.witness.is_none(), "témoin alors que même bloc")?;
    Ok(format!("blocs faibles={}, témoin=aucun", an.blocks))
}

fn check_separated(x: &[u8], y: &[u8]) -> Result<String, String> {
    let a = ascent(x);
    let b = ascent(y);
    let an = analyze_pair(&a, &b, Mode::Weak)?;
    need(!an.same, "devrait être séparé (faible)")?;
    let f = an.witness.clone().ok_or_else(|| "séparé mais aucun témoin HML".to_string())?;
    need(holds(&an.steps, an.left, &f), "témoin non vrai à gauche")?;
    need(!holds(&an.steps, an.right, &f), "témoin non faux à droite")?;
    Ok(format!("blocs faibles={}, témoin={}", an.blocks, show_formula(&f)))
}

fn check_stutter(k: usize) -> Result<String, String> {
    let a = ascent(b"abab");
    let s = stuttered(&a, k);
    let weak = analyze_pair(&a, &s, Mode::Weak)?;
    need(weak.same, "faible devrait identifier le bégaiement")?;
    need(weak.witness.is_none(), "témoin faible inattendu")?;
    let strong = analyze_pair(&a, &s, Mode::Strong)?;
    need(!strong.same, "forte devrait casser le bégaiement")?;
    let f = strong.witness.clone().ok_or_else(|| "forte séparée sans témoin".to_string())?;
    need(holds(&strong.steps, strong.left, &f), "témoin fort non vrai à gauche")?;
    need(!holds(&strong.steps, strong.right, &f), "témoin fort non faux à droite")?;
    Ok(format!(
        "k={k}: faible même bloc (blocs={}), forte séparée (blocs={}), témoin fort={}",
        weak.blocks, strong.blocks, show_formula(&f)
    ))
}

/// Contrôle moteur : traces maximales égales mais bisimulation différente.
/// p : a->(b seulement) | a->(c seulement) ; q : a->(b et c).
fn trace_branching() -> Lts {
    let mut l = Lts::new();
    let p = fresh(&mut l, Phase::Silent);
    let p1 = fresh(&mut l, Phase::Silent);
    let p2 = fresh(&mut l, Phase::Silent);
    let dead = fresh(&mut l, Phase::Silent);
    l.origin = p;
    let a = Label::Residue { at: 0 };
    let b = Label::Residue { at: 1 };
    let c = Label::Residue { at: 2 };
    link_act(&mut l, p, a, p1);
    link_act(&mut l, p, a, p2);
    link_act(&mut l, p1, b, dead);
    link_act(&mut l, p2, c, dead);
    l
}

fn trace_linear() -> Lts {
    let mut l = Lts::new();
    let q = fresh(&mut l, Phase::Silent);
    let q1 = fresh(&mut l, Phase::Silent);
    let dead = fresh(&mut l, Phase::Silent);
    l.origin = q;
    let a = Label::Residue { at: 0 };
    let b = Label::Residue { at: 1 };
    let c = Label::Residue { at: 2 };
    link_act(&mut l, q, a, q1);
    link_act(&mut l, q1, b, dead);
    link_act(&mut l, q1, c, dead);
    l
}

fn check_trace_control() -> Result<String, String> {
    let p = trace_branching();
    let q = trace_linear();
    let tp = finite_traces(&p);
    let tq = finite_traces(&q);
    need(tp.is_some() && tp == tq, "traces maximales devraient coïncider")?;
    let count = tp.map(|set| set.len()).unwrap_or(0);
    let an = analyze_pair(&p, &q, Mode::Weak)?;
    need(!an.same, "faible devrait séparer malgré traces égales")?;
    let f = an.witness.clone().ok_or_else(|| "séparé sans témoin".to_string())?;
    need(holds(&an.steps, an.left, &f), "témoin non vrai à gauche")?;
    need(!holds(&an.steps, an.right, &f), "témoin non faux à droite")?;
    Ok(format!(
        "traces maximales={count} identiques, blocs faibles séparés (blocs={}), témoin={}",
        an.blocks, show_formula(&f)
    ))
}

/// Contrôle moteur : ε-boucle (divergence) ignorée par faible, vue par forte.
fn with_loop() -> Lts {
    let mut l = Lts::new();
    let r = fresh(&mut l, Phase::Silent);
    let dead = fresh(&mut l, Phase::Silent);
    l.origin = r;
    link_eps(&mut l, r, r);
    link_act(&mut l, r, Label::Residue { at: 0 }, dead);
    l
}

fn without_loop() -> Lts {
    let mut l = Lts::new();
    let r = fresh(&mut l, Phase::Silent);
    let dead = fresh(&mut l, Phase::Silent);
    l.origin = r;
    link_act(&mut l, r, Label::Residue { at: 0 }, dead);
    l
}

fn check_eps_loop() -> Result<String, String> {
    let a = with_loop();
    let b = without_loop();
    need(finite_traces(&a).is_none(), "ε-boucle : traces finies non calculables attendues")?;
    let weak = analyze_pair(&a, &b, Mode::Weak)?;
    need(weak.same, "faible ignore la divergence ε (limite assumée)")?;
    let strong = analyze_pair(&a, &b, Mode::Strong)?;
    need(!strong.same, "forte voit la boucle ε")?;
    let f = strong.witness.clone().ok_or_else(|| "forte séparée sans témoin".to_string())?;
    need(holds(&strong.steps, strong.left, &f), "témoin fort non vrai à gauche")?;
    need(!holds(&strong.steps, strong.right, &f), "témoin fort non faux à droite")?;
    Ok(format!(
        "faible même bloc (divergence ignorée), forte séparée, témoin fort={}",
        show_formula(&f)
    ))
}

fn all_bytes(alphabet: usize, n: usize) -> Vec<Vec<u8>> {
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

/// Matrice d'égalité (toutes les paires i<j). Aucune valeur d'octet.
fn equality_key(w: &[u8]) -> Vec<bool> {
    let n = w.len();
    let mut key: Vec<bool> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            key.push(w[i] == w[j]);
        }
    }
    key
}

/// Orbite de renommage injectif : indice de première occurrence (mot restreint).
fn orbit_key(w: &[u8]) -> Vec<usize> {
    let mut first: Vec<Option<usize>> = vec![None; 256];
    let mut next = 0usize;
    let mut key: Vec<usize> = Vec::with_capacity(w.len());
    for &value in w {
        let idx = value as usize;
        let id = match first[idx] {
            Some(v) => v,
            None => {
                let v = next;
                first[idx] = Some(v);
                next += 1;
                v
            }
        };
        key.push(id);
    }
    key
}

fn stirling2(n: usize, k: usize) -> u128 {
    if n == 0 && k == 0 {
        return 1;
    }
    if k == 0 || k > n {
        return 0;
    }
    let mut row: Vec<u128> = vec![0; k + 1];
    row[0] = 1;
    for _ in 1..=n {
        let mut next: Vec<u128> = vec![0; k + 1];
        for j in 1..=k {
            next[j] = row[j - 1] + (j as u128) * row[j];
        }
        row = next;
    }
    row[k]
}

/// Bell(n) plafonné par la taille d'alphabet = partitions en ≤ alphabet blocs.
fn expected_classes(alphabet: usize, n: usize) -> usize {
    let cap = alphabet.min(n);
    let mut total: u128 = 0;
    for k in 0..=cap {
        total += stirling2(n, k);
    }
    total as usize
}

fn distinct_count<T: Ord + Clone>(keys: &[T]) -> usize {
    let set: BTreeSet<T> = keys.iter().cloned().collect();
    set.len()
}

fn sweep_len(alphabet: usize, n: usize) -> Result<String, String> {
    let words = all_bytes(alphabet, n);
    let mut ascents: Vec<Lts> = Vec::with_capacity(words.len());
    let mut eq_keys: Vec<Vec<bool>> = Vec::with_capacity(words.len());
    let mut orbit_keys: Vec<Vec<usize>> = Vec::with_capacity(words.len());
    for w in &words {
        ascents.push(ascent(w));
        eq_keys.push(equality_key(w));
        orbit_keys.push(orbit_key(w));
    }
    let refs: Vec<&Lts> = ascents.iter().collect();
    let (big, origins) = disjoint_union(&refs);
    let (steps, refinement) = partition(&big, Mode::Weak);
    let part = refinement.part();
    let blocks = certificate(&steps, part)?;

    let mut origin_blocks: BTreeSet<usize> = BTreeSet::new();
    for &o in &origins {
        origin_blocks.insert(part[o]);
    }
    let class_count = origin_blocks.len();
    let eq_count = distinct_count(&eq_keys);
    let orbit_count = distinct_count(&orbit_keys);
    let expected = expected_classes(alphabet, n);

    need(class_count == expected, &format!("classes bisim {class_count} != attendu {expected}"))?;
    need(eq_count == expected, &format!("matrices d'égalité {eq_count} != attendu {expected}"))?;
    need(orbit_count == expected, &format!("orbites injectives {orbit_count} != attendu {expected}"))?;
    if alphabet == 2 && n >= 1 {
        need(expected == (1usize << (n - 1)), "formule binaire 2^(n-1) en désaccord avec Stirling plafonné")?;
    }

    for i in 0..words.len() {
        for j in 0..words.len() {
            let same_block = part[origins[i]] == part[origins[j]];
            let same_eq = eq_keys[i] == eq_keys[j];
            let same_orbit = orbit_keys[i] == orbit_keys[j];
            if same_block != same_eq {
                return Err(format!(
                    "bisim faible ≠ matrice d'égalité: {:?} vs {:?}",
                    words[i], words[j]
                ));
            }
            if same_eq != same_orbit {
                return Err(format!(
                    "égalité ≠ orbite injective: {:?} vs {:?}",
                    words[i], words[j]
                ));
            }
        }
    }

    Ok(format!(
        "mots={}, classes={class_count}, attendu={expected}, égalités={eq_count}, orbites={orbit_count}, blocs LTS={blocks}",
        words.len()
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

    t.record("Q quotient abab~cdcd", check_equivalent(b"abab", b"cdcd"));
    t.record("S abab/abba", check_separated(b"abab", b"abba"));
    t.record("S abab/aaaa (renommage non injectif rejeté)", check_separated(b"abab", b"aaaa"));
    t.record("S abba/aaaa", check_separated(b"abba", b"aaaa"));
    t.record("S longueur ababab/abab (sans terme de longueur)", check_separated(b"ababab", b"abab"));
    t.record("ε bégaiement k=1", check_stutter(1));
    t.record("ε bégaiement k=2", check_stutter(2));
    t.record("moteur traces égales ≠ bisim", check_trace_control());
    t.record("moteur ε-boucle (divergence ignorée)", check_eps_loop());

    sweep(2, 5, &mut t);
    sweep(3, 3, &mut t);

    println!("---");
    println!("checks={}, échecs={}", t.done, t.failed.len());
    if t.failed.is_empty() {
        println!("VERDICT: GO");
        ExitCode::SUCCESS
    } else {
        println!("VERDICT: NO-GO");
        for f in &t.failed {
            println!("  - {f}");
        }
        ExitCode::FAILURE
    }
}