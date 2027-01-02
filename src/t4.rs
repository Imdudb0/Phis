use crate::abduce::{self, Hypothesis};
use crate::bisim::{Lts, bisimilar};
use crate::code::{self, Symbols};
use crate::multi::causes;
use crate::nn::{Policy, Rng};
use crate::percept::Perception;

// Générateur avant : il manipule le contenu et n'utilise pas `Hypothesis`.
fn chains(len: usize) -> Vec<Vec<usize>> {
    let mut all: Vec<Vec<usize>> = vec![Vec::new()];
    for b in (2..=len).filter(|b| len % b == 0) {
        let longer: Vec<Vec<usize>> = all
            .iter()
            .filter(|c| c.last().map_or(true, |l| b % l == 0))
            .map(|c| [c.as_slice(), &[b]].concat())
            .collect();
        all.extend(longer);
    }
    all
}

fn turn(unit: &[u8], chain: &[usize]) -> Vec<u8> {
    chain.iter().fold(unit.to_vec(), |w, &b| {
        w.chunks(b).flat_map(|c| c.iter().rev().copied()).collect()
    })
}

fn unfold(x: &[u8], size: usize, unit: usize, fold: bool, times: usize, chain: &[usize]) -> Vec<u8> {
    x.chunks(size)
        .flat_map(|c| {
            let mut out = c.to_vec();
            if fold {
                // times = 2 : pli pair ; times = 3 : pli impair
                for u in c.chunks(unit).rev().skip(times % 2) {
                    out.extend(turn(u, chain));
                }
            } else {
                for j in 1..times {
                    out.extend(if j % 2 == 1 { turn(c, chain) } else { c.to_vec() });
                }
            }
            out
        })
        .collect()
}

fn recovered(policy: &Policy, x: &[u8], inv: &[u8]) -> bool {
    let p = Perception::whole(x);
    let c = abduce::explain(policy, &p);
    let dict = p.express(&code::alphabet(&p));
    let t = code::encode(Symbols::Own, &dict, &c.chain, &p.express(&c.residue));
    !c.chain.is_empty()
        && causes(&p).iter().any(|c| p.express(&c.residue) == inv)
        && code::decode(Symbols::Own, &t, x.len()).as_deref() == Some(x)
}

fn explained(p: &Perception) -> bool {
    let view: Vec<usize> = (0..p.len()).collect();
    abduce::hypotheses(p, &view)
        .into_iter()
        .any(|h| abduce::simulate(p, &view, h))
}

// L'ancienne ontologie : périodicité et palindrome seuls.
fn old(p: &Perception) -> bool {
    let n = p.len();
    let view: Vec<usize> = (0..n).collect();
    let holds = |h: Hypothesis| abduce::simulate(p, &view, h);
    (2..=n).filter(|w| n % w == 0).any(|width| {
        holds(Hypothesis { width, unit: 1, fold: true, twist: 0 })
            || (1..width)
                .filter(|u| width % u == 0)
                .any(|unit| holds(Hypothesis { width, unit, fold: false, twist: 0 }))
    })
}

fn shuffle(v: &mut [u8], rng: &mut Rng) {
    for i in 0..v.len() {
        let j = i + rng.below(v.len() - i);
        v.swap(i, j);
    }
}

fn divisor(n: usize, rng: &mut Rng) -> usize {
    let all: Vec<usize> = (1..=n).filter(|d| n % d == 0).collect();
    all[rng.below(all.len())]
}

pub fn run(policy: &Policy) -> bool {
    let mut go = true;
    let mut check = |name: &str, ok: bool| {
        println!("  [{}] {name}", if ok { "OK" } else { "KO" });
        go &= ok;
    };
    println!("\nT4 : couverture de l'ontologie");

    // 1. Complétude exhaustive à un pas
    let (mut all_found, mut tried) = (true, 0);
    for m in 1..=8 {
        let inv: Vec<u8> = (b'a'..).take(m).collect();
        for size in (1..=m).filter(|s| m % s == 0) {
            for fold in [false, true] {
                for unit in (1..=size).filter(|&u| size % u == 0 && (fold || u == size)) {
                    for chain in chains(unit) {
                        for times in 2..=4 {
                            let odd = fold && times == 3;
                            if (fold && times == 4) || (odd && (!chain.is_empty() || unit == size)) {
                                continue;
                            }
                            let x = unfold(&inv, size, unit, fold, times, &chain);
                            all_found &= recovered(policy, &x, &inv);
                            tried += 1;
                        }
                    }
                }
            }
        }
    }
    check(&format!("{tried} transformations à un pas : I retrouvé et redécodé"), all_found);

    // 2. Compositions
    let mut rng = Rng::new(4);
    let mut table: Vec<u8> = (0..=255).collect();
    let (mut composed, mut n) = (true, 0);
    for _ in 0..500 {
        shuffle(&mut table, &mut rng);
        let inv = table[..2 + rng.below(3)].to_vec();
        let mut x = inv.clone();
        for _ in 0..1 + rng.below(3) {
            let size = divisor(x.len(), &mut rng);
            let fold = rng.below(2) == 1;
            let unit = if fold { divisor(size, &mut rng) } else { size };
            let all = chains(unit);
            let chain = &all[rng.below(all.len())];
            let times = if fold && (!chain.is_empty() || unit == size) {
                2
            } else {
                2 + rng.below(2)
            };
            let next = unfold(&x, size, unit, fold, times, chain);
            if next.len() <= 36 {
                x = next;
            }
        }
        if x.len() > inv.len() {
            composed &= recovered(policy, &x, &inv);
            n += 1;
        }
    }
    check(&format!("{n} compositions : I retrouvé et redécodé"), composed);

    // 3. L'écart comblé
    for (x, want) in [
        ("abbaab", "ab"),
        ("abccbaabc", "abc"),
        ("abcdab", "abcd"),
        ("abcdcdab", "abcd"),
        ("abcdbadc", "abcd"),
    ] {
        let p = Perception::whole(x.as_bytes());
        let got: Vec<Vec<u8>> = causes(&p).iter().map(|c| p.express(&c.residue)).collect();
        check(&format!("{x} -> {want} (avant : ∅)"), !old(&p) && got == [want.as_bytes()]);
    }

    // 4. Non-vacuité : le gain ne doit pas venir du hasard
    for alphabet in [2, 4, 256] {
        let (mut before, mut after) = (0usize, 0usize);
        for _ in 0..2000 {
            let x: Vec<u8> = (0..8 + rng.below(57)).map(|_| rng.below(alphabet) as u8).collect();
            let p = Perception::whole(&x);
            before += usize::from(old(&p));
            after += usize::from(explained(&p));
        }
        println!("  bruit-{alphabet} : expliqués {before} -> {after} / 2000");
        check(&format!("bruit-{alphabet} : surplus <= 2 %"), after - before <= 40);
    }

    // 5. Perception non engendrée par l'ontologie
    let files: [&[u8]; 4] = [
        include_bytes!("abduce.rs"),
        include_bytes!("ask.rs"),
        include_bytes!("memory.rs"),
        include_bytes!("nn.rs"),
    ];
    let real = files.concat();
    let mut mixed = real.clone();
    shuffle(&mut mixed, &mut rng);
    let (mut hits, mut chance) = (0, 0);
    for len in [2, 4, 8, 16] {
        let count = |data: &[u8]| {
            data.windows(len)
                .filter(|w| explained(&Perception::whole(w)))
                .count()
        };
        let (r, c) = (count(&real), count(&mixed));
        let total = (real.len() - len + 1) as f32;
        println!(
            "  fenêtres de {len:>2} : réel {:.2} % | mélangé {:.2} %",
            100.0 * r as f32 / total,
            100.0 * c as f32 / total
        );
        hits += r;
        chance += c;
    }
    check("réel réductible plus souvent que son mélange", hits > chance);

    // 6. Limites venant de la spec (attendues)
    let lts = |s: &[u8]| Lts::of(policy, s);
    check(
        "limite : abcdef indiscernable de qzkwpm",
        bisimilar(&lts(b"abcdef"), &lts(b"qzkwpm"), 1e-5),
    );
    for x in ["a1b1c1", "abababxy"] {
        check(
            &format!("limite : {x} irréductible"),
            causes(&Perception::whole(x.as_bytes())).is_empty(),
        );
    }
    go
}