//! Apprend uniquement la procédure, sur des effets qu'il engendre lui-même.
use phisharp::abduce::{abduce, features};
use phisharp::memory::Memory;
use phisharp::net::{Net, Rng};
use phisharp::option;
use std::{path::Path, process::ExitCode};

/// Une cause au hasard produit un effet. source[t] = 0 (cause) ou d (effet de t-d).
fn episode(rng: &mut Rng) -> (Vec<u8>, Vec<usize>) {
    let alphabet = 8 + rng.below(40);
    let len = 6 + rng.below(58);
    let mut x: Vec<u8> = Vec::with_capacity(len);
    let mut source = Vec::with_capacity(len);
    while x.len() < len {
        let t = x.len();
        if t > 0 && len - t >= 2 && rng.below(6) == 0 {
            let d = 1 + rng.below(t);
            let wanted = if rng.below(2) == 0 { len } else { 2 + rng.below(8) };
            for _ in 0..wanted.min(len - t) {
                let byte = x[x.len() - d];
                x.push(byte);
                source.push(d);
            }
        } else {
            x.push(rng.below(alphabet) as u8);
            source.push(0);
        }
    }
    (x, source)
}

fn main() -> ExitCode {
    const EPISODES: usize = 40_000;
    let Some(out) = option("--out") else {
        eprintln!("usage: learn --out <modele.phis>");
        return ExitCode::FAILURE;
    };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut net = Net::random(&mut rng);
    for e in 0..EPISODES {
        let rate = 0.005 + 0.05 * (1.0 - e as f32 / EPISODES as f32);
        let (x, source) = episode(&mut rng);
        let mut memory = Memory::new(&x);
        let mut previous = 0;
        for (t, &s) in source.iter().enumerate() {
            memory.step(t);
            for d in 1..=t {
                let run = memory.run(d);
                // Une autre explication aussi forte n'est ni vraie ni fausse.
                if run == 0 || (s != 0 && d != s && run >= memory.run(s)) {
                    continue;
                }
                let target = if d == s { 1.0 } else { 0.0 };
                net.learn(&features(&memory, t, d, previous), target, rate);
            }
            previous = s;
        }
    }
    if let Err(e) = net.save(Path::new(&out)) {
        eprintln!("{out}: {e}");
        return ExitCode::FAILURE;
    }
    let check = abduce(b"abababab", &net).cause;
    eprintln!("contrôle : abababab -> {}", String::from_utf8_lossy(&check));
    ExitCode::SUCCESS
}