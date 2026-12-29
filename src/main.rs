#![forbid(unsafe_code)]
//! Phisharp — partie 1 : protocole figé, ℛ, vie d'une loi, `ask`.
//! Aucun poids appris ici : la recherche tient la place des poids, et c'est dit.

mod agent;
mod essais;
mod moule;
mod vue;

use std::io::{Read, Write};

const MAGIE: &[u8; 4] = b"PHIS";
const VERSION: u32 = 1;

fn aide() -> ! {
    eprintln!(
        "phisharp — partie 1 (protocole seul, aucun poids appris)\n\
         \n\
         ask --model out/sharp.phis --file perceived.eff [--trace]\n\
         init --model out/sharp.phis\n\
         essais\n\
         stats [--graine N]\n\
         voir --file F\n\
         \n\
         `ask` écrit C sur stdout, rien d'autre. Les diagnostics vont sur stderr."
    );
    std::process::exit(2)
}

fn lire(chemin: &str) -> Vec<u8> {
    let mut e = Vec::new();
    match std::fs::File::open(chemin) {
        Ok(mut f) => {
            if let Err(x) = f.read_to_end(&mut e) {
                eprintln!("phisharp: lecture de {chemin}: {x}");
                std::process::exit(1);
            }
        }
        Err(x) => {
            eprintln!("phisharp: ouverture de {chemin}: {x}");
            std::process::exit(1);
        }
    }
    e
}

fn verifier_model(chemin: &str) {
    let m = lire(chemin);
    if m.len() < 12 || &m[..4] != MAGIE {
        eprintln!("phisharp: {chemin} n'est pas un modèle phisharp");
        std::process::exit(1);
    }
    let v = u32::from_le_bytes([m[4], m[5], m[6], m[7]]);
    let drapeaux = u32::from_le_bytes([m[8], m[9], m[10], m[11]]);
    if v != VERSION {
        eprintln!("phisharp: version de modèle {v}, attendu {VERSION}");
        std::process::exit(1);
    }
    if drapeaux != 0 {
        eprintln!("phisharp: ce modèle annonce des poids ; la partie 1 ne sait pas les lire.");
        std::process::exit(1);
    }
    eprintln!("phisharp: modèle protocole-seul, aucun poids. La procédure n'est pas apprise.");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("aide");
    let opt = |nom: &str| -> Option<String> {
        args.iter()
            .position(|a| a == nom)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let drapeau = |nom: &str| args.iter().any(|a| a == nom);

    match cmd {
        "init" => {
            let chemin = opt("--model").unwrap_or_else(|| aide());
            let mut m = Vec::new();
            m.extend_from_slice(MAGIE);
            m.extend_from_slice(&VERSION.to_le_bytes());
            m.extend_from_slice(&0u32.to_le_bytes()); // 0 : aucun poids
            if let Some(p) = std::path::Path::new(&chemin).parent() {
                let _ = std::fs::create_dir_all(p);
            }
            if let Err(x) = std::fs::write(&chemin, &m) {
                eprintln!("phisharp: écriture de {chemin}: {x}");
                std::process::exit(1);
            }
            eprintln!("phisharp: {chemin} écrit (protocole seul).");
        }
        "ask" => {
            let chemin = opt("--file").unwrap_or_else(|| aide());
            match opt("--model") {
                Some(m) => verifier_model(&m),
                None => eprintln!("phisharp: aucun --model : protocole seul, aucun poids appris."),
            }
            let e = lire(&chemin);
            let r = agent::flux(&e);
            if drapeau("--trace") {
                eprintln!("{}", r.detail(&e));
            }
            let out = std::io::stdout();
            let mut out = out.lock();
            if let Err(x) = out.write_all(&r.c(&e)).and_then(|_| out.flush()) {
                eprintln!("phisharp: écriture: {x}");
                std::process::exit(1);
            }
        }
        "voir" => {
            let chemin = opt("--file").unwrap_or_else(|| aide());
            let e = lire(&chemin);
            let r = agent::flux(&e);
            println!("{}", r.detail(&e));
        }
        "essais" => essais::tous(),
        "stats" => {
            let g: u64 = opt("--graine").and_then(|s| s.parse().ok()).unwrap_or(1);
            essais::stats(g);
        }
        _ => aide(),
    }
}