use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use phisharp::Model;
use phisharp::learn::{self, Config};
use phisharp::memory::Memory;
use phisharp::net::Rng;

const USAGE: &str = "\
usage : train [options]
  --out PATH   modèle écrit                                      (out/sharp.phis)
  --length N   mémoire : lignes abduites d'un coup, de 4 à 512   (16)
  --width N    mémoire : octets par ligne, de 6 à 512            (24)
  --rounds N   tours d'apprentissage                             (1500)
  --batch N    effets par tour                                   (8)
  --lr X       pas d'apprentissage                               (0.002)
  --seed N     graine dont découle tout le hasard                (1)
  --max-h N    lignes des effets d'entraînement, de 4 à --length (14)
  --max-w N    octets par ligne, de 6 à --width                  (20)
  --eval N     effets inédits pour l'épreuve, 0 pour la passer   (200)
  --every N    un compte rendu tous les N tours                  (rounds/40)";

/// Les poids initiaux et l'épreuve tirent leur hasard de la graine par dérivation, pour ne
/// pas rejouer le flux de l'entraînement.
const INIT: u64 = 0x1B87_3593_CC9E_2D51;
const TEST: u64 = 0xE654_6B64_85EB_CA6B;

fn derive(seed: u64, salt: u64) -> u64 {
    Rng::new(seed ^ salt).next_u64()
}

struct Options {
    out: PathBuf,
    memory: Memory,
    cfg: Config,
    eval: usize,
    ood: usize,
    every: usize,
}

fn number<T: FromStr>(flag: &str, value: &OsStr) -> Result<T, String> {
    value
        .to_str()
        .and_then(|text| text.parse::<T>().ok())
        .ok_or_else(|| format!("{flag} : valeur illisible {value:?}"))
}

fn parse(args: &[OsString]) -> Result<Options, String> {
    let base = Config::default();
    let mut cfg = base.clone();
    let mut out = PathBuf::from("out/sharp.phis");
    let (mut length, mut width) = (16usize, 24usize);
    let (mut max_h, mut max_w): (Option<usize>, Option<usize>) = (None, None);
    let (mut eval, mut every, mut ood) = (200usize, None::<usize>, 100usize);

    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let name = flag.to_str().ok_or("option illisible")?;
        let value = it.next().ok_or_else(|| format!("{name} attend une valeur"))?;
        match name {
            "--out" => out = PathBuf::from(value),
            "--length" => length = number(name, value)?,
            "--width" => width = number(name, value)?,
            "--rounds" => cfg.rounds = number(name, value)?,
            "--batch" => cfg.batch = number(name, value)?,
            "--lr" => cfg.lr = number(name, value)?,
            "--seed" => cfg.seed = number(name, value)?,
            "--max-h" => max_h = Some(number(name, value)?),
            "--max-w" => max_w = Some(number(name, value)?),
            "--eval" => eval = number(name, value)?,
            "--ood" => ood = number(name, value)?,
            "--every" => every = Some(number(name, value)?),
            _ => return Err(format!("option inconnue : {name}")),
        }
    }

    let memory = Memory::new(length, width)
        .ok_or("la mémoire demande --length de 4 à 512 et --width de 6 à 512")?;
    cfg.max_h = max_h.unwrap_or(base.max_h.min(memory.length));
    cfg.max_w = max_w.unwrap_or(base.max_w.min(memory.width));
    if !(4..=memory.length).contains(&cfg.max_h) {
        return Err(format!("--max-h va de 4 à la longueur de la mémoire ({})", memory.length));
    }
    if !(6..=memory.width).contains(&cfg.max_w) {
        return Err(format!("--max-w va de 6 à la largeur de la mémoire ({})", memory.width));
    }
    if cfg.rounds == 0 || cfg.batch == 0 {
        return Err("--rounds et --batch doivent être positifs".into());
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err("--lr doit être un nombre positif".into());
    }
    let every = every.unwrap_or((cfg.rounds / 40).max(1));
    if every == 0 {
        return Err("--every doit être positif".into());
    }
    Ok(Options { out, memory, cfg, eval, ood, every })
}

fn run(o: &Options) -> Result<(), String> {
    let cfg = &o.cfg;
    let mut model = Model::new(o.memory, derive(cfg.seed, INIT));
    let test = derive(cfg.seed, TEST);

    // Le chemin est éprouvé avant l'apprentissage, pas après.
    let probe = o.out.with_extension("part");
    model.save(&probe).map_err(|e| format!("{} : {e}", probe.display()))?;
    let _ = fs::remove_file(&probe);

    println!(
        "mémoire {} × {} · {} tours de {} effets d'au plus {} × {} · pas {} · graine {}",
        o.memory.length, o.memory.width, cfg.rounds, cfg.batch, cfg.max_h, cfg.max_w, cfg.lr,
        cfg.seed
    );
    if o.eval > 0 {
        println!("avant l'apprentissage\n{}", learn::evaluate(&model, o.eval, cfg, test));
    }

    let start = Instant::now();
    learn::train(&mut model, cfg, |p| {
        if p.round % o.every == 0 || p.round == p.rounds {
            println!("{p} · {:.0} s", start.elapsed().as_secs_f32());
        }
    });

    model.save(&o.out).map_err(|e| format!("{} : {e}", o.out.display()))?;
    println!("modèle écrit : {}", o.out.display());
    if o.eval > 0 {
        println!("après l'apprentissage\n{}", learn::evaluate(&model, o.eval, cfg, test));
    }
    if o.ood > 0 {
        let big = Config {
            min_h: cfg.max_h + 1,
            min_w: cfg.max_w + 1,
            max_h: cfg.max_h * 2,
            max_w: cfg.max_w * 2,
            ..cfg.clone()
        };
        println!(
            "hors distribution : grilles de {} × {} à {} × {}\n{}",
            big.min_h, big.min_w, big.max_h, big.max_w,
            learn::evaluate(&model, o.ood, &big, test)
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.iter().any(|a| matches!(a.to_str(), Some("--help" | "-h"))) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let options = match parse(&args) {
        Ok(options) => options,
        Err(e) => {
            eprintln!("train : {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("train : {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<OsString> {
        list.iter().map(|s| OsString::from(*s)).collect()
    }

    #[test]
    fn the_defaults_agree_with_each_other() {
        let o = parse(&[]).unwrap();
        assert_eq!((o.memory.length, o.memory.width), (16, 24));
        assert_eq!((o.cfg.max_h, o.cfg.max_w), (14, 20));
        assert_eq!(o.out, PathBuf::from("out/sharp.phis"));
        assert_eq!(o.every, 37);
    }

    #[test]
    fn a_small_memory_brings_the_training_effects_down_with_it() {
        let o = parse(&args(&["--length", "8", "--width", "12"])).unwrap();
        assert_eq!((o.cfg.max_h, o.cfg.max_w), (8, 12));
    }

    #[test]
    fn what_makes_no_sense_is_refused() {
        let refused: &[&[&str]] = &[
            &["--length", "3"],
            &["--width", "513"],
            &["--max-h", "40"],
            &["--max-w", "5"],
            &["--rounds", "0"],
            &["--batch", "0"],
            &["--lr", "nan"],
            &["--lr", "-1"],
            &["--every", "0"],
            &["--rounds", "mille"],
            &["--rounds"],
            &["--vitesse", "2"],
        ];
        for case in refused {
            assert!(parse(&args(case)).is_err(), "{case:?}");
        }
    }

    #[test]
    fn a_model_is_trained_written_and_read_back() {
        let dir = env::temp_dir().join(format!("phisharp-train-{}", std::process::id()));
        let out = dir.join("sharp.phis");
        let o = parse(&args(&[
            "--out",
            out.to_str().unwrap(),
            "--length",
            "8",
            "--width",
            "12",
            "--rounds",
            "2",
            "--batch",
            "2",
            "--eval",
            "2",
        ]))
        .unwrap();
        run(&o).unwrap();
        let model = Model::load(&out).unwrap();
        assert_eq!((model.memory.length, model.memory.width), (8, 12));
        fs::remove_dir_all(&dir).unwrap();
    }
}