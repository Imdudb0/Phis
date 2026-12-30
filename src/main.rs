mod engine;
mod model;
mod primitives;
mod train;

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process;
use engine::abduce;
use model::PhisharpModel;
use train::{TrainConfig, eval_model, train_model};

fn print_usage() {
    let _ = writeln!(
        io::stderr(),
        "Usage:\n  \
         phisharp ask --model <out/sharp.phis> --file <perceived.eff> [--inspect]\n  \
         phisharp train --out <out/sharp.phis> [--steps <N>] [--seed <S>] [--lr <F>]\n  \
         phisharp eval --model <out/sharp.phis> [--seed <S>]"
    );
}

fn require_arg(args: &[String], idx: usize, flag: &str) -> Result<String, String> {
    args.get(idx + 1)
        .cloned()
        .ok_or_else(|| format!("argument manquant pour {flag}"))
}

fn fmt_delim(b: Option<u8>) -> String {
    match b {
        Some(v) => format!("0x{v:02X}"),
        None => "-".to_string(),
    }
}

fn run_ask(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut file_path: Option<String> = None;
    let mut inspect = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_path = Some(require_arg(args, i, "--model")?);
                i += 2;
            }
            "--file" => {
                file_path = Some(require_arg(args, i, "--file")?);
                i += 2;
            }
            "--inspect" => {
                inspect = true;
                i += 1;
            }
            other => return Err(format!("option inconnue pour ask: {other}")),
        }
    }
    let model_path = model_path.ok_or_else(|| "--model est requis".to_string())?;
    let file_path = file_path.ok_or_else(|| "--file est requis".to_string())?;
    let model = PhisharpModel::load(Path::new(&model_path))?;
    let perception_bytes = fs::read(&file_path)
        .map_err(|e| format!("impossible de lire '{file_path}': {e}"))?;
    let result = abduce(&model, &perception_bytes);
    let out_slice = &perception_bytes[result.start..result.end];
    if cfg!(debug_assertions) {
        let mut present = [false; 256];
        for &b in &perception_bytes {
            present[b as usize] = true;
        }
        for &b in out_slice {
            debug_assert!(present[b as usize], "octet hors perception detecte");
        }
    }
    if inspect {
        let _ = writeln!(
            io::stderr(),
            "[phisharp] T={} span=[{}..{}] ({}B) conf={:.4} units={} cands={} max_c_ext_n={:.3} multi={:.3} conv={:.3} delims=(rec:{},fld:{},wrd:{}) query_span={:?}",
            perception_bytes.len(),
            result.start,
            result.end,
            out_slice.len(),
            result.confidence,
            result.n_units,
            result.n_candidates,
            result.mode_gen,
            result.mode_rel,
            result.mode_conv,
            fmt_delim(result.delims.0),
            fmt_delim(result.delims.1),
            fmt_delim(result.delims.2),
            result.query_span
        );
    }
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(out_slice)
        .map_err(|e| format!("ecriture stdout impossible: {e}"))?;
    stdout
        .flush()
        .map_err(|e| format!("flush stdout impossible: {e}"))?;
    Ok(())
}

fn run_train(args: &[String]) -> Result<(), String> {
    let mut out_path: Option<String> = None;
    let mut steps: usize = 1500;
    let mut seed: u64 = 0x50_48_49_53_48_41_52_50;
    let mut lr: f32 = 0.004;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                out_path = Some(require_arg(args, i, "--out")?);
                i += 2;
            }
            "--steps" => {
                let s = require_arg(args, i, "--steps")?;
                steps = s
                    .parse::<usize>()
                    .map_err(|e| format!("--steps invalide '{s}': {e}"))?;
                i += 2;
            }
            "--seed" => {
                let s = require_arg(args, i, "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("--seed invalide '{s}': {e}"))?;
                i += 2;
            }
            "--lr" => {
                let s = require_arg(args, i, "--lr")?;
                lr = s
                    .parse::<f32>()
                    .map_err(|e| format!("--lr invalide '{s}': {e}"))?;
                i += 2;
            }
            other => return Err(format!("option inconnue pour train: {other}")),
        }
    }
    let out_path = out_path.ok_or_else(|| "--out est requis".to_string())?;
    if steps == 0 {
        return Err("--steps doit etre >= 1".to_string());
    }
    if !(lr.is_finite() && lr > 0.0) {
        return Err("--lr doit etre > 0 et fini".to_string());
    }
    let cfg = TrainConfig { steps, seed, lr };
    let model = train_model(&cfg);
    model.save(Path::new(&out_path))?;
    let _ = writeln!(
        io::stderr(),
        "[phisharp] modele procedural sauvegarde: {out_path} ({} parametres)",
        model.param_count()
    );
    Ok(())
}

fn run_eval(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut seed: u64 = 1337;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_path = Some(require_arg(args, i, "--model")?);
                i += 2;
            }
            "--seed" => {
                let s = require_arg(args, i, "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("--seed invalide '{s}': {e}"))?;
                i += 2;
            }
            other => return Err(format!("option inconnue pour eval: {other}")),
        }
    }
    let model_path = model_path.ok_or_else(|| "--model est requis".to_string())?;
    let model = PhisharpModel::load(Path::new(&model_path))?;
    eval_model(&model, seed);
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(1);
    }
    let res = match args[0].as_str() {
        "ask" => run_ask(&args[1..]),
        "train" => run_train(&args[1..]),
        "eval" => run_eval(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("commande inconnue: {other}")),
    };
    if let Err(err) = res {
        let _ = writeln!(io::stderr(), "[phisharp] erreur: {err}");
        print_usage();
        process::exit(1);
    }
}