//! CLI strict : `ask --model out/sharp.phis --file perceived.eff` (§29.1, §29.4).
//!
//! Codes de retour :
//! - 0  : ETABLIE
//! - 10 : CONJECTURE
//! - 11 : BOT
//! - 2  : fichier vide (hors domaine D1.2)
//! - 1  : erreur CLI, E/S, modele invalide/corrompu ou assertion interne.

use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;

use phisharp::ask::ask_file;
use phisharp::config::PhisError;

fn main() {
    let exit_code = match run() {
        Ok(code) => code,
        Err((code, msg)) => {
            let _ = writeln!(io::stderr(), "erreur: {msg}");
            let _ = io::stderr().flush();
            code
        }
    };
    process::exit(exit_code);
}

fn run() -> Result<i32, (i32, String)> {
    let (model_path, file_path) = parse_args().map_err(|msg| (1, msg))?;

    let output = ask_file(&model_path, &file_path).map_err(|err| match err {
        PhisError::EmptyPerception => (2, err.to_string()),
        other => (1, other.to_string()),
    })?;

    let text = output.format_text();
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(|e| (1, format!("echec ecriture stdout: {e}")))?;

    Ok(output.status.exit_code())
}

fn parse_args() -> Result<(PathBuf, PathBuf), String> {
    const USAGE: &str = "usage: ask --model <out/sharp.phis> --file <perceived.eff>";
    let mut args = env::args_os();
    let _bin = args.next();

    let mut model_path: Option<PathBuf> = None;
    let mut file_path: Option<PathBuf> = None;

    while let Some(flag) = args.next() {
        if flag == "--model" {
            if model_path.is_some() {
                return Err(format!("option --model dupliquee ({USAGE})"));
            }
            let val = args
                .next()
                .ok_or_else(|| format!("valeur manquante pour --model ({USAGE})"))?;
            if val.is_empty() {
                return Err(format!("chemin --model vide ({USAGE})"));
            }
            model_path = Some(PathBuf::from(val));
        } else if flag == "--file" {
            if file_path.is_some() {
                return Err(format!("option --file dupliquee ({USAGE})"));
            }
            let val = args
                .next()
                .ok_or_else(|| format!("valeur manquante pour --file ({USAGE})"))?;
            if val.is_empty() {
                return Err(format!("chemin --file vide ({USAGE})"));
            }
            file_path = Some(PathBuf::from(val));
        } else {
            return Err(format!(
                "argument non reconnu: '{}' ({USAGE})",
                flag.to_string_lossy()
            ));
        }
    }

    let model = model_path.ok_or_else(|| format!("option --model manquante ({USAGE})"))?;
    let file = file_path.ok_or_else(|| format!("option --file manquante ({USAGE})"))?;
    Ok((model, file))
}