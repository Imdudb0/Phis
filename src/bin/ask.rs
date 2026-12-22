#![forbid(unsafe_code)]
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use phisharp::{engine, phis, ram};

fn parse_args() -> Result<(PathBuf, PathBuf), String> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut file) = (None, None);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("argument manquant après {flag}"))?;
        match flag.as_str() {
            "--model" if model.is_none() => model = Some(PathBuf::from(value)),
            "--file" if file.is_none() => file = Some(PathBuf::from(value)),
            "--model" | "--file" => return Err(format!("option dupliquée : {flag}")),
            other => return Err(format!("option inconnue : {other}")),
        }
    }
    match (model, file) {
        (Some(m), Some(f)) => Ok((m, f)),
        _ => Err("usage : ask --model out/sharp.phis --file perceived.eff".into()),
    }
}

fn run() -> Result<(), String> {
    let (model_path, file_path) = parse_args()?;
    let model = phis::load(&model_path)?;
    let limit = ram::detect_limit()?;
    let out = engine::ask_file(&model, &file_path, limit)?;
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(&out)
        .and_then(|()| stdout.flush())
        .map_err(|e| format!("stdout : {e}"))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            let _ = writeln!(io::stderr(), "{msg}");
            ExitCode::FAILURE
        }
    }
}