========================================
File: ./src/bin/eval.rs
========================================
#![forbid(unsafe_code)]
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use phisharp::{engine, phis, ram, reconstruction, output::Conclusion};
struct Args {
    model: PathBuf,
    file: PathBuf,
    chunk: Option<usize>,
    curve: bool,
    counterfactual: bool,
}
fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut file, mut chunk, mut curve, mut counterfactual) =
        (None, None, None, false, false);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--model" => {
                model = Some(PathBuf::from(
                    args.next().ok_or("argument manquant après --model")?,
                ));
            }
            "--file" => {
                file = Some(PathBuf::from(
                    args.next().ok_or("argument manquant après --file")?,
                ));
            }
            "--chunk" => {
                let raw = args.next().ok_or("argument manquant après --chunk")?;
                let n = raw.parse::<usize>().map_err(|_| format!("chunk invalide : {raw}"))?;
                if n == 0 {
                    return Err("chunk nul interdit".into());
                }
                chunk = Some(n);
            }
            "--curve" => curve = true,
            "--counterfactual" => counterfactual = true,
            other => return Err(format!("option inconnue : {other}")),
        }
    }
    match (model, file) {
        (Some(model), Some(file)) => Ok(Args { model, file, chunk, curve, counterfactual }),
        _ => Err("usage : eval --model out/sharp.phis --file perceived.eff [--chunk N] [--curve] [--counterfactual]".into()),
    }
}
fn run_once(model: &phis::Model, data: &[u8], chunk: Option<usize>, limit: u64) -> (Conclusion, Vec<u8>, f64) {
    let mut agent = engine::Agent::new(model.config, limit);
    if data.is_empty() {
        agent.step(&model.weights, &[], true);
    } else if let Some(step) = chunk {
        let mut deltas = Vec::new();
        let mut rem = data.len();
        while rem > 0 {
            let take = rem.min(step);
            deltas.push(take);
            rem -= take;
        }
        agent.run_stream(&model.weights, data, &deltas);
    } else {
        agent.step(&model.weights, data, true);
    }
    let c = agent.conclusion;
    let rebuilt = engine::eval(&model.weights, &c.bytes, &c.mold);
    let fidelity = if data.is_empty() {
        if rebuilt.is_empty() { 1.0 } else { 0.0 }
    } else if rebuilt.len() != data.len() {
        0.0
    } else {
        let ok = data.iter().zip(&rebuilt).filter(|(a, b)| a == b).count();
        ok as f64 / data.len() as f64
    };
    (c, rebuilt, fidelity)
}
fn run() -> Result<(), String> {
    let args = parse_args()?;
    let model = phis::load(&args.model)?;
    let limit = ram::detect_limit()?;
    let data = fs::read(&args.file).map_err(|e| format!("{} : {e}", args.file.display()))?;
    let mut out = io::stdout().lock();
    if args.curve {
        for len in 1..=data.len() {
            let slice = &data[..len];
            let (c, rebuilt, fid) = run_once(&model, slice, args.chunk, limit);
            writeln!(
                out,
                "L={len}\tell={}\trho={}\texact={}\tfidelity={fid:.6}",
                c.bytes.len(),
                c.mold.rho(),
                usize::from(rebuilt == slice),
            )
            .map_err(|e| e.to_string())?;
        }
        return Ok(());
    }
    let (c, rebuilt, fid) = run_once(&model, &data, args.chunk, limit);
    let exact = rebuilt == data;
    writeln!(
        out,
        "len={}\tell={}\trho={}\temit={}\texact={exact}\tfidelity={fid:.6}",
        data.len(),
        c.bytes.len(),
        c.mold.rho(),
        c.active(),
    )
    .map_err(|e| e.to_string())?;
    if args.counterfactual && c.active() {
        let rec = reconstruction::rec_weights(&model.weights);
        let mut min_ham = f64::INFINITY;
        let mut max_ham = 0.0f64;
        for j in 0..c.bytes.len() {
            let mut alt = c.bytes.clone();
            alt[j] = alt[j].wrapping_add(1);
            let cf = reconstruction::evaluate(&rec, &alt, &c.mold);
            let diff = rebuilt.iter().zip(&cf).filter(|(a, b)| a != b).count();
            let ham = diff as f64 / data.len() as f64;
            min_ham = min_ham.min(ham);
            max_ham = max_ham.max(ham);
            writeln!(out, "do(C[{j}])\td_ham={ham:.6}").map_err(|e| e.to_string())?;
        }
        writeln!(out, "cf_min={min_ham:.6}\tcf_max={max_ham:.6}").map_err(|e| e.to_string())?;
    }
    Ok(())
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