use phisharp::{abduce::abduce, net::Net, option};
use std::{io::Write, path::Path, process::ExitCode};

fn run() -> Result<(), String> {
    const USAGE: &str = "usage: ask --model <modele.phis> --file <perception.eff>";
    let model = option("--model").ok_or(USAGE)?;
    let file = option("--file").ok_or(USAGE)?;
    let net = Net::load(Path::new(&model)).map_err(|e| format!("{model}: {e}"))?;
    let effect = std::fs::read(&file).map_err(|e| format!("{file}: {e}"))?;

    let conclusion = abduce(&effect, &net);
    if conclusion.project() != effect {
        return Err("la conclusion ne rend pas compte de l'effet".into());
    }
    if std::env::var_os("PHISHARP_TRACE").is_some() {
        eprintln!("mold: {:?}", conclusion.mold);
    }
    let mut out = std::io::stdout();
    out.write_all(&conclusion.cause)
        .and_then(|()| out.flush())
        .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}