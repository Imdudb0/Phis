#![forbid(unsafe_code)]

//! Normative Phisharp CLI (`ask --model out/sharp.phis --file perceived.eff`).
//! stdout: raw bytes of conclusion `c` only (empty on BOT).
//! stderr: structured diagnostic line.
//! Exit codes (§30.2): 0 = ESTABLISHED, 2 = CONJECTURE, 3 = BOT, 1 = I/O or format error.

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use phisharp::format::PhisModel;
use phisharp::net::{EvalSchedule, run_online_1d};

fn usage() {
    let _ = writeln!(
        io::stderr(),
        "Usage: ask --model <path.phis> --file <perceived.eff> [--schedule single|doubling|byte]"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model_path: Option<PathBuf> = None;
    let mut file_path: Option<PathBuf> = None;
    let mut schedule = EvalSchedule::SinglePass;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                if i >= args.len() {
                    let _ = writeln!(io::stderr(), "ERROR: missing value for --model");
                    usage();
                    return ExitCode::from(1);
                }
                model_path = Some(PathBuf::from(&args[i]));
            }
            "--file" => {
                i += 1;
                if i >= args.len() {
                    let _ = writeln!(io::stderr(), "ERROR: missing value for --file");
                    usage();
                    return ExitCode::from(1);
                }
                file_path = Some(PathBuf::from(&args[i]));
            }
            "--schedule" => {
                i += 1;
                if i >= args.len() {
                    let _ = writeln!(io::stderr(), "ERROR: missing value for --schedule");
                    usage();
                    return ExitCode::from(1);
                }
                schedule = match args[i].as_str() {
                    "single" => EvalSchedule::SinglePass,
                    "doubling" => EvalSchedule::GeometricDoubling,
                    "byte" => EvalSchedule::ByteByByte,
                    other => {
                        let _ = writeln!(io::stderr(), "ERROR: invalid schedule '{other}'");
                        return ExitCode::from(1);
                    }
                };
            }
            "--help" | "-h" => {
                usage();
                return ExitCode::from(0);
            }
            other => {
                let _ = writeln!(io::stderr(), "ERROR: unknown argument '{other}'");
                usage();
                return ExitCode::from(1);
            }
        }
        i += 1;
    }

    let (Some(mp), Some(fp)) = (model_path, file_path) else {
        let _ = writeln!(io::stderr(), "ERROR: --model and --file are required");
        usage();
        return ExitCode::from(1);
    };

    let model = match PhisModel::load_from_path(&mp) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr(), "ERROR: failed to load model '{}': {e}", mp.display());
            return ExitCode::from(1);
        }
    };

    let raw = match fs::read(&fp) {
        Ok(b) => b,
        Err(e) => {
            let _ = writeln!(io::stderr(), "ERROR: failed to read input '{}': {e}", fp.display());
            return ExitCode::from(1);
        }
    };

    let outcome = match run_online_1d(&model, &raw, schedule) {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io::stderr(), "ERROR: runtime failure: {e}");
            return ExitCode::from(1);
        }
    };

    if let Some(c) = &outcome.conclusion {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        if let Err(e) = handle.write_all(c) {
            let _ = writeln!(io::stderr(), "ERROR: failed to write stdout: {e}");
            return ExitCode::from(1);
        }
        if let Err(e) = handle.flush() {
            let _ = writeln!(io::stderr(), "ERROR: failed to flush stdout: {e}");
            return ExitCode::from(1);
        }
    }

    let head_str = match outcome.selected_head {
        Some(h) => h.to_string(),
        None => "none".to_string(),
    };
    let _ = writeln!(
        io::stderr(),
        "STATUS={} complete={} len_file={} len_seen={} n_c={} n_lat={} head={} revisions={}",
        outcome.status.as_str(),
        outcome.complete,
        outcome.len_file,
        outcome.len_seen,
        outcome.n_c,
        outcome.n_lat,
        head_str,
        outcome.revisions
    );
    ExitCode::from(outcome.status.exit_code() as u8)
}
