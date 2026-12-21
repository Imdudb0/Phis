use phisharp::config::detect_ram_limit;
use phisharp::dynamics::run_stream_inference;
use phisharp::params::ModelFile;
use std::process::ExitCode;

fn parse_args() -> Result<(String, String), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path: Option<String> = None;
    let mut file_path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                if i + 1 >= args.len() {
                    return Err("valeur manquante après --model".into());
                }
                model_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--file" => {
                if i + 1 >= args.len() {
                    return Err("valeur manquante après --file".into());
                }
                file_path = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                return Err(format!("argument inconnu : {other}"));
            }
        }
    }
    match (model_path, file_path) {
        (Some(m), Some(f)) => Ok((m, f)),
        _ => Err("usage strict : ask --model out/sharp.phis --file perceived.eff".into()),
    }
}

fn main() -> ExitCode {
    let (model_path, file_path) = match parse_args() {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("erreur: {msg}");
            return ExitCode::from(2);
        }
    };

    // Ouverture strictement en lecture seule + 8 règles de validation SHA-256
    let model = match ModelFile::load(&model_path) {
        Ok(m) => m,
        Err(msg) => {
            eprintln!("erreur chargement modèle: {msg}");
            return ExitCode::from(3);
        }
    };

    let bytes = match std::fs::read(&file_path) {
        Ok(b) => b,
        Err(msg) => {
            eprintln!("erreur lecture fichier: {msg}");
            return ExitCode::from(4);
        }
    };

    let b_ram = detect_ram_limit();
    let nu_brk = vec![0u8; bytes.len()];

    // Inférence déterministe (ST-argmax, zéro bruit Gumbel, zéro mutation de Theta)
    let (state, results) = run_stream_inference(
        &model.theta,
        &model.inf,
        &model.ram,
        b_ram,
        &bytes,
        &nu_brk,
        None,
    );

    if results.is_empty() {
        println!(
            "n_bytes=0 pred_byte=0 pred_hex=0x00 p_inf=0.000000 mean_nll=0.000000 rho=0 ell_c=0 abd_calls=0 rollbacks=0 sat_events=0 ram_used={} ram_limit={b_ram}",
            state.ram_used(&model.theta, &model.ram)
        );
        return ExitCode::SUCCESS;
    }

    let last = results.last().unwrap();
    let mut pred_byte = 0usize;
    let mut best_p = last.p_hat[0];
    for a in 1..256 {
        if last.p_hat[a] > best_p {
            best_p = last.p_hat[a];
            pred_byte = a;
        }
    }
    let mean_nll: f64 = results.iter().map(|r| r.nll).sum::<f64>() / (results.len() as f64);
    let ram_peak = results.iter().map(|r| r.ram_used).max().unwrap_or(0);

    println!(
        "n_bytes={} pred_byte={pred_byte} pred_hex=0x{pred_byte:02x} p_inf={:.6} p_x={:.6} mean_nll={mean_nll:.6} v_val={:.6} rho={} ell_c={} abd_calls={} rollbacks={} sat_events={} ram_peak={ram_peak} ram_limit={b_ram}",
        results.len(),
        last.p_inf,
        last.p_x,
        last.v_val,
        state.m_rel.rho,
        state.m_rel.ell_c,
        state.n_abd_calls,
        state.n_rollbacks,
        state.n_sat_events,
    );
    ExitCode::SUCCESS
}