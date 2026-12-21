use phisharp::config::detect_ram_limit;
use phisharp::data::{Family, make_structural_seq};
use phisharp::dynamics::run_stream_inference;
use phisharp::params::ModelFile;
use phisharp::rng::Rng;
use std::process::ExitCode;

struct EvalArgs {
    model: String,
    file: Option<String>,
    family: usize,
    len: usize,
    seed: u64,
    check_sa: bool,
}

fn parse_args() -> Result<EvalArgs, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model = None;
    let mut file = None;
    let mut family = 0usize;
    let mut len = 32usize;
    let mut seed = 42u64;
    let mut check_sa = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model = args.get(i + 1).cloned();
                i += 2;
            }
            "--file" => {
                file = args.get(i + 1).cloned();
                i += 2;
            }
            "--family" => {
                family = args
                    .get(i + 1)
                    .ok_or("valeur manquante --family")?
                    .parse::<usize>()
                    .map_err(|_| "--family invalide")?;
                i += 2;
            }
            "--len" => {
                len = args
                    .get(i + 1)
                    .ok_or("valeur manquante --len")?
                    .parse::<usize>()
                    .map_err(|_| "--len invalide")?;
                i += 2;
            }
            "--seed" => {
                seed = args
                    .get(i + 1)
                    .ok_or("valeur manquante --seed")?
                    .parse::<u64>()
                    .map_err(|_| "--seed invalide")?;
                i += 2;
            }
            "--check-sa" => {
                check_sa = true;
                i += 1;
            }
            other => return Err(format!("argument inconnu : {other}")),
        }
    }
    let model = model.ok_or("usage: eval --model out/sharp.phis [--file path | --family 0..6 --len N] [--check-sa]")?;
    Ok(EvalArgs {
        model,
        file,
        family,
        len,
        seed,
        check_sa,
    })
}

fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("erreur: {msg}");
            return ExitCode::from(2);
        }
    };
    let model = match ModelFile::load(&cfg.model) {
        Ok(m) => m,
        Err(msg) => {
            eprintln!("erreur chargement modèle: {msg}");
            return ExitCode::from(3);
        }
    };

    let mut rng = Rng::from_seed(cfg.seed);
    let (bytes, brk) = match &cfg.file {
        Some(path) => {
            let b = match std::fs::read(path) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("erreur lecture: {e}");
                    return ExitCode::from(4);
                }
            };
            let n = b.len();
            (b, vec![0u8; n])
        }
        None => make_structural_seq(Family::from_index(cfg.family), cfg.len, &mut rng),
    };

    let b_ram = detect_ram_limit();
    let (st, res) = run_stream_inference(&model.theta, &model.inf, &model.ram, b_ram, &bytes, &brk, None);
    let n = res.len().max(1) as f64;
    let mean_nll: f64 = res.iter().map(|r| r.nll).sum::<f64>() / n;
    let mean_px: f64 = res.iter().map(|r| r.p_x).sum::<f64>() / n;
    let adm_rate: f64 = res.iter().filter(|r| r.p_x >= model.inf.mu_0).count() as f64 / n;

    let mut sa_max_diff = 0.0f64;
    if cfg.check_sa {
        let perm = rng.random_perm_sa();
        let bytes_p: Vec<u8> = bytes.iter().map(|&x| perm[x as usize]).collect();
        let (_, res_p) = run_stream_inference(&model.theta, &model.inf, &model.ram, b_ram, &bytes_p, &brk, None);
        for (a, b) in res.iter().zip(res_p.iter()) {
            let d = (a.nll - b.nll).abs().max((a.p_x - b.p_x).abs());
            if d > sa_max_diff {
                sa_max_diff = d;
            }
        }
    }

    println!(
        "len={} mean_nll={mean_nll:.6} mean_px={mean_px:.6} adm_rate={adm_rate:.4} rho={} ell_c={} abd_calls={} rollbacks={} sat_events={} sa_max_diff={sa_max_diff:.3e}",
        res.len(),
        st.m_rel.rho,
        st.m_rel.ell_c,
        st.n_abd_calls,
        st.n_rollbacks,
        st.n_sat_events,
    );
    ExitCode::SUCCESS
}