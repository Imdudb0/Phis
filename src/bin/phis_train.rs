#![forbid(unsafe_code)]

//! Training CLI producing a verified `.phis` checkpoint (C22, §29-§30.1).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use phisharp::format::{PhisMeta, PhisModel};
use phisharp::memory::KeyMatrices;
use phisharp::params::{KeyMode, ModelConfig, random_orthogonal_matrix};
use phisharp::phi::{DTypeMoule, PhiSpec, SlidingMode};
use phisharp::rng::Rng;
use phisharp::train::{LeafDist, TrainConfig, check_fp32_clamp_warning, finite_diff_grad_check, train_model};

fn parse_usize(val: &str, name: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid usize for {name}: '{val}'"))
}

fn parse_f64(val: &str, name: &str) -> Result<f64, String> {
    val.parse::<f64>()
        .map_err(|_| format!("invalid f64 for {name}: '{val}'"))
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, key: &str) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {key}"))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out_path = PathBuf::from("out/sharp.phis");
    let mut q = 4usize;
    let mut q_c = 2usize;
    let mut q_a_opt: Option<usize> = None;
    let mut d = 16usize;
    let mut d_ff = 64usize;
    let mut layers = 2usize;
    let mut heads = 4usize;
    let mut n_bar = 2usize;
    let mut lambda_bar = 2usize;
    let mut ln_affine = false;
    let mut obs_gate = true;
    let mut sliding = SlidingMode::Anchored;
    let mut dtype_moule = DTypeMoule::F32;
    let mut d1 = 64usize;
    let mut d2 = 64usize;
    let mut fold_1d = true;
    let mut key_mode = KeyMode::Identity;
    let mut m_c_tr = 4usize;
    let mut m_c_inf = 256usize;
    let mut n_min: Option<usize> = None;
    let mut n_max = 12usize;
    let mut steps = 200usize;
    let mut batch = 8usize;
    let mut lr = 1e-3f32;
    let mut seed = 42u64;
    let mut dist = LeafDist::Crp { alpha: 1.0 };
    let mut corpus_path: Option<PathBuf> = None;
    let mut reflexive_aux = false;
    let mut coherence_1d = false;
    let mut do_grad_check = false;
    let mut no_filter_k = false;

    let mut i = 0usize;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "--out" => out_path = PathBuf::from(next_arg(&args, &mut i, key)?),
            "--q" => q = parse_usize(next_arg(&args, &mut i, key)?, "--q")?,
            "--q-c" => q_c = parse_usize(next_arg(&args, &mut i, key)?, "--q-c")?,
            "--q-a" => q_a_opt = Some(parse_usize(next_arg(&args, &mut i, key)?, "--q-a")?),
            "--d" => d = parse_usize(next_arg(&args, &mut i, key)?, "--d")?,
            "--d-ff" => d_ff = parse_usize(next_arg(&args, &mut i, key)?, "--d-ff")?,
            "--layers" => layers = parse_usize(next_arg(&args, &mut i, key)?, "--layers")?,
            "--heads" => heads = parse_usize(next_arg(&args, &mut i, key)?, "--heads")?,
            "--n-bar" => n_bar = parse_usize(next_arg(&args, &mut i, key)?, "--n-bar")?,
            "--lambda-bar" => lambda_bar = parse_usize(next_arg(&args, &mut i, key)?, "--lambda-bar")?,
            "--ln-affine" => ln_affine = true,
            "--obs-gate" => {
                obs_gate = match next_arg(&args, &mut i, key)? {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    v => return Err(format!("invalid --obs-gate value: {v}")),
                };
            }
            "--sliding" => {
                sliding = match next_arg(&args, &mut i, key)? {
                    "anchored" => SlidingMode::Anchored,
                    "local" => SlidingMode::LocalReanchor,
                    "global" => SlidingMode::GlobalPeriodic,
                    v => return Err(format!("invalid --sliding value: {v}")),
                };
            }
            "--dtype-moule" => {
                dtype_moule = match next_arg(&args, &mut i, key)? {
                    "fp32" | "f32" => DTypeMoule::F32,
                    "fp64" | "f64" => DTypeMoule::F64,
                    v => return Err(format!("invalid --dtype-moule value: {v}")),
                };
            }
            "--d1" => d1 = parse_usize(next_arg(&args, &mut i, key)?, "--d1")?,
            "--d2" => d2 = parse_usize(next_arg(&args, &mut i, key)?, "--d2")?,
            "--no-fold-1d" => fold_1d = false,
            "--key-mode" => {
                key_mode = match next_arg(&args, &mut i, key)? {
                    "identity" | "0" => KeyMode::Identity,
                    "orthogonal" | "1" => KeyMode::Orthogonal,
                    v => return Err(format!("invalid --key-mode value: {v}")),
                };
            }
            "--m-c-tr" => m_c_tr = parse_usize(next_arg(&args, &mut i, key)?, "--m-c-tr")?,
            "--m-c-inf" => m_c_inf = parse_usize(next_arg(&args, &mut i, key)?, "--m-c-inf")?,
            "--n-min" => n_min = Some(parse_usize(next_arg(&args, &mut i, key)?, "--n-min")?),
            "--n-max" => n_max = parse_usize(next_arg(&args, &mut i, key)?, "--n-max")?,
            "--steps" => steps = parse_usize(next_arg(&args, &mut i, key)?, "--steps")?,
            "--batch" => batch = parse_usize(next_arg(&args, &mut i, key)?, "--batch")?,
            "--lr" => lr = parse_f64(next_arg(&args, &mut i, key)?, "--lr")? as f32,
            "--seed" => seed = parse_usize(next_arg(&args, &mut i, key)?, "--seed")? as u64,
            "--dist" => {
                let s = next_arg(&args, &mut i, key)?;
                if s == "uniform" {
                    dist = LeafDist::UniformPartition;
                } else if let Some(rest) = s.strip_prefix("crp:") {
                    dist = LeafDist::Crp {
                        alpha: parse_f64(rest, "--dist crp:<alpha>")?,
                    };
                } else {
                    return Err(format!("invalid --dist '{s}' (expected uniform or crp:<alpha>)"));
                }
            }
            "--corpus" => corpus_path = Some(PathBuf::from(next_arg(&args, &mut i, key)?)),
            "--reflexive-aux" => reflexive_aux = true,
            "--coherence-1d" => coherence_1d = true,
            "--no-filter-k" => no_filter_k = true,
            "--grad-check" => do_grad_check = true,
            "--help" | "-h" => {
                println!(
                    "Usage: phis-train [--out out/sharp.phis] [--q 4] [--q-c 2] [--q-a <Q>] \
                     [--d 16] [--d-ff 64] [--layers 2] [--heads 4] [--n-bar 2] [--lambda-bar 2] \
                     [--ln-affine] [--obs-gate 1|0] [--sliding anchored|local|global] \
                     [--dtype-moule fp32|fp64] [--d1 64] [--d2 64] [--no-fold-1d] \
                     [--key-mode identity|orthogonal] [--m-c-tr 4] [--m-c-inf 256] \
                     [--n-min <m_c_tr+1>] [--n-max 12] [--steps 200] [--batch 8] [--lr 1e-3] \
                     [--dist uniform|crp:1.0] [--corpus file] [--reflexive-aux] [--coherence-1d] \
                     [--no-filter-k] [--seed 42] [--grad-check]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let q_a = q_a_opt.unwrap_or(q);
    let cfg = ModelConfig {
        phi: PhiSpec::new(q, q_c, q_a)?,
        d,
        d_ff,
        layers,
        heads,
        n_bar,
        lambda_bar,
        ln_affine,
        obs_gate,
        sliding_mode: sliding,
        dtype_moule,
        d1,
        d2,
        m_c_inf,
        fold_1d,
        key_mode,
    };
    cfg.validate()?;
    if let Some(warn) = check_fp32_clamp_warning(&cfg) {
        eprintln!("{warn}");
    }

    if do_grad_check {
        let mut rng = Rng::from_seed(seed ^ 0xA5A5_5A5A);
        let rel = finite_diff_grad_check(&cfg, &mut rng)?;
        println!("grad_check max_rel_err={rel:.6e}");
    }

    let mut tcfg = TrainConfig::default_compact(&cfg, m_c_tr, n_max);
    if let Some(nm) = n_min {
        tcfg.n_min = nm;
    }
    if tcfg.n_min > tcfg.n_max {
        return Err(format!("n_min ({}) must be <= n_max ({})", tcfg.n_min, tcfg.n_max));
    }
    tcfg.steps = steps;
    tcfg.batch_size = batch;
    tcfg.lr = lr;
    tcfg.seed = seed;
    tcfg.leaf_dist = dist;
    tcfg.reflexive_aux = reflexive_aux;
    tcfg.coherence_1d = coherence_1d;
    tcfg.filter_k_le_mc = !no_filter_k;

    let corpus = match corpus_path {
        Some(p) => Some(fs::read(&p).map_err(|e| format!("failed to read corpus: {e}"))?),
        None => None,
    };

    println!(
        "Training Phisharp: params={} d_phi={} (Q={q}, Q_c={q_c}, Q_a={q_a}) layers={layers} d={d} heads={heads} ln_affine={ln_affine} obs_gate={obs_gate} dtype_moule={dtype_moule:?}",
        cfg.param_count(),
        cfg.phi.dim()
    );
    let (theta, hist, final_rep) = train_model(&cfg, &tcfg, corpus.as_deref());
    for row in hist {
        println!(
            "step={:5} tau={:.5} cov_hard={:.4} cov_cert={:.4} avg_d_tilde={:.6}",
            row.step, row.tau, row.cov_hard, row.cov_cert, row.avg_d_tilde
        );
    }
    println!(
        "FINAL: cov_hard={:.4} cov_cert={:.4} sound={}/{}",
        final_rep.cov_hard, final_rep.cov_cert, final_rep.sound_count, final_rep.accepted_count
    );

    let keys = match cfg.key_mode {
        KeyMode::Identity => KeyMatrices::Identity,
        KeyMode::Orthogonal => {
            let mut rng = Rng::from_seed(seed.wrapping_add(999));
            let a = random_orthogonal_matrix(cfg.d1, &mut rng);
            let b = random_orthogonal_matrix(cfg.d2, &mut rng);
            KeyMatrices::Orthogonal {
                a,
                b,
                d1: cfg.d1,
                d2: cfg.d2,
            }
        }
    };
    let meta = PhisMeta {
        m_c_tr: m_c_tr as u32,
        tau_final: tcfg.tau_end as f32,
        cov_cert: final_rep.cov_cert as f32,
    };
    let model = PhisModel::new(cfg, theta, keys, Some(meta))?;
    model.save_to_path(&out_path)?;
    println!("Saved .phis checkpoint to {}", out_path.display());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::from(0),
        Err(e) => {
            eprintln!("ERROR: {e}");
            ExitCode::from(1)
        }
    }
}