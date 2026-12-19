//! Binaire CLI `phisharp-exp` : execution reproductible de la batterie E2 a E7 du Lot 6
//! sur un modele signe `.phis` (rapport texte + JSON strict sans dependance externe).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use phisharp::config::{ModelConfig, PhisError, ThetaLayout};
use phisharp::distributions::{EvalFamily, LeafDistribution};
use phisharp::experiments::{
    format_lot6_report_json, format_lot6_report_text, run_e2_estimators, run_e3_extrapolation,
    run_e4_distributions, run_e5_certificate_sweep, run_e6_gram_and_invariants, run_e7_profiling,
    E2Config, E3Config, E4Config, E5Config, E6Config, E7Config, Lot6Report,
};
use phisharp::phis::PhisModel;
use phisharp::train::{num_heads_from_layout, theta_len_from_layout};

// ============================================================================
// [FRONTIERE LOT 1-5] : unique point de contact avec phis.rs.
// ============================================================================

fn load_signed_model(path: &Path) -> Result<(ModelConfig, ThetaLayout, Vec<f64>), PhisError> {
    let model = PhisModel::load_from_path(path)?;
    Ok((model.cfg, model.layout, model.theta))
}

#[derive(Debug, Clone)]
struct ExpCliArgs {
    model_path: PathBuf,
    run_e2: bool,
    run_e3: bool,
    run_e4: bool,
    run_e5: bool,
    run_e6: bool,
    run_e7: bool,
    out_text: Option<PathBuf>,
    out_json: Option<PathBuf>,
    n_len: usize,
    e2_batch: usize,
    e2_trials: usize,
    e3_lengths: Vec<usize>,
    e3_samples: usize,
    e4_samples: usize,
    e5_samples: usize,
    e5_taus: Vec<f64>,
    e6_m: usize,
    e6_tol: f64,
    e7_lengths: Vec<usize>,
    e7_warmup: usize,
    e7_runs: usize,
    e7_gram_m: usize,
    head_idx: usize,
    tau_mold: f64,
    leaf_dist: LeafDistribution,
    seed: u64,
    strict_c23_4: bool,
}

impl Default for ExpCliArgs {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("out/sharp.phis"),
            run_e2: true,
            run_e3: true,
            run_e4: true,
            run_e5: true,
            run_e6: true,
            run_e7: true,
            out_text: None,
            out_json: None,
            n_len: 4,
            e2_batch: 4,
            e2_trials: 16,
            e3_lengths: vec![3, 4, 5, 6],
            e3_samples: 32,
            e4_samples: 64,
            e5_samples: 64,
            e5_taus: vec![1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01],
            e6_m: 16,
            e6_tol: 1e-9,
            e7_lengths: vec![3, 4, 5, 6, 8],
            e7_warmup: 2,
            e7_runs: 9,
            e7_gram_m: 8,
            head_idx: 0,
            tau_mold: 0.1,
            leaf_dist: LeafDistribution::UniformLeaves,
            seed: 2026_00,
            strict_c23_4: false,
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage: phisharp-exp --model PATH [OPTIONS]\n\
         \n\
         \t--model PATH             Modele signe .phis (defaut: out/sharp.phis)\n\
         \t--suite all|e2,e3,...    Sous-ensemble a executer (defaut: all)\n\
         \t--out-text PATH          Enregistrer le rapport texte\n\
         \t--out-json PATH          Enregistrer le rapport JSON strict\n\
         \t--n-len N                Longueur de reference E2/E4/E5/E6 (defaut: 4)\n\
         \t--e2-batch N --e2-trials N\n\
         \t--e3-lengths N,N,...     Longueurs d'extrapolation E3 (defaut: 3,4,5,6)\n\
         \t--e3-samples N\n\
         \t--e4-samples N\n\
         \t--e5-samples N --e5-taus X,X,...\n\
         \t--e6-m N --e6-tol X\n\
         \t--e7-lengths N,N,...     Longueurs de profilage E7 (defaut: 3,4,5,6,8)\n\
         \t--e7-warmup N --e7-runs N --e7-gram-m N\n\
         \t--head I --tau-mold X --dist uniform|crp:<alpha>|bytes --seed U64\n\
         \t--strict-c23-4           Code de sortie non nul si violation C23.4 > 0"
    );
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("argument manquant apres {flag}"))
}

fn parse_val<T: std::str::FromStr>(s: &str, flag: &str) -> Result<T, String> {
    s.parse::<T>()
        .map_err(|_| format!("valeur invalide pour {flag}: {s}"))
}

fn parse_csv_usize(s: &str, flag: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for tok in s.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: usize = t
            .parse()
            .map_err(|_| format!("entier invalide dans {flag}: {t}"))?;
        if v == 0 {
            return Err(format!("{flag} exige des entiers >= 1"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err(format!("{flag} ne peut pas etre vide"));
    }
    Ok(out)
}

fn parse_csv_f64(s: &str, flag: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in s.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: f64 = t
            .parse()
            .map_err(|_| format!("flottant invalide dans {flag}: {t}"))?;
        if !v.is_finite() || v <= 0.0 {
            return Err(format!("{flag} exige des flottants > 0 finis"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err(format!("{flag} ne peut pas etre vide"));
    }
    Ok(out)
}

fn parse_dist(s: &str) -> Result<LeafDistribution, String> {
    if s == "uniform" {
        Ok(LeafDistribution::UniformLeaves)
    } else if s == "bytes" {
        Ok(LeafDistribution::UniformBytes)
    } else if let Some(rest) = s.strip_prefix("crp:") {
        let alpha: f64 = rest
            .parse()
            .map_err(|_| format!("alpha CRP invalide: {rest}"))?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(format!("alpha CRP doit etre > 0 fini: {alpha}"));
        }
        Ok(LeafDistribution::Crp { alpha })
    } else {
        Err(format!("--dist inconnu: {s}"))
    }
}

fn apply_suite_mask(a: &mut ExpCliArgs, s: &str) -> Result<(), String> {
    if s == "all" {
        a.run_e2 = true;
        a.run_e3 = true;
        a.run_e4 = true;
        a.run_e5 = true;
        a.run_e6 = true;
        a.run_e7 = true;
        return Ok(());
    }
    a.run_e2 = false;
    a.run_e3 = false;
    a.run_e4 = false;
    a.run_e5 = false;
    a.run_e6 = false;
    a.run_e7 = false;
    let mut any = false;
    for tok in s.split(',') {
        match tok.trim().to_ascii_lowercase().as_str() {
            "e2" => {
                a.run_e2 = true;
                any = true;
            }
            "e3" => {
                a.run_e3 = true;
                any = true;
            }
            "e4" => {
                a.run_e4 = true;
                any = true;
            }
            "e5" => {
                a.run_e5 = true;
                any = true;
            }
            "e6" => {
                a.run_e6 = true;
                any = true;
            }
            "e7" => {
                a.run_e7 = true;
                any = true;
            }
            "" => {}
            other => return Err(format!("experience inconnue dans --suite: {other}")),
        }
    }
    if !any {
        return Err("--suite ne selectionne aucune experience".to_string());
    }
    Ok(())
}

fn parse_args() -> Result<ExpCliArgs, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    let mut a = ExpCliArgs::default();
    let mut i = 0usize;
    while i < raw.len() {
        let flag = raw[i].as_str();
        match flag {
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            "--model" => a.model_path = PathBuf::from(next_val(&raw, &mut i, flag)?),
            "--suite" => apply_suite_mask(&mut a, next_val(&raw, &mut i, flag)?)?,
            "--out-text" => a.out_text = Some(PathBuf::from(next_val(&raw, &mut i, flag)?)),
            "--out-json" => a.out_json = Some(PathBuf::from(next_val(&raw, &mut i, flag)?)),
            "--n-len" => a.n_len = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e2-batch" => a.e2_batch = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e2-trials" => a.e2_trials = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e3-lengths" => a.e3_lengths = parse_csv_usize(next_val(&raw, &mut i, flag)?, flag)?,
            "--e3-samples" => a.e3_samples = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e4-samples" => a.e4_samples = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e5-samples" => a.e5_samples = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e5-taus" => a.e5_taus = parse_csv_f64(next_val(&raw, &mut i, flag)?, flag)?,
            "--e6-m" => a.e6_m = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e6-tol" => a.e6_tol = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e7-lengths" => a.e7_lengths = parse_csv_usize(next_val(&raw, &mut i, flag)?, flag)?,
            "--e7-warmup" => a.e7_warmup = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e7-runs" => a.e7_runs = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--e7-gram-m" => a.e7_gram_m = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--head" => a.head_idx = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--tau-mold" => a.tau_mold = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--dist" => a.leaf_dist = parse_dist(next_val(&raw, &mut i, flag)?)?,
            "--seed" => a.seed = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--strict-c23-4" => a.strict_c23_4 = true,
            other => return Err(format!("option inconnue: {other} (utiliser --help)")),
        }
        i += 1;
    }
    Ok(a)
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("impossible de creer {:?}: {e}", parent))?;
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let (cfg, layout, theta) = load_signed_model(&args.model_path)
        .map_err(|e| format!("echec chargement {:?}: {e:?}", args.model_path))?;
    let n_heads = num_heads_from_layout(&cfg, &layout)
        .map_err(|e| format!("num_heads invalide: {e:?}"))?;
    if args.head_idx >= n_heads {
        return Err(format!(
            "--head {} hors bornes (n_heads = {})",
            args.head_idx, n_heads
        ));
    }
    let expected_len = theta_len_from_layout(&layout);
    if theta.len() != expected_len {
        return Err(format!(
            "theta.len()={} incompatible avec layout={}",
            theta.len(),
            expected_len
        ));
    }

    let e2 = if args.run_e2 {
        let mut c = E2Config::default_suite(args.n_len, cfg.b);
        c.batch_size = args.e2_batch;
        c.n_trials = args.e2_trials;
        c.head_idx = args.head_idx;
        c.tau_mold = args.tau_mold;
        c.leaf_dist = args.leaf_dist;
        c.seed = args.seed.wrapping_add(2);
        Some(run_e2_estimators(&cfg, &layout, &theta, &c).map_err(|e| format!("E2: {e:?}"))?)
    } else {
        None
    };

    let e3 = if args.run_e3 {
        let c = E3Config {
            lengths: args.e3_lengths.clone(),
            families: vec![
                EvalFamily::Periodic { max_period: 3 },
                EvalFamily::RepeatedBlocks,
                EvalFamily::Palindrome,
                EvalFamily::RandomLeaves,
            ],
            samples_per_cell: args.e3_samples,
            head_idx: args.head_idx,
            tau_mold: args.tau_mold,
            seed: args.seed.wrapping_add(3),
        };
        Some(run_e3_extrapolation(&cfg, &layout, &theta, &c).map_err(|e| format!("E3: {e:?}"))?)
    } else {
        None
    };

    let e4 = if args.run_e4 {
        let mut c = E4Config::default_suite(args.n_len);
        c.samples_per_dist = args.e4_samples;
        c.head_idx = args.head_idx;
        c.tau_mold = args.tau_mold;
        c.seed = args.seed.wrapping_add(4);
        Some(run_e4_distributions(&cfg, &layout, &theta, &c).map_err(|e| format!("E4: {e:?}"))?)
    } else {
        None
    };

    let e5 = if args.run_e5 {
        let c = E5Config {
            n_len: args.n_len,
            n_samples: args.e5_samples,
            temperatures: args.e5_taus.clone(),
            leaf_dist: args.leaf_dist,
            head_idx: args.head_idx,
            seed: args.seed.wrapping_add(5),
        };
        Some(
            run_e5_certificate_sweep(&cfg, &layout, &theta, &c)
                .map_err(|e| format!("E5: {e:?}"))?,
        )
    } else {
        None
    };

    let e6 = if args.run_e6 {
        let c = E6Config {
            n_len: args.n_len,
            m_vectors: args.e6_m,
            head_idx: args.head_idx,
            tau_mold: args.tau_mold,
            eig_tol: args.e6_tol,
            leaf_dist: args.leaf_dist,
            seed: args.seed.wrapping_add(6),
        };
        Some(
            run_e6_gram_and_invariants(&cfg, &layout, &theta, &c)
                .map_err(|e| format!("E6: {e:?}"))?,
        )
    } else {
        None
    };

    let e7 = if args.run_e7 {
        let c = E7Config {
            lengths: args.e7_lengths.clone(),
            warmup_runs: args.e7_warmup,
            timed_runs: args.e7_runs,
            gram_m: args.e7_gram_m,
            head_idx: args.head_idx,
            tau_mold: args.tau_mold,
            seed: args.seed.wrapping_add(7),
        };
        Some(run_e7_profiling(&cfg, &layout, &theta, &c).map_err(|e| format!("E7: {e:?}"))?)
    } else {
        None
    };

    let c23_4_viol = e5.as_ref().map(|r| r.total_c23_4_violations).unwrap_or(0);
    let report = Lot6Report {
        e2,
        e3,
        e4,
        e5,
        e6,
        e7,
    };

    let text = format_lot6_report_text(&report);
    print!("{text}");

    if let Some(tpath) = &args.out_text {
        ensure_parent_dir(tpath)?;
        fs::write(tpath, &text).map_err(|e| format!("ecriture texte {:?}: {e}", tpath))?;
    }
    if let Some(jpath) = &args.out_json {
        ensure_parent_dir(jpath)?;
        let js = format_lot6_report_json(&report);
        fs::write(jpath, js).map_err(|e| format!("ecriture JSON {:?}: {e}", jpath))?;
    }

    if args.strict_c23_4 && c23_4_viol > 0 {
        return Err(format!(
            "violation du certificat C23.4 detectee ({c23_4_viol} cas)"
        ));
    }

    Ok(())
}

fn main() {
    if let Err(msg) = run() {
        eprintln!("erreur: {msg}");
        process::exit(1);
    }
}