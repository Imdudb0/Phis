mod data;
mod diag;
mod engine;
mod linalg;
mod model;
mod relation;

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use diag::run_all_diagnostics;
use engine::{
    TrainOptions, abduce_stream, format_bytes_hex, format_preview_capped, load_model_phis,
    train_model,
};
use model::{ModelConfig, PhisharpModel};
use relation::{canonical_pattern_label, format_bytes_diagnostic};

fn print_usage() {
    eprintln!("Phisharp — 100% connectionist, S_256-equivariant reflexive abduction engine");
    eprintln!();
    eprintln!("Usage:");
    eprintln!("  phisharp ask --model out/sharp.phis --file perceived.eff");
    eprintln!("  phisharp train [--out out/sharp.phis] [--steps 1200] [--batch 8] [--lr 0.004]");
    eprintln!("                 [--win-len 16] [--win-width 4] [--conc-max 16]");
    eprintln!("                 [--h-dim 32] [--mem-dk 16] [--mem-dv 16] [--n-steps 3]");
    eprintln!("                 [--len-penalty 0.14] [--contrast-weight 0.35] [--contrast-margin 0.10]");
    eprintln!("                 [--temp-ptr 0.85] [--temp-mold 0.85] [--eval-every 100]");
    eprintln!("                 [--seed 42] [--no-curriculum]");
    eprintln!("  phisharp diag  [--model out/sharp.phis] [--samples 32] [--seed 42] [--skip-grad]");
}

fn require_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    if *idx >= args.len() {
        return Err(format!("missing value for {}", flag));
    }
    Ok(args[*idx].as_str())
}

fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid usize for {}: '{}'", flag, val))
}

fn parse_u64(val: &str, flag: &str) -> Result<u64, String> {
    val.parse::<u64>()
        .map_err(|_| format!("invalid u64 for {}: '{}'", flag, val))
}

fn parse_f32(val: &str, flag: &str) -> Result<f32, String> {
    val.parse::<f32>()
        .map_err(|_| format!("invalid f32 for {}: '{}'", flag, val))
}

fn cmd_ask(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut file_path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_path = Some(require_arg(args, &mut i, "--model")?.to_string()),
            "--file" => file_path = Some(require_arg(args, &mut i, "--file")?.to_string()),
            other => return Err(format!("unknown flag for ask: '{}'", other)),
        }
        i += 1;
    }

    let mp = model_path.ok_or_else(|| "ask requires --model <path>".to_string())?;
    let fp = file_path.ok_or_else(|| "ask requires --file <path>".to_string())?;

    let (model, checksum) = load_model_phis(Path::new(&mp))?;
    let bytes = fs::read(&fp).map_err(|e| format!("failed to read effect file '{}': {}", fp, e))?;
    let res = abduce_stream(&model, &bytes);

    println!("MODEL: {}", mp);
    println!(
        "MODEL_CFG: win_len={} win_width={} conc_max={} h_dim={} mem={}x{} n_steps={} params={} checksum=0x{:016X}",
        model.cfg.win_len,
        model.cfg.win_width,
        model.cfg.conc_max,
        model.cfg.h_dim,
        model.cfg.mem_dk,
        model.cfg.mem_dv,
        model.cfg.n_steps,
        model.param_count(),
        checksum
    );
    println!("EFFECT_FILE: {}", fp);
    println!(
        "EFFECT_LEN: {} bytes | DISTINCT_BYTES: {} | VIEWPORT_CAP: {}x{} ({} cells)",
        res.total_bytes,
        res.distinct_bytes,
        model.cfg.win_len,
        model.cfg.win_width,
        model.cfg.win_len
    );
    if res.total_bytes <= 64 && res.total_bytes > 0 {
        println!(
            "EFFECT_BYTES: {} | CANON: {}",
            format_bytes_diagnostic(&bytes),
            canonical_pattern_label(&bytes)
        );
    } else if res.total_bytes > 64 {
        println!("EFFECT_PREVIEW: {}", format_preview_capped(&bytes, 32));
    }

    println!("STATUS: {}", res.status.label());
    println!("IS_CONJECTURE: {}", res.is_conjecture);
    println!("RETAINED: {}", res.retained);
    println!("ALPHABET_SUBSET_OK: {}", res.alphabet_ok);
    println!("WIDENED_EXACT_BIJECTION: {}", res.widened_exact_bijection);
    println!("WIDENED_PAIR_ACC: {:.2}%", res.widened_pair_acc * 100.0);
    println!("FIRST_CONFLICT_IDX: {:?}", res.first_conflict_idx);
    println!("FINAL_SOFT_BCE: {:.5}", res.final_soft_bce);
    println!("FINAL_MEM_L2_NORM: {:.4}", res.final_mem_l2_norm);

    let ratio = if res.total_bytes > 0 {
        (res.conclusion_bytes.len() as f32) / (res.total_bytes as f32)
    } else {
        0.0
    };
    println!(
        "CONCLUSION_LEN: {} (ratio |C|/|E| = {:.3})",
        res.conclusion_bytes.len(),
        ratio
    );
    println!(
        "CONCLUSION_BYTES: {}",
        format_bytes_diagnostic(&res.conclusion_bytes)
    );
    println!("CONCLUSION_HEX: {}", format_bytes_hex(&res.conclusion_bytes));
    println!(
        "CONCLUSION_CANON: {}",
        canonical_pattern_label(&res.conclusion_bytes)
    );
    if res.total_bytes <= 64 && res.total_bytes > 0 {
        println!(
            "MOLD_REGEN_BYTES: {} | CANON: {}",
            format_bytes_diagnostic(&res.regen_bytes),
            canonical_pattern_label(&res.regen_bytes)
        );
    }

    if !res.last_window_steps.is_empty() {
        println!("REFLEXIVE_STEPS (last abduction window):");
        for st in &res.last_window_steps {
            println!(
                "  step={} | soft_bce={:.4} soft_mse={:.4} | |C|={} | disc_bij={} pair_acc={:5.1}% | C={} (canon={})",
                st.step,
                st.soft_bce,
                st.soft_mse,
                st.active_conc_len,
                st.discrete_exact_bijection,
                st.discrete_pair_acc * 100.0,
                format_bytes_diagnostic(&st.conc_bytes),
                canonical_pattern_label(&st.conc_bytes),
            );
        }
    }

    if res.chunks.len() > 1 {
        println!("WIDENING_CHUNKS ({} chunks, {} revisions):", res.chunks.len(), res.revisions.len());
        for ch in &res.chunks {
            println!(
                "  chunk={} [{}..{}) | old_survived={} old_local_ok={} revised={} | loc_bij={} loc_acc={:5.1}% | wide_bij={} wide_acc={:5.1}% conflict={:?} | mem_norm={:.3} | C={}",
                ch.chunk_idx,
                ch.start,
                ch.end,
                ch.old_survived_widened,
                ch.old_local_ok,
                ch.revised,
                ch.local_exact_bijection,
                ch.local_pair_acc * 100.0,
                ch.widened_exact_bijection,
                ch.widened_pair_acc * 100.0,
                ch.first_conflict_idx,
                ch.mem_l2_norm,
                format_bytes_diagnostic(&ch.conc_bytes),
            );
        }
    }

    Ok(())
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let mut cfg = ModelConfig::default_config();
    let mut steps = 1200usize;
    let mut batch_size = 8usize;
    let mut lr = 0.004f32;
    let mut weight_decay = 1e-4f32;
    let mut max_grad_norm = 2.0f32;
    let mut seed = 42u64;
    let mut eval_every = 100usize;
    let mut out_path = String::from("out/sharp.phis");
    let mut use_curriculum = true;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--out" => out_path = require_arg(args, &mut i, flag)?.to_string(),
            "--steps" => steps = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--batch" => batch_size = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--lr" => lr = parse_f32(require_arg(args, &mut i, flag)?, flag)?,
            "--wd" => weight_decay = parse_f32(require_arg(args, &mut i, flag)?, flag)?,
            "--clip" => max_grad_norm = parse_f32(require_arg(args, &mut i, flag)?, flag)?,
            "--win-len" => cfg.win_len = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--win-width" => cfg.win_width = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--conc-max" => cfg.conc_max = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--h-dim" => cfg.h_dim = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--mem-dk" => cfg.mem_dk = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--mem-dv" => cfg.mem_dv = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--n-steps" => cfg.n_steps = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--temp-ptr" => cfg.temp_ptr = parse_f32(require_arg(args, &mut i, flag)?, flag)?,
            "--temp-mold" => cfg.temp_mold = parse_f32(require_arg(args, &mut i, flag)?, flag)?,
            "--len-penalty" => cfg.len_penalty = parse_f32(require_arg(args, &mut i, flag)?, flag)?,
            "--ent-b" => cfg.ent_b_weight = parse_f32(require_arg(args, &mut i, flag)?, flag)?,
            "--ent-a" => cfg.ent_a_weight = parse_f32(require_arg(args, &mut i, flag)?, flag)?,
            "--contrast-weight" => {
                cfg.contrast_weight = parse_f32(require_arg(args, &mut i, flag)?, flag)?
            }
            "--contrast-margin" => {
                cfg.contrast_margin = parse_f32(require_arg(args, &mut i, flag)?, flag)?
            }
            "--step-decay" => {
                cfg.step_loss_decay = parse_f32(require_arg(args, &mut i, flag)?, flag)?
            }
            "--eval-every" => eval_every = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--seed" => seed = parse_u64(require_arg(args, &mut i, flag)?, flag)?,
            "--no-curriculum" => use_curriculum = false,
            other => return Err(format!("unknown flag for train: '{}'", other)),
        }
        i += 1;
    }

    let opts = TrainOptions {
        cfg,
        steps,
        batch_size,
        lr,
        weight_decay,
        max_grad_norm,
        seed,
        eval_every,
        out_path,
        use_curriculum,
    };
    let summary = train_model(&opts)?;
    println!(
        "[DONE] bce {:.4} -> {:.4} | bij {:.1}% -> {:.1}% | acc {:.1}% -> {:.1}% | ood_bij {:.1}% -> {:.1}% | gap {:+.4} -> {:+.4}",
        summary.initial_eval.mean_bce,
        summary.final_eval.mean_bce,
        summary.initial_eval.exact_bij_rate * 100.0,
        summary.final_eval.exact_bij_rate * 100.0,
        summary.initial_eval.mean_pair_acc * 100.0,
        summary.final_eval.mean_pair_acc * 100.0,
        summary.initial_eval.ood_exact_bij_rate * 100.0,
        summary.final_eval.ood_exact_bij_rate * 100.0,
        summary.initial_eval.mean_contrast_gap,
        summary.final_eval.mean_contrast_gap,
    );
    Ok(())
}

fn cmd_diag(args: &[String]) -> Result<bool, String> {
    let mut model_path: Option<String> = None;
    let mut samples = 32usize;
    let mut seed = 42u64;
    let mut skip_grad = false;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--model" => model_path = Some(require_arg(args, &mut i, flag)?.to_string()),
            "--samples" => samples = parse_usize(require_arg(args, &mut i, flag)?, flag)?,
            "--seed" => seed = parse_u64(require_arg(args, &mut i, flag)?, flag)?,
            "--skip-grad" => skip_grad = true,
            other => return Err(format!("unknown flag for diag: '{}'", other)),
        }
        i += 1;
    }

    let model = match model_path {
        Some(mp) => {
            let (m, checksum) = load_model_phis(Path::new(&mp))?;
            println!(
                "[DIAG] loaded {} (params={}, checksum=0x{:016X})",
                mp,
                m.param_count(),
                checksum
            );
            m
        }
        None => {
            let cfg = ModelConfig::default_config();
            cfg.validate()?;
            let m = PhisharpModel::new(cfg, seed);
            println!(
                "[DIAG] FRESH UNTRAINED MODEL (seed={}, params={}) — expect grad_check/s256_equiv/mem_stable PASS; anti_leak may FAIL before training",
                seed,
                m.param_count()
            );
            m
        }
    };

    let summary = run_all_diagnostics(&model, samples.max(4), seed, skip_grad);
    let structural_ok =
        summary.grad_check_ok && summary.equivariance_ok && summary.memory_finite_ok;
    Ok(structural_ok)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(2);
    }

    let result = match args[1].as_str() {
        "ask" => cmd_ask(&args[2..]).map(|()| true),
        "train" => cmd_train(&args[2..]).map(|()| true),
        "diag" => cmd_diag(&args[2..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(true)
        }
        other => Err(format!("unknown subcommand: '{}'", other)),
    };

    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(msg) => {
            eprintln!("error: {}", msg);
            print_usage();
            ExitCode::from(2)
        }
    }
}
