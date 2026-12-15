#![forbid(unsafe_code)]

mod abductor;
mod autograd;
mod benchmark;
mod codec;
mod engine;
mod memory;
mod tensor;
mod trainer;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use crate::abductor::ModelConfig;
use crate::codec::{load_model, save_model};
use crate::engine::{ConjectureTransition, StreamingAbductionEngine};
use crate::tensor::Tensor;
use crate::trainer::{TrainConfig, train_procedural_abductor};

const DEFAULT_MODEL_PATH: &str = "out/sharp.phis";

struct CliArgs {
    model_path: PathBuf,
    file_path: PathBuf,
    verbose_matrix: bool,
    horizon: Option<usize>,
}

enum CliMode {
    Abduce(CliArgs),
    Benchmark(Vec<String>),
}

fn parse_cli() -> Result<CliMode, String> {
    let args: Vec<String> = env::args().collect();
    if args.is_empty() {
        return Err(usage());
    }
    let invoked_as_ask = Path::new(&args[0])
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s == "ask")
        .unwrap_or(false);
    let start_idx = if invoked_as_ask {
        1
    } else if args.len() >= 2 && args[1] == "ask" {
        2
    } else {
        return Err(usage());
    };
    if start_idx < args.len() && args[start_idx] == "benchmark" {
        return Ok(CliMode::Benchmark(args[start_idx + 1..].to_vec()));
    }

    let mut idx = start_idx;
    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut file_path: Option<PathBuf> = None;
    let mut verbose_matrix = false;
    let mut horizon: Option<usize> = None;

    while idx < args.len() {
        match args[idx].as_str() {
            "--model" => {
                idx += 1;
                if idx >= args.len() {
                    return Err("Missing value after --model".to_string());
                }
                model_path = PathBuf::from(&args[idx]);
            }
            "--file" => {
                idx += 1;
                if idx >= args.len() {
                    return Err("Missing value after --file".to_string());
                }
                file_path = Some(PathBuf::from(&args[idx]));
            }
            "--horizon" => {
                idx += 1;
                if idx >= args.len() {
                    return Err("Missing value after --horizon".to_string());
                }
                let h = args[idx]
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --horizon value `{}`", args[idx]))?;
                if h == 0 {
                    return Err("--horizon must be >= 1".to_string());
                }
                horizon = Some(h);
            }
            "--verbose-matrix" => verbose_matrix = true,
            other => {
                return Err(format!("Unexpected argument `{other}`.\n{}", usage()));
            }
        }
        idx += 1;
    }

    match file_path {
        Some(f) => Ok(CliMode::Abduce(CliArgs {
            model_path,
            file_path: f,
            verbose_matrix,
            horizon,
        })),
        None => Err(usage()),
    }
}

fn usage() -> String {
    concat!(
        "Usage:\n",
        "  ask [--model <path>] --file <path> [--horizon N] [--verbose-matrix]\n",
        "  ask benchmark [--model <path>] [--trials N] [--min-len N]\n",
        "                [--max-len N] [--seed N] [--strict]"
    )
    .to_string()
}

fn summarize_operator(op: &Tensor) -> (f32, f32, f32) {
    let n = op.rows.min(op.cols);
    let mut trace = 0.0f32;
    let mut max_abs = 0.0f32;
    for i in 0..n {
        trace += op.get(i, i);
    }
    for &v in &op.data {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    (op.frobenius_norm(), trace, max_abs)
}

fn cmd_benchmark(args: &[String]) -> Result<(), String> {
    let mut model_path = String::from(DEFAULT_MODEL_PATH);
    let mut cfg = benchmark::BenchmarkConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = args
                    .get(i)
                    .ok_or_else(|| "Option --model requiert un chemin de fichier".to_string())?
                    .clone();
            }
            "--trials" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "Option --trials requiert un entier".to_string())?;
                cfg.trials_per_family = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valeur --trials invalide: {raw}"))?;
            }
            "--min-len" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "Option --min-len requiert un entier".to_string())?;
                cfg.min_len = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valeur --min-len invalide: {raw}"))?;
            }
            "--max-len" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "Option --max-len requiert un entier".to_string())?;
                cfg.max_len = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valeur --max-len invalide: {raw}"))?;
            }
            "--seed" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "Option --seed requiert un entier u64".to_string())?;
                cfg.seed = raw
                    .parse::<u64>()
                    .map_err(|_| format!("Valeur --seed invalide: {raw}"))?;
            }
            "--strict" => cfg.strict = true,
            other => return Err(format!("Argument inconnu pour benchmark: {other}")),
        }
        i += 1;
    }

    let model = load_or_train_model(Path::new(&model_path))?;
    let report = benchmark::evaluate_model_benchmark(&model, cfg);
    print!(
        "{}",
        benchmark::format_benchmark_report(&model_path, &model, cfg, &report)
    );
    if !report.s256_all_passed {
        return Err(format!(
            "Échec de l'invariance stricte S_256 (écart max = {:.3e})",
            report.s256_global_max_delta
        ));
    }
    if cfg.strict && report.global_validated_ratio < 0.75 {
        return Err(format!(
            "Mode --strict : taux global de validation insuffisant ({:.1}% < 75.0%)",
            report.global_validated_ratio * 100.0
        ));
    }
    Ok(())
}

fn load_or_train_model(path: &Path) -> Result<crate::abductor::PhisharpModel, String> {
    if path.exists() {
        load_model(path)
    } else {
        eprintln!(
            "[phisharp:init] Model `{}` not found. Training pure abduction procedure (S_256 content-free)...",
            path.display()
        );
        let trained =
            train_procedural_abductor(ModelConfig::default(), TrainConfig::default(), true);
        save_model(path, &trained)?;
        eprintln!(
            "[phisharp:init] Saved abductive model to `{}`.",
            path.display()
        );
        Ok(trained)
    }
}

fn main() {
    match parse_cli() {
        Ok(CliMode::Benchmark(bench_args)) => {
            if let Err(msg) = cmd_benchmark(&bench_args) {
                eprintln!("{msg}");
                process::exit(1);
            }
        }
        Ok(CliMode::Abduce(cli)) => run_abduction(cli),
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(1);
        }
    }
}

fn run_abduction(cli: CliArgs) {
    let model = match load_or_train_model(&cli.model_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[phisharp:error] {e}");
            process::exit(1);
        }
    };
    let perceived_bytes = match fs::read(&cli.file_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!(
                "[phisharp:error] Cannot read perceived effect `{}`: {e}",
                cli.file_path.display()
            );
            process::exit(1);
        }
    };

    let outcome =
        match StreamingAbductionEngine::process_progressive_effect(&model, &perceived_bytes) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("[phisharp:error] {e}");
                process::exit(1);
            }
        };

    let (op_norm, op_trace, op_max) = summarize_operator(&outcome.conclusion.operator);
    let seed_norm = outcome.conclusion.seed.frobenius_norm();
    let revisions = outcome
        .history
        .iter()
        .filter(|e| e.transition == ConjectureTransition::RevisedConjecture)
        .count();

    println!("=== PHISHARP :: ABDUCTION RÉFLEXIVE SANS CONTENU ===");
    println!("Modèle           : {}", cli.model_path.display());
    println!("Effet perçu      : {}", cli.file_path.display());
    println!(
        "Largeur perçue   : {} octets | Capacité calculée W_cap(M) : {} -> {} lignes (r_eff={:.2}, substrat={}x{})",
        outcome.total_perceived_len,
        outcome.initial_memory_capacity,
        outcome.final_memory_capacity,
        outcome.conclusion.effective_memory_rank,
        outcome.final_memory_rows,
        model.config.d_model
    );
    println!(
        "Classes S_256    : {} classe(s) d'équivalence relationnelle",
        outcome.equivalence_classes
    );
    println!();
    println!("--- ÉVOLUTION DES CONJECTURES & VÉRIFICATION PAR MOULE ---");
    for ev in &outcome.history {
        let tag = match ev.transition {
            ConjectureTransition::InitialConjecture => "INIT    ",
            ConjectureTransition::RetainedConjecture => "MAINTIEN",
            ConjectureTransition::RevisedConjecture => "RÉVISION",
        };
        println!(
            "[{tag}] effet[0..{:>3}] (fenêtre {}..{}) | W_cap(M)={:>2} (r_eff={:.2}) | Moule acc={:.2}% F1={:.2}% | régénère={} | statut={}",
            ev.observed_len,
            ev.window_start,
            ev.window_end,
            ev.calculated_capacity,
            ev.effective_memory_rank,
            ev.relational_accuracy * 100.0,
            ev.relational_f1 * 100.0,
            if ev.mold_regenerates { "OUI" } else { "NON" },
            if ev.still_conjecture {
                "CONJECTURE"
            } else {
                "EXPLICATION"
            }
        );
    }
    println!();
    println!("--- CONCLUSION / EXPLICATION CAUSALE ---");
    if outcome.conclusion.is_conjecture {
        if outcome.total_perceived_len > outcome.final_memory_capacity {
            println!(
                "Statut           : CONJECTURE (capacité calculée W_cap(M)={} < largeur réelle={}; l'effet dépasse la fenêtre littérale)",
                outcome.final_memory_capacity, outcome.total_perceived_len
            );
        } else {
            println!(
                "Statut           : CONJECTURE (le Moule n'atteint pas encore le seuil de régénération relationnelle)"
            );
        }
    } else {
        println!(
            "Statut           : EXPLICATION CAUSALE VALIDÉE (le Moule régénère intégralement l'effet perçu)"
        );
    }
    println!(
        "Passes réflexives: {} (delta point fixe = {:.6}) | Révisions de conjecture : {}",
        outcome.conclusion.reflexive_steps, outcome.conclusion.convergence_delta, revisions
    );
    println!(
        "Opérateur C      : forme ({}x{}), ||C||_F={:.4}, tr(C)={:.4}, max|C|={:.4}, ||c_0||={:.4}",
        outcome.conclusion.operator.rows,
        outcome.conclusion.operator.cols,
        op_norm,
        op_trace,
        op_max,
        seed_norm
    );
    println!(
        "Moule final      : précision relationnelle={:.2}%, F1={:.2}%, BCE={:.4}",
        outcome.final_mold_report.relational_accuracy * 100.0,
        outcome.final_mold_report.relational_f1 * 100.0,
        outcome.final_mold_report.bce_loss
    );

    let horizon = cli.horizon.unwrap_or(perceived_bytes.len() + 6);
    let transduction =
        model.transduce_self_explanation(&outcome.conclusion, &perceived_bytes, horizon);
    print!("{}", transduction.format_report());

    if cli.verbose_matrix {
        print!(
            "{}",
            outcome
                .conclusion
                .format_verbose_matrix(&outcome.final_mold_report, &perceived_bytes)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abductor::PhisharpModel;
    use crate::memory::permute_bytes;
    use crate::tensor::Rng;

    #[test]
    fn test_strict_s256_permutation_invariance() {
        let cfg = ModelConfig {
            initial_mem_rows: 16,
            max_mem_rows: 32,
            d_model: 16,
            d_hidden: 32,
            refl_steps: 4,
            conv_eps: 1e-4,
            mold_threshold: 0.85,
        };
        let model = PhisharpModel::new(cfg, 42);
        let mut rng = Rng::from_seed(999);
        let effect_a = b"ABACABACABAC";
        let effect_b = permute_bytes(effect_a, &mut rng);
        assert_ne!(effect_a.as_slice(), effect_b.as_slice());

        let mut mem_a = model.spawn_memory();
        let mut mem_b = model.spawn_memory();
        let conc_a = model.abduce_with_memory(effect_a, &mut mem_a, false);
        let conc_b = model.abduce_with_memory(&effect_b, &mut mem_b, false);

        for (va, vb) in conc_a.operator.data.iter().zip(&conc_b.operator.data) {
            assert!(
                (va - vb).abs() < 1e-5,
                "S_256 invariance violated in operator C"
            );
        }
        for (sa, sb) in conc_a.seed.data.iter().zip(&conc_b.seed.data) {
            assert!(
                (sa - sb).abs() < 1e-5,
                "S_256 invariance violated in seed c_0"
            );
        }
        assert_eq!(conc_a.calculated_capacity, conc_b.calculated_capacity);
        assert_eq!(conc_a.reflexive_steps, conc_b.reflexive_steps);

        let mold_a = model.verify_conclusion(&conc_a, effect_a);
        let mold_b = model.verify_conclusion(&conc_b, &effect_b);
        assert!((mold_a.relational_accuracy - mold_b.relational_accuracy).abs() < 1e-5);
    }

    #[test]
    fn test_dynamic_capacity_growth_beyond_d_model() {
        let cfg = ModelConfig {
            initial_mem_rows: 6,
            max_mem_rows: 24,
            d_model: 8,
            d_hidden: 16,
            refl_steps: 4,
            conv_eps: 1e-3,
            mold_threshold: 0.80,
        };
        let model = PhisharpModel::new(cfg, 123);
        let mut mem = model.spawn_memory();
        let initial_cap = mem.literal_capacity;
        assert_eq!(initial_cap, 6);

        let distinct_patterns: [&[u8]; 10] = [
            &[0, 1, 0, 1, 0, 1, 0, 1],
            &[0, 0, 1, 1, 0, 0, 1, 1],
            &[0, 1, 2, 0, 1, 2, 0, 1],
            &[0, 1, 0, 2, 0, 1, 0, 2],
            &[0, 0, 0, 1, 1, 1, 0, 0],
            &[0, 1, 2, 3, 3, 2, 1, 0],
            &[0, 1, 1, 0, 1, 0, 0, 1],
            &[0, 1, 2, 3, 0, 1, 2, 3],
            &[0, 0, 1, 0, 0, 2, 0, 0],
            &[0, 1, 2, 3, 4, 5, 6, 7],
        ];
        for pat in distinct_patterns {
            let w = pat.len().min(mem.literal_capacity);
            let _ = model.abduce_with_memory(&pat[..w], &mut mem, false);
        }

        assert!(
            mem.literal_capacity > cfg.d_model,
            "Calculated capacity W_cap(M)={} must scale beyond d_model={}",
            mem.literal_capacity,
            cfg.d_model
        );
    }

    #[test]
    fn test_acyclic_capacity_no_collapse() {
        let cfg = ModelConfig {
            initial_mem_rows: 10,
            max_mem_rows: 32,
            d_model: 16,
            d_hidden: 32,
            refl_steps: 4,
            conv_eps: 1e-3,
            mold_threshold: 0.85,
        };
        let model = PhisharpModel::new(cfg, 31415);
        let acyclic: Vec<u8> = (0..16u8).collect();
        let outcome = StreamingAbductionEngine::process_progressive_effect(&model, &acyclic)
            .expect("acyclic progressive abduction succeeds");
        assert!(
            outcome.final_memory_capacity >= 10,
            "Acyclic sequence must not collapse W_cap(M) (got {})",
            outcome.final_memory_capacity
        );
    }

    #[test]
    fn test_literal_capacity_keeps_conjecture_status() {
        let cfg = ModelConfig {
            initial_mem_rows: 4,
            max_mem_rows: 8,
            d_model: 16,
            d_hidden: 32,
            refl_steps: 4,
            conv_eps: 1e-3,
            mold_threshold: 0.80,
        };
        let train_cfg = TrainConfig {
            steps: 80,
            batch_size: 2,
            ..TrainConfig::default()
        };
        let model = train_procedural_abductor(cfg, train_cfg, false);
        let long_effect = b"XYXYXYXYXYXYXYXYXYXYXYXYXYXY";
        let outcome = StreamingAbductionEngine::process_progressive_effect(&model, long_effect)
            .expect("abduction succeeds");
        assert!(outcome.final_memory_capacity <= 8);
        assert_eq!(outcome.total_perceived_len, 28);
        assert!(
            outcome.conclusion.is_conjecture,
            "Conclusion must remain a conjecture when perceived length > calculated W_cap(M)"
        );
    }

    #[test]
    fn test_conjecture_revision_when_effect_expands() {
        let cfg = ModelConfig {
            initial_mem_rows: 6,
            max_mem_rows: 24,
            d_model: 24,
            d_hidden: 48,
            refl_steps: 4,
            conv_eps: 1e-3,
            mold_threshold: 0.85,
        };
        let train_cfg = TrainConfig {
            steps: 240,
            batch_size: 3,
            ..TrainConfig::default()
        };
        let model = train_procedural_abductor(cfg, train_cfg, false);
        let mut stream = StreamingAbductionEngine::new(&model);
        stream.push_perception(b"AAAA", false);
        stream.push_perception(b"BCDEFG", true);
        let outcome = stream.finalize().expect("finalize succeeds");
        assert_eq!(outcome.history.len(), 2);
        assert_eq!(
            outcome.history[1].transition,
            ConjectureTransition::RevisedConjecture,
            "Conjecture must change when the projected Mold fails to regenerate the expanded effect"
        );
    }

    #[test]
    fn test_phis_binary_roundtrip() {
        let cfg = ModelConfig {
            initial_mem_rows: 6,
            max_mem_rows: 24,
            d_model: 12,
            d_hidden: 24,
            refl_steps: 3,
            conv_eps: 1e-3,
            mold_threshold: 0.85,
        };
        let model = PhisharpModel::new(cfg, 777);
        let tmp_path = env::temp_dir().join("phisharp_test_roundtrip_v3.phis");
        save_model(&tmp_path, &model).expect("save_model");
        let loaded = load_model(&tmp_path).expect("load_model");
        let _ = fs::remove_file(&tmp_path);

        let mut mem1 = model.spawn_memory();
        let mut mem2 = loaded.spawn_memory();
        let sample = b"123123";
        let c1 = model.abduce_with_memory(sample, &mut mem1, false);
        let c2 = loaded.abduce_with_memory(sample, &mut mem2, false);
        assert_eq!(c1.operator.data, c2.operator.data);
        assert_eq!(c1.seed.data, c2.seed.data);
        assert_eq!(c1.calculated_capacity, c2.calculated_capacity);
    }

    #[test]
    fn test_end_to_end_streaming_transduction_into_effect_alphabet() {
        let cfg = ModelConfig {
            initial_mem_rows: 10,
            max_mem_rows: 32,
            d_model: 16,
            d_hidden: 32,
            refl_steps: 4,
            conv_eps: 1e-3,
            mold_threshold: 0.85,
        };
        let model = PhisharpModel::new(cfg, 2026);
        let effect = b"XYZXYZXYZXYZ";
        let outcome = StreamingAbductionEngine::process_progressive_effect(&model, effect)
            .expect("progressive abduction succeeds");
        let trans = model.transduce_self_explanation(&outcome.conclusion, effect, effect.len() + 6);
        assert_eq!(trans.alphabet.len(), 3);
        assert_eq!(trans.transduced_bytes.len(), 18);
        assert!(trans.transduced_bytes.iter().all(|b| b"XYZ".contains(b)));
    }
}
