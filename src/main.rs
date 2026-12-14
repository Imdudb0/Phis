#![forbid(unsafe_code)]

mod abductor;
mod autograd;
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

struct CliArgs {
    model_path: PathBuf,
    file_path: PathBuf,
}

fn parse_cli() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().collect();
    if args.is_empty() {
        return Err(usage());
    }

    // Support both:
    //   `phisharp ask --model out/sharp.phis --file perceived.eff`
    // and direct invocation via symlink/alias:
    //   `ask --model out/sharp.phis --file perceived.eff`
    let invoked_as_ask = Path::new(&args[0])
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s == "ask")
        .unwrap_or(false);

    let mut idx = if invoked_as_ask {
        1
    } else if args.len() >= 2 && args[1] == "ask" {
        2
    } else {
        return Err(usage());
    };

    let mut model_path: Option<PathBuf> = None;
    let mut file_path: Option<PathBuf> = None;

    while idx < args.len() {
        match args[idx].as_str() {
            "--model" => {
                idx += 1;
                if idx >= args.len() {
                    return Err("Missing value after --model".to_string());
                }
                model_path = Some(PathBuf::from(&args[idx]));
            }
            "--file" => {
                idx += 1;
                if idx >= args.len() {
                    return Err("Missing value after --file".to_string());
                }
                file_path = Some(PathBuf::from(&args[idx]));
            }
            other => {
                return Err(format!("Unexpected argument `{other}`.\n{}", usage()));
            }
        }
        idx += 1;
    }

    match (model_path, file_path) {
        (Some(m), Some(f)) => Ok(CliArgs {
            model_path: m,
            file_path: f,
        }),
        _ => Err(usage()),
    }
}

fn usage() -> String {
    "Usage: ask --model out/sharp.phis --file perceived.eff".to_string()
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

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(1);
        }
    };

    // Load trained abductive procedure `.phis`, or synthesize & train procedurally if absent
    let model = if cli.model_path.exists() {
        match load_model(&cli.model_path) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[phisharp:error] {e}");
                process::exit(1);
            }
        }
    } else {
        eprintln!(
            "[phisharp:init] Model `{}` not found. Training pure abduction procedure (S_256 content-free)...",
            cli.model_path.display()
        );
        let trained = train_procedural_abductor(
            ModelConfig::default(),
            TrainConfig::default(),
            true,
        );
        if let Err(e) = save_model(&cli.model_path, &trained) {
            eprintln!("[phisharp:error] {e}");
            process::exit(1);
        }
        eprintln!(
            "[phisharp:init] Saved abductive model to `{}`.",
            cli.model_path.display()
        );
        trained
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

    let outcome = match StreamingAbductionEngine::process_progressive_effect(&model, &perceived_bytes)
    {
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
        "Largeur perçue   : {} octets | Capacité mémoire matricielle (W_cap) : {} lignes",
        outcome.total_perceived_len, outcome.memory_capacity
    );
    println!(
        "Classes S_256    : {} classe(s) d'équivalence relationnelle",
        outcome.equivalence_classes
    );
    println!();

    println!("--- ÉVOLUTION DES CONJECTURES & VÉRIFICATION PAR MOULE ---");
    for ev in &outcome.history {
        let tag = match ev.transition {
            ConjectureTransition::InitialConjecture => "INIT   ",
            ConjectureTransition::RetainedConjecture => "MAINTIEN",
            ConjectureTransition::RevisedConjecture => "RÉVISION",
        };
        println!(
            "[{tag}] effet[0..{:>3}] (fenêtre {}..{}) | Moule acc={:.2}% F1={:.2}% | régénère={} | statut={}",
            ev.observed_len,
            ev.window_start,
            ev.window_end,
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
        if outcome.total_perceived_len > outcome.memory_capacity {
            println!(
                "Statut           : CONJECTURE (capacité W_cap={} < largeur réelle={}; l'effet dépasse la fenêtre littérale)",
                outcome.memory_capacity, outcome.total_perceived_len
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::permute_bytes;
    use crate::tensor::Rng;

    #[test]
    fn test_strict_s256_permutation_invariance() {
        let cfg = ModelConfig {
            w_cap: 16,
            d_model: 16,
            d_hidden: 32,
            refl_steps: 3,
            conv_eps: 1e-4,
            mold_threshold: 0.85,
        };
        let model = PhisharpModel::new(cfg, 42);
        let mut rng = Rng::from_seed(999);

        let effect_a = b"ABACABACABAC";
        let effect_b = permute_bytes(effect_a, &mut rng);
        assert_ne!(effect_a.as_slice(), effect_b.as_slice());

        let conc_a = model.abduce_window(effect_a, false);
        let conc_b = model.abduce_window(&effect_b, false);

        // Causal operator C, seed c_0, and memory snapshot must be identical under any pi in S_256
        for (va, vb) in conc_a.operator.data.iter().zip(&conc_b.operator.data) {
            assert!((va - vb).abs() < 1e-6, "S_256 invariance violated in operator C");
        }
        for (sa, sb) in conc_a.seed.data.iter().zip(&conc_b.seed.data) {
            assert!((sa - sb).abs() < 1e-6, "S_256 invariance violated in seed c_0");
        }

        let mold_a = model.verify_conclusion(&conc_a, effect_a);
        let mold_b = model.verify_conclusion(&conc_b, &effect_b);
        assert!((mold_a.relational_accuracy - mold_b.relational_accuracy).abs() < 1e-6);
    }

    #[test]
    fn test_literal_capacity_keeps_conjecture_status() {
        let cfg = ModelConfig {
            w_cap: 8,
            d_model: 16,
            d_hidden: 32,
            refl_steps: 3,
            conv_eps: 1e-3,
            mold_threshold: 0.80,
        };
        let train_cfg = TrainConfig {
            steps: 120,
            ..TrainConfig::default()
        };
        let model = train_procedural_abductor(cfg, train_cfg, false);

        // Effect length 20 > w_cap 8: must remain a conjecture even when periodic
        let long_effect = b"XYXYXYXYXYXYXYXYXYXY";
        let outcome = StreamingAbductionEngine::process_progressive_effect(&model, long_effect)
            .expect("abduction succeeds");

        assert_eq!(outcome.memory_capacity, 8);
        assert_eq!(outcome.total_perceived_len, 20);
        assert!(
            outcome.conclusion.is_conjecture,
            "Conclusion must remain a conjecture when perceived length > W_cap"
        );
    }

    #[test]
    fn test_conjecture_revision_when_effect_expands() {
        let cfg = ModelConfig {
            w_cap: 16,
            d_model: 16,
            d_hidden: 32,
            refl_steps: 3,
            conv_eps: 1e-3,
            mold_threshold: 0.85,
        };
        let train_cfg = TrainConfig {
            steps: 240,
            ..TrainConfig::default()
        };
        let model = train_procedural_abductor(cfg, train_cfg, false);

        let mut stream = StreamingAbductionEngine::new(&model);
        // Step 1: Constant prefix "AAAA" -> conjecture explains constant identity
        stream.push_perception(b"AAAA", false);
        // Step 2: Effect expands into alternating regime "BBBBCCCC" -> old Mold breaks!
        stream.push_perception(b"BBBBCCCC", true);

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
            w_cap: 12,
            d_model: 12,
            d_hidden: 24,
            refl_steps: 2,
            conv_eps: 1e-3,
            mold_threshold: 0.85,
        };
        let model = PhisharpModel::new(cfg, 777);
        let tmp_path = env::temp_dir().join("phisharp_test_roundtrip.phis");

        save_model(&tmp_path, &model).expect("save_model");
        let loaded = load_model(&tmp_path).expect("load_model");
        let _ = fs::remove_file(&tmp_path);

        let sample = b"123123123";
        let c1 = model.abduce_window(sample, false);
        let c2 = loaded.abduce_window(sample, false);
        assert_eq!(c1.operator.data, c2.operator.data);
        assert_eq!(c1.seed.data, c2.seed.data);
    }
}
