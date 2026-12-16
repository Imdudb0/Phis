mod abducer;
mod autograd;
mod math;
mod memory;
mod neural;
mod trainer;

use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use abducer::abduce_perception;
use neural::{ModelConfig, PhisModel};
use trainer::{TrainConfig, train_model};

fn print_usage() {
    eprintln!(
        "Phisharp — Moteur d'abduction générale 100% connexionniste\n\n\
         Requêtes:\n\
           phisharp ask --model out/sharp.phis --file perceived.eff\n\n\
         Entraînement de la procédure:\n\
           phisharp train --out out/sharp.phis [--steps 700 --cap-len 48 --cap-width 32 --seed 20250117]"
    );
}

fn cmd_ask(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut file_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                if i >= args.len() {
                    return Err("Argument manquant après --model".into());
                }
                model_path = Some(args[i].clone());
            }
            "--file" => {
                i += 1;
                if i >= args.len() {
                    return Err("Argument manquant après --file".into());
                }
                file_path = Some(args[i].clone());
            }
            other => return Err(format!("Option inconnue pour ask: {}", other)),
        }
        i += 1;
    }

    let model_path = model_path.ok_or("Option requise manquante: --model <chemin>")?;
    let file_path = file_path.ok_or("Option requise manquante: --file <chemin>")?;

    let model = PhisModel::load_from_file(&model_path).map_err(|e| {
        format!(
            "Impossible de charger le modèle '{}': {} (lancez d'abord `phisharp train --out {}`)",
            model_path, e, model_path
        )
    })?;
    let bytes = fs::read(&file_path)
        .map_err(|e| format!("Impossible de lire la perception '{}': {}", file_path, e))?;

    let t0 = Instant::now();
    let report = abduce_perception(&model, &bytes);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== PHISHARP :: ABDUCTION CAUSALE ===");
    println!("fichier_effet         : {}", file_path);
    println!(
        "perception_reelle     : longueur={} octets | largeur={} classes",
        report.real_len, report.real_width
    );
    println!(
        "memoire_matricielle   : capacite={}x{} (en_un_coup={})",
        report.cap_len, report.cap_width, report.single_shot_capacity_sufficient
    );

    println!("\n-- Observation réflexive (hypothèses sur hypothèses) --");
    for lvl in &report.reflex_levels {
        println!(
            "  profondeur={} : classes_workspace={} | porte_ecriture_M={:.3}",
            lvl.depth, lvl.active_classes, lvl.mean_gate
        );
    }

    println!("\n-- Dynamique de conjecture et vérification du Moule --");
    for st in &report.stages {
        let nature = if st.is_conjecture { "CONJECTURE" } else { "COMPLETE" };
        let surv = match st.prev_mold_survived {
            None => "initiale",
            Some(true) => "moule_maintenu",
            Some(false) => "MOULE_REFUTE -> CONCLUSION_MODIFIEE",
        };
        println!(
            "  [etape {} | {}] percu=({} octets, {} classes) | {} | perm={:.3} paires={:.3} bij={} meta={:.3} | {}",
            st.stage_idx,
            nature,
            st.perceived_len,
            st.perceived_width,
            surv,
            st.metrics.perm_score,
            st.metrics.pair_acc,
            st.metrics.strict_bijection,
            st.metrics.meta_score,
            st.causal_summary
        );
    }

    let verdict = if !report.final_retained {
        "CONCLUSION_REJETEE (le Moule ne régénère pas l'effet au niveau relationnel)"
    } else if report.final_is_conjecture {
        "CONJECTURE_RETENUE_SUR_FLUX (capacité matricielle en un coup < dimensions réelles ; révisable si l'effet s'élargit)"
    } else {
        "CONCLUSION_RETENUE (Moule vérifié : régénération méta-relationnelle complète à permutation près)"
    };

    let preview_len = report.final_mold_canon.len().min(64);
    let preview: Vec<String> = report.final_mold_canon[..preview_len]
        .iter()
        .map(|c| c.to_string())
        .collect();
    let suffix = if report.final_mold_canon.len() > preview_len {
        " ..."
    } else {
        ""
    };

    println!("\n-- Conclusion (Explication de la cause) --");
    println!("verdict               : {}", verdict);
    println!("explication           : {}", report.final_causal_summary);
    println!(
        "moule_canonique       : [{}{}]",
        preview.join(" "),
        suffix
    );
    println!(
        "metriques_moule       : perm={:.4} | paires={:.4} | bijection={} | meta_rel={:.4}",
        report.final_metrics.perm_score,
        report.final_metrics.pair_acc,
        report.final_metrics.strict_bijection,
        report.final_metrics.meta_score
    );
    println!("latence               : {:.2} ms", elapsed_ms);
    Ok(())
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let mut out_path = String::from("out/sharp.phis");
    let mut cfg = ModelConfig::default();
    let mut tcfg = TrainConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = args.get(i).ok_or("Argument manquant après --out")?.clone();
            }
            "--steps" => {
                i += 1;
                tcfg.steps = args
                    .get(i)
                    .ok_or("Argument manquant après --steps")?
                    .parse()
                    .map_err(|_| "Valeur invalide pour --steps")?;
            }
            "--cap-len" => {
                i += 1;
                cfg.cap_len = args
                    .get(i)
                    .ok_or("Argument manquant après --cap-len")?
                    .parse()
                    .map_err(|_| "Valeur invalide pour --cap-len")?;
            }
            "--cap-width" => {
                i += 1;
                cfg.cap_width = args
                    .get(i)
                    .ok_or("Argument manquant après --cap-width")?
                    .parse()
                    .map_err(|_| "Valeur invalide pour --cap-width")?;
            }
            "--seed" => {
                i += 1;
                tcfg.seed = args
                    .get(i)
                    .ok_or("Argument manquant après --seed")?
                    .parse()
                    .map_err(|_| "Valeur invalide pour --seed")?;
            }
            other => return Err(format!("Option inconnue pour train: {}", other)),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let model = train_model(cfg.clone(), tcfg.clone());
    model
        .save_to_file(&out_path)
        .map_err(|e| format!("Erreur de sauvegarde '{}': {}", out_path, e))?;
    println!(
        "Modèle Phisharp sauvegardé dans '{}' (cap={}x{}, steps={}, {:.2}s)",
        out_path,
        cfg.cap_len,
        cfg.cap_width,
        tcfg.steps,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }
    let res = match args[1].as_str() {
        "ask" => cmd_ask(&args[2..]),
        "train" => cmd_train(&args[2..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("Commande inconnue: {}", other)),
    };
    if let Err(msg) = res {
        eprintln!("Erreur: {}", msg);
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::Tape;
    use crate::math::Rng;
    use crate::memory::MatrixMemory;

    #[test]
    fn test_autograd_finite_differences() {
        let mut rng = Rng::new(42);
        let x_init: Vec<f32> = (0..16).map(|_| rng.normal(0.5)).collect();
        let w_init: Vec<f32> = (0..16).map(|_| rng.normal(0.5)).collect();
        let target: Vec<f32> = (0..16).map(|i| if i % 5 == 0 { 1.0 } else { 0.0 }).collect();

        let eval = |x_vec: &[f32]| -> (f32, Vec<f32>) {
            let mut tape = Tape::new();
            let x = tape.input(4, 4, x_vec.to_vec());
            let w = tape.input(4, 4, w_init.clone());
            let h = tape.gelu(tape.layernorm_rows(tape.matmul(x, w)));
            let p = tape.softmax_rows(h);
            let eq = tape.matmul_nt(p, p);
            let d = tape.diag_offsets(eq, &[-1, 1]);
            let s = tape.shift_pairwise(eq, 1);
            let l1 = tape.mse(eq, target.clone());
            let l2 = tape.scale(tape.sum_all(d), 0.05);
            let l3 = tape.scale(tape.sum_all(s), 0.05);
            let loss = tape.add(tape.add(l1, l2), l3);
            tape.backward(loss);
            (tape.data(loss)[0], tape.grads[x.0].clone())
        };

        let (_, ana_grad) = eval(&x_init);
        let eps = 1e-3f32;
        for idx in 0..x_init.len() {
            let mut xp = x_init.clone();
            let mut xm = x_init.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let (lp, _) = eval(&xp);
            let (lm, _) = eval(&xm);
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - ana_grad[idx]).abs() < 5e-3,
                "Gradient mismatch at {}: num={} ana={}",
                idx,
                num,
                ana_grad[idx]
            );
        }
    }

    #[test]
    fn test_value_permutation_invariance() {
        let model = PhisModel::new(
            ModelConfig {
                cap_len: 16,
                cap_width: 12,
                d_model: 16,
                d_cause: 16,
                d_state: 12,
                reflex_depth: 3,
            },
            777,
        );
        let raw = vec![10u8, 20, 30, 10, 20, 30, 10, 20, 30];
        let mut rng = Rng::new(999);
        let perm = rng.permute_bytes();
        let permuted: Vec<u8> = raw.iter().map(|&b| perm[b as usize]).collect();

        let rep_a = abduce_perception(&model, &raw);
        let rep_b = abduce_perception(&model, &permuted);

        assert_eq!(rep_a.final_mold_canon, rep_b.final_mold_canon);
        assert!((rep_a.final_metrics.perm_score - rep_b.final_metrics.perm_score).abs() < 1e-6);
        for (&za, &zb) in rep_a.final_z.iter().zip(rep_b.final_z.iter()) {
            assert!((za - zb).abs() < 1e-5, "Z diffère sous permutation: {} vs {}", za, zb);
        }
    }

    #[test]
    fn test_mold_regeneration_and_abduction() {
        let cfg = ModelConfig {
            cap_len: 20,
            cap_width: 12,
            d_model: 24,
            d_cause: 24,
            d_state: 16,
            reflex_depth: 3,
        };
        let tcfg = TrainConfig { steps: 80, lr: 0.004, seed: 1234 };
        let model = train_model(cfg, tcfg);

        // Séquence périodique inédite avec valeurs arbitraires
        let effect = vec![0xA1, 0xF0, 0x3C, 0xA1, 0xF0, 0x3C, 0xA1, 0xF0, 0x3C, 0xA1, 0xF0, 0x3C];
        let report = abduce_perception(&model, &effect);
        assert!(report.single_shot_capacity_sufficient);
        assert!(report.final_retained, "Le Moule doit régénérer l'effet: {:?}", report.final_metrics);
        assert!(report.final_metrics.strict_bijection);
    }

    #[test]
    fn test_conjecture_falsification_on_enlarged_effect() {
        let cfg = ModelConfig {
            cap_len: 8,
            cap_width: 10,
            d_model: 16,
            d_cause: 24,
            d_state: 16,
            reflex_depth: 2,
        };
        let tcfg = TrainConfig { steps: 40, lr: 0.004, seed: 456 };
        let model = train_model(cfg, tcfg);

        // 8 premiers octets = alternance 2 valeurs ; ensuite l'effet s'élargit avec de nouvelles classes
        let effect = vec![
            1u8, 2, 1, 2, 1, 2, 1, 2,
            3, 4, 5, 6, 3, 4, 5, 6,
        ];
        let report = abduce_perception(&model, &effect);
        assert!(!report.single_shot_capacity_sufficient);
        assert!(report.stages.len() >= 2);
        assert!(report.stages[0].is_conjecture);
        assert!(
            report.stages.iter().any(|s| s.prev_mold_survived == Some(false) && s.conclusion_changed),
            "La conjecture initiale doit être réfutée lors de l'élargissement de l'effet"
        );
    }

    #[test]
    fn test_phis_save_load_roundtrip() {
        let cfg = ModelConfig {
            cap_len: 12,
            cap_width: 8,
            d_model: 16,
            d_cause: 16,
            d_state: 12,
            reflex_depth: 2,
        };
        let m1 = PhisModel::new(cfg, 88);
        let mut mem = MatrixMemory::new(12, 8);
        assert_eq!(mem.cells.len(), 96);
        mem.reset();

        let tmp = std::env::temp_dir().join("phisharp_roundtrip_test.phis");
        m1.save_to_file(&tmp).unwrap();
        let m2 = PhisModel::load_from_file(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);

        assert_eq!(m1.store.tensors.len(), m2.store.tensors.len());
        for (a, b) in m1.store.tensors.iter().zip(m2.store.tensors.iter()) {
            assert_eq!(a.data, b.data);
        }
    }
}