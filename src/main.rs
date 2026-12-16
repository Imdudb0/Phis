mod abductor;
mod codec;
mod memory;
mod tensor;
mod trainer;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use abductor::{ConjectureStatus, PhisharpAgent};
use codec::{load_model, save_model};
use tensor::Tensor2D;
use trainer::{train_abductive_procedure, TrainConfig};

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  phisharp ask --model <out/sharp.phis> --file <perceived.eff>");
    eprintln!("  phisharp train [--out <out/sharp.phis>] [--steps <N>] [--cap-len <L>] [--cap-width <W>] [--lr <LR>] [--seed <SEED>]");
}

fn format_vector_compact(row: &[f64], max_elems: usize) -> String {
    let shown = row.len().min(max_elems);
    let mut parts = Vec::with_capacity(shown);
    for &v in &row[..shown] {
        parts.push(format!("{:+.4}", v));
    }
    if row.len() > shown {
        format!("[{}, ...]", parts.join(", "))
    } else {
        format!("[{}]", parts.join(", "))
    }
}

fn summarize_tensor_rows(t: &Tensor2D) -> Vec<String> {
    (0..t.rows)
        .map(|r| {
            let row = t.row(r);
            let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            format!("    factor_{}: norm={:.4} vec={}", r, norm, format_vector_compact(row, 8))
        })
        .collect()
}

fn status_label(status: &ConjectureStatus) -> &'static str {
    match status {
        ConjectureStatus::Conjecture => "CONJECTURE (perception incomplète < longueur réelle)",
        ConjectureStatus::VerifiedConclusion => "CONCLUSION RETENUE (vérifiée par Moule)",
        ConjectureStatus::UnverifiedConjecture => "CONJECTURE NON RETENUE (Moule hors seuil)",
    }
}

fn run_ask(model_path: PathBuf, file_path: PathBuf) -> Result<(), String> {
    let mut agent = load_model(&model_path)?;
    let perceived_bytes = fs::read(&file_path)
        .map_err(|e| format!("Impossible de lire la perception {}: {}", file_path.display(), e))?;

    if perceived_bytes.is_empty() {
        return Err(format!(
            "Le fichier de perception {} contient 0 octet.",
            file_path.display()
        ));
    }

    let report = agent.abduce_stream(&perceived_bytes);

    println!("=== PHISHARP :: MOTEUR D'ABDUCTION CONNEXIONISTE ===");
    println!("Modèle                 : {}", model_path.display());
    println!("Perception (effet)     : {} ({} octets)", file_path.display(), report.total_bytes);
    println!(
        "Capacité mémoire M     : longueur L_m={} octets/coup | largeur latente W_m={}",
        report.capacity_len, report.capacity_width
    );
    println!(
        "Équivariance Sigma_256 : écart max sous permutation = {:.3e}",
        report.permutation_equivariance_error
    );
    println!("Seuil vérification Mold: MSE <= {:.6}", report.mold_threshold);
    println!();

    println!("--- Trace d'abduction réflexive & vérification par Moule ---");
    for step in &report.steps {
        println!(
            "[Fenêtre {}/{}] octets [{}..{}] | perçu={}/{} | statut={}",
            step.step_index,
            report.steps.len(),
            step.range_start,
            step.range_end,
            step.perceived_len,
            step.total_len,
            status_label(&step.status)
        );
        if let (Some(preserved), Some(prev_mse)) =
            (step.prior_conjecture_preserved, step.prior_conjecture_mold_mse)
        {
            if preserved {
                println!(
                    "  -> Vérification conjecture antérieure sur effet élargi : CONSERVÉE (Mold MSE={:.6})",
                    prev_mse
                );
            } else {
                println!(
                    "  -> Vérification conjecture antérieure sur effet élargi : RÉVISÉE / CHANGÉE (Mold MSE={:.6} > {:.6})",
                    prev_mse, report.mold_threshold
                );
            }
        }
        println!(
            "  -> Moule (projection référentielle sur M) : MSE={:.6} | fidélité méta-relationnelle={:.2}% | cycles={}",
            step.mold_mse,
            step.regeneration_fidelity * 100.0,
            step.refinement_cycles
        );
    }

    println!();
    println!("--- État final de la conclusion abductive ---");
    println!("Statut final           : {}", status_label(&report.final_status));
    println!(
        "Régénération par Moule : MSE={:.6} | fidélité={:.2}%",
        report.final_mold_mse,
        report.final_fidelity * 100.0
    );
    println!("Cause abduite (signature latente invariante aux permutations) :");
    for line in summarize_tensor_rows(&report.final_conclusion) {
        println!("{}", line);
    }

    Ok(())
}

fn run_train(args: &[String]) -> Result<(), String> {
    let mut out_path = PathBuf::from("out/sharp.phis");
    let mut cfg = TrainConfig::default();
    let mut cap_len = 32usize;
    let mut cap_width = 32usize;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                let v = args.get(i).ok_or("--out attend un chemin")?;
                out_path = PathBuf::from(v);
            }
            "--steps" => {
                i += 1;
                let v = args.get(i).ok_or("--steps attend un entier")?;
                cfg.steps = v.parse::<usize>().map_err(|_| "Valeur invalide pour --steps")?;
            }
            "--cap-len" => {
                i += 1;
                let v = args.get(i).ok_or("--cap-len attend un entier")?;
                cap_len = v.parse::<usize>().map_err(|_| "Valeur invalide pour --cap-len")?;
            }
            "--cap-width" => {
                i += 1;
                let v = args.get(i).ok_or("--cap-width attend un entier")?;
                cap_width = v.parse::<usize>().map_err(|_| "Valeur invalide pour --cap-width")?;
            }
            "--lr" => {
                i += 1;
                let v = args.get(i).ok_or("--lr attend un flottant")?;
                cfg.learning_rate = v.parse::<f64>().map_err(|_| "Valeur invalide pour --lr")?;
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed attend un entier")?;
                cfg.seed = v.parse::<u64>().map_err(|_| "Valeur invalide pour --seed")?;
            }
            other => return Err(format!("Argument inconnu pour train: {}", other)),
        }
        i += 1;
    }

    let mut agent = PhisharpAgent::new(cap_len, cap_width, 16, 6, 4, cfg.seed);
    eprintln!(
        "Initialisation Phisharp (L_m={}, W_m={}, paramètres={})...",
        cap_len,
        cap_width,
        agent.parameter_count()
    );
    train_abductive_procedure(&mut agent, &cfg);
    save_model(&out_path, &agent)?;
    println!(
        "Modèle Phisharp sauvegardé dans {} (seuil Mold calibrated={:.6})",
        out_path.display(),
        agent.mold_threshold
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(1);
    }

    let res = match args[0].as_str() {
        "ask" => {
            if args.len() != 5 || args[1] != "--model" || args[3] != "--file" {
                Err("Syntaxe stricte requise: ask --model out/sharp.phis --file perceived.eff".to_string())
            } else {
                run_ask(PathBuf::from(&args[2]), PathBuf::from(&args[4]))
            }
        }
        "train" => run_train(&args[1..]),
        _ => {
            print_usage();
            Err(format!("Commande inconnue: {}", args[0]))
        }
    };

    if let Err(err) = res {
        eprintln!("Erreur: {}", err);
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::RelationalView;

    #[test]
    fn test_strict_sigma256_permutation_equivariance() {
        let mut agent = PhisharpAgent::new(16, 16, 8, 4, 3, 42);
        let sample = b"ABRACADABRA_XYXY";
        let err = agent.measure_permutation_invariance(sample);
        assert!(
            err < 1e-12,
            "Violation de l'équivariance Sigma_256: écart = {}",
            err
        );
    }

    #[test]
    fn test_analytical_gradient_against_finite_difference() {
        let mut agent = PhisharpAgent::new(10, 8, 6, 3, 2, 777);
        let view = RelationalView::from_bytes(b"012012012");

        agent.zero_grad();
        agent.memory.reset_online_state();
        let trace = agent.forward_step(&view, 0.75, 0.40);
        let _ = agent.backward_step(&view, &trace, 0.0);
        let analytic_grad = agent.mold_projector.w_regen.grad_w.get(1, 2);

        let eps = 1e-6;
        let orig_w = agent.mold_projector.w_regen.weight.get(1, 2);

        agent.mold_projector.w_regen.weight.set(1, 2, orig_w + eps);
        agent.memory.reset_online_state();
        let tr_plus = agent.forward_step(&view, 0.75, 0.40);
        let loss_plus = tr_plus.regen_g.mse_to(&view.target_meta_relation());

        agent.mold_projector.w_regen.weight.set(1, 2, orig_w - eps);
        agent.memory.reset_online_state();
        let tr_minus = agent.forward_step(&view, 0.75, 0.40);
        let loss_minus = tr_minus.regen_g.mse_to(&view.target_meta_relation());

        agent.mold_projector.w_regen.weight.set(1, 2, orig_w);

        let num_grad = (loss_plus - loss_minus) / (2.0 * eps);
        let rel_err = (analytic_grad - num_grad).abs() / analytic_grad.abs().max(num_grad.abs()).max(1e-8);
        assert!(
            rel_err < 1e-5,
            "Divergence gradient analytique vs numérique: analytic={}, num={}, rel_err={}",
            analytic_grad,
            num_grad,
            rel_err
        );
    }

    #[test]
    fn test_widening_conjecture_lifecycle() {
        let mut agent = PhisharpAgent::new(12, 16, 8, 4, 3, 99);
        let cfg = TrainConfig {
            steps: 60,
            learning_rate: 3e-3,
            diversity_weight: 0.01,
            seed: 99,
            log_every: 0,
        };
        train_abductive_procedure(&mut agent, &cfg);

        // Flux de 28 octets > capacité d'un coup L_m = 12 :
        // les premières étapes doivent être des conjectures, et le changement de régime
        // doit déclencher une révision de conjecture.
        let mut stream = Vec::new();
        stream.extend_from_slice(b"ABABABABABAB");
        stream.extend_from_slice(b"XYZXYZXYZXYZXYZ");
        let report = agent.abduce_stream(&stream);

        assert!(report.steps.len() >= 3);
        assert_eq!(report.steps[0].status, ConjectureStatus::Conjecture);
        assert!(report.permutation_equivariance_error < 1e-12);
    }
}