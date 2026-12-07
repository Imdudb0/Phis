mod autodiff;
mod model;
mod phi_sharp;
mod projection;
mod ptgrs;
mod seeker;
mod seq;
mod train;
mod iit;
mod calc;
mod veracity;
mod windows;
mod jv2;

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;

use autodiff::{Rng64, Tape};
use model::{infer_mh_for_seq, infer_span_slots_for_seq, ModelConfig, Params};
use phi_sharp::{eval_phi_sharp_differentiable, eval_phi_sharp_f64};
use projection::{eval_projection_differentiable, unfold_fast};
use ptgrs::canonical_eval_suite;
use seeker::{seek_differentiable, seek_fast};
use seq::{build_seq_data, HardSoftSeq, SoftSeq};
use train::{run_training, TrainConfig};

fn print_usage() {
    eprintln!("Phisharp — Modèle de compréhension générale par abduction (Rust pur CPU)");
    eprintln!("Usage:");
    eprintln!("  phisharp train [--steps N] [--batch N] [--lr F] [--lambda-proj F] [--eval-every N] [--t-seek N] [--seed U] [--out out/sharp.phis]");
    eprintln!("  phisharp ask --model out/sharp.phis --file perceived.eff [--verbose]");
    eprintln!("  phisharp test");
}

/// Exécution d'inférence `ask --model out/sharp.phis --file perceived.eff` :
/// - Zéro calcul de coupure MIP à l'inférence
/// - Délibération continue du chercheur asymétrique équivariant -> cause H(T)
/// - Dépliement projectif en octets bruts dans l'alphabet auto-spécifié de perceived.eff.
fn run_ask(model_path: &PathBuf, eff_path: &PathBuf, verbose: bool) -> io::Result<()> {
    let params = Params::load(model_path)?;
    let eff = fs::read(eff_path)?;
    if eff.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Le fichier perceived.eff doit contenir au moins 2 octets.",
        ));
    }

    let seq = build_seq_data(&eff);
    let cfg = params.cfg;
    let m_h = infer_mh_for_seq(&seq, &cfg);
    let m_span = infer_span_slots_for_seq(&seq, &cfg);

    // Seed dérivée uniquement de la structure relationnelle (classes d'équivalence),
    // garantissant l'invariance exacte par permutation d'alphabet à l'inférence.
    let mut struct_hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &c in &seq.y {
        struct_hash ^= c as u64;
        struct_hash = struct_hash.wrapping_mul(0x0100_0000_01B3);
    }
    let mut rng = Rng64::new(struct_hash);

    let hseq = HardSoftSeq::from_seq_data(&seq);
    let cause = seek_fast(&params, &hseq, m_span, m_h, cfg.t_seek, &mut rng);

    let max_out_bytes = seq.y.len().clamp(8, 256);
    let unfold = unfold_fast(&params, &cause, &seq, max_out_bytes);

    if verbose {
        eprintln!(
            "[ask] L={} octets | C={} classes | M_span={} (multi-octets utilisés={}) | M_H={} | |Y|={} octets",
            eff.len(),
            seq.c,
            m_span,
            cause.unit_seq.num_multi_byte_used,
            m_h,
            unfold.emitted_bytes.len()
        );
    }

    let mut stdout = io::stdout().lock();
    stdout.write_all(&unfold.emitted_bytes)?;
    stdout.flush()?;
    Ok(())
}

/// Suite de vérification end-to-end (zéro mock) :
/// 1) Exactitude Danskin f64 vs Tape (M_H=2 et fenêtrage M_H=6)
/// 2) Gradients analytiques vs différences finies (seeker + phi_sharp + projection)
/// 3) Invariance stricte par permutation d'alphabet (score et sortie Y permutée)
/// 4) Sérialisation binaire sharp.phis bit-à-bit.
fn run_self_tests() -> Result<(), String> {
    println!("=========================================================================================");
    println!("PHISHARP SELF-TESTS (EXACTITUDE DANSKIN, GRADIENTS FINIS, INVARIANCE ALPHABET, M_H=6)");
    println!("=========================================================================================");

    let cfg = ModelConfig::default();
    let mut rng = Rng64::new(0x1234_5678_9ABC_DEF0);
    let params = Params::init_random(cfg, &mut rng);
    let suite = canonical_eval_suite();

    // -------------------------------------------------------------------------
    // TEST 1 : Exactitude f64 vs Tape (Danskin) sur fenêtre unique (M_H=2) et multi-fenêtres (M_H=6)
    // -------------------------------------------------------------------------
    for &idx in &[1usize, 4usize] {
        let ep = &suite[idx];
        let m_span = infer_span_slots_for_seq(&ep.seq, &cfg);
        let m_h = ep.hidden.target_mh;
        let seek_seed = 0xAAAA_BBBB_CCCC_DDDDu64 ^ (idx as u64);

        let hseq = HardSoftSeq::from_seq_data(&ep.seq);
        let mut r_f64 = Rng64::new(seek_seed);
        let cause_f64 = seek_fast(&params, &hseq, m_span, m_h, cfg.t_seek, &mut r_f64);
        let rep_f64 = eval_phi_sharp_f64(&cause_f64, &cfg, 0);

        let mut tape = Tape::with_capacity(131_072);
        let p_vars = params.to_vars(&mut tape);
        let sseq = SoftSeq::from_seq_data(&mut tape, &ep.seq);
        let mut r_var = Rng64::new(seek_seed);
        let cause_var = seek_differentiable(&mut tape, &p_vars, &sseq, m_span, m_h, cfg.t_seek, &mut r_var);
        let (phi_var, weak_var, rep_var) = eval_phi_sharp_differentiable(&mut tape, &cause_var, &cfg, 0);

        let diff_phi = (rep_f64.phi_sharp - tape.val(phi_var)).abs();
        let diff_weak = (rep_f64.weakest_window_score - tape.val(weak_var)).abs();
        println!(
            "  [Test 1] {:<16} (Mh={}, W={}) : f64={:.8}, tape={:.8}, |diff|={:.2e}, |diff_weak|={:.2e}",
            ep.hidden.family, m_h, rep_var.num_windows, rep_f64.phi_sharp, tape.val(phi_var), diff_phi, diff_weak
        );
        if diff_phi > 1e-8 || diff_weak > 1e-8 {
            return Err(format!(
                "Écart f64 vs Tape trop grand sur {}: diff_phi={:.3e}, diff_weak={:.3e}",
                ep.hidden.family, diff_phi, diff_weak
            ));
        }
        if m_h > cfg.max_win_mh && rep_var.num_windows < 2 {
            return Err(format!(
                "Fenêtrage causal non déclenché pour M_H={} (W={})",
                m_h, rep_var.num_windows
            ));
        }
    }
    println!("  [PASS] Test 1 : Alignement exact f64/Tape et fenêtrage causal M_H=6 validés.");

    // -------------------------------------------------------------------------
    // TEST 2 : Gradients analytiques vs différences finies sur seeker + P(t) + phi_sharp
    // -------------------------------------------------------------------------
    {
        let ep = &suite[1]; // Eval_Bridge
        let m_span = 2usize;
        let m_h = 2usize;
        let seek_seed = 0x7777_8888_9999_0001u64;

        let eval_seeker_scalar = |p: &Params| -> f64 {
            let hseq = HardSoftSeq::from_seq_data(&ep.seq);
            let mut r = Rng64::new(seek_seed);
            let c = seek_fast(p, &hseq, m_span, m_h, 3, &mut r);
            let mut s = 0.0;
            for r_i in 0..c.m_e {
                for j in 0..c.m_h {
                    s += c.k_eh[r_i][j] * c.k_eh[r_i][j];
                }
            }
            for m in c.c_bytes..c.m_e {
                s += c.span_purity[m] + c.unit_gates[m];
            }
            s
        };

        let mut tape = Tape::with_capacity(65_536);
        let p_vars = params.to_vars(&mut tape);
        let sseq = SoftSeq::from_seq_data(&mut tape, &ep.seq);
        let mut r = Rng64::new(seek_seed);
        let c_var = seek_differentiable(&mut tape, &p_vars, &sseq, m_span, m_h, 3, &mut r);
        let mut sc_v = tape.constant(0.0);
        for r_i in 0..c_var.m_e {
            for j in 0..c_var.m_h {
                let sq = tape.mul(c_var.k_eh[r_i][j], c_var.k_eh[r_i][j]);
                sc_v = tape.add(sc_v, sq);
            }
        }
        for m in c_var.c_bytes..c_var.m_e {
            let t = tape.add(c_var.span_purity[m], c_var.unit_gates[m]);
            sc_v = tape.add(sc_v, t);
        }
        let grads = p_vars.extract_grads(&tape.backward(sc_v));

        let lay = &params.layout;
        let probe_indices = [
            ("w_span_gate[2]", lay.w_span_gate + 2),
            ("b_span_gate[2]", lay.b_span_gate + 2),
            ("w_fwd[0]", lay.w_fwd),
            ("w_bwd[0]", lay.w_bwd),
            ("psi_w1[0]", lay.psi_w1),
            ("phi_w1[0]", lay.phi_w1),
            ("eta_k_raw", lay.eta_k_raw),
            ("gamma_u_raw", lay.gamma_u_raw),
        ];

        let eps_fd = 1e-6;
        let mut max_rel_err = 0.0f64;
        for &(name, idx) in &probe_indices {
            let mut p_plus = params.clone();
            let mut p_minus = params.clone();
            p_plus.data[idx] += eps_fd;
            p_minus.data[idx] -= eps_fd;
            let fd = (eval_seeker_scalar(&p_plus) - eval_seeker_scalar(&p_minus)) / (2.0 * eps_fd);
            let an = grads[idx];
            let err = (an - fd).abs() / (an.abs().max(fd.abs()).max(1e-5));
            max_rel_err = max_rel_err.max(err);
            println!(
                "  [Test 2a] {:<16} : analytique={:+.6e}, fd={:+.6e}, err_rel={:.2e}",
                name, an, fd, err
            );
            if err > 1e-3 {
                return Err(format!("Erreur de gradient sur {}: err_rel={:.3e}", name, err));
            }
        }

        // Test 2b : Flux complet de gradient sur J = phi_sharp + 0.5 * P_proj (zéro NaN, gradients actifs)
        let mut tape2 = Tape::with_capacity(131_072);
        let p_vars2 = params.to_vars(&mut tape2);
        let sseq2 = SoftSeq::from_seq_data(&mut tape2, &ep.seq);
        let mut r2 = Rng64::new(seek_seed);
        let cause2 = seek_differentiable(&mut tape2, &p_vars2, &sseq2, m_span, m_h, cfg.t_seek, &mut r2);
        let (phi_v, _, rep_e) = eval_phi_sharp_differentiable(&mut tape2, &cause2, &cfg, 0);
        let (proj_v, rep_p) = eval_projection_differentiable(
            &mut tape2,
            &params,
            &p_vars2,
            &cause2,
            &rep_e,
            &ep.seq,
            m_span,
            m_h,
            seek_seed ^ 0x5555,
        );
        let sp = tape2.scale(proj_v, 0.5);
        let j_v = tape2.add(phi_v, sp);
        let g_full = p_vars2.extract_grads(&tape2.backward(j_v));
        if !g_full.iter().all(|x| x.is_finite()) {
            return Err("Gradient non fini détecté dans la chaîne complète J = phi# + 0.5*P_proj".to_string());
        }
        let norm_seek: f64 = g_full[..lay.out_w_z].iter().map(|x| x * x).sum::<f64>().sqrt();
        let norm_out: f64 = g_full[lay.out_w_z..].iter().map(|x| x * x).sum::<f64>().sqrt();
        let norm_span: f64 = g_full[lay.w_span_gate..lay.w_self]
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        println!(
            "  [Test 2b] Chaîne complète J={:+.4} (phi#={:+.4}, P_proj={:+.4}, |Y|={}) | |g_seek|={:.3e}, |g_span|={:.3e}, |g_out|={:.3e}",
            tape2.val(j_v), rep_e.phi_sharp, rep_p.p_proj, rep_p.y_len, norm_seek, norm_span, norm_out
        );
        if norm_seek <= 1e-12 || norm_out <= 1e-12 {
            return Err("Gradient mort sur Theta_seek ou Theta_out dans la chaîne complète.".to_string());
        }
        println!(
            "  [PASS] Test 2 : Gradients analytiques exacts (max_err_rel={:.2e}) et chaîne complète active.",
            max_rel_err
        );
    }

    // -------------------------------------------------------------------------
    // TEST 3 : Invariance stricte par permutation d'alphabet (score + sortie Y)
    // -------------------------------------------------------------------------
    {
        let raw = b"aMNcbMNdaMNcbMNdaMNcbMNd";
        let mut perm: Vec<u8> = (0u8..=255u8).collect();
        let mut prng = Rng64::new(0xFACE_B00C);
        prng.shuffle(&mut perm);
        let permuted: Vec<u8> = raw.iter().map(|&b| perm[b as usize]).collect();

        let seq1 = build_seq_data(raw);
        let seq2 = build_seq_data(&permuted);
        let m_span = infer_span_slots_for_seq(&seq1, &cfg);
        let m_h = 2usize;

        let mut r1 = Rng64::new(0x1122_3344);
        let c1 = seek_fast(&params, &HardSoftSeq::from_seq_data(&seq1), m_span, m_h, cfg.t_seek, &mut r1);
        let rep1 = eval_phi_sharp_f64(&c1, &cfg, 0);
        let y1 = unfold_fast(&params, &c1, &seq1, 24);

        let mut r2 = Rng64::new(0x1122_3344);
        let c2 = seek_fast(&params, &HardSoftSeq::from_seq_data(&seq2), m_span, m_h, cfg.t_seek, &mut r2);
        let rep2 = eval_phi_sharp_f64(&c2, &cfg, 0);
        let y2 = unfold_fast(&params, &c2, &seq2, 24);

        let diff = (rep1.phi_sharp - rep2.phi_sharp).abs();
        let y1_perm: Vec<u8> = y1.emitted_bytes.iter().map(|&b| perm[b as usize]).collect();
        println!(
            "  [Test 3] Permutation d'alphabet : |diff phi#|={:.2e}, |Y1|={}, |Y2|={}, perm(Y1)==Y2 : {}",
            diff,
            y1.emitted_bytes.len(),
            y2.emitted_bytes.len(),
            y1_perm == y2.emitted_bytes
        );
        if diff > 1e-12 || y1_perm != y2.emitted_bytes {
            return Err("Violation de l'invariance par permutation d'alphabet !".to_string());
        }
        println!("  [PASS] Test 3 : Invariance absolue par permutation d'alphabet validée.");
    }

    // -------------------------------------------------------------------------
    // TEST 4 : Sérialisation binaire sharp.phis bit-à-bit
    // -------------------------------------------------------------------------
    {
        let tmp_path = env::temp_dir().join("phisharp_selftest.phis");
        params
            .save(&tmp_path)
            .map_err(|e| format!("Échec save: {}", e))?;
        let loaded = Params::load(&tmp_path).map_err(|e| format!("Échec load: {}", e))?;
        let _ = fs::remove_file(&tmp_path);
        if loaded.data != params.data {
            return Err("Différence après cycle save/load de sharp.phis".to_string());
        }
        println!(
            "  [PASS] Test 4 : Sérialisation binaire sharp.phis ({} paramètres) exacte bit-à-bit.",
            params.data.len()
        );
    }

    println!("=========================================================================================");
    println!("TOUS LES SELF-TESTS PASSENT (4/4)");
    println!("=========================================================================================");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "train" => {
            let mut tcfg = TrainConfig::default();
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--steps" => {
                        i += 1;
                        tcfg.steps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(tcfg.steps);
                    }
                    "--batch" => {
                        i += 1;
                        tcfg.batch_size = args
                            .get(i)
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(tcfg.batch_size);
                    }
                    "--lr" => {
                        i += 1;
                        tcfg.lr = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(tcfg.lr);
                    }
                    "--lambda-proj" => {
                        i += 1;
                        tcfg.lambda_proj = args
                            .get(i)
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(tcfg.lambda_proj);
                    }
                    "--eval-every" => {
                        i += 1;
                        tcfg.eval_every = args
                            .get(i)
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(tcfg.eval_every);
                    }
                    "--t-seek" => {
                        i += 1;
                        tcfg.model_cfg.t_seek = args
                            .get(i)
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(tcfg.model_cfg.t_seek);
                    }
                    "--seed" => {
                        i += 1;
                        tcfg.seed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(tcfg.seed);
                    }
                    "--out" => {
                        i += 1;
                        if let Some(p) = args.get(i) {
                            tcfg.out_path = PathBuf::from(p);
                        }
                    }
                    other => {
                        eprintln!("Option inconnue: {}", other);
                        print_usage();
                        process::exit(1);
                    }
                }
                i += 1;
            }
            if let Err(e) = run_training(&tcfg) {
                eprintln!("Erreur d'entraînement: {}", e);
                process::exit(1);
            }
        }
        "ask" => {
            let mut model_path: Option<PathBuf> = None;
            let mut eff_path: Option<PathBuf> = None;
            let mut verbose = false;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => {
                        i += 1;
                        if let Some(p) = args.get(i) {
                            model_path = Some(PathBuf::from(p));
                        }
                    }
                    "--file" => {
                        i += 1;
                        if let Some(p) = args.get(i) {
                            eff_path = Some(PathBuf::from(p));
                        }
                    }
                    "--verbose" => {
                        verbose = true;
                    }
                    other => {
                        eprintln!("Option inconnue: {}", other);
                        print_usage();
                        process::exit(1);
                    }
                }
                i += 1;
            }
            let (Some(m), Some(f)) = (model_path, eff_path) else {
                eprintln!("Erreur: `ask` exige `--model <chemin>` et `--file <chemin>`.");
                print_usage();
                process::exit(1);
            };
            if let Err(e) = run_ask(&m, &f, verbose) {
                eprintln!("Erreur ask: {}", e);
                process::exit(1);
            }
        }
        "test" => {
            if let Err(e) = run_self_tests() {
                eprintln!("ECHEC SELF-TEST: {}", e);
                process::exit(1);
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}