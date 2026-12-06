mod autodiff;
mod model;
mod phi_sharp;
mod projection;
mod ptgrs;
mod seeker;
mod seq;
mod train;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;
use autodiff::{Rng64, Tape};
use model::{infer_mh_for_seq, infer_span_slots_for_seq, ModelConfig, Params};
use phi_sharp::{eval_generativity_differentiable, eval_phi_sharp_differentiable, eval_phi_sharp_f64};
use projection::{eval_projection_differentiable, unfold_differentiable, unfold_fast};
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
fn run_self_tests() -> Result<(), String> {
    println!("=========================================================================================");
    println!("PHISHARP SELF-TESTS (EXACTITUDE DANSKIN, GRADIENTS FINIS, INVARIANCE ALPHABET, M_H=6)");
    println!("=========================================================================================");
    let cfg = ModelConfig::default();
    let mut rng = Rng64::new(0x1234_5678_9ABC_DEF0);
    let params = Params::init_random(cfg, &mut rng);
    let suite = canonical_eval_suite();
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
    {
        let ep = &suite[1]; 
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
    {
        let mut max_diff = 0.0f64;
        for &idx in &[1usize, 4usize] {
            let ep = &suite[idx];
            let m_span = infer_span_slots_for_seq(&ep.seq, &cfg);
            let m_h = ep.hidden.target_mh;
            let seed = 0x5151_5151_A5A5_A5A5u64 ^ (idx as u64);
            let hseq = HardSoftSeq::from_seq_data(&ep.seq);
            let mut r_f64 = Rng64::new(seed);
            let cause_f64 = seek_fast(&params, &hseq, m_span, m_h, cfg.t_seek, &mut r_f64);
            let rep_f64 = eval_phi_sharp_f64(&cause_f64, &cfg, 0);
            let mut tape = Tape::with_capacity(131_072);
            let p_vars = params.to_vars(&mut tape);
            let sseq = SoftSeq::from_seq_data(&mut tape, &ep.seq);
            let mut r_var = Rng64::new(seed);
            let cause_var =
                seek_differentiable(&mut tape, &p_vars, &sseq, m_span, m_h, cfg.t_seek, &mut r_var);
            let g_var = eval_generativity_differentiable(&mut tape, &cause_var, &cfg, 0);
            let diff = (rep_f64.g_abd_avg - tape.val(g_var)).abs();
            max_diff = max_diff.max(diff);
            println!(
                "  [Test 5] {:<16} (Mh={}) : G f64={:+.8}, tape={:+.8}, |diff|={:.2e}",
                ep.hidden.family,
                m_h,
                rep_f64.g_abd_avg,
                tape.val(g_var),
                diff
            );
            if diff > 1e-8 {
                return Err(format!(
                    "Générativité f64 vs Tape: diff={:.3e} sur {}",
                    diff, ep.hidden.family
                ));
            }
        }
        println!(
            "  [PASS] Test 5 : générativité différentiable alignée sur g_abd (max |diff|={:.2e}).",
            max_diff
        );
    }
    {
        let raw = b"abcabcabcabc";
        let seq = build_seq_data(raw);
        let m_span = infer_span_slots_for_seq(&seq, &cfg);
        let m_h = 2usize;
        let n_out = raw.len();

        let hseq = HardSoftSeq::from_seq_data(&seq);
        let mut r = Rng64::new(0x0606_0606);
        let mut c = seek_fast(&params, &hseq, m_span, m_h, cfg.t_seek, &mut r);
        let m_e = c.m_e;
        c.unit_seq.u[0] = 0;
        for dst in 0..m_e {
            c.b_e[dst] = 0.0;
            for src in 0..m_e {
                c.k_ee[dst][src] = -10.0;
            }
            for j in 0..m_h {
                c.k_eh[dst][j] = 0.0;
            }
        }
        c.k_ee[1][0] = 10.0;
        c.k_ee[2][1] = 10.0;
        c.k_ee[0][2] = 10.0;
        for i in 0..m_h {
            c.b_h[i] = 0.0;
            for m in 0..m_e {
                c.k_he[i][m] = 0.0;
            }
            for j in 0..m_h {
                c.k_hh[i][j] = 0.0;
            }
        }
        let y_f64 = unfold_fast(&params, &c, &seq, n_out);

        let mut tape = Tape::with_capacity(65_536);
        let p_vars = params.to_vars(&mut tape);
        let sseq = SoftSeq::from_seq_data(&mut tape, &seq);
        let mut rv = Rng64::new(0x0606_0606);
        let mut cv =
            seek_differentiable(&mut tape, &p_vars, &sseq, m_span, m_h, cfg.t_seek, &mut rv);
        let zero_v = tape.constant(0.0);
        let pos_v = tape.constant(10.0);
        let neg_v = tape.constant(-10.0);
        cv.unit_seq.u[0] = 0;
        for dst in 0..m_e {
            cv.b_e[dst] = zero_v;
            for src in 0..m_e {
                cv.k_ee[dst][src] = neg_v;
            }
            for j in 0..m_h {
                cv.k_eh[dst][j] = zero_v;
            }
        }
        cv.k_ee[1][0] = pos_v;
        cv.k_ee[2][1] = pos_v;
        cv.k_ee[0][2] = pos_v;
        for i in 0..m_h {
            cv.b_h[i] = zero_v;
            for m in 0..m_e {
                cv.k_he[i][m] = zero_v;
            }
            for j in 0..m_h {
                cv.k_hh[i][j] = zero_v;
            }
        }
        let y_var = unfold_differentiable(&mut tape, &p_vars, &cv, &seq, n_out);

        let ok_f64 = y_f64.emitted_bytes == raw.to_vec();
        let ok_var = y_var.emitted_bytes == y_f64.emitted_bytes;
        println!(
            "  [Test 6] Rollout cycle câblé : Y_f64=\"{}\" (== E : {}), tape == f64 : {}",
            String::from_utf8_lossy(&y_f64.emitted_bytes),
            ok_f64,
            ok_var
        );
        if !ok_f64 || !ok_var {
            return Err("Test 6 : Y n'est pas le rollout fidèle de la cause câblée.".to_string());
        }
        println!("  [PASS] Test 6 : Y régénère E depuis son premier octet (f64 et tape identiques).");
    }
    println!("=========================================================================================");
    println!("TOUS LES SELF-TESTS PASSENT (5/5)");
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