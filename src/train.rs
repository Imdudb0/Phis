use std::path::PathBuf;
use std::time::Instant;
use crate::autodiff::{AdamW, Rng64, Tape};
use crate::model::{infer_span_slots_for_seq, ModelConfig, Params};
use crate::phi_sharp::{eval_phi_sharp_differentiable, eval_phi_sharp_f64};
use crate::projection::{eval_projection_differentiable, eval_projection_f64};
use crate::ptgrs::{canonical_eval_suite, sample_ptgrs_episode};
use crate::seeker::{seek_differentiable, seek_fast};
use crate::seq::{HardSoftSeq, SoftSeq};
#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub lambda_proj: f64,
    pub eval_every: usize,
    pub seed: u64,
    pub out_path: PathBuf,
    pub model_cfg: ModelConfig,
    pub lambda_res: f64,
    pub lambda_aux: f64,
    pub lambda_stop: f64,
    pub aux_floor: f64,
}
impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 300,
            batch_size: 2,
            lr: 3e-3,
            weight_decay: 1e-4,
            max_grad_norm: 2.0,
            lambda_proj: 0.5, 
            eval_every: 25,
            seed: 0x5EED_0001_CAFE_BABE,
            out_path: PathBuf::from("out/sharp.phis"),
            model_cfg: ModelConfig::default(),
            lambda_res: 1.0,
            lambda_aux: 0.15,
            lambda_stop: 0.08,
            aux_floor: 0.15,
        }
    }
}
fn format_bytes_preview(bytes: &[u8]) -> String {
    let mut s = String::new();
    for &b in bytes.iter().take(24) {
        if b.is_ascii_graphic() || b == b' ' {
            s.push(b as char);
        } else {
            s.push_str(&format!("\\x{:02x}", b));
        }
    }
    if bytes.len() > 24 {
        s.push_str("...");
    }
    s
}
pub fn run_posthoc_eval(params: &Params, lambda_proj: f64, lambda_res: f64, eval_seed: u64) -> f64 {
    let suite = canonical_eval_suite();
    let cfg = params.cfg;
    let mut sum_j = 0.0;
    println!("  -----------------------------------------------------------------------------------------------------------------");
    println!(
        "  {:<16} | {:>3} {:>3} {:>2} | {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>5} | {:>7} {:>3} | {}",
        "Eval (post-hoc)", "C", "Mh", "W", "phi#", "S_Id", "S_dep", "S_abs", "S_ref", "G_abd", "spUse", "P_proj", "|Y|", "Y (aperçu)"
    );
    println!("  -----------------------------------------------------------------------------------------------------------------");
    for (idx, ep) in suite.iter().enumerate() {
        let m_span = infer_span_slots_for_seq(&ep.seq, &cfg);
        let m_h = ep.hidden.target_mh;
        let hseq = HardSoftSeq::from_seq_data(&ep.seq);
        let mut rng_e = Rng64::new(eval_seed ^ ((idx as u64 + 1).wrapping_mul(0xA5A5_1234)));
        let cause = seek_fast(params, &hseq, m_span, m_h, cfg.t_seek, &mut rng_e);
        let rep = eval_phi_sharp_f64(&cause, &cfg, 0);
        let proj = eval_projection_f64(
            params,
            &cause,
            &rep,
            &ep.seq,
            m_span,
            m_h,
            eval_seed ^ ((idx as u64 + 101).wrapping_mul(0x517C_C1B7)),
        );
        let j = rep.phi_sharp + lambda_proj * proj.p_proj + lambda_res * rep.g_abd_avg;
        sum_j += j;
        println!(
            "  {:<16} | {:>3} {:>3} {:>2} | {:>7.4} | {:>6.3} {:>6.3} {:>6.3} {:>6.3} | {:>6.3} {:>5} | {:>+7.4} {:>3} | \"{}\"",
            ep.hidden.family,
            ep.seq.c,
            m_h,
            rep.num_windows,
            rep.phi_sharp,
            rep.s_id_avg,
            rep.s_dep_avg,
            rep.s_abs_avg,
            rep.s_ref_avg,
            rep.g_abd_avg,
            cause.unit_seq.num_multi_byte_used,
            proj.p_proj,
            proj.y_len,
            format_bytes_preview(&proj.y_bytes)
        );
    }
    let mean_j = sum_j / suite.len().max(1) as f64;
    println!("  -----------------------------------------------------------------------------------------------------------------");
    println!("  => Moyenne post-hoc J = {:.4}", mean_j);
    mean_j
}
pub fn run_training(tcfg: &TrainConfig) -> std::io::Result<Params> {
    let mut rng = Rng64::new(tcfg.seed);
    let mut params = Params::init_random(tcfg.model_cfg, &mut rng);
    let mut opt = AdamW::new(params.data.len(), tcfg.lr, tcfg.weight_decay);
    println!("===================================================================================================================");
    println!(
        "PHISHARP TRAIN (Rust pur CPU) | params={} | steps={} | batch={} | lr={} | lambda_proj={} (étape 0)",
        params.data.len(),
        tcfg.steps,
        tcfg.batch_size,
        tcfg.lr,
        tcfg.lambda_proj
    );
    println!(
        "Config: d_z={} | t_seek={} | dep_depth={} | max_win_mh={} | max_win_me={} | max_span_slots={} | out={}",
        params.cfg.d_z,
        params.cfg.t_seek,
        params.cfg.dep_depth,
        params.cfg.max_win_mh,
        params.cfg.max_win_me,
        params.cfg.max_span_slots,
        tcfg.out_path.display()
    );
    println!("===================================================================================================================");
    println!("\n[Évaluation initiale — étape 0]");
    let mut best_eval_j = run_posthoc_eval(&params, tcfg.lambda_proj, tcfg.lambda_res, tcfg.seed ^ 0xDEAD_BEEF);
    params.save(&tcfg.out_path)?;
    println!("  [save] Modèle initial sauvegardé -> {}", tcfg.out_path.display());
    let t_start = Instant::now();
    let mut ep_counter = 0usize;
    for step in 1..=tcfg.steps {
        let step_t0 = Instant::now();
        let frac = step as f64 / tcfg.steps.max(1) as f64;
        let anneal = tcfg.aux_floor + (1.0 - tcfg.aux_floor) * (1.0 - frac).max(0.0);
        let w_aux = tcfg.lambda_aux * anneal;
        let stop_ramp = (step as f64 / 150.0).min(1.0);
        let w_stop = tcfg.lambda_stop * anneal * stop_ramp;
        let mut grad_acc = vec![0.0f64; params.data.len()];
        let mut sum_j = 0.0;
        let mut sum_phi = 0.0;
        let mut sum_proj = 0.0;
        let mut sum_g = 0.0;
        let mut sum_eta = 0.0;
        let mut sum_spans = 0usize;
        let mut sum_wins = 0usize;
        let mut last_fam = "";
        let mut last_mh = 0usize;
        let mut last_ylen = 0usize;
        let mut valid_in_batch = 0usize;
        for _b in 0..tcfg.batch_size {
            let ep = sample_ptgrs_episode(&mut rng, ep_counter);
            ep_counter += 1;
            let m_span = infer_span_slots_for_seq(&ep.seq, &params.cfg);
            let m_h = ep.hidden.target_mh;
            let seek_seed = rng.next_u64();
            let reread_seed = rng.next_u64();
            let mut tape = Tape::with_capacity(131_072);
            let p_vars = params.to_vars(&mut tape);
            let soft_e = SoftSeq::from_seq_data(&mut tape, &ep.seq);
            let mut rng_seek = Rng64::new(seek_seed);
            let cause_e = seek_differentiable(
                &mut tape,
                &p_vars,
                &soft_e,
                m_span,
                m_h,
                params.cfg.t_seek,
                &mut rng_seek,
            );
            let (phi_var, _weak_var, g_var, rep_e) =
                eval_phi_sharp_differentiable(&mut tape, &cause_e, &params.cfg, 0);
            let (p_proj_var, aux_c_var, aux_s_var, rep_proj) = eval_projection_differentiable(
                    &mut tape, &params, &p_vars, &cause_e, &rep_e, &ep.seq,
                    m_span, m_h, reread_seed,
                );
            let scaled_proj = tape.scale(p_proj_var, tcfg.lambda_proj);
            let scaled_res = tape.scale(g_var, tcfg.lambda_res);
            let scaled_auxc = tape.scale(aux_c_var, w_aux);
            let scaled_auxs = tape.scale(aux_s_var, w_stop);
            let j_phi_proj = tape.add(phi_var, scaled_proj);
            let j_a = tape.add(j_phi_proj, scaled_res);
            let j_b = tape.add(j_a, scaled_auxc);
            let j_var = tape.add(j_b, scaled_auxs);
            let j_val = tape.val(j_var);
            let tape_grads = tape.backward(j_var);
            let g = p_vars.extract_grads(&tape_grads);
            if j_val.is_finite() && g.iter().all(|x| x.is_finite()) {
                for i in 0..grad_acc.len() {
                    grad_acc[i] += g[i];
                }
                valid_in_batch += 1;
                sum_j += j_val;
                sum_phi += rep_e.phi_sharp;
                sum_proj += rep_proj.p_proj;
                sum_g += rep_e.g_abd_avg;
                sum_eta += rep_e.eta_max_avg;
                sum_spans += cause_e.unit_seq.num_multi_byte_used;
                sum_wins += rep_e.num_windows;
                last_fam = ep.hidden.family;
                last_mh = m_h;
                last_ylen = rep_proj.y_len;
            }
        }
        if valid_in_batch == 0 {
            println!("step {:>4} | ATTENTION: gradient non fini ignoré", step);
            continue;
        }
        let inv_b = 1.0 / valid_in_batch as f64;
        for v in &mut grad_acc {
            *v *= inv_b;
        }
        let gnorm = opt.step_ascent(&mut params.data, &grad_acc, tcfg.max_grad_norm);
        let step_ms = step_t0.elapsed().as_millis();
        if step == 1 || step % 5 == 0 || step == tcfg.steps {
            println!(
                "step {:>4}/{:<4} | {:<20} Mh={} W={} | J={:>+7.4} | phi#={:>+7.4} | P_proj={:>+7.4} | G={:>+6.3} eta={:.3} sp={} |Y|={:>2} | |g|={:.3} | {}ms",
                step,
                tcfg.steps,
                last_fam,
                last_mh,
                sum_wins / valid_in_batch,
                sum_j * inv_b,
                sum_phi * inv_b,
                sum_proj * inv_b,
                sum_g * inv_b,
                sum_eta * inv_b,
                sum_spans / valid_in_batch,
                last_ylen,
                gnorm,
                step_ms
            );
        }
        if step % tcfg.eval_every == 0 || step == tcfg.steps {
            println!(
                "\n[Évaluation post-hoc — étape {} | temps cumulé {:.1}s]",
                step,
                t_start.elapsed().as_secs_f64()
            );
            let eval_j = run_posthoc_eval(&params, tcfg.lambda_proj, tcfg.lambda_res, tcfg.seed ^ 0xDEAD_BEEF);
            if eval_j >= best_eval_j {
                best_eval_j = eval_j;
                params.save(&tcfg.out_path)?;
                println!(
                    "  [save] Nouveau meilleur modèle (J={:.4}) -> {}",
                    best_eval_j,
                    tcfg.out_path.display()
                );
            }
        }
    }
    Ok(params)
}