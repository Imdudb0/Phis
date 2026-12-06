use std::path::PathBuf;
use std::time::Instant;

use crate::autodiff::{AdamW, Rng64, Tape};
use crate::model::{infer_span_slots_for_seq, ModelConfig, Params};
use crate::phi_sharp::{eval_phi_sharp_differentiable, eval_phi_sharp_f64};
use crate::projection::{eval_projection_differentiable, eval_projection_f64};
use crate::ptgrs::{canonical_eval_suite, sample_ptgrs_episode};
use crate::seeker::{seek_differentiable, seek_fast};
use crate::seq::{HardSoftSeq, SoftSeq};
use crate::diag::{span_diag, format_slot};

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    /// Valeur MAX de λ_proj (atteinte quand phi# est installé). 0 = P_proj désactivé.
    pub lambda_proj: f64,
    /// EMA de phi# (entraînement) au-dessus de laquelle P_proj commence à compter.
    pub proj_gate: f64,
    /// Largeur de la rampe : λ = lambda_proj · clamp((EMA − gate) / ramp, 0, 1).
    pub proj_ramp: f64,
    /// Coefficient de l'EMA de phi# (entraînement).
    pub phi_ema_alpha: f64,
    pub eval_every: usize,
    pub seed: u64,
    pub out_path: PathBuf,
    pub model_cfg: ModelConfig,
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
            proj_gate: 0.02,
            proj_ramp: 0.10,
            phi_ema_alpha: 0.05,
            eval_every: 25,
            seed: 0x5EED_0001_CAFE_BABE,
            out_path: PathBuf::from("out/sharp.phis"),
            model_cfg: ModelConfig::default(),
        }
    }
}

/// λ_proj(t) : 0 tant que le chercheur n'abduit pas, puis rampe pilotée par phi#.
#[inline]
fn lambda_schedule(tcfg: &TrainConfig, phi_ema: f64) -> f64 {
    if tcfg.lambda_proj <= 0.0 {
        return 0.0;
    }
    let x = (phi_ema - tcfg.proj_gate) / tcfg.proj_ramp.max(1e-9);
    tcfg.lambda_proj * x.clamp(0.0, 1.0)
}

/// Résumé d'une éval post-hoc, re-scorable à n'importe quel λ.
#[derive(Clone, Copy, Debug)]
pub struct PosthocEval {
    pub mean_phi: f64,
    pub mean_proj: f64,
}

impl PosthocEval {
    #[inline]
    pub fn score(&self, lambda: f64) -> f64 {
        if lambda == 0.0 {
            self.mean_phi
        } else {
            self.mean_phi + lambda * self.mean_proj
        }
    }
}

/// Cumul par famille PTGRS sur une fenêtre d'entraînement.
#[derive(Clone, Copy, Default)]
struct FamAcc {
    n: usize,
    phi: f64,
    g: f64,
    eta: f64,
    spans: f64,
}

fn fam_add(
    acc: &mut Vec<(&'static str, FamAcc)>,
    fam: &'static str,
    phi: f64,
    g: f64,
    eta: f64,
    spans: usize,
) {
    let idx = match acc.iter().position(|e| e.0 == fam) {
        Some(i) => i,
        None => {
            acc.push((fam, FamAcc::default()));
            acc.len() - 1
        }
    };
    let a = &mut acc[idx].1;
    a.n += 1;
    a.phi += phi;
    a.g += g;
    a.eta += eta;
    a.spans += spans as f64;
}

fn fam_flush(acc: &mut Vec<(&'static str, FamAcc)>, from_step: usize, to_step: usize) {
    if acc.is_empty() {
        return;
    }
    acc.sort_by_key(|e| e.0);
    println!(
        "  [par famille, entraînement, étapes {}..{}] (moyennes sur n épisodes)",
        from_step, to_step
    );
    println!(
        "    {:<22} {:>4} | {:>8} {:>8} {:>6} | {:>6}",
        "famille", "n", "phi#", "G_abd", "eta", "spans"
    );
    for (fam, a) in acc.iter() {
        let n = a.n.max(1) as f64;
        println!(
            "    {:<22} {:>4} | {:>+8.4} {:>+8.3} {:>6.3} | {:>6.2}",
            fam,
            a.n,
            a.phi / n,
            a.g / n,
            a.eta / n,
            a.spans / n
        );
    }
    acc.clear();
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

pub fn run_posthoc_eval(params: &Params, lambda_eff: f64, eval_seed: u64) -> PosthocEval {
    let suite = canonical_eval_suite();
    let cfg = params.cfg;
    let mut sum_phi = 0.0;
    let mut sum_proj = 0.0;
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
        sum_phi += rep.phi_sharp;
        sum_proj += proj.p_proj;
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
        let hseq_d = HardSoftSeq::from_seq_data(&ep.seq);
        for d in span_diag(&hseq_d, &cause) {
            println!("    [span] {:<16} {}", ep.hidden.family, format_slot(&d));
        }
    }
    let n = suite.len().max(1) as f64;
    let ev = PosthocEval {
        mean_phi: sum_phi / n,
        mean_proj: sum_proj / n,
    };
    println!("  -----------------------------------------------------------------------------------------------------------------");
    println!(
        "  => phi# moyen = {:+.4} | P_proj moyen = {:+.4} | J@λ={:.3} = {:+.4}",
        ev.mean_phi,
        ev.mean_proj,
        lambda_eff,
        ev.score(lambda_eff)
    );
    ev
}

pub fn run_training(tcfg: &TrainConfig) -> std::io::Result<Params> {
    let mut rng = Rng64::new(tcfg.seed);
    let mut params = Params::init_random(tcfg.model_cfg, &mut rng);
    let mut opt = AdamW::new(params.data.len(), tcfg.lr, tcfg.weight_decay);
    let eval_seed = tcfg.seed ^ 0xDEAD_BEEF;

    println!("===================================================================================================================");
    println!(
        "PHISHARP TRAIN (Rust pur CPU) | params={} | steps={} | batch={} | lr={} | lambda_proj max={} (rampe sur phi#: gate={}, largeur={}, ema={})",
        params.data.len(),
        tcfg.steps,
        tcfg.batch_size,
        tcfg.lr,
        tcfg.lambda_proj,
        tcfg.proj_gate,
        tcfg.proj_ramp,
        tcfg.phi_ema_alpha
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
    let mut best = run_posthoc_eval(&params, 0.0, eval_seed);
    params.save(&tcfg.out_path)?;
    println!("  [save] Modèle initial sauvegardé -> {}", tcfg.out_path.display());

    let t_start = Instant::now();
    let mut ep_counter = 0usize;
    let mut lambda_eff = 0.0f64;
    let mut phi_ema: Option<f64> = None;
    let mut fam_acc: Vec<(&'static str, FamAcc)> = Vec::new();
    let mut win_start = 1usize;

    for step in 1..=tcfg.steps {
        let step_t0 = Instant::now();
        let lambda_step = lambda_eff;
        let use_proj = lambda_step > 0.0;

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
            // Les deux tirages sont conservés même quand P_proj est off (flux RNG identique).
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
            let (phi_var, _weak_var, rep_e) =
                eval_phi_sharp_differentiable(&mut tape, &cause_e, &params.cfg, 0);

            // P_proj n'est calculé (et rétropropagé) que lorsque λ > 0.
            let (j_var, p_proj_val, y_len) = if use_proj {
                let (p_proj_var, rep_proj) = eval_projection_differentiable(
                    &mut tape,
                    &params,
                    &p_vars,
                    &cause_e,
                    &rep_e,
                    &ep.seq,
                    m_span,
                    m_h,
                    reread_seed,
                );
                let scaled_proj = tape.scale(p_proj_var, lambda_step);
                (tape.add(phi_var, scaled_proj), rep_proj.p_proj, rep_proj.y_len)
            } else {
                (phi_var, 0.0, 0usize)
            };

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
                if use_proj {
                    sum_proj += p_proj_val;
                }
                sum_g += rep_e.g_abd_avg;
                sum_eta += rep_e.eta_max_avg;
                sum_spans += cause_e.unit_seq.num_multi_byte_used;
                sum_wins += rep_e.num_windows;
                last_fam = ep.hidden.family;
                last_mh = m_h;
                last_ylen = y_len;
                fam_add(
                    &mut fam_acc,
                    ep.hidden.family,
                    rep_e.phi_sharp,
                    rep_e.g_abd_avg,
                    rep_e.eta_max_avg,
                    cause_e.unit_seq.num_multi_byte_used,
                );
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

        // λ_proj(t) : démarre à 0, monte avec l'EMA de phi# (détaché), ne redescend jamais.
        let batch_phi = sum_phi * inv_b;
        if batch_phi.is_finite() {
            let b = batch_phi.clamp(-0.25, 1.0);
            phi_ema = Some(match phi_ema {
                None => b,
                Some(e) => e + tcfg.phi_ema_alpha * (b - e),
            });
        }
        let ema = phi_ema.unwrap_or(f64::NAN);
        if let Some(e) = phi_ema {
            lambda_eff = lambda_eff.max(lambda_schedule(tcfg, e));
        }
        if lambda_step == 0.0 && lambda_eff > 0.0 {
            println!(
                "  [λ_proj] activé à l'étape {} (phi# EMA={:+.4}, λ={:.3})",
                step, ema, lambda_eff
            );
        }

        let step_ms = step_t0.elapsed().as_millis();
        if step == 1 || step % 5 == 0 || step == tcfg.steps {
            let p_str = if use_proj {
                format!("{:>+7.4}", sum_proj * inv_b)
            } else {
                "    off".to_string()
            };
            // NB : last=, Mh= et |Y|= ne décrivent que le DERNIER épisode du lot.
            println!(
                "step {:>4}/{:<4} | last={:<18} Mh={} W={} | J={:>+7.4} | phi#={:>+7.4} | P_proj={} | λ={:.3} ema={:>+6.3} | G={:>+6.3} eta={:.3} sp={} |Y|={:>2} | |g|={:.3} | {}ms",
                step,
                tcfg.steps,
                last_fam,
                last_mh,
                sum_wins / valid_in_batch,
                sum_j * inv_b,
                sum_phi * inv_b,
                p_str,
                lambda_step,
                ema,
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
                "\n[Évaluation post-hoc — étape {} | λ_proj={:.3} | temps cumulé {:.1}s]",
                step,
                lambda_eff,
                t_start.elapsed().as_secs_f64()
            );
            fam_flush(&mut fam_acc, win_start, step);
            win_start = step + 1;
            let ev = run_posthoc_eval(&params, lambda_eff, eval_seed);
            // On re-score l'ancien meilleur au λ COURANT : comparaison cohérente quand λ bouge.
            if ev.score(lambda_eff) >= best.score(lambda_eff) {
                best = ev;
                params.save(&tcfg.out_path)?;
                println!(
                    "  [save] Nouveau meilleur modèle (J@λ={:.3} = {:+.4}) -> {}",
                    lambda_eff,
                    best.score(lambda_eff),
                    tcfg.out_path.display()
                );
            }
        }
    }
    Ok(params)
}