use std::path::PathBuf;
use std::time::Instant;

use crate::autodiff::{AdamW, Rng64, Tape};
use crate::model::{infer_mh_for_seq, infer_span_slots_for_seq, ModelConfig, Params};
use crate::phi_sharp::{eval_generativity_differentiable, eval_phi_sharp_differentiable, eval_phi_sharp_f64};
use crate::projection::{eval_projection_differentiable, eval_projection_f64};
use crate::ptgrs::{canonical_eval_suite, sample_ptgrs_episode, PtgrsEpisode};
use crate::seeker::{seek_differentiable, seek_fast};
use crate::seq::{HardSoftSeq, SoftSeq};

const GEN_WEIGHT: f64 = 2.0;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub lr_warmup: usize,
    pub lr_final_frac: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub lambda_proj: f64,
    pub proj_warmup: usize,
    pub oracle_mh: bool,
    pub eval_every: usize,
    pub eval_seeds: usize,
    pub seed: u64,
    pub out_path: PathBuf,
    pub model_cfg: ModelConfig,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 300,
            batch_size: 6,
            lr: 3e-3,
            lr_warmup: 30,
            lr_final_frac: 0.1,
            weight_decay: 1e-4,
            max_grad_norm: 2.0,
            lambda_proj: 0.5,
            proj_warmup: 200,
            oracle_mh: false,
            eval_every: 25,
            eval_seeds: 3,
            seed: 0x5EED_0001_CAFE_BABE,
            out_path: PathBuf::from("out/sharp.phis"),
            model_cfg: ModelConfig::default(),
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

fn lr_at(t: &TrainConfig, step: usize) -> f64 {
    let warm = if t.lr_warmup > 0 {
        (step as f64 / t.lr_warmup as f64).min(1.0)
    } else {
        1.0
    };
    let prog = (step as f64 / t.steps.max(1) as f64).min(1.0);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
    t.lr * warm * (t.lr_final_frac + (1.0 - t.lr_final_frac) * cos)
}

fn lambda_at(t: &TrainConfig, step: usize) -> f64 {
    if t.proj_warmup == 0 {
        t.lambda_proj
    } else {
        t.lambda_proj * (step as f64 / t.proj_warmup as f64).min(1.0)
    }
}

/// m_h d'entraînement : même estimateur qu'à l'inférence (`ask`), avec jitter ±1.
fn train_mh(ep: &PtgrsEpisode, cfg: &ModelConfig, oracle: bool, rng: &mut Rng64) -> usize {
    if oracle {
        return ep.hidden.target_mh;
    }
    let est = infer_mh_for_seq(&ep.seq, cfg) as i64;
    let jit = rng.next_usize(3) as i64 - 1;
    let hi = cfg.max_mh.min(6) as i64;
    (est + jit).clamp(2, hi) as usize
}

fn posthoc_once(
    params: &Params,
    lambda_proj: f64,
    eval_seed: u64,
    oracle_mh: bool,
    print: bool,
) -> f64 {
    let suite = canonical_eval_suite();
    let cfg = params.cfg;
    let mut sum_j = 0.0;
    if print {
        println!("  -----------------------------------------------------------------------------------------------------------------");
        println!(
            "  {:<16} | {:>3} {:>3} {:>2} | {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>5} | {:>7} {:>3} | {}",
            "Eval (post-hoc)", "C", "Mh", "W", "phi#", "S_Id", "S_dep", "S_abs", "S_ref", "G_abd", "spUse", "P_proj", "|Y|", "Y (aperçu)"
        );
        println!("  -----------------------------------------------------------------------------------------------------------------");
    }
    for (idx, ep) in suite.iter().enumerate() {
        let m_span = infer_span_slots_for_seq(&ep.seq, &cfg);
        let m_h = if oracle_mh {
            ep.hidden.target_mh
        } else {
            infer_mh_for_seq(&ep.seq, &cfg)
        };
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
        let j = rep.phi_sharp + lambda_proj * proj.p_proj + GEN_WEIGHT * rep.g_abd_avg;
        sum_j += j;
        if print {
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
    }
    sum_j / suite.len().max(1) as f64
}

/// Moyenne de J sur `n_seeds` graines (le tableau n'est affiché que pour la première).
pub fn run_posthoc_eval(
    params: &Params,
    lambda_proj: f64,
    eval_seed: u64,
    oracle_mh: bool,
    n_seeds: usize,
) -> f64 {
    let n = n_seeds.max(1);
    let mut acc = 0.0;
    for s in 0..n {
        let seed_s = eval_seed ^ (s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        acc += posthoc_once(params, lambda_proj, seed_s, oracle_mh, s == 0);
    }
    let mean = acc / n as f64;
    println!(
        "  -----------------------------------------------------------------------------------------------------------------"
    );
    println!(
        "  => Moyenne post-hoc J = {:.4}  ({} graine(s), Mh {})",
        mean,
        n,
        if oracle_mh { "oracle" } else { "inféré" }
    );
    mean
}

struct EpTask {
    ep: PtgrsEpisode,
    m_h: usize,
    m_span: usize,
    seek_seed: u64,
    reread_seed: u64,
}

struct EpOut {
    ok: bool,
    j: f64,
    phi: f64,
    proj: f64,
    g_abd: f64,
    eta: f64,
    spans: usize,
    wins: usize,
    ylen: usize,
    fam: &'static str,
    m_h: usize,
    grads: Vec<f64>,
}

fn run_episode(params: &Params, task: &EpTask, lambda_proj: f64) -> EpOut {
    let cfg = params.cfg;
    let mut tape = Tape::with_capacity(131_072);
    let p_vars = params.to_vars(&mut tape);
    let soft_e = SoftSeq::from_seq_data(&mut tape, &task.ep.seq);
    let mut rng_seek = Rng64::new(task.seek_seed);
    let cause_e = seek_differentiable(
        &mut tape,
        &p_vars,
        &soft_e,
        task.m_span,
        task.m_h,
        cfg.t_seek,
        &mut rng_seek,
    );
    let (phi_var, _weak_var, rep_e) = eval_phi_sharp_differentiable(&mut tape, &cause_e, &cfg, 0);
    let gen_var = eval_generativity_differentiable(&mut tape, &cause_e, &cfg, 0);
    let (p_proj_var, rep_proj) = eval_projection_differentiable(
        &mut tape,
        params,
        &p_vars,
        &cause_e,
        &rep_e,
        &task.ep.seq,
        task.m_span,
        task.m_h,
        task.reread_seed,
    );
    let scaled_proj = tape.scale(p_proj_var, lambda_proj);
    let scaled_gen = tape.scale(gen_var, GEN_WEIGHT);
    let j_part = tape.add(phi_var, scaled_proj);
    let j_var = tape.add(j_part, scaled_gen);
    let j_val = tape.val(j_var);
    let tape_grads = tape.backward(j_var);
    let g = p_vars.extract_grads(&tape_grads);
    let ok = j_val.is_finite() && g.iter().all(|x| x.is_finite());
    EpOut {
        ok,
        j: j_val,
        phi: rep_e.phi_sharp,
        proj: rep_proj.p_proj,
        g_abd: rep_e.g_abd_avg,
        eta: rep_e.eta_max_avg,
        spans: cause_e.unit_seq.num_multi_byte_used,
        wins: rep_e.num_windows,
        ylen: rep_proj.y_len,
        fam: task.ep.hidden.family,
        m_h: task.m_h,
        grads: g,
    }
}

pub fn run_training(tcfg: &TrainConfig) -> std::io::Result<Params> {
    let mut rng = Rng64::new(tcfg.seed);
    let mut params = Params::init_random(tcfg.model_cfg, &mut rng);
    let mut opt = AdamW::new(params.data.len(), tcfg.lr, tcfg.weight_decay);
    let last_path = tcfg.out_path.with_extension("last.phis");

    println!("===================================================================================================================");
    println!(
        "PHISHARP TRAIN (Rust pur CPU) | params={} | steps={} | batch={} (parallèle) | lr={} (warmup {}) | lambda_proj={} (rampe {}) | Mh {}",
        params.data.len(),
        tcfg.steps,
        tcfg.batch_size,
        tcfg.lr,
        tcfg.lr_warmup,
        tcfg.lambda_proj,
        tcfg.proj_warmup,
        if tcfg.oracle_mh { "oracle" } else { "inféré±1" }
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
    let eval_seed = tcfg.seed ^ 0xDEAD_BEEF;
    let mut best_eval_j =
        run_posthoc_eval(&params, tcfg.lambda_proj, eval_seed, tcfg.oracle_mh, tcfg.eval_seeds);
    params.save(&tcfg.out_path)?;
    println!("  [save] Modèle initial sauvegardé -> {}", tcfg.out_path.display());

    let t_start = Instant::now();
    let mut ep_counter = 0usize;
    let mut ema_g = 0.0f64;

    for step in 1..=tcfg.steps {
        let step_t0 = Instant::now();
        let lr_t = lr_at(tcfg, step);
        opt.lr = lr_t;
        let lam = lambda_at(tcfg, step);

        let mut tasks: Vec<EpTask> = Vec::with_capacity(tcfg.batch_size);
        for _ in 0..tcfg.batch_size {
            let ep = sample_ptgrs_episode(&mut rng, ep_counter);
            ep_counter += 1;
            let m_span = infer_span_slots_for_seq(&ep.seq, &params.cfg);
            let m_h = train_mh(&ep, &params.cfg, tcfg.oracle_mh, &mut rng);
            let seek_seed = rng.next_u64();
            let reread_seed = rng.next_u64();
            tasks.push(EpTask {
                ep,
                m_h,
                m_span,
                seek_seed,
                reread_seed,
            });
        }

        let outs: Vec<EpOut> = std::thread::scope(|s| {
            let params_ref = &params;
            let handles: Vec<_> = tasks
                .iter()
                .map(|t| {
                    std::thread::Builder::new()
                        .stack_size(32 * 1024 * 1024)
                        .spawn_scoped(s, move || run_episode(params_ref, t, lam))
                        .expect("échec spawn épisode")
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("panic dans un épisode"))
                .collect()
        });

        let mut grad_acc = vec![0.0f64; params.data.len()];
        let mut valid = 0usize;
        let mut sum_j = 0.0;
        let mut sum_phi = 0.0;
        let mut sum_proj = 0.0;
        let mut sum_g = 0.0;
        let mut sum_eta = 0.0;
        let mut sum_spans = 0usize;
        let mut sum_wins = 0usize;
        let mut sum_ylen = 0usize;
        for o in &outs {
            if !o.ok {
                continue;
            }
            for (a, g) in grad_acc.iter_mut().zip(o.grads.iter()) {
                *a += *g;
            }
            valid += 1;
            sum_j += o.j;
            sum_phi += o.phi;
            sum_proj += o.proj;
            sum_g += o.g_abd;
            sum_eta += o.eta;
            sum_spans += o.spans;
            sum_wins += o.wins;
            sum_ylen += o.ylen;
        }
        if valid == 0 {
            println!("step {:>4} | ATTENTION: aucun épisode valide (gradients non finis)", step);
            continue;
        }
        let inv_b = 1.0 / valid as f64;
        for v in &mut grad_acc {
            *v *= inv_b;
        }

        // clipping adaptatif : au plus 4x la norme typique récente
        let clip = if ema_g > 0.0 {
            tcfg.max_grad_norm.min((4.0 * ema_g).max(0.5))
        } else {
            tcfg.max_grad_norm
        };
        let gnorm = opt.step_ascent(&mut params.data, &grad_acc, clip);
        if gnorm.is_finite() {
            ema_g = if ema_g == 0.0 {
                gnorm.min(tcfg.max_grad_norm)
            } else {
                0.95 * ema_g + 0.05 * gnorm.min(3.0 * ema_g)
            };
        }
        let step_ms = step_t0.elapsed().as_millis();

        if step == 1 || step % 5 == 0 || step == tcfg.steps {
            let fams: Vec<String> = outs
                .iter()
                .filter(|o| o.ok)
                .map(|o| format!("{}:{}", &o.fam[..o.fam.len().min(5)], o.m_h))
                .collect();
            println!(
                "step {:>4}/{:<4} | J={:>+7.4} phi#={:>+7.4} P_proj={:>+7.4} | G={:>+6.3} eta={:.3} sp={} W={:.1} |Y|={:>4.1} | |g|={:.3} lr={:.1e} lam={:.2} | {}ms | {}",
                step,
                tcfg.steps,
                sum_j * inv_b,
                sum_phi * inv_b,
                sum_proj * inv_b,
                sum_g * inv_b,
                sum_eta * inv_b,
                sum_spans,
                sum_wins as f64 * inv_b,
                sum_ylen as f64 * inv_b,
                gnorm,
                lr_t,
                lam,
                step_ms,
                fams.join(",")
            );
        }

        if step % tcfg.eval_every == 0 || step == tcfg.steps {
            println!(
                "\n[Évaluation post-hoc — étape {} | temps cumulé {:.1}s]",
                step,
                t_start.elapsed().as_secs_f64()
            );
            let eval_j =
                run_posthoc_eval(&params, tcfg.lambda_proj, eval_seed, tcfg.oracle_mh, tcfg.eval_seeds);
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
    params.save(&last_path)?;
    println!("[save] Dernier état -> {}", last_path.display());
    Ok(params)
}