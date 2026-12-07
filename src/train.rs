//! Entraînement PTGRS. J = J_traj(Θ) + λ_cat(step) · P_cat(Y,E).
//!
//! (C15) λ_cat monte linéairement de 0 à lambda_cat_max sur cat_warmup pas.
//!       Au début le re-lecteur gelé ne sait pas abduire : P_cat serait du bruit.
//! (C16) jcfg.tau_temp est FORCÉ à seek_cfg.tau_temp. Deux températures
//!       différentes = on optimise φ d'un système et on fait tourner un autre.
//!
//! φ n'est JAMAIS calculé à l'inférence : ce fichier est le seul à appeler jv2.

use std::path::PathBuf;
use std::time::Instant;

use crate::autodiff::{AdamW, Rng64, Tape};
use crate::calc::{Calc, F64, OnTape};
use crate::jv2::{eval_trajectory_tape, Jv2Config, Jv2Report, TrajReport};
use crate::projection::{eval_projection, ProjConfig, ProjReport};
use crate::ptgrs::{canonical_eval_suite, sample_episode};
use crate::seeker::{infer_mh, seek, SeekConfig, SeekParams, SeekTrace};
use crate::store;
use crate::veracity::Eff;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub lambda_cat_max: f64,
    pub cat_warmup: usize,
    pub eval_every: usize,
    pub seed: u64,
    pub out_path: PathBuf,
    pub seek_cfg: SeekConfig,
    pub jcfg: Jv2Config,
    pub pcfg: ProjConfig,
}

impl Default for TrainConfig {
    fn default() -> Self {
        let seek_cfg = SeekConfig::default();
        let mut jcfg = Jv2Config::default();
        jcfg.tau_temp = seek_cfg.tau_temp; // (C16)
        TrainConfig {
            steps: 300, batch_size: 2, lr: 3e-3, weight_decay: 1e-4,
            max_grad_norm: 2.0, lambda_cat_max: 0.5, cat_warmup: 60,
            eval_every: 25, seed: 0x5EED_0001_CAFE_BABE,
            out_path: PathBuf::from("out/sharp.phis"),
            seek_cfg, jcfg, pcfg: ProjConfig::default(),
        }
    }
}

#[inline]
pub fn lambda_cat(t: &TrainConfig, step: usize) -> f64 {
    if t.cat_warmup == 0 { return t.lambda_cat_max; }
    t.lambda_cat_max * (step as f64 / t.cat_warmup as f64).min(1.0)
}

fn preview(bytes: &[u8]) -> String {
    let mut s = String::new();
    for &b in bytes.iter().take(24) {
        if b.is_ascii_graphic() || b == b' ' { s.push(b as char); }
        else { s.push_str(&format!("\\x{:02x}", b)); }
    }
    if bytes.len() > 24 { s.push_str("..."); }
    s
}

// ===========================================================================
// post-hoc : la cause cachée n'est lue que pour l'affichage
// ===========================================================================

pub fn run_posthoc_eval(
    params: &SeekParams<f64>,
    t: &TrainConfig,
    lcat: f64,
    eval_seed: u64,
) -> f64 {
    let suite = canonical_eval_suite();
    let mut sum_j = 0.0;
    println!("  -------------------------------------------------------------------------------------------------------");
    println!("  {:<16} | {:>3} {:>3} {:>3} | {:>8} {:>6} | {:>6} {:>6} {:>5} | {:>8} {:>3} | {}",
             "Eval (post-hoc)", "C", "Me", "Mh", "phi_bar", "R_rel", "obs%", "dead", "mech", "P_cat", "|Y|", "Y");
    println!("  -------------------------------------------------------------------------------------------------------");
    for (idx, ep) in suite.iter().enumerate() {
        let mut c = F64;
        let eff = Eff::hard(&mut c, &ep.eff);
        let pf = SeekParams::lift(&mut c, params);
        let sd = eval_seed ^ ((idx as u64 + 1).wrapping_mul(0xA5A5_1234));
        let mut r = Rng64::new(sd);
        let tr = seek(&mut c, &pf, &eff, &mut r);
        if tr.causes.is_empty() { continue; }
        let last = tr.causes.len() - 1;
        let mut jc = t.jcfg.clone();
        jc.tau_temp = params.cfg.tau_temp;
        let (_, _, rep) = crate::jv2::eval_cause_f64_full(&tr.causes[last], &eff, &jc, sd);
        let cause = &tr.causes[last];
        let (_, pr) = eval_projection(&mut c, &pf, params, cause, &tr.rho_final,
                                      &eff, &rep, &jc, &t.pcfg, sd ^ 0x517C_C1B7);
        let j = rep.j + lcat * pr.p_cat;
        sum_j += j;
        println!("  {:<16} | {:>3} {:>3} {:>3} | {:>8.4} {:>6.3} | {:>6.2} {:>3}/{:<2} {:>5.1} | {:>+8.4} {:>3} | \"{}\"",
                 ep.hidden.family, eff.c, cause.m_e, cause.m_h,
                 rep.phi_mean, rep.r_rel, 100.0 * rep.obs_on_frac,
                 rep.n_dead, rep.n_windows, rep.live_mech_mean,
                 pr.p_cat, pr.y_len, preview(&pr.y_bytes));
    }
    let mean = sum_j / suite.len().max(1) as f64;
    println!("  -------------------------------------------------------------------------------------------------------");
    println!("  => J post-hoc moyen = {:.4}  (lambda_cat = {:.3})", mean, lcat);
    mean
}

// ===========================================================================

struct EpisodeOut {
    j: f64,
    traj: TrajReport,
    proj: ProjReport,
    tr_diag_last: crate::seeker::StepDiag,
    grads: Vec<f64>,
}

fn run_episode(
    params: &SeekParams<f64>,
    eff_bytes: &[u8],
    t: &TrainConfig,
    lcat: f64,
    seek_seed: u64,
    eval_seed: u64,
) -> Result<EpisodeOut, String> {
    let mut tape = Tape::with_capacity(1 << 20);
    let p_vars = params.to_vars(&mut tape);
    let mut jc = t.jcfg.clone();
    jc.tau_temp = params.cfg.tau_temp; // (C16)

    let (tr, j_traj, traj_rep, proj_var, proj_rep) = {
        let mut ctx = OnTape::new(&mut tape);
        let eff = Eff::hard(&mut ctx, eff_bytes);
        let mut r = Rng64::new(seek_seed);
        let tr: SeekTrace<crate::autodiff::Var> = seek(&mut ctx, &p_vars, &eff, &mut r);
        if tr.causes.is_empty() { return Err("aucun checkpoint produit".into()); }
        let (jv, trep) = eval_trajectory_tape(&mut tape, &tr.causes, &tr.times, &eff, &jc, eval_seed);
        let last = tr.causes.len() - 1;
        let rep_e: &Jv2Report = &trep.ck[last];
        let (pv, prep) = eval_projection(&mut ctx, &p_vars, params, &tr.causes[last],
                                         &tr.rho_final, &eff, rep_e, &jc, &t.pcfg,
                                         eval_seed ^ 0x9E37_79B9);
        (tr, jv, trep, pv, prep)
    };

    let scaled = tape.scale(proj_var, lcat);
    let j_root = tape.add(j_traj, scaled);
    let j_val = tape.val(j_root);
    let g = p_vars.extract_grads(&tape.backward(j_root));
    if !j_val.is_finite() || !g.iter().all(|x| x.is_finite()) {
        return Err(format!("non fini : J={:.3e}", j_val));
    }
    Ok(EpisodeOut {
        j: j_val, traj: traj_rep, proj: proj_rep,
        tr_diag_last: tr.diag[tr.diag.len() - 1].clone(), grads: g,
    })
}

pub fn run_training(t: &TrainConfig) -> std::io::Result<SeekParams<f64>> {
    store::validate(&t.seek_cfg).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let mut rng = Rng64::new(t.seed);
    let mut params = SeekParams::init_random(t.seek_cfg, &mut rng);
    let mut opt = AdamW::new(params.v.len(), t.lr, t.weight_decay);

    println!("===========================================================================================================");
    println!("PHISHARP v3 | params={} | steps={} batch={} lr={} | lambda_cat {} -> {} sur {} pas",
             params.v.len(), t.steps, t.batch_size, t.lr, 0.0, t.lambda_cat_max, t.cat_warmup);
    println!("seek: d_z={} T={} ckpt={:?} top_k={} w_max={} tau={} | jv2: lambda_rel={} front={} shared={} full={}",
             t.seek_cfg.d_z, t.seek_cfg.t_steps, t.seek_cfg.checkpoints, t.seek_cfg.top_k,
             t.seek_cfg.w_max_l1, t.seek_cfg.tau_temp,
             t.jcfg.lambda_rel, t.jcfg.lambda_front, t.jcfg.shared_windows, t.jcfg.force_full_eval);
    println!("===========================================================================================================");
    println!("\n[Évaluation initiale — étape 0]");
    let mut best = run_posthoc_eval(&params, t, 0.0, t.seed ^ 0xDEAD_BEEF);
    store::save(&params, &t.out_path)?;
    println!("  [save] modèle initial -> {}", t.out_path.display());

    let t0 = Instant::now();
    let mut ep_counter = 0usize;
    let mut zero_grad_streak = 0usize;

    for step in 1..=t.steps {
        let st = Instant::now();
        let lcat = lambda_cat(t, step);
        let mut acc = vec![0.0f64; params.v.len()];
        let mut ok = 0usize;
        let (mut sj, mut sphi, mut srel, mut scat) = (0.0, 0.0, 0.0, 0.0);
        let (mut sobs, mut sdead, mut swin, mut smech) = (0.0, 0usize, 0usize, 0.0);
        let mut kill = [0usize; 4];
        let mut last_fam = "";
        let mut last_diag: Option<crate::seeker::StepDiag> = None;
        let mut last_ylen = 0usize;
        let mut front_hits = 0usize;

        for _ in 0..t.batch_size {
            let ep = sample_episode(&mut rng, ep_counter);
            ep_counter += 1;
            let sd = rng.next_u64();
            let es = rng.next_u64();
            match run_episode(&params, &ep.eff, t, lcat, sd, es) {
                Err(e) => { eprintln!("  [skip] {} : {}", ep.hidden.family, e); }
                Ok(o) => {
                    for i in 0..acc.len() { acc[i] += o.grads[i]; }
                    ok += 1;
                    let ck = &o.traj.ck[o.traj.ck.len() - 1];
                    sj += o.j;
                    sphi += o.traj.j_weighted;
                    srel += ck.r_rel;
                    scat += o.proj.p_cat;
                    sobs += ck.obs_on_frac;
                    sdead += ck.n_dead; swin += ck.n_windows;
                    smech += ck.live_mech_mean;
                    for i in 0..4 { kill[i] += ck.kill_hist[i]; }
                    front_hits += o.traj.frontier_flags.iter().filter(|&&b| b).count();
                    last_fam = ep.hidden.family;
                    last_diag = Some(o.tr_diag_last);
                    last_ylen = o.proj.y_len;
                }
            }
        }
        if ok == 0 { println!("step {:>4} | aucun épisode valide", step); continue; }
        let inv = 1.0 / ok as f64;
        for v in acc.iter_mut() { *v *= inv; }
        let gn = opt.step_ascent(&mut params.v, &acc, t.max_grad_norm);

        if gn == 0.0 { zero_grad_streak += 1; } else { zero_grad_streak = 0; }

        if step == 1 || step % 5 == 0 || step == t.steps {
            let d = last_diag.as_ref();
            println!(
                "step {:>4}/{:<4} | {:<17} | J={:>+7.4} phi={:>+7.4} R={:.3} Pcat={:>+7.4} | obs={:.2} dead={}/{} mech={:.1} kill={:?} front={} | nnz={} pur={} |Y|={} | |g|={:.3} | {}ms",
                step, t.steps, last_fam, sj*inv, sphi*inv, srel*inv, scat*inv,
                sobs*inv, sdead, swin, smech*inv, kill, front_hits,
                d.map(|x| x.nnz).unwrap_or(0), d.map(|x| x.spans_pure).unwrap_or(0),
                last_ylen, gn, st.elapsed().as_millis());
        }
        if zero_grad_streak == 20 {
            println!("  [!] |g| = 0 sur 20 pas consécutifs : toutes les fenêtres meurent.");
            println!("      Regarder kill= ci-dessus : [V, G_E+, phi_s, Phi22]. Ce n'est pas un");
            println!("      gradient mal calculé, c'est le paysage. Aucun terme correctif ajouté.");
        }

        if step % t.eval_every == 0 || step == t.steps {
            println!("\n[Évaluation post-hoc — étape {} | {:.1}s]", step, t0.elapsed().as_secs_f64());
            let ej = run_posthoc_eval(&params, t, lcat, t.seed ^ 0xDEAD_BEEF);
            if ej >= best {
                best = ej;
                store::save(&params, &t.out_path)?;
                println!("  [save] meilleur J={:.4} -> {}", best, t.out_path.display());
            }
            report_dead_params(&params, &acc);
        }
    }
    Ok(params)
}

/// Transparence : quels groupes ne reçoivent AUCUN gradient. Attendu sous (C14) :
/// out_kappa_stop et out_theta_stop (rangées dures non multipliées par alpha_alive).
fn report_dead_params(p: &SeekParams<f64>, g: &[f64]) {
    let l = &p.lay;
    let groups: [(&str, usize, usize); 8] = [
        ("span_gate", l.w_span_gate, l.w_prev_q),
        ("messages",  l.w_self,     l.psi_w1),
        ("psi",       l.psi_w1,     l.phi_w1),
        ("phi_bias",  l.phi_w1,     l.gamma_u_raw),
        ("dynamique", l.gamma_u_raw, l.out_w_z),
        ("out_ondes", l.out_w_z,    l.out_kappa_stop),
        ("out_arret", l.out_kappa_stop, l.out_mix_ee),
        ("out_mix",   l.out_mix_ee, l.total),
    ];
    let dead: Vec<&str> = groups.iter()
        .filter(|&&(_, a, b)| g[a..b].iter().all(|&x| x == 0.0))
        .map(|&(n, _, _)| n).collect();
    if !dead.is_empty() {
        println!("  [grad] groupes à gradient nul : {:?}  (out_arret attendu : convention C14)", dead);
    }
}