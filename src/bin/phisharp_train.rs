//! Binaire CLI `phisharp-train` : entrainement Adam pur (sans weight decay ni MDL),
//! sauvegarde signee SHA-256 (`out/sharp.phis`) et verification stricte de relecture.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use phisharp::config::{ModelConfig, ModelFlags, PhiSpec, PhisError, ThetaLayout};
use phisharp::distributions::{LeafDistribution, LeafSampler, Rng};
use phisharp::phis::PhisModel;
use phisharp::train::{
    evaluate_dataset, init_theta, num_heads_from_layout, theta_len_from_layout, train, AdamConfig,
    EstimatorKind, EvalSummary, HeadSchedule, RewardMode, StepRecord, TempSchedule, TrainConfig,
};

// ============================================================================
// [FRONTIERE LOT 1-5] : seuls points de contact avec config.rs et phis.rs.
// Ajuster uniquement ces 4 fonctions si les noms locaux des Lots 1-5 different.
// ============================================================================

fn build_model_config(args: &CliArgs) -> Result<ModelConfig, PhisError> {
    if args.k_freqs == 0 {
        return Err(PhisError::InvalidConfig("--k-freqs doit etre >= 1"));
    }
    let d_phi = 2 * args.k_freqs;
    let phi = PhiSpec::Fourier { k_freqs: args.k_freqs };
    let flags = ModelFlags {
        w_phi_zero: args.w_phi_zero,
        obs_gate: !args.no_obs_gate,
    };
    Ok(ModelConfig {
        d: args.d,
        d_ff: args.d_ff,
        d_phi,
        layers: args.layers,
        m_c: args.m_c,
        b: args.b,
        n_bar: args.n_bar,
        lambda_bar: args.lambda_bar,
        phi,
        flags,
    })
}

fn build_layout(cfg: &ModelConfig, n_heads: usize) -> Result<ThetaLayout, PhisError> {
    ThetaLayout::build(cfg, n_heads)
}

fn save_signed_model(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    path: &Path,
) -> Result<(), PhisError> {
    let model = PhisModel::new(cfg.clone(), layout.clone(), theta.to_vec())?;
    model.save_to_path(path)
}

fn load_signed_model(path: &Path) -> Result<(ModelConfig, ThetaLayout, Vec<f64>), PhisError> {
    let model = PhisModel::load_from_path(path)?;
    Ok((model.cfg, model.layout, model.theta))
}

// ============================================================================
// Parseur CLI strict (zero dependance externe)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SaveChoice {
    Best,
    Final,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EstimatorChoice {
    Reinforce,
    ReinforceEma,
    Loo,
    GumbelSt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RewardChoice {
    Binary,
    Soft,
}

#[derive(Debug, Clone)]
struct CliArgs {
    out_path: PathBuf,
    load_path: Option<PathBuf>,
    json_out: Option<PathBuf>,
    verify_roundtrip: bool,
    save_choice: SaveChoice,
    steps: usize,
    batch_size: usize,
    n_train: usize,
    eval_every: usize,
    eval_samples: usize,
    log_every: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    max_grad_norm: Option<f64>,
    tau_start: f64,
    tau_end: f64,
    tau_pol: f64,
    tau_gumbel: f64,
    k_samples: usize,
    estimator: EstimatorChoice,
    ema_decay: f64,
    reward_mode: RewardChoice,
    soft_weight: f64,
    mold_weight: f64,
    reflexive_weight: f64,
    leaf_dist: LeafDistribution,
    head_schedule: HeadSchedule,
    seed: u64,
    eval_seed: u64,
    // Architecture si creation d'un nouveau modele (hors --load)
    d: usize,
    d_ff: usize,
    layers: usize,
    h: usize,
    k_freqs: usize,
    m_c: usize,
    b: usize,
    n_bar: usize,
    lambda_bar: usize,
    w_phi_zero: bool,
    no_obs_gate: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            out_path: PathBuf::from("out/sharp.phis"),
            load_path: None,
            json_out: None,
            verify_roundtrip: true,
            save_choice: SaveChoice::Best,
            steps: 50,
            batch_size: 4,
            n_train: 4,
            eval_every: 10,
            eval_samples: 32,
            log_every: 5,
            lr: 3e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            max_grad_norm: Some(5.0),
            tau_start: 0.5,
            tau_end: 0.05,
            tau_pol: 1.0,
            tau_gumbel: 0.5,
            k_samples: 4,
            estimator: EstimatorChoice::Loo,
            ema_decay: 0.9,
            reward_mode: RewardChoice::Soft,
            soft_weight: 1.0,
            mold_weight: 1.0,
            reflexive_weight: 0.0,
            leaf_dist: LeafDistribution::UniformLeaves,
            head_schedule: HeadSchedule::Single(0),
            seed: 2026_01,
            eval_seed: 2026_99,
            d: 8,
            d_ff: 16,
            layers: 2,
            h: 2,
            k_freqs: 4,
            m_c: 6,
            b: 8,
            n_bar: 2,
            lambda_bar: 2,
            w_phi_zero: true,
            no_obs_gate: false,
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage: phisharp-train [OPTIONS]\n\
         \n\
         E/S :\n\
         \t--out PATH               Chemin du .phis signe (defaut: out/sharp.phis)\n\
         \t--load PATH              Reprendre depuis un .phis signe existant\n\
         \t--json-out PATH          Ecrire la courbe d'entrainement en JSON strict\n\
         \t--save best|final        Parametres sauvegardes (defaut: best)\n\
         \t--no-verify-roundtrip    Desactiver la relecture de controle SHA-256\n\
         \n\
         Entrainement (Adam pur, sans weight decay ni MDL) :\n\
         \t--steps N                Nombre de pas (0 = init + sauvegarde signee seule)\n\
         \t--batch-size N           Taille du mini-lot (defaut: 4)\n\
         \t--n-train N              Longueur des feuilles d'entrainement (defaut: 4)\n\
         \t--eval-every N           Frequence d'evaluation (0 = desactive)\n\
         \t--eval-samples N         Echantillons d'evaluation (defaut: 32)\n\
         \t--log-every N            Frequence d'affichage stdout (defaut: 5)\n\
         \t--lr X --beta1 X --beta2 X --eps X\n\
         \t--max-grad-norm X|none   Clipping L2 explicite (defaut: 5.0)\n\
         \t--tau-start X --tau-end X  Recuit exponentiel du moule lisse\n\
         \t--tau-pol X              Temperature de politique REINFORCE/LOO\n\
         \t--tau-gumbel X           Temperature Gumbel-Softmax ST\n\
         \t--k-samples N            Echantillons par perception (REINFORCE/LOO)\n\
         \t--estimator reinforce|reinforce-ema|loo|gumbel-st\n\
         \t--ema-decay X            Decroissance EMA (reinforce-ema)\n\
         \t--reward-mode binary|soft  Recompense sans MDL\n\
         \t--soft-weight X          Poids de -D^h_tau dans reward-mode=soft\n\
         \t--mold-weight X          Poids du gradient continu du moule (REINFORCE/LOO)\n\
         \t--reflexive-weight X     Poids de coherence reflexive C10.6(iii)\n\
         \t--dist uniform|crp:<alpha>|bytes\n\
         \t--heads single:<i>|all|round-robin\n\
         \t--seed U64 --eval-seed U64\n\
         \n\
         Architecture (si --load absent) :\n\
         \t--d N --d-ff N --layers N --h N --k-freqs N\n\
         \t--m-c N --b N --n-bar N --lambda-bar N\n\
         \t--w-phi-zero | --full-w-phi\n\
         \t--no-obs-gate"
    );
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("argument manquant apres {flag}"))
}

fn parse_dist(s: &str) -> Result<LeafDistribution, String> {
    if s == "uniform" {
        Ok(LeafDistribution::UniformLeaves)
    } else if s == "bytes" {
        Ok(LeafDistribution::UniformBytes)
    } else if let Some(rest) = s.strip_prefix("crp:") {
        let alpha: f64 = rest
            .parse()
            .map_err(|_| format!("alpha CRP invalide: {rest}"))?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(format!("alpha CRP doit etre > 0 fini: {alpha}"));
        }
        Ok(LeafDistribution::Crp { alpha })
    } else {
        Err(format!(
            "loi --dist inconnue: {s} (attendu: uniform, crp:<alpha>, bytes)"
        ))
    }
}

fn parse_heads(s: &str) -> Result<HeadSchedule, String> {
    if s == "all" {
        Ok(HeadSchedule::AllHeads)
    } else if s == "round-robin" {
        Ok(HeadSchedule::RoundRobin)
    } else if let Some(rest) = s.strip_prefix("single:") {
        let idx: usize = rest
            .parse()
            .map_err(|_| format!("indice de tete invalide: {rest}"))?;
        Ok(HeadSchedule::Single(idx))
    } else {
        Err(format!(
            "--heads inconnu: {s} (attendu: single:<i>, all, round-robin)"
        ))
    }
}

fn parse_args() -> Result<CliArgs, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    let mut a = CliArgs::default();
    let mut i = 0usize;
    while i < raw.len() {
        let flag = raw[i].as_str();
        match flag {
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            "--out" => a.out_path = PathBuf::from(next_val(&raw, &mut i, flag)?),
            "--load" => a.load_path = Some(PathBuf::from(next_val(&raw, &mut i, flag)?)),
            "--json-out" => a.json_out = Some(PathBuf::from(next_val(&raw, &mut i, flag)?)),
            "--no-verify-roundtrip" => a.verify_roundtrip = false,
            "--save" => {
                a.save_choice = match next_val(&raw, &mut i, flag)? {
                    "best" => SaveChoice::Best,
                    "final" => SaveChoice::Final,
                    v => return Err(format!("--save invalide: {v} (best|final)")),
                };
            }
            "--steps" => a.steps = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--batch-size" => a.batch_size = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--n-train" => a.n_train = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--eval-every" => a.eval_every = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--eval-samples" => a.eval_samples = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--log-every" => a.log_every = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--lr" => a.lr = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--beta1" => a.beta1 = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--beta2" => a.beta2 = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--eps" => a.eps = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--max-grad-norm" => {
                let v = next_val(&raw, &mut i, flag)?;
                a.max_grad_norm = if v == "none" {
                    None
                } else {
                    Some(parse_val(v, flag)?)
                };
            }
            "--tau-start" => a.tau_start = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--tau-end" => a.tau_end = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--tau-pol" => a.tau_pol = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--tau-gumbel" => a.tau_gumbel = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--k-samples" => a.k_samples = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--estimator" => {
                a.estimator = match next_val(&raw, &mut i, flag)? {
                    "reinforce" => EstimatorChoice::Reinforce,
                    "reinforce-ema" => EstimatorChoice::ReinforceEma,
                    "loo" => EstimatorChoice::Loo,
                    "gumbel-st" => EstimatorChoice::GumbelSt,
                    v => return Err(format!("--estimator inconnu: {v}")),
                };
            }
            "--ema-decay" => a.ema_decay = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--reward-mode" => {
                a.reward_mode = match next_val(&raw, &mut i, flag)? {
                    "binary" => RewardChoice::Binary,
                    "soft" => RewardChoice::Soft,
                    v => return Err(format!("--reward-mode inconnu: {v}")),
                };
            }
            "--soft-weight" => a.soft_weight = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--mold-weight" => a.mold_weight = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--reflexive-weight" => {
                a.reflexive_weight = parse_val(next_val(&raw, &mut i, flag)?, flag)?
            }
            "--dist" => a.leaf_dist = parse_dist(next_val(&raw, &mut i, flag)?)?,
            "--heads" => a.head_schedule = parse_heads(next_val(&raw, &mut i, flag)?)?,
            "--seed" => a.seed = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--eval-seed" => a.eval_seed = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--d" => a.d = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--d-ff" => a.d_ff = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--layers" => a.layers = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--h" => a.h = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--k-freqs" => a.k_freqs = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--m-c" => a.m_c = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--b" => a.b = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--n-bar" => a.n_bar = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--lambda-bar" => a.lambda_bar = parse_val(next_val(&raw, &mut i, flag)?, flag)?,
            "--w-phi-zero" => a.w_phi_zero = true,
            "--full-w-phi" => a.w_phi_zero = false,
            "--no-obs-gate" => a.no_obs_gate = true,
            other => return Err(format!("option inconnue: {other} (utiliser --help)")),
        }
        i += 1;
    }
    Ok(a)
}

fn parse_val<T: std::str::FromStr>(s: &str, flag: &str) -> Result<T, String> {
    s.parse::<T>()
        .map_err(|_| format!("valeur invalide pour {flag}: {s}"))
}

fn build_estimator(args: &CliArgs) -> EstimatorKind {
    let reward_mode = match args.reward_mode {
        RewardChoice::Binary => RewardMode::BinaryExact,
        RewardChoice::Soft => RewardMode::ExactMinusSoftDefect {
            soft_weight: args.soft_weight,
        },
    };
    match args.estimator {
        EstimatorChoice::Reinforce => EstimatorKind::Reinforce {
            k_samples: args.k_samples,
            use_ema_baseline: false,
            ema_decay: args.ema_decay,
            tau_pol: args.tau_pol,
            reward_mode,
        },
        EstimatorChoice::ReinforceEma => EstimatorKind::Reinforce {
            k_samples: args.k_samples,
            use_ema_baseline: true,
            ema_decay: args.ema_decay,
            tau_pol: args.tau_pol,
            reward_mode,
        },
        EstimatorChoice::Loo => EstimatorKind::Loo {
            k_samples: args.k_samples,
            tau_pol: args.tau_pol,
            reward_mode,
        },
        EstimatorChoice::GumbelSt => EstimatorKind::GumbelSt {
            tau_gumbel: args.tau_gumbel,
        },
    }
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("impossible de creer {:?}: {e}", parent))?;
        }
    }
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.12e}")
    } else {
        "null".to_string()
    }
}

fn format_history_json(
    history: &[StepRecord],
    best_step: usize,
    total_ms: f64,
    clip_count: usize,
) -> String {
    let items: Vec<String> = history
        .iter()
        .map(|r| {
            let eval_json = match &r.eval {
                Some(ev) => format!(
                    "{{\"exact_rate\":{},\"certified_rate\":{},\"c23_4_violations\":{},\"mean_d_tau\":{},\"obs_valid_rate\":{},\"bank_ok_rate\":{},\"dec_ok_rate\":{},\"t22_3_ratio\":{}}}",
                    json_f64(ev.exact_rate),
                    json_f64(ev.certified_rate),
                    ev.c23_4_violations,
                    json_f64(ev.mean_d_tau),
                    json_f64(ev.obs_valid_rate),
                    json_f64(ev.bank_ok_rate),
                    json_f64(ev.dec_ok_rate),
                    ev.t22_3_ratio.map(json_f64).unwrap_or_else(|| "null".to_string()),
                ),
                None => "null".to_string(),
            };
            format!(
                "{{\"step\":{},\"tau_mold\":{},\"mean_reward\":{},\"mean_return\":{},\"mean_d_tau\":{},\"mean_loss\":{},\"certified_rate\":{},\"raw_grad_norm\":{},\"clipped\":{},\"norm2_trunk\":{},\"norm2_obs\":{},\"norm2_lat\":{},\"norm2_mold\":{},\"step_ms\":{},\"eval\":{}}}",
                r.step,
                json_f64(r.tau_mold),
                json_f64(r.mean_reward),
                json_f64(r.mean_return),
                json_f64(r.mean_d_tau),
                json_f64(r.mean_loss),
                json_f64(r.certified_rate),
                json_f64(r.raw_grad_norm),
                if r.was_clipped { "true" } else { "false" },
                json_f64(r.block_stats.norm2_trunk),
                json_f64(r.block_stats.norm2_obs),
                json_f64(r.block_stats.norm2_lat),
                json_f64(r.block_stats.norm2_mold),
                json_f64(r.step_ms),
                eval_json
            )
        })
        .collect();
    format!(
        "{{\"best_step\":{},\"clip_count\":{},\"total_ms\":{},\"history\":[{}]}}",
        best_step,
        clip_count,
        json_f64(total_ms),
        items.join(",")
    )
}

fn format_eval_line(tag: &str, ev: &EvalSummary) -> String {
    let ceil = ev
        .t22_3_ratio
        .map(|v| format!("{v:.4}"))
        .unwrap_or_else(|| "NA".to_string());
    format!(
        "{tag}: N={} n_eval={} exact={:.4} cert={:.4} p23_3={:.4} viol_C23.4={} d_tau={:.4} eta={:.4} obs_ok={:.4} bank_ok={:.4} dec_ok={:.4} causes={} t22_3={}",
        ev.n_eval, ev.num_samples, ev.exact_rate, ev.certified_rate, ev.p23_3_ready_rate,
        ev.c23_4_violations, ev.mean_d_tau, ev.mean_eta_tau, ev.obs_valid_rate,
        ev.bank_ok_rate, ev.dec_ok_rate, ev.distinct_causes, ceil
    )
}

fn run() -> Result<(), String> {
    let args = parse_args()?;

    let (cfg, layout, initial_theta) = match &args.load_path {
        Some(path) => {
            println!("chargement du modele signe : {}", path.display());
            load_signed_model(path).map_err(|e| format!("echec chargement {:?}: {e:?}", path))?
        }
        None => {
            let cfg = build_model_config(&args).map_err(|e| format!("config invalide: {e:?}"))?;
            let layout =
                build_layout(&cfg, args.h).map_err(|e| format!("layout invalide: {e:?}"))?;
            let theta = init_theta(&cfg, &layout, args.seed)
                .map_err(|e| format!("init_theta invalide: {e:?}"))?;
            (cfg, layout, theta)
        }
    };

    let n_params = theta_len_from_layout(&layout);
    let n_heads = num_heads_from_layout(&cfg, &layout)
        .map_err(|e| format!("num_heads invalide: {e:?}"))?;
    println!(
        "modele: d={} d_ff={} d_phi={} L={} H={} M_c={} b={} n_bar={} lambda_bar={} params={}",
        cfg.d, cfg.d_ff, cfg.d_phi, cfg.layers, n_heads, cfg.m_c, cfg.b, cfg.n_bar, cfg.lambda_bar, n_params
    );

    let theta_to_save: Vec<f64> = if args.steps == 0 {
        println!("mode=init_only (0 pas Adam) : sauvegarde directe du vecteur initial");
        if args.eval_samples > 0 {
            let sampler = LeafSampler::new(args.n_train, cfg.b, args.leaf_dist)
                .map_err(|e| format!("LeafSampler: {e:?}"))?;
            let mut erng = Rng::new(args.eval_seed);
            let mut eval_batch = Vec::with_capacity(args.eval_samples);
            for _ in 0..args.eval_samples {
                eval_batch.push(
                    sampler
                        .sample_canonical(&mut erng)
                        .map_err(|e| format!("sample_canonical: {e:?}"))?,
                );
            }
            let head = match args.head_schedule {
                HeadSchedule::Single(h) => h.min(n_heads - 1),
                _ => 0,
            };
            let ev = evaluate_dataset(&cfg, &layout, &initial_theta, &eval_batch, head, args.tau_start)
                .map_err(|e| format!("evaluate_dataset: {e:?}"))?;
            println!("{}", format_eval_line("eval_init", &ev));
        }
        initial_theta
    } else {
        let estimator = build_estimator(&args);
        let tcfg = TrainConfig {
            steps: args.steps,
            batch_size: args.batch_size,
            n_train: args.n_train,
            eval_every: args.eval_every,
            eval_samples: args.eval_samples,
            leaf_dist: args.leaf_dist,
            estimator,
            head_schedule: args.head_schedule,
            adam: AdamConfig {
                lr: args.lr,
                beta1: args.beta1,
                beta2: args.beta2,
                eps: args.eps,
                max_grad_norm: args.max_grad_norm,
            },
            tau_mold: TempSchedule {
                start: args.tau_start,
                end: args.tau_end,
            },
            mold_weight_discrete: args.mold_weight,
            reflexive_weight: args.reflexive_weight,
            seed: args.seed,
            eval_seed: args.eval_seed,
        };

        println!(
            "entrainement: steps={} batch={} N={} est={} dist={} lr={:.3e} tau={}->{} seed={}",
            tcfg.steps,
            tcfg.batch_size,
            tcfg.n_train,
            tcfg.estimator.name(),
            tcfg.leaf_dist.name(),
            tcfg.adam.lr,
            tcfg.tau_mold.start,
            tcfg.tau_mold.end,
            tcfg.seed
        );

        let res = train(&cfg, &layout, initial_theta, &tcfg)
            .map_err(|e| format!("echec entrainement: {e:?}"))?;

        for r in &res.history {
            let show = args.log_every > 0
                && (r.step == 1 || r.step % args.log_every == 0 || r.step == tcfg.steps);
            if show {
                let clip_tag = if r.was_clipped { " CLIP" } else { "" };
                println!(
                    "step {:>4}/{} tau={:.4} loss={:.4} d_tau={:.4} rew={:.3} cert={:.3} ||g||={:.3e}{} ({:.1} ms)",
                    r.step, tcfg.steps, r.tau_mold, r.mean_loss, r.mean_d_tau,
                    r.mean_reward, r.certified_rate, r.raw_grad_norm, clip_tag, r.step_ms
                );
            }
            if let Some(ev) = &r.eval {
                println!("  {}", format_eval_line(&format!("eval@{}", r.step), ev));
            }
        }

        println!(
            "termine en {:.1} ms | clips={} | best_step={} | ema_baseline_finale={:.4}",
            res.total_ms, res.clip_count, res.best_step, res.final_ema_baseline
        );
        if let Some(ev) = &res.best_eval {
            println!("  {}", format_eval_line("best_eval", ev));
        }

        if let Some(jpath) = &args.json_out {
            ensure_parent_dir(jpath)?;
            let js = format_history_json(&res.history, res.best_step, res.total_ms, res.clip_count);
            fs::write(jpath, js).map_err(|e| format!("ecriture JSON {:?}: {e}", jpath))?;
            println!("courbe JSON ecrite : {}", jpath.display());
        }

        match args.save_choice {
            SaveChoice::Best if res.best_eval.is_some() => {
                println!("sauvegarde selectionnee : theta_best (step {})", res.best_step);
                res.theta_best
            }
            _ => {
                println!("sauvegarde selectionnee : theta_final (step {})", tcfg.steps);
                res.theta_final
            }
        }
    };

    ensure_parent_dir(&args.out_path)?;
    save_signed_model(&cfg, &layout, &theta_to_save, &args.out_path)
        .map_err(|e| format!("echec sauvegarde {:?}: {e:?}", args.out_path))?;

    let raw = fs::read(&args.out_path)
        .map_err(|e| format!("echec lecture de controle {:?}: {e}", args.out_path))?;
    if raw.len() < 36 {
        return Err(format!(
            "fichier {:?} trop court ({} octets)",
            args.out_path,
            raw.len()
        ));
    }
    let sha_tail = hex_lower(&raw[raw.len() - 32..]);

    if args.verify_roundtrip {
        let (_rcfg, _rlayout, rtheta) = load_signed_model(&args.out_path)
            .map_err(|e| format!("echec verification SHA-256/relecture: {e:?}"))?;
        if rtheta.len() != theta_to_save.len() {
            return Err(format!(
                "echec roundtrip: taille theta {} != {}",
                rtheta.len(),
                theta_to_save.len()
            ));
        }
        for (idx, (&a, &b)) in rtheta.iter().zip(theta_to_save.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                return Err(format!(
                    "echec roundtrip bit-a-bit a l'indice {idx}: {a} != {b}"
                ));
            }
        }
        println!(
            "sauvegarde OK : {} ({} octets) | sha256_corps={} | roundtrip bit-a-bit=OK",
            args.out_path.display(),
            raw.len(),
            sha_tail
        );
    } else {
        println!(
            "sauvegarde ecrite (roundtrip desactive) : {} ({} octets) | sha256_corps={}",
            args.out_path.display(),
            raw.len(),
            sha_tail
        );
    }

    Ok(())
}

fn main() {
    if let Err(msg) = run() {
        eprintln!("erreur: {msg}");
        process::exit(1);
    }
}
