use phisharp::config::{ArchDims, InfHparams, RamLayout, TrainHparams, detect_ram_limit};
use phisharp::data::{Family, make_structural_seq, permute_sample, sample_curriculum};
use phisharp::loss::{LossReport, l_anti_batch, train_step_sample};
use phisharp::mod_r::{r_bwd, r_fwd};
use phisharp::params::{AdamW, ModelFile, Theta};
use phisharp::rng::Rng;
use phisharp::wpass::MRel;
use phisharp::{DTYPE_F32, DTYPE_F64};
use std::process::ExitCode;

struct TrainArgs {
    out: String,
    resume: Option<String>,
    steps: usize,
    batch: usize,
    seed: u64,
    dtype_code: u32,
    bitpack: bool,
    lr_max: f64,
    lr_min: f64,
    log_every: usize,
}

fn parse_args() -> Result<TrainArgs, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = TrainArgs {
        out: "out/sharp.phis".into(),
        resume: None,
        steps: 300,
        batch: 4,
        seed: 42,
        dtype_code: DTYPE_F32,
        bitpack: false,
        lr_max: 3e-4,
        lr_min: 1e-5,
        log_every: 20,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => { cfg.out = args.get(i + 1).ok_or("--out")?.clone(); i += 2; }
            "--resume" => { cfg.resume = Some(args.get(i + 1).ok_or("--resume")?.clone()); i += 2; }
            "--steps" => { cfg.steps = args.get(i + 1).ok_or("--steps")?.parse().map_err(|_| "--steps")?; i += 2; }
            "--batch" => { cfg.batch = args.get(i + 1).ok_or("--batch")?.parse().map_err(|_| "--batch")?; i += 2; }
            "--seed" => { cfg.seed = args.get(i + 1).ok_or("--seed")?.parse().map_err(|_| "--seed")?; i += 2; }
            "--dtype" => {
                let d = args.get(i + 1).ok_or("--dtype")?;
                cfg.dtype_code = match d.as_str() {
                    "f32" => DTYPE_F32,
                    "f64" => DTYPE_F64,
                    _ => return Err("--dtype doit valoir f32 ou f64".into()),
                };
                i += 2;
            }
            "--bitpack" => { cfg.bitpack = true; i += 1; }
            "--lr-max" => { cfg.lr_max = args.get(i + 1).ok_or("--lr-max")?.parse().map_err(|_| "--lr-max")?; i += 2; }
            "--lr-min" => { cfg.lr_min = args.get(i + 1).ok_or("--lr-min")?.parse().map_err(|_| "--lr-min")?; i += 2; }
            "--log-every" => { cfg.log_every = args.get(i + 1).ok_or("--log-every")?.parse().map_err(|_| "--log-every")?; i += 2; }
            other => return Err(format!("argument inconnu : {other}")),
        }
    }
    if cfg.batch == 0 {
        return Err("--batch doit être >= 1".into());
    }
    Ok(cfg)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn cosine_lr(step: usize, total: usize, lr_max: f64, lr_min: f64) -> f64 {
    let warmup = (total / 20).max(1);
    if step < warmup {
        return lr_max * ((step + 1) as f64) / (warmup as f64);
    }
    let frac = ((step - warmup) as f64) / ((total.saturating_sub(warmup)).max(1) as f64);
    lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * frac.clamp(0.0, 1.0)).cos())
}

fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("erreur: {msg}");
            return ExitCode::from(2);
        }
    };

    let mut rng = Rng::from_seed(cfg.seed);
    let mut hp = TrainHparams::reference();
    hp.lr_max = cfg.lr_max;
    hp.lr_min = cfg.lr_min;
    hp.b_ram = detect_ram_limit();

    let (mut theta, mut inf, ram) = match &cfg.resume {
        Some(path) => match ModelFile::load(path) {
            Ok(mf) => (mf.theta, mf.inf, mf.ram),
            Err(msg) => {
                eprintln!("erreur resume: {msg}");
                return ExitCode::from(3);
            }
        },
        None => {
            let arch = ArchDims::reference();
            let th = Theta::init_canonical(arch, &mut rng);
            let mut inf0 = InfHparams::reference();
            inf0.tau_v = hp.tau_v_star();
            let ram0 = RamLayout::for_dtype(cfg.dtype_code, cfg.bitpack);
            (th, inf0, ram0)
        }
    };

    let mut opt = AdamW::new(theta.data.len());
    let mut grad = Theta::zeros(theta.arch);
    let inv_batch = 1.0 / (cfg.batch as f64);
    let empty_rel = MRel::empty(theta.arch.k_f, theta.arch.d);

    let mut last_tau_g = 1.0;
    let mut last_tau_s = 1.0;

    for step in 0..cfg.steps {
        let prog = if cfg.steps > 1 {
            (step as f64) / ((cfg.steps - 1) as f64)
        } else {
            1.0
        };

        // Curriculum en 3 phases + recuit températures Gumbel/softmax (§4.6)
        let (len_lo, len_hi, max_fam, tau_g, tau_s) = if prog < 1.0 / 3.0 {
            let p = prog * 3.0;
            (8, 16, 3, lerp(1.0, 0.5, p), lerp(1.0, 0.5, p))
        } else if prog < 2.0 / 3.0 {
            let p = (prog - 1.0 / 3.0) * 3.0;
            (12, 24, 5, lerp(0.5, 0.2, p), lerp(0.5, 0.2, p))
        } else {
            let p = (prog - 2.0 / 3.0) * 3.0;
            (16, 32, 7, lerp(0.2, 0.05, p), lerp(0.2, 0.05, p))
        };
        last_tau_g = tau_g;
        last_tau_s = tau_s;

        let lr = cosine_lr(step, cfg.steps, hp.lr_max, hp.lr_min);
        grad.zero_all();

        let mut agg = LossReport::default();
        let mut batch_samples = Vec::with_capacity(cfg.batch);
        let mut r_batch = Vec::with_capacity(cfg.batch);

        for _ in 0..cfg.batch {
            let raw = sample_curriculum(&hp, len_lo, len_hi, max_fam, &mut rng);
            let perm = rng.random_perm_sa();
            let samp = permute_sample(&raw, &perm);

            // Paire contrastée : même structure (permutation S_A) ou famille différente
            let same_pair = rng.next_f64_01() < 0.5;
            let pair = if same_pair {
                let p2 = rng.random_perm_sa();
                permute_sample(&samp, &p2)
            } else {
                let mut alt_idx = rng.usize_below(7);
                if samp.family.class_id() == alt_idx {
                    alt_idx = (alt_idx + 1) % 7;
                }
                let (b, n) = make_structural_seq(Family::from_index(alt_idx), samp.bytes.len(), &mut rng);
                phisharp::data::SeqSample {
                    bytes: b,
                    nu_brk: n,
                    family: Family::from_index(alt_idx),
                    t_star: None,
                    is_structured: true,
                }
            };

            let (rep, r_vec) = train_step_sample(
                &theta,
                &inf,
                &hp,
                &ram,
                &samp,
                &pair,
                same_pair,
                tau_g,
                tau_s,
                &mut rng,
                &mut grad,
                inv_batch,
            );
            agg.add_scaled(&rep, inv_batch);
            batch_samples.push(samp);
            r_batch.push(r_vec);
        }

        // L_anti sur le batch de représentations R_Theta (anti-effondrement variance/covariance)
        if cfg.batch >= 2 {
            let (l_anti, d_anti) = l_anti_batch(&r_batch, hp.gamma_0, inf.eps);
            agg.l_anti = l_anti;
            agg.total += hp.lambda_anti * l_anti;
            let mut df_d = Vec::new();
            let mut db_d = Vec::new();
            let mut ds_d = Vec::new();
            for (bi, samp) in batch_samples.iter().enumerate() {
                let (_, rc) = r_fwd(&theta, &empty_rel, &samp.bytes, inf.eps);
                let g_scaled: Vec<f64> = d_anti[bi].iter().map(|&v| v * hp.lambda_anti).collect();
                r_bwd(&theta, &rc, &g_scaled, &mut grad, &mut df_d, &mut db_d, &mut ds_d);
            }
        }

        let gnorm = opt.step(
            &mut theta,
            &grad,
            lr,
            hp.beta1,
            hp.beta2,
            hp.eps_opt,
            hp.weight_decay,
            hp.g_clip,
        );

        if !gnorm.is_finite() || !theta.all_finite() {
            eprintln!("erreur: divergence numérique (NaN/Inf) au step {step}");
            return ExitCode::from(5);
        }

        if step == 0 || (step + 1) % cfg.log_every == 0 || step + 1 == cfg.steps {
            println!(
                "step={:04}/{} lr={lr:.2e} tau_g={tau_g:.3} gnorm={gnorm:.3} tot={:.4} fit={:.4} nt1={:.4} anti={:.4} sep={:.4} val={:.4} dec={:.4} rb={:.4} cons={:.4} grow={:.4}",
                step + 1,
                cfg.steps,
                agg.total,
                agg.l_fit,
                agg.p_nt1,
                agg.l_anti,
                agg.l_sep,
                agg.l_val,
                agg.l_dec,
                agg.l_rb_fit,
                agg.l_cons,
                agg.l_grow,
            );
        }
    }

    inf.tau_g = last_tau_g.clamp(0.05, 1.0);
    inf.tau_s = last_tau_s.clamp(0.05, 1.0);
    let mf = ModelFile {
        dtype_code: cfg.dtype_code,
        inf,
        ram,
        theta,
    };
    if let Err(msg) = mf.save(&cfg.out) {
        eprintln!("erreur sauvegarde {}: {msg}", cfg.out);
        return ExitCode::from(6);
    }
    println!(
        "modèle sauvegardé: {} (N_Theta={}, sha256 vérifiable)",
        cfg.out,
        mf.theta.data.len()
    );
    ExitCode::SUCCESS
}