#![forbid(unsafe_code)]
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use phisharp::config::{Arch, Config, Hyper, RamLayout};
use phisharp::generator::{self, Curriculum};
use phisharp::loss::TrainConfig;
use phisharp::optim::{self, AdamW};
use phisharp::phis;
use phisharp::ram;
use phisharp::rng::Rng;
use phisharp::theta::Weights;
use phisharp::trainer;
use phisharp::diagnostic;

struct Args {
    out: PathBuf,
    steps: usize,
    batch: usize,
    seed: u64,
    eval_every: usize,
    tiny: bool,
    overfit: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut out = PathBuf::from("out/sharp.phis");
    let mut steps = 100usize;
    let mut batch = 8usize;
    let mut seed = 42u64;
    let mut eval_every = 20usize;
    let mut tiny = false;
    let mut overfit = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("argument manquant après --out")?),
            "--steps" => {
                steps = args.next().ok_or("argument manquant")?.parse().map_err(|_| "steps invalide")?;
            }
            "--batch" => {
                batch = args.next().ok_or("argument manquant")?.parse().map_err(|_| "batch invalide")?;
            }
            "--seed" => {
                seed = args.next().ok_or("argument manquant")?.parse().map_err(|_| "seed invalide")?;
            }
            "--eval-every" => {
                eval_every = args.next().ok_or("argument manquant")?.parse().map_err(|_| "eval-every invalide")?;
            }
            "--tiny" => tiny = true,
            "--overfit" => overfit = true,
            other => return Err(format!("option inconnue : {other}")),
        }
    }
    if batch < 2 {
        return Err("batch >= 2 requis".into());
    }
    Ok(Args { out, steps, batch, seed, eval_every, tiny, overfit })
}

fn tiny_arch() -> Arch {
    Arch {
        d: 8, d_h: 16, n_heads: 2, d_abs: 8, d_r: 4, d_v: 8, d_les: 8, d_pos: 4,
        d_rb: 4, k_f: 2, k_h: 2, n_enc: 1, n_ref: 1, m_lag: 4, b_pos: 4, s_pos: 4,
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let arch = if args.tiny { tiny_arch() } else { Arch::REFERENCE };
    let mut hp = Hyper::REFERENCE;
    let mut tc = TrainConfig::REFERENCE;
    tc.apply_to(&mut hp);
    tc.lambda_grow = 0.0; // à réactiver avec une cible non auto-réalisatrice
    let mut cfg = Config { arch, hp, ram: RamLayout::REFERENCE };
    cfg.validate()?;
    let ram_limit = ram::detect_limit()?;
    let mut rng = Rng::new(args.seed);
    let mut weights = Weights::init(arch, &mut rng);
    let mut opt = AdamW::new(&weights);
    let mut stdout = io::stdout().lock();

    if args.overfit { tc.lr_max = 1e-3; }

    for step in 0..args.steps {
        let (cur, phase, eps_gr) = Curriculum::for_step(step, args.steps);
        tc.eps_gr = eps_gr;
        optim::anneal(step, args.steps, &mut cfg.hp, &mut tc);
        let lr = optim::cosine_lr(step, args.steps, &tc);
        let cur = if args.tiny {
            Curriculum { len_max: cur.len_max.min(20), p_max: cur.p_max.min(4), ..cur }
        } else {
            cur
        };
        let batch: Vec<Vec<u8>> = if args.overfit {
            diagnostic::MOTIFS.iter().map(|m| diagnostic::sequence(m)).collect()
        } else {
            generator::sample_batch(args.batch, cur, &mut rng)
        };
        match trainer::train_step(&mut weights, &mut opt, &cfg, &tc, &batch, lr, ram_limit, &mut rng) {
            Ok(m) => {
                if step == 0 || (step + 1) % args.eval_every.max(1) == 0 || step + 1 == args.steps {
                    let ev = trainer::quick_eval(&weights, &cfg, ram_limit, args.seed ^ (step as u64 + 1));
                    writeln!(
                        stdout,
                        "step={}/{} phase={phase} lr={lr:.2e} loss={:.4} fit={:.4} anti={:.4} val={:.4} dec={:.4} rb={} rec={} gnorm={:.3} str_exact={:.2} noise_rej={:.2} ood_sa_gap={:.2}",
                        step + 1,
                        args.steps,
                        m.loss.total,
                        m.loss.fit,
                        m.loss.anti,
                        m.loss.val,
                        m.loss.dec,
                        m.rollbacks,
                        m.recovered,
                        m.grad_norm,
                        ev.struct_exact,
                        ev.noise_reject,
                        ev.ood_sa_gap,
                    )
                    .map_err(|e| e.to_string())?;

                    for motif in diagnostic::MOTIFS {
                        let d = diagnostic::run(&weights, &cfg, &diagnostic::sequence(motif), ram_limit);
                        writeln!(stdout, "  {:<6} err={:.2} base={:.2} used={} ell={} rho={} cap={:?} syms={} adm={} v={:.2} exact={}",
                            String::from_utf8_lossy(motif), d.err, d.base, d.used, d.ell, d.rho, d.cap, d.syms,
                            u8::from(d.admissible), d.value, u8::from(d.exact)).map_err(|e| e.to_string())?;
                    }
                    phis::save(&args.out, &cfg, &weights)?;
                }
            }
            Err(why) => {
                writeln!(io::stderr(), "step {} ignoré : {why}", step + 1).ok();     
            }
        }
    }

    phis::save(&args.out, &cfg, &weights)?;
    writeln!(
        stdout,
        "sauvegardé : {} ({} paramètres)",
        args.out.display(),
        weights.count()
    )
    .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            let _ = writeln!(io::stderr(), "{msg}");
            ExitCode::FAILURE
        }
    }
}