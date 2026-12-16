use phisharp::generator::sample_episode;
use phisharp::math::{AdamState, Rng};
use phisharp::model::save_model;
use phisharp::mold::{train_episode_step, PhisharpGrads, PhisharpParams};
use phisharp::relation::encode_perception;
use phisharp::{DEFAULT_L_CAP, DEFAULT_W_CAP};
use std::env;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

struct TrainConfig {
    out_path: PathBuf,
    steps: usize,
    batch_size: usize,
    threads: usize,
    seed: u64,
    lr: f32,
}

fn parse_args() -> TrainConfig {
    let mut cfg = TrainConfig {
        out_path: PathBuf::from("out/sharp.phis"),
        steps: 3000,
        batch_size: 16,
        threads: thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4),
        seed: 2026_1216,
        lr: 2.5e-3,
    };

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                cfg.out_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                cfg.steps = args[i + 1].parse().unwrap_or(cfg.steps);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                cfg.batch_size = args[i + 1].parse().unwrap_or(cfg.batch_size);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                let t = args[i + 1].parse().unwrap_or(0);
                if t > 0 {
                    cfg.threads = t;
                }
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                cfg.seed = args[i + 1].parse().unwrap_or(cfg.seed);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                cfg.lr = args[i + 1].parse().unwrap_or(cfg.lr);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    cfg
}

fn main() {
    let cfg = parse_args();
    let mut params = PhisharpParams::new(DEFAULT_L_CAP, DEFAULT_W_CAP, cfg.seed);
    let total_params = params.param_count();
    let mut adam = AdamState::new(total_params);

    println!(
        "Phisharp Trainer | params={} | L_cap={} W_cap={} | steps={} batch={} threads={}",
        total_params, params.l_cap, params.w_cap, cfg.steps, cfg.batch_size, cfg.threads
    );

    let start = Instant::now();
    let mut master_grads = params.zeros_grad();
    let mut flat_grads = Vec::with_capacity(total_params);
    let mut ema_loss = 0.0f32;
    let mut ema_recon = 0.0f32;

    let threads = cfg.threads.max(1).min(cfg.batch_size.max(1));

    for step in 0..cfg.steps {
        let progress = (step as f32) / (cfg.steps.max(1) as f32);
        let cur_max_len = if progress < 0.25 {
            16
        } else if progress < 0.60 {
            32
        } else {
            params.l_cap
        };

        // Warmup + Cosine decay
        let warmup = (cfg.steps / 15).max(20) as f32;
        let lr = if (step as f32) < warmup {
            cfg.lr * ((step + 1) as f32 / warmup)
        } else {
            let decay_p = ((step as f32) - warmup) / ((cfg.steps as f32) - warmup).max(1.0);
            let cos = 0.5 * (1.0 + (std::f32::consts::PI * decay_p).cos());
            cfg.lr * (0.08 + 0.92 * cos)
        };

        master_grads.zero();
        let params_ref = &params;

        let mut step_total = 0.0f32;
        let mut step_recon = 0.0f32;
        let mut step_orig = 0.0f32;
        let mut step_par = 0.0f32;

        let per_worker = cfg.batch_size / threads;
        let rem = cfg.batch_size % threads;

        let results: Vec<(PhisharpGrads, f32, f32, f32, f32)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let count = per_worker + usize::from(tid < rem);
                let worker_seed = cfg
                    .seed
                    .wrapping_add((step as u64).wrapping_mul(1009))
                    .wrapping_add((tid as u64).wrapping_mul(9176));
                handles.push(s.spawn(move || {
                    let mut rng = Rng::from_seed(worker_seed);
                    let mut local_grads = params_ref.zeros_grad();
                    let mut l_tot = 0.0f32;
                    let mut l_rec = 0.0f32;
                    let mut l_org = 0.0f32;
                    let mut l_par = 0.0f32;

                    for _ in 0..count {
                        let ep = sample_episode(&mut rng, cur_max_len, params_ref.w_cap);
                        let frame =
                            encode_perception(&ep.bytes, params_ref.l_cap, params_ref.w_cap);
                        let n = frame.len;
                        if n == 0 {
                            continue;
                        }
                        let losses = train_episode_step(
                            params_ref,
                            &frame,
                            &ep.g_true[..n],
                            &ep.parent_true[..n],
                            ep.mode_hist_true,
                            &mut local_grads,
                        );
                        l_tot += losses.total;
                        l_rec += losses.recon_ce;
                        l_org += losses.origin_bce;
                        l_par += losses.parent_ce;
                    }
                    (local_grads, l_tot, l_rec, l_org, l_par)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("worker join"))
                .collect()
        });

        for (lg, lt, lr_v, lo, lp) in results {
            master_grads.add_assign(&lg);
            step_total += lt;
            step_recon += lr_v;
            step_orig += lo;
            step_par += lp;
        }

        let inv_b = 1.0 / (cfg.batch_size as f32);
        master_grads.collect_flat(&mut flat_grads);
        for g in &mut flat_grads {
            *g *= inv_b;
        }

        let mut ptrs = Vec::with_capacity(total_params);
        params.collect_mut_ptrs(&mut ptrs);
        adam.step_update(&mut ptrs, &flat_grads, lr, 1e-4, 2.0);

        let avg_tot = step_total * inv_b;
        let avg_rec = step_recon * inv_b;
        if step == 0 {
            ema_loss = avg_tot;
            ema_recon = avg_rec;
        } else {
            ema_loss = 0.95 * ema_loss + 0.05 * avg_tot;
            ema_recon = 0.95 * ema_recon + 0.05 * avg_rec;
        }

        if (step + 1) % 100 == 0 || step + 1 == cfg.steps {
            println!(
                "step {:>5}/{} | max_len={:>2} | lr={:.5} | loss={:.4} (recon={:.4} orig={:.4} par={:.4}) | {:.1}s",
                step + 1,
                cfg.steps,
                cur_max_len,
                lr,
                ema_loss,
                ema_recon,
                step_orig * inv_b,
                step_par * inv_b,
                start.elapsed().as_secs_f32()
            );
        }
    }

    if let Err(e) = save_model(&params, &cfg.out_path) {
        eprintln!("Erreur sauvegarde modèle {:?}: {}", cfg.out_path, e);
        std::process::exit(1);
    }
    println!("Modèle sauvegardé -> {:?}", cfg.out_path);
}