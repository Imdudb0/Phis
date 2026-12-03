use crate::iit::{
    evaluate_graph, evaluate_graph_with_danskin_grad, make_bloc_baseline, make_pavage_baseline,
    EvalReport,
};
use crate::ptgrs::{generate_ptgrs_episode, Episode, PtgrsConfig, Rng};
use crate::researcher::{
    rollout, step_backward, ResearcherParams, NUM_PARAMS,
};

// ============================================================================
// Configuration d'entraînement Danskin + BPTT avec checkpoints de trajectoire
// ============================================================================

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub val_size: usize,
    pub steps: usize,
    pub checkpoints: Vec<usize>,
    pub ckpt_weights: Vec<f64>,
    /// Bonus de frontière monotone couplée (baisse record de R_rel ET hausse record de phi_sharp).
    pub frontier_bonus: f64,
    pub lr: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub param_clip: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 36,
            batch_size: 4,
            val_size: 12,
            steps: 12,
            checkpoints: vec![4, 8, 12],
            ckpt_weights: vec![0.15, 0.30, 0.55],
            frontier_bonus: 0.15,
            lr: 0.04,
            weight_decay: 1e-4,
            max_grad_norm: 4.0,
            param_clip: 4.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrajectoryEval {
    pub ckpt_reports: Vec<(usize, EvalReport)>,
    pub weighted_j: f64,
    pub final_report: EvalReport,
    pub frontier_hits: usize,
    pub grad_w: [f64; NUM_PARAMS],
}

// ============================================================================
// Passe avant + BPTT complet sur un épisode (Danskin aux checkpoints t_k)
// ============================================================================

pub fn episode_bptt(
    params: &ResearcherParams,
    ep: &Episode,
    cfg: &TrainConfig,
) -> TrajectoryEval {
    assert_eq!(cfg.checkpoints.len(), cfg.ckpt_weights.len());
    let (states, caches) = rollout(params, ep, cfg.steps);
    let m = states[0].graph.nodes.len();

    // 1) Évaluation Danskin aux checkpoints t_k + détection de frontière monotone couplée
    //    (anti-sandbagging et anti-oscillation : poids toujours > 0, crédité uniquement
    //    si le nouveau record de R_rel baisse ET le nouveau record de phi_sharp monte).
    let mut best_r = 1.0f64;
    let mut best_phi = 0.0f64;
    let mut frontier_hits = 0usize;
    let mut weighted_j = 0.0;
    let mut ckpt_reports: Vec<(usize, EvalReport)> = Vec::with_capacity(cfg.checkpoints.len());

    // Gradients injectés à chaque pas t in 0..=steps
    let mut inject_dk: Vec<Option<Vec<Vec<f64>>>> = vec![None; cfg.steps + 1];
    let mut inject_db: Vec<Option<Vec<f64>>> = vec![None; cfg.steps + 1];

    for (&t_k, &omega_k) in cfg.checkpoints.iter().zip(cfg.ckpt_weights.iter()) {
        assert!(t_k <= cfg.steps);
        let (rep, dgrad) = evaluate_graph_with_danskin_grad(&states[t_k].graph, ep);

        let improved_both = (rep.r_rel < best_r - 1e-4) && (rep.phi_sharp > best_phi + 1e-4);
        let eff_w = if improved_both {
            best_r = rep.r_rel;
            best_phi = rep.phi_sharp;
            frontier_hits += 1;
            omega_k + cfg.frontier_bonus
        } else {
            best_r = best_r.min(rep.r_rel);
            best_phi = best_phi.max(rep.phi_sharp);
            omega_k
        };

        weighted_j += eff_w * rep.j_v2;

        let mut dk_scaled = vec![vec![0.0; m]; m];
        let mut db_scaled = vec![0.0; m];
        for i in 0..m {
            db_scaled[i] = eff_w * dgrad.d_b[i];
            for j in 0..m {
                dk_scaled[i][j] = eff_w * dgrad.d_k[i][j];
            }
        }
        inject_dk[t_k] = Some(dk_scaled);
        inject_db[t_k] = Some(db_scaled);
        ckpt_reports.push((t_k, rep));
    }

    // 2) Rétropropagation dans le temps (BPTT) de t = steps - 1 jusqu'à 0
    let mut d_k = vec![vec![0.0; m]; m];
    let mut d_b = vec![0.0; m];
    let mut d_u = vec![vec![0.0; m]; m];
    let mut grad_w = [0.0; NUM_PARAMS];

    for t in (0..cfg.steps).rev() {
        let next_t = t + 1;
        if let Some(ref idk) = inject_dk[next_t] {
            for i in 0..m {
                for j in 0..m {
                    d_k[i][j] += idk[i][j];
                }
            }
        }
        if let Some(ref idb) = inject_db[next_t] {
            for i in 0..m {
                d_b[i] += idb[i];
            }
        }

        let (dk_prev, db_prev, du_prev, dw_t) =
            step_backward(params, &caches[t], &d_k, &d_b, &d_u);
        d_k = dk_prev;
        d_b = db_prev;
        d_u = du_prev;
        for p in 0..NUM_PARAMS {
            grad_w[p] += dw_t[p];
        }
    }

    let final_report = ckpt_reports.last().unwrap().1.clone();
    TrajectoryEval {
        ckpt_reports,
        weighted_j,
        final_report,
        frontier_hits,
        grad_w,
    }
}

// ============================================================================
// Optimiseur Adam (montée de gradient sur J_v2 avec clipping global)
// ============================================================================

pub struct Adam {
    m: [f64; NUM_PARAMS],
    v: [f64; NUM_PARAMS],
    t: usize,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl Adam {
    pub fn new() -> Self {
        Self {
            m: [0.0; NUM_PARAMS],
            v: [0.0; NUM_PARAMS],
            t: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    /// Pas d'ascension de gradient sur `params` (maximise l'objectif J_v2).
    pub fn step_ascent(&mut self, params: &mut ResearcherParams, grad: &[f64; NUM_PARAMS], cfg: &TrainConfig) {
        self.t += 1;
        let norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        let clip_scale = if norm > cfg.max_grad_norm {
            cfg.max_grad_norm / norm
        } else {
            1.0
        };

        let b1_corr = 1.0 - self.beta1.powi(self.t as i32);
        let b2_corr = 1.0 - self.beta2.powi(self.t as i32);

        for i in 0..NUM_PARAMS {
            let g = grad[i] * clip_scale - cfg.weight_decay * params.w[i];
            if !g.is_finite() {
                continue;
            }
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            params.w[i] = (params.w[i] + cfg.lr * m_hat / (v_hat.sqrt() + self.eps))
                .clamp(-cfg.param_clip, cfg.param_clip);
        }
    }
}

// ============================================================================
// Évaluation sur ensemble d'épisodes et boucle d'entraînement PTGRS aveugle
// ============================================================================

#[derive(Clone, Debug)]
pub struct SuiteMetrics {
    pub mean_j: f64,
    pub mean_phi_sharp: f64,
    pub mean_r_rel: f64,
    pub mean_veracity: f64,
    pub mean_pavage_j: f64,
    pub mean_bloc_j: f64,
    pub beat_both_count: usize,
    pub total: usize,
}

pub fn eval_suite(params: &ResearcherParams, episodes: &[Episode], steps: usize) -> SuiteMetrics {
    let mut sum_j = 0.0;
    let mut sum_phi = 0.0;
    let mut sum_r = 0.0;
    let mut sum_v = 0.0;
    let mut sum_pv = 0.0;
    let mut sum_bl = 0.0;
    let mut beat_both = 0usize;

    for ep in episodes {
        let (states, _) = rollout(params, ep, steps);
        let final_g = &states[steps].graph;
        let rep = evaluate_graph(final_g, ep);
        let rep_pv = evaluate_graph(&make_pavage_baseline(final_g), ep);
        let rep_bl = evaluate_graph(&make_bloc_baseline(final_g), ep);

        sum_j += rep.j_v2;
        sum_phi += rep.phi_sharp;
        sum_r += rep.r_rel;
        sum_v += rep.veracity;
        sum_pv += rep_pv.j_v2;
        sum_bl += rep_bl.j_v2;

        if rep.j_v2 > rep_pv.j_v2 && rep.j_v2 > rep_bl.j_v2 {
            beat_both += 1;
        }
    }

    let n = episodes.len().max(1) as f64;
    SuiteMetrics {
        mean_j: sum_j / n,
        mean_phi_sharp: sum_phi / n,
        mean_r_rel: sum_r / n,
        mean_veracity: sum_v / n,
        mean_pavage_j: sum_pv / n,
        mean_bloc_j: sum_bl / n,
        beat_both_count: beat_both,
        total: episodes.len(),
    }
}

pub struct TrainOutcome {
    pub best_params: ResearcherParams,
    pub init_val: SuiteMetrics,
    pub best_val: SuiteMetrics,
}

/// Entraîne F_Theta UNIQUEMENT sur des épisodes PTGRS aveugles générés à la volée,
/// en sélectionnant le meilleur Theta sur un jeu de validation PTGRS aveugle séparé.
pub fn train_on_blind_ptgrs(
    ptgrs_cfg: &PtgrsConfig,
    train_cfg: &TrainConfig,
    seed: u64,
    verbose: bool,
) -> TrainOutcome {
    let mut rng = Rng::new(seed);
    let mut params = ResearcherParams::init_weak(&mut rng);
    let mut adam = Adam::new();

    // Jeu de validation PTGRS aveugle (graine dédiée, jamais vu en descente)
    let mut val_rng = Rng::new(seed ^ 0xA5A5_5A5A_1234_5678);
    let val_episodes: Vec<Episode> = (0..train_cfg.val_size)
        .map(|i| generate_ptgrs_episode(ptgrs_cfg, &mut val_rng, i))
        .collect();

    let init_val = eval_suite(&params, &val_episodes, train_cfg.steps);
    let mut best_params = params.clone();
    let mut best_val = init_val.clone();

    if verbose {
        println!("========================================================================================================");
        println!(
            "ENTRAINEMENT F_Theta (26 params) — PTGRS UNIVERSEL AVEUGLE ({} epochs x {} episodes, T={})",
            train_cfg.epochs, train_cfg.batch_size, train_cfg.steps
        );
        println!("========================================================================================================");
        println!(
            "Init Val PTGRS ({} eps) : J = {:+.4} | phi_shp = {:.4} | R_rel = {:.3} | V = {:.3} | vs pavage ({:+.3}) & bloc ({:+.3}) : {}/{}",
            init_val.total,
            init_val.mean_j,
            init_val.mean_phi_sharp,
            init_val.mean_r_rel,
            init_val.mean_veracity,
            init_val.mean_pavage_j,
            init_val.mean_bloc_j,
            init_val.beat_both_count,
            init_val.total
        );
        println!(
            "\n{:<6} | {:>8} | {:>8} | {:>7} | {:>7} | {:>6} | {:>8} | {:>8} | {:>7}",
            "Epoch", "Train_J", "W_TrajJ", "phi_shp", "R_rel", "|grad|", "Val_J", "Val_V", "WinB/P"
        );
        println!(
            "{:-<6}-+-{:-<8}-+-{:-<8}-+-{:-<7}-+-{:-<7}-+-{:-<6}-+-{:-<8}-+-{:-<8}-+-{:-<7}",
            "", "", "", "", "", "", "", "", ""
        );
    }

    let mut ep_counter = 0usize;
    for epoch in 1..=train_cfg.epochs {
        let mut batch_grad = [0.0; NUM_PARAMS];
        let mut b_j = 0.0;
        let mut b_wj = 0.0;
        let mut b_phi = 0.0;
        let mut b_r = 0.0;

        for _ in 0..train_cfg.batch_size {
            let ep = generate_ptgrs_episode(ptgrs_cfg, &mut rng, ep_counter);
            ep_counter += 1;
            let tr = episode_bptt(&params, &ep, train_cfg);
            b_j += tr.final_report.j_v2;
            b_wj += tr.weighted_j;
            b_phi += tr.final_report.phi_sharp;
            b_r += tr.final_report.r_rel;
            for p in 0..NUM_PARAMS {
                batch_grad[p] += tr.grad_w[p];
            }
        }

        let inv_b = 1.0 / (train_cfg.batch_size as f64);
        for g in &mut batch_grad {
            *g *= inv_b;
        }
        let g_norm: f64 = batch_grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        let progress = (epoch - 1) as f64 / (train_cfg.epochs.max(1) as f64);
        let lr_now = train_cfg.lr * (0.15 + 0.85 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()));
        let mut step_cfg = train_cfg.clone();
        step_cfg.lr = lr_now;
        adam.step_ascent(&mut params, &batch_grad, &step_cfg);

        // Évaluation validation périodique + sélection du meilleur checkpoint
        let eval_now = epoch == 1 || epoch % 6 == 0 || epoch == train_cfg.epochs;
        if eval_now {
            let cur_val = eval_suite(&params, &val_episodes, train_cfg.steps);
            if cur_val.mean_j > best_val.mean_j {
                best_val = cur_val.clone();
                best_params = params.clone();
            }
            if verbose {
                println!(
                    "{:<6} | {:>+8.4} | {:>+8.4} | {:>7.4} | {:>7.3} | {:>6.3} | {:>+8.4} | {:>8.3} | {:>2}/{:<2}",
                    epoch,
                    b_j * inv_b,
                    b_wj * inv_b,
                    b_phi * inv_b,
                    b_r * inv_b,
                    g_norm,
                    cur_val.mean_j,
                    cur_val.mean_veracity,
                    cur_val.beat_both_count,
                    cur_val.total
                );
            }
        }
    }

    TrainOutcome {
        best_params,
        init_val,
        best_val,
    }
}