//! Entrainement exact du modele Phisharp (Lot 6) :
//! - Adam pur (Kingma & Ba 2015), strictement SANS weight decay ni penalite MDL ;
//! - estimateurs discrets REINFORCE (baseline nulle ou EMA), LOO (RLOO sans biais)
//!   et Gumbel-Softmax straight-through ;
//! - moule lisse D^h_tau (D23.1), certificat L23.2 / P23.3 / C23.4,
//!   controle de capacite A21.0 / P21.4 et coherence reflexive C10.6(iii) ;
//! - aucune mise a jour silencieuse : NaN/Inf rejetes, clipping explicitement trace.

use std::collections::HashSet;
use std::time::Instant;

use crate::autodiff::{
    block_grad_stats, gumbel_st_step, obs_lat_backward, obs_lat_forward,
    policy_logprob_logit_grads, reflexive_coherence_step, sample_policy_and_eval,
    soft_mold_backward, soft_mold_forward, trunk_backward, trunk_forward_cached,
    BlockGradStats,
};
use crate::canonical::CanonicalScratch;
use crate::config::{ModelConfig, PhisError, Span, ThetaLayout};
use crate::distributions::{k_total_u128, t22_3_optimum, LeafDistribution, LeafSampler, Rng};
use crate::network::{build_cause_leaf, hardmax, Role};

/// Longueur exacte du vecteur theta deduite des champs de `ThetaLayout`.
pub fn theta_len_from_layout(layout: &ThetaLayout) -> usize {
    let mut m = 0usize;
    m = max_span_end(m, layout.w_c);
    m = max_span_end(m, layout.rho_eff);
    m = max_span_end(m, layout.rho_cau);
    if let Some(s) = layout.w_phi {
        m = max_span_end(m, s);
    }
    for l in &layout.layers {
        m = max_span_end(m, l.w_q);
        m = max_span_end(m, l.w_k);
        m = max_span_end(m, l.w_v);
        m = max_idx_end(m, l.beta_0);
        m = max_idx_end(m, l.beta_1);
        m = max_span_end(m, l.gamma);
        m = max_span_end(m, l.w_1);
        m = max_span_end(m, l.c_1);
        m = max_span_end(m, l.w_2);
        m = max_span_end(m, l.c_2);
        if let Some(s) = l.ln_gamma {
            m = max_span_end(m, s);
        }
        if let Some(s) = l.ln_beta {
            m = max_span_end(m, s);
        }
    }
    m = max_span_end(m, layout.e_h);
    m = max_span_end(m, layout.w_psi_q);
    m = max_span_end(m, layout.w_psi_k);
    m = max_idx_end(m, layout.beta_psi_0);
    if let Some(i) = layout.beta_psi_1 {
        m = max_idx_end(m, i);
    }
    m = max_span_end(m, layout.w_n);
    m = max_span_end(m, layout.w_z);
    m = max_span_end(m, layout.w_t);
    m = max_span_end(m, layout.w_d_q);
    m = max_span_end(m, layout.w_d_k);
    if let Some(i) = layout.gamma_phase {
        m = max_idx_end(m, i);
    }
    m
}

#[inline]
fn max_span_end(cur: usize, s: Span) -> usize {
    cur.max(s.end())
}

#[inline]
fn max_idx_end(cur: usize, i: usize) -> usize {
    cur.max(i.saturating_add(1))
}

/// Nombre de tetes deduit du span `e_h` et de la dimension `cfg.d`.
pub fn num_heads_from_layout(cfg: &ModelConfig, layout: &ThetaLayout) -> Result<usize, PhisError> {
    if cfg.d == 0 {
        return Err(PhisError::InvalidDimension("cfg.d doit etre > 0"));
    }
    let len = layout
        .e_h
        .end()
        .checked_sub(layout.e_h.offset)
        .ok_or(PhisError::InvalidConfig("span e_h inverse"))?;
    if len == 0 || len % cfg.d != 0 {
        return Err(PhisError::InvalidConfig("taille de e_h non multiple de d"));
    }
    Ok(len / cfg.d)
}

/// Initialisation deterministe Xavier/He coherente avec `ThetaLayout`.
/// Les biais `c_1`, `c_2`, `ln_beta` valent 0 ; `ln_gamma` vaut 1.
pub fn init_theta(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    seed: u64,
) -> Result<Vec<f64>, PhisError> {
    let n_params = theta_len_from_layout(layout);
    let _ = num_heads_from_layout(cfg, layout)?;
    let d = cfg.d;
    let d_ff = cfg.d_ff;
    let d_phi = cfg.d_phi;
    if d == 0 || d_ff == 0 || d_phi == 0 {
        return Err(PhisError::InvalidDimension("d, d_ff et d_phi doivent etre > 0"));
    }

    let mut rng = Rng::new(seed);
    let mut theta = vec![0.0_f64; n_params];

    let fill_uniform = |buf: &mut [f64], s: Span, scale: f64, r: &mut Rng| {
        for v in &mut buf[s.offset..s.end()] {
            *v = r.next_f64_signed(scale);
        }
    };

    fill_uniform(&mut theta, layout.w_c, 1.0 / (d as f64).sqrt(), &mut rng);
    fill_uniform(&mut theta, layout.rho_eff, 0.1 / (d as f64).sqrt(), &mut rng);
    fill_uniform(&mut theta, layout.rho_cau, 0.1 / (d as f64).sqrt(), &mut rng);
    if let Some(s) = layout.w_phi {
        fill_uniform(&mut theta, s, 1.0 / ((d_phi + d) as f64).sqrt(), &mut rng);
    }

    let xavier_dd = (3.0_f64 / (d as f64)).sqrt();
    let he_in = (6.0_f64 / (d as f64)).sqrt();
    let xavier_ff_out = (6.0_f64 / ((d_ff + d) as f64)).sqrt();

    for l in &layout.layers {
        fill_uniform(&mut theta, l.w_q, xavier_dd, &mut rng);
        fill_uniform(&mut theta, l.w_k, xavier_dd, &mut rng);
        fill_uniform(&mut theta, l.w_v, xavier_dd, &mut rng);
        theta[l.beta_0] = 0.0;
        theta[l.beta_1] = 0.5;
        let g_len = (l.gamma.end() - l.gamma.offset).max(1);
        fill_uniform(&mut theta, l.gamma, 0.1 / (g_len as f64).sqrt(), &mut rng);
        fill_uniform(&mut theta, l.w_1, he_in, &mut rng);
        // c_1 = 0.0
        fill_uniform(&mut theta, l.w_2, xavier_ff_out, &mut rng);
        // c_2 = 0.0
        if let Some(s) = l.ln_gamma {
            for v in &mut theta[s.offset..s.end()] {
                *v = 1.0;
            }
        }
        // ln_beta = 0.0
    }

    fill_uniform(&mut theta, layout.e_h, 0.2 / (d as f64).sqrt(), &mut rng);
    fill_uniform(&mut theta, layout.w_psi_q, xavier_dd, &mut rng);
    fill_uniform(&mut theta, layout.w_psi_k, xavier_dd, &mut rng);
    if let Some(b1) = layout.beta_psi_1 {
        theta[layout.beta_psi_0] = 0.0;
        theta[b1] = 1.0;
    } else {
        // Dans `obs_lat_forward`, si `beta_psi_1` est absent, le biais vaut `rpq * beta_psi_0`.
        theta[layout.beta_psi_0] = 1.0;
    }

    let w_n_scale = (6.0_f64 / ((d + cfg.n_bar + 1) as f64)).sqrt();
    fill_uniform(&mut theta, layout.w_n, w_n_scale, &mut rng);
    let w_z_scale = (6.0_f64 / ((d + cfg.lambda_bar) as f64)).sqrt();
    fill_uniform(&mut theta, layout.w_z, w_z_scale, &mut rng);

    fill_uniform(
        &mut theta,
        layout.w_t,
        (6.0_f64 / ((d_phi + d) as f64)).sqrt(),
        &mut rng,
    );
    fill_uniform(&mut theta, layout.w_d_q, xavier_dd, &mut rng);
    fill_uniform(&mut theta, layout.w_d_k, xavier_dd, &mut rng);
    if let Some(gp) = layout.gamma_phase {
        theta[gp] = 0.5;
    }

    ensure_all_finite(&theta, "init_theta")?;
    Ok(theta)
}

/// Construit la matrice d'equivalence R(E) in {0, 1}^{n x n} en u8 et en f64.
pub fn build_equiv_relation(bytes: &[u8]) -> Result<(Vec<u8>, Vec<f64>), PhisError> {
    if bytes.is_empty() {
        return Err(PhisError::EmptyPerception);
    }
    let n = bytes.len();
    let mut r_u8 = vec![0u8; n * n];
    let mut r_f64 = vec![0.0_f64; n * n];
    for i in 0..n {
        let bi = bytes[i];
        for j in 0..n {
            if bi == bytes[j] {
                r_u8[i * n + j] = 1;
                r_f64[i * n + j] = 1.0;
            }
        }
    }
    Ok((r_u8, r_f64))
}

/// Coordonnees d'une feuille effet de longueur n : `(i, 1)` pour `i = 1..=n`.
/// Aligne l'indice de phase `(coords[p].0 - 1) % n_active` utilise dans `soft_mold_forward`.
pub fn build_eff_coords(n: usize) -> Vec<(usize, usize)> {
    (1..=n).map(|i| (i, 1)).collect()
}

/// Signal de recompense pour REINFORCE / LOO (strictement sans penalite MDL).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RewardMode {
    /// Recompense binaire exacte v_h^{tot} in {0, 1}.
    BinaryExact,
    /// v_h^{tot} - soft_weight * D^h_tau (toujours sans penalite de longueur).
    ExactMinusSoftDefect { soft_weight: f64 },
}

/// Estimateur de gradient discret utilise pendant l'entrainement et E2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EstimatorKind {
    Reinforce {
        k_samples: usize,
        use_ema_baseline: bool,
        ema_decay: f64,
        tau_pol: f64,
        reward_mode: RewardMode,
    },
    Loo {
        k_samples: usize,
        tau_pol: f64,
        reward_mode: RewardMode,
    },
    GumbelSt {
        tau_gumbel: f64,
    },
}

impl EstimatorKind {
    pub fn name(&self) -> &'static str {
        match self {
            EstimatorKind::Reinforce {
                use_ema_baseline: false,
                ..
            } => "reinforce_no_baseline",
            EstimatorKind::Reinforce {
                use_ema_baseline: true,
                ..
            } => "reinforce_ema",
            EstimatorKind::Loo { .. } => "loo",
            EstimatorKind::GumbelSt { .. } => "gumbel_st",
        }
    }
}

/// Politique de selection des tetes a chaque pas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadSchedule {
    Single(usize),
    AllHeads,
    RoundRobin,
}

/// Profil de recuit exponentiel de temperature : tau(t) = max(tau_end, tau_start * (tau_end / tau_start)^(t / T)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempSchedule {
    pub start: f64,
    pub end: f64,
}

impl TempSchedule {
    pub fn constant(tau: f64) -> Self {
        Self { start: tau, end: tau }
    }

    pub fn validate(&self, label: &'static str) -> Result<(), PhisError> {
        if !self.start.is_finite() || self.start <= 0.0 || !self.end.is_finite() || self.end <= 0.0
        {
            return Err(PhisError::InvalidConfig(label));
        }
        Ok(())
    }

    pub fn at(&self, step: usize, total_steps: usize) -> f64 {
        if total_steps <= 1 || (self.start - self.end).abs() == 0.0 {
            return self.start;
        }
        let frac = ((step as f64) / ((total_steps - 1) as f64)).clamp(0.0, 1.0);
        let ratio = self.end / self.start;
        (self.start * ratio.powf(frac)).max(self.end.min(self.start))
    }
}

/// Hyperparametres Adam pur (strictement sans weight decay ni MDL).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    /// Clipping de norme L2 globale (si `Some`, journalise explicitement a chaque pas).
    pub max_grad_norm: Option<f64>,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            lr: 3e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            max_grad_norm: Some(5.0),
        }
    }
}

impl AdamConfig {
    pub fn validate(&self) -> Result<(), PhisError> {
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(PhisError::InvalidConfig("adam.lr doit etre > 0 fini"));
        }
        if !self.beta1.is_finite() || self.beta1 < 0.0 || self.beta1 >= 1.0 {
            return Err(PhisError::InvalidConfig("adam.beta1 doit etre dans [0, 1)"));
        }
        if !self.beta2.is_finite() || self.beta2 < 0.0 || self.beta2 >= 1.0 {
            return Err(PhisError::InvalidConfig("adam.beta2 doit etre dans [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(PhisError::InvalidConfig("adam.eps doit etre > 0 fini"));
        }
        if let Some(c) = self.max_grad_norm {
            if !c.is_finite() || c <= 0.0 {
                return Err(PhisError::InvalidConfig(
                    "adam.max_grad_norm doit etre > 0 fini",
                ));
            }
        }
        Ok(())
    }
}

/// Etat de l'optimiseur Adam pur (sans weight decay).
#[derive(Debug, Clone)]
pub struct AdamState {
    pub cfg: AdamConfig,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
    pub step: u64,
    pub beta1_pow: f64,
    pub beta2_pow: f64,
}

impl AdamState {
    pub fn new(n_params: usize, cfg: AdamConfig) -> Result<Self, PhisError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            m: vec![0.0_f64; n_params],
            v: vec![0.0_f64; n_params],
            step: 0,
            beta1_pow: 1.0,
            beta2_pow: 1.0,
        })
    }

    /// Applique exactement un pas Adam pur sur `theta`.
    /// Retourne `(raw_grad_norm, was_clipped)`.
    pub fn apply_step(&mut self, theta: &mut [f64], grad: &[f64]) -> Result<(f64, bool), PhisError> {
        if theta.len() != grad.len() || theta.len() != self.m.len() {
            return Err(PhisError::InvalidDimension(
                "dimensions incompatibles dans AdamState::apply_step",
            ));
        }
        ensure_all_finite(grad, "adam grad")?;
        ensure_all_finite(theta, "adam theta pre-step")?;

        let raw_norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if !raw_norm.is_finite() {
            return Err(PhisError::NumericalFault("norme L2 du gradient non finie"));
        }

        let (scale, clipped) = match self.cfg.max_grad_norm {
            Some(max_n) if raw_norm > max_n => (max_n / raw_norm, true),
            _ => (1.0, false),
        };

        self.step = self
            .step
            .checked_add(1)
            .ok_or(PhisError::Overflow("adam step"))?;
        self.beta1_pow *= self.cfg.beta1;
        self.beta2_pow *= self.cfg.beta2;
        let bc1 = 1.0 - self.beta1_pow;
        let bc2 = 1.0 - self.beta2_pow;
        if bc1 <= 0.0 || bc2 <= 0.0 {
            return Err(PhisError::NumericalFault("facteur de correction de biais Adam <= 0"));
        }

        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let one_m_b1 = 1.0 - b1;
        let one_m_b2 = 1.0 - b2;
        let lr = self.cfg.lr;
        let eps = self.cfg.eps;

        for i in 0..theta.len() {
            let g = grad[i] * scale;
            let mi = b1 * self.m[i] + one_m_b1 * g;
            let vi = b2 * self.v[i] + one_m_b2 * (g * g);
            self.m[i] = mi;
            self.v[i] = vi;
            let m_hat = mi / bc1;
            let v_hat = vi / bc2;
            theta[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }

        ensure_all_finite(theta, "adam theta post-step")?;
        Ok((raw_norm, clipped))
    }
}

/// Configuration complete de la boucle d'entrainement (strictement sans MDL).
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub n_train: usize,
    pub eval_every: usize,
    pub eval_samples: usize,
    pub leaf_dist: LeafDistribution,
    pub estimator: EstimatorKind,
    pub head_schedule: HeadSchedule,
    pub adam: AdamConfig,
    pub tau_mold: TempSchedule,
    /// Poids du gradient continu du moule lisse D^h_tau pour REINFORCE/LOO (0.0 pour score-function seul).
    pub mold_weight_discrete: f64,
    /// Poids de la coherence reflexive C10.6(iii) (0.0 pour desactiver).
    pub reflexive_weight: f64,
    pub seed: u64,
    pub eval_seed: u64,
}

impl TrainConfig {
    pub fn validate(&self, cfg: &ModelConfig, layout: &ThetaLayout) -> Result<(), PhisError> {
        self.adam.validate()?;
        self.tau_mold.validate("tau_mold invalide")?;
        if self.steps == 0 || self.batch_size == 0 || self.n_train == 0 {
            return Err(PhisError::InvalidConfig(
                "steps, batch_size et n_train doivent etre > 0",
            ));
        }
        if self.eval_every > 0 && self.eval_samples == 0 {
            return Err(PhisError::InvalidConfig(
                "eval_samples doit etre > 0 quand eval_every > 0",
            ));
        }
        if !self.mold_weight_discrete.is_finite() || self.mold_weight_discrete < 0.0 {
            return Err(PhisError::InvalidConfig("mold_weight_discrete invalide"));
        }
        if !self.reflexive_weight.is_finite() || self.reflexive_weight < 0.0 {
            return Err(PhisError::InvalidConfig("reflexive_weight invalide"));
        }
        let n_heads = num_heads_from_layout(cfg, layout)?;
        if let HeadSchedule::Single(h) = self.head_schedule {
            if h >= n_heads {
                return Err(PhisError::IndexOutOfBounds {
                    context: "HeadSchedule::Single",
                    index: h,
                    limit: n_heads,
                });
            }
        }
        match self.estimator {
            EstimatorKind::Reinforce {
                k_samples,
                ema_decay,
                tau_pol,
                reward_mode,
                ..
            } => {
                if k_samples == 0 {
                    return Err(PhisError::InvalidConfig("REINFORCE exige k_samples >= 1"));
                }
                if !ema_decay.is_finite() || ema_decay < 0.0 || ema_decay >= 1.0 {
                    return Err(PhisError::InvalidConfig("ema_decay doit etre dans [0, 1)"));
                }
                if !tau_pol.is_finite() || tau_pol <= 0.0 {
                    return Err(PhisError::InvalidConfig("tau_pol doit etre > 0 fini"));
                }
                validate_reward_mode(reward_mode)?;
            }
            EstimatorKind::Loo {
                k_samples,
                tau_pol,
                reward_mode,
            } => {
                if k_samples < 2 {
                    return Err(PhisError::InvalidConfig("LOO exige k_samples >= 2"));
                }
                if !tau_pol.is_finite() || tau_pol <= 0.0 {
                    return Err(PhisError::InvalidConfig("tau_pol doit etre > 0 fini"));
                }
                validate_reward_mode(reward_mode)?;
            }
            EstimatorKind::GumbelSt { tau_gumbel } => {
                if !tau_gumbel.is_finite() || tau_gumbel <= 0.0 {
                    return Err(PhisError::InvalidConfig("tau_gumbel doit etre > 0 fini"));
                }
            }
        }
        Ok(())
    }
}

fn validate_reward_mode(rm: RewardMode) -> Result<(), PhisError> {
    if let RewardMode::ExactMinusSoftDefect { soft_weight } = rm {
        if !soft_weight.is_finite() || soft_weight < 0.0 {
            return Err(PhisError::InvalidConfig("soft_weight doit etre >= 0 fini"));
        }
    }
    Ok(())
}

/// Mesure de gradient et diagnostics sur un mini-lot.
#[derive(Debug, Clone)]
pub struct BatchGradOutcome {
    pub grad: Vec<f64>,
    pub block_stats: BlockGradStats,
    pub mean_reward: f64,
    pub mean_return: f64,
    pub mean_d_tau: f64,
    pub mean_loss: f64,
    pub certified_rate: f64,
    pub feasible_rate: f64,
    pub obs_valid_rate: f64,
    pub bank_ok_rate: f64,
    pub dec_ok_rate: f64,
    pub refl_loss_mean: f64,
    pub refl_exact_rate: f64,
    pub refl_trials: usize,
    pub mean_n_c: f64,
}

/// Resultat d'evaluation deterministe (hardmax sur Obs/n_lat/Z et moule).
#[derive(Debug, Clone)]
pub struct GreedyEvalSample {
    pub psi: Vec<usize>,
    pub n_lat: usize,
    pub z_ids: Vec<usize>,
    pub q_indices: Vec<usize>,
    pub n_c: usize,
    pub k_eff: usize,
    pub obs_valid: bool,
    pub bank_ok: bool,
    pub dec_ok: bool,
    pub d_tau: f64,
    pub d_hard: f64,
    pub eta_tau: f64,
    pub min_margin: f64,
    pub eta_bound: f64,
    pub certified: bool,
    pub p23_3_ready: bool,
    pub exact_pass: bool,
    pub r_c_u8: Option<Vec<u8>>,
    pub mu_hard: Option<Vec<usize>>,
}

/// Evaluation deterministe complete d'une perception E par une tete `head_idx`.
pub fn greedy_abduction_eval(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    eff_bytes: &[u8],
    head_idx: usize,
    tau_mold: f64,
) -> Result<GreedyEvalSample, PhisError> {
    let n = eff_bytes.len();
    let (r_eff_u8, r_eff_f64) = build_equiv_relation(eff_bytes)?;
    let coords = build_eff_coords(n);
    let mask_eff = vec![1.0_f64; n];

    let h_eff = trunk_forward_cached(cfg, layout, theta, &r_eff_f64, &coords, &mask_eff, Role::Eff)?;
    let obs = obs_lat_forward(cfg, layout, theta, &h_eff.output, &r_eff_f64, n, head_idx);

    let mut psi = Vec::with_capacity(n);
    for p in 0..n {
        let row = &obs.psi_logits[p * n..(p + 1) * n];
        psi.push(hardmax(row)?);
    }
    let n_lat = hardmax(&obs.n_logits)?;
    let lam = cfg.lambda_bar;
    let mut z_ids = Vec::with_capacity(n_lat);
    for s in 0..n_lat {
        let row = &obs.z_logits[s * lam..(s + 1) * lam];
        z_ids.push(hardmax(row)?);
    }

    let mut scratch = CanonicalScratch::new();
    let obs_valid = scratch.verify_obs_canonical_on(eff_bytes, &psi)?;
    let k_eff = scratch.distinct_byte_count(eff_bytes);

    let mut seen = vec![false; n];
    for &t in &psi {
        seen[t] = true;
    }
    let q_indices: Vec<usize> = (0..n).filter(|&i| seen[i]).collect();
    let n_c = q_indices.len() + n_lat;
    let bank_ok = n_c <= cfg.m_c;

    let mut z_uniq = z_ids.clone();
    z_uniq.sort_unstable();
    z_uniq.dedup();
    let dec_ok = k_eff + z_uniq.len() <= cfg.b;

    if !(bank_ok && dec_ok && (!cfg.flags.obs_gate || obs_valid)) {
        return Ok(GreedyEvalSample {
            psi,
            n_lat,
            z_ids,
            q_indices,
            n_c,
            k_eff,
            obs_valid,
            bank_ok,
            dec_ok,
            d_tau: 1.0,
            d_hard: 1.0,
            eta_tau: 1.0,
            min_margin: 0.0,
            eta_bound: f64::INFINITY,
            certified: false,
            p23_3_ready: false,
            exact_pass: false,
            r_c_u8: None,
            mu_hard: None,
        });
    }

    let r_c_u8 = build_cause_leaf(&r_eff_u8, n, &q_indices, &z_ids)?;
    let r_c_f64: Vec<f64> = r_c_u8.iter().map(|&v| v as f64).collect();
    let cause_coords: Vec<(usize, usize)> = (1..=n_c).map(|t| (1, t)).collect();
    let mask_c = vec![1.0_f64; n_c];
    let h_c = trunk_forward_cached(cfg, layout, theta, &r_c_f64, &cause_coords, &mask_c, Role::Cau)?;
    let eval = soft_mold_forward(
        cfg,
        layout,
        theta,
        &h_c.output,
        &r_c_f64,
        &mask_c,
        n_c,
        &r_eff_f64,
        &coords,
        tau_mold,
    )?;
    let exact_pass = eval.d_hard == 0.0 && bank_ok && dec_ok && (!cfg.flags.obs_gate || obs_valid);

    Ok(GreedyEvalSample {
        psi,
        n_lat,
        z_ids,
        q_indices,
        n_c,
        k_eff,
        obs_valid,
        bank_ok,
        dec_ok,
        d_tau: eval.d_tau,
        d_hard: eval.d_hard,
        eta_tau: eval.eta_tau,
        min_margin: eval.min_margin,
        eta_bound: eval.eta_bound,
        certified: eval.certified,
        p23_3_ready: eval.p23_3_ready,
        exact_pass,
        r_c_u8: Some(r_c_u8),
        mu_hard: Some(eval.mu_hard),
    })
}

/// Bilan d'evaluation P21.4 + C23.4 + comparaison au plafond tabulaire T22.3.
#[derive(Debug, Clone)]
pub struct EvalSummary {
    pub n_eval: usize,
    pub num_samples: usize,
    pub exact_rate: f64,
    pub certified_rate: f64,
    pub p23_3_ready_rate: f64,
    pub c23_4_violations: usize,
    pub mean_d_tau: f64,
    pub mean_d_hard: f64,
    pub mean_eta_tau: f64,
    pub min_margin_global: f64,
    pub obs_valid_rate: f64,
    pub bank_ok_rate: f64,
    pub dec_ok_rate: f64,
    pub bank_sat_rate: f64,
    pub mean_bank_ratio: f64,
    pub distinct_causes: usize,
    pub t22_3_nu: Option<u128>,
    pub t22_3_e_n: Option<u128>,
    pub t22_3_ratio: Option<f64>,
    pub k_total_mc: Option<u128>,
    pub beats_t22_3_ceiling: Option<bool>,
}

/// Evalue `theta` de maniere deterministe sur un ensemble de perceptions canoniques.
pub fn evaluate_dataset(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    perceptions: &[Vec<u8>],
    head_idx: usize,
    tau_mold: f64,
) -> Result<EvalSummary, PhisError> {
    if perceptions.is_empty() {
        return Err(PhisError::InvalidConfig("evaluate_dataset sur lot vide"));
    }
    let n_eval = perceptions[0].len();
    let num_samples = perceptions.len();

    let mut exact_cnt = 0usize;
    let mut cert_cnt = 0usize;
    let mut p23_cnt = 0usize;
    let mut c23_4_violations = 0usize;
    let mut sum_d_tau = 0.0_f64;
    let mut sum_d_hard = 0.0_f64;
    let mut sum_eta = 0.0_f64;
    let mut min_margin_global = f64::INFINITY;
    let mut obs_ok_cnt = 0usize;
    let mut bank_ok_cnt = 0usize;
    let mut dec_ok_cnt = 0usize;
    let mut bank_sat_cnt = 0usize;
    let mut sum_bank_ratio = 0.0_f64;
    let mut cause_sigs: HashSet<Vec<u8>> = HashSet::new();

    for eff in perceptions {
        let g = greedy_abduction_eval(cfg, layout, theta, eff, head_idx, tau_mold)?;
        if g.exact_pass {
            exact_cnt += 1;
        }
        if g.certified {
            cert_cnt += 1;
            if g.d_hard != 0.0 {
                c23_4_violations += 1;
            }
        }
        if g.p23_3_ready {
            p23_cnt += 1;
        }
        if g.obs_valid {
            obs_ok_cnt += 1;
        }
        if g.bank_ok {
            bank_ok_cnt += 1;
        }
        if g.dec_ok {
            dec_ok_cnt += 1;
        }
        if g.n_c >= cfg.m_c {
            bank_sat_cnt += 1;
        }
        sum_bank_ratio += (g.n_c as f64) / (cfg.m_c as f64);
        sum_d_tau += g.d_tau;
        sum_d_hard += g.d_hard;
        sum_eta += g.eta_tau;
        if g.min_margin < min_margin_global {
            min_margin_global = g.min_margin;
        }
        if let Some(rc) = g.r_c_u8 {
            cause_sigs.insert(rc);
        }
    }

    let inv = 1.0 / (num_samples as f64);
    let exact_rate = (exact_cnt as f64) * inv;
    let t22 = t22_3_optimum(n_eval, cfg.m_c, cfg.b).ok();
    let k_total_mc = k_total_u128(cfg.m_c, cfg.b).ok();
    let beats_t22_3_ceiling = t22.map(|(_, _, ratio)| exact_rate > ratio + 1e-12);

    Ok(EvalSummary {
        n_eval,
        num_samples,
        exact_rate,
        certified_rate: (cert_cnt as f64) * inv,
        p23_3_ready_rate: (p23_cnt as f64) * inv,
        c23_4_violations,
        mean_d_tau: sum_d_tau * inv,
        mean_d_hard: sum_d_hard * inv,
        mean_eta_tau: sum_eta * inv,
        min_margin_global,
        obs_valid_rate: (obs_ok_cnt as f64) * inv,
        bank_ok_rate: (bank_ok_cnt as f64) * inv,
        dec_ok_rate: (dec_ok_cnt as f64) * inv,
        bank_sat_rate: (bank_sat_cnt as f64) * inv,
        mean_bank_ratio: sum_bank_ratio * inv,
        distinct_causes: cause_sigs.len(),
        t22_3_nu: t22.map(|v| v.0),
        t22_3_e_n: t22.map(|v| v.1),
        t22_3_ratio: t22.map(|v| v.2),
        k_total_mc,
        beats_t22_3_ceiling,
    })
}

/// Calcule le gradient exact d'un mini-lot `(perceptions, heads)` pour l'estimateur choisi.
#[allow(clippy::too_many_arguments)]
pub fn compute_batch_gradient(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    perceptions: &[Vec<u8>],
    heads: &[usize],
    estimator: EstimatorKind,
    tau_mold: f64,
    mold_weight_discrete: f64,
    reflexive_weight: f64,
    ema_baseline: f64,
    rng: &mut Rng,
) -> Result<BatchGradOutcome, PhisError> {
    let n_params = theta_len_from_layout(layout);
    if theta.len() != n_params {
        return Err(PhisError::InvalidDimension(
            "theta.len() incompatible avec ThetaLayout",
        ));
    }
    if perceptions.is_empty() || heads.is_empty() {
        return Err(PhisError::InvalidConfig(
            "batch perceptions ou heads vide",
        ));
    }

    let n_items = perceptions.len() * heads.len();
    let inv_items = 1.0 / (n_items as f64);
    let mut grad_theta = vec![0.0_f64; n_params];

    let mut sum_reward = 0.0_f64;
    let mut sum_return = 0.0_f64;
    let mut sum_d_tau = 0.0_f64;
    let mut sum_loss = 0.0_f64;
    let mut sum_cert = 0.0_f64;
    let mut sum_feas = 0.0_f64;
    let mut sum_obs_ok = 0.0_f64;
    let mut sum_bank_ok = 0.0_f64;
    let mut sum_dec_ok = 0.0_f64;
    let mut sum_n_c = 0.0_f64;
    let mut sum_refl_loss = 0.0_f64;
    let mut sum_refl_ok = 0usize;
    let mut refl_trials = 0usize;
    let mut total_trials = 0usize;

    for eff in perceptions {
        let n = eff.len();
        let (r_eff_u8, r_eff_f64) = build_equiv_relation(eff)?;
        let coords = build_eff_coords(n);
        let mask_eff = vec![1.0_f64; n];

        for &head_idx in heads {
            match estimator {
                EstimatorKind::GumbelSt { tau_gumbel } => {
                    let out = gumbel_st_step(
                        cfg,
                        layout,
                        theta,
                        eff,
                        &r_eff_u8,
                        &r_eff_f64,
                        &coords,
                        head_idx,
                        tau_gumbel,
                        tau_mold,
                        rng,
                        &mut grad_theta,
                    )?;
                    sum_reward += out.reward;
                    sum_return += -out.loss;
                    sum_d_tau += out.d_tau;
                    sum_loss += out.loss;
                    if out.certified {
                        sum_cert += 1.0;
                    }
                    if out.n_c <= cfg.m_c {
                        sum_bank_ok += 1.0;
                    }
                    sum_n_c += out.n_c as f64;
                    total_trials += 1;

                    if reflexive_weight > 0.0 {
                        let g = greedy_abduction_eval(cfg, layout, theta, eff, head_idx, tau_mold)?;
                        if g.obs_valid {
                            sum_obs_ok += 1.0;
                        }
                        if g.dec_ok {
                            sum_dec_ok += 1.0;
                        }
                        if g.exact_pass {
                            sum_feas += 1.0;
                            if let (Some(rc), Some(mu)) = (&g.r_c_u8, &g.mu_hard) {
                                let (rl, rok) = reflexive_coherence_step(
                                    cfg,
                                    layout,
                                    theta,
                                    rc,
                                    g.n_c,
                                    mu,
                                    n,
                                    tau_mold,
                                    reflexive_weight,
                                    &mut grad_theta,
                                )?;
                                sum_refl_loss += rl;
                                if rok {
                                    sum_refl_ok += 1;
                                }
                                refl_trials += 1;
                            }
                        }
                    } else {
                        sum_obs_ok += f64::NAN;
                        sum_dec_ok += f64::NAN;
                        sum_feas += f64::NAN;
                    }
                }
                EstimatorKind::Reinforce {
                    k_samples,
                    use_ema_baseline,
                    tau_pol,
                    reward_mode,
                    ..
                }
                | EstimatorKind::Loo {
                    k_samples,
                    tau_pol,
                    reward_mode,
                } => {
                    let is_loo = matches!(estimator, EstimatorKind::Loo { .. });
                    let use_ema = matches!(
                        estimator,
                        EstimatorKind::Reinforce {
                            use_ema_baseline: true,
                            ..
                        }
                    );

                    let h_eff = trunk_forward_cached(
                        cfg,
                        layout,
                        theta,
                        &r_eff_f64,
                        &coords,
                        &mask_eff,
                        Role::Eff,
                    )?;
                    let obs_cache =
                        obs_lat_forward(cfg, layout, theta, &h_eff.output, &r_eff_f64, n, head_idx);

                    let mut samples = Vec::with_capacity(k_samples);
                    let mut returns = Vec::with_capacity(k_samples);
                    let mut sum_r = 0.0_f64;

                    for _ in 0..k_samples {
                        let s = sample_policy_and_eval(
                            cfg,
                            layout,
                            theta,
                            &obs_cache,
                            eff,
                            &r_eff_u8,
                            &r_eff_f64,
                            &coords,
                            tau_pol,
                            tau_mold,
                            rng,
                        )?;
                        let ret = match reward_mode {
                            RewardMode::BinaryExact => s.reward,
                            RewardMode::ExactMinusSoftDefect { soft_weight } => {
                                s.reward - soft_weight * s.d_tau
                            }
                        };
                        sum_r += ret;
                        returns.push(ret);
                        samples.push(s);
                    }

                    let inv_k = 1.0 / (k_samples as f64);
                    let mut d_psi_acc = vec![0.0_f64; n * n];
                    let mut d_n_acc = vec![0.0_f64; cfg.n_bar + 1];
                    let mut d_z_acc = vec![0.0_f64; cfg.n_bar * cfg.lambda_bar];

                    for k in 0..k_samples {
                        let adv = if is_loo {
                            let b_k = (sum_r - returns[k]) / ((k_samples - 1) as f64);
                            returns[k] - b_k
                        } else if use_ema {
                            returns[k] - ema_baseline
                        } else {
                            returns[k]
                        };

                        let (dp, dn, dz) = policy_logprob_logit_grads(
                            &samples[k],
                            adv * inv_k,
                            tau_pol,
                            n,
                            cfg.n_bar,
                            cfg.lambda_bar,
                        );
                        for i in 0..d_psi_acc.len() {
                            d_psi_acc[i] += dp[i];
                        }
                        for i in 0..d_n_acc.len() {
                            d_n_acc[i] += dn[i];
                        }
                        for i in 0..d_z_acc.len() {
                            d_z_acc[i] += dz[i];
                        }

                        let s = &samples[k];
                        sum_reward += s.reward;
                        sum_return += returns[k];
                        sum_d_tau += s.d_tau;
                        sum_loss += -returns[k] + mold_weight_discrete * s.d_tau;
                        if s.certified {
                            sum_cert += 1.0;
                        }
                        if s.obs_valid {
                            sum_obs_ok += 1.0;
                        }
                        if s.bank_ok {
                            sum_bank_ok += 1.0;
                        }
                        if s.dec_ok {
                            sum_dec_ok += 1.0;
                        }
                        let mut seen = vec![false; n];
                        for &t in &s.psi {
                            seen[t] = true;
                        }
                        let n_c = seen.iter().filter(|&&v| v).count() + s.n_lat;
                        sum_n_c += n_c as f64;
                        total_trials += 1;

                        if let Some((ref h_c_cache, ref eval, ref q_indices, ref z_ids)) =
                            s.mold_eval
                        {
                            sum_feas += 1.0;
                            if mold_weight_discrete > 0.0 {
                                let (d_h_c, _d_r_c, _d_mask_c) = soft_mold_backward(
                                    cfg,
                                    layout,
                                    theta,
                                    &h_c_cache.output,
                                    eval,
                                    mold_weight_discrete * inv_k,
                                    &mut grad_theta,
                                );
                                let _ = trunk_backward(
                                    cfg,
                                    layout,
                                    theta,
                                    h_c_cache,
                                    &d_h_c,
                                    &mut grad_theta,
                                );
                            }
                            if reflexive_weight > 0.0
                                && eval.d_hard == 0.0
                                && s.obs_valid
                                && s.bank_ok
                                && s.dec_ok
                            {
                                let r_c_u8 = build_cause_leaf(&r_eff_u8, n, q_indices, z_ids)?;
                                let (rl, rok) = reflexive_coherence_step(
                                    cfg,
                                    layout,
                                    theta,
                                    &r_c_u8,
                                    n_c,
                                    &eval.mu_hard,
                                    n,
                                    tau_mold,
                                    reflexive_weight * inv_k,
                                    &mut grad_theta,
                                )?;
                                sum_refl_loss += rl;
                                if rok {
                                    sum_refl_ok += 1;
                                }
                                refl_trials += 1;
                            }
                        }
                    }

                    let d_h_eff = obs_lat_backward(
                        cfg,
                        layout,
                        theta,
                        &h_eff.output,
                        &r_eff_f64,
                        &obs_cache,
                        head_idx,
                        &d_psi_acc,
                        &d_n_acc,
                        &d_z_acc,
                        &mut grad_theta,
                    );
                    let _ = trunk_backward(cfg, layout, theta, &h_eff, &d_h_eff, &mut grad_theta);
                }
            }
        }
    }

    for g in &mut grad_theta {
        *g *= inv_items;
    }
    ensure_all_finite(&grad_theta, "compute_batch_gradient")?;

    let inv_trials = 1.0 / (total_trials as f64);
    let block_stats = block_grad_stats(&grad_theta, layout);
    let refl_loss_mean = if refl_trials > 0 {
        sum_refl_loss / (refl_trials as f64)
    } else {
        0.0
    };
    let refl_exact_rate = if refl_trials > 0 {
        (sum_refl_ok as f64) / (refl_trials as f64)
    } else {
        0.0
    };

    Ok(BatchGradOutcome {
        grad: grad_theta,
        block_stats,
        mean_reward: sum_reward * inv_trials,
        mean_return: sum_return * inv_trials,
        mean_d_tau: sum_d_tau * inv_trials,
        mean_loss: sum_loss * inv_trials,
        certified_rate: sum_cert * inv_trials,
        feasible_rate: sum_feas * inv_trials,
        obs_valid_rate: sum_obs_ok * inv_trials,
        bank_ok_rate: sum_bank_ok * inv_trials,
        dec_ok_rate: sum_dec_ok * inv_trials,
        refl_loss_mean,
        refl_exact_rate,
        refl_trials,
        mean_n_c: sum_n_c * inv_trials,
    })
}

/// Trace d'un pas d'entrainement.
#[derive(Debug, Clone)]
pub struct StepRecord {
    pub step: usize,
    pub tau_mold: f64,
    pub mean_reward: f64,
    pub mean_return: f64,
    pub mean_d_tau: f64,
    pub mean_loss: f64,
    pub certified_rate: f64,
    pub bank_ok_rate: f64,
    pub dec_ok_rate: f64,
    pub obs_valid_rate: f64,
    pub refl_loss_mean: f64,
    pub refl_exact_rate: f64,
    pub raw_grad_norm: f64,
    pub was_clipped: bool,
    pub block_stats: BlockGradStats,
    pub step_ms: f64,
    pub eval: Option<EvalSummary>,
}

/// Resultat complet d'un run d'entrainement (conserve `theta_final` et `theta_best` separement).
#[derive(Debug, Clone)]
pub struct TrainResult {
    pub theta_final: Vec<f64>,
    pub theta_best: Vec<f64>,
    pub best_step: usize,
    pub best_eval: Option<EvalSummary>,
    pub history: Vec<StepRecord>,
    pub final_ema_baseline: f64,
    pub total_ms: f64,
    pub clip_count: usize,
}

/// Execute la boucle d'entrainement complete avec Adam pur (sans weight decay ni MDL).
pub fn train(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    initial_theta: Vec<f64>,
    tcfg: &TrainConfig,
) -> Result<TrainResult, PhisError> {
    tcfg.validate(cfg, layout)?;
    let n_params = theta_len_from_layout(layout);
    if initial_theta.len() != n_params {
        return Err(PhisError::InvalidDimension(
            "initial_theta.len() incompatible avec ThetaLayout",
        ));
    }
    ensure_all_finite(&initial_theta, "initial_theta")?;

    let n_heads = num_heads_from_layout(cfg, layout)?;
    let sampler = LeafSampler::new(tcfg.n_train, cfg.b, tcfg.leaf_dist)?;
    let mut rng = Rng::new(tcfg.seed);

    let eval_perceptions = if tcfg.eval_every > 0 {
        let mut erng = Rng::new(tcfg.eval_seed);
        let mut v = Vec::with_capacity(tcfg.eval_samples);
        for _ in 0..tcfg.eval_samples {
            v.push(sampler.sample_canonical(&mut erng)?);
        }
        v
    } else {
        Vec::new()
    };

    let mut theta = initial_theta;
    let mut theta_best = theta.clone();
    let mut best_step = 0usize;
    let mut best_eval: Option<EvalSummary> = None;
    let mut adam = AdamState::new(n_params, tcfg.adam)?;
    let mut ema_baseline = 0.0_f64;
    let mut clip_count = 0usize;
    let mut history = Vec::with_capacity(tcfg.steps);
    let t0 = Instant::now();

    for step in 0..tcfg.steps {
        let ts = Instant::now();
        let tau_mold = tcfg.tau_mold.at(step, tcfg.steps);

        let mut batch = Vec::with_capacity(tcfg.batch_size);
        for _ in 0..tcfg.batch_size {
            batch.push(sampler.sample_canonical(&mut rng)?);
        }

        let heads: Vec<usize> = match tcfg.head_schedule {
            HeadSchedule::Single(h) => vec![h],
            HeadSchedule::AllHeads => (0..n_heads).collect(),
            HeadSchedule::RoundRobin => vec![step % n_heads],
        };
        let eval_head = heads[0];

        let outcome = compute_batch_gradient(
            cfg,
            layout,
            &theta,
            &batch,
            &heads,
            tcfg.estimator,
            tau_mold,
            tcfg.mold_weight_discrete,
            tcfg.reflexive_weight,
            ema_baseline,
            &mut rng,
        )?;

        if let EstimatorKind::Reinforce {
            use_ema_baseline: true,
            ema_decay,
            ..
        } = tcfg.estimator
        {
            ema_baseline = ema_decay * ema_baseline + (1.0 - ema_decay) * outcome.mean_return;
        }

        let (raw_grad_norm, was_clipped) = adam.apply_step(&mut theta, &outcome.grad)?;
        if was_clipped {
            clip_count += 1;
        }

        let do_eval = tcfg.eval_every > 0
            && ((step + 1) % tcfg.eval_every == 0 || step + 1 == tcfg.steps);
        let eval = if do_eval {
            let es = evaluate_dataset(cfg, layout, &theta, &eval_perceptions, eval_head, tau_mold)?;
            let is_better = match &best_eval {
                None => true,
                Some(prev) => {
                    es.exact_rate > prev.exact_rate
                        || (es.exact_rate == prev.exact_rate
                            && es.certified_rate > prev.certified_rate)
                        || (es.exact_rate == prev.exact_rate
                            && es.certified_rate == prev.certified_rate
                            && es.mean_d_tau < prev.mean_d_tau)
                }
            };
            if is_better {
                best_eval = Some(es.clone());
                theta_best = theta.clone();
                best_step = step + 1;
            }
            Some(es)
        } else {
            None
        };

        let step_ms = ts.elapsed().as_secs_f64() * 1e3;
        history.push(StepRecord {
            step: step + 1,
            tau_mold,
            mean_reward: outcome.mean_reward,
            mean_return: outcome.mean_return,
            mean_d_tau: outcome.mean_d_tau,
            mean_loss: outcome.mean_loss,
            certified_rate: outcome.certified_rate,
            bank_ok_rate: outcome.bank_ok_rate,
            dec_ok_rate: outcome.dec_ok_rate,
            obs_valid_rate: outcome.obs_valid_rate,
            refl_loss_mean: outcome.refl_loss_mean,
            refl_exact_rate: outcome.refl_exact_rate,
            raw_grad_norm,
            was_clipped,
            block_stats: outcome.block_stats,
            step_ms,
            eval,
        });
    }

    Ok(TrainResult {
        theta_final: theta,
        theta_best,
        best_step,
        best_eval,
        history,
        final_ema_baseline: ema_baseline,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
        clip_count,
    })
}

pub fn ensure_all_finite(xs: &[f64], ctx: &'static str) -> Result<(), PhisError> {
    for &x in xs {
        if !x.is_finite() {
            return Err(PhisError::NumericalFault(ctx));
        }
    }
    Ok(())
}