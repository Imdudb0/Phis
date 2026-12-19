//! Batterie experimentale complete E2 a E7 du Lot 6 :
//! - E2 : variance par bloc (BlockGradStats), biais/SNR et cout des estimateurs discrets
//!        (REINFORCE sans baseline, REINFORCE EMA, LOO, Gumbel-ST) ;
//! - E3 : extrapolation en taille N et par famille structuree (periodique, blocs repetes,
//!        palindrome, feuilles aleatoires) ;
//! - E4 : comparaison des lois de feuilles (uniforme exacte, CRP(alpha), octets uniformes T24.1(c))
//!        et optimum tabulaire T22.3 ;
//! - E5 : balayage de temperature tau, certificat de durcissement L23.2, condition P23.3,
//!        integrite C23.4 et saturation de banque P21.4 ;
//! - E6 : matrice de Gram dense P12.3(b) + spectre exact par Jacobi symetrique,
//!        invariance par permutation d'alphabet et coherence reflexive C10.6(iii) ;
//! - E7 : profilage des couts P27.1-P27.2 (mediane/IQR/min/max, OLS log-log exact et FLOPs analytiques).

use std::time::Instant;

use crate::autodiff::{
    block_grad_stats, obs_lat_backward, obs_lat_forward, reflexive_coherence_step,
    soft_mold_backward, soft_mold_forward, trunk_backward, trunk_forward_cached,
};
use crate::config::{ModelConfig, PhisError, ThetaLayout};
use crate::distributions::{
    bell_restricted_u128, canonicalize_bytes, injective_leaf_prob, k_total_u128, t22_3_optimum,
    EvalFamily, LeafDistribution, LeafSampler, Rng,
};
use crate::network::Role;
use crate::train::{
    build_eff_coords, build_equiv_relation, compute_batch_gradient, evaluate_dataset,
    greedy_abduction_eval, num_heads_from_layout, theta_len_from_layout, EstimatorKind,
    EvalSummary, RewardMode,
};

/// Statistiques robustes (quantiles R-7 par interpolation lineaire).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SummaryStats {
    pub count: usize,
    pub mean: f64,
    pub std_sample: f64,
    pub min: f64,
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub iqr: f64,
    pub max: f64,
}

impl SummaryStats {
    pub fn from_samples(samples: &[f64]) -> Result<Self, PhisError> {
        if samples.is_empty() {
            return Err(PhisError::InvalidConfig("SummaryStats sur tranche vide"));
        }
        for &x in samples {
            if !x.is_finite() {
                return Err(PhisError::NumericalFault("SummaryStats valeur non finie"));
            }
        }
        let mut s = samples.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let n = s.len();
        let mean = s.iter().sum::<f64>() / (n as f64);
        let std_sample = if n >= 2 {
            let var = s.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / ((n - 1) as f64);
            var.sqrt()
        } else {
            0.0
        };
        let q1 = quantile_sorted(&s, 0.25);
        let median = quantile_sorted(&s, 0.50);
        let q3 = quantile_sorted(&s, 0.75);
        Ok(Self {
            count: n,
            mean,
            std_sample,
            min: s[0],
            q1,
            median,
            q3,
            iqr: q3 - q1,
            max: s[n - 1],
        })
    }
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Ajustement OLS exact en echelle log-log : ln(y) = intercept + slope * ln(x).
#[derive(Debug, Clone)]
pub struct LogLogFit {
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
    pub slope_se: f64,
    pub residuals: Vec<f64>,
}

pub fn ols_log_log(xs: &[f64], ys: &[f64]) -> Result<LogLogFit, PhisError> {
    if xs.len() != ys.len() || xs.len() < 2 {
        return Err(PhisError::InvalidConfig(
            "ols_log_log exige au moins 2 points apparies",
        ));
    }
    let m = xs.len();
    let mut u = Vec::with_capacity(m);
    let mut v = Vec::with_capacity(m);
    for i in 0..m {
        if !xs[i].is_finite() || xs[i] <= 0.0 || !ys[i].is_finite() || ys[i] <= 0.0 {
            return Err(PhisError::InvalidConfig(
                "ols_log_log exige x > 0 et y > 0 finis",
            ));
        }
        u.push(xs[i].ln());
        v.push(ys[i].ln());
    }
    let u_bar = u.iter().sum::<f64>() / (m as f64);
    let v_bar = v.iter().sum::<f64>() / (m as f64);
    let mut suu = 0.0_f64;
    let mut suv = 0.0_f64;
    let mut svv = 0.0_f64;
    for i in 0..m {
        let du = u[i] - u_bar;
        let dv = v[i] - v_bar;
        suu += du * du;
        suv += du * dv;
        svv += dv * dv;
    }
    if suu <= 0.0 {
        return Err(PhisError::InvalidConfig("ols_log_log : abscisses constantes"));
    }
    let slope = suv / suu;
    let intercept = v_bar - slope * u_bar;
    let mut residuals = Vec::with_capacity(m);
    let mut sse = 0.0_f64;
    for i in 0..m {
        let res = v[i] - (intercept + slope * u[i]);
        residuals.push(res);
        sse += res * res;
    }
    let r2 = if svv > 0.0 {
        1.0 - sse / svv
    } else if sse == 0.0 {
        1.0
    } else {
        0.0
    };
    let slope_se = if m >= 3 {
        ((sse / ((m - 2) as f64)) / suu).sqrt()
    } else {
        f64::NAN
    };
    Ok(LogLogFit {
        slope,
        intercept,
        r2,
        slope_se,
        residuals,
    })
}

// ============================================================================
// E2 : Variance par bloc, SNR et cout des estimateurs discrets
// ============================================================================

#[derive(Debug, Clone)]
pub struct E2Config {
    pub n_len: usize,
    pub batch_size: usize,
    pub n_trials: usize,
    pub head_idx: usize,
    pub tau_mold: f64,
    pub mold_weight_discrete: f64,
    pub reflexive_weight: f64,
    pub leaf_dist: LeafDistribution,
    pub estimators: Vec<EstimatorKind>,
    pub seed: u64,
}

impl E2Config {
    pub fn default_suite(n_len: usize, b: usize) -> Self {
        let _ = b;
        Self {
            n_len,
            batch_size: 4,
            n_trials: 16,
            head_idx: 0,
            tau_mold: 0.25,
            mold_weight_discrete: 1.0,
            reflexive_weight: 0.0,
            leaf_dist: LeafDistribution::UniformLeaves,
            estimators: vec![
                EstimatorKind::Reinforce {
                    k_samples: 4,
                    use_ema_baseline: false,
                    ema_decay: 0.9,
                    tau_pol: 1.0,
                    reward_mode: RewardMode::ExactMinusSoftDefect { soft_weight: 1.0 },
                },
                EstimatorKind::Reinforce {
                    k_samples: 4,
                    use_ema_baseline: true,
                    ema_decay: 0.9,
                    tau_pol: 1.0,
                    reward_mode: RewardMode::ExactMinusSoftDefect { soft_weight: 1.0 },
                },
                EstimatorKind::Loo {
                    k_samples: 4,
                    tau_pol: 1.0,
                    reward_mode: RewardMode::ExactMinusSoftDefect { soft_weight: 1.0 },
                },
                EstimatorKind::GumbelSt { tau_gumbel: 0.5 },
            ],
            seed: 2026_02,
        }
    }
}

#[derive(Debug, Clone)]
pub struct E2EstimatorReport {
    pub name: String,
    pub n_trials: usize,
    pub mean_grad_norm: f64,
    pub var_trunk: f64,
    pub var_obs: f64,
    pub var_lat: f64,
    pub var_mold: f64,
    pub var_total: f64,
    pub snr_total: f64,
    pub mean_reward: f64,
    pub mean_d_tau: f64,
    pub certified_rate: f64,
    pub time_ms: SummaryStats,
}

#[derive(Debug, Clone)]
pub struct E2Report {
    pub n_len: usize,
    pub batch_size: usize,
    pub entries: Vec<E2EstimatorReport>,
}

pub fn run_e2_estimators(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    e2: &E2Config,
) -> Result<E2Report, PhisError> {
    if e2.n_trials < 2 || e2.batch_size == 0 || e2.estimators.is_empty() {
        return Err(PhisError::InvalidConfig(
            "E2 exige n_trials >= 2, batch_size >= 1 et au moins un estimateur",
        ));
    }
    let n_heads = num_heads_from_layout(cfg, layout)?;
    if e2.head_idx >= n_heads {
        return Err(PhisError::IndexOutOfBounds {
            context: "E2 head_idx",
            index: e2.head_idx,
            limit: n_heads,
        });
    }
    let n_params = theta_len_from_layout(layout);
    let sampler = LeafSampler::new(e2.n_len, cfg.b, e2.leaf_dist)?;
    let mut brng = Rng::new(e2.seed);
    let mut batch = Vec::with_capacity(e2.batch_size);
    for _ in 0..e2.batch_size {
        batch.push(sampler.sample_canonical(&mut brng)?);
    }

    let heads = [e2.head_idx];
    let mut entries = Vec::with_capacity(e2.estimators.len());

    for (est_idx, &est) in e2.estimators.iter().enumerate() {
        let mut grads = Vec::with_capacity(e2.n_trials);
        let mut mean_grad = vec![0.0_f64; n_params];
        let mut times_ms = Vec::with_capacity(e2.n_trials);
        let mut sum_rew = 0.0_f64;
        let mut sum_dtau = 0.0_f64;
        let mut sum_cert = 0.0_f64;

        for t in 0..e2.n_trials {
            let trial_seed = e2
                .seed
                .wrapping_add(((est_idx as u64) + 1).wrapping_mul(1_000_003))
                .wrapping_add((t as u64).wrapping_mul(7_919));
            let mut trng = Rng::new(trial_seed);
            let ts = Instant::now();
            let out = compute_batch_gradient(
                cfg,
                layout,
                theta,
                &batch,
                &heads,
                est,
                e2.tau_mold,
                e2.mold_weight_discrete,
                e2.reflexive_weight,
                0.0,
                &mut trng,
            )?;
            times_ms.push(ts.elapsed().as_secs_f64() * 1e3);
            sum_rew += out.mean_reward;
            sum_dtau += out.mean_d_tau;
            sum_cert += out.certified_rate;
            for i in 0..n_params {
                mean_grad[i] += out.grad[i];
            }
            grads.push(out.grad);
        }

        let inv_t = 1.0 / (e2.n_trials as f64);
        for v in &mut mean_grad {
            *v *= inv_t;
        }
        let mean_grad_norm2: f64 = mean_grad.iter().map(|v| v * v).sum();

        let mut var_trunk = 0.0_f64;
        let mut var_obs = 0.0_f64;
        let mut var_lat = 0.0_f64;
        let mut var_mold = 0.0_f64;
        let mut var_total = 0.0_f64;
        let mut diff = vec![0.0_f64; n_params];
        for g in &grads {
            for i in 0..n_params {
                diff[i] = g[i] - mean_grad[i];
            }
            let st = block_grad_stats(&diff, layout);
            var_trunk += st.norm2_trunk;
            var_obs += st.norm2_obs;
            var_lat += st.norm2_lat;
            var_mold += st.norm2_mold;
            var_total += st.norm2_total;
        }
        let dof = (e2.n_trials - 1) as f64;
        var_trunk /= dof;
        var_obs /= dof;
        var_lat /= dof;
        var_mold /= dof;
        var_total /= dof;
        let snr_total = if var_total > 0.0 {
            mean_grad_norm2 / var_total
        } else if mean_grad_norm2 > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };

        entries.push(E2EstimatorReport {
            name: est.name().to_string(),
            n_trials: e2.n_trials,
            mean_grad_norm: mean_grad_norm2.sqrt(),
            var_trunk,
            var_obs,
            var_lat,
            var_mold,
            var_total,
            snr_total,
            mean_reward: sum_rew * inv_t,
            mean_d_tau: sum_dtau * inv_t,
            certified_rate: sum_cert * inv_t,
            time_ms: SummaryStats::from_samples(&times_ms)?,
        });
    }

    Ok(E2Report {
        n_len: e2.n_len,
        batch_size: e2.batch_size,
        entries,
    })
}

// ============================================================================
// E3 : Extrapolation en taille N et par famille structuree
// ============================================================================

#[derive(Debug, Clone)]
pub struct E3Config {
    pub lengths: Vec<usize>,
    pub families: Vec<EvalFamily>,
    pub samples_per_cell: usize,
    pub head_idx: usize,
    pub tau_mold: f64,
    pub seed: u64,
}

impl E3Config {
    pub fn default_suite(lengths: Vec<usize>) -> Self {
        Self {
            lengths,
            families: vec![
                EvalFamily::Periodic { max_period: 3 },
                EvalFamily::RepeatedBlocks,
                EvalFamily::Palindrome,
                EvalFamily::RandomLeaves,
            ],
            samples_per_cell: 32,
            head_idx: 0,
            tau_mold: 0.1,
            seed: 2026_03,
        }
    }
}

#[derive(Debug, Clone)]
pub struct E3CellReport {
    pub family: String,
    pub n_len: usize,
    pub summary: EvalSummary,
}

#[derive(Debug, Clone)]
pub struct E3Report {
    pub cells: Vec<E3CellReport>,
}

pub fn run_e3_extrapolation(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    e3: &E3Config,
) -> Result<E3Report, PhisError> {
    if e3.lengths.is_empty() || e3.families.is_empty() || e3.samples_per_cell == 0 {
        return Err(PhisError::InvalidConfig(
            "E3 exige lengths, families non vides et samples_per_cell >= 1",
        ));
    }
    let mut rng = Rng::new(e3.seed);
    let mut cells = Vec::with_capacity(e3.families.len() * e3.lengths.len());
    for &fam in &e3.families {
        for &n_len in &e3.lengths {
            let mut batch = Vec::with_capacity(e3.samples_per_cell);
            for _ in 0..e3.samples_per_cell {
                batch.push(fam.sample(n_len, cfg.b, &mut rng)?);
            }
            let summary =
                evaluate_dataset(cfg, layout, theta, &batch, e3.head_idx, e3.tau_mold)?;
            cells.push(E3CellReport {
                family: fam.name().to_string(),
                n_len,
                summary,
            });
        }
    }
    Ok(E3Report { cells })
}

// ============================================================================
// E4 : Lois de feuilles (uniforme, CRP(alpha), octets uniformes T24.1(c))
// ============================================================================

#[derive(Debug, Clone)]
pub struct E4Config {
    pub n_len: usize,
    pub samples_per_dist: usize,
    pub distributions: Vec<LeafDistribution>,
    pub head_idx: usize,
    pub tau_mold: f64,
    pub seed: u64,
}

impl E4Config {
    pub fn default_suite(n_len: usize) -> Self {
        Self {
            n_len,
            samples_per_dist: 64,
            distributions: vec![
                LeafDistribution::UniformLeaves,
                LeafDistribution::Crp { alpha: 0.5 },
                LeafDistribution::Crp { alpha: 1.0 },
                LeafDistribution::Crp { alpha: 2.0 },
                LeafDistribution::UniformBytes,
            ],
            head_idx: 0,
            tau_mold: 0.1,
            seed: 2026_04,
        }
    }
}

#[derive(Debug, Clone)]
pub struct E4DistReport {
    pub distribution: String,
    pub exact_u128_sampler: Option<bool>,
    pub mean_blocks: f64,
    pub emp_injective_rate: f64,
    /// Theorie T24.1(c) applicable a `UniformBytes`.
    pub t24_1c_theory_injective: Option<f64>,
    pub summary: EvalSummary,
}

#[derive(Debug, Clone)]
pub struct E4Report {
    pub n_len: usize,
    pub b: usize,
    pub entries: Vec<E4DistReport>,
}

pub fn run_e4_distributions(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    e4: &E4Config,
) -> Result<E4Report, PhisError> {
    if e4.samples_per_dist == 0 || e4.distributions.is_empty() {
        return Err(PhisError::InvalidConfig(
            "E4 exige samples_per_dist >= 1 et distributions non vide",
        ));
    }
    let mut rng = Rng::new(e4.seed);
    let mut entries = Vec::with_capacity(e4.distributions.len());

    for &dist in &e4.distributions {
        let sampler = LeafSampler::new(e4.n_len, cfg.b, dist)?;
        let exact_u128_sampler = sampler.is_exact_u128();
        let mut batch = Vec::with_capacity(e4.samples_per_dist);
        let mut sum_blocks = 0usize;
        let mut inj_cnt = 0usize;

        for _ in 0..e4.samples_per_dist {
            let eff = sampler.sample_canonical(&mut rng)?;
            let k = eff.iter().copied().max().unwrap_or(0) as usize + 1;
            sum_blocks += k;
            if k == e4.n_len {
                inj_cnt += 1;
            }
            batch.push(eff);
        }

        let summary = evaluate_dataset(cfg, layout, theta, &batch, e4.head_idx, e4.tau_mold)?;
        let inv = 1.0 / (e4.samples_per_dist as f64);
        let theory_inj = match dist {
            LeafDistribution::UniformBytes => Some(injective_leaf_prob(e4.n_len, cfg.b)),
            _ => None,
        };

        entries.push(E4DistReport {
            distribution: dist.name(),
            exact_u128_sampler,
            mean_blocks: (sum_blocks as f64) * inv,
            emp_injective_rate: (inj_cnt as f64) * inv,
            t24_1c_theory_injective: theory_inj,
            summary,
        });
    }

    Ok(E4Report {
        n_len: e4.n_len,
        b: cfg.b,
        entries,
    })
}

// ============================================================================
// E5 : Certificat de durcissement L23.2 / P23.3 / C23.4 & capacite P21.4
// ============================================================================

#[derive(Debug, Clone)]
pub struct E5Config {
    pub n_len: usize,
    pub n_samples: usize,
    pub temperatures: Vec<f64>,
    pub leaf_dist: LeafDistribution,
    pub head_idx: usize,
    pub seed: u64,
}

impl E5Config {
    pub fn default_suite(n_len: usize) -> Self {
        Self {
            n_len,
            n_samples: 64,
            temperatures: vec![1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01],
            leaf_dist: LeafDistribution::UniformLeaves,
            head_idx: 0,
            seed: 2026_05,
        }
    }
}

#[derive(Debug, Clone)]
pub struct E5TempRow {
    pub tau: f64,
    pub certified_rate: f64,
    pub p23_3_ready_rate: f64,
    pub exact_rate: f64,
    pub c23_4_violations: usize,
    pub mean_d_tau: f64,
    pub mean_eta_tau: f64,
    pub min_margin_global: f64,
    pub bank_sat_rate: f64,
    pub mean_bank_ratio: f64,
    pub distinct_causes: usize,
}

#[derive(Debug, Clone)]
pub struct E5Report {
    pub n_len: usize,
    pub m_c: usize,
    pub b: usize,
    pub bell_n_b: Option<u128>,
    pub k_total_mc: Option<u128>,
    pub t22_3_nu: Option<u128>,
    pub t22_3_ratio: Option<f64>,
    pub total_c23_4_violations: usize,
    pub rows: Vec<E5TempRow>,
}

pub fn run_e5_certificate_sweep(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    e5: &E5Config,
) -> Result<E5Report, PhisError> {
    if e5.n_samples == 0 || e5.temperatures.is_empty() {
        return Err(PhisError::InvalidConfig(
            "E5 exige n_samples >= 1 et temperatures non vide",
        ));
    }
    let sampler = LeafSampler::new(e5.n_len, cfg.b, e5.leaf_dist)?;
    let mut rng = Rng::new(e5.seed);
    let mut batch = Vec::with_capacity(e5.n_samples);
    for _ in 0..e5.n_samples {
        batch.push(sampler.sample_canonical(&mut rng)?);
    }

    let mut rows = Vec::with_capacity(e5.temperatures.len());
    let mut total_violations = 0usize;
    for &tau in &e5.temperatures {
        if !tau.is_finite() || tau <= 0.0 {
            return Err(PhisError::InvalidConfig("E5 temperature invalide"));
        }
        let s = evaluate_dataset(cfg, layout, theta, &batch, e5.head_idx, tau)?;
        total_violations += s.c23_4_violations;
        rows.push(E5TempRow {
            tau,
            certified_rate: s.certified_rate,
            p23_3_ready_rate: s.p23_3_ready_rate,
            exact_rate: s.exact_rate,
            c23_4_violations: s.c23_4_violations,
            mean_d_tau: s.mean_d_tau,
            mean_eta_tau: s.mean_eta_tau,
            min_margin_global: s.min_margin_global,
            bank_sat_rate: s.bank_sat_rate,
            mean_bank_ratio: s.mean_bank_ratio,
            distinct_causes: s.distinct_causes,
        });
    }

    let t22 = t22_3_optimum(e5.n_len, cfg.m_c, cfg.b).ok();
    Ok(E5Report {
        n_len: e5.n_len,
        m_c: cfg.m_c,
        b: cfg.b,
        bell_n_b: bell_restricted_u128(e5.n_len, cfg.b).ok(),
        k_total_mc: k_total_u128(cfg.m_c, cfg.b).ok(),
        t22_3_nu: t22.map(|v| v.0),
        t22_3_ratio: t22.map(|v| v.2),
        total_c23_4_violations: total_violations,
        rows,
    })
}

// ============================================================================
// E6 : Gram dense P12.3(b), spectre Jacobi exact, invariance & C10.6(iii)
// ============================================================================

/// Rapport spectral exact sur une matrice de Gram dense G = X X^T (P12.3(b)).
#[derive(Debug, Clone)]
pub struct GramReport {
    pub name: String,
    pub m_vectors: usize,
    pub dim: usize,
    pub sym_max_err: f64,
    pub trace: f64,
    pub frobenius_norm: f64,
    pub min_eigenvalue: f64,
    pub max_eigenvalue: f64,
    pub psd_violation: f64,
    pub numerical_rank: usize,
    pub effective_rank: f64,
    pub condition_number: f64,
    pub mean_abs_offdiag_cos: f64,
    pub max_abs_offdiag_cos: f64,
    pub jacobi_converged: bool,
    pub jacobi_sweeps: usize,
    pub eigenvalues_desc: Vec<f64>,
}

/// Calcule exactement G = X X^T (ou X est stocke en lignes, dimension m x dim),
/// ses invariants spectraux (Jacobi symetrique exact) et sa coherence hors diagonale.
pub fn compute_dense_gram_report(
    name: &str,
    rows: &[f64],
    m: usize,
    dim: usize,
    eig_tol: f64,
) -> Result<GramReport, PhisError> {
    if m == 0 || dim == 0 || rows.len() != m * dim {
        return Err(PhisError::InvalidDimension(
            "compute_dense_gram_report dimensions invalides",
        ));
    }
    if !eig_tol.is_finite() || eig_tol < 0.0 {
        return Err(PhisError::InvalidConfig("eig_tol invalide"));
    }

    let mut gram = vec![0.0_f64; m * m];
    let mut norms = vec![0.0_f64; m];
    for i in 0..m {
        let xi = &rows[i * dim..(i + 1) * dim];
        for j in i..m {
            let xj = &rows[j * dim..(j + 1) * dim];
            let mut dot = 0.0_f64;
            for k in 0..dim {
                dot += xi[k] * xj[k];
            }
            gram[i * m + j] = dot;
            gram[j * m + i] = dot;
        }
        norms[i] = gram[i * m + i].max(0.0).sqrt();
    }

    // Verification explicite de symetrie, trace et norme de Frobenius.
    let mut sym_max_err = 0.0_f64;
    let mut trace = 0.0_f64;
    let mut frob2 = 0.0_f64;
    for i in 0..m {
        trace += gram[i * m + i];
        for j in 0..m {
            let e = (gram[i * m + j] - gram[j * m + i]).abs();
            if e > sym_max_err {
                sym_max_err = e;
            }
            let v = gram[i * m + j];
            frob2 += v * v;
        }
    }

    let mut sum_abs_cos = 0.0_f64;
    let mut max_abs_cos = 0.0_f64;
    let mut pair_cnt = 0usize;
    for i in 0..m {
        for j in (i + 1)..m {
            let denom = norms[i] * norms[j];
            let c = if denom > 0.0 {
                (gram[i * m + j] / denom).abs()
            } else {
                0.0
            };
            sum_abs_cos += c;
            if c > max_abs_cos {
                max_abs_cos = c;
            }
            pair_cnt += 1;
        }
    }
    let mean_abs_offdiag_cos = if pair_cnt > 0 {
        sum_abs_cos / (pair_cnt as f64)
    } else {
        0.0
    };

    let (eigenvalues_desc, jacobi_converged, jacobi_sweeps) =
        symmetric_jacobi_eigenvalues(&gram, m, 128)?;
    let max_eig = eigenvalues_desc[0];
    let min_eig = eigenvalues_desc[m - 1];
    let psd_violation = (-min_eig).max(0.0);

    let rank_thresh = eig_tol * max_eig.abs().max(1.0);
    let numerical_rank = eigenvalues_desc
        .iter()
        .filter(|&&lam| lam > rank_thresh)
        .count();

    let pos_sum: f64 = eigenvalues_desc.iter().map(|&lam| lam.max(0.0)).sum();
    let effective_rank = if pos_sum > 0.0 {
        let mut h = 0.0_f64;
        for &lam in &eigenvalues_desc {
            if lam > 0.0 {
                let p = lam / pos_sum;
                h -= p * p.ln();
            }
        }
        h.exp()
    } else {
        0.0
    };

    let condition_number = if min_eig > 0.0 {
        max_eig / min_eig
    } else {
        f64::INFINITY
    };

    Ok(GramReport {
        name: name.to_string(),
        m_vectors: m,
        dim,
        sym_max_err,
        trace,
        frobenius_norm: frob2.sqrt(),
        min_eigenvalue: min_eig,
        max_eigenvalue: max_eig,
        psd_violation,
        numerical_rank,
        effective_rank,
        condition_number,
        mean_abs_offdiag_cos,
        max_abs_offdiag_cos,
        jacobi_converged,
        jacobi_sweeps,
        eigenvalues_desc,
    })
}

/// Decomposition spectrale exacte par rotations de Jacobi cycliques (Golub & Van Loan 8.4.1).
pub fn symmetric_jacobi_eigenvalues(
    sym_a: &[f64],
    m: usize,
    max_sweeps: usize,
) -> Result<(Vec<f64>, bool, usize), PhisError> {
    if sym_a.len() != m * m {
        return Err(PhisError::InvalidDimension("matrice Jacobi non carree"));
    }
    if m == 0 {
        return Ok((Vec::new(), true, 0));
    }
    if m == 1 {
        return Ok((vec![sym_a[0]], true, 0));
    }

    let mut a = vec![0.0_f64; m * m];
    let mut frob2 = 0.0_f64;
    for i in 0..m {
        for j in 0..m {
            let v = 0.5 * (sym_a[i * m + j] + sym_a[j * m + i]);
            if !v.is_finite() {
                return Err(PhisError::NumericalFault("matrice Jacobi contient NaN/Inf"));
            }
            a[i * m + j] = v;
            frob2 += v * v;
        }
    }
    let scale = frob2.sqrt();
    if scale == 0.0 {
        return Ok((vec![0.0_f64; m], true, 0));
    }

    let tol = 1e-13_f64 * scale;
    let mut converged = false;
    let mut sweeps_used = 0usize;

    for sweep in 0..max_sweeps {
        sweeps_used = sweep + 1;
        let mut max_off = 0.0_f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + (-tau).hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for k in 0..m {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * m + p];
                    let akq = a[k * m + q];
                    let nkp = c * akp - s * akq;
                    let nkq = s * akp + c * akq;
                    a[k * m + p] = nkp;
                    a[p * m + k] = nkp;
                    a[k * m + q] = nkq;
                    a[q * m + k] = nkq;
                }
            }
        }
        if max_off <= tol {
            converged = true;
            break;
        }
    }

    let mut eigs: Vec<f64> = (0..m).map(|i| a[i * m + i]).collect();
    eigs.sort_by(|x, y| y.total_cmp(x));
    Ok((eigs, converged, sweeps_used))
}

#[derive(Debug, Clone)]
pub struct E6Config {
    pub n_len: usize,
    pub m_vectors: usize,
    pub head_idx: usize,
    pub tau_mold: f64,
    pub eig_tol: f64,
    pub leaf_dist: LeafDistribution,
    pub seed: u64,
}

impl E6Config {
    pub fn default_suite(n_len: usize) -> Self {
        Self {
            n_len,
            m_vectors: 16,
            head_idx: 0,
            tau_mold: 0.1,
            eig_tol: 1e-9,
            leaf_dist: LeafDistribution::UniformLeaves,
            seed: 2026_06,
        }
    }
}

#[derive(Debug, Clone)]
pub struct E6Report {
    pub gram_rel_flat: GramReport,
    pub gram_h_bar: GramReport,
    pub alphabet_perm_max_diff: f64,
    pub alphabet_perm_violations: usize,
    pub reflexive_abduced_count: usize,
    pub reflexive_abduced_loss_mean: f64,
    pub reflexive_abduced_exact_rate: f64,
    pub reflexive_identity_count: usize,
    pub reflexive_identity_loss_mean: f64,
    pub reflexive_identity_exact_rate: f64,
}

pub fn run_e6_gram_and_invariants(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    e6: &E6Config,
) -> Result<E6Report, PhisError> {
    if e6.m_vectors == 0 || e6.n_len == 0 {
        return Err(PhisError::InvalidConfig(
            "E6 exige m_vectors >= 1 et n_len >= 1",
        ));
    }
    let sampler = LeafSampler::new(e6.n_len, cfg.b, e6.leaf_dist)?;
    let mut rng = Rng::new(e6.seed);
    let n = e6.n_len;
    let d = cfg.d;
    let n_params = theta_len_from_layout(layout);
    let coords = build_eff_coords(n);
    let mask_eff = vec![1.0_f64; n];

    let mut rel_rows = Vec::with_capacity(e6.m_vectors * n * n);
    let mut hbar_rows = Vec::with_capacity(e6.m_vectors * d);

    let mut perm_max_diff = 0.0_f64;
    let mut perm_violations = 0usize;

    let mut refl_abd_cnt = 0usize;
    let mut refl_abd_loss = 0.0_f64;
    let mut refl_abd_ok = 0usize;
    let mut refl_id_cnt = 0usize;
    let mut refl_id_loss = 0.0_f64;
    let mut refl_id_ok = 0usize;
    let mut dummy_grad = vec![0.0_f64; n_params];

    for _ in 0..e6.m_vectors {
        let eff_raw = sampler.sample_permuted(&mut rng)?;
        let eff_canon = canonicalize_bytes(&eff_raw);
        let perm = rng.random_perm(cfg.b);
        let eff_perm_raw: Vec<u8> = eff_canon.iter().map(|&v| perm[v as usize] as u8).collect();
        let eff_perm_canon = canonicalize_bytes(&eff_perm_raw);

        let (r_u8, r_f64) = build_equiv_relation(&eff_canon)?;
        let (_, r_perm_f64) = build_equiv_relation(&eff_perm_canon)?;
        rel_rows.extend_from_slice(&r_f64);

        let h_eff =
            trunk_forward_cached(cfg, layout, theta, &r_f64, &coords, &mask_eff, Role::Eff)?;
        let obs = obs_lat_forward(cfg, layout, theta, &h_eff.output, &r_f64, n, e6.head_idx);
        hbar_rows.extend_from_slice(&obs.h_bar);

        // Test exact d'invariance par permutation d'alphabet (L2.2).
        let h_perm = trunk_forward_cached(
            cfg,
            layout,
            theta,
            &r_perm_f64,
            &coords,
            &mask_eff,
            Role::Eff,
        )?;
        let mut local_diff = 0.0_f64;
        for i in 0..h_eff.output.len() {
            let e = (h_eff.output[i] - h_perm.output[i]).abs();
            if e > local_diff {
                local_diff = e;
            }
        }
        if local_diff > perm_max_diff {
            perm_max_diff = local_diff;
        }
        if local_diff > 1e-12 || eff_canon != eff_perm_canon {
            perm_violations += 1;
        }

        // Coherence reflexive C10.6(iii) : temoin abduit si exact.
        let g = greedy_abduction_eval(cfg, layout, theta, &eff_canon, e6.head_idx, e6.tau_mold)?;
        if g.exact_pass {
            if let (Some(rc), Some(mu)) = (&g.r_c_u8, &g.mu_hard) {
                let (rl, ok) = reflexive_coherence_step(
                    cfg,
                    layout,
                    theta,
                    rc,
                    g.n_c,
                    mu,
                    n,
                    e6.tau_mold,
                    0.0,
                    &mut dummy_grad,
                )?;
                refl_abd_cnt += 1;
                refl_abd_loss += rl;
                if ok {
                    refl_abd_ok += 1;
                }
            }
        }

        // Coherence reflexive C10.6(iii) : temoin identite (etiquete explicitement).
        if n <= cfg.m_c {
            let mu_id: Vec<usize> = (0..n).collect();
            let (rl, ok) = reflexive_coherence_step(
                cfg,
                layout,
                theta,
                &r_u8,
                n,
                &mu_id,
                n,
                e6.tau_mold,
                0.0,
                &mut dummy_grad,
            )?;
            refl_id_cnt += 1;
            refl_id_loss += rl;
            if ok {
                refl_id_ok += 1;
            }
        }
    }

    let gram_rel_flat =
        compute_dense_gram_report("gram_rel_flat", &rel_rows, e6.m_vectors, n * n, e6.eig_tol)?;
    let gram_h_bar =
        compute_dense_gram_report("gram_h_bar", &hbar_rows, e6.m_vectors, d, e6.eig_tol)?;

    Ok(E6Report {
        gram_rel_flat,
        gram_h_bar,
        alphabet_perm_max_diff: perm_max_diff,
        alphabet_perm_violations: perm_violations,
        reflexive_abduced_count: refl_abd_cnt,
        reflexive_abduced_loss_mean: if refl_abd_cnt > 0 {
            refl_abd_loss / (refl_abd_cnt as f64)
        } else {
            f64::NAN
        },
        reflexive_abduced_exact_rate: if refl_abd_cnt > 0 {
            (refl_abd_ok as f64) / (refl_abd_cnt as f64)
        } else {
            f64::NAN
        },
        reflexive_identity_count: refl_id_cnt,
        reflexive_identity_loss_mean: if refl_id_cnt > 0 {
            refl_id_loss / (refl_id_cnt as f64)
        } else {
            f64::NAN
        },
        reflexive_identity_exact_rate: if refl_id_cnt > 0 {
            (refl_id_ok as f64) / (refl_id_cnt as f64)
        } else {
            f64::NAN
        },
    })
}

// ============================================================================
// E7 : Profilage des couts P27.1-P27.2 (wall-clock, OLS log-log, FLOPs)
// ============================================================================

/// Estimation analytique du nombre de FLOPs (1 MAC = 2 FLOPs) d'apres les boucles exactes d'autodiff.rs.
#[derive(Debug, Clone, Copy)]
pub struct AnalyticalFlops {
    pub trunk_fwd_flops: u64,
    pub obs_lat_fwd_flops: u64,
    pub soft_mold_fwd_flops: u64,
    pub gram_rel_flops: u64,
    pub gram_rel_bytes: u64,
}

pub fn analytical_flops(cfg: &ModelConfig, n_eff: usize, n_slots: usize, m_gram: usize) -> AnalyticalFlops {
    let n = n_eff as u64;
    let nc = n_slots as u64;
    let d = cfg.d as u64;
    let d_ff = cfg.d_ff as u64;
    let d_phi = cfg.d_phi as u64;
    let l = cfg.layers as u64;
    let m = m_gram as u64;

    let h0 = n * n + 2 * n * d + if cfg.flags.w_phi_zero { 0 } else { 2 * n * d_phi * d };
    let spatial = if cfg.flags.w_phi_zero {
        3 * n * n * d_phi
    } else {
        2 * n * d_phi * d_phi + 2 * n * n * d_phi
    };
    let per_layer = 6 * n * d * d + spatial + 4 * n * n * d + 6 * n * d + 4 * n * d * d_ff;
    let trunk_fwd_flops = h0 + l * per_layer;

    let obs_lat_fwd_flops =
        4 * n * d * d + 2 * n * n * d + 2 * d * (cfg.n_bar as u64 + 1) + 2 * (cfg.n_bar as u64) * d * (cfg.lambda_bar as u64);

    let soft_mold_fwd_flops =
        2 * nc * d * d + 2 * n * d_phi * d + 2 * n * d * d + 2 * n * nc * d + 2 * n * nc * nc + 2 * n * n * nc;

    let gram_rel_flops = 2 * m * m * n * n;
    let gram_rel_bytes = (m * m * 8) as u64;

    AnalyticalFlops {
        trunk_fwd_flops,
        obs_lat_fwd_flops,
        soft_mold_fwd_flops,
        gram_rel_flops,
        gram_rel_bytes,
    }
}

#[derive(Debug, Clone)]
pub struct E7Config {
    pub lengths: Vec<usize>,
    pub warmup_runs: usize,
    pub timed_runs: usize,
    pub gram_m: usize,
    pub head_idx: usize,
    pub tau_mold: f64,
    pub seed: u64,
}

impl E7Config {
    pub fn default_suite(lengths: Vec<usize>) -> Self {
        Self {
            lengths,
            warmup_runs: 2,
            timed_runs: 9,
            gram_m: 8,
            head_idx: 0,
            tau_mold: 0.2,
            seed: 2026_07,
        }
    }
}

#[derive(Debug, Clone)]
pub struct E7LengthRow {
    pub n_len: usize,
    pub n_slots_bench: usize,
    pub trunk_fwd_ms: SummaryStats,
    pub obs_lat_fwd_ms: SummaryStats,
    pub mold_fwd_ms: SummaryStats,
    pub full_fwd_bwd_ms: SummaryStats,
    pub gram_rel_ms: SummaryStats,
    pub flops: AnalyticalFlops,
}

#[derive(Debug, Clone)]
pub struct E7Report {
    pub rows: Vec<E7LengthRow>,
    pub ols_trunk_fwd: Option<LogLogFit>,
    pub ols_mold_fwd: Option<LogLogFit>,
    pub ols_full_fwd_bwd: Option<LogLogFit>,
    pub ols_gram_rel: Option<LogLogFit>,
}

pub fn run_e7_profiling(
    cfg: &ModelConfig,
    layout: &ThetaLayout,
    theta: &[f64],
    e7: &E7Config,
) -> Result<E7Report, PhisError> {
    if e7.lengths.is_empty() || e7.timed_runs == 0 || e7.gram_m == 0 {
        return Err(PhisError::InvalidConfig(
            "E7 exige lengths non vide, timed_runs >= 1 et gram_m >= 1",
        ));
    }
    let n_params = theta_len_from_layout(layout);
    let mut rng = Rng::new(e7.seed);
    let mut rows = Vec::with_capacity(e7.lengths.len());

    for &n in &e7.lengths {
        let sampler = LeafSampler::new(n, cfg.b, LeafDistribution::UniformLeaves)?;
        let eff = sampler.sample_canonical(&mut rng)?;
        let (_, r_f64) = build_equiv_relation(&eff)?;
        let coords = build_eff_coords(n);
        let mask_eff = vec![1.0_f64; n];

        let n_slots = n.min(cfg.m_c).max(1);
        let cause_coords: Vec<(usize, usize)> = (1..=n_slots).map(|t| (1, t)).collect();
        let mask_c = vec![1.0_f64; n_slots];
        let mut r_c = vec![0.0_f64; n_slots * n_slots];
        for i in 0..n_slots {
            for j in 0..n_slots {
                r_c[i * n_slots + j] = r_f64[i * n + j];
            }
        }

        let mut gram_rows = Vec::with_capacity(e7.gram_m * n * n);
        for _ in 0..e7.gram_m {
            let e = sampler.sample_canonical(&mut rng)?;
            let (_, re) = build_equiv_relation(&e)?;
            gram_rows.extend_from_slice(&re);
        }

        let mut d_psi_unit = vec![1.0_f64 / ((n * n) as f64); n * n];
        if d_psi_unit.len() != n * n {
            d_psi_unit.resize(n * n, 0.0);
        }
        let d_n_unit = vec![1.0_f64 / ((cfg.n_bar + 1) as f64); cfg.n_bar + 1];
        let d_z_unit = vec![1.0_f64 / ((cfg.n_bar * cfg.lambda_bar).max(1) as f64); cfg.n_bar * cfg.lambda_bar];
        let mut g_buf = vec![0.0_f64; n_params];

        // Warmup non chronometre.
        for _ in 0..e7.warmup_runs {
            let h_eff = trunk_forward_cached(cfg, layout, theta, &r_f64, &coords, &mask_eff, Role::Eff)?;
            let obs = obs_lat_forward(cfg, layout, theta, &h_eff.output, &r_f64, n, e7.head_idx);
            let h_c = trunk_forward_cached(cfg, layout, theta, &r_c, &cause_coords, &mask_c, Role::Cau)?;
            let eval = soft_mold_forward(cfg, layout, theta, &h_c.output, &r_c, &mask_c, n_slots, &r_f64, &coords, e7.tau_mold)?;
            std::hint::black_box((obs.h_bar[0], eval.d_tau));
        }

        let mut t_trunk = Vec::with_capacity(e7.timed_runs);
        let mut t_obs = Vec::with_capacity(e7.timed_runs);
        let mut t_mold = Vec::with_capacity(e7.timed_runs);
        let mut t_full = Vec::with_capacity(e7.timed_runs);
        let mut t_gram = Vec::with_capacity(e7.timed_runs);

        for _ in 0..e7.timed_runs {
            g_buf.fill(0.0);
            let ts_full = Instant::now();

            let ts = Instant::now();
            let h_eff = trunk_forward_cached(cfg, layout, theta, &r_f64, &coords, &mask_eff, Role::Eff)?;
            t_trunk.push(ts.elapsed().as_secs_f64() * 1e3);

            let ts = Instant::now();
            let obs = obs_lat_forward(cfg, layout, theta, &h_eff.output, &r_f64, n, e7.head_idx);
            t_obs.push(ts.elapsed().as_secs_f64() * 1e3);

            let h_c = trunk_forward_cached(cfg, layout, theta, &r_c, &cause_coords, &mask_c, Role::Cau)?;
            let ts = Instant::now();
            let eval = soft_mold_forward(cfg, layout, theta, &h_c.output, &r_c, &mask_c, n_slots, &r_f64, &coords, e7.tau_mold)?;
            t_mold.push(ts.elapsed().as_secs_f64() * 1e3);

            let (d_h_c, _, _) = soft_mold_backward(cfg, layout, theta, &h_c.output, &eval, 1.0, &mut g_buf);
            let _ = trunk_backward(cfg, layout, theta, &h_c, &d_h_c, &mut g_buf);
            let d_h_eff = obs_lat_backward(
                cfg,
                layout,
                theta,
                &h_eff.output,
                &r_f64,
                &obs,
                e7.head_idx,
                &d_psi_unit,
                &d_n_unit,
                &d_z_unit,
                &mut g_buf,
            );
            let _ = trunk_backward(cfg, layout, theta, &h_eff, &d_h_eff, &mut g_buf);
            t_full.push(ts_full.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(&g_buf);

            let ts = Instant::now();
            let gr = compute_dense_gram_report("gram_rel_e7", &gram_rows, e7.gram_m, n * n, 1e-9)?;
            t_gram.push(ts.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(gr.trace);
        }

        rows.push(E7LengthRow {
            n_len: n,
            n_slots_bench: n_slots,
            trunk_fwd_ms: SummaryStats::from_samples(&t_trunk)?,
            obs_lat_fwd_ms: SummaryStats::from_samples(&t_obs)?,
            mold_fwd_ms: SummaryStats::from_samples(&t_mold)?,
            full_fwd_bwd_ms: SummaryStats::from_samples(&t_full)?,
            gram_rel_ms: SummaryStats::from_samples(&t_gram)?,
            flops: analytical_flops(cfg, n, n_slots, e7.gram_m),
        });
    }

    let xs: Vec<f64> = rows.iter().map(|r| r.n_len as f64).collect();
    let fit_or_none = |ys: Vec<f64>| -> Option<LogLogFit> {
        if xs.len() >= 2 && ys.iter().all(|&y| y > 0.0 && y.is_finite()) {
            ols_log_log(&xs, &ys).ok()
        } else {
            None
        }
    };

    let ols_trunk_fwd = fit_or_none(rows.iter().map(|r| r.trunk_fwd_ms.median).collect());
    let ols_mold_fwd = fit_or_none(rows.iter().map(|r| r.mold_fwd_ms.median).collect());
    let ols_full_fwd_bwd = fit_or_none(rows.iter().map(|r| r.full_fwd_bwd_ms.median).collect());
    let ols_gram_rel = fit_or_none(rows.iter().map(|r| r.gram_rel_ms.median).collect());

    Ok(E7Report {
        rows,
        ols_trunk_fwd,
        ols_mold_fwd,
        ols_full_fwd_bwd,
        ols_gram_rel,
    })
}

// ============================================================================
// Rapport global Lot 6 (texte lisible + JSON strict sans dependance externe)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Lot6Report {
    pub e2: Option<E2Report>,
    pub e3: Option<E3Report>,
    pub e4: Option<E4Report>,
    pub e5: Option<E5Report>,
    pub e6: Option<E6Report>,
    pub e7: Option<E7Report>,
}

pub fn format_lot6_report_text(rep: &Lot6Report) -> String {
    let mut s = String::new();
    s.push_str("=== Rapport Phisharp Lot 6 (E2-E7) ===\n");

    if let Some(e2) = &rep.e2 {
        s.push_str(&format!("\n[E2] N={} batch={} estimateurs\n", e2.n_len, e2.batch_size));
        for e in &e2.entries {
            s.push_str(&format!(
                "  {:<22} trials={} ||g||={:.4e} var_tot={:.4e} (trunk={:.3e} obs={:.3e} lat={:.3e} mold={:.3e}) snr={:.4e} rew={:.3} d_tau={:.3} cert={:.3} ms_med={:.3} [iqr={:.3} min={:.3} max={:.3}]\n",
                e.name, e.n_trials, e.mean_grad_norm, e.var_total,
                e.var_trunk, e.var_obs, e.var_lat, e.var_mold, e.snr_total,
                e.mean_reward, e.mean_d_tau, e.certified_rate,
                e.time_ms.median, e.time_ms.iqr, e.time_ms.min, e.time_ms.max
            ));
        }
    }

    if let Some(e3) = &rep.e3 {
        s.push_str("\n[E3] Extrapolation taille x famille\n");
        for c in &e3.cells {
            let ceil = c
                .summary
                .t22_3_ratio
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "NA".to_string());
            s.push_str(&format!(
                "  {:<16} N={:<3} exact={:.3} cert={:.3} d_tau={:.3} obs_ok={:.3} bank_ok={:.3} t22_3={}\n",
                c.family, c.n_len, c.summary.exact_rate, c.summary.certified_rate,
                c.summary.mean_d_tau, c.summary.obs_valid_rate, c.summary.bank_ok_rate, ceil
            ));
        }
    }

    if let Some(e4) = &rep.e4 {
        s.push_str(&format!("\n[E4] Lois de feuilles N={} b={}\n", e4.n_len, e4.b));
        for e in &e4.entries {
            let th = e
                .t24_1c_theory_injective
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "-".to_string());
            s.push_str(&format!(
                "  {:<16} exact_u128={:?} blocks={:.2} inj_emp={:.3} inj_T24.1c={} exact={:.3} cert={:.3} d_tau={:.3}\n",
                e.distribution, e.exact_u128_sampler, e.mean_blocks, e.emp_injective_rate, th,
                e.summary.exact_rate, e.summary.certified_rate, e.summary.mean_d_tau
            ));
        }
    }

    if let Some(e5) = &rep.e5 {
        s.push_str(&format!(
            "\n[E5] Balayage tau N={} M_c={} b={} viol_C23.4={} t22_3_ratio={:?}\n",
            e5.n_len, e5.m_c, e5.b, e5.total_c23_4_violations, e5.t22_3_ratio
        ));
        for r in &e5.rows {
            s.push_str(&format!(
                "  tau={:<7.4} cert={:.3} p23_3={:.3} exact={:.3} viol={} d_tau={:.3} eta={:.3} margin_min={:.3} bank_sat={:.3} causes={}\n",
                r.tau, r.certified_rate, r.p23_3_ready_rate, r.exact_rate, r.c23_4_violations,
                r.mean_d_tau, r.mean_eta_tau, r.min_margin_global, r.bank_sat_rate, r.distinct_causes
            ));
        }
    }

    if let Some(e6) = &rep.e6 {
        s.push_str("\n[E6] Gram dense P12.3(b), invariance & C10.6(iii)\n");
        for g in [&e6.gram_rel_flat, &e6.gram_h_bar] {
            s.push_str(&format!(
                "  {:<14} {}x{} dim={} sym_err={:.2e} tr={:.4} frob={:.4} lmin={:.3e} lmax={:.3e} psd_viol={:.2e} rk={} eff_rk={:.2} cond={:.3e} cos_mean={:.3} cos_max={:.3} jacobi_ok={} sweeps={}\n",
                g.name, g.m_vectors, g.m_vectors, g.dim, g.sym_max_err, g.trace, g.frobenius_norm,
                g.min_eigenvalue, g.max_eigenvalue, g.psd_violation, g.numerical_rank,
                g.effective_rank, g.condition_number, g.mean_abs_offdiag_cos, g.max_abs_offdiag_cos,
                g.jacobi_converged, g.jacobi_sweeps
            ));
        }
        s.push_str(&format!(
            "  perm_max_diff={:.3e} perm_viol={} refl_abd(n={}, ce={:.4}, ok={:.3}) refl_id(n={}, ce={:.4}, ok={:.3})\n",
            e6.alphabet_perm_max_diff, e6.alphabet_perm_violations,
            e6.reflexive_abduced_count, e6.reflexive_abduced_loss_mean, e6.reflexive_abduced_exact_rate,
            e6.reflexive_identity_count, e6.reflexive_identity_loss_mean, e6.reflexive_identity_exact_rate
        ));
    }

    if let Some(e7) = &rep.e7 {
        s.push_str("\n[E7] Profilage P27.1-P27.2 (ms : mediane [iqr ; min..max])\n");
        for r in &e7.rows {
            s.push_str(&format!(
                "  N={:<3} Nc={:<3} trunk={:.3}[{:.3};{:.3}..{:.3}] obs={:.3} mold={:.3} full={:.3}[{:.3}] gram={:.3} flops_full~{}\n",
                r.n_len, r.n_slots_bench,
                r.trunk_fwd_ms.median, r.trunk_fwd_ms.iqr, r.trunk_fwd_ms.min, r.trunk_fwd_ms.max,
                r.obs_lat_fwd_ms.median, r.mold_fwd_ms.median,
                r.full_fwd_bwd_ms.median, r.full_fwd_bwd_ms.iqr, r.gram_rel_ms.median,
                r.flops.trunk_fwd_flops + r.flops.obs_lat_fwd_flops + r.flops.soft_mold_fwd_flops
            ));
        }
        let fmt_fit = |lbl: &str, f: &Option<LogLogFit>| {
            if let Some(fit) = f {
                format!("  OLS {lbl:<14} slope={:.3} se={:.3} r2={:.4}\n", fit.slope, fit.slope_se, fit.r2)
            } else {
                format!("  OLS {lbl:<14} NA\n")
            }
        };
        s.push_str(&fmt_fit("trunk_fwd", &e7.ols_trunk_fwd));
        s.push_str(&fmt_fit("mold_fwd", &e7.ols_mold_fwd));
        s.push_str(&fmt_fit("full_fwd_bwd", &e7.ols_full_fwd_bwd));
        s.push_str(&fmt_fit("gram_rel", &e7.ols_gram_rel));
    }
    s
}

pub fn format_lot6_report_json(rep: &Lot6Report) -> String {
    let mut parts = Vec::new();

    if let Some(e2) = &rep.e2 {
        let items: Vec<String> = e2
            .entries
            .iter()
            .map(|e| {
                format!(
                    "{{\"name\":{},\"n_trials\":{},\"mean_grad_norm\":{},\"var_trunk\":{},\"var_obs\":{},\"var_lat\":{},\"var_mold\":{},\"var_total\":{},\"snr_total\":{},\"mean_reward\":{},\"mean_d_tau\":{},\"certified_rate\":{},\"time_ms\":{}}}",
                    json_str(&e.name), e.n_trials, json_f64(e.mean_grad_norm),
                    json_f64(e.var_trunk), json_f64(e.var_obs), json_f64(e.var_lat),
                    json_f64(e.var_mold), json_f64(e.var_total), json_f64(e.snr_total),
                    json_f64(e.mean_reward), json_f64(e.mean_d_tau), json_f64(e.certified_rate),
                    json_stats(&e.time_ms)
                )
            })
            .collect();
        parts.push(format!(
            "\"e2\":{{\"n_len\":{},\"batch_size\":{},\"entries\":[{}]}}",
            e2.n_len, e2.batch_size, items.join(",")
        ));
    }

    if let Some(e3) = &rep.e3 {
        let items: Vec<String> = e3
            .cells
            .iter()
            .map(|c| {
                format!(
                    "{{\"family\":{},\"n_len\":{},\"exact_rate\":{},\"certified_rate\":{},\"mean_d_tau\":{},\"obs_valid_rate\":{},\"bank_ok_rate\":{},\"dec_ok_rate\":{},\"t22_3_ratio\":{}}}",
                    json_str(&c.family), c.n_len,
                    json_f64(c.summary.exact_rate), json_f64(c.summary.certified_rate),
                    json_f64(c.summary.mean_d_tau), json_f64(c.summary.obs_valid_rate),
                    json_f64(c.summary.bank_ok_rate), json_f64(c.summary.dec_ok_rate),
                    json_opt_f64(c.summary.t22_3_ratio)
                )
            })
            .collect();
        parts.push(format!("\"e3\":{{\"cells\":[{}]}}", items.join(",")));
    }

    if let Some(e4) = &rep.e4 {
        let items: Vec<String> = e4
            .entries
            .iter()
            .map(|e| {
                let ex = e.exact_u128_sampler.map(|b| if b { "true" } else { "false" }).unwrap_or("null");
                format!(
                    "{{\"distribution\":{},\"exact_u128_sampler\":{},\"mean_blocks\":{},\"emp_injective_rate\":{},\"t24_1c_theory_injective\":{},\"exact_rate\":{},\"certified_rate\":{},\"mean_d_tau\":{}}}",
                    json_str(&e.distribution), ex, json_f64(e.mean_blocks),
                    json_f64(e.emp_injective_rate), json_opt_f64(e.t24_1c_theory_injective),
                    json_f64(e.summary.exact_rate), json_f64(e.summary.certified_rate),
                    json_f64(e.summary.mean_d_tau)
                )
            })
            .collect();
        parts.push(format!(
            "\"e4\":{{\"n_len\":{},\"b\":{},\"entries\":[{}]}}",
            e4.n_len, e4.b, items.join(",")
        ));
    }

    if let Some(e5) = &rep.e5 {
        let rows: Vec<String> = e5
            .rows
            .iter()
            .map(|r| {
                format!(
                    "{{\"tau\":{},\"certified_rate\":{},\"p23_3_ready_rate\":{},\"exact_rate\":{},\"c23_4_violations\":{},\"mean_d_tau\":{},\"mean_eta_tau\":{},\"min_margin_global\":{},\"bank_sat_rate\":{},\"mean_bank_ratio\":{},\"distinct_causes\":{}}}",
                    json_f64(r.tau), json_f64(r.certified_rate), json_f64(r.p23_3_ready_rate),
                    json_f64(r.exact_rate), r.c23_4_violations, json_f64(r.mean_d_tau),
                    json_f64(r.mean_eta_tau), json_f64(r.min_margin_global),
                    json_f64(r.bank_sat_rate), json_f64(r.mean_bank_ratio), r.distinct_causes
                )
            })
            .collect();
        parts.push(format!(
            "\"e5\":{{\"n_len\":{},\"m_c\":{},\"b\":{},\"total_c23_4_violations\":{},\"t22_3_ratio\":{},\"rows\":[{}]}}",
            e5.n_len, e5.m_c, e5.b, e5.total_c23_4_violations,
            json_opt_f64(e5.t22_3_ratio), rows.join(",")
        ));
    }

    if let Some(e6) = &rep.e6 {
        parts.push(format!(
            "\"e6\":{{\"gram_rel_flat\":{},\"gram_h_bar\":{},\"alphabet_perm_max_diff\":{},\"alphabet_perm_violations\":{},\"reflexive_abduced_count\":{},\"reflexive_abduced_loss_mean\":{},\"reflexive_abduced_exact_rate\":{},\"reflexive_identity_count\":{},\"reflexive_identity_loss_mean\":{},\"reflexive_identity_exact_rate\":{}}}",
            json_gram(&e6.gram_rel_flat), json_gram(&e6.gram_h_bar),
            json_f64(e6.alphabet_perm_max_diff), e6.alphabet_perm_violations,
            e6.reflexive_abduced_count, json_f64(e6.reflexive_abduced_loss_mean),
            json_f64(e6.reflexive_abduced_exact_rate), e6.reflexive_identity_count,
            json_f64(e6.reflexive_identity_loss_mean), json_f64(e6.reflexive_identity_exact_rate)
        ));
    }

    if let Some(e7) = &rep.e7 {
        let rows: Vec<String> = e7
            .rows
            .iter()
            .map(|r| {
                format!(
                    "{{\"n_len\":{},\"n_slots_bench\":{},\"trunk_fwd_ms\":{},\"obs_lat_fwd_ms\":{},\"mold_fwd_ms\":{},\"full_fwd_bwd_ms\":{},\"gram_rel_ms\":{},\"trunk_fwd_flops\":{},\"obs_lat_fwd_flops\":{},\"soft_mold_fwd_flops\":{},\"gram_rel_flops\":{},\"gram_rel_bytes\":{}}}",
                    r.n_len, r.n_slots_bench, json_stats(&r.trunk_fwd_ms),
                    json_stats(&r.obs_lat_fwd_ms), json_stats(&r.mold_fwd_ms),
                    json_stats(&r.full_fwd_bwd_ms), json_stats(&r.gram_rel_ms),
                    r.flops.trunk_fwd_flops, r.flops.obs_lat_fwd_flops,
                    r.flops.soft_mold_fwd_flops, r.flops.gram_rel_flops, r.flops.gram_rel_bytes
                )
            })
            .collect();
        parts.push(format!(
            "\"e7\":{{\"rows\":[{}],\"ols_trunk_fwd\":{},\"ols_mold_fwd\":{},\"ols_full_fwd_bwd\":{},\"ols_gram_rel\":{}}}",
            rows.join(","),
            json_fit(&e7.ols_trunk_fwd), json_fit(&e7.ols_mold_fwd),
            json_fit(&e7.ols_full_fwd_bwd), json_fit(&e7.ols_gram_rel)
        ));
    }

    format!("{{{}}}", parts.join(","))
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.12e}")
    } else {
        "null".to_string()
    }
}

fn json_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) => json_f64(x),
        None => "null".to_string(),
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_stats(st: &SummaryStats) -> String {
    format!(
        "{{\"count\":{},\"mean\":{},\"std\":{},\"min\":{},\"q1\":{},\"median\":{},\"q3\":{},\"iqr\":{},\"max\":{}}}",
        st.count, json_f64(st.mean), json_f64(st.std_sample),
        json_f64(st.min), json_f64(st.q1), json_f64(st.median),
        json_f64(st.q3), json_f64(st.iqr), json_f64(st.max)
    )
}

fn json_gram(g: &GramReport) -> String {
    format!(
        "{{\"name\":{},\"m\":{},\"dim\":{},\"sym_max_err\":{},\"trace\":{},\"frobenius_norm\":{},\"min_eig\":{},\"max_eig\":{},\"psd_violation\":{},\"numerical_rank\":{},\"effective_rank\":{},\"condition_number\":{},\"mean_abs_offdiag_cos\":{},\"max_abs_offdiag_cos\":{},\"jacobi_converged\":{},\"jacobi_sweeps\":{}}}",
        json_str(&g.name), g.m_vectors, g.dim, json_f64(g.sym_max_err),
        json_f64(g.trace), json_f64(g.frobenius_norm),
        json_f64(g.min_eigenvalue), json_f64(g.max_eigenvalue),
        json_f64(g.psd_violation), g.numerical_rank, json_f64(g.effective_rank),
        json_f64(g.condition_number), json_f64(g.mean_abs_offdiag_cos),
        json_f64(g.max_abs_offdiag_cos),
        if g.jacobi_converged { "true" } else { "false" },
        g.jacobi_sweeps
    )
}

fn json_fit(f: &Option<LogLogFit>) -> String {
    match f {
        Some(fit) => format!(
            "{{\"slope\":{},\"intercept\":{},\"r2\":{},\"slope_se\":{}}}",
            json_f64(fit.slope), json_f64(fit.intercept),
            json_f64(fit.r2), json_f64(fit.slope_se)
        ),
        None => "null".to_string(),
    }
}