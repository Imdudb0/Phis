//! ModelConfig, flat parameter layout Theta matching P15.4(d) (+ optional 2Ld for LN affine),
//! and deterministic orthogonal key generation.

use crate::phi::{DTypeMoule, PhiSpec, SlidingMode};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyMode {
    Identity = 0,
    Orthogonal = 1,
}

impl KeyMode {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Identity),
            1 => Ok(Self::Orthogonal),
            _ => Err(format!("invalid key_mode flag: {v}")),
        }
    }
}

/// Explicit LN epsilon used across forward and backward passes (not stored in .phis v1).
pub const LN_EPS_F32: f32 = 1e-5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelConfig {
    pub phi: PhiSpec,
    pub d: usize,
    pub d_ff: usize,
    pub layers: usize,
    pub heads: usize,
    pub n_bar: usize,
    pub lambda_bar: usize,
    pub ln_affine: bool,
    pub obs_gate: bool,
    pub sliding_mode: SlidingMode,
    pub dtype_moule: DTypeMoule,
    pub d1: usize,
    pub d2: usize,
    pub m_c_inf: usize,
    pub fold_1d: bool,
    pub key_mode: KeyMode,
}

impl ModelConfig {
    pub fn p24_2_default() -> Self {
        Self {
            phi: PhiSpec::phi_16(),
            d: 64,
            d_ff: 256,
            layers: 6,
            heads: 8,
            n_bar: 2,
            lambda_bar: 2,
            ln_affine: false,
            obs_gate: true,
            sliding_mode: SlidingMode::Anchored,
            dtype_moule: DTypeMoule::F32,
            d1: 64,
            d2: 64,
            m_c_inf: 256,
            fold_1d: true,
            key_mode: KeyMode::Identity,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.d == 0 || self.d_ff == 0 || self.layers == 0 || self.heads == 0 {
            return Err("d, d_ff, layers, heads must all be >= 1".to_string());
        }
        if self.n_bar > 0 && self.lambda_bar == 0 {
            return Err("lambda_bar must be >= 1 when n_bar > 0".to_string());
        }
        if self.d1 == 0 || self.d2 == 0 || self.m_c_inf == 0 {
            return Err("d1, d2, m_c_inf must all be >= 1".to_string());
        }
        Ok(())
    }

    /// Exact P15.4(d) count, plus 2*L*d when ln_affine == true (§27.3).
    pub fn param_count(&self) -> usize {
        let dp = self.phi.dim();
        let d = self.d;
        let dff = self.d_ff;
        let l = self.layers;
        let b = self.heads;
        let nb = self.n_bar;
        let lb = self.lambda_bar;
        let base = 2 * dp * d
            + 3 * d
            + 4 * d * d
            + 1
            + b * d
            + d * (nb + 1)
            + nb * lb * d
            + l * (3 * d * d + 2 + dp * dp + 2 * d * dff + dff + d);
        if self.ln_affine {
            base + 2 * l * d
        } else {
            base
        }
    }

    /// Effective 1D capacity kappa_L under C18 (axis j) and C9 (folding).
    pub fn capacity_1d(&self) -> usize {
        if self.fold_1d {
            self.d1.saturating_mul(self.d2)
        } else {
            self.d2
        }
    }
}

#[derive(Clone, Debug)]
pub struct LayerOffsets {
    pub w_q: usize,
    pub w_k: usize,
    pub w_v: usize,
    pub beta_0: usize,
    pub beta_1: usize,
    pub gamma: usize,
    pub w_1: usize,
    pub c_1: usize,
    pub w_2: usize,
    pub c_2: usize,
    pub ln_gamma: Option<usize>,
    pub ln_beta: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct ThetaOffsets {
    pub w_phi: usize,
    pub w_c: usize,
    pub rho_eff: usize,
    pub rho_cau: usize,
    pub w_q_psi: usize,
    pub w_k_psi: usize,
    pub beta_psi: usize,
    pub e_h: usize,
    pub w_n: usize,
    pub w_z: usize,
    pub w_t: usize,
    pub w_q_d: usize,
    pub w_k_d: usize,
    pub layers: Vec<LayerOffsets>,
    pub total: usize,
}

impl ThetaOffsets {
    pub fn from_config(cfg: &ModelConfig) -> Self {
        let dp = cfg.phi.dim();
        let d = cfg.d;
        let dff = cfg.d_ff;
        let mut cur = 0usize;

        let mut take = |len: usize| -> usize {
            let start = cur;
            cur += len;
            start
        };

        let w_phi = take(dp * d);
        let w_c = take(d);
        let rho_eff = take(d);
        let rho_cau = take(d);
        let w_q_psi = take(d * d);
        let w_k_psi = take(d * d);
        let beta_psi = take(1);
        let e_h = take(cfg.heads * d);
        let w_n = take(d * (cfg.n_bar + 1));
        let w_z = take(cfg.n_bar * d * cfg.lambda_bar);
        let w_t = take(dp * d);
        let w_q_d = take(d * d);
        let w_k_d = take(d * d);

        let mut layers = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            let w_q = take(d * d);
            let w_k = take(d * d);
            let w_v = take(d * d);
            let beta_0 = take(1);
            let beta_1 = take(1);
            let gamma = take(dp * dp);
            let w_1 = take(d * dff);
            let c_1 = take(dff);
            let w_2 = take(dff * d);
            let c_2 = take(d);
            let (ln_gamma, ln_beta) = if cfg.ln_affine {
                (Some(take(d)), Some(take(d)))
            } else {
                (None, None)
            };
            layers.push(LayerOffsets {
                w_q,
                w_k,
                w_v,
                beta_0,
                beta_1,
                gamma,
                w_1,
                c_1,
                w_2,
                c_2,
                ln_gamma,
                ln_beta,
            });
        }
        debug_assert_eq!(cur, cfg.param_count());
        Self {
            w_phi,
            w_c,
            rho_eff,
            rho_cau,
            w_q_psi,
            w_k_psi,
            beta_psi,
            e_h,
            w_n,
            w_z,
            w_t,
            w_q_d,
            w_k_d,
            layers,
            total: cur,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Theta {
    pub data: Vec<f32>,
    pub off: ThetaOffsets,
}

fn fill_xavier(slice: &mut [f32], fan_in: usize, fan_out: usize, rng: &mut Rng) {
    let limit = (6.0f64 / ((fan_in + fan_out).max(1) as f64)).sqrt() as f32;
    for v in slice.iter_mut() {
        *v = (rng.next_f32_01() * 2.0 - 1.0) * limit;
    }
}

impl Theta {
    pub fn zeros(cfg: &ModelConfig) -> Self {
        let off = ThetaOffsets::from_config(cfg);
        Self {
            data: vec![0.0f32; off.total],
            off,
        }
    }

    pub fn init_xavier(cfg: &ModelConfig, rng: &mut Rng) -> Self {
        let mut t = Self::zeros(cfg);
        let dp = cfg.phi.dim();
        let d = cfg.d;
        let dff = cfg.d_ff;

        fill_xavier(&mut t.data[t.off.w_phi..t.off.w_phi + dp * d], dp, d, rng);
        fill_xavier(&mut t.data[t.off.w_c..t.off.w_c + d], 1, d, rng);
        fill_xavier(&mut t.data[t.off.rho_eff..t.off.rho_eff + d], 1, d, rng);
        fill_xavier(&mut t.data[t.off.rho_cau..t.off.rho_cau + d], 1, d, rng);
        fill_xavier(&mut t.data[t.off.w_q_psi..t.off.w_q_psi + d * d], d, d, rng);
        fill_xavier(&mut t.data[t.off.w_k_psi..t.off.w_k_psi + d * d], d, d, rng);
        t.data[t.off.beta_psi] = 0.0;
        fill_xavier(
            &mut t.data[t.off.e_h..t.off.e_h + cfg.heads * d],
            cfg.heads,
            d,
            rng,
        );
        fill_xavier(
            &mut t.data[t.off.w_n..t.off.w_n + d * (cfg.n_bar + 1)],
            d,
            cfg.n_bar + 1,
            rng,
        );
        if cfg.n_bar > 0 {
            let zlen = cfg.n_bar * d * cfg.lambda_bar;
            fill_xavier(&mut t.data[t.off.w_z..t.off.w_z + zlen], d, cfg.lambda_bar, rng);
        }
        fill_xavier(&mut t.data[t.off.w_t..t.off.w_t + dp * d], dp, d, rng);
        fill_xavier(&mut t.data[t.off.w_q_d..t.off.w_q_d + d * d], d, d, rng);
        fill_xavier(&mut t.data[t.off.w_k_d..t.off.w_k_d + d * d], d, d, rng);

        for l in &t.off.layers {
            fill_xavier(&mut t.data[l.w_q..l.w_q + d * d], d, d, rng);
            fill_xavier(&mut t.data[l.w_k..l.w_k + d * d], d, d, rng);
            fill_xavier(&mut t.data[l.w_v..l.w_v + d * d], d, d, rng);
            t.data[l.beta_0] = 0.0;
            t.data[l.beta_1] = 0.0;
            fill_xavier(&mut t.data[l.gamma..l.gamma + dp * dp], dp, dp, rng);
            fill_xavier(&mut t.data[l.w_1..l.w_1 + d * dff], d, dff, rng);
            fill_xavier(&mut t.data[l.w_2..l.w_2 + dff * d], dff, d, rng);
            if let (Some(lg), Some(lb)) = (l.ln_gamma, l.ln_beta) {
                for v in &mut t.data[lg..lg + d] {
                    *v = 1.0;
                }
                for v in &mut t.data[lb..lb + d] {
                    *v = 0.0;
                }
            }
        }
        t.enforce_c19_if_needed(cfg);
        t
    }

    pub fn enforce_c19_if_needed(&mut self, cfg: &ModelConfig) {
        if cfg.sliding_mode != SlidingMode::GlobalPeriodic {
            return;
        }
        let dp = cfg.phi.dim();
        let d = cfg.d;
        cfg.phi
            .project_rows_c19_f32(&mut self.data[self.off.w_phi..self.off.w_phi + dp * d], d);
        cfg.phi
            .project_rows_c19_f32(&mut self.data[self.off.w_t..self.off.w_t + dp * d], d);
        for l in &self.off.layers {
            cfg.phi
                .project_gamma_c19_f32(&mut self.data[l.gamma..l.gamma + dp * dp]);
        }
    }
}

/// Generate a Haar-like orthogonal matrix n x n via modified Gram-Schmidt on Gaussian columns.
pub fn random_orthogonal_matrix(n: usize, rng: &mut Rng) -> Vec<f64> {
    assert!(n >= 1);
    loop {
        let mut q = vec![0.0f64; n * n];
        for r in 0..n {
            for c in 0..n {
                q[r * n + c] = rng.next_normal_f64();
            }
        }
        let mut ok = true;
        // Orthonormalize rows (A_{r, .}).
        for r in 0..n {
            for prev in 0..r {
                let mut dot = 0.0f64;
                for c in 0..n {
                    dot += q[r * n + c] * q[prev * n + c];
                }
                for c in 0..n {
                    q[r * n + c] -= dot * q[prev * n + c];
                }
            }
            let mut norm_sq = 0.0f64;
            for c in 0..n {
                norm_sq += q[r * n + c] * q[r * n + c];
            }
            let norm = norm_sq.sqrt();
            if norm < 1e-10 {
                ok = false;
                break;
            }
            for c in 0..n {
                q[r * n + c] /= norm;
            }
        }
        if ok && is_orthogonal(&q, n, 1e-10) {
            return q;
        }
    }
}

pub fn is_orthogonal(mat: &[f64], n: usize, tol: f64) -> bool {
    if mat.len() != n * n {
        return false;
    }
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0f64;
            for k in 0..n {
                s += mat[i * n + k] * mat[j * n + k];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            if !s.is_finite() || (s - target).abs() > tol {
                return false;
            }
        }
    }
    true
}