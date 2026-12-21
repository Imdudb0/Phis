//! Hyperparamètres constants (§2.0), validation (§4.5C) et |Θ| (§2.10B).

/// |Σ|
pub const A: usize = 256;

/// Dimensions, dans l'ordre du champ `arch_dims` de `sharp.phis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arch {
    pub d: usize,
    pub d_h: usize,
    pub n_heads: usize,
    /// d_R : dimension de l'abstraction ℛ_Θ.
    pub d_abs: usize,
    pub d_r: usize,
    pub d_v: usize,
    pub d_les: usize,
    pub d_pos: usize,
    pub d_rb: usize,
    pub k_f: usize,
    pub k_h: usize,
    pub n_enc: usize,
    pub n_ref: usize,
    pub m_lag: usize,
    pub b_pos: usize,
    pub s_pos: usize,
}

impl Arch {
    pub const REFERENCE: Self = Self {
        d: 32, d_h: 64, n_heads: 4, d_abs: 32, d_r: 16, d_v: 32, d_les: 32, d_pos: 16,
        d_rb: 8, k_f: 4, k_h: 4, n_enc: 2, n_ref: 2, m_lag: 8, b_pos: 8, s_pos: 8,
    };

    pub fn to_array(self) -> [u32; 16] {
        [
            self.d, self.d_h, self.n_heads, self.d_abs, self.d_r, self.d_v, self.d_les,
            self.d_pos, self.d_rb, self.k_f, self.k_h, self.n_enc, self.n_ref, self.m_lag,
            self.b_pos, self.s_pos,
        ]
        .map(|x| x as u32)
    }

    pub fn from_array(a: [u32; 16]) -> Self {
        let [d, d_h, n_heads, d_abs, d_r, d_v, d_les, d_pos, d_rb, k_f, k_h, n_enc, n_ref, m_lag, b_pos, s_pos] =
            a.map(|x| x as usize);
        Self { d, d_h, n_heads, d_abs, d_r, d_v, d_les, d_pos, d_rb, k_f, k_h, n_enc, n_ref, m_lag, b_pos, s_pos }
    }

    /// Canaux du stencil Φ0 (§2.3).
    pub fn d_feat(self) -> usize {
        self.m_lag + 8
    }

    /// Taille de ψ(X) (§2.7).
    pub fn d_psi(self) -> usize {
        self.m_lag + 6 + self.b_pos * (self.b_pos + 1) / 2 + 2 * self.d_r
    }

    /// Résumé S_A-invariant du Moule donné au critique (correction C1/C2).
    pub fn d_mu(self) -> usize {
        self.d_h + 8
    }

    /// Entrée du critique.
    pub fn d_critic(self) -> usize {
        4 + 3 * self.d_abs + self.d_mu()
    }

    /// Dimension de δ_diag (§2.9).
    pub fn d_diag(self) -> usize {
        6 + 2 * self.d_abs
    }

    /// |Θ| (table §2.10B, critique élargi).
    pub fn n_theta(self) -> usize {
        let Arch { d, d_h: h, n_heads, d_abs, d_r, d_v, d_les, d_pos, d_rb, k_f, k_h, n_enc, n_ref, m_lag, s_pos, .. } = self;
        let grow = 2 * h + 4;
        let hyp = (m_lag + 9 + k_h + d_les) * h
            + n_enc * (12 * h * h + 7 * h + n_heads * ((s_pos + 3) * d_rb + 3))
            + n_ref * (8 * h * h + 2 * h)
            + (8 * h * h + 6 * h);
        let proj = (18 + 4 * k_f) * h * h + (2 * d_pos + 7 * k_f + 9 + d) * h + d_pos + d + 7 * k_f + 2;
        let rec = (2 * k_f + 6) * d * d + (k_f + 7) * d;
        let abs = d_r * d_r + (m_lag + 6) * d_r + d_abs * d_abs + (2 * self.d_psi() + 3) * d_abs;
        let critic = (self.d_critic() + 2) * d_v + 1;
        let lesson = d_les * d_les + (2 * d_abs + 8) * d_les;
        grow + hyp + proj + rec + abs + critic + lesson
    }
}

/// Hyperparamètres d'inférence (`inf_hparams`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hyper {
    pub mu0: f32,
    pub eps_r: f32,
    pub tau_v: f32,
    pub tau_h: f32,
    pub tau_g: f32,
    pub tau_s: f32,
    pub alpha_mp: f32,
    pub beta_v: f32,
    pub beta_adm: f32,
    pub beta_err: f32,
    pub beta_r: f32,
    pub m_big: f32,
    pub eps: f32,
}

impl Hyper {
    pub const REFERENCE: Self = Self {
        mu0: 0.5, eps_r: 0.15, tau_v: 2.0 / 3.0, tau_h: 1.0, tau_g: 1.0, tau_s: 1.0,
        alpha_mp: 8.0, beta_v: 2.0, beta_adm: 10.0, beta_err: 1.0, beta_r: 1.0,
        m_big: 100.0, eps: 1e-6,
    };

    pub fn to_array(self) -> [f32; 13] {
        [
            self.mu0, self.eps_r, self.tau_v, self.tau_h, self.tau_g, self.tau_s, self.alpha_mp,
            self.beta_v, self.beta_adm, self.beta_err, self.beta_r, self.m_big, self.eps,
        ]
    }

    pub fn from_array(a: [f32; 13]) -> Self {
        let [mu0, eps_r, tau_v, tau_h, tau_g, tau_s, alpha_mp, beta_v, beta_adm, beta_err, beta_r, m_big, eps] = a;
        Self { mu0, eps_r, tau_v, tau_h, tau_g, tau_s, alpha_mp, beta_v, beta_adm, beta_err, beta_r, m_big, eps }
    }
}

/// Largeurs de la comptabilité RAM (`ram_elem_layout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamLayout {
    /// Octets par élément binaire, ou bits si `flags & 1` (correction M2).
    pub bin: u8,
    pub flt: u8,
    pub idx: u8,
    /// bit 0 : binaires bit-packés ; bit 1 : plancher ε_bwd au rétro-passage.
    pub flags: u8,
}

impl RamLayout {
    pub const REFERENCE: Self = Self { bin: 1, flt: 4, idx: 8, flags: 0 };
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub arch: Arch,
    pub hp: Hyper,
    pub ram: RamLayout,
}

impl Config {
    pub const REFERENCE: Self =
        Self { arch: Arch::REFERENCE, hp: Hyper::REFERENCE, ram: RamLayout::REFERENCE };

    /// Règle 3 de §4.5C, complétée (M2).
    pub fn validate(&self) -> Result<(), String> {
        let (a, h) = (&self.arch, &self.hp);
        let ensure = |ok: bool, what: &str| -> Result<(), String> {
            if ok { Ok(()) } else { Err(format!("configuration invalide : {what}")) }
        };
        ensure(a.to_array().iter().all(|x| (1..=4096).contains(x)), "dimensions hors de [1, 4096]")?;
        ensure(a.d_h % a.n_heads == 0, "d_h non divisible par N_heads")?;
        ensure(a.d_pos % 2 == 0, "d_pos impair")?;
        ensure(a.k_f >= 2 && a.d_abs >= 2, "K_F ≥ 2 et d_R ≥ 2 requis")?;
        ensure(h.to_array().iter().all(|x| x.is_finite()), "hyperparamètre non fini")?;
        ensure(h.mu0 > 0.0 && h.mu0 < 1.0 && h.tau_v > 0.0 && h.tau_v < 1.0, "μ0, τ_v ∈ (0, 1)")?;
        ensure(h.tau_g > 0.0 && h.tau_g <= 1.0 && h.tau_s > 0.0 && h.tau_s <= 1.0, "τ_g, τ_s ∈ (0, 1]")?;
        ensure(h.tau_h > 0.0 && h.eps > 0.0 && h.alpha_mp > 0.0, "τ_H, ε, α_mp > 0")?;
        ensure(h.eps_r > 0.0 && h.eps_r < 2.0, "ε_R ∈ (0, 2)")?;
        ensure(h.beta_v >= 0.0 && h.beta_err >= 0.0 && h.beta_r >= 0.0, "β_v, β_err, β_R ≥ 0")?;
        ensure(h.beta_adm > h.beta_v + h.beta_err + 2.0 * h.beta_r, "β_adm trop petit")?;
        ensure(h.m_big > h.beta_adm, "M_big ≤ β_adm")?;
        ensure(self.ram.bin > 0 && self.ram.flt > 0 && self.ram.idx > 0, "largeur RAM nulle")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_parameter_count() {
        let a = Arch::REFERENCE;
        assert_eq!(a.n_theta(), 378_635);
        // Total du spec (§2.10B) avant la correction C1/C2 du critique.
        assert_eq!(a.n_theta() - a.d_mu() * a.d_v, 376_331);
    }

    #[test]
    fn reference_configuration() {
        assert_eq!(Config::REFERENCE.validate(), Ok(()));
        assert_eq!(Arch::from_array(Arch::REFERENCE.to_array()), Arch::REFERENCE);
    }
}