use crate::{ALPHABET_SIZE, DTYPE_F32, DTYPE_F64, FLAG_BITPACK_OBS};

/// 16 hyperparamètres d'architecture constants (O(1), stockés dans sharp.phis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchDims {
    pub d: usize,
    pub d_h: usize,
    pub n_heads: usize,
    pub d_r_abs: usize,  // d_R
    pub d_r_pool: usize, // d_r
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

impl ArchDims {
    /// Configuration de référence (§2.10B) : N_Theta == 376_331 exactement.
    pub fn reference() -> Self {
        Self {
            d: 32,
            d_h: 64,
            n_heads: 4,
            d_r_abs: 32,
            d_r_pool: 16,
            d_v: 32,
            d_les: 32,
            d_pos: 16,
            d_rb: 8,
            k_f: 4,
            k_h: 4,
            n_enc: 2,
            n_ref: 2,
            m_lag: 8,
            b_pos: 8,
            s_pos: 8,
        }
    }

    #[inline]
    pub fn d_k(&self) -> usize {
        self.d_h / self.n_heads
    }

    #[inline]
    pub fn d_feat(&self) -> usize {
        self.m_lag + 8
    }

    #[inline]
    pub fn d_psi(&self) -> usize {
        self.m_lag + 6 + self.b_pos * (self.b_pos + 1) / 2 + 2 * self.d_r_pool
    }

    #[inline]
    pub fn d_z_critic(&self) -> usize {
        4 + 3 * self.d_r_abs
    }

    #[inline]
    pub fn d_diag(&self) -> usize {
        6 + 2 * self.d_r_abs
    }

    #[inline]
    pub fn d_rel_feat(&self) -> usize {
        self.m_lag + 4
    }

    #[inline]
    pub fn d_slot_feat(&self) -> usize {
        2 + self.d_pos
    }

    #[inline]
    pub fn d_rel_pos_in(&self) -> usize {
        1 + self.s_pos
    }

    pub fn validate(&self) -> Result<(), String> {
        let nonzero = [
            ("d", self.d),
            ("d_h", self.d_h),
            ("n_heads", self.n_heads),
            ("d_R", self.d_r_abs),
            ("d_r", self.d_r_pool),
            ("d_v", self.d_v),
            ("d_les", self.d_les),
            ("d_pos", self.d_pos),
            ("d_rb", self.d_rb),
            ("k_f", self.k_f),
            ("k_h", self.k_h),
            ("n_enc", self.n_enc),
            ("n_ref", self.n_ref),
            ("m_lag", self.m_lag),
            ("b_pos", self.b_pos),
            ("s_pos", self.s_pos),
        ];
        for (name, val) in nonzero {
            if val == 0 {
                return Err(format!("arch_dims.{name} doit être >= 1"));
            }
        }
        if self.d_h % self.n_heads != 0 {
            return Err("d_h doit être divisible par n_heads".into());
        }
        if self.d_pos % 2 != 0 {
            return Err("d_pos doit être pair".into());
        }
        if self.d_r_abs < 2 {
            return Err("d_R doit être >= 2 (variance/covariance L_anti)".into());
        }
        if self.k_f < 2 {
            return Err("K_F doit être >= 2".into());
        }
        if self.k_h < 1 {
            return Err("K_H doit être >= 1".into());
        }
        Ok(())
    }

    pub fn to_u32_array(&self) -> [u32; 16] {
        [
            self.d as u32,
            self.d_h as u32,
            self.n_heads as u32,
            self.d_r_abs as u32,
            self.d_r_pool as u32,
            self.d_v as u32,
            self.d_les as u32,
            self.d_pos as u32,
            self.d_rb as u32,
            self.k_f as u32,
            self.k_h as u32,
            self.n_enc as u32,
            self.n_ref as u32,
            self.m_lag as u32,
            self.b_pos as u32,
            self.s_pos as u32,
        ]
    }

    pub fn from_u32_array(a: [u32; 16]) -> Self {
        Self {
            d: a[0] as usize,
            d_h: a[1] as usize,
            n_heads: a[2] as usize,
            d_r_abs: a[3] as usize,
            d_r_pool: a[4] as usize,
            d_v: a[5] as usize,
            d_les: a[6] as usize,
            d_pos: a[7] as usize,
            d_rb: a[8] as usize,
            k_f: a[9] as usize,
            k_h: a[10] as usize,
            n_enc: a[11] as usize,
            n_ref: a[12] as usize,
            m_lag: a[13] as usize,
            b_pos: a[14] as usize,
            s_pos: a[15] as usize,
        }
    }

    /// Comptage exact de N_Theta conforme au §2.10B.
    pub fn n_theta(&self) -> u64 {
        let d = self.d as u64;
        let dh = self.d_h as u64;
        let nh = self.n_heads as u64;
        let dr_abs = self.d_r_abs as u64;
        let dr = self.d_r_pool as u64;
        let dv = self.d_v as u64;
        let dles = self.d_les as u64;
        let dpos = self.d_pos as u64;
        let drb = self.d_rb as u64;
        let kf = self.k_f as u64;
        let kh = self.k_h as u64;
        let nenc = self.n_enc as u64;
        let nref = self.n_ref as u64;
        let mlag = self.m_lag as u64;
        let spos = self.s_pos as u64;
        let dpsi = self.d_psi() as u64;

        let n_g = 2 * dh + 4;
        let n_h = (mlag + 9 + kh + dles) * dh
            + nenc * (12 * dh * dh + 7 * dh + nh * ((spos + 3) * drb + 3))
            + nref * (8 * dh * dh + 2 * dh)
            + (8 * dh * dh + 6 * dh);
        let n_pi = (18 + 4 * kf) * dh * dh
            + (2 * dpos + 7 * kf + 9 + d) * dh
            + dpos
            + d
            + 7 * kf
            + 2;
        let n_rec = (2 * kf + 6) * d * d + (kf + 7) * d;
        let n_r = dr * dr + (mlag + 6) * dr + dr_abs * dr_abs + (2 * dpsi + 3) * dr_abs;
        let n_v = (3 * dr_abs + 6) * dv + 1;
        let n_reabd = dles * dles + (2 * dr_abs + 8) * dles;

        n_g + n_h + n_pi + n_rec + n_r + n_v + n_reabd
    }
}

/// 13 hyperparamètres d'inférence stockés dans sharp.phis (float32 dans le header).
#[derive(Clone, Copy, Debug)]
pub struct InfHparams {
    pub mu_0: f64,
    pub eps_r: f64,
    pub tau_v: f64,
    pub tau_h: f64,
    pub tau_g: f64,
    pub tau_s: f64,
    pub alpha_mp: f64,
    pub beta_v: f64,
    pub beta_adm: f64,
    pub beta_err: f64,
    pub beta_r: f64,
    pub m_big: f64,
    pub eps: f64,
}

impl InfHparams {
    /// Valeurs de référence (§4.7) cohérentes avec lambda_miss=1, lambda_rev=2 -> tau_v=2/3.
    pub fn reference() -> Self {
        Self {
            mu_0: 0.5,
            eps_r: 0.15,
            tau_v: 2.0 / 3.0,
            tau_h: 1.0,
            tau_g: 1.0,
            tau_s: 1.0,
            alpha_mp: 4.0,
            beta_v: 2.0,
            beta_adm: 10.0,
            beta_err: 1.0,
            beta_r: 1.0,
            m_big: 100.0,
            eps: 1e-6,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let vals = [
            self.mu_0, self.eps_r, self.tau_v, self.tau_h, self.tau_g, self.tau_s,
            self.alpha_mp, self.beta_v, self.beta_adm, self.beta_err, self.beta_r,
            self.m_big, self.eps,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err("inf_hparams contient un NaN ou Inf".into());
        }
        if !(self.mu_0 > 0.0 && self.mu_0 < 1.0) {
            return Err("mu_0 doit être dans (0, 1)".into());
        }
        if !(self.eps_r > 0.0 && self.eps_r < 2.0) {
            return Err("eps_r doit être dans (0, 2)".into());
        }
        if !(self.tau_v > 0.0 && self.tau_v < 1.0) {
            return Err("tau_v doit être dans (0, 1)".into());
        }
        if !(self.tau_g > 0.0 && self.tau_g <= 1.0) {
            return Err("tau_g doit être dans (0, 1]".into());
        }
        if !(self.tau_s > 0.0 && self.tau_s <= 1.0) {
            return Err("tau_s doit être dans (0, 1]".into());
        }
        if !(self.tau_h > 0.0) {
            return Err("tau_h doit être > 0".into());
        }
        if !(self.eps > 0.0) {
            return Err("eps doit être > 0".into());
        }
        if !(self.alpha_mp > 0.0) {
            return Err("alpha_mp doit être > 0".into());
        }
        if self.beta_v < 0.0 || self.beta_err < 0.0 || self.beta_r < 0.0 {
            return Err("beta_v, beta_err, beta_r doivent être >= 0".into());
        }
        if !(self.beta_adm > self.beta_v + self.beta_err + 2.0 * self.beta_r) {
            return Err("beta_adm doit être > beta_v + beta_err + 2*beta_r".into());
        }
        if !(self.m_big > self.beta_adm) {
            return Err("m_big doit être > beta_adm".into());
        }
        Ok(())
    }

    pub fn to_f32_array(&self) -> [f32; 13] {
        [
            self.mu_0 as f32,
            self.eps_r as f32,
            self.tau_v as f32,
            self.tau_h as f32,
            self.tau_g as f32,
            self.tau_s as f32,
            self.alpha_mp as f32,
            self.beta_v as f32,
            self.beta_adm as f32,
            self.beta_err as f32,
            self.beta_r as f32,
            self.m_big as f32,
            self.eps as f32,
        ]
    }

    pub fn from_f32_array(a: [f32; 13]) -> Self {
        Self {
            mu_0: a[0] as f64,
            eps_r: a[1] as f64,
            tau_v: a[2] as f64,
            tau_h: a[3] as f64,
            tau_g: a[4] as f64,
            tau_s: a[5] as f64,
            alpha_mp: a[6] as f64,
            beta_v: a[7] as f64,
            beta_adm: a[8] as f64,
            beta_err: a[9] as f64,
            beta_r: a[10] as f64,
            m_big: a[11] as f64,
            eps: a[12] as f64,
        }
    }
}

/// Disposition mémoire RAM (offset 140, 4×uint8).
/// Lorsque FLAG_BITPACK_OBS est actif, beta_elem_bin = 1 signifie 1 bit (sinon 1 octet).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamLayout {
    pub beta_elem_bin: u8,
    pub beta_elem_flt: u8,
    pub beta_elem_idx: u8,
    pub flags: u8,
}

impl RamLayout {
    pub fn reference_f32() -> Self {
        Self {
            beta_elem_bin: 1,
            beta_elem_flt: 4,
            beta_elem_idx: 8,
            flags: 0,
        }
    }

    pub fn reference_f32_bitpacked() -> Self {
        Self {
            beta_elem_bin: 1,
            beta_elem_flt: 4,
            beta_elem_idx: 8,
            flags: FLAG_BITPACK_OBS,
        }
    }

    pub fn for_dtype(dtype_code: u32, bitpack: bool) -> Self {
        let flt = if dtype_code == DTYPE_F64 { 8 } else { 4 };
        Self {
            beta_elem_bin: 1,
            beta_elem_flt: flt,
            beta_elem_idx: 8,
            flags: if bitpack { FLAG_BITPACK_OBS } else { 0 },
        }
    }

    #[inline]
    pub fn is_bitpacked(&self) -> bool {
        (self.flags & FLAG_BITPACK_OBS) != 0
    }

    #[inline]
    pub fn is_eps_bwd_clip(&self) -> bool {
        (self.flags & crate::FLAG_EPS_BWD_CLIP) != 0
    }

    pub fn validate(&self, dtype_code: u32) -> Result<(), String> {
        if self.beta_elem_bin == 0 || self.beta_elem_flt == 0 || self.beta_elem_idx == 0 {
            return Err("ram_elem_layout : chaque taille élémentaire doit être > 0".into());
        }
        if self.is_bitpacked() && self.beta_elem_bin != 1 {
            return Err("en mode bit-packed (flag bit 0), beta_elem_bin doit valoir 1 (1 bit)".into());
        }
        let expected_flt = match dtype_code {
            DTYPE_F32 => 4,
            DTYPE_F64 => 8,
            _ => return Err("dtype_code invalide".into()),
        };
        if self.beta_elem_flt < expected_flt {
            return Err("beta_elem_flt inférieur à sizeof(dtype)".into());
        }
        Ok(())
    }

    /// Empreinte en octets de n éléments binaires (M1 exact).
    #[inline]
    pub fn bytes_bin(&self, count: u64) -> u64 {
        if self.is_bitpacked() {
            count.saturating_add(7) / 8
        } else {
            count.saturating_mul(self.beta_elem_bin as u64)
        }
    }

    /// Empreinte RAM exacte de M_t^{obs} (octets entiers, §2.1 & §4.0(3)).
    #[inline]
    pub fn beta_obs(&self, r: usize, c: usize) -> u64 {
        let r64 = r as u64;
        let c64 = c as u64;
        let elems = c64
            .saturating_mul(ALPHABET_SIZE as u64)
            .saturating_add(r64.saturating_mul(c64.saturating_add(2)));
        self.bytes_bin(elems)
            .saturating_add(5u64.saturating_mul(self.beta_elem_idx as u64))
    }

    /// Nombre maximum exact de lignes additionnelles sur U sous budget (M1 exact bit-packed).
    pub fn delta_r_max_obs(&self, r: usize, c: usize, b_ram: u64, beta_other: u64) -> usize {
        let fixed_idx = 5u64.saturating_mul(self.beta_elem_idx as u64);
        let used_fixed = beta_other.saturating_add(fixed_idx);
        if b_ram <= used_fixed {
            return 0;
        }
        let avail_bytes = b_ram - used_fixed;
        let c64 = c as u64;
        let row_elems = c64.saturating_add(2);
        let cur_elems = c64
            .saturating_mul(ALPHABET_SIZE as u64)
            .saturating_add((r as u64).saturating_mul(row_elems));
        let cap_elems = if self.is_bitpacked() {
            avail_bytes.saturating_mul(8)
        } else {
            avail_bytes / (self.beta_elem_bin as u64)
        };
        if cap_elems <= cur_elems {
            return 0;
        }
        ((cap_elems - cur_elems) / row_elems).min(usize::MAX as u64) as usize
    }

    /// Empreinte RAM exacte de M_t^{rel} (§2.2).
    #[inline]
    pub fn beta_rel(&self, arch: &ArchDims, r: usize, c: usize) -> u64 {
        let r64 = r as u64;
        let c64 = c as u64;
        let flts = (arch.k_f as u64)
            .saturating_mul(r64)
            .saturating_mul(r64)
            .saturating_add(r64.saturating_mul(c64.saturating_add(arch.d as u64)));
        flts.saturating_mul(self.beta_elem_flt as u64)
            .saturating_add(self.beta_elem_idx as u64)
    }

    /// Empreinte RAM du registre candidat best (Phase D).
    #[inline]
    pub fn beta_best(&self, arch: &ArchDims, rho: usize, ell_c: usize, c_view: usize) -> u64 {
        if rho == 0 && ell_c == 0 {
            return 0;
        }
        let c_elems = (ell_c as u64).saturating_mul(c_view as u64);
        self.beta_rel(arch, rho, ell_c)
            .saturating_add(self.bytes_bin(c_elems))
    }

    /// Empreinte RAM du snapshot profondeur 1 + cache incrémental Phase C (C3 corrigé).
    #[inline]
    pub fn beta_snap(&self, arch: &ArchDims, rho_prev: usize, ell_prev: usize) -> u64 {
        let rel = self.beta_rel(arch, rho_prev, ell_prev);
        let c_prev_bytes = self.bytes_bin(
            (ell_prev as u64)
                .saturating_mul(ALPHABET_SIZE as u64)
                .saturating_add(1),
        );
        let r_prev_bytes = (arch.d_r_abs as u64).saturating_mul(self.beta_elem_flt as u64);
        // Cache incrémental Phase C : S_{L_{t-1}} (rho*d), e_sum (1), n (ell_C).
        let cache_flts = if ell_prev > 0 {
            (rho_prev as u64)
                .saturating_mul(arch.d as u64)
                .saturating_add(1)
        } else {
            0
        };
        let cache_bytes = cache_flts
            .saturating_mul(self.beta_elem_flt as u64)
            .saturating_add((ell_prev as u64).saturating_mul(self.beta_elem_idx as u64));
        rel.saturating_add(c_prev_bytes)
            .saturating_add(r_prev_bytes)
            .saturating_add(cache_bytes)
            .saturating_add(2u64.saturating_mul(self.beta_elem_idx as u64))
    }

    /// Réserve d'espace de calcul O(1) déterministe (M2 corrigé).
    #[inline]
    pub fn beta_work_res(&self, arch: &ArchDims) -> u64 {
        let flts = (arch.k_h as u64)
            .saturating_mul(arch.d_h as u64)
            .saturating_add((arch.k_h as u64).saturating_mul(3 * arch.d_r_abs as u64 + 8))
            .saturating_add(arch.d_psi() as u64)
            .saturating_add(arch.d_r_abs as u64)
            .saturating_add((arch.b_pos as u64).saturating_mul(arch.b_pos as u64))
            .saturating_add(2 * arch.d_r_pool as u64)
            .saturating_add(arch.d_les as u64)
            .saturating_add(2 * arch.d_r_abs as u64)
            .saturating_add(arch.m_lag as u64 + 16);
        flts.saturating_mul(self.beta_elem_flt as u64)
    }
}

/// Hyperparamètres exclusivement d'entraînement (non écrits dans sharp.phis, sauf tau_v dérivé).
#[derive(Clone, Debug)]
pub struct TrainHparams {
    pub r_max: usize,
    pub lambda_r_fit: f64,
    pub lambda_nt1: f64,
    pub eta_exp: f64,
    pub lambda_anti: f64,
    pub lambda_sep: f64,
    pub m_r: f64,
    pub gamma_0: f64,
    pub c_g: f64,
    pub sigma_0: f64,
    pub lambda_val: f64,
    pub lambda_miss: f64,
    pub lambda_rev: f64,
    pub lambda_rev_dyn: f64,
    pub lambda_rb: f64,
    pub lambda_cons: f64,
    pub m_sigma: f64,
    pub lambda_grow: f64,
    pub tau_s_prime: f64,
    pub tau_e: f64,
    pub tau_alpha: f64,
    pub tau_pi: f64,
    pub pi_str: f64,
    pub pi_brk: f64,
    pub pi_noise: f64,
    pub eps_gr: f64,
    pub lr_max: f64,
    pub lr_min: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps_opt: f64,
    pub weight_decay: f64,
    pub g_clip: f64,
    pub b_ram: u64,
}

impl TrainHparams {
    pub fn reference() -> Self {
        Self {
            r_max: 2,
            lambda_r_fit: 0.5,
            lambda_nt1: 1.0,
            eta_exp: 0.25,
            lambda_anti: 0.5,
            lambda_sep: 0.25,
            m_r: 0.50,
            gamma_0: 0.02,
            c_g: 2.0,
            sigma_0: 0.5,
            lambda_val: 1.0,
            lambda_miss: 1.0,
            lambda_rev: 2.0,
            lambda_rev_dyn: 0.5,
            lambda_rb: 1.0,
            lambda_cons: 0.5,
            m_sigma: 0.2,
            lambda_grow: 0.25,
            tau_s_prime: 0.5,
            tau_e: 0.05,
            tau_alpha: 0.05,
            tau_pi: 1.0,
            pi_str: 0.65,
            pi_brk: 0.15,
            pi_noise: 0.20,
            eps_gr: 0.30,
            lr_max: 3e-4,
            lr_min: 1e-5,
            beta1: 0.9,
            beta2: 0.98,
            eps_opt: 1e-8,
            weight_decay: 1e-2,
            g_clip: 1.0,
            b_ram: 64 * 1024 * 1024,
        }
    }

    #[inline]
    pub fn tau_v_star(&self) -> f64 {
        self.lambda_rev / (self.lambda_rev + self.lambda_miss)
    }
}

/// Détection de la limite RAM disponible (PHISHARP_RAM_LIMIT > /proc/meminfo > 512 MiB).
pub fn detect_ram_limit() -> u64 {
    if let Ok(raw) = std::env::var("PHISHARP_RAM_LIMIT")
        && let Ok(val) = raw.trim().parse::<u64>()
        && val > 0
    {
        return val;
    }
    if let Ok(info) = std::fs::read_to_string("/proc/meminfo") {
        let mut avail_kb = None;
        let mut total_kb = None;
        for line in info.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok());
            } else if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kb = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok());
            }
        }
        if let Some(kb) = avail_kb.or(total_kb)
            && kb > 0
        {
            return kb.saturating_mul(1024);
        }
    }
    512 * 1024 * 1024
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_param_count_and_ram_math() {
        let arch = ArchDims::reference();
        arch.validate().unwrap();
        assert_eq!(arch.d_feat(), 16);
        assert_eq!(arch.d_psi(), 82);
        assert_eq!(arch.n_theta(), 376_331);
        assert_eq!(192 + arch.n_theta() * 4 + 32, 1_505_548);
        InfHparams::reference().validate().unwrap();

        let lay = RamLayout::reference_f32();
        let b_ram = 64 * 1024 * 1024u64;
        assert_eq!(lay.beta_rel(&arch, 4, 4), 840);
        assert_eq!(lay.beta_obs(2048, 256), 593_960);
        let max_add = lay.delta_r_max_obs(0, 256, b_ram, 4_713);
        assert_eq!(max_add, 259_839);
        assert!(lay.beta_obs(max_add, 256) + 4_713 <= b_ram);
        assert!(lay.beta_obs(max_add + 1, 256) + 4_713 > b_ram);

        let lay_bp = RamLayout::reference_f32_bitpacked();
        let max_add_bp = lay_bp.delta_r_max_obs(0, 256, b_ram, 4_713);
        assert!(lay_bp.beta_obs(max_add_bp, 256) + 4_713 <= b_ram);
        assert!(lay_bp.beta_obs(max_add_bp + 1, 256) + 4_713 > b_ram);
    }
}