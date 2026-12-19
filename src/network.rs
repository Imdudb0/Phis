//! Realisation neuronale du moteur Phisharp (Lots 4, 5 et 6) :
//! - Tronc relationnel a biais d'egalite D15.3 (P15.4(a)-(d), R26.2 LN affine, P28.3 translation)
//! - Tetes d'analogie Obs, factorisation Con, tetes latentes, moule aveugle D17.1 (+ D15.2' / P28.2(c))
//! - Portes exactes P17.3 / R26.1 / A21.0 (voie canonique O(N) et voie matricielle O(N^2))
//! - Fermeture referentielle et feuille jointe T17.4(c) / P18.2(c).

use std::f64::consts::PI;

use crate::canonical::CanonicalScratch;
use crate::config::{
    LayerLayout, ModelConfig, PhisError, Span, ThetaLayout, ALPHABET_SIZE, LN_EPS,
};
use crate::phis::PhisModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Eff,
    Cau,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadResult {
    /// Indice de tete 1-base (1..=B) selon D17.1.
    pub head: usize,
    /// Analogie observee Psi^h (indices 0-bases dans 0..N).
    pub psi: Vec<usize>,
    /// Image Q^h = Psi^h([sigma]) en ordre induit (indices 0-bases dans 0..N).
    pub q_indices: Vec<usize>,
    /// Identifiants des cellules latentes Z_s in 0..lambda_bar (longueur n_lat).
    pub z_ids: Vec<usize>,
    /// Taille totale de cause n_c = |Q^h| + n_lat.
    pub n_c: usize,
    /// Porte d'observation v_h^{obs} = 1[Psi^h in M(E_sigma)] (R26.1).
    pub obs_valid: bool,
    /// Condition de banque n_c <= M_c (A21.0).
    pub bank_ok: bool,
    /// Condition Dec != bot : k(E) + k_lat <= b (R26.2).
    pub dec_ok: bool,
    /// Moule aveugle mu^h(p) (indices 0-bases dans 0..n_c). Vide si evaluee court-circuitee.
    pub mu: Vec<usize>,
    /// Porte de verification du moule v_h = 1[Ver_theta(c^h; E_sigma)] (P17.3).
    pub mold_valid: bool,
    /// Porte totale v_h^{tot} (R26.1 + A21.0).
    pub accepted: bool,
    /// Cause decodee c^h (presente si effect_bytes fourni, bank_ok, dec_ok et (!obs_gate || obs_valid)).
    pub cause_bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardResult {
    /// Resultats par tete evaluee (si court-circuit, s'arrete a j*).
    pub heads: Vec<HeadResult>,
    /// Indice 1-base j* = min { h : v_h^{tot} == 1 }, ou None si BOT.
    pub selected_head: Option<usize>,
}

/// Reseau reflexif a poids partages N_theta (D15.3 / D17.1).
#[derive(Debug, Clone)]
pub struct PhisNetwork {
    config: ModelConfig,
    layout: ThetaLayout,
    theta: Vec<f64>,
}

impl PhisNetwork {
    pub fn new(model: &PhisModel) -> Result<Self, PhisError> {
        model.validate()?;
        let layout = model.config.theta_layout()?;
        Ok(Self {
            config: model.config.clone(),
            layout,
            theta: model.theta.clone(),
        })
    }

    #[inline]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    #[inline]
    pub fn layout(&self) -> &ThetaLayout {
        &self.layout
    }

    /// Tronc relationnel T_theta(R, Phi, m, r) = RAL^L(H^0) (D15.3, P15.4, R26.2, P28.3).
    /// Retourne une matrice flat row-major de forme (n, d).
    pub fn trunk_forward(
        &self,
        r: &[u8],
        coords: &[(usize, usize)],
        mask: &[bool],
        role: Role,
    ) -> Result<Vec<f64>, PhisError> {
        let n = coords.len();
        validate_binary_leaf(r, n, "r_trunk")?;
        if mask.len() != n {
            return Err(PhisError::IndexOutOfBounds {
                context: "longueur mask != n",
                index: mask.len(),
                limit: n,
            });
        }
        for &(i, j) in coords {
            if i == 0 || j == 0 {
                return Err(PhisError::InvalidCoordinate { i, j });
            }
        }

        let d = self.config.d;
        let d_ff = self.config.d_ff;
        let d_phi = self.config.d_phi;
        let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();

        // Construction de Phi(i, j) : forme (n, d_phi)
        let mut phi_mat = vec![0.0_f64; n * d_phi];
        for p in 0..n {
            let (i, j) = coords[p];
            self.config
                .phi
                .eval_into(i, j, &mut phi_mat[p * d_phi..(p + 1) * d_phi]);
        }
        ensure_all_finite(&phi_mat, "phi_mat")?;

        // Initialisation H^0 = diag(m) * (Phi W_Phi + (R m) w_c^T + 1 rho_r^T)
        let w_c = slice_span(&self.theta, self.layout.w_c);
        let rho = match role {
            Role::Eff => slice_span(&self.theta, self.layout.rho_eff),
            Role::Cau => slice_span(&self.theta, self.layout.rho_cau),
        };
        let w_phi_opt = self.layout.w_phi.map(|s| slice_span(&self.theta, s));

        let mut h = vec![0.0_f64; n * d];
        for p in 0..n {
            if !mask[p] {
                continue;
            }
            // (R m)_p : ignore les jetons vides (P15.4(c))
            let mut deg = 0.0_f64;
            let r_row = p * n;
            for q in 0..n {
                if mask[q] {
                    deg += r[r_row + q] as f64;
                }
            }
            let h_row = &mut h[p * d..(p + 1) * d];
            for j in 0..d {
                let mut val = deg * w_c[j] + rho[j];
                if let Some(w_phi) = w_phi_opt {
                    let phi_row = &phi_mat[p * d_phi..(p + 1) * d_phi];
                    for a in 0..d_phi {
                        val += phi_row[a] * w_phi[a * d + j];
                    }
                }
                h_row[j] = val;
            }
        }
        ensure_all_finite(&h, "H^0")?;

        // Tampons reutilises entre les L couches RAL
        let mut h_q = vec![0.0_f64; n * d];
        let mut h_k = vec![0.0_f64; n * d];
        let mut h_v = vec![0.0_f64; n * d];
        let mut phi_bias = vec![0.0_f64; n * n];
        let mut pg_buf = vec![0.0_f64; n * d_phi];
        let mut scores = vec![0.0_f64; n];
        let mut weights = vec![0.0_f64; n];
        let mut h_prime = vec![0.0_f64; n * d];
        let mut ln_row = vec![0.0_f64; d];
        let mut ffn_hid = vec![0.0_f64; d_ff];
        let mut h_next = vec![0.0_f64; n * d];

        for layer in &self.layout.layers {
            self.compute_spatial_bias(layer, &phi_mat, n, d_phi, &mut pg_buf, &mut phi_bias)?;

            let w_q = slice_span(&self.theta, layer.w_q);
            let w_k = slice_span(&self.theta, layer.w_k);
            let w_v = slice_span(&self.theta, layer.w_v);
            let beta_0 = self.theta[layer.beta_0];
            let beta_1 = self.theta[layer.beta_1];

            // Projections H W_Q, H W_K, H W_V (jetons masques restent a 0)
            matmul_masked(&h, mask, w_q, n, d, d, &mut h_q);
            matmul_masked(&h, mask, w_k, n, d, d, &mut h_k);
            matmul_masked(&h, mask, w_v, n, d, d, &mut h_v);

            // Attention relationnelle masquee + connexion residuelle H' = H + A H W_V
            for p in 0..n {
                let hp_out = &mut h_prime[p * d..(p + 1) * d];
                if !mask[p] {
                    hp_out.fill(0.0);
                    continue;
                }
                let q_row = &h_q[p * d..(p + 1) * d];
                let r_row = p * n;
                let pb_row = p * n;

                let mut max_logit = f64::NEG_INFINITY;
                for q in 0..n {
                    if !mask[q] {
                        continue;
                    }
                    let k_row = &h_k[q * d..(q + 1) * d];
                    let mut dot = 0.0_f64;
                    for j in 0..d {
                        dot += q_row[j] * k_row[j];
                    }
                    let eq_bias = if r[r_row + q] == 1 { beta_1 } else { beta_0 };
                    let ell = dot * inv_sqrt_d + eq_bias + phi_bias[pb_row + q];
                    if !ell.is_finite() {
                        return Err(PhisError::NumericalFault("logit attention RAL non fini"));
                    }
                    scores[q] = ell;
                    if ell > max_logit {
                        max_logit = ell;
                    }
                }

                let mut sum_exp = 0.0_f64;
                for q in 0..n {
                    if mask[q] {
                        let w = (scores[q] - max_logit).exp();
                        weights[q] = w;
                        sum_exp += w;
                    } else {
                        weights[q] = 0.0;
                    }
                }
                if !sum_exp.is_finite() || sum_exp <= 0.0 {
                    return Err(PhisError::NumericalFault("denominateur softmax RAL invalide"));
                }
                let inv_sum = 1.0_f64 / sum_exp;

                let h_in = &h[p * d..(p + 1) * d];
                hp_out.copy_from_slice(h_in);
                for q in 0..n {
                    if !mask[q] {
                        continue;
                    }
                    let aq = weights[q] * inv_sum;
                    let v_row = &h_v[q * d..(q + 1) * d];
                    for j in 0..d {
                        hp_out[j] += aq * v_row[j];
                    }
                }
            }

            // FFN : diag(m) * (H' + ReLU(LN(H') W_1 + c_1) W_2 + c_2)
            let w_1 = slice_span(&self.theta, layer.w_1);
            let c_1 = slice_span(&self.theta, layer.c_1);
            let w_2 = slice_span(&self.theta, layer.w_2);
            let c_2 = slice_span(&self.theta, layer.c_2);
            let ln_gamma = layer.ln_gamma.map(|s| slice_span(&self.theta, s));
            let ln_beta = layer.ln_beta.map(|s| slice_span(&self.theta, s));

            for p in 0..n {
                let out_row = &mut h_next[p * d..(p + 1) * d];
                if !mask[p] {
                    out_row.fill(0.0);
                    continue;
                }
                let hp_row = &h_prime[p * d..(p + 1) * d];
                layer_norm_row(hp_row, ln_gamma, ln_beta, &mut ln_row)?;

                for f in 0..d_ff {
                    let mut acc = c_1[f];
                    for j in 0..d {
                        acc += ln_row[j] * w_1[j * d_ff + f];
                    }
                    if !acc.is_finite() {
                        return Err(PhisError::NumericalFault("pre-activation ReLU FFN non finie"));
                    }
                    ffn_hid[f] = if acc > 0.0 { acc } else { 0.0 };
                }

                for j in 0..d {
                    let mut acc = hp_row[j] + c_2[j];
                    for f in 0..d_ff {
                        acc += ffn_hid[f] * w_2[f * d + j];
                    }
                    out_row[j] = acc;
                }
            }

            ensure_all_finite(&h_next, "RAL output")?;
            std::mem::swap(&mut h, &mut h_next);
        }

        Ok(h)
    }

    /// Calcule Phi Gamma Phi^T (ou la forme par blocs de similitude plane P28.3 si `w_phi_zero`).
    fn compute_spatial_bias(
        &self,
        layer: &LayerLayout,
        phi_mat: &[f64],
        n: usize,
        d_phi: usize,
        pg_buf: &mut [f64],
        out: &mut [f64],
    ) -> Result<(), PhisError> {
        let gamma = slice_span(&self.theta, layer.gamma);
        if self.config.flags.w_phi_zero {
            let k_freqs = d_phi / 2;
            for p in 0..n {
                let phi_p = &phi_mat[p * d_phi..(p + 1) * d_phi];
                for q in 0..n {
                    let phi_q = &phi_mat[q * d_phi..(q + 1) * d_phi];
                    let mut acc = 0.0_f64;
                    for k in 0..k_freqs {
                        let ak = gamma[2 * k];
                        let bk = gamma[2 * k + 1];
                        let cp = phi_p[2 * k];
                        let sp = phi_p[2 * k + 1];
                        let cq = phi_q[2 * k];
                        let sq = phi_q[2 * k + 1];
                        acc += ak * (cp * cq + sp * sq) + bk * (sp * cq - cp * sq);
                    }
                    out[p * n + q] = acc;
                }
            }
        } else {
            // pg = Phi * Gamma : O(n d_phi^2)
            for p in 0..n {
                let phi_p = &phi_mat[p * d_phi..(p + 1) * d_phi];
                let pg_p = &mut pg_buf[p * d_phi..(p + 1) * d_phi];
                for b in 0..d_phi {
                    let mut acc = 0.0_f64;
                    for a in 0..d_phi {
                        acc += phi_p[a] * gamma[a * d_phi + b];
                    }
                    pg_p[b] = acc;
                }
            }
            // out = pg * Phi^T : O(n^2 d_phi)
            for p in 0..n {
                let pg_p = &pg_buf[p * d_phi..(p + 1) * d_phi];
                for q in 0..n {
                    let phi_q = &phi_mat[q * d_phi..(q + 1) * d_phi];
                    let mut acc = 0.0_f64;
                    for b in 0..d_phi {
                        acc += pg_p[b] * phi_q[b];
                    }
                    out[p * n + q] = acc;
                }
            }
        }
        ensure_all_finite(out, "phi_bias")?;
        Ok(())
    }

    /// Evalue le moule aveugle mu = D_theta(c) depuis la seule feuille de cause R_c (D17.1, P17.2).
    /// Retourne les indices 0-bases dans 0..n_c pour chaque coordonnee cible de `target_coords`.
    pub fn eval_blind_mold(
        &self,
        r_c: &[u8],
        n_c: usize,
        target_coords: &[(usize, usize)],
    ) -> Result<Vec<usize>, PhisError> {
        validate_binary_leaf(r_c, n_c, "r_c")?;
        let mut cause_coords = Vec::with_capacity(n_c);
        for t in 1..=n_c {
            cause_coords.push((1, t));
        }
        let mask_c = vec![true; n_c];
        let h_c = self.trunk_forward(r_c, &cause_coords, &mask_c, Role::Cau)?;
        self.eval_blind_mold_from_hc(&h_c, n_c, target_coords)
    }

    /// Variante reutilisant H^c deja calcule (utile en boucle en ligne C17.6).
    pub fn eval_blind_mold_from_hc(
        &self,
        h_c: &[f64],
        n_c: usize,
        target_coords: &[(usize, usize)],
    ) -> Result<Vec<usize>, PhisError> {
        let d = self.config.d;
        let d_phi = self.config.d_phi;
        if n_c == 0 {
            return Err(PhisError::InvalidDimension("n_c == 0"));
        }
        if h_c.len() != n_c * d {
            return Err(PhisError::IndexOutOfBounds {
                context: "h_c len != n_c * d",
                index: h_c.len(),
                limit: n_c * d,
            });
        }
        let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();
        let w_t = slice_span(&self.theta, self.layout.w_t);
        let w_d_q = slice_span(&self.theta, self.layout.w_d_q);
        let w_d_k = slice_span(&self.theta, self.layout.w_d_k);

        // K_D = H^c * W_K^D : forme (n_c, d)
        let mut k_d = vec![0.0_f64; n_c * d];
        for q in 0..n_c {
            let hc_q = &h_c[q * d..(q + 1) * d];
            let kd_q = &mut k_d[q * d..(q + 1) * d];
            for j in 0..d {
                let mut acc = 0.0_f64;
                for i in 0..d {
                    acc += hc_q[i] * w_d_k[i * d + j];
                }
                kd_q[j] = acc;
            }
        }
        ensure_all_finite(&k_d, "k_d")?;

        let mut phi_p = vec![0.0_f64; d_phi];
        let mut t_vec = vec![0.0_f64; d];
        let mut q_vec = vec![0.0_f64; d];
        let mut logits = vec![0.0_f64; n_c];
        let mut mu = Vec::with_capacity(target_coords.len());

        for &(i, j) in target_coords {
            if i == 0 || j == 0 {
                return Err(PhisError::InvalidCoordinate { i, j });
            }
            if self.layout.gamma_phase.is_some() && j != 1 {
                return Err(PhisError::InvalidConfig(
                    "phase_nc (P28.2(c)) exige des coordonnees cibles 1D (p, 1)",
                ));
            }
            self.config.phi.eval_into(i, j, &mut phi_p);
            for c in 0..d {
                let mut acc = 0.0_f64;
                for a in 0..d_phi {
                    acc += phi_p[a] * w_t[a * d + c];
                }
                t_vec[c] = acc;
            }
            for c in 0..d {
                let mut acc = 0.0_f64;
                for a in 0..d {
                    acc += t_vec[a] * w_d_q[a * d + c];
                }
                q_vec[c] = acc;
            }

            let pm = if self.layout.gamma_phase.is_some() {
                (i - 1) % n_c
            } else {
                0
            };

            for q in 0..n_c {
                let kd_q = &k_d[q * d..(q + 1) * d];
                let mut dot = 0.0_f64;
                for c in 0..d {
                    dot += q_vec[c] * kd_q[c];
                }
                let mut score = dot * inv_sqrt_d;
                if let Some(gp_idx) = self.layout.gamma_phase {
                    // cos(2*pi*(p - q)/n_c) exact via difference modulo n_c (P28.2(c))
                    let qm = q % n_c;
                    let diff = (pm + n_c - qm) % n_c;
                    let phase = (2.0_f64 * PI * (diff as f64) / (n_c as f64)).cos();
                    score += self.theta[gp_idx] * phase;
                }
                logits[q] = score;
            }
            mu.push(hardmax(&logits)?);
        }

        Ok(mu)
    }

    /// Passe avant avec court-circuit a la premiere tete acceptee j* (pour `ask`).
    pub fn forward_select(
        &self,
        r_eff: &[u8],
        effect_bytes: Option<&[u8]>,
        coords: &[(usize, usize)],
    ) -> Result<ForwardResult, PhisError> {
        self.forward_internal(r_eff, effect_bytes, coords, true)
    }

    /// Passe avant evaluant toutes les tetes 1..=B (pour audit/tests).
    pub fn forward_all_heads(
        &self,
        r_eff: &[u8],
        effect_bytes: Option<&[u8]>,
        coords: &[(usize, usize)],
    ) -> Result<ForwardResult, PhisError> {
        self.forward_internal(r_eff, effect_bytes, coords, false)
    }

    fn forward_internal(
        &self,
        r_eff: &[u8],
        effect_bytes: Option<&[u8]>,
        coords: &[(usize, usize)],
        short_circuit: bool,
    ) -> Result<ForwardResult, PhisError> {
        let n = coords.len();
        validate_binary_leaf(r_eff, n, "r_eff")?;
        if let Some(eff) = effect_bytes {
            if eff.len() != n {
                return Err(PhisError::IndexOutOfBounds {
                    context: "longueur effect_bytes != n",
                    index: eff.len(),
                    limit: n,
                });
            }
        }

        let d = self.config.d;
        let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();
        let mask_all = vec![true; n];

        // 1. Tronc effet : H = T_theta(R, Phi, 1, eff)
        let h_eff = self.trunk_forward(r_eff, coords, &mask_all, Role::Eff)?;

        // 2. Moyenne H_bar des jetons occupes et tetes latentes uniques (D17.1, P27.2)
        let mut h_bar = vec![0.0_f64; d];
        for p in 0..n {
            let row = &h_eff[p * d..(p + 1) * d];
            for j in 0..d {
                h_bar[j] += row[j];
            }
        }
        let inv_n = 1.0_f64 / (n as f64);
        for v in &mut h_bar {
            *v *= inv_n;
        }

        let n_plus_1 = self.config.n_bar + 1;
        let w_n = slice_span(&self.theta, self.layout.w_n);
        let mut n_logits = vec![0.0_f64; n_plus_1];
        for c in 0..n_plus_1 {
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += h_bar[j] * w_n[j * n_plus_1 + c];
            }
            n_logits[c] = acc;
        }
        let n_lat = hardmax(&n_logits)?;

        let lam = self.config.lambda_bar;
        let w_z = slice_span(&self.theta, self.layout.w_z);
        let mut z_ids = Vec::with_capacity(n_lat);
        let mut z_logits = vec![0.0_f64; lam];
        for s in 0..n_lat {
            let base = s * d * lam;
            for c in 0..lam {
                let mut acc = 0.0_f64;
                for j in 0..d {
                    acc += h_bar[j] * w_z[base + j * lam + c];
                }
                z_logits[c] = acc;
            }
            z_ids.push(hardmax(&z_logits)?);
        }

        let mut scratch = CanonicalScratch::new();
        let k_eff = match effect_bytes {
            Some(eff) => scratch.distinct_byte_count(eff),
            None => distinct_count_from_leaf(r_eff, n),
        };
        let k_lat = distinct_usize_count(&z_ids);
        let dec_ok = k_eff
            .checked_add(k_lat)
            .map(|tot| tot <= self.config.b)
            .unwrap_or(false);

        // 3. Precalcul factorise des projections Obs : H W_Q^Psi et H W_K^Psi (P27.2)
        let w_psi_q = slice_span(&self.theta, self.layout.w_psi_q);
        let w_psi_k = slice_span(&self.theta, self.layout.w_psi_k);
        let mut hq_psi = vec![0.0_f64; n * d];
        let mut hk_psi = vec![0.0_f64; n * d];
        matmul_masked(&h_eff, &mask_all, w_psi_q, n, d, d, &mut hq_psi);
        matmul_masked(&h_eff, &mask_all, w_psi_k, n, d, d, &mut hk_psi);
        ensure_all_finite(&hq_psi, "hq_psi")?;
        ensure_all_finite(&hk_psi, "hk_psi")?;

        let e_h_all = slice_span(&self.theta, self.layout.e_h);
        let b0 = self.theta[self.layout.beta_psi_0];
        let b1_opt = self.layout.beta_psi_1.map(|idx| self.theta[idx]);

        let mut eh_q = vec![0.0_f64; d];
        let mut q_row = vec![0.0_f64; d];
        let mut psi_logits = vec![0.0_f64; n];

        let mut heads = Vec::with_capacity(self.config.heads);
        let mut selected_head = None;

        for h in 0..self.config.heads {
            let eh = &e_h_all[h * d..(h + 1) * d];
            for j in 0..d {
                let mut acc = 0.0_f64;
                for i in 0..d {
                    acc += eh[i] * w_psi_q[i * d + j];
                }
                eh_q[j] = acc;
            }

            // (Obs) Psi^h = hardmax(((H + e_h) W_Q^Psi)(H W_K^Psi)^T / sqrt(d) + beta^Psi * R)
            let mut psi = Vec::with_capacity(n);
            for p in 0..n {
                let hq_p = &hq_psi[p * d..(p + 1) * d];
                for j in 0..d {
                    q_row[j] = hq_p[j] + eh_q[j];
                }
                let r_row = p * n;
                for q in 0..n {
                    let k_q = &hk_psi[q * d..(q + 1) * d];
                    let mut dot = 0.0_f64;
                    for j in 0..d {
                        dot += q_row[j] * k_q[j];
                    }
                    let eq_bias = match b1_opt {
                        Some(b1) => {
                            if r_eff[r_row + q] == 1 {
                                b1
                            } else {
                                b0
                            }
                        }
                        None => {
                            if r_eff[r_row + q] == 1 {
                                b0
                            } else {
                                0.0
                            }
                        }
                    };
                    psi_logits[q] = dot * inv_sqrt_d + eq_bias;
                }
                psi.push(hardmax(&psi_logits)?);
            }

            // Porte d'observation v_h^{obs} (R26.1, P9.3(a), P27.2)
            let obs_valid = match effect_bytes {
                Some(eff) => scratch.verify_obs_canonical_on(eff, &psi)?,
                None => verify_pullback_matrix(&psi, r_eff, n, r_eff, n)?,
            };

            // (Con) Q^h = Psi^h([sigma]) en ordre induit
            let mut seen = vec![false; n];
            for &target in &psi {
                seen[target] = true;
            }
            let q_indices: Vec<usize> = (0..n).filter(|&idx| seen[idx]).collect();
            let n_c = q_indices.len() + n_lat;
            let bank_ok = n_c <= self.config.m_c;

            // Evaluation du moule aveugle et de la porte si les preconditions dures passent
            let can_run_mold = bank_ok && dec_ok && (!self.config.flags.obs_gate || obs_valid);
            let mut mu = Vec::new();
            let mut mold_valid = false;
            let mut cause_bytes = None;

            if can_run_mold {
                let r_c = build_cause_leaf(r_eff, n, &q_indices, &z_ids)?;
                mu = self.eval_blind_mold(&r_c, n_c, coords)?;

                if let Some(eff) = effect_bytes {
                    let cause = scratch
                        .decode_cause(eff, &q_indices, &z_ids)?
                        .ok_or(PhisError::VerificationInvariantFailed(
                            "decode_cause a retourne None malgre dec_ok == true",
                        ))?;
                    mold_valid = scratch.verify_mold_canonical_on(eff, &cause, &mu)?;
                    cause_bytes = Some(cause);
                } else {
                    mold_valid = verify_pullback_matrix(&mu, &r_c, n_c, r_eff, n)?;
                }
            }

            let obs_term = if self.config.flags.obs_gate {
                obs_valid
            } else {
                true
            };
            let accepted = mold_valid && obs_term && bank_ok && dec_ok;

            let head_1based = h + 1;
            heads.push(HeadResult {
                head: head_1based,
                psi,
                q_indices,
                z_ids: z_ids.clone(),
                n_c,
                obs_valid,
                bank_ok,
                dec_ok,
                mu,
                mold_valid,
                accepted,
                cause_bytes,
            });

            if accepted && selected_head.is_none() {
                selected_head = Some(head_1based);
                if short_circuit {
                    break;
                }
            }
        }

        Ok(ForwardResult {
            heads,
            selected_head,
        })
    }
}

/// Construit la feuille de cause R_c par blocs (D17.1, T17.4(c)).
pub fn build_cause_leaf(
    r_eff: &[u8],
    n_eff: usize,
    q_indices: &[usize],
    z_ids: &[usize],
) -> Result<Vec<u8>, PhisError> {
    validate_binary_leaf(r_eff, n_eff, "r_eff")?;
    for &q in q_indices {
        if q >= n_eff {
            return Err(PhisError::IndexOutOfBounds {
                context: "q in Q^h",
                index: q,
                limit: n_eff,
            });
        }
    }
    let n_q = q_indices.len();
    let n_lat = z_ids.len();
    let n_c = n_q.checked_add(n_lat).ok_or(PhisError::Overflow("n_c"))?;
    let total = n_c.checked_mul(n_c).ok_or(PhisError::Overflow("n_c*n_c"))?;
    let mut r_c = vec![0u8; total];

    // Bloc referentiel U_xi R U_xi^T
    for a in 0..n_q {
        let qa = q_indices[a];
        for b in 0..n_q {
            r_c[a * n_c + b] = r_eff[qa * n_eff + q_indices[b]];
        }
    }
    // Bloc latent [1[Z_s = Z_{s'}]]
    for s in 0..n_lat {
        let rs = n_q + s;
        for sp in 0..n_lat {
            let cs = n_q + sp;
            r_c[rs * n_c + cs] = if z_ids[s] == z_ids[sp] { 1 } else { 0 };
        }
    }
    Ok(r_c)
}

/// Construit la feuille jointe R(E || c) par bordement (T17.4(c), P18.2(c)).
pub fn build_joint_leaf(
    r_eff: &[u8],
    n_eff: usize,
    q_indices: &[usize],
    z_ids: &[usize],
) -> Result<Vec<u8>, PhisError> {
    validate_binary_leaf(r_eff, n_eff, "r_eff")?;
    for &q in q_indices {
        if q >= n_eff {
            return Err(PhisError::IndexOutOfBounds {
                context: "q in Q^h",
                index: q,
                limit: n_eff,
            });
        }
    }
    let n_q = q_indices.len();
    let n_lat = z_ids.len();
    let n_tot = n_eff
        .checked_add(n_q)
        .and_then(|v| v.checked_add(n_lat))
        .ok_or(PhisError::Overflow("n_eff + n_c"))?;
    let total = n_tot
        .checked_mul(n_tot)
        .ok_or(PhisError::Overflow("joint leaf size"))?;
    let mut r_j = vec![0u8; total];

    // Bloc (E, E)
    for p in 0..n_eff {
        for q in 0..n_eff {
            r_j[p * n_tot + q] = r_eff[p * n_eff + q];
        }
    }
    // Blocs croises (E, c_ref) et (c_ref, E)
    for p in 0..n_eff {
        for a in 0..n_q {
            let v = r_eff[p * n_eff + q_indices[a]];
            r_j[p * n_tot + (n_eff + a)] = v;
            r_j[(n_eff + a) * n_tot + p] = v;
        }
    }
    // Bloc (c_ref, c_ref)
    for a in 0..n_q {
        let qa = q_indices[a];
        for b in 0..n_q {
            r_j[(n_eff + a) * n_tot + (n_eff + b)] = r_eff[qa * n_eff + q_indices[b]];
        }
    }
    // Bloc (c_lat, c_lat)
    let lat_off = n_eff + n_q;
    for s in 0..n_lat {
        for sp in 0..n_lat {
            r_j[(lat_off + s) * n_tot + (lat_off + sp)] = if z_ids[s] == z_ids[sp] { 1 } else { 0 };
        }
    }
    Ok(r_j)
}

/// Porte matricielle exacte P17.3 en O(n_dst^2) : ReLU(1 - ||U R_src U^T - R_dst||_1) == 1.
pub fn verify_pullback_matrix(
    map: &[usize],
    r_src: &[u8],
    n_src: usize,
    r_dst: &[u8],
    n_dst: usize,
) -> Result<bool, PhisError> {
    if map.len() != n_dst {
        return Err(PhisError::IndexOutOfBounds {
            context: "longueur map != n_dst",
            index: map.len(),
            limit: n_dst,
        });
    }
    validate_binary_leaf(r_src, n_src, "r_src")?;
    validate_binary_leaf(r_dst, n_dst, "r_dst")?;
    for &mp in map {
        if mp >= n_src {
            return Err(PhisError::IndexOutOfBounds {
                context: "map[p]",
                index: mp,
                limit: n_src,
            });
        }
    }

    let mut l1: u64 = 0;
    for p in 0..n_dst {
        let src_row = map[p] * n_src;
        let dst_row = p * n_dst;
        for q in 0..n_dst {
            if r_src[src_row + map[q]] != r_dst[dst_row + q] {
                l1 = l1.saturating_add(1);
            }
        }
    }
    let gate = (1.0_f64 - l1 as f64).max(0.0_f64);
    Ok(gate == 1.0_f64)
}

/// Hardmax deterministe (D15.1) : ex aequo departages par le plus petit indice.
pub fn hardmax(row: &[f64]) -> Result<usize, PhisError> {
    if row.is_empty() {
        return Err(PhisError::InvalidDimension("hardmax sur vecteur vide"));
    }
    let mut best_idx = 0usize;
    let mut best_val = row[0];
    if !best_val.is_finite() {
        return Err(PhisError::NonFiniteValue("hardmax logit"));
    }
    for (i, &v) in row.iter().enumerate().skip(1) {
        if !v.is_finite() {
            return Err(PhisError::NonFiniteValue("hardmax logit"));
        }
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    Ok(best_idx)
}

/// Validation stricte d'une feuille binaire n x n (n >= 1, valeurs dans {0, 1}).
pub fn validate_binary_leaf(r: &[u8], n: usize, context: &'static str) -> Result<(), PhisError> {
    if n == 0 {
        return Err(PhisError::EmptyPerception);
    }
    let exp = n.checked_mul(n).ok_or(PhisError::Overflow(context))?;
    if r.len() != exp {
        return Err(PhisError::IndexOutOfBounds {
            context,
            index: r.len(),
            limit: exp,
        });
    }
    for &v in r {
        if v > 1 {
            return Err(PhisError::InvalidConfig(
                "feuille binaire doit etre a valeurs dans {0, 1}",
            ));
        }
    }
    Ok(())
}

/// Calcule directement la feuille d'egalite R(seq) (utile pour tests et reflexivite).
pub fn equality_leaf(seq: &[u8]) -> Result<Vec<u8>, PhisError> {
    let n = seq.len();
    if n == 0 {
        return Err(PhisError::EmptyPerception);
    }
    let total = n.checked_mul(n).ok_or(PhisError::Overflow("equality_leaf"))?;
    let mut r = vec![0u8; total];
    for p in 0..n {
        let ep = seq[p];
        r[p * n + p] = 1;
        for q in (p + 1)..n {
            if ep == seq[q] {
                r[p * n + q] = 1;
                r[q * n + p] = 1;
            }
        }
    }
    Ok(r)
}

#[inline]
fn slice_span(theta: &[f64], span: Span) -> &[f64] {
    &theta[span.offset..span.end()]
}

fn ensure_all_finite(buf: &[f64], ctx: &'static str) -> Result<(), PhisError> {
    for &v in buf {
        if !v.is_finite() {
            return Err(PhisError::NumericalFault(ctx));
        }
    }
    Ok(())
}

fn matmul_masked(
    a: &[f64],
    mask: &[bool],
    b: &[f64],
    rows: usize,
    inner: usize,
    cols: usize,
    out: &mut [f64],
) {
    for p in 0..rows {
        let out_row = &mut out[p * cols..(p + 1) * cols];
        if !mask[p] {
            out_row.fill(0.0);
            continue;
        }
        let a_row = &a[p * inner..(p + 1) * inner];
        for j in 0..cols {
            let mut acc = 0.0_f64;
            for i in 0..inner {
                acc += a_row[i] * b[i * cols + j];
            }
            out_row[j] = acc;
        }
    }
}

fn layer_norm_row(
    x: &[f64],
    ln_gamma: Option<&[f64]>,
    ln_beta: Option<&[f64]>,
    out: &mut [f64],
) -> Result<(), PhisError> {
    let d = x.len();
    let inv_d = 1.0_f64 / (d as f64);
    let mut sum = 0.0_f64;
    for &v in x {
        if !v.is_finite() {
            return Err(PhisError::NumericalFault("entree LayerNorm non finie"));
        }
        sum += v;
    }
    let mean = sum * inv_d;
    let mut var_sum = 0.0_f64;
    for &v in x {
        let diff = v - mean;
        var_sum += diff * diff;
    }
    let var = var_sum * inv_d;
    let inv_std = 1.0_f64 / (var + LN_EPS).sqrt();
    for j in 0..d {
        let mut y = (x[j] - mean) * inv_std;
        if let Some(g) = ln_gamma {
            y *= g[j];
        }
        if let Some(b) = ln_beta {
            y += b[j];
        }
        out[j] = y;
    }
    Ok(())
}

fn distinct_count_from_leaf(r: &[u8], n: usize) -> usize {
    let mut count = 0usize;
    for p in 0..n {
        let mut seen_before = false;
        for q in 0..p {
            if r[q * n + p] == 1 {
                seen_before = true;
                break;
            }
        }
        if !seen_before {
            count += 1;
        }
    }
    count
}

fn distinct_usize_count(values: &[usize]) -> usize {
    if values.len() <= 1 {
        return values.len();
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mut count = 1usize;
    for i in 1..sorted.len() {
        if sorted[i] != sorted[i - 1] {
            count += 1;
        }
    }
    count
}