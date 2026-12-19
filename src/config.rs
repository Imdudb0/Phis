//! Configuration structurelle, drapeaux R26.1-R26.2 / P28.3 / D15.2',
//! erreurs strictes et schema canonique unique du vecteur plat `theta`.

use std::fmt;

pub const PHIS_MAGIC: [u8; 4] = *b"PHIS";
pub const PHIS_VERSION: u32 = 1;
pub const ALPHABET_SIZE: usize = 256;
pub const LN_EPS: f64 = 1e-5;

#[derive(Debug, Clone, PartialEq)]
pub enum PhisError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated { context: &'static str },
    LengthMismatch { expected: u64, found: u64 },
    ChecksumMismatch,
    TrailingBytes(usize),
    InvalidAlphabet(u32),
    InvalidDimension(&'static str),
    InvalidFlagBits(u8),
    InvalidTag { field: &'static str, tag: u8 },
    InvalidConfig(&'static str),
    Overflow(&'static str),
    NonFiniteValue(&'static str),
    KeyLengthMismatch { matrix: &'static str, expected: usize, found: usize },
    KeyNotOrthogonal { matrix: &'static str, max_err: f64, tol: f64 },
    ThetaLengthMismatch { expected: usize, found: usize },
    EmptyPerception,
    IndexOutOfBounds { context: &'static str, index: usize, limit: usize },
    InvalidCoordinate { i: usize, j: usize },
    MemoryOverflow { i: usize, j: usize, mass: f64 },
    MemoryReadInvalid { i: usize, j: usize, mass: f64, best_val: f64 },
    AddressAlreadyOccupied(usize),
    AddressUnoccupied(usize),
    NumericalFault(&'static str),
    VerificationInvariantFailed(&'static str),
    LambdaConflict { cause_byte: u8, prev_effect: u8, new_effect: u8 },
    Io(String),
}

impl fmt::Display for PhisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PhisError::BadMagic => write!(f, "magique PHIS invalide"),
            PhisError::UnsupportedVersion(v) => write!(f, "version .phis non supportee: {v}"),
            PhisError::Truncated { context } => write!(f, "fichier .phis tronque ({context})"),
            PhisError::LengthMismatch { expected, found } => {
                write!(f, "longueur totale incoherente: attendu {expected}, trouve {found}")
            }
            PhisError::ChecksumMismatch => write!(f, "somme SHA-256 du corps invalide"),
            PhisError::TrailingBytes(n) => write!(f, "octets surnumeraires dans le corps: {n}"),
            PhisError::InvalidAlphabet(b) => write!(f, "taille d'alphabet b invalide: {b} (attendu 256)"),
            PhisError::InvalidDimension(name) => write!(f, "dimension invalide: {name}"),
            PhisError::InvalidFlagBits(bits) => {
                write!(f, "bits de drapeaux reserves non nuls: 0x{bits:02x}")
            }
            PhisError::InvalidTag { field, tag } => {
                write!(f, "etiquette inconnue pour {field}: {tag}")
            }
            PhisError::InvalidConfig(msg) => write!(f, "configuration invalide: {msg}"),
            PhisError::Overflow(msg) => write!(f, "debordement arithmetique: {msg}"),
            PhisError::NonFiniteValue(ctx) => write!(f, "valeur flottante non finie (NaN/Inf): {ctx}"),
            PhisError::KeyLengthMismatch { matrix, expected, found } => {
                write!(f, "taille de cle {matrix} invalide: attendu {expected}, trouve {found}")
            }
            PhisError::KeyNotOrthogonal { matrix, max_err, tol } => {
                write!(f, "cle {matrix} non orthogonale: max|M^T M - I| = {max_err:.3e} > {tol:.3e}")
            }
            PhisError::ThetaLengthMismatch { expected, found } => {
                write!(f, "nombre de parametres theta invalide: attendu {expected}, trouve {found}")
            }
            PhisError::EmptyPerception => {
                write!(f, "perception vide (n=0 hors du domaine D1.2: L >= 1)")
            }
            PhisError::IndexOutOfBounds { context, index, limit } => {
                write!(f, "indice hors bornes ({context}): {index} >= {limit}")
            }
            PhisError::InvalidCoordinate { i, j } => {
                write!(f, "coordonnee 1-basee invalide: ({i}, {j})")
            }
            PhisError::MemoryOverflow { i, j, mass } => {
                write!(f, "debordement / alias memoire detecte en ({i}, {j}): masse = {mass:.6}")
            }
            PhisError::MemoryReadInvalid { i, j, mass, best_val } => {
                write!(
                    f,
                    "lecture memoire non one-hot en ({i}, {j}): masse = {mass:.6}, max = {best_val:.6}"
                )
            }
            PhisError::AddressAlreadyOccupied(a) => {
                write!(f, "adresse feuille deja occupee (violation append-only P12.3(a)): {a}")
            }
            PhisError::AddressUnoccupied(a) => {
                write!(f, "adresse feuille non ecrite: {a}")
            }
            PhisError::NumericalFault(msg) => write!(f, "defaut numerique: {msg}"),
            PhisError::VerificationInvariantFailed(msg) => {
                write!(f, "echec d'assertion interne de verification: {msg}")
            }
            PhisError::LambdaConflict { cause_byte, prev_effect, new_effect } => {
                write!(
                    f,
                    "conflit bijection partielle lambda: cause {cause_byte} -> {prev_effect} vs {new_effect}"
                )
            }
            PhisError::Io(msg) => write!(f, "erreur E/S: {msg}"),
        }
    }
}

impl std::error::Error for PhisError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressingMode {
    /// Adressage replie pour perceptions 1D / fichiers (T13.1(iii), C9).
    Folded = 0,
    /// Adressage par coordonnees rectangulaires 2D (T13.1(ii), C9).
    Coord = 1,
}

impl AddressingMode {
    pub fn from_u8(tag: u8) -> Result<Self, PhisError> {
        match tag {
            0 => Ok(AddressingMode::Folded),
            1 => Ok(AddressingMode::Coord),
            _ => Err(PhisError::InvalidTag { field: "addressing", tag }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Fp32 = 0,
    Fp64 = 1,
}

impl Precision {
    pub fn from_u8(tag: u8) -> Result<Self, PhisError> {
        match tag {
            0 => Ok(Precision::Fp32),
            1 => Ok(Precision::Fp64),
            _ => Err(PhisError::InvalidTag { field: "precision", tag }),
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Precision::Fp32 => 4,
            Precision::Fp64 => 8,
        }
    }

    /// Tolerance max|A^T A - I|_inf au chargement des cles orthogonales.
    pub fn ortho_tol(self) -> f64 {
        match self {
            Precision::Fp32 => 1e-4,
            Precision::Fp64 => 1e-10,
        }
    }

    /// Tolerance de verification d'un vecteur one-hot lu en memoire matricielle.
    pub fn mem_tol(self) -> f64 {
        match self {
            Precision::Fp32 => 1e-3,
            Precision::Fp64 => 1e-8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyMode {
    /// A = I_{d1}, B = I_{d2} (marqueur canon_id).
    CanonId = 0,
    /// Matrices A et B stockees explicitement.
    Explicit = 1,
}

impl KeyMode {
    pub fn from_u8(tag: u8) -> Result<Self, PhisError> {
        match tag {
            0 => Ok(KeyMode::CanonId),
            1 => Ok(KeyMode::Explicit),
            _ => Err(PhisError::InvalidTag { field: "key_mode", tag }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModelFlags {
    /// R26.1 / C18 : active la porte d'observation v_h^{obs} = 1[Psi^h in M(E_sigma)].
    pub obs_gate: bool,
    /// R26.2 : ajoute gain et biais affines (2d par couche) a la LayerNorm de D15.3.
    pub ln_affine: bool,
    /// R26.2 : remplace le scalaire beta^Psi par la paire (beta^Psi_0, beta^Psi_1).
    pub beta_psi_pair: bool,
    /// P28.3 : pose W_Phi = 0 et restreint Gamma a K blocs de similitude plane G_k.
    pub w_phi_zero: bool,
    /// D15.2' / P28.2(c) : ajoute gamma_phase * cos(2*pi*(p-q)/n_c) au moule 1D.
    pub phase_nc: bool,
}

impl ModelFlags {
    const OBS_GATE: u8 = 0x01;
    const LN_AFFINE: u8 = 0x02;
    const BETA_PSI_PAIR: u8 = 0x04;
    const W_PHI_ZERO: u8 = 0x08;
    const PHASE_NC: u8 = 0x10;
    const KNOWN_MASK: u8 = 0x1F;

    pub fn to_byte(self) -> u8 {
        let mut b = 0u8;
        if self.obs_gate {
            b |= Self::OBS_GATE;
        }
        if self.ln_affine {
            b |= Self::LN_AFFINE;
        }
        if self.beta_psi_pair {
            b |= Self::BETA_PSI_PAIR;
        }
        if self.w_phi_zero {
            b |= Self::W_PHI_ZERO;
        }
        if self.phase_nc {
            b |= Self::PHASE_NC;
        }
        b
    }

    pub fn from_byte(b: u8) -> Result<Self, PhisError> {
        if (b & !Self::KNOWN_MASK) != 0 {
            return Err(PhisError::InvalidFlagBits(b));
        }
        Ok(Self {
            obs_gate: (b & Self::OBS_GATE) != 0,
            ln_affine: (b & Self::LN_AFFINE) != 0,
            beta_psi_pair: (b & Self::BETA_PSI_PAIR) != 0,
            w_phi_zero: (b & Self::W_PHI_ZERO) != 0,
            phase_nc: (b & Self::PHASE_NC) != 0,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PhiEncoding {
    /// Phi(i, j) = [i, j] (d_phi = 2), defini sur tout N_{>=1}^2.
    RawCoords,
    /// Phi(i, j) = [cos(w_k.(i,j)), sin(w_k.(i,j))]_{k=0}^{K-1} (d_phi = 2K).
    Fourier { freqs: Vec<(f64, f64)> },
}

impl PhiEncoding {
    pub fn tag(&self) -> u8 {
        match self {
            PhiEncoding::RawCoords => 0,
            PhiEncoding::Fourier { .. } => 1,
        }
    }

    pub fn expected_d_phi(&self) -> usize {
        match self {
            PhiEncoding::RawCoords => 2,
            PhiEncoding::Fourier { freqs } => freqs.len() * 2,
        }
    }

    /// Evalue Phi(i, j) dans `out` (longueur exacte `expected_d_phi()`).
    pub fn eval_into(&self, i_one_based: usize, j_one_based: usize, out: &mut [f64]) {
        let i = i_one_based as f64;
        let j = j_one_based as f64;
        match self {
            PhiEncoding::RawCoords => {
                out[0] = i;
                out[1] = j;
            }
            PhiEncoding::Fourier { freqs } => {
                for (k, &(wx, wy)) in freqs.iter().enumerate() {
                    let angle = wx * i + wy * j;
                    out[2 * k] = angle.cos();
                    out[2 * k + 1] = angle.sin();
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub b: usize,
    pub d1: usize,
    pub d2: usize,
    pub m_c: usize,
    pub addressing: AddressingMode,
    pub precision: Precision,
    pub layers: usize,
    pub d: usize,
    pub d_ff: usize,
    pub d_phi: usize,
    pub heads: usize,
    pub n_bar: usize,
    pub lambda_bar: usize,
    pub flags: ModelFlags,
    pub phi: PhiEncoding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub offset: usize,
    pub len: usize,
}

impl Span {
    pub fn end(self) -> usize {
        self.offset + self.len
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerLayout {
    pub w_q: Span,
    pub w_k: Span,
    pub w_v: Span,
    pub beta_0: usize,
    pub beta_1: usize,
    /// Si `w_phi_zero` : 2K scalaires (alpha_k, beta_k). Sinon : matrice d_phi * d_phi.
    pub gamma: Span,
    pub ln_gamma: Option<Span>,
    pub ln_beta: Option<Span>,
    pub w_1: Span,
    pub c_1: Span,
    pub w_2: Span,
    pub c_2: Span,
}

/// Decoupage canonique exact de `theta`, source unique de verite entre `phis` et `network`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThetaLayout {
    pub w_phi: Option<Span>,
    pub w_c: Span,
    pub rho_eff: Span,
    pub rho_cau: Span,
    pub layers: Vec<LayerLayout>,
    pub e_h: Span,
    pub w_psi_q: Span,
    pub w_psi_k: Span,
    pub beta_psi_0: usize,
    pub beta_psi_1: Option<usize>,
    pub w_n: Span,
    pub w_z: Span,
    pub w_t: Span,
    pub w_d_q: Span,
    pub w_d_k: Span,
    pub gamma_phase: Option<usize>,
    pub total: usize,
}

#[inline]
fn cmul(a: usize, b: usize, msg: &'static str) -> Result<usize, PhisError> {
    a.checked_mul(b).ok_or(PhisError::Overflow(msg))
}

#[inline]
fn cadd(a: usize, b: usize, msg: &'static str) -> Result<usize, PhisError> {
    a.checked_add(b).ok_or(PhisError::Overflow(msg))
}

fn take_span(cursor: &mut usize, len: usize) -> Result<Span, PhisError> {
    let offset = *cursor;
    *cursor = cadd(*cursor, len, "theta_layout")?;
    Ok(Span { offset, len })
}

fn take_scalar(cursor: &mut usize) -> Result<usize, PhisError> {
    let idx = *cursor;
    *cursor = cadd(*cursor, 1, "theta_layout")?;
    Ok(idx)
}

impl ModelConfig {
    /// Capacite scalaire M = d1 * d2 (D12.1, T13.1).
    pub fn capacity_cells(&self) -> Result<usize, PhisError> {
        cmul(self.d1, self.d2, "d1 * d2")
    }

    pub fn validate(&self) -> Result<(), PhisError> {
        if self.b != ALPHABET_SIZE {
            return Err(PhisError::InvalidAlphabet(self.b as u32));
        }
        if self.d1 == 0 {
            return Err(PhisError::InvalidDimension("d1"));
        }
        if self.d2 == 0 {
            return Err(PhisError::InvalidDimension("d2"));
        }
        let _ = self.capacity_cells()?;
        if self.m_c == 0 {
            return Err(PhisError::InvalidDimension("m_c"));
        }
        if self.layers == 0 {
            return Err(PhisError::InvalidDimension("layers"));
        }
        if self.d == 0 {
            return Err(PhisError::InvalidDimension("d"));
        }
        if self.d_ff == 0 {
            return Err(PhisError::InvalidDimension("d_ff"));
        }
        if self.d_phi == 0 {
            return Err(PhisError::InvalidDimension("d_phi"));
        }
        if self.heads == 0 {
            return Err(PhisError::InvalidDimension("heads"));
        }
        if self.lambda_bar == 0 {
            return Err(PhisError::InvalidDimension("lambda_bar"));
        }

        match &self.phi {
            PhiEncoding::RawCoords => {
                if self.d_phi != 2 {
                    return Err(PhisError::InvalidConfig("RawCoords impose d_phi == 2"));
                }
                if self.flags.w_phi_zero {
                    return Err(PhisError::InvalidConfig(
                        "w_phi_zero (P28.3) exige PhiEncoding::Fourier",
                    ));
                }
            }
            PhiEncoding::Fourier { freqs } => {
                if freqs.is_empty() {
                    return Err(PhisError::InvalidConfig("Fourier exige au moins une frequence"));
                }
                let exp = cmul(freqs.len(), 2, "freqs * 2")?;
                if self.d_phi != exp {
                    return Err(PhisError::InvalidConfig("d_phi != 2 * freqs.len()"));
                }
                for &(wx, wy) in freqs {
                    if !wx.is_finite() || !wy.is_finite() {
                        return Err(PhisError::NonFiniteValue("frequence de Fourier"));
                    }
                }
            }
        }

        if self.flags.phase_nc && self.addressing != AddressingMode::Folded {
            return Err(PhisError::InvalidConfig(
                "phase_nc (P28.2(c)) n'est defini qu'en 1D (AddressingMode::Folded)",
            ));
        }

        let _ = self.theta_layout()?;
        Ok(())
    }

    /// Formule exacte P15.4(d) ajustee de R26.2, P28.3 et D15.2'.
    pub fn expected_theta_len(&self) -> Result<usize, PhisError> {
        let d = self.d;
        let d_ff = self.d_ff;
        let d_phi = self.d_phi;
        let l = self.layers;
        let b_heads = self.heads;
        let n_bar = self.n_bar;
        let lam = self.lambda_bar;

        let dd = cmul(d, d, "d*d")?;
        let d_phi_d = cmul(d_phi, d, "d_phi*d")?;
        let d_dff = cmul(d, d_ff, "d*d_ff")?;

        let mut total = 0usize;
        // Entree H^0 : W_Phi (optionnel si P28.3) + w_c + rho_eff + rho_cau
        if !self.flags.w_phi_zero {
            total = cadd(total, d_phi_d, "w_phi")?;
        }
        total = cadd(total, cmul(3, d, "3*d")?, "w_c+rho")?;

        // Couches RAL^L
        let gamma_len = if self.flags.w_phi_zero {
            d_phi
        } else {
            cmul(d_phi, d_phi, "d_phi*d_phi")?
        };
        let mut per_layer = cadd(cmul(3, dd, "3*d*d")?, 2, "qkv+beta")?;
        per_layer = cadd(per_layer, gamma_len, "gamma")?;
        if self.flags.ln_affine {
            per_layer = cadd(per_layer, cmul(2, d, "ln_affine")?, "ln_affine")?;
        }
        per_layer = cadd(per_layer, cmul(2, d_dff, "2*d*d_ff")?, "ffn_w")?;
        per_layer = cadd(per_layer, cadd(d_ff, d, "c1+c2")?, "ffn_b")?;
        total = cadd(total, cmul(l, per_layer, "L*per_layer")?, "layers")?;

        // Tetes Obs : e_h + W_Q^Psi + W_K^Psi + beta^Psi (1 ou 2)
        total = cadd(total, cmul(b_heads, d, "B*d")?, "e_h")?;
        total = cadd(total, cmul(2, dd, "2*d*d obs")?, "obs_qk")?;
        total = cadd(total, if self.flags.beta_psi_pair { 2 } else { 1 }, "beta_psi")?;

        // Tetes latentes : W_n (d*(n_bar+1)) + W_z (n_bar*d*lambda_bar)
        let n_plus_1 = cadd(n_bar, 1, "n_bar+1")?;
        total = cadd(total, cmul(d, n_plus_1, "d*(n_bar+1)")?, "w_n")?;
        let wz_len = cmul(cmul(n_bar, d, "n_bar*d")?, lam, "n_bar*d*lambda_bar")?;
        total = cadd(total, wz_len, "w_z")?;

        // Moule aveugle : W_t + W_Q^D + W_K^D + gamma_phase (optionnel D15.2')
        total = cadd(total, d_phi_d, "w_t")?;
        total = cadd(total, cmul(2, dd, "2*d*d mold")?, "mold_qk")?;
        if self.flags.phase_nc {
            total = cadd(total, 1, "gamma_phase")?;
        }

        Ok(total)
    }

    /// Construit l'indexation canonique exacte de chaque tenseur dans `theta`.
    pub fn theta_layout(&self) -> Result<ThetaLayout, PhisError> {
        let d = self.d;
        let d_ff = self.d_ff;
        let d_phi = self.d_phi;
        let dd = cmul(d, d, "d*d")?;
        let d_phi_d = cmul(d_phi, d, "d_phi*d")?;
        let d_dff = cmul(d, d_ff, "d*d_ff")?;
        let gamma_len = if self.flags.w_phi_zero {
            d_phi
        } else {
            cmul(d_phi, d_phi, "d_phi*d_phi")?
        };

        let mut c = 0usize;
        let w_phi = if self.flags.w_phi_zero {
            None
        } else {
            Some(take_span(&mut c, d_phi_d)?)
        };
        let w_c = take_span(&mut c, d)?;
        let rho_eff = take_span(&mut c, d)?;
        let rho_cau = take_span(&mut c, d)?;

        let mut layers = Vec::with_capacity(self.layers);
        for _ in 0..self.layers {
            let w_q = take_span(&mut c, dd)?;
            let w_k = take_span(&mut c, dd)?;
            let w_v = take_span(&mut c, dd)?;
            let beta_0 = take_scalar(&mut c)?;
            let beta_1 = take_scalar(&mut c)?;
            let gamma = take_span(&mut c, gamma_len)?;
            let (ln_gamma, ln_beta) = if self.flags.ln_affine {
                (Some(take_span(&mut c, d)?), Some(take_span(&mut c, d)?))
            } else {
                (None, None)
            };
            let w_1 = take_span(&mut c, d_dff)?;
            let c_1 = take_span(&mut c, d_ff)?;
            let w_2 = take_span(&mut c, d_dff)?;
            let c_2 = take_span(&mut c, d)?;
            layers.push(LayerLayout {
                w_q,
                w_k,
                w_v,
                beta_0,
                beta_1,
                gamma,
                ln_gamma,
                ln_beta,
                w_1,
                c_1,
                w_2,
                c_2,
            });
        }

        let e_h = take_span(&mut c, cmul(self.heads, d, "B*d")?)?;
        let w_psi_q = take_span(&mut c, dd)?;
        let w_psi_k = take_span(&mut c, dd)?;
        let beta_psi_0 = take_scalar(&mut c)?;
        let beta_psi_1 = if self.flags.beta_psi_pair {
            Some(take_scalar(&mut c)?)
        } else {
            None
        };

        let n_plus_1 = cadd(self.n_bar, 1, "n_bar+1")?;
        let w_n = take_span(&mut c, cmul(d, n_plus_1, "w_n")?)?;
        let w_z = take_span(
            &mut c,
            cmul(cmul(self.n_bar, d, "n_bar*d")?, self.lambda_bar, "w_z")?,
        )?;

        let w_t = take_span(&mut c, d_phi_d)?;
        let w_d_q = take_span(&mut c, dd)?;
        let w_d_k = take_span(&mut c, dd)?;
        let gamma_phase = if self.flags.phase_nc {
            Some(take_scalar(&mut c)?)
        } else {
            None
        };

        Ok(ThetaLayout {
            w_phi,
            w_c,
            rho_eff,
            rho_cau,
            layers,
            e_h,
            w_psi_q,
            w_psi_k,
            beta_psi_0,
            beta_psi_1,
            w_n,
            w_z,
            w_t,
            w_d_q,
            w_d_k,
            gamma_phase,
            total: c,
        })
    }
}