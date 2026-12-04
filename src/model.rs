//! Paramètres persistants du chercheur connexionniste asymétrique équivariant
//! (incluant la couche d'ancrage de spans multi-octets P(t) à 5 portes + conjonction)
//! et de la projection (sauvegardés dans `out/sharp.phis`), plus structure de la
//! cause éphémère sculptée H(T).

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;

use crate::autodiff::{Rng64, Tape, Var};
use crate::seq::{SeqData, SpanUnitSeq};

pub const MAGIC: &[u8; 8] = b"PHISHARP";
pub const FORMAT_VERSION: u32 = 2;

#[derive(Clone, Copy, Debug)]
pub struct ModelConfig {
    pub d_z: usize,            // Dimension du régime causal z_m (défaut: 8)
    pub h_edge: usize,         // Largeur cachée du MLP asymétrique psi_Theta (16)
    pub h_bias: usize,         // Largeur cachée du MLP phi_Theta (8)
    pub w_max_l1: f64,         // Budget L1 entrant par nœud cible dans H(T) (12.0)
    pub t_seek: usize,         // Pas de délibération abductive du chercheur (6)
    pub dep_depth: usize,      // Profondeur O(L*D) pour T_dep et T_abs (5)
    pub max_win_mh: usize,     // Plafond M_H d'une fenêtre exacte phi_sharp (4)
    pub max_win_me: usize,     // Plafond M_E (classes + spans) d'une fenêtre exacte (8)
    pub max_mh: usize,         // Plafond dynamique de M_H en inférence `ask` (8)
    pub max_span_slots: usize, // Nombre max de slots multi-octets M_span dans P(t) (4)
    pub max_span_len: usize,   // Longueur max d'un span composé par conjonction (4)
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            d_z: 8,
            h_edge: 16,
            h_bias: 8,
            w_max_l1: 12.0,
            t_seek: 6,
            dep_depth: 5,
            max_win_mh: 4,
            max_win_me: 8,
            max_mh: 8,
            max_span_slots: 4,
            max_span_len: 4,
        }
    }
}

impl ModelConfig {
    #[inline]
    pub fn in_edge(&self) -> usize {
        // [z_dst (D), z_src (D), rho_dst (3), rho_src (3), k_cur, u_cur, corr_pos, corr_probe]
        2 * self.d_z + 10
    }

    #[inline]
    pub fn in_bias(&self) -> usize {
        // [z_m (D), rho_m (3), b_cur, corr_bias]
        self.d_z + 5
    }

    #[inline]
    pub fn in_span_gate(&self) -> usize {
        // [z_m (D), rho_m (3)] -> 5 portes: (alpha_0, alpha_eq, alpha_conj, alpha_miss, alpha_prune)
        self.d_z + 3
    }
}

/// Règle de dimensionnement dynamique de M_H pour `ask` (zéro prior NL).
pub fn infer_mh_for_seq(seq: &SeqData, cfg: &ModelConfig) -> usize {
    let h_bi = (-seq.l_bi).max(0.0);
    let est = (1.0 + h_bi * 2.5 + (seq.c as f64).log2() * 0.6).round() as usize;
    est.clamp(2, cfg.max_mh)
}

/// Dimensionnement dynamique du nombre de slots multi-octets M_span (zéro prior NL).
pub fn infer_span_slots_for_seq(seq: &SeqData, cfg: &ModelConfig) -> usize {
    if seq.y.len() < 8 {
        return 1.min(cfg.max_span_slots);
    }
    let est = ((seq.y.len() as f64 / 8.0).floor() as usize).max(2);
    est.min(cfg.max_span_slots)
}

/// Layout unique garantissant l'alignement strict entre `Params` (f64) et `ParamsVar` (Tape).
#[derive(Clone, Copy, Debug)]
pub struct ParamLayout {
    pub d_z: usize,
    pub h_edge: usize,
    pub h_bias: usize,
    pub in_edge: usize,
    pub in_bias: usize,
    pub in_span_gate: usize,

    // 1. Couche d'ancrage de spans multi-octets P(t) (égalité, adjacence, conjonction)
    pub w_span_gate: usize, // 5 * (d_z + 3)
    pub b_span_gate: usize, // 5
    pub w_prev_q: usize,    // d_z * d_z (sélection du prédécesseur n < m dans V_E)
    pub w_prev_k: usize,    // d_z * d_z
    pub z_init_span: usize, // d_z (partagé par tous les slots multi-octets -> équivariant)
    pub gamma_seed_raw: usize, // 1 (netteté du recrutement sur r_miss)

    // 2. Passage de messages asymétrique sur le graphe V_E U V_H
    pub w_self: usize,      // d_z * d_z
    pub w_fwd: usize,       // d_z * d_z (W_to)
    pub w_bwd: usize,       // d_z * d_z (W_from != W_to^T)
    pub w_rho: usize,       // d_z * 3
    pub w_u: usize,         // d_z
    pub b_z: usize,         // d_z
    pub z_init_y: usize,    // d_z (partagé par toutes les classes d'octets de base)
    pub z_init_h: usize,    // d_z (partagé par tous les nœuds latents)
    pub alpha_z_raw: usize, // 1

    // 3. MLP asymétrique de sculpture d'arêtes psi_Theta (4 têtes: EE, EH, HE, HH)
    pub psi_w1: usize, // h_edge * in_edge
    pub psi_b1: usize, // h_edge
    pub psi_w2: usize, // 4 * h_edge
    pub psi_b2: usize, // 4

    // 4. MLP de sculpture de biais phi_Theta (2 têtes: b_E, b_H)
    pub phi_w1: usize, // h_bias * in_bias
    pub phi_b1: usize, // h_bias
    pub phi_w2: usize, // 2 * h_bias
    pub phi_b2: usize, // 2

    // 5. Scalaires de dynamique abductive (fatigue, réfutation, sondage, plasticité)
    pub gamma_u_raw: usize,
    pub beta_u_raw: usize,
    pub delta_k_raw: usize,
    pub eta_k_raw: usize,
    pub eta_b_raw: usize,
    pub kappa_sens_raw: usize,
    pub kappa_abd_raw: usize,
    pub init_bi_scale_raw: usize,

    // 6. Projection / Dépliement double onde (Theta_out)
    pub out_w_z: usize,   // d_z
    pub out_w_rho: usize, // 3
    pub out_tau_h_raw: usize,
    pub out_tau_e_raw: usize,
    pub out_beta_h_raw: usize,
    pub out_beta_e_raw: usize,
    pub out_gamma_h_raw: usize,
    pub out_gamma_e_raw: usize,
    pub out_kappa_stop_raw: usize,
    pub out_theta_stop: usize,
    pub out_mix_ee_raw: usize,
    pub out_mix_he_raw: usize,

    pub total: usize,
}

impl ParamLayout {
    pub fn from_config(cfg: &ModelConfig) -> Self {
        let d = cfg.d_z;
        let he = cfg.h_edge;
        let hb = cfg.h_bias;
        let ie = cfg.in_edge();
        let ib = cfg.in_bias();
        let isg = cfg.in_span_gate();

        let mut cur = 0usize;
        let mut alloc = |n: usize| -> usize {
            let off = cur;
            cur += n;
            off
        };

        let w_span_gate = alloc(5 * isg);
        let b_span_gate = alloc(5);
        let w_prev_q = alloc(d * d);
        let w_prev_k = alloc(d * d);
        let z_init_span = alloc(d);
        let gamma_seed_raw = alloc(1);

        let w_self = alloc(d * d);
        let w_fwd = alloc(d * d);
        let w_bwd = alloc(d * d);
        let w_rho = alloc(d * 3);
        let w_u = alloc(d);
        let b_z = alloc(d);
        let z_init_y = alloc(d);
        let z_init_h = alloc(d);
        let alpha_z_raw = alloc(1);

        let psi_w1 = alloc(he * ie);
        let psi_b1 = alloc(he);
        let psi_w2 = alloc(4 * he);
        let psi_b2 = alloc(4);

        let phi_w1 = alloc(hb * ib);
        let phi_b1 = alloc(hb);
        let phi_w2 = alloc(2 * hb);
        let phi_b2 = alloc(2);

        let gamma_u_raw = alloc(1);
        let beta_u_raw = alloc(1);
        let delta_k_raw = alloc(1);
        let eta_k_raw = alloc(1);
        let eta_b_raw = alloc(1);
        let kappa_sens_raw = alloc(1);
        let kappa_abd_raw = alloc(1);
        let init_bi_scale_raw = alloc(1);

        let out_w_z = alloc(d);
        let out_w_rho = alloc(3);
        let out_tau_h_raw = alloc(1);
        let out_tau_e_raw = alloc(1);
        let out_beta_h_raw = alloc(1);
        let out_beta_e_raw = alloc(1);
        let out_gamma_h_raw = alloc(1);
        let out_gamma_e_raw = alloc(1);
        let out_kappa_stop_raw = alloc(1);
        let out_theta_stop = alloc(1);
        let out_mix_ee_raw = alloc(1);
        let out_mix_he_raw = alloc(1);

        Self {
            d_z: d,
            h_edge: he,
            h_bias: hb,
            in_edge: ie,
            in_bias: ib,
            in_span_gate: isg,
            w_span_gate,
            b_span_gate,
            w_prev_q,
            w_prev_k,
            z_init_span,
            gamma_seed_raw,
            w_self,
            w_fwd,
            w_bwd,
            w_rho,
            w_u,
            b_z,
            z_init_y,
            z_init_h,
            alpha_z_raw,
            psi_w1,
            psi_b1,
            psi_w2,
            psi_b2,
            phi_w1,
            phi_b1,
            phi_w2,
            phi_b2,
            gamma_u_raw,
            beta_u_raw,
            delta_k_raw,
            eta_k_raw,
            eta_b_raw,
            kappa_sens_raw,
            kappa_abd_raw,
            init_bi_scale_raw,
            out_w_z,
            out_w_rho,
            out_tau_h_raw,
            out_tau_e_raw,
            out_beta_h_raw,
            out_beta_e_raw,
            out_gamma_h_raw,
            out_gamma_e_raw,
            out_kappa_stop_raw,
            out_theta_stop,
            out_mix_ee_raw,
            out_mix_he_raw,
            total: cur,
        }
    }
}

#[derive(Clone)]
pub struct Params {
    pub cfg: ModelConfig,
    pub layout: ParamLayout,
    pub data: Vec<f64>,
}

impl Params {
    pub fn init_random(cfg: ModelConfig, rng: &mut Rng64) -> Self {
        let layout = ParamLayout::from_config(&cfg);
        let mut data = vec![0.0; layout.total];

        let mut fill_mat = |off: usize, rows: usize, cols: usize, scale: f64| {
            let std = scale / (cols.max(1) as f64).sqrt();
            for i in 0..(rows * cols) {
                data[off + i] = rng.next_normal() * std;
            }
        };

        let d = cfg.d_z;

        // 1. Ancrage multi-octets P(t)
        fill_mat(layout.w_span_gate, 5, layout.in_span_gate, 0.5);
        // Biais initiaux des 5 portes : [alpha_0, alpha_eq, alpha_conj, alpha_miss, alpha_prune]
        data[layout.b_span_gate] = 0.4;      // rétention modérée
        data[layout.b_span_gate + 1] = -0.3; // diffusion d'égalité
        data[layout.b_span_gate + 2] = 0.6;  // conjonction (A_adj prev) * e active dès le départ
        data[layout.b_span_gate + 3] = 0.2;  // recrutement sur résidu manquant
        data[layout.b_span_gate + 4] = 0.3;  // élagage d'impureté
        fill_mat(layout.w_prev_q, d, d, 0.6);
        fill_mat(layout.w_prev_k, d, d, 0.6);
        fill_mat(layout.z_init_span, d, 1, 0.3);
        data[layout.gamma_seed_raw] = 1.0;

        // 2. Passage de messages asymétrique (W_bwd indépendant de W_fwd^T)
        fill_mat(layout.w_self, d, d, 0.5);
        fill_mat(layout.w_fwd, d, d, 0.6);
        fill_mat(layout.w_bwd, d, d, 0.6);
        fill_mat(layout.w_rho, d, 3, 0.8);
        fill_mat(layout.w_u, d, 1, 0.4);
        fill_mat(layout.z_init_y, d, 1, 0.3);
        fill_mat(layout.z_init_h, d, 1, 0.3);
        data[layout.alpha_z_raw] = 0.0;

        // 3 & 4. MLPs de sculpture d'arêtes et de biais
        fill_mat(layout.psi_w1, cfg.h_edge, layout.in_edge, 0.8);
        fill_mat(layout.psi_w2, 4, cfg.h_edge, 0.5);
        fill_mat(layout.phi_w1, cfg.h_bias, layout.in_bias, 0.8);
        fill_mat(layout.phi_w2, 2, cfg.h_bias, 0.4);

        // 5. Dynamique abductive
        data[layout.gamma_u_raw] = -0.8;
        data[layout.beta_u_raw] = -0.5;
        data[layout.delta_k_raw] = -1.2;
        data[layout.eta_k_raw] = 0.4;
        data[layout.eta_b_raw] = -0.2;
        data[layout.kappa_sens_raw] = 0.0;
        data[layout.kappa_abd_raw] = 0.2;
        data[layout.init_bi_scale_raw] = 0.8;

        // 6. Projection double onde
        fill_mat(layout.out_w_z, d, 1, 0.4);
        data[layout.out_w_rho] = 0.5;
        data[layout.out_w_rho + 1] = -0.2;
        data[layout.out_w_rho + 2] = 0.8;
        data[layout.out_tau_h_raw] = -0.5;
        data[layout.out_tau_e_raw] = -0.8;
        data[layout.out_beta_h_raw] = 0.5;
        data[layout.out_beta_e_raw] = 1.0;
        data[layout.out_gamma_h_raw] = -0.5;
        data[layout.out_gamma_e_raw] = 0.5;
        data[layout.out_kappa_stop_raw] = 0.5;
        data[layout.out_theta_stop] = 0.0;
        data[layout.out_mix_ee_raw] = 0.0;
        data[layout.out_mix_he_raw] = 0.0;

        Self { cfg, layout, data }
    }

    pub fn to_vars(&self, tape: &mut Tape) -> ParamsVar {
        let mut vars = Vec::with_capacity(self.data.len());
        for &v in &self.data {
            vars.push(tape.leaf(v));
        }
        ParamsVar {
            cfg: self.cfg,
            layout: self.layout,
            vars,
        }
    }

    pub fn to_detached_vars(&self, tape: &mut Tape) -> ParamsVar {
        let mut vars = Vec::with_capacity(self.data.len());
        for &v in &self.data {
            vars.push(tape.constant(v));
        }
        ParamsVar {
            cfg: self.cfg,
            layout: self.layout,
            vars,
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut f = File::create(path)?;
        f.write_all(MAGIC)?;
        f.write_all(&FORMAT_VERSION.to_le_bytes())?;
        f.write_all(&(self.cfg.d_z as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.h_edge as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.h_bias as u32).to_le_bytes())?;
        f.write_all(&self.cfg.w_max_l1.to_le_bytes())?;
        f.write_all(&(self.cfg.t_seek as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.dep_depth as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.max_win_mh as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.max_win_me as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.max_mh as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.max_span_slots as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.max_span_len as u32).to_le_bytes())?;
        f.write_all(&(self.data.len() as u64).to_le_bytes())?;
        for &v in &self.data {
            f.write_all(&v.to_le_bytes())?;
        }
        f.flush()?;
        Ok(())
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut buf8 = [0u8; 8];
        let mut buf4 = [0u8; 4];

        f.read_exact(&mut buf8)?;
        if &buf8 != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "En-tête binaire PHISHARP invalide",
            ));
        }

        let read_u32 = |file: &mut File, b: &mut [u8; 4]| -> io::Result<u32> {
            file.read_exact(b)?;
            Ok(u32::from_le_bytes(*b))
        };
        let read_u64 = |file: &mut File, b: &mut [u8; 8]| -> io::Result<u64> {
            file.read_exact(b)?;
            Ok(u64::from_le_bytes(*b))
        };
        let read_f64 = |file: &mut File, b: &mut [u8; 8]| -> io::Result<f64> {
            file.read_exact(b)?;
            Ok(f64::from_le_bytes(*b))
        };

        let ver = read_u32(&mut f, &mut buf4)?;
        if ver != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Version de modèle non supportée: {}", ver),
            ));
        }

        let cfg = ModelConfig {
            d_z: read_u32(&mut f, &mut buf4)? as usize,
            h_edge: read_u32(&mut f, &mut buf4)? as usize,
            h_bias: read_u32(&mut f, &mut buf4)? as usize,
            w_max_l1: read_f64(&mut f, &mut buf8)?,
            t_seek: read_u32(&mut f, &mut buf4)? as usize,
            dep_depth: read_u32(&mut f, &mut buf4)? as usize,
            max_win_mh: read_u32(&mut f, &mut buf4)? as usize,
            max_win_me: read_u32(&mut f, &mut buf4)? as usize,
            max_mh: read_u32(&mut f, &mut buf4)? as usize,
            max_span_slots: read_u32(&mut f, &mut buf4)? as usize,
            max_span_len: read_u32(&mut f, &mut buf4)? as usize,
        };
        let layout = ParamLayout::from_config(&cfg);
        let n = read_u64(&mut f, &mut buf8)? as usize;
        if n != layout.total {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Taille de paramètres incohérente: lu {}, attendu {}",
                    n, layout.total
                ),
            ));
        }
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(read_f64(&mut f, &mut buf8)?);
        }
        Ok(Self { cfg, layout, data })
    }
}

#[derive(Clone)]
pub struct ParamsVar {
    pub cfg: ModelConfig,
    pub layout: ParamLayout,
    pub vars: Vec<Var>,
}

impl ParamsVar {
    pub fn extract_grads(&self, tape_grads: &[f64]) -> Vec<f64> {
        self.vars.iter().map(|v| tape_grads[v.0]).collect()
    }
}

/// Cause éphémère sculptée H(T) portée sur le Tape d'autodiff (entraînement).
/// Unifie la couche d'ancrage P(T) = (p_start, p_end) sur M_E = C + M_span nœuds
/// et la TPM dynamique asymétrique sur V_E U V_H.
#[derive(Clone)]
pub struct SculptedCauseVar {
    pub c_bytes: usize,
    pub m_span: usize,
    pub m_e: usize,
    pub m_h: usize,

    // Couche d'ancrage multi-octets P(T)
    pub p_start: Vec<Vec<Var>>,   // [m_e][L]
    pub p_end: Vec<Vec<Var>>,     // [m_e][L]
    pub unit_lens: Vec<usize>,    // [m_e]
    pub span_purity: Vec<Var>,    // [m_e] pureté multi-octets différentiable
    pub unit_gates: Vec<Var>,     // [m_e] porte différentiable g_m in (0, 1] reliant P(T) à la TPM
    pub unit_seq: SpanUnitSeq,    // Segmentation exacte O(L * M_span) + profils Q_E

    // Graphe causal dynamique asymétrique sur V_E U V_H
    pub k_ee: Vec<Vec<Var>>, // [m_e][m_e]
    pub k_eh: Vec<Vec<Var>>, // [m_e][m_h]
    pub b_e: Vec<Var>,       // [m_e]
    pub k_he: Vec<Vec<Var>>, // [m_h][m_e]
    pub k_hh: Vec<Vec<Var>>, // [m_h][m_h]
    pub b_h: Vec<Var>,       // [m_h]

    // Régimes et résidus finaux (pour initialisation de Projection)
    pub z_e: Vec<Vec<Var>>,   // [m_e][d_z]
    pub z_h: Vec<Vec<Var>>,   // [m_h][d_z]
    pub rho_e: Vec<Vec<Var>>, // [m_e][3]
    pub rho_h: Vec<Vec<Var>>, // [m_h][3]
}

/// Version f64 pure (inférence `ask`, évaluation rapide et sélection Danskin).
#[derive(Clone)]
pub struct SculptedCauseF64 {
    pub c_bytes: usize,
    pub m_span: usize,
    pub m_e: usize,
    pub m_h: usize,

    pub p_start: Vec<Vec<f64>>,
    pub p_end: Vec<Vec<f64>>,
    pub unit_lens: Vec<usize>,
    pub span_purity: Vec<f64>,
    pub unit_gates: Vec<f64>,
    pub unit_seq: SpanUnitSeq,

    pub k_ee: Vec<Vec<f64>>,
    pub k_eh: Vec<Vec<f64>>,
    pub b_e: Vec<f64>,
    pub k_he: Vec<Vec<f64>>,
    pub k_hh: Vec<Vec<f64>>,
    pub b_h: Vec<f64>,

    pub z_e: Vec<Vec<f64>>,
    pub z_h: Vec<Vec<f64>>,
    pub rho_e: Vec<Vec<f64>>,
    pub rho_h: Vec<Vec<f64>>,
}

impl SculptedCauseVar {
    pub fn to_f64(&self, tape: &Tape) -> SculptedCauseF64 {
        let mat = |m: &[Vec<Var>]| -> Vec<Vec<f64>> {
            m.iter()
                .map(|row| row.iter().map(|&v| tape.val(v)).collect())
                .collect()
        };
        let vec1 = |v: &[Var]| -> Vec<f64> { v.iter().map(|&x| tape.val(x)).collect() };
        SculptedCauseF64 {
            c_bytes: self.c_bytes,
            m_span: self.m_span,
            m_e: self.m_e,
            m_h: self.m_h,
            p_start: mat(&self.p_start),
            p_end: mat(&self.p_end),
            unit_lens: self.unit_lens.clone(),
            span_purity: vec1(&self.span_purity),
            unit_gates: vec1(&self.unit_gates),
            unit_seq: self.unit_seq.clone(),
            k_ee: mat(&self.k_ee),
            k_eh: mat(&self.k_eh),
            b_e: vec1(&self.b_e),
            k_he: mat(&self.k_he),
            k_hh: mat(&self.k_hh),
            b_h: vec1(&self.b_h),
            z_e: mat(&self.z_e),
            z_h: mat(&self.z_h),
            rho_e: mat(&self.rho_e),
            rho_h: mat(&self.rho_h),
        }
    }
}