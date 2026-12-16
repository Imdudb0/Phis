#![forbid(unsafe_code)]
use std::fmt::Write as _;
use crate::autograd::{NodeId, Param, Tape};
use crate::memory::{
    DynamicMatrixMemory, MemoryParams, NODE_REL_DIM, PAIR_REL_DIM, RelationalPerception,
};
use crate::tensor::{Rng, Tensor, sigmoid};

const EQUIV_DIM: usize = 12;
const POS_PHASE_DIM: usize = 28;

#[derive(Clone, Copy, Debug)]
pub struct ComplexF64 {
    pub re: f64,
    pub im: f64,
}

impl ComplexF64 {
    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn phase(self) -> f64 {
        self.im.atan2(self.re)
    }
}

#[derive(Clone, Debug)]
pub struct OperatorSpectrum {
    pub eigenvalues: Vec<ComplexF64>,
    pub singular_values: Vec<f64>,
    pub spectral_radius: f64,
    pub operator_norm_2: f64,
    pub effective_spectral_rank: f64,
    pub top4_energy_ratio: f64,
    pub top8_energy_ratio: f64,
    pub eigenvalue_trace_sum: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct ModelConfig {
    pub initial_mem_rows: usize,
    pub max_mem_rows: usize,
    pub d_model: usize,
    pub d_hidden: usize,
    pub refl_steps: usize,
    pub conv_eps: f32,
    pub mold_threshold: f32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            initial_mem_rows: 10,
            max_mem_rows: 128,
            d_model: 32,
            d_hidden: 64,
            refl_steps: 7,
            conv_eps: 5e-3,
            mold_threshold: 0.85,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AbductiveConclusion {
    pub operator: Tensor,
    pub raw_operator: Tensor,
    pub seed: Tensor,
    pub memory_snapshot: Tensor,
    pub involution_gate: f32,
    pub calculated_capacity: usize,
    pub effective_memory_rank: f32,
    pub active_width: usize,
    pub reflexive_steps: usize,
    pub convergence_delta: f32,
    pub is_conjecture: bool,
}

impl AbductiveConclusion {
    pub fn spectrum(&self) -> OperatorSpectrum {
        let eigenvalues = compute_nonsymmetric_eigenvalues(&self.operator);
        let singular_values = compute_singular_values(&self.operator);
        let spectral_radius = eigenvalues.first().map(|z| z.abs()).unwrap_or(0.0);
        let operator_norm_2 = singular_values.first().copied().unwrap_or(0.0);
        let eigenvalue_trace_sum: f64 = eigenvalues.iter().map(|z| z.re).sum();
        let total_energy: f64 = singular_values.iter().map(|&s| s * s).sum();
        let fourth_sum: f64 = singular_values.iter().map(|&s| s.powi(4)).sum();
        let effective_spectral_rank = if fourth_sum > 1e-24 {
            (total_energy * total_energy) / fourth_sum
        } else {
            0.0
        };
        let top4_energy: f64 = singular_values.iter().take(4).map(|&s| s * s).sum();
        let top8_energy: f64 = singular_values.iter().take(8).map(|&s| s * s).sum();
        let top4_energy_ratio = if total_energy > 1e-24 {
            top4_energy / total_energy
        } else {
            0.0
        };
        let top8_energy_ratio = if total_energy > 1e-24 {
            top8_energy / total_energy
        } else {
            0.0
        };
        OperatorSpectrum {
            eigenvalues,
            singular_values,
            spectral_radius,
            operator_norm_2,
            effective_spectral_rank,
            top4_energy_ratio,
            top8_energy_ratio,
            eigenvalue_trace_sum,
        }
    }

    pub fn format_verbose_matrix(&self, report: &MoldReport, target_effect: &[u8]) -> String {
        let mut out = String::with_capacity(4096);
        let spec = self.spectrum();
        let d = self.operator.rows;
        let sigma_min = spec.singular_values.last().copied().unwrap_or(0.0);
        let cond_num = if sigma_min > 1e-12 {
            spec.operator_norm_2 / sigma_min
        } else {
            f64::INFINITY
        };
        let _ = writeln!(
            out,
            "\n--- SPECTRE DE L'OPÉRATEUR CAUSAL C ({d}x{d}) ---"
        );
        let _ = writeln!(
            out,
            "Rayon spectral rho(C) : {:.4} | Norme ||C||_2 = sigma_1 : {:.4} | Cond(C) : {:.2}",
            spec.spectral_radius, spec.operator_norm_2, cond_num
        );
        let _ = writeln!(
            out,
            "Rang spectral effectif: {:.2} | Énergie top-4 : {:.1}% | Énergie top-8 : {:.1}% | Somme Re(lambda) : {:.4}",
            spec.effective_spectral_rank,
            spec.top4_energy_ratio * 100.0,
            spec.top8_energy_ratio * 100.0,
            spec.eigenvalue_trace_sum
        );
        let _ = writeln!(
            out,
            "Mode | Valeur propre lambda_k           | |lambda_k| | Angle (rad) | Période T_k   | Singulière sigma_k"
        );
        let _ = writeln!(
            out,
            "-----+----------------------------------+------------+-------------+---------------+-------------------"
        );
        let rows_count = spec.eigenvalues.len().max(spec.singular_values.len());
        for k in 0..rows_count {
            let (eig_str, mod_str, arg_str, period_str) = if let Some(&z) = spec.eigenvalues.get(k)
            {
                let sign = if z.im >= 0.0 { '+' } else { '-' };
                let e_s = format!("{:>9.4} {} {:>8.4}i", z.re, sign, z.im.abs());
                let m_s = format!("{:>10.4}", z.abs());
                let theta = z.phase();
                let a_s = format!("{:>11.4}", theta);
                let p_s = if z.im.abs() > 1e-4 {
                    let period = (2.0 * std::f64::consts::PI) / theta.abs();
                    format!("{:>10.2} pas", period)
                } else if z.re < -1e-4 {
                    "   2.00 (alt)".to_string()
                } else {
                    "   apériodique".to_string()
                };
                (e_s, m_s, a_s, p_s)
            } else {
                (
                    "-".repeat(32),
                    "-".to_string(),
                    "-".to_string(),
                    "-".to_string(),
                )
            };
            let sig_str = spec
                .singular_values
                .get(k)
                .map(|&s| format!("{:>10.4}", s))
                .unwrap_or_else(|| "-".to_string());
            let _ = writeln!(
                out,
                " #{:<2} | {} | {} | {} | {} | {}",
                k + 1,
                eig_str,
                mod_str,
                arg_str,
                period_str,
                sig_str
            );
        }
        let n = report.mold_probs.rows;
        let target_inc = RelationalPerception::incidence_only(target_effect);
        let _ = writeln!(
            out,
            "\n--- MATRICE D'INCIDENCE RÉGÉNÉRÉE R_hat ({n}x{n}) ---"
        );
        let _ = writeln!(
            out,
            "Légende binaire vs R(E) : [1]=vrai positif  [.]=vrai négatif  [+]=faux positif  [-]=faux négatif"
        );
        let _ = write!(out, "i\\j |");
        for j in 0..n {
            let _ = write!(out, "  {:>2} ", j);
        }
        let _ = writeln!(out, " | Binaire vs R(E)");
        let _ = write!(out, "----+");
        for _ in 0..n {
            let _ = write!(out, "-----");
        }
        let _ = writeln!(out, "-+----------------");
        for i in 0..n {
            let _ = write!(out, " {:>2} |", i);
            let mut bin_row = String::with_capacity(n * 2);
            for j in 0..n {
                let p = report.mold_probs.get(i, j);
                let _ = write!(out, " {:.2}", p);
                let pred = p >= 0.5;
                let truth = target_inc.get(i, j) >= 0.5;
                let glyph = match (pred, truth) {
                    (true, true) => '1',
                    (false, false) => '.',
                    (true, false) => '+',
                    (false, true) => '-',
                };
                if j > 0 {
                    bin_row.push(' ');
                }
                bin_row.push(glyph);
            }
            let _ = writeln!(out, " | {}", bin_row);
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct MoldReport {
    pub mold_probs: Tensor,
    pub mold_logits: Tensor,
    pub relational_accuracy: f32,
    pub relational_f1: f32,
    pub incremental_accuracy: f32,
    pub incremental_f1: f32,
    pub bce_loss: f32,
    pub regenerates_effect: bool,
}

#[derive(Clone, Debug)]
pub struct AlphabetSymbol {
    pub class_index: usize,
    pub byte: u8,
    pub observed_positions: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct TransducedStep {
    pub step: usize,
    pub is_extrapolated: bool,
    pub byte: u8,
    pub class_index: usize,
    pub posterior_prob: f32,
    pub mold_affinity: f32,
    pub is_novel_class: bool,
    pub observed_byte: Option<u8>,
}

#[derive(Clone, Debug)]
pub struct SelfExplanationTransduction {
    pub alphabet: Vec<AlphabetSymbol>,
    pub steps: Vec<TransducedStep>,
    pub transduced_bytes: Vec<u8>,
    pub observed_width: usize,
    pub horizon: usize,
    pub observed_symbol_accuracy: f32,
    pub mold_realization_accuracy: f32,
    pub mold_realization_f1: f32,
    pub novel_class_steps: usize,
    pub mean_affinity: f32,
}

impl SelfExplanationTransduction {
    pub fn format_report(&self) -> String {
        let mut out = String::with_capacity(2048);
        let _ = writeln!(
            out,
            "\n--- TRANSDUCTION DE L'AUTO-EXPLICATION SUR L'ALPHABET DE L'EFFET ---"
        );
        let _ = writeln!(
            out,
            "Alphabet Sigma(E)   : {} symbole(s) distinct(s) | Fenêtre observée : {} | Horizon transduit : {}",
            self.alphabet.len(),
            self.observed_width,
            self.horizon
        );
        for sym in &self.alphabet {
            let glyph = format_byte_glyph(sym.byte);
            let _ = writeln!(
                out,
                "  Classe C_{:<2} -> 0x{:02X} ({}) | ancres observées : {:?}",
                sym.class_index, sym.byte, glyph, sym.observed_positions
            );
        }
        let obs_end = self.observed_width.min(self.horizon);
        let obs_slice = &self.transduced_bytes[..obs_end];
        let _ = writeln!(
            out,
            "Séquence (0..{:>2})   : {} | ASCII: \"{}\"",
            obs_end,
            format_hex_bytes(obs_slice),
            format_ascii_preview(obs_slice)
        );
        if self.horizon > obs_end {
            let ext_slice = &self.transduced_bytes[obs_end..];
            let _ = writeln!(
                out,
                "Continuation ({}..{:>2}): {} | ASCII: \"{}\"",
                obs_end,
                self.horizon,
                format_hex_bytes(ext_slice),
                format_ascii_preview(ext_slice)
            );
        }
        let _ = writeln!(
            out,
            "Fidélité effet (0..{}): {:.2}% | Réalisation moule R(E_hat) vs R_hat : acc={:.2}%, F1={:.2}% | Affinité moy.={:.4} | Hors-alphabet={}",
            obs_end,
            self.observed_symbol_accuracy * 100.0,
            self.mold_realization_accuracy * 100.0,
            self.mold_realization_f1 * 100.0,
            self.mean_affinity,
            self.novel_class_steps
        );
        let _ = writeln!(
            out,
            "Pas | Zone    | Transduit     | Classe | Affinité R_hat | P(C_k|R_hat) | Vérification"
        );
        let _ = writeln!(
            out,
            "----+---------+---------------+--------+----------------+--------------+------------------"
        );
        for st in &self.steps {
            let zone = if st.is_extrapolated { "EXTRAP." } else { "OBSERVÉ" };
            let glyph = format_byte_glyph(st.byte);
            let status = if st.is_novel_class {
                "HORS-ALPHABET (<0.5)".to_string()
            } else if let Some(obs) = st.observed_byte {
                if obs == st.byte {
                    "OK (= effet)".to_string()
                } else {
                    format!("ÉCART (effet=0x{:02X})", obs)
                }
            } else {
                "PROJETÉ".to_string()
            };
            let _ = writeln!(
                out,
                "{:>3} | {:<7} | 0x{:02X} ({:<6}) | C_{:<4} | {:>14.4} | {:>11.2}% | {}",
                st.step,
                zone,
                st.byte,
                glyph,
                st.class_index,
                st.mold_affinity,
                st.posterior_prob * 100.0,
                status
            );
        }
        out
    }
}

fn format_byte_glyph(b: u8) -> String {
    if (0x20..=0x7E).contains(&b) {
        format!("'{}'", b as char)
    } else {
        "non-asc".to_string()
    }
}

fn format_hex_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        let _ = write!(s, "{:02X}", b);
    }
    s
}

fn format_ascii_preview(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&b| {
            if (0x20..=0x7E).contains(&b) {
                b as char
            } else {
                '.'
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct AbductionTrace {
    pub workspace_final: NodeId,
    pub workspace_prev: NodeId,
    pub memory_final: NodeId,
    pub causal_operator: NodeId,
    pub causal_seed: NodeId,
    pub sym_alpha_logit: NodeId,
    pub mold_logits: NodeId,
    pub mold_probs: NodeId,
    pub ws_align_logits: NodeId,
}

#[derive(Clone, Debug)]
pub struct PhisharpModel {
    pub config: ModelConfig,
    pub params: Vec<Param>,
    pub mem: MemoryParams,
    pub w_node1: usize,
    pub b_node1: usize,
    pub w_node2: usize,
    pub b_node2: usize,
    pub w_edge1: usize,
    pub b_edge1: usize,
    pub w_edge_bias: usize,
    pub b_edge_bias: usize,
    pub w_edge_msg: usize,
    pub b_edge_msg: usize,
    pub gamma_init: usize,
    pub gamma_refl1: usize,
    pub w_rel_q: usize,
    pub w_rel_k: usize,
    pub w_qw: usize,
    pub w_kw: usize,
    pub w_vw: usize,
    pub w_qm: usize,
    pub w_km: usize,
    pub w_vm: usize,
    pub w_attn_out: usize,
    pub b_attn_out: usize,
    pub gamma_refl2: usize,
    pub w_ff1: usize,
    pub b_ff1: usize,
    pub w_ff2: usize,
    pub b_ff2: usize,
    pub w_ff3: usize,
    pub b_ff3: usize,
    pub gamma_refl_out: usize,
    pub gamma_cause: usize,
    pub gamma_cu1: usize,
    pub gamma_cv1: usize,
    pub gamma_cu2: usize,
    pub gamma_cv2: usize,
    pub gamma_cu3: usize,
    pub gamma_cv3: usize,
    pub gamma_cu4: usize,
    pub gamma_cv4: usize,
    pub gamma_cu5: usize,
    pub gamma_cv5: usize,
    pub gamma_cu6: usize,
    pub gamma_cv6: usize,
    pub gamma_cu8: usize,
    pub gamma_cv8: usize,
    pub gamma_cu_inv: usize,
    pub gamma_cv_inv: usize,
    pub gamma_cqa: usize,
    pub gamma_cka: usize,
    pub gamma_cva: usize,
    pub w_cause_u1: usize,
    pub w_cause_v1: usize,
    pub w_cause_u2: usize,
    pub w_cause_v2: usize,
    pub w_cause_u3: usize,
    pub w_cause_v3: usize,
    pub w_cause_u4: usize,
    pub w_cause_v4: usize,
    pub w_cause_u5: usize,
    pub w_cause_v5: usize,
    pub w_cause_u6: usize,
    pub w_cause_v6: usize,
    pub w_cause_u8: usize,
    pub w_cause_v8: usize,
    pub w_cause_u_inv: usize,
    pub w_cause_v_inv: usize,
    pub w_cause_qa: usize,
    pub w_cause_ka: usize,
    pub w_cause_va: usize,
    pub w_cause_glob: usize,
    pub w_seed_pool: usize,
    pub w_seed_q: usize,
    pub b_seed_q: usize,
    pub gamma_seed: usize,
    pub w_inv_q: usize,
    pub gamma_inv_q: usize,
    pub w_sym_gate: usize,
    pub b_sym_gate: usize,
    pub gamma_z: usize,
    pub gamma_h: usize,
    pub w_h0: usize,
    pub b_h0: usize,
    pub w_zh: usize,
    pub w_z2h: usize,
    pub w_pos_h: usize,
    pub w_pos_g: usize,
    pub wh_g: usize,
    pub bh_g: usize,
    pub b_proj: usize,
    pub w_z2_proj: usize,
    pub w_proj_q: usize,
    pub w_proj_k: usize,
    pub w_proj_v: usize,
    pub gamma_mem_q: usize,
    pub gamma_mem_k: usize,
    pub w_step_g: usize,
    pub b_step_g: usize,
    pub gamma_traj_out: usize,
    pub w_mold_q1: usize,
    pub w_mold_q2: usize,
    pub w_mold_q3: usize,
    pub gamma_mold1: usize,
    pub gamma_mold2: usize,
    pub gamma_mold3: usize,
    pub b_mold: usize,
}

impl PhisharpModel {
    pub fn new(config: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::from_seed(seed);
        let mut params = Vec::with_capacity(140);
        let d = config.d_model;
        let h = config.d_hidden;
        let eq_dim = EQUIV_DIM.min(d);
        let s_node = (1.0 / (NODE_REL_DIM as f32)).sqrt();
        let s_pair = (1.0 / (PAIR_REL_DIM as f32)).sqrt();
        let s_pos = (1.0 / (POS_PHASE_DIM as f32)).sqrt();
        let s_d = (1.0 / (d as f32)).sqrt();
        let s_h = (1.0 / (h as f32)).sqrt();

        let mem = MemoryParams::register(&mut params, config.initial_mem_rows, d, &mut rng);
        let w_node1 = push_param(&mut params, Tensor::randn(NODE_REL_DIM, h, s_node, &mut rng));
        let b_node1 = push_param(&mut params, Tensor::zeros(1, h));
        let w_node2 = push_param(&mut params, Tensor::randn(h, d, s_h, &mut rng));
        let b_node2 = push_param(&mut params, Tensor::zeros(1, d));
        let w_edge1 = push_param(&mut params, Tensor::randn(PAIR_REL_DIM, h, s_pair, &mut rng));
        let b_edge1 = push_param(&mut params, Tensor::zeros(1, h));
        let w_edge_bias = push_param(&mut params, Tensor::randn(h, 1, s_h, &mut rng));
        let b_edge_bias = push_param(&mut params, Tensor::zeros(1, 1));
        let w_edge_msg = push_param(&mut params, Tensor::randn(h, d, s_h, &mut rng));
        let b_edge_msg = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_init = push_param(&mut params, Tensor::ones(1, d));
        let gamma_refl1 = push_param(&mut params, Tensor::ones(1, d));
        let w_rel_q = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_rel_k = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_qw = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_kw = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_vw = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_qm = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_km = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_vm = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_attn_out = push_param(&mut params, Tensor::randn(2 * d, d, s_d * 0.7, &mut rng));
        let b_attn_out = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_refl2 = push_param(&mut params, Tensor::ones(1, d));
        let w_ff1 = push_param(&mut params, Tensor::randn(d, h, s_d, &mut rng));
        let b_ff1 = push_param(&mut params, Tensor::zeros(1, h));
        let w_ff2 = push_param(&mut params, Tensor::randn(d, h, s_d, &mut rng));
        let b_ff2 = push_param(&mut params, Tensor::zeros(1, h));
        let w_ff3 = push_param(&mut params, Tensor::randn(h, d, s_h * 0.7, &mut rng));
        let b_ff3 = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_refl_out = push_param(&mut params, Tensor::ones(1, d));
        let gamma_cause = push_param(&mut params, Tensor::ones(1, d));
        let gamma_cu1 = push_param(&mut params, Tensor::from_vec(1, d, vec![1.10; d]));
        let gamma_cv1 = push_param(&mut params, Tensor::from_vec(1, d, vec![1.10; d]));
        let gamma_cu2 = push_param(&mut params, Tensor::from_vec(1, d, vec![1.05; d]));
        let gamma_cv2 = push_param(&mut params, Tensor::from_vec(1, d, vec![1.05; d]));
        let gamma_cu3 = push_param(&mut params, Tensor::from_vec(1, d, vec![1.00; d]));
        let gamma_cv3 = push_param(&mut params, Tensor::from_vec(1, d, vec![1.00; d]));
        let gamma_cu4 = push_param(&mut params, Tensor::from_vec(1, d, vec![0.95; d]));
        let gamma_cv4 = push_param(&mut params, Tensor::from_vec(1, d, vec![0.95; d]));
        let gamma_cu5 = push_param(&mut params, Tensor::from_vec(1, d, vec![0.90; d]));
        let gamma_cv5 = push_param(&mut params, Tensor::from_vec(1, d, vec![0.90; d]));
        let gamma_cu6 = push_param(&mut params, Tensor::from_vec(1, d, vec![0.88; d]));
        let gamma_cv6 = push_param(&mut params, Tensor::from_vec(1, d, vec![0.88; d]));
        let gamma_cu8 = push_param(&mut params, Tensor::from_vec(1, d, vec![0.85; d]));
        let gamma_cv8 = push_param(&mut params, Tensor::from_vec(1, d, vec![0.85; d]));
        let gamma_cu_inv = push_param(&mut params, Tensor::from_vec(1, d, vec![0.95; d]));
        let gamma_cv_inv = push_param(&mut params, Tensor::from_vec(1, d, vec![0.95; d]));
        let gamma_cqa = push_param(&mut params, Tensor::from_vec(1, d, vec![1.0; d]));
        let gamma_cka = push_param(&mut params, Tensor::from_vec(1, d, vec![1.0; d]));
        let gamma_cva = push_param(&mut params, Tensor::from_vec(1, d, vec![1.0; d]));
        let w_cause_u1 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_v1 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_u2 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_v2 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_u3 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_v3 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_u4 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_v4 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_u5 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_v5 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_u6 = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.9, &mut rng));
        let w_cause_v6 = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.9, &mut rng));
        let w_cause_u8 = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.9, &mut rng));
        let w_cause_v8 = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.9, &mut rng));
        let w_cause_u_inv = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_v_inv = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_qa = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_ka = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_va = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_glob = push_param(&mut params, Tensor::randn(d, d, s_d * 0.4, &mut rng));
        let w_seed_pool = push_param(&mut params, Tensor::randn(d, 1, s_d, &mut rng));
        let w_seed_q = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let b_seed_q = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_seed = push_param(&mut params, Tensor::ones(1, d));
        let w_inv_q = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let gamma_inv_q = push_param(&mut params, Tensor::ones(1, d));
        let w_sym_gate = push_param(&mut params, Tensor::randn(d, 1, s_d * 0.25, &mut rng));
        let b_sym_gate = push_param(&mut params, Tensor::zeros(1, 1));
        let gamma_z = push_param(&mut params, Tensor::ones(1, d));
        let gamma_h = push_param(&mut params, Tensor::ones(1, d));
        let w_h0 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let b_h0 = push_param(&mut params, Tensor::zeros(1, d));
        let w_zh = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.8, &mut rng));
        let w_z2h = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.65, &mut rng));
        let w_pos_h = push_param(&mut params, Tensor::randn(POS_PHASE_DIM, d, s_pos * 0.5, &mut rng));
        let w_pos_g = push_param(&mut params, Tensor::randn(POS_PHASE_DIM, d, s_pos * 0.5, &mut rng));
        let wh_g = push_param(&mut params, Tensor::randn(d, d, s_d * 0.5, &mut rng));
        let bh_g = push_param(&mut params, Tensor::from_vec(1, d, vec![0.7; d]));
        let b_proj = push_param(&mut params, Tensor::zeros(1, d));
        let w_z2_proj = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.55, &mut rng));
        let w_proj_q = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_proj_k = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_proj_v = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let gamma_mem_q = push_param(&mut params, Tensor::from_vec(1, d, vec![2.4; d]));
        let gamma_mem_k = push_param(&mut params, Tensor::from_vec(1, d, vec![2.4; d]));
        let w_step_g = push_param(&mut params, Tensor::randn(d, d, s_d * 0.5, &mut rng));
        let b_step_g = push_param(&mut params, Tensor::from_vec(1, d, vec![0.6; d]));
        let gamma_traj_out = push_param(&mut params, Tensor::ones(1, d));
        let w_mold_q1 = push_param(&mut params, Tensor::orthogonal(d, eq_dim, 1.0, &mut rng));
        let w_mold_q2 = push_param(&mut params, Tensor::orthogonal(d, eq_dim, 1.0, &mut rng));
        let w_mold_q3 = push_param(&mut params, Tensor::orthogonal(d, eq_dim, 1.0, &mut rng));
        let gamma_mold1 = push_param(&mut params, Tensor::from_vec(1, eq_dim, vec![2.35; eq_dim]));
        let gamma_mold2 = push_param(&mut params, Tensor::from_vec(1, eq_dim, vec![2.35; eq_dim]));
        let gamma_mold3 = push_param(&mut params, Tensor::from_vec(1, eq_dim, vec![2.35; eq_dim]));
        let b_mold = push_param(&mut params, Tensor::from_vec(1, 1, vec![-3.10]));

        Self {
            config,
            params,
            mem,
            w_node1,
            b_node1,
            w_node2,
            b_node2,
            w_edge1,
            b_edge1,
            w_edge_bias,
            b_edge_bias,
            w_edge_msg,
            b_edge_msg,
            gamma_init,
            gamma_refl1,
            w_rel_q,
            w_rel_k,
            w_qw,
            w_kw,
            w_vw,
            w_qm,
            w_km,
            w_vm,
            w_attn_out,
            b_attn_out,
            gamma_refl2,
            w_ff1,
            b_ff1,
            w_ff2,
            b_ff2,
            w_ff3,
            b_ff3,
            gamma_refl_out,
            gamma_cause,
            gamma_cu1,
            gamma_cv1,
            gamma_cu2,
            gamma_cv2,
            gamma_cu3,
            gamma_cv3,
            gamma_cu4,
            gamma_cv4,
            gamma_cu5,
            gamma_cv5,
            gamma_cu6,
            gamma_cv6,
            gamma_cu8,
            gamma_cv8,
            gamma_cu_inv,
            gamma_cv_inv,
            gamma_cqa,
            gamma_cka,
            gamma_cva,
            w_cause_u1,
            w_cause_v1,
            w_cause_u2,
            w_cause_v2,
            w_cause_u3,
            w_cause_v3,
            w_cause_u4,
            w_cause_v4,
            w_cause_u5,
            w_cause_v5,
            w_cause_u6,
            w_cause_v6,
            w_cause_u8,
            w_cause_v8,
            w_cause_u_inv,
            w_cause_v_inv,
            w_cause_qa,
            w_cause_ka,
            w_cause_va,
            w_cause_glob,
            w_seed_pool,
            w_seed_q,
            b_seed_q,
            gamma_seed,
            w_inv_q,
            gamma_inv_q,
            w_sym_gate,
            b_sym_gate,
            gamma_z,
            gamma_h,
            w_h0,
            b_h0,
            w_zh,
            w_z2h,
            w_pos_h,
            w_pos_g,
            wh_g,
            bh_g,
            b_proj,
            w_z2_proj,
            w_proj_q,
            w_proj_k,
            w_proj_v,
            gamma_mem_q,
            gamma_mem_k,
            w_step_g,
            b_step_g,
            gamma_traj_out,
            w_mold_q1,
            w_mold_q2,
            w_mold_q3,
            gamma_mold1,
            gamma_mold2,
            gamma_mold3,
            b_mold,
        }
    }

    pub fn zero_grad(&mut self) {
        for p in &mut self.params {
            p.zero_grad();
        }
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        self.params.iter_mut().collect()
    }

    pub fn spawn_memory(&self) -> DynamicMatrixMemory {
        self.mem.spawn_dynamic(&self.params)
    }

    pub fn calculate_memory_capacity(&self, m: &Tensor) -> (usize, f32) {
        self.mem.calculate_capacity(&self.params, m)
    }

    fn encode_perception(
        &self,
        tape: &mut Tape,
        perc: &RelationalPerception,
        m_node: NodeId,
    ) -> (NodeId, NodeId) {
        let w = perc.width;
        let d = self.config.d_model;
        let x_node = tape.push_const(perc.node_features.clone());
        let x_pair = tape.push_const(perc.pair_features.clone());
        let wn1 = tape.push_param(self.w_node1, &self.params[self.w_node1]);
        let bn1 = tape.push_param(self.b_node1, &self.params[self.b_node1]);
        let wn2 = tape.push_param(self.w_node2, &self.params[self.w_node2]);
        let bn2 = tape.push_param(self.b_node2, &self.params[self.b_node2]);
        let nh1 = tape.matmul(x_node, wn1);
        let nh2 = tape.add_row_bias(nh1, bn1);
        let nh3 = tape.silu(nh2);
        let node_emb1 = tape.matmul(nh3, wn2);
        let node_emb = tape.add_row_bias(node_emb1, bn2);

        let we1 = tape.push_param(self.w_edge1, &self.params[self.w_edge1]);
        let be1 = tape.push_param(self.b_edge1, &self.params[self.b_edge1]);
        let web = tape.push_param(self.w_edge_bias, &self.params[self.w_edge_bias]);
        let beb = tape.push_param(self.b_edge_bias, &self.params[self.b_edge_bias]);
        let wem = tape.push_param(self.w_edge_msg, &self.params[self.w_edge_msg]);
        let bem = tape.push_param(self.b_edge_msg, &self.params[self.b_edge_msg]);
        let eh1 = tape.matmul(x_pair, we1);
        let eh2 = tape.add_row_bias(eh1, be1);
        let eh = tape.silu(eh2);
        let edge_logits1 = tape.matmul(eh, web);
        let edge_logits_flat = tape.add_row_bias(edge_logits1, beb);
        let edge_msgs1 = tape.matmul(eh, wem);
        let edge_msgs_flat = tape.add_row_bias(edge_msgs1, bem);

        let a0 = reshape_flat_to_square(tape, edge_logits_flat, w);
        let edge_attn = tape.row_softmax(a0);
        let rel_ctx = aggregate_edge_messages(tape, edge_attn, edge_msgs_flat, w, d);
        let m_active = self.mem.read_active(tape, m_node, w);
        let combined1 = tape.add(node_emb, rel_ctx);
        let combined = tape.add(combined1, m_active);
        let gamma0 = tape.push_param(self.gamma_init, &self.params[self.gamma_init]);
        let w0 = tape.rms_norm(combined, gamma0, 1e-5);
        (w0, a0)
    }

    fn reflexive_step(
        &self,
        tape: &mut Tape,
        workspace: NodeId,
        rel_aff: NodeId,
        m_node: NodeId,
        w: usize,
        step_idx: usize,
    ) -> (NodeId, NodeId, NodeId) {
        let d = self.config.d_model;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let g1 = tape.push_param(self.gamma_refl1, &self.params[self.gamma_refl1]);
        let w_norm = tape.rms_norm(workspace, g1, 1e-5);
        let m_active = self.mem.read_active(tape, m_node, w);

        let wrq = tape.push_param(self.w_rel_q, &self.params[self.w_rel_q]);
        let wrk = tape.push_param(self.w_rel_k, &self.params[self.w_rel_k]);
        let rq = tape.matmul(w_norm, wrq);
        let rk = tape.matmul(w_norm, wrk);
        let ws_aff_raw = tape.matmul_t(rq, rk);
        let ws_aff = tape.scale(ws_aff_raw, inv_sqrt_d);
        let aff_prev_half = tape.scale(rel_aff, 0.5);
        let aff_ws_half = tape.scale(ws_aff, 0.5);
        let rel_aff_next = tape.add(aff_prev_half, aff_ws_half);

        let wqw = tape.push_param(self.w_qw, &self.params[self.w_qw]);
        let wkw = tape.push_param(self.w_kw, &self.params[self.w_kw]);
        let wvw = tape.push_param(self.w_vw, &self.params[self.w_vw]);
        let qw = tape.matmul(w_norm, wqw);
        let kw = tape.matmul(w_norm, wkw);
        let vw = tape.matmul(w_norm, wvw);
        let self_scores1 = tape.matmul_t(qw, kw);
        let self_scores2 = tape.scale(self_scores1, inv_sqrt_d);
        let self_scores = tape.add(self_scores2, rel_aff_next);
        let self_attn = tape.row_softmax(self_scores);
        let h_self = tape.matmul(self_attn, vw);

        let wqm = tape.push_param(self.w_qm, &self.params[self.w_qm]);
        let wkm = tape.push_param(self.w_km, &self.params[self.w_km]);
        let wvm = tape.push_param(self.w_vm, &self.params[self.w_vm]);
        let qm = tape.matmul(w_norm, wqm);
        let km = tape.matmul(m_active, wkm);
        let vm = tape.matmul(m_active, wvm);
        let mem_scores1 = tape.matmul_t(qm, km);
        let mem_scores = tape.scale(mem_scores1, inv_sqrt_d);
        let mem_attn = tape.row_softmax(mem_scores);
        let h_mem = tape.matmul(mem_attn, vm);

        let h_cat = tape.concat_cols(h_self, h_mem);
        let w_ao = tape.push_param(self.w_attn_out, &self.params[self.w_attn_out]);
        let b_ao = tape.push_param(self.b_attn_out, &self.params[self.b_attn_out]);
        let delta_attn1 = tape.matmul(h_cat, w_ao);
        let delta_attn = tape.add_row_bias(delta_attn1, b_ao);
        let w_mid = tape.add(workspace, delta_attn);

        let g2 = tape.push_param(self.gamma_refl2, &self.params[self.gamma_refl2]);
        let w_mid_norm = tape.rms_norm(w_mid, g2, 1e-5);
        let wff1 = tape.push_param(self.w_ff1, &self.params[self.w_ff1]);
        let bff1 = tape.push_param(self.b_ff1, &self.params[self.b_ff1]);
        let wff2 = tape.push_param(self.w_ff2, &self.params[self.w_ff2]);
        let bff2 = tape.push_param(self.b_ff2, &self.params[self.b_ff2]);
        let wff3 = tape.push_param(self.w_ff3, &self.params[self.w_ff3]);
        let bff3 = tape.push_param(self.b_ff3, &self.params[self.b_ff3]);
        let gate_pre1 = tape.matmul(w_mid_norm, wff1);
        let gate_pre2 = tape.add_row_bias(gate_pre1, bff1);
        let gate = tape.silu(gate_pre2);
        let up1 = tape.matmul(w_mid_norm, wff2);
        let up = tape.add_row_bias(up1, bff2);
        let gated = tape.mul(gate, up);
        let ff_out1 = tape.matmul(gated, wff3);
        let ff_out = tape.add_row_bias(ff_out1, bff3);
        let w_raw = tape.add(w_mid, ff_out);
        let g_out = tape.push_param(self.gamma_refl_out, &self.params[self.gamma_refl_out]);
        let w_proj = tape.rms_norm(w_raw, g_out, 1e-5);

        let alpha = (0.65 * 0.45f32.powi(step_idx.min(12) as i32)).clamp(1e-4, 0.75);
        let w_keep = tape.scale(workspace, 1.0 - alpha);
        let w_step = tape.scale(w_proj, alpha);
        let w_next = tape.add(w_keep, w_step);
        let m_next = self
            .mem
            .update_online(tape, &self.params, m_node, w_next, w, d);
        (w_next, rel_aff_next, m_next)
    }

    fn compute_relational_logits(
        &self,
        tape: &mut Tape,
        traj_a: NodeId,
        traj_b: NodeId,
        cols_b: usize,
    ) -> NodeId {
        let eq_dim = EQUIV_DIM.min(self.config.d_model);
        let inv_eq = 1.0 / (eq_dim as f32);
        let w_mq1 = tape.push_param(self.w_mold_q1, &self.params[self.w_mold_q1]);
        let w_mq2 = tape.push_param(self.w_mold_q2, &self.params[self.w_mold_q2]);
        let w_mq3 = tape.push_param(self.w_mold_q3, &self.params[self.w_mold_q3]);
        let gm1 = tape.push_param(self.gamma_mold1, &self.params[self.gamma_mold1]);
        let gm2 = tape.push_param(self.gamma_mold2, &self.params[self.gamma_mold2]);
        let gm3 = tape.push_param(self.gamma_mold3, &self.params[self.gamma_mold3]);
        let b_m = tape.push_param(self.b_mold, &self.params[self.b_mold]);

        let a_lin1 = tape.matmul(traj_a, w_mq1);
        let a_p1 = tape.rms_norm(a_lin1, gm1, 1e-5);
        let b_lin1 = tape.matmul(traj_b, w_mq1);
        let b_p1 = tape.rms_norm(b_lin1, gm1, 1e-5);
        let sim1 = tape.matmul_t(a_p1, b_p1);

        let a_lin2 = tape.matmul(traj_a, w_mq2);
        let a_p2 = tape.rms_norm(a_lin2, gm2, 1e-5);
        let b_lin2 = tape.matmul(traj_b, w_mq2);
        let b_p2 = tape.rms_norm(b_lin2, gm2, 1e-5);
        let sim2 = tape.matmul_t(a_p2, b_p2);

        let a_lin3 = tape.matmul(traj_a, w_mq3);
        let a_p3 = tape.rms_norm(a_lin3, gm3, 1e-5);
        let b_lin3 = tape.matmul(traj_b, w_mq3);
        let b_p3 = tape.rms_norm(b_lin3, gm3, 1e-5);
        let sim3 = tape.matmul_t(a_p3, b_p3);

        let sim_12 = tape.add(sim1, sim2);
        let sim_sum = tape.add(sim_12, sim3);
        let scaled_sim = tape.scale(sim_sum, (1.0 / 3.0) * inv_eq);
        let logits = tape.add_row_bias_2d(scaled_sim, b_m, cols_b);
        let rows_a = tape.tensor(traj_a).rows;
        if rows_a == cols_b {
            let mut diag_boost = vec![0.0f32; rows_a * cols_b];
            for i in 0..rows_a {
                diag_boost[i * cols_b + i] = 16.0;
            }
            let diag_node = tape.push_const(Tensor::from_vec(rows_a, cols_b, diag_boost));
            tape.add(logits, diag_node)
        } else {
            logits
        }
    }

    fn accumulate_lag_operator_indexed(
        &self,
        tape: &mut Tape,
        acc: NodeId,
        w_norm: NodeId,
        positions: &[usize],
        lag: usize,
        w_u_idx: usize,
        w_v_idx: usize,
        g_u_idx: usize,
        g_v_idx: usize,
        lag_scale: f32,
    ) -> NodeId {
        let Some((lag_mat, pair_count)) = build_temporal_lag_matrix(positions, lag) else {
            return acc;
        };
        let gu = tape.push_param(g_u_idx, &self.params[g_u_idx]);
        let gv = tape.push_param(g_v_idx, &self.params[g_v_idx]);
        let wu = tape.push_param(w_u_idx, &self.params[w_u_idx]);
        let wv = tape.push_param(w_v_idx, &self.params[w_v_idx]);

        let u_lin = tape.matmul(w_norm, wu);
        let u = tape.rms_norm(u_lin, gu, 1e-5);
        let v_lin = tape.matmul(w_norm, wv);
        let v = tape.rms_norm(v_lin, gv, 1e-5);

        let l_node = tape.push_const(lag_mat);
        let lv = tape.matmul(l_node, v);
        let u_t = tape.transpose(u);
        let prod = tape.matmul(u_t, lv);
        let term = tape.scale(prod, lag_scale / (pair_count as f32));
        tape.add(acc, term)
    }

    fn synthesize_conclusion(
        &self,
        tape: &mut Tape,
        workspace: NodeId,
        m_node: NodeId,
        positions: &[usize],
        total_span: usize,
    ) -> (NodeId, NodeId, NodeId, NodeId, NodeId) {
        let w = positions.len();
        let d = self.config.d_model;
        let inv_w = 1.0 / (w as f32);
        let inv_d = 1.0 / (d as f32);
        let inv_sqrt_d = inv_d.sqrt();
        let lag_scale = 0.70 * inv_sqrt_d;

        let gc = tape.push_param(self.gamma_cause, &self.params[self.gamma_cause]);
        let w_norm = tape.rms_norm(workspace, gc, 1e-5);

        let gcu1 = tape.push_param(self.gamma_cu1, &self.params[self.gamma_cu1]);
        let gcv1 = tape.push_param(self.gamma_cv1, &self.params[self.gamma_cv1]);
        let wcu1 = tape.push_param(self.w_cause_u1, &self.params[self.w_cause_u1]);
        let wcv1 = tape.push_param(self.w_cause_v1, &self.params[self.w_cause_v1]);
        let u1_lin = tape.matmul(w_norm, wcu1);
        let u1 = tape.rms_norm(u1_lin, gcu1, 1e-5);
        let v1_lin = tape.matmul(w_norm, wcv1);
        let v1 = tape.rms_norm(v1_lin, gcv1, 1e-5);

        let mut trans_multi = if let Some((lag1_mat, cnt1)) = build_temporal_lag_matrix(positions, 1)
        {
            let l1_node = tape.push_const(lag1_mat);
            let lv1 = tape.matmul(l1_node, v1);
            let u1_t = tape.transpose(u1);
            let acc1 = tape.matmul(u1_t, lv1);
            tape.scale(acc1, lag_scale / (cnt1 as f32))
        } else {
            let u1_t = tape.transpose(u1);
            let acc1 = tape.matmul(u1_t, v1);
            tape.scale(acc1, lag_scale)
        };

        let lag_specs: [(usize, usize, usize, usize, usize); 6] = [
            (2, self.w_cause_u2, self.w_cause_v2, self.gamma_cu2, self.gamma_cv2),
            (3, self.w_cause_u3, self.w_cause_v3, self.gamma_cu3, self.gamma_cv3),
            (4, self.w_cause_u4, self.w_cause_v4, self.gamma_cu4, self.gamma_cv4),
            (5, self.w_cause_u5, self.w_cause_v5, self.gamma_cu5, self.gamma_cv5),
            (6, self.w_cause_u6, self.w_cause_v6, self.gamma_cu6, self.gamma_cv6),
            (8, self.w_cause_u8, self.w_cause_v8, self.gamma_cu8, self.gamma_cv8),
        ];
        for (lag, wu, wv, gu, gv) in lag_specs {
            trans_multi = self.accumulate_lag_operator_indexed(
                tape,
                trans_multi,
                w_norm,
                positions,
                lag,
                wu,
                wv,
                gu,
                gv,
                lag_scale * 0.90,
            );
        }

        let trans_local = if let Some((inv_mat, inv_cnt)) =
            build_temporal_mirror_matrix(positions, total_span)
        {
            let gcu_inv = tape.push_param(self.gamma_cu_inv, &self.params[self.gamma_cu_inv]);
            let gcv_inv = tape.push_param(self.gamma_cv_inv, &self.params[self.gamma_cv_inv]);
            let wcu_inv = tape.push_param(self.w_cause_u_inv, &self.params[self.w_cause_u_inv]);
            let wcv_inv = tape.push_param(self.w_cause_v_inv, &self.params[self.w_cause_v_inv]);
            let u_inv_lin = tape.matmul(w_norm, wcu_inv);
            let u_inv = tape.rms_norm(u_inv_lin, gcu_inv, 1e-5);
            let v_inv_lin = tape.matmul(w_norm, wcv_inv);
            let v_inv = tape.rms_norm(v_inv_lin, gcv_inv, 1e-5);
            let inv_node = tape.push_const(inv_mat);
            let v_inv_rev = tape.matmul(inv_node, v_inv);
            let u_inv_t = tape.transpose(u_inv);
            let acc_inv = tape.matmul(u_inv_t, v_inv_rev);
            let trans_inv = tape.scale(acc_inv, lag_scale / (inv_cnt as f32));
            tape.add(trans_multi, trans_inv)
        } else {
            trans_multi
        };

        let gcqa = tape.push_param(self.gamma_cqa, &self.params[self.gamma_cqa]);
        let gcka = tape.push_param(self.gamma_cka, &self.params[self.gamma_cka]);
        let gcva = tape.push_param(self.gamma_cva, &self.params[self.gamma_cva]);
        let wcqa = tape.push_param(self.w_cause_qa, &self.params[self.w_cause_qa]);
        let wcka = tape.push_param(self.w_cause_ka, &self.params[self.w_cause_ka]);
        let wcva = tape.push_param(self.w_cause_va, &self.params[self.w_cause_va]);
        let wcg = tape.push_param(self.w_cause_glob, &self.params[self.w_cause_glob]);

        let qa_lin = tape.matmul(w_norm, wcqa);
        let qa = tape.rms_norm(qa_lin, gcqa, 1e-5);
        let ka_lin = tape.matmul(w_norm, wcka);
        let ka = tape.rms_norm(ka_lin, gcka, 1e-5);
        let va_lin = tape.matmul(w_norm, wcva);
        let va = tape.rms_norm(va_lin, gcva, 1e-5);
        let assoc_scores1 = tape.matmul_t(qa, ka);
        let assoc_scores = tape.scale(assoc_scores1, inv_sqrt_d);
        let assoc_attn = tape.row_softmax(assoc_scores);
        let assoc_vals = tape.matmul(assoc_attn, va);
        let qa_t = tape.transpose(qa);
        let assoc_acc = tape.matmul(qa_t, assoc_vals);
        let trans_assoc = tape.scale(assoc_acc, inv_sqrt_d * inv_w);
        let trans_all = tape.add(trans_local, trans_assoc);

        let ones_row = tape.push_const(Tensor::from_vec(1, w, vec![inv_w; w]));
        let w_mean = tape.matmul(ones_row, w_norm);
        let glob_vec = tape.matmul(w_mean, wcg);
        let glob_outer_raw = tape.outer_product(glob_vec, glob_vec);
        let glob_outer = tape.scale(glob_outer_raw, inv_sqrt_d);
        let c_raw = tape.add(trans_all, glob_outer);
        let causal_op = tape.tanh(c_raw);

        let wsp = tape.push_param(self.w_seed_pool, &self.params[self.w_seed_pool]);
        let pool_logits = tape.matmul(w_norm, wsp);
        let pool_logits_t = tape.transpose(pool_logits);
        let pool_weights = tape.row_softmax(pool_logits_t);
        let w_pooled = tape.matmul(pool_weights, w_norm);
        let w_anchor = tape.slice_rows(w_norm, 0, 1);
        let seed_base = tape.add(w_anchor, w_pooled);

        let wsq = tape.push_param(self.w_seed_q, &self.params[self.w_seed_q]);
        let bsq = tape.push_param(self.b_seed_q, &self.params[self.b_seed_q]);
        let seed_q1 = tape.matmul(seed_base, wsq);
        let seed_q = tape.add_row_bias(seed_q1, bsq);
        let m_active = self.mem.read_active(tape, m_node, w);
        let seed_scores1 = tape.matmul_t(seed_q, m_active);
        let seed_scores = tape.scale(seed_scores1, inv_sqrt_d);
        let seed_attn = tape.row_softmax(seed_scores);
        let seed_mem = tape.matmul(seed_attn, m_active);
        let seed_sum = tape.add(seed_base, seed_mem);
        let gs = tape.push_param(self.gamma_seed, &self.params[self.gamma_seed]);
        let causal_seed = tape.rms_norm(seed_sum, gs, 1e-5);

        let g_tout = tape.push_param(self.gamma_traj_out, &self.params[self.gamma_traj_out]);
        let w_traj_space = tape.rms_norm(workspace, g_tout, 1e-5);
        let sim_logits = self.compute_relational_logits(tape, w_traj_space, w_traj_space, w);
        let p_mat = tape.sigmoid(sim_logits);

        let wi_q = tape.push_param(self.w_inv_q, &self.params[self.w_inv_q]);
        let gi_q = tape.push_param(self.gamma_inv_q, &self.params[self.gamma_inv_q]);
        let w_sg = tape.push_param(self.w_sym_gate, &self.params[self.w_sym_gate]);
        let b_sg = tape.push_param(self.b_sym_gate, &self.params[self.b_sym_gate]);
        let inv_lin = tape.matmul(w_mean, wi_q);
        let inv_feat = tape.rms_norm(inv_lin, gi_q, 1e-5);
        let neural_sym_raw = tape.matmul(inv_feat, w_sg);
        let neural_sym_logit = tape.add_row_bias(neural_sym_raw, b_sg);

        let sym_alpha_logit = if w >= 4 {
            let mut upper_mask = vec![0.0f32; w * w];
            let mut upper_pairs = 0usize;
            for i in 0..w {
                for j in (i + 1)..w {
                    upper_mask[i * w + j] = 1.0;
                    upper_pairs += 1;
                }
            }
            let u_mask_node = tape.push_const(Tensor::from_vec(w, w, upper_mask));
            let p_upper = tape.mul(p_mat, u_mask_node);
            let ones_1xw = tape.push_const(Tensor::ones(1, w));
            let ones_wx1 = tape.push_const(Tensor::ones(w, 1));
            let col_sum = tape.matmul(ones_1xw, p_upper);
            let total_upper = tape.matmul(col_sum, ones_wx1);

            let span = total_span.max(positions[w - 1] + 1).max(w);
            let s_max = (2 * span).saturating_sub(5);
            let mut adiag_scores: Vec<NodeId> = Vec::new();
            for s in 3..=s_max {
                let mut m_vec = vec![0.0f32; w * w];
                let mut cnt_s = 0usize;
                for i in 0..w {
                    let t_i = positions[i];
                    for j in (i + 1)..w {
                        if t_i + positions[j] == s {
                            m_vec[i * w + j] = 1.0;
                            cnt_s += 1;
                        }
                    }
                }
                if cnt_s >= 2 {
                    let m_node_s = tape.push_const(Tensor::from_vec(w, w, m_vec));
                    let masked_s = tape.mul(p_upper, m_node_s);
                    let c_sum = tape.matmul(ones_1xw, masked_s);
                    let s_sum = tape.matmul(c_sum, ones_wx1);
                    let mu_s = tape.scale(s_sum, 1.0 / (cnt_s as f32));
                    let off_sum = tape.sub(total_upper, s_sum);
                    let off_pairs = (upper_pairs.saturating_sub(cnt_s)).max(1) as f32;
                    let mu_off = tape.scale(off_sum, 1.0 / off_pairs);
                    let weighted_off = tape.scale(mu_off, 0.62);
                    let score_s = tape.sub(mu_s, weighted_off);
                    adiag_scores.push(score_s);
                }
            }
            if adiag_scores.is_empty() {
                tape.push_const(Tensor::from_vec(1, 1, vec![-8.0]))
            } else {
                let sr = stack_row_vectors(tape, &adiag_scores);
                let adiag_row = tape.transpose(sr);
                let adiag_temp = tape.scale(adiag_row, 14.0);
                let adiag_weights = tape.row_softmax(adiag_temp);
                let adiag_col = tape.transpose(adiag_row);
                let peak_score = tape.matmul(adiag_weights, adiag_col);
                let thresh_bias = tape.push_const(Tensor::from_vec(1, 1, vec![-0.44]));
                let margin = tape.add(peak_score, thresh_bias);
                let struct_logit = tape.scale(margin, 24.0);
                let neural_scaled = tape.scale(neural_sym_logit, 0.30);
                tape.add(struct_logit, neural_scaled)
            }
        } else {
            tape.push_const(Tensor::from_vec(1, 1, vec![-8.0]))
        };
        let sym_alpha = tape.sigmoid(sym_alpha_logit);
        (causal_op, c_raw, causal_seed, sym_alpha_logit, sym_alpha)
    }

    fn rollout_trajectory(
        &self,
        tape: &mut Tape,
        causal_op: NodeId,
        causal_seed: NodeId,
        sym_alpha: NodeId,
        m_node: NodeId,
        active_w: usize,
        target_len: usize,
    ) -> NodeId {
        let d = self.config.d_model;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let m_active = self.mem.read_active(tape, m_node, active_w);

        let wh0 = tape.push_param(self.w_h0, &self.params[self.w_h0]);
        let bh0 = tape.push_param(self.b_h0, &self.params[self.b_h0]);
        let gz = tape.push_param(self.gamma_z, &self.params[self.gamma_z]);
        let gh = tape.push_param(self.gamma_h, &self.params[self.gamma_h]);
        let wzh = tape.push_param(self.w_zh, &self.params[self.w_zh]);
        let wz2h = tape.push_param(self.w_z2h, &self.params[self.w_z2h]);
        let wph = tape.push_param(self.w_pos_h, &self.params[self.w_pos_h]);
        let wpg = tape.push_param(self.w_pos_g, &self.params[self.w_pos_g]);
        let whg = tape.push_param(self.wh_g, &self.params[self.wh_g]);
        let bhg = tape.push_param(self.bh_g, &self.params[self.bh_g]);
        let b_proj = tape.push_param(self.b_proj, &self.params[self.b_proj]);
        let wz2p = tape.push_param(self.w_z2_proj, &self.params[self.w_z2_proj]);
        let wpk = tape.push_param(self.w_proj_k, &self.params[self.w_proj_k]);
        let wpv = tape.push_param(self.w_proj_v, &self.params[self.w_proj_v]);
        let wpq = tape.push_param(self.w_proj_q, &self.params[self.w_proj_q]);
        let gmk = tape.push_param(self.gamma_mem_k, &self.params[self.gamma_mem_k]);
        let gmq = tape.push_param(self.gamma_mem_q, &self.params[self.gamma_mem_q]);
        let wsg = tape.push_param(self.w_step_g, &self.params[self.w_step_g]);
        let bsg = tape.push_param(self.b_step_g, &self.params[self.b_step_g]);

        let mem_keys_raw = tape.matmul(m_active, wpk);
        let mem_keys = tape.rms_norm(mem_keys_raw, gmk, 1e-5);
        let mem_vals = tape.matmul(m_active, wpv);

        let ones = tape.push_const(Tensor::ones(1, d));
        let alpha_row = tape.matmul(sym_alpha, ones);
        let cause_damp = tape.scale(alpha_row, 0.90);
        let cause_weight = tape.sub(ones, cause_damp);
        let mem_boost = tape.scale(alpha_row, 0.90);
        let mem_weight = tape.add(ones, mem_boost);
        let sym_alpha_val = tape.tensor(sym_alpha).get(0, 0);

        let h0_lin1 = tape.matmul(causal_seed, wh0);
        let h0_lin2 = tape.add_row_bias(h0_lin1, bh0);
        let h0 = tape.tanh(h0_lin2);

        let mut fwd_states: Vec<NodeId> = Vec::with_capacity(target_len);
        fwd_states.push(causal_seed);
        let mut z_curr = causal_seed;
        let mut z_prev2 = causal_seed;
        let mut h_curr = h0;

        for step in 1..target_len {
            let u_z = tape.rms_norm(z_curr, gz, 1e-5);
            let u_z2 = tape.rms_norm(z_prev2, gz, 1e-5);
            let u_h = tape.rms_norm(h_curr, gh, 1e-5);
            let pos_node = tape.push_const(positional_phase_row(step, target_len, sym_alpha_val));

            let h_cause_raw = tape.matmul(u_h, causal_op);
            let h_cause_lin = tape.scale(h_cause_raw, inv_sqrt_d);
            let z_to_h = tape.matmul(u_z, wzh);
            let z2_to_h = tape.matmul(u_z2, wz2h);
            let pos_to_h = tape.matmul(pos_node, wph);
            let h_pre1 = tape.add(h_cause_lin, z_to_h);
            let h_pre2 = tape.add(h_pre1, z2_to_h);
            let h_pre = tape.add(h_pre2, pos_to_h);
            let h_cand = tape.tanh(h_pre);

            let hg_lin1 = tape.matmul(u_h, whg);
            let hg_lin2 = tape.add_row_bias(hg_lin1, bhg);
            let h_gate = tape.sigmoid(hg_lin2);
            let h_keep = tape.sub(ones, h_gate);
            let h_kept = tape.mul(h_keep, u_h);
            let h_next_part = tape.mul(h_gate, h_cand);
            let h_next = tape.add(h_kept, h_next_part);
            let u_h_next = tape.rms_norm(h_next, gh, 1e-5);

            let z_lin_raw = tape.matmul(u_h_next, causal_op);
            let z_lin1 = tape.scale(z_lin_raw, inv_sqrt_d);
            let z2_proj_raw = tape.matmul(u_z2, wz2p);
            let z2_proj = tape.matmul(z2_proj_raw, causal_op);
            let z2_scaled = tape.scale(z2_proj, 0.45 * inv_sqrt_d);
            let z_lin_sum = tape.add(z_lin1, z2_scaled);
            let z_lin2 = tape.add_row_bias(z_lin_sum, b_proj);
            let prop_cause_raw = tape.tanh(z_lin2);
            let prop_cause = tape.mul(cause_weight, prop_cause_raw);

            let q_raw = tape.matmul(u_h_next, wpq);
            let q_step = tape.rms_norm(q_raw, gmq, 1e-5);
            let mem_scores1 = tape.matmul_t(q_step, mem_keys);
            let mem_scores = tape.scale(mem_scores1, inv_sqrt_d);
            let mem_attn = tape.row_softmax(mem_scores);
            let prop_mem_raw = tape.matmul(mem_attn, mem_vals);
            let prop_mem = tape.mul(mem_weight, prop_mem_raw);
            let proposal = tape.add(prop_cause, prop_mem);

            let g_lin1 = tape.matmul(u_h_next, wsg);
            let g_pos = tape.matmul(pos_node, wpg);
            let g_lin_sum = tape.add(g_lin1, g_pos);
            let g_lin2 = tape.add_row_bias(g_lin_sum, bsg);
            let gate = tape.sigmoid(g_lin2);
            let keep = tape.sub(ones, gate);
            let kept_part = tape.mul(keep, u_z);
            let next_part = tape.mul(gate, proposal);
            let z_next = tape.add(kept_part, next_part);

            fwd_states.push(z_next);
            z_prev2 = z_curr;
            z_curr = z_next;
            h_curr = h_next;
        }

        let keep_fwd_row = tape.sub(ones, alpha_row);
        let g_tout = tape.push_param(self.gamma_traj_out, &self.params[self.gamma_traj_out]);
        let mut combined_states: Vec<NodeId> = Vec::with_capacity(target_len);
        for t in 0..target_len {
            let mirror_t = target_len - 1 - t;
            let z_f = fwd_states[t];
            let z_combined = if t <= mirror_t {
                z_f
            } else {
                let z_mirror = fwd_states[mirror_t];
                let part_f = tape.mul(keep_fwd_row, z_f);
                let part_m = tape.mul(alpha_row, z_mirror);
                tape.add(part_f, part_m)
            };
            let z_norm = tape.rms_norm(z_combined, g_tout, 1e-5);
            combined_states.push(z_norm);
        }
        stack_row_vectors(tape, &combined_states)
    }

    pub fn project_mold_on_tape(
        &self,
        tape: &mut Tape,
        causal_op: NodeId,
        causal_seed: NodeId,
        sym_alpha: NodeId,
        m_node: NodeId,
        active_w: usize,
        target_len: usize,
    ) -> (NodeId, NodeId) {
        let z_traj = self.rollout_trajectory(
            tape,
            causal_op,
            causal_seed,
            sym_alpha,
            m_node,
            active_w,
            target_len,
        );
        let mold_logits = self.compute_relational_logits(tape, z_traj, z_traj, target_len);
        let mold_probs = tape.sigmoid(mold_logits);
        (mold_logits, mold_probs)
    }

    pub fn forward_trace(
        &self,
        tape: &mut Tape,
        perc: &RelationalPerception,
        m_init: &Tensor,
        target_len: usize,
    ) -> AbductionTrace {
        let w = perc.width;
        let m0 = tape.push_const(m_init.clone());
        let (w0, a0) = self.encode_perception(tape, perc, m0);
        let (mut w_curr, mut a_curr, mut m_curr) =
            self.reflexive_step(tape, w0, a0, m0, w, 0);
        let mut w_prev = w0;
        let steps = self.config.refl_steps.max(2);
        for k in 1..steps {
            w_prev = w_curr;
            let (w_next, a_next, m_next) =
                self.reflexive_step(tape, w_curr, a_curr, m_curr, w, k);
            w_curr = w_next;
            a_curr = a_next;
            m_curr = m_next;
        }
        let (causal_op, _raw_op, causal_seed, sym_alpha_logit, sym_alpha) =
            self.synthesize_conclusion(tape, w_curr, m_curr, &perc.positions, perc.total_span);
        let z_traj = self.rollout_trajectory(
            tape,
            causal_op,
            causal_seed,
            sym_alpha,
            m_curr,
            w,
            target_len,
        );
        let mold_logits = self.compute_relational_logits(tape, z_traj, z_traj, target_len);
        let mold_probs = tape.sigmoid(mold_logits);
        let z_aligned = select_trajectory_rows(tape, z_traj, &perc.positions, target_len);
        let ws_align_logits = self.compute_relational_logits(tape, z_aligned, w_curr, w);
        AbductionTrace {
            workspace_final: w_curr,
            workspace_prev: w_prev,
            memory_final: m_curr,
            causal_operator: causal_op,
            causal_seed,
            sym_alpha_logit,
            mold_logits,
            mold_probs,
            ws_align_logits,
        }
    }

    pub fn abduce_with_memory(
        &self,
        bytes: &[u8],
        mem: &mut DynamicMatrixMemory,
        is_conjecture: bool,
    ) -> AbductiveConclusion {
        let positions: Vec<usize> = (0..bytes.len()).collect();
        self.abduce_indexed_with_memory(
            bytes,
            &positions,
            bytes.len(),
            mem,
            is_conjecture,
            None,
            1.0,
        )
    }

    pub fn abduce_indexed_with_memory(
        &self,
        bytes: &[u8],
        positions: &[usize],
        total_span: usize,
        mem: &mut DynamicMatrixMemory,
        is_conjecture: bool,
        prev_conclusion: Option<&AbductiveConclusion>,
        prev_error: f32,
    ) -> AbductiveConclusion {
        let cap_before = mem.literal_capacity;
        let perc = RelationalPerception::from_indexed_bytes(bytes, positions, total_span, cap_before);
        let w = perc.width;
        let mut tape = Tape::new();
        let m0 = tape.push_const(mem.matrix.clone());
        let (w0, a0) = self.encode_perception(&mut tape, &perc, m0);
        let (mut w_curr, mut a_curr, mut m_curr) =
            self.reflexive_step(&mut tape, w0, a0, m0, w, 0);
        let mut executed_steps = 1usize;
        let mut delta = relative_frob_diff(tape.tensor(w_curr), tape.tensor(w0));
        let max_steps = self.config.refl_steps.max(2);
        for k in 1..max_steps {
            let (w_next, a_next, m_next) =
                self.reflexive_step(&mut tape, w_curr, a_curr, m_curr, w, k);
            executed_steps += 1;
            delta = relative_frob_diff(tape.tensor(w_next), tape.tensor(w_curr));
            w_curr = w_next;
            a_curr = a_next;
            m_curr = m_next;
            if delta < self.config.conv_eps {
                break;
            }
        }
        let (causal_op_node, raw_op_node, causal_seed_node, _sym_logit, sym_alpha_node) = self
            .synthesize_conclusion(&mut tape, w_curr, m_curr, &perc.positions, perc.total_span);

        let mut raw_operator = tape.tensor(raw_op_node).clone();
        let mut operator = tape.tensor(causal_op_node).clone();
        let mut seed = tape.tensor(causal_seed_node).clone();
        let mut involution_gate = tape.tensor(sym_alpha_node).get(0, 0);

        if let Some(prev) = prev_conclusion {
            if prev.raw_operator.rows == raw_operator.rows
                && prev.raw_operator.cols == raw_operator.cols
                && prev.seed.rows == seed.rows
                && prev.seed.cols == seed.cols
            {
                let err = prev_error.clamp(0.0, 1.0);
                let keep_prev = 0.45 * (1.0 - err) * (1.0 - err);
                if keep_prev > 1e-4 {
                    let keep_new = 1.0 - keep_prev;
                    for (dst, &p_val) in raw_operator
                        .data
                        .iter_mut()
                        .zip(prev.raw_operator.data.iter())
                    {
                        *dst = keep_new * (*dst) + keep_prev * p_val;
                    }
                    let op_data = raw_operator.data.iter().map(|&v| v.tanh()).collect();
                    operator = Tensor::from_vec(raw_operator.rows, raw_operator.cols, op_data);

                    if positions.first().copied() == Some(0) {
                        for (dst, &s_val) in seed.data.iter_mut().zip(prev.seed.data.iter()) {
                            *dst = keep_new * (*dst) + keep_prev * s_val;
                        }
                        let gamma_seed = &self.params[self.gamma_seed].value;
                        seed = apply_rms_norm_1d(&seed, gamma_seed, 1e-5);
                    }
                    involution_gate =
                        keep_new * involution_gate + keep_prev * prev.involution_gate;
                }
            }
        }

        let m_final_tensor = tape.tensor(m_curr).clone();
        let updated_mem = self
            .mem
            .wrap_with_capacity(&self.params, m_final_tensor.clone());
        let grown_mem = self.mem.grow_on_novelty(
            &self.params,
            &updated_mem,
            tape.tensor(w_curr),
            self.config.max_mem_rows,
            0.25,
        );
        *mem = grown_mem;

        AbductiveConclusion {
            operator,
            raw_operator,
            seed,
            memory_snapshot: m_final_tensor,
            involution_gate,
            calculated_capacity: mem.literal_capacity,
            effective_memory_rank: mem.effective_rank,
            active_width: w,
            reflexive_steps: executed_steps,
            convergence_delta: delta,
            is_conjecture,
        }
    }

    pub fn verify_conclusion_since(
        &self,
        conclusion: &AbductiveConclusion,
        target_effect: &[u8],
        prev_len: usize,
    ) -> MoldReport {
        let target_len = target_effect.len();
        assert!(target_len > 0, "Target effect must be non-empty");
        let mut tape = Tape::new();
        let c_node = tape.push_const(conclusion.operator.clone());
        let s_node = tape.push_const(conclusion.seed.clone());
        let m_node = tape.push_const(conclusion.memory_snapshot.clone());
        let sym_alpha =
            tape.push_const(Tensor::from_vec(1, 1, vec![conclusion.involution_gate]));
        let (logits_id, probs_id) = self.project_mold_on_tape(
            &mut tape,
            c_node,
            s_node,
            sym_alpha,
            m_node,
            conclusion.active_width,
            target_len,
        );
        let mold_logits = tape.tensor(logits_id).clone();
        let mold_probs = tape.tensor(probs_id).clone();
        let target_inc = RelationalPerception::incidence_only(target_effect);
        evaluate_mold_since(
            &mold_logits,
            &mold_probs,
            &target_inc,
            self.config.mold_threshold,
            prev_len,
        )
    }

    pub fn verify_conclusion(
        &self,
        conclusion: &AbductiveConclusion,
        target_effect: &[u8],
    ) -> MoldReport {
        self.verify_conclusion_since(conclusion, target_effect, 0)
    }

    pub fn transduce_self_explanation(
        &self,
        conclusion: &AbductiveConclusion,
        perceived_effect: &[u8],
        horizon: usize,
    ) -> SelfExplanationTransduction {
        assert!(!perceived_effect.is_empty(), "Perceived effect must be non-empty");
        assert!(horizon > 0, "Transduction horizon must be non-empty");
        let w = perceived_effect.len();
        let eval_len = horizon.max(w);
        let mut alphabet: Vec<AlphabetSymbol> = Vec::new();
        for (pos, &b) in perceived_effect.iter().enumerate() {
            if let Some(entry) = alphabet.iter_mut().find(|sym| sym.byte == b) {
                entry.observed_positions.push(pos);
            } else {
                let class_index = alphabet.len();
                alphabet.push(AlphabetSymbol {
                    class_index,
                    byte: b,
                    observed_positions: vec![pos],
                });
            }
        }
        let mut tape = Tape::new();
        let c_node = tape.push_const(conclusion.operator.clone());
        let s_node = tape.push_const(conclusion.seed.clone());
        let m_node = tape.push_const(conclusion.memory_snapshot.clone());
        let sym_alpha =
            tape.push_const(Tensor::from_vec(1, 1, vec![conclusion.involution_gate]));
        let (logits_id, probs_id) = self.project_mold_on_tape(
            &mut tape,
            c_node,
            s_node,
            sym_alpha,
            m_node,
            conclusion.active_width,
            eval_len,
        );
        let mold_logits = tape.tensor(logits_id);
        let mold_probs = tape.tensor(probs_id);

        let mut steps = Vec::with_capacity(horizon);
        let mut transduced_bytes = Vec::with_capacity(horizon);
        let mut observed_correct = 0usize;
        let mut novel_class_steps = 0usize;
        let mut affinity_sum = 0.0f32;

        for t in 0..horizon {
            let mut class_logits = Vec::with_capacity(alphabet.len());
            let mut class_affinities = Vec::with_capacity(alphabet.len());
            for sym in &alphabet {
                let mut logit_sum = 0.0f32;
                let mut prob_sum = 0.0f32;
                let cnt = sym.observed_positions.len() as f32;
                for &anchor in &sym.observed_positions {
                    let sym_l = 0.5 * (mold_logits.get(t, anchor) + mold_logits.get(anchor, t));
                    let sym_p = 0.5 * (mold_probs.get(t, anchor) + mold_probs.get(anchor, t));
                    logit_sum += sym_l;
                    prob_sum += sym_p;
                }
                class_logits.push(logit_sum / cnt);
                class_affinities.push(prob_sum / cnt);
            }
            let mut best_k = 0usize;
            let mut max_logit = f32::NEG_INFINITY;
            for (k, &lg) in class_logits.iter().enumerate() {
                if lg > max_logit {
                    max_logit = lg;
                    best_k = k;
                }
            }
            let mut exp_sum = 0.0f32;
            for &lg in &class_logits {
                exp_sum += (lg - max_logit).exp();
            }
            let posterior_prob = if exp_sum > 0.0 {
                ((class_logits[best_k] - max_logit).exp() / exp_sum).clamp(0.0, 1.0)
            } else {
                1.0 / (alphabet.len().max(1) as f32)
            };
            let mold_affinity = class_affinities[best_k];
            let is_novel_class = mold_affinity < 0.5;
            if is_novel_class {
                novel_class_steps += 1;
            }
            affinity_sum += mold_affinity;
            let byte = alphabet[best_k].byte;
            let is_extrapolated = t >= w;
            let observed_byte = if t < w {
                let obs = perceived_effect[t];
                if obs == byte {
                    observed_correct += 1;
                }
                Some(obs)
            } else {
                None
            };
            transduced_bytes.push(byte);
            steps.push(TransducedStep {
                step: t,
                is_extrapolated,
                byte,
                class_index: best_k,
                posterior_prob,
                mold_affinity,
                is_novel_class,
                observed_byte,
            });
        }

        let obs_compared = w.min(horizon).max(1);
        let observed_symbol_accuracy = (observed_correct as f32) / (obs_compared as f32);
        let transduced_inc = RelationalPerception::incidence_only(&transduced_bytes);
        let mut rel_correct = 0usize;
        let mut rel_total = 0usize;
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_count = 0usize;
        for i in 0..horizon {
            for j in 0..horizon {
                let pred_eq = transduced_inc.get(i, j) >= 0.5;
                let mold_eq = mold_probs.get(i, j) >= 0.5;
                if pred_eq == mold_eq {
                    rel_correct += 1;
                }
                rel_total += 1;
                if i != j {
                    match (pred_eq, mold_eq) {
                        (true, true) => tp += 1,
                        (true, false) => fp += 1,
                        (false, true) => fn_count += 1,
                        (false, false) => {}
                    }
                }
            }
        }
        let mold_realization_accuracy = (rel_correct as f32) / (rel_total.max(1) as f32);
        let denom_f1 = 2 * tp + fp + fn_count;
        let mold_realization_f1 = if denom_f1 == 0 {
            1.0
        } else {
            (2 * tp) as f32 / (denom_f1 as f32)
        };
        let mean_affinity = affinity_sum / (horizon as f32);
        SelfExplanationTransduction {
            alphabet,
            steps,
            transduced_bytes,
            observed_width: w,
            horizon,
            observed_symbol_accuracy,
            mold_realization_accuracy,
            mold_realization_f1,
            novel_class_steps,
            mean_affinity,
        }
    }
}

fn positional_phase_row(
    step: usize,
    target_len: usize,
    sym_alpha_val: f32,
) -> Tensor {
    let two_pi = 2.0 * std::f32::consts::PI;
    let alpha = sym_alpha_val.clamp(0.0, 1.0);
    let step_f = step as f32;
    let causal_frac = step_f / (step_f + 32.0);
    let causal_a1 = two_pi * step_f / 61.0;
    let mirror_denom = (target_len.max(2) - 1) as f32;
    let mirror_frac = (step_f / mirror_denom).clamp(0.0, 1.0);
    let mirror_a1 = two_pi * step_f / (target_len.max(1) as f32);

    let frac = (1.0 - alpha) * causal_frac + alpha * mirror_frac;
    let a1 = (1.0 - alpha) * causal_a1 + alpha * mirror_a1;

    let mut v = vec![0.0f32; POS_PHASE_DIM];
    v[0] = frac;
    v[1] = 1.0 - frac;
    v[2] = a1.sin();
    v[3] = a1.cos();
    let a2 = 2.0 * a1;
    v[4] = a2.sin();
    v[5] = a2.cos();

    let periods = [2.0f32, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 16.0];
    for (idx, &p) in periods.iter().enumerate() {
        let angle = two_pi * step_f / p;
        v[6 + 2 * idx] = angle.sin();
        v[6 + 2 * idx + 1] = angle.cos();
    }
    Tensor::from_vec(1, POS_PHASE_DIM, v)
}

fn build_temporal_lag_matrix(positions: &[usize], lag: usize) -> Option<(Tensor, usize)> {
    let w = positions.len();
    if w <= 1 {
        return None;
    }
    let mut data = vec![0.0f32; w * w];
    let mut count = 0usize;
    let mut b = 1usize;
    for a in 0..w {
        let target_t = positions[a] + lag;
        while b < w && positions[b] < target_t {
            b += 1;
        }
        if b < w && positions[b] == target_t {
            data[a * w + b] = 1.0;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some((Tensor::from_vec(w, w, data), count))
    }
}

fn build_temporal_mirror_matrix(
    positions: &[usize],
    total_span: usize,
) -> Option<(Tensor, usize)> {
    let w = positions.len();
    if w == 0 || total_span == 0 {
        return None;
    }
    let span = total_span.max(positions[w - 1] + 1);
    let last_t = span - 1;
    let mut data = vec![0.0f32; w * w];
    let mut count = 0usize;
    for a in 0..w {
        let t_a = positions[a];
        if t_a <= last_t {
            let mirror_t = last_t - t_a;
            if let Ok(b) = positions.binary_search(&mirror_t) {
                data[a * w + b] = 1.0;
                count += 1;
            }
        }
    }
    if count == 0 {
        None
    } else {
        Some((Tensor::from_vec(w, w, data), count))
    }
}

fn select_trajectory_rows(
    tape: &mut Tape,
    z_traj: NodeId,
    positions: &[usize],
    target_len: usize,
) -> NodeId {
    let w = positions.len();
    let is_contiguous = w <= target_len && positions.iter().enumerate().all(|(i, &t)| i == t);
    if is_contiguous {
        return tape.slice_rows(z_traj, 0, w);
    }
    let mut sel = vec![0.0f32; w * target_len];
    for (k, &t) in positions.iter().enumerate() {
        assert!(
            t < target_len,
            "Selected coordinate ({t}) exceeds trajectory length ({target_len})"
        );
        sel[k * target_len + t] = 1.0;
    }
    let sel_node = tape.push_const(Tensor::from_vec(w, target_len, sel));
    tape.matmul(sel_node, z_traj)
}

fn apply_rms_norm_1d(x: &Tensor, gamma: &Tensor, eps: f32) -> Tensor {
    assert_eq!(x.rows, 1);
    assert_eq!(gamma.rows, 1);
    assert_eq!(x.cols, gamma.cols);
    let cols = x.cols;
    let sq_mean = x.data.iter().map(|v| v * v).sum::<f32>() / (cols as f32);
    let inv_rms = 1.0 / (sq_mean + eps).sqrt();
    let data = x
        .data
        .iter()
        .zip(gamma.data.iter())
        .map(|(&v, &g)| v * inv_rms * g)
        .collect();
    Tensor::from_vec(1, cols, data)
}

pub fn evaluate_mold_since(
    mold_logits: &Tensor,
    mold_probs: &Tensor,
    target_incidence: &Tensor,
    threshold: f32,
    prev_len: usize,
) -> MoldReport {
    let n = target_incidence.rows;
    assert_eq!((n, n), (mold_probs.rows, mold_probs.cols));
    let prev = prev_len.min(n);
    let mut correct = 0usize;
    let mut total = 0usize;
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_count = 0usize;
    let mut inc_correct = 0usize;
    let mut inc_total = 0usize;
    let mut inc_tp = 0usize;
    let mut inc_fp = 0usize;
    let mut inc_fn = 0usize;
    let mut bce_sum = 0.0f32;

    for i in 0..n {
        for j in 0..n {
            let z = mold_logits.get(i, j);
            let p = mold_probs.get(i, j);
            let t = target_incidence.get(i, j);
            let bce = z.max(0.0) - z * t + (1.0 + (-z.abs()).exp()).ln();
            bce_sum += bce;
            let pred_bin = p >= 0.5;
            let true_bin = t >= 0.5;
            if pred_bin == true_bin {
                correct += 1;
            }
            total += 1;
            if i != j {
                let is_new_pair = prev > 0 && i.max(j) >= prev;
                if is_new_pair {
                    if pred_bin == true_bin {
                        inc_correct += 1;
                    }
                    inc_total += 1;
                }
                match (pred_bin, true_bin) {
                    (true, true) => {
                        tp += 1;
                        if is_new_pair {
                            inc_tp += 1;
                        }
                    }
                    (true, false) => {
                        fp += 1;
                        if is_new_pair {
                            inc_fp += 1;
                        }
                    }
                    (false, true) => {
                        fn_count += 1;
                        if is_new_pair {
                            inc_fn += 1;
                        }
                    }
                    (false, false) => {}
                }
            }
        }
    }

    let relational_accuracy = (correct as f32) / (total.max(1) as f32);
    let denom_f1 = 2 * tp + fp + fn_count;
    let relational_f1 = if denom_f1 == 0 {
        1.0
    } else {
        (2 * tp) as f32 / (denom_f1 as f32)
    };
    let (incremental_accuracy, incremental_f1) = if inc_total > 0 {
        let acc = (inc_correct as f32) / (inc_total.max(1) as f32);
        let inc_denom = 2 * inc_tp + inc_fp + inc_fn;
        let f1 = if inc_denom == 0 {
            1.0
        } else {
            (2 * inc_tp) as f32 / (inc_denom as f32)
        };
        (acc, f1)
    } else {
        (relational_accuracy, relational_f1)
    };
    let bce_loss = bce_sum / (total.max(1) as f32);
    let global_ok = relational_accuracy >= threshold && relational_f1 >= (threshold * 0.90);
    let inc_ok = incremental_accuracy >= threshold && incremental_f1 >= (threshold * 0.90);
    let regenerates_effect = global_ok && inc_ok;

    MoldReport {
        mold_probs: mold_probs.clone(),
        mold_logits: mold_logits.clone(),
        relational_accuracy,
        relational_f1,
        incremental_accuracy,
        incremental_f1,
        bce_loss,
        regenerates_effect,
    }
}

pub fn evaluate_mold(
    mold_logits: &Tensor,
    mold_probs: &Tensor,
    target_incidence: &Tensor,
    threshold: f32,
) -> MoldReport {
    evaluate_mold_since(mold_logits, mold_probs, target_incidence, threshold, 0)
}

fn compute_nonsymmetric_eigenvalues(mat: &Tensor) -> Vec<ComplexF64> {
    let n = mat.rows;
    assert_eq!(n, mat.cols, "Eigenvalues require a square matrix");
    if n == 0 {
        return Vec::new();
    }
    let mut h: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| mat.get(i, j) as f64).collect())
        .collect();
    if n > 2 {
        for k in 0..(n - 2) {
            let m_len = n - k - 1;
            let mut v = vec![0.0f64; m_len];
            let mut norm_sq = 0.0f64;
            for r in 0..m_len {
                v[r] = h[k + 1 + r][k];
                norm_sq += v[r] * v[r];
            }
            let norm = norm_sq.sqrt();
            if norm <= 1e-30 {
                continue;
            }
            let alpha = if v[0] >= 0.0 { -norm } else { norm };
            v[0] -= alpha;
            let u_norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if u_norm <= 1e-30 {
                continue;
            }
            for x in &mut v {
                *x /= u_norm;
            }
            for j in k..n {
                let mut dot = 0.0;
                for r in 0..m_len {
                    dot += v[r] * h[k + 1 + r][j];
                }
                let two_dot = 2.0 * dot;
                for r in 0..m_len {
                    h[k + 1 + r][j] -= two_dot * v[r];
                }
            }
            for i in 0..n {
                let mut dot = 0.0;
                for r in 0..m_len {
                    dot += h[i][k + 1 + r] * v[r];
                }
                let two_dot = 2.0 * dot;
                for r in 0..m_len {
                    h[i][k + 1 + r] -= two_dot * v[r];
                }
            }
        }
    }
    let mut eigs = Vec::with_capacity(n);
    let mut m = n;
    let mut iter_count = 0usize;
    while m > 0 {
        if m == 1 {
            eigs.push(ComplexF64 {
                re: h[0][0],
                im: 0.0,
            });
            break;
        }
        let mut l = m - 1;
        while l > 0 {
            let tst = h[l - 1][l - 1].abs() + h[l][l].abs();
            let tol = if tst > 0.0 { 1e-13 * tst } else { 1e-15 };
            if h[l][l - 1].abs() <= tol {
                h[l][l - 1] = 0.0;
                break;
            }
            l -= 1;
        }
        if l == m - 1 {
            eigs.push(ComplexF64 {
                re: h[m - 1][m - 1],
                im: 0.0,
            });
            m -= 1;
            iter_count = 0;
            continue;
        }
        if l == m - 2 {
            let (e1, e2) = eig_2x2(
                h[m - 2][m - 2],
                h[m - 2][m - 1],
                h[m - 1][m - 2],
                h[m - 1][m - 1],
            );
            eigs.push(e1);
            eigs.push(e2);
            m -= 2;
            iter_count = 0;
            continue;
        }
        iter_count += 1;
        if iter_count > 600 {
            let mut idx = l;
            while idx < m {
                if idx + 1 < m && h[idx + 1][idx].abs() > 1e-12 {
                    let (e1, e2) = eig_2x2(
                        h[idx][idx],
                        h[idx][idx + 1],
                        h[idx + 1][idx],
                        h[idx + 1][idx + 1],
                    );
                    eigs.push(e1);
                    eigs.push(e2);
                    idx += 2;
                } else {
                    eigs.push(ComplexF64 {
                        re: h[idx][idx],
                        im: 0.0,
                    });
                    idx += 1;
                }
            }
            break;
        }
        let a11 = h[m - 2][m - 2];
        let a12 = h[m - 2][m - 1];
        let a21 = h[m - 1][m - 2];
        let a22 = h[m - 1][m - 1];
        let (s, t) = if iter_count % 15 == 0 {
            let w = h[m - 1][m - 2].abs() + h[m - 2][m - 3].abs();
            (1.5 * w, w * w)
        } else {
            (a11 + a22, a11 * a22 - a12 * a21)
        };
        let h00 = h[l][l];
        let h10 = h[l + 1][l];
        let h01 = h[l][l + 1];
        let h11 = h[l + 1][l + 1];
        let h21 = h[l + 2][l + 1];
        let mut x = h00 * h00 + h01 * h10 - s * h00 + t;
        let mut y = h10 * (h00 + h11 - s);
        let mut z = h10 * h21;
        for k in l..(m - 1) {
            let nr = (m - k).min(3);
            let v = if nr == 3 { [x, y, z] } else { [x, y, 0.0] };
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if norm > 1e-30 {
                let alpha = if v[0] >= 0.0 { -norm } else { norm };
                let u0 = v[0] - alpha;
                let u1 = v[1];
                let u2 = v[2];
                let u_norm = (u0 * u0 + u1 * u1 + u2 * u2).sqrt();
                if u_norm > 1e-30 {
                    let u = [u0 / u_norm, u1 / u_norm, u2 / u_norm];
                    let col_start = if k > l { k - 1 } else { l };
                    for j in col_start..n {
                        let mut dot = 0.0;
                        for r in 0..nr {
                            dot += u[r] * h[k + r][j];
                        }
                        let two_dot = 2.0 * dot;
                        for r in 0..nr {
                            h[k + r][j] -= two_dot * u[r];
                        }
                    }
                    let row_end = (k + 4).min(m);
                    for i in 0..row_end {
                        let mut dot = 0.0;
                        for r in 0..nr {
                            dot += h[i][k + r] * u[r];
                        }
                        let two_dot = 2.0 * dot;
                        for r in 0..nr {
                            h[i][k + r] -= two_dot * u[r];
                        }
                    }
                }
            }
            if k + 2 < m {
                x = h[k + 1][k];
                y = h[k + 2][k];
                z = if k + 3 < m { h[k + 3][k] } else { 0.0 };
            }
        }
    }
    eigs.sort_by(|a, b| {
        b.abs()
            .partial_cmp(&a.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.im.partial_cmp(&a.im)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    eigs
}

fn eig_2x2(a: f64, b: f64, c: f64, d: f64) -> (ComplexF64, ComplexF64) {
    let tr = a + d;
    let det = a * d - b * c;
    let disc = tr * tr - 4.0 * det;
    if disc >= 0.0 {
        let s = disc.sqrt();
        (
            ComplexF64 {
                re: 0.5 * (tr + s),
                im: 0.0,
            },
            ComplexF64 {
                re: 0.5 * (tr - s),
                im: 0.0,
            },
        )
    } else {
        let im = 0.5 * (-disc).sqrt();
        (
            ComplexF64 { re: 0.5 * tr, im },
            ComplexF64 {
                re: 0.5 * tr,
                im: -im,
            },
        )
    }
}

fn compute_singular_values(mat: &Tensor) -> Vec<f64> {
    let rows = mat.rows;
    let cols = mat.cols;
    let mut a: Vec<Vec<f64>> = (0..rows)
        .map(|i| (0..cols).map(|j| mat.get(i, j) as f64).collect())
        .collect();
    for _sweep in 0..32 {
        let mut max_cos = 0.0f64;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let mut app = 0.0;
                let mut aqq = 0.0;
                let mut apq = 0.0;
                for r in 0..rows {
                    let xp = a[r][p];
                    let xq = a[r][q];
                    app += xp * xp;
                    aqq += xq * xq;
                    apq += xp * xq;
                }
                let denom = (app * aqq).sqrt();
                if denom <= 1e-30 {
                    continue;
                }
                let cos_angle = apq.abs() / denom;
                if cos_angle > max_cos {
                    max_cos = cos_angle;
                }
                if cos_angle <= 1e-14 {
                    continue;
                }
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..rows {
                    let xp = a[r][p];
                    let xq = a[r][q];
                    a[r][p] = c * xp - s * xq;
                    a[r][q] = s * xp + c * xq;
                }
            }
        }
        if max_cos <= 1e-13 {
            break;
        }
    }
    let mut sigmas: Vec<f64> = (0..cols)
        .map(|j| {
            let mut sum_sq = 0.0;
            for r in 0..rows {
                sum_sq += a[r][j] * a[r][j];
            }
            sum_sq.sqrt()
        })
        .collect();
    sigmas.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    sigmas
}

fn push_param(params: &mut Vec<Param>, value: Tensor) -> usize {
    let idx = params.len();
    params.push(Param::new(value));
    idx
}

fn relative_frob_diff(a: &Tensor, b: &Tensor) -> f32 {
    let mut diff_sq = 0.0f32;
    let mut norm_sq = 0.0f32;
    for (&x, &y) in a.data.iter().zip(&b.data) {
        let d = x - y;
        diff_sq += d * d;
        norm_sq += y * y;
    }
    diff_sq.sqrt() / (norm_sq.sqrt() + 1e-8)
}

fn reshape_flat_to_square(tape: &mut Tape, flat: NodeId, w: usize) -> NodeId {
    let mut cols_as_rows: Vec<NodeId> = Vec::with_capacity(w);
    for i in 0..w {
        let col_i = tape.slice_rows(flat, i * w, (i + 1) * w);
        cols_as_rows.push(col_i);
    }
    let mut acc = cols_as_rows[0];
    for &col in &cols_as_rows[1..] {
        acc = tape.concat_cols(acc, col);
    }
    tape.transpose(acc)
}

fn aggregate_edge_messages(
    tape: &mut Tape,
    attn: NodeId,
    edge_msgs_flat: NodeId,
    w: usize,
    _d: usize,
) -> NodeId {
    let mut row_vecs: Vec<NodeId> = Vec::with_capacity(w);
    for i in 0..w {
        let a_i = tape.slice_rows(attn, i, i + 1);
        let e_i = tape.slice_rows(edge_msgs_flat, i * w, (i + 1) * w);
        let msg_i = tape.matmul(a_i, e_i);
        row_vecs.push(msg_i);
    }
    stack_row_vectors(tape, &row_vecs)
}

fn stack_row_vectors(tape: &mut Tape, rows: &[NodeId]) -> NodeId {
    assert!(!rows.is_empty());
    let first_t = tape.transpose(rows[0]);
    let mut acc = first_t;
    for &r in &rows[1..] {
        let r_t = tape.transpose(r);
        acc = tape.concat_cols(acc, r_t);
    }
    tape.transpose(acc)
}

trait TapeScalarBiasExt {
    fn add_row_bias_2d(&mut self, mat: NodeId, scalar_1x1: NodeId, dim: usize) -> NodeId;
}

impl TapeScalarBiasExt for Tape {
    fn add_row_bias_2d(&mut self, mat: NodeId, scalar_1x1: NodeId, dim: usize) -> NodeId {
        let ones = self.push_const(Tensor::ones(1, dim));
        let bias_row = self.matmul(scalar_1x1, ones);
        self.add_row_bias(mat, bias_row)
    }
}

pub fn tensor_sigmoid(t: &Tensor) -> Tensor {
    let data = t.data.iter().map(|&v| sigmoid(v)).collect();
    Tensor::from_vec(t.rows, t.cols, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::permute_bytes;

    #[test]
    fn test_self_explanation_transduction_preserves_alphabet_and_invariance() {
        let cfg = ModelConfig {
            initial_mem_rows: 16,
            ..ModelConfig::default()
        };
        let model = PhisharpModel::new(cfg, 42);
        let effect = b"abcabcabcabc";
        let mut mem = model.spawn_memory();
        let conc = model.abduce_with_memory(effect, &mut mem, false);
        let trans = model.transduce_self_explanation(&conc, effect, effect.len() + 4);
        assert_eq!(trans.alphabet.len(), 3);
        assert_eq!(trans.alphabet[0].byte, b'a');
        assert_eq!(trans.alphabet[1].byte, b'b');
        assert_eq!(trans.alphabet[2].byte, b'c');
        assert_eq!(trans.transduced_bytes.len(), 16);
        assert!(trans.transduced_bytes.iter().all(|b| b"abc".contains(b)));

        let mut rng = Rng::from_seed(99);
        let perm_effect = permute_bytes(effect, &mut rng);
        let mut mem_perm = model.spawn_memory();
        let conc_perm = model.abduce_with_memory(&perm_effect, &mut mem_perm, false);
        let trans_perm =
            model.transduce_self_explanation(&conc_perm, &perm_effect, perm_effect.len() + 4);
        assert_eq!(
            trans.observed_symbol_accuracy,
            trans_perm.observed_symbol_accuracy
        );
        assert_eq!(
            trans.mold_realization_accuracy,
            trans_perm.mold_realization_accuracy
        );
        for (a, b) in trans.steps.iter().zip(trans_perm.steps.iter()) {
            assert_eq!(a.class_index, b.class_index);
            assert_eq!(b.byte, trans_perm.alphabet[a.class_index].byte);
        }
    }

    #[test]
    fn test_indexed_segmented_abduction_preserves_s256_invariance() {
        let cfg = ModelConfig {
            initial_mem_rows: 16,
            ..ModelConfig::default()
        };
        let model = PhisharpModel::new(cfg, 108);
        let full = b"ABCDEFGHABCDEFGHABCDEFGHEBCDEFGDABCDEFGBA";
        let positions = vec![0, 1, 2, 3, 23, 24, 25, 26, 30, 31, 32, 39, 40];
        let sub_a: Vec<u8> = positions.iter().map(|&p| full[p]).collect();
        let mut rng = Rng::from_seed(777);
        let full_perm = permute_bytes(full, &mut rng);
        let sub_b: Vec<u8> = positions.iter().map(|&p| full_perm[p]).collect();

        let mut mem_a = model.spawn_memory();
        let mut mem_b = model.spawn_memory();
        let c1_a = model.abduce_indexed_with_memory(
            &sub_a,
            &positions,
            full.len(),
            &mut mem_a,
            true,
            None,
            1.0,
        );
        let c1_b = model.abduce_indexed_with_memory(
            &sub_b,
            &positions,
            full_perm.len(),
            &mut mem_b,
            true,
            None,
            1.0,
        );
        let c2_a = model.abduce_indexed_with_memory(
            &sub_a,
            &positions,
            full.len(),
            &mut mem_a,
            true,
            Some(&c1_a),
            0.2,
        );
        let c2_b = model.abduce_indexed_with_memory(
            &sub_b,
            &positions,
            full_perm.len(),
            &mut mem_b,
            true,
            Some(&c1_b),
            0.2,
        );
        for (va, vb) in c2_a.operator.data.iter().zip(c2_b.operator.data.iter()) {
            assert!((va - vb).abs() < 1e-5);
        }
        for (sa, sb) in c2_a.seed.data.iter().zip(c2_b.seed.data.iter()) {
            assert!((sa - sb).abs() < 1e-5);
        }
    }
}