#![forbid(unsafe_code)]
use std::fmt::Write as _;
use crate::autograd::{NodeId, Param, Tape};
use crate::memory::{
    DynamicMatrixMemory, MemoryParams, NODE_REL_DIM, PAIR_REL_DIM, RelationalPerception,
};
use crate::tensor::{Rng, Tensor, sigmoid};

const EQUIV_DIM: usize = 12;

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
    pub seed: Tensor,
    pub memory_snapshot: Tensor,
    pub anchor_offset: usize,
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
        let offset = self.anchor_offset.min(target_effect.len());
        let aligned_slice = &target_effect[offset..target_effect.len().min(offset + n)];
        let target_inc = RelationalPerception::incidence_only(aligned_slice);
        let _ = writeln!(
            out,
            "\n--- MATRICE D'INCIDENCE RÉGÉNÉRÉE R_hat ({n}x{n}, ancre={offset}) ---"
        );
        let _ = writeln!(
            out,
            "Légende binaire vs R(E) : [1]=vrai positif  [.]=vrai négatif  [+]=faux positif  [-]=faux négatif"
        );
        let _ = write!(out, "i\\j |");
        for j in 0..n {
            let _ = write!(out, "  {:>2} ", j + offset);
        }
        let _ = writeln!(out, " | Binaire vs R(E)");
        let _ = write!(out, "----+");
        for _ in 0..n {
            let _ = write!(out, "-----");
        }
        let _ = writeln!(out, "-+----------------");
        for i in 0..n {
            let _ = write!(out, " {:>2} |", i + offset);
            let mut bin_row = String::with_capacity(n * 2);
            for j in 0..n {
                let p = report.mold_probs.get(i, j);
                let _ = write!(out, " {:.2}", p);
                let pred = p >= 0.5;
                let truth = if i < target_inc.rows && j < target_inc.cols {
                    target_inc.get(i, j) >= 0.5
                } else {
                    false
                };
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

#[derive(Clone, Debug)]
pub struct AbductionTrace {
    pub workspace_final: NodeId,
    pub workspace_prev: NodeId,
    pub memory_final: NodeId,
    pub causal_operator: NodeId,
    pub causal_seed: NodeId,
    pub step_mold_logits: Vec<NodeId>,
    pub mold_logits: NodeId,
    pub mold_probs: NodeId,
    pub ws_align_logits: NodeId,
}

#[derive(Clone, Debug)]
pub struct PhisharpModel {
    pub config: ModelConfig,
    pub params: Vec<Param>,
    pub mem: MemoryParams,

    // Encodeur relationnel sans contenu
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

    // Boucle réflexive fermée avec rétroaction du résidu du Moule (Delta R = R_hat - R_obs)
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
    pub w_err_proj: usize,
    pub b_err_proj: usize,
    pub w_err_q: usize,
    pub w_err_k: usize,
    pub gamma_refl2: usize,
    pub w_ff1: usize,
    pub b_ff1: usize,
    pub w_ff2: usize,
    pub b_ff2: usize,
    pub w_ff3: usize,
    pub b_ff3: usize,
    pub gamma_refl_out: usize,
    pub w_refl_gate: usize,
    pub b_refl_gate: usize,

    // Synthèse relationnelle générique de l'opérateur causal C et du germe c_0
    pub gamma_cause: usize,
    pub gamma_cu1: usize,
    pub gamma_cv1: usize,
    pub w_cause_u1: usize,
    pub w_cause_v1: usize,
    pub gamma_cqa: usize,
    pub gamma_cka: usize,
    pub gamma_cva: usize,
    pub w_cause_qa: usize,
    pub w_cause_ka: usize,
    pub w_cause_va: usize,
    pub gamma_cqb: usize,
    pub gamma_ckb: usize,
    pub gamma_cvb: usize,
    pub w_cause_qb: usize,
    pub w_cause_kb: usize,
    pub w_cause_vb: usize,
    pub gamma_cqm: usize,
    pub gamma_ckm: usize,
    pub gamma_cvm: usize,
    pub w_cause_qm: usize,
    pub w_cause_km: usize,
    pub w_cause_vm: usize,
    pub w_cause_glob: usize,
    pub w_seed_pool: usize,
    pub w_seed_q: usize,
    pub b_seed_q: usize,
    pub gamma_seed: usize,

    // Déroulement autonome homogène dans le temps (sans index temporel ni fuite de longueur)
    pub gamma_z: usize,
    pub gamma_h: usize,
    pub w_h0: usize,
    pub b_h0: usize,
    pub w_zh: usize,
    pub w_z2h: usize,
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

    // Projecteur de Moule relationnel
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
        let mut params = Vec::with_capacity(96);
        let d = config.d_model;
        let h = config.d_hidden;
        let eq_dim = EQUIV_DIM.min(d);
        let s_node = (1.0 / (NODE_REL_DIM as f32)).sqrt();
        let s_pair = (1.0 / (PAIR_REL_DIM as f32)).sqrt();
        let s_d = (1.0 / (d as f32)).sqrt();
        let s_h = (1.0 / (h as f32)).sqrt();

        let mem = MemoryParams::register(&mut params, config.initial_mem_rows, d, &mut rng);

        // Encodeur relationnel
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

        // Boucle réflexive fermée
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
        let w_err_proj = push_param(&mut params, Tensor::randn(2 * d, d, s_d * 0.6, &mut rng));
        let b_err_proj = push_param(&mut params, Tensor::zeros(1, d));
        let w_err_q = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_err_k = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let gamma_refl2 = push_param(&mut params, Tensor::ones(1, d));
        let w_ff1 = push_param(&mut params, Tensor::randn(d, h, s_d, &mut rng));
        let b_ff1 = push_param(&mut params, Tensor::zeros(1, h));
        let w_ff2 = push_param(&mut params, Tensor::randn(d, h, s_d, &mut rng));
        let b_ff2 = push_param(&mut params, Tensor::zeros(1, h));
        let w_ff3 = push_param(&mut params, Tensor::randn(h, d, s_h * 0.7, &mut rng));
        let b_ff3 = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_refl_out = push_param(&mut params, Tensor::ones(1, d));
        let w_refl_gate = push_param(&mut params, Tensor::randn(d, d, s_d * 0.4, &mut rng));
        let b_refl_gate = push_param(&mut params, Tensor::zeros(1, d));

        // Synthèse générique de C et c_0
        let gamma_cause = push_param(&mut params, Tensor::ones(1, d));
        let gamma_cu1 = push_param(&mut params, Tensor::from_vec(1, d, vec![1.05; d]));
        let gamma_cv1 = push_param(&mut params, Tensor::from_vec(1, d, vec![1.05; d]));
        let w_cause_u1 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_v1 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));

        let gamma_cqa = push_param(&mut params, Tensor::ones(1, d));
        let gamma_cka = push_param(&mut params, Tensor::ones(1, d));
        let gamma_cva = push_param(&mut params, Tensor::ones(1, d));
        let w_cause_qa = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_ka = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_va = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));

        let gamma_cqb = push_param(&mut params, Tensor::ones(1, d));
        let gamma_ckb = push_param(&mut params, Tensor::ones(1, d));
        let gamma_cvb = push_param(&mut params, Tensor::ones(1, d));
        let w_cause_qb = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_kb = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_vb = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));

        let gamma_cqm = push_param(&mut params, Tensor::ones(1, d));
        let gamma_ckm = push_param(&mut params, Tensor::ones(1, d));
        let gamma_cvm = push_param(&mut params, Tensor::ones(1, d));
        let w_cause_qm = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_km = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_cause_vm = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));

        let w_cause_glob = push_param(&mut params, Tensor::randn(d, d, s_d * 0.4, &mut rng));
        let w_seed_pool = push_param(&mut params, Tensor::randn(d, 1, s_d, &mut rng));
        let w_seed_q = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let b_seed_q = push_param(&mut params, Tensor::zeros(1, d));
        let gamma_seed = push_param(&mut params, Tensor::ones(1, d));

        // Dynamique autonome homogène
        let gamma_z = push_param(&mut params, Tensor::ones(1, d));
        let gamma_h = push_param(&mut params, Tensor::ones(1, d));
        let w_h0 = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let b_h0 = push_param(&mut params, Tensor::zeros(1, d));
        let w_zh = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.85, &mut rng));
        let w_z2h = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.70, &mut rng));
        let wh_g = push_param(&mut params, Tensor::randn(d, d, s_d * 0.5, &mut rng));
        let bh_g = push_param(&mut params, Tensor::from_vec(1, d, vec![0.65; d]));
        let b_proj = push_param(&mut params, Tensor::zeros(1, d));
        let w_z2_proj = push_param(&mut params, Tensor::orthogonal(d, d, s_d * 0.60, &mut rng));
        let w_proj_q = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_proj_k = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let w_proj_v = push_param(&mut params, Tensor::orthogonal(d, d, s_d, &mut rng));
        let gamma_mem_q = push_param(&mut params, Tensor::from_vec(1, d, vec![2.2; d]));
        let gamma_mem_k = push_param(&mut params, Tensor::from_vec(1, d, vec![2.2; d]));
        let w_step_g = push_param(&mut params, Tensor::randn(d, d, s_d * 0.5, &mut rng));
        let b_step_g = push_param(&mut params, Tensor::from_vec(1, d, vec![0.65; d]));
        let gamma_traj_out = push_param(&mut params, Tensor::ones(1, d));

        // Projecteur de Moule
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
            w_err_proj,
            b_err_proj,
            w_err_q,
            w_err_k,
            gamma_refl2,
            w_ff1,
            b_ff1,
            w_ff2,
            b_ff2,
            w_ff3,
            b_ff3,
            gamma_refl_out,
            w_refl_gate,
            b_refl_gate,
            gamma_cause,
            gamma_cu1,
            gamma_cv1,
            w_cause_u1,
            w_cause_v1,
            gamma_cqa,
            gamma_cka,
            gamma_cva,
            w_cause_qa,
            w_cause_ka,
            w_cause_va,
            gamma_cqb,
            gamma_ckb,
            gamma_cvb,
            w_cause_qb,
            w_cause_kb,
            w_cause_vb,
            gamma_cqm,
            gamma_ckm,
            gamma_cvm,
            w_cause_qm,
            w_cause_km,
            w_cause_vm,
            w_cause_glob,
            w_seed_pool,
            w_seed_q,
            b_seed_q,
            gamma_seed,
            gamma_z,
            gamma_h,
            w_h0,
            b_h0,
            w_zh,
            w_z2h,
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
        tape.add_row_bias_2d(scaled_sim, b_m, cols_b)
    }

    fn synthesize_conclusion(
        &self,
        tape: &mut Tape,
        workspace: NodeId,
        m_node: NodeId,
        w: usize,
    ) -> (NodeId, NodeId) {
        let d = self.config.d_model;
        let inv_w = 1.0 / (w as f32);
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        let gc = tape.push_param(self.gamma_cause, &self.params[self.gamma_cause]);
        let w_norm = tape.rms_norm(workspace, gc, 1e-5);

        // 1. Générateur différentiel local (transition t -> t+1)
        let gcu1 = tape.push_param(self.gamma_cu1, &self.params[self.gamma_cu1]);
        let gcv1 = tape.push_param(self.gamma_cv1, &self.params[self.gamma_cv1]);
        let wcu1 = tape.push_param(self.w_cause_u1, &self.params[self.w_cause_u1]);
        let wcv1 = tape.push_param(self.w_cause_v1, &self.params[self.w_cause_v1]);
        let u1 = tape.rms_norm(tape.matmul(w_norm, wcu1), gcu1, 1e-5);
        let v1 = tape.rms_norm(tape.matmul(w_norm, wcv1), gcv1, 1e-5);
        let trans_diff = if w >= 2 {
            let u1_prev = tape.slice_rows(u1, 0, w - 1);
            let v1_next = tape.slice_rows(v1, 1, w);
            let u1_t = tape.transpose(u1_prev);
            let acc1 = tape.matmul(u1_t, v1_next);
            tape.scale(acc1, inv_sqrt_d / ((w - 1) as f32))
        } else {
            let u1_t = tape.transpose(u1);
            let acc1 = tape.matmul(u1_t, v1);
            tape.scale(acc1, inv_sqrt_d)
        };

        // 2. Tête relationnelle bilinéaire A (dépendances non-locales découvertes sur W)
        let gcqa = tape.push_param(self.gamma_cqa, &self.params[self.gamma_cqa]);
        let gcka = tape.push_param(self.gamma_cka, &self.params[self.gamma_cka]);
        let gcva = tape.push_param(self.gamma_cva, &self.params[self.gamma_cva]);
        let wcqa = tape.push_param(self.w_cause_qa, &self.params[self.w_cause_qa]);
        let wcka = tape.push_param(self.w_cause_ka, &self.params[self.w_cause_ka]);
        let wcva = tape.push_param(self.w_cause_va, &self.params[self.w_cause_va]);

        let qa = tape.rms_norm(tape.matmul(w_norm, wcqa), gcqa, 1e-5);
        let ka = tape.rms_norm(tape.matmul(w_norm, wcka), gcka, 1e-5);
        let va = tape.rms_norm(tape.matmul(w_norm, wcva), gcva, 1e-5);
        let scores_a = tape.scale(tape.matmul_t(qa, ka), inv_sqrt_d);
        let attn_a = tape.row_softmax(scores_a);
        let vals_a = tape.matmul(attn_a, va);
        let trans_attn_a = tape.scale(tape.matmul(tape.transpose(qa), vals_a), inv_sqrt_d * inv_w);

        // 3. Tête relationnelle bilinéaire B (symétries, récurrences d'ordre supérieur)
        let gcqb = tape.push_param(self.gamma_cqb, &self.params[self.gamma_cqb]);
        let gckb = tape.push_param(self.gamma_ckb, &self.params[self.gamma_ckb]);
        let gcvb = tape.push_param(self.gamma_cvb, &self.params[self.gamma_cvb]);
        let wcqb = tape.push_param(self.w_cause_qb, &self.params[self.w_cause_qb]);
        let wckb = tape.push_param(self.w_cause_kb, &self.params[self.w_cause_kb]);
        let wcvb = tape.push_param(self.w_cause_vb, &self.params[self.w_cause_vb]);

        let qb = tape.rms_norm(tape.matmul(w_norm, wcqb), gcqb, 1e-5);
        let kb = tape.rms_norm(tape.matmul(w_norm, wckb), gckb, 1e-5);
        let vb = tape.rms_norm(tape.matmul(w_norm, wcvb), gcvb, 1e-5);
        let scores_b = tape.scale(tape.matmul_t(qb, kb), inv_sqrt_d);
        let attn_b = tape.row_softmax(scores_b);
        let vals_b = tape.matmul(attn_b, vb);
        let trans_attn_b = tape.scale(tape.matmul(tape.transpose(qb), vals_b), inv_sqrt_d * inv_w);

        // 4. Couplage causal sur la mémoire matricielle en ligne M
        let m_active = self.mem.read_active(tape, m_node, w);
        let gcqm = tape.push_param(self.gamma_cqm, &self.params[self.gamma_cqm]);
        let gckm = tape.push_param(self.gamma_ckm, &self.params[self.gamma_ckm]);
        let gcvm = tape.push_param(self.gamma_cvm, &self.params[self.gamma_cvm]);
        let wcqm = tape.push_param(self.w_cause_qm, &self.params[self.w_cause_qm]);
        let wckm = tape.push_param(self.w_cause_km, &self.params[self.w_cause_km]);
        let wcvm = tape.push_param(self.w_cause_vm, &self.params[self.w_cause_vm]);

        let qm = tape.rms_norm(tape.matmul(w_norm, wcqm), gcqm, 1e-5);
        let km = tape.rms_norm(tape.matmul(m_active, wckm), gckm, 1e-5);
        let vm = tape.rms_norm(tape.matmul(m_active, wcvm), gcvm, 1e-5);
        let scores_m = tape.scale(tape.matmul_t(qm, km), inv_sqrt_d);
        let attn_m = tape.row_softmax(scores_m);
        let vals_m = tape.matmul(attn_m, vm);
        let trans_mem = tape.scale(tape.matmul(tape.transpose(qm), vals_m), inv_sqrt_d * inv_w);

        // 5. Invariant global
        let wcg = tape.push_param(self.w_cause_glob, &self.params[self.w_cause_glob]);
        let ones_row = tape.push_const(Tensor::from_vec(1, w, vec![inv_w; w]));
        let w_mean = tape.matmul(ones_row, w_norm);
        let glob_vec = tape.matmul(w_mean, wcg);
        let glob_outer = tape.scale(tape.outer_product(glob_vec, glob_vec), inv_sqrt_d);

        let sum1 = tape.add(trans_diff, trans_attn_a);
        let sum2 = tape.add(sum1, trans_attn_b);
        let sum3 = tape.add(sum2, trans_mem);
        let c_raw = tape.add(sum3, glob_outer);
        let causal_op = tape.tanh(c_raw);

        // Synthèse du germe causal c_0
        let wsp = tape.push_param(self.w_seed_pool, &self.params[self.w_seed_pool]);
        let pool_logits = tape.matmul(w_norm, wsp);
        let pool_weights = tape.row_softmax(tape.transpose(pool_logits));
        let w_pooled = tape.matmul(pool_weights, w_norm);
        let w_anchor = tape.slice_rows(w_norm, 0, 1);
        let seed_base = tape.add(w_anchor, w_pooled);

        let wsq = tape.push_param(self.w_seed_q, &self.params[self.w_seed_q]);
        let bsq = tape.push_param(self.b_seed_q, &self.params[self.b_seed_q]);
        let seed_q = tape.add_row_bias(tape.matmul(seed_base, wsq), bsq);
        let seed_scores = tape.scale(tape.matmul_t(seed_q, m_active), inv_sqrt_d);
        let seed_attn = tape.row_softmax(seed_scores);
        let seed_mem = tape.matmul(seed_attn, m_active);
        let seed_sum = tape.add(seed_base, seed_mem);
        let gs = tape.push_param(self.gamma_seed, &self.params[self.gamma_seed]);
        let causal_seed = tape.rms_norm(seed_sum, gs, 1e-5);

        (causal_op, causal_seed)
    }

    fn rollout_trajectory(
        &self,
        tape: &mut Tape,
        causal_op: NodeId,
        causal_seed: NodeId,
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
        let g_tout = tape.push_param(self.gamma_traj_out, &self.params[self.gamma_traj_out]);

        let mem_keys = tape.rms_norm(tape.matmul(m_active, wpk), gmk, 1e-5);
        let mem_vals = tape.matmul(m_active, wpv);
        let ones = tape.push_const(Tensor::ones(1, d));

        let h0 = tape.tanh(tape.add_row_bias(tape.matmul(causal_seed, wh0), bh0));
        let mut states: Vec<NodeId> = Vec::with_capacity(target_len);
        states.push(tape.rms_norm(causal_seed, g_tout, 1e-5));

        let mut z_curr = causal_seed;
        let mut z_prev2 = causal_seed;
        let mut h_curr = h0;

        // Dynamique strictement autonome et homogène dans le temps :
        // aucun compteur de pas ni aucune connaissance de target_len n'entre dans la transition.
        for _step in 1..target_len {
            let u_z = tape.rms_norm(z_curr, gz, 1e-5);
            let u_z2 = tape.rms_norm(z_prev2, gz, 1e-5);
            let u_h = tape.rms_norm(h_curr, gh, 1e-5);

            let h_cause = tape.scale(tape.matmul(u_h, causal_op), inv_sqrt_d);
            let z_to_h = tape.matmul(u_z, wzh);
            let z2_to_h = tape.matmul(u_z2, wz2h);
            let h_cand = tape.tanh(tape.add(tape.add(h_cause, z_to_h), z2_to_h));

            let h_gate = tape.sigmoid(tape.add_row_bias(tape.matmul(u_h, whg), bhg));
            let h_next = tape.add(
                tape.mul(tape.sub(ones, h_gate), u_h),
                tape.mul(h_gate, h_cand),
            );

            let u_h_next = tape.rms_norm(h_next, gh, 1e-5);
            let z_lin1 = tape.scale(tape.matmul(u_h_next, causal_op), inv_sqrt_d);
            let z2_proj = tape.scale(
                tape.matmul(tape.matmul(u_z2, wz2p), causal_op),
                0.50 * inv_sqrt_d,
            );
            let prop_cause = tape.tanh(tape.add_row_bias(tape.add(z_lin1, z2_proj), b_proj));

            let q_step = tape.rms_norm(tape.matmul(u_h_next, wpq), gmq, 1e-5);
            let mem_scores = tape.scale(tape.matmul_t(q_step, mem_keys), inv_sqrt_d);
            let mem_attn = tape.row_softmax(mem_scores);
            let prop_mem = tape.matmul(mem_attn, mem_vals);

            let proposal = tape.add(prop_cause, prop_mem);
            let gate = tape.sigmoid(tape.add_row_bias(tape.matmul(u_h_next, wsg), bsg));
            let z_next = tape.add(
                tape.mul(tape.sub(ones, gate), u_z),
                tape.mul(gate, proposal),
            );

            states.push(tape.rms_norm(z_next, g_tout, 1e-5));
            z_prev2 = z_curr;
            z_curr = z_next;
            h_curr = h_next;
        }

        stack_row_vectors(tape, &states)
    }

    /// Passe réflexive fermée :
    /// 1) Synthétise une conjecture courante (C^(k), c_0^(k)) depuis (W^(k), M^(k))
    /// 2) Projette le Moule interne R_hat^(k) sur la fenêtre observée w
    /// 3) Mesure le résidu relationnel d'auto-observation Delta_R^(k) = R_hat^(k) - R_obs
    /// 4) Réinjecte Delta_R^(k) dans l'espace de travail pour réviser W^(k+1) et M^(k+1)
    fn reflexive_step_closed_loop(
        &self,
        tape: &mut Tape,
        workspace: NodeId,
        rel_aff: NodeId,
        m_node: NodeId,
        r_obs: NodeId,
        w: usize,
    ) -> (NodeId, NodeId, NodeId, NodeId) {
        let d = self.config.d_model;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        // 1. Conjecture intermédiaire & projection du Moule interne
        let (op_k, seed_k) = self.synthesize_conclusion(tape, workspace, m_node, w);
        let z_traj_k = self.rollout_trajectory(tape, op_k, seed_k, m_node, w, w);
        let mold_logits_k = self.compute_relational_logits(tape, z_traj_k, z_traj_k, w);
        let mold_probs_k = tape.sigmoid(mold_logits_k);

        // 2. Résidu relationnel d'auto-observation : faux positifs (>0) et faux négatifs (<0)
        let delta_r = tape.sub(mold_probs_k, r_obs);
        let delta_r_sq = tape.mul(delta_r, delta_r);

        // 3. Rétroaction du résidu couplée aux états de trajectoire
        let err_signed = tape.matmul(delta_r, z_traj_k);
        let err_mag = tape.matmul(delta_r_sq, z_traj_k);
        let err_cat = tape.concat_cols(err_signed, err_mag);
        let wep = tape.push_param(self.w_err_proj, &self.params[self.w_err_proj]);
        let bep = tape.push_param(self.b_err_proj, &self.params[self.b_err_proj]);
        let err_emb = tape.tanh(tape.add_row_bias(tape.matmul(err_cat, wep), bep));

        let g1 = tape.push_param(self.gamma_refl1, &self.params[self.gamma_refl1]);
        let w_norm = tape.rms_norm(workspace, g1, 1e-5);
        let m_active = self.mem.read_active(tape, m_node, w);

        // Biais relationnel par paires issu du résidu du Moule
        let weq = tape.push_param(self.w_err_q, &self.params[self.w_err_q]);
        let wek = tape.push_param(self.w_err_k, &self.params[self.w_err_k]);
        let err_q = tape.matmul(err_emb, weq);
        let err_k = tape.matmul(w_norm, wek);
        let pair_err_bias = tape.scale(tape.matmul_t(err_q, err_k), inv_sqrt_d);

        // 4. Attention réflexive sur le workspace + mémoire matricielle
        let wrq = tape.push_param(self.w_rel_q, &self.params[self.w_rel_q]);
        let wrk = tape.push_param(self.w_rel_k, &self.params[self.w_rel_k]);
        let rq = tape.matmul(w_norm, wrq);
        let rk = tape.matmul(w_norm, wrk);
        let ws_aff = tape.scale(tape.matmul_t(rq, rk), inv_sqrt_d);
        let rel_aff_base = tape.add(tape.scale(rel_aff, 0.5), tape.scale(ws_aff, 0.5));
        let rel_aff_next = tape.add(rel_aff_base, pair_err_bias);

        let wqw = tape.push_param(self.w_qw, &self.params[self.w_qw]);
        let wkw = tape.push_param(self.w_kw, &self.params[self.w_kw]);
        let wvw = tape.push_param(self.w_vw, &self.params[self.w_vw]);
        let qw = tape.matmul(w_norm, wqw);
        let kw = tape.matmul(w_norm, wkw);
        let vw = tape.matmul(w_norm, wvw);
        let self_scores = tape.add(tape.scale(tape.matmul_t(qw, kw), inv_sqrt_d), rel_aff_next);
        let self_attn = tape.row_softmax(self_scores);
        let h_self = tape.matmul(self_attn, vw);

        let wqm = tape.push_param(self.w_qm, &self.params[self.w_qm]);
        let wkm = tape.push_param(self.w_km, &self.params[self.w_km]);
        let wvm = tape.push_param(self.w_vm, &self.params[self.w_vm]);
        let qm = tape.matmul(w_norm, wqm);
        let km = tape.matmul(m_active, wkm);
        let vm = tape.matmul(m_active, wvm);
        let mem_scores = tape.scale(tape.matmul_t(qm, km), inv_sqrt_d);
        let mem_attn = tape.row_softmax(mem_scores);
        let h_mem = tape.matmul(mem_attn, vm);

        let h_cat = tape.concat_cols(h_self, h_mem);
        let w_ao = tape.push_param(self.w_attn_out, &self.params[self.w_attn_out]);
        let b_ao = tape.push_param(self.b_attn_out, &self.params[self.b_attn_out]);
        let delta_attn = tape.add_row_bias(tape.matmul(h_cat, w_ao), b_ao);

        let w_mid = tape.add(tape.add(workspace, delta_attn), err_emb);
        let g2 = tape.push_param(self.gamma_refl2, &self.params[self.gamma_refl2]);
        let w_mid_norm = tape.rms_norm(w_mid, g2, 1e-5);

        let wff1 = tape.push_param(self.w_ff1, &self.params[self.w_ff1]);
        let bff1 = tape.push_param(self.b_ff1, &self.params[self.b_ff1]);
        let wff2 = tape.push_param(self.w_ff2, &self.params[self.w_ff2]);
        let bff2 = tape.push_param(self.b_ff2, &self.params[self.b_ff2]);
        let wff3 = tape.push_param(self.w_ff3, &self.params[self.w_ff3]);
        let bff3 = tape.push_param(self.b_ff3, &self.params[self.b_ff3]);

        let gate = tape.silu(tape.add_row_bias(tape.matmul(w_mid_norm, wff1), bff1));
        let up = tape.add_row_bias(tape.matmul(w_mid_norm, wff2), bff2);
        let ff_out = tape.add_row_bias(tape.matmul(tape.mul(gate, up), wff3), bff3);

        let g_out = tape.push_param(self.gamma_refl_out, &self.params[self.gamma_refl_out]);
        let w_proj = tape.rms_norm(tape.add(w_mid, ff_out), g_out, 1e-5);

        // Porte neuronale apprise de révision réflexive (remplace toute décroissance figée)
        let wrg = tape.push_param(self.w_refl_gate, &self.params[self.w_refl_gate]);
        let brg = tape.push_param(self.b_refl_gate, &self.params[self.b_refl_gate]);
        let rg = tape.sigmoid(tape.add_row_bias(tape.matmul(w_norm, wrg), brg));
        let ones_wd = tape.push_const(Tensor::ones(w, d));
        let w_next = tape.add(
            tape.mul(tape.sub(ones_wd, rg), workspace),
            tape.mul(rg, w_proj),
        );

        let m_next = self
            .mem
            .update_online(tape, &self.params, m_node, w_next, w, d);
        (w_next, rel_aff_next, m_next, mold_logits_k)
    }

    pub fn project_mold_on_tape(
        &self,
        tape: &mut Tape,
        causal_op: NodeId,
        causal_seed: NodeId,
        m_node: NodeId,
        active_w: usize,
        target_len: usize,
    ) -> (NodeId, NodeId) {
        let z_traj =
            self.rollout_trajectory(tape, causal_op, causal_seed, m_node, active_w, target_len);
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
        let r_obs = tape.push_const(perc.incidence.clone());
        let (w0, a0) = self.encode_perception(tape, perc, m0);

        let steps = self.config.refl_steps.max(2);
        let mut step_mold_logits = Vec::with_capacity(steps);

        let (mut w_curr, mut a_curr, mut m_curr, logits_0) =
            self.reflexive_step_closed_loop(tape, w0, a0, m0, r_obs, w);
        step_mold_logits.push(logits_0);
        let mut w_prev = w0;

        for _k in 1..steps {
            w_prev = w_curr;
            let (w_next, a_next, m_next, logits_k) =
                self.reflexive_step_closed_loop(tape, w_curr, a_curr, m_curr, r_obs, w);
            w_curr = w_next;
            a_curr = a_next;
            m_curr = m_next;
            step_mold_logits.push(logits_k);
        }

        let (causal_op, causal_seed) = self.synthesize_conclusion(tape, w_curr, m_curr, w);
        let z_traj =
            self.rollout_trajectory(tape, causal_op, causal_seed, m_curr, w, target_len);
        let mold_logits = self.compute_relational_logits(tape, z_traj, z_traj, target_len);
        let mold_probs = tape.sigmoid(mold_logits);

        let z_prefix = tape.slice_rows(z_traj, 0, w);
        let ws_align_logits = self.compute_relational_logits(tape, z_prefix, w_curr, w);

        AbductionTrace {
            workspace_final: w_curr,
            workspace_prev: w_prev,
            memory_final: m_curr,
            causal_operator: causal_op,
            causal_seed,
            step_mold_logits,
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
        let cap_before = mem.literal_capacity;
        let perc = RelationalPerception::from_bytes(bytes, cap_before);
        let w = perc.width;
        let mut tape = Tape::new();
        let m0 = tape.push_const(mem.matrix.clone());
        let r_obs = tape.push_const(perc.incidence.clone());
        let (w0, a0) = self.encode_perception(&mut tape, &perc, m0);

        let (mut w_curr, mut a_curr, mut m_curr, _logits_0) =
            self.reflexive_step_closed_loop(&mut tape, w0, a0, m0, r_obs, w);
        let mut executed_steps = 1usize;
        let mut delta = relative_frob_diff(tape.tensor(w_curr), tape.tensor(w0));
        let max_steps = self.config.refl_steps.max(2);

        for _k in 1..max_steps {
            let (w_next, a_next, m_next, logits_k) =
                self.reflexive_step_closed_loop(&mut tape, w_curr, a_curr, m_curr, r_obs, w);
            executed_steps += 1;
            delta = relative_frob_diff(tape.tensor(w_next), tape.tensor(w_curr));
            w_curr = w_next;
            a_curr = a_next;
            m_curr = m_next;

            if delta < self.config.conv_eps {
                let probs_k = tensor_sigmoid(tape.tensor(logits_k));
                let internal_rep = evaluate_mold(
                    tape.tensor(logits_k),
                    &probs_k,
                    &perc.incidence,
                    self.config.mold_threshold,
                );
                if internal_rep.regenerates_effect {
                    break;
                }
            }
        }

        let (causal_op, causal_seed) = self.synthesize_conclusion(&mut tape, w_curr, m_curr, w);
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
            operator: tape.tensor(causal_op).clone(),
            seed: tape.tensor(causal_seed).clone(),
            memory_snapshot: m_final_tensor,
            anchor_offset: 0,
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
        assert!(!target_effect.is_empty(), "Target effect must be non-empty");
        let offset = conclusion
            .anchor_offset
            .min(target_effect.len().saturating_sub(1));
        let aligned_effect = &target_effect[offset..];
        let target_len = aligned_effect.len();
        let aligned_prev = prev_len.saturating_sub(offset);

        let mut tape = Tape::new();
        let c_node = tape.push_const(conclusion.operator.clone());
        let s_node = tape.push_const(conclusion.seed.clone());
        let m_node = tape.push_const(conclusion.memory_snapshot.clone());
        let (logits_id, probs_id) = self.project_mold_on_tape(
            &mut tape,
            c_node,
            s_node,
            m_node,
            conclusion.active_width,
            target_len,
        );
        let mold_logits = tape.tensor(logits_id).clone();
        let mold_probs = tape.tensor(probs_id).clone();
        let target_inc = RelationalPerception::incidence_only(aligned_effect);
        evaluate_mold_since(
            &mold_logits,
            &mold_probs,
            &target_inc,
            self.config.mold_threshold,
            aligned_prev,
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
        let total_horizon = horizon.max(w);
        let offset = conclusion.anchor_offset.min(w.saturating_sub(1));
        let rollout_len = total_horizon - offset;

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
        let (logits_id, probs_id) = self.project_mold_on_tape(
            &mut tape,
            c_node,
            s_node,
            m_node,
            conclusion.active_width,
            rollout_len,
        );
        let mold_logits = tape.tensor(logits_id);
        let mold_probs = tape.tensor(probs_id);

        let mut steps = Vec::with_capacity(horizon);
        let mut transduced_bytes = Vec::with_capacity(horizon);
        let mut observed_correct = 0usize;
        let mut novel_class_steps = 0usize;
        let mut affinity_sum = 0.0f32;

        // Préfixe antérieur à la fenêtre d'ancrage (si offset > 0)
        for t in 0..offset.min(horizon) {
            let obs = perceived_effect[t];
            let k = alphabet
                .iter()
                .position(|sym| sym.byte == obs)
                .unwrap_or(0);
            observed_correct += 1;
            affinity_sum += 1.0;
            transduced_bytes.push(obs);
            steps.push(TransducedStep {
                step: t,
                is_extrapolated: false,
                byte: obs,
                class_index: k,
                posterior_prob: 1.0,
                mold_affinity: 1.0,
                is_novel_class: false,
                observed_byte: Some(obs),
            });
        }

        // Horizon aligné sur la trajectoire causale [offset .. horizon)
        for t in offset..horizon {
            let local_t = t - offset;
            let mut class_logits = Vec::with_capacity(alphabet.len());
            let mut class_affinities = Vec::with_capacity(alphabet.len());

            for sym in &alphabet {
                let window_anchors: Vec<usize> = sym
                    .observed_positions
                    .iter()
                    .copied()
                    .filter(|&p| p >= offset && (p - offset) < rollout_len)
                    .map(|p| p - offset)
                    .collect();

                if window_anchors.is_empty() {
                    class_logits.push(-12.0);
                    class_affinities.push(0.0);
                } else {
                    let mut logit_sum = 0.0f32;
                    let mut prob_sum = 0.0f32;
                    let cnt = window_anchors.len() as f32;
                    for &anchor in &window_anchors {
                        let sym_l =
                            0.5 * (mold_logits.get(local_t, anchor) + mold_logits.get(anchor, local_t));
                        let sym_p =
                            0.5 * (mold_probs.get(local_t, anchor) + mold_probs.get(anchor, local_t));
                        logit_sum += sym_l;
                        prob_sum += sym_p;
                    }
                    class_logits.push(logit_sum / cnt);
                    class_affinities.push(prob_sum / cnt);
                }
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

        let aligned_transduced = &transduced_bytes[offset.min(horizon)..];
        let transduced_inc = RelationalPerception::incidence_only(aligned_transduced);
        let eval_n = transduced_inc.rows.min(mold_probs.rows);
        let mut rel_correct = 0usize;
        let mut rel_total = 0usize;
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_count = 0usize;
        for i in 0..eval_n {
            for j in 0..eval_n {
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
        let acc = (inc_correct as f32) / (inc_total as f32);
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
        assert_eq!(trans.observed_symbol_accuracy, trans_perm.observed_symbol_accuracy);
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
    fn test_anchor_offset_alignment_in_transduction() {
        let cfg = ModelConfig {
            initial_mem_rows: 16,
            ..ModelConfig::default()
        };
        let model = PhisharpModel::new(cfg, 7);
        let full_effect = b"ABCDEFGHABCDEFGHABCDEFGHABCDEFGHABCDEFGHA";
        let mut mem = model.spawn_memory();
        let mut conc = model.abduce_with_memory(&full_effect[27..41], &mut mem, true);
        conc.anchor_offset = 27;
        let trans = model.transduce_self_explanation(&conc, full_effect, 47);
        assert_eq!(trans.transduced_bytes.len(), 47);
        assert_eq!(&trans.transduced_bytes[..27], &full_effect[..27]);
    }
}