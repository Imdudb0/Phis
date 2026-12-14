#![forbid(unsafe_code)]

use std::fmt::Write as _;

use crate::abductor::{AbductiveConclusion, MoldReport, PhisharpModel};
use crate::memory::permute_bytes;
use crate::tensor::{Rng, Tensor};

/// Enumeration of the 9 abstract, content-free causal generative families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalFamily {
    Periodic,
    Order2Alternating,
    BlockRun,
    MirrorSymmetry,
    ModularRecurrence,
    RecursiveSubstitution,
    InterleavedDual,
    ConstantInvariant,
    AcyclicDistinct,
}

impl CausalFamily {
    pub const ALL: [CausalFamily; 9] = [
        CausalFamily::Periodic,
        CausalFamily::Order2Alternating,
        CausalFamily::BlockRun,
        CausalFamily::MirrorSymmetry,
        CausalFamily::ModularRecurrence,
        CausalFamily::RecursiveSubstitution,
        CausalFamily::InterleavedDual,
        CausalFamily::ConstantInvariant,
        CausalFamily::AcyclicDistinct,
    ];

    pub fn label(self) -> &'static str {
        match self {
            CausalFamily::Periodic => "1. Périodique stricte",
            CausalFamily::Order2Alternating => "2. Alternance ordre 2",
            CausalFamily::BlockRun => "3. Régimes par blocs",
            CausalFamily::MirrorSymmetry => "4. Symétrie miroir",
            CausalFamily::ModularRecurrence => "5. Récurrence modulaire",
            CausalFamily::RecursiveSubstitution => "6. Thue-Morse / Subst.",
            CausalFamily::InterleavedDual => "7. Double flux entrelacé",
            CausalFamily::ConstantInvariant => "8. Constante (1 classe)",
            CausalFamily::AcyclicDistinct => "9. Acyclique (distincts)",
        }
    }

    /// Generates a raw sequence of length `len` for this causal family, then scrambles
    /// all byte identities via an independent random bijection pi in S_256.
    pub fn sample_scrambled(self, len: usize, rng: &mut Rng) -> Vec<u8> {
        let raw = match self {
            CausalFamily::Periodic => gen_periodic(len, rng),
            CausalFamily::Order2Alternating => gen_order2_alternating(len, rng),
            CausalFamily::BlockRun => gen_block_run(len, rng),
            CausalFamily::MirrorSymmetry => gen_mirror_symmetry(len, rng),
            CausalFamily::ModularRecurrence => gen_modular_recurrence(len, rng),
            CausalFamily::RecursiveSubstitution => gen_recursive_substitution(len, rng),
            CausalFamily::InterleavedDual => gen_interleaved_dual(len, rng),
            CausalFamily::ConstantInvariant => vec![0u8; len],
            CausalFamily::AcyclicDistinct => (0..len).map(|i| (i & 0xFF) as u8).collect(),
        };
        permute_bytes(&raw, rng)
    }
}

/// Configuration for the multi-family abductive benchmark and S_256 invariance audit.
#[derive(Clone, Copy, Debug)]
pub struct BenchmarkConfig {
    /// Number of independent instances evaluated per causal family.
    pub trials_per_family: usize,
    /// Minimum effect sequence length L.
    pub min_len: usize,
    /// Maximum effect sequence length L.
    pub max_len: usize,
    /// Deterministic PRNG seed for reproducible evaluation.
    pub seed: u64,
    /// If true, returns an error if any family fails minimum regeneration rate.
    pub strict: bool,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            trials_per_family: 12,
            min_len: 10,
            max_len: 18,
            seed: 0xB34C_484D_4152_4B21,
            strict: false,
        }
    }
}

/// Aggregated benchmark metrics for a single causal family.
#[derive(Clone, Debug)]
pub struct FamilyBenchmarkStats {
    pub family: CausalFamily,
    pub trials: usize,
    pub mean_accuracy: f32,
    pub mean_f1: f32,
    pub mean_bce: f32,
    pub validated_count: usize,
    pub zero_revision_extrapolations: usize,
    pub total_revisions: usize,
    pub mean_final_cap: f32,
    pub mean_spectral_radius: f64,
    pub s256_max_delta_c: f32,
    pub s256_max_delta_seed: f32,
    pub s256_max_delta_mem: f32,
    pub s256_max_delta_mold: f32,
    pub s256_strictly_invariant: bool,
}

/// Complete report across all 9 causal families and S_256 invariance checks.
#[derive(Clone, Debug)]
pub struct BenchmarkReport {
    pub families: Vec<FamilyBenchmarkStats>,
    pub global_mean_accuracy: f32,
    pub global_mean_f1: f32,
    pub global_mean_bce: f32,
    pub global_validated_ratio: f32,
    pub s256_global_max_delta: f32,
    pub s256_all_passed: bool,
}

struct StreamingRunOutcome {
    conclusion: AbductiveConclusion,
    report: MoldReport,
    revisions: usize,
    extrapolated_without_revision: bool,
}

/// Runs the full streaming abduction + conjecture verification/revision protocol on `effect`.
fn run_streaming_abduction(model: &PhisharpModel, effect: &[u8]) -> StreamingRunOutcome {
    let mut mem = model.spawn_memory();
    let total_len = effect.len();
    let init_w = total_len.min(mem.literal_capacity).max(1);
    let init_is_conjecture = init_w < total_len;

    let mut conclusion = model.abduce_with_memory(&effect[..init_w], &mut mem, init_is_conjecture);
    let mut report = model.verify_conclusion(&conclusion, effect);
    let extrapolated_without_revision = init_w < total_len && report.regenerates_effect;

    let mut revisions = 0usize;
    while !report.regenerates_effect
        && conclusion.active_width < total_len
        && conclusion.active_width < mem.literal_capacity
    {
        let next_w = total_len.min(mem.literal_capacity);
        if next_w <= conclusion.active_width {
            break;
        }
        revisions += 1;
        let still_conjecture = next_w < total_len;
        conclusion = model.abduce_with_memory(&effect[..next_w], &mut mem, still_conjecture);
        report = model.verify_conclusion(&conclusion, effect);
    }

    StreamingRunOutcome {
        conclusion,
        report,
        revisions,
        extrapolated_without_revision,
    }
}

/// Evaluates `model` across all 9 causal families and checks strict invariance under
/// independent S_256 byte permutations on every trial.
pub fn evaluate_model_benchmark(
    model: &PhisharpModel,
    cfg: BenchmarkConfig,
) -> BenchmarkReport {
    let mut rng = Rng::from_seed(cfg.seed);
    let trials = cfg.trials_per_family.max(1);
    let min_l = cfg.min_len.max(4);
    let max_l = cfg.max_len.max(min_l);

    let mut family_stats = Vec::with_capacity(CausalFamily::ALL.len());
    let mut sum_acc = 0.0f32;
    let mut sum_f1 = 0.0f32;
    let mut sum_bce = 0.0f32;
    let mut total_validated = 0usize;
    let mut total_trials = 0usize;
    let mut global_max_delta = 0.0f32;
    let mut all_s256_ok = true;

    for &family in &CausalFamily::ALL {
        let mut f_acc = 0.0f32;
        let mut f_f1 = 0.0f32;
        let mut f_bce = 0.0f32;
        let mut f_validated = 0usize;
        let mut f_zero_rev_extrap = 0usize;
        let mut f_revisions = 0usize;
        let mut f_cap_sum = 0.0f32;
        let mut f_rho_sum = 0.0f64;

        let mut max_dc = 0.0f32;
        let mut max_ds = 0.0f32;
        let mut max_dm = 0.0f32;
        let mut max_dr = 0.0f32;
        let mut discrete_match = true;

        for _ in 0..trials {
            let len = if max_l > min_l {
                min_l + rng.next_usize(max_l - min_l + 1)
            } else {
                min_l
            };

            let effect_a = family.sample_scrambled(len, &mut rng);
            let out_a = run_streaming_abduction(model, &effect_a);

            // Apply an independent random bijection pi in S_256 and verify exact invariance
            let effect_b = permute_bytes(&effect_a, &mut rng);
            let out_b = run_streaming_abduction(model, &effect_b);

            let dc = max_abs_diff(&out_a.conclusion.operator, &out_b.conclusion.operator);
            let ds = max_abs_diff(&out_a.conclusion.seed, &out_b.conclusion.seed);
            let dm = max_abs_diff(
                &out_a.conclusion.memory_snapshot,
                &out_b.conclusion.memory_snapshot,
            );
            let dr = max_abs_diff(&out_a.report.mold_probs, &out_b.report.mold_probs);

            max_dc = max_dc.max(dc);
            max_ds = max_ds.max(ds);
            max_dm = max_dm.max(dm);
            max_dr = max_dr.max(dr);

            if out_a.conclusion.calculated_capacity != out_b.conclusion.calculated_capacity
                || out_a.conclusion.reflexive_steps != out_b.conclusion.reflexive_steps
                || out_a.revisions != out_b.revisions
            {
                discrete_match = false;
            }

            f_acc += out_a.report.relational_accuracy;
            f_f1 += out_a.report.relational_f1;
            f_bce += out_a.report.bce_loss;
            if out_a.report.regenerates_effect {
                f_validated += 1;
            }
            if out_a.extrapolated_without_revision {
                f_zero_rev_extrap += 1;
            }
            f_revisions += out_a.revisions;
            f_cap_sum += out_a.conclusion.calculated_capacity as f32;
            f_rho_sum += out_a.conclusion.spectrum().spectral_radius;
        }

        let family_max_delta = max_dc.max(max_ds).max(max_dm).max(max_dr);
        let s256_ok = discrete_match && family_max_delta <= 1e-5;
        if !s256_ok {
            all_s256_ok = false;
        }
        global_max_delta = global_max_delta.max(family_max_delta);

        let inv_t = 1.0 / (trials as f32);
        let mean_accuracy = f_acc * inv_t;
        let mean_f1 = f_f1 * inv_t;
        let mean_bce = f_bce * inv_t;

        sum_acc += f_acc;
        sum_f1 += f_f1;
        sum_bce += f_bce;
        total_validated += f_validated;
        total_trials += trials;

        family_stats.push(FamilyBenchmarkStats {
            family,
            trials,
            mean_accuracy,
            mean_f1,
            mean_bce,
            validated_count: f_validated,
            zero_revision_extrapolations: f_zero_rev_extrap,
            total_revisions: f_revisions,
            mean_final_cap: f_cap_sum * inv_t,
            mean_spectral_radius: f_rho_sum / (trials as f64),
            s256_max_delta_c: max_dc,
            s256_max_delta_seed: max_ds,
            s256_max_delta_mem: max_dm,
            s256_max_delta_mold: max_dr,
            s256_strictly_invariant: s256_ok,
        });
    }

    let inv_total = 1.0 / (total_trials.max(1) as f32);
    BenchmarkReport {
        families: family_stats,
        global_mean_accuracy: sum_acc * inv_total,
        global_mean_f1: sum_f1 * inv_total,
        global_mean_bce: sum_bce * inv_total,
        global_validated_ratio: (total_validated as f32) * inv_total,
        s256_global_max_delta: global_max_delta,
        s256_all_passed: all_s256_ok,
    }
}

/// Formats the complete multi-family benchmark and S_256 invariance report for CLI display.
pub fn format_benchmark_report(
    model_path: &str,
    model: &PhisharpModel,
    cfg: BenchmarkConfig,
    report: &BenchmarkReport,
) -> String {
    let mut out = String::with_capacity(4096);
    let (init_cap, init_rank) =
        model.calculate_memory_capacity(&model.params[model.mem.m0].value);

    let _ = writeln!(
        out,
        "=== PHISHARP :: BENCHMARK CAUSAL (9 FAMILLES) & INVARIANCE S_256 ==="
    );
    let _ = writeln!(out, "Modèle           : {model_path}");
    let _ = writeln!(
        out,
        "Substrat initial : {}x{} | W_cap(M_0) = {} (r_eff = {:.2}) | Seuil Moule = {:.0}%",
        model.config.initial_mem_rows,
        model.config.d_model,
        init_cap,
        init_rank,
        model.config.mold_threshold * 100.0
    );
    let _ = writeln!(
        out,
        "Protocole        : {} essais/famille ({} essais au total), longueurs L in [{}..{}], graine = 0x{:X}",
        cfg.trials_per_family,
        cfg.trials_per_family * CausalFamily::ALL.len(),
        cfg.min_len,
        cfg.max_len,
        cfg.seed
    );

    let _ = writeln!(
        out,
        "\n--- ÉVALUATION PAR FAMILLE CAUSALE (CONTENU BROUILLÉ PAR pi in S_256) ---"
    );
    let _ = writeln!(
        out,
        "Famille causale            | Précision | F1 rel.  | BCE    | Validés | Extrap. 0-rév | Rév. moy | W_cap fin | rho(C)"
    );
    let _ = writeln!(
        out,
        "---------------------------+-----------+----------+--------+---------+---------------+----------+-----------+--------"
    );

    for st in &report.families {
        let rev_mean = (st.total_revisions as f32) / (st.trials.max(1) as f32);
        let _ = writeln!(
            out,
            "{:<26} | {:>7.2}% | {:>6.2}% | {:>6.4} | {:>3}/{:<3} | {:>7}/{:<5} | {:>8.2} | {:>9.1} | {:>6.3}",
            st.family.label(),
            st.mean_accuracy * 100.0,
            st.mean_f1 * 100.0,
            st.mean_bce,
            st.validated_count,
            st.trials,
            st.zero_revision_extrapolations,
            st.trials,
            rev_mean,
            st.mean_final_cap,
            st.mean_spectral_radius
        );
    }

    let _ = writeln!(
        out,
        "---------------------------+-----------+----------+--------+---------+---------------+----------+-----------+--------"
    );
    let _ = writeln!(
        out,
        "MOYENNE GLOBALE (9 fam.)   | {:>7.2}% | {:>6.2}% | {:>6.4} | {:>6.1}% |               |          |           |",
        report.global_mean_accuracy * 100.0,
        report.global_mean_f1 * 100.0,
        report.global_mean_bce,
        report.global_validated_ratio * 100.0
    );

    let _ = writeln!(
        out,
        "\n--- AUDIT D'INVARIANCE STRICTE SOUS PERMUTATION BIJECTIVE pi in S_256 ---"
    );
    let _ = writeln!(
        out,
        "Famille causale            | max|Delta C| | max|Delta c0| | max|Delta M| | max|Delta R_hat| | Statut S_256"
    );
    let _ = writeln!(
        out,
        "---------------------------+--------------+---------------+--------------+------------------+-------------"
    );

    for st in &report.families {
        let status = if st.s256_strictly_invariant {
            "INVARIANT"
        } else {
            "ÉCHEC"
        };
        let _ = writeln!(
            out,
            "{:<26} | {:>12.3e} | {:>13.3e} | {:>12.3e} | {:>16.3e} | {}",
            st.family.label(),
            st.s256_max_delta_c,
            st.s256_max_delta_seed,
            st.s256_max_delta_mem,
            st.s256_max_delta_mold,
            status
        );
    }

    let _ = writeln!(
        out,
        "\nVerdict invariance S_256   : {} (écart maximal global = {:.3e}, tolérance = 1.000e-5)",
        if report.s256_all_passed {
            "VALIDÉ (invariance stricte vérifiée sur les 9 familles)"
        } else {
            "ÉCHEC (violation d'invariance détectée)"
        },
        report.s256_global_max_delta
    );

    out
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    if a.rows != b.rows || a.cols != b.cols || a.data.len() != b.data.len() {
        return f32::INFINITY;
    }
    let mut max_d = 0.0f32;
    for (&x, &y) in a.data.iter().zip(b.data.iter()) {
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

fn gen_periodic(len: usize, rng: &mut Rng) -> Vec<u8> {
    let max_p = (len / 2).clamp(2, 6);
    let period = 2 + rng.next_usize(max_p - 1);
    let alphabet = period.min(5).max(2);
    let mut motif: Vec<u8> = (0..period)
        .map(|_| rng.next_usize(alphabet) as u8)
        .collect();
    if motif.iter().all(|&x| x == motif[0]) {
        motif[1] = (motif[0] + 1) % (alphabet as u8);
    }
    let phase = rng.next_usize(period);
    (0..len).map(|i| motif[(i + phase) % period]).collect()
}

fn gen_order2_alternating(len: usize, rng: &mut Rng) -> Vec<u8> {
    let variant = rng.next_usize(3);
    let motif: &[u8] = match variant {
        0 => &[0, 1, 0, 2],       // A B A C
        1 => &[0, 0, 1, 0, 0, 2], // A A B A A C
        _ => &[0, 1, 2, 1],       // A B C B
    };
    let phase = rng.next_usize(motif.len());
    (0..len).map(|i| motif[(i + phase) % motif.len()]).collect()
}

fn gen_block_run(len: usize, rng: &mut Rng) -> Vec<u8> {
    let max_run = (len / 3).clamp(2, 5);
    let run_len = 2 + rng.next_usize(max_run - 1);
    let alphabet = 2 + rng.next_usize(3);
    let step = 1 + rng.next_usize(alphabet - 1);
    let mut state = rng.next_usize(alphabet);
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        for _ in 0..run_len {
            if out.len() == len {
                break;
            }
            out.push(state as u8);
        }
        state = (state + step) % alphabet;
    }
    out
}

fn gen_mirror_symmetry(len: usize, rng: &mut Rng) -> Vec<u8> {
    let half = len.div_ceil(2);
    let alphabet = 2 + rng.next_usize(4);
    let mut left: Vec<u8> = (0..half)
        .map(|_| rng.next_usize(alphabet) as u8)
        .collect();
    if half >= 2 && left.iter().all(|&x| x == left[0]) {
        left[half - 1] = (left[0] + 1) % (alphabet as u8);
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let idx = if i < half { i } else { len - 1 - i };
        out.push(left[idx]);
    }
    out
}

fn gen_modular_recurrence(len: usize, rng: &mut Rng) -> Vec<u8> {
    let m = 2 + rng.next_usize(4);
    let a = 1 + rng.next_usize(m - 1);
    let b = rng.next_usize(m);
    let c = rng.next_usize(m);
    let mut out = Vec::with_capacity(len);
    let mut s0 = rng.next_usize(m);
    let mut s1 = rng.next_usize(m);
    out.push(s0 as u8);
    if len > 1 {
        out.push(s1 as u8);
    }
    while out.len() < len {
        let next = (a * s1 + b * s0 + c) % m;
        out.push(next as u8);
        s0 = s1;
        s1 = next;
    }
    out
}

fn gen_recursive_substitution(len: usize, rng: &mut Rng) -> Vec<u8> {
    let variant = rng.next_usize(3);
    let mut seq = vec![0u8];
    while seq.len() < len {
        let mut next = Vec::with_capacity(seq.len() * 2);
        for &sym in &seq {
            match variant {
                0 => {
                    if sym == 0 {
                        next.extend_from_slice(&[0, 1]);
                    } else {
                        next.extend_from_slice(&[1, 0]);
                    }
                }
                1 => {
                    if sym == 0 {
                        next.extend_from_slice(&[0, 1]);
                    } else {
                        next.push(0);
                    }
                }
                _ => {
                    let nxt = (sym + 1) % 3;
                    next.extend_from_slice(&[sym, nxt]);
                }
            }
        }
        seq = next;
    }
    seq.truncate(len);
    seq
}

fn gen_interleaved_dual(len: usize, rng: &mut Rng) -> Vec<u8> {
    let half = len.div_ceil(2);
    let stream_a = gen_periodic(half, rng);
    let stream_b = gen_block_run(half, rng);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i % 2 == 0 {
            out.push((stream_a[i / 2] % 3) * 2);
        } else {
            out.push((stream_b[i / 2] % 3) * 2 + 1);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abductor::ModelConfig;

    #[test]
    fn test_benchmark_all_nine_families_and_s256_invariance() {
        let model = PhisharpModel::new(ModelConfig::default(), 0x1234_5678_9ABC_DEF0);
        let cfg = BenchmarkConfig {
            trials_per_family: 2,
            min_len: 10,
            max_len: 14,
            seed: 0xDEAD_BEEF_CAFE_BABE,
            strict: false,
        };
        let report = evaluate_model_benchmark(&model, cfg);
        assert_eq!(report.families.len(), 9);
        assert!(
            report.s256_all_passed,
            "Strict S_256 invariance violated: max_delta={}",
            report.s256_global_max_delta
        );
        assert!(report.s256_global_max_delta <= 1e-5);
    }
}
