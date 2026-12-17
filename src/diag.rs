use crate::data::{
    SampleFamily, sample_conjecture_switch_stream, sample_heldout_perception,
    sample_training_perception,
};
use crate::engine::{abduce_stream, format_preview_capped, verify_alphabet_subset};
use crate::linalg::{self, Rng};
use crate::model::{ParamLayout, PhisharpModel, count_active_slots};
use crate::relation::{
    apply_perm, byte_rel_matrix, canonical_pattern_label, corrupt_conclusion_rel,
    count_distinct_bytes, encode_window, format_bytes_diagnostic, random_byte_perm,
};

#[derive(Clone, Debug)]
pub struct DiagSummary {
    pub grad_check_ok: bool,
    pub equivariance_ok: bool,
    pub memory_finite_ok: bool,
    pub anti_leak_ok: bool,
    pub revision_ok: bool,
}

/// Enumerate every single contiguous parameter span in `ParamLayout` so gradient
/// checking cannot accidentally skip a weight, bias, LayerNorm, or gate.
fn all_param_spans(lay: &ParamLayout) -> Vec<(&'static str, usize, usize)> {
    let mut out = Vec::with_capacity(68);
    let push_lin = |v: &mut Vec<(&'static str, usize, usize)>,
                    name_w: &'static str,
                    name_b: &'static str,
                    w: usize,
                    b: usize,
                    w_len: usize,
                    out_dim: usize| {
        v.push((name_w, w, w_len));
        v.push((name_b, b, out_dim));
    };
    let push_ln = |v: &mut Vec<(&'static str, usize, usize)>,
                   name_g: &'static str,
                   name_b: &'static str,
                   g: usize,
                   b: usize,
                   dim: usize| {
        v.push((name_g, g, dim));
        v.push((name_b, b, dim));
    };

    push_lin(&mut out, "l_in.w", "l_in.b", lay.l_in.w, lay.l_in.b, lay.l_in.w_len(), lay.l_in.out_dim);
    push_ln(&mut out, "ln_u.g", "ln_u.b", lay.ln_u.g, lay.ln_u.b, lay.ln_u.dim);
    push_lin(&mut out, "l_qm.w", "l_qm.b", lay.l_qm.w, lay.l_qm.b, lay.l_qm.w_len(), lay.l_qm.out_dim);
    push_lin(&mut out, "l_mout.w", "l_mout.b", lay.l_mout.w, lay.l_mout.b, lay.l_mout.w_len(), lay.l_mout.out_dim);
    push_lin(&mut out, "l_q.w", "l_q.b", lay.l_q.w, lay.l_q.b, lay.l_q.w_len(), lay.l_q.out_dim);
    push_lin(&mut out, "l_k.w", "l_k.b", lay.l_k.w, lay.l_k.b, lay.l_k.w_len(), lay.l_k.out_dim);
    push_lin(&mut out, "l_v.w", "l_v.b", lay.l_v.w, lay.l_v.b, lay.l_v.w_len(), lay.l_v.out_dim);
    out.push(("s_att_r", lay.s_att_r, 1));
    out.push(("s_att_d", lay.s_att_d, 1));
    out.push(("v_att_pair", lay.v_att_pair, crate::model::PAIR_DIM));
    push_lin(&mut out, "l_m_proj.w", "l_m_proj.b", lay.l_m_proj.w, lay.l_m_proj.b, lay.l_m_proj.w_len(), lay.l_m_proj.out_dim);
    push_lin(&mut out, "l_eq_proj.w", "l_eq_proj.b", lay.l_eq_proj.w, lay.l_eq_proj.b, lay.l_eq_proj.w_len(), lay.l_eq_proj.out_dim);
    push_lin(&mut out, "l_er_proj.w", "l_er_proj.b", lay.l_er_proj.w, lay.l_er_proj.b, lay.l_er_proj.w_len(), lay.l_er_proj.out_dim);
    push_lin(&mut out, "l_at_proj.w", "l_at_proj.b", lay.l_at_proj.w, lay.l_at_proj.b, lay.l_at_proj.w_len(), lay.l_at_proj.out_dim);
    push_lin(&mut out, "l_g_proj.w", "l_g_proj.b", lay.l_g_proj.w, lay.l_g_proj.b, lay.l_g_proj.w_len(), lay.l_g_proj.out_dim);
    push_lin(&mut out, "l_zu.w", "l_zu.b", lay.l_zu.w, lay.l_zu.b, lay.l_zu.w_len(), lay.l_zu.out_dim);
    push_lin(&mut out, "l_zc.w", "l_zc.b", lay.l_zc.w, lay.l_zc.b, lay.l_zc.w_len(), lay.l_zc.out_dim);
    push_ln(&mut out, "ln_h.g", "ln_h.b", lay.ln_h.g, lay.ln_h.b, lay.ln_h.dim);

    push_lin(&mut out, "l_mk.w", "l_mk.b", lay.l_mk.w, lay.l_mk.b, lay.l_mk.w_len(), lay.l_mk.out_dim);
    push_lin(&mut out, "l_mv.w", "l_mv.b", lay.l_mv.w, lay.l_mv.b, lay.l_mv.w_len(), lay.l_mv.out_dim);
    push_lin(&mut out, "l_mb.w", "l_mb.b", lay.l_mb.w, lay.l_mb.b, lay.l_mb.w_len(), lay.l_mb.out_dim);
    push_lin(&mut out, "l_md.w", "l_md.b", lay.l_md.w, lay.l_md.b, lay.l_md.w_len(), lay.l_md.out_dim);

    push_lin(&mut out, "l_cpos.w", "l_cpos.b", lay.l_cpos.w, lay.l_cpos.b, lay.l_cpos.w_len(), lay.l_cpos.out_dim);
    push_lin(&mut out, "l_sqm.w", "l_sqm.b", lay.l_sqm.w, lay.l_sqm.b, lay.l_sqm.w_len(), lay.l_sqm.out_dim);
    push_lin(&mut out, "l_smout.w", "l_smout.b", lay.l_smout.w, lay.l_smout.b, lay.l_smout.w_len(), lay.l_smout.out_dim);
    push_lin(&mut out, "l_sq.w", "l_sq.b", lay.l_sq.w, lay.l_sq.b, lay.l_sq.w_len(), lay.l_sq.out_dim);
    push_lin(&mut out, "l_chk.w", "l_chk.b", lay.l_chk.w, lay.l_chk.b, lay.l_chk.w_len(), lay.l_chk.out_dim);
    push_lin(&mut out, "l_chv.w", "l_chv.b", lay.l_chv.w, lay.l_chv.b, lay.l_chv.w_len(), lay.l_chv.out_dim);
    push_ln(&mut out, "ln_slot.g", "ln_slot.b", lay.ln_slot.g, lay.ln_slot.b, lay.ln_slot.dim);
    push_lin(&mut out, "l_keep.w", "l_keep.b", lay.l_keep.w, lay.l_keep.b, lay.l_keep.w_len(), lay.l_keep.out_dim);

    push_lin(&mut out, "l_pq.w", "l_pq.b", lay.l_pq.w, lay.l_pq.b, lay.l_pq.w_len(), lay.l_pq.out_dim);
    push_lin(&mut out, "l_pqm.w", "l_pqm.b", lay.l_pqm.w, lay.l_pqm.b, lay.l_pqm.w_len(), lay.l_pqm.out_dim);
    push_lin(&mut out, "l_pmout.w", "l_pmout.b", lay.l_pmout.w, lay.l_pmout.b, lay.l_pmout.w_len(), lay.l_pmout.out_dim);
    push_lin(&mut out, "l_sk.w", "l_sk.b", lay.l_sk.w, lay.l_sk.b, lay.l_sk.w_len(), lay.l_sk.out_dim);

    out
}

pub fn test_gradient_check(model: &PhisharpModel, seed: u64) -> bool {
    println!("\n=== [DIAG 1] Analytical BPTT vs Central Finite Differences ===");
    let spans = all_param_spans(&model.layout);
    let covered: usize = spans.iter().map(|&(_, _, len)| len).sum();
    if covered != model.layout.total_params {
        println!(
            "[FAIL] layout span coverage mismatch: covered={} total_params={}",
            covered, model.layout.total_params
        );
        return false;
    }

    let mut rng = Rng::from_seed(seed ^ 0x64AD_C4EC_0001);
    let probe_len = model.cfg.win_len.min(10).max(4);
    let raw_bytes: Vec<u8> = (0..probe_len)
        .map(|i| match i % 4 {
            0 => 0x00,
            1 => 0x7F,
            2 => 0x00,
            _ => 0xFF,
        })
        .collect();
    let enc = encode_window(&raw_bytes, model.cfg.win_len, model.cfg.win_width);

    // Non-zero initial memory so decay/read/overwrite paths carry live gradients.
    let mut m_init = vec![0.0f32; model.cfg.mem_size()];
    for v in &mut m_init {
        *v = rng.next_normal() * 0.15;
    }

    let mut probe = model.clone();
    let cache = probe.forward_cache(&enc, &m_init);
    let bad_rels = probe.sample_bad_rels(&cache, &mut rng);
    let active_hinge_steps = cache
        .steps
        .iter()
        .filter(|st| count_active_slots(&st.alive) >= 2)
        .count();

    let mut analytic = vec![0.0f32; probe.param_count()];
    let rep = probe.loss_and_grads_fixed(&enc, &m_init, Some(&bad_rels), &mut analytic);
    let finite_ok = analytic.iter().all(|v| v.is_finite()) && rep.total_loss.is_finite();

    // 1A. Full-vector and per-stage directional derivative checks (high SNR in f32).
    let lay = &model.layout;
    let stages = [
        ("all", 0usize, lay.total_params),
        ("stageA_core", 0, lay.l_mk.w),
        ("stageB_mem", lay.l_mk.w, lay.l_cpos.w),
        ("stageC_conc", lay.l_cpos.w, lay.l_pq.w),
        ("stageD_mold", lay.l_pq.w, lay.total_params),
    ];
    let eps_dir = 3e-3f32;
    let base_params = probe.params.clone();
    let mut dir_ok = true;
    println!("directional derivative check (eps_dir={:.1e}, threshold rel < 2.0e-2):", eps_dir);
    for &(sname, s0, s1) in &stages {
        let g_norm = linalg::vec_l2_norm(&analytic[s0..s1]);
        if !g_norm.is_finite() || g_norm < 1e-8 {
            println!("  {:12}: SKIP (norm={:.3e})", sname, g_norm);
            continue;
        }
        let inv_n = 1.0 / g_norm;
        for i in s0..s1 {
            probe.params[i] = base_params[i] + eps_dir * analytic[i] * inv_n;
        }
        let lp = probe.loss_only_fixed(&enc, &m_init, Some(&bad_rels));
        for i in s0..s1 {
            probe.params[i] = base_params[i] - eps_dir * analytic[i] * inv_n;
        }
        let lm = probe.loss_only_fixed(&enc, &m_init, Some(&bad_rels));
        for i in s0..s1 {
            probe.params[i] = base_params[i];
        }
        let num_d = (lp - lm) / (2.0 * eps_dir);
        let ana_d = g_norm;
        let abs_d = (ana_d - num_d).abs();
        let rel_d = abs_d / ana_d.max(num_d.abs()).max(1e-6);
        if rel_d >= 0.02 {
            dir_ok = false;
        }
        println!(
            "  {:12}: ana={:+.6e} num={:+.6e} abs={:.3e} rel={:.3e}",
            sname, ana_d, num_d, abs_d, rel_d
        );
    }

    // 1B. Per-span central finite differences across all 65/65 spans.
    let eps = 1e-2f32;
    let ulp_floor_est = 4.0 * f32::EPSILON * rep.total_loss.abs().max(1.0) / (2.0 * eps);
    let mut checked = 0usize;
    let mut nonzero_checked = 0usize;
    let mut max_abs_err = 0.0f32;
    let mut max_rel_err = 0.0f32;
    let mut worst: Vec<(f32, f32, &'static str, usize, f32, f32)> = Vec::new();

    for &(name, start, len) in &spans {
        let picks = len.min(2);
        for k in 0..picks {
            let offset = if picks == 1 {
                0
            } else {
                rng.next_usize(len)
            };
            let idx = start + offset;
            let orig = probe.params[idx];

            probe.params[idx] = orig + eps;
            let lp = probe.loss_only_fixed(&enc, &m_init, Some(&bad_rels));
            probe.params[idx] = orig - eps;
            let lm = probe.loss_only_fixed(&enc, &m_init, Some(&bad_rels));
            probe.params[idx] = orig;

            let num_g = (lp - lm) / (2.0 * eps);
            let ana_g = analytic[idx];
            let abs_err = (ana_g - num_g).abs();
            let denom = ana_g.abs().max(num_g.abs()).max(1e-3);
            let rel_err = abs_err / denom;

            if ana_g.abs() > 1e-6 || num_g.abs() > 1e-6 {
                nonzero_checked += 1;
            }
            if abs_err > max_abs_err {
                max_abs_err = abs_err;
            }
            if rel_err > max_rel_err {
                max_rel_err = rel_err;
            }
            worst.push((rel_err, abs_err, name, idx, ana_g, num_g));
            checked += 1;
            if k == 0 && len == 1 {
                break;
            }
        }
    }

    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    let passed = finite_ok && dir_ok && max_rel_err < 0.08 && max_abs_err < 0.02;

    println!(
        "spans_covered={}/{} ({} params total) | sampled={} (nonzero={}) | hinge_active_steps={}/{}",
        spans.len(),
        spans.len(),
        covered,
        checked,
        nonzero_checked,
        active_hinge_steps,
        model.cfg.n_steps,
    );
    println!(
        "eps={:.1e} (est f32 ~4ULP floor={:.3e}) | loss={:.5} contrast_loss={:.5} | max_abs_err={:.3e} | max_rel_err={:.3e} | grads_finite={}",
        eps, ulp_floor_est, rep.total_loss, rep.final_contrast_loss, max_abs_err, max_rel_err, finite_ok
    );
    println!("top 5 worst gradient entries:");
    for &(rel, abs_e, name, idx, ana, num) in worst.iter().take(5) {
        println!(
            "  {:14}[{:5}] ana={:+.6e} num={:+.6e} abs={:.3e} rel={:.3e}",
            name, idx, ana, num, abs_e, rel
        );
    }
    println!(
        "{}",
        if passed {
            "[PASS] analytical BPTT matches directional and per-span finite differences"
        } else {
            "[FAIL] gradient mismatch or non-finite values detected"
        }
    );
    passed
}

pub fn test_s256_equivariance(model: &PhisharpModel, n_trials: usize, seed: u64) -> bool {
    println!("\n=== [DIAG 2] Exact S_256 Byte Permutation Equivariance ===");
    let mut rng = Rng::from_seed(seed ^ 0x5256_E001);
    let m0 = model.zero_memory();
    let w = model.cfg.win_len;

    let mut max_b_diff = 0.0f32;
    let mut max_a_diff = 0.0f32;
    let mut max_r_diff = 0.0f32;
    let mut max_alive_diff = 0.0f32;
    let mut exact_conc_ok = 0usize;
    let mut exact_src_ok = 0usize;
    let mut alphabet_ok = 0usize;

    for t in 0..n_trials {
        let bytes = if t == 0 {
            // Deliberately stress extreme bytes: 0x00, 0x0A ('\n'), 0x0D ('\r'), 0xFF.
            let pat = [0x00u8, 0xFF, 0x0A, 0x00, 0xFF, 0x0D, 0x00, 0xFF];
            (0..w).map(|i| pat[i % pat.len()]).collect()
        } else {
            sample_training_perception(&mut rng, w).bytes
        };
        let perm = random_byte_perm(&mut rng);
        let bytes_pi = apply_perm(&bytes, &perm);

        let inf = model.infer_window(&bytes, &m0);
        let inf_pi = model.infer_window(&bytes_pi, &m0);

        for i in 0..inf.b_probs.len() {
            let d = (inf.b_probs[i] - inf_pi.b_probs[i]).abs();
            if d > max_b_diff {
                max_b_diff = d;
            }
        }
        for i in 0..inf.a_probs.len() {
            let d = (inf.a_probs[i] - inf_pi.a_probs[i]).abs();
            if d > max_a_diff {
                max_a_diff = d;
            }
        }
        for i in 0..inf.r_hat_soft.len() {
            let d = (inf.r_hat_soft[i] - inf_pi.r_hat_soft[i]).abs();
            if d > max_r_diff {
                max_r_diff = d;
            }
        }
        for i in 0..inf.alive.len() {
            let d = (inf.alive[i] - inf_pi.alive[i]).abs();
            if d > max_alive_diff {
                max_alive_diff = d;
            }
        }

        if inf_pi.conc_bytes == apply_perm(&inf.conc_bytes, &perm) {
            exact_conc_ok += 1;
        }
        if inf_pi.conc_src_idx == inf.conc_src_idx {
            exact_src_ok += 1;
        }
        if verify_alphabet_subset(&bytes, &inf.conc_bytes)
            && verify_alphabet_subset(&bytes_pi, &inf_pi.conc_bytes)
        {
            alphabet_ok += 1;
        }
    }

    let passed = max_b_diff <= 1e-6
        && max_a_diff <= 1e-6
        && max_r_diff <= 1e-6
        && max_alive_diff <= 1e-6
        && exact_conc_ok == n_trials
        && exact_src_ok == n_trials
        && alphabet_ok == n_trials;

    println!(
        "trials={} | max_diff: B={:.3e} A={:.3e} R_hat={:.3e} alive={:.3e}",
        n_trials, max_b_diff, max_a_diff, max_r_diff, max_alive_diff
    );
    println!(
        "exact_conc_equiv={}/{} | exact_src_idx_inv={}/{} | alphabet_subset_ok={}/{}",
        exact_conc_ok, n_trials, exact_src_ok, n_trials, alphabet_ok, n_trials
    );
    println!(
        "{}",
        if passed {
            "[PASS] strictly S_256-equivariant with exact alphabet transduction"
        } else {
            "[FAIL] S_256 equivariance or alphabet transduction violated"
        }
    );
    passed
}

pub fn test_anti_leak_ablation(model: &PhisharpModel, n_trials: usize, seed: u64) -> bool {
    println!("\n=== [DIAG 3] Anti-Leak Mold Ablation: R(C) vs Corrupted vs Identity ===");
    let mut rng = Rng::from_seed(seed ^ 0xAB1A_7E01);
    let m0 = model.zero_memory();
    let w = model.cfg.win_len;
    let lc = model.cfg.conc_max;

    let mut tested = 0usize;
    let mut sum_bce_g = 0.0f32;
    let mut sum_bce_b = 0.0f32;
    let mut sum_bce_id = 0.0f32;
    let mut sum_mse_g = 0.0f32;
    let mut sum_mse_b = 0.0f32;
    let mut sum_mse_id = 0.0f32;
    let mut sum_acc_g = 0.0f32;
    let mut sum_acc_b = 0.0f32;
    let mut sum_acc_id = 0.0f32;

    let mut attempts = 0usize;
    while tested < n_trials && attempts < n_trials * 6 {
        attempts += 1;
        let sample = sample_training_perception(&mut rng, w);
        if count_distinct_bytes(&sample.bytes) < 2 {
            continue;
        }
        let inf = model.infer_window(&sample.bytes, &m0);
        if inf.conc_bytes.len() < 2 {
            continue;
        }
        let enc = encode_window(&sample.bytes, w, model.cfg.win_width);
        let r_good = byte_rel_matrix(&inf.conc_bytes, lc);
        let r_bad = corrupt_conclusion_rel(&r_good, lc, inf.conc_bytes.len(), &mut rng);
        let mut r_id = vec![0.0f32; lc * lc];
        for k in 0..inf.conc_bytes.len() {
            r_id[k * lc + k] = 1.0;
        }
        let mut alive_disc = vec![0.0f32; lc];
        for slot in alive_disc.iter_mut().take(inf.conc_bytes.len()) {
            *slot = 1.0;
        }

        let (_, rh_g) =
            model.eval_mold_external_for_len(&inf.m_final, &alive_disc, &r_good, enc.active_len);
        let (_, rh_b) =
            model.eval_mold_external_for_len(&inf.m_final, &alive_disc, &r_bad, enc.active_len);
        let (_, rh_id) =
            model.eval_mold_external_for_len(&inf.m_final, &alive_disc, &r_id, enc.active_len);

        let (bce_g, _) = linalg::matrix_bce_fwd(&rh_g, &enc.rel_mat, &enc.mask, w);
        let (bce_b, _) = linalg::matrix_bce_fwd(&rh_b, &enc.rel_mat, &enc.mask, w);
        let (bce_id, _) = linalg::matrix_bce_fwd(&rh_id, &enc.rel_mat, &enc.mask, w);

        let mut mg = 0.0f32;
        let mut mb = 0.0f32;
        let mut mid = 0.0f32;
        let mut ag = 0.0f32;
        let mut ab = 0.0f32;
        let mut aid = 0.0f32;
        let mut pairs = 0.0f32;
        for i in 0..enc.active_len {
            for j in 0..enc.active_len {
                let idx = i * w + j;
                let t = enc.rel_mat[idx];
                let dg = rh_g[idx] - t;
                let db = rh_b[idx] - t;
                let did = rh_id[idx] - t;
                mg += dg * dg;
                mb += db * db;
                mid += did * did;
                if (rh_g[idx] >= 0.5) == (t >= 0.5) {
                    ag += 1.0;
                }
                if (rh_b[idx] >= 0.5) == (t >= 0.5) {
                    ab += 1.0;
                }
                if (rh_id[idx] >= 0.5) == (t >= 0.5) {
                    aid += 1.0;
                }
                pairs += 1.0;
            }
        }
        let inv_p = 1.0 / pairs.max(1.0);
        sum_bce_g += bce_g;
        sum_bce_b += bce_b;
        sum_bce_id += bce_id;
        sum_mse_g += mg * inv_p;
        sum_mse_b += mb * inv_p;
        sum_mse_id += mid * inv_p;
        sum_acc_g += ag * inv_p;
        sum_acc_b += ab * inv_p;
        sum_acc_id += aid * inv_p;
        tested += 1;
    }

    if tested == 0 {
        println!("[FAIL] no sample had |C| >= 2 and distinct >= 2 (model collapsed to |C|=1?)");
        return false;
    }
    let inv = 1.0 / (tested as f32);
    let bce_g = sum_bce_g * inv;
    let bce_b = sum_bce_b * inv;
    let bce_id = sum_bce_id * inv;
    let mse_g = sum_mse_g * inv;
    let mse_b = sum_mse_b * inv;
    let mse_id = sum_mse_id * inv;
    let acc_g = sum_acc_g * inv;
    let acc_b = sum_acc_b * inv;
    let acc_id = sum_acc_id * inv;

    let acc_gap_bad = acc_g - acc_b;
    let mse_gap_bad = mse_b - mse_g;
    let passed = mse_gap_bad > 0.03 && acc_gap_bad > 0.03;

    println!("tested={} (non-trivial |C|>=2 & distinct>=2)", tested);
    println!(
        "  R(C_good):     bce={:.4}  mse={:.4}  soft_pair_acc={:5.1}%",
        bce_g,
        mse_g,
        acc_g * 100.0
    );
    println!(
        "  R(C_corrupt):  bce={:.4}  mse={:.4}  soft_pair_acc={:5.1}%  (delta_mse={:+.4}, delta_acc={:+.1}pp)",
        bce_b,
        mse_b,
        acc_b * 100.0,
        mse_gap_bad,
        acc_gap_bad * 100.0
    );
    println!(
        "  R(Identity):   bce={:.4}  mse={:.4}  soft_pair_acc={:5.1}%  (delta_mse={:+.4}, delta_acc={:+.1}pp)",
        bce_id,
        mse_id,
        acc_id * 100.0,
        mse_id - mse_g,
        (acc_g - acc_id) * 100.0
    );
    println!(
        "{}",
        if passed {
            "[PASS] Mold genuinely depends on R(C) relations (no bypass leak detected)"
        } else {
            "[FAIL] Weak R(C) dependence (expected on untrained model; on trained model check memory leak or collapse)"
        }
    );
    passed
}

pub fn test_reflexive_improvement(model: &PhisharpModel, n_trials: usize, seed: u64) {
    println!("\n=== [DIAG 4] Reflexive Loop Progression (step 0 -> step n-1) ===");
    let mut rng = Rng::from_seed(seed ^ 0x4EF1_EC70);
    let m0 = model.zero_memory();
    let ns = model.cfg.n_steps;

    let mut sum_bce = vec![0.0f32; ns];
    let mut sum_acc = vec![0.0f32; ns];
    let mut sum_bij = vec![0usize; ns];
    let mut sum_len = vec![0.0f32; ns];

    for _ in 0..n_trials {
        let sample = sample_training_perception(&mut rng, model.cfg.win_len);
        let inf = model.infer_window(&sample.bytes, &m0);
        for st in &inf.step_traces {
            sum_bce[st.step] += st.soft_bce;
            sum_acc[st.step] += st.discrete_pair_acc;
            if st.discrete_exact_bijection {
                sum_bij[st.step] += 1;
            }
            sum_len[st.step] += st.active_conc_len as f32;
        }
    }

    let inv = 1.0 / (n_trials.max(1) as f32);
    for s in 0..ns {
        println!(
            "  step {}: soft_bce={:.4} | disc_pair_acc={:5.1}% | exact_bij={:5.1}% | mean_|C|={:.2}",
            s,
            sum_bce[s] * inv,
            sum_acc[s] * inv * 100.0,
            (sum_bij[s] as f32) * inv * 100.0,
            sum_len[s] * inv
        );
    }
    if ns >= 2 {
        println!(
            "  delta (last - first): bce={:+.4} | pair_acc={:+.1}pp | exact_bij={:+.1}pp",
            (sum_bce[ns - 1] - sum_bce[0]) * inv,
            (sum_acc[ns - 1] - sum_acc[0]) * inv * 100.0,
            ((sum_bij[ns - 1] as f32) - (sum_bij[0] as f32)) * inv * 100.0,
        );
    }
}

pub fn test_family_and_ood_breakdown(model: &PhisharpModel, per_family: usize, seed: u64) {
    println!("\n=== [DIAG 5] Per-Family & Held-Out OOD Breakdown ===");
    let mut rng = Rng::from_seed(seed ^ 0xFA01_1700);
    let m0 = model.zero_memory();
    let w = model.cfg.win_len;

    let train_families = [
        SampleFamily::Constant,
        SampleFamily::Periodic,
        SampleFamily::PeriodicShifted,
        SampleFamily::BlockRepeat,
        SampleFamily::PalindromeFold,
        SampleFamily::MotifWithDup,
        SampleFamily::RegimeSwitch,
        SampleFamily::AllDistinct,
    ];

    println!(
        "  {:22} {:>4} {:>7} {:>8} {:>8} {:>6} {:>7} {:>8}",
        "family", "n", "bce", "bij%", "acc%", "|C|", "|C|/|E|", "copy%"
    );

    for &fam in &train_families {
        let mut cnt = 0usize;
        let mut attempts = 0usize;
        let mut s_bce = 0.0f32;
        let mut s_bij = 0usize;
        let mut s_acc = 0.0f32;
        let mut s_clen = 0.0f32;
        let mut s_ratio = 0.0f32;
        let mut s_copy = 0usize;
        let mut s_copy_elig = 0usize;

        while cnt < per_family && attempts < per_family * 60 {
            attempts += 1;
            let sample = sample_training_perception(&mut rng, w);
            if sample.family != fam {
                continue;
            }
            let inf = model.infer_window(&sample.bytes, &m0);
            s_bce += inf.soft_bce;
            if inf.discrete_exact_bijection {
                s_bij += 1;
            }
            s_acc += inf.discrete_pair_acc;
            s_clen += inf.conc_bytes.len() as f32;
            s_ratio += (inf.conc_bytes.len() as f32) / (sample.bytes.len().max(1) as f32);
            if count_distinct_bytes(&sample.bytes) < sample.bytes.len() {
                s_copy_elig += 1;
                if inf.conc_bytes.len() >= sample.bytes.len() {
                    s_copy += 1;
                }
            }
            cnt += 1;
        }
        if cnt == 0 {
            continue;
        }
        let inv = 1.0 / (cnt as f32);
        let copy_pct = if s_copy_elig > 0 {
            100.0 * (s_copy as f32) / (s_copy_elig as f32)
        } else {
            0.0
        };
        println!(
            "  {:22} {:>4} {:>7.4} {:>7.1}% {:>7.1}% {:>6.2} {:>7.2} {:>7.1}%",
            fam.name(),
            cnt,
            s_bce * inv,
            100.0 * (s_bij as f32) * inv,
            100.0 * s_acc * inv,
            s_clen * inv,
            s_ratio * inv,
            copy_pct
        );
    }

    for &(toggle, fam) in &[
        (true, SampleFamily::HeldOutInterleaved),
        (false, SampleFamily::HeldOutNestedFold),
    ] {
        let mut s_bce = 0.0f32;
        let mut s_bij = 0usize;
        let mut s_acc = 0.0f32;
        let mut s_clen = 0.0f32;
        let mut s_ratio = 0.0f32;
        let mut s_copy = 0usize;

        for _ in 0..per_family {
            let sample = sample_heldout_perception(&mut rng, w, toggle);
            let inf = model.infer_window(&sample.bytes, &m0);
            s_bce += inf.soft_bce;
            if inf.discrete_exact_bijection {
                s_bij += 1;
            }
            s_acc += inf.discrete_pair_acc;
            s_clen += inf.conc_bytes.len() as f32;
            s_ratio += (inf.conc_bytes.len() as f32) / (sample.bytes.len().max(1) as f32);
            if inf.conc_bytes.len() >= sample.bytes.len() {
                s_copy += 1;
            }
        }
        let inv = 1.0 / (per_family.max(1) as f32);
        println!(
            "  {:22} {:>4} {:>7.4} {:>7.1}% {:>7.1}% {:>6.2} {:>7.2} {:>7.1}%",
            fam.name(),
            per_family,
            s_bce * inv,
            100.0 * (s_bij as f32) * inv,
            100.0 * s_acc * inv,
            s_clen * inv,
            s_ratio * inv,
            100.0 * (s_copy as f32) * inv
        );
    }
}

pub fn test_conjecture_revision_live(model: &PhisharpModel, n_trials: usize, seed: u64) -> bool {
    println!("\n=== [DIAG 6] Live Widening-Effect Conjecture Revision ===");
    let mut rng = Rng::from_seed(seed ^ 0xC071_EC70);
    let w = model.cfg.win_len;
    let mut prefix_retained = 0usize;
    let mut widened_flagged_conjecture = 0usize;
    let mut revisions_triggered = 0usize;
    let mut alphabet_preserved = 0usize;
    let mut printed_sample = false;

    for _ in 0..n_trials {
        let stream = sample_conjecture_switch_stream(&mut rng, w, w);
        let res_prefix = abduce_stream(model, &stream[..w]);
        let res_full = abduce_stream(model, &stream);

        if res_prefix.retained {
            prefix_retained += 1;
        }
        if res_full.is_conjecture {
            widened_flagged_conjecture += 1;
        }
        if !res_full.revisions.is_empty() {
            revisions_triggered += 1;
        }
        if res_full.alphabet_ok {
            alphabet_preserved += 1;
        }

        if !printed_sample {
            printed_sample = true;
            println!("  sample switch stream (len={}):", stream.len());
            println!(
                "    prefix[0..{}]  canon={}  bytes={}",
                w,
                canonical_pattern_label(&stream[..w]),
                format_preview_capped(&stream[..w], 24)
            );
            println!(
                "    suffix[{}..{}] canon={}  bytes={}",
                w,
                stream.len(),
                canonical_pattern_label(&stream[w..]),
                format_preview_capped(&stream[w..], 24)
            );
            println!(
                "    prefix_status={} | C_prefix={} (canon={})",
                res_prefix.status.label(),
                format_bytes_diagnostic(&res_prefix.conclusion_bytes),
                canonical_pattern_label(&res_prefix.conclusion_bytes)
            );
            println!(
                "    widened_status={} | revisions={} | C_final={} (canon={})",
                res_full.status.label(),
                res_full.revisions.len(),
                format_bytes_diagnostic(&res_full.conclusion_bytes),
                canonical_pattern_label(&res_full.conclusion_bytes)
            );
            for rev in &res_full.revisions {
                println!(
                    "      revision@chunk={} offset={} conflict={:?} old_widened_acc={:.1}% old_C={} -> new_C={} (new_local_bij={})",
                    rev.chunk_idx,
                    rev.at_offset,
                    rev.conflict_idx,
                    rev.old_widened_pair_acc * 100.0,
                    format_bytes_diagnostic(&rev.old_conc),
                    format_bytes_diagnostic(&rev.new_conc),
                    rev.new_local_exact_bijection
                );
            }
        }
    }

    let passed = widened_flagged_conjecture == n_trials
        && alphabet_preserved == n_trials
        && revisions_triggered == n_trials;

    println!(
        "trials={} | prefix_retained={}/{} | widened_conjecture={}/{} | revisions_triggered={}/{} | alphabet_ok={}/{}",
        n_trials,
        prefix_retained,
        n_trials,
        widened_flagged_conjecture,
        n_trials,
        revisions_triggered,
        n_trials,
        alphabet_preserved,
        n_trials
    );
    println!(
        "{}",
        if passed {
            "[PASS] widening conflict always falsified and revised conjecture while staying in alphabet"
        } else {
            "[FAIL] conjecture revision check did not trigger on every regime switch"
        }
    );
    passed
}

pub fn test_memory_stability(model: &PhisharpModel, seed: u64) -> bool {
    println!("\n=== [DIAG 7] Online Matrix Memory Stability (6x viewport stream) ===");
    let mut rng = Rng::from_seed(seed ^ 0x11EA_57AB);
    let w = model.cfg.win_len;
    let mut stream = Vec::with_capacity(w * 6);
    for _ in 0..6 {
        stream.extend_from_slice(&sample_training_perception(&mut rng, w).bytes);
    }
    let res = abduce_stream(model, &stream);
    let mut all_finite = true;
    let mut max_norm = 0.0f32;
    let mut line = String::from("  mem_l2_norms:");
    for c in &res.chunks {
        if !c.mem_l2_norm.is_finite() {
            all_finite = false;
        }
        if c.mem_l2_norm > max_norm {
            max_norm = c.mem_l2_norm;
        }
        line.push_str(&format!(" c{}={:.3}", c.chunk_idx, c.mem_l2_norm));
    }
    println!("{}", line);
    let passed = all_finite && max_norm < 1e4;
    println!(
        "  max_mem_l2_norm={:.4} | revisions={}/{} | {}",
        max_norm,
        res.revisions.len(),
        res.chunks.len().saturating_sub(1),
        if passed {
            "[PASS] online matrix memory remained finite and bounded"
        } else {
            "[FAIL] online matrix memory diverged or became non-finite"
        }
    );
    passed
}

pub fn run_all_diagnostics(
    model: &PhisharpModel,
    samples: usize,
    seed: u64,
    skip_grad: bool,
) -> DiagSummary {
    let grad_check_ok = if skip_grad {
        println!("\n=== [DIAG 1] Analytical BPTT vs Central Finite Differences (SKIPPED) ===");
        true
    } else {
        test_gradient_check(model, seed)
    };
    let equivariance_ok = test_s256_equivariance(model, samples.min(24).max(4), seed);
    let anti_leak_ok = test_anti_leak_ablation(model, samples, seed);
    test_reflexive_improvement(model, samples, seed);
    test_family_and_ood_breakdown(model, (samples / 2).max(8), seed);
    let revision_ok = test_conjecture_revision_live(model, samples.min(16).max(4), seed);
    let memory_finite_ok = test_memory_stability(model, seed);

    println!("\n=== DIAGNOSTIC VERDICT SUMMARY ===");
    println!(
        "  grad_check={} | s256_equiv={} | anti_leak={} | conjecture_rev={} | mem_stable={}",
        if skip_grad {
            "SKIP"
        } else if grad_check_ok {
            "PASS"
        } else {
            "FAIL"
        },
        if equivariance_ok { "PASS" } else { "FAIL" },
        if anti_leak_ok { "PASS" } else { "FAIL" },
        if revision_ok { "PASS" } else { "FAIL" },
        if memory_finite_ok { "PASS" } else { "FAIL" },
    );

    DiagSummary {
        grad_check_ok,
        equivariance_ok,
        memory_finite_ok,
        anti_leak_ok,
        revision_ok,
    }
}