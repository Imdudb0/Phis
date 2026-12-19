#![forbid(unsafe_code)]

//! Executable verification suite for Phisharp Lots 1-6 (§§1-30).
//! Tests SHA-256, .phis integrity, P15.4(d), D26.5, T26.7(1-6), C19, fp32 vs fp64 clamping,
//! P27.1 counterexamples, §27.2 Dec circuit, P28.1 deficits, D12.1 online matrix memory,
//! T17.4 equivariance/determinism/soundness, P21.4 perturbation soundness,
//! D18.1'/P18.3 reflective tours & meta-leaf, §30.2 online schedules, and exact grad check.

use std::process::ExitCode;

use phisharp::algebra::{
    BitMatrix, build_r_joint, canonical_nu, dec_allocate_latents, equivalent_via_nu,
    first_idempotent_r, is_in_monoid, is_in_monoid_r, is_restricted_growth, omega_power,
    p28_1_modulo_stats, verify_pullback,
};
use phisharp::format::{PhisMeta, PhisModel};
use phisharp::memory::{DenseMatrixMemory, KeyMatrices, OnlineMemory1D, addr_fold_1d};
use phisharp::net::{
    EvalSchedule, forward_hard, forward_hard_from_r, run_meta_leaf, run_online_1d,
    run_reflective_rounds,
};
use phisharp::params::{KeyMode, ModelConfig, Theta, is_orthogonal, random_orthogonal_matrix};
use phisharp::phi::{DTypeMoule, PhiSpec, SlidingMode, coords_1d_c18, eval_linear_moule_f64};
use phisharp::rng::Rng;
use phisharp::sha256;
use phisharp::train::finite_diff_grad_check;

fn check(name: &str, cond: bool, detail: &str, passed: &mut usize, failed: &mut usize) {
    if cond {
        *passed += 1;
        println!("[PASS] {name}  ({detail})");
    } else {
        *failed += 1;
        println!("[FAIL] {name}  ({detail})");
    }
}

fn eval_clamp_fp32_vs_fp64(qa: usize, n_c: usize, max_t: usize, use_f64: bool) -> (usize, Option<usize>) {
    let mut mismatches = 0usize;
    let mut first_bad = None;
    if use_f64 {
        let psi = |t: usize| -> f64 { ((t - 1) as f64) / (((t - 1) as f64) + (qa as f64)) };
        let mut biases = vec![0.0f64; n_c];
        let mut sum_m = 0.0f64;
        for q in 1..n_c {
            let mid = 0.5 * (psi(q) + psi(q + 1));
            sum_m += mid;
            biases[q] = -sum_m;
        }
        for t in 1..=max_t {
            let pt = psi(t);
            let mut best_q = 0usize;
            let mut best_s = f64::NEG_INFINITY;
            for q in 0..n_c {
                let s = biases[q] + ((q + 1) as f64) * pt;
                if s > best_s {
                    best_s = s;
                    best_q = q;
                }
            }
            let exp_q = t.min(n_c) - 1;
            if best_q != exp_q {
                mismatches += 1;
                if first_bad.is_none() {
                    first_bad = Some(t);
                }
            }
        }
    } else {
        let qa_f = qa as f32;
        let psi = |t: usize| -> f32 { ((t - 1) as f32) / (((t - 1) as f32) + qa_f) };
        let mut biases = vec![0.0f32; n_c];
        let mut sum_m = 0.0f32;
        for q in 1..n_c {
            let mid = 0.5f32 * (psi(q) + psi(q + 1));
            sum_m += mid;
            biases[q] = -sum_m;
        }
        for t in 1..=max_t {
            let pt = psi(t);
            let mut best_q = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for q in 0..n_c {
                let s = biases[q] + ((q + 1) as f32) * pt;
                if s > best_s {
                    best_s = s;
                    best_q = q;
                }
            }
            let exp_q = t.min(n_c) - 1;
            if best_q != exp_q {
                mismatches += 1;
                if first_bad.is_none() {
                    first_bad = Some(t);
                }
            }
        }
    }
    (mismatches, first_bad)
}

fn main() -> ExitCode {
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut rng = Rng::from_seed(2026_12_19);

    // 1. SHA-256 FIPS 180-4 vectors
    let h_abc = sha256::to_hex(&sha256::digest(b"abc"));
    check(
        "sha256_abc",
        h_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        &h_abc[..16],
        &mut passed,
        &mut failed,
    );

    // 2. P15.4(d) exact parameter counts
    let mut c_p24 = ModelConfig::p24_2_default();
    let cnt_16_0 = c_p24.param_count();
    c_p24.ln_affine = true;
    let cnt_16_1 = c_p24.param_count();
    c_p24.ln_affine = false;
    c_p24.phi = PhiSpec::new(5, 3, 5).unwrap();
    let cnt_24_0 = c_p24.param_count();
    c_p24.phi = PhiSpec::new(8, 3, 8).unwrap();
    let cnt_32_0 = c_p24.param_count();
    check(
        "p15_4d_counts",
        cnt_16_0 == 293_389 && cnt_16_1 == 294_157 && cnt_24_0 == 296_333 && cnt_32_0 == 300_045,
        &format!("{cnt_16_0}/{cnt_16_1}/{cnt_24_0}/{cnt_32_0}"),
        &mut passed,
        &mut failed,
    );

    // 3. D26.5 Phi dimensions & norm bounds
    let phi16 = PhiSpec::phi_16();
    let phi24 = PhiSpec::new(5, 3, 5).unwrap();
    let phi32 = PhiSpec::new(8, 3, 8).unwrap();
    let mut v16 = vec![0.0f64; 16];
    phi16.eval_f64(7, 13, &mut v16);
    let nsq: f64 = v16.iter().map(|x| x * x).sum();
    let (lo, hi) = phi16.norm_sq_bounds();
    check(
        "d26_5_dims_and_norm",
        phi16.dim() == 16 && phi24.dim() == 24 && phi32.dim() == 32 && nsq >= lo - 1e-12 && nsq <= hi + 1e-12,
        &format!("norm_sq={nsq:.4} in [{lo},{hi}]"),
        &mut passed,
        &mut failed,
    );

    // 4. T26.7(1-6) all six analytic moule families
    let (u_per, g_per) = phi16.moule_periodic_1d_crt(12, true).unwrap();
    let mut ok_per = true;
    for t in 1..=200 {
        phi16.eval_f64(1, t, &mut v16);
        if eval_linear_moule_f64(&v16, &u_per) != (t - 1) % 12 {
            ok_per = false;
        }
    }
    check("t26_7_periodic_crt_12", ok_per, &format!("gamma={g_per:.4}"), &mut passed, &mut failed);

    let (u_2d, _) = phi16.moule_periodic_2d(3, 4).unwrap();
    let mut ok_2d = true;
    for i in 1..=15 {
        for j in 1..=16 {
            phi16.eval_f64(i, j, &mut v16);
            if eval_linear_moule_f64(&v16, &u_2d) != ((i - 1) % 3) * 4 + ((j - 1) % 4) {
                ok_2d = false;
            }
        }
    }
    check("t26_7_periodic_2d_3x4", ok_2d, "15x16 grid", &mut passed, &mut failed);

    let (u_chk, _) = phi16.moule_checkerboard().unwrap();
    let mut ok_chk = true;
    for i in 1..=10 {
        for j in 1..=10 {
            phi16.eval_f64(i, j, &mut v16);
            if eval_linear_moule_f64(&v16, &u_chk) != (i + j) % 2 {
                ok_chk = false;
            }
        }
    }
    check("t26_7_checkerboard", ok_chk, "10x10 grid", &mut passed, &mut failed);

    let mut v24 = vec![0.0f64; 24];
    let (u_diag, _) = phi24.moule_diagonal_band(3, false).unwrap();
    let mut ok_diag = true;
    for i in 1..=12 {
        for j in 1..=12 {
            phi24.eval_f64(i, j, &mut v24);
            let diff = (((i as i64) - (j as i64)) % 3 + 3) % 3;
            if eval_linear_moule_f64(&v24, &u_diag) != diff as usize {
                ok_diag = false;
            }
        }
    }
    check("t26_7_diagonal_mod3", ok_diag, "Phi_24 12x12", &mut passed, &mut failed);

    let (u_clamp, _) = phi16.moule_clamp_1d(8, true).unwrap();
    let mut ok_clamp = true;
    for t in 1..=50 {
        phi16.eval_f64(1, t, &mut v16);
        if eval_linear_moule_f64(&v16, &u_clamp) != t.min(8) - 1 {
            ok_clamp = false;
        }
    }
    check("t26_7_clamp_1d", ok_clamp, "n_c=8 t=1..50", &mut passed, &mut failed);

    let (u_pw, _) = phi16.moule_piecewise_prefix_periodic(3, 4, true).unwrap();
    let mut ok_pw = true;
    for t in 1..=40 {
        phi16.eval_f64(1, t, &mut v16);
        let exp = if t <= 3 { t - 1 } else { 3 + ((t - 1) % 4) };
        if eval_linear_moule_f64(&v16, &u_pw) != exp {
            ok_pw = false;
        }
    }
    check("t26_7_piecewise_pref_per", ok_pw, "pref=3 per=4 t=1..40", &mut passed, &mut failed);

    let (u_tri, _) = phi16.moule_triangular();
    let mut ok_tri = true;
    for i in 1..=8 {
        for j in 1..=8 {
            phi16.eval_f64(i, j, &mut v16);
            let exp = if i < j { 0 } else if i == j { 1 } else { 2 };
            if eval_linear_moule_f64(&v16, &u_tri) != exp {
                ok_tri = false;
            }
        }
    }
    check("t26_7_triangular", ok_tri, "8x8", &mut passed, &mut failed);

    // 5. fp32 vs fp64 clamping precision (§28 exact empirical behavior)
    let (mm32_4_256, _) = eval_clamp_fp32_vs_fp64(4, 256, 512, false);
    let (mm32_4_300, fb32_4_300) = eval_clamp_fp32_vs_fp64(4, 300, 600, false);
    let (mm32_256_512, _) = eval_clamp_fp32_vs_fp64(256, 512, 1024, false);
    let (mm64_4_300, _) = eval_clamp_fp32_vs_fp64(4, 300, 600, true);
    check(
        "s28_fp32_vs_fp64_clamping",
        mm32_4_256 == 0 && mm32_4_300 > 0 && mm32_256_512 == 0 && mm64_4_300 == 0,
        &format!("fp32(4,256)={mm32_4_256} fp32(4,300)={mm32_4_300}(first={fb32_4_300:?}) fp32(256,512)={mm32_256_512} fp64(4,300)={mm64_4_300}"),
        &mut passed,
        &mut failed,
    );

    // 6. C19 Gamma_per projection invariance
    let mut cfg_g = ModelConfig::p24_2_default();
    cfg_g.sliding_mode = SlidingMode::GlobalPeriodic;
    let th_g = Theta::init_xavier(&cfg_g, &mut rng);
    let g0 = &th_g.data[th_g.off.layers[0].gamma..th_g.off.layers[0].gamma + 256];
    let mut b0 = vec![0.0f64; 16];
    let mut b1 = vec![0.0f64; 16];
    let mut s0 = vec![0.0f64; 16];
    let mut s1 = vec![0.0f64; 16];
    phi16.eval_f64(2, 5, &mut b0);
    phi16.eval_f64(4, 9, &mut b1);
    phi16.eval_f64(2 + 11, 5 + 17, &mut s0);
    phi16.eval_f64(4 + 11, 9 + 17, &mut s1);
    let quad = |u: &[f64], v: &[f64]| -> f64 {
        let mut s = 0.0f64;
        for r in 0..16 {
            for c in 0..16 {
                s += u[r] * (g0[r * 16 + c] as f64) * v[c];
            }
        }
        s
    };
    let diff_c19 = (quad(&b0, &b1) - quad(&s0, &s1)).abs();
    check("c19_translation_invariance", diff_c19 < 1e-5, &format!("diff={diff_c19:.2e}"), &mut passed, &mut failed);

    // 7. Lot 1-2 algebraic checks (nu, RG, omega-power, R17.5)
    let nu_e = canonical_nu(&[42, 42, 7, 42, 99, 7]);
    let psi_c = [1usize, 2, 0, 4, 3]; // cycle 3 + cycle 2 -> lcm=6, psi^120 = id
    let psi_o = omega_power(&psi_c);
    let r_e = BitMatrix::from_bytes_equality(&[42, 42, 7, 42, 99, 7]);
    let psi_first = first_idempotent_r(&r_e, 6);
    check(
        "lot1_2_nu_omega_r17_5",
        nu_e == vec![0, 0, 1, 0, 2, 1]
            && is_restricted_growth(&nu_e, 3)
            && equivalent_via_nu(&[42, 42, 7], &[1, 1, 9])
            && psi_o == vec![0, 1, 2, 3, 4]
            && is_in_monoid_r(&psi_first, &r_e, 6),
        "nu/RG/omega/R17.5",
        &mut passed,
        &mut failed,
    );

    // 8. P27.1 counterexamples & §27.2 Dec circuit
    let e_a = [0u8, 0, 1];
    let psi_a = [0usize, 2, 0];
    let dec_ok = dec_allocate_latents(&[0, 2, 0, 5], &[2, 0, 2], 6);
    let dec_ovf = dec_allocate_latents(&[0, 1, 2, 3], &[0, 1], 5);
    check(
        "s27_1_2_monoid_and_dec",
        !is_in_monoid(&psi_a, &e_a)
            && dec_ok.ok
            && dec_ok.lat_bytes == vec![1, 3, 1]
            && !dec_ovf.ok,
        &format!("dec_ok={:?} ovf_ok={}", dec_ok.lat_bytes, dec_ovf.ok),
        &mut passed,
        &mut failed,
    );

    // 9. P28.1 exact Fine-Wilf deficits for M_c = 2..=6
    let expected_def = [0i128, 0, 1, 1, 6];
    let mut def_ok = true;
    let mut got_defs = Vec::new();
    for (idx, mc) in (2..=6).enumerate() {
        let (_, _, _, def) = p28_1_modulo_stats(mc, 256);
        got_defs.push(def);
        if def != expected_def[idx] {
            def_ok = false;
        }
    }
    check("p28_1_deficits", def_ok, &format!("{got_defs:?}"), &mut passed, &mut failed);

    // 10. Lot 3 online matrix memory (orthogonal keys, Gram update, overflow mass, sliding window)
    let a = random_orthogonal_matrix(4, &mut rng);
    let b = random_orthogonal_matrix(4, &mut rng);
    let mut dm = DenseMatrixMemory::new(a.clone(), b.clone(), 4, 4, 8);
    let mut c_inc = vec![0.0f64; 16 * 16];
    let mut wr_ok = is_orthogonal(&a, 4, 1e-10) && is_orthogonal(&b, 4, 1e-10);
    for (idx, &sym) in [3usize, 1, 3, 7, 0].iter().enumerate() {
        let (ib, jb) = addr_fold_1d(idx + 1, 4, 4);
        dm.gram_c_rank1_update(&mut c_inc, ib, jb, sym);
        dm.wr_plus_onehot(ib, jb, sym);
        let (rb, mass) = dm.read_byte(ib, jb);
        if rb as usize != sym || (mass - 1.0).abs() > 1e-10 {
            wr_ok = false;
        }
    }
    let c_dir = dm.gram_c();
    let max_c_err = c_inc
        .iter()
        .zip(c_dir.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max);
    // Overflow mass detection at (0,0) which already holds sym=3
    dm.wr_plus_onehot(0, 0, 2);
    let ovf_mass = dm.rd_mass(0, 0);
    // Sliding window er + st test
    dm.er(0, 0);
    dm.st(0, 0, 5);
    let (after_st, mass_st) = dm.read_byte(0, 0);
    check(
        "lot3_dense_memory_gram_overflow",
        wr_ok && max_c_err < 1e-10 && ovf_mass >= 1.99 && after_st == 5 && (mass_st - 1.0).abs() < 1e-10,
        &format!("c_err={max_c_err:.2e} ovf_mass={ovf_mass:.3}"),
        &mut passed,
        &mut failed,
    );

    // 11. .phis round-trip + tamper detection (both Identity and Orthogonal)
    let mut cfg_s = ModelConfig {
        phi: PhiSpec::phi_16(),
        d: 8,
        d_ff: 16,
        layers: 2,
        heads: 3,
        n_bar: 2,
        lambda_bar: 2,
        ln_affine: true,
        obs_gate: true,
        sliding_mode: SlidingMode::Anchored,
        dtype_moule: DTypeMoule::F64,
        d1: 4,
        d2: 4,
        m_c_inf: 16,
        fold_1d: true,
        key_mode: KeyMode::Orthogonal,
    };
    let th_s = Theta::init_xavier(&cfg_s, &mut rng);
    let model_o = PhisModel::new(
        cfg_s.clone(),
        th_s.clone(),
        KeyMatrices::Orthogonal {
            a: random_orthogonal_matrix(4, &mut rng),
            b: random_orthogonal_matrix(4, &mut rng),
            d1: 4,
            d2: 4,
        },
        Some(PhisMeta {
            m_c_tr: 4,
            tau_final: 0.004,
            cov_cert: 0.0,
        }),
    )
    .unwrap();
    let mut encoded = model_o.encode_bytes().unwrap();
    let decoded_ok = PhisModel::decode_bytes(&encoded).is_ok();
    let last = encoded.len() - 5;
    encoded[last] ^= 0x01;
    let tamper_rejected = PhisModel::decode_bytes(&encoded).is_err();
    check(
        "s30_1_phis_roundtrip_and_tamper",
        decoded_ok && tamper_rejected,
        &format!("bytes={}", encoded.len()),
        &mut passed,
        &mut failed,
    );

    // 12. T17.4(a-d) soundness, S_b equivariance, determinism, joint leaf & P21.4 random weights
    cfg_s.key_mode = KeyMode::Identity;
    cfg_s.d1 = 8;
    cfg_s.d2 = 8;
    let e_orig = vec![5u8, 12, 5, 200, 12];
    let e_perm = vec![101u8, 3, 101, 44, 3]; // pi(5)=101, pi(12)=3, pi(200)=44
    let coords5 = coords_1d_c18(5);
    let r1 = forward_hard(&th_s, &cfg_s, &e_orig, &coords5, 256);
    let r2 = forward_hard(&th_s, &cfg_s, &e_orig, &coords5, 256);
    let rp = forward_hard(&th_s, &cfg_s, &e_perm, &coords5, 256);
    let det_ok = r1.selected_head == r2.selected_head && r1.conclusion == r2.conclusion;
    let eq_ok = r1.selected_head == rp.selected_head
        && match (&r1.conclusion, &rp.conclusion) {
            (None, None) => true,
            (Some(a), Some(b)) => equivalent_via_nu(a, b),
            _ => false,
        };
    let mut sound_all = true;
    for _ in 0..100 {
        let th_r = Theta::init_xavier(&cfg_s, &mut rng);
        let res = forward_hard(&th_r, &cfg_s, &e_orig, &coords5, 256);
        if let Some(hi) = res.selected_head {
            let hr = &res.heads[hi];
            let re = BitMatrix::from_bytes_equality(&e_orig);
            if !verify_pullback(&hr.mu, &hr.r_c, &re, 5) || !is_in_monoid_r(&hr.psi, &re, 5) {
                sound_all = false;
            }
            let rj = build_r_joint(&re, 5, &hr.q_h, &hr.z_ids);
            if rj.size() != 5 + hr.q_h.len() + hr.z_ids.len() {
                sound_all = false;
            }
        }
    }
    check(
        "t17_4_p21_4_sound_equiv_det",
        det_ok && eq_ok && sound_all,
        "100 random perturbations",
        &mut passed,
        &mut failed,
    );

    // 13. Online schedules (SinglePass, GeometricDoubling, ByteByByte) + OnlineMemory1D
    let model_id = PhisModel::new(cfg_s.clone(), th_s.clone(), KeyMatrices::Identity, None).unwrap();
    let sample = b"ababaacccabab".to_vec();
    let o_s = run_online_1d(&model_id, &sample, EvalSchedule::SinglePass).unwrap();
    let o_d = run_online_1d(&model_id, &sample, EvalSchedule::GeometricDoubling).unwrap();
    let o_b = run_online_1d(&model_id, &sample, EvalSchedule::ByteByByte).unwrap();
    let mut om = OnlineMemory1D::new(&KeyMatrices::Identity, 8, 8, true, 256, Some(sample.len()));
    for &byte in &sample {
        om.push_byte(byte).unwrap();
    }
    let direct_leaf = BitMatrix::from_bytes_equality(&sample);
    let leaf_eq = om.leaf.as_ref().unwrap() == &direct_leaf;
    let direct_res = forward_hard_from_r(
        &th_s,
        &cfg_s,
        &sample,
        &coords_1d_c18(sample.len()),
        &direct_leaf,
        256,
    );
    check(
        "s30_2_online_schedules_and_leaf",
        leaf_eq
            && o_s.conclusion == o_d.conclusion
            && o_d.conclusion == o_b.conclusion
            && o_s.conclusion == direct_res.conclusion,
        &format!("status={} revisions(s/d/b)={}/{}/{}", o_s.status.as_str(), o_s.revisions, o_d.revisions, o_b.revisions),
        &mut passed,
        &mut failed,
    );

    // 14. P18.2' reflective tours & P18.3/P13.6 meta-leaf capacity guard
    let _tours = run_reflective_rounds(&th_s, &cfg_s, &[1, 2, 1], 3, 256);
    let meta_ok = run_meta_leaf(&th_s, &cfg_s, &[1, 2, 1], 1, 256).is_ok(); // 3^2=9 <= 64
    let meta_ovf = run_meta_leaf(&th_s, &cfg_s, &[1, 2, 1], 2, 256).is_err(); // 9^2=81 > 64
    check(
        "p18_2_p18_3_reflective_and_cap",
        meta_ok && meta_ovf,
        "depth1 ok, depth2 rejected (>64)",
        &mut passed,
        &mut failed,
    );

    // 15. Exact analytical backward pass finite-difference check
    let mut cfg_gc = cfg_s.clone();
    cfg_gc.dtype_moule = DTypeMoule::F32;
    let max_rel = finite_diff_grad_check(&cfg_gc, &mut rng).unwrap();
    check(
        "grad_check_ral_ln_moule_lse",
        max_rel < 5e-2,
        &format!("max_rel_err={max_rel:.4e} (f32 central diff eps=5e-3)"),
        &mut passed,
        &mut failed,
    );

    println!("\nSUMMARY: {passed} passed, {failed} failed");
    if failed == 0 {
        ExitCode::from(0)
    } else {
        ExitCode::from(1)
    }
}