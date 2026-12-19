//! Batterie unitaire et d'integration E1 (§30) couvrant Lots 1 a 6.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use phisharp::ask::{ask_bytes, AskStatus};
use phisharp::canonical::CanonicalScratch;
use phisharp::config::{
    AddressingMode, ModelConfig, ModelFlags, PhiEncoding, PhisError, Precision, ALPHABET_SIZE,
    PHIS_VERSION,
};
use phisharp::memory::{folded_coord, MatrixMemory, OnlineLeaf};
use phisharp::network::{
    build_cause_leaf, build_joint_leaf, equality_leaf, verify_pullback_matrix, PhisNetwork, Role,
};
use phisharp::phis::{OrthogonalKeys, PhisModel};
use phisharp::sha256;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64_signed(&mut self, scale: f64) -> f64 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        (u * 2.0 - 1.0) * scale
    }

    fn next_usize(&mut self, limit: usize) -> usize {
        (self.next_u64() as usize) % limit
    }
}

fn make_temp_path(tag: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("phisharp_test_{pid}_{id}_{tag}"))
}

fn resign_phis(bytes: &mut [u8]) {
    let total_len = bytes.len() as u64;
    bytes[8..16].copy_from_slice(&total_len.to_le_bytes());
    let body_end = bytes.len() - 32;
    let digest = sha256::digest(&bytes[4..body_end]);
    bytes[body_end..].copy_from_slice(&digest);
}

fn rotation_2d(angle: f64) -> Vec<f64> {
    let c = angle.cos();
    let s = angle.sin();
    vec![c, -s, s, c]
}

fn householder(u: &[f64]) -> Vec<f64> {
    let n = u.len();
    let norm2: f64 = u.iter().map(|v| v * v).sum();
    let mut m = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let id = if i == j { 1.0 } else { 0.0 };
            m[i * n + j] = id - 2.0 * u[i] * u[j] / norm2;
        }
    }
    m
}

fn build_periodic_witness_model(
    d1: usize,
    d2: usize,
    m_c: usize,
    precision: Precision,
    keys: OrthogonalKeys,
    obs_gate: bool,
) -> PhisModel {
    let config = ModelConfig {
        b: ALPHABET_SIZE,
        d1,
        d2,
        m_c,
        addressing: AddressingMode::Folded,
        precision,
        layers: 1,
        d: 4,
        d_ff: 8,
        d_phi: 2,
        heads: 2,
        n_bar: 0,
        lambda_bar: 1,
        flags: ModelFlags {
            obs_gate,
            ln_affine: false,
            beta_psi_pair: false,
            w_phi_zero: false,
            phase_nc: true,
        },
        phi: PhiEncoding::RawCoords,
    };
    let layout = config.theta_layout().unwrap();
    let mut theta = vec![0.0_f64; layout.total];
    // Tete Obs : ell_Psi[p, q] = 1.0 * R[p, q] => Psi^h = Psi^{first} (R17.5).
    theta[layout.beta_psi_0] = 1.0;
    // Moule aveugle D15.2' / P28.2(c) : mu(p) = ((p - 1) mod n_c) + 1.
    theta[layout.gamma_phase.unwrap()] = 1.0;
    PhisModel::new(config, keys, theta).unwrap()
}

fn assert_vec_close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "ecart a l'indice {i}: {x} vs {y} (tol {tol})"
        );
    }
}

#[test]
fn test_sha256_fips_vectors() {
    assert_eq!(
        sha256::to_hex(&sha256::digest(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256::to_hex(&sha256::digest(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256::to_hex(&sha256::digest(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn test_theta_counts_p15_4d_r26_2_p28_3() {
    let freqs: Vec<(f64, f64)> = (1..=8).map(|k| (k as f64 * 0.25, k as f64 * 0.5)).collect();
    let base = ModelConfig {
        b: ALPHABET_SIZE,
        d1: 16,
        d2: 16,
        m_c: 256,
        addressing: AddressingMode::Folded,
        precision: Precision::Fp32,
        layers: 6,
        d: 64,
        d_ff: 256,
        d_phi: 16,
        heads: 8,
        n_bar: 2,
        lambda_bar: 2,
        flags: ModelFlags::default(),
        phi: PhiEncoding::Fourier { freqs: freqs.clone() },
    };
    assert_eq!(base.expected_theta_len().unwrap(), 293_389);
    assert_eq!(base.theta_layout().unwrap().total, 293_389);

    let mut trans = base.clone();
    trans.flags.w_phi_zero = true;
    assert_eq!(trans.expected_theta_len().unwrap(), 290_925);
    assert_eq!(trans.theta_layout().unwrap().total, 290_925);

    let mut full_flags = base;
    full_flags.flags.ln_affine = true;
    full_flags.flags.beta_psi_pair = true;
    full_flags.flags.phase_nc = true;
    // 293_389 + (2*6*64) + 1 + 1 = 294_159
    assert_eq!(full_flags.expected_theta_len().unwrap(), 294_159);
    assert_eq!(full_flags.theta_layout().unwrap().total, 294_159);
}

#[test]
fn test_phis_roundtrip_and_strict_rejections() {
    let keys_id = OrthogonalKeys::canon_id(2, 4).unwrap();
    let m_id = build_periodic_witness_model(2, 4, 4, Precision::Fp64, keys_id, true);
    let raw_id = m_id.serialize().unwrap();
    assert_eq!(PhisModel::deserialize(&raw_id).unwrap(), m_id);

    let a = rotation_2d(0.7);
    let b = householder(&[1.0, 2.0, -1.0, 3.0]);
    let keys_exp = OrthogonalKeys::explicit(2, 4, a.clone(), b.clone()).unwrap();
    let m_exp_f64 = build_periodic_witness_model(2, 4, 4, Precision::Fp64, keys_exp.clone(), true);
    let raw_exp_f64 = m_exp_f64.serialize().unwrap();
    assert_eq!(PhisModel::deserialize(&raw_exp_f64).unwrap(), m_exp_f64);

    let m_exp_f32 = build_periodic_witness_model(2, 4, 4, Precision::Fp32, keys_exp, true);
    let raw_exp_f32 = m_exp_f32.serialize().unwrap();
    let loaded_f32 = PhisModel::deserialize(&raw_exp_f32).unwrap();
    assert_eq!(loaded_f32.config, m_exp_f32.config);
    assert_vec_close(&loaded_f32.theta, &m_exp_f32.theta, 1e-6);

    // Corruption SHA-256
    let mut bad_sha = raw_id.clone();
    bad_sha[20] ^= 0x01;
    assert_eq!(PhisModel::deserialize(&bad_sha), Err(PhisError::ChecksumMismatch));

    // Mauvais magique
    let mut bad_magic = raw_id.clone();
    bad_magic[0] = b'X';
    assert_eq!(PhisModel::deserialize(&bad_magic), Err(PhisError::BadMagic));

    // Version non supportee (re-signee)
    let mut bad_ver = raw_id.clone();
    bad_ver[4..8].copy_from_slice(&(PHIS_VERSION + 1).to_le_bytes());
    resign_phis(&mut bad_ver);
    assert_eq!(
        PhisModel::deserialize(&bad_ver),
        Err(PhisError::UnsupportedVersion(PHIS_VERSION + 1))
    );

    // Troncature
    assert!(matches!(
        PhisModel::deserialize(&raw_id[..raw_id.len() - 1]),
        Err(PhisError::ChecksumMismatch)
    ));
    assert!(matches!(
        PhisModel::deserialize(&raw_id[..10]),
        Err(PhisError::Truncated { .. })
    ));

    // Octet surnumeraire (re-signe)
    let mut trailing = raw_id[..raw_id.len() - 32].to_vec();
    trailing.push(0xAA);
    trailing.extend_from_slice(&[0u8; 32]);
    resign_phis(&mut trailing);
    assert_eq!(PhisModel::deserialize(&trailing), Err(PhisError::TrailingBytes(1)));

    // b != 256 (re-signe)
    let mut bad_b = raw_id.clone();
    bad_b[16..20].copy_from_slice(&128u32.to_le_bytes());
    resign_phis(&mut bad_b);
    assert_eq!(PhisModel::deserialize(&bad_b), Err(PhisError::InvalidAlphabet(128)));

    // Bit de drapeau reserve non nul (re-signe)
    let mut bad_flag = raw_id.clone();
    bad_flag[62] |= 0x20;
    resign_phis(&mut bad_flag);
    assert!(matches!(
        PhisModel::deserialize(&bad_flag),
        Err(PhisError::InvalidFlagBits(_))
    ));

    // theta_count incoherent (re-signe) : offset 65..73 pour RawCoords + CanonId
    let mut bad_tc = raw_id.clone();
    let cur_tc = u64::from_le_bytes(bad_tc[65..73].try_into().unwrap());
    bad_tc[65..73].copy_from_slice(&(cur_tc + 1).to_le_bytes());
    resign_phis(&mut bad_tc);
    assert!(matches!(
        PhisModel::deserialize(&bad_tc),
        Err(PhisError::ThetaLengthMismatch { .. })
    ));

    // Cle A non orthogonale (re-signee) : offset A[0] = 65..73 pour RawCoords + Explicit
    let mut bad_key = raw_exp_f64.clone();
    let perturbed = a[0] + 0.05;
    bad_key[65..73].copy_from_slice(&perturbed.to_le_bytes());
    resign_phis(&mut bad_key);
    assert!(matches!(
        PhisModel::deserialize(&bad_key),
        Err(PhisError::KeyNotOrthogonal { .. })
    ));

    // Combinaisons de drapeaux interdites
    let mut bad_cfg = m_id.config.clone();
    bad_cfg.flags.w_phi_zero = true;
    assert!(matches!(bad_cfg.validate(), Err(PhisError::InvalidConfig(_))));

    let mut bad_cfg2 = m_id.config.clone();
    bad_cfg2.addressing = AddressingMode::Coord;
    assert!(matches!(bad_cfg2.validate(), Err(PhisError::InvalidConfig(_))));
}

#[test]
fn test_matrix_memory_and_online_leaf() {
    let a = rotation_2d(0.9);
    let b = householder(&[2.0, -1.0, 1.0, 2.0]);
    let keys = OrthogonalKeys::explicit(2, 4, a, b).unwrap();
    let mut mem = MatrixMemory::new(keys, Precision::Fp64).unwrap();

    let seq = [10u8, 250, 10, 0, 7, 250, 10, 7];
    let order = [5usize, 0, 7, 2, 4, 1, 6, 3];
    for &idx in &order {
        let (mi, mj) = folded_coord(idx + 1, 2, 4).unwrap();
        mem.wr_add_one_hot(mi, mj, seq[idx]).unwrap();
    }

    let mut reads = Vec::new();
    for idx in 0..seq.len() {
        let (mi, mj) = folded_coord(idx + 1, 2, 4).unwrap();
        assert_eq!(mem.read_exact_byte(mi, mj).unwrap(), seq[idx]);
        reads.push(mem.rd(mi, mj).unwrap());
    }

    let gram = MatrixMemory::gram_from_reads(&reads);
    let r_expected = equality_leaf(&seq).unwrap();
    for i in 0..gram.len() {
        assert!((gram[i] - r_expected[i] as f64).abs() < 1e-10);
    }

    // st / er restaure l'etat exact (P12.2(f))
    let (m1, m2) = folded_coord(3, 2, 4).unwrap();
    mem.st(m1, m2, 42).unwrap();
    assert_eq!(mem.read_exact_byte(m1, m2).unwrap(), 42);
    mem.er(m1, m2).unwrap();
    let zero_rd = mem.rd(m1, m2).unwrap();
    assert!(zero_rd.iter().all(|&v| v.abs() < 1e-10));
    mem.st(m1, m2, seq[2]).unwrap();
    assert_eq!(mem.read_exact_byte(m1, m2).unwrap(), seq[2]);

    // Collision / debordement T13.1(iii) + detection P12.2(b)
    let (alias_i, alias_j) = folded_coord(9, 2, 4).unwrap();
    assert_eq!((alias_i, alias_j), folded_coord(1, 2, 4).unwrap());
    mem.wr_add_one_hot(alias_i, alias_j, 99).unwrap();
    assert!(matches!(
        mem.read_exact_byte(alias_i, alias_j),
        Err(PhisError::MemoryOverflow { .. })
    ));

    // Feuille en ligne append-only P12.3(a),(d)
    let mut leaf = OnlineLeaf::new(seq.len()).unwrap();
    for (idx, &byte) in seq.iter().enumerate() {
        leaf.write_new(idx, byte).unwrap();
    }
    assert_eq!(
        leaf.write_new(0, 1),
        Err(PhisError::AddressAlreadyOccupied(0))
    );
    let addrs: Vec<usize> = (0..seq.len()).collect();
    assert_eq!(leaf.extract_submatrix(&addrs).unwrap(), r_expected);
}

#[test]
fn test_canonical_gates_equal_matrix_gates() {
    let mut rng = Xorshift64(0x9e3779b97f4a7c15);
    let mut scratch = CanonicalScratch::new();

    for _ in 0..200 {
        let n = 1 + rng.next_usize(12);
        let n_c = 1 + rng.next_usize(8);
        let alpha = 1 + rng.next_usize(6);

        let eff: Vec<u8> = (0..n).map(|_| rng.next_usize(alpha) as u8).collect();
        let cau: Vec<u8> = (0..n_c).map(|_| (200 + rng.next_usize(alpha)) as u8).collect();
        let psi: Vec<usize> = (0..n).map(|_| rng.next_usize(n)).collect();
        let mu: Vec<usize> = (0..n).map(|_| rng.next_usize(n_c)).collect();

        let r_e = equality_leaf(&eff).unwrap();
        let r_c = equality_leaf(&cau).unwrap();

        let obs_fast = scratch.verify_obs_canonical_on(&eff, &psi).unwrap();
        let obs_mat = verify_pullback_matrix(&psi, &r_e, n, &r_e, n).unwrap();
        assert_eq!(obs_fast, obs_mat);

        let mold_fast = scratch.verify_mold_canonical_on(&eff, &cau, &mu).unwrap();
        let mold_mat = verify_pullback_matrix(&mu, &r_c, n_c, &r_e, n).unwrap();
        assert_eq!(mold_fast, mold_mat);
    }
}

#[test]
fn test_network_invariances_p15_4_and_p28_3() {
    let mut rng = Xorshift64(0xdeadbeefcafebabe);
    let freqs = vec![(0.31, -0.17), (0.73, 0.41)];

    let cfg = ModelConfig {
        b: ALPHABET_SIZE,
        d1: 8,
        d2: 4,
        m_c: 8,
        addressing: AddressingMode::Coord,
        precision: Precision::Fp64,
        layers: 2,
        d: 6,
        d_ff: 12,
        d_phi: 4,
        heads: 2,
        n_bar: 1,
        lambda_bar: 2,
        flags: ModelFlags {
            obs_gate: true,
            ln_affine: true,
            beta_psi_pair: true,
            w_phi_zero: false,
            phase_nc: false,
        },
        phi: PhiEncoding::Fourier { freqs: freqs.clone() },
    };
    let len = cfg.expected_theta_len().unwrap();
    let theta: Vec<f64> = (0..len).map(|_| rng.next_f64_signed(0.5)).collect();
    let model = PhisModel::new(cfg, OrthogonalKeys::canon_id(8, 4).unwrap(), theta).unwrap();
    let net = PhisNetwork::new(&model).unwrap();

    let eff = [5u8, 9, 5, 12, 9, 20];
    let r = equality_leaf(&eff).unwrap();
    let coords = vec![(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2)];
    let mask = vec![true; 6];
    let h_base = net.trunk_forward(&r, &coords, &mask, Role::Eff).unwrap();

    // P15.4(a) : invariance sous permutation des lettres
    let eff_perm = [200u8, 3, 200, 77, 3, 255];
    let r_perm_bytes = equality_leaf(&eff_perm).unwrap();
    assert_eq!(r, r_perm_bytes);
    let h_bytes = net
        .trunk_forward(&r_perm_bytes, &coords, &mask, Role::Eff)
        .unwrap();
    assert_vec_close(&h_base, &h_bytes, 1e-13);

    // P15.4(b) : equivariance sous permutation des jetons
    let perm = [3usize, 0, 5, 1, 4, 2];
    let mut r_p = vec![0u8; 36];
    let mut c_p = Vec::with_capacity(6);
    for i in 0..6 {
        c_p.push(coords[perm[i]]);
        for j in 0..6 {
            r_p[i * 6 + j] = r[perm[i] * 6 + perm[j]];
        }
    }
    let h_p = net.trunk_forward(&r_p, &c_p, &mask, Role::Eff).unwrap();
    for i in 0..6 {
        let orig = &h_base[perm[i] * 6..(perm[i] + 1) * 6];
        let permuted = &h_p[i * 6..(i + 1) * 6];
        assert_vec_close(orig, permuted, 1e-11);
    }

    // P15.4(c) : ajout de 2 jetons vides masques
    let mut r_pad = vec![0u8; 64];
    for i in 0..6 {
        for j in 0..6 {
            r_pad[i * 8 + j] = r[i * 6 + j];
        }
    }
    let mut c_pad = coords.clone();
    c_pad.push((4, 1));
    c_pad.push((4, 2));
    let mask_pad = vec![true, true, true, true, true, true, false, false];
    let h_pad = net
        .trunk_forward(&r_pad, &c_pad, &mask_pad, Role::Eff)
        .unwrap();
    assert_vec_close(&h_base, &h_pad[..36], 1e-12);
    assert_vec_close(&h_pad[36..], &vec![0.0; 12], 0.0);

    // P28.3 : invariance exacte par translation spatiale avec w_phi_zero = true
    let mut cfg_t = model.config.clone();
    cfg_t.flags.w_phi_zero = true;
    let len_t = cfg_t.expected_theta_len().unwrap();
    let theta_t: Vec<f64> = (0..len_t).map(|_| rng.next_f64_signed(0.5)).collect();
    let model_t =
        PhisModel::new(cfg_t, OrthogonalKeys::canon_id(8, 4).unwrap(), theta_t).unwrap();
    let net_t = PhisNetwork::new(&model_t).unwrap();

    let h_t1 = net_t.trunk_forward(&r, &coords, &mask, Role::Eff).unwrap();
    let coords_shift: Vec<(usize, usize)> = coords.iter().map(|&(i, j)| (i + 7, j + 13)).collect();
    let h_t2 = net_t
        .trunk_forward(&r, &coords_shift, &mask, Role::Eff)
        .unwrap();
    assert_vec_close(&h_t1, &h_t2, 1e-11);
}

#[test]
fn test_r26_1_latent_replacement_obs_gate() {
    let make_model = |obs_gate: bool| {
        let cfg = ModelConfig {
            b: ALPHABET_SIZE,
            d1: 4,
            d2: 1,
            m_c: 2,
            addressing: AddressingMode::Folded,
            precision: Precision::Fp64,
            layers: 1,
            d: 2,
            d_ff: 2,
            d_phi: 2,
            heads: 1,
            n_bar: 1,
            lambda_bar: 1,
            flags: ModelFlags {
                obs_gate,
                ln_affine: false,
                beta_psi_pair: false,
                w_phi_zero: false,
                phase_nc: true,
            },
            phi: PhiEncoding::RawCoords,
        };
        let layout = cfg.theta_layout().unwrap();
        let mut theta = vec![0.0_f64; layout.total];
        // H^0 = [1, 0] partout => h_bar = [1, 0].
        theta[layout.rho_eff.offset] = 1.0;
        // Psi = [0, 0, 0, 0] (tous logits nuls -> tie-break indice 0).
        // w_n row 0 = [-1, 1] => n_lat = 1, lambda_bar = 1 => z_ids = [0].
        theta[layout.w_n.offset] = -1.0;
        theta[layout.w_n.offset + 1] = 1.0;
        // Moule modulo n_c (= 2) : mu = [0, 1, 0, 1].
        theta[layout.gamma_phase.unwrap()] = 1.0;
        PhisModel::new(cfg, OrthogonalKeys::canon_id(4, 1).unwrap(), theta).unwrap()
    };

    let eff = [0u8, 1, 0, 1];
    let r = equality_leaf(&eff).unwrap();
    let coords = vec![(1, 1), (2, 1), (3, 1), (4, 1)];

    let net_obs = PhisNetwork::new(&make_model(true)).unwrap();
    let res_obs = net_obs.forward_all_heads(&r, Some(&eff), &coords).unwrap();
    assert_eq!(res_obs.selected_head, None);
    assert!(!res_obs.heads[0].obs_valid);
    assert!(!res_obs.heads[0].accepted);

    let net_no_obs = PhisNetwork::new(&make_model(false)).unwrap();
    let res_no_obs = net_no_obs.forward_all_heads(&r, Some(&eff), &coords).unwrap();
    assert_eq!(res_no_obs.selected_head, Some(1));
    assert!(!res_no_obs.heads[0].obs_valid);
    assert!(res_no_obs.heads[0].mold_valid);
    assert!(res_no_obs.heads[0].accepted);
    assert_eq!(res_no_obs.heads[0].cause_bytes, Some(vec![0, 2]));
    assert_eq!(res_no_obs.heads[0].mu, vec![0, 1, 0, 1]);
}

#[test]
fn test_p17_2_p28_2c_and_t17_4c_joint_leaf() {
    let model = build_periodic_witness_model(
        4,
        4,
        8,
        Precision::Fp64,
        OrthogonalKeys::canon_id(4, 4).unwrap(),
        true,
    );
    let net = PhisNetwork::new(&model).unwrap();
    let target_coords: Vec<(usize, usize)> = (1..=30).map(|p| (p, 1)).collect();

    for n_c in 1..=7 {
        let c: Vec<u8> = (0..n_c).map(|i| (i % 3) as u8).collect();
        let r_c = equality_leaf(&c).unwrap();
        let mu_c = net.eval_blind_mold(&r_c, n_c, &target_coords).unwrap();

        for (p_idx, &q) in mu_c.iter().enumerate() {
            assert_eq!(q, p_idx % n_c);
        }

        // Equivariance cyclique P28.2(c) : T_r(mu_{c o T_r}(p)) == mu_c(p + r)
        for r in 0..n_c {
            let c_shift: Vec<u8> = (0..n_c).map(|q| c[(q + r) % n_c]).collect();
            let r_shift = equality_leaf(&c_shift).unwrap();
            let mu_shift = net.eval_blind_mold(&r_shift, n_c, &target_coords).unwrap();
            for p_idx in 0..20 {
                assert_eq!((mu_shift[p_idx] + r) % n_c, mu_c[p_idx + r]);
            }
        }
    }

    // T17.4(c) : feuille jointe = R(E || c)
    let eff = [10u8, 20, 10, 30];
    let r_e = equality_leaf(&eff).unwrap();
    let q_idx = [0usize, 3];
    let z_ids = [1usize, 0, 1];
    let r_j = build_joint_leaf(&r_e, eff.len(), &q_idx, &z_ids).unwrap();
    let joint_bytes = [10u8, 20, 10, 30, 10, 30, 200, 201, 200];
    assert_eq!(r_j, equality_leaf(&joint_bytes).unwrap());

    // Cause leaf bloc
    let r_cause = build_cause_leaf(&r_e, eff.len(), &q_idx, &z_ids).unwrap();
    let cause_bytes = [10u8, 30, 200, 201, 200];
    assert_eq!(r_cause, equality_leaf(&cause_bytes).unwrap());
}

#[test]
fn test_ask_end_to_end_equivariance_and_cli() {
    let a = rotation_2d(0.7);
    let b = householder(&[1.0, 2.0, -1.0, 3.0]);
    let keys = OrthogonalKeys::explicit(2, 4, a, b).unwrap();
    let model = build_periodic_witness_model(2, 4, 4, Precision::Fp64, keys, true);

    // ETABLIE (n = 8 == kappa_L)
    let out_ok = ask_bytes(&model, b"ABABABAB").unwrap();
    assert_eq!(out_ok.status, AskStatus::Etablie);
    assert!(!out_ok.truncated);
    let w = out_ok.witness.as_ref().unwrap();
    assert_eq!(w.head, 1);
    assert_eq!(w.q_size, 2);
    assert_eq!(w.n_lat, 0);
    assert_eq!(w.n_c, 2);
    assert_eq!(w.cause_bytes, b"AB");
    assert_eq!(w.mu_one_based, vec![1, 2, 1, 2, 1, 2, 1, 2]);
    assert_eq!(w.obs_psi_one_based, Some(vec![1, 2, 1, 2, 1, 2, 1, 2]));
    assert_eq!(w.lambda_map, vec![(b'A', b'A'), (b'B', b'B')]);

    // CONJECTURE (n = 9 > kappa_L = 8)
    let out_conj = ask_bytes(&model, b"ABABABABA").unwrap();
    assert_eq!(out_conj.status, AskStatus::Conjecture);
    assert_eq!(out_conj.shape_real, (9, 1));
    assert_eq!(out_conj.shape_perceived, (8, 1));
    assert!(out_conj.truncated);

    // BOT (court-circuit k = 5 > m_c = 4)
    let out_bot_k = ask_bytes(&model, b"ABCDE").unwrap();
    assert_eq!(out_bot_k.status, AskStatus::Bot);
    assert!(out_bot_k.witness.is_none());

    // BOT (non periodique)
    let out_bot_np = ask_bytes(&model, b"AABA").unwrap();
    assert_eq!(out_bot_np.status, AskStatus::Bot);

    // Cas limite n = 1
    let out_one = ask_bytes(&model, b"X").unwrap();
    assert_eq!(out_one.status, AskStatus::Etablie);
    assert_eq!(out_one.witness.as_ref().unwrap().cause_bytes, b"X");
    assert_eq!(out_one.witness.as_ref().unwrap().mu_one_based, vec![1]);

    // Cas hors domaine n = 0
    assert_eq!(ask_bytes(&model, b""), Err(PhisError::EmptyPerception));

    // Equivariance T17.4(b) sur 100 bijections pi in S(256)
    let base_seq = b"ABCABCAB";
    let base_out = ask_bytes(&model, base_seq).unwrap();
    assert_eq!(base_out.status, AskStatus::Etablie);
    let base_w = base_out.witness.as_ref().unwrap();
    let mut rng = Xorshift64(0x123456789abcdef0);
    for _ in 0..100 {
        let mut pi: Vec<u8> = (0..=255u8).collect();
        for i in (1..256).rev() {
            let j = rng.next_usize(i + 1);
            pi.swap(i, j);
        }
        let mapped: Vec<u8> = base_seq.iter().map(|&x| pi[x as usize]).collect();
        let out_pi = ask_bytes(&model, &mapped).unwrap();
        assert_eq!(out_pi.status, base_out.status);
        let w_pi = out_pi.witness.as_ref().unwrap();
        assert_eq!(w_pi.head, base_w.head);
        assert_eq!(w_pi.q_size, base_w.q_size);
        assert_eq!(w_pi.n_lat, base_w.n_lat);
        assert_eq!(w_pi.n_c, base_w.n_c);
        assert_eq!(w_pi.mu_one_based, base_w.mu_one_based);
        assert_eq!(w_pi.obs_psi_one_based, base_w.obs_psi_one_based);
        let expected_cause: Vec<u8> = base_w.cause_bytes.iter().map(|&x| pi[x as usize]).collect();
        assert_eq!(w_pi.cause_bytes, expected_cause);
    }

    // Verification CLI complete via binaire `ask`
    let bin = env!("CARGO_BIN_EXE_ask");
    let model_path = make_temp_path("sharp.phis");
    let bad_model_path = make_temp_path("corrupt.phis");
    let eff_ok = make_temp_path("ok.eff");
    let eff_conj = make_temp_path("conj.eff");
    let eff_bot = make_temp_path("bot.eff");
    let eff_empty = make_temp_path("empty.eff");

    model.save_to_path(&model_path).unwrap();
    let mut bad_bytes = model.serialize().unwrap();
    bad_bytes[25] ^= 0x80;
    fs::write(&bad_model_path, bad_bytes).unwrap();
    fs::write(&eff_ok, b"ABABABAB").unwrap();
    fs::write(&eff_conj, b"ABABABABA").unwrap();
    fs::write(&eff_bot, b"ABCDE").unwrap();
    fs::write(&eff_empty, b"").unwrap();

    let r1 = Command::new(bin)
        .args(["--model", model_path.to_str().unwrap(), "--file", eff_ok.to_str().unwrap()])
        .output()
        .unwrap();
    let r2 = Command::new(bin)
        .args(["--model", model_path.to_str().unwrap(), "--file", eff_ok.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(r1.status.code(), Some(0));
    assert_eq!(r1.stdout, r2.stdout);
    let stdout_s = String::from_utf8(r1.stdout).unwrap();
    assert!(stdout_s.contains("status=ETABLIE\n"));
    assert!(stdout_s.contains("cause_hex=4142\n"));
    assert!(stdout_s.contains("mu_1based=1,2,1,2,1,2,1,2\n"));
    assert!(stdout_s.contains("obs_psi_1based=1,2,1,2,1,2,1,2\n"));
    assert!(stdout_s.contains("lambda_map=41:41,42:42\n"));

    let rc = Command::new(bin)
        .args(["--model", model_path.to_str().unwrap(), "--file", eff_conj.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(rc.status.code(), Some(10));

    let rb = Command::new(bin)
        .args(["--model", model_path.to_str().unwrap(), "--file", eff_bot.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(rb.status.code(), Some(11));

    let re = Command::new(bin)
        .args(["--model", model_path.to_str().unwrap(), "--file", eff_empty.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(re.status.code(), Some(2));

    let rbad = Command::new(bin)
        .args([
            "--model",
            bad_model_path.to_str().unwrap(),
            "--file",
            eff_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(rbad.status.code(), Some(1));

    let _ = fs::remove_file(model_path);
    let _ = fs::remove_file(bad_model_path);
    let _ = fs::remove_file(eff_ok);
    let _ = fs::remove_file(eff_conj);
    let _ = fs::remove_file(eff_bot);
    let _ = fs::remove_file(eff_empty);
}