//! Θ (taille, ordre, initialisation) et intégrité de `sharp.phis` (T02, T22).

use phisharp::config::{Arch, Config};
use phisharp::mat::Real;
use phisharp::phis::{decode, encode, load, save};
use phisharp::rng::Rng;
use phisharp::sha256::sha256;
use phisharp::tape::{Tape, Var};
use phisharp::theta::Weights;

const WIDTH: usize = std::mem::size_of::<Real>();

const SMALL: Arch = Arch {
    d: 4, d_h: 8, n_heads: 2, d_abs: 4, d_r: 4, d_v: 4, d_les: 4, d_pos: 4,
    d_rb: 2, k_f: 2, k_h: 2, n_enc: 1, n_ref: 1, m_lag: 2, b_pos: 2, s_pos: 2,
};

fn small_config() -> Config {
    Config { arch: SMALL, ..Config::REFERENCE }
}

#[test]
fn layout_matches_parameter_table() {
    let odd = Arch {
        d: 7, d_h: 12, n_heads: 3, d_abs: 5, d_r: 6, d_v: 9, d_les: 11, d_pos: 6,
        d_rb: 3, k_f: 3, k_h: 5, n_enc: 3, n_ref: 1, m_lag: 4, b_pos: 5, s_pos: 6,
    };
    for arch in [Arch::REFERENCE, SMALL, odd] {
        let total: usize = Weights::specs_of(arch).iter().map(|s| s.size()).sum();
        assert_eq!(total, arch.n_theta(), "{arch:?}");
    }
}

#[test]
fn canonical_order_and_initialization() {
    let weights = Weights::init(Arch::REFERENCE, &mut Rng::new(42));
    let t = Tape::new();
    let (th, vars) = weights.bind(&t, true);
    let all = |v: Var, x: Real| t.value(v).d.iter().all(|&y| y == x);
    assert_eq!(vars[0], th.grow.w_gr);
    assert_eq!(vars.last(), Some(&th.lesson.b2));
    assert!(all(th.grow.b_gr, 2.0) && all(th.grow.b_gc, 2.0) && all(th.grow.alpha_gc, 0.55));
    assert!(all(th.proj.b_sr, -2.0) && all(th.proj.b_st, -2.0));
    assert!(all(th.rec.b_f, 2.0) && all(th.rec.b_i, -2.0));
    assert!(all(th.hyp.gamma, 1.0) && all(th.abst.gamma, 1.0));
    for head in th.hyp.enc.iter().flat_map(|layer| &layer.heads) {
        assert!(all(head.lambda_g, 1.0) && all(head.lambda_1, 0.5));
    }
    let omega = t.value(th.proj.omega_r);
    let pi = std::f64::consts::PI as Real;
    assert!((omega.d[0] - pi / 64.0).abs() < 1e-6);
    assert!((omega.d[omega.d.len() - 1] - pi).abs() < 1e-5);
    let grads = t.backward(t.sum(th.lesson.b2));
    assert!(grads.get(th.lesson.b2).is_some() && grads.get(vars[0]).is_none());
}

#[test]
fn round_trip_reference_size() {
    let config = Config::REFERENCE;
    let weights = Weights::init(config.arch, &mut Rng::new(1));
    let data = encode(&config, &weights).unwrap();
    assert_eq!(data.len(), 192 + 378_635 * WIDTH + 32);
    let model = decode(&data).unwrap();
    assert_eq!(model.config, config);
    assert!(model.weights.tensors == weights.tensors);
    assert!(encode(&model.config, &model.weights).unwrap() == data);
}

/// Recalcule l'empreinte pour que la règle visée soit seule en cause.
fn reseal(data: &mut [u8]) {
    let end = data.len() - 32;
    let digest = sha256(&data[..end]);
    data[end..].copy_from_slice(&digest);
}

#[test]
fn corruptions_are_rejected() {
    let good = encode(&small_config(), &Weights::init(SMALL, &mut Rng::new(2))).unwrap();
    assert!(decode(&good).is_ok());
    assert!(decode(&[]).is_err());
    assert!(decode(&good[..good.len() - 1]).is_err());

    let nan = Real::NAN.to_le_bytes();
    let two = 2.0_f32.to_le_bytes();
    // (position, octets écrits, empreinte recalculée, motif attendu)
    let cases: [(usize, &[u8], bool, &str); 9] = [
        (0, b"Q", true, "magic"),
        (12, &[7], true, "dtype"),
        (28, &[9], true, "d_h"),
        (88, &two, true, "μ0"),
        (143, &[4], true, "flags"),
        (144, &[good[144] ^ 1], true, "n_theta"),
        (170, &[1], true, "réservés"),
        (192, &nan, true, "NaN"),
        (200, &[good[200] ^ 1], false, "SHA-256"),
    ];
    for (at, patch, sealed, reason) in cases {
        let mut bad = good.clone();
        bad[at..at + patch.len()].copy_from_slice(patch);
        if sealed {
            reseal(&mut bad);
        }
        let error = decode(&bad).err().unwrap_or_default();
        assert!(error.contains(reason), "octet {at} : « {error} » sans « {reason} »");
    }
}

#[test]
fn save_then_load() {
    let dir = std::env::temp_dir().join(format!("phisharp-{}", std::process::id()));
    let path = dir.join("out/sharp.phis");
    let config = small_config();
    let weights = Weights::init(SMALL, &mut Rng::new(3));
    save(&path, &config, &weights).unwrap();
    let model = load(&path);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(model.is_ok_and(|m| m.config == config && m.weights.tensors == weights.tensors));
}