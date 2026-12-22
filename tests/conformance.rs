#![forbid(unsafe_code)]
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;

use phisharp::abstraction;
use phisharp::config::{A, Arch, Config, Hyper, RamLayout};
use phisharp::engine::{self, Agent, Status};
use phisharp::generator::{self, Curriculum, Family};
use phisharp::growth;
use phisharp::hypothesis;
use phisharp::loss::{self, TrainConfig};
use phisharp::mat::{Mat, Real};
use phisharp::memory::{self, Memory, Mold};
use phisharp::optim::{self, AdamW};
use phisharp::phis::{self, Model};
use phisharp::projection::{self, Mode};
use phisharp::ram::Ram;
use phisharp::reconstruction::{self, MoldVars};
use phisharp::reflection;
use phisharp::rng::Rng;
use phisharp::schedule;
use phisharp::sha256::sha256;
use phisharp::tape::{Stick, Tape, Var, sigmoid};
use phisharp::theta::{Channel, RecP, Weights};
use phisharp::trainer;
use phisharp::verification::{self, Target};

fn compact_arch() -> Arch {
    Arch {
        d: 8, d_h: 16, n_heads: 2, d_abs: 8, d_r: 4, d_v: 8, d_les: 8, d_pos: 4,
        d_rb: 4, k_f: 2, k_h: 2, n_enc: 1, n_ref: 1, m_lag: 4, b_pos: 4, s_pos: 4,
    }
}

fn compact_cfg() -> Config {
    let mut hp = Hyper::REFERENCE;
    TrainConfig::REFERENCE.apply_to(&mut hp);
    Config { arch: compact_arch(), hp, ram: RamLayout::REFERENCE }
}

fn temp_file(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("phisharp_{}_{}", std::process::id(), name));
    p
}

fn apply_perm(seq: &[u8], pi: &[usize]) -> Vec<u8> {
    seq.iter().map(|&b| pi[usize::from(b)] as u8).collect()
}

fn make_periodic_rec(d: usize, k_f: usize) -> RecP<Rc<Mat>> {
    let sat: Real = 40.0;
    let channels = (0..=k_f)
        .map(|m| Channel {
            w_ctx: Rc::new(Mat::zeros(d, d)),
            w_gamma: Rc::new(Mat::zeros(d, d)),
            b_gamma: Rc::new(Mat::filled(1, d, if m == 1 { sat } else { -sat })),
        })
        .collect();
    let mut w_q = Mat::zeros(d, 1);
    *w_q.at_mut(0, 0) = 1.0;
    RecP {
        channels,
        b_ctx: Rc::new(Mat::zeros(1, d)),
        w_z: Rc::new(Mat::zeros(d, d)),
        b_z: Rc::new(Mat::zeros(1, d)),
        w_f: Rc::new(Mat::zeros(d, d)),
        b_f: Rc::new(Mat::filled(1, d, sat)),
        w_i: Rc::new(Mat::zeros(d, d)),
        b_i: Rc::new(Mat::filled(1, d, -sat)),
        w_u: Rc::new(Mat::zeros(d, d)),
        b_u: Rc::new(Mat::zeros(1, d)),
        w_q: Rc::new(w_q),
    }
}

fn make_periodic_mold(period: usize, h_len: usize, d: usize, k_f: usize) -> Mold {
    let mut p_cyc = Mat::zeros(period, period);
    for i in 0..period {
        *p_cyc.at_mut((i + 1) % period, i) = 1.0;
    }
    let mut f = vec![Mat::zeros(period, period); k_f];
    f[0] = p_cyc;
    let q = Mat::from_fn(period, period, |i, j| if i == j { 1.0 } else { 0.0 });
    let mut s0 = Mat::zeros(period, d);
    *s0.at_mut(0, 0) = 1.0;
    Mold { f, q, s0, h_len }
}

fn make_counter_rec(d: usize, k_f: usize) -> RecP<Rc<Mat>> {
    // Slots: 0 holds k (ch 0), 1 holds j (ch 5), 2 holds phase p ∈ {-1, +1} (ch 1).
    // Channels 2, 3, 4 hold persistent one-hot slot role tags.
    let sat: Real = 40.0;
    let m_sw: Real = 40.0;
    let atanh_half: Real = 0.5_f64.atanh() as Real;

    let mut w_ctx_0 = Mat::zeros(d, d);
    *w_ctx_0.at_mut(2, 2) = 2.0;
    *w_ctx_0.at_mut(3, 3) = 2.0;
    *w_ctx_0.at_mut(4, 4) = 2.0;

    let mut w_ctx_1 = Mat::zeros(d, d);
    // F^(1) exposes -0.5*k on ch 0 and +0.5*j on ch 5.
    *w_ctx_1.at_mut(0, 0) = 1.0;
    *w_ctx_1.at_mut(5, 0) = 1.0;

    let mut w_ctx_2 = Mat::zeros(d, d);
    *w_ctx_2.at_mut(1, 1) = 1.0;

    let mut b_ctx = Mat::zeros(1, d);
    b_ctx.d[0] = 0.375; // +0.75 * c0 with c0 = 0.5
    b_ctx.d[2] = -1.0;
    b_ctx.d[3] = -1.0;
    b_ctx.d[4] = -1.0;

    let mut w_z = Mat::zeros(d, d);
    for ch in 0..5 {
        *w_z.at_mut(ch, ch) = m_sw;
    }

    let mut w_f = Mat::zeros(d, d);
    let mut b_f = Mat::filled(1, d, sat);
    b_f.d[1] = -sat;
    *w_f.at_mut(0, 5) = -sat;
    *w_f.at_mut(1, 5) = -sat;
    *w_f.at_mut(3, 5) = -sat;
    b_f.d[5] = 2.0 * sat;

    let mut w_i = Mat::zeros(d, d);
    let mut b_i = Mat::filled(1, d, -sat);
    b_i.d[1] = sat;
    // ch 0 (k): i = 1 iff last_b=+1, p=+1, t0=+1
    *w_i.at_mut(0, 0) = sat;
    *w_i.at_mut(1, 0) = sat;
    *w_i.at_mut(2, 0) = sat;
    b_i.d[0] = -2.0 * sat;
    // ch 5 (j): i = 1 iff last_b=-1, p=+1, t1=+1
    *w_i.at_mut(0, 5) = -sat;
    *w_i.at_mut(1, 5) = sat;
    *w_i.at_mut(3, 5) = sat;
    b_i.d[5] = -2.0 * sat;

    let mut w_u = Mat::zeros(d, d);
    let mut b_u = Mat::zeros(1, d);
    b_u.d[0] = atanh_half;
    b_u.d[5] = atanh_half;
    // ch 1 (phase): -1 when (last_b=+1, p=+1), +1 otherwise
    *w_u.at_mut(0, 1) = -sat * 0.5;
    *w_u.at_mut(1, 1) = -sat * 0.5;
    b_u.d[1] = sat * 0.5;

    let mut w_q = Mat::zeros(d, 1);
    *w_q.at_mut(1, 0) = 1.0;

    let channels = (0..=k_f)
        .map(|m| Channel {
            w_ctx: Rc::new(match m {
                0 => w_ctx_0.clone(),
                1 => w_ctx_1.clone(),
                2 => w_ctx_2.clone(),
                _ => Mat::zeros(d, d),
            }),
            w_gamma: Rc::new(Mat::zeros(d, d)),
            b_gamma: Rc::new(Mat::filled(1, d, if m == 0 { sat } else { -sat })),
        })
        .collect();

    RecP {
        channels,
        b_ctx: Rc::new(b_ctx),
        w_z: Rc::new(w_z),
        b_z: Rc::new(Mat::zeros(1, d)),
        w_f: Rc::new(w_f),
        b_f: Rc::new(b_f),
        w_i: Rc::new(w_i),
        b_i: Rc::new(b_i),
        w_u: Rc::new(w_u),
        b_u: Rc::new(b_u),
        w_q: Rc::new(w_q),
    }
}

fn make_counter_mold(h_len: usize, d: usize, k_f: usize) -> Mold {
    let mut f = vec![Mat::zeros(3, 3); k_f];
    f[0] = Mat::from_fn(3, 3, |_, j| match j { 0 => -0.5, 1 => 0.5, _ => 0.0 });
    f[1] = Mat::from_fn(3, 3, |_, j| if j == 2 { 1.0 } else { 0.0 });
    let mut q = Mat::zeros(3, 2);
    *q.at_mut(2, 0) = -1.0;
    *q.at_mut(2, 1) = 1.0;
    let mut s0 = Mat::zeros(3, d);
    *s0.at_mut(0, 0) = 0.5;
    *s0.at_mut(0, 2) = 1.0;
    *s0.at_mut(1, 3) = 1.0;
    *s0.at_mut(2, 1) = -1.0;
    *s0.at_mut(2, 4) = 1.0;
    Mold { f, q, s0, h_len }
}

fn thm32_bound(l: usize, e_maj: f64, mu0: f64, k_h: usize, alpha_bound: f64) -> f64 {
    let eta = (1.0 - mu0) / (1.0 + mu0);
    let s = memory::probe_len(l);
    let g_max = growth::max_iterations(s) as f64;
    (alpha_bound * g_max * k_h as f64 + 1.0) * (-(l as f64) * 0.5 * eta * eta * e_maj * e_maj).exp()
        + (1.0 - e_maj).powi((l.saturating_sub(1)) as i32)
}

#[test]
fn t01_connectionist_audit() {
    let modules = [
        "src/abstraction.rs",
        "src/growth.rs",
        "src/hypothesis.rs",
        "src/projection.rs",
        "src/reconstruction.rs",
        "src/reflection.rs",
        "src/verification.rs",
    ];
    let forbidden = ["regex", "HashMap", "BTreeMap", "parse", "0x", "b'a'", "b'b'"];
    for file in modules {
        let src = fs::read_to_string(file).expect("lecture module");
        for pat in forbidden {
            assert!(!src.contains(pat), "{file} contient le motif interdit {pat}");
        }
    }
}

#[test]
fn t02_constant_theta_size() {
    let mut rng = Rng::new(1);
    let ref_w = Weights::init(Arch::REFERENCE, &mut rng);
    assert_eq!(ref_w.count(), Arch::REFERENCE.n_theta());
    assert_eq!(ref_w.count(), 376_331 + Arch::REFERENCE.d_mu() * Arch::REFERENCE.d_v);

    let cfg = compact_cfg();
    let w = Weights::init(cfg.arch, &mut rng);
    let expected = w.count();
    for (len, lim) in [(10usize, 1 << 20), (64, 64 << 20), (200, 128 << 20)] {
        let mut agent = Agent::new(cfg, lim);
        let data = vec![b'a'; len];
        agent.step(&w, &data, true);
        assert_eq!(w.count(), expected);
        assert_eq!(agent.config.arch.n_theta(), expected);
    }
}

#[test]
fn t03_sa_equivariance() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(7);
    let weights = Weights::init(cfg.arch, &mut rng);
    let model = Model {
        config: cfg,
        weights: Weights { arch: weights.arch, specs: weights.specs.clone(), tensors: weights.tensors.clone() },
    };
    let cases = [
        vec![1, 2, 1, 2, 1, 2, 1, 2],
        generator::noise_iid(20, 6, 0.0, &mut rng),
        vec![5, 5, 6, 7, 6, 7, 5, 5, 6, 7],
    ];
    for case in &cases {
        let c0 = engine::ask_bytes(&model, case, 64 << 20);
        for _ in 0..35 {
            let pi = rng.permutation(A);
            let perm_case = apply_perm(case, &pi);
            let c1 = engine::ask_bytes(&model, &perm_case, 64 << 20);
            assert_eq!(c1.bytes, apply_perm(&c0.bytes, &pi));
            assert_eq!(c1.mold, c0.mold);
        }
    }
}

#[test]
fn t04_empty_initial_and_passive_phase() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(2);
    let w = Weights::init(cfg.arch, &mut rng);
    let agent = Agent::new(cfg, 64 << 20);
    assert_eq!(agent.memory.kappa(), (0, 0, 0));

    let mut a1 = Agent::new(cfg, 64 << 20);
    let r1 = a1.step(&w, &[42], false);
    assert_eq!(r1.status, Status::Idle);
    assert!(!r1.active);

    for len in 0..=2 {
        let mut a = Agent::new(cfg, 64 << 20);
        let data = vec![7u8; len];
        let r = a.step(&w, &data, true);
        assert_eq!(r.status, Status::Concl);
        assert!(a.conclusion.bytes.is_empty());
    }
}

#[test]
fn t05_obs_memory_identities() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(3);
    let ram = Ram { limit: 64 << 20, layout: cfg.ram, arch: cfg.arch };
    for _ in 0..10 {
        let seq: Vec<u8> = (0..120).map(|_| rng.below(A) as u8).collect();
        let mut obs = Memory::new(cfg.arch).obs;
        obs.absorb(&seq, &ram, 0);
        let v = obs.view();
        let b = v.b();
        let u = v.u();
        let c = v.c_sym();
        let bb = b.matmul_t(&b);
        for i in 0..c {
            for j in 0..c {
                assert_eq!(bb.at(i, j), if i == j { 1.0 } else { 0.0 });
            }
        }
        let bt_b = b.t_matmul(&b);
        for x in 0..A {
            let present = seq.contains(&(x as u8));
            for y in 0..A {
                let want = if x == y && present { 1.0 } else { 0.0 };
                assert_eq!(bt_b.at(x, y), want);
            }
        }
        let ub = u.matmul(&b);
        for (i, &byte) in seq.iter().enumerate() {
            for a in 0..A {
                assert_eq!(ub.at(i, a), if a == usize::from(byte) { 1.0 } else { 0.0 });
            }
        }
        let uu = u.matmul_t(&u);
        for i in 0..seq.len() {
            for j in 0..seq.len() {
                assert_eq!(uu.at(i, j), if seq[i] == seq[j] { 1.0 } else { 0.0 });
            }
        }
        let pi = rng.permutation(A);
        let mut obs2 = Memory::new(cfg.arch).obs;
        obs2.absorb(&apply_perm(&seq, &pi), &ram, 0);
        assert_eq!(obs2.view().u(), u);
    }
}

#[test]
fn t06_ram_bound_and_saturation() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(4);
    let w = Weights::init(cfg.arch, &mut rng);
    let data = vec![b'x'; 200];

    // 1. Saturation ObsMem (compact : obs(r, c) = r + c + 40 ; snap(0, 0) = 149).
    let tight_obs = 200u64;
    let mut agent_obs = Agent::new(cfg, tight_obs);
    let rep_obs = agent_obs.step(&w, &data, true);
    assert!(rep_obs.saturated);
    assert!(!rep_obs.active);
    assert!(agent_obs.conclusion.bytes.is_empty());
    assert!(rep_obs.peak_bytes <= tight_obs);
    assert!(agent_obs.ram.obs(agent_obs.memory.obs.rows(), agent_obs.memory.obs.c_sym()) <= tight_obs);

    // 2. Garde RAM de calcul (ObsMem tient, Target / abd_loop dépassent).
    let tight_work = 1024u64;
    let mut agent_work = Agent::new(cfg, tight_work);
    let rep_work = agent_work.step(&w, &data, true);
    assert!(!rep_work.active);
    assert!(agent_work.conclusion.bytes.is_empty());
    assert!(rep_work.peak_bytes <= tight_work);
    assert!(rep_work.iters <= growth::max_iterations(memory::probe_len(data.len())));
}

#[test]
fn t07_uniqueness_freeze_and_status() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(5);
    let w = Weights::init(cfg.arch, &mut rng);
    let data = vec![b'a'; 32];
    let mut agent = Agent::new(cfg, 64 << 20);
    let r1 = agent.step(&w, &data[..8], false);
    assert_eq!(r1.status, Status::Conj);
    let prev_bytes = agent.conclusion.bytes.clone();
    let prev_f = agent.conclusion.mold.f.clone();
    let prev_q = agent.conclusion.mold.q.clone();
    let prev_s0 = agent.conclusion.mold.s0.clone();
    let r2 = agent.step(&w, &data[8..16], false);
    assert_eq!(r2.status, Status::Conj);
    if r2.survived {
        assert_eq!(agent.conclusion.bytes, prev_bytes);
        assert_eq!(agent.conclusion.mold.f, prev_f);
        assert_eq!(agent.conclusion.mold.q, prev_q);
        assert_eq!(agent.conclusion.mold.s0, prev_s0);
    }
    let r3 = agent.step(&w, &data[16..], true);
    assert_eq!(r3.status, Status::Concl);
}

#[test]
fn t08_strict_alphabet() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(6);
    let w = Weights::init(cfg.arch, &mut rng);
    let model = Model {
        config: cfg,
        weights: Weights { arch: w.arch, specs: w.specs.clone(), tensors: w.tensors.clone() },
    };
    let mut samples = vec![vec![0x00, 0x7F, 0x80, 0xFF, 0x00, 0x7F, 0x80, 0xFF, 0x00, 0x7F, 0x80, 0xFF]];
    samples.push((0..=255u8).collect());
    for s in samples {
        let c = engine::ask_bytes(&model, &s, 64 << 20);
        for &b in &c.bytes {
            assert!(s.contains(&b));
        }
    }
}

#[test]
fn t09_non_bypass_eval_and_isolation() {
    let cfg = compact_cfg();
    let d = cfg.arch.d;
    let k_f = cfg.arch.k_f;
    let mut rng = Rng::new(9);
    let mut w = Weights::init(cfg.arch, &mut rng);
    let rec = make_periodic_rec(d, k_f);
    let mut idx = 0usize;
    let _ = phisharp::theta::Theta::build(cfg.arch, &mut |_| {
        let i = idx;
        idx += 1;
        i
    });
    // Verify eval only outputs bytes present in C using standalone reconstruction::evaluate.
    let mold = make_periodic_mold(3, 15, d, k_f);
    let c = vec![10u8, 20u8, 30u8];
    let out = reconstruction::evaluate(&rec, &c, &mold);
    assert_eq!(out.len(), 15);
    assert!(out.iter().all(|b| c.contains(b)));
    let _ = &mut w;
    // Check empty conclusion yields empty output.
    assert!(engine::eval(&w, &[], &Mold::empty(k_f, d, 10)).is_empty());
}

#[test]
fn t10_nt1_and_causal_counterfactual() {
    let cfg = compact_cfg();
    let d = cfg.arch.d;
    let k_f = cfg.arch.k_f;
    let rec = make_periodic_rec(d, k_f);
    let mold = make_periodic_mold(4, 20, d, k_f);
    let c = vec![b'a', b'b', b'c', b'd'];
    let base = reconstruction::evaluate(&rec, &c, &mold);
    let mut sum_ham = 0.0;
    for j in 0..c.len() {
        let mut alt = c.clone();
        alt[j] = alt[j].wrapping_add(1);
        let cf = reconstruction::evaluate(&rec, &alt, &mold);
        let diff = base.iter().zip(&cf).filter(|(x, y)| x != y).count();
        let ham = diff as f64 / base.len() as f64;
        assert!(ham >= 1.0 / base.len() as f64);
        sum_ham += ham;
    }
    let mean_ham = sum_ham / c.len() as f64;
    assert!((mean_ham - 1.0 / c.len() as f64).abs() < 1e-9);
    assert!(c.len() < base.len());
}

#[test]
fn t11_noise_rejection_theory_and_empirical() {
    // Part A: Theorem 3.2(1) theoretical bounds where bound < 0.01.
    assert!(thm32_bound(400, 255.0 / 256.0, 0.5, 4, 1.0) < 0.01);
    assert!(thm32_bound(1000, 0.5, 0.5, 4, 1.0) < 0.01);
    assert!(thm32_bound(2700, 0.25, 0.5, 4, 1.0) < 0.01);
    assert!(thm32_bound(17200, 0.1, 0.5, 4, 1.0) < 0.01);

    // Part B: empirical rejection across IID uniform, biased, and Markov noise (untrained weights).
    let cfg = compact_cfg();
    let mut rng = Rng::new(11);
    let w = Weights::init(cfg.arch, &mut rng);
    let model = Model {
        config: cfg,
        weights: Weights { arch: w.arch, specs: w.specs.clone(), tensors: w.tensors.clone() },
    };
    let mut emitted = 0usize;
    let total = 40usize;
    for i in 0..total {
        let data = match i % 4 {
            0 => generator::noise_iid(32, 256, 0.0, &mut rng),
            1 => generator::noise_iid(32, 2, 0.5, &mut rng),
            2 => generator::noise_iid(48, 4, 0.75, &mut rng),
            _ => generator::noise_markov(36, 6, &mut rng),
        };
        let c = engine::ask_bytes(&model, &data, 64 << 20);
        if c.active() {
            emitted += 1;
        }
    }
    assert_eq!(emitted, 0, "le bruit pur doit être rejeté (ε)");
}

#[test]
fn t12_abstraction_invariance_and_anti_collapse() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(12);
    let mut w = Weights::init(cfg.arch, &mut rng);
    let mut obs = Memory::new(cfg.arch).obs;
    let ram = Ram { limit: 64 << 20, layout: cfg.ram, arch: cfg.arch };
    let seq = vec![3, 9, 3, 200, 9, 3, 200, 9];
    obs.absorb(&seq, &ram, 0);
    let v = obs.view();
    let tape = Tape::new();
    let (theta, _) = w.bind(&tape, false);
    let z_u = tape.value(abstraction::embed(&tape, &theta.abst, &cfg, tape.constant(v.u())));
    let z_ub = tape.value(abstraction::embed(&tape, &theta.abst, &cfg, tape.constant(v.u().matmul(&v.b()))));
    let diff: Real = z_u.d.iter().zip(&z_ub.d).map(|(a, b)| (a - b).abs()).fold(0.0, Real::max);
    assert!(diff < 1e-5, "R(UB) != R(U) : {diff}");

    let mut a = vec![0u8; 100];
    a[99] = 1;
    let b = vec![0u8; 100];
    let d_g = loss::gram_distance(&a, &b);
    assert!((d_g - 0.0198).abs() < 1e-5, "d_G={d_g}");
    let rel = generator::gram_rel_distance(&a, &b, 0.01, 1.0 - 1.0 / A as Real);
    assert!((rel - 1.98).abs() < 1e-4, "d_G_rel={rel}");

    let tc = TrainConfig::REFERENCE;
    let mut opt = AdamW::new(&w);
    let seqs = [vec![0u8, 1, 0, 1, 0, 1], vec![0u8, 0, 0, 0, 0, 1], vec![0u8, 1, 2, 0, 1, 2]];
    for _ in 0..80 {
        let t = Tape::new();
        let (th, vars) = w.bind(&t, true);
        let items: Vec<(Var, Vec<u8>, Real)> = seqs
            .iter()
            .map(|s| {
                let mut o = Memory::new(cfg.arch).obs;
                o.absorb(s, &ram, 0);
                let u = t.constant(o.view().u());
                (abstraction::embed(&t, &th.abst, &cfg, u), o.view().trace().to_vec(), o.view().baseline())
            })
            .collect();
        let l = loss::anti_collapse_loss(&t, &items, cfg.hp.eps as Real, &tc);
        let g = t.backward(l);
        opt.step(&mut w, &g, &vars, 1e-2, 0.0, 1.0).expect("adamw");
    }
    let za = engine::embed_sequence(&w, &cfg, &seqs[0]);
    let zb = engine::embed_sequence(&w, &cfg, &seqs[1]);
    let dist: Real = za.d.iter().zip(&zb.d).map(|(x, y)| (x - y) * (x - y)).sum::<Real>().sqrt();
    assert!(dist >= tc.gamma_0 * (cfg.arch.d_abs as Real).sqrt(), "effondrement : dist={dist}");
}

#[test]
fn t13_zero_mdl_and_zero_ar() {
    let tc = TrainConfig::REFERENCE;
    let t = Tape::new();
    let e_full = t.constant(Mat::scalar(0.0));
    let e_tail = t.constant(Mat::scalar(0.0));
    let dist = t.constant(Mat::scalar(0.0));
    // Two distinct admissible lengths ell=2 and ell=4 explaining identical horizon h=8.
    let m1 = t.constant(Mat::col_vec(&[1.0, 1.0, 0.0, 0.0]));
    let n1 = t.constant(Mat::row_vec(&[4.0, 4.0, 0.0, 0.0]));
    let m2 = t.constant(Mat::col_vec(&[1.0, 1.0, 1.0, 1.0]));
    let n2 = t.constant(Mat::row_vec(&[2.0, 2.0, 2.0, 2.0]));
    let l1 = t.item(loss::track_loss(&t, e_full, e_tail, dist, n1, m1, 8, &tc));
    let l2 = t.item(loss::track_loss(&t, e_full, e_tail, dist, n2, m2, 8, &tc));
    assert!((l1 - l2).abs() < 1e-6, "pénalité MDL détectée : {l1} vs {l2}");
    assert!(l1.abs() < 1e-6);
}

#[test]
fn t14_periodic_constructive_and_ood_periods() {
    let d = 16;
    let k_f = 2;
    let rec = make_periodic_rec(d, k_f);
    let ab = b"ab";
    let mold_ab = make_periodic_mold(2, 8, d, k_f);
    assert_eq!(reconstruction::evaluate(&rec, ab, &mold_ab), b"abababab");

    for p in 1..=64usize {
        let len = (4 * (p + 1)).div_ceil(3).max(3);
        assert!(memory::probe_len(len) >= p + 1);
        let c: Vec<u8> = (0..p).map(|i| (i % 256) as u8).collect();
        let expected: Vec<u8> = (0..len).map(|i| c[i % p]).collect();
        let mold = make_periodic_mold(p, len, d, k_f);
        assert_eq!(reconstruction::evaluate(&rec, &c, &mold), expected);
    }
}

#[test]
fn t15_counter_constructive_exact() {
    let d = 16;
    let k_f = 2;
    let len = 80;
    let rec = make_counter_rec(d, k_f);
    let mold = make_counter_mold(len, d, k_f);
    let rebuilt = reconstruction::evaluate(&rec, &[b'a', b'b'], &mold);
    let want: Vec<u8> = generator::counter_pattern(len, 1, 1)
        .into_iter()
        .map(|x| if x == 0 { b'a' } else { b'b' })
        .collect();
    assert_eq!(rebuilt, want);
}

#[test]
fn t16_completeness_curve() {
    let d = 16;
    let k_f = 2;
    let rec = make_periodic_rec(d, k_f);
    let p: usize = 5;
    let motif = b"abcde";
    let threshold = (4 * (p + 1)).div_ceil(3);
    for len in 1..=64usize {
        let seq: Vec<u8> = (0..len).map(|i| motif[i % p]).collect();
        let probe = memory::probe_len(len);
        if len < threshold {
            assert!(len <= 2 || probe < p + 1);
        } else {
            let mold = make_periodic_mold(p, len, d, k_f);
            assert_eq!(reconstruction::evaluate(&rec, motif, &mold), seq);
        }
    }
}

#[test]
fn t17_schedules_bijection_and_inference() {
    let mut rng = Rng::new(17);
    for len in 3..=120 {
        for _ in 0..10 {
            let d = schedule::sample_train(len, None, &mut rng);
            assert!(schedule::is_strictly_decreasing(&d));
            assert_eq!(d.iter().sum::<usize>(), len);
            let a = schedule::encode_train(&d).expect("encodable");
            assert_eq!(schedule::decode_train(&a), d);
            assert!(d.len() >= 2 && d.len() <= schedule::t_max(len));
        }
    }
    let cfg = compact_cfg();
    let w = Weights::init(cfg.arch, &mut rng);
    let seq = vec![1u8, 2, 1, 2, 1, 2, 1, 2, 1, 2];
    for d in [vec![seq.len()], vec![1; seq.len()], schedule::sample_inf(seq.len(), &mut rng)] {
        let mut agent = Agent::new(cfg, 64 << 20);
        let reports = agent.run_stream(&w, &seq, &d);
        assert_eq!(reports.last().unwrap().status, Status::Concl);
    }
}

#[test]
fn t18_rollback_anti_steganography_and_break_short_circuit() {
    let cfg = compact_cfg();
    let tc = TrainConfig::REFERENCE;
    let mut rng = Rng::new(18);
    let w = Weights::init(cfg.arch, &mut rng);
    let t = Tape::new();
    let (theta, _) = w.bind(&t, true);
    let prev_c = t.param(Mat::filled(1, cfg.arch.d_abs, 0.25));
    let diag = t.concat_cols(&[
        prev_c,
        t.constant(Mat::zeros(1, cfg.arch.d_diag() - cfg.arch.d_abs)),
    ]);
    let les = reflection::reflect(&t, &theta.lesson, diag, true).expect("leçon");
    let l = t.sum(les);
    let grads = t.backward(l);
    assert!(grads.get(prev_c).is_none(), "fuite stéganographique vers C_{{t-1}}");

    let snap = Weights { arch: w.arch, specs: w.specs.clone(), tensors: w.tensors.clone() };
    let seq = vec![0u8, 1, 0, 1, 2, 3, 2, 3];
    let tr = trainer::run_trajectory(&t, &theta, &snap, &cfg, &tc, &seq, &[4, 2, 1, 1], 64 << 20, &mut rng);
    assert!(t.item(tr.rb_fit).is_finite());
    assert!(t.item(tr.cons).is_finite());
}

#[test]
fn t19_critic_bayesian_frontier() {
    let tc = TrainConfig::REFERENCE;
    let tau_v = tc.canonical_tau_v() as f64;
    let lm = tc.lambda_miss as f64;
    let lr = tc.lambda_rev as f64;
    let lv = tc.lambda_val as f64;
    let ta = tc.tau_alpha as f64;
    let risk = |v: f64, p: f64| {
        let s = sigmoid(((v - tau_v) / ta) as Real) as f64;
        lv * (v - p) * (v - p) + lm * (1.0 - s) * p + lr * s * (1.0 - p)
    };
    for p in [0.1, 0.3, 0.5, tau_v, 0.75, 0.9] {
        let mut best_v = 0.0;
        let mut best_r = f64::INFINITY;
        for step in 0..=2000 {
            let v = step as f64 / 2000.0;
            let r = risk(v, p);
            if r < best_r {
                best_r = r;
                best_v = v;
            }
        }
        if p > tau_v + 1e-3 {
            assert!(best_v > tau_v);
        } else if p < tau_v - 1e-3 {
            assert!(best_v < tau_v);
        } else {
            assert!((best_v - tau_v).abs() < 0.02);
        }
    }
}

#[test]
fn t20_gradient_audit_and_checkpointing() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(20);
    let mut w = Weights::init(cfg.arch, &mut rng);
    let eps: f64 = if cfg!(feature = "f64") { 1e-5 } else { 1e-3 };
    let tol: f64 = if cfg!(feature = "f64") { 1e-4 } else { 5e-2 };

    // 1. Checkpointing equivalence: segmented vs full BPTT.
    let trace = vec![0u8, 1, 0, 1, 0, 1, 0, 1];
    let run_rec = |seg: usize| {
        let t = Tape::new();
        let (th, vars) = w.bind(&t, true);
        let hyp = hypothesis::hypothesize(&t, &th.hyp, &cfg, &trace, None);
        let cands = projection::project(&t, &th.proj, &cfg, &hyp, &trace, (3, 2), &mut Mode::Soft);
        let rt = reconstruction::unroll_segmented(&t, &th.rec, &cfg, MoldVars::from(&cands[0]), 9, &mut Mode::Soft, seg);
        let loss = t.sum(t.square(rt));
        let grads = t.backward(loss);
        let out: Vec<Option<Mat>> = vars.iter().map(|&v| grads.get(v).cloned()).collect();
        (t.item(loss), out)
    };
    let (l_full, g_full) = run_rec(9);
    let (l_ckpt, g_ckpt) = run_rec(3);
    assert!((l_full - l_ckpt).abs() < 1e-6);
    for (a, b) in g_full.iter().zip(&g_ckpt) {
        match (a, b) {
            (Some(x), Some(y)) => {
                let d: Real = x.d.iter().zip(&y.d).map(|(p, q)| (p - q).abs()).fold(0.0, Real::max);
                assert!(d < 1e-5, "checkpointing mismatch : {d}");
            }
            (None, None) => {}
            _ => panic!("présence de gradient différente"),
        }
    }
    
    // 2. Centered finite differences on abstraction + relational MHA (non-isotropic probe).
    let probe_z = Mat::from_fn(1, cfg.arch.d_abs, |_, j| ((j + 1) as f64).sin() as Real);
    let probe_h = Mat::from_fn(cfg.arch.k_h, cfg.arch.d_h, |i, j| {
        ((i * cfg.arch.d_h + j + 1) as f64 * 0.7).cos() as Real
    });
    let eval_scalar = |weights: &Weights| -> Real {
        let t = Tape::new();
        let (th, _) = weights.bind(&t, false);
        let mut obs = Memory::new(cfg.arch).obs;
        let ram = Ram { limit: 64 << 20, layout: cfg.ram, arch: cfg.arch };
        obs.absorb(&trace, &ram, 0);
        let u = t.constant(obs.view().u());
        let z = abstraction::embed(&t, &th.abst, &cfg, u);
        let hyp = hypothesis::hypothesize(&t, &th.hyp, &cfg, &trace, None);
        let pz = t.sum(t.mul(z, t.constant(probe_z.clone())));
        let ph = t.sum(t.mul(hyp.latents, t.constant(probe_h.clone())));
        t.item(t.add(pz, ph))
    };
    let t = Tape::new();
    let (th, vars) = w.bind(&t, true);
    let mut obs = Memory::new(cfg.arch).obs;
    let ram = Ram { limit: 64 << 20, layout: cfg.ram, arch: cfg.arch };
    obs.absorb(&trace, &ram, 0);
    let u = t.constant(obs.view().u());
    let z = abstraction::embed(&t, &th.abst, &cfg, u);
    let hyp = hypothesis::hypothesize(&t, &th.hyp, &cfg, &trace, None);
    let pz = t.sum(t.mul(z, t.constant(probe_z.clone())));
    let ph = t.sum(t.mul(hyp.latents, t.constant(probe_h.clone())));
    let l = t.add(pz, ph);
    let grads = t.backward(l);
    let abst_b2 = vars.len() - 10;
    assert_eq!(w.specs[abst_b2].name, "mlp.b2");
    let checked = [
        w.specs.iter().position(|s| s.name == "mha.v").unwrap(),
        w.specs.iter().position(|s| s.name == "lambda_g").unwrap(),
        w.specs.iter().position(|s| s.name == "lambda_1").unwrap(),
        w.specs.iter().position(|s| s.name == "mha.o").unwrap(),
        abst_b2,
    ];
    for idx in checked {
        let gm = grads.get(vars[idx]).expect("gradient attendu");
        let orig = w.tensors[idx].clone();
        let mut plus = orig.as_ref().clone();
        let mut minus = orig.as_ref().clone();
        plus.d[0] += eps as Real;
        minus.d[0] -= eps as Real;
        w.tensors[idx] = Rc::new(plus);
        let lp = eval_scalar(&w) as f64;
        w.tensors[idx] = Rc::new(minus);
        let lm = eval_scalar(&w) as f64;
        w.tensors[idx] = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = gm.d[0] as f64;
        let rel = (num - ana).abs() / (num.abs() + ana.abs() + 1e-4);
        assert!(rel < tol, "idx={idx} ({}) num={num} ana={ana} rel={rel}", w.specs[idx].name);
    }

    // 3. Centered finite differences on projection::synapse (with inactive slot masked).
    let (sr, sh) = (3usize, 4usize);
    let init_m = |r: usize, c: usize, seed: usize| {
        Mat::from_fn(r, c, |i, j| (((i * c + j + seed) as f64) * 0.63).sin() as Real * 0.5)
    };
    let mut s_params = [
        init_m(sr, sh, 1),
        init_m(sr, sh, 5),
        init_m(sr, sh, 9),
        init_m(sr, sh, 13),
        init_m(sr, 3, 17),
        init_m(1, 4, 21),
    ];
    let probe_f = init_m(sr, sr, 29);
    let mask_r = Mat::col_vec(&[1.0, 1.0, 0.0]);
    let eval_syn = |mats: &[Mat; 6]| -> Real {
        let ts = Tape::new();
        let vs: Vec<Var> = mats.iter().map(|m| ts.constant(m.clone())).collect();
        let al = ts.softmax_rows(vs[4], None, 1.0);
        let pi = ts.softmax_rows(vs[5], None, 1.0);
        let f = projection::synapse(&ts, [vs[0], vs[1], vs[2], vs[3]], al, pi, ts.constant(mask_r.clone()));
        ts.item(ts.sum(ts.mul(f, ts.constant(probe_f.clone()))))
    };
    let ts = Tape::new();
    let sv: Vec<Var> = s_params.iter().map(|m| ts.param(m.clone())).collect();
    let al = ts.softmax_rows(sv[4], None, 1.0);
    let pi = ts.softmax_rows(sv[5], None, 1.0);
    let f = projection::synapse(&ts, [sv[0], sv[1], sv[2], sv[3]], al, pi, ts.constant(mask_r.clone()));
    let gf = ts.backward(ts.sum(ts.mul(f, ts.constant(probe_f.clone()))));
    for idx in 0..6 {
        let gm = gf.get(sv[idx]).expect("gradient synapse attendu");
        let saved = s_params[idx].d[0];
        s_params[idx].d[0] = saved + eps as Real;
        let lp = eval_syn(&s_params) as f64;
        s_params[idx].d[0] = saved - eps as Real;
        let lm = eval_syn(&s_params) as f64;
        s_params[idx].d[0] = saved;
        let num = (lp - lm) / (2.0 * eps);
        let ana = gm.d[0] as f64;
        let rel = (num - ana).abs() / (num.abs() + ana.abs() + 1e-4);
        assert!(rel < tol, "synapse[{idx}] num={num} ana={ana} rel={rel}");
    }

    // 4. Stick-break finite gradient check when ell = 0.
    let ts = Tape::new();
    let u_s = ts.param(Mat::col_vec(&[2.0, -2.0, -2.0]));
    let m_s = ts.stick_break(u_s, vec![true, true, true], Stick::Positions, 1.0);
    let l_s = ts.relu(ts.offset(ts.neg(ts.sum(m_s)), 1.0));
    let gs = ts.backward(l_s);
    assert!(gs.get(u_s).unwrap().d[0] > 0.0);
}

#[test]
fn t21_spectral_stability() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(21);
    let w = Weights::init(cfg.arch, &mut rng);
    let trace = vec![0u8, 1, 2, 0, 1, 2, 0, 1];
    let t = Tape::new();
    let (th, _) = w.bind(&t, false);
    let hyp = hypothesis::hypothesize(&t, &th.hyp, &cfg, &trace, None);
    let cands = projection::project(&t, &th.proj, &cfg, &hyp, &trace, (4, 3), &mut Mode::Hard);
    for c in &cands {
        for &fv in &c.f {
            let f = t.value(fv);
            for i in 0..f.r {
                let l1: Real = f.row(i).iter().map(|x| x.abs()).sum();
                assert!(l1 <= 1.0 + 1e-5, "||F||_inf = {l1}");
            }
        }
        let s0 = t.value(c.s0);
        assert!(s0.d.iter().all(|x| x.abs() <= 2.0 + 1e-5));
    }
    let rec = reconstruction::rec_weights(&w);
    let mold = make_periodic_mold(4, 1000, cfg.arch.d, cfg.arch.k_f);
    let rebuilt = reconstruction::evaluate(&rec, &[1, 2, 3, 4], &mold);
    assert_eq!(rebuilt.len(), 1000);
}

#[test]
fn t22_phis_format_and_integrity() {
    let cfg = Config::REFERENCE;
    let mut rng = Rng::new(22);
    let w = Weights::init(cfg.arch, &mut rng);
    let bytes = phis::encode(&cfg, &w).expect("encode");
    assert_eq!(bytes.len(), 192 + w.count() * std::mem::size_of::<Real>() + 32);
    let decoded = phis::decode(&bytes).expect("decode");
    assert_eq!(decoded.config, cfg);
    assert_eq!(decoded.weights.count(), w.count());

    let mut flip = bytes.clone();
    flip[200] ^= 0x01;
    assert!(phis::decode(&flip).is_err());

    let mut res = bytes.clone();
    res[160] = 1;
    assert!(phis::decode(&res).is_err());

    let mut bad_n = bytes.clone();
    bad_n[144] ^= 1;
    assert!(phis::decode(&bad_n).is_err());

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(phis::decode(&bad_magic).is_err());

    assert!(phis::decode(&bytes[..bytes.len() - 1]).is_err());

    let path = temp_file("roundtrip.phis");
    phis::save(&path, &cfg, &w).expect("save");
    let loaded = phis::load(&path).expect("load");
    assert_eq!(loaded.weights.count(), w.count());
    let _ = fs::remove_file(&path);
}

#[test]
fn t23_cli_ask_contract() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(23);
    let w = Weights::init(cfg.arch, &mut rng);
    let model_path = temp_file("cli.phis");
    let empty_path = temp_file("empty.eff");
    let noise_path = temp_file("noise.eff");
    phis::save(&model_path, &cfg, &w).expect("save");
    let hash_before = sha256(&fs::read(&model_path).expect("read"));
    fs::write(&empty_path, []).expect("empty");
    fs::write(&noise_path, generator::noise_iid(32, 64, 0.0, &mut rng)).expect("noise");

    let bin = env!("CARGO_BIN_EXE_ask");
    for f in [&empty_path, &noise_path, &empty_path] {
        let out = Command::new(bin)
            .args(["--model", model_path.to_str().unwrap(), "--file", f.to_str().unwrap()])
            .output()
            .expect("exec ask");
        assert!(out.status.success());
        assert!(out.stdout.is_empty());
    }
    let bad = Command::new(bin)
        .args(["--model", noise_path.to_str().unwrap(), "--file", empty_path.to_str().unwrap()])
        .output()
        .expect("exec bad");
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());

    let hash_after = sha256(&fs::read(&model_path).expect("read"));
    assert_eq!(hash_before, hash_after);
    let _ = fs::remove_file(&model_path);
    let _ = fs::remove_file(&empty_path);
    let _ = fs::remove_file(&noise_path);
}

#[test]
fn t24_ood_universal_sa_invariance() {
    let cfg = compact_cfg();
    let mut rng = Rng::new(24);
    let w = Weights::init(cfg.arch, &mut rng);
    let model = Model {
        config: cfg,
        weights: Weights { arch: w.arch, specs: w.specs.clone(), tensors: w.tensors.clone() },
    };
    for idx in 0..5 {
        let (_, s1) = generator::sample_ood(idx, 32, &mut rng);
        let pi = rng.permutation(A);
        let s2 = apply_perm(&s1, &pi);
        let c1 = engine::ask_bytes(&model, &s1, 64 << 20);
        let c2 = engine::ask_bytes(&model, &s2, 64 << 20);
        assert_eq!(c2.bytes, apply_perm(&c1.bytes, &pi));
        assert_eq!(c2.mold, c1.mold);
    }
}

#[test]
fn t25_training_loop_smoke_and_invariants() {
    let mut cfg = compact_cfg();
    let mut tc = TrainConfig::REFERENCE;
    tc.apply_to(&mut cfg.hp);
    let mut rng = Rng::new(25);
    let mut w = Weights::init(cfg.arch, &mut rng);
    let mut opt = AdamW::new(&w);
    let cur = Curriculum { len_min: 4, len_max: 10, p_max: 3, allow_breaks: true };

    let mut losses = Vec::new();
    for step in 0..4 {
        optim::anneal(step, 4, &mut cfg.hp, &mut tc);
        let lr = optim::cosine_lr(step, 4, &tc);
        let batch = generator::sample_batch(4, cur, &mut rng);
        let m = trainer::train_step(&mut w, &mut opt, &cfg, &tc, &batch, lr, 64 << 20, &mut rng)
            .expect("train step");
        assert!(m.loss.total.is_finite());
        losses.push(m.loss.total);
    }
    assert!(w.is_finite());

    let path = temp_file("trained.phis");
    phis::save(&path, &cfg, &w).expect("save");
    let loaded = phis::load(&path).expect("reload");
    assert_eq!(loaded.weights.count(), w.count());
    let _ = fs::remove_file(&path);
}