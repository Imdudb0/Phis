//! Λ_Θ : admissibilité, sélection unique et survie sur un Θ réglé à la main,
//! puis circulation des gradients sur un Θ aléatoire.

use std::rc::Rc;

use phisharp::abstraction::embed;
use phisharp::config::{Arch, Config};
use phisharp::hypothesis::hypothesize;
use phisharp::mat::{Mat, Real};
use phisharp::memory::{ObsMem, probe_len};
use phisharp::projection::{Candidate, Mode, project};
use phisharp::ram::Ram;
use phisharp::reconstruction::{MoldVars, unroll};
use phisharp::rng::Rng;
use phisharp::tape::{Tape, Var};
use phisharp::theta::Weights;
use phisharp::verification::{Frozen, Target, mold_summary, survive, verify};

const SMALL: Arch = Arch {
    d: 4, d_h: 8, n_heads: 2, d_abs: 4, d_r: 4, d_v: 4, d_les: 4, d_pos: 4,
    d_rb: 2, k_f: 2, k_h: 2, n_enc: 1, n_ref: 1, m_lag: 2, b_pos: 2, s_pos: 2,
};
const CFG: Config = Config { arch: SMALL, ..Config::REFERENCE };

fn memory(bytes: &[u8]) -> ObsMem {
    let ram = Ram { limit: 1 << 20, layout: CFG.ram, arch: SMALL };
    let mut memory = ObsMem::new();
    memory.absorb(bytes, &ram, 0);
    memory
}

/// Transport exact par F^(1) (Prop. 2.1(2)) et critique constant σ(bias).
fn hand_weights(bias: Real) -> Weights {
    let mut w = Weights::init(SMALL, &mut Rng::new(80));
    let t = Tape::new();
    let (th, vars) = w.bind(&t, false);
    let at = |v: Var| vars.iter().position(|&x| x == v).expect("tenseur de Θ");
    for k in at(th.rec.channels[0].w_ctx)..=at(th.rec.w_q) {
        Rc::make_mut(&mut w.tensors[k]).d.fill(0.0);
    }
    let mut set = |v: Var, x: Real| Rc::make_mut(&mut w.tensors[at(v)]).d.fill(x);
    for (m, channel) in th.rec.channels.iter().enumerate() {
        set(channel.b_gamma, if m == 1 { 40.0 } else { -40.0 });
    }
    set(th.rec.b_f, 40.0);
    set(th.rec.b_i, -40.0);
    set(th.critic.w2, 0.0);
    set(th.critic.b2, bias);
    Rc::make_mut(&mut w.tensors[at(th.rec.w_q)]).d[0] = 1.0;
    w
}

fn bits(t: &Tape, r: usize, c: usize, on: impl Fn(usize, usize) -> bool) -> Var {
    t.constant(Mat::from_fn(r, c, |i, j| if on(i, j) { 1.0 } else { 0.0 }))
}

/// Piste écrite à la main : le Moule périodique lisant `conclusion` en boucle.
fn cycle(t: &Tape, conclusion: &[usize], c_sym: usize) -> Candidate {
    let p = conclusion.len();
    Candidate {
        f: vec![bits(t, p, p, |i, j| i == (j + 1) % p), bits(t, p, p, |_, _| false)],
        q: bits(t, p, p, |i, j| i == j),
        s0: bits(t, p, SMALL.d, |i, j| i == 0 && j == 0),
        pointers: bits(t, p, c_sym, |i, j| conclusion[i] == j),
        m_r: bits(t, p, 1, |_, _| true),
        m_c: bits(t, p, 1, |_, _| true),
        rho: p,
        ell: p,
        slots: t.constant(Mat::zeros(p, SMALL.d_h)),
        mix: t.constant(Mat::filled(SMALL.k_f, 4, 0.25)),
        signs: t.constant(Mat::filled(SMALL.k_f * p, 3, 1.0 / 3.0)),
    }
}

#[test]
fn only_a_real_explanation_is_retained() {
    let mem = memory(b"abababab");
    for (bias, emits) in [(40.0, true), (-40.0, false)] {
        let w = hand_weights(bias);
        let t = Tape::new();
        let (th, _) = w.bind(&t, false);
        let target = Target::new(&t, &th, &CFG, mem.view());
        // copie de la sonde, motif trop pauvre, vraie loi
        let tracks = [
            cycle(&t, &[0, 1, 0, 1, 0, 1], 2),
            cycle(&t, &[0], 2),
            cycle(&t, &[0, 1], 2),
        ];
        let v = verify(&t, &th, &CFG, &tracks, &target, probe_len(8), false, &mut Mode::Hard);
        let admissible: Vec<bool> = v.reports.iter().map(|r| r.admissible).collect();
        assert_eq!(admissible, [false, false, true]);
        assert_eq!((v.winner, v.emit), (2, emits));
        // la copie relit tout sans erreur : seul NT1 la rejette
        let copy = &v.reports[0];
        assert_eq!((t.item(copy.measure.e_full), t.item(copy.measure.distance)), (0.0, 0.0));
        assert!(!copy.non_trivial && v.reports[1].non_trivial);
        assert_eq!(t.item(v.reports[1].measure.e_full), 0.5);
    }
}

#[test]
fn two_bytes_allow_a_conjecture_but_no_conclusion() {
    let mem = memory(b"aa");
    let w = hand_weights(40.0);
    for eos in [false, true] {
        let t = Tape::new();
        let (th, _) = w.bind(&t, false);
        let target = Target::new(&t, &th, &CFG, mem.view());
        let tracks = [cycle(&t, &[0], 1)];
        let v = verify(&t, &th, &CFG, &tracks, &target, probe_len(2), eos, &mut Mode::Hard);
        assert_eq!(v.emit, !eos);
    }
}

/// Rejuge sur `bytes` l'explication « ab » émise sur « abab ».
fn replay(bias: Real, bytes: &[u8]) -> (bool, bool, bool) {
    let w = hand_weights(bias);
    let t = Tape::new();
    let (th, _) = w.bind(&t, false);
    let (before, after) = (memory(b"abab"), memory(bytes));
    let emitted = cycle(&t, &[0, 1], 2);
    let frozen = Frozen {
        pointers: emitted.pointers,
        summary: mold_summary(&t, &emitted),
        embedding: embed(&t, &th.abst, &CFG, t.constant(before.view().u())),
        ell: 2,
        seen: 4,
        symbols: 2,
    };
    let target = Target::new(&t, &th, &CFG, after.view());
    let mold = MoldVars::from(&emitted);
    let routing = unroll(&t, &th.rec, &CFG, mold, bytes.len(), &mut Mode::Hard);
    let s = survive(&t, &th, &CFG, &frozen, routing, &target);
    assert_eq!(t.shape(s.diagnostic), (1, SMALL.d_diag()));
    (s.new_symbol, s.holds, s.survives)
}

#[test]
fn a_frozen_explanation_survives_only_its_own_law() {
    assert_eq!(replay(40.0, b"abababab"), (false, true, true));
    // elle tient, mais le critique refuse
    assert_eq!(replay(-40.0, b"abababab"), (false, true, false));
    // rupture sans octet nouveau, puis avec
    assert_eq!(replay(40.0, b"ababaaaa"), (false, false, false));
    assert_eq!(replay(40.0, b"ababcc"), (true, false, false));
}

#[test]
fn critic_gradient_stays_in_the_critic() {
    let w = Weights::init(SMALL, &mut Rng::new(81));
    let t = Tape::new();
    let (th, _) = w.bind(&t, true);
    let mem = memory(b"abcabcab");
    let probe = probe_len(8);
    let trace = mem.view().prefix(probe).trace();
    let hyp = hypothesize(&t, &th.hyp, &CFG, trace, None);
    let mut rng = Rng::new(82);
    let mut mode = Mode::Gumbel(&mut rng);
    let tracks = project(&t, &th.proj, &CFG, &hyp, trace, (3, 4), &mut mode);
    let target = Target::new(&t, &th, &CFG, mem.view());
    let verdict = verify(&t, &th, &CFG, &tracks, &target, probe, false, &mut mode);
    let best = verdict.reports[verdict.winner];
    let judged = t.backward(best.value);
    assert!(judged.get(th.critic.w1).is_some());
    let others = [th.proj.w_cq, th.hyp.w_in, th.abst.w0];
    assert!(others.iter().all(|&v| judged.get(v).is_none()));
    let fitted = t.backward(t.add(best.measure.e_full, best.measure.distance));
    let reached = [th.proj.w_cq, th.abst.w0];
    assert!(reached.iter().all(|&v| fitted.get(v).is_some_and(Mat::is_finite)));
}