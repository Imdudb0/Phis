//! ℛ_Θ : invariances du Lemme 2.1, garde vide et adjoint.

mod common;

use common::check;
use phisharp::abstraction::embed;
use phisharp::config::{Arch, Config};
use phisharp::mat::{Mat, Real};
use phisharp::memory::ObsMem;
use phisharp::ram::Ram;
use phisharp::rng::Rng;
use phisharp::tape::{Tape, Var};
use phisharp::theta::{AbsP, Mlp, Weights};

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

fn close(a: &Mat, b: &Mat) -> bool {
    a.zip(b, |x, y| (x - y).abs()).d.iter().all(|&g| g < 1e-4)
}

#[test]
fn only_equalities_reach_the_abstraction() {
    let w = Weights::init(SMALL, &mut Rng::new(90));
    let t = Tape::new();
    let (th, _) = w.bind(&t, false);
    let of = |u: Mat| t.value(embed(&t, &th.abst, &CFG, t.constant(u)));
    let mem = memory(b"abracadabra");
    let (u, b) = (mem.view().u(), mem.view().b());
    let reference = of(u.clone());
    // X = U·B sur les 256 octets (Lemme 2.1(2))
    assert!(close(&of(u.matmul(&b)), &reference));
    // colonnes nulles : mêmes valeurs, bit à bit
    let padded = Mat::from_fn(u.r, u.c + 3, |i, j| if j < u.c { u.at(i, j) } else { 0.0 });
    assert_eq!(of(padded), reference);
    assert!(!close(&of(memory(b"aaaaaaaaaaa").view().u()), &reference));
    for empty in [Mat::zeros(0, 0), Mat::zeros(4, 0), Mat::zeros(0, 3)] {
        assert_eq!(of(empty).d, vec![0.0; SMALL.d_abs]);
    }
}

#[test]
#[cfg_attr(not(feature = "f64"), ignore = "précision : cargo test --features f64")]
fn abstraction_adjoints() {
    // τ_H minuscule : les seuils sont plats loin de leur point de bascule
    let mut cfg = CFG;
    cfg.hp.tau_h = 1e-3;
    let rows = [
        [0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.75, 0.15, 0.1],
        [0.2, 0.2, 0.6], [0.85, 0.05, 0.1], [0.1, 0.8, 0.1],
    ];
    let w = Weights::init(SMALL, &mut Rng::new(91));
    let t = Tape::new();
    let (th, vars) = w.bind(&t, false);
    let at = |v: Var| vars.iter().position(|&x| x == v).expect("tenseur de Θ");
    let mut inputs = vec![Mat::from_fn(6, 3, |i, j| rows[i][j])];
    let abst = &w.tensors[at(th.abst.rel.w1)..=at(th.abst.gamma)];
    inputs.extend(abst.iter().map(|m| Mat::clone(m)));
    check("ℛ", &inputs, |t, x| {
        let p = AbsP {
            rel: Mlp { w1: x[1], b1: x[2], w2: x[3], b2: x[4] },
            w0: x[5],
            w1: x[6],
            b1: x[7],
            w2: x[8],
            b2: x[9],
            gamma: x[10],
        };
        embed(t, &p, &cfg, x[0])
    });
}