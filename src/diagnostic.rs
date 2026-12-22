use crate::config::Config;
use crate::engine::{self, AbdInput};
use crate::mat::Real;
use crate::memory::{self, Memory};
use crate::projection::Mode;
use crate::ram::Ram;
use crate::tape::Tape;
use crate::theta::Weights;
use crate::verification::Target;

pub const MOTIFS: [&[u8]; 6] = [b"a", b"ab", b"aab", b"abc", b"aabb", b"abcab"];

pub fn sequence(motif: &[u8]) -> Vec<u8> {
    motif.iter().copied().cycle().take(24).collect()
}

#[derive(Clone, Copy, Debug)]
pub struct Diag {
    pub base: Real,       // erreur d'une réponse constante
    pub err: Real,        // meilleure piste, toutes capacités
    pub used: usize,      // positions de C réellement routées
    pub rho: usize,
    pub ell: usize,
    pub value: Real,      // critique sur cette piste
    pub admissible: bool, // au moins une piste admissible
    pub exact: bool,      // émission et Eval == E
}

pub fn run(weights: &Weights, cfg: &Config, seq: &[u8], ram_limit: u64) -> Diag {
    let tape = Tape::new();
    let (theta, _) = weights.bind(&tape, false);
    let ram = Ram { limit: ram_limit, layout: cfg.ram, arch: cfg.arch };
    let mut obs = Memory::new(cfg.arch).obs;
    obs.absorb(seq, &ram, 0);
    let view = obs.view();
    let target = Target::new(&tape, &theta, cfg, view);
    let res = engine::abd_loop(
        &tape,
        &theta,
        cfg,
        AbdInput {
            view: view.prefix(memory::probe_len(view.len())),
            eval: view,
            target: &target,
            eos: true,
            lesson: None,
            init_cap: (0, 0),
            ram: &ram,
            snap_bytes: 0,
            obs_rows: obs.rows(),
            obs_sym: obs.c_sym(),
            h_len: obs.h_len(),
            eps_gr: 0.0,
            record: true,
        },
        &mut Mode::Hard,
    );
    let top = view.frequencies().into_iter().fold(0.0, Real::max);
    let mut d = Diag {
        base: 1.0 - top, err: Real::INFINITY, used: 0, rho: 0, ell: 0,
        value: 0.0, admissible: res.has_adm, exact: false,
    };
    for snap in res.trace.iter().flat_map(|tr| &tr.all_evals) {
        for (track, rep) in snap.tracks.iter().zip(&snap.verdict.reports) {
            let err = tape.item(rep.measure.e_full).max(tape.item(rep.measure.e_tail));
            if err < d.err {
                d.err = err;
                d.used = tape.value(rep.charges).d.iter().filter(|&&n| n > 0.5).count();
                d.rho = track.rho;
                d.ell = track.ell;
                d.value = tape.item(rep.value);
            }
        }
    }
    let c = &res.conclusion;
    d.exact = engine::eval(weights, &c.bytes, &c.mold) == seq;
    d
}