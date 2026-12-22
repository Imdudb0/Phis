#![forbid(unsafe_code)]
use std::rc::Rc;
use phisharp::config::{Arch, Config};
use phisharp::diagnostic;
use phisharp::mat::{Mat, Real};
use phisharp::projection::Mode;
use phisharp::reconstruction::{self, MoldVars};
use phisharp::rng::Rng;
use phisharp::tape::{Tape, Var};
use phisharp::theta::Weights;

#[derive(Clone, Copy)]
struct Case { size: usize, soft: bool, prefix: bool } // size = r = c

fn moments<'a>(ms: impl Iterator<Item = &'a Mat>) -> Vec<(Mat, Mat)> {
    ms.map(|m| (Mat::zeros(m.r, m.c), Mat::zeros(m.r, m.c))).collect()
}

fn adam(p: &mut Mat, g: &Mat, (m, v): &mut (Mat, Mat), step: i32, lr: Real) {
    let bc1 = 1.0 - (0.9 as Real).powi(step);
    let bc2 = 1.0 - (0.98 as Real).powi(step);
    for k in 0..p.d.len() {
        m.d[k] = 0.9 * m.d[k] + 0.1 * g.d[k];
        v.d[k] = 0.98 * v.d[k] + 0.02 * g.d[k] * g.d[k];
        p.d[k] -= lr * (m.d[k] / bc1) / ((v.d[k] / bc2).sqrt() + 1e-8);
    }
}

fn forward(
    t: &Tape, cfg: &Config, weights: &Weights, free: &[Mat], u: &Mat,
    case: Case, train: bool, rng: &mut Rng,
) -> (Var, Vec<Var>, Vec<Var>) {
    let (theta, tvars) = weights.bind(t, train);
    let fvars: Vec<Var> = free.iter().map(|m| t.param(m.clone())).collect();
    let k_f = cfg.arch.k_f;
    let f: Vec<Var> = fvars[..k_f].iter().map(|&v| t.softmax_rows(v, None, 1.0)).collect();
    let s0 = t.scale(t.tanh(fvars[k_f + 1]), 2.0);
    let ones = t.constant(Mat::filled(case.size, 1, 1.0));
    let mold = MoldVars { f: &f, q: fvars[k_f], s0, m_r: ones, m_c: ones };
    let routing = {
        let mut mode = match (train, case.soft) {
            (true, true) => Mode::Soft,
            (true, false) => Mode::Gumbel(&mut *rng),
            (false, _) => Mode::Hard,
        };
        reconstruction::unroll(t, &theta.rec, cfg, mold, u.r, &mut mode)
    };
    let pointers = if case.prefix {
        t.constant(Mat::from_fn(case.size, u.c, |j, k| u.at(j, k))) // C[j] = x_j
    } else {
        match (train, case.soft) {
            (true, true) => t.softmax_rows(fvars[k_f + 2], None, 1.0),
            (true, false) => {
                let g = rng.gumbel_mat(case.size, u.c);
                t.st_gumbel_rows(fvars[k_f + 2], Some(&g), None, 1.0)
            }
            (false, _) => t.st_one_hot_rows(fvars[k_f + 2], None),
        }
    };
    let hits = t.row_dot(t.constant(u.clone()), t.matmul(routing, pointers));
    let loss = t.offset(t.scale(t.sum(hits), -(u.r as Real).recip()), 1.0);
    (loss, tvars, fvars)
}

fn run(cfg: &Config, u: &Mat, case: Case, seed: u64) -> bool {
    let mut rng = Rng::new(seed);
    let mut weights = Weights::init(cfg.arch, &mut rng);
    let r = case.size;
    let mut free: Vec<Mat> = (0..cfg.arch.k_f).map(|_| rng.normal_mat(r, r, 1.0)).collect();
    free.push(rng.normal_mat(r, r, 1.0));          // Q
    free.push(rng.normal_mat(r, cfg.arch.d, 1.0)); // S0
    free.push(rng.normal_mat(r, u.c, 0.1));        // pointeurs
    let mut theta_m = moments(weights.tensors.iter().map(Rc::as_ref));
    let mut free_m = moments(free.iter());
    for step in 1..=1500 {
        let (grads, tvars, fvars) = {
            let t = Tape::new();
            let (loss, tv, fv) = forward(&t, cfg, &weights, &free, u, case, true, &mut rng);
            (t.backward(loss), tv, fv)
        };
        for (i, &v) in tvars.iter().enumerate() {
            if let Some(g) = grads.get(v) {
                adam(Rc::make_mut(&mut weights.tensors[i]), g, &mut theta_m[i], step, 3e-3);
            }
        }
        for (i, &v) in fvars.iter().enumerate() {
            if let Some(g) = grads.get(v) {
                adam(&mut free[i], g, &mut free_m[i], step, 5e-2);
            }
        }
        if step % 25 == 0 {
            let t = Tape::new();
            let (loss, _, _) = forward(&t, cfg, &weights, &free, u, case, false, &mut rng);
            if t.item(loss) < 1e-4 { return true; }
        }
    }
    false
}

fn main() {
    let arch = Arch {
        d: 8, d_h: 16, n_heads: 2, d_abs: 8, d_r: 4, d_v: 8, d_les: 8, d_pos: 4,
        d_rb: 4, k_f: 2, k_h: 2, n_enc: 1, n_ref: 1, m_lag: 4, b_pos: 4, s_pos: 4,
    };
    let cfg = Config { arch, ..Config::REFERENCE };
    for motif in diagnostic::MOTIFS {
        let seq = diagnostic::sequence(motif);
        let mut syms: Vec<u8> = Vec::new();
        for &x in &seq {
            if !syms.contains(&x) { syms.push(x); }
        }
        let u = Mat::from_fn(seq.len(), syms.len(), |i, k| if seq[i] == syms[k] { 1.0 } else { 0.0 });
        println!("{}", String::from_utf8_lossy(motif));
        for size in [motif.len(), 8] {
            for (soft, prefix) in [(false, false), (false, true), (true, false), (true, true)] {
                let case = Case { size, soft, prefix };
                let ok = (0..3).filter(|&seed| run(&cfg, &u, case, seed)).count();
                println!("  r=c={size} soft={soft} prefixe={prefix} exact={ok}/3");
            }
        }
    }
}