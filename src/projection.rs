use std::rc::Rc;
use crate::config::Config;
use crate::hypothesis::Hypotheses;
use crate::mat::{Mat, Real, dot};
use crate::nn::{self, Scope};
use crate::rng::Rng;
use crate::tape::{Stick, Tape, Var};
use crate::theta::ProjP;
const EPS_BWD: Real = 1e-3;
const SIDES: [(usize, Real); 2] = [(0, 1.0), (1, -1.0)];
pub enum Mode<'a> {
    Hard,
    Gumbel(&'a mut Rng),
    Soft,
}
#[derive(Clone, Debug)]
pub struct Candidate {
    pub f: Vec<Var>,
    pub q: Var,
    pub s0: Var,
    pub pointers: Var,
    pub m_r: Var,
    pub m_c: Var,
    pub rho: usize,
    pub ell: usize,
    pub slots: Var,
    pub mix: Var,
    pub signs: Var,
}
struct Shared {
    encoding: Var,
    slots: Var,
    positions: Var,
    keys: Var,
    u: Var,
}
pub fn project(
    t: &Tape,
    p: &ProjP<Var>,
    cfg: &Config,
    hyp: &Hypotheses,
    trace: &[u8],
    (r, c): (usize, usize),
    mode: &mut Mode<'_>,
) -> Vec<Candidate> {
    let h = trace.len();
    assert!(h >= 2 && r >= 1 && c >= 1, "Π_Θ exige h ≥ 2, r ≥ 1 et c ≥ 1");
    assert_eq!(t.shape(hyp.encoding).0, h, "E et trace de longueurs différentes");
    let c_sym = trace.iter().max().map_or(0, |&k| usize::from(k) + 1);
    let u = Mat::from_fn(h, c_sym, |i, j| if usize::from(trace[i]) == j { 1.0 } else { 0.0 });
    let shared = Shared {
        encoding: hyp.encoding,
        slots: t.matmul(coordinates(t, r, p.omega_r), p.w_sl),
        positions: t.matmul(coordinates(t, c, p.omega_c), p.w_cn),
        keys: t.matmul(hyp.encoding, p.w_ck),
        u: t.constant(u),
    };
    (0..cfg.arch.k_h)
        .map(|k| track(t, p, cfg, &shared, t.slice_rows(hyp.latents, k, 1), mode))
        .collect()
}
fn coordinates(t: &Tape, n: usize, omega: Var) -> Var {
    let ranks = Mat::from_fn(n, 2, |i, j| match j {
        0 => (i + 1) as Real / n as Real,
        _ => i as Real / (n - 1).max(1) as Real,
    });
    let iota = t.constant(Mat::from_fn(n, 1, |i, _| (i + 1) as Real));
    let angles = t.matmul(iota, omega);
    let (sin, cos) = (t.sin(angles), t.cos(angles));
    let mut parts = vec![t.constant(ranks)];
    for s in 0..t.shape(omega).1 {
        parts.extend([t.slice_cols(sin, s, 1), t.slice_cols(cos, s, 1)]);
    }
    t.concat_cols(&parts)
}
fn track(
    t: &Tape,
    p: &ProjP<Var>,
    cfg: &Config,
    shared: &Shared,
    latent: Var,
    mode: &mut Mode<'_>,
) -> Candidate {
    let a = cfg.arch;
    let (eps, tau_h) = (cfg.hp.eps as Real, cfg.hp.tau_h as Real);
    let scale = (a.d_h as Real).sqrt().recip();
    let e = shared.encoding;
    let z0 = t.add_row(shared.slots, t.matmul(latent, p.w_hl));
    let seen = nn::mha(t, &p.att_r, z0, e, a.n_heads, Scope::Full);
    let z_r = t.rms_norm(t.add(z0, seen), p.gamma_r, eps);
    let r = t.shape(z_r).0;
    let mu = (0..r).map(|j| j > 0).collect();
    let m_r = t.stick_break(t.affine(z_r, p.w_sr, p.b_sr), mu, Stick::Slots, tau_h);
    let s0 = t.scale(t.tanh(t.affine(z_r, p.w_init, p.b_init)), 2.0);
    let s0 = t.scale_rows(s0, m_r);
    let (mut f, mut mix, mut signs) = (Vec::new(), Vec::new(), Vec::new());
    for tr in &p.trans {
        let sides = [tr.wq_pos, tr.wk_pos, tr.wq_neg, tr.wk_neg].map(|w| t.matmul(z_r, w));
        let alpha = t.softmax_rows(t.affine(z_r, tr.w_alpha, tr.b_alpha), None, 1.0);
        let pi = t.softmax_rows(t.affine(latent, tr.w_pi, tr.b_pi), None, 1.0);
        f.push(synapse(t, sides, alpha, pi, m_r));
        mix.push(pi);
        signs.push(alpha);
    }
    let z0 = t.add_row(shared.positions, t.matmul(latent, p.w_hc));
    let seen = nn::mha(t, &p.att_c, z0, e, a.n_heads, Scope::Full);
    let mid = t.rms_norm(t.add(z0, seen), p.gamma_c1, eps);
    let own = nn::mha(t, &p.att_cau, mid, mid, a.n_heads, Scope::Causal);
    let z_c = t.rms_norm(t.add(mid, own), p.gamma_c2, eps);
    let probs = nn::attend(t, t.matmul(z_c, p.w_cq), shared.keys, shared.u, 1, Scope::Full);
    let pointers = match mode {
        Mode::Hard => t.st_one_hot_rows(probs, None),
        Mode::Soft => probs,
        Mode::Gumbel(rng) => {
            let (n, k) = t.shape(probs);
            let noise = rng.gumbel_mat(n, k);
            let floor = if cfg.ram.flags & 2 != 0 { EPS_BWD } else { 0.0 };
            let logits = t.ln_eps(probs, eps, floor);
            t.st_gumbel_rows(logits, Some(&noise), None, cfg.hp.tau_g as Real)
        }
    };
    let (c, h) = (t.shape(z_c).0, t.shape(e).0);
    // m_c[0] = 1 toujours : l'abstention passe par `emit = false`.
    let first = t.constant(Mat::scalar(1.0));
    let m_c = if c == 1 {
        first
    } else {
        let logits = t.affine(t.slice_rows(z_c, 1, c - 1), p.w_st, p.b_st);
        let mu = (1..c).map(|j| j + 1 < h).collect();
        let tail = t.stick_break(logits, mu, Stick::Positions, tau_h);
        t.concat_rows(&[first, tail])
    };
    let raw = t.matmul_t(t.matmul(z_r, p.w_qr), t.matmul(z_c, p.w_qc));
    // Pas de masque m_c : `route` limite déjà l'argmax aux positions ouvertes, et une
    // position fermée garde ainsi le logit qu'elle aurait si on l'ouvrait.
    let q = t.scale_rows(t.scale(raw, scale), m_r);
    let open = |m: Var| t.value(m).d.iter().filter(|&&x| x > 0.5).count();
    Candidate {
        f,
        q,
        s0,
        pointers,
        m_r,
        m_c,
        rho: open(m_r),
        ell: open(m_c),
        slots: z_r,
        mix: t.concat_rows(&mix),
        signs: t.concat_rows(&signs),
    }
}
pub fn synapse(t: &Tape, sides: [Var; 4], alpha: Var, pi: Var, m_r: Var) -> Var {
    let [q_pos, k_pos, q_neg, k_neg] = sides;
    let parents = [q_pos, k_pos, q_neg, k_neg, alpha, pi, m_r];
    let x: Vec<Rc<Mat>> = parents.iter().map(|&v| t.value(v)).collect();
    let (al, w, m) = (&x[4], &x[5], &x[6]);
    let r = m.d.len();
    let mut out = Mat::zeros(r, r);
    let mut p = Vec::new();
    for (side, sign) in SIDES {
        for i in 0..r {
            softmax_row(&x[2 * side], &x[2 * side + 1], m, i, &mut p);
            let k = sign * w.d[0] * al.at(i, side) * m.d[i];
            for ((o, &pj), &mj) in out.row_mut(i).iter_mut().zip(&p).zip(&m.d) {
                *o += k * pj * mj;
            }
        }
    }
    add_lateral(&mut out, m, w);
    t.custom(&parents, out, synapse_adjoint)
}
fn softmax_row(q: &Mat, k: &Mat, m: &Mat, i: usize, p: &mut Vec<Real>) {
    let scale = (q.c as Real).sqrt().recip();
    p.clear();
    p.extend(m.d.iter().enumerate().map(|(j, &mj)| {
        if mj > 0.5 { scale * dot(q.row(i), k.row(j)) } else { Real::NEG_INFINITY }
    }));
    let top = p.iter().copied().fold(Real::NEG_INFINITY, Real::max);
    p.iter_mut()
        .for_each(|s| *s = if *s == Real::NEG_INFINITY { 0.0 } else { (*s - top).exp() });
    let total: Real = p.iter().sum();
    p.iter_mut().for_each(|s| *s /= total.max(Real::MIN_POSITIVE));
}
fn add_lateral(out: &mut Mat, m: &Mat, w: &Mat) {
    let r = m.d.len();
    for i in 1..r {
        let pair = m.d[i] * m.d[i - 1];
        *out.at_mut(i, i - 1) += (w.d[1] + w.d[2]) * pair;
        *out.at_mut(i - 1, i) += w.d[3] * pair;
    }
    for j in 0..r {
        let next = m.d.get(j + 1).copied().unwrap_or(0.0);
        *out.at_mut(0, j) += w.d[1] * (m.d[j] - next);
    }
}
fn synapse_adjoint(inp: &[Rc<Mat>], _: &Mat, g: &Mat) -> Vec<Option<Mat>> {
    let (al, w, m) = (&inp[4], &inp[5], &inp[6]);
    let r = m.d.len();
    let mut grads: Vec<Mat> = inp.iter().map(|x| Mat::zeros(x.r, x.c)).collect();
    let mut p = Vec::new();
    for (side, sign) in SIDES {
        let (q, k) = (&inp[2 * side], &inp[2 * side + 1]);
        let scale = (q.c as Real).sqrt().recip();
        for i in 0..r {
            softmax_row(q, k, m, i, &mut p);
            let gm: Vec<Real> = g.row(i).iter().zip(&m.d).map(|(&u, &mj)| u * mj).collect();
            let mean = dot(&p, &gm);
            let a = sign * al.at(i, side);
            grads[5].d[0] += a * m.d[i] * mean;
            *grads[4].at_mut(i, side) += sign * w.d[0] * m.d[i] * mean;
            grads[6].d[i] += w.d[0] * a * mean;
            for (j, &pj) in p.iter().enumerate() {
                grads[6].d[j] += w.d[0] * a * m.d[i] * g.at(i, j) * pj;
                let s = scale * w.d[0] * a * m.d[i] * pj * (gm[j] - mean);
                for (o, &y) in grads[2 * side].row_mut(i).iter_mut().zip(k.row(j)) {
                    *o += s * y;
                }
                for (o, &y) in grads[2 * side + 1].row_mut(j).iter_mut().zip(q.row(i)) {
                    *o += s * y;
                }
            }
        }
    }
    for i in 1..r {
        let pair = m.d[i] * m.d[i - 1];
        let (low, high) = (g.at(i, i - 1), g.at(i - 1, i));
        grads[5].d[1] += low * pair;
        grads[5].d[2] += low * pair;
        grads[5].d[3] += high * pair;
        let k = (w.d[1] + w.d[2]) * low + w.d[3] * high;
        grads[6].d[i] += k * m.d[i - 1];
        grads[6].d[i - 1] += k * m.d[i];
    }
    for j in 0..r {
        let (top, next) = (g.at(0, j), m.d.get(j + 1).copied().unwrap_or(0.0));
        grads[5].d[1] += top * (m.d[j] - next);
        grads[6].d[j] += w.d[1] * top;
        if j + 1 < r {
            grads[6].d[j + 1] -= w.d[1] * top;
        }
    }
    grads.into_iter().map(Some).collect()
}