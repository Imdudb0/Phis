//! Rec_Θ (§2.6, §4.1.3) : du Moule au routage A_rt = [q_1 … q_h]ᵀ.
//!
//! Ni M^obs ni X n'entrent ici (Thm 1.3). Û = A_rt·C̃ et n = 1ᵀA_rt restent des
//! opérations ordinaires de la bande ; seule la récurrence a un adjoint
//! explicite, avec un état conservé tous les ⌈√h⌉ pas.

use std::rc::Rc;

use crate::config::Config;
use crate::mat::{Mat, Real, dot};
use crate::memory::Mold;
use crate::projection::{Candidate, Mode};
use crate::tape::{Tape, Var, argmax, sigmoid};
use crate::theta::{Channel, RecP, Theta, Weights};

/// Le Moule posé sur la bande, avec ses masques d'étendue.
#[derive(Clone, Copy, Debug)]
pub struct MoldVars<'a> {
    /// F^(m), m = 1..K_F : r × r
    pub f: &'a [Var],
    /// r × c
    pub q: Var,
    /// r × d
    pub s0: Var,
    /// r × 1
    pub m_r: Var,
    /// c × 1
    pub m_c: Var,
}

impl<'a> From<&'a Candidate> for MoldVars<'a> {
    fn from(k: &'a Candidate) -> Self {
        Self { f: &k.f, q: k.q, s0: k.s0, m_r: k.m_r, m_c: k.m_c }
    }
}

/// B_ckpt = ⌈√h⌉
pub fn segment_len(h: usize) -> usize {
    ((h as f64).sqrt().ceil() as usize).max(1)
}

/// A_rt (h × c) : la position de C lue à chaque instant (§2.6).
pub fn unroll(
    t: &Tape,
    p: &RecP<Var>,
    cfg: &Config,
    mold: MoldVars<'_>,
    h: usize,
    mode: &mut Mode<'_>,
) -> Var {
    unroll_segmented(t, p, cfg, mold, h, mode, segment_len(h))
}

/// `unroll` à segment imposé ; `segment ≥ h` est la BPTT complète.
pub fn unroll_segmented(
    t: &Tape,
    p: &RecP<Var>,
    cfg: &Config,
    mold: MoldVars<'_>,
    h: usize,
    mode: &mut Mode<'_>,
    segment: usize,
) -> Var {
    let ops: Vec<Rc<Mat>> = mold.f.iter().map(|&v| t.value(v)).collect();
    let (q, s0) = (t.value(mold.q), t.value(mold.s0));
    let (m_r, m_c) = (t.value(mold.m_r), t.value(mold.m_c));
    let (r, c) = (s0.r, q.c);
    assert!(segment > 0, "segment nul");
    assert!(q.r == r && m_r.d.len() == r && m_c.d.len() == c, "Moule incohérent");
    // garde vide du §2.6
    if h == 0 || r == 0 || m_c.d.first().is_none_or(|&x| x < 0.5) {
        return t.constant(Mat::zeros(h, c));
    }
    let noise = match mode {
        Mode::Gumbel(rng) => Some(rng.gumbel_mat(h, c)),
        _ => None,
    };
    let soft = matches!(mode, Mode::Soft);
    let tau = cfg.hp.tau_s as Real;
    let w = map_rec(p, &mut |&v| t.value(v));

    let mut routing = Mat::zeros(h, c);
    let mut omega = Mat::zeros(h, c);
    let mut checkpoints = Vec::with_capacity(h.div_ceil(segment));
    let mut s = Mat::clone(&s0);
    let refs: Vec<&Mat> = ops.iter().map(Rc::as_ref).collect();
    for pos in 0..h {
        if pos % segment == 0 {
            checkpoints.push(s.clone());
        }
        let zeta = q.t_matmul(&s.matmul(&w.w_q));
        let g = noise.as_ref().map(|n| n.row(pos));
        route(&zeta.d, g, &m_c.d, tau, soft, routing.row_mut(pos), omega.row_mut(pos));
        if pos + 1 < h {
            s = step(&w, &refs, &s, Some(&m_r.d)).0;
        }
    }
    drop(refs);

    let mut parents = mold.f.to_vec();
    parents.extend([mold.q, mold.s0, mold.m_r, mold.m_c]);
    parents.extend(flatten(map_rec(p, &mut |&v| v)));
    let run = Run { w, ops, q, m_r, m_c, checkpoints, omega, segment, tau };
    t.custom(&parents, routing, move |_, _, g| run.backward(g))
}

/// q_τ depuis les logits z = ζ + g, et ω_j = w_j/Z qui porte ∂q/∂m_j (§4.1.2).
fn route(
    zeta: &[Real],
    noise: Option<&[Real]>,
    mask: &[Real],
    tau: Real,
    soft: bool,
    out: &mut [Real],
    omega: &mut [Real],
) {
    let z: Vec<Real> = match noise {
        Some(g) => zeta.iter().zip(g).map(|(x, g)| x + g).collect(),
        None => zeta.to_vec(),
    };
    let open = |j: usize| mask[j] > 0.5;
    let Some(top) = argmax(&z, open) else { return };
    let total: Real = (0..z.len())
        .filter(|&j| open(j))
        .map(|j| ((z[j] - z[top]) / tau).exp())
        .sum();
    for (j, w) in omega.iter_mut().enumerate() {
        let x = (z[j] - z[top]) / tau;
        // position fermée : x peut être grand, σ(ln(w/Z)) reste borné
        *w = if open(j) { x.exp() / total } else { sigmoid(x - total.ln()) };
    }
    if soft {
        for (j, o) in out.iter_mut().enumerate().filter(|(j, _)| open(*j)) {
            *o = omega[j];
        }
    } else {
        out[top] = 1.0;
    }
}

/// Activations d'un pas, relues par l'adjoint.
struct Activations {
    /// Y^(m), m = 0..K_F, avec Y^(0) = S
    y: Vec<Mat>,
    z: Mat,
    h: Mat,
    gamma: Vec<Mat>,
    /// S̃
    mix: Mat,
    f: Mat,
    i: Mat,
    u: Mat,
}

/// Step_Θ (§2.6(2)) : S_{τ−1} → S_τ ; `m_r = None` : tous les slots actifs.
fn step(w: &RecP<Rc<Mat>>, ops: &[&Mat], s: &Mat, m_r: Option<&[Real]>) -> (Mat, Activations) {
    assert_eq!(w.channels.len(), ops.len() + 1, "K_F + 1 canaux");
    let mut y = vec![s.clone()];
    y.extend(ops.iter().map(|f| f.matmul(s)));
    let mut z = Mat::zeros(s.r, s.c);
    for (channel, ym) in w.channels.iter().zip(&y) {
        z.add_assign(&ym.matmul(&channel.w_ctx));
    }
    add_bias(&mut z, &w.b_ctx);
    let h = affine(&z, &w.w_z, &w.b_z).map(Real::tanh);
    let mut gamma: Vec<Mat> = w
        .channels
        .iter()
        .map(|ch| affine(&h, &ch.w_gamma, &ch.b_gamma))
        .collect();
    softmax_channels(&mut gamma);
    let mut mix = Mat::zeros(s.r, s.c);
    for (p, ym) in gamma.iter().zip(&y) {
        mix.add_assign(&p.zip(ym, |p, y| p * y));
    }
    let f = affine(&h, &w.w_f, &w.b_f).map(sigmoid);
    let i = affine(&h, &w.w_i, &w.b_i).map(sigmoid);
    let u = affine(&h, &w.w_u, &w.b_u).map(Real::tanh);
    let mut next = f.zip(&mix, |f, x| f * x);
    next.add_assign(&i.zip(&u, |i, u| i * u));
    if let Some(m) = m_r {
        for (row, &k) in next.d.chunks_exact_mut(s.c).zip(m) {
            row.iter_mut().for_each(|x| *x *= k);
        }
    }
    (next, Activations { y, z, h, gamma, mix, f, i, u })
}

/// γ : softmax sur les K_F+1 canaux, entrée par entrée.
fn softmax_channels(logits: &mut [Mat]) {
    let n = logits.first().map_or(0, |m| m.d.len());
    for e in 0..n {
        let top = logits.iter().map(|m| m.d[e]).fold(Real::NEG_INFINITY, Real::max);
        logits.iter_mut().for_each(|m| m.d[e] = (m.d[e] - top).exp());
        let total: Real = logits.iter().map(|m| m.d[e]).sum();
        logits.iter_mut().for_each(|m| m.d[e] /= total);
    }
}

/// x ← x + 1·b
fn add_bias(x: &mut Mat, b: &Mat) {
    for row in x.d.chunks_exact_mut(b.d.len()) {
        row.iter_mut().zip(&b.d).for_each(|(x, &b)| *x += b);
    }
}

/// x·W + 1·b
fn affine(x: &Mat, w: &Mat, b: &Mat) -> Mat {
    let mut y = x.matmul(w);
    add_bias(&mut y, b);
    y
}

/// Adjoint de y = x·W + 1·b : W̄ += xᵀȳ, b̄ += 1ᵀȳ ; rend x̄ = ȳ·Wᵀ.
fn affine_back(x: &Mat, w: &Mat, g: &Mat, gw: &mut Mat, gb: &mut Mat) -> Mat {
    gw.add_assign(&x.t_matmul(g));
    add_col_sums(gb, g);
    g.matmul_t(w)
}

/// acc ← acc + 1ᵀ·x
fn add_col_sums(acc: &mut Mat, x: &Mat) {
    for row in x.d.chunks_exact(acc.d.len()) {
        acc.d.iter_mut().zip(row).for_each(|(a, &x)| *a += x);
    }
}

/// Ce que l'adjoint conserve d'un déroulement.
struct Run {
    w: RecP<Rc<Mat>>,
    ops: Vec<Rc<Mat>>,
    q: Rc<Mat>,
    m_r: Rc<Mat>,
    m_c: Rc<Mat>,
    /// S_0, S_B, S_2B, …
    checkpoints: Vec<Mat>,
    /// h × c
    omega: Mat,
    segment: usize,
    tau: Real,
}

/// Accumulateurs du rétro-passage.
struct Adjoints {
    theta: RecP<Mat>,
    ops: Vec<Mat>,
    q: Mat,
    m_r: Mat,
    m_c: Mat,
}

impl Run {
    /// `g` = Ā_rt ; gradients rendus dans l'ordre des parents du nœud.
    fn backward(&self, g: &Mat) -> Vec<Option<Mat>> {
        let ops: Vec<&Mat> = self.ops.iter().map(Rc::as_ref).collect();
        let (r, c, h) = (self.m_r.d.len(), self.q.c, g.r);
        let mut acc = Adjoints {
            theta: map_rec(&self.w, &mut |m: &Rc<Mat>| Mat::zeros(m.r, m.c)),
            ops: vec![Mat::zeros(r, r); ops.len()],
            q: Mat::zeros(r, c),
            m_r: Mat::zeros(self.m_r.r, self.m_r.c),
            m_c: Mat::zeros(self.m_c.r, self.m_c.c),
        };
        let mut gs = Mat::zeros(r, self.w.w_q.r);
        for (k, start) in self.checkpoints.iter().enumerate().rev() {
            let first = k * self.segment;
            let mut states = vec![start.clone()];
            for _ in 1..self.segment.min(h - first) {
                let last = &states[states.len() - 1];
                let next = step(&self.w, &ops, last, Some(&self.m_r.d)).0;
                states.push(next);
            }
            for (offset, s) in states.iter().enumerate().rev() {
                let pos = first + offset;
                if pos + 1 < h {
                    gs = self.step_back(&ops, s, &gs, &mut acc);
                }
                self.read_back(pos, s, g.row(pos), &mut gs, &mut acc);
            }
        }
        let mut out: Vec<Option<Mat>> = acc.ops.into_iter().map(Some).collect();
        out.extend([acc.q, gs, acc.m_r, acc.m_c].map(Some));
        out.extend(flatten(acc.theta).into_iter().map(Some));
        out
    }

    /// Adjoint de Step_Θ (§4.1.3) : de ∂L/∂S_τ à ∂L/∂S_{τ−1}.
    fn step_back(&self, ops: &[&Mat], s: &Mat, g: &Mat, acc: &mut Adjoints) -> Mat {
        let a = step(&self.w, ops, s, Some(&self.m_r.d)).1;
        // m̄_r += (ḡ ⊙ (f ⊙ S̃ + i ⊙ u))·1, puis ḡ ← diag(m_r)·ḡ
        let mut g = g.clone();
        for (e, x) in g.d.iter_mut().enumerate() {
            let row = e / s.c;
            acc.m_r.d[row] += *x * (a.f.d[e] * a.mix.d[e] + a.i.d[e] * a.u.d[e]);
            *x *= self.m_r.d[row];
        }
        let g_mix = g.zip(&a.f, |g, f| g * f);
        let d_f = g.zip(&a.mix, |g, x| g * x).zip(&a.f, |x, f| x * f * (1.0 - f));
        let d_i = g.zip(&a.u, |g, u| g * u).zip(&a.i, |x, i| x * i * (1.0 - i));
        let d_u = g.zip(&a.i, |g, i| g * i).zip(&a.u, |x, u| x * (1.0 - u * u));

        let (w, gt) = (&self.w, &mut acc.theta);
        let mut g_h = affine_back(&a.h, &w.w_f, &d_f, &mut gt.w_f, &mut gt.b_f);
        g_h.add_assign(&affine_back(&a.h, &w.w_i, &d_i, &mut gt.w_i, &mut gt.b_i));
        g_h.add_assign(&affine_back(&a.h, &w.w_u, &d_u, &mut gt.w_u, &mut gt.b_u));
        for (m, (ch, gc)) in w.channels.iter().zip(&mut gt.channels).enumerate() {
            // D_m^Γ = γ_m ⊙ S̃̄ ⊙ (Y^(m) − S̃)
            let spread = a.y[m].zip(&a.mix, |y, x| y - x);
            let d_m = a.gamma[m].zip(&g_mix, |p, g| p * g).zip(&spread, |x, d| x * d);
            let back = affine_back(&a.h, &ch.w_gamma, &d_m, &mut gc.w_gamma, &mut gc.b_gamma);
            g_h.add_assign(&back);
        }
        let d_z = g_h.zip(&a.h, |g, h| g * (1.0 - h * h));
        let g_z = affine_back(&a.z, &w.w_z, &d_z, &mut gt.w_z, &mut gt.b_z);
        add_col_sums(&mut gt.b_ctx, &g_z);

        let mut prev = Mat::zeros(s.r, s.c);
        for (m, (ch, gc)) in w.channels.iter().zip(&mut gt.channels).enumerate() {
            gc.w_ctx.add_assign(&a.y[m].t_matmul(&g_z));
            // Ȳ^(m) = γ_m ⊙ S̃̄ + Z̄·W_ctxᵀ
            let mut g_y = a.gamma[m].zip(&g_mix, |p, g| p * g);
            g_y.add_assign(&g_z.matmul_t(&ch.w_ctx));
            match m.checked_sub(1) {
                None => prev.add_assign(&g_y), // F^(0) = I
                Some(k) => {
                    acc.ops[k].add_assign(&g_y.matmul_t(s));
                    prev.add_assign(&ops[k].t_matmul(&g_y));
                }
            }
        }
        prev
    }

    /// Adjoint de la lecture q_τ = route(Qᵀ·S·w_q) ; `gq` = q̄_τ.
    fn read_back(&self, pos: usize, s: &Mat, gq: &[Real], gs: &mut Mat, acc: &mut Adjoints) {
        let omega = self.omega.row(pos);
        // q^soft = ω ⊙ m_c, jamais le one-hot (C5)
        let soft: Vec<Real> = omega.iter().zip(&self.m_c.d).map(|(w, m)| w * m).collect();
        let mean = dot(&soft, gq);
        let mut gz = Mat::zeros(self.q.c, 1);
        for (j, z) in gz.d.iter_mut().enumerate() {
            acc.m_c.d[j] += omega[j] * (gq[j] - mean);
            *z = soft[j] * (gq[j] - mean) / self.tau;
        }
        acc.q.add_assign(&s.matmul(&self.w.w_q).matmul_t(&gz));
        let gv = self.q.matmul(&gz);
        acc.theta.w_q.add_assign(&s.t_matmul(&gv));
        gs.add_assign(&gv.matmul_t(&self.w.w_q));
    }
}

/// Θ_Rec transformé tenseur par tenseur, forme conservée.
fn map_rec<T, U>(p: &RecP<T>, f: &mut dyn FnMut(&T) -> U) -> RecP<U> {
    let channels: Vec<Channel<U>> = p
        .channels
        .iter()
        .map(|c| Channel {
            w_ctx: f(&c.w_ctx),
            w_gamma: f(&c.w_gamma),
            b_gamma: f(&c.b_gamma),
        })
        .collect();
    RecP {
        channels,
        b_ctx: f(&p.b_ctx),
        w_z: f(&p.w_z),
        b_z: f(&p.b_z),
        w_f: f(&p.w_f),
        b_f: f(&p.b_f),
        w_i: f(&p.w_i),
        b_i: f(&p.b_i),
        w_u: f(&p.w_u),
        b_u: f(&p.b_u),
        w_q: f(&p.w_q),
    }
}

/// Tenseurs de Θ_Rec dans l'ordre de §4.5B.
fn flatten<T>(p: RecP<T>) -> Vec<T> {
    let mut out: Vec<T> = p
        .channels
        .into_iter()
        .flat_map(|c| [c.w_ctx, c.w_gamma, c.b_gamma])
        .collect();
    out.extend([p.b_ctx, p.w_z, p.b_z, p.w_f, p.b_f, p.w_i, p.b_i, p.w_u, p.b_u, p.w_q]);
    out
}

/// Θ_Rec en valeurs, sans bande (`ask`, `eval`).
pub fn rec_weights(weights: &Weights) -> RecP<Rc<Mat>> {
    let mut next = weights.tensors.iter().cloned();
    Theta::build(weights.arch, &mut |_| next.next().expect("Θ incomplet")).rec
}

/// Déroulement discret d'un Moule engagé, octet par octet, en O(ρd). Cloner le
/// curseur permet de reprendre la lecture (phase C, §4.0(7)).
#[derive(Clone, Debug)]
pub struct Cursor {
    state: Mat,
    emitted: usize,
}

impl Cursor {
    pub fn new(mold: &Mold) -> Self {
        Self { state: mold.s0.clone(), emitted: 0 }
    }

    /// Octets déjà lus.
    pub fn emitted(&self) -> usize {
        self.emitted
    }

    /// Position de C lue à l'instant suivant ; `None` si le Moule est vide.
    pub fn advance(&mut self, w: &RecP<Rc<Mat>>, mold: &Mold) -> Option<usize> {
        if mold.rho() == 0 || mold.ell() == 0 {
            return None;
        }
        if self.emitted > 0 {
            let ops: Vec<&Mat> = mold.f.iter().collect();
            self.state = step(w, &ops, &self.state, None).0;
        }
        self.emitted += 1;
        argmax(&mold.q.t_matmul(&self.state.matmul(&w.w_q)).d, |_| true)
    }
}

/// Eval_Θ(C_T, M_T^rel) (§1.8) : ni M^obs, ni cache, ni X*.
pub fn evaluate(w: &RecP<Rc<Mat>>, conclusion: &[u8], mold: &Mold) -> Vec<u8> {
    if conclusion.is_empty() {
        return Vec::new();
    }
    assert_eq!(conclusion.len(), mold.ell(), "C et Moule incohérents");
    let mut cursor = Cursor::new(mold);
    std::iter::from_fn(|| cursor.advance(w, mold))
        .take(mold.h_len)
        .map(|j| conclusion[j])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Arch;
    use crate::rng::Rng;
    use crate::tape::softmax_mat;

    /// Prop. 2.1(1) : ‖S_τ‖_∞ ≤ 2 + τ, même à poids dix fois trop grands.
    #[test]
    fn states_grow_at_most_linearly() {
        let arch = Arch { d: 6, k_f: 3, ..Arch::REFERENCE };
        let mut weights = Weights::init(arch, &mut Rng::new(5));
        for x in &mut weights.tensors {
            Rc::make_mut(x).d.iter_mut().for_each(|v| *v *= 10.0);
        }
        let w = rec_weights(&weights);
        let mut rng = Rng::new(6);
        let ops: Vec<Mat> = (0..3)
            .map(|_| softmax_mat(&rng.normal_mat(5, 5, 3.0), None, 1.0))
            .collect();
        let refs: Vec<&Mat> = ops.iter().collect();
        let mut s = rng.normal_mat(5, 6, 1.0).map(|x| 2.0 * x.tanh());
        for tau in 1..=200 {
            s = step(&w, &refs, &s, None).0;
            let top = s.d.iter().fold(0.0, |a: Real, x| a.max(x.abs()));
            assert!(top <= 2.0 + tau as Real + 1e-3, "τ = {tau} : {top}");
        }
    }
}