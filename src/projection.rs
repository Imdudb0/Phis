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
    let mu = (0..c).map(|j| j + 1 < h).collect();
    let m_c = t.stick_break(t.affine(z_c, p.w_st, p.b_st), mu, Stick::Positions, tau_h);
    let raw = t.matmul_t(t.matmul(z_r, p.w_qr), t.matmul(z_c, p.w_qc));
    let q = t.scale_cols(t.scale_rows(t.scale(raw, scale), m_r), m_c);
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



========================================
File: ./src/ram.rs
========================================
use crate::config::{Arch, RamLayout};
use crate::mat::Real;
use crate::reconstruction::segment_len;
const FALLBACK: u64 = 1 << 30;
const NODE: u128 = 128;
#[derive(Clone, Copy, Debug)]
pub struct Ram {
    pub limit: u64,
    pub layout: RamLayout,
    pub arch: Arch,
}
#[derive(Clone, Copy, Debug)]
pub struct Load {
    pub view: usize,
    pub view_sym: usize,
    pub eval: usize,
    pub eval_sym: usize,
}
impl Ram {
    fn widths(&self) -> (u64, u64, u64) {
        let RamLayout { bin, flt, idx, .. } = self.layout;
        (bin.into(), flt.into(), idx.into())
    }
    pub fn fits(&self, total: u64) -> bool {
        total <= self.limit
    }
    pub fn obs(&self, rows: usize, c_sym: usize) -> u64 {
        let (bin, _, idx) = self.widths();
        bin * (rows as u64 + c_sym as u64) + 5 * idx
    }
    pub fn obs_room(&self, rows: usize, c_sym: usize, other: u64) -> usize {
        let used = self.obs(rows, c_sym).saturating_add(other);
        let room = self.limit.saturating_sub(used) / self.widths().0;
        usize::try_from(room).unwrap_or(usize::MAX)
    }
    pub fn rel(&self, r: usize, c: usize) -> u64 {
        let (_, flt, idx) = self.widths();
        let (r, c) = (r as u64, c as u64);
        let squares = r.saturating_mul(r).saturating_mul(self.arch.k_f as u64);
        let cells = squares.saturating_add(r.saturating_mul(c + self.arch.d as u64));
        cells.saturating_mul(flt).saturating_add(idx)
    }
    pub fn snap(&self, rho: usize, ell: usize) -> u64 {
        let (bin, flt, idx) = self.widths();
        let kept = (self.arch.d_abs + self.arch.d_h + 7) as u64;
        self.rel(rho, ell) + bin * (ell as u64 + 1) + flt * kept + 2 * idx
    }
    pub fn best(&self, rho: usize, ell: usize) -> u64 {
        let (bin, flt, _) = self.widths();
        let summary = flt * (self.arch.d_h + 7) as u64;
        self.rel(rho, ell) + bin * ell as u64 + summary
    }
    pub fn encoding(&self, view: usize) -> u64 {
        let a = self.arch;
        let w = |x: usize| x as u128;
        let (n, dh, heads, kh) = (w(view), w(a.d_h), w(a.n_heads), w(a.k_h));
        let offsets = (2 * n).saturating_sub(1);
        let layer = 23 * n * dh + heads * offsets * (3 * w(a.d_rb) + 2);
        let refine = 12 * kh * dh + 2 * n * dh;
        self.reserve(
            offsets * (1 + w(a.s_pos))
                + n * (w(a.m_lag) + 8 + 2 * dh)
                + w(a.n_enc) * layer
                + w(a.n_ref) * refine
                + (17 * kh + 3) * dh,
        )
    }
    pub fn work(&self, load: Load, r: usize, c: usize) -> u64 {
        let a = self.arch;
        let w = |x: usize| x as u128;
        let (d, dh, kf, kh) = (w(a.d), w(a.d_h), w(a.k_f), w(a.k_h));
        let (n, cn, h, ch) = (w(load.view), w(load.view_sym), w(load.eval), w(load.eval_sym));
        let (rr, cc) = (w(r), w(c));
        let kept = (n + kh + 1) * dh;
        let shared = n * (cn + dh) + (rr + cc) * (dh + 5 + 7 * w(a.d_pos) / 2);
        let track = kf * rr * rr
            + 4 * rr * cc
            + ((7 + 4 * kf) * dh + 5 * d + 12 * kf + 3) * rr
            + (15 * dh + 3) * cc
            + 2 * cc * cn
            + 4 * n * dh
            + 3 * dh
            + 16 * kf;
        let target = h * ch + abstraction(a, h, ch);
        let tracks = kh * (track + check(a, h, ch, rr, cc));
        self.reserve(kept + shared + target + tracks + scratch(a, load.eval, rr, cc))
    }
    pub fn audit(&self, load: Load, rho: usize, ell: usize) -> u64 {
        let a = self.arch;
        let w = |x: usize| x as u128;
        let (h, ch, rr, cc) = (w(load.eval), w(load.eval_sym), w(rho), w(ell));
        let frozen = cc * ch + w(a.d_h) + 5 * w(a.d_abs) + 24;
        let target = h * ch + abstraction(a, h, ch);
        self.reserve(target + check(a, h, ch, rr, cc) + scratch(a, load.eval, rr, cc) + frozen)
    }
    pub fn growth(
        &self,
        (r, c): (usize, usize),
        (dr, dc): (usize, usize),
        load: Load,
        rem: u64,
    ) -> (usize, usize) {
        let ok = |a: usize, b: usize| {
            self.rel(r + a, c + b).saturating_add(self.work(load, r + a, c + b)) <= rem
        };
        for (a, b) in [(dr, dc), (dr, 0), (0, dc)] {
            if a + b > 0 && ok(a, b) {
                return (a, b);
            }
        }
        match (1..dr).rev().find(|&a| ok(a, 0)) {
            Some(a) => (a, 0),
            None => (0, (1..dc).rev().find(|&b| ok(0, b)).unwrap_or(0)),
        }
    }
    fn reserve(&self, scalars: u128) -> u64 {
        let width = u128::from(self.layout.flt).max(std::mem::size_of::<Real>() as u128);
        u64::try_from(scalars * width + tape_nodes(self.arch) * NODE).unwrap_or(u64::MAX)
    }
}
fn abstraction(a: Arch, h: u128, c: u128) -> u128 {
    let w = |x: usize| x as u128;
    let (lag, pos, dr) = (w(a.m_lag), w(a.b_pos), w(a.d_r));
    h * c * (2 * lag + 2)
        + h * (2 * lag + pos + 8 * dr + 12)
        + c * (pos + 6)
        + (2 * pos * pos + pos + 4 * dr + 2 * lag + w(a.d_psi()) + 8 * w(a.d_abs) + 10)
}
fn check(a: Arch, h: u128, ch: u128, r: u128, c: u128) -> u128 {
    let w = |x: usize| x as u128;
    let head = 3 * w(a.d_h) + 2 * w(a.d_abs) + w(a.d_critic()) + 3 * w(a.d_v) + 34;
    abstraction(a, h, ch) + (2 * h + 1) * c + c * ch + 2 * h * (ch + 1) + w(a.k_f) * r + head
}
fn scratch(a: Arch, h: usize, r: u128, c: u128) -> u128 {
    let states = segment_len(h) + 2 * a.k_f + 12;
    h as u128 * c + states as u128 * r * a.d as u128 + 2 * (r + c)
}
fn tape_nodes(a: Arch) -> u128 {
    let w = |x: usize| x as u128;
    let theta = 77 + 11 * w(a.k_f) + w(a.n_enc) * (10 + 6 * w(a.n_heads)) + 10 * w(a.n_ref);
    let hyp = 15 + w(a.n_enc) * (5 * w(a.n_heads) + 14) + 14 * w(a.n_ref);
    let shared = 2 * w(a.d_pos) + 5 * w(a.m_lag) + 96;
    theta + hyp + shared + w(a.k_h) * (11 * w(a.k_f) + 5 * w(a.m_lag) + 160)
}
pub fn parse_size(text: &str) -> Option<u64> {
    let text = text.trim();
    let shift = match text.chars().last()? {
        'K' | 'k' => 10,
        'M' | 'm' => 20,
        'G' | 'g' => 30,
        _ => 0,
    };
    let digits = if shift == 0 { text } else { &text[..text.len() - 1] };
    digits.trim().parse::<u64>().ok()?.checked_mul(1 << shift)
}
pub fn detect_limit() -> Result<u64, String> {
    if let Ok(text) = std::env::var("PHISHARP_RAM") {
        return parse_size(&text).ok_or_else(|| format!("PHISHARP_RAM invalide : {text}"));
    }
    let kib = std::fs::read_to_string("/proc/meminfo").ok().and_then(|info| {
        let value = info.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?;
        value.split_whitespace().next()?.parse::<u64>().ok()
    });
    Ok(kib.map_or(FALLBACK, |kib| kib.saturating_mul(512)))
}



========================================
File: ./src/reconstruction.rs
========================================
use std::rc::Rc;
use crate::config::Config;
use crate::mat::{Mat, Real, dot};
use crate::memory::Mold;
use crate::projection::{Candidate, Mode};
use crate::tape::{Tape, Var, argmax, sigmoid};
use crate::theta::{Channel, RecP, Theta, Weights};
#[derive(Clone, Copy, Debug)]
pub struct MoldVars<'a> {
    pub f: &'a [Var],
    pub q: Var,
    pub s0: Var,
    pub m_r: Var,
    pub m_c: Var,
}
impl<'a> From<&'a Candidate> for MoldVars<'a> {
    fn from(k: &'a Candidate) -> Self {
        Self { f: &k.f, q: k.q, s0: k.s0, m_r: k.m_r, m_c: k.m_c }
    }
}
pub fn segment_len(h: usize) -> usize {
    ((h as f64).sqrt().ceil() as usize).max(1)
}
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
struct Activations {
    y: Vec<Mat>,
    z: Mat,
    h: Mat,
    gamma: Vec<Mat>,
    mix: Mat,
    f: Mat,
    i: Mat,
    u: Mat,
}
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
fn softmax_channels(logits: &mut [Mat]) {
    let n = logits.first().map_or(0, |m| m.d.len());
    for e in 0..n {
        let top = logits.iter().map(|m| m.d[e]).fold(Real::NEG_INFINITY, Real::max);
        logits.iter_mut().for_each(|m| m.d[e] = (m.d[e] - top).exp());
        let total: Real = logits.iter().map(|m| m.d[e]).sum();
        logits.iter_mut().for_each(|m| m.d[e] /= total);
    }
}
fn add_bias(x: &mut Mat, b: &Mat) {
    for row in x.d.chunks_exact_mut(b.d.len()) {
        row.iter_mut().zip(&b.d).for_each(|(x, &b)| *x += b);
    }
}
fn affine(x: &Mat, w: &Mat, b: &Mat) -> Mat {
    let mut y = x.matmul(w);
    add_bias(&mut y, b);
    y
}
fn affine_back(x: &Mat, w: &Mat, g: &Mat, gw: &mut Mat, gb: &mut Mat) -> Mat {
    gw.add_assign(&x.t_matmul(g));
    add_col_sums(gb, g);
    g.matmul_t(w)
}
fn add_col_sums(acc: &mut Mat, x: &Mat) {
    for row in x.d.chunks_exact(acc.d.len()) {
        acc.d.iter_mut().zip(row).for_each(|(a, &x)| *a += x);
    }
}
struct Run {
    w: RecP<Rc<Mat>>,
    ops: Vec<Rc<Mat>>,
    q: Rc<Mat>,
    m_r: Rc<Mat>,
    m_c: Rc<Mat>,
    checkpoints: Vec<Mat>,
    omega: Mat,
    segment: usize,
    tau: Real,
}
struct Adjoints {
    theta: RecP<Mat>,
    ops: Vec<Mat>,
    q: Mat,
    m_r: Mat,
    m_c: Mat,
}
impl Run {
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
    fn step_back(&self, ops: &[&Mat], s: &Mat, g: &Mat, acc: &mut Adjoints) -> Mat {
        let a = step(&self.w, ops, s, Some(&self.m_r.d)).1;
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
            let mut g_y = a.gamma[m].zip(&g_mix, |p, g| p * g);
            g_y.add_assign(&g_z.matmul_t(&ch.w_ctx));
            match m.checked_sub(1) {
                None => prev.add_assign(&g_y), 
                Some(k) => {
                    acc.ops[k].add_assign(&g_y.matmul_t(s));
                    prev.add_assign(&ops[k].t_matmul(&g_y));
                }
            }
        }
        prev
    }
    fn read_back(&self, pos: usize, s: &Mat, gq: &[Real], gs: &mut Mat, acc: &mut Adjoints) {
        let omega = self.omega.row(pos);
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
fn flatten<T>(p: RecP<T>) -> Vec<T> {
    let mut out: Vec<T> = p
        .channels
        .into_iter()
        .flat_map(|c| [c.w_ctx, c.w_gamma, c.b_gamma])
        .collect();
    out.extend([p.b_ctx, p.w_z, p.b_z, p.w_f, p.b_f, p.w_i, p.b_i, p.w_u, p.b_u, p.w_q]);
    out
}
pub fn rec_weights(weights: &Weights) -> RecP<Rc<Mat>> {
    let mut next = weights.tensors.iter().cloned();
    Theta::build(weights.arch, &mut |_| next.next().expect("Θ incomplet")).rec
}
#[derive(Clone, Debug)]
pub struct Cursor {
    state: Mat,
    emitted: usize,
}
impl Cursor {
    pub fn new(mold: &Mold) -> Self {
        Self { state: mold.s0.clone(), emitted: 0 }
    }
    pub fn emitted(&self) -> usize {
        self.emitted
    }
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