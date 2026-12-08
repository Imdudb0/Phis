use crate::autodiff::Rng64;
use crate::calc::Calc;
use crate::iit::{build_p1, BinSys, P1};
use crate::veracity::{
    activations, hist_overlap, latent_fixed_point, span_purity, Cause, Eff, Envelopes, Obs,
    Truth, EDGE_MIN,
};
pub const MAX_N: usize = 10;
pub const MIN_NE: usize = 2;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinKind { Micro, Macro, Proj }
#[derive(Clone, Debug)]
pub struct Window {
    pub nodes: Vec<usize>,
    pub is_e: Vec<bool>,
    pub e_local: Vec<usize>,
    pub h_local: Vec<usize>,
    pub kind: WinKind,
}
impl Window {
    #[inline] pub fn n(&self) -> usize { self.nodes.len() }
    #[inline] pub fn n_e(&self) -> usize { self.e_local.len() }
    #[inline] pub fn n_h(&self) -> usize { self.h_local.len() }
}
#[derive(Clone, Debug)]
pub struct SamplerCfg {
    pub n_micro: usize,
    pub n_macro: usize,
    pub n_proj: usize,
    pub n_target: usize,
}
impl Default for SamplerCfg {
    fn default() -> Self {
        SamplerCfg { n_micro: 4, n_macro: 2, n_proj: 2, n_target: 4 }
    }
}
fn roulette(rng: &mut Rng64, w: &[f64], banned: &[bool]) -> Option<usize> {
    let mut tot = 0.0;
    for (i, &x) in w.iter().enumerate() {
        if !banned[i] { tot += x.max(0.0) + 1e-6; }
    }
    if tot <= 0.0 { return None; }
    let mut u = rng.next_f64() * tot;
    for (i, &x) in w.iter().enumerate() {
        if banned[i] { continue; }
        u -= x.max(0.0) + 1e-6;
        if u <= 0.0 { return Some(i); }
    }
    (0..w.len()).rev().find(|&i| !banned[i])
}
fn mk_window(nodes: Vec<usize>, me: usize, kind: WinKind) -> Option<Window> {
    let mut nodes = nodes;
    nodes.sort_unstable();
    nodes.dedup();
    let is_e: Vec<bool> = nodes.iter().map(|&n| n < me).collect();
    let e_local: Vec<usize> = (0..nodes.len()).filter(|&i| is_e[i]).collect();
    let h_local: Vec<usize> = (0..nodes.len()).filter(|&i| !is_e[i]).collect();
    if nodes.len() < 3 || e_local.len() < MIN_NE || nodes.len() > MAX_N { return None; }
    Some(Window { nodes, is_e, e_local, h_local, kind })
}
fn coupling<C: Calc>(ctx: &C, k: &[Vec<C::V>], cand: usize, set: &[usize]) -> f64 {
    let mut s = 0.0;
    for &g in set {
        s += ctx.val(k[cand][g]).abs() + ctx.val(k[g][cand]).abs();
    }
    s
}
pub fn sample_windows<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    env: &Envelopes<C::V>,
    _tr: &Truth<C::V>,
    miss_e: &[C::V],
    fork: &[C::V],
    cfg: &SamplerCfg,
    rng: &mut Rng64,
) -> Vec<Window> {
    let me = cause.m_e;
    let m = cause.m();
    let nt = cfg.n_target.min(MAX_N);
    let mut out: Vec<Window> = Vec::new();
    let mut seen: std::collections::BTreeSet<Vec<usize>> = std::collections::BTreeSet::new();
    let mut push = |w: Option<Window>, out: &mut Vec<Window>| {
        if let Some(w) = w {
            if seen.insert(w.nodes.clone()) { out.push(w); }
        }
    };
    if me < MIN_NE { return out; }
    let miss: Vec<f64> = (0..me).map(|e| ctx.val(miss_e[e]).max(0.0)).collect();
    for k in 0..cfg.n_micro {
        let n_e = (4 + (k % 2)).min(me).min(nt - 1);
        if n_e < MIN_NE { continue; }
        let mut banned = vec![false; me];
        let mut picked = Vec::new();
        for j in 0..n_e {
            let w: Vec<f64> = if j % 2 == 0 { miss.clone() } else { vec![1.0; me] };
            match roulette(rng, &w, &banned) {
                Some(e) => { banned[e] = true; picked.push(e); }
                None => break,
            }
        }
        if picked.len() < MIN_NE { continue; }
        let mut nodes = picked.clone();
        while nodes.len() < nt && nodes.len() < m {
            let mut best = None;
            let mut bs = -1.0;
            for h in me..m {
                if nodes.contains(&h) { continue; }
                let s = coupling(ctx, &cause.k, h, &nodes);
                if s > bs { bs = s; best = Some(h); }
            }
            match best { Some(h) => nodes.push(h), None => break }
        }
        push(mk_window(nodes, me, WinKind::Micro), &mut out);
    }
    if cause.m_h > 0 && nt >= 4 {
        let mut hscore: Vec<(usize, f64)> = (me..m)
            .map(|h| {
                let bridge: f64 = (0..me)
                    .map(|n| ctx.val(cause.k[h][n]).abs() * ctx.val(env.mass_all[n]))
                    .sum();
                (h, ctx.val(fork[h]) + 0.25 * bridge)
            })
            .collect();
        hscore.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for k in 0..cfg.n_macro {
            if hscore.is_empty() { break; }
            let seed = hscore[k % hscore.len()].0;
            let mut nodes = vec![seed];
            while nodes.len() < nt - MIN_NE && nodes.len() < cause.m_h {
                let mut best = None;
                let mut bs = -1.0;
                for h in me..m {
                    if nodes.contains(&h) { continue; }
                    let s = coupling(ctx, &cause.k, h, &nodes);
                    if s > bs { bs = s; best = Some(h); }
                }
                match best { Some(h) => nodes.push(h), None => break }
            }
            let mut iface: Vec<(usize, f64)> = (0..me)
                .map(|e| (e, coupling(ctx, &cause.k, e, &nodes)))
                .collect();
            iface.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for &(e, _) in iface.iter().take(MIN_NE) { nodes.push(e); }
            push(mk_window(nodes, me, WinKind::Macro), &mut out);
        }
    }
    if me >= 4 && nt >= 6 {
        for _ in 0..cfg.n_proj {
            let mut banned = vec![false; me];
            let a = match roulette(rng, &miss, &banned) { Some(x) => x, None => break };
            banned[a] = true;
            let mut s1 = vec![a];
            while s1.len() < 2 {
                let mut best = None;
                let mut bs = -1.0;
                for e in 0..me {
                    if banned[e] { continue; }
                    let s = coupling(ctx, &cause.k, e, &s1);
                    if s > bs { bs = s; best = Some(e); }
                }
                match best { Some(e) => { banned[e] = true; s1.push(e); }, None => break }
            }
            let mut ov: Vec<(usize, f64)> = (0..me)
                .filter(|&e| !banned[e])
                .map(|e| {
                    let o: f64 = s1.iter().map(|&g| hist_overlap(ctx, env, e, g)).sum();
                    (e, -o + 0.1 * coupling(ctx, &cause.k, e, &s1))
                })
                .collect();
            ov.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
            let s2: Vec<usize> = ov.iter().take(2).map(|&(e, _)| e).collect();
            if s2.len() < MIN_NE { continue; }
            let mut nodes = s1.clone();
            nodes.extend(s2.iter().copied());
            while nodes.len() < nt && nodes.len() < m {
                let mut best = None;
                let mut bs = -1.0;
                for h in me..m {
                    if nodes.contains(&h) { continue; }
                    let c1 = coupling(ctx, &cause.k, h, &s1);
                    let c2 = coupling(ctx, &cause.k, h, &s2);
                    let s = c1.min(c2); 
                    if s > bs { bs = s; best = Some(h); }
                }
                match best { Some(h) if bs > EDGE_MIN => nodes.push(h), _ => break }
            }
            push(mk_window(nodes, me, WinKind::Proj), &mut out);
        }
    }
    out
}
pub struct Background<V> {
    pub a: Vec<V>,
    pub b_tilde: Vec<V>,
    pub b_tilde_dep: Vec<V>,
}
pub fn background<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff<C::V>,
    obs: &Obs<C::V>,
    tau_temp: f64,
) -> Background<C::V> {
    let m = cause.m();
    let me = cause.m_e;
    let a = activations(ctx, obs, me);
    let zero = ctx.cst(0.0);
    let mut b_tilde = vec![zero; m];
    for i in 0..m {
        let base = if i < me { zero } else { cause.b_h[i - me] };
        let mut acc = base;
        for j in 0..m {
            let kv = cause.k[i][j];
            if ctx.val(kv) == 0.0 { continue; }
            let t = ctx.mul(kv, a[j]);
            acc = ctx.add(acc, t);
        }
        b_tilde[i] = acc;
    }
    let d = (eff.l / 2).max(1);
    let mut a_shift = Vec::with_capacity(me);
    for e in 0..me {
        let rolled = eff.roll(ctx, &cause.p_end[e], d);
        let (p, g) = span_purity(ctx, eff, &rolled, cause.unit_lens[e]);
        a_shift.push(ctx.mul(p, g));
    }
    let a_h_shift = latent_fixed_point(ctx, cause, &a_shift, tau_temp);
    let mut a_full_shift = a_shift;
    a_full_shift.extend(a_h_shift);
    let mut b_dep = vec![zero; m];
    for i in 0..m {
        let base = if i < me { zero } else { cause.b_h[i - me] };
        let mut acc = base;
        for j in 0..m {
            let kv = cause.k[i][j];
            if ctx.val(kv) == 0.0 { continue; }
            let t = ctx.mul(kv, a_full_shift[j]);
            acc = ctx.add(acc, t);
        }
        b_dep[i] = acc;
    }
    Background { a, b_tilde, b_tilde_dep: b_dep }
}
#[derive(Clone, Copy, Debug)]
pub enum Transform {
    Id,
    Ref { sign: f64 },
    Dep,
    Abs { local: usize },
}
pub const EPS_REF: f64 = 0.25;
pub const DELTA_REF: f64 = 0.30;
pub fn redundant_e<C: Calc>(ctx: &mut C, win: &Window, env: &Envelopes<C::V>) -> usize {
    let mut best = win.e_local[0];
    let mut bs = f64::NEG_INFINITY;
    for &a in &win.e_local {
        let ga = win.nodes[a];
        let mut s = 0.0;
        for &b in &win.e_local {
            if a == b { continue; }
            s += hist_overlap(ctx, env, ga, win.nodes[b]);
        }
        if s > bs { bs = s; best = a; }
    }
    best
}
pub fn apply_transform<C: Calc>(
    ctx: &mut C,
    win: &Window,
    kl: &[Vec<C::V>],
    bl: &[C::V],
    bl_dep: &[C::V],
    a_local: &[C::V],
    t: Transform,
) -> (Vec<Vec<C::V>>, Vec<C::V>) {
    let n = win.n();
    let mut k2 = kl.to_vec();
    let mut b2 = bl.to_vec();
    match t {
        Transform::Id => {}
        Transform::Ref { sign } => {
            for a in 0..n {
                for b in 0..n { k2[a][b] = ctx.scale(kl[a][b], 1.0 - EPS_REF); }
                if !win.is_e[a] { b2[a] = ctx.addc(bl[a], sign * DELTA_REF); }
            }
        }
        Transform::Dep => { b2 = bl_dep.to_vec(); }
        Transform::Abs { local } => {
            let half = ctx.cst(0.5);
            let delta = ctx.sub(half, a_local[local]);
            for a in 0..n {
                let add = ctx.mul(kl[a][local], delta);
                b2[a] = ctx.add(b2[a], add);
                k2[a][local] = ctx.cst(0.0);
            }
        }
    }
    (k2, b2)
}
pub struct WinTpm<V> {
    pub sys: BinSys<V>,
    pub p1: P1<V>,
    pub s_obs_bits: usize,
    pub s_star: usize,
    pub h_star: usize,
}
pub fn build_window_tpm<C: Calc>(
    ctx: &mut C,
    win: &Window,
    s_obs_bits: usize,
    k2: &[Vec<C::V>],
    b2: &[C::V],
    tau_temp: f64,
    h_star: Option<usize>,
) -> WinTpm<C::V> {
    let sys = BinSys { n: win.n(), k: k2.to_vec(), b: b2.to_vec(), tau: tau_temp };
    let p1 = build_p1(ctx, &sys);
    let one = ctx.cst(1.0);
    let h_star = match h_star {
        Some(h) => h,
        None => {
            let mut best = f64::NEG_INFINITY;
            let mut hb = 0usize;
            for sh in 0..(1usize << win.n_h()) {
                let mut s = s_obs_bits;
                for (j, &a) in win.h_local.iter().enumerate() {
                    if (sh >> j) & 1 == 1 { s |= 1 << a; }
                }
                let mut lik = one;
                for &a in &win.e_local {
                    let p = p1.p[s][a];
                    let f = if (s_obs_bits >> a) & 1 == 1 { p } else { ctx.sub(one, p) };
                    lik = ctx.mul(lik, f);
                }
                let v = ctx.val(lik);
                if v > best { best = v; hb = sh; }
            }
            hb
        }
    };
    let mut s_star = s_obs_bits;
    for (j, &a) in win.h_local.iter().enumerate() {
        if (h_star >> j) & 1 == 1 { s_star |= 1 << a; }
    }
    WinTpm { sys, p1, s_obs_bits, s_star, h_star }
}
pub fn g_e_plus<C: Calc>(
    ctx: &mut C,
    p1: &P1<C::V>,
    s_star: usize,
    s_obs_bits: usize,
    win: &Window,
) -> C::V {
    let one = ctx.cst(1.0);
    let mut lik = one;
    for &a in &win.e_local {
        let p = p1.p[s_star][a];
        let f = if (s_obs_bits >> a) & 1 == 1 { p } else { ctx.sub(one, p) };
        lik = ctx.mul(lik, f);
    }
    let gm = ctx.pow_pos(lik, 1.0 / win.n_e() as f64);
    let cs = ctx.cst(0.5);
    let sb = ctx.sub(gm, cs);
    let excess = ctx.relu(sb);
    ctx.scale(excess, 2.0)    
}
pub fn g_e_seq<C: Calc>(
    ctx: &mut C,
    p1: &P1<C::V>,
    win: &Window,
    steps: &[(usize, usize)],
    frozen: Option<&[usize]>,
) -> (C::V, Vec<usize>) {
    let mut hs: Vec<usize> = Vec::with_capacity(steps.len());
    if steps.is_empty() {
        return (ctx.cst(0.0), hs);
    }
    if let Some(f) = frozen {
        assert_eq!(f.len(), steps.len(), "g_e_seq : désalignement des pas");
    }
    let one = ctx.cst(1.0);
    let half = ctx.cst(0.5);
    let inv_ne = 1.0 / win.n_e().max(1) as f64;
    let nh_cfg = 1usize << win.n_h();
    let mut acc = ctx.cst(0.0);

    for (k, &(s_cur, s_nxt)) in steps.iter().enumerate() {
        let hb = match frozen {
            Some(f) => f[k],
            None => {
                let mut best = f64::NEG_INFINITY;
                let mut hb = 0usize;
                for sh in 0..nh_cfg {
                    let mut s = s_cur;
                    for (j, &a) in win.h_local.iter().enumerate() {
                        if (sh >> j) & 1 == 1 { s |= 1 << a; }
                    }
                    let mut lk = 1.0f64;
                    for &a in &win.e_local {
                        let p = ctx.val(p1.p[s][a]);
                        lk *= if (s_nxt >> a) & 1 == 1 { p } else { 1.0 - p };
                    }
                    if lk > best { best = lk; hb = sh; }
                }
                hb
            }
        };
        hs.push(hb);
        let mut s_star = s_cur;
        for (j, &a) in win.h_local.iter().enumerate() {
            if (hb >> j) & 1 == 1 { s_star |= 1 << a; }
        }
        let mut lik = one;
        for &a in &win.e_local {
            let p = p1.p[s_star][a];
            let f = if (s_nxt >> a) & 1 == 1 { p } else { ctx.sub(one, p) };
            lik = ctx.mul(lik, f);
        }
        let gm = ctx.pow_pos(lik, inv_ne);
        let sb = ctx.sub(gm, half);
        let excess = ctx.relu(sb);
        let g = ctx.scale(excess, 2.0);
        acc = ctx.add(acc, g);
    }
    (ctx.scale(acc, 1.0 / steps.len() as f64), hs)
}
pub fn g_e_steps_f64(p1: &P1<f64>, win: &Window, steps: &[(usize, usize)])
    -> Vec<(usize, usize, usize, f64)>
{
    let mut out = Vec::with_capacity(steps.len());
    let inv_ne = 1.0 / win.n_e().max(1) as f64;
    for &(sc, sn) in steps {
        let mut best = f64::NEG_INFINITY;
        let mut hb = 0usize;
        for sh in 0..(1usize << win.n_h()) {
            let mut s = sc;
            for (j, &a) in win.h_local.iter().enumerate() {
                if (sh >> j) & 1 == 1 { s |= 1 << a; }
            }
            let mut lk = 1.0f64;
            for &a in &win.e_local {
                let p = p1.p[s][a];
                lk *= if (sn >> a) & 1 == 1 { p } else { 1.0 - p };
            }
            if lk > best { best = lk; hb = sh; }
        }
        let mut s = sc;
        for (j, &a) in win.h_local.iter().enumerate() {
            if (hb >> j) & 1 == 1 { s |= 1 << a; }
        }
        let mut lk = 1.0f64;
        for &a in &win.e_local {
            let p = p1.p[s][a];
            lk *= if (sn >> a) & 1 == 1 { p } else { 1.0 - p };
        }
        let gm = (lk.max(1e-30).ln() * inv_ne).clamp(-80.0, 80.0).exp();
        out.push((sc, sn, hb, 2.0 * (gm - 0.5).max(0.0)));
    }
    out
}