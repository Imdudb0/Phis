use std::collections::HashMap;
use crate::autodiff::{Rng64, Tape, Var};
use crate::calc::{Calc, F64, OnTape};
use crate::iit::{phi22, phi_s, MechTrace, SysTrace};
use crate::veracity::{
    activations, envelopes, fork, observe, relational_residual, truth, veracity_factor,
    veracity_residual,
    Cause, Eff, Envelopes, Obs, RelResidual, Support, Truth,
};
use crate::windows::{
    apply_transform, background, build_window_tpm, g_e_seq, redundant_e, sample_windows,
    Background, SamplerCfg, Transform, WinKind, Window,
};
#[derive(Clone, Debug)]
pub struct Jv2Config {
    pub tau_temp: f64,
    pub lambda_rel: f64,
    pub sampler: SamplerCfg,
    pub lambda_front: f64,
    pub shared_windows: bool,
    pub force_full_eval: bool,
    pub lambda_ver: f64, 
}
impl Default for Jv2Config {
    fn default() -> Self {
        Jv2Config {
            tau_temp: 0.70,
            lambda_rel: 1.0,
            sampler: SamplerCfg::default(),
            lambda_front: 0.25,
            shared_windows: true,
            force_full_eval: false,
            lambda_ver: 1.0
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage { Ver, Ge, PhiS, Phi22, Full }
impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Stage::Ver => "V", Stage::Ge => "G_E+",
            Stage::PhiS => "phi_s", Stage::Phi22 => "Phi22", Stage::Full => "-",
        }
    }
}
pub struct Prepared<V> {
    pub sup: Support,
    pub env: Envelopes<V>,
    pub tr: Truth<V>,
    pub obs: Obs<V>,
    pub bg: Background<V>,
    pub rel: RelResidual<V>,
    pub fk: Vec<V>,
    pub windows: Vec<Window>,
    pub r_ver: V,
}
pub fn prepare<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff<C::V>,
    cfg: &Jv2Config,
    rng: &mut Rng64,
) -> Prepared<C::V> {
    let sup = Support::from_k(ctx, &cause.k);
    let env = envelopes(ctx, cause, eff, &sup);
    let tr = truth(ctx, cause, eff, &env, &sup);
    let obs = observe(ctx, cause, eff, &tr, cfg.tau_temp, &sup);
    let a = activations(ctx, &obs, cause.m_e);
    let fk = fork(ctx, cause, &a, cfg.tau_temp);
    let bg = background(ctx, cause, eff, &obs, cfg.tau_temp);
    let rel = relational_residual(ctx, cause, eff, &env, &tr);
    let r_ver = veracity_residual(ctx, cause, &tr);
    let windows = sample_windows(ctx, cause, &env, &tr, &rel.miss_e, &fk, &cfg.sampler, rng);
    Prepared { sup, env, tr, obs, bg, rel, fk, windows, r_ver }
}
pub struct LocalSlice<V> {
    pub kl: Vec<Vec<V>>,
    pub bl: Vec<V>,
    pub bl_dep: Vec<V>,
    pub a_local: Vec<V>,
    pub tau: Vec<Vec<V>>,
    pub s_obs_bits: usize,
    pub steps: Vec<(usize, usize)>,   // NOUVEAU — discret, hors flatten_slice
}
pub fn local_slice<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff<C::V>,
    win: &Window,
    p: &Prepared<C::V>,
) -> LocalSlice<C::V> {
    let n = win.n();
    let mut kl = vec![vec![ctx.cst(0.0); n]; n];
    let mut tau = vec![vec![ctx.cst(0.0); n]; n];
    let mut bl = vec![ctx.cst(0.0); n];
    let mut bl_dep = vec![ctx.cst(0.0); n];
    let mut a_local = vec![ctx.cst(0.0); n];
    for (a, &gi) in win.nodes.iter().enumerate() {
        a_local[a] = p.bg.a[gi];
        let mut acc = p.bg.b_tilde[gi];
        let mut acc_d = p.bg.b_tilde_dep[gi];
        for (b, &gj) in win.nodes.iter().enumerate() {
            let k = cause.k[gi][gj];
            kl[a][b] = k;
            tau[a][b] = p.tr.tau[gi][gj];
            let t = ctx.mul(k, p.bg.a[gj]);
            acc = ctx.sub(acc, t);
            acc_d = ctx.sub(acc_d, t);
        }
        bl[a] = acc;
        bl_dep[a] = acc_d;
    }
    let mut s_obs_bits = 0usize;
    for &a in &win.e_local {
        if p.obs.s_obs[win.nodes[a]] { s_obs_bits |= 1 << a; }
    }
    let l_eff = win.e_local.iter()
        .map(|&a| cause.p_end[win.nodes[a]].len())
        .min().unwrap_or(0).min(eff.l);
    let mut steps: Vec<(usize, usize)> = Vec::new();
    for i in 0..l_eff.saturating_sub(1) {
        if !eff.adj[i] { continue; }
        let mut sc = 0usize;
        let mut sn = 0usize;
        for &a in &win.e_local {
            let row = &cause.p_end[win.nodes[a]];
            if ctx.val(row[i])     > 0.5 { sc |= 1 << a; }
            if ctx.val(row[i + 1]) > 0.5 { sn |= 1 << a; }
        }
        if sc != 0 { steps.push((sc, sn)); }
    }
    LocalSlice { kl, bl, bl_dep, a_local, tau, s_obs_bits, steps }
}
pub fn transforms_for<C: Calc>(ctx: &mut C, win: &Window, env: &Envelopes<C::V>) -> Vec<Transform> {
    vec![
        Transform::Id,
        Transform::Ref { sign: 1.0 },
        Transform::Ref { sign: -1.0 },
        Transform::Dep,
        Transform::Abs { local: redundant_e(ctx, win, env) },
    ]
}
#[derive(Clone)]
pub struct TransformTrace {
    pub t: Transform,
    pub value: f64,
    pub ver: f64,
    pub ge: f64,
    pub ge_h: Vec<usize>,     // NOUVEAU — h* par pas, gelé pour le rejeu
    pub phis: Option<f64>,
    pub phi22: Option<f64>,
    pub live_mech: usize,
    pub killed: Stage,
    pub dead_factor: bool,
    pub h_star: usize,
    pub s_star: usize,
    pub sys: Option<SysTrace>,
    pub mech: Option<Vec<MechTrace>>,
}
#[derive(Clone)]
pub struct WindowTrace {
    pub per_t: Vec<TransformTrace>,
    pub winner: usize,
    pub value: f64,
}
#[inline]
fn combine<C: Calc>(ctx: &mut C, ver: C::V, ge: C::V, ps: C::V, p22: C::V) -> C::V {
    let lo = ctx.mul(ver, ge);
    let hi = ctx.mul(ps, p22);
    ctx.mul(lo, hi)
}
pub fn search_window(
    win: &Window,
    sl: &LocalSlice<f64>,
    transforms: &[Transform],
    cfg: &Jv2Config,
) -> WindowTrace {
    let mut ctx = F64;
    let mut per_t: Vec<TransformTrace> = Vec::with_capacity(transforms.len());
    let mut best = f64::INFINITY;
    let mut winner = 0usize;
    for (i, &t) in transforms.iter().enumerate() {
        let (k2, b2) = apply_transform(&mut ctx, win, &sl.kl, &sl.bl, &sl.bl_dep, &sl.a_local, t);
        let ver = veracity_factor(&mut ctx, &sl.tau, &k2);
        let mut tt = TransformTrace {
            t, value: 0.0, ver, ge: 0.0, ge_h: Vec::new(), phis: None, phi22: None,
            live_mech: 0, killed: Stage::Ver, dead_factor: false,
            h_star: 0, s_star: 0, sys: None, mech: None,
        };
        let wt = build_window_tpm(&mut ctx, win, sl.s_obs_bits, &k2, &b2, cfg.tau_temp, None);
        tt.h_star = wt.h_star;
        tt.s_star = wt.s_star;
        let (ge, ge_h) = g_e_seq(&mut ctx, &wt.p1, win, &sl.steps, None);
        tt.ge = ge;
        tt.ge_h = ge_h;
        // G_E signé ne tue plus structurellement : phi_s est toujours nécessaire.
        let (ps, st) = phi_s(&mut ctx, &wt.p1, wt.s_star, None);
        tt.phis = Some(ps);
        tt.sys = Some(st);
        tt.killed = Stage::PhiS;
        let mut dead = ps == 0.0;
        if !dead || cfg.force_full_eval {
            let (p22, mt) = phi22(&mut ctx, &wt.p1, wt.s_star, None);
            tt.live_mech = mt.iter().filter(|m| !m.dead).count();
            tt.phi22 = Some(p22);
            tt.mech = Some(mt);
            if p22 == 0.0 { dead = true; tt.killed = Stage::Phi22; }
        }
        tt.dead_factor = dead;
        tt.value = combine(&mut ctx, ver, tt.ge, tt.phis.unwrap_or(0.0), tt.phi22.unwrap_or(0.0));
        if !dead { tt.killed = Stage::Full; }
        // à égalité exacte, préférer un gagnant non structurellement mort :
        // sinon Danskin sélectionne un sous-gradient nul alors qu'il en existe un vivant.
        let better = tt.value < best
            || (i > 0 && tt.value == best && !tt.dead_factor && per_t[winner].dead_factor);
        if better { best = tt.value; winner = i; }
        per_t.push(tt);
        // PAS de break à 0 : les valeurs signées peuvent être négatives.
    }
    WindowTrace { per_t, winner, value: best }
}
pub fn replay_window<C: Calc>(
    ctx: &mut C,
    win: &Window,
    sl: &LocalSlice<C::V>,
    tr: &TransformTrace,
    cfg: &Jv2Config,
) -> C::V {
    if tr.dead_factor && !cfg.force_full_eval {
        return ctx.cst(0.0); 
    }
    let (k2, b2) = apply_transform(ctx, win, &sl.kl, &sl.bl, &sl.bl_dep, &sl.a_local, tr.t);
    let ver = veracity_factor(ctx, &sl.tau, &k2);
    let wt = build_window_tpm(ctx, win, sl.s_obs_bits, &k2, &b2, cfg.tau_temp, Some(tr.h_star));
    let (ge, _) = g_e_seq(ctx, &wt.p1, win, &sl.steps, Some(&tr.ge_h));
    let (ps, _) = phi_s(ctx, &wt.p1, wt.s_star, tr.sys.as_ref());
    let (p22, _) = phi22(ctx, &wt.p1, wt.s_star, tr.mech.as_deref());
    combine(ctx, ver, ge, ps, p22)
}
#[derive(Clone, Debug)]
pub struct WindowReport {
    pub nodes: Vec<usize>,
    pub kind: WinKind,
    pub n_e: usize,
    pub n_obs_on: usize,
    pub value: f64,
    pub worst: Transform,
    pub ver: f64,
    pub ge: f64,
    pub phis: f64,
    pub phi22: f64,
    pub live_mech: usize,
    pub killed: Stage,
    pub cut_a_mask: usize,
    pub cut_type: usize,
    pub per_t: Vec<(Transform, f64)>,
}
#[derive(Clone, Debug)]
pub struct Jv2Report {
    pub phi_mean: f64,
    pub r_rel: f64,
    pub r_adj: f64,
    pub r_eq: f64,
    pub j: f64,
    pub n_windows: usize,
    pub n_dead: usize,
    pub n_underflow: usize,
    pub obs_on_frac: f64,
    pub live_mech_mean: f64,
    pub ver_mean: f64,
    pub ge_mean: f64,
    pub phis_mean: f64,
    pub phi22_mean: f64,
    pub kill_hist: [usize; 4],
    pub windows: Vec<WindowReport>,
    pub r_ver: f64,
}
fn window_report(win: &Window, sl: &LocalSlice<f64>, wt: &WindowTrace) -> WindowReport {
    let w = &wt.per_t[wt.winner];
    let n_obs_on = win.e_local.iter().filter(|&&a| (sl.s_obs_bits >> a) & 1 == 1).count();
    let (a_mask, ct) = w.sys.as_ref().map(|s| (s.a_mask, s.cut_type)).unwrap_or((0, 0));
    WindowReport {
        nodes: win.nodes.clone(),
        kind: win.kind,
        n_e: win.n_e(),
        n_obs_on,
        value: wt.value,
        worst: w.t,
        ver: w.ver,
        ge: w.ge,
        phis: w.phis.unwrap_or(f64::NAN),
        phi22: w.phi22.unwrap_or(f64::NAN),
        live_mech: w.live_mech,
        killed: w.killed,
        cut_a_mask: a_mask,
        cut_type: ct,
        per_t: wt.per_t.iter().map(|t| (t.t, t.value)).collect(),
    }
}
#[inline]
fn accumulate(vals: impl Iterator<Item = f64>) -> f64 {
    let mut acc = 0.0f64;
    for v in vals { acc += v; }
    acc
}
#[inline]
fn mean_of(sum: f64, n: usize) -> f64 {
    sum * (1.0 / n.max(1) as f64)
}
fn finite_mean(vals: impl Iterator<Item = f64>) -> f64 {
    let mut s = 0.0f64;
    let mut n = 0usize;
    for v in vals {
        if v.is_finite() { s += v; n += 1; }
    }
    if n == 0 { 0.0 } else { s * (1.0 / n as f64) }
}
#[inline]
fn kill_bucket(r: &WindowReport) -> Option<usize> {
    if r.phis == 0.0 { Some(2) }
    else if r.phi22 == 0.0 { Some(3) }
    else if r.ge <= 0.0 { Some(1) }
    else { None }
}
fn summarize(
    reps: Vec<WindowReport>,
    r: (f64, f64, f64),   
    r_ver: f64,
    lambda_rel: f64,
    lambda_ver: f64
) -> Jv2Report {
    let nw = reps.len();
    let phi_sum = accumulate(reps.iter().map(|w| w.value));
    let phi_mean = mean_of(phi_sum, nw);
    let mut kill_hist = [0usize; 4];
    let mut n_underflow = 0usize;
    let mut n_dead = 0usize;
    for w in &reps {
        let structural = w.phis == 0.0 || w.phi22 == 0.0;
        if structural { n_dead += 1; }
        else if w.value == 0.0 { n_underflow += 1; }
        if let Some(i) = kill_bucket(w) { kill_hist[i] += 1; }
    }
    let obs_on: usize = reps.iter().map(|w| w.n_obs_on).sum();
    let obs_tot: usize = reps.iter().map(|w| w.n_e).sum();
    let live_mech_mean = finite_mean(
        reps.iter().filter(|w| w.phi22.is_finite()).map(|w| w.live_mech as f64)
    );
    Jv2Report {
        phi_mean,
        r_rel: r.0,
        r_adj: r.1,
        r_eq: r.2,
        j: phi_mean - lambda_rel * r.0 - lambda_ver * r_ver,
        r_ver,
        n_windows: nw,
        n_dead,
        n_underflow,
        obs_on_frac: if obs_tot > 0 { obs_on as f64 / obs_tot as f64 } else { 0.0 },
        live_mech_mean,
        ver_mean:   finite_mean(reps.iter().map(|w| w.ver)),
        ge_mean:    finite_mean(reps.iter().map(|w| w.ge)),
        phis_mean:  finite_mean(reps.iter().map(|w| w.phis)),
        phi22_mean: finite_mean(reps.iter().map(|w| w.phi22)),
        kill_hist,
        windows: reps,
    }
}
pub fn eval_cause_f64(
    cause: &Cause<f64>,
    eff: &Eff<f64>,
    cfg: &Jv2Config,
    seed: u64,
    shared: Option<&[Window]>,
) -> (f64, Jv2Report) {
    let mut ctx = F64;
    let mut rng = Rng64::new(seed);
    let mut prep = prepare(&mut ctx, cause, eff, cfg, &mut rng);
    if let Some(w) = shared { prep.windows = w.to_vec(); }
    let mut reps = Vec::with_capacity(prep.windows.len());
    for win in &prep.windows {
        let sl = local_slice(&mut ctx, cause, eff, win, &prep);
        let ts = transforms_for(&mut ctx, win, &prep.env);
        let wt = search_window(win, &sl, &ts, cfg);
        reps.push(window_report(win, &sl, &wt));
    }
    let r = (prep.rel.r_rel, prep.rel.r_adj, prep.rel.r_eq);
    let rep = summarize(reps, r, prep.r_ver, cfg.lambda_rel, cfg.lambda_ver);
    (rep.j, rep)
}
pub fn cause_values(tape: &Tape, c: &Cause<Var>) -> Cause<f64> {
    let m = |x: &[Vec<Var>]| -> Vec<Vec<f64>> {
        x.iter().map(|r| r.iter().map(|&v| tape.val(v)).collect()).collect()
    };
    let v = |x: &[Var]| -> Vec<f64> { x.iter().map(|&t| tape.val(t)).collect() };
    Cause {
        m_e: c.m_e, m_h: c.m_h, unit_lens: c.unit_lens.clone(),
        p_start: m(&c.p_start), p_end: m(&c.p_end),
        k: m(&c.k), b_h: v(&c.b_h), z: m(&c.z),
    }
}
pub fn eff_values(tape: &Tape, e: &Eff<Var>) -> Eff<f64> {
    let rows = e.rows
        .iter()
        .map(|r| r.iter().map(|&v| tape.val(v)).collect())
        .collect();
    Eff {
        l: e.l,
        c: e.c,
        n_soft: e.n_soft,
        rows,
        y: e.y.clone(),
        byte_of: e.byte_of.clone(),
        adj: e.adj.clone(),
        class_pos: e.class_pos.clone(),
        class_count: e.class_count.clone(),
        cuts: e.cuts.clone(),
    }
}
fn slice_values(tape: &Tape, s: &LocalSlice<Var>) -> LocalSlice<f64> {
    let m = |x: &[Vec<Var>]| -> Vec<Vec<f64>> {
        x.iter().map(|r| r.iter().map(|&v| tape.val(v)).collect()).collect()
    };
    let v = |x: &[Var]| -> Vec<f64> { x.iter().map(|&t| tape.val(t)).collect() };
    LocalSlice { kl: m(&s.kl), bl: v(&s.bl), bl_dep: v(&s.bl_dep),
             a_local: v(&s.a_local), tau: m(&s.tau),
             s_obs_bits: s.s_obs_bits, steps: s.steps.clone() }
}
#[inline]
fn n_leaves(n: usize) -> usize { 2 * n * n + 3 * n }
fn flatten_slice<V: Copy>(sl: &LocalSlice<V>, n: usize) -> Vec<V> {
    let mut out = Vec::with_capacity(n_leaves(n));
    for r in &sl.kl { out.extend_from_slice(r); }
    out.extend_from_slice(&sl.bl);
    out.extend_from_slice(&sl.bl_dep);
    out.extend_from_slice(&sl.a_local);
    for r in &sl.tau { out.extend_from_slice(r); }
    debug_assert_eq!(out.len(), n_leaves(n));
    out
}
fn parent_leaves(sl: &LocalSlice<Var>, n: usize) -> Vec<Var> { flatten_slice(sl, n) }
fn child_slice(tape: &mut Tape, vals: &[f64], n: usize) -> (LocalSlice<Var>, Vec<Var>) {
    let leaves: Vec<Var> = vals.iter().map(|&x| tape.leaf(x)).collect();
    let mut it = leaves.iter().copied();
    let kl: Vec<Vec<Var>> = (0..n).map(|_| (&mut it).take(n).collect()).collect();
    let bl: Vec<Var> = (&mut it).take(n).collect();
    let bl_dep: Vec<Var> = (&mut it).take(n).collect();
    let a_local: Vec<Var> = (&mut it).take(n).collect();
    let tau: Vec<Vec<Var>> = (0..n).map(|_| (&mut it).take(n).collect()).collect();
    (LocalSlice { kl, bl, bl_dep, a_local, tau, s_obs_bits: 0, steps: Vec::new() }, leaves)
}
fn window_checkpointed(
    parent: &Tape,
    win: &Window,
    sl: &LocalSlice<Var>,
    wt: &WindowTrace,
    cfg: &Jv2Config,
    weight: f64,
    seeds: &mut HashMap<usize, f64>,
) -> f64 {
    let tt = &wt.per_t[wt.winner];
    if tt.dead_factor && !cfg.force_full_eval {
        return wt.value; 
    }
    let n = win.n();
    let p_leaves = parent_leaves(sl, n);
    let vals: Vec<f64> = p_leaves.iter().map(|&v| parent.val(v)).collect();
    let mut child = Tape::with_capacity(1 << 20);
    let (mut csl, c_leaves) = child_slice(&mut child, &vals, n);
    csl.s_obs_bits = sl.s_obs_bits;
    csl.steps = sl.steps.clone();
    let root = {
        let mut ctx = OnTape::new(&mut child);
        replay_window(&mut ctx, win, &csl, tt, cfg)
    };
    let g = child.backward(root);
    for (i, &pv) in p_leaves.iter().enumerate() {
        let gi = g[c_leaves[i].0];
        if gi != 0.0 {
            *seeds.entry(pv.0).or_insert(0.0) += weight * gi;
        }
    }
    wt.value
}
#[derive(Clone, Debug)]
pub struct TrajReport {
    pub times: Vec<usize>,
    pub weights: Vec<f64>,
    pub ck: Vec<Jv2Report>,
    pub phi_records: Vec<f64>,
    pub res_records: Vec<f64>,
    pub frontier_flags: Vec<bool>,
    pub frontier_bonus: f64,
    pub j_weighted: f64,
    pub j_total: f64,
}
fn increasing_weights(k: usize) -> Vec<f64> {
    let tot = (k * (k + 1)) as f64 / 2.0;
    (1..=k).map(|i| i as f64 / tot).collect()
}
type CkCache = (Vec<Window>, Vec<LocalSlice<Var>>, Vec<WindowTrace>);
pub fn eval_trajectory_tape(
    parent: &mut Tape,
    causes: &[Cause<Var>],
    times: &[usize],
    eff: &Eff<Var>,
    cfg: &Jv2Config,
    seed: u64,
) -> (Var, TrajReport) {
    assert_eq!(causes.len(), times.len());
    let k = causes.len();
    assert!(k >= 1);
    let omega = increasing_weights(k);
    let shared: Option<Vec<Window>> = if cfg.shared_windows && k > 1 {
        let last = cause_values(parent, &causes[k - 1]);
        let eff_f = eff_values(parent, eff);
        let mut c = F64;
        let mut r = Rng64::new(seed);
        Some(prepare(&mut c, &last, &eff_f, cfg, &mut r).windows)
    } else { None };
    let mut cache: Vec<CkCache> = Vec::with_capacity(k);
    let mut ck: Vec<Jv2Report> = Vec::with_capacity(k);
    let mut r_vars: Vec<Var> = Vec::with_capacity(k);
    let mut r_ver_vars: Vec<Var> = Vec::with_capacity(k);
    let mut phi_means: Vec<f64> = Vec::with_capacity(k);
    for (ki, cause) in causes.iter().enumerate() {
        let mut rng = Rng64::new(seed ^ (ki as u64).wrapping_mul(0x9E37_79B9));
        let prep = {
            let mut ctx = OnTape::new(parent);
            prepare(&mut ctx, cause, eff, cfg, &mut rng)
        };
        let wins = match &shared { Some(w) => w.clone(), None => prep.windows.clone() };
        let mut slices = Vec::with_capacity(wins.len());
        let mut traces = Vec::with_capacity(wins.len());
        let mut reps = Vec::with_capacity(wins.len());
        let mut sum = 0.0;
        for win in &wins {
            let sl = {
                let mut ctx = OnTape::new(parent);
                local_slice(&mut ctx, cause, eff, win, &prep)
            };
            let sv = slice_values(parent, &sl);
            let ts = {
                let mut c = F64;
                let env_f = Envelopes::<f64> {
                    start: Vec::new(), end: Vec::new(), all: Vec::new(),
                    mass_end: Vec::new(), mass_all: Vec::new(),
                    hist: prep.env.hist.iter()
                        .map(|r| r.iter().map(|&v| parent.val(v)).collect()).collect(),
                    len: Vec::new(), w_down: Vec::new(), w_up: Vec::new(),
                };
                transforms_for(&mut c, win, &env_f)
            };
            let wt = search_window(win, &sv, &ts, cfg);
            sum += wt.value;
            reps.push(window_report(win, &sv, &wt));
            slices.push(sl);
            traces.push(wt);
        }
        phi_means.push(mean_of(sum, wins.len()));
        r_vars.push(prep.rel.r_rel);
        r_ver_vars.push(prep.r_ver);
        let r = (parent.val(prep.rel.r_rel), parent.val(prep.rel.r_adj), parent.val(prep.rel.r_eq));
        ck.push(summarize(reps, r, parent.val(prep.r_ver), cfg.lambda_rel, cfg.lambda_ver));
        cache.push((wins, slices, traces));
    }
    let mut phi_rec = phi_means[0];
    let mut res_rec = ck[0].r_rel;
    let mut phi_records = vec![phi_rec];
    let mut res_records = vec![res_rec];
    let mut flags = vec![false];           
    let mut a_coef = vec![0.0f64; k];      
    let mut b_coef = vec![0.0f64; k];      
    let mut bonus = 0.0f64;
    for ki in 1..k {
        let a = (phi_means[ki] - phi_rec).max(0.0);
        let b = (res_rec - ck[ki].r_rel).max(0.0);
        a_coef[ki] = a;
        b_coef[ki] = b;
        let both = a > 0.0 && b > 0.0;     
        flags.push(both);
        if both { bonus += cfg.lambda_front * a * b; }
        phi_rec = phi_rec.max(phi_means[ki]);
        res_rec = res_rec.min(ck[ki].r_rel);
        phi_records.push(phi_rec);
        res_records.push(res_rec);
    }
    let mut seeds: HashMap<usize, f64> = HashMap::new();
    for ki in 0..k {
        let (wins, slices, traces) = &cache[ki];
        let nw = wins.len().max(1) as f64;
        let extra = if a_coef[ki] > 0.0 { cfg.lambda_front * b_coef[ki] } else { 0.0 };
        let weight = (omega[ki] + extra) / nw;
        for (wi, win) in wins.iter().enumerate() {
            window_checkpointed(parent, win, &slices[wi], &traces[wi], cfg, weight, &mut seeds);
        }
    }
    let mut j = parent.constant(0.0);
    let mut j_weighted = 0.0;
    for ki in 0..k {
        let phi_c = parent.constant(phi_means[ki]);
        let lr = parent.scale(r_vars[ki], cfg.lambda_rel);
        let lv = parent.scale(r_ver_vars[ki], cfg.lambda_ver);
        let pr = parent.sub(phi_c, lr);
        let term = parent.sub(pr, lv);
        let w = parent.scale(term, omega[ki]);
        j = parent.add(j, w);
        j_weighted += omega[ki] * (phi_means[ki] - cfg.lambda_rel * ck[ki].r_rel - cfg.lambda_ver * ck[ki].r_ver);
        if a_coef[ki] > 0.0 {                     
            let prev = parent.constant(res_records[ki - 1]);
            let gap = parent.sub(prev, r_vars[ki]);
            let pos = parent.relu(gap);
            let t = parent.scale(pos, cfg.lambda_front * a_coef[ki]);
            j = parent.add(j, t);
        }
    }
    let mut inj: Vec<(usize, f64)> = seeds.iter().map(|(&i, &g)| (i, g)).collect();
    inj.sort_unstable_by_key(|&(i, _)| i);   
    for (vid, g) in inj {
        if g == 0.0 { continue; }
        let v = Var(vid);
        let d = parent.detach(v);
        let diff = parent.sub(v, d);
        let term = parent.scale(diff, g);
        j = parent.add(j, term);
    }
    (j, TrajReport {
        times: times.to_vec(), weights: omega, ck,
        phi_records, res_records, frontier_flags: flags,
        frontier_bonus: bonus, j_weighted, j_total: j_weighted + bonus,
    })
}
fn pavage_of(cause: &Cause<f64>) -> Cause<f64> {
    let m = cause.m();
    Cause {
        m_e: cause.m_e, m_h: cause.m_h,
        unit_lens: cause.unit_lens.clone(),
        p_start: cause.p_start.clone(), p_end: cause.p_end.clone(),
        k: vec![vec![0.0; m]; m],
        b_h: vec![0.0; cause.m_h],
        z: cause.z.clone(),
    }
}
pub fn test_shortcircuit_exact(
    cause: &Cause<f64>,
    eff: &Eff<f64>,
    cfg: &Jv2Config,
) -> Result<(), String> {
    let mut full = cfg.clone();
    full.force_full_eval = true;
    let candidates = [cause.clone(), pavage_of(cause)];
    let mut n_checked = 0usize;
    let mut n_underflow = 0usize;
    for (ci, cand) in candidates.iter().enumerate() {
        let mut c = F64;
        let mut rng = Rng64::new(0x5EED);
        let prep = prepare(&mut c, cand, eff, cfg, &mut rng);
        for win in &prep.windows {
            let n = win.n();
            let sl = local_slice(&mut c, cand, eff, win, &prep);
            let ts = transforms_for(&mut c, win, &prep.env);
            let wt = search_window(win, &sl, &ts, &full);
            for tt in &wt.per_t {
                if tt.value == 0.0 && !tt.dead_factor { n_underflow += 1; continue; }
                if !tt.dead_factor { continue; }
                let vals = flatten_slice(&sl, n);
                let mut tape = Tape::with_capacity(1 << 20);
                let (mut csl, leaves) = child_slice(&mut tape, &vals, n);
                csl.s_obs_bits = sl.s_obs_bits;
                csl.steps = sl.steps.clone();
                let root = {
                    let mut ctx = OnTape::new(&mut tape);
                    replay_window(&mut ctx, win, &csl, tt, &full)
                };
                let g = tape.backward(root);
                let mx = leaves.iter().map(|&v| g[v.0].abs()).fold(0.0f64, f64::max);
                let rv = tape.val(root);
                if rv != 0.0 || mx != 0.0 {
                    return Err(format!(
                        "T2 INVALIDE [cand={} win={:?} T={:?}] val={:.3e} |g|={:.3e} \
                         (facteurs: V={:.3e} G={:.3e} phis={:?} phi22={:?})",
                        ci, win.nodes, tt.t, rv, mx, tt.ver, tt.ge, tt.phis, tt.phi22
                    ));
                }
                n_checked += 1;
            }
        }
    }
    if n_checked == 0 {
        return Err("T2 VACUOUS : aucune transformation morte testée, même sur le pavage K=0. \
                    Le fenêtrage ou le court-circuit amont est cassé.".to_string());
    }
    println!(
        "  [PASS] T2 : {} transformations mortes, valeur et gradient EXACTEMENT nuls \
                 ({} sous-versements f64 non court-circuités).",
        n_checked, n_underflow
    );
    Ok(())
}
fn slice_read<C: Calc>(ctx: &C, s: &LocalSlice<C::V>) -> LocalSlice<f64> {
    let m = |x: &[Vec<C::V>]| -> Vec<Vec<f64>> {
        x.iter().map(|r| r.iter().map(|&v| ctx.val(v)).collect()).collect()
    };
    let v = |x: &[C::V]| -> Vec<f64> { x.iter().map(|&t| ctx.val(t)).collect() };
    LocalSlice { kl: m(&s.kl), bl: v(&s.bl), bl_dep: v(&s.bl_dep),
             a_local: v(&s.a_local), tau: m(&s.tau),
             s_obs_bits: s.s_obs_bits, steps: s.steps.clone() }
}
pub fn eval_on_windows<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff<C::V>,
    cfg: &Jv2Config,
    seed: u64,
    shared: Option<&[Window]>,
) -> (C::V, Jv2Report) {
    let mut rng = Rng64::new(seed);
    let mut prep = prepare(ctx, cause, eff, cfg, &mut rng);
    if let Some(w) = shared { prep.windows = w.to_vec(); }
    let mut reps = Vec::with_capacity(prep.windows.len());
    let mut acc = ctx.cst(0.0);
    for win in &prep.windows {
        let sl = local_slice(ctx, cause, eff, win, &prep);
        let sv = slice_read(ctx, &sl);
        let ts = transforms_for(ctx, win, &prep.env);
        let wt = search_window(win, &sv, &ts, cfg);
        let v = replay_window(ctx, win, &sl, &wt.per_t[wt.winner], cfg);
        acc = ctx.add(acc, v);
        reps.push(window_report(win, &sv, &wt));
    }
    let nw = prep.windows.len();
    let mean = ctx.scale(acc, 1.0 / nw.max(1) as f64);
    let r = (ctx.val(prep.rel.r_rel), ctx.val(prep.rel.r_adj), ctx.val(prep.rel.r_eq));
    let rep = summarize(reps, r, ctx.val(prep.r_ver), cfg.lambda_rel, cfg.lambda_ver);
    debug_assert_eq!(ctx.val(mean), rep.phi_mean,
        "forward et rejeu ne calculent pas la meme fonction flottante");
    (mean, rep)
}
pub fn diagnose_windows(cause: &Cause<f64>, eff: &Eff<f64>, cfg: &Jv2Config, seed: u64) {
    let mut full = cfg.clone();
    full.force_full_eval = true;
    let mut c = F64;
    let mut rng = Rng64::new(seed);
    let prep = prepare(&mut c, cause, eff, &full, &mut rng);
    println!("  [D1] fenêtres={}  R_rel={:.4}  (5 transformations évaluées partout)",
             prep.windows.len(), prep.rel.r_rel);
    for win in &prep.windows {
        let sl = local_slice(&mut c, cause, eff, win, &prep);
        let n = win.n();
        let n_on = win.e_local.iter().filter(|&&a| (sl.s_obs_bits >> a) & 1 == 1).count();
        let mut dom = 0.0;
        for a in 0..n {
            let mut internal = 0.0;
            for b in 0..n {
                if b == a { continue; }
                internal += (sl.kl[a][b] * sl.a_local[b]).abs();
            }
            let bg = sl.bl[a].abs();
            dom += bg / (bg + internal + 1e-12);
        }

        let n_src = (0..n).filter(|&a| {
            !(0..n).any(|b| b != a && sl.kl[a][b] != 0.0)
        }).count();
        let n_sink = (0..n).filter(|&a| {
            !(0..n).any(|b| b != a && sl.kl[b][a] != 0.0)
        }).count();
        println!("       obs_on={}/{}  dom_fond={:.2}  sources={} puits={}",
                 n_on, win.n_e(), dom / n as f64, n_src, n_sink);

        let mut dom = 0.0;
        let mut bmax = 0.0f64;
        for a in 0..n {
            let mut internal = 0.0;
            for b in 0..n {
                if b == a { continue; }
                internal += (sl.kl[a][b] * sl.a_local[b]).abs();
            }
            let bg = sl.bl[a].abs();
            dom += bg / (bg + internal + 1e-12);
            bmax = bmax.max(bg);
        }
        let (k2, b2) = apply_transform(&mut c, win, &sl.kl, &sl.bl, &sl.bl_dep,
                                      &sl.a_local, Transform::Id);
        let wt = build_window_tpm(&mut c, win, sl.s_obs_bits, &k2, &b2, full.tau_temp, None);
        let n_sat = (0..n).filter(|&a| {
            let p = wt.p1.p[wt.s_star][a];
            p > 0.99 || p < 0.01
        }).count();
        println!("       fond: dom={:.2} |b~|max={:.2} saturés={}/{} pas={}",
         dom / n as f64, bmax, n_sat, n, sl.steps.len());
let det = crate::windows::g_e_steps_f64(&wt.p1, win, &sl.steps);
let pv: Vec<String> = det.iter().take(4)
    .map(|&(sc, sn, h, g)| format!("{:b}->{:b}/h{:b}:{:.3}", sc, sn, h, g))
    .collect();
println!("       G_seq Id : pas={} [{}]", det.len(), pv.join(" "));
        let ts = transforms_for(&mut c, win, &prep.env);
        let wt = search_window(win, &sl, &ts, &full);

        for tt in &wt.per_t {
            let (pc, pe, na, nb) = tt.sys.as_ref()
                .map(|s| (s.phi_c, s.phi_e, s.na, s.nb))
                .unwrap_or((f64::NAN, f64::NAN, 0, 0));
            println!("       {:?} {:?} | {:?} V={:.3e} G={:+.3e} ps={:.3e} p22={:.3e} val={:+.3e} {} | MIP na={} nb={} pc={:.2e} pe={:.2e}",
                win.kind, win.nodes, tt.t, tt.ver, tt.ge,
                tt.phis.unwrap_or(f64::NAN), tt.phi22.unwrap_or(f64::NAN),
                tt.value, if tt.dead_factor { tt.killed.label() } else { "vivant" }, na, nb, pc, pe);
        }
        println!("       -> min_T = {:+.3e}  gagnant {:?}", wt.value, wt.per_t[wt.winner].t);
    }
}