//! J_v2 : la formule verrouillée, évaluée exactement sur la cause sculptée.
//!
//!   phi#(S,E) = min_{T ∈ {Id, Ref+, Ref-, Dep, Abs}}
//!                 V(T(S),E) · G_E^+(s*;T(S)) · phi~_s(s*;T(S)) · Phi^(2,2)(s*;T(S))
//!   J_v2(H,E) = E_S[phi#(S,E)] - lambda_rel · R_rel(H,E)
//!   J_traj    = sum_k omega_k · J_v2(H(t_k),E) + bonus de frontière monotone
//!
//! ---------------------------------------------------------------------------
//! LEMME DE COURT-CIRCUIT (utilisé partout, vérifié par le test permanent T2)
//! ---------------------------------------------------------------------------
//! Les quatre facteurs sont >= 0. Si le produit vaut exactement 0.0 en f64,
//! alors son gradient est exactement nul :
//!   V     = exp(-beta·Sigma) avec |beta·Sigma| <= 80 (clamp) => V >= 1.8e-35 > 0,
//!           V ne peut donc jamais être le facteur nul ;
//!   G_E^+ = 2·relu(gm - 1/2) : nul ssi ReLU mort => d/dtheta = 0 ;
//!   phi~_s = min_theta min(phi_c,phi_e)/N, phi_m = p*·relu(log2(p*/p_cut)).
//!           p* >= sigma(-48)^10 ~ 1e-210 > 0 (budget L1 + tau > 0), donc nul
//!           ssi ReLU mort => d/dtheta = 0 ;
//!   Phi22 = somme de termes >= 0, nulle ssi tous les mécanismes sont morts,
//!           chacun porté par un ReLU mort => d/dtheta = 0.
//! Produit = A·B·C·D avec un facteur nul ET de dérivée nulle => gradient nul.
//! On retourne donc une constante 0.0 : c'est exact, pas une approximation.
//! /!\ Cette preuve dépend du budget ‖K‖₁ <= w_max_l1 et de tau > 0. Si on
//!     retire la projection L1, il faut la refaire.
//!
//! ---------------------------------------------------------------------------
//! CONVENTIONS FIXÉES ICI (la spec les laisse ouvertes)
//! ---------------------------------------------------------------------------
//! (C10) Politique de fenêtres : `shared_windows = true` par défaut. Les mêmes
//!       sous-ensembles S sont évalués à tous les checkpoints, échantillonnés
//!       sur H(T). Sinon phi_bar(t_k) n'est pas comparable d'un checkpoint à
//!       l'autre et le bonus de frontière mesure du bruit d'échantillonnage.
//!       `false` = fenêtres re-tirées par checkpoint (lecture alternative).
//! (C11) omega_k proportionnel à (k+1), normalisé à somme 1. Croissant, donc
//!       aucun gain à retarder artificiellement la convergence.
//! (C12) Records de frontière (max phi_bar, min R_rel) DÉTACHÉS. Le gradient ne
//!       traverse pas le record : c'est ce qui interdit la moisson par oscillation.
//!
//! ASSUMÉ, non différentiable : s^obs (seuil dur), s*_H (argmax), choix de S,
//! choix de T*, de la coupe MIP, du purview et de la partition. Sous-gradient
//! de Danskin sur la branche gagnante, rejoué sur tape.

use std::collections::HashMap;

use crate::autodiff::{Rng64, Tape, Var};
use crate::calc::{Calc, F64, OnTape};
use crate::iit::{build_p1, phi22, phi_s, MechTrace, SysTrace};
use crate::veracity::{
    activations, envelopes, fork, observe, relational_residual, truth, veracity_factor,
    Cause, Eff, Envelopes, Obs, RelResidual, Truth,
};
use crate::windows::{
    apply_transform, background, build_window_tpm, g_e_plus, redundant_e, sample_windows,
    Background, SamplerCfg, Transform, WinKind, Window,
};

// ===========================================================================
// configuration
// ===========================================================================

#[derive(Clone, Debug)]
pub struct Jv2Config {
    pub tau_temp: f64,
    pub lambda_rel: f64,
    pub sampler: SamplerCfg,
    /// lambda_front : bonus couplé (record de phi ET record de résidu).
    pub lambda_front: f64,
    pub shared_windows: bool,
    /// Diagnostic : désactive tout court-circuit. Même valeur, même gradient,
    /// beaucoup plus lent. Sert au test T2 et aux runs d'audit.
    pub force_full_eval: bool,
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

// ===========================================================================
// état partagé d'un checkpoint (calculé une seule fois, sur la tape parente)
// ===========================================================================

pub struct Prepared<V> {
    pub env: Envelopes<V>,
    pub tr: Truth<V>,
    pub obs: Obs<V>,
    pub bg: Background<V>,
    pub rel: RelResidual<V>,
    pub fk: Vec<V>,
    pub windows: Vec<Window>,
}

pub fn prepare<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff,
    cfg: &Jv2Config,
    rng: &mut Rng64,
) -> Prepared<C::V> {
    let env = envelopes(ctx, cause, eff);
    let tr = truth(ctx, cause, eff, &env);
    let obs = observe(ctx, cause, eff, &tr, cfg.tau_temp);
    let a = activations(ctx, &obs, cause.m_e);
    let fk = fork(ctx, cause, &a, cfg.tau_temp);
    let bg = background(ctx, cause, eff, &obs, cfg.tau_temp);
    let rel = relational_residual(ctx, cause, eff, &env, &tr);
    let windows = sample_windows(ctx, cause, &env, &tr, &rel.miss_e, &fk, &cfg.sampler, rng);
    Prepared { env, tr, obs, bg, rel, fk, windows }
}

/// Tout ce dont une fenêtre a besoin, extrait en indices locaux.
/// C'est aussi la liste des FEUILLES de la tape enfant (§4).
pub struct LocalSlice<V> {
    pub kl: Vec<Vec<V>>,      // n x n
    pub bl: Vec<V>,           // n
    pub bl_dep: Vec<V>,       // n  (C6)
    pub a_local: Vec<V>,      // n
    pub tau: Vec<Vec<V>>,     // n x n
    pub s_obs_bits: usize,    // seuil dur, constant
}

pub fn local_slice<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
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
    LocalSlice { kl, bl, bl_dep, a_local, tau, s_obs_bits }
}

/// Les 5 transformations. Le choix du nœud redondant pour Abs est discret,
/// décidé ici (forward) et rejoué tel quel.
pub fn transforms_for<C: Calc>(ctx: &mut C, win: &Window, tr: &Truth<C::V>) -> Vec<Transform> {
    vec![
        Transform::Id,
        Transform::Ref { sign: 1.0 },
        Transform::Ref { sign: -1.0 },
        Transform::Dep,
        Transform::Abs { local: redundant_e(ctx, win, tr) },
    ]
}

// ===========================================================================
// recherche exacte (f64) : toutes les coupures, tous les purviews, toutes les T
// ===========================================================================

#[derive(Clone)]
pub struct TransformTrace {
    pub t: Transform,
    pub value: f64,
    pub ver: f64,
    pub ge: f64,
    pub phis: Option<f64>,
    pub phi22: Option<f64>,
    pub live_mech: usize,
    pub killed: Stage,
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
        let (k2, b2) = apply_transform(
            &mut ctx, win, &sl.kl, &sl.bl, &sl.bl_dep, &sl.a_local, t,
        );
        let ver = veracity_factor(&mut ctx, &sl.tau, &k2);

        let mut tt = TransformTrace {
            t, value: 0.0, ver, ge: 0.0, phis: None, phi22: None,
            live_mech: 0, killed: Stage::Ver, h_star: 0, s_star: 0,
            sys: None, mech: None,
        };

        // ordre des facteurs = ordre de coût croissant : V (n²) -> G_E+ (n)
        // -> phi_s (~23 M) -> Phi22 (~14 M). Court-circuit exact dès qu'un
        // facteur est nul (lemme en tête de fichier).
        if ver > 0.0 || cfg.force_full_eval {
            let wt = build_window_tpm(
                &mut ctx, win, sl.s_obs_bits, &k2, &b2, cfg.tau_temp, None,
            );
            tt.h_star = wt.h_star;
            tt.s_star = wt.s_star;
            tt.ge = g_e_plus(&mut ctx, &wt.p1, wt.s_star, sl.s_obs_bits, win);
            tt.killed = Stage::Ge;

            if tt.ge > 0.0 || cfg.force_full_eval {
                let (ps, st) = phi_s(&mut ctx, &wt.p1, wt.s_star, None);
                tt.phis = Some(ps);
                tt.sys = Some(st);
                tt.killed = Stage::PhiS;

                if ps > 0.0 || cfg.force_full_eval {
                    let (p22, mt) = phi22(&mut ctx, &wt.p1, wt.s_star, None);
                    tt.live_mech = mt.iter().filter(|m| !m.dead).count();
                    tt.phi22 = Some(p22);
                    tt.mech = Some(mt);
                    tt.value = ver * tt.ge * ps * p22;
                    tt.killed = if tt.value > 0.0 { Stage::Full } else { Stage::Phi22 };
                }
            }
        }

        if tt.value < best { best = tt.value; winner = i; }
        per_t.push(tt);
        // min sur T atteint 0 : les autres ne peuvent pas faire mieux (tous >= 0).
        if best == 0.0 && !cfg.force_full_eval { break; }
    }

    WindowTrace { per_t, winner, value: best }
}

// ===========================================================================
// rejeu Danskin : uniquement la branche gagnante
// ===========================================================================

pub fn replay_window<C: Calc>(
    ctx: &mut C,
    win: &Window,
    sl: &LocalSlice<C::V>,
    tr: &TransformTrace,
    cfg: &Jv2Config,
) -> C::V {
    if tr.value == 0.0 && !cfg.force_full_eval {
        return ctx.cst(0.0); // lemme de court-circuit : gradient exactement nul
    }
    let (k2, b2) = apply_transform(
        ctx, win, &sl.kl, &sl.bl, &sl.bl_dep, &sl.a_local, tr.t,
    );
    let ver = veracity_factor(ctx, &sl.tau, &k2);
    let wt = build_window_tpm(
        ctx, win, sl.s_obs_bits, &k2, &b2, cfg.tau_temp, Some(tr.h_star),
    );
    let ge = g_e_plus(ctx, &wt.p1, wt.s_star, sl.s_obs_bits, win);
    let (ps, _) = phi_s(ctx, &wt.p1, wt.s_star, tr.sys.as_ref());
    let (p22, _) = phi22(ctx, &wt.p1, wt.s_star, tr.mech.as_deref());
    let lo = ctx.mul(ver, ge);
    let hi = ctx.mul(ps, p22);
    ctx.mul(lo, hi)
}

// ===========================================================================
// rapports terme par terme
// ===========================================================================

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
    pub phis: f64,      // NaN si non évalué (court-circuit amont)
    pub phi22: f64,     // idem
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
    pub obs_on_frac: f64,
    pub live_mech_mean: f64,
    pub ver_mean: f64,
    pub ge_mean: f64,
    pub phis_mean: f64,
    pub phi22_mean: f64,
    pub kill_hist: [usize; 4], // V, G_E+, phi_s, Phi22
    pub windows: Vec<WindowReport>,
}

fn window_report(win: &Window, sl: &LocalSlice<f64>, wt: &WindowTrace) -> WindowReport {
    let w = &wt.per_t[wt.winner];
    let n_obs_on = win.e_local.iter()
        .filter(|&&a| (sl.s_obs_bits >> a) & 1 == 1).count();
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

fn summarize(
    reps: Vec<WindowReport>,
    rel: &RelResidual<f64>,
    lambda_rel: f64,
) -> Jv2Report {
    let nw = reps.len();
    let f = nw.max(1) as f64;
    let mean = |g: &dyn Fn(&WindowReport) -> f64| -> f64 {
        reps.iter().map(g).filter(|v| v.is_finite()).sum::<f64>() / f
    };
    let phi_mean = reps.iter().map(|r| r.value).sum::<f64>() / f;
    let mut kill_hist = [0usize; 4];
    for r in &reps {
        let i = match r.killed {
            Stage::Ver => 0, Stage::Ge => 1, Stage::PhiS => 2,
            Stage::Phi22 => 3, Stage::Full => continue,
        };
        kill_hist[i] += 1;
    }
    let obs_on: usize = reps.iter().map(|r| r.n_obs_on).sum();
    let obs_tot: usize = reps.iter().map(|r| r.n_e).sum();
    Jv2Report {
        phi_mean,
        r_rel: rel.r_rel, r_adj: rel.r_adj, r_eq: rel.r_eq,
        j: phi_mean - lambda_rel * rel.r_rel,
        n_windows: nw,
        n_dead: reps.iter().filter(|r| r.value == 0.0).count(),
        obs_on_frac: if obs_tot > 0 { obs_on as f64 / obs_tot as f64 } else { 0.0 },
        live_mech_mean: mean(&|r| r.live_mech as f64),
        ver_mean: mean(&|r| r.ver),
        ge_mean: mean(&|r| r.ge),
        phis_mean: mean(&|r| r.phis),
        phi22_mean: mean(&|r| r.phi22),
        kill_hist,
        windows: reps,
    }
}

// ===========================================================================
// évaluation f64 d'une cause (référence exacte, sert aussi aux traces)
// ===========================================================================

pub fn eval_cause_f64(
    cause: &Cause<f64>,
    eff: &Eff,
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
        let sl = local_slice(&mut ctx, cause, win, &prep);
        let ts = transforms_for(&mut ctx, win, &prep.tr);
        let wt = search_window(win, &sl, &ts, cfg);
        reps.push(window_report(win, &sl, &wt));
    }
    let rel = RelResidual::<f64> {
        r_rel: prep.rel.r_rel, r_adj: prep.rel.r_adj, r_eq: prep.rel.r_eq,
        cov_adj: prep.rel.cov_adj.clone(), cov_eq: prep.rel.cov_eq.clone(),
        miss_e: prep.rel.miss_e.clone(),
    };
    let rep = summarize(reps, &rel, cfg.lambda_rel);
    (rep.j, rep)
}

// ===========================================================================
// conversion Var -> f64 (pour la recherche exacte et les records détachés)
// ===========================================================================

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

fn slice_values(tape: &Tape, s: &LocalSlice<Var>) -> LocalSlice<f64> {
    let m = |x: &[Vec<Var>]| -> Vec<Vec<f64>> {
        x.iter().map(|r| r.iter().map(|&v| tape.val(v)).collect()).collect()
    };
    let v = |x: &[Var]| -> Vec<f64> { x.iter().map(|&t| tape.val(t)).collect() };
    LocalSlice {
        kl: m(&s.kl), bl: v(&s.bl), bl_dep: v(&s.bl_dep),
        a_local: v(&s.a_local), tau: m(&s.tau), s_obs_bits: s.s_obs_bits,
    }
}

// ===========================================================================
// gradient checkpointing : une tape enfant par fenêtre vivante
// ===========================================================================
// Ordre canonique des feuilles : kl (n²) | bl (n) | bl_dep (n) | a_local (n) | tau (n²)

#[inline]
fn n_leaves(n: usize) -> usize { 2 * n * n + 3 * n }

fn parent_leaves(sl: &LocalSlice<Var>, n: usize) -> Vec<Var> {
    let mut out = Vec::with_capacity(n_leaves(n));
    for r in &sl.kl { out.extend_from_slice(r); }
    out.extend_from_slice(&sl.bl);
    out.extend_from_slice(&sl.bl_dep);
    out.extend_from_slice(&sl.a_local);
    for r in &sl.tau { out.extend_from_slice(r); }
    out
}

fn child_slice(tape: &mut Tape, vals: &[f64], n: usize) -> (LocalSlice<Var>, Vec<Var>) {
    let leaves: Vec<Var> = vals.iter().map(|&x| tape.leaf(x)).collect();
    let mut it = leaves.iter().copied();
    let kl: Vec<Vec<Var>> = (0..n).map(|_| (&mut it).take(n).collect()).collect();
    let bl: Vec<Var> = (&mut it).take(n).collect();
    let bl_dep: Vec<Var> = (&mut it).take(n).collect();
    let a_local: Vec<Var> = (&mut it).take(n).collect();
    let tau: Vec<Vec<Var>> = (0..n).map(|_| (&mut it).take(n).collect()).collect();
    (LocalSlice { kl, bl, bl_dep, a_local, tau, s_obs_bits: 0 }, leaves)
}

/// Une fenêtre : recherche f64 -> rejeu sur tape enfant -> amorces sur la tape
/// parente. Retourne la valeur f64 (pour le rapport et les records).
fn window_checkpointed(
    parent: &Tape,
    win: &Window,
    sl: &LocalSlice<Var>,
    transforms: &[Transform],
    cfg: &Jv2Config,
    weight: f64,
    seeds: &mut HashMap<usize, f64>,
) -> f64 {
    let n = win.n();
    let sv = slice_values(parent, sl);
    let wt = search_window(win, &sv, transforms, cfg);

    if wt.value == 0.0 && !cfg.force_full_eval {
        return 0.0; // gradient nul : aucune amorce, aucune tape enfant
    }
    let p_leaves = parent_leaves(sl, n);
    let vals: Vec<f64> = p_leaves.iter().map(|&v| parent.val(v)).collect();

    let mut child = Tape::with_capacity(1 << 20);
    let (mut csl, c_leaves) = child_slice(&mut child, &vals, n);
    csl.s_obs_bits = sv.s_obs_bits;
    let root = {
        let mut ctx = OnTape::new(&mut child);
        replay_window(&mut ctx, win, &csl, &wt.per_t[wt.winner], cfg)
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

// ===========================================================================
// trajectoire : checkpoints pondérés + frontière monotone
// ===========================================================================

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

pub fn eval_trajectory_tape(
    parent: &mut Tape,
    causes: &[Cause<Var>],
    times: &[usize],
    eff: &Eff,
    cfg: &Jv2Config,
    seed: u64,
) -> (Var, TrajReport) {
    assert_eq!(causes.len(), times.len());
    let k = causes.len();
    assert!(k >= 1);
    let omega = increasing_weights(k);

    // (C10) fenêtres partagées : tirées une fois sur H(T), valeurs f64.
    let shared: Option<Vec<Window>> = if cfg.shared_windows && k > 1 {
        let last = cause_values(parent, &causes[k - 1]);
        let mut c = F64;
        let mut r = Rng64::new(seed);
        Some(prepare(&mut c, &last, eff, cfg, &mut r).windows)
    } else { None };

    let mut seeds: HashMap<usize, f64> = HashMap::new();
    let mut ck: Vec<Jv2Report> = Vec::with_capacity(k);
    let mut r_vars: Vec<Var> = Vec::with_capacity(k);
    let mut phi_means: Vec<f64> = Vec::with_capacity(k);

    // ---- passe 1 : valeurs et amorces, sans le bonus (records pas encore connus)
    // Le bonus n'affecte que des COEFFICIENTS d'amorce : on le calcule après
    // avoir les valeurs, puis on fait une seconde passe d'amorçage. Les tapes
    // enfants sont reconstruites ; c'est le prix de l'exactitude, pas un raccourci.
    let mut cache: Vec<(Vec<Window>, Vec<LocalSlice<Var>>, Vec<Vec<Transform>>)> = Vec::new();

    for (ki, cause) in causes.iter().enumerate() {
        let mut rng = Rng64::new(seed ^ (ki as u64).wrapping_mul(0x9E37_79B9));
        let prep = {
            let mut ctx = OnTape::new(parent);
            prepare(&mut ctx, cause, eff, cfg, &mut rng)
        };
        let wins = match &shared { Some(w) => w.clone(), None => prep.windows.clone() };

        let mut slices = Vec::with_capacity(wins.len());
        let mut tss = Vec::with_capacity(wins.len());
        let mut reps = Vec::with_capacity(wins.len());
        let mut sum = 0.0;
        for win in &wins {
            let (sl, ts) = {
                let mut ctx = OnTape::new(parent);
                let sl = local_slice(&mut ctx, cause, win, &prep);
                let ts = transforms_for(&mut ctx, win, &prep.tr);
                (sl, ts)
            };
            let sv = slice_values(parent, &sl);
            let wt = search_window(win, &sv, &ts, cfg);
            sum += wt.value;
            reps.push(window_report(win, &sv, &wt));
            slices.push(sl);
            tss.push(ts);
        }
        let nw = wins.len().max(1);
        let phi_mean = sum / nw as f64;
        phi_means.push(phi_mean);

        let rel_f = RelResidual::<f64> {
            r_rel: parent.val(prep.rel.r_rel),
            r_adj: parent.val(prep.rel.r_adj),
            r_eq: parent.val(prep.rel.r_eq),
            cov_adj: Vec::new(), cov_eq: Vec::new(), miss_e: Vec::new(),
        };
        r_vars.push(prep.rel.r_rel);
        ck.push(summarize(reps, &rel_f, cfg.lambda_rel));
        cache.push((wins, slices, tss));
    }

    // ---- records détachés (C12) et coefficients du bonus
    let mut phi_rec = f64::NEG_INFINITY;
    let mut res_rec = f64::INFINITY;
    let mut phi_records = Vec::with_capacity(k);
    let mut res_records = Vec::with_capacity(k);
    let mut flags = Vec::with_capacity(k);
    let mut a_coef = vec![0.0f64; k]; // A_k = [phi_k - record_phi_avant]+
    let mut b_coef = vec![0.0f64; k]; // B_k = [record_res_avant - R_k]+
    let mut bonus = 0.0f64;
    for ki in 0..k {
        let r = ck[ki].r_rel;
        let a = (phi_means[ki] - phi_rec).max(0.0);
        let b = (res_rec - r).max(0.0);
        let both = a > 0.0 && b > 0.0;
        a_coef[ki] = a;
        b_coef[ki] = b;
        flags.push(both);
        if both { bonus += cfg.lambda_front * a * b; }
        phi_rec = phi_rec.max(phi_means[ki]);
        res_rec = res_rec.min(r);
        phi_records.push(phi_rec);
        res_records.push(res_rec);
    }

    // ---- passe 2 : amorces. weight = omega_k/nw + lambda_front·B_k·1[A_k>0]/nw
    //      (dérivée du bonus par rapport à phi_bar_k ; la dérivée par rapport
    //       à R_k est portée par la tape parente, terme relu ci-dessous)
    for ki in 0..k {
        let (wins, slices, tss) = &cache[ki];
        let nw = wins.len().max(1) as f64;
        let extra = if a_coef[ki] > 0.0 { cfg.lambda_front * b_coef[ki] } else { 0.0 };
        let weight = (omega[ki] + extra) / nw;
        for (wi, win) in wins.iter().enumerate() {
            window_checkpointed(parent, win, &slices[wi], &tss[wi], cfg, weight, &mut seeds);
        }
    }

    // ---- assemblage sur la tape parente
    let mut j = parent.constant(0.0);
    let mut j_weighted = 0.0;
    for ki in 0..k {
        let phi_c = parent.constant(phi_means[ki]);
        let lr = parent.scale(r_vars[ki], cfg.lambda_rel);
        let term = parent.sub(phi_c, lr);
        let w = parent.scale(term, omega[ki]);
        j = parent.add(j, w);
        j_weighted += omega[ki] * (phi_means[ki] - cfg.lambda_rel * ck[ki].r_rel);

        if a_coef[ki] > 0.0 {
            // A_k constant (sa dérivée est dans les amorces) ; B_k vivant.
            let gap = parent.sub(parent.constant(res_records_before(&res_records, ki)), r_vars[ki]);
            let pos = parent.relu(gap);
            let t = parent.scale(pos, cfg.lambda_front * a_coef[ki]);
            j = parent.add(j, t);
        }
    }

    (j, TrajReport {
        times: times.to_vec(), weights: omega, ck,
        phi_records, res_records, frontier_flags: flags,
        frontier_bonus: bonus, j_weighted, j_total: j_weighted + bonus,
    })
}

#[inline]
fn res_records_before(res_records: &[f64], ki: usize) -> f64 {
    if ki == 0 { f64::INFINITY } else { res_records[ki - 1] }
}