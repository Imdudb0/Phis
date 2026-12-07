//! Fenêtres multi-échelles S ⊂ V (|S| <= 10, |S_E| >= 2), fermeture du fond,
//! TPM exacte, état latent par argmax, G_E^+, et les 4 transformations abductives.
//!
//! EXACT : fermeture b̃_i = b_i + Σ_{j∉S} K_ij a_j ; argmax s*_H sur 2^|S_H| ;
//!         G_E^+ ; TPM factorisée passée telle quelle à iit.rs.
//! ASSUMÉ : s^obs est un seuil dur (gradient ne traverse pas la sélection) ;
//!          le fond latent est un point fixe de champ moyen (C5), pas une marginale exacte.

use crate::calc::Calc;
use crate::iit::{build_p1, BinSys, P1};
use crate::veracity::{activations, Cause, Eff, Envelopes, Obs, Truth, EDGE_MIN, EPS};

pub const MAX_N: usize = 10;
pub const MIN_NE: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinKind { Micro, Macro, Proj }

#[derive(Clone, Debug)]
pub struct Window {
    pub nodes: Vec<usize>,   // indices globaux, ordre = index local de la TPM
    pub is_e: Vec<bool>,
    pub e_local: Vec<usize>, // positions locales des nœuds V_E
    pub h_local: Vec<usize>,
    pub kind: WinKind,
}

impl Window {
    #[inline] pub fn n(&self) -> usize { self.nodes.len() }
    #[inline] pub fn n_e(&self) -> usize { self.e_local.len() }
    #[inline] pub fn n_h(&self) -> usize { self.h_local.len() }
}

// ===========================================================================
// échantillonnage (déterministe, biaisé résidu, multi-échelle)
// ===========================================================================

pub struct SamplerCfg {
    pub n_micro: usize,
    pub n_macro: usize,
    pub n_proj: usize,
    pub n_target: usize, // <= MAX_N
}

impl Default for SamplerCfg {
    fn default() -> Self {
        SamplerCfg { n_micro: 4, n_macro: 2, n_proj: 2, n_target: MAX_N }
    }
}

fn roulette(rng: &mut crate::autodiff::Rng64, w: &[f64], banned: &[bool]) -> Option<usize> {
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

/// force de couplage |K_mn| + |K_nm| entre un candidat et un ensemble.
fn coupling<V: Copy>(ctx: &impl Calc<V = V>, k: &[Vec<V>], cand: usize, set: &[usize]) -> f64 {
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
    tr: &Truth<C::V>,
    miss_e: &[C::V],
    fork: &[C::V],
    cfg: &SamplerCfg,
    rng: &mut crate::autodiff::Rng64,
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

    // poids de biaisage : moitié uniforme, moitié pics de résidu (chambre noire fermée)
    let miss: Vec<f64> = (0..me).map(|e| ctx.val(miss_e[e]).max(0.0)).collect();

    // ---- micro : N_E ∈ {4,5} ancrés + voisins latents les plus forts ----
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
            let mut best = None; let mut bs = -1.0;
            for h in me..m {
                if nodes.contains(&h) { continue; }
                let s = coupling(ctx, &cause.k, h, &nodes);
                if s > bs { bs = s; best = Some(h); }
            }
            match best { Some(h) => nodes.push(h), None => break }
        }
        push(mk_window(nodes, me, WinKind::Micro), &mut out);
    }

    // ---- macro : latents à forte fourche / ponts + 2 nœuds d'interface ancrés ----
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
                let mut best = None; let mut bs = -1.0;
                for h in me..m {
                    if nodes.contains(&h) { continue; }
                    let s = coupling(ctx, &cause.k, h, &nodes);
                    if s > bs { bs = s; best = Some(h); }
                }
                match best { Some(h) => nodes.push(h), None => break }
            }
            // 2 interfaces ancrées les plus couplées au bloc latent
            let mut iface: Vec<(usize, f64)> = (0..me)
                .map(|e| (e, coupling(ctx, &cause.k, e, &nodes)))
                .collect();
            iface.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for &(e, _) in iface.iter().take(MIN_NE) { nodes.push(e); }
            push(mk_window(nodes, me, WinKind::Macro), &mut out);
        }
    }

    // ---- proj : deux sous-graphes à faible recouvrement lexical + ponts ----
    if me >= 4 && nt >= 6 {
        for _ in 0..cfg.n_proj {
            let mut banned = vec![false; me];
            let a = match roulette(rng, &miss, &banned) { Some(x) => x, None => break };
            banned[a] = true;
            // S1 : 4 nœuds autour de a, S2 : 4 nœuds de plus faible overlap avec S1
            let mut s1 = vec![a];
            while s1.len() < 2 {
                let mut best = None; let mut bs = -1.0;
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
                    let o: f64 = s1.iter().map(|&g| ctx.val(tr.v_eq[e][g])).sum();
                    (e, -o + 0.1 * coupling(ctx, &cause.k, e, &s1))
                })
                .collect();
            ov.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
            let s2: Vec<usize> = ov.iter().take(2).map(|&(e, _)| e).collect();
            if s2.len() < MIN_NE { continue; }
            let mut nodes = s1.clone();
            nodes.extend(s2.iter().copied());
            while nodes.len() < nt && nodes.len() < m {
                let mut best = None; let mut bs = -1.0;
                for h in me..m {
                    if nodes.contains(&h) { continue; }
                    let c1 = coupling(ctx, &cause.k, h, &s1);
                    let c2 = coupling(ctx, &cause.k, h, &s2);
                    let s = c1.min(c2); // un vrai pont touche LES DEUX
                    if s > bs { bs = s; best = Some(h); }
                }
                match best { Some(h) if bs > EDGE_MIN => nodes.push(h), _ => break }
            }
            push(mk_window(nodes, me, WinKind::Proj), &mut out);
        }
    }

    out
}

// ===========================================================================
// fermeture du fond et TPM de fenêtre
// ===========================================================================

pub struct Background<V> {
    pub a: Vec<V>,        // M, activation continue (E observée, H champ moyen)
    pub b_tilde: Vec<V>,  // M, fond fermé (b_E = 0 structurel)
    pub b_tilde_dep: Vec<V>, // (C6) fond sur ancres translatées
}

pub fn background<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff,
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
            let t = ctx.mul(cause.k[i][j], a[j]);
            acc = ctx.add(acc, t);
        }
        b_tilde[i] = acc;
    }

    // (C6) T_dep : ancres translatées de L/2, pureté recalculée, fond recalculé.
    let d = (eff.l / 2).max(1);
    let mut a_shift = Vec::with_capacity(me);
    for e in 0..me {
        let rolled = eff.roll(ctx, &cause.p_end[e], d);
        let (p, g) = crate::veracity::span_purity(ctx, eff, &rolled, cause.unit_lens[e]);
        a_shift.push(ctx.mul(p, g));
    }
    let a_h_shift = crate::veracity::latent_fixed_point(ctx, cause, &a_shift, tau_temp);
    let mut a_full_shift = a_shift;
    a_full_shift.extend(a_h_shift);
    let mut b_dep = vec![zero; m];
    for i in 0..m {
        let base = if i < me { zero } else { cause.b_h[i - me] };
        let mut acc = base;
        for j in 0..m {
            let t = ctx.mul(cause.k[i][j], a_full_shift[j]);
            acc = ctx.add(acc, t);
        }
        b_dep[i] = acc;
    }

    Background { a, b_tilde, b_tilde_dep: b_dep }
}

/// Extraction locale : K_S et b̃_S avec le fond des nœuds hors fenêtre retranché.
/// b̃_i(S) = b_i + Σ_{j∉S} K_ij a_j = b_tilde_i - Σ_{j∈S} K_ij a_j.
fn local_params<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    win: &Window,
    bg: &Background<C::V>,
) -> (Vec<Vec<C::V>>, Vec<C::V>) {
    let n = win.n();
    let mut kl = vec![vec![ctx.cst(0.0); n]; n];
    let mut bl = vec![ctx.cst(0.0); n];
    for (a, &gi) in win.nodes.iter().enumerate() {
        let mut acc = bg.b_tilde[gi];
        for (b, &gj) in win.nodes.iter().enumerate() {
            let k = cause.k[gi][gj];
            kl[a][b] = k;
            let t = ctx.mul(k, bg.a[gj]);
            acc = ctx.sub(acc, t);
        }
        bl[a] = acc;
    }
    (kl, bl)
}

// ===========================================================================
// les 4 transformations abductives
// ===========================================================================

#[derive(Clone, Copy, Debug)]
pub enum Transform {
    Id,
    /// atténuation (1-ε) de K_S + poussée du biais latent, pire des deux signes.
    Ref { sign: f64 },
    /// (C6) fond translaté.
    Dep,
    /// (C7) marginalisation du nœud ancré le plus redondant.
    Abs { local: usize },
}

pub const EPS_REF: f64 = 0.25;
pub const DELTA_REF: f64 = 0.30;

/// choisit le nœud V_E le plus redondant (plus fort recouvrement d'ancrage).
pub fn redundant_e<C: Calc>(ctx: &mut C, win: &Window, tr: &Truth<C::V>) -> usize {
    let mut best = win.e_local[0];
    let mut bs = f64::NEG_INFINITY;
    for &a in &win.e_local {
        let ga = win.nodes[a];
        let mut s = 0.0;
        for &b in &win.e_local {
            if a == b { continue; }
            s += ctx.val(tr.v_eq[win.nodes[b]][ga]);
        }
        if s > bs { bs = s; best = a; }
    }
    best
}

pub fn apply_transform<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    win: &Window,
    bg: &Background<C::V>,
    kl: &[Vec<C::V>],
    bl: &[C::V],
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
                if !win.is_e[a] {
                    b2[a] = ctx.addc(bl[a], sign * DELTA_REF);
                }
            }
        }
        Transform::Dep => {
            for (a, &gi) in win.nodes.iter().enumerate() {
                let mut acc = bg.b_tilde_dep[gi];
                for (b, &gj) in win.nodes.iter().enumerate() {
                    let t = ctx.mul(cause.k[gi][gj], bg.a[gj]);
                    acc = ctx.sub(acc, t);
                }
                b2[a] = acc;
            }
        }
        Transform::Abs { local } => {
            let g = win.nodes[local];
            for a in 0..n {
                // marginalisation causale : la contribution de r devient K_ir * 0.5
                let add = ctx.scale(kl[a][local], 0.5 - ctx.val(bg.a[g]));
                b2[a] = ctx.add(b2[a], add);
                k2[a][local] = ctx.cst(0.0);
            }
        }
    }
    (k2, b2)
}

// ===========================================================================
// TPM, état latent argmax, fidélité générative
// ===========================================================================

pub struct WinTpm<V> {
    pub sys: BinSys<V>,
    pub p1: P1<V>,
    pub s_obs_bits: usize, // bits observés sur V_E, en index local
    pub s_star: usize,     // état complet évalué
    pub h_star: usize,
}

pub fn build_window_tpm<C: Calc>(
    ctx: &mut C,
    win: &Window,
    obs: &Obs<C::V>,
    k2: &[Vec<C::V>],
    b2: &[C::V],
    tau_temp: f64,
) -> WinTpm<C::V> {
    let n = win.n();
    let mut s_obs_bits = 0usize;
    for &a in &win.e_local {
        if obs.s_obs[win.nodes[a]] { s_obs_bits |= 1 << a; }
    }
    let sys = BinSys { n, k: k2.to_vec(), b: b2.to_vec(), tau: tau_temp };
    let p1 = build_p1(ctx, &sys);

    // s*_H = argmax_{s_H} p(s'_E = s^obs | s_H, s_E = s^obs), argmax LIBRE, zéro readout.
    let one = ctx.cst(1.0);
    let mut best = f64::NEG_INFINITY;
    let mut h_star = 0usize;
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
        if v > best { best = v; h_star = sh; }
    }
    let mut s_star = s_obs_bits;
    for (j, &a) in win.h_local.iter().enumerate() {
        if (h_star >> j) & 1 == 1 { s_star |= 1 << a; }
    }
    WinTpm { sys, p1, s_obs_bits, s_star, h_star }
}

/// G_E^+ = [ (Π_{i∈S_E} p(s'_i = s_i^obs | s*))^{1/|S_E|} - 1/2 ]_+ * 2.
/// À K=0 et b_E=0 : p=0.5 partout => G_E^+ = 0 EXACTEMENT.
pub fn g_e_plus<C: Calc>(ctx: &mut C, wt: &WinTpm<C::V>, win: &Window) -> C::V {
    let one = ctx.cst(1.0);
    let mut lik = one;
    for &a in &win.e_local {
        let p = wt.p1.p[wt.s_star][a];
        let f = if (wt.s_obs_bits >> a) & 1 == 1 { p } else { ctx.sub(one, p) };
        lik = ctx.mul(lik, f);
    }
    let inv = 1.0 / win.n_e() as f64;
    // racine |S_E|-ième via exp(log(.)/n) : continu, gradient exact.
    let gm = ctx.pow_pos(lik, inv);
    let excess = ctx.sub(gm, ctx.cst(0.5));
    let pos = ctx.relu(excess);
    ctx.scale(pos, 2.0)
}