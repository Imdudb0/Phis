//! Le chercheur F_Theta : sculpte la cause H(t) a partir de (egalite, adjacence, conjonction).
//!
//! UN SEUL CODE pour f64 (ask) et tape (train) : genericite sur Calc.
//!
//! VERROUS STRUCTURELS :
//!   - `Cause` n'a pas de champ b_e         => b_E = 0 par construction.
//!   - `Cause` n'a pas d'etat latent libre  => a_H = point fixe de champ moyen de (K,b_h).
//!   - `z` n'entre JAMAIS dans la TPM       => regimes/messages/propositions only.
//!   - K(0) = 0 : AUCUNE initialisation bigramme. Le pavage n'est plus amorce.
//!   - K est EXACTEMENT creux (seuil dur) => tous les `if k == 0.0 { skip }` sont exacts.
//!
//! DISCRET ASSUME (Danskin, gradient nul sur la selection) :
//!   choix de unit_lens (argmax attention), support top-k, seuil s^obs, seuil |K|<EDGE_MIN,
//!   signe de K dans tau, projection L1 (branche active).
//!
//! EQUIVARIANCE : aucune identite d'octet ne touche un poids. Le bruit de brisure de
//!   symetrie est indexe par le RANG DE PREMIERE APPARITION de la classe, qui est
//!   invariant par permutation d'alphabet (verifie : meme suite d'indices).

use crate::autodiff::Rng64;
use crate::calc::Calc;
use crate::veracity::{
    activations, envelopes, fork, observe, relational_residual, truth, Cause, Eff, Support,
    EDGE_MIN,
};

// ===========================================================================
// configuration et layout
// ===========================================================================

#[derive(Clone, Copy, Debug)]
pub struct SeekConfig {
    pub d_z: usize,
    pub h_edge: usize,
    pub h_bias: usize,
    pub t_steps: usize,
    pub checkpoints: [usize; 3],
    pub n_span_slots: usize,
    pub max_span_len: usize,
    pub max_mh: usize,
    pub top_k: usize,
    pub w_max_l1: f64,
    pub tau_temp: f64,
    pub sigma_probe: f64,
}

impl Default for SeekConfig {
    fn default() -> Self {
        SeekConfig {
            d_z: 8, h_edge: 16, h_bias: 8,
            t_steps: 6, checkpoints: [2, 4, 6],
            n_span_slots: 4, max_span_len: 4, max_mh: 8,
            top_k: 6, w_max_l1: 12.0, tau_temp: 0.70, sigma_probe: 0.15,
        }
    }
}

#[inline] pub fn in_edge(c: &SeekConfig) -> usize { 2 * c.d_z + 12 }
#[inline] pub fn in_bias(c: &SeekConfig) -> usize { c.d_z + 5 }
#[inline] pub fn in_gate(c: &SeekConfig) -> usize { c.d_z + 3 }

/// Budget de biais latent : |b_h| <= w_max_l1/4. Avec ||K[m]||_1 <= w_max_l1,
/// |logit| <= (w_max + w_max/4)/tau = 21.43 a tau=0.70  => p* >= 8e-93 > 0,
/// et p*ln(lik) dans [-21.4, 0], loin des gardes +-80. Le lemme de court-circuit
/// de jv2.rs tient donc avec ces constantes.
#[inline] pub fn b_h_cap(c: &SeekConfig) -> f64 { 0.25 * c.w_max_l1 }

#[derive(Clone, Copy, Debug)]
pub struct SeekLayout {
    pub w_span_gate: usize, pub b_span_gate: usize,
    pub w_prev_q: usize, pub w_prev_k: usize,
    pub w_prop_q: usize, pub w_prop_k: usize, pub prop_w_miss: usize,
    pub gamma_seed_raw: usize,
    pub z_init_e: usize, pub z_init_span: usize, pub z_init_h: usize,
    pub w_self: usize, pub w_to: usize, pub w_bwd: usize,
    pub w_rho: usize, pub w_u: usize, pub b_z: usize, pub alpha_z_raw: usize,
    pub psi_w1: usize, pub psi_b1: usize, pub psi_w2: usize, pub psi_b2: usize,
    pub phi_w1: usize, pub phi_b1: usize, pub phi_w2: usize, pub phi_b2: usize,
    pub gamma_u_raw: usize, pub beta_u_raw: usize, pub delta_k_raw: usize,
    pub eta_k_raw: usize, pub eta_b_raw: usize,
    pub kappa_sens_raw: usize, pub kappa_abd_raw: usize, pub probe_raw: usize,
    pub out_w_z: usize, pub out_w_rho: usize,
    pub out_tau_h: usize, pub out_tau_e: usize,
    pub out_beta_h: usize, pub out_beta_e: usize,
    pub out_gamma_h: usize, pub out_gamma_e: usize,
    pub out_kappa_stop: usize, pub out_theta_stop: usize,
    pub out_mix_ee: usize, pub out_mix_he: usize,
    pub total: usize,
}

impl SeekLayout {
    pub fn new(c: &SeekConfig) -> Self {
        let d = c.d_z;
        let mut cur = 0usize;
        let mut a = |n: usize| { let o = cur; cur += n; o };
        let l = SeekLayout {
            w_span_gate: a(5 * in_gate(c)), b_span_gate: a(5),
            w_prev_q: a(d * d), w_prev_k: a(d * d),
            w_prop_q: a(d * d), w_prop_k: a(d * d), prop_w_miss: a(1),
            gamma_seed_raw: a(1),
            z_init_e: a(d), z_init_span: a(d), z_init_h: a(d),
            w_self: a(d * d), w_to: a(d * d), w_bwd: a(d * d),
            w_rho: a(d * 3), w_u: a(d), b_z: a(d), alpha_z_raw: a(1),
            psi_w1: a(c.h_edge * in_edge(c)), psi_b1: a(c.h_edge),
            psi_w2: a(4 * c.h_edge), psi_b2: a(4),
            phi_w1: a(c.h_bias * in_bias(c)), phi_b1: a(c.h_bias),
            phi_w2: a(c.h_bias), phi_b2: a(1),
            gamma_u_raw: a(1), beta_u_raw: a(1), delta_k_raw: a(1),
            eta_k_raw: a(1), eta_b_raw: a(1),
            kappa_sens_raw: a(1), kappa_abd_raw: a(1), probe_raw: a(1),
            out_w_z: a(d), out_w_rho: a(3),
            out_tau_h: a(1), out_tau_e: a(1),
            out_beta_h: a(1), out_beta_e: a(1),
            out_gamma_h: a(1), out_gamma_e: a(1),
            out_kappa_stop: a(1), out_theta_stop: a(1),
            out_mix_ee: a(1), out_mix_he: a(1),
            total: cur,
        };
        l
    }
}

pub struct SeekParams<V> { pub cfg: SeekConfig, pub lay: SeekLayout, pub v: Vec<V> }

impl SeekParams<f64> {
    pub fn init_random(cfg: SeekConfig, rng: &mut Rng64) -> Self {
        let lay = SeekLayout::new(&cfg);
        let d = cfg.d_z;
        let mut v = vec![0.0f64; lay.total];
        let mut fill = |off: usize, rows: usize, cols: usize, scale: f64, r: &mut Rng64| {
            let std = scale / (cols.max(1) as f64).sqrt();
            for i in 0..rows * cols { v[off + i] = r.next_normal() * std; }
        };
        fill(lay.w_span_gate, 5, in_gate(&cfg), 0.5, rng);
        v[lay.b_span_gate]     = 0.4;   // alpha_0    : maintien
        v[lay.b_span_gate + 1] = -0.3;  // alpha_eq   : diffusion d'egalite
        v[lay.b_span_gate + 2] = 0.6;   // alpha_conj : conjonction
        v[lay.b_span_gate + 3] = 0.2;   // alpha_miss : recrutement sur residu
        v[lay.b_span_gate + 4] = 0.3;   // alpha_prune: elagage des contradictions
        fill(lay.w_prev_q, d, d, 0.6, rng);
        fill(lay.w_prev_k, d, d, 0.6, rng);
        fill(lay.w_prop_q, d, d, 0.6, rng);
        fill(lay.w_prop_k, d, d, 0.6, rng);
        v[lay.prop_w_miss] = 0.5;
        v[lay.gamma_seed_raw] = 1.0;
        fill(lay.z_init_e, d, 1, 0.3, rng);
        fill(lay.z_init_span, d, 1, 0.3, rng);
        fill(lay.z_init_h, d, 1, 0.3, rng);
        fill(lay.w_self, d, d, 0.5, rng);
        fill(lay.w_to, d, d, 0.6, rng);
        fill(lay.w_bwd, d, d, 0.6, rng);
        fill(lay.w_rho, d, 3, 0.8, rng);
        fill(lay.w_u, d, 1, 0.4, rng);
        fill(lay.b_z, d, 1, 0.2, rng);
        v[lay.alpha_z_raw] = 0.0;
        fill(lay.psi_w1, cfg.h_edge, in_edge(&cfg), 0.8, rng);
        fill(lay.psi_w2, 4, cfg.h_edge, 0.5, rng);
        fill(lay.phi_w1, cfg.h_bias, in_bias(&cfg), 0.8, rng);
        fill(lay.phi_w2, 1, cfg.h_bias, 0.4, rng);
        v[lay.gamma_u_raw] = -0.8;
        v[lay.beta_u_raw] = -0.5;
        v[lay.delta_k_raw] = -1.2;
        v[lay.eta_k_raw] = 0.4;
        v[lay.eta_b_raw] = -0.2;
        v[lay.kappa_sens_raw] = 0.0;
        v[lay.kappa_abd_raw] = 0.2;
        v[lay.probe_raw] = 0.0;
        fill(lay.out_w_z, d, 1, 0.4, rng);
        v[lay.out_w_rho] = 0.5; v[lay.out_w_rho + 1] = -0.2; v[lay.out_w_rho + 2] = 0.8;
        v[lay.out_tau_h] = -0.5; v[lay.out_tau_e] = -0.8;
        v[lay.out_beta_h] = 0.5; v[lay.out_beta_e] = 1.0;
        v[lay.out_gamma_h] = -0.5; v[lay.out_gamma_e] = 0.5;
        v[lay.out_kappa_stop] = 0.5;
        SeekParams { cfg, lay, v }
    }
}

impl<V: Copy> SeekParams<V> {
    pub fn lift<C: Calc<V = V>>(ctx: &mut C, src: &SeekParams<f64>) -> Self {
        SeekParams { cfg: src.cfg, lay: src.lay, v: src.v.iter().map(|&x| ctx.cst(x)).collect() }
    }
    pub fn grads(&self, g: &[f64]) -> Vec<f64> {
        // surcharge inutile en f64 : garde la symetrie d'appel avec la version Var
        let _ = g; self.v.len().to_string().parse().unwrap_or_default()
    }
}

// ===========================================================================
// utilitaires
// ===========================================================================

#[inline]
fn sigmoid_pos<C: Calc>(ctx: &mut C, x: C::V) -> C::V { ctx.sigmoid(x) }

fn softplus<C: Calc>(ctx: &mut C, x: C::V) -> C::V {
    if ctx.val(x) > 20.0 { x } else {
        let e = ctx.exp(x);
        let o = ctx.addc(e, 1.0);
        ctx.ln(o)
    }
}

fn matvec<C: Calc>(ctx: &mut C, w: &[C::V], off: usize, rows: usize, cols: usize, x: &[C::V]) -> Vec<C::V> {
    (0..rows).map(|r| {
        let mut acc = ctx.cst(0.0);
        for c in 0..cols {
            let t = ctx.mul(w[off + r * cols + c], x[c]);
            acc = ctx.add(acc, t);
        }
        acc
    }).collect()
}

/// MLP 1 couche tanh -> tanh. `head` selectionne la ligne de sortie.
fn mlp_head<C: Calc>(
    ctx: &mut C, w: &[C::V],
    w1: usize, b1: usize, w2: usize, b2: usize,
    nh: usize, nin: usize, x: &[C::V], head: usize,
) -> C::V {
    let mut hid = Vec::with_capacity(nh);
    for h in 0..nh {
        let mut acc = w[b1 + h];
        for j in 0..nin {
            let t = ctx.mul(w[w1 + h * nin + j], x[j]);
            acc = ctx.add(acc, t);
        }
        hid.push(ctx.tanh(acc));
    }
    let mut out = w[b2 + head];
    for h in 0..nh {
        let t = ctx.mul(w[w2 + head * nh + h], hid[h]);
        out = ctx.add(out, t);
    }
    ctx.tanh(out)
}

/// Bruit de brisure de symetrie, indexe par des RANGS (pas des octets).
#[inline]
fn sym_noise(a: usize, b: usize) -> f64 {
    let mut x = ((a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x94D0_49BB_1331_11EB;
    x ^= x >> 30; x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9); x ^= x >> 27;
    ((x >> 11) as f64 / ((1u64 << 53) as f64) - 0.5) * 0.18
}

pub fn infer_mh(c: usize, cfg: &SeekConfig) -> usize {
    (2 + (c.max(2) as f64).log2().ceil() as usize).clamp(2, cfg.max_mh)
}

// ===========================================================================
// champ de contradiction d'un span (relationnel : egalite de profil d'octets)
// ===========================================================================

/// cont[e] = 1 - (1/len) sum_off q_off(y[start+off]), q_off = profil du span a l'offset off.
/// N'utilise que l'egalite d'octets, jamais une identite.
fn span_cont_field<C: Calc>(ctx: &mut C, eff: &Eff, p_end: &[C::V], len: usize) -> Vec<C::V> {
    let l = eff.l;
    let zero = ctx.cst(0.0);
    let mut out = vec![zero; l];
    let lm = len.max(1);
    if lm > l { return out; }
    let mut ends = Vec::new();
    let mut mass = zero;
    for e in (lm - 1)..l {
        let s = e + 1 - lm;
        if eff.chain_ok(s, e) { ends.push(e); mass = ctx.add(mass, p_end[e]); }
    }
    if ends.is_empty() || ctx.val(mass) < 1e-7 { return out; }
    let den = ctx.addc(mass, 1e-9);
    let mut q = vec![vec![zero; eff.c]; lm];
    for off in 0..lm {
        for &e in &ends {
            let bp = e + 1 - lm + off;
            let cls = eff.y[bp];
            let t = ctx.add(q[off][cls], p_end[e]);
            q[off][cls] = t;
        }
        for b in 0..eff.c { let d = ctx.div(q[off][b], den); q[off][b] = d; }
    }
    let inv = 1.0 / lm as f64;
    for &e in &ends {
        let mut agree = zero;
        for off in 0..lm {
            let bp = e + 1 - lm + off;
            agree = ctx.add(agree, q[off][eff.y[bp]]);
        }
        let a = ctx.scale(agree, inv);
        let d = ctx.sub(ctx.cst(1.0), a);
        out[e] = ctx.relu(d);
    }
    out
}

fn shift_start<C: Calc>(ctx: &mut C, eff: &Eff, p_end: &[C::V], len: usize) -> Vec<C::V> {
    let z = ctx.cst(0.0);
    if len <= 1 { return p_end.to_vec(); }
    (0..eff.l).map(|s| {
        let e = s + len - 1;
        if e < eff.l && eff.chain_ok(s, e) { p_end[e] } else { z }
    }).collect()
}

// ===========================================================================
// support creux : le seul endroit ou une selection discrete a lieu
// ===========================================================================

/// score de proposition :-equivariant, O(M^2 d), SANS veracite (tau n'est calcule
/// que sur le support retenu, sinon le cout est O(M^2 L)).
fn build_support<C: Calc>(
    ctx: &mut C, p: &SeekParams<C::V>, cause: &Cause<C::V>,
    rho: &[Vec<C::V>], top_k: usize,
) -> Support {
    let m = cause.m();
    let d = p.cfg.d_z;
    let lay = &p.lay;
    let q: Vec<Vec<C::V>> = (0..m).map(|n| matvec(ctx, &p.v, lay.w_prop_q, d, d, &cause.z[n])).collect();
    let kk: Vec<Vec<C::V>> = (0..m).map(|n| matvec(ctx, &p.v, lay.w_prop_k, d, d, &cause.z[n])).collect();
    let inv = 1.0 / (d as f64).sqrt();
    let wm = p.v[lay.prop_w_miss];

    let mut in_n = vec![Vec::new(); m];
    let mut out_n = vec![Vec::new(); m];
    for t in 0..m {
        let mut alive: Vec<usize> = (0..m).filter(|&n| n != t && ctx.val(cause.k[t][n]) != 0.0).collect();
        let mut alive_set = vec![false; m];
        for &n in &alive { alive_set[n] = true; }
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(m);
        for n in 0..m {
            if n == t || alive_set[n] { continue; }
            let mut dot = ctx.cst(0.0);
            for j in 0..d { let x = ctx.mul(q[t][j], kk[n][j]); dot = ctx.add(dot, x); }
            let s = ctx.scale(dot, inv);
            // un effet inexplique cherche une cause qui, elle, est expliquee
            let aff = ctx.mul(rho[t][0], ctx.sub(ctx.cst(1.0), rho[n][0]));
            let bonus = ctx.mul(wm, aff);
            let tot = ctx.add(s, bonus);
            scored.push((n, ctx.val(tot)));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for &(n, _) in scored.iter().take(top_k) { alive.push(n); }
        alive.sort_unstable();
        for &n in &alive { out_n[n].push(t); }
        in_n[t] = alive;
    }
    Support { in_n, out_n }
}

// ===========================================================================
// projection de budget : ||K[m]||_1 <= w_max, puis seuil dur EXACT
// ===========================================================================

fn project_and_prune<C: Calc>(ctx: &mut C, k: &mut [Vec<C::V>], w_max: f64) {
    for row in k.iter_mut() {
        let mut s = ctx.cst(0.0);
        for &x in row.iter() { s = ctx.add(s, ctx.abs(x)); }
        if ctx.val(s) > w_max {
            let sc = ctx.div(ctx.cst(w_max), s);
            for x in row.iter_mut() { *x = ctx.mul(*x, sc); }
        }
        for x in row.iter_mut() {
            // seuil dur : sans lui, la decroissance multiplicative ne produit
            // JAMAIS un zero exact (131 pas pour passer sous 1e-6) et tous les
            // `if k == 0.0 { skip }` deviendraient des approximations.
            if ctx.val(*x).abs() < EDGE_MIN { *x = ctx.cst(0.0); }
        }
    }
}

// ===========================================================================
// trace
// ===========================================================================

#[derive(Clone, Debug)]
pub struct StepDiag {
    pub t: usize, pub nnz: usize, pub obs_on: usize,
    pub r_rel: f64, pub r_adj: f64, pub r_eq: f64,
    pub fork_max: f64, pub u_mean: f64, pub spans_pure: usize,
}

pub struct SeekTrace<V> {
    pub causes: Vec<Cause<V>>,
    pub times: Vec<usize>,
    pub diag: Vec<StepDiag>,
    pub m_e: usize,
    pub m_h: usize,
}

// ===========================================================================
// la dynamique
// ===========================================================================

pub fn seek<C: Calc>(
    ctx: &mut C,
    p: &SeekParams<C::V>,
    eff: &Eff,
    rng: &mut Rng64,
) -> SeekTrace<C::V> {
    let cfg = p.cfg;
    let lay = p.lay;
    let d = cfg.d_z;
    let l = eff.l;
    let c = eff.c;
    let m_e = c + cfg.n_span_slots;
    let m_h = infer_mh(c, &cfg);
    let m = m_e + m_h;
    let zero = ctx.cst(0.0);
    let one = ctx.cst(1.0);
    let inv_tau = 1.0 / cfg.tau_temp.max(1e-6);

    // ---- constantes derivees des parametres ----
    let lambda_z = sigmoid_pos(ctx, p.v[lay.alpha_z_raw]);
    let one_m_lz = ctx.sub(one, lambda_z);
    let gamma_u = sigmoid_pos(ctx, p.v[lay.gamma_u_raw]);
    let one_m_gu = ctx.sub(one, gamma_u);
    let beta_u = softplus(ctx, p.v[lay.beta_u_raw]);
    let dk = ctx.scale(sigmoid_pos(ctx, p.v[lay.delta_k_raw]), 0.25);
    let one_m_dk = ctx.sub(one, dk);
    let eta_k = softplus(ctx, p.v[lay.eta_k_raw]);
    let eta_b = softplus(ctx, p.v[lay.eta_b_raw]);
    let kappa_sens = softplus(ctx, p.v[lay.kappa_sens_raw]);
    let kappa_abd = softplus(ctx, p.v[lay.kappa_abd_raw]);
    let gamma_seed = ctx.addc(softplus(ctx, p.v[lay.gamma_seed_raw]), 1.0);
    let probe_scale = softplus(ctx, p.v[lay.probe_raw]);

    // ---- ancrage fige : un noeud par classe d'octets, non apprenable ----
    let mut p_end: Vec<Vec<C::V>> = Vec::with_capacity(m_e);
    let mut p_start: Vec<Vec<C::V>> = Vec::with_capacity(m_e);
    let mut unit_lens = vec![1usize; m_e];
    for cls in 0..c {
        let mut row = vec![zero; l];
        for &i in &eff.class_pos[cls] { row[i] = one; }
        p_start.push(row.clone());
        p_end.push(row);
    }
    for s in 0..cfg.n_span_slots {
        p_end.push(vec![zero; l]);
        p_start.push(vec![zero; l]);
        unit_lens[c + s] = 2;
    }

    // ---- regimes z : init partagee + brisure de symetrie par RANG ----
    let mut z: Vec<Vec<C::V>> = Vec::with_capacity(m);
    for e in 0..c {
        z.push((0..d).map(|j| ctx.addc(p.v[lay.z_init_e + j], sym_noise(e + 1, j + 3) * 0.2)).collect());
    }
    for s in 0..cfg.n_span_slots {
        z.push((0..d).map(|j| ctx.addc(p.v[lay.z_init_span + j], sym_noise(s + 17, j + 11) * 0.4)).collect());
    }
    for _ in 0..m_h {
        let n: Vec<f64> = (0..d).map(|_| rng.next_normal() * 0.25).collect();
        z.push((0..d).map(|j| ctx.addc(p.v[lay.z_init_h + j], n[j])).collect());
    }

    // ---- K(0) = 0 : aucune amorce bigramme, aucun pavage pre-cable ----
    let mut k = vec![vec![zero; m]; m];
    let mut b_h = vec![zero; m_h];
    let mut u = vec![vec![zero; m]; m];
    let mut rho = vec![vec![one, zero, zero]; m]; // miss=1, cont=0, fork=0
    let mut miss_pos = vec![one; l];

    let mut causes = Vec::new();
    let mut times = Vec::new();
    let mut diag = Vec::new();

    let mut snap = |ctx: &mut C, t: usize, causes: &mut Vec<Cause<C::V>>, times: &mut Vec<usize>| {
        let _ = ctx;
        if cfg.checkpoints.contains(&t) {
            causes.push(Cause {
                m_e, m_h, unit_lens: unit_lens.clone(),
                p_start: p_start.clone(), p_end: p_end.clone(),
                k: k.clone(), b_h: b_h.clone(), z: z.clone(),
            });
            times.push(t);
        }
    };
    // (la fermeture capture les Vec par reference mutable : voir note d'implementation)

    for t in 0..cfg.t_steps {
        // -------------------------------------------------------------------
        // 1. cristallisation de spans par conjonction
        // -------------------------------------------------------------------
        for slot in 0..cfg.n_span_slots {
            let mm = c + slot;
            let mut gin = Vec::with_capacity(d + 3);
            gin.extend_from_slice(&z[mm]);
            gin.extend_from_slice(&rho[mm]);
            let mut g = Vec::with_capacity(5);
            for h in 0..5 {
                let mut acc = p.v[lay.b_span_gate + h];
                for j in 0..(d + 3) {
                    let x = ctx.mul(p.v[lay.w_span_gate + h * (d + 3) + j], gin[j]);
                    acc = ctx.add(acc, x);
                }
                g.push(ctx.sigmoid(acc));
            }
            let (a0, a_eq, a_conj, a_miss, a_prune) = (g[0], g[1], g[2], g[3], g[4]);

            // attention sur les noeuds ancres precedents -> longueur du span (DISCRET)
            let qm = matvec(ctx, &p.v, lay.w_prev_q, d, d, &z[mm]);
            let inv_sd = 1.0 / (d as f64).sqrt();
            let mut logits = Vec::with_capacity(mm);
            for n in 0..mm {
                let kn = matvec(ctx, &p.v, lay.w_prev_k, d, d, &z[n]);
                let mut dot = ctx.cst(0.0);
                for j in 0..d { let x = ctx.mul(qm[j], kn[j]); dot = ctx.add(dot, x); }
                let s = ctx.scale(dot, inv_sd);
                logits.push(ctx.add(s, k[mm][n]));
            }
            let attn = ctx.softmax(&logits);
            let mut best_prev = 0usize; let mut bv = f64::NEG_INFINITY;
            for n in 0..mm { let v = ctx.val(attn[n]); if v > bv { bv = v; best_prev = n; } }
            unit_lens[mm] = (unit_lens[best_prev] + 1).clamp(2, cfg.max_span_len);

            let mut prev_end = vec![zero; l];
            for i in 0..l {
                let mut acc = zero;
                for n in 0..mm {
                    let x = ctx.mul(attn[n], p_end[n][i]);
                    acc = ctx.add(acc, x);
                }
                prev_end[i] = acc;
            }
            let shifted = eff.apply_adj(ctx, &prev_end);

            // recrutement sur les pics de residu relationnel
            let mut sl = Vec::with_capacity(l);
            for i in 0..l {
                let nz = ctx.addc(miss_pos[i], sym_noise(i, slot));
                sl.push(ctx.mul(gamma_seed, nz));
            }
            let seed = ctx.softmax(&sl);

            // base = ancre courante + recrutement, puis diffusion d'egalite
            let mut base = vec![zero; l];
            let mut bsum = ctx.cst(1e-6);
            for i in 0..l {
                let add = ctx.mul(a_miss, seed[i]);
                let b = ctx.add(p_end[mm][i], add);
                base[i] = b;
                bsum = ctx.add(bsum, b);
            }
            let eq_raw = eff.apply_eq(ctx, &base);
            let e_eq: Vec<C::V> = (0..l).map(|i| {
                let v = ctx.div(eq_raw[i], bsum);
                ctx.clamp(v, 0.0, 1.0)
            }).collect();

            let cont = span_cont_field(ctx, eff, &p_end[mm], unit_lens[mm]);

            let mut np = vec![zero; l];
            for i in 0..l {
                let t0 = ctx.mul(a0, p_end[mm][i]);
                let te = ctx.mul(a_eq, e_eq[i]);
                let cj = ctx.mul(shifted[i], e_eq[i]);   // <-- CONJONCTION
                let tc = ctx.mul(a_conj, cj);
                let tm = ctx.mul(a_miss, seed[i]);
                let pc = ctx.mul(cont[i], p_end[mm][i]);
                let tp = ctx.mul(a_prune, pc);
                let s1 = ctx.add(t0, te);
                let s2 = ctx.add(s1, tc);
                let s3 = ctx.add(s2, tm);
                let s4 = ctx.sub(s3, tp);
                np[i] = ctx.clamp(s4, 0.0, 1.0);
            }
            p_end[mm] = np;
            p_start[mm] = shift_start(ctx, eff, &p_end[mm], unit_lens[mm]);
        }

        // -------------------------------------------------------------------
        // 2. support creux, puis tout le reel sur ce support
        // -------------------------------------------------------------------
        let cause_now = Cause {
            m_e, m_h, unit_lens: unit_lens.clone(),
            p_start: p_start.clone(), p_end: p_end.clone(),
            k: k.clone(), b_h: b_h.clone(), z: z.clone(),
        };
        let sup = build_support(ctx, p, &cause_now, &rho, cfg.top_k);
        let env = envelopes(ctx, &cause_now, eff, &sup);
        let tr = truth(ctx, &cause_now, eff, &env, &sup);
        let obs = observe(ctx, &cause_now, eff, &tr, cfg.tau_temp, &sup);
        let a = activations(ctx, &obs, m_e);
        let rel = relational_residual(ctx, &cause_now, eff, &env, &tr);
        let fk = fork(ctx, &cause_now, &a, cfg.tau_temp);

        // -------------------------------------------------------------------
        // 3. deduction sous la TPM EXACTE + erreur de presence + sondage
        // -------------------------------------------------------------------
        let eta: Vec<f64> = (0..m).map(|_| rng.next_normal() * cfg.sigma_probe).collect();
        let mut a_probe = Vec::with_capacity(m);
        for n in 0..m {
            let e = ctx.scale(ctx.cst(eta[n]), probe_scale);
            let ap = ctx.add(a[n], e);
            a_probe.push(ctx.clamp(ap, 0.0, 1.0));
        }
        let mut a_hat = vec![zero; m];
        let mut a_hat_p = vec![zero; m];
        for t2 in 0..m {
            let bias = if t2 < m_e { zero } else { b_h[t2 - m_e] };
            let mut acc = bias;
            let mut accp = bias;
            for &n in &sup.in_n[t2] {
                let x = ctx.mul(k[t2][n], a[n]);
                acc = ctx.add(acc, x);
                let xp = ctx.mul(k[t2][n], a_probe[n]);
                accp = ctx.add(accp, xp);
            }
            a_hat[t2] = ctx.sigmoid(ctx.scale(acc, inv_tau));
            a_hat_p[t2] = ctx.sigmoid(ctx.scale(accp, inv_tau));
        }
        // cible = presence OBSERVEE (E seulement). Aucune identite d'unite.
        let mut err = vec![zero; m];
        for t2 in 0..m_e {
            err[t2] = ctx.sub(obs.a_obs[t2], a_hat[t2]);
        }
        // rappel abductif le long de K^T vers les latents
        for h in 0..m_h {
            let hg = m_e + h;
            let mut back = zero;
            for &t2 in &sup.out_n[hg] {
                if t2 >= m_e { continue; }
                let x = ctx.mul(k[t2][hg], err[t2]);
                back = ctx.add(back, x);
            }
            let ah = a[hg];
            let oma = ctx.sub(one, ah);
            let sd = ctx.mul(ah, oma);
            err[hg] = ctx.mul(back, sd);
        }
        let mut sens = vec![zero; m];
        for t2 in 0..m {
            let dd = ctx.sub(a_hat_p[t2], a_hat[t2]);
            sens[t2] = ctx.abs(dd);
        }

        // -------------------------------------------------------------------
        // 4. residu 3 canaux, RELATIONNEL (pas positionnel)
        // -------------------------------------------------------------------
        let mut new_rho = vec![vec![zero; 3]; m];
        for t2 in 0..m_e {
            let mut num = zero; let mut den = ctx.cst(1e-9);
            for &n in &sup.in_n[t2] {
                let ak = ctx.abs(k[t2][n]);
                let imt = ctx.sub(one, tr.tau[t2][n]);
                let x = ctx.mul(ak, imt);
                num = ctx.add(num, x);
                den = ctx.add(den, ak);
            }
            let cont = ctx.div(num, den);
            new_rho[t2] = vec![rel.miss_e[t2], cont, fk[t2]];
        }
        for h in 0..m_h {
            let hg = m_e + h;
            let mut w = ctx.cst(1e-9);
            let mut r0 = zero; let mut r1 = zero;
            for &t2 in &sup.out_n[hg] {
                if t2 >= m_e { continue; }
                let ak = ctx.abs(k[t2][hg]);
                w = ctx.add(w, ak);
                let x0 = ctx.mul(ak, new_rho[t2][0]); r0 = ctx.add(r0, x0);
                let x1 = ctx.mul(ak, new_rho[t2][1]); r1 = ctx.add(r1, x1);
            }
            let m0 = ctx.div(r0, w);
            let m1 = ctx.div(r1, w);
            new_rho[hg] = vec![m0, m1, fk[hg]];
        }
        rho = new_rho;
        for i in 0..l {
            let cv = if ctx.val(rel.cov_adj[i]) >= ctx.val(rel.cov_eq[i]) { rel.cov_adj[i] } else { rel.cov_eq[i] };
            miss_pos[i] = ctx.sub(one, cv);
        }

        // -------------------------------------------------------------------
        // 5. messages asymetriques sur z (W_to != W_bwd), sur le support
        // -------------------------------------------------------------------
        let wf: Vec<Vec<C::V>> = (0..m).map(|n| matvec(ctx, &p.v, lay.w_to, d, d, &z[n])).collect();
        let wb: Vec<Vec<C::V>> = (0..m).map(|n| matvec(ctx, &p.v, lay.w_bwd, d, d, &z[n])).collect();
        let inv_m = 1.0 / m as f64;
        let mut new_z = vec![vec![zero; d]; m];
        for t2 in 0..m {
            let sv = matvec(ctx, &p.v, lay.w_self, d, d, &z[t2]);
            let rv = matvec(ctx, &p.v, lay.w_rho, d, 3, &rho[t2]);
            let mut ub = zero;
            for &n in &sup.in_n[t2] { ub = ctx.add(ub, u[t2][n]); }
            let ub = ctx.scale(ub, inv_m);
            let mut mf = vec![zero; d];
            let mut mb = vec![zero; d];
            for &n in &sup.in_n[t2] {
                let kf = ctx.tanh(k[t2][n]);
                for j in 0..d { let x = ctx.mul(kf, wf[n][j]); mf[j] = ctx.add(mf[j], x); }
            }
            for &n in &sup.out_n[t2] {
                let kb = ctx.tanh(k[n][t2]);
                for j in 0..d { let x = ctx.mul(kb, wb[n][j]); mb[j] = ctx.add(mb[j], x); }
            }
            let noise: Vec<f64> = (0..d).map(|_| rng.next_normal() * 0.03).collect();
            for j in 0..d {
                let f = ctx.scale(mf[j], inv_m);
                let b = ctx.scale(mb[j], inv_m);
                let wu = ctx.mul(p.v[lay.w_u + j], ub);
                let s1 = ctx.add(sv[j], f);
                let s2 = ctx.add(s1, b);
                let s3 = ctx.add(s2, rv[j]);
                let s4 = ctx.sub(s3, wu);
                let s5 = ctx.add(s4, p.v[lay.b_z + j]);
                let s6 = ctx.addc(s5, noise[j]);
                let act = ctx.tanh(s6);
                let keep = ctx.mul(one_m_lz, z[t2][j]);
                let upd = ctx.mul(lambda_z, act);
                new_z[t2][j] = ctx.add(keep, upd);
            }
        }
        z = new_z;

        // -------------------------------------------------------------------
        // 6. fatigue sur les ARETES (jamais sur les positions de E)
        // -------------------------------------------------------------------
        for t2 in 0..m {
            let ks = ctx.mul(kappa_sens, sens[t2]);
            let fail = ctx.add(rho[t2][1], ks);
            for &n in &sup.in_n[t2] {
                let ak = ctx.abs(k[t2][n]);
                let aka = ctx.mul(ak, a[n]);
                let om = ctx.mul(aka, fail);
                let keep = ctx.mul(one_m_gu, u[t2][n]);
                let add = ctx.mul(gamma_u, om);
                let un = ctx.add(keep, add);
                u[t2][n] = ctx.clamp(un, 0.0, 2.0);
            }
        }

        // -------------------------------------------------------------------
        // 7. sculpture de K : psi_theta sur le SUPPORT seulement
        // -------------------------------------------------------------------
        let ie = in_edge(&cfg);
        let mut ein = vec![zero; ie];
        for t2 in 0..m {
            for &n in &sup.in_n[t2] {
                let head = if t2 < m_e && n < m_e { 0 }
                    else if t2 < m_e { 1 }
                    else if n < m_e { 2 } else { 3 };
                let corr = ctx.mul(err[t2], a[n]);
                let probe = ctx.mul(sens[t2], a[n]);
                let mut i = 0;
                for j in 0..d { ein[i] = z[t2][j]; i += 1; }
                for j in 0..d { ein[i] = z[n][j]; i += 1; }
                for j in 0..3 { ein[i] = rho[t2][j]; i += 1; }
                for j in 0..3 { ein[i] = rho[n][j]; i += 1; }
                ein[i]     = ctx.scale(k[t2][n], 0.1);
                ein[i + 1] = u[t2][n];
                ein[i + 2] = corr;
                ein[i + 3] = probe;
                ein[i + 4] = tr.tau[t2][n];      // veracite signee de l'arete
                ein[i + 5] = tr.v_pos[t2][n];    // relation positive brute
                ein[i + 6] = a[t2];
                ein[i + 7] = a[n];
                let psi = mlp_head(ctx, &p.v, lay.psi_w1, lay.psi_b1, lay.psi_w2, lay.psi_b2,
                                   cfg.h_edge, ie, &ein, head);
                let direct = ctx.mul(kappa_abd, corr);
                let drive = ctx.add(psi, direct);
                let step = ctx.mul(eta_k, drive);
                let decayed = ctx.mul(one_m_dk, k[t2][n]);
                let added = ctx.add(decayed, step);
                let uk = ctx.mul(u[t2][n], k[t2][n]);
                let rep = ctx.mul(beta_u, uk);
                k[t2][n] = ctx.sub(added, rep);
            }
        }
        // hors support : decroissance seule (definition du top-k, pas un raccourci)
        for t2 in 0..m {
            let mut on = vec![false; m];
            for &n in &sup.in_n[t2] { on[n] = true; }
            for n in 0..m {
                if !on[n] && ctx.val(k[t2][n]) != 0.0 {
                    k[t2][n] = ctx.mul(one_m_dk, k[t2][n]);
                }
            }
        }
        project_and_prune(ctx, &mut k, cfg.w_max_l1);

        // -------------------------------------------------------------------
        // 8. biais LATENTS seulement (b_E n'existe pas)
        // -------------------------------------------------------------------
        let ib = in_bias(&cfg);
        let mut bin = vec![zero; ib];
        let cap = b_h_cap(&cfg);
        for h in 0..m_h {
            let hg = m_e + h;
            for j in 0..d { bin[j] = z[hg][j]; }
            for j in 0..3 { bin[d + j] = rho[hg][j]; }
            bin[d + 3] = ctx.scale(b_h[h], 0.1);
            bin[d + 4] = err[hg];
            let dh = mlp_head(ctx, &p.v, lay.phi_w1, lay.phi_b1, lay.phi_w2, lay.phi_b2,
                              cfg.h_bias, ib, &bin, 0);
            let st = ctx.mul(eta_b, dh);
            let nb = ctx.add(b_h[h], st);
            b_h[h] = ctx.clamp(nb, -cap, cap);
        }

        // -------------------------------------------------------------------
        // 9. diagnostic + snapshot
        // -------------------------------------------------------------------
        let nnz: usize = (0..m).map(|t2| (0..m).filter(|&n| ctx.val(k[t2][n]) != 0.0).count()).sum();
        let um: f64 = (0..m).map(|t2| (0..m).map(|n| ctx.val(u[t2][n])).sum::<f64>()).sum::<f64>()
            / (m * m) as f64;
        diag.push(StepDiag {
            t: t + 1, nnz,
            obs_on: obs.s_obs.iter().filter(|&&b| b).count(),
            r_rel: ctx.val(rel.r_rel), r_adj: ctx.val(rel.r_adj), r_eq: ctx.val(rel.r_eq),
            fork_max: fk.iter().map(|&v| ctx.val(v)).fold(0.0f64, f64::max),
            u_mean: um,
            spans_pure: (c..m_e).filter(|&mm| ctx.val(obs.purity[mm]) > 0.85).count(),
        });
        if cfg.checkpoints.contains(&(t + 1)) {
            causes.push(Cause {
                m_e, m_h, unit_lens: unit_lens.clone(),
                p_start: p_start.clone(), p_end: p_end.clone(),
                k: k.clone(), b_h: b_h.clone(), z: z.clone(),
            });
            times.push(t + 1);
        }
    }

    SeekTrace { causes, times, diag, m_e, m_h }
}