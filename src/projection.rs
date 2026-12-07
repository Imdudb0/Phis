//! Projection(H,E) — face catalytique, version VERROUILLEE par la critique :
//!   (a) FERMETURE a horizon T (pas acceleration t_fast), mesuree sur les
//!       fenetres ou E seul a sa coupure la moins chere (la boucle ouverte).
//!   (b) straight-through : emission dure en valeur, gradient de q.
//!   (c) AUCUNE normalisation L_eff : ni penalite ni prime de longueur.
//!
//!   P_cat(Y,E) = C_T(E|Y) - sg[ max(C_T(E), C_T(E|E)) ]
//!
//! La face referentielle P_ref n'est PAS ici : les fenetres WinKind::Proj sont
//! deja dans J_v2 via sample_windows, donc dans phi_mean.
//!
//! (C13) alphabet de Y⊕E fixe a celui de E => correspondance des noeuds par
//!       IDENTITE. La cause re-lue est ensuite RESTREINTE a la moitie E par
//!       decalage des ancres : la mesure est strictement sur E.
//! (C14) les rangées de B_Y sont DURES (one-hot straight-through). alpha_alive
//!       ne les multiplie PAS : il ne fait que tronquer. Sinon alpha<1 rendrait
//!       les ancres impures et creerait une prime a la longueur (MDL inverse).
//!       CONSEQUENCE ASSUMEE : out_kappa_stop / out_theta_stop ne recoivent
//!       AUCUN gradient de J. Ils sont fixes par le budget d'emission.

use crate::autodiff::Rng64;
use crate::calc::Calc;
use crate::jv2::{eval_on_windows, Jv2Config, Jv2Report};
use crate::seeker::{seek, SeekParams};
use crate::veracity::{Cause, Eff};
use crate::windows::Window;

const LATENT_ROUTING_STEPS: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct ProjConfig {
    pub max_out_bytes: usize,
    /// nombre de fenetres les plus faibles de E seul retenues pour la fermeture.
    pub n_weak: usize,
}

impl Default for ProjConfig {
    fn default() -> Self { ProjConfig { max_out_bytes: 32, n_weak: 3 } }
}

// ===========================================================================
// profils d'octets par noeud (Q_E), sans aucun poids appris
// ===========================================================================

/// prof[m][off][b] : distribution sur l'alphabet a l'offset `off` du span m.
/// Differentiable a la fois par p_end et par eff.rows (donc par Y).
pub fn unit_profiles<C: Calc>(
    ctx: &mut C,
    eff: &Eff<C::V>,
    cause: &Cause<C::V>,
) -> Vec<Vec<Vec<C::V>>> {
    let zero = ctx.cst(0.0);
    let one = ctx.cst(1.0);
    let c = eff.c;
    let mut out = Vec::with_capacity(cause.m_e);
    for m in 0..cause.m_e {
        let lm = cause.unit_lens[m].max(1);
        if m < c {
            let mut r = vec![zero; c];
            r[m] = one;
            out.push(vec![r]);
            continue;
        }
        let mut prof = vec![vec![zero; c]; lm];
        let mut wsum = zero;
        if lm <= eff.l {
            for e in (lm - 1)..eff.l {
                let s = e + 1 - lm;
                if !eff.chain_ok(s, e) { continue; }
                let w = cause.p_end[m][e];
                if ctx.val(w) <= 1e-12 { continue; }
                wsum = ctx.add(wsum, w);
                for off in 0..lm {
                    let bp = s + off;
                    eff.add_to_class(ctx, &mut prof[off], bp, w);
                }
            }
        }
        if ctx.val(wsum) > 1e-12 {
            for off in 0..lm {
                let mut s = zero;
                for b in 0..c { s = ctx.add(s, prof[off][b]); }
                if ctx.val(s) > 1e-12 {
                    for b in 0..c {
                        let v = ctx.div(prof[off][b], s);
                        prof[off][b] = v;
                    }
                } else {
                    let u = 1.0 / c as f64;
                    for b in 0..c { prof[off][b] = ctx.cst(u); }
                }
            }
        } else {
            let u = 1.0 / c as f64;
            for off in 0..lm { for b in 0..c { prof[off][b] = ctx.cst(u); } }
        }
        out.push(prof);
    }
    out
}

// ===========================================================================
// depliement a double onde sur K(T) — zero decodeur autoregressif
// ===========================================================================

pub struct Unfold<V> {
    pub rows: Vec<Vec<V>>,   // |Y| x c, DURES (straight-through)
    pub classes: Vec<usize>,
    pub bytes: Vec<u8>,
}

pub fn unfold<C: Calc>(
    ctx: &mut C,
    p: &SeekParams<C::V>,
    cause: &Cause<C::V>,
    rho: &[Vec<C::V>],
    eff: &Eff<C::V>,
    prof: &[Vec<Vec<C::V>>],
    max_out_bytes: usize,
) -> Unfold<C::V> {
    let lay = p.lay;
    let d = p.cfg.d_z;
    let m_e = cause.m_e;
    let m_h = cause.m_h;
    let c = eff.c;
    let zero = ctx.cst(0.0);
    let one = ctx.cst(1.0);

    let th = crate::seeker_softplus(ctx, p.v[lay.out_tau_h]);
    let tau_h = ctx.addc(th, 0.25);
    let te = crate::seeker_softplus(ctx, p.v[lay.out_tau_e]);
    let tau_e = ctx.addc(te, 0.25);
    let beta_h = crate::seeker_softplus(ctx, p.v[lay.out_beta_h]);
    let beta_e = crate::seeker_softplus(ctx, p.v[lay.out_beta_e]);
    let gh = ctx.sigmoid(p.v[lay.out_gamma_h]);
    let gh_s = ctx.scale(gh, 0.40);
    let gamma_h = ctx.addc(gh_s, 0.05);
    let one_m_gh = ctx.sub(one, gamma_h);
    let ge = ctx.sigmoid(p.v[lay.out_gamma_e]);
    let ge_s = ctx.scale(ge, 0.65);
    let gamma_e = ctx.addc(ge_s, 0.30);
    let one_m_ge = ctx.sub(one, gamma_e);
    let ks = crate::seeker_softplus(ctx, p.v[lay.out_kappa_stop]);
    let kappa_stop = ctx.addc(ks, 0.25);
    let theta_stop = p.v[lay.out_theta_stop];
    let mix_ee = ctx.sigmoid(p.v[lay.out_mix_ee]);
    let mix_he = ctx.sigmoid(p.v[lay.out_mix_he]);

    // tete equivoquante : d + 3 scalaires, aucune identite d'octet
    let mut s_e = Vec::with_capacity(m_e);
    let mut s_h = Vec::with_capacity(m_h);
    for m in 0..m_e + m_h {
        let mut sc = zero;
        for k in 0..d {
            let t = ctx.mul(p.v[lay.out_w_z + k], cause.z[m][k]);
            sc = ctx.add(sc, t);
        }
        for k in 0..3 {
            let t = ctx.mul(p.v[lay.out_w_rho + k], rho[m][k]);
            sc = ctx.add(sc, t);
        }
        if m < m_e { s_e.push(sc); } else { s_h.push(sc); }
    }
    let mut w_e = ctx.softmax(&s_e);
    let mut w_h = if m_h > 0 { ctx.softmax(&s_h) } else { Vec::new() };

    let mut v_e = vec![zero; m_e];
    let mut v_h = vec![zero; m_h];
    let mut alpha_alive = one;
    let mut rows: Vec<Vec<C::V>> = Vec::new();
    let mut classes = Vec::new();
    let mut bytes = Vec::new();

    for _step in 0..max_out_bytes.max(1) {
        if rows.len() >= max_out_bytes { break; }

        // routage latent silencieux
        if m_h > 0 {
            for _r in 0..LATENT_ROUTING_STEPS {
                let mut l_h = Vec::with_capacity(m_h);
                for i in 0..m_h {
                    let mut acc = cause.b_h[i];
                    for j in 0..m_h {
                        let t = ctx.mul(cause.k[m_e + i][m_e + j], w_h[j]);
                        acc = ctx.add(acc, t);
                    }
                    let mut from_e = zero;
                    for n in 0..m_e {
                        let t = ctx.mul(cause.k[m_e + i][n], w_e[n]);
                        from_e = ctx.add(from_e, t);
                    }
                    let sc = ctx.mul(mix_he, from_e);
                    let a1 = ctx.add(acc, sc);
                    let fat = ctx.mul(beta_h, v_h[i]);
                    let a2 = ctx.sub(a1, fat);
                    l_h.push(ctx.div(a2, tau_h));
                }
                w_h = ctx.softmax(&l_h);
            }
        }

        // projection sur la surface ancree. b_E = 0 structurel : pas de terme.
        let mut l_e_raw = Vec::with_capacity(m_e);
        let mut l_e_sc = Vec::with_capacity(m_e);
        for m in 0..m_e {
            let mut from_ee = zero;
            for n in 0..m_e {
                let t = ctx.mul(cause.k[m][n], w_e[n]);
                from_ee = ctx.add(from_ee, t);
            }
            let acc0 = ctx.mul(mix_ee, from_ee);
            let mut acc = acc0;
            for j in 0..m_h {
                let t = ctx.mul(cause.k[m][m_e + j], w_h[j]);
                acc = ctx.add(acc, t);
            }
            let fat = ctx.mul(beta_e, v_e[m]);
            let a2 = ctx.sub(acc, fat);
            l_e_raw.push(a2);
            l_e_sc.push(ctx.div(a2, tau_e));
        }
        w_e = ctx.softmax(&l_e_sc);

        // arret naturel (discret, sans gradient : assume)
        let force_d = ctx.logsumexp(&l_e_raw);
        let diff = ctx.sub(force_d, theta_stop);
        let gate_in = ctx.mul(kappa_stop, diff);
        let alive = ctx.sigmoid(gate_in);
        alpha_alive = ctx.mul(alpha_alive, alive);
        if ctx.val(alpha_alive) < 0.5 { break; }

        // (b) straight-through sur le noeud, puis sur l'octet
        let w_st = ctx.st_onehot(&w_e);
        let mut m_star = 0usize;
        for m in 0..m_e { if ctx.val(w_st[m]) > 0.5 { m_star = m; break; } }
        let lm = prof[m_star].len();
        for off in 0..lm {
            if rows.len() >= max_out_bytes { break; }
            let mut q = vec![zero; c];
            for m in 0..m_e {
                if ctx.val(w_st[m]) == 0.0 { continue; }
                let pm = &prof[m];
                let o = off.min(pm.len() - 1);
                for b in 0..c {
                    let t = ctx.mul(w_st[m], pm[o][b]);
                    q[b] = ctx.add(q[b], t);
                }
            }
            let oh = ctx.st_onehot(&q);
            let mut best = 0usize;
            for b in 0..c { if ctx.val(oh[b]) > 0.5 { best = b; break; } }
            // (C14) rangee DURE, non multipliee par alpha_alive
            rows.push(oh);
            classes.push(best);
            bytes.push(eff.byte_of[best]);
        }

        for m in 0..m_e {
            let keep = ctx.mul(one_m_ge, v_e[m]);
            v_e[m] = ctx.add(keep, w_e[m]);
        }
        for i in 0..m_h {
            let keep = ctx.mul(one_m_gh, v_h[i]);
            v_h[i] = ctx.add(keep, w_h[i]);
        }
    }

    Unfold { rows, classes, bytes }
}

// ===========================================================================
// fermeture : les fenetres les plus faibles de E seul
// ===========================================================================

fn weakest_windows(rep: &Jv2Report, n: usize) -> Vec<Window> {
    let mut idx: Vec<usize> = (0..rep.windows.len()).collect();
    idx.sort_by(|&a, &b| {
        rep.windows[a].value.partial_cmp(&rep.windows[b].value)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.iter().take(n).map(|&i| {
        let w = &rep.windows[i];
        let nodes = w.nodes.clone();
        let is_e: Vec<bool> = nodes.iter().map(|&g| rep_is_e(w, g)).collect();
        let e_local: Vec<usize> = (0..nodes.len()).filter(|&i| is_e[i]).collect();
        let h_local: Vec<usize> = (0..nodes.len()).filter(|&i| !is_e[i]).collect();
        Window { nodes, is_e, e_local, h_local, kind: w.kind }
    }).collect()
}

/// Le rapport ne stocke pas m_e ; on le retrouve via n_e et les indices locaux.
/// `WindowReport.n_e` compte les ancres : les n_e plus petits indices sont V_E
/// puisque sample_windows trie les noeuds et que V_E precede V_H.
#[inline]
fn rep_is_e(w: &crate::jv2::WindowReport, g: usize) -> bool {
    let _ = w;
    // rempli par l'appelant via m_e : voir `weakest_windows_with_me`
    g < usize::MAX
}

/// Version correcte : m_e est fourni explicitement (connu de SeekTrace).
pub fn weakest_windows_with_me(rep: &Jv2Report, n: usize, m_e: usize) -> Vec<Window> {
    let mut idx: Vec<usize> = (0..rep.windows.len()).collect();
    idx.sort_by(|&a, &b| {
        rep.windows[a].value.partial_cmp(&rep.windows[b].value)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.iter().take(n).map(|&i| {
        let w = &rep.windows[i];
        let nodes = w.nodes.clone();
        let is_e: Vec<bool> = nodes.iter().map(|&g| g < m_e).collect();
        let e_local: Vec<usize> = (0..nodes.len()).filter(|&i| is_e[i]).collect();
        let h_local: Vec<usize> = (0..nodes.len()).filter(|&i| !is_e[i]).collect();
        Window { nodes, is_e, e_local, h_local, kind: w.kind }
    }).collect()
}

/// Restreint la cause re-lue a la moitie E : decalage des ancres de ly.
/// Differentiable (simple selection de Vars), et strictement sur E.
fn restrict_to_e<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    ly: usize,
    le: usize,
) -> Cause<C::V> {
    let zero = ctx.cst(0.0);
    let cut = |m: &[Vec<C::V>]| -> Vec<Vec<C::V>> {
        m.iter().map(|r| {
            (0..le).map(|i| if i + ly < r.len() { r[i + ly] } else { zero }).collect()
        }).collect()
    };
    Cause {
        m_e: cause.m_e, m_h: cause.m_h, unit_lens: cause.unit_lens.clone(),
        p_start: cut(&cause.p_start), p_end: cut(&cause.p_end),
        k: cause.k.clone(), b_h: cause.b_h.clone(), z: cause.z.clone(),
    }
}

// ===========================================================================
// P_cat
// ===========================================================================

#[derive(Clone, Debug)]
pub struct ProjReport {
    pub p_cat: f64,
    pub c_e_given_y: f64,
    pub c_e_alone: f64,
    pub c_e_given_e: f64,
    pub base: f64,
    pub y_len: usize,
    pub y_bytes: Vec<u8>,
    pub n_weak: usize,
    pub ck_y: Jv2Report,
}

pub fn eval_projection<C: Calc>(
    ctx: &mut C,
    p_train: &SeekParams<C::V>,
    p_raw: &SeekParams<f64>,
    cause_e: &Cause<C::V>,
    rho_e: &[Vec<C::V>],
    eff_e: &Eff<C::V>,
    rep_e: &Jv2Report,
    jcfg: &Jv2Config,
    pcfg: &ProjConfig,
    seed: u64,
) -> (C::V, ProjReport) {
    let m_e = cause_e.m_e;
    let prof = unit_profiles(ctx, eff_e, cause_e);
    let unf = unfold(ctx, p_train, cause_e, rho_e, eff_e, &prof, pcfg.max_out_bytes);
    let ly = unf.rows.len();

    // fenetres gelées : les plus faibles de E seul (la boucle laissée ouverte)
    let weak = weakest_windows_with_me(rep_e, pcfg.n_weak, m_e);
    let c_e_alone: f64 = if weak.is_empty() { 0.0 } else {
        let ids: Vec<Vec<usize>> = weak.iter().map(|w| w.nodes.clone()).collect();
        let sel: Vec<f64> = rep_e.windows.iter()
            .filter(|w| ids.contains(&w.nodes)).map(|w| w.value).collect();
        sel.iter().sum::<f64>() / sel.len().max(1) as f64
    };

    // ---- re-lecture GELEE a horizon T complet sur Y ⊕ E ----
    let eff_ye = Eff::concat_soft(ctx, &unf.rows, eff_e);
    let p_frozen = SeekParams {
        cfg: p_raw.cfg, lay: p_raw.lay,
        v: p_raw.v.iter().map(|&x| ctx.cst(x)).collect(),
    };
    let mut rng_ye = Rng64::new(seed ^ 0x9E37_79B9);
    let tr_ye = seek(ctx, &p_frozen, &eff_ye, &mut rng_ye);
    let cause_ye_full = &tr_ye.causes[tr_ye.causes.len() - 1];
    let cause_ye = restrict_to_e(ctx, cause_ye_full, ly, eff_e.l);
    let (c_ye_var, ck_y) =
        eval_on_windows(ctx, &cause_ye, eff_e, jcfg, seed ^ 0x517C_C1B7, Some(&weak));
    let c_e_given_y = ctx.val(c_ye_var);

    // ---- référence verbatim Y := E, entièrement en f64 (détachée) ----
    let c_e_given_e = {
        let mut c = crate::calc::F64;
        let eff_e_f = Eff::hard(&mut c, &eff_e.bytes());
        let eff_ee = Eff::concat_hard(&mut c, &eff_e.bytes(), &eff_e_f);
        let pf = SeekParams::lift(&mut c, p_raw);
        let mut r = Rng64::new(seed ^ 0x9E37_79B9);
        let tr = seek(&mut c, &pf, &eff_ee, &mut r);
        let cf = &tr.causes[tr.causes.len() - 1];
        let cv = restrict_to_e(&mut c, cf, eff_e.l, eff_e.l);
        let (v, _) = eval_on_windows(&mut c, &cv, &eff_e_f, jcfg,
                                     seed ^ 0x517C_C1B7, Some(&weak));
        v
    };

    let base = c_e_alone.max(c_e_given_e);
    let base_c = ctx.cst(base);
    let p_cat = ctx.sub(c_ye_var, base_c);

    (p_cat, ProjReport {
        p_cat: c_e_given_y - base,
        c_e_given_y, c_e_alone, c_e_given_e, base,
        y_len: ly, y_bytes: unf.bytes, n_weak: weak.len(), ck_y,
    })
}