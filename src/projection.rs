use crate::autodiff::{Rng64, Tape, Var};
use crate::model::{ParamLayout, Params, ParamsVar, SculptedCauseF64, SculptedCauseVar};
use crate::phi_sharp::{eval_phi_sharp_differentiable, eval_phi_sharp_f64, PhiSharpReport};
use crate::seeker::{seek_differentiable, seek_fast};
use crate::seq::{HardSoftSeq, SeqData, SoftSeq};
const LATENT_ROUTING_STEPS: usize = 2;
#[derive(Clone, Copy, Debug, Default)]
pub struct ProjAuxStats {
    pub div_score: f64,
    pub rep_excess: f64,
    pub stop_pen: f64,
    pub alive_frac: f64,
    pub aux_collapse: f64,
    pub aux_stop: f64,
}

fn row_renorm_var(tape: &mut Tape, row: &[Var]) -> Vec<Var> {
    let s = tape.sum(row);
    let s = tape.add_const(s, 1e-12);
    row.iter().map(|&v| tape.div(v, s)).collect()
}
fn row_renorm_f64(row: &[f64]) -> Vec<f64> {
    let s: f64 = row.iter().sum::<f64>() + 1e-12;
    row.iter().map(|&v| v / s).collect()
}
fn ptr_scores_var(
    tape: &mut Tape, cause: &SculptedCauseVar, seq: &SeqData,
    m_star: usize, w_h: &[Var], tau: Var,
) -> Vec<Var> {
    let occs = &cause.unit_seq.unit_occ_ends[m_star];
    let len_m = cause.unit_seq.unit_lens[m_star].max(1);
    let l = seq.y.len();
    let d = cause.z_e[0].len();
    let zero = tape.constant(0.0);
    let mut ctx = vec![zero; d];
    for j in 0..cause.m_h {
        for k in 0..d {
            let t = tape.mul(w_h[j], cause.z_h[j][k]);
            ctx[k] = tape.add(ctx[k], t);
        }
    }
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let one_c = tape.constant(1.0);
    let inv_tau = tape.div(one_c, tau);
    let mut out = Vec::with_capacity(occs.len());
    for &e in occs {
        let s = e + 1 - len_m;
        let mut sc = zero;
        let mut key = vec![zero; d];
        if e + 1 < l {
            let nk = seq.y[e + 1];
            sc = tape.add(sc, cause.k_ee[nk][m_star]);
            for k in 0..d {
                key[k] = tape.add(key[k], cause.z_e[nk][k]);
            }
        }
        if s > 0 {
            let pk = seq.y[s - 1];
            sc = tape.add(sc, cause.k_ee[m_star][pk]);
            for k in 0..d {
                key[k] = tape.add(key[k], cause.z_e[pk][k]);
            }
        }
        let dot = tape.dot(&ctx, &key);
        let dot_s = tape.scale(dot, inv_sqrt_d);
        sc = tape.add(sc, dot_s);
        let scored = tape.mul(sc, inv_tau);
        out.push(scored);
    }
    out
}
fn ptr_scores_f64(
    cause: &SculptedCauseF64, seq: &SeqData,
    m_star: usize, w_h: &[f64], tau: f64,
) -> Vec<f64> {
    let occs = &cause.unit_seq.unit_occ_ends[m_star];
    let len_m = cause.unit_seq.unit_lens[m_star].max(1);
    let l = seq.y.len();
    let d = cause.z_e[0].len();
    let mut ctx = vec![0.0; d];
    for j in 0..cause.m_h {
        for k in 0..d { ctx[k] += w_h[j] * cause.z_h[j][k]; }
    }
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let inv_tau = 1.0 / tau;
    let mut out = Vec::with_capacity(occs.len());
    for &e in occs {
        let s = e + 1 - len_m;
        let mut sc = 0.0;
        let mut key = vec![0.0; d];
        if e + 1 < l {
            let nk = seq.y[e + 1];
            sc += cause.k_ee[nk][m_star];
            for k in 0..d { key[k] += cause.z_e[nk][k]; }
        }
        if s > 0 {
            let pk = seq.y[s - 1];
            sc += cause.k_ee[m_star][pk];
            for k in 0..d { key[k] += cause.z_e[pk][k]; }
        }
        let dot: f64 = ctx.iter().zip(key.iter()).map(|(a, b)| a * b).sum();
        sc += dot * inv_sqrt_d;
        out.push(sc * inv_tau);
    }
    out
}

fn rep_e_of(seq: &SeqData) -> f64 {
    let n = seq.y.len().saturating_sub(1).max(1);
    let same = (0..seq.y.len() - 1).filter(|&t| seq.y[t] == seq.y[t + 1]).count();
    same as f64 / n as f64
}
fn projection_aux_var(
    tape: &mut Tape, b_y: &[Vec<Var>], alphas: &[Var], seq: &SeqData, max_out: usize,
) -> (Var, Var, ProjAuxStats) {
    let zero = tape.constant(0.0);
    let one = tape.constant(1.0);
    let ly = b_y.len();
    if ly == 0 { return (zero, zero, ProjAuxStats::default()); }
    let c = seq.c;
    let r: Vec<Vec<Var>> = b_y.iter().map(|row| row_renorm_var(tape, row)).collect();
    let mut q_y = vec![zero; c];
    for t in 0..ly { for k in 0..c { q_y[k] = tape.add(q_y[k], r[t][k]); } }
    let inv_ly = 1.0 / ly as f64;
    for k in 0..c { q_y[k] = tape.scale(q_y[k], inv_ly); }
    let mut h_y = zero;
    for k in 0..c {
        let p = tape.clamp(q_y[k], 1e-12, 1.0);
        let lp = tape.log2_safe(p);
        let t = tape.mul(p, lp);
        h_y = tape.sub(h_y, t);
    }
    let h_e = (-seq.l0).max(1e-6);
    let h_e_c = tape.constant(h_e);
    let div_raw = tape.div(h_y, h_e_c);
    let div = tape.clamp(div_raw, 0.0, 1.0);
    let div_target = tape.constant(0.85);
    let div_gap = tape.sub(div_target, div);
    let div_hinge = tape.relu(div_gap);
    let mut rep_y = zero;
    if ly >= 2 {
        for t in 0..ly - 1 {
            let mut dot = zero;
            for k in 0..c {
                let p = tape.mul(r[t][k], r[t + 1][k]);
                dot = tape.add(dot, p);
            }
            rep_y = tape.add(rep_y, dot);
        }
        rep_y = tape.scale(rep_y, 1.0 / (ly - 1) as f64);
    }
    let rep_e = rep_e_of(seq);
    let rep_shift = tape.add_const(rep_y, -(rep_e + 0.10));
    let rep_excess = tape.relu(rep_shift);
    let rep_w = tape.scale(rep_excess, 0.5);
    let collapse_sum = tape.add(div_hinge, rep_w);
    let aux_collapse = tape.neg(collapse_sum);
    let mut not_cov = vec![one; c];
    let mut stop_pen = zero;
    let mut alive_sum = zero;
    for t in 0..ly {
        alive_sum = tape.add(alive_sum, alphas[t]);
        if t >= 1 {
            let mut nov = zero;
            for k in 0..c {
                let p = tape.mul(r[t][k], not_cov[k]);
                nov = tape.add(nov, p);
            }
            let waste = tape.sub(one, nov);
            let pen = tape.mul(alphas[t], waste);
            stop_pen = tape.add(stop_pen, pen);
        }
        for k in 0..c {
            let keep = tape.sub(one, r[t][k]);
            not_cov[k] = tape.mul(not_cov[k], keep);
        }
    }
    let n_pen = ly.saturating_sub(1).max(1) as f64;
    stop_pen = tape.scale(stop_pen, 1.0 / n_pen);
    let alive_frac = tape.scale(alive_sum, 1.0 / max_out.max(1) as f64);
    let t_c = tape.constant(0.85);
    let dg_raw = tape.div(div, t_c);
    let div_gate = tape.clamp(dg_raw, 0.0, 1.0);
    let deficit = tape.sub(one, div_gate);
    let growth = tape.mul(alive_frac, deficit); 
    let brevity = tape.mul(stop_pen, div_gate);
    let aux_stop = tape.sub(growth, brevity);
    let stats = ProjAuxStats {
        div_score: tape.val(div),
        rep_excess: tape.val(rep_excess),
        stop_pen: tape.val(stop_pen),
        alive_frac: tape.val(alive_frac),
        aux_collapse: tape.val(aux_collapse),
        aux_stop: tape.val(aux_stop),
    };
    (aux_collapse, aux_stop, stats)
}
fn projection_aux_f64(
    b_y: &[Vec<f64>], alphas: &[f64], seq: &SeqData, max_out: usize,
) -> (f64, f64, ProjAuxStats) {
    let ly = b_y.len();
    if ly == 0 { return (0.0, 0.0, ProjAuxStats::default()); }
    let c = seq.c;
    let r: Vec<Vec<f64>> = b_y.iter().map(|row| row_renorm_f64(row)).collect();
    let mut q_y = vec![0.0; c];
    for t in 0..ly { for k in 0..c { q_y[k] += r[t][k]; } }
    for k in 0..c { q_y[k] /= ly as f64; }
    let mut h_y = 0.0;
    for k in 0..c {
        let p = q_y[k].clamp(1e-12, 1.0);
        h_y -= p * p.log2();
    }
    let h_e = (-seq.l0).max(1e-6);
    let div = (h_y / h_e).clamp(0.0, 1.0);
    let div_hinge = (0.85 - div).max(0.0);
    let mut rep_y = 0.0;
    if ly >= 2 {
        for t in 0..ly - 1 {
            let dot: f64 = (0..c).map(|k| r[t][k] * r[t + 1][k]).sum();
            rep_y += dot;
        }
        rep_y /= (ly - 1) as f64;
    }
    let rep_e = rep_e_of(seq);
    let rep_excess = (rep_y - rep_e - 0.10).max(0.0);
    let aux_collapse = -(div_hinge + 0.5 * rep_excess);
    let mut not_cov = vec![1.0; c];
    let mut stop_pen = 0.0;
    let mut alive_sum = 0.0;
    for t in 0..ly {
        alive_sum += alphas[t];
        if t >= 1 {
            let nov: f64 = (0..c).map(|k| r[t][k] * not_cov[k]).sum();
            stop_pen += alphas[t] * (1.0 - nov);
        }
        for k in 0..c { not_cov[k] *= 1.0 - r[t][k]; }
    }
    stop_pen /= ly.saturating_sub(1).max(1) as f64;
    let alive_frac = alive_sum / max_out.max(1) as f64;
    let div_gate = (div / 0.85).clamp(0.0, 1.0);
    let deficit = 1.0 - div_gate;
    let growth = alive_frac * deficit;
    let brevity = stop_pen * div_gate;
    let aux_stop = growth - brevity;
    let stats = ProjAuxStats { div_score: div, rep_excess, stop_pen, alive_frac, aux_collapse, aux_stop };
    (aux_collapse, aux_stop, stats)
}
#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}
#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}
fn softplus_var(tape: &mut Tape, x: Var) -> Var {
    let v = tape.val(x);
    if v > 20.0 {
        x
    } else {
        let ex = tape.exp(x);
        let one_ex = tape.add_const(ex, 1.0);
        tape.ln_safe(one_ex)
    }
}
fn softmax_f64(logits: &[f64], out: &mut [f64]) {
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        if x > m {
            m = x;
        }
    }
    let mut s = 0.0;
    for (i, &x) in logits.iter().enumerate() {
        let e = (x - m).exp();
        out[i] = e;
        s += e;
    }
    let inv = 1.0 / s.max(1e-300);
    for v in out.iter_mut() {
        *v *= inv;
    }
}
fn logsumexp_f64(logits: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        if x > m {
            m = x;
        }
    }
    let mut s = 0.0;
    for &x in logits {
        s += (x - m).exp();
    }
    m + s.max(1e-300).ln()
}
pub struct UnfoldVarResult {
    pub b_y: Vec<Vec<Var>>,
    pub emitted_classes: Vec<usize>,
    pub emitted_bytes: Vec<u8>,
    pub alphas: Vec<Var>,
}
pub struct UnfoldF64Result {
    pub b_y: Vec<Vec<f64>>,
    pub emitted_classes: Vec<usize>,
    pub emitted_bytes: Vec<u8>,
    pub alphas: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct ProjectionReport {
    pub p_proj: f64,
    pub c_e_given_y: f64,
    pub c_e_alone: f64,
    pub c_e_given_e: f64,
    pub base_ref: f64,
    pub y_len: usize,
    pub y_bytes: Vec<u8>,
    pub re_read_report: PhiSharpReport,
    pub aux: ProjAuxStats,
}
pub fn unfold_differentiable(
    tape: &mut Tape,
    p: &ParamsVar,
    cause: &SculptedCauseVar,
    seq: &SeqData,
    max_out_bytes: usize,
) -> UnfoldVarResult {
    let lay: &ParamLayout = &p.layout;
    let d = lay.d_z;
    let m_e = cause.m_e;
    let m_h = cause.m_h;
    let c_bytes = cause.c_bytes;
    let zero = tape.constant(0.0);
    let one = tape.constant(1.0);
    let tau_h_sp = softplus_var(tape, p.vars[lay.out_tau_h_raw]);
    let tau_h = tape.add_const(tau_h_sp, 0.25);
    let tau_e_sp = softplus_var(tape, p.vars[lay.out_tau_e_raw]);
    let tau_e = tape.add_const(tau_e_sp, 0.25);
    let beta_h = softplus_var(tape, p.vars[lay.out_beta_h_raw]);
    let beta_e = softplus_var(tape, p.vars[lay.out_beta_e_raw]);
    let gh_sig = tape.sigmoid(p.vars[lay.out_gamma_h_raw]);
    let gh_s = tape.scale(gh_sig, 0.40);
    let gamma_h = tape.add_const(gh_s, 0.05);
    let one_m_gh = tape.sub(one, gamma_h);
    let ge_sig = tape.sigmoid(p.vars[lay.out_gamma_e_raw]);
    let ge_s = tape.scale(ge_sig, 0.65);
    let gamma_e = tape.add_const(ge_s, 0.30);
    let one_m_ge = tape.sub(one, gamma_e);
    let ks_sp = softplus_var(tape, p.vars[lay.out_kappa_stop_raw]);
    let kappa_stop = tape.add_const(ks_sp, 0.25);
    let theta_stop = p.vars[lay.out_theta_stop];
    let mix_ee = tape.sigmoid(p.vars[lay.out_mix_ee_raw]);
    let mix_he = tape.sigmoid(p.vars[lay.out_mix_he_raw]);
    let mut s_e = Vec::with_capacity(m_e);
    for m in 0..m_e {
        let mut sc = zero;
        for k in 0..d {
            let t = tape.mul(p.vars[lay.out_w_z + k], cause.z_e[m][k]);
            sc = tape.add(sc, t);
        }
        for k in 0..3 {
            let t = tape.mul(p.vars[lay.out_w_rho + k], cause.rho_e[m][k]);
            sc = tape.add(sc, t);
        }
        s_e.push(sc);
    }
    let mut w_e = tape.softmax(&s_e);
    let mut w_h = if m_h > 0 {
        let mut s_h = Vec::with_capacity(m_h);
        for i in 0..m_h {
            let mut sc = zero;
            for k in 0..d {
                let t = tape.mul(p.vars[lay.out_w_z + k], cause.z_h[i][k]);
                sc = tape.add(sc, t);
            }
            for k in 0..3 {
                let t = tape.mul(p.vars[lay.out_w_rho + k], cause.rho_h[i][k]);
                sc = tape.add(sc, t);
            }
            s_h.push(sc);
        }
        tape.softmax(&s_h)
    } else {
        Vec::new()
    };
    let mut v_e = vec![zero; m_e];
    let mut v_h = vec![zero; m_h];
    let mut alpha_alive = one;
    let mut b_y: Vec<Vec<Var>> = Vec::with_capacity(max_out_bytes);
    let mut emitted_classes: Vec<usize> = Vec::with_capacity(max_out_bytes);
    let mut emitted_bytes: Vec<u8> = Vec::with_capacity(max_out_bytes);
    let mut alphas: Vec<Var> = Vec::with_capacity(max_out_bytes);
    let max_steps = max_out_bytes.max(1);
    for step in 0..max_steps {
        if b_y.len() >= max_out_bytes {
            break;
        }
        if m_h > 0 {
            for _r in 0..LATENT_ROUTING_STEPS {
                let mut l_h = Vec::with_capacity(m_h);
                for i in 0..m_h {
                    let mut acc = cause.b_h[i];
                    for j in 0..m_h {
                        let t = tape.mul(cause.k_hh[i][j], w_h[j]);
                        acc = tape.add(acc, t);
                    }
                    let mut from_e = zero;
                    for m in 0..m_e {
                        let t = tape.mul(cause.k_he[i][m], w_e[m]);
                        from_e = tape.add(from_e, t);
                    }
                    let scaled_e = tape.mul(mix_he, from_e);
                    acc = tape.add(acc, scaled_e);
                    let fat = tape.mul(beta_h, v_h[i]);
                    acc = tape.sub(acc, fat);
                    l_h.push(tape.div(acc, tau_h));
                }
                w_h = tape.softmax(&l_h);
            }
        }
        let mut l_e_raw = Vec::with_capacity(m_e);
        let mut l_e_scaled = Vec::with_capacity(m_e);
        for m in 0..m_e {
            let mut from_ee = zero;
            for n in 0..m_e {
                let t = tape.mul(cause.k_ee[m][n], w_e[n]);
                from_ee = tape.add(from_ee, t);
            }
            let scaled_ee = tape.mul(mix_ee, from_ee);
            let mut acc = tape.add(cause.b_e[m], scaled_ee);
            for j in 0..m_h {
                let t = tape.mul(cause.k_eh[m][j], w_h[j]);
                acc = tape.add(acc, t);
            }
            let fat = tape.mul(beta_e, v_e[m]);
            acc = tape.sub(acc, fat);
            l_e_raw.push(acc);
            l_e_scaled.push(tape.div(acc, tau_e));
        }
        w_e = tape.softmax(&l_e_scaled);
        let force_d = tape.logsumexp(&l_e_raw);
        let diff_d = tape.sub(force_d, theta_stop);
        let gate_in = tape.mul(kappa_stop, diff_d);
        let step_alive = tape.sigmoid(gate_in);
        alpha_alive = tape.mul(alpha_alive, step_alive);
        if step > 0 && tape.val(alpha_alive) < 0.5 {
            break;
        }
        let w_e_st = tape.straight_through_onehot(&w_e);
let mut m_star = 0usize;
for m in 0..m_e {
    if tape.val(w_e_st[m]) > 0.5 { m_star = m; break; }
}
let span_len = cause.unit_seq.unit_lens[m_star].max(1);
let occs = &cause.unit_seq.unit_occ_ends[m_star];
let use_ptr = m_star >= c_bytes && !occs.is_empty();
let ptr_attn = if use_ptr {
    let scores = ptr_scores_var(tape, cause, seq, m_star, &w_h, tau_e);
    tape.softmax(&scores)
} else { Vec::new() };
for off in 0..span_len {
    if b_y.len() >= max_out_bytes { break; }
    let mut q_byte = vec![zero; c_bytes];
    if use_ptr {
        for (o, &e) in occs.iter().enumerate() {
            let s = e + 1 - span_len;
            let bp = s + off;
            if bp < seq.y.len() {
                let cls = seq.y[bp];
                let t = tape.mul(ptr_attn[o], w_e_st[m_star]);
                q_byte[cls] = tape.add(q_byte[cls], t);
            }
        }
    } else {
        for c in 0..c_bytes {
            let mut acc = zero;
            for m in 0..m_e {
                let prof_m = &cause.unit_seq.unit_profiles[m];
                let off_m = off.min(prof_m.len() - 1);
                let coef = prof_m[off_m][c];
                if coef > 1e-12 {
                    let t = tape.scale(w_e_st[m], coef);
                    acc = tape.add(acc, t);
                }
            }
            q_byte[c] = acc;
        }
    }
    let one_hot_c = tape.straight_through_onehot(&q_byte);
    let mut best_c = 0usize;
    for c in 0..c_bytes {
        if tape.val(one_hot_c[c]) > 0.5 { best_c = c; break; }
    }
    let row: Vec<Var> = one_hot_c.into_iter().map(|v| tape.mul(v, alpha_alive)).collect();
    b_y.push(row);
    alphas.push(alpha_alive);
    emitted_classes.push(best_c);
    emitted_bytes.push(seq.class_to_byte[best_c]);
}
        for m in 0..m_e {
            let keep = tape.mul(one_m_ge, v_e[m]);
            v_e[m] = tape.add(keep, w_e[m]);
        }
        for i in 0..m_h {
            let keep = tape.mul(one_m_gh, v_h[i]);
            v_h[i] = tape.add(keep, w_h[i]);
        }
    }
    UnfoldVarResult { b_y, emitted_classes, emitted_bytes, alphas }
}
pub fn unfold_fast(
    p: &Params,
    cause: &SculptedCauseF64,
    seq: &SeqData,
    max_out_bytes: usize,
) -> UnfoldF64Result {
    let lay: &ParamLayout = &p.layout;
    let d = lay.d_z;
    let m_e = cause.m_e;
    let m_h = cause.m_h;
    let c_bytes = cause.c_bytes;
    let tau_h = softplus_f64(p.data[lay.out_tau_h_raw]) + 0.25;
    let tau_e = softplus_f64(p.data[lay.out_tau_e_raw]) + 0.25;
    let beta_h = softplus_f64(p.data[lay.out_beta_h_raw]);
    let beta_e = softplus_f64(p.data[lay.out_beta_e_raw]);
    let gamma_h = 0.05 + 0.40 * sigmoid_f64(p.data[lay.out_gamma_h_raw]);
    let gamma_e = 0.30 + 0.65 * sigmoid_f64(p.data[lay.out_gamma_e_raw]);
    let kappa_stop = softplus_f64(p.data[lay.out_kappa_stop_raw]) + 0.25;
    let theta_stop = p.data[lay.out_theta_stop];
    let mix_ee = sigmoid_f64(p.data[lay.out_mix_ee_raw]);
    let mix_he = sigmoid_f64(p.data[lay.out_mix_he_raw]);
    let mut s_e = vec![0.0; m_e];
    for m in 0..m_e {
        let mut sc = 0.0;
        for k in 0..d {
            sc += p.data[lay.out_w_z + k] * cause.z_e[m][k];
        }
        for k in 0..3 {
            sc += p.data[lay.out_w_rho + k] * cause.rho_e[m][k];
        }
        s_e[m] = sc;
    }
    let mut w_e = vec![0.0; m_e];
    softmax_f64(&s_e, &mut w_e);
    let mut w_h = vec![0.0; m_h];
    if m_h > 0 {
        let mut s_h = vec![0.0; m_h];
        for i in 0..m_h {
            let mut sc = 0.0;
            for k in 0..d {
                sc += p.data[lay.out_w_z + k] * cause.z_h[i][k];
            }
            for k in 0..3 {
                sc += p.data[lay.out_w_rho + k] * cause.rho_h[i][k];
            }
            s_h[i] = sc;
        }
        softmax_f64(&s_h, &mut w_h);
    }
    let mut v_e = vec![0.0; m_e];
    let mut v_h = vec![0.0; m_h];
    let mut alpha_alive = 1.0;
    let mut b_y: Vec<Vec<f64>> = Vec::with_capacity(max_out_bytes);
    let mut emitted_classes: Vec<usize> = Vec::with_capacity(max_out_bytes);
    let mut alphas: Vec<f64> = Vec::with_capacity(max_out_bytes);
    let mut emitted_bytes: Vec<u8> = Vec::with_capacity(max_out_bytes);
    let mut l_h = vec![0.0; m_h];
    let mut l_e_raw = vec![0.0; m_e];
    let mut l_e_scaled = vec![0.0; m_e];
    let mut q_byte = vec![0.0; c_bytes];
    let max_steps = max_out_bytes.max(1);
    for step in 0..max_steps {
        if b_y.len() >= max_out_bytes {
            break;
        }
        if m_h > 0 {
            for _r in 0..LATENT_ROUTING_STEPS {
                for i in 0..m_h {
                    let mut acc = cause.b_h[i];
                    for j in 0..m_h {
                        acc += cause.k_hh[i][j] * w_h[j];
                    }
                    let mut from_e = 0.0;
                    for m in 0..m_e {
                        from_e += cause.k_he[i][m] * w_e[m];
                    }
                    acc += mix_he * from_e - beta_h * v_h[i];
                    l_h[i] = acc / tau_h;
                }
                softmax_f64(&l_h, &mut w_h);
            }
        }
        for m in 0..m_e {
            let mut from_ee = 0.0;
            for n in 0..m_e {
                from_ee += cause.k_ee[m][n] * w_e[n];
            }
            let mut acc = cause.b_e[m] + mix_ee * from_ee;
            for j in 0..m_h {
                acc += cause.k_eh[m][j] * w_h[j];
            }
            acc -= beta_e * v_e[m];
            l_e_raw[m] = acc;
            l_e_scaled[m] = acc / tau_e;
        }
        softmax_f64(&l_e_scaled, &mut w_e);
        let force_d = logsumexp_f64(&l_e_raw);
        alpha_alive *= sigmoid_f64(kappa_stop * (force_d - theta_stop));
        if step > 0 && alpha_alive < 0.5 {
            break;
        }
        let mut m_star = 0usize;
let mut best_w = f64::NEG_INFINITY;
for m in 0..m_e {
    if w_e[m] > best_w { best_w = w_e[m]; m_star = m; }
}
let span_len = cause.unit_seq.unit_lens[m_star].max(1);
let occs = &cause.unit_seq.unit_occ_ends[m_star];
let use_ptr = m_star >= c_bytes && !occs.is_empty();
let ptr_attn = if use_ptr {
    let scores = ptr_scores_f64(cause, seq, m_star, &w_h, tau_e);
    let mut a = vec![0.0; scores.len()];
    softmax_f64(&scores, &mut a);
    a
} else { Vec::new() };
for off in 0..span_len {
    if b_y.len() >= max_out_bytes { break; }
    let mut best_c = 0usize;
    let mut best_q = f64::NEG_INFINITY;
    if use_ptr {
        let mut q = vec![0.0; c_bytes];
        for (o, &e) in occs.iter().enumerate() {
            let s = e + 1 - span_len;
            let bp = s + off;
            if bp < seq.y.len() { q[seq.y[bp]] += ptr_attn[o]; }
        }
        for c in 0..c_bytes { if q[c] > best_q { best_q = q[c]; best_c = c; } }
    } else {
        let prof_m = &cause.unit_seq.unit_profiles[m_star];
        let off_m = off.min(prof_m.len() - 1);
        for c in 0..c_bytes {
            let v = prof_m[off_m][c];
            if v > best_q { best_q = v; best_c = c; }
        }
    }
    let mut row = vec![0.0; c_bytes];
    row[best_c] = alpha_alive;
    b_y.push(row);
    alphas.push(alpha_alive);
    emitted_classes.push(best_c);
    emitted_bytes.push(seq.class_to_byte[best_c]);
}
        for m in 0..m_e {
            v_e[m] = (1.0 - gamma_e) * v_e[m] + w_e[m];
        }
        for i in 0..m_h {
            v_h[i] = (1.0 - gamma_h) * v_h[i] + w_h[i];
        }
    }
    UnfoldF64Result { b_y, emitted_classes, emitted_bytes, alphas }
}
#[inline]
fn closure_score_f64(rep: &PhiSharpReport) -> f64 {
    0.5 * rep.phi_sharp + 0.5 * rep.weakest_window_score
}
pub fn eval_projection_differentiable(
    tape: &mut Tape,
    params_raw: &Params,
    params_var: &ParamsVar,
    cause_e: &SculptedCauseVar,
    rep_e: &PhiSharpReport,
    seq: &SeqData,
    m_span: usize,
    m_h: usize,
    reread_seed: u64,
) -> (Var, Var, Var, ProjectionReport) {
    let cfg = params_raw.cfg;
    let max_out_bytes = seq.y.len().clamp(4, 32);
    let unfold = unfold_differentiable(tape, params_var, cause_e, seq, max_out_bytes);
    let ly = unfold.b_y.len();
    let (aux_c_var, aux_s_var, aux_stats) = projection_aux_var(tape, &unfold.b_y, &unfold.alphas, seq, max_out_bytes);
    let seq_ye = SoftSeq::concat_with_cut(tape, unfold.b_y, seq);
    let detached_params = params_raw.to_detached_vars(tape);
    let mut rng_ye = Rng64::new(reread_seed);
    let cause_ye = seek_differentiable(
        tape,
        &detached_params,
        &seq_ye,
        m_span,
        m_h,
        cfg.t_seek,
        &mut rng_ye,
    );
    let eval_start_ye = cause_ye
        .unit_seq
        .intervals
        .iter()
        .position(|&(s, _)| s == ly)
        .unwrap_or(0);
    let (phi_ye_var, weak_ye_var, _g_ye_var, rep_ye) =
        eval_phi_sharp_differentiable(tape, &cause_ye, &cfg, eval_start_ye);
    let sum_ye = tape.add(phi_ye_var, weak_ye_var);
    let c_ye_var = tape.scale(sum_ye, 0.5);
    let c_e_given_y = closure_score_f64(&rep_ye);
    let c_e_alone = closure_score_f64(rep_e);
    let e_rows = HardSoftSeq::from_seq_data(seq).rows;
    let seq_ee = HardSoftSeq::concat_with_cut(e_rows, seq);
    let mut rng_ee = Rng64::new(reread_seed);
    let cause_ee = seek_fast(params_raw, &seq_ee, m_span, m_h, cfg.t_seek, &mut rng_ee);
    let eval_start_ee = cause_ee
        .unit_seq
        .intervals
        .iter()
        .position(|&(s, _)| s == seq.y.len())
        .unwrap_or(0);
    let rep_ee = eval_phi_sharp_f64(&cause_ee, &cfg, eval_start_ee);
    let c_e_given_e = closure_score_f64(&rep_ee);
    let base_ref = c_e_alone.max(c_e_given_e);
    let p_proj_var = tape.add_const(c_ye_var, -base_ref);
    let report = ProjectionReport {
        p_proj: c_e_given_y - base_ref,
        c_e_given_y,
        c_e_alone,
        c_e_given_e,
        base_ref,
        y_len: ly,
        y_bytes: unfold.emitted_bytes,
        re_read_report: rep_ye,
        aux: aux_stats,
    };
    (p_proj_var, aux_c_var, aux_s_var, report)
}
pub fn eval_projection_f64(
    params: &Params,
    cause_e: &SculptedCauseF64,
    rep_e: &PhiSharpReport,
    seq: &SeqData,
    m_span: usize,
    m_h: usize,
    reread_seed: u64,
) -> ProjectionReport {
    let cfg = params.cfg;
    let max_out_bytes = seq.y.len().clamp(4, 32);
    let unfold = unfold_fast(params, cause_e, seq, max_out_bytes);
    let ly = unfold.b_y.len();
    let (_ac, _as, aux_stats) = projection_aux_f64(&unfold.b_y, &unfold.alphas, seq, max_out_bytes);
    let seq_ye = HardSoftSeq::concat_with_cut(unfold.b_y, seq);
    let mut rng_ye = Rng64::new(reread_seed);
    let cause_ye = seek_fast(params, &seq_ye, m_span, m_h, cfg.t_seek, &mut rng_ye);
    let eval_start_ye = cause_ye
        .unit_seq
        .intervals
        .iter()
        .position(|&(s, _)| s == ly)
        .unwrap_or(0);
    let rep_ye = eval_phi_sharp_f64(&cause_ye, &cfg, eval_start_ye);
    let c_e_given_y = closure_score_f64(&rep_ye);
    let c_e_alone = closure_score_f64(rep_e);
    let e_rows = HardSoftSeq::from_seq_data(seq).rows;
    let seq_ee = HardSoftSeq::concat_with_cut(e_rows, seq);
    let mut rng_ee = Rng64::new(reread_seed);
    let cause_ee = seek_fast(params, &seq_ee, m_span, m_h, cfg.t_seek, &mut rng_ee);
    let eval_start_ee = cause_ee
        .unit_seq
        .intervals
        .iter()
        .position(|&(s, _)| s == seq.y.len())
        .unwrap_or(0);
    let rep_ee = eval_phi_sharp_f64(&cause_ee, &cfg, eval_start_ee);
    let c_e_given_e = closure_score_f64(&rep_ee);
    let base_ref = c_e_alone.max(c_e_given_e);
    ProjectionReport {
        p_proj: c_e_given_y - base_ref,
        c_e_given_y,
        c_e_alone,
        c_e_given_e,
        base_ref,
        y_len: ly,
        y_bytes: unfold.emitted_bytes,
        re_read_report: rep_ye,
        aux: aux_stats,
    }
}