use crate::autodiff::{Rng64, Tape, Var};
use crate::model::{ParamLayout, Params, ParamsVar, SculptedCauseF64, SculptedCauseVar};
use crate::phi_sharp::{eval_phi_sharp_differentiable, eval_phi_sharp_f64, PhiSharpReport};
use crate::seeker::{seek_differentiable, seek_fast};
use crate::seq::{HardSoftSeq, SeqData, SoftSeq};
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
}
pub struct UnfoldF64Result {
    pub b_y: Vec<Vec<f64>>,
    pub emitted_classes: Vec<usize>,
    pub emitted_bytes: Vec<u8>,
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
}
/// Émet les octets de l'unité désignée par le one-hot `w_st` (profil d'octets par offset).
fn emit_unit_var(
    tape: &mut Tape,
    cause: &SculptedCauseVar,
    seq: &SeqData,
    w_st: &[Var],
    alpha_alive: Var,
    max_out_bytes: usize,
    out: &mut UnfoldVarResult,
) {
    let m_e = cause.m_e;
    let c_bytes = cause.c_bytes;
    let zero = tape.constant(0.0);
    let mut m_star = 0usize;
    for m in 0..m_e {
        if tape.val(w_st[m]) > 0.5 {
            m_star = m;
            break;
        }
    }
    let span_len = cause.unit_seq.unit_lens[m_star].max(1);
    for off in 0..span_len {
        if out.b_y.len() >= max_out_bytes {
            break;
        }
        let mut q_byte = Vec::with_capacity(c_bytes);
        for c in 0..c_bytes {
            let mut acc = zero;
            for m in 0..m_e {
                let prof_m = &cause.unit_seq.unit_profiles[m];
                let off_m = off.min(prof_m.len() - 1);
                let coef = prof_m[off_m][c];
                if coef > 1e-12 {
                    let t = tape.scale(w_st[m], coef);
                    acc = tape.add(acc, t);
                }
            }
            q_byte.push(acc);
        }
        let one_hot_c = tape.straight_through_onehot(&q_byte);
        let mut best_c = 0usize;
        for c in 0..c_bytes {
            if tape.val(one_hot_c[c]) > 0.5 {
                best_c = c;
                break;
            }
        }
        let row: Vec<Var> = one_hot_c
            .into_iter()
            .map(|v| tape.mul(v, alpha_alive))
            .collect();
        out.b_y.push(row);
        out.emitted_classes.push(best_c);
        out.emitted_bytes.push(seq.class_to_byte[best_c]);
    }
}

/// Y = rollout déterministe du TPM de la cause, depuis la première unité de E.
pub fn unfold_differentiable(
    tape: &mut Tape,
    p: &ParamsVar,
    cause: &SculptedCauseVar,
    seq: &SeqData,
    max_out_bytes: usize,
) -> UnfoldVarResult {
    let lay: &ParamLayout = &p.layout;
    let m_e = cause.m_e;
    let m_h = cause.m_h;
    let zero = tape.constant(0.0);
    let one = tape.constant(1.0);
    let half = tape.constant(0.5);

    let tau_e_sp = softplus_var(tape, p.vars[lay.out_tau_e_raw]);
    let tau_e = tape.add_const(tau_e_sp, 0.25);
    let ks_sp = softplus_var(tape, p.vars[lay.out_kappa_stop_raw]);
    let kappa_stop = tape.add_const(ks_sp, 0.25);
    let theta_stop = p.vars[lay.out_theta_stop];

    let mut out = UnfoldVarResult {
        b_y: Vec::with_capacity(max_out_bytes),
        emitted_classes: Vec::with_capacity(max_out_bytes),
        emitted_bytes: Vec::with_capacity(max_out_bytes),
    };

    // Graine : première unité de E ; latents neutres (0.5), comme dans le seeker.
    let seed_unit = cause.unit_seq.u[0];
    let mut x: Vec<Var> = (0..m_e)
        .map(|m| if m == seed_unit { one } else { zero })
        .collect();
    let mut h: Vec<Var> = vec![half; m_h];
    let mut alpha_alive = one;
    emit_unit_var(tape, cause, seq, &x, alpha_alive, max_out_bytes, &mut out);

    for _ in 0..max_out_bytes.max(1) {
        if out.b_y.len() >= max_out_bytes {
            break;
        }
        // Unité suivante depuis (x, h) : mêmes équations que le TPM.
        let mut l_raw = Vec::with_capacity(m_e);
        let mut l_scaled = Vec::with_capacity(m_e);
        for m in 0..m_e {
            let mut acc = cause.b_e[m];
            for n in 0..m_e {
                let t = tape.mul(cause.k_ee[m][n], x[n]);
                acc = tape.add(acc, t);
            }
            for j in 0..m_h {
                let t = tape.mul(cause.k_eh[m][j], h[j]);
                acc = tape.add(acc, t);
            }
            l_raw.push(acc);
            l_scaled.push(tape.div(acc, tau_e));
        }
        let w_pred = tape.softmax(&l_scaled);
        // Latents suivants depuis le même (x, h).
        let mut h_next = Vec::with_capacity(m_h);
        for i in 0..m_h {
            let mut acc = cause.b_h[i];
            for n in 0..m_e {
                let t = tape.mul(cause.k_he[i][n], x[n]);
                acc = tape.add(acc, t);
            }
            for j in 0..m_h {
                let t = tape.mul(cause.k_hh[i][j], h[j]);
                acc = tape.add(acc, t);
            }
            h_next.push(tape.sigmoid(acc));
        }
        // Porte de vie (inchangée).
        let force_d = tape.logsumexp(&l_raw);
        let diff_d = tape.sub(force_d, theta_stop);
        let gate_in = tape.mul(kappa_stop, diff_d);
        let step_alive = tape.sigmoid(gate_in);
        alpha_alive = tape.mul(alpha_alive, step_alive);
        if tape.val(alpha_alive) < 0.5 {
            break;
        }
        let w_st = tape.straight_through_onehot(&w_pred);
        emit_unit_var(tape, cause, seq, &w_st, alpha_alive, max_out_bytes, &mut out);
        x = w_st;
        h = h_next;
    }
    out
}

fn emit_unit_f64(
    cause: &SculptedCauseF64,
    seq: &SeqData,
    m_star: usize,
    alpha_alive: f64,
    max_out_bytes: usize,
    out: &mut UnfoldF64Result,
) {
    let c_bytes = cause.c_bytes;
    let span_len = cause.unit_seq.unit_lens[m_star].max(1);
    let prof_m = &cause.unit_seq.unit_profiles[m_star];
    for off in 0..span_len {
        if out.b_y.len() >= max_out_bytes {
            break;
        }
        let off_m = off.min(prof_m.len() - 1);
        let mut best_c = 0usize;
        let mut best_q = f64::NEG_INFINITY;
        for c in 0..c_bytes {
            if prof_m[off_m][c] > best_q {
                best_q = prof_m[off_m][c];
                best_c = c;
            }
        }
        let mut row = vec![0.0; c_bytes];
        row[best_c] = alpha_alive;
        out.b_y.push(row);
        out.emitted_classes.push(best_c);
        out.emitted_bytes.push(seq.class_to_byte[best_c]);
    }
}

pub fn unfold_fast(
    p: &Params,
    cause: &SculptedCauseF64,
    seq: &SeqData,
    max_out_bytes: usize,
) -> UnfoldF64Result {
    let lay: &ParamLayout = &p.layout;
    let m_e = cause.m_e;
    let m_h = cause.m_h;
    let tau_e = softplus_f64(p.data[lay.out_tau_e_raw]) + 0.25;
    let kappa_stop = softplus_f64(p.data[lay.out_kappa_stop_raw]) + 0.25;
    let theta_stop = p.data[lay.out_theta_stop];

    let mut out = UnfoldF64Result {
        b_y: Vec::with_capacity(max_out_bytes),
        emitted_classes: Vec::with_capacity(max_out_bytes),
        emitted_bytes: Vec::with_capacity(max_out_bytes),
    };

    let seed_unit = cause.unit_seq.u[0];
    emit_unit_f64(cause, seq, seed_unit, 1.0, max_out_bytes, &mut out);

    let mut x = vec![0.0; m_e];
    x[seed_unit] = 1.0;
    let mut h = vec![0.5; m_h];
    let mut h_next = vec![0.0; m_h];
    let mut l_raw = vec![0.0; m_e];
    let mut l_scaled = vec![0.0; m_e];
    let mut w_pred = vec![0.0; m_e];
    let mut alpha_alive = 1.0;

    for _ in 0..max_out_bytes.max(1) {
        if out.b_y.len() >= max_out_bytes {
            break;
        }
        for m in 0..m_e {
            let mut acc = cause.b_e[m];
            for n in 0..m_e {
                acc += cause.k_ee[m][n] * x[n];
            }
            for j in 0..m_h {
                acc += cause.k_eh[m][j] * h[j];
            }
            l_raw[m] = acc;
            l_scaled[m] = acc / tau_e;
        }
        softmax_f64(&l_scaled, &mut w_pred);
        for i in 0..m_h {
            let mut acc = cause.b_h[i];
            for n in 0..m_e {
                acc += cause.k_he[i][n] * x[n];
            }
            for j in 0..m_h {
                acc += cause.k_hh[i][j] * h[j];
            }
            h_next[i] = sigmoid_f64(acc);
        }
        let force_d = logsumexp_f64(&l_raw);
        alpha_alive *= sigmoid_f64(kappa_stop * (force_d - theta_stop));
        if alpha_alive < 0.5 {
            break;
        }
        let mut m_star = 0usize;
        let mut best_w = f64::NEG_INFINITY;
        for m in 0..m_e {
            if w_pred[m] > best_w {
                best_w = w_pred[m];
                m_star = m;
            }
        }
        emit_unit_f64(cause, seq, m_star, alpha_alive, max_out_bytes, &mut out);
        x.fill(0.0);
        x[m_star] = 1.0;
        h.copy_from_slice(&h_next);
    }
    out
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
) -> (Var, ProjectionReport) {
    let cfg = params_raw.cfg;
    let max_out_bytes = seq.y.len().clamp(4, 32);
    let unfold = unfold_differentiable(tape, params_var, cause_e, seq, max_out_bytes);
    let ly = unfold.b_y.len();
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
    let (phi_ye_var, weak_ye_var, rep_ye) =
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
    };
    (p_proj_var, report)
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
    }
}