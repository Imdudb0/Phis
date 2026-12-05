use crate::autodiff::{Rng64, Tape, Var};
use crate::model::{ParamLayout, Params, ParamsVar, SculptedCauseF64, SculptedCauseVar};
use crate::phi_sharp::{eval_phi_sharp_differentiable, eval_phi_sharp_f64, PhiSharpReport};
use crate::seeker::{seek_differentiable, seek_fast};
use crate::seq::{log2_safe_f64, HardSoftSeq, SeqData, SoftSeq};
const RESIDUAL_STOP_BITS: f64 = 0.10;
const REF_SMOOTH: f64 = 0.25;
const LATENT_ROUTING_STEPS: usize = 2;
const PERIOD_MAX: usize = 8;
const PERIOD_REPS: usize = 2;
#[inline]
fn detect_period(classes: &[usize]) -> bool {
    let n = classes.len();
    for p in 1..=PERIOD_MAX {
        let need = p * PERIOD_REPS;
        if n < need {
            break;
        }
        let s = &classes[n - need..];
        let mut ok = true;
        for i in 0..p {
            if s[i] != s[i + p] {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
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
    //let ks_sp = softplus_var(tape, p.vars[lay.out_kappa_stop_raw]);
    //let kappa_stop = tape.add_const(ks_sp, 0.25);
    //let theta_stop = p.vars[lay.out_theta_stop];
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
    let mut ref_cnt = vec![vec![0.0f64; c_bytes]; c_bytes];
    let mut ref_row = vec![0.0f64; c_bytes];
    let mut ref_uni = vec![0.0f64; c_bytes];
    let mut ref_uni_tot = 0.0f64;
    let mut prev_class: Option<usize> = None;
    let mut stop = false;
    //let mut alpha_alive = one;
    let mut b_y: Vec<Vec<Var>> = Vec::with_capacity(max_out_bytes);
    let mut emitted_classes: Vec<usize> = Vec::with_capacity(max_out_bytes);
    let mut emitted_bytes: Vec<u8> = Vec::with_capacity(max_out_bytes);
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
        let w_e_st = tape.straight_through_onehot(&w_e);
        let mut m_star = 0usize;
        for m in 0..m_e {
            if tape.val(w_e_st[m]) > 0.5 {
                m_star = m;
                break;
            }
        }
        let span_len = cause.unit_seq.unit_lens[m_star].max(1);
        for off in 0..span_len {
            if b_y.len() >= max_out_bytes {
                stop = true;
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
                        let t = tape.scale(w_e_st[m], coef);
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
            // p_cause souple de l'octet émis (pour le gain, pas pour l'émission)
            let mut p_cause = zero;
            for m in 0..m_e {
                let prof_m = &cause.unit_seq.unit_profiles[m];
                let off_m = off.min(prof_m.len() - 1);
                let coef = prof_m[off_m][best_c];
                if coef > 1e-12 {
                    let t = tape.scale(w_e[m], coef);
                    p_cause = tape.add(p_cause, t);
                }
            }
            let p_ref = match prev_class {
                Some(pc) => {
                    (ref_cnt[pc][best_c] + REF_SMOOTH)
                        / (ref_row[pc] + REF_SMOOTH * c_bytes as f64)
                }
                None => {
                    (ref_uni[best_c] + REF_SMOOTH)
                        / (ref_uni_tot + REF_SMOOTH * c_bytes as f64)
                }
            };
            let l_pc = tape.log2_safe(p_cause);
            let gain = tape.add_const(l_pc, -log2_safe_f64(p_ref));
            if !emitted_bytes.is_empty() && tape.val(gain) < RESIDUAL_STOP_BITS {
                stop = true;
                break;
            }
            b_y.push(one_hot_c);
            emitted_classes.push(best_c);
            emitted_bytes.push(seq.class_to_byte[best_c]);
            match prev_class {
                Some(pc) => {
                    ref_cnt[pc][best_c] += 1.0;
                    ref_row[pc] += 1.0;
                }
                None => {
                    ref_uni[best_c] += 1.0;
                    ref_uni_tot += 1.0;
                }
            }
            prev_class = Some(best_c);
            if detect_period(&emitted_classes) {
                stop = true;
                break;
            }
        }
        if stop {
            break;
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
    UnfoldVarResult {
        b_y,
        emitted_classes,
        emitted_bytes,
    }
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
    //let kappa_stop = softplus_f64(p.data[lay.out_kappa_stop_raw]) + 0.25;
    //let theta_stop = p.data[lay.out_theta_stop];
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
    let mut ref_cnt = vec![vec![0.0f64; c_bytes]; c_bytes];
    let mut ref_row = vec![0.0f64; c_bytes];
    let mut ref_uni = vec![0.0f64; c_bytes];
    let mut ref_uni_tot = 0.0f64;
    let mut prev_class: Option<usize> = None;
    let mut stop = false;
    //let mut alpha_alive = 1.0;
    let mut b_y: Vec<Vec<f64>> = Vec::with_capacity(max_out_bytes);
    let mut emitted_classes: Vec<usize> = Vec::with_capacity(max_out_bytes);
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
        let mut m_star = 0usize;
        let mut best_w = f64::NEG_INFINITY;
        for m in 0..m_e {
            if w_e[m] > best_w {
                best_w = w_e[m];
                m_star = m;
            }
        }
        let span_len = cause.unit_seq.unit_lens[m_star].max(1);
        let prof_m = &cause.unit_seq.unit_profiles[m_star];
        for off in 0..span_len {
            if b_y.len() >= max_out_bytes {
                stop = true;
                break;
            }
            let off_m = off.min(prof_m.len() - 1);
            q_byte.copy_from_slice(&prof_m[off_m]);
            let mut best_c = 0usize;
            let mut best_q = f64::NEG_INFINITY;
            for c in 0..c_bytes {
                if q_byte[c] > best_q {
                    best_q = q_byte[c];
                    best_c = c;
                }
            }
            let mut p_cause = 0.0f64;
            for m in 0..m_e {
                let pm = &cause.unit_seq.unit_profiles[m];
                let om = off.min(pm.len() - 1);
                let coef = pm[om][best_c];
                if coef > 1e-12 {
                    p_cause += w_e[m] * coef;
                }
            }
            let p_ref = match prev_class {
                Some(pc) => {
                    (ref_cnt[pc][best_c] + REF_SMOOTH)
                        / (ref_row[pc] + REF_SMOOTH * c_bytes as f64)
                }
                None => {
                    (ref_uni[best_c] + REF_SMOOTH)
                        / (ref_uni_tot + REF_SMOOTH * c_bytes as f64)
                }
            };
            let gain = log2_safe_f64(p_cause) - log2_safe_f64(p_ref);
            if !emitted_bytes.is_empty() && gain < RESIDUAL_STOP_BITS {
                stop = true;
                break;
            }
            let mut row = vec![0.0; c_bytes];
            row[best_c] = 1.0;
            b_y.push(row);
            emitted_classes.push(best_c);
            emitted_bytes.push(seq.class_to_byte[best_c]);
            match prev_class {
                Some(pc) => {
                    ref_cnt[pc][best_c] += 1.0;
                    ref_row[pc] += 1.0;
                }
                None => {
                    ref_uni[best_c] += 1.0;
                    ref_uni_tot += 1.0;
                }
            }
            prev_class = Some(best_c);
            if detect_period(&emitted_classes) {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
        for m in 0..m_e {
            v_e[m] = (1.0 - gamma_e) * v_e[m] + w_e[m];
        }
        for i in 0..m_h {
            v_h[i] = (1.0 - gamma_h) * v_h[i] + w_h[i];
        }
    }
    UnfoldF64Result {
        b_y,
        emitted_classes,
        emitted_bytes,
    }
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