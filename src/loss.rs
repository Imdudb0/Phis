use crate::config::Hyper;
use crate::mat::{Mat, Real};
use crate::tape::{Tape, Var};
#[derive(Clone, Copy, Debug)]
pub struct TrainConfig {
    pub r_max: usize,
    pub max_train_steps: Option<usize>,
    pub lambda_r_fit: Real,
    pub lambda_nt1: Real,
    pub eta_exp: Real,
    pub lambda_anti: Real,
    pub lambda_sep: Real,
    pub m_r: Real,
    pub gamma_0: Real,
    pub c_g: Real,
    pub sigma_0: Real,
    pub lambda_val: Real,
    pub lambda_miss: Real,
    pub cap_max: usize,
    pub lambda_rev: Real,
    pub lambda_rev_dyn: Real,
    pub lambda_rb: Real,
    pub lambda_cons: Real,
    pub m_sigma: Real,
    pub lambda_grow: Real,
    pub tau_s_prime: Real,
    pub tau_e: Real,
    pub tau_alpha: Real,
    pub tau_pi: Real,
    pub eps_gr: f64,
    pub lr_max: Real,
    pub lr_min: Real,
    pub warmup_steps: usize,
    pub weight_decay: Real,
    pub grad_clip: Real,
}
impl TrainConfig {
    pub const REFERENCE: Self = Self {
        r_max: 2,
        max_train_steps: None,
        lambda_r_fit: 0.5,
        lambda_nt1: 1.0,
        eta_exp: 0.25,
        lambda_anti: 0.5,
        lambda_sep: 0.25,
        m_r: 0.50,
        gamma_0: 0.02,
        c_g: 2.0,
        sigma_0: 0.5,
        lambda_val: 1.0,
        lambda_miss: 1.0,
        cap_max: usize::MAX,
        lambda_rev: 1.0,
        lambda_rev_dyn: 0.5,
        lambda_rb: 1.0,
        lambda_cons: 0.5,
        m_sigma: 0.2,
        lambda_grow: 0.25,
        tau_s_prime: 0.1,
        tau_e: 0.05,
        tau_alpha: 0.10,
        tau_pi: 1.0,
        eps_gr: 0.3,
        lr_max: 3e-4,
        lr_min: 1e-5,
        warmup_steps: 20,
        weight_decay: 1e-2,
        grad_clip: 1.0,
    };
    pub fn canonical_tau_v(&self) -> f32 {
        (self.lambda_rev / (self.lambda_rev + self.lambda_miss)) as f32
    }
    pub fn apply_to(&self, hp: &mut Hyper) {
        hp.tau_v = self.canonical_tau_v();
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct LossReport {
    pub total: Real,
    pub fit: Real,
    pub anti: Real,
    pub sep: Real,
    pub val: Real,
    pub dec: Real,
    pub rev_dyn: Real,
    pub rb_fit: Real,
    pub cons: Real,
    pub grow: Real,
}
pub fn gram_distance(a: &[u8], b: &[u8]) -> Real {
    let n = a.len();
    if n == 0 || n != b.len() {
        return 0.0;
    }
    let ca = a.iter().max().map_or(0, |&x| usize::from(x) + 1);
    let cb = b.iter().max().map_or(0, |&x| usize::from(x) + 1);
    let mut na = vec![0u64; ca];
    let mut nb = vec![0u64; cb];
    let mut both = vec![0u64; ca * cb];
    for (&x, &y) in a.iter().zip(b) {
        let (ix, iy) = (usize::from(x), usize::from(y));
        na[ix] += 1;
        nb[iy] += 1;
        both[ix * cb + iy] += 1;
    }
    let sa: f64 = na.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let sb: f64 = nb.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let sab: f64 = both.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let nn = (n as f64) * (n as f64);
    ((sa + sb - 2.0 * sab).max(0.0) / nn) as Real
}
pub fn mean_vars(t: &Tape, terms: &[Var]) -> Var {
    if terms.is_empty() {
        return t.constant(Mat::scalar(0.0));
    }
    let mut acc = terms[0];
    for &x in &terms[1..] {
        acc = t.add(acc, x);
    }
    t.scale(acc, (terms.len() as Real).recip())
}
pub fn max_active_charge(t: &Tape, charges: Var, m_c_row: Var) -> Var {
    let m_val = t.value(m_c_row);
    if m_val.d.iter().any(|&x| x > 0.5) {
        t.max_all(charges, Some(&m_val))
    } else {
        t.constant(Mat::scalar(0.0))
    }
}
pub fn min_active_charge(t: &Tape, charges: Var, m_c_row: Var) -> Var {
    let m_val = t.value(m_c_row);
    if m_val.d.iter().any(|&x| x > 0.5) {
        t.neg(t.max_all(t.neg(charges), Some(&m_val)))
    } else {
        t.constant(Mat::scalar(0.0))
    }
}
pub fn p_nt1(t: &Tape, charges: Var, m_c: Var, horizon: usize) -> Var {
    let ell = t.sum(m_c);
    let ell_val = t.item(ell);
    let m_c_row = t.transpose(m_c);
    let t1 = t.relu(t.offset(t.neg(ell), 1.0));
    let t2 = t.relu(t.offset(ell, -((horizon.saturating_sub(1)) as Real)));
    let t3 = if ell_val > 0.5 {
        let open = t.detach(m_c_row);
        let deficits = t.mul(open, t.relu(t.offset(t.neg(charges), 1.0)));
        t.scale(t.sum(t.mul(m_c_row, deficits)), ell_val.recip())
    } else {
        t.constant(Mat::scalar(0.0))
    };
    let max_n = max_active_charge(t, charges, m_c_row);
    let t4 = t.relu(t.offset(t.neg(max_n), 2.0));
    t.add(t.add(t1, t2), t.add(t3, t4))
}
pub fn soft_nt1(t: &Tape, charges: Var, m_c: Var, horizon: usize, tau: Real) -> Var {
    if t.shape(m_c).0 == 0 {
        return t.constant(Mat::scalar(0.0));
    }
    let inv = tau.recip();
    let ell = t.sum(m_c);
    let m_c_row = t.transpose(m_c);
    let s1 = t.sigmoid(t.scale(t.offset(ell, -0.5), inv));
    let s2 = t.sigmoid(t.scale(t.offset(t.neg(ell), horizon as Real - 0.5), inv));
    let min_n = min_active_charge(t, charges, m_c_row);
    let s3 = t.sigmoid(t.scale(t.offset(min_n, -0.5), inv));
    let max_n = max_active_charge(t, charges, m_c_row);
    let s4 = t.sigmoid(t.scale(t.offset(max_n, -1.5), inv));
    t.mul(t.mul(s1, s2), t.mul(s3, s4))
}
pub fn soft_adm(
    t: &Tape,
    e_full: Var,
    e_tail: Var,
    dist: Var,
    charges: Var,
    m_c: Var,
    probe: usize,
    eval_len: usize,
    eos: bool,
    base: Real,
    hp: &Hyper,
    tc: &TrainConfig,
) -> Var {
    let inv_e = tc.tau_e.recip();
    let limit = hp.mu0 as Real * base;
    let g_nt1 = soft_nt1(t, charges, m_c, probe, tc.tau_s_prime);
    let g_fid = t.sigmoid(t.scale(t.offset(t.neg(e_full), limit), inv_e));
    let g_r = t.sigmoid(t.scale(t.offset(t.neg(dist), hp.eps_r as Real), inv_e));
    let g_tail = if probe == eval_len && eval_len == 2 && !eos {
        t.constant(Mat::scalar(1.0))
    } else if eval_len >= 3 {
        t.sigmoid(t.scale(t.offset(t.neg(e_tail), limit), inv_e))
    } else {
        t.constant(Mat::scalar(0.0))
    };
    t.mul(t.mul(g_nt1, g_fid), t.mul(g_r, g_tail))
}
pub fn soft_surv_obj(
    t: &Tape,
    e_full: Var,
    e_tail: Var,
    dist: Var,
    charges: Var,
    m_c: Var,
    eval_len: usize,
    new_symbol: bool,
    saturated: bool,
    base: Real,
    hp: &Hyper,
    tc: &TrainConfig,
) -> Var {
    if new_symbol || saturated {
        return t.constant(Mat::scalar(0.0));
    }
    let inv_e = tc.tau_e.recip();
    let limit = hp.mu0 as Real * base;
    let g_nt1 = soft_nt1(t, charges, m_c, eval_len, tc.tau_s_prime);
    let g_tail = t.sigmoid(t.scale(t.offset(t.neg(e_tail), limit), inv_e));
    let g_full = t.sigmoid(t.scale(t.offset(t.neg(e_full), limit), inv_e));
    let g_r = t.sigmoid(t.scale(t.offset(t.neg(dist), hp.eps_r as Real), inv_e));
    t.mul(t.mul(g_nt1, g_tail), t.mul(g_full, g_r))
}
pub fn track_loss(
    t: &Tape,
    e_full: Var,
    e_tail: Var,
    dist: Var,
    charges: Var,
    m_c: Var,
    horizon: usize,
    tc: &TrainConfig,
) -> Var {
    let err = t.max_elem(e_full, e_tail);
    let nt1 = p_nt1(t, charges, m_c, horizon);
    t.add(t.add(err, t.scale(dist, tc.lambda_r_fit)), t.scale(nt1, tc.lambda_nt1))
}
pub fn decision_loss(t: &Tape, value: Var, g_soft: Var, y_hold: bool, hp: &Hyper, tc: &TrainConfig) -> Var {
    let inv_a = tc.tau_alpha.recip();
    let alpha = t.mul(
        t.detach(g_soft),
        t.sigmoid(t.scale(t.offset(value, -(hp.tau_v as Real)), inv_a)),
    );
    if y_hold {
        t.scale(t.offset(t.neg(alpha), 1.0), tc.lambda_miss)
    } else {
        t.scale(alpha, tc.lambda_rev)
    }
}
pub fn brier_loss(t: &Tape, value: Var, y_hold: bool) -> Var {
    let target = if y_hold { 1.0 } else { 0.0 };
    t.square(t.offset(value, -target))
}
pub fn anti_collapse_loss(
    t: &Tape,
    items: &[(Var, Vec<u8>, Real)],
    eps: Real,
    tc: &TrainConfig,
) -> Var {
    let b = items.len();
    if b < 2 {
        return t.constant(Mat::scalar(0.0));
    }
    let mut pair_terms = Vec::new();
    for i in 0..b {
        for j in (i + 1)..b {
            if items[i].1.len() != items[j].1.len() {
                continue;
            }
            let d_g = gram_distance(&items[i].1, &items[j].1);
            if d_g <= 0.0 {
                continue;
            }
            let denom = items[i].2.min(items[j].2).max(eps);
            let d_g_rel = d_g / denom;
            let margin = tc.m_r.min(tc.gamma_0.max(tc.c_g * d_g_rel));
            let d_abs = crate::abstraction::distance(t, items[i].0, items[j].0);
            pair_terms.push(t.relu(t.offset(t.neg(d_abs), margin)));
        }
    }
    let pair_loss = mean_vars(t, &pair_terms);
    let embs: Vec<Var> = items.iter().map(|x| x.0).collect();
    let z = t.concat_rows(&embs);
    let d_abs = t.shape(z).1;
    let inv_b = (b as Real).recip();
    let mean = t.scale(t.sum_rows(z), inv_b);
    let centered = t.add_row(z, t.neg(mean));
    let cov = t.scale(t.t_matmul(centered, centered), inv_b);
    let diag_idx: Vec<usize> = (0..d_abs).map(|k| k * d_abs + k).collect();
    let diag_v = t.take(cov, diag_idx);
    let stds = t.sqrt_eps(diag_v, eps);
    let var_loss = t.scale(
        t.sum(t.relu(t.offset(t.neg(stds), tc.sigma_0))),
        (d_abs as Real).recip(),
    );
    let cov_loss = if d_abs >= 2 {
        let rank = (b - 1).min(d_abs) as Real;
        let tr = t.sum(diag_v);
        let d2 = t.sum(t.square(diag_v));
        let off2 = t.sub(t.sum(t.square(cov)), d2);
        let floor = t.relu(t.sub(t.scale(t.square(tr), rank.recip()), d2));
        t.scale(
            t.relu(t.sub(off2, floor)),
            ((d_abs * (d_abs - 1)) as Real).recip(),
        )
    } else {
        t.constant(Mat::scalar(0.0))
    };
    t.add(t.add(pair_loss, var_loss), cov_loss)
}