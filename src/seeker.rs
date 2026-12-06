//! Chercheur connexionniste asymétrique équivariant F_Theta :
//! - Couche d'ancrage multi-octets P(t) = (P_start, P_end) par A_eq, A_adj et conjonction (o)
//! - Déroulement causal continu + sondage actif eta(t) + vague abductive adjointe
//! - Passage de messages asymétrique (W_fwd != W_bwd^T) + fatigue sur les arêtes u(t)
//! - Sculpture différentiable de K(t), b(t) + budget L1 entrant par nœud cible
//!
//! Deux exécuteurs rigoureusement alignés :
//! - `seek_differentiable` (sur `Tape`, pour BPTT complet à l'entraînement),
//! - `seek_fast` (en `f64` pur, zéro allocation de Tape, pour `ask` et baselines).

use crate::autodiff::{Rng64, Tape, Var};
use crate::model::{ParamLayout, Params, ParamsVar, SculptedCauseF64, SculptedCauseVar};
use crate::seq::{segment_from_anchors, HardSoftSeq, SoftSeq};

const SIGMA_PROBE: f64 = 0.15;

// ============================================================================
// UTILITAIRES MATHEMATIQUES (f64 ET Tape)
// ============================================================================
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
    } else if v < -20.0 {
        tape.exp(x)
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

/// Bruit déterministe de brisure de symétrie entre slots multi-octets (indépendant des octets).
#[inline]
fn slot_sym_noise(pos: usize, slot: usize) -> f64 {
    let mut x = ((pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((slot as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x94D0_49BB_1331_11EB;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    let u = (x >> 11) as f64 / ((1u64 << 53) as f64);
    (u - 0.5) * 0.24
}

/// Vérifie que toutes les adjacences internes d'un span [start..=end] sont valides.
#[inline]
fn span_internal_valid(adj_valid: &[bool], start: usize, end: usize) -> bool {
    for p in start..end {
        if !adj_valid[p] {
            return false;
        }
    }
    true
}

/// Construit p_start[s] = p_end[s + len - 1] (si adjacences internes valides), version Tape.
fn derive_p_start_var(
    tape: &mut Tape,
    p_end: &[Var],
    len_m: usize,
    adj_valid: &[bool],
) -> Vec<Var> {
    let l = p_end.len();
    let zero = tape.constant(0.0);
    if len_m <= 1 {
        return p_end.to_vec();
    }
    let mut out = vec![zero; l];
    for s in 0..l {
        let e = s + len_m - 1;
        if e < l && span_internal_valid(adj_valid, s, e) {
            out[s] = p_end[e];
        }
    }
    out
}

/// Version f64 de `derive_p_start_var`.
fn derive_p_start_f64(p_end: &[f64], len_m: usize, adj_valid: &[bool]) -> Vec<f64> {
    let l = p_end.len();
    if len_m <= 1 {
        return p_end.to_vec();
    }
    let mut out = vec![0.0; l];
    for s in 0..l {
        let e = s + len_m - 1;
        if e < l && span_internal_valid(adj_valid, s, e) {
            out[s] = p_end[e];
        }
    }
    out
}

// ============================================================================
// MLP ASYMETRIQUES PARTAGES (Tape ET f64)
// ============================================================================
fn eval_psi_head_var(
    tape: &mut Tape,
    p: &ParamsVar,
    input: &[Var],
    head: usize,
) -> Var {
    let lay = &p.layout;
    let he = lay.h_edge;
    let ie = lay.in_edge;
    let mut hid = Vec::with_capacity(he);
    for h in 0..he {
        let row_off = lay.psi_w1 + h * ie;
        let mut acc = p.vars[lay.psi_b1 + h];
        for j in 0..ie {
            let prod = tape.mul(p.vars[row_off + j], input[j]);
            acc = tape.add(acc, prod);
        }
        hid.push(tape.tanh(acc));
    }
    let out_off = lay.psi_w2 + head * he;
    let mut out = p.vars[lay.psi_b2 + head];
    for h in 0..he {
        let prod = tape.mul(p.vars[out_off + h], hid[h]);
        out = tape.add(out, prod);
    }
    tape.tanh(out)
}

fn eval_psi_head_f64(p: &Params, input: &[f64], head: usize) -> f64 {
    let lay = &p.layout;
    let he = lay.h_edge;
    let ie = lay.in_edge;
    let mut out = p.data[lay.psi_b2 + head];
    let out_off = lay.psi_w2 + head * he;
    for h in 0..he {
        let row_off = lay.psi_w1 + h * ie;
        let mut acc = p.data[lay.psi_b1 + h];
        for j in 0..ie {
            acc += p.data[row_off + j] * input[j];
        }
        out += p.data[out_off + h] * acc.tanh();
    }
    out.tanh()
}

fn eval_phi_head_var(
    tape: &mut Tape,
    p: &ParamsVar,
    input: &[Var],
    head: usize,
) -> Var {
    let lay = &p.layout;
    let hb = lay.h_bias;
    let ib = lay.in_bias;
    let mut hid = Vec::with_capacity(hb);
    for h in 0..hb {
        let row_off = lay.phi_w1 + h * ib;
        let mut acc = p.vars[lay.phi_b1 + h];
        for j in 0..ib {
            let prod = tape.mul(p.vars[row_off + j], input[j]);
            acc = tape.add(acc, prod);
        }
        hid.push(tape.tanh(acc));
    }
    let out_off = lay.phi_w2 + head * hb;
    let mut out = p.vars[lay.phi_b2 + head];
    for h in 0..hb {
        let prod = tape.mul(p.vars[out_off + h], hid[h]);
        out = tape.add(out, prod);
    }
    tape.tanh(out)
}

fn eval_phi_head_f64(p: &Params, input: &[f64], head: usize) -> f64 {
    let lay = &p.layout;
    let hb = lay.h_bias;
    let ib = lay.in_bias;
    let mut out = p.data[lay.phi_b2 + head];
    let out_off = lay.phi_w2 + head * hb;
    for h in 0..hb {
        let row_off = lay.phi_w1 + h * ib;
        let mut acc = p.data[lay.phi_b1 + h];
        for j in 0..ib {
            acc += p.data[row_off + j] * input[j];
        }
        out += p.data[out_off + h] * acc.tanh();
    }
    out.tanh()
}

fn matvec_var(
    tape: &mut Tape,
    vars: &[Var],
    off: usize,
    rows: usize,
    cols: usize,
    x: &[Var],
) -> Vec<Var> {
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row_off = off + r * cols;
        let mut acc = tape.mul(vars[row_off], x[0]);
        for c in 1..cols {
            let p = tape.mul(vars[row_off + c], x[c]);
            acc = tape.add(acc, p);
        }
        out.push(acc);
    }
    out
}

fn matvec_f64(data: &[f64], off: usize, rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows];
    for r in 0..rows {
        let row_off = off + r * cols;
        let mut acc = 0.0;
        for c in 0..cols {
            acc += data[row_off + c] * x[c];
        }
        out[r] = acc;
    }
    out
}

// ============================================================================
// PROJECTION BUDGET L1 ENTRANT PAR NOEUD CIBLE (DIFFERENTIABLE ET f64)
// ============================================================================
fn project_budget_l1_var(
    tape: &mut Tape,
    k_ee: &mut [Vec<Var>],
    k_eh: &mut [Vec<Var>],
    b_e: &mut [Var],
    k_he: &mut [Vec<Var>],
    k_hh: &mut [Vec<Var>],
    b_h: &mut [Var],
    w_max: f64,
) {
    let m_e = b_e.len();
    let m_h = b_h.len();

    for r in 0..m_e {
        b_e[r] = tape.clamp(b_e[r], -w_max, w_max);
        for c in 0..m_e {
            k_ee[r][c] = tape.clamp(k_ee[r][c], -w_max, w_max);
        }
        if m_h > 0 {
            let mut sum_abs = tape.constant(0.0);
            for j in 0..m_h {
                let a = tape.abs(k_eh[r][j]);
                sum_abs = tape.add(sum_abs, a);
            }
            if tape.val(sum_abs) > w_max {
                let wv = tape.constant(w_max);
                let sc = tape.div(wv, sum_abs);
                for j in 0..m_h {
                    k_eh[r][j] = tape.mul(k_eh[r][j], sc);
                }
            }
        }
    }

    for i in 0..m_h {
        b_h[i] = tape.clamp(b_h[i], -w_max, w_max);
        let mut sum_hh = tape.constant(0.0);
        for j in 0..m_h {
            let a = tape.abs(k_hh[i][j]);
            sum_hh = tape.add(sum_hh, a);
        }
        let mut max_he = tape.constant(0.0);
        for c in 0..m_e {
            let a = tape.abs(k_he[i][c]);
            max_he = tape.max2(max_he, a);
        }
        let total = tape.add(sum_hh, max_he);
        if tape.val(total) > w_max {
            let wv = tape.constant(w_max);
            let sc = tape.div(wv, total);
            for j in 0..m_h {
                k_hh[i][j] = tape.mul(k_hh[i][j], sc);
            }
            for c in 0..m_e {
                k_he[i][c] = tape.mul(k_he[i][c], sc);
            }
        }
    }
}

fn project_budget_l1_f64(
    k_ee: &mut [Vec<f64>],
    k_eh: &mut [Vec<f64>],
    b_e: &mut [f64],
    k_he: &mut [Vec<f64>],
    k_hh: &mut [Vec<f64>],
    b_h: &mut [f64],
    w_max: f64,
) {
    let m_e = b_e.len();
    let m_h = b_h.len();

    for r in 0..m_e {
        b_e[r] = b_e[r].clamp(-w_max, w_max);
        for c in 0..m_e {
            k_ee[r][c] = k_ee[r][c].clamp(-w_max, w_max);
        }
        let sum_eh: f64 = k_eh[r].iter().map(|x| x.abs()).sum();
        if sum_eh > w_max {
            let sc = w_max / sum_eh;
            for v in &mut k_eh[r] {
                *v *= sc;
            }
        }
    }

    for i in 0..m_h {
        b_h[i] = b_h[i].clamp(-w_max, w_max);
        let sum_hh: f64 = k_hh[i].iter().map(|x| x.abs()).sum();
        let max_he: f64 = k_he[i].iter().map(|x| x.abs()).fold(0.0, f64::max);
        let total = sum_hh + max_he;
        if total > w_max {
            let sc = w_max / total;
            for v in &mut k_hh[i] {
                *v *= sc;
            }
            for v in &mut k_he[i] {
                *v *= sc;
            }
        }
    }
}

// ============================================================================
// PURETE MULTI-OCTETS ET CONTRADICTION POSITIONNELLE SUR P(t)
// ============================================================================
fn compute_span_purity_and_cont_var(
    tape: &mut Tape,
    seq: &SoftSeq,
    p_end_m: &[Var],
    len_m: usize,
) -> (Var, Var, Vec<Var>) {
    let l = seq.rows.len();
    let c = seq.c;
    let zero = tape.constant(0.0);
    let mut r_cont = vec![zero; l];

    let mut mass = tape.constant(1e-8);
    let mut valid_ends = Vec::new();
    if len_m >= 1 && len_m <= l {
        for e in (len_m - 1)..l {
            let s = e + 1 - len_m;
            if span_internal_valid(&seq.adj_valid, s, e) {
                valid_ends.push(e);
                mass = tape.add(mass, p_end_m[e]);
            }
        }
    }
    if valid_ends.is_empty() || tape.val(mass) <= 1e-7 {
        return (zero, zero, r_cont);
    }

    let mut q_offs: Vec<Vec<Var>> = Vec::with_capacity(len_m);
    let mut pur_prod = tape.constant(1.0);
    for off in 0..len_m {
        let mut q = Vec::with_capacity(c);
        let mut pur_off = tape.constant(0.0);
        for k in 0..c {
            let mut acc = tape.constant(0.0);
            for &e in &valid_ends {
                let bp = e + 1 - len_m + off;
                let prod = tape.mul(p_end_m[e], seq.rows[bp][k]);
                acc = tape.add(acc, prod);
            }
            let qk = tape.div(acc, mass);
            let qk2 = tape.mul(qk, qk);
            pur_off = tape.add(pur_off, qk2);
            q.push(qk);
        }
        pur_prod = tape.mul(pur_prod, pur_off);
        q_offs.push(q);
    }

    let mass_denom = tape.add_const(mass, 0.15);
    let mass_gate = tape.div(mass, mass_denom);
    let eff_purity = tape.mul(pur_prod, mass_gate);

    let inv_len = 1.0 / len_m as f64;
    let one = tape.constant(1.0);
    for &e in &valid_ends {
        let mut agree = tape.constant(0.0);
        for off in 0..len_m {
            let bp = e + 1 - len_m + off;
            let mut dot = tape.constant(0.0);
            for k in 0..c {
                let prod = tape.mul(seq.rows[bp][k], q_offs[off][k]);
                dot = tape.add(dot, prod);
            }
            agree = tape.add(agree, dot);
        }
        let agree_avg = tape.scale(agree, inv_len);
        let diff = tape.sub(one, agree_avg);
        r_cont[e] = tape.relu(diff);
    }

    (eff_purity, mass_gate, r_cont)
}

fn compute_span_purity_and_cont_f64(
    seq: &HardSoftSeq,
    p_end_m: &[f64],
    len_m: usize,
) -> (f64, f64, Vec<f64>) {
    let l = seq.rows.len();
    let c = seq.c;
    let mut r_cont = vec![0.0; l];

    let mut mass = 1e-8;
    let mut valid_ends = Vec::new();
    if len_m >= 1 && len_m <= l {
        for e in (len_m - 1)..l {
            let s = e + 1 - len_m;
            if span_internal_valid(&seq.adj_valid, s, e) {
                valid_ends.push(e);
                mass += p_end_m[e];
            }
        }
    }
    if valid_ends.is_empty() || mass <= 1e-7 {
        return (0.0, 0.0, r_cont);
    }

    let mut q_offs = vec![vec![0.0; c]; len_m];
    let mut pur_prod = 1.0;
    for off in 0..len_m {
        let mut pur_off = 0.0;
        for k in 0..c {
            let mut acc = 0.0;
            for &e in &valid_ends {
                let bp = e + 1 - len_m + off;
                acc += p_end_m[e] * seq.rows[bp][k];
            }
            let qk = acc / mass;
            q_offs[off][k] = qk;
            pur_off += qk * qk;
        }
        pur_prod *= pur_off;
    }

    let mass_gate = mass / (mass + 0.15);
    let eff_purity = pur_prod * mass_gate;

    let inv_len = 1.0 / len_m as f64;
    for &e in &valid_ends {
        let mut agree = 0.0;
        for off in 0..len_m {
            let bp = e + 1 - len_m + off;
            for k in 0..c {
                agree += seq.rows[bp][k] * q_offs[off][k];
            }
        }
        r_cont[e] = (1.0 - agree * inv_len).max(0.0);
    }

    (eff_purity, mass_gate, r_cont)
}

// ============================================================================
// CHERCHEUR DIFFERENTIABLE COMPLET (BPTT SUR Tape)
// ============================================================================
pub fn seek_differentiable(
    tape: &mut Tape,
    p: &ParamsVar,
    seq: &SoftSeq,
    m_span: usize,
    m_h: usize,
    t_steps: usize,
    rng: &mut Rng64,
) -> SculptedCauseVar {
    let cfg = p.cfg;
    let lay: &ParamLayout = &p.layout;
    let d = cfg.d_z;
    let l = seq.rows.len();
    let c_bytes = seq.c;
    let m_e = c_bytes + m_span;
    let m_tot = m_e + m_h;
    let zero = tape.constant(0.0);
    let one = tape.constant(1.0);

    // Scalaires de dynamique abductive
    let lambda_z = tape.sigmoid(p.vars[lay.alpha_z_raw]);
    let one_m_lz = tape.sub(one, lambda_z);
    let gamma_u = tape.sigmoid(p.vars[lay.gamma_u_raw]);
    let one_m_gu = tape.sub(one, gamma_u);
    let beta_u = softplus_var(tape, p.vars[lay.beta_u_raw]);
    let delta_k_sig = tape.sigmoid(p.vars[lay.delta_k_raw]);
    let delta_k = tape.scale(delta_k_sig, 0.25);
    let one_m_dk = tape.sub(one, delta_k);
    let eta_k = softplus_var(tape, p.vars[lay.eta_k_raw]);
    let eta_b = softplus_var(tape, p.vars[lay.eta_b_raw]);
    let kappa_sens = softplus_var(tape, p.vars[lay.kappa_sens_raw]);
    let kappa_abd = softplus_var(tape, p.vars[lay.kappa_abd_raw]);
    let init_bi_scale = softplus_var(tape, p.vars[lay.init_bi_scale_raw]);
    let k_hh_diag = softplus_var(tape, p.vars[lay.k_hh_diag_raw]);
    let gamma_seed_base = softplus_var(tape, p.vars[lay.gamma_seed_raw]);
    let gamma_seed_sharp = tape.add_const(gamma_seed_base, 8.0);

    // 1. Initialisation de la couche d'ancrage P(0) = (p_start, p_end)
    let mut p_end: Vec<Vec<Var>> = Vec::with_capacity(m_e);
    let mut p_start: Vec<Vec<Var>> = Vec::with_capacity(m_e);
    let mut unit_lens: Vec<usize> = vec![1; m_e];
    let mut span_purity: Vec<Var> = vec![one; m_e];

    for c in 0..c_bytes {
        let col: Vec<Var> = (0..l).map(|pos| seq.rows[pos][c]).collect();
        p_end.push(col.clone());
        p_start.push(col);
    }
    for s in 0..m_span {
        p_end.push(vec![zero; l]);
        p_start.push(vec![zero; l]);
        unit_lens[c_bytes + s] = 2;
        span_purity[c_bytes + s] = zero;
    }

    // 2. Initialisation des régimes z_e, z_h (équivariants + brisure de symétrie)
    let mut z_e: Vec<Vec<Var>> = Vec::with_capacity(m_e);
    for c in 0..c_bytes {
        let mut z = Vec::with_capacity(d);
        for k in 0..d {
            let n = slot_sym_noise(c + 1, k + 3) * 0.2;
            z.push(tape.add_const(p.vars[lay.z_init_y + k], n));
        }
        z_e.push(z);
    }
    for s in 0..m_span {
        let mut z = Vec::with_capacity(d);
        for k in 0..d {
            let n = slot_sym_noise(s + 17, k + 11) * 0.4;
            z.push(tape.add_const(p.vars[lay.z_init_span + k], n));
        }
        z_e.push(z);
    }
    let mut z_h: Vec<Vec<Var>> = Vec::with_capacity(m_h);
    for i in 0..m_h {
        let mut z = Vec::with_capacity(d);
        for k in 0..d {
            let n = rng.next_normal() * 0.25;
            z.push(tape.add_const(p.vars[lay.z_init_h + k], n));
        }
        z_h.push(z);
    }

    // 3. Initialisation de la cause K(0), b(0) et fatigue d'arêtes u(0)
    let mut k_ee = vec![vec![zero; m_e]; m_e];
    let mut k_eh = vec![vec![zero; m_h]; m_e];
    let mut b_e = vec![zero; m_e];
    let mut k_he = vec![vec![zero; m_e]; m_h];
    let mut k_hh = vec![vec![zero; m_h]; m_h];
    let mut b_h = vec![zero; m_h];

    for prev in 0..c_bytes {
        let mut probs = vec![0.0; c_bytes];
        let mut sum = 0.0;
        for next in 0..c_bytes {
            probs[next] = seq.p_bi[prev][next].max(1e-4);
            sum += probs[next];
        }
        for v in &mut probs {
            *v /= sum;
        }
        let mean_log: f64 = probs.iter().map(|v| v.ln()).sum::<f64>() / c_bytes as f64;
        for next in 0..c_bytes {
            let l_val = (probs[next].ln() - mean_log).clamp(-8.0, 8.0);
            k_ee[next][prev] = tape.scale(init_bi_scale, l_val);
        }
    }
    for r in 0..m_e {
        for j in 0..m_h {
            k_eh[r][j] = tape.constant(rng.next_normal() * 0.40);
        }
    }
    for i in 0..m_h {
        for c in 0..m_e {
            k_he[i][c] = tape.constant(rng.next_normal() * 0.40);
        }
        for j in 0..m_h {
            let base_n = rng.next_normal() * 0.35;
            if i == j {
                k_hh[i][j] = tape.add_const(k_hh_diag, base_n * 0.25);
            } else {
                k_hh[i][j] = tape.constant(base_n);
            }
        }
    }

    let mut u_edge = vec![vec![zero; m_tot]; m_tot];
    let mut rho_e = vec![vec![zero; 3]; m_e];
    let mut rho_h = vec![vec![zero; 3]; m_h];
    let mut r_miss_pos = vec![tape.constant(0.5); l];

    // ========================================================================
    // BOUCLE DE DELIBERATION ABDUCTIVE (t = 0 .. t_steps)
    // ========================================================================
    for _step in 0..t_steps {
        // --------------------------------------------------------------------
        // ETAPE A : Cristallisation de spans multi-octets P(t)
        // --------------------------------------------------------------------
        for slot in 0..m_span {
            let m = c_bytes + slot;

            let mut gate_in = Vec::with_capacity(d + 3);
            gate_in.extend_from_slice(&z_e[m]);
            gate_in.extend_from_slice(&rho_e[m]);
            let mut gates = [zero; 5];
            for g in 0..5 {
                let row_off = lay.w_span_gate + g * (d + 3);
                let mut acc = p.vars[lay.b_span_gate + g];
                for j in 0..(d + 3) {
                    let prod = tape.mul(p.vars[row_off + j], gate_in[j]);
                    acc = tape.add(acc, prod);
                }
                gates[g] = tape.sigmoid(acc);
            }
            let (a0, a_eq, a_conj, a_miss, a_prune) =
                (gates[0], gates[1], gates[2], gates[3], gates[4]);

            // Sélection attentionnelle équivariante du prédécesseur n < m dans V_E
            let q_m = matvec_var(tape, &p.vars, lay.w_prev_q, d, d, &z_e[m]);
            let inv_sqrt_d = 1.0 / (d as f64).sqrt();
            let mut prev_logits = Vec::with_capacity(m);
            for n in 0..m {
                let k_n = matvec_var(tape, &p.vars, lay.w_prev_k, d, d, &z_e[n]);
                let sc = tape.dot(&q_m, &k_n);
                let sc_scaled = tape.scale(sc, inv_sqrt_d);
                let total = tape.add(sc_scaled, k_ee[m][n]);
                prev_logits.push(total);
            }
            let prev_attn = tape.softmax(&prev_logits);

            let mut best_prev = 0usize;
            let mut best_att = f64::NEG_INFINITY;
            for n in 0..m {
                let v = tape.val(prev_attn[n]);
                if v > best_att {
                    best_att = v;
                    best_prev = n;
                }
            }
            unit_lens[m] = (unit_lens[best_prev] + 1).clamp(2, cfg.max_span_len);

            let mut p_prev_end = vec![zero; l];
            for pos in 0..l {
                let mut acc = zero;
                for n in 0..m {
                    let prod = tape.mul(prev_attn[n], p_end[n][pos]);
                    acc = tape.add(acc, prod);
                }
                p_prev_end[pos] = acc;
            }
            let shifted_prev = seq.apply_adj(tape, &p_prev_end);

            // Recrutement net sur les pics de résidu (bord courant + bord suivant), auto-atténué quand rempli
            let (_, mass_gate_cur, r_cont_m) =
                compute_span_purity_and_cont_var(tape, seq, &p_end[m], unit_lens[m]);
            let one_m_mg = tape.sub(one, mass_gate_cur);

            let mut seed_logits = Vec::with_capacity(l);
            for pos in 0..l {
                let r_cur = r_miss_pos[pos];
                let r_nxt = if pos + 1 < l && seq.adj_valid[pos] {
                    r_miss_pos[pos + 1]
                } else {
                    zero
                };
                let r_pair = tape.add(r_cur, r_nxt);
                let r_avg = tape.scale(r_pair, 0.5);
                let noisy = tape.add_const(r_avg, slot_sym_noise(pos, slot));
                seed_logits.push(tape.mul(gamma_seed_sharp, noisy));
            }
            let seed_soft = tape.softmax(&seed_logits);
            let mut max_s = tape.constant(1e-12);
            for &v in &seed_soft {
                max_s = tape.max2(max_s, v);
            }
            let mut seed_dist = Vec::with_capacity(l);
            for v in seed_soft {
                let norm_v = tape.div(v, max_s);
                seed_dist.push(tape.mul(norm_v, one_m_mg));
            }

            // Base d'équivalence
            let mut base_v = Vec::with_capacity(l);
            let mut base_sum = tape.constant(1e-6);
            for pos in 0..l {
                let add_s = tape.mul(a_miss, seed_dist[pos]);
                let bv = tape.add(p_end[m][pos], add_s);
                base_v.push(bv);
                base_sum = tape.add(base_sum, bv);
            }
            let eq_raw = seq.apply_eq(tape, &base_v);
            let mut e_eq = Vec::with_capacity(l);
            for pos in 0..l {
                let ev = tape.div(eq_raw[pos], base_sum);
                e_eq.push(tape.clamp(ev, 0.0, 1.0));
            }

            // Mise à jour par les 5 portes : rétention + égalité + CONJONCTION + recrutement - élagage
            let mut new_p_end = Vec::with_capacity(l);
            for pos in 0..l {
                let t0 = tape.mul(a0, p_end[m][pos]);
                let t_eq = tape.mul(a_eq, e_eq[pos]);
                let conj_pos = tape.mul(shifted_prev[pos], e_eq[pos]);
                let t_conj = tape.mul(a_conj, conj_pos);
                let t_miss = tape.mul(a_miss, seed_dist[pos]);
                let cont_cur = tape.mul(r_cont_m[pos], p_end[m][pos]);
                let t_prune = tape.mul(a_prune, cont_cur);

                let s1 = tape.add(t0, t_eq);
                let s2 = tape.add(s1, t_conj);
                let s3 = tape.add(s2, t_miss);
                let s4 = tape.sub(s3, t_prune);
                new_p_end.push(tape.clamp(s4, 0.0, 1.0));
            }
            p_end[m] = new_p_end;
            p_start[m] = derive_p_start_var(tape, &p_end[m], unit_lens[m], &seq.adj_valid);
            let (pur_m, _, _) = compute_span_purity_and_cont_var(tape, seq, &p_end[m], unit_lens[m]);
            span_purity[m] = pur_m;
        }

        // --------------------------------------------------------------------
        // ETAPE B : Déroulement causal continu + sondage + vague abductive adjointe
        // --------------------------------------------------------------------
        let mut h_cur = vec![tape.constant(0.5); m_h];

        let mut miss_e = vec![zero; m_e];
        let mut cont_e = vec![zero; m_e];
        let mut sens_e = vec![zero; m_e];
        let mut sens_h = vec![zero; m_h];
        let mut act_e_avg = vec![zero; m_e];
        let mut act_h_avg = vec![zero; m_h];

        let mut corr_ee = vec![vec![zero; m_e]; m_e];
        let mut corr_eh = vec![vec![zero; m_h]; m_e];
        let mut corr_he = vec![vec![zero; m_e]; m_h];
        let mut corr_hh = vec![vec![zero; m_h]; m_h];
        let mut corr_be = vec![zero; m_e];
        let mut corr_bh = vec![zero; m_h];

        let mut next_r_miss_pos = vec![zero; l];
        let mut valid_count = 0usize;
        let eta_probe_h: Vec<f64> = (0..m_h).map(|_| rng.next_normal() * SIGMA_PROBE).collect();

        // Historique par segment d'adjacence valide pour la vague abductive adjointe
        struct SegStepVar {
            x_in: Vec<Var>,
            h_cur: Vec<Var>,
            h_next: Vec<Var>,
            err_e: Vec<Var>,
        }
        let mut seg_buf: Vec<SegStepVar> = Vec::new();

        let flush_adjoint_wave = |tape: &mut Tape,
                                  buf: &mut Vec<SegStepVar>,
                                  k_eh: &[Vec<Var>],
                                  k_hh: &[Vec<Var>],
                                  corr_he: &mut [Vec<Var>],
                                  corr_hh: &mut [Vec<Var>],
                                  corr_bh: &mut [Var]| {
            if buf.is_empty() {
                return;
            }
            let zero_v = tape.constant(0.0);
            let one_v = tape.constant(1.0);
            let mut lambda_h = vec![zero_v; m_h];

            for st in buf.iter().rev() {
                let mut delta_a_h = Vec::with_capacity(m_h);
                for i in 0..m_h {
                    let one_m_hn = tape.sub(one_v, st.h_next[i]);
                    let sig_d = tape.mul(st.h_next[i], one_m_hn);
                    let dah = tape.mul(lambda_h[i], sig_d);
                    delta_a_h.push(dah);

                    corr_bh[i] = tape.add(corr_bh[i], dah);
                    for src in 0..m_e {
                        let g_he = tape.mul(dah, st.x_in[src]);
                        corr_he[i][src] = tape.add(corr_he[i][src], g_he);
                    }
                    for j in 0..m_h {
                        let g_hh = tape.mul(dah, st.h_cur[j]);
                        corr_hh[i][j] = tape.add(corr_hh[i][j], g_hh);
                    }
                }

                // Adjoint rétrograde vers h_cur : erreur prédictive courante + futurs latents
                let mut next_lambda = Vec::with_capacity(m_h);
                for i in 0..m_h {
                    let mut back_e = zero_v;
                    for dst in 0..m_e {
                        let prod = tape.mul(k_eh[dst][i], st.err_e[dst]);
                        back_e = tape.add(back_e, prod);
                    }
                    let mut back_h = zero_v;
                    for j in 0..m_h {
                        let prod = tape.mul(k_hh[j][i], delta_a_h[j]);
                        back_h = tape.add(back_h, prod);
                    }
                    next_lambda.push(tape.add(back_e, back_h));
                }
                lambda_h = next_lambda;
            }
            buf.clear();
        };

        for pos in 0..l.saturating_sub(1) {
            if !seq.adj_valid[pos] {
                flush_adjoint_wave(
                    tape,
                    &mut seg_buf,
                    &k_eh,
                    &k_hh,
                    &mut corr_he,
                    &mut corr_hh,
                    &mut corr_bh,
                );
                h_cur = vec![tape.constant(0.5); m_h];
                continue;
            }
            valid_count += 1;

            let mut x_in_raw = Vec::with_capacity(m_e);
            let mut x_tgt_raw = Vec::with_capacity(m_e);
            let mut sum_in = tape.constant(1e-8);
            let mut sum_tgt = tape.constant(1e-8);
            for m in 0..m_e {
                let xi = if m < c_bytes {
                    p_end[m][pos]
                } else {
                    tape.mul(p_end[m][pos], span_purity[m])
                };
                let xt = if m < c_bytes {
                    p_start[m][pos + 1]
                } else {
                    tape.mul(p_start[m][pos + 1], span_purity[m])
                };
                x_in_raw.push(xi);
                x_tgt_raw.push(xt);
                sum_in = tape.add(sum_in, xi);
                sum_tgt = tape.add(sum_tgt, xt);
            }
            let mut x_in = Vec::with_capacity(m_e);
            let mut x_tgt = Vec::with_capacity(m_e);
            for m in 0..m_e {
                let xi = tape.div(x_in_raw[m], sum_in);
                let xt = tape.div(x_tgt_raw[m], sum_tgt);
                x_in.push(xi);
                x_tgt.push(xt);
                act_e_avg[m] = tape.add(act_e_avg[m], xi);
            }
            for i in 0..m_h {
                act_h_avg[i] = tape.add(act_h_avg[i], h_cur[i]);
            }

            let mut logits_e = Vec::with_capacity(m_e);
            let mut logits_e_probe = Vec::with_capacity(m_e);
            for dst in 0..m_e {
                let mut acc = b_e[dst];
                for src in 0..m_e {
                    let prod = tape.mul(k_ee[dst][src], x_in[src]);
                    acc = tape.add(acc, prod);
                }
                let mut acc_p = acc;
                for j in 0..m_h {
                    let prod = tape.mul(k_eh[dst][j], h_cur[j]);
                    acc = tape.add(acc, prod);
                    let hp = tape.add_const(h_cur[j], eta_probe_h[j]);
                    let hpc = tape.clamp(hp, 0.0, 1.0);
                    let prodp = tape.mul(k_eh[dst][j], hpc);
                    acc_p = tape.add(acc_p, prodp);
                }
                logits_e.push(acc);
                logits_e_probe.push(acc_p);
            }
            let p_hat = tape.softmax(&logits_e);
            let p_hat_p = tape.softmax(&logits_e_probe);

            let mut err_e = Vec::with_capacity(m_e);
            let mut pos_err = zero;
            for dst in 0..m_e {
                let diff = tape.sub(x_tgt[dst], p_hat[dst]);
                err_e.push(diff);
                let miss_d = tape.relu(diff);
                let neg_diff = tape.neg(diff);
                let cont_d = tape.relu(neg_diff);
                let dp = tape.sub(p_hat_p[dst], p_hat[dst]);
                let abs_dp = tape.abs(dp);

                miss_e[dst] = tape.add(miss_e[dst], miss_d);
                cont_e[dst] = tape.add(cont_e[dst], cont_d);
                sens_e[dst] = tape.add(sens_e[dst], abs_dp);
                corr_be[dst] = tape.add(corr_be[dst], diff);

                if dst < c_bytes {
                    pos_err = tape.add(pos_err, miss_d);
                }
                for src in 0..m_e {
                    let g = tape.mul(diff, x_in[src]);
                    corr_ee[dst][src] = tape.add(corr_ee[dst][src], g);
                }
                for j in 0..m_h {
                    let g = tape.mul(diff, h_cur[j]);
                    corr_eh[dst][j] = tape.add(corr_eh[dst][j], g);
                }
            }
            next_r_miss_pos[pos + 1] = pos_err;

            let mut h_next = Vec::with_capacity(m_h);
            for i in 0..m_h {
                let mut acc = b_h[i];
                for src in 0..m_e {
                    let prod = tape.mul(k_he[i][src], x_in[src]);
                    acc = tape.add(acc, prod);
                }
                let mut acc_p = acc;
                for j in 0..m_h {
                    let prod = tape.mul(k_hh[i][j], h_cur[j]);
                    acc = tape.add(acc, prod);
                    let hp = tape.add_const(h_cur[j], eta_probe_h[j]);
                    let hpc = tape.clamp(hp, 0.0, 1.0);
                    let prodp = tape.mul(k_hh[i][j], hpc);
                    acc_p = tape.add(acc_p, prodp);
                }
                let hn = tape.sigmoid(acc);
                let hnp = tape.sigmoid(acc_p);
                let dh = tape.sub(hnp, hn);
                let abs_dh = tape.abs(dh);
                sens_h[i] = tape.add(sens_h[i], abs_dh);
                h_next.push(hn);
            }

            seg_buf.push(SegStepVar {
                x_in,
                h_cur: h_cur.clone(),
                h_next: h_next.clone(),
                err_e,
            });
            h_cur = h_next;
        }
        flush_adjoint_wave(
            tape,
            &mut seg_buf,
            &k_eh,
            &k_hh,
            &mut corr_he,
            &mut corr_hh,
            &mut corr_bh,
        );

        r_miss_pos = next_r_miss_pos;
        let inv_n = 1.0 / valid_count.max(1) as f64;
        for m in 0..m_e {
            miss_e[m] = tape.scale(miss_e[m], inv_n);
            cont_e[m] = tape.scale(cont_e[m], inv_n);
            sens_e[m] = tape.scale(sens_e[m], inv_n);
            act_e_avg[m] = tape.scale(act_e_avg[m], inv_n);
            corr_be[m] = tape.scale(corr_be[m], inv_n);
            for src in 0..m_e {
                corr_ee[m][src] = tape.scale(corr_ee[m][src], inv_n);
            }
            for j in 0..m_h {
                corr_eh[m][j] = tape.scale(corr_eh[m][j], inv_n);
            }
        }
        for i in 0..m_h {
            sens_h[i] = tape.scale(sens_h[i], inv_n);
            act_h_avg[i] = tape.scale(act_h_avg[i], inv_n);
            corr_bh[i] = tape.scale(corr_bh[i], inv_n);
            for src in 0..m_e {
                corr_he[i][src] = tape.scale(corr_he[i][src], inv_n);
            }
            for j in 0..m_h {
                corr_hh[i][j] = tape.scale(corr_hh[i][j], inv_n);
            }
        }

        // Canal 3 : fourche par suffisance individuelle par paire de parents
        let mut fork_e = vec![zero; m_e];
        for dst in 0..m_e {
            let mut suffs = Vec::with_capacity(m_tot);
            for src in 0..m_e {
                if src == dst {
                    continue;
                }
                let ka = tape.mul(k_ee[dst][src], act_e_avg[src]);
                let l = tape.add(ka, b_e[dst]);
                suffs.push(tape.sigmoid(l));
            }
            for j in 0..m_h {
                let ka = tape.mul(k_eh[dst][j], act_h_avg[j]);
                let l = tape.add(ka, b_e[dst]);
                suffs.push(tape.sigmoid(l));
            }
            let mut best_f = zero;
            for a in 0..suffs.len() {
                for b in (a + 1)..suffs.len() {
                    let mn = tape.min2(suffs[a], suffs[b]);
                    best_f = tape.max2(best_f, mn);
                }
            }
            fork_e[dst] = best_f;
        }
        let mut fork_h = vec![zero; m_h];
        for i in 0..m_h {
            let mut suffs = Vec::with_capacity(m_tot);
            for src in 0..m_e {
                let ka = tape.mul(k_he[i][src], act_e_avg[src]);
                let l = tape.add(ka, b_h[i]);
                suffs.push(tape.sigmoid(l));
            }
            for j in 0..m_h {
                if j == i {
                    continue;
                }
                let ka = tape.mul(k_hh[i][j], act_h_avg[j]);
                let l = tape.add(ka, b_h[i]);
                suffs.push(tape.sigmoid(l));
            }
            let mut best_f = zero;
            for a in 0..suffs.len() {
                for b in (a + 1)..suffs.len() {
                    let mn = tape.min2(suffs[a], suffs[b]);
                    best_f = tape.max2(best_f, mn);
                }
            }
            fork_h[i] = best_f;
        }

        for m in 0..m_e {
            rho_e[m] = vec![miss_e[m], cont_e[m], fork_e[m]];
        }
        for i in 0..m_h {
            let mut w_sum = tape.constant(1e-6);
            let mut r0 = zero;
            let mut r1 = zero;
            for dst in 0..m_e {
                let aw = tape.abs(k_eh[dst][i]);
                w_sum = tape.add(w_sum, aw);
                let t0 = tape.mul(aw, miss_e[dst]);
                let t1 = tape.mul(aw, cont_e[dst]);
                r0 = tape.add(r0, t0);
                r1 = tape.add(r1, t1);
            }
            let rm0 = tape.div(r0, w_sum);
            let rm1 = tape.div(r1, w_sum);
            rho_h[i] = vec![rm0, rm1, fork_h[i]];
        }

        // --------------------------------------------------------------------
        // ETAPE C : Passage de messages asymétrique (W_fwd != W_bwd^T) sur z
        // --------------------------------------------------------------------
        let mut z_all: Vec<Vec<Var>> = Vec::with_capacity(m_tot);
        z_all.extend(z_e.iter().cloned());
        z_all.extend(z_h.iter().cloned());
        let mut rho_all: Vec<Vec<Var>> = Vec::with_capacity(m_tot);
        rho_all.extend(rho_e.iter().cloned());
        rho_all.extend(rho_h.iter().cloned());

        let k_all: Vec<Vec<Var>> = (0..m_tot)
            .map(|dst| {
                (0..m_tot)
                    .map(|src| {
                        if dst < m_e && src < m_e {
                            k_ee[dst][src]
                        } else if dst < m_e {
                            k_eh[dst][src - m_e]
                        } else if src < m_e {
                            k_he[dst - m_e][src]
                        } else {
                            k_hh[dst - m_e][src - m_e]
                        }
                    })
                    .collect()
            })
            .collect();

        let mut wf_z = Vec::with_capacity(m_tot);
        let mut wb_z = Vec::with_capacity(m_tot);
        for n in 0..m_tot {
            wf_z.push(matvec_var(tape, &p.vars, lay.w_fwd, d, d, &z_all[n]));
            wb_z.push(matvec_var(tape, &p.vars, lay.w_bwd, d, d, &z_all[n]));
        }

        let inv_m = 1.0 / m_tot as f64;
        let mut new_z_all = Vec::with_capacity(m_tot);
        for m in 0..m_tot {
            let self_v = matvec_var(tape, &p.vars, lay.w_self, d, d, &z_all[m]);
            let rho_v = matvec_var(tape, &p.vars, lay.w_rho, d, 3, &rho_all[m]);

            let mut u_bar = zero;
            for n in 0..m_tot {
                u_bar = tape.add(u_bar, u_edge[m][n]);
            }
            u_bar = tape.scale(u_bar, inv_m);

            let mut msg_fwd = vec![zero; d];
            let mut msg_bwd = vec![zero; d];
            for n in 0..m_tot {
                let k_mn = tape.tanh(k_all[m][n]);
                let k_nm = tape.tanh(k_all[n][m]);
                for k in 0..d {
                    let tf = tape.mul(k_mn, wf_z[n][k]);
                    let tb = tape.mul(k_nm, wb_z[n][k]);
                    msg_fwd[k] = tape.add(msg_fwd[k], tf);
                    msg_bwd[k] = tape.add(msg_bwd[k], tb);
                }
            }

            let mut zn = Vec::with_capacity(d);
            for k in 0..d {
                let mf = tape.scale(msg_fwd[k], inv_m);
                let mb = tape.scale(msg_bwd[k], inv_m);
                let wu_u = tape.mul(p.vars[lay.w_u + k], u_bar);
                let s1 = tape.add(self_v[k], mf);
                let s2 = tape.add(s1, mb);
                let s3 = tape.add(s2, rho_v[k]);
                let s4 = tape.sub(s3, wu_u);
                let s5 = tape.add(s4, p.vars[lay.b_z + k]);
                let s6 = tape.add_const(s5, rng.next_normal() * 0.03);
                let act = tape.tanh(s6);
                let keep = tape.mul(one_m_lz, z_all[m][k]);
                let upd = tape.mul(lambda_z, act);
                zn.push(tape.add(keep, upd));
            }
            new_z_all.push(zn);
        }
        for m in 0..m_e {
            z_e[m] = new_z_all[m].clone();
        }
        for i in 0..m_h {
            z_h[i] = new_z_all[m_e + i].clone();
        }

        // --------------------------------------------------------------------
        // ETAPE D : Fatigue sur les arêtes u(t) et sculpture asymétrique de K, b
        // --------------------------------------------------------------------
        let mut act_all = Vec::with_capacity(m_tot);
        act_all.extend(act_e_avg.iter().copied());
        act_all.extend(act_h_avg.iter().copied());
        let mut sens_all = Vec::with_capacity(m_tot);
        sens_all.extend(sens_e.iter().copied());
        sens_all.extend(sens_h.iter().copied());

        for dst in 0..m_tot {
            let ks = tape.mul(kappa_sens, sens_all[dst]);
            let fail_dst = tape.add(rho_all[dst][1], ks);
            for src in 0..m_tot {
                let k_cur = k_all[dst][src];
                let ak = tape.abs(k_cur);
                let aka = tape.mul(ak, act_all[src]);
                let omega = tape.mul(aka, fail_dst);
                let u_keep = tape.mul(one_m_gu, u_edge[dst][src]);
                let u_add = tape.mul(gamma_u, omega);
                let u_new = tape.add(u_keep, u_add);
                u_edge[dst][src] = tape.clamp(u_new, 0.0, 2.0);
            }
        }

        let mut edge_in = vec![zero; lay.in_edge];
        for dst in 0..m_tot {
            for src in 0..m_tot {
                let k_cur = k_all[dst][src];
                let (head, corr_pos) = if dst < m_e && src < m_e {
                    (0usize, corr_ee[dst][src])
                } else if dst < m_e {
                    (1usize, corr_eh[dst][src - m_e])
                } else if src < m_e {
                    (2usize, corr_he[dst - m_e][src])
                } else {
                    (3usize, corr_hh[dst - m_e][src - m_e])
                };
                let corr_probe = tape.mul(sens_all[dst], act_all[src]);

                let mut idx = 0;
                for k in 0..d {
                    edge_in[idx] = new_z_all[dst][k];
                    idx += 1;
                }
                for k in 0..d {
                    edge_in[idx] = new_z_all[src][k];
                    idx += 1;
                }
                for k in 0..3 {
                    edge_in[idx] = rho_all[dst][k];
                    idx += 1;
                }
                for k in 0..3 {
                    edge_in[idx] = rho_all[src][k];
                    idx += 1;
                }
                edge_in[idx] = tape.scale(k_cur, 0.1);
                edge_in[idx + 1] = u_edge[dst][src];
                edge_in[idx + 2] = corr_pos;
                edge_in[idx + 3] = corr_probe;

                let psi_val = eval_psi_head_var(tape, p, &edge_in, head);
                let direct_f = tape.mul(kappa_abd, corr_pos);
                let drive = tape.add(psi_val, direct_f);
                let step_k = tape.mul(eta_k, drive);

                let decayed = tape.mul(one_m_dk, k_cur);
                let added = tape.add(decayed, step_k);
                let uk = tape.mul(u_edge[dst][src], k_cur);
                let rep = tape.mul(beta_u, uk);
                let k_new = tape.sub(added, rep);

                if dst < m_e && src < m_e {
                    k_ee[dst][src] = k_new;
                } else if dst < m_e {
                    k_eh[dst][src - m_e] = k_new;
                } else if src < m_e {
                    k_he[dst - m_e][src] = k_new;
                } else {
                    k_hh[dst - m_e][src - m_e] = k_new;
                }
            }
        }

        let mut bias_in = vec![zero; lay.in_bias];
        for m in 0..m_e {
            for k in 0..d {
                bias_in[k] = z_e[m][k];
            }
            for k in 0..3 {
                bias_in[d + k] = rho_e[m][k];
            }
            bias_in[d + 3] = tape.scale(b_e[m], 0.1);
            bias_in[d + 4] = corr_be[m];
            let d_b = eval_phi_head_var(tape, p, &bias_in, 0);
            let step_b = tape.mul(eta_b, d_b);
            b_e[m] = tape.add(b_e[m], step_b);
        }
        for i in 0..m_h {
            for k in 0..d {
                bias_in[k] = z_h[i][k];
            }
            for k in 0..3 {
                bias_in[d + k] = rho_h[i][k];
            }
            bias_in[d + 3] = tape.scale(b_h[i], 0.1);
            bias_in[d + 4] = corr_bh[i];
            let d_b = eval_phi_head_var(tape, p, &bias_in, 1);
            let step_b = tape.mul(eta_b, d_b);
            b_h[i] = tape.add(b_h[i], step_b);
        }

        project_budget_l1_var(
            tape,
            &mut k_ee,
            &mut k_eh,
            &mut b_e,
            &mut k_he,
            &mut k_hh,
            &mut b_h,
            cfg.w_max_l1,
        );
    }

    // ------------------------------------------------------------------------
    // FINALISATION : segmentation exacte O(L * M_span) + modulation différentiable par P(T)
    // ------------------------------------------------------------------------
    let p_end_f64: Vec<Vec<f64>> = p_end
        .iter()
        .map(|row| row.iter().map(|&v| tape.val(v)).collect())
        .collect();
    let pur_f64: Vec<f64> = span_purity.iter().map(|&v| tape.val(v)).collect();
    let unit_seq = segment_from_anchors(
        &seq.raw_rows,
        &seq.adj_valid,
        &p_end_f64,
        &unit_lens,
        &pur_f64,
        c_bytes,
        seq.byte_denom_bits,
    );

    let mut unit_gates = vec![one; m_e];
    for m in c_bytes..m_e {
        let occs = &unit_seq.unit_occ_ends[m];
        let g_m = if occs.is_empty() {
            span_purity[m]
        } else {
            let mut sum_a = zero;
            for &end_pos in occs {
                sum_a = tape.add(sum_a, p_end[m][end_pos]);
            }
            let mean_a = tape.scale(sum_a, 1.0 / occs.len() as f64);
            let raw = tape.mul(span_purity[m], mean_a);
            tape.clamp(raw, 0.0, 1.0)
        };
        unit_gates[m] = g_m;
        for j in 0..m_h {
            k_eh[m][j] = tape.mul(k_eh[m][j], g_m);
            k_he[j][m] = tape.mul(k_he[j][m], g_m);
        }
        for n in 0..m_e {
            k_ee[m][n] = tape.mul(k_ee[m][n], g_m);
            k_ee[n][m] = tape.mul(k_ee[n][m], g_m);
        }
    }

    project_budget_l1_var(
        tape,
        &mut k_ee,
        &mut k_eh,
        &mut b_e,
        &mut k_he,
        &mut k_hh,
        &mut b_h,
        cfg.w_max_l1,
    );

    SculptedCauseVar {
        c_bytes,
        m_span,
        m_e,
        m_h,
        p_start,
        p_end,
        unit_lens,
        span_purity,
        unit_gates,
        unit_seq,
        k_ee,
        k_eh,
        b_e,
        k_he,
        k_hh,
        b_h,
        z_e,
        z_h,
        rho_e,
        rho_h,
    }
}

// ============================================================================
// CHERCHEUR RAPIDE f64 (POUR `ask` ET BASELINES DETACHEES — ZERO MIP)
// ============================================================================
pub fn seek_fast(
    p: &Params,
    seq: &HardSoftSeq,
    m_span: usize,
    m_h: usize,
    t_steps: usize,
    rng: &mut Rng64,
) -> SculptedCauseF64 {
    let cfg = p.cfg;
    let lay: &ParamLayout = &p.layout;
    let d = cfg.d_z;
    let l = seq.rows.len();
    let c_bytes = seq.c;
    let m_e = c_bytes + m_span;
    let m_tot = m_e + m_h;

    let lambda_z = sigmoid_f64(p.data[lay.alpha_z_raw]);
    let gamma_u = sigmoid_f64(p.data[lay.gamma_u_raw]);
    let beta_u = softplus_f64(p.data[lay.beta_u_raw]);
    let delta_k = sigmoid_f64(p.data[lay.delta_k_raw]) * 0.25;
    let eta_k = softplus_f64(p.data[lay.eta_k_raw]);
    let eta_b = softplus_f64(p.data[lay.eta_b_raw]);
    let kappa_sens = softplus_f64(p.data[lay.kappa_sens_raw]);
    let kappa_abd = softplus_f64(p.data[lay.kappa_abd_raw]);
    let init_bi_scale = softplus_f64(p.data[lay.init_bi_scale_raw]);
    let k_hh_diag = softplus_f64(p.data[lay.k_hh_diag_raw]);
    let gamma_seed_sharp = softplus_f64(p.data[lay.gamma_seed_raw]) + 8.0;

    let mut p_end = vec![vec![0.0; l]; m_e];
    let mut p_start = vec![vec![0.0; l]; m_e];
    let mut unit_lens = vec![1usize; m_e];
    let mut span_purity = vec![1.0; m_e];

    for c in 0..c_bytes {
        for pos in 0..l {
            p_end[c][pos] = seq.rows[pos][c];
            p_start[c][pos] = seq.rows[pos][c];
        }
    }
    for s in 0..m_span {
        unit_lens[c_bytes + s] = 2;
        span_purity[c_bytes + s] = 0.0;
    }

    let mut z_e = vec![vec![0.0; d]; m_e];
    for c in 0..c_bytes {
        for k in 0..d {
            z_e[c][k] = p.data[lay.z_init_y + k] + slot_sym_noise(c + 1, k + 3) * 0.2;
        }
    }
    for s in 0..m_span {
        for k in 0..d {
            z_e[c_bytes + s][k] = p.data[lay.z_init_span + k] + slot_sym_noise(s + 17, k + 11) * 0.4;
        }
    }
    let mut z_h = vec![vec![0.0; d]; m_h];
    for i in 0..m_h {
        for k in 0..d {
            z_h[i][k] = p.data[lay.z_init_h + k] + rng.next_normal() * 0.25;
        }
    }

    let mut k_ee = vec![vec![0.0; m_e]; m_e];
    let mut k_eh = vec![vec![0.0; m_h]; m_e];
    let mut b_e = vec![0.0; m_e];
    let mut k_he = vec![vec![0.0; m_e]; m_h];
    let mut k_hh = vec![vec![0.0; m_h]; m_h];
    let mut b_h = vec![0.0; m_h];

    for prev in 0..c_bytes {
        let mut probs = vec![0.0; c_bytes];
        let mut sum = 0.0;
        for next in 0..c_bytes {
            probs[next] = seq.p_bi[prev][next].max(1e-4);
            sum += probs[next];
        }
        for v in &mut probs {
            *v /= sum;
        }
        let mean_log: f64 = probs.iter().map(|v| v.ln()).sum::<f64>() / c_bytes as f64;
        for next in 0..c_bytes {
            let l_val = (probs[next].ln() - mean_log).clamp(-8.0, 8.0);
            k_ee[next][prev] = init_bi_scale * l_val;
        }
    }
    for r in 0..m_e {
        for j in 0..m_h {
            k_eh[r][j] = rng.next_normal() * 0.40;
        }
    }
    for i in 0..m_h {
        for c in 0..m_e {
            k_he[i][c] = rng.next_normal() * 0.40;
        }
        for j in 0..m_h {
            let base_n = rng.next_normal() * 0.35;
            k_hh[i][j] = if i == j {
                k_hh_diag + base_n * 0.25
            } else {
                base_n
            };
        }
    }

    let mut u_edge = vec![vec![0.0; m_tot]; m_tot];
    let mut rho_e = vec![vec![0.0; 3]; m_e];
    let mut rho_h = vec![vec![0.0; 3]; m_h];
    let mut r_miss_pos = vec![0.5; l];

    struct SegStepF64 {
        x_in: Vec<f64>,
        h_cur: Vec<f64>,
        h_next: Vec<f64>,
        err_e: Vec<f64>,
    }

    for _step in 0..t_steps {
        // ETAPE A : P(t) multi-octets
        for slot in 0..m_span {
            let m = c_bytes + slot;
            let mut gate_in = Vec::with_capacity(d + 3);
            gate_in.extend_from_slice(&z_e[m]);
            gate_in.extend_from_slice(&rho_e[m]);
            let mut gates = [0.0; 5];
            for g in 0..5 {
                let row_off = lay.w_span_gate + g * (d + 3);
                let mut acc = p.data[lay.b_span_gate + g];
                for j in 0..(d + 3) {
                    acc += p.data[row_off + j] * gate_in[j];
                }
                gates[g] = sigmoid_f64(acc);
            }
            let (a0, a_eq, a_conj, a_miss, a_prune) =
                (gates[0], gates[1], gates[2], gates[3], gates[4]);

            let q_m = matvec_f64(&p.data, lay.w_prev_q, d, d, &z_e[m]);
            let inv_sqrt_d = 1.0 / (d as f64).sqrt();
            let mut prev_logits = vec![0.0; m];
            for n in 0..m {
                let k_n = matvec_f64(&p.data, lay.w_prev_k, d, d, &z_e[n]);
                let mut dot = 0.0;
                for k in 0..d {
                    dot += q_m[k] * k_n[k];
                }
                prev_logits[n] = dot * inv_sqrt_d + k_ee[m][n];
            }
            let mut prev_attn = vec![0.0; m];
            softmax_f64(&prev_logits, &mut prev_attn);

            let mut best_prev = 0usize;
            let mut best_att = f64::NEG_INFINITY;
            for n in 0..m {
                if prev_attn[n] > best_att {
                    best_att = prev_attn[n];
                    best_prev = n;
                }
            }
            unit_lens[m] = (unit_lens[best_prev] + 1).clamp(2, cfg.max_span_len);

            let mut p_prev_end = vec![0.0; l];
            for pos in 0..l {
                let mut acc = 0.0;
                for n in 0..m {
                    acc += prev_attn[n] * p_end[n][pos];
                }
                p_prev_end[pos] = acc;
            }
            let shifted_prev = seq.apply_adj(&p_prev_end);

            let (_, mass_gate_cur, r_cont_m) =
                compute_span_purity_and_cont_f64(seq, &p_end[m], unit_lens[m]);
            let one_m_mg = 1.0 - mass_gate_cur;

            let mut seed_logits = vec![0.0; l];
            for pos in 0..l {
                let r_nxt = if pos + 1 < l && seq.adj_valid[pos] {
                    r_miss_pos[pos + 1]
                } else {
                    0.0
                };
                let r_avg = 0.5 * (r_miss_pos[pos] + r_nxt);
                seed_logits[pos] = gamma_seed_sharp * (r_avg + slot_sym_noise(pos, slot));
            }
            let mut seed_soft = vec![0.0; l];
            softmax_f64(&seed_logits, &mut seed_soft);
            let max_s = seed_soft.iter().copied().fold(1e-12f64, f64::max);
            let mut seed_dist = vec![0.0; l];
            for pos in 0..l {
                seed_dist[pos] = (seed_soft[pos] / max_s) * one_m_mg;
            }

            let mut base_v = vec![0.0; l];
            let mut base_sum = 1e-6;
            for pos in 0..l {
                let bv = p_end[m][pos] + a_miss * seed_dist[pos];
                base_v[pos] = bv;
                base_sum += bv;
            }
            let eq_raw = seq.apply_eq(&base_v);
            let mut e_eq = vec![0.0; l];
            for pos in 0..l {
                e_eq[pos] = (eq_raw[pos] / base_sum).clamp(0.0, 1.0);
            }

            let mut new_p_end = vec![0.0; l];
            for pos in 0..l {
                let v = a0 * p_end[m][pos]
                    + a_eq * e_eq[pos]
                    + a_conj * (shifted_prev[pos] * e_eq[pos])
                    + a_miss * seed_dist[pos]
                    - a_prune * (r_cont_m[pos] * p_end[m][pos]);
                new_p_end[pos] = v.clamp(0.0, 1.0);
            }
            p_end[m] = new_p_end;
            p_start[m] = derive_p_start_f64(&p_end[m], unit_lens[m], &seq.adj_valid);
            let (pur_m, _, _) = compute_span_purity_and_cont_f64(seq, &p_end[m], unit_lens[m]);
            span_purity[m] = pur_m;
        }

        // ETAPE B : Déroulement causal continu + sondage + vague abductive adjointe
        let mut h_cur = vec![0.5; m_h];

        let mut miss_e = vec![0.0; m_e];
        let mut cont_e = vec![0.0; m_e];
        let mut sens_e = vec![0.0; m_e];
        let mut sens_h = vec![0.0; m_h];
        let mut act_e_avg = vec![0.0; m_e];
        let mut act_h_avg = vec![0.0; m_h];

        let mut corr_ee = vec![vec![0.0; m_e]; m_e];
        let mut corr_eh = vec![vec![0.0; m_h]; m_e];
        let mut corr_he = vec![vec![0.0; m_e]; m_h];
        let mut corr_hh = vec![vec![0.0; m_h]; m_h];
        let mut corr_be = vec![0.0; m_e];
        let mut corr_bh = vec![0.0; m_h];

        let mut next_r_miss_pos = vec![0.0; l];
        let mut valid_count = 0usize;
        let eta_probe_h: Vec<f64> = (0..m_h).map(|_| rng.next_normal() * SIGMA_PROBE).collect();

        let mut logits_e = vec![0.0; m_e];
        let mut logits_e_p = vec![0.0; m_e];
        let mut p_hat = vec![0.0; m_e];
        let mut p_hat_p = vec![0.0; m_e];
        let mut seg_buf: Vec<SegStepF64> = Vec::new();

        let flush_wave_f64 = |buf: &mut Vec<SegStepF64>,
                              k_eh: &[Vec<f64>],
                              k_hh: &[Vec<f64>],
                              corr_he: &mut [Vec<f64>],
                              corr_hh: &mut [Vec<f64>],
                              corr_bh: &mut [f64]| {
            if buf.is_empty() {
                return;
            }
            let mut lambda_h = vec![0.0; m_h];
            for st in buf.iter().rev() {
                let mut delta_a_h = vec![0.0; m_h];
                for i in 0..m_h {
                    let dah = lambda_h[i] * st.h_next[i] * (1.0 - st.h_next[i]);
                    delta_a_h[i] = dah;
                    corr_bh[i] += dah;
                    for src in 0..m_e {
                        corr_he[i][src] += dah * st.x_in[src];
                    }
                    for j in 0..m_h {
                        corr_hh[i][j] += dah * st.h_cur[j];
                    }
                }
                let mut next_lambda = vec![0.0; m_h];
                for i in 0..m_h {
                    let mut back_e = 0.0;
                    for dst in 0..m_e {
                        back_e += k_eh[dst][i] * st.err_e[dst];
                    }
                    let mut back_h = 0.0;
                    for j in 0..m_h {
                        back_h += k_hh[j][i] * delta_a_h[j];
                    }
                    next_lambda[i] = back_e + back_h;
                }
                lambda_h = next_lambda;
            }
            buf.clear();
        };

        for pos in 0..l.saturating_sub(1) {
            if !seq.adj_valid[pos] {
                flush_wave_f64(
                    &mut seg_buf,
                    &k_eh,
                    &k_hh,
                    &mut corr_he,
                    &mut corr_hh,
                    &mut corr_bh,
                );
                h_cur.fill(0.5);
                continue;
            }
            valid_count += 1;

            let mut x_in = vec![0.0; m_e];
            let mut x_tgt = vec![0.0; m_e];
            let mut sum_in = 1e-8;
            let mut sum_tgt = 1e-8;
            for m in 0..m_e {
                let xi = if m < c_bytes {
                    p_end[m][pos]
                } else {
                    p_end[m][pos] * span_purity[m]
                };
                let xt = if m < c_bytes {
                    p_start[m][pos + 1]
                } else {
                    p_start[m][pos + 1] * span_purity[m]
                };
                x_in[m] = xi;
                x_tgt[m] = xt;
                sum_in += xi;
                sum_tgt += xt;
            }
            for m in 0..m_e {
                x_in[m] /= sum_in;
                x_tgt[m] /= sum_tgt;
                act_e_avg[m] += x_in[m];
            }
            for i in 0..m_h {
                act_h_avg[i] += h_cur[i];
            }

            for dst in 0..m_e {
                let mut acc = b_e[dst];
                for src in 0..m_e {
                    acc += k_ee[dst][src] * x_in[src];
                }
                let mut acc_p = acc;
                for j in 0..m_h {
                    acc += k_eh[dst][j] * h_cur[j];
                    let hp = (h_cur[j] + eta_probe_h[j]).clamp(0.0, 1.0);
                    acc_p += k_eh[dst][j] * hp;
                }
                logits_e[dst] = acc;
                logits_e_p[dst] = acc_p;
            }
            softmax_f64(&logits_e, &mut p_hat);
            softmax_f64(&logits_e_p, &mut p_hat_p);

            let mut err_e = vec![0.0; m_e];
            let mut pos_err = 0.0;
            for dst in 0..m_e {
                let diff = x_tgt[dst] - p_hat[dst];
                err_e[dst] = diff;
                let miss_d = diff.max(0.0);
                let cont_d = (-diff).max(0.0);
                miss_e[dst] += miss_d;
                cont_e[dst] += cont_d;
                sens_e[dst] += (p_hat_p[dst] - p_hat[dst]).abs();
                corr_be[dst] += diff;
                if dst < c_bytes {
                    pos_err += miss_d;
                }
                for src in 0..m_e {
                    corr_ee[dst][src] += diff * x_in[src];
                }
                for j in 0..m_h {
                    corr_eh[dst][j] += diff * h_cur[j];
                }
            }
            next_r_miss_pos[pos + 1] = pos_err;

            let mut h_next = vec![0.0; m_h];
            for i in 0..m_h {
                let mut acc = b_h[i];
                for src in 0..m_e {
                    acc += k_he[i][src] * x_in[src];
                }
                let mut acc_p = acc;
                for j in 0..m_h {
                    acc += k_hh[i][j] * h_cur[j];
                    let hp = (h_cur[j] + eta_probe_h[j]).clamp(0.0, 1.0);
                    acc_p += k_hh[i][j] * hp;
                }
                let hn = sigmoid_f64(acc);
                let hnp = sigmoid_f64(acc_p);
                sens_h[i] += (hnp - hn).abs();
                h_next[i] = hn;
            }

            seg_buf.push(SegStepF64 {
                x_in,
                h_cur: h_cur.clone(),
                h_next: h_next.clone(),
                err_e,
            });
            h_cur = h_next;
        }
        flush_wave_f64(
            &mut seg_buf,
            &k_eh,
            &k_hh,
            &mut corr_he,
            &mut corr_hh,
            &mut corr_bh,
        );

        r_miss_pos = next_r_miss_pos;
        let inv_n = 1.0 / valid_count.max(1) as f64;
        for m in 0..m_e {
            miss_e[m] *= inv_n;
            cont_e[m] *= inv_n;
            sens_e[m] *= inv_n;
            act_e_avg[m] *= inv_n;
            corr_be[m] *= inv_n;
            for src in 0..m_e {
                corr_ee[m][src] *= inv_n;
            }
            for j in 0..m_h {
                corr_eh[m][j] *= inv_n;
            }
        }
        for i in 0..m_h {
            sens_h[i] *= inv_n;
            act_h_avg[i] *= inv_n;
            corr_bh[i] *= inv_n;
            for src in 0..m_e {
                corr_he[i][src] *= inv_n;
            }
            for j in 0..m_h {
                corr_hh[i][j] *= inv_n;
            }
        }

        let mut fork_e = vec![0.0; m_e];
        for dst in 0..m_e {
            let mut suffs = Vec::with_capacity(m_tot);
            for src in 0..m_e {
                if src != dst {
                    suffs.push(sigmoid_f64(k_ee[dst][src] * act_e_avg[src] + b_e[dst]));
                }
            }
            for j in 0..m_h {
                suffs.push(sigmoid_f64(k_eh[dst][j] * act_h_avg[j] + b_e[dst]));
            }
            let mut best_f = 0.0f64;
            for a in 0..suffs.len() {
                for b in (a + 1)..suffs.len() {
                    best_f = best_f.max(suffs[a].min(suffs[b]));
                }
            }
            fork_e[dst] = best_f;
        }
        let mut fork_h = vec![0.0; m_h];
        for i in 0..m_h {
            let mut suffs = Vec::with_capacity(m_tot);
            for src in 0..m_e {
                suffs.push(sigmoid_f64(k_he[i][src] * act_e_avg[src] + b_h[i]));
            }
            for j in 0..m_h {
                if j != i {
                    suffs.push(sigmoid_f64(k_hh[i][j] * act_h_avg[j] + b_h[i]));
                }
            }
            let mut best_f = 0.0f64;
            for a in 0..suffs.len() {
                for b in (a + 1)..suffs.len() {
                    best_f = best_f.max(suffs[a].min(suffs[b]));
                }
            }
            fork_h[i] = best_f;
        }

        for m in 0..m_e {
            rho_e[m] = vec![miss_e[m], cont_e[m], fork_e[m]];
        }
        for i in 0..m_h {
            let mut w_sum = 1e-6;
            let mut r0 = 0.0;
            let mut r1 = 0.0;
            for dst in 0..m_e {
                let aw = k_eh[dst][i].abs();
                w_sum += aw;
                r0 += aw * miss_e[dst];
                r1 += aw * cont_e[dst];
            }
            rho_h[i] = vec![r0 / w_sum, r1 / w_sum, fork_h[i]];
        }

        // ETAPE C : Passage de messages asymétrique
        let mut z_all = Vec::with_capacity(m_tot);
        z_all.extend(z_e.iter().cloned());
        z_all.extend(z_h.iter().cloned());
        let mut rho_all = Vec::with_capacity(m_tot);
        rho_all.extend(rho_e.iter().cloned());
        rho_all.extend(rho_h.iter().cloned());

        let k_all: Vec<Vec<f64>> = (0..m_tot)
            .map(|dst| {
                (0..m_tot)
                    .map(|src| {
                        if dst < m_e && src < m_e {
                            k_ee[dst][src]
                        } else if dst < m_e {
                            k_eh[dst][src - m_e]
                        } else if src < m_e {
                            k_he[dst - m_e][src]
                        } else {
                            k_hh[dst - m_e][src - m_e]
                        }
                    })
                    .collect()
            })
            .collect();

        let mut wf_z = Vec::with_capacity(m_tot);
        let mut wb_z = Vec::with_capacity(m_tot);
        for n in 0..m_tot {
            wf_z.push(matvec_f64(&p.data, lay.w_fwd, d, d, &z_all[n]));
            wb_z.push(matvec_f64(&p.data, lay.w_bwd, d, d, &z_all[n]));
        }

        let inv_m = 1.0 / m_tot as f64;
        let mut new_z_all = vec![vec![0.0; d]; m_tot];
        for m in 0..m_tot {
            let self_v = matvec_f64(&p.data, lay.w_self, d, d, &z_all[m]);
            let rho_v = matvec_f64(&p.data, lay.w_rho, d, 3, &rho_all[m]);
            let u_bar: f64 = u_edge[m].iter().sum::<f64>() * inv_m;

            let mut msg_fwd = vec![0.0; d];
            let mut msg_bwd = vec![0.0; d];
            for n in 0..m_tot {
                let k_mn = k_all[m][n].tanh();
                let k_nm = k_all[n][m].tanh();
                for k in 0..d {
                    msg_fwd[k] += k_mn * wf_z[n][k];
                    msg_bwd[k] += k_nm * wb_z[n][k];
                }
            }

            for k in 0..d {
                let v = self_v[k]
                    + msg_fwd[k] * inv_m
                    + msg_bwd[k] * inv_m
                    + rho_v[k]
                    - p.data[lay.w_u + k] * u_bar
                    + p.data[lay.b_z + k]
                    + rng.next_normal() * 0.03;
                new_z_all[m][k] = (1.0 - lambda_z) * z_all[m][k] + lambda_z * v.tanh();
            }
        }
        for m in 0..m_e {
            z_e[m] = new_z_all[m].clone();
        }
        for i in 0..m_h {
            z_h[i] = new_z_all[m_e + i].clone();
        }

        // ETAPE D : Fatigue et sculpture de K, b
        let mut act_all = Vec::with_capacity(m_tot);
        act_all.extend_from_slice(&act_e_avg);
        act_all.extend_from_slice(&act_h_avg);
        let mut sens_all = Vec::with_capacity(m_tot);
        sens_all.extend_from_slice(&sens_e);
        sens_all.extend_from_slice(&sens_h);

        for dst in 0..m_tot {
            let fail_dst = rho_all[dst][1] + kappa_sens * sens_all[dst];
            for src in 0..m_tot {
                let k_cur = k_all[dst][src];
                let omega = k_cur.abs() * act_all[src] * fail_dst;
                u_edge[dst][src] =
                    ((1.0 - gamma_u) * u_edge[dst][src] + gamma_u * omega).clamp(0.0, 2.0);
            }
        }

        let mut edge_in = vec![0.0; lay.in_edge];
        for dst in 0..m_tot {
            for src in 0..m_tot {
                let k_cur = k_all[dst][src];
                let (head, corr_pos) = if dst < m_e && src < m_e {
                    (0usize, corr_ee[dst][src])
                } else if dst < m_e {
                    (1usize, corr_eh[dst][src - m_e])
                } else if src < m_e {
                    (2usize, corr_he[dst - m_e][src])
                } else {
                    (3usize, corr_hh[dst - m_e][src - m_e])
                };
                let corr_probe = sens_all[dst] * act_all[src];

                let mut idx = 0;
                for k in 0..d {
                    edge_in[idx] = new_z_all[dst][k];
                    idx += 1;
                }
                for k in 0..d {
                    edge_in[idx] = new_z_all[src][k];
                    idx += 1;
                }
                for k in 0..3 {
                    edge_in[idx] = rho_all[dst][k];
                    idx += 1;
                }
                for k in 0..3 {
                    edge_in[idx] = rho_all[src][k];
                    idx += 1;
                }
                edge_in[idx] = k_cur * 0.1;
                edge_in[idx + 1] = u_edge[dst][src];
                edge_in[idx + 2] = corr_pos;
                edge_in[idx + 3] = corr_probe;

                let psi_val = eval_psi_head_f64(p, &edge_in, head);
                let k_new = (1.0 - delta_k) * k_cur
                    + eta_k * (psi_val + kappa_abd * corr_pos)
                    - beta_u * u_edge[dst][src] * k_cur;

                if dst < m_e && src < m_e {
                    k_ee[dst][src] = k_new;
                } else if dst < m_e {
                    k_eh[dst][src - m_e] = k_new;
                } else if src < m_e {
                    k_he[dst - m_e][src] = k_new;
                } else {
                    k_hh[dst - m_e][src - m_e] = k_new;
                }
            }
        }

        let mut bias_in = vec![0.0; lay.in_bias];
        for m in 0..m_e {
            for k in 0..d {
                bias_in[k] = z_e[m][k];
            }
            for k in 0..3 {
                bias_in[d + k] = rho_e[m][k];
            }
            bias_in[d + 3] = b_e[m] * 0.1;
            bias_in[d + 4] = corr_be[m];
            b_e[m] += eta_b * eval_phi_head_f64(p, &bias_in, 0);
        }
        for i in 0..m_h {
            for k in 0..d {
                bias_in[k] = z_h[i][k];
            }
            for k in 0..3 {
                bias_in[d + k] = rho_h[i][k];
            }
            bias_in[d + 3] = b_h[i] * 0.1;
            bias_in[d + 4] = corr_bh[i];
            b_h[i] += eta_b * eval_phi_head_f64(p, &bias_in, 1);
        }

        project_budget_l1_f64(
            &mut k_ee,
            &mut k_eh,
            &mut b_e,
            &mut k_he,
            &mut k_hh,
            &mut b_h,
            cfg.w_max_l1,
        );
    }

    let unit_seq = segment_from_anchors(
        &seq.rows,
        &seq.adj_valid,
        &p_end,
        &unit_lens,
        &span_purity,
        c_bytes,
        seq.byte_denom_bits,
    );

    let mut unit_gates = vec![1.0; m_e];
    for m in c_bytes..m_e {
        let occs = &unit_seq.unit_occ_ends[m];
        let g_m = if occs.is_empty() {
            span_purity[m]
        } else {
            let mean_a: f64 = occs.iter().map(|&e| p_end[m][e]).sum::<f64>() / occs.len() as f64;
            (span_purity[m] * mean_a).clamp(0.0, 1.0)
        };
        unit_gates[m] = g_m;
        for j in 0..m_h {
            k_eh[m][j] *= g_m;
            k_he[j][m] *= g_m;
        }
        for n in 0..m_e {
            k_ee[m][n] *= g_m;
            k_ee[n][m] *= g_m;
        }
    }

    project_budget_l1_f64(
        &mut k_ee,
        &mut k_eh,
        &mut b_e,
        &mut k_he,
        &mut k_hh,
        &mut b_h,
        cfg.w_max_l1,
    );

    SculptedCauseF64 {
        c_bytes,
        m_span,
        m_e,
        m_h,
        p_start,
        p_end,
        unit_lens,
        span_purity,
        unit_gates,
        unit_seq,
        k_ee,
        k_eh,
        b_e,
        k_he,
        k_hh,
        b_h,
        z_e,
        z_h,
        rho_e,
        rho_h,
    }
}
