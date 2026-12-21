use crate::ALPHABET_SIZE;
use crate::config::{InfHparams, RamLayout};
use crate::mod_g::g_fwd;
use crate::mod_h::h_fwd;
use crate::mod_lambda::{
    ProbeOut, build_critic_input, candidate_score, causal_probe, critic_fwd, l2_diff,
    select_best_hypothesis,
};
use crate::mod_out::out_fwd;
use crate::mod_pi::pi_fwd;
use crate::mod_r::r_fwd;
use crate::mod_reabd::{Snapshot, build_delta_diag, lesson_fwd};
use crate::mod_rec::{PhaseCCache, rec_stream_eval, step_fwd};
use crate::params::Theta;
use crate::rng::Rng;
use crate::wpass::{MObs, MRel};

/// Rapport d'évaluation isolée (Eval ne touche JAMAIS M_obs, garanti par le système de types).
#[derive(Clone, Debug)]
pub struct EvalReport {
    pub nll_sum: f64,
    pub mean_nll: f64,
    pub err01_sum: f64,
    pub mean_err01: f64,
    pub last_p_hat: [f64; ALPHABET_SIZE],
    pub last_e_base: f64,
    pub last_p_x: f64,
    pub last_p_inf: f64,
    pub n_steps: usize,
    pub s_final: Vec<f64>,
}

/// Evaluation streaming strictement isolée (§1.4, §4.0(5), C4).
/// Impossible statiquement de lui passer &MObs.
pub fn eval_isolated(
    theta: &Theta,
    m_rel: &MRel,
    c_mat: &[f64],
    bytes: &[u8],
    eps: f64,
) -> EvalReport {
    let out = rec_stream_eval(
        theta,
        &m_rel.s_mat,
        &m_rel.f_mats,
        &m_rel.b_mat,
        c_mat,
        m_rel.rho,
        m_rel.ell_c,
        bytes,
        eps,
    );
    let denom = if out.n_steps > 0 { out.n_steps as f64 } else { 1.0 };
    EvalReport {
        nll_sum: out.nll_sum,
        mean_nll: out.nll_sum / denom,
        err01_sum: out.err01_sum,
        mean_err01: out.err01_sum / denom,
        last_p_hat: out.last_p_hat,
        last_e_base: out.last_e_base,
        last_p_x: out.last_p_x,
        last_p_inf: out.last_p_inf,
        n_steps: out.n_steps,
        s_final: out.s_final,
    }
}

/// Résultat d'une invocation de AbdLoop (§3.0(1)–(10)).
#[derive(Clone, Debug)]
pub struct AbdResult {
    pub m_rel: MRel,
    pub c_mat: Vec<f64>,
    pub r_abs: Vec<f64>,
    pub v_val: f64,
    pub sigma: f64,
    pub admissible: bool,
    pub eval: EvalReport,
    pub selected_k: usize,
    pub g_r: usize,
    pub g_c: usize,
    pub saturated: bool,
}

/// Boucle abductive complète : Phases A (H), B (G), C/D (Pi -> Out -> Eval -> R -> V, 1 seul registre best), E (argmin sigma_k).
pub fn abd_loop(
    theta: &Theta,
    inf: &InfHparams,
    ram: &RamLayout,
    b_ram: u64,
    m_obs: &MObs,
    m_rel_cur: &MRel,
    r_prev: &[f64],
    les: &[f64],
    e_prev: f64,
    tau_g: f64,
    tau_s: f64,
    mut rng_opt: Option<&mut Rng>,
) -> AbdResult {
    let arch = &theta.arch;
    let bytes = m_obs.observed_bytes();
    let nu_brk = m_obs.break_flags();
    let beta_obs = m_obs.bytes_used(ram);
    let beta_work = ram.beta_work_res(arch);
    let beta_snap = ram.beta_snap(arch, m_rel_cur.rho, m_rel_cur.ell_c);

    // Phase A : H_Theta
    let h_out = h_fwd(theta, &bytes, &nu_brk, les, inf.eps).0;

    // Moyenne invariante des hypothèses pour Phase B (G_Theta)
    let mut h_bar = vec![0.0; arch.d_h];
    let inv_kh = 1.0 / (arch.k_h as f64);
    for k in 0..arch.k_h {
        for j in 0..arch.d_h {
            h_bar[j] += h_out.h_mat[k * arch.d_h + j] * inv_kh;
        }
    }

    // Phase B : G_Theta avec garde RAM stricte et repli séquentiel (§3.0(3))
    let base_r = if m_rel_cur.rho > 0 {
        m_rel_cur.rho
    } else {
        m_obs.observed_slots().max(1)
    };
    let beta_rest = beta_snap.saturating_add(beta_work);
    let (g_out, _) = g_fwd(
        theta,
        &h_bar,
        m_obs.r(),
        m_obs.c(),
        base_r,
        m_rel_cur.ell_c,
        ram,
        b_ram,
        beta_rest,
    );
    let mut r_cap = base_r.saturating_add(g_out.g_r).max(1);
    let max_c_est = bytes.len().min(crate::ALPHABET_SIZE);
    // Vérifie que r_cap tient avec best + snap + work + obs ; sinon réduit r_cap >= 0.
    while r_cap > 0
        && beta_obs
            .saturating_add(ram.beta_best(arch, r_cap, max_c_est, crate::ALPHABET_SIZE))
            .saturating_add(beta_rest)
            > b_ram
    {
        r_cap -= 1;
    }

    // Phases C/D : un seul registre `best` conservé en RAM (§3.0(6))
    let mut best: Option<AbdResult> = None;
    let mut scores = Vec::with_capacity(arch.k_h);
    let mut any_saturated = g_out.saturated_r || g_out.saturated_c;

    let mut held_eval_fallback = EvalReport {
        nll_sum: -inf.eps.ln() * (bytes.len().max(1) as f64),
        mean_nll: -inf.eps.ln(),
        err01_sum: bytes.len() as f64,
        mean_err01: 1.0,
        last_p_hat: [0.0; ALPHABET_SIZE],
        last_e_base: 0.0,
        last_p_x: 0.0,
        last_p_inf: 0.0,
        n_steps: bytes.len(),
        s_final: Vec::new(),
    };
    let _ = &mut held_eval_fallback;

    for k in 0..arch.k_h {
        let hk = &h_out.h_mat[k * arch.d_h..(k + 1) * arch.d_h];
        let r_g = rng_opt.as_deref_mut();
        let (pi_out, _) = pi_fwd(theta, hk, &h_out.z_enc, &bytes, r_cap, tau_s, tau_g, inf.eps, r_g);
        let out_res = out_fwd(arch.k_f, arch.d, &pi_out);

        let b_best = ram.beta_best(arch, out_res.m_rel.rho, out_res.m_rel.ell_c, ALPHABET_SIZE);
        if beta_obs.saturating_add(b_best).saturating_add(beta_rest) > b_ram {
            any_saturated = true;
            scores.push(f64::INFINITY);
            continue;
        }

        // Eval strictement isolé (zéro accès M_obs)
        let eval_k = eval_isolated(theta, &out_res.m_rel, &out_res.c_mat, &bytes, inf.eps);
        let (r_k, _) = r_fwd(theta, &out_res.m_rel, &bytes, inf.eps);
        let delta_r_k = l2_diff(&r_k, r_prev);

        let s_norm = (out_res.m_rel.rho as f64) / (out_res.m_rel.rho as f64 + 1.0);
        let e_cur_norm = eval_k.mean_nll / (1.0 + eval_k.mean_nll);
        let err_norm = e_prev / (1.0 + e_prev);
        let mem_norm = (beta_obs.saturating_add(b_best) as f64) / (b_ram.max(1) as f64);
        let z_v = build_critic_input(s_norm, e_cur_norm, err_norm, mem_norm, &r_k, r_prev);
        let (v_k, _) = critic_fwd(theta, &z_v);

        let admissible = eval_k.last_p_x >= inf.mu_0;
        let sigma_k = candidate_score(eval_k.mean_nll, v_k, delta_r_k, admissible, inf);
        scores.push(sigma_k);

        let take = match &best {
            None => true,
            Some(prev) => sigma_k < prev.sigma,
        };
        if take {
            best = Some(AbdResult {
                m_rel: out_res.m_rel,
                c_mat: out_res.c_mat,
                r_abs: r_k,
                v_val: v_k,
                sigma: sigma_k,
                admissible,
                eval: eval_k,
                selected_k: k,
                g_r: g_out.g_r,
                g_c: g_out.g_c,
                saturated: any_saturated,
            });
        }
    }

    let _ = select_best_hypothesis(&scores);
    match best {
        Some(mut res) => {
            res.saturated = any_saturated;
            res
        }
        None => {
            // Repli sûr si budget RAM totalement saturé
            let empty_rel = MRel::empty(arch.k_f, arch.d);
            let eval_k = eval_isolated(theta, &empty_rel, &[], &bytes, inf.eps);
            let (r_k, _) = r_fwd(theta, &empty_rel, &bytes, inf.eps);
            AbdResult {
                m_rel: empty_rel,
                c_mat: Vec::new(),
                r_abs: r_k,
                v_val: 0.0,
                sigma: inf.m_big,
                admissible: false,
                eval: eval_k,
                selected_k: 0,
                g_r: 0,
                g_c: 0,
                saturated: true,
            }
        }
    }
}

/// État persistant entre les pas t-1 et t de l'opérateur T_Theta^{inf}.
#[derive(Clone, Debug)]
pub struct InfState {
    pub m_obs: MObs,
    pub m_rel: MRel,
    pub c_mat: Vec<f64>,
    pub r_abs: Vec<f64>,
    pub snapshot: Option<Snapshot>,
    pub phase_c: Option<PhaseCCache>,
    pub e_prev: f64,
    pub step_t: usize,
    pub n_abd_calls: usize,
    pub n_rollbacks: usize,
    pub n_sat_events: usize,
}

impl InfState {
    pub fn new(theta: &Theta, ram: &RamLayout) -> Self {
        let arch = &theta.arch;
        Self {
            m_obs: MObs::empty(ram),
            m_rel: MRel::empty(arch.k_f, arch.d),
            c_mat: Vec::new(),
            r_abs: vec![0.0; arch.d_r_abs],
            snapshot: None,
            phase_c: None,
            e_prev: 0.0,
            step_t: 0,
            n_abd_calls: 0,
            n_rollbacks: 0,
            n_sat_events: 0,
        }
    }

    pub fn ram_used(&self, theta: &Theta, ram: &RamLayout) -> u64 {
        let snap_b = match &self.snapshot {
            Some(sn) => ram.beta_snap(&theta.arch, sn.m_rel.rho, sn.m_rel.ell_c),
            None => 0,
        };
        self.m_obs
            .bytes_used(ram)
            .saturating_add(self.m_rel.bytes_used(&theta.arch, ram))
            .saturating_add(snap_b)
            .saturating_add(ram.beta_work_res(&theta.arch))
    }
}

#[derive(Clone, Debug)]
pub struct StepInfResult {
    pub p_hat: [f64; ALPHABET_SIZE],
    pub p_x: f64,
    pub p_inf: f64,
    pub e_base: f64,
    pub nll: f64,
    pub v_val: f64,
    pub probe: ProbeOut,
    pub did_abd: bool,
    pub did_rollback: bool,
    pub selected_k: Option<usize>,
    pub g_r: usize,
    pub g_c: usize,
    pub ram_used: u64,
    pub ram_exhausted: bool,
}

/// Opérateur d'inférence en ligne T_Theta^{inf} (un seul octet entrant x_t).
/// Inclut le cache incrémental Phase C (C3), Rollback profondeur 1 + court-circuit M5.
pub fn t_inf_step(
    theta: &Theta,
    inf: &InfHparams,
    ram: &RamLayout,
    b_ram: u64,
    state: &mut InfState,
    x_t: u8,
    nu_brk: bool,
    mut rng_opt: Option<&mut Rng>,
) -> StepInfResult {
    let arch = &theta.arch;
    let r_prev = state.r_abs.clone();

    // 1. Snapshot profondeur 1 avant mutation de (M_rel, C, PhaseCCache)
    if state.step_t > 0
        && let Some(pc) = &state.phase_c
    {
        let needed = state
            .m_obs
            .bytes_used(ram)
            .saturating_add(state.m_rel.bytes_used(arch, ram))
            .saturating_add(ram.beta_snap(arch, state.m_rel.rho, state.m_rel.ell_c))
            .saturating_add(ram.beta_work_res(arch));
        if needed <= b_ram {
            state.snapshot = Some(Snapshot {
                m_rel: state.m_rel.clone(),
                c_mat: state.c_mat.clone(),
                r_abs: state.r_abs.clone(),
                phase_c: pc.clone(),
                step_t: state.step_t,
                e_prev: state.e_prev,
            });
        }
    }

    // 2. Observation passive W_pass avec garde RAM stricte
    let beta_other = state
        .m_rel
        .bytes_used(arch, ram)
        .saturating_add(match &state.snapshot {
            Some(sn) => ram.beta_snap(arch, sn.m_rel.rho, sn.m_rel.ell_c),
            None => 0,
        })
        .saturating_add(ram.beta_work_res(arch));
    if state.m_obs.observe(x_t, nu_brk, ram, b_ram, beta_other).is_err() {
        state.n_sat_events += 1;
        let zero_probe = causal_probe(0.0, &state.r_abs, &r_prev, 0.0, inf);
        return StepInfResult {
            p_hat: [0.0; ALPHABET_SIZE],
            p_x: 0.0,
            p_inf: 0.0,
            e_base: 0.0,
            nll: -inf.eps.ln(),
            v_val: 0.0,
            probe: zero_probe,
            did_abd: false,
            did_rollback: false,
            selected_k: None,
            g_r: 0,
            g_c: 0,
            ram_used: state.ram_used(theta, ram),
            ram_exhausted: true,
        };
    }

    // 3. Prédiction incrémentale Phase C : O(rho * d + ell_C) par octet
    let (mut p_hat, mut p_x, mut p_inf, mut e_base, mut nll) =
        ([0.0f64; ALPHABET_SIZE], 0.0, 0.0, 0.0, -inf.eps.ln());

    if state.m_rel.rho > 0 && state.m_rel.ell_c > 0 {
        let can_inc = match &state.phase_c {
            Some(pc) => {
                pc.n_steps == state.step_t
                    && pc.rho == state.m_rel.rho
                    && pc.ell_c == state.m_rel.ell_c
            }
            None => false,
        };
        if can_inc {
            let pc = state.phase_c.as_mut().unwrap();
            let (out, _) = step_fwd(
                theta,
                &pc.s_state,
                &state.m_rel.f_mats,
                &state.m_rel.b_mat,
                &state.c_mat,
                state.m_rel.rho,
                state.m_rel.ell_c,
                x_t,
                inf.eps,
            );
            pc.s_state = out.s_next;
            pc.e_sum += out.nll;
            pc.n_steps += 1;
            p_hat = out.p_hat;
            p_x = out.p_x;
            p_inf = out.p_inf;
            e_base = out.e_base;
            nll = out.nll;
        } else {
            let bytes = state.m_obs.observed_bytes();
            let ev = eval_isolated(theta, &state.m_rel, &state.c_mat, &bytes, inf.eps);
            p_hat = ev.last_p_hat;
            p_x = ev.last_p_x;
            p_inf = ev.last_p_inf;
            e_base = ev.last_e_base;
            nll = ev.mean_nll;
            state.phase_c = Some(PhaseCCache {
                s_state: ev.s_final,
                e_sum: ev.nll_sum,
                n_steps: ev.n_steps,
                rho: state.m_rel.rho,
                ell_c: state.m_rel.ell_c,
            });
        }
    }

    // 4. Représentation R_Theta + sonde causale + critique V_Theta
    let bytes = state.m_obs.observed_bytes();
    let (r_cur, _) = r_fwd(theta, &state.m_rel, &bytes, inf.eps);
    let s_norm = (state.m_rel.rho as f64) / (state.m_rel.rho as f64 + 1.0);
    let e_cur_norm = nll / (1.0 + nll);
    let err_norm = state.e_prev / (1.0 + state.e_prev);
    let mem_norm = (state.ram_used(theta, ram) as f64) / (b_ram.max(1) as f64);
    let z_v = build_critic_input(s_norm, e_cur_norm, err_norm, mem_norm, &r_cur, &r_prev);
    let (mut v_val, _) = critic_fwd(theta, &z_v);
    let probe = causal_probe(p_x, &r_cur, &r_prev, v_val, inf);
    let force_init = state.m_rel.rho == 0 || state.m_rel.ell_c == 0;

    let mut did_abd = false;
    let mut did_rollback = false;
    let mut selected_k = None;
    let mut g_r = 0usize;
    let mut g_c = 0usize;

    if force_init || probe.need_abd {
        did_abd = true;
        state.n_abd_calls += 1;
        let les_zero = vec![0.0; arch.d_les];
        let mut chosen = abd_loop(
            theta,
            inf,
            ram,
            b_ram,
            &state.m_obs,
            &state.m_rel,
            &r_prev,
            &les_zero,
            state.e_prev,
            inf.tau_g,
            inf.tau_s,
            rng_opt.as_deref_mut(),
        );
        if chosen.saturated {
            state.n_sat_events += 1;
        }

        // Rollback_Theta (profondeur 1, M5 : court-circuit strict si nu_blk == 1)
        let nu_blk = !chosen.admissible || chosen.v_val < inf.tau_v;
        if nu_blk
            && !force_init
            && let Some(snap) = state.snapshot.clone()
        {
            // Une unique tentative ReAbd avec leçon générée depuis sg(delta_diag)
            let dd = build_delta_diag(
                chosen.eval.mean_nll,
                snap.e_prev,
                chosen.v_val,
                probe.g_nt1,
                probe.g_nt2,
                probe.g_nt4,
                &chosen.r_abs,
                &snap.r_abs,
            );
            let (les_re, _) = lesson_fwd(theta, &dd);
            let abd2 = abd_loop(
                theta,
                inf,
                ram,
                b_ram,
                &state.m_obs,
                &snap.m_rel,
                &snap.r_abs,
                &les_re,
                snap.e_prev,
                inf.tau_g,
                inf.tau_s,
                rng_opt,
            );
            if abd2.sigma < chosen.sigma {
                chosen = abd2;
            }
            // M5 : si toujours bloqué après l'unique ReAbd, restauration immédiate du snapshot (profondeur 1)
            if !chosen.admissible && chosen.eval.mean_nll > state.e_prev + 1e-6 {
                state.m_rel = snap.m_rel;
                state.c_mat = snap.c_mat;
                state.r_abs = snap.r_abs;
                state.phase_c = Some(snap.phase_c);
                did_rollback = true;
                state.n_rollbacks += 1;
            }
        }

        if !did_rollback {
            g_r = chosen.g_r;
            g_c = chosen.g_c;
            selected_k = Some(chosen.selected_k);
            p_hat = chosen.eval.last_p_hat;
            p_x = chosen.eval.last_p_x;
            p_inf = chosen.eval.last_p_inf;
            e_base = chosen.eval.last_e_base;
            nll = chosen.eval.mean_nll;
            v_val = chosen.v_val;
            state.r_abs = chosen.r_abs;
            state.phase_c = Some(PhaseCCache {
                s_state: chosen.eval.s_final,
                e_sum: chosen.eval.nll_sum,
                n_steps: chosen.eval.n_steps,
                rho: chosen.m_rel.rho,
                ell_c: chosen.m_rel.ell_c,
            });
            state.m_rel = chosen.m_rel;
            state.c_mat = chosen.c_mat;
        }
    } else {
        state.r_abs = r_cur;
    }

    state.e_prev = nll;
    state.step_t += 1;

    StepInfResult {
        p_hat,
        p_x,
        p_inf,
        e_base,
        nll,
        v_val,
        probe,
        did_abd,
        did_rollback,
        selected_k,
        g_r,
        g_c,
        ram_used: state.ram_used(theta, ram),
        ram_exhausted: false,
    }
}

/// Exécute T_Theta^{inf} sur un flux complet (avec bornes nu_brk optionnelles).
pub fn run_stream_inference(
    theta: &Theta,
    inf: &InfHparams,
    ram: &RamLayout,
    b_ram: u64,
    bytes: &[u8],
    nu_brk: &[u8],
    mut rng_opt: Option<&mut Rng>,
) -> (InfState, Vec<StepInfResult>) {
    let mut state = InfState::new(theta, ram);
    let mut results = Vec::with_capacity(bytes.len());
    for (t, &x) in bytes.iter().enumerate() {
        let brk = t < nu_brk.len() && nu_brk[t] != 0;
        let res = t_inf_step(theta, inf, ram, b_ram, &mut state, x, brk, rng_opt.as_deref_mut());
        let stopped = res.ram_exhausted;
        results.push(res);
        if stopped {
            break;
        }
    }
    (state, results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchDims;

    #[test]
    fn t_inf_runs_deterministically_and_respects_ram() {
        let arch = ArchDims::reference();
        let inf = InfHparams::reference();
        let ram = RamLayout::reference_f32();
        let mut rng = Rng::from_seed(53);
        let th = Theta::init_canonical(arch, &mut rng);
        let bytes = b"ABABABABAB";
        let brk = [0u8, 1, 0, 1, 0, 1, 0, 1, 0, 1];

        let (s1, r1) = run_stream_inference(&th, &inf, &ram, 1 << 20, bytes, &brk, None);
        let (s2, r2) = run_stream_inference(&th, &inf, &ram, 1 << 20, bytes, &brk, None);
        assert_eq!(r1.len(), bytes.len());
        assert_eq!(s1.n_abd_calls, s2.n_abd_calls);
        for t in 0..bytes.len() {
            assert!((r1[t].nll - r2[t].nll).abs() < 1e-12);
            assert!(r1[t].ram_used <= (1 << 20));
        }

        // Vérification S_A : invariance de l'inférence complète sous permutation pi in S_256
        let perm = rng.random_perm_sa();
        let bytes_p: Vec<u8> = bytes.iter().map(|&x| perm[x as usize]).collect();
        let (sp, rp) = run_stream_inference(&th, &inf, &ram, 1 << 20, &bytes_p, &brk, None);
        assert_eq!(s1.n_abd_calls, sp.n_abd_calls);
        for t in 0..bytes.len() {
            assert!((r1[t].p_x - rp[t].p_x).abs() < 1e-12);
            assert!((r1[t].nll - rp[t].nll).abs() < 1e-12);
        }
    }
}