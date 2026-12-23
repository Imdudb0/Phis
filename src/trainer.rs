use crate::abstraction::{distance, embed};
use crate::config::{A, Config};
use crate::growth::{self, Growth};
use crate::engine::{self, AbdInput, LiveMold};
use crate::generator::{self, Family};
use crate::loss::{self, LossReport, TrainConfig};
use crate::mat::{Mat, Real};
use crate::memory::{self, Memory, Mold, View};
use crate::optim::AdamW;
use crate::output::Conclusion;
use crate::projection::{Candidate, Mode};
use crate::ram::Ram;
use crate::reconstruction::{self, Cursor, MoldVars};
use crate::reflection::{self, Snapshot};
use crate::rng::Rng;
use crate::schedule;
use crate::tape::{Tape, Var};
use crate::theta::{Theta, Weights};
use crate::verification::{self, Frozen, Survival, Target, Verdict};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
struct ActRecord {
    step: usize,
    probe: usize,
    eval_len: usize,
    eos: bool,
    base: Real,
    has_adm: bool,
    tracks: Vec<Candidate>,
    verdict: Verdict,
    selected: usize,
    orig_mold: Option<(Vec<u8>, Mold)>,
    orig_adm: bool,
    grow_steps: Vec<(bool, (usize, usize), Growth)>,
    symbols: usize,
    z_true: Var,
}
struct PrevRecord {
    step: usize,
    seen: usize,
    eval_len: usize,
    base: Real,
    new_symbol: bool,
    saturated: bool,
    frozen_mold: (Vec<u8>, Mold),
    surv: Survival,
    m_c: Var,
}
struct RbRecord {
    new_symbol: bool,
    e_full: Var,
    e_tail: Var,
    dist: Var,
    p_nt1: Var,
}
struct ConsRecord {
    e_full: Var,
    e_tail: Var,
    dist: Var,
    p_nt1: Var,
    ranking_hinge: Option<Var>,
}
pub struct TrajectoryTerms {
    pub fit: Var,
    pub sep: Var,
    pub val: Var,
    pub dec: Var,
    pub rev_dyn: Var,
    pub rb_fit: Var,
    pub cons: Var,
    pub grow: Vec<GrowSample>,
    pub final_emb: Option<(Var, Vec<u8>, Real)>,
    pub rollbacks: usize,
    pub recovered: usize,
    pub diag: Diag
}
struct Horizon<'a> {
    weights: &'a Weights,
    cfg: &'a Config,
    seq: &'a [u8],
    ends: Vec<usize>,
    emb: Vec<Option<Mat>>,
}
impl Horizon<'_> {
    fn survives_from(&mut self, bytes: &[u8], mold: &Mold, first: usize) -> bool {
        if first >= self.ends.len() {
            return true;
        }
        if bytes.is_empty() || mold.rho() == 0 || mold.ell() == 0 {
            return false;
        }
        let rec = reconstruction::rec_weights(self.weights);
        let ops: Vec<&Mat> = mold.f.iter().collect();
        let mut cursor = Cursor::new(mold);
        let mut charges = vec![0.0 as Real; mold.ell()];
        let mut hat: Vec<u8> = Vec::new();
        let mut counts = [0usize; A];
        let (mut distinct, mut top, mut hits) = (0usize, 0usize, 0usize);
        for u in 0..self.ends.len() {
            let (start, end) = (hat.len(), self.ends[u]);
            let (mut fresh, mut tail_hits) = (false, 0usize);
            for &x in &self.seq[start..end] {
                let k = usize::from(x);
                if counts[k] == 0 {
                    distinct += 1;
                    fresh = true;
                }
                counts[k] += 1;
                top = top.max(counts[k]);
                let Some(j) = cursor.advance_with_ops(&rec, &ops, mold) else {
                    return false;
                };
                charges[j] += 1.0;
                hat.push(bytes[j]);
                tail_hits += usize::from(bytes[j] == x);
            }
            hits += tail_hits;
            if u < first {
                continue;
            }
            let constant = if distinct == 1 { 1.0 - (A as Real).recip() } else { 0.0 };
            let base = 1.0 - top as Real / end as Real + constant;
            let limit = self.cfg.hp.mu0 as Real * base;
            let e_full = 1.0 - hits as Real / end as Real;
            let e_tail = 1.0 - tail_hits as Real / (end - start) as Real;
            if fresh
                || e_full >= limit
                || e_tail >= limit
                || !verification::non_trivial(&charges, mold.ell(), end)
            {
                return false;
            }
            let (weights, cfg, prefix) = (self.weights, self.cfg, &self.seq[..end]);
            let z_true = self.emb[u]
                .get_or_insert_with(|| engine::embed_sequence(weights, cfg, prefix));
            let z_hat = engine::embed_sequence(weights, cfg, &hat);
            let gap: Real = z_true.d.iter().zip(&z_hat.d).map(|(a, b)| (a - b) * (a - b)).sum();
            if (gap / cfg.arch.d_abs as Real).sqrt() >= cfg.hp.eps_r as Real {
                return false;
            }
        }
        true
    }
}
pub fn run_trajectory(
    tape: &Tape,
    theta: &Theta<Var>,
    weights_snapshot: &Weights,
    cfg: &Config,
    tc: &TrainConfig,
    seq: &[u8],
    deltas: &[usize],
    ram_limit: u64,
    rng: &mut Rng,
) -> TrajectoryTerms {
    let arch = cfg.arch;
    let ram = Ram { limit: ram_limit, layout: cfg.ram, arch };
    let zero = tape.constant(Mat::scalar(0.0));
    if seq.is_empty() || deltas.is_empty() {
        return TrajectoryTerms {
            fit: zero,
            sep: zero,
            val: zero,
            dec: zero,
            rev_dyn: zero,
            rb_fit: zero,
            cons: zero,
            grow: Vec::new(),
            final_emb: None,
            rollbacks: 0,
            recovered: 0,
            diag: Diag::default(),
        };
    }
    /*let mut boundaries = Vec::with_capacity(deltas.len());
    let mut acc_len = 0usize;
    for &d in deltas {
        acc_len += d;
        boundaries.push(acc_len);
    }
    let boundary_emb: Vec<Mat> = boundaries
        .iter()
        .map(|&n| engine::embed_sequence(weights_snapshot, cfg, &seq[..n]))
        .collect();*/
    let ends: Vec<usize> = deltas
        .iter()
        .scan(0, |end, &d| {
            *end += d;
            Some(*end)
        })
        .collect();
    let mut future = Horizon {
        weights: weights_snapshot,
        cfg,
        seq,
        emb: vec![None; ends.len()],
        ends,
    };
    let mut obs = Memory::new(arch).obs;
    let mut conclusion = Conclusion::empty(arch, 0);
    let mut live: Option<LiveMold> = None;
    let mut last_emb = Mat::zeros(1, arch.d_abs);
    let mut act_records: Vec<ActRecord> = Vec::new();
    let mut prev_records: Vec<PrevRecord> = Vec::new();
    let mut rb_records: Vec<RbRecord> = Vec::new();
    let mut cons_records: Vec<ConsRecord> = Vec::new();
    let mut rev_dyn_terms: Vec<Var> = Vec::new();
    let mut final_emb: Option<(Var, Vec<u8>, Real)> = None;
    let mut rollbacks = 0usize;
    let mut recovered = 0usize;
    let mut offset = 0usize;
    for (t_idx, &d) in deltas.iter().enumerate() {
        let delta = &seq[offset..offset + d];
        offset += d;
        let eos = t_idx + 1 == deltas.len();
        let snap = Snapshot {
            seen: obs.h_obs(),
            symbols: obs.c_sym(),
            conclusion: conclusion.clone(),
            embedding: last_emb.clone(),
        };
        let snap_bytes = ram.snap(conclusion.mold.rho(), conclusion.mold.ell());
        obs.absorb(delta, &ram, snap_bytes);
        let saturated = obs.saturated();
        let sufficient = obs.sufficient(eos);
        let view = obs.view();
        if saturated || view.is_empty() {
            conclusion = Conclusion::empty(arch, obs.h_len());
            live = None;
            continue;
        }
        let target = Target::new(tape, theta, cfg, view);
        last_emb = tape.value(target.embedding).as_ref().clone();
        if eos {
            final_emb = Some((target.embedding, view.trace().to_vec(), target.base));
        }
        let mut survived = false;
        let mut revised = false;
        let mut new_symbol = false;
        let mut diag: Option<Var> = None;
        if conclusion.active() && snap.seen < view.len() {
            if let Some(ref cur_live) = live {
                let routing = reconstruction::unroll(
                    tape,
                    &theta.rec,
                    cfg,
                    cur_live.vars(),
                    view.len(),
                    &mut Mode::Hard,
                );
                let frozen = Frozen {
                    pointers: cur_live.pointers,
                    summary: cur_live.summary,
                    embedding: tape.constant(snap.embedding.clone()),
                    ell: cur_live.ell,
                    seen: snap.seen,
                    symbols: snap.symbols,
                };
                let surv = verification::survive(tape, theta, cfg, &frozen, routing, &target);
                new_symbol = surv.new_symbol;
                survived = surv.survives;
                revised = !survived;
                diag = Some(surv.diagnostic);
                if !new_symbol {
                    let g_surv_obj = loss::soft_surv_obj(
                        tape,
                        surv.measure.e_full,
                        surv.measure.e_tail,
                        surv.measure.distance,
                        surv.charges,
                        cur_live.m_c,
                        view.len(),
                        new_symbol,
                        saturated,
                        target.base,
                        &cfg.hp,
                        tc,
                    );
                    rev_dyn_terms.push(tape.offset(tape.neg(g_surv_obj), 1.0));
                }
                prev_records.push(PrevRecord {
                    step: t_idx,
                    seen: snap.seen,
                    eval_len: view.len(),
                    base: target.base,
                    new_symbol,
                    saturated,
                    frozen_mold: (conclusion.bytes.clone(), conclusion.mold.clone()),
                    surv,
                    m_c: cur_live.m_c,
                });
            }
        }
        if survived {
            conclusion.mold.h_len = obs.h_len();
            continue;
        }
        let mut lesson: Option<Var> = None;
        let mut survived_rb = false;
        if revised && !new_symbol && snap.seen >= 2 {
            rollbacks += 1;
            let prev_view = view.prefix(snap.seen);
            let prev_probe = memory::probe_len(prev_view.len());
            let prev_probe_view = prev_view.prefix(prev_probe);
            let prev_target = Target::new(tape, theta, cfg, prev_view);
            let mut cur_diag = diag.expect("diagnostic présent lors de la révision");
            let mut cur_cap = (
                conclusion.mold.rho().min(prev_probe),
                conclusion.mold.ell().min(prev_probe.saturating_sub(1)),
            );
            for _ in 0..tc.r_max {
                lesson = reflection::reflect(tape, &theta.lesson, cur_diag, true);
                let rb_res = engine::abd_loop(
                    tape,
                    theta,
                    cfg,
                    AbdInput {
                        view: prev_probe_view,
                        eval: prev_view,
                        target: &prev_target,
                        eos: false,
                        lesson,
                        init_cap: cur_cap,
                        ram: &ram,
                        snap_bytes,
                        obs_rows: obs.rows(),
                        obs_sym: obs.c_sym(),
                        h_len: snap.seen,
                        eps_gr: 0.0,
                        tau_pi: tc.tau_pi,
                        record: true,
                        cap_max: tc.cap_max,
                    },
                    &mut Mode::Gumbel(rng),
                );
                let Some(rb_live) = rb_res.trace.and_then(|tr| tr.live_best) else {
                    break;
                };
                cur_cap = (
                    rb_live.rho.min(prev_probe),
                    rb_live.ell.min(prev_probe.saturating_sub(1)),
                );
                let rb_routing = reconstruction::unroll(
                    tape,
                    &theta.rec,
                    cfg,
                    rb_live.vars(),
                    view.len(),
                    &mut Mode::Hard,
                );
                let rb_frozen = Frozen {
                    pointers: rb_live.pointers,
                    summary: rb_live.summary,
                    embedding: tape.constant(snap.embedding.clone()),
                    ell: rb_live.ell,
                    seen: snap.seen,
                    symbols: snap.symbols,
                };
                let rb_surv = verification::survive(tape, theta, cfg, &rb_frozen, rb_routing, &target);
                let p_nt1_rb = loss::p_nt1(tape, rb_surv.charges, rb_live.m_c, view.len());
                rb_records.push(RbRecord {
                    new_symbol,
                    e_full: rb_surv.measure.e_full,
                    e_tail: rb_surv.measure.e_tail,
                    dist: rb_surv.measure.distance,
                    p_nt1: p_nt1_rb,
                });
                if !rb_res.emit {
                    break;
                }
                if rb_surv.survives {
                    survived_rb = true;
                    recovered += 1;
                    conclusion = rb_res.conclusion;
                    conclusion.mold.h_len = obs.h_len();
                    live = Some(rb_live);
                    break;
                }
                cur_diag = rb_surv.diagnostic;
            }
        } else if revised && new_symbol {
            lesson = diag.and_then(|d| reflection::reflect(tape, &theta.lesson, d, true));
        }
        if survived_rb {
            if let Some(prev_act) = act_records.last().filter(|a| a.step + 1 == t_idx) {
                let mut best_k = 0usize;
                let mut best_err = Real::INFINITY;
                let mut best_eval_vars = None;
                for (idx, cand) in prev_act.tracks.iter().enumerate() {
                    let rt = reconstruction::unroll(
                        tape,
                        &theta.rec,
                        cfg,
                        MoldVars::from(cand),
                        view.len(),
                        &mut Mode::Hard,
                    );
                    let fz = Frozen {
                        pointers: cand.pointers,
                        summary: prev_act.verdict.reports[idx].summary,
                        embedding: tape.constant(snap.embedding.clone()),
                        ell: cand.ell,
                        seen: snap.seen,
                        symbols: snap.symbols,
                    };
                    let sv = verification::survive(tape, theta, cfg, &fz, rt, &target);
                    let err = tape.item(sv.measure.e_full).max(tape.item(sv.measure.e_tail));
                    if err < best_err {
                        best_err = err;
                        best_k = idx;
                        let p_nt1 = loss::p_nt1(
                            tape,
                            prev_act.verdict.reports[idx].charges,
                            cand.m_c,
                            prev_act.probe,
                        );
                        best_eval_vars = Some((sv.measure.e_full, sv.measure.e_tail, sv.measure.distance, p_nt1));
                    }
                }
                if let Some((e_full, e_tail, dist, p_nt1)) = best_eval_vars {
                    let k_star = prev_act.selected;
                    let hinge = (best_k != k_star).then(|| {
                        let s_star = soft_score(tape, &prev_act.verdict.reports[k_star], cfg);
                        let s_plus = soft_score(tape, &prev_act.verdict.reports[best_k], cfg);
                        tape.relu(tape.offset(tape.sub(s_star, s_plus), tc.m_sigma))
                    });
                    cons_records.push(ConsRecord { e_full, e_tail, dist, p_nt1, ranking_hinge: hinge });
                }
            }
            continue;
        }
        if sufficient {
            let probe = memory::probe_len(view.len());
            let probe_view = view.prefix(probe);
            let init_cap = if revised && !new_symbol {
                (
                    conclusion.mold.rho().min(probe),
                    conclusion.mold.ell().min(probe.saturating_sub(1)),
                )
            } else {
                (0, 0)
            };
            let res = engine::abd_loop(
                tape,
                theta,
                cfg,
                AbdInput {
                    view: probe_view,
                    eval: view,
                    target: &target,
                    eos,
                    lesson,
                    init_cap,
                    ram: &ram,
                    snap_bytes,
                    obs_rows: obs.rows(),
                    obs_sym: obs.c_sym(),
                    h_len: obs.h_len(),
                    eps_gr: tc.eps_gr,
                    tau_pi: tc.tau_pi,
                    record: true,
                    cap_max: tc.cap_max,
                },
                &mut Mode::Gumbel(rng),
            );
            if let Some(mut tr) = res.trace {
                let floor = probe_view.c_sym().min(8).min(probe.saturating_sub(1)).min(tc.cap_max);
let mut best_raw: Option<(bool, Real, usize)> = None;
for (ei, ev) in tr.all_evals.iter().enumerate() {
    let roomy = ev.cap.0 >= floor && ev.cap.1 >= floor;
    let score = ev
        .verdict
        .reports
        .iter()
        .zip(&ev.tracks)
        .map(|(rep, cand)| track_score_val(tape, rep, cand, probe, tc))
        .fold(Real::INFINITY, Real::min);
    if best_raw.is_none_or(|(r, s, _)| (roomy && !r) || (roomy == r && score < s)) {
        best_raw = Some((roomy, score, ei));
    }
}
let picked = if let Some((tracks, verdict, sel)) = tr.best_eval {
    Some((tracks, verdict, sel, true))
} else if let Some((_, _, ei)) = best_raw {
    let ev = tr.all_evals.swap_remove(ei);
    let sel = ev
        .verdict
        .reports
        .iter()
        .zip(&ev.tracks)
        .map(|(rep, cand)| track_score_val(tape, rep, cand, probe, tc))
        .enumerate()
        .fold((ev.verdict.winner, Real::INFINITY), |best, (k, v)| {
            if v < best.1 { (k, v) } else { best }
        })
        .0;
    Some((ev.tracks, ev.verdict, sel, false))
} else {
    None
};
                if let Some((tracks, verdict, selected, is_adm)) = picked {
                    let orig_mold = if is_adm { tr.best_cand } else { None };
                    act_records.push(ActRecord {
                        step: t_idx,
                        probe,
                        eval_len: view.len(),
                        eos,
                        base: target.base,
                        has_adm: res.has_adm,
                        tracks,
                        verdict,
                        selected,
                        orig_mold,
                        orig_adm: is_adm,
                        grow_steps: tr.grow_steps,
                        symbols: view.c_sym(),
                        z_true: target.embedding,
                    });
                }
                live = if res.emit { tr.live_best } else { None };
            } else {
                live = None;
            }
            conclusion = res.conclusion;
        } else {
            conclusion = Conclusion::empty(arch, obs.h_len());
            live = None;
        }
    }
    let mut fit_terms = Vec::new();
let mut sep_terms = Vec::new();
let mut val_terms = Vec::new();
let mut dec_terms = Vec::new();
let mut grow = Vec::new();
let limit_mu = cfg.hp.mu0 as Real;
let mut diag = Diag::default();
for act in &act_records {
    let rep_star = &act.verdict.reports[act.selected];
    let cand_star = &act.tracks[act.selected];
    diag.n += 1;
    diag.adm += usize::from(act.has_adm);
    diag.ell += cand_star.ell as Real;
    diag.e_full += tape.item(rep_star.measure.e_full);
    diag.e_tail += tape.item(rep_star.measure.e_tail);
    diag.nt1 += tape.item(loss::p_nt1(tape, rep_star.charges, cand_star.m_c, act.probe));
    let l_star = loss::track_loss(
        tape,
        rep_star.measure.e_full,
        rep_star.measure.e_tail,
        rep_star.measure.distance,
        rep_star.charges,
        cand_star.m_c,
        act.probe,
        tc,
    );
    let mut best_track = l_star;
    let mut best_track_val = tape.item(l_star);
    for (idx, (rep, cand)) in act.verdict.reports.iter().zip(&act.tracks).enumerate() {
        if idx == act.selected {
            continue;
        }
        let lk = loss::track_loss(
            tape,
            rep.measure.e_full,
            rep.measure.e_tail,
            rep.measure.distance,
            rep.charges,
            cand.m_c,
            act.probe,
            tc,
        );
        let lv = tape.item(lk);
        if lv < best_track_val {
            best_track_val = lv;
            best_track = lk;
        }
    }
    fit_terms.push(tape.add(l_star, tape.scale(best_track, tc.eta_exp)));
    let max_err = tape.item(rep_star.measure.e_full).max(tape.item(rep_star.measure.e_tail));
    if max_err > limit_mu * act.base {
        let z_hat = embed(tape, &theta.abst, cfg, tape.detach(rep_star.measure.hat));
        let d_sep = distance(tape, z_hat, act.z_true);
        let margin = 2.0
            * cfg.hp.eps_r as Real
            * (max_err / act.base.max(cfg.hp.eps as Real)).min(1.0);
        sep_terms.push(tape.relu(tape.offset(tape.neg(d_sep), margin)));
    }
    let y_hold = act.orig_adm
        && act
            .orig_mold
            .as_ref()
            .is_some_and(|(bytes, mold)| future.survives_from(bytes, mold, act.step + 1));
    let g_adm_s = loss::soft_adm(
        tape,
        rep_star.measure.e_full,
        rep_star.measure.e_tail,
        rep_star.measure.distance,
        rep_star.charges,
        cand_star.m_c,
        act.probe,
        act.eval_len,
        act.eos,
        act.base,
        &cfg.hp,
        tc,
    );
    val_terms.push(loss::brier_loss(tape, rep_star.value, y_hold));
    dec_terms.push(loss::decision_loss(tape, rep_star.value, g_adm_s, y_hold, &cfg.hp, tc));
    let mut seen_adm = false;
    for &(failed, _, g) in &act.grow_steps {
        seen_adm |= !failed;
        let label = if seen_adm {
            GrowLabel::Useless
        } else if act.has_adm && y_hold {
            GrowLabel::Needed
        } else {
            GrowLabel::Unresolved
        };
        let summary = tape.value(g.summary).as_ref().clone();
        grow.push(GrowSample { summary, failed, symbols: act.symbols, label });
    }
}
for pr in &prev_records {
    let y_prev_hold = pr.surv.holds
        && future.survives_from(&pr.frozen_mold.0, &pr.frozen_mold.1, pr.step + 1);
    let g_surv_s = loss::soft_surv_obj(
        tape,
        pr.surv.measure.e_full,
        pr.surv.measure.e_tail,
        pr.surv.measure.distance,
        pr.surv.charges,
        pr.m_c,
        pr.eval_len,
        pr.new_symbol,
        pr.saturated,
        pr.base,
        &cfg.hp,
        tc,
    );
    val_terms.push(loss::brier_loss(tape, pr.surv.value, y_prev_hold));
    dec_terms.push(loss::decision_loss(tape, pr.surv.value, g_surv_s, y_prev_hold, &cfg.hp, tc));
}
    let rb_terms: Vec<Var> = rb_records
        .iter()
        .filter(|r| !r.new_symbol)
        .map(|r| {
            let err = tape.max_elem(r.e_full, r.e_tail);
            tape.add(
                tape.add(err, tape.scale(r.dist, tc.lambda_r_fit)),
                tape.scale(r.p_nt1, tc.lambda_nt1),
            )
        })
        .collect();
    let cons_terms: Vec<Var> = cons_records
        .iter()
        .map(|c| {
            let base = tape.add(
                tape.add(tape.max_elem(c.e_full, c.e_tail), tape.scale(c.dist, tc.lambda_r_fit)),
                tape.scale(c.p_nt1, tc.lambda_nt1),
            );
            match c.ranking_hinge {
                Some(h) => tape.add(base, h),
                None => base,
            }
        })
        .collect();
    let rev_dyn = if deltas.len() <= 1 {
        zero
    } else {
        let mut acc = zero;
        for &term in &rev_dyn_terms {
            acc = tape.add(acc, term);
        }
        tape.scale(acc, ((deltas.len() - 1) as Real).recip())
    };
    TrajectoryTerms {
        fit: loss::mean_vars(tape, &fit_terms),
        sep: loss::mean_vars(tape, &sep_terms),
        val: loss::mean_vars(tape, &val_terms),
        dec: loss::mean_vars(tape, &dec_terms),
        rev_dyn,
        rb_fit: loss::mean_vars(tape, &rb_terms),
        cons: loss::mean_vars(tape, &cons_terms),
        grow,
        final_emb,
        rollbacks,
        recovered,
        diag,
    }
}
fn soft_score(t: &Tape, rep: &verification::Report, cfg: &Config) -> Var {
    let hp = cfg.hp;
    t.sub(
        t.scale(rep.value, hp.beta_v as Real),
        t.add(
            t.scale(rep.measure.e_full, hp.beta_err as Real),
            t.scale(rep.measure.distance, hp.beta_r as Real),
        ),
    )
}
#[derive(Clone, Debug, Default)]
pub struct StepMetrics {
    pub loss: LossReport,
    pub grad_norm: Real,
    pub rollbacks: usize,
    pub recovered: usize,
    pub diag: Diag
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Diag {
    pub n: usize,
    pub adm: usize,
    pub ell: Real,
    pub e_full: Real,
    pub e_tail: Real,
    pub nt1: Real,
}

impl Diag {
    fn merge(&mut self, o: &Diag) {
        self.n += o.n;
        self.adm += o.adm;
        self.ell += o.ell;
        self.e_full += o.e_full;
        self.e_tail += o.e_tail;
        self.nt1 += o.nt1;
    }
    pub fn mean(&self, sum: Real) -> Real {
        sum / self.n.max(1) as Real
    }
}
fn trace_to_u(trace: &[u8]) -> Mat {
    let c_sym = trace.iter().max().map_or(0, |&k| usize::from(k) + 1);
    let mut u = Mat::zeros(trace.len(), c_sym);
    for (i, &k) in trace.iter().enumerate() {
        *u.at_mut(i, usize::from(k)) = 1.0;
    }
    u
}

struct TrajSummary {
    sums: LossReport,
    total_b: Real,
    final_emb: Option<(Mat, Vec<u8>, Real)>,
    rollbacks: usize,
    recovered: usize,
    grow: Vec<GrowSample>,
    diag: Diag
}

struct WorkerOut {
    grads: Vec<Option<Mat>>,
    items: Vec<(usize, TrajSummary)>,
}

pub fn train_step(
    weights: &mut Weights,
    opt: &mut AdamW,
    cfg: &Config,
    tc: &TrainConfig,
    batch: &[Vec<u8>],
    lr: Real,
    ram_limit: u64,
    rng: &mut Rng,
) -> Result<StepMetrics, &'static str> {
    assert!(!batch.is_empty(), "mini-batch vide");
    let tasks: Vec<(Vec<usize>, u64)> = batch
        .iter()
        .map(|seq| {
            let deltas = schedule::sample_train(seq.len(), tc.max_train_steps, rng);
            let seed = rng.next_u64();
            (deltas, seed)
        })
        .collect();
    let arch = weights.arch;
    let n_tensors = weights.tensors.len();
    let weight_data: Vec<Mat> = weights.tensors.iter().map(|m| m.as_ref().clone()).collect();
    let weight_data_ref = &weight_data;
    let specs_ref = &weights.specs;
    let tasks_ref = &tasks;

    let run_worker = |next_idx: &AtomicUsize| -> WorkerOut {
        let worker_weights = Weights {
            arch,
            specs: specs_ref.clone(),
            tensors: weight_data_ref.iter().map(|m| Rc::new(m.clone())).collect(),
        };
        let snapshot = Weights {
            arch,
            specs: worker_weights.specs.clone(),
            tensors: worker_weights.tensors.clone(),
        };
        let mut local_grads: Vec<Option<Mat>> = vec![None; n_tensors];
        let mut items = Vec::new();
        loop {
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= batch.len() {
                break;
            }
            let (ref deltas, seed) = tasks_ref[idx];
            let tape = Tape::new();
            let (theta, vars) = worker_weights.bind(&tape, true);
            let mut local_rng = Rng::new(seed);
            let tr = run_trajectory(
                &tape,
                &theta,
                &snapshot,
                cfg,
                tc,
                &batch[idx],
                deltas,
                ram_limit,
                &mut local_rng,
            );
            let total_b = tape.add(
    tape.add(
        tape.add(tr.fit, tape.scale(tr.sep, tc.lambda_sep)),
        tape.add(tape.scale(tr.val, tc.lambda_val), tr.dec),
    ),
    tape.add(
        tape.add(
            tape.scale(tr.rev_dyn, tc.lambda_rev_dyn),
            tape.scale(tr.rb_fit, tc.lambda_rb),
        ),
        tape.scale(tr.cons, tc.lambda_cons),
    ),
);
let sums = LossReport {
    fit: tape.item(tr.fit),
    sep: tape.item(tr.sep),
    val: tape.item(tr.val),
    dec: tape.item(tr.dec),
    rev_dyn: tape.item(tr.rev_dyn),
    rb_fit: tape.item(tr.rb_fit),
    cons: tape.item(tr.cons),
    ..LossReport::default()
};
            let total_b_val = tape.item(total_b);
            let final_emb = tr
                .final_emb
                .map(|(v, trace, base)| (tape.value(v).as_ref().clone(), trace, base));
            let grads = tape.backward(total_b);
            for (slot, &var) in local_grads.iter_mut().zip(&vars) {
                if let Some(g) = grads.get(var) {
                    match slot {
                        Some(acc) => acc.add_assign(g),
                        None => *slot = Some(g.clone()),
                    }
                }
            }
            items.push((
                idx,
                TrajSummary {
                    sums,
                    total_b: total_b_val,
                    final_emb,
                    rollbacks: tr.rollbacks,
                    recovered: tr.recovered,
                    grow: tr.grow,
                    diag: tr.diag,
                },
            ));
        }
        WorkerOut { grads: local_grads, items }
    };

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(batch.len());
    let worker_outs: Vec<WorkerOut> = if n_threads <= 1 {
        let next_idx = AtomicUsize::new(0);
        vec![run_worker(&next_idx)]
    } else {
        let next_idx = AtomicUsize::new(0);
        let next_ref = &next_idx;
        let run_ref = &run_worker;
        std::thread::scope(|scope| {
            let handles: Vec<_> = (1..n_threads)
                .map(|_| scope.spawn(move || run_ref(next_ref)))
                .collect();
            let mut outs = Vec::with_capacity(n_threads);
            outs.push(run_ref(next_ref));
            for h in handles {
                outs.push(h.join().expect("worker de trajectoire paniqué"));
            }
            outs
        })
    };

    let mut total_grads: Vec<Option<Mat>> = vec![None; n_tensors];
    let mut ordered: Vec<Option<TrajSummary>> = (0..batch.len()).map(|_| None).collect();
    for out in worker_outs {
        for (slot, g_opt) in total_grads.iter_mut().zip(out.grads) {
            if let Some(g) = g_opt {
                match slot {
                    Some(acc) => acc.add_assign(&g),
                    None => *slot = Some(g),
                }
            }
        }
        for (idx, item) in out.items {
            ordered[idx] = Some(item);
        }
    }

    let inv_b = (batch.len() as Real).recip();
    for g_opt in &mut total_grads {
        if let Some(g) = g_opt {
            for x in &mut g.d {
                *x *= inv_b;
            }
        }
    }

    let mut sums = LossReport::default();
    let mut sum_total_b: Real = 0.0;
    let mut rollbacks = 0usize;
    let mut recovered = 0usize;
    let anti_tape = Tape::new();
    let mut anti_items: Vec<(Var, Vec<u8>, Real)> = Vec::with_capacity(batch.len());
    let mut grow_samples: Vec<GrowSample> = Vec::new();
    let mut diag = Diag::default();
    for item in ordered.into_iter().flatten() {
        rollbacks += item.rollbacks;
        recovered += item.recovered;
        sum_total_b += item.total_b;
        sums.fit += item.sums.fit;
        sums.sep += item.sums.sep;
        sums.val += item.sums.val;
        sums.dec += item.sums.dec;
        sums.rev_dyn += item.sums.rev_dyn;
        sums.rb_fit += item.sums.rb_fit;
        sums.cons += item.sums.cons;
        grow_samples.extend(item.grow);
        if let Some((emb, trace, base)) = item.final_emb {
            let z_var = anti_tape.param(emb);
            anti_items.push((z_var, trace, base));
        }
        diag.merge(&item.diag);
    }

    let anti = loss::anti_collapse_loss(&anti_tape, &anti_items, cfg.hp.eps as Real, tc);
    let anti_val = anti_tape.item(anti);
    if tc.lambda_anti != 0.0 && anti_items.len() >= 2 {
        let anti_scaled = anti_tape.scale(anti, tc.lambda_anti);
        let anti_grads = anti_tape.backward(anti_scaled);
        let emb_back: Vec<(&[u8], Mat)> = anti_items
            .iter()
            .filter_map(|(z_var, trace, _)| {
                let g = anti_grads.get(*z_var)?;
                g.d.iter().any(|&x| x != 0.0).then(|| (trace.as_slice(), g.clone()))
            })
            .collect();
        if !emb_back.is_empty() {
            let emb_tape = Tape::new();
            let (emb_theta, emb_vars) = weights.bind(&emb_tape, true);
            let mut acc_opt: Option<Var> = None;
            for (trace, g) in emb_back {
                let u = emb_tape.constant(trace_to_u(trace));
                let z = embed(&emb_tape, &emb_theta.abst, cfg, u);
                let term = emb_tape.sum(emb_tape.mul(z, emb_tape.constant(g)));
                acc_opt = Some(match acc_opt {
                    Some(prev) => emb_tape.add(prev, term),
                    None => term,
                });
            }
            if let Some(emb_loss) = acc_opt {
                let emb_grads = emb_tape.backward(emb_loss);
                for (slot, &var) in total_grads.iter_mut().zip(&emb_vars) {
                    if let Some(g) = emb_grads.get(var) {
                        match slot {
                            Some(acc) => acc.add_assign(g),
                            None => *slot = Some(g.clone()),
                        }
                    }
                }
            }
        }
    }
    let mut grow_val: Real = 0.0;
{
    let grow_tape = Tape::new();
    let (grow_theta, grow_vars) = weights.bind(&grow_tape, true);
    if let Some(term) = grow_loss(&grow_tape, &grow_theta, tc, &grow_samples) {
        grow_val = grow_tape.item(term);
        let grads = grow_tape.backward(grow_tape.scale(term, tc.lambda_grow));
        for (slot, &var) in total_grads.iter_mut().zip(&grow_vars) {
            if let Some(g) = grads.get(var) {
                match slot {
                    Some(acc) => acc.add_assign(g),
                    None => *slot = Some(g.clone()),
                }
            }
        }
    }
}
let report = LossReport {
    total: sum_total_b * inv_b + tc.lambda_anti * anti_val + tc.lambda_grow * grow_val,
    fit: sums.fit * inv_b,
    anti: anti_val,
    sep: sums.sep * inv_b,
    val: sums.val * inv_b,
    dec: sums.dec * inv_b,
    rev_dyn: sums.rev_dyn * inv_b,
    rb_fit: sums.rb_fit * inv_b,
    cons: sums.cons * inv_b,
    grow: grow_val,
};
    let grad_norm = opt.step_raw(weights, &total_grads, lr, tc.weight_decay, tc.grad_clip)?;
    Ok(StepMetrics { loss: report, grad_norm, rollbacks, recovered, diag })
}
#[derive(Clone, Copy, Debug, Default)]
pub struct EvalSummary {
    pub struct_exact: f64,
    pub const_exact: f64,
    pub per_nc_exact: f64,
    pub counter_exact: f64,
    pub hier_exact: f64,
    pub noise_reject: f64,
    pub str_adm: f64,
    pub mean_v: f64,
    pub mean_r: f64,
    pub mean_c: f64,
    pub ood_sa_gap: f64,
}
pub fn quick_eval(weights: &Weights, cfg: &Config, ram_limit: u64, seed: u64) -> EvalSummary {
    const N: usize = 32;
    const OOD_N: usize = 8;
    const OOD_LEN: usize = 128;
    let mut rng = Rng::new(seed);
    let model = crate::phis::Model {
        config: *cfg,
        weights: Weights {
            arch: weights.arch,
            specs: weights.specs.clone(),
            tensors: weights.tensors.clone(),
        },
    };
    let mut exact = [0.0f64; 4];
    let (mut adm, mut r_sum, mut c_sum) = (0usize, 0usize, 0usize);
    let (mut v_sum, mut v_n) = (0.0f64, 0usize);
    for (set, slot) in exact.iter_mut().enumerate() {
        let mut ok = 0usize;
        for _ in 0..N {
            let s = match set {
                0 => generator::periodic_exact(24, 1, &mut rng),
                1 => {
                    let mut s = generator::periodic_mixed(24, 6, &mut rng);
                    generator::permute_sa(&mut s, &mut rng);
                    s
                }
                2 => generator::sample(Family::Counter, 24, 6, &mut rng),
                _ => generator::sample(Family::Hierarchical, 24, 6, &mut rng),
            };
            let pr = engine::probe_bytes(&model, &s, ram_limit);
            ok += usize::from(engine::eval(weights, &pr.conclusion.bytes, &pr.conclusion.mold) == s);
            if pr.has_v {
                v_sum += f64::from(pr.mean_v);
                v_n += 1;
            }
            if set > 0 {
                adm += usize::from(pr.has_adm);
                r_sum += pr.cap.0;
                c_sum += pr.cap.1;
            }
        }
        *slot = ok as f64 / N as f64;
    }
    let mut rej = 0usize;
    for _ in 0..N {
        let s = generator::sample(Family::Noise, 32, 6, &mut rng);
        rej += usize::from(!engine::ask_bytes(&model, &s, ram_limit).active());
    }
    let mut gap = 0usize;
    for idx in 0..OOD_N {
        let (_, s) = generator::sample_ood(idx, OOD_LEN, &mut rng);
        let c1 = engine::ask_bytes(&model, &s, ram_limit);
        let r1 = engine::eval(weights, &c1.bytes, &c1.mold);
        let pi = rng.permutation(A);
        let s2: Vec<u8> = s.iter().map(|&x| pi[usize::from(x)] as u8).collect();
        let c2 = engine::ask_bytes(&model, &s2, ram_limit);
        let r2 = engine::eval(weights, &c2.bytes, &c2.mold);
        gap += usize::from((r1 == s) != (r2 == s2));
    }
    let varied = (3 * N) as f64;
    EvalSummary {
        struct_exact: (exact[1] + exact[2] + exact[3]) / 3.0,
        const_exact: exact[0],
        per_nc_exact: exact[1],
        counter_exact: exact[2],
        hier_exact: exact[3],
        noise_reject: rej as f64 / N as f64,
        str_adm: adm as f64 / varied,
        mean_v: if v_n > 0 { v_sum / v_n as f64 } else { 0.0 },
        mean_r: r_sum as f64 / varied,
        mean_c: c_sum as f64 / varied,
        ood_sa_gap: gap as f64 / OOD_N as f64,
    }
}
fn track_score_val(
    t: &Tape,
    rep: &verification::Report,
    cand: &Candidate,
    horizon: usize,
    tc: &TrainConfig,
) -> Real {
    t.item(loss::track_loss(
        t,
        rep.measure.e_full,
        rep.measure.e_tail,
        rep.measure.distance,
        rep.charges,
        cand.m_c,
        horizon,
        tc,
    ))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowLabel {
    Needed,
    Useless,
    Unresolved,
}
#[derive(Clone, Debug)]
pub struct GrowSample {
    pub summary: Mat,
    pub failed: bool,
    pub symbols: usize,
    pub label: GrowLabel,
}
/// L_grow équilibrée sur le batch. Les négatifs ne servent que de contrepoids
/// à des positifs ; les échecs non résolus restent censurés avant maturité.
fn grow_loss(t: &Tape, theta: &Theta<Var>, tc: &TrainConfig, samples: &[GrowSample]) -> Option<Var> {
    let mature = tc.eps_gr == 0.0
        && samples.iter().any(|s| s.label == GrowLabel::Needed && s.symbols >= 2);
    let kept: Vec<(&GrowSample, bool)> = samples
        .iter()
        .filter_map(|s| match s.label {
            GrowLabel::Needed => Some((s, true)),
            GrowLabel::Useless => Some((s, false)),
            GrowLabel::Unresolved => mature.then_some((s, false)),
        })
        .collect();
    let pos = kept.iter().filter(|k| k.1).count();
    if pos == 0 {
        return None;
    }
    let neg = kept.len() - pos;
    let share: Real = if neg == 0 { 1.0 } else { 0.5 };
    let (n, d_h) = (kept.len(), kept[0].0.summary.c);
    let summaries = t.constant(Mat::from_fn(n, d_h, |i, j| kept[i].0.summary.d[j]));
    let failed = t.constant(Mat::from_fn(n, 1, |i, _| if kept[i].0.failed { 1.0 } else { 0.0 }));
    let y = t.constant(Mat::from_fn(n, 1, |i, _| if kept[i].1 { 1.0 } else { 0.0 }));
    let weight = t.constant(Mat::from_fn(n, 1, |i, _| {
        let class = if kept[i].1 { pos } else { neg };
        share / class as Real
    }));
    let term = |w: Var, b: Var, alpha: Var| {
        let u = growth::signal(t, summaries, w, b, alpha, failed);
        t.square(t.sub(t.sigmoid(u), y))
    };
    let g = &theta.grow;
    let both = t.add(term(g.w_gr, g.b_gr, g.alpha_gr), term(g.w_gc, g.b_gc, g.alpha_gc));
    Some(t.sum(t.mul(both, weight)))
}