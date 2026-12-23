use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use crate::config::Config;
use crate::growth::{self, Growth};
use crate::hypothesis;
use crate::mat::{Mat, Real};
use crate::memory::{self, Memory, Mold, View};
use crate::output::{self, Best, Conclusion};
use crate::phis::Model;
use crate::projection::{self, Candidate, Mode};
use crate::ram::{Load, Ram};
//use crate::reflection::{self, Snapshot};
use crate::tape::{Tape, Var};
use crate::theta::{Theta, Weights};
use crate::verification::{self, Target, Verdict};
use crate::abstraction::embed;
use crate::verification::{self, Frozen, Target, Verdict};
use crate::reflection;
const STREAM_CHUNK_CAP: usize = 64 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Idle,
    Conj,
    Concl,
}
#[derive(Clone, Debug)]
pub struct LiveMold {
    pub f: Vec<Var>,
    pub q: Var,
    pub s0: Var,
    pub m_r: Var,
    pub m_c: Var,
    pub pointers: Var,
    pub summary: Var,
    pub rho: usize,
    pub ell: usize,
    pub symbols: usize,
}
impl LiveMold {
    pub fn capture(k: &Candidate, summary: Var, symbols: usize) -> Self {
        Self {
            f: k.f.clone(),
            q: k.q,
            s0: k.s0,
            m_r: k.m_r,
            m_c: k.m_c,
            pointers: k.pointers,
            summary,
            rho: k.rho,
            ell: k.ell,
            symbols,
        }
    }
    pub fn vars(&self) -> MoldVars<'_> {
        MoldVars { f: &self.f, q: self.q, s0: self.s0, m_r: self.m_r, m_c: self.m_c }
    }
}
#[derive(Clone, Debug)]
pub struct EvalSnap {
    pub cap: (usize, usize),
    pub tracks: Vec<Candidate>,
    pub verdict: Verdict,
}
#[derive(Clone, Debug)]
pub struct AbdTrace {
    pub best_eval: Option<(Vec<Candidate>, Verdict, usize)>,
    pub best_cand: Option<(Vec<u8>, Mold)>,
    pub all_evals: Vec<EvalSnap>,
    pub last_eval: Option<(Vec<Candidate>, Verdict)>,
    pub grow_steps: Vec<(bool, (usize, usize), Growth)>,
    pub live_best: Option<LiveMold>,
}
#[derive(Clone, Debug)]
pub struct AbdResult {
    pub conclusion: Conclusion,
    pub emit: bool,
    pub has_adm: bool,
    pub iters: usize,
    pub last_cap: (usize, usize),
    pub peak_bytes: u64,
    pub trace: Option<AbdTrace>,
}
pub struct AbdInput<'a> {
    pub view: View<'a>,
    pub eval: View<'a>,
    pub target: &'a Target,
    pub eos: bool,
    pub lesson: Option<Var>,
    pub init_cap: (usize, usize),
    pub ram: &'a Ram,
    pub snap_bytes: u64,
    pub obs_rows: usize,
    pub obs_sym: usize,
    pub h_len: usize,
    pub eps_gr: f64,
    pub tau_pi: Real,
    pub record: bool,
    pub cap_max: usize,
}
pub fn abd_loop(
    t: &Tape,
    theta: &Theta<Var>,
    cfg: &Config,
    input: AbdInput<'_>,
    mode: &mut Mode<'_>,
) -> AbdResult {
    let ram = input.ram;
    let obs_bytes = if input.obs_rows == 0 {
        0
    } else {
        ram.obs(input.obs_rows, input.obs_sym)
    };
    let base_bytes = obs_bytes.saturating_add(input.snap_bytes);
    let mut peak_bytes = base_bytes;
    let load = Load {
        view: input.view.len(),
        view_sym: input.view.c_sym(),
        eval: input.eval.len(),
        eval_sym: input.eval.c_sym(),
    };
    let empty_result = |peak: u64, trace: Option<AbdTrace>| AbdResult {
        conclusion: Conclusion::empty(cfg.arch, input.h_len),
        emit: false,
        has_adm: false,
        iters: 0,
        last_cap: (0, 0),
        peak_bytes: peak,
        trace,
    };
    if load.view < 2 {
        return empty_result(peak_bytes, input.record.then(|| AbdTrace {
            best_eval: None,
            best_cand: None,
            all_evals: Vec::new(),
            last_eval: None,
            grow_steps: Vec::new(),
            live_best: None,
        }));
    }
    let enc_need = base_bytes.saturating_add(ram.encoding(load.view));
    if !ram.fits(enc_need) {
        return empty_result(peak_bytes, input.record.then(|| AbdTrace {
            best_eval: None,
            best_cand: None,
            all_evals: Vec::new(),
            last_eval: None,
            grow_steps: Vec::new(),
            live_best: None,
        }));
    }
    peak_bytes = peak_bytes.max(enc_need);
    let hyp = hypothesis::hypothesize(t, &theta.hyp, cfg, input.view.trace(), input.lesson);
    let max_r = load.view.min(input.cap_max);
    let max_c = load.view.saturating_sub(1).min(input.cap_max);
    let (mut r, mut c) = (input.init_cap.0.min(max_r), input.init_cap.1.min(max_c));
    if r > 0 && c > 0 {
        let init_need = base_bytes.saturating_add(ram.rel(r, c)).saturating_add(ram.work(load, r, c));
        if !ram.fits(init_need) {
            r = 0;
            c = 0;
        }
    }
    let mut best: Option<Best> = None;
    let mut best_eval: Option<(Vec<Candidate>, Verdict, usize)> = None;
    let mut last_eval: Option<(Vec<Candidate>, Verdict)> = None;
    let mut live_best: Option<LiveMold> = None;
    let mut grow_steps: Vec<(bool, (usize, usize), Growth)> = Vec::new();
    let max_iters = growth::max_iterations(load.view);
    let mut iters = 0;
    let mut last_cap = (r, c);
    let mut best_cand: Option<(Vec<u8>, Mold)> = None;
    let mut all_evals: Vec<EvalSnap> = Vec::new();
    while iters < max_iters {
        iters += 1;
        last_cap = (r, c);
        let old_best_bytes = best
            .as_ref()
            .map_or(0, |b| ram.best(b.mold.rho(), b.mold.ell()));
        let failed = if r >= 1 && c >= 1 {
            let work_need = base_bytes
                .saturating_add(old_best_bytes)
                .saturating_add(ram.rel(r, c))
                .saturating_add(ram.work(load, r, c));
            if !ram.fits(work_need) {
                break;
            }
            peak_bytes = peak_bytes.max(work_need);
            let tracks = projection::project(t, &theta.proj, cfg, &hyp, input.view.trace(), (r, c), mode);
            let verdict = verification::verify(
                t, theta, cfg, &tracks, input.target, load.view, input.eos,
                input.tau_pi,
                mode,
            );
            let any_adm = verdict.reports.iter().any(|rep| rep.admissible);
            let winner = verdict.winner;
            let mut accepted = false;
            let before_best = old_best_bytes;
            let cur_rel = ram.rel(r, c);
            let cur_work = ram.work(load, r, c);
            output::retain(&mut best, t, &tracks, &verdict, input.h_len, |rho, ell| {
                let cand_bytes = ram.best(rho, ell);
                let total = base_bytes
                    .saturating_add(before_best)
                    .saturating_add(cur_rel)
                    .saturating_add(cur_work)
                    .saturating_add(cand_bytes);
                let ok = ram.fits(total);
                if ok {
                    peak_bytes = peak_bytes.max(total);
                    accepted = true;
                }
                ok
            });
            if input.record {
                if accepted {
                    let live = LiveMold::capture(
                        &tracks[winner],
                        verdict.reports[winner].summary,
                        input.view.c_sym(),
                    );
                    let b = best.as_ref().expect("best retenu");
                    let bytes = b
                        .pointers
                        .iter()
                        .map(|&k| input.view.symbols()[usize::from(k)])
                        .collect();
                    best_cand = Some((bytes, b.mold.clone()));
                    live_best = Some(live);
                    best_eval = Some((tracks.clone(), verdict.clone(), winner));
                }
                all_evals.push(EvalSnap {
                    cap: (r, c),
                    tracks: tracks.clone(),
                    verdict: verdict.clone(),
                });
                last_eval = Some((tracks, verdict));
            }
            !any_adm
        } else {
            true
        };
        let cur_best_bytes = best
            .as_ref()
            .map_or(0, |b| ram.best(b.mold.rho(), b.mold.ell()));
        let rem = ram
            .limit
            .saturating_sub(base_bytes.saturating_add(cur_best_bytes));
        let force = match (&mut *mode, failed) {
            (Mode::Gumbel(rng), true) if input.eps_gr > 0.0 => rng.chance(input.eps_gr),
            _ => false,
        };
        let g = growth::grow(
            t, &theta.grow, hyp.summary, (r, c), failed, force, input.cap_max, ram, load, rem,
        );
        if input.record && r >= 1 && c >= 1 && (r < max_r || c < max_c) {
            grow_steps.push((failed, (r, c), g));
        }
        r += g.step.0;
        c += g.step.1;
        if g.step == (0, 0) {
            break;
        }
    }
    let has_adm = best.is_some();
    let emit = best.as_ref().is_some_and(|b| b.emit);
    let conclusion = output::emit(best, input.view.symbols(), cfg.arch, input.h_len);
    let trace = input.record.then_some(AbdTrace { best_eval, best_cand, all_evals, last_eval, grow_steps, live_best });
    AbdResult { conclusion, emit, has_adm, iters, last_cap, peak_bytes, trace }
}
#[derive(Clone, Debug)]
pub struct StepReport {
    pub status: Status,
    pub active: bool,
    pub survived: bool,
    pub revised: bool,
    pub saturated: bool,
    pub conclusion_len: usize,
    pub iters: usize,
    pub peak_bytes: u64,
}
#[derive(Clone, Debug)]
struct PhaseCCache {
    cursor: Cursor,
    charges: Vec<usize>,
    hat: Vec<u8>,
}
impl PhaseCCache {
    fn matrices(&self, c_sym: usize) -> (Mat, Mat) {
        let mut hat = Mat::zeros(self.hat.len(), c_sym);
        for (i, &k) in self.hat.iter().enumerate() {
            *hat.at_mut(i, usize::from(k)) = 1.0;
        }
        let charges = self.charges.iter().map(|&n| n as Real).collect();
        (hat, Mat::from_vec(1, self.charges.len(), charges))
    }
}
impl PhaseCCache {
    fn new(mold: &Mold, ell: usize, cap: usize) -> Self {
        Self {
            cursor: Cursor::new(mold),
            hits_sum: 0,
            charges: vec![0usize; ell],
            hat: Vec::with_capacity(cap),
        }
    }
}
fn replay(
    weights: &Weights,
    conclusion: &Conclusion,
    cached: Option<PhaseCCache>,
    symbols: &[u8],
    seen: usize,
    len: usize,
) -> Option<PhaseCCache> {
    let ell = conclusion.bytes.len();
    let slot_symbol = conclusion
        .bytes
        .iter()
        .map(|&b| symbols.iter().position(|&s| s == b).map(|i| i as u8))
        .collect::<Option<Vec<u8>>>()?;
    let mut cache = cached
        .filter(|c| c.cursor.emitted() == seen && c.charges.len() == ell && c.hat.len() == seen)
        .unwrap_or_else(|| PhaseCCache {
            cursor: Cursor::new(&conclusion.mold),
            charges: vec![0; ell],
            hat: Vec::with_capacity(len),
        });
    let rec = reconstruction::rec_weights(weights);
    let ops: Vec<&Mat> = conclusion.mold.f.iter().collect();
    cache.hat.reserve(len.saturating_sub(cache.hat.len()));
    while cache.cursor.emitted() < len {
        let j = cache.cursor.advance_with_ops(&rec, &ops, &conclusion.mold)?;
        cache.charges[j] += 1;
        cache.hat.push(slot_symbol[j]);
    }
    Some(cache)
}
pub struct Agent {
    pub config: Config,
    pub ram: Ram,
    pub memory: Memory,
    pub conclusion: Conclusion,
    pub status: Status,
    last_embedding: Mat,
    phase_c: Option<PhaseCCache>,
}
impl Agent {
    pub fn new(config: Config, ram_limit: u64) -> Self {
        let arch = config.arch;
        Self {
            config,
            ram: Ram { limit: ram_limit, layout: config.ram, arch },
            memory: Memory::new(arch),
            conclusion: Conclusion::empty(arch, 0),
            status: Status::Idle,
            last_embedding: Mat::zeros(1, arch.d_abs),
            phase_c: None,
        }
    }
    pub fn step(&mut self, weights: &Weights, delta: &[u8], eos: bool) -> StepReport {
        assert_eq!(weights.arch, self.config.arch, "architectures incompatibles");
        let arch = self.config.arch;
        let prev_seen = self.memory.obs.h_obs();
        let prev_symbols = self.memory.obs.c_sym();
        let prev_emb = self.last_embedding.clone();
        let (prev_rho, prev_ell) = (self.conclusion.mold.rho(), self.conclusion.mold.ell());
        let snap_base = self.ram.snap(prev_rho, prev_ell);
        let prev_cache_bytes = self
            .phase_c
            .as_ref()
            .map_or(0, |c| self.ram.cache(c.hat.len(), prev_rho, prev_ell));
        let absorb_other = snap_base.saturating_add(prev_cache_bytes);
        self.memory.obs.absorb(delta, &self.ram, absorb_other);
        let saturated = self.memory.obs.saturated();
        let sufficient = self.memory.obs.sufficient(eos);
        let view = self.memory.obs.view();
        let obs_bytes = if self.memory.obs.rows() == 0 {
            0
        } else {
            self.ram.obs(self.memory.obs.rows(), self.memory.obs.c_sym())
        };
        let mut peak_bytes = obs_bytes.saturating_add(absorb_other);
        let tape = Tape::new();
        let (theta, _) = weights.bind(&tape, false);
        let mut survived = false;
        let mut revised = false;
        let mut lesson: Option<Var> = None;
        let mut obs_emb = Mat::zeros(1, arch.d_abs);
        let mut target_opt: Option<Target> = None;
        if !saturated && !view.is_empty() {
            let target_need = obs_bytes
                .saturating_add(absorb_other)
                .saturating_add(self.ram.target(view.len(), view.c_sym()));
            if self.ram.fits(target_need) {
                peak_bytes = peak_bytes.max(target_need);
                let target = Target::new(&tape, &theta, &self.config, view);
                obs_emb = tape.value(target.embedding).as_ref().clone();
                if self.conclusion.active() {
                    if prev_seen == view.len() {
                        survived = true;
                    } else {
                        let new_len = view.len();
                        let tail_len = new_len - prev_seen;
                        let tail_frac = tail_len as Real / new_len as Real;
                        let new_symbol = view.c_sym() > prev_symbols;
                        if new_symbol {
                            let prev_hits = self
                                .phase_c
                                .take()
                                .filter(|c| c.cursor.emitted() == prev_seen)
                                .map(|c| c.hits_sum);
                            let e_tail: Real = 1.0;
                            let e_full: Real = prev_hits.map_or(1.0, |h| {
                                1.0 - (h as Real) * (new_len as Real).recip()
                            });
                            revised = true;
                            if sufficient {
                                let diag = verification::make_diagnostic(
                                    &tape,
                                    tape.constant(Mat::scalar(e_tail)),
                                    tape.constant(Mat::scalar(e_full)),
                                    target.base,
                                    tape.constant(Mat::scalar(1.0)),
                                    true,
                                    tail_frac,
                                    target.embedding,
                                    tape.constant(prev_emb.clone()),
                                    None,
                                );
                                lesson = reflection::reflect(&tape, &theta.lesson, diag, true);
                            }
                        } else {
                            let cache_bytes_new = self.ram.cache(new_len, prev_rho, prev_ell);
                            let cache_need = obs_bytes
                                .saturating_add(snap_base)
                                .saturating_add(cache_bytes_new)
                                .saturating_add(self.ram.target(new_len, view.c_sym()));
                            if !self.ram.fits(cache_need) {
                                self.phase_c = None;
                                revised = true;
                            } else {
                                peak_bytes = peak_bytes.max(cache_need);
                                let sym_idx: Option<Vec<u8>> = self
                                    .conclusion
                                    .bytes
                                    .iter()
                                    .map(|&b| {
                                        view.symbols()
                                            .iter()
                                            .position(|&s| s == b)
                                            .map(|i| i as u8)
                                    })
                                    .collect();
                                if let Some(sym_idx) = sym_idx {
                                    let mut cache = self
                                        .phase_c
                                        .take()
                                        .filter(|c| {
                                            c.cursor.emitted() == prev_seen
                                                && c.charges.len() == prev_ell
                                                && c.hat.len() == prev_seen
                                        })
                                        .unwrap_or_else(|| {
                                            PhaseCCache::new(&self.conclusion.mold, prev_ell, new_len)
                                        });
                                    let rec_w = reconstruction::rec_weights(weights);
                                    let ops: Vec<&Mat> =
                                        self.conclusion.mold.f.iter().collect();
                                    let trace = view.trace();
                                    let mut ok = true;
                                    if cache.cursor.emitted() == 0 {
                                        while cache.cursor.emitted() < prev_seen {
                                            let pos = cache.cursor.emitted();
                                            let Some(j) = cache.cursor.advance_with_ops(
                                                &rec_w,
                                                &ops,
                                                &self.conclusion.mold,
                                            ) else {
                                                ok = false;
                                                break;
                                            };
                                            cache.charges[j] += 1;
                                            let sym = sym_idx[j];
                                            cache.hat.push(sym);
                                            if sym == trace[pos] {
                                                cache.hits_sum += 1;
                                            }
                                        }
                                    }
                                    let mut tail_hits = 0usize;
                                    if ok && cache.cursor.emitted() == prev_seen {
                                        cache.hat.reserve(tail_len);
                                        while cache.cursor.emitted() < new_len {
                                            let pos = cache.cursor.emitted();
                                            let Some(j) = cache.cursor.advance_with_ops(
                                                &rec_w,
                                                &ops,
                                                &self.conclusion.mold,
                                            ) else {
                                                ok = false;
                                                break;
                                            };
                                            cache.charges[j] += 1;
                                            let sym = sym_idx[j];
                                            cache.hat.push(sym);
                                            if sym == trace[pos] {
                                                tail_hits += 1;
                                            }
                                        }
                                    } else {
                                        ok = false;
                                    }
                                    cache.hits_sum += tail_hits;
                                    if !ok || cache.cursor.emitted() != new_len {
                                        revised = true;
                                    } else {
                                        let e_tail: Real =
                                            1.0 - (tail_hits as Real) * (tail_len as Real).recip();
                                        let e_full: Real = 1.0
                                            - (cache.hits_sum as Real) * (new_len as Real).recip();
                                        let non_trivial = (1..new_len).contains(&prev_ell)
                                            && cache.charges.iter().all(|&n| n >= 1)
                                            && cache.charges.iter().any(|&n| n >= 2);
                                        let limit = self.config.hp.mu0 as Real * target.base;
                                        if !non_trivial || e_tail >= limit || e_full >= limit {
                                            // Court-circuit : ni embed(hat) ni appraise.
                                            revised = true;
                                            if sufficient {
                                                let diag = verification::make_diagnostic(
                                                    &tape,
                                                    tape.constant(Mat::scalar(e_tail)),
                                                    tape.constant(Mat::scalar(e_full)),
                                                    target.base,
                                                    tape.constant(Mat::scalar(1.0)),
                                                    false,
                                                    tail_frac,
                                                    target.embedding,
                                                    tape.constant(prev_emb.clone()),
                                                    None,
                                                );
                                                lesson = reflection::reflect(
                                                    &tape,
                                                    &theta.lesson,
                                                    diag,
                                                    true,
                                                );
                                            }
                                        } else {
                                            let load = Load {
                                                view: new_len,
                                                view_sym: view.c_sym(),
                                                eval: new_len,
                                                eval_sym: view.c_sym(),
                                            };
                                            let audit_need = obs_bytes
                                                .saturating_add(snap_base)
                                                .saturating_add(cache_bytes_new)
                                                .saturating_add(self.ram.audit(
                                                    load,
                                                    prev_rho,
                                                    prev_ell,
                                                ));
                                            if !self.ram.fits(audit_need) {
                                                revised = true;
                                            } else {
                                                peak_bytes = peak_bytes.max(audit_need);
                                                let mut hat_mat = Mat::zeros(new_len, view.c_sym());
                                                for (i, &sym) in cache.hat.iter().enumerate() {
                                                    *hat_mat.at_mut(i, usize::from(sym)) = 1.0;
                                                }
                                                let hat_emb = embed(
                                                    &tape,
                                                    &theta.abst,
                                                    &self.config,
                                                    tape.constant(hat_mat),
                                                );
                                                let dist = distance(&tape, hat_emb, target.embedding);
                                                let holds =
                                                    tape.item(dist) < self.config.hp.eps_r as Real;
                                                let e_full_v = tape.constant(Mat::scalar(e_full));
                                                let e_tail_v = tape.constant(Mat::scalar(e_tail));
                                                let summary_v = tape.constant(Mat::row_vec(
                                                    &self.conclusion.summary,
                                                ));
                                                let value = verification::appraise_fields(
                                                    &tape,
                                                    &theta,
                                                    &target,
                                                    e_full_v,
                                                    e_tail_v,
                                                    dist,
                                                    hat_emb,
                                                    summary_v,
                                                    non_trivial,
                                                );
                                                survived = holds
                                                    && tape.item(value)
                                                        > self.config.hp.tau_v as Real;
                                                revised = !survived;
                                                if survived {
                                                    self.phase_c = Some(cache);
                                                } else if sufficient {
                                                    let diag = verification::make_diagnostic(
                                                        &tape,
                                                        e_tail_v,
                                                        e_full_v,
                                                        target.base,
                                                        dist,
                                                        false,
                                                        tail_frac,
                                                        target.embedding,
                                                        tape.constant(prev_emb.clone()),
                                                        Some(hat_emb),
                                                    );
                                                    lesson = reflection::reflect(
                                                        &tape,
                                                        &theta.lesson,
                                                        diag,
                                                        true,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    self.phase_c = None;
                                    revised = true;
                                }
                            }
                        }
                    }
                }
                target_opt = Some(target);
            } else if self.conclusion.active() {
                revised = true;
            }
        } else if self.conclusion.active() {
            revised = saturated;
        }
        if !survived {
            self.phase_c = None;
        }
        let mut iters = 0;
        if survived {
            self.conclusion.mold.h_len = self.memory.obs.h_len();
        } else if sufficient && target_opt.is_some() {
            let probe = memory::probe_len(view.len());
            let probe_view = view.prefix(probe);
            let init_cap = if revised {
                (
                    self.conclusion.mold.rho().min(probe),
                    self.conclusion.mold.ell().min(probe.saturating_sub(1)),
                )
            } else {
                (0, 0)
            };
            let target = target_opt.as_ref().expect("cible initialisée");
            let res = abd_loop(
                &tape,
                &theta,
                &self.config,
                AbdInput {
                    view: probe_view,
                    eval: view,
                    target,
                    eos,
                    lesson,
                    init_cap,
                    ram: &self.ram,
                    snap_bytes: snap_base,
                    obs_rows: self.memory.obs.rows(),
                    obs_sym: self.memory.obs.c_sym(),
                    h_len: self.memory.obs.h_len(),
                    eps_gr: 0.0,
                    tau_pi: 1.0,
                    record: false,
                },
                &mut Mode::Hard,
            );
            iters = res.iters;
            peak_bytes = peak_bytes.max(res.peak_bytes);
            self.conclusion = res.conclusion;
        } else {
            self.conclusion = Conclusion::empty(arch, self.memory.obs.h_len());
        }
        self.last_embedding = obs_emb;
        self.status = match (eos, sufficient) {
            (true, _) => Status::Concl,
            (false, true) => Status::Conj,
            (false, false) => Status::Idle,
        };
        StepReport {
            status: self.status,
            active: self.conclusion.active(),
            survived,
            revised,
            saturated,
            conclusion_len: self.conclusion.bytes.len(),
            iters,
            peak_bytes,
        }
    }
    pub fn run_stream(&mut self, weights: &Weights, data: &[u8], deltas: &[usize]) -> Vec<StepReport> {
        if data.is_empty() && deltas.is_empty() {
            return vec![self.step(weights, &[], true)];
        }
        assert_eq!(deltas.iter().sum::<usize>(), data.len(), "horaire incompatible avec les données");
        assert!(deltas.iter().all(|&d| d >= 1), "incrément nul interdit");
        let mut out = Vec::with_capacity(deltas.len());
        let mut off = 0;
        for (idx, &d) in deltas.iter().enumerate() {
            let eos = idx + 1 == deltas.len();
            out.push(self.step(weights, &data[off..off + d], eos));
            off += d;
        }
        out
    }
}
pub fn eval(weights: &Weights, conclusion: &[u8], mold: &Mold) -> Vec<u8> {
    if conclusion.is_empty() {
        return Vec::new();
    }
    let rec = reconstruction::rec_weights(weights);
    reconstruction::evaluate(&rec, conclusion, mold)
}
pub fn ask_bytes(model: &Model, data: &[u8], ram_limit: u64) -> Conclusion {
    let mut agent = Agent::new(model.config, ram_limit);
    agent.step(&model.weights, data, true);
    agent.conclusion
}
pub fn ask_file(model: &Model, path: &Path, ram_limit: u64) -> Result<Vec<u8>, String> {
    let fail = |e: std::io::Error| format!("{} : {e}", path.display());
    let file = File::open(path).map_err(fail)?;
    let file_len = file.metadata().map_err(fail)?.len();
    if file_len == 0 {
        return Ok(Vec::new());
    }
    if file_len <= ram_limit / 2 {
        let mut data = Vec::with_capacity(file_len as usize);
        BufReader::new(file).read_to_end(&mut data).map_err(fail)?;
        let budget = ram_limit.saturating_sub(data.capacity() as u64);
        return Ok(ask_bytes(model, &data, budget).bytes);
    }
    let chunk_size = STREAM_CHUNK_CAP.min((ram_limit / 4).max(1) as usize);
    let budget = ram_limit.saturating_sub(2 * chunk_size as u64);
    let mut reader = BufReader::new(file);
    let mut cur = vec![0u8; chunk_size];
    let mut next = vec![0u8; chunk_size];
    let mut n_cur = read_full(&mut reader, &mut cur).map_err(fail)?;
    let mut agent = Agent::new(model.config, budget);
    while n_cur > 0 {
        let n_next = read_full(&mut reader, &mut next).map_err(fail)?;
        let eos = n_next == 0;
        let report = agent.step(&model.weights, &cur[..n_cur], eos);
        if eos {
            break;
        }
        if report.saturated {
            agent.conclusion = Conclusion::empty(model.config.arch, agent.memory.obs.h_len());
            agent.status = Status::Concl;
            break;
        }
        std::mem::swap(&mut cur, &mut next);
        n_cur = n_next;
    }
    Ok(agent.conclusion.bytes)
}
fn read_full(reader: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..])? {
            0 => break,
            n => filled += n,
        }
    }
    Ok(filled)
}
pub fn embed_sequence(weights: &Weights, cfg: &Config, seq: &[u8]) -> Mat {
    let tape = Tape::new();
    let (theta, _) = weights.bind(&tape, false);
    let mut obs = Memory::new(cfg.arch).obs;
    let ram = Ram { limit: u64::MAX / 2, layout: cfg.ram, arch: cfg.arch };
    obs.absorb(seq, &ram, 0);
    let u = tape.constant(obs.view().u());
    let z = embed(&tape, &theta.abst, cfg, u);
    tape.value(z).as_ref().clone()
}
#[derive(Clone, Debug)]
pub struct Probe {
    pub conclusion: Conclusion,
    pub has_adm: bool,
    pub mean_v: Real,
    pub has_v: bool,
}

/// Diagnostic d'évaluation, hors contrat `ask` : rejoue un pas mono-bloc en
/// enregistrant les pistes. `record: true` alloue au-delà de β_work — réservé
/// à l'évaluation, jamais utilisé par `ask_file`.
pub fn probe_bytes(model: &Model, data: &[u8], ram_limit: u64) -> Probe {
    let cfg = &model.config;
    let arch = cfg.arch;
    let ram = Ram { limit: ram_limit, layout: cfg.ram, arch };
    let snap_bytes = ram.snap(0, 0);
    let mut obs = Memory::new(arch).obs;
    obs.absorb(data, &ram, snap_bytes);
    if obs.saturated() || !obs.sufficient(true) {
        return Probe { conclusion: Conclusion::empty(arch, obs.h_len()), has_adm: false, mean_v: 0.0, has_v: false };
    }
    let view = obs.view();
    let tape = Tape::new();
    let (theta, _) = model.weights.bind(&tape, false);
    let target = Target::new(&tape, &theta, cfg, view);
    let probe = memory::probe_len(view.len());
    let res = abd_loop(
        &tape, &theta, cfg,
        AbdInput {
            view: view.prefix(probe), eval: view, target: &target, eos: true,
            lesson: None, init_cap: (0, 0), ram: &ram, snap_bytes,
            obs_rows: obs.rows(), obs_sym: obs.c_sym(), h_len: obs.h_len(),
            eps_gr: 0.0, tau_pi: 1.0, record: true,
        },
        &mut Mode::Hard,
    );
    let (mean_v, has_v) = match res.trace.as_ref().and_then(|tr| tr.last_eval.as_ref()) {
        Some((_, v)) if !v.reports.is_empty() => {
            let s: Real = v.reports.iter().map(|r| tape.item(r.value)).sum();
            (s / v.reports.len() as Real, true)
        }
        _ => (0.0, false),
    };
    Probe { conclusion: res.conclusion, has_adm: res.has_adm, mean_v, has_v }
}