use crate::autograd::{Adam, Tape};
use crate::math::{
    Rng, canonicalize_bytes, canonicalize_ids, equality_matrix, relational_isomorphism,
};
use crate::memory::{MatrixMemory, PerceptionWindow, ReferentialOps};
use crate::neural::{CausalStepInfo, PhisModel};

#[derive(Clone, Debug)]
pub struct ReflexLevelInfo {
    pub depth: usize,
    pub active_classes: usize,
    pub mean_gate: f32,
}

#[derive(Clone, Debug)]
pub struct VerificationMetrics {
    pub perm_score: f32,
    pub pair_acc: f32,
    pub strict_bijection: bool,
    pub meta_score: f32,
    pub retained: bool,
}

#[derive(Clone, Debug)]
pub struct StageRecord {
    pub stage_idx: usize,
    pub perceived_len: usize,
    pub perceived_width: usize,
    pub is_conjecture: bool,
    pub prev_mold_survived: Option<bool>,
    pub conclusion_changed: bool,
    pub metrics: VerificationMetrics,
    pub causal_summary: String,
    pub mold_canon: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct AbductionReport {
    pub real_len: usize,
    pub real_width: usize,
    pub cap_len: usize,
    pub cap_width: usize,
    pub single_shot_capacity_sufficient: bool,
    pub reflex_levels: Vec<ReflexLevelInfo>,
    pub stages: Vec<StageRecord>,
    pub final_retained: bool,
    pub final_is_conjecture: bool,
    pub final_metrics: VerificationMetrics,
    pub final_causal_summary: String,
    pub final_mold_canon: Vec<usize>,
    pub final_z: Vec<f32>,
}

/// Exécute la procédure réflexive (ObsNet sur R profondeurs) et met à jour MatrixMemory en ligne.
pub fn observe_reflexive_and_conclude(
    model: &PhisModel,
    mem: &mut MatrixMemory,
    win: &PerceptionWindow,
) -> (Vec<f32>, ReferentialOps, Vec<ReflexLevelInfo>) {
    let mut tape = Tape::new();
    let len = win.len.max(1);
    let mut eq_var = tape.input(len, len, win.eq_matrix.clone());
    let mut depth_h = Vec::with_capacity(model.cfg.reflex_depth);
    let mut levels = Vec::with_capacity(model.cfg.reflex_depth);

    for d in 0..model.cfg.reflex_depth {
        let (h_var, next_ws, gate_var) =
            model.obs.forward(&mut tape, &model.store, eq_var, len, model.cfg.d_model);
        let gates = tape.data(gate_var).to_vec();
        let mean_gate = gates.iter().sum::<f32>() / (gates.len().max(1) as f32);

        if d == 0 {
            mem.write_online(len, &win.slots, &gates, 0.85);
        } else {
            let ws_data = tape.data(next_ws).to_vec();
            let blend = if d == 1 { 0.12 } else { 0.08 };
            mem.write_online(len, &ws_data, &gates, blend);
        }

        let ws_data = tape.data(next_ws);
        let w = model.cfg.cap_width;
        let mut ws_ids = Vec::with_capacity(len);
        for r in 0..len {
            let mut best_c = 0;
            let mut best_v = f32::NEG_INFINITY;
            for c in 0..w {
                let v = ws_data[r * w + c];
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            ws_ids.push(best_c);
        }
        let (_, active_classes) = canonicalize_ids(&ws_ids);
        levels.push(ReflexLevelInfo { depth: d, active_classes, mean_gate });

        depth_h.push(h_var);
        eq_var = tape.matmul_nt(next_ws, next_ws);
    }

    let ref_ops = mem.referential_ops(len);
    let z_var = model
        .conclude
        .forward(&mut tape, &model.store, &depth_h, &ref_ops.summary, len);
    let z0 = tape.data(z_var).to_vec();
    (z0, ref_ops, levels)
}

/// Évalue si le Moule généré par (z, ref_ops) régénère méta-relationnellement et à permutation près `effect_bytes`.
pub fn verify_mold(
    model: &PhisModel,
    z: &[f32],
    ref_ops: &ReferentialOps,
    effect_bytes: &[u8],
    width_overflow: bool,
) -> (VerificationMetrics, Vec<usize>, Vec<CausalStepInfo>) {
    let verif_len = effect_bytes.len().min(192).max(1);
    let w = model.cfg.cap_width;
    let ds = model.cfg.d_state;

    let mut tape = Tape::new();
    let z_var = tape.input(1, model.cfg.d_cause, z.to_vec());
    let (y_hat_var, trace) =
        model
            .mold
            .rollout(&mut tape, &model.store, z_var, ref_ops, verif_len, w, ds, true);
    let y_data = tape.data(y_hat_var);

    let mut mold_slots = Vec::with_capacity(verif_len);
    for t in 0..verif_len {
        let mut best_c = 0;
        let mut best_v = f32::NEG_INFINITY;
        for c in 0..w {
            let v = y_data[t * w + c];
            if v > best_v {
                best_v = v;
                best_c = c;
            }
        }
        mold_slots.push(best_c);
    }

    let (mold_canon, _) = canonicalize_ids(&mold_slots);
    let (eff_canon, _) = canonicalize_bytes(&effect_bytes[..verif_len]);
    let (perm_score, pair_acc, strict_bijection) =
        relational_isomorphism(&eff_canon, &mold_canon);

    // Vérification méta-relationnelle abstraite par ObsNet sur (Effet vs Moule)
    let meta_len = verif_len.min(96);
    let eq_eff = equality_matrix(&eff_canon[..meta_len]);
    let eq_mold = equality_matrix(&mold_canon[..meta_len]);

    let (ws_eff_ids, ws_eff_mat) = obs_workspace_signature(model, &eq_eff, meta_len);
    let (ws_mold_ids, ws_mold_mat) = obs_workspace_signature(model, &eq_mold, meta_len);

    let (meta_perm, _, _) = relational_isomorphism(&ws_eff_ids, &ws_mold_ids);
    let mut dot = 0.0f32;
    let mut n1 = 0.0f32;
    let mut n2 = 0.0f32;
    for (&a, &b) in ws_eff_mat.iter().zip(ws_mold_mat.iter()) {
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
    }
    let meta_cos = if n1 > 0.0 && n2 > 0.0 {
        (dot / (n1.sqrt() * n2.sqrt())).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let meta_score = 0.5 * meta_perm + 0.5 * meta_cos;

    let retained = if width_overflow {
        meta_score >= 0.92 && pair_acc >= 0.85
    } else {
        strict_bijection && pair_acc >= 0.999 && meta_score >= 0.90
    };

    let metrics = VerificationMetrics {
        perm_score,
        pair_acc,
        strict_bijection,
        meta_score,
        retained,
    };
    (metrics, mold_canon, trace)
}

fn obs_workspace_signature(model: &PhisModel, eq_data: &[f32], len: usize) -> (Vec<usize>, Vec<f32>) {
    let mut tape = Tape::new();
    let eq_var = tape.input(len, len, eq_data.to_vec());
    let (_, next_ws, _) =
        model.obs.forward(&mut tape, &model.store, eq_var, len, model.cfg.d_model);
    let eq_meta = tape.matmul_nt(next_ws, next_ws);
    let ws_data = tape.data(next_ws);
    let w = model.cfg.cap_width;
    let mut ids = Vec::with_capacity(len);
    for r in 0..len {
        let mut best_c = 0;
        let mut best_v = f32::NEG_INFINITY;
        for c in 0..w {
            let v = ws_data[r * w + c];
            if v > best_v {
                best_v = v;
                best_c = c;
            }
        }
        ids.push(best_c);
    }
    (ids, tape.data(eq_meta).to_vec())
}

/// Relaxation neurale active sur Z (descente de gradient analytique sur l'erreur du Moule).
fn refine_conclusion(
    model: &PhisModel,
    z_init: &[f32],
    ref_ops: &ReferentialOps,
    effect_bytes: &[u8],
    width_overflow: bool,
    seed: u64,
) -> (Vec<f32>, VerificationMetrics, Vec<usize>, Vec<CausalStepInfo>) {
    let (mut best_m, mut best_canon, mut best_trace) =
        verify_mold(model, z_init, ref_ops, effect_bytes, width_overflow);
    let mut best_z = z_init.to_vec();
    if best_m.retained {
        return (best_z, best_m, best_canon, best_trace);
    }

    let verif_len = effect_bytes.len().min(128).max(1);
    let (eff_canon, _) = canonicalize_bytes(&effect_bytes[..verif_len]);
    let eq_target = equality_matrix(&eff_canon);
    let dz = model.cfg.d_cause;
    let w = model.cfg.cap_width;
    let ds = model.cfg.d_state;
    let mut rng = Rng::new(seed);

    for attempt in 0..2 {
        let mut z = z_init.to_vec();
        if attempt == 1 {
            for v in &mut z {
                *v += rng.normal(0.35);
            }
        }
        let mut adam = Adam::new(&[(1, dz)]);
        let max_iters = if attempt == 0 { 65 } else { 45 };

        for step in 0..max_iters {
            let mut tape = Tape::new();
            let z_var = tape.input(1, dz, z.clone());
            let (y_hat, _) =
                model
                    .mold
                    .rollout(&mut tape, &model.store, z_var, ref_ops, verif_len, w, ds, false);
            let e_hat = tape.matmul_nt(y_hat, y_hat);
            let l_mse = tape.mse(e_hat, eq_target.clone());
            let l_bce = tape.bce_prob(e_hat, eq_target.clone());
            let l_reg = tape.scale(
                tape.sum_all(tape.mul(z_var, z_var)),
                0.0005 / (dz as f32),
            );
            let loss = tape.add(tape.add(l_mse, tape.scale(l_bce, 0.15)), l_reg);
            tape.backward(loss);

            let grad_z = tape.grads[z_var.0].clone();
            adam.step_single(&mut z, &grad_z, 0.08, 2.0);

            if step % 3 == 2 || step + 1 == max_iters {
                let (m, canon, tr) = verify_mold(model, &z, ref_ops, effect_bytes, width_overflow);
                let better = (m.retained && !best_m.retained)
                    || (m.retained == best_m.retained
                        && (m.perm_score + m.pair_acc + m.meta_score)
                            > (best_m.perm_score + best_m.pair_acc + best_m.meta_score));
                if better {
                    best_m = m;
                    best_z = z.clone();
                    best_canon = canon;
                    best_trace = tr;
                    if best_m.retained {
                        return (best_z, best_m, best_canon, best_trace);
                    }
                }
            }
        }
    }

    (best_z, best_m, best_canon, best_trace)
}

fn summarize_causal_trace(trace: &[CausalStepInfo], distinct_mold: usize) -> String {
    if trace.is_empty() {
        return String::from("vide");
    }
    let steps = trace.len().saturating_sub(1).max(1) as f32;
    let mut sum_rec = 0.0f32;
    let mut sum_fr = 0.0f32;
    let mut sum_sh = 0.0f32;
    let mut lag_hist = std::collections::BTreeMap::<usize, usize>::new();

    for info in trace.iter().skip(1) {
        sum_rec += info.g_recall;
        sum_fr += info.g_fresh;
        sum_sh += info.g_shift;
        if info.g_recall >= info.g_fresh && info.g_recall >= info.g_shift && info.top_recall_lag > 0 {
            *lag_hist.entry(info.top_recall_lag).or_insert(0) += 1;
        }
    }

    let r_pct = (100.0 * sum_rec / steps).round() as usize;
    let f_pct = (100.0 * sum_fr / steps).round() as usize;
    let s_pct = (100.0 * sum_sh / steps).round() as usize;

    let mut top_lags: Vec<(usize, usize)> = lag_hist.into_iter().collect();
    top_lags.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let lag_desc: Vec<String> = top_lags
        .into_iter()
        .take(4)
        .map(|(lag, cnt)| format!("-{}({}x)", lag, cnt))
        .collect();
    let lags_str = if lag_desc.is_empty() {
        String::from("aucun")
    } else {
        lag_desc.join(", ")
    };

    format!(
        "régime causal [rappel={}%, nouveau={}%, transition_M={}%] | classes_moule={} | décalages_actifs=[{}]",
        r_pct, f_pct, s_pct, distinct_mold, lags_str
    )
}

pub fn abduce_perception(model: &PhisModel, bytes: &[u8]) -> AbductionReport {
    let cap_len = model.cfg.cap_len;
    let cap_width = model.cfg.cap_width;
    let real_len = bytes.len();

    if real_len == 0 {
        let empty_m = VerificationMetrics {
            perm_score: 1.0,
            pair_acc: 1.0,
            strict_bijection: true,
            meta_score: 1.0,
            retained: true,
        };
        return AbductionReport {
            real_len: 0,
            real_width: 0,
            cap_len,
            cap_width,
            single_shot_capacity_sufficient: true,
            reflex_levels: Vec::new(),
            stages: Vec::new(),
            final_retained: true,
            final_is_conjecture: false,
            final_metrics: empty_m,
            final_causal_summary: String::from("perception vide"),
            final_mold_canon: Vec::new(),
            final_z: vec![0.0; model.cfg.d_cause],
        };
    }

    let (_, real_width) = canonicalize_bytes(bytes);
    let single_shot_ok = real_len <= cap_len && real_width <= cap_width;

    // Construit les horizons progressifs quand la perception dépasse la capacité d'un coup
    let mut horizons = Vec::new();
    if single_shot_ok {
        horizons.push(real_len);
    } else {
        let mut h = real_len.min(cap_len);
        // Si la largeur dépasse cap_width avant cap_len, démarre au seuil de capacité largeur
        if real_width > cap_width {
            let mut seen = [false; 256];
            let mut cnt = 0usize;
            for (i, &b) in bytes.iter().enumerate() {
                if !seen[b as usize] {
                    seen[b as usize] = true;
                    cnt += 1;
                    if cnt == cap_width {
                        h = h.min(i + 1).max(1);
                        break;
                    }
                }
            }
        }
        horizons.push(h);
        let step = (cap_len / 2).max(4);
        while h < real_len {
            h = (h + step).min(real_len);
            horizons.push(h);
        }
    }

    let mut mem = MatrixMemory::new(cap_len, cap_width);
    let mut stages = Vec::new();
    let mut prev_state: Option<(Vec<f32>, ReferentialOps)> = None;
    let mut last_levels = Vec::new();

    for (idx, &end) in horizons.iter().enumerate() {
        let slice = &bytes[..end];
        let win_start = end.saturating_sub(cap_len);
        let active_slice = &bytes[win_start..end];
        let (_, perceived_width) = canonicalize_bytes(slice);
        let width_overflow = perceived_width > cap_width;

        let is_conjecture = !single_shot_ok || end < real_len;
        let mut prev_survived = None;
        let mut conclusion_changed = idx == 0;

        // Si une conjecture existe déjà, la re-vérifier d'abord sur l'effet élargi !
        if let Some((ref pz, ref p_ops)) = prev_state {
            let (m_enlarged, canon_enlarged, trace_enlarged) =
                verify_mold(model, pz, p_ops, slice, width_overflow);
            if m_enlarged.retained {
                prev_survived = Some(true);
                conclusion_changed = false;

                // Met à jour doucement la mémoire matricielle en ligne avec la nouvelle fenêtre
                let win = PerceptionWindow::from_bytes(active_slice, cap_width);
                let (_, _, lvls) = observe_reflexive_and_conclude(model, &mut mem, &win);
                last_levels = lvls;

                let (_, k_mold) = canonicalize_ids(&canon_enlarged);
                let summary = summarize_causal_trace(&trace_enlarged, k_mold);
                stages.push(StageRecord {
                    stage_idx: idx,
                    perceived_len: end,
                    perceived_width,
                    is_conjecture,
                    prev_mold_survived: prev_survived,
                    conclusion_changed,
                    metrics: m_enlarged,
                    causal_summary: summary,
                    mold_canon: canon_enlarged,
                });
                continue;
            } else {
                prev_survived = Some(false);
                conclusion_changed = true;
                mem.decay_for_stream(0.35);
            }
        }

        let win = PerceptionWindow::from_bytes(active_slice, cap_width);
        let (z0, ref_ops, lvls) = observe_reflexive_and_conclude(model, &mut mem, &win);
        last_levels = lvls;

        let (z_best, metrics, mold_canon, trace) = refine_conclusion(
            model,
            &z0,
            &ref_ops,
            slice,
            width_overflow,
            0x51A9_0001u64 + (idx as u64) * 97,
        );
        let (_, k_mold) = canonicalize_ids(&mold_canon);
        let summary = summarize_causal_trace(&trace, k_mold);

        stages.push(StageRecord {
            stage_idx: idx,
            perceived_len: end,
            perceived_width,
            is_conjecture,
            prev_mold_survived: prev_survived,
            conclusion_changed,
            metrics,
            causal_summary: summary,
            mold_canon,
        });
        prev_state = Some((z_best, ref_ops));
    }

    let last = stages.last().unwrap().clone();
    let final_z = prev_state.map(|s| s.0).unwrap_or_else(|| vec![0.0; model.cfg.d_cause]);

    AbductionReport {
        real_len,
        real_width,
        cap_len,
        cap_width,
        single_shot_capacity_sufficient: single_shot_ok,
        reflex_levels: last_levels,
        stages,
        final_retained: last.metrics.retained,
        final_is_conjecture: last.is_conjecture,
        final_metrics: last.metrics,
        final_causal_summary: last.causal_summary,
        final_mold_canon: last.mold_canon,
        final_z,
    }
}