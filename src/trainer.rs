use crate::abducer::verify_mold;
use crate::autograd::{Adam, Tape};
use crate::math::{Rng, canonicalize_bytes, equality_matrix};
use crate::memory::{MatrixMemory, PerceptionWindow};
use crate::neural::{ModelConfig, PhisModel};

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub lr: f32,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 700,
            lr: 0.0025,
            seed: 2025_0117,
        }
    }
}

/// Génère des effets relationnels arbitraires sous permutation aléatoire complète des valeurs (S_256).
/// L'agent n'apprend aucun contenu ni motif fixe : il apprend la procédure d'abduction et la révision.
fn sample_arbitrary_perception(rng: &mut Rng, len: usize, cap_width: usize) -> Vec<u8> {
    let kind = rng.usize(8);
    let max_k = cap_width.min(12).max(2);
    let mut seq = Vec::with_capacity(len);

    match kind {
        0 => {
            // Cycle périodique avec motif relationnel interne quelconque
            let p = 1 + rng.usize(7);
            let k = 2 + rng.usize(max_k - 1);
            let mut motif = Vec::with_capacity(p);
            for _ in 0..p {
                motif.push(rng.usize(k));
            }
            for i in 0..len {
                seq.push(motif[i % p]);
            }
        }
        1 => {
            // Plages répétées de taille constante b
            let b = 2 + rng.usize(4);
            let k = 2 + rng.usize(max_k - 1);
            for i in 0..len {
                seq.push((i / b) % k);
            }
        }
        2 => {
            // Plages à croissance arithmétique (1, 2, 3, ...)
            let mut cur_val = 0usize;
            let mut run = 1usize;
            while seq.len() < len {
                for _ in 0..run {
                    if seq.len() < len {
                        seq.push(cur_val);
                    }
                }
                cur_val = (cur_val + 1) % max_k;
                run += 1;
            }
        }
        3 => {
            // Symétrie miroir / palindrome périodique
            let half = 3 + rng.usize(6);
            let k = 2 + rng.usize(max_k - 1);
            let mut seed_half: Vec<usize> = (0..half).map(|_| rng.usize(k)).collect();
            let mut full = seed_half.clone();
            seed_half.reverse();
            full.extend(seed_half);
            for i in 0..len {
                seq.push(full[i % full.len()]);
            }
        }
        4 => {
            // Hiérarchie / fractale (motif règle-de-mesure)
            for i in 0..len {
                let tz = (i + 1).trailing_zeros() as usize;
                seq.push(tz % max_k);
            }
        }
        5 => {
            // Automate relationnel déterministe (table de transition sur classes)
            let k = 3 + rng.usize(max_k.saturating_sub(2).max(1));
            let mut trans = vec![0usize; k];
            for (s, dst) in trans.iter_mut().enumerate() {
                *dst = (s + 1 + rng.usize(k - 1)) % k;
            }
            let mut state = rng.usize(k);
            for _ in 0..len {
                seq.push(state);
                state = trans[state];
            }
        }
        6 => {
            // Grille 2D aplatie (largeur w_grid)
            let w_grid = 2 + rng.usize(5);
            let k = 2 + rng.usize(max_k - 1);
            let a = 1 + rng.usize(k);
            let b = 1 + rng.usize(k);
            for i in 0..len {
                let r = i / w_grid;
                let c = i % w_grid;
                seq.push((a * r + b * c) % k);
            }
        }
        _ => {
            // Épisode à changement de loi (falsification de conjecture à mi-parcours)
            let split = (len / 2).max(4);
            let p1 = 2 + rng.usize(3);
            let p2 = 2 + rng.usize(4);
            for i in 0..len {
                if i < split {
                    seq.push(i % p1);
                } else {
                    seq.push(p1 + ((i - split) % p2));
                }
            }
        }
    }

    // Permutation aléatoire totale des valeurs dans S_256 à chaque épisode
    let perm = rng.permute_bytes();
    seq.into_iter().map(|c| perm[c % 256]).collect()
}

pub fn train_model(model_cfg: ModelConfig, train_cfg: TrainConfig) -> PhisModel {
    let mut model = PhisModel::new(model_cfg.clone(), train_cfg.seed);
    let shapes: Vec<(usize, usize)> = model
        .store
        .tensors
        .iter()
        .map(|t| (t.rows, t.cols))
        .collect();
    let mut adam = Adam::new(&shapes);
    let mut rng = Rng::new(train_cfg.seed ^ 0xA5A5_5A5A_1234_5678);

    let max_train_len = model_cfg.cap_len.min(24).max(10);
    let mut mem = MatrixMemory::new(model_cfg.cap_len, model_cfg.cap_width);
    let mut avg_loss = 0.0f32;
    let mut avg_perm = 0.0f32;

    for step in 0..train_cfg.steps {
        let len = 8 + rng.usize(max_train_len - 7);
        let bytes = sample_arbitrary_perception(&mut rng, len, model_cfg.cap_width);
        let enlarge_episode = step % 4 == 3 && len >= 12;

        mem.reset();
        let mut grads = model.store.zero_grads();

        let (loss_val, perm_val) = if enlarge_episode {
            // Phase 1 : conjecture sur préfixe L1
            let l1 = len / 2;
            let win1 = PerceptionWindow::from_bytes(&bytes[..l1], model_cfg.cap_width);
            let _ = train_single_pass(&model, &mut mem, &win1, &mut grads, false);

            // Phase 2 : élargissement sur 0..L -> révision avec mémoire matricielle conservée
            mem.decay_for_stream(0.35);
            let win2 = PerceptionWindow::from_bytes(&bytes, model_cfg.cap_width);
            train_single_pass(&model, &mut mem, &win2, &mut grads, true)
        } else {
            let win = PerceptionWindow::from_bytes(&bytes, model_cfg.cap_width);
            train_single_pass(&model, &mut mem, &win, &mut grads, true)
        };

        let lr = train_cfg.lr * (0.5 + 0.5 * (std::f32::consts::PI * (step as f32) / (train_cfg.steps as f32)).cos());
        adam.step_params(&mut model.store.tensors, &grads, lr.max(2e-4), 4.0);

        avg_loss = if step == 0 { loss_val } else { 0.95 * avg_loss + 0.05 * loss_val };
        avg_perm = if step == 0 { perm_val } else { 0.95 * avg_perm + 0.05 * perm_val };

        if (step + 1) % 100 == 0 || step + 1 == train_cfg.steps {
            eprintln!(
                "[train {}/{}] loss={:.4} perm_match={:.3}",
                step + 1,
                train_cfg.steps,
                avg_loss,
                avg_perm
            );
        }
    }

    model
}

fn train_single_pass(
    model: &PhisModel,
    mem: &mut MatrixMemory,
    win: &PerceptionWindow,
    acc_grads: &mut [Vec<f32>],
    do_backward: bool,
) -> (f32, f32) {
    let mut tape = Tape::new();
    let len = win.len;
    let mut eq_var = tape.input(len, len, win.eq_matrix.clone());
    let mut depth_h = Vec::with_capacity(model.cfg.reflex_depth);
    let mut ws_vars = Vec::with_capacity(model.cfg.reflex_depth);

    for d in 0..model.cfg.reflex_depth {
        let (h_var, next_ws, gate_var) =
            model.obs.forward(&mut tape, &model.store, eq_var, len, model.cfg.d_model);
        let gates = tape.data(gate_var).to_vec();
        if d == 0 {
            mem.write_online(len, &win.slots, &gates, 0.85);
        } else {
            let ws_data = tape.data(next_ws).to_vec();
            mem.write_online(len, &ws_data, &gates, 0.10);
        }
        depth_h.push(h_var);
        ws_vars.push(next_ws);
        eq_var = tape.matmul_nt(next_ws, next_ws);
    }

    let ref_ops = mem.referential_ops(len);
    let z_var = model
        .conclude
        .forward(&mut tape, &model.store, &depth_h, &ref_ops.summary, len);
    let (y_hat, _) = model.mold.rollout(
        &mut tape,
        &model.store,
        z_var,
        &ref_ops,
        len,
        model.cfg.cap_width,
        model.cfg.d_state,
        false,
    );

    let e_hat = tape.matmul_nt(y_hat, y_hat);
    let l_mse = tape.mse(e_hat, win.eq_matrix.clone());
    let l_bce = tape.bce_prob(e_hat, win.eq_matrix.clone());
    let mut total_loss = tape.add(l_mse, tape.scale(l_bce, 0.15));

    // Anti-effondrement de l'espace de travail réflexif (préserve la richesse des hypothèses)
    for &ws in &ws_vars {
        let mean_col = tape.mean_rows(ws);
        let collapse_pen = tape.sum_all(tape.mul(mean_col, mean_col));
        total_loss = tape.add(total_loss, tape.scale(collapse_pen, 0.08));
    }

    // Cohérence méta-relationnelle abstraite : ObsNet(Moule) ≈ ObsNet(Effet)
    let (_, ws_mold, _) = model.obs.forward(&mut tape, &model.store, e_hat, len, model.cfg.d_model);
    let eq_meta_mold = tape.matmul_nt(ws_mold, ws_mold);
    let eq_meta_eff_target = tape.data(tape.matmul_nt(ws_vars[0], ws_vars[0])).to_vec();
    let l_meta = tape.mse(eq_meta_mold, eq_meta_eff_target);
    total_loss = tape.add(total_loss, tape.scale(l_meta, 0.25));

    let loss_val = tape.data(total_loss)[0];
    if do_backward {
        tape.backward(total_loss);
        tape.accumulate_param_grads(acc_grads);
    }

    let z_vec = tape.data(z_var).to_vec();
    let fake_bytes: Vec<u8> = win.canon_ids.iter().map(|&c| (c % 256) as u8).collect();
    let (metrics, _, _) = verify_mold(model, &z_vec, &ref_ops, &fake_bytes, win.width_overflow);
    let _ = canonicalize_bytes(&fake_bytes);

    (loss_val, metrics.perm_score)
}