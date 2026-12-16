use crate::abductor::PhisharpAgent;
use crate::memory::RelationalView;
use crate::tensor::Rng;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub learning_rate: f64,
    pub diversity_weight: f64,
    pub seed: u64,
    pub log_every: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 450,
            learning_rate: 2.5e-3,
            diversity_weight: 0.015,
            seed: 2026_04_19,
            log_every: 50,
        }
    }
}

/// Génère des flux d'octets structurellement arbitraires puis applique systématiquement
/// une permutation bijective aléatoire pi in Sigma_256 afin que l'agent n'apprenne
/// AUCUN contenu spécifique, mais uniquement la procédure universelle d'abduction.
fn sample_universal_effect(rng: &mut Rng, max_len: usize) -> Vec<u8> {
    let min_len = 6usize;
    let upper = max_len.max(min_len + 1);
    let len = min_len + rng.index_below(upper - min_len + 1);
    let regime = rng.index_below(7);
    let mut raw = Vec::with_capacity(len);

    match regime {
        // Régime 0 : Cycle périodique d'ordre p
        0 => {
            let period = 2 + rng.index_below(7);
            let motif: Vec<u8> = (0..period).map(|_| rng.index_below(256) as u8).collect();
            for i in 0..len {
                raw.push(motif[i % period]);
            }
        }
        // Régime 1 : Symétrie miroir / palindromique hiérarchique
        1 => {
            let half = (len + 1) / 2;
            let left: Vec<u8> = (0..half).map(|_| rng.index_below(48) as u8).collect();
            for i in 0..len {
                let idx = if i < half { i } else { len - 1 - i };
                raw.push(left[idx]);
            }
        }
        // Régime 2 : Alternance de blocs causaux avec délimiteurs
        2 => {
            let delim = rng.index_below(256) as u8;
            let a = rng.index_below(256) as u8;
            let b = rng.index_below(256) as u8;
            let block_len = 2 + rng.index_below(4);
            let mut idx = 0usize;
            let mut toggle = false;
            while raw.len() < len {
                if idx > 0 && idx % block_len == 0 {
                    raw.push(delim);
                    toggle = !toggle;
                } else {
                    raw.push(if toggle { a } else { b });
                }
                idx += 1;
            }
        }
        // Régime 3 : Progression affine modulaire sur petit alphabet
        3 => {
            let m = (3 + rng.index_below(13)) as u8;
            let mut cur = rng.index_below(m as usize) as u8;
            let step = (1 + rng.index_below((m - 1) as usize)) as u8;
            for _ in 0..len {
                raw.push(cur);
                cur = cur.wrapping_add(step) % m;
            }
        }
        // Régime 4 : Chaîne déterministe de transitions d'états (automate fini)
        4 => {
            let states = 3 + rng.index_below(6);
            let mut next_state = vec![0usize; states];
            for s in 0..states {
                next_state[s] = (s + 1 + rng.index_below(states - 1)) % states;
            }
            let mut s = rng.index_below(states);
            for _ in 0..len {
                raw.push(s as u8);
                s = next_state[s];
            }
        }
        // Régime 5 : Composition multi-échelle (motif imbriqué A B A C A B A)
        5 => {
            let sym_a = rng.index_below(256) as u8;
            let sym_b = rng.index_below(256) as u8;
            let sym_c = rng.index_below(256) as u8;
            let pattern = [sym_a, sym_b, sym_a, sym_c, sym_a, sym_b, sym_a, sym_c];
            for i in 0..len {
                raw.push(pattern[i % pattern.len()]);
            }
        }
        // Régime 6 : Flux entropique sans répétition régulière (test d'absence de sur-ajustement)
        _ => {
            let card = 4 + rng.index_below(28);
            for _ in 0..len {
                raw.push(rng.index_below(card) as u8);
            }
        }
    }

    // Application systématique d'une permutation bijective aléatoire pi in Sigma_256
    let mut perm = [0u8; 256];
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = i as u8;
    }
    rng.shuffle(&mut perm);
    for byte in &mut raw {
        *byte = perm[*byte as usize];
    }
    raw
}

/// Entraîne l'agent Phisharp à la procédure pure d'abduction :
/// - Observation d'hypothèses H^(1)
/// - Réflexivité sur l'espace de travail -> méta-hypothèses H^(2)
/// - Synthèse de conclusion causale
/// - Vérification par projection référentielle de Moule sur la mémoire matricielle en ligne
/// - Élargissement progressif de la perception lorsque len > L_m.
pub fn train_abductive_procedure(agent: &mut PhisharpAgent, cfg: &TrainConfig) {
    let mut rng = Rng::new(cfg.seed);
    let cap_len = agent.memory.capacity_len;
    let mut ema_regen = 0.25f64;
    let mut ema_div = 0.0f64;

    for step in 1..=cfg.steps {
        agent.zero_grad();
        agent.memory.reset_online_state();

        // Alternance entre perceptions tenant d'un coup (len <= L_m)
        // et perceptions s'élargissant au-delà de L_m (jusqu'à 2 * L_m).
        let max_sample_len = if step % 3 == 0 {
            cap_len * 2
        } else {
            cap_len
        };
        let stream = sample_universal_effect(&mut rng, max_sample_len);

        let mut windows: Vec<(usize, usize)> = Vec::new();
        if stream.len() <= cap_len {
            windows.push((0, stream.len()));
        } else {
            let stride = (cap_len / 2).max(1);
            let mut s = 0usize;
            while s < stream.len() {
                let e = (s + cap_len).min(stream.len());
                windows.push((s, e));
                if e == stream.len() {
                    break;
                }
                s += stride;
            }
        }

        let num_w = windows.len() as f64;
        let mut step_regen_loss = 0.0;
        let mut step_div_loss = 0.0;

        for &(s, e) in &windows {
            let view = RelationalView::from_bytes(&stream[s..e]);
            let trace = agent.forward_step(&view, 0.72, 0.45);
            let (l_reg, l_div) = agent.backward_step(&view, &trace, cfg.diversity_weight);
            step_regen_loss += l_reg / num_w;
            step_div_loss += l_div / num_w;
        }

        // Décroissance cosinus douce du taux d'apprentissage
        let progress = (step as f64) / (cfg.steps.max(1) as f64);
        let lr = cfg.learning_rate * (0.15 + 0.85 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()));
        agent.step_adamw(lr, step);

        ema_regen = 0.92 * ema_regen + 0.08 * step_regen_loss;
        ema_div = 0.92 * ema_div + 0.08 * step_div_loss;

        if cfg.log_every > 0 && (step == 1 || step % cfg.log_every == 0 || step == cfg.steps) {
            eprintln!(
                "[train {:>4}/{}] mold_regen_mse={:.6} (ema={:.6}) | hyp_div={:.6} | lr={:.2e}",
                step, cfg.steps, step_regen_loss, ema_regen, ema_div, lr
            );
        }
    }

    // Calibration automatique du seuil de vérification de Moule sur un lot de validation
    let mut val_mses = Vec::with_capacity(32);
    for _ in 0..32 {
        agent.memory.reset_online_state();
        let stream = sample_universal_effect(&mut rng, cap_len);
        let view = RelationalView::from_bytes(&stream);
        let trace = agent.forward_step(&view, 0.72, 0.45);
        val_mses.push(trace.regen_g.mse_to(&view.target_meta_relation()));
    }
    val_mses.sort_by(|a, b| a.total_cmp(b));
    let p90 = val_mses[(val_mses.len() * 9) / 10];
    agent.mold_threshold = (p90 * 1.35).clamp(0.015, 0.085);
    agent.memory.reset_online_state();
}
