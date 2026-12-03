mod grounding;
mod iit;
mod projection;
mod ptgrs;
mod researcher;
mod train;

use grounding::{compute_continuous_grounding, f_sat};
use iit::{evaluate_graph, make_bloc_baseline, make_pavage_baseline};
use ptgrs::{zero_shot_episodes, Episode, PtgrsConfig, Rng};
use researcher::{rollout, ResearcherParams, NUM_PARAMS, PARAM_NAMES};
use train::{train_on_blind_ptgrs, TrainConfig};

fn inspect_zero_shot_episode(
    ep: &Episode,
    init_p: &ResearcherParams,
    trained_p: &ResearcherParams,
    steps: usize,
) -> (f64, f64, f64, f64) {
    let (st_init, _) = rollout(init_p, ep, steps);
    let (st_tr, _) = rollout(trained_p, ep, steps);

    let g_init = &st_init[steps].graph;
    let g_tr = &st_tr[steps].graph;

    let r_init = evaluate_graph(g_init, ep);
    let r_tr = evaluate_graph(g_tr, ep);
    let r_pv = evaluate_graph(&make_pavage_baseline(g_tr), ep);
    let r_bl = evaluate_graph(&make_bloc_baseline(g_tr), ep);

    println!("--------------------------------------------------------------------------------------------------------");
    println!("ZERO-SHOT : {} (L={} octets, M={} nœuds)", ep.name, ep.bytes.len(), g_tr.nodes.len());
    println!(
        "{:<18} | {:>5} | {:>5} | {:>6} | {:>6} | {:>7} | {:<5} | {:>5} | {:>9} | {:>6}",
        "Modele", "V", "G_E+", "phi_s~", "Phi2,2", "phi_shp", "T*", "R_rel", "J_v2", "r_fork"
    );
    for (label, rep) in [
        ("F_Theta (init)", &r_init),
        ("F_Theta (trained)", &r_tr),
        ("Baseline pavage", &r_pv),
        ("Baseline bloc", &r_bl),
    ] {
        println!(
            "{:<18} | {:>5.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>7.4} | {:<5} | {:>5.3} | {:>+9.4} | {:>6.3}",
            label,
            rep.veracity,
            rep.gen_excess,
            rep.phi_s_norm,
            rep.phi_2_2,
            rep.phi_sharp,
            rep.worst_transform,
            rep.r_rel,
            rep.j_v2,
            rep.max_r_fork
        );
    }

    // Trajectoire t = 0 -> T du chercheur entraîné
    let traj_pts = [0usize, 3, 6, 9, steps];
    print!("Trajectoire J_v2(t) [trained] : ");
    for (idx, &t) in traj_pts.iter().enumerate() {
        let rt = evaluate_graph(&st_tr[t].graph, ep);
        if idx > 0 {
            print!(" -> ");
        }
        print!("t={}: {:+.4} (R={:.2})", t, rt.j_v2, rt.r_rel);
    }
    println!();

    // Inspection post-hoc des compositions latentes découvertes par F_Theta (sans supervision)
    let gr = compute_continuous_grounding(g_tr, ep);
    let mut lat_summary: Vec<String> = Vec::new();
    for (i, node) in g_tr.nodes.iter().enumerate() {
        if node.is_obs {
            continue;
        }
        let cnt = gr.spans[i].l1_norm();
        if cnt < 0.5 {
            continue;
        }
        // Trouve un span représentatif ancré par ce latent
        let mut sample_span: Option<(usize, usize)> = None;
        for a in 0..ep.bytes.len() {
            for b in a..ep.bytes.len() {
                if gr.spans[i].get(a, b) > 0.5 {
                    sample_span = Some((a, b));
                    break;
                }
            }
            if sample_span.is_some() {
                break;
            }
        }
        let s_txt = match sample_span {
            Some((a, b)) => String::from_utf8_lossy(&ep.bytes[a..=b]).to_string(),
            None => "?".to_string(),
        };
        let deg_in = (0..g_tr.nodes.len())
            .filter(|&c| c != i && f_sat(g_tr.k[i][c]) > 0.3)
            .count();
        lat_summary.push(format!(
            "{}[\"{}\" x{:.1}, deg={}, b={:+.2}]",
            node.name, s_txt, cnt, deg_in, g_tr.b[i]
        ));
    }
    println!(
        "Latents ancres decouverts     : {}",
        if lat_summary.is_empty() {
            "(aucun)".to_string()
        } else {
            lat_summary.join(", ")
        }
    );

    (r_init.j_v2, r_tr.j_v2, r_pv.j_v2, r_bl.j_v2)
}

fn main() {
    let ptgrs_cfg = PtgrsConfig::default();
    let train_cfg = TrainConfig::default();
    let seed = 0x5048_4953_4841_5250u64;

    // Copie exacte de Theta_0 avant entraînement pour comparaison directe
    let mut init_rng = Rng::new(seed);
    let init_params = ResearcherParams::init_weak(&mut init_rng);

    let outcome = train_on_blind_ptgrs(&ptgrs_cfg, &train_cfg, seed, true);

    println!("\n--- Parametres appris Theta* (26 scalaires equivariants, avant -> apres) ---");
    for i in 0..NUM_PARAMS {
        let d = outcome.best_params.w[i] - init_params.w[i];
        print!(
            "{:<13}: {:+.3} -> {:+.3} ({:+.3})   ",
            PARAM_NAMES[i], init_params.w[i], outcome.best_params.w[i], d
        );
        if (i + 1) % 3 == 0 || i + 1 == NUM_PARAMS {
            println!();
        }
    }

    println!("\n========================================================================================================");
    println!("EVALUATION ZERO-SHOT POST-HOC (JAMAIS VUS A L'ENTRAINEMENT) — F_Theta* gele");
    println!("========================================================================================================");

    let zs_eps = zero_shot_episodes();
    let mut pass_count = 0usize;
    for ep in &zs_eps {
        let (_j0, j_tr, j_pv, j_bl) =
            inspect_zero_shot_episode(ep, &init_params, &outcome.best_params, train_cfg.steps);
        if j_tr > j_pv && j_tr > j_bl && j_tr > 0.0 {
            pass_count += 1;
        }
    }

    println!("========================================================================================================");
    println!(
        "BILAN ZERO-SHOT F_Theta* : {}/{} episodes battent pavage & bloc avec J_v2 > 0 (Val PTGRS : {:+.4} -> {:+.4})",
        pass_count,
        zs_eps.len(),
        outcome.init_val.mean_j,
        outcome.best_val.mean_j
    );
    
    projection::run_zero_shot_projection_suite(&outcome.best_params, train_cfg.steps);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grounding::{CausalGraph, Node, SpanMatrix};
    use crate::iit::evaluate_graph_with_danskin_grad;
    use crate::ptgrs::permute_episode;
    use crate::researcher::{init_researcher_state, step_backward, step_forward};

    fn make_grounded_seq_graph(ep: &Episode) -> CausalGraph {
        let l = ep.bytes.len();
        let make_obs = |name: &str, pat: &[u8]| {
            let mut s = SpanMatrix::zeros(l);
            for i in 0..=l - pat.len() {
                if &ep.bytes[i..i + pat.len()] == pat {
                    s.set(i, i + pat.len() - 1, 1.0);
                }
            }
            Node {
                name: name.to_string(),
                is_obs: true,
                s_init: s,
            }
        };
        let make_lat = |name: &str| Node {
            name: name.to_string(),
            is_obs: false,
            s_init: SpanMatrix::zeros(l),
        };
        let mut g = CausalGraph::new(vec![
            make_obs("a", b"a"),
            make_obs("b", b"b"),
            make_obs("c", b"c"),
            make_obs("d", b"d"),
            make_lat("h_ab"),
            make_lat("h_cd"),
            make_lat("h_S"),
        ]);
        let mut bidir = |g: &mut CausalGraph, a: usize, b: usize, w1: f64, w2: f64| {
            g.k[b][a] = w1;
            g.k[a][b] = w2;
        };
        bidir(&mut g, 0, 1, 1.8, 1.3);
        bidir(&mut g, 1, 2, 1.8, 1.3);
        bidir(&mut g, 2, 3, 1.8, 1.3);
        g.b[4] = -3.4;
        bidir(&mut g, 0, 4, 2.2, 1.7);
        bidir(&mut g, 1, 4, 2.2, 1.7);
        g.b[5] = -3.4;
        bidir(&mut g, 2, 5, 2.2, 1.7);
        bidir(&mut g, 3, 5, 2.2, 1.7);
        g.b[6] = -3.2;
        bidir(&mut g, 4, 6, 2.3, 1.8);
        bidir(&mut g, 5, 6, 2.3, 1.8);
        g
    }

    #[test]
    fn danskin_grad_matches_finite_differences() {
        let ep = &zero_shot_episodes()[0]; // PTGRS-Seq
        let g = make_grounded_seq_graph(ep);
        let (_rep, grad) = evaluate_graph_with_danskin_grad(&g, ep);
        let h = 1e-5;

        // Vérifie plusieurs poids K (excitateurs saturés où spans/tau sont localement constants)
        let k_probes = [(1, 2), (2, 1), (4, 1), (1, 4), (6, 4), (4, 6), (5, 2)];
        for &(i, j) in &k_probes {
            let mut gp = g.clone();
            let mut gm = g.clone();
            gp.k[i][j] += h;
            gm.k[i][j] -= h;
            let fd = (evaluate_graph(&gp, ep).j_v2 - evaluate_graph(&gm, ep).j_v2) / (2.0 * h);
            let an = grad.d_k[i][j];
            let err = (fd - an).abs();
            assert!(
                err < 1e-4 + 1e-2 * fd.abs(),
                "Danskin dK[{}][{}] mismatch : analytique={:.6}, fd={:.6}, err={:.6}",
                i,
                j,
                an,
                fd,
                err
            );
        }

        // Vérifie les 3 biais latents b_H
        for &hi in &[4usize, 5, 6] {
            let mut gp = g.clone();
            let mut gm = g.clone();
            gp.b[hi] += h;
            gm.b[hi] -= h;
            let fd = (evaluate_graph(&gp, ep).j_v2 - evaluate_graph(&gm, ep).j_v2) / (2.0 * h);
            let an = grad.d_b[hi];
            let err = (fd - an).abs();
            assert!(
                err < 1e-4 + 1e-2 * fd.abs(),
                "Danskin db[{}] mismatch : analytique={:.6}, fd={:.6}, err={:.6}",
                hi,
                an,
                fd,
                err
            );
        }
    }

    #[test]
    fn bptt_one_step_matches_finite_differences_on_all_26_params() {
        let ep = &zero_shot_episodes()[0];
        let mut rng = Rng::new(999);
        let params = ResearcherParams::init_weak(&mut rng);
        // Prend l'état après 2 pas pour avoir des K, b, u non nuls et tester toutes les branches
        let (states, _) = rollout(&params, ep, 2);
        let st = &states[2];
        let m = st.graph.nodes.len();

        let (next, cache) = step_forward(&params, st, ep);
        let loss_of = |s: &researcher::ResearcherState| -> f64 {
            let mut acc = 0.0;
            for i in 0..m {
                acc += 0.5 * s.graph.b[i] * s.graph.b[i];
                for j in 0..m {
                    acc += 0.5 * s.graph.k[i][j] * s.graph.k[i][j] + 0.5 * s.u[i][j] * s.u[i][j];
                }
            }
            acc
        };

        let (_, _, _, an_dw) = step_backward(&params, &cache, &next.graph.k, &next.graph.b, &next.u);
        let h = 1e-6;
        for p in 0..NUM_PARAMS {
            let mut pp = params.clone();
            let mut pm = params.clone();
            pp.w[p] += h;
            pm.w[p] -= h;
            let (np, _) = step_forward(&pp, st, ep);
            let (nm, _) = step_forward(&pm, st, ep);
            let fd = (loss_of(&np) - loss_of(&nm)) / (2.0 * h);
            let err = (fd - an_dw[p]).abs();
            assert!(
                err < 1e-5 + 1e-4 * fd.abs(),
                "BPTT 1-step mismatch sur {} : analytique={:.7}, fd={:.7}, err={:.7}",
                PARAM_NAMES[p],
                an_dw[p],
                fd,
                err
            );
        }
    }

    #[test]
    fn strict_byte_permutation_invariance_end_to_end() {
        let mut rng = Rng::new(777);
        let params = ResearcherParams::init_weak(&mut rng);
        let mut perm = [0u8; 256];
        for b in 0..256usize {
            perm[b] = ((b * 179 + 43) & 0xFF) as u8;
        }

        for ep in zero_shot_episodes() {
            let ep_p = permute_episode(&ep, &perm);
            let st0 = init_researcher_state(&ep);
            let st0_p = init_researcher_state(&ep_p);
            assert_eq!(st0.graph.nodes.len(), st0_p.graph.nodes.len());

            let (tr1, _) = rollout(&params, &ep, 8);
            let (tr2, _) = rollout(&params, &ep_p, 8);
            let r1 = evaluate_graph(&tr1[8].graph, &ep);
            let r2 = evaluate_graph(&tr2[8].graph, &ep_p);
            assert!(
                (r1.j_v2 - r2.j_v2).abs() < 1e-11
                    && (r1.veracity - r2.veracity).abs() < 1e-11
                    && (r1.r_rel - r2.r_rel).abs() < 1e-11,
                "Violation d'invariance d'alphabet sur {} : {:.8} vs {:.8}",
                ep.name,
                r1.j_v2,
                r2.j_v2
            );
        }
    }

    #[test]
    fn short_blind_ptgrs_training_is_finite_and_beats_baselines() {
        let ptgrs_cfg = PtgrsConfig::default();
        let mut train_cfg = TrainConfig::default();
        train_cfg.epochs = 12;
        train_cfg.val_size = 6;
        let out = train_on_blind_ptgrs(&ptgrs_cfg, &train_cfg, 12345, false);
        assert!(out.best_val.mean_j.is_finite());
        assert!(
            out.best_val.mean_j > out.best_val.mean_pavage_j
                && out.best_val.mean_j > out.best_val.mean_bloc_j,
            "F_Theta doit battre pavage ({:+.4}) et bloc ({:+.4}) : obtenu {:+.4}",
            out.best_val.mean_pavage_j,
            out.best_val.mean_bloc_j,
            out.best_val.mean_j
        );
    }

        #[test]
    fn projection_unfolding_is_strictly_byte_equivariant() {
        let mut rng = Rng::new(777);
        let params = ResearcherParams::init_weak(&mut rng);
        let mut perm = [0u8; 256];
        for b in 0..256usize {
            perm[b] = ((b * 179 + 43) & 0xFF) as u8;
        }

        for case in projection::projection_zero_shot_cases() {
            let ep_p = permute_episode(&case.episode, &perm);
            let u1 = projection::unfold_projection(&params, &case.episode, 12)
                .expect("unfold_projection a échoué sur l'épisode original");
            let u2 = projection::unfold_projection(&params, &ep_p, 12)
                .expect("unfold_projection a échoué sur l'épisode permuté");

            let expected_y_perm: Vec<u8> = u1.y_bytes.iter().map(|&b| perm[b as usize]).collect();
            assert_eq!(
                u2.y_bytes, expected_y_perm,
                "Violation d'équivariance bit-à-bit du dépliement Y sur {}",
                case.episode.name
            );

            let r1 = u1.ctx.evaluate_candidate(&u1.y_bytes);
            let r2 = u2.ctx.evaluate_candidate(&u2.y_bytes);
            assert!(
                (r1.p_gain - r2.p_gain).abs() < 1e-11,
                "Violation d'invariance P_proj sur {} : {:.8} vs {:.8}",
                case.episode.name,
                r1.p_gain,
                r2.p_gain
            );
        }
    }

    #[test]
    fn projection_zero_shot_beats_copy_ngram_and_fakes() {
        let ptgrs_cfg = PtgrsConfig::default();
        let mut train_cfg = TrainConfig::default();
        train_cfg.epochs = 12;
        train_cfg.val_size = 6;
        let out = train_on_blind_ptgrs(&ptgrs_cfg, &train_cfg, 12345, false);

        for case in projection::projection_zero_shot_cases() {
            let u = projection::unfold_projection(&out.best_params, &case.episode, train_cfg.steps)
                .expect("Dépliement None");
            let r_model = u.ctx.evaluate_candidate(&u.y_bytes);
            assert!(
                r_model.p_gain > 1e-2,
                "Gain nul sur {} : {:+.4}",
                case.episode.name,
                r_model.p_gain
            );
            for (rname, rbytes) in &case.rivals {
                let rr = u.ctx.evaluate_candidate(rbytes);
                assert!(
                    r_model.p_gain > rr.p_gain,
                    "Faille sur {} : Y_F_Theta* ({:+.4}) <= {} ({:+.4})",
                    case.episode.name,
                    r_model.p_gain,
                    rname,
                    rr.p_gain
                );
            }
        }
    }
}