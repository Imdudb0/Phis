//! Entraînement (training-only, §10) : REINFORCE, fenêtre tronquée (P13),
//! replay buffer = rollback scopé entraînement (§10.2). À l'inférence : aucun rollback.

use crate::agent::{run_episode, AgentCfg, NetKind};
use crate::policy::Policy;
use crate::rng::Rng;
use crate::streams::curriculum;

#[derive(Clone, Copy)]
pub struct TrainCfg {
    pub episodes: usize,
    pub seed: u64,
    pub lr: f64,
    pub chunk: usize,
    pub nmax: usize,
    pub replay_prob: f64,
    pub window: usize,
    pub verify_budget: u64,
    pub cert_budget: u64,
    pub ram_limit: usize,
    pub buffer_cap: usize,
}

impl Default for TrainCfg {
    fn default() -> Self {
        TrainCfg {
            episodes: 240, seed: 7, lr: 0.03, chunk: 2, nmax: 32,
            replay_prob: 0.3, window: 64,
            verify_budget: 200_000, cert_budget: 200_000,
            ram_limit: 1 << 20, buffer_cap: 64,
        }
    }
}

pub struct TrainReport {
    pub episodes: usize,
    pub mean_reward_first: f64,
    pub mean_reward_last: f64,
    pub witness_total: usize,
    pub free_total: usize,
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

pub fn train(cfg: &TrainCfg) -> (Policy, TrainReport) {
    let mut rng = Rng::new(cfg.seed);
    let mut pol = Policy::new(&mut rng);
    let mut buffer: Vec<Vec<u8>> = Vec::new();
    let mut rewards: Vec<f64> = Vec::new();
    let mut witness_total = 0usize;
    let mut free_total = 0usize;

    for ep in 0..cfg.episodes {
        // Curriculum court→long (§10.9).
        let n = 6 + (ep * (cfg.nmax.saturating_sub(6))) / cfg.episodes.max(1);
        let stream: Vec<u8> = if !buffer.is_empty() && rng.unit() < cfg.replay_prob {
            let i = rng.below(buffer.len());
            buffer[i].clone() // rollback = rejeu du flux à révision (P13)
        } else {
            curriculum(ep, n, &mut rng).1
        };

        let acfg = AgentCfg {
            ram_limit: cfg.ram_limit, verify_budget: cfg.verify_budget,
            cert_budget: cfg.cert_budget, chunk: cfg.chunk,
        };
        let out = run_episode(&pol, &stream, &mut rng, &acfg, false, true);

        let ae = out.reward - pol.baseline_emit;
        let ab = out.reward - pol.baseline_build;
        let mut ge = pol.emit.zeros_grad();
        let mut gb = pol.build.zeros_grad();
        let start = out.decisions.len().saturating_sub(cfg.window); // troncature P13
        for d in &out.decisions[start..] {
            match d.net {
                NetKind::Emit => { for i in 0..ge.len() { ge[i] += ae * d.g[i]; } }
                NetKind::Build => { for i in 0..gb.len() { gb[i] += ab * d.g[i]; } }
            }
        }
        pol.emit.apply(&ge, cfg.lr);
        pol.build.apply(&gb, cfg.lr);
        pol.baseline_emit += 0.05 * ae;
        pol.baseline_build += 0.05 * ab;

        if out.witness_revisions > 0 {
            buffer.push(stream);
            if buffer.len() > cfg.buffer_cap { buffer.remove(0); }
        }
        witness_total += out.witness_revisions;
        free_total += out.free_revisions;
        rewards.push(out.reward);
    }

    let q = (rewards.len() / 4).max(1);
    let report = TrainReport {
        episodes: cfg.episodes,
        mean_reward_first: mean(&rewards[..q]),
        mean_reward_last: mean(&rewards[rewards.len() - q..]),
        witness_total, free_total,
    };
    (pol, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_smoke_sans_nan() {
        let cfg = TrainCfg { episodes: 16, nmax: 12, ..TrainCfg::default() };
        let (pol, rep) = train(&cfg);
        assert_eq!(rep.episodes, 16);
        assert!(pol.emit.w1.iter().all(|x| x.is_finite()));
        assert!(pol.build.w2.iter().all(|x| x.is_finite()));
        assert!(rep.mean_reward_last.is_finite());
        // Honnêteté : on n'asserte PAS la compétence ici (§0 : à mesurer).
    }
}