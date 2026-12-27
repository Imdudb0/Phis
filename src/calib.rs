use crate::Rng;
use crate::moule::Clause;
use crate::search::{Found, abduce};
use crate::theta::Theta;

#[derive(Clone, Copy)]
pub struct Cfg {
    pub b0: u32,
    pub b1: u32,
    pub alpha_inv: u32,
    pub seed: u64,
}

pub fn consistent(moule: &[Clause], x: &[u32]) -> bool {
    moule.iter().all(|c| c.edges(x.len(), |i, j| x[i] == x[j]))
}

/// B0·s_h(u) − Σ s_h(U'_i), en entiers exacts.
fn statistic(h: &Found, refs: &[Vec<u32>]) -> u64 {
    let misses = refs.iter().filter(|r| !consistent(&h.moule, r)).count();
    (h.df * misses) as u64
}

/// M1 : F entier (θ compris) est relancé sur chaque permutation.
pub fn accept(theta: &Theta, cfg: &Cfg, x: &[u32], found: &Found) -> bool {
    let Some(allowed) = ((cfg.b1 + 1) / cfg.alpha_inv).checked_sub(1) else {
        return false;
    };
    let mut rng = Rng(cfg.seed);
    let mut u = x.to_vec();
    let refs: Vec<Vec<u32>> = (0..cfg.b0)
        .map(|_| {
            rng.shuffle(&mut u);
            u.clone()
        })
        .collect();
    let t0 = statistic(found, &refs);
    if t0 == 0 {
        return false;
    }
    let mut exceed = 0;
    for _ in 0..cfg.b1 {
        rng.shuffle(&mut u);
        if statistic(&abduce(theta, &u), &refs) >= t0 {
            exceed += 1;
            if exceed > allowed {
                return false;
            }
        }
    }
    true
}