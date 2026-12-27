use crate::Rng;
use crate::search::{Found, LADDER, consistent};

#[derive(Clone, Copy)]
pub struct Cfg {
    pub b0: u32,
    pub b1: u32,
    pub alpha_inv: u32,
    pub seed: u64,
}

/// B0·s_h(u) − Σ s_h(U'_i), en entiers exacts.
fn statistic(h: &Found, refs: &[Vec<u32>]) -> u64 {
    let misses = refs.iter().filter(|r| !consistent(&h.moule, r)).count();
    (h.df * misses) as u64
}

/// M1 : la procédure entière `f` est relancée sur chaque permutation.
pub fn accept(cfg: &Cfg, x: &[u32], found: &Found, f: &dyn Fn(&[u32]) -> Found) -> bool {
    // α partagé entre les familles : FWER totale ≤ α (borne d'union)
    let share = cfg.alpha_inv * LADDER.len() as u32;
    let Some(allowed) = ((cfg.b1 + 1) / share).checked_sub(1) else {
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
        if statistic(&f(&u), &refs) >= t0 {
            exceed += 1;
            if exceed > allowed {
                break;
            }
        }
    }
    if std::env::var_os("SHARP_TRACE").is_some() {
        eprintln!("df={} t0={t0} dépassements={exceed}/{allowed} {:?}", found.df, found.moule);
    }
    exceed <= allowed
}