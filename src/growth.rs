use crate::ram::{Load, Ram};
use crate::tape::{Tape, Var};
use crate::theta::GrowP;

#[derive(Clone, Copy, Debug)]
pub struct Growth {
    pub u_r: Var,
    pub u_c: Var,
    pub step: (usize, usize),
}

/// G_max(s) = 2⌈log₂ max(1, s)⌉ + 5 (Thm 3.1(2)).
pub fn max_iterations(view: usize) -> usize {
    2 * view.max(1).next_power_of_two().trailing_zeros() as usize + 5
}

/// 0 → 1 puis doublement, borné par le plafond.
pub fn increment(size: usize, cap: usize) -> usize {
    size.max(1).min(cap.saturating_sub(size))
}

/// `rem` = B_RAM − β_obs − β_snap − β_best ; `force` = exploration d'échauffement (§3.2.3).
pub fn grow(
    t: &Tape,
    p: &GrowP<Var>,
    summary: Var,
    (r, c): (usize, usize),
    failed: bool,
    force: bool,
    ram: &Ram,
    load: Load,
    rem: u64,
) -> Growth {
    let signal = |w: Var, b: Var, alpha: Var| {
        let u = t.affine(summary, w, b);
        if failed { t.add(u, t.softplus(alpha)) } else { u }
    };
    let u_r = signal(p.w_gr, p.b_gr, p.alpha_gr);
    let u_c = signal(p.w_gc, p.b_gc, p.alpha_gc);
    let open = |u: Var| failed || force || t.item(u) > 0.0;
    // Plafonds pris sur la vue sondée seule (§3.0(1)).
    let dr = if open(u_r) { increment(r, load.view) } else { 0 };
    let dc = if open(u_c) { increment(c, load.view.saturating_sub(1)) } else { 0 };
    Growth { u_r, u_c, step: ram.growth((r, c), (dr, dc), load, rem) }
}