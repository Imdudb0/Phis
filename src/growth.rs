use crate::ram::{Load, Ram};
use crate::tape::{Tape, Var};
use crate::theta::GrowP;
#[derive(Clone, Copy, Debug)]
pub struct Growth {
    pub u_r: Var,
    pub u_c: Var,
    pub step: (usize, usize),
}
pub fn max_iterations(view: usize) -> usize {
    2 * view.max(1).next_power_of_two().trailing_zeros() as usize + 5
}
pub fn increment(size: usize, cap: usize) -> usize {
    size.max(1).min(cap.saturating_sub(size))
}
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
    let open = |u: Var, size: usize| size == 0 || force || t.item(u) > 0.0;
    let dr = if open(u_r, r) { increment(r, load.view) } else { 0 };
    let dc = if open(u_c, c) { increment(c, load.view.saturating_sub(1)) } else { 0 };
    Growth { u_r, u_c, step: ram.growth((r, c), (dr, dc), load, rem) }
}