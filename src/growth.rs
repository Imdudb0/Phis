use crate::mat::Mat;
use crate::ram::{Load, Ram};
use crate::tape::{Tape, Var};
use crate::theta::GrowP;
#[derive(Clone, Copy, Debug)]
pub struct Growth {
    pub summary: Var,
    pub step: (usize, usize),
}
pub fn max_iterations(view: usize) -> usize {
    2 * view.max(1).next_power_of_two().trailing_zeros() as usize + 5
}
pub fn increment(size: usize, cap: usize) -> usize {
    size.max(1).min(cap.saturating_sub(size))
}
/// u = s·w + b + failed·softplus(α), à l'exécution comme dans L_grow.
pub fn signal(t: &Tape, summaries: Var, w: Var, b: Var, alpha: Var, failed: Var) -> Var {
    t.add(t.affine(summaries, w, b), t.scale_by(failed, t.softplus(alpha)))
}
#[allow(clippy::too_many_arguments)]
pub fn grow(
    t: &Tape,
    p: &GrowP<Var>,
    summary: Var,
    (r, c): (usize, usize),
    failed: bool,
    force: bool,
    cap_max: usize,
    ram: &Ram,
    load: Load,
    rem: u64,
) -> Growth {
    let flag = t.constant(Mat::scalar(if failed { 1.0 } else { 0.0 }));
    let open = |w: Var, b: Var, alpha: Var, size: usize| {
        size == 0 || force || t.item(signal(t, summary, w, b, alpha, flag)) > 0.0
    };
    let dr = if open(p.w_gr, p.b_gr, p.alpha_gr, r) {
        increment(r, load.view.min(cap_max))
    } else {
        0
    };
    let dc = if open(p.w_gc, p.b_gc, p.alpha_gc, c) {
        increment(c, load.view.saturating_sub(1).min(cap_max))
    } else {
        0
    };
    Growth { summary, step: ram.growth((r, c), (dr, dc), load, rem) }
}