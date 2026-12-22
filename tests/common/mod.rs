//! Outils partagés par les tests d'adjoints.

use phisharp::mat::{Mat, Real};
use phisharp::tape::{Tape, Var};

const WIDE: bool = std::mem::size_of::<Real>() == 8;
const STEP: Real = if WIDE { 1e-6 } else { 1e-2 };
const TOL: Real = if WIDE { 1e-6 } else { 2e-2 };

/// Perte scalaire Σ w ⊙ y à poids fixes.
pub fn weigh(t: &Tape, y: Var) -> Var {
    let (r, c) = t.shape(y);
    let w = Mat::from_fn(r, c, |i, j| ((1 + 7 * i + 3 * j) as Real).sin());
    t.sum(t.mul(y, t.constant(w)))
}

/// Adjoint de Σ w ⊙ f(x) contre la différence centrée, entrée par entrée.
pub fn check(name: &str, inputs: &[Mat], f: impl Fn(&Tape, &[Var]) -> Var) {
    let run = |xs: &[Mat]| {
        let t = Tape::new();
        let vars: Vec<Var> = xs.iter().map(|m| t.param(m.clone())).collect();
        let loss = weigh(&t, f(&t, &vars));
        (t, vars, loss)
    };
    let (t, vars, loss) = run(inputs);
    let grads = t.backward(loss);
    for (k, x) in inputs.iter().enumerate() {
        for e in 0..x.d.len() {
            let probe = |delta: Real| {
                let mut xs = inputs.to_vec();
                xs[k].d[e] += delta;
                let (t, _, loss) = run(&xs);
                t.item(loss)
            };
            let num = (probe(STEP) - probe(-STEP)) / (2.0 * STEP);
            let ana = grads.get(vars[k]).map_or(0.0, |g| g.d[e]);
            let ok = (ana - num).abs() <= TOL * (1.0 + num.abs());
            assert!(ok, "{name} [{k}][{e}] : analytique {ana}, numérique {num}");
        }
    }
}