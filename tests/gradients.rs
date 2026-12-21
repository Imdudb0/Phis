//! Adjoints de la bande contre différences finies centrées.

use phisharp::mat::{Mat, Real};
use phisharp::rng::Rng;
use phisharp::tape::{Stick, Tape, Var, sigmoid};

const WIDE: bool = std::mem::size_of::<Real>() == 8;
const STEP: Real = if WIDE { 1e-6 } else { 1e-2 };
const TOL: Real = if WIDE { 1e-6 } else { 2e-2 };

/// Valeurs à au moins 0.3 de zéro, loin du pli de ReLU.
fn sample(rng: &mut Rng, r: usize, c: usize) -> Mat {
    Mat::from_fn(r, c, |_, _| {
        let v = (0.3 + rng.uniform()) as Real;
        if rng.chance(0.5) { v } else { -v }
    })
}

/// Perte scalaire Σ w ⊙ y à poids fixes.
fn weigh(t: &Tape, y: Var) -> Var {
    let (r, c) = t.shape(y);
    let w = Mat::from_fn(r, c, |i, j| ((1 + 7 * i + 3 * j) as Real).sin());
    t.sum(t.mul(y, t.constant(w)))
}

fn close(ana: Real, num: Real) -> bool {
    (ana - num).abs() <= TOL * (1.0 + num.abs())
}

fn check(name: &str, inputs: &[Mat], f: impl Fn(&Tape, &[Var]) -> Var) {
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
            assert!(close(ana, num), "{name} [{k}][{e}] : analytique {ana}, numérique {num}");
        }
    }
}

#[test]
fn products() {
    let mut rng = Rng::new(1);
    let a = sample(&mut rng, 3, 4);
    check("matmul", &[a.clone(), sample(&mut rng, 4, 2)], |t, v| t.matmul(v[0], v[1]));
    check("matmul_t", &[a.clone(), sample(&mut rng, 5, 4)], |t, v| t.matmul_t(v[0], v[1]));
    check("t_matmul", &[a.clone(), sample(&mut rng, 3, 2)], |t, v| t.t_matmul(v[0], v[1]));
    check("transpose", &[a], |t, v| t.transpose(v[0]));
}

#[test]
fn elementwise() {
    let mut rng = Rng::new(2);
    let x = sample(&mut rng, 3, 4);
    // |x − y| = 0.5 avec les deux signes : les deux branches de max et min
    let y = Mat::from_fn(3, 4, |i, j| x.at(i, j) + if (i + j) % 2 == 0 { 0.5 } else { -0.5 });
    let positive = [x.map(Real::abs)];
    let pair = [x.clone(), y];
    check("add", &pair, |t, v| t.add(v[0], v[1]));
    check("sub", &pair, |t, v| t.sub(v[0], v[1]));
    check("mul", &pair, |t, v| t.mul(v[0], v[1]));
    check("max_elem", &pair, |t, v| t.max_elem(v[0], v[1]));
    check("min_elem", &pair, |t, v| t.min_elem(v[0], v[1]));
    let one = [x];
    check("neg", &one, |t, v| t.neg(v[0]));
    check("scale", &one, |t, v| t.scale(v[0], 1.7));
    check("offset", &one, |t, v| t.offset(v[0], 0.4));
    check("square", &one, |t, v| t.square(v[0]));
    check("exp", &one, |t, v| t.exp(v[0]));
    check("sin", &one, |t, v| t.sin(v[0]));
    check("cos", &one, |t, v| t.cos(v[0]));
    check("tanh", &one, |t, v| t.tanh(v[0]));
    check("sigmoid", &one, |t, v| t.sigmoid(v[0]));
    check("softplus", &one, |t, v| t.softplus(v[0]));
    check("gelu", &one, |t, v| t.gelu(v[0]));
    check("relu", &one, |t, v| t.relu(v[0]));
    check("ln_eps", &positive, |t, v| t.ln_eps(v[0], 1e-6, 0.0));
    check("sqrt_eps", &positive, |t, v| t.sqrt_eps(v[0], 1e-6));
}

#[test]
fn broadcasts() {
    let mut rng = Rng::new(3);
    let x = sample(&mut rng, 3, 4);
    let row = [x.clone(), sample(&mut rng, 1, 4)];
    check("add_row", &row, |t, v| t.add_row(v[0], v[1]));
    check("scale_cols", &row, |t, v| t.scale_cols(v[0], v[1]));
    check("scale_rows", &[x.clone(), sample(&mut rng, 3, 1)], |t, v| t.scale_rows(v[0], v[1]));
    check("scale_by", &[x, sample(&mut rng, 1, 1)], |t, v| t.scale_by(v[0], v[1]));
    let affine = [sample(&mut rng, 3, 4), sample(&mut rng, 4, 2), sample(&mut rng, 1, 2)];
    check("affine", &affine, |t, v| t.affine(v[0], v[1], v[2]));
}

#[test]
fn reductions() {
    let mut rng = Rng::new(4);
    let one = [sample(&mut rng, 3, 4)];
    check("sum", &one, |t, v| t.sum(v[0]));
    check("sum_rows", &one, |t, v| t.sum_rows(v[0]));
    check("sum_cols", &one, |t, v| t.sum_cols(v[0]));
    check("norm", &one, |t, v| t.norm(v[0]));
    let pair = [sample(&mut rng, 3, 4), sample(&mut rng, 3, 4)];
    check("row_dot", &pair, |t, v| t.row_dot(v[0], v[1]));
    // valeurs espacées de 0.1 > STEP : argmax stable sous perturbation
    let ramp = [Mat::from_fn(3, 4, |i, j| (4 * i + j) as Real * 0.1 - 0.5)];
    let mask = Mat::from_fn(3, 4, |i, _| if i < 2 { 1.0 } else { 0.0 });
    check("max_all", &ramp, |t, v| t.max_all(v[0], None));
    check("max_all masqué", &ramp, |t, v| t.max_all(v[0], Some(&mask)));
}

#[test]
fn structure() {
    let mut rng = Rng::new(5);
    let one = [sample(&mut rng, 4, 3)];
    let side = [sample(&mut rng, 4, 3), sample(&mut rng, 4, 2)];
    let stack = [sample(&mut rng, 2, 3), sample(&mut rng, 3, 3)];
    check("concat_cols", &side, |t, v| t.concat_cols(v));
    check("concat_rows", &stack, |t, v| t.concat_rows(v));
    check("slice_rows", &one, |t, v| t.slice_rows(v[0], 1, 2));
    check("slice_cols", &one, |t, v| t.slice_cols(v[0], 1, 2));
    check("pad", &one, |t, v| t.pad(v[0], 5, 6));
    check("take", &one, |t, v| t.take(v[0], vec![0, 5, 5, 11]));
    check("shift_rows", &one, |t, v| t.shift_rows(v[0], 2));
    check("prefix_sum_rows", &one, |t, v| t.prefix_sum_rows(v[0]));
}

#[test]
fn projections() {
    let mut rng = Rng::new(6);
    // lignes : trois choix, masque vide, singleton
    let mask = Mat::from_vec(3, 4, vec![1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let one = [sample(&mut rng, 3, 4)];
    check("softmax", &one, |t, v| t.softmax_rows(v[0], Some(&mask), 0.7));
    let t = Tape::new();
    let p = t.value(t.softmax_rows(t.constant(one[0].clone()), Some(&mask), 0.7));
    assert_eq!(p.row(1), [0.0; 4]);
    assert_eq!(p.row(2), [0.0, 0.0, 1.0, 0.0]);
    let pair = [sample(&mut rng, 3, 4), sample(&mut rng, 1, 4)];
    check("rms_norm", &pair, |t, v| t.rms_norm(v[0], v[1], 1e-6));
}

#[test]
fn straight_through() {
    let mut rng = Rng::new(7);
    let z = sample(&mut rng, 3, 4);
    let noise = rng.gumbel_mat(3, 4);

    // STGumbel : avant one-hot, arrière identique au softmax en z + g
    let t = Tape::new();
    let a = t.param(z.clone());
    let y = t.st_gumbel_rows(a, Some(&noise), None, 0.5);
    assert!(t.value(y).d.iter().all(|&v| v == 0.0 || v == 1.0));
    assert_eq!(t.value(y).sum(), 3.0);
    let hard = t.backward(weigh(&t, y));
    let s = Tape::new();
    let b = s.param(z.zip(&noise, |v, g| v + g));
    let soft = s.backward(weigh(&s, s.softmax_rows(b, None, 0.5)));
    assert_eq!(hard.get(a), soft.get(b));

    // one_hot(argmax) : arrière identité
    let t = Tape::new();
    let a = t.param(z);
    let through = t.backward(weigh(&t, t.st_one_hot_rows(a, None)));
    let s = Tape::new();
    let b = s.param(Mat::zeros(3, 4));
    let direct = s.backward(weigh(&s, b));
    assert_eq!(through.get(a), direct.get(b));

    // H(u) : arrière σ'_τ(u)
    let u = Mat::row_vec(&[-0.7, 0.4]);
    let t = Tape::new();
    let a = t.param(u.clone());
    let h = t.heaviside_st(a, 0.5);
    assert_eq!(t.value(h).d, [0.0, 1.0]);
    let step = t.backward(weigh(&t, h));
    let s = Tape::new();
    let b = s.param(u);
    let smooth = s.backward(weigh(&s, s.sigmoid(s.scale(b, 2.0))));
    assert_eq!(step.get(a), smooth.get(b));
}

/// Σ_j sin(1+j)·m̄_j : la forme lisse dont `stick_break` porte le gradient.
fn soft_loss(u: &Mat, mu: &[bool], kind: Stick) -> Real {
    let (mut m, mut total): (Real, Real) = (1.0, 0.0);
    for (j, (&x, &active)) in u.d.iter().zip(mu).enumerate() {
        m *= 1.0 - match (kind, active) {
            (_, true) => sigmoid(x),
            (Stick::Slots, false) => 0.0,
            (Stick::Positions, false) => 1.0,
        };
        total += m * ((1 + j) as Real).sin();
    }
    total
}

#[test]
fn stick_breaking() {
    let u = Mat::col_vec(&[-1.0, -0.8, 0.9, -0.5]);
    let cases: [(Stick, [bool; 4], [Real; 4]); 2] = [
        (Stick::Slots, [false, true, true, true], [1.0, 1.0, 0.0, 0.0]),
        (Stick::Positions, [true, true, false, true], [1.0, 1.0, 0.0, 0.0]),
    ];
    for (kind, mu, expected) in cases {
        let t = Tape::new();
        let a = t.param(u.clone());
        let m = t.stick_break(a, mu.to_vec(), kind, 1.0);
        assert_eq!(t.value(m).d, expected);
        let w = Mat::from_fn(4, 1, |j, _| ((1 + j) as Real).sin());
        let grads = t.backward(t.sum(t.mul(m, t.constant(w))));
        for k in 0..4 {
            let probe = |delta: Real| {
                let mut x = u.clone();
                x.d[k] += delta;
                soft_loss(&x, &mu, kind)
            };
            let num = (probe(STEP) - probe(-STEP)) / (2.0 * STEP);
            let ana = grads.get(a).map_or(0.0, |g| g.d[k]);
            assert!(close(ana, num), "{kind:?} [{k}] : analytique {ana}, numérique {num}");
        }
    }
}

#[test]
fn accumulation_and_stop_gradient() {
    let t = Tape::new();
    let x = t.param(Mat::scalar(3.0));
    // x² + x·sg(x) : dérivée 2x + x
    let y = t.add(t.mul(x, x), t.mul(x, t.detach(x)));
    let g = t.backward(y);
    assert_eq!(g.get(x).map(|g| g.d[0]), Some(9.0));
}