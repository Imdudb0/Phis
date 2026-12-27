use sharp::moule::Clause;
use sharp::theta::{LEN, Theta};
use sharp::{Rng, loss::loss, model::Model, search, stream};

const EPISODES: usize = 3000;
const LR: f32 = 0.05;

fn periodic(rng: &mut Rng, x: &mut Vec<u32>, end: usize, base: u32) {
    let p = 1 + rng.below(5);
    let word: Vec<u32> = (0..p).map(|_| base + rng.below(4) as u32).collect();
    let start = x.len();
    while x.len() < end {
        x.push(word[(x.len() - start) % p]);
    }
}

fn effect(rng: &mut Rng) -> Vec<u32> {
    let n = 12 + rng.below(29);
    let mut x = Vec::with_capacity(n);
    match rng.below(4) {
        0 => periodic(rng, &mut x, n, 0),
        1 => {
            let cut = n / 3 + rng.below(n / 3);
            periodic(rng, &mut x, cut, 0);
            periodic(rng, &mut x, n, 8);
        }
        2 => {
            let half: Vec<u32> = (0..n / 2).map(|_| rng.below(6) as u32).collect();
            x.extend(&half);
            x.extend(half.iter().rev());
        }
        _ => x.extend((0..n).map(|_| rng.below(3) as u32)),
    }
    x
}

/// Rétrécissants, tirés sans regarder la longueur restante.
fn deltas(rng: &mut Rng, n: usize) -> Vec<usize> {
    let (mut d, mut t, mut out) = (4 + rng.below(9), 0, Vec::new());
    while t < n {
        out.push(d.min(n - t));
        t += d;
        if rng.below(4) == 0 {
            d = 1 + rng.below(d);
        }
    }
    out
}

fn greedy_loss(theta: &Theta, x: &[u32], d: &[usize], fam: search::Family) -> f32 {
    let traj = stream::run(x, d, &mut |v: &[u32], b: &[Vec<Clause>]| {
        search::abduce(theta, v, fam, b)
    });
    loss(x, &traj)
}

fn eval(theta: &Theta) -> f32 {
    let mut rng = Rng(999);
    let total: f32 = (0..200)
        .map(|_| {
            let x = effect(&mut rng);
            let d = deltas(&mut rng, x.len());
            let fam = search::LADDER[rng.below(3)];
            greedy_loss(theta, &x, &d, fam)
        })
        .sum();
    total / 200.0
}

fn main() -> std::io::Result<()> {
    let prior = Theta::prior(1);
    let mut theta = prior.clone();
    let mut rng = Rng(7);
    for _ in 0..EPISODES {
        let x = effect(&mut rng);
        let d = deltas(&mut rng, x.len());
        let fam = search::LADDER[rng.below(3)];
        // ligne de base auto-critique : indépendante des actions tirées
        let base = greedy_loss(&theta, &x, &d, fam);
        let mut grad = vec![0.0f32; LEN];
        let traj = stream::run(&x, &d, &mut |v: &[u32], _: &[Vec<Clause>]| {
            search::sample(&theta, v, fam, &mut rng, &mut grad)
        });
        let adv = loss(&x, &traj) - base;
        let norm = grad.iter().map(|g| g * g).sum::<f32>().sqrt().max(1.0);
        for (w, g) in theta.0.iter_mut().zip(&grad) {
            *w -= LR * adv * g / norm;
        }
    }
    let (before, after) = (eval(&prior), eval(&theta));
    eprintln!("perte gloutonne sur 200 effets : a priori {before:.3}, entraîné {after:.3}");
    let kept = if after <= before { theta } else { prior };
    Model::new(kept).save("out/sharp.phis")
}