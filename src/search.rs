use crate::moule::{Clause, Uf, candidates};
use crate::theta::{F, Theta};

const DEPTH: usize = 4;
const BEAM: usize = 4;

pub struct Found {
    pub moule: Vec<Clause>,
    pub df: usize,
}

pub fn features(cl: Clause, support: usize, gain: usize, df: usize, n: usize) -> [f32; F] {
    let nf = n as f32;
    let mut x = [0.0; F];
    x[0] = gain as f32 / nf;
    x[1] = support as f32 / nf;
    x[8] = df as f32 / nf;
    match cl {
        Clause::Run { p, lo, hi } => {
            x[2] = p as f32 / nf;
            x[3] = 1.0;
            x[7] = ((hi as usize).min(n) - lo as usize) as f32 / nf;
        }
        Clause::Affine { a, c, .. } => {
            x[2] = a.max(c) as f32 / 4.0;
            x[4] = 1.0;
            x[7] = 1.0;
        }
        Clause::Block { w, .. } => {
            x[2] = w as f32 / nf;
            x[5] = 1.0;
            x[7] = 1.0;
        }
        Clause::Mirror => {
            x[6] = 1.0;
            x[7] = 1.0;
        }
    }
    x
}

fn ranked(t: &Theta, cands: &[(Clause, usize)], uf: &Uf, tmp: &mut Uf, n: usize) -> Vec<(f32, usize)> {
    let mut out = Vec::new();
    for (k, &(cl, sup)) in cands.iter().enumerate() {
        tmp.copy_from(uf);
        tmp.add(cl);
        let gain = tmp.df - uf.df;
        if gain > 0 {
            out.push((t.forward(&features(cl, sup, gain, uf.df, n)).0, k));
        }
    }
    out.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    out
}

/// F : π(E) → une seule conclusion. Déterministe, aveugle aux valeurs.
pub fn abduce(theta: &Theta, x: &[u32]) -> Found {
    let n = x.len();
    let cands = candidates(x);
    let empty = Uf::new(n);
    let mut tmp = Uf::new(n);
    let mut best: Option<((bool, usize, usize), Vec<usize>, Found)> = None;
    for &(_, first) in ranked(theta, &cands, &empty, &mut tmp, n).iter().take(BEAM) {
        let mut uf = empty.clone();
        uf.add(cands[first].0);
        let mut moule = vec![cands[first].0];
        while moule.len() < DEPTH {
            let next = ranked(theta, &cands, &uf, &mut tmp, n).first().map(|&(_, k)| k);
            let Some(k) = next else { break };
            uf.add(cands[k].0);
            moule.push(cands[k].0);
        }
        let labels = uf.labels();
        let mut size = vec![0usize; n];
        for &l in &labels {
            size[l] += 1;
        }
        let exp: usize = size.iter().filter(|&&s| s >= 2).sum();
        let min_class = size.iter().copied().filter(|&s| s >= 2).min().unwrap_or(0);
        let key = (exp == n, uf.df, min_class);
        let better = match &best {
            None => true,
            Some((k, l, _)) => key > *k || (key == *k && labels < *l),
        };
        if better {
            moule.sort();
            best = Some((key, labels, Found { moule, df: uf.df }));
        }
    }
    best.map(|b| b.2).unwrap_or(Found { moule: Vec::new(), df: 0 })
}