//! Primitifs → bisimulation → projection référentielle → expression.
use crate::tape::{Groups, Id, Idx, Mat, NONE, Rng, Tape};
use std::{fs, io, path::Path, rc::Rc};

const C: usize = 8; // canaux de la relation
const CH: usize = 16;
const D: usize = 48; // état d'un instant
const K_BIS: usize = 8;
const K_REL: usize = 4;
const WIN: usize = 4;
const STAT: usize = 8;
const BUCKETS: usize = 26;
const POOL: usize = 3 * C;
const NODE_IN: usize = 3 * POOL + 2 * WIN * C;
const NF: usize = 5 + C;
const STOP_IN: usize = 3 * D + POOL + 1;
const MAGIC: &[u8] = b"PHIS#001";

#[derive(Clone, Copy)]
enum W {
    B1, B1b, B2, B2b,
    Init, InitB,
    Q, Key, Val, RelVal, Gate, Dist,
    F1, F1b, F2,
    Ws, Wr, Sb,
    Wh, Wq, Wf, Hb, Vo,
    Z1, Z1b, Z2, Z2b,
}

const SHAPES: [(usize, usize); 27] = [
    (STAT + 3 * C, CH), (1, CH), (CH, C), (1, C),
    (NODE_IN, D), (1, D),
    (D, D), (D, D), (D, D), (C, D), (C, 1), (BUCKETS, 1),
    (D, 2 * D), (1, 2 * D), (2 * D, D),
    (D, D), (D, D), (1, D),
    (D, D), (D, D), (NF, D), (1, D), (D, 1),
    (STOP_IN, D), (1, D), (D, 1), (1, 1),
];

/// Les deux seuls a priori. Les valeurs d'octets s'arrêtent ici.
struct Percept {
    l: usize,
    stat: Mat,
    prev: Idx,
    next: Idx,
    dist: Idx,
    left: Groups,
    right: Groups,
    delay: Groups,
    window: Vec<Idx>,
}

fn bucket(d: isize) -> u32 {
    let a = d.unsigned_abs();
    let m = if a <= 8 { a } else { 9 + (a.ilog2() as usize - 3).min(3) };
    (if d < 0 { 13 + m } else { m }) as u32
}

impl Percept {
    fn new(x: &[u8]) -> Self {
        let l = x.len();
        let at = |i: usize, j: usize| (i * l + j) as u32;
        let mut stat = Mat::zeros(l * l, STAT);
        let (mut prev, mut next, mut dist) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..l {
            for j in 0..l {
                let f = [x[i] == x[j], i == j, j > i, i > 0, j > 0, i + 1 < l, j + 1 < l];
                let row = &mut stat.d[(i * l + j) * STAT..][..STAT];
                for (o, b) in row.iter_mut().zip(f) {
                    *o = b as u8 as f32;
                }
                row[7] = (i.abs_diff(j) as f32).ln_1p() / 4.0;
                prev.push(if i > 0 && j > 0 { at(i - 1, j - 1) } else { NONE });
                next.push(if i + 1 < l && j + 1 < l { at(i + 1, j + 1) } else { NONE });
                dist.push(bucket(j as isize - i as isize));
            }
        }
        let left: Vec<Vec<u32>> = (0..l).map(|i| (0..i).map(|j| at(i, j)).collect()).collect();
        let right: Vec<Vec<u32>> =
            (0..l).map(|i| (i + 1..l).map(|j| at(i, j)).collect()).collect();
        // Le soi décalé : chaque instant face à celui situé d pas plus loin.
        let delay: Vec<Vec<u32>> =
            (0..l).map(|d| (0..l - d).map(|i| at(i, i + d)).collect()).collect();
        let window: Vec<Idx> = (1..=WIN as isize)
            .flat_map(|k| [-k, k])
            .map(|k| {
                Rc::new(
                    (0..l)
                        .map(|i| match i.checked_add_signed(k) {
                            Some(j) if j < l => at(i, j),
                            _ => NONE,
                        })
                        .collect::<Vec<u32>>(),
                )
            })
            .collect();
        Self {
            l,
            stat,
            prev: Rc::new(prev),
            next: Rc::new(next),
            dist: Rc::new(dist),
            left: Rc::new(left),
            right: Rc::new(right),
            delay: Rc::new(delay),
            window,
        }
    }
}

struct Seen {
    h: Id,
    rel: Id,
    delay: Id,
}

fn perceive(t: &mut Tape, p: &[Id], per: &Percept) -> Seen {
    let w = |k: W| p[k as usize];
    let l = per.l;

    // 1. Bisimulation apprise : la même règle, itérée.
    let stat = t.leaf(per.stat.clone());
    let mut rel = t.leaf(Mat::zeros(l * l, C));
    for _ in 0..K_BIS {
        let before = t.gather(rel, per.prev.clone());
        let after = t.gather(rel, per.next.clone());
        let z = t.cat(&[stat, before, rel, after]);
        let z = t.linear(z, w(W::B1), w(W::B1b));
        let z = t.relu(z);
        let z = t.linear(z, w(W::B2), w(W::B2b));
        rel = t.tanh(z);
    }

    // 2. Chaque instant est ancré par ses relations aux autres.
    let left = t.pool(rel, per.left.clone());
    let right = t.pool(rel, per.right.clone());
    let delay = t.pool(rel, per.delay.clone());
    let mut parts = vec![left, right, delay];
    for idx in &per.window {
        parts.push(t.gather(rel, idx.clone()));
    }
    let z = t.cat(&parts);
    let z = t.linear(z, w(W::Init), w(W::InitB));
    let mut h = t.norm(z);

    // 3. Projection référentielle : relations entre relations.
    let gate = t.matmul(rel, w(W::Gate));
    let gate = t.reshape(gate, l, l);
    let far = t.gather(w(W::Dist), per.dist.clone());
    let far = t.reshape(far, l, l);
    let bias = t.add(gate, far);
    for _ in 0..K_REL {
        let q = t.matmul(h, w(W::Q));
        let k = t.matmul(h, w(W::Key));
        let val = t.matmul(h, w(W::Val));
        let s = t.matmul_t(q, k);
        let s = t.scale(s, 1.0 / (D as f32).sqrt());
        let s = t.add(s, bias);
        let a = t.softmax(s);
        let m = t.matmul(a, val);
        let r = t.mix(a, rel);
        let r = t.matmul(r, w(W::RelVal));
        let m = t.add(m, r);
        let m = t.add(h, m);
        h = t.norm(m);
        let f = t.linear(h, w(W::F1), w(W::F1b));
        let f = t.relu(f);
        let f = t.matmul(f, w(W::F2));
        let f = t.add(h, f);
        h = t.norm(f);
    }
    Seen { h, rel, delay }
}

/// Un pas d'expression : logits sur les l instants, puis STOP.
fn express(
    t: &mut Tape,
    p: &[Id],
    per: &Percept,
    seen: &Seen,
    s: Id,
    prev: Option<usize>,
) -> (Id, Id) {
    let w = |k: W| p[k as usize];
    let l = per.l;
    let here = prev.map_or(NONE, |i| i as u32);
    let after = match prev {
        Some(i) if i + 1 < l => (i + 1) as u32,
        _ => NONE,
    };

    // Ce que je viens de dire (référence à soi).
    let r = t.gather(seen.h, Rc::new(vec![here]));
    let a = t.matmul(s, w(W::Ws));
    let b = t.matmul(r, w(W::Wr));
    let z = t.add(a, b);
    let z = t.add(z, w(W::Sb));
    let s = t.tanh(z);

    let mut f = Mat::zeros(l, 5);
    for (i, row) in f.d.chunks_exact_mut(5).enumerate() {
        row[4] = (i as f32).ln_1p() / 4.0;
        match prev {
            None => row[2] = 1.0,
            Some(q) => {
                row[0] = (i == q + 1) as u8 as f32;
                row[1] = (i > q) as u8 as f32;
                row[3] = (i.abs_diff(q) as f32).ln_1p() / 4.0;
            }
        }
    }
    let f = t.leaf(f);
    let column: Vec<u32> =
        (0..l).map(|i| prev.map_or(NONE, |q| (i * l + q) as u32)).collect();
    let linked = t.gather(seen.rel, Rc::new(column));
    let f = t.cat(&[f, linked]);

    let hh = t.matmul(seen.h, w(W::Wh));
    let ff = t.matmul(f, w(W::Wf));
    let qq = t.matmul(s, w(W::Wq));
    let u = t.add(hh, ff);
    let u = t.add(u, qq);
    let u = t.add(u, w(W::Hb));
    let u = t.tanh(u);
    let score = t.matmul(u, w(W::Vo));
    let score = t.reshape(score, 1, l);

    let next_h = t.gather(seen.h, Rc::new(vec![after]));
    let next_delay = t.gather(seen.delay, Rc::new(vec![after]));
    let end = t.leaf(Mat { r: 1, c: 1, d: vec![(after == NONE) as u8 as f32] });
    let z = t.cat(&[s, r, next_h, next_delay, end]);
    let z = t.linear(z, w(W::Z1), w(W::Z1b));
    let z = t.tanh(z);
    let stop = t.linear(z, w(W::Z2), w(W::Z2b));
    (t.cat(&[score, stop]), s)
}

/// Des instants égaux disent la même chose : leurs masses s'additionnent.
fn choose(x: &[u8], logits: &[f32]) -> Option<usize> {
    let l = x.len();
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
    let (mut at, mut mass, mut own) = (0, -1.0, -1.0);
    for i in 0..l {
        let total: f32 = (0..l).filter(|&j| x[j] == x[i]).map(|j| e[j]).sum();
        if total > mass || (total == mass && e[i] > own) {
            (at, mass, own) = (i, total, e[i]);
        }
    }
    (mass > e[l]).then_some(at)
}

/// La procédure d'abduire : la seule chose apprise et conservée.
pub struct Mind {
    pub w: Vec<Mat>,
}

impl Mind {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let w = SHAPES
            .iter()
            .map(|&(r, c)| {
                let mut m = Mat::zeros(r, c);
                if r > 1 {
                    let k = (6.0 / (r + c) as f32).sqrt();
                    m.d.iter_mut().for_each(|v| *v = (2.0 * rng.uniform() - 1.0) * k);
                }
                m
            })
            .collect();
        Self { w }
    }

    fn bind(&self, t: &mut Tape) -> Vec<Id> {
        self.w.iter().map(|m| t.leaf(m.clone())).collect()
    }

    /// Remonter de l'effet `x` aux instants `cause`. Rend (perte, exact, gradients).
    pub fn learn(&self, x: &[u8], cause: &[usize]) -> (f32, bool, Vec<Vec<f32>>) {
        let mut t = Tape::default();
        let p = self.bind(&mut t);
        let per = Percept::new(x);
        let seen = perceive(&mut t, &p, &per);
        let mut s = t.leaf(Mat::zeros(1, D));
        let (mut prev, mut exact, mut losses) = (None, true, Vec::new());
        for target in cause.iter().copied().map(Some).chain([None]) {
            let (logits, s2) = express(&mut t, &p, &per, &seen, s, prev);
            s = s2;
            let said = choose(x, &t.val(logits).d);
            exact &= said.map(|i| x[i]) == target.map(|i| x[i]);
            losses.push(t.nll(logits, target.unwrap_or(x.len())));
            prev = target;
        }
        let row = t.cat(&losses);
        let n = losses.len();
        let mean = t.leaf(Mat { r: n, c: 1, d: vec![1.0 / n as f32; n] });
        let total = t.matmul(row, mean);
        t.backward(total);
        let grads = p.iter().map(|&id| t.grad(id).to_vec()).collect();
        (t.val(total).d[0], exact, grads)
    }

    /// Auto-explication : chaque octet émis est un instant désigné dans la perception.
    pub fn explain(&self, x: &[u8]) -> Vec<u8> {
        let mut said = Vec::new();
        if x.is_empty() {
            return said;
        }
        let mut t = Tape::default();
        let p = self.bind(&mut t);
        let per = Percept::new(x);
        let seen = perceive(&mut t, &p, &per);
        let mut s = t.leaf(Mat::zeros(1, D));
        let mut prev = None;
        while said.len() < x.len() {
            let (logits, s2) = express(&mut t, &p, &per, &seen, s, prev);
            s = s2;
            let Some(i) = choose(x, &t.val(logits).d) else { break };
            said.push(x[i]);
            prev = Some(i);
        }
        said
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut out = MAGIC.to_vec();
        for v in self.w.iter().flat_map(|m| &m.d) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
        fs::write(path, out)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let mut mind = Self::new(0);
        let n: usize = mind.w.iter().map(|m| m.d.len()).sum();
        if bytes.len() != MAGIC.len() + 4 * n || !bytes.starts_with(MAGIC) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "modèle .phis invalide"));
        }
        let mut it = bytes[MAGIC.len()..].chunks_exact(4);
        for v in mind.w.iter_mut().flat_map(|m| m.d.iter_mut()) {
            let c = it.next().expect("taille déjà vérifiée");
            *v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(mind)
    }
}