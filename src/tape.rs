//! Rétropropagation minimale sur matrices f32.
use std::rc::Rc;

pub const NONE: u32 = u32::MAX;
pub type Id = usize;
pub type Idx = Rc<Vec<u32>>;
pub type Groups = Rc<Vec<Vec<u32>>>;

#[derive(Clone)]
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub d: Vec<f32>,
}

impl Mat {
    pub fn zeros(r: usize, c: usize) -> Self {
        Self { r, c, d: vec![0.0; r * c] }
    }
}

enum Op {
    Leaf,
    MatMul(Id, Id),
    MatMulT(Id, Id),
    Add(Id, Id),
    Tanh(Id),
    Relu(Id),
    Scale(Id, f32),
    Cat(Vec<Id>),
    Gather(Id, Idx),
    Reshape(Id),
    Softmax(Id),
    Norm(Id),
    Pool(Id, Groups),
    Mix(Id, Id),
    Nll(Id, usize),
}

struct Node {
    v: Mat,
    g: Vec<f32>,
    op: Op,
}

#[derive(Default)]
pub struct Tape {
    n: Vec<Node>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(k: f32, x: &[f32], y: &mut [f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += k * x;
    }
}

fn rms(x: &[f32]) -> f32 {
    (dot(x, x) / x.len() as f32 + 1e-5).sqrt()
}

fn softmax(x: &[f32], out: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for (o, v) in out.iter_mut().zip(x) {
        *o = (v - m).exp();
    }
    let s: f32 = out.iter().sum();
    out.iter_mut().for_each(|o| *o /= s);
}

/// Somme d'une colonne sur un groupe, positions (à plat) du max et du min.
fn extrema(d: &[f32], c: usize, k: usize, g: &[u32]) -> Option<(f32, usize, usize)> {
    let first = *g.first()? as usize * c + k;
    let (mut sum, mut hi, mut lo) = (0.0, first, first);
    for &row in g {
        let p = row as usize * c + k;
        sum += d[p];
        if d[p] > d[hi] {
            hi = p;
        }
        if d[p] < d[lo] {
            lo = p;
        }
    }
    Some((sum, hi, lo))
}

impl Tape {
    fn push(&mut self, v: Mat, op: Op) -> Id {
        self.n.push(Node { v, g: Vec::new(), op });
        self.n.len() - 1
    }

    pub fn leaf(&mut self, m: Mat) -> Id {
        self.push(m, Op::Leaf)
    }

    pub fn val(&self, a: Id) -> &Mat {
        &self.n[a].v
    }

    pub fn grad(&self, a: Id) -> &[f32] {
        &self.n[a].g
    }

    pub fn matmul(&mut self, a: Id, b: Id) -> Id {
        let (x, y) = (&self.n[a].v, &self.n[b].v);
        assert_eq!(x.c, y.r, "matmul");
        let mut o = Mat::zeros(x.r, y.c);
        for (xr, or) in x.d.chunks_exact(x.c).zip(o.d.chunks_exact_mut(y.c)) {
            for (&k, yr) in xr.iter().zip(y.d.chunks_exact(y.c)) {
                if k != 0.0 {
                    axpy(k, yr, or);
                }
            }
        }
        self.push(o, Op::MatMul(a, b))
    }

    /// a · bᵀ
    pub fn matmul_t(&mut self, a: Id, b: Id) -> Id {
        let (x, y) = (&self.n[a].v, &self.n[b].v);
        assert_eq!(x.c, y.c, "matmul_t");
        let mut o = Mat::zeros(x.r, y.r);
        for (xr, or) in x.d.chunks_exact(x.c).zip(o.d.chunks_exact_mut(y.r)) {
            for (v, yr) in or.iter_mut().zip(y.d.chunks_exact(y.c)) {
                *v = dot(xr, yr);
            }
        }
        self.push(o, Op::MatMulT(a, b))
    }

    /// a + b ; b peut être une ligne diffusée (1×c).
    pub fn add(&mut self, a: Id, b: Id) -> Id {
        let (x, y) = (&self.n[a].v, &self.n[b].v);
        assert!(x.c == y.c && (y.r == x.r || y.r == 1), "add");
        let mut o = x.clone();
        for (i, v) in o.d.iter_mut().enumerate() {
            *v += y.d[i % y.d.len()];
        }
        self.push(o, Op::Add(a, b))
    }

    pub fn linear(&mut self, x: Id, w: Id, b: Id) -> Id {
        let y = self.matmul(x, w);
        self.add(y, b)
    }

    fn map(&mut self, a: Id, f: impl Fn(f32) -> f32, op: Op) -> Id {
        let x = &self.n[a].v;
        let o = Mat { r: x.r, c: x.c, d: x.d.iter().map(|&v| f(v)).collect() };
        self.push(o, op)
    }

    pub fn tanh(&mut self, a: Id) -> Id {
        self.map(a, f32::tanh, Op::Tanh(a))
    }

    pub fn relu(&mut self, a: Id) -> Id {
        self.map(a, |v| v.max(0.0), Op::Relu(a))
    }

    pub fn scale(&mut self, a: Id, k: f32) -> Id {
        self.map(a, |v| v * k, Op::Scale(a, k))
    }

    /// Concaténation des colonnes.
    pub fn cat(&mut self, parts: &[Id]) -> Id {
        let r = self.n[parts[0]].v.r;
        let c = parts.iter().map(|&p| self.n[p].v.c).sum();
        let mut o = Mat { r, c, d: Vec::with_capacity(r * c) };
        for i in 0..r {
            for &p in parts {
                let m = &self.n[p].v;
                assert_eq!(m.r, r, "cat");
                o.d.extend_from_slice(&m.d[i * m.c..(i + 1) * m.c]);
            }
        }
        self.push(o, Op::Cat(parts.to_vec()))
    }

    /// Sélection de lignes ; NONE donne une ligne nulle.
    pub fn gather(&mut self, a: Id, idx: Idx) -> Id {
        let x = &self.n[a].v;
        let mut o = Mat::zeros(idx.len(), x.c);
        for (or, &i) in o.d.chunks_exact_mut(x.c).zip(idx.iter()) {
            if i != NONE {
                let s = i as usize * x.c;
                or.copy_from_slice(&x.d[s..s + x.c]);
            }
        }
        self.push(o, Op::Gather(a, idx))
    }

    pub fn reshape(&mut self, a: Id, r: usize, c: usize) -> Id {
        let d = self.n[a].v.d.clone();
        assert_eq!(d.len(), r * c, "reshape");
        self.push(Mat { r, c, d }, Op::Reshape(a))
    }

    pub fn softmax(&mut self, a: Id) -> Id {
        let x = &self.n[a].v;
        let mut o = Mat::zeros(x.r, x.c);
        for (xr, or) in x.d.chunks_exact(x.c).zip(o.d.chunks_exact_mut(x.c)) {
            softmax(xr, or);
        }
        self.push(o, Op::Softmax(a))
    }

    /// Normalisation RMS par ligne.
    pub fn norm(&mut self, a: Id) -> Id {
        let mut o = self.n[a].v.clone();
        for row in o.d.chunks_exact_mut(o.c) {
            let r = rms(row);
            row.iter_mut().for_each(|v| *v /= r);
        }
        self.push(o, Op::Norm(a))
    }

    /// Par groupe de lignes : [moyenne | max | min]. Groupe vide : zéros.
    pub fn pool(&mut self, a: Id, groups: Groups) -> Id {
        let x = &self.n[a].v;
        let c = x.c;
        let mut o = Mat::zeros(groups.len(), 3 * c);
        for (or, g) in o.d.chunks_exact_mut(3 * c).zip(groups.iter()) {
            for k in 0..c {
                if let Some((sum, hi, lo)) = extrema(&x.d, c, k, g) {
                    or[k] = sum / g.len() as f32;
                    or[c + k] = x.d[hi];
                    or[2 * c + k] = x.d[lo];
                }
            }
        }
        self.push(o, Op::Pool(a, groups))
    }

    /// o[i] = Σⱼ a[i][j] · p[i·l+j]   (a : l×l, p : l²×c)
    pub fn mix(&mut self, a: Id, p: Id) -> Id {
        let (x, y) = (&self.n[a].v, &self.n[p].v);
        let (l, c) = (x.r, y.c);
        assert_eq!(y.r, l * l, "mix");
        let mut o = Mat::zeros(l, c);
        for (i, or) in o.d.chunks_exact_mut(c).enumerate() {
            for j in 0..l {
                let s = (i * l + j) * c;
                axpy(x.d[i * l + j], &y.d[s..s + c], or);
            }
        }
        self.push(o, Op::Mix(a, p))
    }

    /// Entropie croisée d'une ligne de logits vers `target`.
    pub fn nll(&mut self, a: Id, target: usize) -> Id {
        let x = &self.n[a].v.d;
        let mut p = vec![0.0; x.len()];
        softmax(x, &mut p);
        let v = -p[target].max(1e-20).ln();
        self.push(Mat { r: 1, c: 1, d: vec![v] }, Op::Nll(a, target))
    }

    pub fn backward(&mut self, root: Id) {
        for n in &mut self.n {
            n.g = vec![0.0; n.v.d.len()];
        }
        self.n[root].g.fill(1.0);
        for id in (0..=root).rev() {
            let (h, t) = self.n.split_at_mut(id);
            let Node { v, g, op } = &t[0];
            match op {
                Op::Leaf => {}
                &Op::MatMul(a, b) => {
                    let (m, k) = (h[a].v.c, h[b].v.c);
                    let mut ga = std::mem::take(&mut h[a].g);
                    for (gar, gr) in ga.chunks_exact_mut(m).zip(g.chunks_exact(k)) {
                        for (x, br) in gar.iter_mut().zip(h[b].v.d.chunks_exact(k)) {
                            *x += dot(gr, br);
                        }
                    }
                    h[a].g = ga;
                    let mut gb = std::mem::take(&mut h[b].g);
                    for (ar, gr) in h[a].v.d.chunks_exact(m).zip(g.chunks_exact(k)) {
                        for (&x, gbr) in ar.iter().zip(gb.chunks_exact_mut(k)) {
                            axpy(x, gr, gbr);
                        }
                    }
                    h[b].g = gb;
                }
                &Op::MatMulT(a, b) => {
                    let (m, n) = (h[a].v.c, h[b].v.r);
                    let mut ga = std::mem::take(&mut h[a].g);
                    for (gar, gr) in ga.chunks_exact_mut(m).zip(g.chunks_exact(n)) {
                        for (&x, br) in gr.iter().zip(h[b].v.d.chunks_exact(m)) {
                            axpy(x, br, gar);
                        }
                    }
                    h[a].g = ga;
                    let mut gb = std::mem::take(&mut h[b].g);
                    for (ar, gr) in h[a].v.d.chunks_exact(m).zip(g.chunks_exact(n)) {
                        for (&x, gbr) in gr.iter().zip(gb.chunks_exact_mut(m)) {
                            axpy(x, ar, gbr);
                        }
                    }
                    h[b].g = gb;
                }
                &Op::Add(a, b) => {
                    axpy(1.0, g, &mut h[a].g);
                    let len = h[b].g.len();
                    for (i, x) in g.iter().enumerate() {
                        h[b].g[i % len] += x;
                    }
                }
                &Op::Tanh(a) => {
                    for ((ga, x), y) in h[a].g.iter_mut().zip(g).zip(&v.d) {
                        *ga += x * (1.0 - y * y);
                    }
                }
                &Op::Relu(a) => {
                    for ((ga, x), y) in h[a].g.iter_mut().zip(g).zip(&v.d) {
                        if *y > 0.0 {
                            *ga += x;
                        }
                    }
                }
                &Op::Scale(a, k) => axpy(k, g, &mut h[a].g),
                Op::Cat(parts) => {
                    let mut off = 0;
                    for &p in parts {
                        let w = h[p].v.c;
                        for (i, gpr) in h[p].g.chunks_exact_mut(w).enumerate() {
                            let s = i * v.c + off;
                            axpy(1.0, &g[s..s + w], gpr);
                        }
                        off += w;
                    }
                }
                Op::Gather(a, idx) => {
                    let c = v.c;
                    for (gr, &i) in g.chunks_exact(c).zip(idx.iter()) {
                        if i != NONE {
                            let s = i as usize * c;
                            axpy(1.0, gr, &mut h[*a].g[s..s + c]);
                        }
                    }
                }
                &Op::Reshape(a) => axpy(1.0, g, &mut h[a].g),
                &Op::Softmax(a) => {
                    let c = v.c;
                    let rows = g.chunks_exact(c).zip(v.d.chunks_exact(c));
                    for (gar, (gr, yr)) in h[a].g.chunks_exact_mut(c).zip(rows) {
                        let m = dot(gr, yr);
                        for ((ga, x), y) in gar.iter_mut().zip(gr).zip(yr) {
                            *ga += y * (x - m);
                        }
                    }
                }
                &Op::Norm(a) => {
                    let c = v.c;
                    let Node { v: xv, g: xg, .. } = &mut h[a];
                    let rows = g.chunks_exact(c).zip(xv.d.chunks_exact(c));
                    for (gar, (gr, xr)) in xg.chunks_exact_mut(c).zip(rows) {
                        let r = rms(xr);
                        let s = dot(gr, xr) / (c as f32 * r * r * r);
                        for ((ga, y), x) in gar.iter_mut().zip(gr).zip(xr) {
                            *ga += y / r - x * s;
                        }
                    }
                }
                Op::Pool(a, groups) => {
                    let Node { v: xv, g: xg, .. } = &mut h[*a];
                    let c = xv.c;
                    for (gr, grp) in g.chunks_exact(3 * c).zip(groups.iter()) {
                        for k in 0..c {
                            if let Some((_, hi, lo)) = extrema(&xv.d, c, k, grp) {
                                let mean = gr[k] / grp.len() as f32;
                                for &row in grp {
                                    xg[row as usize * c + k] += mean;
                                }
                                xg[hi] += gr[c + k];
                                xg[lo] += gr[2 * c + k];
                            }
                        }
                    }
                }
                &Op::Mix(a, p) => {
                    let (l, c) = (h[a].v.r, v.c);
                    let mut ga = std::mem::take(&mut h[a].g);
                    for i in 0..l {
                        for j in 0..l {
                            let s = (i * l + j) * c;
                            ga[i * l + j] += dot(&g[i * c..(i + 1) * c], &h[p].v.d[s..s + c]);
                        }
                    }
                    h[a].g = ga;
                    let mut gp = std::mem::take(&mut h[p].g);
                    for i in 0..l {
                        for j in 0..l {
                            let s = (i * l + j) * c;
                            axpy(h[a].v.d[i * l + j], &g[i * c..(i + 1) * c], &mut gp[s..s + c]);
                        }
                    }
                    h[p].g = gp;
                }
                &Op::Nll(a, target) => {
                    let mut p = vec![0.0; h[a].v.d.len()];
                    softmax(&h[a].v.d, &mut p);
                    p[target] -= 1.0;
                    axpy(g[0], &p, &mut h[a].g);
                }
            }
        }
    }
}

/// xorshift* : le hasard des poids initiaux et des rêves.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    /// Bornes incluses.
    pub fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}