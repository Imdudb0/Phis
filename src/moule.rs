//! Moules Σ-libres : unions de clauses reliant des positions.
pub const OPEN: u32 = u32::MAX;
const P_MAX: usize = 512;
const W_MAX: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Clause {
    /// (i, i+p) sur [lo, hi)
    Run { p: u32, lo: u32, hi: u32 },
    /// (a·r+b, c·r+d)
    Affine { a: u32, b: u32, c: u32, d: u32 },
    /// bloc de largeur w, tourné de s
    Block { w: u32, s: u32 },
    /// (i, n-1-i)
    Mirror,
}

impl Clause {
    /// Appelle f(i, j) avec i<j<n ; rend false dès que f rend false.
    pub fn edges(self, n: usize, mut f: impl FnMut(usize, usize) -> bool) -> bool {
        match self {
            Clause::Run { p, lo, hi } => {
                let (p, lo, hi) = (p as usize, lo as usize, (hi as usize).min(n));
                (lo..hi.saturating_sub(p)).all(|i| f(i, i + p))
            }
            Clause::Affine { a, b, c, d } => {
                for r in 0.. {
                    let i = a as usize * r + b as usize;
                    let j = c as usize * r + d as usize;
                    if i.max(j) >= n {
                        break;
                    }
                    if i != j && !f(i.min(j), i.max(j)) {
                        return false;
                    }
                }
                true
            }
            Clause::Block { w, s } => {
                let (w, s) = (w as usize, s as usize);
                for i in 0..n {
                    let j = (i / w + 1) * w + (i % w + s) % w;
                    if j < n && !f(i, j) {
                        return false;
                    }
                }
                true
            }
            Clause::Mirror => (0..n / 2).all(|i| f(i, n - 1 - i)),
        }
    }

    pub fn prefix_monotone(self) -> bool {
        self != Clause::Mirror
    }

    pub fn support(self, x: &[u32]) -> Option<usize> {
        let mut k = 0;
        self.edges(x.len(), |i, j| {
            k += 1;
            x[i] == x[j]
        })
        .then_some(k)
    }
}

/// Hypothèses cohérentes avec π(E), avec leur support.
pub fn candidates(x: &[u32]) -> Vec<(Clause, usize)> {
    let n = x.len();
    let mut out = Vec::new();
    // répétitions maximales
    for p in 1..=(n / 2).min(P_MAX) {
        let mut i = 0;
        while i + p < n {
            if x[i] != x[i + p] {
                i += 1;
                continue;
            }
            let lo = i;
            while i + p < n && x[i] == x[i + p] {
                i += 1;
            }
            let support = i - lo;
            if support >= p.max(2) {
                let hi = if i + p == n { OPEN } else { (i + p) as u32 };
                out.push((Clause::Run { p: p as u32, lo: lo as u32, hi }, support));
            }
        }
    }
    let forms: Vec<(u32, u32)> = (1..=4).flat_map(|a| (0..a).map(move |b| (a, b))).collect();
    let mut tpl = vec![Clause::Mirror];
    for (k, &(a, b)) in forms.iter().enumerate() {
        for &(c, d) in &forms[k + 1..] {
            tpl.push(Clause::Affine { a, b, c, d });
        }
    }
    for w in 2..=(n / 2).min(W_MAX) as u32 {
        for s in 1..w {
            tpl.push(Clause::Block { w, s });
        }
    }
    out.extend(
        tpl.into_iter()
            .filter_map(|t| t.support(x).filter(|&k| k >= 3).map(|k| (t, k))),
    );
    out
}

#[derive(Clone)]
pub struct Uf {
    p: Vec<u32>,
    pub df: usize,
}

impl Uf {
    pub fn new(n: usize) -> Self {
        Uf { p: (0..n as u32).collect(), df: 0 }
    }
    pub fn copy_from(&mut self, o: &Uf) {
        self.p.copy_from_slice(&o.p);
        self.df = o.df;
    }
    pub fn find(&mut self, mut i: usize) -> usize {
        while self.p[i] as usize != i {
            self.p[i] = self.p[self.p[i] as usize];
            i = self.p[i] as usize;
        }
        i
    }
    pub fn add(&mut self, c: Clause) {
        let n = self.p.len();
        c.edges(n, |i, j| {
            let (a, b) = (self.find(i), self.find(j));
            if a != b {
                self.p[a.max(b)] = a.min(b) as u32;
                self.df += 1;
            }
            true
        });
    }
    pub fn labels(&mut self) -> Vec<usize> {
        (0..self.p.len()).map(|i| self.find(i)).collect()
    }
}