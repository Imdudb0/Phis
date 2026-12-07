#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var(pub usize);

#[derive(Clone, Copy)]
enum Op {
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Neg(usize),
    Scale(usize, f64),
    AddConst(usize, f64),
    Exp(usize),
    LnSafe(usize),
    Log2Safe(usize),
    Sigmoid(usize),
    Tanh(usize),
    Relu(usize),
    Abs(usize),
    SqrtSafe(usize),
    Min2(usize, usize),
    Max2(usize, usize),
    Clamp(usize, f64, f64),
    StraightThrough(usize), // valeur = hard_val, dérivée = 1 par rapport à input
}

#[derive(Clone, Copy)]
struct Node {
    val: f64,
    op: Op,
}

pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(65_536),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn val(&self, v: Var) -> f64 {
        self.nodes[v.0].val
    }

    #[inline]
    fn push(&mut self, val: f64, op: Op) -> Var {
        let id = self.nodes.len();
        self.nodes.push(Node { val, op });
        Var(id)
    }

    #[inline]
    pub fn leaf(&mut self, val: f64) -> Var {
        self.push(val, Op::Leaf)
    }

    #[inline]
    pub fn constant(&mut self, val: f64) -> Var {
        self.push(val, Op::Leaf)
    }

    #[inline]
    pub fn detach(&mut self, v: Var) -> Var {
        let x = self.val(v);
        self.push(x, Op::Leaf)
    }

    #[inline]
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let v = self.val(a) + self.val(b);
        self.push(v, Op::Add(a.0, b.0))
    }

    #[inline]
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        let v = self.val(a) - self.val(b);
        self.push(v, Op::Sub(a.0, b.0))
    }

    #[inline]
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let v = self.val(a) * self.val(b);
        self.push(v, Op::Mul(a.0, b.0))
    }

    #[inline]
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        let bv = self.val(b);
        let safe_b = if bv.abs() < 1e-30 {
            if bv >= 0.0 { 1e-30 } else { -1e-30 }
        } else {
            bv
        };
        let v = self.val(a) / safe_b;
        self.push(v, Op::Div(a.0, b.0))
    }

    #[inline]
    pub fn neg(&mut self, a: Var) -> Var {
        let v = -self.val(a);
        self.push(v, Op::Neg(a.0))
    }

    #[inline]
    pub fn scale(&mut self, a: Var, s: f64) -> Var {
        let v = self.val(a) * s;
        self.push(v, Op::Scale(a.0, s))
    }

    #[inline]
    pub fn add_const(&mut self, a: Var, c: f64) -> Var {
        let v = self.val(a) + c;
        self.push(v, Op::AddConst(a.0, c))
    }

    #[inline]
    pub fn exp(&mut self, a: Var) -> Var {
        let x = self.val(a).clamp(-80.0, 80.0);
        self.push(x.exp(), Op::Exp(a.0))
    }

    #[inline]
    pub fn ln_safe(&mut self, a: Var) -> Var {
        let x = self.val(a).max(1e-30);
        self.push(x.ln(), Op::LnSafe(a.0))
    }

    #[inline]
    pub fn log2_safe(&mut self, a: Var) -> Var {
        let x = self.val(a).max(1e-30);
        self.push(x.log2(), Op::Log2Safe(a.0))
    }

    #[inline]
    pub fn sigmoid(&mut self, a: Var) -> Var {
        let x = self.val(a);
        let s = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let z = x.exp();
            z / (1.0 + z)
        };
        self.push(s, Op::Sigmoid(a.0))
    }

    #[inline]
    pub fn tanh(&mut self, a: Var) -> Var {
        let t = self.val(a).tanh();
        self.push(t, Op::Tanh(a.0))
    }

    #[inline]
    pub fn relu(&mut self, a: Var) -> Var {
        let x = self.val(a);
        self.push(if x > 0.0 { x } else { 0.0 }, Op::Relu(a.0))
    }

    #[inline]
    pub fn abs(&mut self, a: Var) -> Var {
        let x = self.val(a);
        self.push(x.abs(), Op::Abs(a.0))
    }

    #[inline]
    pub fn sqrt_safe(&mut self, a: Var) -> Var {
        let x = self.val(a).max(0.0);
        self.push(x.sqrt(), Op::SqrtSafe(a.0))
    }

    #[inline]
    pub fn min2(&mut self, a: Var, b: Var) -> Var {
        let va = self.val(a);
        let vb = self.val(b);
        self.push(if va <= vb { va } else { vb }, Op::Min2(a.0, b.0))
    }

    #[inline]
    pub fn max2(&mut self, a: Var, b: Var) -> Var {
        let va = self.val(a);
        let vb = self.val(b);
        self.push(if va >= vb { va } else { vb }, Op::Max2(a.0, b.0))
    }

    #[inline]
    pub fn clamp(&mut self, a: Var, lo: f64, hi: f64) -> Var {
        let v = self.val(a).clamp(lo, hi);
        self.push(v, Op::Clamp(a.0, lo, hi))
    }

    pub fn sum(&mut self, xs: &[Var]) -> Var {
        if xs.is_empty() {
            return self.constant(0.0);
        }
        let mut acc = xs[0];
        for &x in &xs[1..] {
            acc = self.add(acc, x);
        }
        acc
    }

    pub fn dot(&mut self, a: &[Var], b: &[Var]) -> Var {
        assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return self.constant(0.0);
        }
        let mut acc = self.mul(a[0], b[0]);
        for i in 1..a.len() {
            let p = self.mul(a[i], b[i]);
            acc = self.add(acc, p);
        }
        acc
    }

    pub fn softmax(&mut self, logits: &[Var]) -> Vec<Var> {
        assert!(!logits.is_empty());
        let mut m = f64::NEG_INFINITY;
        for &v in logits {
            let x = self.val(v);
            if x > m {
                m = x;
            }
        }
        let mut exps = Vec::with_capacity(logits.len());
        for &v in logits {
            let shifted = self.add_const(v, -m);
            exps.push(self.exp(shifted));
        }
        let denom = self.sum(&exps);
        let mut probs = Vec::with_capacity(logits.len());
        for e in exps {
            probs.push(self.div(e, denom));
        }
        probs
    }

    pub fn logsumexp(&mut self, logits: &[Var]) -> Var {
        assert!(!logits.is_empty());
        let mut m = f64::NEG_INFINITY;
        for &v in logits {
            let x = self.val(v);
            if x > m {
                m = x;
            }
        }
        let mut exps = Vec::with_capacity(logits.len());
        for &v in logits {
            let shifted = self.add_const(v, -m);
            exps.push(self.exp(shifted));
        }
        let s = self.sum(&exps);
        let ls = self.ln_safe(s);
        self.add_const(ls, m)
    }

    /// Estimateur Straight-Through exact :
    /// forward = one_hot(argmax(probs)), backward = identité sur probs.
    pub fn straight_through_onehot(&mut self, probs: &[Var]) -> Vec<Var> {
        assert!(!probs.is_empty());
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &p) in probs.iter().enumerate() {
            let v = self.val(p);
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let mut out = Vec::with_capacity(probs.len());
        for (i, &p) in probs.iter().enumerate() {
            let hard = if i == best_i { 1.0 } else { 0.0 };
            out.push(self.push(hard, Op::StraightThrough(p.0)));
        }
        out
    }

    pub fn entropy2(&mut self, p: Var) -> Var {
        let pc = self.clamp(p, 1e-12, 1.0 - 1e-12);
        let one = self.constant(1.0);
        let q = self.sub(one, pc);
        let lp = self.log2_safe(pc);
        let lq = self.log2_safe(q);
        let t1 = self.mul(pc, lp);
        let t2 = self.mul(q, lq);
        let s = self.add(t1, t2);
        self.neg(s)
    }

    pub fn jsd_bernoulli(&mut self, p: Var, q: Var) -> Var {
        let pq = self.add(p, q);
        let m = self.scale(pq, 0.5);
        let hm = self.entropy2(m);
        let hp = self.entropy2(p);
        let hq = self.entropy2(q);
        let avg = self.add(hp, hq);
        let avg_h = self.scale(avg, 0.5);
        let diff = self.sub(hm, avg_h);
        self.relu(diff)
    }
    
    pub fn backward_seeded(&self, root: Var, extra: &[(Var, f64)]) -> Vec<f64> {
        let n = self.nodes.len();
        let mut grads = vec![0.0f64; n];
        grads[root.0] += 1.0;
        let mut start = root.0;
        for &(v, g) in extra {
            grads[v.0] += g;
            start = start.max(v.0);
        }
        let inv_ln2 = 1.0 / std::f64::consts::LN_2;
        for idx in (0..=start).rev() {
            let g = grads[idx];
            if g == 0.0 { continue; }
            let node = self.nodes[idx];
            match node.op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    grads[a] += g;
                    grads[b] += g;
                }
                Op::Sub(a, b) => {
                    grads[a] += g;
                    grads[b] -= g;
                }
                Op::Mul(a, b) => {
                    grads[a] += g * self.nodes[b].val;
                    grads[b] += g * self.nodes[a].val;
                }
                Op::Div(a, b) => {
                    let bv = self.nodes[b].val;
                    let safe_b = if bv.abs() < 1e-30 {
                        if bv >= 0.0 { 1e-30 } else { -1e-30 }
                    } else {
                        bv
                    };
                    grads[a] += g / safe_b;
                    grads[b] -= g * self.nodes[a].val / (safe_b * safe_b);
                }
                Op::Neg(a) => {
                    grads[a] -= g;
                }
                Op::Scale(a, s) => {
                    grads[a] += g * s;
                }
                Op::AddConst(a, _) => {
                    grads[a] += g;
                }
                Op::Exp(a) => {
                    let x = self.nodes[a].val;
                    if x > -80.0 && x < 80.0 {
                        grads[a] += g * node.val;
                    }
                }
                Op::LnSafe(a) => {
                    let x = self.nodes[a].val;
                    if x > 1e-30 {
                        grads[a] += g / x;
                    }
                }
                Op::Log2Safe(a) => {
                    let x = self.nodes[a].val;
                    if x > 1e-30 {
                        grads[a] += g * inv_ln2 / x;
                    }
                }
                Op::Sigmoid(a) => {
                    let s = node.val;
                    grads[a] += g * s * (1.0 - s);
                }
                Op::Tanh(a) => {
                    let t = node.val;
                    grads[a] += g * (1.0 - t * t);
                }
                Op::Relu(a) => {
                    if self.nodes[a].val > 0.0 {
                        grads[a] += g;
                    }
                }
                Op::Abs(a) => {
                    let x = self.nodes[a].val;
                    if x > 0.0 {
                        grads[a] += g;
                    } else if x < 0.0 {
                        grads[a] -= g;
                    }
                }
                Op::SqrtSafe(a) => {
                    let x = self.nodes[a].val;
                    if x > 1e-24 {
                        grads[a] += g / (2.0 * node.val.max(1e-12));
                    }
                }
                Op::Min2(a, b) => {
                    let va = self.nodes[a].val;
                    let vb = self.nodes[b].val;
                    if va < vb {
                        grads[a] += g;
                    } else if vb < va {
                        grads[b] += g;
                    } else {
                        grads[a] += 0.5 * g;
                        grads[b] += 0.5 * g;
                    }
                }
                Op::Max2(a, b) => {
                    let va = self.nodes[a].val;
                    let vb = self.nodes[b].val;
                    if va > vb {
                        grads[a] += g;
                    } else if vb > va {
                        grads[b] += g;
                    } else {
                        grads[a] += 0.5 * g;
                        grads[b] += 0.5 * g;
                    }
                }
                Op::Clamp(a, lo, hi) => {
                    let x = self.nodes[a].val;
                    if x > lo && x < hi {
                        grads[a] += g;
                    }
                }
                Op::StraightThrough(a) => {
                    grads[a] += g;
                }
            }
        }
        grads
    }

    pub fn backward(&self, root: Var) -> Vec<f64> {
        self.backward_seeded(root, &[])
    }
}

pub struct AdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    t: u64,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl AdamW {
    pub fn new(n: usize, lr: f64, weight_decay: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            t: 0,
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    /// Maximisation (gradient ascent) sur l'objectif J : params += lr * step
    pub fn step_ascent(&mut self, params: &mut [f64], grads: &[f64], max_grad_norm: f64) -> f64 {
        assert_eq!(params.len(), grads.len());
        assert_eq!(params.len(), self.m.len());

        let mut norm_sq = 0.0;
        for &g in grads {
            if !g.is_finite() {
                return f64::NAN;
            }
            norm_sq += g * g;
        }
        let grad_norm = norm_sq.sqrt();
        let scale = if max_grad_norm > 0.0 && grad_norm > max_grad_norm {
            max_grad_norm / grad_norm
        } else {
            1.0
        };

        self.t += 1;
        let b1_corr = 1.0 - self.beta1.powi(self.t as i32);
        let b2_corr = 1.0 - self.beta2.powi(self.t as i32);

        for i in 0..params.len() {
            let g = grads[i] * scale;
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            // Weight decay découplé + montée de gradient
            params[i] *= 1.0 - self.lr * self.weight_decay;
            params[i] += self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
        grad_norm
    }
}

/// PRNG déterministe XorShift64* (zéro dépendance externe)
#[derive(Clone)]
pub struct Rng64(pub u64);

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    /// Gaussienne standard par Box-Muller
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}