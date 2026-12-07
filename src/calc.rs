use crate::autodiff::{Tape, Var};

pub trait Calc {
    type V: Copy;

    fn cst(&mut self, x: f64) -> Self::V;
    fn val(&self, v: Self::V) -> f64;

    fn add(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn sub(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn mul(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn div(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn scale(&mut self, a: Self::V, s: f64) -> Self::V;
    fn addc(&mut self, a: Self::V, c: f64) -> Self::V;
    fn neg(&mut self, a: Self::V) -> Self::V;

    fn sigmoid(&mut self, a: Self::V) -> Self::V;
    fn log2s(&mut self, a: Self::V) -> Self::V;
    fn relu(&mut self, a: Self::V) -> Self::V;

    fn sum(&mut self, xs: &[Self::V]) -> Self::V {
        if xs.is_empty() {
            return self.cst(0.0);
        }
        let mut acc = xs[0];
        for &x in &xs[1..] {
            acc = self.add(acc, x);
        }
        acc
    }

    fn exp_neg(&mut self, a: Self::V) -> Self::V;
    fn pow_pos(&mut self, a: Self::V, p: f64) -> Self::V;

    fn exp(&mut self, a: Self::V) -> Self::V;
    fn ln(&mut self, a: Self::V) -> Self::V;
    fn tanh(&mut self, a: Self::V) -> Self::V;
    fn abs(&mut self, a: Self::V) -> Self::V;
    fn min2(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn max2(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn clamp(&mut self, a: Self::V, lo: f64, hi: f64) -> Self::V;

    fn softmax(&mut self, logits: &[Self::V]) -> Vec<Self::V> {
        let m = logits.iter().map(|&v| self.val(v)).fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<_> = logits.iter().map(|&v| { let s = self.addc(v, -m); self.exp(s) }).collect();
        let den = self.sum(&ex);
        ex.into_iter().map(|e| self.div(e, den)).collect()
    }
    fn dot(&mut self, a: &[Self::V], b: &[Self::V]) -> Self::V {
        let mut acc = self.cst(0.0);
        for i in 0..a.len() { let x = self.mul(a[i], b[i]); acc = self.add(acc, x); }
        acc
    }
    
    fn st_onehot(&mut self, probs: &[Self::V]) -> Vec<Self::V>;

    fn logsumexp(&mut self, logits: &[Self::V]) -> Self::V {
        let m = logits.iter().map(|&v| self.val(v)).fold(f64::NEG_INFINITY, f64::max);
        let mut acc = self.cst(0.0);
        for &v in logits {
            let s = self.addc(v, -m);
            let e = self.exp(s);
            acc = self.add(acc, e);
        }
        let l = self.ln(acc);
        self.addc(l, m)
    }
}

// ---------------------------------------------------------------------------

pub struct F64;

#[inline]
fn sig(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

impl Calc for F64 {
    type V = f64;

    #[inline] fn cst(&mut self, x: f64) -> f64 { x }
    #[inline] fn val(&self, v: f64) -> f64 { v }
    #[inline] fn add(&mut self, a: f64, b: f64) -> f64 { a + b }
    #[inline] fn sub(&mut self, a: f64, b: f64) -> f64 { a - b }
    #[inline] fn mul(&mut self, a: f64, b: f64) -> f64 { a * b }
    #[inline] fn div(&mut self, a: f64, b: f64) -> f64 {
        a / if b.abs() < 1e-30 { if b >= 0.0 { 1e-30 } else { -1e-30 } } else { b }
    }
    #[inline] fn scale(&mut self, a: f64, s: f64) -> f64 { a * s }
    #[inline] fn addc(&mut self, a: f64, c: f64) -> f64 { a + c }
    #[inline] fn neg(&mut self, a: f64) -> f64 { -a }
    #[inline] fn sigmoid(&mut self, a: f64) -> f64 { sig(a) }
    #[inline] fn log2s(&mut self, a: f64) -> f64 { a.max(1e-30).log2() }
    #[inline] fn relu(&mut self, a: f64) -> f64 { if a > 0.0 { a } else { 0.0 } }
    #[inline] fn exp(&mut self, a: f64) -> f64 { a.clamp(-80.0, 80.0).exp() }
    #[inline] fn ln(&mut self, a: f64) -> f64 { a.max(1e-30).ln() }
    #[inline] fn tanh(&mut self, a: f64) -> f64 { a.tanh() }
    #[inline] fn abs(&mut self, a: f64) -> f64 { a.abs() }
    #[inline] fn min2(&mut self, a: f64, b: f64) -> f64 { a.min(b) }
    #[inline] fn max2(&mut self, a: f64, b: f64) -> f64 { a.max(b) }
    #[inline] fn clamp(&mut self, a: f64, lo: f64, hi: f64) -> f64 { a.clamp(lo, hi) }
    #[inline] fn exp_neg(&mut self, a: f64) -> f64 { (-a).clamp(-80.0, 80.0).exp() }
    #[inline] fn pow_pos(&mut self, a: f64, p: f64) -> f64 {
        let l = a.max(1e-30).ln();
        (l * p).clamp(-80.0, 80.0).exp()
    }
    #[inline]
    fn st_onehot(&mut self, probs: &[f64]) -> Vec<f64> {
        let mut bi = 0usize; let mut bv = f64::NEG_INFINITY;
        for (i, &p) in probs.iter().enumerate() { if p > bv { bv = p; bi = i; } }
        (0..probs.len()).map(|i| if i == bi { 1.0 } else { 0.0 }).collect()
    }
}

// ---------------------------------------------------------------------------

pub struct OnTape<'a> {
    pub tape: &'a mut Tape,
}

impl<'a> OnTape<'a> {
    #[inline]
    pub fn new(tape: &'a mut Tape) -> Self { Self { tape } }
}

impl<'a> Calc for OnTape<'a> {
    type V = Var;

    #[inline] fn cst(&mut self, x: f64) -> Var { self.tape.constant(x) }
    #[inline] fn val(&self, v: Var) -> f64 { self.tape.val(v) }
    #[inline] fn add(&mut self, a: Var, b: Var) -> Var { self.tape.add(a, b) }
    #[inline] fn sub(&mut self, a: Var, b: Var) -> Var { self.tape.sub(a, b) }
    #[inline] fn mul(&mut self, a: Var, b: Var) -> Var { self.tape.mul(a, b) }
    #[inline] fn div(&mut self, a: Var, b: Var) -> Var { self.tape.div(a, b) }
    #[inline] fn scale(&mut self, a: Var, s: f64) -> Var { self.tape.scale(a, s) }
    #[inline] fn addc(&mut self, a: Var, c: f64) -> Var { self.tape.add_const(a, c) }
    #[inline] fn neg(&mut self, a: Var) -> Var { self.tape.neg(a) }
    #[inline] fn sigmoid(&mut self, a: Var) -> Var { self.tape.sigmoid(a) }
    #[inline] fn log2s(&mut self, a: Var) -> Var { self.tape.log2_safe(a) }
    #[inline] fn relu(&mut self, a: Var) -> Var { self.tape.relu(a) }
    #[inline] fn exp(&mut self, a: Var) -> Var { self.tape.exp(a) }
    #[inline] fn ln(&mut self, a: Var) -> Var { self.tape.ln_safe(a) }
    #[inline] fn tanh(&mut self, a: Var) -> Var { self.tape.tanh(a) }
    #[inline] fn abs(&mut self, a: Var) -> Var { self.tape.abs(a) }
    #[inline] fn min2(&mut self, a: Var, b: Var) -> Var { self.tape.min2(a, b) }
    #[inline] fn max2(&mut self, a: Var, b: Var) -> Var { self.tape.max2(a, b) }
    #[inline] fn clamp(&mut self, a: Var, lo: f64, hi: f64) -> Var { self.tape.clamp(a, lo, hi) }
    #[inline] fn exp_neg(&mut self, a: Var) -> Var { let n = self.tape.neg(a); self.tape.exp(n) }   
    #[inline] fn pow_pos(&mut self, a: Var, p: f64) -> Var {
        let l = self.tape.ln_safe(a);
        let lp = self.tape.scale(l, p);
        self.tape.exp(lp)
    }   
    #[inline]
    fn st_onehot(&mut self, probs: &[Var]) -> Vec<Var> { self.tape.straight_through_onehot(probs) }
}