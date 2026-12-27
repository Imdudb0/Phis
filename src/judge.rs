//! Φ_fix : comparateur figé, sous forme matricielle.
use crate::moule::Clause;

struct Bits {
    w: usize,
    d: Vec<u64>,
}

impl Bits {
    fn new(n: usize) -> Self {
        let w = n.div_ceil(64);
        Bits { w, d: vec![0; w * n] }
    }
    fn set(&mut self, i: usize, j: usize) {
        self.d[i * self.w + j / 64] |= 1 << (j % 64);
    }
    fn get(&self, i: usize, j: usize) -> bool {
        self.d[i * self.w + j / 64] >> (j % 64) & 1 == 1
    }
    fn row(&self, i: usize) -> &[u64] {
        &self.d[i * self.w..(i + 1) * self.w]
    }
}

/// Q = EqCl(A) par propagation de frontière (vecteur × matrice booléenne).
fn closure(a: &Bits, n: usize) -> Bits {
    let mut q = Bits::new(n);
    let mut done = vec![false; n];
    for i in 0..n {
        if done[i] {
            continue;
        }
        let mut reach = vec![0u64; a.w];
        reach[i / 64] |= 1 << (i % 64);
        let mut stack = vec![i];
        let mut members = Vec::new();
        while let Some(k) = stack.pop() {
            members.push(k);
            for (wi, (&row, seen)) in a.row(k).iter().zip(reach.iter_mut()).enumerate() {
                let mut new = row & !*seen;
                *seen |= new;
                while new != 0 {
                    stack.push(wi * 64 + new.trailing_zeros() as usize);
                    new &= new - 1;
                }
            }
        }
        for m in members {
            done[m] = true;
            q.d[m * q.w..(m + 1) * q.w].copy_from_slice(&reach);
        }
    }
    q
}

pub struct Verdict {
    pub c: Vec<u8>,
    pub pos: Vec<usize>,
    pub rho: Vec<Option<usize>>,
}

/// Moule → (W_P, W_ρ), sans aucun octet.
pub fn compile(moule: &[Clause], n: usize) -> (Vec<usize>, Vec<Option<usize>>) {
    let mut a = Bits::new(n);
    for cl in moule {
        cl.edges(n, |i, j| {
            a.set(i, j);
            a.set(j, i);
            true
        });
    }
    let q = closure(&a, n);
    // M3 : germe_i = [(Q ⊙ L)_i·1 = 0 ∧ (Q·1)_i ≥ 2], L_ij = [j < i]
    let mut src = Vec::new(); // (premier témoin, source)
    for i in 0..n {
        let lower = (0..i).any(|j| q.get(i, j));
        let degree: u32 = q.row(i).iter().map(|w| w.count_ones()).sum();
        if !lower && degree >= 2 {
            let witness = (i + 1..n).find(|&j| q.get(i, j)).unwrap_or(n);
            src.push((witness, i));
        }
    }
    src.sort(); // firstUse
    let pos: Vec<usize> = src.iter().map(|&(_, s)| s).collect();
    let rho = (0..n).map(|j| pos.iter().position(|&s| q.get(j, s))).collect();
    (pos, rho)
}

/// Δ : la trace n'est pas un argument.
pub fn rebuild(rho: &[Option<usize>], c: &[u8]) -> Vec<Option<u8>> {
    rho.iter().map(|r| r.map(|s| c[s])).collect()
}

pub fn judge(moule: &[Clause], e: &[u8]) -> Option<Verdict> {
    let (pos, rho) = compile(moule, e.len());
    let c: Vec<u8> = pos.iter().map(|&p| e[p]).collect();
    let mismatch = rebuild(&rho, &c)
        .iter()
        .zip(e)
        .filter(|(h, b)| h.is_some_and(|x| x != **b))
        .count();
    (!c.is_empty() && mismatch == 0).then_some(Verdict { c, pos, rho })
}