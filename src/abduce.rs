//! Remonter de l'effet à la cause, dans l'ordre du temps.
use crate::memory::Memory;
use crate::net::{IN, Net};

pub struct Abduction {
    pub cause: Vec<u8>,
    /// mold[t] : élément de la cause qui explique la position t de l'effet.
    pub mold: Vec<usize>,
}

impl Abduction {
    /// Projection référentielle de la cause à travers le Mold.
    pub fn project(&self) -> Vec<u8> {
        self.mold.iter().map(|&k| self.cause[k]).collect()
    }
}

/// Relations seules (position, égalité) pour « t est l'effet de t-d ».
pub fn features(m: &Memory<'_>, t: usize, d: usize, previous: usize) -> [f32; IN] {
    let (n, run) = (m.len(), m.run(d));
    let flag = |b: bool| if b { 1.0 } else { 0.0 };
    [
        run as f32 / (run + 1) as f32,
        flag(run >= 2),                        // le successeur confirme
        flag(t + run == n),                    // rend compte de tout le reste
        flag(previous == d),                   // la cause agit toujours
        flag(run >= d.max(2)),                 // l'effet s'engendre lui-même
        run as f32 / (n - t) as f32,
        flag(t > d && m.eq(t - 1, t - 1 - d)), // passé partagé
    ]
}

pub fn abduce(x: &[u8], net: &Net) -> Abduction {
    let mut memory = Memory::new(x);
    let mut out = Abduction { cause: Vec::new(), mold: Vec::with_capacity(x.len()) };
    let mut previous = 0;
    for t in 0..x.len() {
        memory.step(t);
        let mut best: Option<(f32, usize)> = None;
        for d in 1..=t {
            if memory.run(d) == 0 {
                continue;
            }
            let p = net.score(&features(&memory, t, d, previous));
            // À égalité, l'antécédent le plus proche l'emporte.
            if p > 0.5 && best.is_none_or(|(q, _)| p > q) {
                best = Some((p, d));
            }
        }
        if let Some((_, d)) = best {
            let k = out.mold[t - d];
            out.mold.push(k);
            previous = d;
        } else {
            out.mold.push(out.cause.len());
            out.cause.push(x[t]);
            previous = 0;
        }
    }
    out
}