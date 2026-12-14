//! Substrat neuronal : aléa reproductible, perceptron multicouche, Adam.

use std::io::{self, Read, Write};

/// SplitMix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }

    /// Entier uniforme dans [lo, hi] (lo si l'intervalle est vide).
    pub fn range(&mut self, lo: i32, hi: i32) -> i32 {
        if hi <= lo {
            return lo;
        }
        lo + self.below((hi - lo + 1) as usize) as i32
    }

    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn chance(&mut self, p: f32) -> bool {
        self.unit() < p
    }
}

struct Layer {
    n_in: usize,
    n_out: usize,
    w: Vec<f32>,
    b: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl Layer {
    fn new(n_in: usize, n_out: usize, w: Vec<f32>, b: Vec<f32>) -> Self {
        let (nw, nb) = (w.len(), b.len());
        Self {
            n_in,
            n_out,
            w,
            b,
            gw: vec![0.0; nw],
            gb: vec![0.0; nb],
            mw: vec![0.0; nw],
            vw: vec![0.0; nw],
            mb: vec![0.0; nb],
            vb: vec![0.0; nb],
        }
    }
}

/// Activations d'une passe avant.
#[derive(Clone, Default)]
pub struct Trace(Vec<Vec<f32>>);

/// Perceptron : cachées en tanh, sortie scalaire linéaire.
pub struct Mlp {
    layers: Vec<Layer>,
    t: i32,
}

impl Mlp {
    /// `sizes` = [entrées, cachées..., 1].
    pub fn new(sizes: &[usize], rng: &mut Rng) -> Self {
        let layers = sizes
            .windows(2)
            .map(|s| {
                let (n_in, n_out) = (s[0], s[1]);
                let scale = (6.0 / (n_in + n_out) as f32).sqrt();
                let w = (0..n_in * n_out).map(|_| (rng.unit() * 2.0 - 1.0) * scale).collect();
                Layer::new(n_in, n_out, w, vec![0.0; n_out])
            })
            .collect();
        Self { layers, t: 0 }
    }

    pub fn inputs(&self) -> usize {
        self.layers[0].n_in
    }

    pub fn forward(&self, x: &[f32], trace: &mut Trace) -> f32 {
        let depth = self.layers.len();
        trace.0.resize(depth + 1, Vec::new());
        trace.0[0].clear();
        trace.0[0].extend_from_slice(x);
        for (i, l) in self.layers.iter().enumerate() {
            let (head, tail) = trace.0.split_at_mut(i + 1);
            let (input, out) = (&head[i], &mut tail[0]);
            out.clear();
            for j in 0..l.n_out {
                let row = &l.w[j * l.n_in..(j + 1) * l.n_in];
                let s = row.iter().zip(input).fold(l.b[j], |s, (w, a)| s + w * a);
                out.push(if i + 1 < depth { s.tanh() } else { s });
            }
        }
        trace.0[depth][0]
    }

    /// Accumule le gradient pour dL/dsortie = `dout`.
    pub fn backward(&mut self, trace: &Trace, dout: f32) {
        let depth = self.layers.len();
        let mut delta = vec![dout];
        for i in (0..depth).rev() {
            if i + 1 < depth {
                for (d, o) in delta.iter_mut().zip(&trace.0[i + 1]) {
                    *d *= 1.0 - o * o;
                }
            }
            let l = &mut self.layers[i];
            let input = &trace.0[i];
            let mut below = vec![0.0; l.n_in];
            for (j, &d) in delta.iter().enumerate() {
                l.gb[j] += d;
                let base = j * l.n_in;
                for k in 0..l.n_in {
                    l.gw[base + k] += d * input[k];
                    below[k] += l.w[base + k] * d;
                }
            }
            delta = below;
        }
    }

    /// Pas d'Adam sur le gradient accumulé, multiplié par `scale`.
    pub fn step(&mut self, lr: f32, scale: f32) {
        self.t += 1;
        let k = (lr, scale, 1.0 - 0.9f32.powi(self.t), 1.0 - 0.999f32.powi(self.t));
        for l in &mut self.layers {
            adam(&mut l.w, &mut l.gw, &mut l.mw, &mut l.vw, k);
            adam(&mut l.b, &mut l.gb, &mut l.mb, &mut l.vb, k);
        }
    }

    pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&(self.layers.len() as u32).to_le_bytes())?;
        for l in &self.layers {
            out.write_all(&(l.n_in as u32).to_le_bytes())?;
            out.write_all(&(l.n_out as u32).to_le_bytes())?;
            for v in l.w.iter().chain(&l.b) {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(())
    }

    pub fn read(inp: &mut impl Read) -> io::Result<Self> {
        let depth = read_u32(inp)? as usize;
        if depth == 0 || depth > 8 {
            return Err(bad("nombre de couches"));
        }
        let mut layers = Vec::with_capacity(depth);
        for _ in 0..depth {
            let n_in = read_u32(inp)? as usize;
            let n_out = read_u32(inp)? as usize;
            if n_in == 0 || n_out == 0 || n_in > 4096 || n_out > 4096 {
                return Err(bad("taille de couche"));
            }
            let w = read_f32s(inp, n_in * n_out)?;
            let b = read_f32s(inp, n_out)?;
            layers.push(Layer::new(n_in, n_out, w, b));
        }
        Ok(Self { layers, t: 0 })
    }
}

fn adam(p: &mut [f32], g: &mut [f32], m: &mut [f32], v: &mut [f32], k: (f32, f32, f32, f32)) {
    let (lr, scale, c1, c2) = k;
    for i in 0..p.len() {
        let gi = g[i] * scale;
        m[i] = 0.9 * m[i] + 0.1 * gi;
        v[i] = 0.999 * v[i] + 0.001 * gi * gi;
        p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + 1e-8);
        g[i] = 0.0;
    }
}

pub fn softmax(z: &mut [f32]) {
    let top = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in z.iter_mut() {
        *v = (*v - top).exp();
        sum += *v;
    }
    z.iter_mut().for_each(|v| *v /= sum);
}

pub fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("modèle illisible : {what}"))
}

pub fn read_u32(inp: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    inp.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32s(inp: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
    let mut buf = vec![0u8; n * 4];
    inp.read_exact(&mut buf)?;
    Ok(buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}