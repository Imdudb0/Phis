//! La seule partie apprise : « t est-il l'effet de t-d ? ».
use std::{fs, io, path::Path};

pub const IN: usize = 7;
const HID: usize = 8;
const MAGIC: &[u8; 4] = b"PHIS";

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn weight(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32 - 0.5
    }
}

pub struct Net {
    w1: [[f32; IN + 1]; HID],
    w2: [f32; HID + 1],
}

impl Net {
    pub fn random(rng: &mut Rng) -> Self {
        let mut w1 = [[0.0; IN + 1]; HID];
        let mut w2 = [0.0; HID + 1];
        for w in w1.iter_mut().flatten().chain(w2.iter_mut()) {
            *w = rng.weight();
        }
        Self { w1, w2 }
    }

    fn forward(&self, x: &[f32; IN]) -> ([f32; HID], f32) {
        let mut h = [0.0; HID];
        for (out, w) in h.iter_mut().zip(&self.w1) {
            let z = x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() + w[IN];
            *out = z.tanh();
        }
        let z = h.iter().zip(&self.w2).map(|(a, b)| a * b).sum::<f32>() + self.w2[HID];
        (h, 1.0 / (1.0 + (-z).exp()))
    }

    pub fn score(&self, x: &[f32; IN]) -> f32 {
        self.forward(x).1
    }

    pub fn learn(&mut self, x: &[f32; IN], target: f32, rate: f32) {
        let (h, y) = self.forward(x);
        let err = target - y;
        for j in 0..HID {
            let back = err * self.w2[j] * (1.0 - h[j] * h[j]);
            for i in 0..IN {
                self.w1[j][i] += rate * back * x[i];
            }
            self.w1[j][IN] += rate * back;
            self.w2[j] += rate * err * h[j];
        }
        self.w2[HID] += rate * err;
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut bytes = MAGIC.to_vec();
        for w in self.w1.iter().flatten().chain(self.w2.iter()) {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(path, bytes)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let size = 4 + 4 * (HID * (IN + 1) + HID + 1);
        if bytes.len() != size || !bytes.starts_with(MAGIC) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "modèle .phis invalide"));
        }
        let mut values = bytes[4..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let mut w1 = [[0.0; IN + 1]; HID];
        let mut w2 = [0.0; HID + 1];
        for w in w1.iter_mut().flatten().chain(w2.iter_mut()) {
            *w = values.next().unwrap_or(0.0);
        }
        Ok(Self { w1, w2 })
    }
}