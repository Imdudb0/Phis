use crate::calib::Cfg;
use crate::theta::{LEN, Theta};
use std::{fs, io};

/// À changer à chaque modification de Φ_fix.
const PHI: &str = "phi1:runs512,affine4,block64,mirror;depth4,beam4;firstuse;M1,M3";
const HEAD: usize = 6 + 8 + 12 + 8;

pub struct Model {
    pub theta: Theta,
    pub cfg: Cfg,
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl Model {
    pub fn new(theta: Theta) -> Self {
        Model { theta, cfg: Cfg { b0: 40, b1: 999, alpha_inv: 100, seed: 0x5EED } }
    }

    pub fn save(&self, path: &str) -> io::Result<()> {
        let mut b = b"PHIS1\n".to_vec();
        b.extend(fnv(PHI.as_bytes()).to_le_bytes());
        for v in [self.cfg.b0, self.cfg.b1, self.cfg.alpha_inv] {
            b.extend(v.to_le_bytes());
        }
        b.extend(self.cfg.seed.to_le_bytes());
        for w in &self.theta.0 {
            b.extend(w.to_le_bytes());
        }
        let sum = fnv(&b);
        b.extend(sum.to_le_bytes());
        if let Some(dir) = std::path::Path::new(path).parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(path, b)
    }

    pub fn load(path: &str) -> io::Result<Self> {
        let b = fs::read(path)?;
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if b.len() != HEAD + 4 * LEN + 8 || &b[..6] != b"PHIS1\n" {
            return Err(bad("format .phis invalide"));
        }
        let (body, sum) = b.split_at(b.len() - 8);
        if fnv(body).to_le_bytes() != sum {
            return Err(bad("somme de contrôle fausse"));
        }
        if b[6..14] != fnv(PHI.as_bytes()).to_le_bytes() {
            return Err(bad("Φ_fix différent de celui du modèle"));
        }
        let at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let cfg = Cfg {
            b0: at(14),
            b1: at(18),
            alpha_inv: at(22),
            seed: u64::from_le_bytes(b[26..34].try_into().unwrap()),
        };
        if cfg.b0 == 0 || cfg.alpha_inv == 0 {
            return Err(bad("configuration invalide"));
        }
        let theta = Theta(
            b[HEAD..b.len() - 8]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        );
        Ok(Model { theta, cfg })
    }
}