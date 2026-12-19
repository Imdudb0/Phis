//! Binary `.phis` format (§30.1) with FIPS 180-4 SHA-256 integrity verification.
//!
//! Layout (little-endian):
//! - bytes 0..6   : magic `PHIS\x00\x01`
//! - bytes 6..8   : version (`u16`, currently `1`)
//! - bytes 8..40  : SHA-256 checksum over bytes `40..end`
//! - descriptor   : 10 x `u32` (d_phi, q, q_c, q_a, d, d_ff, layers, heads, n_bar, lambda_bar)
//! - flags        : 4 x `u8` (ln_affine, obs_gate, sliding_mode, dtype_moule)
//! - capacity     : d1 (`u32`), d2 (`u32`), m_c_inf (`u32`), fold_1d (`u8`), key_mode (`u8`), reserved (`u16`=0)
//! - keys         : if key_mode == 1, A (`d1*d1` x f64) + B (`d2*d2` x f64)
//! - weights      : num_params (`u64`) + `num_params` x `f32`
//! - metadata     : has_meta (`u8`, 0 or 1); if 1: m_c_tr (`u32`), tau_final (`f32`), cov_cert (`f32`)
//!
//! Note: `q_a`, `num_params`, f64 storage for keys, and `has_meta` are explicit concretizations of §30.1.

use std::fs;
use std::path::Path;

use crate::memory::KeyMatrices;
use crate::params::{KeyMode, ModelConfig, Theta, is_orthogonal};
use crate::phi::{DTypeMoule, PhiSpec, SlidingMode};
use crate::sha256;

pub const MAGIC: &[u8; 6] = b"PHIS\x00\x01";
pub const FORMAT_VERSION: u16 = 1;

#[derive(Clone, Debug, Default)]
pub struct PhisMeta {
    pub m_c_tr: u32,
    pub tau_final: f32,
    pub cov_cert: f32,
}

#[derive(Clone, Debug)]
pub struct PhisModel {
    pub cfg: ModelConfig,
    pub theta: Theta,
    pub keys: KeyMatrices,
    pub meta: Option<PhisMeta>,
}

impl PhisModel {
    pub fn new(cfg: ModelConfig, theta: Theta, keys: KeyMatrices, meta: Option<PhisMeta>) -> Result<Self, String> {
        cfg.validate()?;
        if theta.data.len() != cfg.param_count() {
            return Err(format!(
                "theta length mismatch: got {}, expected {}",
                theta.data.len(),
                cfg.param_count()
            ));
        }
        match (&cfg.key_mode, &keys) {
            (KeyMode::Identity, KeyMatrices::Identity) => {}
            (KeyMode::Orthogonal, KeyMatrices::Orthogonal { a, b, d1, d2 }) => {
                if *d1 != cfg.d1 || *d2 != cfg.d2 {
                    return Err("orthogonal key matrix dimensions do not match cfg.(d1, d2)".to_string());
                }
                if !is_orthogonal(a, *d1, 1e-9) || !is_orthogonal(b, *d2, 1e-9) {
                    return Err("key matrices A or B fail orthogonality check (tol=1e-9)".to_string());
                }
            }
            _ => return Err("cfg.key_mode and KeyMatrices variant mismatch".to_string()),
        }
        Ok(Self {
            cfg,
            theta,
            keys,
            meta,
        })
    }

    pub fn encode_bytes(&self) -> Result<Vec<u8>, String> {
        self.cfg.validate()?;
        if self.theta.data.len() != self.cfg.param_count() {
            return Err("theta length does not match cfg.param_count()".to_string());
        }
        let mut payload = Vec::with_capacity(64 + self.theta.data.len() * 4);
        let descriptor: [u32; 10] = [
            self.cfg.phi.dim() as u32,
            self.cfg.phi.q as u32,
            self.cfg.phi.q_c as u32,
            self.cfg.phi.q_a as u32,
            self.cfg.d as u32,
            self.cfg.d_ff as u32,
            self.cfg.layers as u32,
            self.cfg.heads as u32,
            self.cfg.n_bar as u32,
            self.cfg.lambda_bar as u32,
        ];
        for v in descriptor {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        payload.push(u8::from(self.cfg.ln_affine));
        payload.push(u8::from(self.cfg.obs_gate));
        payload.push(self.cfg.sliding_mode as u8);
        payload.push(self.cfg.dtype_moule as u8);

        payload.extend_from_slice(&(self.cfg.d1 as u32).to_le_bytes());
        payload.extend_from_slice(&(self.cfg.d2 as u32).to_le_bytes());
        payload.extend_from_slice(&(self.cfg.m_c_inf as u32).to_le_bytes());
        payload.push(u8::from(self.cfg.fold_1d));
        payload.push(self.cfg.key_mode as u8);
        payload.extend_from_slice(&0u16.to_le_bytes());

        if let KeyMatrices::Orthogonal { a, b, d1, d2 } = &self.keys {
            if *d1 != self.cfg.d1 || *d2 != self.cfg.d2 {
                return Err("key dimensions mismatch".to_string());
            }
            for &x in a {
                payload.extend_from_slice(&x.to_le_bytes());
            }
            for &x in b {
                payload.extend_from_slice(&x.to_le_bytes());
            }
        }

        payload.extend_from_slice(&(self.theta.data.len() as u64).to_le_bytes());
        for &w in &self.theta.data {
            if !w.is_finite() {
                return Err("refusing to serialize non-finite weight".to_string());
            }
            payload.extend_from_slice(&w.to_le_bytes());
        }

        match &self.meta {
            Some(m) => {
                payload.push(1u8);
                payload.extend_from_slice(&m.m_c_tr.to_le_bytes());
                payload.extend_from_slice(&m.tau_final.to_le_bytes());
                payload.extend_from_slice(&m.cov_cert.to_le_bytes());
            }
            None => payload.push(0u8),
        }

        let sum = sha256::digest(&payload);
        let mut out = Vec::with_capacity(40 + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&sum);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 40 {
            return Err("truncated .phis file (< 40-byte header)".to_string());
        }
        if &bytes[0..6] != MAGIC {
            return Err("invalid .phis magic header".to_string());
        }
        let ver = u16::from_le_bytes([bytes[6], bytes[7]]);
        if ver != FORMAT_VERSION {
            return Err(format!("unsupported .phis version: {ver}"));
        }
        let mut expected_sum = [0u8; 32];
        expected_sum.copy_from_slice(&bytes[8..40]);
        let payload = &bytes[40..];
        let actual_sum = sha256::digest(payload);
        if expected_sum != actual_sum {
            return Err("SHA-256 checksum mismatch in .phis file".to_string());
        }

        let mut cur = 0usize;
        let read_u8 = |c: &mut usize| -> Result<u8, String> {
            if *c + 1 > payload.len() {
                return Err("unexpected EOF reading u8".to_string());
            }
            let v = payload[*c];
            *c += 1;
            Ok(v)
        };
        let read_u16 = |c: &mut usize| -> Result<u16, String> {
            if *c + 2 > payload.len() {
                return Err("unexpected EOF reading u16".to_string());
            }
            let v = u16::from_le_bytes([payload[*c], payload[*c + 1]]);
            *c += 2;
            Ok(v)
        };
        let read_u32 = |c: &mut usize| -> Result<u32, String> {
            if *c + 4 > payload.len() {
                return Err("unexpected EOF reading u32".to_string());
            }
            let v = u32::from_le_bytes([
                payload[*c],
                payload[*c + 1],
                payload[*c + 2],
                payload[*c + 3],
            ]);
            *c += 4;
            Ok(v)
        };
        let read_u64 = |c: &mut usize| -> Result<u64, String> {
            if *c + 8 > payload.len() {
                return Err("unexpected EOF reading u64".to_string());
            }
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&payload[*c..*c + 8]);
            *c += 8;
            Ok(u64::from_le_bytes(arr))
        };
        let read_f32 = |c: &mut usize| -> Result<f32, String> {
            Ok(f32::from_bits(read_u32(c)?))
        };
        let read_f64 = |c: &mut usize| -> Result<f64, String> {
            Ok(f64::from_bits(read_u64(c)?))
        };

        let d_phi_hdr = read_u32(&mut cur)? as usize;
        let q = read_u32(&mut cur)? as usize;
        let q_c = read_u32(&mut cur)? as usize;
        let q_a = read_u32(&mut cur)? as usize;
        let d = read_u32(&mut cur)? as usize;
        let d_ff = read_u32(&mut cur)? as usize;
        let layers = read_u32(&mut cur)? as usize;
        let heads = read_u32(&mut cur)? as usize;
        let n_bar = read_u32(&mut cur)? as usize;
        let lambda_bar = read_u32(&mut cur)? as usize;

        let phi = PhiSpec::new(q, q_c, q_a)?;
        if phi.dim() != d_phi_hdr {
            return Err(format!(
                "d_phi mismatch: header={d_phi_hdr}, expected={} for (Q={q}, Q_c={q_c})",
                phi.dim()
            ));
        }

        let ln_affine = match read_u8(&mut cur)? {
            0 => false,
            1 => true,
            v => return Err(format!("invalid ln_affine flag: {v}")),
        };
        let obs_gate = match read_u8(&mut cur)? {
            0 => false,
            1 => true,
            v => return Err(format!("invalid obs_gate flag: {v}")),
        };
        let sliding_mode = SlidingMode::from_u8(read_u8(&mut cur)?)?;
        let dtype_moule = DTypeMoule::from_u8(read_u8(&mut cur)?)?;

        let d1 = read_u32(&mut cur)? as usize;
        let d2 = read_u32(&mut cur)? as usize;
        let m_c_inf = read_u32(&mut cur)? as usize;
        let fold_1d = match read_u8(&mut cur)? {
            0 => false,
            1 => true,
            v => return Err(format!("invalid fold_1d flag: {v}")),
        };
        let key_mode = KeyMode::from_u8(read_u8(&mut cur)?)?;
        let reserved = read_u16(&mut cur)?;
        if reserved != 0 {
            return Err(format!("non-zero reserved header field: {reserved}"));
        }

        let cfg = ModelConfig {
            phi,
            d,
            d_ff,
            layers,
            heads,
            n_bar,
            lambda_bar,
            ln_affine,
            obs_gate,
            sliding_mode,
            dtype_moule,
            d1,
            d2,
            m_c_inf,
            fold_1d,
            key_mode,
        };
        cfg.validate()?;

        let keys = match key_mode {
            KeyMode::Identity => KeyMatrices::Identity,
            KeyMode::Orthogonal => {
                let a_len = d1.checked_mul(d1).ok_or("d1*d1 overflow")?;
                let b_len = d2.checked_mul(d2).ok_or("d2*d2 overflow")?;
                let mut a = Vec::with_capacity(a_len);
                for _ in 0..a_len {
                    a.push(read_f64(&mut cur)?);
                }
                let mut b = Vec::with_capacity(b_len);
                for _ in 0..b_len {
                    b.push(read_f64(&mut cur)?);
                }
                if !is_orthogonal(&a, d1, 1e-9) || !is_orthogonal(&b, d2, 1e-9) {
                    return Err("loaded key matrices A or B are not orthogonal (tol=1e-9)".to_string());
                }
                KeyMatrices::Orthogonal { a, b, d1, d2 }
            }
        };

        let num_params = read_u64(&mut cur)? as usize;
        let expected_params = cfg.param_count();
        if num_params != expected_params {
            return Err(format!(
                "param count mismatch: file={num_params}, expected={expected_params}"
            ));
        }
        let mut theta = Theta::zeros(&cfg);
        for w in &mut theta.data {
            let val = read_f32(&mut cur)?;
            if !val.is_finite() {
                return Err("non-finite weight in .phis file".to_string());
            }
            *w = val;
        }

        let has_meta = read_u8(&mut cur)?;
        let meta = match has_meta {
            0 => None,
            1 => Some(PhisMeta {
                m_c_tr: read_u32(&mut cur)?,
                tau_final: read_f32(&mut cur)?,
                cov_cert: read_f32(&mut cur)?,
            }),
            v => return Err(format!("invalid has_meta flag: {v}")),
        };
        if cur != payload.len() {
            return Err(format!(
                "trailing bytes in .phis payload: {} unused",
                payload.len() - cur
            ));
        }

        Ok(Self {
            cfg,
            theta,
            keys,
            meta,
        })
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let bytes = self.encode_bytes()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
            }
        }
        fs::write(path, bytes).map_err(|e| format!("write failed: {e}"))
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read failed: {e}"))?;
        Self::decode_bytes(&bytes)
    }
}
