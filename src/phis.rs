//! Serialisation, deserialisation et validation stricte du conteneur `out/sharp.phis` (§29.2).

use std::fs;
use std::path::Path;

use crate::config::{
    AddressingMode, KeyMode, ModelConfig, ModelFlags, PhiEncoding, PhisError, Precision,
    PHIS_MAGIC, PHIS_VERSION,
};
use crate::sha256;

#[derive(Debug, Clone, PartialEq)]
pub struct OrthogonalKeys {
    pub mode: KeyMode,
    pub d1: usize,
    pub d2: usize,
    /// Ligne-majeur d1 x d1 si `Explicit`, vide si `CanonId`.
    pub a: Vec<f64>,
    /// Ligne-majeur d2 x d2 si `Explicit`, vide si `CanonId`.
    pub b: Vec<f64>,
}

impl OrthogonalKeys {
    pub fn canon_id(d1: usize, d2: usize) -> Result<Self, PhisError> {
        if d1 == 0 {
            return Err(PhisError::InvalidDimension("d1"));
        }
        if d2 == 0 {
            return Err(PhisError::InvalidDimension("d2"));
        }
        Ok(Self {
            mode: KeyMode::CanonId,
            d1,
            d2,
            a: Vec::new(),
            b: Vec::new(),
        })
    }

    pub fn explicit(d1: usize, d2: usize, a: Vec<f64>, b: Vec<f64>) -> Result<Self, PhisError> {
        if d1 == 0 {
            return Err(PhisError::InvalidDimension("d1"));
        }
        if d2 == 0 {
            return Err(PhisError::InvalidDimension("d2"));
        }
        Ok(Self {
            mode: KeyMode::Explicit,
            d1,
            d2,
            a,
            b,
        })
    }

    /// Verifie finitude et max|M^T M - I|_inf <= tol pour A et B.
    pub fn validate(&self, tol: f64) -> Result<(), PhisError> {
        match self.mode {
            KeyMode::CanonId => {
                if !self.a.is_empty() {
                    return Err(PhisError::KeyLengthMismatch {
                        matrix: "A (canon_id)",
                        expected: 0,
                        found: self.a.len(),
                    });
                }
                if !self.b.is_empty() {
                    return Err(PhisError::KeyLengthMismatch {
                        matrix: "B (canon_id)",
                        expected: 0,
                        found: self.b.len(),
                    });
                }
                Ok(())
            }
            KeyMode::Explicit => {
                let exp_a = self.d1.checked_mul(self.d1).ok_or(PhisError::Overflow("d1*d1"))?;
                let exp_b = self.d2.checked_mul(self.d2).ok_or(PhisError::Overflow("d2*d2"))?;
                if self.a.len() != exp_a {
                    return Err(PhisError::KeyLengthMismatch {
                        matrix: "A",
                        expected: exp_a,
                        found: self.a.len(),
                    });
                }
                if self.b.len() != exp_b {
                    return Err(PhisError::KeyLengthMismatch {
                        matrix: "B",
                        expected: exp_b,
                        found: self.b.len(),
                    });
                }
                check_orthogonal("A", self.d1, &self.a, tol)?;
                check_orthogonal("B", self.d2, &self.b, tol)?;
                Ok(())
            }
        }
    }
}

fn check_orthogonal(name: &'static str, n: usize, m: &[f64], tol: f64) -> Result<(), PhisError> {
    for &v in m {
        if !v.is_finite() {
            return Err(PhisError::NonFiniteValue(name));
        }
    }
    let mut max_err = 0.0_f64;
    for i in 0..n {
        for j in i..n {
            let mut dot = 0.0_f64;
            for k in 0..n {
                dot += m[k * n + i] * m[k * n + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            let err = (dot - target).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    if max_err > tol {
        return Err(PhisError::KeyNotOrthogonal {
            matrix: name,
            max_err,
            tol,
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhisModel {
    pub config: ModelConfig,
    pub keys: OrthogonalKeys,
    pub theta: Vec<f64>,
}

impl PhisModel {
    pub fn new(config: ModelConfig, keys: OrthogonalKeys, theta: Vec<f64>) -> Result<Self, PhisError> {
        let model = Self { config, keys, theta };
        model.validate()?;
        Ok(model)
    }

    pub fn validate(&self) -> Result<(), PhisError> {
        self.config.validate()?;
        if self.keys.d1 != self.config.d1 || self.keys.d2 != self.config.d2 {
            return Err(PhisError::InvalidConfig("dimensions de cles != (d1, d2)"));
        }
        self.keys.validate(self.config.precision.ortho_tol())?;
        let expected = self.config.expected_theta_len()?;
        if self.theta.len() != expected {
            return Err(PhisError::ThetaLengthMismatch {
                expected,
                found: self.theta.len(),
            });
        }
        for &v in &self.theta {
            if !v.is_finite() {
                return Err(PhisError::NonFiniteValue("theta"));
            }
        }
        Ok(())
    }

    /// Serialise le modele au format binaire `.phis` signe par SHA-256.
    pub fn serialize(&self) -> Result<Vec<u8>, PhisError> {
        self.validate()?;
        let prec = self.config.precision;

        let mut buf = Vec::with_capacity(
            128 + self.theta.len() * prec.byte_size()
                + (self.keys.a.len() + self.keys.b.len()) * prec.byte_size(),
        );
        buf.extend_from_slice(&PHIS_MAGIC);
        // Debut du corps signe (offset 4)
        buf.extend_from_slice(&PHIS_VERSION.to_le_bytes());
        let total_len_pos = buf.len(); // offset 8
        buf.extend_from_slice(&0u64.to_le_bytes());

        buf.extend_from_slice(&(self.config.b as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.d1 as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.d2 as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.m_c as u32).to_le_bytes());
        buf.push(self.config.addressing as u8);
        buf.push(prec as u8);
        buf.extend_from_slice(&(self.config.layers as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.d as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.d_ff as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.d_phi as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.heads as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.n_bar as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.lambda_bar as u32).to_le_bytes());
        buf.push(self.config.flags.to_byte());

        buf.push(self.config.phi.tag());
        if let PhiEncoding::Fourier { freqs } = &self.config.phi {
            for &(wx, wy) in freqs {
                write_float(&mut buf, wx, prec, "frequence Fourier wx")?;
                write_float(&mut buf, wy, prec, "frequence Fourier wy")?;
            }
        }

        buf.push(self.keys.mode as u8);
        if self.keys.mode == KeyMode::Explicit {
            let mut a_check = Vec::with_capacity(self.keys.a.len());
            let mut b_check = Vec::with_capacity(self.keys.b.len());
            for &v in &self.keys.a {
                let rv = write_float(&mut buf, v, prec, "cle A")?;
                a_check.push(rv);
            }
            for &v in &self.keys.b {
                let rv = write_float(&mut buf, v, prec, "cle B")?;
                b_check.push(rv);
            }
            // Controle post-arrondi si Fp32
            if prec == Precision::Fp32 {
                check_orthogonal("A (arrondie Fp32)", self.keys.d1, &a_check, prec.ortho_tol())?;
                check_orthogonal("B (arrondie Fp32)", self.keys.d2, &b_check, prec.ortho_tol())?;
            }
        }

        buf.extend_from_slice(&(self.theta.len() as u64).to_le_bytes());
        for &v in &self.theta {
            write_float(&mut buf, v, prec, "theta")?;
        }

        let total_len = (buf.len() as u64)
            .checked_add(32)
            .ok_or(PhisError::Overflow("total_len"))?;
        buf[total_len_pos..total_len_pos + 8].copy_from_slice(&total_len.to_le_bytes());

        let digest = sha256::digest(&buf[4..]);
        buf.extend_from_slice(&digest);
        Ok(buf)
    }

    /// Deserialise et valide strictement un tampon `.phis` (rejet sur toute anomalie).
    pub fn deserialize(bytes: &[u8]) -> Result<Self, PhisError> {
        if bytes.len() < 4 + 4 + 8 + 32 {
            return Err(PhisError::Truncated { context: "en-tete minimal" });
        }
        if &bytes[0..4] != &PHIS_MAGIC {
            return Err(PhisError::BadMagic);
        }

        let body_end = bytes.len() - 32;
        let expected_sha = &bytes[body_end..];
        let actual_sha = sha256::digest(&bytes[4..body_end]);
        if actual_sha.as_slice() != expected_sha {
            return Err(PhisError::ChecksumMismatch);
        }

        let mut cur = Cursor::new(&bytes[4..body_end]);
        let version = cur.read_u32("version")?;
        if version != PHIS_VERSION {
            return Err(PhisError::UnsupportedVersion(version));
        }
        let total_len = cur.read_u64("total_len")?;
        if total_len != bytes.len() as u64 {
            return Err(PhisError::LengthMismatch {
                expected: total_len,
                found: bytes.len() as u64,
            });
        }

        let b = cur.read_u32("b")? as usize;
        let d1 = cur.read_u32("d1")? as usize;
        let d2 = cur.read_u32("d2")? as usize;
        let m_c = cur.read_u32("m_c")? as usize;
        let addressing = AddressingMode::from_u8(cur.read_u8("addressing")?)?;
        let precision = Precision::from_u8(cur.read_u8("precision")?)?;
        let layers = cur.read_u32("layers")? as usize;
        let d = cur.read_u32("d")? as usize;
        let d_ff = cur.read_u32("d_ff")? as usize;
        let d_phi = cur.read_u32("d_phi")? as usize;
        let heads = cur.read_u32("heads")? as usize;
        let n_bar = cur.read_u32("n_bar")? as usize;
        let lambda_bar = cur.read_u32("lambda_bar")? as usize;
        let flags = ModelFlags::from_byte(cur.read_u8("flags")?)?;

        let phi_tag = cur.read_u8("phi_kind")?;
        let phi = match phi_tag {
            0 => PhiEncoding::RawCoords,
            1 => {
                if d_phi == 0 || (d_phi % 2) != 0 {
                    return Err(PhisError::InvalidConfig(
                        "phi_kind=Fourier exige d_phi pair >= 2",
                    ));
                }
                let k_freqs = d_phi / 2;
                let mut freqs = Vec::with_capacity(k_freqs);
                for _ in 0..k_freqs {
                    let wx = cur.read_float(precision, "frequence Fourier wx")?;
                    let wy = cur.read_float(precision, "frequence Fourier wy")?;
                    freqs.push((wx, wy));
                }
                PhiEncoding::Fourier { freqs }
            }
            tag => return Err(PhisError::InvalidTag { field: "phi_kind", tag }),
        };

        let config = ModelConfig {
            b,
            d1,
            d2,
            m_c,
            addressing,
            precision,
            layers,
            d,
            d_ff,
            d_phi,
            heads,
            n_bar,
            lambda_bar,
            flags,
            phi,
        };
        config.validate()?;

        let key_mode = KeyMode::from_u8(cur.read_u8("key_mode")?)?;
        let keys = match key_mode {
            KeyMode::CanonId => OrthogonalKeys::canon_id(d1, d2)?,
            KeyMode::Explicit => {
                let len_a = d1.checked_mul(d1).ok_or(PhisError::Overflow("d1*d1"))?;
                let len_b = d2.checked_mul(d2).ok_or(PhisError::Overflow("d2*d2"))?;
                let bytes_a = len_a
                    .checked_mul(precision.byte_size())
                    .ok_or(PhisError::Overflow("bytes A"))?;
                let bytes_b = len_b
                    .checked_mul(precision.byte_size())
                    .ok_or(PhisError::Overflow("bytes B"))?;
                let need = bytes_a.checked_add(bytes_b).ok_or(PhisError::Overflow("bytes A+B"))?;
                if cur.remaining() < need {
                    return Err(PhisError::Truncated { context: "matrices de cles A, B" });
                }
                let mut a = Vec::with_capacity(len_a);
                for _ in 0..len_a {
                    a.push(cur.read_float(precision, "cle A")?);
                }
                let mut b_mat = Vec::with_capacity(len_b);
                for _ in 0..len_b {
                    b_mat.push(cur.read_float(precision, "cle B")?);
                }
                OrthogonalKeys::explicit(d1, d2, a, b_mat)?
            }
        };
        keys.validate(precision.ortho_tol())?;

        let theta_count_u64 = cur.read_u64("theta_count")?;
        let expected_theta = config.expected_theta_len()?;
        if theta_count_u64 != expected_theta as u64 {
            return Err(PhisError::ThetaLengthMismatch {
                expected: expected_theta,
                found: usize::try_from(theta_count_u64).unwrap_or(usize::MAX),
            });
        }
        let theta_bytes = expected_theta
            .checked_mul(precision.byte_size())
            .ok_or(PhisError::Overflow("theta_bytes"))?;
        if cur.remaining() < theta_bytes {
            return Err(PhisError::Truncated { context: "vecteur theta" });
        }
        if cur.remaining() > theta_bytes {
            return Err(PhisError::TrailingBytes(cur.remaining() - theta_bytes));
        }

        let mut theta = Vec::with_capacity(expected_theta);
        for _ in 0..expected_theta {
            theta.push(cur.read_float(precision, "theta")?);
        }

        Ok(Self { config, keys, theta })
    }

    pub fn save_to_path<P: AsRef<Path>>(&self, path: P) -> Result<(), PhisError> {
        let bytes = self.serialize()?;
        fs::write(path, bytes).map_err(|e| PhisError::Io(e.to_string()))
    }

    pub fn load_from_path<P: AsRef<Path>>(path: P) -> Result<Self, PhisError> {
        let bytes = fs::read(path).map_err(|e| PhisError::Io(e.to_string()))?;
        Self::deserialize(&bytes)
    }
}

fn write_float(
    buf: &mut Vec<u8>,
    val: f64,
    prec: Precision,
    ctx: &'static str,
) -> Result<f64, PhisError> {
    if !val.is_finite() {
        return Err(PhisError::NonFiniteValue(ctx));
    }
    match prec {
        Precision::Fp32 => {
            let v32 = val as f32;
            if !v32.is_finite() {
                return Err(PhisError::NonFiniteValue(ctx));
            }
            buf.extend_from_slice(&v32.to_le_bytes());
            Ok(v32 as f64)
        }
        Precision::Fp64 => {
            buf.extend_from_slice(&val.to_le_bytes());
            Ok(val)
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn read_bytes(&mut self, n: usize, context: &'static str) -> Result<&'a [u8], PhisError> {
        if self.remaining() < n {
            return Err(PhisError::Truncated { context });
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8, PhisError> {
        Ok(self.read_bytes(1, context)?[0])
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32, PhisError> {
        let s = self.read_bytes(4, context)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self, context: &'static str) -> Result<u64, PhisError> {
        let s = self.read_bytes(8, context)?;
        Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }

    fn read_float(&mut self, prec: Precision, context: &'static str) -> Result<f64, PhisError> {
        let val = match prec {
            Precision::Fp32 => {
                let s = self.read_bytes(4, context)?;
                f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64
            }
            Precision::Fp64 => {
                let s = self.read_bytes(8, context)?;
                f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
            }
        };
        if !val.is_finite() {
            return Err(PhisError::NonFiniteValue(context));
        }
        Ok(val)
    }
}