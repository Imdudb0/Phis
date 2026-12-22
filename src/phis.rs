//! Format binaire `sharp.phis` (§4.5) : en-tête de 192 octets, Θ, SHA-256.
//! Le fichier ne contient aucune mémoire M_t.

use std::fs;
use std::path::Path;
use std::rc::Rc;

use crate::config::{A, Arch, Config, Hyper, RamLayout};
use crate::mat::{Mat, Real};
use crate::sha256::sha256;
use crate::theta::Weights;

const MAGIC: [u8; 8] = *b"PHIS\x00\x01\x00\x00";
const HEADER: usize = 192;
const DIGEST: usize = 32;
/// dtype écrit : 1 = float32, 2 = float64.
const DTYPE: u32 = if std::mem::size_of::<Real>() == 8 { 2 } else { 1 };

pub struct Model {
    pub config: Config,
    pub weights: Weights,
}

fn ensure(ok: bool, what: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(format!("sharp.phis rejeté : {what}")) }
}

fn check(config: &Config) -> Result<(), String> {
    config.validate()?;
    ensure(config.ram.flags <= 3, "flags inconnus")
}

fn bytes<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    std::array::from_fn(|i| b[at + i])
}

pub fn encode(config: &Config, weights: &Weights) -> Result<Vec<u8>, String> {
    check(config)?;
    ensure(config.arch == weights.arch, "architectures différentes")?;
    ensure(weights.is_finite(), "Θ contient NaN ou Inf")?;
    let count = weights.count();
    let payload = count * std::mem::size_of::<Real>();
    let mut out = Vec::with_capacity(HEADER + payload + DIGEST);
    out.extend_from_slice(&MAGIC);
    // header_bytes, dtype_code, sym_group_code (S_A), alphabet_size
    let words = [HEADER as u32, DTYPE, 0, A as u32];
    for word in words.into_iter().chain(config.arch.to_array()) {
        out.extend_from_slice(&word.to_le_bytes());
    }
    for value in config.hp.to_array() {
        out.extend_from_slice(&value.to_le_bytes());
    }
    let ram = config.ram;
    out.extend_from_slice(&[ram.bin, ram.flt, ram.idx, ram.flags]);
    for word in [count as u64, payload as u64] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.resize(HEADER, 0);
    for x in weights.tensors.iter().flat_map(|t| &t.d) {
        out.extend_from_slice(&x.to_le_bytes());
    }
    let digest = sha256(&out);
    out.extend_from_slice(&digest);
    Ok(out)
}

pub fn decode(b: &[u8]) -> Result<Model, String> {
    ensure(b.len() >= HEADER + DIGEST, "fichier tronqué")?;
    ensure(b[..8] == MAGIC, "magic ou version")?;
    let word = |at: usize| u32::from_le_bytes(bytes(b, at));
    ensure(word(8) == HEADER as u32, "header_bytes")?;
    ensure(b[160..HEADER].iter().all(|&x| x == 0), "octets réservés non nuls")?;
    let width: usize = match word(12) {
        1 => 4,
        2 => 8,
        _ => return Err("sharp.phis rejeté : dtype_code".into()),
    };
    ensure(word(16) == 0, "sym_group_code")?;
    ensure(word(20) == A as u32, "alphabet_size")?;
    let arch = Arch::from_array(std::array::from_fn(|i| word(24 + 4 * i)));
    let hp = Hyper::from_array(std::array::from_fn(|i| f32::from_le_bytes(bytes(b, 88 + 4 * i))));
    let ram = RamLayout { bin: b[140], flt: b[141], idx: b[142], flags: b[143] };
    let config = Config { arch, hp, ram };
    check(&config)?;
    let count = arch.n_theta();
    ensure(u64::from_le_bytes(bytes(b, 144)) == count as u64, "n_theta")?;
    let payload = count * width;
    ensure(u64::from_le_bytes(bytes(b, 152)) == payload as u64, "payload_bytes")?;
    ensure(b.len() == HEADER + payload + DIGEST, "taille du fichier")?;
    let end = HEADER + payload;
    ensure(sha256(&b[..end])[..] == b[end..], "empreinte SHA-256")?;

    let mut values = b[HEADER..end].chunks_exact(width).map(|chunk| match width {
        4 => f32::from_le_bytes(bytes(chunk, 0)) as Real,
        _ => f64::from_le_bytes(bytes(chunk, 0)) as Real,
    });
    let specs = Weights::specs_of(arch);
    let tensors = specs
        .iter()
        .map(|s| Rc::new(Mat::from_vec(s.r, s.c, values.by_ref().take(s.size()).collect())))
        .collect();
    let weights = Weights { arch, specs, tensors };
    ensure(weights.is_finite(), "Θ contient NaN ou Inf")?;
    Ok(Model { config, weights })
}

/// Écriture par fichier temporaire puis renommage.
pub fn save(path: &Path, config: &Config, weights: &Weights) -> Result<(), String> {
    let data = encode(config, weights)?;
    let fail = |e: std::io::Error| format!("{} : {e}", path.display());
    if let Some(dir) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(dir).map_err(fail)?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, data).and_then(|()| fs::rename(&tmp, path)).map_err(fail)
}

/// Lecture seule : le modèle n'est jamais modifié.
pub fn load(path: &Path) -> Result<Model, String> {
    let data = fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
    decode(&data)
}