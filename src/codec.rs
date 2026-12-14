#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use crate::abductor::{ModelConfig, PhisharpModel};
use crate::tensor::Tensor;

const MAGIC: &[u8; 10] = b"PHISHARP\x03\x00";

/// Deterministic 64-bit FNV-1a checksum for model binary integrity verification.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Serializes a `PhisharpModel` into a self-contained binary `.phis` v3 artifact.
pub fn save_model(path: &Path, model: &PhisharpModel) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(MAGIC);

    // Header: ModelConfig (5 x u32 + 2 x f32 = 28 bytes)
    write_u32(&mut buf, model.config.initial_mem_rows as u32);
    write_u32(&mut buf, model.config.max_mem_rows as u32);
    write_u32(&mut buf, model.config.d_model as u32);
    write_u32(&mut buf, model.config.d_hidden as u32);
    write_u32(&mut buf, model.config.refl_steps as u32);
    write_f32(&mut buf, model.config.conv_eps);
    write_f32(&mut buf, model.config.mold_threshold);

    // Parameter tensors
    write_u32(&mut buf, model.params.len() as u32);
    for p in &model.params {
        write_u32(&mut buf, p.value.rows as u32);
        write_u32(&mut buf, p.value.cols as u32);
        for &val in &p.value.data {
            write_f32(&mut buf, val);
        }
    }

    let checksum = fnv1a_64(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());

    fs::write(path, &buf)
        .map_err(|e| format!("Failed to write model file {}: {e}", path.display()))
}

/// Loads and verifies a binary `.phis` v3 model file.
pub fn load_model(path: &Path) -> Result<PhisharpModel, String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("Failed to read model file {}: {e}", path.display()))?;
    if bytes.len() < MAGIC.len() + 28 + 8 {
        return Err("Corrupted .phis file: truncated header".to_string());
    }
    if &bytes[..MAGIC.len()] != MAGIC {
        return Err(
            "Invalid .phis file: unrecognized magic header or incompatible format version (expected v3)"
                .to_string(),
        );
    }

    let payload_len = bytes.len() - 8;
    let stored_checksum = u64::from_le_bytes(
        bytes[payload_len..]
            .try_into()
            .map_err(|_| "Corrupted .phis checksum".to_string())?,
    );
    let computed_checksum = fnv1a_64(&bytes[..payload_len]);
    if stored_checksum != computed_checksum {
        return Err(format!(
            "Corrupted .phis file: checksum mismatch (stored {stored_checksum:#018x}, computed {computed_checksum:#018x})"
        ));
    }

    let mut cursor = MAGIC.len();
    let initial_mem_rows = read_u32(&bytes, &mut cursor)? as usize;
    let max_mem_rows = read_u32(&bytes, &mut cursor)? as usize;
    let d_model = read_u32(&bytes, &mut cursor)? as usize;
    let d_hidden = read_u32(&bytes, &mut cursor)? as usize;
    let refl_steps = read_u32(&bytes, &mut cursor)? as usize;
    let conv_eps = read_f32(&bytes, &mut cursor)?;
    let mold_threshold = read_f32(&bytes, &mut cursor)?;

    let config = ModelConfig {
        initial_mem_rows,
        max_mem_rows,
        d_model,
        d_hidden,
        refl_steps,
        conv_eps,
        mold_threshold,
    };

    let mut model = PhisharpModel::new(config, 0);
    let param_count = read_u32(&bytes, &mut cursor)? as usize;
    if param_count != model.params.len() {
        return Err(format!(
            "Parameter count mismatch in .phis file: expected {}, got {param_count}",
            model.params.len()
        ));
    }

    for (idx, param) in model.params.iter_mut().enumerate() {
        let rows = read_u32(&bytes, &mut cursor)? as usize;
        let cols = read_u32(&bytes, &mut cursor)? as usize;
        if (rows, cols) != (param.value.rows, param.value.cols) {
            return Err(format!(
                "Shape mismatch at parameter {idx}: expected ({}, {}), got ({rows}, {cols})",
                param.value.rows, param.value.cols
            ));
        }
        let len = rows * cols;
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            data.push(read_f32(&bytes, &mut cursor)?);
        }
        param.value = Tensor::from_vec(rows, cols, data);
        param.zero_grad();
    }

    if cursor != payload_len {
        return Err("Corrupted .phis file: trailing unparsed bytes".to_string());
    }

    Ok(model)
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(buf: &[u8], cursor: &mut usize) -> Result<u32, String> {
    if *cursor + 4 > buf.len() {
        return Err("Unexpected EOF while reading u32".to_string());
    }
    let val = u32::from_le_bytes(buf[*cursor..*cursor + 4].try_into().unwrap());
    *cursor += 4;
    Ok(val)
}

fn read_f32(buf: &[u8], cursor: &mut usize) -> Result<f32, String> {
    if *cursor + 4 > buf.len() {
        return Err("Unexpected EOF while reading f32".to_string());
    }
    let val = f32::from_le_bytes(buf[*cursor..*cursor + 4].try_into().unwrap());
    *cursor += 4;
    Ok(val)
}