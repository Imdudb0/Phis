use crate::math::{LayerNormParams, LinearParams};
use crate::mold::PhisharpParams;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"PHIS";
const VERSION: u32 = 1;

pub fn save_model(params: &PhisharpParams, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    w.write_all(MAGIC)?;
    write_u32(&mut w, VERSION)?;
    write_u32(&mut w, params.l_cap as u32)?;
    write_u32(&mut w, params.w_cap as u32)?;

    write_linear(&mut w, &params.encoder.in_proj)?;
    write_ln(&mut w, &params.encoder.in_ln)?;

    write_linear(&mut w, &params.core.sim_proj)?;
    write_ln(&mut w, &params.core.ln1)?;
    write_linear(&mut w, &params.core.q_proj)?;
    write_linear(&mut w, &params.core.k_proj)?;
    write_linear(&mut w, &params.core.v_proj)?;
    write_linear(&mut w, &params.core.geom_proj)?;
    write_f32_slice(&mut w, &params.core.w_e)?;
    write_f32_slice(&mut w, &params.core.w_pa)?;
    write_f32_slice(&mut w, &params.core.w_causal)?;
    write_linear(&mut w, &params.core.o_proj)?;
    write_ln(&mut w, &params.core.slot_ln)?;
    write_linear(&mut w, &params.core.slot_fc1)?;
    write_linear(&mut w, &params.core.slot_fc2)?;
    write_linear(&mut w, &params.core.slot_gate)?;
    write_ln(&mut w, &params.core.ln2)?;
    write_linear(&mut w, &params.core.ff1)?;
    write_linear(&mut w, &params.core.ff2)?;

    write_linear(&mut w, &params.memory.k_proj)?;
    write_linear(&mut w, &params.memory.v_proj)?;
    write_linear(&mut w, &params.memory.op_q)?;
    write_linear(&mut w, &params.memory.op_k)?;
    for l in &params.memory.sub_q {
        write_linear(&mut w, l)?;
    }
    write_linear(&mut w, &params.memory.sub_k)?;
    write_linear(&mut w, &params.memory.sub_stop)?;
    write_linear(&mut w, &params.memory.mold_ctx_proj)?;
    write_ln(&mut w, &params.memory.mold_ctx_ln)?;

    write_linear(&mut w, &params.conclusion.origin_proj)?;
    write_linear(&mut w, &params.conclusion.parent_q)?;
    write_linear(&mut w, &params.conclusion.parent_k)?;

    write_linear(&mut w, &params.mold_step.init_state_proj)?;
    write_linear(&mut w, &params.mold_step.mode_hist_proj)?;
    write_linear(&mut w, &params.mold_step.state_in_proj)?;
    write_linear(&mut w, &params.mold_step.step_fc1)?;
    write_linear(&mut w, &params.mold_step.step_fc2)?;

    w.flush()
}

pub fn load_model(path: &Path) -> io::Result<PhisharpParams> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "En-tête PHIS invalide",
        ));
    }
    let ver = read_u32(&mut r)?;
    if ver != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Version de modèle incompatible",
        ));
    }
    let l_cap = read_u32(&mut r)? as usize;
    let w_cap = read_u32(&mut r)? as usize;

    let mut params = PhisharpParams::new(l_cap, w_cap, 1);

    read_linear(&mut r, &mut params.encoder.in_proj)?;
    read_ln(&mut r, &mut params.encoder.in_ln)?;

    read_linear(&mut r, &mut params.core.sim_proj)?;
    read_ln(&mut r, &mut params.core.ln1)?;
    read_linear(&mut r, &mut params.core.q_proj)?;
    read_linear(&mut r, &mut params.core.k_proj)?;
    read_linear(&mut r, &mut params.core.v_proj)?;
    read_linear(&mut r, &mut params.core.geom_proj)?;
    read_f32_slice(&mut r, &mut params.core.w_e)?;
    read_f32_slice(&mut r, &mut params.core.w_pa)?;
    read_f32_slice(&mut r, &mut params.core.w_causal)?;
    read_linear(&mut r, &mut params.core.o_proj)?;
    read_ln(&mut r, &mut params.core.slot_ln)?;
    read_linear(&mut r, &mut params.core.slot_fc1)?;
    read_linear(&mut r, &mut params.core.slot_fc2)?;
    read_linear(&mut r, &mut params.core.slot_gate)?;
    read_ln(&mut r, &mut params.core.ln2)?;
    read_linear(&mut r, &mut params.core.ff1)?;
    read_linear(&mut r, &mut params.core.ff2)?;

    read_linear(&mut r, &mut params.memory.k_proj)?;
    read_linear(&mut r, &mut params.memory.v_proj)?;
    read_linear(&mut r, &mut params.memory.op_q)?;
    read_linear(&mut r, &mut params.memory.op_k)?;
    for l in &mut params.memory.sub_q {
        read_linear(&mut r, l)?;
    }
    read_linear(&mut r, &mut params.memory.sub_k)?;
    read_linear(&mut r, &mut params.memory.sub_stop)?;
    read_linear(&mut r, &mut params.memory.mold_ctx_proj)?;
    read_ln(&mut r, &mut params.memory.mold_ctx_ln)?;

    read_linear(&mut r, &mut params.conclusion.origin_proj)?;
    read_linear(&mut r, &mut params.conclusion.parent_q)?;
    read_linear(&mut r, &mut params.conclusion.parent_k)?;

    read_linear(&mut r, &mut params.mold_step.init_state_proj)?;
    read_linear(&mut r, &mut params.mold_step.mode_hist_proj)?;
    read_linear(&mut r, &mut params.mold_step.state_in_proj)?;
    read_linear(&mut r, &mut params.mold_step.step_fc1)?;
    read_linear(&mut r, &mut params.mold_step.step_fc2)?;

    Ok(params)
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> io::Result<()> {
    write_u32(w, data.len() as u32)?;
    for &x in data {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_slice<R: Read>(r: &mut R, out: &mut [f32]) -> io::Result<()> {
    let len = read_u32(r)? as usize;
    if len != out.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Dimension de tenseur incompatible",
        ));
    }
    let mut b = [0u8; 4];
    for slot in out.iter_mut() {
        r.read_exact(&mut b)?;
        *slot = f32::from_le_bytes(b);
    }
    Ok(())
}

fn write_linear<W: Write>(w: &mut W, l: &LinearParams) -> io::Result<()> {
    write_f32_slice(w, &l.w)?;
    write_f32_slice(w, &l.b)
}

fn read_linear<R: Read>(r: &mut R, l: &mut LinearParams) -> io::Result<()> {
    read_f32_slice(r, &mut l.w)?;
    read_f32_slice(r, &mut l.b)
}

fn write_ln<W: Write>(w: &mut W, ln: &LayerNormParams) -> io::Result<()> {
    write_f32_slice(w, &ln.gamma)?;
    write_f32_slice(w, &ln.beta)
}

fn read_ln<R: Read>(r: &mut R, ln: &mut LayerNormParams) -> io::Result<()> {
    read_f32_slice(r, &mut ln.gamma)?;
    read_f32_slice(r, &mut ln.beta)
}