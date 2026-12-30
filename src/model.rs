//! Sérialisation .phis (zero-dep) : poids de procédure persistants (§1.1, §12.1).
//! La mémoire matricielle n'est JAMAIS sérialisée (vide à chaque ask).

use crate::policy::{Mlp, Policy, BUILD_F, EMIT_F, HIDDEN};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: [u8; 4] = *b"PHIS";
const VERSION: u32 = 2;

fn w_u32(w: &mut impl Write, v: u32) -> io::Result<()> { w.write_all(&v.to_le_bytes()) }
fn w_f64(w: &mut impl Write, v: f64) -> io::Result<()> { w.write_all(&v.to_le_bytes()) }
fn r_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn r_f64(r: &mut impl Read) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn w_mlp(w: &mut impl Write, m: &Mlp) -> io::Result<()> {
    w_u32(w, m.nin as u32)?;
    w_u32(w, m.nh as u32)?;
    w_u32(w, m.nout as u32)?;
    for &x in &m.w1 { w_f64(w, x)?; }
    for &x in &m.b1 { w_f64(w, x)?; }
    for &x in &m.w2 { w_f64(w, x)?; }
    for &x in &m.b2 { w_f64(w, x)?; }
    Ok(())
}

fn r_mlp(r: &mut impl Read, nin: usize, nh: usize, nout: usize) -> io::Result<Mlp> {
    let a = r_u32(r)? as usize;
    let b = r_u32(r)? as usize;
    let c = r_u32(r)? as usize;
    if a != nin || b != nh || c != nout {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "dimensions .phis incompatibles"));
    }
    let mut w1 = vec![0.0; nh * nin];
    for x in &mut w1 { *x = r_f64(r)?; }
    let mut b1 = vec![0.0; nh];
    for x in &mut b1 { *x = r_f64(r)?; }
    let mut w2 = vec![0.0; nout * nh];
    for x in &mut w2 { *x = r_f64(r)?; }
    let mut b2 = vec![0.0; nout];
    for x in &mut b2 { *x = r_f64(r)?; }
    Ok(Mlp { nin, nh, nout, w1, b1, w2, b2 })
}

pub fn save(path: &Path, policy: &Policy) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() { fs::create_dir_all(parent)?; }
    }
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(&MAGIC)?;
    w_u32(&mut w, VERSION)?;
    w_mlp(&mut w, &policy.emit)?;
    w_mlp(&mut w, &policy.build)?;
    w_f64(&mut w, policy.baseline_emit)?;
    w_f64(&mut w, policy.baseline_build)?;
    w.flush()
}

pub fn load(path: &Path) -> io::Result<Policy> {
    let f = File::open(path)?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "magic .phis invalide"));
    }
    let v = r_u32(&mut r)?;
    if v != VERSION {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "version .phis non supportée"));
    }
    let emit = r_mlp(&mut r, EMIT_F, HIDDEN, 2)?;
    let build = r_mlp(&mut r, BUILD_F, HIDDEN, 1)?;
    let baseline_emit = r_f64(&mut r)?;
    let baseline_build = r_f64(&mut r)?;
    Ok(Policy { emit, build, baseline_emit, baseline_build })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn roundtrip_exact() {
        let mut rng = Rng::new(99);
        let p = Policy::new(&mut rng);
        let path = std::env::temp_dir().join(format!("phis_test_{}.phis", std::process::id()));
        save(&path, &p).unwrap();
        let q = load(&path).unwrap();
        assert_eq!(p.emit.w1, q.emit.w1);
        assert_eq!(p.emit.b2, q.emit.b2);
        assert_eq!(p.build.w2, q.build.w2);
        assert_eq!(p.baseline_emit, q.baseline_emit);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn modele_absent_echoue_honnetement() {
        let path = std::env::temp_dir().join(format!("phis_absent_{}.phis", std::process::id()));
        let _ = fs::remove_file(&path);
        assert!(load(&path).is_err()); // pas de proposeur de secours codé en dur
    }
}