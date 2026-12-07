//! Sérialisation de out/sharp.phis. Le layout est DÉRIVÉ de la config : on ne
//! stocke que la config et le vecteur de poids, et on valide la taille au chargement.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;

use crate::seeker::{SeekConfig, SeekLayout, SeekParams};

pub const MAGIC: &[u8; 8] = b"PHISRP03";
pub const FORMAT_VERSION: u32 = 3;

fn bad(msg: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, msg.to_string()) }

/// (C16) garde-fous de validité. Le lemme de court-circuit de jv2 dépend de
/// tau > 0 et w_max_l1 > 0 ; n_span_slots et max_mh bornent M ; checkpoints
/// doivent tomber dans 1..=t_steps sinon SeekTrace.causes est vide.
pub fn validate(cfg: &SeekConfig) -> Result<(), String> {
    if cfg.d_z == 0 || cfg.h_edge == 0 || cfg.h_bias == 0 { return Err("dimensions nulles".into()); }
    if !(cfg.tau_temp > 0.0) { return Err("tau_temp doit etre > 0 (sinon log IIT diverge)".into()); }
    if !(cfg.w_max_l1 > 0.0) { return Err("w_max_l1 doit etre > 0 (budget L1)".into()); }
    if cfg.t_steps == 0 { return Err("t_steps == 0".into()); }
    if cfg.top_k == 0 { return Err("top_k == 0 : aucun support, K reste nul".into()); }
    if cfg.max_mh < 2 { return Err("max_mh < 2".into()); }
    let mut ck: Vec<usize> = cfg.checkpoints.to_vec();
    ck.sort_unstable(); ck.dedup();
    if ck.is_empty() || ck[0] == 0 || *ck.last().unwrap() > cfg.t_steps {
        return Err(format!("checkpoints {:?} hors de 1..={}", cfg.checkpoints, cfg.t_steps));
    }
    Ok(())
}

pub fn save(p: &SeekParams<f64>, path: &Path) -> io::Result<()> {
    validate(&p.cfg).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    if let Some(par) = path.parent() {
        if !par.as_os_str().is_empty() { fs::create_dir_all(par)?; }
    }
    let mut f = File::create(path)?;
    let c = &p.cfg;
    f.write_all(MAGIC)?;
    f.write_all(&FORMAT_VERSION.to_le_bytes())?;
    for v in [c.d_z, c.h_edge, c.h_bias, c.t_steps,
              c.checkpoints[0], c.checkpoints[1], c.checkpoints[2],
              c.n_span_slots, c.max_span_len, c.max_mh, c.top_k] {
        f.write_all(&(v as u32).to_le_bytes())?;
    }
    for v in [c.w_max_l1, c.tau_temp, c.sigma_probe] { f.write_all(&v.to_le_bytes())?; }
    f.write_all(&(p.v.len() as u64).to_le_bytes())?;
    for &x in &p.v { f.write_all(&x.to_le_bytes())?; }
    f.flush()
}

pub fn load(path: &Path) -> io::Result<SeekParams<f64>> {
    let mut f = File::open(path)?;
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    f.read_exact(&mut b8)?;
    if &b8 != MAGIC { return Err(bad("en-tete PHISRP03 invalide")); }
    let ru32 = |f: &mut File, b: &mut [u8; 4]| -> io::Result<u32> {
        f.read_exact(b)?; Ok(u32::from_le_bytes(*b))
    };
    let rf64 = |f: &mut File, b: &mut [u8; 8]| -> io::Result<f64> {
        f.read_exact(b)?; Ok(f64::from_le_bytes(*b))
    };
    if ru32(&mut f, &mut b4)? != FORMAT_VERSION { return Err(bad("version non supportee")); }
    let mut us = [0usize; 11];
    for u in us.iter_mut() { *u = ru32(&mut f, &mut b4)? as usize; }
    let cfg = SeekConfig {
        d_z: us[0], h_edge: us[1], h_bias: us[2], t_steps: us[3],
        checkpoints: [us[4], us[5], us[6]],
        n_span_slots: us[7], max_span_len: us[8], max_mh: us[9], top_k: us[10],
        w_max_l1: rf64(&mut f, &mut b8)?,
        tau_temp: rf64(&mut f, &mut b8)?,
        sigma_probe: rf64(&mut f, &mut b8)?,
    };
    validate(&cfg).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    f.read_exact(&mut b8)?;
    let n = u64::from_le_bytes(b8) as usize;
    let lay = SeekLayout::new(&cfg);
    if n != lay.total {
        return Err(bad(&format!("taille incoherente : lu {}, attendu {}", n, lay.total)));
    }
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let x = rf64(&mut f, &mut b8)?;
        if !x.is_finite() { return Err(bad("poids non fini dans le fichier")); }
        v.push(x);
    }
    Ok(SeekParams { cfg, lay, v })
}