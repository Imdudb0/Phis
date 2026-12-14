//! Phisharp — moteur d'abduction générale.
//! « Le sens est abductif par sa genèse, causal par ses effets. »
//!
//! effet -> observer des hypothèses -> tirer la conclusion -> Moule -> retenir ou réviser

pub mod conclude;
pub mod conjecture;
pub mod explain;
pub mod learn;
pub mod memory;
pub mod net;
pub mod observe;
pub mod relation;
pub mod blind;

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use memory::Memory;
use net::{Mlp, Rng, bad, read_u32};

const MAGIC: &[u8; 4] = b"PHIS";
const VERSION: u32 = 1;

/// L'agent : une mémoire matricielle et deux réseaux.
pub struct Model {
    pub memory: Memory,
    pub observer: Mlp,
    pub concluder: Mlp,
}

impl Model {
    pub fn new(memory: Memory, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Self {
            memory,
            observer: Mlp::new(&[observe::OBS_IN, 24, 16, 1], &mut rng),
            concluder: Mlp::new(&[conclude::CON_IN, 32, 16, 1], &mut rng),
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(MAGIC)?;
        for v in [VERSION, self.memory.length as u32, self.memory.width as u32] {
            out.write_all(&v.to_le_bytes())?;
        }
        self.observer.write(&mut out)?;
        self.concluder.write(&mut out)?;
        out.flush()
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let mut inp = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 4];
        inp.read_exact(&mut magic)?;
        if &magic != MAGIC || read_u32(&mut inp)? != VERSION {
            return Err(bad("en-tête"));
        }
        let length = read_u32(&mut inp)? as usize;
        let width = read_u32(&mut inp)? as usize;
        let memory = Memory::new(length, width).ok_or_else(|| bad("capacité mémoire"))?;
        let observer = Mlp::read(&mut inp)?;
        let concluder = Mlp::read(&mut inp)?;
        if observer.inputs() != observe::OBS_IN || concluder.inputs() != conclude::CON_IN {
            return Err(bad("architecture"));
        }
        Ok(Self { memory, observer, concluder })
    }
}