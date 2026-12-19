//! Procedure exacte d'invocation `ask --model out/sharp.phis --file perceived.eff` (§29.1-§29.4).
//!
//! Etapes :
//! 1. Chargement et validation stricte de `out/sharp.phis` (SHA-256, dimensions, orthogonalite, |theta|).
//! 2. Lecture brute de `perceived.eff` (refus si n = 0).
//! 3. Memoire matricielle vierge D12.1 + verification d'absence d'alias P12.2(b)-(c).
//! 4. Feuille en ligne append-only P12.3(a),(d).
//! 5. Court-circuit structurel P8.4 / A21.0 si k(E_sigma) > M_c.
//! 6. Passe avant deterministe hardmax (tau = 0) avec portes v_h^{tot} (R26.1).
//! 7. Double verification canonique independante O(N) sur les octets bruts (P3.5(iii), L7.2(iv)).

use std::fmt::Write;
use std::fs;
use std::path::Path;

use crate::canonical::{partial_lambda_map, CanonicalScratch};
use crate::config::{AddressingMode, PhisError};
use crate::memory::{folded_coord, MatrixMemory, OnlineLeaf};
use crate::network::PhisNetwork;
use crate::phis::PhisModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AskStatus {
    Etablie,
    Conjecture,
    Bot,
}

impl AskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            AskStatus::Etablie => "ETABLIE",
            AskStatus::Conjecture => "CONJECTURE",
            AskStatus::Bot => "BOT",
        }
    }

    /// Codes de retour exacts §29.4 : 0 (ETABLIE), 10 (CONJECTURE), 11 (BOT).
    pub fn exit_code(self) -> i32 {
        match self {
            AskStatus::Etablie => 0,
            AskStatus::Conjecture => 10,
            AskStatus::Bot => 11,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskWitness {
    /// Indice de tete j* (1-base dans 1..=B).
    pub head: usize,
    pub q_size: usize,
    pub n_lat: usize,
    pub n_c: usize,
    /// Octets bruts de la cause c in Sigma^{n_c}.
    pub cause_bytes: Vec<u8>,
    /// Field de references mu^{j*}(1)..=mu^{j*}(N) (indices 1-bases dans 1..=n_c).
    pub mu_one_based: Vec<usize>,
    /// Analogie observee Psi^{j*}(1)..=Psi^{j*}(N) (indices 1-bases dans 1..=N) si `obs_gate`.
    pub obs_psi_one_based: Option<Vec<usize>>,
    /// Bijection partielle lambda : val(c o mu) -> val(E_sigma), triee par octet cause.
    pub lambda_map: Vec<(u8, u8)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskOutput {
    pub status: AskStatus,
    pub shape_real: (usize, usize),
    pub shape_perceived: (usize, usize),
    pub truncated: bool,
    pub witness: Option<AskWitness>,
}

impl AskOutput {
    /// Rendu texte canonique deterministe octet pour octet (§29.4).
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(&mut out, "status={}", self.status.as_str());
        let _ = writeln!(
            &mut out,
            "shape_real=({},{})",
            self.shape_real.0, self.shape_real.1
        );
        let _ = writeln!(
            &mut out,
            "shape_perceived=({},{})",
            self.shape_perceived.0, self.shape_perceived.1
        );
        let _ = writeln!(&mut out, "truncated={}", self.truncated);

        if let Some(ref w) = self.witness {
            let _ = writeln!(&mut out, "head={}", w.head);
            let _ = writeln!(&mut out, "q_size={}", w.q_size);
            let _ = writeln!(&mut out, "n_lat={}", w.n_lat);
            let _ = writeln!(&mut out, "n_c={}", w.n_c);
            out.push_str("cause_hex=");
            for &b in &w.cause_bytes {
                let _ = write!(&mut out, "{b:02x}");
            }
            out.push('\n');

            out.push_str("mu_1based=");
            write_usize_csv(&mut out, &w.mu_one_based);
            out.push('\n');

            if let Some(ref psi) = w.obs_psi_one_based {
                out.push_str("obs_psi_1based=");
                write_usize_csv(&mut out, psi);
                out.push('\n');
            }

            out.push_str("lambda_map=");
            for (idx, &(cb, eb)) in w.lambda_map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let _ = write!(&mut out, "{cb:02x}:{eb:02x}");
            }
            out.push('\n');
        }

        out
    }
}

/// Charge le modele et le fichier brut `.eff`, puis execute `ask_bytes`.
pub fn ask_file<P: AsRef<Path>, Q: AsRef<Path>>(
    model_path: P,
    file_path: Q,
) -> Result<AskOutput, PhisError> {
    let model = PhisModel::load_from_path(model_path)?;
    let raw = fs::read(file_path).map_err(|e| PhisError::Io(e.to_string()))?;
    ask_bytes(&model, &raw)
}

/// Execute la procedure exacte §29.3 sur un modele valide et un flux d'octets brut.
pub fn ask_bytes(model: &PhisModel, raw: &[u8]) -> Result<AskOutput, PhisError> {
    // Etape 1 : validation complete du modele (dimensions, orthogonalite, |theta|, finitude)
    let net = PhisNetwork::new(model)?;
    let cfg = &model.config;

    // Etape 2 : lecture et capacite (D1.2, D13.2, C9)
    let n_real = raw.len();
    if n_real == 0 {
        return Err(PhisError::EmptyPerception);
    }
    let kappa_l = match cfg.addressing {
        AddressingMode::Folded => cfg.capacity_cells()?,
        AddressingMode::Coord => cfg.d1,
    };
    let n_perc = n_real.min(kappa_l);
    let truncated = n_real > kappa_l;
    let raw_perc = &raw[..n_perc];

    // Etape 3 : memoire matricielle vierge D12.1 + verification d'absence d'alias P12.2(b)-(c)
    let mut mem = MatrixMemory::new(model.keys.clone(), cfg.precision)?;
    let mut mem_coords = Vec::with_capacity(n_perc);
    let mut coords = Vec::with_capacity(n_perc);

    for t in 1..=n_perc {
        let mc = match cfg.addressing {
            AddressingMode::Folded => folded_coord(t, cfg.d1, cfg.d2)?,
            AddressingMode::Coord => (t, 1),
        };
        mem.wr_add_one_hot(mc.0, mc.1, raw_perc[t - 1])?;
        mem_coords.push(mc);
        coords.push((t, 1));
    }

    let mut perceived = Vec::with_capacity(n_perc);
    for (idx, &(mi, mj)) in mem_coords.iter().enumerate() {
        let b = mem.read_exact_byte(mi, mj)?;
        if b != raw_perc[idx] {
            return Err(PhisError::VerificationInvariantFailed(
                "lecture memoire divergente de l'octet source",
            ));
        }
        perceived.push(b);
    }

    // Etape 4 : construction en ligne de la sous-feuille principale R(E_{sigma_kappa}) (P12.3(a),(d))
    let mut leaf = OnlineLeaf::new(n_perc)?;
    let mut addrs = Vec::with_capacity(n_perc);
    for (idx, &byte) in perceived.iter().enumerate() {
        leaf.write_new(idx, byte)?;
        addrs.push(idx);
    }
    let r_eff = leaf.extract_submatrix(&addrs)?;

    // Etape 5 : court-circuit structurel P8.4 / A21.0
    let mut scratch = CanonicalScratch::new();
    let k_eff = scratch.distinct_byte_count(&perceived);
    if k_eff > cfg.m_c {
        return Ok(AskOutput {
            status: AskStatus::Bot,
            shape_real: (n_real, 1),
            shape_perceived: (n_perc, 1),
            truncated,
            witness: None,
        });
    }

    // Etape 6 : passe avant deterministe hardmax (tau = 0, court-circuit a j*)
    let fwd = net.forward_select(&r_eff, Some(&perceived), &coords)?;
    let Some(j_star) = fwd.selected_head else {
        return Ok(AskOutput {
            status: AskStatus::Bot,
            shape_real: (n_real, 1),
            shape_perceived: (n_perc, 1),
            truncated,
            witness: None,
        });
    };

    let selected = fwd
        .heads
        .iter()
        .find(|hr| hr.head == j_star)
        .ok_or(PhisError::VerificationInvariantFailed(
            "tete selectionnee introuvable dans heads",
        ))?;

    // Etape 7 : double verification canonique independante O(N) sur les octets bruts (§29.3)
    if selected.head == 0 || selected.head > cfg.heads {
        return Err(PhisError::VerificationInvariantFailed(
            "indice de tete hors bornes 1..=B",
        ));
    }
    if selected.n_c == 0
        || selected.n_c != selected.q_indices.len() + selected.z_ids.len()
        || selected.n_c > cfg.m_c
    {
        return Err(PhisError::VerificationInvariantFailed(
            "invariant de taille de cause n_c viole",
        ));
    }

    let mut verify_scratch = CanonicalScratch::new();
    let cause_bytes = verify_scratch
        .decode_cause(raw_perc, &selected.q_indices, &selected.z_ids)?
        .ok_or(PhisError::VerificationInvariantFailed(
            "double decodage de cause retourne None",
        ))?;
    if let Some(ref inner_cause) = selected.cause_bytes {
        if inner_cause != &cause_bytes {
            return Err(PhisError::VerificationInvariantFailed(
                "divergence entre cause interne et cause re-decodee",
            ));
        }
    }

    let mold_ok = verify_scratch.verify_mold_canonical_on(raw_perc, &cause_bytes, &selected.mu)?;
    if !mold_ok {
        return Err(PhisError::VerificationInvariantFailed(
            "double verification canonique du moule echouee",
        ));
    }

    let obs_psi_one_based = if cfg.flags.obs_gate {
        let obs_ok = verify_scratch.verify_obs_canonical_on(raw_perc, &selected.psi)?;
        if !obs_ok {
            return Err(PhisError::VerificationInvariantFailed(
                "double verification canonique de Psi echouee",
            ));
        }
        Some(selected.psi.iter().map(|&idx| idx + 1).collect())
    } else {
        None
    };

    let lambda_map = partial_lambda_map(raw_perc, &cause_bytes, &selected.mu)?;
    let mu_one_based = selected.mu.iter().map(|&idx| idx + 1).collect();
    let status = if truncated {
        AskStatus::Conjecture
    } else {
        AskStatus::Etablie
    };

    Ok(AskOutput {
        status,
        shape_real: (n_real, 1),
        shape_perceived: (n_perc, 1),
        truncated,
        witness: Some(AskWitness {
            head: selected.head,
            q_size: selected.q_indices.len(),
            n_lat: selected.z_ids.len(),
            n_c: selected.n_c,
            cause_bytes,
            mu_one_based,
            obs_psi_one_based,
            lambda_map,
        }),
    })
}

fn write_usize_csv(out: &mut String, values: &[usize]) {
    for (idx, &v) in values.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
}