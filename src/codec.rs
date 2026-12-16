use std::fs;
use std::path::Path;

use crate::abductor::PhisharpAgent;
use crate::tensor::{read_u64, write_u64};

const MAGIC_HEADER: &[u8; 8] = b"PHISARP1";
const FORMAT_VERSION: u64 = 1;

/// Sauvegarde déterministe de l'agent entraîné dans un fichier binaire `.phis`.
/// L'état transitoire en ligne de la mémoire matricielle est réinitialisé avant écriture :
/// seul le moteur connexioniste d'abduction (sans contenu) est persisté.
pub fn save_model(path: &Path, agent: &PhisharpAgent) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Impossible de créer le dossier {}: {}", parent.display(), e))?;
        }
    }

    let mut buf = Vec::with_capacity(65536);
    buf.extend_from_slice(MAGIC_HEADER);
    write_u64(&mut buf, FORMAT_VERSION);
    agent.write_to(&mut buf);

    let checksum = fnv1a_64(&buf);
    write_u64(&mut buf, checksum);

    fs::write(path, &buf)
        .map_err(|e| format!("Échec d'écriture du modèle {}: {}", path.display(), e))
}

/// Charge un agent Phisharp depuis un fichier `.phis` avec vérification d'intégrité FNV-1a 64 bits.
pub fn load_model(path: &Path) -> Result<PhisharpAgent, String> {
    let data = fs::read(path)
        .map_err(|e| format!("Impossible de lire le modèle {}: {}", path.display(), e))?;

    if data.len() < 24 {
        return Err("Fichier modèle .phis trop court ou corrompu".to_string());
    }
    if &data[0..8] != MAGIC_HEADER {
        return Err("En-tête magique invalide (attendu: PHISARP1)".to_string());
    }

    let payload_len = data.len() - 8;
    let mut csum_off = payload_len;
    let expected_csum = read_u64(&data, &mut csum_off)?;
    let actual_csum = fnv1a_64(&data[..payload_len]);
    if expected_csum != actual_csum {
        return Err(format!(
            "Somme de contrôle FNV-1a invalide (attendu {:016x}, lu {:016x})",
            actual_csum, expected_csum
        ));
    }

    let mut offset = 8usize;
    let version = read_u64(&data[..payload_len], &mut offset)?;
    if version != FORMAT_VERSION {
        return Err(format!("Version de format .phis non supportée: {}", version));
    }

    let mut agent = PhisharpAgent::read_from(&data[..payload_len], &mut offset)?;
    if offset != payload_len {
        return Err(format!(
            "Octets résiduels inattendus dans le fichier .phis ({} != {})",
            offset, payload_len
        ));
    }
    agent.memory.reset_online_state();
    Ok(agent)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}