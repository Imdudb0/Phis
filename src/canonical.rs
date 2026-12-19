//! Forme canonique nu (D2.1), verifications en O(N) par reinitialisation paresseuse
//! (P3.5(iii), P9.3(a), R26.2), decodage des cellules latentes (D17.1, R26.2)
//! et bijection partielle lambda (L7.2(iv)).

use std::collections::HashMap;

use crate::config::{ALPHABET_SIZE, PhisError};

const UNSEEN: u32 = u32::MAX;

/// Espace de travail reutilisable garantissant un cout O(N) strict (sans remise a zero O(b)).
pub struct CanonicalScratch {
    map_a: [u32; ALPHABET_SIZE],
    map_b: [u32; ALPHABET_SIZE],
    used_a: Vec<u8>,
    used_b: Vec<u8>,
}

impl Default for CanonicalScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl CanonicalScratch {
    pub fn new() -> Self {
        Self {
            map_a: [UNSEEN; ALPHABET_SIZE],
            map_b: [UNSEEN; ALPHABET_SIZE],
            used_a: Vec::with_capacity(ALPHABET_SIZE),
            used_b: Vec::with_capacity(ALPHABET_SIZE),
        }
    }

    #[inline]
    fn reset_a(&mut self) {
        for &byte in &self.used_a {
            self.map_a[byte as usize] = UNSEEN;
        }
        self.used_a.clear();
    }

    #[inline]
    fn reset_b(&mut self) {
        for &byte in &self.used_b {
            self.map_b[byte as usize] = UNSEEN;
        }
        self.used_b.clear();
    }

    #[inline]
    fn rank_a(&mut self, byte: u8) -> u32 {
        let idx = byte as usize;
        let cur = self.map_a[idx];
        if cur != UNSEEN {
            cur
        } else {
            let r = self.used_a.len() as u32;
            self.map_a[idx] = r;
            self.used_a.push(byte);
            r
        }
    }

    #[inline]
    fn rank_b(&mut self, byte: u8) -> u32 {
        let idx = byte as usize;
        let cur = self.map_b[idx];
        if cur != UNSEEN {
            cur
        } else {
            let r = self.used_b.len() as u32;
            self.map_b[idx] = r;
            self.used_b.push(byte);
            r
        }
    }

    /// Forme canonique nu(seq) en O(|seq|) (D2.1).
    pub fn canonicalize_on(&mut self, seq: &[u8], out: &mut Vec<u8>) {
        self.reset_a();
        out.clear();
        out.reserve(seq.len());
        for &byte in seq {
            out.push(self.rank_a(byte) as u8);
        }
    }

    /// Nombre de lettres distinctes k(seq) en O(|seq|).
    pub fn distinct_byte_count(&mut self, seq: &[u8]) -> usize {
        self.reset_a();
        for &byte in seq {
            let _ = self.rank_a(byte);
        }
        self.used_a.len()
    }

    /// Test O(N) de Psi in M(E) : nu(E o Psi) == nu(E) (P9.3(a), R26.1-R26.2).
    pub fn verify_obs_canonical_on(&mut self, effect: &[u8], psi: &[usize]) -> Result<bool, PhisError> {
        if effect.len() != psi.len() {
            return Err(PhisError::IndexOutOfBounds {
                context: "longueur psi != longueur effet",
                index: psi.len(),
                limit: effect.len(),
            });
        }
        self.reset_a();
        self.reset_b();
        for p in 0..effect.len() {
            let target = psi[p];
            if target >= effect.len() {
                return Err(PhisError::IndexOutOfBounds {
                    context: "psi[p]",
                    index: target,
                    limit: effect.len(),
                });
            }
            let ra = self.rank_a(effect[p]);
            let rb = self.rank_b(effect[target]);
            if ra != rb {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Test O(N) de Ver_theta(c; E_sigma) : nu(c o mu) == nu(E_sigma) (P3.5(iii), R26.2).
    pub fn verify_mold_canonical_on(
        &mut self,
        effect: &[u8],
        cause: &[u8],
        mu: &[usize],
    ) -> Result<bool, PhisError> {
        if effect.len() != mu.len() {
            return Err(PhisError::IndexOutOfBounds {
                context: "longueur mu != longueur effet",
                index: mu.len(),
                limit: effect.len(),
            });
        }
        self.reset_a();
        self.reset_b();
        for p in 0..effect.len() {
            let q = mu[p];
            if q >= cause.len() {
                return Err(PhisError::IndexOutOfBounds {
                    context: "mu[p]",
                    index: q,
                    limit: cause.len(),
                });
            }
            let ra = self.rank_a(effect[p]);
            let rb = self.rank_b(cause[q]);
            if ra != rb {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Decodeur `Dec` (D17.1, R26.2) : octets exacts E|_{Q^h} puis plus petites lettres
    /// libres de Sigma \ val(E) affectees par ordre d'apparition aux identifiants latents.
    /// Retourne `Ok(None)` ssi k(E) + k_lat > 256.
    pub fn decode_cause(
        &mut self,
        effect: &[u8],
        q_indices: &[usize],
        z_ids: &[usize],
    ) -> Result<Option<Vec<u8>>, PhisError> {
        self.reset_a();
        for &byte in effect {
            let _ = self.rank_a(byte);
        }

        // Construit la liste strictement croissante des lettres libres.
        let mut free_bytes = Vec::with_capacity(ALPHABET_SIZE - self.used_a.len());
        for v in 0..ALPHABET_SIZE {
            if self.map_a[v] == UNSEEN {
                free_bytes.push(v as u8);
            }
        }

        let mut cause = Vec::with_capacity(q_indices.len() + z_ids.len());
        for &q in q_indices {
            if q >= effect.len() {
                return Err(PhisError::IndexOutOfBounds {
                    context: "q in Q^h",
                    index: q,
                    limit: effect.len(),
                });
            }
            cause.push(effect[q]);
        }

        let mut assigned: HashMap<usize, u8> = HashMap::new();
        let mut free_cursor = 0usize;
        for &z in z_ids {
            if let Some(&byte) = assigned.get(&z) {
                cause.push(byte);
            } else {
                if free_cursor >= free_bytes.len() {
                    return Ok(None);
                }
                let byte = free_bytes[free_cursor];
                free_cursor += 1;
                assigned.insert(z, byte);
                cause.push(byte);
            }
        }

        Ok(Some(cause))
    }
}

/// Construit la correspondance partielle injective lambda : val(c o mu) -> val(E)
/// verifiant lambda(c[mu[p]]) = E[p] (L7.2(iv)). Retourne les paires triees par octet cause.
pub fn partial_lambda_map(
    effect: &[u8],
    cause: &[u8],
    mu: &[usize],
) -> Result<Vec<(u8, u8)>, PhisError> {
    if effect.len() != mu.len() {
        return Err(PhisError::IndexOutOfBounds {
            context: "longueur mu != longueur effet",
            index: mu.len(),
            limit: effect.len(),
        });
    }
    let mut fwd: [Option<u8>; ALPHABET_SIZE] = [None; ALPHABET_SIZE];
    let mut rev: [Option<u8>; ALPHABET_SIZE] = [None; ALPHABET_SIZE];

    for p in 0..effect.len() {
        let q = mu[p];
        if q >= cause.len() {
            return Err(PhisError::IndexOutOfBounds {
                context: "mu[p]",
                index: q,
                limit: cause.len(),
            });
        }
        let cb = cause[q];
        let eb = effect[p];
        if let Some(prev) = fwd[cb as usize] {
            if prev != eb {
                return Err(PhisError::LambdaConflict {
                    cause_byte: cb,
                    prev_effect: prev,
                    new_effect: eb,
                });
            }
        } else {
            if let Some(prev_c) = rev[eb as usize] {
                if prev_c != cb {
                    return Err(PhisError::VerificationInvariantFailed(
                        "non-injectivite de lambda sur la codomaine",
                    ));
                }
            }
            fwd[cb as usize] = Some(eb);
            rev[eb as usize] = Some(cb);
        }
    }

    let mut pairs = Vec::new();
    for cb in 0..ALPHABET_SIZE {
        if let Some(eb) = fwd[cb] {
            pairs.push((cb as u8, eb));
        }
    }
    Ok(pairs)
}