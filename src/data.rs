//! Procedural unlabeled byte-stream generator for meta-training the abduction
//! procedure and testing out-of-distribution relational generalization.
//!
//! Every emitted sample uses a fresh random S_256 bijection so the neural model
//! cannot memorize byte identities.

use crate::linalg::Rng;
use crate::relation::{apply_perm, random_byte_perm};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFamily {
    Constant,
    Periodic,
    PeriodicShifted,
    BlockRepeat,
    PalindromeFold,
    MotifWithDup,
    AllDistinct,
    RegimeSwitch,
    // Held-out structures reserved for honest OOD diagnostic evaluation.
    HeldOutInterleaved,
    HeldOutNestedFold,
}

impl SampleFamily {
    pub fn name(self) -> &'static str {
        match self {
            SampleFamily::Constant => "constant",
            SampleFamily::Periodic => "periodic",
            SampleFamily::PeriodicShifted => "periodic_shifted",
            SampleFamily::BlockRepeat => "block_repeat",
            SampleFamily::PalindromeFold => "palindrome_fold",
            SampleFamily::MotifWithDup => "motif_with_dup",
            SampleFamily::AllDistinct => "all_distinct",
            SampleFamily::RegimeSwitch => "regime_switch",
            SampleFamily::HeldOutInterleaved => "held_out_interleaved",
            SampleFamily::HeldOutNestedFold => "held_out_nested_fold",
        }
    }
}

#[derive(Clone, Debug)]
pub struct PerceptionSample {
    pub bytes: Vec<u8>,
    pub family: SampleFamily,
}

/// Build an arbitrary distinct-symbol seed motif of length `k` inside `0..k`,
/// later mapped through a random S_256 bijection.
fn distinct_motif(k: usize) -> Vec<u8> {
    (0..k).map(|i| i as u8).collect()
}

/// Generate a single training perception whose length lies in `[min_len, max_len]`.
pub fn sample_training_perception(rng: &mut Rng, max_len: usize) -> PerceptionSample {
    let min_len = 4usize.min(max_len);
    let len = if max_len > min_len {
        min_len + rng.next_usize(max_len - min_len + 1)
    } else {
        max_len
    };
    let perm = random_byte_perm(rng);
    let pick = rng.next_usize(100);

    let (raw, family) = if pick < 10 {
        (vec![0u8; len], SampleFamily::Constant)
    } else if pick < 36 {
        let p = 2 + rng.next_usize(5.min(len.max(2) - 1));
        let motif = distinct_motif(p);
        let mut s = Vec::with_capacity(len);
        for t in 0..len {
            s.push(motif[t % p]);
        }
        (s, SampleFamily::Periodic)
    } else if pick < 50 {
        let p = 2 + rng.next_usize(4.min(len.max(2) - 1));
        let phase = rng.next_usize(p);
        let motif = distinct_motif(p);
        let mut s = Vec::with_capacity(len);
        for t in 0..len {
            s.push(motif[(t + phase) % p]);
        }
        (s, SampleFamily::PeriodicShifted)
    } else if pick < 64 {
        let block = 2 + rng.next_usize(3);
        let mut s = Vec::with_capacity(len);
        for t in 0..len {
            s.push((t / block) as u8);
        }
        (s, SampleFamily::BlockRepeat)
    } else if pick < 76 {
        let half = (2 + rng.next_usize(5)).min(len);
        let mut s = Vec::with_capacity(len);
        for t in 0..len {
            let cycle = (half * 2).saturating_sub(2).max(1);
            let pos = t % cycle;
            let idx = if pos < half { pos } else { cycle - pos };
            s.push(idx as u8);
        }
        (s, SampleFamily::PalindromeFold)
    } else if pick < 88 {
        // Motif with internal repeated symbols (e.g. AABAC, ABBA, AAB).
        let p = 3 + rng.next_usize(4);
        let k_sym = 2 + rng.next_usize((p - 1).max(1));
        let mut motif = Vec::with_capacity(p);
        for _ in 0..p {
            motif.push(rng.next_usize(k_sym) as u8);
        }
        let mut s = Vec::with_capacity(len);
        for t in 0..len {
            s.push(motif[t % p]);
        }
        (s, SampleFamily::MotifWithDup)
    } else if pick < 94 {
        // Mid-stream regime switch: forces conjecture revision as window widens.
        let split = (len / 2).max(2);
        let p1 = 2 + rng.next_usize(2);
        let p2 = 2 + rng.next_usize(3);
        let offset = p1 as u8;
        let mut s = Vec::with_capacity(len);
        for t in 0..len {
            if t < split {
                s.push((t % p1) as u8);
            } else {
                s.push(offset + ((t - split) % p2) as u8);
            }
        }
        (s, SampleFamily::RegimeSwitch)
    } else {
        // Incompressible witness: teaches the neural length gate when compression fails.
        (distinct_motif(len), SampleFamily::AllDistinct)
    };

    PerceptionSample {
        bytes: apply_perm(&raw, &perm),
        family,
    }
}

/// Generate a held-out structural perception unseen as a family during training.
pub fn sample_heldout_perception(rng: &mut Rng, len: usize, toggle: bool) -> PerceptionSample {
    let perm = random_byte_perm(rng);
    let (raw, family) = if toggle {
        // Interleaved stream: even slots cycle 2 symbols, odd slots repeat 1 anchor.
        let mut s = Vec::with_capacity(len);
        for t in 0..len {
            if t % 2 == 0 {
                s.push(((t / 2) % 3) as u8);
            } else {
                s.push(3u8);
            }
        }
        (s, SampleFamily::HeldOutInterleaved)
    } else {
        // Mirrored block sequence: ABC -> AABBCC -> CCBBAA.
        let base = [0u8, 0u8, 1u8, 1u8, 2u8, 2u8, 2u8, 2u8, 1u8, 1u8, 0u8, 0u8];
        let mut s = Vec::with_capacity(len);
        for t in 0..len {
            s.push(base[t % base.len()]);
        }
        (s, SampleFamily::HeldOutNestedFold)
    };
    PerceptionSample {
        bytes: apply_perm(&raw, &perm),
        family,
    }
}

/// Generate a deliberate prefix-consistent switch stream for verifying
/// widening-window conjecture revision (e.g. ABABAB... switching to CDCDC...).
pub fn sample_conjecture_switch_stream(
    rng: &mut Rng,
    prefix_len: usize,
    suffix_len: usize,
) -> Vec<u8> {
    let perm = random_byte_perm(rng);
    let mut raw = Vec::with_capacity(prefix_len + suffix_len);
    for t in 0..prefix_len {
        raw.push((t % 2) as u8);
    }
    for t in 0..suffix_len {
        raw.push(2u8 + ((t / 2) % 3) as u8);
    }
    apply_perm(&raw, &perm)
}