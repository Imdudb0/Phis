use crate::ALPHABET_SIZE;
use crate::config::TrainHparams;
use crate::rng::Rng;

/// Familles structurelles universelles F_1..F_7 + ruptures + bruit (§3.1–§3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    F1Periodic,
    F2BlockRepeat,
    F3MarkovDet,
    F4MirrorPal,
    F5ShiftCounter,
    F6EquivClasses,
    F7Hierarchical,
    Rupture(usize, usize), // (index famille avant, index famille après)
    Noise,
}

impl Family {
    pub fn class_id(&self) -> usize {
        match self {
            Family::F1Periodic => 0,
            Family::F2BlockRepeat => 1,
            Family::F3MarkovDet => 2,
            Family::F4MirrorPal => 3,
            Family::F5ShiftCounter => 4,
            Family::F6EquivClasses => 5,
            Family::F7Hierarchical => 6,
            Family::Rupture(_, _) => 7,
            Family::Noise => 8,
        }
    }

    pub fn from_index(idx: usize) -> Self {
        match idx % 7 {
            0 => Family::F1Periodic,
            1 => Family::F2BlockRepeat,
            2 => Family::F3MarkovDet,
            3 => Family::F4MirrorPal,
            4 => Family::F5ShiftCounter,
            5 => Family::F6EquivClasses,
            _ => Family::F7Hierarchical,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SeqSample {
    pub bytes: Vec<u8>,
    pub nu_brk: Vec<u8>,
    pub family: Family,
    pub t_star: Option<usize>,
    pub is_structured: bool,
}

/// Bijection exacte S_train du Lemme 3.1 : associe bijectivement un index k < 2*n_a*n_b
/// à un triplet (label_domaine, a, b) sur l'univers synthétique.
#[inline]
pub fn s_train_bijection(k: usize, n_a: usize, n_b: usize) -> (usize, usize, usize) {
    let block = n_a * n_b;
    let total = 2 * block;
    debug_assert!(k < total);
    let side = k / block;
    let rem = k % block;
    (side, rem / n_b, rem % n_b)
}

#[inline]
pub fn s_train_inverse(side: usize, a: usize, b: usize, n_a: usize, n_b: usize) -> usize {
    debug_assert!(side < 2 && a < n_a && b < n_b);
    side * (n_a * n_b) + a * n_b + b
}

/// Applique une permutation de jauge pi in S_256 à un échantillon.
pub fn permute_sample(sample: &SeqSample, perm: &[u8; ALPHABET_SIZE]) -> SeqSample {
    let bytes = sample.bytes.iter().map(|&b| perm[b as usize]).collect();
    SeqSample {
        bytes,
        nu_brk: sample.nu_brk.clone(),
        family: sample.family,
        t_star: sample.t_star,
        is_structured: sample.is_structured,
    }
}

/// Choisit k symboles distincts uniformément dans [0..256) (zéro dépendance à l'ordre ASCII).
fn pick_distinct_symbols(k: usize, rng: &mut Rng) -> Vec<u8> {
    let mut pool = [0u8; ALPHABET_SIZE];
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = i as u8;
    }
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let j = i + rng.usize_below(ALPHABET_SIZE - i);
        pool.swap(i, j);
        out.push(pool[i]);
    }
    out
}

/// Synthétise une séquence d'une famille structurelle pure F_1..F_7 de longueur exacte `len`.
pub fn make_structural_seq(fam: Family, len: usize, rng: &mut Rng) -> (Vec<u8>, Vec<u8>) {
    let mut bytes = Vec::with_capacity(len);
    let mut brk = Vec::with_capacity(len);
    match fam {
        Family::F1Periodic => {
            let p = rng.usize_range(2, 6);
            let syms = pick_distinct_symbols(p, rng);
            for t in 0..len {
                bytes.push(syms[t % p]);
                brk.push(if (t + 1) % p == 0 { 1 } else { 0 });
            }
        }
        Family::F2BlockRepeat => {
            let bl = rng.usize_range(2, 4);
            let syms = pick_distinct_symbols(bl, rng);
            let rep = rng.usize_range(2, 3);
            let cycle = bl * rep;
            for t in 0..len {
                bytes.push(syms[t % bl]);
                let pos = (t + 1) % cycle;
                brk.push(if pos == 0 || pos % bl == 0 { 1 } else { 0 });
            }
        }
        Family::F3MarkovDet => {
            let n_st = rng.usize_range(3, 5);
            let syms = pick_distinct_symbols(n_st, rng);
            let mut next0 = vec![0usize; n_st];
            let mut next1 = vec![0usize; n_st];
            for s in 0..n_st {
                next0[s] = (s + 1) % n_st;
                next1[s] = (s + 2) % n_st;
            }
            let mut st = 0usize;
            for t in 0..len {
                bytes.push(syms[st]);
                let toggle = (t + 1) % 4 == 0;
                brk.push(if toggle { 1 } else { 0 });
                st = if toggle { next1[st] } else { next0[st] };
            }
        }
        Family::F4MirrorPal => {
            let half = rng.usize_range(2, 3);
            let syms = pick_distinct_symbols(half, rng);
            let mut pat = Vec::with_capacity(2 * half);
            for i in 0..half {
                pat.push(syms[i]);
            }
            for i in (0..half).rev() {
                pat.push(syms[i]);
            }
            let plen = pat.len();
            for t in 0..len {
                bytes.push(pat[t % plen]);
                brk.push(if (t + 1) % plen == 0 { 1 } else { 0 });
            }
        }
        Family::F5ShiftCounter => {
            let w = rng.usize_range(2, 4);
            let syms = pick_distinct_symbols(w, rng);
            for t in 0..len {
                let slot = t / w;
                let off = t % w;
                bytes.push(syms[(slot + off) % w]);
                brk.push(if off + 1 == w { 1 } else { 0 });
            }
        }
        Family::F6EquivClasses => {
            let n_cls = rng.usize_range(2, 3);
            let per_cls = 2usize;
            let all_syms = pick_distinct_symbols(n_cls * per_cls, rng);
            for t in 0..len {
                let c = t % n_cls;
                let pick = rng.usize_below(per_cls);
                bytes.push(all_syms[c * per_cls + pick]);
                brk.push(if (t + 1) % n_cls == 0 { 1 } else { 0 });
            }
        }
        Family::F7Hierarchical => {
            let p_in = 2usize;
            let p_out = 2usize;
            let syms = pick_distinct_symbols(p_in * p_out, rng);
            let macro_len = p_in * p_out * 2;
            for t in 0..len {
                let m_pos = t % macro_len;
                let grp = (m_pos / (p_in * 2)) % p_out;
                let elem = m_pos % p_in;
                bytes.push(syms[grp * p_in + elem]);
                brk.push(if (m_pos + 1) % (p_in * 2) == 0 { 1 } else { 0 });
            }
        }
        _ => {
            for _ in 0..len {
                bytes.push(rng.usize_below(ALPHABET_SIZE) as u8);
                brk.push(0);
            }
        }
    }
    (bytes, brk)
}

/// Tire un échantillon selon les proportions (pi_str, pi_brk, pi_noise) du curriculum (§3.1 / §4.7).
pub fn sample_curriculum(
    hp: &TrainHparams,
    len_lo: usize,
    len_hi: usize,
    max_family_idx: usize,
    rng: &mut Rng,
) -> SeqSample {
    let len = rng.usize_range(len_lo, len_hi).max(4);
    let u = rng.next_f64_01();
    if u < hp.pi_str {
        let f_idx = rng.usize_below(max_family_idx.clamp(1, 7));
        let fam = Family::from_index(f_idx);
        let (bytes, nu_brk) = make_structural_seq(fam, len, rng);
        SeqSample {
            bytes,
            nu_brk,
            family: fam,
            t_star: None,
            is_structured: true,
        }
    } else if u < hp.pi_str + hp.pi_brk {
        let f1_idx = rng.usize_below(max_family_idx.clamp(1, 7));
        let mut f2_idx = rng.usize_below(max_family_idx.clamp(1, 7));
        if f2_idx == f1_idx {
            f2_idx = (f1_idx + 1) % 7;
        }
        let t_star = rng.usize_range(len / 3, (2 * len) / 3).max(2);
        let (mut bytes, mut nu_brk) = make_structural_seq(Family::from_index(f1_idx), t_star, rng);
        let (b2, n2) = make_structural_seq(Family::from_index(f2_idx), len - t_star, rng);
        bytes.extend_from_slice(&b2);
        nu_brk.extend_from_slice(&n2);
        SeqSample {
            bytes,
            nu_brk,
            family: Family::Rupture(f1_idx, f2_idx),
            t_star: Some(t_star),
            is_structured: false,
        }
    } else {
        let (bytes, nu_brk) = make_structural_seq(Family::Noise, len, rng);
        SeqSample {
            bytes,
            nu_brk,
            family: Family::Noise,
            t_star: None,
            is_structured: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lemma31_bijection_and_families() {
        let (na, nb) = (5, 7);
        for k in 0..2 * na * nb {
            let (s, a, b) = s_train_bijection(k, na, nb);
            assert_eq!(s_train_inverse(s, a, b, na, nb), k);
        }
        let mut rng = Rng::from_seed(61);
        for idx in 0..7 {
            let (b, n) = make_structural_seq(Family::from_index(idx), 24, &mut rng);
            assert_eq!(b.len(), 24);
            assert_eq!(n.len(), 24);
        }
        let hp = TrainHparams::reference();
        let samp = sample_curriculum(&hp, 12, 24, 7, &mut rng);
        let perm = rng.random_perm_sa();
        let sp = permute_sample(&samp, &perm);
        assert_eq!(sp.bytes.len(), samp.bytes.len());
    }
}