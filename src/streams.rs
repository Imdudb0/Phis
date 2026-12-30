//! Familles de flux (§12.2) + curriculum court→long (§10.9).
//! Générateur de bench, PAS l'agent : l'universalité est d'interface (§0).

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Period, Palindrome, Copy, Mixed, NoiseDistinct, NoiseBinary, Rupture, Joins,
}

pub const ALL: [Family; 8] = [
    Family::Period, Family::Palindrome, Family::Copy, Family::Mixed,
    Family::NoiseDistinct, Family::NoiseBinary, Family::Rupture, Family::Joins,
];

fn alphabet(rng: &mut Rng, k: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(k);
    while v.len() < k {
        let b = rng.below(256) as u8;
        if !v.contains(&b) { v.push(b); }
    }
    v
}

pub fn make(fam: Family, n: usize, rng: &mut Rng) -> Vec<u8> {
    let n = n.max(2);
    match fam {
        Family::Period => {
            let p = 1 + rng.below(4.min(n / 2));
            let bl = rng.below(3);
            let al = alphabet(rng, 2 + bl);
            let pat: Vec<u8> = (0..p).map(|_| al[rng.below(al.len())]).collect();
            (0..n).map(|i| pat[i % p]).collect()
        }
        Family::Palindrome => {
            let al = alphabet(rng, 3);
            let half: Vec<u8> = (0..n / 2).map(|_| al[rng.below(al.len())]).collect();
            let mut v = half.clone();
            if n % 2 == 1 { v.push(al[rng.below(al.len())]); }
            for i in (0..half.len()).rev() { v.push(half[i]); }
            v
        }
        Family::Copy => {
            let k = 2 + rng.below((n / 2).saturating_sub(2).max(1));
            let al = alphabet(rng, 3);
            let block: Vec<u8> = (0..k).map(|_| al[rng.below(al.len())]).collect();
            let mut v = Vec::with_capacity(n);
            while v.len() < n {
                for &b in &block { if v.len() < n { v.push(b); } }
            }
            v
        }
        Family::Mixed => {
            let n1 = n / 2;
            let al = alphabet(rng, 2);
            let mut v: Vec<u8> = (0..n1).map(|i| al[i % 2]).collect();
            let al2 = alphabet(rng, 6);
            while v.len() < n { v.push(al2[rng.below(al2.len())]); }
            v
        }
        Family::NoiseDistinct => {
            let mut v: Vec<u8> = (0..n.min(256)).map(|i| i as u8).collect();
            rng.shuffle(&mut v);
            v
        }
        Family::NoiseBinary => {
            let al = alphabet(rng, 2);
            (0..n).map(|_| al[rng.below(2)]).collect()
        }
        Family::Rupture => {
            let n1 = n / 2;
            let al = alphabet(rng, 4);
            let p1 = 1 + rng.below(3);
            let mut v: Vec<u8> = (0..n1).map(|i| al[i % p1]).collect();
            let p2 = p1 % 3 + 1;
            while v.len() < n { let i = v.len() - n1; v.push(al[(i % p2 + 1) % al.len()]); }
            v
        }
        Family::Joins => {
            // Chaîne définitionnelle multi-sauts (§8.6) : chemins via sous-chaînes partagées.
            let pairs = [("chat", "animal"), ("animal", "etre"), ("etre", "vivant"), ("vivant", "organisme")];
            let mut s = String::new();
            for (a, b) in pairs { s.push_str(a); s.push(':'); s.push_str(b); s.push('\n'); }
            s.push_str("chat?");
            s.into_bytes()
        }
    }
}

/// Curriculum : identifiable d'abord, ambigu/bruit ensuite (§10.4, §10.9).
pub fn curriculum(ep: usize, n: usize, rng: &mut Rng) -> (Family, Vec<u8>) {
    let fam = if ep % 4 == 0 {
        ALL[ep % ALL.len()]
    } else {
        [Family::Period, Family::Palindrome, Family::Copy, Family::Mixed][rng.below(4)]
    };
    (fam, make(fam, n, rng))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palindrome_est_palindrome() {
        let mut r = Rng::new(1);
        let v = make(Family::Palindrome, 12, &mut r);
        let n = v.len();
        for i in 0..n { assert_eq!(v[i], v[n - 1 - i]); }
    }

    #[test]
    fn bruit_distinct_sans_repetition() {
        let mut r = Rng::new(2);
        let v = make(Family::NoiseDistinct, 64, &mut r);
        let mut s = v.clone(); s.sort(); s.dedup();
        assert_eq!(s.len(), v.len());
    }

    #[test]
    fn periode_correcte() {
        let mut r = Rng::new(3);
        let v = make(Family::Period, 20, &mut r);
        assert_eq!(v.len(), 20);
        assert!(v[0] == v[2] || v[0] == v[1]); // période ≤ 4, au moins une égalité proche
    }

    #[test]
    fn longueurs() {
        let mut r = Rng::new(4);
        for f in ALL { assert!(make(f, 16, &mut r).len() >= 2); }
    }
}