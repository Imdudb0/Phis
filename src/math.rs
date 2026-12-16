#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    pub fn normal(&mut self, std: f32) -> f32 {
        let u1 = (self.next_f32()).max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        r * theta.cos() * std
    }

    pub fn permute_bytes(&mut self) -> [u8; 256] {
        let mut arr = [0u8; 256];
        for (i, v) in arr.iter_mut().enumerate() {
            *v = i as u8;
        }
        for i in (1..256).rev() {
            let j = self.usize(i + 1);
            arr.swap(i, j);
        }
        arr
    }
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Construit la matrice d'égalité pure E_{ij} = 1 si a[i] == a[j], 0 sinon.
/// Strictement invariante à toute bijection de valeurs.
pub fn equality_matrix(seq: &[usize]) -> Vec<f32> {
    let n = seq.len();
    let mut eq = vec![0.0f32; n * n];
    for i in 0..n {
        eq[i * n + i] = 1.0;
        for j in (i + 1)..n {
            if seq[i] == seq[j] {
                eq[i * n + j] = 1.0;
                eq[j * n + i] = 1.0;
            }
        }
    }
    eq
}

/// Canonicalise une séquence quelconque en classes d'équivalence 0..K-1 par ordre d'apparition.
/// Retourne (classes_canoniques, nombre_de_classes_distinctes).
pub fn canonicalize_bytes(bytes: &[u8]) -> (Vec<usize>, usize) {
    let mut map = [usize::MAX; 256];
    let mut next_id = 0usize;
    let mut out = Vec::with_capacity(bytes.len());
    for &b in bytes {
        let idx = b as usize;
        if map[idx] == usize::MAX {
            map[idx] = next_id;
            next_id += 1;
        }
        out.push(map[idx]);
    }
    (out, next_id)
}

pub fn canonicalize_ids(ids: &[usize]) -> (Vec<usize>, usize) {
    let mut mapping: Vec<(usize, usize)> = Vec::new();
    let mut out = Vec::with_capacity(ids.len());
    for &v in ids {
        if let Some((_, c)) = mapping.iter().find(|&&(k, _)| k == v) {
            out.push(*c);
        } else {
            let c = mapping.len();
            mapping.push((v, c));
            out.push(c);
        }
    }
    (out, mapping.len())
}

/// Mesure exacte d'isomorphisme à permutation de valeurs près :
/// Retourne (score_bijection_optimale, fraction_paires_egales_exactes, bijection_stricte).
pub fn relational_isomorphism(target: &[usize], mold: &[usize]) -> (f32, f32, bool) {
    let n = target.len().min(mold.len());
    if n == 0 {
        return (1.0, 1.0, true);
    }
    let (t_canon, kt) = canonicalize_ids(&target[..n]);
    let (m_canon, km) = canonicalize_ids(&mold[..n]);

    // Vérification exacte de bijection sur les supports
    let mut t_to_m = vec![usize::MAX; kt];
    let mut m_to_t = vec![usize::MAX; km];
    let mut strict_bijection = kt == km;
    if strict_bijection {
        for i in 0..n {
            let tc = t_canon[i];
            let mc = m_canon[i];
            if t_to_m[tc] == usize::MAX && m_to_t[mc] == usize::MAX {
                t_to_m[tc] = mc;
                m_to_t[mc] = tc;
            } else if t_to_m[tc] != mc || m_to_t[mc] != tc {
                strict_bijection = false;
                break;
            }
        }
    }

    // Matrice de contingence (kt x km) et couplage biparti optimal (algorithme hongrois min-cost sur max-weight)
    let mut counts = vec![0i64; kt * km];
    for i in 0..n {
        counts[t_canon[i] * km + m_canon[i]] += 1;
    }
    let matched = max_bipartite_weight_matching(&counts, kt, km);
    let perm_score = (matched as f32) / (n as f32);

    // Exactitude des paires d'égalité
    let check_n = n.min(256);
    let mut same = 0usize;
    for i in 0..check_n {
        for j in 0..check_n {
            let te = t_canon[i] == t_canon[j];
            let me = m_canon[i] == m_canon[j];
            if te == me {
                same += 1;
            }
        }
    }
    let pair_acc = (same as f32) / ((check_n * check_n) as f32);
    (perm_score, pair_acc, strict_bijection)
}

/// Algorithme hongrois exact O(N^3) pour le couplage maximal sur matrice kt x km.
fn max_bipartite_weight_matching(weights: &[i64], rows: usize, cols: usize) -> i64 {
    let n = rows.max(cols);
    if n == 0 {
        return 0;
    }
    let mut max_w = 0i64;
    for &w in weights {
        if w > max_w {
            max_w = w;
        }
    }
    let mut cost = vec![max_w; n * n];
    for r in 0..rows {
        for c in 0..cols {
            cost[r * n + c] = max_w - weights[r * cols + c];
        }
    }
    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![i64::MAX / 4; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = i64::MAX / 4;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut total = 0i64;
    for j in 1..=n {
        let r = p[j] - 1;
        let c = j - 1;
        if r < rows && c < cols {
            total += weights[r * cols + c];
        }
    }
    total
}