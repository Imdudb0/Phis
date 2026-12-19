//! Lots 1-2 algebraic core and §27.2 exact Dec circuit:
//! canonical form nu(E), BitMatrix equality sheet R(E), analogies Ana(E,F),
//! monoid M(E), omega-power idempotent (P9.2), R17.5 first idempotent,
//! reflective operator r^j (D10.1), Stirling/Bell/Mobius (P28.1), verification gates.

/// Compact 1-bit-per-entry boolean matrix n x n (row-major packed in u64 words).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitMatrix {
    n: usize,
    words_per_row: usize,
    data: Vec<u64>,
}

impl BitMatrix {
    pub fn new(n: usize) -> Self {
        let words_per_row = if n == 0 { 0 } else { n.div_ceil(64) };
        Self {
            n,
            words_per_row,
            data: vec![0u64; n * words_per_row],
        }
    }

    pub fn from_bytes_equality(e: &[u8]) -> Self {
        let n = e.len();
        let mut m = Self::new(n);
        for i in 0..n {
            for j in i..n {
                if e[i] == e[j] {
                    m.set(i, j, true);
                    m.set(j, i, true);
                }
            }
        }
        m
    }

    pub fn size(&self) -> usize {
        self.n
    }

    pub fn words_per_row(&self) -> usize {
        self.words_per_row
    }

    pub fn get(&self, r: usize, c: usize) -> bool {
        debug_assert!(r < self.n && c < self.n);
        let word = self.data[r * self.words_per_row + (c >> 6)];
        ((word >> (c & 63)) & 1) != 0
    }

    pub fn set(&mut self, r: usize, c: usize, val: bool) {
        debug_assert!(r < self.n && c < self.n);
        let idx = r * self.words_per_row + (c >> 6);
        let bit = 1u64 << (c & 63);
        if val {
            self.data[idx] |= bit;
        } else {
            self.data[idx] &= !bit;
        }
    }

    /// Grow side capacity from self.n to new_n (append-only, preserving existing entries).
    pub fn grow_to(&mut self, new_n: usize) {
        if new_n <= self.n {
            return;
        }
        let new_wpr = new_n.div_ceil(64);
        if new_wpr == self.words_per_row {
            self.data.resize(new_n * new_wpr, 0);
            self.n = new_n;
            return;
        }
        let mut new_data = vec![0u64; new_n * new_wpr];
        for r in 0..self.n {
            let src = &self.data[r * self.words_per_row..(r + 1) * self.words_per_row];
            let dst = &mut new_data[r * new_wpr..r * new_wpr + self.words_per_row];
            dst.copy_from_slice(src);
        }
        self.n = new_n;
        self.words_per_row = new_wpr;
        self.data = new_data;
    }

    /// P12.3(a) append-only rank-1 update at index `a` given indices already equal to byte x.
    pub fn append_at_with_matches(&mut self, a: usize, matching_positions: &[usize]) {
        assert!(a < self.n, "BitMatrix capacity exceeded at index {a}");
        self.set(a, a, true);
        for &prev in matching_positions {
            if prev < a {
                self.set(a, prev, true);
                self.set(prev, a, true);
            }
        }
    }

    /// Returns row sums (R 1)_p as f32.
    pub fn row_sums_f32(&self, active_n: usize) -> Vec<f32> {
        let mut sums = vec![0.0f32; active_n];
        for r in 0..active_n {
            let mut cnt = 0u32;
            let full_words = active_n >> 6;
            let base = r * self.words_per_row;
            for w in 0..full_words {
                cnt += self.data[base + w].count_ones();
            }
            let rem = active_n & 63;
            if rem > 0 {
                let mask = (1u64 << rem) - 1;
                cnt += (self.data[base + full_words] & mask).count_ones();
            }
            sums[r] = cnt as f32;
        }
        sums
    }

    /// Extract leading principal submatrix of side `k` (P12.3(d)).
    pub fn submatrix_prefix(&self, k: usize) -> Self {
        assert!(k <= self.n);
        let mut out = Self::new(k);
        for r in 0..k {
            for c in 0..k {
                if self.get(r, c) {
                    out.set(r, c, true);
                }
            }
        }
        out
    }

    /// Exact dense f32 representation of leading `active_n x active_n` block.
    pub fn to_dense_f32(&self, active_n: usize) -> Vec<f32> {
        assert!(active_n <= self.n);
        let mut out = vec![0.0f32; active_n * active_n];
        for r in 0..active_n {
            for c in 0..active_n {
                if self.get(r, c) {
                    out[r * active_n + c] = 1.0;
                }
            }
        }
        out
    }

    /// Exact dense f64 representation of leading `active_n x active_n` block.
    pub fn to_dense_f64(&self, active_n: usize) -> Vec<f64> {
        assert!(active_n <= self.n);
        let mut out = vec![0.0f64; active_n * active_n];
        for r in 0..active_n {
            for c in 0..active_n {
                if self.get(r, c) {
                    out[r * active_n + c] = 1.0;
                }
            }
        }
        out
    }

    /// Exact distinct block count k(E) via §29.1 formula sum_p 1 / (R 1)_p.
    pub fn rank_k_formula(&self, active_n: usize) -> f64 {
        let mut acc = 0.0f64;
        for r in 0..active_n {
            let mut cnt = 0usize;
            for c in 0..active_n {
                if self.get(r, c) {
                    cnt += 1;
                }
            }
            if cnt > 0 {
                acc += 1.0 / (cnt as f64);
            }
        }
        acc
    }

    /// Exact integer block count k(E) by finding distinct equivalence classes.
    pub fn rank_k_exact(&self, active_n: usize) -> usize {
        let mut seen = vec![false; active_n];
        let mut k = 0usize;
        for r in 0..active_n {
            if !seen[r] {
                k += 1;
                for c in r..active_n {
                    if self.get(r, c) {
                        seen[c] = true;
                    }
                }
            }
        }
        k
    }

    pub fn byte_size(&self) -> usize {
        self.data.len() * std::mem::size_of::<u64>()
    }
}

/// D2.1: canonical restricted-growth form nu(E) in O(|E|).
pub fn canonical_nu(e: &[u8]) -> Vec<u8> {
    let mut rank = [u16::MAX; 256];
    let mut next_rank = 0u16;
    let mut out = Vec::with_capacity(e.len());
    for &x in e {
        let r = rank[x as usize];
        let assigned = if r == u16::MAX {
            let nr = next_rank;
            rank[x as usize] = nr;
            next_rank += 1;
            nr
        } else {
            r
        };
        out.push(assigned as u8);
    }
    out
}

/// L2.2(iv): check restricted-growth condition on canonical table over alphabet size b.
pub fn is_restricted_growth(n_arr: &[u8], b: usize) -> bool {
    if n_arr.is_empty() {
        return true;
    }
    if n_arr[0] != 0 || (n_arr[0] as usize) >= b {
        return false;
    }
    let mut max_so_far = 0usize;
    for &v in &n_arr[1..] {
        let vi = v as usize;
        if vi >= b || vi > max_so_far + 1 {
            return false;
        }
        if vi > max_so_far {
            max_so_far = vi;
        }
    }
    true
}

/// P3.5(iii): O(n) check for existence of pi in S_b with pi(a) = b.
pub fn equivalent_via_nu(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut map_a = [u16::MAX; 256];
    let mut map_b = [u16::MAX; 256];
    let mut next_a = 0u16;
    let mut next_b = 0u16;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        let ra = if map_a[xa as usize] == u16::MAX {
            let nr = next_a;
            map_a[xa as usize] = nr;
            next_a += 1;
            nr
        } else {
            map_a[xa as usize]
        };
        let rb = if map_b[xb as usize] == u16::MAX {
            let nr = next_b;
            map_b[xb as usize] = nr;
            next_b += 1;
            nr
        } else {
            map_b[xb as usize]
        };
        if ra != rb {
            return false;
        }
    }
    true
}

/// Distinct byte count k(E).
pub fn distinct_count_bytes(e: &[u8]) -> usize {
    let mut seen = [false; 256];
    let mut k = 0usize;
    for &x in e {
        if !seen[x as usize] {
            seen[x as usize] = true;
            k += 1;
        }
    }
    k
}

/// First occurrence index f_E(v) for each byte v (None if absent).
pub fn first_occurrence_map(e: &[u8]) -> [Option<usize>; 256] {
    let mut first = [None; 256];
    for (idx, &x) in e.iter().enumerate() {
        if first[x as usize].is_none() {
            first[x as usize] = Some(idx);
        }
    }
    first
}

/// D7.1: check phi in Ana(E, F), i.e., nu(F o phi) == nu(E).
pub fn is_analogy(phi: &[usize], e: &[u8], f: &[u8]) -> bool {
    if phi.len() != e.len() {
        return false;
    }
    let mut f_pull = Vec::with_capacity(phi.len());
    for &idx in phi {
        if idx >= f.len() {
            return false;
        }
        f_pull.push(f[idx]);
    }
    equivalent_via_nu(e, &f_pull)
}

/// D7.1 / P9.3(a): check psi in M(E).
pub fn is_in_monoid(psi: &[usize], e: &[u8]) -> bool {
    is_analogy(psi, e, e)
}

/// P17.3 exact observation gate: check U_psi R U_psi^T == R on BitMatrix R.
pub fn is_in_monoid_r(psi: &[usize], r: &BitMatrix, active_n: usize) -> bool {
    if psi.len() != active_n {
        return false;
    }
    for &p in psi {
        if p >= active_n {
            return false;
        }
    }
    for i in 0..active_n {
        let pi = psi[i];
        for j in (i + 1)..active_n {
            if r.get(pi, psi[j]) != r.get(i, j) {
                return false;
            }
        }
    }
    true
}

/// Check psi in M_=(E) (E o psi == E).
pub fn is_in_monoid_exact(psi: &[usize], e: &[u8]) -> bool {
    if psi.len() != e.len() {
        return false;
    }
    for (i, &pi) in psi.iter().enumerate() {
        if pi >= e.len() || e[pi] != e[i] {
            return false;
        }
    }
    true
}

/// P9.2: exact computation of psi^{n!} without integer overflow.
/// For every element i of the finite transformation psi: [n] -> [n],
/// find its eventual cycle entry and cycle length c; since n! >= n and c | n!,
/// psi^{n!}(i) equals the unique cycle point reachable at step k == 0 (mod c) with k >= tail.
pub fn omega_power(psi: &[usize]) -> Vec<usize> {
    let n = psi.len();
    let mut out = vec![0usize; n];
    let mut first_visit = vec![usize::MAX; n];
    for start in 0..n {
        for v in &mut first_visit {
            *v = usize::MAX;
        }
        let mut path = Vec::with_capacity(n + 1);
        let mut cur = start;
        let mut step = 0usize;
        let (tail, cycle_len) = loop {
            if first_visit[cur] != usize::MAX {
                let t = first_visit[cur];
                break (t, step - t);
            }
            first_visit[cur] = step;
            path.push(cur);
            cur = psi[cur];
            step += 1;
        };
        let rem = tail % cycle_len;
        let offset = if rem == 0 { 0 } else { cycle_len - rem };
        out[start] = path[tail + offset];
    }
    out
}

/// R17.5: parameter-free idempotent witness Psi^{first} = hardmax(R).
pub fn first_idempotent_r(r: &BitMatrix, active_n: usize) -> Vec<usize> {
    let mut psi = vec![0usize; active_n];
    for i in 0..active_n {
        let mut chosen = i;
        for j in 0..active_n {
            if r.get(i, j) {
                chosen = j;
                break;
            }
        }
        psi[i] = chosen;
    }
    psi
}

/// D10.1: reflective leaf operator r(R) of side n^2 (lexicographic pair order).
pub fn reflect_leaf(r: &BitMatrix, active_n: usize) -> BitMatrix {
    let side = active_n * active_n;
    let mut out = BitMatrix::new(side);
    for a in 0..side {
        let p = a / active_n;
        let q = a % active_n;
        let val_a = r.get(p, q);
        for b in a..side {
            let p2 = b / active_n;
            let q2 = b % active_n;
            if val_a == r.get(p2, q2) {
                out.set(a, b, true);
                out.set(b, a, true);
            }
        }
    }
    out
}

/// D10.1: lifted moule mu^{[1]} = mu x mu mapping [n]^2 -> [n_c]^2 (lexicographic order).
pub fn lift_mu(mu: &[usize], n_c: usize) -> Vec<usize> {
    let n = mu.len();
    let mut out = Vec::with_capacity(n * n);
    for &mp in mu {
        for &mq in mu {
            out.push(mp * n_c + mq);
        }
    }
    out
}

/// D3.4 / P17.3 exact verification gate: U_mu R_c U_mu^T == R_e.
pub fn verify_pullback(mu: &[usize], r_c: &BitMatrix, r_e: &BitMatrix, active_n: usize) -> bool {
    if mu.len() != active_n {
        return false;
    }
    let nc = r_c.size();
    for &m in mu {
        if m >= nc {
            return false;
        }
    }
    for i in 0..active_n {
        let mi = mu[i];
        for j in (i + 1)..active_n {
            if r_c.get(mi, mu[j]) != r_e.get(i, j) {
                return false;
            }
        }
    }
    true
}

/// §30.2 exact incremental verification of new row `t` (0-indexed) given rows `0..t` already verified.
pub fn verify_row_incremental(
    mu_all: &[usize],
    t: usize,
    r_c: &BitMatrix,
    s_e: &BitMatrix,
) -> bool {
    let mt = mu_all[t];
    if mt >= r_c.size() {
        return false;
    }
    for s in 0..t {
        if r_c.get(mt, mu_all[s]) != s_e.get(t, s) {
            return false;
        }
    }
    true
}

/// Image extraction in induced order (implements I_img and U_xi from §27.2(3)).
/// Returns `(q_h, pos_to_q_idx)` where `q_h` is sorted distinct indices reached by `psi`.
pub fn extract_image_ordered(psi: &[usize], active_n: usize) -> Vec<usize> {
    let mut hit = vec![false; active_n];
    for &p in psi {
        if p < active_n {
            hit[p] = true;
        }
    }
    let mut q_h = Vec::new();
    for (idx, &h) in hit.iter().enumerate() {
        if h {
            q_h.push(idx);
        }
    }
    q_h
}

/// Result of §27.2 exact algebraic Dec circuit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecOutput {
    pub ok: bool,
    pub k_lat: usize,
    pub lat_bytes: Vec<u8>,
}

/// Exact implementation of the parameter-free Dec circuit (§27.2):
/// allocates the smallest free symbols in Sigma \ val(E) (alphabet 0..b)
/// in order of first appearance of latent IDs `z_ids`.
pub fn dec_allocate_latents(o_bytes: &[u8], z_ids: &[usize], b: usize) -> DecOutput {
    let n_lat = z_ids.len();
    if n_lat == 0 {
        return DecOutput {
            ok: true,
            k_lat: 0,
            lat_bytes: Vec::new(),
        };
    }
    // 1. R_Z = O_Z O_Z^T, first_s, k_lat, c_s, U_first, r_s (1-indexed ranks).
    let mut first = vec![0usize; n_lat];
    let mut c_pref = vec![0usize; n_lat];
    let mut k_lat = 0usize;
    let mut u_first = vec![0usize; n_lat];
    for s in 0..n_lat {
        let mut prev_matches = 0usize;
        let mut earliest = s;
        for t in 0..s {
            if z_ids[s] == z_ids[t] {
                prev_matches += 1;
                if earliest == s {
                    earliest = t;
                }
            }
        }
        let is_first = if prev_matches == 0 { 1 } else { 0 };
        first[s] = is_first;
        k_lat += is_first;
        c_pref[s] = k_lat;
        u_first[s] = earliest;
    }
    let r_rank: Vec<usize> = (0..n_lat).map(|s| c_pref[u_first[s]]).collect();

    // 2. Presence f_v = ReLU(1 - (1^T O)_v) and prefix sum s_v = (L_tril f)_v.
    let mut counts = vec![0usize; b];
    for &x in o_bytes {
        let xi = x as usize;
        if xi < b {
            counts[xi] += 1;
        }
    }
    let mut f_v = vec![0i32; b];
    let mut s_v = vec![0i32; b];
    let mut acc = 0i32;
    for v in 0..b {
        let fv = if counts[v] == 0 { 1 } else { 0 };
        f_v[v] = fv;
        acc += fv;
        s_v[v] = acc;
    }
    let ok = (k_lat as i32) <= acc;
    if !ok {
        return DecOutput {
            ok: false,
            k_lat,
            lat_bytes: Vec::new(),
        };
    }

    // (O_lat)_{s, v} = ok * ReLU(f_v - |s_v - r_s|)
    let mut lat_bytes = vec![0u8; n_lat];
    for s in 0..n_lat {
        let rs = r_rank[s] as i32;
        for v in 0..b {
            let act = f_v[v] - (s_v[v] - rs).abs();
            if act > 0 {
                lat_bytes[s] = v as u8;
                break;
            }
        }
    }
    DecOutput {
        ok: true,
        k_lat,
        lat_bytes,
    }
}

/// D17.1 block-diagonal cause equality leaf R_c = diag(U_xi R U_xi^T, [1[Z_s == Z_s']]).
pub fn build_r_c(r_e: &BitMatrix, q_h: &[usize], z_ids: &[usize]) -> BitMatrix {
    let nr = q_h.len();
    let nl = z_ids.len();
    let nc = nr + nl;
    let mut rc = BitMatrix::new(nc);
    for i in 0..nr {
        for j in i..nr {
            if r_e.get(q_h[i], q_h[j]) {
                rc.set(i, j, true);
                rc.set(j, i, true);
            }
        }
    }
    for i in 0..nl {
        for j in i..nl {
            if z_ids[i] == z_ids[j] {
                rc.set(nr + i, nr + j, true);
                rc.set(nr + j, nr + i, true);
            }
        }
    }
    rc
}

/// T17.4(c) joint equality leaf R(E U c) with 3x3 block structure.
pub fn build_r_joint(r_e: &BitMatrix, active_n: usize, q_h: &[usize], z_ids: &[usize]) -> BitMatrix {
    let nr = q_h.len();
    let nl = z_ids.len();
    let total = active_n + nr + nl;
    let mut rj = BitMatrix::new(total);
    // (1,1): R_E
    for i in 0..active_n {
        for j in i..active_n {
            if r_e.get(i, j) {
                rj.set(i, j, true);
                rj.set(j, i, true);
            }
        }
    }
    // (1,2) & (2,1): R U_xi^T and U_xi R
    for i in 0..active_n {
        for j in 0..nr {
            if r_e.get(i, q_h[j]) {
                rj.set(i, active_n + j, true);
                rj.set(active_n + j, i, true);
            }
        }
    }
    // (2,2): U_xi R U_xi^T
    for i in 0..nr {
        for j in i..nr {
            if r_e.get(q_h[i], q_h[j]) {
                rj.set(active_n + i, active_n + j, true);
                rj.set(active_n + j, active_n + i, true);
            }
        }
    }
    // (3,3): [1[Z_s == Z_s']]
    for i in 0..nl {
        for j in i..nl {
            if z_ids[i] == z_ids[j] {
                let a = active_n + nr + i;
                let b = active_n + nr + j;
                rj.set(a, b, true);
                rj.set(b, a, true);
            }
        }
    }
    rj
}

/// Hardmax with tie-break by smallest index (D15.1).
pub fn hardmax_row_f32(row: &[f32]) -> usize {
    assert!(!row.is_empty());
    let mut best_i = 0usize;
    let mut best_v = row[0];
    for (i, &v) in row.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

pub fn hardmax_row_f64(row: &[f64]) -> usize {
    assert!(!row.is_empty());
    let mut best_i = 0usize;
    let mut best_v = row[0];
    for (i, &v) in row.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

pub fn softmax_row_f32(logits: &[f32], tau: f32, out: &mut [f32]) {
    assert_eq!(logits.len(), out.len());
    let inv_tau = 1.0f32 / tau;
    let mut m = f32::NEG_INFINITY;
    for &x in logits {
        let s = x * inv_tau;
        if s > m {
            m = s;
        }
    }
    let mut sum = 0.0f32;
    for (o, &x) in out.iter_mut().zip(logits.iter()) {
        let e = (x * inv_tau - m).exp();
        *o = e;
        sum += e;
    }
    let inv_sum = 1.0f32 / sum;
    for o in out.iter_mut() {
        *o *= inv_sum;
    }
}

pub fn softmax_row_f64(logits: &[f64], tau: f64, out: &mut [f64]) {
    assert_eq!(logits.len(), out.len());
    let inv_tau = 1.0f64 / tau;
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        let s = x * inv_tau;
        if s > m {
            m = s;
        }
    }
    let mut sum = 0.0f64;
    for (o, &x) in out.iter_mut().zip(logits.iter()) {
        let e = (x * inv_tau - m).exp();
        *o = e;
        sum += e;
    }
    let inv_sum = 1.0f64 / sum;
    for o in out.iter_mut() {
        *o *= inv_sum;
    }
}

/// Stirling numbers of the second kind S(n, k) for 0..=max_n.
pub fn stirling2_table(max_n: usize) -> Vec<Vec<u128>> {
    let mut s = vec![vec![0u128; max_n + 1]; max_n + 1];
    s[0][0] = 1;
    for i in 1..=max_n {
        for k in 1..=i {
            s[i][k] = (k as u128) * s[i - 1][k] + s[i - 1][k - 1];
        }
    }
    s
}

/// |N_n| = sum_{k=1}^{min(n, b)} S(n, k).
pub fn orbit_count_n(n: usize, b: usize) -> u128 {
    if n == 0 {
        return 1;
    }
    let s = stirling2_table(n);
    let upper = n.min(b);
    (1..=upper).map(|k| s[n][k]).sum()
}

pub fn mobius(mut n: usize) -> i64 {
    if n == 1 {
        return 1;
    }
    let mut prime_factors = 0i64;
    let mut d = 2usize;
    while d * d <= n {
        if n % d == 0 {
            n /= d;
            prime_factors += 1;
            if n % d == 0 {
                return 0;
            }
        }
        d += 1;
    }
    if n > 1 {
        prime_factors += 1;
    }
    if prime_factors % 2 == 1 { -1 } else { 1 }
}

/// P28.1: exact count of primitive canonical words P(n) and modulo deficit vs K(M_c) - M_c + 1.
pub fn p28_1_modulo_stats(m_c: usize, b: usize) -> (u128, u128, u128, i128) {
    let n_counts: Vec<u128> = (0..=m_c).map(|n| orbit_count_n(n, b)).collect();
    let k_mc: u128 = (1..=m_c).map(|n| n_counts[n]).sum();
    let nu = k_mc - (m_c as u128) + 1;
    let mut mod_cov: i128 = 0;
    for n in 1..=m_c {
        let mut p_n: i128 = 0;
        for d in 1..=n {
            if n % d == 0 {
                p_n += (mobius(n / d) as i128) * (n_counts[d] as i128);
            }
        }
        mod_cov += p_n;
    }
    let deficit = (nu as i128) - mod_cov;
    (k_mc, nu, mod_cov as u128, deficit)
}