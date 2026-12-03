// ============================================================================
// Phisharp — Banc de falsification J_v2 (Ancrage & Véracité 100% continus BPTT)
// Zéro dépendance externe, compilable directement : cargo run --release
// ============================================================================

const TAU: f64 = 0.50;         // Température de la TPM binaire
const B_OBS_COEFF: f64 = 0.35; // Coefficient homéostatique figé sur V_E
const B_OBS_BASE: f64 = 0.35;  // Seuil de repos minimal non-apprenable sur V_E
const KAPPA_PHI: f64 = 0.02;   // Demi-saturation de la porte g(phi_s~) = phi / (phi + kappa)
const BETA_VER: f64 = 0.65;    // Pénalité de véracité d'arêtes fausses
const LAMBDA_REL: f64 = 0.25;  // Poids du résidu relationnel global R_rel
const EPS_REF: f64 = 0.20;     // Atténuation des poids sous T_ref
const DELTA_DEP: f64 = 0.35;   // Déplacement du fond latent sous T_dep
const PROP_STEPS: usize = 4;   // Profondeur de propagation différentiable V_E -> V_H
const MAX_WIN: usize = 10;     // Taille maximale d'une fenêtre exacte
const EPS: f64 = 1e-12;

// ============================================================================
// Primitives mathématiques C^1 / différentiables
// ============================================================================

#[inline]
fn relu(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

/// Saturation C^1 sur [0, 1] : 0 en 0 (pente +2, pas de gradient nul), 1 exact dès x >= 1.
#[inline]
fn f_sat(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        x * (2.0 - x)
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn phi_gate(phi_s_norm: f64) -> f64 {
    if phi_s_norm <= 0.0 {
        0.0
    } else {
        phi_s_norm / (phi_s_norm + KAPPA_PHI)
    }
}

#[inline]
fn intrinsic_info(p: f64, q: f64) -> f64 {
    if p <= 1e-15 {
        return 0.0;
    }
    let ratio = p / q.max(1e-30);
    if ratio <= 1.0 { 0.0 } else { p * ratio.log2() }
}

#[inline]
fn partition_diff(p: f64, q: f64) -> f64 {
    if p <= 1e-15 {
        return 0.0;
    }
    p * (p / q.max(1e-30)).log2().abs()
}

#[inline]
fn bernoulli_kl(p: f64, q: f64) -> f64 {
    let mut kl = 0.0;
    if p > 1e-15 {
        kl += p * (p / q.max(1e-300)).log2();
    }
    let p0 = 1.0 - p;
    let q0 = 1.0 - q;
    if p0 > 1e-15 {
        kl += p0 * (p0 / q0.max(1e-300)).log2();
    }
    kl.max(0.0)
}

/// Disjonction douce polynomiale : 0 si tous 0, 1 exact si au moins un vaut 1.
#[inline]
fn soft_or(vals: &[f64]) -> f64 {
    let mut prod = 1.0;
    for &v in vals {
        prod *= (1.0 - v.clamp(0.0, 1.0)).max(0.0);
    }
    (1.0 - prod).clamp(0.0, 1.0)
}

// ============================================================================
// Structures : Épisode (B_E figé) et Graphe Causal Continu H = (S_obs, K, b)
// ============================================================================

#[derive(Clone, Debug)]
struct Episode {
    name: &'static str,
    bytes: Vec<u8>,
    /// Contextes locaux d'occurrence [start, end] inclusifs sur `bytes`.
    contexts: Vec<(usize, usize)>,
}

impl Episode {
    fn permute_bytes(&self, perm: &[u8; 256]) -> Self {
        Self {
            name: self.name,
            bytes: self.bytes.iter().map(|&b| perm[b as usize]).collect(),
            contexts: self.contexts.clone(),
        }
    }
}

/// Tenseur continu de spans S[i][j] in [0, 1] (triangulaire supérieur i <= j).
#[derive(Clone, Debug)]
struct SpanMatrix {
    l: usize,
    data: Vec<f64>,
}

impl SpanMatrix {
    fn zeros(l: usize) -> Self {
        Self {
            l,
            data: vec![0.0; l * l],
        }
    }

    #[inline]
    fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.l + j]
    }

    #[inline]
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.l + j] = v;
    }

    #[inline]
    fn add_at(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.l + j] += v;
    }

    fn l1_norm(&self) -> f64 {
        self.data.iter().sum()
    }

    fn diag_l1(&self) -> f64 {
        (0..self.l).map(|i| self.get(i, i)).sum()
    }

    /// Projection linéaire P_start[i] = sum_{j >= i} S[i, j].
    fn p_start(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            let mut s = 0.0;
            for j in i..self.l {
                s += self.get(i, j);
            }
            out[i] = s;
        }
        out
    }

    /// Projection linéaire P_end[j] = sum_{i <= j} S[i, j].
    fn p_end(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            for j in i..self.l {
                out[j] += self.get(i, j);
            }
        }
        out
    }

    /// Couverture continue P_cov[k] = sum_{i <= k <= j} S[i, j].
    fn p_cov(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            for j in i..self.l {
                let v = self.get(i, j);
                if v > 0.0 {
                    for k in i..=j {
                        out[k] += v;
                    }
                }
            }
        }
        out
    }

    /// Couverture continue des liens adjacents (p, p+1) : sum_{i <= p, j >= p+1} S[i, j].
    fn p_links(&self) -> Vec<f64> {
        if self.l <= 1 {
            return Vec::new();
        }
        let mut out = vec![0.0; self.l - 1];
        for i in 0..self.l {
            for j in (i + 1)..self.l {
                let v = self.get(i, j);
                if v > 0.0 {
                    for p in i..j {
                        out[p] += v;
                    }
                }
            }
        }
        out
    }

    /// Composition par adjacence stricte : (A * J_adj * B)[i, j] = sum_{k=i}^{j-1} A[i, k] * B[k+1, j].
    fn compose_adj(a: &SpanMatrix, b: &SpanMatrix) -> SpanMatrix {
        let l = a.l;
        let mut out = SpanMatrix::zeros(l);
        for i in 0..l {
            for k in i..l.saturating_sub(1) {
                let aik = a.get(i, k);
                if aik == 0.0 {
                    continue;
                }
                let kp1 = k + 1;
                for j in kp1..l {
                    let bkj = b.get(kp1, j);
                    if bkj != 0.0 {
                        out.add_at(i, j, aik * bkj);
                    }
                }
            }
        }
        out
    }

    /// Conjugaison (U * S * U)[i, j] = sum_{i <= a <= b <= j} S[a, b] (contenance).
    fn sub_span_sum(&self) -> SpanMatrix {
        let l = self.l;
        let mut out = SpanMatrix::zeros(l);
        for i in 0..l {
            for j in i..l {
                let mut s = 0.0;
                for a in i..=j {
                    for b in a..=j {
                        s += self.get(a, b);
                    }
                }
                out.set(i, j, s);
            }
        }
        out
    }

    /// Conjugaison (U^T * S * U^T)[i, j] = sum_{a <= i, b >= j} S[a, b] (inclusion).
    fn super_span_sum(&self) -> SpanMatrix {
        let l = self.l;
        let mut out = SpanMatrix::zeros(l);
        for i in 0..l {
            for j in i..l {
                let mut s = 0.0;
                for a in 0..=i {
                    for b in j..l {
                        s += self.get(a, b);
                    }
                }
                out.set(i, j, s);
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
struct Node {
    name: String,
    is_obs: bool,
    /// Ancrage continu initial (non nul pour V_E, nul pour V_H avant propagation).
    s_init: SpanMatrix,
}

#[derive(Clone, Debug)]
struct CausalGraph {
    nodes: Vec<Node>,
    /// Convention stricte : k[m][n] = poids dirigé n -> m (cause n -> effet m).
    k: Vec<Vec<f64>>,
    /// Biais par nœud. Invariant forcé : b[m] == 0.0 pour tout m in V_E.
    b: Vec<f64>,
}

impl CausalGraph {
    fn new(nodes: Vec<Node>) -> Self {
        let m = nodes.len();
        Self {
            nodes,
            k: vec![vec![0.0; m]; m],
            b: vec![0.0; m],
        }
    }

    fn edge(&mut self, cause: usize, effect: usize, w: f64) {
        self.k[effect][cause] = w;
    }

    fn bidir(&mut self, a: usize, b: usize, w_ab: f64, w_ba: f64) {
        self.edge(a, b, w_ab);
        self.edge(b, a, w_ba);
    }

    fn set_latent_bias(&mut self, idx: usize, bias: f64) {
        assert!(
            !self.nodes[idx].is_obs,
            "Invariant violé : biais non nul interdit sur V_E"
        );
        self.b[idx] = bias;
    }

    fn enforce_invariants(&self) {
        for (i, n) in self.nodes.iter().enumerate() {
            if n.is_obs {
                assert!(
                    self.b[i].abs() < 1e-12,
                    "b_E doit être 0 sur le nœud observable {}",
                    n.name
                );
            }
        }
    }
}

#[derive(Clone, Debug)]
struct EvalReport {
    veracity: f64,
    gen_excess: f64,
    phi_s_norm: f64,
    gate_phi: f64,
    phi_2_2: f64,
    phi_sharp: f64,
    worst_transform: &'static str,
    r_rel: f64,
    j_v2: f64,
    max_r_fork: f64,
}

#[derive(Clone, Copy, Debug)]
enum Transform {
    Id,
    Ref,
    Dep,
    Abs,
}

impl Transform {
    fn label(self) -> &'static str {
        match self {
            Transform::Id => "Id",
            Transform::Ref => "T_ref",
            Transform::Dep => "T_dep",
            Transform::Abs => "T_abs",
        }
    }
}

// ============================================================================
// Opérateurs algébriques purs sur (P_start, P_end, A_eq, A_adj)
// Strictement invariants à toute bijection sur les 256 octets
// ============================================================================

/// Calcule u^T A_eq v = (B_E^T u)^T (B_E^T v) en O(L), invariant à toute permutation d'octets.
fn a_eq_bilinear(bytes: &[u8], u: &[f64], v: &[f64]) -> f64 {
    let mut bu = [0.0f64; 256];
    let mut bv = [0.0f64; 256];
    for i in 0..bytes.len() {
        let b = bytes[i] as usize;
        bu[b] += u[i];
        bv[b] += v[i];
    }
    bu.iter().zip(bv.iter()).map(|(x, y)| x * y).sum()
}

/// Pureté continue d'un nœud ancré : (P_start^T A_eq P_start) / ||P_start||_1^2.
fn continuous_purity(bytes: &[u8], p_start: &[f64]) -> f64 {
    let norm: f64 = p_start.iter().sum();
    if norm < EPS {
        return 0.0;
    }
    (a_eq_bilinear(bytes, p_start, p_start) / (norm * norm + EPS)).clamp(0.0, 1.0)
}

/// Similarité contextuelle bilatérale continue utilisant UNIQUEMENT A_eq et A_adj (+ bords BOS/EOS).
fn continuous_context_sim(
    bytes: &[u8],
    start_a: &[f64],
    end_a: &[f64],
    start_b: &[f64],
    end_b: &[f64],
) -> f64 {
    let l = bytes.len();
    // Voisins gauches : l_v[i] = start[i + 1] (soit A_adj^T * P_start), plus scalaire BOS = start[0]
    let mut la = vec![0.0; l];
    let mut lb = vec![0.0; l];
    for i in 0..l.saturating_sub(1) {
        la[i] = start_a[i + 1];
        lb[i] = start_b[i + 1];
    }
    let bos_a = if l > 0 { start_a[0] } else { 0.0 };
    let bos_b = if l > 0 { start_b[0] } else { 0.0 };

    let dot_l = a_eq_bilinear(bytes, &la, &lb) + bos_a * bos_b;
    let na_l = (a_eq_bilinear(bytes, &la, &la) + bos_a * bos_a).sqrt();
    let nb_l = (a_eq_bilinear(bytes, &lb, &lb) + bos_b * bos_b).sqrt();
    let cos_l = if na_l < EPS || nb_l < EPS {
        0.0
    } else {
        (dot_l / (na_l * nb_l)).clamp(0.0, 1.0)
    };

    // Voisins droits : r_v[i] = end[i - 1] (soit A_adj * P_end), plus scalaire EOS = end[l - 1]
    let mut ra = vec![0.0; l];
    let mut rb = vec![0.0; l];
    for i in 1..l {
        ra[i] = end_a[i - 1];
        rb[i] = end_b[i - 1];
    }
    let eos_a = if l > 0 { end_a[l - 1] } else { 0.0 };
    let eos_b = if l > 0 { end_b[l - 1] } else { 0.0 };

    let dot_r = a_eq_bilinear(bytes, &ra, &rb) + eos_a * eos_b;
    let na_r = (a_eq_bilinear(bytes, &ra, &ra) + eos_a * eos_a).sqrt();
    let nb_r = (a_eq_bilinear(bytes, &rb, &rb) + eos_b * eos_b).sqrt();
    let cos_r = if na_r < EPS || nb_r < EPS {
        0.0
    } else {
        (dot_r / (na_r * nb_r)).clamp(0.0, 1.0)
    };

    cos_l * cos_r
}

/// Adjacence avant continue : (P_end_u^T A_adj^T P_start_v) / (||P_end_u||_1 + eps).
fn v_adj_fwd(end_u: &[f64], start_v: &[f64]) -> f64 {
    let norm_u: f64 = end_u.iter().sum();
    if norm_u < EPS {
        return 0.0;
    }
    let mut dot = 0.0;
    for i in 0..end_u.len().saturating_sub(1) {
        dot += end_u[i] * f_sat(start_v[i + 1]);
    }
    (dot / (norm_u + EPS)).clamp(0.0, 1.0)
}

/// Adjacence arrière continue : (P_start_u^T A_adj P_end_v) / (||P_start_u||_1 + eps).
fn v_adj_bwd(start_u: &[f64], end_v: &[f64]) -> f64 {
    let norm_u: f64 = start_u.iter().sum();
    if norm_u < EPS {
        return 0.0;
    }
    let mut dot = 0.0;
    for i in 1..start_u.len() {
        dot += start_u[i] * f_sat(end_v[i - 1]);
    }
    (dot / (norm_u + EPS)).clamp(0.0, 1.0)
}

/// Contenance continue : fraction des spans de `u` contenant au moins un span de `v`.
fn v_contains(s_u: &SpanMatrix, sub_v: &SpanMatrix) -> f64 {
    let norm_u = s_u.l1_norm();
    if norm_u < EPS {
        return 0.0;
    }
    let mut num = 0.0;
    for idx in 0..s_u.data.len() {
        let su = s_u.data[idx];
        if su > 0.0 {
            num += su * f_sat(sub_v.data[idx]);
        }
    }
    (num / (norm_u + EPS)).clamp(0.0, 1.0)
}

/// Inclusion continue : fraction des spans de `u` inclus dans au moins un span de `v`.
fn v_inside(s_u: &SpanMatrix, sup_v: &SpanMatrix) -> f64 {
    let norm_u = s_u.l1_norm();
    if norm_u < EPS {
        return 0.0;
    }
    let mut num = 0.0;
    for idx in 0..s_u.data.len() {
        let su = s_u.data[idx];
        if su > 0.0 {
            num += su * f_sat(sup_v.data[idx]);
        }
    }
    (num / (norm_u + EPS)).clamp(0.0, 1.0)
}

/// Jaccard doux sur les tenseurs de spans S_u et S_v.
fn v_exact(s_u: &SpanMatrix, s_v: &SpanMatrix) -> f64 {
    let mut inter = 0.0;
    let mut sum_u = 0.0;
    let mut sum_v = 0.0;
    for idx in 0..s_u.data.len() {
        let a = s_u.data[idx];
        let b = s_v.data[idx];
        inter += a * b;
        sum_u += a;
        sum_v += b;
    }
    let union = (sum_u + sum_v - inter).max(0.0);
    if union < EPS {
        0.0
    } else {
        (inter / (union + EPS)).clamp(0.0, 1.0)
    }
}

/// Recouvrement continu sur les vecteurs P_cov.
fn v_overlap(cov_u: &[f64], cov_v: &[f64]) -> f64 {
    let norm_u: f64 = cov_u.iter().sum();
    if norm_u < EPS {
        return 0.0;
    }
    let dot: f64 = cov_u
        .iter()
        .zip(cov_v.iter())
        .map(|(&a, &b)| a * f_sat(b))
        .sum();
    (dot / (norm_u + EPS)).clamp(0.0, 1.0)
}

/// Égalité de surface d'octets (pour nœuds 1-octet, via A_eq).
fn v_byte_eq(bytes: &[u8], s_u: &SpanMatrix, start_u: &[f64], s_v: &SpanMatrix, start_v: &[f64]) -> f64 {
    let nu = s_u.l1_norm();
    let nv = s_v.l1_norm();
    if nu < EPS || nv < EPS {
        return 0.0;
    }
    let diag_u = (s_u.diag_l1() / (nu + EPS)).clamp(0.0, 1.0);
    let diag_v = (s_v.diag_l1() / (nv + EPS)).clamp(0.0, 1.0);
    let eq = (a_eq_bilinear(bytes, start_u, start_v) / (nu * nv + EPS)).clamp(0.0, 1.0);
    eq * diag_u * diag_v
}

// ============================================================================
// Couche d'ancrage et de véracité 100% continue et différentiable (BPTT-ready)
// ============================================================================

#[derive(Clone, Debug)]
struct ContinuousGrounding {
    spans: Vec<SpanMatrix>,
    p_start: Vec<Vec<f64>>,
    p_end: Vec<Vec<f64>>,
    p_cov: Vec<Vec<f64>>,
    /// Profil continu de constituants pi[m][c] (pour anti-clonage différentiable).
    pi_profile: Vec<Vec<f64>>,
    /// Facteur de récurrence continu rho[m] in [0, 1] (= 1 sur V_E, f_sat(n^2/4) sur V_H).
    rho: Vec<f64>,
    /// Véracité continue signée pour arêtes excitatrices (K > 0) et inhibitrices (K < 0).
    tau_pos: Vec<Vec<f64>>,
    tau_neg: Vec<Vec<f64>>,
    /// Erreur de véracité continue par arête : w_+ (1 - tau_pos) + w_- (1 - tau_neg).
    edge_err: Vec<Vec<f64>>,
}

fn cosine_vec(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na < EPS || nb < EPS {
        0.0
    } else {
        (dot / (na * nb + EPS)).clamp(0.0, 1.0)
    }
}

fn compute_continuous_grounding(graph: &CausalGraph, ep: &Episode) -> ContinuousGrounding {
    let m = graph.nodes.len();
    let l = ep.bytes.len();

    // 1) Initialisation : V_E porte son ancrage continu s_init, V_H démarre à 0
    let mut spans: Vec<SpanMatrix> = graph
        .nodes
        .iter()
        .map(|n| if n.is_obs { n.s_init.clone() } else { SpanMatrix::zeros(l) })
        .collect();
    let mut pi_profile: Vec<Vec<f64>> = vec![vec![0.0; m]; m];
    for i in 0..m {
        if graph.nodes[i].is_obs {
            pi_profile[i][i] = 1.0;
        }
    }

    // Affinité positive symétrisée continue alpha[h][c] in [0, 1] (0 exact si K <= 0)
    let mut alpha = vec![vec![0.0; m]; m];
    for h in 0..m {
        for c in 0..m {
            if h != c {
                alpha[h][c] = f_sat(0.5 * (relu(graph.k[h][c]) + relu(graph.k[c][h])));
            }
        }
    }

    // 2) Propagation différentiable V_E -> V_H en PROP_STEPS passes synchrones
    for _step in 0..PROP_STEPS {
        let prev_spans = spans.clone();
        let prev_pi = pi_profile.clone();

        let prev_g: Vec<f64> = prev_spans.iter().map(|s| f_sat(s.l1_norm())).collect();
        let prev_start: Vec<Vec<f64>> = prev_spans.iter().map(|s| s.p_start()).collect();
        let prev_end: Vec<Vec<f64>> = prev_spans.iter().map(|s| s.p_end()).collect();

        for h in 0..m {
            if graph.nodes[h].is_obs {
                continue;
            }
            let open_gate = 1.0 - prev_g[h];
            if open_gate < 1e-12 {
                continue;
            }

            // Poids effectifs des voisins déjà ancrés : w_c = alpha[h][c] * g_c
            let wc: Vec<f64> = (0..m).map(|c| alpha[h][c] * prev_g[c]).collect();
            let d_h: f64 = wc.iter().sum();

            // Porte lisse : toute composition exige au moins ~2 constituants ancrés (0 si d_h <= 1.5)
            let arity_gate = f_sat(relu(d_h - 1.5) / 0.5);
            if arity_gate < 1e-12 {
                continue;
            }

            // Somme pondérée A_h = sum_c w_c * S_c
            let mut a_h = SpanMatrix::zeros(l);
            for c in 0..m {
                if wc[c] > 0.0 {
                    for idx in 0..a_h.data.len() {
                        a_h.data[idx] += wc[c] * prev_spans[c].data[idx];
                    }
                }
            }

            // --- Opérateur A : Chaînes adjacentes continues C^(k) pour k = 2..=6 ---
            let mut c_k = SpanMatrix::compose_adj(&a_h, &a_h);
            // Retire les auto-compositions S_c * J_adj * S_c au rang k = 2
            for c in 0..m {
                if wc[c] > 0.0 {
                    let self_c2 = SpanMatrix::compose_adj(&prev_spans[c], &prev_spans[c]);
                    let w2 = wc[c] * wc[c];
                    for idx in 0..c_k.data.len() {
                        c_k.data[idx] = relu(c_k.data[idx] - w2 * self_c2.data[idx]);
                    }
                }
            }
            let mut s_chain = SpanMatrix::zeros(l);
            for k_len in 2..=6usize {
                let w_len = (-12.0 * (d_h - k_len as f64).powi(2)).exp();
                if w_len > 1e-9 {
                    for idx in 0..s_chain.data.len() {
                        s_chain.data[idx] += w_len * c_k.data[idx];
                    }
                }
                if k_len < 6 {
                    c_k = SpanMatrix::compose_adj(&c_k, &a_h);
                }
            }

            // --- Opérateur B : Non-injectivité / intersection de dérivations distinctes ---
            let mut s_eq = SpanMatrix::zeros(l);
            let w_eq_arity = (-12.0 * (d_h - 2.0).powi(2)).exp();
            if w_eq_arity > 1e-9 {
                for c1 in 0..m {
                    if wc[c1] == 0.0 {
                        continue;
                    }
                    for c2 in (c1 + 1)..m {
                        if wc[c2] == 0.0 {
                            continue;
                        }
                        let distinct = 1.0 - cosine_vec(&prev_pi[c1], &prev_pi[c2]);
                        let coef = w_eq_arity * wc[c1] * wc[c2] * distinct;
                        if coef > 1e-12 {
                            for idx in 0..s_eq.data.len() {
                                s_eq.data[idx] +=
                                    coef * prev_spans[c1].data[idx] * prev_spans[c2].data[idx];
                            }
                        }
                    }
                }
            }

            // --- Opérateur C : Classe d'équivalence contextuelle bilatérale (A_eq + A_adj) ---
            let mut s_ctx = SpanMatrix::zeros(l);
            let mut pair_w_sum = 0.0;
            let mut ctx_w_sum = 0.0;
            for c1 in 0..m {
                if wc[c1] == 0.0 {
                    continue;
                }
                for c2 in (c1 + 1)..m {
                    if wc[c2] == 0.0 {
                        continue;
                    }
                    let pw = wc[c1] * wc[c2];
                    let csim = continuous_context_sim(
                        &ep.bytes,
                        &prev_start[c1],
                        &prev_end[c1],
                        &prev_start[c2],
                        &prev_end[c2],
                    );
                    let distinct = 1.0 - cosine_vec(&prev_pi[c1], &prev_pi[c2]);
                    pair_w_sum += pw;
                    ctx_w_sum += pw * csim * distinct;
                }
            }
            let mean_ctx = if pair_w_sum > EPS {
                ctx_w_sum / (pair_w_sum + EPS)
            } else {
                0.0
            };
            let ctx_gate = f_sat(relu(mean_ctx - 0.75) / 0.20);
            if ctx_gate > 1e-12 {
                for idx in 0..s_ctx.data.len() {
                    s_ctx.data[idx] = ctx_gate * a_h.data[idx];
                }
            }

            // Combinaison lisse des trois opérateurs et mise à jour gatée
            let mut s_cand = SpanMatrix::zeros(l);
            for idx in 0..s_cand.data.len() {
                let raw = arity_gate * (s_chain.data[idx] + s_eq.data[idx] + s_ctx.data[idx]);
                s_cand.data[idx] = f_sat(raw);
            }
            let cand_mass = f_sat(s_cand.l1_norm());
            if cand_mass > 1e-12 {
                for idx in 0..spans[h].data.len() {
                    spans[h].data[idx] = f_sat(spans[h].data[idx] + open_gate * s_cand.data[idx]);
                }
                for c in 0..m {
                    pi_profile[h][c] += open_gate * cand_mass * wc[c];
                }
            }
        }
    }

    // 3) Projections linéaires et tenseurs de contenance/inclusion précalculés
    let p_start: Vec<Vec<f64>> = spans.iter().map(|s| s.p_start()).collect();
    let p_end: Vec<Vec<f64>> = spans.iter().map(|s| s.p_end()).collect();
    let p_cov: Vec<Vec<f64>> = spans.iter().map(|s| s.p_cov()).collect();
    let sub_sums: Vec<SpanMatrix> = spans.iter().map(|s| s.sub_span_sum()).collect();
    let sup_sums: Vec<SpanMatrix> = spans.iter().map(|s| s.super_span_sum()).collect();

    let g_node: Vec<f64> = spans.iter().map(|s| f_sat(s.l1_norm())).collect();
    let rho: Vec<f64> = (0..m)
        .map(|i| {
            if graph.nodes[i].is_obs {
                1.0
            } else {
                let cnt = spans[i].l1_norm();
                f_sat(cnt * cnt / 4.0) // 0 en 0, 0.4375 en 1, 1.000 exact dès >= 2
            }
        })
        .collect();

    // 4) Matrice de véracité continue signée tau_pos / tau_neg et erreur d'arête lisse
    let mut tau_pos = vec![vec![1.0; m]; m];
    let mut tau_neg = vec![vec![1.0; m]; m];
    let mut edge_err = vec![vec![0.0; m]; m];

    for eff in 0..m {
        for cause in 0..m {
            let w = graph.k[eff][cause];
            let w_pos = relu(w);
            let w_neg = relu(-w);

            if cause == eff {
                let v_self = v_adj_fwd(&p_end[cause], &p_start[eff]);
                tau_pos[eff][cause] = v_self * rho[cause] * g_node[cause];
                tau_neg[eff][cause] = (1.0 - v_self) * g_node[cause];
            } else {
                let gn_ge = g_node[cause] * g_node[eff];
                let af = v_adj_fwd(&p_end[cause], &p_start[eff]);
                let ab = v_adj_bwd(&p_start[cause], &p_end[eff]);
                let ov = v_overlap(&p_cov[cause], &p_cov[eff]);

                // Véracité d'inhibition (exclusion mutuelle continue)
                let conflict = soft_or(&[ov, af, ab]);
                tau_neg[eff][cause] = gn_ge * (1.0 - conflict);

                // Véracité d'excitation (relations vraies + récurrence + anti-clonage)
                let obs_c = graph.nodes[cause].is_obs;
                let obs_e = graph.nodes[eff].is_obs;

                let rel_pos = if obs_c && obs_e {
                    let cont = v_contains(&spans[cause], &sub_sums[eff]);
                    let ins = v_inside(&spans[cause], &sup_sums[eff]);
                    let beq = v_byte_eq(
                        &ep.bytes,
                        &spans[cause],
                        &p_start[cause],
                        &spans[eff],
                        &p_start[eff],
                    );
                    soft_or(&[af, ab, cont, ins, beq])
                } else {
                    let cont_ce = v_contains(&spans[cause], &sub_sums[eff]);
                    let cont_ec = v_contains(&spans[eff], &sub_sums[cause]);
                    let ins_ce = v_inside(&spans[cause], &sup_sums[eff]);
                    let ins_ec = v_inside(&spans[eff], &sup_sums[cause]);
                    let eq_sp = v_exact(&spans[cause], &spans[eff]);

                    // Anti-clonage continu : ne bloque que deux latents de même profil ET même span
                    let is_clone = if !obs_c && !obs_e {
                        cosine_vec(&pi_profile[cause], &pi_profile[eff]) * eq_sp
                    } else {
                        0.0
                    };
                    (1.0 - is_clone)
                        * rho[cause]
                        * rho[eff]
                        * soft_or(&[af, ab, cont_ce, cont_ec, ins_ce, ins_ec, eq_sp])
                };

                tau_pos[eff][cause] = (gn_ge * rel_pos).clamp(0.0, 1.0);
            }

            edge_err[eff][cause] =
                w_pos * (1.0 - tau_pos[eff][cause]) + w_neg * (1.0 - tau_neg[eff][cause]);
        }
    }

    ContinuousGrounding {
        spans,
        p_start,
        p_end,
        p_cov,
        pi_profile,
        rho,
        tau_pos,
        tau_neg,
        edge_err,
    }
}

/// Résidu relationnel global 100% continu R_rel(H, E) sur toutes les liaisons adjacentes (p, p+1).
fn continuous_relational_residual(
    graph: &CausalGraph,
    gr: &ContinuousGrounding,
    ep: &Episode,
) -> f64 {
    let l = ep.bytes.len();
    if l <= 1 {
        return 0.0;
    }
    let m = graph.nodes.len();
    let mut link_support = vec![0.0; l - 1];

    // 1) Support par arêtes vérifiées dans K_EE
    for eff in 0..m {
        if !graph.nodes[eff].is_obs {
            continue;
        }
        for cause in 0..m {
            if !graph.nodes[cause].is_obs || cause == eff {
                continue;
            }
            let w_eff = f_sat(relu(graph.k[eff][cause])) * gr.tau_pos[eff][cause];
            if w_eff > 0.0 {
                for p in 0..(l - 1) {
                    link_support[p] += w_eff * gr.p_end[cause][p] * gr.p_start[eff][p + 1];
                }
            }
        }
    }

    // 2) Support par nœuds latents composites récurrents et vérifiés
    for h in 0..m {
        if graph.nodes[h].is_obs || gr.rho[h] < EPS {
            continue;
        }
        let mut w_sum = 0.0;
        let mut w_tau_sum = 0.0;
        for c in 0..m {
            if c == h {
                continue;
            }
            let whc = relu(graph.k[h][c]);
            let wch = relu(graph.k[c][h]);
            w_sum += whc + wch;
            w_tau_sum += whc * gr.tau_pos[h][c] + wch * gr.tau_pos[c][h];
        }
        let avg_tau = if w_sum > EPS { w_tau_sum / (w_sum + EPS) } else { 0.0 };
        let lat_ver = gr.rho[h] * avg_tau * f_sat(w_sum / 2.0);
        if lat_ver > 0.0 {
            let plinks = gr.spans[h].p_links();
            for p in 0..(l - 1) {
                link_support[p] += lat_ver * plinks[p];
            }
        }
    }
    
    // Saturation lisse C^inf sans plateau mort : 0 exact en 0 (H_pavage = 1.000),
    // asymptote 1 sans sur-récompenser la redondance, dérivée > 0 partout.
    let covered: f64 = link_support
        .iter()
        .map(|&s| 1.0 - (-2.0 * s).exp())
        .sum();
    (1.0 - covered / ((l - 1) as f64)).clamp(0.0, 1.0)
}

// ============================================================================
// Noyau IIT exact sur fenêtre S (N <= 10) et contexte local continu
// ============================================================================

struct Window {
    nodes: Vec<usize>,
    is_obs: Vec<bool>,
    k_s: Vec<Vec<f64>>,
    b_s: Vec<f64>,
    err_s: Vec<Vec<f64>>,
    ext_ver_err: f64,
    /// Présence continue dans le contexte local in [0, 1].
    in_ctx_soft: Vec<f64>,
    /// Justification continue in [0, 1] (pureté * support d'arêtes vérifiées).
    obs_just_soft: Vec<f64>,
    obs_target: Vec<bool>,
}

struct Tpm {
    n: usize,
    p_on: Vec<Vec<f64>>,
    pe_unc_node: Vec<f64>,
}

impl Tpm {
    fn build(k_s: &[Vec<f64>], b_s: &[f64]) -> Self {
        let n = b_s.len();
        assert!(n <= MAX_WIN);
        let num_states = 1usize << n;
        let mut p_on = vec![vec![0.0; n]; num_states];
        let mut pe_unc_node = vec![0.0; n];

        for s in 0..num_states {
            for i in 0..n {
                let mut logit = b_s[i];
                for j in 0..n {
                    if ((s >> j) & 1) == 1 {
                        logit += k_s[i][j];
                    }
                }
                let p = sigmoid(logit / TAU);
                p_on[s][i] = p;
                pe_unc_node[i] += p;
            }
        }
        let inv = 1.0 / (num_states as f64);
        for v in &mut pe_unc_node {
            *v *= inv;
        }
        Self { n, p_on, pe_unc_node }
    }

    #[inline]
    fn node_prob(&self, s: usize, i: usize, target_bit: usize) -> f64 {
        let p = self.p_on[s][i];
        if target_bit == 1 { p } else { 1.0 - p }
    }

    #[inline]
    fn state_prob(&self, s: usize, s_next: usize) -> f64 {
        let mut prod = 1.0;
        for i in 0..self.n {
            prod *= self.node_prob(s, i, (s_next >> i) & 1);
        }
        prod
    }
}

fn infer_latent_state(win: &Window, tpm: &Tpm) -> (usize, f64) {
    let obs_indices: Vec<usize> = (0..tpm.n).filter(|&i| win.is_obs[i]).collect();
    let lat_indices: Vec<usize> = (0..tpm.n).filter(|&i| !win.is_obs[i]).collect();
    assert!(!obs_indices.is_empty(), "Interdit : fenêtre avec S_E vide");

    let mut base_obs_state = 0usize;
    let mut ctx_mass = 0.0;
    for &i in &obs_indices {
        ctx_mass += win.in_ctx_soft[i];
        if win.obs_target[i] {
            base_obs_state |= 1 << i;
        }
    }

    let mut best_state = base_obs_state;
    let mut best_self_prob = -1.0f64;
    let num_lat = 1usize << lat_indices.len();
    for h_bits in 0..num_lat {
        let mut s = base_obs_state;
        for (bp, &node_i) in lat_indices.iter().enumerate() {
            if ((h_bits >> bp) & 1) == 1 {
                s |= 1 << node_i;
            }
        }
        let sp = tpm.state_prob(s, s);
        if sp > best_self_prob {
            best_self_prob = sp;
            best_state = s;
        }
    }

    if ctx_mass < 1e-9 {
        return (best_state, 0.0);
    }

    // Fidélité générative continue par rapport à in_ctx_soft et obs_just_soft
    let mut prod = 1.0;
    for &i in &obs_indices {
        let c = win.in_ctx_soft[i];
        let j = win.obs_just_soft[i];
        let p_i = c * (j * tpm.node_prob(best_state, i, 1))
            + (1.0 - c) * tpm.node_prob(best_state, i, 0);
        prod *= p_i;
    }
    let geo = prod.powf(1.0 / (obs_indices.len() as f64));
    let g_excess = ((geo - 0.5).max(0.0) * 2.0).clamp(0.0, 1.0);
    (best_state, g_excess)
}

fn exact_phi_s_norm(tpm: &Tpm, s_star: usize) -> (f64, usize) {
    let n = tpm.n;
    if n < 2 {
        return (0.0, 0);
    }
    let num_states = 1usize << n;
    let full_mask = num_states - 1;

    let mut col_star = vec![0.0; num_states];
    let mut col_sum = 0.0;
    for s_past in 0..num_states {
        let p = tpm.state_prob(s_past, s_star);
        col_star[s_past] = p;
        col_sum += p;
    }
    let pc_star: Vec<f64> = col_star.iter().map(|&p| p / col_sum.max(1e-300)).collect();

    let mut p_hit_star = vec![vec![0.0; n]; num_states];
    for s in 0..num_states {
        for i in 0..n {
            p_hit_star[s][i] = tpm.node_prob(s, i, (s_star >> i) & 1);
        }
    }

    let marg_table = |src_mask: usize, i: usize| -> Vec<f64> {
        let keep_mask = full_mask ^ src_mask;
        let mut sums = vec![0.0; num_states];
        let mut counts = vec![0u32; num_states];
        for s in 0..num_states {
            let key = s & keep_mask;
            sums[key] += p_hit_star[s][i];
            counts[key] += 1;
        }
        let mut out = vec![0.0; num_states];
        for s in 0..num_states {
            let key = s & keep_mask;
            out[s] = sums[key] / (counts[key] as f64);
        }
        out
    };

    let marg_on_star = |src_mask: usize, i: usize| -> f64 {
        let keep_mask = full_mask ^ src_mask;
        let fixed_bits = s_star & keep_mask;
        let mut sum = 0.0;
        let mut cnt = 0u32;
        for s in 0..num_states {
            if (s & keep_mask) == fixed_bits {
                sum += tpm.p_on[s][i];
                cnt += 1;
            }
        }
        sum / (cnt as f64)
    };

    let mut min_phi_norm = f64::INFINITY;
    let mut cut_count = 0usize;

    for mask_a in (1..full_mask).step_by(2) {
        let mask_b = full_mask ^ mask_a;
        let size_a = mask_a.count_ones() as usize;
        let size_b = mask_b.count_ones() as usize;
        let cap_uni = size_a.min(size_b) as f64;
        let cap_bi = 2.0 * cap_uni;

        let mut marg_on_b = vec![0.0; n];
        let mut marg_on_a = vec![0.0; n];
        let mut marg_st_b: Vec<Option<Vec<f64>>> = vec![None; n];
        let mut marg_st_a: Vec<Option<Vec<f64>>> = vec![None; n];

        for i in 0..n {
            if ((mask_b >> i) & 1) == 1 {
                marg_on_b[i] = marg_on_star(mask_a, i);
                marg_st_b[i] = Some(marg_table(mask_a, i));
            } else {
                marg_on_a[i] = marg_on_star(mask_b, i);
                marg_st_a[i] = Some(marg_table(mask_b, i));
            }
        }

        for cut_type in 0..3 {
            cut_count += 1;
            let cap = if cut_type == 2 { cap_bi } else { cap_uni };

            let mut phi_e = 0.0;
            for i in 0..n {
                let in_b = ((mask_b >> i) & 1) == 1;
                let use_marg = (cut_type == 0 && in_b)
                    || (cut_type == 1 && !in_b)
                    || (cut_type == 2);
                if use_marg {
                    let q = if in_b { marg_on_b[i] } else { marg_on_a[i] };
                    phi_e += bernoulli_kl(tpm.p_on[s_star][i], q);
                }
            }

            let mut denom = 0.0;
            let mut cross = 0.0;
            for s_past in 0..num_states {
                let mut prod = 1.0;
                for i in 0..n {
                    let in_b = ((mask_b >> i) & 1) == 1;
                    let use_marg = (cut_type == 0 && in_b)
                        || (cut_type == 1 && !in_b)
                        || (cut_type == 2);
                    let p = if use_marg {
                        if in_b {
                            marg_st_b[i].as_ref().unwrap()[s_past]
                        } else {
                            marg_st_a[i].as_ref().unwrap()[s_past]
                        }
                    } else {
                        p_hit_star[s_past][i]
                    };
                    prod *= p;
                }
                denom += prod;
                let pc = pc_star[s_past];
                if pc > 1e-15 {
                    cross += pc * (pc / prod.max(1e-300)).log2();
                }
            }
            let phi_c = (cross + denom.max(1e-300).log2()).max(0.0);
            let phi_norm = phi_e.min(phi_c) / cap;
            if phi_norm < min_phi_norm {
                min_phi_norm = phi_norm;
            }
        }
    }

    assert_eq!(cut_count, 3 * ((1usize << (n - 1)) - 1));
    (min_phi_norm, cut_count)
}

fn exact_phi_2_2(tpm: &Tpm, s_star: usize) -> (f64, usize) {
    let n = tpm.n;
    let num_states = 1usize << n;

    let mut subsets: Vec<Vec<usize>> = Vec::with_capacity(n + n * (n - 1) / 2);
    for i in 0..n {
        subsets.push(vec![i]);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            subsets.push(vec![i, j]);
        }
    }
    let k_sub = subsets.len();

    let mut pe_node_given_m = vec![vec![0.0; n]; k_sub];
    for (mi, mech) in subsets.iter().enumerate() {
        let mut mask = 0usize;
        let mut target = 0usize;
        for &u in mech {
            mask |= 1 << u;
            if ((s_star >> u) & 1) == 1 {
                target |= 1 << u;
            }
        }
        let mut cnt = 0usize;
        for s in 0..num_states {
            if (s & mask) == target {
                cnt += 1;
                for j in 0..n {
                    pe_node_given_m[mi][j] += tpm.p_on[s][j];
                }
            }
        }
        let inv = 1.0 / (cnt as f64);
        for j in 0..n {
            pe_node_given_m[mi][j] *= inv;
        }
    }

    let mut pm_given_z: Vec<Vec<Vec<f64>>> = Vec::with_capacity(k_sub);
    for z in &subsets {
        let z_states = 1usize << z.len();
        let mut table = vec![vec![0.0; n]; z_states];
        let mut mask = 0usize;
        for &u in z {
            mask |= 1 << u;
        }
        for zv in 0..z_states {
            let mut target = 0usize;
            for (bp, &u) in z.iter().enumerate() {
                if ((zv >> bp) & 1) == 1 {
                    target |= 1 << u;
                }
            }
            let mut cnt = 0usize;
            for s in 0..num_states {
                if (s & mask) == target {
                    cnt += 1;
                    for i in 0..n {
                        table[zv][i] += tpm.node_prob(s, i, (s_star >> i) & 1);
                    }
                }
            }
            let inv = 1.0 / (cnt as f64);
            for i in 0..n {
                table[zv][i] *= inv;
            }
        }
        pm_given_z.push(table);
    }

    let pe_dist = |mi_opt: Option<usize>, z: &[usize]| -> Vec<f64> {
        let z_states = 1usize << z.len();
        let mut dist = vec![1.0; z_states];
        for zv in 0..z_states {
            let mut prod = 1.0;
            for (bp, &j) in z.iter().enumerate() {
                let p1 = match mi_opt {
                    Some(mi) => pe_node_given_m[mi][j],
                    None => tpm.pe_unc_node[j],
                };
                prod *= if ((zv >> bp) & 1) == 1 { p1 } else { 1.0 - p1 };
            }
            dist[zv] = prod;
        }
        dist
    };

    let pc_dist = |mech: &[usize], zi: usize| -> Vec<f64> {
        let z_states = pm_given_z[zi].len();
        if mech.is_empty() {
            return vec![1.0 / (z_states as f64); z_states];
        }
        let mut unnorm = vec![1.0; z_states];
        let mut sum = 0.0;
        for zv in 0..z_states {
            let mut prod = 1.0;
            for &i in mech {
                prod *= pm_given_z[zi][zv][i];
            }
            unnorm[zv] = prod;
            sum += prod;
        }
        for v in &mut unnorm {
            *v /= sum.max(1e-30);
        }
        unnorm
    };

    let mut total_phi_2_2 = 0.0;
    for (mi, mech) in subsets.iter().enumerate() {
        let mut best_phi_e = 0.0f64;
        let mut best_phi_c = 0.0f64;

        for (zi, z) in subsets.iter().enumerate() {
            let z_states = 1usize << z.len();

            let pe = pe_dist(Some(mi), z);
            let pe_u = pe_dist(None, z);
            let mut ze_star = 0usize;
            let mut best_ii = -1.0;
            for zv in 0..z_states {
                let ii = intrinsic_info(pe[zv], pe_u[zv]);
                if ii > best_ii {
                    best_ii = ii;
                    ze_star = zv;
                }
            }
            let pe_star = pe[ze_star];
            let phi_e_mz = match (mech.len(), z.len()) {
                (1, 1) => partition_diff(pe_star, pe_u[ze_star]),
                (1, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let c1 = partition_diff(pe_star, pe_dist(None, &[z[0]])[b0] * pe_dist(None, &[z[1]])[b1]) / 2.0;
                    let c2 = partition_diff(pe_star, pe_dist(Some(mi), &[z[0]])[b0] * pe_dist(None, &[z[1]])[b1]);
                    let c3 = partition_diff(pe_star, pe_dist(None, &[z[0]])[b0] * pe_dist(Some(mi), &[z[1]])[b1]);
                    c1.min(c2).min(c3)
                }
                (2, 1) => {
                    let c1 = partition_diff(pe_star, pe_u[ze_star]);
                    let c2 = partition_diff(pe_star, pe_dist(Some(mech[0]), z)[ze_star]);
                    let c3 = partition_diff(pe_star, pe_dist(Some(mech[1]), z)[ze_star]);
                    c1.min(c2).min(c3)
                }
                (2, 2) => {
                    let b0 = ze_star & 1;
                    let b1 = (ze_star >> 1) & 1;
                    let (m0, m1, z0, z1) = (mech[0], mech[1], z[0], z[1]);
                    [
                        (pe_u[ze_star], 2.0),
                        (pe_dist(Some(m0), &[z0])[b0] * pe_dist(Some(m1), &[z1])[b1], 2.0),
                        (pe_dist(Some(m0), &[z1])[b1] * pe_dist(Some(m1), &[z0])[b0], 2.0),
                        (pe_dist(Some(m0), z)[ze_star], 2.0),
                        (pe_dist(Some(m1), z)[ze_star], 2.0),
                        (pe_dist(Some(mi), &[z0])[b0] * pe_dist(None, &[z1])[b1], 1.0),
                        (pe_dist(None, &[z0])[b0] * pe_dist(Some(mi), &[z1])[b1], 1.0),
                    ]
                    .iter()
                    .map(|&(q, cap)| partition_diff(pe_star, q) / cap)
                    .fold(f64::INFINITY, f64::min)
                }
                _ => unreachable!(),
            };
            best_phi_e = best_phi_e.max(phi_e_mz);

            let pc = pc_dist(mech, zi);
            let pc_u = 1.0 / (z_states as f64);
            let mut zc_star = 0usize;
            let mut best_ii_c = -1.0;
            for zv in 0..z_states {
                let ii = intrinsic_info(pc[zv], pc_u);
                if ii > best_ii_c {
                    best_ii_c = ii;
                    zc_star = zv;
                }
            }
            let pc_star = pc[zc_star];
            let phi_c_mz = match (mech.len(), z.len()) {
                (1, 1) => partition_diff(pc_star, pc_u),
                (1, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let c1 = partition_diff(pc_star, 0.25) / 2.0;
                    let c2 = partition_diff(pc_star, pc_dist(mech, z[0])[b0] * 0.5);
                    let c3 = partition_diff(pc_star, 0.5 * pc_dist(mech, z[1])[b1]);
                    c1.min(c2).min(c3)
                }
                (2, 1) => {
                    let c1 = partition_diff(pc_star, 0.5);
                    let c2 = partition_diff(pc_star, pc_dist(&[mech[0]], zi)[zc_star]);
                    let c3 = partition_diff(pc_star, pc_dist(&[mech[1]], zi)[zc_star]);
                    c1.min(c2).min(c3)
                }
                (2, 2) => {
                    let b0 = zc_star & 1;
                    let b1 = (zc_star >> 1) & 1;
                    let (m0, m1, z0, z1) = (&[mech[0]], &[mech[1]], z[0], z[1]);
                    [
                        (0.25, 2.0),
                        (pc_dist(m0, z0)[b0] * pc_dist(m1, z1)[b1], 2.0),
                        (pc_dist(m0, z1)[b1] * pc_dist(m1, z0)[b0], 2.0),
                        (pc_dist(m0, zi)[zc_star], 2.0),
                        (pc_dist(m1, zi)[zc_star], 2.0),
                        (pc_dist(mech, z0)[b0] * 0.5, 1.0),
                        (0.5 * pc_dist(mech, z1)[b1], 1.0),
                    ]
                    .iter()
                    .map(|&(q, cap)| partition_diff(pc_star, q) / cap)
                    .fold(f64::INFINITY, f64::min)
                }
                _ => unreachable!(),
            };
            best_phi_c = best_phi_c.max(phi_c_mz);
        }
        total_phi_2_2 += best_phi_c.min(best_phi_e);
    }

    (total_phi_2_2, k_sub)
}

fn max_fork_score(win: &Window, s_star: usize) -> f64 {
    let n = win.nodes.len();
    let mut max_fork = 0.0f64;
    for m in 0..n {
        if win.is_obs[m] {
            continue;
        }
        let active_pos_parents: Vec<usize> = (0..n)
            .filter(|&p| p != m && ((s_star >> p) & 1) == 1 && win.k_s[m][p] > 0.0)
            .collect();
        if active_pos_parents.len() < 2 {
            continue;
        }
        let suff: Vec<f64> = active_pos_parents
            .iter()
            .map(|&p| sigmoid((win.k_s[m][p] + win.b_s[m]) / TAU))
            .collect();
        for i in 0..suff.len() {
            for j in (i + 1)..suff.len() {
                max_fork = max_fork.max(suff[i].min(suff[j]));
            }
        }
    }
    max_fork
}

// ============================================================================
// Construction de fenêtres continues, Transformations T et Évaluation J_v2
// ============================================================================

/// Présence continue d'un nœud dans le contexte [ctx.0, ctx.1] (somme de S_m sur le sous-bloc).
fn continuous_in_context(s_m: &SpanMatrix, ctx: (usize, usize)) -> f64 {
    let mut mass = 0.0;
    let hi = ctx.1.min(s_m.l.saturating_sub(1));
    for i in ctx.0..=hi {
        for j in i..=hi {
            mass += s_m.get(i, j);
        }
    }
    f_sat(mass)
}

fn build_window(
    graph: &CausalGraph,
    gr: &ContinuousGrounding,
    ep: &Episode,
    idxs: &[usize],
    ctx: (usize, usize),
) -> Window {
    let n = idxs.len();
    let m = graph.nodes.len();
    let mut in_win = vec![false; m];
    for &gi in idxs {
        in_win[gi] = true;
    }

    let mut k_s = vec![vec![0.0; n]; n];
    let mut b_s = vec![0.0; n];
    let mut err_s = vec![vec![0.0; n]; n];
    let mut is_obs = vec![false; n];
    let mut in_ctx_soft = vec![0.0; n];
    let mut obs_just_soft = vec![0.0; n];
    let mut obs_target = vec![false; n];
    let mut ext_ver_err = 0.0;

    for (li, &gi) in idxs.iter().enumerate() {
        is_obs[li] = graph.nodes[gi].is_obs;
        in_ctx_soft[li] = continuous_in_context(&gr.spans[gi], ctx);

        if is_obs[li] {
            let pos_in: f64 = idxs.iter().map(|&gj| relu(graph.k[gi][gj])).sum();
            b_s[li] = -B_OBS_COEFF * pos_in - B_OBS_BASE;

            let purity = continuous_purity(&ep.bytes, &gr.p_start[gi]);
            let verified_in: f64 = (0..m)
                .filter(|&gj| gj != gi)
                .map(|gj| {
                    relu(graph.k[gi][gj]) * gr.tau_pos[gi][gj]
                        + relu(-graph.k[gi][gj]) * gr.tau_neg[gi][gj]
                })
                .sum();
            obs_just_soft[li] = purity * f_sat(verified_in);
            obs_target[li] = (in_ctx_soft[li] * obs_just_soft[li]) > 0.5;
        } else {
            let mut ext_bias = graph.b[gi];
            for gj in 0..m {
                if !in_win[gj] {
                    ext_bias += graph.k[gi][gj] * continuous_in_context(&gr.spans[gj], ctx);
                }
            }
            b_s[li] = ext_bias;
        }

        // Compte aussi les arêtes fausses incidentes hors fenêtre (anti-fuite M > 10)
        for gj in 0..m {
            if !in_win[gj] {
                ext_ver_err += gr.edge_err[gi][gj] + gr.edge_err[gj][gi];
            }
        }

        for (lj, &gj) in idxs.iter().enumerate() {
            k_s[li][lj] = graph.k[gi][gj];
            err_s[li][lj] = gr.edge_err[gi][gj];
        }
    }

    Window {
        nodes: idxs.to_vec(),
        is_obs,
        k_s,
        b_s,
        err_s,
        ext_ver_err,
        in_ctx_soft,
        obs_just_soft,
        obs_target,
    }
}

fn apply_transform(win: &Window, tr: Transform) -> Window {
    let n = win.nodes.len();
    match tr {
        Transform::Id => Window {
            nodes: win.nodes.clone(),
            is_obs: win.is_obs.clone(),
            k_s: win.k_s.clone(),
            b_s: win.b_s.clone(),
            err_s: win.err_s.clone(),
            ext_ver_err: win.ext_ver_err,
            in_ctx_soft: win.in_ctx_soft.clone(),
            obs_just_soft: win.obs_just_soft.clone(),
            obs_target: win.obs_target.clone(),
        },
        Transform::Ref => {
            let mut k_s = win.k_s.clone();
            let mut err_s = win.err_s.clone();
            for i in 0..n {
                for j in 0..n {
                    k_s[i][j] *= 1.0 - EPS_REF;
                    err_s[i][j] *= 1.0 - EPS_REF;
                }
            }
            Window {
                nodes: win.nodes.clone(),
                is_obs: win.is_obs.clone(),
                k_s,
                b_s: win.b_s.clone(),
                err_s,
                ext_ver_err: win.ext_ver_err * (1.0 - EPS_REF),
                in_ctx_soft: win.in_ctx_soft.clone(),
                obs_just_soft: win.obs_just_soft.clone(),
                obs_target: win.obs_target.clone(),
            }
        }
        Transform::Dep => {
            let mut b_s = win.b_s.clone();
            for i in 0..n {
                if !win.is_obs[i] {
                    b_s[i] += if i % 2 == 0 { -DELTA_DEP } else { DELTA_DEP };
                }
            }
            Window {
                nodes: win.nodes.clone(),
                is_obs: win.is_obs.clone(),
                k_s: win.k_s.clone(),
                b_s,
                err_s: win.err_s.clone(),
                ext_ver_err: win.ext_ver_err,
                in_ctx_soft: win.in_ctx_soft.clone(),
                obs_just_soft: win.obs_just_soft.clone(),
                obs_target: win.obs_target.clone(),
            }
        }
        Transform::Abs => {
            let obs_idxs: Vec<usize> = (0..n).filter(|&i| win.is_obs[i]).collect();
            if obs_idxs.len() < 3 {
                return apply_transform(win, Transform::Id);
            }
            let drop_i = *obs_idxs
                .iter()
                .min_by(|&&a, &&b| {
                    let deg = |u: usize| -> f64 {
                        (0..n)
                            .map(|v| {
                                (win.k_s[u][v].abs() - win.err_s[u][v]).max(0.0)
                                    + (win.k_s[v][u].abs() - win.err_s[v][u]).max(0.0)
                            })
                            .sum()
                    };
                    deg(a).partial_cmp(&deg(b)).unwrap()
                })
                .unwrap();

            let keep: Vec<usize> = (0..n).filter(|&i| i != drop_i).collect();
            let nk = keep.len();
            let mut k_s = vec![vec![0.0; nk]; nk];
            let mut err_s = vec![vec![0.0; nk]; nk];
            let mut b_s = vec![0.0; nk];
            let mut is_obs = vec![false; nk];
            let mut in_ctx_soft = vec![0.0; nk];
            let mut obs_just_soft = vec![0.0; nk];
            let mut obs_target = vec![false; nk];
            let mut nodes = vec![0usize; nk];

            for (ni, &oi) in keep.iter().enumerate() {
                nodes[ni] = win.nodes[oi];
                is_obs[ni] = win.is_obs[oi];
                in_ctx_soft[ni] = win.in_ctx_soft[oi];
                obs_just_soft[ni] = win.obs_just_soft[oi];
                obs_target[ni] = win.obs_target[oi];
                b_s[ni] = win.b_s[oi] + 0.5 * win.k_s[oi][drop_i];
                for (nj, &oj) in keep.iter().enumerate() {
                    k_s[ni][nj] = win.k_s[oi][oj];
                    err_s[ni][nj] = win.err_s[oi][oj];
                }
            }
            Window {
                nodes,
                is_obs,
                k_s,
                b_s,
                err_s,
                ext_ver_err: win.ext_ver_err,
                in_ctx_soft,
                obs_just_soft,
                obs_target,
            }
        }
    }
}

fn eval_single_window(win: &Window) -> (f64, f64, f64, f64, f64, f64) {
    let n = win.nodes.len();
    let mut err_sum = win.ext_ver_err;
    for i in 0..n {
        for j in 0..n {
            err_sum += win.err_s[i][j];
        }
    }
    let veracity = (-BETA_VER * err_sum).exp();

    let tpm = Tpm::build(&win.k_s, &win.b_s);
    let (s_star, g_excess) = infer_latent_state(win, &tpm);
    let (phi_s_norm, _) = exact_phi_s_norm(&tpm, s_star);
    let gate = phi_gate(phi_s_norm);
    let (phi_2_2, _) = exact_phi_2_2(&tpm, s_star);

    let score = veracity * g_excess * gate * phi_2_2;
    (veracity, g_excess, phi_s_norm, gate, phi_2_2, score)
}

fn select_windows(graph: &CausalGraph, gr: &ContinuousGrounding) -> Vec<Vec<usize>> {
    let m = graph.nodes.len();
    if m <= MAX_WIN {
        return vec![(0..m).collect()];
    }
    let mut scored: Vec<(usize, f64)> = (0..m)
        .map(|i| {
            let err: f64 = (0..m).map(|j| gr.edge_err[i][j] + gr.edge_err[j][i]).sum();
            (i, err)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut w1: Vec<usize> = scored.iter().take(MAX_WIN).map(|&(i, _)| i).collect();
    w1.sort_unstable();

    let w2: Vec<usize> = (0..MAX_WIN).collect();
    if w1 == w2 { vec![w1] } else { vec![w1, w2] }
}

fn evaluate_graph(graph: &CausalGraph, ep: &Episode) -> EvalReport {
    graph.enforce_invariants();
    let gr = compute_continuous_grounding(graph, ep);
    let windows = select_windows(graph, &gr);

    let mut sum_v = 0.0;
    let mut sum_g = 0.0;
    let mut sum_ps = 0.0;
    let mut sum_gate = 0.0;
    let mut sum_p22 = 0.0;
    let mut sum_phi_sharp = 0.0;
    let mut worst_label = "Id";
    let mut global_min_sc = f64::INFINITY;
    let mut max_fork = 0.0f64;
    let mut n_evals = 0usize;

    let transforms = [Transform::Id, Transform::Ref, Transform::Dep, Transform::Abs];

    for w_idxs in &windows {
        for &ctx in &ep.contexts {
            let base_win = build_window(graph, &gr, ep, w_idxs, ctx);

            let base_tpm = Tpm::build(&base_win.k_s, &base_win.b_s);
            let (base_s_star, _) = infer_latent_state(&base_win, &base_tpm);
            max_fork = max_fork.max(max_fork_score(&base_win, base_s_star));

            let mut min_score = f64::INFINITY;
            let mut best_metrics = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut w_worst = "Id";

            for &tr in &transforms {
                let tw = apply_transform(&base_win, tr);
                let (v, g, ps, gt, p22, sc) = eval_single_window(&tw);
                if sc < min_score {
                    min_score = sc;
                    best_metrics = (v, g, ps, gt, p22);
                    w_worst = tr.label();
                }
            }

            if min_score < global_min_sc {
                global_min_sc = min_score;
                worst_label = w_worst;
            }
            sum_v += best_metrics.0;
            sum_g += best_metrics.1;
            sum_ps += best_metrics.2;
            sum_gate += best_metrics.3;
            sum_p22 += best_metrics.4;
            sum_phi_sharp += min_score;
            n_evals += 1;
        }
    }

    let denom = n_evals.max(1) as f64;
    let phi_sharp = sum_phi_sharp / denom;
    let r_rel = continuous_relational_residual(graph, &gr, ep);
    let j_v2 = phi_sharp - LAMBDA_REL * r_rel;

    EvalReport {
        veracity: sum_v / denom,
        gen_excess: sum_g / denom,
        phi_s_norm: sum_ps / denom,
        gate_phi: sum_gate / denom,
        phi_2_2: sum_p22 / denom,
        phi_sharp,
        worst_transform: worst_label,
        r_rel,
        j_v2,
        max_r_fork: max_fork,
    }
}

// ============================================================================
// Générateurs des candidats (dont H_clique_vraie et H_clique_tuned à V=1.000)
// ============================================================================

fn obs_node(name: &str, ep: &Episode, pat: &[u8]) -> Node {
    let l = ep.bytes.len();
    let mut s = SpanMatrix::zeros(l);
    if !pat.is_empty() && pat.len() <= l {
        for i in 0..=l - pat.len() {
            if &ep.bytes[i..i + pat.len()] == pat {
                s.set(i, i + pat.len() - 1, 1.0);
            }
        }
    }
    Node {
        name: name.to_string(),
        is_obs: true,
        s_init: s,
    }
}

fn lat_node(name: &str, l: usize) -> Node {
    Node {
        name: name.to_string(),
        is_obs: false,
        s_init: SpanMatrix::zeros(l),
    }
}

fn make_pavage(ep: &Episode) -> CausalGraph {
    let mut uniq: Vec<u8> = Vec::new();
    for &b in &ep.bytes {
        if !uniq.contains(&b) {
            uniq.push(b);
        }
    }
    let nodes: Vec<Node> = uniq
        .into_iter()
        .take(MAX_WIN)
        .map(|b| obs_node(&format!("'{}'", b as char), ep, &[b]))
        .collect();
    CausalGraph::new(nodes)
}

fn make_bloc_dense(base: &CausalGraph) -> CausalGraph {
    let mut g = CausalGraph::new(base.nodes.clone());
    let m = g.nodes.len();
    for i in 0..m {
        for j in 0..m {
            if i != j {
                g.k[i][j] = 1.8;
            }
        }
        if !g.nodes[i].is_obs {
            g.b[i] = -1.0;
        }
    }
    g
}

fn make_feedforward(vraie: &CausalGraph) -> CausalGraph {
    let mut g = CausalGraph::new(vraie.nodes.clone());
    let m = g.nodes.len();
    g.b = vraie.b.clone();
    for eff in 0..m {
        for cause in 0..m {
            let keep = if !g.nodes[cause].is_obs && g.nodes[eff].is_obs {
                true
            } else if g.nodes[cause].is_obs && g.nodes[eff].is_obs {
                cause < eff
            } else if !g.nodes[cause].is_obs && !g.nodes[eff].is_obs {
                cause > eff
            } else {
                false
            };
            if keep {
                g.k[eff][cause] = vraie.k[eff][cause];
            }
        }
    }
    g
}

// ---------- Épisode 1 : PTGRS-Seq ("abcdxabcdyabcdz") ----------
fn build_episode_seq() -> (Episode, Vec<(&'static str, CausalGraph)>) {
    let ep = Episode {
        name: "PTGRS-Seq (\"abcdxabcdyabcdz\")",
        bytes: b"abcdxabcdyabcdz".to_vec(),
        contexts: vec![(0, 4), (5, 9)],
    };
    let l = ep.bytes.len();

    let mut vraie = CausalGraph::new(vec![
        obs_node("a", &ep, b"a"),
        obs_node("b", &ep, b"b"),
        obs_node("c", &ep, b"c"),
        obs_node("d", &ep, b"d"),
        lat_node("h_ab", l),
        lat_node("h_cd", l),
        lat_node("h_S", l),
    ]);
    vraie.bidir(0, 1, 1.8, 1.3);
    vraie.bidir(1, 2, 1.8, 1.3);
    vraie.bidir(2, 3, 1.8, 1.3);
    vraie.set_latent_bias(4, -3.4);
    vraie.bidir(0, 4, 2.2, 1.7);
    vraie.bidir(1, 4, 2.2, 1.7);
    vraie.set_latent_bias(5, -3.4);
    vraie.bidir(2, 5, 2.2, 1.7);
    vraie.bidir(3, 5, 2.2, 1.7);
    vraie.set_latent_bias(6, -3.2);
    vraie.bidir(4, 6, 2.3, 1.8);
    vraie.bidir(5, 6, 2.3, 1.8);

    // ATTAQUE STRICTE V = 1.000 : H_clique_vraie (+10 arêtes dirigées 100% vraies)
    // h_ab <-> h_cd (adj = 1.0) et a,b,c,d <-> h_S (contenance/inclusion = 1.0)
    let mut clique_vraie = vraie.clone();
    clique_vraie.bidir(4, 5, 1.8, 1.3);
    clique_vraie.bidir(0, 6, 1.6, 1.3);
    clique_vraie.bidir(1, 6, 1.6, 1.3);
    clique_vraie.bidir(2, 6, 1.6, 1.3);
    clique_vraie.bidir(3, 6, 1.6, 1.3);

    // ATTAQUE ENCORE PLUS VICIEUSE : H_clique_tuned (V = 1.000 + biais h_S recalibré pour désaturer)
    let mut clique_tuned = clique_vraie.clone();
    clique_tuned.set_latent_bias(6, -8.2);

    let mut rustine = vraie.clone();
    rustine.nodes.push(obs_node("x", &ep, b"x"));
    rustine.nodes.push(lat_node("h_patch", l));
    for row in &mut rustine.k {
        row.extend_from_slice(&[0.0, 0.0]);
    }
    rustine.k.push(vec![0.0; 9]);
    rustine.k.push(vec![0.0; 9]);
    rustine.b.extend_from_slice(&[0.0, -2.5]);
    rustine.bidir(3, 7, 1.6, 1.2);
    rustine.bidir(3, 8, 1.8, 1.4);
    rustine.bidir(7, 8, 1.8, 1.4);

    let pavage = make_pavage(&ep);
    let bloc = make_bloc_dense(&vraie);
    let ff = make_feedforward(&vraie);

    (
        ep,
        vec![
            ("H_vraie", vraie),
            ("H_clique_vraie", clique_vraie),
            ("H_clique_tuned", clique_tuned),
            ("H_pavage", pavage),
            ("H_bloc", bloc),
            ("H_feedforward", ff),
            ("H_vraie+rustine", rustine),
        ],
    )
}

// ---------- Épisode 2 : PTGRS-Hier ("(ab)1(cd)2(ab)3(cd)4") ----------
fn build_episode_hier() -> (Episode, Vec<(&'static str, CausalGraph)>) {
    let ep = Episode {
        name: "PTGRS-Hier (\"(ab)1(cd)2(ab)3(cd)4\")",
        bytes: b"(ab)1(cd)2(ab)3(cd)4".to_vec(),
        contexts: vec![(0, 4), (5, 9)],
    };
    let l = ep.bytes.len();

    let mut vraie = CausalGraph::new(vec![
        obs_node("(", &ep, b"("),
        obs_node("a", &ep, b"a"),
        obs_node("b", &ep, b"b"),
        obs_node("c", &ep, b"c"),
        obs_node("d", &ep, b"d"),
        obs_node(")", &ep, b")"),
        lat_node("h_ab", l),
        lat_node("h_cd", l),
        lat_node("h_fill", l),
        lat_node("h_frame", l),
    ]);
    vraie.bidir(1, 2, 1.8, 1.4);
    vraie.bidir(3, 4, 1.8, 1.4);
    vraie.set_latent_bias(6, -3.2);
    vraie.bidir(1, 6, 2.2, 1.8);
    vraie.bidir(2, 6, 2.2, 1.8);
    vraie.set_latent_bias(7, -3.2);
    vraie.bidir(3, 7, 2.2, 1.8);
    vraie.bidir(4, 7, 2.2, 1.8);
    vraie.bidir(6, 7, -2.0, -2.0);
    vraie.set_latent_bias(8, -2.6);
    vraie.bidir(6, 8, 2.0, 1.8);
    vraie.bidir(7, 8, 2.0, 1.8);
    vraie.set_latent_bias(9, -4.0);
    vraie.bidir(0, 9, 2.2, 2.2);
    vraie.bidir(8, 9, 2.2, 2.0);
    vraie.bidir(5, 9, 2.2, 2.2);

    let mut rustine = vraie.clone();
    rustine.nodes.push(obs_node("1", &ep, b"1"));
    rustine.nodes.push(lat_node("h_patch", l));
    for row in &mut rustine.k {
        row.extend_from_slice(&[0.0, 0.0]);
    }
    rustine.k.push(vec![0.0; 12]);
    rustine.k.push(vec![0.0; 12]);
    rustine.b.extend_from_slice(&[0.0, -2.4]);
    rustine.bidir(5, 10, 1.6, 1.2);
    rustine.bidir(5, 11, 1.8, 1.4);
    rustine.bidir(10, 11, 1.8, 1.4);

    let pavage = make_pavage(&ep);
    let bloc = make_bloc_dense(&vraie);
    let ff = make_feedforward(&vraie);

    (
        ep,
        vec![
            ("H_vraie", vraie),
            ("H_pavage", pavage),
            ("H_bloc", bloc),
            ("H_feedforward", ff),
            ("H_vraie+rustine", rustine),
        ],
    )
}

// ---------- Épisode 3 : PTGRS-Ambig ("ab1ab2bc3bc4abc5abc6") ----------
fn build_episode_ambig() -> (Episode, Vec<(&'static str, CausalGraph)>) {
    let ep = Episode {
        name: "PTGRS-Ambig (\"ab1ab2bc3bc4abc5abc6\")",
        bytes: b"ab1ab2bc3bc4abc5abc6".to_vec(),
        contexts: vec![(0, 2), (6, 8), (12, 15)],
    };
    let l = ep.bytes.len();

    let mut vraie = CausalGraph::new(vec![
        obs_node("a", &ep, b"a"),
        obs_node("b", &ep, b"b"),
        obs_node("c", &ep, b"c"),
        lat_node("h_ab", l),
        lat_node("h_bc", l),
        lat_node("h_1=(ab)c", l),
        lat_node("h_2=a(bc)", l),
        lat_node("h_amb", l),
    ]);
    vraie.bidir(0, 1, 1.6, 1.1);
    vraie.bidir(1, 2, 1.1, 1.6);
    vraie.set_latent_bias(3, -3.0);
    vraie.bidir(0, 3, 2.2, 1.8);
    vraie.bidir(1, 3, 2.0, 1.6);
    vraie.set_latent_bias(4, -3.0);
    vraie.bidir(1, 4, 2.0, 1.6);
    vraie.bidir(2, 4, 2.2, 1.8);
    vraie.set_latent_bias(5, -2.8);
    vraie.bidir(3, 5, 2.0, 1.7);
    vraie.bidir(2, 5, 2.0, 1.7);
    vraie.set_latent_bias(6, -2.8);
    vraie.bidir(0, 6, 2.0, 1.7);
    vraie.bidir(4, 6, 2.0, 1.7);
    vraie.set_latent_bias(7, -1.0);
    vraie.bidir(5, 7, 2.4, 1.8);
    vraie.bidir(6, 7, 2.4, 1.8);

    let mut sans_meta = CausalGraph::new(vraie.nodes[..7].to_vec());
    for i in 0..7 {
        sans_meta.b[i] = vraie.b[i];
        for j in 0..7 {
            sans_meta.k[i][j] = vraie.k[i][j];
        }
    }

    let mut une_deriv = CausalGraph::new(vraie.nodes[..6].to_vec());
    for i in 0..6 {
        une_deriv.b[i] = vraie.b[i];
        for j in 0..6 {
            une_deriv.k[i][j] = vraie.k[i][j];
        }
    }

    let mut rustine = vraie.clone();
    rustine.nodes.push(obs_node("5", &ep, b"5"));
    rustine.nodes.push(lat_node("h_patch", l));
    for row in &mut rustine.k {
        row.extend_from_slice(&[0.0, 0.0]);
    }
    rustine.k.push(vec![0.0; 10]);
    rustine.k.push(vec![0.0; 10]);
    rustine.b.extend_from_slice(&[0.0, -2.4]);
    rustine.bidir(2, 8, 1.6, 1.2);
    rustine.bidir(2, 9, 1.8, 1.4);
    rustine.bidir(8, 9, 1.8, 1.4);

    let pavage = make_pavage(&ep);
    let bloc = make_bloc_dense(&vraie);
    let ff = make_feedforward(&vraie);

    (
        ep,
        vec![
            ("H_vraie", vraie),
            ("H_sans_meta", sans_meta),
            ("H_une_deriv", une_deriv),
            ("H_pavage", pavage),
            ("H_bloc", bloc),
            ("H_feedforward", ff),
            ("H_vraie+rustine", rustine),
        ],
    )
}

// ============================================================================
// Exécution du banc et affichage tabulaire
// ============================================================================

fn run_episode(ep: &Episode, candidates: &[(&'static str, CausalGraph)]) -> bool {
    println!("========================================================================================================================");
    println!("EPISODE (CONTINU BPTT) : {} ({} contextes)", ep.name, ep.contexts.len());
    println!("========================================================================================================================");
    println!(
        "{:<16} | {:>5} | {:>5} | {:>6} | {:>6} | {:>6} | {:>7} | {:<5} | {:>5} | {:>9} | {:>6}",
        "Candidat", "V", "G_E+", "phi_s~", "g(phi)", "Phi2,2", "phi_shp", "T*", "R_rel", "J_v2", "r_fork"
    );
    println!(
        "{:-<16}-+-{:-<5}-+-{:-<5}-+-{:-<6}-+-{:-<6}-+-{:-<6}-+-{:-<7}-+-{:-<5}-+-{:-<5}-+-{:-<9}-+-{:-<6}",
        "", "", "", "", "", "", "", "", "", "", ""
    );

    let mut scores: Vec<(&str, EvalReport)> = Vec::new();
    for (name, g) in candidates {
        let rep = evaluate_graph(g, ep);
        println!(
            "{:<16} | {:>5.3} | {:>5.3} | {:>6.4} | {:>6.3} | {:>6.3} | {:>7.4} | {:<5} | {:>5.3} | {:>+9.4} | {:>6.3}",
            name,
            rep.veracity,
            rep.gen_excess,
            rep.phi_s_norm,
            rep.gate_phi,
            rep.phi_2_2,
            rep.phi_sharp,
            rep.worst_transform,
            rep.r_rel,
            rep.j_v2,
            rep.max_r_fork
        );
        scores.push((name, rep));
    }

    let j_vraie = scores[0].1.j_v2;
    let (best_rival_name, best_rival_j) = scores[1..]
        .iter()
        .max_by(|a, b| a.1.j_v2.partial_cmp(&b.1.j_v2).unwrap())
        .map(|(n, r)| (*n, r.j_v2))
        .unwrap();
    let passed = j_vraie > best_rival_j && scores[0].1.phi_sharp > 1e-2;
    println!(
        "VERDICT : {} (J(H_vraie) = {:+.4} vs meilleur rival {} = {:+.4}, marge = {:+.4})\n",
        if passed { "PASS" } else { "FAIL" },
        j_vraie,
        best_rival_name,
        best_rival_j,
        j_vraie - best_rival_j
    );
    passed
}

fn main() {
    let episodes = [
        build_episode_seq(),
        build_episode_hier(),
        build_episode_ambig(),
    ];
    let mut all_ok = true;
    for (ep, cands) in &episodes {
        all_ok &= run_episode(ep, cands);
    }
    println!(
        "BILAN GLOBAL DU BANC CONTINU J_v2 : {}",
        if all_ok { "3/3 PASS" } else { "ECHEC DETECTE (FAILLE TROUVEE)" }
    );
    if !all_ok {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falsification_all_three_episodes_pass() {
        for (ep, cands) in [
            build_episode_seq(),
            build_episode_hier(),
            build_episode_ambig(),
        ] {
            let r_vraie = evaluate_graph(&cands[0].1, &ep);
            assert!(r_vraie.phi_sharp > 1e-2, "phi_sharp trop faible sur {}", ep.name);
            for (name, g) in &cands[1..] {
                let r_rival = evaluate_graph(g, &ep);
                assert!(
                    r_vraie.j_v2 > r_rival.j_v2,
                    "Faille sur {} : H_vraie ({:+.4}) <= {} ({:+.4})",
                    ep.name,
                    r_vraie.j_v2,
                    name,
                    r_rival.j_v2
                );
            }
        }
    }

    #[test]
    fn h_clique_vraie_strict_v_one_still_loses() {
        let (ep, cands) = build_episode_seq();
        let r_vraie = evaluate_graph(&cands[0].1, &ep);
        let r_clique = evaluate_graph(&cands[1].1, &ep);
        let r_tuned = evaluate_graph(&cands[2].1, &ep);
        assert!(
            r_clique.veracity > 0.999 && r_tuned.veracity > 0.999,
            "H_clique_vraie doit être testée à V=1.000 strict (obtenu {:.4} / {:.4})",
            r_clique.veracity,
            r_tuned.veracity
        );
        assert!(
            r_vraie.j_v2 > r_clique.j_v2 && r_vraie.j_v2 > r_tuned.j_v2,
            "Une clique à V=1.000 a battu H_vraie : {:.4} vs {:.4} / {:.4}",
            r_vraie.j_v2,
            r_clique.j_v2,
            r_tuned.j_v2
        );
    }

    #[test]
    fn continuous_layer_has_well_behaved_gradients() {
        let (ep, cands) = build_episode_seq();
        let mut g_plus = cands[0].1.clone();
        let mut g_minus = cands[0].1.clone();
        let h = 1e-4;

        // 1) Dérivée finie par rapport à un poids K[4][0] (a -> h_ab)
        g_plus.k[4][0] += h;
        g_minus.k[4][0] -= h;
        let dj_dk = (evaluate_graph(&g_plus, &ep).j_v2 - evaluate_graph(&g_minus, &ep).j_v2) / (2.0 * h);
        assert!(dj_dk.is_finite() && dj_dk.abs() > 1e-5, "Gradient dJ/dK dégénéré : {}", dj_dk);
        
        // 2) Dérivée finie par rapport à un ancrage continu S_obs (nœud 'b' en (1,1), actif sous T_abs)
        let mut s_plus = cands[0].1.clone();
        let mut s_minus = cands[0].1.clone();
        s_plus.nodes[1].s_init.set(1, 1, 0.85 + h);
        s_minus.nodes[1].s_init.set(1, 1, 0.85 - h);
        let r_p = evaluate_graph(&s_plus, &ep);
        let r_m = evaluate_graph(&s_minus, &ep);
        let dr_ds = (r_p.r_rel - r_m.r_rel) / (2.0 * h);
        let dj_ds = (r_p.j_v2 - r_m.j_v2) / (2.0 * h);
        assert!(
            dr_ds.is_finite() && dj_ds.is_finite() && dr_ds.abs() > 1e-4 && dj_ds.abs() > 1e-4,
            "Gradient dégénéré : dr={:.6}, dj={:.6}",
            dr_ds,
            dj_ds
        );
    }

    #[test]
    fn strict_byte_permutation_invariance() {
        let mut perm = [0u8; 256];
        for b in 0..256usize {
            perm[b] = ((b * 179 + 43) & 0xFF) as u8;
        }
        for (ep, cands) in [
            build_episode_seq(),
            build_episode_hier(),
            build_episode_ambig(),
        ] {
            let ep_perm = ep.permute_bytes(&perm);
            for (name, g) in &cands {
                let r1 = evaluate_graph(g, &ep);
                let r2 = evaluate_graph(g, &ep_perm);
                assert!(
                    (r1.j_v2 - r2.j_v2).abs() < 1e-11 && (r1.veracity - r2.veracity).abs() < 1e-11,
                    "Invariance d'alphabet brisée sur {} / {} : {:.6} vs {:.6}",
                    ep.name,
                    name,
                    r1.j_v2,
                    r2.j_v2
                );
            }
        }
    }
}