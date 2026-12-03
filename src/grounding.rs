use crate::ptgrs::Episode;

pub const PROP_STEPS: usize = 4;
pub const EPS: f64 = 1e-12;

// ============================================================================
// Primitives différentiables partagées
// ============================================================================

#[inline]
pub fn relu(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

/// Saturation C^1 sur [0, 1] : 0 en 0 (pente +2), 1 exact dès x >= 1.
#[inline]
pub fn f_sat(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        x * (2.0 - x)
    }
}

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn soft_or(vals: &[f64]) -> f64 {
    let mut prod = 1.0;
    for &v in vals {
        prod *= (1.0 - v.clamp(0.0, 1.0)).max(0.0);
    }
    (1.0 - prod).clamp(0.0, 1.0)
}

pub fn cosine_vec(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na < EPS || nb < EPS {
        0.0
    } else {
        (dot / (na * nb + EPS)).clamp(0.0, 1.0)
    }
}

// ============================================================================
// Tenseurs continus de spans (S_m) et sommes préfixes 2D exactes
// ============================================================================

#[derive(Clone, Debug)]
pub struct SpanMatrix {
    pub l: usize,
    pub data: Vec<f64>,
}

impl SpanMatrix {
    pub fn zeros(l: usize) -> Self {
        Self {
            l,
            data: vec![0.0; l * l],
        }
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.l + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.l + j] = v;
    }

    #[inline]
    pub fn add_at(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.l + j] += v;
    }

    pub fn l1_norm(&self) -> f64 {
        self.data.iter().sum()
    }

    pub fn diag_l1(&self) -> f64 {
        (0..self.l).map(|i| self.get(i, i)).sum()
    }

    pub fn p_start(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            let base = i * self.l;
            let mut s = 0.0;
            for j in i..self.l {
                s += self.data[base + j];
            }
            out[i] = s;
        }
        out
    }

    pub fn p_end(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            let base = i * self.l;
            for j in i..self.l {
                let v = self.data[base + j];
                if v != 0.0 {
                    out[j] += v;
                }
            }
        }
        out
    }

    pub fn p_cov(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.l];
        for i in 0..self.l {
            let base = i * self.l;
            for j in i..self.l {
                let v = self.data[base + j];
                if v > 0.0 {
                    for k in i..=j {
                        out[k] += v;
                    }
                }
            }
        }
        out
    }

    pub fn p_links(&self) -> Vec<f64> {
        if self.l <= 1 {
            return Vec::new();
        }
        let mut out = vec![0.0; self.l - 1];
        for i in 0..self.l {
            let base = i * self.l;
            for j in (i + 1)..self.l {
                let v = self.data[base + j];
                if v > 0.0 {
                    for p in i..j {
                        out[p] += v;
                    }
                }
            }
        }
        out
    }

    /// Composition exacte (A * J_adj * B) exploitant la parcimonie de A et B.
    pub fn compose_adj(a: &SpanMatrix, b: &SpanMatrix) -> SpanMatrix {
        let l = a.l;
        let mut out = SpanMatrix::zeros(l);
        let mut b_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); l];
        for r in 0..l {
            let base = r * l;
            for c in r..l {
                let v = b.data[base + c];
                if v != 0.0 {
                    b_rows[r].push((c, v));
                }
            }
        }
        for i in 0..l {
            let base = i * l;
            for k in i..l.saturating_sub(1) {
                let aik = a.data[base + k];
                if aik == 0.0 {
                    continue;
                }
                for &(j, bkj) in &b_rows[k + 1] {
                    out.add_at(i, j, aik * bkj);
                }
            }
        }
        out
    }
}

pub struct PrefixSum2D {
    l: usize,
    p: Vec<f64>,
}

impl PrefixSum2D {
    pub fn build(s: &SpanMatrix) -> Self {
        let l = s.l;
        let st = l + 1;
        let mut p = vec![0.0; st * st];
        for i in 0..l {
            let mut row_acc = 0.0;
            let s_base = i * l;
            let p_prev = i * st;
            let p_cur = (i + 1) * st;
            for j in 0..l {
                row_acc += s.data[s_base + j];
                p[p_cur + j + 1] = p[p_prev + j + 1] + row_acc;
            }
        }
        Self { l, p }
    }

    #[inline]
    pub fn rect_sum(&self, r1: usize, r2: usize, c1: usize, c2: usize) -> f64 {
        if r1 > r2 || c1 > c2 || r2 >= self.l || c2 >= self.l {
            return 0.0;
        }
        let st = self.l + 1;
        self.p[(r2 + 1) * st + (c2 + 1)]
            - self.p[r1 * st + (c2 + 1)]
            - self.p[(r2 + 1) * st + c1]
            + self.p[r1 * st + c1]
    }

    #[inline]
    pub fn sub_span(&self, i: usize, j: usize) -> f64 {
        self.rect_sum(i, j, i, j)
    }

    #[inline]
    pub fn super_span(&self, i: usize, j: usize) -> f64 {
        self.rect_sum(0, i, j, self.l - 1)
    }
}

// ============================================================================
// Graphe causal H = (S_obs, K, b) et initialisation tabula rasa (A_eq pur)
// ============================================================================

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub is_obs: bool,
    pub s_init: SpanMatrix,
}

#[derive(Clone, Debug)]
pub struct CausalGraph {
    pub nodes: Vec<Node>,
    /// Convention : k[eff][cause] = poids dirigé cause -> eff.
    pub k: Vec<Vec<f64>>,
    /// Invariant strict : b[m] == 0.0 pour tout m in V_E.
    pub b: Vec<f64>,
}

impl CausalGraph {
    pub fn new(nodes: Vec<Node>) -> Self {
        let m = nodes.len();
        Self {
            nodes,
            k: vec![vec![0.0; m]; m],
            b: vec![0.0; m],
        }
    }

    pub fn enforce_invariants(&self) {
        for (i, n) in self.nodes.iter().enumerate() {
            if n.is_obs {
                assert!(
                    self.b[i].abs() < 1e-12,
                    "Invariant violé : b_E non nul sur {}",
                    n.name
                );
            }
        }
    }
}

/// Construit le graphe initial strictement tabula rasa depuis A_eq de E :
/// - V_E : les `max_obs` classes d'octets les plus fréquentes (triées par (freq DESC, first_pos ASC),
///         donc 100% invariant à toute bijection sur les 256 octets !).
/// - V_H : `n_latents` slots latents vierges avec biais initiaux brisant la symétrie.
pub fn init_tabula_rasa_graph(ep: &Episode, max_obs: usize, n_latents: usize) -> CausalGraph {
    let l = ep.bytes.len();
    let mut counts = [0usize; 256];
    let mut first_pos = [usize::MAX; 256];

    for (pos, &b) in ep.bytes.iter().enumerate() {
        let bi = b as usize;
        counts[bi] += 1;
        if first_pos[bi] == usize::MAX {
            first_pos[bi] = pos;
        }
    }

    // Tri purement relationnel (fréquence puis première apparition : zéro dépendance à la valeur d'octet)
    let mut classes: Vec<(u8, usize, usize)> = (0..256)
        .filter(|&b| counts[b] > 0)
        .map(|b| (b as u8, counts[b], first_pos[b]))
        .collect();
    classes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut nodes: Vec<Node> = Vec::with_capacity(max_obs + n_latents);
    for (idx, &(byte_val, _, _)) in classes.iter().take(max_obs).enumerate() {
        let mut s = SpanMatrix::zeros(l);
        for (pos, &b) in ep.bytes.iter().enumerate() {
            if b == byte_val {
                s.set(pos, pos, 1.0);
            }
        }
        nodes.push(Node {
            name: format!("e{}", idx),
            is_obs: true,
            s_init: s,
        });
    }

    for h in 0..n_latents {
        nodes.push(Node {
            name: format!("h{}", h),
            is_obs: false,
            s_init: SpanMatrix::zeros(l),
        });
    }

    let mut g = CausalGraph::new(nodes);
    let n_obs = g.nodes.len() - n_latents;
    for h in 0..n_latents {
        // Biais initiaux négatifs légèrement décalés (synergie ET par défaut + brisure de symétrie)
        g.b[n_obs + h] = -3.0 - 0.15 * (h as f64);
    }
    g
}

// ============================================================================
// Opérateurs algébriques purs sur (P_start, P_end, A_eq, A_adj)
// ============================================================================

pub fn a_eq_bilinear(bytes: &[u8], u: &[f64], v: &[f64]) -> f64 {
    let mut bu = [0.0f64; 256];
    let mut bv = [0.0f64; 256];
    for i in 0..bytes.len() {
        let b = bytes[i] as usize;
        bu[b] += u[i];
        bv[b] += v[i];
    }
    bu.iter().zip(bv.iter()).map(|(x, y)| x * y).sum()
}

pub fn continuous_purity(bytes: &[u8], p_start: &[f64], p_end: &[f64]) -> f64 {
    let ns: f64 = p_start.iter().sum();
    let ne: f64 = p_end.iter().sum();
    if ns < EPS || ne < EPS {
        return 0.0;
    }
    let ps = (a_eq_bilinear(bytes, p_start, p_start) / (ns * ns + EPS)).clamp(0.0, 1.0);
    let pe = (a_eq_bilinear(bytes, p_end, p_end) / (ne * ne + EPS)).clamp(0.0, 1.0);
    ps * pe
}

pub fn continuous_context_sim(
    bytes: &[u8],
    start_a: &[f64],
    end_a: &[f64],
    start_b: &[f64],
    end_b: &[f64],
) -> f64 {
    let l = bytes.len();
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

pub fn v_adj_fwd(end_u: &[f64], start_v: &[f64]) -> f64 {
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

pub fn v_adj_bwd(start_u: &[f64], end_v: &[f64]) -> f64 {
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

pub fn v_contains_ps(s_u: &SpanMatrix, pref_v: &PrefixSum2D) -> f64 {
    let norm_u = s_u.l1_norm();
    if norm_u < EPS {
        return 0.0;
    }
    let l = s_u.l;
    let mut num = 0.0;
    for i in 0..l {
        let base = i * l;
        for j in i..l {
            let su = s_u.data[base + j];
            if su > 0.0 {
                num += su * f_sat(pref_v.sub_span(i, j));
            }
        }
    }
    (num / (norm_u + EPS)).clamp(0.0, 1.0)
}

pub fn v_inside_ps(s_u: &SpanMatrix, pref_v: &PrefixSum2D) -> f64 {
    let norm_u = s_u.l1_norm();
    if norm_u < EPS {
        return 0.0;
    }
    let l = s_u.l;
    let mut num = 0.0;
    for i in 0..l {
        let base = i * l;
        for j in i..l {
            let su = s_u.data[base + j];
            if su > 0.0 {
                num += su * f_sat(pref_v.super_span(i, j));
            }
        }
    }
    (num / (norm_u + EPS)).clamp(0.0, 1.0)
}

pub fn v_exact(s_u: &SpanMatrix, s_v: &SpanMatrix) -> f64 {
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

pub fn v_overlap(cov_u: &[f64], cov_v: &[f64]) -> f64 {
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

pub fn v_byte_eq(
    bytes: &[u8],
    s_u: &SpanMatrix,
    start_u: &[f64],
    s_v: &SpanMatrix,
    start_v: &[f64],
) -> f64 {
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

pub fn continuous_in_context(s_m: &SpanMatrix, ctx: (usize, usize)) -> f64 {
    let mut mass = 0.0;
    let hi = ctx.1.min(s_m.l.saturating_sub(1));
    for i in ctx.0..=hi {
        let base = i * s_m.l;
        for j in i..=hi {
            mass += s_m.data[base + j];
        }
    }
    f_sat(mass)
}

// ============================================================================
// Couche d'ancrage, véracité signée et invariants relationnels par paire
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
pub struct PairInvariants {
    pub adj_fwd: f64,
    pub adj_bwd: f64,
    pub contains: f64,
    pub inside: f64,
    pub overlap: f64,
    pub exact_eq: f64,
    pub ctx_sim: f64,
    pub clone_sim: f64,
}

#[derive(Clone, Debug)]
pub struct ContinuousGrounding {
    pub spans: Vec<SpanMatrix>,
    pub p_start: Vec<Vec<f64>>,
    pub p_end: Vec<Vec<f64>>,
    pub p_cov: Vec<Vec<f64>>,
    pub pi_profile: Vec<Vec<f64>>,
    pub g_node: Vec<f64>,
    pub rho: Vec<f64>,
    pub tau_pos: Vec<Vec<f64>>,
    pub tau_neg: Vec<Vec<f64>>,
    pub edge_err: Vec<Vec<f64>>,
    pub pair_inv: Vec<Vec<PairInvariants>>,
    pub node_purity: Vec<f64>,
}

pub fn compute_continuous_grounding(graph: &CausalGraph, ep: &Episode) -> ContinuousGrounding {
    let m = graph.nodes.len();
    let l = ep.bytes.len();

    let mut spans: Vec<SpanMatrix> = graph
        .nodes
        .iter()
        .map(|n| if n.is_obs { n.s_init.clone() } else { SpanMatrix::zeros(l) })
        .collect();
    let mut pi_profile: Vec<Vec<f64>> = vec![vec![0.0; m]; m];
    let mut null_exp: Vec<f64> = vec![0.0; m];
    for i in 0..m {
        if graph.nodes[i].is_obs {
            pi_profile[i][i] = 1.0;
        }
    }

    let mut alpha = vec![vec![0.0; m]; m];
    for h in 0..m {
        for c in 0..m {
            if h != c {
                alpha[h][c] = f_sat(0.5 * (relu(graph.k[h][c]) + relu(graph.k[c][h])));
            }
        }
    }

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
            let wc: Vec<f64> = (0..m).map(|c| alpha[h][c] * prev_g[c]).collect();
            let d_h: f64 = wc.iter().sum();
            let d_h_count: f64 = (0..m)
                .map(|c| f_sat(alpha[h][c] / 0.35) * prev_g[c])
                .sum();
            let arity_gate = f_sat(relu(d_h_count - 1.5) / 0.5);
            if arity_gate < 1e-12 {
                continue;
            }
            let d_h: f64 = wc.iter().sum();
            let arity_gate = f_sat(relu(d_h - 1.5) / 0.5);
            if arity_gate < 1e-12 {
                continue;
            }

            let mut a_h = SpanMatrix::zeros(l);
            for c in 0..m {
                if wc[c] > 0.0 {
                    for idx in 0..a_h.data.len() {
                        a_h.data[idx] += wc[c] * prev_spans[c].data[idx];
                    }
                }
            }

            // Opérateur A : chaînes adjacentes continues
            let mut c_k = SpanMatrix::compose_adj(&a_h, &a_h);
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
            for k_len in 2..=5usize {
                let w_len = (-12.0 * (d_h_count - k_len as f64).powi(2)).exp();
                if w_len > 1e-9 {
                    for idx in 0..s_chain.data.len() {
                        s_chain.data[idx] += w_len * c_k.data[idx];
                    }
                }
                if k_len < 5 {
                    c_k = SpanMatrix::compose_adj(&c_k, &a_h);
                }
            }

            // Opérateur B : non-injectivité
            let mut s_eq = SpanMatrix::zeros(l);
            let w_eq_arity = (-12.0 * (d_h_count - 2.0).powi(2)).exp();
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

            // Opérateur C : classe contextuelle bilatérale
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

            let mut s_cand = SpanMatrix::zeros(l);
            for idx in 0..s_cand.data.len() {
                s_cand.data[idx] =
                    f_sat(arity_gate * (s_chain.data[idx] + s_eq.data[idx] + s_ctx.data[idx]));
            }
            let cand_mass = f_sat(s_cand.l1_norm());
            if cand_mass > 1e-12 {
                let a_mass = a_h.l1_norm();
                let self_sq: f64 = (0..m)
                    .map(|c| {
                        let x = wc[c] * prev_spans[c].l1_norm();
                        x * x
                    })
                    .sum();
                let mut e_null_chain = 0.0;
                for k_len in 2..=5usize {
                    let w_len = (-12.0 * (d_h_count - k_len as f64).powi(2)).exp();
                    if w_len > 1e-9 {
                        let e_k = if k_len == 2 {
                            relu(a_mass * a_mass - self_sq) / (2.0 * (l as f64).max(1.0))
                        } else {
                            let p_avg =
                                (a_mass / (d_h.max(1.0) * (l as f64).max(1.0))).clamp(0.0, 1.0);
                            (l as f64) * p_avg.powi(k_len as i32)
                        };
                        e_null_chain += w_len * e_k;
                    }
                }
                let m_ch = s_chain.l1_norm();
                let m_tot = m_ch + s_eq.l1_norm() + s_ctx.l1_norm();
                let chain_frac = if m_tot > EPS { m_ch / (m_tot + EPS) } else { 0.0 };
                null_exp[h] += open_gate * cand_mass * chain_frac * e_null_chain;

                for idx in 0..spans[h].data.len() {
                    spans[h].data[idx] = f_sat(spans[h].data[idx] + open_gate * s_cand.data[idx]);
                }
                for c in 0..m {
                    pi_profile[h][c] += open_gate * cand_mass * wc[c];
                }
            }
        }
    }

    let p_start: Vec<Vec<f64>> = spans.iter().map(|s| s.p_start()).collect();
    let p_end: Vec<Vec<f64>> = spans.iter().map(|s| s.p_end()).collect();
    let p_cov: Vec<Vec<f64>> = spans.iter().map(|s| s.p_cov()).collect();
    let prefs: Vec<PrefixSum2D> = spans.iter().map(PrefixSum2D::build).collect();

    let g_node: Vec<f64> = spans.iter().map(|s| f_sat(s.l1_norm())).collect();
    let node_purity: Vec<f64> = (0..m)
        .map(|i| continuous_purity(&ep.bytes, &p_start[i], &p_end[i]))
        .collect();
    let rho: Vec<f64> = (0..m)
        .map(|i| {
            if graph.nodes[i].is_obs {
                1.0
            } else {
                let cnt = spans[i].l1_norm();
                let base_rec = f_sat(cnt * cnt / 4.0);
                let lift = f_sat(relu(cnt - null_exp[i]) / (0.55 * cnt + EPS));
                base_rec * lift
            }
        })
        .collect();

    let mut tau_pos = vec![vec![1.0; m]; m];
    let mut tau_neg = vec![vec![1.0; m]; m];
    let mut edge_err = vec![vec![0.0; m]; m];
    let mut pair_inv = vec![vec![PairInvariants::default(); m]; m];

    for eff in 0..m {
        for cause in 0..m {
            let w = graph.k[eff][cause];
            let w_pos = relu(w);
            let w_neg = relu(-w);

            if cause == eff {
                let v_self = v_adj_fwd(&p_end[cause], &p_start[eff]);
                tau_pos[eff][cause] = v_self * rho[cause] * g_node[cause];
                tau_neg[eff][cause] = (1.0 - v_self) * g_node[cause];
                pair_inv[eff][cause].adj_fwd = v_self;
                pair_inv[eff][cause].adj_bwd = v_self;
            } else {
                let gn_ge = g_node[cause] * g_node[eff];
                let af = v_adj_fwd(&p_end[cause], &p_start[eff]);
                let ab = v_adj_bwd(&p_start[cause], &p_end[eff]);
                let ov = v_overlap(&p_cov[cause], &p_cov[eff]);
                let cont_ce = v_contains_ps(&spans[cause], &prefs[eff]);
                let cont_ec = v_contains_ps(&spans[eff], &prefs[cause]);
                let ins_ce = v_inside_ps(&spans[cause], &prefs[eff]);
                let ins_ec = v_inside_ps(&spans[eff], &prefs[cause]);
                let eq_sp = v_exact(&spans[cause], &spans[eff]);
                let csim = continuous_context_sim(
                    &ep.bytes,
                    &p_start[cause],
                    &p_end[cause],
                    &p_start[eff],
                    &p_end[eff],
                );

                let obs_c = graph.nodes[cause].is_obs;
                let obs_e = graph.nodes[eff].is_obs;
                let is_clone = if !obs_c && !obs_e {
                    cosine_vec(&pi_profile[cause], &pi_profile[eff]) * eq_sp
                } else {
                    0.0
                };

                pair_inv[eff][cause] = PairInvariants {
                    adj_fwd: af,
                    adj_bwd: ab,
                    contains: cont_ec.max(cont_ce),
                    inside: ins_ce.max(ins_ec),
                    overlap: ov,
                    exact_eq: eq_sp,
                    ctx_sim: csim,
                    clone_sim: is_clone,
                };

                tau_neg[eff][cause] = gn_ge * (1.0 - soft_or(&[ov, af, ab]));

                let rel_pos = if obs_c && obs_e {
                    let beq = v_byte_eq(
                        &ep.bytes,
                        &spans[cause],
                        &p_start[cause],
                        &spans[eff],
                        &p_start[eff],
                    );
                    soft_or(&[af, ab, cont_ce, ins_ce, beq])
                } else {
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
        g_node,
        rho,
        tau_pos,
        tau_neg,
        edge_err,
        pair_inv,
        node_purity,
    }
}

/// Retourne (R_rel, link_support[0..L-1]) — lisse partout, tau^3 bloque le spam H_bloc.
pub fn continuous_relational_residual(
    graph: &CausalGraph,
    gr: &ContinuousGrounding,
    ep: &Episode,
) -> (f64, Vec<f64>) {
    let l = ep.bytes.len();
    if l <= 1 {
        return (0.0, Vec::new());
    }
    let m = graph.nodes.len();
    let mut link_support = vec![0.0; l - 1];

    for eff in 0..m {
        if !graph.nodes[eff].is_obs {
            continue;
        }
        for cause in 0..m {
            if !graph.nodes[cause].is_obs || cause == eff {
                continue;
            }
            let w_eff = f_sat(relu(graph.k[eff][cause])) * gr.tau_pos[eff][cause].powi(3);
            if w_eff > 0.0 {
                for p in 0..(l - 1) {
                    link_support[p] += w_eff * gr.p_end[cause][p] * gr.p_start[eff][p + 1];
                }
            }
        }
    }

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
        let avg_tau = if w_sum > EPS {
            w_tau_sum / (w_sum + EPS)
        } else {
            0.0
        };
        let lat_ver = gr.rho[h] * avg_tau.powi(3) * f_sat(w_sum / 2.0);
        if lat_ver > 0.0 {
            let plinks = gr.spans[h].p_links();
            for p in 0..(l - 1) {
                link_support[p] += lat_ver * plinks[p];
            }
        }
    }

    let covered: f64 = link_support
        .iter()
        .map(|&s| 1.0 - (-2.0 * s).exp())
        .sum();
    let r_rel = (1.0 - covered / ((l - 1) as f64)).clamp(0.0, 1.0);
    (r_rel, link_support)
}

/// Calcule les 2 premiers canaux du résidu par nœud :
/// - r_miss[m] : défaut de couverture sur les liaisons adjacentes incidentes aux spans de m ;
/// - r_cont[m] : contradiction entrante moyenne (erreur de véracité entrante saturée).
pub fn compute_node_residuals(
    graph: &CausalGraph,
    gr: &ContinuousGrounding,
    link_support: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let m = graph.nodes.len();
    let l_links = link_support.len();
    let mut r_miss = vec![0.0; m];
    let mut r_cont = vec![0.0; m];

    for i in 0..m {
        // Défaut de couverture locale sur les bords droits/gauches de i
        let mut miss_num = 0.0;
        let mut miss_den = 0.0;
        for p in 0..l_links {
            let uncov = (-2.0 * link_support[p]).exp();
            let inc = gr.p_end[i][p] + gr.p_start[i][p + 1];
            miss_num += inc * uncov;
            miss_den += inc;
        }
        r_miss[i] = if miss_den > EPS {
            (miss_num / miss_den).clamp(0.0, 1.0)
        }
        else if !graph.nodes[i].is_obs {
            // Un slot latent encore vierge voit la pression globale du résidu non couvert
            let global_uncov: f64 = link_support.iter().map(|&s| (-2.0 * s).exp()).sum();
            (global_uncov / (l_links.max(1) as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Contradiction entrante sur les arêtes de i
        let err_in: f64 = (0..m).map(|j| gr.edge_err[i][j]).sum();
        r_cont[i] = (1.0 - (-err_in).exp()).clamp(0.0, 1.0);
    }

    (r_miss, r_cont)
}