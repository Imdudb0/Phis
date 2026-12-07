use std::collections::HashMap;

use crate::calc::Calc;

pub const EPS: f64 = 1e-9;
pub const HOP_DECAY: f64 = 0.5;
pub const HOP_ITERS: usize = 24;
pub const MF_ITERS: usize = 32;
pub const MF_DAMP: f64 = 0.5;
pub const MASS_K: f64 = 0.15;
pub const THETA_OBS: f64 = 0.50;
pub const THETA_REL: f64 = 0.50;
pub const BETA_VER: f64 = 0.50;
pub const EDGE_MIN: f64 = 1e-6;

// ===========================================================================
// Support creux
// ===========================================================================

/// in_n[m] = sources n avec K[m][n] != 0 ; out_n[n] = cibles m.
pub struct Support {
    pub in_n: Vec<Vec<usize>>,
    pub out_n: Vec<Vec<usize>>,
}

impl Support {
    /// Support complet des arêtes non nulles (jv2::prepare). Le top-k du
    /// chercheur restreint ce support : sélection discrète assumée.
    pub fn from_k<C: Calc>(ctx: &C, k: &[Vec<C::V>]) -> Self {
        let m = k.len();
        let mut in_n = vec![Vec::new(); m];
        let mut out_n = vec![Vec::new(); m];
        for t in 0..m {
            for n in 0..m {
                if ctx.val(k[t][n]) != 0.0 {
                    in_n[t].push(n);
                    out_n[n].push(t);
                }
            }
        }
        Support { in_n, out_n }
    }
}

/// E : ancrage. `rows` est la SEULE voie de gradient vers Y (incidence douce).
/// `y`, `class_pos`, `adj`, `cuts` forment le squelette DISCRET (Danskin, assumé).
/// `n_soft` = nombre de positions initiales douces (|Y|). Au-delà, les rangées
/// sont exactement one-hot : on utilise le chemin rapide par classe, ce qui
/// garde apply_eq en O(L) et non O(L*C).
#[derive(Clone)]
pub struct Eff<V> {
    pub l: usize,
    pub c: usize,
    pub n_soft: usize,
    pub rows: Vec<Vec<V>>,
    pub y: Vec<usize>,
    pub byte_of: Vec<u8>,
    pub adj: Vec<bool>,
    pub class_pos: Vec<Vec<usize>>,
    pub class_count: Vec<usize>,
    pub cuts: Vec<usize>,
}

impl<V: Copy> Eff<V> {
    /// q[b] += w * rows[i][b], exactement, avec chemin rapide si rangée dure.
    #[inline]
    pub fn add_to_class<C: Calc<V = V>>(&self, ctx: &mut C, q: &mut [V], i: usize, w: V) {
        if i < self.n_soft {
            for b in 0..self.c {
                let t = ctx.mul(self.rows[i][b], w);
                q[b] = ctx.add(q[b], t);
            }
        } else {
            let b = self.y[i];
            q[b] = ctx.add(q[b], w);
        }
    }

    /// Σ_b rows[i][b] * q[b], exactement.
    #[inline]
    pub fn row_dot<C: Calc<V = V>>(&self, ctx: &mut C, i: usize, q: &[V]) -> V {
        if i < self.n_soft {
            let mut acc = ctx.cst(0.0);
            for b in 0..self.c {
                let t = ctx.mul(self.rows[i][b], q[b]);
                acc = ctx.add(acc, t);
            }
            acc
        } else {
            q[self.y[i]]
        }
    }

    #[inline]
    pub fn chain_ok(&self, a: usize, b: usize) -> bool {
        if b >= self.l || a > b { return false; }
        self.cuts[b] == self.cuts[a]
    }

    pub fn apply_eq<C: Calc<V = V>>(&self, ctx: &mut C, v: &[V]) -> Vec<V> {
        let mut proj = vec![ctx.cst(0.0); self.c];
        for i in 0..self.l { self.add_to_class(ctx, &mut proj, i, v[i]); }
        let mut out = Vec::with_capacity(self.l);
        for i in 0..self.l { out.push(self.row_dot(ctx, i, &proj)); }
        out
    }

    pub fn apply_adj<C: Calc<V = V>>(&self, ctx: &mut C, v: &[V]) -> Vec<V> {
        let z = ctx.cst(0.0);
        let mut out = Vec::with_capacity(self.l);
        out.push(z);
        for i in 1..self.l {
            out.push(if self.adj[i - 1] { v[i - 1] } else { z });
        }
        out
    }

    pub fn roll<C: Calc<V = V>>(&self, _ctx: &mut C, v: &[V], d: usize) -> Vec<V> {
        (0..self.l).map(|i| v[(i + d) % self.l]).collect()
    }

    pub fn bytes(&self) -> Vec<u8> { self.y.iter().map(|&c| self.byte_of[c]).collect() }
}

fn finish_eff<C: Calc>(
    ctx: &mut C,
    rows: Vec<Vec<C::V>>,
    byte_of: Vec<u8>,
    adj: Vec<bool>,
    n_soft: usize,
) -> Eff<C::V> {
    let l = rows.len();
    let c = byte_of.len();
    let mut y = Vec::with_capacity(l);
    for r in &rows {
        let mut bi = 0usize;
        let mut bv = f64::NEG_INFINITY;
        for b in 0..c {
            let v = ctx.val(r[b]);
            if v > bv { bv = v; bi = b; }
        }
        y.push(bi);
    }
    let mut class_pos = vec![Vec::new(); c];
    for (i, &cls) in y.iter().enumerate() { class_pos[cls].push(i); }
    let class_count: Vec<usize> = class_pos.iter().map(|v| v.len()).collect();
    let mut cuts = vec![0usize; l + 1];
    for i in 0..l {
        cuts[i + 1] = cuts[i] + if i < adj.len() && !adj[i] { 1 } else { 0 };
    }
    Eff { l, c, n_soft, rows, y, byte_of, adj, class_pos, class_count, cuts }
}

impl<V: Copy> Eff<V> {
    /// E seul : incidence dure, n_soft = 0.
    pub fn hard<C: Calc<V = V>>(ctx: &mut C, eff: &[u8]) -> Self {
        assert!(eff.len() >= 2, "perceived.eff doit avoir >= 2 octets");
        let mut map = vec![usize::MAX; 256];
        let mut byte_of = Vec::new();
        for &b in eff {
            if map[b as usize] == usize::MAX { map[b as usize] = byte_of.len(); byte_of.push(b); }
        }
        let c = byte_of.len();
        let zero = ctx.cst(0.0);
        let one = ctx.cst(1.0);
        let mut rows = Vec::with_capacity(eff.len());
        for &b in eff {
            let mut r = vec![zero; c];
            r[map[b as usize]] = one;
            rows.push(r);
        }
        let adj = vec![true; eff.len() - 1];
        finish_eff(ctx, rows, byte_of, adj, 0)
    }

    /// (C13) Y ⊕ E. L'alphabet est FIXÉ à celui de E : Y n'émet que des classes
    /// de E, donc aucun réordonnancement d'indices. Les nœuds de H(Y⊕E) et H(E)
    /// correspondent par IDENTITÉ (classes, slots de span, latents).
    /// `head` : rangées douces |Y| x c. Coupure d'adjacence à la jointure.
    pub fn concat_soft<C: Calc<V = V>>(ctx: &mut C, head: &[Vec<V>], tail: &Self) -> Self {
        let ly = head.len();
        let mut rows = Vec::with_capacity(ly + tail.l);
        for r in head { assert_eq!(r.len(), tail.c); rows.push(r.clone()); }
        for r in &tail.rows { rows.push(r.clone()); }
        let mut adj = vec![true; rows.len().saturating_sub(1)];
        if ly > 0 && tail.l > 0 { adj[ly - 1] = false; }
        for (i, &a) in tail.adj.iter().enumerate() { if !a { adj[ly + i] = false; } }
        finish_eff(ctx, rows, tail.byte_of.clone(), adj, ly)
    }

    /// Référence verbatim Y := E, même alphabet, entièrement dure.
    pub fn concat_hard<C: Calc<V = V>>(ctx: &mut C, head_bytes: &[u8], tail: &Self) -> Self {
        let mut idx = vec![usize::MAX; 256];
        for (b, &v) in tail.byte_of.iter().enumerate() { idx[v as usize] = b; }
        let zero = ctx.cst(0.0);
        let one = ctx.cst(1.0);
        let mut head = Vec::with_capacity(head_bytes.len());
        for &b in head_bytes {
            let k = idx[b as usize];
            assert!(k != usize::MAX, "octet hors alphabet de E");
            let mut r = vec![zero; tail.c];
            r[k] = one;
            head.push(r);
        }
        Self::concat_soft(ctx, &head, tail)
    }
}

// ===========================================================================
// H : la cause sculptée
// ===========================================================================

#[derive(Clone)]
pub struct Cause<V> {
    pub m_e: usize,
    pub m_h: usize,
    pub unit_lens: Vec<usize>,
    pub p_start: Vec<Vec<V>>,
    pub p_end: Vec<Vec<V>>,
    /// k[m][n] = poids de l'arête dirigée n -> m. Non réciproque.
    pub k: Vec<Vec<V>>,
    /// biais des latents UNIQUEMENT. b_E = 0 structurellement.
    pub b_h: Vec<V>,
    /// régime du chercheur : sélection/projection, JAMAIS la TPM.
    pub z: Vec<Vec<V>>,
}

impl<V: Copy> Cause<V> {
    #[inline] pub fn m(&self) -> usize { self.m_e + self.m_h }
    #[inline] pub fn is_e(&self, m: usize) -> bool { m < self.m_e }
}

// ===========================================================================
// enveloppes
// ===========================================================================

pub struct Envelopes<V> {
    pub start: Vec<Vec<V>>,
    pub end: Vec<Vec<V>>,
    pub all: Vec<Vec<V>>,
    pub mass_end: Vec<V>,
    pub mass_all: Vec<V>,
    pub hist: Vec<Vec<V>>,
    pub len: Vec<V>,
    pub w_down: Vec<Vec<V>>,
    pub w_up: Vec<Vec<V>>,
}

fn norm_row<C: Calc>(ctx: &mut C, r: &mut [C::V]) {
    let mut s = ctx.cst(0.0);
    for &x in r.iter() { s = ctx.add(s, x); }
    let cs = ctx.cst(EPS);
    let sd = ctx.max2(s, cs);
    for x in r.iter_mut() { *x = ctx.div(*x, sd); }
}

pub fn envelopes<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff<C::V>,
    sup: &Support,
) -> Envelopes<C::V> {
    let m = cause.m();
    let me = cause.m_e;
    let l = eff.l;
    let zero = ctx.cst(0.0);

    let mut start = vec![vec![zero; l]; m];
    let mut end = vec![vec![zero; l]; m];
    let mut all = vec![vec![zero; l]; m];
    let mut len = vec![zero; m];

    for e in 0..me {
        start[e] = cause.p_start[e].clone();
        end[e] = cause.p_end[e].clone();
        let lm = cause.unit_lens[e].max(1);
        let inv = 1.0 / lm as f64;
        for i in 0..l {
            let mut acc = zero;
            for d in 0..lm {
                if i + d < l && eff.chain_ok(i, i + d) {
                    acc = ctx.add(acc, cause.p_end[e][i + d]);
                }
            }
            all[e][i] = ctx.scale(acc, inv);
        }
        len[e] = ctx.cst(lm as f64);
    }

    // --- propagation amortie des supports ancrés (C4) ---
    let mut w_down = vec![vec![zero; me]; m];
    let mut w_up = vec![vec![zero; me]; m];
    for e in 0..me {
        w_down[e][e] = ctx.cst(1.0);
        w_up[e][e] = ctx.cst(1.0);
    }
    let mut abs_k = vec![vec![zero; m]; m];
    for a in 0..m {
        for b in 0..m {
            if ctx.val(cause.k[a][b]) == 0.0 { continue; }
            abs_k[a][b] = ctx.abs(cause.k[a][b]);
        }
    }

    for _ in 0..HOP_ITERS {
        let mut nd = w_down.clone();
        let mut nu = w_up.clone();
        for h in me..m {
            let mut rd = vec![zero; me];
            let mut ru = vec![zero; me];
            // effets de h : cibles t avec K[t][h] != 0
            for &src in &sup.out_n[h] {
                let wd = ctx.scale(abs_k[src][h], HOP_DECAY);
                for e in 0..me {
                    let t = ctx.mul(wd, w_down[src][e]);
                    rd[e] = ctx.add(rd[e], t);
                }
            }
            // causes de h : sources s avec K[h][s] != 0
            for &src in &sup.in_n[h] {
                let wu = ctx.scale(abs_k[h][src], HOP_DECAY);
                for e in 0..me {
                    let t = ctx.mul(wu, w_up[src][e]);
                    ru[e] = ctx.add(ru[e], t);
                }
            }
            nd[h] = rd;
            nu[h] = ru;
        }
        w_down = nd;
        w_up = nu;
    }

    for h in me..m {
        norm_row(ctx, &mut w_down[h]);
        norm_row(ctx, &mut w_up[h]);

        // longueur héritée : calculée HORS de la boucle de position
        let mut sl = zero;
        for e in 0..me {
            let w = w_down[h][e];
            if ctx.val(w) < 1e-12 { continue; }
            let t = ctx.mul(w, len[e]);
            sl = ctx.add(sl, t);
        }
        len[h] = sl;

        for i in 0..l {
            let mut sa = zero;
            let mut se = zero;
            for e in 0..me {
                let w = w_down[h][e];
                if ctx.val(w) < 1e-12 { continue; }
                let a = ctx.mul(w, start[e][i]); sa = ctx.add(sa, a);
                let b = ctx.mul(w, end[e][i]);   se = ctx.add(se, b);
            }
            start[h][i] = sa;
            end[h][i] = se;
        }

        let lh = ctx.val(len[h]).round().max(1.0) as usize;
        let inv = 1.0 / lh as f64;
        for i in 0..l {
            let mut acc = zero;
            for d in 0..lh {
                if i + d < l && eff.chain_ok(i, i + d) {
                    acc = ctx.add(acc, end[h][i + d]);
                }
            }
            all[h][i] = ctx.scale(acc, inv);
        }
    }

    let mut mass_end = vec![zero; m];
    let mut mass_all = vec![zero; m];
    let mut hist = vec![vec![zero; eff.c]; m];

    for a in 0..m {
        let mut s = zero;
        for i in 0..l { s = ctx.add(s, end[a][i]); }
        mass_end[a] = s;

        let mut sa = zero;
        for i in 0..l { sa = ctx.add(sa, all[a][i]); }
        mass_all[a] = sa;

        // hist[a][b] = (Σ_i all[a][i] · rows[i][b]) / (sa + EPS)
        // Une seule passe sur i. `add_to_class` choisit le chemin dur ou doux.
        let mut acc = vec![zero; eff.c];
        for i in 0..l {
            eff.add_to_class(ctx, &mut acc, i, all[a][i]);
        }
        let cs = ctx.cst(EPS);
        let sd = ctx.max2(sa, cs);
        for b in 0..eff.c {
            hist[a][b] = ctx.div(acc[b], sd);
        }
    }

    Envelopes { start, end, all, mass_end, mass_all, hist, len, w_down, w_up }
}

/// Recouvrement lexical brut entre deux ancres (indépendant de K).
pub fn hist_overlap<C: Calc>(ctx: &C, env: &Envelopes<C::V>, a: usize, b: usize) -> f64 {
    let _ = ctx;
    let mut s = 0.0;
    for k in 0..env.hist[a].len() {
        s += ctx.val(env.hist[a][k]) * ctx.val(env.hist[b][k]);
    }
    s
}

// ===========================================================================
// vérité des arêtes
// ===========================================================================

pub struct Truth<V> {
    pub v_adj: Vec<Vec<V>>,
    pub v_eq: Vec<Vec<V>>,
    pub v_pos: Vec<Vec<V>>,
    pub hop: Vec<V>,
    pub tau: Vec<Vec<V>>,
}

type Triple<V> = (V, V, V);

/// Vérité BRUTE d'une paire (n -> m), calculée depuis les enveloppes seulement.
/// Ne dépend pas de K : c'est le réel de E, pas une opinion du chercheur.
fn pair_truth<C: Calc>(
    ctx: &mut C,
    eff: &Eff<C::V>,
    env: &Envelopes<C::V>,
    n: usize,
    t: usize,
    cache: &mut HashMap<(usize, usize), Triple<C::V>>,
) -> Triple<C::V> {
    if let Some(v) = cache.get(&(n, t)) { return *v; }
    let zero = ctx.cst(0.0);
    let shifted = eff.apply_adj(ctx, &env.end[n]);
    let cs = ctx.cst(EPS);
    let den = ctx.max2(env.mass_end[n], cs);
    let mut num = zero;
    for i in 0..eff.l {
        if ctx.val(shifted[i]) < 1e-14 { continue; }
        let p = ctx.mul(env.start[t][i], shifted[i]);
        num = ctx.add(num, p);
    }
    let a = ctx.div(num, den);
    let mut e = zero;
    for b in 0..eff.c {
        let p = ctx.mul(env.hist[n][b], env.hist[t][b]);
        e = ctx.add(e, p);
    }
    let pos = ctx.max2(a, e);
    let out = (a, e, pos);
    cache.insert((n, t), out);
    out
}

pub fn truth<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff<C::V>,
    env: &Envelopes<C::V>,
    sup: &Support,
) -> Truth<C::V> {
    let m = cause.m();
    let me = cause.m_e;
    let zero = ctx.cst(0.0);
    let one = ctx.cst(1.0);
    let mut cache: HashMap<(usize, usize), Triple<C::V>> = HashMap::new();

    let mut v_adj = vec![vec![zero; m]; m];
    let mut v_eq = vec![vec![zero; m]; m];
    let mut v_pos = vec![vec![zero; m]; m];

    for n in 0..m {
        for &t in &sup.out_n[n] {
            if t == n { continue; }
            let (a, e, p) = pair_truth(ctx, eff, env, n, t, &mut cache);
            v_adj[t][n] = a;
            v_eq[t][n] = e;
            v_pos[t][n] = p;
        }
    }

    // (C4) hop(h) : compatibilité relationnelle RÉELLE entre ancres amont et
    // aval de h. Calculée sur les paires effectivement reliées par h, depuis
    // pair_truth (brut) — jamais depuis v_pos restreint au support, qui serait
    // nul entre deux ancres sans arête directe et tuerait tout pont légitime.
    let mut hop = vec![one; m];
    for h in me..m {
        let mut num = zero;
        let mut den = zero;
        for &n in &sup.in_n[h] {
            if n >= me { continue; }
            let un = env.w_up[h][n];
            if ctx.val(un) < 1e-12 { continue; }
            for &t in &sup.out_n[h] {
                if t >= me || t == n { continue; }
                let wt = env.w_down[h][t];
                if ctx.val(wt) < 1e-12 { continue; }
                let (_, _, vp) = pair_truth(ctx, eff, env, n, t, &mut cache);
                let w = ctx.mul(un, wt);
                let v = ctx.mul(w, vp);
                num = ctx.add(num, v);
                den = ctx.add(den, w);
            }
        }
        hop[h] = if ctx.val(den) > 1e-12 { ctx.div(num, den) } else { zero };
    }

    let mut tau = vec![vec![zero; m]; m];
    for n in 0..m {
        for &t in &sup.out_n[n] {
            if t == n { continue; } // (C9)
            let kv = ctx.val(cause.k[t][n]);
            let base = if kv >= 0.0 { v_pos[t][n] } else { ctx.sub(one, v_pos[t][n]) };
            let mut v = base;
            if !cause.is_e(t) { v = ctx.min2(v, hop[t]); }
            if !cause.is_e(n) { v = ctx.min2(v, hop[n]); }
            tau[t][n] = v;
        }
    }

    Truth { v_adj, v_eq, v_pos, hop, tau }
}

/// 𝒱(S,E) = exp(-β Σ_{m≠n∈S} |K_mn| (1 - τ_mn)). Continu en K=0.
/// Toujours > 0 (clamp ±80 => 𝒱 >= 1.8e-35) : jamais le facteur nul du produit.
pub fn veracity_factor<C: Calc>(
    ctx: &mut C,
    tau_local: &[Vec<C::V>],
    k_eff: &[Vec<C::V>],
) -> C::V {
    let n = k_eff.len();
    let mut acc = ctx.cst(0.0);
    for t in 0..n {
        for nn in 0..n {
            if t == nn { continue; }              // (C9)
            let kv = k_eff[t][nn];
            if ctx.val(kv) == 0.0 { continue; }   // exact : zéros durs
            let av = ctx.abs(kv);
            let one = ctx.cst(1.0);
            let one_m_tau = ctx.sub(one, tau_local[t][nn]);
            let p = ctx.mul(av, one_m_tau);
            acc = ctx.add(acc, p);
        }
    }
    let scaled = ctx.scale(acc, BETA_VER);
    ctx.exp_neg(scaled)
}

// ===========================================================================
// observation
// ===========================================================================

pub struct Obs<V> {
    pub purity: Vec<V>,
    pub a_obs: Vec<V>,
    pub s_obs: Vec<bool>,
    pub rel_ok: Vec<V>,
    pub a_h: Vec<V>,
}

pub fn span_purity<C: Calc>(
    ctx: &mut C, eff: &Eff<C::V>, p_end_m: &[C::V], len_m: usize,
) -> (C::V, C::V) {
    let zero = ctx.cst(0.0);
    let one = ctx.cst(1.0);
    let lm = len_m.max(1);
    if lm > eff.l { return (zero, zero); }
    let mut ends = Vec::new();
    let mut mass = zero;
    for e in (lm - 1)..eff.l {
        let s = e + 1 - lm;
        if eff.chain_ok(s, e) { ends.push(e); mass = ctx.add(mass, p_end_m[e]); }
    }
    if ends.is_empty() || ctx.val(mass) < 1e-7 { return (zero, zero); }
    let cs = ctx.cst(EPS);
    let den = ctx.max2(mass, cs);
    let mut pur = one;
    for off in 0..lm {
        let mut q = vec![zero; eff.c];
        for &e in &ends {
            let w = p_end_m[e];
            if ctx.val(w) < 1e-14 { continue; }
            let bp = e + 1 - lm + off;
            eff.add_to_class(ctx, &mut q, bp, w);
        }
        let mut s2 = zero;
        for b in 0..eff.c {
            let qb = ctx.div(q[b], den);
            let sq = ctx.mul(qb, qb);
            s2 = ctx.add(s2, sq);
        }
        pur = ctx.mul(pur, s2);
    }
    let md = ctx.addc(mass, MASS_K);
    let gate = ctx.div(mass, md);
    (pur, gate)
}

/// (C5)+(C5b) fond latent : point fixe amorti de champ moyen de (K, b_h).
/// Sert UNIQUEMENT aux conditions de bord ; l'état évalué vient de la TPM.
pub fn latent_fixed_point<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    a_e: &[C::V],
    tau_temp: f64,
) -> Vec<C::V> {
    let me = cause.m_e;
    let mh = cause.m_h;
    let inv = 1.0 / tau_temp.max(1e-6);
    let mut a = vec![ctx.cst(0.5); mh];
    for _ in 0..MF_ITERS {
        let mut nxt = Vec::with_capacity(mh);
        for i in 0..mh {
            let mut acc = cause.b_h[i];
            for n in 0..me {
                let kv = cause.k[me + i][n];
                if ctx.val(kv) == 0.0 { continue; }
                let t = ctx.mul(kv, a_e[n]);
                acc = ctx.add(acc, t);
            }
            for j in 0..mh {
                let kv = cause.k[me + i][me + j];
                if ctx.val(kv) == 0.0 { continue; }
                let t = ctx.mul(kv, a[j]);
                acc = ctx.add(acc, t);
            }
            let scaled = ctx.scale(acc, inv);
            let target = ctx.sigmoid(scaled);
            let keep = ctx.scale(a[i], 1.0 - MF_DAMP);
            let upd = ctx.scale(target, MF_DAMP);
            nxt.push(ctx.add(keep, upd));
        }
        a = nxt;
    }
    a
}

pub fn observe<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff<C::V>,
    tr: &Truth<C::V>,
    tau_temp: f64,
    sup: &Support,
) -> Obs<C::V> {
    let me = cause.m_e;
    let mut purity = Vec::with_capacity(me);
    let mut a_obs = Vec::with_capacity(me);
    for e in 0..me {
        let (p, g) = span_purity(ctx, eff, &cause.p_end[e], cause.unit_lens[e]);
        purity.push(p);
        a_obs.push(ctx.mul(p, g));
    }
    let a_h = latent_fixed_point(ctx, cause, &a_obs, tau_temp);

    let zero = ctx.cst(0.0);
    let mut rel_ok = vec![zero; me];
    for t in 0..me {
        let mut best = zero;
        for &n in &sup.in_n[t] {
            if n == t { continue; }
            best = ctx.max2(best, tr.tau[t][n]);
        }
        rel_ok[t] = best;
    }
    // seuil DUR : aucun gradient ne traverse la sélection (assumé).
    let s_obs: Vec<bool> = (0..me)
        .map(|e| ctx.val(a_obs[e]) >= THETA_OBS && ctx.val(rel_ok[e]) >= THETA_REL)
        .collect();

    Obs { purity, a_obs, s_obs, rel_ok, a_h }
}

pub fn activations<C: Calc>(ctx: &mut C, obs: &Obs<C::V>, me: usize) -> Vec<C::V> {
    let _ = ctx;
    let mut a = obs.a_obs.clone();
    a.extend(obs.a_h.iter().copied());
    debug_assert_eq!(a.len(), me + obs.a_h.len());
    a
}

// ===========================================================================
// fourche par suffisance individuelle (ET vs OU)
// ===========================================================================

/// r_m^fork = max_{n≠n'} min(σ((K_mn a_n + b_m)/τ), σ((K_mn' a_n' + b_m)/τ)).
/// b_m = 0 sur V_E. Une porte ET ne déclenche pas ; deux causes suffisantes oui.
pub fn fork<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    a: &[C::V],
    tau_temp: f64,
) -> Vec<C::V> {
    let m = cause.m();
    let me = cause.m_e;
    let inv = 1.0 / tau_temp.max(1e-6);
    let mut out = Vec::with_capacity(m);
    for t in 0..m {
        let bias = if t < me { ctx.cst(0.0) } else { cause.b_h[t - me] };
        let mut suff = Vec::new();
        for n in 0..m {
            if n == t { continue; }
            let kv = cause.k[t][n];
            if ctx.val(kv) == 0.0 { continue; }
            let x = ctx.mul(kv, a[n]);
            let s = ctx.add(x, bias);
            let scaled = ctx.scale(s, inv);
            suff.push(ctx.sigmoid(scaled));
        }
        let mut best = ctx.cst(0.0);
        for i in 0..suff.len() {
            for j in (i + 1)..suff.len() {
                let mn = ctx.min2(suff[i], suff[j]);
                best = ctx.max2(best, mn);
            }
        }
        out.push(best);
    }
    out
}

// ===========================================================================
// R_rel : résidu relationnel global
// ===========================================================================

pub struct RelResidual<V> {
    pub r_rel: V,
    pub r_adj: V,
    pub r_eq: V,
    pub cov_adj: Vec<V>,
    pub cov_eq: Vec<V>,
    pub miss_e: Vec<V>,
}

pub fn relational_residual<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff<C::V>,
    env: &Envelopes<C::V>,
    tr: &Truth<C::V>,
) -> RelResidual<C::V> {
    let me = cause.m_e;
    let mh = cause.m_h;
    let m = cause.m();
    let l = eff.l;
    let zero = ctx.cst(0.0);
    let one = ctx.cst(1.0);
    let c0 = ctx.cst(0.05);

    // |K| pour la participation aux cycles (exactement nulle sur un graphe acyclique)
    let mut a_abs = vec![vec![zero; m]; m];
    for t in 0..m {
        for n in 0..m {
            a_abs[t][n] = ctx.abs(cause.k[t][n]);
        }
    }

    let mut paths: Vec<(usize, usize, C::V)> = Vec::new();

    // Direct n->t (K[t][n]>0) : crédité seulement si l'arête est sur un 2/3-cycle.
    for n in 0..me {
        for t in 0..me {
            if t == n { continue; }
            if ctx.val(cause.k[t][n]) <= 0.0 { continue; }
            let mut ret = a_abs[n][t]; // retour direct t->n
            for h in 0..mh {
                let hg = me + h;       // retour médié t->h->n
                let p = ctx.mul(a_abs[hg][t], a_abs[n][hg]);
                ret = ctx.add(ret, p);
            }
            let cyc = ctx.mul(a_abs[t][n], ret);
            let d = ctx.add(cyc, c0);
            let g = ctx.div(cyc, d);
            let s = ctx.mul(tr.tau[t][n], g);
            paths.push((n, t, s));
        }
    }

    // Médié n->h->t : crédité seulement si le chemin se referme (h->n, t->h, ou t->n).
    for h in 0..mh {
        let hg = me + h;
        for n in 0..me {
            if ctx.val(cause.k[hg][n]) == 0.0 { continue; }
            for t in 0..me {
                if t == n { continue; }
                if ctx.val(cause.k[t][hg]) <= 0.0 { continue; }
                let ct = ctx.add(a_abs[n][hg], a_abs[hg][t]);
                let closure = ctx.add(ct, a_abs[n][t]);
                let e1 = ctx.mul(a_abs[hg][n], a_abs[t][hg]);
                let cyc = ctx.mul(e1, closure);
                let d = ctx.add(cyc, c0);
                let g = ctx.div(cyc, d);
                let s1 = ctx.mul(tr.tau[hg][n], tr.tau[t][hg]);
                let ctt = ctx.mul(s1, tr.hop[hg]);
                let s = ctx.mul(ctt, g);
                paths.push((n, t, s));
            }
        }
    }

    let mut cov_adj = vec![zero; l];
    let mut n_adj = 0usize;
    for i in 0..l.saturating_sub(1) {
        if !eff.adj[i] { continue; }
        n_adj += 1;
        let mut best = zero;
        for (n, t, s) in &paths {
            let a = ctx.mul(env.end[*n][i], env.start[*t][i + 1]);
            let v = ctx.mul(a, *s);
            best = ctx.max2(best, v);
        }
        cov_adj[i] = ctx.min2(best, one);
    }
    let mut sum_adj = zero;
    for i in 0..l.saturating_sub(1) {
        if eff.adj[i] { sum_adj = ctx.add(sum_adj, cov_adj[i]); }
    }
    let r_adj = if n_adj > 0 {
        let mean_adj = ctx.scale(sum_adj, 1.0 / n_adj as f64);
        ctx.sub(one, mean_adj)
    } else { zero };

    let mut cov_eq = vec![zero; l];
    let mut wsum = 0.0f64;
    let mut wvec = vec![0.0f64; l];
    for i in 0..l {
        let f = eff.class_count[eff.y[i]];
        if f > 1 { wvec[i] = 1.0 / (f - 1) as f64; wsum += wvec[i]; }
    }
    if wsum > 0.0 {
        for i in 0..l {
            if wvec[i] == 0.0 { continue; }
            let cls = eff.y[i];
            let mut best = zero;
            for (n, t, s) in &paths {
                let a = ctx.mul(env.all[*n][i], env.hist[*t][cls]);
                let v = ctx.mul(a, *s);
                best = ctx.max2(best, v);
            }
            cov_eq[i] = ctx.min2(best, one);
        }
    }
    let mut sum_eq = zero;
    for i in 0..l {
        if wvec[i] > 0.0 {
            let term = ctx.scale(cov_eq[i], wvec[i]);
            sum_eq = ctx.add(sum_eq, term);
        }
    }
    let r_eq = if wsum > 0.0 {
        let mean_eq = ctx.scale(sum_eq, 1.0 / wsum);
        ctx.sub(one, mean_eq)
    } else { zero };

    let sum_rel = ctx.add(r_adj, r_eq);
    let r_rel = ctx.scale(sum_rel, 0.5);

    let mut miss_e = vec![one; me];
    for e in 0..me {
        let mut num = zero;
        for i in 0..l {
            let cv = ctx.max2(cov_adj[i], cov_eq[i]);
            let t = ctx.mul(env.all[e][i], cv);
            num = ctx.add(num, t);
        }
        let cs = ctx.cst(EPS);
        let md = ctx.max2(env.mass_all[e], cs);
        let cov = ctx.div(num, md);
        miss_e[e] = ctx.sub(one, cov);
    }

    RelResidual { r_rel, r_adj, r_eq, cov_adj, cov_eq, miss_e }
}