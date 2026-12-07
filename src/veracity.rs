//! Le réel de E (ancrage figé), la cause sculptée H, et la vérité des arêtes.
//!
//! ICI : v_adj, v_eq, enveloppes V_H, hop multi-saut, tau_mn, V(S,E),
//!       pureté / a_obs / s_obs, fourche par suffisance individuelle, R_rel.
//!
//! VERROUS STRUCTURELS (pas des pénalités) :
//!   - `Cause` ne stocke aucun biais pour V_E  => b_E = 0 par construction.
//!   - `Cause` ne stocke aucun état latent libre => l'état évalué vient de la TPM.
//!   - `z` (régime du chercheur) n'entre JAMAIS dans la TPM : sélection/projection only.
//!
//! CONVENTIONS (C4)(C5)(C8)(C9) documentées en tête de session.

use crate::calc::Calc;

pub const EPS: f64 = 1e-9;

/// (C4) amortissement de la propagation d'enveloppe / d'ancrage transitive.
pub const HOP_DECAY: f64 = 0.5;
pub const HOP_ITERS: usize = 24;
/// (C5) itérations de champ moyen sur le fond latent.
pub const MF_ITERS: usize = 32;
/// porte de masse d'ancrage (un nœud sans masse n'existe pas sur E).
pub const MASS_K: f64 = 0.15;
/// seuils durs de l'observation (aucun gradient ne les traverse — assumé).
pub const THETA_OBS: f64 = 0.50;
pub const THETA_REL: f64 = 0.50;
/// sévérité de la véracité.
pub const BETA_VER: f64 = 0.50;
/// en dessous, une arête est considérée absente (parcimonie top-k du chercheur).
pub const EDGE_MIN: f64 = 1e-6;

// ===========================================================================
// E : graphe d'ancrage figé (égalité + adjacence, rien d'autre)
// ===========================================================================

pub struct Eff {
    pub l: usize,
    pub c: usize,
    pub y: Vec<usize>,
    pub byte_of: Vec<u8>,
    /// adj[i] = le lien i -> i+1 est réel (faux à la coupure Y|E).
    pub adj: Vec<bool>,
    pub class_pos: Vec<Vec<usize>>,
    pub class_count: Vec<usize>,
    /// prefix[i] = nombre de coupures strictement avant i (chaîne valide en O(1)).
    pub cuts: Vec<usize>,
}

impl Eff {
    pub fn from_bytes(eff: &[u8]) -> Self {
        assert!(eff.len() >= 2, "perceived.eff doit avoir >= 2 octets");
        let mut map = vec![usize::MAX; 256];
        let mut y = Vec::with_capacity(eff.len());
        let mut byte_of = Vec::new();
        for &b in eff {
            if map[b as usize] == usize::MAX {
                map[b as usize] = byte_of.len();
                byte_of.push(b);
            }
            y.push(map[b as usize]);
        }
        let c = byte_of.len();
        let adj = vec![true; eff.len() - 1];
        Self::finish(y, c, byte_of, adj)
    }

    /// Y ⊕ E avec coupure d'adjacence entre le dernier octet de Y et le premier de E.
    pub fn concat_with_cut(y_head: &[usize], tail: &Eff) -> Self {
        let mut y = y_head.to_vec();
        y.extend_from_slice(&tail.y);
        let mut adj = vec![true; y.len().saturating_sub(1)];
        if !y_head.is_empty() && tail.l > 0 {
            adj[y_head.len() - 1] = false;
        }
        for (i, &a) in tail.adj.iter().enumerate() {
            if !a { adj[y_head.len() + i] = false; }
        }
        Self::finish(y, tail.c, tail.byte_of.clone(), adj)
    }

    fn finish(y: Vec<usize>, c: usize, byte_of: Vec<u8>, adj: Vec<bool>) -> Self {
        let l = y.len();
        let mut class_pos = vec![Vec::new(); c];
        for (i, &cls) in y.iter().enumerate() { class_pos[cls].push(i); }
        let class_count: Vec<usize> = class_pos.iter().map(|v| v.len()).collect();
        let mut cuts = vec![0usize; l + 1];
        for i in 0..l {
            cuts[i + 1] = cuts[i] + if i < adj.len() && !adj[i] { 1 } else { 0 };
        }
        Eff { l, c, y, byte_of, adj, class_pos, class_count, cuts }
    }

    /// chaîne d'adjacence intacte de a à b inclus (a <= b).
    #[inline]
    pub fn chain_ok(&self, a: usize, b: usize) -> bool {
        if b >= self.l || a > b { return false; }
        self.cuts[b] == self.cuts[a]
    }

    /// A_eq v = B (Bᵀ v), en O(L). Aucune identité d'octet ne touche un poids.
    pub fn apply_eq<C: Calc>(&self, ctx: &mut C, v: &[C::V]) -> Vec<C::V> {
        let mut proj = Vec::with_capacity(self.c);
        for pos in &self.class_pos {
            let mut acc = ctx.cst(0.0);
            for &i in pos { acc = ctx.add(acc, v[i]); }
            proj.push(acc);
        }
        (0..self.l).map(|i| proj[self.y[i]]).collect()
    }

    /// (A_adj v)[i] = v[i-1] si le lien est réel.
    pub fn apply_adj<C: Calc>(&self, ctx: &mut C, v: &[C::V]) -> Vec<C::V> {
        let z = ctx.cst(0.0);
        let mut out = Vec::with_capacity(self.l);
        out.push(z);
        for i in 1..self.l {
            out.push(if self.adj[i - 1] { v[i - 1] } else { z });
        }
        out
    }

    /// décalage arrière de g : out[i] = v[i+g] si la chaîne i..i+g est intacte.
    pub fn shift_back<C: Calc>(&self, ctx: &mut C, v: &[C::V], g: usize) -> Vec<C::V> {
        let z = ctx.cst(0.0);
        (0..self.l)
            .map(|i| if i + g < self.l && self.chain_ok(i, i + g) { v[i + g] } else { z })
            .collect()
    }

    /// translation circulaire (utilisée par T_dep et par le seed de fenêtre).
    pub fn roll<C: Calc>(&self, ctx: &mut C, v: &[C::V], d: usize) -> Vec<C::V> {
        let _ = ctx;
        (0..self.l).map(|i| v[(i + d) % self.l]).collect()
    }
}

// ===========================================================================
// H : la cause sculptée
// ===========================================================================

pub struct Cause<V> {
    pub m_e: usize,
    pub m_h: usize,
    /// longueur de span de chaque nœud ancré (1 pour un octet).
    pub unit_lens: Vec<usize>,
    pub p_start: Vec<Vec<V>>, // m_e x L
    pub p_end: Vec<Vec<V>>,   // m_e x L
    /// k[m][n] = poids de l'arête dirigée n -> m. Non réciproque.
    pub k: Vec<Vec<V>>,       // M x M
    /// biais des latents UNIQUEMENT. b_E = 0 structurellement.
    pub b_h: Vec<V>,          // m_h
    /// régime du chercheur : sélection de fenêtres et projection, JAMAIS la TPM.
    pub z: Vec<Vec<V>>,       // M x d
}

impl<V: Copy> Cause<V> {
    #[inline] pub fn m(&self) -> usize { self.m_e + self.m_h }
    #[inline] pub fn is_e(&self, m: usize) -> bool { m < self.m_e }
}

// ===========================================================================
// enveloppes (E : propres ; H : héritées de leurs effets ancrés)
// ===========================================================================

pub struct Envelopes<V> {
    pub start: Vec<Vec<V>>, // M x L
    pub end: Vec<Vec<V>>,   // M x L
    pub all: Vec<Vec<V>>,   // M x L (couverture de span, normalisée en masse)
    pub mass_end: Vec<V>,   // M
    pub mass_all: Vec<V>,   // M
    pub hist: Vec<Vec<V>>,  // M x C, histogramme d'octets normalisé
    pub len: Vec<V>,        // M, longueur de span attendue
    /// support ancré aval (M x m_e) et amont (M x m_e), lignes normalisées.
    pub w_down: Vec<Vec<V>>,
    pub w_up: Vec<Vec<V>>,
}

fn norm_row<C: Calc>(ctx: &mut C, r: &mut [C::V]) -> C::V {
    let mut s = ctx.cst(0.0);
    for &x in r.iter() { s = ctx.add(s, x); }
    let sd = ctx.addc(s, EPS);
    for x in r.iter_mut() { *x = ctx.div(*x, sd); }
    s
}

pub fn envelopes<C: Calc>(ctx: &mut C, cause: &Cause<C::V>, eff: &Eff) -> Envelopes<C::V> {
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
        // couverture : all[i] = (1/lm) * sum_{d=0..lm-1} end[i+d]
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
    // w_down[h] : quels nœuds ancrés sont atteints en descendant depuis h (effets).
    // w_up[h]   : quels nœuds ancrés alimentent h en remontant (causes).
    let mut w_down = vec![vec![zero; me]; m];
    let mut w_up = vec![vec![zero; me]; m];
    for e in 0..me {
        w_down[e][e] = ctx.cst(1.0);
        w_up[e][e] = ctx.cst(1.0);
    }
    let mut abs_k = vec![vec![zero; m]; m];
    for a in 0..m { for b in 0..m {
        let v = cause.k[a][b];
        abs_k[a][b] = if ctx.val(v) >= 0.0 { v } else { ctx.neg(v) };
    }}

    for _ in 0..HOP_ITERS {
        let mut nd = w_down.clone();
        let mut nu = w_up.clone();
        for h in me..m {
            let mut rd = vec![zero; me];
            let mut ru = vec![zero; me];
            for src in 0..m {
                // effets de h : cibles t avec k[t][h] != 0
                let wd = ctx.scale(abs_k[src][h], HOP_DECAY);
                if ctx.val(wd) > 1e-12 {
                    for e in 0..me {
                        let t = ctx.mul(wd, w_down[src][e]);
                        rd[e] = ctx.add(rd[e], t);
                    }
                }
                // causes de h : sources s avec k[h][s] != 0
                let wu = ctx.scale(abs_k[h][src], HOP_DECAY);
                if ctx.val(wu) > 1e-12 {
                    for e in 0..me {
                        let t = ctx.mul(wu, w_up[src][e]);
                        ru[e] = ctx.add(ru[e], t);
                    }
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
        for i in 0..l {
            let mut sa = zero; let mut se = zero; let mut sl = zero;
            for e in 0..me {
                let w = w_down[h][e];
                if ctx.val(w) < 1e-12 { continue; }
                let a = ctx.mul(w, start[e][i]); sa = ctx.add(sa, a);
                let b = ctx.mul(w, end[e][i]);   se = ctx.add(se, b);
            }
            start[h][i] = sa;
            end[h][i] = se;
            for e in 0..me {
                let w = w_down[h][e];
                if ctx.val(w) < 1e-12 { continue; }
                let t = ctx.mul(w, len[e]); sl = ctx.add(sl, t);
            }
            len[h] = sl;
        }
        // couverture de span du latent : convolution de son enveloppe end avec sa longueur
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
        for (cls, pos) in eff.class_pos.iter().enumerate() {
            let mut acc = zero;
            for &i in pos { acc = ctx.add(acc, all[a][i]); }
            hist[a][cls] = ctx.div(acc, ctx.addc(sa, EPS));
        }
    }

    Envelopes { start, end, all, mass_end, mass_all, hist, len, w_down, w_up }
}

// ===========================================================================
// vérité des arêtes
// ===========================================================================

pub struct Truth<V> {
    pub v_adj: Vec<Vec<V>>, // M x M, [m][n] = n -> m
    pub v_eq: Vec<Vec<V>>,
    pub v_pos: Vec<Vec<V>>,
    /// (C4) cohérence multi-saut des latents (0 pour un nœud ancré : non utilisé).
    pub hop: Vec<V>,
    pub tau: Vec<Vec<V>>,   // M x M
}

pub fn truth<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff,
    env: &Envelopes<C::V>,
) -> Truth<C::V> {
    let m = cause.m();
    let me = cause.m_e;
    let zero = ctx.cst(0.0);
    let one = ctx.cst(1.0);

    let mut v_adj = vec![vec![zero; m]; m];
    let mut v_eq = vec![vec![zero; m]; m];
    let mut v_pos = vec![vec![zero; m]; m];

    for n in 0..m {
        let shifted = eff.apply_adj(ctx, &env.end[n]);
        let den = ctx.addc(env.mass_end[n], EPS);
        for t in 0..m {
            // v_adj(n->t) = (P_t^start)ᵀ A_adj P_n^end / ||P_n^end||_1
            let mut num = zero;
            for i in 0..eff.l {
                if ctx.val(shifted[i]) < 1e-14 { continue; }
                let p = ctx.mul(env.start[t][i], shifted[i]);
                num = ctx.add(num, p);
            }
            let a = ctx.div(num, den);
            // v_eq(n->t) = Σ_b q_n(b) q_t(b)
            let mut e = zero;
            for b in 0..eff.c {
                let p = ctx.mul(env.hist[n][b], env.hist[t][b]);
                e = ctx.add(e, p);
            }
            v_adj[t][n] = a;
            v_eq[t][n] = e;
            v_pos[t][n] = if ctx.val(a) >= ctx.val(e) { a } else { e };
        }
    }

    // (C4) hop(h) = compatibilité relationnelle réelle moyenne entre
    // les ancres amont et aval de h. Un pont factice entre régions sans
    // relation (ni adjacence ni égalité) donne hop = 0.
    let mut hop = vec![one; m];
    for h in me..m {
        let mut num = zero;
        let mut den = zero;
        for n in 0..me {
            let un = env.w_up[h][n];
            if ctx.val(un) < 1e-12 { continue; }
            for t in 0..me {
                let wt = env.w_down[h][t];
                if ctx.val(wt) < 1e-12 { continue; }
                let w = ctx.mul(un, wt);
                let v = ctx.mul(w, v_pos[t][n]);
                num = ctx.add(num, v);
                den = ctx.add(den, w);
            }
        }
        hop[h] = if ctx.val(den) > 1e-12 { ctx.div(num, den) } else { zero };
    }

    let mut tau = vec![vec![zero; m]; m];
    for n in 0..m {
        for t in 0..m {
            if t == n { continue; } // (C9)
            let kv = ctx.val(cause.k[t][n]);
            let base = if kv >= 0.0 { v_pos[t][n] } else { ctx.sub(one, v_pos[t][n]) };
            let mut v = base;
            if !cause.is_e(t) {
                v = if ctx.val(v) <= ctx.val(hop[t]) { v } else { hop[t] };
            }
            if !cause.is_e(n) {
                v = if ctx.val(v) <= ctx.val(hop[n]) { v } else { hop[n] };
            }
            tau[t][n] = v;
        }
    }

    Truth { v_adj, v_eq, v_pos, hop, tau }
}

/// 𝒱(S,E) = exp(-β_ver Σ_{m≠n ∈ S} |K_mn| (1 - τ_mn)).
/// Continu en K=0 (le facteur |K| annule la discontinuité de signe).
pub fn veracity_factor<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    tr: &Truth<C::V>,
    nodes: &[usize],
    k_eff: &[Vec<C::V>], // |S| x |S|, arêtes après transformation
) -> C::V {
    let mut acc = ctx.cst(0.0);
    for (a, &t) in nodes.iter().enumerate() {
        for (b, &n) in nodes.iter().enumerate() {
            if a == b { continue; } // (C9)
            let kv = k_eff[a][b];
            let av = if ctx.val(kv) >= 0.0 { kv } else { ctx.neg(kv) };
            if ctx.val(av) < EDGE_MIN { continue; }
            let one_m_tau = ctx.sub(ctx.cst(1.0), tr.tau[t][n]);
            let p = ctx.mul(av, one_m_tau);
            acc = ctx.add(acc, p);
        }
    }
    // exp(-β x) implémenté via la tape : on passe par scale + exp disponible.
    ctx.exp_neg(ctx.scale(acc, BETA_VER))
}

// ===========================================================================
// observation : pureté, a_obs, s_obs
// ===========================================================================

pub struct Obs<V> {
    pub purity: Vec<V>,   // m_e
    pub a_obs: Vec<V>,    // m_e, continu
    pub s_obs: Vec<bool>, // m_e, seuil dur (aucun gradient ne le traverse)
    pub rel_ok: Vec<V>,   // m_e, meilleure véracité entrante
    pub a_h: Vec<V>,      // m_h, (C5) point fixe de champ moyen de la TPM
}

/// pureté multi-octets : Π_off Σ_b q_off(b)², q_off = histogramme à l'offset off.
pub fn span_purity<C: Calc>(
    ctx: &mut C,
    eff: &Eff,
    p_end_m: &[C::V],
    len_m: usize,
) -> (C::V, C::V) {
    let zero = ctx.cst(0.0);
    let lm = len_m.max(1);
    if lm > eff.l { return (zero, zero); }
    let mut ends = Vec::new();
    let mut mass = zero;
    for e in (lm - 1)..eff.l {
        let s = e + 1 - lm;
        if eff.chain_ok(s, e) {
            ends.push(e);
            mass = ctx.add(mass, p_end_m[e]);
        }
    }
    if ends.is_empty() || ctx.val(mass) < 1e-7 { return (zero, zero); }
    let den = ctx.addc(mass, EPS);
    let mut pur = ctx.cst(1.0);
    for off in 0..lm {
        let mut q = vec![zero; eff.c];
        for &e in &ends {
            let bp = e + 1 - lm + off;
            let w = p_end_m[e];
            if ctx.val(w) < 1e-14 { continue; }
            let cls = eff.y[bp];
            q[cls] = ctx.add(q[cls], w);
        }
        let mut s2 = zero;
        for b in 0..eff.c {
            let qb = ctx.div(q[b], den);
            s2 = ctx.add(s2, ctx.mul(qb, qb));
        }
        pur = ctx.mul(pur, s2);
    }
    let gate = ctx.div(mass, ctx.addc(mass, MASS_K));
    (pur, gate)
}

/// (C5) fond latent : point fixe de champ moyen de la TPM (K, b_h), zéro paramètre.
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
                let t = ctx.mul(cause.k[me + i][n], a_e[n]);
                acc = ctx.add(acc, t);
            }
            for j in 0..mh {
                let t = ctx.mul(cause.k[me + i][me + j], a[j]);
                acc = ctx.add(acc, t);
            }
            nxt.push(ctx.sigmoid(ctx.scale(acc, inv)));
        }
        a = nxt;
    }
    a
}

pub fn observe<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff,
    tr: &Truth<C::V>,
    tau_temp: f64,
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
        for n in 0..cause.m() {
            if n == t { continue; }
            if ctx.val(cause.k[t][n]).abs() < EDGE_MIN { continue; }
            let v = tr.tau[t][n];
            if ctx.val(v) > ctx.val(best) { best = v; }
        }
        rel_ok[t] = best;
    }
    let s_obs: Vec<bool> = (0..me)
        .map(|e| ctx.val(a_obs[e]) >= THETA_OBS && ctx.val(rel_ok[e]) >= THETA_REL)
        .collect();

    Obs { purity, a_obs, s_obs, rel_ok, a_h }
}

/// activation continue de chaque nœud (E : observée ; H : champ moyen).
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

/// r_m^fork = max_{n≠n'} min(σ(K_mn a_n / τ), σ(K_mn' a_n' / τ)), b_E = 0.
/// Une porte ET (synergie) ne déclenche pas ; deux causes suffisantes oui.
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
            if ctx.val(kv).abs() < EDGE_MIN { continue; }
            let x = ctx.mul(kv, a[n]);
            suff.push(ctx.sigmoid(ctx.scale(ctx.add(x, bias), inv)));
        }
        let mut best = ctx.cst(0.0);
        for i in 0..suff.len() {
            for j in (i + 1)..suff.len() {
                let mn = if ctx.val(suff[i]) <= ctx.val(suff[j]) { suff[i] } else { suff[j] };
                if ctx.val(mn) > ctx.val(best) { best = mn; }
            }
        }
        out.push(best);
    }
    out
}

// ===========================================================================
// R_rel : résidu relationnel global (calcul par relation, pas positionnel)
// ===========================================================================

pub struct RelResidual<V> {
    pub r_rel: V,
    pub r_adj: V,
    pub r_eq: V,
    pub cov_adj: Vec<V>,  // L
    pub cov_eq: Vec<V>,   // L
    pub miss_e: Vec<V>,   // m_e, pour le biaisage des fenêtres
}

/// Une arête (n->m) explique une relation ssi elle est POSITIVE et VRAIE.
/// Directe (K_EE) ou médiée par un latent (n->h->m), avec force τ·τ·hop.
pub fn relational_residual<C: Calc>(
    ctx: &mut C,
    cause: &Cause<C::V>,
    eff: &Eff,
    env: &Envelopes<C::V>,
    tr: &Truth<C::V>,
) -> RelResidual<C::V> {
    let me = cause.m_e;
    let mh = cause.m_h;
    let l = eff.l;
    let zero = ctx.cst(0.0);
    let one = ctx.cst(1.0);

    // chemins porteurs : (src ancré, dst ancré, force ∈ [0,1])
    let mut paths: Vec<(usize, usize, C::V)> = Vec::new();
    for n in 0..me {
        for t in 0..me {
            if t == n { continue; }
            let k = cause.k[t][n];
            if ctx.val(k) <= EDGE_MIN { continue; } // seules les arêtes positives affirment
            paths.push((n, t, tr.tau[t][n]));
        }
    }
    for h in 0..mh {
        let hg = me + h;
        for n in 0..me {
            let k1 = cause.k[hg][n];
            if ctx.val(k1).abs() <= EDGE_MIN { continue; }
            for t in 0..me {
                if t == n { continue; }
                let k2 = cause.k[t][hg];
                if ctx.val(k2) <= EDGE_MIN { continue; }
                let s1 = ctx.mul(tr.tau[hg][n], tr.tau[t][hg]);
                let s = ctx.mul(s1, tr.hop[hg]);
                paths.push((n, t, s));
            }
        }
    }

    // --- canal adjacence ---
    let mut cov_adj = vec![zero; l];
    let mut n_adj = 0usize;
    for i in 0..l.saturating_sub(1) {
        if !eff.adj[i] { continue; }
        n_adj += 1;
        let mut best = zero;
        for (n, t, s) in &paths {
            let a = ctx.mul(env.end[*n][i], env.start[*t][i + 1]);
            let v = ctx.mul(a, *s);
            if ctx.val(v) > ctx.val(best) { best = v; }
        }
        cov_adj[i] = if ctx.val(best) <= ctx.val(one) { best } else { one };
    }
    let mut sum_adj = zero;
    for i in 0..l.saturating_sub(1) {
        if eff.adj[i] { sum_adj = ctx.add(sum_adj, cov_adj[i]); }
    }
    let r_adj = if n_adj > 0 {
        ctx.sub(one, ctx.scale(sum_adj, 1.0 / n_adj as f64))
    } else { zero };

    // --- canal égalité (C8) : pondération 1/(freq-1) par classe récurrente ---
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
                if ctx.val(v) > ctx.val(best) { best = v; }
            }
            cov_eq[i] = if ctx.val(best) <= ctx.val(one) { best } else { one };
        }
    }
    let mut sum_eq = zero;
    for i in 0..l {
        if wvec[i] > 0.0 { sum_eq = ctx.add(sum_eq, ctx.scale(cov_eq[i], wvec[i])); }
    }
    let r_eq = if wsum > 0.0 {
        ctx.sub(one, ctx.scale(sum_eq, 1.0 / wsum))
    } else { zero };

    let r_rel = ctx.scale(ctx.add(r_adj, r_eq), 0.5);

    // --- résidu par nœud ancré (biaisage des fenêtres, ferme la chambre noire) ---
    let mut miss_e = vec![one; me];
    for e in 0..me {
        let mut num = zero;
        for i in 0..l {
            let cv = if ctx.val(cov_adj[i]) >= ctx.val(cov_eq[i]) { cov_adj[i] } else { cov_eq[i] };
            let t = ctx.mul(env.all[e][i], cv);
            num = ctx.add(num, t);
        }
        let cov = ctx.div(num, ctx.addc(env.mass_all[e], EPS));
        miss_e[e] = ctx.sub(one, cov);
    }

    RelResidual { r_rel, r_adj, r_eq, cov_adj, cov_eq, miss_e }
}