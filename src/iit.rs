use std::collections::HashMap;

use crate::calc::Calc;

pub const MAX_N: usize = 10;
const EPS: f64 = 1e-15;

// ---------------------------------------------------------------------------
// utilitaires de bits
// ---------------------------------------------------------------------------

#[inline]
pub fn bit(s: usize, i: usize) -> usize { (s >> i) & 1 }

#[inline]
fn bits_of(mask: usize, n: usize) -> Vec<usize> {
    (0..n).filter(|&i| (mask >> i) & 1 == 1).collect()
}

#[inline]
fn compress(s: usize, bits: &[usize]) -> usize {
    let mut r = 0usize;
    for (k, &b) in bits.iter().enumerate() {
        if (s >> b) & 1 == 1 { r |= 1 << k; }
    }
    r
}

#[inline]
fn expand(x: usize, bits: &[usize]) -> usize {
    let mut r = 0usize;
    for (k, &b) in bits.iter().enumerate() {
        if (x >> k) & 1 == 1 { r |= 1 << b; }
    }
    r
}

// ---------------------------------------------------------------------------
// système binaire
// ---------------------------------------------------------------------------

/// K[i][j] est le poids de l'arête dirigée j -> i (convention du doc (b)).
#[derive(Clone)]
pub struct BinSys<V> {
    pub n: usize,
    pub k: Vec<Vec<V>>,
    pub b: Vec<V>,
    pub tau: f64,
}

/// Tenseur état -> probabilité de chaque nœud à t+1. p[s][i] = p(s'_i=1 | s).
pub struct P1<V> {
    pub n: usize,
    pub ns: usize,
    pub p: Vec<Vec<V>>,
}

pub fn build_p1<C: Calc>(ctx: &mut C, sys: &BinSys<C::V>) -> P1<C::V> {
    let n = sys.n;
    let ns = 1usize << n;
    let inv_tau = 1.0 / sys.tau.max(1e-6);

    // Incrémental sur le bit de poids faible : 2^n * n additions au lieu de 2^n * n^2.
    let mut logits: Vec<Vec<C::V>> = Vec::with_capacity(ns);
    logits.push(sys.b.clone());
    for s in 1..ns {
        let lb = s & s.wrapping_neg();
        let j = lb.trailing_zeros() as usize;
        let prev = s ^ lb;
        let mut row = Vec::with_capacity(n);
        for i in 0..n {
            let v = ctx.add(logits[prev][i], sys.k[i][j]);
            row.push(v);
        }
        logits.push(row);
    }

    let mut p: Vec<Vec<C::V>> = Vec::with_capacity(ns);
    for s in 0..ns {
        let mut row = Vec::with_capacity(n);
        for i in 0..n {
            let l = ctx.scale(logits[s][i], inv_tau);
            row.push(ctx.sigmoid(l));
        }
        p.push(row);
    }
    P1 { n, ns, p }
}

/// p(s'|s) = prod_i (bit(s',i) ? p1[s][i] : 1-p1[s][i]).
fn state_prob<C: Calc>(ctx: &mut C, p1: &P1<C::V>, s: usize, sp: usize) -> C::V {
    let one = ctx.cst(1.0);
    let mut acc = one;
    for i in 0..p1.n {
        let f = if bit(sp, i) == 1 { p1.p[s][i] } else { ctx.sub(one, p1.p[s][i]) };
        acc = ctx.mul(acc, f);
    }
    acc
}

/// Marginal d'effet non contraint p_e(s') = 2^-n sum_s p(s'|s), pour tout s'.
/// Expansion produit : ~3 * 4^n opérations, aucun tenseur 2^n x 2^n matérialisé.
fn pe_unconstrained<C: Calc>(ctx: &mut C, p1: &P1<C::V>) -> Vec<C::V> {
    let n = p1.n;
    let ns = p1.ns;
    let one = ctx.cst(1.0);
    let zero = ctx.cst(0.0);
    let mut acc = vec![zero; ns];
    let mut cur: Vec<C::V> = Vec::with_capacity(ns);
    let mut nxt: Vec<C::V> = Vec::with_capacity(ns);

    for s in 0..ns {
        cur.clear();
        cur.push(one);
        for i in 0..n {
            let len = cur.len();
            let p = p1.p[s][i];
            let q = ctx.sub(one, p);
            nxt.clear();
            nxt.resize(2 * len, zero);
            for t in 0..len {
                let a = ctx.mul(cur[t], q);
                let b = ctx.mul(cur[t], p);
                nxt[t] = a;
                nxt[t + len] = b;
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        for t in 0..ns {
            acc[t] = ctx.add(acc[t], cur[t]);
        }
    }
    let inv = 1.0 / ns as f64;
    for t in 0..ns { acc[t] = ctx.scale(acc[t], inv); }
    acc
}

// ---------------------------------------------------------------------------
// coupures directionnelles
// ---------------------------------------------------------------------------

/// Tables de marginalisation causale pour une bipartition non ordonnée (A,B).
/// q_b[loc_i][s_A] : nœud i in B privé des entrées de A (bruit maximal sur A).
/// q_a[loc_i][s_B] : nœud i in A privé des entrées de B.
struct CutTables<V> {
    a_bits: Vec<usize>,
    b_bits: Vec<usize>,
    q_a: Vec<Vec<V>>,
    q_b: Vec<Vec<V>>,
}

fn build_cut_tables<C: Calc>(ctx: &mut C, p1: &P1<C::V>, a_mask: usize) -> CutTables<C::V> {
    let n = p1.n;
    let full = (1usize << n) - 1;
    let b_mask = full ^ a_mask;
    let a_bits = bits_of(a_mask, n);
    let b_bits = bits_of(b_mask, n);
    let na = a_bits.len();
    let nb = b_bits.len();
    let n_sa = 1usize << na;
    let n_sb = 1usize << nb;
    let inv_a = 1.0 / n_sa as f64;
    let inv_b = 1.0 / n_sb as f64;
    let zero = ctx.cst(0.0);

    // B privé de A : pour chaque s_B, moyenne sur s_A.
    let mut q_b: Vec<Vec<C::V>> = vec![vec![zero; n_sb]; nb];
    for sb in 0..n_sb {
        let base_b = expand(sb, &b_bits);
        for sa in 0..n_sa {
            let st = base_b | expand(sa, &a_bits);
            for (li, &gi) in b_bits.iter().enumerate() {
                let v = ctx.add(q_b[li][sb], p1.p[st][gi]);
                q_b[li][sb] = v;
            }
        }
    }
    for li in 0..nb {
        for sb in 0..n_sb { q_b[li][sb] = ctx.scale(q_b[li][sb], inv_a); }
    }

    // A privé de B.
    let mut q_a: Vec<Vec<C::V>> = vec![vec![zero; n_sa]; na];
    for sa in 0..n_sa {
        let base_a = expand(sa, &a_bits);
        for sb in 0..n_sb {
            let st = base_a | expand(sb, &b_bits);
            for (li, &gi) in a_bits.iter().enumerate() {
                let v = ctx.add(q_a[li][sa], p1.p[st][gi]);
                q_a[li][sa] = v;
            }
        }
    }
    for li in 0..na {
        for sa in 0..n_sa { q_a[li][sa] = ctx.scale(q_a[li][sa], inv_b); }
    }

    CutTables { a_bits, b_bits, q_a, q_b }
}

/// coupure : 0 = A -/-> B, 1 = B -/-> A, 2 = les deux.
#[inline]
fn cut_sides(cut_type: usize) -> (bool, bool) {
    (cut_type == 1 || cut_type == 2, cut_type == 0 || cut_type == 2)
}

/// Probabilités nodales sous coupure, à un état complet donné.
fn cut_probs_at<C: Calc>(
    ctx: &mut C,
    p1: &P1<C::V>,
    tb: &CutTables<C::V>,
    cut_type: usize,
    s: usize,
) -> Vec<C::V> {
    let (cut_a, cut_b) = cut_sides(cut_type);
    let sa = compress(s, &tb.a_bits);
    let sb = compress(s, &tb.b_bits);
    let mut out = Vec::with_capacity(p1.n);
    for i in 0..p1.n {
        let in_a = (tb.a_bits.iter().position(|&x| x == i)).map(|k| (true, k));
        let v = match in_a {
            Some((_, k)) if cut_a => tb.q_a[k][sa],
            _ => {
                let kb = tb.b_bits.iter().position(|&x| x == i);
                match kb {
                    Some(k) if cut_b => tb.q_b[k][sb],
                    _ => p1.p[s][i],
                }
            }
        };
        out.push(v);
    }
    out
}

/// Z^theta(s) = sum_{s~} p^theta(s | s~), dénominateur exact du répertoire de cause coupé.
fn z_cut<C: Calc>(
    ctx: &mut C,
    p1: &P1<C::V>,
    tb: &CutTables<C::V>,
    cut_type: usize,
    s: usize,
) -> C::V {
    let ns = p1.ns;
    let one = ctx.cst(1.0);
    let zero = ctx.cst(0.0);
    let (cut_a, cut_b) = cut_sides(cut_type);
    let n_sa = 1usize << tb.a_bits.len();
    let n_sb = 1usize << tb.b_bits.len();

    if cut_a && cut_b {
        // Tous les nœuds sont sectionnés : i ∈ B ne dépend que de s_B (q_b),
        // i ∈ A ne dépend que de s_A (q_a). Z se factorise EXACTEMENT :
        //   Z = [Σ_{s_B} Π_{i∈B} f(q_b[i](s_B))] · [Σ_{s_A} Π_{i∈A} f(q_a[i](s_A))]
        // Chaque somme parcourt l'ensemble d'index de SA PROPRE table.
        let mut zb = zero;
        for sb in 0..n_sb {
            let mut t = one;
            for (li, &gi) in tb.b_bits.iter().enumerate() {
                let p = tb.q_b[li][sb];
                let f = if bit(s, gi) == 1 { p } else { ctx.sub(one, p) };
                t = ctx.mul(t, f);
            }
            zb = ctx.add(zb, t);
        }
        let mut za = zero;
        for sa in 0..n_sa {
            let mut t = one;
            for (li, &gi) in tb.a_bits.iter().enumerate() {
                let p = tb.q_a[li][sa];
                let f = if bit(s, gi) == 1 { p } else { ctx.sub(one, p) };
                t = ctx.mul(t, f);
            }
            za = ctx.add(za, t);
        }
        return ctx.mul(za, zb);
    }

    // Un seul côté sectionné. Côté intact : repli (fold) sur ses bits.
    let (intact_bits, sev_bits, q_sev, n_sev) = if cut_b {
        (&tb.a_bits, &tb.b_bits, &tb.q_b, n_sb)
    } else {
        (&tb.b_bits, &tb.a_bits, &tb.q_a, n_sa)
    };

    // v[s~] = Π_{i ∈ intact} (bit(s,i) ? p1[s~][i] : 1 - p1[s~][i])
    let mut v: Vec<C::V> = vec![one; ns];
    for &i in intact_bits.iter() {
        let want = bit(s, i) == 1;
        for st in 0..ns {
            let p = p1.p[st][i];
            let f = if want { p } else { ctx.sub(one, p) };
            let t = ctx.mul(v[st], f);
            v[st] = t;
        }
    }
    // repli sur les bits intacts : v[idx] <- somme sur ces bits
    for &i in intact_bits.iter() {
        let m = 1usize << i;
        for idx in 0..ns {
            if idx & m == 0 {
                let t = ctx.add(v[idx], v[idx | m]);
                v[idx] = t;
            }
        }
    }

    let mut acc = zero;
    for sx in 0..n_sev {
        let mut w = one;
        for (li, &gi) in sev_bits.iter().enumerate() {
            let p = q_sev[li][sx];
            let f = if bit(s, gi) == 1 { p } else { ctx.sub(one, p) };
            w = ctx.mul(w, f);
        }
        let full = expand(sx, sev_bits); // bits intacts à zéro : cellule repliée
        let t = ctx.mul(w, v[full]);
        acc = ctx.add(acc, t);
    }
    acc
}

/// Capacité de la coupure (doc J_v2) : min(|A|,|B|) en unidirectionnel, double en bidirectionnel.
#[inline]
fn cut_capacity(na: usize, nb: usize, cut_type: usize) -> f64 {
    let m = na.min(nb) as f64;
    if cut_type == 2 { 2.0 * m } else { m }.max(1.0)
}

// ---------------------------------------------------------------------------
// phi_s système
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SysTrace {
    pub se_star: usize,
    pub sc_star: usize,
    pub a_mask: usize,
    pub cut_type: usize,
    pub dead: bool,
    pub phi_c: f64,
    pub phi_e: f64,
    pub na: usize,
    pub nb: usize,
}

/// phi~_s(s; S) = min_theta min(phi_c, phi_e)/N(theta).
/// `trace = None` : recherche exacte sur toutes les coupures (forward f64).
/// `trace = Some` : rejeu de la seule coupe MIP (Danskin) sur tape.
pub fn phi_s<C: Calc>(
    ctx: &mut C,
    p1: &P1<C::V>,
    s: usize,
    trace: Option<&SysTrace>,
) -> (C::V, SysTrace) {
    let n = p1.n;
    let ns = p1.ns;
    let zero = ctx.cst(0.0);

    if n < 2 {
        return (zero, SysTrace { se_star: s, sc_star: s, a_mask: 0, cut_type: 0, dead: true,
                         phi_c: 0.0, phi_e: 0.0, na: 0, nb: 0 });
    }

    // --- états maximaux (argmax libres, IIT 4.0 pur) ---
    let (se_star, sc_star) = match trace {
        Some(t) => (t.se_star, t.sc_star),
        None => {
            let pe_unc = pe_unconstrained(ctx, p1);
            let mut best_e = f64::NEG_INFINITY;
            let mut se = 0usize;
            for sp in 0..ns {
                let p = state_prob(ctx, p1, s, sp);
                let ratio = ctx.div(p, pe_unc[sp]);
                let lg = ctx.log2s(ratio);
                let ii = ctx.mul(p, lg);
                let v = ctx.val(ii);
                if v > best_e { best_e = v; se = sp; }
            }
            // colonne P[.][s] et Z(s)
            let mut z = zero;
            let mut col: Vec<C::V> = Vec::with_capacity(ns);
            for sbar in 0..ns {
                let p = state_prob(ctx, p1, sbar, s);
                col.push(p);
                z = ctx.add(z, p);
            }
            let pe_unc_s = ctx.scale(z, 1.0 / ns as f64);
            let mut best_c = f64::NEG_INFINITY;
            let mut sc = 0usize;
            for sbar in 0..ns {
                let pc = ctx.div(col[sbar], z);
                let ratio = ctx.div(col[sbar], pe_unc_s);
                let lg = ctx.log2s(ratio);
                let ii = ctx.mul(pc, lg);
                let v = ctx.val(ii);
                if v > best_c { best_c = v; sc = sbar; }
            }
            (se, sc)
        }
    };

    // --- sélectivités intactes ---
    let one = ctx.cst(1.0);
    let pe_star = state_prob(ctx, p1, s, se_star);
    let num_c = state_prob(ctx, p1, sc_star, s);
    let mut z_int = zero;
    for sbar in 0..ns {
        let p = state_prob(ctx, p1, sbar, s);
        z_int = ctx.add(z_int, p);
    }
    let pc_star = ctx.div(num_c, z_int);
    let _ = one;

    // --- recherche / rejeu de la MIP ---
    let a_list: Vec<usize> = match trace {
        Some(t) => vec![t.a_mask],
        None => (1..ns).filter(|&a| (a & 1) == 1 && a != ns - 1).collect(),
    };
    let ct_list: Vec<usize> = match trace {
        Some(t) => vec![t.cut_type],
        None => vec![0, 1, 2],
    };

    let mut best_ratio = f64::INFINITY;
    let (mut best_pc, mut best_pe, mut best_na, mut best_nb) = (0.0f64, 0.0f64, 0usize, 0usize);
    let mut best_val = zero;
    let mut best_a = a_list[0];
    let mut best_ct = ct_list[0];

    for &a_mask in &a_list {
        let tb = build_cut_tables(ctx, p1, a_mask);
        let na = tb.a_bits.len();
        let nb = tb.b_bits.len();
        for &ct in &ct_list {
            let cap = cut_capacity(na, nb, ct);

            // effet
            let pc_e = cut_probs_at(ctx, p1, &tb, ct, s);
            let mut pe_cut = ctx.cst(1.0);
            for i in 0..n {
                let f = if bit(se_star, i) == 1 { pc_e[i] } else { ctx.sub(one, pc_e[i]) };
                pe_cut = ctx.mul(pe_cut, f);
            }
            let r_e = ctx.div(pe_star, pe_cut);
            let l_e = ctx.log2s(r_e);
            let p_e = ctx.relu(l_e);
            let phi_e = ctx.mul(pe_star, p_e);

            // cause
            let pc_c = cut_probs_at(ctx, p1, &tb, ct, sc_star);
            let mut num_cut = ctx.cst(1.0);
            for i in 0..n {
                let f = if bit(s, i) == 1 { pc_c[i] } else { ctx.sub(one, pc_c[i]) };
                num_cut = ctx.mul(num_cut, f);
            }
            let zc = z_cut(ctx, p1, &tb, ct, s);
            let pc_cut = ctx.div(num_cut, zc);
            let r_c = ctx.div(pc_star, pc_cut);
            let l_c = ctx.log2s(r_c);
            let p_c = ctx.relu(l_c);
            let phi_c = ctx.mul(pc_star, p_c);

            let mn = if ctx.val(phi_e) <= ctx.val(phi_c) { phi_e } else { phi_c };
            let ratio_v = ctx.scale(mn, 1.0 / cap);
            let rv = ctx.val(ratio_v);
            if rv < best_ratio {
                best_ratio = rv;
                best_val = ratio_v;
                best_a = a_mask;
                best_ct = ct;
                best_pc = ctx.val(phi_c);
                best_pe = ctx.val(phi_e);
                best_na = na;
                best_nb = nb;
            }
        }
    }

    (best_val, SysTrace { se_star, sc_star, a_mask: best_a, cut_type: best_ct, dead: false,
                      phi_c: best_pc, phi_e: best_pe, na: best_na, nb: best_nb })
}

// ---------------------------------------------------------------------------
// Phi^(2,2) : mécanismes et purviews d'ordre <= 2
// ---------------------------------------------------------------------------

/// Liste des sous-ensembles de taille 0,1,2. Index 0 = ensemble vide.
pub fn subsets_le2(n: usize) -> Vec<Vec<usize>> {
    let mut v: Vec<Vec<usize>> = vec![Vec::new()];
    for i in 0..n { v.push(vec![i]); }
    for i in 0..n { for j in (i + 1)..n { v.push(vec![i, j]); } }
    v
}

fn mask_of(nodes: &[usize]) -> usize {
    nodes.iter().fold(0usize, |m, &i| m | (1 << i))
}

fn local_state(s: usize, nodes: &[usize]) -> usize {
    let mut r = 0;
    for (k, &i) in nodes.iter().enumerate() { if bit(s, i) == 1 { r |= 1 << k; } }
    r
}

#[derive(Clone, Debug)]
pub struct MechTrace {
    pub dead: bool,
    pub use_c: bool,
    pub pur_c: usize,
    pub zc_star: usize,
    pub part_c: usize,
    pub pur_e: usize,
    pub ze_star: usize,
    pub part_e: usize,
}

impl MechTrace {
    fn dead() -> Self {
        MechTrace { dead: true, use_c: false, pur_c: 0, zc_star: 0, part_c: 0,
                    pur_e: 0, ze_star: 0, part_e: 0 }
    }
}

/// Partitions d'un couple (M,Z) : ((M1,Z1),(M2,Z2)), non ordonnées, triviales exclues.
/// Renvoie (m1_local, z1_local, m2_local, z2_local, capacite).
fn partitions(nm: usize, nz: usize) -> Vec<(usize, usize, usize, usize, f64)> {
    let full_m = (1usize << nm) - 1;
    let full_z = (1usize << nz) - 1;
    let mut out = Vec::new();
    for m1 in 0..=full_m {
        for z1 in 0..=full_z {
            let m2 = full_m ^ m1;
            let z2 = full_z ^ z1;
            if m1 == full_m && z1 == full_z { continue; }
            if m1 == 0 && z1 == 0 { continue; }
            let key1 = m1 * 8 + z1;
            let key2 = m2 * 8 + z2;
            if key1 > key2 { continue; }
            let cap = (m1.count_ones() as f64) * (z2.count_ones() as f64)
                    + (m2.count_ones() as f64) * (z1.count_ones() as f64);
            out.push((m1, z1, m2, z2, cap.max(1.0)));
        }
    }
    out
}

/// Extrait les bits de `z` (indexé sur Z) vers un sous-purview donné en indices locaux.
#[inline]
fn sub_index(z: usize, locals: &[usize]) -> usize {
    let mut r = 0;
    for (k, &l) in locals.iter().enumerate() { if bit(z, l) == 1 { r |= 1 << k; } }
    r
}

struct Caches<V> {
    qm: HashMap<(usize, usize), Vec<V>>,
    mlik: HashMap<(usize, usize), Vec<V>>,
    pie: HashMap<(usize, usize, usize), Vec<V>>,
    pic: HashMap<(usize, usize, usize), Vec<V>>,
}

impl<V: Copy> Caches<V> {
    fn new() -> Self {
        Caches { qm: HashMap::new(), mlik: HashMap::new(), pie: HashMap::new(), pic: HashMap::new() }
    }
}

/// q_i(M,m) = 2^{-(n-|M|)} sum_{s : s_M = m} p1[s][i]  (marginalisation causale).
fn qm_get<C: Calc>(
    ctx: &mut C, p1: &P1<C::V>, sets: &[Vec<usize>], mi: usize, ass: usize,
    cache: &mut Caches<C::V>,
) -> Vec<C::V> {
    if let Some(v) = cache.qm.get(&(mi, ass)) { return v.clone(); }
    let nodes = &sets[mi];
    let n = p1.n;
    let ns = p1.ns;
    let m_mask = mask_of(nodes);
    let free_bits: Vec<usize> = (0..n).filter(|&i| (m_mask >> i) & 1 == 0).collect();
    let n_free = 1usize << free_bits.len();
    let base = expand(ass, nodes);
    let zero = ctx.cst(0.0);
    let mut acc = vec![zero; n];
    for f in 0..n_free {
        let st = base | expand(f, &free_bits);
        for i in 0..n {
            let t = ctx.add(acc[i], p1.p[st][i]);
            acc[i] = t;
        }
    }
    let inv = 1.0 / n_free as f64;
    for i in 0..n { acc[i] = ctx.scale(acc[i], inv); }
    let _ = ns;
    cache.qm.insert((mi, ass), acc.clone());
    acc
}

/// pi_e(Z' | M=m) = prod_{i in Z} (bit ? q_i : 1-q_i).
fn pie_get<C: Calc>(
    ctx: &mut C, p1: &P1<C::V>, sets: &[Vec<usize>], mi: usize, ass: usize, zi: usize,
    cache: &mut Caches<C::V>,
) -> Vec<C::V> {
    if let Some(v) = cache.pie.get(&(mi, ass, zi)) { return v.clone(); }
    let qm = qm_get(ctx, p1, sets, mi, ass, cache);
    let zn = &sets[zi];
    let nz = zn.len();
    let one = ctx.cst(1.0);
    let mut out = Vec::with_capacity(1 << nz);
    for z in 0..(1usize << nz) {
        let mut t = one;
        for (k, &gi) in zn.iter().enumerate() {
            let p = qm[gi];
            let f = if bit(z, k) == 1 { p } else { ctx.sub(one, p) };
            t = ctx.mul(t, f);
        }
        out.push(t);
    }
    cache.pie.insert((mi, ass, zi), out.clone());
    out
}

/// Vraisemblance du mécanisme : prod_{i in M} p_i(m_i | s~), pour tout s~.
fn mlik_get<C: Calc>(
    ctx: &mut C, p1: &P1<C::V>, sets: &[Vec<usize>], mi: usize, ass: usize,
    cache: &mut Caches<C::V>,
) -> Vec<C::V> {
    if let Some(v) = cache.mlik.get(&(mi, ass)) { return v.clone(); }
    let nodes = &sets[mi];
    let one = ctx.cst(1.0);
    let mut out = vec![one; p1.ns];
    for (k, &gi) in nodes.iter().enumerate() {
        let want = bit(ass, k) == 1;
        for st in 0..p1.ns {
            let p = p1.p[st][gi];
            let f = if want { p } else { ctx.sub(one, p) };
            let t = ctx.mul(out[st], f);
            out[st] = t;
        }
    }
    cache.mlik.insert((mi, ass), out.clone());
    out
}

/// pi_c(Z̄ | M=m) : inversion bayésienne sur le purview, marginalisation du complément.
fn pic_get<C: Calc>(
    ctx: &mut C, p1: &P1<C::V>, sets: &[Vec<usize>], mi: usize, ass: usize, zi: usize,
    cache: &mut Caches<C::V>,
) -> Vec<C::V> {
    if let Some(v) = cache.pic.get(&(mi, ass, zi)) { return v.clone(); }
    let zn = &sets[zi];
    let nz = zn.len();
    let nc = 1usize << nz;
    if nz == 0 {
        let v = vec![ctx.cst(1.0)];
        cache.pic.insert((mi, ass, zi), v.clone());
        return v;
    }
    let lik = mlik_get(ctx, p1, sets, mi, ass, cache);
    let zero = ctx.cst(0.0);
    let mut cells = vec![zero; nc];
    for st in 0..p1.ns {
        let idx = local_state(st, zn);
        let t = ctx.add(cells[idx], lik[st]);
        cells[idx] = t;
    }
    let z = ctx.sum(&cells);
    for k in 0..nc { cells[k] = ctx.div(cells[k], z); }
    cache.pic.insert((mi, ass, zi), cells.clone());
    cells
}

pub fn phi22<C: Calc>(
    ctx: &mut C,
    p1: &P1<C::V>,
    s: usize,
    trace: Option<&[MechTrace]>,
) -> (C::V, Vec<MechTrace>) {
    let n = p1.n;
    let sets = subsets_le2(n);
    let nset = sets.len();
    let mut idx_of = vec![usize::MAX; 1usize << n];
    for (k, nodes) in sets.iter().enumerate() { idx_of[mask_of(nodes)] = k; }
    let mut cache = Caches::<C::V>::new();
    let zero = ctx.cst(0.0);
    let mut total = zero;
    let mut traces: Vec<MechTrace> = Vec::with_capacity(nset - 1);

    for mi in 1..nset {
        if let Some(t) = trace {
            if t[mi - 1].dead { traces.push(MechTrace::dead()); continue; }
        }
        let mnodes = &sets[mi];
        let nm = mnodes.len();
        let mass = local_state(s, mnodes);

        // ---------------- EFFET : max sur purviews du min sur partitions ----------------
        let mut best_e = f64::NEG_INFINITY;   // MAX : -inf est correct ici
        let mut be_val = zero;
        let (mut be_pur, mut be_z, mut be_part) = (0usize, 0usize, 0usize);
        let pur_range_e: Vec<usize> = match trace {
            Some(t) => vec![t[mi - 1].pur_e],
            None => (1..nset).collect(),
        };
        for zi in pur_range_e {
            let zn = &sets[zi];
            let nz = zn.len();
            let nc = 1usize << nz;
            let intact = pie_get(ctx, p1, &sets, mi, mass, zi, &mut cache);
            let unc = pie_get(ctx, p1, &sets, 0, 0, zi, &mut cache);
            let zstar = match trace {
                Some(t) if t[mi - 1].pur_e == zi => t[mi - 1].ze_star,
                _ => {
                    let mut bv = f64::NEG_INFINITY; let mut bz = 0usize;
                    for s2 in 0..nc {
                        let r = ctx.div(intact[s2], unc[s2]);
                        let l = ctx.log2s(r);
                        let ii = ctx.mul(intact[s2], l);
                        let v = ctx.val(ii);
                        if v > bv { bv = v; bz = s2; }
                    }
                    bz
                }
            };
            let parts = partitions(nm, nz);
            let part_range: Vec<usize> = match trace {
                Some(t) if t[mi - 1].pur_e == zi => vec![t[mi - 1].part_e],
                _ => (0..parts.len()).collect(),
            };
            // MIP : MIN sur les partitions, à purview fixé
            let mut mip_val = f64::INFINITY;
            let mut mip_var = zero;
            let mut mip_pi = 0usize;
            for pi in part_range {
                let (m1, z1, m2, z2, cap) = parts[pi];
                let mn1: Vec<usize> = (0..nm).filter(|&k| bit(m1, k) == 1).collect();
                let mn2: Vec<usize> = (0..nm).filter(|&k| bit(m2, k) == 1).collect();
                let zn1: Vec<usize> = (0..nz).filter(|&k| bit(z1, k) == 1).collect();
                let zn2: Vec<usize> = (0..nz).filter(|&k| bit(z2, k) == 1).collect();
                let gm1: Vec<usize> = mn1.iter().map(|&k| mnodes[k]).collect();
                let gm2: Vec<usize> = mn2.iter().map(|&k| mnodes[k]).collect();
                let gz1: Vec<usize> = zn1.iter().map(|&k| zn[k]).collect();
                let gz2: Vec<usize> = zn2.iter().map(|&k| zn[k]).collect();
                let mi1 = idx_of[mask_of(&gm1)];
                let mi2 = idx_of[mask_of(&gm2)];
                let zi1 = idx_of[mask_of(&gz1)];
                let zi2 = idx_of[mask_of(&gz2)];
                let a1 = local_state(s, &gm1);
                let a2 = local_state(s, &gm2);
                let p1v = pie_get(ctx, p1, &sets, mi1, a1, zi1, &mut cache);
                let p2v = pie_get(ctx, p1, &sets, mi2, a2, zi2, &mut cache);
                let i1 = sub_index(zstar, &zn1);
                let i2 = sub_index(zstar, &zn2);
                let cutp = ctx.mul(p1v[i1], p2v[i2]);
                let r = ctx.div(intact[zstar], cutp);
                let l = ctx.log2s(r);
                let pos = ctx.relu(l);
                let id = ctx.mul(intact[zstar], pos);
                let nv = ctx.scale(id, 1.0 / cap);
                let v = ctx.val(nv);
                if v < mip_val { mip_val = v; mip_var = nv; mip_pi = pi; }
            }
            // cœur du mécanisme : MAX sur les purviews
            if mip_val > best_e {
                best_e = mip_val; be_val = mip_var;
                be_pur = zi; be_z = zstar; be_part = mip_pi;
            }
        }

        // ---------------- CAUSE : même structure ----------------
        let mut best_c = f64::NEG_INFINITY;
        let mut bc_val = zero;
        let (mut bc_pur, mut bc_z, mut bc_part) = (0usize, 0usize, 0usize);
        let pur_range_c: Vec<usize> = match trace {
            Some(t) => vec![t[mi - 1].pur_c],
            None => (1..nset).collect(),
        };
        for zi in pur_range_c {
            let zn = &sets[zi];
            let nz = zn.len();
            let nc = 1usize << nz;
            let intact = pic_get(ctx, p1, &sets, mi, mass, zi, &mut cache);
            let unc = pic_get(ctx, p1, &sets, 0, 0, zi, &mut cache);
            let zstar = match trace {
                Some(t) if t[mi - 1].pur_c == zi => t[mi - 1].zc_star,
                _ => {
                    let mut bv = f64::NEG_INFINITY; let mut bz = 0usize;
                    for s2 in 0..nc {
                        let r = ctx.div(intact[s2], unc[s2]);
                        let l = ctx.log2s(r);
                        let ii = ctx.mul(intact[s2], l);
                        let v = ctx.val(ii);
                        if v > bv { bv = v; bz = s2; }
                    }
                    bz
                }
            };
            let parts = partitions(nm, nz);
            let part_range: Vec<usize> = match trace {
                Some(t) if t[mi - 1].pur_c == zi => vec![t[mi - 1].part_c],
                _ => (0..parts.len()).collect(),
            };
            let mut mip_val = f64::INFINITY;
            let mut mip_var = zero;
            let mut mip_pi = 0usize;
            for pi in part_range {
                let (m1, z1, m2, z2, cap) = parts[pi];
                let mn1: Vec<usize> = (0..nm).filter(|&k| bit(m1, k) == 1).collect();
                let mn2: Vec<usize> = (0..nm).filter(|&k| bit(m2, k) == 1).collect();
                let zn1: Vec<usize> = (0..nz).filter(|&k| bit(z1, k) == 1).collect();
                let zn2: Vec<usize> = (0..nz).filter(|&k| bit(z2, k) == 1).collect();
                let gm1: Vec<usize> = mn1.iter().map(|&k| mnodes[k]).collect();
                let gm2: Vec<usize> = mn2.iter().map(|&k| mnodes[k]).collect();
                let gz1: Vec<usize> = zn1.iter().map(|&k| zn[k]).collect();
                let gz2: Vec<usize> = zn2.iter().map(|&k| zn[k]).collect();
                let mi1 = idx_of[mask_of(&gm1)];
                let mi2 = idx_of[mask_of(&gm2)];
                let zi1 = idx_of[mask_of(&gz1)];
                let zi2 = idx_of[mask_of(&gz2)];
                let a1 = local_state(s, &gm1);
                let a2 = local_state(s, &gm2);
                let p1v = pic_get(ctx, p1, &sets, mi1, a1, zi1, &mut cache);
                let p2v = pic_get(ctx, p1, &sets, mi2, a2, zi2, &mut cache);
                let i1 = sub_index(zstar, &zn1);
                let i2 = sub_index(zstar, &zn2);
                let cutp = ctx.mul(p1v[i1], p2v[i2]);
                let r = ctx.div(intact[zstar], cutp);
                let l = ctx.log2s(r);
                let pos = ctx.relu(l);
                let id = ctx.mul(intact[zstar], pos);
                let nv = ctx.scale(id, 1.0 / cap);
                let v = ctx.val(nv);
                if v < mip_val { mip_val = v; mip_var = nv; mip_pi = pi; }
            }
            if mip_val > best_c {
                best_c = mip_val; bc_val = mip_var;
                bc_pur = zi; bc_z = zstar; bc_part = mip_pi;
            }
        }

        let use_c = best_c <= best_e;
        let contrib = if use_c { bc_val } else { be_val };
        let cv = ctx.val(contrib);
        if cv <= EPS {
            traces.push(MechTrace::dead());
        } else {
            total = ctx.add(total, contrib);
            traces.push(MechTrace {
                dead: false, use_c,
                pur_c: bc_pur, zc_star: bc_z, part_c: bc_part,
                pur_e: be_pur, ze_star: be_z, part_e: be_part,
            });
        }
    }
    (total, traces)
}

// ===========================================================================
// T8 — exactitude des répertoires coupés contre une référence par énumération
// ===========================================================================

/// Référence brute : pour chaque coupure, on reconstruit p^theta(s~_i | s~) en
/// moyennant EXPLICITEMENT sur les bits du côté sectionné, sans CutTables et
/// sans repli. Puis Z = sum_s~ prod_i f_i. Chemin de calcul disjoint de z_cut.
pub fn test_cut_exactness() -> Result<(), String> {
    use crate::calc::F64;
    let mut rng = crate::autodiff::Rng64::new(0xC077_E000);
    let mut worst_z = 0.0f64;
    let mut worst_p = 0.0f64;
    let mut n_checked = 0usize;

    for n in 3usize..=5 {
        let ns = 1usize << n;
        let full = ns - 1;
        let mut k = vec![vec![0.0f64; n]; n];
        let mut b = vec![0.0f64; n];
        for i in 0..n {
            b[i] = rng.next_normal();
            for j in 0..n { k[i][j] = rng.next_normal() * 2.0; }
        }
        let sys = BinSys { n, k, b, tau: 0.70 };
        let mut ctx = F64;
        let p1 = build_p1(&mut ctx, &sys);

        for a_mask in 1..ns {
            if a_mask & 1 == 0 || a_mask == full { continue; }
            let a_bits = bits_of(a_mask, n);
            let b_bits = bits_of(full ^ a_mask, n);
            let a_m = a_bits.iter().fold(0usize, |m, &i| m | (1 << i));
            let b_m = b_bits.iter().fold(0usize, |m, &i| m | (1 << i));
            let tb = build_cut_tables(&mut ctx, &p1, a_mask);

            for ct in 0usize..3 {
                let (cut_a, cut_b) = cut_sides(ct);

                // --- référence : p^theta[s~][i] ---
                let mut pc = vec![vec![0.0f64; n]; ns];
                for st in 0..ns {
                    for i in 0..n {
                        let in_a = (a_m >> i) & 1 == 1;
                        let severed = (in_a && cut_a) || (!in_a && cut_b);
                        if !severed { pc[st][i] = p1.p[st][i]; continue; }
                        let (free, kept_m) = if in_a { (&b_bits, a_m) } else { (&a_bits, b_m) };
                        let base = st & kept_m;
                        let nf = 1usize << free.len();
                        let mut acc = 0.0;
                        for x in 0..nf {
                            let st2 = base | expand(x, free);
                            acc += p1.p[st2][i];
                        }
                        pc[st][i] = acc / nf as f64;
                    }
                }

                for s in 0..ns {
                    // (a) probabilités nodales sous coupure
                    let got = cut_probs_at(&mut ctx, &p1, &tb, ct, s);
                    for i in 0..n {
                        worst_p = worst_p.max((got[i] - pc[s][i]).abs());
                    }
                    // (b) dénominateur du répertoire de cause
                    let mut z_ref = 0.0;
                    for st in 0..ns {
                        let mut t = 1.0;
                        for i in 0..n {
                            let p = pc[st][i];
                            t *= if bit(s, i) == 1 { p } else { 1.0 - p };
                        }
                        z_ref += t;
                    }
                    let z_got = z_cut(&mut ctx, &p1, &tb, ct, s);
                    let e = (z_got - z_ref).abs();
                    worst_z = worst_z.max(e);
                    if e > 1e-12 {
                        return Err(format!(
                            "T8 : z_cut faux (n={} a={:b} ct={} s={:b}) got={:.9} ref={:.9}",
                            n, a_mask, ct, s, z_got, z_ref));
                    }
                    n_checked += 1;
                }
            }
        }
    }
    if n_checked == 0 { return Err("T8 VACUOUS : aucune coupure testée".into()); }
    println!("  [PASS] T8 : {} coupures×états, |Δp|={:.2e} |ΔZ|={:.2e} (référence par énumération).",
             n_checked, worst_p, worst_z);
    Ok(())
}