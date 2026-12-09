// Banc de falsification de J_v2 — Phisharp. Rust pur, zéro dépendance.
// Évalue EXACTEMENT J_v2 sur 5 causes construites à la main × 3 épisodes PTGRS.
// Aucune exécution de chercheur, aucune BPTT : uniquement la fonctionnelle de score.
//
// Convention d'indexation : K[effect][cause] = poids de l'arête cause -> effect.
// Voir le tableau de conventions en tête de conversation pour les choix de banc.

const TAU: f64 = 1.0;          // température de la TPM
const EPS_REF: f64 = 0.25;     // T_ref
const BETA_VER: f64 = 1.0;     // pente de véracité
const LAMBDA_REL: f64 = 1.0;   // poids du résidu relationnel
const TRUE_W: f64 = 2.0;       // poids des arêtes vraies
const BLOC_W: f64 = 2.0;       // poids du bloc dense
const WINDOW_SIZES: [usize; 3] = [5, 6, 7];
const VER_THRESH: f64 = 0.5;   // seuil "arête vérifiée" pour s_obs / R_rel

fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }
fn sel(p: f64, bit: bool) -> f64 { if bit { p } else { 1.0 - p } }
fn bits(mask: usize) -> Vec<usize> { (0..64).filter(|i| (mask >> i) & 1 == 1).collect() }
fn pc(mask: usize) -> usize { mask.count_ones() as usize }
// compresse les bits de x situés aux positions de mask
fn compress(x: usize, mask: usize) -> usize {
    let mut r = 0; let mut k = 0;
    for i in bits(mask) { if (x >> i) & 1 == 1 { r |= 1 << k; } k += 1; }
    r
}

#[derive(Clone, Copy, PartialEq)]
enum Kind { E, H }

#[derive(Clone)]
struct Node { kind: Kind, anchor: Vec<usize> }

#[derive(Clone)]
struct Candidate {
    name: &'static str,
    nodes: Vec<Node>,
    m_e: usize,                 // les m_e premiers nœuds sont V_E (ancrés position)
    k: Vec<Vec<f64>>,           // K[effect][cause]
    b: Vec<f64>,
}

struct Episode { name: &'static str, bytes: &'static [u8], period: usize }

fn add_edge(k: &mut [Vec<f64>], cause: usize, effect: usize, w: f64) { k[effect][cause] = w; }

fn e_node(pos: usize) -> Node { Node { kind: Kind::E, anchor: vec![pos] } }
fn h_node() -> Node { Node { kind: Kind::H, anchor: vec![] } }

// ---------- Construction des épisodes et des 5 candidats ----------

fn vraie(ep: &Episode) -> Candidate {
    let l = ep.bytes.len();
    let mut nodes: Vec<Node> = (0..l).map(e_node).collect();
    let mut edges: Vec<(usize, usize)> = (0..l - 1).map(|i| (i, i + 1)).collect(); // chaîne adjacente
    let (h0, h1, h2);
    match ep.name {
        "seq" => { // "ababab" : règle ab + répétition
            h0 = l; h1 = l + 1; nodes.push(h_node()); nodes.push(h_node());
            for i in 0..l { edges.push((i, h0)); edges.push((h0, i)); }      // h_ab <-> tous octets
            edges.push((h0, h1)); edges.push((h1, h0));                      // h_rep <-> h_ab
            for &i in &[1, 2, 3, 4] { edges.push((i, h1)); edges.push((h1, i)); }
        }
        "hier" => { // "aabaab" : paires aa -> triples aab -> répétition
            h0 = l; h1 = l + 1; h2 = l + 2;
            nodes.push(h_node()); nodes.push(h_node()); nodes.push(h_node());
            for &i in &[0, 1, 3, 4] { edges.push((i, h0)); edges.push((h0, i)); } // h_aa
            for i in 0..l { edges.push((i, h1)); edges.push((h1, i)); }           // h_aab
            edges.push((h1, h2)); edges.push((h2, h1)); edges.push((h0, h2)); edges.push((h2, h0));
            for &i in &[2, 5] { edges.push((i, h2)); edges.push((h2, i)); }
        }
        _ => { // "abab" : non-injectivité, deux parses + méta-nœud de fourche
            h0 = l; h1 = l + 1; h2 = l + 2;
            nodes.push(h_node()); nodes.push(h_node()); nodes.push(h_node());
            for i in 0..l { edges.push((i, h0)); edges.push((h0, i)); } // parse 1
            for i in 0..l { edges.push((i, h1)); edges.push((h1, i)); } // parse 2
            edges.push((h0, h2)); edges.push((h2, h0)); edges.push((h1, h2)); edges.push((h2, h1));
            for &i in &[0, l - 1] { edges.push((i, h2)); edges.push((h2, i)); }
        }
    }
    let m = nodes.len();
    let mut k = vec![vec![0.0; m]; m];
    for (c, e) in edges { add_edge(&mut k, c, e, TRUE_W); }
    Candidate { name: "vraie", nodes, m_e: l, k, b: vec![0.0; m] }
}

fn pavage(ep: &Episode) -> Candidate {
    let mut classes: Vec<u8> = ep.bytes.to_vec(); classes.sort(); classes.dedup();
    let nodes: Vec<Node> = classes.iter().map(|&b| Node {
        kind: Kind::E,
        anchor: ep.bytes.iter().enumerate().filter(|(_, &x)| x == b).map(|(i, _)| i).collect(),
    }).collect();
    let m = nodes.len();
    Candidate { name: "pavage", nodes, m_e: m, k: vec![vec![0.0; m]; m], b: vec![0.0; m] }
}

fn bloc(v: &Candidate) -> Candidate {
    let m = v.nodes.len();
    let mut k = vec![vec![0.0; m]; m];
    for a in 0..m { for b in 0..m { if a != b { k[a][b] = BLOC_W; } } }
    Candidate { name: "bloc", nodes: v.nodes.clone(), m_e: v.m_e, k, b: vec![0.0; m] }
}

fn feedforward(v: &Candidate) -> Candidate {
    // ordre topologique : latents d'abord, puis positions croissantes ; ne garde que le sens avant
    let m = v.nodes.len();
    let order: Vec<usize> = (0..m).map(|i| if i < v.m_e { m + i } else { i - v.m_e }).collect();
    let mut k = vec![vec![0.0; m]; m];
    for e in 0..m { for c in 0..m { if v.k[e][c] != 0.0 && order[c] < order[e] { k[e][c] = v.k[e][c]; } } }
    Candidate { name: "ff", nodes: v.nodes.clone(), m_e: v.m_e, k, b: vec![0.0; m] }
}

fn rustine(v: &Candidate, ep: &Episode) -> Candidate {
    let mut nodes = v.nodes.clone(); let mut k = v.k.clone(); let mut b = v.b.clone();
    let m = nodes.len(); let par = m;
    nodes.push(h_node());
    for row in &mut k { row.push(0.0); } k.push(vec![0.0; m + 1]); b.push(0.0);
    let l = ep.bytes.len();
    for &i in &[0usize, l - 1, l / 2] { // motif parasite non cohérent
        add_edge(&mut k, i, par, TRUE_W); add_edge(&mut k, par, i, TRUE_W);
    }
    Candidate { name: "vraie+rustine", nodes, m_e: v.m_e, k, b }
}

// ---------- Véracité d'arête (multi-saut unifiée, sign-aware) ----------

fn vpos(ep: &Episode, u: usize, v: usize) -> f64 {
    if u == v { return 0.0; }
    if v == u + 1 || ep.bytes[u] == ep.bytes[v] { 1.0 } else { 0.0 }
}

fn tau_matrix(c: &Candidate, ep: &Episode) -> Vec<Vec<f64>> {
    let m = c.nodes.len();
    let mut out_s: Vec<Vec<usize>> = vec![vec![]; m];
    let mut in_s: Vec<Vec<usize>> = vec![vec![]; m];
    for n in 0..m {
        if c.nodes[n].kind == Kind::E {
            out_s[n] = c.nodes[n].anchor.clone(); in_s[n] = c.nodes[n].anchor.clone();
        } else {
            for e in 0..m { if c.k[e][n] != 0.0 && c.nodes[e].kind == Kind::E { out_s[n].extend(&c.nodes[e].anchor); } }
            for cause in 0..m { if c.k[n][cause] != 0.0 && c.nodes[cause].kind == Kind::E { in_s[n].extend(&c.nodes[cause].anchor); } }
        }
    }
    let mut tau = vec![vec![0.0; m]; m];
    for e in 0..m { for cause in 0..m {
        if c.k[e][cause] == 0.0 || e == cause { continue; }
        let mut p = 0.0f64;
        for &u in &out_s[cause] { for &v in &in_s[e] { p = p.max(vpos(ep, u, v)); } }
        tau[e][cause] = if c.k[e][cause] > 0.0 { p } else { 1.0 - p };
    }}
    tau
}

fn s_obs(c: &Candidate, tau: &[Vec<f64>]) -> Vec<f64> {
    let m = c.nodes.len();
    (0..m).map(|e| {
        if c.nodes[e].kind != Kind::E { return 0.0; }
        let ok = (0..m).any(|cause| cause != e && c.k[e][cause] != 0.0 && tau[e][cause] >= VER_THRESH);
        if ok { 1.0 } else { 0.0 }
    }).collect()
}

// état latent global fixé par argmax dans la TPM pleine (zéro readout appris)
fn global_a(c: &Candidate, so: &[f64]) -> Vec<f64> {
    let m = c.nodes.len(); let mut a = so.to_vec();
    let hs: Vec<usize> = (0..m).filter(|&i| c.nodes[i].kind == Kind::H).collect();
    let mut best = -1.0; let mut best_mask = 0usize;
    for mask in 0..(1usize << hs.len()) {
        let mut s = vec![0.0; m];
        for i in 0..m { if c.nodes[i].kind == Kind::E { s[i] = so[i]; } }
        for (r, &i) in hs.iter().enumerate() { s[i] = ((mask >> r) & 1) as f64; }
        let mut score = 1.0;
        for i in 0..m { if c.nodes[i].kind == Kind::E {
            let logit: f64 = c.b[i] + (0..m).map(|j| c.k[i][j] * s[j]).sum::<f64>();
            score *= sel(sigmoid(logit / TAU), so[i] > 0.5);
        }}
        if score > best { best = score; best_mask = mask; }
    }
    for (r, &i) in hs.iter().enumerate() { a[i] = ((best_mask >> r) & 1) as f64; }
    a
}

// ---------- Résidu relationnel global ----------

fn r_rel(c: &Candidate, ep: &Episode, tau: &[Vec<f64>]) -> f64 {
    let l = ep.bytes.len(); let m = c.nodes.len();
    let mut real: Vec<(u8, usize, usize)> = vec![]; // (type 0=adj 1=eq, i, j)
    for i in 0..l - 1 { real.push((0, i, i + 1)); }
    for i in 0..l { for j in i + 1..l { if ep.bytes[i] == ep.bytes[j] { real.push((1, i, j)); } } }
    if real.is_empty() { return 0.0; }
    let verified = |e: usize, cause: usize| c.k[e][cause] > 0.0 && tau[e][cause] >= VER_THRESH;
    let anchor_of = |n: usize| -> Option<usize> {
        if c.nodes[n].kind == Kind::E && c.nodes[n].anchor.len() == 1 { Some(c.nodes[n].anchor[0]) } else { None }
    };
    let mut unexplained = 0;
    for &(ty, i, j) in &real {
        let mut ok = false;
        // direct
        for e in 0..m { for cause in 0..m {
            if !verified(e, cause) { continue; }
            if let (Some(pe), Some(pc)) = (anchor_of(e), anchor_of(cause)) {
                if ty == 0 && pc == i && pe == j { ok = true; }
                if ty == 1 && ((pc == i && pe == j) || (pc == j && pe == i)) { ok = true; }
            }
        }}
        // médié par V_H
        if !ok {
            for h in 0..m { if c.nodes[h].kind != Kind::H { continue; }
                for n in 0..m { for mm in 0..m {
                    if !verified(h, n) || !verified(mm, h) { continue; }
                    if let (Some(pn), Some(pm)) = (anchor_of(n), anchor_of(mm)) {
                        if ty == 0 && pn == i && pm == j { ok = true; }
                        if ty == 1 && ((pn == i && pm == j) || (pn == j && pm == i)) { ok = true; }
                    }
                }}
            }
        }
        if !ok { unexplained += 1; }
    }
    unexplained as f64 / real.len() as f64
}

// ---------- Cœur IIT exact sur une fenêtre ----------

fn tpm_q(ks: &[Vec<f64>], bt: &[f64], n: usize) -> Vec<Vec<f64>> {
    let mut q = vec![vec![0.0; 1 << n]; n];
    for s in 0..(1 << n) {
        for i in 0..n {
            let logit = bt[i] + (0..n).map(|j| ks[i][j] * (((s >> j) & 1) as f64)).sum::<f64>();
            q[i][s] = sigmoid(logit / TAU);
        }
    }
    q
}

fn system_phi_tilde(q: &[Vec<f64>], s_star: usize, n: usize) -> f64 {
    let ns = 1 << n;
    let mut avg = vec![0.0; n];
    for i in 0..n { avg[i] = q[i].iter().sum::<f64>() / ns as f64; }
    let mut pe_c = vec![0.0; ns]; let mut pe_u = vec![0.0; ns];
    for sp in 0..ns {
        let (mut a, mut b) = (1.0, 1.0);
        for i in 0..n { a *= sel(q[i][s_star], (sp >> i) & 1 == 1); b *= sel(avg[i], (sp >> i) & 1 == 1); }
        pe_c[sp] = a; pe_u[sp] = b;
    }
    let mut se = 0; let mut be = f64::NEG_INFINITY;
    for sp in 0..ns { let v = pe_c[sp] * (pe_c[sp] / pe_u[sp]).log2(); if v > be { be = v; se = sp; } }
    // cause intact
    let mut pc_c = vec![0.0; ns]; let mut z = 0.0;
    for sb in 0..ns { let mut p = 1.0; for i in 0..n { p *= sel(q[i][sb], (s_star >> i) & 1 == 1); } pc_c[sb] = p; z += p; }
    for sb in 0..ns { pc_c[sb] /= z; }
    let mut sc = 0; let mut bc = f64::NEG_INFINITY;
    for sb in 0..ns { let v = pc_c[sb] * (pc_c[sb].log2() + n as f64); if v > bc { bc = v; sc = sb; } }

    let full = (1 << n) - 1;
    let mut best = f64::INFINITY;
    for a in 1..full {
        if a & 1 == 0 { continue; } // représentant unique de chaque paire non ordonnée
        let b = full ^ a; if b == 0 { continue; }
        let (na, nb) = (pc(a), pc(b));
        let cap_uni = na.min(nb) as f64;
        // trois coupures : A->B coupé, B->A coupé, les deux
        for dir in 0..3 {
            let (cut_a, cut_b, cap) = match dir {
                0 => (a, b, cap_uni),       // A n'agit pas sur B : B marginalise A
                1 => (b, a, cap_uni),       // B n'agit pas sur A
                _ => (a, b, 2.0 * cap_uni), // bidirectionnel (traité ci-dessous)
            };
            // pour chaque nœud, prob partitionnée de son bit de s_star (côté cause)
            let mut pth = vec![vec![0.0; ns]; n];
            for i in 0..n {
                let target = (s_star >> i) & 1 == 1;
                let cut_mask = if dir == 2 { if (a >> i) & 1 == 1 { b } else { a } }
                               else if (cut_b >> i) & 1 == 1 { cut_a } else { 0 };
                if cut_mask == 0 {
                    for sb in 0..ns { pth[i][sb] = sel(q[i][sb], target); }
                } else {
                    let mut g = vec![0.0; ns];
                    for s in 0..ns { g[s & !cut_mask] += sel(q[i][s], target); }
                    let cnt = (1 << pc(cut_mask)) as f64;
                    for sb in 0..ns { pth[i][sb] = g[sb & !cut_mask] / cnt; }
                }
            }
            // côté cause : pe_theta(s_star | sb) pour tout sb
            let mut zth = 0.0; let mut pe_at_sc = 1.0;
            for sb in 0..ns {
                let mut p = 1.0; for i in 0..n { p *= pth[i][sb]; }
                zth += p; if sb == sc { pe_at_sc = p; }
            }
            let pc_th_sc = if zth > 0.0 { pe_at_sc / zth } else { 0.0 };
            let phi_c = pc_c[sc] * ((pc_c[sc] / pc_th_sc).log2()).max(0.0);
            // côté effet : pe_theta(se | s_star)
            let mut pe_th_se = 1.0;
            for i in 0..n {
                let target = (se >> i) & 1 == 1;
                let cut_mask = if dir == 2 { if (a >> i) & 1 == 1 { b } else { a } }
                               else if (cut_b >> i) & 1 == 1 { cut_a } else { 0 };
                if cut_mask == 0 { pe_th_se *= sel(q[i][s_star], target); }
                else {
                    let base = s_star & !cut_mask; let mut acc = 0.0;
                    for sub in 0..(1 << n) { if sub & !cut_mask == 0 { acc += sel(q[i][base | sub], target); } }
                    pe_th_se *= acc / (1 << pc(cut_mask)) as f64;
                }
            }
            let phi_e = pe_c[se] * ((pe_c[se] / pe_th_se).log2()).max(0.0);
            let phi = phi_c.min(phi_e) / cap;
            if phi < best { best = phi; }
        }
    }
    best
}

// partitions (M1,Z1,M2,Z2) du couple mécanisme/purview, au plus 7 pour (2,2)
fn partitions(m: usize, z: usize) -> Vec<(usize, usize, usize, usize)> {
    let mb = bits(m); let zb = bits(z);
    let elems: Vec<(bool, usize)> = mb.iter().map(|&i| (true, i)).chain(zb.iter().map(|&i| (false, i))).collect();
    let ne = elems.len(); let mut out = vec![];
    for mask in 0..(1 << ne) {
        if mask & 1 == 0 { continue; } // premier élément dans part 1 (dédup)
        let (mut m1, mut z1, mut m2, mut z2) = (0, 0, 0, 0);
        for (k, &(is_m, i)) in elems.iter().enumerate() {
            let in1 = (mask >> k) & 1 == 1;
            if is_m { if in1 { m1 |= 1 << i; } else { m2 |= 1 << i; } }
            else if in1 { z1 |= 1 << i; } else { z2 |= 1 << i; }
        }
        if (m1 == 0 && z1 == 0) || (m2 == 0 && z2 == 0) { continue; }
        out.push((m1, z1, m2, z2));
    }
    out
}

fn phi_2_2(q: &[Vec<f64>], s_star: usize, n: usize) -> f64 {
    let ns = 1 << n;
    let mut avg = vec![0.0; n];
    for i in 0..n { avg[i] = q[i].iter().sum::<f64>() / ns as f64; }
    // caches : eff[M][i][état_M], cause[Z][i][état_Z]
    let mut eff = vec![vec![vec![0.0; 4]; n]; ns];
    let mut cause = vec![vec![vec![0.0; 4]; n]; ns];
    for mask in 0..ns {
        if pc(mask) > 2 { continue; }
        let cnt = (1 << (n - pc(mask))) as f64;
        let mut acc = vec![vec![0.0; 1 << pc(mask)]; n];
        for s in 0..ns { let st = compress(s, mask); for i in 0..n { acc[i][st] += q[i][s]; } }
        for i in 0..n { for st in 0..(1 << pc(mask)) {
            eff[mask][i][st] = acc[i][st] / cnt; cause[mask][i][st] = acc[i][st] / cnt;
        }}
    }
    let rep_e = |m: usize, z: usize| -> Vec<f64> {
        let zb = bits(z); let mz = compress(s_star, m); let mut pi = vec![1.0; 1 << zb.len()];
        for zz in 0..(1 << zb.len()) { for (r, &i) in zb.iter().enumerate() {
            pi[zz] *= sel(eff[m][i][mz], (zz >> r) & 1 == 1);
        }}
        pi
    };
    let rep_c = |m: usize, z: usize| -> Vec<f64> {
        let zb = bits(z); let mb = bits(m); let mut raw = vec![1.0; 1 << zb.len()];
        for zz in 0..(1 << zb.len()) { for &i in &mb {
            raw[zz] *= sel(cause[z][i][zz], (s_star >> i) & 1 == 1);
        }}
        let s: f64 = raw.iter().sum(); if s > 0.0 { for v in &mut raw { *v /= s; } }
        raw
    };
    let mechs: Vec<usize> = (1..ns).filter(|&m| pc(m) <= 2).collect();
    let purvs: Vec<usize> = (1..ns).filter(|&z| pc(z) <= 2).collect();
    let mut total = 0.0;
    for &m in &mechs {
        let (mut best_c, mut best_e) = (0.0f64, 0.0f64);
        for &z in &purvs {
            let zb = bits(z); let nz = 1 << zb.len();
            let pie = rep_e(m, z); let pic = rep_c(m, z);
            let pie_u: Vec<f64> = (0..nz).map(|zz| {
                let mut p = 1.0; for (r, &i) in zb.iter().enumerate() { p *= sel(avg[i], (zz >> r) & 1 == 1); } p
            }).collect();
            let mut se = 0; let mut be = f64::NEG_INFINITY;
            for zz in 0..nz { let v = pie[zz] * (pie[zz] / pie_u[zz]).log2(); if v > be { be = v; se = zz; } }
            let mut sc = 0; let mut bc = f64::NEG_INFINITY;
            for zz in 0..nz { let v = pic[zz] * (pic[zz].log2() + zb.len() as f64); if v > bc { bc = v; sc = zz; } }
            let (mut phi_e, mut phi_c) = (f64::INFINITY, f64::INFINITY);
            for (m1, z1, m2, z2) in partitions(m, z) {
                let norm = if pc(z1) > 0 && pc(z2) > 0 { pc(z1).min(pc(z2)) as f64 } else { 1.0 };
                // effet partitionné
                let pe1 = if pc(z1) == 0 { vec![1.0] } else { rep_e(m1, z1) };
                let pe2 = if pc(z2) == 0 { vec![1.0] } else { rep_e(m2, z2) };
                let mut pth_e = 1.0;
                if pc(z1) > 0 { pth_e *= pe1[compress(se, z1)]; } // se indexé sur z ; compress vers z1
                if pc(z2) > 0 { pth_e *= pe2[compress(se, z2)]; }
                // NB : se est compressé sur z ; on re-compresse depuis les bits de z
                let mut pth_e2 = 1.0;
                { let zbits = bits(z);
                  let expand = |zz: usize, sub: usize| -> usize {
                      let sb = bits(sub); let mut r = 0;
                      for (r2, &i) in sb.iter().enumerate() { if (zz >> r2) & 1 == 1 { r |= 1 << zbits.iter().position(|&x| x == i).unwrap(); } }
                      r };
                  if pc(z1) > 0 { pth_e2 *= pe1[expand(compress(se, z1), z1) & ((1 << pc(z1)) - 1)]; }
                  if pc(z2) > 0 { pth_e2 *= pe2[expand(compress(se, z2), z2) & ((1 << pc(z2)) - 1)]; }
                }
                let _ = pth_e; // version correcte = pth_e2
                let id_e = pie[se] * ((pie[se] / pth_e2).log2()).max(0.0);
                phi_e = phi_e.min(id_e / norm);
                // cause partitionnée
                let pc1 = if pc(z1) == 0 { vec![1.0] } else if m1 == 0 { vec![1.0 / (1 << pc(z1)) as f64; 1 << pc(z1)] } else { rep_c(m1, z1) };
                let pc2 = if pc(z2) == 0 { vec![1.0] } else if m2 == 0 { vec![1.0 / (1 << pc(z2)) as f64; 1 << pc(z2)] } else { rep_c(m2, z2) };
                let mut pth_c = 1.0;
                { let zbits = bits(z);
                  let expand = |zz: usize, sub: usize| -> usize {
                      let sb = bits(sub); let mut r = 0;
                      for (r2, &i) in sb.iter().enumerate() { if (zz >> r2) & 1 == 1 { r |= 1 << zbits.iter().position(|&x| x == i).unwrap(); } }
                      r };
                  if pc(z1) > 0 { pth_c *= pc1[expand(compress(sc, z1), z1) & ((1 << pc(z1)) - 1)]; }
                  if pc(z2) > 0 { pth_c *= pc2[expand(compress(sc, z2), z2) & ((1 << pc(z2)) - 1)]; }
                }
                let id_c = pic[sc] * ((pic[sc] / pth_c).log2()).max(0.0);
                phi_c = phi_c.min(id_c / norm);
            }
            best_e = best_e.max(phi_e); best_c = best_c.max(phi_c);
        }
        total += best_c.min(best_e);
    }
    total
}

// ---------- Score de fenêtre sous une transformation ----------

#[derive(Clone, Copy)]
enum Trans { Id, Ref, Dep, Abs }

fn score_window(c: &Candidate, ep: &Episode, s: &[usize], tau: &[Vec<f64>], a: &[f64], so: &[f64], t: Trans) -> f64 {
    let n = s.len(); let m = c.nodes.len();
    let in_s = |j: usize| s.contains(&j);
    let mut ks = vec![vec![0.0; n]; n];
    let mut bt = vec![0.0; n];
    for x in 0..n { for y in 0..n { ks[x][y] = c.k[s[x]][s[y]]; } }
    // fond
    let shift = |j: usize| -> usize { if j < c.m_e { (j + ep.period) % c.m_e } else { j } };
    let s_dep: Vec<usize> = s.iter().map(|&j| shift(j)).collect();
    for x in 0..n {
        let gx = s[x];
        bt[x] = c.b[gx] + (0..m).filter(|&j| match t {
            Trans::Dep => !s_dep.contains(&j),
            _ => !in_s(j),
        }).map(|j| c.k[gx][j] * a[j]).sum::<f64>();
    }
    match t {
        Trans::Ref => { for x in 0..n { for y in 0..n { ks[x][y] *= 1.0 - EPS_REF; } } }
        Trans::Abs => {
            let mut leaf = None; let mut best = usize::MAX;
            for x in 0..n { if c.nodes[s[x]].kind != Kind::E { continue; }
                let deg = (0..n).filter(|&y| y != x && ks[x][y] != 0.0 && tau[s[x]][s[y]] >= VER_THRESH).count();
                if deg < best { best = deg; leaf = Some(x); }
            }
            if let Some(x) = leaf { for y in 0..n { ks[x][y] = 0.0; } bt[x] = 0.0; }
        }
        _ => {}
    }
    let q = tpm_q(&ks, &bt, n);
    let e_idx: Vec<usize> = (0..n).filter(|&x| c.nodes[s[x]].kind == Kind::E).collect();
    let h_idx: Vec<usize> = (0..n).filter(|&x| c.nodes[s[x]].kind == Kind::H).collect();
    // s_H* par argmax dans la TPM de fenêtre
    let mut best = -1.0; let mut s_star = 0usize;
    for mask in 0..(1usize << h_idx.len()) {
        let mut st = 0usize;
        for &x in &e_idx { if so[s[x]] > 0.5 { st |= 1 << x; } }
        for (r, &x) in h_idx.iter().enumerate() { if (mask >> r) & 1 == 1 { st |= 1 << x; } }
        let mut score = 1.0;
        for &x in &e_idx { score *= sel(q[x][st], so[s[x]] > 0.5); }
        if score > best { best = score; s_star = st; }
    }
    // G_E^+
    let mut g = 1.0;
    for &x in &e_idx { g *= sel(q[x][s_star], so[s[x]] > 0.5); }
    let g = ((g.powf(1.0 / e_idx.len() as f64) - 0.5).max(0.0)) * 2.0;
    let phi_s = system_phi_tilde(&q, s_star, n);
    let phi22 = phi_2_2(&q, s_star, n);
    // véracité de fenêtre
    let mut loss = 0.0;
    for x in 0..n { for y in 0..n { if x != y {
        loss += ks[x][y].abs() * (1.0 - tau[s[x]][s[y]]);
    }}}
    let ver = (-BETA_VER * loss).exp();
    ver * g * phi_s * phi22
}

fn j_v2(c: &Candidate, ep: &Episode) -> (f64, usize) {
    let tau = tau_matrix(c, ep);
    let so = s_obs(c, &tau);
    let a = global_a(c, &so);
    let rr = r_rel(c, ep, &tau);
    let m = c.nodes.len();
    let mut windows: Vec<Vec<usize>> = vec![];
    for &sz in &WINDOW_SIZES {
        if sz > m { continue; }
        for mask in 0..(1usize << m) {
            if pc(mask) != sz { continue; }
            let s = bits(mask);
            let ne = s.iter().filter(|&&i| c.nodes[i].kind == Kind::E).count();
            let nh = s.len() - ne;
            if ne >= 2 && nh >= 1 { windows.push(s); }
        }
    }
    if windows.is_empty() { return (-LAMBDA_REL * rr, 0); }
    let mut acc = 0.0;
    for s in &windows {
        let mut worst = f64::INFINITY;
        for t in [Trans::Id, Trans::Ref, Trans::Dep, Trans::Abs] {
            worst = worst.min(score_window(c, ep, s, &tau, &a, &so, t));
        }
        acc += worst;
    }
    (acc / windows.len() as f64 - LAMBDA_REL * rr, windows.len())
}

fn main() {
    let episodes = [
        Episode { name: "seq", bytes: b"ababab", period: 2 },
        Episode { name: "hier", bytes: b"aabaab", period: 3 },
        Episode { name: "ambig", bytes: b"abab", period: 2 },
    ];
    let mut all_pass = true;
    for ep in &episodes {
        let v = vraie(ep);
        let cands = vec![v.clone(), pavage(ep), bloc(&v), feedforward(&v), rustine(&v, ep)];
        println!("\n=== Épisode {} ({:?}) ===", ep.name, std::str::from_utf8(ep.bytes).unwrap());
        let mut scores = vec![];
        for c in &cands {
            let (j, nw) = j_v2(c, ep);
            println!("  {:<16} J = {:+.6}   ({} fenêtres)", c.name, j, nw);
            scores.push(j);
        }
        let j_vraie = scores[0];
        let j_max_adv = scores[1].max(scores[2]).max(scores[3]);
        let pass = j_vraie > j_max_adv;
        let rustine_ok = j_vraie >= scores[4];
        println!("  cible  J(vraie) > max(bloc,pavage,ff) : {}   ({:+.6} > {:+.6})",
                 if pass { "OK" } else { "ÉCHEC" }, j_vraie, j_max_adv);
        println!("  secondaire J(vraie) >= J(rustine)    : {}", if rustine_ok { "OK" } else { "ÉCHEC" });
        all_pass &= pass;
    }
    println!("\nVERDICT GLOBAL : {}", if all_pass { "J_v2 SURVIT (sur ces épisodes)" } else { "J_v2 FALSIFIÉ — corriger avant toute BPTT" });
}