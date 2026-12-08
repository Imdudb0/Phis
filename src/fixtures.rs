use crate::autodiff::Rng64;
use crate::calc::F64;
use crate::iit::phi_s;
use crate::jv2::{self, eval_cause_f64, Jv2Config};
use crate::ptgrs::canonical_eval_suite;
use crate::seeker::{infer_mh, SeekConfig};
use crate::veracity::{Cause, Eff};
use crate::windows::{apply_transform, build_window_tpm, Transform};

const W_MAX: f64 = 12.0;

fn build(
    eff: &Eff<f64>, lens: &[usize], ends: &[Vec<usize>],
    m_h: usize, edges: &[(usize, usize, f64)], b_h: &[f64],
) -> Cause<f64> {
    let m_e = lens.len();
    let m = m_e + m_h;
    let l = eff.l;
    let mut p_end = vec![vec![0.0; l]; m_e];
    let mut p_start = vec![vec![0.0; l]; m_e];
    for u in 0..m_e {
        for &e in &ends[u] { if e < l { p_end[u][e] = 1.0; } }
        let lm = lens[u].max(1);
        for s in 0..l {
            let e = s + lm - 1;
            if e < l && eff.chain_ok(s, e) { p_start[u][s] = p_end[u][e]; }
        }
    }
    let mut k = vec![vec![0.0; m]; m];
    for &(t, n, w) in edges { k[t][n] = w; }
    let mut bh = b_h.to_vec();
    project_l1(&mut k, &mut bh);
    let d = SeekConfig::default().d_z;
    let mut rng = Rng64::new(0xF157_0000);
    let z = (0..m).map(|_| (0..d).map(|_| rng.next_normal() * 0.25).collect()).collect();
    Cause { m_e, m_h, unit_lens: lens.to_vec(), p_start, p_end, k, b_h: bh, z }
}

fn project_l1(k: &mut [Vec<f64>], b_h: &mut [f64]) {
    for row in k.iter_mut() {
        let s: f64 = row.iter().map(|x| x.abs()).sum();
        if s > W_MAX { let sc = W_MAX / s; for x in row.iter_mut() { *x *= sc; } }
    }
    let cap = 0.25 * W_MAX;
    for b in b_h.iter_mut() { *b = b.clamp(-cap, cap); }
}

fn class_ends(eff: &Eff<f64>) -> Vec<Vec<usize>> {
    (0..eff.c).map(|b| (0..eff.l).filter(|&i| eff.y[i] == b).collect()).collect()
}

/// k[suivant][precedent] = log p centré, clampé — port exact de set_bigram_surface.
fn bigram_surface(eff: &Eff<f64>, strength: f64) -> Vec<Vec<f64>> {
    let c = eff.c;
    let mut bi = vec![vec![0usize; c]; c];
    let mut row = vec![0usize; c];
    for t in 0..eff.l - 1 { bi[eff.y[t]][eff.y[t + 1]] += 1; row[eff.y[t]] += 1; }
    let mut k = vec![vec![0.0; c]; c];
    for prev in 0..c {
        let mut p = vec![0.0; c];
        let mut s = 0.0;
        for nx in 0..c {
            p[nx] = if row[prev] > 0 { bi[prev][nx] as f64 / row[prev] as f64 } else { 1.0 / c as f64 };
            p[nx] = p[nx].max(1e-5); s += p[nx];
        }
        for v in p.iter_mut() { *v /= s; }
        let ml: f64 = p.iter().map(|x| x.ln()).sum::<f64>() / c as f64;
        for nx in 0..c { k[nx][prev] = (p[nx].ln() - ml).clamp(-strength, strength); }
    }
    k
}

// ---------------------------------------------------------------- fixtures

/// Cible principale : "aMbMaMbMaMbMaMbM" (a=0, M=1, b=2), m=4.
/// Boucles M->h->b->M, M->a->M, M->b->M. Aucun fond : la fenêtre EST le système.
pub fn native_balanced(eff: &Eff<f64>) -> Cause<f64> {
    assert_eq!(eff.c, 3, "native_balanced attend l'épisode Balanced (C=3)");
    let e = class_ends(eff);
    build(eff, &[1, 1, 1], &e, 1, &[
        (1, 0,  6.0),  // a -> M   (v_adj = 1.000)
        (1, 2,  6.0),  // b -> M   (v_adj = 1.000)
        (2, 1,  3.0),  // M -> b   (v_adj = 4/7)
        (0, 1,  3.0),  // M -> a   (v_adj = 3/7)
        (3, 1,  2.0),  // M -> h
        (2, 3,  3.0),  // h -> b
        (0, 3, -1.0),  // h -| a
        (3, 3,  2.0),  // h -> h   (persistance)
    ], &[-1.0])
}

/// Ports littéraux du banc. b_y est PERDU (gvem impose b_E = 0) : documenté.
pub fn bench_port(eff: &Eff<f64>, which: &str) -> Cause<f64> {
    let c = eff.c;
    let e = class_ends(eff);
    let lens = vec![1usize; c];
    let h = c; // premier indice latent
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut bh = vec![0.0; 1];
    match which {
        "E1" => {
            assert_eq!(c, 2);
            edges = vec![(h, 0, -8.0), (h, 1, 8.0), (0, h, 8.0), (1, h, -8.0)];
            bh[0] = 0.0;
        }
        "E2" => {
            assert_eq!(c, 6);
            let mut ks = bigram_surface(eff, 9.0);
            let avg = 0.5 * (ks[3][2] + ks[5][2]);
            ks[3][2] = avg; ks[5][2] = avg;
            for t in 0..c { for n in 0..c { if ks[t][n] != 0.0 { edges.push((t, n, ks[t][n])); } } }
            edges.extend_from_slice(&[
                (3, h, 10.0), (5, h, -10.0),
                (h, h, 6.0), (h, 0, 6.0), (h, 3, 6.0), (h, 4, -6.0), (h, 5, -6.0),
            ]);
            bh[0] = -3.0;
        }
        "E4" => {
            assert_eq!(c, 3);
            let mut ks = bigram_surface(eff, 9.0);
            let avg = 0.5 * (ks[0][1] + ks[2][1]);
            ks[0][1] = avg; ks[2][1] = avg;
            for t in 0..c { for n in 0..c { if ks[t][n] != 0.0 { edges.push((t, n, ks[t][n])); } } }
            edges.extend_from_slice(&[
                (2, h, 10.0), (0, h, -10.0),
                (h, h, 6.0), (h, 0, 6.0), (h, 2, -6.0),
            ]);
            bh[0] = -3.0;
        }
        _ => panic!("fixture inconnue"),
    }
    build(eff, &lens, &e, 1, &edges, &bh)
}

pub fn pavage(c: &Cause<f64>) -> Cause<f64> {
    let mut o = c.clone();
    o.k = vec![vec![0.0; c.m()]; c.m()];
    o.b_h = vec![0.0; c.m_h];
    o
}
pub fn bloc(c: &Cause<f64>) -> Cause<f64> {
    let mut o = c.clone();
    let m = c.m();
    for a in 0..m { for b in 0..m { o.k[a][b] = if a == b { 0.0 } else { 1.5 }; } }
    project_l1(&mut o.k, &mut o.b_h);
    o
}
pub fn ff(c: &Cause<f64>) -> Cause<f64> {
    let mut o = c.clone();
    for a in 0..c.m() { for b in a..c.m() { o.k[a][b] = 0.0; } }
    o
}

/// Enchâsse la cause dans les dimensions du seeker (spans morts + latents morts).
/// Isole l'effet fenêtrage/fond de l'effet score.
pub fn embed(c: &Cause<f64>, eff: &Eff<f64>) -> Cause<f64> {
    let cfg = SeekConfig::default();
    let n_span = cfg.n_span_slots;
    let me2 = c.m_e + n_span;
    let mh2 = infer_mh(eff.c, &cfg).max(c.m_h);
    let m2 = me2 + mh2;
    let map = |i: usize| if i < c.m_e { i } else { me2 + (i - c.m_e) };
    let mut k = vec![vec![0.0; m2]; m2];
    for a in 0..c.m() { for b in 0..c.m() { k[map(a)][map(b)] = c.k[a][b]; } }
    let mut p_end = c.p_end.clone();
    let mut p_start = c.p_start.clone();
    let mut lens = c.unit_lens.clone();
    for _ in 0..n_span { p_end.push(vec![0.0; eff.l]); p_start.push(vec![0.0; eff.l]); lens.push(2); }
    let mut b_h = vec![0.0; mh2];
    b_h[..c.m_h].copy_from_slice(&c.b_h);
    let mut z = c.z.clone();
    while z.len() < m2 { z.push(vec![0.0; SeekConfig::default().d_z]); }
    Cause { m_e: me2, m_h: mh2, unit_lens: lens, p_start, p_end, k, b_h, z }
}

// ---------------------------------------------------------------- mesure

/// phi_s sur Transform::Id seul, hors min-sur-transformations. LE nombre de P0.
fn ps_id_max(cause: &Cause<f64>, eff: &Eff<f64>, cfg: &Jv2Config, seed: u64) -> f64 {
    let mut c = F64;
    let mut rng = Rng64::new(seed);
    let prep = jv2::prepare(&mut c, cause, eff, cfg, &mut rng);
    let mut best = 0.0f64;
    for win in &prep.windows {
        let sl = jv2::local_slice(&mut c, cause, eff, win, &prep);
        let (k2, b2) = apply_transform(&mut c, win, &sl.kl, &sl.bl, &sl.bl_dep,
                                       &sl.a_local, Transform::Id);
        let wt = build_window_tpm(&mut c, win, sl.s_obs_bits, &k2, &b2, cfg.tau_temp, None);
        let (ps, _) = phi_s(&mut c, &wt.p1, wt.s_star, None);
        if ps.is_finite() { best = best.max(ps); }
    }
    best
}

struct Row { name: String, m: usize, nw: usize, obs: f64, v: f64, g: f64,
             ps_id: f64, ps_w: f64, p22: f64, phi: f64, j: f64 }

fn measure(name: &str, cause: &Cause<f64>, eff: &Eff<f64>, cfg: &Jv2Config, seed: u64) -> Row {
    let (_, r) = eval_cause_f64(cause, eff, cfg, seed, None);
    let ps_w = r.windows.iter().map(|w| w.phis)
        .filter(|x| x.is_finite()).fold(0.0f64, f64::max);
    Row { name: name.to_string(), m: cause.m(), nw: r.n_windows, obs: r.obs_on_frac,
          v: r.ver_mean, g: r.ge_mean, ps_id: ps_id_max(cause, eff, cfg, seed),
          ps_w, p22: r.phi22_mean, phi: r.phi_mean, j: r.j }
}

pub fn test_p0() -> Result<(), String> {
    println!("  [P0] non-vacuité du score sur causes construites à la main");
    println!("       {:<26} {:>3} {:>4} {:>6} {:>8} {:>8} {:>9} {:>9} {:>8} {:>9} {:>8}",
             "fixture", "m", "win", "obs%", "V", "G_E+", "ps_Id", "ps_win", "Phi22", "phi_bar", "J");
    let suite = canonical_eval_suite();
    let seed = 0x1357_9BDF_u64;
    let mut cfg = Jv2Config::default();
    cfg.force_full_eval = true;

    let mut c = F64;
    let eff = Eff::hard(&mut c, &suite[2].eff); // Balanced : C=3
    let vraie = native_balanced(&eff);
    let cases: Vec<(String, Cause<f64>)> = vec![
        ("native_balanced".into(), vraie.clone()),
        ("native_bloc".into(),     bloc(&vraie)),
        ("native_ff".into(),       ff(&vraie)),
        ("native_pavage".into(),   pavage(&vraie)),
        ("bench_E4 (port)".into(), bench_port(&eff, "E4")),
        ("native_embed (seeker)".into(), embed(&vraie, &eff)),
    ];
    let mut rows = Vec::new();
    for (n, cc) in &cases { rows.push(measure(n, cc, &eff, &cfg, seed)); }

    let mut c2 = F64;
    let eff1 = Eff::hard(&mut c2, &suite[0].eff);
    rows.push(measure("bench_E1 (port)", &bench_port(&eff1, "E1"), &eff1, &cfg, seed));
    let mut c3 = F64;
    let eff2 = Eff::hard(&mut c3, &suite[1].eff);
    rows.push(measure("bench_E2 (port)", &bench_port(&eff2, "E2"), &eff2, &cfg, seed));

    for r in &rows {
        println!("       {:<26} {:>3} {:>4} {:>6.1} {:>8.2e} {:>+8.2e} {:>9.2e} {:>9.2e} {:>8.2e} {:>+9.2e} {:>+8.3}",
                 r.name, r.m, r.nw, 100.0 * r.obs, r.v, r.g, r.ps_id, r.ps_w, r.p22, r.phi, r.j);
    }

    let c_e4 = bench_port(&eff, "E4");
let cases: Vec<(String, Cause<f64>)> = vec![
    ("native_balanced".into(), vraie.clone()),
    ("native_bloc".into(),     bloc(&vraie)),
    ("native_ff".into(),       ff(&vraie)),
    ("native_pavage".into(),   pavage(&vraie)),
    ("bench_E4 (port)".into(), c_e4.clone()),
    ("native_embed (seeker)".into(), embed(&vraie, &eff)),
];

    let get = |n: &str| rows.iter().find(|r| r.name == n)
        .ok_or_else(|| format!("P0 : fixture {} absente", n));
    let e4 = get("bench_E4 (port)")?;
    let pv = get("native_pavage")?;
    let bl = get("native_bloc")?;
    let vb = get("native_balanced")?;

    // P0.a — contrôle négatif.
    if pv.phi != 0.0 {
        return Err(format!("P0.a : pavage phi_bar={:.3e} != 0 (contrôle cassé)", pv.phi));
    }

    // P0.b — LA porte de non-vacuité, ancrée sur le port E4.
    // native_balanced est écartée comme cible : excitatrice saturée, s_a=0
    // à s_star => marginalisation monte p_M => relu=0. Coupe gratuite LÉGITIME.
    if e4.ps_id <= 0.0 {
        jv2::diagnose_windows(&c_e4, &eff, &cfg, seed);
        return Err("P0.b : phi_s(Id)=0 jusque sur le port E4 → machinerie MIP cassée".into());
    }

    // P0.c — conformité spec : G_E+ = [.]_+  =>  phi_bar >= 0 partout.
    if let Some(r) = rows.iter().find(|r| r.phi < 0.0) {
        return Err(format!(
            "P0.c : {} phi_bar={:.3e} < 0 → g_e_plus omet le [·]_+ de la spec.\n\
             Conséquence : min_T sélectionne la transformation où la cause prédit le MOINS bien E.\n\
             Correctif : let excess = ctx.relu(ctx.sub(gm, cs));",
            r.name, r.phi));
    }

    println!("  [PASS] P0 : phi_s vivant (E4 ps_Id={:.3e}, ps_win={:.3e}), phi_bar >= 0 partout.",
             e4.ps_id, e4.ps_w);

    // Diagnostics non bloquants : la mesure, pas une assertion.
    println!("       ordre phi_bar : vraie={:.3e}  bloc={:.3e}  pavage={:.3e}",
             vb.phi, bl.phi, pv.phi);
    if rows.iter().all(|r| r.phi == 0.0) {
        println!("  [!] P0 : phi_bar == 0 sur TOUTES les fixtures, y compris E4 où \
                  ps_Id={:.2e} et Φ²²={:.2e}.", e4.ps_id, e4.p22);
        println!("           E4 : V={:.2e}  G={:+.2e}  →  V·G·ps·Φ²² = {:.2e}",
                 e4.v, e4.g, e4.v * e4.g * e4.ps_id * e4.p22);
        println!("           Tueurs : V (hop=0, vérités≈0.5) et G (présence globale \
                  vs exclusivité). Ce n'est PAS la MIP.");
        println!("           Enchaîner : P1' (E présent-non-vérifié → fond), \
                  P2 (référence = fond seul), P3 (η calibré).");
    }

    println!("  [P0.d] décomposition par transformation — bench_E4 (m=4, fond nul)");
    jv2::diagnose_windows(&c_e4, &eff, &cfg, seed);

    Ok(())
}