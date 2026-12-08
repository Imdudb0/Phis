mod autodiff;
mod calc;
mod iit;
mod jv2;
mod projection;
mod ptgrs;
mod seeker;
mod store;
mod train;
mod veracity;
mod windows;

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;

use autodiff::{Rng64, Tape};
use calc::{Calc, F64, OnTape};
use jv2::{eval_cause_f64, eval_trajectory_tape, Jv2Config, Jv2Report};
use projection::{eval_projection, unit_profiles, unfold, ProjConfig};
use seeker::{seek, SeekConfig, SeekParams};
use train::{run_training, TrainConfig};
use veracity::{Cause, Eff};
use iit::test_cut_exactness;

fn usage() {
    eprintln!("Phisharp v3 — compréhension par abduction (Rust pur, CPU)");
    eprintln!("  phisharp train [--steps N] [--batch N] [--lr F] [--lambda-cat F] [--cat-warmup N]");
    eprintln!("                 [--lambda-rel F] [--eval-every N] [--t-seek N] [--tau F]");
    eprintln!("                 [--force-full-eval] [--seed U] [--out out/sharp.phis]");
    eprintln!("  phisharp ask --model out/sharp.phis --file perceived.eff [--verbose]");
    eprintln!("  phisharp test");
}

// ===========================================================================
// ask : AUCUNE coupure, AUCUN appel à iit/jv2. Champ de recherche + dépliement.
// ===========================================================================

fn run_ask(model: &PathBuf, file: &PathBuf, verbose: bool) -> io::Result<()> {
    let params = store::load(model)?;
    let bytes = fs::read(file)?;
    if bytes.len() < 2 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "perceived.eff : >= 2 octets"));
    }
    let mut c = F64;
    let eff = Eff::hard(&mut c, &bytes);
    let p = SeekParams::lift(&mut c, &params);

    // seed dérivée de la STRUCTURE (rangs de classes), pas des identités d'octets
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &cls in &eff.y { h ^= cls as u64; h = h.wrapping_mul(0x0100_0000_01B3); }
    let mut rng = Rng64::new(h);

    let tr = seek(&mut c, &p, &eff, &mut rng);
    if tr.causes.is_empty() {
        return Err(io::Error::new(io::ErrorKind::Other, "aucun checkpoint produit"));
    }
    let cause = &tr.causes[tr.causes.len() - 1];
    let prof = unit_profiles(&mut c, &eff, cause);
    let max_out = bytes.len().clamp(8, 256);
    let unf = unfold(&mut c, &p, cause, &tr.rho_final, &eff, &prof, max_out);

    if verbose {
        let d = &tr.diag[tr.diag.len() - 1];
        eprintln!("[ask] L={} C={} Me={} Mh={} | nnz={} obs_on={} spans_purs={} R_rel={:.3} | |Y|={}",
                  eff.l, eff.c, cause.m_e, cause.m_h, d.nnz, d.obs_on, d.spans_pure, d.r_rel, unf.bytes.len());
        eprintln!("[ask] phi_sharp NON calculé (entraînement uniquement)");
    }
    let mut out = io::stdout().lock();
    out.write_all(&unf.bytes)?;
    out.flush()
}

// ===========================================================================
// tests permanents
// ===========================================================================

fn mk_cause(base: &Cause<f64>, mode: &str) -> Cause<f64> {
    let m = base.m();
    let mut k = vec![vec![0.0f64; m]; m];
    match mode {
        "pavage" => {}
        "bloc" => { for a in 0..m { for b in 0..m { if a != b { k[a][b] = 1.5; } } } }
        "ff" => { for a in 0..m { for b in 0..a { k[a][b] = base.k[a][b]; } } }
        "self" => { for a in 0..m { k[a][a] = 2.0; } }
        _ => k = base.k.clone(),
    }
    Cause {
        m_e: base.m_e, m_h: base.m_h, unit_lens: base.unit_lens.clone(),
        p_start: base.p_start.clone(), p_end: base.p_end.clone(),
        k, b_h: if mode == "pavage" { vec![0.0; base.m_h] } else { base.b_h.clone() },
        z: base.z.clone(),
    }
}

/// Référence f64 complète (k=1) : sert à T1 et T3.
fn full_j_f64(
    p: &SeekParams<f64>, bytes: &[u8], jc: &Jv2Config, pc: &ProjConfig,
    sd: u64, es: u64, lcat: f64,
) -> (f64, f64, f64) {
    let mut c = F64;
    let eff = Eff::hard(&mut c, bytes);
    let pf = SeekParams::lift(&mut c, p);
    let mut r = Rng64::new(sd);
    let tr = seek(&mut c, &pf, &eff, &mut r);
    let last = tr.causes.len() - 1;
    let (j, rep) = eval_cause_f64(&tr.causes[last], &eff, jc, es, None);
    let (pv, _) = eval_projection(&mut c, &pf, p, &tr.causes[last], &tr.rho_final,
                                  &eff, &rep, jc, pc, es ^ 0x9E37_79B9);
    (j + lcat * pv, j, pv)
}

fn tests() -> Result<(), String> {
    println!("==========================================================================");
    println!("PHISHARP v3 — TESTS PERMANENTS");
    println!("==========================================================================");

    let mut cfg = SeekConfig::default();
    cfg.t_steps = 3;
    cfg.checkpoints = [3, 3, 3]; // k=1 : référence f64 exacte disponible
    let mut jc = Jv2Config::default();
    jc.tau_temp = cfg.tau_temp;
    let pc = ProjConfig::default();
    let mut rng = Rng64::new(0x1234_5678_9ABC_DEF0);
    let params = SeekParams::init_random(cfg, &mut rng);
    let suite = ptgrs::canonical_eval_suite();
    let bytes = &suite[1].eff;
    let (sd, es, lcat) = (0xAAAA_BBBB_CCCC_DDDD_u64, 0x1357_9BDF, 0.5_f64);

    // ---- T1 : f64 vs tape, BIT À BIT -------------------------------------
    let (j_ref, phi_ref, cat_ref) = full_j_f64(&params, bytes, &jc, &pc, sd, es, lcat);
    let j_tape = {
        let mut tape = Tape::with_capacity(1 << 20);
        let pv = params.to_vars(&mut tape);
        let (jv, trep, projv) = {
            let (eff, tr) = {
                let mut ctx = OnTape::new(&mut tape);
                let eff = Eff::hard(&mut ctx, bytes);
                let mut r = Rng64::new(sd);
                let tr = seek(&mut ctx, &pv, &eff, &mut r);
                (eff, tr)
            };
            let (jv, trep) = eval_trajectory_tape(&mut tape, &tr.causes, &tr.times, &eff, &jc, es);
            let last = tr.causes.len() - 1;
            let rep: &Jv2Report = &trep.ck[last];
            let (pv2, _) = {
                let mut ctx = OnTape::new(&mut tape);
                eval_projection(&mut ctx, &pv, &params, &tr.causes[last],
                                &tr.rho_final, &eff, rep, &jc, &pc, es ^ 0x9E37_79B9)
            };
            (jv, trep, pv2)
        };
        let _ = trep;
        let s = tape.scale(projv, lcat);
        let root = tape.add(jv, s);
        tape.val(root)
    };
    println!("  [T1] f64={:.17e}  tape={:.17e}  égalité stricte : {}", j_ref, j_tape, j_ref == j_tape);
    if j_ref != j_tape {
        return Err(format!("T1 : forward et rejeu divergent (delta={:.3e})", (j_ref - j_tape).abs()));
    }
    println!("  [PASS] T1 : f64 == tape bit à bit (phi={:.6}, P_cat={:.6}).", phi_ref, cat_ref);

    // ---- T2 : lemme de court-circuit -------------------------------------
    {
        let mut c = F64;
        let eff = Eff::hard(&mut c, bytes);
        let pf = SeekParams::lift(&mut c, &params);
        let mut r = Rng64::new(sd);
        let tr = seek(&mut c, &pf, &eff, &mut r);
        jv2::test_shortcircuit_exact(&tr.causes[tr.causes.len() - 1], &eff, &jc)?;
    }

    // ---- T3 : différences finies sur toute la chaîne ----------------------
    {
        let mut tape = Tape::with_capacity(1 << 20);
        let pv = params.to_vars(&mut tape);
        let root = {
            let (eff, tr) = {
                let mut ctx = OnTape::new(&mut tape);
                let eff = Eff::hard(&mut ctx, bytes);
                let mut r = Rng64::new(sd);
                let tr = seek(&mut ctx, &pv, &eff, &mut r);
                (eff, tr)
            };
            let (jv, trep) = eval_trajectory_tape(&mut tape, &tr.causes, &tr.times, &eff, &jc, es);
            let last = tr.causes.len() - 1;
            let rep: &Jv2Report = &trep.ck[last];
            let (pv2, _) = {
                let mut ctx = OnTape::new(&mut tape);
                eval_projection(&mut ctx, &pv, &params, &tr.causes[last],
                                &tr.rho_final, &eff, rep, &jc, &pc, es ^ 0x9E37_79B9)
            };
            let s = tape.scale(pv2, lcat);
            tape.add(jv, s)
        };
        let g = pv.extract_grads(&tape.backward(root));
        let l = &params.lay;
        let probes = [
            ("b_span_gate[2]", l.b_span_gate + 2),
            ("w_to[0]",        l.w_to),
            ("w_bwd[0]",       l.w_bwd),
            ("psi_w1[0]",      l.psi_w1),
            ("eta_k_raw",      l.eta_k_raw),
            ("gamma_u_raw",    l.gamma_u_raw),
            ("out_w_z[0]",     l.out_w_z),
            ("out_tau_e",      l.out_tau_e),
        ];
        let eps = 1e-6;
        let mut worst = 0.0f64;
        for &(name, idx) in &probes {
            let mut pp = params.clone(); pp.v[idx] += eps;
            let mut pm = params.clone(); pm.v[idx] -= eps;
            let fd = (full_j_f64(&pp, bytes, &jc, &pc, sd, es, lcat).0
                    - full_j_f64(&pm, bytes, &jc, &pc, sd, es, lcat).0) / (2.0 * eps);
            let an = g[idx];
            let err = (an - fd).abs() / an.abs().max(fd.abs()).max(1e-6);
            worst = worst.max(err);
            println!("  [T3] {:<15} an={:+.6e} fd={:+.6e} err={:.2e}", name, an, fd, err);
            if err > 2e-3 {
                return Err(format!("T3 : gradient faux sur {} (err={:.3e}). Si une sélection \
                                    Danskin a basculé sous ±eps, c'est information, pas bug : \
                                    relancer avec eps=1e-7.", name, err));
            }
        }
        println!("  [PASS] T3 : chaîne complète seeker->jv2->projection, err_max={:.2e}.", worst);
    }

    // ---- T4 : zéros structurels ------------------------------------------
    {
        let mut c = F64;
        let eff = Eff::hard(&mut c, bytes);
        let pf = SeekParams::lift(&mut c, &params);
        let mut r = Rng64::new(sd);
        let tr = seek(&mut c, &pf, &eff, &mut r);
        let base = &tr.causes[tr.causes.len() - 1];
        for mode in ["pavage", "ff", "self"] {
            let cand = mk_cause(base, mode);
            let (_, rep) = eval_cause_f64(&cand, &eff, &jc, es, None);
            println!("  [T4] {:<7} phi_bar={:.3e} R_rel={:.6} dead={}/{}",
                     mode, rep.phi_mean, rep.r_rel, rep.n_dead, rep.n_windows);
            if rep.phi_mean != 0.0 {
                return Err(format!("T4 : {} devrait donner phi_bar == 0 exactement, obtenu {:.3e}",
                                   mode, rep.phi_mean));
            }
            if mode == "pavage" && (rep.r_rel - 1.0).abs() > 1e-12 {
                return Err(format!("T4 : pavage R_rel devrait valoir 1, obtenu {:.6}", rep.r_rel));
            }
        }
        // G_E+ au pavage : 0.5^n est exact, mais exp((1/n)·ln(·)) peut rendre
        // 0.5 ± 1 ulp. On tolère 1e-12 ; phi_s reste EXACTEMENT nul (ratio == 1).
        let pav = mk_cause(base, "pavage");
        let (_, rep) = eval_cause_f64(&pav, &eff, &jc, es, None);
        if rep.ge_mean.abs() > 1e-12 {
            return Err(format!("T4 : G_E+ pavage = {:.3e}", rep.ge_mean));
        }
        println!("  [PASS] T4 : pavage / feedforward / self-loops => phi_bar = 0 exactement.");
    }

    {
    // T9 : une cause intégrée doit donner Φ²² > 0 et φ_s > 0.
    // Sans ce test, un facteur identiquement nul passe T4 par vacuité.
    let mut c = F64;
    let n = 3usize;
    let mut k = vec![vec![0.0f64; n]; n];
    k[2][0] = 0.7; k[0][2] = 0.7;   // E0 <-> H
    k[2][1] = 0.7; k[1][2] = 0.7;   // E1 <-> H
    let sys = iit::BinSys { n, k, b: vec![0.0; n], tau: 0.70 };
    let p1 = iit::build_p1(&mut c, &sys);
    let mut n_live = 0usize;
    let mut best22 = 0.0f64;
    let mut best_s = 0.0f64;
    for s in 0..(1usize << n) {
        let (v22, mt) = iit::phi22(&mut c, &p1, s, None);
        let (vs, _) = iit::phi_s(&mut c, &p1, s, None);
        n_live += mt.iter().filter(|m| !m.dead).count();
        best22 = best22.max(v22);
        best_s = best_s.max(vs);
    }
    println!("  [T9] réciproque E<->H : max Φ²²={:.3e}  max phi_s={:.3e}  mécanismes vivants={}",
             best22, best_s, n_live);
    if best22 <= 0.0 || n_live == 0 {
        return Err("T9 : Φ²² identiquement nul sur une cause réciproque intégrée. \
                    Un facteur de φ_sharp est mort en dur (vacuité).".into());
    }
    if best_s <= 0.0 {
        return Err("T9 : phi_s identiquement nul sur une cause réciproque intégrée.".into());
    }
    println!("  [PASS] T9 : non-vacuité (Φ²² et phi_s strictement positifs).");
}

    {
        let mut c = F64;
        let eff = Eff::hard(&mut c, bytes);
        let pf = SeekParams::lift(&mut c, &params);
        let mut r = Rng64::new(sd);
        let tr = seek(&mut c, &pf, &eff, &mut r);
        jv2::diagnose_windows(&tr.causes[tr.causes.len() - 1], &eff, &jc, es);
    }

    // ---- T5 : équivariance par permutation d'alphabet ---------------------
    {
        let mut perm: Vec<u8> = (0u8..=255).collect();
        Rng64::new(0xFACE_B00C).shuffle(&mut perm);
        let permuted: Vec<u8> = bytes.iter().map(|&b| perm[b as usize]).collect();
        let run = |b: &[u8]| -> (f64, Vec<u8>) {
            let mut c = F64;
            let eff = Eff::hard(&mut c, b);
            let pf = SeekParams::lift(&mut c, &params);
            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
            for &cls in &eff.y { h ^= cls as u64; h = h.wrapping_mul(0x0100_0000_01B3); }
            let mut r = Rng64::new(h);
            let tr = seek(&mut c, &pf, &eff, &mut r);
            let last = tr.causes.len() - 1;
            let (_, rep) = eval_cause_f64(&tr.causes[last], &eff, &jc, es, None);
            let prof = unit_profiles(&mut c, &eff, &tr.causes[last]);
            let u = unfold(&mut c, &pf, &tr.causes[last], &tr.rho_final, &eff, &prof, 24);
            (rep.phi_mean, u.bytes)
        };
        let (p1, y1) = run(bytes);
        let (p2, y2) = run(&permuted);
        let y1p: Vec<u8> = y1.iter().map(|&b| perm[b as usize]).collect();
        println!("  [T5] |Δphi|={:.2e}  perm(Y1)==Y2 : {}", (p1 - p2).abs(), y1p == y2);
        if (p1 - p2).abs() > 1e-12 || y1p != y2 {
            return Err("T5 : invariance par permutation d'alphabet violée".into());
        }
        println!("  [PASS] T5 : équivariance exacte.");
    }

    // ---- T7 : sensibilité structurelle de la couche d'ancrage ----------------
// T5 prouve l'invariance sous permutation d'alphabet (identité = variable muette).
// T7 prouve la converse : casser une RELATION doit changer J. Sinon phi# est
// détaché du réel et toute la couche d'ancrage est décorative.
{
    let mut c = F64;
    let eff = Eff::hard(&mut c, bytes);
    let pf = SeekParams::lift(&mut c, &params);
    let mut r = Rng64::new(sd);
    let tr = seek(&mut c, &pf, &eff, &mut r);
    let last = tr.causes.len() - 1;
    let (_, rep0) = eval_cause_f64(&tr.causes[last], &eff, &jc, es, None);

    // (a) E doit être identique sous deux Theta differents : signature sans params.
    let mut c2 = F64;
    let eff2 = Eff::hard(&mut c2, bytes);
    if eff.y != eff2.y || eff.adj != eff2.adj {
        return Err("T7 : la couche d'ancrage depend du contexte de calcul".into());
    }

    // (b) casser une relation : transposer deux positions de classes differentes.
    let mut broken = bytes.clone();
    let mut swapped = false;
    for i in 0..broken.len() - 1 {
        if broken[i] != broken[i + 1] { broken.swap(i, i + 1); swapped = true; break; }
    }
    if !swapped { return Err("T7 : episode a une seule classe, test non applicable".into()); }

    let mut c3 = F64;
    let eff3 = Eff::hard(&mut c3, &broken);
    let pf3 = SeekParams::lift(&mut c3, &params);
    let mut r3 = Rng64::new(sd);
    let tr3 = seek(&mut c3, &pf3, &eff3, &mut r3);
    let l3 = tr3.causes.len() - 1;
    let (_, rep1) = eval_cause_f64(&tr3.causes[l3], &eff3, &jc, es, None);

    let d_phi = (rep0.phi_mean - rep1.phi_mean).abs();
    let d_rel = (rep0.r_rel - rep1.r_rel).abs();
    println!("  [T7] transposition : |Δphi_bar|={:.3e}  |ΔR_rel|={:.3e}", d_phi, d_rel);
    if d_rel <= 1e-12 {
        return Err(format!(
            "T7 : R_rel INSENSIBLE a la structure de E (Δ={:.3e}). \
             La couche d'ancrage ne mord pas dans J : phi# est decouple du reel.", d_rel));
    }
    println!("  [PASS] T7 : l'ancrage est figé ET entre dans J.");
}

    // ---- T6 : sérialisation ----------------------------------------------
    {
        let tmp = env::temp_dir().join("phisharp_v3_selftest.phis");
        store::save(&params, &tmp).map_err(|e| format!("save: {}", e))?;
        let back = store::load(&tmp).map_err(|e| format!("load: {}", e))?;
        let _ = fs::remove_file(&tmp);
        if back.v != params.v { return Err("T6 : cycle save/load non identique".into()); }
        println!("  [PASS] T6 : {} paramètres, bit à bit.", params.v.len());
    }

    test_cut_exactness();

    println!("==========================================================================");
    println!("TOUS LES TESTS PASSENT (6/6)");
    println!("==========================================================================");
    Ok(())
}

// ===========================================================================

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 { usage(); process::exit(1); }
    match args[1].as_str() {
        "train" => {
            let mut t = TrainConfig::default();
            let mut i = 2;
            while i < args.len() {
                let key = args[i].as_str();
                let mut num = |i: &mut usize| -> Option<f64> {
                    *i += 1; args.get(*i).and_then(|s| s.parse().ok())
                };
                match key {
                    "--steps"      => { if let Some(v) = num(&mut i) { t.steps = v as usize; } }
                    "--batch"      => { if let Some(v) = num(&mut i) { t.batch_size = (v as usize).max(1); } }
                    "--lr"         => { if let Some(v) = num(&mut i) { t.lr = v; } }
                    "--lambda-cat" => { if let Some(v) = num(&mut i) { t.lambda_cat_max = v; } }
                    "--cat-warmup" => { if let Some(v) = num(&mut i) { t.cat_warmup = v as usize; } }
                    "--lambda-rel" => { if let Some(v) = num(&mut i) { t.jcfg.lambda_rel = v; } }
                    "--eval-every" => { if let Some(v) = num(&mut i) { t.eval_every = (v as usize).max(1); } }
                    "--t-seek" | "--t-steps" => {
                        if let Some(v) = num(&mut i) {
                            let n = (v as usize).max(1);
                            t.seek_cfg.t_steps = n;
                            t.seek_cfg.checkpoints = [(n + 2) / 3, (2 * n + 2) / 3, n];
                        }
                    }
                    "--tau" => {
                        if let Some(v) = num(&mut i) {
                            t.seek_cfg.tau_temp = v; t.jcfg.tau_temp = v; // (C16)
                        }
                    }
                    "--force-full-eval" => { t.jcfg.force_full_eval = true; }
                    "--seed" => { if let Some(v) = num(&mut i) { t.seed = v as u64; } }
                    "--out"  => { i += 1; if let Some(p) = args.get(i) { t.out_path = PathBuf::from(p); } }
                    other => { eprintln!("option inconnue: {}", other); usage(); process::exit(1); }
                }
                i += 1;
            }
            if let Err(e) = run_training(&t) { eprintln!("erreur train: {}", e); process::exit(1); }
        }
        "ask" => {
            let (mut m, mut f, mut v) = (None, None, false);
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => { i += 1; m = args.get(i).map(PathBuf::from); }
                    "--file"  => { i += 1; f = args.get(i).map(PathBuf::from); }
                    "--verbose" => { v = true; }
                    other => { eprintln!("option inconnue: {}", other); usage(); process::exit(1); }
                }
                i += 1;
            }
            let (Some(m), Some(f)) = (m, f) else {
                eprintln!("`ask` exige --model et --file"); process::exit(1);
            };
            if let Err(e) = run_ask(&m, &f, v) { eprintln!("erreur ask: {}", e); process::exit(1); }
        }
        "test" => { if let Err(e) = tests() { eprintln!("ÉCHEC: {}", e); process::exit(1); } }
        _ => { usage(); process::exit(1); }
    }
}