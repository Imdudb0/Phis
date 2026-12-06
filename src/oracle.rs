use crate::autodiff::Rng64;
use crate::diag::{purity_terms, span_diag, unit_bits, format_slot};
use crate::model::{infer_span_slots_for_seq, ModelConfig, Params, SculptedCauseF64};
use crate::phi_sharp::eval_phi_sharp_f64;
use crate::seeker::seek_fast;
use crate::seq::{build_seq_data, segment_from_anchors, HardSoftSeq, SeqData};

fn cls(seq: &SeqData, b: u8) -> Option<usize> {
    seq.class_to_byte.iter().position(|&x| x == b)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    True,
    Pavage,
    Bloc,
    FeedForward,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::True => "oracle",
            Kind::Pavage => "pavage",
            Kind::Bloc => "bloc",
            Kind::FeedForward => "feedfwd",
        }
    }
}

/// Un bit latent : latch sur set_on / reset_on, tient ailleurs,
/// et départage when0 (h=0) vs when1 (h=1).
#[derive(Clone, Copy)]
pub struct Alt {
    pub set_on: u8,
    pub reset_on: u8,
    pub when0: u8,
    pub when1: u8,
}

pub struct Case {
    pub name: &'static str,
    pub bytes: &'static [u8],
    pub spans: &'static [&'static [u8]],
    pub alt: Option<Alt>,
    pub m_h: usize,
}

/// Cause construite à la main. Aucun chercheur, aucun entraînement.
pub fn build(
    seq: &SeqData,
    spans: &[&[u8]],
    m_h: usize,
    alt: Option<&Alt>,
    kind: Kind,
    cfg: &ModelConfig,
) -> SculptedCauseF64 {
    let l = seq.y.len();
    let c = seq.c;
    let rows: Vec<Vec<f64>> = (0..l)
        .map(|p| (0..c).map(|k| if seq.y[p] == k { 1.0 } else { 0.0 }).collect())
        .collect();
    let adj = vec![true; l.saturating_sub(1)];

    // --- ancrage des spans (forcé : c'est l'oracle) ---
    let mut pats: Vec<Vec<usize>> = Vec::new();
    for pat in spans {
        if pat.len() < 2 {
            continue;
        }
        let mut v = Vec::new();
        let mut ok = true;
        for &b in pat.iter() {
            match cls(seq, b) {
                Some(k) => v.push(k),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            pats.push(v);
        }
    }
    let m_span = pats.len();
    let m_e = c + m_span;

    let mut p_end = vec![vec![0.0; l]; m_e];
    let mut p_start = vec![vec![0.0; l]; m_e];
    let mut unit_lens = vec![1usize; m_e];
    let mut span_purity = vec![1.0f64; m_e];
    for k in 0..c {
        for p in 0..l {
            p_end[k][p] = rows[p][k];
            p_start[k][p] = rows[p][k];
        }
    }
    for (s, pat) in pats.iter().enumerate() {
        let m = c + s;
        let lm = pat.len();
        unit_lens[m] = lm;
        if lm <= l {
            for st in 0..=(l - lm) {
                if (0..lm).all(|o| seq.y[st + o] == pat[o]) {
                    p_end[m][st + lm - 1] = 1.0;
                }
            }
        }
        for p in 0..l {
            p_start[m][p] = if p + lm <= l { p_end[m][p + lm - 1] } else { 0.0 };
        }
        // pureté honnête, pas 1.0 arbitraire
        let (_, _, eff) = purity_terms(&rows, &adj, &p_end[m], lm);
        span_purity[m] = eff;
    }

    let unit_seq = segment_from_anchors(
        &rows, &adj, &p_end, &unit_lens, &span_purity, c, seq.byte_denom_bits,
    );

    // --- câblage causal ---
    let mut k_ee = vec![vec![0.0; m_e]; m_e];
    let mut k_eh = vec![vec![0.0; m_h]; m_e];
    let mut b_e = vec![0.0; m_e];
    let mut k_he = vec![vec![0.0; m_e]; m_h];
    let mut k_hh = vec![vec![0.0; m_h]; m_h];
    let mut b_h = vec![0.0; m_h];

    match kind {
        Kind::Pavage => {} // K = 0, b = 0 : un nœud par classe, aucune arête
        Kind::Bloc => {
            let g = 6.0;
            for a in 0..m_e {
                for b in 0..m_e {
                    k_ee[a][b] = g;
                }
                for j in 0..m_h {
                    k_eh[a][j] = g;
                }
            }
            for i in 0..m_h {
                for a in 0..m_e {
                    k_he[i][a] = g;
                }
                for j in 0..m_h {
                    k_hh[i][j] = g;
                }
            }
        }
        Kind::True | Kind::FeedForward => {
            // structure déterministe dans K_EE, depuis le bigramme d'unités
            let s_ee = 3.0;
            for src in 0..m_e {
                let mut probs = vec![0.0; m_e];
                let mut sum = 0.0;
                for dst in 0..m_e {
                    probs[dst] = unit_seq.p_bi[src][dst].max(1e-3);
                    sum += probs[dst];
                }
                for p in probs.iter_mut() {
                    *p /= sum;
                }
                let mean_log: f64 =
                    probs.iter().map(|p| p.ln()).sum::<f64>() / m_e as f64;
                for dst in 0..m_e {
                    // clamp ±4 puis ×3 => |K| <= 12 = w_max_l1
                    k_ee[dst][src] = s_ee * (probs[dst].ln() - mean_log).clamp(-4.0, 4.0);
                }
            }
            if let Some(a) = alt {
                let u_set = cls(seq, a.set_on);
                let u_res = cls(seq, a.reset_on);
                let u_w0 = cls(seq, a.when0);
                let u_w1 = cls(seq, a.when1);
                let g_eh = 8.0;
                if let (Some(w0), Some(w1)) = (u_w0, u_w1) {
                    k_eh[w0][0] = -g_eh;
                    k_eh[w1][0] = g_eh;
                    b_e[w0] += g_eh * 0.5;
                    b_e[w1] -= g_eh * 0.5;
                }
                // FeedForward : H->E existe, E->H n'existe pas. b_h=0 => h==0.5 constant.
                if kind == Kind::True {
                    let g_he = 6.0;
                    let g_hh = 6.0; // 6 + 6 = 12 = budget L1 exact
                    b_h[0] = -g_hh * 0.5;
                    k_hh[0][0] = g_hh;
                    if let Some(r) = u_res {
                        k_he[0][r] = -g_he;
                    }
                    if let Some(s) = u_set {
                        k_he[0][s] = g_he;
                    }
                }
            }
        }
    }

    // gates de spans, même sémantique que seek_fast
    let mut unit_gates = vec![1.0; m_e];
    for m in c..m_e {
        let occs = &unit_seq.unit_occ_ends[m];
        let g = if occs.is_empty() {
            span_purity[m]
        } else {
            let mean: f64 =
                occs.iter().map(|&e| p_end[m][e]).sum::<f64>() / occs.len() as f64;
            (span_purity[m] * mean).clamp(0.0, 1.0)
        };
        unit_gates[m] = g;
        for j in 0..m_h {
            k_eh[m][j] *= g;
            k_he[j][m] *= g;
        }
        for n in 0..m_e {
            k_ee[m][n] *= g;
            k_ee[n][m] *= g;
        }
    }

    let _ = cfg;
    SculptedCauseF64 {
        c_bytes: c,
        m_span,
        m_e,
        m_h,
        p_start,
        p_end,
        unit_lens,
        span_purity,
        unit_gates,
        unit_seq,
        k_ee,
        k_eh,
        b_e,
        k_he,
        k_hh,
        b_h,
        z_e: vec![vec![0.0; cfg.d_z]; m_e],
        z_h: vec![vec![0.0; cfg.d_z]; m_h],
        rho_e: vec![vec![0.0; 3]; m_e],
        rho_h: vec![vec![0.0; 3]; m_h],
    }
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "Bridge",
            bytes: b"aMNcbMNdaMNcbMNdaMNcbMNd",
            spans: &[b"MN"],
            alt: Some(Alt { set_on: b'b', reset_on: b'a', when0: b'c', when1: b'd' }),
            m_h: 2,
        },
        Case {
            name: "Balanced",
            bytes: b"aMbMaMbMaMbMaMbM",
            spans: &[],
            alt: Some(Alt { set_on: b'b', reset_on: b'a', when0: b'b', when1: b'a' }),
            m_h: 2,
        },
        // Ambiguïté de SURFACE : deux termes 2-octets à préfixe partagé,
        // ordre déterministe. Les spans résolvent tous les bits.
        Case {
            name: "Homonymic",
            bytes: b"xpxqxpxqxpxq",
            spans: &[b"xp", b"xq"],
            alt: Some(Alt { set_on: b'p', reset_on: b'q', when0: b'p', when1: b'q' }),
            m_h: 2,
        },
    ]
}

pub fn run_bench(model: Option<&Params>) -> Result<(), String> {
    let cfg = model.map(|p| p.cfg).unwrap_or_default();
    println!("==========================================================================================");
    println!("ORACLE BENCH — causes construites à la main, phi# exact, aucun entraînement");
    println!("seeker = {}", if model.is_some() { "modèle fourni" } else { "params aléatoires (réf.)" });
    println!("==========================================================================================");
    println!(
        "{:<12} {:<9} {:<8} | {:>7} {:>7} {:>7} {:>7} | {:>6} {:>5} | {:>3} {:>4} | {:>7} {:>7} {:>6}",
        "cas", "variante", "cause", "phi#", "S_Id", "S_dep", "S_ref", "G_abd", "eta",
        "W", "spU", "Bbytes", "Bunits", "head"
    );
    println!("------------------------------------------------------------------------------------------");

    let owned;
    let params = match model {
        Some(p) => p,
        None => {
            let mut rng = Rng64::new(0x1234_5678_9ABC_DEF0);
            owned = Params::init_random(cfg, &mut rng);
            &owned
        }
    };

    for case in cases() {
        let seq = build_seq_data(case.bytes);
        let mut variants: Vec<(&str, Vec<&[u8]>)> = vec![("bytes", vec![])];
        if !case.spans.is_empty() {
            variants.push(("span", case.spans.to_vec()));
        }
        for (vlabel, spans) in &variants {
            for kind in [Kind::True, Kind::Pavage, Kind::Bloc, Kind::FeedForward] {
                let cause = build(&seq, spans, case.m_h, case.alt.as_ref(), kind, &cfg);
                let rep = eval_phi_sharp_f64(&cause, &cfg, 0);
                let ub = unit_bits(&cause.unit_seq);
                let bb = seq.byte_denom_bits;
                let head = ((bb - ub) / bb.max(1e-12)).clamp(0.0, 1.0);
                println!(
                    "{:<12} {:<9} {:<8} | {:>+7.4} {:>+7.3} {:>+7.3} {:>+7.3} | {:>+6.3} {:>5.3} | {:>3} {:>4} | {:>7.3} {:>7.3} {:>6.3}",
                    case.name, vlabel, kind.label(),
                    rep.phi_sharp, rep.s_id_avg, rep.s_dep_avg, rep.s_ref_avg,
                    rep.g_abd_avg, rep.eta_max_avg,
                    rep.num_windows, cause.unit_seq.num_multi_byte_used,
                    bb, ub, head
                );
            }
            // colonne seeker, même variante
            let hseq = HardSoftSeq::from_seq_data(&seq);
            let m_span = if spans.is_empty() { 0 } else { infer_span_slots_for_seq(&seq, &cfg) };
            let mut rng = Rng64::new(0x5EED_0AC1E_0001);
            let sc = seek_fast(params, &hseq, m_span, case.m_h, cfg.t_seek, &mut rng);
            let rep = eval_phi_sharp_f64(&sc, &cfg, 0);
            let ub = unit_bits(&sc.unit_seq);
            let bb = seq.byte_denom_bits;
            let head = ((bb - ub) / bb.max(1e-12)).clamp(0.0, 1.0);
            println!(
                "{:<12} {:<9} {:<8} | {:>+7.4} {:>+7.3} {:>+7.3} {:>+7.3} | {:>+6.3} {:>5.3} | {:>3} {:>4} | {:>7.3} {:>7.3} {:>6.3}",
                case.name, vlabel, "seeker",
                rep.phi_sharp, rep.s_id_avg, rep.s_dep_avg, rep.s_ref_avg,
                rep.g_abd_avg, rep.eta_max_avg,
                rep.num_windows, sc.unit_seq.num_multi_byte_used,
                bb, ub, head
            );
            for d in span_diag(&hseq, &sc) {
                println!("    [span] {} {}", case.name, format_slot(&d));
            }
            println!("------------------------------------------------------------------------------------------");
        }
    }
    println!("Lecture :");
    println!("  head = (Bbytes - Bunits)/Bbytes = bits que la segmentation offre GRATUITEMENT à la baseline.");
    println!("  head ~ 0  => la segmentation ne résout rien => un swap de référence ne change rien.");
    println!("  head ~ 1  => tout le travail est fait par la segmentation => oracle ~ 0 = fuite de référence.");
    println!("  oracle >> seeker => le chercheur est en cause.  oracle ~ 0 => le score est en cause.");
    Ok(())
}