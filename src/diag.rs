use crate::model::SculptedCauseF64;
use crate::seq::{HardSoftSeq, SpanUnitSeq, SPAN_MIN_ANCHOR, SPAN_MIN_PURITY};

/// Réplique exacte de compute_span_purity_and_cont_f64 (seeker.rs), en lecture seule.
/// Retourne (mass, pur_prod, eff_purity).
pub fn purity_terms(
    rows: &[Vec<f64>],
    adj: &[bool],
    p_end_m: &[f64],
    lm: usize,
) -> (f64, f64, f64) {
    let l = rows.len();
    let c = if l > 0 { rows[0].len() } else { 0 };
    let mut mass = 1e-8f64;
    let mut ends = Vec::new();
    if lm >= 1 && lm <= l {
        for e in (lm - 1)..l {
            let s = e + 1 - lm;
            if (s..e).all(|p| adj[p]) {
                ends.push(e);
                mass += p_end_m[e];
            }
        }
    }
    if ends.is_empty() || mass <= 1e-7 {
        return (mass, 0.0, 0.0);
    }
    let mut pur_prod = 1.0f64;
    for off in 0..lm {
        let mut q = vec![0.0f64; c];
        for &e in &ends {
            let bp = e + 1 - lm + off;
            for k in 0..c {
                q[k] += p_end_m[e] * rows[bp][k];
            }
        }
        let mut po = 0.0;
        for k in 0..c {
            let qk = q[k] / mass;
            po += qk * qk;
        }
        pur_prod *= po;
    }
    let gate = mass / (mass + 0.15);
    (mass, pur_prod, pur_prod * gate)
}

#[derive(Clone, Debug)]
pub struct SlotDiag {
    pub slot: usize,
    pub len: usize,
    pub mass: f64,
    pub pur_prod: f64,
    pub eff: f64,
    pub hits: usize,
    pub max_anchor: f64,
    pub used: usize,
    pub blocker: &'static str,
}

/// Quel seuil de segment_from_anchors rejette ce slot ?
pub fn span_diag(seq: &HardSoftSeq, cause: &SculptedCauseF64) -> Vec<SlotDiag> {
    let l = seq.rows.len();
    let mut out = Vec::new();
    for m in cause.c_bytes..cause.m_e {
        let lm = cause.unit_lens[m];
        let (mass, pur_prod, eff) = purity_terms(&seq.rows, &seq.adj_valid, &cause.p_end[m], lm);
        let mut hits = 0usize;
        let mut max_anchor = 0.0f64;
        if lm >= 2 && lm <= l {
            for st in 0..=(l - lm) {
                let e = st + lm - 1;
                let a = cause.p_end[m][e];
                if a > max_anchor {
                    max_anchor = a;
                }
                if a >= SPAN_MIN_ANCHOR && (st..e).all(|p| seq.adj_valid[p]) {
                    hits += 1;
                }
            }
        }
        let used = cause.unit_seq.unit_occ_ends[m].len();
        let blocker = if lm < 2 || lm >= l {
            "len"
        } else if cause.span_purity[m] < SPAN_MIN_PURITY {
            "purity"
        } else if hits < 2 {
            "hits"
        } else if max_anchor < SPAN_MIN_ANCHOR {
            "anchor"
        } else if used == 0 {
            "dp"
        } else {
            "ok"
        };
        out.push(SlotDiag {
            slot: m - cause.c_bytes,
            len: lm,
            mass,
            pur_prod,
            eff,
            hits,
            max_anchor,
            used,
            blocker,
        });
    }
    out
}

/// Surprisal total du bigramme AU NIVEAU UNITÉ (ce que la baseline voit).
pub fn unit_bits(us: &SpanUnitSeq) -> f64 {
    let mut b = 0.0;
    for k in 0..us.adj_valid.len() {
        if us.adj_valid[k] {
            b -= us.p_bi[us.u[k]][us.u[k + 1]].max(1e-300).log2();
        }
    }
    b
}

pub fn format_slot(d: &SlotDiag) -> String {
    format!(
        "s{} L={} mass={:.3} pur={:.3} eff={:.3} hits={} anch={:.2} use={} blk={}",
        d.slot, d.len, d.mass, d.pur_prod, d.eff, d.hits, d.max_anchor, d.used, d.blocker
    )
}