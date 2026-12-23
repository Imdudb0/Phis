use crate::abstraction::{distance, embed};
use crate::config::Config;
use crate::mat::{Mat, Real};
use crate::memory::View;
use crate::nn;
use crate::projection::{Candidate, Mode};
use crate::reconstruction::{MoldVars, unroll};
use crate::tape::{Tape, Var, argmax};
use crate::theta::Theta;

/// La perception contre laquelle on juge, commune aux pistes d'un pas.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    /// U^act : h × c_t
    pub u: Var,
    /// ℛ_Θ(U^act)
    pub embedding: Var,
    /// e_base (§2.8.1)
    pub base: Real,
}

impl Target {
    pub fn new(t: &Tape, theta: &Theta<Var>, cfg: &Config, view: View<'_>) -> Self {
        let u = t.constant(view.u());
        let embedding = embed(t, &theta.abst, cfg, u);
        Self { u, embedding, base: view.baseline() }
    }
}

/// Mesures d'une relecture Û = A_rt·C̃.
#[derive(Clone, Copy, Debug)]
pub struct Measure {
    /// A_rt : h × c
    pub routing: Var,
    /// Û : h × c_t
    pub hat: Var,
    /// e_full, e_tail, d_R : 1 × 1
    pub e_full: Var,
    pub e_tail: Var,
    pub distance: Var,
    /// ℛ_Θ(Û)
    pub embedding: Var,
}

/// `tail` : premier instant jamais vu par ce qui a produit C̃.
fn measure(
    t: &Tape,
    theta: &Theta<Var>,
    cfg: &Config,
    target: &Target,
    routing: Var,
    pointers: Var,
    tail: usize,
) -> Measure {
    let (h, c_t) = t.shape(target.u);
    // colonnes nulles pour les symboles apparus après C̃ (C4)
    let wide = t.pad(pointers, t.shape(pointers).0, c_t);
    let hat = t.matmul(routing, wide);
    let hits = t.row_dot(target.u, hat);
    let e_tail = match h.checked_sub(tail) {
        Some(n) if n > 0 => miss(t, t.slice_rows(hits, tail, n)),
        _ => t.constant(Mat::scalar(0.0)),
    };
    let embedding = embed(t, &theta.abst, cfg, hat);
    Measure {
        routing,
        hat,
        e_full: miss(t, hits),
        e_tail,
        distance: distance(t, embedding, target.embedding),
        embedding,
    }
}

/// 1 − accord moyen
fn miss(t: &Tape, hits: Var) -> Var {
    let n = t.shape(hits).0 as Real;
    t.offset(t.scale(t.sum(hits), -n.recip()), 1.0)
}

/// NT1 sur `horizon` instants : 1 ≤ ℓ < horizon, aucune position de C morte et
/// au moins une réemployée.
pub fn non_trivial(charges: &[Real], ell: usize, horizon: usize) -> bool {
    (1..horizon).contains(&ell)
        && charges[..ell].iter().all(|&n| n > 0.5)
        && charges[..ell].iter().any(|&n| n > 1.5)
}

/// Résumé S_A-invariant du Moule pour le critique (C1) : Z_r, π_F et (α⁺, α⁻,
/// α⁰) moyennés sur les slots actifs. 1 × (d_h + 7).
pub fn mold_summary(t: &Tape, k: &Candidate) -> Var {
    let (layers, rho) = (k.f.len(), k.rho.max(1));
    let slots = t.scale(t.t_matmul(k.m_r, k.slots), (rho as Real).recip());
    let mix = t.scale(t.sum_rows(k.mix), (layers as Real).recip());
    let open = t.concat_rows(&vec![k.m_r; layers]);
    let signs = t.scale(t.t_matmul(open, k.signs), ((layers * rho) as Real).recip());
    t.concat_cols(&[slots, mix, signs])
}

#[allow(clippy::too_many_arguments)]
pub fn appraise_fields(
    t: &Tape,
    theta: &Theta<Var>,
    target: &Target,
    e_full: Var,
    e_tail: Var,
    dist: Var,
    hat_emb: Var,
    summary: Var,
    non_trivial: bool,
) -> Var {
    let base = t.constant(Mat::scalar(target.base));
    let gate = t.constant(Mat::scalar(if non_trivial { 1.0 } else { 0.0 }));
    let gap = t.sub(hat_emb, target.embedding);
    let z = t.concat_cols(&[
        e_full, e_tail, base, dist, hat_emb, target.embedding, gap, summary, gate,
    ]);
    t.sigmoid(nn::mlp(t, &theta.critic, t.detach(z)))
}

fn appraise(
    t: &Tape,
    theta: &Theta<Var>,
    target: &Target,
    m: &Measure,
    summary: Var,
    non_trivial: bool,
) -> Var {
    appraise_fields(
        t, theta, target, m.e_full, m.e_tail, m.distance, m.embedding, summary, non_trivial,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn make_diagnostic(
    t: &Tape,
    e_tail: Var,
    e_full: Var,
    base: Real,
    dist: Var,
    new_symbol: bool,
    tail_frac: Real,
    target_emb: Var,
    frozen_emb: Var,
    hat_emb: Option<Var>,
) -> Var {
    let scalar = |x: Real| t.constant(Mat::scalar(x));
    let delta_fit = match hat_emb {
        Some(h) => t.sub(h, target_emb),
        None => t.constant(Mat::zeros(1, t.shape(target_emb).1)),
    };
    t.detach(t.concat_cols(&[
        e_tail,
        e_full,
        scalar(base),
        dist,
        scalar(if new_symbol { 1.0 } else { 0.0 }),
        scalar(tail_frac),
        t.sub(target_emb, frozen_emb),
        delta_fit,
    ]))
}

/// Compte rendu d'une piste.
#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub measure: Measure,
    /// n^(s) : charges des positions sur la sonde, 1 × c
    pub charges: Var,
    /// résumé du Moule, 1 × (d_h + 7)
    pub summary: Var,
    /// v ∈ (0, 1)
    pub value: Var,
    /// g_NT1 et g_adm
    pub non_trivial: bool,
    pub admissible: bool,
    /// σ_k
    pub score: Real,
}

/// Verdict sur les pistes : une seule est retenue.
#[derive(Clone, Debug)]
pub struct Verdict {
    pub reports: Vec<Report>,
    /// k*
    pub winner: usize,
    /// α : k* est admissible et v* > τ_v
    pub emit: bool,
}

/// Les pistes viennent des `probe` premiers octets et sont jugées sur les h
/// octets de `target`. La garde γ_t^eff appartient à l'appelant.
pub fn verify(
    t: &Tape,
    theta: &Theta<Var>,
    cfg: &Config,
    tracks: &[Candidate],
    target: &Target,
    probe: usize,
    eos: bool,
    tau_pi: Real,
    mode: &mut Mode<'_>,
) -> Verdict {
    let hp = cfg.hp;
    let h = t.shape(target.u).0;
    let limit = hp.mu0 as Real * target.base;
    let reports: Vec<Report> = tracks
        .iter()
        .map(|k| {
            let routing = unroll(t, &theta.rec, cfg, MoldVars::from(k), h, mode);
            let measure = measure(t, theta, cfg, target, routing, k.pointers, probe);
            let charges = t.sum_rows(t.slice_rows(routing, 0, probe));
            let non_trivial = non_trivial(&t.value(charges).d, k.ell, probe);
            let (e_full, d_abs) = (t.item(measure.e_full), t.item(measure.distance));
            // NT2 : la queue jamais vue est prédite ; à h = 2, conjecture sans queue
            let unseen = if probe < h { t.item(measure.e_tail) < limit } else { h == 2 && !eos };
            let admissible = non_trivial && unseen && e_full < limit && d_abs < hp.eps_r as Real;
            let summary = mold_summary(t, k);
            let value = appraise(t, theta, target, &measure, summary, non_trivial);
            let bonus = if admissible { hp.beta_adm } else { -hp.m_big };
            let score = hp.beta_v as Real * t.item(value)
                - hp.beta_err as Real * e_full
                - hp.beta_r as Real * d_abs
                + bonus as Real;
            Report { measure, charges, summary, value, non_trivial, admissible, score }
        })
        .collect();
    let noisy: Vec<Real> = match mode {
        Mode::Gumbel(rng) => {
            let inv = if tau_pi > 0.0 { tau_pi.recip() } else { 1.0 };
            reports.iter().map(|r| r.score * inv + rng.gumbel() as Real).collect()
        }
        _ => reports.iter().map(|r| r.score).collect(),
    };
    let winner = argmax(&noisy, |_| true).expect("au moins une piste");
    let best = &reports[winner];
    let emit = best.admissible && t.item(best.value) > hp.tau_v as Real;
    Verdict { reports, winner, emit }
}

/// Couple gelé tel qu'émis à un pas antérieur.
#[derive(Clone, Copy, Debug)]
pub struct Frozen {
    /// C̃ : une ligne par position, colonnes = symboles connus à l'émission
    pub pointers: Var,
    /// résumé du Moule, 1 × (d_h + 7)
    pub summary: Var,
    /// ℛ_Θ de la perception d'alors
    pub embedding: Var,
    /// ℓ
    pub ell: usize,
    /// h_{t−1} et c_{t−1}
    pub seen: usize,
    pub symbols: usize,
}

/// Comparaison avant–après d'un couple gelé.
#[derive(Clone, Copy, Debug)]
pub struct Survival {
    pub measure: Measure,
    /// n : charges sur tout l'horizon, 1 × c
    pub charges: Var,
    pub value: Var,
    pub non_trivial: bool,
    /// ν^blk
    pub new_symbol: bool,
    /// s^obj (§3.0(7)) : tient, sans l'avis du critique
    pub holds: bool,
    /// g_surv
    pub survives: bool,
    /// sg δ_diag : 1 × (6 + 2 d_R)
    pub diagnostic: Var,
}

/// Détecteur de survie (§2.8.5). `routing` = Rec_Θ(Moule gelé) à l'horizon
/// actuel ; l'appelant écarte le cas o^ram = 1.
pub fn survive(
    t: &Tape,
    theta: &Theta<Var>,
    cfg: &Config,
    frozen: &Frozen,
    routing: Var,
    target: &Target,
) -> Survival {
    let hp = cfg.hp;
    let (h, c_t) = t.shape(target.u);
    assert!(frozen.seen < h, "aucun octet nouveau à vérifier");
    let measure = measure(t, theta, cfg, target, routing, frozen.pointers, frozen.seen);
    let charges = t.sum_rows(routing);
    let non_trivial = non_trivial(&t.value(charges).d, frozen.ell, h);
    let new_symbol = c_t > frozen.symbols;
    let limit = hp.mu0 as Real * target.base;
    let holds = !new_symbol
        && non_trivial
        && t.item(measure.e_tail) < limit
        && t.item(measure.e_full) < limit
        && t.item(measure.distance) < hp.eps_r as Real;
    let value = appraise(t, theta, target, &measure, frozen.summary, non_trivial);
    let scalar = |x: Real| t.constant(Mat::scalar(x));
    // δ_diag (§2.9), détaché : aucun canal codé vers la leçon (§4.0(4))
    let diagnostic = make_diagnostic(
        t,
        measure.e_tail,
        measure.e_full,
        target.base,
        measure.distance,
        new_symbol,
        (h - frozen.seen) as Real / h as Real,
        target.embedding,
        frozen.embedding,
        Some(measure.embedding),
    );
    Survival {
        measure,
        charges,
        value,
        non_trivial,
        new_symbol,
        holds,
        survives: holds && t.item(value) > hp.tau_v as Real,
        diagnostic,
    }
}