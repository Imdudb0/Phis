#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

/// ============================================================================
/// 1. MÉTA-A-PRIORI UNIQUE : ORDRE TOTAL DES 256 OCTETS
/// ============================================================================
/// Le système n'embarque aucune table ASCII, aucun séparateur ni aucune règle
/// syntaxique. Il observe uniquement la suite canonique 0u8..=255u8 en ordre
/// et en extrait la métrique différentielle et la notion de pas constant.
#[derive(Debug, Clone)]
pub struct ByteOrderPrior {
    /// Différence signée induite entre deux octets quelconques : delta[a][b] = b - a
    delta_matrix: Box<[[i16; 256]; 256]>,
    /// Pas fondamental observé entre éléments consécutifs de la suite canonique (+1)
    canonical_step: i16,
}

impl ByteOrderPrior {
    /// Initialise l'unique a-priori en observant les 256 valeurs d'un octet en ordre.
    pub fn from_canonical_observation() -> Self {
        let mut canonical_stream = [0u8; 256];
        for i in 0..256 {
            canonical_stream[i] = i as u8;
        }

        // Observation des transitions consécutives dans le flux canonique
        let mut observed_steps: BTreeMap<i16, usize> = BTreeMap::new();
        let mut rank = [0i16; 256];
        for (idx, &byte) in canonical_stream.iter().enumerate() {
            rank[byte as usize] = idx as i16;
            if idx > 0 {
                let step = (idx as i16) - ((idx - 1) as i16);
                *observed_steps.entry(step).or_insert(0) += 1;
            }
        }

        let canonical_step = observed_steps
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map(|(step, _)| step)
            .unwrap_or(1);

        let mut delta_matrix = Box::new([[0i16; 256]; 256]);
        for a in 0..256 {
            for b in 0..256 {
                delta_matrix[a][b] = rank[b] - rank[a];
            }
        }

        Self {
            delta_matrix,
            canonical_step,
        }
    }

    #[inline]
    pub fn step(&self, a: u8, b: u8) -> i16 {
        self.delta_matrix[a as usize][b as usize]
    }

    /// Mesure la cohérence d'une séquence sous la loi d'ordre induite :
    /// retourne Some((pas_constant, score_coherence)) si la séquence forme une
    /// trajectoire monotone à pas constant non nul (ex: "abcdef" -> pas = +1).
    pub fn order_trajectory_coherence(&self, seq: &[u8]) -> Option<(i16, f64)> {
        if seq.len() < 2 {
            return None;
        }
        let first_step = self.step(seq[0], seq[1]);
        if first_step == 0 {
            return None;
        }
        let mut matching_transitions = 0usize;
        for w in seq.windows(2) {
            if self.step(w[0], w[1]) == first_step {
                matching_transitions += 1;
            }
        }
        let total = seq.len() - 1;
        if matching_transitions == total {
            // Bonus si le pas correspond exactement au pas canonique (+1 ou -1)
            let canonical_alignment = if first_step.abs() == self.canonical_step.abs() {
                1.0
            } else {
                0.75
            };
            Some((first_step, canonical_alignment))
        } else {
            None
        }
    }

    /// Mesure la richesse relationnelle interne d'un motif court via ses transitions d'ordre.
    pub fn internal_order_richness(&self, motif: &[u8]) -> f64 {
        if motif.len() < 2 {
            return 0.1;
        }
        let mut coherent = 0usize;
        for w in motif.windows(2) {
            let d = self.step(w[0], w[1]);
            if d == self.canonical_step || d == -self.canonical_step {
                coherent += 1;
            }
        }
        (coherent as f64) / ((motif.len() - 1) as f64)
    }
}

/// ============================================================================
/// 2. AUTO-SPÉCIFICATION DE L'ALPHABET
/// ============================================================================
#[derive(Debug, Clone)]
pub struct SelfSpecifiedAlphabet {
    allowed_bytes: [bool; 256],
}

impl SelfSpecifiedAlphabet {
    pub fn from_observed(observed: &[u8]) -> Self {
        let mut allowed_bytes = [false; 256];
        for &b in observed {
            allowed_bytes[b as usize] = true;
        }
        Self { allowed_bytes }
    }

    /// Vérifie strictement que la cause exprimée n'utilise que l'alphabet de l'observé.
    pub fn verify(&self, candidate: &[u8]) -> bool {
        candidate.iter().all(|&b| self.allowed_bytes[b as usize])
    }
}

/// ============================================================================
/// 3. ANALYSE DES LOIS GÉNÉRATIVES DIRECTES (PÉRIODICITÉ & TRAJECTOIRES)
/// ============================================================================
#[derive(Debug, Clone)]
struct GenerativeHypothesis {
    cause: Vec<u8>,
    icr_score: f64,
}

fn is_primitive_period(seq: &[u8]) -> bool {
    let n = seq.len();
    if n <= 1 {
        return true;
    }
    for p in 1..=(n / 2) {
        if n % p == 0 {
            let unit = &seq[..p];
            if seq.chunks(p).all(|chunk| chunk == unit) {
                return false;
            }
        }
    }
    true
}

fn evaluate_direct_generative_causes(
    observed: &[u8],
    prior: &ByteOrderPrior,
) -> Option<GenerativeHypothesis> {
    let n = observed.len();
    if n == 0 {
        return Some(GenerativeHypothesis {
            cause: Vec::new(),
            icr_score: 0.0,
        });
    }

    let mut hypotheses: Vec<GenerativeHypothesis> = Vec::new();

    // Hypothèse A : Génération par itération périodique d'une racine primitive (ex: "ababab" -> "ab")
    for p in 1..=(n / 2) {
        if n % p == 0 {
            let root = &observed[..p];
            if !is_primitive_period(root) {
                continue;
            }
            if observed.chunks(p).all(|chunk| chunk == root) {
                let repetitions = (n / p) as f64;
                let internal_order = prior.internal_order_richness(root);
                // Plus le facteur de répétition est élevé et la racine structurée,
                // plus la richesse causale intégrée de la racine est forte.
                let icr = 1.0 + (repetitions - 1.0) * 0.85 + internal_order * 0.5;
                hypotheses.push(GenerativeHypothesis {
                    cause: root.to_vec(),
                    icr_score: icr,
                });
            }
        }
    }

    // Hypothèse B : Trajectoire d'ordre continue à pas constant (ex: "abcdef" -> "abcdef")
    if let Some((_step, coherence)) = prior.order_trajectory_coherence(observed) {
        // Une trajectoire d'ordre non-périodique s'exprime intégralement par elle-même
        // car tout préfixe tronquerait la borne terminale non déductible sans paramètre externe.
        let icr = 1.0 + coherence * 1.2 + (n as f64).ln().max(0.1) * 0.25;
        hypotheses.push(GenerativeHypothesis {
            cause: observed.to_vec(),
            icr_score: icr,
        });
    }

    // Hypothèse C : Séquence irréductible identitaire (aucune périodicité ni progression uniforme)
    hypotheses.push(GenerativeHypothesis {
        cause: observed.to_vec(),
        icr_score: 0.5,
    });

    hypotheses.into_iter().max_by(|a, b| {
        a.icr_score
            .partial_cmp(&b.icr_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    })
}

/// ============================================================================
/// 4. INDUCTION NON SUPERVISÉE D'OPÉRATEURS STRUCTURELS & ABSTRACTION MÉTA-RELATIONNELLE
/// ============================================================================
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct StructuralOperators {
    record_sep: Vec<u8>,
    relation_pivot: Vec<u8>,
    symmetry_score_milli: usize,
}

#[derive(Debug, Clone)]
struct RelationEdge {
    left: Vec<u8>,
    right: Vec<u8>,
    weight: f64,
}

#[derive(Debug, Clone)]
enum AbductiveLocus {
    /// Ex: "chat :" -> gauche connu, droite manquante
    OpenRight { left: Vec<u8> },
    /// Ex: ": animal qui miaule" -> droite connue, gauche manquante
    OpenLeft { right: Vec<u8> },
    /// Ex: "chat : ?" ou "quoi : animal qui miaule" -> un côté est une variable hapax non ancrée
    VariableBinding {
        grounded_side: Vec<u8>,
        grounded_is_left: bool,
    },
    /// Ex: "... quel est le felin domestique qui miaule" -> segment final sans pivot relationnel
    ImplicitQuery { query_span: Vec<u8> },
}

fn trim_outer_uniform_padding<'a>(span: &'a [u8], padding_byte: Option<u8>) -> &'a [u8] {
    let Some(pad) = padding_byte else {
        return span;
    };
    let mut start = 0;
    let mut end = span.len();
    while start < end && span[start] == pad {
        start += 1;
    }
    while end > start && span[end - 1] == pad {
        end -= 1;
    }
    &span[start..end]
}

fn split_by_subslice<'a>(data: &'a [u8], sep: &[u8]) -> Vec<&'a [u8]> {
    if sep.is_empty() {
        return vec![data];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i + sep.len() <= data.len() {
        if &data[i..i + sep.len()] == sep {
            parts.push(&data[start..i]);
            i += sep.len();
            start = i;
        } else {
            i += 1;
        }
    }
    parts.push(&data[start..]);
    parts
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Détecte l'octet de bourrage/espacement dominant (le cas échéant) par fréquence et entropie de contexte.
fn induce_ambient_padding_byte(observed: &[u8]) -> Option<u8> {
    if observed.len() < 8 {
        return None;
    }
    let mut counts = [0usize; 256];
    let mut left_neighbors: Vec<BTreeSet<u8>> = vec![BTreeSet::new(); 256];
    let mut right_neighbors: Vec<BTreeSet<u8>> = vec![BTreeSet::new(); 256];

    for (i, &b) in observed.iter().enumerate() {
        counts[b as usize] += 1;
        if i > 0 {
            left_neighbors[b as usize].insert(observed[i - 1]);
        }
        if i + 1 < observed.len() {
            right_neighbors[b as usize].insert(observed[i + 1]);
        }
    }

    let mut best: Option<(u8, usize)> = None;
    for b in 0..256 {
        let c = counts[b];
        if c >= 2 {
            let diversity = left_neighbors[b].len() * right_neighbors[b].len();
            // Un octet d'espacement ambiant sépare de nombreux contextes différents
            // sans jamais être répété contiguëment en bloc massif.
            let score = c * diversity;
            if diversity >= 6 && best.map_or(true, |(_, bs)| score > bs) {
                best = Some((b as u8, score));
            }
        }
    }
    best.map(|(b, _)| b)
}

/// Induit automatiquement la paire (séparateur d'enregistrement, pivot relationnel)
/// maximisant la régularité structurelle de l'observé sans aucun symbole codé en dur.
fn induce_structural_operators(observed: &[u8], pad_byte: Option<u8>) -> Option<StructuralOperators> {
    if observed.len() < 7 {
        return None;
    }

    // Collecte des n-grammes candidats de longueur 1..=5 apparaissant au moins 2 fois
    let mut ngram_counts: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
    let max_len = 5.min(observed.len() / 2);
    for len in 1..=max_len {
        for w in observed.windows(len) {
            // Évite les n-grammes composés uniquement de l'octet de bourrage ambiant
            if let Some(p) = pad_byte {
                if w.iter().all(|&b| b == p) {
                    continue;
                }
            }
            *ngram_counts.entry(w.to_vec()).or_insert(0) += 1;
        }
    }

    let candidates: Vec<(Vec<u8>, usize)> = ngram_counts
        .into_iter()
        .filter(|(_, count)| *count >= 2)
        .collect();

    let mut best_ops: Option<StructuralOperators> = None;

    for (rec_sep, rec_count) in &candidates {
        if *rec_count < 2 {
            continue;
        }
        let raw_records = split_by_subslice(observed, rec_sep);
        let records: Vec<&[u8]> = raw_records
            .into_iter()
            .map(|r| trim_outer_uniform_padding(r, pad_byte))
            .filter(|r| !r.is_empty())
            .collect();

        if records.len() < 3 {
            continue;
        }

        for (piv, piv_count) in &candidates {
            if piv == rec_sep || *piv_count < 2 {
                continue;
            }
            // Vérifie que le pivot n'est pas un sous-motif trivial du séparateur d'enregistrement
            if find_subslice(rec_sep, piv).is_some() || find_subslice(piv, rec_sep).is_some() {
                continue;
            }

            let mut complete_pairs = 0usize;
            let mut single_pivot_records = 0usize;
            for rec in &records {
                let parts = split_by_subslice(rec, piv);
                if parts.len() == 2 {
                    single_pivot_records += 1;
                    let l = trim_outer_uniform_padding(parts[0], pad_byte);
                    let r = trim_outer_uniform_padding(parts[1], pad_byte);
                    if !l.is_empty() && !r.is_empty() {
                        complete_pairs += 1;
                    }
                }
            }

            // Au moins 2 définitions complètes et une majorité de segments structurés par ce pivot
            if complete_pairs >= 2 && single_pivot_records * 2 >= records.len() {
                // Privilégie les opérateurs propres (sans bourrage superflu si le noyau suffit,
                // ou avec bourrage symétrique si nécessaire).
                let pad_penalty = if let Some(p) = pad_byte {
                    let starts_pad = piv.first() == Some(&p) || rec_sep.first() == Some(&p);
                    let ends_pad = piv.last() == Some(&p) || rec_sep.last() == Some(&p);
                    if starts_pad || ends_pad { 5 } else { 0 }
                } else {
                    0
                };

                let score = complete_pairs * 100 + single_pivot_records * 30 - pad_penalty;
                let cand = StructuralOperators {
                    record_sep: rec_sep.clone(),
                    relation_pivot: piv.clone(),
                    symmetry_score_milli: score,
                };

                if best_ops
                    .as_ref()
                    .map_or(true, |b| cand.symmetry_score_milli > b.symmetry_score_milli)
                {
                    best_ops = Some(cand);
                }
            }
        }
    }

    best_ops
}

/// Découpe un span en unités lexicales/morphémiques via l'octet séparateur ambiant (ou octets individuels).
fn segment_tokens<'a>(span: &'a [u8], pad_byte: Option<u8>) -> Vec<&'a [u8]> {
    if let Some(pad) = pad_byte {
        let toks: Vec<&[u8]> = span
            .split(|&b| b == pad)
            .filter(|s| !s.is_empty())
            .collect();
        if !toks.is_empty() {
            return toks;
        }
    }
    span.chunks(1).collect()
}

/// ============================================================================
/// 5. GRAPHE MÉTA-RELATIONNEL & PROJECTION RÉFÉRENTIELLE
/// ============================================================================
struct MetaRelationalEngine<'a> {
    prior: &'a ByteOrderPrior,
    pad_byte: Option<u8>,
    edges: Vec<RelationEdge>,
    locus: Option<AbductiveLocus>,
}

impl<'a> MetaRelationalEngine<'a> {
    fn build(observed: &[u8], prior: &'a ByteOrderPrior) -> Option<Self> {
        let pad_byte = induce_ambient_padding_byte(observed);
        let ops = induce_structural_operators(observed, pad_byte)?;

        let raw_records = split_by_subslice(observed, &ops.record_sep);
        let records: Vec<&[u8]> = raw_records
            .into_iter()
            .map(|r| trim_outer_uniform_padding(r, pad_byte))
            .filter(|r| !r.is_empty())
            .collect();

        if records.len() < 2 {
            return None;
        }

        let mut parsed_records: Vec<(Vec<u8>, Option<Vec<u8>>)> = Vec::new();
        for rec in &records {
            if let Some(pos) = find_subslice(rec, &ops.relation_pivot) {
                let left = trim_outer_uniform_padding(&rec[..pos], pad_byte).to_vec();
                let right =
                    trim_outer_uniform_padding(&rec[pos + ops.relation_pivot.len()..], pad_byte)
                        .to_vec();
                parsed_records.push((left, Some(right)));
            } else {
                parsed_records.push((rec.to_vec(), None));
            }
        }

        // Calcul de la fréquence d'ancrage de chaque terme dans l'ensemble des enregistrements
        let mut term_grounding: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
        for (l, r_opt) in &parsed_records {
            if !l.is_empty() {
                *term_grounding.entry(l.clone()).or_insert(0) += 1;
            }
            if let Some(r) = r_opt {
                if !r.is_empty() {
                    *term_grounding.entry(r.clone()).or_insert(0) += 1;
                }
            }
        }

        // Détection du foyer abductif (en priorité sur l'enregistrement terminal, sinon sur toute anomalie)
        let last_idx = parsed_records.len() - 1;
        let (last_l, last_r_opt) = &parsed_records[last_idx];

        let mut query_record_idx: Option<usize> = None;
        let mut locus: Option<AbductiveLocus> = None;

        match last_r_opt {
            None => {
                // Requête implicite sans pivot relationnel (ex: "... quel est le felin qui miaule")
                query_record_idx = Some(last_idx);
                locus = Some(AbductiveLocus::ImplicitQuery {
                    query_span: last_l.clone(),
                });
            }
            Some(last_r) if last_r.is_empty() && !last_l.is_empty() => {
                query_record_idx = Some(last_idx);
                locus = Some(AbductiveLocus::OpenRight {
                    left: last_l.clone(),
                });
            }
            Some(last_r) if last_l.is_empty() && !last_r.is_empty() => {
                query_record_idx = Some(last_idx);
                locus = Some(AbductiveLocus::OpenLeft {
                    right: last_r.clone(),
                });
            }
            Some(last_r) => {
                // Vérifie si l'un des deux côtés est un marqueur variable non ancré (hapax)
                // tandis que l'autre côté est ancré ou décomposable dans le graphe relationnel.
                let l_ground = self_or_subspan_grounding(last_l, &parsed_records[..last_idx], pad_byte);
                let r_ground = self_or_subspan_grounding(last_r, &parsed_records[..last_idx], pad_byte);

                if l_ground > 0 && r_ground == 0 && last_r.len() <= 4 {
                    query_record_idx = Some(last_idx);
                    locus = Some(AbductiveLocus::VariableBinding {
                        grounded_side: last_l.clone(),
                        grounded_is_left: true,
                    });
                } else if r_ground > 0 && l_ground == 0 && last_l.len() <= 6 {
                    query_record_idx = Some(last_idx);
                    locus = Some(AbductiveLocus::VariableBinding {
                        grounded_side: last_r.clone(),
                        grounded_is_left: false,
                    });
                }
            }
        }

        // Construction des arêtes relationnelles à partir de tous les enregistrements complets hors foyer
        let mut edges = Vec::new();
        for (idx, (l, r_opt)) in parsed_records.iter().enumerate() {
            if Some(idx) == query_record_idx {
                continue;
            }
            if let Some(r) = r_opt {
                if !l.is_empty() && !r.is_empty() {
                    let structural_weight = 1.0 + prior.internal_order_richness(l) * 0.1;
                    edges.push(RelationEdge {
                        left: l.clone(),
                        right: r.clone(),
                        weight: structural_weight,
                    });
                }
            }
        }

        Some(Self {
            prior,
            pad_byte,
            edges,
            locus,
        })
    }

    /// Résout le foyer abductif par projection référentielle multi-stratégie
    /// maximisant la Richesse Causale Intégrée (ICR).
    fn resolve(&self) -> Option<(Vec<u8>, f64)> {
        let locus = self.locus.as_ref()?;
        if self.edges.is_empty() {
            return None;
        }

        match locus {
            AbductiveLocus::OpenRight { left } => self.project_from_left(left),
            AbductiveLocus::OpenLeft { right } => self.project_from_right(right),
            AbductiveLocus::VariableBinding {
                grounded_side,
                grounded_is_left,
            } => {
                if *grounded_is_left {
                    self.project_from_left(grounded_side)
                } else {
                    self.project_from_right(grounded_side)
                }
            }
            AbductiveLocus::ImplicitQuery { query_span } => {
                self.project_from_implicit_query(query_span)
            }
        }
    }

    /// Projection directe + multi-sauts + isomorphisme méta-relationnel d'ordre 2 depuis un terme gauche.
    fn project_from_left(&self, query_left: &[u8]) -> Option<(Vec<u8>, f64)> {
        let mut candidates: Vec<(Vec<u8>, f64)> = Vec::new();

        // 1. Correspondance directe exacte (L_i == query_left -> R_i)
        for edge in &self.edges {
            if edge.left == query_left {
                candidates.push((edge.right.clone(), 10.0 * edge.weight));
            }
        }

        // 2. Projection inverse si l'utilisateur interroge une définition par son corps (R_i == query_left -> L_i)
        for edge in &self.edges {
            if edge.right == query_left {
                candidates.push((edge.left.clone(), 9.5 * edge.weight));
            }
        }

        // 3. Projection transitive multi-sauts (query_left -> M -> Y)
        for e1 in &self.edges {
            if e1.left == query_left {
                for e2 in &self.edges {
                    if e2.left == e1.right && e2.right != query_left {
                        candidates.push((e2.right.clone(), 8.5 * e1.weight * e2.weight));
                    }
                }
            }
        }

        // 4. Abstraction méta-relationnelle d'ordre 2 (Isomorphisme compositionnel)
        // Ex: si "capitale de France : Paris" et "France : Paris", alors pour "capitale de Espagne :",
        // le préfixe compositionnel "capitale de " induit le morphisme Phi(prefix + X) = Rel(X) -> "Madrid".
        if let Some((projected, score)) = self.second_order_compositional_projection(query_left) {
            candidates.push((projected, score));
        }

        // 5. Alignement par recouvrement sémantique/token pondéré par spécificité (IDF)
        if candidates.is_empty() {
            if let Some((projected, score)) = self.specificity_weighted_projection(query_left) {
                candidates.push((projected, score));
            }
        }

        candidates.into_iter().max_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }

    /// Projection inverse depuis un côté droit (R_i == query_right -> L_i).
    fn project_from_right(&self, query_right: &[u8]) -> Option<(Vec<u8>, f64)> {
        let mut candidates: Vec<(Vec<u8>, f64)> = Vec::new();

        for edge in &self.edges {
            if edge.right == query_right {
                candidates.push((edge.left.clone(), 10.0 * edge.weight));
            }
        }

        if candidates.is_empty() {
            if let Some((projected, score)) = self.specificity_weighted_projection(query_right) {
                candidates.push((projected, score));
            }
        }

        candidates.into_iter().max_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }

    /// Résolution d'une requête implicite en langue naturelle (sans pivot explicite).
    /// Ex: "chat = felin domestique qui miaule. chien = canide domestique qui aboie. quel est le felin domestique qui miaule"
    fn project_from_implicit_query(&self, query_span: &[u8]) -> Option<(Vec<u8>, f64)> {
        self.specificity_weighted_projection(query_span)
    }

    /// Induit des morphismes méta-relationnels d'ordre 2 :
    /// Si des paires attestées suivent le patron (Cadre + X -> Y) et qu'il existe une relation
    /// directe (X -> Y) dans le graphe, alors (Cadre + X_nouveau) projette vers Rel(X_nouveau).
    fn second_order_compositional_projection(&self, query_left: &[u8]) -> Option<(Vec<u8>, f64)> {
        let mut best: Option<(Vec<u8>, f64)> = None;

        for e_template in &self.edges {
            // Cherche un préfixe commun non vide entre e_template.left et query_left
            let common_prefix_len = e_template
                .left
                .iter()
                .zip(query_left.iter())
                .take_while(|(a, b)| a == b)
                .count();

            if common_prefix_len == 0 || common_prefix_len >= e_template.left.len() || common_prefix_len >= query_left.len() {
                continue;
            }

            let arg_template = trim_outer_uniform_padding(&e_template.left[common_prefix_len..], self.pad_byte);
            let arg_query = trim_outer_uniform_padding(&query_left[common_prefix_len..], self.pad_byte);

            if arg_template.is_empty() || arg_query.is_empty() {
                continue;
            }

            // Vérifie si (arg_template -> e_template.right) est une relation directe du graphe
            let is_isomorphic_bridge = self
                .edges
                .iter()
                .any(|base| base.left == arg_template && base.right == e_template.right);

            if is_isomorphic_bridge {
                // Projette arg_query à travers la même relation de base
                for target_base in &self.edges {
                    if target_base.left == arg_query {
                        let icr = 9.2 * e_template.weight * target_base.weight;
                        if best.as_ref().map_or(true, |(_, bs)| icr > *bs) {
                            best = Some((target_base.right.clone(), icr));
                        }
                    }
                }
            }
        }

        best
    }

    /// Projection par recouvrement de sous-structures pondéré par spécificité causale (IDF).
    /// Les mots-outils ou cadres interrogatifs ("quel", "est", "le") non ancrés dans les définitions
    /// ont un poids nul, tandis que les traits discriminants ("felin", "miaule") projettent vers le référent couplé.
    fn specificity_weighted_projection(&self, query: &[u8]) -> Option<(Vec<u8>, f64)> {
        let mut token_doc_freq: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
        let total_docs = self.edges.len() * 2;

        for edge in &self.edges {
            let mut seen_in_edge: BTreeSet<Vec<u8>> = BTreeSet::new();
            for tok in segment_tokens(&edge.left, self.pad_byte) {
                seen_in_edge.insert(tok.to_vec());
            }
            for tok in segment_tokens(&edge.right, self.pad_byte) {
                seen_in_edge.insert(tok.to_vec());
            }
            for tok in seen_in_edge {
                *token_doc_freq.entry(tok).or_insert(0) += 1;
            }
        }

        let query_tokens: BTreeSet<Vec<u8>> = segment_tokens(query, self.pad_byte)
            .into_iter()
            .map(|t| t.to_vec())
            .collect();

        if query_tokens.is_empty() {
            return None;
        }

        let mut best_target: Option<(Vec<u8>, f64)> = None;

        for edge in &self.edges {
            let left_tokens: BTreeSet<Vec<u8>> = segment_tokens(&edge.left, self.pad_byte)
                .into_iter()
                .map(|t| t.to_vec())
                .collect();
            let right_tokens: BTreeSet<Vec<u8>> = segment_tokens(&edge.right, self.pad_byte)
                .into_iter()
                .map(|t| t.to_vec())
                .collect();

            let score_side = |side_tokens: &BTreeSet<Vec<u8>>| -> f64 {
                if side_tokens.is_empty() {
                    return 0.0;
                }
                let mut matched_weight = 0.0;
                let mut total_side_weight = 0.0;
                for tok in side_tokens {
                    let df = *token_doc_freq.get(tok).unwrap_or(&1) as f64;
                    let idf = ((total_docs as f64 + 1.0) / df).ln() + 0.5;
                    total_side_weight += idf;
                    if query_tokens.contains(tok) {
                        matched_weight += idf;
                    }
                }
                if total_side_weight == 0.0 {
                    0.0
                } else {
                    // Rappel pondéré sur le référent + précision relative à la requête
                    let recall = matched_weight / total_side_weight;
                    let precision = matched_weight / (query_tokens.len() as f64);
                    recall * 0.75 + precision * 0.25
                }
            };

            let right_match = score_side(&right_tokens);
            let left_match = score_side(&left_tokens);

            // Si la requête décrit la partie droite (définition/effet), la cause projetée est la partie gauche (terme)
            if right_match > 0.25 && right_match >= left_match {
                let icr = 6.0 + right_match * 4.0 * edge.weight;
                if best_target.as_ref().map_or(true, |(_, bs)| icr > *bs) {
                    best_target = Some((edge.left.clone(), icr));
                }
            }
            // Si la requête nomme la partie gauche (terme), l'expansion projetée est la partie droite (définition)
            if left_match > 0.25 && left_match > right_match {
                let icr = 6.0 + left_match * 4.0 * edge.weight;
                if best_target.as_ref().map_or(true, |(_, bs)| icr > *bs) {
                    best_target = Some((edge.right.clone(), icr));
                }
            }
        }

        // Intégration des transitions d'ordre sur le résultat sélectionné
        best_target.map(|(target, score)| {
            let order_bonus = self.prior.internal_order_richness(&target) * 0.05;
            (target, score + order_bonus)
        })
    }
}

fn self_or_subspan_grounding(
    span: &[u8],
    prior_records: &[(Vec<u8>, Option<Vec<u8>>)],
    pad_byte: Option<u8>,
) -> usize {
    let mut hits = 0usize;
    let span_tokens: BTreeSet<&[u8]> = segment_tokens(span, pad_byte).into_iter().collect();

    for (l, r_opt) in prior_records {
        if l == span || r_opt.as_deref() == Some(span) {
            hits += 3;
        }
        for tok in segment_tokens(l, pad_byte) {
            if span_tokens.contains(tok) {
                hits += 1;
            }
        }
        if let Some(r) = r_opt {
            for tok in segment_tokens(r, pad_byte) {
                if span_tokens.contains(tok) {
                    hits += 1;
                }
            }
        }
    }
    hits
}

/// ============================================================================
/// 6. MOTEUR D'ABDUCTION GÉNÉRALE (POINT D'ENTRÉE UNIFIÉ)
/// ============================================================================
pub struct GeneralAbductor {
    prior: ByteOrderPrior,
}

impl Default for GeneralAbductor {
    fn default() -> Self {
        Self::new()
    }
}

impl GeneralAbductor {
    /// Initialise l'abducteur uniquement à partir de l'observation des 256 octets en ordre.
    pub fn new() -> Self {
        Self {
            prior: ByteOrderPrior::from_canonical_observation(),
        }
    }

    /// Abduit la cause d'une séquence d'octets quelconque en zéro-shot.
    /// Garantit l'auto-spécification stricte : chaque octet retourné appartient à `observed`.
    pub fn abduce(&self, observed: &[u8]) -> Vec<u8> {
        let alphabet = SelfSpecifiedAlphabet::from_observed(observed);

        // 1. Évaluation des causes génératives directes (périodicité, trajectoire d'ordre)
        let direct = evaluate_direct_generative_causes(observed, &self.prior);

        // 2. Évaluation par abstraction méta-relationnelle et projection référentielle
        let relational = MetaRelationalEngine::build(observed, &self.prior)
            .and_then(|engine| engine.resolve());

        // 3. Sélection par maximisation de la Richesse Causale Intégrée (ICR)
        let chosen = match (direct, relational) {
            (Some(d), Some((rel_cause, rel_icr))) => {
                if rel_icr > d.icr_score && alphabet.verify(&rel_cause) {
                    rel_cause
                } else {
                    d.cause
                }
            }
            (Some(d), None) => d.cause,
            (None, Some((rel_cause, _))) if alphabet.verify(&rel_cause) => rel_cause,
            (None, _) => observed.to_vec(),
        };

        debug_assert!(
            alphabet.verify(&chosen),
            "Violation de l'auto-spécification : octet hors de l'alphabet observé"
        );

        chosen
    }

    /// Interface ergonomique sur chaînes UTF-8 (sans jamais présumer de la langue).
    pub fn abduce_str(&self, observed: &str) -> String {
        let out = self.abduce(observed.as_bytes());
        String::from_utf8(out).expect("L'observé était UTF-8 valide et l'alphabet est auto-spécifié")
    }
}

/// ============================================================================
/// 7. SUITE DE VALIDATION EXPÉRIMENTALE
/// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_periodic_root_abduction() {
        let abductor = GeneralAbductor::new();
        assert_eq!(abductor.abduce_str("ababab"), "ab");
        assert_eq!(abductor.abduce_str("abcabcabc"), "abc");
        assert_eq!(abductor.abduce_str("zzzzz"), "z");
    }

    #[test]
    fn test_order_trajectory_abduction() {
        let abductor = GeneralAbductor::new();
        assert_eq!(abductor.abduce_str("abcdef"), "abcdef");
        assert_eq!(abductor.abduce_str("123456"), "123456");
        assert_eq!(abductor.abduce_str("fedcba"), "fedcba");
    }

    #[test]
    fn test_explicit_nl_definition_projection() {
        let abductor = GeneralAbductor::new();
        let corpus = "\
chat : animal domestique qui miaule
chien : animal domestique qui aboie
oiseau : animal sauvage qui vole
chat :";
        assert_eq!(abductor.abduce_str(corpus), "animal domestique qui miaule");
    }

    #[test]
    fn test_inverse_nl_referential_projection() {
        let abductor = GeneralAbductor::new();
        let corpus = "\
chat : animal domestique qui miaule
chien : animal domestique qui aboie
oiseau : animal sauvage qui vole
animal domestique qui aboie :";
        assert_eq!(abductor.abduce_str(corpus), "chien");
    }

    #[test]
    fn test_ungrounded_variable_placeholder_abduction() {
        let abductor = GeneralAbductor::new();
        let corpus = "\
chat : animal domestique qui miaule
chien : animal domestique qui aboie
quoi : animal domestique qui miaule";
        assert_eq!(abductor.abduce_str(corpus), "chat");
    }

    #[test]
    fn test_implicit_nl_query_abduction() {
        let abductor = GeneralAbductor::new();
        let corpus = "\
chat = felin domestique qui miaule. \
chien = canide domestique qui aboie. \
aigle = rapace sauvage qui plane. \
quel est le felin domestique qui miaule";
        assert_eq!(abductor.abduce_str(corpus), "chat");
    }

    #[test]
    fn test_second_order_meta_relational_projection() {
        let abductor = GeneralAbductor::new();
        let corpus = "\
France : Paris
Allemagne : Berlin
Espagne : Madrid
capitale de France : Paris
capitale de Allemagne : Berlin
capitale de Espagne :";
        assert_eq!(abductor.abduce_str(corpus), "Madrid");
    }
}
