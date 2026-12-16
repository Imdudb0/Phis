use crate::mold::{
    abduce_frame_mental, is_relationally_isomorphic, MentalMold, PhisharpParams,
};
use crate::relation::{encode_perception, fit_frame_len};

#[derive(Clone, Debug)]
pub struct ConjectureEvent {
    pub perceived_len: usize,
    pub conclusion_bytes: Vec<u8>,
    pub revised: bool,
}

#[derive(Clone, Debug)]
pub struct VerifiedSegment {
    pub start: usize,
    pub end: usize,
    pub conclusion_bytes: Vec<u8>,
    pub mold: MentalMold,
}

#[derive(Clone, Debug)]
pub struct AbductionResult {
    pub conclusion_bytes: Vec<u8>,
    pub conjectures: Vec<ConjectureEvent>,
    pub segments: Vec<VerifiedSegment>,
    pub verified_exact: bool,
}

/// Transduit une séquence de rôles abstraits du Moule en octets réels de l'effet observé
/// via l'alignement canonique de régénération sur `observed`.
pub fn transduce_to_effect_alphabet(
    pred_slots: &[usize],
    conc_slots: &[usize],
    observed: &[u8],
) -> Vec<u8> {
    let mut slot_to_byte: Vec<(usize, u8)> = Vec::new();
    for (&s, &b) in pred_slots.iter().zip(observed.iter()) {
        if !slot_to_byte.iter().any(|(sl, _)| *sl == s) {
            slot_to_byte.push((s, b));
        }
    }
    conc_slots
        .iter()
        .map(|s| {
            slot_to_byte
                .iter()
                .find(|(sl, _)| *sl == *s)
                .map(|(_, b)| *b)
                .unwrap_or_else(|| observed.first().copied().unwrap_or(0))
        })
        .collect()
}

/// Vérifie si une liste de segments couvre et régénère exactement tout `bytes`.
pub fn verify_segments_exact(
    params: &PhisharpParams,
    segments: &[VerifiedSegment],
    bytes: &[u8],
) -> bool {
    let mut covered = 0usize;
    for seg in segments {
        if seg.start != covered || seg.end > bytes.len() || seg.end <= seg.start {
            return false;
        }
        let seg_bytes = &bytes[seg.start..seg.end];
        let pred = seg.mold.generate_slots(&params.mold_step, seg_bytes.len());
        if !is_relationally_isomorphic(&pred, seg_bytes) {
            return false;
        }
        covered = seg.end;
    }
    covered == bytes.len()
}

/// Abduit une perception de taille arbitraire avec mémoire matricielle bornée par `(l_cap, w_cap)`.
pub fn abduce_stream(params: &PhisharpParams, bytes: &[u8]) -> AbductionResult {
    if bytes.is_empty() {
        return AbductionResult {
            conclusion_bytes: Vec::new(),
            conjectures: Vec::new(),
            segments: Vec::new(),
            verified_exact: true,
        };
    }

    let first_len = fit_frame_len(bytes, params.l_cap, params.w_cap).max(1);
    let first_frame = encode_perception(&bytes[..first_len], params.l_cap, params.w_cap);
    let (first_mold, _) =
        abduce_frame_mental(params, &first_frame, &bytes[..first_len], None);
    let first_pred = first_mold.generate_slots(&params.mold_step, first_len);
    let first_conc =
        transduce_to_effect_alphabet(&first_pred, &first_mold.conclusion_slots, &bytes[..first_len]);

    let mut conjectures = vec![ConjectureEvent {
        perceived_len: first_len,
        conclusion_bytes: first_conc.clone(),
        revised: false,
    }];

    let mut segments = vec![VerifiedSegment {
        start: 0,
        end: first_len,
        conclusion_bytes: first_conc,
        mold: first_mold,
    }];

    let mut cursor = first_len;
    while cursor < bytes.len() {
        let step_len = fit_frame_len(&bytes[cursor..], params.l_cap, params.w_cap).max(1);
        let next_end = cursor + step_len;

        // 1. Tester si le Moule du segment actif courant régénère encore l'effet élargi
        let (seg_start, enlarged_pass) = {
            let last_seg = segments.last().expect("segment actif présent");
            let enlarged_slice = &bytes[last_seg.start..next_end];
            let enlarged_pred = last_seg
                .mold
                .generate_slots(&params.mold_step, enlarged_slice.len());
            (
                last_seg.start,
                is_relationally_isomorphic(&enlarged_pred, enlarged_slice),
            )
        };

        if enlarged_pass {
            let last_mut = segments.last_mut().expect("segment actif présent");
            last_mut.end = next_end;
            cursor = next_end;
            continue;
        }

        // 2. Le Moule ne régénère plus l'effet élargi -> révision de la conjecture
        let valid_len = {
            let last_seg = segments.last().expect("segment actif présent");
            let mut vl = cursor - last_seg.start;
            for probe in (cursor + 1)..=next_end {
                let sub_slice = &bytes[last_seg.start..probe];
                let sub_pred = last_seg
                    .mold
                    .generate_slots(&params.mold_step, sub_slice.len());
                if is_relationally_isomorphic(&sub_pred, sub_slice) {
                    vl = sub_slice.len();
                } else {
                    break;
                }
            }
            vl
        };

        let break_pos = seg_start + valid_len;
        segments.last_mut().expect("segment").end = break_pos;

        // Copie indépendante de m_struct pour le contexte mémoriel (aucun emprunt persistant sur `segments`)
        let prev_struct: Option<Vec<f32>> =
            segments.last().map(|s| s.mold.mem.m_struct.clone());

        let new_len = fit_frame_len(&bytes[break_pos..], params.l_cap, params.w_cap).max(1);
        let new_end = (break_pos + new_len).min(bytes.len());
        let new_slice = &bytes[break_pos..new_end];
        let new_frame = encode_perception(new_slice, params.l_cap, params.w_cap);
        let (new_mold, _) = abduce_frame_mental(
            params,
            &new_frame,
            new_slice,
            prev_struct.as_deref(),
        );
        let new_pred = new_mold.generate_slots(&params.mold_step, new_slice.len());
        let new_conc =
            transduce_to_effect_alphabet(&new_pred, &new_mold.conclusion_slots, new_slice);

        segments.push(VerifiedSegment {
            start: break_pos,
            end: new_end,
            conclusion_bytes: new_conc,
            mold: new_mold,
        });

        // 3. Réflexivité entre segments: les conclusions des segments forment une perception
        // pour la même procédure neuronale afin de découvrir une éventuelle méta-loi globale.
        if segments.len() >= 2 {
            let mut workspace_conc = Vec::new();
            for s in &segments {
                workspace_conc.extend_from_slice(&s.conclusion_bytes);
            }
            if workspace_conc.len() <= params.l_cap {
                let ws_frame =
                    encode_perception(&workspace_conc, params.l_cap, params.w_cap);
                if ws_frame.len == workspace_conc.len() {
                    let (meta_mold, _) = abduce_frame_mental(
                        params,
                        &ws_frame,
                        &workspace_conc,
                        prev_struct.as_deref(),
                    );
                    let full_pred = meta_mold.generate_slots(&params.mold_step, new_end);
                    if is_relationally_isomorphic(&full_pred, &bytes[..new_end]) {
                        let meta_conc = transduce_to_effect_alphabet(
                            &full_pred,
                            &meta_mold.conclusion_slots,
                            &bytes[..new_end],
                        );
                        segments.clear();
                        segments.push(VerifiedSegment {
                            start: 0,
                            end: new_end,
                            conclusion_bytes: meta_conc.clone(),
                            mold: meta_mold,
                        });
                        conjectures.push(ConjectureEvent {
                            perceived_len: new_end,
                            conclusion_bytes: meta_conc,
                            revised: true,
                        });
                        cursor = new_end;
                        continue;
                    }
                }
            }
        }

        let mut composite_conc = Vec::new();
        for s in &segments {
            composite_conc.extend_from_slice(&s.conclusion_bytes);
        }
        conjectures.push(ConjectureEvent {
            perceived_len: new_end,
            conclusion_bytes: composite_conc,
            revised: true,
        });
        cursor = new_end;
    }

    let mut final_conc = Vec::new();
    for s in &segments {
        final_conc.extend_from_slice(&s.conclusion_bytes);
    }
    let verified_exact = verify_segments_exact(params, &segments, bytes);

    AbductionResult {
        conclusion_bytes: final_conc,
        conjectures,
        segments,
        verified_exact,
    }
}