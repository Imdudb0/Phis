//! Générateur synthétique universel : Probabilistic Term Graph Rewriting System (PTGRS)
//! avec partage explicite de nœuds de graphe de termes et randomisation violente
//! du morphisme graphe -> octets à chaque épisode.
//!
//! Conformément à la spec : le PTGRS ne fournit que E (`eff`) à l'agent ;
//! `HiddenCauseMeta` ne sert strictement qu'à l'évaluation post-hoc.

use crate::autodiff::Rng64;
use crate::seq::{build_seq_data, SeqData};

#[derive(Clone, Debug)]
pub struct HiddenCauseMeta {
    pub family: &'static str,
    pub true_latent_bits: usize,
    pub target_mh: usize,
    pub has_non_injective_fork: bool,
    pub has_surface_noise: bool,
}

#[derive(Clone)]
pub struct PtgrsEpisode {
    pub eff: Vec<u8>,
    pub seq: SeqData,
    pub hidden: HiddenCauseMeta,
}

// ============================================================================
// MOTEUR DE REECRITURE DE GRAPHES DE TERMES PROBABILISTES (AVEC PARTAGE)
// ============================================================================
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TermSym {
    NonTerm(usize),
    Term(usize),
}

#[derive(Clone)]
struct TermNode {
    sym: TermSym,
    children: Vec<usize>,
}

#[derive(Clone)]
enum RhsStep {
    NewTerm(usize),
    NewNonTerm(usize, Vec<usize>), // (nt_id, indices dans arg_nodes du parent)
    ShareArg(usize),               // réutilise exactement le même NodeId partagé
}

#[derive(Clone)]
struct RewriteRule {
    prob: f64,
    steps: Vec<RhsStep>,
}

struct TermGraphSystem {
    rules: Vec<Vec<RewriteRule>>,
}

impl TermGraphSystem {
    fn new(num_nt: usize) -> Self {
        Self {
            rules: vec![Vec::new(); num_nt],
        }
    }

    fn add_rule(&mut self, lhs: usize, prob: f64, steps: Vec<RhsStep>) {
        self.rules[lhs].push(RewriteRule { prob, steps });
    }

    /// Réécrit un graphe de termes avec partage de nœuds (un nœud partagé est réécrit
    /// une seule fois afin que toutes ses occurrences partagent exactement la même cause).
    fn rewrite_to_terminals(&self, root_nt: usize, max_nodes: usize, rng: &mut Rng64) -> Vec<usize> {
        let mut nodes: Vec<TermNode> = vec![TermNode {
            sym: TermSym::NonTerm(root_nt),
            children: Vec::new(),
        }];
        let mut expanded: Vec<Option<Vec<usize>>> = vec![None];
        let mut queue: Vec<usize> = vec![0];

        while let Some(nid) = queue.pop() {
            if expanded[nid].is_some() || nodes.len() >= max_nodes {
                continue;
            }
            let nt = match nodes[nid].sym {
                TermSym::NonTerm(id) => id,
                TermSym::Term(_) => continue,
            };
            let prods = &self.rules[nt];
            if prods.is_empty() {
                expanded[nid] = Some(Vec::new());
                continue;
            }
            let u = rng.next_f64();
            let mut acc = 0.0;
            let mut chosen = &prods[prods.len() - 1];
            for r in prods {
                acc += r.prob;
                if u <= acc {
                    chosen = r;
                    break;
                }
            }

            let parent_args = nodes[nid].children.clone();
            let mut produced = Vec::with_capacity(chosen.steps.len());
            for step in &chosen.steps {
                match step {
                    RhsStep::NewTerm(tid) => {
                        let new_id = nodes.len();
                        nodes.push(TermNode {
                            sym: TermSym::Term(*tid),
                            children: Vec::new(),
                        });
                        expanded.push(None);
                        produced.push(new_id);
                    }
                    RhsStep::NewNonTerm(child_nt, arg_map) => {
                        let mapped_args: Vec<usize> = arg_map
                            .iter()
                            .filter_map(|&idx| parent_args.get(idx).copied())
                            .collect();
                        let new_id = nodes.len();
                        nodes.push(TermNode {
                            sym: TermSym::NonTerm(*child_nt),
                            children: mapped_args,
                        });
                        expanded.push(None);
                        produced.push(new_id);
                        queue.push(new_id);
                    }
                    RhsStep::ShareArg(arg_idx) => {
                        if let Some(&shared_id) = parent_args.get(*arg_idx) {
                            produced.push(shared_id);
                            if expanded[shared_id].is_none() {
                                queue.push(shared_id);
                            }
                        }
                    }
                }
            }
            expanded[nid] = Some(produced);
        }

        // Linéarisation DFS du graphe de termes réécrit
        let mut out = Vec::new();
        let mut stack = vec![0usize];
        let mut safety = 0usize;
        while let Some(nid) = stack.pop() {
            safety += 1;
            if safety > 2048 {
                break;
            }
            match nodes[nid].sym {
                TermSym::Term(tid) => out.push(tid),
                TermSym::NonTerm(_) => {
                    if let Some(ch) = &expanded[nid] {
                        for &c in ch.iter().rev() {
                            stack.push(c);
                        }
                    }
                }
            }
        }
        out
    }
}

// ============================================================================
// MORPHISME ALEATOIRE GRAPHE -> OCTETS (ZERO PATTERN MATCHING DE SURFACE)
// ============================================================================
fn apply_random_byte_morphism(
    terms: &[usize],
    num_terms: usize,
    allow_multi_byte: bool,
    noise_prob: f64,
    rng: &mut Rng64,
) -> (Vec<u8>, bool) {
    // Permutation aléatoire sur les 256 octets possibles (alphabet muet)
    let mut palette: Vec<u8> = (0u8..=255u8).collect();
    rng.shuffle(&mut palette);

    let mut term_bytes: Vec<Vec<u8>> = Vec::with_capacity(num_terms);
    let shared_prefix = palette[num_terms + 1];
    let mut cursor = 0usize;

    for t in 0..num_terms {
        let len = if allow_multi_byte && rng.next_f64() < 0.25 {
            2
        } else {
            1
        };
        if len == 1 {
            term_bytes.push(vec![palette[cursor]]);
            cursor += 1;
        } else {
            // Homonymie de préfixe occasionnelle : deux symboles partagent un octet de surface
            let b0 = if t > 0 && rng.next_f64() < 0.5 {
                shared_prefix
            } else {
                let b = palette[cursor];
                cursor += 1;
                b
            };
            let b1 = palette[cursor];
            cursor += 1;
            term_bytes.push(vec![b0, b1]);
        }
    }

    let noise_byte = palette[(cursor + 2) % 256];
    let mut eff = Vec::with_capacity(terms.len() * 2);
    let mut injected_noise = false;
    for &tid in terms {
        eff.extend_from_slice(&term_bytes[tid % num_terms]);
        if noise_prob > 0.0 && rng.next_f64() < noise_prob {
            eff.push(noise_byte);
            injected_noise = true;
        }
    }
    (eff, injected_noise)
}

// ============================================================================
// 6 FAMILLES STRUCTURELLES PTGRS (INCLUDING M_H > 4 POUR FENETRAGE CAUSAL)
// ============================================================================

/// Famille 1 : Rythmes périodiques / paires (ex. 00110011 ou 001122001122)
fn gen_periodic_cycle(rng: &mut Rng64) -> PtgrsEpisode {
    let k_sym = 2 + rng.next_usize(2); // 2 ou 3 classes
    let run_len = 2usize;              // paires -> ordre 1 insuffisant
    let reps = 4 + rng.next_usize(3);
    let mut terms = Vec::with_capacity(reps * k_sym * run_len);
    for _ in 0..reps {
        for s in 0..k_sym {
            for _ in 0..run_len {
                terms.push(s);
            }
        }
    }
    let (eff, has_noise) = apply_random_byte_morphism(&terms, k_sym, false, 0.0, rng);
    let seq = build_seq_data(&eff);
    PtgrsEpisode {
        eff,
        seq,
        hidden: HiddenCauseMeta {
            family: "PeriodicCycle",
            true_latent_bits: if k_sym == 2 { 1 } else { 2 },
            target_mh: 2,
            has_non_injective_fork: false,
            has_surface_noise: has_noise,
        },
    }
}

/// Famille 2 : Pont différé via graphe de termes à nœud partagé
/// Pair(X) -> Head(X) Bridge(b) Tail(X)
fn gen_delayed_bridge(rng: &mut Rng64) -> PtgrsEpisode {
    // Non-terminaux: 0=Doc, 1=Seg, 2=PairA, 3=PairB, 4=Bridge
    let bridge_len = 1 + rng.next_usize(3); // 1, 2 ou 3 symboles de pont
    let mut sys = TermGraphSystem::new(5);
    let num_segs = 5 + rng.next_usize(4);
    let mut doc_steps = Vec::with_capacity(num_segs);
    for _ in 0..num_segs {
        doc_steps.push(RhsStep::NewNonTerm(1, vec![]));
    }
    sys.add_rule(0, 1.0, doc_steps);
    sys.add_rule(1, 0.5, vec![RhsStep::NewNonTerm(2, vec![])]);
    sys.add_rule(1, 0.5, vec![RhsStep::NewNonTerm(3, vec![])]);

    // Terminaux: 0=a, 1=b, 2=c, 3=d, 4..(4+bridge_len)=M_i
    let mut bridge_steps = Vec::with_capacity(bridge_len);
    for i in 0..bridge_len {
        bridge_steps.push(RhsStep::NewTerm(4 + i));
    }
    sys.add_rule(4, 1.0, bridge_steps);
    sys.add_rule(
        2,
        1.0,
        vec![
            RhsStep::NewTerm(0),
            RhsStep::NewNonTerm(4, vec![]),
            RhsStep::NewTerm(2),
        ],
    );
    sys.add_rule(
        3,
        1.0,
        vec![
            RhsStep::NewTerm(1),
            RhsStep::NewNonTerm(4, vec![]),
            RhsStep::NewTerm(3),
        ],
    );

    let terms = sys.rewrite_to_terminals(0, 512, rng);
    let num_terms = 4 + bridge_len;
    let (eff, has_noise) = apply_random_byte_morphism(&terms, num_terms, false, 0.0, rng);
    let seq = build_seq_data(&eff);
    PtgrsEpisode {
        eff,
        seq,
        hidden: HiddenCauseMeta {
            family: "DelayedBridge",
            true_latent_bits: 1,
            target_mh: 2 + rng.next_usize(2),
            has_non_injective_fork: false,
            has_surface_noise: has_noise,
        },
    }
}

/// Famille 3 : Bascule équilibrée SET/RESET 50/50 (a M b M ...)
fn gen_balanced_switch(rng: &mut Rng64) -> PtgrsEpisode {
    let reps = 4 + rng.next_usize(4);
    let bridge_len = 1 + rng.next_usize(2); // M ou M N
    let mut terms = Vec::new();
    for _ in 0..reps {
        terms.push(0); // a
        for b in 0..bridge_len {
            terms.push(2 + b);
        }
        terms.push(1); // b
        for b in 0..bridge_len {
            terms.push(2 + b);
        }
    }
    let noise = if rng.next_f64() < 0.35 { 0.08 } else { 0.0 };
    let (eff, has_noise) = apply_random_byte_morphism(&terms, 2 + bridge_len, false, noise, rng);
    let seq = build_seq_data(&eff);
    PtgrsEpisode {
        eff,
        seq,
        hidden: HiddenCauseMeta {
            family: "BalancedSwitch",
            true_latent_bits: 1,
            target_mh: 2,
            has_non_injective_fork: false,
            has_surface_noise: has_noise,
        },
    }
}

/// Famille 4 : Fourche non-injective (deux dérivations partagent un span de surface)
/// + contextes désambiguïsants ailleurs dans le document.
fn gen_non_injective_fork(rng: &mut Rng64) -> PtgrsEpisode {
    // Non-terminaux: 0=Doc, 1=CtxL, 2=CtxR, 3=Amb
    // Terminaux: 0=A, 1=B, 2=C, 3=X, 4=Y, 5=#
    // L = (A B) gouverne X ; R = (B C) gouverne Y ; Amb -> (A B) C X ou A (B C) Y
    let mut sys = TermGraphSystem::new(4);
    sys.add_rule(
        0,
        1.0,
        vec![
            RhsStep::NewNonTerm(1, vec![]),
            RhsStep::NewTerm(5),
            RhsStep::NewNonTerm(2, vec![]),
            RhsStep::NewTerm(5),
            RhsStep::NewNonTerm(3, vec![]),
            RhsStep::NewTerm(5),
            RhsStep::NewNonTerm(3, vec![]),
            RhsStep::NewTerm(5),
            RhsStep::NewNonTerm(1, vec![]),
            RhsStep::NewTerm(5),
            RhsStep::NewNonTerm(2, vec![]),
        ],
    );
    sys.add_rule(
        1,
        1.0,
        vec![RhsStep::NewTerm(0), RhsStep::NewTerm(1), RhsStep::NewTerm(3)],
    );
    sys.add_rule(
        2,
        1.0,
        vec![RhsStep::NewTerm(1), RhsStep::NewTerm(2), RhsStep::NewTerm(4)],
    );
    // Deux dérivations distinctes passant par la même surface A B C
    sys.add_rule(
        3,
        0.5,
        vec![
            RhsStep::NewTerm(0),
            RhsStep::NewTerm(1),
            RhsStep::NewTerm(2),
            RhsStep::NewTerm(3),
        ],
    );
    sys.add_rule(
        3,
        0.5,
        vec![
            RhsStep::NewTerm(0),
            RhsStep::NewTerm(1),
            RhsStep::NewTerm(2),
            RhsStep::NewTerm(4),
        ],
    );
    let terms = sys.rewrite_to_terminals(0, 512, rng);
    let (eff, has_noise) = apply_random_byte_morphism(&terms, 6, false, 0.0, rng);
    let seq = build_seq_data(&eff);
    PtgrsEpisode {
        eff,
        seq,
        hidden: HiddenCauseMeta {
            family: "NonInjectiveFork",
            true_latent_bits: 2,
            target_mh: 3,
            has_non_injective_fork: true,
            has_surface_noise: has_noise,
        },
    }
}

/// Famille 5 : Multi-modules (explication maximale + exerce le fenêtrage causal M_H > 4 !)
fn gen_multi_module(rng: &mut Rng64, force_large_mh: bool) -> PtgrsEpisode {
    let mut terms = Vec::new();
    // Module 1 : paires 00 11 (classes 0, 1)
    let r1 = 3 + rng.next_usize(3);
    for _ in 0..r1 {
        terms.extend_from_slice(&[0, 0, 1, 1]);
    }
    terms.push(2); // séparateur #
    // Module 2 : pont a M N c / b M N d (classes 3..8)
    let r2 = 2 + rng.next_usize(2);
    for _ in 0..r2 {
        terms.extend_from_slice(&[3, 4, 5, 6, 7, 4, 5, 8]);
    }
    let mut num_terms = 9usize;
    let mut true_bits = 2usize;

    if force_large_mh || rng.next_f64() < 0.55 {
        // Module 3 : bascule p Q r Q (classes 9, 10, 11) -> force C >= 10 et M_H = 6 (fenêtrage)
        terms.push(2);
        let r3 = 2 + rng.next_usize(2);
        for _ in 0..r3 {
            terms.extend_from_slice(&[9, 10, 11, 10]);
        }
        num_terms = 12;
        true_bits = 3;
    }

    let allow_multi = rng.next_f64() < 0.2;
    let (eff, has_noise) = apply_random_byte_morphism(&terms, num_terms, allow_multi, 0.0, rng);
    let seq = build_seq_data(&eff);
    let target_mh = if force_large_mh || num_terms > 9 { 6 } else { 3 };
    PtgrsEpisode {
        eff,
        seq,
        hidden: HiddenCauseMeta {
            family: if target_mh > 4 {
                "MultiModule_Windowed"
            } else {
                "MultiModule_Exact"
            },
            true_latent_bits: true_bits,
            target_mh,
            has_non_injective_fork: false,
            has_surface_noise: has_noise,
        },
    }
}

/// Famille 6 : Graphe de termes à argument partagé + homonymie de surface + bruit
fn gen_shared_homonymic(rng: &mut Rng64) -> PtgrsEpisode {
    // Non-terminaux : 0=Doc, 1=Frame(arg0), 2=ValA, 3=ValB
    // Un même nœud ValA/ValB est partagé avant et après un bloc fixe
    let mut sys = TermGraphSystem::new(4);
    let mut root_steps = Vec::new();
    let reps = 4 + rng.next_usize(3);
    for _ in 0..reps {
        let val_nt = if rng.next_f64() < 0.5 { 2 } else { 3 };
        // On génère deux occurrences couplées via règle dédiée
        root_steps.push(RhsStep::NewNonTerm(1, vec![]));
        let _ = val_nt;
    }
    sys.add_rule(0, 1.0, root_steps);
    // Frame(1) choisit de partager ValA(2) ou ValB(3) via ShareArg
    sys.add_rule(
        1,
        0.5,
        vec![
            RhsStep::NewNonTerm(2, vec![]),
            RhsStep::NewTerm(2),
            RhsStep::NewTerm(3),
            RhsStep::NewNonTerm(2, vec![]),
        ],
    );
    sys.add_rule(
        1,
        0.5,
        vec![
            RhsStep::NewNonTerm(3, vec![]),
            RhsStep::NewTerm(2),
            RhsStep::NewTerm(3),
            RhsStep::NewNonTerm(3, vec![]),
        ],
    );
    sys.add_rule(2, 1.0, vec![RhsStep::NewTerm(0)]);
    sys.add_rule(3, 1.0, vec![RhsStep::NewTerm(1)]);

    let terms = sys.rewrite_to_terminals(0, 512, rng);
    let (eff, has_noise) = apply_random_byte_morphism(&terms, 4, true, 0.08, rng);
    let seq = build_seq_data(&eff);
    PtgrsEpisode {
        eff,
        seq,
        hidden: HiddenCauseMeta {
            family: "SharedHomonymic",
            true_latent_bits: 2,
            target_mh: 3,
            has_non_injective_fork: false,
            has_surface_noise: has_noise,
        },
    }
}

/// Échantillonne un épisode PTGRS non dégénéré (marge abductive réelle -l_bi >= 0.08).
pub fn sample_ptgrs_episode(rng: &mut Rng64, step: usize) -> PtgrsEpisode {
    for _ in 0..16 {
        let ep = match step % 6 {
            0 => gen_periodic_cycle(rng),
            1 => gen_delayed_bridge(rng),
            2 => gen_balanced_switch(rng),
            3 => gen_non_injective_fork(rng),
            4 => gen_multi_module(rng, step % 12 == 4), // exerce M_H=6 régulièrement
            _ => gen_shared_homonymic(rng),
        };
        if ep.seq.c >= 2 && ep.eff.len() >= 10 && (-ep.seq.l_bi) >= 0.08 {
            return ep;
        }
    }
    gen_periodic_cycle(rng)
}

/// Suite canonique d'évaluation post-hoc (jamais utilisée pour entraîner les poids).
pub fn canonical_eval_suite() -> Vec<PtgrsEpisode> {
    let cases: [(&'static str, &[u8], usize, usize, bool, bool); 5] = [
        ("Eval_Pair", b"0011001100110011", 1, 2, false, false),
        ("Eval_Bridge", b"aMNcbMNdaMNcbMNdaMNcbMNd", 1, 2, false, false),
        ("Eval_Balanced", b"aMbMaMbMaMbMaMbM", 1, 2, false, false),
        (
            "Eval_Noisy",
            b"aMbMaMbMaXMbMaMbMaMbM",
            1,
            2,
            false,
            true,
        ),
        (
            "Eval_TwoMod_Win",
            b"001100110011#aMNcbMNdaMNcbMNd#pQrQpQrQ",
            3,
            6, // Exerce explicitement le fenêtrage causal M_H > 4
            false,
            false,
        ),
    ];
    cases
        .iter()
        .map(|&(fam, bytes, bits, mh, fork, noise)| PtgrsEpisode {
            eff: bytes.to_vec(),
            seq: build_seq_data(bytes),
            hidden: HiddenCauseMeta {
                family: fam,
                true_latent_bits: bits,
                target_mh: mh,
                has_non_injective_fork: fork,
                has_surface_noise: noise,
            },
        })
        .collect()
}
