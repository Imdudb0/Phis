//! PTGRS : ne fabrique que E. La cause cachée ne sert qu'à l'évaluation post-hoc.
//! Le morphisme graphe -> octets est re-randomisé à CHAQUE épisode : tout motif
//! de surface appris à l'épisode t est faux à t+1.

use crate::autodiff::Rng64;

#[derive(Clone, Debug)]
pub struct HiddenCauseMeta {
    pub family: &'static str,
    pub true_latent_bits: usize,
    pub has_non_injective_fork: bool,
    pub has_surface_noise: bool,
}

#[derive(Clone)]
pub struct PtgrsEpisode {
    pub eff: Vec<u8>,
    pub hidden: HiddenCauseMeta,
}

#[derive(Clone, Copy)]
enum TermSym { NonTerm(usize), Term(usize) }

#[derive(Clone)]
struct TermNode { sym: TermSym, children: Vec<usize> }

#[derive(Clone)]
enum RhsStep { NewTerm(usize), NewNonTerm(usize, Vec<usize>), ShareArg(usize) }

#[derive(Clone)]
struct RewriteRule { prob: f64, steps: Vec<RhsStep> }

struct TermGraphSystem { rules: Vec<Vec<RewriteRule>> }

impl TermGraphSystem {
    fn new(n: usize) -> Self { Self { rules: vec![Vec::new(); n] } }
    fn add(&mut self, lhs: usize, prob: f64, steps: Vec<RhsStep>) {
        self.rules[lhs].push(RewriteRule { prob, steps });
    }
    fn rewrite(&self, root: usize, max_nodes: usize, rng: &mut Rng64) -> Vec<usize> {
        let mut nodes = vec![TermNode { sym: TermSym::NonTerm(root), children: Vec::new() }];
        let mut expanded: Vec<Option<Vec<usize>>> = vec![None];
        let mut queue = vec![0usize];
        while let Some(nid) = queue.pop() {
            if expanded[nid].is_some() || nodes.len() >= max_nodes { continue; }
            let nt = match nodes[nid].sym { TermSym::NonTerm(i) => i, _ => continue };
            let prods = &self.rules[nt];
            if prods.is_empty() { expanded[nid] = Some(Vec::new()); continue; }
            let u = rng.next_f64();
            let mut acc = 0.0;
            let mut chosen = &prods[prods.len() - 1];
            for r in prods { acc += r.prob; if u <= acc { chosen = r; break; } }
            let parent_args = nodes[nid].children.clone();
            let mut produced = Vec::new();
            for step in &chosen.steps {
                match step {
                    RhsStep::NewTerm(t) => {
                        let id = nodes.len();
                        nodes.push(TermNode { sym: TermSym::Term(*t), children: Vec::new() });
                        expanded.push(None);
                        produced.push(id);
                    }
                    RhsStep::NewNonTerm(nt2, amap) => {
                        let args: Vec<usize> = amap.iter()
                            .filter_map(|&i| parent_args.get(i).copied()).collect();
                        let id = nodes.len();
                        nodes.push(TermNode { sym: TermSym::NonTerm(*nt2), children: args });
                        expanded.push(None);
                        produced.push(id);
                        queue.push(id);
                    }
                    RhsStep::ShareArg(i) => {
                        if let Some(&sid) = parent_args.get(*i) {
                            produced.push(sid);
                            if expanded[sid].is_none() { queue.push(sid); }
                        }
                    }
                }
            }
            expanded[nid] = Some(produced);
        }
        let mut out = Vec::new();
        let mut stack = vec![0usize];
        let mut safety = 0;
        while let Some(nid) = stack.pop() {
            safety += 1;
            if safety > 2048 { break; }
            match nodes[nid].sym {
                TermSym::Term(t) => out.push(t),
                TermSym::NonTerm(_) => {
                    if let Some(ch) = &expanded[nid] {
                        for &c in ch.iter().rev() { stack.push(c); }
                    }
                }
            }
        }
        out
    }
}

fn byte_morphism(
    terms: &[usize], num_terms: usize, allow_multi: bool, noise: f64, rng: &mut Rng64,
) -> (Vec<u8>, bool) {
    let mut palette: Vec<u8> = (0u8..=255).collect();
    rng.shuffle(&mut palette);
    let mut tb: Vec<Vec<u8>> = Vec::with_capacity(num_terms);
    let shared_prefix = palette[num_terms + 1];
    let mut cur = 0usize;
    for t in 0..num_terms {
        let len = if allow_multi && rng.next_f64() < 0.25 { 2 } else { 1 };
        if len == 1 {
            tb.push(vec![palette[cur]]); cur += 1;
        } else {
            let b0 = if t > 0 && rng.next_f64() < 0.5 { shared_prefix }
                     else { let b = palette[cur]; cur += 1; b };
            let b1 = palette[cur]; cur += 1;
            tb.push(vec![b0, b1]);
        }
    }
    let nb = palette[(cur + 2) % 256];
    let mut eff = Vec::with_capacity(terms.len() * 2);
    let mut injected = false;
    for &t in terms {
        eff.extend_from_slice(&tb[t % num_terms]);
        if noise > 0.0 && rng.next_f64() < noise { eff.push(nb); injected = true; }
    }
    (eff, injected)
}

fn meta(family: &'static str, bits: usize, fork: bool, noise: bool) -> HiddenCauseMeta {
    HiddenCauseMeta { family, true_latent_bits: bits,
                      has_non_injective_fork: fork, has_surface_noise: noise }
}

fn gen_periodic(rng: &mut Rng64) -> PtgrsEpisode {
    let k = 2 + rng.next_usize(2);
    let reps = 4 + rng.next_usize(3);
    let mut terms = Vec::new();
    for _ in 0..reps { for s in 0..k { for _ in 0..2 { terms.push(s); } } }
    let (eff, n) = byte_morphism(&terms, k, false, 0.0, rng);
    PtgrsEpisode { eff, hidden: meta("PeriodicCycle", if k == 2 { 1 } else { 2 }, false, n) }
}

fn gen_bridge(rng: &mut Rng64) -> PtgrsEpisode {
    let bl = 1 + rng.next_usize(3);
    let mut sys = TermGraphSystem::new(5);
    let nseg = 5 + rng.next_usize(4);
    sys.add(0, 1.0, (0..nseg).map(|_| RhsStep::NewNonTerm(1, vec![])).collect());
    sys.add(1, 0.5, vec![RhsStep::NewNonTerm(2, vec![])]);
    sys.add(1, 0.5, vec![RhsStep::NewNonTerm(3, vec![])]);
    sys.add(4, 1.0, (0..bl).map(|i| RhsStep::NewTerm(4 + i)).collect());
    sys.add(2, 1.0, vec![RhsStep::NewTerm(0), RhsStep::NewNonTerm(4, vec![]), RhsStep::NewTerm(2)]);
    sys.add(3, 1.0, vec![RhsStep::NewTerm(1), RhsStep::NewNonTerm(4, vec![]), RhsStep::NewTerm(3)]);
    let terms = sys.rewrite(0, 512, rng);
    let (eff, n) = byte_morphism(&terms, 4 + bl, false, 0.0, rng);
    PtgrsEpisode { eff, hidden: meta("DelayedBridge", 1, false, n) }
}

fn gen_balanced(rng: &mut Rng64) -> PtgrsEpisode {
    let reps = 4 + rng.next_usize(4);
    let bl = 1 + rng.next_usize(2);
    let mut terms = Vec::new();
    for _ in 0..reps {
        terms.push(0);
        for b in 0..bl { terms.push(2 + b); }
        terms.push(1);
        for b in 0..bl { terms.push(2 + b); }
    }
    let noise = if rng.next_f64() < 0.35 { 0.08 } else { 0.0 };
    let (eff, n) = byte_morphism(&terms, 2 + bl, false, noise, rng);
    PtgrsEpisode { eff, hidden: meta("BalancedSwitch", 1, false, n) }
}

fn gen_fork(rng: &mut Rng64) -> PtgrsEpisode {
    let mut sys = TermGraphSystem::new(4);
    sys.add(0, 1.0, vec![
        RhsStep::NewNonTerm(1, vec![]), RhsStep::NewTerm(5),
        RhsStep::NewNonTerm(2, vec![]), RhsStep::NewTerm(5),
        RhsStep::NewNonTerm(3, vec![]), RhsStep::NewTerm(5),
        RhsStep::NewNonTerm(3, vec![]), RhsStep::NewTerm(5),
        RhsStep::NewNonTerm(1, vec![]), RhsStep::NewTerm(5),
        RhsStep::NewNonTerm(2, vec![]),
    ]);
    sys.add(1, 1.0, vec![RhsStep::NewTerm(0), RhsStep::NewTerm(1), RhsStep::NewTerm(3)]);
    sys.add(2, 1.0, vec![RhsStep::NewTerm(1), RhsStep::NewTerm(2), RhsStep::NewTerm(4)]);
    sys.add(3, 0.5, vec![RhsStep::NewTerm(0), RhsStep::NewTerm(1), RhsStep::NewTerm(2), RhsStep::NewTerm(3)]);
    sys.add(3, 0.5, vec![RhsStep::NewTerm(0), RhsStep::NewTerm(1), RhsStep::NewTerm(2), RhsStep::NewTerm(4)]);
    let terms = sys.rewrite(0, 512, rng);
    let (eff, n) = byte_morphism(&terms, 6, false, 0.0, rng);
    PtgrsEpisode { eff, hidden: meta("NonInjectiveFork", 2, true, n) }
}

fn gen_multi(rng: &mut Rng64, big: bool) -> PtgrsEpisode {
    let mut terms = Vec::new();
    for _ in 0..(3 + rng.next_usize(3)) { terms.extend_from_slice(&[0, 0, 1, 1]); }
    terms.push(2);
    for _ in 0..(2 + rng.next_usize(2)) { terms.extend_from_slice(&[3, 4, 5, 6, 7, 4, 5, 8]); }
    let mut nt = 9; let mut bits = 2;
    if big || rng.next_f64() < 0.55 {
        terms.push(2);
        for _ in 0..(2 + rng.next_usize(2)) { terms.extend_from_slice(&[9, 10, 11, 10]); }
        nt = 12; bits = 3;
    }
    let multi = rng.next_f64() < 0.2;
    let (eff, n) = byte_morphism(&terms, nt, multi, 0.0, rng);
    PtgrsEpisode { eff, hidden: meta("MultiModule", bits, false, n) }
}

fn gen_homonymic(rng: &mut Rng64) -> PtgrsEpisode {
    let mut sys = TermGraphSystem::new(4);
    let reps = 4 + rng.next_usize(3);
    sys.add(0, 1.0, (0..reps).map(|_| RhsStep::NewNonTerm(1, vec![])).collect());
    sys.add(1, 0.5, vec![RhsStep::NewNonTerm(2, vec![]), RhsStep::NewTerm(2),
                         RhsStep::NewTerm(3), RhsStep::NewNonTerm(2, vec![])]);
    sys.add(1, 0.5, vec![RhsStep::NewNonTerm(3, vec![]), RhsStep::NewTerm(2),
                         RhsStep::NewTerm(3), RhsStep::NewNonTerm(3, vec![])]);
    sys.add(2, 1.0, vec![RhsStep::NewTerm(0)]);
    sys.add(3, 1.0, vec![RhsStep::NewTerm(1)]);
    let terms = sys.rewrite(0, 512, rng);
    let (eff, n) = byte_morphism(&terms, 4, true, 0.08, rng);
    PtgrsEpisode { eff, hidden: meta("SharedHomonymic", 2, false, n) }
}

/// Filtre de surface : c >= 2, L >= 10, entropie bigramme >= 0.08 bit/transition.
/// Recalculé sur les octets (seq.rs n'existe plus). Aucun effet sur le modèle.
fn surface_ok(eff: &[u8]) -> bool {
    if eff.len() < 10 { return false; }
    let mut map = [usize::MAX; 256];
    let mut c = 0usize;
    let mut y = Vec::with_capacity(eff.len());
    for &b in eff {
        if map[b as usize] == usize::MAX { map[b as usize] = c; c += 1; }
        y.push(map[b as usize]);
    }
    if c < 2 { return false; }
    let mut bi = vec![vec![0usize; c]; c];
    let mut row = vec![0usize; c];
    for t in 0..y.len() - 1 { bi[y[t]][y[t + 1]] += 1; row[y[t]] += 1; }
    let mut l_bi = 0.0;
    for t in 0..y.len() - 1 {
        let p = bi[y[t]][y[t + 1]] as f64 / row[y[t]] as f64;
        l_bi += p.max(1e-300).log2();
    }
    l_bi /= (y.len() - 1) as f64;
    -l_bi >= 0.08
}

pub fn sample_episode(rng: &mut Rng64, step: usize) -> PtgrsEpisode {
    for _ in 0..16 {
        let ep = match step % 6 {
            0 => gen_periodic(rng),
            1 => gen_bridge(rng),
            2 => gen_balanced(rng),
            3 => gen_fork(rng),
            4 => gen_multi(rng, step % 12 == 4),
            _ => gen_homonymic(rng),
        };
        if surface_ok(&ep.eff) { return ep; }
    }
    gen_periodic(rng)
}

pub fn canonical_eval_suite() -> Vec<PtgrsEpisode> {
    let cases: [(&'static str, &[u8], usize, bool, bool); 5] = [
        ("Eval_Pair",       b"0011001100110011", 1, false, false),
        ("Eval_Bridge",     b"aMNcbMNdaMNcbMNdaMNcbMNd", 1, false, false),
        ("Eval_Balanced",   b"aMbMaMbMaMbMaMbM", 1, false, false),
        ("Eval_Noisy",      b"aMbMaMbMaXMbMaMbMaMbM", 1, false, true),
        ("Eval_TwoMod",     b"001100110011#aMNcbMNdaMNcbMNd#pQrQpQrQ", 3, false, false),
    ];
    cases.iter().map(|&(f, b, bits, fork, noise)| PtgrsEpisode {
        eff: b.to_vec(), hidden: meta(f, bits, fork, noise),
    }).collect()
}