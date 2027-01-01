use crate::bisim::{Lts, bisimilar};
use crate::multi::causes_in;
use crate::percept::Perception;

/// Étendue de positions.
type Span = (usize, usize);
/// Symbole : rang de la première étendue égale (position + égalité, rien d'autre).
type Sym = usize;

#[derive(Clone, PartialEq)]
enum Tree {
    Sense(Sym, Sym),      // catégorie, sens
    Rule(Sym, Vec<Tree>), // catégorie, parties
}

pub struct Answer {
    /// Définitions des notions dont le processus est bisimilaire à celui de la requête.
    pub definitions: Vec<Vec<u8>>,
    /// Pour chaque effet, ses causes, dites avec les octets perçus.
    pub causes: Vec<Vec<Vec<u8>>>,
}

/// Mémoire de travail : naît et meurt avec un `ask`.
struct Reading<'a> {
    p: &'a Perception,
    mark: Span,                   // le premier séparateur perçu
    symbols: Vec<Span>,
    rules: Vec<(Sym, Vec<Sym>)>,  // tête -> catégories
    senses: Vec<(Sym, Sym, Sym)>, // catégorie, mot, sens
    texts: Vec<(Sym, Span)>,      // tête, définition telle que perçue
    shown: Vec<(Sym, Vec<Span>)>, // nom, percepts montrés
    effects: Vec<Vec<Sym>>,       // ce qu'il faut expliquer
}

fn equal(p: &Perception, a: Span, b: Span) -> bool {
    a.1 - a.0 == b.1 - b.0 && (a.0..a.1).zip(b.0..b.1).all(|(i, j)| p.same(i, j))
}

/// Coupe une étendue aux positions marquées (morceaux vides gardés).
fn cut((start, end): Span, marked: impl Fn(usize) -> bool) -> Vec<Span> {
    let mut pieces = Vec::new();
    let mut from = start;
    for i in start..end {
        if marked(i) {
            pieces.push((from, i));
            from = i + 1;
        }
    }
    pieces.push((from, end));
    pieces
}

fn add<T: PartialEq>(set: &mut Vec<T>, x: T) {
    if !set.contains(&x) {
        set.push(x);
    }
}

impl<'a> Reading<'a> {
    fn of(p: &'a Perception) -> Self {
        let mut r = Reading {
            p,
            mark: (0, 0),
            symbols: Vec::new(),
            rules: Vec::new(),
            senses: Vec::new(),
            texts: Vec::new(),
            shown: Vec::new(),
            effects: Vec::new(),
        };
        let Some(end) = p.len().checked_sub(1) else {
            return r;
        };
        // La dernière position montre le terminateur ; le premier enregistrement, les séparateurs.
        let mut records = cut((0, end), |i| p.same(i, end)).into_iter();
        let marks = records.next().unwrap_or_default();
        r.mark = (marks.0, marks.1.min(marks.0 + 1));
        let blank = |i: usize| (marks.0..marks.1).any(|m| p.same(i, m));
        let (mut asking, mut definitions) = (false, Vec::new());
        for record in records {
            let words: Vec<Span> = cut(record, &blank).into_iter().filter(|w| w.0 < w.1).collect();
            if words.is_empty() {
                asking = true;
            } else if asking {
                let effect: Vec<Sym> = words.iter().map(|&w| r.sym(w)).collect();
                r.effects.push(effect);
            } else if blank(record.0) {
                let name = r.sym(words[0]);
                r.shown.push((name, words[1..].to_vec()));
            } else if words.len() > 1 {
                definitions.push((words, record.1));
            }
        }
        // Une catégorie est ce qui est en tête d'une définition. Une définition qui
        // commence par une catégorie compose ; sinon elle donne un mot et son sens.
        let heads: Vec<Sym> = definitions.iter().map(|(w, _)| r.sym(w[0])).collect();
        for (&head, (words, stop)) in heads.iter().zip(definitions) {
            let body: Vec<Sym> = words[1..].iter().map(|&w| r.sym(w)).collect();
            r.texts.push((head, (words[1].0, stop)));
            if heads.contains(&body[0]) {
                r.rules.push((head, body));
            } else {
                let sense = match words.get(2) {
                    Some(&(from, _)) => r.sym((from, words[words.len() - 1].1)),
                    None => body[0],
                };
                r.senses.push((head, body[0], sense));
            }
        }
        r
    }

    fn sym(&mut self, span: Span) -> Sym {
        let p = self.p;
        let known = self.symbols.iter().position(|&s| equal(p, s, span));
        known.unwrap_or_else(|| {
            self.symbols.push(span);
            self.symbols.len() - 1
        })
    }

    fn bytes(&self, (from, to): Span) -> Vec<u8> {
        self.p.express(&(from..to).collect::<Vec<_>>())
    }

    /// Les causes d'un effet : un seul invariant, irréductible, qui le produit en entier.
    fn causes(&self, effect: &[Sym]) -> Vec<Tree> {
        let mut found = Vec::new();
        for s in 0..self.symbols.len() {
            if !self.rules.iter().any(|(_, body)| body[..] == [s]) {
                self.derive(s, effect, &[]).into_iter().for_each(|t| add(&mut found, t));
            }
        }
        found
    }

    /// Causes distinctes de `effect` sous `category`. `open` : catégories déjà ouvertes
    /// sur cette même étendue, car se contenir soi-même n'explique rien (H != x).
    fn derive(&self, category: Sym, effect: &[Sym], open: &[Sym]) -> Vec<Tree> {
        let mut found = Vec::new();
        if open.contains(&category) {
            return found;
        }
        if let [word] = effect {
            for &(c, w, sense) in &self.senses {
                if c == category && w == *word {
                    add(&mut found, Tree::Sense(category, sense));
                }
            }
        }
        let deeper: Vec<Sym> = open.iter().copied().chain([category]).collect();
        for (head, body) in &self.rules {
            if *head == category {
                for parts in self.cover(body, effect, effect.len(), &deeper) {
                    add(&mut found, Tree::Rule(category, parts));
                }
            }
        }
        found
    }

    /// Toutes les façons de couvrir `effect` par la suite de catégories `body`.
    fn cover(&self, body: &[Sym], effect: &[Sym], whole: usize, open: &[Sym]) -> Vec<Vec<Tree>> {
        let Some((&first, rest)) = body.split_first() else {
            return if effect.is_empty() { vec![Vec::new()] } else { Vec::new() };
        };
        let mut found = Vec::new();
        for k in 1..=effect.len().saturating_sub(rest.len()) {
            let above: &[Sym] = if k == whole { open } else { &[] };
            let firsts = self.derive(first, &effect[..k], above);
            if firsts.is_empty() {
                continue;
            }
            for tail in self.cover(rest, &effect[k..], whole, open) {
                for one in &firsts {
                    found.push([std::slice::from_ref(one), &tail].concat());
                }
            }
        }
        found
    }

    fn say(&self, tree: &Tree, out: &mut Vec<Vec<u8>>) {
        match tree {
            Tree::Sense(category, sense) => {
                out.push(self.bytes(self.symbols[*category]));
                out.push(self.bytes(self.symbols[*sense]));
            }
            Tree::Rule(category, parts) => {
                out.push(self.bytes(self.symbols[*category]));
                parts.iter().for_each(|part| self.say(part, out));
            }
        }
    }

    /// Une cause en ordre préfixe, avec les seuls octets perçus.
    fn express(&self, tree: &Tree) -> Vec<u8> {
        let mut words = Vec::new();
        self.say(tree, &mut words);
        words.join(self.bytes(self.mark).as_slice())
    }
}

/// La requête : la perception entière de `perceived.eff`, rien d'autre.
pub fn ask(p: &Perception) -> Answer {
    let r = Reading::of(p);
    let asked: Vec<(&Vec<Sym>, Vec<Tree>)> =
        r.effects.iter().map(|e| (e, r.causes(e))).collect();
    let mut definitions = Vec::new();
    if !asked.is_empty() {
        let now = Lts::of_causes(&asked);
        for (name, percepts) in &r.shown {
            // La même observation, sur l'abduction de ce que le fichier montre sous ce nom.
            let then: Vec<(Vec<u8>, Vec<Vec<u8>>)> = percepts
                .iter()
                .map(|&(from, to)| {
                    let found = causes_in(p, (from..to).collect());
                    let residues: Vec<_> = found.iter().map(|c| p.express(&c.residue)).collect();
                    (r.bytes((from, to)), residues)
                })
                .collect();
            if bisimilar(&now, &Lts::of_causes(&then), 0.0) {
                for &(_, text) in r.texts.iter().filter(|(head, _)| head == name) {
                    add(&mut definitions, r.bytes(text));
                }
            }
        }
    }
    let causes: Vec<Vec<_>> = asked
        .iter()
        .map(|(_, found)| found.iter().map(|t| r.express(t)).collect())
        .collect();
    Answer { definitions, causes }
}