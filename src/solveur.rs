//! Niveau 1 : aucun octet constant, les octets ne sont comparés que par égalité.

#[derive(Default)]
struct Ligne<'a> {
    forme: Vec<u8>, // la suite des séparateurs : le moule
    mots: Vec<&'a [u8]>,
}

#[derive(Clone, Copy)]
enum Test {
    Lignes(usize),    // au moins k lignes liées
    Distincts(usize), // au moins k valeurs différentes
    Contient(u8),     // une valeur liée contient cet octet
}

/// Éléments distincts, dans l'ordre d'apparition.
fn uniques<T: PartialEq>(it: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut v = Vec::new();
    for e in it {
        if !v.contains(&e) {
            v.push(e);
        }
    }
    v
}

/// R0.1 : mots de même longueur, avec le moins de séparateurs différents.
fn decouper(x: &[u8]) -> Option<(usize, Vec<u8>)> {
    let mut meilleur: Option<(usize, Vec<u8>)> = None;
    for long in 1..x.len() / 2 {
        let p = long + 1;
        if (x.len() + 1) % p != 0 {
            continue;
        }
        let seps = uniques(x.iter().skip(long).step_by(p).copied());
        let valide = x.iter().enumerate().all(|(i, b)| i % p == long || !seps.contains(b))
            && seps.iter().all(|s| x.iter().filter(|&b| b == s).count() >= 2);
        if valide && meilleur.as_ref().is_none_or(|(_, s)| seps.len() < s.len()) {
            meilleur = Some((long, seps));
        }
    }
    meilleur
}

fn lignes_de(x: &[u8], long: usize, fin: u8) -> Vec<Ligne<'_>> {
    let mut lignes = Vec::new();
    let mut courante = Ligne::default();
    for i in (0..x.len()).step_by(long + 1) {
        courante.mots.push(&x[i..i + long]);
        match x.get(i + long) {
            Some(&s) if s != fin => courante.forme.push(s),
            _ => lignes.push(std::mem::take(&mut courante)),
        }
    }
    lignes
}

fn moules_de<'l>(lignes: &'l [Ligne<'_>]) -> Vec<&'l [u8]> {
    uniques(lignes.iter().map(|l| l.forme.as_slice()))
}

/// Les valeurs liées à `w` ; sans relation, `w` lui-même.
fn lies<'a>(
    lignes: &[Ligne<'a>],
    rel: Option<(&[u8], usize, usize)>,
    w: &'a [u8],
) -> Vec<&'a [u8]> {
    let Some((forme, i, j)) = rel else {
        return vec![w];
    };
    lignes
        .iter()
        .filter(|l| l.forme == forme && l.mots[i] == w)
        .map(|l| l.mots[j])
        .collect()
}

fn vrai(t: Test, v: &[&[u8]]) -> bool {
    match t {
        Test::Lignes(k) => v.len() >= k,
        Test::Distincts(k) => uniques(v.iter().copied()).len() >= k,
        Test::Contient(b) => v.iter().any(|m| m.contains(&b)),
    }
}

/// R0.4 : une hypothèse survit si « vrai » et « faux » donnent deux réponses différentes.
fn predire<'a>(vus: &[(bool, &'a [u8])], q: bool) -> Option<&'a [u8]> {
    let mut classe: [Option<&'a [u8]>; 2] = [None; 2];
    for &(v, y) in vus {
        if *classe[usize::from(v)].get_or_insert(y) != y {
            return None;
        }
    }
    match classe {
        [Some(a), Some(b)] if a != b => Some(if q { b } else { a }),
        _ => None,
    }
}

fn juger<'a>(
    lignes: &[Ligne<'a>],
    moules: &[&[u8]],
    g: &[u8],
    exemples: &[(&'a [u8], &'a [u8])],
    q: &'a [u8],
) -> Option<&'a [u8]> {
    let mut relations = vec![None];
    for &f in moules.iter().filter(|&&f| f != g) {
        for i in 0..=f.len() {
            for j in 0..=f.len() {
                if i != j {
                    relations.push(Some((f, i, j)));
                }
            }
        }
    }
    let octets = uniques(lignes.iter().flat_map(|l| l.mots.concat()));
    let mut tests: Vec<(Test, usize)> =
        octets.into_iter().map(|b| (Test::Contient(b), 8)).collect();
    for k in 1..=lignes.len() {
        tests.push((Test::Lignes(k), k));
        tests.push((Test::Distincts(k), k + 1));
    }

    let mut plancher = usize::MAX;
    let mut reponses = Vec::new();
    for &rel in &relations {
        for &(test, cout) in &tests {
            let juge = |w| vrai(test, &lies(lignes, rel, w));
            let vus: Vec<_> = exemples.iter().map(|&(w, y)| (juge(w), y)).collect();
            let Some(r) = predire(&vus, juge(q)) else {
                continue;
            };
            let cout = cout + usize::from(rel.is_some());
            if cout < plancher {
                plancher = cout;
                reponses.clear();
            }
            if cout == plancher {
                reponses.push(r);
            }
        }
    }
    // R0.5 : répondre seulement si les hypothèses les moins chères s'accordent.
    let premiere = *reponses.first()?;
    reponses.iter().all(|&r| r == premiere).then_some(premiere)
}

fn completer(x: &[u8]) -> Option<&[u8]> {
    let (long, seps) = decouper(x)?;
    // R0.2 : la fin de ligne est le séparateur qui donne les moules les plus courts.
    let fin = seps.iter().copied().min_by_key(|&f| {
        moules_de(&lignes_de(x, long, f)).iter().map(|m| m.len()).sum::<usize>()
    })?;
    let lignes = lignes_de(x, long, fin);
    let moules = moules_de(&lignes);
    // R0.3 : une ligne qui est le début d'un moule est une question.
    for q in &lignes {
        let n = q.mots.len();
        for &g in &moules {
            if g.len() != n || !g.starts_with(&q.forme) {
                continue;
            }
            let groupe: Vec<&Ligne> = lignes.iter().filter(|l| l.forme == g).collect();
            let fixe = |k: usize| groupe.iter().all(|l| l.mots[k] == groupe[0].mots[k]);
            let libres: Vec<usize> = (0..n).filter(|&k| !fixe(k)).collect();
            let ancree = (0..n).all(|k| !fixe(k) || q.mots[k] == groupe[0].mots[k]);
            match libres[..] {
                [cle] if n >= 2 && groupe.len() >= 2 && ancree => {
                    let exemples: Vec<_> =
                        groupe.iter().map(|l| (l.mots[cle], l.mots[n])).collect();
                    return juger(&lignes, &moules, g, &exemples, q.mots[cle]);
                }
                _ => {}
            }
        }
    }
    None
}

pub fn systeme(x: &[u8]) -> Vec<u8> {
    completer(x).map_or(Vec::new(), <[u8]>::to_vec)
}