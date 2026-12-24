use std::collections::HashSet;

mod solveur;
use solveur::systeme;

/// SplitMix64 : aléa reproductible sans dépendance.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

type Mot = String;
type Terme = Vec<Mot>;

struct Regle {
    gauche: Terme,
    droite: Mot,
}

#[derive(Clone, Copy)]
enum Genre {
    Seule,
    Doublon,
    Deux,
}

#[allow(dead_code)] // les trois derniers champs servent aux tests
struct Instance {
    x: Vec<u8>,
    attendu: Vec<u8>,
    regles: Vec<Regle>,
    requete: Terme,
    reponse: bool,
}

/// Mot inventé CVC, jamais réutilisé dans une même instance.
fn mot(rng: &mut Rng, pris: &mut HashSet<Mot>) -> Mot {
    const C: &[u8] = b"bdfgklmnprstvz";
    const V: &[u8] = b"aeiou";
    loop {
        let m: Mot = [C, V, C]
            .iter()
            .map(|s| char::from(s[rng.below(s.len())]))
            .collect();
        if pris.insert(m.clone()) {
            return m;
        }
    }
}

fn lectures(rng: &mut Rng, pris: &mut HashSet<Mot>, w: &str, genre: Genre) -> Vec<Regle> {
    let regle = |droite: Mot| Regle { gauche: vec![w.to_string()], droite };
    let a = mot(rng, pris);
    match genre {
        Genre::Seule => vec![regle(a)],
        Genre::Doublon => vec![regle(a.clone()), regle(a)],
        Genre::Deux => vec![regle(a), regle(mot(rng, pris))],
    }
}

fn ligne(r: &Regle) -> String {
    format!("{}>{}", r.gauche.join(" "), r.droite)
}

fn lignes<'a>(regles: &'a [Regle], m: &str) -> Vec<&'a Regle> {
    regles.iter().filter(|r| r.gauche[0] == m).collect()
}

/// Une rivale survit si elle (ou sa négation) colle à tous les exemples.
fn survit(ex: &[(Mot, bool)], h: impl Fn(&str) -> bool) -> bool {
    ex.iter().all(|(m, y)| h(m.as_str()) == *y) || ex.iter().all(|(m, y)| h(m.as_str()) != *y)
}

fn sans_rivale(ex: &[(Mot, bool)], regles: &[Regle]) -> bool {
    !survit(ex, |m| lignes(regles, m).len() >= 2)
        && (b'a'..=b'z').all(|b| {
            !survit(ex, |m| m.as_bytes().contains(&b))
                && !survit(ex, |m| {
                    lignes(regles, m).iter().any(|r| r.droite.as_bytes().contains(&b))
                })
        })
}

fn essai(rng: &mut Rng, niveau: u8) -> Option<Instance> {
    let mut pris = HashSet::new();
    let marque = mot(rng, &mut pris);
    let oui = mot(rng, &mut pris);
    let non = mot(rng, &mut pris);

    // Exemples étiquetés : deux « oui », deux « non » dont un doublon.
    let mut genres = [Genre::Deux, Genre::Deux, Genre::Seule, Genre::Doublon];
    rng.shuffle(&mut genres);
    let mut regles = Vec::new();
    let mut exemples = Vec::new();
    for g in genres {
        let w = mot(rng, &mut pris);
        regles.extend(lectures(rng, &mut pris, &w, g));
        exemples.push((w, matches!(g, Genre::Deux)));
    }
    if !sans_rivale(&exemples, &regles) {
        return None;
    }

    let mut texte: Vec<String> = regles.iter().map(ligne).collect();
    rng.shuffle(&mut exemples);
    for (w, y) in &exemples {
        let rep = if *y { &oui } else { &non };
        texte.push(format!("{marque} {w} {rep}"));
    }

    let reponse = rng.coin();
    let (requete, ajout) = if niveau == 1 {
        let w = mot(rng, &mut pris);
        let genre = if reponse {
            Genre::Deux
        } else if rng.coin() {
            Genre::Seule
        } else {
            Genre::Doublon
        };
        let r = lectures(rng, &mut pris, &w, genre);
        (vec![w], r)
    } else {
        // Transfert : les lectures de « a b c » doivent être construites.
        let [a, b, c, ab, bc, fin, autre]: [Mot; 7] =
            std::array::from_fn(|_| mot(rng, &mut pris));
        let regle = |g: &Mot, d: &Mot, droite: &Mot| Regle {
            gauche: vec![g.clone(), d.clone()],
            droite: droite.clone(),
        };
        
        // « b c » ouvre un second chemin ; « b a » ne s'applique jamais.
let (g, d) = if reponse { (&b, &c) } else { (&b, &a) };
let mut r = if rng.coin() {
    vec![
        regle(&a, &b, &ab),
        regle(g, d, &bc),
        regle(&ab, &c, &fin),
        regle(&a, &bc, &autre),
    ]
} else {
    vec![regle(&a, &b, &ab), regle(g, d, &bc)] // &bc au lieu de &ab
};
        
        /*let mut r = if rng.coin() {
            // Deux chemins de deux pas : les fins diffèrent ou coïncident.
            let fin2 = if reponse { &autre } else { &fin };
            vec![
                regle(&a, &b, &ab),
                regle(&b, &c, &bc),
                regle(&ab, &c, &fin),
                regle(&a, &bc, fin2),
            ]
        } else if reponse {
            // Piège : même membre droit, formes normales différentes.
            vec![regle(&a, &b, &ab), regle(&b, &c, &ab)]
        } else {
            // Piège : membres droits différents, même forme normale.
            vec![regle(&a, &b, &a), regle(&b, &c, &c)]
        };*/
        rng.shuffle(&mut r);
        (vec![a, b, c], r)
    };

    texte.extend(ajout.iter().map(ligne));
    texte.push(format!("{marque} {}", requete.join(" ")));
    regles.extend(ajout);
    let attendu = if reponse { oui } else { non };
    Some(Instance {
        x: texte.join("\n").into_bytes(),
        attendu: attendu.into_bytes(),
        regles,
        requete,
        reponse,
    })
}

fn instance(graine: u64, niveau: u8) -> Instance {
    let mut rng = Rng(graine);
    loop {
        if let Some(i) = essai(&mut rng, niveau) {
            return i;
        }
    }
}

/// Permutation aléatoire des 256 octets.
fn sigma(graine: u64) -> [u8; 256] {
    let mut t: [u8; 256] = std::array::from_fn(|i| i as u8);
    Rng(graine).shuffle(&mut t);
    t
}

fn appliquer(s: &[u8; 256], x: &[u8]) -> Vec<u8> {
    x.iter().map(|&b| s[usize::from(b)]).collect()
}

fn sous_chaine(y: &[u8], x: &[u8]) -> bool {
    y.is_empty() || x.windows(y.len()).any(|w| w == y)
}

fn evaluer(n: u64) {
    for niveau in [1, 2] {
        let (mut justes, mut stables, mut hors) = (0, 0, 0);
        for graine in 0..n {
            let i = instance(graine, niveau);
            let s = sigma(graine ^ 0x5EED);
            let xs = appliquer(&s, &i.x);
            let (y, ys) = (systeme(&i.x), systeme(&xs));
            let juste = y == i.attendu;
            justes += u32::from(juste);
            stables += u32::from(juste && ys == appliquer(&s, &i.attendu));
            hors += u32::from(!sous_chaine(&y, &i.x) || !sous_chaine(&ys, &xs));
        }
        println!("niveau {niveau} : {justes}/{n} justes, {stables}/{n} aussi sous σ, {hors} hors contrainte");
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let nombre = |i: usize, defaut: u64| {
        a.get(i).and_then(|s| s.parse::<u64>().ok()).unwrap_or(defaut)
    };
    if a.first().is_some_and(|s| s == "eval") {
        evaluer(nombre(1, 200));
    } else {
        let i = instance(nombre(0, 1), if nombre(1, 1) == 2 { 2 } else { 1 });
        println!("{}", String::from_utf8_lossy(&i.x));
        eprintln!("attendu : {}", String::from_utf8_lossy(&i.attendu));
    }
}

fn partagent(u: &str, v: &str) -> bool {
    u.bytes().any(|c| v.bytes().any(|d| c == d))
}

fn constante(mut it: impl Iterator<Item = bool>) -> bool {
    let premier = it.next();
    it.all(|v| Some(v) == premier)
}

/// Deux mots neufs, avec la même lecture ou non.
fn paire(rng: &mut Rng, pris: &mut HashSet<Mot>, memes: bool) -> (Terme, Vec<Regle>) {
    let [a, b, d, autre]: [Mot; 4] = std::array::from_fn(|_| mot(rng, pris));
    let e = if memes { d.clone() } else { autre };
    let regles = vec![
        Regle { gauche: vec![a.clone()], droite: d },
        Regle { gauche: vec![b.clone()], droite: e },
    ];
    (vec![a, b], regles)
}

/// Niveau 3 : deux mots sont synonymes s'ils ont la même lecture.
fn synonymie(rng: &mut Rng) -> Option<Instance> {
    let mut pris = HashSet::new();
    let marque = mot(rng, &mut pris);
    let oui = mot(rng, &mut pris);
    let non = mot(rng, &mut pris);

    let mut etiquettes = [true, true, false, false];
    rng.shuffle(&mut etiquettes);
    let exemples = etiquettes.map(|y| (paire(rng, &mut pris, y), y));

    // Rivales : « les mots (ou les lectures) partagent une lettre ».
    if constante(exemples.iter().map(|((t, _), y)| partagent(&t[0], &t[1]) == *y))
        || constante(exemples.iter().map(|((_, r), y)| partagent(&r[0].droite, &r[1].droite) == *y))
    {
        return None;
    }

    let reponse = rng.coin();
    let (requete, ajout) = paire(rng, &mut pris, reponse);
    let mut texte: Vec<String> = Vec::new();
    let mut regles: Vec<Regle> = Vec::new();
    let mut questions = Vec::new();
    for ((t, r), y) in exemples {
        texte.extend(r.iter().map(ligne));
        regles.extend(r);
        let rep = if y { &oui } else { &non };
        questions.push(format!("{marque} {} {rep}", t.join(" ")));
    }
    texte.append(&mut questions);
    texte.extend(ajout.iter().map(ligne));
    texte.push(format!("{marque} {}", requete.join(" ")));
    regles.extend(ajout);
    let attendu = if reponse { oui } else { non };
    Some(Instance {
        x: texte.join("\n").into_bytes(),
        attendu: attendu.into_bytes(),
        regles,
        requete,
        reponse,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Oracle : toutes les formes normales distinctes d'un terme.
    fn formes_normales(t: &[Mot], regles: &[Regle]) -> BTreeSet<Terme> {
        let mut sorties = BTreeSet::new();
        let mut reductible = false;
        for r in regles {
            let n = r.gauche.len();
            for i in 0..(t.len() + 1).saturating_sub(n) {
                if t[i..i + n] == r.gauche[..] {
                    reductible = true;
                    let mut u = t.to_vec();
                    u.splice(i..i + n, [r.droite.clone()]);
                    sorties.extend(formes_normales(&u, regles));
                }
            }
        }
        if !reductible {
            sorties.insert(t.to_vec());
        }
        sorties
    }

    #[test]
    fn etiquettes_correctes() {
        for graine in 0..1000 {
            for niveau in [1, 2] {
                let i = instance(graine, niveau);
                let n = formes_normales(&i.requete, &i.regles).len();
                assert_eq!(n >= 2, i.reponse, "graine {graine}, niveau {niveau}");
            }
        }
    }

    #[test]
    fn reponses_equilibrees() {
        for niveau in [1, 2] {
            let oui = (0..1000).filter(|&g| instance(g, niveau).reponse).count();
            assert!((430..570).contains(&oui));
        }
    }
}