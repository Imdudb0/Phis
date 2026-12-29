//! ℛ : confondre les positions indiscernables, puis projeter.
//!
//! Naissance : E vient de montrer deux portions disjointes identiques. On ne
//! suppose pas la répétition ; on émet l'hypothèse « i et i+p n'en font qu'une »,
//! on la vérifie comme bisimulation sur (égalité, suivante) avec frontière
//! inconnue, puis on contracte ce qui reste indiscernable. La boucle qui en sort
//! est le quotient, pas un a priori.
//!
//! Le Moule ne contient aucun octet : des états, des suivantes, et une position
//! témoin par état (un pointage, jamais une valeur).

use crate::vue::Vue;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Etat {
    pub temoin: usize,
    pub suivante: usize,
}

#[derive(Clone, Debug)]
pub struct Moule {
    pub etats: Vec<Etat>,
    /// état de la dernière position couverte par ce Moule
    pub phase: usize,
}

fn racine(pere: &mut [usize], mut i: usize) -> usize {
    while pere[i] != i {
        pere[i] = pere[pere[i]];
        i = pere[i];
    }
    i
}

fn unir(pere: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (racine(pere, a), racine(pere, b));
    if ra != rb {
        let (petit, grand) = if ra < rb { (ra, rb) } else { (rb, ra) };
        pere[grand] = petit; // le plus petit reste représentant : témoins déterministes
    }
}

/// `debut` = début de la première portion, `p` = longueur d'une portion.
/// Les deux portions sont `[debut, debut+p)` et `[debut+p, debut+2p)`.
pub fn abduire(vue: &Vue, debut: usize, p: usize) -> Option<Moule> {
    if p == 0 {
        return None;
    }
    let n = 2 * p;
    let fin = debut + n;
    if fin > vue.percues() {
        return None;
    }

    // 1. la conjecture : ces deux positions n'en font qu'une.
    let mut pere: Vec<usize> = (0..n).collect();
    for i in 0..p {
        unir(&mut pere, i, i + p);
    }

    // 2. vérification : bisimulation. Même octet, et suivantes dans la même classe.
    //    Une position sans suivante perçue n'impose rien : c'est l'inconnu.
    let mut label: Vec<Option<u32>> = vec![None; n];
    let mut succ: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let r = racine(&mut pere, i);
        let c = vue.classe(debut + i);
        match label[r] {
            Some(x) if x != c => return None, // deux positions confondues distinguées par l'égalité
            _ => label[r] = Some(c),
        }
        if let Some(s) = vue.suivante(debut + i) {
            let rs = racine(&mut pere, s - debut);
            match succ[r] {
                Some(x) if x != rs => return None, // distinguées par la suivante
                _ => succ[r] = Some(rs),
            }
        }
    }

    // 3. classes compactes. C'est ici que la boucle apparaît : la dernière position
    //    n'a pas de suivante, mais sa classe contient sa jumelle, qui en a une.
    let mut idx = vec![usize::MAX; n];
    let mut temoin = Vec::new();
    let mut lab = Vec::new();
    let mut sui = Vec::new();
    for i in 0..n {
        let r = racine(&mut pere, i);
        if idx[r] == usize::MAX {
            idx[r] = temoin.len();
            temoin.push(debut + i);
            lab.push(label[r].unwrap());
            sui.push(succ[r]);
        }
    }
    let m = temoin.len();
    let mut suivante = Vec::with_capacity(m);
    for s in &sui {
        suivante.push(idx[(*s)?]); // None : ce Moule ne projette rien
    }

    // 4. contraction (Moore) : départ = classes d'égalité, puis raffinement par
    //    (bloc, bloc de la suivante) jusqu'à stabilité. Ne fait que fusionner.
    //    C'est elle qui réduit `abab`x2 à `ab`x4, sans terme de longueur.
    let mut bloc = vec![0usize; m];
    {
        let mut vus: Vec<u32> = Vec::new();
        for i in 0..m {
            bloc[i] = match vus.iter().position(|&x| x == lab[i]) {
                Some(k) => k,
                None => {
                    vus.push(lab[i]);
                    vus.len() - 1
                }
            };
        }
    }
    loop {
        let mut table: HashMap<(usize, usize), usize> = HashMap::new();
        let mut nouveau = vec![0usize; m];
        let mut nb = 0usize;
        for i in 0..m {
            let sig = (bloc[i], bloc[suivante[i]]);
            nouveau[i] = match table.get(&sig) {
                Some(&b) => b,
                None => {
                    let b = nb;
                    nb += 1;
                    table.insert(sig, b);
                    b
                }
            };
        }
        if nouveau == bloc {
            break;
        }
        bloc = nouveau;
    }

    // 5. l'automate, états triés par témoin le plus tôt : déterministe.
    let nb_blocs = *bloc.iter().max().unwrap() + 1;
    let mut tem = vec![usize::MAX; nb_blocs];
    for i in 0..m {
        tem[bloc[i]] = tem[bloc[i]].min(temoin[i]);
    }
    let mut ordre: Vec<usize> = (0..nb_blocs).collect();
    ordre.sort_by_key(|&b| tem[b]);
    let mut rang = vec![0usize; nb_blocs];
    for (k, &b) in ordre.iter().enumerate() {
        rang[b] = k;
    }
    let mut etats = Vec::with_capacity(nb_blocs);
    for &b in &ordre {
        let i = (0..m).find(|&i| bloc[i] == b).unwrap();
        etats.push(Etat {
            temoin: tem[b],
            suivante: rang[bloc[suivante[i]]],
        });
    }
    let dernier = idx[racine(&mut pere, n - 1)];
    Some(Moule {
        etats,
        phase: rang[bloc[dernier]],
    })
}

impl Moule {
    /// L'octet annoncé pour la prochaine position, désigné par un pointeur.
    pub fn annonce(&self) -> usize {
        self.etats[self.etats[self.phase].suivante].temoin
    }

    pub fn avancer(&mut self) {
        self.phase = self.etats[self.phase].suivante;
    }

    /// Clé canonique : le cycle lu depuis la phase, labels = classes d'égalité.
    /// Deux Moules de même clé sont la même conjecture (pas de concurrence).
    pub fn cle(&self, vue: &Vue) -> Vec<(u32, usize)> {
        let p = self.etats.len();
        (0..p)
            .map(|k| {
                let i = (self.phase + k) % p;
                let e = &self.etats[i];
                (vue.classe(e.temoin), (e.suivante + p - i) % p)
            })
            .collect()
    }

    /// Un tour du Moule, pris à sa première apparition dans E : parmi les rotations
    /// du cycle, celle qui apparaît le plus tôt. Pointage seulement, aucune valeur.
    /// Appelé à l'émission, quand tout E est perçu : ce n'est pas une annonce.
    pub fn tour(&self, vue: &Vue) -> Option<Vec<usize>> {
        let p = self.etats.len();
        let n = vue.percues();
        if p == 0 || p > n {
            return None;
        }
        let mut mots: Vec<Vec<u32>> = Vec::new();
        for r in 0..p {
            let mot: Vec<u32> = (0..p)
                .map(|k| vue.classe(self.etats[(r + k) % p].temoin))
                .collect();
            if !mots.contains(&mot) {
                mots.push(mot);
            }
        }
        for s in 0..=(n - p) {
            let c = vue.classe(s);
            for mot in &mots {
                if mot[0] != c {
                    continue;
                }
                if (1..p).all(|k| vue.classe(s + k) == mot[k]) {
                    return Some((s..s + p).collect());
                }
            }
        }
        None
    }
}