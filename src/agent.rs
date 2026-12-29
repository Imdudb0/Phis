//! Le protocole figé : deux zones, masque causal, comparateur, pointage, score.
//! La vie d'une loi : naissance, épreuve, conflit, chute, renaissance.
//!
//! Ici la recherche tient la place des poids. Ce qui est figé le resterait
//! identique avec un réseau ; ce qui est cherché deviendrait la procédure apprise.

use crate::moule::{self, Moule};
use crate::vue::Vue;

pub struct BitSet {
    mots: Vec<u64>,
}

impl BitSet {
    pub fn new(n: usize) -> Self {
        BitSet {
            mots: vec![0u64; n.div_ceil(64)],
        }
    }
    #[inline]
    pub fn set(&mut self, i: usize) {
        self.mots[i / 64] |= 1u64 << (i % 64);
    }
    #[inline]
    pub fn get(&self, i: usize) -> bool {
        (self.mots[i / 64] >> (i % 64)) & 1 == 1
    }
    pub fn compte(&self) -> usize {
        self.mots.iter().map(|m| m.count_ones() as usize).sum()
    }
    /// self ⊇ autre
    pub fn contient(&self, autre: &BitSet) -> bool {
        self.mots.iter().zip(&autre.mots).all(|(a, b)| (a & b) == *b)
    }
}

pub struct Loi {
    pub moule: Moule,
    pub naissance: usize,
    pub vivante: bool,
    pub justes: u64,
    pub fausses: u64,
    pub expliques: BitSet,
}

pub struct Agent {
    pub vue: Vue,
    pub lois: Vec<Loi>,
    /// zone trace : ce qui est expliqué, une seule fois par octet
    pub explique: BitSet,
    /// run[p] = longueur de la suite d'égalités à distance p finissant ici.
    /// Ce n'est pas un a priori de répétition : c'est l'égalité et la position.
    runs: Vec<usize>,
    pub justes: u64,
    pub fausses: u64,
    pub silences: u64,
    pub naissances: u64,
    pub renaissances: u64,
}

pub struct Rapport {
    pub pointes: Vec<usize>,
    pub expliques: usize,
    pub recouvrement: usize,
    pub ni: usize,
    pub lois: usize,
    pub vivantes: usize,
    pub justes: u64,
    pub fausses: u64,
    pub silences: u64,
    pub naissances: u64,
    pub renaissances: u64,
    pub perceptions: Vec<usize>,
}

impl Rapport {
    pub fn c(&self, e: &[u8]) -> Vec<u8> {
        self.pointes.iter().map(|&i| e[i]).collect()
    }

    pub fn detail(&self, e: &[u8]) -> String {
        let c = self.c(e);
        let affichable: String = c
            .iter()
            .map(|&b| {
                if (0x20..0x7f).contains(&b) {
                    b as char
                } else {
                    '.'
                }
            })
            .collect();
        format!(
            "perceptions : {:?}\n\
             lois : {} (vivantes {})   naissances {}   renaissances {}\n\
             annonces : {} justes, {} fausses, {} silences (conflit)\n\
             octets : {} = {} expliqués + {} pointés - {} recouvrement + {} ni l'un ni l'autre\n\
             C ({} octets) : {}",
            self.perceptions,
            self.lois,
            self.vivantes,
            self.naissances,
            self.renaissances,
            self.justes,
            self.fausses,
            self.silences,
            e.len(),
            self.expliques,
            self.pointes.len(),
            self.recouvrement,
            self.ni,
            c.len(),
            affichable
        )
    }
}

impl Agent {
    pub fn new(e: &[u8]) -> Self {
        let n = e.len();
        Agent {
            vue: Vue::new(e),
            lois: Vec::new(),
            explique: BitSet::new(n),
            runs: vec![0; n],
            justes: 0,
            fausses: 0,
            silences: 0,
            naissances: 0,
            renaissances: 0,
        }
    }

    fn maj_runs(&mut self) {
        let t = self.vue.percues() - 1;
        for p in 1..=t {
            if self.vue.egal(t, t - p) {
                self.runs[p] += 1;
            } else {
                self.runs[p] = 0;
            }
        }
    }

    /// Un pas de flux. `actif = false` : écriture passive, on accumule sans abduire.
    pub fn pas(&mut self, actif: bool) {
        let t = self.vue.percues();
        if t == self.vue.taille() {
            return;
        }

        // 1. les annonces, AVANT de voir l'octet. Le masque causal est dans Vue.
        let mut annonces: Vec<(usize, usize)> = Vec::new();
        if actif {
            for (i, l) in self.lois.iter().enumerate() {
                if l.vivante {
                    annonces.push((i, l.moule.annonce()));
                }
            }
        }
        // conflit : deux lois qui annoncent des octets différents se taisent.
        let accord = !annonces.is_empty()
            && annonces
                .iter()
                .all(|&(_, c)| self.vue.egal(c, annonces[0].1));

        // 2. l'octet arrive.
        self.vue.percevoir();
        self.maj_runs();

        // 3. le comparateur, figé : +1 juste, -1 fausse, chute au premier contre-exemple.
        if accord {
            for &(i, c) in &annonces {
                let juste = self.vue.egal(c, t);
                if juste {
                    self.lois[i].justes += 1;
                    self.lois[i].expliques.set(t);
                    self.explique.set(t);
                    self.justes += 1;
                } else {
                    self.lois[i].fausses += 1;
                    self.lois[i].vivante = false;
                    self.fausses += 1;
                }
            }
        } else if !annonces.is_empty() {
            self.silences += 1;
        }

        // 4. le Moule continue de tourner, qu'il ait parlé ou non.
        for l in self.lois.iter_mut() {
            if l.vivante {
                l.moule.avancer();
            }
        }

        // 5. naissances : dès que ça se répète.
        if actif {
            self.naitre(t + 1);
        }
    }

    fn naitre(&mut self, t: usize) {
        let periodes: Vec<usize> = (1..=t / 2).filter(|&p| self.runs[p] >= p).collect();
        for p in periodes {
            let debut = t - 2 * p;
            let Some(m) = moule::abduire(&self.vue, debut, p) else {
                continue;
            };
            let cle = m.cle(&self.vue);
            let deja = self.lois.iter().position(|l| l.moule.cle(&self.vue) == cle);

            if let Some(k) = deja {
                // même conjecture : pas de concurrence. Morte, elle renaît.
                if !self.lois[k].vivante {
                    self.lois[k].vivante = true;
                    self.lois[k].moule = m;
                    self.lois[k].naissance = t;
                    self.renaissances += 1;
                }
                for i in (t - p)..t {
                    self.lois[k].expliques.set(i);
                    self.explique.set(i);
                }
                continue;
            }

            // elle explique la répétition qui l'a fait naître.
            let mut ex = BitSet::new(self.vue.taille());
            for i in (t - p)..t {
                ex.set(i);
                self.explique.set(i);
            }
            // remplacement : un Moule n'en retire un autre que s'il explique
            // au moins tout ce que celui-ci expliquait. Ce qui est expliqué le reste.
            self.lois.retain(|l| !ex.contient(&l.expliques));
            self.lois.push(Loi {
                moule: m,
                naissance: t,
                vivante: true,
                justes: 0,
                fausses: 0,
                expliques: ex,
            });
            self.naissances += 1;
        }
    }

    pub fn terminer(&self, perceptions: Vec<usize>) -> Rapport {
        let n = self.vue.taille();
        let mut pointes = Vec::new();
        let mut vu = vec![false; n];
        for l in &self.lois {
            if l.expliques.compte() == 0 {
                continue; // rien expliqué : pas de cause à émettre
            }
            if let Some(tour) = l.moule.tour(&self.vue) {
                for i in tour {
                    if !vu[i] {
                        vu[i] = true;
                        pointes.push(i);
                    }
                }
            }
        }
        let (mut ni, mut recouvrement) = (0, 0);
        for i in 0..n {
            match (self.explique.get(i), vu[i]) {
                (false, false) => ni += 1,
                (true, true) => recouvrement += 1,
                _ => {}
            }
        }
        Rapport {
            pointes,
            expliques: self.explique.compte(),
            recouvrement,
            ni,
            lois: self.lois.len(),
            vivantes: self.lois.iter().filter(|l| l.vivante).count(),
            justes: self.justes,
            fausses: self.fausses,
            silences: self.silences,
            naissances: self.naissances,
            renaissances: self.renaissances,
            perceptions,
        }
    }
}

/// Le flux : perceptions de plus en plus courtes, la première est une écriture
/// passive. Il a lieu pendant `ask`, avec une seule sortie à la fin.
pub fn flux(e: &[u8]) -> Rapport {
    let n = e.len();
    let mut a = Agent::new(e);
    let mut tailles = Vec::new();
    let mut t = 0;
    while t < n {
        t += (n - t).div_ceil(3);
        tailles.push(t);
    }
    if let Some(&premier) = tailles.first() {
        while a.vue.percues() < premier {
            a.pas(false);
        }
        for &palier in &tailles[1..] {
            while a.vue.percues() < palier {
                a.pas(true);
            }
        }
    }
    a.terminer(tailles)
}