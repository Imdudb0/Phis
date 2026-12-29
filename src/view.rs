//! La perception.
//!
//! L'agent ne voit jamais la valeur d'un octet. Il voit :
//!   - quelles positions portent le même octet   (égalité) ;
//!   - l'ordre des positions                     (suivante) ;
//!   - la frontière du perçu, qui est de l'inconnu, pas une fin.
//!
//! Le renommage par ordre d'apparition est causal (la classe de i ne dépend que
//! des octets 0..=i) et équivariant (permuter les valeurs ne change aucune classe).

pub struct Vue {
    classes: Vec<u32>,
    t: usize, // nombre de positions perçues : la frontière
}

impl Vue {
    pub fn new(e: &[u8]) -> Self {
        let mut table = [u32::MAX; 256];
        let mut nb = 0u32;
        let mut classes = Vec::with_capacity(e.len());
        for &o in e {
            let c = table[o as usize];
            if c == u32::MAX {
                table[o as usize] = nb;
                classes.push(nb);
                nb += 1;
            } else {
                classes.push(c);
            }
        }
        Vue { classes, t: 0 }
    }

    #[inline]
    pub fn taille(&self) -> usize {
        self.classes.len()
    }

    #[inline]
    pub fn percues(&self) -> usize {
        self.t
    }

    #[inline]
    pub fn percevoir(&mut self) {
        assert!(self.t < self.classes.len(), "plus rien à percevoir");
        self.t += 1;
    }

    /// Masque causal : lire une position non encore perçue est une erreur de protocole.
    #[inline]
    pub fn classe(&self, i: usize) -> u32 {
        assert!(
            i < self.t,
            "masque causal : position {i} non perçue (t = {})",
            self.t
        );
        self.classes[i]
    }

    #[inline]
    pub fn egal(&self, i: usize, j: usize) -> bool {
        self.classe(i) == self.classe(j)
    }

    /// La seule primitive de position. `None` = pas encore perçu : de l'inconnu,
    /// surtout pas une observation de fin.
    #[inline]
    pub fn suivante(&self, i: usize) -> Option<usize> {
        assert!(i < self.t);
        if i + 1 < self.t { Some(i + 1) } else { None }
    }
}