//! Mémoire de travail : position et égalité, rien d'autre.
//! La matrice E[i][j] = (x_i == x_j) est virtuelle, on suit ses diagonales.

pub struct Memory<'a> {
    x: &'a [u8],
    /// runs[d] : durée de la bisimulation entre t et t-d à partir de l'instant t.
    runs: Vec<usize>,
}

impl<'a> Memory<'a> {
    pub fn new(x: &'a [u8]) -> Self {
        Self { x, runs: vec![0; x.len()] }
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn eq(&self, i: usize, j: usize) -> bool {
        self.x[i] == self.x[j]
    }

    /// Avance à l'instant t (à appeler pour t = 0, 1, 2... dans l'ordre).
    pub fn step(&mut self, t: usize) {
        for d in 1..=t {
            if self.runs[d] > 0 {
                self.runs[d] -= 1;
            }
            if self.runs[d] == 0 {
                let mut k = t;
                while k < self.x.len() && self.eq(k, k - d) {
                    k += 1;
                }
                self.runs[d] = k - t;
            }
        }
    }

    pub fn run(&self, d: usize) -> usize {
        self.runs[d]
    }
}