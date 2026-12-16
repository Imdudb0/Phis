use crate::math::{canonicalize_bytes, equality_matrix};

/// Mémoire matricielle en ligne de dimensions littérales (cap_len × cap_width).
/// La capacité de longueur/largeur abduite d'un coup par l'agent en dépend directement.
#[derive(Clone)]
pub struct MatrixMemory {
    pub cap_len: usize,
    pub cap_width: usize,
    pub cells: Vec<f32>,
    pub active_len: usize,
    pub updates: usize,
}

#[derive(Clone)]
pub struct ReferentialOps {
    pub op_id: Vec<f32>,
    pub op_lag1: Vec<f32>,
    pub op_lag2: Vec<f32>,
    pub op_col: Vec<f32>,
    pub summary: Vec<f32>,
}

impl MatrixMemory {
    pub fn new(cap_len: usize, cap_width: usize) -> Self {
        Self {
            cap_len,
            cap_width,
            cells: vec![0.0; cap_len * cap_width],
            active_len: 0,
            updates: 0,
        }
    }

    pub fn reset(&mut self) {
        self.cells.fill(0.0);
        self.active_len = 0;
        self.updates = 0;
    }

    /// Mise à jour en ligne par écriture référentielle pondérée sur les lignes actives.
    pub fn write_online(&mut self, rows: usize, slots: &[f32], gates: &[f32], blend: f32) {
        let r_eff = rows.min(self.cap_len);
        let w = self.cap_width;
        for r in 0..r_eff {
            let g = (blend * gates[r]).clamp(0.0, 1.0);
            let keep = 1.0 - g;
            for c in 0..w {
                let idx = r * w + c;
                self.cells[idx] = keep * self.cells[idx] + g * slots[idx];
            }
        }
        let fade = 1.0 - 0.1 * blend;
        for r in r_eff..self.cap_len {
            for c in 0..w {
                self.cells[r * w + c] *= fade;
            }
        }
        self.active_len = r_eff.max(self.active_len);
        self.updates += 1;
    }

    /// Conserve la trace associative entre fenêtres successives lors d'une perception élargie.
    pub fn decay_for_stream(&mut self, retain: f32) {
        for v in &mut self.cells {
            *v *= retain;
        }
        self.active_len = 0;
    }

    /// Calcule les opérateurs associatifs équivariants (W × W) par projection sur M.
    pub fn referential_ops(&self, span_len: usize) -> ReferentialOps {
        let w = self.cap_width;
        let l = span_len.min(self.cap_len).max(1);
        let mut op_id = vec![0.0; w * w];
        let mut raw_lag1 = vec![0.0; w * w];
        let mut raw_lag2 = vec![0.0; w * w];
        let mut raw_col = vec![0.0; w * w];

        for c in 0..w {
            op_id[c * w + c] = 1.0;
            raw_lag1[c * w + c] = 1e-4;
            raw_lag2[c * w + c] = 1e-4;
            raw_col[c * w + c] = 1e-4;
        }

        for t in 0..l {
            let row_t = &self.cells[t * w..(t + 1) * w];
            for c1 in 0..w {
                let v1 = row_t[c1];
                if v1.abs() > 1e-6 {
                    for c2 in 0..w {
                        raw_col[c1 * w + c2] += v1 * row_t[c2];
                    }
                }
            }
            if t + 1 < l {
                let row_n = &self.cells[(t + 1) * w..(t + 2) * w];
                for c1 in 0..w {
                    let v1 = row_t[c1];
                    if v1.abs() > 1e-6 {
                        for c2 in 0..w {
                            raw_lag1[c1 * w + c2] += v1 * row_n[c2];
                        }
                    }
                }
            }
            if t + 2 < l {
                let row_n2 = &self.cells[(t + 2) * w..(t + 3) * w];
                for c1 in 0..w {
                    let v1 = row_t[c1];
                    if v1.abs() > 1e-6 {
                        for c2 in 0..w {
                            raw_lag2[c1 * w + c2] += v1 * row_n2[c2];
                        }
                    }
                }
            }
        }

        let op_lag1 = row_stochastic(&raw_lag1, w);
        let op_lag2 = row_stochastic(&raw_lag2, w);
        let op_col = row_stochastic(&raw_col, w);

        // 8 invariants stricts sous permutation des colonnes W
        let mut row_energy = 0.0f32;
        let mut col_sums = vec![0.0f32; w];
        for r in 0..l {
            for c in 0..w {
                let v = self.cells[r * w + c];
                row_energy += v * v;
                col_sums[c] += v.abs();
            }
        }
        let tot_col: f32 = col_sums.iter().sum::<f32>().max(1e-6);
        let mut col_entropy = 0.0f32;
        for &cs in &col_sums {
            let p = cs / tot_col;
            if p > 1e-6 {
                col_entropy -= p * p.ln();
            }
        }
        let max_ent = (w as f32).ln().max(1.0);

        let tr1: f32 = (0..w).map(|c| op_lag1[c * w + c]).sum::<f32>() / (w as f32);
        let tr2: f32 = (0..w).map(|c| op_lag2[c * w + c]).sum::<f32>() / (w as f32);
        let f1: f32 = (op_lag1.iter().map(|&v| v * v).sum::<f32>() / (w as f32)).sqrt();
        let f2: f32 = (op_lag2.iter().map(|&v| v * v).sum::<f32>() / (w as f32)).sqrt();
        let fc: f32 = (op_col.iter().map(|&v| v * v).sum::<f32>() / (w as f32)).sqrt();

        let summary = vec![
            (l as f32) / (self.cap_len as f32),
            row_energy / ((l * w) as f32),
            col_entropy / max_ent,
            tr1,
            tr2,
            f1,
            f2,
            fc,
        ];

        ReferentialOps { op_id, op_lag1, op_lag2, op_col, summary }
    }
}

fn row_stochastic(mat: &[f32], w: usize) -> Vec<f32> {
    let mut out = vec![0.0; w * w];
    for r in 0..w {
        let mut sum = 0.0;
        for c in 0..w {
            let v = mat[r * w + c].max(0.0);
            out[r * w + c] = v;
            sum += v;
        }
        if sum > 0.0 {
            for c in 0..w {
                out[r * w + c] /= sum;
            }
        } else {
            out[r * w + r] = 1.0;
        }
    }
    out
}

/// Fenêtre de perception auto-spécifiée en octets, sans contenu (invariante par permutation).
#[derive(Clone)]
pub struct PerceptionWindow {
    pub len: usize,
    pub distinct_classes: usize,
    pub width_overflow: bool,
    pub canon_ids: Vec<usize>,
    pub slots: Vec<f32>,
    pub eq_matrix: Vec<f32>,
}

impl PerceptionWindow {
    pub fn from_bytes(bytes: &[u8], cap_width: usize) -> Self {
        let len = bytes.len();
        let (canon_ids, distinct_classes) = canonicalize_bytes(bytes);
        let width_overflow = distinct_classes > cap_width;
        let eq_matrix = equality_matrix(&canon_ids);
        let mut slots = vec![0.0f32; len * cap_width];
        for (i, &cid) in canon_ids.iter().enumerate() {
            if cid < cap_width {
                slots[i * cap_width + cid] = 1.0;
            } else {
                // Dépassement littéral de largeur de la mémoire matricielle : repliement atténué
                slots[i * cap_width + (cid % cap_width)] = 0.5;
            }
        }
        Self {
            len,
            distinct_classes,
            width_overflow,
            canon_ids,
            slots,
            eq_matrix,
        }
    }
}