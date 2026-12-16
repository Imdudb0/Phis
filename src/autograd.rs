use crate::math::sigmoid_f32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamRef(pub usize);

#[derive(Clone)]
pub struct TensorData {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl TensorData {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }
}

pub struct ParamStore {
    pub tensors: Vec<TensorData>,
}

impl ParamStore {
    pub fn new() -> Self {
        Self { tensors: Vec::new() }
    }

    pub fn push(&mut self, rows: usize, cols: usize, data: Vec<f32>) -> ParamRef {
        let id = self.tensors.len();
        self.tensors.push(TensorData::from_vec(rows, cols, data));
        ParamRef(id)
    }

    pub fn zero_grads(&self) -> Vec<Vec<f32>> {
        self.tensors.iter().map(|t| vec![0.0; t.data.len()]).collect()
    }
}

pub struct Adam {
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub step: usize,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl Adam {
    pub fn new(shapes: &[(usize, usize)]) -> Self {
        Self {
            m: shapes.iter().map(|&(r, c)| vec![0.0; r * c]).collect(),
            v: shapes.iter().map(|&(r, c)| vec![0.0; r * c]).collect(),
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    pub fn step_params(&mut self, params: &mut [TensorData], grads: &[Vec<f32>], lr: f32, clip_norm: f32) {
        self.step += 1;
        let mut norm_sq = 0.0f32;
        for g in grads {
            for &v in g {
                if v.is_finite() {
                    norm_sq += v * v;
                }
            }
        }
        let norm = norm_sq.sqrt();
        let scale = if norm > clip_norm && norm > 0.0 { clip_norm / norm } else { 1.0 };
        let b1_corr = 1.0 - self.beta1.powi(self.step as i32);
        let b2_corr = 1.0 - self.beta2.powi(self.step as i32);

        for (idx, p) in params.iter_mut().enumerate() {
            let g = &grads[idx];
            let m = &mut self.m[idx];
            let v = &mut self.v[idx];
            for i in 0..p.data.len() {
                let gi = if g[i].is_finite() { g[i] * scale } else { 0.0 };
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * gi;
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * gi * gi;
                let mh = m[i] / b1_corr;
                let vh = v[i] / b2_corr;
                p.data[i] -= lr * mh / (vh.sqrt() + self.eps);
            }
        }
    }

    pub fn step_single(&mut self, data: &mut [f32], grad: &[f32], lr: f32, clip_norm: f32) {
        self.step += 1;
        let mut norm_sq = 0.0f32;
        for &v in grad {
            if v.is_finite() {
                norm_sq += v * v;
            }
        }
        let norm = norm_sq.sqrt();
        let scale = if norm > clip_norm && norm > 0.0 { clip_norm / norm } else { 1.0 };
        let b1_corr = 1.0 - self.beta1.powi(self.step as i32);
        let b2_corr = 1.0 - self.beta2.powi(self.step as i32);
        let m = &mut self.m[0];
        let v = &mut self.v[0];
        for i in 0..data.len() {
            let gi = if grad[i].is_finite() { grad[i] * scale } else { 0.0 };
            m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * gi;
            v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * gi * gi;
            let mh = m[i] / b1_corr;
            let vh = v[i] / b2_corr;
            data[i] -= lr * mh / (vh.sqrt() + self.eps);
        }
    }
}

#[derive(Clone)]
pub enum Op {
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Scale(usize, f32),
    MatMul(usize, usize),
    MatMulNT(usize, usize),
    MatMulTN(usize, usize),
    Transpose(usize),
    Tanh(usize),
    Sigmoid(usize),
    Gelu(usize),
    SoftmaxRows(usize),
    LayerNormRows { x: usize, inv_std: Vec<f32> },
    L2NormRows { x: usize, inv_norm: Vec<f32> },
    ConcatCols(Vec<usize>),
    ConcatRows(Vec<usize>),
    SliceRows { x: usize, start: usize, len: usize },
    SliceCols { x: usize, start: usize, len: usize },
    SumRows(usize),
    MeanRows(usize),
    SumAll(usize),
    DiagOffsets { x: usize, offsets: Vec<isize> },
    ShiftPairwise { x: usize, shift: isize },
    Mse(usize, Vec<f32>),
    BceProb { x: usize, target: Vec<f32> },
}

pub struct Tape {
    pub vals: Vec<TensorData>,
    pub grads: Vec<Vec<f32>>,
    pub ops: Vec<Op>,
    pub param_links: Vec<(usize, ParamRef)>,
}

impl Tape {
    pub fn new() -> Self {
        Self {
            vals: Vec::with_capacity(256),
            grads: Vec::with_capacity(256),
            ops: Vec::with_capacity(256),
            param_links: Vec::with_capacity(64),
        }
    }

    fn push_node(&mut self, val: TensorData, op: Op) -> Var {
        let id = self.vals.len();
        self.grads.push(vec![0.0; val.data.len()]);
        self.vals.push(val);
        self.ops.push(op);
        Var(id)
    }

    pub fn input(&mut self, rows: usize, cols: usize, data: Vec<f32>) -> Var {
        self.push_node(TensorData::from_vec(rows, cols, data), Op::Leaf)
    }

    pub fn param(&mut self, store: &ParamStore, pref: ParamRef) -> Var {
        let t = &store.tensors[pref.0];
        let v = self.push_node(t.clone(), Op::Leaf);
        self.param_links.push((v.0, pref));
        v
    }

    #[inline]
    pub fn shape(&self, v: Var) -> (usize, usize) {
        let t = &self.vals[v.0];
        (t.rows, t.cols)
    }

    #[inline]
    pub fn data(&self, v: Var) -> &[f32] {
        &self.vals[v.0].data
    }

    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let (ar, ac) = self.shape(a);
        let (br, bc) = self.shape(b);
        let rr = ar.max(br);
        let rc = ac.max(bc);
        let mut out = vec![0.0; rr * rc];
        let da = &self.vals[a.0].data;
        let db = &self.vals[b.0].data;
        for r in 0..rr {
            let ra = if ar == 1 { 0 } else { r };
            let rb = if br == 1 { 0 } else { r };
            for c in 0..rc {
                let ca = if ac == 1 { 0 } else { c };
                let cb = if bc == 1 { 0 } else { c };
                out[r * rc + c] = da[ra * ac + ca] + db[rb * bc + cb];
            }
        }
        self.push_node(TensorData::from_vec(rr, rc, out), Op::Add(a.0, b.0))
    }

    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        let (ar, ac) = self.shape(a);
        let (br, bc) = self.shape(b);
        let rr = ar.max(br);
        let rc = ac.max(bc);
        let mut out = vec![0.0; rr * rc];
        let da = &self.vals[a.0].data;
        let db = &self.vals[b.0].data;
        for r in 0..rr {
            let ra = if ar == 1 { 0 } else { r };
            let rb = if br == 1 { 0 } else { r };
            for c in 0..rc {
                let ca = if ac == 1 { 0 } else { c };
                let cb = if bc == 1 { 0 } else { c };
                out[r * rc + c] = da[ra * ac + ca] - db[rb * bc + cb];
            }
        }
        self.push_node(TensorData::from_vec(rr, rc, out), Op::Sub(a.0, b.0))
    }

    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let (ar, ac) = self.shape(a);
        let (br, bc) = self.shape(b);
        let rr = ar.max(br);
        let rc = ac.max(bc);
        let mut out = vec![0.0; rr * rc];
        let da = &self.vals[a.0].data;
        let db = &self.vals[b.0].data;
        for r in 0..rr {
            let ra = if ar == 1 { 0 } else { r };
            let rb = if br == 1 { 0 } else { r };
            for c in 0..rc {
                let ca = if ac == 1 { 0 } else { c };
                let cb = if bc == 1 { 0 } else { c };
                out[r * rc + c] = da[ra * ac + ca] * db[rb * bc + cb];
            }
        }
        self.push_node(TensorData::from_vec(rr, rc, out), Op::Mul(a.0, b.0))
    }

    pub fn scale(&mut self, a: Var, s: f32) -> Var {
        let (r, c) = self.shape(a);
        let out: Vec<f32> = self.vals[a.0].data.iter().map(|&x| x * s).collect();
        self.push_node(TensorData::from_vec(r, c, out), Op::Scale(a.0, s))
    }

    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        let (m, k) = self.shape(a);
        let (bk, n) = self.shape(b);
        assert_eq!(k, bk, "matmul dim mismatch");
        let da = &self.vals[a.0].data;
        let db = &self.vals[b.0].data;
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for p in 0..k {
                let av = da[i * k + p];
                if av != 0.0 {
                    for j in 0..n {
                        out[i * n + j] += av * db[p * n + j];
                    }
                }
            }
        }
        self.push_node(TensorData::from_vec(m, n, out), Op::MatMul(a.0, b.0))
    }

    pub fn matmul_nt(&mut self, a: Var, b: Var) -> Var {
        let (m, k) = self.shape(a);
        let (n, bk) = self.shape(b);
        assert_eq!(k, bk, "matmul_nt dim mismatch");
        let da = &self.vals[a.0].data;
        let db = &self.vals[b.0].data;
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += da[i * k + p] * db[j * k + p];
                }
                out[i * n + j] = sum;
            }
        }
        self.push_node(TensorData::from_vec(m, n, out), Op::MatMulNT(a.0, b.0))
    }

    pub fn matmul_tn(&mut self, a: Var, b: Var) -> Var {
        let (k, m) = self.shape(a);
        let (bk, n) = self.shape(b);
        assert_eq!(k, bk, "matmul_tn dim mismatch");
        let da = &self.vals[a.0].data;
        let db = &self.vals[b.0].data;
        let mut out = vec![0.0; m * n];
        for p in 0..k {
            for i in 0..m {
                let av = da[p * m + i];
                if av != 0.0 {
                    for j in 0..n {
                        out[i * n + j] += av * db[p * n + j];
                    }
                }
            }
        }
        self.push_node(TensorData::from_vec(m, n, out), Op::MatMulTN(a.0, b.0))
    }

    pub fn transpose(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let da = &self.vals[a.0].data;
        let mut out = vec![0.0; r * c];
        for i in 0..r {
            for j in 0..c {
                out[j * r + i] = da[i * c + j];
            }
        }
        self.push_node(TensorData::from_vec(c, r, out), Op::Transpose(a.0))
    }

    pub fn tanh(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out: Vec<f32> = self.vals[a.0].data.iter().map(|&x| x.tanh()).collect();
        self.push_node(TensorData::from_vec(r, c, out), Op::Tanh(a.0))
    }

    pub fn sigmoid(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out: Vec<f32> = self.vals[a.0].data.iter().map(|&x| sigmoid_f32(x)).collect();
        self.push_node(TensorData::from_vec(r, c, out), Op::Sigmoid(a.0))
    }

    pub fn gelu(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out: Vec<f32> = self.vals[a.0]
            .data
            .iter()
            .map(|&x| x * sigmoid_f32(1.702 * x))
            .collect();
        self.push_node(TensorData::from_vec(r, c, out), Op::Gelu(a.0))
    }

    pub fn softmax_rows(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let da = &self.vals[a.0].data;
        let mut out = vec![0.0; r * c];
        for i in 0..r {
            let row = &da[i * c..(i + 1) * c];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for j in 0..c {
                let e = (row[j] - max_v).exp();
                out[i * c + j] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for j in 0..c {
                out[i * c + j] *= inv;
            }
        }
        self.push_node(TensorData::from_vec(r, c, out), Op::SoftmaxRows(a.0))
    }

    pub fn layernorm_rows(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let da = &self.vals[a.0].data;
        let mut out = vec![0.0; r * c];
        let mut inv_std = vec![0.0; r];
        let cf = c as f32;
        for i in 0..r {
            let row = &da[i * c..(i + 1) * c];
            let mean = row.iter().sum::<f32>() / cf;
            let var = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / cf;
            let istd = 1.0 / (var + 1e-5).sqrt();
            inv_std[i] = istd;
            for j in 0..c {
                out[i * c + j] = (row[j] - mean) * istd;
            }
        }
        self.push_node(
            TensorData::from_vec(r, c, out),
            Op::LayerNormRows { x: a.0, inv_std },
        )
    }

    pub fn l2_norm_rows(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let da = &self.vals[a.0].data;
        let mut out = vec![0.0; r * c];
        let mut inv_norm = vec![0.0; r];
        for i in 0..r {
            let row = &da[i * c..(i + 1) * c];
            let nsq: f32 = row.iter().map(|&x| x * x).sum();
            let inorm = 1.0 / (nsq + 1e-6).sqrt();
            inv_norm[i] = inorm;
            for j in 0..c {
                out[i * c + j] = row[j] * inorm;
            }
        }
        self.push_node(
            TensorData::from_vec(r, c, out),
            Op::L2NormRows { x: a.0, inv_norm },
        )
    }

    pub fn concat_cols(&mut self, vars: &[Var]) -> Var {
        let rows = self.shape(vars[0]).0;
        let total_cols: usize = vars.iter().map(|&v| self.shape(v).1).sum();
        let mut out = vec![0.0; rows * total_cols];
        for r in 0..rows {
            let mut col_off = 0;
            for &v in vars {
                let c = self.shape(v).1;
                let src = &self.vals[v.0].data[r * c..(r + 1) * c];
                out[r * total_cols + col_off..r * total_cols + col_off + c].copy_from_slice(src);
                col_off += c;
            }
        }
        let ids: Vec<usize> = vars.iter().map(|v| v.0).collect();
        self.push_node(TensorData::from_vec(rows, total_cols, out), Op::ConcatCols(ids))
    }

    pub fn concat_rows(&mut self, vars: &[Var]) -> Var {
        let cols = self.shape(vars[0]).1;
        let total_rows: usize = vars.iter().map(|&v| self.shape(v).0).sum();
        let mut out = Vec::with_capacity(total_rows * cols);
        for &v in vars {
            assert_eq!(self.shape(v).1, cols);
            out.extend_from_slice(&self.vals[v.0].data);
        }
        let ids: Vec<usize> = vars.iter().map(|v| v.0).collect();
        self.push_node(TensorData::from_vec(total_rows, cols, out), Op::ConcatRows(ids))
    }

    pub fn slice_rows(&mut self, a: Var, start: usize, len: usize) -> Var {
        let (r, c) = self.shape(a);
        assert!(start + len <= r);
        let out = self.vals[a.0].data[start * c..(start + len) * c].to_vec();
        self.push_node(
            TensorData::from_vec(len, c, out),
            Op::SliceRows { x: a.0, start, len },
        )
    }

    pub fn slice_cols(&mut self, a: Var, start: usize, len: usize) -> Var {
        let (r, c) = self.shape(a);
        assert!(start + len <= c);
        let da = &self.vals[a.0].data;
        let mut out = vec![0.0; r * len];
        for i in 0..r {
            out[i * len..(i + 1) * len].copy_from_slice(&da[i * c + start..i * c + start + len]);
        }
        self.push_node(
            TensorData::from_vec(r, len, out),
            Op::SliceCols { x: a.0, start, len },
        )
    }

    pub fn sum_rows(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let da = &self.vals[a.0].data;
        let mut out = vec![0.0; c];
        for i in 0..r {
            for j in 0..c {
                out[j] += da[i * c + j];
            }
        }
        self.push_node(TensorData::from_vec(1, c, out), Op::SumRows(a.0))
    }

    pub fn mean_rows(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let da = &self.vals[a.0].data;
        let mut out = vec![0.0; c];
        let inv = 1.0 / (r.max(1) as f32);
        for i in 0..r {
            for j in 0..c {
                out[j] += da[i * c + j] * inv;
            }
        }
        self.push_node(TensorData::from_vec(1, c, out), Op::MeanRows(a.0))
    }

    pub fn sum_all(&mut self, a: Var) -> Var {
        let s: f32 = self.vals[a.0].data.iter().sum();
        self.push_node(TensorData::from_vec(1, 1, vec![s]), Op::SumAll(a.0))
    }

    pub fn diag_offsets(&mut self, eq: Var, offsets: &[isize]) -> Var {
        let (n, m) = self.shape(eq);
        assert_eq!(n, m);
        let k = offsets.len();
        let d = &self.vals[eq.0].data;
        let mut out = vec![0.0; n * k];
        for i in 0..n {
            for (oi, &off) in offsets.iter().enumerate() {
                let j = (i as isize) + off;
                if j >= 0 && (j as usize) < n {
                    out[i * k + oi] = d[i * n + (j as usize)];
                }
            }
        }
        self.push_node(
            TensorData::from_vec(n, k, out),
            Op::DiagOffsets { x: eq.0, offsets: offsets.to_vec() },
        )
    }

    pub fn shift_pairwise(&mut self, eq: Var, shift: isize) -> Var {
        let (n, m) = self.shape(eq);
        assert_eq!(n, m);
        let d = &self.vals[eq.0].data;
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            let si = (i as isize) + shift;
            if si >= 0 && (si as usize) < n {
                let sui = si as usize;
                for j in 0..n {
                    let sj = (j as isize) + shift;
                    if sj >= 0 && (sj as usize) < n {
                        out[i * n + j] = d[sui * n + (sj as usize)];
                    }
                }
            }
        }
        self.push_node(
            TensorData::from_vec(n, n, out),
            Op::ShiftPairwise { x: eq.0, shift },
        )
    }

    pub fn mse(&mut self, pred: Var, target: Vec<f32>) -> Var {
        let dp = &self.vals[pred.0].data;
        assert_eq!(dp.len(), target.len());
        let n = dp.len().max(1) as f32;
        let loss: f32 = dp
            .iter()
            .zip(target.iter())
            .map(|(&p, &t)| (p - t) * (p - t))
            .sum::<f32>()
            / n;
        self.push_node(TensorData::from_vec(1, 1, vec![loss]), Op::Mse(pred.0, target))
    }

    pub fn bce_prob(&mut self, pred: Var, target: Vec<f32>) -> Var {
        let dp = &self.vals[pred.0].data;
        assert_eq!(dp.len(), target.len());
        let n = dp.len().max(1) as f32;
        let eps = 1e-3f32;
        let loss: f32 = dp
            .iter()
            .zip(target.iter())
            .map(|(&p, &t)| {
                let pc = p.clamp(eps, 1.0 - eps);
                -(t * pc.ln() + (1.0 - t) * (1.0 - pc).ln())
            })
            .sum::<f32>()
            / n;
        self.push_node(
            TensorData::from_vec(1, 1, vec![loss]),
            Op::BceProb { x: pred.0, target },
        )
    }

    pub fn backward(&mut self, loss: Var) {
        for g in &mut self.grads {
            g.fill(0.0);
        }
        self.grads[loss.0][0] = 1.0;

        let Tape { vals, grads, ops, .. } = self;

        for id in (0..=loss.0).rev() {
            let dy = &grads[id];
            if dy.iter().all(|&v| v == 0.0) {
                continue;
            }
            let dy = dy.clone();
            let (out_r, out_c) = (vals[id].rows, vals[id].cols);

            match &ops[id] {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    let (ar, ac) = (vals[*a].rows, vals[*a].cols);
                    let (br, bc) = (vals[*b].rows, vals[*b].cols);
                    accum_broadcast(&mut grads[*a], ar, ac, &dy, out_r, out_c, 1.0);
                    accum_broadcast(&mut grads[*b], br, bc, &dy, out_r, out_c, 1.0);
                }
                Op::Sub(a, b) => {
                    let (ar, ac) = (vals[*a].rows, vals[*a].cols);
                    let (br, bc) = (vals[*b].rows, vals[*b].cols);
                    accum_broadcast(&mut grads[*a], ar, ac, &dy, out_r, out_c, 1.0);
                    accum_broadcast(&mut grads[*b], br, bc, &dy, out_r, out_c, -1.0);
                }
                Op::Mul(a, b) => {
                    let (ar, ac) = (vals[*a].rows, vals[*a].cols);
                    let (br, bc) = (vals[*b].rows, vals[*b].cols);
                    let va = &vals[*a].data;
                    let vb = &vals[*b].data;
                    for r in 0..out_r {
                        let ra = if ar == 1 { 0 } else { r };
                        let rb = if br == 1 { 0 } else { r };
                        for c in 0..out_c {
                            let ca = if ac == 1 { 0 } else { c };
                            let cb = if bc == 1 { 0 } else { c };
                            let d = dy[r * out_c + c];
                            grads[*a][ra * ac + ca] += d * vb[rb * bc + cb];
                            grads[*b][rb * bc + cb] += d * va[ra * ac + ca];
                        }
                    }
                }
                Op::Scale(a, s) => {
                    let ga = &mut grads[*a];
                    for (g, &d) in ga.iter_mut().zip(dy.iter()) {
                        *g += d * (*s);
                    }
                }
                Op::MatMul(a, b) => {
                    let (m, k) = (vals[*a].rows, vals[*a].cols);
                    let n = vals[*b].cols;
                    let va = &vals[*a].data;
                    let vb = &vals[*b].data;
                    {
                        let ga = &mut grads[*a];
                        for i in 0..m {
                            for j in 0..n {
                                let d = dy[i * n + j];
                                if d != 0.0 {
                                    for p in 0..k {
                                        ga[i * k + p] += d * vb[p * n + j];
                                    }
                                }
                            }
                        }
                    }
                    {
                        let gb = &mut grads[*b];
                        for i in 0..m {
                            for p in 0..k {
                                let av = va[i * k + p];
                                if av != 0.0 {
                                    for j in 0..n {
                                        gb[p * n + j] += av * dy[i * n + j];
                                    }
                                }
                            }
                        }
                    }
                }
                Op::MatMulNT(a, b) => {
                    let (m, k) = (vals[*a].rows, vals[*a].cols);
                    let n = vals[*b].rows;
                    let va = &vals[*a].data;
                    let vb = &vals[*b].data;
                    {
                        let ga = &mut grads[*a];
                        for i in 0..m {
                            for j in 0..n {
                                let d = dy[i * n + j];
                                if d != 0.0 {
                                    for p in 0..k {
                                        ga[i * k + p] += d * vb[j * k + p];
                                    }
                                }
                            }
                        }
                    }
                    {
                        let gb = &mut grads[*b];
                        for i in 0..m {
                            for j in 0..n {
                                let d = dy[i * n + j];
                                if d != 0.0 {
                                    for p in 0..k {
                                        gb[j * k + p] += d * va[i * k + p];
                                    }
                                }
                            }
                        }
                    }
                }
                Op::MatMulTN(a, b) => {
                    let (k, m) = (vals[*a].rows, vals[*a].cols);
                    let n = vals[*b].cols;
                    let va = &vals[*a].data;
                    let vb = &vals[*b].data;
                    {
                        let ga = &mut grads[*a];
                        for p in 0..k {
                            for i in 0..m {
                                let mut s = 0.0;
                                for j in 0..n {
                                    s += vb[p * n + j] * dy[i * n + j];
                                }
                                ga[p * m + i] += s;
                            }
                        }
                    }
                    {
                        let gb = &mut grads[*b];
                        for p in 0..k {
                            for i in 0..m {
                                let av = va[p * m + i];
                                if av != 0.0 {
                                    for j in 0..n {
                                        gb[p * n + j] += av * dy[i * n + j];
                                    }
                                }
                            }
                        }
                    }
                }
                Op::Transpose(a) => {
                    let ga = &mut grads[*a];
                    for i in 0..out_r {
                        for j in 0..out_c {
                            ga[j * out_r + i] += dy[i * out_c + j];
                        }
                    }
                }
                Op::Tanh(a) => {
                    let y = &vals[id].data;
                    let ga = &mut grads[*a];
                    for i in 0..y.len() {
                        ga[i] += dy[i] * (1.0 - y[i] * y[i]);
                    }
                }
                Op::Sigmoid(a) => {
                    let y = &vals[id].data;
                    let ga = &mut grads[*a];
                    for i in 0..y.len() {
                        ga[i] += dy[i] * y[i] * (1.0 - y[i]);
                    }
                }
                Op::Gelu(a) => {
                    let x = &vals[*a].data;
                    let ga = &mut grads[*a];
                    for i in 0..x.len() {
                        let s = sigmoid_f32(1.702 * x[i]);
                        let deriv = s * (1.0 + 1.702 * x[i] * (1.0 - s));
                        ga[i] += dy[i] * deriv;
                    }
                }
                Op::SoftmaxRows(a) => {
                    let y = &vals[id].data;
                    let ga = &mut grads[*a];
                    for r in 0..out_r {
                        let mut dot = 0.0;
                        for c in 0..out_c {
                            dot += y[r * out_c + c] * dy[r * out_c + c];
                        }
                        for c in 0..out_c {
                            let idx = r * out_c + c;
                            ga[idx] += y[idx] * (dy[idx] - dot);
                        }
                    }
                }
                Op::LayerNormRows { x, inv_std } => {
                    let y = &vals[id].data;
                    let gx = &mut grads[*x];
                    let cf = out_c as f32;
                    for r in 0..out_r {
                        let mut sum_dy = 0.0;
                        let mut sum_dy_y = 0.0;
                        for c in 0..out_c {
                            let idx = r * out_c + c;
                            sum_dy += dy[idx];
                            sum_dy_y += dy[idx] * y[idx];
                        }
                        let istd = inv_std[r];
                        for c in 0..out_c {
                            let idx = r * out_c + c;
                            gx[idx] += istd * (dy[idx] - (sum_dy + y[idx] * sum_dy_y) / cf);
                        }
                    }
                }
                Op::L2NormRows { x, inv_norm } => {
                    let y = &vals[id].data;
                    let gx = &mut grads[*x];
                    for r in 0..out_r {
                        let mut dot = 0.0;
                        for c in 0..out_c {
                            let idx = r * out_c + c;
                            dot += dy[idx] * y[idx];
                        }
                        let inorm = inv_norm[r];
                        for c in 0..out_c {
                            let idx = r * out_c + c;
                            gx[idx] += inorm * (dy[idx] - y[idx] * dot);
                        }
                    }
                }
                Op::ConcatCols(ids) => {
                    for r in 0..out_r {
                        let mut col_off = 0;
                        for &vid in ids {
                            let c = vals[vid].cols;
                            let gv = &mut grads[vid];
                            for j in 0..c {
                                gv[r * c + j] += dy[r * out_c + col_off + j];
                            }
                            col_off += c;
                        }
                    }
                }
                Op::ConcatRows(ids) => {
                    let mut row_off = 0;
                    for &vid in ids {
                        let r = vals[vid].rows;
                        let len = r * out_c;
                        let gv = &mut grads[vid];
                        for k in 0..len {
                            gv[k] += dy[row_off + k];
                        }
                        row_off += len;
                    }
                }
                Op::SliceRows { x, start, len } => {
                    let c = vals[*x].cols;
                    let gx = &mut grads[*x];
                    for i in 0..(*len * c) {
                        gx[*start * c + i] += dy[i];
                    }
                }
                Op::SliceCols { x, start, len } => {
                    let c = vals[*x].cols;
                    let gx = &mut grads[*x];
                    for r in 0..out_r {
                        for j in 0..*len {
                            gx[r * c + *start + j] += dy[r * *len + j];
                        }
                    }
                }
                Op::SumRows(a) => {
                    let ar = vals[*a].rows;
                    let ga = &mut grads[*a];
                    for r in 0..ar {
                        for c in 0..out_c {
                            ga[r * out_c + c] += dy[c];
                        }
                    }
                }
                Op::MeanRows(a) => {
                    let ar = vals[*a].rows;
                    let inv = 1.0 / (ar.max(1) as f32);
                    let ga = &mut grads[*a];
                    for r in 0..ar {
                        for c in 0..out_c {
                            ga[r * out_c + c] += dy[c] * inv;
                        }
                    }
                }
                Op::SumAll(a) => {
                    let d = dy[0];
                    for g in &mut grads[*a] {
                        *g += d;
                    }
                }
                Op::DiagOffsets { x, offsets } => {
                    let n = vals[*x].rows;
                    let k = offsets.len();
                    let gx = &mut grads[*x];
                    for i in 0..n {
                        for (oi, &off) in offsets.iter().enumerate() {
                            let j = (i as isize) + off;
                            if j >= 0 && (j as usize) < n {
                                gx[i * n + (j as usize)] += dy[i * k + oi];
                            }
                        }
                    }
                }
                Op::ShiftPairwise { x, shift } => {
                    let n = vals[*x].rows;
                    let gx = &mut grads[*x];
                    for i in 0..n {
                        let si = (i as isize) + *shift;
                        if si >= 0 && (si as usize) < n {
                            let sui = si as usize;
                            for j in 0..n {
                                let sj = (j as isize) + *shift;
                                if sj >= 0 && (sj as usize) < n {
                                    gx[sui * n + (sj as usize)] += dy[i * n + j];
                                }
                            }
                        }
                    }
                }
                Op::Mse(x, target) => {
                    let vx = &vals[*x].data;
                    let n = vx.len().max(1) as f32;
                    let s = 2.0 * dy[0] / n;
                    let gx = &mut grads[*x];
                    for i in 0..vx.len() {
                        gx[i] += s * (vx[i] - target[i]);
                    }
                }
                Op::BceProb { x, target } => {
                    let vx = &vals[*x].data;
                    let n = vx.len().max(1) as f32;
                    let eps = 1e-3f32;
                    let s = dy[0] / n;
                    let gx = &mut grads[*x];
                    for i in 0..vx.len() {
                        let pc = vx[i].clamp(eps, 1.0 - eps);
                        gx[i] += s * ((1.0 - target[i]) / (1.0 - pc) - target[i] / pc);
                    }
                }
            }
        }
    }

    pub fn accumulate_param_grads(&self, out_grads: &mut [Vec<f32>]) {
        for &(var_id, pref) in &self.param_links {
            let g_src = &self.grads[var_id];
            let g_dst = &mut out_grads[pref.0];
            for (d, &s) in g_dst.iter_mut().zip(g_src.iter()) {
                *d += s;
            }
        }
    }
}

fn accum_broadcast(
    dst: &mut [f32],
    dr: usize,
    dc: usize,
    src: &[f32],
    sr: usize,
    sc: usize,
    scale: f32,
) {
    if dr == sr && dc == sc {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s * scale;
        }
        return;
    }
    for r in 0..sr {
        let rr = if dr == 1 { 0 } else { r };
        for c in 0..sc {
            let cc = if dc == 1 { 0 } else { c };
            dst[rr * dc + cc] += src[r * sc + c] * scale;
        }
    }
}