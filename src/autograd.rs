#![forbid(unsafe_code)]

use crate::tensor::{Tensor, sigmoid, silu};

/// Index into the dynamic computation tape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeId(pub usize);

/// Learnable parameter tensor with accumulated gradients and AdamW moments.
#[derive(Clone, Debug)]
pub struct Param {
    pub value: Tensor,
    pub grad: Tensor,
    pub m: Tensor,
    pub v: Tensor,
}

impl Param {
    pub fn new(value: Tensor) -> Self {
        let rows = value.rows;
        let cols = value.cols;
        Self {
            value,
            grad: Tensor::zeros(rows, cols),
            m: Tensor::zeros(rows, cols),
            v: Tensor::zeros(rows, cols),
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad.data.fill(0.0);
    }
}

/// AdamW optimizer operating directly over a slice of mutable parameters.
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step_count: u64,
}

impl AdamW {
    pub fn new(lr: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            step_count: 0,
        }
    }

    pub fn step(&mut self, params: &mut [&mut Param], max_grad_norm: f32) {
        self.step_count += 1;
        let mut total_sq = 0.0f32;
        for p in params.iter() {
            total_sq += p.grad.data.iter().map(|g| g * g).sum::<f32>();
        }
        let norm = total_sq.sqrt();
        let clip_scale = if norm > max_grad_norm && norm > 0.0 {
            max_grad_norm / norm
        } else {
            1.0
        };

        let b1_corr = 1.0 - self.beta1.powi(self.step_count as i32);
        let b2_corr = 1.0 - self.beta2.powi(self.step_count as i32);

        for p in params.iter_mut() {
            let n = p.value.data.len();
            for i in 0..n {
                let g = p.grad.data[i] * clip_scale;
                p.m.data[i] = self.beta1 * p.m.data[i] + (1.0 - self.beta1) * g;
                p.v.data[i] = self.beta2 * p.v.data[i] + (1.0 - self.beta2) * g * g;
                let m_hat = p.m.data[i] / b1_corr;
                let v_hat = p.v.data[i] / b2_corr;
                let decayed = p.value.data[i] * (1.0 - self.lr * self.weight_decay);
                p.value.data[i] = decayed - self.lr * m_hat / (v_hat.sqrt() + self.eps);
            }
        }
    }
}

enum Op {
    Leaf,
    ParamLeaf(usize),
    Add(NodeId, NodeId),
    AddRowBias(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Scale(NodeId, f32),
    MatMul(NodeId, NodeId),
    MatMulT(NodeId, NodeId),
    Transpose(NodeId),
    SiLU(NodeId),
    Tanh(NodeId),
    Sigmoid(NodeId),
    RowSoftmax(NodeId),
    RmsNorm {
        x: NodeId,
        gamma: NodeId,
        rms: Vec<f32>,
    },
    ConcatCols(NodeId, NodeId),
    SliceCols {
        x: NodeId,
        c_start: usize,
        c_end: usize,
    },
    SliceRows {
        x: NodeId,
        r_start: usize,
        r_end: usize,
    },
    OuterProduct(NodeId, NodeId),
    MseLoss {
        pred: NodeId,
        target: Tensor,
    },
    BceWithLogitsLoss {
        logits: NodeId,
        target: Tensor,
    },
    WeightedBceWithLogitsLoss {
        logits: NodeId,
        target: Tensor,
        weights: Vec<f32>,
        weight_sum: f32,
    },
    OffDiagDiceLoss {
        logits: NodeId,
        target: Tensor,
        inter: f32,
        union: f32,
    },
    L1Loss {
        pred: NodeId,
        target: Tensor,
    },
    MeanSqNorm(NodeId),
}

struct Node {
    val: Tensor,
    grad: Tensor,
    op: Op,
    requires_grad: bool,
}

/// Reverse-mode automatic differentiation tape.
pub struct Tape {
    nodes: Vec<Node>,
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}

impl Tape {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(512),
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    pub fn tensor(&self, id: NodeId) -> &Tensor {
        &self.nodes[id.0].val
    }

    pub fn push_const(&mut self, val: Tensor) -> NodeId {
        let grad = Tensor::zeros(val.rows, val.cols);
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            val,
            grad,
            op: Op::Leaf,
            requires_grad: false,
        });
        id
    }

    pub fn push_var(&mut self, val: Tensor) -> NodeId {
        let grad = Tensor::zeros(val.rows, val.cols);
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            val,
            grad,
            op: Op::Leaf,
            requires_grad: true,
        });
        id
    }

    pub fn push_param(&mut self, param_idx: usize, p: &Param) -> NodeId {
        let grad = Tensor::zeros(p.value.rows, p.value.cols);
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            val: p.value.clone(),
            grad,
            op: Op::ParamLeaf(param_idx),
            requires_grad: true,
        });
        id
    }

    fn push_op(&mut self, val: Tensor, op: Op, requires_grad: bool) -> NodeId {
        let grad = Tensor::zeros(val.rows, val.cols);
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            val,
            grad,
            op,
            requires_grad,
        });
        id
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ta = &self.nodes[a.0].val;
        let tb = &self.nodes[b.0].val;
        assert_eq!((ta.rows, ta.cols), (tb.rows, tb.cols));
        let mut out = ta.clone();
        out.add_inplace(tb);
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_op(out, Op::Add(a, b), req)
    }

    /// Adds a (1 x C) bias row vector to every row of an (R x C) tensor.
    pub fn add_row_bias(&mut self, x: NodeId, bias: NodeId) -> NodeId {
        let tx = &self.nodes[x.0].val;
        let tb = &self.nodes[bias.0].val;
        assert_eq!(tb.rows, 1);
        assert_eq!(tx.cols, tb.cols);
        let mut out = tx.clone();
        for r in 0..tx.rows {
            let row = out.row_mut(r);
            for c in 0..tx.cols {
                row[c] += tb.data[c];
            }
        }
        let req = self.nodes[x.0].requires_grad || self.nodes[bias.0].requires_grad;
        self.push_op(out, Op::AddRowBias(x, bias), req)
    }

    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ta = &self.nodes[a.0].val;
        let tb = &self.nodes[b.0].val;
        assert_eq!((ta.rows, ta.cols), (tb.rows, tb.cols));
        let data = ta
            .data
            .iter()
            .zip(&tb.data)
            .map(|(x, y)| x - y)
            .collect();
        let out = Tensor::from_vec(ta.rows, ta.cols, data);
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_op(out, Op::Sub(a, b), req)
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ta = &self.nodes[a.0].val;
        let tb = &self.nodes[b.0].val;
        assert_eq!((ta.rows, ta.cols), (tb.rows, tb.cols));
        let data = ta
            .data
            .iter()
            .zip(&tb.data)
            .map(|(x, y)| x * y)
            .collect();
        let out = Tensor::from_vec(ta.rows, ta.cols, data);
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_op(out, Op::Mul(a, b), req)
    }

    pub fn scale(&mut self, a: NodeId, factor: f32) -> NodeId {
        let out = self.nodes[a.0].val.scale(factor);
        let req = self.nodes[a.0].requires_grad;
        self.push_op(out, Op::Scale(a, factor), req)
    }

    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let out = self.nodes[a.0].val.matmul(&self.nodes[b.0].val);
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_op(out, Op::MatMul(a, b), req)
    }

    /// Computes A * B^T
    pub fn matmul_t(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let out = self.nodes[a.0].val.matmul_t(&self.nodes[b.0].val);
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_op(out, Op::MatMulT(a, b), req)
    }

    pub fn transpose(&mut self, a: NodeId) -> NodeId {
        let out = self.nodes[a.0].val.transpose();
        let req = self.nodes[a.0].requires_grad;
        self.push_op(out, Op::Transpose(a), req)
    }

    pub fn silu(&mut self, a: NodeId) -> NodeId {
        let ta = &self.nodes[a.0].val;
        let data = ta.data.iter().map(|&v| silu(v)).collect();
        let out = Tensor::from_vec(ta.rows, ta.cols, data);
        let req = self.nodes[a.0].requires_grad;
        self.push_op(out, Op::SiLU(a), req)
    }

    pub fn tanh(&mut self, a: NodeId) -> NodeId {
        let ta = &self.nodes[a.0].val;
        let data = ta.data.iter().map(|&v| v.tanh()).collect();
        let out = Tensor::from_vec(ta.rows, ta.cols, data);
        let req = self.nodes[a.0].requires_grad;
        self.push_op(out, Op::Tanh(a), req)
    }

    pub fn sigmoid(&mut self, a: NodeId) -> NodeId {
        let ta = &self.nodes[a.0].val;
        let data = ta.data.iter().map(|&v| sigmoid(v)).collect();
        let out = Tensor::from_vec(ta.rows, ta.cols, data);
        let req = self.nodes[a.0].requires_grad;
        self.push_op(out, Op::Sigmoid(a), req)
    }

    pub fn row_softmax(&mut self, a: NodeId) -> NodeId {
        let ta = &self.nodes[a.0].val;
        let mut out = Tensor::zeros(ta.rows, ta.cols);
        for r in 0..ta.rows {
            let src = ta.row(r);
            let dst = out.row_mut(r);
            let max_v = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for c in 0..ta.cols {
                let e = (src[c] - max_v).exp();
                dst[c] = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-8);
            for c in 0..ta.cols {
                dst[c] *= inv;
            }
        }
        let req = self.nodes[a.0].requires_grad;
        self.push_op(out, Op::RowSoftmax(a), req)
    }

    pub fn rms_norm(&mut self, x: NodeId, gamma: NodeId, eps: f32) -> NodeId {
        let tx = &self.nodes[x.0].val;
        let tg = &self.nodes[gamma.0].val;
        assert_eq!(tg.rows, 1);
        assert_eq!(tx.cols, tg.cols);
        let mut out = Tensor::zeros(tx.rows, tx.cols);
        let mut rms_vec = Vec::with_capacity(tx.rows);
        let inv_d = 1.0 / (tx.cols as f32);
        for r in 0..tx.rows {
            let src = tx.row(r);
            let dst = out.row_mut(r);
            let sq_mean = src.iter().map(|v| v * v).sum::<f32>() * inv_d;
            let rms = (sq_mean + eps).sqrt();
            rms_vec.push(rms);
            for c in 0..tx.cols {
                dst[c] = (src[c] / rms) * tg.data[c];
            }
        }
        let req = self.nodes[x.0].requires_grad || self.nodes[gamma.0].requires_grad;
        self.push_op(
            out,
            Op::RmsNorm {
                x,
                gamma,
                rms: rms_vec,
            },
            req,
        )
    }

    pub fn concat_cols(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ta = &self.nodes[a.0].val;
        let tb = &self.nodes[b.0].val;
        assert_eq!(ta.rows, tb.rows);
        let cols = ta.cols + tb.cols;
        let mut out = Tensor::zeros(ta.rows, cols);
        for r in 0..ta.rows {
            let dst = out.row_mut(r);
            dst[..ta.cols].copy_from_slice(ta.row(r));
            dst[ta.cols..].copy_from_slice(tb.row(r));
        }
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_op(out, Op::ConcatCols(a, b), req)
    }

    pub fn slice_cols(&mut self, x: NodeId, c_start: usize, c_end: usize) -> NodeId {
        let tx = &self.nodes[x.0].val;
        assert!(c_start <= c_end && c_end <= tx.cols);
        let width = c_end - c_start;
        let mut out = Tensor::zeros(tx.rows, width);
        for r in 0..tx.rows {
            out.row_mut(r)
                .copy_from_slice(&tx.row(r)[c_start..c_end]);
        }
        let req = self.nodes[x.0].requires_grad;
        self.push_op(out, Op::SliceCols { x, c_start, c_end }, req)
    }

    pub fn slice_rows(&mut self, x: NodeId, r_start: usize, r_end: usize) -> NodeId {
        let tx = &self.nodes[x.0].val;
        assert!(r_start <= r_end && r_end <= tx.rows);
        let height = r_end - r_start;
        let mut out = Tensor::zeros(height, tx.cols);
        for r in 0..height {
            out.row_mut(r).copy_from_slice(tx.row(r_start + r));
        }
        let req = self.nodes[x.0].requires_grad;
        self.push_op(out, Op::SliceRows { x, r_start, r_end }, req)
    }

    /// Outer product of two row vectors (1 x D1) and (1 x D2) -> (D1 x D2).
    pub fn outer_product(&mut self, u: NodeId, v: NodeId) -> NodeId {
        let tu = &self.nodes[u.0].val;
        let tv = &self.nodes[v.0].val;
        assert_eq!(tu.rows, 1);
        assert_eq!(tv.rows, 1);
        let out = tu.t_matmul(tv);
        let req = self.nodes[u.0].requires_grad || self.nodes[v.0].requires_grad;
        self.push_op(out, Op::OuterProduct(u, v), req)
    }

    pub fn mse_loss(&mut self, pred: NodeId, target: Tensor) -> NodeId {
        let tp = &self.nodes[pred.0].val;
        assert_eq!((tp.rows, tp.cols), (target.rows, target.cols));
        let n = tp.data.len() as f32;
        let loss = tp
            .data
            .iter()
            .zip(&target.data)
            .map(|(p, t)| (p - t) * (p - t))
            .sum::<f32>()
            / n;
        let req = self.nodes[pred.0].requires_grad;
        self.push_op(
            Tensor::from_vec(1, 1, vec![loss]),
            Op::MseLoss { pred, target },
            req,
        )
    }

    pub fn bce_with_logits_loss(&mut self, logits: NodeId, target: Tensor) -> NodeId {
        let tz = &self.nodes[logits.0].val;
        assert_eq!((tz.rows, tz.cols), (target.rows, target.cols));
        let n = tz.data.len() as f32;
        let loss = tz
            .data
            .iter()
            .zip(&target.data)
            .map(|(&z, &t)| z.max(0.0) - z * t + (1.0 + (-z.abs()).exp()).ln())
            .sum::<f32>()
            / n;
        let req = self.nodes[logits.0].requires_grad;
        self.push_op(
            Tensor::from_vec(1, 1, vec![loss]),
            Op::BceWithLogitsLoss { logits, target },
            req,
        )
    }

    /// Class-balanced Binary Cross-Entropy with logits over square relational matrices (L x L).
    /// Upweights positive off-diagonal equivalence links and downweights trivial diagonal entries.
    pub fn weighted_bce_with_logits_loss(
        &mut self,
        logits: NodeId,
        target: Tensor,
        pos_weight: f32,
        diag_weight: f32,
    ) -> NodeId {
        let tz = &self.nodes[logits.0].val;
        assert_eq!((tz.rows, tz.cols), (target.rows, target.cols));
        assert_eq!(tz.rows, tz.cols);
        let n = tz.rows;
        let mut weights = Vec::with_capacity(n * n);
        let mut weight_sum = 0.0f32;
        let mut loss_sum = 0.0f32;

        for i in 0..n {
            for j in 0..n {
                let idx = i * n + j;
                let z = tz.data[idx];
                let t = target.data[idx];
                let mut w = if i == j { diag_weight } else { 1.0 };
                if i != j && t > 0.5 {
                    w *= pos_weight;
                }
                let bce = z.max(0.0) - z * t + (1.0 + (-z.abs()).exp()).ln();
                loss_sum += w * bce;
                weight_sum += w;
                weights.push(w);
            }
        }

        let norm_sum = weight_sum.max(1e-8);
        let loss = loss_sum / norm_sum;
        let req = self.nodes[logits.0].requires_grad;
        self.push_op(
            Tensor::from_vec(1, 1, vec![loss]),
            Op::WeightedBceWithLogitsLoss {
                logits,
                target,
                weights,
                weight_sum: norm_sum,
            },
            req,
        )
    }

    /// Differentiable Soft-Dice loss directly optimizing off-diagonal relational F1 score.
    pub fn offdiag_dice_loss(&mut self, logits: NodeId, target: Tensor) -> NodeId {
        let tz = &self.nodes[logits.0].val;
        assert_eq!((tz.rows, tz.cols), (target.rows, target.cols));
        assert_eq!(tz.rows, tz.cols);
        let n = tz.rows;
        let eps = 1e-4f32;

        let mut dot_pt = 0.0f32;
        let mut sum_p = 0.0f32;
        let mut sum_t = 0.0f32;

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let idx = i * n + j;
                let p = sigmoid(tz.data[idx]);
                let t = target.data[idx];
                dot_pt += p * t;
                sum_p += p;
                sum_t += t;
            }
        }

        let inter = 2.0 * dot_pt + eps;
        let union = sum_p + sum_t + eps;
        let loss = 1.0 - (inter / union);
        let req = self.nodes[logits.0].requires_grad;

        self.push_op(
            Tensor::from_vec(1, 1, vec![loss]),
            Op::OffDiagDiceLoss {
                logits,
                target,
                inter,
                union,
            },
            req,
        )
    }

    pub fn l1_loss(&mut self, pred: NodeId, target: Tensor) -> NodeId {
        let tp = &self.nodes[pred.0].val;
        assert_eq!((tp.rows, tp.cols), (target.rows, target.cols));
        let n = tp.data.len() as f32;
        let loss = tp
            .data
            .iter()
            .zip(&target.data)
            .map(|(p, t)| (p - t).abs())
            .sum::<f32>()
            / n;
        let req = self.nodes[pred.0].requires_grad;
        self.push_op(
            Tensor::from_vec(1, 1, vec![loss]),
            Op::L1Loss { pred, target },
            req,
        )
    }

    pub fn mean_sq_norm(&mut self, x: NodeId) -> NodeId {
        let tx = &self.nodes[x.0].val;
        let n = tx.data.len() as f32;
        let loss = tx.data.iter().map(|v| v * v).sum::<f32>() / n;
        let req = self.nodes[x.0].requires_grad;
        self.push_op(Tensor::from_vec(1, 1, vec![loss]), Op::MeanSqNorm(x), req)
    }

    /// Executes reverse-mode backpropagation from a scalar loss node and accumulates into `params`.
    pub fn backward(&mut self, loss_id: NodeId, params: &mut [&mut Param]) {
        assert_eq!(self.nodes[loss_id.0].val.data.len(), 1);
        self.nodes[loss_id.0].grad.data[0] = 1.0;

        for idx in (0..=loss_id.0).rev() {
            if !self.nodes[idx].requires_grad {
                continue;
            }
            let grad_out = self.nodes[idx].grad.clone();
            if grad_out.data.iter().all(|&g| g == 0.0) {
                continue;
            }

            match &self.nodes[idx].op {
                Op::Leaf => {}
                Op::ParamLeaf(p_idx) => {
                    params[*p_idx].grad.add_inplace(&grad_out);
                }
                Op::Add(a, b) => {
                    let (a, b) = (*a, *b);
                    if self.nodes[a.0].requires_grad {
                        self.nodes[a.0].grad.add_inplace(&grad_out);
                    }
                    if self.nodes[b.0].requires_grad {
                        self.nodes[b.0].grad.add_inplace(&grad_out);
                    }
                }
                Op::AddRowBias(x, bias) => {
                    let (x, bias) = (*x, *bias);
                    if self.nodes[x.0].requires_grad {
                        self.nodes[x.0].grad.add_inplace(&grad_out);
                    }
                    if self.nodes[bias.0].requires_grad {
                        let bg = &mut self.nodes[bias.0].grad.data;
                        for r in 0..grad_out.rows {
                            let row = grad_out.row(r);
                            for c in 0..grad_out.cols {
                                bg[c] += row[c];
                            }
                        }
                    }
                }
                Op::Sub(a, b) => {
                    let (a, b) = (*a, *b);
                    if self.nodes[a.0].requires_grad {
                        self.nodes[a.0].grad.add_inplace(&grad_out);
                    }
                    if self.nodes[b.0].requires_grad {
                        for (dst, &g) in self.nodes[b.0].grad.data.iter_mut().zip(&grad_out.data)
                        {
                            *dst -= g;
                        }
                    }
                }
                Op::Mul(a, b) => {
                    let (a, b) = (*a, *b);
                    if self.nodes[a.0].requires_grad {
                        let tb = self.nodes[b.0].val.data.clone();
                        for (dst, (&g, &bv)) in self.nodes[a.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(grad_out.data.iter().zip(&tb))
                        {
                            *dst += g * bv;
                        }
                    }
                    if self.nodes[b.0].requires_grad {
                        let ta = self.nodes[a.0].val.data.clone();
                        for (dst, (&g, &av)) in self.nodes[b.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(grad_out.data.iter().zip(&ta))
                        {
                            *dst += g * av;
                        }
                    }
                }
                Op::Scale(a, factor) => {
                    let (a, factor) = (*a, *factor);
                    if self.nodes[a.0].requires_grad {
                        for (dst, &g) in self.nodes[a.0].grad.data.iter_mut().zip(&grad_out.data)
                        {
                            *dst += g * factor;
                        }
                    }
                }
                Op::MatMul(a, b) => {
                    let (a, b) = (*a, *b);
                    if self.nodes[a.0].requires_grad {
                        let da = grad_out.matmul_t(&self.nodes[b.0].val);
                        self.nodes[a.0].grad.add_inplace(&da);
                    }
                    if self.nodes[b.0].requires_grad {
                        let db = self.nodes[a.0].val.t_matmul(&grad_out);
                        self.nodes[b.0].grad.add_inplace(&db);
                    }
                }
                Op::MatMulT(a, b) => {
                    let (a, b) = (*a, *b);
                    if self.nodes[a.0].requires_grad {
                        let da = grad_out.matmul(&self.nodes[b.0].val);
                        self.nodes[a.0].grad.add_inplace(&da);
                    }
                    if self.nodes[b.0].requires_grad {
                        let db = grad_out.t_matmul(&self.nodes[a.0].val);
                        self.nodes[b.0].grad.add_inplace(&db);
                    }
                }
                Op::Transpose(a) => {
                    let a = *a;
                    if self.nodes[a.0].requires_grad {
                        let dt = grad_out.transpose();
                        self.nodes[a.0].grad.add_inplace(&dt);
                    }
                }
                Op::SiLU(a) => {
                    let a = *a;
                    if self.nodes[a.0].requires_grad {
                        let xs = self.nodes[a.0].val.data.clone();
                        for (dst, (&g, &x)) in self.nodes[a.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(grad_out.data.iter().zip(&xs))
                        {
                            let s = sigmoid(x);
                            let d = s * (1.0 + x * (1.0 - s));
                            *dst += g * d;
                        }
                    }
                }
                Op::Tanh(a) => {
                    let a = *a;
                    if self.nodes[a.0].requires_grad {
                        let ys = self.nodes[idx].val.data.clone();
                        for (dst, (&g, &y)) in self.nodes[a.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(grad_out.data.iter().zip(&ys))
                        {
                            *dst += g * (1.0 - y * y);
                        }
                    }
                }
                Op::Sigmoid(a) => {
                    let a = *a;
                    if self.nodes[a.0].requires_grad {
                        let ys = self.nodes[idx].val.data.clone();
                        for (dst, (&g, &y)) in self.nodes[a.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(grad_out.data.iter().zip(&ys))
                        {
                            *dst += g * y * (1.0 - y);
                        }
                    }
                }
                Op::RowSoftmax(a) => {
                    let a = *a;
                    if self.nodes[a.0].requires_grad {
                        let probs = self.nodes[idx].val.clone();
                        for r in 0..probs.rows {
                            let p_row = probs.row(r);
                            let g_row = grad_out.row(r);
                            let dot: f32 =
                                p_row.iter().zip(g_row.iter()).map(|(p, g)| p * g).sum();
                            let dst = self.nodes[a.0].grad.row_mut(r);
                            for c in 0..probs.cols {
                                dst[c] += p_row[c] * (g_row[c] - dot);
                            }
                        }
                    }
                }
                Op::RmsNorm { x, gamma, rms } => {
                    let (x, gamma) = (*x, *gamma);
                    let rms = rms.clone();
                    let tx = self.nodes[x.0].val.clone();
                    let tg = self.nodes[gamma.0].val.clone();
                    let cols = tx.cols;
                    let inv_d = 1.0 / (cols as f32);

                    if self.nodes[gamma.0].requires_grad {
                        let gg = &mut self.nodes[gamma.0].grad.data;
                        for r in 0..tx.rows {
                            let x_row = tx.row(r);
                            let g_row = grad_out.row(r);
                            let inv_rms = 1.0 / rms[r];
                            for c in 0..cols {
                                gg[c] += g_row[c] * (x_row[c] * inv_rms);
                            }
                        }
                    }
                    if self.nodes[x.0].requires_grad {
                        for r in 0..tx.rows {
                            let x_row = tx.row(r);
                            let g_row = grad_out.row(r);
                            let inv_rms = 1.0 / rms[r];
                            let mut mean_gx_xhat = 0.0f32;
                            for c in 0..cols {
                                let x_hat = x_row[c] * inv_rms;
                                let g_xhat = g_row[c] * tg.data[c];
                                mean_gx_xhat += g_xhat * x_hat;
                            }
                            mean_gx_xhat *= inv_d;
                            let dst = self.nodes[x.0].grad.row_mut(r);
                            for c in 0..cols {
                                let x_hat = x_row[c] * inv_rms;
                                let g_xhat = g_row[c] * tg.data[c];
                                dst[c] += inv_rms * (g_xhat - x_hat * mean_gx_xhat);
                            }
                        }
                    }
                }
                Op::ConcatCols(a, b) => {
                    let (a, b) = (*a, *b);
                    let cols_a = self.nodes[a.0].val.cols;
                    let total_cols = grad_out.cols;
                    if self.nodes[a.0].requires_grad {
                        for r in 0..grad_out.rows {
                            let g_slice = &grad_out.row(r)[..cols_a];
                            let dst = self.nodes[a.0].grad.row_mut(r);
                            for c in 0..cols_a {
                                dst[c] += g_slice[c];
                            }
                        }
                    }
                    if self.nodes[b.0].requires_grad {
                        for r in 0..grad_out.rows {
                            let g_slice = &grad_out.row(r)[cols_a..total_cols];
                            let dst = self.nodes[b.0].grad.row_mut(r);
                            for c in 0..(total_cols - cols_a) {
                                dst[c] += g_slice[c];
                            }
                        }
                    }
                }
                Op::SliceCols { x, c_start, c_end } => {
                    let (x, c_start, c_end) = (*x, *c_start, *c_end);
                    if self.nodes[x.0].requires_grad {
                        for r in 0..grad_out.rows {
                            let g_row = grad_out.row(r);
                            let dst = &mut self.nodes[x.0].grad.row_mut(r)[c_start..c_end];
                            for c in 0..(c_end - c_start) {
                                dst[c] += g_row[c];
                            }
                        }
                    }
                }
                Op::SliceRows { x, r_start, r_end } => {
                    let (x, r_start, r_end) = (*x, *r_start, *r_end);
                    if self.nodes[x.0].requires_grad {
                        for r in 0..(r_end - r_start) {
                            let g_row = grad_out.row(r);
                            let dst = self.nodes[x.0].grad.row_mut(r_start + r);
                            for c in 0..grad_out.cols {
                                dst[c] += g_row[c];
                            }
                        }
                    }
                }
                Op::OuterProduct(u, v) => {
                    let (u, v) = (*u, *v);
                    if self.nodes[u.0].requires_grad {
                        let du = self.nodes[v.0].val.matmul_t(&grad_out);
                        self.nodes[u.0].grad.add_inplace(&du);
                    }
                    if self.nodes[v.0].requires_grad {
                        let dv = self.nodes[u.0].val.matmul(&grad_out);
                        self.nodes[v.0].grad.add_inplace(&dv);
                    }
                }
                Op::MseLoss { pred, target } => {
                    let pred = *pred;
                    let target_data = target.data.clone();
                    if self.nodes[pred.0].requires_grad {
                        let scale = 2.0 * grad_out.data[0] / (target_data.len() as f32);
                        let p_val = self.nodes[pred.0].val.data.clone();
                        for (dst, (&p, &t)) in self.nodes[pred.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(p_val.iter().zip(&target_data))
                        {
                            *dst += scale * (p - t);
                        }
                    }
                }
                Op::BceWithLogitsLoss { logits, target } => {
                    let logits = *logits;
                    let target_data = target.data.clone();
                    if self.nodes[logits.0].requires_grad {
                        let scale = grad_out.data[0] / (target_data.len() as f32);
                        let z_val = self.nodes[logits.0].val.data.clone();
                        for (dst, (&z, &t)) in self.nodes[logits.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(z_val.iter().zip(&target_data))
                        {
                            *dst += scale * (sigmoid(z) - t);
                        }
                    }
                }
                Op::WeightedBceWithLogitsLoss {
                    logits,
                    target,
                    weights,
                    weight_sum,
                } => {
                    let logits = *logits;
                    let target_data = target.data.clone();
                    let w_data = weights.clone();
                    let inv_w = grad_out.data[0] / *weight_sum;
                    if self.nodes[logits.0].requires_grad {
                        let z_val = self.nodes[logits.0].val.data.clone();
                        for (dst, ((&z, &t), &w)) in self.nodes[logits.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(z_val.iter().zip(&target_data).zip(&w_data))
                        {
                            *dst += inv_w * w * (sigmoid(z) - t);
                        }
                    }
                }
                Op::OffDiagDiceLoss {
                    logits,
                    target,
                    inter,
                    union,
                } => {
                    let logits = *logits;
                    let n = target.rows;
                    let inter_v = *inter;
                    let union_v = *union;
                    let inv_u2 = grad_out.data[0] / (union_v * union_v);
                    let target_data = target.data.clone();
                    if self.nodes[logits.0].requires_grad {
                        let z_val = self.nodes[logits.0].val.data.clone();
                        let dst = &mut self.nodes[logits.0].grad.data;
                        for i in 0..n {
                            for j in 0..n {
                                if i == j {
                                    continue;
                                }
                                let k = i * n + j;
                                let p = sigmoid(z_val[k]);
                                let t = target_data[k];
                                let d_loss_dp = -(2.0 * t * union_v - inter_v) * inv_u2;
                                dst[k] += d_loss_dp * p * (1.0 - p);
                            }
                        }
                    }
                }
                Op::L1Loss { pred, target } => {
                    let pred = *pred;
                    let target_data = target.data.clone();
                    if self.nodes[pred.0].requires_grad {
                        let scale = grad_out.data[0] / (target_data.len() as f32);
                        let p_val = self.nodes[pred.0].val.data.clone();
                        for (dst, (&p, &t)) in self.nodes[pred.0]
                            .grad
                            .data
                            .iter_mut()
                            .zip(p_val.iter().zip(&target_data))
                        {
                            let diff = p - t;
                            let sgn = if diff > 0.0 {
                                1.0
                            } else if diff < 0.0 {
                                -1.0
                            } else {
                                0.0
                            };
                            *dst += scale * sgn;
                        }
                    }
                }
                Op::MeanSqNorm(x) => {
                    let x = *x;
                    if self.nodes[x.0].requires_grad {
                        let x_val = self.nodes[x.0].val.data.clone();
                        let scale = 2.0 * grad_out.data[0] / (x_val.len() as f32);
                        for (dst, &v) in self.nodes[x.0].grad.data.iter_mut().zip(&x_val) {
                            *dst += scale * v;
                        }
                    }
                }
            }
        }
    }
}