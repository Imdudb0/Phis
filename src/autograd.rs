#![forbid(unsafe_code)]

use crate::tensor::{Tensor, sigmoid, silu};

trait TensorOpsExt {
    fn fill(&mut self, val: f32);
    fn add(&self, other: &Tensor) -> Tensor;
    fn sub(&self, other: &Tensor) -> Tensor;
    fn hadamard(&self, other: &Tensor) -> Tensor;
    fn add_row_bias(&self, bias: &Tensor) -> Tensor;
    fn map<F: FnMut(f32) -> f32>(&self, f: F) -> Tensor;
    fn slice_rows(&self, start: usize, end: usize) -> Tensor;
    fn concat_cols(&self, other: &Tensor) -> Tensor;
    fn add_assign(&mut self, other: &Tensor);
}

impl TensorOpsExt for Tensor {
    fn fill(&mut self, val: f32) {
        self.data.fill(val);
    }

    fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(&a, &b)| a + b)
            .collect();
        Tensor::from_vec(self.rows, self.cols, data)
    }

    fn sub(&self, other: &Tensor) -> Tensor {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(&a, &b)| a - b)
            .collect();
        Tensor::from_vec(self.rows, self.cols, data)
    }

    fn hadamard(&self, other: &Tensor) -> Tensor {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(&a, &b)| a * b)
            .collect();
        Tensor::from_vec(self.rows, self.cols, data)
    }

    fn add_row_bias(&self, bias: &Tensor) -> Tensor {
        assert_eq!(bias.rows, 1);
        assert_eq!(self.cols, bias.cols);
        let mut out = Tensor::zeros(self.rows, self.cols);
        for r in 0..self.rows {
            let src = self.row(r);
            let dst = out.row_mut(r);
            for c in 0..self.cols {
                dst[c] = src[c] + bias.data[c];
            }
        }
        out
    }

    fn map<F: FnMut(f32) -> f32>(&self, mut f: F) -> Tensor {
        let data = self.data.iter().map(|&v| f(v)).collect();
        Tensor::from_vec(self.rows, self.cols, data)
    }

    fn slice_rows(&self, start: usize, end: usize) -> Tensor {
        assert!(start <= end && end <= self.rows);
        let new_rows = end - start;
        let data = self.data[start * self.cols..end * self.cols].to_vec();
        Tensor::from_vec(new_rows, self.cols, data)
    }

    fn concat_cols(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.rows, other.rows);
        let new_cols = self.cols + other.cols;
        let mut out = Tensor::zeros(self.rows, new_cols);
        for r in 0..self.rows {
            let src_a = self.row(r);
            let src_b = other.row(r);
            let dst = out.row_mut(r);
            dst[..self.cols].copy_from_slice(src_a);
            dst[self.cols..].copy_from_slice(src_b);
        }
        out
    }

    fn add_assign(&mut self, other: &Tensor) {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        for (a, &b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }
}

/// A differentiable parameter tensor paired with its accumulated gradient.
#[derive(Clone, Debug)]
pub struct Param {
    pub value: Tensor,
    pub grad: Tensor,
}

impl Param {
    pub fn new(value: Tensor) -> Self {
        let grad = Tensor::zeros(value.rows, value.cols);
        Self { value, grad }
    }

    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }
}

pub type NodeId = usize;

#[derive(Clone, Debug)]
enum Op {
    Leaf,
    ParamRef { param_idx: usize },
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Scale(NodeId, f32),
    MatMul(NodeId, NodeId),
    MatMulT(NodeId, NodeId),
    Transpose(NodeId),
    AddRowBias(NodeId, NodeId),
    Silu(NodeId),
    Tanh(NodeId),
    Sigmoid(NodeId),
    RowSoftmax(NodeId),
    RmsNorm {
        x: NodeId,
        gamma: NodeId,
        eps: f32,
        inv_rms: Vec<f32>,
    },
    RowL2Normalize {
        x: NodeId,
        inv_norm: Vec<f32>,
    },
    SliceRows {
        x: NodeId,
        start: usize,
        end: usize,
    },
    ConcatCols {
        a: NodeId,
        b: NodeId,
    },
    OuterProduct(NodeId, NodeId),
    BceWithLogits {
        logits: NodeId,
        target: Tensor,
    },
    WeightedBceWithLogits {
        logits: NodeId,
        target: Tensor,
        pos_weight: f32,
        diag_weight: f32,
    },
    OffDiagDiceLoss {
        logits: NodeId,
        target: Tensor,
        probs: Tensor,
        inter: f32,
        denom: f32,
    },
    MeanSqNorm(NodeId),
}

struct Node {
    op: Op,
    value: Tensor,
    grad: Tensor,
}

/// Dynamic reverse-mode automatic differentiation tape operating directly on 2D `Tensor`s.
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(256),
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    pub fn tensor(&self, id: NodeId) -> &Tensor {
        &self.nodes[id].value
    }

    pub fn push_const(&mut self, value: Tensor) -> NodeId {
        let id = self.nodes.len();
        let grad = Tensor::zeros(value.rows, value.cols);
        self.nodes.push(Node {
            op: Op::Leaf,
            value,
            grad,
        });
        id
    }

    pub fn push_param(&mut self, param_idx: usize, param: &Param) -> NodeId {
        let id = self.nodes.len();
        let grad = Tensor::zeros(param.value.rows, param.value.cols);
        self.nodes.push(Node {
            op: Op::ParamRef { param_idx },
            value: param.value.clone(),
            grad,
        });
        id
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let val = self.nodes[a].value.add(&self.nodes[b].value);
        self.push_op(Op::Add(a, b), val)
    }

    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let val = self.nodes[a].value.sub(&self.nodes[b].value);
        self.push_op(Op::Sub(a, b), val)
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let val = self.nodes[a].value.hadamard(&self.nodes[b].value);
        self.push_op(Op::Mul(a, b), val)
    }

    pub fn scale(&mut self, a: NodeId, s: f32) -> NodeId {
        let val = self.nodes[a].value.scale(s);
        self.push_op(Op::Scale(a, s), val)
    }

    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let val = self.nodes[a].value.matmul(&self.nodes[b].value);
        self.push_op(Op::MatMul(a, b), val)
    }

    pub fn matmul_t(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let val = self.nodes[a].value.matmul_t(&self.nodes[b].value);
        self.push_op(Op::MatMulT(a, b), val)
    }

    pub fn transpose(&mut self, a: NodeId) -> NodeId {
        let val = self.nodes[a].value.transpose();
        self.push_op(Op::Transpose(a), val)
    }

    pub fn add_row_bias(&mut self, a: NodeId, bias: NodeId) -> NodeId {
        let val = self.nodes[a].value.add_row_bias(&self.nodes[bias].value);
        self.push_op(Op::AddRowBias(a, bias), val)
    }

    pub fn silu(&mut self, a: NodeId) -> NodeId {
        let val = self.nodes[a].value.map(silu);
        self.push_op(Op::Silu(a), val)
    }

    pub fn tanh(&mut self, a: NodeId) -> NodeId {
        let val = self.nodes[a].value.map(f32::tanh);
        self.push_op(Op::Tanh(a), val)
    }

    pub fn sigmoid(&mut self, a: NodeId) -> NodeId {
        let val = self.nodes[a].value.map(sigmoid);
        self.push_op(Op::Sigmoid(a), val)
    }

    pub fn row_softmax(&mut self, a: NodeId) -> NodeId {
        let x = &self.nodes[a].value;
        let mut out = Tensor::zeros(x.rows, x.cols);
        for r in 0..x.rows {
            let row = x.row(r);
            let mut max_v = f32::NEG_INFINITY;
            for &v in row {
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum = 0.0f32;
            let out_row = out.row_mut(r);
            for (c, &v) in row.iter().enumerate() {
                let e = (v - max_v).exp();
                out_row[c] = e;
                sum += e;
            }
            let inv_sum = 1.0 / sum.max(1e-12);
            for v in out_row.iter_mut() {
                *v *= inv_sum;
            }
        }
        self.push_op(Op::RowSoftmax(a), out)
    }

    pub fn rms_norm(&mut self, x_id: NodeId, gamma_id: NodeId, eps: f32) -> NodeId {
        let x = &self.nodes[x_id].value;
        let gamma = &self.nodes[gamma_id].value;
        assert_eq!(gamma.rows, 1);
        assert_eq!(gamma.cols, x.cols);

        let mut out = Tensor::zeros(x.rows, x.cols);
        let mut inv_rms = vec![0.0f32; x.rows];
        let inv_cols = 1.0 / (x.cols as f32);

        for r in 0..x.rows {
            let row = x.row(r);
            let mut mean_sq = 0.0f32;
            for &v in row {
                mean_sq += v * v;
            }
            mean_sq *= inv_cols;
            let ir = 1.0 / (mean_sq + eps).sqrt();
            inv_rms[r] = ir;

            let out_row = out.row_mut(r);
            for c in 0..x.cols {
                out_row[c] = row[c] * ir * gamma.data[c];
            }
        }

        self.push_op(
            Op::RmsNorm {
                x: x_id,
                gamma: gamma_id,
                eps,
                inv_rms,
            },
            out,
        )
    }

    /// Differentiable row-wise L2 unit normalization: y_i = x_i / sqrt(||x_i||_2^2 + eps).
    pub fn row_l2_normalize(&mut self, x_id: NodeId, eps: f32) -> NodeId {
        let x = &self.nodes[x_id].value;
        let mut out = Tensor::zeros(x.rows, x.cols);
        let mut inv_norm = vec![0.0f32; x.rows];

        for r in 0..x.rows {
            let row = x.row(r);
            let mut sum_sq = 0.0f32;
            for &v in row {
                sum_sq += v * v;
            }
            let inorm = 1.0 / (sum_sq + eps).sqrt();
            inv_norm[r] = inorm;
            let out_row = out.row_mut(r);
            for c in 0..x.cols {
                out_row[c] = row[c] * inorm;
            }
        }

        self.push_op(
            Op::RowL2Normalize {
                x: x_id,
                inv_norm,
            },
            out,
        )
    }

    pub fn slice_rows(&mut self, x_id: NodeId, start: usize, end: usize) -> NodeId {
        let val = self.nodes[x_id].value.slice_rows(start, end);
        self.push_op(
            Op::SliceRows {
                x: x_id,
                start,
                end,
            },
            val,
        )
    }

    pub fn concat_cols(&mut self, a_id: NodeId, b_id: NodeId) -> NodeId {
        let val = self.nodes[a_id].value.concat_cols(&self.nodes[b_id].value);
        self.push_op(Op::ConcatCols { a: a_id, b: b_id }, val)
    }

    pub fn outer_product(&mut self, a_id: NodeId, b_id: NodeId) -> NodeId {
        let a = &self.nodes[a_id].value;
        let b = &self.nodes[b_id].value;
        assert_eq!(a.rows, 1);
        assert_eq!(b.rows, 1);
        let mut out = Tensor::zeros(a.cols, b.cols);
        for i in 0..a.cols {
            let ai = a.data[i];
            let row = out.row_mut(i);
            for j in 0..b.cols {
                row[j] = ai * b.data[j];
            }
        }
        self.push_op(Op::OuterProduct(a_id, b_id), out)
    }

    pub fn bce_with_logits_loss(&mut self, logits_id: NodeId, target: Tensor) -> NodeId {
        let logits = &self.nodes[logits_id].value;
        assert_eq!((logits.rows, logits.cols), (target.rows, target.cols));
        let n = logits.data.len() as f32;
        let mut total = 0.0f32;
        for (&z, &t) in logits.data.iter().zip(&target.data) {
            let loss_ij = z.max(0.0) - z * t + (1.0 + (-z.abs()).exp()).ln();
            total += loss_ij;
        }
        let val = Tensor::from_vec(1, 1, vec![total / n.max(1.0)]);
        self.push_op(
            Op::BceWithLogits {
                logits: logits_id,
                target,
            },
            val,
        )
    }

    /// Class-balanced BCE with logits loss weighting off-diagonal positive links by `pos_weight`
    /// and diagonal self-links by `diag_weight` so trivial diagonal self-similarity never masks
    /// structural equivalence links.
    pub fn weighted_bce_with_logits_loss(
        &mut self,
        logits_id: NodeId,
        target: Tensor,
        pos_weight: f32,
        diag_weight: f32,
    ) -> NodeId {
        let logits = &self.nodes[logits_id].value;
        let rows = logits.rows;
        let cols = logits.cols;
        assert_eq!((rows, cols), (target.rows, target.cols));

        let mut total = 0.0f32;
        let mut norm_weight = 0.0f32;
        for i in 0..rows {
            for j in 0..cols {
                let z = logits.get(i, j);
                let t = target.get(i, j);
                let w = if i == j {
                    diag_weight
                } else if t > 0.5 {
                    pos_weight
                } else {
                    1.0
                };
                let bce = z.max(0.0) - z * t + (1.0 + (-z.abs()).exp()).ln();
                total += w * bce;
                norm_weight += w;
            }
        }
        let val = Tensor::from_vec(1, 1, vec![total / norm_weight.max(1e-6)]);
        self.push_op(
            Op::WeightedBceWithLogits {
                logits: logits_id,
                target,
                pos_weight,
                diag_weight,
            },
            val,
        )
    }

    /// Differentiable off-diagonal Soft-Dice loss directly optimizing relational F1
    /// on non-trivial pairwise equivalence links (i != j).
    pub fn offdiag_dice_loss(&mut self, logits_id: NodeId, target: Tensor) -> NodeId {
        let logits = &self.nodes[logits_id].value;
        let rows = logits.rows;
        let cols = logits.cols;
        assert_eq!((rows, cols), (target.rows, target.cols));

        let probs = logits.map(sigmoid);
        let smooth = 1.0f32;
        let mut inter = 0.0f32;
        let mut sum_p = 0.0f32;
        let mut sum_t = 0.0f32;

        for i in 0..rows {
            for j in 0..cols {
                if i == j {
                    continue;
                }
                let p = probs.get(i, j);
                let t = target.get(i, j);
                inter += p * t;
                sum_p += p;
                sum_t += t;
            }
        }

        let denom = sum_p + sum_t + smooth;
        let dice = (2.0 * inter + smooth) / denom;
        let loss = 1.0 - dice;
        let val = Tensor::from_vec(1, 1, vec![loss]);

        self.push_op(
            Op::OffDiagDiceLoss {
                logits: logits_id,
                target,
                probs,
                inter,
                denom,
            },
            val,
        )
    }

    pub fn mean_sq_norm(&mut self, x_id: NodeId) -> NodeId {
        let x = &self.nodes[x_id].value;
        let n = x.data.len() as f32;
        let sum_sq: f32 = x.data.iter().map(|&v| v * v).sum();
        let val = Tensor::from_vec(1, 1, vec![sum_sq / n.max(1.0)]);
        self.push_op(Op::MeanSqNorm(x_id), val)
    }

    fn push_op(&mut self, op: Op, value: Tensor) -> NodeId {
        let id = self.nodes.len();
        let grad = Tensor::zeros(value.rows, value.cols);
        self.nodes.push(Node { op, value, grad });
        id
    }

    /// Backpropagates from scalar loss `loss_id` and accumulates gradients into `params`.
    pub fn backward(&mut self, loss_id: NodeId, params: &mut [&mut Param]) {
        assert_eq!(self.nodes[loss_id].value.data.len(), 1);
        self.nodes[loss_id].grad.data[0] = 1.0;

        for idx in (0..=loss_id).rev() {
            let grad_out = self.nodes[idx].grad.clone();
            if grad_out.data.iter().all(|&g| g == 0.0) {
                continue;
            }
            let op = self.nodes[idx].op.clone();
            match op {
                Op::Leaf => {}
                Op::ParamRef { param_idx } => {
                    params[param_idx].grad.add_assign(&grad_out);
                }
                Op::Add(a, b) => {
                    self.nodes[a].grad.add_assign(&grad_out);
                    self.nodes[b].grad.add_assign(&grad_out);
                }
                Op::Sub(a, b) => {
                    self.nodes[a].grad.add_assign(&grad_out);
                    let neg = grad_out.scale(-1.0);
                    self.nodes[b].grad.add_assign(&neg);
                }
                Op::Mul(a, b) => {
                    let ga = grad_out.hadamard(&self.nodes[b].value);
                    let gb = grad_out.hadamard(&self.nodes[a].value);
                    self.nodes[a].grad.add_assign(&ga);
                    self.nodes[b].grad.add_assign(&gb);
                }
                Op::Scale(a, s) => {
                    let ga = grad_out.scale(s);
                    self.nodes[a].grad.add_assign(&ga);
                }
                Op::MatMul(a, b) => {
                    let ga = grad_out.matmul_t(&self.nodes[b].value);
                    let a_t = self.nodes[a].value.transpose();
                    let gb = a_t.matmul(&grad_out);
                    self.nodes[a].grad.add_assign(&ga);
                    self.nodes[b].grad.add_assign(&gb);
                }
                Op::MatMulT(a, b) => {
                    let ga = grad_out.matmul(&self.nodes[b].value);
                    let g_t = grad_out.transpose();
                    let gb = g_t.matmul(&self.nodes[a].value);
                    self.nodes[a].grad.add_assign(&ga);
                    self.nodes[b].grad.add_assign(&gb);
                }
                Op::Transpose(a) => {
                    let ga = grad_out.transpose();
                    self.nodes[a].grad.add_assign(&ga);
                }
                Op::AddRowBias(a, bias) => {
                    self.nodes[a].grad.add_assign(&grad_out);
                    let cols = grad_out.cols;
                    let mut db = vec![0.0f32; cols];
                    for r in 0..grad_out.rows {
                        let row = grad_out.row(r);
                        for c in 0..cols {
                            db[c] += row[c];
                        }
                    }
                    let db_t = Tensor::from_vec(1, cols, db);
                    self.nodes[bias].grad.add_assign(&db_t);
                }
                Op::Silu(a) => {
                    let x = &self.nodes[a].value;
                    let mut ga = Tensor::zeros(x.rows, x.cols);
                    for i in 0..x.data.len() {
                        let xv = x.data[i];
                        let s = sigmoid(xv);
                        let d_silu = s * (1.0 + xv * (1.0 - s));
                        ga.data[i] = grad_out.data[i] * d_silu;
                    }
                    self.nodes[a].grad.add_assign(&ga);
                }
                Op::Tanh(a) => {
                    let y = &self.nodes[idx].value;
                    let mut ga = Tensor::zeros(y.rows, y.cols);
                    for i in 0..y.data.len() {
                        let yv = y.data[i];
                        ga.data[i] = grad_out.data[i] * (1.0 - yv * yv);
                    }
                    self.nodes[a].grad.add_assign(&ga);
                }
                Op::Sigmoid(a) => {
                    let y = &self.nodes[idx].value;
                    let mut ga = Tensor::zeros(y.rows, y.cols);
                    for i in 0..y.data.len() {
                        let yv = y.data[i];
                        ga.data[i] = grad_out.data[i] * yv * (1.0 - yv);
                    }
                    self.nodes[a].grad.add_assign(&ga);
                }
                Op::RowSoftmax(a) => {
                    let y = &self.nodes[idx].value;
                    let mut ga = Tensor::zeros(y.rows, y.cols);
                    for r in 0..y.rows {
                        let y_row = y.row(r);
                        let g_row = grad_out.row(r);
                        let mut dot = 0.0f32;
                        for c in 0..y.cols {
                            dot += y_row[c] * g_row[c];
                        }
                        let ga_row = ga.row_mut(r);
                        for c in 0..y.cols {
                            ga_row[c] = y_row[c] * (g_row[c] - dot);
                        }
                    }
                    self.nodes[a].grad.add_assign(&ga);
                }
                Op::RmsNorm {
                    x,
                    gamma,
                    eps: _,
                    inv_rms,
                } => {
                    let x_val = &self.nodes[x].value;
                    let g_val = &self.nodes[gamma].value;
                    let rows = x_val.rows;
                    let cols = x_val.cols;
                    let inv_cols = 1.0 / (cols as f32);

                    let mut gx = Tensor::zeros(rows, cols);
                    let mut d_gamma = vec![0.0f32; cols];

                    for r in 0..rows {
                        let ir = inv_rms[r];
                        let x_row = x_val.row(r);
                        let dy_row = grad_out.row(r);

                        let mut dot_dy_x_g = 0.0f32;
                        for c in 0..cols {
                            d_gamma[c] += dy_row[c] * x_row[c] * ir;
                            dot_dy_x_g += dy_row[c] * g_val.data[c] * x_row[c];
                        }

                        let coeff = ir * ir * ir * inv_cols * dot_dy_x_g;
                        let gx_row = gx.row_mut(r);
                        for c in 0..cols {
                            gx_row[c] = dy_row[c] * g_val.data[c] * ir - x_row[c] * coeff;
                        }
                    }

                    self.nodes[x].grad.add_assign(&gx);
                    let dg_t = Tensor::from_vec(1, cols, d_gamma);
                    self.nodes[gamma].grad.add_assign(&dg_t);
                }
                Op::RowL2Normalize { x, inv_norm } => {
                    let y_val = &self.nodes[idx].value;
                    let rows = y_val.rows;
                    let cols = y_val.cols;
                    let mut gx = Tensor::zeros(rows, cols);

                    for r in 0..rows {
                        let inorm = inv_norm[r];
                        let y_row = y_val.row(r);
                        let g_row = grad_out.row(r);
                        let mut dot_gy = 0.0f32;
                        for c in 0..cols {
                            dot_gy += g_row[c] * y_row[c];
                        }
                        let gx_row = gx.row_mut(r);
                        for c in 0..cols {
                            gx_row[c] = inorm * (g_row[c] - y_row[c] * dot_gy);
                        }
                    }

                    self.nodes[x].grad.add_assign(&gx);
                }
                Op::SliceRows { x, start, end } => {
                    let cols = grad_out.cols;
                    for r in start..end {
                        let src = grad_out.row(r - start);
                        let dst = self.nodes[x].grad.row_mut(r);
                        for c in 0..cols {
                            dst[c] += src[c];
                        }
                    }
                }
                Op::ConcatCols { a, b } => {
                    let rows = grad_out.rows;
                    let a_cols = self.nodes[a].value.cols;
                    let b_cols = self.nodes[b].value.cols;
                    for r in 0..rows {
                        let src = grad_out.row(r);
                        let dst_a = self.nodes[a].grad.row_mut(r);
                        for c in 0..a_cols {
                            dst_a[c] += src[c];
                        }
                        let dst_b = self.nodes[b].grad.row_mut(r);
                        for c in 0..b_cols {
                            dst_b[c] += src[a_cols + c];
                        }
                    }
                }
                Op::OuterProduct(a, b) => {
                    // Capture everything we need from the immutable borrows up front.
                    let a_cols = self.nodes[a].value.cols;
                    let b_cols = self.nodes[b].value.cols;
                    let b_data = self.nodes[b].value.data.clone(); // clone is fine (tiny, 1×N)

                    let mut ga = vec![0.0f32; a_cols];
                    let mut gb = vec![0.0f32; b_cols];

                    for i in 0..a_cols {
                        let row = grad_out.row(i);
                        let ai = self.nodes[a].value.data[i];
                        for j in 0..b_cols {
                            let g = row[j];
                            ga[i] += g * b_data[j];
                            gb[j] += g * ai;
                        }
                    }

                    // Immutable borrows are dead now; mutating self.nodes is allowed.
                    self.nodes[a]
                        .grad
                        .add_assign(&Tensor::from_vec(1, a_cols, ga));
                    self.nodes[b]
                        .grad
                        .add_assign(&Tensor::from_vec(1, b_cols, gb));
                }
                Op::BceWithLogits { logits, target } => {
                    let z_val = &self.nodes[logits].value;
                    let scale = grad_out.data[0] / (z_val.data.len().max(1) as f32);
                    let mut gz = Tensor::zeros(z_val.rows, z_val.cols);
                    for i in 0..z_val.data.len() {
                        let p = sigmoid(z_val.data[i]);
                        gz.data[i] = scale * (p - target.data[i]);
                    }
                    self.nodes[logits].grad.add_assign(&gz);
                }
                Op::WeightedBceWithLogits {
                    logits,
                    target,
                    pos_weight,
                    diag_weight,
                } => {
                    let z_val = &self.nodes[logits].value;
                    let rows = z_val.rows;
                    let cols = z_val.cols;
                    let mut norm_weight = 0.0f32;
                    for i in 0..rows {
                        for j in 0..cols {
                            let t = target.get(i, j);
                            norm_weight += if i == j {
                                diag_weight
                            } else if t > 0.5 {
                                pos_weight
                            } else {
                                1.0
                            };
                        }
                    }
                    let scale = grad_out.data[0] / norm_weight.max(1e-6);
                    let mut gz = Tensor::zeros(rows, cols);
                    for i in 0..rows {
                        for j in 0..cols {
                            let z = z_val.get(i, j);
                            let t = target.get(i, j);
                            let w = if i == j {
                                diag_weight
                            } else if t > 0.5 {
                                pos_weight
                            } else {
                                1.0
                            };
                            let p = sigmoid(z);
                            gz.set(i, j, scale * w * (p - t));
                        }
                    }
                    self.nodes[logits].grad.add_assign(&gz);
                }
                Op::OffDiagDiceLoss {
                    logits,
                    target,
                    probs,
                    inter,
                    denom,
                } => {
                    let rows = probs.rows;
                    let cols = probs.cols;
                    let g_upstream = grad_out.data[0];
                    let smooth = 1.0f32;
                    let inv_denom = 1.0 / denom;
                    let num = 2.0 * inter + smooth;
                    let inv_denom_sq = inv_denom * inv_denom;

                    let mut gz = Tensor::zeros(rows, cols);
                    for i in 0..rows {
                        for j in 0..cols {
                            if i == j {
                                continue;
                            }
                            let p = probs.get(i, j);
                            let t = target.get(i, j);
                            let d_dice_dp = (2.0 * t) * inv_denom - num * inv_denom_sq;
                            let d_loss_dp = -d_dice_dp;
                            let dp_dz = p * (1.0 - p);
                            gz.set(i, j, g_upstream * d_loss_dp * dp_dz);
                        }
                    }
                    self.nodes[logits].grad.add_assign(&gz);
                }
                Op::MeanSqNorm(x) => {
                    let x_val = &self.nodes[x].value;
                    let scale = 2.0 * grad_out.data[0] / (x_val.data.len().max(1) as f32);
                    let gx = x_val.scale(scale);
                    self.nodes[x].grad.add_assign(&gx);
                }
            }
        }
    }
}

/// AdamW optimizer with decoupled weight decay and global L2 gradient clipping.
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step_num: usize,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(lr: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            step_num: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn step(&mut self, params: &mut [&mut Param], max_grad_norm: f32) {
        if self.m.len() != params.len() {
            self.m = params
                .iter()
                .map(|p| vec![0.0f32; p.value.data.len()])
                .collect();
            self.v = params
                .iter()
                .map(|p| vec![0.0f32; p.value.data.len()])
                .collect();
        }

        let mut total_sq = 0.0f32;
        for p in params.iter() {
            for &g in &p.grad.data {
                if g.is_finite() {
                    total_sq += g * g;
                }
            }
        }
        let global_norm = total_sq.sqrt();
        let clip_scale = if max_grad_norm > 0.0 && global_norm > max_grad_norm {
            max_grad_norm / global_norm
        } else {
            1.0
        };

        self.step_num += 1;
        let b1_corr = 1.0 - self.beta1.powi(self.step_num as i32);
        let b2_corr = 1.0 - self.beta2.powi(self.step_num as i32);

        for (idx, p) in params.iter_mut().enumerate() {
            let m_buf = &mut self.m[idx];
            let v_buf = &mut self.v[idx];
            let decay_factor = 1.0 - self.lr * self.weight_decay;

            for i in 0..p.value.data.len() {
                let raw_g = p.grad.data[i];
                let g = if raw_g.is_finite() {
                    raw_g * clip_scale
                } else {
                    0.0
                };

                m_buf[i] = self.beta1 * m_buf[i] + (1.0 - self.beta1) * g;
                v_buf[i] = self.beta2 * v_buf[i] + (1.0 - self.beta2) * g * g;

                let m_hat = m_buf[i] / b1_corr;
                let v_hat = v_buf[i] / b2_corr;

                p.value.data[i] =
                    p.value.data[i] * decay_factor - self.lr * m_hat / (v_hat.sqrt() + self.eps);
            }
        }
    }
}