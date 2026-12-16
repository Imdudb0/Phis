use crate::tensor::{
    gelu, gelu_backward, matmul, matmul_backward, matmul_nt, matmul_nt_backward, matmul_tn,
    matmul_tn_backward, read_u64, tanh_act, tanh_backward, write_u64, LayerNorm, LayerNormCache,
    Linear, Rng, Tensor2D,
};

pub const ALPHABET_SIZE: usize = 256;
pub const SYMBOL_STAT_DIM: usize = 6;
pub const POS_INVARIANT_DIM: usize = 8;

/// Représentation purement relationnelle d'une perception brute en octets.
/// Strictement équivariante aux permutations Sigma_256 des valeurs d'octets :
/// - `gram_eq`, `gram_walk2`, `shift_agree_p1`, `shift_agree_m1`, `rel_pos`, `pos_invariants`
///   sont 100% INVARIANTS sous toute bijection pi : {0..255} -> {0..255}.
/// - `incidence_x` et `symbol_stats` sont 100% ÉQUIVARIANTS sous pi.
#[derive(Clone, Debug)]
pub struct RelationalView {
    pub len: usize,
    pub incidence_x: Tensor2D,    // (k, 256)
    pub gram_eq: Tensor2D,        // (k, k) : G^(1)_{ij} = 1[x_i == x_j]
    pub gram_walk2: Tensor2D,     // (k, k) : G^(2)_{ij} = (1/k) sum_m G^(1)_{im} G^(1)_{mj}
    pub shift_agree_p1: Tensor2D, // (k, k) : T^(+1)_{ij} = G^(1)_{ij} * G^(1)_{i+1, j+1}
    pub shift_agree_m1: Tensor2D, // (k, k) : T^(-1)_{ij} = G^(1)_{ij} * G^(1)_{i-1, j-1}
    pub rel_pos: Tensor2D,        // (k, k) : tanh((i - j) / 8.0)
    pub symbol_stats: Tensor2D,   // (256, 6)
    pub pos_invariants: Tensor2D, // (k, 8)
}

impl RelationalView {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let k = bytes.len();
        assert!(k > 0, "Une perception ne peut pas être vide (0 octet)");

        let mut incidence_x = Tensor2D::zeros(k, ALPHABET_SIZE);
        let mut counts = [0usize; ALPHABET_SIZE];
        let mut pos_sum = [0.0f64; ALPHABET_SIZE];
        let mut pos_sq_sum = [0.0f64; ALPHABET_SIZE];
        let mut self_adj = [0usize; ALPHABET_SIZE];
        let mut left_seen = vec![[false; ALPHABET_SIZE]; ALPHABET_SIZE];
        let mut right_seen = vec![[false; ALPHABET_SIZE]; ALPHABET_SIZE];

        let denom_pos = (k.saturating_sub(1)).max(1) as f64;
        for (i, &b) in bytes.iter().enumerate() {
            let idx = b as usize;
            incidence_x.set(i, idx, 1.0);
            counts[idx] += 1;
            let norm_p = (i as f64) / denom_pos;
            pos_sum[idx] += norm_p;
            pos_sq_sum[idx] += norm_p * norm_p;
            if i > 0 {
                let prev = bytes[i - 1] as usize;
                if prev == idx {
                    self_adj[idx] += 1;
                }
                left_seen[idx][prev] = true;
            }
            if i + 1 < k {
                let next = bytes[i + 1] as usize;
                right_seen[idx][next] = true;
            }
        }

        let mut symbol_stats = Tensor2D::zeros(ALPHABET_SIZE, SYMBOL_STAT_DIM);
        let kf = k as f64;
        for b in 0..ALPHABET_SIZE {
            let c = counts[b];
            if c > 0 {
                let cf = c as f64;
                let freq = cf / kf;
                let mean_p = pos_sum[b] / cf;
                let var_p = (pos_sq_sum[b] / cf - mean_p * mean_p).max(0.0);
                let repeat_rate = (self_adj[b] as f64) / cf;
                let distinct_l = left_seen[b].iter().filter(|&&v| v).count() as f64 / cf;
                let distinct_r = right_seen[b].iter().filter(|&&v| v).count() as f64 / cf;
                let row = symbol_stats.row_mut(b);
                row[0] = freq;
                row[1] = mean_p;
                row[2] = var_p.sqrt();
                row[3] = repeat_rate;
                row[4] = distinct_l.min(1.0);
                row[5] = distinct_r.min(1.0);
            }
        }

        let mut gram_eq = Tensor2D::zeros(k, k);
        let mut rel_pos = Tensor2D::zeros(k, k);
        for i in 0..k {
            let bi = bytes[i];
            for j in 0..k {
                if bi == bytes[j] {
                    gram_eq.set(i, j, 1.0);
                }
                rel_pos.set(i, j, ((i as f64 - j as f64) / 8.0).tanh());
            }
        }

        let mut gram_walk2 = Tensor2D::zeros(k, k);
        for i in 0..k {
            let class_density = (counts[bytes[i] as usize] as f64) / kf;
            for j in 0..k {
                if gram_eq.get(i, j) > 0.5 {
                    gram_walk2.set(i, j, class_density);
                }
            }
        }

        let mut shift_agree_p1 = Tensor2D::zeros(k, k);
        let mut shift_agree_m1 = Tensor2D::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let eq_ij = gram_eq.get(i, j);
                if eq_ij > 0.5 {
                    if i + 1 < k && j + 1 < k && gram_eq.get(i + 1, j + 1) > 0.5 {
                        shift_agree_p1.set(i, j, 1.0);
                    }
                    if i > 0 && j > 0 && gram_eq.get(i - 1, j - 1) > 0.5 {
                        shift_agree_m1.set(i, j, 1.0);
                    }
                }
            }
        }

        // Traits locaux invariants par position i (uniquement via relations)
        let mut pos_invariants = Tensor2D::zeros(k, POS_INVARIANT_DIM);
        for i in 0..k {
            let row = pos_invariants.row_mut(i);
            let norm_i = (i as f64) / denom_pos;
            row[0] = norm_i;
            row[1] = 1.0 - norm_i;
            row[2] = (counts[bytes[i] as usize] as f64) / kf;
            row[3] = if i > 0 { gram_eq.get(i, i - 1) } else { 0.0 };
            row[4] = if i + 1 < k { gram_eq.get(i, i + 1) } else { 0.0 };
            row[5] = if i > 1 { gram_eq.get(i, i - 2) } else { 0.0 };
            row[6] = if i + 2 < k { gram_eq.get(i, i + 2) } else { 0.0 };
            let mut p1_sum = 0.0;
            for j in 0..k {
                p1_sum += shift_agree_p1.get(i, j);
            }
            row[7] = p1_sum / kf;
        }

        Self {
            len: k,
            incidence_x,
            gram_eq,
            gram_walk2,
            shift_agree_p1,
            shift_agree_m1,
            rel_pos,
            symbol_stats,
            pos_invariants,
        }
    }

    /// Tenseur cible méta-relationnel G* in [0, 1]^{k x k} invariant aux permutations :
    /// synthétise l'identité relationnelle G^(1), la propagation causale T^(+1) et la densité G^(2).
    pub fn target_meta_relation(&self) -> Tensor2D {
        let k = self.len;
        let mut target = Tensor2D::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let g1 = self.gram_eq.get(i, j);
                let tp1 = self.shift_agree_p1.get(i, j);
                let g2 = self.gram_walk2.get(i, j);
                target.set(i, j, 0.55 * g1 + 0.30 * tp1 + 0.15 * g2);
            }
        }
        target
    }
}

/// Cache d'activations pour la rétropropagation analytique de `EquivariantEncoder`.
#[derive(Clone, Debug)]
pub struct EncoderCache {
    pub sym_pool1: Tensor2D,        // (256, sym_dim)
    pub sym_pre1: Tensor2D,         // (256, sym_dim)
    pub sym_act1: Tensor2D,         // (256, sym_dim)
    pub sym_ln1: LayerNormCache,
    pub sym_norm1: Tensor2D,        // (256, sym_dim)
    pub sym_pool2: Tensor2D,        // (256, sym_dim)
    pub sym_pre2: Tensor2D,         // (256, sym_dim)
    pub sym_act2: Tensor2D,         // (256, sym_dim)
    pub sym_ln2: LayerNormCache,
    pub sym_norm2: Tensor2D,        // (256, sym_dim)
    pub gathered_sym: Tensor2D,     // (k, sym_dim)
    pub msg_eq: Tensor2D,           // (k, sym_dim)
    pub msg_p1: Tensor2D,           // (k, sym_dim)
    pub msg_m1: Tensor2D,           // (k, sym_dim)
    pub msg_pos: Tensor2D,          // (k, sym_dim)
    pub fused_in: Tensor2D,         // (k, 5*sym_dim + POS_INVARIANT_DIM)
    pub out_pre: Tensor2D,          // (k, model_dim)
    pub out_act: Tensor2D,          // (k, model_dim)
    pub out_ln: LayerNormCache,
}

/// Encodeur connexioniste 100% équivariant aux permutations de valeurs Sigma_256.
#[derive(Clone, Debug)]
pub struct EquivariantEncoder {
    pub sym_dim: usize,
    pub model_dim: usize,
    pub sym_self1: Linear,
    pub sym_pool1: Linear,
    pub sym_ln1: LayerNorm,
    pub sym_self2: Linear,
    pub sym_pool2: Linear,
    pub sym_ln2: LayerNorm,
    pub fuse_proj: Linear,
    pub out_ln: LayerNorm,
}

impl EquivariantEncoder {
    pub fn new(sym_dim: usize, model_dim: usize, rng: &mut Rng) -> Self {
        let fused_dim = 5 * sym_dim + POS_INVARIANT_DIM;
        Self {
            sym_dim,
            model_dim,
            sym_self1: Linear::new(SYMBOL_STAT_DIM, sym_dim, rng),
            sym_pool1: Linear::new(SYMBOL_STAT_DIM, sym_dim, rng),
            sym_ln1: LayerNorm::new(sym_dim),
            sym_self2: Linear::new(sym_dim, sym_dim, rng),
            sym_pool2: Linear::new(sym_dim, sym_dim, rng),
            sym_ln2: LayerNorm::new(sym_dim),
            fuse_proj: Linear::new(fused_dim, model_dim, rng),
            out_ln: LayerNorm::new(model_dim),
        }
    }

    fn mean_pool_256(x: &Tensor2D) -> Tensor2D {
        let mut mean_row = vec![0.0; x.cols];
        for r in 0..ALPHABET_SIZE {
            let xr = x.row(r);
            for c in 0..x.cols {
                mean_row[c] += xr[c];
            }
        }
        let inv = 1.0 / (ALPHABET_SIZE as f64);
        for v in &mut mean_row {
            *v *= inv;
        }
        let mut out = Tensor2D::zeros(ALPHABET_SIZE, x.cols);
        for r in 0..ALPHABET_SIZE {
            out.row_mut(r).copy_from_slice(&mean_row);
        }
        out
    }

    fn scatter_mean_256(grad_pooled: &Tensor2D) -> Tensor2D {
        let mut sum_row = vec![0.0; grad_pooled.cols];
        for r in 0..ALPHABET_SIZE {
            let gr = grad_pooled.row(r);
            for c in 0..grad_pooled.cols {
                sum_row[c] += gr[c];
            }
        }
        let inv = 1.0 / (ALPHABET_SIZE as f64);
        for v in &mut sum_row {
            *v *= inv;
        }
        let mut out = Tensor2D::zeros(ALPHABET_SIZE, grad_pooled.cols);
        for r in 0..ALPHABET_SIZE {
            out.row_mut(r).copy_from_slice(&sum_row);
        }
        out
    }

    /// Produit `(Z^(0), U_sym, cache)` où :
    /// - `Z^(0)` est (k, model_dim) strictement INVARIANT sous pi in Sigma_256
    /// - `U_sym` est (256, sym_dim) strictement ÉQUIVARIANT sous pi in Sigma_256.
    pub fn forward(&self, view: &RelationalView) -> (Tensor2D, Tensor2D, EncoderCache) {
        let sym_pool1 = Self::mean_pool_256(&view.symbol_stats);
        let mut sym_pre1 = self.sym_self1.forward(&view.symbol_stats);
        sym_pre1.add_inplace(&self.sym_pool1.forward(&sym_pool1));
        let sym_act1 = gelu(&sym_pre1);
        let (sym_norm1, sym_ln1) = self.sym_ln1.forward(&sym_act1);

        let sym_pool2 = Self::mean_pool_256(&sym_norm1);
        let mut sym_pre2 = self.sym_self2.forward(&sym_norm1);
        sym_pre2.add_inplace(&self.sym_pool2.forward(&sym_pool2));
        let sym_act2 = gelu(&sym_pre2);
        let (sym_norm2, sym_ln2) = self.sym_ln2.forward(&sym_act2);

        // Rassemblement invariant par position : E = X * U_sym
        let gathered_sym = matmul(&view.incidence_x, &sym_norm2);
        let inv_k = 1.0 / (view.len.max(1) as f64);

        let mut msg_eq = matmul(&view.gram_eq, &gathered_sym);
        msg_eq.scale_inplace(inv_k);

        let mut msg_p1 = matmul(&view.shift_agree_p1, &gathered_sym);
        msg_p1.scale_inplace(inv_k);

        let mut msg_m1 = matmul(&view.shift_agree_m1, &gathered_sym);
        msg_m1.scale_inplace(inv_k);

        let mut msg_pos = matmul(&view.rel_pos, &gathered_sym);
        msg_pos.scale_inplace(inv_k);

        let fused_dim = 5 * self.sym_dim + POS_INVARIANT_DIM;
        let mut fused_in = Tensor2D::zeros(view.len, fused_dim);
        for i in 0..view.len {
            let dst = fused_in.row_mut(i);
            let s0 = gathered_sym.row(i);
            let s1 = msg_eq.row(i);
            let s2 = msg_p1.row(i);
            let s3 = msg_m1.row(i);
            let s4 = msg_pos.row(i);
            let sp = view.pos_invariants.row(i);
            let d = self.sym_dim;
            dst[0..d].copy_from_slice(s0);
            dst[d..2 * d].copy_from_slice(s1);
            dst[2 * d..3 * d].copy_from_slice(s2);
            dst[3 * d..4 * d].copy_from_slice(s3);
            dst[4 * d..5 * d].copy_from_slice(s4);
            dst[5 * d..fused_dim].copy_from_slice(sp);
        }

        let out_pre = self.fuse_proj.forward(&fused_in);
        let out_act = gelu(&out_pre);
        let (z0, out_ln) = self.out_ln.forward(&out_act);

        let cache = EncoderCache {
            sym_pool1,
            sym_pre1,
            sym_act1,
            sym_ln1,
            sym_norm1,
            sym_pool2,
            sym_pre2,
            sym_act2,
            sym_ln2,
            sym_norm2: sym_norm2.clone(),
            gathered_sym,
            msg_eq,
            msg_p1,
            msg_m1,
            msg_pos,
            fused_in,
            out_pre,
            out_act,
            out_ln,
        };
        (z0, sym_norm2, cache)
    }

    pub fn backward(
        &mut self,
        view: &RelationalView,
        cache: &EncoderCache,
        grad_z0: &Tensor2D,
        grad_u_sym_extra: &Tensor2D,
    ) {
        let g_out_act = self.out_ln.backward(&cache.out_ln, grad_z0);
        let g_out_pre = gelu_backward(&cache.out_pre, &g_out_act);
        let g_fused = self.fuse_proj.backward(&cache.fused_in, &g_out_pre);

        let d = self.sym_dim;
        let mut g_gathered = Tensor2D::zeros(view.len, d);
        let mut g_msg_eq = Tensor2D::zeros(view.len, d);
        let mut g_msg_p1 = Tensor2D::zeros(view.len, d);
        let mut g_msg_m1 = Tensor2D::zeros(view.len, d);
        let mut g_msg_pos = Tensor2D::zeros(view.len, d);

        for i in 0..view.len {
            let src = g_fused.row(i);
            g_gathered.row_mut(i).copy_from_slice(&src[0..d]);
            g_msg_eq.row_mut(i).copy_from_slice(&src[d..2 * d]);
            g_msg_p1.row_mut(i).copy_from_slice(&src[2 * d..3 * d]);
            g_msg_m1.row_mut(i).copy_from_slice(&src[3 * d..4 * d]);
            g_msg_pos.row_mut(i).copy_from_slice(&src[4 * d..5 * d]);
        }

        let inv_k = 1.0 / (view.len.max(1) as f64);
        g_msg_eq.scale_inplace(inv_k);
        g_msg_p1.scale_inplace(inv_k);
        g_msg_m1.scale_inplace(inv_k);
        g_msg_pos.scale_inplace(inv_k);

        let mut dummy_g = Tensor2D::zeros(view.len, view.len);
        matmul_backward(&view.gram_eq, &cache.gathered_sym, &g_msg_eq, &mut dummy_g, &mut g_gathered);
        matmul_backward(&view.shift_agree_p1, &cache.gathered_sym, &g_msg_p1, &mut dummy_g, &mut g_gathered);
        matmul_backward(&view.shift_agree_m1, &cache.gathered_sym, &g_msg_m1, &mut dummy_g, &mut g_gathered);
        matmul_backward(&view.rel_pos, &cache.gathered_sym, &g_msg_pos, &mut dummy_g, &mut g_gathered);

        let mut g_sym_norm2 = grad_u_sym_extra.clone();
        let mut dummy_x = Tensor2D::zeros(view.len, ALPHABET_SIZE);
        matmul_backward(&view.incidence_x, &cache.sym_norm2, &g_gathered, &mut dummy_x, &mut g_sym_norm2);

        let g_sym_act2 = self.sym_ln2.backward(&cache.sym_ln2, &g_sym_norm2);
        let g_sym_pre2 = gelu_backward(&cache.sym_pre2, &g_sym_act2);
        let mut g_sym_norm1 = self.sym_self2.backward(&cache.sym_norm1, &g_sym_pre2);
        let g_sym_pool2 = self.sym_pool2.backward(&cache.sym_pool2, &g_sym_pre2);
        g_sym_norm1.add_inplace(&Self::scatter_mean_256(&g_sym_pool2));

        let g_sym_act1 = self.sym_ln1.backward(&cache.sym_ln1, &g_sym_norm1);
        let g_sym_pre1 = gelu_backward(&cache.sym_pre1, &g_sym_act1);
        let _ = self.sym_self1.backward(&view.symbol_stats, &g_sym_pre1);
        let _ = self.sym_pool1.backward(&cache.sym_pool1, &g_sym_pre1);
    }

    pub fn zero_grad(&mut self) {
        self.sym_self1.zero_grad();
        self.sym_pool1.zero_grad();
        self.sym_ln1.zero_grad();
        self.sym_self2.zero_grad();
        self.sym_pool2.zero_grad();
        self.sym_ln2.zero_grad();
        self.fuse_proj.zero_grad();
        self.out_ln.zero_grad();
    }

    pub fn step_adamw(
        &mut self,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: usize,
    ) {
        self.sym_self1.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.sym_pool1.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.sym_ln1.step_adamw(lr, beta1, beta2, eps, step);
        self.sym_self2.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.sym_pool2.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.sym_ln2.step_adamw(lr, beta1, beta2, eps, step);
        self.fuse_proj.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.out_ln.step_adamw(lr, beta1, beta2, eps, step);
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_u64(buf, self.sym_dim as u64);
        write_u64(buf, self.model_dim as u64);
        self.sym_self1.write_to(buf);
        self.sym_pool1.write_to(buf);
        self.sym_ln1.write_to(buf);
        self.sym_self2.write_to(buf);
        self.sym_pool2.write_to(buf);
        self.sym_ln2.write_to(buf);
        self.fuse_proj.write_to(buf);
        self.out_ln.write_to(buf);
    }

    pub fn read_from(data: &[u8], offset: &mut usize) -> Result<Self, String> {
        let sym_dim = read_u64(data, offset)? as usize;
        let model_dim = read_u64(data, offset)? as usize;
        let sym_self1 = Linear::read_from(data, offset)?;
        let sym_pool1 = Linear::read_from(data, offset)?;
        let sym_ln1 = LayerNorm::read_from(data, offset)?;
        let sym_self2 = Linear::read_from(data, offset)?;
        let sym_pool2 = Linear::read_from(data, offset)?;
        let sym_ln2 = LayerNorm::read_from(data, offset)?;
        let fuse_proj = Linear::read_from(data, offset)?;
        let out_ln = LayerNorm::read_from(data, offset)?;
        Ok(Self {
            sym_dim,
            model_dim,
            sym_self1,
            sym_pool1,
            sym_ln1,
            sym_self2,
            sym_pool2,
            sym_ln2,
            fuse_proj,
            out_ln,
        })
    }
}

/// Mémoire matricielle en ligne (M in R^{L_m x W_m}).
/// Sa dimension `capacity_len` (L_m) et `capacity_width` (W_m) fixe littéralement
/// la capacité de longueur/largeur de perception que l'agent peut abduire d'un coup.
#[derive(Clone, Debug)]
pub struct OnlineMatrixMemory {
    pub capacity_len: usize,   // L_m : fenêtre de perception abducible d'un coup
    pub capacity_width: usize, // W_m : largeur latente relationnelle
    pub matrix: Tensor2D,      // (L_m, W_m) : état matriciel actif en ligne
    pub slot_trace: Vec<f64>,  // (L_m) : trace d'occupation des emplacements
    pub key_proj: Linear,      // (W_m -> L_m) : adressage associatif
    pub val_proj: Linear,      // (W_m -> W_m) : projection de valeur relationnelle
    pub read_ln: LayerNorm,    // normalisation référentielle à la lecture
}

#[derive(Clone, Debug)]
pub struct MemoryWriteCache {
    pub k_pre: Tensor2D,
    pub keys: Tensor2D,
    pub v_pre: Tensor2D,
    pub vals: Tensor2D,
    pub m_before: Tensor2D,
    pub decay: f64,
    pub plasticity: f64,
}

impl OnlineMatrixMemory {
    pub fn new(capacity_len: usize, capacity_width: usize, rng: &mut Rng) -> Self {
        Self {
            capacity_len,
            capacity_width,
            matrix: Tensor2D::zeros(capacity_len, capacity_width),
            slot_trace: vec![0.0; capacity_len],
            key_proj: Linear::new(capacity_width, capacity_len, rng),
            val_proj: Linear::new(capacity_width, capacity_width, rng),
            read_ln: LayerNorm::new(capacity_width),
        }
    }

    pub fn reset_online_state(&mut self) {
        self.matrix.fill_zero();
        self.slot_trace.fill(0.0);
    }

    /// Écriture associative en ligne dans M :
    /// M_{t+1} = decay * M_t + plasticity * (K_t^T V_t) - plasticity * diag(K_t^T K_t) M_t
    /// (règle d'Oja matricielle différentiable bornant l'énergie de la mémoire).
    pub fn write_perception(
        &mut self,
        z_obs: &Tensor2D,
        decay: f64,
        plasticity: f64,
    ) -> MemoryWriteCache {
        let m_before = self.matrix.clone();
        let k_pre = self.key_proj.forward(z_obs);
        let keys = tanh_act(&k_pre);
        let v_pre = self.val_proj.forward(z_obs);
        let vals = gelu(&v_pre);

        let inv_s = 1.0 / (z_obs.rows.max(1) as f64);
        let mut hebb = matmul_tn(&keys, &vals);
        hebb.scale_inplace(plasticity * inv_s);

        self.matrix.scale_inplace(decay);
        self.matrix.add_inplace(&hebb);

        // Régulation d'Oja par ligne pour éviter toute divergence sur de longs flux
        for slot in 0..self.capacity_len {
            let mut k_sq = 0.0;
            for r in 0..keys.rows {
                let kv = keys.get(r, slot);
                k_sq += kv * kv;
            }
            k_sq *= inv_s;
            self.slot_trace[slot] = decay * self.slot_trace[slot] + plasticity * k_sq;
            let damp = 1.0 / (1.0 + plasticity * k_sq);
            let m_row = self.matrix.row_mut(slot);
            for val in m_row.iter_mut() {
                *val *= damp;
            }
        }

        MemoryWriteCache {
            k_pre,
            keys,
            v_pre,
            vals,
            m_before,
            decay,
            plasticity,
        }
    }

    /// Lecture référentielle de la mémoire matricielle en ligne.
    pub fn read_context(&self) -> (Tensor2D, LayerNormCache) {
        self.read_ln.forward(&self.matrix)
    }

    /// Rétropropagation analytique à travers la lecture et l'écriture associative en ligne.
    pub fn backward_read_and_write(
        &mut self,
        z_obs: &Tensor2D,
        read_cache: &LayerNormCache,
        write_cache: &MemoryWriteCache,
        grad_mem_read: &Tensor2D,
    ) -> Tensor2D {
        let grad_m_after = self.read_ln.backward(read_cache, grad_mem_read);
        let inv_s = 1.0 / (z_obs.rows.max(1) as f64);

        let mut grad_m_undamped = Tensor2D::zeros(self.capacity_len, self.capacity_width);
        let mut grad_keys = Tensor2D::zeros(write_cache.keys.rows, self.capacity_len);

        for slot in 0..self.capacity_len {
            let mut k_sq = 0.0;
            for r in 0..write_cache.keys.rows {
                let kv = write_cache.keys.get(r, slot);
                k_sq += kv * kv;
            }
            k_sq *= inv_s;
            let damp = 1.0 / (1.0 + write_cache.plasticity * k_sq);

            let gm_after_row = grad_m_after.row(slot);
            let gm_undamp_row = grad_m_undamped.row_mut(slot);

            // M_after[slot] = M_undamped[slot] * damp
            // Or M_undamped[slot] = M_after_recovered[slot] / damp
            let mut dot_m = 0.0;
            for c in 0..self.capacity_width {
                gm_undamp_row[c] = gm_after_row[c] * damp;
                let m_undamp_val = self.matrix.get(slot, c) / damp.max(1e-12);
                dot_m += gm_after_row[c] * m_undamp_val;
            }
            let d_damp = -dot_m * damp * damp * write_cache.plasticity * 2.0 * inv_s;
            for r in 0..write_cache.keys.rows {
                let kv = write_cache.keys.get(r, slot);
                grad_keys.add_at(r, slot, d_damp * kv);
            }
        }

        let mut grad_hebb = grad_m_undamped;
        grad_hebb.scale_inplace(write_cache.plasticity * inv_s);

        let mut grad_vals = Tensor2D::zeros(write_cache.vals.rows, self.capacity_width);
        matmul_tn_backward(
            &write_cache.keys,
            &write_cache.vals,
            &grad_hebb,
            &mut grad_keys,
            &mut grad_vals,
        );

        let g_k_pre = tanh_backward(&write_cache.keys, &grad_keys);
        let g_v_pre = gelu_backward(&write_cache.vals, &grad_vals);

        let mut grad_z = self.key_proj.backward(z_obs, &g_k_pre);
        grad_z.add_inplace(&self.val_proj.backward(z_obs, &g_v_pre));
        grad_z
    }

    pub fn zero_grad(&mut self) {
        self.key_proj.zero_grad();
        self.val_proj.zero_grad();
        self.read_ln.zero_grad();
    }

    pub fn step_adamw(
        &mut self,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: usize,
    ) {
        self.key_proj.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.val_proj.step_adamw(lr, beta1, beta2, eps, weight_decay, step);
        self.read_ln.step_adamw(lr, beta1, beta2, eps, step);
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_u64(buf, self.capacity_len as u64);
        write_u64(buf, self.capacity_width as u64);
        self.key_proj.write_to(buf);
        self.val_proj.write_to(buf);
        self.read_ln.write_to(buf);
    }

    pub fn read_from(data: &[u8], offset: &mut usize) -> Result<Self, String> {
        let capacity_len = read_u64(data, offset)? as usize;
        let capacity_width = read_u64(data, offset)? as usize;
        let key_proj = Linear::read_from(data, offset)?;
        let val_proj = Linear::read_from(data, offset)?;
        let read_ln = LayerNorm::read_from(data, offset)?;
        Ok(Self {
            capacity_len,
            capacity_width,
            matrix: Tensor2D::zeros(capacity_len, capacity_width),
            slot_trace: vec![0.0; capacity_len],
            key_proj,
            val_proj,
            read_ln,
        })
    }
}