use crate::params::{HeadBiasSpan, Theta};
use crate::tensor::{
    MhaCache, FfnCache, d_gelu, ffn_bwd, ffn_fwd, gelu, linear_bwd, linear_fwd, matmul,
    matmul_bwd, mha_bwd, mha_fwd, rmsnorm_bwd, rmsnorm_fwd, softmax_masked_bwd, softmax_masked_fwd,
};

#[derive(Clone, Debug)]
pub struct HOut {
    pub h_mat: Vec<f64>, // k_h * d_h
    pub z_enc: Vec<f64>, // c * d_h
    pub c_len: usize,
}

#[derive(Clone, Debug)]
struct HeadCache {
    rel_in: Vec<f64>,   // c * c * (1 + s_pos)
    psi_pre: Vec<f64>,  // c * c * d_rb
    psi_act: Vec<f64>,  // c * c * d_rb
    attn: Vec<f64>,     // c * c
    counts: Vec<usize>, // c
}

#[derive(Clone, Debug)]
struct GramMhaCache {
    x: Vec<f64>,
    q_proj: Vec<f64>,
    k_proj: Vec<f64>,
    v_proj: Vec<f64>,
    o_cat: Vec<f64>,
    heads: Vec<HeadCache>,
    c: usize,
    d_h: usize,
    n_heads: usize,
}

#[derive(Clone, Debug)]
struct EncLayerCache {
    x_in: Vec<f64>,
    mha: GramMhaCache,
    mid_pre: Vec<f64>,
    inv_rms1: Vec<f64>,
    mid: Vec<f64>,
    ffn: FfnCache,
    out_pre: Vec<f64>,
    inv_rms2: Vec<f64>,
}

#[derive(Clone, Debug)]
struct RefLayerCache {
    r_in: Vec<f64>,
    mha_cross: MhaCache,
    mid_pre: Vec<f64>,
    inv_rms1: Vec<f64>,
    mid: Vec<f64>,
    mha_self: MhaCache,
    out_pre: Vec<f64>,
    inv_rms2: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct HCache {
    pub c_len: usize,
    pub phi0: Vec<f64>, // c * d_feat
    pub enc_layers: Vec<EncLayerCache>,
    pub z_enc: Vec<f64>,
    pub les: Vec<f64>,
    pub ref_layers: Vec<RefLayerCache>,
    pub ffn_h: FfnCache,
    pub out_pre: Vec<f64>,
    pub inv_rms_h: Vec<f64>,
    pub gram: Vec<f64>, // c * c
}

/// Construit Phi_0 (c x d_feat) et la matrice de Gram G (c x c),
/// tous deux strictement causaux et strictement S_A-invariants (§2.3).
pub fn build_causal_stencil(
    bytes: &[u8],
    nu_brk: &[u8],
    m_lag: usize,
) -> (Vec<f64>, Vec<f64>) {
    let c = bytes.len();
    let d_feat = m_lag + 8;
    let mut phi0 = vec![0.0; c * d_feat];
    let mut gram = vec![0.0; c * c];
    let mut last_seen = [usize::MAX; 256];
    let mut counts = [0usize; 256];
    let mut uniq = 0usize;
    let mut pos_in_slot = 0usize;

    for j in 0..c {
        let bj = bytes[j];
        let row = &mut phi0[j * d_feat..(j + 1) * d_feat];
        for ell in 0..m_lag {
            let lag = ell + 1;
            if j >= lag && bytes[j - lag] == bj {
                row[ell] = 1.0;
            }
        }
        let brk = if j < nu_brk.len() && nu_brk[j] != 0 { 1.0 } else { 0.0 };
        let prev_brk = if j == 0 {
            1.0
        } else if j - 1 < nu_brk.len() && nu_brk[j - 1] != 0 {
            1.0
        } else {
            0.0
        };
        if prev_brk > 0.5 {
            pos_in_slot = 0;
        }
        let idx = bj as usize;
        let first_flag = if counts[idx] == 0 {
            uniq += 1;
            1.0
        } else {
            0.0
        };
        let recency = if last_seen[idx] != usize::MAX {
            1.0 / ((j - last_seen[idx]) as f64 + 1.0)
        } else {
            0.0
        };
        counts[idx] += 1;
        last_seen[idx] = j;

        row[m_lag] = brk;
        row[m_lag + 1] = prev_brk;
        row[m_lag + 2] = (pos_in_slot as f64) / (pos_in_slot as f64 + 1.0);
        row[m_lag + 3] = ((j + 1) as f64) / ((j + 1) as f64 + 1.0);
        row[m_lag + 4] = first_flag;
        row[m_lag + 5] = recency;
        row[m_lag + 6] = (counts[idx] as f64) / ((j + 1) as f64);
        row[m_lag + 7] = (uniq as f64) / ((j + 1) as f64);

        pos_in_slot += 1;

        for i in 0..=j {
            let eq = if bytes[i] == bj { 1.0 } else { 0.0 };
            gram[i * c + j] = eq;
            gram[j * c + i] = eq;
        }
    }
    (phi0, gram)
}

fn rel_pos_vec(delta: usize, s_pos: usize, out: &mut [f64]) {
    let df = delta as f64;
    out[0] = df / (df + 1.0);
    for s in 0..s_pos {
        let scale = (1u64 << s.min(30)) as f64;
        out[1 + s] = (-df / scale).exp();
    }
}

fn gram_mha_fwd(
    theta: &Theta,
    x: &[f64],
    gram: &[f64],
    c: usize,
    mha_sp: crate::params::MhaSpan,
    head_sps: &[HeadBiasSpan],
    eps: f64,
) -> (Vec<f64>, GramMhaCache) {
    let arch = &theta.arch;
    let d_h = arch.d_h;
    let n_heads = arch.n_heads;
    let d_k = arch.d_k();
    let d_rb = arch.d_rb;
    let s_pos = arch.s_pos;
    let d_in = arch.d_rel_pos_in();
    let scale = 1.0 / (d_k as f64).sqrt();

    if c == 0 {
        return (
            Vec::new(),
            GramMhaCache {
                x: Vec::new(),
                q_proj: Vec::new(),
                k_proj: Vec::new(),
                v_proj: Vec::new(),
                o_cat: Vec::new(),
                heads: Vec::new(),
                c: 0,
                d_h,
                n_heads,
            },
        );
    }

    let q_proj = matmul(x, theta.slice(mha_sp.w_q), c, d_h, d_h);
    let k_proj = matmul(x, theta.slice(mha_sp.w_k), c, d_h, d_h);
    let v_proj = matmul(x, theta.slice(mha_sp.w_v), c, d_h, d_h);
    let mut o_cat = vec![0.0; c * d_h];
    let mut heads = Vec::with_capacity(n_heads);

    let mut scores = vec![0.0; c];
    let mut mask_row = vec![0.0; c];

    for h in 0..n_heads {
        let col0 = h * d_k;
        let hb = &head_sps[h];
        let lam_g = theta.slice(hb.lambda_g)[0];
        let lam_1 = theta.slice(hb.lambda_1)[0];
        let pw1 = theta.slice(hb.psi_w1);
        let pb1 = theta.slice(hb.psi_b1);
        let pw2 = theta.slice(hb.psi_w2);
        let pb2 = theta.slice(hb.psi_b2)[0];

        let mut rel_in = vec![0.0; c * c * d_in];
        let mut psi_pre = vec![0.0; c * c * d_rb];
        let mut psi_act = vec![0.0; c * c * d_rb];
        let mut attn = vec![0.0; c * c];
        let mut counts = vec![0usize; c];

        for i in 0..c {
            mask_row.fill(0.0);
            for j in 0..=i {
                mask_row[j] = 1.0;
                let pair = i * c + j;
                let r_off = pair * d_in;
                rel_pos_vec(i - j, s_pos, &mut rel_in[r_off..r_off + d_in]);

                let p_off = pair * d_rb;
                let mut bias_psi = pb2;
                for r in 0..d_rb {
                    let mut pre = pb1[r];
                    for u in 0..d_in {
                        pre += rel_in[r_off + u] * pw1[u * d_rb + r];
                    }
                    let act = gelu(pre);
                    psi_pre[p_off + r] = pre;
                    psi_act[p_off + r] = act;
                    bias_psi += act * pw2[r];
                }

                let qi = &q_proj[i * d_h + col0..i * d_h + col0 + d_k];
                let kj = &k_proj[j * d_h + col0..j * d_h + col0 + d_k];
                let mut dot = 0.0;
                for t in 0..d_k {
                    dot += qi[t] * kj[t];
                }
                let adj = if i == j + 1 { 1.0 } else { 0.0 };
                scores[j] = dot * scale + lam_g * gram[pair] + lam_1 * adj + bias_psi;
            }
            let (cnt, _, _) = softmax_masked_fwd(
                &scores,
                &mask_row,
                1.0,
                eps,
                &mut attn[i * c..(i + 1) * c],
            );
            counts[i] = cnt;
            let oi = &mut o_cat[i * d_h + col0..i * d_h + col0 + d_k];
            for j in 0..=i {
                let aij = attn[i * c + j];
                let vj = &v_proj[j * d_h + col0..j * d_h + col0 + d_k];
                for t in 0..d_k {
                    oi[t] += aij * vj[t];
                }
            }
        }
        heads.push(HeadCache {
            rel_in,
            psi_pre,
            psi_act,
            attn,
            counts,
        });
    }

    let out = matmul(&o_cat, theta.slice(mha_sp.w_o), c, d_h, d_h);
    (
        out,
        GramMhaCache {
            x: x.to_vec(),
            q_proj,
            k_proj,
            v_proj,
            o_cat,
            heads,
            c,
            d_h,
            n_heads,
        },
    )
}

fn gram_mha_bwd(
    theta: &Theta,
    cache: &GramMhaCache,
    gram: &[f64],
    mha_sp: crate::params::MhaSpan,
    head_sps: &[HeadBiasSpan],
    dout: &[f64],
    dx: &mut [f64],
    grad: &mut Theta,
) {
    let c = cache.c;
    if c == 0 {
        return;
    }
    let arch = &theta.arch;
    let d_h = cache.d_h;
    let n_heads = cache.n_heads;
    let d_k = d_h / n_heads;
    let d_rb = arch.d_rb;
    let d_in = arch.d_rel_pos_in();
    let scale = 1.0 / (d_k as f64).sqrt();

    let mut do_cat = vec![0.0; c * d_h];
    let mut dwo = vec![0.0; d_h * d_h];
    matmul_bwd(&cache.o_cat, theta.slice(mha_sp.w_o), dout, c, d_h, d_h, &mut do_cat, &mut dwo);
    grad.add_at(mha_sp.w_o, &dwo);

    let mut dq_proj = vec![0.0; c * d_h];
    let mut dk_proj = vec![0.0; c * d_h];
    let mut dv_proj = vec![0.0; c * d_h];
    let mut da_row = vec![0.0; c];
    let mut ds_row = vec![0.0; c];

    for h in 0..n_heads {
        let col0 = h * d_k;
        let hb = &head_sps[h];
        let hc = &cache.heads[h];
        let pw1 = theta.slice(hb.psi_w1);
        let pw2 = theta.slice(hb.psi_w2);

        let mut d_lg = 0.0;
        let mut d_l1 = 0.0;
        let mut d_pb2 = 0.0;
        let mut d_pw2 = vec![0.0; d_rb];
        let mut d_pw1 = vec![0.0; d_in * d_rb];
        let mut d_pb1 = vec![0.0; d_rb];

        for i in 0..c {
            let a_row = &hc.attn[i * c..(i + 1) * c];
            let doi = &do_cat[i * d_h + col0..i * d_h + col0 + d_k];
            da_row.fill(0.0);
            for j in 0..=i {
                let aij = a_row[j];
                let vj = &cache.v_proj[j * d_h + col0..j * d_h + col0 + d_k];
                let dvj = &mut dv_proj[j * d_h + col0..j * d_h + col0 + d_k];
                let mut acc = 0.0;
                for t in 0..d_k {
                    acc += doi[t] * vj[t];
                    dvj[t] += aij * doi[t];
                }
                da_row[j] = acc;
            }
            ds_row.fill(0.0);
            softmax_masked_bwd(a_row, hc.counts[i], 1.0, &da_row, &mut ds_row);

            let qi = &cache.q_proj[i * d_h + col0..i * d_h + col0 + d_k];
            let dqi = &mut dq_proj[i * d_h + col0..i * d_h + col0 + d_k];
            for j in 0..=i {
                let dsij = ds_row[j];
                if dsij == 0.0 {
                    continue;
                }
                let pair = i * c + j;
                let g = dsij * scale;
                let kj = &cache.k_proj[j * d_h + col0..j * d_h + col0 + d_k];
                let dkj = &mut dk_proj[j * d_h + col0..j * d_h + col0 + d_k];
                for t in 0..d_k {
                    dqi[t] += g * kj[t];
                    dkj[t] += g * qi[t];
                }
                d_lg += dsij * gram[pair];
                if i == j + 1 {
                    d_l1 += dsij;
                }
                d_pb2 += dsij;
                let p_off = pair * d_rb;
                let r_off = pair * d_in;
                for r in 0..d_rb {
                    d_pw2[r] += dsij * hc.psi_act[p_off + r];
                    let dpre = dsij * pw2[r] * d_gelu(hc.psi_pre[p_off + r]);
                    d_pb1[r] += dpre;
                    for u in 0..d_in {
                        d_pw1[u * d_rb + r] += hc.rel_in[r_off + u] * dpre;
                    }
                }
            }
        }
        grad.add_scalar(hb.lambda_g, 0, d_lg);
        grad.add_scalar(hb.lambda_1, 0, d_l1);
        grad.add_scalar(hb.psi_b2, 0, d_pb2);
        grad.add_at(hb.psi_w2, &d_pw2);
        grad.add_at(hb.psi_w1, &d_pw1);
        grad.add_at(hb.psi_b1, &d_pb1);
    }

    let mut dw = vec![0.0; d_h * d_h];
    matmul_bwd(&cache.x, theta.slice(mha_sp.w_q), &dq_proj, c, d_h, d_h, dx, &mut dw);
    grad.add_at(mha_sp.w_q, &dw);
    dw.fill(0.0);
    matmul_bwd(&cache.x, theta.slice(mha_sp.w_k), &dk_proj, c, d_h, d_h, dx, &mut dw);
    grad.add_at(mha_sp.w_k, &dw);
    dw.fill(0.0);
    matmul_bwd(&cache.x, theta.slice(mha_sp.w_v), &dv_proj, c, d_h, d_h, dx, &mut dw);
    grad.add_at(mha_sp.w_v, &dw);
}

/// Forward complet de H_Theta (§2.3).
pub fn h_fwd(
    theta: &Theta,
    bytes: &[u8],
    nu_brk: &[u8],
    les: &[f64],
    eps: f64,
) -> (HOut, HCache) {
    let arch = &theta.arch;
    let c = bytes.len();
    let d_h = arch.d_h;
    let d_feat = arch.d_feat();
    let k_h = arch.k_h;

    let (phi0, gram) = build_causal_stencil(bytes, nu_brk, arch.m_lag);
    let mut z = if c > 0 {
        linear_fwd(&phi0, theta.slice(theta.off.w_in), Some(theta.slice(theta.off.b_in)), c, d_feat, d_h)
    } else {
        Vec::new()
    };

    let mut enc_layers = Vec::with_capacity(arch.n_enc);
    for layer in &theta.off.enc_layers {
        let x_in = z.clone();
        let (attn_out, mha_cache) = gram_mha_fwd(theta, &x_in, &gram, c, layer.mha, &layer.heads, eps);
        let mut mid_pre = vec![0.0; c * d_h];
        for i in 0..c * d_h {
            mid_pre[i] = x_in[i] + attn_out[i];
        }
        let (mid, inv_rms1) = rmsnorm_fwd(&mid_pre, theta.slice(layer.gamma_1), c, d_h, eps);
        let (ffn_out, ffn_cache) = ffn_fwd(
            &mid,
            theta.slice(layer.ffn.w_1),
            theta.slice(layer.ffn.b_1),
            theta.slice(layer.ffn.w_2),
            theta.slice(layer.ffn.b_2),
            c,
            d_h,
        );
        let mut out_pre = vec![0.0; c * d_h];
        for i in 0..c * d_h {
            out_pre[i] = mid[i] + ffn_out[i];
        }
        let (z_next, inv_rms2) = rmsnorm_fwd(&out_pre, theta.slice(layer.gamma_2), c, d_h, eps);
        enc_layers.push(EncLayerCache {
            x_in,
            mha: mha_cache,
            mid_pre,
            inv_rms1,
            mid,
            ffn: ffn_cache,
            out_pre,
            inv_rms2,
        });
        z = z_next;
    }

    let z_enc = z;
    let q_hyp = theta.slice(theta.off.q_hyp);
    let les_proj = matmul(les, theta.slice(theta.off.w_les), 1, arch.d_les, d_h);
    let mut r_mat = q_hyp.to_vec();
    for k in 0..k_h {
        for j in 0..d_h {
            r_mat[k * d_h + j] += les_proj[j];
        }
    }

    let cross_mask = vec![1.0; k_h * c];
    let self_mask = vec![1.0; k_h * k_h];
    let mut ref_layers = Vec::with_capacity(arch.n_ref);
    for rl in &theta.off.ref_layers {
        let r_in = r_mat.clone();
        let (cross_out, mc_cache) = mha_fwd(
            &r_in,
            &z_enc,
            &z_enc,
            &cross_mask,
            theta.slice(rl.mha_cross.w_q),
            theta.slice(rl.mha_cross.w_k),
            theta.slice(rl.mha_cross.w_v),
            theta.slice(rl.mha_cross.w_o),
            k_h,
            c,
            d_h,
            arch.n_heads,
            eps,
        );
        let mut mid_pre = vec![0.0; k_h * d_h];
        for i in 0..k_h * d_h {
            mid_pre[i] = r_in[i] + cross_out[i];
        }
        let (mid, inv_rms1) = rmsnorm_fwd(&mid_pre, theta.slice(rl.gamma_r1), k_h, d_h, eps);
        let (self_out, ms_cache) = mha_fwd(
            &mid,
            &mid,
            &mid,
            &self_mask,
            theta.slice(rl.mha_self.w_q),
            theta.slice(rl.mha_self.w_k),
            theta.slice(rl.mha_self.w_v),
            theta.slice(rl.mha_self.w_o),
            k_h,
            k_h,
            d_h,
            arch.n_heads,
            eps,
        );
        let mut out_pre = vec![0.0; k_h * d_h];
        for i in 0..k_h * d_h {
            out_pre[i] = mid[i] + self_out[i];
        }
        let (r_next, inv_rms2) = rmsnorm_fwd(&out_pre, theta.slice(rl.gamma_r2), k_h, d_h, eps);
        ref_layers.push(RefLayerCache {
            r_in,
            mha_cross: mc_cache,
            mid_pre,
            inv_rms1,
            mid,
            mha_self: ms_cache,
            out_pre,
            inv_rms2,
        });
        r_mat = r_next;
    }

    let (ffn_out, ffn_h) = ffn_fwd(
        &r_mat,
        theta.slice(theta.off.ffn_h.w_1),
        theta.slice(theta.off.ffn_h.b_1),
        theta.slice(theta.off.ffn_h.w_2),
        theta.slice(theta.off.ffn_h.b_2),
        k_h,
        d_h,
    );
    let mut out_pre = vec![0.0; k_h * d_h];
    for i in 0..k_h * d_h {
        out_pre[i] = r_mat[i] + ffn_out[i];
    }
    let (h_mat, inv_rms_h) = rmsnorm_fwd(&out_pre, theta.slice(theta.off.gamma_h), k_h, d_h, eps);

    (
        HOut {
            h_mat,
            z_enc: z_enc.clone(),
            c_len: c,
        },
        HCache {
            c_len: c,
            phi0,
            enc_layers,
            z_enc,
            les: les.to_vec(),
            ref_layers,
            ffn_h,
            out_pre,
            inv_rms_h,
            gram,
        },
    )
}

/// Backward exact de H_Theta vers Theta, d_les et d_z_enc_ext.
pub fn h_bwd(
    theta: &Theta,
    cache: &HCache,
    dh_mat: &[f64],
    dz_enc_ext: &[f64],
    grad: &mut Theta,
    d_les: &mut [f64],
) {
    let arch = &theta.arch;
    let c = cache.c_len;
    let d_h = arch.d_h;
    let k_h = arch.k_h;
    let d_ff = 4 * d_h;

    let mut dout_pre = vec![0.0; k_h * d_h];
    let mut dgamma_h = vec![0.0; d_h];
    rmsnorm_bwd(
        &cache.out_pre,
        theta.slice(theta.off.gamma_h),
        &cache.inv_rms_h,
        dh_mat,
        k_h,
        d_h,
        &mut dout_pre,
        &mut dgamma_h,
    );
    grad.add_at(theta.off.gamma_h, &dgamma_h);

    let mut dr_mat = dout_pre.clone();
    let mut dw1 = vec![0.0; d_h * d_ff];
    let mut db1 = vec![0.0; d_ff];
    let mut dw2 = vec![0.0; d_ff * d_h];
    let mut db2 = vec![0.0; d_h];
    ffn_bwd(
        &cache.ffn_h,
        theta.slice(theta.off.ffn_h.w_1),
        theta.slice(theta.off.ffn_h.w_2),
        &dout_pre,
        &mut dr_mat,
        &mut dw1,
        &mut db1,
        &mut dw2,
        &mut db2,
    );
    grad.add_at(theta.off.ffn_h.w_1, &dw1);
    grad.add_at(theta.off.ffn_h.b_1, &db1);
    grad.add_at(theta.off.ffn_h.w_2, &dw2);
    grad.add_at(theta.off.ffn_h.b_2, &db2);

    let mut dz_enc = dz_enc_ext.to_vec();
    if dz_enc.is_empty() && c > 0 {
        dz_enc = vec![0.0; c * d_h];
    }

    let mut dwq = vec![0.0; d_h * d_h];
    let mut dwk = vec![0.0; d_h * d_h];
    let mut dwv = vec![0.0; d_h * d_h];
    let mut dwo = vec![0.0; d_h * d_h];
    let mut dg = vec![0.0; d_h];

    for li in (0..arch.n_ref).rev() {
        let rl = &theta.off.ref_layers[li];
        let rc = &cache.ref_layers[li];
        let mut d_o2 = vec![0.0; k_h * d_h];
        dg.fill(0.0);
        rmsnorm_bwd(&rc.out_pre, theta.slice(rl.gamma_r2), &rc.inv_rms2, &dr_mat, k_h, d_h, &mut d_o2, &mut dg);
        grad.add_at(rl.gamma_r2, &dg);

        let mut d_mid = d_o2.clone();
        let mut d_ms_k = vec![0.0; k_h * d_h];
        let mut d_ms_v = vec![0.0; k_h * d_h];
        dwq.fill(0.0); dwk.fill(0.0); dwv.fill(0.0); dwo.fill(0.0);
        mha_bwd(
            &rc.mha_self,
            theta.slice(rl.mha_self.w_q),
            theta.slice(rl.mha_self.w_k),
            theta.slice(rl.mha_self.w_v),
            theta.slice(rl.mha_self.w_o),
            &d_o2,
            &mut d_mid,
            &mut d_ms_k,
            &mut d_ms_v,
            &mut dwq,
            &mut dwk,
            &mut dwv,
            &mut dwo,
        );
        for i in 0..k_h * d_h {
            d_mid[i] += d_ms_k[i] + d_ms_v[i];
        }
        grad.add_at(rl.mha_self.w_q, &dwq);
        grad.add_at(rl.mha_self.w_k, &dwk);
        grad.add_at(rl.mha_self.w_v, &dwv);
        grad.add_at(rl.mha_self.w_o, &dwo);

        let mut d_o1 = vec![0.0; k_h * d_h];
        dg.fill(0.0);
        rmsnorm_bwd(&rc.mid_pre, theta.slice(rl.gamma_r1), &rc.inv_rms1, &d_mid, k_h, d_h, &mut d_o1, &mut dg);
        grad.add_at(rl.gamma_r1, &dg);

        let mut dr_prev = d_o1.clone();
        let mut dz_k = vec![0.0; c * d_h];
        let mut dz_v = vec![0.0; c * d_h];
        dwq.fill(0.0); dwk.fill(0.0); dwv.fill(0.0); dwo.fill(0.0);
        mha_bwd(
            &rc.mha_cross,
            theta.slice(rl.mha_cross.w_q),
            theta.slice(rl.mha_cross.w_k),
            theta.slice(rl.mha_cross.w_v),
            theta.slice(rl.mha_cross.w_o),
            &d_o1,
            &mut dr_prev,
            &mut dz_k,
            &mut dz_v,
            &mut dwq,
            &mut dwk,
            &mut dwv,
            &mut dwo,
        );
        for i in 0..c * d_h {
            dz_enc[i] += dz_k[i] + dz_v[i];
        }
        grad.add_at(rl.mha_cross.w_q, &dwq);
        grad.add_at(rl.mha_cross.w_k, &dwk);
        grad.add_at(rl.mha_cross.w_v, &dwv);
        grad.add_at(rl.mha_cross.w_o, &dwo);
        dr_mat = dr_prev;
    }

    // Q_0 = Q_hyp + 1 * (les * W_les)
    grad.add_at(theta.off.q_hyp, &dr_mat);
    let mut dles_proj = vec![0.0; d_h];
    for k in 0..k_h {
        for j in 0..d_h {
            dles_proj[j] += dr_mat[k * d_h + j];
        }
    }
    let mut dw_les = vec![0.0; arch.d_les * d_h];
    matmul_bwd(&cache.les, theta.slice(theta.off.w_les), &dles_proj, 1, arch.d_les, d_h, d_les, &mut dw_les);
    grad.add_at(theta.off.w_les, &dw_les);

    if c == 0 {
        return;
    }

    let mut dz = dz_enc;
    for li in (0..arch.n_enc).rev() {
        let layer = &theta.off.enc_layers[li];
        let ec = &cache.enc_layers[li];
        let mut d_o2 = vec![0.0; c * d_h];
        dg.fill(0.0);
        rmsnorm_bwd(&ec.out_pre, theta.slice(layer.gamma_2), &ec.inv_rms2, &dz, c, d_h, &mut d_o2, &mut dg);
        grad.add_at(layer.gamma_2, &dg);

        let mut d_mid = d_o2.clone();
        dw1.fill(0.0); db1.fill(0.0); dw2.fill(0.0); db2.fill(0.0);
        ffn_bwd(
            &ec.ffn,
            theta.slice(layer.ffn.w_1),
            theta.slice(layer.ffn.w_2),
            &d_o2,
            &mut d_mid,
            &mut dw1,
            &mut db1,
            &mut dw2,
            &mut db2,
        );
        grad.add_at(layer.ffn.w_1, &dw1);
        grad.add_at(layer.ffn.b_1, &db1);
        grad.add_at(layer.ffn.w_2, &dw2);
        grad.add_at(layer.ffn.b_2, &db2);

        let mut d_o1 = vec![0.0; c * d_h];
        dg.fill(0.0);
        rmsnorm_bwd(&ec.mid_pre, theta.slice(layer.gamma_1), &ec.inv_rms1, &d_mid, c, d_h, &mut d_o1, &mut dg);
        grad.add_at(layer.gamma_1, &dg);

        let mut dz_prev = d_o1.clone();
        gram_mha_bwd(theta, &ec.mha, &cache.gram, layer.mha, &layer.heads, &d_o1, &mut dz_prev, grad);
        dz = dz_prev;
    }

    let d_feat = arch.d_feat();
    let mut dphi0 = vec![0.0; c * d_feat];
    let mut dw_in = vec![0.0; d_feat * d_h];
    let mut db_in = vec![0.0; d_h];
    linear_bwd(
        &cache.phi0,
        theta.slice(theta.off.w_in),
        &dz,
        c,
        d_feat,
        d_h,
        &mut dphi0,
        &mut dw_in,
        Some(&mut db_in),
    );
    grad.add_at(theta.off.w_in, &dw_in);
    grad.add_at(theta.off.b_in, &db_in);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchDims;
    use crate::rng::Rng;

    #[test]
    fn h_sa_invariance_and_grad_check() {
        let arch = ArchDims::reference();
        let mut rng = Rng::from_seed(23);
        let th = Theta::init_canonical(arch, &mut rng);
        let perm = rng.random_perm_sa();
        let bytes = b"ABABAC";
        let bytes_p: Vec<u8> = bytes.iter().map(|&x| perm[x as usize]).collect();
        let brk = [0u8, 1, 0, 1, 0, 1];
        let les: Vec<f64> = (0..arch.d_les).map(|_| rng.uniform(-0.2, 0.2)).collect();

        let (o1, c1) = h_fwd(&th, bytes, &brk, &les, 1e-6);
        let (o2, _) = h_fwd(&th, &bytes_p, &brk, &les, 1e-6);
        for i in 0..o1.h_mat.len() {
            assert!((o1.h_mat[i] - o2.h_mat[i]).abs() < 1e-12);
        }

        let w: Vec<f64> = (0..o1.h_mat.len()).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let mut grad = Theta::zeros(arch);
        let mut d_les = vec![0.0; arch.d_les];
        h_bwd(&th, &c1, &w, &[], &mut grad, &mut d_les);

        let h = 1e-6;
        let eval_fn = |tx: &Theta, lx: &[f64]| -> f64 {
            let (ox, _) = h_fwd(tx, bytes, &brk, lx, 1e-6);
            (0..ox.h_mat.len()).map(|i| ox.h_mat[i] * w[i]).sum()
        };
        for idx in [
            th.off.w_in.start + 3,
            th.off.enc_layers[0].heads[0].lambda_g.start,
            th.off.enc_layers[0].heads[0].psi_w1.start + 2,
            th.off.w_les.start + 4,
            th.off.q_hyp.start + 5,
            th.off.ref_layers[0].mha_cross.w_q.start + 1,
            th.off.gamma_h.start + 2,
        ] {
            let mut tp = th.clone();
            let mut tm = th.clone();
            tp.data[idx] += h;
            tm.data[idx] -= h;
            let num = (eval_fn(&tp, &les) - eval_fn(&tm, &les)) / (2.0 * h);
            let ana = grad.data[idx];
            assert!((num - ana).abs() < 1e-6, "idx={idx} num={num} ana={ana}");
        }
        let mut lp = les.clone();
        let mut lm = les.clone();
        lp[1] += h;
        lm[1] -= h;
        let num_l = (eval_fn(&th, &lp) - eval_fn(&th, &lm)) / (2.0 * h);
        assert!((num_l - d_les[1]).abs() < 1e-6, "num_l={num_l} d_les={}", d_les[1]);
    }
}