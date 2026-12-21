use crate::config::{ArchDims, InfHparams, RamLayout};
use crate::rng::Rng;
use crate::sha256::Sha256;
use crate::{ALPHABET_SIZE, DTYPE_F32, DTYPE_F64, HEADER_BYTES, MAGIC_BYTES, SYM_GROUP_SA};
use std::fs::File;
use std::io::{Read, Write};
use std::ops::Range;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub start: usize,
    pub len: usize,
}

impl Span {
    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.start..self.start + self.len
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MhaSpan {
    pub w_q: Span, // d_h x d_h (têtes concaténées en colonnes)
    pub w_k: Span, // d_h x d_h
    pub w_v: Span, // d_h x d_h
    pub w_o: Span, // d_h x d_h
}

#[derive(Clone, Copy, Debug)]
pub struct FfnSpan {
    pub w_1: Span, // d_h x 4*d_h
    pub b_1: Span, // 4*d_h
    pub w_2: Span, // 4*d_h x d_h
    pub b_2: Span, // d_h
}

#[derive(Clone, Copy, Debug)]
pub struct HeadBiasSpan {
    pub lambda_g: Span, // 1
    pub lambda_1: Span, // 1
    pub psi_w1: Span,   // (1+S_pos) x d_rb
    pub psi_b1: Span,   // d_rb
    pub psi_w2: Span,   // d_rb x 1
    pub psi_b2: Span,   // 1
}

#[derive(Clone, Debug)]
pub struct EncLayerSpan {
    pub mha: MhaSpan,
    pub gamma_1: Span,
    pub ffn: FfnSpan,
    pub gamma_2: Span,
    pub heads: Vec<HeadBiasSpan>,
}

#[derive(Clone, Copy, Debug)]
pub struct RefLayerSpan {
    pub mha_cross: MhaSpan,
    pub gamma_r1: Span,
    pub mha_self: MhaSpan,
    pub gamma_r2: Span,
}

#[derive(Clone, Copy, Debug)]
pub struct ModePiSpan {
    pub w_fq_pos: Span,
    pub w_fk_pos: Span,
    pub w_fq_neg: Span,
    pub w_fk_neg: Span,
    pub w_alpha: Span, // d_h x 3
    pub b_alpha: Span, // 3
    pub w_pi_f: Span,  // 4 x d_h
    pub b_pi_f: Span,  // 4
}

#[derive(Clone, Copy, Debug)]
pub struct ModeRecSpan {
    pub w_ctx: Span,   // d x d
    pub w_gamma: Span, // d x d
    pub b_gamma: Span, // d
}

/// Table canonique des offsets dans theta_payload (§4.5B exact).
#[derive(Clone, Debug)]
pub struct ThetaOffsets {
    pub total: usize,
    // 1. Theta_G
    pub w_gr: Span,
    pub w_gc: Span,
    pub b_gr: Span,
    pub b_gc: Span,
    pub alpha_gr_tilde: Span,
    pub alpha_gc_tilde: Span,
    // 2. Theta_H
    pub w_in: Span,
    pub b_in: Span,
    pub enc_layers: Vec<EncLayerSpan>,
    pub q_hyp: Span,
    pub w_les: Span,
    pub ref_layers: Vec<RefLayerSpan>,
    pub ffn_h: FfnSpan,
    pub gamma_h: Span,
    // 3. Theta_Pi
    pub omega_r: Span,
    pub omega_c: Span,
    pub w_sl: Span,
    pub w_cn: Span,
    pub w_hl: Span,
    pub w_hc: Span,
    pub mha_proj_r: MhaSpan,
    pub gamma_r: Span,
    pub w_sr: Span,
    pub b_sr: Span,
    pub w_init: Span,
    pub b_init: Span,
    pub pi_modes: Vec<ModePiSpan>,
    pub mha_proj_c: MhaSpan,
    pub gamma_c1: Span,
    pub mha_cau_c: MhaSpan,
    pub gamma_c2: Span,
    pub w_cq: Span,
    pub w_ck: Span,
    pub w_st: Span,
    pub b_st: Span,
    pub w_qr: Span,
    pub w_qc: Span,
    // 4. Theta_Rec
    pub rec_modes: Vec<ModeRecSpan>, // K_F + 1 entrées (m = 0..=K_F)
    pub b_ctx: Span,
    pub w_z: Span,
    pub b_z: Span,
    pub w_f: Span,
    pub b_f: Span,
    pub w_i: Span,
    pub b_i: Span,
    pub w_u: Span,
    pub b_u: Span,
    pub w_q: Span,
    // 5. Theta_R
    pub w_r1: Span,
    pub b_r1: Span,
    pub w_r2: Span,
    pub b_r2: Span,
    pub w_r0_out: Span,
    pub w_r1_out: Span,
    pub b_r1_out: Span,
    pub w_r2_out: Span,
    pub b_r2_out: Span,
    pub gamma_r_norm: Span,
    // 6. Theta_V
    pub w_v1: Span,
    pub b_v1: Span,
    pub w_v2: Span,
    pub b_v2: Span,
    // 7. Theta_ReAbd
    pub w_les1: Span,
    pub b_les1: Span,
    pub w_les2: Span,
    pub b_les2: Span,
}

struct Cursor {
    pos: usize,
    weight_mask: Vec<bool>,
}

impl Cursor {
    fn new() -> Self {
        Self {
            pos: 0,
            weight_mask: Vec::new(),
        }
    }

    fn alloc(&mut self, len: usize, is_weight_decay: bool) -> Span {
        let s = Span {
            start: self.pos,
            len,
        };
        self.pos += len;
        self.weight_mask.extend(std::iter::repeat_n(is_weight_decay, len));
        s
    }

    fn alloc_mha(&mut self, d_h: usize) -> MhaSpan {
        let sz = d_h * d_h;
        MhaSpan {
            w_q: self.alloc(sz, true),
            w_k: self.alloc(sz, true),
            w_v: self.alloc(sz, true),
            w_o: self.alloc(sz, true),
        }
    }

    fn alloc_ffn(&mut self, d_h: usize) -> FfnSpan {
        let d_ff = 4 * d_h;
        FfnSpan {
            w_1: self.alloc(d_h * d_ff, true),
            b_1: self.alloc(d_ff, false),
            w_2: self.alloc(d_ff * d_h, true),
            b_2: self.alloc(d_h, false),
        }
    }
}

impl ThetaOffsets {
    pub fn build(arch: &ArchDims) -> (Self, Vec<bool>) {
        let mut c = Cursor::new();
        let d = arch.d;
        let dh = arch.d_h;
        let nh = arch.n_heads;
        let dr_abs = arch.d_r_abs;
        let dr = arch.d_r_pool;
        let dv = arch.d_v;
        let dles = arch.d_les;
        let dpos = arch.d_pos;
        let drb = arch.d_rb;
        let kf = arch.k_f;
        let kh = arch.k_h;
        let d_feat = arch.d_feat();
        let d_psi = arch.d_psi();

        // 1. Theta_G
        let w_gr = c.alloc(dh, true);
        let w_gc = c.alloc(dh, true);
        let b_gr = c.alloc(1, false);
        let b_gc = c.alloc(1, false);
        let alpha_gr_tilde = c.alloc(1, false);
        let alpha_gc_tilde = c.alloc(1, false);

        // 2. Theta_H
        let w_in = c.alloc(d_feat * dh, true);
        let b_in = c.alloc(dh, false);
        let mut enc_layers = Vec::with_capacity(arch.n_enc);
        for _ in 0..arch.n_enc {
            let mha = c.alloc_mha(dh);
            let gamma_1 = c.alloc(dh, false);
            let ffn = c.alloc_ffn(dh);
            let gamma_2 = c.alloc(dh, false);
            let mut heads = Vec::with_capacity(nh);
            for _ in 0..nh {
                heads.push(HeadBiasSpan {
                    lambda_g: c.alloc(1, false),
                    lambda_1: c.alloc(1, false),
                    psi_w1: c.alloc(arch.d_rel_pos_in() * drb, true),
                    psi_b1: c.alloc(drb, false),
                    psi_w2: c.alloc(drb, true),
                    psi_b2: c.alloc(1, false),
                });
            }
            enc_layers.push(EncLayerSpan {
                mha,
                gamma_1,
                ffn,
                gamma_2,
                heads,
            });
        }
        let q_hyp = c.alloc(kh * dh, true);
        let w_les = c.alloc(dles * dh, true);
        let mut ref_layers = Vec::with_capacity(arch.n_ref);
        for _ in 0..arch.n_ref {
            ref_layers.push(RefLayerSpan {
                mha_cross: c.alloc_mha(dh),
                gamma_r1: c.alloc(dh, false),
                mha_self: c.alloc_mha(dh),
                gamma_r2: c.alloc(dh, false),
            });
        }
        let ffn_h = c.alloc_ffn(dh);
        let gamma_h = c.alloc(dh, false);

        // 3. Theta_Pi
        let omega_r = c.alloc(dpos / 2, false);
        let omega_c = c.alloc(dpos / 2, false);
        let w_sl = c.alloc(arch.d_slot_feat() * dh, true);
        let w_cn = c.alloc(arch.d_slot_feat() * dh, true);
        let w_hl = c.alloc(dh * dh, true);
        let w_hc = c.alloc(dh * dh, true);
        let mha_proj_r = c.alloc_mha(dh);
        let gamma_r = c.alloc(dh, false);
        let w_sr = c.alloc(dh, true);
        let b_sr = c.alloc(1, false);
        let w_init = c.alloc(dh * d, true);
        let b_init = c.alloc(d, false);
        let mut pi_modes = Vec::with_capacity(kf);
        for _ in 0..kf {
            pi_modes.push(ModePiSpan {
                w_fq_pos: c.alloc(dh * dh, true),
                w_fk_pos: c.alloc(dh * dh, true),
                w_fq_neg: c.alloc(dh * dh, true),
                w_fk_neg: c.alloc(dh * dh, true),
                w_alpha: c.alloc(dh * 3, true),
                b_alpha: c.alloc(3, false),
                w_pi_f: c.alloc(4 * dh, true),
                b_pi_f: c.alloc(4, false),
            });
        }
        let mha_proj_c = c.alloc_mha(dh);
        let gamma_c1 = c.alloc(dh, false);
        let mha_cau_c = c.alloc_mha(dh);
        let gamma_c2 = c.alloc(dh, false);
        let w_cq = c.alloc(dh * dh, true);
        let w_ck = c.alloc(dh * dh, true);
        let w_st = c.alloc(dh, true);
        let b_st = c.alloc(1, false);
        let w_qr = c.alloc(dh * dh, true);
        let w_qc = c.alloc(dh * dh, true);

        // 4. Theta_Rec
        let mut rec_modes = Vec::with_capacity(kf + 1);
        for _ in 0..=kf {
            rec_modes.push(ModeRecSpan {
                w_ctx: c.alloc(d * d, true),
                w_gamma: c.alloc(d * d, true),
                b_gamma: c.alloc(d, false),
            });
        }
        let b_ctx = c.alloc(d, false);
        let w_z = c.alloc(d * d, true);
        let b_z = c.alloc(d, false);
        let w_f = c.alloc(d * d, true);
        let b_f = c.alloc(d, false);
        let w_i = c.alloc(d * d, true);
        let b_i = c.alloc(d, false);
        let w_u = c.alloc(d * d, true);
        let b_u = c.alloc(d, false);
        let w_q = c.alloc(d, true);

        // 5. Theta_R
        let w_r1 = c.alloc(arch.d_rel_feat() * dr, true);
        let b_r1 = c.alloc(dr, false);
        let w_r2 = c.alloc(dr * dr, true);
        let b_r2 = c.alloc(dr, false);
        let w_r0_out = c.alloc(d_psi * dr_abs, true);
        let w_r1_out = c.alloc(d_psi * dr_abs, true);
        let b_r1_out = c.alloc(dr_abs, false);
        let w_r2_out = c.alloc(dr_abs * dr_abs, true);
        let b_r2_out = c.alloc(dr_abs, false);
        let gamma_r_norm = c.alloc(dr_abs, false);

        // 6. Theta_V
        let w_v1 = c.alloc(arch.d_z_critic() * dv, true);
        let b_v1 = c.alloc(dv, false);
        let w_v2 = c.alloc(dv, true);
        let b_v2 = c.alloc(1, false);

        // 7. Theta_ReAbd
        let w_les1 = c.alloc(arch.d_diag() * dles, true);
        let b_les1 = c.alloc(dles, false);
        let w_les2 = c.alloc(dles * dles, true);
        let b_les2 = c.alloc(dles, false);

        let total = c.pos;
        debug_assert_eq!(total as u64, arch.n_theta());

        let offsets = Self {
            total,
            w_gr,
            w_gc,
            b_gr,
            b_gc,
            alpha_gr_tilde,
            alpha_gc_tilde,
            w_in,
            b_in,
            enc_layers,
            q_hyp,
            w_les,
            ref_layers,
            ffn_h,
            gamma_h,
            omega_r,
            omega_c,
            w_sl,
            w_cn,
            w_hl,
            w_hc,
            mha_proj_r,
            gamma_r,
            w_sr,
            b_sr,
            w_init,
            b_init,
            pi_modes,
            mha_proj_c,
            gamma_c1,
            mha_cau_c,
            gamma_c2,
            w_cq,
            w_ck,
            w_st,
            b_st,
            w_qr,
            w_qc,
            rec_modes,
            b_ctx,
            w_z,
            b_z,
            w_f,
            b_f,
            w_i,
            b_i,
            w_u,
            b_u,
            w_q,
            w_r1,
            b_r1,
            w_r2,
            b_r2,
            w_r0_out,
            w_r1_out,
            b_r1_out,
            w_r2_out,
            b_r2_out,
            gamma_r_norm,
            w_v1,
            b_v1,
            w_v2,
            b_v2,
            w_les1,
            b_les1,
            w_les2,
            b_les2,
        };
        (offsets, c.weight_mask)
    }
}

/// Poids procéduraux plats (séparés strictement de M_t).
/// Utilisé à la fois pour les paramètres Theta et pour les accumulateurs de gradient.
#[derive(Clone, Debug)]
pub struct Theta {
    pub arch: ArchDims,
    pub off: ThetaOffsets,
    pub weight_mask: Vec<bool>,
    pub data: Vec<f64>,
}

impl Theta {
    pub fn zeros(arch: ArchDims) -> Self {
        let (off, weight_mask) = ThetaOffsets::build(&arch);
        let data = vec![0.0; off.total];
        Self {
            arch,
            off,
            weight_mask,
            data,
        }
    }

    pub fn zero_all(&mut self) {
        self.data.fill(0.0);
    }

    #[inline]
    pub fn slice(&self, s: Span) -> &[f64] {
        &self.data[s.range()]
    }

    #[inline]
    pub fn slice_mut(&mut self, s: Span) -> &mut [f64] {
        &mut self.data[s.range()]
    }

    #[inline]
    pub fn add_at(&mut self, s: Span, vals: &[f64]) {
        debug_assert_eq!(s.len, vals.len());
        let dst = &mut self.data[s.range()];
        for i in 0..vals.len() {
            dst[i] += vals[i];
        }
    }

    #[inline]
    pub fn add_scalar(&mut self, s: Span, idx: usize, val: f64) {
        self.data[s.start + idx] += val;
    }

    pub fn add_all(&mut self, other: &Theta, scale: f64) {
        assert_eq!(self.data.len(), other.data.len());
        for i in 0..self.data.len() {
            self.data[i] += scale * other.data[i];
        }
    }

    pub fn grad_norm(&self) -> f64 {
        let mut sq = 0.0;
        for &v in &self.data {
            sq += v * v;
        }
        sq.sqrt()
    }

    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }

    /// Initialisation canonique conforme au §4.2.
    pub fn init_canonical(arch: ArchDims, rng: &mut Rng) -> Self {
        let mut th = Self::zeros(arch);
        let d = arch.d;
        let dh = arch.d_h;
        let d_ff = 4 * dh;
        let dr = arch.d_r_pool;
        let dr_abs = arch.d_r_abs;
        let dv = arch.d_v;
        let dles = arch.d_les;
        let dpos = arch.d_pos;
        let drb = arch.d_rb;
        let d_psi = arch.d_psi();

        fn xavier(data: &mut [f64], s: Span, fan_in: usize, fan_out: usize, scale: f64, rng: &mut Rng) {
            let lim = scale * (6.0 / (fan_in + fan_out) as f64).sqrt();
            for v in &mut data[s.range()] {
                *v = rng.uniform(-lim, lim);
            }
        }
        fn fill(data: &mut [f64], s: Span, val: f64) {
            data[s.range()].fill(val);
        }
        fn init_mha(data: &mut [f64], m: MhaSpan, dh: usize, rng: &mut Rng) {
            xavier(data, m.w_q, dh, dh, 1.0, rng);
            xavier(data, m.w_k, dh, dh, 1.0, rng);
            xavier(data, m.w_v, dh, dh, 1.0, rng);
            xavier(data, m.w_o, dh, dh, 1.0, rng);
        }
        fn init_ffn(data: &mut [f64], f: FfnSpan, dh: usize, d_ff: usize, rng: &mut Rng) {
            xavier(data, f.w_1, dh, d_ff, 1.0, rng);
            xavier(data, f.w_2, d_ff, dh, 1.0, rng);
        }
        fn init_log_freqs(data: &mut [f64], s: Span) {
            let n = s.len;
            let lo = (std::f64::consts::PI / 64.0).ln();
            let hi = std::f64::consts::PI.ln();
            for i in 0..n {
                let frac = if n > 1 { (i as f64) / ((n - 1) as f64) } else { 0.5 };
                data[s.start + i] = (lo + frac * (hi - lo)).exp();
            }
        }

        // 1. Theta_G (§4.2)
        xavier(&mut th.data, th.off.w_gr, dh, 1, 1.0, rng);
        xavier(&mut th.data, th.off.w_gc, dh, 1, 1.0, rng);
        fill(&mut th.data, th.off.b_gr, 2.0);
        fill(&mut th.data, th.off.b_gc, 2.0);
        fill(&mut th.data, th.off.alpha_gr_tilde, 0.55);
        fill(&mut th.data, th.off.alpha_gc_tilde, 0.55);

        // 2. Theta_H
        xavier(&mut th.data, th.off.w_in, arch.d_feat(), dh, 1.0, rng);
        for layer in &th.off.enc_layers {
            init_mha(&mut th.data, layer.mha, dh, rng);
            fill(&mut th.data, layer.gamma_1, 1.0);
            init_ffn(&mut th.data, layer.ffn, dh, d_ff, rng);
            fill(&mut th.data, layer.gamma_2, 1.0);
            for hb in &layer.heads {
                fill(&mut th.data, hb.lambda_g, 1.0);
                fill(&mut th.data, hb.lambda_1, 0.5);
                xavier(&mut th.data, hb.psi_w1, arch.d_rel_pos_in(), drb, 1.0, rng);
                xavier(&mut th.data, hb.psi_w2, drb, 1, 1.0, rng);
            }
        }
        xavier(&mut th.data, th.off.q_hyp, arch.k_h, dh, 1.0, rng);
        xavier(&mut th.data, th.off.w_les, dles, dh, 1.0, rng);
        for rl in &th.off.ref_layers {
            init_mha(&mut th.data, rl.mha_cross, dh, rng);
            fill(&mut th.data, rl.gamma_r1, 1.0);
            init_mha(&mut th.data, rl.mha_self, dh, rng);
            fill(&mut th.data, rl.gamma_r2, 1.0);
        }
        init_ffn(&mut th.data, th.off.ffn_h, dh, d_ff, rng);
        fill(&mut th.data, th.off.gamma_h, 1.0);

        // 3. Theta_Pi
        init_log_freqs(&mut th.data, th.off.omega_r);
        init_log_freqs(&mut th.data, th.off.omega_c);
        let _ = dpos;
        xavier(&mut th.data, th.off.w_sl, arch.d_slot_feat(), dh, 1.0, rng);
        xavier(&mut th.data, th.off.w_cn, arch.d_slot_feat(), dh, 1.0, rng);
        xavier(&mut th.data, th.off.w_hl, dh, dh, 1.0, rng);
        xavier(&mut th.data, th.off.w_hc, dh, dh, 1.0, rng);
        init_mha(&mut th.data, th.off.mha_proj_r, dh, rng);
        fill(&mut th.data, th.off.gamma_r, 1.0);
        xavier(&mut th.data, th.off.w_sr, dh, 1, 1.0, rng);
        fill(&mut th.data, th.off.b_sr, -2.0);
        xavier(&mut th.data, th.off.w_init, dh, d, 1.0, rng);
        for pm in &th.off.pi_modes {
            xavier(&mut th.data, pm.w_fq_pos, dh, dh, 1.0, rng);
            xavier(&mut th.data, pm.w_fk_pos, dh, dh, 1.0, rng);
            xavier(&mut th.data, pm.w_fq_neg, dh, dh, 1.0, rng);
            xavier(&mut th.data, pm.w_fk_neg, dh, dh, 1.0, rng);
            xavier(&mut th.data, pm.w_alpha, dh, 3, 1.0, rng);
            xavier(&mut th.data, pm.w_pi_f, 4, dh, 1.0, rng);
        }
        init_mha(&mut th.data, th.off.mha_proj_c, dh, rng);
        fill(&mut th.data, th.off.gamma_c1, 1.0);
        init_mha(&mut th.data, th.off.mha_cau_c, dh, rng);
        fill(&mut th.data, th.off.gamma_c2, 1.0);
        xavier(&mut th.data, th.off.w_cq, dh, dh, 1.0, rng);
        xavier(&mut th.data, th.off.w_ck, dh, dh, 1.0, rng);
        xavier(&mut th.data, th.off.w_st, dh, 1, 1.0, rng);
        fill(&mut th.data, th.off.b_st, -2.0);
        xavier(&mut th.data, th.off.w_qr, dh, dh, 1.0, rng);
        xavier(&mut th.data, th.off.w_qc, dh, dh, 1.0, rng);

        // 4. Theta_Rec (§4.2 : b_f=+2, b_i=-2, portes x0.1)
        for rm in &th.off.rec_modes {
            xavier(&mut th.data, rm.w_ctx, d, d, 1.0, rng);
            xavier(&mut th.data, rm.w_gamma, d, d, 0.1, rng);
        }
        xavier(&mut th.data, th.off.w_z, d, d, 1.0, rng);
        xavier(&mut th.data, th.off.w_f, d, d, 0.1, rng);
        fill(&mut th.data, th.off.b_f, 2.0);
        xavier(&mut th.data, th.off.w_i, d, d, 0.1, rng);
        fill(&mut th.data, th.off.b_i, -2.0);
        xavier(&mut th.data, th.off.w_u, d, d, 0.1, rng);
        xavier(&mut th.data, th.off.w_q, d, 1, 1.0, rng);

        // 5. Theta_R
        xavier(&mut th.data, th.off.w_r1, arch.d_rel_feat(), dr, 1.0, rng);
        xavier(&mut th.data, th.off.w_r2, dr, dr, 1.0, rng);
        xavier(&mut th.data, th.off.w_r0_out, d_psi, dr_abs, 1.0, rng);
        xavier(&mut th.data, th.off.w_r1_out, d_psi, dr_abs, 1.0, rng);
        xavier(&mut th.data, th.off.w_r2_out, dr_abs, dr_abs, 1.0, rng);
        fill(&mut th.data, th.off.gamma_r_norm, 1.0);

        // 6. Theta_V
        xavier(&mut th.data, th.off.w_v1, arch.d_z_critic(), dv, 1.0, rng);
        xavier(&mut th.data, th.off.w_v2, dv, 1, 1.0, rng);

        // 7. Theta_ReAbd
        xavier(&mut th.data, th.off.w_les1, arch.d_diag(), dles, 1.0, rng);
        xavier(&mut th.data, th.off.w_les2, dles, dles, 1.0, rng);

        th
    }
}

/// Artefact modèle complet chargé depuis / écrit vers out/sharp.phis.
#[derive(Clone, Debug)]
pub struct ModelFile {
    pub dtype_code: u32,
    pub inf: InfHparams,
    pub ram: RamLayout,
    pub theta: Theta,
}

impl ModelFile {
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        self.theta.arch.validate()?;
        self.inf.validate()?;
        self.ram.validate(self.dtype_code)?;
        let n_theta = self.theta.arch.n_theta();
        if self.theta.data.len() as u64 != n_theta {
            return Err("incohérence n_theta lors de la sauvegarde".into());
        }
        let elem_bytes = match self.dtype_code {
            DTYPE_F32 => 4u64,
            DTYPE_F64 => 8u64,
            _ => return Err("dtype_code invalide".into()),
        };
        let payload_bytes = n_theta * elem_bytes;
        let mut buf = Vec::with_capacity((HEADER_BYTES as usize) + (payload_bytes as usize) + 32);

        // En-tête 192 octets exact (§4.5A)
        buf.extend_from_slice(&MAGIC_BYTES);
        buf.extend_from_slice(&HEADER_BYTES.to_le_bytes());
        buf.extend_from_slice(&self.dtype_code.to_le_bytes());
        buf.extend_from_slice(&SYM_GROUP_SA.to_le_bytes());
        buf.extend_from_slice(&(ALPHABET_SIZE as u32).to_le_bytes());
        for v in self.theta.arch.to_u32_array() {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.inf.to_f32_array() {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.push(self.ram.beta_elem_bin);
        buf.push(self.ram.beta_elem_flt);
        buf.push(self.ram.beta_elem_idx);
        buf.push(self.ram.flags);
        buf.extend_from_slice(&n_theta.to_le_bytes());
        buf.extend_from_slice(&payload_bytes.to_le_bytes());
        buf.extend_from_slice(&[0u8; 32]);
        debug_assert_eq!(buf.len(), HEADER_BYTES as usize);

        // Payload C-contigu
        match self.dtype_code {
            DTYPE_F32 => {
                for &v in &self.theta.data {
                    let f = v as f32;
                    if !f.is_finite() {
                        return Err("scalaire non fini (NaN/Inf) lors de l'export f32".into());
                    }
                    buf.extend_from_slice(&f.to_le_bytes());
                }
            }
            DTYPE_F64 => {
                for &v in &self.theta.data {
                    if !v.is_finite() {
                        return Err("scalaire non fini (NaN/Inf) lors de l'export f64".into());
                    }
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => unreachable!(),
        }

        let digest = Sha256::digest(&buf);
        buf.extend_from_slice(&digest);

        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
        let mut f = File::create(path).map_err(|e| format!("create: {e}"))?;
        f.write_all(&buf).map_err(|e| format!("write: {e}"))?;
        Ok(())
    }

    /// Chargement en lecture seule avec les 8 règles strictes de validation (§4.5C + M2).
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| format!("read: {e}"))?;

        if buf.len() < (HEADER_BYTES as usize) + 32 {
            return Err("fichier sharp.phis tronqué".into());
        }
        // Règle 1 : magic + version
        if buf[0..8] != MAGIC_BYTES {
            return Err("magic/version sharp.phis invalide".into());
        }
        // Règle 2 : header_bytes & reserved_zero
        let hdr_bytes = read_u32(&buf, 8);
        if hdr_bytes != HEADER_BYTES {
            return Err(format!("header_bytes invalide: {hdr_bytes}"));
        }
        if buf[160..192].iter().any(|&b| b != 0) {
            return Err("reserved_zero non nul".into());
        }
        // Règle 3 : codes, alphabet, arch_dims, inf_hparams, ram_layout
        let dtype_code = read_u32(&buf, 12);
        let elem_bytes = match dtype_code {
            DTYPE_F32 => 4u64,
            DTYPE_F64 => 8u64,
            _ => return Err(format!("dtype_code invalide: {dtype_code}")),
        };
        let sym_group = read_u32(&buf, 16);
        if sym_group != SYM_GROUP_SA {
            return Err(format!("sym_group_code non canonique: {sym_group}"));
        }
        let alpha = read_u32(&buf, 20);
        if alpha as usize != ALPHABET_SIZE {
            return Err(format!("alphabet_size invalide: {alpha}"));
        }
        let mut ad = [0u32; 16];
        for (i, slot) in ad.iter_mut().enumerate() {
            *slot = read_u32(&buf, 24 + i * 4);
        }
        let arch = ArchDims::from_u32_array(ad);
        arch.validate()?;

        let mut ih = [0f32; 13];
        for (i, slot) in ih.iter_mut().enumerate() {
            *slot = f32::from_le_bytes([
                buf[88 + i * 4],
                buf[89 + i * 4],
                buf[90 + i * 4],
                buf[91 + i * 4],
            ]);
        }
        let inf = InfHparams::from_f32_array(ih);
        inf.validate()?;

        let ram = RamLayout {
            beta_elem_bin: buf[140],
            beta_elem_flt: buf[141],
            beta_elem_idx: buf[142],
            flags: buf[143],
        };
        ram.validate(dtype_code)?;

        // Règle 4 : n_theta
        let n_theta = read_u64(&buf, 144);
        let expected_n = arch.n_theta();
        if n_theta != expected_n {
            return Err(format!("n_theta invalide: {n_theta} != {expected_n}"));
        }
        // Règle 5 : payload_bytes et longueur fichier exacte
        let payload_bytes = read_u64(&buf, 152);
        let expected_payload = n_theta
            .checked_mul(elem_bytes)
            .ok_or_else(|| "overflow payload_bytes".to_string())?;
        if payload_bytes != expected_payload {
            return Err(format!("payload_bytes invalide: {payload_bytes} != {expected_payload}"));
        }
        let expected_total = (HEADER_BYTES as u64)
            .checked_add(payload_bytes)
            .and_then(|x| x.checked_add(32))
            .ok_or_else(|| "overflow taille fichier".to_string())?;
        if buf.len() as u64 != expected_total {
            return Err(format!("taille fichier invalide: {} != {expected_total}", buf.len()));
        }
        // Règle 6 : SHA-256
        let signed_len = (HEADER_BYTES as usize) + (payload_bytes as usize);
        let actual_digest = Sha256::digest(&buf[..signed_len]);
        if actual_digest[..] != buf[signed_len..signed_len + 32] {
            return Err("échec vérification SHA-256".into());
        }
        // Règle 7 : lecture + finitude stricte
        let mut theta = Theta::zeros(arch);
        let off = HEADER_BYTES as usize;
        match dtype_code {
            DTYPE_F32 => {
                for i in 0..theta.data.len() {
                    let p = off + i * 4;
                    let val = f32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);
                    if !val.is_finite() {
                        return Err(format!("NaN/Inf détecté au scalaire {i}"));
                    }
                    theta.data[i] = val as f64;
                }
            }
            DTYPE_F64 => {
                for i in 0..theta.data.len() {
                    let p = off + i * 8;
                    let val = f64::from_le_bytes([
                        buf[p], buf[p + 1], buf[p + 2], buf[p + 3],
                        buf[p + 4], buf[p + 5], buf[p + 6], buf[p + 7],
                    ]);
                    if !val.is_finite() {
                        return Err(format!("NaN/Inf détecté au scalaire {i}"));
                    }
                    theta.data[i] = val;
                }
            }
            _ => unreachable!(),
        }
        Ok(Self {
            dtype_code,
            inf,
            ram,
            theta,
        })
    }
}

#[inline]
fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off], buf[off + 1], buf[off + 2], buf[off + 3],
        buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7],
    ])
}

/// Optimiseur AdamW plat (§4.7 : weight decay sur matrices uniquement, clipping L2 global).
#[derive(Clone, Debug)]
pub struct AdamW {
    pub m: Vec<f64>,
    pub v: Vec<f64>,
    pub step_idx: u64,
}

impl AdamW {
    pub fn new(n_theta: usize) -> Self {
        Self {
            m: vec![0.0; n_theta],
            v: vec![0.0; n_theta],
            step_idx: 0,
        }
    }

    pub fn step(
        &mut self,
        theta: &mut Theta,
        grad: &Theta,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps_opt: f64,
        weight_decay: f64,
        g_clip: f64,
    ) -> f64 {
        let gnorm = grad.grad_norm();
        if !gnorm.is_finite() {
            return f64::NAN;
        }
        let scale = if g_clip > 0.0 && gnorm > g_clip {
            g_clip / gnorm
        } else {
            1.0
        };
        self.step_idx += 1;
        let t = self.step_idx as f64;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);
        let inv_bc1 = 1.0 / bc1;
        let inv_bc2 = 1.0 / bc2;

        for i in 0..theta.data.len() {
            let g = grad.data[i] * scale;
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m[i] * inv_bc1;
            let v_hat = self.v[i] * inv_bc2;
            let mut p = theta.data[i];
            if theta.weight_mask[i] {
                p *= 1.0 - lr * weight_decay;
            }
            p -= lr * m_hat / (v_hat.sqrt() + eps_opt);
            theta.data[i] = p;
        }
        gnorm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theta_size_and_phis_roundtrip() {
        let arch = ArchDims::reference();
        let mut rng = Rng::from_seed(7);
        let th = Theta::init_canonical(arch, &mut rng);
        assert_eq!(th.data.len(), 376_331);
        assert!(th.all_finite());

        let mf = ModelFile {
            dtype_code: DTYPE_F32,
            inf: InfHparams::reference(),
            ram: RamLayout::reference_f32(),
            theta: th,
        };
        let tmp = std::env::temp_dir().join("phisharp_p1_test.phis");
        mf.save(&tmp).unwrap();
        let meta = std::fs::metadata(&tmp).unwrap();
        assert_eq!(meta.len(), 1_505_548);
        let loaded = ModelFile::load(&tmp).unwrap();
        assert_eq!(loaded.theta.data.len(), 376_331);
        assert!((loaded.theta.data[0] - mf.theta.data[0]).abs() < 1e-6);

        // Corruption SHA-256 détectée
        let mut raw = std::fs::read(&tmp).unwrap();
        raw[200] ^= 0x01;
        std::fs::write(&tmp, &raw).unwrap();
        assert!(ModelFile::load(&tmp).is_err());
        let _ = std::fs::remove_file(&tmp);
    }
}