use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use crate::primitives::Rng;

pub const MAGIC: &[u8; 8] = b"PHSHARP1";
pub const FORMAT_VERSION: u32 = 5;

pub const IN_DIM: usize = 16;
pub const D_H: usize = 24;
pub const D_ATT: usize = 12;
pub const D_S_HID: usize = 32;
pub const D_S: usize = 16;
pub const D_SC: usize = 40;
pub const D_ROLE: usize = 16;

pub const STRUCT_DIM: usize = 28;
pub const BND_DIM: usize = 2 * D_H + 5;
pub const ROLE_DIM: usize = 19;
pub const FLD_DIM: usize = 8;
pub const QRY_DIM: usize = 11;
pub const FEAT_DIM: usize = 27;

pub const N_ITER: usize = 4;
pub const N_BM: usize = 3;
pub const N_MOLD: usize = 3;
pub const N_DIFF: usize = 4;
pub const K_LIN: usize = 6;
pub const T_DENSE_MAX: usize = 384;
pub const GRU_CAT_DIM: usize = 6 * D_H;

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub fn d_softplus(x: f32) -> f32 {
    sigmoid(x)
}

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Clone)]
pub struct LnCache {
    pub x_hat: Vec<f32>,
    pub inv_std: f32,
}

pub fn layer_norm_forward(x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32]) -> LnCache {
    let d = x.len();
    let df = d as f32;
    let mean = x.iter().sum::<f32>() / df;
    let mut var = 0.0f32;
    for &xi in x {
        let diff = xi - mean;
        var += diff * diff;
    }
    var /= df;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    let mut x_hat = vec![0.0f32; d];
    for i in 0..d {
        let xh = (x[i] - mean) * inv_std;
        x_hat[i] = xh;
        out[i] = gamma[i] * xh + beta[i];
    }
    LnCache { x_hat, inv_std }
}

pub fn layer_norm_backward(
    d_out: &[f32],
    cache: &LnCache,
    gamma: &[f32],
    d_x: &mut [f32],
    d_gamma: &mut [f32],
    d_beta: &mut [f32],
) {
    let d = d_out.len();
    let df = d as f32;
    let mut sum_dxh = 0.0f32;
    let mut sum_dxh_xh = 0.0f32;
    for i in 0..d {
        d_gamma[i] += d_out[i] * cache.x_hat[i];
        d_beta[i] += d_out[i];
        let dxh = d_out[i] * gamma[i];
        sum_dxh += dxh;
        sum_dxh_xh += dxh * cache.x_hat[i];
    }
    let scale = cache.inv_std / df;
    for i in 0..d {
        let dxh = d_out[i] * gamma[i];
        d_x[i] += scale * (df * dxh - sum_dxh - cache.x_hat[i] * sum_dxh_xh);
    }
}

#[derive(Clone, Debug)]
pub struct PhisharpModel {
    // GRU sur bisimulation position + egalite
    pub w_in: Vec<f32>,
    pub b_in: Vec<f32>,
    pub w_u: Vec<f32>,
    pub b_u: Vec<f32>,
    pub w_r: Vec<f32>,
    pub b_r: Vec<f32>,
    pub w_h: Vec<f32>,
    pub b_h: Vec<f32>,
    pub ln_gamma: Vec<f32>,
    pub ln_beta: Vec<f32>,

    // Memoire de travail matricielle dense
    pub bm_w: Vec<f32>,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub att_scale: Vec<f32>,
    pub lambda_b: Vec<f32>,

    // Dynamique de projection generative Mold
    pub mold_p_w: Vec<f32>,

    // Tete de frontieres multi-role [rec, fld, wrd]
    pub w_bnd: Vec<f32>,
    pub b_bnd: Vec<f32>,

    // Classifieurs connexionistes de roles de classes (delimiteurs emergents)
    pub w_role1: Vec<f32>,
    pub b_role1: Vec<f32>,
    pub w_role2: Vec<f32>,
    pub b_role2: Vec<f32>,
    pub w_fld: Vec<f32>,
    pub b_fld: Vec<f32>,

    // Encodeur structurel meta-relationnel (2 couches -> cause/effet)
    pub w_s1: Vec<f32>,
    pub b_s1: Vec<f32>,
    pub w_s2: Vec<f32>,
    pub b_s2: Vec<f32>,
    pub w_cause: Vec<f32>,
    pub b_cause: Vec<f32>,
    pub w_eff: Vec<f32>,
    pub b_eff: Vec<f32>,

    // Diffusion bipartite differentielle O(|E|)
    pub diff_eta: Vec<f32>,
    pub diff_idf_exp: Vec<f32>,
    pub diff_head_w: Vec<f32>,
    pub diff_hop_head_w: Vec<f32>,
    pub diff_head_sym_w: Vec<f32>,
    pub diff_bg_beta: Vec<f32>,
    pub diff_damp_thr: Vec<f32>,
    pub diff_ab_thr: Vec<f32>,
    pub diff_conv_gain: Vec<f32>,

    // Attention de requete
    pub w_qry: Vec<f32>,
    pub b_qry: Vec<f32>,

    // Scoreur final d'abduction
    pub w_sc1: Vec<f32>,
    pub b_sc1: Vec<f32>,
    pub w_sc2: Vec<f32>,
    pub b_sc2: Vec<f32>,
}

impl PhisharpModel {
    pub fn zeros() -> Self {
        Self {
            w_in: vec![0.0; D_H * IN_DIM],
            b_in: vec![0.0; D_H],
            w_u: vec![0.0; D_H * GRU_CAT_DIM],
            b_u: vec![0.0; D_H],
            w_r: vec![0.0; D_H * GRU_CAT_DIM],
            b_r: vec![0.0; D_H],
            w_h: vec![0.0; D_H * GRU_CAT_DIM],
            b_h: vec![0.0; D_H],
            ln_gamma: vec![0.0; D_H],
            ln_beta: vec![0.0; D_H],

            bm_w: vec![0.0; 8],
            w_q: vec![0.0; D_ATT * D_H],
            w_k: vec![0.0; D_ATT * D_H],
            att_scale: vec![0.0; 2],
            lambda_b: vec![0.0; 1],

            mold_p_w: vec![0.0; 4],

            w_bnd: vec![0.0; 3 * BND_DIM],
            b_bnd: vec![0.0; 3],

            w_role1: vec![0.0; D_ROLE * ROLE_DIM],
            b_role1: vec![0.0; D_ROLE],
            w_role2: vec![0.0; 3 * D_ROLE],
            b_role2: vec![0.0; 3],
            w_fld: vec![0.0; FLD_DIM],
            b_fld: vec![0.0; 1],

            w_s1: vec![0.0; D_S_HID * STRUCT_DIM],
            b_s1: vec![0.0; D_S_HID],
            w_s2: vec![0.0; D_S * D_S_HID],
            b_s2: vec![0.0; D_S],
            w_cause: vec![0.0; D_S * D_S],
            b_cause: vec![0.0; D_S],
            w_eff: vec![0.0; D_S * D_S],
            b_eff: vec![0.0; D_S],

            diff_eta: vec![0.0; N_DIFF - 1],
            diff_idf_exp: vec![0.0; 1],
            diff_head_w: vec![0.0; 1],
            diff_hop_head_w: vec![0.0; 1],
            diff_head_sym_w: vec![0.0; 1],
            diff_bg_beta: vec![0.0; 1],
            diff_damp_thr: vec![0.0; 1],
            diff_ab_thr: vec![0.0; 1],
            diff_conv_gain: vec![0.0; 1],

            w_qry: vec![0.0; QRY_DIM],
            b_qry: vec![0.0; 1],

            w_sc1: vec![0.0; D_SC * FEAT_DIM],
            b_sc1: vec![0.0; D_SC],
            w_sc2: vec![0.0; D_SC],
            b_sc2: vec![0.0; 1],
        }
    }

    pub fn init_random(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut m = Self::zeros();
        let init_xavier = |dst: &mut [f32], fan_in: usize, fan_out: usize, rng: &mut Rng| {
            let scale = (2.0 / ((fan_in + fan_out) as f32)).sqrt();
            for v in dst.iter_mut() {
                *v = rng.next_normal() * scale;
            }
        };

        init_xavier(&mut m.w_in, IN_DIM, D_H, &mut rng);
        init_xavier(&mut m.w_u, GRU_CAT_DIM, D_H, &mut rng);
        init_xavier(&mut m.w_r, GRU_CAT_DIM, D_H, &mut rng);
        init_xavier(&mut m.w_h, GRU_CAT_DIM, D_H, &mut rng);
        for v in &mut m.b_u {
            *v = -0.35;
        }
        for v in &mut m.ln_gamma {
            *v = 1.0;
        }

        m.bm_w
            .copy_from_slice(&[0.8, 0.3, 0.4, 0.4, 1.8, 1.8, -0.6, -2.0]);
        init_xavier(&mut m.w_q, D_H, D_ATT, &mut rng);
        init_xavier(&mut m.w_k, D_H, D_ATT, &mut rng);
        m.att_scale.copy_from_slice(&[1.0, 0.0]);
        m.lambda_b[0] = 0.8;

        m.mold_p_w.copy_from_slice(&[0.6, 1.8, 1.8, -2.0]);

        init_xavier(&mut m.w_bnd, BND_DIM, 3, &mut rng);
        m.b_bnd.copy_from_slice(&[-0.6, -0.6, -0.4]);

        init_xavier(&mut m.w_role1, ROLE_DIM, D_ROLE, &mut rng);
        init_xavier(&mut m.w_role2, D_ROLE, 3, &mut rng);
        m.b_role2.copy_from_slice(&[1.0, -0.8, -0.8]);
        init_xavier(&mut m.w_fld, FLD_DIM, 1, &mut rng);
        m.b_fld[0] = -1.2;

        init_xavier(&mut m.w_s1, STRUCT_DIM, D_S_HID, &mut rng);
        init_xavier(&mut m.w_s2, D_S_HID, D_S, &mut rng);
        init_xavier(&mut m.w_cause, D_S, D_S, &mut rng);
        init_xavier(&mut m.w_eff, D_S, D_S, &mut rng);
        for i in 0..D_S {
            m.w_cause[i * D_S + i] += 0.6;
            m.w_eff[i * D_S + i] += 0.6;
        }

        // Diffusion bipartite: IDF sharp, body->head actif, co-citation de tetes attenuee
        m.diff_eta.copy_from_slice(&[1.8, 1.5, 1.2]);
        m.diff_idf_exp[0] = 2.2;      // idf_exp = 0.5 + softplus(2.2) ~= 2.8
        m.diff_head_w[0] = 2.4;       // hw ~= 2.5
        m.diff_hop_head_w[0] = 1.4;   // hs_gate ~= 0.80 (chaines directionnelles corps->tete)
        m.diff_head_sym_w[0] = -1.2;  // sp ~= 0.23
        m.diff_bg_beta[0] = 0.0;      // beta ~= 0.69
        m.diff_damp_thr[0] = 0.4;     // damp_thr ~= 0.60
        m.diff_ab_thr[0] = 0.2;       // ab_thr ~= 0.55
        m.diff_conv_gain[0] = 4.5;    // conv_gain ~= 5.5

        init_xavier(&mut m.w_qry, QRY_DIM, 1, &mut rng);
        m.b_qry[0] = 0.0;

        init_xavier(&mut m.w_sc1, FEAT_DIM, D_SC, &mut rng);
        init_xavier(&mut m.w_sc2, D_SC, 1, &mut rng);
        m
    }

    pub fn zero_out(&mut self) {
        self.visit_mut(|s| s.fill(0.0));
    }

    pub fn param_count(&self) -> usize {
        let mut n = 0usize;
        self.visit(|s| n += s.len());
        n
    }

    pub fn weight_decay_mask(&self) -> Vec<bool> {
        let mut mask = Vec::with_capacity(self.param_count());
        let mut push = |len: usize, decay: bool| {
            mask.resize(mask.len() + len, decay);
        };
        push(self.w_in.len(), true);
        push(self.b_in.len(), false);
        push(self.w_u.len(), true);
        push(self.b_u.len(), false);
        push(self.w_r.len(), true);
        push(self.b_r.len(), false);
        push(self.w_h.len(), true);
        push(self.b_h.len(), false);
        push(self.ln_gamma.len(), false);
        push(self.ln_beta.len(), false);
        push(self.bm_w.len(), true);
        push(self.w_q.len(), true);
        push(self.w_k.len(), true);
        push(self.att_scale.len(), false);
        push(self.lambda_b.len(), false);
        push(self.mold_p_w.len(), true);
        push(self.w_bnd.len(), true);
        push(self.b_bnd.len(), false);
        push(self.w_role1.len(), true);
        push(self.b_role1.len(), false);
        push(self.w_role2.len(), true);
        push(self.b_role2.len(), false);
        push(self.w_fld.len(), true);
        push(self.b_fld.len(), false);
        push(self.w_s1.len(), true);
        push(self.b_s1.len(), false);
        push(self.w_s2.len(), true);
        push(self.b_s2.len(), false);
        push(self.w_cause.len(), true);
        push(self.b_cause.len(), false);
        push(self.w_eff.len(), true);
        push(self.b_eff.len(), false);
        push(self.diff_eta.len(), false);
        push(self.diff_idf_exp.len(), false);
        push(self.diff_head_w.len(), false);
        push(self.diff_hop_head_w.len(), false);
        push(self.diff_head_sym_w.len(), false);
        push(self.diff_bg_beta.len(), false);
        push(self.diff_damp_thr.len(), false);
        push(self.diff_ab_thr.len(), false);
        push(self.diff_conv_gain.len(), false);
        push(self.w_qry.len(), true);
        push(self.b_qry.len(), false);
        push(self.w_sc1.len(), true);
        push(self.b_sc1.len(), false);
        push(self.w_sc2.len(), true);
        push(self.b_sc2.len(), false);
        mask
    }

    pub fn visit(&self, mut f: impl FnMut(&[f32])) {
        f(&self.w_in);
        f(&self.b_in);
        f(&self.w_u);
        f(&self.b_u);
        f(&self.w_r);
        f(&self.b_r);
        f(&self.w_h);
        f(&self.b_h);
        f(&self.ln_gamma);
        f(&self.ln_beta);
        f(&self.bm_w);
        f(&self.w_q);
        f(&self.w_k);
        f(&self.att_scale);
        f(&self.lambda_b);
        f(&self.mold_p_w);
        f(&self.w_bnd);
        f(&self.b_bnd);
        f(&self.w_role1);
        f(&self.b_role1);
        f(&self.w_role2);
        f(&self.b_role2);
        f(&self.w_fld);
        f(&self.b_fld);
        f(&self.w_s1);
        f(&self.b_s1);
        f(&self.w_s2);
        f(&self.b_s2);
        f(&self.w_cause);
        f(&self.b_cause);
        f(&self.w_eff);
        f(&self.b_eff);
        f(&self.diff_eta);
        f(&self.diff_idf_exp);
        f(&self.diff_head_w);
        f(&self.diff_hop_head_w);
        f(&self.diff_head_sym_w);
        f(&self.diff_bg_beta);
        f(&self.diff_damp_thr);
        f(&self.diff_ab_thr);
        f(&self.diff_conv_gain);
        f(&self.w_qry);
        f(&self.b_qry);
        f(&self.w_sc1);
        f(&self.b_sc1);
        f(&self.w_sc2);
        f(&self.b_sc2);
    }

    pub fn visit_mut(&mut self, mut f: impl FnMut(&mut [f32])) {
        f(&mut self.w_in);
        f(&mut self.b_in);
        f(&mut self.w_u);
        f(&mut self.b_u);
        f(&mut self.w_r);
        f(&mut self.b_r);
        f(&mut self.w_h);
        f(&mut self.b_h);
        f(&mut self.ln_gamma);
        f(&mut self.ln_beta);
        f(&mut self.bm_w);
        f(&mut self.w_q);
        f(&mut self.w_k);
        f(&mut self.att_scale);
        f(&mut self.lambda_b);
        f(&mut self.mold_p_w);
        f(&mut self.w_bnd);
        f(&mut self.b_bnd);
        f(&mut self.w_role1);
        f(&mut self.b_role1);
        f(&mut self.w_role2);
        f(&mut self.b_role2);
        f(&mut self.w_fld);
        f(&mut self.b_fld);
        f(&mut self.w_s1);
        f(&mut self.b_s1);
        f(&mut self.w_s2);
        f(&mut self.b_s2);
        f(&mut self.w_cause);
        f(&mut self.b_cause);
        f(&mut self.w_eff);
        f(&mut self.b_eff);
        f(&mut self.diff_eta);
        f(&mut self.diff_idf_exp);
        f(&mut self.diff_head_w);
        f(&mut self.diff_hop_head_w);
        f(&mut self.diff_head_sym_w);
        f(&mut self.diff_bg_beta);
        f(&mut self.diff_damp_thr);
        f(&mut self.diff_ab_thr);
        f(&mut self.diff_conv_gain);
        f(&mut self.w_qry);
        f(&mut self.b_qry);
        f(&mut self.w_sc1);
        f(&mut self.b_sc1);
        f(&mut self.w_sc2);
        f(&mut self.b_sc2);
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.param_count());
        self.visit(|s| out.extend_from_slice(s));
        out
    }

    pub fn from_flat(&mut self, data: &[f32]) -> Result<(), String> {
        let expected = self.param_count();
        if data.len() != expected {
            return Err(format!(
                "nombre de parametres invalide: recu {}, attendu {}",
                data.len(),
                expected
            ));
        }
        let mut offset = 0usize;
        self.visit_mut(|s| {
            let n = s.len();
            s.copy_from_slice(&data[offset..offset + n]);
            offset += n;
        });
        Ok(())
    }

    fn header_dims() -> [u32; 16] {
        [
            IN_DIM as u32,
            D_H as u32,
            D_ATT as u32,
            D_S_HID as u32,
            D_S as u32,
            D_SC as u32,
            D_ROLE as u32,
            STRUCT_DIM as u32,
            BND_DIM as u32,
            ROLE_DIM as u32,
            FLD_DIM as u32,
            QRY_DIM as u32,
            FEAT_DIM as u32,
            N_ITER as u32,
            N_BM as u32,
            N_DIFF as u32,
        ]
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("creation du dossier '{}' impossible: {e}", parent.display())
                })?;
            }
        }
        let flat = self.to_flat();
        let mut buf = Vec::with_capacity(8 + 4 + 16 * 4 + 4 + flat.len() * 4 + 8);
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        for d in Self::header_dims() {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(flat.len() as u32).to_le_bytes());
        for &w in &flat {
            if !w.is_finite() {
                return Err("poids non fini detecte lors de la sauvegarde".to_string());
            }
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let checksum = fnv1a64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        let mut file = File::create(path)
            .map_err(|e| format!("impossible de creer '{}': {e}", path.display()))?;
        file.write_all(&buf)
            .map_err(|e| format!("ecriture dans '{}' impossible: {e}", path.display()))?;
        file.flush()
            .map_err(|e| format!("flush de '{}' impossible: {e}", path.display()))?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| {
            format!(
                "impossible d'ouvrir '{}': {e} (lancez d'abord 'phisharp train --out {}')",
                path.display(),
                path.display()
            )
        })?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)
            .map_err(|e| format!("lecture de '{}' impossible: {e}", path.display()))?;
        let min_size = 8 + 4 + 16 * 4 + 4 + 8;
        if buf.len() < min_size {
            return Err("fichier modele tronque".to_string());
        }
        let payload = &buf[..buf.len() - 8];
        let stored_sum = u64::from_le_bytes(
            buf[buf.len() - 8..]
                .try_into()
                .map_err(|_| "checksum illisible".to_string())?,
        );
        let computed_sum = fnv1a64(payload);
        if stored_sum != computed_sum {
            return Err("checksum .phis invalide (fichier corrompu)".to_string());
        }
        if &payload[0..8] != MAGIC {
            return Err("magic header invalide (attendu PHSHARP1)".to_string());
        }
        let mut cur = 8usize;
        let read_u32 = |c: &mut usize| -> Result<u32, String> {
            let end = *c + 4;
            if end > payload.len() {
                return Err("en-tete .phis tronque".to_string());
            }
            let val = u32::from_le_bytes(
                payload[*c..end]
                    .try_into()
                    .map_err(|_| "lecture u32 impossible".to_string())?,
            );
            *c = end;
            Ok(val)
        };
        let ver = read_u32(&mut cur)?;
        if ver != FORMAT_VERSION {
            return Err(format!(
                "version .phis incompatible: {ver} (attendu {FORMAT_VERSION}; re-entrainez le modele)"
            ));
        }
        let expected_dims = Self::header_dims();
        for (i, &ed) in expected_dims.iter().enumerate() {
            let got = read_u32(&mut cur)?;
            if got != ed {
                return Err(format!(
                    "dimension modele incompatible a l'index {i}: recu {got}, attendu {ed}"
                ));
            }
        }
        let count = read_u32(&mut cur)? as usize;
        let rem = payload.len() - cur;
        if rem != count * 4 {
            return Err("taille des poids incoherente dans le fichier .phis".to_string());
        }
        let mut flat = Vec::with_capacity(count);
        for _ in 0..count {
            let bits = u32::from_le_bytes(
                payload[cur..cur + 4]
                    .try_into()
                    .map_err(|_| "lecture f32 impossible".to_string())?,
            );
            cur += 4;
            let val = f32::from_bits(bits);
            if !val.is_finite() {
                return Err("poids non fini dans le fichier .phis".to_string());
            }
            flat.push(val);
        }
        let mut model = Self::zeros();
        model.from_flat(&flat)?;
        Ok(model)
    }
}