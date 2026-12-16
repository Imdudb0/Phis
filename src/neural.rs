use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Result as IoResult, Write, Error, ErrorKind};
use std::path::Path;

use crate::autograd::{ParamRef, ParamStore, Tape, TensorData, Var};
use crate::math::Rng;
use crate::memory::ReferentialOps;

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub cap_len: usize,
    pub cap_width: usize,
    pub d_model: usize,
    pub d_cause: usize,
    pub d_state: usize,
    pub reflex_depth: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            cap_len: 48,
            cap_width: 32,
            d_model: 32,
            d_cause: 48,
            d_state: 24,
            reflex_depth: 3,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Linear {
    pub w: ParamRef,
    pub b: ParamRef,
}

impl Linear {
    pub fn new(store: &mut ParamStore, rng: &mut Rng, in_d: usize, out_d: usize, scale: f32) -> Self {
        let std = scale / (in_d.max(1) as f32).sqrt();
        let w_data: Vec<f32> = (0..(in_d * out_d)).map(|_| rng.normal(std)).collect();
        let b_data = vec![0.0; out_d];
        Self {
            w: store.push(in_d, out_d, w_data),
            b: store.push(1, out_d, b_data),
        }
    }

    pub fn apply(&self, tape: &mut Tape, store: &ParamStore, x: Var) -> Var {
        let w = tape.param(store, self.w);
        let b = tape.param(store, self.b);
        let mm = tape.matmul(x, w);
        tape.add(mm, b)
    }
}

pub struct ObsLayer {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub ff1: Linear,
    pub ff2: Linear,
    pub edge_w: ParamRef, // (1, 11)
}

impl ObsLayer {
    pub fn new(store: &mut ParamStore, rng: &mut Rng, d_model: usize) -> Self {
        let ew: Vec<f32> = (0..11).map(|_| rng.normal(0.25)).collect();
        Self {
            q_proj: Linear::new(store, rng, d_model, d_model, 1.0),
            k_proj: Linear::new(store, rng, d_model, d_model, 1.0),
            v_proj: Linear::new(store, rng, d_model, d_model, 1.0),
            ff1: Linear::new(store, rng, d_model, d_model * 2, 1.2),
            ff2: Linear::new(store, rng, d_model * 2, d_model, 0.8),
            edge_w: store.push(1, 11, ew),
        }
    }
}

/// Observateur d'hypothèses réflexif : opère exclusivement sur la structure relationnelle eq (L×L).
pub struct ObsNet {
    pub node_in: Linear,
    pub node_hid: Linear,
    pub layers: Vec<ObsLayer>,
    pub ws_proj: Linear,   // -> cap_width (espace de travail réflexif)
    pub gate_proj: Linear, // -> 1 (porte d'écriture mémoire)
}

impl ObsNet {
    pub fn new(store: &mut ParamStore, rng: &mut Rng, cfg: &ModelConfig) -> Self {
        let d = cfg.d_model;
        Self {
            node_in: Linear::new(store, rng, 12, d, 1.2),
            node_hid: Linear::new(store, rng, d, d, 1.0),
            layers: vec![
                ObsLayer::new(store, rng, d),
                ObsLayer::new(store, rng, d),
            ],
            ws_proj: Linear::new(store, rng, d, cfg.cap_width, 1.0),
            gate_proj: Linear::new(store, rng, d, 1, 1.0),
        }
    }

    /// Observe les hypothèses relationnelles sur `eq` (L×L) et projette l'espace de travail suivant (L×cap_width).
    pub fn forward(
        &self,
        tape: &mut Tape,
        store: &ParamStore,
        eq: Var,
        len: usize,
        d_model: usize,
    ) -> (Var, Var, Var) {
        let lf = len.max(1) as f32;
        let ones_col = tape.input(len, 1, vec![1.0; len]);

        let mut lower_data = vec![0.0f32; len * len];
        let mut anti_data = vec![0.0f32; len * len];
        let mut orig_data = vec![0.0f32; len * len];
        let mut geom_vecs: Vec<Vec<f32>> = vec![vec![0.0f32; len * len]; 8];

        for i in 0..len {
            orig_data[i * len] = 1.0;
            anti_data[i * len + (len - 1 - i)] = 1.0;
            let past_denom = (i + 1) as f32;
            for j in 0..len {
                let idx = i * len + j;
                if j < i {
                    lower_data[idx] = 1.0 / past_denom;
                    geom_vecs[0][idx] = 1.0;
                } else if j > i {
                    geom_vecs[1][idx] = 1.0;
                }
                let dist = i.abs_diff(j) as f32;
                geom_vecs[2][idx] = 1.0 / (dist + 1.0);
                geom_vecs[3][idx] = (-(dist - 1.0).powi(2) / 2.0).exp();
                geom_vecs[4][idx] = (-(dist - 2.0).powi(2) / 2.0).exp();
                geom_vecs[5][idx] = (-(dist - 3.0).powi(2) / 2.0).exp();
                geom_vecs[6][idx] = ((i as f32) - (j as f32)) / lf;
                geom_vecs[7][idx] = if i + j + 1 == len { 1.0 } else { 0.0 };
            }
        }

        let lower_mask = tape.input(len, len, lower_data);
        let anti_mask = tape.input(len, len, anti_data);
        let orig_mask = tape.input(len, len, orig_data);
        let geom_vars: Vec<Var> = geom_vecs
            .into_iter()
            .map(|g| tape.input(len, len, g))
            .collect();

        let lags = tape.diag_offsets(eq, &[-1, -2, -3, -4, 1, 2]);
        let freq = tape.scale(tape.matmul(eq, ones_col), 1.0 / lf);
        let past_freq = tape.matmul(tape.mul(eq, lower_mask), ones_col);
        let mirror_eq = tape.matmul(tape.mul(eq, anti_mask), ones_col);
        let orig_eq = tape.matmul(tape.mul(eq, orig_mask), ones_col);

        let eq_next = tape.shift_pairwise(eq, 1);
        let eq_prev = tape.shift_pairwise(eq, -1);
        let succ_agree = tape.scale(tape.matmul(tape.mul(eq, eq_next), ones_col), 1.0 / lf);
        let pred_agree = tape.scale(tape.matmul(tape.mul(eq, eq_prev), ones_col), 1.0 / lf);

        let node_feats = tape.concat_cols(&[
            lags, freq, past_freq, mirror_eq, orig_eq, succ_agree, pred_agree,
        ]);

        let h0 = tape.gelu(self.node_in.apply(tape, store, node_feats));
        let mut u = tape.layernorm_rows(tape.add(h0, tape.gelu(self.node_hid.apply(tape, store, h0))));

        let inv_sqrt_d = 1.0 / (d_model as f32).sqrt();
        let rel_bases = [
            geom_vars[0], geom_vars[1], geom_vars[2], geom_vars[3],
            geom_vars[4], geom_vars[5], geom_vars[6], geom_vars[7],
            eq, eq_next, eq_prev,
        ];

        for layer in &self.layers {
            let ew = tape.param(store, layer.edge_w);
            let mut edge_bias = tape.mul(rel_bases[0], tape.slice_cols(ew, 0, 1));
            for (k, &base) in rel_bases.iter().enumerate().skip(1) {
                let wk = tape.slice_cols(ew, k, 1);
                let term = tape.mul(base, wk);
                edge_bias = tape.add(edge_bias, term);
            }

            let q = layer.q_proj.apply(tape, store, u);
            let k = layer.k_proj.apply(tape, store, u);
            let v = layer.v_proj.apply(tape, store, u);

            let qk = tape.scale(tape.matmul_nt(q, k), inv_sqrt_d);
            let scores = tape.add(qk, edge_bias);
            let attn = tape.softmax_rows(scores);
            let agg = tape.matmul(attn, v);
            let u1 = tape.layernorm_rows(tape.add(u, agg));

            let ff = layer.ff2.apply(tape, store, tape.gelu(layer.ff1.apply(tape, store, u1)));
            u = tape.layernorm_rows(tape.add(u1, ff));
        }

        let next_slots = tape.softmax_rows(self.ws_proj.apply(tape, store, u));
        let mem_gate = tape.sigmoid(self.gate_proj.apply(tape, store, u));
        (u, next_slots, mem_gate)
    }
}

pub struct ConcludeNet {
    pub fc1: Linear,
    pub fc2: Linear,
    pub fc3: Linear,
}

impl ConcludeNet {
    pub fn new(store: &mut ParamStore, rng: &mut Rng, cfg: &ModelConfig) -> Self {
        let in_dim = 2 * cfg.reflex_depth * cfg.d_model + 8;
        let hid = cfg.d_cause * 2;
        Self {
            fc1: Linear::new(store, rng, in_dim, hid, 1.2),
            fc2: Linear::new(store, rng, hid, hid, 1.0),
            fc3: Linear::new(store, rng, hid, cfg.d_cause, 0.8),
        }
    }

    pub fn forward(
        &self,
        tape: &mut Tape,
        store: &ParamStore,
        depth_h: &[Var],
        mem_summary: &[f32],
        len: usize,
    ) -> Var {
        let mut parts = Vec::with_capacity(depth_h.len() * 2 + 1);
        for &h in depth_h {
            parts.push(tape.mean_rows(h));
            parts.push(tape.slice_rows(h, len - 1, 1));
        }
        parts.push(tape.input(1, mem_summary.len(), mem_summary.to_vec()));
        let pooled = tape.concat_cols(&parts);
        let h1 = tape.layernorm_rows(tape.gelu(self.fc1.apply(tape, store, pooled)));
        let h2 = tape.layernorm_rows(tape.add(h1, tape.gelu(self.fc2.apply(tape, store, h1))));
        self.fc3.apply(tape, store, h2)
    }
}

#[derive(Clone, Debug)]
pub struct CausalStepInfo {
    pub step: usize,
    pub g_recall: f32,
    pub g_fresh: f32,
    pub g_shift: f32,
    pub top_recall_lag: usize,
    pub top_recall_weight: f32,
    pub chosen_slot: usize,
}

pub struct MoldNet {
    pub z_to_h0: Linear,
    pub z_to_scale: Linear,
    pub z_to_bias: Linear,
    pub z_to_lag: Linear,
    pub z_to_trans: Linear,
    pub z_to_ugate: Linear,
    pub z_to_emit: Linear,
    pub h_to_cand: Linear,
    pub obs_to_cand: Linear,
    pub h_to_ugate: Linear,
    pub obs_to_ugate: Linear,
    pub h_to_q: Linear,
    pub h_to_k: Linear,
    pub h_to_emit: Linear,
}

impl MoldNet {
    pub fn new(store: &mut ParamStore, rng: &mut Rng, cfg: &ModelConfig) -> Self {
        let dz = cfg.d_cause;
        let ds = cfg.d_state;
        Self {
            z_to_h0: Linear::new(store, rng, dz, ds, 1.0),
            z_to_scale: Linear::new(store, rng, dz, ds, 0.5),
            z_to_bias: Linear::new(store, rng, dz, ds, 0.8),
            z_to_lag: Linear::new(store, rng, dz, 14, 1.0),
            z_to_trans: Linear::new(store, rng, dz, 4, 0.8),
            z_to_ugate: Linear::new(store, rng, dz, ds, 0.8),
            z_to_emit: Linear::new(store, rng, dz, 3, 0.8),
            h_to_cand: Linear::new(store, rng, ds, ds, 1.0),
            obs_to_cand: Linear::new(store, rng, 6, ds, 1.0),
            h_to_ugate: Linear::new(store, rng, ds, ds, 1.0),
            obs_to_ugate: Linear::new(store, rng, 6, ds, 1.0),
            h_to_q: Linear::new(store, rng, ds, ds, 1.0),
            h_to_k: Linear::new(store, rng, ds, ds, 1.0),
            h_to_emit: Linear::new(store, rng, ds, 3, 1.0),
        }
    }

    /// Projette référentiellement la Conclusion Z sur la mémoire matricielle M pour dérouler le Moule causal.
    pub fn rollout(
        &self,
        tape: &mut Tape,
        store: &ParamStore,
        z: Var,
        ref_ops: &ReferentialOps,
        target_len: usize,
        cap_width: usize,
        d_state: usize,
        collect_trace: bool,
    ) -> (Var, Vec<CausalStepInfo>) {
        assert!(target_len >= 1);
        let w = cap_width;
        let h0 = tape.tanh(self.z_to_h0.apply(tape, store, z));
        let ones_ds = tape.input(1, d_state, vec![1.0; d_state]);
        let half_scale = tape.scale(tape.tanh(self.z_to_scale.apply(tape, store, z)), 0.5);
        let z_scale = tape.add(ones_ds, half_scale);
        let z_bias = self.z_to_bias.apply(tape, store, z);
        let z_lag = self.z_to_lag.apply(tape, store, z);
        let z_ugate = self.z_to_ugate.apply(tape, store, z);
        let z_emit = self.z_to_emit.apply(tape, store, z);

        // Projection référentielle de Z sur les opérateurs associatifs extraits de MatrixMemory
        let z_trans_w = tape.softmax_rows(self.z_to_trans.apply(tape, store, z));
        let op_id_v = tape.input(w, w, ref_ops.op_id.clone());
        let op_l1_v = tape.input(w, w, ref_ops.op_lag1.clone());
        let op_l2_v = tape.input(w, w, ref_ops.op_lag2.clone());
        let op_col_v = tape.input(w, w, ref_ops.op_col.clone());

        let m0 = tape.mul(op_id_v, tape.slice_cols(z_trans_w, 0, 1));
        let m1 = tape.mul(op_l1_v, tape.slice_cols(z_trans_w, 1, 1));
        let m2 = tape.mul(op_l2_v, tape.slice_cols(z_trans_w, 2, 1));
        let m3 = tape.mul(op_col_v, tape.slice_cols(z_trans_w, 3, 1));
        let op_m = tape.add(tape.add(m0, m1), tape.add(m2, m3));

        let mut e0_vec = vec![0.0f32; w];
        e0_vec[0] = 1.0;
        let y0 = tape.input(1, w, e0_vec);

        let tie_vec: Vec<f32> = (0..w).map(|c| -(c as f32) * 4.0).collect();
        let tie_var = tape.input(1, w, tie_vec);
        let pen_scale = -((4.0 * (w as f32)) + 20.0);

        let const_0 = tape.input(1, 1, vec![0.0]);
        let const_1 = tape.input(1, 1, vec![1.0]);
        let inv_sqrt_ds = 1.0 / (d_state as f32).sqrt();

        let mut h_prev = h0;
        let mut y_list = Vec::with_capacity(target_len);
        let mut k_list = Vec::with_capacity(target_len);
        y_list.push(y0);
        k_list.push(self.h_to_k.apply(tape, store, h0));

        let mut used_mass = y0;
        let mut streak_prev = const_0;
        let mut trace = Vec::new();
        if collect_trace {
            trace.push(CausalStepInfo {
                step: 0,
                g_recall: 0.0,
                g_fresh: 1.0,
                g_shift: 0.0,
                top_recall_lag: 0,
                top_recall_weight: 0.0,
                chosen_slot: 0,
            });
        }

        for t in 1..target_len {
            let y_prev = y_list[t - 1];
            if t >= 2 {
                used_mass = tape.add(used_mass, y_prev);
            }
            let used_sat = tape.tanh(tape.scale(used_mass, 3.0));

            let eq1 = if t >= 2 {
                tape.sum_all(tape.mul(y_prev, y_list[t - 2]))
            } else {
                const_0
            };
            let eq2 = if t >= 3 {
                tape.sum_all(tape.mul(y_prev, y_list[t - 3]))
            } else {
                const_0
            };
            let eq0 = tape.sum_all(tape.mul(y_prev, y0));
            let streak = if t >= 2 {
                tape.mul(tape.add(streak_prev, const_1), eq1)
            } else {
                const_0
            };
            streak_prev = streak;
            let streak_norm = tape.scale(streak, 1.0 / 8.0);
            let seen_freq = tape.scale(tape.sum_all(tape.mul(y_prev, used_mass)), 1.0 / (t as f32));
            let distinct_norm = tape.scale(tape.sum_all(used_sat), 1.0 / (w as f32));

            let obs_feat = tape.concat_cols(&[
                eq1, eq2, eq0, streak_norm, seen_freq, distinct_norm,
            ]);

            let cand_pre = tape.add(
                tape.add(
                    self.h_to_cand.apply(tape, store, h_prev),
                    self.obs_to_cand.apply(tape, store, obs_feat),
                ),
                z_bias,
            );
            let cand = tape.mul(tape.tanh(cand_pre), z_scale);

            let ug_pre = tape.add(
                tape.add(
                    self.h_to_ugate.apply(tape, store, h_prev),
                    self.obs_to_ugate.apply(tape, store, obs_feat),
                ),
                z_ugate,
            );
            let ug = tape.sigmoid(ug_pre);
            let keep = tape.sub(ones_ds, ug);
            let h_t = tape.add(tape.mul(keep, h_prev), tape.mul(ug, cand));

            // 1) Rappel référentiel sur l'historique généré
            let q_t = self.h_to_q.apply(tape, store, h_t);
            let keys_prev = tape.concat_rows(&k_list);
            let qk = tape.scale(tape.matmul_nt(q_t, keys_prev), inv_sqrt_ds);

            let mut lag_mat = Vec::with_capacity(t * 14);
            for j in 0..t {
                lag_mat.extend_from_slice(&lag_features(t - j));
            }
            let lag_var = tape.input(t, 14, lag_mat);
            let lag_bias = tape.matmul_nt(z_lag, lag_var);
            let alpha = tape.softmax_rows(tape.add(qk, lag_bias));
            let y_prev_mat = tape.concat_rows(&y_list);
            let y_recall = tape.matmul(alpha, y_prev_mat);

            // 2) Allocation équivariante d'un nouveau symbole frais
            let fresh_logits = tape.add(tape.scale(used_sat, pen_scale), tie_var);
            let y_fresh = tape.softmax_rows(fresh_logits);

            // 3) Transition associative sur la mémoire matricielle M
            let y_shift = tape.matmul(y_prev, op_m);

            // Mélange causal contrôlé
            let gates = tape.softmax_rows(tape.add(self.h_to_emit.apply(tape, store, h_t), z_emit));
            let g0 = tape.slice_cols(gates, 0, 1);
            let g1 = tape.slice_cols(gates, 1, 1);
            let g2 = tape.slice_cols(gates, 2, 1);

            let y_t = tape.add(
                tape.add(tape.mul(y_recall, g0), tape.mul(y_fresh, g1)),
                tape.mul(y_shift, g2),
            );

            if collect_trace {
                let gd = tape.data(gates);
                let ad = tape.data(alpha);
                let yd = tape.data(y_t);
                let (mut best_j, mut best_w) = (0usize, -1.0f32);
                for (j, &av) in ad.iter().enumerate() {
                    if av > best_w {
                        best_w = av;
                        best_j = j;
                    }
                }
                let (mut best_c, mut best_yc) = (0usize, -1.0f32);
                for (c, &yv) in yd.iter().enumerate() {
                    if yv > best_yc {
                        best_yc = yv;
                        best_c = c;
                    }
                }
                trace.push(CausalStepInfo {
                    step: t,
                    g_recall: gd[0],
                    g_fresh: gd[1],
                    g_shift: gd[2],
                    top_recall_lag: t - best_j,
                    top_recall_weight: best_w,
                    chosen_slot: best_c,
                });
            }

            k_list.push(self.h_to_k.apply(tape, store, h_t));
            y_list.push(y_t);
            h_prev = h_t;
        }

        (tape.concat_rows(&y_list), trace)
    }
}

fn lag_features(delta: usize) -> [f32; 14] {
    let d = delta as f32;
    [
        1.0 / d,
        if delta == 1 { 1.0 } else { 0.0 },
        if delta == 2 { 1.0 } else { 0.0 },
        if delta == 3 { 1.0 } else { 0.0 },
        if delta == 4 { 1.0 } else { 0.0 },
        if delta == 5 { 1.0 } else { 0.0 },
        if delta == 6 { 1.0 } else { 0.0 },
        if delta == 7 { 1.0 } else { 0.0 },
        if delta == 8 { 1.0 } else { 0.0 },
        (d * std::f32::consts::FRAC_PI_4).sin(),
        (d * std::f32::consts::FRAC_PI_4).cos(),
        (d * std::f32::consts::PI / 6.0).sin(),
        (d * std::f32::consts::PI / 6.0).cos(),
        d.ln() / 4.0,
    ]
}

pub struct PhisModel {
    pub cfg: ModelConfig,
    pub store: ParamStore,
    pub obs: ObsNet,
    pub conclude: ConcludeNet,
    pub mold: MoldNet,
}

impl PhisModel {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut store = ParamStore::new();
        let obs = ObsNet::new(&mut store, &mut rng, &cfg);
        let conclude = ConcludeNet::new(&mut store, &mut rng, &cfg);
        let mold = MoldNet::new(&mut store, &mut rng, &cfg);
        Self { cfg, store, obs, conclude, mold }
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> IoResult<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"PHISARP1")?;
        let header = [
            self.cfg.cap_len as u32,
            self.cfg.cap_width as u32,
            self.cfg.d_model as u32,
            self.cfg.d_cause as u32,
            self.cfg.d_state as u32,
            self.cfg.reflex_depth as u32,
            self.store.tensors.len() as u32,
        ];
        for v in header {
            w.write_all(&v.to_le_bytes())?;
        }
        for t in &self.store.tensors {
            w.write_all(&(t.rows as u32).to_le_bytes())?;
            w.write_all(&(t.cols as u32).to_le_bytes())?;
            for &val in &t.data {
                w.write_all(&val.to_le_bytes())?;
            }
        }
        w.flush()
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> IoResult<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"PHISARP1" {
            return Err(Error::new(ErrorKind::InvalidData, "En-tête .phis invalide"));
        }
        let mut h = [0u32; 7];
        for slot in &mut h {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            *slot = u32::from_le_bytes(buf);
        }
        let cfg = ModelConfig {
            cap_len: h[0] as usize,
            cap_width: h[1] as usize,
            d_model: h[2] as usize,
            d_cause: h[3] as usize,
            d_state: h[4] as usize,
            reflex_depth: h[5] as usize,
        };
        let n_tensors = h[6] as usize;
        let mut model = Self::new(cfg, 0);
        if model.store.tensors.len() != n_tensors {
            return Err(Error::new(ErrorKind::InvalidData, "Nombre de tenseurs incompatible"));
        }
        for t in &mut model.store.tensors {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            let rows = u32::from_le_bytes(b) as usize;
            r.read_exact(&mut b)?;
            let cols = u32::from_le_bytes(b) as usize;
            if rows != t.rows || cols != t.cols {
                return Err(Error::new(ErrorKind::InvalidData, "Dimensions de tenseur incompatibles"));
            }
            let mut data = vec![0.0f32; rows * cols];
            for v in &mut data {
                r.read_exact(&mut b)?;
                *v = f32::from_le_bytes(b);
            }
            *t = TensorData::from_vec(rows, cols, data);
        }
        Ok(model)
    }
}