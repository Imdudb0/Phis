//! Execution engine:
//!   - Versioned binary `.phis` persistence with full FNV-1a 64-bit checksum
//!   - Widening-effect streaming abduction with online matrix memory carryover
//!     and falsification-driven conjecture revision
//!   - Self-supervised procedural meta-training loop (zero silent cherry-picking)

use std::fs;
use std::path::Path;

use crate::data::{sample_heldout_perception, sample_training_perception};
use crate::linalg::{self, Rng};
use crate::model::{AdamW, ModelConfig, PhisharpModel, StepTrace};
use crate::relation::{
    byte_rel_matrix, count_distinct_bytes, encode_window, format_bytes_diagnostic, is_perm_equal,
    perm_match_stats, regenerate_effect_discrete,
};

const PHIS_MAGIC: &[u8; 8] = b"PHISHARP";
const PHIS_VERSION: u32 = 1;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "overflow reading .phis file".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "truncated .phis file at offset {} (needed {} bytes, have {})",
                self.pos,
                n,
                self.data.len().saturating_sub(self.pos)
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let s = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let s = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let s = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

/// Save model configuration and flat parameter vector to a checksummed `.phis` file.
pub fn save_model_phis(model: &PhisharpModel, path: &Path) -> Result<u64, String> {
    if !model.all_params_finite() {
        return Err("refusing to save .phis model containing NaN or Inf parameters".into());
    }
    model.cfg.validate()?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {:?}: {}", parent, e))?;
        }
    }

    let mut buf = Vec::with_capacity(120 + model.params.len() * 4);
    buf.extend_from_slice(PHIS_MAGIC);
    push_u32(&mut buf, PHIS_VERSION);

    let c = &model.cfg;
    push_u64(&mut buf, c.win_len as u64);
    push_u64(&mut buf, c.win_width as u64);
    push_u64(&mut buf, c.conc_max as u64);
    push_u64(&mut buf, c.h_dim as u64);
    push_u64(&mut buf, c.mem_dk as u64);
    push_u64(&mut buf, c.mem_dv as u64);
    push_u64(&mut buf, c.n_steps as u64);
    push_f32(&mut buf, c.temp_ptr);
    push_f32(&mut buf, c.temp_mold);
    push_f32(&mut buf, c.len_penalty);
    push_f32(&mut buf, c.ent_b_weight);
    push_f32(&mut buf, c.ent_a_weight);
    push_f32(&mut buf, c.contrast_weight);
    push_f32(&mut buf, c.contrast_margin);
    push_f32(&mut buf, c.step_loss_decay);

    push_u64(&mut buf, model.params.len() as u64);
    for &p in &model.params {
        push_f32(&mut buf, p);
    }
    let checksum = fnv1a64(&buf);
    push_u64(&mut buf, checksum);

    fs::write(path, &buf).map_err(|e| format!("failed to write {:?}: {}", path, e))?;
    Ok(checksum)
}

/// Load and integrity-check a `.phis` model file.
pub fn load_model_phis(path: &Path) -> Result<(PhisharpModel, u64), String> {
    let data = fs::read(path).map_err(|e| format!("failed to read {:?}: {}", path, e))?;
    if data.len() < 16 {
        return Err(format!(
            "file {:?} too small to be a valid .phis model ({} bytes)",
            path,
            data.len()
        ));
    }

    let payload_len = data.len() - 8;
    let stored_checksum = u64::from_le_bytes([
        data[payload_len],
        data[payload_len + 1],
        data[payload_len + 2],
        data[payload_len + 3],
        data[payload_len + 4],
        data[payload_len + 5],
        data[payload_len + 6],
        data[payload_len + 7],
    ]);
    let computed_checksum = fnv1a64(&data[..payload_len]);
    if stored_checksum != computed_checksum {
        return Err(format!(
            "checksum mismatch in {:?}: stored=0x{:016X} computed=0x{:016X}",
            path, stored_checksum, computed_checksum
        ));
    }

    let mut r = ByteReader::new(&data[..payload_len]);
    let magic = r.read_bytes(8)?;
    if magic != PHIS_MAGIC {
        return Err(format!("invalid .phis magic in {:?}", path));
    }
    let version = r.read_u32()?;
    if version != PHIS_VERSION {
        return Err(format!(
            "unsupported .phis version {} (expected {})",
            version, PHIS_VERSION
        ));
    }

    let cfg = ModelConfig {
        win_len: r.read_u64()? as usize,
        win_width: r.read_u64()? as usize,
        conc_max: r.read_u64()? as usize,
        h_dim: r.read_u64()? as usize,
        mem_dk: r.read_u64()? as usize,
        mem_dv: r.read_u64()? as usize,
        n_steps: r.read_u64()? as usize,
        temp_ptr: r.read_f32()?,
        temp_mold: r.read_f32()?,
        len_penalty: r.read_f32()?,
        ent_b_weight: r.read_f32()?,
        ent_a_weight: r.read_f32()?,
        contrast_weight: r.read_f32()?,
        contrast_margin: r.read_f32()?,
        step_loss_decay: r.read_f32()?,
    };
    cfg.validate()?;

    let n_params = r.read_u64()? as usize;
    let mut params = Vec::with_capacity(n_params);
    for _ in 0..n_params {
        let v = r.read_f32()?;
        if !v.is_finite() {
            return Err(format!("non-finite parameter detected in {:?}", path));
        }
        params.push(v);
    }
    if r.pos != payload_len {
        return Err(format!(
            "unexpected trailing bytes in {:?} (parsed {}, payload {})",
            path, r.pos, payload_len
        ));
    }

    let model = PhisharpModel::from_raw(cfg, params)?;
    Ok((model, stored_checksum))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpistemicStatus {
    Empty,
    /// Full effect fits inside single-shot viewport AND Mold achieves exact bijection.
    VerifiedRetained,
    /// Full effect fits inside single-shot viewport, BUT Mold failed exact bijection.
    RejectedInViewport,
    /// Effect exceeds single-shot viewport; conjecture currently holds on widened effect,
    /// yet remains epistemically a conjecture because perception may continue widening.
    ConjectureConsistent,
    /// Effect exceeds single-shot viewport AND Mold cannot bijectively explain the widened
    /// effect with a single retained conclusion after revision.
    ConjectureConflict,
}

impl EpistemicStatus {
    pub fn label(self) -> &'static str {
        match self {
            EpistemicStatus::Empty => "EMPTY",
            EpistemicStatus::VerifiedRetained => "RETAINED (VERIFIED IN VIEWPORT)",
            EpistemicStatus::RejectedInViewport => "REJECTED (MOLD FAILED IN VIEWPORT)",
            EpistemicStatus::ConjectureConsistent => "CONJECTURE (BIJECTIVE ON WIDENED EFFECT)",
            EpistemicStatus::ConjectureConflict => "CONJECTURE (CONFLICT ON WIDENED EFFECT)",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChunkTrace {
    pub chunk_idx: usize,
    pub start: usize,
    pub end: usize,
    pub old_survived_widened: bool,
    pub old_local_ok: bool,
    pub revised: bool,
    pub local_exact_bijection: bool,
    pub local_pair_acc: f32,
    pub widened_exact_bijection: bool,
    pub widened_pair_acc: f32,
    pub first_conflict_idx: Option<usize>,
    pub conc_bytes: Vec<u8>,
    pub mem_l2_norm: f32,
    pub soft_bce: f32,
}

#[derive(Clone, Debug)]
pub struct RevisionEvent {
    pub chunk_idx: usize,
    pub at_offset: usize,
    pub widened_len: usize,
    pub conflict_idx: Option<usize>,
    pub old_conc: Vec<u8>,
    pub new_conc: Vec<u8>,
    pub old_widened_pair_acc: f32,
    pub new_local_exact_bijection: bool,
}

#[derive(Clone, Debug)]
pub struct AbductionResult {
    pub total_bytes: usize,
    pub distinct_bytes: usize,
    pub status: EpistemicStatus,
    pub is_conjecture: bool,
    pub retained: bool,
    pub alphabet_ok: bool,
    pub conclusion_bytes: Vec<u8>,
    pub regen_bytes: Vec<u8>,
    pub widened_exact_bijection: bool,
    pub widened_pair_acc: f32,
    pub first_conflict_idx: Option<usize>,
    pub final_soft_bce: f32,
    pub final_mem_l2_norm: f32,
    pub chunks: Vec<ChunkTrace>,
    pub revisions: Vec<RevisionEvent>,
    pub last_window_steps: Vec<StepTrace>,
}

/// Confirm every byte of `conc` belongs strictly to the alphabet observed in `effect`.
pub fn verify_alphabet_subset(effect: &[u8], conc: &[u8]) -> bool {
    let mut present = [false; 256];
    for &b in effect {
        present[b as usize] = true;
    }
    for &c in conc {
        if !present[c as usize] {
            return false;
        }
    }
    true
}

/// Project a single conclusion `(conc, mem)` via the Mold across all sequential windows
/// of `effect` so global bijection on the widened stream is checked honestly.
fn project_conc_over_stream(
    model: &PhisharpModel,
    conc: &[u8],
    mem: &[f32],
    effect: &[u8],
) -> Vec<u8> {
    let w = model.cfg.win_len;
    let lc = model.cfg.conc_max;
    let r_c = byte_rel_matrix(conc, lc);
    let mut alive_disc = vec![0.0f32; lc];
    for slot in alive_disc.iter_mut().take(conc.len().min(lc)) {
        *slot = 1.0;
    }
    let (a_disc, _) = model.eval_mold_external(mem, &alive_disc, &r_c);
    let mut out = Vec::with_capacity(effect.len());
    let mut start = 0usize;
    while start < effect.len() {
        let take = (effect.len() - start).min(w);
        let (regen_seg, _) = regenerate_effect_discrete(conc, &a_disc, lc, take);
        out.extend_from_slice(&regen_seg);
        start += take;
    }
    out
}

/// Run the full reflexive abduction engine on raw perceived bytes.
/// If `bytes.len() <= win_len`, verifies once inside the full viewport.
/// If `bytes.len() > win_len`, widens perception chunk by chunk, re-verifies the
/// existing conjecture on the ENTIRE widened effect at every step, and revises
/// (carrying online matrix memory `M`) whenever the Mold loses bijection.
pub fn abduce_stream(model: &PhisharpModel, bytes: &[u8]) -> AbductionResult {
    let total_bytes = bytes.len();
    let distinct_bytes = count_distinct_bytes(bytes);
    if total_bytes == 0 {
        return AbductionResult {
            total_bytes: 0,
            distinct_bytes: 0,
            status: EpistemicStatus::Empty,
            is_conjecture: false,
            retained: false,
            alphabet_ok: true,
            conclusion_bytes: Vec::new(),
            regen_bytes: Vec::new(),
            widened_exact_bijection: true,
            widened_pair_acc: 1.0,
            first_conflict_idx: None,
            final_soft_bce: 0.0,
            final_mem_l2_norm: 0.0,
            chunks: Vec::new(),
            revisions: Vec::new(),
            last_window_steps: Vec::new(),
        };
    }

    let w = model.cfg.win_len;
    let lc = model.cfg.conc_max;
    let m0 = model.zero_memory();

    if total_bytes <= w {
        let inf = model.infer_window(bytes, &m0);
        let stats = perm_match_stats(bytes, &inf.regen_discrete_bytes);
        let alphabet_ok = verify_alphabet_subset(bytes, &inf.conc_bytes);
        let retained = inf.discrete_exact_bijection && alphabet_ok;
        let mem_norm = linalg::vec_l2_norm(&inf.m_final);
        let status = if retained {
            EpistemicStatus::VerifiedRetained
        } else {
            EpistemicStatus::RejectedInViewport
        };
        let chunk_trace = ChunkTrace {
            chunk_idx: 0,
            start: 0,
            end: total_bytes,
            old_survived_widened: inf.discrete_exact_bijection,
            old_local_ok: inf.discrete_exact_bijection,
            revised: false,
            local_exact_bijection: inf.discrete_exact_bijection,
            local_pair_acc: stats.pair_accuracy(),
            widened_exact_bijection: inf.discrete_exact_bijection,
            widened_pair_acc: stats.pair_accuracy(),
            first_conflict_idx: inf.first_conflict_idx,
            conc_bytes: inf.conc_bytes.clone(),
            mem_l2_norm: mem_norm,
            soft_bce: inf.soft_bce,
        };
        return AbductionResult {
            total_bytes,
            distinct_bytes,
            status,
            is_conjecture: false,
            retained,
            alphabet_ok,
            conclusion_bytes: inf.conc_bytes,
            regen_bytes: inf.regen_discrete_bytes,
            widened_exact_bijection: inf.discrete_exact_bijection,
            widened_pair_acc: stats.pair_accuracy(),
            first_conflict_idx: inf.first_conflict_idx,
            final_soft_bce: inf.soft_bce,
            final_mem_l2_norm: mem_norm,
            chunks: vec![chunk_trace],
            revisions: Vec::new(),
            last_window_steps: inf.step_traces,
        };
    }

    // Widening-effect mode: total_bytes > win_len => every conclusion remains a conjecture.
    let mut chunks = Vec::new();
    let mut revisions = Vec::new();

    let first_end = w;
    let inf0 = model.infer_window(&bytes[0..first_end], &m0);
    let stats0 = perm_match_stats(&bytes[0..first_end], &inf0.regen_discrete_bytes);
    let mut cur_conc = inf0.conc_bytes;
    let mut cur_mem = inf0.m_final;
    let mut accum_regen = inf0.regen_discrete_bytes;
    let mut cur_soft_bce = inf0.soft_bce;
    let mut last_window_steps = inf0.step_traces;
    let mem0_norm = linalg::vec_l2_norm(&cur_mem);

    chunks.push(ChunkTrace {
        chunk_idx: 0,
        start: 0,
        end: first_end,
        old_survived_widened: inf0.discrete_exact_bijection,
        old_local_ok: inf0.discrete_exact_bijection,
        revised: false,
        local_exact_bijection: inf0.discrete_exact_bijection,
        local_pair_acc: stats0.pair_accuracy(),
        widened_exact_bijection: inf0.discrete_exact_bijection,
        widened_pair_acc: stats0.pair_accuracy(),
        first_conflict_idx: inf0.first_conflict_idx,
        conc_bytes: cur_conc.clone(),
        mem_l2_norm: mem0_norm,
        soft_bce: cur_soft_bce,
    });

    let mut chunk_idx = 1usize;
    let mut start = first_end;
    while start < total_bytes {
        let end = (start + w).min(total_bytes);
        let chunk = &bytes[start..end];
        let widened = &bytes[0..end];

        // 1. Test the CURRENT conjecture before revising on the newly widened effect.
        let r_c_old = byte_rel_matrix(&cur_conc, lc);
        let mut alive_old = vec![0.0f32; lc];
        for slot in alive_old.iter_mut().take(cur_conc.len().min(lc)) {
            *slot = 1.0;
        }
        let (a_old, _) = model.eval_mold_external(&cur_mem, &alive_old, &r_c_old);
        let (regen_chunk_old, _) = regenerate_effect_discrete(&cur_conc, &a_old, lc, chunk.len());
        let (old_local_ok, _) = is_perm_equal(chunk, &regen_chunk_old);

        let mut cand_widened = Vec::with_capacity(end);
        cand_widened.extend_from_slice(&accum_regen);
        cand_widened.extend_from_slice(&regen_chunk_old);
        let old_w_stats = perm_match_stats(widened, &cand_widened);
        let old_survived_widened = old_w_stats.exact_bijection;

        if old_survived_widened {
            accum_regen = cand_widened;
            let mem_norm = linalg::vec_l2_norm(&cur_mem);
            let local_stats = perm_match_stats(chunk, &regen_chunk_old);
            chunks.push(ChunkTrace {
                chunk_idx,
                start,
                end,
                old_survived_widened: true,
                old_local_ok,
                revised: false,
                local_exact_bijection: old_local_ok,
                local_pair_acc: local_stats.pair_accuracy(),
                widened_exact_bijection: true,
                widened_pair_acc: old_w_stats.pair_accuracy(),
                first_conflict_idx: None,
                conc_bytes: cur_conc.clone(),
                mem_l2_norm: mem_norm,
                soft_bce: cur_soft_bce,
            });
        } else {
            // 2. Falsified! Re-abduce on the new chunk carrying online matrix memory `cur_mem`.
            let old_conc_saved = cur_conc.clone();
            let inf_new = model.infer_window(chunk, &cur_mem);
            let new_local_stats = perm_match_stats(chunk, &inf_new.regen_discrete_bytes);
            cur_conc = inf_new.conc_bytes;
            cur_mem = inf_new.m_final;
            cur_soft_bce = inf_new.soft_bce;
            last_window_steps = inf_new.step_traces;

            // Honestly re-check the NEW conclusion over the ENTIRE widened effect [0..end].
            let new_widened_regen = project_conc_over_stream(model, &cur_conc, &cur_mem, widened);
            let new_w_stats = perm_match_stats(widened, &new_widened_regen);
            accum_regen = new_widened_regen;
            let mem_norm = linalg::vec_l2_norm(&cur_mem);

            revisions.push(RevisionEvent {
                chunk_idx,
                at_offset: start,
                widened_len: end,
                conflict_idx: old_w_stats.first_conflict_idx,
                old_conc: old_conc_saved,
                new_conc: cur_conc.clone(),
                old_widened_pair_acc: old_w_stats.pair_accuracy(),
                new_local_exact_bijection: new_local_stats.exact_bijection,
            });

            chunks.push(ChunkTrace {
                chunk_idx,
                start,
                end,
                old_survived_widened: false,
                old_local_ok,
                revised: true,
                local_exact_bijection: new_local_stats.exact_bijection,
                local_pair_acc: new_local_stats.pair_accuracy(),
                widened_exact_bijection: new_w_stats.exact_bijection,
                widened_pair_acc: new_w_stats.pair_accuracy(),
                first_conflict_idx: new_w_stats.first_conflict_idx,
                conc_bytes: cur_conc.clone(),
                mem_l2_norm: mem_norm,
                soft_bce: cur_soft_bce,
            });
        }

        start = end;
        chunk_idx += 1;
    }

    let final_stats = perm_match_stats(bytes, &accum_regen);
    let alphabet_ok = verify_alphabet_subset(bytes, &cur_conc);
    let widened_exact_bijection = final_stats.exact_bijection;
    let retained = widened_exact_bijection && alphabet_ok;
    let status = if retained {
        EpistemicStatus::ConjectureConsistent
    } else {
        EpistemicStatus::ConjectureConflict
    };

    AbductionResult {
        total_bytes,
        distinct_bytes,
        status,
        is_conjecture: true,
        retained,
        alphabet_ok,
        conclusion_bytes: cur_conc,
        regen_bytes: accum_regen,
        widened_exact_bijection,
        widened_pair_acc: final_stats.pair_accuracy(),
        first_conflict_idx: final_stats.first_conflict_idx,
        final_soft_bce: cur_soft_bce,
        final_mem_l2_norm: linalg::vec_l2_norm(&cur_mem),
        chunks,
        revisions,
        last_window_steps,
    }
}

#[derive(Clone, Debug)]
pub struct TrainOptions {
    pub cfg: ModelConfig,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub seed: u64,
    pub eval_every: usize,
    pub out_path: String,
    pub use_curriculum: bool,
}

#[derive(Clone, Debug)]
pub struct EvalSnapshot {
    pub step: usize,
    pub mean_bce: f32,
    pub mean_delta_bce_reflex: f32,
    pub exact_bij_rate: f32,
    pub mean_pair_acc: f32,
    pub mean_len_ratio: f32,
    pub mean_conc_len: f32,
    pub ood_exact_bij_rate: f32,
    pub ood_pair_acc: f32,
    pub mean_contrast_gap: f32,
    pub mean_grad_norm: f32,
}

#[derive(Clone, Debug)]
pub struct TrainSummary {
    pub initial_eval: EvalSnapshot,
    pub final_eval: EvalSnapshot,
    pub saved_path: String,
    pub checksum: u64,
    pub param_count: usize,
}

fn evaluate_model_snapshot(
    model: &PhisharpModel,
    step: usize,
    last_grad_norm: f32,
) -> EvalSnapshot {
    let mut eval_rng = Rng::from_seed(0xA8D0_C710_2026_0001);
    let m0 = model.zero_memory();
    let n_in = 36usize;
    let n_ood = 12usize;

    let mut sum_bce = 0.0f32;
    let mut sum_delta_bce = 0.0f32;
    let mut sum_bij = 0usize;
    let mut sum_acc = 0.0f32;
    let mut sum_ratio = 0.0f32;
    let mut sum_conc_len = 0.0f32;
    let mut sum_gap = 0.0f32;
    let mut gap_count = 0usize;

    let w = model.cfg.win_len;
    let lc = model.cfg.conc_max;

    for _ in 0..n_in {
        let sample = sample_training_perception(&mut eval_rng, w);
        let inf = model.infer_window(&sample.bytes, &m0);
        sum_bce += inf.soft_bce;
        if let (Some(first), Some(last)) = (inf.step_traces.first(), inf.step_traces.last()) {
            sum_delta_bce += last.soft_bce - first.soft_bce;
        }
        if inf.discrete_exact_bijection {
            sum_bij += 1;
        }
        sum_acc += inf.discrete_pair_acc;
        let len_eff = sample.bytes.len().max(1) as f32;
        sum_conc_len += inf.conc_bytes.len() as f32;
        sum_ratio += (inf.conc_bytes.len() as f32) / len_eff;

        if count_distinct_bytes(&sample.bytes) >= 2 && inf.conc_bytes.len() >= 2 {
            let enc = encode_window(&sample.bytes, w, model.cfg.win_width);
            let r_good = byte_rel_matrix(&inf.conc_bytes, lc);
            let r_bad = crate::relation::corrupt_conclusion_rel(
                &r_good,
                lc,
                inf.conc_bytes.len(),
                &mut eval_rng,
            );
            let mut alive_disc = vec![0.0f32; lc];
            for slot in alive_disc.iter_mut().take(inf.conc_bytes.len()) {
                *slot = 1.0;
            }
            let (_, rh_g) =
                model.eval_mold_external_for_len(&inf.m_final, &alive_disc, &r_good, enc.active_len);
            let (_, rh_b) =
                model.eval_mold_external_for_len(&inf.m_final, &alive_disc, &r_bad, enc.active_len);
            let mut mg = 0.0f32;
            let mut mb = 0.0f32;
            let mut cnt = 0.0f32;
            for i in 0..enc.active_len {
                for j in 0..enc.active_len {
                    let idx = i * w + j;
                    let t = enc.rel_mat[idx];
                    let dg = rh_g[idx] - t;
                    let db = rh_b[idx] - t;
                    mg += dg * dg;
                    mb += db * db;
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                sum_gap += (mb - mg) / cnt;
                gap_count += 1;
            }
        }
    }

    let mut ood_bij = 0usize;
    let mut ood_acc = 0.0f32;
    for i in 0..n_ood {
        let sample = sample_heldout_perception(&mut eval_rng, w, i % 2 == 0);
        let inf = model.infer_window(&sample.bytes, &m0);
        if inf.discrete_exact_bijection {
            ood_bij += 1;
        }
        ood_acc += inf.discrete_pair_acc;
    }

    let inv_in = 1.0 / (n_in as f32);
    let inv_ood = 1.0 / (n_ood as f32);
    EvalSnapshot {
        step,
        mean_bce: sum_bce * inv_in,
        mean_delta_bce_reflex: sum_delta_bce * inv_in,
        exact_bij_rate: (sum_bij as f32) * inv_in,
        mean_pair_acc: sum_acc * inv_in,
        mean_len_ratio: sum_ratio * inv_in,
        mean_conc_len: sum_conc_len * inv_in,
        ood_exact_bij_rate: (ood_bij as f32) * inv_ood,
        ood_pair_acc: ood_acc * inv_ood,
        mean_contrast_gap: if gap_count > 0 {
            sum_gap / (gap_count as f32)
        } else {
            0.0
        },
        mean_grad_norm: last_grad_norm,
    }
}

fn print_eval_line(s: &EvalSnapshot, max_len: usize) {
    println!(
        "step {:5} | win_cap {:2} | bce {:.4} (dRefl {:+.4}) | bij {:5.1}% | acc {:5.1}% | |C| {:4.1} (|C|/|E| {:.2}) | gap {:+.4} | ood_bij {:5.1}% ood_acc {:5.1}% | gnorm {:.3}",
        s.step,
        max_len,
        s.mean_bce,
        s.mean_delta_bce_reflex,
        s.exact_bij_rate * 100.0,
        s.mean_pair_acc * 100.0,
        s.mean_conc_len,
        s.mean_len_ratio,
        s.mean_contrast_gap,
        s.ood_exact_bij_rate * 100.0,
        s.ood_pair_acc * 100.0,
        s.mean_grad_norm,
    );
}

/// Meta-train the shared reflexive abduction network purely from unlabeled byte perceptions.
/// Always saves the FINAL model explicitly (never silently cherry-picks an intermediate checkpoint).
pub fn train_model(opts: &TrainOptions) -> Result<TrainSummary, String> {
    opts.cfg.validate()?;
    if opts.batch_size == 0 {
        return Err("batch_size must be >= 1".into());
    }
    if opts.eval_every == 0 {
        return Err("eval_every must be >= 1".into());
    }

    let mut model = PhisharpModel::new(opts.cfg.clone(), opts.seed);
    let mut adam = AdamW::new(model.param_count(), opts.lr);
    adam.weight_decay = opts.weight_decay;
    adam.max_grad_norm = opts.max_grad_norm;

    let mut rng = Rng::from_seed(opts.seed ^ 0x5EED_CAFE_1234_5678);
    let m0 = model.zero_memory();
    let mut grads = vec![0.0f32; model.param_count()];

    println!(
        "[TRAIN] win_len={} win_width={} conc_max={} h_dim={} mem={}x{} n_steps={} params={}",
        opts.cfg.win_len,
        opts.cfg.win_width,
        opts.cfg.conc_max,
        opts.cfg.h_dim,
        opts.cfg.mem_dk,
        opts.cfg.mem_dv,
        opts.cfg.n_steps,
        model.param_count(),
    );
    println!(
        "[TRAIN] steps={} batch={} lr={} wd={} len_penalty={} contrast_w={} margin={} seed={} curriculum={}",
        opts.steps,
        opts.batch_size,
        opts.lr,
        opts.weight_decay,
        opts.cfg.len_penalty,
        opts.cfg.contrast_weight,
        opts.cfg.contrast_margin,
        opts.seed,
        opts.use_curriculum,
    );

    let initial_eval = evaluate_model_snapshot(&model, 0, 0.0);
    print_eval_line(&initial_eval, opts.cfg.win_len);

    let ramp_end = (opts.steps / 4).max(1);
    let half_w = (opts.cfg.win_len / 2).max(4).min(opts.cfg.win_len);
    let mut last_grad_norm = 0.0f32;
    let inv_batch = 1.0 / (opts.batch_size as f32);

    for step in 1..=opts.steps {
        let cur_max_len = if opts.use_curriculum && step <= ramp_end {
            let frac = (step as f32) / (ramp_end as f32);
            let span = (opts.cfg.win_len - half_w) as f32;
            (half_w + (span * frac).round() as usize).min(opts.cfg.win_len)
        } else {
            opts.cfg.win_len
        };

        for g in &mut grads {
            *g = 0.0;
        }
        for _ in 0..opts.batch_size {
            let sample = sample_training_perception(&mut rng, cur_max_len);
            let enc = encode_window(&sample.bytes, opts.cfg.win_len, opts.cfg.win_width);
            let _rep = model.loss_and_grads_train(&enc, &m0, &mut rng, &mut grads);
        }
        linalg::vec_scale(&mut grads, inv_batch);

        last_grad_norm = adam.step_update(&mut model.params, &grads, &model.layout.decay_mask);
        if !last_grad_norm.is_finite() || !model.all_params_finite() {
            return Err(format!(
                "numerical instability (NaN/Inf) at step {} (grad_norm={})",
                step, last_grad_norm
            ));
        }

        // Mild cosine decay down to 20% of base lr over the run.
        let progress = (step as f32) / (opts.steps.max(1) as f32);
        let cos_factor = 0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        adam.lr = opts.lr * cos_factor;

        if step % opts.eval_every == 0 || step == opts.steps {
            let snap = evaluate_model_snapshot(&model, step, last_grad_norm);
            print_eval_line(&snap, cur_max_len);
        }
    }

    let final_eval = evaluate_model_snapshot(&model, opts.steps, last_grad_norm);
    let out_path = Path::new(&opts.out_path);
    let checksum = save_model_phis(&model, out_path)?;
    println!(
        "[SAVED] {} (params={}, checksum=0x{:016X}, note=final_step_no_cherry_pick)",
        opts.out_path,
        model.param_count(),
        checksum
    );

    Ok(TrainSummary {
        initial_eval,
        final_eval,
        saved_path: opts.out_path.clone(),
        checksum,
        param_count: model.param_count(),
    })
}

/// Format a byte sequence as space-separated two-digit hex bytes.
pub fn format_bytes_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{:02X}", b));
    }
    out
}

/// Short preview helper for diagnostic tables.
pub fn format_preview_capped(bytes: &[u8], max_bytes: usize) -> String {
    if bytes.len() <= max_bytes {
        format_bytes_diagnostic(bytes)
    } else {
        format!(
            "{} ... (+{} bytes)",
            format_bytes_diagnostic(&bytes[..max_bytes]),
            bytes.len() - max_bytes
        )
    }
}
