use std::collections::HashMap;

use crate::model::{IN_DIM, fnv1a64};

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn next_f32(&mut self) -> f32 {
        let v = (self.next_u64() >> 40) as u32;
        (v as f32) * (1.0 / ((1u32 << 24) as f32))
    }
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        r * (std::f32::consts::TAU * u2).cos()
    }
    pub fn usize_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.usize_range(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Perception {
    pub len: usize,
    pub vocab_size: usize,
    pub classes: Vec<usize>,
    pub vocab_bytes: Vec<u8>,
    pub class_counts: Vec<usize>,
    pub class_positions: Vec<Vec<usize>>,
    pub q_fwd: Vec<u32>,
    pub out_tot: Vec<u32>,
    pub in_tot: Vec<u32>,
    pub deg_out: Vec<usize>,
    pub deg_in: Vec<usize>,
    pub ent_fwd: Vec<f32>,
    pub ent_bwd: Vec<f32>,
    pub pur_fwd: Vec<f32>,
    pub pur_bwd: Vec<f32>,
    pub features: Vec<f32>,
}

impl Perception {
    pub fn build(bytes: &[u8]) -> Self {
        let len = bytes.len();
        if len == 0 {
            return Self {
                len: 0,
                vocab_size: 0,
                classes: Vec::new(),
                vocab_bytes: Vec::new(),
                class_counts: Vec::new(),
                class_positions: Vec::new(),
                q_fwd: Vec::new(),
                out_tot: Vec::new(),
                in_tot: Vec::new(),
                deg_out: Vec::new(),
                deg_in: Vec::new(),
                ent_fwd: Vec::new(),
                ent_bwd: Vec::new(),
                pur_fwd: Vec::new(),
                pur_bwd: Vec::new(),
                features: Vec::new(),
            };
        }
        let mut map = [usize::MAX; 256];
        let mut vocab_bytes = Vec::with_capacity(64);
        let mut classes = Vec::with_capacity(len);
        let mut class_counts = Vec::new();
        let mut class_positions: Vec<Vec<usize>> = Vec::new();
        for (i, &b) in bytes.iter().enumerate() {
            let slot = b as usize;
            let c = if map[slot] == usize::MAX {
                let id = vocab_bytes.len();
                map[slot] = id;
                vocab_bytes.push(b);
                class_counts.push(0);
                class_positions.push(Vec::new());
                id
            } else {
                map[slot]
            };
            classes.push(c);
            class_counts[c] += 1;
            class_positions[c].push(i);
        }
        let v = vocab_bytes.len();
        let mut q_fwd = vec![0u32; v * v];
        let mut q_bwd = vec![0u32; v * v];
        let mut out_tot = vec![0u32; v];
        let mut in_tot = vec![0u32; v];
        for i in 0..len.saturating_sub(1) {
            let a = classes[i];
            let b = classes[i + 1];
            q_fwd[a * v + b] += 1;
            q_bwd[b * v + a] += 1;
            out_tot[a] += 1;
            in_tot[b] += 1;
        }
        let mut deg_out = vec![0usize; v];
        let mut deg_in = vec![0usize; v];
        let mut ent_fwd = vec![0.0f32; v];
        let mut ent_bwd = vec![0.0f32; v];
        let mut pur_fwd = vec![0.0f32; v];
        let mut pur_bwd = vec![0.0f32; v];
        let max_log = if v > 1 { (v as f32).ln() } else { 1.0 };
        for c in 0..v {
            let ot = out_tot[c];
            if ot > 0 {
                let ot_f = ot as f32;
                let mut ent = 0.0f32;
                let mut mx = 0.0f32;
                let mut deg = 0usize;
                for w in 0..v {
                    let cnt = q_fwd[c * v + w];
                    if cnt > 0 {
                        deg += 1;
                        let p = (cnt as f32) / ot_f;
                        ent -= p * p.max(1e-12).ln();
                        if p > mx {
                            mx = p;
                        }
                    }
                }
                deg_out[c] = deg;
                ent_fwd[c] = if v > 1 {
                    (ent / max_log).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                pur_fwd[c] = mx;
            }
            let it = in_tot[c];
            if it > 0 {
                let it_f = it as f32;
                let mut ent = 0.0f32;
                let mut mx = 0.0f32;
                let mut deg = 0usize;
                for w in 0..v {
                    let cnt = q_bwd[c * v + w];
                    if cnt > 0 {
                        deg += 1;
                        let p = (cnt as f32) / it_f;
                        ent -= p * p.max(1e-12).ln();
                        if p > mx {
                            mx = p;
                        }
                    }
                }
                deg_in[c] = deg;
                ent_bwd[c] = if v > 1 {
                    (ent / max_log).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                pur_bwd[c] = mx;
            }
        }
        let mut features = vec![0.0f32; len * IN_DIM];
        let denom_peers = (len.saturating_sub(1)).max(1) as f32;
        let len_f = len as f32;
        for i in 0..len {
            let c = classes[i];
            let base = i * IN_DIM;
            let start_b = if i == 0 { 1.0 } else { 0.0 };
            let end_b = if i + 1 == len { 1.0 } else { 0.0 };
            let count_c: usize = class_counts[c];
            let eq_deg = ((count_c.saturating_sub(1)) as f32) / denom_peers;
            let class_share = (count_c as f32) / len_f;
            let self_fwd = if i + 1 < len && classes[i + 1] == c {
                1.0
            } else {
                0.0
            };
            let self_bwd = if i > 0 && classes[i - 1] == c {
                1.0
            } else {
                0.0
            };
            let (agree_fwd, trans_fwd) = if i + 1 < len {
                let nxt = classes[i + 1];
                let ot = out_tot[c];
                let af = if ot > 1 {
                    ((q_fwd[c * v + nxt].saturating_sub(1)) as f32) / ((ot - 1) as f32)
                } else {
                    0.0
                };
                let tf = (q_fwd[c * v + nxt] as f32) / (ot.max(1) as f32);
                (af, tf)
            } else {
                (if count_c > 1 { 1.0 } else { 0.0 }, 0.0)
            };
            let (agree_bwd, trans_bwd) = if i > 0 {
                let prv = classes[i - 1];
                let it = in_tot[c];
                let ab = if it > 1 {
                    ((q_bwd[c * v + prv].saturating_sub(1)) as f32) / ((it - 1) as f32)
                } else {
                    0.0
                };
                let tb = (q_bwd[c * v + prv] as f32) / (it.max(1) as f32);
                (ab, tb)
            } else {
                (if count_c > 1 { 1.0 } else { 0.0 }, 0.0)
            };
            let defect_fwd = eq_deg * (1.0 - agree_fwd);
            let defect_bwd = eq_deg * (1.0 - agree_bwd);
            features[base] = start_b;
            features[base + 1] = end_b;
            features[base + 2] = eq_deg;
            features[base + 3] = self_fwd;
            features[base + 4] = self_bwd;
            features[base + 5] = agree_fwd;
            features[base + 6] = agree_bwd;
            features[base + 7] = defect_fwd;
            features[base + 8] = defect_bwd;
            features[base + 9] = pur_fwd[c];
            features[base + 10] = pur_bwd[c];
            features[base + 11] = trans_fwd;
            features[base + 12] = trans_bwd;
            features[base + 13] = ent_fwd[c];
            features[base + 14] = ent_bwd[c];
            features[base + 15] = class_share;
        }
        Self {
            len,
            vocab_size: v,
            classes,
            vocab_bytes,
            class_counts,
            class_positions,
            q_fwd,
            out_tot,
            in_tot,
            deg_out,
            deg_in,
            ent_fwd,
            ent_bwd,
            pur_fwd,
            pur_bwd,
            features,
        }
    }

    #[inline]
    pub fn p_fwd(&self, a: usize, b: usize) -> f32 {
        let ot = self.out_tot[a];
        if ot == 0 {
            0.0
        } else {
            (self.q_fwd[a * self.vocab_size + b] as f32) / (ot as f32)
        }
    }

    #[inline]
    pub fn self_rate(&self, c: usize) -> f32 {
        let ot = self.out_tot[c];
        if ot == 0 {
            0.0
        } else {
            (self.q_fwd[c * self.vocab_size + c] as f32) / (ot as f32)
        }
    }
}

#[derive(Clone, Debug)]
pub struct EmergentDelimiters {
    pub record_sep: Option<usize>,
    pub field_sep: Option<usize>,
    pub word_sep: Option<usize>,
    pub edge_trim: Vec<bool>,
}

#[derive(Clone, Copy, Debug)]
pub struct UnitSpan {
    pub start: usize,
    pub end: usize,
    pub body_start: usize,
    pub has_field_sep: bool,
}

#[derive(Clone, Debug)]
pub struct SpanMotifs {
    pub weights: HashMap<u64, f32>,
    pub head_weights: HashMap<u64, f32>,
}

fn non_adjacent_clusters(positions: &[usize]) -> Vec<(usize, usize)> {
    let mut clusters = Vec::new();
    if positions.is_empty() {
        return clusters;
    }
    let mut cs = positions[0];
    let mut ce = positions[0] + 1;
    for &pos in &positions[1..] {
        if pos == ce {
            ce = pos + 1;
        } else {
            clusters.push((cs, ce));
            cs = pos;
            ce = pos + 1;
        }
    }
    clusters.push((cs, ce));
    clusters
}

fn chunk_lengths_for_class(len: usize, clusters: &[(usize, usize)]) -> Vec<usize> {
    let mut lens = Vec::with_capacity(clusters.len() + 1);
    let mut cur = 0usize;
    for &(cs, ce) in clusters {
        if cs > cur {
            lens.push(cs - cur);
        }
        cur = ce;
    }
    if cur < len {
        lens.push(len - cur);
    }
    lens
}

fn cv_of_lengths(lens: &[usize]) -> f32 {
    if lens.len() <= 1 {
        return 10.0;
    }
    let mean = (lens.iter().sum::<usize>() as f32) / (lens.len() as f32);
    if mean <= 1e-6 {
        return 10.0;
    }
    let var = lens
        .iter()
        .map(|&l| {
            let d = (l as f32) - mean;
            d * d
        })
        .sum::<f32>()
        / (lens.len() as f32);
    var.max(0.0).sqrt() / mean
}

fn median_usize(vals: &[usize]) -> usize {
    if vals.is_empty() {
        return 0;
    }
    let mut tmp = vals.to_vec();
    tmp.sort_unstable();
    tmp[tmp.len() / 2]
}

fn mean_vec(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f32>() / (vals.len() as f32)
    }
}

fn probe_units(len: usize, clusters: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(clusters.len() + 1);
    let mut cur = 0usize;
    for &(cs, ce) in clusters {
        if cs > cur {
            out.push((cur, cs));
        }
        cur = ce;
    }
    if cur < len {
        out.push((cur, len));
    }
    out
}

/// Calcule le taux de répétition de segments (>= 3 octets) et le CV des longueurs
/// lorsqu'on segmente la perception sur la classe candidate `sep`.
fn token_closure_stats(p: &Perception, sep: usize) -> (f32, f32) {
    let mut counts: HashMap<u64, (usize, usize)> = HashMap::new(); // hash -> (first_start, count)
    let mut collisions: HashMap<(u64, usize), usize> = HashMap::new();
    let mut lens = Vec::new();
    let mut tot_nt = 0usize;
    let mut rep_nt = 0usize;
    let mut cur = 0usize;
    while cur < p.len {
        while cur < p.len && p.classes[cur] == sep {
            cur += 1;
        }
        if cur >= p.len {
            break;
        }
        let s = cur;
        while cur < p.len && p.classes[cur] != sep {
            cur += 1;
        }
        let e = cur;
        let l = e - s;
        lens.push(l);
        if l >= 3 {
            tot_nt += 1;
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &c in &p.classes[s..e] {
                h ^= c as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            let entry = counts.entry(h).or_insert((s, 0));
            if entry.1 == 0 {
                entry.1 = 1;
            } else if p.classes[entry.0..entry.0 + l] == p.classes[s..e] {
                entry.1 += 1;
            } else {
                let c2 = collisions.entry((h, l)).or_insert(1);
                *c2 += 1;
            }
        }
    }
    for &(_, cnt) in counts.values() {
        if cnt >= 2 {
            rep_nt += cnt;
        }
    }
    for &cnt in collisions.values() {
        if cnt >= 2 {
            rep_nt += cnt;
        }
    }
    let rep_ratio = (rep_nt as f32) / (tot_nt.max(1) as f32);
    let cv = cv_of_lengths(&lens);
    (rep_ratio, cv)
}

pub fn discover_delimiters(
    p: &Perception,
    bnd_scores: &[f32],
    max_global_c_ext_n: f32,
    full_mold_w: f32,
) -> EmergentDelimiters {
    let v = p.vocab_size;
    let empty = EmergentDelimiters {
        record_sep: None,
        field_sep: None,
        word_sep: None,
        edge_trim: vec![false; v],
    };
    if p.len < 8 || v < 4 {
        return empty;
    }
    // Seuil relatif au poids plein du moule génératif (invariance d'échelle apprise)
    if max_global_c_ext_n > 0.65 * full_mold_w.max(0.5) {
        return empty;
    }

    let mut mean_bnd = vec![0.0f32; v];
    for c in 0..v {
        let pos = &p.class_positions[c];
        if !pos.is_empty() {
            let s: f32 = pos.iter().map(|&i| bnd_scores[i]).sum();
            mean_bnd[c] = s / (pos.len() as f32);
        }
    }
    let global_bnd = mean_vec(bnd_scores);
    let max_deg = (0..v)
        .map(|c| p.deg_in[c] + p.deg_out[c])
        .max()
        .unwrap_or(1)
        .max(1) as f32;

    // 1. Découverte de word_sep (entropie, fermeture lexicale, saut de surprise aux frontières)
    let mut word_sep: Option<usize> = None;
    let mut best_ws_score = 0.0f32;
    let min_ws_count = (p.len / 24).max(3);
    for c in 0..v {
        let cnt = p.class_counts[c];
        if cnt < min_ws_count || p.deg_in[c] < 3 || p.deg_out[c] < 3 {
            continue;
        }
        let ent_avg = 0.5 * (p.ent_fwd[c] + p.ent_bwd[c]);
        if p.ent_fwd[c] < 0.40 || p.ent_bwd[c] < 0.40 {
            continue;
        }
        let deg_ratio = ((p.deg_in[c] + p.deg_out[c]) as f32) / max_deg;
        if deg_ratio < 0.50 {
            continue;
        }
        let self_r = p.self_rate(c);
        if self_r > 0.35 {
            continue;
        }
        let pur_avg = 0.5 * (p.pur_fwd[c] + p.pur_bwd[c]);
        let deg_geom = ((p.deg_in[c] * p.deg_out[c]) as f32).sqrt();
        let base = (cnt as f32) * deg_geom * ent_avg * (1.0 - self_r) * (1.0 - 0.6 * pur_avg);

        let (rep_ratio, cv) = token_closure_stats(p, c);
        let mut sum_in = 0.0f32;
        let mut n_in = 0usize;
        let mut sum_bd = 0.0f32;
        let mut n_bd = 0usize;
        for i in 0..p.len.saturating_sub(1) {
            let a = p.classes[i];
            let b = p.classes[i + 1];
            // Ignore ponctuation/transitions strictement déterministes
            if p.deg_out[a] <= 1 || p.deg_in[b] <= 1 {
                continue;
            }
            let pab = (p.q_fwd[a * v + b] as f32) / (p.out_tot[a].max(1) as f32);
            let surp = -pab.max(1e-9).ln();
            if a == c || b == c {
                sum_bd += surp;
                n_bd += 1;
            } else {
                sum_in += surp;
                n_in += 1;
            }
        }
        let bd_ratio = if n_bd > 0 && n_in > 0 {
            let mb = sum_bd / (n_bd as f32);
            let mi = (sum_in / (n_in as f32)).max(0.1);
            (mb / mi).clamp(0.2, 2.5)
        } else {
            1.0
        };
        let cv_pen = if cv > 5.0 { 1.0 } else { 1.0 + 0.4 * cv };
        let score = base * (0.35 + rep_ratio) * (0.5 + 0.5 * bd_ratio) / cv_pen;
        if score > best_ws_score {
            best_ws_score = score;
            word_sep = Some(c);
        }
    }

    // 2. Découverte de record_sep
    let mut record_sep: Option<usize> = None;
    let mut best_rs_score = 0.0f32;
    let max_clusters = (p.len / 6).max(2);
    for c in 0..v {
        if Some(c) == word_sep {
            continue;
        }
        let clusters = non_adjacent_clusters(&p.class_positions[c]);
        let nc = clusters.len();
        if nc < 2 || nc > max_clusters {
            continue;
        }
        let lens = chunk_lengths_for_class(p.len, &clusters);
        if lens.len() < 3 {
            continue;
        }
        let med_len = median_usize(&lens);
        if med_len < 4 {
            continue;
        }
        let cv = cv_of_lengths(&lens);
        if cv > 1.15 {
            continue;
        }
        let ent_max = p.ent_fwd[c].max(p.ent_bwd[c]);
        let ent_min = p.ent_fwd[c].min(p.ent_bwd[c]);
        if ent_max < 0.25 {
            continue;
        }
        let cnt = p.class_counts[c] as f32;
        let div_ratio = ((p.deg_in[c] + p.deg_out[c]) as f32) / (2.0 * cnt).max(1.0);
        let mut adj_ws = 0usize;
        if let Some(ws) = word_sep {
            for &pos in &p.class_positions[c] {
                let left_ws = pos > 0 && p.classes[pos - 1] == ws;
                let right_ws = pos + 1 < p.len && p.classes[pos + 1] == ws;
                if left_ws || right_ws {
                    adj_ws += 1;
                }
            }
        }
        let adj_ws_ratio = (adj_ws as f32) / cnt.max(1.0);
        let mut det_prev = false;
        for prev in 0..v {
            if prev != c && p.out_tot[prev] >= 2 && p.p_fwd(prev, c) > 0.65 {
                det_prev = true;
                break;
            }
        }

        let mut frame_bonus = 0.0f32;
        let units_probe = probe_units(p.len, &clusters);
        if units_probe.len() >= 3 {
            let mut best_frame = 0.0f32;
            for f in 0..v {
                if f == c || Some(f) == word_sep {
                    continue;
                }
                if p.class_counts[f] < 2 || p.class_counts[f] > units_probe.len() * 2 {
                    continue;
                }
                let mut exact_one = 0usize;
                let mut rel_sum = 0.0f32;
                let mut rel_sq = 0.0f32;
                for &(us, ue) in &units_probe {
                    let ul = ue.saturating_sub(us);
                    if ul < 3 {
                        continue;
                    }
                    let mut fc = 0usize;
                    let mut fpos = 0usize;
                    for i in us..ue {
                        if p.classes[i] == f {
                            fc += 1;
                            fpos = i - us;
                        }
                    }
                    if fc == 1 {
                        exact_one += 1;
                        let r = (fpos as f32) / (ul as f32);
                        rel_sum += r;
                        rel_sq += r * r;
                    }
                }
                let frac = (exact_one as f32) / (units_probe.len() as f32);
                if frac >= 0.50 && exact_one >= 2 {
                    let rm = rel_sum / (exact_one as f32);
                    let rv = (rel_sq / (exact_one as f32) - rm * rm).max(0.0).sqrt();
                    if rm <= 0.48 && rv <= 0.22 {
                        let fs = frac * (1.0 - rv);
                        if fs > best_frame {
                            best_frame = fs;
                        }
                    }
                }
            }
            frame_bonus = best_frame;
        }

        let bnd_lift = (mean_bnd[c] - global_bnd).max(0.0);
        let is_plausible = if word_sep.is_some() {
            (frame_bonus >= 0.45 && nc >= 2)
                || (nc >= 3
                    && (adj_ws_ratio >= 0.72
                        || det_prev
                        || bnd_lift > 0.12
                        || (div_ratio >= 0.75 && med_len >= 8)))
        } else {
            frame_bonus > 0.35
                || det_prev
                || bnd_lift > 0.08
                || (div_ratio >= 0.72 && ent_min >= 0.20)
        };
        if !is_plausible {
            continue;
        }

        let mut inner_penalty = 1.0f32;
        if p.ent_fwd[c] < 0.15 {
            for nxt in 0..v {
                if nxt != c
                    && Some(nxt) != word_sep
                    && p.p_fwd(c, nxt) > 0.75
                    && p.ent_fwd[nxt] > 0.35
                {
                    inner_penalty = 0.55;
                    break;
                }
            }
        }
        let outer_bonus = if det_prev { 0.45 } else { 0.0 };
        let ws_bonus = if word_sep.is_some() {
            0.55 * adj_ws_ratio
        } else {
            0.0
        };
        let balance = 1.0 / (1.0 + cv);
        let ent_score = ent_max + 0.45 * ent_min;
        let score = inner_penalty
            * balance
            * (0.55 * ent_score + 0.35 * div_ratio + 0.85 * frame_bonus + ws_bonus + outer_bonus)
            * (0.75 + 0.75 * mean_bnd[c]);
        if score > best_rs_score {
            best_rs_score = score;
            record_sep = Some(c);
        }
    }

    // 3. Découverte de field_sep (ex. ":" entre en-tête et définition)
    let mut field_sep: Option<usize> = None;
    if let Some(rs) = record_sep {
        let clusters = non_adjacent_clusters(&p.class_positions[rs]);
        let units_probe = probe_units(p.len, &clusters);
        if units_probe.len() >= 3 {
            let mut best_fs_score = 0.0f32;
            for f in 0..v {
                if f == rs || Some(f) == word_sep {
                    continue;
                }
                if p.class_counts[f] < 2 || p.class_counts[f] > units_probe.len() * 2 {
                    continue;
                }
                let mut exact_one = 0usize;
                let mut rel_sum = 0.0f32;
                let mut rel_sq = 0.0f32;
                for &(us, ue) in &units_probe {
                    let ul = ue.saturating_sub(us);
                    if ul < 3 {
                        continue;
                    }
                    let mut fc = 0usize;
                    let mut fpos = 0usize;
                    for i in us..ue {
                        if p.classes[i] == f {
                            fc += 1;
                            fpos = i - us;
                        }
                    }
                    if fc == 1 {
                        exact_one += 1;
                        let r = (fpos as f32) / (ul as f32);
                        rel_sum += r;
                        rel_sq += r * r;
                    }
                }
                let frac = (exact_one as f32) / (units_probe.len() as f32);
                if frac < 0.50 || exact_one < 2 {
                    continue;
                }
                let rm = rel_sum / (exact_one as f32);
                let rv = (rel_sq / (exact_one as f32) - rm * rm).max(0.0).sqrt();
                if rm > 0.45 || rv > 0.20 {
                    continue;
                }
                if let Some(ws) = word_sep {
                    let mut interior = 0usize;
                    for &pos in &p.class_positions[f] {
                        let left_in = pos > 0 && p.classes[pos - 1] != ws && p.classes[pos - 1] != rs;
                        let right_in =
                            pos + 1 < p.len && p.classes[pos + 1] != ws && p.classes[pos + 1] != rs;
                        if left_in && right_in {
                            interior += 1;
                        }
                    }
                    if (interior as f32) / (p.class_counts[f] as f32) > 0.45 {
                        continue;
                    }
                }
                let score = frac * (1.0 - rv) * (1.0 - 0.5 * rm);
                if score > best_fs_score {
                    best_fs_score = score;
                    field_sep = Some(f);
                }
            }
        }
    }

    // 4. Découverte de la ponctuation de bord émergente
    let mut edge_trim = vec![false; v];
    if let Some(ws) = word_sep {
        for c in 0..v {
            if c == ws || Some(c) == record_sep || Some(c) == field_sep {
                continue;
            }
            let cnt = p.class_counts[c];
            if cnt < 2 {
                continue;
            }
            let mut at_edge = 0usize;
            for &pos in &p.class_positions[c] {
                let left_b =
                    pos == 0 || p.classes[pos - 1] == ws || Some(p.classes[pos - 1]) == record_sep;
                let right_b = pos + 1 == p.len
                    || p.classes[pos + 1] == ws
                    || Some(p.classes[pos + 1]) == record_sep;
                if left_b || right_b {
                    at_edge += 1;
                }
            }
            let ratio = (at_edge as f32) / (cnt as f32);
            if ratio >= 0.85 && (p.deg_in[c] >= 2 || p.deg_out[c] >= 2) {
                edge_trim[c] = true;
            }
        }
    }

    EmergentDelimiters {
        record_sep,
        field_sep,
        word_sep,
        edge_trim,
    }
}

pub fn split_units(p: &Perception, delims: &EmergentDelimiters) -> Vec<UnitSpan> {
    if p.len == 0 {
        return Vec::new();
    }
    let Some(rs) = delims.record_sep else {
        return vec![UnitSpan {
            start: 0,
            end: p.len,
            body_start: 0,
            has_field_sep: false,
        }];
    };
    let mut units = Vec::new();
    let mut i = 0usize;
    while i < p.len {
        while i < p.len && p.classes[i] == rs {
            i += 1;
        }
        if i >= p.len {
            break;
        }
        let raw_start = i;
        while i < p.len && p.classes[i] != rs {
            i += 1;
        }
        let mut s = raw_start;
        let mut e = i;
        if let Some(ws) = delims.word_sep {
            while s < e && p.classes[s] == ws {
                s += 1;
            }
            while e > s && p.classes[e - 1] == ws {
                e -= 1;
            }
        }
        if s >= e {
            continue;
        }
        let mut body_start = s;
        let mut has_field_sep = false;
        if let Some(fs) = delims.field_sep {
            let mut count_fs = 0usize;
            let mut first_fs = 0usize;
            for k in s..e {
                if p.classes[k] == fs {
                    if count_fs == 0 {
                        first_fs = k;
                    }
                    count_fs += 1;
                }
            }
            if count_fs == 1 && first_fs > s && first_fs + 1 < e {
                let mut bs = first_fs + 1;
                if let Some(ws) = delims.word_sep {
                    while bs < e && p.classes[bs] == ws {
                        bs += 1;
                    }
                }
                if bs < e {
                    body_start = bs;
                    has_field_sep = true;
                }
            }
        }
        units.push(UnitSpan {
            start: s,
            end: e,
            body_start,
            has_field_sep,
        });
    }
    if units.is_empty() {
        vec![UnitSpan {
            start: 0,
            end: p.len,
            body_start: 0,
            has_field_sep: false,
        }]
    } else {
        units
    }
}

/// Extrait les unités émergentes (tokens si word_sep détecté, sinon octets) et leurs classes
/// d'équivalence locales par égalité exacte (sans collision de hash).
pub fn unit_token_spans(
    p: &Perception,
    delims: &EmergentDelimiters,
    u: &UnitSpan,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    if let Some(ws) = delims.word_sep {
        let fs = delims.field_sep;
        let mut raw_spans = Vec::new();
        let mut cur = u.body_start;
        while cur < u.end {
            while cur < u.end && (p.classes[cur] == ws || Some(p.classes[cur]) == fs) {
                cur += 1;
            }
            if cur >= u.end {
                break;
            }
            let ts = cur;
            while cur < u.end && p.classes[cur] != ws && Some(p.classes[cur]) != fs {
                cur += 1;
            }
            let mut s = ts;
            let mut e = cur;
            while s < e && delims.edge_trim[p.classes[s]] {
                s += 1;
            }
            while e > s && delims.edge_trim[p.classes[e - 1]] {
                e -= 1;
            }
            if s < e {
                raw_spans.push((s, e));
            }
        }
        if raw_spans.len() >= 2 {
            let mut buckets: HashMap<u64, Vec<(usize, usize, usize)>> = HashMap::new();
            let mut next_id = 0usize;
            let mut loc = Vec::with_capacity(raw_spans.len());
            for &(s, e) in &raw_spans {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &c in &p.classes[s..e] {
                    h ^= c as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                let list = buckets.entry(h).or_default();
                let mut found = None;
                for &(rs, re, id) in list.iter() {
                    if p.classes[rs..re] == p.classes[s..e] {
                        found = Some(id);
                        break;
                    }
                }
                let id = match found {
                    Some(id) => id,
                    None => {
                        let id = next_id;
                        next_id += 1;
                        list.push((s, e, id));
                        id
                    }
                };
                loc.push(id);
            }
            return (raw_spans, loc);
        }
    }
    let ul = u.end.saturating_sub(u.body_start);
    let mut spans = Vec::with_capacity(ul);
    let mut loc = Vec::with_capacity(ul);
    let mut map = [usize::MAX; 256];
    let mut next_id = 0usize;
    for pos in u.body_start..u.end {
        let c = p.classes[pos];
        let lc = if map[c] == usize::MAX {
            let id = next_id;
            map[c] = id;
            next_id += 1;
            id
        } else {
            map[c]
        };
        spans.push((pos, pos + 1));
        loc.push(lc);
    }
    (spans, loc)
}

#[inline]
fn pack_ngram(tag: u64, classes: &[usize]) -> u64 {
    let mut h = tag << 56;
    for (k, &c) in classes.iter().enumerate() {
        h |= ((c as u64) & 0xFF) << (k * 8);
    }
    h
}

#[inline]
fn hash_word_classes(classes: &[usize]) -> u64 {
    let mut buf = [0u8; 64];
    if classes.len() <= buf.len() {
        for (i, &c) in classes.iter().enumerate() {
            buf[i] = c as u8;
        }
        0x0100_0000_0000_0000 ^ (fnv1a64(&buf[..classes.len()]) & 0x00FF_FFFF_FFFF_FFFF)
    } else {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &c in classes {
            h ^= c as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        0x0100_0000_0000_0000 ^ (h & 0x00FF_FFFF_FFFF_FFFF)
    }
}

pub fn extract_span_motifs(
    p: &Perception,
    delims: &EmergentDelimiters,
    units: &[UnitSpan],
) -> Vec<SpanMotifs> {
    let mut out = Vec::with_capacity(units.len());
    let has_ws = delims.word_sep.is_some();
    for u in units {
        let mut weights: HashMap<u64, f32> = HashMap::new();
        let mut head_weights: HashMap<u64, f32> = HashMap::new();
        let add_motif = |map: &mut HashMap<u64, f32>, key: u64, w: f32| {
            let entry = map.entry(key).or_insert(0.0);
            *entry += w;
        };
        let mut push_token = |slice: &[usize], in_head: bool| {
            if slice.is_empty() {
                return;
            }
            let wk = hash_word_classes(slice);
            add_motif(&mut weights, wk, 1.0);
            if in_head {
                add_motif(&mut head_weights, wk, 1.0);
            }
            if slice.len() >= 4 {
                let n4 = slice.len() - 3;
                let w4 = 0.35 / (n4 as f32).sqrt();
                for k in 0..n4 {
                    let g4 = pack_ngram(0x04, &slice[k..k + 4]);
                    add_motif(&mut weights, g4, w4);
                    if in_head {
                        add_motif(&mut head_weights, g4, w4);
                    }
                }
            }
            if slice.len() >= 5 {
                let n5 = slice.len() - 4;
                let w5 = 0.40 / (n5 as f32).sqrt();
                for k in 0..n5 {
                    let g5 = pack_ngram(0x05, &slice[k..k + 5]);
                    add_motif(&mut weights, g5, w5);
                    if in_head {
                        add_motif(&mut head_weights, g5, w5);
                    }
                }
            }
        };
        let head_end = if u.has_field_sep {
            u.body_start
        } else {
            u.start
        };
        if has_ws {
            let ws = delims.word_sep.unwrap_or(usize::MAX);
            let fs = delims.field_sep;
            let mut cur = u.start;
            while cur < u.end {
                while cur < u.end && (p.classes[cur] == ws || Some(p.classes[cur]) == fs) {
                    cur += 1;
                }
                if cur >= u.end {
                    break;
                }
                let t_start = cur;
                while cur < u.end && p.classes[cur] != ws && Some(p.classes[cur]) != fs {
                    cur += 1;
                }
                let mut s = t_start;
                let mut e = cur;
                while s < e && delims.edge_trim[p.classes[s]] {
                    s += 1;
                }
                while e > s && delims.edge_trim[p.classes[e - 1]] {
                    e -= 1;
                }
                if s < e {
                    let in_head = u.has_field_sep && s < head_end;
                    push_token(&p.classes[s..e], in_head);
                }
            }
        } else {
            let seg = &p.classes[u.start..u.end];
            let head_len = head_end.saturating_sub(u.start);
            for order in [2usize, 3, 4] {
                if seg.len() >= order {
                    let w = if order == 4 {
                        0.7
                    } else if order == 3 {
                        0.5
                    } else {
                        0.25
                    };
                    let tag = order as u64;
                    for k in 0..=(seg.len() - order) {
                        if Some(seg[k]) == delims.field_sep {
                            continue;
                        }
                        let mk = pack_ngram(tag, &seg[k..k + order]);
                        add_motif(&mut weights, mk, w);
                        if u.has_field_sep && k < head_len {
                            add_motif(&mut head_weights, mk, w);
                        }
                    }
                }
            }
        }
        out.push(SpanMotifs {
            weights,
            head_weights,
        });
    }
    out
}