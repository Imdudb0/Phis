use crate::math::Rng;

#[derive(Clone, Debug)]
pub struct CausalEpisode {
    pub bytes: Vec<u8>,
    pub g_true: Vec<f32>,
    pub parent_true: Vec<usize>,
    pub mode_hist_true: f32,
}

fn sample_byte_bijection(rng: &mut Rng, count: usize) -> Vec<u8> {
    let mut pool: Vec<u8> = (0u8..=255u8).collect();
    for i in 0..count {
        let j = rng.range_usize(i, pool.len());
        pool.swap(i, j);
    }
    pool.truncate(count);
    pool
}

/// Produit un épisode causal aléatoire dont les valeurs d'octets sont arbitrairement permutées.
pub fn sample_episode(rng: &mut Rng, max_len: usize, max_width: usize) -> CausalEpisode {
    let n = rng.range_usize(5, max_len + 1);
    let kind = rng.range_usize(0, 9);

    let (slots, g_true, parent_true, mode_hist_true) = match kind {
        // 0: Périodique de période p quelconque (1..=14)
        0 => {
            let max_p = (n / 2).max(1).min(14);
            let p = rng.range_usize(1, max_p + 1);
            let k = rng.range_usize(1, (p + 1).min(max_width).max(2));
            let mut seed = Vec::with_capacity(p);
            for _ in 0..p {
                seed.push(rng.range_usize(0, k));
            }
            let mut slots = Vec::with_capacity(n);
            let mut g_true = Vec::with_capacity(n);
            let mut parent_true = Vec::with_capacity(n);
            for i in 0..n {
                slots.push(seed[i % p]);
                if i < p {
                    g_true.push(1.0);
                    parent_true.push(i);
                } else {
                    g_true.push(0.0);
                    parent_true.push(i - p);
                }
            }
            (slots, g_true, parent_true, 0.0)
        }
        // 1: Miroir / Palindrome (ABCCBA ou ABCBA répété)
        1 => {
            let max_p = (n / 2).max(2).min(10);
            let p = rng.range_usize(2, max_p + 1);
            let odd_center = rng.range_usize(0, 2) == 1 && p >= 2;
            let k = rng.range_usize(2, (p + 1).min(max_width).max(3));
            let mut seed = Vec::with_capacity(p);
            for _ in 0..p {
                seed.push(rng.range_usize(0, k));
            }
            let mut cycle = seed.clone();
            let rev_start = if odd_center { p - 1 } else { p };
            for i in (0..rev_start).rev() {
                cycle.push(seed[i]);
            }
            let clen = cycle.len();
            let mut slots = Vec::with_capacity(n);
            let mut g_true = Vec::with_capacity(n);
            let mut parent_true = Vec::with_capacity(n);
            for i in 0..n {
                let pos = i % clen;
                slots.push(cycle[pos]);
                if i < p {
                    g_true.push(1.0);
                    parent_true.push(i);
                } else if i < clen {
                    g_true.push(0.0);
                    let mirror_src = clen - 1 - i;
                    parent_true.push(mirror_src.min(i));
                } else {
                    g_true.push(0.0);
                    parent_true.push(i - clen);
                }
            }
            (slots, g_true, parent_true, 0.0)
        }
        // 2: Dilatation / Répétition locale (AAABBBCCC...)
        2 => {
            let d = rng.range_usize(2, 5);
            let p = (n / d).max(2).min(8);
            let k = rng.range_usize(2, p.min(max_width).max(3));
            let mut seed = Vec::with_capacity(p);
            for _ in 0..p {
                seed.push(rng.range_usize(0, k));
            }
            let mut slots = Vec::with_capacity(n);
            let mut g_true = Vec::with_capacity(n);
            let mut parent_true = Vec::with_capacity(n);
            for i in 0..n {
                let block = (i / d) % p;
                slots.push(seed[block]);
                if i % d == 0 && i < p * d {
                    g_true.push(1.0);
                    parent_true.push(i);
                } else if i > 0 && slots[i] == slots[i - 1] {
                    g_true.push(0.0);
                    parent_true.push(i - 1);
                } else {
                    g_true.push(0.0);
                    parent_true.push(i.saturating_sub(p * d));
                }
            }
            (slots, g_true, parent_true, 0.0)
        }
        // 3: Permutation cyclique / morphisme de rôles par bloc (ABC BCA CAB ...)
        3 => {
            let k = rng.range_usize(2, 6.min(max_width).max(3));
            let p = rng.range_usize(2, k.min(n / 2).max(2) + 1);
            let mut perm_op: Vec<usize> = (0..k).collect();
            rng.shuffle_slice(&mut perm_op);
            let mut seed = Vec::with_capacity(p);
            for _ in 0..p {
                seed.push(rng.range_usize(0, k));
            }
            let mut slots = Vec::with_capacity(n);
            let mut g_true = Vec::with_capacity(n);
            let mut parent_true = Vec::with_capacity(n);
            let mut cur_block = seed.clone();
            for i in 0..n {
                let pos = i % p;
                if i > 0 && pos == 0 {
                    for v in &mut cur_block {
                        *v = perm_op[*v];
                    }
                }
                slots.push(cur_block[pos]);
                if i < p {
                    g_true.push(1.0);
                    parent_true.push(i);
                } else {
                    g_true.push(0.0);
                    parent_true.push(i - p);
                }
            }
            (slots, g_true, parent_true, 0.0)
        }
        // 4: Grille 2D avec parité/décalage et séparateur optionnel
        4 => {
            let cols = rng.range_usize(2, 6);
            let has_sep = rng.range_usize(0, 2) == 1;
            let stride = if has_sep { cols + 1 } else { cols };
            let k_data = rng.range_usize(2, 4);
            let sep_sym = k_data;
            let mut perm_row: Vec<usize> = (0..k_data).collect();
            rng.shuffle_slice(&mut perm_row);

            let mut row0 = Vec::with_capacity(stride);
            for _ in 0..cols {
                row0.push(rng.range_usize(0, k_data));
            }
            if has_sep {
                row0.push(sep_sym);
            }

            let mut slots = Vec::with_capacity(n);
            let mut g_true = Vec::with_capacity(n);
            let mut parent_true = Vec::with_capacity(n);
            let mut cur_row = row0;
            for i in 0..n {
                let c = i % stride;
                if i > 0 && c == 0 {
                    for x in 0..cols {
                        cur_row[x] = perm_row[cur_row[x]];
                    }
                }
                slots.push(cur_row[c]);
                if i < stride {
                    g_true.push(1.0);
                    parent_true.push(i);
                } else {
                    g_true.push(0.0);
                    parent_true.push(i - stride);
                }
            }
            (slots, g_true, parent_true, 0.0)
        }
        // 5: Morphisme de substitution / L-System (ex: A->AB, B->A ou Thue-Morse)
        5 => {
            let k = rng.range_usize(2, 4.min(max_width).max(2));
            let mut rules: Vec<Vec<usize>> = Vec::with_capacity(k);
            for a in 0..k {
                let rlen = if a == 0 || rng.range_usize(0, 2) == 0 {
                    2
                } else {
                    1
                };
                let mut rhs = Vec::with_capacity(rlen);
                for r in 0..rlen {
                    rhs.push((a + r + rng.range_usize(0, k)) % k);
                }
                rules.push(rhs);
            }
            let init_sym = rng.range_usize(0, k);
            let mut slots = vec![init_sym];
            let mut parent_true = vec![0usize];
            let mut rd = 0usize;
            while slots.len() < n && rd < slots.len() {
                let sym = slots[rd];
                for &out_s in &rules[sym] {
                    if slots.len() >= n {
                        break;
                    }
                    slots.push(out_s);
                    parent_true.push(rd);
                }
                rd += 1;
            }
            while slots.len() < n {
                slots.push(init_sym);
                parent_true.push(0);
            }
            let mut g_true = vec![0.0; n];
            g_true[0] = 1.0;
            (slots, g_true, parent_true, 1.0)
        }
        // 6: Chaîne déterministe à états finis (s_{t+1} = F(s_t))
        6 => {
            let k = rng.range_usize(3, 8.min(max_width).max(4));
            let mut next_fn: Vec<usize> = (0..k).collect();
            rng.shuffle_slice(&mut next_fn);
            let mut cur = rng.range_usize(0, k);
            let mut slots = Vec::with_capacity(n);
            let mut g_true = Vec::with_capacity(n);
            let mut parent_true = Vec::with_capacity(n);
            for i in 0..n {
                slots.push(cur);
                g_true.push(if i == 0 { 1.0 } else { 0.0 });
                parent_true.push(i.saturating_sub(1));
                cur = next_fn[cur];
            }
            (slots, g_true, parent_true, 0.0)
        }
        // 7: Saut de régime causal (motif1 puis motif2)
        7 => {
            let split = rng.range_usize(n / 3, (2 * n) / 3).max(2);
            let p1 = rng.range_usize(1, 4.min(split).max(1) + 1);
            let p2 = rng.range_usize(1, 4.min(n - split).max(1) + 1);
            let k1 = rng.range_usize(2, 4);
            let k2 = rng.range_usize(2, 4);
            let s1: Vec<usize> = (0..p1).map(|_| rng.range_usize(0, k1)).collect();
            let s2: Vec<usize> = (0..p2).map(|_| k1 + rng.range_usize(0, k2)).collect();

            let mut slots = Vec::with_capacity(n);
            let mut g_true = Vec::with_capacity(n);
            let mut parent_true = Vec::with_capacity(n);
            for i in 0..n {
                if i < split {
                    slots.push(s1[i % p1]);
                    if i < p1 {
                        g_true.push(1.0);
                        parent_true.push(i);
                    } else {
                        g_true.push(0.0);
                        parent_true.push(i - p1);
                    }
                } else {
                    let j = i - split;
                    slots.push(s2[j % p2]);
                    if j < p2 {
                        g_true.push(1.0);
                        parent_true.push(i);
                    } else {
                        g_true.push(0.0);
                        parent_true.push(i - p2);
                    }
                }
            }
            (slots, g_true, parent_true, 0.0)
        }
        // 8: Bruit incompressible (chaque position est sa propre origine irréductible)
        _ => {
            let k = rng.range_usize(3, 12.min(max_width).max(4));
            let mut slots = Vec::with_capacity(n);
            let mut g_true = Vec::with_capacity(n);
            let mut parent_true = Vec::with_capacity(n);
            for i in 0..n {
                slots.push(rng.range_usize(0, k));
                g_true.push(1.0);
                parent_true.push(i);
            }
            (slots, g_true, parent_true, 0.0)
        }
    };

    let distinct_max = slots.iter().copied().max().unwrap_or(0) + 1;
    let byte_map = sample_byte_bijection(rng, distinct_max.max(1));
    let bytes: Vec<u8> = slots.iter().map(|&s| byte_map[s]).collect();

    CausalEpisode {
        bytes,
        g_true,
        parent_true,
        mode_hist_true,
    }
}