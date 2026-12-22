use crate::rng::Rng;

pub fn t_max(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    if len <= 2 {
        return len;
    }
    let mut t = (((8.0 * len as f64 + 1.0).sqrt() - 1.0) * 0.5).floor() as usize;
    while (t + 1) * (t + 2) / 2 <= len {
        t += 1;
    }
    while t * (t + 1) / 2 > len {
        t -= 1;
    }
    t
}

pub fn decode_train(a: &[usize]) -> Vec<usize> {
    let t = a.len();
    let mut suffix = 0usize;
    let mut deltas = vec![0usize; t];
    for idx in (0..t).rev() {
        suffix += a[idx];
        deltas[idx] = (t - idx) + suffix;
    }
    deltas
}

pub fn encode_train(deltas: &[usize]) -> Option<Vec<usize>> {
    let t = deltas.len();
    if t == 0 {
        return Some(Vec::new());
    }
    if *deltas.last()? < 1 {
        return None;
    }
    let mut a = vec![0usize; t];
    a[t - 1] = deltas[t - 1] - 1;
    for i in 0..t - 1 {
        if deltas[i] <= deltas[i + 1] {
            return None;
        }
        a[i] = deltas[i] - deltas[i + 1] - 1;
    }
    Some(a)
}

pub fn is_strictly_decreasing(deltas: &[usize]) -> bool {
    deltas.iter().all(|&d| d >= 1) && deltas.windows(2).all(|w| w[0] > w[1])
}

pub fn sample_train(len: usize, max_steps: Option<usize>, rng: &mut Rng) -> Vec<usize> {
    match len {
        0 => Vec::new(),
        1 => vec![1],
        2 => vec![1, 1],
        _ => {
            let hi = max_steps.map_or(t_max(len), |m| m.clamp(2, t_max(len)));
            let t = rng.between(2, hi);
            let mut rem = len - t * (t + 1) / 2;
            let mut a = vec![0usize; t];
            for k in (2..=t).rev() {
                if rem < k {
                    continue;
                }
                if k == t && rng.chance(0.6) {
                    continue;
                }
                let cap = rem / k;
                let chosen = if rng.chance(0.5) {
                    rng.below((cap / 2).max(1) + 1)
                } else {
                    rng.below(cap + 1)
                };
                a[k - 1] = chosen;
                rem -= k * chosen;
            }
            a[0] = rem;
            decode_train(&a)
        }
    }
}

pub fn sample_inf(len: usize, rng: &mut Rng) -> Vec<usize> {
    match len {
        0 => Vec::new(),
        1 => vec![1],
        _ => match rng.below(4) {
            0 => vec![len],
            1 => vec![1; len],
            _ => {
                let mut deltas = Vec::new();
                let mut rem = len;
                while rem > 0 {
                    let take = rng.between(1, rem.min(len.div_ceil(2).max(1)));
                    deltas.push(take);
                    rem -= take;
                }
                deltas
            }
        },
    }
}