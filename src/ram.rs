use crate::config::{Arch, RamLayout};
use crate::mat::Real;
use crate::reconstruction::segment_len;
const FALLBACK: u64 = 1 << 30;
const NODE: u128 = 128;
#[derive(Clone, Copy, Debug)]
pub struct Ram {
    pub limit: u64,
    pub layout: RamLayout,
    pub arch: Arch,
}
#[derive(Clone, Copy, Debug)]
pub struct Load {
    pub view: usize,
    pub view_sym: usize,
    pub eval: usize,
    pub eval_sym: usize,
}
impl Ram {
    fn widths(&self) -> (u64, u64, u64) {
        let RamLayout { bin, flt, idx, .. } = self.layout;
        (bin.into(), flt.into(), idx.into())
    }
    pub fn target(&self, eval: usize, eval_sym: usize) -> u64 {
        let a = self.arch;
        let (h, ch) = (eval as u128, eval_sym as u128);
        let scalars = h * ch + abstraction(a, h, ch);
        let nodes = 3 * a.m_lag as u128 + 64;
        let width = u128::from(self.layout.flt).max(std::mem::size_of::<Real>() as u128);
        u64::try_from(scalars * width + nodes * NODE).unwrap_or(u64::MAX)
    }
    pub fn fits(&self, total: u64) -> bool {
        total <= self.limit
    }
    pub fn obs(&self, rows: usize, c_sym: usize) -> u64 {
        let (bin, _, idx) = self.widths();
        bin * (rows as u64 + c_sym as u64) + 5 * idx
    }
    pub fn obs_room(&self, rows: usize, c_sym: usize, other: u64) -> usize {
        let used = self.obs(rows, c_sym).saturating_add(other);
        let room = self.limit.saturating_sub(used) / self.widths().0;
        usize::try_from(room).unwrap_or(usize::MAX)
    }
    pub fn rel(&self, r: usize, c: usize) -> u64 {
        let (_, flt, idx) = self.widths();
        let (r, c) = (r as u64, c as u64);
        let squares = r.saturating_mul(r).saturating_mul(self.arch.k_f as u64);
        let cells = squares.saturating_add(r.saturating_mul(c + self.arch.d as u64));
        cells.saturating_mul(flt).saturating_add(idx)
    }
    pub fn snap(&self, rho: usize, ell: usize) -> u64 {
        let (bin, flt, idx) = self.widths();
        let kept = (self.arch.d_abs + self.arch.d_h + 7) as u64;
        self.rel(rho, ell) + bin * (ell as u64 + 1) + flt * kept + 2 * idx
    }
    pub fn best(&self, rho: usize, ell: usize) -> u64 {
        let (bin, flt, _) = self.widths();
        let summary = flt * (self.arch.d_h + 7) as u64;
        self.rel(rho, ell) + bin * ell as u64 + summary
    }
    pub fn encoding(&self, view: usize) -> u64 {
        let a = self.arch;
        let w = |x: usize| x as u128;
        let (n, dh, heads, kh) = (w(view), w(a.d_h), w(a.n_heads), w(a.k_h));
        let offsets = (2 * n).saturating_sub(1);
        let layer = 23 * n * dh + heads * offsets * (3 * w(a.d_rb) + 2);
        let refine = 12 * kh * dh + 2 * n * dh;
        self.reserve(
            offsets * (1 + w(a.s_pos))
                + n * (w(a.m_lag) + 8 + 2 * dh)
                + w(a.n_enc) * layer
                + w(a.n_ref) * refine
                + (17 * kh + 3) * dh,
        )
    }
    pub fn work(&self, load: Load, r: usize, c: usize) -> u64 {
        let a = self.arch;
        let w = |x: usize| x as u128;
        let (d, dh, kf, kh) = (w(a.d), w(a.d_h), w(a.k_f), w(a.k_h));
        let (n, cn, h, ch) = (w(load.view), w(load.view_sym), w(load.eval), w(load.eval_sym));
        let (rr, cc) = (w(r), w(c));
        let kept = (n + kh + 1) * dh;
        let shared = n * (cn + dh) + (rr + cc) * (dh + 5 + 7 * w(a.d_pos) / 2);
        let track = kf * rr * rr
            + 4 * rr * cc
            + ((7 + 4 * kf) * dh + 5 * d + 12 * kf + 3) * rr
            + (15 * dh + 3) * cc
            + 2 * cc * cn
            + 4 * n * dh
            + 3 * dh
            + 16 * kf;
        let target = h * ch + abstraction(a, h, ch);
        let tracks = kh * (track + check(a, h, ch, rr, cc));
        self.reserve(kept + shared + target + tracks + scratch(a, load.eval, rr, cc))
    }
    pub fn audit(&self, load: Load, rho: usize, ell: usize) -> u64 {
        let a = self.arch;
        let w = |x: usize| x as u128;
        let (h, ch, rr, cc) = (w(load.eval), w(load.eval_sym), w(rho), w(ell));
        let frozen = cc * ch + w(a.d_h) + 5 * w(a.d_abs) + 24;
        let target = h * ch + abstraction(a, h, ch);
        self.reserve(target + check(a, h, ch, rr, cc) + scratch(a, load.eval, rr, cc) + frozen)
    }
    pub fn growth(
        &self,
        (r, c): (usize, usize),
        (dr, dc): (usize, usize),
        load: Load,
        rem: u64,
    ) -> (usize, usize) {
        let ok = |a: usize, b: usize| {
            self.rel(r + a, c + b).saturating_add(self.work(load, r + a, c + b)) <= rem
        };
        for (a, b) in [(dr, dc), (dr, 0), (0, dc)] {
            if a + b > 0 && ok(a, b) {
                return (a, b);
            }
        }
        match (1..dr).rev().find(|&a| ok(a, 0)) {
            Some(a) => (a, 0),
            None => (0, (1..dc).rev().find(|&b| ok(0, b)).unwrap_or(0)),
        }
    }
    fn reserve(&self, scalars: u128) -> u64 {
        let width = u128::from(self.layout.flt).max(std::mem::size_of::<Real>() as u128);
        u64::try_from(scalars * width + tape_nodes(self.arch) * NODE).unwrap_or(u64::MAX)
    }
    pub fn cache(&self, seen: usize, rho: usize, ell: usize) -> u64 {
        let (bin, flt, idx) = self.widths();
        flt.saturating_mul((rho as u64).saturating_mul(self.arch.d as u64).saturating_add(1))
            .saturating_add(idx.saturating_mul((ell as u64).saturating_add(2)))
            .saturating_add(bin.saturating_mul(seen as u64))
    }
}
fn abstraction(a: Arch, h: u128, c: u128) -> u128 {
    let w = |x: usize| x as u128;
    let (lag, pos, dr) = (w(a.m_lag), w(a.b_pos), w(a.d_r));
    h * c * (2 * lag + 2)
        + h * (2 * lag + pos + 8 * dr + 12)
        + c * (pos + 6)
        + (2 * pos * pos + pos + 4 * dr + 2 * lag + w(a.d_psi()) + 8 * w(a.d_abs) + 10)
}
fn check(a: Arch, h: u128, ch: u128, r: u128, c: u128) -> u128 {
    let w = |x: usize| x as u128;
    let head = 3 * w(a.d_h) + 2 * w(a.d_abs) + w(a.d_critic()) + 3 * w(a.d_v) + 34;
    abstraction(a, h, ch) + (2 * h + 1) * c + c * ch + 2 * h * (ch + 1) + w(a.k_f) * r + head
}
fn scratch(a: Arch, h: usize, r: u128, c: u128) -> u128 {
    let states = segment_len(h) + 2 * a.k_f + 12;
    h as u128 * c + states as u128 * r * a.d as u128 + 2 * (r + c)
}
fn tape_nodes(a: Arch) -> u128 {
    let w = |x: usize| x as u128;
    let theta = 77 + 11 * w(a.k_f) + w(a.n_enc) * (10 + 6 * w(a.n_heads)) + 10 * w(a.n_ref);
    let hyp = 15 + w(a.n_enc) * (5 * w(a.n_heads) + 14) + 14 * w(a.n_ref);
    let shared = 2 * w(a.d_pos) + 5 * w(a.m_lag) + 96;
    theta + hyp + shared + w(a.k_h) * (11 * w(a.k_f) + 5 * w(a.m_lag) + 160)
}
pub fn parse_size(text: &str) -> Option<u64> {
    let text = text.trim();
    let shift = match text.chars().last()? {
        'K' | 'k' => 10,
        'M' | 'm' => 20,
        'G' | 'g' => 30,
        _ => 0,
    };
    let digits = if shift == 0 { text } else { &text[..text.len() - 1] };
    digits.trim().parse::<u64>().ok()?.checked_mul(1 << shift)
}
pub fn detect_limit() -> Result<u64, String> {
    if let Ok(text) = std::env::var("PHISHARP_RAM") {
        return parse_size(&text).ok_or_else(|| format!("PHISHARP_RAM invalide : {text}"));
    }
    let kib = std::fs::read_to_string("/proc/meminfo").ok().and_then(|info| {
        let value = info.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?;
        value.split_whitespace().next()?.parse::<u64>().ok()
    });
    Ok(kib.map_or(FALLBACK, |kib| kib.saturating_mul(512)))
}