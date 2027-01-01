//! T2 — Anti-tautologie.
//!
//! L2 (langage d'audit, fixé, constant) :
//!   desc := cadre(n) op inv [patchs]
//!   cadre(n) = gamma(n+1)          -- borne du percept, SYMÉTRIQUE au flux brut
//!   op = 0 (itération pure) | 1 (itération patchée)
//!   inv = gamma(d+1) + d symboles (b bits chacun)
//!   patchs = gamma(e+1) + e * (gamma(i+1) + symbole), e >= 1, d <= i < n, i strictement croissants
//!
//! Flux brut := cadre(n) + n symboles. Même convention des deux côtés.
//! Gate : Explained ssi coût(desc) < coût(brut) STRICTEMENT.
//! Tautologie H=x : d=n, coût = n*b + 1 + gamma(n+1) > n*b => rejet structurel.
//!
//! Théorème anti-mémorisation : chaque patch coûte >= 3+b bits (i>=1 => gamma(i+1)>=3).
//! Donc acceptation => e*(b+3) < n*b => e/n < b/(b+3).
//!
//! Lemme de complétude : pour d fixé, patchs optimaux = désaccords exacts de l'extension
//! d-périodique ; I = x[0..d] WLOG. Le scan d=1..=n est optimal pour L2.
//! « Irréductible » est donc un certificat RELATIF À L2 (pas Kolmogorov — limite assumée).

use crate::residue::{generates, minimal_period};

// ---------- largeur symbole ----------

pub fn symbol_width(alphabet: usize) -> usize {
    let mut w = 0usize;
    let mut cap = 1usize;
    while cap < alphabet {
        cap <<= 1;
        w += 1;
    }
    w.max(1)
}

// ---------- flux de bits matérialisé ----------

pub struct Bits {
    pub bytes: Vec<u8>,
    pub len: usize,
}

impl Bits {
    pub fn new() -> Bits {
        Bits { bytes: Vec::new(), len: 0 }
    }
    pub fn push(&mut self, bit: u8) {
        let idx = self.len / 8;
        if idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if bit & 1 == 1 {
            self.bytes[idx] |= 1 << (7 - (self.len % 8));
        }
        self.len += 1;
    }
    pub fn push_bits(&mut self, value: u64, width: usize) {
        for k in (0..width).rev() {
            self.push(((value >> k) & 1) as u8);
        }
    }
}

impl Default for Bits {
    fn default() -> Bits {
        Bits::new()
    }
}

pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    total: usize,
}

impl<'a> Reader<'a> {
    pub fn new(bits: &'a Bits) -> Reader<'a> {
        Reader { data: &bits.bytes, pos: 0, total: bits.len }
    }
    pub fn bit(&mut self) -> Result<u8, String> {
        if self.pos >= self.total {
            return Err("fin de flux".to_string());
        }
        let b = (self.data[self.pos / 8] >> (7 - (self.pos % 8))) & 1;
        self.pos += 1;
        Ok(b)
    }
    pub fn bits(&mut self, width: usize) -> Result<u64, String> {
        let mut v = 0u64;
        for _ in 0..width {
            v = (v << 1) | self.bit()? as u64;
        }
        Ok(v)
    }
    pub fn gamma(&mut self) -> Result<usize, String> {
        let mut k = 0usize;
        while self.bit()? == 0 {
            k += 1;
            if k > 63 {
                return Err("gamma démesuré".to_string());
            }
        }
        let rest = self.bits(k)?;
        Ok(((1u64 << k) | rest) as usize)
    }
    pub fn exhausted(&self) -> bool {
        self.pos == self.total
    }
}

// ---------- Elias-gamma ----------

pub fn gamma_len(v: usize) -> usize {
    let mut k = 0usize;
    let mut t = v;
    while t > 1 {
        t >>= 1;
        k += 1;
    }
    2 * k + 1
}

pub fn write_gamma(out: &mut Bits, v: usize) {
    debug_assert!(v >= 1);
    let mut k = 0usize;
    let mut t = v;
    while t > 1 {
        t >>= 1;
        k += 1;
    }
    for _ in 0..k {
        out.push(0);
    }
    out.push_bits(v as u64, k + 1);
}

// ---------- coûts (formule fermée, chemin rapide) ----------

pub fn frame_cost(n: usize) -> usize {
    gamma_len(n + 1)
}

pub fn raw_cost(n: usize, w: usize) -> usize {
    frame_cost(n) + n * w
}

pub fn body_cost(d: usize, patches: &[usize], w: usize) -> usize {
    let mut c = 1 + gamma_len(d + 1) + d * w;
    if !patches.is_empty() {
        c += gamma_len(patches.len() + 1);
        for &i in patches {
            c += gamma_len(i + 1) + w;
        }
    }
    c
}

// ---------- description ----------

#[derive(Clone, Debug)]
pub struct Desc {
    pub inv: Vec<u8>,
    pub patches: Vec<(usize, u8)>,
}

pub fn mismatch_positions(x: &[u8], d: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if d == 0 {
        return out;
    }
    for i in d..x.len() {
        if x[i] != x[i % d] {
            out.push(i);
        }
    }
    out
}

pub fn build_desc(x: &[u8], d: usize) -> Desc {
    let patches = mismatch_positions(x, d)
        .into_iter()
        .map(|i| (i, x[i]))
        .collect();
    Desc { inv: x[..d].to_vec(), patches }
}

pub fn encode_raw(x: &[u8], w: usize) -> Bits {
    let mut out = Bits::new();
    write_gamma(&mut out, x.len() + 1);
    for &v in x {
        out.push_bits(v as u64, w);
    }
    out
}

pub fn decode_raw(bits: &Bits, w: usize) -> Result<Vec<u8>, String> {
    let mut r = Reader::new(bits);
    let n = r.gamma()? - 1;
    if n > 1_000_000 {
        return Err("longueur démesurée".to_string());
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(r.bits(w)? as u8);
    }
    if !r.exhausted() {
        return Err("flux brut non épuisé".to_string());
    }
    Ok(out)
}

pub fn encode_desc(n: usize, desc: &Desc, w: usize) -> Bits {
    let mut out = Bits::new();
    write_gamma(&mut out, n + 1);
    let d = desc.inv.len();
    let e = desc.patches.len();
    out.push(if e == 0 { 0 } else { 1 });
    write_gamma(&mut out, d + 1);
    for &v in &desc.inv {
        out.push_bits(v as u64, w);
    }
    if e > 0 {
        write_gamma(&mut out, e + 1);
        for &(i, v) in &desc.patches {
            write_gamma(&mut out, i + 1);
            out.push_bits(v as u64, w);
        }
    }
    out
}

pub fn decode_desc(bits: &Bits, w: usize) -> Result<(usize, Desc), String> {
    let mut r = Reader::new(bits);
    let n = r.gamma()? - 1;
    if n > 1_000_000 {
        return Err("longueur démesurée".to_string());
    }
    let op = r.bit()?;
    let d = r.gamma()? - 1;
    if d > n {
        return Err(format!("invariant plus long que le percept : d={d} > n={n}"));
    }
    let mut inv = Vec::with_capacity(d);
    for _ in 0..d {
        inv.push(r.bits(w)? as u8);
    }
    let mut patches: Vec<(usize, u8)> = Vec::new();
    if op == 1 {
        let e = r.gamma()? - 1;
        if e == 0 {
            return Err("op patché avec e=0 (non canonique)".to_string());
        }
        if e > n {
            return Err("trop de patchs".to_string());
        }
        let mut prev: Option<usize> = None;
        for _ in 0..e {
            let i = r.gamma()? - 1;
            if i < d {
                return Err(format!("patch dans l'invariant : {i} < {d}"));
            }
            if i >= n {
                return Err(format!("patch hors percept : {i} >= {n}"));
            }
            if let Some(p) = prev {
                if i <= p {
                    return Err("patchs non strictement croissants".to_string());
                }
            }
            prev = Some(i);
            let v = r.bits(w)? as u8;
            patches.push((i, v));
        }
    }
    if !r.exhausted() {
        return Err("flux description non épuisé".to_string());
    }
    Ok((n, Desc { inv, patches }))
}

/// Effet causal : appliquer T à I doit rendre le percept.
pub fn replay(n: usize, desc: &Desc) -> Result<Vec<u8>, String> {
    let d = desc.inv.len();
    let mut out = Vec::with_capacity(n);
    if d == 0 {
        if n != 0 {
            return Err("invariant vide sur percept non vide".to_string());
        }
    } else {
        for i in 0..n {
            out.push(desc.inv[i % d]);
        }
    }
    let mut prev: Option<usize> = None;
    for &(i, v) in &desc.patches {
        if i >= n {
            return Err(format!("patch hors percept : {i} >= {n}"));
        }
        if i < d {
            return Err(format!("patch dans l'invariant : {i} < {d}"));
        }
        if let Some(p) = prev {
            if i <= p {
                return Err("patchs non strictement croissants".to_string());
            }
        }
        prev = Some(i);
        out[i] = v;
    }
    Ok(out)
}

// ---------- recherche optimale (deux chemins indépendants) ----------

pub struct Plan {
    pub n: usize,
    pub w: usize,
    pub desc: Desc,
    pub cost: usize,
    pub raw: usize,
}

impl Plan {
    pub fn d(&self) -> usize {
        self.desc.inv.len()
    }
    pub fn e(&self) -> usize {
        self.desc.patches.len()
    }
    pub fn gain(&self) -> isize {
        self.raw as isize - self.cost as isize
    }
    pub fn explained(&self) -> bool {
        self.cost < self.raw
    }
}

/// Chemin rapide : formule fermée, scan exhaustif d=1..=n (d=0 si n=0).
/// Départage : coût strictement moindre, donc plus petit d gagne les égalités.
pub fn best_fast(x: &[u8], w: usize) -> Plan {
    let n = x.len();
    let raw = raw_cost(n, w);
    let mut best: Option<(usize, usize)> = None; // (coût, d)
    if n == 0 {
        let c = frame_cost(0) + body_cost(0, &[], w);
        best = Some((c, 0));
    }
    for d in 1..=n {
        let mm = mismatch_positions(x, d);
        let c = frame_cost(n) + body_cost(d, &mm, w);
        let better = match best {
            Some((bc, _)) => c < bc,
            None => true,
        };
        if better {
            best = Some((c, d));
        }
    }
    let (cost, d) = best.expect("au moins un candidat");
    let desc = build_desc(x, d);
    Plan { n, w, desc, cost, raw }
}

/// Chemin indépendant : matérialise CHAQUE description rivale en bits réels,
/// mesure la longueur du flux, garde le minimum. Aucun formula-cost ici.
pub fn best_brute(x: &[u8], w: usize) -> (Plan, Bits) {
    let n = x.len();
    let ds: Vec<usize> = if n == 0 { vec![0] } else { (1..=n).collect() };
    let mut best: Option<(usize, usize, Bits)> = None;
    for d in ds {
        let desc = build_desc(x, d);
        let bits = encode_desc(n, &desc, w);
        let c = bits.len;
        let better = match &best {
            Some((bc, _, _)) => c < *bc,
            None => true,
        };
        if better {
            best = Some((c, d, bits));
        }
    }
    let (cost, d, bits) = best.expect("au moins un candidat");
    let desc = build_desc(x, d);
    (Plan { n, w, desc, cost, raw: raw_cost(n, w) }, bits)
}

// ---------- audit complet ----------

pub struct Audit {
    pub plan: Plan,
    pub agree: bool,            // fast == brute (coût, d, e)
    pub roundtrip: bool,        // bits brute -> decode -> replay == x
    pub raw_roundtrip: bool,    // bits brut -> decode == x, longueur == raw_cost
    pub mem_ok: bool,           // théorème e*(b+3) < n*b (e=0 trivial)
    pub residue_match: bool,    // e=0 accepté => d == période minimale
    pub pure_generates: bool,   // e=0 => generates(I, x) (sémantique T1)
    pub frame_invariant: bool,  // gain avec cadre == gain sans cadre
    pub no_tautology: bool,     // accepté => d < n (H != x)
}

pub fn audit(x: &[u8], w: usize) -> Audit {
    let fast = best_fast(x, w);
    let (brute, bits) = best_brute(x, w);
    let agree = fast.cost == brute.cost && fast.d() == brute.d() && fast.e() == brute.e();

    let roundtrip = match decode_desc(&bits, w) {
        Ok((n2, desc2)) => {
            n2 == x.len() && replay(n2, &desc2).map(|r| r == x).unwrap_or(false)
        }
        Err(_) => false,
    };

    let raw_bits = encode_raw(x, w);
    let raw_roundtrip =
        raw_bits.len == fast.raw && decode_raw(&raw_bits, w).map(|r| r == x).unwrap_or(false);

    let e = fast.e();
    let n = x.len();
    let mem_ok = e == 0 || e * (w + 3) < n * w;

    let explained = fast.explained();
    let residue_match = !explained || e > 0 || fast.d() == minimal_period(x);
    let pure_generates = e > 0 || generates(&fast.desc.inv, x);

    let gain_total = fast.raw as isize - fast.cost as isize;
    let gain_body = (n * w) as isize - (fast.cost as isize - frame_cost(n) as isize);
    let frame_invariant = gain_total == gain_body;

    let no_tautology = !explained || fast.d() < n;

    Audit { plan: fast, agree, roundtrip, raw_roundtrip, mem_ok, residue_match, pure_generates, frame_invariant, no_tautology }
}

impl Audit {
    pub fn sound(&self) -> bool {
        self.agree
            && self.roundtrip
            && self.raw_roundtrip
            && self.mem_ok
            && self.residue_match
            && self.pure_generates
            && self.frame_invariant
            && self.no_tautology
    }
}