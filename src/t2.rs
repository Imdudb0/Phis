//! T2 — Anti-tautologie.
//!
//! L2 (langage d'audit, fixé, constant) :
//!   desc  := cadre(n) op inv [patchs]
//!   cadre := gamma(n+1)                 -- borne du percept, SYMÉTRIQUE au flux brut
//!   op    := 0 (itération pure) | 1 (itération patchée)
//!   inv   := gamma(d+1) + d symboles (b bits)
//!   patchs:= gamma(e+1) + e * (gamma(i+1) + symbole), e>=1, d<=i<n, i strictement croissants
//!   brut  := cadre(n) + n symboles
//!
//! Gate : Explained ssi coût(desc) < coût(brut) STRICTEMENT.
//! Tautologie H=x : d=n coûte n*b + 1 + gamma(n+1) > n*b => rejet structurel.
//!
//! Théorème anti-mémorisation : i>=1 => gamma(i+1)>=3, donc patch >= 3+b bits.
//!   acceptation => e*(b+3) < n*b => e/n < b/(b+3).
//!
//! Lemme de complétude : le décodeur INTERDIT i<d, donc I est FORCÉ à x[0..d] ;
//! l'ensemble de patchs minimal est FORCÉ aux désaccords exacts. Le scan d=1..=n
//! est donc exactement optimal pour L2 : « irréductible » est un CERTIFICAT relatif
//! à L2 (pas Kolmogorov — limite assumée, causalité relative au langage).
//!
//! CORRECTIF : domaine de symboles explicite (Alphabet). L'ancienne version
//! tronçait silencieusement tout symbole >= 2^b. Rejet désormais, encodage ET décodage.

use crate::residue::{generates, minimal_period};

// ---------- alphabet ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alphabet {
    pub size: usize,
    pub width: usize,
}

impl Alphabet {
    pub fn new(size: usize) -> Result<Alphabet, String> {
        if size == 0 {
            return Err("alphabet vide".to_string());
        }
        if size > 256 {
            return Err(format!("alphabet {size} > 256 : hors ontologie octet"));
        }
        let mut width = 0usize;
        let mut cap = 1usize;
        while cap < size {
            cap <<= 1;
            width += 1;
        }
        Ok(Alphabet { size, width })
    }
    pub fn check_sym(&self, v: u8) -> Result<(), String> {
        if v as usize >= self.size {
            Err(format!("symbole {v} hors alphabet A={}", self.size))
        } else {
            Ok(())
        }
    }
    pub fn check_word(&self, x: &[u8]) -> Result<(), String> {
        for (i, &v) in x.iter().enumerate() {
            if v as usize >= self.size {
                return Err(format!(
                    "symbole {v} hors alphabet A={} (position {i})",
                    self.size
                ));
            }
        }
        Ok(())
    }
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

// ---------- coûts (formule fermée) ----------

pub fn frame_cost(n: usize) -> usize {
    gamma_len(n + 1)
}

pub fn raw_cost(n: usize, alpha: Alphabet) -> usize {
    frame_cost(n) + n * alpha.width
}

pub fn body_cost(d: usize, patches: &[usize], alpha: Alphabet) -> usize {
    let mut c = 1 + gamma_len(d + 1) + d * alpha.width;
    if !patches.is_empty() {
        c += gamma_len(patches.len() + 1);
        for &i in patches {
            c += gamma_len(i + 1) + alpha.width;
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
    let patches = mismatch_positions(x, d).into_iter().map(|i| (i, x[i])).collect();
    Desc { inv: x[..d].to_vec(), patches }
}

pub fn validate_desc(n: usize, desc: &Desc, alpha: Alphabet) -> Result<(), String> {
    let d = desc.inv.len();
    if d > n {
        return Err(format!("invariant plus long que le percept : d={d} > n={n}"));
    }
    if d == 0 && n > 0 {
        return Err("invariant vide sur percept non vide".to_string());
    }
    alpha.check_word(&desc.inv)?;
    let mut prev: Option<usize> = None;
    for &(i, v) in &desc.patches {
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
        alpha.check_sym(v)?;
    }
    Ok(())
}

pub fn encode_raw(alpha: Alphabet, x: &[u8]) -> Result<Bits, String> {
    alpha.check_word(x)?;
    let mut out = Bits::new();
    write_gamma(&mut out, x.len() + 1);
    for &v in x {
        out.push_bits(v as u64, alpha.width);
    }
    Ok(out)
}

pub fn decode_raw(alpha: Alphabet, bits: &Bits) -> Result<Vec<u8>, String> {
    let mut r = Reader::new(bits);
    let n = r.gamma()? - 1;
    if n > 1_000_000 {
        return Err("longueur démesurée".to_string());
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let v = r.bits(alpha.width)? as u8;
        alpha.check_sym(v)?;
        out.push(v);
    }
    if !r.exhausted() {
        return Err("flux brut non épuisé".to_string());
    }
    Ok(out)
}

pub fn encode_desc(alpha: Alphabet, n: usize, desc: &Desc) -> Result<Bits, String> {
    validate_desc(n, desc, alpha)?;
    let mut out = Bits::new();
    write_gamma(&mut out, n + 1);
    let e = desc.patches.len();
    out.push(if e == 0 { 0 } else { 1 });
    write_gamma(&mut out, desc.inv.len() + 1);
    for &v in &desc.inv {
        out.push_bits(v as u64, alpha.width);
    }
    if e > 0 {
        write_gamma(&mut out, e + 1);
        for &(i, v) in &desc.patches {
            write_gamma(&mut out, i + 1);
            out.push_bits(v as u64, alpha.width);
        }
    }
    Ok(out)
}

pub fn decode_desc(alpha: Alphabet, bits: &Bits) -> Result<(usize, Desc), String> {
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
        let v = r.bits(alpha.width)? as u8;
        alpha.check_sym(v)?;
        inv.push(v);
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
            let v = r.bits(alpha.width)? as u8;
            alpha.check_sym(v)?;
            patches.push((i, v));
        }
    }
    if !r.exhausted() {
        return Err("flux description non épuisé".to_string());
    }
    Ok((n, Desc { inv, patches }))
}

/// Effet causal : appliquer T à I doit rendre le percept.
pub fn replay(n: usize, desc: &Desc, alpha: Alphabet) -> Result<Vec<u8>, String> {
    validate_desc(n, desc, alpha)?;
    let d = desc.inv.len();
    let mut out = Vec::with_capacity(n);
    if d > 0 {
        for i in 0..n {
            out.push(desc.inv[i % d]);
        }
    }
    for &(i, v) in &desc.patches {
        out[i] = v;
    }
    Ok(out)
}

// ---------- recherche optimale ----------

pub struct Plan {
    pub n: usize,
    pub alpha: Alphabet,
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
    pub fn mem_ratio(&self) -> f64 {
        self.e() as f64 / self.n.max(1) as f64
    }
    /// Bits du canal littéral (positions + valeurs + compte) : mémorisation déguisée en bits.
    pub fn literal_bits(&self) -> usize {
        let e = self.e();
        if e == 0 {
            return 0;
        }
        let mut c = gamma_len(e + 1);
        for &(i, _) in &self.desc.patches {
            c += gamma_len(i + 1) + self.alpha.width;
        }
        c
    }
    pub fn literal_ratio(&self) -> f64 {
        self.literal_bits() as f64 / self.raw.max(1) as f64
    }
    /// Fraction du percept copiée littéralement dans l'invariant.
    pub fn inv_ratio(&self) -> f64 {
        self.d() as f64 / self.n.max(1) as f64
    }
    /// Fraction de symboles du percept copiés littéralement (I + valeurs de patchs).
    pub fn copy_ratio(&self) -> f64 {
        (self.d() + self.e()) as f64 / self.n.max(1) as f64
    }
}

/// Chemin rapide : formule fermée, scan exhaustif d=1..=n (d=0 si n=0).
/// Égalités départagées au plus petit d (parcours croissant, comparaison stricte).
pub fn best_fast(x: &[u8], alpha: Alphabet) -> Result<Plan, String> {
    alpha.check_word(x)?;
    let n = x.len();
    let raw = raw_cost(n, alpha);
    let mut best: Option<(usize, usize)> = None;
    if n == 0 {
        best = Some((frame_cost(0) + body_cost(0, &[], alpha), 0));
    }
    for d in 1..=n {
        let mm = mismatch_positions(x, d);
        let c = frame_cost(n) + body_cost(d, &mm, alpha);
        let better = match best {
            Some((bc, _)) => c < bc,
            None => true,
        };
        if better {
            best = Some((c, d));
        }
    }
    let (cost, d) = best.ok_or_else(|| "aucun candidat".to_string())?;
    let desc = build_desc(x, d);
    Ok(Plan { n, alpha, desc, cost, raw })
}

/// Chemin indépendant : matérialise CHAQUE rival en bits réels, mesure le flux.
/// Aucune formule de coût ici.
pub fn best_brute(x: &[u8], alpha: Alphabet) -> Result<(Plan, Bits), String> {
    alpha.check_word(x)?;
    let n = x.len();
    let ds: Vec<usize> = if n == 0 { vec![0] } else { (1..=n).collect() };
    let mut best: Option<(usize, usize, Bits)> = None;
    for d in ds {
        let desc = build_desc(x, d);
        let bits = encode_desc(alpha, n, &desc)?;
        let c = bits.len;
        let better = match &best {
            Some((bc, _, _)) => c < *bc,
            None => true,
        };
        if better {
            best = Some((c, d, bits));
        }
    }
    let (cost, d, bits) = best.ok_or_else(|| "aucun candidat".to_string())?;
    let desc = build_desc(x, d);
    Ok((Plan { n, alpha, desc, cost, raw: raw_cost(n, alpha) }, bits))
}

// ---------- audit ----------

pub struct Audit {
    pub plan: Plan,
    pub agree: bool,
    pub roundtrip: bool,
    pub raw_roundtrip: bool,
    pub mem_ok: bool,
    pub literal_ok: bool,
    pub residue_match: bool,
    pub pure_generates: bool,
    pub frame_invariant: bool,
    pub no_tautology: bool,
}

pub fn audit(x: &[u8], alpha: Alphabet) -> Result<Audit, String> {
    let fast = best_fast(x, alpha)?;
    let (brute, bits) = best_brute(x, alpha)?;
    let agree = fast.cost == brute.cost && fast.d() == brute.d() && fast.e() == brute.e();

    let roundtrip = match decode_desc(alpha, &bits) {
        Ok((n2, desc2)) => {
            n2 == x.len() && replay(n2, &desc2, alpha).map(|r| r == x).unwrap_or(false)
        }
        Err(_) => false,
    };

    let raw_bits = encode_raw(alpha, x)?;
    let raw_roundtrip =
        raw_bits.len == fast.raw && decode_raw(alpha, &raw_bits).map(|r| r == x).unwrap_or(false);

    let n = x.len();
    let e = fast.e();
    let explained = fast.explained();

    let mem_ok = e == 0 || e * (alpha.width + 3) < n * alpha.width;
    let literal_ok = !explained || fast.literal_bits() < n * alpha.width;
    let residue_match = !explained || e > 0 || fast.d() == minimal_period(x);
    let pure_generates = e > 0 || generates(&fast.desc.inv, x);

    let gain_total = fast.raw as isize - fast.cost as isize;
    let gain_body = (n * alpha.width) as isize - (fast.cost as isize - frame_cost(n) as isize);
    let frame_invariant = gain_total == gain_body;
    let no_tautology = !explained || fast.d() < n;

    Ok(Audit {
        plan: fast,
        agree,
        roundtrip,
        raw_roundtrip,
        mem_ok,
        literal_ok,
        residue_match,
        pure_generates,
        frame_invariant,
        no_tautology,
    })
}

impl Audit {
    pub fn sound(&self) -> bool {
        self.agree
            && self.roundtrip
            && self.raw_roundtrip
            && self.mem_ok
            && self.literal_ok
            && self.residue_match
            && self.pure_generates
            && self.frame_invariant
            && self.no_tautology
    }
    pub fn why(&self) -> String {
        let mut v: Vec<&str> = Vec::new();
        if !self.agree { v.push("fast≠brute"); }
        if !self.roundtrip { v.push("roundtrip_desc"); }
        if !self.raw_roundtrip { v.push("roundtrip_brut"); }
        if !self.mem_ok { v.push("borne_mémorisation"); }
        if !self.literal_ok { v.push("bits_littéraux"); }
        if !self.residue_match { v.push("résidu_T1"); }
        if !self.pure_generates { v.push("generates"); }
        if !self.frame_invariant { v.push("cadre"); }
        if !self.no_tautology { v.push("tautologie"); }
        if v.is_empty() { "sain".to_string() } else { v.join(",") }
    }
}