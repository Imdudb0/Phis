#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Law { Period { p: usize }, Mirror { axis2: usize }, Copy { src: usize } }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegKind { Law(Law), Void }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment { pub start: usize, pub end: usize, pub kind: SegKind }
/// Jointure d'égalité existentielle découverte dans E : [src,src+len) ≡ [dst,dst+len), dans P_R.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Join { pub src: usize, pub dst: usize, pub len: usize }
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Moule { pub segs: Vec<Segment>, pub joins: Vec<Join> }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conclusion { pub split: usize, pub c: Vec<usize>, pub moule: Moule }

impl Law {
    pub fn witness(self, s: usize, t: usize, n: usize) -> Option<usize> {
        match self {
            Law::Period { p } => { if p == 0 || t < p { return None; } Some(t - p) }
            Law::Mirror { axis2 } => {
                if axis2 < t { return None; }
                let w = axis2 - t;
                if w == t || w >= n { return None; }
                Some(w)
            }
            Law::Copy { src } => { let w = src + (t - s); if w == t || w >= n { return None; } Some(w) }
        }
    }
    pub fn open_ended(self) -> bool { matches!(self, Law::Period { .. }) }
}
/// Granularité de VÉRIFICATION (§10.3) : atome = liaison par position.
pub fn rank(con: &Conclusion) -> usize {
    let mut r = con.c.len();
    for s in &con.moule.segs { if let SegKind::Law(_) = s.kind { r += s.end - s.start; } }
    r
}
/// Granularité de BINDING (§4.2) : atome = règle indépendante. Le vide ne lie rien ⇒ 0 slot.
pub fn rank_bind(con: &Conclusion) -> usize {
    let mut r = con.c.len();
    for s in &con.moule.segs { if let SegKind::Law(_) = s.kind { r += 1; } }
    r + con.moule.joins.len()
}