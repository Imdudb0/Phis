#[cfg(not(feature = "f64"))]
pub type Real = f32;
#[cfg(feature = "f64")]
pub type Real = f64;

const MR: usize = 4;
#[cfg(not(feature = "f64"))]
const NR: usize = 16;
#[cfg(feature = "f64")]
const NR: usize = 8;
const MC: usize = 64;
const KC: usize = 64;
const NC: usize = 64;
const KC_T: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub d: Vec<Real>,
}

#[inline]
fn hsum8(a: [Real; 8]) -> Real {
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

#[inline]
pub fn dot(a: &[Real], b: &[Real]) -> Real {
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    let mut acc = [0.0 as Real; 8];
    let mut ac = a.chunks_exact(8);
    let mut bc = b.chunks_exact(8);
    for (xa, xb) in ac.by_ref().zip(bc.by_ref()) {
        let xa: &[Real; 8] = xa.try_into().unwrap();
        let xb: &[Real; 8] = xb.try_into().unwrap();
        for t in 0..8 {
            acc[t] += xa[t] * xb[t];
        }
    }
    let mut sum = hsum8(acc);
    for (&xa, &xb) in ac.remainder().iter().zip(bc.remainder()) {
        sum += xa * xb;
    }
    sum
}

#[inline]
fn axpy_slice(dst: &mut [Real], a: Real, src: &[Real]) {
    let n = dst.len().min(src.len());
    let mut dc = dst[..n].chunks_exact_mut(8);
    let mut sc = src[..n].chunks_exact(8);
    for (yd, xs) in dc.by_ref().zip(sc.by_ref()) {
        let yd: &mut [Real; 8] = yd.try_into().unwrap();
        let xs: &[Real; 8] = xs.try_into().unwrap();
        for t in 0..8 {
            yd[t] += a * xs[t];
        }
    }
    for (y, &x) in dc.into_remainder().iter_mut().zip(sc.remainder()) {
        *y += a * x;
    }
}

impl Mat {
    pub fn zeros(r: usize, c: usize) -> Self {
        Self::filled(r, c, 0.0)
    }
    pub fn filled(r: usize, c: usize, v: Real) -> Self {
        Self { r, c, d: vec![v; r * c] }
    }
    pub fn scalar(v: Real) -> Self {
        Self::filled(1, 1, v)
    }
    pub fn from_vec(r: usize, c: usize, d: Vec<Real>) -> Self {
        assert_eq!(d.len(), r * c, "Mat {r}×{c} : {} éléments fournis", d.len());
        Self { r, c, d }
    }
    pub fn from_fn(r: usize, c: usize, mut f: impl FnMut(usize, usize) -> Real) -> Self {
        let mut d = Vec::with_capacity(r * c);
        for i in 0..r {
            for j in 0..c {
                d.push(f(i, j));
            }
        }
        Self { r, c, d }
    }
    pub fn col_vec(v: &[Real]) -> Self {
        Self::from_vec(v.len(), 1, v.to_vec())
    }
    pub fn row_vec(v: &[Real]) -> Self {
        Self::from_vec(1, v.len(), v.to_vec())
    }
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> Real {
        self.d[i * self.c + j]
    }
    #[inline]
    pub fn at_mut(&mut self, i: usize, j: usize) -> &mut Real {
        &mut self.d[i * self.c + j]
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[Real] {
        &self.d[i * self.c..(i + 1) * self.c]
    }
    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [Real] {
        &mut self.d[i * self.c..(i + 1) * self.c]
    }
    pub fn map(&self, f: impl Fn(Real) -> Real) -> Self {
        Self { r: self.r, c: self.c, d: self.d.iter().map(|&x| f(x)).collect() }
    }
    pub fn zip(&self, o: &Self, f: impl Fn(Real, Real) -> Real) -> Self {
        assert_eq!((self.r, self.c), (o.r, o.c), "formes incompatibles");
        let d = self.d.iter().zip(&o.d).map(|(&a, &b)| f(a, b)).collect();
        Self { r: self.r, c: self.c, d }
    }
    pub fn add_assign(&mut self, o: &Self) {
        assert_eq!((self.r, self.c), (o.r, o.c), "formes incompatibles");
        for (a, &b) in self.d.iter_mut().zip(&o.d) {
            *a += b;
        }
    }
    pub fn sum(&self) -> Real {
        self.d.iter().sum()
    }
    pub fn is_finite(&self) -> bool {
        self.d.iter().all(|x| x.is_finite())
    }
    pub fn transpose(&self) -> Self {
        Self::from_fn(self.c, self.r, |i, j| self.at(j, i))
    }

    pub fn matmul(&self, o: &Self) -> Self {
        assert_eq!(self.c, o.r, "matmul {}×{} · {}×{}", self.r, self.c, o.r, o.c);
        let (m, k, n) = (self.r, self.c, o.c);
        let mut out = Self::zeros(m, n);
        if m == 0 || n == 0 || k == 0 {
            return out;
        }
        for i0 in (0..m).step_by(MC) {
            let i_end = (i0 + MC).min(m);
            for k0 in (0..k).step_by(KC) {
                let k_end = (k0 + KC).min(k);
                let k_len = k_end - k0;
                for j0 in (0..n).step_by(NC) {
                    let j_end = (j0 + NC).min(n);
                    let mut i = i0;
                    while i + MR <= i_end {
                        let ar0 = &self.d[i * k + k0..i * k + k_end];
                        let ar1 = &self.d[(i + 1) * k + k0..(i + 1) * k + k_end];
                        let ar2 = &self.d[(i + 2) * k + k0..(i + 2) * k + k_end];
                        let ar3 = &self.d[(i + 3) * k + k0..(i + 3) * k + k_end];
                        let mut j = j0;
                        while j + NR <= j_end {
                            let mut c0 = [0.0 as Real; NR];
                            let mut c1 = [0.0 as Real; NR];
                            let mut c2 = [0.0 as Real; NR];
                            let mut c3 = [0.0 as Real; NR];
                            let o0 = i * n + j;
                            let o1 = (i + 1) * n + j;
                            let o2 = (i + 2) * n + j;
                            let o3 = (i + 3) * n + j;
                            if k0 > 0 {
                                c0.copy_from_slice(&out.d[o0..o0 + NR]);
                                c1.copy_from_slice(&out.d[o1..o1 + NR]);
                                c2.copy_from_slice(&out.d[o2..o2 + NR]);
                                c3.copy_from_slice(&out.d[o3..o3 + NR]);
                            }
                            for off in 0..k_len {
                                let b_base = (k0 + off) * n + j;
                                let b_arr: &[Real; NR] = o.d[b_base..b_base + NR].try_into().unwrap();
                                let (a0, a1, a2, a3) = (ar0[off], ar1[off], ar2[off], ar3[off]);
                                for t in 0..NR {
                                    let bt = b_arr[t];
                                    c0[t] += a0 * bt;
                                    c1[t] += a1 * bt;
                                    c2[t] += a2 * bt;
                                    c3[t] += a3 * bt;
                                }
                            }
                            out.d[o0..o0 + NR].copy_from_slice(&c0);
                            out.d[o1..o1 + NR].copy_from_slice(&c1);
                            out.d[o2..o2 + NR].copy_from_slice(&c2);
                            out.d[o3..o3 + NR].copy_from_slice(&c3);
                            j += NR;
                        }
                        if j < j_end {
                            let w = j_end - j;
                            let mut c0 = [0.0 as Real; NR];
                            let mut c1 = [0.0 as Real; NR];
                            let mut c2 = [0.0 as Real; NR];
                            let mut c3 = [0.0 as Real; NR];
                            let o0 = i * n + j;
                            let o1 = (i + 1) * n + j;
                            let o2 = (i + 2) * n + j;
                            let o3 = (i + 3) * n + j;
                            if k0 > 0 {
                                c0[..w].copy_from_slice(&out.d[o0..o0 + w]);
                                c1[..w].copy_from_slice(&out.d[o1..o1 + w]);
                                c2[..w].copy_from_slice(&out.d[o2..o2 + w]);
                                c3[..w].copy_from_slice(&out.d[o3..o3 + w]);
                            }
                            for off in 0..k_len {
                                let b_base = (k0 + off) * n + j;
                                let b_sl = &o.d[b_base..b_base + w];
                                let (a0, a1, a2, a3) = (ar0[off], ar1[off], ar2[off], ar3[off]);
                                for t in 0..w {
                                    let bt = b_sl[t];
                                    c0[t] += a0 * bt;
                                    c1[t] += a1 * bt;
                                    c2[t] += a2 * bt;
                                    c3[t] += a3 * bt;
                                }
                            }
                            out.d[o0..o0 + w].copy_from_slice(&c0[..w]);
                            out.d[o1..o1 + w].copy_from_slice(&c1[..w]);
                            out.d[o2..o2 + w].copy_from_slice(&c2[..w]);
                            out.d[o3..o3 + w].copy_from_slice(&c3[..w]);
                        }
                        i += MR;
                    }
                    for ii in i..i_end {
                        let a_row = &self.d[ii * k + k0..ii * k + k_end];
                        let dst = &mut out.d[ii * n + j0..ii * n + j_end];
                        for (off, &a) in a_row.iter().enumerate() {
                            if a != 0.0 {
                                let b_base = (k0 + off) * n;
                                axpy_slice(dst, a, &o.d[b_base + j0..b_base + j_end]);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn t_matmul(&self, o: &Self) -> Self {
        assert_eq!(self.r, o.r, "t_matmul : lignes incompatibles");
        let (k, m, n) = (self.r, self.c, o.c);
        let mut out = Self::zeros(m, n);
        if m == 0 || n == 0 || k == 0 {
            return out;
        }
        for i0 in (0..m).step_by(MC) {
            let i_end = (i0 + MC).min(m);
            for k0 in (0..k).step_by(KC) {
                let k_end = (k0 + KC).min(k);
                for j0 in (0..n).step_by(NC) {
                    let j_end = (j0 + NC).min(n);
                    let mut i = i0;
                    while i + MR <= i_end {
                        let mut j = j0;
                        while j + NR <= j_end {
                            let mut c0 = [0.0 as Real; NR];
                            let mut c1 = [0.0 as Real; NR];
                            let mut c2 = [0.0 as Real; NR];
                            let mut c3 = [0.0 as Real; NR];
                            let o0 = i * n + j;
                            let o1 = (i + 1) * n + j;
                            let o2 = (i + 2) * n + j;
                            let o3 = (i + 3) * n + j;
                            if k0 > 0 {
                                c0.copy_from_slice(&out.d[o0..o0 + NR]);
                                c1.copy_from_slice(&out.d[o1..o1 + NR]);
                                c2.copy_from_slice(&out.d[o2..o2 + NR]);
                                c3.copy_from_slice(&out.d[o3..o3 + NR]);
                            }
                            for kk in k0..k_end {
                                let a_base = kk * m + i;
                                let a_quad: &[Real; MR] =
                                    self.d[a_base..a_base + MR].try_into().unwrap();
                                let b_base = kk * n + j;
                                let b_arr: &[Real; NR] =
                                    o.d[b_base..b_base + NR].try_into().unwrap();
                                let (a0, a1, a2, a3) =
                                    (a_quad[0], a_quad[1], a_quad[2], a_quad[3]);
                                for t in 0..NR {
                                    let bt = b_arr[t];
                                    c0[t] += a0 * bt;
                                    c1[t] += a1 * bt;
                                    c2[t] += a2 * bt;
                                    c3[t] += a3 * bt;
                                }
                            }
                            out.d[o0..o0 + NR].copy_from_slice(&c0);
                            out.d[o1..o1 + NR].copy_from_slice(&c1);
                            out.d[o2..o2 + NR].copy_from_slice(&c2);
                            out.d[o3..o3 + NR].copy_from_slice(&c3);
                            j += NR;
                        }
                        if j < j_end {
                            let w = j_end - j;
                            let mut c0 = [0.0 as Real; NR];
                            let mut c1 = [0.0 as Real; NR];
                            let mut c2 = [0.0 as Real; NR];
                            let mut c3 = [0.0 as Real; NR];
                            let o0 = i * n + j;
                            let o1 = (i + 1) * n + j;
                            let o2 = (i + 2) * n + j;
                            let o3 = (i + 3) * n + j;
                            if k0 > 0 {
                                c0[..w].copy_from_slice(&out.d[o0..o0 + w]);
                                c1[..w].copy_from_slice(&out.d[o1..o1 + w]);
                                c2[..w].copy_from_slice(&out.d[o2..o2 + w]);
                                c3[..w].copy_from_slice(&out.d[o3..o3 + w]);
                            }
                            for kk in k0..k_end {
                                let a_base = kk * m + i;
                                let a_quad: &[Real; MR] =
                                    self.d[a_base..a_base + MR].try_into().unwrap();
                                let b_base = kk * n + j;
                                let b_sl = &o.d[b_base..b_base + w];
                                let (a0, a1, a2, a3) =
                                    (a_quad[0], a_quad[1], a_quad[2], a_quad[3]);
                                for t in 0..w {
                                    let bt = b_sl[t];
                                    c0[t] += a0 * bt;
                                    c1[t] += a1 * bt;
                                    c2[t] += a2 * bt;
                                    c3[t] += a3 * bt;
                                }
                            }
                            out.d[o0..o0 + w].copy_from_slice(&c0[..w]);
                            out.d[o1..o1 + w].copy_from_slice(&c1[..w]);
                            out.d[o2..o2 + w].copy_from_slice(&c2[..w]);
                            out.d[o3..o3 + w].copy_from_slice(&c3[..w]);
                        }
                        i += MR;
                    }
                    if i < i_end {
                        for kk in k0..k_end {
                            let b_row = &o.d[kk * n + j0..kk * n + j_end];
                            for ii in i..i_end {
                                let a = self.d[kk * m + ii];
                                if a != 0.0 {
                                    axpy_slice(&mut out.d[ii * n + j0..ii * n + j_end], a, b_row);
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn matmul_t(&self, o: &Self) -> Self {
        assert_eq!(self.c, o.c, "matmul_t : colonnes incompatibles");
        let (m, k, n) = (self.r, self.c, o.r);
        let mut out = Self::zeros(m, n);
        if m == 0 || n == 0 || k == 0 {
            return out;
        }
        for i0 in (0..m).step_by(MC) {
            let i_end = (i0 + MC).min(m);
            for k0 in (0..k).step_by(KC_T) {
                let k_end = (k0 + KC_T).min(k);
                let len = k_end - k0;
                let vec_len = len & !7;
                for j0 in (0..n).step_by(NC) {
                    let j_end = (j0 + NC).min(n);
                    let mut i = i0;
                    while i + 2 <= i_end {
                        let a0 = &self.d[i * k + k0..i * k + k_end];
                        let a1 = &self.d[(i + 1) * k + k0..(i + 1) * k + k_end];
                        let mut j = j0;
                        while j + 4 <= j_end {
                            let b0 = &o.d[j * k + k0..j * k + k_end];
                            let b1 = &o.d[(j + 1) * k + k0..(j + 1) * k + k_end];
                            let b2 = &o.d[(j + 2) * k + k0..(j + 2) * k + k_end];
                            let b3 = &o.d[(j + 3) * k + k0..(j + 3) * k + k_end];
                            let mut acc = [[0.0 as Real; 8]; 8];
                            let mut kk = 0;
                            while kk < vec_len {
                                let x0: &[Real; 8] = a0[kk..kk + 8].try_into().unwrap();
                                let x1: &[Real; 8] = a1[kk..kk + 8].try_into().unwrap();
                                let y0: &[Real; 8] = b0[kk..kk + 8].try_into().unwrap();
                                let y1: &[Real; 8] = b1[kk..kk + 8].try_into().unwrap();
                                let y2: &[Real; 8] = b2[kk..kk + 8].try_into().unwrap();
                                let y3: &[Real; 8] = b3[kk..kk + 8].try_into().unwrap();
                                for t in 0..8 {
                                    let (ax0, ax1) = (x0[t], x1[t]);
                                    let (by0, by1, by2, by3) = (y0[t], y1[t], y2[t], y3[t]);
                                    acc[0][t] += ax0 * by0;
                                    acc[1][t] += ax0 * by1;
                                    acc[2][t] += ax0 * by2;
                                    acc[3][t] += ax0 * by3;
                                    acc[4][t] += ax1 * by0;
                                    acc[5][t] += ax1 * by1;
                                    acc[6][t] += ax1 * by2;
                                    acc[7][t] += ax1 * by3;
                                }
                                kk += 8;
                            }
                            let mut s = [0.0 as Real; 8];
                            for p in 0..8 {
                                s[p] = hsum8(acc[p]);
                            }
                            while kk < len {
                                let (ax0, ax1) = (a0[kk], a1[kk]);
                                let (by0, by1, by2, by3) = (b0[kk], b1[kk], b2[kk], b3[kk]);
                                s[0] += ax0 * by0;
                                s[1] += ax0 * by1;
                                s[2] += ax0 * by2;
                                s[3] += ax0 * by3;
                                s[4] += ax1 * by0;
                                s[5] += ax1 * by1;
                                s[6] += ax1 * by2;
                                s[7] += ax1 * by3;
                                kk += 1;
                            }
                            for c in 0..4 {
                                out.d[i * n + j + c] += s[c];
                                out.d[(i + 1) * n + j + c] += s[4 + c];
                            }
                            j += 4;
                        }
                        for jj in j..j_end {
                            let b_row = &o.d[jj * k + k0..jj * k + k_end];
                            out.d[i * n + jj] += dot(a0, b_row);
                            out.d[(i + 1) * n + jj] += dot(a1, b_row);
                        }
                        i += 2;
                    }
                    for ii in i..i_end {
                        let a_row = &self.d[ii * k + k0..ii * k + k_end];
                        for jj in j0..j_end {
                            out.d[ii * n + jj] += dot(a_row, &o.d[jj * k + k0..jj * k + k_end]);
                        }
                    }
                }
            }
        }
        out
    }
}