//! Matrice dense ligne-majeure : unique type tensoriel
//! (vecteurs n×1 ou 1×n, scalaires 1×1, formes vides 0×c et r×0 admises).

#[cfg(not(feature = "f64"))]
pub type Real = f32;
#[cfg(feature = "f64")]
pub type Real = f64;

#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub d: Vec<Real>,
}

#[inline]
pub fn dot(a: &[Real], b: &[Real]) -> Real {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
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

    /// A·B
    pub fn matmul(&self, o: &Self) -> Self {
        assert_eq!(self.c, o.r, "matmul {}×{} · {}×{}", self.r, self.c, o.r, o.c);
        let mut out = Self::zeros(self.r, o.c);
        for i in 0..self.r {
            let dst = &mut out.d[i * o.c..(i + 1) * o.c];
            for (k, &a) in self.row(i).iter().enumerate() {
                if a != 0.0 {
                    for (x, &b) in dst.iter_mut().zip(o.row(k)) {
                        *x += a * b;
                    }
                }
            }
        }
        out
    }

    /// Aᵀ·B
    pub fn t_matmul(&self, o: &Self) -> Self {
        assert_eq!(self.r, o.r, "t_matmul : lignes incompatibles");
        let mut out = Self::zeros(self.c, o.c);
        for k in 0..self.r {
            for (i, &a) in self.row(k).iter().enumerate() {
                if a != 0.0 {
                    for (x, &b) in out.row_mut(i).iter_mut().zip(o.row(k)) {
                        *x += a * b;
                    }
                }
            }
        }
        out
    }

    /// A·Bᵀ
    pub fn matmul_t(&self, o: &Self) -> Self {
        assert_eq!(self.c, o.c, "matmul_t : colonnes incompatibles");
        Self::from_fn(self.r, o.r, |i, j| dot(self.row(i), o.row(j)))
    }
}