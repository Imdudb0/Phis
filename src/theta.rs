//! Θ : les poids de la procédure, dans l'ordre canonique de §4.5B.
//!
//! `Theta<T>` a la même forme pour tout `T` (`Var` sur la bande, `()` pour
//! relever les formes). `Theta::build` est l'unique source de l'ordre, des
//! formes et de l'initialisation (§4.2).
//!
//! Conventions, en ligne-majeure : poids = entrée × sortie (x·W) ; biais,
//! gains et scalaires = 1×c ; dans W_Q, W_K, W_V la tête h occupe les
//! colonnes [h·d_k, (h+1)·d_k) ; W_πF est stocké d_h×4.

use std::rc::Rc;

use crate::config::Arch;
use crate::mat::{Mat, Real};
use crate::rng::Rng;
use crate::tape::{Tape, Var};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Init {
    Const(Real),
    /// Glorot normal multiplié par un gain.
    Glorot(f64),
    /// Fréquences log-espacées sur [π/64, π].
    Freqs,
}

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub name: &'static str,
    pub r: usize,
    pub c: usize,
    pub init: Init,
    /// Soumis au weight decay (§4.7).
    pub decay: bool,
}

impl Spec {
    pub fn size(&self) -> usize {
        self.r * self.c
    }

    pub fn sample(&self, rng: &mut Rng) -> Mat {
        let (r, c) = (self.r, self.c);
        match self.init {
            Init::Const(v) => Mat::filled(r, c, v),
            Init::Glorot(gain) => rng.normal_mat(r, c, gain * (2.0 / (r + c) as f64).sqrt()),
            Init::Freqs => Mat::from_fn(r, c, |_, j| {
                let u = j as f64 / (c.max(2) - 1) as f64;
                (std::f64::consts::PI / 64.0 * 64f64.powf(u)) as Real
            }),
        }
    }
}

pub struct Mha<T> {
    pub q: T,
    pub k: T,
    pub v: T,
    pub o: T,
}

/// Deux couches : x·w1 + b1 → activation → ·w2 + b2.
pub struct Mlp<T> {
    pub w1: T,
    pub b1: T,
    pub w2: T,
    pub b2: T,
}

/// Biais relationnel d'une tête de ℋ_Θ.
pub struct RelBias<T> {
    pub lambda_g: T,
    pub lambda_1: T,
    pub psi: Mlp<T>,
}

pub struct EncLayer<T> {
    pub mha: Mha<T>,
    pub gamma1: T,
    pub ffn: Mlp<T>,
    pub gamma2: T,
    pub heads: Vec<RelBias<T>>,
}

pub struct RefLayer<T> {
    pub cross: Mha<T>,
    pub gamma1: T,
    pub self_att: Mha<T>,
    pub gamma2: T,
}

/// Θ_𝒢 ; α est stocké non contraint (softplus à l'usage).
pub struct GrowP<T> {
    pub w_gr: T,
    pub w_gc: T,
    pub b_gr: T,
    pub b_gc: T,
    pub alpha_gr: T,
    pub alpha_gc: T,
}

/// Θ_ℋ
pub struct HypP<T> {
    pub w_in: T,
    pub b_in: T,
    pub enc: Vec<EncLayer<T>>,
    pub q_hyp: T,
    pub w_les: T,
    pub refine: Vec<RefLayer<T>>,
    pub ffn: Mlp<T>,
    pub gamma: T,
}

/// Paramètres de l'opérateur synaptique F^(m).
pub struct Transition<T> {
    pub wq_pos: T,
    pub wk_pos: T,
    pub wq_neg: T,
    pub wk_neg: T,
    pub w_alpha: T,
    pub b_alpha: T,
    pub w_pi: T,
    pub b_pi: T,
}

/// Θ_Π
pub struct ProjP<T> {
    pub omega_r: T,
    pub omega_c: T,
    pub w_sl: T,
    pub w_cn: T,
    pub w_hl: T,
    pub w_hc: T,
    pub att_r: Mha<T>,
    pub gamma_r: T,
    pub w_sr: T,
    pub b_sr: T,
    pub w_init: T,
    pub b_init: T,
    pub trans: Vec<Transition<T>>,
    pub att_c: Mha<T>,
    pub gamma_c1: T,
    pub att_cau: Mha<T>,
    pub gamma_c2: T,
    pub w_cq: T,
    pub w_ck: T,
    pub w_st: T,
    pub b_st: T,
    pub w_qr: T,
    pub w_qc: T,
}

/// Canal m ∈ {0, …, K_F} de Step_Θ.
pub struct Channel<T> {
    pub w_ctx: T,
    pub w_gamma: T,
    pub b_gamma: T,
}

/// Θ_Rec
pub struct RecP<T> {
    pub channels: Vec<Channel<T>>,
    pub b_ctx: T,
    pub w_z: T,
    pub b_z: T,
    pub w_f: T,
    pub b_f: T,
    pub w_i: T,
    pub b_i: T,
    pub w_u: T,
    pub b_u: T,
    pub w_q: T,
}

/// Θ_ℛ
pub struct AbsP<T> {
    pub rel: Mlp<T>,
    pub w0: T,
    pub w1: T,
    pub b1: T,
    pub w2: T,
    pub b2: T,
    pub gamma: T,
}

pub struct Theta<T> {
    pub grow: GrowP<T>,
    pub hyp: HypP<T>,
    pub proj: ProjP<T>,
    pub rec: RecP<T>,
    pub abst: AbsP<T>,
    /// Θ_𝒱
    pub critic: Mlp<T>,
    /// Θ_ReAbd
    pub lesson: Mlp<T>,
}

struct Builder<'a, T> {
    f: &'a mut dyn FnMut(Spec) -> T,
}

impl<T> Builder<'_, T> {
    fn tensor(&mut self, name: &'static str, r: usize, c: usize, init: Init, decay: bool) -> T {
        (self.f)(Spec { name, r, c, init, decay })
    }

    fn weight(&mut self, name: &'static str, r: usize, c: usize) -> T {
        self.tensor(name, r, c, Init::Glorot(1.0), true)
    }

    /// Poids de sortie d'une porte : ×0,1.
    fn gate(&mut self, name: &'static str, r: usize, c: usize) -> T {
        self.tensor(name, r, c, Init::Glorot(0.1), true)
    }

    /// Biais, gain ou scalaire 1×c, constant et sans decay.
    fn row(&mut self, name: &'static str, c: usize, value: Real) -> T {
        self.tensor(name, 1, c, Init::Const(value), false)
    }

    fn mha(&mut self, h: usize) -> Mha<T> {
        Mha {
            q: self.weight("mha.q", h, h),
            k: self.weight("mha.k", h, h),
            v: self.weight("mha.v", h, h),
            o: self.weight("mha.o", h, h),
        }
    }

    fn mlp(&mut self, input: usize, hidden: usize, output: usize) -> Mlp<T> {
        Mlp {
            w1: self.weight("mlp.w1", input, hidden),
            b1: self.row("mlp.b1", hidden, 0.0),
            w2: self.weight("mlp.w2", hidden, output),
            b2: self.row("mlp.b2", output, 0.0),
        }
    }

    fn enc_layer(&mut self, a: Arch) -> EncLayer<T> {
        let h = a.d_h;
        EncLayer {
            mha: self.mha(h),
            gamma1: self.row("enc.gamma1", h, 1.0),
            ffn: self.mlp(h, 4 * h, h),
            gamma2: self.row("enc.gamma2", h, 1.0),
            heads: (0..a.n_heads)
                .map(|_| RelBias {
                    lambda_g: self.row("lambda_g", 1, 1.0),
                    lambda_1: self.row("lambda_1", 1, 0.5),
                    psi: self.mlp(1 + a.s_pos, a.d_rb, 1),
                })
                .collect(),
        }
    }

    fn ref_layer(&mut self, h: usize) -> RefLayer<T> {
        RefLayer {
            cross: self.mha(h),
            gamma1: self.row("ref.gamma1", h, 1.0),
            self_att: self.mha(h),
            gamma2: self.row("ref.gamma2", h, 1.0),
        }
    }

    fn transition(&mut self, h: usize) -> Transition<T> {
        Transition {
            wq_pos: self.weight("wq_pos", h, h),
            wk_pos: self.weight("wk_pos", h, h),
            wq_neg: self.weight("wq_neg", h, h),
            wk_neg: self.weight("wk_neg", h, h),
            w_alpha: self.weight("w_alpha", h, 3),
            b_alpha: self.row("b_alpha", 3, 0.0),
            w_pi: self.weight("w_pi", h, 4),
            b_pi: self.row("b_pi", 4, 0.0),
        }
    }

    fn channel(&mut self, d: usize) -> Channel<T> {
        Channel {
            w_ctx: self.weight("w_ctx", d, d),
            w_gamma: self.gate("w_gamma", d, d),
            b_gamma: self.row("b_gamma", d, 0.0),
        }
    }
}

impl<T> Theta<T> {
    /// Appelle `f` une fois par tenseur, dans l'ordre canonique.
    pub fn build(a: Arch, f: &mut dyn FnMut(Spec) -> T) -> Self {
        let mut b = Builder { f };
        let (h, d) = (a.d_h, a.d);

        let grow = GrowP {
            w_gr: b.gate("w_gr", h, 1),
            w_gc: b.gate("w_gc", h, 1),
            b_gr: b.row("b_gr", 1, 2.0),
            b_gc: b.row("b_gc", 1, 2.0),
            alpha_gr: b.row("alpha_gr", 1, 0.55),
            alpha_gc: b.row("alpha_gc", 1, 0.55),
        };
        let hyp = HypP {
            w_in: b.weight("w_in", a.d_feat(), h),
            b_in: b.row("b_in", h, 0.0),
            enc: (0..a.n_enc).map(|_| b.enc_layer(a)).collect(),
            q_hyp: b.tensor("q_hyp", a.k_h, h, Init::Glorot(1.0), false),
            w_les: b.weight("w_les", a.d_les, h),
            refine: (0..a.n_ref).map(|_| b.ref_layer(h)).collect(),
            ffn: b.mlp(h, 4 * h, h),
            gamma: b.row("gamma_h", h, 1.0),
        };
        let proj = ProjP {
            omega_r: b.tensor("omega_r", 1, a.d_pos / 2, Init::Freqs, false),
            omega_c: b.tensor("omega_c", 1, a.d_pos / 2, Init::Freqs, false),
            w_sl: b.weight("w_sl", 2 + a.d_pos, h),
            w_cn: b.weight("w_cn", 2 + a.d_pos, h),
            w_hl: b.weight("w_hl", h, h),
            w_hc: b.weight("w_hc", h, h),
            att_r: b.mha(h),
            gamma_r: b.row("gamma_r", h, 1.0),
            w_sr: b.gate("w_sr", h, 1),
            b_sr: b.row("b_sr", 1, -2.0),
            w_init: b.weight("w_init", h, d),
            b_init: b.row("b_init", d, 0.0),
            trans: (0..a.k_f).map(|_| b.transition(h)).collect(),
            att_c: b.mha(h),
            gamma_c1: b.row("gamma_c1", h, 1.0),
            att_cau: b.mha(h),
            gamma_c2: b.row("gamma_c2", h, 1.0),
            w_cq: b.weight("w_cq", h, h),
            w_ck: b.weight("w_ck", h, h),
            w_st: b.gate("w_st", h, 1),
            b_st: b.row("b_st", 1, -2.0),
            w_qr: b.weight("w_qr", h, h),
            w_qc: b.weight("w_qc", h, h),
        };
        let rec = RecP {
            channels: (0..=a.k_f).map(|_| b.channel(d)).collect(),
            b_ctx: b.row("b_ctx", d, 0.0),
            w_z: b.weight("w_z", d, d),
            b_z: b.row("b_z", d, 0.0),
            w_f: b.gate("w_f", d, d),
            b_f: b.row("b_f", d, 2.0),
            w_i: b.gate("w_i", d, d),
            b_i: b.row("b_i", d, -2.0),
            w_u: b.gate("w_u", d, d),
            b_u: b.row("b_u", d, 0.0),
            w_q: b.weight("w_q", d, 1),
        };
        let abst = AbsP {
            rel: b.mlp(a.m_lag + 4, a.d_r, a.d_r),
            w0: b.weight("abs.w0", a.d_psi(), a.d_abs),
            w1: b.weight("abs.w1", a.d_psi(), a.d_abs),
            b1: b.row("abs.b1", a.d_abs, 0.0),
            w2: b.weight("abs.w2", a.d_abs, a.d_abs),
            b2: b.row("abs.b2", a.d_abs, 0.0),
            gamma: b.row("abs.gamma", a.d_abs, 1.0),
        };
        let critic = b.mlp(a.d_critic(), a.d_v, 1);
        let lesson = b.mlp(a.d_diag(), a.d_les, a.d_les);

        Self { grow, hyp, proj, rec, abst, critic, lesson }
    }
}

/// Θ en mémoire, tenseurs dans l'ordre canonique.
pub struct Weights {
    pub arch: Arch,
    pub specs: Vec<Spec>,
    pub tensors: Vec<Rc<Mat>>,
}

impl Weights {
    pub fn specs_of(arch: Arch) -> Vec<Spec> {
        let mut specs = Vec::new();
        Theta::<()>::build(arch, &mut |s| specs.push(s));
        specs
    }

    pub fn init(arch: Arch, rng: &mut Rng) -> Self {
        let specs = Self::specs_of(arch);
        let tensors = specs.iter().map(|s| Rc::new(s.sample(rng))).collect();
        Self { arch, specs, tensors }
    }

    /// N_Θ
    pub fn count(&self) -> usize {
        self.specs.iter().map(Spec::size).sum()
    }

    pub fn is_finite(&self) -> bool {
        self.tensors.iter().all(|t| t.is_finite())
    }

    /// Pose Θ sur la bande ; `trainable = false` ne construit aucun graphe arrière.
    /// Le vecteur rendu suit l'ordre de `tensors`.
    pub fn bind(&self, tape: &Tape, trainable: bool) -> (Theta<Var>, Vec<Var>) {
        let vars: Vec<Var> = self
            .tensors
            .iter()
            .map(|m| match trainable {
                true => tape.param(Rc::clone(m)),
                false => tape.constant(Rc::clone(m)),
            })
            .collect();
        let mut next = vars.iter().copied();
        let theta = Theta::build(self.arch, &mut |_| next.next().expect("Θ incomplet"));
        (theta, vars)
    }
}