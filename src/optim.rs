use std::rc::Rc;
use crate::config::Hyper;
use crate::loss::TrainConfig;
use crate::mat::{Mat, Real};
use crate::tape::{Grads, Var};
use crate::theta::Weights;

pub struct AdamW {
    beta1: f64,
    beta2: f64,
    eps: f64,
    step: u64,
    m: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
}

impl AdamW {
    pub fn new(weights: &Weights) -> Self {
        let m = weights.specs.iter().map(|s| vec![0.0; s.size()]).collect();
        let v = weights.specs.iter().map(|s| vec![0.0; s.size()]).collect();
        Self { beta1: 0.9, beta2: 0.98, eps: 1e-8, step: 0, m, v }
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }
    
    pub fn step(
        &mut self,
        weights: &mut Weights,
        grads: &Grads,
        vars: &[Var],
        lr: Real,
        weight_decay: Real,
        clip: Real,
    ) -> Result<Real, &'static str> {
        assert_eq!(vars.len(), weights.tensors.len(), "arité gradients/poids");
        let list: Vec<Option<&Mat>> = vars.iter().map(|&v| grads.get(v)).collect();
        self.apply(weights, &list, lr, weight_decay, clip)
    }
    pub fn step_raw(
        &mut self,
        weights: &mut Weights,
        grads: &[Option<Mat>],
        lr: Real,
        weight_decay: Real,
        clip: Real,
    ) -> Result<Real, &'static str> {
        assert_eq!(grads.len(), weights.tensors.len(), "arité gradients/poids");
        let list: Vec<Option<&Mat>> = grads.iter().map(Option::as_ref).collect();
        self.apply(weights, &list, lr, weight_decay, clip)
    }
    fn apply(
        &mut self,
        weights: &mut Weights,
        grads: &[Option<&Mat>],
        lr: Real,
        weight_decay: Real,
        clip: Real,
    ) -> Result<Real, &'static str> {
        let mut norm_sq: f64 = 0.0;
        for g in grads.iter().flatten() {
            for &x in &g.d {
                if !x.is_finite() {
                    return Err("gradient non fini");
                }
                let xf = x as f64;
                norm_sq += xf * xf;
            }
        }
        if !norm_sq.is_finite() {
            return Err("norme de gradient non finie");
        }
        let norm = norm_sq.sqrt();
        let scale = if clip > 0.0 && norm > clip as f64 { clip as f64 / norm } else { 1.0 };
        self.step += 1;
        let bc1 = 1.0 - self.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.beta2.powi(self.step as i32);
        let lr_f = lr as f64;
        let wd_f = weight_decay as f64;
        for (i, ((spec, w), g_opt)) in weights
            .specs
            .iter()
            .zip(&mut weights.tensors)
            .zip(grads)
            .enumerate()
        {
            let g_slice = g_opt.map(|m| m.d.as_slice());
            let wd = if spec.decay { 1.0 - lr_f * wd_f } else { 1.0 };
            let m = &mut self.m[i];
            let v = &mut self.v[i];
            let mat = Rc::make_mut(w);
            for k in 0..mat.d.len() {
                let g = g_slice.map_or(0.0, |s| s[k] as f64 * scale);
                m[k] = self.beta1 * m[k] + (1.0 - self.beta1) * g;
                v[k] = self.beta2 * v[k] + (1.0 - self.beta2) * g * g;
                let step_val = (m[k] / bc1) / ((v[k] / bc2).sqrt() + self.eps);
                let updated = mat.d[k] as f64 * wd - lr_f * step_val;
                mat.d[k] = updated as Real;
            }
        }
        if !weights.is_finite() {
            return Err("poids devenus non finis après mise à jour");
        }
        Ok(norm as Real)
    }
}

pub fn cosine_lr(step: usize, total: usize, tc: &TrainConfig) -> Real {
    if total == 0 {
        return tc.lr_min;
    }
    let warm = tc.warmup_steps.min(total);
    if warm > 0 && step < warm {
        return tc.lr_max * ((step + 1) as Real / warm as Real);
    }
    let denom = (total.saturating_sub(warm)).max(1) as f64;
    let progress = ((step.saturating_sub(warm)) as f64 / denom).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    (tc.lr_min as f64 + (tc.lr_max as f64 - tc.lr_min as f64) * cos) as Real
}
pub fn anneal(step: usize, total: usize, hp: &mut Hyper, tc: &mut TrainConfig) {
    let p = (step as f64 / total.max(1) as f64).clamp(0.0, 1.0);
    let lerp = |a: f64, b: f64| (a + (b - a) * p) as f32;
    hp.tau_g = lerp(1.0, 0.5);
    hp.tau_s = lerp(1.0, 0.5);
    hp.tau_h = lerp(1.0, 0.5);
    tc.tau_pi = lerp(1.0, 0.25) as Real;
    // NT1 : 0,05 -> 0,5 sur le premier tiers, puis 0,5 -> 1 sur le deuxième.
    let x = 3.0 * p;
    let nt1 = if x < 1.0 { 0.05 + 0.45 * x } else { 0.5 + 0.5 * (x - 1.0).min(1.0) };
    tc.lambda_nt1 = nt1 as Real;
    tc.apply_to(hp);
}