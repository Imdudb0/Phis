pub mod config;
pub mod params;
pub mod rng;
pub mod sha256;
pub mod tensor;
pub mod mod_g;
pub mod mod_r;
pub mod mod_rec;
pub mod wpass;
pub mod mod_h;
pub mod mod_lambda;
pub mod mod_out;
pub mod mod_pi;
pub mod mod_reabd;
pub mod data;
pub mod dynamics;
pub mod loss;

// Modules déclarés et livrés dans les parties suivantes :
// Partie 2 : wpass, mod_g, mod_r, mod_rec
// Partie 3 : mod_h, mod_pi, mod_out, mod_lambda, mod_reabd
// Partie 4 : dynamics, data, loss

pub const ALPHABET_SIZE: usize = 256;
pub const MAGIC_BYTES: [u8; 8] = *b"PHIS\x00\x01\x00\x00";
pub const HEADER_BYTES: u32 = 192;
pub const SYM_GROUP_SA: u32 = 0;
pub const DTYPE_F32: u32 = 1;
pub const DTYPE_F64: u32 = 2;
pub const FLAG_BITPACK_OBS: u8 = 1 << 0;
pub const FLAG_EPS_BWD_CLIP: u8 = 1 << 1;

#[inline]
pub fn safe_denom(u: f64) -> f64 {
    let g = tensor::heaviside(u - 0.5);
    u * g + (1.0 - g)
}

#[inline]
pub fn safe_denom_usize(u: usize) -> f64 {
    if u >= 1 { u as f64 } else { 1.0 }
}

#[inline]
pub fn safe_eps(u: f64, eps: f64) -> f64 {
    if u > eps { u } else { eps }
}