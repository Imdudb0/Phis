pub mod core;
pub mod generator;
pub mod math;
pub mod memory;
pub mod model;
pub mod mold;
pub mod relation;
pub mod verifier;

/// Capacité maximale de longueur perçue en un seul coup par la mémoire matricielle.
pub const DEFAULT_L_CAP: usize = 48;
/// Capacité maximale de largeur (nombre de symboles/rôles relationnels distincts simultanés).
pub const DEFAULT_W_CAP: usize = 32;

/// Dimensions fixes de la procédure neuronale connexionniste.
pub const D_IN: usize = 16;
pub const D_GEOM: usize = 12;
pub const D_MODEL: usize = 32;
pub const N_HEADS: usize = 4;
pub const D_HEAD: usize = 8; // N_HEADS * D_HEAD == D_MODEL
pub const D_FF: usize = 64;
pub const D_STATE: usize = 16;
pub const D_MOLD: usize = 16;
pub const L_SUB: usize = 3;
pub const REFLEXIVE_STEPS: usize = 3;