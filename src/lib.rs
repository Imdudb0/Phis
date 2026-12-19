//! Crate `phisharp` : implementation exacte des Lots 1 a 6.
//!
//! - Livraison 1/2 : `sha256`, `config`, `phis`, `canonical`, `memory`.
//! - Livraison 2/2 : `network`, `ask` (ainsi que `src/main.rs` et `tests/invariants.rs`).

pub mod canonical;
pub mod config;
pub mod memory;
pub mod phis;
pub mod sha256;

// Declares pour la livraison 2/2 :
//pub mod ask;
//pub mod network;