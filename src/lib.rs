pub mod abduce;
pub mod memory;
pub mod net;

/// Valeur qui suit `name` sur la ligne de commande.
pub fn option(name: &str) -> Option<String> {
    let mut args = std::env::args().skip(1);
    args.find(|a| a == name)?;
    args.next()
}