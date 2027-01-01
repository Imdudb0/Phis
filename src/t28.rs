use crate::memory::Memory;
use crate::multi::Signature::{Irreducible, Multiple, Unique};

const CORPUS: &[&str] = &[
    "Marie dort.", "Anne dort.", "Paul dort.", "Luc dort.", "Jean dort.",
    "Paul a consulté un avocat.", "Paul a consulté un médecin.", "Paul a consulté un notaire.",
    "Luc a mangé un avocat.", "Luc a mangé un kiwi.", "Luc a mangé un citron.",
    "Anne a vu un médecin.", "Anne a vu un notaire.", "Anne a vu un kiwi.", "Anne a vu un citron.",
    "La petite sort.", "La fille sort.", "La dame sort.",
    "Une petite lumière brille.", "Une douce lumière brille.", "Une fraîche lumière brille.",
    "Luc brise le verre.", "Luc casse le verre.", "Luc lave le verre.",
    "La brise tombe.", "La pluie tombe.", "La neige tombe.",
    "Il regarde la glace.", "Il regarde la porte.", "Il regarde la vitre.",
    "Le froid me glace.", "Le froid me mouille.", "Le froid me pique.",
    "La fille casse la porte.", "La fille lave la porte.",
    "La douce pluie la mouille.", "La douce neige la mouille.",
];

fn plain(s: &str) -> Vec<u8> {
    s.as_bytes().to_vec()
}

/// Permutation fixe des octets (167 est impair, donc bijective).
fn renamed(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b.wrapping_mul(167).wrapping_add(13)).collect()
}

fn recall(skip: &str, code: fn(&str) -> Vec<u8>) -> Memory {
    let mut m = Memory::default();
    for line in CORPUS.iter().filter(|&&l| l != skip) {
        m.hear(&code(line));
    }
    m
}

pub fn run() -> bool {
    let mut go = true;
    let mut check = |name: &str, ok: bool| {
        println!("  [{}] {name}", if ok { "OK" } else { "KO" });
        go &= ok;
    };
    println!("\nT2.8 : mémoire, égalité généralisée, multiplicité");
    let (seen, other) = (recall("", plain), recall("", renamed));
    for (s, want) in [
        ("La petite brise la glace.", Multiple),
        ("La petite casse la glace.", Unique),
        ("Marie a vu un avocat.", Multiple),
        ("Marie a mangé un avocat.", Unique),
    ] {
        let ok = !CORPUS.contains(&s)
            && seen.read(&plain(s)) == want
            && other.read(&renamed(s)) == want;
        check(&format!("{s} -> {want:?} (hors mémoire, renommage inclus)"), ok);
    }
    // Ablations : retirer une attestation doit supprimer l'ambiguïté.
    for (cut, s) in [
        ("La brise tombe.", "La petite brise la glace."),
        ("Paul a consulté un avocat.", "Marie a vu un avocat."),
    ] {
        let got = recall(cut, plain).read(&plain(s));
        check(&format!("sans « {cut} » : {s} -> Unique"), got == Unique);
    }
    let empty = Memory::default().read(&plain("Marie a vu un avocat."));
    check("sans mémoire : irréductible", empty == Irreducible);
    go
}