//! Deux propriétés que le code promet et que rien ne vérifiait :
//! l'explication ne dépend d'aucune valeur d'octet, et le Moule n'a rien à réparer.
use phisharp::Model;
use phisharp::conjecture::abduce;
use phisharp::explain::conclude_with;
use phisharp::learn::{Config, Sample};
use phisharp::memory::{Memory, Perception};
use phisharp::net::Rng;
fn model(seed: u64) -> Model {
    Model::new(Memory::new(16, 24).unwrap(), seed)
}
fn effect(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let alpha = 2 + rng.below(12);
    let mut grid: Vec<Vec<u8>> = Vec::new();
    for r in 0..rows {
        let mut row = Vec::with_capacity(cols);
        for c in 0..cols {
            let copy = r > 0 && c > 0 && rng.chance(0.75);
            row.push(if copy { grid[r - 1][c - 1] } else { 65 + rng.below(alpha) as u8 });
        }
        grid.push(row);
    }
    grid.join(&b'\n')
}
fn bijection(rng: &mut Rng) -> [u8; 256] {
    let mut rest: Vec<u8> = (0..=255u8).filter(|&b| b != b'\n').collect();
    for i in (1..rest.len()).rev() {
        rest.swap(i, rng.below(i + 1));
    }
    let mut perm = [b'\n'; 256];
    let mut next = rest.into_iter();
    for b in (0..=255u8).filter(|&b| b != b'\n') {
        perm[usize::from(b)] = next.next().unwrap();
    }
    perm
}
#[test]
fn explanation_is_blind_to_byte_values() {
    let model = model(5);
    let mut rng = Rng::new(42);
    for (rows, cols) in [(8, 12), (14, 20), (16, 24), (30, 40), (40, 70), (9, 90)] {
        for _ in 0..3 {
            let a = effect(&mut rng, rows, cols);
            let perm = bijection(&mut rng);
            let b: Vec<u8> = a.iter().map(|&x| perm[usize::from(x)]).collect();
            let told = abduce(&model, &Perception::read(&a)).to_string();
            let permuted = abduce(&model, &Perception::read(&b)).to_string();
            assert_eq!(told, permuted, "{rows} × {cols}");
        }
    }
}
#[test]
fn no_cause_is_ever_refuted() {
    let model = model(11);
    let cfg = Config::default();
    let mut rng = Rng::new(3);
    let mut caused = 0;
    for _ in 0..60 {
        let s = Sample::draw(&mut rng, &cfg);
        let mold = conclude_with(&model, &s.grid, s.reach, &s.rels);
        assert!(mold.refuted.is_empty());
        assert!(mold.matches(&s.grid));
        caused += mold.uses.iter().sum::<u32>();
    }
    assert!(caused > 0, "le test ne doit pas passer à vide");
}