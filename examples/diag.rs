use std::path::Path;
use phisharp::Model;
use phisharp::learn::{Config, Sample};
use phisharp::net::Rng;
use phisharp::observe::observe;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = Model::load(Path::new(&a[1])).unwrap();
    let n: usize = a[2].parse().unwrap();
    let mut rng = Rng::new(Rng::new(1 ^ 0xE654_6B64_85EB_CA6B).next_u64());
    let cfg = Config::default();
    let edges = [4usize, 8, 16, 32, usize::MAX];
    let (mut truth, mut found) = ([0usize; 4], [0usize; 4]);
    for _ in 0..n {
        let s = Sample::draw(&mut rng, &cfg);
        let seen = observe(&model.observer, &s.grid, s.reach);
        for (k, rel) in s.rels.iter().enumerate() {
            let uses = s.cause.iter().filter(|&&l| usize::from(l) == k + 1).count();
            let b = (0..4).find(|&b| uses < edges[b + 1]).unwrap();
            truth[b] += 1;
            found[b] += usize::from(seen.iter().any(|h| h.rel == *rel));
        }
    }
    for b in 0..4 {
        let hi = if edges[b + 1] == usize::MAX { "∞".to_string() } else { edges[b + 1].to_string() };
        println!("  cellules vraiment causées {:>2}–{:<2} : {:>3}/{:<3} retrouvées ({:.0} %)", edges[b], hi, found[b], truth[b], 100.0 * found[b] as f64 / truth[b].max(1) as f64);
    }
}