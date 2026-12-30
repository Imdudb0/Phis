use std::{env, fs, io::Write, path::Path};
use phisharp::agent::{infer, AgentCfg};
use phisharp::train::{train, TrainCfg};
use phisharp::model;

fn flag(a: &[String], n: &str) -> Option<String> {
    a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned()
}
fn main() {
    let a: Vec<String> = env::args().collect();
    match a.get(1).map(|s| s.as_str()).unwrap_or("") {
        "ask" => {
            let m = flag(&a, "--model").unwrap_or_else(|| "out/sharp.phis".into());
            let f = flag(&a, "--file").expect("--file requis");
            let pol = model::load(Path::new(&m)).expect("chargement .phis");
            let s = fs::read(f).expect("lecture perceived.eff");
            let o = infer(&pol, &s, &AgentCfg::default());
            std::io::stdout().write_all(&o.output).ok();
            eprintln!("alive={} void={} covered={}/{} emissions={}",
                o.alive, o.void_certified, o.covered, o.n, o.emissions);
        }
        "train" => {
            let o = flag(&a, "--out").unwrap_or_else(|| "out/sharp.phis".into());
            let mut cfg = TrainCfg::default();
            if let Some(v) = flag(&a, "--episodes") { cfg.episodes = v.parse().expect("--episodes entier"); }
            if let Some(v) = flag(&a, "--seed") { cfg.seed = v.parse().expect("--seed entier"); }
            let (pol, r) = train(&cfg);
            model::save(Path::new(&o), &pol).expect("sauvegarde .phis");
            eprintln!("ep={} first={:.3} last={:.3} witness={} free={}",
                r.episodes, r.mean_reward_first, r.mean_reward_last, r.witness_total, r.free_total);
        }
        "bench" => {
    let m = flag(&a, "--model").unwrap_or_else(|| "out/sharp.phis".into());
    let pol = model::load(Path::new(&m)).expect("chargement .phis");
    let n: usize = flag(&a, "--n").unwrap_or_else(|| "20".into()).parse().unwrap();
    let mut cfg = AgentCfg::default();
    if let Some(v) = flag(&a, "--chunk") { cfg.chunk = v.parse().unwrap(); }
    if let Some(v) = flag(&a, "--bind") { cfg.bind_per_accum = v.parse().unwrap(); }
    println!("famille        seed  survie  alive  void  em/acc  wr/fr");
    for fam in phisharp::streams::ALL {
        for seed in [11u64, 22] {
            let s = phisharp::streams::make(fam, n, &mut phisharp::rng::Rng::new(seed));
            let ep = phisharp::agent::run_episode(&pol, &s, &mut phisharp::rng::Rng::new(0), &cfg, true, false);
            println!("{:?}\t{}  {:.3}  {}  {}  {}/{}  {}/{}", fam, seed,
                ep.covered as f64 / ep.n.max(1) as f64, ep.alive, ep.void_certified,
                ep.emissions, ep.accepted, ep.witness_revisions, ep.free_revisions);
        }
    }
}
        _ => eprintln!("usage: ask --model out/sharp.phis --file perceived.eff | train [--out … --episodes … --seed …]"),
    }
}