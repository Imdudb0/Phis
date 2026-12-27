use sharp::{ask, model::Model};
use std::io::{self, Write};

fn usage() -> io::Error {
    io::Error::other("usage : ask --model out/sharp.phis --file perceived.eff")
}

fn run() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [m, model, f, file] = args.as_slice() else {
        return Err(usage());
    };
    if m != "--model" || f != "--file" {
        return Err(usage());
    }
    let model = Model::load(model)?;
    let effect = std::fs::read(file)?;
    io::stdout().write_all(&ask(&model, &effect))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ask: {e}");
        std::process::exit(1);
    }
}