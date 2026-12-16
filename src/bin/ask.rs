use phisharp::model::load_model;
use phisharp::verifier::abduce_stream;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;

fn print_usage_and_exit() -> ! {
    eprintln!("Usage: ask --model <path> --file <path>");
    process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        print_usage_and_exit();
    }

    let mut model_path: Option<PathBuf> = None;
    let mut file_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--file" if i + 1 < args.len() => {
                file_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => print_usage_and_exit(),
        }
    }

    let (Some(m_path), Some(f_path)) = (model_path, file_path) else {
        print_usage_and_exit();
    };

    let model = match load_model(&m_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Erreur lecture modèle {:?}: {}", m_path, e);
            process::exit(1);
        }
    };

    let perceived = match fs::read(&f_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Erreur lecture perception {:?}: {}", f_path, e);
            process::exit(1);
        }
    };

    let result = abduce_stream(&model, &perceived);
    let mut out = io::stdout().lock();
    if let Err(e) = out.write_all(&result.conclusion_bytes) {
        eprintln!("Erreur écriture conclusion: {}", e);
        process::exit(1);
    }
    let _ = out.flush();
}