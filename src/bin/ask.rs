//! ask — la seule forme de requête :
//!
//! ```text
//! ask --model out/sharp.phis --file perceived.eff
//! ```
//!
//! L'agent lit la perception telle qu'elle est (`\n` pour la forme, tout autre octet pour
//! une valeur), l'abduit avec le modèle appris et écrit ce qu'il en conclut : une conclusion
//! si sa mémoire tient l'effet d'un coup, une conjecture sinon.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use phisharp::Model;
use phisharp::conjecture::abduce;
use phisharp::memory::Perception;

const USAGE: &str = "usage : ask --model out/sharp.phis --file perceived.eff";

/// `--model` et `--file`, chacun une fois et suivi de sa valeur, dans n'importe quel ordre.
/// Aucune autre forme n'est une requête.
fn query(mut args: impl Iterator<Item = OsString>) -> Option<(PathBuf, PathBuf)> {
    let mut model: Option<PathBuf> = None;
    let mut file: Option<PathBuf> = None;
    while let Some(flag) = args.next() {
        let slot = match flag.to_str()? {
            "--model" => &mut model,
            "--file" => &mut file,
            _ => return None,
        };
        if slot.is_some() {
            return None;
        }
        *slot = Some(PathBuf::from(args.next()?));
    }
    Some((model?, file?))
}

/// Charge le modèle, lit la perception telle quelle, abduit, rend le compte rendu.
fn answer(model: &Path, file: &Path) -> Result<String, String> {
    let agent = Model::load(model).map_err(|e| format!("{} : {e}", model.display()))?;
    let effect = fs::read(file).map_err(|e| format!("{} : {e}", file.display()))?;
    Ok(abduce(&agent, &Perception::read(&effect)).to_string())
}

fn main() -> ExitCode {
    let Some((model, file)) = query(env::args_os().skip(1)) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let told = answer(&model, &file).and_then(|text| {
        match io::stdout().lock().write_all(text.as_bytes()) {
            Err(e) if e.kind() != io::ErrorKind::BrokenPipe => Err(e.to_string()),
            _ => Ok(()),
        }
    });
    match told {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ask : {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use phisharp::memory::Memory;

    fn args(list: &[&str]) -> std::vec::IntoIter<OsString> {
        list.iter().map(|s| OsString::from(*s)).collect::<Vec<_>>().into_iter()
    }

    #[test]
    fn the_query_has_one_form() {
        let both = Some((PathBuf::from("m.phis"), PathBuf::from("p.eff")));
        assert_eq!(query(args(&["--model", "m.phis", "--file", "p.eff"])), both);
        assert_eq!(query(args(&["--file", "p.eff", "--model", "m.phis"])), both);
        let refused: &[&[&str]] = &[
            &[],
            &["--model", "m.phis"],
            &["--file", "p.eff"],
            &["--model", "m.phis", "--file"],
            &["--model", "a", "--model", "b", "--file", "p.eff"],
            &["--model=m.phis", "--file=p.eff"],
            &["--model", "m.phis", "--file", "p.eff", "--verbose"],
            &["m.phis", "p.eff"],
        ];
        for case in refused {
            assert_eq!(query(args(case)), None, "{case:?}");
        }
    }

    #[test]
    fn a_saved_model_answers_a_query() {
        let dir = env::temp_dir().join(format!("phisharp-ask-{}", std::process::id()));
        let (model, file) = (dir.join("sharp.phis"), dir.join("perceived.eff"));
        Model::new(Memory::new(8, 16).unwrap(), 1).save(&model).unwrap();
        fs::write(&file, b"abcabc\nabcabc\nabcabc\n").unwrap();
        let text = answer(&model, &file).unwrap();
        assert!(text.contains("verdict"));
        assert!(answer(&model, &dir.join("absent.eff")).is_err());
        assert!(answer(&dir.join("absent.phis"), &file).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}