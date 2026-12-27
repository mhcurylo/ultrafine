//! Command line of [`ultrafine_migrate::migrate`].

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use ultrafine_migrate::{Error, Options, migrate};

const HELP: &str = "\
Convert an ultrafine-vec 0.2.x or 0.3.x store, or a directory written by VerifiedIndex.save up to
0.4.x, to a store of the current on-disk format.

Usage: ultrafine-migrate [OPTIONS] SRC DST

  SRC  store or index directory, opened read-only and never modified
  DST  directory to create; it must be missing or empty

Options:
  --key-map FILE  where to write the old names of renamed ids (default: DST.ids.jsonl)
  -h, --help      print this help
  -V, --version   print the version

An id that is the exact text of a number below 2^64 or of a lowercase hyphenated UUID is kept.
Any other id becomes RecordId::from_name(id) (Python: record_id_from_name(id)).
A null payload becomes {}; any other payload p that is not a JSON object becomes {\"value\": p}.
An index becomes a cosine store whose ids are the row numbers.

DST appears only after every record was read back and compared with SRC.
Exit status: 0 done, 1 the comparison failed, 2 anything else.
";

enum Command {
    Print(String),
    Migrate(PathBuf, PathBuf, Options),
}

fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut options = Options::default();
    let mut paths = Vec::new();
    let mut args = args.into_iter();
    let mut only_paths = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            _ if only_paths => paths.push(PathBuf::from(arg)),
            Some("--") => only_paths = true,
            Some("-h" | "--help") => return Ok(Command::Print(HELP.to_owned())),
            Some("-V" | "--version") => {
                return Ok(Command::Print(format!(
                    "ultrafine-migrate {}\n",
                    env!("CARGO_PKG_VERSION")
                )));
            }
            Some("--key-map") => {
                let file = args.next().ok_or("--key-map needs a file")?;
                options.key_map = Some(file.into());
            }
            Some(flag) if flag.starts_with('-') => return Err(format!("unknown option {flag}")),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    match <[PathBuf; 2]>::try_from(paths) {
        Ok([src, dst]) => Ok(Command::Migrate(src, dst, options)),
        Err(paths) => Err(format!("expected SRC and DST, got {} paths", paths.len())),
    }
}

fn main() -> ExitCode {
    let (src, dst, options) = match parse(std::env::args_os().skip(1)) {
        Ok(Command::Print(text)) => {
            print!("{text}");
            return ExitCode::SUCCESS;
        }
        Ok(Command::Migrate(src, dst, options)) => (src, dst, options),
        Err(message) => {
            eprintln!("error: {message}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    match migrate(src, &dst, &options) {
        Ok(report) => {
            println!(
                "{} records copied to {} and compared",
                report.records,
                dst.display()
            );
            if let Some(key_map) = &report.key_map {
                println!(
                    "{} ids renamed; old names in {}",
                    report.renamed,
                    key_map.display()
                );
            }
            if report.wrapped > 0 {
                println!("{} payloads wrapped as {{\"value\": ...}}", report.wrapped);
            }
            if report.nulls > 0 {
                println!("{} null payloads stored as {{}}", report.nulls);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(if matches!(e, Error::Check(_)) { 1 } else { 2 })
        }
    }
}
