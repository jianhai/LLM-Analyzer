use llm_analyzer::{Result, api};
use serde_json::{Value, json};
use std::io::{self, BufRead, Read};

fn dispatch(input: &str) -> Result<Value> {
    let v: Value = serde_json::from_str(input).map_err(|e| e.to_string())?;
    // A malformed request must not take down other clients of the JSONL worker.
    std::panic::catch_unwind(|| api::execute(&v))
        .map_err(|_| "Invalid input or dimension overflow".to_string())?
}
fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("-h" | "--help")) {
        println!(
            "genz [request.json | --json JSON | --stream | --import-example | --import bundle.json | --list-imported | --delete model|system NAME]\nReads one JSON request from stdin by default. See README.md for commands and fields."
        );
        return Ok(());
    }
    if args.as_slice() == ["--import-example"] {
        print!("{}", api::IMPORT_EXAMPLE);
        return Ok(());
    }
    if args.as_slice() == ["--stream"] {
        for line in io::stdin().lock().lines() {
            let line = line.map_err(|e| e.to_string())?;
            let value = match dispatch(&line) {
                Ok(v) => json!({"ok":v}),
                Err(e) => json!({"error":e}),
            };
            println!("{value}");
        }
        return Ok(());
    }
    let input = match args.as_slice() {
        [] => {
            let mut s = String::new();
            io::stdin()
                .read_to_string(&mut s)
                .map_err(|e| e.to_string())?;
            s
        }
        [flag, s] if flag == "--json" => s.clone(),
        [flag] if flag == "--list-imported" => json!({"command":"imported_catalog"}).to_string(),
        [flag, kind, name] if flag == "--delete" => {
            json!({"command":"delete_catalog", "kind":kind, "name":name}).to_string()
        }
        [flag, path] if flag == "--import" => {
            let file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
            let bundle: Value =
                serde_json::from_reader(file).map_err(|e| format!("{path}: {e}"))?;
            json!({"command":"import_catalog", "bundle":bundle}).to_string()
        }
        [file] => std::fs::read_to_string(file).map_err(|e| e.to_string())?,
        _ => return Err("use genz --help for usage".into()),
    };
    println!("{}", dispatch(&input)?);
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("genz: {e}");
        std::process::exit(1)
    }
}
