#!/bin/zsh
# Differential test of tools/nano-server/src/request.rs, CPU only, offline.
# Usage: nano_request.sh [cases]. PYTHON needs jinja2.
set -eu -o pipefail
cd "${0:A:h}/.."
python=${PYTHON:-$HOME/.omlx-venv/bin/python}
out=$(mktemp -d /tmp/nano-request.XXXXXX)
trap 'rm -rf "$out"' EXIT
mkdir $out/src
# The server's own dependency lines and lock file, without the server.
{ print '[package]\nname = "nano-server"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]'
  grep -E '^(serde_json|getrandom) ' tools/nano-server/Cargo.toml } > $out/Cargo.toml
# Without this feature serde_json reads some floats one unit off.
grep -q float_roundtrip $out/Cargo.toml || {
  echo 'NOTE: tools/nano-server/Cargo.toml lacks the serde_json feature "float_roundtrip"; added for this test only'
  sed -i '' 's/"preserve_order"/"preserve_order", "float_roundtrip"/' $out/Cargo.toml
}
cp tools/nano-server/Cargo.lock $out/
cat > $out/src/main.rs <<RUST
#[path = "$PWD/tools/nano-server/src/request.rs"]
mod request;
use std::io::{BufRead, Write};
fn main() {
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let body = serde_json::from_str(&line[1..]).expect("body");
        let reply = match request::request(&body, line.starts_with('1')) {
            Ok(wire) => serde_json::json!({"ok": wire}),
            Err(e) => serde_json::json!({"error": e}),
        };
        writeln!(out, "{reply}").unwrap();
    }
}
RUST
cargo build --release --offline --quiet --manifest-path $out/Cargo.toml
PYTHONDONTWRITEBYTECODE=1 $python bench/nano_request.py $out/target/release/nano-server ${1:-60000}
