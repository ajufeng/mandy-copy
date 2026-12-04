//! A command whose stdout cannot be written to goes on instead of panicking:
//! a launcher that closes the pipe it started the run with leaves exactly
//! that, and `println!` panics on it (the panic ends the command with 101).
//!
//! Windows only. On Linux, `std` swallows an `EBADF` from a write to stdout:
//! `StdoutRaw::write` maps a bad descriptor to `Ok` with the buffer's length,
//! so the read-only descriptor this test uses as stdout (the premise below)
//! would not make `println!` panic, and the command would end with 0 whether or
//! not the fix is in place: the test would prove nothing. Every other error,
//! a closed pipe's `EPIPE` included, still reaches `println!`. On Windows the
//! error reaches it, which panics and ends the command with 101 — what the last
//! assertion catches.

#![cfg(windows)]

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

#[test]
fn a_command_whose_stdout_cannot_be_written_does_not_panic() {
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    // The premise: a handle opened for reading refuses every write, which is
    // what a closed pipe is to a write.
    let mut read_only = std::fs::File::open(&input).expect("open the input");
    assert!(
        writeln!(read_only, "probe").is_err(),
        "expected a file opened for reading to refuse a write"
    );

    // And it does write: `census` says what it scanned, or the run below would
    // pass without proving anything.
    let written = Command::new(env!("CARGO_BIN_EXE_leonida"))
        .arg("census")
        .arg(&input)
        .output()
        .expect("run leonida");
    let stdout = String::from_utf8_lossy(&written.stdout);
    assert!(
        stdout.contains("images scanned"),
        "census wrote nothing to stdout:\n{stdout}"
    );

    // `census` writes its counts to stdout, here that unwritable handle.
    let child = Command::new(env!("CARGO_BIN_EXE_leonida"))
        .arg("census")
        .arg(&input)
        .stdout(Stdio::from(read_only))
        .stderr(Stdio::piped())
        .spawn()
        .expect("run leonida");
    let output = child.wait_with_output().expect("wait for leonida");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "census ended on a stdout it cannot write to (status={:?}):\n{stderr}",
        output.status
    );
}
