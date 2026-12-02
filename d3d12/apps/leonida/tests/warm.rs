#![cfg(windows)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn warm_used_tries_the_library_before_falling_back_to_workers() {
    warm_with_refused_pipeline(false);
}

#[test]
fn diagnostic_file_failure_still_allows_the_driver_worker() {
    warm_with_refused_pipeline(true);
}

fn warm_with_refused_pipeline(block_slow_file: bool) {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let scratch = Scratch(std::env::temp_dir().join(format!("leonida-warm-{}-{nonce}", std::process::id())));
    let dir = scratch.0.join("pipelines");
    fs::create_dir_all(&dir).unwrap();
    // Two hand-made records with no shader stages. The used one cannot be
    // kept or made, so a failed library attempt must reach the driver worker.
    let used = [1u8; 16];
    let mut book = Vec::new();
    for key in [used, [2u8; 16]] {
        book.extend(18u32.to_le_bytes());
        book.extend(key);
        book.extend([0, 0]);
    }
    fs::write(dir.join("known-pipelines.bin"), book).unwrap();
    fs::write(dir.join("known-shaders.bin"), []).unwrap();
    fs::write(dir.join("early-pipelines.txt"), format!("{}\n", "01".repeat(16))).unwrap();
    if block_slow_file {
        fs::create_dir(dir.join("slow-pipelines.txt")).unwrap();
    }

    let output = Command::new(env!("CARGO_BIN_EXE_leonida"))
        .args(["warm", "--used", "--jobs", "1"])
        .current_dir(&scratch.0)
        .env("LEONIDA_CACHE_DIR", &scratch.0)
        .env("LEONIDA_DATA_DIR", &scratch.0)
        .env_remove("LEONIDA_CONFIG")
        .env("LEONIDA_WARM_LIBRARY", "1")
        .env("LEONIDA_WARM_DONE_ALL", "0")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{output:?}");
    let library = stdout.find("1 pipelines through the pipeline library").expect(&stdout);
    let driver = stdout.find("1 have no host pipeline").expect(&stdout);
    assert!(library < driver, "{stdout}");
    assert!(!dir.join("host-pipelines.bin").exists());
    assert!(fs::read_to_string(dir.join("warm-done.txt")).unwrap().is_empty());
}
