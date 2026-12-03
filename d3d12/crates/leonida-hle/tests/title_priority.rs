#![cfg(windows)]

use leonida_hle::modules::kernel::SetThreadPriority;
use std::{env, process::Command};
use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};

#[test]
fn highest_request_obeys_the_selected_ceiling() {
    const EXPECTED: &str = "TEST_EXPECTED_TITLE_THREAD_PRIORITY";
    if let Ok(expected) = env::var(EXPECTED) {
        // SAFETY: this pseudo-handle belongs to the calling test thread.
        let thread = unsafe { GetCurrentThread() };
        assert_ne!(SetThreadPriority(thread, 2), 0);
        // SAFETY: the calling thread is still running.
        assert_eq!(unsafe { GetThreadPriority(thread) }, expected.parse::<i32>().unwrap());
        return;
    }

    // The runtime reads its priority policy once per process, as it does on a game launch.
    for ceiling in ["0", "2"] {
        let status = Command::new(env::current_exe().unwrap())
            .args(["--exact", "highest_request_obeys_the_selected_ceiling"])
            .env("LEONIDA_TITLE_PRIORITY_MAX", ceiling)
            .env("LEONIDA_TITLE_PRIORITIES", "1")
            .env(EXPECTED, ceiling)
            .status()
            .unwrap();
        assert!(status.success(), "highest request with ceiling {ceiling}");
    }
}
