//! Cross-platform OS Platform Abstraction Layer (PAL) for Windows and Native Linux x86-64
//! (Wayland-only): 64 KiB aliased virtual memory (`memfd_create` / `VirtualAlloc2`),
//! coherent write tracking (`UFFD_FEATURE_WP_ASYNC` + `PAGEMAP_SCAN` + `SIGSEGV` / `MEM_WRITE_WATCH` + VEH),
//! wait-on-address & NT sync (`futex` + `/dev/ntsync` / `WakeByAddressAll`), guest x64 `GS:` TEB,
//! and Wayland/PipeWire host I/O traits.
