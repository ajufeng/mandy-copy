//! Release-mode quantitative performance benchmark suite (`vk-bench`) for the `vulkan/` Rust crates.
//!
//! Measures all 22 workspace crates across 13 benchmark suites (10 subsystem groups: Command IR,
//! Memory Coherence & OS PAL, Shader Recompiler Stack, Textures & Present, Scheduler & Pipelines,
//! Xbox D3D12-X COM ABI, Vulkan Replay Engine, Diagnostics, Native Linux Win64 Execution, and
//! End-to-End Runtime Integration Bridge) with Markdown and structured JSON output for
//! longitudinal regression tracking.

mod bench_bridge;
mod bench_cmd_ir;
mod bench_diag_linux;
mod bench_memory_pal;
mod bench_replay_d3d12x;
mod bench_sched_pipelines;
mod bench_shader;
mod bench_textures_present;
mod stats;

use std::env;
use std::fs;
use std::process::ExitCode;

use stats::{BenchConfig, BenchReport, CountingAllocator, GpuContext};

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn print_usage() {
    println!(
        "\
vk-bench — quantitative benchmark suite for vulkan/ crates

USAGE:
    vk-bench [OPTIONS]

OPTIONS:
    --filter <substring>   Run only benchmarks whose suite or name contains <substring>
    --json <path|->        Emit structured JSON report to <path> (or stdout if '-')
    --markdown             Explicitly print Markdown table to stdout (default unless --json -)
    --quick                Short CI / validation mode with reduced iteration counts
    --no-gpu               Skip live Vulkan GPU benchmarks (CPU-only suites)
    --iters <n>            Override measured iteration count for every benchmark
    -h, --help             Print this help message"
    );
}

fn parse_args<I>(args: I) -> Result<Option<BenchConfig>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cfg = BenchConfig::default();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--quick" => cfg.quick = true,
            "--no-gpu" => cfg.no_gpu = true,
            "--markdown" => cfg.markdown = true,
            "--filter" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--filter requires a substring argument".to_owned())?;
                cfg.filter = Some(val);
            }
            "--json" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--json requires a file path or '-'".to_owned())?;
                cfg.json_out = Some(val);
            }
            "--iters" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--iters requires a positive integer".to_owned())?;
                let n = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters value '{raw}'"))?;
                if n == 0 {
                    return Err("--iters must be >= 1".to_owned());
                }
                cfg.iters_override = Some(n);
            }
            other => {
                return Err(format!("unknown argument '{other}' (try --help)"));
            }
        }
    }
    Ok(Some(cfg))
}

/// Returns `true` if at least one GPU benchmark matches `cfg`'s active `--filter`.
fn needs_gpu(cfg: &BenchConfig) -> bool {
    const GPU_BENCHMARKS: [(&str, &str); 9] = [
        ("textures", "gpu_multi_mip_upload_minlod"),
        ("present", "gpu_mailbox_compose_3slot"),
        ("pipelines", "gpu_cold_monolithic"),
        ("pipelines", "gpu_gpl_4part_fast_link"),
        ("pipelines", "gpu_warm_disk_cache"),
        ("replay", "gpu_encode_1k_draws_barriers"),
        ("replay", "gpu_indirect_clamp_and_predication"),
        ("bridge", "gpu_e2e_d3d12x_frame_loop"),
        ("bridge", "gpu_e2e_rdna2_compute_dispatch"),
    ];
    GPU_BENCHMARKS
        .iter()
        .any(|&(suite, name)| cfg.matches(suite, name))
}

fn run_all(cfg: &BenchConfig) -> Result<BenchReport, String> {
    let gpu = if cfg.no_gpu || !needs_gpu(cfg) {
        None
    } else {
        match GpuContext::try_new() {
            Ok(ctx) => Some(ctx),
            Err(err) => {
                eprintln!("note: GPU benchmarks skipped ({err})");
                None
            }
        }
    };

    let mut report = BenchReport::new(cfg, gpu.as_ref());

    bench_cmd_ir::run(cfg, &mut report.results);
    bench_memory_pal::run(cfg, &mut report.results);
    bench_shader::run(cfg, &mut report.results);
    bench_textures_present::run(cfg, gpu.as_ref(), &mut report.results);
    bench_sched_pipelines::run(cfg, gpu.as_ref(), &mut report.results);
    bench_replay_d3d12x::run(cfg, gpu.as_ref(), &mut report.results);
    bench_diag_linux::run(cfg, &mut report.results);

    // Shut down and verify the shared `GpuContext` BEFORE `bench_bridge::run` boots its own
    // `VulkanRuntimeHost`, ensuring at most one live `VulkanDevice` on the GPU at a time and
    // guaranteeing `ctx` VVL verification runs even if the bridge suite fails.
    let gpu_available = gpu.is_some();
    if let Some(ctx) = gpu {
        match ctx.shutdown_and_verify_vvl() {
            Ok(errs) => report.vvl_error_count = errs,
            Err(err) => {
                report.vvl_error_count = 1;
                return Err(err);
            }
        }
    }

    let bridge_vvl_errs = bench_bridge::run(cfg, gpu_available, &mut report.results)?;
    report.vvl_error_count = report.vvl_error_count.saturating_add(bridge_vvl_errs);

    Ok(report)
}

fn main() -> ExitCode {
    let cfg = match parse_args(env::args().skip(1)) {
        Ok(Some(c)) => c,
        Ok(None) => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let report = match run_all(&cfg) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("vk-bench failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let json_to_stdout = cfg.json_out.as_deref() == Some("-");
    if cfg.markdown || !json_to_stdout {
        print!("{}", report.to_markdown());
    }

    if let Some(ref dest) = cfg.json_out {
        let json = match report.to_json() {
            Ok(s) => s,
            Err(err) => {
                eprintln!("failed to serialize JSON report: {err}");
                return ExitCode::FAILURE;
            }
        };
        if dest == "-" {
            println!("{json}");
        } else if let Err(err) = fs::write(dest, json) {
            eprintln!("failed to write JSON report to '{dest}': {err}");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use stats::{AllocTracker, SampleStats, TargetStatus};
    use std::hint::black_box;

    #[test]
    fn cli_parser_handles_all_flags() {
        let cfg = parse_args(
            [
                "--filter",
                "shader",
                "--json",
                "-",
                "--markdown",
                "--quick",
                "--no-gpu",
                "--iters",
                "7",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("parse args")
        .expect("config");
        assert_eq!(cfg.filter.as_deref(), Some("shader"));
        assert_eq!(cfg.json_out.as_deref(), Some("-"));
        assert!(cfg.markdown);
        assert!(cfg.quick);
        assert!(cfg.no_gpu);
        assert_eq!(cfg.iters_override, Some(7));
        assert!(cfg.matches("shader", "compile_cs_lds_bda"));
        assert!(!cfg.matches("memory", "snapshot_clean"));
    }

    #[test]
    fn cli_parser_rejects_invalid_inputs() {
        assert!(parse_args(["--iters".into(), "0".into()]).is_err());
        assert!(parse_args(["--unknown".into()]).is_err());
        assert!(parse_args(["--help".into()]).unwrap().is_none());
    }

    #[test]
    fn needs_gpu_skips_vulkan_init_for_cpu_only_filters() {
        assert!(needs_gpu(&BenchConfig::default()));
        // Note: `"d3d12x/"` scopes to the CPU-only `d3d12x` suite, whereas bare `"d3d12x"` also
        // matches GPU benchmark `bridge/gpu_e2e_d3d12x_frame_loop`.
        for cpu_filter in [
            "cmd-ir",
            "memory",
            "os-pal",
            "shader",
            "scheduler",
            "d3d12x/",
            "diag",
            "linux-native",
        ] {
            let cfg = BenchConfig {
                filter: Some(cpu_filter.to_owned()),
                ..BenchConfig::default()
            };
            assert!(
                !needs_gpu(&cfg),
                "CPU-only filter `{cpu_filter}` must not initialize Vulkan GPU"
            );
        }
        for gpu_filter in [
            "replay",
            "gpu_",
            "pipelines",
            "textures",
            "present",
            "bridge",
            "d3d12x",
        ] {
            let cfg = BenchConfig {
                filter: Some(gpu_filter.to_owned()),
                ..BenchConfig::default()
            };
            assert!(
                needs_gpu(&cfg),
                "GPU filter `{gpu_filter}` must request Vulkan GPU context"
            );
        }
    }

    #[test]
    fn sample_stats_percentiles_and_scaling() {
        let s = SampleStats::from_samples(vec![100.0, 200.0, 300.0, 400.0, 500.0], 10.0);
        assert_eq!(s.iterations, 5);
        assert!((s.min_ns - 10.0).abs() < 1e-9);
        assert!((s.p50_ns - 30.0).abs() < 1e-9);
        assert!((s.max_ns - 50.0).abs() < 1e-9);
        assert!((s.mean_ns - 30.0).abs() < 1e-9);

        // Single-iteration edge case (`iters == 1`) must compute all percentiles without OOB.
        let single = SampleStats::from_samples(vec![420.0], 2.0);
        assert_eq!(single.iterations, 1);
        assert!((single.min_ns - 210.0).abs() < 1e-9);
        assert!((single.p50_ns - 210.0).abs() < 1e-9);
        assert!((single.p95_ns - 210.0).abs() < 1e-9);
        assert!((single.p99_ns - 210.0).abs() < 1e-9);
        assert!((single.max_ns - 210.0).abs() < 1e-9);
        assert!((single.mean_ns - 210.0).abs() < 1e-9);
    }

    #[test]
    fn counting_allocator_observes_heap_allocations_and_isolates_threads() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let tracker = AllocTracker::start();
        let b = black_box(Box::new([42u64; 16]));
        let counts = tracker.counts();
        drop(b);
        drop(tracker);
        assert!(counts.allocs >= 1);
        assert!(counts.bytes >= 128);

        // Multi-thread isolation: 4 worker threads allocate concurrently under their own trackers
        // while a zero-alloc observer thread verifies it records strictly 0 allocations.
        let barrier = Arc::new(Barrier::new(5));
        let mut workers = Vec::new();
        for _ in 0..4 {
            let bar = Arc::clone(&barrier);
            workers.push(thread::spawn(move || {
                bar.wait();
                let t = AllocTracker::start();
                let mut sum = 0usize;
                for _ in 0..64 {
                    let v = black_box(vec![7u8; 256]);
                    sum += v.len();
                }
                let c = t.counts();
                assert!(c.allocs >= 64, "worker must observe its own allocations");
                assert!(c.bytes >= 64 * 256);
                sum
            }));
        }

        barrier.wait();
        let observer = AllocTracker::start();
        let mut spin = 0u64;
        for i in 0..50_000u64 {
            spin = spin.wrapping_add(black_box(i));
        }
        let observed = observer.counts();
        drop(observer);
        black_box(spin);

        for w in workers {
            assert_eq!(w.join().expect("join alloc worker"), 64 * 256);
        }
        assert!(
            observed.is_zero(),
            "zero-alloc thread must stay completely isolated from concurrent allocators: {observed:?}"
        );
    }

    #[test]
    fn quick_cpu_all_suites_and_json_markdown_export() {
        let cfg = BenchConfig {
            quick: true,
            no_gpu: true,
            iters_override: Some(2),
            ..BenchConfig::default()
        };
        let report = run_all(&cfg).expect("run quick CPU suites");
        assert!(!report.results.is_empty());

        // Verify steady-state zero-alloc check passed.
        let zero_alloc = report
            .results
            .iter()
            .find(|r| r.name == "zero_alloc_10_cycles")
            .expect("zero_alloc_10_cycles row");
        assert_eq!(zero_alloc.status, TargetStatus::Pass);

        // Verify Wave 3 suites are emitted cleanly under `no_gpu: true`.
        let api_ring = report
            .results
            .iter()
            .find(|r| r.suite == "diag" && r.name == "api_ring_push")
            .expect("diag/api_ring_push row");
        assert!(
            api_ring.notes.contains("steady_allocs=0 (0B)"),
            "api_ring_push must verify 0 steady-state allocs, got: {}",
            api_ring.notes
        );
        let linux_native_count = report
            .results
            .iter()
            .filter(|r| r.suite == "linux-native")
            .count();
        assert_eq!(
            linux_native_count, 3,
            "expected all 3 linux-native rows in quick CPU report"
        );
        let bridge_rows: Vec<_> = report
            .results
            .iter()
            .filter(|r| r.suite == "bridge")
            .collect();
        assert_eq!(bridge_rows.len(), 2, "expected both bridge rows");
        assert!(
            bridge_rows.iter().all(|r| r.iterations == 0),
            "bridge GPU rows must be skipped (iterations == 0) under no_gpu: true"
        );

        // Verify Markdown and JSON outputs are well-formed.
        let md = report.to_markdown();
        assert!(md.contains("| Suite | Benchmark |"));
        let json = report.to_json().expect("serialize json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert!(parsed["results"].is_array());
    }
}
