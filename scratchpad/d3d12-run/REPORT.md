# D3D12 engineering run, 29 November 2026

Heads rendered in the prologue. The outdoor defect remains unverified. Series X measured 17.24 → 16.68 rendered fps on the same unmodified renderer. No renderer fix is ready to push.

## Storage recovery

Between 04:02 and 11:37 EST the unattended run was interrupted. The user reported an exhausted disk. At one inspection C: had about 0.18 GiB available. The system uses a dynamically growing page file on C: and had only about 1.18 GB of commit headroom. The title reported allocation failures before exiting with 0x80000003. Confidence is high that the machine was under storage and memory pressure. The breakpoint alone does not establish the cause of the exit.

At recovery C: had 0.68 GiB free. Cleaning six inactive CMake build trees and 422 stale linker PDB/ILK products brought it to 22.90 GiB, a recovery of about 22.22 GiB. The six trees were the runtime build directories in leonida-comb, leonida-up, leonida-run2, leonida-main (build-boot) and two old temporary checkouts, wtc and mainsrc. Git tracking, CMake source, paths, timestamps and running processes were checked first. Game files, original saves, caches and the two protected checkouts were preserved.

At 11:57 EST, a seventh native clean removed another roughly 0.3 GiB from the inactive leonida-nullfix/runtime/build-boot tree. C: then had 23.17 GiB free, a net gain of about 22.5 GiB from the recovery start.

The local unattended launcher checks the actual volume behind the output, temp, cache and Cargo paths, plus the system drive. It requires 8 GiB on each work volume and budgets another 12 GiB at the full-replay destination. Series X briefly took C: from about 22.86 to 7.35 GiB free. After exit, free space returned to 22.87 GiB. Windows reported an allocated pagefile of 30,976 MiB during that sample and 28,905 MiB after exit. Those readings do not explain the entire storage swing.

The system startup threshold is the larger of 20 GiB and 8 GiB plus the gap between the current Windows commit limit and the 62 GiB target for this host. The 20 GiB minimum covers the observed 15.5 GiB drop with roughly 4 GiB to spare. The target is configurable for other workloads. The final monitor checks disk space about every half second and terminates its own Windows job when a sample falls below 4 GiB. The two recovery game runs used the earlier five-second check. Unknown or uninspectable destinations fail closed. Game and cache output use D: and the Rust suite used E:. The public game launcher has a separate entry point. These are sampled thresholds. Other applications and arbitrary external compiler wrappers can write independently.

On Windows, the ten original guard tests passed, including a real directory junction, a mismatched PID creation time and a killed parent/child alongside an independent sentinel. A live replay preflight on D: refused to start with 18.25 GiB available against a 20 GiB requirement. Raising the runtime reserve for a disposable worker stopped its parent and child on the next check. Neither test required filling a real disk. Launch attempts and raw diagnostics are private under C:/Users/Dean/leonida-runs/d3d12.

## Measurement

Windows 11 build 26200, Radeon RX 6800, driver 32.0.21030.2001, 12 logical CPUs, 31.2 GiB RAM. Base 54b2a81e9, diagnostic release build with mimalloc and without DLSS. Each attempt used a copy of the same ordinary save and a warmed shader and pipeline cache. That save opens in the prologue dorm. The user's approximate 10 fps came from a different, unspecified outdoor spot.

The camera stayed behind the stationary player at the sunlit dorm window. Count consecutive rendered presents between 230 and 292 seconds after first present. Divide the number of intervals by elapsed time. The individual timestamps at d3d12/crates/leonida-gpu/src/host.rs:11492 cover the whole window. The intermittent one-second averages in the runtime status output do not. All timing runs used the stock scripts/play-d3d12.ps1 entry point with the following equivalent arguments, with the actual expanded invocation in each private recipe.json.

~~~powershell
-Game C:\Users\Dean\gta6xbox\src -Data <attempt>\profile -NoFrameGen -Log -More @{
    LEONIDA_CAPTURE = '<attempt>\capture'
    LEONIDA_KEYS_FILE = '<attempt>\input.txt'
    LEONIDA_LOG = 'info,leonida_gpu::frame=debug'
}
~~~

Series X is the default and used the stock dynamic-resolution settings. Series S added only -SeriesS. Independent visual comparison found the same character, camera, bunk and sunlit wire-glass window in both. The private capture readbacks differed in dimensions. They are not a measurement of display resolution. Frame generation and Smooth Motion were off. The local build and RX 6800 do not support this launcher's NVIDIA frame-generation path, so there is no second generated-frame rate for this stack.

| Profile and attempt | Intervals | Elapsed | Rendered fps | Median frame | 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| Series X initial | 1,068 | 61.949 s | 17.240 | 54.34 ms | 78.50 ms |
| Series S | 1,052 | 61.854 s | 17.008 | 55.22 ms | 75.93 ms |
| Series X final | 1,033 | 61.941 s | 16.677 | 56.45 ms | 79.76 ms |

The final Series X capture matches the initial camera, character pose and window. The final window had no compiler overlap, median 3D utilization of 67.87% and CPU use of 7.02 cores. Account selection was about eight seconds later than the initial run, before the stationary camera. The 0.56 fps decrease is the observed difference between two runs of unchanged renderer code. There is no measured speedup.

The Rust test processes were suspended from 11:48:37 EST until the end of the Series S measurement. Their idle Cargo PID is visible in the process inventory. A Series X dry run without -NoFrameGen also selected no Smooth Motion and no frame-generation multiplier.

The separate Series X common-room sample averaged 15.05 fps over 61.928 s. The mission changed scenes near its end, so it cannot serve as a stationary comparison.

## Faces and frame time

Full face surfaces were visible on the player, guard and multiple other characters, both in gameplay and in a cinematic. The head silhouette alone in the rear-view benchmark is inconclusive. Independent inspection confirmed eyes, nose, cheeks and jaw on the separate face-visible images. Confidence is high for the sampled prologue characters. The available save and remaining time did not reproduce the outdoor missing-head draw. No change was made to skinning, morph dispatch, texture formats, culling or shader translation. Each remains an unconfirmed hypothesis for the outdoor symptom. Next, capture one affected outdoor character beside a working draw. Establish whether the head produces primitives before investigating shading or texture uploads.

Across the dorm and crowd samples, median 3D utilization was about 64% and 68% and the process used about 7.1 and 7.7 CPU cores. The queue was empty roughly 17 ms/frame in both samples, around 14 ms while the submitter was working. Submission preparation took about 35 and 41 ms, of which copies accounted for 14 and 16 ms. Copy-back took about 15 and 18 ms and overlapped preparation. These overlapping counters must not be added. Confidence is moderate that host preparation starves the queue for part of the frame. Confidence is low that any one copy path is the limiting operation. Next, measure whether the longest copy batches precede queue starvation, then A/B a change on Series X at this same camera. No change demonstrated a rendering performance gain.

## Prior art and claims

The current coordination thread is [ProjectLeonida/mandy #2570](https://github.com/ProjectLeonida/mandy/issues/2570). The search found related frame-time work and no matching confirmed outdoor head fix. Issue #2578 used a different GPU and 540p. Issues #2585 and #1702 concern the Vulkan stack. No claims or comments were posted.

- The clean, local mavis140/VIctory-Belobug-AMD mirror at 4eb6cfd reports 44.9 ms on a Series S city street with an RX 7900 XTX and about 45.6 ms for ports 1/2/5/6. Related renderer improvements already exist here. A separate PortWatch observation identifies an RX 9070 XT, without enough settings to equate the two results. [Belobug source](https://github.com/mavis140/VIctory-Belobug-AMD) · [PortWatch data](https://github.com/4lwayz/portwatch-vi/blob/main/data/tracker.json)
- MTrv0's a8588dd treats facial integer views and d541332 addresses noisy faces in a partial texture bake. Neither establishes missing geometry here. DevMau5x reports roughly 21–26 native fps on Series S with a 6950 XT. Itsbatt overlaps existing renderer ports. [MTrv0](https://github.com/MTrv0/VIctory-AMD-UM) · [DevMau5x](https://github.com/DevMau5x/VIctory-RDNA2-6950XT) · [Itsbatt](https://github.com/Itsbatt/victory-unified)
- Eikkapine reduced waits for private buffers. Paradoxo321's v2.7.1 notes concern tiled resources and copy-back. Thevynex investigated allocator trims and eviction. GamePanderDC coalesced mapped waits in ae34ff2. No controlled local result establishes a gain from those changes. [Eikkapine](https://github.com/eikkapine/victory-amd) · [Paradoxo321](https://github.com/Paradoxo321/rodrion-vi) · [Thevynex](https://github.com/Thevynex/VIctory-AMD-Optimized) · [GamePanderDC](https://github.com/GamePanderDC/VIctory-Belobug-AMD)
- Dxhiio's 5d6bd84 upload-order change is already represented locally. Singlag's 02c889ff fixed tree flicker. NootNoot's DLSS numbers were on an RTX 5070. Related upstream reports #923 and #1031 discuss skin and resident mip ranges. No fork code, codec tables or binaries were copied or executed. [Dxhiio](https://github.com/Dxhiio/VIctory-Belobug-AMD) · [Singlag](https://github.com/singlag/VIctory-Belobug-AMD) · [NootNoot](https://github.com/NootNoot1234/VIctory-AMD-PL)

## Review and tests

Sol agents covered the claims and fork searches, implemented the disk guard and independently reviewed it. Terra judged the face captures and compared the Series X and S dorm views. One Astra max agent interpreted overlapping CPU/GPU counters. A second performed final code review against the live launcher, including destinations, startup races, pagefile budgeting and process-tree ownership. No renderer or translator code changed.

The Rust workspace built all tests with cargo test --locked --workspace --no-run. The descriptor copy test views_are_made_beside_the_heap_and_copied_in failed on the unchanged GPU code and failed again in isolation. The asserted opaque descriptor bytes differ on this host. This is a reproducible test failure on this driver. The test reads 32 bytes through a CPU descriptor handle at descriptor/host.rs:6554–6558. D3D12 gives the layout no stability guarantee. A hand-written GPU readback that exercises the copied view would test its observable effect. There is no evidence linking this assertion to missing faces. [Microsoft D3D12 descriptor guidance](https://learn.microsoft.com/en-us/windows/win32/direct3d12/creating-descriptor-heaps)

The complete no-fail-fast workspace run finished with 1,403 passed, 3 failed and 57 ignored. This excludes the separate one-test descriptor rerun. The other two failures were the shader emitter's legacy multiply-add comparison at valu_tests.rs:2126 and the repository file-size policy test at xtask/src/policy.rs:231. The latter rejects the 676,599-byte lower.rs against a 655,360-byte limit. Its committed base blob and working copy are both 676,599 bytes. All three failing tests exercise files unchanged from the base commit.

## Launch and verification

The guarded entry point is scratchpad/d3d12-run/start.ps1 on the local d3d12-run branch. An identical copy is installed at C:/Users/Dean/leonida-runs/d3d12/setup/start.ps1. Give each game attempt a new name. Add -PreflightOnly to inspect the required space without starting the game. Guarded attempts can use the logged profile, capture, record, cache and data destinations. Unrecognized output overrides are refused. The worker also checks saved menu settings, serializes game starts, pins the Cargo output paths and opens its gate only after the monitor owns the process tree and has checked capacity.

A complete synthetic worker launch with spaces in its script, source, temp and run paths exited normally. It verified the synthetic input path and the cache junction, and verified an inherited memory-dump destination was discarded. The two real game runs and the Rust suite ended. The last Series X game was stopped immediately after the fixed-camera sample, before noon.

Final guard commits are 03758cde0, cb2e2acc6, 006fe92da, 1605aadeb and b3f87c30e. All 23 focused Windows tests passed on the integrated branch. All seven installed launcher files matched their committed counterparts. The installed final version admitted a normal preflight with 23.16 GiB free on C: against 20.00 GiB required. It refused a full replay with 18.21 GiB free on D: against 20.00 GiB required, leaving no worker PID. The end-to-end dummy worker also passed on the final installed version. The game-data checker and Git whitespace check passed. No repository content was published.
