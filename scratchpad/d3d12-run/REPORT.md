# D3D12 engineering run, 29 November 2026

The player's boat and camp session on the RX 6800 averaged 15.62 rendered fps including menus and loading. In the final five minutes it averaged 12.08 fps with six pauses over a second. Offline warming completed for all 235 newly eligible pipelines. The candidate now includes an optional compact frame log. A GPU test also reproduced incorrect zero reads on this card. The effect of those reads on the flashing leaves is still open. The last same-camera Series X bridge comparison remains 17.52 to 17.85 fps with submission buffer reuse. Faces were visible on the characters inspected during the rooftop police escape.

## Outdoor gameplay and Series X performance

The original prison autosave progressed through the cashier encounter and the two-star rooftop pursuit into Chapter I. Private frame 10650 shows a complete face on the officer beside the player during the playable pursuit. The protagonist's face is visible in profile in frame 10578. The two officers in the earlier doorway cutscene also had visible faces. Independent inspection confirmed these observations. Other characters, distances and locations could still reproduce the reported symptom. With no failing draw to diagnose, skinning and material behavior remain unmodified.

On the Chapter I Gone Fishing mission, the boat remained at its starting position, throttle released, facing the bridge. Waves, clouds and boat heading continued to move. The same two geometry landmarks stayed aligned in the before and after captures. The stock Series X dynamic-resolution profile, warmed cache, RX 6800 driver 32.0.21030.2001, and disabled frame generation and Smooth Motion applied to both modes. The game runtime alternated the existing LEONIDA_BATCH_KEPT path every 65 seconds without restarting. The guarded launch recipe used -Game <local package> -Data <attempt>/profile -Log -NoFrameGen, with LEONIDA_AB=65,LEONIDA_BATCH_KEPT, classic keyboard input, frame debug logging, and capture and input paths within the attempt. The normal-launch default change has four independent launcher tests covering saved settings and explicit overrides.

| Series X mode | Rendered intervals | Elapsed | Rendered FPS | Median frame | 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 4,339 | 247.654 s | 17.520 | 53.28 ms | 71.44 ms |
| Submission buffer reuse | 4,423 | 247.819 s | 17.848 | 52.29 ms | 71.51 ms |

Four matched pairs improved by 0.384, 0.268, 0.526 and 0.132 fps. Each pair comprised two 62-second windows after transition and screenshot overhead. Phases 20 and 21 were excluded because a log analysis ran during phase 20. The retained phases had no compiler overlap. Average draws differed by less than 0.5% within each pair. The small mean improvement repeated at this spot. The slow-frame tail remained effectively unchanged. Confidence is high in the recorded timings and limited for extrapolation to a different scene or machine.

Commit d2192cdc2 changes the effective Series X launcher default and preserves the existing setting precedence, including an explicit zero. The submission algorithm already existed in host.rs and credits trustno1-coder/VIctory-NVIDIA commit 19720fe. No new shader behavior or lower resolution was introduced. The initial and final frames and timing evidence stay in the private world-ab-02 run directory. The later player-driven session used a separate experimental build.

## Manual boat and camp session

On 29 November, the player drove the boat and visited camp with the camera moving. They reported stuttering and intermittent tree and leaf visibility. The indexed renderer was selected on the RX 6800 with frame generation disabled. The application logged a window close and completed its pipeline-library save. The stored screenshots show a boat cinematic and later open water. Their spacing does not resolve a foliage transition. No frame from this session has been identified as a matched repeat of the earlier stationary bridge camera.

| Interval | Rendered FPS | Median frame | 95th percentile | Longest frame |
| --- | ---: | ---: | ---: | ---: |
| From first present to close, including menus and loading, 911.4 s | 15.62 | 55.4 ms | 105.8 ms | 10.57 s |
| Last five minutes before close, 3,622 complete intervals | 12.08 | 68.5 ms | 139.6 ms | 3.72 s |

Intervals use the timestamps of consecutive present events. The table uses linear-interpolated percentiles. In the final five minutes, 59 intervals over 250 ms accounted for 34.0 seconds. A host pipeline finished loading or compiling during 41 of those intervals, 16 of 17 over half a second, and all six over one second. Of the complete reporting windows in this span, the six with a pause over a second had a median 57.4 ms per frame of pipeline waits summed across recording threads. The other 50 had a median 4.1 ms per frame. Only 77 of the 3,563 intervals at or below 250 ms included a host pipeline completion. Five of the six pauses over a second also contained a shader translation event. The completion message alone does not identify a cache load versus a driver compile. The measurements implicate first-use waits as a contributor to the longest hitches. They do not attribute every stalled millisecond to a pipeline.

There was also a regular hitch in the diagnostic run. The presenter emits synchronized reports shortly after a present. The ordinary report batches spanned a median 36.6 ms and the extended batches a median 122.5 ms. Present intervals at the extended batches had a median 183.0 ms. None of the six intervals over one second contained an extended batch. The submitting thread, GPU and logging threads can overlap. The observed report spans include collection, formatting, output and scheduling.

After the session, the offline warm command used the same translation and driver fingerprint and the same shared pipeline cache. It built all 235 newly eligible used pipelines. A second pass reported zero remaining. This prepares the previously seen work for a return visit. Future areas may require more pipelines.

### Frame logging and the next comparison

The normal launcher warmed 295 eligible entries before this drive using the same fingerprint. Running its warm operation offline moved the work for this session ahead of the next launch. The runtime can still spend time loading a warmed pipeline, building a variant, or encountering a different one. The offline warm operation populates the driver cache and updates its completion list. The application saved its separate host library on exit, reporting 3,573 loads and 237 creations across the session.

Commit a0b12648b adds a fixed opt-in compact frame log. It keeps each present timestamp, the FPS display, per-second FPS and draw counts, and renderer warnings and errors. It stops collecting the keyed breakdowns that feed the detailed report. The ordinary launcher retains the full diagnostics. The compact output reader in a43909f9b retains dropped and indirect counts. Neither change adjusts graphics settings or the time allowed to wait for a draw's pipeline.

Two guarded Series X configurations under the private manual-boat-camp-next directory share a copy of the final save seed, the warmed cache, the indexed renderer and disabled frame generation. They differ only in LEONIDA_COMPACT_FRAME_LOG. For a timing comparison, stop the boat at the same bridge landmarks in both runs, allow the camera to settle and measure at least 62 seconds without diagnostic captures. Repeat the pair in reverse order to reduce cache-order effects. Compare rendered FPS, p95, p99 and frames over 250 ms. For the separate visual investigation, the existing capture/dump request can record four consecutive frames while the player drives past the affected trees or pans at camp. Exclude those frames from timing.

Eight paired synthetic runs in alternating order exercised the production meter and redirected logger with 240 presents per process. All 16 processes retained the 240 timestamps and both warning and error probes. The median of the ordinary report medians fell from 30 to 7 microseconds. The extended report medians fell from 244.5 to 14 microseconds. Output fell from 117,975 to 20,418 bytes across the 240 presents, including their timestamps. The generated workload has no title or graphics device. The actual drive's larger synchronous report durations include live counters, contention and output scheduling. Gameplay measurements of the compact mode are pending.

The complete offline Rust workspace matched the previous candidate at 1,409 passed, 61 ignored and three failures. The same three tests failed on the baseline: the opaque descriptor byte comparison, the legacy multiply-add equivalence assertion and the source-size limit for lower.rs. The separately enabled compact logger regression passed. During the warm, readback, build and test stages, the lowest recorded free space was 21.26 GiB on C:, 15.02 GiB on D: and 15.46 GiB on E:. All owned workers finished.

The selected executable was built from a43909f9b with diagnostics and mimalloc. Its SHA-256 is 409ff5df28118a0122ca04f848f7301b574c300fbf03594a0f97c20f43e0f60c. The guarded launcher passed 33 tests, the stock launcher passed four dry runs, and both short-log reader regressions passed. The final save seed matched all 12 source files by digest. Both configurations passed the disk preflight and created no title process.

Sol implemented and independently reviewed the fixed logging option. Astra reviewed the reporting paths, counter lifetimes and memory-admission behavior. A final Astra review independently reproduced the frame and report timing calculations and checked what offline cache warming guarantees. Terra examined all 14 saved screenshots for foliage evidence. A separate Sol contributor wrote the generated raw-view fixture.

### Memory pressure during the drive

The renderer took 253 residency samples in the approximately five-minute interval between 19:40:46.944 and 19:45:47.375 UTC. All 253 indicated pressure, with 224 below 1.5 GiB of available system commit. In the 57 detailed reports, the median free physical memory was 649 MB and the median available commit was 1,265 MB. The residency admission counters recorded 5,302 staging growth checks refused for insufficient reserve and 18 speculative texture-pass refusals, with zero allocation failures. The submission reports had a median 44.9 ms preparing work, including 18.4 ms on copies. These statistics describe overlapping activity. The log has no per-frame hard-page-fault counter, so it cannot attribute an individual pause or disappearing leaf to memory pressure.

A staging request can check the same reserve twice. The pool already trims completely empty staging blocks under critical pressure. The texture heaps stayed at 3,392 MiB across the 57 reports. During that span existing eviction released 4,124 MiB of logical textures and recreated 1,724 MiB. The existing LEONIDA_COMMIT_FLOOR option would release eligible title-filled textures sooner, provided they have no list or descriptor references. Earlier measurements in d3d12/docs/findings.md recorded more reuploads and worse p90 frame times with the floor forced on. The prepared run keeps the default. A separate trial could measure successful staging reuse, texture recreations, actual available commit and p99 on the same route.

### Foliage buffer views

In the last five minutes, the renderer reported a median 1,045.6 raw buffer views per frame whose start offsets missed the required 16-byte alignment. The median null count was also 1,045.6. The earlier bridge archive from before the incremental heap index also recorded nulls in this path. These are all-buffer counters. They do not identify a particular tree, draw or dispatch. The log also confirms that the console's sample mask and its masked pixel shader were in use.

Singlag's 02c889ff identifies a foliage-culling issue in the related port. It extends a driver-specific descriptor adjustment to non-visible per-list slots. On this RX 6800, both the buffer SRV and UAV failed the existing checks for the required descriptor representation. A real offscreen compute test exercised the renderer's cold and cached per-list SRVs at byte offsets 4, 8 and 12. All three returned zero where the generated buffers contained nonzero values. An aligned public D3D12 descriptor plus an explicit byte offset in the test shader transferred the expected values at each offset and preserved adjacent sentinels. The private diagnostic branch is codex/d3d12-foliage-views at b22e57ea4. No game content was used by the fixture. [Related foliage investigation](https://github.com/singlag/VIctory-Belobug-AMD/commit/02c889ff)

This reproduces a renderer defect that could produce the symptom. It does not establish which resource the vegetation read in the player's session. An implementation needs to preserve the same underlying buffer for overlapping writes and reads, propagate the offset to all affected shader accesses, and maintain bounds. Assigning a separate buffer to each view risks stale data when a GPU producer writes a differently sized view in the same command list. A short adjacent-frame capture at the next visible transition would help connect the on-screen symptom to the failing draw.

## Larger Series X renderer experiment

The outdoor trace identifies a CPU-side wait worth targeting. Across 695 saved bridge reports, preparing the advance heap list took a median 14.7 ms and the submitter waited 11.6 ms for it. Resolving slots took 5.0 ms and aggregating spans and building the output list took 7.5 ms. The GPU queue was empty for about 13 ms per frame, including about 11 ms while the submitter was working. These stages overlap. At the measured 17.848 fps, the mean frame interval was 56.03 ms. The 30 fps target requires 33.33 ms.

### Incremental buffer ranges

The opt-in index updates the owning buffer's range when a descriptor slot changes. Losing a unique endpoint triggers a scan of that buffer's remaining slots. Each live buffer still produces one bounded refresh in the original submission. The old implementation rebuilt the span list from partitions each pass. The new implementation retains one strong reference per live owner and drops unseen entries after revisiting a partition. LEONIDA_INDEX_HEAP_SPANS=1 selects the new path at startup. An explicit LEONIDA_SWEEP_SPANS=0 or an A/B run naming the old sweep switch retains its original behavior.

The archived heap contained over 236,000 buffer views spanning up to 4,697 copies. The generated high-capacity fixtures spread 236,000 slots over 975,000 possible positions. Slot placement and churn are modeling assumptions. Each isolated workload ran 16 warmed pairs per process in five fresh processes. Every pair checked the exact owners and bounding ranges. Dense, smaller heaps used more array storage with the index (4.81 vs 3.00 MiB) and high-capacity heaps used less (13.81 vs 24.00 MiB). These figures exclude hash allocations. Respective hash capacities were 7,168 vs 57,344 entries in the dense case and 7,168 vs 114,688 in the sparse case.

| Generated range collection | Original median | Indexed median | Median paired saving | Faster |
| --- | ---: | ---: | ---: | ---: |
| Sparse heap, stable endpoints | 2.304 ms | 1.101 ms | 1.126 ms | 80/80 |
| Dense, smaller heap | 0.812 ms | 0.387 ms | 0.408 ms | 80/80 |
| Sparse heap with frequent endpoint changes | 10.787 ms | 3.433 ms | 7.154 ms | 80/80 |

The broader fixture used 236,000 generated slots, 4,400 real renderer shadow buffers, one large and 29 smaller refresh submissions, and concurrent copy-back. Each process exercised ten measured synthetic frames after warm-up. The fixture resolves and verifies every emitted owner and extent outside the timer. It includes the range pass and the 30 submission refreshes. Synthetic setup, thread spawn and join, title code, GPU execution, presentation and other renderer stages are outside this timer.

On the research branch with the upstream landing gate present, the combined workload in canonical output order measured 34.60 to 25.69 ms with the guard and journal ports disabled. Eight of eight process pairs improved, by a median paired 10.59 ms. With both ports enabled on both sides the same comparison measured 31.79 to 23.11 ms, faster in eight of eight pairs. Differences of the displayed medians can differ from the median of the eight within-pair differences.

### Result on the selected candidate

The selected Series X build uses the original landing code and keeps both renderer ports at their defaults. A second benchmark used 32 fresh processes, eight each for original/indexed range collection and canonical/native output order. Native mode submits each backend's own output sequence. Canonical mode first arranges both outputs in the same copy order. The seed initially gives every indexed owner an anchor in that order and keeps the owners live, so the indexed native and canonical sequences can coincide in this fixture. Different in-game heap lifetimes may produce different sequences.

| Selected candidate, 10 warmed synthetic frames per process | Original median | Indexed median | Median paired saving | Faster |
| --- | ---: | ---: | ---: | ---: |
| Sweep and 30 refreshes, native order | 34.605 ms | 26.845 ms | 8.540 ms (26.7%) | 7/8 |
| Sweep alone, same native runs | 11.605 ms | 2.000 ms | 9.295 ms | 8/8 |
| Sweep and 30 refreshes, canonical order | 44.545 ms | 24.465 ms | 16.545 ms (36.9%) | 8/8 |

All eight native-order rounds reduced range collection time, but the subsequent large refresh cost a median paired 0.55 ms more and the 29 smaller refreshes cost 1.25 ms more. In the single losing round the combined measurement rose from 38.36 to 65.41 ms while range collection itself improved by 9.63 ms. The largest native-order saving was 25.50 ms. Excluding both extreme pairs still gives an 8.54 ms median saving across the other six. The PC was in active use and these runs varied considerably. The native-order combined row is the comparison most relevant to the candidate.

The fixture verifies copy identities and ranges before each large submission. A separate regression exercised two pending shadows with one shared merge-budget run. In both orders the next copy deferred, retained all its bytes and caught up after simulated completion. This test includes neighboring sentinels and uses no GPU fence. No game bytes entered either test.

The test binary used for this timing was built at 4a3ba93e4. The subsequent code commit ccac50c9f adds only a startup diagnostic for an explicit index request and a test of actual constructor selection. The candidate is local to codex/d3d12-series-x-lab. For a future bridge comparison, use that checkout's guarded start.ps1 and pass the same checkout as -Source. Use separate fixed settings LEONIDA_INDEX_HEAP_SPANS=0 and 1, the same save state and camera alignment, warmed caches, Series X, and -NoFrameGen. Verify the on-run log selects the indexed backend. Keep the earlier stream planner, null descriptor, and guard/journal settings identical across runs. Match 62-second windows and report the rendered rate and slow-frame tail. A new same-camera FPS measurement still requires a gameplay session.

### Verification and storage

The optimized diagnostic executable with mimalloc built at ccac50c9f. Its SHA-256 is 25808a24b867f7414614097e1f11c0098026b649432913ff918cd412ba3beeb2. Its guarded launcher passed 32 tests and the regular Series X launcher passed four dry-run tests. Five separate diagnostic test processes constructed the production heap state and confirmed the backend with the option unset, on, off, overridden by the legacy switch, and overridden by an A/B run naming the legacy switch. The range differential, both-order budget and streaming-planner checks passed. The full offline Rust workspace finished with 1,409 passed, 61 ignored and three baseline failures. These were the opaque descriptor copy assertion, the legacy multiply-add shader comparison and the lower.rs source-size limit. The baseline showed the same three failures before this work. On the research branch, the isolated port 6 shared-lock tests and the port 7 concurrency check also passed.

Different Sol agents implemented and reviewed the renderer index and the fixed launcher option. Astra reviewed owner lifetime, the shared merge budget and integration, then independently checked the native-order pairs against the raw results. Confidence is high for the tested range equivalence and lower CPU workload on this machine. The game's frame-time change remains unmeasured.

The storage monitor checked the build volumes twice per second with a 4 GiB stop threshold. Recorded free-space lows across these stages were 19.33 GiB on C:, 15.79 GiB on D: and 15.74 GiB on E:. Production build products went to D: and workspace test products to E:. Cleanup removed 39 old PDB and ILK files totaling 555.8 MiB from previously cleaned CMake builds and retired four temporary implementation checkouts after verifying the source commits were retained. The candidate, control timings and private run evidence are preserved.

Two private fixed-setting recipes, seriesx-bridge-index-0 and seriesx-bridge-index-1, passed preflight at 20.09 GiB free on C:. At completion the same preflights correctly stopped at 19.33 GiB against the 20 GiB game-start reserve. Both checks left the worker absent. The offline build and measurements were complete before this check. The live reserve remains in force for the next gameplay session.

### Landing and existing renderer switches

A separate experiment evaluated adrianmjim's upstream change to skip storing eight-byte landing masks when no reader can request them, plus its follow-up for alias accounting. The private verification branch contains the original changes with attribution. Our additional AVX2 implementation accelerates computation only when the masks are needed and the CPU supports it. The direct benchmark exercised 306 generated fenced-readback pieces across 15 landing operations. All modes produced identical full-buffer checksums for the simulated title and its shadow, including 1,134,816 bytes written. The fixture starts from already-fetched buffers. [Upstream PR 2569](https://github.com/ProjectLeonida/mandy/pull/2569)

| Generated work, eight process pairs | Before | After | Faster |
| --- | ---: | ---: | ---: |
| Direct landing, unused masks skipped | 2.093 ms | 1.668 ms | 8/8 |
| Direct landing, AVX2 with exact history enabled | 2.226 ms | 1.924 ms | 7/8 |
| Concurrent landing worker, unused masks skipped | 35.335 ms | 22.885 ms | 8/8 |
| Concurrent submitter refresh workload, same runs | 21.530 ms | 22.590 ms | 2/8 |

The landing worker overlaps the submitter. The selected build retains the original copy-back behavior because the faster worker did not consistently shorten submission time. The landing and AVX2 experiments remain available on codex/d3d12-series-x-verify at 77de8b711. The existing guard and journal switches together measured 19.80 to 17.62 ms in the earlier concurrent refresh-only workload and 22.67 to 21.25 ms in the no-holes variant. The journal also changes descriptor scheduling in the running renderer, which these generated timings do not exercise. Both ports remain at their existing settings.

## Offline renderer experiments

The opt-in streaming planner in 0980d5fe3 on codex/d3d12-stream-front processes refreshes and writes in list order and avoids storing and reading them a second time. Its optimized native build passed. All 31 guarded-launcher tests and both targeted planner tests passed. The workspace reported 1,404 passes, three pre-existing failures and 57 ignored. The failing descriptor, shader emitter and repository-size assertions are identified below.

A standalone optimized CPU harness exercised the production reducers on three generated workloads. It checked identical ordered spans and buffer ownership across 252 submissions and rechecked all nine checksums after timing. At 22,714 touches and 6,354 output spans, median planning time was 0.360 ms before and 0.306 ms after. The median paired saving was 0.053 ms over 31 pairs. This covers the serial list walk and span materialization. The fixture omits deferred-list locking, textures and the game allocator. It establishes a small CPU-stage saving. Live FPS remains unmeasured for this branch.

The write-index branch, codex/d3d12-journal-index at 00ef5a370, uses a bounded 64 KiB per-process index for recent writes. Individual synthetic lookups with dispersed writes measured 77.2 → 35.6 ns and with nearby writes 82.3 → 74.7 ns. The two differential tests, 57 write-watch tests and the partial-page refresh test passed. An independent review confirmed that an address collision forces a full lookup.

A broader experiment used the existing CPU-only frame_of_refreshes workload. It refreshes 4,400 synthetic views while another thread writes, with a large grouped submission and 29 smaller submissions. Five interleaved runs for each mode exercised the exact same workload and stock refresh semantics. Entries are medians of per-process mean refresh time per synthetic frame.

| Build and setting | Refresh workload |
| --- | ---: |
| Original build with three helper threads | 18.81 ms |
| Candidate, index off, three helper threads | 18.58 ms |
| Candidate, index on, three helper threads | 18.91 ms |
| Candidate, index off, six helper threads | 18.96 ms |
| Candidate, index on, six helper threads | 19.47 ms |

The isolated query win did not extend to grouped refreshes. The journal index and higher worker count remain experimental. The release build, samples and compiled test programs were generated and run without starting the title. These CPU times do not measure rendered FPS. The only game FPS change demonstrated here is submission buffer reuse at the bridge.

The descriptor mirror examined a median 468,561 slots and mirrored about 16,894 in 626 archived boat-scene samples. The descriptor worker spent 14.85 ms per sample and the submitter waited 4.10 ms for it. The work and the wait overlap. The worker spent 8.76 ms making descriptors. This identified a target for the next experiment, but the counters do not say how many slots need a physical null reset.

The opt-in change in cf50d77de and cce35ce72 retains one CPU-only null texture descriptor on the same D3D12 device. Where a slot needs this exact descriptor, a driver copy replaces the repeated staging creation and copy. Staging-disabled devices use the existing path. The optimized build's offscreen compute test sampled a live magenta texel and then a zero value after the reset. It checked resource ownership, stride cleanup and a neighboring staging slot. It passed both with staging enabled and with it disabled. The adapter LUID matched the RX 6800 in Windows. A second test at d1d10b7fd then used the public reset entry point and inspected its staging slot to distinguish the selected implementation. It passed in separate processes with fixed zero, fixed one, and both phases of A/B overriding each fixed setting.

| RX 6800 descriptor benchmark | Staged creation | Cached source | Median paired saving | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Normal resource retirement | 1.390 ms | 1.170 ms | 0.199 ms (14.9%) | 35 of 40 |
| Immediate retirement in the benchmark | 1.324 ms | 1.110 ms | 0.214 ms (16.3%) | 38 of 40 |

Each measurement records the CPU time to issue 6,656 real-to-null resets and retire their previous resource references on one thread using the RX 6800 driver. Five separate processes each ran eight alternating pairs after warm-up. Both mode orders favored the cached source. The second experiment tested whether growth of the retired-resource queue explained the difference. Neither benchmark measures contention between descriptor workers, the rest of the frame, or game FPS. LEONIDA_NULL_VIEW_SOURCE defaults to off and is independently measurable with the diagnostic A/B switch. The experimental guarded runner also accepts LEONIDA_AB=65,LEONIDA_STREAM_FRONT,LEONIDA_NULL_VIEW_SOURCE for a four-phase same-scene comparison. Its -Source must be the experimental worktree to select the corresponding binary. That game comparison is pending.

The fourth experiment grouped consecutive full descriptor pages into one memory read while preserving the original per-page comparisons. Across 697 samples covering the stationary boat interval, the median was 228.6 changed watch pages and 468,237 examined slots per frame. The typical page contained 2,048 32-byte slots. Roughly 23% of records changed when table updates, deferred records, empty slots and objects were counted. The timing fixture used 229 full 64 KiB pages with 23% changed, and assumed six contiguous pages then one gap because the logs do not identify the actual adjacency.

The first test-only prototype suggested a speedup on full pages (3.452 to 2.524 ms across 40 stock-reader pairs). Two of the five process medians nevertheless regressed. On the mixed, sparse workload all 40 pairs regressed (2.312 to 3.915 ms). A second implementation restricted grouping to ordinary jobs of full aligned pages, used an aligned allocation in the benchmark, and exercised the actual renderer helper with nine independent processes pinned to one logical CPU.

| Production helper with stock reader | Individual reads | Grouping selected | Faster pairs |
| --- | ---: | ---: | ---: |
| Full pages, 23% changed | 2.130 ms, 229 reads | 3.817 ms, 77 reads | 4 of 72 |
| Full pages, 4% changed | 2.034 ms, 229 reads | 1.997 ms, 77 reads | 38 of 72 |
| Mixed parts, 4% changed | 425 reads | 425 reads | 32 of 72 |

The production helper took longer on the representative shape in eight of nine processes. The mixed workload correctly kept the original individual reads. Three differential tests passed, including a partial grouped read with two readable neighbors. The timings cover a serial synthetic scan and comparison. Fewer calls did not justify including this implementation. Commit c244163f3 and its benchmark remain on codex/d3d12-pagegroups, outside both the normal launcher and the FPS candidate. The journal index and higher refresh worker count also remain outside the enabled configuration.

Astra reviewed range ordering, write-epoch monotonicity, concurrent updates and the timing scope. The final Astra review inspected the stable launcher, the combined candidate, and its test through the public descriptor entry point. It cleared the measured launcher rollout and the two opt-in experiments. Different Sol agents wrote and reviewed each candidate. The outdoor captures were assessed independently from their phase labels. All files with game media remain outside the worktrees.

### Final candidate and storage

The offline build is codex/d3d12-fps-offline at c4b13ddb6, compiled with the optimized diag profile, diagnostics and mimalloc, without DLSS. The binary is at C:/Users/Dean/leonida-d3d12-fps-offline/d3d12/target/diag/leonida.exe. Its SHA-256 is 44fb038c5939d7c429f19afc3dda21c97671959153898f67ba4b717c9ddab293. The normal Series X launcher change lives separately on d3d12-run at d2192cdc2. The default launcher applies the measured buffer reuse. Both experimental switches require an explicit setting.

The final unfiltered Rust workspace suite recorded 1,405 passed, three failed and 59 ignored. The same three failures were already present before this work. Counts exclude targeted and nested filtered invocations. Both focused planner tests, all 31 guarded launcher tests and all four normal-launcher dry-run tests passed. The targeted offscreen runs additionally exercised modes and ignored timing tests that the normal suite omits. All measurements after the user reclaimed the desktop used synthetic data and test processes. The game stayed closed.

The earlier disk cleanup recovered about 22.5 GiB on C:. Another 387 compiled products from two superseded experiment targets recovered 0.83 GiB on D:. The offline jobs checked their working volumes before startup and polled the 4 GiB stop threshold twice per second. Recorded minima in the sampled build and benchmark runs were 21.41 GiB on C:, 15.88 GiB on D: and 15.74 GiB on E:. At completion these volumes had 21.63, 16.70 and 15.82 GiB free, respectively. The active candidate, the original working build, source and reproducibility records were retained.

## Earlier dorm and storage work

At 11:59 EST, the unmodified renderer measured 17.24 → 16.68 fps in two separate Series X dorm runs. These figures predate the outdoor comparison.

### Storage recovery

Between 04:02 and 11:37 EST the unattended run was interrupted. The user reported an exhausted disk. At one inspection C: had about 0.18 GiB available. The system uses a dynamically growing page file on C: and had only about 1.18 GB of commit headroom. The title reported allocation failures before exiting with 0x80000003. Confidence is high that the machine was under storage and memory pressure. The breakpoint alone does not establish the cause of the exit.

At recovery C: had 0.68 GiB free. Cleaning six inactive CMake build trees and 422 stale linker PDB/ILK products brought it to 22.90 GiB, a recovery of about 22.22 GiB. The six trees were the runtime build directories in leonida-comb, leonida-up, leonida-run2, leonida-main (build-boot) and two old temporary checkouts, wtc and mainsrc. Git tracking, CMake source, paths, timestamps and running processes were checked first. Game files, original saves, caches and the two protected checkouts were preserved.

At 11:57 EST, a seventh native clean removed another roughly 0.3 GiB from the inactive leonida-nullfix/runtime/build-boot tree. C: then had 23.17 GiB free, a net gain of about 22.5 GiB from the recovery start.

The local unattended launcher checks the actual volume behind the output, temp, cache and Cargo paths, plus the system drive. It requires 8 GiB on each work volume and budgets another 12 GiB at the full-replay destination. Series X briefly took C: from about 22.86 to 7.35 GiB free. After exit, free space returned to 22.87 GiB. Windows reported an allocated pagefile of 30,976 MiB during that sample and 28,905 MiB after exit. Those readings do not explain the entire storage swing.

The system startup threshold is the larger of 20 GiB and 8 GiB plus the gap between the current Windows commit limit and the 62 GiB target for this host. The 20 GiB minimum covers the observed 15.5 GiB drop with roughly 4 GiB to spare. The target is configurable for other workloads. The final monitor checks disk space about every half second and terminates its own Windows job when a sample falls below 4 GiB. The two recovery game runs used the earlier five-second check. Unknown or uninspectable destinations fail closed. Game and cache output use D: and the Rust suite used E:. The public game launcher has a separate entry point. These are sampled thresholds. Other applications and arbitrary external compiler wrappers can write independently.

On Windows, the ten original guard tests passed, including a real directory junction, a mismatched PID creation time and a killed parent/child alongside an independent sentinel. A live replay preflight on D: refused to start with 18.25 GiB available against a 20 GiB requirement. Raising the runtime reserve for a disposable worker stopped its parent and child on the next check. Neither test required filling a real disk. Launch attempts and raw diagnostics are private under C:/Users/Dean/leonida-runs/d3d12.

### Measurement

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

### Faces and frame time

Full face surfaces were visible on the player, guard and multiple other characters, both in gameplay and in a cinematic. The head silhouette alone in the rear-view benchmark is inconclusive. Independent inspection confirmed eyes, nose, cheeks and jaw on the separate face-visible images. Confidence is high for the sampled prologue characters. The available save and remaining time did not reproduce the outdoor missing-head draw. No change was made to skinning, morph dispatch, texture formats, culling or shader translation. Each remains an unconfirmed hypothesis for the outdoor symptom. Next, capture one affected outdoor character beside a working draw. Establish whether the head produces primitives before investigating shading or texture uploads.

Across the dorm and crowd samples, median 3D utilization was about 64% and 68% and the process used about 7.1 and 7.7 CPU cores. The queue was empty roughly 17 ms/frame in both samples, around 14 ms while the submitter was working. Submission preparation took about 35 and 41 ms, of which copies accounted for 14 and 16 ms. Copy-back took about 15 and 18 ms and overlapped preparation. These overlapping counters must not be added. Confidence is moderate that host preparation starves the queue for part of the frame. Confidence is low that any one copy path is the limiting operation. Next, measure whether the longest copy batches precede queue starvation, then A/B a change on Series X at this same camera. No change demonstrated a rendering performance gain.

### Prior art and claims

The current coordination thread is [ProjectLeonida/mandy #2570](https://github.com/ProjectLeonida/mandy/issues/2570). The search found related frame-time work and no matching confirmed outdoor head fix. Issue #2578 used a different GPU and 540p. Issues #2585 and #1702 concern the Vulkan stack. No claims or comments were posted.

- The clean, local mavis140/VIctory-Belobug-AMD mirror at 4eb6cfd reports 44.9 ms on a Series S city street with an RX 7900 XTX and about 45.6 ms for ports 1/2/5/6. Related renderer improvements already exist here. A separate PortWatch observation identifies an RX 9070 XT, without enough settings to equate the two results. [Belobug source](https://github.com/mavis140/VIctory-Belobug-AMD) · [PortWatch data](https://github.com/4lwayz/portwatch-vi/blob/main/data/tracker.json)
- MTrv0's a8588dd treats facial integer views and d541332 addresses noisy faces in a partial texture bake. Neither establishes missing geometry here. DevMau5x reports roughly 21–26 native fps on Series S with a 6950 XT. Itsbatt overlaps existing renderer ports. [MTrv0](https://github.com/MTrv0/VIctory-AMD-UM) · [DevMau5x](https://github.com/DevMau5x/VIctory-RDNA2-6950XT) · [Itsbatt](https://github.com/Itsbatt/victory-unified)
- Eikkapine reduced waits for private buffers. Paradoxo321's v2.7.1 notes concern tiled resources and copy-back. Thevynex investigated allocator trims and eviction. GamePanderDC coalesced mapped waits in ae34ff2. No controlled local result establishes a gain from those changes. [Eikkapine](https://github.com/eikkapine/victory-amd) · [Paradoxo321](https://github.com/Paradoxo321/rodrion-vi) · [Thevynex](https://github.com/Thevynex/VIctory-AMD-Optimized) · [GamePanderDC](https://github.com/GamePanderDC/VIctory-Belobug-AMD)
- Dxhiio's 5d6bd84 upload-order change is already represented locally. Singlag's 02c889ff fixed tree flicker. NootNoot's DLSS numbers were on an RTX 5070. Related upstream reports #923 and #1031 discuss skin and resident mip ranges. No fork code, codec tables or binaries were copied or executed. [Dxhiio](https://github.com/Dxhiio/VIctory-Belobug-AMD) · [Singlag](https://github.com/singlag/VIctory-Belobug-AMD) · [NootNoot](https://github.com/NootNoot1234/VIctory-AMD-PL)

### Review and tests

Sol agents covered the claims and fork searches, implemented the disk guard and independently reviewed it. Terra judged the face captures and compared the Series X and S dorm views. One Astra max agent interpreted overlapping CPU/GPU counters. A second performed final code review against the live launcher, including destinations, startup races, pagefile budgeting and process-tree ownership. No renderer or translator code changed.

The Rust workspace built all tests with cargo test --locked --workspace --no-run. The descriptor copy test views_are_made_beside_the_heap_and_copied_in failed on the unchanged GPU code and failed again in isolation. The asserted opaque descriptor bytes differ on this host. This is a reproducible test failure on this driver. The test reads 32 bytes through a CPU descriptor handle at descriptor/host.rs:6554–6558. D3D12 gives the layout no stability guarantee. A hand-written GPU readback that exercises the copied view would test its observable effect. There is no evidence linking this assertion to missing faces. [Microsoft D3D12 descriptor guidance](https://learn.microsoft.com/en-us/windows/win32/direct3d12/creating-descriptor-heaps)

The complete no-fail-fast workspace run finished with 1,403 passed, 3 failed and 57 ignored. This excludes the separate one-test descriptor rerun. The other two failures were the shader emitter's legacy multiply-add comparison at valu_tests.rs:2126 and the repository file-size policy test at xtask/src/policy.rs:231. The latter rejects the 676,599-byte lower.rs against a 655,360-byte limit. Its committed base blob and working copy are both 676,599 bytes. All three failing tests exercise files unchanged from the base commit.

### Launch and verification

The guarded entry point is scratchpad/d3d12-run/start.ps1 on the local d3d12-run branch. An identical copy is installed at C:/Users/Dean/leonida-runs/d3d12/setup/start.ps1. Give each game attempt a new name. Add -PreflightOnly to inspect the required space without starting the game. Guarded attempts can use the logged profile, capture, record, cache and data destinations. Unrecognized output overrides are refused. The worker also checks saved menu settings, serializes game starts, pins the Cargo output paths and opens its gate only after the monitor owns the process tree and has checked capacity.

A complete synthetic worker launch with spaces in its script, source, temp and run paths exited normally. It verified the synthetic input path and the cache junction, and verified an inherited memory-dump destination was discarded. The two real game runs and the Rust suite ended. The final pre-noon Series X run was stopped immediately after its fixed-camera sample.

Final guard commits are 03758cde0, cb2e2acc6, 006fe92da, 1605aadeb and b3f87c30e. All 23 focused Windows tests passed on the integrated branch. All seven installed launcher files matched their committed counterparts. The installed final version admitted a normal preflight with 23.16 GiB free on C: against 20.00 GiB required. It refused a full replay with 18.21 GiB free on D: against 20.00 GiB required, leaving no worker PID. The end-to-end dummy worker also passed on the final installed version. The game-data checker and Git whitespace check passed. No repository content was published.
