# Changelog

What changed for players, day by day. Everything merged into `main` reaches players at their next **Update Mandy**
in the launcher, so this file goes by day (UTC), newest first, one section per day. Whoever merges a pull request
adds its line here ([CONTRIBUTING.md](CONTRIBUTING.md#maintainer-quick-guide)). Setup installer versions are noted
on the day they were made.

## December 4, 2026

### Crashes and device losses
- Fewer device losses (0x887A0005):
  - command lists handle the memory-value writes and waits the console uses besides the two that were modelled,
    with their mask and engine (#3439);
  - descriptor records that cross a watched page are mirrored whole (#3445), with a GPU test on a real heap (#3448);
  - background shader compilation is off by default on NVIDIA when Windows Developer Mode is on (#3437, with #3301);
  - a removed device is handled cleanly in the fence and replay paths (#2980, #2994).
- No more 0xC0000094 right after the first upscale: the upscaler's jitter phase count can no longer be 0, and a
  refused FidelityFX context gets a safe stand-in (#3443).
- Memory below 4 GiB: the 32-bit window the title needs is held from the start, and a refused large-page commit lets
  the title fall back to small pages instead of failing with 0x8007000E (#3444). When a 32-bit reservation is still
  refused, the log lists what fills that window (#3433).
- The game no longer crashes when its console or log pipe is closed (#3447, #2945, #2946, #2947).
- Smaller fixes: audio capture overflow (#3001), async status race (#3438, from #3395), texture uploads ahead
  (#3432), shader validator errors (#3010), several overflow guards (#3005, #2896, #2892, #2983).

### Graphics
- DLSS and frame generation honour FidelityFX's jittered motion vectors flag: no more shaking picture (#3378).
- Mesh pipelines can draw through compute shaders, a fallback path (#3128).
- Agility SDK 1.621.0 can be installed as an option: `Get-D3D12.cmd -Version 1.621.0` (#3330).

### Launcher
- **Auto** preset chosen from your card's video memory and your PC's RAM (#3405).
- Key-binding page, a frame-generation warning on 8 GB cards, clearer Git errors on first download (#3421).
- Missing Rust or C++ build tools are named before the first build (#3187); the build also works when Rust is not
  MSVC-hosted (#3426).
- Updates follow the copy you use (main or beta), are checked every 30 minutes, and the launcher restarts cleanly
  when it changed itself (#3425, #3427, #3303); a failed start now reports the failure to the launcher (#3220).

### For testers and contributors
- `LEONIDA_PRELOAD_SAVE_EVERY=<seconds>` saves the pipeline library during the warm-up, so a stopped warm-up keeps
  its work (#3446).
- Pad recording and replay (#3119), stall traces that name the slow command-list operations (#3136), a 64 MB stack
  for the driver's compiler threads (#2588).
- How the beta branch is filled and kept in step with `main`: `docs/beta.md` (#3428).
- `cargo clippy -D warnings` is clean again on `leonida-gpu` (#3453).

### Known issues
- 8 GB cards run at the edge of their video memory; 6 GB cards are not enough.
- RDNA 2 (RX 6700 XT / 6800 XT): device loss with the default `LEONIDA_THIN=1`; set `LEONIDA_THIN=0` (#3264).
- With no controller connected, button prompts show PlayStation icons instead of the keyboard's; work-around:
  `LEONIDA_PROMPTS_PAD=xbox` (keyboard icons) or `LEONIDA_PROMPTS=xbox`.
- Cards without shader model 6.6 and mesh shaders (for example the RX 500 series) are not supported.

## December 3, 2026

- Setup v1.0.1 (first installer).
