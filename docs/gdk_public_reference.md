# Using the public GDK to write shims

How to use Microsoft's **public** GDK documentation and headers to implement the console APIs the game imports,
without copying Microsoft's files and without touching anything under NDA. A convention for contributors, not a
measurement.

## The rule in one line

Read the public PC GDK reference and headers, then write in your own words only what a shim needs: names, values,
signatures and struct layouts. Never commit GDK files, and never use the console GDK, which is under NDA.

## What the public GDK gives the project

- Signatures, enums and structs of the system APIs the game imports: XGameRuntime, XTaskQueue, XUser, XStore,
  XGameSave and GameInput.
- That is what these already implement, and they are the models to follow:
  - `runtime/shims/xgameruntime.cpp`, `xgameruntime_user.cpp`, `xgameruntime_store.cpp`,
    `xgameruntime_gamesave.cpp`, `xgameruntime_offline.cpp`
  - `d3d12/crates/leonida-hle/src/modules/xgameruntime.rs`
  - `runtime/shims/gameinput*` (see [gameinput.md](gameinput.md))

## What it does not give

- The console-only graphics surface: `D3D12XboxCreateDevice`, `PresentX`, XDXR and the rest of `d3d12_xs` beyond
  what the public pages list. [d3d12_xs_surface.md](d3d12_xs_surface.md) and [xbox_d3d12_xs.md](xbox_d3d12_xs.md)
  say which pages exist and which are missing or NDA-gated.
- Those layouts are recovered from the game's own call sites and from public code compiled against the headers
  (Mesa, ebiten, the Microsoft samples), as [d3d12_vulkan.md](d3d12_vulkan.md) does. They are not guessed, and
  they are not taken from leaked or NDA material.

## The method, in 4 steps

1. **Get the public references.** The system API reference at
   [docs.xbox.com](https://docs.xbox.com/reference/system/xgamestreaming/functions/xgamestreamingsetresolution)
   (pages under `reference/system/<family>/functions/<name>`), the graphics reference at
   [devdocs.xbox.com](https://devdocs.xbox.com/reference/graphics/d3d12), and the public PC GDK headers from
   Microsoft's own download. GameInput is also published as the `Microsoft.GameInput` NuGet package.
2. **List what the game imports**, locally, on your own copy (`dumpbin /imports`). The measured tables are already
   in [runtime_imports.md](runtime_imports.md), and `tests/test_gdk_runtime_calls.py` checks them. Nothing from the
   game goes into the repository.
3. **For each missing function**, read its public page and header, then write the declaration and the shim yourself,
   with a test: `runtime/test/xgameruntime_*_test.cpp` for the C++ runtime, with
   `runtime/test/fixtures/tiny_gdk_load.cpp` as the model for loading a GDK-style module.
4. **Document it** in [runtime_imports.md](runtime_imports.md), linking the public page you used. Then the usual
   path: claim it in the coordination issue, open a pull request with a test that fails on `main` and passes with
   it ([CONTRIBUTING.md](../CONTRIBUTING.md)).

## Lines not to cross

- **Do not copy GDK headers, samples or documentation text into the repository.** They are under Microsoft's
  licence. Take the facts (names, values, layouts), not the text.
- **Nothing from the console GDK or from a leak**, not even to check a value. If a layout is only in NDA material,
  write down that it is open and recover it from call sites instead.
- **The repository's hard rules still apply** ([AGENTS.md](../AGENTS.md)): no keys, no decryption, no protection
  workarounds, and nothing online. The shims answer offline (`runtime/shims/xgameruntime_offline.cpp`); no Xbox Live
  or Rockstar services.
