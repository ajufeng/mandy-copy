# Native mods (experimental)

**Experimental.** The loader, the callback and its struct below may change between releases. Do not build on them
as a stable interface yet.

Besides the Lua mods in `mods\` ([lua-modding.md](lua-modding.md)), the runtime loads native DLLs. A native mod
runs inside the game's process with full access to it: only put DLLs there that you trust, and say so when you
report a crash. A fault seen with a native mod has to be reproduced without it before it is reported.

## Where they go

Every `.dll` in `%LOCALAPPDATA%\leonida\native-mods\` (or in the folder `LEONIDA_NATIVE_MODS` names) is loaded, in
name order, just before the title starts. Only that folder is looked at: DLLs beside the title's exe are not mods
and are not loaded as such. Anything else a mod needs (plugins, settings) goes where its own documentation says; the
runtime does not look at it, and `exe_path` in the callback tells a mod where the title is.

**Dependencies.** A mod is loaded by its full path with `LoadLibraryW`, so the DLLs the mod itself imports are found
by Windows' standard search order, not in the mod's folder: the folder of the runtime's own executable, the system
folders, the current folder, then `PATH`. The title's folder is searched only if it is also one of those. Put a
dependency where one of them finds it, or have the mod load it by its full path.

The start-up output says `Mods: none` or lists the DLLs that loaded (a DLL without the export counts as loaded), then
names each one, with the system's reason when one did not load.

## The callback: `victory_on_title_mapped`

A mod DLL may export `int __cdecl victory_on_title_mapped(const TitleInfo *info)`.

- **When:** once per run, after the title's image is mapped and its imports are bound, before any title code runs.
  Mods are called in name order, on the loader's main thread, before the thread that runs the title is created: the
  title's own DLL attach and TLS callbacks have not run. The title image already carries the runtime's own patches.
  A DLL without the export stays loaded (its `DllMain` has run, at load time, before this point) but is not called.
- **Argument:** `TitleInfo` is `{ uint32_t struct_size; uint32_t version; void *image_base; uint64_t image_size;
  const wchar_t *exe_path; }`. `struct_size` is the size of the struct as passed, `version` is 1, `image_base` and
  `image_size` describe the mapped title image, and `exe_path` is the absolute, NUL-terminated path of the title's
  exe. The struct is valid only during the call, so copy what you need; `image_base`, `image_size` and the `exe_path`
  buffer stay valid for the whole run.
- **Return value:** 0 means the mod took the notification. Nonzero means the mod declined (for example an
  unsupported build): the value is logged, the mod stays loaded and the title runs on. Nothing else changes.
- **Growth:** new fields are only appended after `exe_path`, and only together with a higher `version`; existing
  fields keep their meaning. A mod should check `version` and `struct_size` before reading past `exe_path`.
- The runtime does not catch a mod's crashes.

## The trainer menu

The runtime's own trainer menu opens on F4 (`LEONIDA_MENU=0` turns it off). A native mod that also draws a menu
should use another key, or the runtime's menu should be off.
