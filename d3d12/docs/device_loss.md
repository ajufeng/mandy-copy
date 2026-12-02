# Device loss

A lost host device (a driver reset, a hung GPU, a PnP stop) is a recoverable event, not a crash: the adapter may
come back, and the title's saves are atomic. The runtime records what happened, says so on one stable log line, and
ends the run with a small, retryable status. The launcher (`A2`) reads the marker and restarts at most twice.

The launcher reads the marker and restarts at most twice; this page covers the runtime side.

## Exit code

`75` (`LEONIDA_EXIT_DEVICE_LOST`, `EX_TEMPFAIL`): below `0x80000000`, so PowerShell, Python and Task Manager show
`75` rather than a negative HRESULT. Any other host GPU failure keeps the legacy `0x887A0005`.

| Failure | Status |
|---|---|
| `DXGI_ERROR_DEVICE_REMOVED`, `DXGI_ERROR_DEVICE_RESET`, `DXGI_ERROR_DEVICE_HUNG`, `DXGI_ERROR_DRIVER_INTERNAL_ERROR` | 75 |
| `E_OUTOFMEMORY`, a bad command, a failed close without a removed device | `0x887A0005` |

## Log line

One line at `ERROR`, once per run:

```text
device lost: reason=DXGI_ERROR_DEVICE_REMOVED hresult=0x887A0005 luid=00000000:0000A1B2 adapter="NVIDIA GeForce RTX 4070" frame=13472 what="Present failed: ..."
```

`reason` is the stable DXGI name, `hresult` the code that failed (`Present`, `ResizeBuffers`, texture/heap creation,
or `GetDeviceRemovedReason`), `luid` is `ID3D12Device::GetAdapterLuid()` (`HighPart:LowPart`, zero when no host
exists), `frame` is the presented-frame count, and `what` is the runtime's own text. The existing
`Leonida: host GPU failure:` crash line is kept; a loss adds `Leonida: device lost:`.

## Marker

`LEONIDA_DEVICE_LOST_FILE`, else `<data_dir>/device-lost.txt`. `scripts/play-d3d12.ps1` sets it to
`<Data>/device-lost.txt` (beside `<Data>/data`), and `d3d12/scripts/play-nvidia.ps1` does the same when run directly
with `LEONIDA_DATA_DIR`. The runtime deletes a stale marker at the start of a `run` and writes it once at detection.

```text
leonida-device-lost/1
code=75
reason=DXGI_ERROR_DEVICE_REMOVED
hresult=0x887A0005
unix=1796158961
pid=23144
luid=00000000:0000A1B2
adapter=NVIDIA%20GeForce%20RTX%204070
frame=13472
what=Present%20failed%3A%20...
```

Key=value, one per line; free text is percent-encoded UTF-8. The first six lines are the contract's
(`leonida-device-lost/1`, `code`, `reason`, `hresult`, `unix`, `pid`); `luid`, `adapter`, `frame` and `what` follow.
`code`, `reason` and `hresult` are always present; `luid` and `adapter` are omitted when no host device exists;
`what` is cut to 1024 UTF-8 bytes. The whole file stays under 4 KiB. The write is atomic
(`device-lost.txt.tmp-<pid>` → `sync_all` → rename), so a reader sees no marker or a complete one; a crash leaves no
partial file. The marker holds only the runtime's words, DXGI names/numbers and counters.

## Detection

- `Present` and `ResizeBuffers` results are checked (they used to be discarded or warned); a loss ends the run at
  once.
- Host texture, depth-twin and heap creation route a loss to the same path.
- `host::fail` classifies `GetDeviceRemovedReason`; a loss takes the device-lost path, everything else keeps the
  legacy status.
- A title that returns a nonzero code now makes the process exit with that code (previously it was only printed).

## Test switch

`LEONIDA_TEST_DEVICE_LOST_AFTER=<frames>`: after that many presents, go through the real device-lost path (marker,
stable line, exit 75). `0`, invalid and unset are off. It is compiled only in tests and builds with `diagnostics`;
a release binary ignores it.

```powershell
$env:LEONIDA_TEST_DEVICE_LOST_AFTER = '600'
# start a run; after ~600 presents: <Data>\device-lost.txt, the "device lost:" line, exit 75
Remove-Item Env:LEONIDA_TEST_DEVICE_LOST_AFTER
```

## Saves

A restart cannot corrupt a save: `XGameSave` writes a complete new version and commits it with one rename
(`crates/leonida-hle/src/modules/xgamesave.rs`), and the title rewrites its autosave every couple of minutes. The
worst case is losing the progress since the last autosave, which is why the launcher's retries are bounded.
