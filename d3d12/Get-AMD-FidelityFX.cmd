@echo off
rem Downloads AMD's two signed FidelityFX DLLs that FSR 3 frame generation needs (about 29 MB) from AMD's own
rem GitHub and puts them where the launcher looks for them (amd-sdk\FidelityFX\bin in this folder). Run it once.
rem They are AMD's files under AMD's licence, which is saved beside them; this repository does not contain them.
rem Each is checked first: the pinned size and hash, and AMD's valid signature. Without them the game still runs:
rem FSR 3 frame generation stays off (DLSS frame generation, on RTX 40 and 50, does not need them).
rem Get-AMD-FidelityFX.cmd -Upscaler also fetches AMD's FSR 4 upscaler (about 55 MB more), for AMD cards.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\get-amd-fidelityfx.ps1" %*
echo.
pause
