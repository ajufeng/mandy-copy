@echo off
rem Downloads Microsoft's newer Direct3D 12 runtime (the D3D12 Agility SDK, from nuget.org) into
rem target\diag\D3D12 beside leonida.exe. Windows 10 needs it: its own Direct3D 12 stops at shader model 6.5 and
rem refuses every translated pipeline. Windows 11 does not (leonida.exe uses Windows' own runtime where it is newer).
rem   Get-D3D12.cmd                    install 1.614.1 into target\diag\D3D12
rem   Get-D3D12.cmd -Version 1.621.0   install 1.621.0 instead
rem   Get-D3D12.cmd -To FOLDER         install into the D3D12 folder beside a different leonida.exe
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\get-d3d12.ps1" %*
echo.
pause
