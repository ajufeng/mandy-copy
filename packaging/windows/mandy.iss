; Mandy Setup: installs the frozen launcher (PyInstaller --onedir build of tools/leonida_launcher.py) for the current
; user, with Start-menu and optional desktop shortcuts named "Mandy". No administrator rights, nothing of the game,
; no leonida.exe and no repository: the launcher fetches the repository and the release's leonida.exe on first run.
; Built by .github/workflows/release.yml:
;   iscc /DAppVersion=<tag> /DLauncherDir=<dist\Mandy> /DIconFile=<mandy.ico> /DOutputDir=<out> packaging\windows\mandy.iss

#ifndef AppVersion
  #define AppVersion "0.0.0-dev"
#endif
#ifndef LauncherDir
  #define LauncherDir "..\..\dist\Mandy"
#endif
#ifndef IconFile
  #define IconFile "..\..\build\mandy.ico"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
; A fixed id: later versions upgrade this install in place instead of adding a second one.
AppId={{6E3B2A41-9C1D-4F57-8E2B-4D7A0C5F1E93}
AppName=Mandy
AppVersion={#AppVersion}
AppVerName=Mandy {#AppVersion}
AppPublisher=ProjectLeonida/mandy contributors
AppPublisherURL=https://github.com/ProjectLeonida/mandy
AppSupportURL=https://github.com/ProjectLeonida/mandy/issues
DefaultDirName={localappdata}\Programs\Mandy
DefaultGroupName=Mandy
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\..\LICENSE
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\mandy.ico
UninstallDisplayName=Mandy
OutputDir={#OutputDir}
OutputBaseFilename=Mandy-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
; Opt-in, ticked by default (no "unchecked" flag).
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#LauncherDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Mandy's icon (assets/mandy.png, converted at build time): the shortcuts and the uninstall entry show it.
Source: "{#IconFile}"; DestDir: "{app}"; DestName: "mandy.ico"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}\licenses"; DestName: "LICENSE-GPL-3.0.txt"; Flags: ignoreversion
Source: "README.md"; DestDir: "{app}\licenses"; DestName: "README-installer.md"; Flags: ignoreversion

[Icons]
Name: "{group}\Mandy"; Filename: "{app}\Mandy.exe"; IconFilename: "{app}\mandy.ico"; AppUserModelID: "ProjectLeonida.Mandy"
Name: "{group}\Uninstall Mandy"; Filename: "{uninstallexe}"; IconFilename: "{app}\mandy.ico"
Name: "{userdesktop}\Mandy"; Filename: "{app}\Mandy.exe"; IconFilename: "{app}\mandy.ico"; AppUserModelID: "ProjectLeonida.Mandy"; Tasks: desktopicon

[Run]
Filename: "{app}\Mandy.exe"; Description: "{cm:LaunchProgram,Mandy}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Only what the installer put there; the repository the launcher cloned and its settings are the player's.
Type: filesandordirs; Name: "{app}\_internal"
