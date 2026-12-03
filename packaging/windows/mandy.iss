; Mandy Setup: installs the frozen launcher (PyInstaller --onedir build of tools/leonida_launcher.py) for the current
; user, with Start-menu and optional desktop shortcuts named "Mandy". No administrator rights, nothing of the game,
; no leonida.exe and no repository: the launcher fetches the repository on first run and builds leonida.exe on this PC
; (with DLSS on NVIDIA cards), with the Rust and C++ Build Tools this installer puts there (InstallBuildTools below).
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

[Messages]
; Said on the "Ready to install" page: the build tools are a fixed step, for every card.
ReadyLabel2a=Mandy builds its runtime on this PC: Rust and the C++ Build Tools (about 5 GB, admin prompt for the Build Tools) are installed after Mandy, with winget, unless they are already there.%n%nClick Install to continue.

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

[Code]
const
  RustupId = 'Rustlang.Rustup';
  BuildToolsId = 'Microsoft.VisualStudio.2022.BuildTools';
  VCToolsComponent = 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64';
  LaterNote = 'Mandy is installed: its launcher offers these build tools again, and builds its runtime once they are there.';

// For the log only (DLSS on NVIDIA cards is built by the launcher): the display adapters WMI lists
// (Win32_VideoController), and whether one is NVIDIA's. A WMI failure is logged with its text.
procedure LogGraphicsCards;
var
  Locator, Service, Items, Item: Variant;
  I: Integer;
  Text, Seen: String;
  Found: Boolean;
begin
  Found := False;
  Seen := '';
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    Items := Service.ExecQuery('SELECT Name, AdapterCompatibility FROM Win32_VideoController');
    for I := 0 to Items.Count - 1 do
    begin
      Item := Items.ItemIndex(I);
      Text := '';
      if not VarIsNull(Item.Name) then
        Text := Text + ' ' + Item.Name;
      if not VarIsNull(Item.AdapterCompatibility) then
        Text := Text + ' / ' + Item.AdapterCompatibility;
      Seen := Seen + ' [' + Trim(Text) + ']';
      if Pos('NVIDIA', Uppercase(Text)) > 0 then
        Found := True;
    end;
    if Found then
      Log('NVIDIA GPU detected: yes,' + Seen)
    else
      Log('NVIDIA GPU detected: no,' + Seen);
  except
    Log('NVIDIA GPU detection failed: ' + GetExceptionMessage);
  end;
end;

procedure InitializeWizard;
begin
  LogGraphicsCards;
end;

// cargo where d3d12/scripts/build-nvidia.ps1 finds it (#3342): on PATH, in %CARGO_HOME%\bin, or in rustup's default
// %USERPROFILE%\.cargo\bin.
function CargoPresent: Boolean;
var
  CargoHome: String;
begin
  Result := FileSearch('cargo.exe', GetEnv('PATH')) <> '';
  CargoHome := GetEnv('CARGO_HOME');
  if not Result and (CargoHome <> '') then
    Result := FileExists(AddBackslash(CargoHome) + 'bin\cargo.exe');
  if not Result then
    Result := FileExists(ExpandConstant('{%USERPROFILE}\.cargo\bin\cargo.exe'));
end;

// vswhere (installed with any Visual Studio product) lists an instance that has the C++ build tools.
function VCToolsPresent: Boolean;
var
  VsWhere, Output: String;
  Lines: TArrayOfString;
  Code: Integer;
begin
  Result := False;
  VsWhere := ExpandConstant('{commonpf32}\Microsoft Visual Studio\Installer\vswhere.exe');
  if not FileExists(VsWhere) then
    Exit;
  Output := ExpandConstant('{tmp}\vswhere.txt');
  // -prerelease: a Preview's C++ tools count too, as in the build's own preflight (#3187).
  if Exec(ExpandConstant('{cmd}'), '/c ""' + VsWhere + '" -prerelease -products * -requires ' + VCToolsComponent +
          ' -property installationPath > "' + Output + '""', '', SW_HIDE, ewWaitUntilTerminated, Code) then
    if LoadStringsFromFile(Output, Lines) then
      Result := (GetArrayLength(Lines) > 0) and (Trim(Lines[0]) <> '');
end;

function WingetPresent: Boolean;
var
  Code: Integer;
begin
  Result := Exec('winget.exe', '--version', '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
end;

// One winget install in a visible window, so its progress shows. False when it could not run or failed.
function WingetInstall(const Args: String): Boolean;
var
  Code: Integer;
begin
  Result := Exec('winget.exe', 'install ' + Args + ' --accept-package-agreements --accept-source-agreements',
                 '', SW_SHOW, ewWaitUntilTerminated, Code) and (Code = 0);
end;

// Mandy builds its runtime on this PC (d3d12/scripts/build-nvidia.ps1): Rust and the C++ Build Tools, for every
// card. Each is skipped when it is there; a missing or failing winget never fails the install.
procedure InstallBuildTools;
var
  Failed: String;
begin
  if not WingetPresent then
  begin
    SuppressibleMsgBox('winget (the Windows package manager) was not found, so Rust and the C++ Build Tools ' +
      'were not installed. ' + LaterNote, mbInformation, MB_OK, IDOK);
    Exit;
  end;
  Failed := '';
  if CargoPresent then
    Log('Rust is already installed (cargo.exe found): skipped.')
  else if not WingetInstall('--id ' + RustupId + ' -e') then
    Failed := Failed + #13#10 + '- Rust (rustup)';
  if VCToolsPresent then
    Log('The C++ build tools are already installed (vswhere): skipped.')
  // --passive shows the Visual Studio installer's progress without asking anything; it asks for administrator
  // rights (UAC) itself, for this package only.
  else if not WingetInstall('--id ' + BuildToolsId + ' -e --override "--passive --wait --add ' +
                            'Microsoft.VisualStudio.Workload.VCTools --includeRecommended"') then
    Failed := Failed + #13#10 + '- Visual Studio 2022 C++ Build Tools';
  if Failed <> '' then
    SuppressibleMsgBox('These did not install:' + Failed + #13#10#13#10 + LaterNote, mbInformation, MB_OK, IDOK);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  // A fixed step, after Mandy's files, for every card and in a silent install too.
  if CurStep = ssPostInstall then
    InstallBuildTools;
end;
