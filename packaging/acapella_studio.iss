; Inno Setup 6 script for Acapella Studio. Build the app first (dist\AcapellaStudio), then:
;     ISCC /DAppVersion=0.1.0 packaging\acapella_studio.iss
; packaging\build_windows.py does both and passes the version from acapella\version.py.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "Acapella Studio"
#define AppExe "AcapellaStudio.exe"
; The app was called Strata for a while (same AppId): its install folder and shortcuts are tidied away.
#define OldName "Strata"

[Setup]
; Never change AppId: it is how Windows recognises an upgrade of the same app.
AppId={{6F1C2B7E-3D4A-4C59-9B8E-5A2E71D0C4F3}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=BRUH Automation
AppCopyright=Copyright (C) 2026 BRUH Automation
AppComments=Free and open source (GNU GPL v3)
VersionInfoVersion={#AppVersion}
; Per-user install by default (no admin prompt); the dialog offers an all-users install.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; Not the old "Strata" folder or Start menu group a previous version used.
UsePreviousAppDir=no
UsePreviousGroup=no
LicenseFile=..\LICENSE
SetupIconFile=..\resources\acapella_studio.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
OutputDir=..\dist\installer
OutputBaseFilename=AcapellaStudio-{#AppVersion}-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\AcapellaStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; What a version called Strata installed: its program files and shortcuts. Only the files it put there:
; an ai\ folder someone placed beside Strata.exe is left alone.
Type: filesandordirs; Name: "{autopf}\{#OldName}\_internal"
Type: files; Name: "{autopf}\{#OldName}\{#OldName}.exe"
Type: files; Name: "{autopf}\{#OldName}\unins000.exe"
Type: files; Name: "{autopf}\{#OldName}\unins000.dat"
Type: dirifempty; Name: "{autopf}\{#OldName}"
Type: files; Name: "{autoprograms}\{#OldName}\{#OldName}.lnk"
Type: files; Name: "{autoprograms}\{#OldName}\Uninstall {#OldName}.lnk"
Type: dirifempty; Name: "{autoprograms}\{#OldName}"
Type: files; Name: "{autoprograms}\{#OldName}.lnk"
Type: files; Name: "{autodesktop}\{#OldName}.lnk"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
; An update started from inside the app (/SILENT /UPDATE=1, acapella/core/updates.py): start the new version.
Filename: "{app}\{#AppExe}"; Flags: nowait; Check: IsAppUpdate

; Songs live in Documents\Acapella Studio and settings in the user's settings folder: the uninstaller leaves both.

[Code]
function IsAppUpdate: Boolean;
begin
  Result := ExpandConstant('{param:UPDATE|0}') = '1';
end;

