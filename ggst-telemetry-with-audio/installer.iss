; Instalador do Strive Input Logger (Inno Setup 6.5.2 ou mais novo).
; Gera UM arquivo: dist\StriveInputLogger-Setup.exe, a partir da pasta dist\StriveInputLogger feita pelo build_exe.bat.
;
; Por que instala em %LOCALAPPDATA%\Programs e nao em "Arquivos de Programas":
; o programa grava config.json, icons\ e data\ AO LADO do .exe. Em "Arquivos de Programas" isso exigiria
; administrador e as gravacoes falhariam. Na pasta do usuario nao precisa de administrador.

#define AppName "Strive Input Logger"
#define AppVersion "2.0.0"
#define AppExe "StriveInputLogger.exe"

[Setup]
AppId={{54904D2A-B607-4AEB-93F5-EABF312D547C}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
DefaultDirName={localappdata}\Programs\StriveInputLogger
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=dist
OutputBaseFilename=StriveInputLogger-Setup
UninstallDisplayIcon={app}\{#AppExe}
WizardStyle=modern
; O pacote tem varios GB (PyTorch + CUDA). Um unico Setup.exe pode ter ate ~4 GB a partir do Inno Setup 6.5.2.
Compression=lzma2/normal
SolidCompression=no
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4

[Languages]
Name: "ptbr"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; Tudo o que o build gerou, MENOS os dados de quem fez o build (configuracao pessoal, partidas e logs).
; A barra no inicio de cada padrao limita a exclusao a raiz da pasta.
Source: "dist\StriveInputLogger\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion; Excludes: "\config.json,\crash.log,\health_selftest.log,\data\*"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
