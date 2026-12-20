@echo off
REM ============================================================================
REM  Gera dist\StriveInputLogger-Setup.exe: UM arquivo para instalar em outro PC.
REM  Antes: rode build_exe.bat (cria dist\StriveInputLogger).
REM  Requer Inno Setup 6.5.2 ou mais novo (6.x, 7.x...): https://jrsoftware.org/isdl.php
REM ============================================================================
setlocal
if not exist "dist\StriveInputLogger\StriveInputLogger.exe" goto :nobuild
if not exist "dist\StriveInputLogger\_internal\health_model\best.pt" goto :nobuild
set "ISCC="
where iscc >nul 2>nul && set "ISCC=iscc"
REM Procura qualquer versao instalada (Inno Setup 6, 7, ...) nos locais padrao.
if not defined ISCC call :find "%ProgramFiles(x86)%"
if not defined ISCC call :find "%ProgramFiles%"
if not defined ISCC call :find "%LOCALAPPDATA%\Programs"
if not defined ISCC goto :noinno
"%ISCC%" installer.iss || goto :err
echo.
echo Pronto: dist\StriveInputLogger-Setup.exe
echo Envie SO esse arquivo. No outro PC: executar, instalar e abrir pelo menu Iniciar.
pause
exit /b 0
:nobuild
echo.
echo ERRO: dist\StriveInputLogger nao encontrado ou incompleto. Rode build_exe.bat primeiro.
pause
exit /b 1
:noinno
echo.
echo ERRO: ISCC.exe do Inno Setup nao encontrado em Arquivos de Programas nem em %LOCALAPPDATA%\Programs.
echo Se ele esta instalado em outro lugar, rode assim (ajuste o caminho):
echo    "C:\caminho\do\Inno Setup\ISCC.exe" installer.iss
pause
exit /b 1
:err
echo.
echo ERRO ao gerar o instalador. Veja as mensagens acima.
echo Se a mensagem falar em tamanho maximo, o Inno Setup instalado e anterior ao 6.5.2: atualize.
pause
exit /b 1

:find
for /d %%D in ("%~1\Inno Setup*") do if exist "%%~D\ISCC.exe" set "ISCC=%%~D\ISCC.exe"
exit /b 0
