@echo off
REM ============================================================================
REM  Gera a PASTA dist\StriveInputLogger e o ZIP dist\StriveInputLogger.zip
REM  Para usar em outro PC: copie/extraia o ZIP INTEIRO (nao copie so o .exe).
REM  Requer Python 64 bits 3.10-3.12 de python.org (nao a versao da Microsoft Store).
REM ============================================================================
setlocal
python -m pip install -r requirements.txt pyinstaller || goto :err
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if not exist health_model\best.pt goto :nomodel
REM O build usa StriveInputLogger.spec (mesmas opcoes de antes: pasta unica, sem console, sem UPX, pocketsphinx,
REM pyaudiowpatch e audio_refs) mais o modelo de vida: health_model, dados do ultralytics e extensoes do torchvision.
pyinstaller --noconfirm --clean StriveInputLogger.spec || goto :err
powershell -NoProfile -Command "Compress-Archive -Path 'dist\StriveInputLogger' -DestinationPath 'dist\StriveInputLogger.zip' -Force"
echo.
echo Pronto:
echo   Pasta: dist\StriveInputLogger\StriveInputLogger.exe  (precisa da pasta inteira)
echo   ZIP:   dist\StriveInputLogger.zip  (extraia tudo no outro PC)
echo config.json, icons\ e data\ serao criados ao lado do .exe.
echo Teste do modelo de vida no executavel: dist\StriveInputLogger\StriveInputLogger.exe --health-selftest
echo   (o resultado fica em dist\StriveInputLogger\health_selftest.log)
pause
exit /b 0
:nomodel
echo.
echo ERRO: health_model\best.pt nao encontrado (pesos do modelo de vida). O build precisa dessa pasta.
pause
exit /b 1
:err
echo.
echo ERRO durante o build. Veja as mensagens acima.
pause
exit /b 1
