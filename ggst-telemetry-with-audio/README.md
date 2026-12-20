# Strive Input Logger com telemetria de vida

Aplicativo desktop para capturar controles, áudio e sessões de partidas de Guilty Gear -Strive-, com integração opcional da telemetria de barras de vida.

## Funcionalidades

- Captura de entradas em alta frequência.
- Gravação de metadados, CSV de comandos e dados de sessão.
- Detecção/separação de rounds por áudio.
- Captura ao vivo das barras de vida ou importação posterior de vídeo.
- Interface desktop baseada em PySide6.
- Empacotamento como executável Windows com PyInstaller.

## Pré-requisitos

- Windows.
- Python 3.11 recomendado.
- Uma entrada de áudio/controlador compatível.
- Para integração de saúde: modelo e arquivos de calibração em `health_model/`.

Instalação:

```powershell
cd "C:\Users\11\Desktop\Jogos e LLM\ggst-telemetry-with-audio"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Em máquinas com PyTorch CUDA já configurado, instale-o primeiro para evitar substituir o ambiente. O `ultralytics` pode instalar uma variante diferente do PyTorch.

## Executar

```powershell
python app.py
```

Opções e arquivos gerados são configurados pela interface e por `config.json`. Consulte [HEALTH_INTEGRATION.md](HEALTH_INTEGRATION.md) para o fluxo completo da telemetria de vida.

## Testes

```powershell
python -m pip install pytest
python -m pytest tests -q
```

## Empacotamento

Há scripts específicos para Windows:

```powershell
.\build_exe.bat
.\build_installer.bat
```

Revise `StriveInputLogger.spec` e confirme a presença de `health_model/best.pt` e dos recursos necessários antes do build.

## Saídas

Os dados são escritos na estrutura de partidas configurada pelo aplicativo, normalmente incluindo:

- CSV de entradas.
- Metadados JSON.
- Dados opcionais de vida no CSV/metadados.
- Capturas e áudio locais, dependendo das configurações.

Ambientes virtuais, builds, distribuições, áudio e outros artefatos grandes são ignorados pelo Git.

## Limitações

- Dependências de hardware e drivers podem variar.
- A detecção de rounds depende da qualidade do áudio e das referências disponíveis.
- O alinhamento de vídeo pode exigir confirmação manual.
