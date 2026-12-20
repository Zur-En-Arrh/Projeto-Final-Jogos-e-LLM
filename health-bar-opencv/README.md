# Health Bar OpenCV

Projeto experimental para detectar e acompanhar a barra de vida de P1 e P2 em gravações de Guilty Gear -Strive-.

## Componentes

- `track_health.py`: análise de um vídeo configurado e geração de saída anotada/dados.
- `calibrate.py`, `select_roi.py`, `test_hsv.py`: calibração de ROI e cores HSV.
- `src/`: pipeline de amostras, dataset, treinamento e acompanhamento com modelo/classificador.
- `config/`: configuração de vídeo, ROIs e thresholds.
- `data/`, `videos/`, `output/`, `runs/`: dados locais e artefatos gerados.

## Pré-requisitos

- Python 3.10 ou superior.
- OpenCV, NumPy e Pandas.
- Dependências adicionais podem ser necessárias para scripts em `src/` (PyTorch, Torchvision, Ultralytics, Matplotlib e Scikit-learn).

```powershell
cd "C:\Users\11\Desktop\Jogos e LLM\health-bar-opencv"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Instale separadamente os pacotes usados pelo pipeline de modelo quando necessário:

```powershell
python -m pip install torch torchvision ultralytics matplotlib scikit-learn
```

## Configuração

O script principal lê `config/config.json`. Ajuste:

- Caminho do vídeo.
- ROIs de P1 e P2.
- Intervalo de amostragem.
- Limites HSV.
- Thresholds de preenchimento.

## Uso básico

Calibre as regiões e cores antes de processar:

```powershell
python select_roi.py
python calibrate.py
python test_hsv.py
```

Execute o acompanhamento configurado:

```powershell
python track_health.py
```

Consulte `python <script> --help` nos utilitários de `src/` para entradas e opções específicas.

## Saídas

Arquivos processados podem ser escritos em `output/`, enquanto datasets e resultados de treinamento ficam em diretórios locais como `data/` e `runs/`. Esses diretórios são ignorados pelo Git por serem grandes ou gerados.

## Observações

- Vídeos, modelos e datasets locais não são necessários para a estrutura do código, mas podem ser necessários para reproduzir resultados.
- Bordas, resolução, escala do Windows e overlays podem exigir recalibração.
- Os limites de cor são específicos do vídeo/configuração; não há um único valor universal.
