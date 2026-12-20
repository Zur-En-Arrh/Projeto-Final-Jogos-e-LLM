# Telemetria de vida no Strive Input Logger

Integração do classificador de barras de vida (`health-bar-opencv`) ao capturador de inputs
(`ggst-telemetry-with-audio`). Os estados de vida de P1 e P2 passam a ser gravados **nos mesmos arquivos** que o
game já possui, com alinhamento temporal verificável. Nenhum CSV, JSONL, banco ou arquivo de saúde é criado.

## 1. O que existia (diagnóstico do código real)

| Item | Situação encontrada |
|---|---|
| Arquivos por game | `match_NNN_p1-p2_comandos.csv` (250 Hz, P1 e P2 lado a lado) + `match_NNN_p1-p2_metadados.json`. Não há arquivos separados de eventos ou de rounds. |
| Eventos | Tokens separados por `;` na coluna `Evento` (`duel:N`, `round_end:N`, `character:pX=Nome`, `mapping:pX`). |
| Rounds | Coluna `Round` + `rounds[]` e `round_ends[]` nos metadados. O áudio confirma o Duel com 3 a 6 s de atraso; por isso as linhas ficam 10 s em memória e o round é aplicado retroativamente. |
| Relógio | `time.perf_counter_ns()` para inputs e para os marcadores de áudio. `Timestamp` = segundos desde o início do game. |
| Troca de game | F8, combinação no controle ou "Split now": fecha os arquivos e abre os do próximo game. O detector de áudio é reiniciado. |
| Leitores | `app.read_meta` e `MainWindow.scan_files` (lista de partidas). `round_split.py` é do formato antigo e não é usado pelo motor. |
| Módulo de vida | `tracking.json` (ROIs normalizadas, P2 com flip, `stretch` 224/48), `best.pt` YOLO11n-cls com classes `empty, full, low, medium`, `temporal_filter.py` por tempo. |

Pontos que divergem do que a documentação original supunha:

1. **Não existem arquivos de eventos/rounds separados.** Os dados foram distribuídos assim: snapshot por linha em
   colunas novas do CSV, evolução como tokens na coluna `Evento`, resumo por round dentro de `rounds[]`.
2. **`audio_refs` não tem `duel1_*.npy`** e o `make_refs.py` importado por `analyze_audio.py` não está no
   repositório. Sem essas referências o detector nunca reconhece "Duel 1" por correlação e numera por contagem
   (o primeiro Duel ouvido depois do F8 vira round 2). Isso já acontecia antes e não foi alterado. A integração
   não depende do número do Duel: usa os instantes.
3. **`track_health_ml.py` redefine `TemporalFilter`** por contagem de frames logo depois de importar o filtro por
   tempo, e chama `update(raw, confidence, timestamp)` com três argumentos. A integração usa o algoritmo de
   `temporal_filter.py` (por tempo), que é o dos valores de referência.
4. **Os vídeos em `health-bar-opencv/videos` têm a trilha de áudio muda** (-91 dB). Servem para o modelo, mas
   não para o alinhamento automático por áudio. Para o modo "importar depois" a gravação precisa conter o som
   do jogo.

## 2. Arquitetura final

```
app.py -- health_ui.py --------------┐  linha "Health bars" no painel 03, diálogos Setup e Import
   │                                 │
engine.py (InputWorker, 250 Hz)      │
   │  health_obs(t_aquisição, bruto) │
   ▼                                 ▼
session_writer.py  ◄-- health_live.py (modo B)      health_import.py (modo A) -- health_store.py
   │   thread de escrita               ├ thread HealthGrab (MSS, fila limitada)   ├ PyAV (PTS real)   transação
   │   = único escritor                └ thread de inferência                     ├ audio_rounds (detector existente)
   ▼                                                                              └ alinhamento por âncoras
health_data.py   regra única de associação, filtro por round, resumo e bloco de metadados
health_service.py  recorte + preprocess + YOLO11n-cls (sem I/O)      health_filter.py  filtro temporal
health_model/best.pt, health_model/tracking.json   pesos e calibração copiados, sem alteração
```

| Arquivo | Papel |
|---|---|
| `health_filter.py` | Mesmo algoritmo de `temporal_filter.py`, expondo `observed_at`, `confirmed_at` e o motivo. |
| `health_service.py` | `HealthService.start()/process()/classify()/reset()/close()`. Carrega o modelo uma vez, warm-up, batch de duas barras, classes por `model.names`. Sem escrita de arquivos. |
| `health_data.py` | Contrato de dados, segmentos de round, `HealthTrack` (filtros por jogador, transições, resumo), associação linha x amostra. Python puro. |
| `health_live.py` | Modo B: captura de tela e inferência em threads próprias. |
| `health_import.py` | Modo A: vídeo, áudio, alinhamento, análise de frames. Tem linha de comando de diagnóstico. |
| `health_store.py` | Regravação transacional e idempotente dos arquivos existentes, com recuperação. |
| `health_ui.py` | Interface. |
| `session_writer.py`, `engine.py`, `config.py`, `app.py` | Alterações pontuais descritas abaixo. |

Alterações nos arquivos existentes:

- `session_writer.py`: parâmetro opcional `health`. Sem ele o comportamento é idêntico ao anterior. Com
  `mode="screen"` o cabeçalho ganha as colunas de vida e a thread de escrita faz a associação.
  `timestamp.wall_clock_t0_s` e `timestamp.app_run_id` foram acrescentados aos metadados em todos os casos.
- `engine.py`: comandos `health_obs` e `health_mode`, roteamento por instante de aquisição, fechamento com
  drenagem limitada (até 750 ms) quando há captura de tela. Sem captura de tela o fechamento é o de antes.
- `config.py`: bloco `health` em `config.json`.
- `app.py`: linha de vida no painel 03, estado P1/P2 no cabeçalho do painel 01, `--health-selftest`.

## 3. Schema antes e depois

### CSV de comandos

Antes (27 colunas, inalterado quando o modo é "Import recording later" e nada foi importado):

```
Timestamp,Round,LEFTJ1,...,RCJ1,LEFTJ2,...,RCJ2,Evento
```

Depois (37 colunas, no modo de tela desde o início do game; no modo de importação, depois de importar):

```
Timestamp,Round,<24 inputs>,Evento,p1_health_state,p2_health_state,p1_health_raw,p2_health_raw,
p1_health_confidence,p2_health_confidence,health_sample_timestamp_s,health_sample_age_ms,health_validity,health_source
```

| Coluna | Conteúdo |
|---|---|
| `p1_health_state`, `p2_health_state` | `full`, `medium`, `low`, `empty` ou `unknown` (estado filtrado). |
| `p1_health_raw`, `p2_health_raw` | Classe bruta do modelo. Vazio quando não há amostra válida. |
| `p1_health_confidence`, `p2_health_confidence` | Confiança da classe bruta. Vazio quando não há amostra. |
| `health_sample_timestamp_s` | Instante de aquisição da amostra, no relógio do game. |
| `health_sample_age_ms` | `Timestamp` da linha menos o instante da amostra. |
| `health_validity` | `ok`, `no_sample`, `stale`, `out_of_round`, `unavailable`. |
| `health_source` | `screen` ou `video`. |

As colunas novas ficam **depois** de `Evento`, então leitores por nome ou por posição das 27 primeiras continuam
funcionando. Campos desconhecidos ficam vazios ou `unknown`, nunca zero. Não há percentual de HP.

Token novo na coluna `Evento`, na primeira linha com `Timestamp >= confirmed_at`:

```
health_state_changed:<id>:<player>:<anterior>><novo>:<observed_at_s>
```

Exemplos reais (importação de vídeo com o modelo real):

```
10.000000,2,0,0,0,0,2,0,...,0,,unknown,medium,empty,medium,0.5575,0.8070,9.970000,30.0,ok,video
60.000000,2,0,0,...,0,,unknown,unknown,,,,,59.970000,30.0,out_of_round,video
60.640000,3,0,0,...,0,duel:3,unknown,unknown,,,,,,,no_sample,video
104.000000,3,0,0,...,0,,full,medium,full,medium,0.9938,0.9986,103.970000,30.0,ok,video
1.372000,2,0,0,...,0,health_state_changed:h0003:p1:unknown>medium:1.270000,medium,unknown,medium,medium,0.9737,0.3325,1.370000,2.0,ok,video
```

### Metadados

Acrescentado (nada foi removido nem renomeado):

```json
"timestamp": { "...": "...", "wall_clock_t0_s": 1796785448.34, "app_run_id": "596886ad5366" },
"columns": ["Timestamp", "Round", "...", "Evento", "p1_health_state", "..."],
"rounds": [
  { "round": 2, "start_s": 1.25, "source": "audio", "...": "...",
    "health": {
      "p1": { "initial_state": "medium", "initial_at_s": 1.37, "final_state": "medium", "final_at_s": 58.936, "unknown_samples": 479 },
      "p2": { "initial_state": "low", "initial_at_s": 2.27, "final_state": "full", "final_at_s": 58.936, "unknown_samples": 189 },
      "samples": 1154, "first_sample_s": 1.27, "last_sample_s": 58.936, "coverage": 0.9991 } }
],
"health": {
  "enrichment_version": 1,
  "mode": "screen | video_import | import_later",
  "status": "complete | partial | unavailable | pending",
  "source": "screen | video",
  "model": { "file": "best.pt", "sha256": "340adb2b...", "architecture": "YOLO11n-cls", "classes": ["empty","full","low","medium"], "device": "0" },
  "config": { "roi": {}, "preprocessing": {}, "temporal": {} },
  "clock": {}, "capture": {}, "video": {}, "alignment": {},
  "association": { "rule": "...", "max_sample_age_ms": 200.0 },
  "event_token": { "column": "Evento", "format": "health_state_changed:<id>:<player>:<previous>><new>:<observed_at_s>" },
  "stats": { "samples": 4200, "row_coverage": 0.9793, "rows": {"ok": 34274, "no_sample": 14, "stale": 0, "out_of_round": 712, "unavailable": 0},
             "confirmation_delay_ms": {"p50": 100.0, "p95": 400.0}, "...": "..." },
  "transitions": [
    { "id": "h0001", "player": "p2", "previous": "unknown", "new": "medium",
      "observed_at_s": 0.003, "confirmed_at_s": 0.103, "reason": "confirmed", "round": 1, "round_index": 0 } ]
}
```

A série de amostras **não** é replicada nos metadados. Só entram identificação, estatísticas e as transições
(dezenas por game), cujos `id` são os mesmos dos tokens da coluna `Evento`.

## 4. Decisões

1. **Onde ficam os dados**: snapshot por linha no CSV, transições na coluna `Evento`, resumo por round em
   `rounds[i].health`. É a "estrutura existente equivalente" para um formato sem arquivo de eventos.
2. **Associação**: cada linha recebe a última amostra do mesmo game e do mesmo round com instante de aquisição
   menor ou igual ao `Timestamp` da linha e idade até `max_sample_age_ms` (200 ms, configurável). Nunca amostra
   futura, de outro round ou de outro game. Sem amostra recente: `unknown` com o motivo.
3. **Filtro por round no momento da escrita**: a fronteira de round só é conhecida segundos depois (áudio). Por
   isso o estado gravado é calculado pela thread de escrita, depois da janela de 10 s que o capturador já usa,
   com o filtro reiniciado exatamente no instante do Duel. O serviço ao vivo mantém um filtro próprio só para o
   indicador da interface. O algoritmo é o mesmo nos dois.
4. **Sem retroagir**: o estado muda em `confirmed_at`. `observed_at` é guardado no token e nos metadados.
5. **Fora do round**: entre um `round_end` e o Duel seguinte o anfitrião sabe que é intervalo. As linhas ficam
   `unknown` com `health_validity=out_of_round`. A vida nunca é usada para decidir fim de round.
6. **Alinhamento do vídeo por padrão temporal das âncoras**, e não por "Duel 1", pelo motivo do item 2 do
   diagnóstico. Um game só é gravado automaticamente quando o alinhamento é único e tem pelo menos duas
   âncoras casadas no mesmo relógio. Com uma âncora, offset só estimado, precisa de confirmação.
7. **Captura só da faixa das barras**: no modo de tela o MSS lê apenas o retângulo que contém as duas ROIs,
   com os mesmos pixels que o recorte do frame inteiro produziria.
8. **O modelo nunca é carregado durante uma gravação**. Importar `torch` em paralelo atrasou a thread de
   inputs em medições (intervalo de até 237 ms). Se o modelo não estava pronto quando o game começou, aquele
   game fica com `unavailable` e pode receber a vida depois pela importação do vídeo.
9. **Diário da transação nos próprios metadados** (`health_commit`), sem arquivo de diário. Os arquivos
   `*.health-staging` existem só durante a gravação e são removidos no commit, no cancelamento ou na
   recuperação automática ao abrir o aplicativo.

## 5. Configuração (`config.json`, bloco `health`)

| Chave | Padrão | Significado |
|---|---|---|
| `mode` | `import_later` | `import_later` ou `screen`. |
| `device` | `auto` | `auto` (GPU se houver CUDA), `gpu`, `cpu`. |
| `model_path`, `config_path` | vazio | Vazio usa `health_model/best.pt` e `health_model/tracking.json` empacotados. |
| `monitor` | `1` | Monitor do MSS quando não há região. |
| `region` | `null` | `[left, top, width, height]` da área de jogo. |
| `fps` | `30` | Frequência de amostragem da tela. |
| `import_fps` | `30` | Frequência de análise na importação de vídeo. |
| `max_sample_age_ms` | `200` | Idade máxima da amostra associada. |
| `temporal` | `{}` | Sobrescritas do filtro. Vazio mantém os valores de `tracking.json`. |

Tudo isso é editável em **Health bars > Setup…**. Os parâmetros do filtro só mudam se a opção avançada for
marcada.

## 6. Como usar

### Modo A: importar a gravação depois

1. Em **Health bars**, deixe "Import recording later". Capture normalmente. Nada de vida roda durante a captura.
2. Grave a tela com o **som do jogo** na trilha de áudio do vídeo.
3. Com "Split rounds by game audio" ligado, os marcadores de áudio viram âncoras nos metadados.
4. Depois das partidas: **Import recording…**, escolha o vídeo (ou vários). A tabela mostra, por game, o
   trecho do vídeo, quantas âncoras casaram, o resíduo e o status.
5. `OK` vem marcado. `AMBIGUOUS`, `DERIVED` e `UNMAPPED` não. Para estes, confirme marcando a linha ou digite
   em "Game starts at (s)" o segundo do vídeo em que a captura daquele game começou.
6. **Apply**. Há barra de progresso e cancelamento. Cancelar não altera nenhum arquivo.

Linha de comando equivalente (diagnóstico, não cria arquivos):

```
python health_import.py <pasta data> <video.mkv> [--apply] [--device cpu] [--fps 30]
```

### Modo B: capturar a tela simultaneamente

1. **Health bars > Setup…**: monitor (jogo em janela sem bordas) ou região calibrada, frequência, dispositivo.
2. **Test calibration** com o jogo na tela, durante um round: mostra as ROIs sobre o frame e a classe bruta.
3. Escolha "Capture screen simultaneously" e espere `● ready` na linha de estado.
4. Capture. A tela só é lida enquanto há gravação. O cabeçalho "Live inputs" mostra `P1 HP … P2 HP …`.

Se o modelo, a GPU ou a tela falharem, a captura de inputs continua e a linha mostra `⚠ unavailable`.

## 7. Builder

`build_exe.bat` e `StriveInputLogger.spec` foram atualizados:

- `requirements.txt` ganhou `ultralytics`, `opencv-python`, `mss` e `av`. O `torch` vem pelo `ultralytics`. Um
  PyTorch com CUDA já instalado é mantido pelo `pip`.
- `build_exe.bat` agora chama `pyinstaller --noconfirm --clean StriveInputLogger.spec`. O `.spec` tem as mesmas
  opções de antes (pasta única, sem console, sem UPX, `pocketsphinx`, `pyaudiowpatch`, `audio_refs`) e acrescenta
  `health_model`, os dados do `ultralytics` e as extensões nativas do `torchvision`.
- As extensões do `torchvision` são incluídas por nome de arquivo (`_C.pyd`, `_C_stable.pyd`, `.so`). O hook
  padrão do PyInstaller só conhece `torchvision._C`; com um torchvision recente o executável falhava com
  `operator torchvision::nms does not exist` (reproduzido e corrigido num build de teste em Linux).
- O build falha com mensagem clara se `health_model\best.pt` não existir.
- Conferência do executável: `dist\StriveInputLogger\StriveInputLogger.exe --health-selftest` grava
  `health_selftest.log` ao lado do `.exe` com o dispositivo usado e o hash do modelo.

O pacote fica bem maior por causa do PyTorch. Se a máquina de build tiver PyTorch com CUDA, as DLLs de CUDA
entram no pacote.

## 8. Testes

```
pip install pytest
python -m pytest tests -q
```

| Arquivo | Cobre |
|---|---|
| `tests/test_health_filter.py` | Timestamps irregulares, dano rápido, recuperação falsa curta, `empty`, baixa confiança, lacuna, reset, relógio regressivo, `observed_at`/`confirmed_at`, equivalência com o filtro original em 20 mil amostras. |
| `tests/test_health_data.py` | Sem amostra, amostra futura, stale, mesmo timestamp, fronteira de round, slots, resumo por round. |
| `tests/test_session_writer_health.py` | Formato original intacto, colunas e eventos no modo de tela, serviço indisponível, amostra de game anterior. |
| `tests/test_health_align.py` | Dois games, offset, marcador duplicado e ausente, drift, corte, início parcial, final incompleto, ambiguidade. |
| `tests/test_health_import.py` | Vídeo sintético de dois games com PTS irregular: roteamento, registros originais, idempotência, cancelamento, rollback, recuperação, inventário. |
| `tests/test_health_live.py` | Motor real com fonte simulada: troca de arquivo, fila saturada, modelo indisponível, erro no meio, retomada, epoch. |
| `tests/test_health_ui.py` | Interface offscreen: escolha de modo, estado, diálogos, leitores existentes. |

## 9. Limitações conhecidas

- **Sem detector de HUD.** Em lobby, menus e telas de vitória o modelo pode responder com alta confiança
  (visto num frame de lobby: P2 `medium` 0,94). O anfitrião só sabe marcar `out_of_round` entre um `round_end`
  e o Duel seguinte.
- **Sem ground truth temporal.** Estabilidade do filtro não é acurácia.
- **`empty` é a classe mais fraca** do modelo (6 exemplos no teste original).
- **A numeração de rounds depende das referências de "Duel 1"**, ausentes no repositório.
- **O reconhecimento da palavra "duel" pode diferir entre o som ao vivo e o áudio comprimido do vídeo.** Num
  teste com áudio real em AAC, um de três Duels não foi reconhecido no vídeo. O alinhamento continuou correto
  com as âncoras restantes, mas um game com poucas âncoras pode cair em `AMBIGUOUS`.
- **O arquivo de comandos aproximadamente dobra de tamanho** com as 10 colunas a 250 Hz.
- **Região e escala**: a área capturada precisa ser exatamente a área de jogo. Bordas, escala do Windows e
  overlays deslocam as ROIs. Use o teste de calibração.
