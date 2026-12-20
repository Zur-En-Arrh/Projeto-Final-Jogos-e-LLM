# GGST — narração de uma captura completa

Converte os arquivos originais do Strive Input Logger (formato ggst-input-log/2)
em comentários em inglês, sincronizados com a linha do tempo da captura.
Usa o adaptador LoRA já treinado, sem novo fine-tuning e sem solicitar API.

## 1. Arquivos

- narrate_match.py: única entrada de linha de comando.
- process_telemetry.py e format_windows.py: cópias exatas da versão de processamento v2 aplicada no treino.
- knowledge/ggst_rag_complete.zip: base de todos os personagens usada no treino, inclusive Ragna.
- example/: captura real Ragna vs Sol Badguy, match_019, da divisão de teste anterior.
  Serve como demonstração técnica, não como benchmark independente.
- test_narration.py: testes sem GPU com geração simulada.

O adaptador treinado não está incluído; ele está em runs/lora/adapter no seu projeto
ggst_narrator. O diretório precisa conter adapter_config.json, adapter_model.safetensors,
experiment_config.json e os arquivos salvos pelo treinamento. O script lê a revisão
do modelo-base e o system prompt diretamente da configuração salva, para reproduzir
as condições do treinamento. O modelo-base será carregado de cache ou baixado
do Hugging Face se ainda não estiver disponível localmente.

## 2. Instalação

Extraia o ZIP. Abra a pasta ggst_match_narration e reutilize o mesmo ambiente virtual
do treinamento (ajuste o caminho real do projeto):

```powershell
..\ggst_narrator\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_narration
```

Se o ambiente utilizado para treinar estiver ativo, é suficiente instalar as dependências
de pré-processamento ausentes: python -m pip install "numpy>=1.26,<3" "pandas>=2.2,<3".
Não reinstale PyTorch/CUDA se o treinamento já funcionou.

## 3. Pré-processar uma partida sem carregar o modelo

```powershell
python narrate_match.py --metadata example/match_019_ragna-sol_metadados.json --dry-run --out results/preview
```

O caminho do CSV é lido automaticamente do campo files.commands do JSON, na
mesma pasta. Também pode ser indicado explicitamente com --commands.

Resultado esperado para o exemplo: 23.362 linhas, 324 eventos, 38 janelas,
30 janelas selecionadas pelo critério de relevância. A comparação local dos
30 prompts selecionados com os model_inputs originais constatou igualdade exata.

## 4. Gerar a narração completa

```powershell
python narrate_match.py --metadata example/match_019_ragna-sol_metadados.json --adapter "../ggst_narrator/runs/lora/adapter" --out results/ragna_sol
```

Para uma nova captura:

```powershell
python narrate_match.py --metadata "C:/Capturas/match_001_metadados.json" --commands "C:/Capturas/match_001_comandos.csv" --adapter "C:/Projetos/ggst_narrator/runs/lora/adapter" --out results/match_001
```

Os nomes do exemplo são reais; os caminhos C:/ são ilustrativos.
O diretório de saída precisa ser novo ou vazio para não sobrescrever resultados.
Use --limit 5 com um novo --out para um teste rápido das primeiras cinco janelas.
Use --device cpu para inferência sem CUDA (muito mais lenta).
Para utilizar a base de personagens atualizada, passe --knowledge caminho/glossario.zip.
Alterar o glossário altera a distribuição de entrada; para reprodução do experimento
mantenha a base incluída.

## 5. Dois modos de narração

- --gate relevant (padrão): apenas janelas com score >=4 são enviadas ao modelo,
  seguindo o filtro usado na preparação da base. As demais recebem status gated.
  O modelo ainda pode responder SILENCE diante das janelas relevantes.
- --gate model: o LoRA decide para todas as janelas, inclusive janelas pouco
  relevantes e trechos que não foram representados como alvos na preparação.
  Este modo serve para demonstrar a decisão aprendida de narrar ou silenciar;
  pode gerar mais comentários inadequados em intervalos pouco relevantes.

```powershell
python narrate_match.py --metadata example/match_019_ragna-sol_metadados.json --adapter "../ggst_narrator/runs/lora/adapter" --gate model --out results/ragna_sol_all
```

## 6. Saídas

- events.jsonl: eventos observados e candidatos a golpes.
- windows.jsonl: todas as janelas e os prompts exatos que podem ser enviados ao modelo.
- narration.jsonl: uma linha por janela processada, com texto original do LoRA,
  texto normalizado, timestamps de foco, estado de vida, IDs dos eventos,
  score, status, duração de inferência e sinalizadores lexicais.
- narration.txt: apenas comentários falados, com timestamp e round.
- narration.srt: legendas (somente comentários não silenciosos).
- report.json: contagens, parâmetros, hashes, disponibilidade da vida e dos
  personagens, configuração do modelo e duração.

O JSONL é salvo progressivamente. Se interromper uma geração, ele conterá os
resultados parciais; TXT/SRT são exportados após a última janela.
Status: gated = filtro externo, model_silence = decisão do modelo, narrated =
texto útil para exportação, empty = resposta vazia.
Sinalizadores como risk_term preveem revisão; não corrigem, bloqueiam ou validam
semanticamente o texto do modelo.

## 7. Sincronização e próximos passos

As janelas de foco possuem 2,5 s (ou menos no fim de um bloco) e contexto total
de até 5 s. O SRT utiliza o início e fim do intervalo de observação, não uma
medida exata do instante em que o golpe foi executado. Os tempos são relativos
ao início da gravação original do logger. Para alinhar a um vídeo com offset
conhecido, passe --subtitle-offset 1.25 (em segundos; aceita valores negativos).
Esse parâmetro modifica somente o SRT, não a telemetria. As legendas podem exigir
ajuste para leitura ou reprodução em voz natural. A geração do arquivo inteiro
é offline, não produz áudio e não representa uma integração ao vivo.

## Limitações

- Não inferir posição, acerto, bloqueio, combo ou causalidade de dano a partir
  desses inputs. Nomes de golpes são candidatos, não execuções confirmadas.
- O CSV pode não possuir estado de vida; nesse caso o processamento informa unknown.
- Mid-capture character/mapping changes não são suportadas pelo processador
  original; divida a captura se a configuração mudar.
- A mesma versão treinada do processador foi reaproveitada; exige o formato de
  colunas original e verifica contagem de linhas e timestamps.
- O modo conservador inclui um filtro externo; se avaliar especificamente
  a política aprendida de silêncio, use --gate model e mantenha métricas separadas.
- A geração em GPU e o adaptador do usuário não foram executados aqui. Os testes
  locais verificam a preparação dos dados reais e a lógica de exportação,
  utilizando respostas simuladas apenas nos testes. Nenhuma narração do
  exemplo foi inventada ou apresentada como saída real do LoRA.
