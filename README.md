# Corpus v2 — GGST

Entrada: transcricoes_30_sets.zip e ggst_rag.zip em /mnt/data (ajuste root no script para execução local). Executar `python process_corpus.py` (biblioteca padrão).

- transcripts/: 30 textos com timestamps relativos preservados.
- segments.jsonl: segmentos, comandos mencionados, candidatos de golpes, rótulos heurísticos.
- style_windows.jsonl: blocos fixos de 15 s, não sobrepostos; timestamps indicam início da legenda, não duração da fala. Rótulos multilabel. `other` não significa necessariamente off-topic.
- glossary.json: dados originais dos 32 personagens, regras curadas e aliases candidatos. Nicknames originais não são automaticamente aplicados.
- corrections.jsonl: auditoria de cada substituição.
- manifest.csv: contagens por partida.
- process_corpus.py: script reproduzível.

Os candidatos são menções textuais, não eventos observados. Não usar como ground truth de execução de golpes. A divisão por partida é provisória (24 treino, 3 validação, 3 teste); para avaliação de generalização por torneio, reagrupar por vídeo/evento original. Para geração sintética, recuperar apenas janelas train, por rótulo, e fornecer telemetria independente. Não treinar diretamente pares janela de estilo -> evento. Revisar erros ASR restantes e autorização de uso das transcrições. Os aliases são curados parcialmente, não exaustivos. A troca de personagem da partida 11 herda a estimativa anterior de 8:57 no vídeo original (8:46 relativo).
