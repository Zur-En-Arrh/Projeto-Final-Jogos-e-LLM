# GGST RAG

Ferramentas para extrair dados de golpes de Guilty Gear -Strive- de páginas do Dustloop e usar esses dados, junto com logs de partidas, para gerar descrições e narrativas por meio de um modelo de linguagem.

## Estrutura

- `main.py`: lê um log de partida, prepara o RAG do personagem e chama um provedor de LLM.
- `extract_ggst_moves.py`: coleta ou processa dados de movimentos e gera arquivos JSON de personagens.
- `dustloop_render.py`: utilitário de acesso/renderização de páginas.
- `ggst_rag/`: base JSON local de personagens.
- `match_*`: exemplos de logs, descrições e narrativas.

## Pré-requisitos

- Python 3.10 ou superior.
- Dependências principais: `requests`, `beautifulsoup4`, `anthropic`, `python-dotenv`.

```powershell
cd "C:\Users\11\Desktop\Jogos e LLM\ggst-rag"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install requests beautifulsoup4 anthropic python-dotenv
```

Configure as credenciais esperadas pelo provedor escolhido antes de executar os scripts:

```powershell
$env:OPENROUTER_API_KEY="..."
$env:ANTHROPIC_API_KEY="..."
$env:LLM_PROVIDER="openrouter"
```

Não registre chaves reais no código ou em arquivos versionados.

## Uso

Consulte as opções disponíveis:

```powershell
python main.py --help
python extract_ggst_moves.py --help
```

Exemplo de descrição a partir de um prefixo de partida:

```powershell
python main.py match_001_leo-ky --data-dir .
```

Os scripts aceitam caminhos e arquivos de entrada alternativos; consulte o `--help` de cada comando e os exemplos inclusos no diretório.

## Saídas

- JSONs de golpes em `ggst_rag/`.
- Descrições e narrativas Markdown geradas a partir dos logs.
- Resultados enviados aos serviços de LLM podem depender da disponibilidade e das regras do provedor escolhido.

## Observações

- O projeto depende de conteúdo externo e da estrutura das páginas consultadas.
- Logs e JSONs podem conter dados de partidas privadas; revise o conteúdo antes de publicar.
- Credenciais já presentes em arquivos locais ou históricos devem ser rotacionadas e removidas dos arquivos versionáveis.
