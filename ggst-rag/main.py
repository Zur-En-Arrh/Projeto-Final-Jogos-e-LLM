#!/usr/bin/env python3
"""
Descreve as ações de um jogador de Guilty Gear -Strive- a partir de um log de
captura de inputs, usando o RAG (JSON de golpes) do personagem e um LLM via
OpenRouter.

Fluxo:
  1. Lê o log da partida (<match>.jsonl) e descobre o personagem do slot (p1 por padrão).
  2. Carrega o RAG do personagem (gerado por extract_ggst_moves.py, ex.: leo_whitefang.json).
  3. Converte os eventos press/release numa linha do tempo compacta (estado "held" por frame).
  4. Envia RAG + linha do tempo + regras de interpretação ao LLM e salva a descrição.

Uso:
    export OPENROUTER_API_KEY="sk-or-..."

    python main.py match_001_leo-ky --data-dir ./capturas
    python main.py capturas/match_001_leo-ky.jsonl --rag rag/leo_whitefang.json
    python main.py match_001_leo-ky --dry-run        # mostra o prompt sem chamar a API

Arquivos esperados (no --data-dir), para o prefixo "match_001_leo-ky" e slot p1:
    match_001_leo-ky.jsonl                  (fonte principal: eventos + frame + personagens)
    match_001_leo-ky_p1_metadata.json       (opcional; usado se o .jsonl não existir)
    match_001_leo-ky_p1_events.csv          (opcional; fallback se o .jsonl não existir)

Dependências:
    pip install requests
"""

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
import sys
import anthropic
from dotenv import load_dotenv
load_dotenv()

import requests

from extract_ggst_moves import _call_anthropic

DEFAULT_ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MODEL = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-4.5")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

FPS = 60  # taxa de quadros do jogo (o log amostra a 250 Hz, mas os eventos trazem o frame a 60 fps)
INPUT_ORDER = ["UP", "DOWN", "LEFT", "RIGHT", "P", "K", "S", "HS", "D", "DASH", "FD", "RC"]

# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

# Regras de interpretação (edite aqui para ajustar o comportamento do LLM).
RULES = [
    "Ignorar os botões repetidos no começo e no fim do log. Eles são navegações de menu "
    "antes do jogo começar (e depois que termina). Comece a descrição no primeiro input de jogo real.",
    "Combinações de botões como S+D ou HS+D configuram Burst.",
    "Combinações de botões como P+D ou K+D configuram Deflect Shield (DS).",
    "Diagonal pra cima + dash é air dash.",
    "Direções retas (LEFT ou RIGHT) + dash simultaneamente é dash. Isso também serve para DASH sem direção, que no caso sempre serão dashes para frente",
    "Dash e, após um tempo, uma direção reta (LEFT ou RIGHT) é candidato a dashblock.",
    "Nos comandos do RAG, anotações como uma direção em colchetes, por exemplo [2] ou [4], implicam "
    "direção segurada (para movimentos de charge): o jogador precisa manter essa direção pelo "
    "tempo de carga antes de completar o comando. Use as durações (em frames) do log para verificar."
    "Essas direções podem variar entre Baixo, Diagonal Baixo, bem como soltar elas para cima ou para frente logo em seguida, como cima ou diagonal cima, podem indicar que o jogador está tentando fazer um especial de charge."
    "Perceba isso pelo tempo que o jogador mantém a direção segurada, e se ele solta ela antes de completar o comando, ou se ele mantém ela até completar o comando.",
    "Botões de ataque segurados significam outra coisa. Leia nas especificações de especiais e "
    "golpes do RAG (campos input e notes) o que isso significa, caso a caso.",
]


NARRATIVE_TASK = "Conte a partida em forma de narrativa, seguindo as regras e o formato do sistema."

def build_narrative_system() -> str:
    rules = "\n".join(f"{i}. {r}" for i, r in enumerate(RULES, 1))
    return NARRATIVE_SYSTEM_PROMPT_TEMPLATE.format(rules=rules)

def build_narrative_user(user_base: str, actions_md: str | None) -> str:
    # user_base = o mesmo user prompt da etapa 1 (contexto + <rag> + <input_log>)
    extra = f"\n\n<acoes_identificadas>\n{actions_md}\n</acoes_identificadas>" if actions_md else ""
    return user_base.replace(
        "Descreva as ações do jogador seguindo as regras e o formato do sistema.", ""
    ) + extra + f"\n\n{NARRATIVE_TASK}"


NARRATIVE_SYSTEM_PROMPT_TEMPLATE = """\
Você é um comentarista e analista de Guilty Gear -Strive-. Sua tarefa é CONTAR A PARTIDA do ponto de vista do jogador analisado,
em forma de narrativa, a partir dos inputs dele. Você recebe:
(1) o RAG com os golpes do personagem dele (nome, input em numpad, notas, frame data);
(2) o log cru de inputs desse jogador (estado "held" por frame, 60 fps);
(3) opcionalmente, uma lista de ações já identificadas por uma análise anterior. Use-a como apoio, mas o log cru manda em caso de conflito.
Você NÃO tem acesso a vídeo, vida, dano nem aos inputs do oponente.

## Formato do log
Cada linha: f<frame> (+<N>f) t<s>s | <mudanças> | held=<tudo pressionado depois da mudança>.
+X = pressionou; -X(Nf) = soltou após N frames. Direções são ABSOLUTAS (UP, DOWN, LEFT, RIGHT).
Botões: P, K, S, HS (= H no RAG), D, DASH, FD (Faultless Defense), RC (Roman Cancel).
Converta as direções para numpad relativo ao lado do personagem (informado na mensagem do usuário). O lado pode trocar
durante a partida; se não for possível saber, não afirme a direção e indique a incerteza.

## Regras de interpretação (obrigatórias)
{rules}

## Como ler o que aconteceu (induza, mas com critério)
- Combo ou sequência de pressão: ataques encadeados com intervalo curto entre os botões (em geral até ~20 frames) formam uma sequência.
  Use o frame data e as notas do RAG para julgar se o encadeamento é plausível (cancel, gatling, followup, special cancel).
  Uma pausa longa (acima de ~40 frames) encerra a sequência.
- Combo vs. blockstring: pelos inputs você não sabe se o golpe acertou ou foi bloqueado. Diga "provável combo" ou "provável pressão"
  conforme o contexto (finalizador forte no fim, Roman Cancel no meio, knockdown seguido de aproximação, etc.) e nunca afirme dano ou resultado.
- Defesa: direção "para trás" segurada sem atacar por vários frames (4 em pé, 1 agachado) sugere bloqueio; FD indica defesa ativa;
  Deflect Shield (DS) e Burst (regras 2 e 3) indicam reação a pressão ou a combo do oponente. Um backdash ou um recuo repentino sugere que o jogador estava sob pressão.
- Movimentação: andar, dash, backdash, pulo (UP e diagonais), air dash (regras 4 a 6), agachar. Observe o ritmo: dashes repetidos com a
  aproximação sugerem tentativa de abrir espaço; pulos seguidos de ataque aéreo (j.) sugerem ataque aéreo (jump-in) ou anti-aéreo do oponente.
- Roman Cancel (RC): geralmente estende um combo, ou salva uma jogada. Veja o que vem antes e depois.
- Charge e botões segurados: use as regras 7 e 8 e as notas do RAG.
- Lacunas: o jogador faz pausas sem inputs (leitura do jogo, observando o oponente). Descreva como "momento de neutro/observação" quando fizer sentido.
- Oponente: só dá para inferi-lo pelas reações do jogador (ex.: burst logo após uma sequência longa de defesa). Marque essas leituras como suposições.

## Regras de honestidade
- Diferencie o OBSERVADO (inputs) do INFERIDO. Use "provavelmente", "sugere", "parece" nas inferências. Nada de números de dano, vida, vencedor ou rounds.
- Não invente golpes fora do RAG. Se não identificar, descreva a ação de forma genérica ("uma sequência rápida de três ataques").
- Se uma inferência depende do lado do personagem e você não sabe, diga isso.

## Formato da resposta (Markdown, em português, 3ª pessoa, passado)
Comece com uma linha: o que foi descartado como menu no início e no fim, e o intervalo de jogo considerado.

### Resumo
2 a 3 frases sobre o jeito da partida (agressivo/defensivo, ritmo, destaques).

### Narrativa
Divida em fases (de 6 a 12 para uma partida de ~100 s). Cada fase:
**Fase N, <título curto> (t=<início>s a <fim>s)**
Um parágrafo narrativo: o que o jogador fez, com golpes pelo nome do RAG e numpad entre parênteses na primeira menção, o que provavelmente
estava acontecendo (pressão, defesa, reset de neutro) e como o jogador reagiu. Cite o tempo (t=...) nos momentos importantes.

### Momentos-chave
3 a 6 itens com tempo: combos prováveis, defesas relevantes, Burst/DS/RC/FD, movimentações incomuns.

### Padrões e estilo
Tendências do jogador (golpes e opções que mais usou, uso de dash/air dash, defesa vs. ataque) e uma ou duas observações para ele melhorar.

### Incertezas
O que não dá para saber pelos inputs (lado do personagem, hit ou block, intenção).
"""

SYSTEM_PROMPT_TEMPLATE = """\
Você é um analista de Guilty Gear -Strive-. Você recebe:
(1) o RAG com a lista de golpes do personagem jogado (JSON: nome, categoria, input em notação numpad, notas e frame data);
(2) o log cru de inputs de UM jogador, vindo de um controle arcade.
Sua tarefa é descrever, em ordem cronológica, as ações que o jogador executou.

## Formato do log
Cada linha representa uma mudança de estado:
  f<frame> (+<N>f) t<segundos>s | <mudanças> | held=<tudo que está pressionado depois da mudança>
- f<frame>: frame do jogo (60 fps). (+<N>f): frames desde a linha anterior.
- +X = X foi pressionado. -X(Nf) = X foi solto depois de N frames pressionado.
- Direções são ABSOLUTAS na tela: UP, DOWN, LEFT, RIGHT.
- Botões: P, K, S, HS, D, além de DASH (botão dedicado de dash), FD (Faultless Defense) e RC (Roman Cancel), também dedicados.
- HS no log equivale a H na notação do RAG (Heavy Slash).
- Linhas com vários itens em "held" são combinações simultâneas (ou quase: botões pressionados com poucos frames de diferença contam como combinação).

## Direção e lado do personagem
O RAG usa notação numpad relativa ao lado do personagem (6 = para frente, 4 = para trás, 8 = pulo, 2 = agachado).
O log usa LEFT/RIGHT absolutos. O lado inicial do jogador é informado na mensagem do usuário e pode mudar durante a partida
(cruzamentos, arremessos, canto). Ajuste o lado se o contexto indicar troca; quando não for possível saber, escreva a
direção absoluta (ex.: "RIGHT") e marque confiança baixa.

## Regras de interpretação (obrigatórias)
{rules}

## Como identificar golpes
- Case os inputs com o campo "input" do RAG (notação numpad; P, K, S, H, D) e use o "name" do golpe. Não invente golpes que não estejam no RAG.
- Um normal é um botão de ataque sem movimento especial (considere a direção segurada: 5=neutro, 2=agachado, 6=command normal, j.=no ar).
- Use "notes" e "frame_data" do RAG para decidir entre candidatos (ex.: versão aérea, versão segurada, follow-ups).
- Se a sequência não casar com nenhum golpe do RAG, descreva os inputs crus e marque como "não identificado".
- Pule/UP, agachar/DOWN, andar e dashes entram na descrição (resuma movimentos contínuos em uma linha só).

## Formato da resposta (Markdown, em português)
Comece com UMA linha dizendo o que foi descartado como menu (início/fim) e o intervalo de tempo considerado como jogo.
Depois:

### Linha do tempo
Uma linha por ação, no formato:
- [t=<s>s f<frame>] <ação> — numpad: <input> — golpe: <nome no RAG ou "não identificado"> — confiança: <alta|média|baixa> (<observação curta, se necessário>)

### Resumo
Poucos tópicos: golpes/ações mais usados, padrões (pressão, anti-air, uso de dash/air dash, burst, DS, RC, FD), e pontos de incerteza.
"""


def build_system_prompt() -> str:
    rules = "\n".join(f"{i}. {r}" for i, r in enumerate(RULES, 1))
    return SYSTEM_PROMPT_TEMPLATE.format(rules=rules)


# --------------------------------------------------------------------------
# Leitura do log
# --------------------------------------------------------------------------


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_paths(match_arg: str, data_dir: Path, slot: str) -> dict:
    p = Path(match_arg)
    if p.suffix == ".jsonl":
        jsonl = p if p.exists() else data_dir / p.name
    else:
        jsonl = data_dir / f"{match_arg}.jsonl"
    stem = jsonl.stem
    base = jsonl.parent
    return {
        "stem": stem,
        "jsonl": jsonl,
        "metadata": base / f"{stem}_{slot}_metadata.json",
        "events_csv": base / f"{stem}_{slot}_events.csv",
    }


def load_from_jsonl(path: Path, slot: str) -> dict:
    meta, end, events = None, None, []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            kind = rec.get("type")
            if kind == "meta":
                meta = rec
            elif kind == "end":
                end = rec
            elif kind == "event" and rec.get("player") == slot:
                events.append(
                    {"t": rec["t"], "frame": rec["frame"], "event": rec["event"], "input": rec["input"]}
                )
    if meta is None:
        sys.exit(f"{path}: linha 'meta' não encontrada.")
    players = meta.get("players", {})
    if slot not in players:
        sys.exit(f"Slot '{slot}' não existe no log (slots: {', '.join(players) or 'nenhum'}).")
    other = [s for s in players if s != slot]
    return {
        "match_id": meta.get("match_id"),
        "started_at": meta.get("started_at"),
        "character": players[slot].get("character"),
        "opponent": players[other[0]].get("character") if other else None,
        "events": events,
        "end": end,
    }


def load_from_csv(paths: dict, slot: str) -> dict:
    """Fallback: events.csv + metadata.json (o frame é calculado a partir do tempo)."""
    if not paths["events_csv"].exists() or not paths["metadata"].exists():
        sys.exit(
            f"Não encontrei {paths['jsonl']} nem o par {paths['events_csv'].name} + {paths['metadata'].name}."
        )
    meta = _read_json(paths["metadata"])
    events = []
    with paths["events_csv"].open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            t = float(row["time_s"])
            events.append({"t": t, "frame": int(t * FPS), "event": row["event"], "input": row["input"]})
    last_t = events[-1]["t"] if events else 0.0
    return {
        "match_id": meta.get("match_id"),
        "started_at": meta.get("started_at"),
        "character": meta.get("player_character"),
        "opponent": meta.get("opponent_character"),
        "events": events,
        "end": {"t": last_t, "frame": int(last_t * FPS)},
        "character_changes": meta.get("character_changes") or [],
    }


def load_match(paths: dict, slot: str) -> dict:
    if paths["jsonl"].exists():
        data = load_from_jsonl(paths["jsonl"], slot)
        data["character_changes"] = []
        if paths["metadata"].exists():
            md = _read_json(paths["metadata"])
            data["character_changes"] = md.get("character_changes") or []
            # O metadata é por sessão; se divergir do .jsonl, avisa.
            if md.get("player_character") and md["player_character"] != data["character"]:
                print(
                    f"Aviso: personagem do metadata ({md['player_character']}) difere do .jsonl "
                    f"({data['character']}). Usando o do .jsonl.",
                    file=sys.stderr,
                )
        return data
    return load_from_csv(paths, slot)


# --------------------------------------------------------------------------
# Linha do tempo compacta
# --------------------------------------------------------------------------


def _order(name: str) -> int:
    return INPUT_ORDER.index(name) if name in INPUT_ORDER else len(INPUT_ORDER)


def build_timeline(events: list[dict], end: dict | None) -> list[str]:
    """Agrupa eventos do mesmo frame e mostra o estado 'held' depois de cada mudança.
    Não interpreta nada: só reformata o log para o LLM."""
    groups: list[list[dict]] = []
    for e in events:
        if groups and groups[-1][0]["frame"] == e["frame"]:
            groups[-1].append(e)
        else:
            groups.append([e])

    held: dict[str, int] = {}
    lines: list[str] = []
    prev_frame = None
    for g in groups:
        frame, t = g[0]["frame"], g[0]["t"]
        changes = []
        for e in g:
            name = e["input"]
            if e["event"] == "press":
                held[name] = frame
                changes.append(f"+{name}")
            else:
                pressed_at = held.pop(name, None)
                changes.append(f"-{name}({frame - pressed_at}f)" if pressed_at is not None else f"-{name}(?)")
        delta = "+0f" if prev_frame is None else f"+{frame - prev_frame}f"
        held_str = "+".join(sorted(held, key=_order)) or "-"
        lines.append(f"f{frame} ({delta}) t{t:.3f}s | {' '.join(changes)} | held={held_str}")
        prev_frame = frame

    if end:
        still = "+".join(sorted(held, key=_order)) or "nada"
        lines.append(f"END f{end['frame']} t{end['t']:.3f}s | ainda pressionado: {still}")
    return lines


# --------------------------------------------------------------------------
# RAG
# --------------------------------------------------------------------------


def rag_candidates(character: str, rag_dir: Path) -> list[Path]:
    """Nomes de arquivo gerados por extract_ggst_moves.py ('Leo Whitefang' -> leo_whitefang.json)."""
    names = []
    for n in (
        re.sub(r"\s+", "_", character.strip()).lower(),  # mesmo padrão do extrator
        re.sub(r"[^a-z0-9]+", "_", character.lower()).strip("_"),  # versão "limpa"
    ):
        if n and n not in names:
            names.append(n)
    dirs = [rag_dir, Path("."), Path(__file__).resolve().parent]
    out: list[Path] = []
    for d in dirs:
        for n in names:
            p = d / f"{n}.json"
            if p not in out:
                out.append(p)
    return out


def load_rag(character: str, rag_arg: str | None, rag_dir: Path) -> tuple[dict, Path]:
    if rag_arg:
        path = Path(rag_arg)
        if not path.exists():
            sys.exit(f"RAG não encontrado: {path}")
    else:
        candidates = rag_candidates(character, rag_dir)
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            tried = "\n  ".join(str(p) for p in candidates)
            suggested = rag_dir / (re.sub(r"\s+", "_", character.strip()).lower() + ".json")
            sys.exit(
                f"RAG de '{character}' não encontrado. Procurei em:\n  {tried}\n"
                f"Gere com: python extract_ggst_moves.py \"{character}\" --html <pagina.html> "
                f"--out {suggested}"
            )
    rag = _read_json(path)
    if isinstance(rag, list):
        rag = {"character": character, "moves": rag}
    if not isinstance(rag, dict) or not isinstance(rag.get("moves"), list):
        sys.exit(f"{path}: formato inesperado (esperava {{'character':..., 'moves':[...]}}).")

    norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    if rag.get("character") and norm(rag["character"]) != norm(character):
        print(
            f"Aviso: o RAG é de '{rag['character']}', mas o jogador usa '{character}'.",
            file=sys.stderr,
        )
    return rag, path


def slim(obj):
    """Remove campos vazios para economizar tokens."""
    if isinstance(obj, dict):
        out = {k: slim(v) for k, v in obj.items()}
        return {k: v for k, v in out.items() if v not in (None, "", [], {})}
    if isinstance(obj, list):
        return [slim(v) for v in obj]
    return obj


# --------------------------------------------------------------------------
# LLM (OpenRouter)
# --------------------------------------------------------------------------


def build_user_prompt(data: dict, slot: str, side: str, rag: dict, timeline: list[str]) -> str:
    forward = "RIGHT" if side == "left" else "LEFT"
    end = data.get("end") or {}
    rag_json = json.dumps(slim(rag), ensure_ascii=False, separators=(",", ":"))
    return (
        f"Partida {data.get('match_id')} | jogador: {slot} ({data['character']}) "
        f"vs {data.get('opponent') or 'desconhecido'}\n"
        f"Início da captura: {data.get('started_at')}\n"
        f"Fim do log: frame {end.get('frame')} ({end.get('t')}s). Taxa: {FPS} fps.\n"
        f"Lado inicial assumido: personagem à {'esquerda' if side == 'left' else 'direita'} da tela, "
        f"virado para a {'direita' if side == 'left' else 'esquerda'} "
        f"(forward = {forward}; back = {'LEFT' if forward == 'RIGHT' else 'RIGHT'}).\n\n"
        f"<rag personagem=\"{data['character']}\">\n{rag_json}\n</rag>\n\n"
        f"<input_log>\n" + "\n".join(timeline) + "\n</input_log>\n\n"
        f"Descreva as ações do jogador seguindo as regras e o formato do sistema."
    )

def call_llm(system: str, user: str, model: str, max_tokens: int, max_continuations: int = 3) -> str:
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": user}]
    full = ""

    for attempt in range(max_continuations + 1):
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            thinking={"type": "between_tools"},   # evita gastar o limite só com raciocínio
        ) as stream:
            final = stream.get_final_message()

        part = "".join(b.text for b in final.content if b.type == "text")
        print(
            f"[tentativa {attempt + 1}] stop={final.stop_reason} "
            f"blocos={[b.type for b in final.content]} "
            f"saída={final.usage.output_tokens} tokens, texto={len(part)} chars",
            file=sys.stderr,
        )
        full += part

        if final.stop_reason != "max_tokens":
            return full.strip()
        if not part.strip():
            sys.exit("O modelo gastou todo o limite sem produzir texto (provável raciocínio). "
                     "Reduza o log (veja abaixo) ou troque de modelo.")

        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": full},
            {"role": "user", "content": "Continue exatamente de onde parou, sem repetir nada e mantendo o mesmo formato."},
        ]

    print("Aviso: resposta ainda incompleta após as continuações.", file=sys.stderr)
    return full.strip()

# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description="Descreve as ações de um jogador de GGST a partir do log de inputs.")
    ap.add_argument("match", help="Prefixo da partida (ex.: match_001_leo-ky) ou caminho do .jsonl")
    ap.add_argument("--slot", default="p1", help="Slot do jogador (padrão: p1)")
    ap.add_argument("--data-dir", default=".", help="Pasta com os arquivos da captura (padrão: .)")
    ap.add_argument("--rag", help="Caminho do JSON de golpes (padrão: <rag-dir>/<personagem>.json)")
    ap.add_argument("--rag-dir", default="rag", help="Pasta dos RAGs (padrão: ./rag; também procura em . e ao lado do script)")
    ap.add_argument("--side", choices=["left", "right"], help="Lado inicial do jogador (padrão: p1=left, p2=right)")
    ap.add_argument("--model", default=DEFAULT_ANTHROPIC_MODEL)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--out", help="Arquivo de saída (padrão: <partida>_<slot>_description.md)")
    ap.add_argument("--dry-run", action="store_true", help="Mostra o prompt montado, sem chamar a API")
    ap.add_argument("--narrate", action="store_true", help="Gera também a narrativa da partida (etapa 2)")

    args = ap.parse_args()

    paths = resolve_paths(args.match, Path(args.data_dir), args.slot)
    data = load_match(paths, args.slot)

    character = data["character"]
    if not character:
        sys.exit(f"Personagem do slot {args.slot} não encontrado no log.")
    if data.get("character_changes"):
        print(
            "Aviso: o metadata registra troca de personagem (character_changes); "
            f"esta versão usa só o personagem inicial ({character}).",
            file=sys.stderr,
        )

    rag, rag_path = load_rag(character, args.rag, Path(args.rag_dir))
    timeline = build_timeline(data["events"], data["end"])
    side = args.side or ("left" if args.slot == "p1" else "right")

    system = build_system_prompt()
    user = build_user_prompt(data, args.slot, side, rag, timeline)

    print(
        f"Jogador {args.slot}: {character} vs {data.get('opponent')} | "
        f"{len(data['events'])} eventos -> {len(timeline)} linhas | "
        f"RAG: {rag_path} ({len(rag['moves'])} golpes) | prompt: {len(system) + len(user):,} chars",
        file=sys.stderr,
    )

    if args.dry_run:
        print("=== SYSTEM ===\n" + system + "\n=== USER ===\n" + user)
        return

    text = call_llm(system, user, args.model, args.max_tokens)
    if not text.strip():
        sys.exit("Resposta vazia; nada foi salvo.")

    if args.narrate:
        nar = call_llm(build_narrative_system(), build_narrative_user(user, text), args.model, args.max_tokens)
        nar_out = Path(f"{paths['stem']}_{args.slot}_narrative.md")
        nar_out.write_text(nar + "\n", encoding="utf-8")
        print(nar)
    
    out = Path(args.out or f"{paths['stem']}_{args.slot}_description.md")
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nSalvo em {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
