#!/usr/bin/env python3
"""
Extrai a lista de golpes (normais, especiais, overdrives) de um personagem de
Guilty Gear -Strive- a partir do HTML do Dustloop, usando um LLM via
OpenRouter ou Anthropic com saída estruturada em JSON.

Uso:
    export OPENROUTER_API_KEY="sk-or-..."
    export ANTHROPIC_API_KEY="sk-ant-..."

    # 1) Usando um HTML local (recomendado, evita bater no site):
    python extract_ggst_moves.py "Sol Badguy" --html Sol.html

    # 2) Baixando a página (uma requisição só, com cache em ./cache):
    python extract_ggst_moves.py Unika

    # Opções úteis:
    python extract_ggst_moves.py Unika --provider anthropic --model claude-sonnet-5-5
    python extract_ggst_moves.py Unika --provider anthropic
    python extract_ggst_moves.py Sol --html Sol.html --dry-run   # só mostra o texto enviado

Dependências:
    pip install requests beautifulsoup4 json-repair
"""

import argparse
import json
import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import os

# Qualquer modelo do OpenRouter com suporte a tool calling serve
# (veja os slugs em https://openrouter.ai/models). Pode ser trocado via
# --model ou variavel de ambiente OPENROUTER_MODEL.
DEFAULT_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free")
DEFAULT_ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
BASE_URL = "https://www.dustloop.com/w/GGST/"
USER_AGENT = "ggst-moves-extractor/1.0 (uso pessoal; contato: seu-email@exemplo.com)"
CACHE_DIR = Path("cache")

# Seções da página que interessam (títulos <h2>).
WANTED_SECTIONS = {
    "Normal Moves": "normal",
    "Universal Mechanics": "universal",
    "Special Moves": "special",
    "Overdrives": "overdrive",
}

# --------------------------------------------------------------------------
# 1) Obter o HTML
# --------------------------------------------------------------------------


def page_slug(character: str) -> str:
    """'Sol Badguy' -> 'Sol_Badguy' (formato das URLs do wiki)."""
    return re.sub(r"\s+", "_", character.strip())


def load_html(character: str, html_path: str | None, force_download: bool) -> str:
    if html_path:
        return Path(html_path).read_text(encoding="utf-8", errors="ignore")

    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"{page_slug(character)}.html"
    if cache_file.exists() and not force_download:
        return cache_file.read_text(encoding="utf-8", errors="ignore")

    url = BASE_URL + page_slug(character)
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    if resp.status_code != 200:
        sys.exit(
            f"Falha ao baixar {url} (HTTP {resp.status_code}). "
            "Salve a página pelo navegador e use --html."
        )
    cache_file.write_text(resp.text, encoding="utf-8")
    return resp.text


# --------------------------------------------------------------------------
# 2) Reduzir o HTML (674 KB -> poucos KB de texto útil)
# --------------------------------------------------------------------------


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _header_label(div) -> str:
    """Texto do cabeçalho sem o tooltip explicativo."""
    for tip in div.select(".tooltiptext"):
        tip.decompose()
    return _clean(div.get_text(" ", strip=True))


def _frame_data(info) -> list[dict]:
    """Lê a grade de frame data como lista de {coluna: valor}.
    Alguns golpes têm mais de uma linha (ex.: várias versões/hits)."""
    results = []
    for grid in info.select(".frameDataGrid"):
        header = grid.select_one(".frameDataGridHeader")
        if not header:
            continue
        labels = [_header_label(d) for d in header.find_all("div", recursive=False)]
        for row in grid.select(".frameDataGridRow"):
            values = [_clean(d.get_text(" ", strip=True)) for d in row.find_all("div", recursive=False)]
            if len(values) == len(labels):
                results.append({k: v for k, v in zip(labels, values) if v})
    return results


def condense(html: str) -> tuple[str, list[str]]:
    """Devolve (nome_da_pagina, blocos) com um bloco de texto por golpe."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.find("h1")
    page_name = _clean(title.get_text()) if title else "?"

    blocks: list[str] = []
    for h2 in soup.find_all("h2"):
        section_title = _clean(h2.get_text())
        category = WANTED_SECTIONS.get(section_title)
        if not category:
            continue
        section = h2.find_parent("section")
        if not section:
            continue
        for sub in section.find_all("section", class_="citizen-section"):
            h3 = sub.find("h3")
            body = sub.find("div", class_="citizen-section-body")
            if not h3 or not body:
                continue

            lines = [f"CATEGORY: {category}", f"MOVE HEADING: {_clean(h3.get_text())}"]

            badges = [_clean(b.get_text(" ", strip=True)) for b in body.select(".input-badge")]
            if badges:
                lines.append("INPUT BADGES: " + " | ".join(badges))

            cap = body.select_one(".attack-gallery .thumbcaption")
            if cap:
                lines.append("NICKNAME/CAPTION: " + _clean(cap.get_text()))

            info = body.select_one(".attack-info")
            if info:
                for i, fd in enumerate(_frame_data(info), 1):
                    lines.append(f"FRAME DATA {i}: " + json.dumps(fd, ensure_ascii=False))
                for tip in info.select(".tooltiptext"):
                    tip.decompose()
                # Descrição curta (primeiros parágrafos), sem repetir a tabela.
                desc = _clean(" ".join(p.get_text(" ", strip=True) for p in info.find_all("p")[:2]))
                if desc:
                    lines.append("DESCRIPTION: " + desc[:250])

            blocks.append("\n".join(lines))

    return page_name, blocks


# --------------------------------------------------------------------------
# 3) Chamada ao LLM com saída estruturada (tool use forçado)
# --------------------------------------------------------------------------

MOVE_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Nome do golpe (ex.: 'Gun Flame', 'c.S')."},
        "category": {"type": "string", "enum": ["normal", "universal", "special", "overdrive"]},
        "input": {
            "type": "string",
            "description": (
                "Input em notação numpad (ex.: '236P', 'c.S', '623H', 'j.D'). "
                "Para normais sem badge, use o próprio título (5P, 2K, 6H, j.S...). "
                "Se houver mais de uma versão, junte com ' / '."
            ),
        },
        "nickname": {"type": ["string", "null"]},
        "notes": {"type": ["string", "null"], "description": "Condições: Air OK, Hold OK, follow-up, etc."},
        "frame_data": {
            "type": ["object", "null"],
            "properties": {
                "damage": {"type": ["string", "null"]},
                "guard": {"type": ["string", "null"]},
                "startup": {"type": ["string", "null"]},
                "active": {"type": ["string", "null"]},
                "recovery": {"type": ["string", "null"]},
                "on_block": {"type": ["string", "null"]},
                "on_hit": {"type": ["string", "null"]},
                "invuln": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        },
    },
    "required": ["name", "category", "input"],
    "additionalProperties": False,
}

TOOL_NAME = "save_character_moves"

TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Salva a lista estruturada de golpes do personagem.",
        "parameters": {
            "type": "object",
            "properties": {
                "character": {"type": "string"},
                "moves": {"type": "array", "items": MOVE_SCHEMA},
            },
            "required": ["character", "moves"],
            "additionalProperties": False,
        },
    },
}

SYSTEM_PROMPT = """\
Você extrai dados de golpes de Guilty Gear -Strive- a partir de texto condensado \
de uma página do Dustloop. Regras:
- Inclua TODOS os golpes das categorias presentes (normal, universal, special, overdrive), na ordem da página.
- Use notação numpad. Botões: P, K, S, H, D. Prefixos: c. (perto), f. (longe), j. (no ar).
- Para normais, o input é o título do golpe (não há INPUT BADGES).
- Para especiais/overdrives, use o INPUT BADGES; ponha detalhes como "(Air OK)", "(Hold OK)" ou "após X acertar" em notes.
- Use APENAS informação presente no texto. Se um campo não existe, use null. Não invente valores.
- Copie números de frame data exatamente como aparecem (strings, ex.: "+3", "7", "4(11)").
- Mantenha notes e nickname curtos (max. 100 caracteres) e NUNCA use aspas duplas dentro de strings.
- Responda chamando a ferramenta save_character_moves."""


def parse_json(raw: str):
    """json.loads com fallback para json-repair (se instalado)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            from json_repair import repair_json  # pip install json-repair
        except ImportError:
            raise
        fixed = repair_json(raw, return_objects=True)
        if not fixed:
            raise
        return fixed


def _call_openrouter(text: str, character: str, model: str, expected: int) -> list[dict]:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Defina a variavel de ambiente OPENROUTER_API_KEY.")

    payload = {
        "model": model,
        "max_tokens": 4000,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Personagem: {character}\n"
                    f"Abaixo ha exatamente {expected} golpe(s). Retorne exatamente {expected} item(ns) em moves.\n\n"
                    f"<page>\n{text}\n</page>"
                ),
            },
        ],
        "tools": [TOOL],
        "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
        # Roteia so para provedores que suportam de fato tools/tool_choice.
        "provider": {"require_parameters": True},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.environ.get("OPENROUTER_REFERER", "http://localhost"),
        "X-Title": "ggst-moves-extractor",
    }

    resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=300)
    try:
        data = resp.json()
    except ValueError:
        raise RuntimeError(f"resposta invalida (HTTP {resp.status_code}): {resp.text[:200]}")
    if resp.status_code != 200 or "error" in data:
        raise RuntimeError(f"erro do OpenRouter (HTTP {resp.status_code}): {json.dumps(data.get('error', data))[:300]}")

    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError("resposta truncada (max_tokens)")

    message = choice["message"]
    raw = None
    for call in message.get("tool_calls") or []:
        if call["function"]["name"] == TOOL_NAME:
            raw = call["function"]["arguments"]
            break
    if raw is None:  # fallback: JSON no texto
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", (message.get("content") or "").strip())

    try:
        parsed = parse_json(raw)
    except json.JSONDecodeError as e:
        # Guarda a resposta crua para depuracao.
        Path("last_bad_response.txt").write_text(raw or "", encoding="utf-8")
        raise RuntimeError(f"JSON invalido ({e}); resposta crua salva em last_bad_response.txt")

    moves = parsed.get("moves") if isinstance(parsed, dict) else parsed
    if not isinstance(moves, list) or not moves:
        raise RuntimeError("JSON sem a lista 'moves'")
    return moves


def _call_anthropic(text: str, character: str, model: str, expected: int) -> list[dict]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("Defina a variavel de ambiente ANTHROPIC_API_KEY.")

    tool = TOOL["function"]
    payload = {
        "model": model,
        "max_tokens": 4000,
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Personagem: {character}\n"
                    f"Abaixo ha exatamente {expected} golpe(s). Retorne exatamente {expected} item(ns) em moves.\n\n"
                    f"<page>\n{text}\n</page>"
                ),
            }
        ],
        "tools": [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool["parameters"],
            }
        ],
        "tool_choice": {"type": "auto"},
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "Content-Type": "application/json",
    }

    resp = requests.post(ANTHROPIC_URL, headers=headers, json=payload, timeout=300)
    try:
        data = resp.json()
    except ValueError:
        raise RuntimeError(f"resposta invalida do Anthropic (HTTP {resp.status_code}): {resp.text[:200]}")
    if resp.status_code != 200 or "error" in data:
        raise RuntimeError(
            f"erro do Anthropic (HTTP {resp.status_code}): "
            f"{json.dumps(data.get('error', data))[:300]}"
        )
    if data.get("stop_reason") == "max_tokens":
        raise RuntimeError("resposta truncada (max_tokens)")

    tool_use = next(
        (
            block
            for block in data.get("content", [])
            if block.get("type") == "tool_use" and block.get("name") == TOOL_NAME
        ),
        None,
    )
    if tool_use is None:
        raise RuntimeError(f"resposta do Anthropic sem chamada da ferramenta {TOOL_NAME}")

    parsed = tool_use.get("input")
    moves = parsed.get("moves") if isinstance(parsed, dict) else None
    if not isinstance(moves, list) or not moves:
        raise RuntimeError("JSON sem a lista 'moves'")
    return moves


def _call_llm(text: str, character: str, model: str, expected: int, provider: str) -> list[dict]:
    if provider == "anthropic":
        return _call_anthropic(text, character, model, expected)
    return _call_openrouter(text, character, model, expected)


def extract_chunk(
    text: str,
    character: str,
    model: str,
    expected: int,
    retries: int = 3,
    provider: str = "openrouter",
) -> list[dict]:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            moves = _call_llm(text, character, model, expected, provider)
            if len(moves) != expected:
                print(f"  aviso: esperado {expected} golpe(s), modelo retornou {len(moves)}", file=sys.stderr)
            return moves
        except RuntimeError as e:
            last_err = e
            print(f"  tentativa {attempt}/{retries} falhou: {e}", file=sys.stderr)
    sys.exit(f"Lote falhou apos {retries} tentativas: {last_err}\nTente outro modelo (--model) ou um lote menor (--chunk-size 1).")


# --------------------------------------------------------------------------
# 4) CLI
# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description="Extrai golpes de GGST (Dustloop) em JSON via LLM.")
    ap.add_argument("--character", help="Nome do personagem, como na URL do wiki (ex.: 'Sol Badguy', Unika)")
    ap.add_argument("--html", help="Caminho de um HTML local (evita download)")
    ap.add_argument("--refresh", action="store_true", help="Ignora o cache e baixa de novo")
    ap.add_argument(
        "--provider",
        choices=["openrouter", "anthropic"],
        default=os.environ.get("LLM_PROVIDER", "openrouter"),
        help="Provedor LLM (tambem configuravel com LLM_PROVIDER)",
    )
    ap.add_argument("--model", help="Modelo a usar (padrao especifico do provedor)")
    ap.add_argument(
        "--out",
        help="Arquivo de saída ou diretório para salvar um JSON por personagem (padrão: ggst_rag)",
    )
    ap.add_argument("--chunk-size", type=int, default=4, help="Golpes por chamada ao LLM (menor = JSON mais confiavel)")
    ap.add_argument("--dry-run", action="store_true", help="Só mostra o texto condensado, sem chamar o LLM")
    args = ap.parse_args()
    model = args.model or (
        DEFAULT_ANTHROPIC_MODEL if args.provider == "anthropic" else DEFAULT_MODEL
    )
    out_arg = Path(args.out) if args.out else None
    if out_arg is None:
        output_dir = Path("ggst_rag")
    elif out_arg.is_dir() or not out_arg.suffix:
        output_dir = out_arg
    else:
        output_dir = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    characters = [
        "Sol_Badguy",
        "Ky_Kiske",
        "May",
        "Axl_Low",
        "Chipp_Zanuff",
        "Potemkin",
        "Faust",
        "Millia_Rage",
        "Zato-1",
        "Ramlethal_Valentine",
        "Leo_Whitefang",
        "Nagoriyuki",
        "Giovanna",
        "Anji_Mito",
        "I-No",
        "Goldlewis_Dickinson",
        "Jack-O'",
        "Happy_Chaos",
        "Baiken",
        "Testament",
        "Bridget",
        "Sin_Kiske",
        "Bedman",
        "Asuka R#",
        "Johnny",
        "Elphelt_Valentine",
        "A.B.A",
        "Slayer",
        "Dizzy",
        "Venom",
        "Unika",
        "Lucy",
        "Ragna"
    ]


    for character in characters:
        filename = f"{page_slug(character).lower()}.json"
        out = out_arg if output_dir is None else output_dir / filename
        if out.exists():
            print(f"\nJSON ja existe em {out}; pulando {character}.", file=sys.stderr)
            continue

        print(f"\nExtraindo golpes de {character}...", file=sys.stderr)
        html = load_html(character, args.html, args.refresh)
        _, blocks = condense(html)
        text_all = "\n\n".join(blocks)
        print(f"HTML: {len(html):,} chars -> {len(blocks)} golpes, {len(text_all):,} chars de texto", file=sys.stderr)

        if args.dry_run:
            print(text_all)
            return

        moves: list[dict] = []
        n = max(1, args.chunk_size)
        for i in range(0, len(blocks), n):
            batch = blocks[i : i + n]
            print(f"Lote {i // n + 1}/{-(-len(blocks) // n)} ({len(batch)} golpes)...", file=sys.stderr)
            moves.extend(
                extract_chunk(
                    "\n\n".join(batch),
                    character,
                    model,
                    len(batch),
                    provider=args.provider,
                )
            )

        data = {"character": character, "moves": moves}
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        counts: dict[str, int] = {}
        for m in data["moves"]:
            counts[m["category"]] = counts.get(m["category"], 0) + 1
        print(f"Salvo em {out} | {counts}", file=sys.stderr)


if __name__ == "__main__":
    main()
