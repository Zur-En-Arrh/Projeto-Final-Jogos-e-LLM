"""Corta os arquivos de uma partida em um conjunto de arquivos por round.

Os arquivos contínuos da partida (match_004_sol-ky.jsonl e os CSVs por jogador) continuam sendo a fonte da
verdade; os cortes são gerados a partir dos marcadores de round (detectados pelo áudio) quando a partida fecha.

Saídas (ao lado dos arquivos originais), para cada round detectado com número N:
    match_004_sol-ky_roundN.jsonl                 eventos dos dois jogadores no intervalo do round
    match_004_sol-ky_p1_roundN_inputs.csv         (se o CSV por jogador estiver ligado)
    match_004_sol-ky_p1_roundN_events.csv
    match_004_sol-ky_rounds.json                  resumo: intervalos, rounds e arquivos gerados
Tempos "t" continuam relativos ao início da PARTIDA; o campo "tr" é relativo ao início do round.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROUND_FILE_SUFFIX = "_round"


def build_rounds(events: list[dict], match_end_t: float) -> list[dict]:
    """events: marcadores {"kind": "round_start"|"round_end", "t", "round", "fight_t"} (tempo da partida)."""
    starts = sorted((e for e in events if e["kind"] == "round_start"), key=lambda e: e["t"])
    ends = sorted(e["t"] for e in events if e["kind"] == "round_end")
    rounds: list[dict] = []
    seen: dict[int, int] = {}
    for i, s in enumerate(starts):
        nxt = starts[i + 1]["t"] if i + 1 < len(starts) else match_end_t
        end = min([t for t in ends if t > s["t"]] + [nxt])
        n = int(s.get("round") or (i + 1))
        seen[n] = seen.get(n, 0) + 1
        label = f"round{n}" if seen[n] == 1 else f"round{n}-{seen[n]}"
        rounds.append({"label": label, "round": n, "index": i + 1, "start": max(0.0, s["t"]),
                       "end": max(end, s["t"]), "fight_start": s.get("fight_t"), "conf": s.get("conf")})
    return rounds


def _slice_jsonl(src: Path, dst: Path, rnd: dict) -> int:
    start, end = rnd["start"], rnd["end"]
    held: dict[tuple[str, str], bool] = {}
    meta = None
    body: list[str] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        typ = obj.get("type")
        if typ == "meta":
            meta = obj
            continue
        t = obj.get("t")
        if t is None or typ == "end":
            continue
        if obj.get("type") == "event" and t < start:
            held[(obj["player"], obj["input"])] = obj["event"] == "press"
        if start <= t < end:
            obj["tr"] = round(t - start, 6)
            body.append(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
    head = dict(meta or {"type": "meta"})
    head["round"] = {k: rnd[k] for k in ("label", "round", "index", "start", "end", "fight_start")}
    head["parent_file"] = src.name
    head["held_at_start"] = sorted([p, i] for (p, i), on in held.items() if on)
    out = [json.dumps(head, ensure_ascii=False, separators=(",", ":"))] + body
    out.append(json.dumps({"type": "end", "t": round(end, 6), "tr": round(end - start, 6)}, separators=(",", ":")))
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return len(body)


def _slice_csv(src: Path, dst: Path, rnd: dict, column: str, scale: float) -> int:
    start, end = rnd["start"], rnd["end"]
    n = 0
    with src.open(newline="", encoding="utf-8") as fi, dst.open("w", newline="", encoding="utf-8") as fo:
        reader = csv.DictReader(fi)
        writer = csv.DictWriter(fo, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            t = float(row[column]) / scale
            if start <= t < end:
                writer.writerow(row)
                n += 1
    return n


def split_rounds(jsonl_path: Path, stem: str, events: list[dict], match_end_t: float,
                 slots: tuple[str, ...] = ("p1", "p2")) -> list[dict]:
    """Gera os arquivos por round. Retorna a lista de rounds (com os arquivos criados)."""
    rounds = build_rounds(events, match_end_t)
    if not rounds:
        return []
    folder = jsonl_path.parent
    for rnd in rounds:
        files = []
        dst = folder / f"{stem}{ROUND_FILE_SUFFIX}{rnd['label'][5:]}.jsonl"
        rnd["events"] = _slice_jsonl(jsonl_path, dst, rnd)
        files.append(dst.name)
        for slot in slots:
            inp = folder / f"{stem}_{slot}_inputs.csv"
            evt = folder / f"{stem}_{slot}_events.csv"
            if inp.exists():
                out = folder / f"{stem}_{slot}_{rnd['label']}_inputs.csv"
                _slice_csv(inp, out, rnd, "elapsed_ns", 1e9)
                files.append(out.name)
            if evt.exists():
                out = folder / f"{stem}_{slot}_{rnd['label']}_events.csv"
                _slice_csv(evt, out, rnd, "time_s", 1.0)
                files.append(out.name)
        rnd["files"] = files
    (folder / f"{stem}_rounds.json").write_text(
        json.dumps({"match_file": jsonl_path.name, "match_end_t": round(match_end_t, 3), "rounds": rounds},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    return rounds
