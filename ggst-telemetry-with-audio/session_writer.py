"""Writer centralizado da sessão: UM arquivo de comandos (CSV) e UM de metadados (JSON). Nada mais é gravado.

    <sessao>_comandos.csv    uma linha por amostra (250 Hz) com os inputs dos DOIS jogadores lado a lado
    <sessao>_metadados.json  configuração, jogadores, mapeamentos, códigos de evento e início de cada round

Colunas do CSV:
    Timestamp, Round, <12 inputs>J1, <12 inputs>J2, Evento
Cada coluna de input traz um CÓDIGO de evento (EventCode), não 0/1:
    0 = neutro   1 = apertar (press)   2 = segurar (hold)   3 = soltar (release)

Desempenho: a thread de captura só calcula os códigos da amostra e guarda numa fila em memória
(O(1) por amostra). A formatação do texto, a escrita e o flush (a cada 1 s) acontecem numa thread própria.

Coluna Round (1, 2 ou 3): vale 1 desde o início; passa a 2/3 no instante do "Duel 2/3" e persiste até a
próxima transição. O detector de áudio só confirma o Duel alguns segundos depois de ele ocorrer; por isso as
últimas ROUND_HOLD_S segundos ficam em memória antes de ir para o disco e a mudança de Round é aplicada
retroativamente ao instante real do Duel (e não ao instante da detecção).

Telemetria de vida (opcional, parâmetro `health`): NÃO cria arquivo. No modo "screen" o MESMO CSV ganha as colunas
HEALTH_COLUMNS no fim de cada linha e tokens `health_state_changed:...` na coluna Evento; o MESMO JSON ganha o bloco
"health" e o resumo por round. As amostras são roteadas pelo instante de AQUISIÇÃO do frame (mesmo relógio dos
inputs) e associadas na thread de escrita, depois da janela de retenção, quando as fronteiras de round já são
conhecidas (ver health_data.py). No modo "import_later" o CSV fica idêntico ao formato original e os metadados só
registram que a vida está pendente; as âncoras de alinhamento são os próprios `rounds`/`round_ends`.
"""
from __future__ import annotations

import copy
import json
import queue
import re
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from enum import IntEnum
from pathlib import Path

from config import APP_VERSION, FRAME_RATE, INPUTS, SAMPLE_HZ, SLOTS, slug_first
from health_data import (HEALTH_COLUMNS, Enricher, HealthTrack, Obs, apply_to_meta, base_block, build_segments)

_HEALTH_FAILED = ["unknown", "unknown", "", "", "", "", "", "", "unavailable", "screen"]
APP_RUN_ID = uuid.uuid4().hex[:12]     # perf_counter só é comparável entre sessões da MESMA execução do aplicativo


class EventCode(IntEnum):
    """Código gravado em cada coluna de input. 0 = nada acontecendo."""
    NEUTRAL = 0
    PRESS = 1      # apertou nesta amostra (0 -> 1)
    HOLD = 2       # continua apertado (1 -> 1)
    RELEASE = 3    # soltou nesta amostra (1 -> 0)


EVENT_CODES = {int(c): c.name.lower() for c in EventCode}      # {0: "neutral", 1: "press", ...}
PLAYER_SUFFIX = {"p1": "J1", "p2": "J2"}
MAX_ROUND = 3
ROUND_HOLD_S = 10.0          # retenção em memória para aplicar o Round retroativamente

INPUT_COLUMNS = {s: [f"{n}{PLAYER_SUFFIX[s]}" for n in INPUTS] for s in SLOTS}   # PJ1, KJ1, ... / PJ2, ...
COLUMNS = ["Timestamp", "Round"] + INPUT_COLUMNS["p1"] + INPUT_COLUMNS["p2"] + ["Evento"]


def next_session_number(out_dir: Path) -> int:
    """Continua a numeração mesmo se a pasta tiver arquivos do formato antigo (.jsonl)."""
    best = 0
    for pattern in ("match_*_comandos.csv", "match_*.jsonl"):
        for p in out_dir.glob(pattern):
            m = re.match(r"^match_(\d{3,})_", p.name)
            if m:
                best = max(best, int(m.group(1)))
    return best + 1


def _csv_text(text: str) -> str:
    return '"' + text.replace('"', '""') + '"' if any(c in text for c in ',"\n') else text


class SessionWriter:
    def __init__(self, out_dir: Path, players: dict, chars: dict, t0_ns: int, health: dict | None = None):
        out_dir.mkdir(parents=True, exist_ok=True)
        wall_t0 = time.time() - (time.perf_counter_ns() - t0_ns) / 1e9
        health = health or {}
        self.health_mode = health.get("mode") or ""
        self.health_live = self.health_mode == "screen"
        self.columns = COLUMNS + HEALTH_COLUMNS if self.health_live else COLUMNS
        self._hobs: list[Obs] = []                 # observações ainda não entregues à thread de escrita
        self._hblock: dict = {}
        self._enricher: Enricher | None = None
        self.health_seen_ns = 0                    # aquisição mais recente recebida (para a drenagem no fechamento)
        self._hbroken = False
        self.no = next_session_number(out_dir)
        self.stem = f"match_{self.no:03d}_{slug_first(chars['p1'])}-{slug_first(chars['p2'])}"
        self.path = out_dir / f"{self.stem}_comandos.csv"
        self.meta_path = out_dir / f"{self.stem}_metadados.json"
        self.t0 = t0_ns
        self.started = datetime.now().astimezone()
        self.chars = dict(chars)
        self.cur_round = 1
        self.rows = 0
        self._pending: deque[list] = deque()       # [ts_ns, round, codes_j1, codes_j2, evento]
        self._prev: dict[str, dict | None] = {s: None for s in SLOTS}
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._closed = False
        self._hold_ns = int(ROUND_HOLD_S * 1e9)

        self.meta = {
            "format": "ggst-input-log/2",
            "app": {"name": "Strive Input Logger", "version": APP_VERSION},
            "session_id": self.stem,
            "started_at": self.started.isoformat(),
            "ended_at": None,
            "duration_s": None,
            "rows": 0,
            "sample_hz": SAMPLE_HZ,
            "frame_rate": FRAME_RATE,
            "files": {"commands": self.path.name, "metadata": self.meta_path.name},
            "timestamp": {"column": "Timestamp", "unit": "seconds since session start",
                          "perf_counter_t0_ns": t0_ns, "wall_clock_t0_s": round(wall_t0, 6),
                          "app_run_id": APP_RUN_ID},
            "columns": self.columns,
            "input_columns": INPUT_COLUMNS,
            "event_codes": {str(k): v for k, v in EVENT_CODES.items()},
            "event_codes_note": "Per input column, per sample. A key already held when the capture "
                                "started is coded 2 (hold) on the first row.",
            "event_column": {"column": "Evento",
                             "format": "tokens separated by ';' on the row of the event: duel:N, round_end:N, "
                                       "character:pX=Name, mapping:pX"},
            "round_rule": {"column": "Round", "values": [1, 2, 3],
                           "rule": "1 from capture start; 2 from the instant 'Duel 2' is spoken; 3 from "
                                   "'Duel 3'. Detected from game audio (late by a few seconds) and applied "
                                   "retroactively to the real instant of the Duel.",
                           "retroactive_hold_s": ROUND_HOLD_S},
            "players": {
                s: {"column_suffix": PLAYER_SUFFIX[s], "character": players[s]["character"],
                    "controller": players[s]["controller"], "movement": players[s]["movement"],
                    "deadzone": players[s]["deadzone"], "mapping": copy.deepcopy(players[s]["mapping"]),
                    "character_changes": [], "mapping_changes": []}
                for s in SLOTS},
            "rounds": [{"round": 1, "start_s": 0.0, "source": "capture_start"}],
            "round_ends": [],
        }
        if self.health_live:
            self._hblock = base_block("screen", "recording", "screen")
            self._hblock.update(health.get("block") or {})
            if health.get("error"):
                self._hblock["errors"] = [str(health["error"])]
            track = HealthTrack(health.get("temporal"), health.get("max_age_ms", 200.0), "screen")
            if not health.get("available", True):
                track.no_sample_reason = "unavailable"
            self._enricher = Enricher(track, build_segments(self.meta["rounds"], self.meta["round_ends"]))
            apply_to_meta(self.meta, track, self._enricher.segments, self._hblock)
        elif self.health_mode == "import_later":
            self.meta["health"] = {**base_block("import_later", "pending"),
                                   "anchors": "rounds[].start_s, round_ends[].end_s (game audio) and timestamp.*; "
                                              "import the recording later to fill the health columns"}
        self._file = self.path.open("w", newline="", encoding="utf-8")   # erro de disco aparece já aqui
        self._file.write(",".join(self.columns) + "\n")
        self._queue.put(("meta", copy.deepcopy(self.meta)))
        self._thread = threading.Thread(target=self._writer_loop, name="SessionWriter", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ captura
    def sample(self, now_ns: int, states: dict[str, dict[str, bool]]) -> None:
        """Chamado pela thread de captura uma vez por amostra, com o estado dos DOIS jogadores."""
        codes = []
        for s in SLOTS:
            st, prev = states[s], self._prev[s]
            if prev is None:                                   # 1ª amostra: tecla já apertada = hold
                row = tuple(2 if st[n] else 0 for n in INPUTS)
            else:
                row = tuple((2 if prev[n] else 1) if st[n] else (3 if prev[n] else 0) for n in INPUTS)
            self._prev[s] = st
            codes.append(row)
        ts = now_ns - self.t0
        self._pending.append([ts, self.cur_round, codes[0], codes[1], ""])
        self.rows += 1
        # libera para a thread de escrita o que já passou da janela de retenção (em lotes de ~1 s)
        if ts - self._pending[0][0] > self._hold_ns + 1_000_000_000:
            limit, batch = ts - self._hold_ns, []
            while self._pending and self._pending[0][0] <= limit:
                batch.append(self._pending.popleft())
            self._put_rows(batch)

    def _put_rows(self, batch: list) -> None:
        obs, self._hobs = self._hobs, []
        self._queue.put(("rows", (batch, obs)))

    # ------------------------------------------------------------------ vida (modo "screen")
    def health_obs(self, t_ns: int, p1_raw, p1_conf, p2_raw, p2_conf) -> None:
        """Observação bruta de um frame, com o instante de AQUISIÇÃO no relógio dos inputs. O(1), sem I/O."""
        if not self.health_live or self._closed:
            return
        self.health_seen_ns = max(self.health_seen_ns, t_ns)
        if t_ns >= self.t0:
            self._hobs.append(Obs((t_ns - self.t0) / 1e9, p1_raw, p1_conf, p2_raw, p2_conf))

    def health_note(self, stats: dict | None = None, error: str | None = None) -> None:
        """Estatísticas/erros do serviço de vida para os metadados (chamado no fechamento ou em falha)."""
        if not self.health_live or self._closed:
            return
        self._queue.put(("health", (dict(stats or {}), error)))

    # ------------------------------------------------------------------ eventos
    def _row_at(self, ts_ns: int):
        """Primeira linha pendente com Timestamp >= ts (a mais antiga/mais nova se fora da janela)."""
        if not self._pending:
            return None
        target = None
        for row in reversed(self._pending):
            if row[0] >= ts_ns:
                target = row
            else:
                break
        return target or self._pending[-1]

    def _tag(self, ts_ns: int, text: str) -> None:
        row = self._row_at(ts_ns)
        if row is not None:
            row[4] = f"{row[4]};{text}" if row[4] else text

    def _push_meta(self) -> None:
        self.meta["rows"] = self.rows
        self._queue.put(("meta", copy.deepcopy(self.meta)))

    def mark_round(self, number: int, event_ns: int, detected_ns: int, fight_ns: int | None = None,
                   conf: float | None = None, note: str = "") -> None:
        """Duel N reconhecido: Round = N a partir do instante do Duel (retroativo dentro da janela)."""
        n, ts = max(1, min(MAX_ROUND, int(number))), max(0, event_ns - self.t0)
        applied = None
        for row in self._pending:
            if row[0] >= ts:
                row[1] = n
                applied = row[0] if applied is None else applied
        self.cur_round = n
        self._tag(ts, f"duel:{number}")
        entry = {"round": n, "start_s": round(ts / 1e9, 6),
                 "applied_from_s": round((applied if applied is not None else ts) / 1e9, 6),
                 "detected_at_s": round(max(0, detected_ns - self.t0) / 1e9, 6), "source": "audio"}
        if fight_ns is not None:
            entry["fight_start_s"] = round((fight_ns - self.t0) / 1e9, 6)
        if conf is not None:
            entry["confidence"] = round(conf, 2)
        if note:
            entry["note"] = note
        if number > MAX_ROUND:
            entry["clamped_from"] = number
        self.meta["rounds"].append(entry)
        self._push_meta()

    def mark_round_end(self, number: int, event_ns: int, detected_ns: int) -> None:
        ts = max(0, event_ns - self.t0)
        self._tag(ts, f"round_end:{number}")
        self.meta["round_ends"].append({"round": number, "end_s": round(ts / 1e9, 6),
                                        "detected_at_s": round(max(0, detected_ns - self.t0) / 1e9, 6),
                                        "note": "approximate: sound drop that follows the KO"})
        self._push_meta()

    def set_character(self, slot: str, name: str, now_ns: int) -> None:
        if self.chars[slot] == name:
            return
        self.chars[slot] = name
        ts = now_ns - self.t0
        self._tag(ts, f"character:{slot}={name}")
        self.meta["players"][slot]["character_changes"].append({"t_s": round(ts / 1e9, 6), "character": name})
        self._push_meta()

    def log_mapping(self, slot: str, cfg: dict, now_ns: int) -> None:
        ts = now_ns - self.t0
        self._tag(ts, f"mapping:{slot}")
        self.meta["players"][slot]["mapping_changes"].append(
            {"t_s": round(ts / 1e9, 6), "movement": cfg["movement"], "deadzone": cfg["deadzone"],
             "mapping": copy.deepcopy(cfg["mapping"])})
        self._push_meta()

    # ------------------------------------------------------------------ fechamento
    def close(self, now_ns: int, wait: bool = False, ended: datetime | None = None) -> None:
        """Libera tudo o que está em memória e finaliza o arquivo. wait=False não bloqueia a captura."""
        if self._closed:
            return
        self._closed = True
        if self._pending or self._hobs:
            self._put_rows(list(self._pending))
            self._pending.clear()
        end = ended or datetime.now().astimezone()
        self.meta["ended_at"] = end.isoformat()
        self.meta["duration_s"] = round((now_ns - self.t0) / 1e9, 3)
        self.meta["rows"] = self.rows
        self._queue.put(("meta", copy.deepcopy(self.meta)))
        self._queue.put(("stop", None))
        if wait:
            self._thread.join(timeout=10)

    # ------------------------------------------------------------------ thread de escrita
    def _health_broke(self, exc: Exception) -> None:
        """Erro inesperado na associação de vida: registra, para de tentar e segue gravando os inputs."""
        self._hbroken = True
        errs = self._hblock.setdefault("errors", [])
        text = f"health enrichment failed: {type(exc).__name__}: {exc}"
        if text not in errs and len(errs) < 20:
            errs.append(text)

    def _writer_loop(self) -> None:
        last_flush = time.monotonic()
        try:
            while True:
                try:
                    kind, payload = self._queue.get(timeout=0.5)
                except queue.Empty:
                    kind = None
                if kind == "rows":
                    batch, obs = payload
                    enr = self._enricher
                    if enr is None:
                        self._file.write("".join(
                            f"{ts / 1e9:.6f},{rnd},{','.join(map(str, c1))},{','.join(map(str, c2))},"
                            f"{_csv_text(ev)}\n" for ts, rnd, c1, c2, ev in batch))
                    else:
                        out = []
                        for n, (ts, rnd, c1, c2, ev) in enumerate(batch):
                            try:                       # a vida NUNCA pode custar uma linha de input
                                if n == 0:
                                    enr.add(obs)
                                vals, tokens = enr.row(ts / 1e9) if not self._hbroken else (_HEALTH_FAILED, [])
                            except Exception as exc:
                                vals, tokens = _HEALTH_FAILED, []
                                self._health_broke(exc)
                            if tokens:
                                ev = ";".join(([ev] if ev else []) + tokens)
                            out.append(f"{ts / 1e9:.6f},{rnd},{','.join(map(str, c1))},{','.join(map(str, c2))},"
                                       f"{_csv_text(ev)},{','.join(vals)}\n")
                        self._file.write("".join(out))
                elif kind == "health":
                    stats, error = payload
                    self._hblock.setdefault("stats", {}).update(stats)
                    if error:
                        errs = self._hblock.setdefault("errors", [])
                        if error not in errs and len(errs) < 20:
                            errs.append(error)
                elif kind == "meta":
                    enr = self._enricher
                    if enr is not None:
                        end_s = payload.get("duration_s")
                        enr.segments = build_segments(payload.get("rounds"), payload.get("round_ends"), end_s)
                        try:
                            if end_s is not None and not self._hbroken:  # fechamento: nada mais chega
                                enr.finish()
                            if end_s is not None:
                                track = enr.track
                                self._hblock["status"] = ("unavailable" if not track.samples else
                                                          "partial" if self._hblock.get("errors")
                                                          or track.no_sample_reason == "unavailable"
                                                          else "complete")
                            apply_to_meta(payload, enr.track, enr.segments, self._hblock, end_s)
                        except Exception as exc:       # metadados originais seguem para o disco de qualquer jeito
                            self._health_broke(exc)
                            payload["health"] = {**self._hblock, "status": "partial"}
                    self.meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                elif kind == "stop":
                    break
                if time.monotonic() - last_flush >= 1.0:       # flush periódico
                    self._file.flush()
                    last_flush = time.monotonic()
        finally:
            self._file.flush()
            self._file.close()
