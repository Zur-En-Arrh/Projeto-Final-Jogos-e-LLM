"""Contrato de dados da telemetria de vida e associação temporal com os comandos (Python puro, sem I/O).

Nenhum arquivo novo: os dados entram nos arquivos que a partida JÁ possui.

  <sessao>_comandos.csv   + HEALTH_COLUMNS no fim de cada linha (snapshot associado à amostra de input)
                          + tokens `health_state_changed:...` na coluna Evento (evolução entre os comandos)
  <sessao>_metadados.json + bloco "health" (modo, modelo, configuração, alinhamento, estatísticas, transições)
                          + "health" dentro de cada item de "rounds" (estado inicial/final, cobertura)

Regra de associação (igual nos dois modos): cada linha recebe a ÚLTIMA amostra do mesmo game e do mesmo round com
timestamp <= timestamp da linha e idade <= max_age_ms. Sem isso: `unknown` + motivo em health_validity. Nunca se usa
amostra futura, de outro round ou de outro game. O filtro temporal reinicia em cada fronteira de round confirmada.
"""
from __future__ import annotations

from collections import deque
from typing import NamedTuple

from health_filter import UNKNOWN, TemporalFilter, temporal_config

ENRICHMENT_VERSION = 1
PLAYERS = ("p1", "p2")
HEALTH_COLUMNS = [
    "p1_health_state", "p2_health_state",              # full | medium | low | empty | unknown (filtrado)
    "p1_health_raw", "p2_health_raw",                  # classe bruta do modelo (vazio = sem amostra)
    "p1_health_confidence", "p2_health_confidence",    # confiança da classe bruta (vazio = sem amostra)
    "health_sample_timestamp_s",                       # instante de aquisição da amostra, no relógio da sessão
    "health_sample_age_ms",                            # Timestamp da linha - instante da amostra
    "health_validity",                                 # ok | no_sample | stale | out_of_round | unavailable
    "health_source",                                   # screen | video
]
EVENT_PREFIX = "health_state_changed:"
EVENT_FORMAT = "health_state_changed:<id>:<player>:<previous>><new>:<observed_at_s>"
VALIDITY = ["ok", "no_sample", "stale", "out_of_round", "unavailable"]
DEFAULT_MAX_AGE_MS = 200.0
ROUND_END_GUARD_S = 2.0      # um round_end logo após um Duel pertence ao round anterior (mesma zona de transição)
INF = float("inf")


class Obs(NamedTuple):
    """Observação bruta de um frame: tempo em segundos no relógio da SESSÃO (mesmo da coluna Timestamp)."""
    ts: float
    p1_raw: str | None
    p1_conf: float | None
    p2_raw: str | None
    p2_conf: float | None


class Segment(NamedTuple):
    index: int               # posição cronológica dentro do game
    round: int               # número gravado na coluna Round
    start: float
    end: float               # início do próximo round (inf = ainda desconhecido / fim da sessão)
    active_end: float        # fim do round ativo (round_end do áudio); depois disso o anfitrião sabe que é intervalo
    meta_index: int | None   # posição do item em metadados["rounds"]


def build_segments(rounds: list | None, round_ends: list | None, end_s: float | None = None) -> list[Segment]:
    """Intervalos de round a partir dos metadados existentes (`rounds` e `round_ends`)."""
    starts = []
    for i, r in enumerate(rounds or []):
        try:
            starts.append((max(0.0, float(r.get("start_s", 0.0))), int(r.get("round") or 1), i))
        except (TypeError, ValueError, AttributeError):
            continue
    starts.sort(key=lambda s: s[0])
    if not starts or starts[0][0] > 0.0:
        starts.insert(0, (0.0, 1, None))
    limit = INF if end_s is None else float(end_s)
    bounds = [s[0] for s in starts[1:]] + [limit]
    active = [INF] * len(starts)
    for e in round_ends or []:
        try:
            t = float(e.get("end_s"))
        except (TypeError, ValueError, AttributeError):
            continue
        k = max((i for i, s in enumerate(starts) if s[0] <= t), default=0)
        if k > 0 and t - starts[k][0] < ROUND_END_GUARD_S:
            continue                                   # fim do round anterior; ele já termina no início deste
        if t < bounds[k]:
            active[k] = min(active[k], t)
    return [Segment(i, n, s, bounds[i], active[i], mi) for i, (s, n, mi) in enumerate(starts)]


def segment_at(segments: list[Segment], ts: float) -> Segment:
    for seg in reversed(segments):
        if ts >= seg.start:
            return seg
    return segments[0]


def event_token(tr: dict) -> str:
    return f"{EVENT_PREFIX}{tr['id']}:{tr['player']}:{tr['previous']}>{tr['new']}:{tr['observed_at_s']:.6f}"


def strip_event_tokens(text: str) -> str:
    """Remove SOMENTE os tokens gerados por esta integração da coluna Evento."""
    if EVENT_PREFIX not in text:
        return text
    return ";".join(t for t in text.split(";") if not t.startswith(EVENT_PREFIX))


def _fmt(v, nd: int) -> str:
    return "" if v is None else f"{v:.{nd}f}"


# --------------------------------------------------------------------------- #
# Estado por game: filtros, última amostra, transições, resumo por round
# --------------------------------------------------------------------------- #
class HealthTrack:
    def __init__(self, temporal: dict | None = None, max_age_ms: float = DEFAULT_MAX_AGE_MS, source: str = "screen"):
        self.temporal = temporal_config(temporal)
        self.max_age_ms = float(max_age_ms)
        self.max_gap_s = self.temporal["max_observation_gap_ms"] / 1000.0
        self.source = source
        self.filters = {p: TemporalFilter(self.temporal) for p in PLAYERS}
        self.state = {p: UNKNOWN for p in PLAYERS}
        self.seg_index: int | None = None
        self.last = None                 # (ts, seg_index, in_round, states, raws, confs)
        self.last_ts: float | None = None
        self.transitions: list[dict] = []
        self.rounds: dict[int, dict] = {}
        self.samples = self.errors = self.out_of_order = self.gaps = self.out_of_round = 0
        self.no_sample_reason = "no_sample"
        self.rows = {v: 0 for v in VALIDITY}

    # ---- amostras ------------------------------------------------------------
    def feed(self, obs: Obs, seg: Segment) -> list[dict]:
        """Consome uma observação (ordem cronológica obrigatória). Devolve as transições confirmadas nela."""
        if self.last_ts is not None and obs.ts <= self.last_ts:
            self.out_of_order += 1                     # relógio regressivo/duplicado: nunca contamina o filtro
            return []
        if obs.p1_raw is None and obs.p2_raw is None:
            self.errors += 1                           # falha de captura/modelo neste frame: fica a lacuna
            return []
        prev_ts, self.last_ts = self.last_ts, obs.ts
        boundary = seg.index != self.seg_index
        if boundary:
            for f in self.filters.values():
                f.reset()
            self.seg_index = seg.index
        in_round = obs.ts < seg.active_end
        new, details = {}, {}
        if in_round:
            for p, raw, conf in (("p1", obs.p1_raw, obs.p1_conf), ("p2", obs.p2_raw, obs.p2_conf)):
                flt = self.filters[p]
                new[p] = flt.update(raw, conf, obs.ts)
                details[p] = flt.transition
            self._account(obs, seg, prev_ts, new, boundary)
        else:
            self.out_of_round += 1
            for p in PLAYERS:
                self.filters[p].reset()
                new[p] = UNKNOWN
        out = []
        for p in PLAYERS:
            if new[p] == self.state[p]:
                continue
            tr = details.get(p)
            if tr is not None and tr.new == new[p]:
                observed, reason = tr.observed_at, tr.reason
            else:
                observed, reason = obs.ts, ("round_boundary" if boundary else "out_of_round" if not in_round
                                            else "reset")
            item = {"id": f"h{len(self.transitions) + 1:04d}", "player": p, "previous": self.state[p],
                    "new": new[p], "observed_at_s": round(observed, 6), "confirmed_at_s": round(obs.ts, 6),
                    "reason": reason, "round": seg.round, "round_index": seg.index}
            self.transitions.append(item)
            out.append(item)
            self.state[p] = new[p]
        self.samples += 1
        self.last = (obs.ts, seg.index, in_round, dict(new), (obs.p1_raw, obs.p2_raw), (obs.p1_conf, obs.p2_conf))
        return out

    def _account(self, obs: Obs, seg: Segment, prev_ts, states: dict, boundary: bool) -> None:
        acc = self.rounds.get(seg.index)
        if acc is None:
            acc = self.rounds[seg.index] = {
                "samples": 0, "first": obs.ts, "last": obs.ts, "covered": 0.0,
                **{p: {"initial": None, "initial_at": None, "final": None, "final_at": None, "unknown": 0}
                   for p in PLAYERS}}
        elif prev_ts is not None and not boundary:
            dt = obs.ts - prev_ts
            if dt <= self.max_gap_s:
                acc["covered"] += dt
            else:
                self.gaps += 1
        acc["samples"] += 1
        acc["last"] = obs.ts
        for p in PLAYERS:
            st, a = states[p], acc[p]
            if st == UNKNOWN:
                a["unknown"] += 1
                continue
            if a["initial"] is None:
                a["initial"], a["initial_at"] = st, obs.ts
            a["final"], a["final_at"] = st, obs.ts

    # ---- associação com uma linha de comandos --------------------------------
    def snapshot(self, ts: float, seg: Segment) -> list[str]:
        """Valores de HEALTH_COLUMNS para uma linha com Timestamp = ts (todas as obs <= ts já consumidas)."""
        last = self.last
        if last is None or last[1] != seg.index:
            return self._unknown(self.no_sample_reason)
        age = (ts - last[0]) * 1000.0
        if ts >= seg.active_end or not last[2]:
            return self._unknown("out_of_round", last[0], age)
        if age > self.max_age_ms:
            return self._unknown("stale", last[0], age)
        self.rows["ok"] += 1
        states, raws, confs = last[3], last[4], last[5]
        return [states["p1"], states["p2"], raws[0] or "", raws[1] or "", _fmt(confs[0], 4), _fmt(confs[1], 4),
                f"{last[0]:.6f}", f"{age:.1f}", "ok", self.source]

    def _unknown(self, validity: str, sample_ts: float | None = None, age: float | None = None) -> list[str]:
        self.rows[validity] = self.rows.get(validity, 0) + 1
        return [UNKNOWN, UNKNOWN, "", "", "", "", _fmt(sample_ts, 6), _fmt(age, 1), validity, self.source]

    # ---- resumos para os metadados -------------------------------------------
    def round_summary(self, seg: Segment, end_s: float | None = None) -> dict:
        acc = self.rounds.get(seg.index)
        stop = min(seg.end, seg.active_end, INF if end_s is None else end_s)
        duration = stop - seg.start
        out = {}
        for p in PLAYERS:
            a = acc[p] if acc else {}
            out[p] = {"initial_state": a.get("initial") or UNKNOWN, "initial_at_s": _round(a.get("initial_at")),
                      "final_state": a.get("final") or UNKNOWN, "final_at_s": _round(a.get("final_at")),
                      "unknown_samples": a.get("unknown", 0)}
        out["samples"] = acc["samples"] if acc else 0
        out["first_sample_s"] = _round(acc["first"]) if acc else None
        out["last_sample_s"] = _round(acc["last"]) if acc else None
        out["coverage"] = (round(max(0.0, min(1.0, acc["covered"] / duration)), 4)
                           if acc and 0 < duration < INF else None)
        return out

    def stats(self) -> dict:
        total = sum(self.rows.values())
        # atraso de CONFIRMAÇÃO do filtro (confirmed_at - observed_at); não se confunde com o de processamento
        delays = sorted((t["confirmed_at_s"] - t["observed_at_s"]) * 1000 for t in self.transitions
                        if t["reason"] == "confirmed")
        pick = lambda q: round(delays[min(len(delays) - 1, int(q * len(delays)))], 1) if delays else None
        return {"confirmation_delay_ms": {"p50": pick(0.50), "p95": pick(0.95)},
                "samples": self.samples, "sample_errors": self.errors, "out_of_order_dropped": self.out_of_order,
                "out_of_round_samples": self.out_of_round, "gaps": self.gaps, "transitions": len(self.transitions),
                "rows": dict(self.rows),
                "row_coverage": round(self.rows.get("ok", 0) / total, 4) if total else None}


def _round(v):
    return None if v is None else round(v, 6)


# --------------------------------------------------------------------------- #
# Intercalação linhas x observações (usada pela escrita ao vivo e pela importação de vídeo)
# --------------------------------------------------------------------------- #
class Enricher:
    def __init__(self, track: HealthTrack, segments: list[Segment] | None = None):
        self.track = track
        self.segments = segments or build_segments(None, None)
        self.obs: deque[Obs] = deque()

    def add(self, observations) -> None:
        self.obs.extend(observations)

    def row(self, ts: float) -> tuple[list[str], list[str]]:
        """(valores das colunas de vida, tokens de Evento) para a linha com Timestamp = ts."""
        tokens = []
        obs, track, segs = self.obs, self.track, self.segments
        while obs and obs[0].ts <= ts:
            o = obs.popleft()
            for tr in track.feed(o, segment_at(segs, o.ts)):
                tokens.append(event_token(tr))
        return track.snapshot(ts, segment_at(segs, ts)), tokens

    def finish(self) -> None:
        """Consome o que sobrou depois da última linha (entra só nos resumos/transições dos metadados)."""
        while self.obs:
            o = self.obs.popleft()
            self.track.feed(o, segment_at(self.segments, o.ts))


# --------------------------------------------------------------------------- #
# Metadados
# --------------------------------------------------------------------------- #
def base_block(mode: str, status: str, source: str | None = None) -> dict:
    return {"enrichment_version": ENRICHMENT_VERSION, "mode": mode, "status": status, "source": source}


def apply_to_meta(meta: dict, track: HealthTrack, segments: list[Segment], block: dict,
                  end_s: float | None = None) -> dict:
    """Escreve o bloco "health" e o resumo de cada round NOS METADADOS EXISTENTES (no lugar). Não cria arquivos."""
    block = dict(block)
    block.update({
        "columns": list(HEALTH_COLUMNS),
        "states": ["full", "medium", "low", "empty", UNKNOWN],
        "validity_values": list(VALIDITY),
        "association": {"rule": "last sample with sample timestamp <= row Timestamp, same game and same round",
                        "max_sample_age_ms": track.max_age_ms,
                        "out_of_round": "between a round_end and the next Duel rows are unknown/out_of_round"},
        "event_token": {"column": "Evento", "format": EVENT_FORMAT,
                        "row": "first row with Timestamp >= confirmed_at_s (causal; never moved back to "
                               "observed_at_s)"},
        "temporal": dict(track.temporal),
        "stats": {**block.get("stats", {}), **track.stats()},
        "transitions": list(track.transitions),
    })
    meta["health"] = block
    rounds = meta.get("rounds") or []
    for seg in segments:
        if seg.meta_index is not None and seg.meta_index < len(rounds):
            rounds[seg.meta_index]["health"] = track.round_summary(seg, end_s)
    return meta


def strip_meta(meta: dict, base_columns: list[str] | None = None) -> dict:
    """Remove dos metadados SOMENTE o que esta integração gerou (para reprocessar sem duplicar)."""
    meta.pop("health", None)
    for r in meta.get("rounds") or []:
        if isinstance(r, dict):
            r.pop("health", None)
    if base_columns is not None:
        meta["columns"] = list(base_columns)
    return meta
