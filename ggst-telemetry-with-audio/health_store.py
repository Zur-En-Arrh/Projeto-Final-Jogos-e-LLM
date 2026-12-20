"""Enriquecimento transacional dos arquivos EXISTENTES de um game com a telemetria de vida vinda de um vídeo.

Garantias:
  * nenhum arquivo novo permanece: só `<sessao>_comandos.csv` e `<sessao>_metadados.json` são atualizados;
  * tudo é validado ANTES de substituir (mesmo número de linhas; colunas, IDs, timestamps, inputs e eventos
    originais idênticos, conferidos por hash);
  * a troca é atômica por arquivo (os.replace) e recuperável entre arquivos: o diário da troca fica nos PRÓPRIOS
    metadados (`health_commit`); os arquivos de staging são temporários e somem no commit, no cancelamento ou em
    `recover()`;
  * reprocessar é idempotente: só colunas/tokens/blocos gerados por esta integração são removidos e regravados.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from health_data import (DEFAULT_MAX_AGE_MS, HEALTH_COLUMNS, Enricher, HealthTrack, apply_to_meta, build_segments,
                         strip_event_tokens, strip_meta)

STAGING_SUFFIX = ".health-staging"
COMMANDS_SUFFIX = "_comandos.csv"
METADATA_SUFFIX = "_metadados.json"


class EnrichmentError(RuntimeError):
    pass


class Cancelled(RuntimeError):
    pass


def meta_path_for(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.name.replace(COMMANDS_SUFFIX, METADATA_SUFFIX))


def _csv_text(text: str) -> str:                       # mesma regra do SessionWriter
    return '"' + text.replace('"', '""') + '"' if any(c in text for c in ',"\n') else text


def _atomic_write(path: Path, text) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(text if isinstance(text, bytes) else text.replace("\n", os.linesep).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _dump(meta: dict) -> str:
    return json.dumps(meta, indent=2, ensure_ascii=False)


def split_header(header: list[str]) -> tuple[list[str], int, int]:
    """(colunas originais, índice de Timestamp, índice de Evento). As colunas de vida só podem estar no fim."""
    base = [c for c in header if c not in HEALTH_COLUMNS]
    if header[:len(base)] != base or "Timestamp" not in base or "Evento" not in base:
        raise EnrichmentError("cabeçalho do CSV de comandos não reconhecido")
    return base, base.index("Timestamp"), base.index("Evento")


def original_digest(csv_path: Path) -> tuple[str, int, list[str]]:
    """Hash do conteúdo ORIGINAL (sem colunas/tokens de vida), número de linhas e colunas originais."""
    h, n = hashlib.sha256(), 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        base, _ts, ev = split_header(next(reader))
        nb = len(base)
        h.update(",".join(base).encode())
        for row in reader:
            fields = row[:nb]
            if len(fields) != nb:
                raise EnrichmentError(f"linha {n + 2} do CSV com colunas a menos")
            fields[ev] = strip_event_tokens(fields[ev])
            h.update(("\n" + "\x1f".join(fields)).encode())
            n += 1
    return h.hexdigest(), n, base


@dataclass
class Staged:
    csv_path: Path
    meta_path: Path
    csv_staged: Path
    meta_staged: Path
    rows: int
    stats: dict = field(default_factory=dict)

    def discard(self) -> None:
        for p in (self.csv_staged, self.meta_staged):
            try:
                p.unlink()
            except OSError:
                pass


def stage_session(csv_path: Path, observations: list, block: dict, temporal: dict | None = None,
                  max_age_ms: float = DEFAULT_MAX_AGE_MS, source: str = "video", cancel=None) -> Staged:
    """Gera os arquivos de staging (temporários) de UM game. Nada do original é tocado aqui."""
    csv_path = Path(csv_path)
    meta_path = meta_path_for(csv_path)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EnrichmentError(f"metadados ilegíveis: {meta_path.name} ({exc})") from None
    if meta.get("health_commit"):
        raise EnrichmentError(f"{meta_path.name}: há uma gravação anterior pendente; execute a recuperação")
    before, n_before, base = original_digest(csv_path)
    end_s = meta.get("duration_s")
    segments = build_segments(meta.get("rounds"), meta.get("round_ends"), end_s)
    track = HealthTrack(temporal, max_age_ms, source)
    enr = Enricher(track, segments)
    enr.add(sorted(observations, key=lambda o: o.ts))
    staged = Staged(csv_path, meta_path, csv_path.with_name(csv_path.name + STAGING_SUFFIX),
                    meta_path.with_name(meta_path.name + STAGING_SUFFIX), n_before)
    try:
        with open(csv_path, newline="", encoding="utf-8") as fi, \
                open(staged.csv_staged, "w", newline="", encoding="utf-8") as fo:
            reader = csv.reader(fi)
            _base, ts_i, ev_i = split_header(next(reader))
            nb = len(base)
            fo.write(",".join(base + HEALTH_COLUMNS) + "\n")
            out, last_ts = [], None
            for n, row in enumerate(reader):
                fields = row[:nb]
                ts = float(fields[ts_i])
                if last_ts is not None and ts < last_ts:
                    raise EnrichmentError("Timestamp do CSV não é crescente")
                last_ts = ts
                vals, tokens = enr.row(ts)
                ev = strip_event_tokens(fields[ev_i])
                if tokens:
                    ev = ";".join(([ev] if ev else []) + tokens)
                fields[ev_i] = _csv_text(ev)
                out.append(",".join(fields) + "," + ",".join(vals) + "\n")
                if len(out) >= 5000:
                    fo.write("".join(out))
                    out.clear()
                    if cancel is not None and cancel():
                        raise Cancelled()
            fo.write("".join(out))
            fo.flush()
            os.fsync(fo.fileno())
        enr.finish()
        # validação: os registros originais do arquivo novo são idênticos aos do arquivo atual
        after, n_after, base_after = original_digest(staged.csv_staged)
        if (after, n_after, base_after) != (before, n_before, base):
            raise EnrichmentError(f"{csv_path.name}: validação falhou (registros originais seriam alterados)")
        new_meta = strip_meta(copy.deepcopy(meta), base)
        new_meta["columns"] = base + HEALTH_COLUMNS
        apply_to_meta(new_meta, track, segments, block, end_s)
        staged.stats = track.stats()
        with open(staged.meta_staged, "w", encoding="utf-8") as f:     # fim de linha igual ao do SessionWriter
            f.write(_dump(new_meta))
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        staged.discard()
        raise
    return staged


def commit(staged: list[Staged]) -> None:
    """Substitui os arquivos de todos os games. Diário nos próprios metadados; falha no meio é recuperável."""
    journaled: list[Staged] = []
    replaced: set[Path] = set()
    original: dict[Path, bytes] = {}                   # metadados exatamente como estavam, para o rollback
    try:
        for s in staged:                               # 0) tudo precisa estar gravável antes de começar
            for p in (s.csv_path, s.meta_path):
                with open(p, "r+b"):
                    pass
        for s in staged:                               # 1) diário
            original[s.meta_path] = s.meta_path.read_bytes()
            meta = json.loads(original[s.meta_path].decode("utf-8"))
            meta["health_commit"] = {"state": "committing", "csv_staged": s.csv_staged.name,
                                     "meta_staged": s.meta_staged.name, "rows": s.rows}
            _atomic_write(s.meta_path, _dump(meta))
            journaled.append(s)
        for s in staged:                               # 2) comandos
            os.replace(s.csv_staged, s.csv_path)
            replaced.add(s.csv_path)
        for s in staged:                               # 3) metadados finais (sem o diário)
            os.replace(s.meta_staged, s.meta_path)
    except Exception as exc:
        for s in journaled:
            try:
                if s.csv_path in replaced:             # comandos já trocados: conclui este game
                    if s.meta_staged.exists():
                        os.replace(s.meta_staged, s.meta_path)
                else:                                  # nada trocado: volta ao estado anterior, byte a byte
                    _atomic_write(s.meta_path, original[s.meta_path])
                    s.discard()
            except OSError:
                pass                                   # fica para recover()
        for s in staged:
            if s not in journaled:
                s.discard()
        raise EnrichmentError(f"falha ao gravar ({exc}); os arquivos originais foram preservados ou concluídos "
                              "por game, sem estado parcial") from exc


def _rollback_journal(meta_path: Path) -> None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.pop("health_commit", None) is not None:
        _atomic_write(meta_path, _dump(meta))


def recover(out_dir: Path) -> list[str]:
    """Conclui trocas interrompidas e apaga staging órfão. Devolve mensagens do que foi feito."""
    out_dir, done = Path(out_dir), []
    if not out_dir.is_dir():
        return done
    for meta_path in sorted(out_dir.glob("match_*" + METADATA_SUFFIX)):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        j = meta.get("health_commit")
        if not isinstance(j, dict):
            continue
        csv_staged = out_dir / str(j.get("csv_staged", ""))
        meta_staged = out_dir / str(j.get("meta_staged", ""))
        csv_path = meta_path.with_name(meta_path.name.replace(METADATA_SUFFIX, COMMANDS_SUFFIX))
        try:
            if meta_staged.is_file():                  # staging foi validado antes do diário: conclui
                if csv_staged.is_file():
                    os.replace(csv_staged, csv_path)
                os.replace(meta_staged, meta_path)
                done.append(f"{meta_path.name}: gravação de vida interrompida foi concluída")
            else:
                _rollback_journal(meta_path)
                done.append(f"{meta_path.name}: marca de gravação pendente removida")
        except OSError as exc:
            done.append(f"{meta_path.name}: recuperação falhou ({exc})")
    for p in out_dir.glob("*" + STAGING_SUFFIX):       # sobras sem diário (cancelamento abrupto)
        try:
            p.unlink()
            done.append(f"{p.name}: temporário removido")
        except OSError:
            pass
    return done
