"""Modo A: fornecer a gravação DEPOIS da captura de inputs.

    1. O áudio do próprio vídeo passa pelo MESMO detector de rounds usado ao vivo (audio_rounds.RoundDetector, mesma
       janela/passo), com tempos tirados do PTS da trilha, não do instante em que o detector roda.
    2. As âncoras do vídeo (Duel / queda de som) são casadas com as âncoras que a captura já gravou nos metadados de
       cada game (rounds[].start_s, round_ends[].end_s). O casamento usa o PADRÃO TEMPORAL, não o número do Duel:
       sem as referências de "Duel 1" o detector numera por contagem e a numeração do vídeo não bate com a de cada
       game. Com uma âncora o offset é só estimado; com várias mede-se resíduo e drift (t_input = a * t_video + b).
    3. Só games com correspondência inequívoca recebem dados automaticamente. Caso ambíguo: nada é escrito sem
       confirmação (ou offset manual).
    4. Os frames são decodificados com PTS real (PyAV), em ordem, por game; o filtro reinicia nas fronteiras e a
       associação é a mesma do modo ao vivo (health_data). A gravação é transacional (health_store).

O áudio do vídeo NUNCA cria games novos: ele só reconcilia e roteia para arquivos que já existem.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import health_store as store
from health_data import DEFAULT_MAX_AGE_MS, Obs, base_block
from health_service import PLAYERS, HealthService, HealthUnavailable, load_config

ANCHOR_TOL_S = 0.75          # mesma trilha, mesmo detector: os tempos coincidem a menos de décimos de segundo
MIN_SPAN_FOR_DRIFT_S = 120.0
MAX_DRIFT = 5e-3
PTS_GAP_S = 0.2


class ImportProblem(RuntimeError):
    pass


def _check(cancel) -> None:
    if cancel is not None and cancel():
        raise store.Cancelled()


# --------------------------------------------------------------------------- #
# Vídeo
# --------------------------------------------------------------------------- #
@dataclass
class VideoInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float | None
    has_audio: bool
    warnings: list = field(default_factory=list)


def probe_video(path: Path | str) -> VideoInfo:
    """Valida a mídia: stream de vídeo, duração, área de jogo (16:9) e presença de áudio."""
    path = Path(path)
    try:
        import av
    except Exception as exc:
        raise ImportProblem(f"PyAV ausente (pip install av): {exc}") from None
    if not path.is_file():
        raise ImportProblem(f"vídeo não encontrado: {path}")
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise ImportProblem(f"{path.name}: sem stream de vídeo")
            v = c.streams.video[0]
            duration = float(c.duration / av.time_base) if c.duration else (
                float(v.duration * v.time_base) if v.duration else 0.0)
            fps = float(v.average_rate) if v.average_rate else None
            info = VideoInfo(path, duration, int(v.width), int(v.height), fps, bool(c.streams.audio))
    except ImportProblem:
        raise
    except Exception as exc:
        raise ImportProblem(f"{path.name}: não foi possível abrir a mídia ({exc})") from None
    if info.duration <= 0:
        raise ImportProblem(f"{path.name}: duração desconhecida ou zero")
    if info.width < 320 or info.height < 180:
        raise ImportProblem(f"{path.name}: resolução muito baixa ({info.width}x{info.height})")
    if abs(info.width / info.height - 16 / 9) > 0.02:
        info.warnings.append(f"proporção {info.width}x{info.height} não é 16:9: as ROIs supõem que o frame é "
                             "exatamente a área de jogo (sem bordas/overlays)")
    if not info.has_audio:
        info.warnings.append("sem trilha de áudio: só alinhamento manual")
    return info


def detect_video_rounds(path: Path | str, progress=None, cancel=None, detector=None,
                        peak_out: list | None = None) -> list[dict]:
    """Marcadores de round do áudio do vídeo: [{kind, t, round, conf, fight_t, note}] com t em segundos de PTS.
    `peak_out` (lista) recebe o pico absoluto do áudio: ~0 significa trilha muda."""
    import av

    import audio_rounds as ar
    det = detector if detector is not None else ar.RoundDetector()
    events: list = []
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return []
        a = c.streams.audio[0]
        total = float(c.duration / av.time_base) if c.duration else 0.0
        resampler = av.AudioResampler(format="flt", layout="mono", rate=ar.SR)
        fed, chunk, last_report = 0, ar.SR // 4, 0.0
        pending = np.zeros(0, dtype=np.float32)

        peak = 0.0

        def feed(x: np.ndarray, final: bool = False) -> None:
            nonlocal pending, fed, peak
            if len(x):
                peak = max(peak, float(np.abs(x).max()))
            pending = np.concatenate([pending, x]) if len(pending) else x
            while len(pending) >= chunk or (final and len(pending)):
                block, pending = pending[:chunk], pending[chunk:]
                fed += len(block)
                events.extend(det.push(block))

        for frame in c.decode(a):
            if frame.pts is not None:
                # tempo vem do PTS da trilha: preenche o início e as lacunas com silêncio
                gap = int(round(float(frame.pts * a.time_base) * ar.SR)) - (fed + len(pending))
                if gap > (0 if fed + len(pending) == 0 else ar.SR // 20):
                    feed(np.zeros(gap, dtype=np.float32))
            for rf in resampler.resample(frame):
                feed(rf.to_ndarray().reshape(-1).astype(np.float32))
            now = fed / ar.SR
            if now - last_report >= 5.0:
                last_report = now
                _check(cancel)
                if progress:
                    progress(min(1.0, now / total) if total else 0.0, f"audio {now:.0f}s")
        for rf in resampler.resample(None):
            feed(rf.to_ndarray().reshape(-1).astype(np.float32))
        feed(np.zeros(0, dtype=np.float32), final=True)
        events.extend(det.flush())
    if peak_out is not None:
        peak_out.append(peak)
    return [e if isinstance(e, dict) else e.as_dict() for e in events]


# --------------------------------------------------------------------------- #
# Games já gravados (arquivos existentes)
# --------------------------------------------------------------------------- #
@dataclass
class Session:
    stem: str
    csv_path: Path
    meta: dict
    t0_abs: float                 # início do game numa linha do tempo comum a todos os games (s)
    duration: float
    run_id: str
    anchors: list                 # [(t_rel_s, "start" | "end")] vindas do áudio durante a captura
    health_mode: str = ""
    health_status: str = ""


def load_sessions(out_dir: Path | str, exclude: tuple = ()) -> list[Session]:
    """Games da pasta de saída, em ordem cronológica. `exclude`: stems em gravação neste momento."""
    out_dir, raw = Path(out_dir), []
    for csv_path in sorted(out_dir.glob("match_*" + store.COMMANDS_SUFFIX)):
        stem = csv_path.name[:-len(store.COMMANDS_SUFFIX)]
        if stem in exclude:
            continue
        try:
            meta = json.loads(store.meta_path_for(csv_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        ts = meta.get("timestamp") or {}
        wall = ts.get("wall_clock_t0_s")
        if not isinstance(wall, (int, float)):
            try:
                wall = datetime.fromisoformat(meta.get("started_at")).timestamp()
            except (TypeError, ValueError):
                continue
        duration = meta.get("duration_s")
        if not isinstance(duration, (int, float)):      # sessão interrompida: estima pelas linhas gravadas
            duration = (meta.get("rows") or 0) / float(meta.get("sample_hz") or 250)
        if duration <= 0:
            continue
        anchors = [(float(r["start_s"]), "start") for r in meta.get("rounds") or []
                   if r.get("source") == "audio" and isinstance(r.get("start_s"), (int, float))]
        anchors += [(float(e["end_s"]), "end") for e in meta.get("round_ends") or []
                    if isinstance(e.get("end_s"), (int, float))]
        h = meta.get("health") or {}
        raw.append((Session(stem, csv_path, meta, float(wall), float(duration), str(ts.get("app_run_id") or ""),
                            sorted(anchors), str(h.get("mode") or ""), str(h.get("status") or "")),
                    ts.get("perf_counter_t0_ns")))
    # dentro da MESMA execução do app o perf_counter é exato: usa-o no lugar do relógio de parede
    first: dict[str, tuple[float, int]] = {}
    for s, perf in sorted(raw, key=lambda x: x[0].t0_abs):
        if s.run_id and isinstance(perf, int):
            if s.run_id not in first:
                first[s.run_id] = (s.t0_abs, perf)
            else:
                s.t0_abs = first[s.run_id][0] + (perf - first[s.run_id][1]) / 1e9
    return sorted((s for s, _ in raw), key=lambda s: s.t0_abs)


# --------------------------------------------------------------------------- #
# Alinhamento vídeo -> relógio dos inputs
# --------------------------------------------------------------------------- #
@dataclass
class Mapping:
    session: Session
    status: str = "unmapped"      # ok | ambiguous | derived | manual | unmapped
    a: float = 1.0                # t_input_abs = a * t_video + b
    b: float | None = None
    matched: int = 0
    anchors: int = 0
    residual_max: float | None = None
    residual_rms: float | None = None
    drift_ppm: float = 0.0
    video_start: float | None = None     # trecho do vídeo que cobre o game (s de PTS)
    video_end: float | None = None
    coverage: float = 0.0                # fração do game coberta pelo vídeo
    note: str = ""
    confirmed: bool = False              # confirmado manualmente pelo usuário
    video: Path | None = None

    @property
    def auto_ok(self) -> bool:
        return self.status == "ok"

    def session_time(self, pts: float) -> float:
        return self.a * pts + self.b - self.session.t0_abs

    def set_range(self, video_duration: float) -> None:
        s = (self.session.t0_abs - self.b) / self.a
        e = (self.session.t0_abs + self.session.duration - self.b) / self.a
        self.video_start, self.video_end = max(0.0, s), min(video_duration, e)
        covered = max(0.0, self.video_end - self.video_start) * self.a
        self.coverage = round(min(1.0, covered / self.session.duration), 4)


def _pairs(b: float, inp: list, vid: list, used: set, tol: float, a: float = 1.0) -> list:
    """Casamento 1-para-1 (guloso por proximidade) entre âncoras do input e do vídeo sob t_in = a*t_v + b."""
    cands = []
    for i, (_s, T, kind) in enumerate(inp):
        for j, (t, k) in enumerate(vid):
            if k == kind and j not in used:
                d = abs(T - (a * t + b))
                if d <= tol:
                    cands.append((d, i, j))
    cands.sort()
    out, ui, uj = [], set(), set()
    for d, i, j in cands:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
            out.append((i, j))
    return out


def _fit(pairs: list, inp: list, vid: list) -> tuple[float, float, float, float, float]:
    """(a, b, resíduo máx., resíduo rms, drift ppm). Reta só quando há âncoras e intervalo suficientes."""
    tv = np.array([vid[j][0] for _i, j in pairs])
    ti = np.array([inp[i][1] for i, _j in pairs])
    b0 = float(np.median(ti - tv))
    r0 = ti - (tv + b0)
    a, b, r = 1.0, b0, r0
    if len(pairs) >= 3 and tv.max() - tv.min() >= MIN_SPAN_FOR_DRIFT_S:
        a1, b1 = np.polyfit(tv, ti, 1)
        r1 = ti - (a1 * tv + b1)
        rms0, rms1 = float(np.sqrt((r0 ** 2).mean())), float(np.sqrt((r1 ** 2).mean()))
        if abs(a1 - 1.0) <= MAX_DRIFT and rms0 > 0.05 and rms1 < 0.5 * rms0:      # drift medido e justificável
            a, b, r = float(a1), float(b1), r1
    return a, b, float(np.abs(r).max()), float(np.sqrt((r ** 2).mean())), (a - 1.0) * 1e6


def align(sessions: list[Session], events: list[dict], video_duration: float,
          tol: float = ANCHOR_TOL_S) -> list[Mapping]:
    """Uma Mapping por game. Só `status == "ok"` pode ser gravado sem confirmação."""
    maps = {s.stem: Mapping(s, anchors=len(s.anchors)) for s in sessions}
    vid = sorted((float(e["t"]), "start" if e["kind"] == "round_start" else "end") for e in events)
    inp_all = [(s.stem, s.t0_abs + t, kind) for s in sessions for t, kind in s.anchors]
    unassigned = {s.stem for s in sessions if s.anchors}
    used_video: set = set()
    clusters = []
    while unassigned and vid:
        inp = [x for x in inp_all if x[0] in unassigned]
        offsets = sorted(T - t for _s, T, kind in inp for j, (t, k) in enumerate(vid)
                         if k == kind and j not in used_video)
        tried: list[tuple[float, list]] = []
        for b in offsets:
            if not tried or b - tried[-1][0] > tol / 4:
                tried.append((b, _pairs(b, inp, vid, used_video, tol)))
        best = max(tried, key=lambda x: len(x[1]), default=None)
        if best is None or not best[1]:
            break
        # melhor alinhamento ALTERNATIVO (offset realmente diferente): empate = ambíguo
        rival = max((len(pr) for b, pr in tried if abs(b - best[0]) > tol), default=0)
        a, b, rmax, rrms, drift = _fit(best[1], inp, vid)
        pairs = _pairs(b, inp, vid, used_video, tol, a)
        if len(pairs) < len(best[1]):                   # o ajuste não pode perder âncoras
            a, drift = 1.0, 0.0
            b = float(np.median([inp[i][1] - vid[j][0] for i, j in best[1]]))
            pairs = _pairs(b, inp, vid, used_video, tol)
        total = len(pairs)
        unique = total >= 2 and rival < total
        per: dict[str, list] = {}
        for i, j in pairs:
            per.setdefault(inp[i][0], []).append(inp[i][1] - (a * vid[j][0] + b))
        for stem, res in per.items():
            m = maps[stem]
            m.a, m.b, m.matched, m.drift_ppm = a, b, len(res), round(drift, 1)
            m.residual_max = round(max(abs(r) for r in res), 3)
            m.residual_rms = round(math.sqrt(sum(r * r for r in res) / len(res)), 3)
            m.set_range(video_duration)
            inside = sum(1 for t, _k in m.session.anchors
                         if 0.0 <= (m.session.t0_abs + t - b) / a <= video_duration)
            if not unique and total < 2 and inside >= 2:
                # o game tem outras âncoras dentro do vídeo e nenhuma delas casou: não é este trecho
                m.status, m.b, m.matched, m.video_start, m.video_end, m.coverage = "unmapped", None, 0, None, None, 0.0
                m.note = "nenhum alinhamento consistente com as âncoras deste game"
            elif not unique:
                m.status = "ambiguous"
                m.note = ("uma única âncora de áudio: offset apenas estimado" if total < 2 else
                          f"outro alinhamento casa o mesmo número de âncoras ({rival})")
            elif inside and len(res) * 2 < inside:
                m.status, m.note = "ambiguous", f"só {len(res)} de {inside} âncoras do game casaram"
            else:
                m.status = "ok"
                m.note = f"{len(res)}/{m.anchors} âncoras, resíduo máx. {m.residual_max:.2f} s"
        clusters.append((a, b, set(per)))
        unassigned -= set(per)
        used_video |= {j for _i, j in pairs}
    # games sem âncora de áudio: só herdam o mapeamento de outro game da mesma execução (relógio comum), e
    # mesmo assim precisam de confirmação (um corte no vídeo não seria percebido)
    for s in sessions:
        m = maps[s.stem]
        if m.status != "unmapped":
            continue
        for a, b, stems in clusters:
            donors = [maps[x] for x in stems if maps[x].status == "ok"]
            if s.run_id and any(d.session.run_id == s.run_id for d in donors):
                m.a, m.b = a, b
                m.set_range(video_duration)
                if m.coverage > 0:
                    m.status = "derived"
                    m.note = "sem âncoras de áudio neste game: posição deduzida do relógio comum; confirme"
                    break
        if m.status == "unmapped":
            m.b = None
            m.note = m.note or ("sem âncoras de áudio neste game: informe o offset manualmente" if not s.anchors
                                else "nenhuma âncora deste game foi encontrada no vídeo")
    # dois games não podem ocupar o mesmo trecho do vídeo
    placed = sorted((m for m in maps.values() if m.status in ("ok", "derived")), key=lambda m: m.video_start)
    for x, y in zip(placed, placed[1:]):
        if x.video_end - y.video_start > 1.0:
            for m in (x, y):
                m.status, m.note = "ambiguous", "trecho do vídeo disputado por dois games"
    for m in maps.values():
        if m.status == "ok" and m.coverage <= 0:
            m.status, m.note = "unmapped", "o game cai fora do intervalo do vídeo"
    return [maps[s.stem] for s in sessions]


def manual_mapping(m: Mapping, video_time_of_session_start: float, video_duration: float) -> Mapping:
    """Correção manual: o game começa em `video_time_of_session_start` segundos do vídeo."""
    m.a, m.b = 1.0, m.session.t0_abs - float(video_time_of_session_start)
    m.status, m.confirmed, m.note = "manual", True, "offset informado manualmente"
    m.set_range(video_duration)
    return m


# --------------------------------------------------------------------------- #
# Frames -> observações
# --------------------------------------------------------------------------- #
def analyze_video(path: Path | str, service: HealthService, mappings: list[Mapping], hz: float = 30.0,
                  progress=None, cancel=None) -> tuple[dict, dict]:
    """Classifica os frames dos trechos mapeados, em ordem cronológica, usando o PTS real de cada frame.
    Devolve ({stem: [Obs]}, estatísticas)."""
    import av
    todo = sorted((m for m in mappings if m.b is not None and m.video_end is not None
                   and m.video_end > m.video_start), key=lambda m: m.video_start)
    out = {m.session.stem: [] for m in todo}
    infer, decoded, analyzed, no_pts, gaps, errors = [], 0, 0, 0, 0, 0
    period = 1.0 / max(1.0, float(hz))
    span = sum(m.video_end - m.video_start for m in todo) or 1.0
    done, t_wall = 0.0, time.perf_counter()
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        tb = v.time_base
        for m in todo:
            _check(cancel)
            c.seek(int(max(0.0, m.video_start - 1.0) / tb), stream=v, backward=True, any_frame=False)
            last, prev_pts, obs = None, None, out[m.session.stem]
            for frame in c.decode(v):
                decoded += 1
                if frame.pts is None:
                    no_pts += 1
                    continue
                pts = float(frame.pts * tb)
                if pts < m.video_start:
                    continue
                if pts > m.video_end:
                    break
                if last is not None and pts - last < period * 0.8:     # 0,8: PTS de MKV tem resolução de 1 ms
                    continue
                if prev_pts is not None and pts - prev_pts > PTS_GAP_S:
                    gaps += 1
                last = prev_pts = pts
                try:
                    preds, ms = service.classify(frame.to_ndarray(format="bgr24"))
                    obs.append(Obs(m.session_time(pts), preds["p1"].raw, preds["p1"].confidence,
                                   preds["p2"].raw, preds["p2"].confidence))
                    infer.append(ms)
                except Exception:
                    errors += 1
                    obs.append(Obs(m.session_time(pts), None, None, None, None))
                analyzed += 1
                if analyzed % 30 == 0:
                    _check(cancel)
                    if progress:
                        progress(min(1.0, (done + pts - m.video_start) / span), f"{m.session.stem} {pts:.0f}s")
            done += m.video_end - m.video_start
    wall = time.perf_counter() - t_wall
    stats = {"frames_decoded": decoded, "frames_analyzed": analyzed, "frames_without_pts": no_pts,
             "pts_gaps_over_200ms": gaps, "frame_errors": errors, "analysis_hz": float(hz),
             "wall_seconds": round(wall, 2), "frames_per_wall_second": round(analyzed / wall, 1) if wall else None,
             "inference_ms": ({"p50": round(float(np.percentile(infer, 50)), 2),
                               "p95": round(float(np.percentile(infer, 95)), 2)} if infer else None)}
    return out, stats


# --------------------------------------------------------------------------- #
# Orquestração
# --------------------------------------------------------------------------- #
@dataclass
class Plan:
    videos: list                      # [VideoInfo]
    events: dict                      # {nome do vídeo: [eventos de áudio]}
    mappings: list                    # [Mapping] (um por game por vídeo em que ele aparece)
    messages: list = field(default_factory=list)


class ImportJob:
    """analyze() não escreve nada. apply() grava de forma transacional só os mapeamentos aceitos."""

    def __init__(self, out_dir: Path | str, videos: list, health_cfg: dict | None = None, exclude: tuple = (),
                 service: HealthService | None = None, detector_factory=None):
        self.out_dir = Path(out_dir)
        self.videos = [Path(v) for v in videos]
        self.hcfg = dict(health_cfg or {})
        self.exclude = tuple(exclude)
        self.service = service
        self.detector_factory = detector_factory

    def analyze(self, progress=None, cancel=None) -> Plan:
        messages = store.recover(self.out_dir)
        sessions = load_sessions(self.out_dir, self.exclude)
        plan = Plan([], {}, [], messages)
        if not sessions:
            plan.messages.append("nenhum game encontrado na pasta de saída")
        chosen: dict[str, Mapping] = {}
        for n, path in enumerate(self.videos):
            info = probe_video(path)
            plan.videos.append(info)
            plan.messages += [f"{path.name}: {w}" for w in info.warnings]
            sub = (lambda f, t, n=n: progress((n + f) / len(self.videos), t)) if progress else None
            peak: list = []
            events = (detect_video_rounds(path, sub, cancel, self.detector_factory() if self.detector_factory
                                          else None, peak) if info.has_audio else [])
            self._last_peak = peak[0] if peak else 1.0
            plan.events[path.name] = events
            if info.has_audio and not events and getattr(self, "_last_peak", 1.0) < 1e-4:
                plan.messages.append(f"{path.name}: a trilha de áudio está muda (sem o som do jogo); "
                                     "sem âncoras só é possível o alinhamento manual")
            for m in align(sessions, events, info.duration):
                m.video = path
                cur = chosen.get(m.session.stem)
                if cur is None or cur.status == "unmapped":
                    chosen[m.session.stem] = m
                elif m.status != "unmapped":
                    cur.status, cur.note = "ambiguous", "o game aparece em mais de um vídeo; confirme qual"
        plan.mappings = [chosen[s.stem] for s in sessions if s.stem in chosen]
        for info in plan.videos:                        # trechos do vídeo que não pertencem a nenhum game
            used = sorted((m.video_start, m.video_end) for m in plan.mappings
                          if m.video == info.path and m.video_start is not None and m.status != "unmapped")
            free, pos = [], 0.0
            for a, b in used + [(info.duration, info.duration)]:
                if a - pos >= 5.0:
                    free.append(f"{pos:.0f}-{a:.0f} s")
                pos = max(pos, b)
            if free and used:
                plan.messages.append(f"{info.path.name}: trechos sem game correspondente (nada é escrito para "
                                     f"eles): {', '.join(free)}")
        return plan

    def _ensure_service(self) -> HealthService:
        if self.service is None:
            h = self.hcfg
            cfg = load_config(h.get("config_path") or None, h.get("temporal") or None)
            self.service = HealthService(h.get("model_path") or None, cfg, h.get("device") or "auto")
        return self.service.start()

    def apply(self, plan: Plan, accepted: list[Mapping] | None = None, progress=None, cancel=None) -> dict:
        """Grava os games aceitos (padrão: só os inequívocos). Tudo ou nada: cancelamento/erro não deixa parcial."""
        accepted = [m for m in (plan.mappings if accepted is None else accepted)
                    if m.b is not None and (m.auto_ok or m.confirmed) and m.coverage > 0]
        report = {"written": [], "skipped": [], "messages": list(plan.messages)}
        chosen = {id(m) for m in accepted}
        for m in plan.mappings:
            if id(m) not in chosen:
                report["skipped"].append({"session": m.session.stem, "status": m.status, "reason": m.note})
        if not accepted:
            return report
        service = self._ensure_service()
        hz = float(self.hcfg.get("import_fps") or self.hcfg.get("fps") or 30)
        max_age = float(self.hcfg.get("max_sample_age_ms") or DEFAULT_MAX_AGE_MS)
        infos = {v.path: v for v in plan.videos}
        staged: list[store.Staged] = []
        try:
            by_video: dict[Path, list[Mapping]] = {}
            for m in accepted:
                by_video.setdefault(m.video, []).append(m)
            for n, (video, maps) in enumerate(by_video.items()):
                sub = (lambda f, t, n=n: progress(0.9 * (n + f) / len(by_video), t)) if progress else None
                observations, stats = analyze_video(video, service, maps, hz, sub, cancel)
                info = infos[video]
                for m in maps:
                    _check(cancel)
                    obs = observations.get(m.session.stem, [])
                    block = base_block("video_import", "complete" if m.coverage >= 0.999 else "partial", "video")
                    block.update(service.info())
                    block.update({
                        "video": {"file": video.name, "duration_s": round(info.duration, 3),
                                  "resolution": [info.width, info.height], "avg_fps": info.fps},
                        "clock": {"domain": "video PTS mapped to the input clock",
                                  "mapping": "session_time_s = a * pts_s + b_s - session_t0_s"},
                        "alignment": {
                            "status": m.status, "confirmed_by_user": m.confirmed, "method": (
                                "manual offset" if m.status == "manual" else "audio anchors (round detector on "
                                "the video's own audio track) matched to rounds/round_ends of the capture"),
                            "a": m.a, "b_s": round(m.b, 6), "drift_ppm": m.drift_ppm,
                            "anchors_matched": m.matched, "anchors_total": m.anchors,
                            "residual_max_s": m.residual_max, "residual_rms_s": m.residual_rms,
                            "session_start_in_video_s": round((m.session.t0_abs - m.b) / m.a, 3),
                            "video_start_s": round(m.video_start, 3), "video_end_s": round(m.video_end, 3),
                            "session_coverage": m.coverage, "note": m.note},
                        "stats": dict(stats)})
                    st = store.stage_session(m.session.csv_path, obs, block, service.config["temporal"], max_age,
                                             "video", cancel)
                    staged.append(st)
                    report["written"].append({"session": m.session.stem, "video": video.name,
                                              "alignment": m.status, "coverage": m.coverage,
                                              "samples": len(obs), **st.stats})
            _check(cancel)
            if progress:
                progress(0.95, "writing")
            store.commit(staged)                        # daqui em diante não é cancelável (só renomeações)
        except BaseException:
            for st in staged:
                st.discard()
            store.recover(self.out_dir)
            raise
        if progress:
            progress(1.0, "done")
        return report


# --------------------------------------------------------------------------- #
# Linha de comando (diagnóstico do alinhamento; não cria arquivos)
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Importa a gravação e enriquece os arquivos existentes dos games.")
    p.add_argument("data_dir")
    p.add_argument("videos", nargs="+")
    p.add_argument("--apply", action="store_true", help="grava os games com alinhamento inequívoco")
    p.add_argument("--device", default="auto")
    p.add_argument("--fps", type=float, default=30.0)
    args = p.parse_args(argv)
    job = ImportJob(args.data_dir, args.videos, {"device": args.device, "fps": args.fps})
    plan = job.analyze(lambda f, t: print(f"\r{f * 100:5.1f}% {t:<40}", end="", flush=True))
    print()
    for msg in plan.messages:
        print("!", msg)
    for name, events in plan.events.items():
        print(f"{name}: {len(events)} marcadores de áudio")
    for m in plan.mappings:
        rng = "" if m.video_start is None else f" vídeo {m.video_start:8.2f}-{m.video_end:8.2f}s cob {m.coverage:.0%}"
        print(f"  {m.session.stem:32s} {m.status:9s}{rng}  {m.note}")
    if not args.apply:
        return 0
    try:
        report = job.apply(plan, progress=lambda f, t: print(f"\r{f * 100:5.1f}% {t:<40}", end="", flush=True))
    except (HealthUnavailable, ImportProblem, store.EnrichmentError) as exc:
        print("\nERRO:", exc)
        return 1
    print()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
