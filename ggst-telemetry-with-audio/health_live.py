"""Modo B: captura de tela simultânea + reconhecimento das barras de vida, em threads próprias.

    thread "HealthGrab"   lê só a faixa da tela que contém as duas barras (MSS), carimba cada frame com
                          time.perf_counter_ns() ANTES da leitura (o MESMO relógio dos inputs e do áudio) e põe numa
                          fila limitada; se a inferência atrasar, o frame mais ANTIGO é descartado (contado).
    thread do worker      modelo carregado uma vez; classifica o frame e entrega a observação bruta ao motor de
                          captura (`sink`), que a roteia pelo instante de AQUISIÇÃO para o game/round certos.

Nada aqui escreve arquivo nem toca no pygame. Qualquer falha (dependência, GPU, tela) só marca o módulo como
indisponível: a captura de inputs continua. A tela só é lida enquanto há gravação (ou num teste de calibração).
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QThread, Signal

from health_filter import UNKNOWN
from health_service import PLAYERS, HealthService, HealthUnavailable, load_config, roi_box, strip_box

QUEUE_SIZE = 2
RETRY_S = 5.0
MAX_LOAD_TRIES = 3            # depois disso só tenta de novo quando a configuração mudar


def list_monitors() -> list[dict]:
    """[{index, left, top, width, height}] dos monitores (índices do MSS, 1 = primário). Vazio se indisponível."""
    try:
        import mss
        with mss.mss() as sct:
            return [{"index": i, **{k: int(m[k]) for k in ("left", "top", "width", "height")}}
                    for i, m in enumerate(sct.monitors) if i >= 1]
    except Exception:
        return []


def parse_region(value) -> dict | None:
    """[left, top, width, height] (lista ou texto "l,t,w,h") -> dict do MSS; None se vazio/inválido."""
    if isinstance(value, str):
        value = [v for v in value.replace(";", ",").split(",") if v.strip()]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        left, top, width, height = (int(float(v)) for v in value)
    except (TypeError, ValueError):
        return None
    if width < 64 or height < 64:
        return None
    return {"left": left, "top": top, "width": width, "height": height}


def resolve_area(sct, hcfg: dict) -> dict:
    """Área de jogo na tela: região calibrada, se houver; senão o monitor inteiro (janela sem bordas)."""
    region = parse_region(hcfg.get("region"))
    if region:
        return region
    mons = sct.monitors
    idx = int(hcfg.get("monitor") or 1)
    if not 1 <= idx < len(mons):
        idx = 1
    return {k: int(mons[idx][k]) for k in ("left", "top", "width", "height")}


def _pcts(values) -> dict | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {"p50": round(float(np.percentile(arr, 50)), 2), "p95": round(float(np.percentile(arr, 95)), 2),
            "max": round(float(arr.max()), 2)}


class ScreenHealthWorker(QThread):
    status = Signal(str, bool)            # texto, ok?
    test_ready = Signal(dict)             # resultado do teste de calibração

    def __init__(self, cfg: dict, sink=None, service_factory=None, grabber=None):
        """sink(t_ns, p1_raw, p1_conf, p2_raw, p2_conf): chamado na thread do worker, não pode bloquear.
        service_factory / grabber: injeção para testes e fonte simulada."""
        super().__init__()
        self.hcfg = dict(cfg.get("health", {}))
        self.sink = sink or (lambda *a: None)
        self._service_factory = service_factory or self._make_service
        self._grabber = grabber
        self.cmds: queue.Queue = queue.Queue()
        self.frames: queue.Queue = queue.Queue(maxsize=QUEUE_SIZE)
        self.lock = threading.Lock()
        self._alive = True
        self.enabled = self.hcfg.get("mode") == "screen"
        self.service: HealthService | None = None
        self.error = ""
        self._last_try = 0.0
        self._tries = 0
        self._info: dict | None = None
        # sessão
        self.epoch = 0                    # muda em toda fronteira (game/round): frames antigos não tocam o filtro
        self._filter_epoch = -1
        self._grab_on = threading.Event()
        self._session_on = False
        self._grab_thread: threading.Thread | None = None
        self._capture: dict = {}
        self._reset_stats()
        self.latest = {p: UNKNOWN for p in PLAYERS}

    # ---- API (qualquer thread) ------------------------------------------------
    def cmd(self, *args) -> None:
        self.cmds.put(args)

    def stop(self) -> None:
        self._alive = False

    def session_info(self) -> dict:
        """Parâmetros que o SessionWriter grava nos metadados ao abrir os arquivos do game."""
        with self.lock:
            info, error = self._info, self.error
        h = self.hcfg
        out = {"mode": "screen", "available": info is not None, "error": error,
               "max_age_ms": float(h.get("max_sample_age_ms", 200)),
               "temporal": (info or {}).get("config", {}).get("temporal") or h.get("temporal") or None,
               "block": {**(info or {}),
                         "clock": {"domain": "time.perf_counter_ns (same clock as inputs and audio markers)",
                                   "sample_timestamp": "taken right before the screen grab (acquisition)"},
                         "capture": {"backend": "mss", "monitor": h.get("monitor", 1), "region": h.get("region"),
                                     "target_hz": float(h.get("fps", 30))}}}
        return out

    def session_started(self, t0_ns: int) -> None:
        """Novo game: filtros e estatísticas zerados, captura de tela ligada. Não bloqueia."""
        with self.lock:
            self.epoch += 1
            self._reset_stats()
        self._session_on = True
        if self.enabled and self.service is not None:
            self._start_grab()                         # se o modelo ainda está carregando, o laço liga depois

    def session_stopped(self) -> tuple[dict, str]:
        """Fim do game: desliga a captura de tela e devolve (estatísticas, erro)."""
        self._session_on = False
        self._grab_on.clear()
        with self.lock:
            self.epoch += 1
            return self._stats(), self.error

    def boundary(self) -> None:
        """Fronteira de round confirmada pelo áudio: o filtro ao vivo recomeça do zero."""
        with self.lock:
            self.epoch += 1

    def snapshot(self) -> dict:
        with self.lock:
            st = self._stats() if self._grab_on.is_set() else {}
            return {"enabled": self.enabled, "ready": self._info is not None, "error": self.error,
                    "active": self._grab_on.is_set(), "p1": self.latest["p1"], "p2": self.latest["p2"],
                    "hz": st.get("effective_hz"), "dropped": st.get("frames_dropped", 0),
                    "latency_p95": (st.get("latency_ms") or {}).get("p95"), "device": (self._info or {}).get(
                        "model", {}).get("device", "")}

    # ---- estatísticas -----------------------------------------------------------
    def _reset_stats(self) -> None:
        self.n_grabbed = self.n_dropped = self.n_processed = self.n_errors = self.n_grab_errors = self.n_late = 0
        self.t_first = self.t_last = None
        self.proc_ms: deque = deque(maxlen=20000)
        self.infer_ms: deque = deque(maxlen=20000)
        self.latency_ms: deque = deque(maxlen=20000)

    def _stats(self) -> dict:
        span = (self.t_last - self.t_first) / 1e9 if self.t_first is not None and self.t_last else 0.0
        return {"target_hz": float(self.hcfg.get("fps", 30)),
                "effective_hz": round((self.n_processed - 1) / span, 2) if span > 0 and self.n_processed > 1 else None,
                "frames_grabbed": self.n_grabbed, "frames_dropped": self.n_dropped,
                "frames_processed": self.n_processed, "frame_errors": self.n_errors,
                "grab_errors": self.n_grab_errors, "late_grabs": self.n_late,
                "processing_ms": _pcts(self.proc_ms), "inference_ms": _pcts(self.infer_ms),
                "latency_ms": _pcts(self.latency_ms), "capture_area": self._capture.get("area"),
                "capture_strip": self._capture.get("strip")}

    # ---- captura de tela (thread própria) ---------------------------------------
    def _start_grab(self) -> None:
        self._grab_on.set()
        if self._grab_thread is not None and self._grab_thread.is_alive():
            return                                     # se ela estiver saindo, o laço do worker religa em seguida
        self._grab_thread = threading.Thread(target=self._grab_loop, name="HealthGrab", daemon=True)
        self._grab_thread.start()

    def _push(self, item) -> None:
        try:
            self.frames.put_nowait(item)
        except queue.Full:
            try:
                self.frames.get_nowait()               # descarta o MAIS ANTIGO: latência baixa vale mais
                with self.lock:
                    self.n_dropped += 1
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait(item)
            except queue.Full:
                with self.lock:
                    self.n_dropped += 1

    def _grab_loop(self) -> None:
        if self._grabber is not None:
            return self._grab_with(self._grabber)
        while self._grab_on.is_set() and self._alive:
            try:
                import mss
                with mss.mss() as sct:
                    cfg = self.service.config if self.service is not None else load_config(
                        self.hcfg.get("config_path") or None)
                    area = resolve_area(sct, self.hcfg)
                    x1, y1, x2, y2 = strip_box(area["width"], area["height"], cfg["roi"])
                    rect = {"left": area["left"] + x1, "top": area["top"] + y1, "width": x2 - x1, "height": y2 - y1}
                    boxes = {p: roi_box(area["width"], area["height"], cfg["roi"][p]) for p in PLAYERS}
                    rel = {p: (b[0] - x1, b[1] - y1, b[2] - x1, b[3] - y1, bool(cfg["roi"][p].get("flip")))
                           for p, b in boxes.items()}
                    self._capture = {"area": [area["left"], area["top"], area["width"], area["height"]],
                                     "strip": [rect["left"], rect["top"], rect["width"], rect["height"]]}

                    def grab():
                        return np.asarray(sct.grab(rect))[:, :, :3]

                    self._grab_with(grab, rel)
            except Exception as exc:                   # tela indisponível, monitor removido, mss ausente...
                with self.lock:
                    self.n_grab_errors += 1
                    self.error = f"screen capture failed: {exc}"
                self.status.emit(f"Health: screen capture failed ({exc}). Inputs keep recording.", False)
                for _ in range(20):                    # tenta de novo em ~2 s, sem prender o encerramento
                    if not (self._grab_on.is_set() and self._alive):
                        return
                    time.sleep(0.1)

    def _grab_with(self, grab, rel=None) -> None:
        period = 1.0 / max(1.0, min(240.0, float(self.hcfg.get("fps", 30) or 30)))
        nxt = time.perf_counter()
        while self._grab_on.is_set() and self._alive:
            epoch = self.epoch
            t_ns = time.perf_counter_ns()              # instante de aquisição (relógio dos inputs)
            strip = grab()
            with self.lock:
                self.n_grabbed += 1
            self._push((t_ns, strip, rel, epoch))
            nxt += period
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -period:                      # atrasou mais de um período: não tenta "recuperar"
                nxt = time.perf_counter()
                with self.lock:
                    self.n_late += 1

    # ---- serviço ------------------------------------------------------------------
    def _make_service(self) -> HealthService:
        h = self.hcfg
        cfg = load_config(h.get("config_path") or None, h.get("temporal") or None)
        return HealthService(h.get("model_path") or None, cfg, h.get("device") or "auto")

    def _ensure_service(self, force: bool = False) -> bool:
        """Carrega o modelo. NUNCA durante uma gravação: importar torch disputa o interpretador com a thread de
        inputs (medido: intervalos de até centenas de ms). Se o modelo não estava pronto, o game fica sem vida."""
        if self.service is not None:
            return True
        if not force and (self._session_on or self._tries >= MAX_LOAD_TRIES
                          or time.monotonic() - self._last_try < RETRY_S):
            return False
        self._last_try = time.monotonic()
        self._tries += 1
        self.status.emit("Health: loading model…", True)
        try:
            svc = self._service_factory()
            svc.start()
        except HealthUnavailable as exc:
            self._fail(str(exc))
            return False
        except Exception as exc:                       # erro inesperado de GPU/driver: nunca derruba o app
            self._fail(f"{type(exc).__name__}: {exc}")
            return False
        self.service = svc
        self._tries = 0
        with self.lock:
            self._info, self.error = svc.info(), ""
        self.status.emit(f"● Health ready ({'GPU' if svc.device != 'cpu' else 'CPU'}) · "
                         f"{self.hcfg.get('fps', 30)} Hz target", True)
        return True

    def _fail(self, text: str) -> None:
        with self.lock:
            self._info, self.error = None, text
        self.status.emit(f"Health unavailable: {text}. Inputs keep recording.", False)

    def _drop_service(self) -> None:
        if self.service is not None:
            try:
                self.service.close()
            except Exception:
                pass
        self.service = None
        with self.lock:
            self._info = None

    # ---- comandos -------------------------------------------------------------------
    def _handle(self, c: tuple) -> None:
        if c[0] == "config":                           # preferências alteradas na interface
            self.hcfg = dict(c[1])
            enabled = self.hcfg.get("mode") == "screen"
            self._drop_service()                       # modelo/dispositivo/ROI podem ter mudado
            self._last_try, self._tries = 0.0, 0
            self.enabled = enabled
            if not enabled:
                self._session_on = False
                self._grab_on.clear()
                with self.lock:
                    self.error = ""
                    self.latest = {p: UNKNOWN for p in PLAYERS}
                self.status.emit("Health: recording will be imported later (no screen capture)", True)
        elif c[0] == "test":
            self._test()
        elif c[0] == "quit":
            self._alive = False

    def _test(self) -> None:
        """Teste de calibração: UM frame da área configurada, com as ROIs e a predição bruta."""
        out: dict = {"ok": False}
        try:
            if self._session_on:
                raise HealthUnavailable("not available while a match is being captured")
            if not self._ensure_service(force=True):
                raise HealthUnavailable(self.error or "model not loaded")
            import mss
            with mss.mss() as sct:
                area = resolve_area(sct, self.hcfg)
                frame = np.ascontiguousarray(np.asarray(sct.grab(area))[:, :, :3])
            preds, ms = self.service.classify(frame)
            out = {"ok": True, "frame": frame, "inference_ms": round(ms, 2), "area": area,
                   "boxes": {p: roi_box(frame.shape[1], frame.shape[0], self.service.config["roi"][p])
                             for p in PLAYERS},
                   "preds": {p: {"raw": preds[p].raw, "confidence": preds[p].confidence,
                                 "probabilities": preds[p].probabilities} for p in PLAYERS},
                   "device": self.service.device}
        except Exception as exc:
            out = {"ok": False, "error": str(exc)}
        if not self.enabled:
            self._drop_service()
        self.test_ready.emit(out)

    # ---- laço -------------------------------------------------------------------------
    def _process(self, item) -> None:
        t_ns, strip, rel, epoch = item
        started = time.perf_counter()
        svc = self.service
        try:
            if svc is None:
                raise HealthUnavailable("model not loaded")
            if rel is None:                            # fonte simulada: frame inteiro da área de jogo
                crops = None
            else:
                crops = {}
                for p, (x1, y1, x2, y2, flip) in rel.items():
                    crop = strip[y1:y2, x1:x2]
                    crops[p] = np.ascontiguousarray(crop[:, ::-1] if flip else crop)
            current = epoch == self.epoch
            if current and self._filter_epoch != epoch:
                svc.reset()
                self._filter_epoch = epoch
            if current:
                sample = (svc.process(strip, t_ns / 1e9) if crops is None
                          else svc.process_crops(crops, t_ns / 1e9))
                raws = (sample.p1.raw, sample.p1.confidence, sample.p2.raw, sample.p2.confidence)
                infer = sample.inference_ms
                with self.lock:
                    self.latest = {"p1": sample.p1.state, "p2": sample.p2.state}
            else:                                      # frame de antes da fronteira: só a predição bruta
                preds, infer = svc.classify(strip) if crops is None else svc.classify_crops(crops)
                raws = (preds["p1"].raw, preds["p1"].confidence, preds["p2"].raw, preds["p2"].confidence)
            self.sink(t_ns, *raws)
            done = time.perf_counter()
            with self.lock:
                self.n_processed += 1
                if self.t_first is None:
                    self.t_first = t_ns
                self.t_last = t_ns
                self.proc_ms.append((done - started) * 1000)
                self.infer_ms.append(infer)
                self.latency_ms.append((time.perf_counter_ns() - t_ns) / 1e6)
        except Exception as exc:
            with self.lock:
                self.n_errors += 1
                first = self.n_errors == 1
                self.error = f"inference failed: {exc}"
            self.sink(t_ns, None, None, None, None)    # lacuna registrada; a linha fica unknown
            if first:
                self.status.emit(f"Health: inference failed ({exc}). Inputs keep recording.", False)

    def run(self) -> None:
        while self._alive:
            while True:
                try:
                    self._handle(self.cmds.get_nowait())
                except queue.Empty:
                    break
                except Exception as exc:
                    self.status.emit(f"Health: {exc}", False)
            if self.enabled and self.service is None:
                self._ensure_service()
            if (self._session_on and self.enabled and self.service is not None
                    and (self._grab_thread is None or not self._grab_thread.is_alive())):
                self._start_grab()
            try:
                item = self.frames.get(timeout=0.1)
            except queue.Empty:
                continue
            self._process(item)
        self._grab_on.clear()
        self._drop_service()
