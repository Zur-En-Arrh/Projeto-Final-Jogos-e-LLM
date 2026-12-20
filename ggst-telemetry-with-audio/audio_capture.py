"""Captura do áudio do jogo (loopback do Windows/WASAPI, ou seja, o que sai pelas caixas/fone do PC) e
detecção de rounds. Roda em thread própria, separada da leitura dos controles.

Os marcadores saem com horário em `time.perf_counter_ns()` — o MESMO relógio da gravação de inputs —,
então o corte dos arquivos por round fica alinhado mesmo com a latência da detecção (3–6 s).
"""
from __future__ import annotations

import queue
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QThread, Signal
from scipy import signal

import audio_rounds as ar


def list_loopback_devices() -> list[str]:
    """Nomes dos dispositivos de saída que podem ser capturados (loopback). Vazio fora do Windows."""
    if sys.platform != "win32":
        return []
    try:
        import pyaudiowpatch as pa
        p = pa.PyAudio()
        try:
            return [d["name"] for d in p.get_loopback_device_info_generator()]
        finally:
            p.terminate()
    except Exception:
        return []


class AudioWorker(QThread):
    status = Signal(str, bool)       # texto, ok?
    devices_ready = Signal(list)
    round_event = Signal(dict)       # {kind, t_ns, round, conf, fight_ns, note}

    def __init__(self, cfg: dict):
        super().__init__()
        a = cfg.get("audio", {})
        self.enabled = bool(a.get("enabled", False))
        self.device = a.get("device", "")
        self.cmds: queue.Queue = queue.Queue()
        self.blocks: queue.Queue = queue.Queue(maxsize=400)
        self._alive = True
        self._pa = None
        self._stream = None
        self.det: ar.RoundDetector | None = None
        self.t0_ns: int | None = None
        self.n_in = 0                # amostras de entrada recebidas (incluindo silêncio de preenchimento)
        self.sr_in = 48000
        self.ch = 2
        self.ch = 2
        self._acc: list[np.ndarray] = []
        self._acc_len = 0
        self._pending_reset = False

    # ---- API ----------------------------------------------------------------
    def cmd(self, *args) -> None:
        self.cmds.put(args)

    def stop(self) -> None:
        self._alive = False

    # ---- captura (callback do PortAudio: só enfileira) ------------------------
    def _callback(self, in_data, frame_count, time_info, status_flags):
        try:
            self.blocks.put_nowait((in_data, time.perf_counter_ns()))
        except queue.Full:
            pass
        import pyaudiowpatch as pa
        return (None, pa.paContinue)

    def _open(self) -> None:
        import pyaudiowpatch as pa
        p = pa.PyAudio()
        try:
            wasapi = p.get_host_api_info_by_type(pa.paWASAPI)
            target = None
            if self.device:
                for d in p.get_loopback_device_info_generator():
                    if d["name"] == self.device:
                        target = d
                        break
            if target is None:
                spk = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
                if not spk.get("isLoopbackDevice"):
                    for d in p.get_loopback_device_info_generator():
                        if spk["name"] in d["name"]:
                            target = d
                            break
                else:
                    target = spk
            if target is None:
                raise RuntimeError("no loopback device found")
            self.sr_in = int(target["defaultSampleRate"])
            self.ch = int(target["maxInputChannels"])
            self._stream = p.open(format=pa.paInt16, channels=self.ch, rate=self.sr_in, input=True,
                                  input_device_index=target["index"], frames_per_buffer=int(self.sr_in * 0.05),
                                  stream_callback=self._callback)
            self._pa = p
            self._dev_name = target["name"]
        except Exception:
            p.terminate()
            raise
        self.det = ar.RoundDetector()
        self.t0_ns, self.n_in, self._acc, self._acc_len = None, 0, [], 0
        while not self.blocks.empty():
            self.blocks.get_nowait()
        mode = "speech recognition on" if self.det.asr_available else "pocketsphinx missing: reduced mode"
        self.status.emit(f"● Listening: {self._dev_name} ({mode})", True)

    def _close(self) -> None:
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
            if self._pa is not None:
                self._pa.terminate()
        except Exception:
            pass
        self._stream = self._pa = None

    # ---- processamento --------------------------------------------------------
    def process_block(self, pcm: bytes, now_ns: int, ch: int | None = None, sr: int | None = None) -> None:
        """Um bloco int16 intercalado. Preenche lacunas (o loopback não entrega nada quando está mudo)."""
        ch = ch or self.ch
        sr = sr or self.sr_in
        x = np.frombuffer(pcm, dtype=np.int16).reshape(-1, ch).astype(np.float32).mean(axis=1) / 32768.0
        if self.t0_ns is None:
            self.t0_ns = now_ns - int(len(x) / sr * 1e9)
        expected = int((now_ns - self.t0_ns) * sr / 1e9)
        gap = expected - (self.n_in + len(x))
        if gap > 0.3 * sr:                      # lacuna > 300 ms: preenche com silêncio
            x = np.concatenate([np.zeros(gap, dtype=np.float32), x])
        self.n_in += len(x)
        self._acc.append(x)
        self._acc_len += len(x)
        if self._acc_len >= sr // 4:            # processa a cada ~250 ms
            chunk = np.concatenate(self._acc)
            self._acc, self._acc_len = [], 0
            self._feed(chunk, sr)

    def _feed(self, chunk: np.ndarray, sr: int) -> None:
        from math import gcd
        g = gcd(ar.SR, sr)
        y = signal.resample_poly(chunk, ar.SR // g, sr // g).astype(np.float32)
        if self._pending_reset:
            self._pending_reset = False
            self.det.reset()
        for ev in self.det.push(y):
            self._emit(ev)

    def _emit(self, ev: ar.RoundEvent) -> None:
        d = ev.as_dict()
        d["t_ns"] = self.t0_ns + int(ev.t * 1e9)
        d["fight_ns"] = None if ev.fight_t is None else self.t0_ns + int(ev.fight_t * 1e9)
        self.round_event.emit(d)

    # ---- laço -----------------------------------------------------------------
    def run(self) -> None:
        self.devices_ready.emit(list_loopback_devices())
        last_try = 0.0
        while self._alive:
            while True:
                try:
                    c = self.cmds.get_nowait()
                except queue.Empty:
                    break
                if c[0] == "enable":
                    self.enabled = bool(c[1])
                    if not self.enabled:
                        self._close()
                        self.status.emit("Game audio off", True)
                elif c[0] == "device":
                    self.device = c[1]
                    self._close()
                    last_try = 0.0
                elif c[0] == "reset":
                    self._pending_reset = True
                elif c[0] == "quit":
                    self._alive = False
            if self.enabled and self._stream is None and time.time() - last_try > 3.0:
                last_try = time.time()
                if sys.platform != "win32":
                    self.status.emit("Game audio capture only works on Windows", False)
                else:
                    try:
                        self._open()
                    except ImportError:
                        self.status.emit("Missing package: pip install PyAudioWPatch", False)
                    except Exception as exc:
                        self.status.emit(f"Could not capture game audio: {exc}", False)
            try:
                pcm, now_ns = self.blocks.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self.process_block(pcm, now_ns)
            except Exception as exc:                   # erro no detector não pode derrubar o app
                self.status.emit(f"Audio detector error: {exc}", False)
        self._close()
