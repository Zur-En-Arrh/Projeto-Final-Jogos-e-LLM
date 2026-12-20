"""Motor de captura: leitura dos controles (thread própria), gravação e rebind.

Toda chamada ao pygame acontece dentro da thread `InputWorker`. A interface só
conversa com ela por comandos (`worker.cmd(...)`), sinais Qt e `snapshot()`.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

# Devem ser definidas ANTES de importar o pygame.
# - BACKGROUND_EVENTS: controles Xbox só enviam entrada para a janela em foco; o foco é do jogo.
# O driver de vídeo do SDL NÃO é forçado: usa o padrão do sistema (config.json > advanced pode mudar).
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
# - JOYSTICK_WGI=0: o driver Windows.Gaming.Input do SDL só entrega entrada ao app em primeiro plano
#   (e um app sem janela do SDL, como um script de console, não recebe nada). Sem ele o SDL usa
#   XInput/RawInput, que leem o controle mesmo com o jogo em foco. config.json > advanced pode sobrescrever.
os.environ.setdefault("SDL_JOYSTICK_WGI", "0")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402
from PySide6.QtCore import QThread, Signal  # noqa: E402

from session_writer import SessionWriter  # noqa: E402
from config import (AXIS_THRESHOLD, BUTTONS, DIRECTIONS, FRAME_RATE, INPUTS, SAMPLE_HZ,  # noqa: E402
                    SLOTS, slug_first)

HEALTH_DRAIN_NS = 750_000_000      # espera máxima por resultados de vida em trânsito ao fechar um game

_user32 = None
if sys.platform == "win32":
    try:
        import ctypes
        _user32 = ctypes.windll.user32
    except Exception:  # pragma: no cover
        _user32 = None


# --------------------------------------------------------------------------- #
# Leitura de estado
# --------------------------------------------------------------------------- #
def joy_guid(joy) -> str:
    try:
        return joy.get_guid()
    except AttributeError:
        return ""


def binding_active(joy, binding: dict | None) -> bool:
    if not binding:
        return False
    typ, idx = binding.get("type"), int(binding.get("index", -1))
    if typ == "button" and 0 <= idx < joy.get_numbuttons():
        return bool(joy.get_button(idx))
    if typ == "hat" and 0 <= idx < joy.get_numhats():
        x, y = joy.get_hat(idx)
        return x == binding.get("x", 0) and y == binding.get("y", 0)
    if typ == "axis" and 0 <= idx < joy.get_numaxes():
        return joy.get_axis(idx) * int(binding.get("direction", 1)) >= AXIS_THRESHOLD
    return False


def read_slot_state(joy, cfg: dict) -> dict[str, bool]:
    mapping = cfg["mapping"]
    movement = cfg["movement"]
    dz = max(cfg["deadzone"] / 100.0, 0.05)
    st = {n: False for n in INPUTS}
    for name in BUTTONS:
        st[name] = binding_active(joy, mapping.get(name))
    if movement == "Custom":
        for name in DIRECTIONS:
            st[name] = binding_active(joy, mapping.get(name))
        return st
    if movement in ("D-pad + stick", "D-pad only") and joy.get_numhats() > 0:
        x, y = joy.get_hat(0)
        st["LEFT"] |= x < 0
        st["RIGHT"] |= x > 0
        st["UP"] |= y > 0
        st["DOWN"] |= y < 0
    if movement in ("D-pad + stick", "Stick only") and joy.get_numaxes() >= 2:
        ax, ay = joy.get_axis(0), joy.get_axis(1)
        st["LEFT"] |= ax < -dz
        st["RIGHT"] |= ax > dz
        st["UP"] |= ay < -dz
        st["DOWN"] |= ay > dz
    return st


def numpad(state: dict[str, bool]) -> int:
    """Direção em notação numérica (1-9, 5 = neutro). Esquerda+direita se anulam."""
    h = int(state["RIGHT"]) - int(state["LEFT"])
    v = int(state["UP"]) - int(state["DOWN"])
    return {(-1, 1): 7, (0, 1): 8, (1, 1): 9, (-1, 0): 4, (0, 0): 5,
            (1, 0): 6, (-1, -1): 1, (0, -1): 2, (1, -1): 3}[(h, v)]


# --------------------------------------------------------------------------- #
# Captura de um botão/direção (rebind) como máquina de estados não bloqueante
# --------------------------------------------------------------------------- #
class Capture:
    TIMEOUT_NS = int(20e9)

    def __init__(self, slot: str, target: str, now: int):
        self.slot, self.target = slot, target
        self.started = now
        self.phase = "release"
        self.phase_t = now
        self.base: list[float] = []
        self.combo_since: int | None = None

    def step(self, joy, now: int):
        """Retorna ("done", resultado), ("fail", None) ou None (continua)."""
        if now - self.started > self.TIMEOUT_NS:
            return ("fail", None)
        nb, nh, na = joy.get_numbuttons(), joy.get_numhats(), joy.get_numaxes()
        if self.phase == "release":
            # Exige botões/hats soltos por 150 ms antes de escutar.
            if any(joy.get_button(i) for i in range(nb)) or any(joy.get_hat(i) != (0, 0) for i in range(nh)):
                self.phase_t = now
                return None
            if now - self.phase_t < 150_000_000:
                return None
            # Linha de base dos eixos: gatilhos de Xbox repousam em -1 (e movem para +1).
            self.base = [joy.get_axis(i) for i in range(na)]
            self.phase = "listen"
            return None

        if self.target in ("combo",):
            pressed = [i for i in range(nb) if joy.get_button(i)]
            if len(pressed) >= 2:
                if self.combo_since is None:
                    self.combo_since = now
                elif now - self.combo_since >= 250_000_000:
                    return ("done", sorted(pressed)[:2])
            else:
                self.combo_since = None
            return None

        for i in range(nb):
            if joy.get_button(i):
                return ("done", {"type": "button", "index": i})
        for i in range(nh):
            x, y = joy.get_hat(i)
            if x or y:
                return ("done", {"type": "hat", "index": i, "x": x, "y": y})
        for i in range(na):
            delta = joy.get_axis(i) - self.base[i]
            if abs(delta) >= AXIS_THRESHOLD:
                return ("done", {"type": "axis", "index": i, "direction": 1 if delta > 0 else -1})
        return None


# --------------------------------------------------------------------------- #
# Thread de captura
# --------------------------------------------------------------------------- #
class SlotRuntime:
    def __init__(self, slot: str):
        self.slot = slot
        self.joy = None
        self.index = -1
        self.state = {n: False for n in INPUTS}
        self.direction = 5
        self.last_key = None
        self.log: list[dict] = []
        self.activity: deque = deque(maxlen=800)
        self.combo_since: int | None = None
        self.combo_fired = False


class InputWorker(QThread):
    devices_changed = Signal(list, dict)      # [(index, name, guid)], {slot: index | -1}
    capture_done = Signal(str, str, object)   # slot, target, resultado
    capture_failed = Signal(str, str)
    recording_changed = Signal(bool, str)
    files_changed = Signal()
    split_fired = Signal(str)                 # "key" | "controller" | "ui"
    failed = Signal(str)

    def __init__(self, config: dict):
        super().__init__()
        self.lock = threading.Lock()
        self.cmds: queue.Queue = queue.Queue()
        self._alive = True
        self._need_rescan = False
        self.slots = {s: SlotRuntime(s) for s in SLOTS}
        self.cfgs = {}
        self.wanted = {}
        for s in SLOTS:
            p = config["players"][s]
            self.cfgs[s] = {"mapping": dict(p["mapping"]), "movement": p["movement"], "deadzone": p["deadzone"]}
            self.wanted[s] = {"index": -1, "name": p["controller_name"], "guid": p["controller_guid"]}
        self.chars = dict(config["characters"])
        self.out_dir = Path(config["output_dir"])
        sp = config["split"]
        self.split_vk = int(sp["vk"])
        self.combo = list(sp["combo"])
        self.hold_ns = int(sp["hold_ms"] * 1e6)
        os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1" if sp["background"] else "0"
        self.hotkey_suspended = False
        self._key_prev = False
        self.rec: SessionWriter | None = None
        # Telemetria de vida: "import_later" (nada roda na captura) ou "screen" (worker em self.health).
        self.health_mode = str(config.get("health", {}).get("mode") or "import_later")
        self.health = None                      # ScreenHealthWorker (opcional); nunca é chamado de forma bloqueante
        self._closing: list = []                # [SessionWriter, stop_ns, deadline_ns, ended_at] aguardando vida
        self.health_dropped = 0                 # amostras sem game correspondente (descartadas)
        self.capture: Capture | None = None
        self.devices: list = []
        self.t_app = time.perf_counter_ns()
        self.jitter: deque = deque(maxlen=SAMPLE_HZ)
        adv = config.get("advanced", {})
        if adv.get("sdl_video_driver"):
            os.environ["SDL_VIDEODRIVER"] = adv["sdl_video_driver"]
        for key, val in adv.get("sdl_hints", {}).items():
            os.environ[str(key)] = str(val)
        # diagnóstico
        self.diag = False
        self.raw: list = []
        self._last_raw = 0
        self.ev_counts = {"button": 0, "axis": 0, "hat": 0, "added": 0, "removed": 0}
        self.info = ""

    # ---- API usada pela interface ------------------------------------------
    def cmd(self, *args) -> None:
        self.cmds.put(args)

    def stop(self) -> None:
        self._alive = False

    def snapshot(self) -> dict:
        now = time.perf_counter_ns()
        rec = self.rec
        with self.lock:
            data = {
                "now": now,
                "t0": rec.t0 if rec else self.t_app,
                "recording": rec is not None,
                "match_name": rec.path.name if rec else "",
                "match_no": rec.no if rec else 0,
                "jitter_ms": max(self.jitter) if self.jitter else 0.0,
                "raw": list(self.raw),
                "events": dict(self.ev_counts),
                "info": self.info,
            }
            for s in SLOTS:
                sl = self.slots[s]
                data[s] = {
                    "connected": sl.joy is not None,
                    "state": dict(sl.state),
                    "dir": sl.direction,
                    "log": [dict(e) for e in sl.log[-8:]],
                    "activity": list(sl.activity),
                }
        return data

    # ---- comandos (executam na thread) --------------------------------------
    def _drain(self) -> None:
        while True:
            try:
                c = self.cmds.get_nowait()
            except queue.Empty:
                return
            handler = getattr(self, "_c_" + c[0], None)
            if handler:
                try:
                    handler(*c[1:])
                except Exception as exc:  # não derruba a captura por causa de um comando
                    self.failed.emit(f"{c[0]}: {exc}")

    def _c_assign(self, slot, index, name, guid):
        self.wanted[slot] = {"index": index, "name": name, "guid": guid}
        self._resolve()

    def _c_config(self, slot, data):
        changed = (data["mapping"] != self.cfgs[slot]["mapping"] or data["movement"] != self.cfgs[slot]["movement"]
                   or data["deadzone"] != self.cfgs[slot]["deadzone"])
        self.cfgs[slot] = {"mapping": dict(data["mapping"]), "movement": data["movement"],
                           "deadzone": data["deadzone"]}
        if changed and self.rec:
            self.rec.log_mapping(slot, self.cfgs[slot], time.perf_counter_ns())

    def _c_characters(self, chars):
        self.chars = dict(chars)
        if self.rec:
            now = time.perf_counter_ns()
            for s in SLOTS:
                self.rec.set_character(s, chars[s], now)

    def _c_record(self, on):
        if on:
            self._start_recording()
        else:
            self._stop_recording()

    def _c_split(self, source="ui"):
        self._split(source)

    def _c_output_dir(self, path):
        self.out_dir = Path(path)

    def _c_split_key(self, vk):
        self.split_vk = int(vk)

    def _c_split_combo(self, combo):
        self.combo = list(combo)

    def _c_background(self, flag):
        os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1" if flag else "0"

    def _c_hotkey_suspend(self, flag):
        self.hotkey_suspended = bool(flag)

    def _c_capture(self, slot, target):
        if self.slots[slot].joy is None:
            self.capture_failed.emit(slot, target)
            return
        self.capture = Capture(slot, target, time.perf_counter_ns())

    def _c_capture_cancel(self):
        self.capture = None

    def _c_diag(self, flag):
        self.diag = bool(flag)
        if flag:
            for k in self.ev_counts:
                self.ev_counts[k] = 0

    def _c_round_event(self, ev: dict):
        """Marcador de round vindo do detector de áudio (horários em perf_counter_ns, o mesmo relógio da captura)."""
        rec = self.rec
        if not rec:
            return
        now = time.perf_counter_ns()
        if ev["kind"] == "round_start":
            # Duel N: a coluna Round muda a partir do instante do Duel (event), não do instante da detecção (now)
            rec.mark_round(ev.get("round") or 1, max(ev["t_ns"], rec.t0), now, ev.get("fight_ns"),
                           ev.get("conf"), ev.get("note", ""))
        elif ev["kind"] == "round_end" and ev["t_ns"] >= rec.t0:      # fim de round da partida anterior: ignora
            rec.mark_round_end(ev.get("round") or 0, ev["t_ns"], now)

    def _c_quit(self):
        self._alive = False

    # ---- telemetria de vida ----------------------------------------------------
    def _c_health_mode(self, mode):
        self.health_mode = str(mode)            # vale a partir do próximo game (o cabeçalho do CSV já foi escrito)

    def _c_health_obs(self, t_ns, p1_raw, p1_conf, p2_raw, p2_conf):
        """Observação de um frame. Vai para o game cujo intervalo contém o instante de AQUISIÇÃO, nunca
        automaticamente para o arquivo aberto agora."""
        rec = self.rec
        if rec is not None and rec.health_live and t_ns >= rec.t0:
            rec.health_obs(t_ns, p1_raw, p1_conf, p2_raw, p2_conf)
            for item in self._closing:
                item[0].health_seen_ns = max(item[0].health_seen_ns, t_ns)     # nada mais antigo vai chegar
            return
        for item in self._closing:
            if item[0].t0 <= t_ns <= item[1]:
                item[0].health_obs(t_ns, p1_raw, p1_conf, p2_raw, p2_conf)
                return
            if t_ns > item[1]:
                item[0].health_seen_ns = max(item[0].health_seen_ns, t_ns)
        self.health_dropped += 1

    def _health_session(self) -> dict:
        if self.health_mode != "screen":
            return {"mode": self.health_mode}
        if self.health is None:
            return {"mode": "screen", "available": False, "error": "health worker not running"}
        try:
            return self.health.session_info()
        except Exception as exc:
            return {"mode": "screen", "available": False, "error": f"health worker error: {exc}"}

    def _poll_closing(self, now: int, force: bool = False) -> None:
        """Fecha os games que só esperavam resultados de vida em trânsito (drenagem limitada)."""
        for item in self._closing[:]:
            rec, stop_ns, deadline, ended = item
            if force or now >= deadline or rec.health_seen_ns > stop_ns:
                self._closing.remove(item)
                try:
                    rec.close(stop_ns, wait=force, ended=ended)
                except OSError as exc:
                    self.failed.emit(f"Erro ao fechar a sessão: {exc}")
                self.files_changed.emit()

    # ---- dispositivos --------------------------------------------------------
    def _rescan(self) -> None:
        self.devices = []
        for i in range(pygame.joystick.get_count()):
            try:
                self.devices.append(pygame.joystick.Joystick(i))
            except pygame.error:
                continue
        self._resolve()

    def _resolve(self) -> None:
        info = [(i, j.get_name(), joy_guid(j)) for i, j in enumerate(self.devices)]
        used: set[int] = set()
        assign: dict[str, int] = {}
        for s in SLOTS:
            w = self.wanted[s]
            best, best_score = -1, 0.0
            if w["index"] >= 0 or w["name"]:
                for i, name, guid in info:
                    if i in used:
                        continue
                    score = 0.0
                    if w["guid"] and guid == w["guid"]:
                        score += 2
                    if w["name"] and name == w["name"]:
                        score += 1
                    if i == w["index"]:
                        score += 1.5
                    if score > best_score:
                        best, best_score = i, score
            sl = self.slots[s]
            with self.lock:
                sl.joy = self.devices[best] if best >= 0 else None
                sl.index = best
            if best >= 0:
                used.add(best)
            assign[s] = best
        self.devices_changed.emit(info, assign)

    # ---- gravação ------------------------------------------------------------
    def _players_info(self) -> dict:
        out = {}
        for s in SLOTS:
            sl, cfg = self.slots[s], self.cfgs[s]
            ctrl = None
            if sl.joy is not None:
                ctrl = {"index": sl.index, "name": sl.joy.get_name(), "guid": joy_guid(sl.joy)}
            out[s] = {"character": self.chars[s], "controller": ctrl, "movement": cfg["movement"],
                      "deadzone": cfg["deadzone"], "mapping": cfg["mapping"]}
        return out

    def _start_recording(self) -> None:
        if self.rec:
            return
        try:
            self.rec = SessionWriter(self.out_dir, self._players_info(), self.chars, time.perf_counter_ns(),
                                     health=self._health_session())
        except OSError as exc:
            self.failed.emit(f"Não foi possível criar os arquivos da sessão: {exc}")
            return
        if self.rec.health_live and self.health is not None:
            try:
                self.health.session_started(self.rec.t0)
            except Exception as exc:                      # a vida nunca impede a captura de inputs
                self.rec.health_note(error=f"health worker error: {exc}")
        with self.lock:
            for sl in self.slots.values():
                sl.log.clear()
                sl.activity.clear()
                sl.last_key = None
        self.recording_changed.emit(True, str(self.rec.path))
        self.files_changed.emit()

    def _stop_recording(self, background: bool = True) -> None:
        if not self.rec:
            return
        rec, self.rec = self.rec, None
        stop_ns = time.perf_counter_ns()
        if rec.health_live and self.health is not None:
            try:
                stats, error = self.health.session_stopped()
                rec.health_note(stats, error or None)
            except Exception as exc:
                rec.health_note(error=f"health worker error: {exc}")
            # Resultados de frames capturados ANTES do fim ainda podem estar na fila: espera limitada, sem bloquear.
            self._closing.append([rec, stop_ns, stop_ns + HEALTH_DRAIN_NS, datetime.now().astimezone()])
            if not background:
                while self._closing and time.perf_counter_ns() < stop_ns + HEALTH_DRAIN_NS:
                    self._drain_health_only()
                    self._poll_closing(time.perf_counter_ns())
                    time.sleep(0.005)
                self._poll_closing(time.perf_counter_ns(), force=True)
        else:
            try:
                rec.close(stop_ns, wait=not background)   # background: escrita termina em outra thread
            except OSError as exc:
                self.failed.emit(f"Erro ao fechar a sessão: {exc}")
        self.recording_changed.emit(False, "")
        self.files_changed.emit()

    def _drain_health_only(self) -> None:
        """No encerramento do app: consome só as observações de vida pendentes (os demais comandos ficam na fila)."""
        keep = []
        while True:
            try:
                c = self.cmds.get_nowait()
            except queue.Empty:
                break
            if c[0] == "health_obs":
                self._c_health_obs(*c[1:])
            else:
                keep.append(c)
        for c in keep:
            self.cmds.put(c)

    def _split(self, source: str) -> None:
        if self.rec:
            self._stop_recording()
        self._start_recording()
        self.split_fired.emit(source)

    # ---- laço principal ----------------------------------------------------
    def run(self) -> None:
        try:
            pygame.display.init()      # necessário para o pump de eventos (driver dummy, sem janela)
            pygame.joystick.init()
        except Exception as exc:
            self.failed.emit(f"Falha ao iniciar o pygame: {exc}")
            return
        try:
            driver = pygame.display.get_driver()
        except pygame.error:
            driver = "?"
        self.info = (f"pygame {pygame.version.ver} · SDL {'.'.join(map(str, pygame.version.SDL))} · "
                     f"video driver: {driver} · background events: "
                     f"{os.environ.get('SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS', '(unset)')} · "
                     f"WGI: {os.environ.get('SDL_JOYSTICK_WGI', '(default)')}")
        add_ev = getattr(pygame, "JOYDEVICEADDED", None)
        rem_ev = getattr(pygame, "JOYDEVICEREMOVED", None)
        self._rescan()
        period = int(1e9 / SAMPLE_HZ)
        next_sample = time.perf_counter_ns()
        try:
            while self._alive:
                self._drain()
                for ev in pygame.event.get():
                    if ev.type in (add_ev, rem_ev):
                        self._need_rescan = True
                        self.ev_counts["added" if ev.type == add_ev else "removed"] += 1
                    elif ev.type in (pygame.JOYBUTTONDOWN, pygame.JOYBUTTONUP):
                        self.ev_counts["button"] += 1
                    elif ev.type == pygame.JOYAXISMOTION:
                        self.ev_counts["axis"] += 1
                    elif ev.type == pygame.JOYHATMOTION:
                        self.ev_counts["hat"] += 1
                if self._need_rescan:
                    self._need_rescan = False
                    self._rescan()
                now = time.perf_counter_ns()
                self._poll_triggers(now)
                if self._closing:
                    self._poll_closing(now)
                if self.capture:
                    self._step_capture(now)
                if now >= next_sample:
                    self.jitter.append((now - next_sample) / 1e6)
                    self._sample(now)
                    next_sample += period
                    if now - next_sample > period * 5:
                        next_sample = now + period
                if self.diag and now - self._last_raw > 33_000_000:
                    self._last_raw = now
                    self._collect_raw()
                pygame.time.wait(1)
        finally:
            self._stop_recording(background=False)
            self._poll_closing(time.perf_counter_ns(), force=True)
            pygame.quit()

    def _collect_raw(self) -> None:
        """Estado cru de TODOS os controles (independente de mapeamento/atribuição)."""
        raw = []
        for i, j in enumerate(self.devices):
            try:
                raw.append({"index": i, "name": j.get_name(), "guid": joy_guid(j),
                            "nb": j.get_numbuttons(),
                            "buttons": [b for b in range(j.get_numbuttons()) if j.get_button(b)],
                            "axes": [round(j.get_axis(a), 2) for a in range(j.get_numaxes())],
                            "hats": [tuple(j.get_hat(h)) for h in range(j.get_numhats())]})
            except pygame.error:
                continue
        self.raw = raw

    def _poll_triggers(self, now: int) -> None:
        if _user32 is not None and self.split_vk and not self.hotkey_suspended:
            pressed = bool(_user32.GetAsyncKeyState(self.split_vk) & 0x8000)
            if pressed and not self._key_prev:
                self._split("key")
            self._key_prev = pressed
        for sl in self.slots.values():
            if sl.joy is None or len(self.combo) != 2:
                sl.combo_since, sl.combo_fired = None, False
                continue
            try:
                nb = sl.joy.get_numbuttons()
                held = all(0 <= b < nb and sl.joy.get_button(b) for b in self.combo)
            except pygame.error:
                self._need_rescan = True
                continue
            if held:
                if sl.combo_since is None:
                    sl.combo_since = now
                elif not sl.combo_fired and now - sl.combo_since >= self.hold_ns:
                    sl.combo_fired = True
                    self._split("controller")
            else:
                sl.combo_since, sl.combo_fired = None, False

    def _step_capture(self, now: int) -> None:
        cap = self.capture
        joy = self.slots[cap.slot].joy
        if joy is None:
            self.capture = None
            self.capture_failed.emit(cap.slot, cap.target)
            return
        try:
            res = cap.step(joy, now)
        except pygame.error:
            self.capture = None
            self.capture_failed.emit(cap.slot, cap.target)
            self._need_rescan = True
            return
        if res is None:
            return
        self.capture = None
        if res[0] == "done":
            self.capture_done.emit(cap.slot, cap.target, res[1])
        else:
            self.capture_failed.emit(cap.slot, cap.target)

    def _sample(self, now: int) -> None:
        states: dict[str, dict[str, bool]] = {}
        for s in SLOTS:
            sl = self.slots[s]
            st = {n: False for n in INPUTS}
            if sl.joy is not None:
                try:
                    st = read_slot_state(sl.joy, self.cfgs[s])
                except pygame.error:
                    sl.joy = None
                    self._need_rescan = True
            d = numpad(st)
            btns = tuple(b for b in BUTTONS if st[b])
            key = (d, btns)
            with self.lock:
                sl.state, sl.direction = st, d
                if key != sl.last_key:
                    sl.log.append({"start": now, "dir": d, "btns": list(btns)})
                    del sl.log[:-40]
                    sl.last_key = key
                sl.activity.append((now, d != 5 or bool(btns)))
            states[s] = st
        if self.rec:
            self.rec.sample(now, states)        # uma linha por amostra, com J1 e J2 lado a lado
