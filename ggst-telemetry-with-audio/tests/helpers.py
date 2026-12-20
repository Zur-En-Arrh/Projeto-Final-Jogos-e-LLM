"""Fixtures compartilhadas: games gravados pelo SessionWriter real, vídeo sintético com PTS e classificador falso."""
import json
from pathlib import Path

import numpy as np

import session_writer as sw
from config import INPUTS, SLOTS
from health_service import HealthService, load_config

NS = 1_000_000_000
LEVELS = {"full": 240, "medium": 170, "low": 100, "empty": 30}
PLAYERS = {s: {"character": "Sol Badguy", "controller": None, "movement": "D-pad + stick", "deadzone": 15,
               "mapping": {}} for s in SLOTS}


def fake_classifier(images):
    """Classe pela luminosidade média da faixa central (onde o preprocessamento 'stretch' põe a barra)."""
    out = []
    for img in images:
        level = float(img[100:124].mean())
        label = min(LEVELS, key=lambda k: abs(LEVELS[k] - level))
        out.append({k: (0.97 if k == label else 0.01) for k in ("empty", "full", "low", "medium")})
    return out


def fake_service():
    return HealthService(config=load_config(), classifier=fake_classifier).start()


def make_game(out_dir: Path, t0_s: float, duration: float, marks=(), presses=(), chars=("Sol Badguy", "Ky Kiske")):
    """Grava um game com o SessionWriter real (modo 'importar depois') num relógio sintético.
    marks = [(t_rel, 'start'|'end', n)] ; presses = [t_rel] (P do jogador 1)."""
    t0 = int(t0_s * NS)
    w = sw.SessionWriter(out_dir, PLAYERS, {"p1": chars[0], "p2": chars[1]}, t0, health={"mode": "import_later"})
    marks = sorted(marks)
    for i in range(int(duration * 250)):
        now = t0 + i * 4_000_000
        st = {s: {n: False for n in INPUTS} for s in SLOTS}
        if any(abs(i * 0.004 - p) < 0.05 for p in presses):
            st["p1"]["P"] = True
        w.sample(now, st)
        while marks and marks[0][0] + 3.0 <= i * 0.004:
            t, kind, n = marks.pop(0)
            (w.mark_round if kind == "start" else w.mark_round_end)(n, t0 + int(t * NS), now)
    w.close(t0 + int(duration * NS), wait=True)
    return w


class FakeDetector:
    """Emite marcadores pré-definidos conforme o áudio do vídeo é entregue (t em segundos de PTS)."""

    def __init__(self, events):
        self.events = sorted(events, key=lambda e: e["t"])
        self.fed = 0

    def push(self, block):
        self.fed += len(block)
        out = []
        while self.events and self.events[0]["t"] <= self.fed / 16000:
            out.append(self.events.pop(0))
        return out

    def flush(self):
        out, self.events = self.events, []
        return out


def ev(kind, t, n=2):
    return {"kind": "round_" + kind, "t": t, "round": n, "conf": 0.9, "fight_t": None, "note": ""}


def make_video(path: Path, duration: float, schedule, fps=30, size=(640, 360), jitter=True, audio=True):
    """schedule(t_video) -> (estado_p1, estado_p2) ou None (tela sem HUD: cinza médio).
    PTS irregulares (jitter) para provar que nada depende de FPS constante."""
    import av
    cfg = load_config()
    w, h = size
    boxes = {}
    for p in ("p1", "p2"):
        r = cfg["roi"][p]
        boxes[p] = (round(r["x"] * w), round(r["y"] * h), round((r["x"] + r["w"]) * w), round((r["y"] + r["h"]) * h))
    rng = np.random.default_rng(3)
    with av.open(str(path), "w") as c:
        vs = c.add_stream("libx264", rate=fps)
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        vs.options = {"preset": "ultrafast", "crf": "18"}
        vs.time_base = __import__("fractions").Fraction(1, 1000)
        if audio:
            a = c.add_stream("aac", rate=16000)
            a.layout = "mono"
        n = int(duration * fps)
        for i in range(n):
            t = i / fps + (float(rng.uniform(-0.006, 0.006)) if jitter and i else 0.0)
            img = np.full((h, w, 3), 128, np.uint8)
            st = schedule(t)
            if st is not None:
                for p, s in zip(("p1", "p2"), st):
                    x1, y1, x2, y2 = boxes[p]
                    img[y1:y2, x1:x2] = LEVELS[s]
            f = av.VideoFrame.from_ndarray(img, format="bgr24")
            f.pts = int(round(t * 1000))
            f.time_base = vs.time_base
            for pkt in vs.encode(f):
                c.mux(pkt)
        for pkt in vs.encode():
            c.mux(pkt)
        if audio:
            total, done = int(duration * 16000), 0
            while done < total:
                k = min(1024, total - done)
                af = av.AudioFrame.from_ndarray((rng.normal(0, 0.01, (1, k))).astype(np.float32), format="fltp",
                                                layout="mono")
                af.sample_rate, af.pts = 16000, done
                af.time_base = __import__("fractions").Fraction(1, 16000)
                for pkt in a.encode(af):
                    c.mux(pkt)
                done += k
            for pkt in a.encode():
                c.mux(pkt)
    return path


def snapshot_dir(folder: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def read_meta(w) -> dict:
    return json.loads(w.meta_path.read_text(encoding="utf-8"))
