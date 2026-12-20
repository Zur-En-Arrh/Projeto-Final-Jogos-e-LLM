"""Modo B com fonte simulada, passando pelo motor de captura real (InputWorker): troca de arquivo, resultados
tardios, fila saturada, erro do modelo, encerramento e retomada. Mede latência e idade das amostras."""
import csv
import json
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pygame")
pytest.importorskip("cv2")

import config
from health_live import ScreenHealthWorker, parse_region
from health_service import HealthService, HealthUnavailable, load_config
from helpers import LEVELS, fake_classifier

W, H = 640, 360


class Screen:
    """'Tela' simulada: frame da área de jogo com as barras pintadas conforme self.state."""

    def __init__(self):
        self.state = ("full", "full")
        cfg = load_config()
        self.boxes = [(round(r["x"] * W), round(r["y"] * H), round((r["x"] + r["w"]) * W),
                       round((r["y"] + r["h"]) * H)) for r in (cfg["roi"]["p1"], cfg["roi"]["p2"])]

    def __call__(self):
        img = np.full((H, W, 3), 128, np.uint8)
        if self.state is not None:
            for (x1, y1, x2, y2), s in zip(self.boxes, self.state):
                img[y1:y2, x1:x2] = LEVELS[s]
        return img


def make(tmp_path, classifier=fake_classifier, fps=60, factory=None):
    from engine import InputWorker
    cfg = config.default_config()
    cfg["output_dir"] = str(tmp_path)
    cfg["health"].update({"mode": "screen", "fps": fps})
    engine = InputWorker(cfg)
    screen = Screen()
    factory = factory or (lambda: HealthService(config=load_config(), classifier=classifier))
    health = ScreenHealthWorker(cfg, sink=lambda *a: engine.cmd("health_obs", *a), service_factory=factory,
                                grabber=screen)
    engine.health = health
    engine.start()
    health.start()
    return engine, health, screen


def stop(engine, health):
    engine.cmd("quit")
    assert engine.wait(8000)
    health.cmd("quit")
    health.stop()
    assert health.wait(5000)


def wait_ready(health, timeout=5.0):
    t = time.time()
    while time.time() - t < timeout and health.service is None:
        time.sleep(0.02)
    assert health.service is not None


def games(tmp_path):
    out = []
    for p in sorted(tmp_path.glob("match_*_comandos.csv")):
        with p.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        meta = json.loads(p.with_name(p.name.replace("_comandos.csv", "_metadados.json")).read_text("utf-8"))
        out.append((p, rows, meta))
    return out


def test_two_games_file_switch_routes_by_acquisition_time(tmp_path):
    engine, health, screen = make(tmp_path)
    wait_ready(health)
    engine.cmd("record", True)
    time.sleep(1.6)
    screen.state = ("low", "medium")            # o game 2 mostra outra coisa
    engine.cmd("split", "ui")                   # troca manual de arquivo (F8)
    time.sleep(1.6)
    engine.cmd("record", False)
    time.sleep(1.2)                             # drenagem limitada (<= 750 ms) + escrita
    stop(engine, health)
    g = games(tmp_path)
    assert len(g) == 2 and sorted(p.name for p in tmp_path.iterdir()) == sorted(
        n for p, _r, _m in g for n in (p.name, p.name.replace("_comandos.csv", "_metadados.json")))
    (p1, r1, m1), (p2, r2, m2) = g
    for rows, meta in ((r1, m1), (r2, m2)):
        assert 300 <= len(rows) <= 500 and meta["rows"] == len(rows)       # ~1,6 s a 250 Hz: inputs intactos
        assert meta["health"]["mode"] == "screen" and meta["health"]["status"] == "complete"
        ok = [r for r in rows if r["health_validity"] == "ok"]
        assert len(ok) > 0.85 * len(rows)
        ages = sorted(float(r["health_sample_age_ms"]) for r in ok)
        assert ages[int(len(ages) * 0.95)] < 60.0                           # idade p95 da amostra associada
        assert all(float(r["health_sample_timestamp_s"]) <= float(r["Timestamp"]) for r in ok)
        st = meta["health"]["stats"]
        assert st["effective_hz"] > 40 and st["latency_ms"]["p95"] < 80 and st["frames_processed"] > 60
    s1 = {(r["p1_health_state"], r["p2_health_state"]) for r in r1 if r["health_validity"] == "ok"}
    s2 = {(r["p1_health_state"], r["p2_health_state"]) for r in r2 if r["health_validity"] == "ok"}
    assert s1 <= {("full", "full"), ("unknown", "unknown")} and ("full", "full") in s1
    assert ("low", "medium") in s2 and ("full", "full") not in s2          # nada do game 1 vazou para o game 2
    assert "full" not in {r["p1_health_raw"] for r in r2}
    assert engine.health_dropped <= 3
    assert m1["timestamp"]["app_run_id"] == m2["timestamp"]["app_run_id"]


def test_saturated_queue_drops_old_frames_and_inputs_keep_250hz(tmp_path):
    def slow(images):
        time.sleep(0.06)                        # inferência 4x mais lenta que a captura (60 Hz)
        return fake_classifier(images)
    engine, health, screen = make(tmp_path, classifier=slow)
    wait_ready(health)
    engine.cmd("record", True)
    time.sleep(2.0)
    engine.cmd("record", False)
    time.sleep(1.2)
    stop(engine, health)
    ((_p, rows, meta),) = games(tmp_path)
    st = meta["health"]["stats"]
    assert st["frames_dropped"] > 30 and st["frames_processed"] < st["frames_grabbed"]
    assert st["latency_ms"]["p95"] < 250       # fila limitada: o atraso não acumula
    assert 440 <= len(rows) <= 560              # a captura de inputs não foi bloqueada
    ts = [float(r["Timestamp"]) for r in rows]
    assert max(b - a for a, b in zip(ts, ts[1:])) < 0.05
    assert [r for r in rows if r["health_validity"] == "ok"]


def test_model_unavailable_keeps_inputs_and_flags_it(tmp_path):
    def broken():
        raise HealthUnavailable("dependências do modelo ausentes (torch/ultralytics)")
    engine, health, screen = make(tmp_path, factory=broken)
    time.sleep(0.4)
    engine.cmd("record", True)
    time.sleep(1.0)
    engine.cmd("record", False)
    time.sleep(1.2)
    stop(engine, health)
    ((_p, rows, meta),) = games(tmp_path)
    assert len(rows) > 200 and {r["health_validity"] for r in rows} == {"unavailable"}
    assert meta["health"]["status"] == "unavailable" and "torch" in meta["health"]["errors"][0]
    assert health.snapshot()["error"]


def test_inference_error_mid_session_and_resume(tmp_path):
    calls = {"n": 0, "fail": False}

    def flaky(images):
        if calls["fail"]:
            raise RuntimeError("CUDA error: device lost")
        calls["n"] += 1
        return fake_classifier(images)
    engine, health, screen = make(tmp_path, classifier=flaky)
    wait_ready(health)
    engine.cmd("record", True)
    time.sleep(1.0)
    calls["fail"] = True                        # GPU cai no meio do game
    time.sleep(0.8)
    engine.cmd("record", False)
    time.sleep(1.2)
    calls["fail"] = False
    engine.cmd("record", True)                  # retomada: novo game
    time.sleep(1.0)
    engine.cmd("record", False)
    time.sleep(1.2)
    stop(engine, health)
    (_p1, r1, m1), (_p2, r2, m2) = games(tmp_path)
    assert len(r1) > 350 and m1["health"]["status"] == "partial" and m1["health"]["stats"]["frame_errors"] > 5
    assert "device lost" in m1["health"]["errors"][0]
    tail = [r for r in r1 if float(r["Timestamp"]) > 1.4]
    assert tail and {r["health_validity"] for r in tail} == {"stale"}       # sem dado: unknown, nunca o último valor
    assert {r["p1_health_state"] for r in tail} == {"unknown"}
    assert len([r for r in r2 if r["health_validity"] == "ok"]) > 150


def test_old_epoch_frames_never_touch_the_live_filter(tmp_path):
    got = []
    w = ScreenHealthWorker({"health": {"mode": "screen"}}, sink=lambda *a: got.append(a),
                           service_factory=lambda: None, grabber=lambda: None)
    w.service = HealthService(config=load_config(), classifier=fake_classifier).start()
    screen = Screen()
    w.epoch = 5
    for i in range(6):                          # frames do epoch atual confirmam "full"
        w._process((1_000_000_000 + i * 33_000_000, screen(), None, 5))
    assert w.latest == {"p1": "full", "p2": "full"}
    screen.state = ("empty", "empty")
    w.boundary()                                # fronteira: epoch 6
    for i in range(8):                          # frames antigos (epoch 5) chegando atrasados
        w._process((1_200_000_000 + i * 33_000_000, screen(), None, 5))
    assert w.latest == {"p1": "full", "p2": "full"} and w.service.filters["p1"].candidate is None
    assert got[-1][1] == "empty" and len(got) == 14          # mas a observação bruta segue para o roteador
    w._process((2_000_000_000, screen(), None, 6))            # primeiro frame do epoch novo: filtro zerado
    assert w.latest == {"p1": "unknown", "p2": "unknown"}


def test_region_parsing():
    assert parse_region("0, 0, 1920, 1080") == {"left": 0, "top": 0, "width": 1920, "height": 1080}
    assert parse_region([10, 20, 1280, 720])["left"] == 10
    assert parse_region("") is None and parse_region("1,2,3") is None and parse_region("0,0,10,10") is None


def test_model_is_never_loaded_during_a_recording():
    """Carregar torch durante a captura atrasa a thread de inputs: o carregamento espera o game terminar."""
    calls = []

    def factory():
        calls.append(1)
        return HealthService(config=load_config(), classifier=fake_classifier)
    w = ScreenHealthWorker({"health": {"mode": "screen"}}, service_factory=factory, grabber=lambda: None)
    w.session_started(0)
    assert w._ensure_service() is False and not calls and w.session_info()["available"] is False
    w.session_stopped()
    assert w._ensure_service() is True and len(calls) == 1 and w.session_info()["available"] is True
    w._grab_on.clear()
