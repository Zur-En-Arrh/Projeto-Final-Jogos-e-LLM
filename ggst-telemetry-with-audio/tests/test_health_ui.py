"""Interface (offscreen): linha de vida no painel 03, escolha de modo, diálogos e leitores existentes."""
import json

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pygame")
pytest.importorskip("av")
pytest.importorskip("cv2")

import config
import health_import as hi
import health_ui
from helpers import FakeDetector, ev, fake_service, make_game


@pytest.fixture
def win(tmp_path, monkeypatch, qt_app):
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    import app as A
    from engine import InputWorker
    cfg = config.default_config()
    cfg["output_dir"] = str(tmp_path / "data")
    (tmp_path / "data").mkdir()
    A.SC = 0.6
    w = A.MainWindow(cfg, InputWorker(cfg), None)
    yield w
    w.ui_timer.stop()
    w.files_timer.stop()
    w.health.timer.stop()


def drain(engine):
    out = []
    while not engine.cmds.empty():
        out.append(engine.cmds.get_nowait())
    return out


def test_mode_choice_is_explicit_persisted_and_locked_while_recording(win, tmp_path):
    h = win.health
    assert h.hcfg["mode"] == "import_later" and not h.hcfg["mode_chosen"]
    assert [win.rematch.health_row.mode.itemData(i) for i in range(2)] == ["import_later", "screen"]
    assert win.worker.health is h.worker and win.worker.health_mode == "import_later"
    drain(win.worker)
    h.on_mode("screen")
    assert ("health_mode", "screen") in drain(win.worker)
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))["health"]
    assert saved["mode"] == "screen" and saved["mode_chosen"] is True
    assert config.load_config()["health"]["mode"] == "screen"             # preferências pelo mecanismo existente
    assert h.ensure_mode_chosen() is True                                # já escolhido: não pergunta de novo
    h.on_recording(True, "x")
    h.on_mode("import_later")                                            # ignorado durante a gravação
    assert h.hcfg["mode"] == "screen" and not win.rematch.health_row.mode.isEnabled()
    h.on_recording(False, "")
    assert win.rematch.health_row.mode.isEnabled()


def test_status_line_and_live_header(win):
    h = win.health
    h.refresh()
    assert "after capture" in h.row.status.full and win.live.hp.isHidden()
    h.hcfg["mode"] = "screen"
    h.worker.snapshot = lambda: {"enabled": True, "ready": True, "error": "", "active": True, "p1": "low",
                                 "p2": "empty", "hz": 29.9, "dropped": 2, "latency_p95": 13.0, "device": "0"}
    h.refresh()
    assert "29.9 Hz" in h.row.status.full and "LOW" in win.live.hp.text() and "EMPTY" in win.live.hp.text()
    h.worker.snapshot = lambda: {"enabled": True, "ready": False, "error": "no CUDA", "active": False,
                                 "p1": "unknown", "p2": "unknown"}
    h.refresh()
    assert "unavailable" in h.row.status.full and "no CUDA" in h.row.status.toolTip() and win.live.hp.isHidden()


def test_setup_dialog_roundtrip_and_calibration_preview(win):
    import app as A
    dlg = health_ui.HealthSetupDialog(win, A, win.health.hcfg, [{"index": 1, "left": 0, "top": 0, "width": 1920,
                                                                 "height": 1080}])
    dlg.region.setText("100, 50, 1280, 720")
    dlg.fps.setValue(60)
    dlg.device.setCurrentIndex(dlg.device.findData("cpu"))
    v = dlg.values()
    assert v["region"] == [100, 50, 1280, 720] and v["fps"] == 60 and v["device"] == "cpu" and v["temporal"] == {}
    dlg.advanced.setChecked(True)                                         # o filtro só muda se o usuário pedir
    dlg.temporal["empty_confirmation_ms"].setValue(100)
    assert dlg.values()["temporal"]["empty_confirmation_ms"] == 100
    assert dlg.values()["temporal"]["recovery_confirmation_ms"] == 400
    dlg.show_test({"ok": True, "frame": np.zeros((360, 640, 3), np.uint8), "inference_ms": 7.5, "device": "0",
                   "area": {"left": 0, "top": 0, "width": 640, "height": 360},
                   "boxes": {"p1": (48, 28, 292, 52), "p2": (348, 32, 596, 48)},
                   "preds": {"p1": {"raw": "full", "confidence": 0.98}, "p2": {"raw": "low", "confidence": 0.71}}})
    assert "P1: full 98%" in dlg.result.text() and not dlg.preview.pixmap().isNull()
    dlg.show_test({"ok": False, "error": "GPU (CUDA) selecionada, mas o PyTorch instalado não enxerga CUDA"})
    assert "Test failed" in dlg.result.text()


def test_import_dialog_shows_mapping_and_blocks_ambiguous_by_default(win, tmp_path):
    import app as A
    out = tmp_path / "data"
    make_game(out, 500.0, 40.0, [(18.0, "end", 1), (24.0, "start", 2)])
    make_game(out, 5000.0, 35.0, [(15.0, "end", 1)])                       # outra execução, uma âncora: ambíguo
    sessions = hi.load_sessions(out)
    events = [ev("end", 30.3), ev("start", 36.3), ev("end", 77.3)]
    plan = hi.Plan([hi.VideoInfo(out / "v.mkv", 100.0, 1920, 1080, 60.0, True)], {"v.mkv": events},
                   hi.align(sessions, events, 100.0), ["v.mkv: aviso de teste"])
    for m in plan.mappings:
        m.video = out / "v.mkv"
    dlg = health_ui.ImportDialog(win, A, str(out), dict(win.health.hcfg), ())
    dlg.on_analyzed(plan)
    assert dlg.table.rowCount() == 2
    checked = [dlg.table.cellWidget(r, 0).box.isChecked() for r in range(2)]
    status = [dlg.table.item(r, 2).text() for r in range(2)]
    assert status == ["OK", "AMBIGUOUS"] and checked == [True, False]      # ambíguo nunca vai marcado
    assert "12.3" in dlg.table.item(0, 4).text() and dlg.table.item(0, 5).text() == "2/2"
    assert "aviso de teste" in dlg.messages.text()
    for r in range(2):
        dlg.table.cellWidget(r, 0).box.setChecked(False)
    dlg.apply()
    assert "No game is checked" in dlg.messages.text()


def test_existing_readers_still_work_on_enriched_files(win, tmp_path):
    import app as A
    out = tmp_path / "data"
    g = make_game(out, 500.0, 40.0, [(18.0, "end", 1), (24.0, "start", 2)])
    win.scan_files()
    before = dict(win.files_cache[0])
    video = __import__("helpers").make_video(tmp_path / "v.mkv", 60.0, lambda t: ("full", "low"))
    job = hi.ImportJob(out, [video], {"fps": 30}, service=fake_service(),
                       detector_factory=lambda: FakeDetector([ev("end", 28.0), ev("start", 34.0)]))
    job.apply(job.analyze())
    win.scan_files()
    after = dict(win.files_cache[0])
    assert A.read_meta(g.path)["health"]["mode"] == "video_import"
    for key in ("no", "name", "dur", "rounds"):                           # lista de partidas: mesmos campos
        assert before[key] == after[key]
    assert len(win.files_cache) == 1 and after["rounds"] == 2
    from session_writer import next_session_number
    assert next_session_number(out) == 2                                  # numeração de games intacta
