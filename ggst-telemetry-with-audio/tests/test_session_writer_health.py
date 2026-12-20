"""SessionWriter: formato original intacto, colunas de vida no modo screen, roteamento e fechamento."""
import csv
import json
import time

import session_writer as sw
from config import INPUTS, SLOTS
from health_data import HEALTH_COLUMNS

PLAYERS = {s: {"character": "Sol Badguy", "controller": None, "movement": "D-pad + stick", "deadzone": 15,
               "mapping": {}} for s in SLOTS}
CHARS = {"p1": "Sol Badguy", "p2": "Ky Kiske"}
NS = 1_000_000_000


def idle():
    return {s: {n: False for n in INPUTS} for s in SLOTS}


def record(tmp_path, health, seconds=4.0, obs=(), marks=(), press_at=None, monkeypatch=None):
    """Simula a thread de captura a 250 Hz com relógio sintético; obs = [(t_s, r1, c1, r2, c2)] (aquisição)."""
    t0 = 1_000 * NS
    w = sw.SessionWriter(tmp_path, PLAYERS, CHARS, t0, health=health)
    obs = sorted(obs)
    oi, marks = 0, sorted(marks)
    for i in range(int(seconds * 250)):
        now = t0 + i * 4_000_000
        st = idle()
        if press_at is not None and abs(i * 0.004 - press_at) < 0.05:
            st["p1"]["P"] = True
        w.sample(now, st)
        while oi < len(obs) and t0 + int(obs[oi][0] * NS) <= now - 30_000_000:       # 30 ms de latência
            o = obs[oi]
            w.health_obs(t0 + int(o[0] * NS), *o[1:])
            oi += 1
        while marks and marks[0][0] + 3.0 <= i * 0.004:                             # áudio detecta 3 s depois
            t, kind, n = marks.pop(0)
            (w.mark_round if kind == "start" else w.mark_round_end)(n, t0 + int(t * NS), now)
    if w.health_live:
        w.health_note({"effective_hz": 30.0})
    w.close(t0 + int(seconds * NS), wait=True)
    rows = list(csv.reader(w.path.open(encoding="utf-8")))
    return w, rows[0], rows[1:], json.loads(w.meta_path.read_text(encoding="utf-8"))


def obs_stream(t0, t1, p1, p2, hz=30.0):
    out, t = [], t0
    while t < t1:
        out.append((round(t, 6), p1, 0.9, p2, 0.9))
        t += 1 / hz
    return out


def test_original_format_is_untouched_without_health(tmp_path):
    w, header, rows, meta = record(tmp_path / "a", None, press_at=1.0)
    w2, header2, rows2, meta2 = record(tmp_path / "b", {"mode": "import_later"}, press_at=1.0)
    assert header == sw.COLUMNS == header2 and len(header) == 27
    assert rows == rows2 and len(rows) == 1000                    # CSV idêntico: nenhuma inferência, nenhuma coluna
    assert meta["columns"] == sw.COLUMNS and "health" not in meta
    assert meta2["health"]["mode"] == "import_later" and meta2["health"]["status"] == "pending"
    for key in ("perf_counter_t0_ns", "wall_clock_t0_s", "app_run_id"):
        assert key in meta2["timestamp"]
    assert sorted(p.name for p in (tmp_path / "b").iterdir()) == [w2.path.name, w2.meta_path.name]


def test_screen_mode_appends_columns_events_and_round_summaries(tmp_path):
    obs = obs_stream(0.0, 5.0, "full", "full") + obs_stream(5.0, 9.0, "low", "full") + \
        obs_stream(9.0, 12.5, "low", "empty") + obs_stream(16.0, 30.0, "full", "full")
    marks = [(12.0, "end", 1), (15.0, "start", 2)]
    w, header, rows, meta = record(tmp_path, {"mode": "screen", "max_age_ms": 200.0,
                                              "block": {"model": {"sha256": "abc"}}},
                                   seconds=30.0, obs=obs, marks=marks, press_at=6.0)
    assert header == sw.COLUMNS + HEALTH_COLUMNS and meta["columns"] == header
    assert len(rows) == 7500 and all(len(r) == 37 for r in rows)
    col = {n: i for i, n in enumerate(header)}
    at = lambda t: rows[int(round(t * 250))]
    assert at(3.0)[col["p1_health_state"]] == "full" and at(3.0)[col["health_validity"]] == "ok"
    assert at(3.0)[col["health_source"]] == "screen"
    assert at(7.0)[col["p1_health_state"]] == "low" and at(7.0)[col["p2_health_state"]] == "full"
    assert at(11.0)[col["p2_health_state"]] == "empty"
    assert at(13.0)[col["health_validity"]] == "out_of_round"      # entre o round_end e o Duel 2
    assert at(15.5)[col["health_validity"]] == "no_sample"         # round 2 ainda sem amostra: nada do round 1
    assert at(20.0)[col["p1_health_state"]] == "full" and at(20.0)[col["Round"]] == "2"
    assert float(at(20.0)[col["health_sample_timestamp_s"]]) <= 20.0
    # inputs e eventos originais preservados; transição de vida na linha da confirmação
    assert at(6.0)[col["PJ1"]] in ("1", "2")
    ev = {i: r[col["Evento"]] for i, r in enumerate(rows) if r[col["Evento"]]}
    assert any("duel:2" in v for v in ev.values()) and any("round_end:1" in v for v in ev.values())
    dmg = [(i, v) for i, v in ev.items() if ":p1:full>low:" in v]
    assert len(dmg) == 1
    tr = next(t for t in meta["health"]["transitions"] if t["player"] == "p1" and t["new"] == "low")
    assert abs(dmg[0][0] * 0.004 - tr["confirmed_at_s"]) < 0.005 and tr["observed_at_s"] < tr["confirmed_at_s"]
    r1, r2 = meta["rounds"][0]["health"], meta["rounds"][1]["health"]
    assert (r1["p1"]["initial_state"], r1["p1"]["final_state"], r1["p2"]["final_state"]) == ("full", "low", "empty")
    assert (r2["p1"]["initial_state"], r2["p2"]["final_state"]) == ("full", "full")
    h = meta["health"]
    assert h["mode"] == "screen" and h["status"] == "complete" and h["model"]["sha256"] == "abc"
    assert h["stats"]["effective_hz"] == 30.0 and len(obs) - 5 <= h["stats"]["samples"] <= len(obs)
    assert sorted(p.name for p in tmp_path.iterdir()) == [w.path.name, w.meta_path.name]       # zero arquivo extra


def test_unavailable_service_keeps_inputs_and_flags_it(tmp_path):
    w, header, rows, meta = record(tmp_path, {"mode": "screen", "available": False, "error": "no torch"},
                                   press_at=1.0)
    col = {n: i for i, n in enumerate(header)}
    assert len(rows) == 1000 and {r[col["health_validity"]] for r in rows} == {"unavailable"}
    assert {r[col["p1_health_state"]] for r in rows} == {"unknown"}
    assert any(r[col["PJ1"]] == "1" for r in rows)
    assert meta["health"]["status"] == "unavailable" and meta["health"]["errors"] == ["no torch"]


def test_samples_from_before_the_session_never_enter_it(tmp_path):
    t0 = 1_000 * NS
    w = sw.SessionWriter(tmp_path, PLAYERS, CHARS, t0, health={"mode": "screen"})
    w.health_obs(t0 - 5_000_000, "empty", 0.99, "empty", 0.99)     # frame do game anterior, resultado tardio
    for i in range(250):
        w.sample(t0 + i * 4_000_000, idle())
    w.close(t0 + NS, wait=True)
    rows = list(csv.DictReader(w.path.open(encoding="utf-8")))
    assert {r["health_validity"] for r in rows} == {"no_sample"} and {r["p1_health_raw"] for r in rows} == {""}
    assert json.loads(w.meta_path.read_text(encoding="utf-8"))["health"]["stats"]["samples"] == 0


def test_enrichment_bug_never_costs_input_rows(tmp_path, monkeypatch):
    """Se a associação de vida quebrar no meio, todas as linhas de input ainda vão para o disco."""
    import health_data
    calls = {"n": 0}
    real = health_data.HealthTrack.snapshot

    def boom(self, ts, seg):
        calls["n"] += 1
        if calls["n"] > 300:
            raise RuntimeError("bug simulado")
        return real(self, ts, seg)
    monkeypatch.setattr(health_data.HealthTrack, "snapshot", boom)
    w, header, rows, meta = record(tmp_path, {"mode": "screen"}, seconds=4.0, obs=obs_stream(0.0, 4.0, "full", "low"),
                                   press_at=3.0)
    assert len(rows) == 1000 and all(len(r) == 37 for r in rows)
    col = {n: i for i, n in enumerate(header)}
    assert rows[100][col["health_validity"]] == "ok" and rows[900][col["health_validity"]] == "unavailable"
    assert any(r[col["PJ1"]] == "1" for r in rows[700:800])
    assert meta["rows"] == 1000 and "bug simulado" in meta["health"]["errors"][0]
    assert meta["health"]["status"] == "partial"
