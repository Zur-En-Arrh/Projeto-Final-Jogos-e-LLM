"""Modo A de ponta a ponta com arquivos reais do SessionWriter e um vídeo sintético de vários games:
roteamento por game/round, registros originais intactos, idempotência, cancelamento, rollback e inventário."""
import csv
import json

import pytest

pytest.importorskip("av")
pytest.importorskip("cv2")

import health_import as hi
import health_store as store
from health_data import HEALTH_COLUMNS
from helpers import FakeDetector, ev, fake_service, make_game, make_video, snapshot_dir

OFFSET = 12.3            # o vídeo começou 12,3 s ANTES do primeiro game
G1_T0, G2_T0 = 500.0, 550.0
G1_MARKS = [(18.0, "end", 1), (24.0, "start", 2)]
G2_MARKS = [(15.0, "end", 1), (20.0, "start", 2)]


def schedule(tv):
    """Conteúdo do vídeo em função do tempo do vídeo."""
    t = tv - OFFSET                                   # tempo relativo ao início do game 1
    if 0 <= t < 40:                                   # game 1
        if t < 8:
            return ("full", "full")
        if t < 18:
            return ("medium", "full")                 # P1 leva dano aos 8 s
        if t < 24:
            return None                               # entre rounds: sem HUD
        return ("full", "low") if t < 32 else ("full", "empty")
    t2 = t - (G2_T0 - G1_T0)
    if 0 <= t2 < 35:                                  # game 2
        if t2 < 15:
            return ("low", "medium")
        if t2 < 20:
            return None
        return ("full", "full")
    return None


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("video") / "recording.mkv", 100.0, schedule)


def video_events():
    out = []
    for t0, marks in ((G1_T0, G1_MARKS), (G2_T0, G2_MARKS)):
        for t, kind, n in marks:
            out.append(ev(kind, t0 - G1_T0 + OFFSET + t + 0.08, n))
    return out


@pytest.fixture
def games(tmp_path):
    g1 = make_game(tmp_path, G1_T0, 40.0, G1_MARKS, presses=[7.9, 30.0])
    g2 = make_game(tmp_path, G2_T0, 35.0, G2_MARKS, presses=[5.0], chars=("May", "Ky Kiske"))
    return tmp_path, g1, g2


def job(folder, video, **kw):
    return hi.ImportJob(folder, [video], {"fps": 30}, service=fake_service(),
                        detector_factory=lambda: FakeDetector(video_events()), **kw)


def rows_of(w):
    with w.path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def at(rows, t):
    return rows[int(round(t * 250))]


def test_probe_validates_media(video, tmp_path):
    info = hi.probe_video(video)
    assert info.has_audio and info.duration == pytest.approx(100.0, abs=0.2) and (info.width, info.height) == (640, 360)
    with pytest.raises(hi.ImportProblem):
        hi.probe_video(tmp_path / "missing.mkv")
    bad = tmp_path / "bad.mkv"
    bad.write_bytes(b"not a video")
    with pytest.raises(hi.ImportProblem):
        hi.probe_video(bad)
    silent = make_video(tmp_path / "noaudio.mkv", 2.0, lambda t: None, audio=False)
    assert not hi.probe_video(silent).has_audio and hi.detect_video_rounds(silent) == []


def test_multi_game_video_is_routed_and_originals_stay_intact(games, video):
    folder, g1, g2 = games
    before = snapshot_dir(folder)
    orig = {w.stem: rows_of(w) for w in (g1, g2)}
    j = job(folder, video)
    plan = j.analyze()
    assert [m.status for m in plan.mappings] == ["ok", "ok"]
    m1, m2 = plan.mappings
    assert m1.video_start == pytest.approx(OFFSET, abs=0.15) and m2.video_start == pytest.approx(OFFSET + 50, abs=0.15)
    assert snapshot_dir(folder) == before                          # analisar não escreve nada
    report = j.apply(plan)
    assert [r["session"] for r in report["written"]] == [g1.stem, g2.stem] and not report["skipped"]
    assert 0.95 * 30 * 40 <= report["written"][0]["samples"] <= 1.02 * 30 * 40     # 30 Hz mesmo com PTS irregular
    assert sorted(snapshot_dir(folder)) == sorted(before)          # mesmo inventário: zero arquivo novo

    r1, r2 = rows_of(g1), rows_of(g2)
    base = [c for c in r1[0] if c not in HEALTH_COLUMNS]
    assert list(r1[0]) == base + HEALTH_COLUMNS and len(r1) == len(orig[g1.stem]) == 10000
    for new, old in ((r1, orig[g1.stem]), (r2, orig[g2.stem])):    # IDs, timestamps, inputs e eventos originais
        for a, b in zip(new, old):
            for c in base:
                if c == "Evento":
                    assert store.strip_event_tokens(a[c]) == b[c]
                elif a[c] != b[c]:
                    raise AssertionError((c, a[c], b[c]))
    # game 1, round 1
    assert at(r1, 4.0)["p1_health_state"] == "full" and at(r1, 4.0)["health_validity"] == "ok"
    assert at(r1, 4.0)["health_source"] == "video" and float(at(r1, 4.0)["health_sample_age_ms"]) <= 40
    assert at(r1, 12.0)["p1_health_state"] == "medium" and at(r1, 12.0)["p2_health_state"] == "full"
    assert at(r1, 21.0)["health_validity"] == "out_of_round" and at(r1, 21.0)["p1_health_state"] == "unknown"
    # game 1, round 2: começa do zero, nada do round 1
    assert at(r1, 28.0)["Round"] == "2" and at(r1, 28.0)["p2_health_state"] == "low"
    assert at(r1, 36.0)["p2_health_state"] == "empty" and at(r1, 36.0)["p1_health_state"] == "full"
    # game 2 recebeu o trecho DELE do vídeo, não o do game 1
    assert at(r2, 10.0)["p1_health_state"] == "low" and at(r2, 10.0)["p2_health_state"] == "medium"
    assert at(r2, 30.0)["p1_health_state"] == "full"
    # transição entre comandos preservada, na linha da confirmação, sem inventar inputs
    hits = [(i, r["Evento"]) for i, r in enumerate(r1) if ":p1:full>medium:" in r["Evento"]]
    assert len(hits) == 1 and 8.0 <= hits[0][0] * 0.004 <= 8.25
    assert sum(1 for r in r1 if r["PJ1"] == "1") == sum(1 for r in orig[g1.stem] if r["PJ1"] == "1") == 2
    assert any("duel:2" in r["Evento"] for r in r1) and any("round_end:1" in r["Evento"] for r in r1)

    meta = json.loads(g1.meta_path.read_text(encoding="utf-8"))
    h = meta["health"]
    assert h["mode"] == "video_import" and h["status"] == "complete" and h["source"] == "video"
    assert h["alignment"]["status"] == "ok" and h["alignment"]["anchors_matched"] == 2
    assert h["alignment"]["residual_max_s"] <= 0.2 and h["video"]["file"] == "recording.mkv"
    assert "health_commit" not in meta and meta["columns"] == base + HEALTH_COLUMNS
    rd = {r["round"]: r["health"] for r in meta["rounds"]}
    assert (rd[1]["p1"]["initial_state"], rd[1]["p1"]["final_state"]) == ("full", "medium")
    assert (rd[2]["p2"]["initial_state"], rd[2]["p2"]["final_state"]) == ("low", "empty")
    assert rd[1]["coverage"] > 0.9 and rd[2]["coverage"] > 0.9
    ids = [t["id"] for t in h["transitions"]]
    assert len(ids) == len(set(ids)) and all(t["confirmed_at_s"] >= t["observed_at_s"] for t in h["transitions"])
    for key in ("session_id", "started_at", "players", "event_codes", "round_ends", "timestamp"):
        assert key in meta                                         # metadados originais preservados


def test_reprocessing_is_idempotent(games, video):
    folder, g1, g2 = games
    j = job(folder, video)
    j.apply(j.analyze())
    first = snapshot_dir(folder)
    j2 = job(folder, video)
    j2.apply(j2.analyze())
    second = snapshot_dir(folder)
    assert sorted(first) == sorted(second)
    for name in first:
        if name.endswith("_comandos.csv"):
            assert first[name] == second[name]                     # nada duplicado, byte a byte
        else:
            a, b = json.loads(first[name]), json.loads(second[name])
            for m in (a, b):
                m["health"]["stats"].pop("wall_seconds", None)
                m["health"]["stats"].pop("frames_per_wall_second", None)
                m["health"]["stats"].pop("inference_ms", None)
            assert a == b


def test_cancel_leaves_no_partial_enrichment(games, video):
    folder, g1, g2 = games
    before = snapshot_dir(folder)
    j = job(folder, video)
    plan = j.analyze()
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 25                                     # cancela no meio da análise dos frames
    with pytest.raises(store.Cancelled):
        j.apply(plan, cancel=cancel)
    assert snapshot_dir(folder) == before


def test_failure_between_files_is_rolled_back_or_completed(games, video, monkeypatch):
    folder, g1, g2 = games
    before = snapshot_dir(folder)
    j = job(folder, video)
    plan = j.analyze()
    real, state = store.os.replace, {"n": 0}

    def flaky(src, dst):
        if str(src).endswith("_comandos.csv" + store.STAGING_SUFFIX):
            state["n"] += 1
            if state["n"] == 2:                                    # falha ao trocar o CSV do SEGUNDO game
                raise PermissionError("arquivo em uso")
        return real(src, dst)
    monkeypatch.setattr(store.os, "replace", flaky)
    with pytest.raises(store.EnrichmentError):
        j.apply(plan)
    monkeypatch.setattr(store.os, "replace", real)
    after = snapshot_dir(folder)
    assert sorted(after) == sorted(before)                         # sem temporários
    assert after[g2.path.name] == before[g2.path.name] and after[g2.meta_path.name] == before[g2.meta_path.name]
    m1 = json.loads(after[g1.meta_path.name])                      # game 1 já tinha sido trocado: foi concluído
    assert m1["health"]["status"] == "complete" and "health_commit" not in m1
    assert after[g1.path.name].startswith(b"Timestamp,Round") and b"p1_health_state" in after[g1.path.name][:400]


def test_crash_recovery_completes_an_interrupted_commit(games, video, monkeypatch):
    folder, g1, g2 = games
    before = snapshot_dir(folder)
    j = job(folder, video)
    plan = j.analyze()

    def crash(staged):                                             # diário gravado, queda antes de qualquer troca
        for s in staged:
            meta = json.loads(s.meta_path.read_text(encoding="utf-8"))
            meta["health_commit"] = {"state": "committing", "csv_staged": s.csv_staged.name,
                                     "meta_staged": s.meta_staged.name, "rows": s.rows}
            s.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        raise KeyboardInterrupt
    monkeypatch.setattr(store, "commit", crash)
    monkeypatch.setattr(store, "recover", lambda d: [])            # simula o processo morrendo
    with pytest.raises(KeyboardInterrupt):
        j.apply(plan)
    monkeypatch.undo()
    # o apply apagou o staging ao sair: sobra só o diário pendente, que a recuperação desfaz
    msgs = store.recover(folder)
    after = snapshot_dir(folder)
    assert sorted(after) == sorted(before) and any("pendente" in m for m in msgs)
    assert "health_commit" not in json.loads(after[g1.meta_path.name])
    assert after[g1.path.name] == before[g1.path.name]             # nada trocado: original intacto


def test_ambiguous_match_is_blocked_until_confirmed(tmp_path, video):
    g1 = make_game(tmp_path, G1_T0, 40.0, [(18.0, "end", 1)])      # uma única âncora
    before = snapshot_dir(tmp_path)
    j = hi.ImportJob(tmp_path, [video], {"fps": 30}, service=fake_service(),
                     detector_factory=lambda: FakeDetector([ev("end", OFFSET + 18.0)]))
    plan = j.analyze()
    assert [m.status for m in plan.mappings] == ["ambiguous"]
    report = j.apply(plan)
    assert not report["written"] and report["skipped"][0]["status"] == "ambiguous"
    assert snapshot_dir(tmp_path) == before                        # nada escrito no game errado
    plan.mappings[0].confirmed = True                              # o usuário confirma
    report = j.apply(plan)
    assert report["written"] and rows_of(g1)[1000]["p1_health_state"] == "full"
    meta = json.loads(g1.meta_path.read_text(encoding="utf-8"))
    assert meta["health"]["alignment"]["confirmed_by_user"] is True


def test_video_without_matching_game_creates_nothing(tmp_path, video):
    g = make_game(tmp_path, 9000.0, 30.0, [(10.0, "end", 1), (14.0, "start", 2)])
    before = snapshot_dir(tmp_path)
    j = job(tmp_path, video)
    plan = j.analyze()
    assert [m.status for m in plan.mappings] == ["unmapped"]
    assert not j.apply(plan)["written"] and snapshot_dir(tmp_path) == before


def test_session_being_recorded_is_excluded(games, video):
    folder, g1, g2 = games
    plan = job(folder, video, exclude=(g2.stem,)).analyze()
    assert [m.session.stem for m in plan.mappings] == [g1.stem]


def test_recovery_rolls_forward_when_staging_survived(games, video):
    """Queda DEPOIS do diário e ANTES das trocas, com o staging no disco: a recuperação conclui a gravação."""
    folder, g1, g2 = games
    from health_data import Obs
    obs = [Obs(i / 30, "full", 0.9, "low", 0.9) for i in range(30 * 40)]
    st = store.stage_session(g1.path, obs, {"mode": "video_import", "status": "complete"})
    assert st.csv_staged.exists() and st.meta_staged.exists()
    meta = json.loads(g1.meta_path.read_text(encoding="utf-8"))
    meta["health_commit"] = {"state": "committing", "csv_staged": st.csv_staged.name,
                             "meta_staged": st.meta_staged.name, "rows": st.rows}
    g1.meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(store.EnrichmentError):                     # não aceita novo trabalho por cima do pendente
        store.stage_session(g1.path, obs, {})
    msgs = store.recover(folder)
    assert any("concluída" in m for m in msgs)
    assert not list(folder.glob("*" + store.STAGING_SUFFIX))
    assert rows_of(g1)[2500]["p2_health_state"] == "low"
    assert "health_commit" not in json.loads(g1.meta_path.read_text(encoding="utf-8"))
    (folder / ("orphan" + store.STAGING_SUFFIX)).write_text("x")   # sobra sem diário
    store.recover(folder)
    assert not list(folder.glob("*" + store.STAGING_SUFFIX))
