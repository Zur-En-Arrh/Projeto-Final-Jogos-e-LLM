"""Alinhamento vídeo -> inputs por âncoras de áudio: offset, drift, corte, início parcial, duplicados, ambiguidade."""
import pytest

from health_import import Session, align, manual_mapping
from helpers import ev


def session(stem, t0, duration, anchors, run="run1"):
    return Session(stem, None, {}, t0, duration, run, sorted(anchors))


def video_events(sessions, offset, a=1.0, drop=(), extra=(), jitter=0.0):
    """Âncoras como o detector as veria no vídeo: t_video = (T_input - offset) / a."""
    out, k = [], 0
    for s in sessions:
        for t, kind in s.anchors:
            k += 1
            if k in drop:
                continue
            out.append(ev(kind, (s.t0_abs + t - offset) / a + (jitter if k % 2 else -jitter)))
    return out + [ev(kind, t) for t, kind in extra]


G1 = [(41.2, "end"), (48.9, "start"), (97.5, "end"), (104.0, "start"), (139.8, "end")]
G2 = [(35.0, "end"), (43.1, "start"), (88.8, "end")]


def test_two_games_repeated_duels_offset_is_recovered():
    s1, s2 = session("m1", 1000.0, 150.0, G1), session("m2", 1160.0, 100.0, G2)
    m1, m2 = align([s1, s2], video_events([s1, s2], offset=962.5, jitter=0.12), 400.0)
    assert (m1.status, m2.status) == ("ok", "ok")
    assert m1.b == pytest.approx(962.5, abs=0.15) and m2.b == pytest.approx(m1.b)
    assert m1.matched == 5 and m2.matched == 3 and m1.residual_max <= 0.25
    assert m1.video_start == pytest.approx(37.5, abs=0.15) and m1.video_end == pytest.approx(187.5, abs=0.15)
    assert m2.video_start == pytest.approx(197.5, abs=0.15) and m1.coverage == 1.0
    assert m1.session_time(m1.video_start) == pytest.approx(0.0, abs=1e-6)


def test_duplicate_and_missing_markers_do_not_break_the_match():
    s1, s2 = session("m1", 1000.0, 150.0, G1), session("m2", 1160.0, 100.0, G2)
    events = video_events([s1, s2], 962.5, drop={2}, extra=[(120.0, "start"), (120.4, "start"), (300.0, "end")])
    m1, m2 = align([s1, s2], events, 400.0)
    assert (m1.status, m2.status) == ("ok", "ok") and m1.matched == 4
    assert m1.b == pytest.approx(962.5, abs=0.01)


def test_drift_is_measured_and_fitted_when_justified():
    anchors = [(60.0 * k + 7.0 * (k % 3), "start" if k % 2 else "end") for k in range(1, 11)]
    s = session("m1", 5000.0, 640.0, anchors)
    (m,) = align([s], video_events([s], offset=4990.0, a=1.0015), 700.0, tol=1.5)
    assert m.status == "ok" and m.a == pytest.approx(1.0015, abs=2e-5) and m.drift_ppm == pytest.approx(1500, abs=30)
    assert m.residual_max < 0.01 and m.matched == 10
    # sem drift real a reta NÃO é usada
    (n,) = align([s], video_events([s], offset=4990.0, jitter=0.1), 700.0)
    assert n.a == 1.0 and n.drift_ppm == 0.0


def test_video_cut_gives_each_game_its_own_segment_mapping():
    s1, s2 = session("m1", 1000.0, 150.0, G1), session("m2", 1200.0, 100.0, G2)
    events = video_events([s1], 962.5) + video_events([s2], 990.0)        # 27,5 s cortados entre os games
    m1, m2 = align([s1, s2], events, 400.0)
    assert (m1.status, m2.status) == ("ok", "ok")
    assert m1.b == pytest.approx(962.5, abs=0.01) and m2.b == pytest.approx(990.0, abs=0.01)
    assert m1.video_end <= m2.video_start


def test_partial_start_and_incomplete_end():
    s1, s2 = session("m1", 1000.0, 150.0, G1), session("m2", 1160.0, 100.0, G2)
    events = [e for e in video_events([s1, s2], offset=1060.0) if 0 <= e["t"] <= 150.0]   # vídeo de 150 s
    m1, m2 = align([s1, s2], events, 150.0)
    assert m1.status == "ok" and m1.video_start == 0.0 and 0.5 < m1.coverage < 0.7       # começa no meio do game
    assert m2.status == "ok" and m2.video_end == 150.0 and m2.coverage < 0.6              # termina antes do fim


def test_single_anchor_is_only_an_estimate_and_needs_confirmation():
    s = session("m1", 1000.0, 60.0, [(41.2, "end")])
    (m,) = align([s], [ev("end", 78.7)], 200.0)
    assert m.status == "ambiguous" and not m.auto_ok and m.b == pytest.approx(962.5)
    assert "estimado" in m.note


def test_periodic_pattern_with_two_equally_good_offsets_is_ambiguous():
    s = session("m1", 1000.0, 100.0, [(20.0, "start"), (50.0, "start")])
    events = [ev("start", t) for t in (20.0, 50.0, 80.0)]                 # casa em 0 s e em +30 s
    (m,) = align([s], events, 200.0)
    assert m.status == "ambiguous" and not m.auto_ok


def test_game_absent_from_video_is_not_written_and_no_anchor_game_needs_confirmation():
    s1 = session("m1", 1000.0, 150.0, G1)
    s2 = session("m2", 1160.0, 100.0, [])                                # áudio desligado neste game
    s3 = session("m3", 9000.0, 100.0, G2, run="other")                   # outro dia: não está no vídeo
    m1, m2, m3 = align([s1, s2, s3], video_events([s1], 962.5), 400.0)
    assert m1.status == "ok"
    assert m2.status == "derived" and not m2.auto_ok and m2.video_start == pytest.approx(197.5, abs=0.01)
    assert m3.status == "unmapped" and m3.b is None
    manual_mapping(m3, 10.0, 400.0)
    assert m3.status == "manual" and m3.confirmed and m3.session_time(10.0) == pytest.approx(0.0)


def test_no_audio_events_means_nothing_is_mapped():
    s1 = session("m1", 1000.0, 150.0, G1)
    (m,) = align([s1], [], 400.0)
    assert m.status == "unmapped"
