"""Associação temporal: sem amostra, amostra futura, stale, mesmo timestamp, fronteira de round/game, slots."""
import pytest

from health_data import (EVENT_PREFIX, HEALTH_COLUMNS, Enricher, HealthTrack, Obs, apply_to_meta, build_segments,
                         segment_at, strip_event_tokens, strip_meta)

COL = {name: i for i, name in enumerate(HEALTH_COLUMNS)}


def stream(t0, t1, p1, p2, hz=30.0, c1=0.9, c2=0.9):
    out, t = [], t0
    while t < t1 - 1e-9:
        out.append(Obs(round(t, 6), p1, c1, p2, c2))
        t += 1.0 / hz
    return out


def enricher(rounds=None, ends=None, max_age=200.0):
    return Enricher(HealthTrack(None, max_age, "video"), build_segments(rounds, ends))


def test_segments_from_existing_metadata():
    rounds = [{"round": 1, "start_s": 0.0, "source": "capture_start"}, {"round": 2, "start_s": 60.0},
              {"round": 3, "start_s": 130.0}]
    ends = [{"round": 1, "end_s": 55.0}, {"round": 2, "end_s": 60.3}, {"round": 2, "end_s": 124.0}]
    segs = build_segments(rounds, ends, end_s=200.0)
    assert [(s.round, s.start, s.end, s.active_end) for s in segs] == [
        (1, 0.0, 60.0, 55.0), (2, 60.0, 130.0, 124.0), (3, 130.0, 200.0, float("inf"))]
    assert segment_at(segs, 59.99).round == 1 and segment_at(segs, 60.0).round == 2
    assert [s.meta_index for s in segs] == [0, 1, 2]
    assert build_segments(None, None)[0].round == 1                # sem metadados: um único round


def test_no_sample_and_future_sample_are_never_used():
    e = enricher()
    e.add([Obs(5.0, "full", 0.9, "low", 0.9)])
    vals, tokens = e.row(4.999)                                    # amostra é FUTURA em relação à linha
    assert vals[COL["health_validity"]] == "no_sample" and vals[COL["p1_health_state"]] == "unknown"
    assert vals[COL["p1_health_raw"]] == "" and vals[COL["p1_health_confidence"]] == ""
    assert vals[COL["health_sample_timestamp_s"]] == "" and not tokens
    assert len(e.obs) == 1                                         # continua na fila, intocada


def test_same_timestamp_is_used_and_raw_precedes_filtered_state():
    e = enricher()
    e.add([Obs(5.0, "full", 0.9, "low", 0.8)])
    vals, _ = e.row(5.0)
    assert vals[COL["health_validity"]] == "ok"
    assert (vals[COL["p1_health_raw"]], vals[COL["p2_health_raw"]]) == ("full", "low")
    assert (vals[COL["p1_health_state"]], vals[COL["p2_health_state"]]) == ("unknown", "unknown")   # < 70 ms
    assert vals[COL["health_sample_age_ms"]] == "0.0" and vals[COL["p2_health_confidence"]] == "0.8000"


def test_stale_sample_becomes_unknown_but_keeps_its_age():
    e = enricher(max_age=200.0)
    e.add(stream(1.0, 1.5, "full", "full"))
    assert e.row(1.6)[0][COL["health_validity"]] == "ok"
    vals, _ = e.row(1.9)
    assert vals[COL["health_validity"]] == "stale" and vals[COL["p1_health_state"]] == "unknown"
    assert float(vals[COL["health_sample_age_ms"]]) > 200.0


def test_slots_are_independent_and_transition_token_lands_on_confirmation_row():
    e = enricher()
    e.add(stream(0.0, 1.0, "full", "medium") + stream(1.0, 2.0, "low", "medium"))
    rows = {}
    t = 0.0
    while t < 2.0:
        rows[round(t, 3)] = e.row(round(t, 3))
        t += 0.004
    assert rows[0.5][0][COL["p1_health_state"]] == "full" and rows[0.5][0][COL["p2_health_state"]] == "medium"
    assert rows[1.9][0][COL["p1_health_state"]] == "low" and rows[1.9][0][COL["p2_health_state"]] == "medium"
    tokens = [(ts, tok) for ts, (_v, toks) in rows.items() for tok in toks]
    dmg = [x for x in tokens if ":p1:full>low:" in x[1]]
    assert len(dmg) == 1 and all(tok.startswith(EVENT_PREFIX) for _ts, tok in tokens)
    tr = next(t for t in e.track.transitions if t["player"] == "p1" and t["new"] == "low")
    assert tr["observed_at_s"] == pytest.approx(1.0, abs=1e-6)
    assert tr["confirmed_at_s"] - tr["observed_at_s"] >= 0.070
    assert tr["confirmed_at_s"] <= dmg[0][0] < tr["confirmed_at_s"] + 0.004 + 1e-9     # não retroage
    assert not any(":p2:" in tok and ">low" in tok for _ts, tok in tokens)             # P2 não herdou nada
    assert len({t["id"] for t in e.track.transitions}) == len(e.track.transitions)


def test_round_boundary_resets_filter_and_never_leaks():
    rounds = [{"round": 1, "start_s": 0.0}, {"round": 2, "start_s": 10.0}]
    e = enricher(rounds, [{"round": 1, "end_s": 8.0}])
    e.add(stream(0.0, 9.0, "low", "empty") + stream(10.0, 12.0, "full", "full"))
    assert e.row(7.99)[0][COL["p2_health_state"]] == "empty"
    out = e.row(8.5)[0]                                            # intervalo conhecido pelo anfitrião
    assert out[COL["health_validity"]] == "out_of_round" and out[COL["p1_health_state"]] == "unknown"
    out = e.row(9.5)[0]
    assert out[COL["health_validity"]] == "out_of_round"
    out = e.row(10.0)[0]                                           # primeira linha do round 2
    assert out[COL["p1_health_state"]] == "unknown"                # nada do round 1 vaza
    assert e.row(10.05)[0][COL["p1_health_state"]] == "unknown"    # ainda confirmando (70 ms, não 400 ms)
    assert e.row(10.10)[0][COL["p1_health_state"]] == "full"
    e.finish()
    segs = e.segments
    r1, r2 = e.track.round_summary(segs[0], 12.0), e.track.round_summary(segs[1], 12.0)
    assert (r1["p1"]["final_state"], r1["p2"]["final_state"]) == ("low", "empty")      # não é o próximo round
    assert (r2["p1"]["initial_state"], r2["p2"]["initial_state"]) == ("full", "full")
    assert r1["coverage"] > 0.95 and r2["samples"] > 50


def test_round_without_samples_is_unknown_not_next_round():
    rounds = [{"round": 1, "start_s": 0.0}, {"round": 2, "start_s": 10.0}]
    e = enricher(rounds)
    e.add(stream(10.0, 11.0, "full", "full"))
    assert e.row(9.999)[0][COL["health_validity"]] == "no_sample"
    e.row(10.5)
    r1 = e.track.round_summary(e.segments[0], 11.0)
    assert r1["samples"] == 0 and r1["p1"]["final_state"] == "unknown" and r1["p1"]["final_at_s"] is None


def test_out_of_order_and_error_observations_are_dropped():
    e = enricher()
    e.add([Obs(1.0, "full", 0.9, "full", 0.9), Obs(0.5, "low", 0.9, "low", 0.9), Obs(1.03, None, None, None, None),
           Obs(1.04, "full", 0.9, "full", 0.9)])
    vals, _ = e.row(1.05)
    assert vals[COL["p1_health_raw"]] == "full" and e.track.out_of_order == 1 and e.track.errors == 1


def test_meta_block_and_idempotent_strip():
    rounds = [{"round": 1, "start_s": 0.0, "source": "capture_start"}]
    meta = {"columns": ["Timestamp", "Evento"], "rounds": rounds, "round_ends": []}
    e = enricher(rounds)
    e.add(stream(0.0, 1.0, "full", "full"))
    e.row(1.0)
    apply_to_meta(meta, e.track, e.segments, {"mode": "video_import", "status": "complete"}, 1.0)
    assert meta["health"]["columns"] == HEALTH_COLUMNS and meta["rounds"][0]["health"]["p1"]["final_state"] == "full"
    assert "series" not in meta["health"] and len(meta["health"]["transitions"]) == 2
    strip_meta(meta, ["Timestamp", "Evento"])
    assert meta == {"columns": ["Timestamp", "Evento"], "rounds": [{"round": 1, "start_s": 0.0,
                                                                     "source": "capture_start"}], "round_ends": []}
    assert strip_event_tokens("duel:2;health_state_changed:h0001:p1:full>low:1.000000;mapping:p1") == "duel:2;mapping:p1"
