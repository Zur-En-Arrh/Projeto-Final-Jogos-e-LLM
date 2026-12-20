"""Filtro temporal: timestamps irregulares, dano rápido, recuperação falsa, empty, incerteza, lacuna, reset,
relógio regressivo e os tempos observed_at / confirmed_at."""
import math

import pytest

from health_filter import DEFAULT_TEMPORAL, UNKNOWN, TemporalFilter, temporal_config


def run(flt, seq):
    """seq = [(t_s, label, conf)] -> lista de (estado, transição)."""
    out = []
    for t, label, conf in seq:
        out.append((flt.update(label, conf, t), flt.transition))
    return out


def test_defaults_match_reference_values():
    assert DEFAULT_TEMPORAL == {"min_confidence": 0.60, "initial_confirmation_ms": 70,
                                "damage_confirmation_ms": 70, "recovery_confirmation_ms": 400,
                                "empty_confirmation_ms": 140, "max_uncertain_ms": 350,
                                "max_observation_gap_ms": 200}
    assert temporal_config({"min_confidence": 0.7, "bogus": 1, "empty_confirmation_ms": -5})["min_confidence"] == 0.7
    assert temporal_config({"empty_confirmation_ms": -5})["empty_confirmation_ms"] == 140


def test_initial_confirmation_and_times_irregular_timestamps():
    f = TemporalFilter()
    res = run(f, [(10.000, "full", 0.9), (10.031, "full", 0.9), (10.049, "full", 0.9), (10.073, "full", 0.9)])
    assert [s for s, _ in res] == [UNKNOWN, UNKNOWN, UNKNOWN, "full"]
    tr = res[-1][1]
    assert (tr.previous, tr.new, tr.reason) == (UNKNOWN, "full", "confirmed")
    assert tr.observed_at == pytest.approx(10.000) and tr.confirmed_at == pytest.approx(10.073)
    assert f.candidate is None and f.candidate_since is None       # limpo DEPOIS de capturar observed_at


def test_fast_damage_70ms_and_class_jump():
    f = TemporalFilter()
    run(f, [(0.00, "full", 0.9), (0.04, "full", 0.9), (0.08, "full", 0.9)])
    res = run(f, [(0.12, "low", 0.8), (0.15, "low", 0.8), (0.19, "low", 0.8)])
    assert [s for s, _ in res] == ["full", "full", "low"]          # salto full -> low permitido
    assert res[-1][1].observed_at == pytest.approx(0.12) and res[-1][1].confirmed_at == pytest.approx(0.19)


def test_short_false_recovery_is_rejected_and_long_one_accepted():
    f = TemporalFilter()
    run(f, [(0.00, "low", 0.9), (0.04, "low", 0.9), (0.08, "low", 0.9)])
    assert f.state == "low"
    res = run(f, [(0.10 + i * 0.033, "medium", 0.9) for i in range(10)])      # 0,30 s de "recuperação"
    assert all(s == "low" for s, _ in res)
    f.update("low", 0.9, 0.44)                                               # candidato cancelado
    assert f.candidate is None
    res = run(f, [(0.47 + i * 0.033, "medium", 0.9) for i in range(14)])      # agora passa de 400 ms
    assert res[-1][0] == "medium"
    tr = next(t for _, t in res if t)
    assert tr.confirmed_at - tr.observed_at >= 0.400


def test_candidate_must_be_continuous_same_class_and_confident():
    f = TemporalFilter()
    run(f, [(0.00, "full", 0.9), (0.04, "full", 0.9), (0.08, "full", 0.9)])
    # muda de classe no meio: reinicia a contagem
    res = run(f, [(0.10, "medium", 0.9), (0.13, "low", 0.9), (0.16, "medium", 0.9), (0.20, "medium", 0.9)])
    assert [s for s, _ in res] == ["full"] * 4
    # baixa confiança no meio: cancela
    res = run(f, [(0.23, "medium", 0.5), (0.26, "medium", 0.9), (0.30, "medium", 0.9)])
    assert [s for s, _ in res] == ["full"] * 3
    assert f.update("medium", 0.9, 0.34) == "medium"


def test_empty_needs_140ms_and_is_not_unknown():
    f = TemporalFilter()
    run(f, [(0.00, "low", 0.9), (0.04, "low", 0.9), (0.08, "low", 0.9)])
    res = run(f, [(0.10, "empty", 0.9), (0.17, "empty", 0.9), (0.23, "empty", 0.9), (0.24, "empty", 0.9)])
    assert [s for s, _ in res] == ["low", "low", "low", "empty"]
    assert res[-1][1].new == "empty" and res[-1][1].new != UNKNOWN


def test_low_confidence_becomes_unknown_only_after_350ms():
    f = TemporalFilter()
    run(f, [(0.00, "full", 0.9), (0.04, "full", 0.9), (0.08, "full", 0.9)])
    res = run(f, [(0.10 + i * 0.05, "full", 0.3) for i in range(9)])          # até 0,50
    states = [s for s, _ in res]
    assert states[:7] == ["full"] * 7 and states[7:] == [UNKNOWN] * 2          # 0,45 - 0,10 = 350 ms
    tr = res[7][1]
    assert (tr.previous, tr.new, tr.reason) == ("full", UNKNOWN, "uncertain")
    assert tr.observed_at == pytest.approx(0.10)
    # NaN e classe inválida contam como incerteza, nunca como empty
    g = TemporalFilter()
    assert g.update("full", math.nan, 0.0) == UNKNOWN and g.update("banana", 0.99, 0.01) == UNKNOWN
    assert g.update(None, None, 0.02) == UNKNOWN


def test_gap_over_200ms_resets():
    f = TemporalFilter()
    run(f, [(0.00, "full", 0.9), (0.04, "full", 0.9), (0.08, "full", 0.9)])
    assert f.update("full", 0.9, 0.28) == "full"                              # exatamente 200 ms: sem reset
    state = f.update("full", 0.9, 0.49)                                       # 210 ms: reset
    assert state == UNKNOWN
    assert (f.transition.previous, f.transition.new, f.transition.reason) == ("full", UNKNOWN, "gap")
    assert f.transition.observed_at == pytest.approx(0.28)


def test_regressive_clock_resets_and_manual_reset():
    f = TemporalFilter()
    run(f, [(5.00, "medium", 0.9), (5.04, "medium", 0.9), (5.08, "medium", 0.9)])
    assert f.state == "medium"
    assert f.update("medium", 0.9, 4.00) == UNKNOWN                           # relógio voltou
    run(f, [(4.04, "medium", 0.9), (4.08, "medium", 0.9)])
    assert f.state == "medium"
    f.reset()
    assert (f.state, f.candidate, f.last_timestamp, f.uncertain_since) == (UNKNOWN, None, None, None)


def test_matches_original_filter_on_random_stream():
    """Mesmos estados do temporal_filter.py original (copiado como referência) numa sequência pseudoaleatória."""
    import importlib.util
    import random
    from pathlib import Path
    ref = Path(__file__).parent / "reference_temporal_filter.py"
    spec = importlib.util.spec_from_file_location("ref_filter", ref)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = random.Random(7)
    a, b = TemporalFilter(DEFAULT_TEMPORAL), mod.TemporalFilter(dict(DEFAULT_TEMPORAL))
    t, label = 0.0, "full"
    for _ in range(20000):
        t += rng.choice([0.016, 0.017, 0.033, 0.035, 0.05, 0.21, 0.4]) if rng.random() < 0.97 else -0.5
        if rng.random() < 0.08:
            label = rng.choice(["full", "medium", "low", "empty"])
        noisy = label if rng.random() < 0.85 else rng.choice(["full", "medium", "low", "empty"])
        conf = rng.choice([0.95, 0.8, 0.61, 0.59, 0.3])
        assert a.update(noisy, conf, t) == b.update(noisy, conf, t)
