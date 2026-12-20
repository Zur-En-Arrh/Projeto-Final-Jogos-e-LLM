"""Filtro temporal assimétrico das barras de vida.

Mesmo algoritmo de `health-bar-opencv/src/temporal_filter.py` (timestamps em SEGUNDOS, limiares em MILISSEGUNDOS),
acrescido apenas do registro da transição: `observed_at` (início da sequência candidata que foi confirmada) e
`confirmed_at` (instante da confirmação). O estado continua causal: ele só muda em `confirmed_at`.

`unknown` é um estado operacional (sem evidência suficiente). Nunca é tratado como `empty`.
"""
from __future__ import annotations

from dataclasses import dataclass

UNKNOWN = "unknown"
STATES = ("full", "medium", "low", "empty")            # classes treinadas
ALL_STATES = STATES + (UNKNOWN,)

DEFAULT_TEMPORAL = {
    "min_confidence": 0.60,
    "initial_confirmation_ms": 70,
    "damage_confirmation_ms": 70,
    "recovery_confirmation_ms": 400,
    "empty_confirmation_ms": 140,
    "max_uncertain_ms": 350,
    "max_observation_gap_ms": 200,
}


def temporal_config(overrides: dict | None = None) -> dict:
    """Valores padrão + sobrescritas válidas (números finitos e não negativos)."""
    cfg = dict(DEFAULT_TEMPORAL)
    for key, val in (overrides or {}).items():
        if key in cfg and isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            cfg[key] = val
    return cfg


@dataclass(frozen=True)
class Transition:
    previous: str
    new: str
    observed_at: float        # s: primeira observação da sequência que levou à mudança
    confirmed_at: float       # s: observação em que o estado mudou
    reason: str               # "confirmed" | "uncertain" | "gap"


class TemporalFilter:
    STATE_ORDER = {"empty": 0, "low": 1, "medium": 2, "full": 3}

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.min_confidence = config.get("min_confidence", 0.60)
        self.initial_ms = config.get("initial_confirmation_ms", 70)
        self.damage_ms = config.get("damage_confirmation_ms", 70)
        self.recovery_ms = config.get("recovery_confirmation_ms", 400)
        self.empty_ms = config.get("empty_confirmation_ms", 140)
        self.max_uncertain_ms = config.get("max_uncertain_ms", 350)
        self.max_gap_ms = config.get("max_observation_gap_ms", 200)
        self.transition: Transition | None = None      # transição produzida pelo ÚLTIMO update (ou None)
        self.reset()

    def reset(self) -> None:
        self.state = UNKNOWN
        self.candidate = None
        self.candidate_since = None
        self.uncertain_since = None
        self.last_timestamp = None

    def clear_candidate(self) -> None:
        self.candidate = None
        self.candidate_since = None

    def required_confirmation(self, label: str) -> float:
        if label == "empty":
            return self.empty_ms
        if self.state == UNKNOWN:
            return self.initial_ms
        current = self.STATE_ORDER[self.state]
        proposed = self.STATE_ORDER[label]
        if proposed < current:
            return self.damage_ms
        if proposed > current:
            return self.recovery_ms
        return 0

    def update(self, label, confidence, timestamp: float) -> str:
        """timestamp em segundos. Devolve o estado consolidado; `self.transition` descreve a mudança, se houve."""
        self.transition = None
        now = timestamp * 1000
        previous = self.state

        if self.last_timestamp is not None:
            gap = now - self.last_timestamp
            if gap > self.max_gap_ms or gap < 0:           # lacuna ou relógio regressivo
                last = self.last_timestamp
                self.reset()
                if previous != UNKNOWN:
                    self.transition = Transition(previous, UNKNOWN, last / 1000, now / 1000, "gap")
                    previous = UNKNOWN
        self.last_timestamp = now

        # Predição inválida ou de baixa confiança (NaN cai aqui: `not nan >= x` é verdadeiro).
        if label not in self.STATE_ORDER or confidence is None or not confidence >= self.min_confidence:
            self.clear_candidate()
            if self.uncertain_since is None:
                self.uncertain_since = now
            if now - self.uncertain_since >= self.max_uncertain_ms:
                self.state = UNKNOWN
                if previous != UNKNOWN:
                    self.transition = Transition(previous, UNKNOWN, self.uncertain_since / 1000, now / 1000,
                                                 "uncertain")
            return self.state

        self.uncertain_since = None

        if label == self.state:                            # o modelo confirmou o estado atual
            self.clear_candidate()
            return self.state

        if label != self.candidate:                        # nova transição candidata
            self.candidate = label
            self.candidate_since = now

        if now - self.candidate_since >= self.required_confirmation(label):
            observed = self.candidate_since                # capturado ANTES de limpar o candidato
            self.state = label
            self.clear_candidate()
            self.transition = Transition(previous, label, observed / 1000, now / 1000, "confirmed")
        return self.state
