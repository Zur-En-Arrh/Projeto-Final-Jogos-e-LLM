"""Detector de rounds pelo áudio do jogo (Guilty Gear -Strive-): cada "Duel N" inicia um round.

Como funciona (calibrado em duas gravações reais):
  1. "Zona de transição": entre rounds a música/efeitos caem (energia de 2,5–7,5 kHz fica ≥8 dB abaixo do
     nível local por >2 s, com trechos picotados unidos se separados por <1 s) e a voz do narrador aparece.
  2. Dentro da zona, o reconhecedor de fala offline (pocketsphinx) procura a palavra "duel". Zona sem "duel"
     (ex.: tela de fim de partida) só encerra o round anterior.
  3. "Duel 1" é reconhecido por correlação com trechos de referência (audio_refs/duel1_*.npy); os demais
     rounds são numerados pela contagem dentro da partida (o contador reinicia em `reset()`, chamado no F8).
  4. Fim do round ≈ início da zona de transição (o som do jogo cai logo depois do KO).
Sem pocketsphinx instalado, toda zona de transição é tratada como início de round (menos confiável).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

SR = 16000
NFFT = 512
HOP = 160                  # 10 ms
N_MEL = 40
FPS = SR / HOP             # 100 quadros/s

_BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
REF_DIRS = [_BASE / "audio_refs"]
if getattr(sys, "frozen", False):
    REF_DIRS.append(Path(sys.executable).resolve().parent / "audio_refs")   # referências do usuário

ZONE_DROP_DB = -8.0        # queda de HF (dB vs. nível local) para contar como "abafado"
ZONE_MERGE_GAP = 1.0       # s: junta trechos baixos separados por menos que isso
ZONE_MIN_LEN = 2.0         # s: duração mínima da zona
ZONE_MIN_VOICE_DB = -75.0  # abaixo disso o quadro conta como silêncio digital
ZONE_MIN_SOUND_FRAC = 0.5  # fração mínima de quadros com som real dentro da zona (zonas reais: ≥0,98)
ZONE_SETTLE = 1.3          # s: espera após o fim da zona antes de decidir (> ZONE_MERGE_GAP)
DUEL_BEFORE_END = 1.5      # s: sem ASR, Duel ≈ fim da zona − 1,5 s
DUEL1_THRESHOLD = 0.70     # NCC mínimo para "Duel 1" (exemplos reais: 0,82–1,00; falsos: ≤0,60)
ASR_THRESHOLD = "1e-5"     # limiar do keyword spotting para "duel"


# --------------------------------------------------------------------------- #
# Características
# --------------------------------------------------------------------------- #
def _mel_fb(n_mels=N_MEL, n_fft=NFFT, sr=SR, fmin=80, fmax=6000) -> np.ndarray:
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        lo, c, hi = bins[i], bins[i + 1], bins[i + 2]
        for k in range(lo, c):
            fb[i, k] = (k - lo) / max(1, c - lo)
        for k in range(c, hi):
            fb[i, k] = (hi - k) / max(1, hi - c)
    return fb


_FB = _mel_fb()
_FREQS = np.fft.rfftfreq(NFFT, 1 / SR)
_HF = (_FREQS >= 2500) & (_FREQS < 7500)
_LO = (_FREQS >= 150) & (_FREQS < 2500)


def to_16k_mono(samples: np.ndarray, sr: int) -> np.ndarray:
    """float32 (n,) ou (n, ch) -> mono 16 kHz."""
    x = samples.mean(axis=1) if samples.ndim == 2 else samples
    if sr != SR:
        from math import gcd
        g = gcd(SR, sr)
        x = signal.resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


def features(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hf_db, lo_db, logmel[40, T]) com 10 ms por quadro."""
    _f, _t, z = signal.stft(x, SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None)
    p = np.abs(z) ** 2
    return 10 * np.log10(p[_HF].sum(0) + 1e-12), 10 * np.log10(p[_LO].sum(0) + 1e-12), np.log(_FB @ p + 1e-10)


# --------------------------------------------------------------------------- #
# Zonas de transição
# --------------------------------------------------------------------------- #
@dataclass
class Zone:
    start: float
    end: float


def find_zones(hf: np.ndarray, lo: np.ndarray) -> list[Zone]:
    hf_s = median_filter(hf, size=11, mode="nearest")
    ref = median_filter(hf_s, size=2001, mode="constant", cval=float(np.median(hf_s)))
    d = np.diff(np.r_[0, ((hf_s - ref) < ZONE_DROP_DB).astype(np.int8), 0])
    runs = [[int(a), int(b)] for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if b - a >= 10]
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= ZONE_MERGE_GAP * FPS:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    zones = []
    for a, b in merged:
        if (b - a) / FPS < ZONE_MIN_LEN:
            continue
        if float((lo[a:b] > ZONE_MIN_VOICE_DB).mean()) < ZONE_MIN_SOUND_FRAC:   # silêncio / jogo mudo
            continue
        zones.append(Zone(a / FPS, b / FPS))
    return zones


# --------------------------------------------------------------------------- #
# Duel 1 (modelo de áudio)
# --------------------------------------------------------------------------- #
def load_refs() -> list[np.ndarray]:
    refs = []
    for d in REF_DIRS:
        if d.is_dir():
            refs += [np.load(p) for p in sorted(d.glob("duel1_*.npy"))]
    return refs


def _ncc(a: np.ndarray, tpl_vec: np.ndarray) -> float:
    v = a.ravel() - a.mean()
    return float(v @ tpl_vec / (np.linalg.norm(v) + 1e-9))


def duel1_score(logmel: np.ndarray, t0: float, t1: float, refs: list[np.ndarray]) -> float:
    """Melhor correlação com os modelos de Duel 1 com início entre t0 e t1 (s, relativos ao logmel)."""
    best, total = -1.0, logmel.shape[1]
    for ref in refs:
        tpl = ref.ravel() - ref.mean()
        tpl = tpl / np.linalg.norm(tpl)
        length = ref.shape[1]
        for s in range(max(0, int(t0 * FPS)), int(t1 * FPS), 2):
            if s + length > total:
                break
            best = max(best, _ncc(logmel[:, s:s + length], tpl))
    return best


# --------------------------------------------------------------------------- #
# Reconhecimento da palavra "duel" (pocketsphinx, offline)
# --------------------------------------------------------------------------- #
class AsrDuel:
    """Reconhece a palavra "duel" (pocketsphinx). Determinístico: o trecho (com ~4 s de pré-roll) é decodificado
    INTEIRO de uma vez, com decoder novo e normalização 'batch', e o nível é normalizado pelo pico do buffer
    inteiro. (Decodificação em blocos com decoder reaproveitado deu resultados dependentes do histórico.)
    Limiar 1e-5: 7/7 zonas corretas nos dois arquivos de calibração; 1e-8 gerou um falso 'duel'."""

    PRE_ROLL = 4.0
    THRESHOLD = "1e-5"

    def __init__(self):
        self.ok = False
        try:
            self._make()                              # valida a instalação
            self.ok = True
        except Exception:
            self.ok = False
        self._sos = signal.butter(4, [150, 5000], btype="band", fs=SR, output="sos")

    @classmethod
    def _make(cls):
        from pocketsphinx import Decoder, get_model_path
        mp = get_model_path()
        kws = Path(os.environ.get("TEMP", "/tmp")) / f"strive_duel_kws_{cls.THRESHOLD}.list"
        kws.write_text(f"duel /{cls.THRESHOLD}/\n", encoding="utf-8")
        return Decoder(hmm=os.path.join(mp, "en-us", "en-us"),
                       dict=os.path.join(mp, "en-us", "cmudict-en-us.dict"),
                       kws=str(kws), loglevel="FATAL", samprate=16000, cmn="batch")

    def prefilter(self, x16: np.ndarray) -> tuple[np.ndarray, float]:
        y = signal.sosfilt(self._sos, x16)
        return y, float(np.abs(y).max())

    def find(self, y: np.ndarray, peak: float) -> list[float]:
        """y = áudio JÁ filtrado (prefilter) do trecho com pré-roll; peak = pico do buffer inteiro.
        Retorna tempos (s, relativos ao início de y) de 'duel'."""
        if not self.ok or len(y) < SR // 2 or peak < 1e-4:
            return []
        pcm = (np.clip(y / peak * 0.9, -1, 1) * 32767).astype(np.int16).tobytes()
        d = self._make()
        d.start_utt()
        d.process_raw(pcm, False, True)
        d.end_utt()
        return [round(seg.start_frame / 100, 2) for seg in (d.seg() or []) if seg.word.strip() == "duel"]


# --------------------------------------------------------------------------- #
# Máquina de estados e fluxo contínuo
# --------------------------------------------------------------------------- #
@dataclass
class RoundEvent:
    kind: str                 # "round_start" | "round_end"
    t: float                  # segundos desde o início do fluxo de áudio
    round: int | None
    conf: float = 1.0
    fight_t: float | None = None     # (round_start) quando o som do jogo volta = luta começa
    note: str = ""

    def as_dict(self) -> dict:
        return {"kind": self.kind, "t": round(self.t, 3), "round": self.round, "conf": round(self.conf, 2),
                "fight_t": None if self.fight_t is None else round(self.fight_t, 3), "note": self.note}


class RoundDetector:
    """Recebe blocos de áudio 16 kHz mono e devolve RoundEvents (tempos desde o início do fluxo)."""

    def __init__(self, window_s: float = 60.0, step_s: float = 1.0, use_asr: bool = True,
                 refs: list | None = None, asr: AsrDuel | None = None):
        self.window, self.step = int(window_s * SR), int(step_s * SR)
        self.buf = np.zeros(0, dtype=np.float32)
        self.total = 0
        self.since = 0
        self.refs = load_refs() if refs is None else refs
        self.asr = (asr if asr is not None else AsrDuel()) if use_asr else None
        self.round = 0
        self.in_round = False
        self.processed: list[tuple[float, float]] = []
        self.ignore_before = -1.0

    @property
    def asr_available(self) -> bool:
        return bool(self.asr and self.asr.ok)

    def reset(self, t_stream: float | None = None) -> None:
        """Nova partida (F8): contador de rounds volta a zero; zonas que terminaram antes são ignoradas."""
        self.round, self.in_round = 0, False
        self.ignore_before = (self.total / SR) if t_stream is None else t_stream

    def push(self, block: np.ndarray) -> list[RoundEvent]:
        self.buf = np.concatenate([self.buf, block.astype(np.float32)])[-self.window:]
        self.total += len(block)
        self.since += len(block)
        if self.since < self.step:
            return []
        self.since = 0
        return self._analyze()

    def flush(self) -> list[RoundEvent]:
        """Fim do fluxo: decide zonas pendentes."""
        return self._analyze(final=True)

    def _analyze(self, final: bool = False) -> list[RoundEvent]:
        t_off = (self.total - len(self.buf)) / SR
        t_end = self.total / SR
        hf, lo, lm = features(self.buf)
        out: list[RoundEvent] = []
        for z in find_zones(hf, lo):
            a0, a1 = z.start + t_off, z.end + t_off
            if any(abs(a0 - p0) < 2.0 or (a0 < p1 and a1 > p0) for p0, p1 in self.processed):
                continue
            if a1 < self.ignore_before:
                continue
            if not final and t_end - a1 < ZONE_SETTLE:
                continue                                           # ainda pode crescer
            if z.start < 1.0 and t_off > 0:
                continue                                           # cortada pelo começo do buffer
            self.processed.append((a0, a1))
            out += self._on_zone(z, t_off, lm)
        return out

    def _on_zone(self, z: Zone, t_off: float, lm: np.ndarray) -> list[RoundEvent]:
        out: list[RoundEvent] = []
        a0, a1 = z.start + t_off, z.end + t_off
        if self.in_round:
            out.append(RoundEvent("round_end", a0, self.round, 0.7, note="queda de som antes do próximo round"))
            self.in_round = False
        duel_t, conf, note = a1 - DUEL_BEFORE_END, 0.5, "zona de transição (sem reconhecimento de fala)"
        has_duel = True
        if self.asr_available:
            i0 = max(0, int((z.start - AsrDuel.PRE_ROLL) * SR))
            i1 = min(len(self.buf), int((z.end + 0.4) * SR))
            y, peak = self.asr.prefilter(self.buf)
            hits = [h + i0 / SR for h in self.asr.find(y[i0:i1], peak)]
            hits = [h for h in hits if z.start - 0.5 <= h <= z.end]      # só dentro da zona (descarta o pré-roll)
            if hits:
                duel_t, conf, note = hits[0] + t_off, 0.9, "'duel' reconhecido + zona de transição"
            else:
                has_duel = False                                   # ex.: tela de fim de partida
        if not has_duel:
            return out
        score = duel1_score(lm, z.start - 0.5, z.start + 2.5, self.refs) if self.refs else -1.0
        # a janela acima é relativa ao início do buffer (logmel)
        if score >= DUEL1_THRESHOLD:
            self.round, note = 1, f"{note}; Duel 1 reconhecido (corr {score:.2f})"
            conf = max(conf, min(1.0, score))
        else:
            self.round = self.round + 1 if self.round > 0 else 2
            if self.round == 2 and not out and score < DUEL1_THRESHOLD:
                note += "; número estimado"
        out.append(RoundEvent("round_start", duel_t, self.round, conf, fight_t=a1, note=note))
        self.in_round = True
        return out


def detect_offline(x16: np.ndarray, **kw) -> list[RoundEvent]:
    """Análise de um arquivo inteiro (mesma lógica do fluxo contínuo)."""
    det = RoundDetector(window_s=len(x16) / SR + 5, **kw)
    out: list[RoundEvent] = []
    for i in range(0, len(x16), SR):
        out += det.push(x16[i:i + SR])
    return out + det.flush()
