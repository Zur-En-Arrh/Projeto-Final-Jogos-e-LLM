#!/usr/bin/env python3
"""Ferramenta de conferência (não faz parte da saída do logger): detecta os rounds ("Duel N") no áudio de um WAV
e, opcionalmente, corta o WAV por round.

Uso:  python analyze_audio.py gravacao.wav            # imprime os marcadores
      python analyze_audio.py gravacao.wav --split    # também grava partida_001_roundN.wav ...
"""
import sys
import wave
from pathlib import Path

import numpy as np

import audio_rounds as ar
from make_refs import read_wav


def build_rounds(events, total_s):
    """Intervalos [Duel N, início da queda de som seguinte) para cortar o WAV de conferência."""
    starts = [e for e in events if e["kind"] == "round_start"]
    ends = [e["t"] for e in events if e["kind"] == "round_end"]
    out = []
    for i, s in enumerate(starts):
        nxt = starts[i + 1]["t"] if i + 1 < len(starts) else total_s
        out.append({"label": f"round{s['round']}", "round": s["round"], "start": s["t"],
                    "end": min([t for t in ends if t > s["t"]] + [nxt])})
    return out


def write_wav(path, data, sr):
    pcm = (np.clip(data, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = Path(sys.argv[1])
    data, sr = read_wav(path)
    total = len(data) / sr
    det = ar.RoundDetector()
    print("reconhecimento de fala:", "ativo" if det.asr_available else "INDISPONÍVEL (pip install pocketsphinx)")
    events = ar.detect_offline(ar.to_16k_mono(data, sr))
    for e in events:
        print(f"{e.kind:12s} {e.t:8.2f}s  round {e.round}  conf {e.conf:.2f}  {e.note}")
    dicts = [{"kind": e.kind, "t": e.t, "round": e.round, "fight_t": e.fight_t, "conf": e.conf} for e in events]
    rounds = build_rounds(dicts, total)
    if "--split" in sys.argv:
        for seq, r in enumerate(rounds, 1):
            name = f"partida_{seq:03d}_{r['label']}.wav"
            write_wav(path.with_name(name), data[int(r["start"] * sr):int(r["end"] * sr)], sr)
            print(f"  {name}: {r['start']:.2f}s -> {r['end']:.2f}s ({r['end'] - r['start']:.1f}s)")
