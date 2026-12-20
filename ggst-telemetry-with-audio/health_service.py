"""Serviço de reconhecimento das barras de vida (P1/P2), SEM escrita de arquivos.

Fluxo (idêntico ao rastreador `health-bar-opencv/src/track_health_ml.py`):
    frame BGR -> recorte da ROI normalizada de cada slot -> flip se configurado -> preprocess_image (igual ao treino)
    -> YOLO11n-cls em batch de 2 -> classe/confiança/probabilidades -> filtro temporal por jogador.

O modelo é carregado UMA vez (`start()`), com warm-up. P1/P2 são os SLOTS da HUD, nunca o lado do personagem.
`torch`/`ultralytics` só são importados em `start()`: sem eles o aplicativo continua capturando inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from health_filter import STATES, UNKNOWN, TemporalFilter, Transition, temporal_config

CLASSES = ("empty", "full", "low", "medium")          # ordem de model.names do best.pt (conferida no start)
PLAYERS = ("p1", "p2")
MODEL_DIR_NAME = "health_model"


class HealthUnavailable(RuntimeError):
    """Módulo de vida indisponível (dependência, pesos, configuração ou dispositivo)."""


# --------------------------------------------------------------------------- #
# Arquivos empacotados (pesos + calibração)
# --------------------------------------------------------------------------- #
def bundled_dir() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / MODEL_DIR_NAME


def default_model_path() -> Path:
    return bundled_dir() / "best.pt"


def default_config_path() -> Path:
    return bundled_dir() / "tracking.json"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Configuração (tracking.json)
# --------------------------------------------------------------------------- #
def validate_config(cfg: dict) -> dict:
    """Valida ROI/preprocessamento e completa o bloco temporal com os padrões. Levanta ValueError."""
    if not isinstance(cfg, dict):
        raise ValueError("configuração de vida inválida (esperado um objeto JSON)")
    roi = cfg.get("roi")
    if not isinstance(roi, dict):
        raise ValueError("configuração de vida sem 'roi'")
    out_roi = {}
    for player in PLAYERS:
        r = roi.get(player)
        if not isinstance(r, dict):
            raise ValueError(f"ROI ausente para {player}")
        try:
            x, y, w, h = (float(r[k]) for k in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"ROI de {player} precisa de x, y, w, h numéricos") from None
        if not (0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x + w <= 1.0001 and y + h <= 1.0001):
            raise ValueError(f"ROI de {player} fora da área de jogo normalizada (0..1)")
        out_roi[player] = {"x": x, "y": y, "w": w, "h": h, "flip": bool(r.get("flip", False))}
    pre = cfg.get("preprocessing")
    if not isinstance(pre, dict) or pre.get("mode") not in ("letterbox", "stretch"):
        raise ValueError("preprocessing.mode deve ser 'letterbox' ou 'stretch'")
    size, sh = int(pre.get("size", 224)), int(pre.get("stretch_height", 48))
    if size <= 0 or sh <= 0:
        raise ValueError("preprocessing.size e stretch_height devem ser positivos")
    return {"roi": out_roi,
            "preprocessing": {"mode": pre["mode"], "size": size, "stretch_height": sh},
            "temporal": temporal_config(cfg.get("temporal"))}


def load_config(path: Path | str | None = None, temporal_overrides: dict | None = None) -> dict:
    path = Path(path) if path else default_config_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise HealthUnavailable(f"configuração de vida não encontrada: {path} ({exc})") from None
    except ValueError as exc:
        raise HealthUnavailable(f"configuração de vida ilegível: {path} ({exc})") from None
    try:
        cfg = validate_config(data)
    except ValueError as exc:
        raise HealthUnavailable(str(exc)) from None
    if temporal_overrides:
        cfg["temporal"] = temporal_config({**cfg["temporal"], **temporal_overrides})
    return cfg


# --------------------------------------------------------------------------- #
# Recorte e preprocessamento (cópia fiel de build_dataset.preprocess_image / track_health_ml.crop_roi)
# --------------------------------------------------------------------------- #
def roi_box(width: int, height: int, roi: dict) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) em pixels, com o MESMO arredondamento do rastreador original."""
    x1 = max(0, round(roi["x"] * width))
    y1 = max(0, round(roi["y"] * height))
    x2 = min(width, round((roi["x"] + roi["w"]) * width))
    y2 = min(height, round((roi["y"] + roi["h"]) * height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("ROI inválida para o tamanho do frame")
    return x1, y1, x2, y2


def crop_roi(frame: np.ndarray, roi: dict) -> np.ndarray:
    import cv2
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = roi_box(width, height, roi)
    crop = frame[y1:y2, x1:x2].copy()
    if roi.get("flip", False):
        crop = cv2.flip(crop, 1)
    return crop


def preprocess_image(image: np.ndarray, size: int = 224, mode: str = "letterbox", stretch_height: int = 48):
    import cv2
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Imagem invalida.")
    if mode == "letterbox":
        scale = min(size / width, size / height)
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
    elif mode == "stretch":
        new_width = size
        new_height = min(size, stretch_height)
    else:
        raise ValueError(f"Modo invalido: {mode}")
    interpolation = cv2.INTER_AREA if new_width <= width and new_height <= height else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)            # padding cinza neutro
    offset_x = (size - new_width) // 2
    offset_y = (size - new_height) // 2
    canvas[offset_y:offset_y + new_height, offset_x:offset_x + new_width] = resized
    return canvas


def strip_box(width: int, height: int, roi_cfg: dict) -> tuple[int, int, int, int]:
    """Menor retângulo (x1, y1, x2, y2) que contém as duas barras: é só isso que a captura de tela precisa ler."""
    boxes = [roi_box(width, height, roi_cfg[p]) for p in PLAYERS]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


# --------------------------------------------------------------------------- #
# Tipos de saída
# --------------------------------------------------------------------------- #
@dataclass
class Prediction:
    """Saída bruta do classificador para uma barra."""
    raw: str | None
    confidence: float | None
    probabilities: dict = field(default_factory=dict)


@dataclass
class PlayerHealth:
    raw: str | None
    state: str
    confidence: float | None
    probabilities: dict
    observed_at: float | None = None      # s: preenchidos só na amostra em que a transição é confirmada
    confirmed_at: float | None = None
    validity: str = "ok"


@dataclass
class HealthSample:
    timestamp_s: float                    # instante de AQUISIÇÃO do frame (nunca o fim da inferência)
    p1: PlayerHealth
    p2: PlayerHealth
    processing_ms: float = 0.0            # recorte + preprocessamento + inferência + filtro
    inference_ms: float = 0.0
    transitions: list = field(default_factory=list)     # [(player, Transition)]

    def player(self, slot: str) -> PlayerHealth:
        return self.p1 if slot == "p1" else self.p2


def _silence_std_streams() -> None:
    # Executável --windowed do PyInstaller: sys.stdout/sys.stderr são None e bibliotecas que escrevem neles quebram.
    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Serviço
# --------------------------------------------------------------------------- #
class HealthService:
    """process(frame_bgr, timestamp_s) -> HealthSample · classify(frame_bgr) -> predições brutas · reset() · close().

    `classifier` (opcional, para testes/fonte simulada): callable(list[np.ndarray]) -> list[dict classe->prob].
    """

    def __init__(self, model_path: Path | str | None = None, config: dict | None = None, device: str = "auto",
                 classifier=None):
        self.model_path = Path(model_path) if model_path else default_model_path()
        self.config = validate_config(config) if config is not None else load_config()
        self.requested_device = (device or "auto").lower()
        self.device = "cpu"
        self._classifier = classifier
        self._model = None
        self.model_sha256 = ""
        self.started = False
        self.filters = {p: TemporalFilter(self.config["temporal"]) for p in PLAYERS}

    # ---- ciclo de vida -------------------------------------------------------
    def start(self) -> "HealthService":
        if self.started:
            return self
        if self._classifier is None:
            self._load_model()
        size = self.config["preprocessing"]["size"]
        dummy = np.zeros((size, size, 3), dtype=np.uint8)
        for _ in range(3):                                 # warm-up com batch de duas imagens
            self._predict([dummy, dummy])
        self.started = True
        return self

    def _load_model(self) -> None:
        if not self.model_path.is_file():
            raise HealthUnavailable(f"pesos não encontrados: {self.model_path}")
        _silence_std_streams()
        os.environ.setdefault("YOLO_VERBOSE", "false")
        try:
            import torch
            from ultralytics import YOLO
        except Exception as exc:                           # ImportError, DLL ausente, etc.
            raise HealthUnavailable(f"dependências do modelo ausentes (torch/ultralytics): {exc}") from None
        want = self.requested_device
        if want in ("auto", ""):
            self.device = "0" if torch.cuda.is_available() else "cpu"
        elif want in ("gpu", "cuda", "0", "cuda:0"):
            if not torch.cuda.is_available():
                raise HealthUnavailable("GPU (CUDA) selecionada, mas o PyTorch instalado não enxerga CUDA")
            self.device = "0"
        else:
            self.device = want
        try:
            model = YOLO(str(self.model_path))
        except Exception as exc:
            raise HealthUnavailable(f"falha ao carregar o modelo: {exc}") from None
        names = set(getattr(model, "names", {}).values())
        if names != set(CLASSES):
            raise HealthUnavailable(f"classes do modelo incompatíveis: {sorted(names)}")
        self._model = model
        self.model_sha256 = file_sha256(self.model_path)

    def close(self) -> None:
        self._model = None
        self.started = False
        torch = sys.modules.get("torch")          # nunca importa torch só para fechar (import frio leva segundos)
        try:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def reset(self) -> None:
        for f in self.filters.values():
            f.reset()

    def info(self) -> dict:
        """Identificação para os metadados (sem estados nem séries)."""
        return {"model": {"file": self.model_path.name, "sha256": self.model_sha256,
                          "architecture": "YOLO11n-cls", "classes": list(CLASSES), "device": self.device},
                "config": {"roi": self.config["roi"], "preprocessing": self.config["preprocessing"],
                           "temporal": self.config["temporal"]}}

    # ---- inferência ----------------------------------------------------------
    def _predict(self, images: list) -> list[dict]:
        if self._classifier is not None:
            return self._classifier(images)
        results = self._model.predict(images, imgsz=self.config["preprocessing"]["size"], device=self.device,
                                      verbose=False)
        out = []
        for res in results:
            probs = res.probs.data.detach().cpu().numpy()
            out.append({res.names[i]: float(p) for i, p in enumerate(probs)})      # mapeado por model.names
        return out

    def prepare(self, crop: np.ndarray) -> np.ndarray:
        pre = self.config["preprocessing"]
        return preprocess_image(crop, size=pre["size"], mode=pre["mode"], stretch_height=pre.get("stretch_height", 48))

    def classify_crops(self, crops: dict) -> tuple[dict, float]:
        """crops = {"p1": BGR já recortado e espelhado, "p2": ...}. Devolve ({slot: Prediction}, inference_ms)."""
        if not self.started:
            raise HealthUnavailable("serviço de vida não iniciado")
        images = [self.prepare(crops[p]) for p in PLAYERS]
        t0 = time.perf_counter()
        probs = self._predict(images)
        inference_ms = (time.perf_counter() - t0) * 1000
        preds = {}
        for player, pr in zip(PLAYERS, probs):
            if not pr:
                preds[player] = Prediction(None, None, {})
                continue
            label = max(pr, key=pr.get)
            preds[player] = Prediction(label, float(pr[label]), dict(pr))
        return preds, inference_ms

    def classify(self, frame_bgr: np.ndarray) -> tuple[dict, float]:
        """Predição bruta (sem filtro temporal) de um frame da ÁREA DE JOGO inteira."""
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.shape[2] < 3:
            raise ValueError("frame inválido (esperado BGR HxWx3)")
        frame = frame_bgr[:, :, :3]
        return self.classify_crops({p: crop_roi(frame, self.config["roi"][p]) for p in PLAYERS})

    def filter(self, preds: dict, timestamp_s: float, started: float | None = None,
               inference_ms: float = 0.0) -> HealthSample:
        started = time.perf_counter() if started is None else started
        players, transitions = {}, []
        for player in PLAYERS:
            pr = preds[player]
            flt = self.filters[player]
            state = flt.update(pr.raw, pr.confidence, timestamp_s)
            tr: Transition | None = flt.transition
            if tr is not None:
                transitions.append((player, tr))
            players[player] = PlayerHealth(pr.raw, state, pr.confidence, pr.probabilities,
                                           tr.observed_at if tr else None, tr.confirmed_at if tr else None,
                                           "ok" if state != UNKNOWN else "unknown")
        return HealthSample(timestamp_s, players["p1"], players["p2"],
                            (time.perf_counter() - started) * 1000, inference_ms, transitions)

    def process(self, frame_bgr: np.ndarray, timestamp_s: float) -> HealthSample:
        started = time.perf_counter()
        preds, inference_ms = self.classify(frame_bgr)
        return self.filter(preds, timestamp_s, started, inference_ms)

    def process_crops(self, crops: dict, timestamp_s: float) -> HealthSample:
        started = time.perf_counter()
        preds, inference_ms = self.classify_crops(crops)
        return self.filter(preds, timestamp_s, started, inference_ms)


__all__ = ["CLASSES", "PLAYERS", "STATES", "UNKNOWN", "HealthService", "HealthSample", "HealthUnavailable",
           "PlayerHealth", "Prediction", "crop_roi", "default_config_path", "default_model_path", "load_config",
           "preprocess_image", "roi_box", "strip_box", "validate_config"]
