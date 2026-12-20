
import cv2
import json
from pathlib import Path

VIDEO_PATH = "videos/Match_001.mkv"
CONFIG_PATH = "config/config.json"

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Não foi possível abrir: {VIDEO_PATH}")

# Pega um frame próximo de 10 segundos
cap.set(cv2.CAP_PROP_POS_MSEC, 40000)

ret, frame = cap.read()

cap.release()

if not ret:
    raise RuntimeError("Não foi possível ler o frame.")

print("Selecione a barra de vida do Player 1.")
print("Pressione ENTER ou SPACE para confirmar.")
print("Pressione C para cancelar.")

roi_p1 = cv2.selectROI(
    "Selecionar Health Bar P1",
    frame,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

print("Selecione a barra de vida do Player 2.")

roi_p2 = cv2.selectROI(
    "Selecionar Health Bar P2",
    frame,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

config = {
    "video": VIDEO_PATH,
    "roi_p1": list(map(int, roi_p1)),
    "roi_p2": list(map(int, roi_p2)),
    "sample_interval": 0.1,
    "hsv_lower": [20, 50, 50],
    "hsv_upper": [100, 255, 255],
    "thresholds": {
        "full": 0.85,
        "medium": 0.50,
        "low": 0.01
    }
}

Path("config").mkdir(exist_ok=True)

with open(CONFIG_PATH, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=4)

print("\nConfiguração salva em:", CONFIG_PATH)
print(config)
