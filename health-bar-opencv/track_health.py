
import cv2
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Detector da cor normal
NORMAL_LOWER = np.array([20, 50, 50], dtype=np.uint8)
NORMAL_UPPER = np.array([100, 255, 255], dtype=np.uint8)

# Detector da cor crítica / alaranjada
CRITICAL_LOWER = np.array([5, 80, 100], dtype=np.uint8)
CRITICAL_UPPER = np.array([22, 255, 255], dtype=np.uint8)

CRITICAL_COLOR_RATIO = 0.35

CONFIG_PATH = "config/config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

VIDEO_PATH = config["video"]

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Não foi possível abrir {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / fps

interval = config.get("sample_interval", 0.1)
lower = np.array(config["hsv_lower"], dtype=np.uint8)
upper = np.array(config["hsv_upper"], dtype=np.uint8)

roi_p1 = config["roi_p1"]
roi_p2 = config["roi_p2"]

thresholds = config["thresholds"]

def recortar_roi(frame, roi):
    x, y, w, h = roi
    return frame[y:y+h, x:x+w]


def medir_preenchimento_horizontal(mask):
    altura, largura = mask.shape

    # Quantidade de pixels detectados em cada coluna
    pixels_por_coluna = np.count_nonzero(mask, axis=0)

    # Considera uma coluna preenchida se pelo menos 35%
    # da altura dela contém pixels da barra
    limite_coluna = int(altura * 0.35)

    colunas_preenchidas = (
        pixels_por_coluna >= limite_coluna
    )

    percentual = (
        np.count_nonzero(colunas_preenchidas) / largura
    )

    return float(percentual)


def detectar_preenchimento(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Máscara de cor normal
    mask_normal = cv2.inRange(
        hsv,
        NORMAL_LOWER,
        NORMAL_UPPER
    )

    # Máscara de cor crítica
    mask_critical = cv2.inRange(
        hsv,
        CRITICAL_LOWER,
        CRITICAL_UPPER
    )

    # União das duas máscaras
    mask_combined = cv2.bitwise_or(
        mask_normal,
        mask_critical
    )

    pixels_normal = cv2.countNonZero(mask_normal)
    pixels_critical = cv2.countNonZero(mask_critical)
    pixels_total = cv2.countNonZero(mask_combined)

    if pixels_total > 0:
        critical_ratio = pixels_critical / pixels_total
    else:
        critical_ratio = 0.0

    if critical_ratio >= CRITICAL_COLOR_RATIO:
        color_mode = "critical"
    else:
        color_mode = "normal"

    return mask_combined, color_mode, critical_ratio


def classificar_vida(percentual):
    if percentual >= thresholds["full"]:
        return "full"

    elif percentual >= thresholds["medium"]:
        return "medium"

    elif percentual > thresholds["low"]:
        return "low"

    else:
        return "empty"

def analisar_jogador(frame, roi):
    recorte = recortar_roi(frame, roi)

    mask, color_mode, critical_ratio = detectar_preenchimento(
        recorte
    )

    percentual = medir_preenchimento_horizontal(mask)

    estado = classificar_vida(percentual)

    return {
        "percentage": percentual,
        "state": estado,
        "color_mode": color_mode,
        "critical_ratio": critical_ratio,
        "mask": mask
    }


# Vídeo de saída para visualização
output_video_path = OUTPUT_DIR / "annotated.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    str(output_video_path),
    fourcc,
    fps,
    (width, height)
)

records = []

frame_number = 0
next_sample_time = 0.0

print(f"FPS: {fps}")
print(f"Duração: {duration:.2f} segundos")
print(f"Total de frames: {total_frames}")
print("Processando...")
p1_critical_started = False
p2_critical_started = False

while True:
    ret, frame = cap.read()

    if not ret:
        break

    timestamp = frame_number / fps

    # Processar apenas nos intervalos definidos
    if timestamp >= next_sample_time:

        p1 = analisar_jogador(frame, roi_p1)
        p2 = analisar_jogador(frame, roi_p2)
        records.append({
            "timestamp": timestamp,
            "player": 1,
            "health_percentage": round(p1["percentage"] * 100, 2),
            "health_state": p1["state"],
            "color_mode": p1["color_mode"],
            "critical_color_ratio": round(p1["critical_ratio"], 3)
        })

        records.append({
            "timestamp": timestamp,
            "player": 2,
            "health_percentage": round(p2["percentage"] * 100, 2),
            "health_state": p2["state"],
            "color_mode": p2["color_mode"],
            "critical_color_ratio": round(p2["critical_ratio"], 3)
        })

        if p1["color_mode"] == "critical" and not p1_critical_started:
            print(f"P1 entrou em vida crítica em {timestamp:.2f}s")
            p1_critical_started = True

        if p2["color_mode"] == "critical" and not p2_critical_started:
            print(f"P2 entrou em vida crítica em {timestamp:.2f}s")
            p2_critical_started = True

        next_sample_time += interval

        cv2.putText(
            frame,
            f"P1: {p1['percentage']*100:.1f}% "
            f"[{p1['state']}] {p1['color_mode']}",
            (roi_p1[0], roi_p1[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"P2: {p2['percentage']*100:.1f}% [{p2['state']}]",
            (roi_p2[0], roi_p2[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    # Desenhar os limites das ROIs
    x1, y1, w1, h1 = roi_p1
    x2, y2, w2, h2 = roi_p2

    cv2.rectangle(
        frame,
        (x1, y1),
        (x1+w1, y1+h1),
        (0, 255, 0),
        2
    )

    cv2.rectangle(
        frame,
        (x2, y2),
        (x2+w2, y2+h2),
        (0, 255, 0),
        2
    )

    out.write(frame)

    frame_number += 1

cap.release()
out.release()

# Exportar CSV
df = pd.DataFrame(records)

csv_path = OUTPUT_DIR / "health_tracking.csv"

df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8"
)

print("\nProcessamento concluído!")
print(f"CSV: {csv_path}")
print(f"Vídeo: {output_video_path}")
print(f"Total de registros: {len(df)}")
