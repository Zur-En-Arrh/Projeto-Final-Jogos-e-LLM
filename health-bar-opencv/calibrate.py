
import cv2
import json
import numpy as np

CONFIG_PATH = "config/config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

video_path = config["video"]

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Não foi possível abrir o vídeo.")

# Frame de 10 segundos para calibração
cap.set(cv2.CAP_PROP_POS_MSEC, 40000)

ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Não foi possível ler o frame.")

def recortar_roi(frame, roi):
    x, y, w, h = roi
    return frame[y:y+h, x:x+w]

roi_p1 = recortar_roi(frame, config["roi_p1"])
roi_p2 = recortar_roi(frame, config["roi_p2"])

lower = np.array(config["hsv_lower"], dtype=np.uint8)
upper = np.array(config["hsv_upper"], dtype=np.uint8)

def gerar_mascara(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)

    return mask

mask_p1 = gerar_mascara(roi_p1)
mask_p2 = gerar_mascara(roi_p2)

# Aumentar os recortes para facilitar a visualização
roi_p1_big = cv2.resize(
    roi_p1, None, fx=3, fy=3,
    interpolation=cv2.INTER_NEAREST
)

mask_p1_big = cv2.resize(
    mask_p1, None, fx=3, fy=3,
    interpolation=cv2.INTER_NEAREST
)

roi_p2_big = cv2.resize(
    roi_p2, None, fx=3, fy=3,
    interpolation=cv2.INTER_NEAREST
)

mask_p2_big = cv2.resize(
    mask_p2, None, fx=3, fy=3,
    interpolation=cv2.INTER_NEAREST
)

cv2.imshow("P1 - Original", roi_p1_big)
cv2.imshow("P1 - Mascara HSV", mask_p1_big)

cv2.imshow("P2 - Original", roi_p2_big)
cv2.imshow("P2 - Mascara HSV", mask_p2_big)

print("Pressione qualquer tecla para fechar.")

cv2.waitKey(0)
cv2.destroyAllWindows()
