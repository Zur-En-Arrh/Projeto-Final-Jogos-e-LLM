
import cv2
import json
import numpy as np

CONFIG_PATH = "config/config.json"

# --------------------------------------------------
# Configurações para teste
# --------------------------------------------------

# Detector normal - valores provisórios
NORMAL_LOWER = np.array([20, 50, 50], dtype=np.uint8)
NORMAL_UPPER = np.array([100, 255, 255], dtype=np.uint8)

# Detector crítico - laranja
CRITICAL_LOWER = np.array([8, 140, 120], dtype=np.uint8)
CRITICAL_UPPER = np.array([25, 255, 255], dtype=np.uint8)

# Altere para o timestamp de uma situação de vida baixa
TEST_TIMESTAMP = 68.0  # segundos

# Escolha a barra que deseja testar: 1 ou 2
PLAYER = 2

# --------------------------------------------------
# Carregar configuração das ROIs
# --------------------------------------------------

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

video_path = config["video"]

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Não foi possível abrir: {video_path}")

cap.set(cv2.CAP_PROP_POS_MSEC, TEST_TIMESTAMP * 1000)

ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Não foi possível obter o frame.")

roi = config["roi_p1"] if PLAYER == 1 else config["roi_p2"]

x, y, w, h = roi
bar = frame[y:y+h, x:x+w]

# --------------------------------------------------
# Converter para HSV e gerar máscaras
# --------------------------------------------------

hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)

mask_normal = cv2.inRange(
    hsv,
    NORMAL_LOWER,
    NORMAL_UPPER
)

mask_critical = cv2.inRange(
    hsv,
    CRITICAL_LOWER,
    CRITICAL_UPPER
)

mask_combined = cv2.bitwise_or(
    mask_normal,
    mask_critical
)

# --------------------------------------------------
# Estatísticas
# --------------------------------------------------

total_pixels = mask_normal.size

normal_pixels = cv2.countNonZero(mask_normal)
critical_pixels = cv2.countNonZero(mask_critical)
combined_pixels = cv2.countNonZero(mask_combined)

print(f"Timestamp: {TEST_TIMESTAMP:.2f}s")
print(f"Player: {PLAYER}")
print(f"ROI: {roi}")
print()

print(f"Pixels normal: {normal_pixels}")
print(f"Pixels críticos: {critical_pixels}")
print(f"Pixels combinados: {combined_pixels}")
print(f"Total pixels ROI: {total_pixels}")

print()
print(f"Normal coverage: {normal_pixels / total_pixels:.2%}")
print(f"Critical coverage: {critical_pixels / total_pixels:.2%}")
print(f"Combined coverage: {combined_pixels / total_pixels:.2%}")

# --------------------------------------------------
# Aumentar imagens para visualização
# --------------------------------------------------

scale = 4

original_big = cv2.resize(
    bar, None,
    fx=scale, fy=scale,
    interpolation=cv2.INTER_NEAREST
)

normal_big = cv2.resize(
    mask_normal, None,
    fx=scale, fy=scale,
    interpolation=cv2.INTER_NEAREST
)

critical_big = cv2.resize(
    mask_critical, None,
    fx=scale, fy=scale,
    interpolation=cv2.INTER_NEAREST
)

combined_big = cv2.resize(
    mask_combined, None,
    fx=scale, fy=scale,
    interpolation=cv2.INTER_NEAREST
)

# --------------------------------------------------
# Exibir
# --------------------------------------------------

cv2.imshow("Original", original_big)
cv2.imshow("Mask Normal", normal_big)
cv2.imshow("Mask Critical Orange", critical_big)
cv2.imshow("Mask Combined", combined_big)

print("\nPressione qualquer tecla para fechar.")

cv2.waitKey(0)
cv2.destroyAllWindows()
