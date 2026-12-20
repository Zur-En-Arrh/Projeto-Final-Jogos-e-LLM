
import argparse
import json
from pathlib import Path

import cv2


def select_roi(frame, player):

    height, width = frame.shape[:2]

    scale = min(
        1.0,
        1280 / width,
        720 / height
    )

    preview = cv2.resize(
        frame,
        (
            round(width * scale),
            round(height * scale)
        )
    )

    window = f"Selecione a barra de {player}"

    print(f"Selecione a barra de {player}.")
    print("Confirme pressionando ENTER.")

    x, y, w, h = cv2.selectROI(
        window,
        preview,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        raise RuntimeError("ROI invalida.")

    ph, pw = preview.shape[:2]

    return {
        "x": x / pw,
        "y": y / ph,
        "w": w / pw,
        "h": h / ph
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        required=True
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=10.0
    )

    parser.add_argument(
        "--mode",
        choices=["letterbox", "stretch"],
        required=True
    )

    parser.add_argument(
        "--flip-p1",
        action="store_true"
    )

    parser.add_argument(
        "--flip-p2",
        action="store_true"
    )

    parser.add_argument(
        "--output",
        default="config/tracking.json"
    )

    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        raise RuntimeError("Video nao encontrado.")

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        args.seconds * 1000
    )

    success, frame = cap.read()

    cap.release()

    if not success:
        raise RuntimeError("Frame indisponivel.")

    p1 = select_roi(frame, "P1")
    p2 = select_roi(frame, "P2")

    p1["flip"] = args.flip_p1
    p2["flip"] = args.flip_p2

    config = {
        "roi": {
            "p1": p1,
            "p2": p2
        },
        "preprocessing": {
            "mode": args.mode,
            "size": 224,
            "stretch_height": 48
        },
        "temporal": {
            "min_confidence": 0.60,
            "confirmation_frames": 3,
            "empty_confirmation_frames": 5,
            "max_uncertain_frames": 10
        }
    }

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8"
    )

    print(f"Configuracao salva: {output}")


if __name__ == "__main__":
    main()
