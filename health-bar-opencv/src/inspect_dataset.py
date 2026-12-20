
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


CLASSES = [
    "full",
    "medium",
    "low",
    "empty"
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/classifier_v2")
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train"
    )

    args = parser.parse_args()

    manifest = pd.read_csv(
        args.dataset / "manifest.csv"
    )

    subset = manifest[
        manifest["split"] == args.split
    ]

    previews = []

    for label in CLASSES:

        candidates = subset[
            subset["label"] == label
        ]

        if candidates.empty:
            print(f"Sem exemplos: {label}")
            continue

        row = candidates.sample(
            1,
            random_state=42
        ).iloc[0]

        original = cv2.imread(
            row["image_path"]
        )

        processed = cv2.imread(
            row["dataset_path"]
        )

        if original is None or processed is None:
            print(f"Imagem invalida: {label}")
            continue

        canvas = np.full(
            (320, 850, 3),
            30,
            dtype=np.uint8
        )

        cv2.putText(
            canvas,
            label.upper(),
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Recorte original
        height, width = original.shape[:2]

        scale = min(
            540 / width,
            220 / height
        )

        original = cv2.resize(
            original,
            (
                max(1, round(width * scale)),
                max(1, round(height * scale))
            ),
            interpolation=cv2.INTER_NEAREST
        )

        h, w = original.shape[:2]

        y = 60 + (224 - h) // 2

        canvas[y:y+h, 20:20+w] = original

        # Imagem pre-processada
        processed = cv2.resize(
            processed,
            (224, 224),
            interpolation=cv2.INTER_NEAREST
        )

        canvas[60:284, 600:824] = processed

        cv2.putText(
            canvas,
            "Original",
            (20, 305),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )

        cv2.putText(
            canvas,
            "Dataset YOLO",
            (600, 305),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )

        previews.append(canvas)

    if not previews:
        print("Nenhuma imagem disponivel.")
        return

    result = np.vstack(previews)

    cv2.namedWindow(
        "Dataset Inspector",
        cv2.WINDOW_NORMAL
    )

    cv2.imshow(
        "Dataset Inspector",
        result
    )

    cv2.resizeWindow(
        "Dataset Inspector",
        850,
        900
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
