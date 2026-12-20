
import csv
import random
from pathlib import Path

import cv2


METADATA_PATH = Path("data/samples.csv")

MAX_SAMPLES = 50
SEED = 42


def load_samples():
    with METADATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def create_preview(image, sample, index, total):
    target_width = 1000

    height, width = image.shape[:2]

    scale = target_width / width

    resized = cv2.resize(
        image,
        (
            target_width,
            max(1, int(height * scale))
        ),
        interpolation=cv2.INTER_NEAREST
    )

    preview = cv2.copyMakeBorder(
        resized,
        90,
        65,
        15,
        15,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30)
    )

    lines = [
        f"Amostra {index + 1}/{total}",
        f"Video: {sample['video_id']}",
        (
            f"Player: {sample['player']} | "
            f"Timestamp: {sample['timestamp']}s"
        )
    ]

    for i, text in enumerate(lines):
        cv2.putText(
            preview,
            text,
            (15, 23 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    cv2.putText(
        preview,
        "A: anterior | D: proxima | Q: sair",
        (15, preview.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1,
        cv2.LINE_AA
    )

    return preview


def main():
    samples = load_samples()

    if not samples:
        print("Nenhuma amostra encontrada.")
        return

    rng = random.Random(SEED)

    selected = rng.sample(
        samples,
        min(MAX_SAMPLES, len(samples))
    )

    index = 0

    cv2.namedWindow(
        "Health Bar Inspector",
        cv2.WINDOW_NORMAL
    )

    while True:
        sample = selected[index]

        image = cv2.imread(
            sample["image_path"]
        )

        if image is None:
            print(
                "Imagem inválida:",
                sample["image_path"]
            )
            break

        preview = create_preview(
            image,
            sample,
            index,
            len(selected)
        )

        cv2.imshow(
            "Health Bar Inspector",
            preview
        )

        key = cv2.waitKey(0) & 0xFF

        if key == ord("d"):
            index = min(
                index + 1,
                len(selected) - 1
            )

        elif key == ord("a"):
            index = max(index - 1, 0)

        elif key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
