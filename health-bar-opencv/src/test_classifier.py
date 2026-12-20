
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

from ultralytics import YOLO


CLASSES = [
    "empty",
    "full",
    "low",
    "medium"
]


def synchronize(device):

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def collect_images(dataset_path, split):

    samples = []

    for label in CLASSES:

        directory = dataset_path / split / label

        if not directory.is_dir():
            raise FileNotFoundError(directory)

        for path in sorted(directory.iterdir()):

            if path.suffix.lower() in {
                ".png", ".jpg", ".jpeg"
            }:

                samples.append({
                    "path": path,
                    "label": label
                })

    return samples


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/classifier_pilot")
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test"
    )

    parser.add_argument(
        "--device",
        default="0"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=224
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/evaluation")
    )

    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(args.model)

    samples = collect_images(
        args.data,
        args.split
    )

    if not samples:
        raise RuntimeError(
            "Nenhuma imagem encontrada."
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    model = YOLO(str(args.model))

    print("Classes:", model.names)
    print("Imagens:", len(samples))
    print("Split:", args.split)

    if set(model.names.values()) != set(CLASSES):
        raise RuntimeError(
            "Classes do modelo incompatíveis."
        )

    # Warm-up
    dummy = np.zeros(
        (args.imgsz, args.imgsz, 3),
        dtype=np.uint8
    )

    for _ in range(3):

        model.predict(
            dummy,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False
        )

    predictions = []

    for index, sample in enumerate(
        samples,
        start=1
    ):

        image = cv2.imread(
            str(sample["path"])
        )

        if image is None:
            raise RuntimeError(
                f"Imagem invalida: {sample['path']}"
            )

        synchronize(args.device)

        start = time.perf_counter()

        result = model.predict(
            image,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False
        )[0]

        synchronize(args.device)

        elapsed = time.perf_counter() - start

        predicted_id = int(
            result.probs.top1
        )

        predicted_label = result.names[
            predicted_id
        ]

        confidence = float(
            result.probs.top1conf.item()
        )

        probabilities = (
            result.probs.data
            .detach()
            .cpu()
            .numpy()
        )

        record = {
            "image_path": str(sample["path"]),
            "true_label": sample["label"],
            "predicted_label": predicted_label,
            "confidence": confidence,
            "correct": int(
                sample["label"] == predicted_label
            ),
            "inference_ms": elapsed * 1000
        }

        for class_id, probability in enumerate(
            probabilities
        ):

            label = result.names[class_id]

            record[f"prob_{label}"] = float(
                probability
            )

        predictions.append(record)

        print(
            f"[{index}/{len(samples)}] "
            f"Real: {sample['label']} | "
            f"Pred: {predicted_label} | "
            f"Conf: {confidence:.3f}"
        )

    df = pd.DataFrame(predictions)

    y_true = df["true_label"]
    y_pred = df["predicted_label"]

    accuracy = accuracy_score(
        y_true, y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true, y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASSES,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        zero_division=0,
        output_dict=True
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES
    )

    missing_classes = sorted(
        set(CLASSES) - set(y_true)
    )

    if missing_classes:
        print(
            "[AVISO] Classes ausentes:",
            missing_classes
        )

    metrics = {
        "model": str(args.model),
        "dataset": str(args.data),
        "split": args.split,
        "total_images": len(df),

        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),

        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),

        "mean_inference_ms": float(
            df["inference_ms"].mean()
        ),

        "median_inference_ms": float(
            df["inference_ms"].median()
        ),

        "missing_classes": missing_classes,

        "classification_report": report
    }

    # Salvar predicoes individuais
    df.to_csv(
        args.output / "predictions.csv",
        index=False
    )

    # Salvar metricas
    with (
        args.output / "metrics.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Salvar matriz de confusao
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASSES
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title(
        f"Health Bar - {args.split}"
    )

    plt.tight_layout()

    plt.savefig(
        args.output / "confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)

    print("\n" + "=" * 50)
    print("RESULTADOS DA AVALIACAO")
    print("=" * 50)

    print(f"Accuracy: {accuracy:.4f}")

    print(
        f"Balanced Accuracy: "
        f"{balanced_accuracy:.4f}"
    )

    print(f"Macro F1: {macro_f1:.4f}")

    print(
        f"Weighted F1: {weighted_f1:.4f}"
    )

    print(
        f"Mean inference: "
        f"{metrics['mean_inference_ms']:.2f} ms"
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=CLASSES,
            zero_division=0
        )
    )

    print(f"Resultados: {args.output}")


if __name__ == "__main__":
    main()
