
import argparse
import csv
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------
# Configurações
# --------------------------------------------------

CLASSES = {
    ord("1"): "full",
    ord("2"): "medium",
    ord("3"): "low",
    ord("4"): "empty",
    ord("s"): "discard"
}

VALID_LABELS = set(CLASSES.values())

WINDOW_NAME = "GGST - Health Bar Annotator"

SEED = 42
PREVIEW_WIDTH = 1000


# --------------------------------------------------
# Carregamento dos dados
# --------------------------------------------------

def load_samples(path):
    with path.open("r", encoding="utf-8") as file:
        samples = list(csv.DictReader(file))

    ids = [sample["sample_id"] for sample in samples]

    if len(ids) != len(set(ids)):
        raise ValueError("Existem sample_ids duplicados.")

    return samples


def load_annotations(path):
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    annotations = {}

    for row in rows:
        label = row["label"]

        if label not in VALID_LABELS:
            raise ValueError(f"Rotulo invalido: {label}")

        annotations[row["sample_id"]] = row

    return annotations


# --------------------------------------------------
# Salvamento automático
# --------------------------------------------------

def save_annotations(annotations, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "video_id",
        "video_path",
        "frame_index",
        "timestamp",
        "player",
        "image_path",
        "flipped",
        "label",
        "annotated_at"
    ]

    # Arquivo temporário para evitar corromper o CSV
    # caso o programa seja interrompido durante a escrita.
    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(annotations.values())

    temporary_path.replace(path)


def annotate_sample(sample, label, annotations):
    annotation = {
        "sample_id": sample["sample_id"],
        "video_id": sample["video_id"],
        "video_path": sample["video_path"],
        "frame_index": sample["frame_index"],
        "timestamp": sample["timestamp"],
        "player": sample["player"],
        "image_path": sample["image_path"],
        "flipped": sample.get("flipped", "0"),
        "label": label,
        "annotated_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    annotations[sample["sample_id"]] = annotation


# --------------------------------------------------
# Estatísticas
# --------------------------------------------------

def get_statistics(samples, annotations):
    sample_ids = {
        sample["sample_id"]
        for sample in samples
    }

    active_annotations = [
        annotation
        for sample_id, annotation in annotations.items()
        if sample_id in sample_ids
    ]

    counts = Counter(
        annotation["label"]
        for annotation in active_annotations
    )

    total = len(samples)
    annotated = len(active_annotations)
    pending = total - annotated

    return {
        "total": total,
        "annotated": annotated,
        "pending": pending,
        "counts": counts,
        "progress": annotated / total if total else 0
    }


# --------------------------------------------------
# Navegação
# --------------------------------------------------

def find_next_pending(samples, annotations, start=0):
    total = len(samples)

    for offset in range(total):
        index = (start + offset) % total

        sample_id = samples[index]["sample_id"]

        if sample_id not in annotations:
            return index

    return None


# --------------------------------------------------
# Funções de interface
# --------------------------------------------------

def draw_text(
    image,
    text,
    position,
    scale=0.6,
    color=(230, 230, 230),
    thickness=1
):
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def create_preview(
    image,
    sample,
    index,
    statistics,
    current_label
):
    height, width = image.shape[:2]

    scale = PREVIEW_WIDTH / width

    resized_height = max(1, round(height * scale))

    resized = cv2.resize(
        image,
        (PREVIEW_WIDTH, resized_height),
        interpolation=cv2.INTER_NEAREST
    )

    margin = 20
    header_height = 160
    footer_height = 220

    canvas_width = PREVIEW_WIDTH + margin * 2

    canvas_height = (
        header_height
        + resized_height
        + footer_height
    )

    canvas = np.full(
        (canvas_height, canvas_width, 3),
        30,
        dtype=np.uint8
    )

    # ----------------------------------------------
    # Cabeçalho
    # ----------------------------------------------

    draw_text(
        canvas,
        "GGST - HEALTH BAR ANNOTATOR",
        (margin, 30),
        scale=0.8,
        thickness=2
    )

    draw_text(
        canvas,
        f"Amostra: {index + 1}/{statistics['total']}",
        (margin, 60)
    )

    draw_text(
        canvas,
        f"Video: {sample['video_id']}",
        (margin, 85)
    )

    draw_text(
        canvas,
        (
            f"Player: {sample['player']} | "
            f"Timestamp: {sample['timestamp']}s"
        ),
        (margin, 110)
    )

    draw_text(
        canvas,
        f"Rotulo atual: {current_label}",
        (margin, 135),
        color=(100, 220, 255)
    )

    # ----------------------------------------------
    # Imagem da barra
    # ----------------------------------------------

    image_y = header_height

    canvas[
        image_y:image_y + resized_height,
        margin:margin + PREVIEW_WIDTH
    ] = resized

    # ----------------------------------------------
    # Régua de percentual
    # Preenchimento ancorado à direita.
    # ----------------------------------------------

    ruler_y = image_y + resized_height + 10

    for percentage in [0, 25, 50, 75, 85, 100]:

        x = margin + round(
            (PREVIEW_WIDTH - 1)
            * (1 - percentage / 100)
        )

        color = (180, 180, 180)

        if percentage in (50, 85):
            color = (0, 200, 255)

        cv2.line(
            canvas,
            (x, ruler_y),
            (x, ruler_y + 12),
            color,
            2
        )

        text = f"{percentage}%"

        text_width = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            1
        )[0][0]

        text_x = max(
            margin,
            min(
                x - text_width // 2,
                canvas_width - margin - text_width
            )
        )

        draw_text(
            canvas,
            text,
            (text_x, ruler_y + 30),
            scale=0.45,
            color=color
        )

    # ----------------------------------------------
    # Contadores
    # ----------------------------------------------

    counts = statistics["counts"]

    stats_y = ruler_y + 60

    draw_text(
        canvas,
        (
            f"FULL: {counts['full']} | "
            f"MEDIUM: {counts['medium']} | "
            f"LOW: {counts['low']} | "
            f"EMPTY: {counts['empty']} | "
            f"DISCARD: {counts['discard']}"
        ),
        (margin, stats_y),
        scale=0.55
    )

    draw_text(
        canvas,
        (
            f"Anotadas: {statistics['annotated']} | "
            f"Pendentes: {statistics['pending']} | "
            f"Progresso: {statistics['progress']:.1%}"
        ),
        (margin, stats_y + 25)
    )

    # Barra de progresso
    progress_y = stats_y + 38

    cv2.rectangle(
        canvas,
        (margin, progress_y),
        (margin + PREVIEW_WIDTH, progress_y + 10),
        (70, 70, 70),
        -1
    )

    progress_width = round(
        PREVIEW_WIDTH * statistics["progress"]
    )

    if progress_width > 0:
        cv2.rectangle(
            canvas,
            (margin, progress_y),
            (margin + progress_width, progress_y + 10),
            (80, 190, 100),
            -1
        )

    # ----------------------------------------------
    # Controles
    # ----------------------------------------------

    draw_text(
        canvas,
        "1: FULL | 2: MEDIUM | 3: LOW | 4: EMPTY",
        (margin, stats_y + 80),
        color=(100, 230, 150)
    )

    draw_text(
        canvas,
        "S: descartar | Z: desfazer | N: pendente",
        (margin, stats_y + 105)
    )

    draw_text(
        canvas,
        "A: anterior | D: proxima | Q: sair",
        (margin, stats_y + 130)
    )

    return canvas


# --------------------------------------------------
# Programa principal
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=Path,
        default=Path("data/samples.csv")
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/annotations.csv")
    )

    parser.add_argument(
        "--review",
        action="store_true"
    )

    args = parser.parse_args()

    samples = load_samples(args.samples)

    if not samples:
        print("Nenhuma amostra encontrada.")
        return

    annotations = load_annotations(
        args.annotations
    )

    # Ordem reproduzível e misturada entre os replays.
    samples.sort(key=lambda s: s["sample_id"])

    rng = random.Random(SEED)
    rng.shuffle(samples)

    # Histórico de alterações da sessão atual.
    history = []

    if args.review:
        index = 0
    else:
        index = find_next_pending(
            samples,
            annotations
        )

    if index is None:
        print("Todas as amostras foram anotadas.")
        print("Use --review para revisar.")
        return

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    try:
        while True:

            sample = samples[index]
            sample_id = sample["sample_id"]

            image = cv2.imread(
                sample["image_path"]
            )

            if image is None:
                print(
                    "Imagem nao encontrada:",
                    sample["image_path"]
                )

                # Não anota automaticamente como discard.
                # O problema pode ser apenas um caminho inválido.
                image = np.zeros(
                    (50, 600, 3),
                    dtype=np.uint8
                )

                draw_text(
                    image,
                    "IMAGEM NAO ENCONTRADA",
                    (10, 30)
                )

                image_valid = False

            else:
                image_valid = True

            current_annotation = annotations.get(
                sample_id
            )

            current_label = (
                current_annotation["label"]
                if current_annotation
                else "PENDENTE"
            )

            statistics = get_statistics(
                samples,
                annotations
            )

            preview = create_preview(
                image,
                sample,
                index,
                statistics,
                current_label
            )

            cv2.imshow(
                WINDOW_NAME,
                preview
            )

            key = cv2.waitKey(0) & 0xFF

            # --------------------------------------
            # Classificar amostra
            # --------------------------------------

            if key in CLASSES:

                if not image_valid:
                    print(
                        "Corrija o caminho da imagem "
                        "antes de anotar."
                    )
                    continue

                label = CLASSES[key]

                previous = annotations.get(
                    sample_id
                )

                history.append({
                    "sample_id": sample_id,
                    "previous": previous,
                    "index": index
                })

                annotate_sample(
                    sample,
                    label,
                    annotations
                )

                save_annotations(
                    annotations,
                    args.annotations
                )

                print(
                    f"[SALVO] {sample_id}: {label}"
                )

                if args.review:
                    index = min(
                        index + 1,
                        len(samples) - 1
                    )

                else:
                    next_index = find_next_pending(
                        samples,
                        annotations,
                        start=index + 1
                    )

                    if next_index is None:
                        print(
                            "Todas as amostras anotadas!"
                        )
                        break

                    index = next_index

            # --------------------------------------
            # Desfazer
            # --------------------------------------

            elif key == ord("z"):

                if not history:
                    print(
                        "Nenhuma alteracao para desfazer."
                    )
                    continue

                action = history.pop()

                old_id = action["sample_id"]
                previous = action["previous"]

                if previous is None:
                    annotations.pop(old_id, None)

                else:
                    annotations[old_id] = previous

                index = action["index"]

                save_annotations(
                    annotations,
                    args.annotations
                )

                print(f"[DESFEITO] {old_id}")

            # --------------------------------------
            # Navegação
            # --------------------------------------

            elif key == ord("a"):
                index = max(index - 1, 0)

            elif key == ord("d"):
                index = min(
                    index + 1,
                    len(samples) - 1
                )

            elif key == ord("n"):

                next_index = find_next_pending(
                    samples,
                    annotations,
                    start=index + 1
                )

                if next_index is not None:
                    index = next_index

                else:
                    print(
                        "Nao existem amostras pendentes."
                    )

            # --------------------------------------
            # Encerrar
            # --------------------------------------

            elif key in (ord("q"), 27):
                break

    finally:
        save_annotations(
            annotations,
            args.annotations
        )

        cv2.destroyAllWindows()

    statistics = get_statistics(
        samples,
        annotations
    )

    print("\n" + "=" * 50)
    print("SESSAO FINALIZADA")
    print("=" * 50)

    print(f"Total: {statistics['total']}")
    print(f"Anotadas: {statistics['annotated']}")
    print(f"Pendentes: {statistics['pending']}")

    for label in [
        "full",
        "medium",
        "low",
        "empty",
        "discard"
    ]:
        print(
            f"{label}: "
            f"{statistics['counts'][label]}"
        )

    print(f"\nAnotacoes: {args.annotations}")


if __name__ == "__main__":
    main()
