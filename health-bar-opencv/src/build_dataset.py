
import argparse
import json
import random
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

SPLITS = ["train", "val", "test"]

RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}


# --------------------------------------------------
# Carregar e validar as anotacoes
# --------------------------------------------------

def load_data(samples_path, annotations_path):

    samples = pd.read_csv(
        samples_path,
        dtype={"sample_id": str, "video_id": str}
    )

    annotations = pd.read_csv(
        annotations_path,
        dtype={"sample_id": str}
    )

    if samples["sample_id"].duplicated().any():
        raise ValueError("Samples possui IDs duplicados.")

    if annotations["sample_id"].duplicated().any():
        raise ValueError("Annotations possui IDs duplicados.")

    allowed_labels = set(CLASSES + ["discard"])

    invalid = annotations[
        ~annotations["label"].isin(allowed_labels)
    ]

    if not invalid.empty:
        raise ValueError(
            "Foram encontrados rotulos invalidos."
        )

    # Utilizar o manifesto original como fonte
    # dos caminhos e metadados.
    df = samples.merge(
        annotations[["sample_id", "label"]],
        on="sample_id",
        how="inner",
        validate="one_to_one"
    )

    total_annotated = len(df)

    df = df[df["label"].isin(CLASSES)].copy()

    print(f"Amostras originais: {len(samples)}")
    print(f"Amostras anotadas: {total_annotated}")
    print(f"Amostras validas: {len(df)}")
    print(
        f"Descartadas: {total_annotated - len(df)}"
    )

    if df.empty:
        raise RuntimeError("Nenhuma amostra valida.")

    # Validar a existencia das imagens
    missing = df[
        ~df["image_path"].map(
            lambda p: Path(p).is_file()
        )
    ]

    if not missing.empty:
        print(missing["image_path"].head(10))

        raise FileNotFoundError(
            f"{len(missing)} imagens nao encontradas."
        )

    return df.reset_index(drop=True)


# --------------------------------------------------
# Avaliar a qualidade de uma divisao
# --------------------------------------------------

def split_score(parts, group_counts):

    total_counts = group_counts.sum(axis=0)
    total_images = total_counts.sum()

    score = 0.0

    for split in SPLITS:

        counts = group_counts.loc[
            parts[split]
        ].sum(axis=0)

        actual_ratio = counts.sum() / total_images

        target_ratio = RATIOS[split]

        # Penalizar desvios no tamanho do conjunto
        score += abs(
            actual_ratio - target_ratio
        )

        # Penalizar desvios na distribuicao das classes
        for label in CLASSES:

            total_label = total_counts[label]

            if total_label == 0:
                continue

            label_ratio = (
                counts[label] / total_label
            )

            score += 0.25 * abs(
                label_ratio - target_ratio
            )

            # Priorizar a presenca de todas as classes
            if counts[label] == 0:

                if split == "train":
                    score += 1000

                else:
                    score += 5

    return score


# --------------------------------------------------
# Dividir por replay
# --------------------------------------------------

def split_by_video(df, seed=42, attempts=3000):

    group_counts = pd.crosstab(
        df["video_id"],
        df["label"]
    ).reindex(
        columns=CLASSES,
        fill_value=0
    )

    video_ids = sorted(
        group_counts.index.tolist()
    )

    n_videos = len(video_ids)

    if n_videos < 3:
        raise RuntimeError(
            "Sao necessarios pelo menos 3 replays "
            "para separar train, val e test."
        )

    rng = random.Random(seed)

    best_score = float("inf")
    best_parts = None

    # Numero aproximado de replays por conjunto
    target_val = max(
        1, round(n_videos * RATIOS["val"])
    )

    target_test = max(
        1, round(n_videos * RATIOS["test"])
    )

    for _ in range(attempts):

        shuffled = video_ids.copy()
        rng.shuffle(shuffled)

        # Permitir pequenas variacoes na quantidade
        # de replays de cada conjunto.
        n_val = max(
            1,
            target_val + rng.choice([-1, 0, 1])
        )

        n_test = max(
            1,
            target_test + rng.choice([-1, 0, 1])
        )

        if n_val + n_test >= n_videos:
            continue

        parts = {
            "val": shuffled[:n_val],

            "test": shuffled[
                n_val:n_val + n_test
            ],

            "train": shuffled[
                n_val + n_test:
            ]
        }

        score = split_score(
            parts,
            group_counts
        )

        if score < best_score:
            best_score = score
            best_parts = parts

    if best_parts is None:
        raise RuntimeError(
            "Nao foi possivel dividir os replays."
        )

    # Garantir que nao existe vazamento por replay
    train_ids = set(best_parts["train"])
    val_ids = set(best_parts["val"])
    test_ids = set(best_parts["test"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    video_to_split = {
        video_id: split
        for split, ids in best_parts.items()
        for video_id in ids
    }

    df = df.copy()

    df["split"] = df["video_id"].map(
        video_to_split
    )

    return df, best_parts


# --------------------------------------------------
# Pre-processamento das imagens
# --------------------------------------------------

def preprocess_image(
    image,
    size=224,
    mode="letterbox",
    stretch_height=48
):

    height, width = image.shape[:2]

    if height <= 0 or width <= 0:
        raise ValueError("Imagem invalida.")

    if mode == "letterbox":

        scale = min(
            size / width,
            size / height
        )

        new_width = max(
            1, round(width * scale)
        )

        new_height = max(
            1, round(height * scale)
        )

    elif mode == "stretch":

        new_width = size
        new_height = min(
            size, stretch_height
        )

    else:
        raise ValueError(
            f"Modo invalido: {mode}"
        )

    interpolation = (
        cv2.INTER_AREA
        if new_width <= width
        and new_height <= height
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation
    )

    # Padding cinza neutro
    canvas = np.full(
        (size, size, 3),
        114,
        dtype=np.uint8
    )

    offset_x = (size - new_width) // 2
    offset_y = (size - new_height) // 2

    canvas[
        offset_y:offset_y + new_height,
        offset_x:offset_x + new_width
    ] = resized

    return canvas


# --------------------------------------------------
# Verificar distribuicao
# --------------------------------------------------

def validate_splits(df):

    counts = pd.crosstab(
        df["split"],
        df["label"]
    ).reindex(
        index=SPLITS,
        columns=CLASSES,
        fill_value=0
    )

    print("\nDISTRIBUICAO DAS CLASSES")
    print(counts)

    missing_train = [
        label
        for label in CLASSES
        if counts.loc["train", label] == 0
    ]

    if missing_train:
        raise RuntimeError(
            "Classes ausentes no treinamento: "
            + ", ".join(missing_train)
        )

    for split in ["val", "test"]:

        for label in CLASSES:

            if counts.loc[split, label] == 0:
                print(
                    f"[AVISO] {label} ausente em {split}"
                )

    return counts


# --------------------------------------------------
# Construir a estrutura YOLO
# --------------------------------------------------

def build_dataset(
    df,
    output_dir,
    size,
    mode,
    stretch_height
):

    output_dir = Path(output_dir)

    # Evitar misturar uma execucao anterior
    # com o dataset atual.
    if output_dir.exists() and any(
        output_dir.iterdir()
    ):
        raise FileExistsError(
            f"{output_dir} nao esta vazio. "
            "Utilize outra pasta de saida."
        )

    for split in SPLITS:

        for label in CLASSES:

            directory = (
                output_dir / split / label
            )

            directory.mkdir(
                parents=True,
                exist_ok=True
            )

    records = []

    total = len(df)

    for index, (_, row) in enumerate(
        df.iterrows(), start=1
    ):

        image = cv2.imread(
            str(row["image_path"])
        )

        if image is None:
            raise RuntimeError(
                f"Imagem invalida: {row['image_path']}"
            )

        processed = preprocess_image(
            image,
            size=size,
            mode=mode,
            stretch_height=stretch_height
        )

        destination = (
            output_dir
            / row["split"]
            / row["label"]
            / f"{row['sample_id']}.png"
        )

        success = cv2.imwrite(
            str(destination),
            processed
        )

        if not success:
            raise RuntimeError(
                f"Falha ao salvar {destination}"
            )

        record = row.to_dict()

        record["dataset_path"] = (
            destination.as_posix()
        )

        record["preprocess_mode"] = mode
        record["image_size"] = size

        records.append(record)

        if index % 100 == 0 or index == total:
            print(
                f"Processadas: {index}/{total}"
            )

    manifest = pd.DataFrame(records)

    manifest.to_csv(
        output_dir / "manifest.csv",
        index=False
    )

    return manifest


# --------------------------------------------------
# Relatorio do dataset
# --------------------------------------------------

def save_report(
    df,
    parts,
    counts,
    output_dir,
    args
):

    report = {
        "total_images": len(df),
        "seed": args.seed,
        "image_size": args.size,
        "preprocess_mode": args.mode,
        "stretch_height": args.stretch_height,
        "classes": CLASSES,
        "splits": {}
    }

    for split in SPLITS:

        subset = df[df["split"] == split]

        report["splits"][split] = {
            "images": len(subset),

            "ratio": round(
                len(subset) / len(df),
                4
            ),

            "videos": parts[split],

            "class_counts": {
                label: int(
                    counts.loc[split, label]
                )
                for label in CLASSES
            }
        }

    report_path = (
        output_dir / "dataset_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )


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
        "--output",
        type=Path,
        default=Path("data/classifier_pilot")
    )

    parser.add_argument(
        "--size",
        type=int,
        default=224
    )

    parser.add_argument(
        "--mode",
        choices=["letterbox", "stretch"],
        default="letterbox"
    )

    parser.add_argument(
        "--stretch-height",
        type=int,
        default=48
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--attempts",
        type=int,
        default=3000
    )

    args = parser.parse_args()

    if min(
        args.size,
        args.stretch_height,
        args.attempts
    ) <= 0:
        parser.error(
            "size, stretch-height e attempts "
            "devem ser positivos."
        )

    print("=" * 50)
    print("GGST HEALTH BAR - BUILD DATASET")
    print("=" * 50)

    df = load_data(
        args.samples,
        args.annotations
    )

    print("\nClasses originais:")
    print(df["label"].value_counts())

    print(
        f"\nReplays distintos: "
        f"{df['video_id'].nunique()}"
    )

    df, parts = split_by_video(
        df,
        seed=args.seed,
        attempts=args.attempts
    )

    counts = validate_splits(df)

    print("\nConstruindo dataset...")

    manifest = build_dataset(
        df,
        output_dir=args.output,
        size=args.size,
        mode=args.mode,
        stretch_height=args.stretch_height
    )

    save_report(
        manifest,
        parts,
        counts,
        args.output,
        args
    )

    print("\n" + "=" * 50)
    print("DATASET CONCLUIDO")
    print("=" * 50)

    for split in SPLITS:

        subset = manifest[
            manifest["split"] == split
        ]

        print(
            f"{split}: {len(subset)} imagens | "
            f"{len(parts[split])} replays"
        )

    print(f"\nTotal: {len(manifest)}")
    print(f"Saida: {args.output}")


if __name__ == "__main__":
    main()
