
import csv
import hashlib
import json
import random
from pathlib import Path

import cv2


ROI_CONFIG_PATH = Path("config/config.json")
EXTRACTION_CONFIG_PATH = Path("config/extraction.json")


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_videos(directory, extensions):
    directory = Path(directory)

    extensions = {
        extension.lower()
        for extension in extensions
    }

    if not directory.exists():
        raise FileNotFoundError(directory)

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
    )


def sample_frame_indices(
    total_frames,
    fps,
    samples,
    skip_start,
    skip_end,
    seed
):
    start_frame = int(skip_start * fps)
    end_frame = total_frames - int(skip_end * fps)

    available_frames = end_frame - start_frame

    if available_frames <= 0:
        return []

    samples = min(samples, available_frames)

    if samples <= 0:
        return []

    rng = random.Random(seed)
    indices = []

    for i in range(samples):
        interval_start = (
            start_frame
            + i * available_frames // samples
        )

        interval_end = (
            start_frame
            + (i + 1) * available_frames // samples
        )

        frame_index = rng.randrange(
            interval_start,
            interval_end
        )

        indices.append(frame_index)

    return sorted(indices)


def scale_roi(
    roi,
    reference_width,
    reference_height,
    frame_width,
    frame_height
):
    x, y, w, h = roi

    scale_x = frame_width / reference_width
    scale_y = frame_height / reference_height

    x1 = round(x * scale_x)
    y1 = round(y * scale_y)

    x2 = round((x + w) * scale_x)
    y2 = round((y + h) * scale_y)

    return [
        x1,
        y1,
        x2 - x1,
        y2 - y1
    ]


def crop_bar(frame, roi, flip=False):
    x, y, w, h = roi

    frame_height, frame_width = frame.shape[:2]

    if (
        x < 0
        or y < 0
        or w <= 0
        or h <= 0
        or x + w > frame_width
        or y + h > frame_height
    ):
        raise ValueError(f"ROI inválida: {roi}")

    bar = frame[y:y+h, x:x+w].copy()

    if flip:
        bar = cv2.flip(bar, 1)

    return bar


def get_video_id(video_path, videos_dir):
    relative_path = video_path.relative_to(
        videos_dir
    ).as_posix()

    digest = hashlib.sha256(
        relative_path.encode("utf-8")
    ).hexdigest()[:12]

    return f"{video_path.stem}_{digest}"


def process_video(
    video_path,
    roi_config,
    extraction_config
):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir {video_path}")
        cap.release()
        return []

    records = []

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        frame_width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        frame_height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if (
            fps <= 0
            or total_frames <= 0
            or frame_width <= 0
            or frame_height <= 0
        ):
            print(f"[ERRO] Metadados inválidos: {video_path}")
            return []

        reference_width = roi_config["reference_width"]
        reference_height = roi_config["reference_height"]

        reference_ratio = (
            reference_width / reference_height
        )

        video_ratio = frame_width / frame_height

        if abs(video_ratio / reference_ratio - 1) > 0.01:
            print(
                "[IGNORADO] Proporção de tela diferente:",
                video_path
            )
            return []

        videos_dir = Path(
            extraction_config["videos_dir"]
        )

        video_id = get_video_id(
            video_path,
            videos_dir
        )

        # Seed determinística e específica do vídeo
        video_seed = (
            extraction_config["seed"]
            + int(
                hashlib.sha256(
                    video_id.encode("utf-8")
                ).hexdigest()[:8],
                16
            )
        )

        indices = sample_frame_indices(
            total_frames=total_frames,
            fps=fps,
            samples=extraction_config[
                "samples_per_video"
            ],
            skip_start=extraction_config[
                "skip_start_seconds"
            ],
            skip_end=extraction_config[
                "skip_end_seconds"
            ],
            seed=video_seed
        )

        roi_p1 = scale_roi(
            roi_config["roi_p1"],
            reference_width,
            reference_height,
            frame_width,
            frame_height
        )

        roi_p2 = scale_roi(
            roi_config["roi_p2"],
            reference_width,
            reference_height,
            frame_width,
            frame_height
        )

        output_dir = Path(
            extraction_config["output_dir"]
        )

        video_output_dir = output_dir / video_id

        video_output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f"\nProcessando: {video_path.name}")
        print(f"FPS: {fps:.2f}")
        print(f"Resolução: {frame_width}x{frame_height}")
        print(f"Total de frames: {total_frames}")
        print(f"Frames sorteados: {len(indices)}")

        for frame_index in indices:
            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            success, frame = cap.read()

            if not success:
                print(
                    f"[AVISO] Falha no frame {frame_index}"
                )
                continue

            timestamp = frame_index / fps

            players = [
                (
                    1,
                    roi_p1,
                    extraction_config["flip_p1"]
                ),
                (
                    2,
                    roi_p2,
                    extraction_config["flip_p2"]
                )
            ]

            full_frame_path = ""

            if extraction_config["save_full_frames"]:
                full_frame_dir = (
                    output_dir.parent
                    / "full_frames"
                    / video_id
                )

                full_frame_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                path = (
                    full_frame_dir
                    / f"frame_{frame_index:08d}.png"
                )

                if cv2.imwrite(str(path), frame):
                    full_frame_path = path.as_posix()

            for player, roi, flip in players:
                bar = crop_bar(
                    frame,
                    roi,
                    flip=flip
                )

                sample_id = (
                    f"{video_id}"
                    f"_f{frame_index:08d}"
                    f"_p{player}"
                )

                image_path = (
                    video_output_dir
                    / f"{sample_id}.png"
                )

                saved = cv2.imwrite(
                    str(image_path),
                    bar
                )

                if not saved:
                    print(
                        f"[ERRO] Falha ao salvar {image_path}"
                    )
                    continue

                records.append({
                    "sample_id": sample_id,
                    "video_id": video_id,
                    "video_path": video_path.as_posix(),
                    "frame_index": frame_index,
                    "timestamp": round(timestamp, 4),
                    "player": player,
                    "image_path": image_path.as_posix(),
                    "full_frame_path": full_frame_path,
                    "width": bar.shape[1],
                    "height": bar.shape[0],
                    "flipped": int(flip)
                })

        print(f"Amostras geradas: {len(records)}")

    finally:
        cap.release()

    return records


def save_metadata(records, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "sample_id",
        "video_id",
        "video_path",
        "frame_index",
        "timestamp",
        "player",
        "image_path",
        "full_frame_path",
        "width",
        "height",
        "flipped"
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)


def main():
    roi_config = load_json(ROI_CONFIG_PATH)

    extraction_config = load_json(
        EXTRACTION_CONFIG_PATH
    )

    videos = find_videos(
        extraction_config["videos_dir"],
        extraction_config["extensions"]
    )

    if not videos:
        raise RuntimeError(
            "Nenhum vídeo encontrado."
        )

    print(f"Vídeos encontrados: {len(videos)}")

    all_records = []

    for video_path in videos:
        records = process_video(
            video_path,
            roi_config,
            extraction_config
        )

        all_records.extend(records)

    save_metadata(
        all_records,
        extraction_config["metadata_path"]
    )

    print("\n" + "=" * 50)
    print("EXTRAÇÃO CONCLUÍDA")
    print("=" * 50)

    print(f"Vídeos encontrados: {len(videos)}")
    print(f"Total de amostras: {len(all_records)}")

    print(
        "Metadados:",
        extraction_config["metadata_path"]
    )


if __name__ == "__main__":
    main()
