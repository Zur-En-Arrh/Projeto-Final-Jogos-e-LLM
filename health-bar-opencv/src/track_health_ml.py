from temporal_filter import TemporalFilter
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO

# Reutilizar exatamente o preprocessamento
# implementado na construcao do dataset.
from build_dataset import preprocess_image


CLASSES = ["empty", "full", "low", "medium"]

COLORS = {
    "full": (60, 210, 60),
    "medium": (0, 220, 255),
    "low": (0, 140, 255),
    "empty": (0, 0, 255),
    "unknown": (150, 150, 150)
}


# --------------------------------------------------
# Filtro temporal
# --------------------------------------------------

class TemporalFilter:

    def __init__(self, config):

        self.min_confidence = config.get(
            "min_confidence", 0.60
        )

        self.confirmation_frames = config.get(
            "confirmation_frames", 3
        )

        self.empty_confirmation_frames = config.get(
            "empty_confirmation_frames", 5
        )

        self.max_uncertain_frames = config.get(
            "max_uncertain_frames", 10
        )

        self.state = "unknown"
        self.candidate = None
        self.count = 0
        self.uncertain_count = 0

    def reset(self):

        self.state = "unknown"
        self.candidate = None
        self.count = 0
        self.uncertain_count = 0

    def update(self, label, confidence):

        if confidence < self.min_confidence:

            self.uncertain_count += 1
            self.candidate = None
            self.count = 0

            if (
                self.uncertain_count
                >= self.max_uncertain_frames
            ):
                self.state = "unknown"

            return self.state

        self.uncertain_count = 0

        if label == self.state:

            self.candidate = None
            self.count = 0

            return self.state

        if label != self.candidate:

            self.candidate = label
            self.count = 1

        else:

            self.count += 1

        required = (
            self.empty_confirmation_frames
            if label == "empty"
            else self.confirmation_frames
        )

        if self.count >= required:

            self.state = label
            self.candidate = None
            self.count = 0

        return self.state


# --------------------------------------------------
# Recorte das barras
# --------------------------------------------------

def crop_roi(frame, roi):

    height, width = frame.shape[:2]

    x1 = max(0, round(roi["x"] * width))
    y1 = max(0, round(roi["y"] * height))

    x2 = min(
        width,
        round((roi["x"] + roi["w"]) * width)
    )

    y2 = min(
        height,
        round((roi["y"] + roi["h"]) * height)
    )

    if x2 <= x1 or y2 <= y1:
        raise RuntimeError("ROI invalida.")

    crop = frame[y1:y2, x1:x2].copy()

    if roi.get("flip", False):

        crop = cv2.flip(crop, 1)

    return crop, (x1, y1, x2, y2)


# --------------------------------------------------
# Preprocessamento
# --------------------------------------------------

def prepare_image(crop, config):

    return preprocess_image(
        crop,
        size=config["size"],
        mode=config["mode"],
        stretch_height=config.get(
            "stretch_height", 48
        )
    )


# --------------------------------------------------
# Interpretar predicao
# --------------------------------------------------

def parse_result(result):

    probs = (
        result.probs.data
        .detach()
        .cpu()
        .numpy()
    )

    class_id = int(result.probs.top1)

    label = result.names[class_id]

    confidence = float(probs[class_id])

    probabilities = {
        result.names[i]: float(prob)
        for i, prob in enumerate(probs)
    }

    return {
        "label": label,
        "confidence": confidence,
        "probabilities": probabilities
    }


# --------------------------------------------------
# Visualizacao
# --------------------------------------------------

def draw_player(
    frame,
    player,
    box,
    prediction,
    stable_state
):

    x1, y1, x2, y2 = box

    color = COLORS.get(
        stable_state,
        COLORS["unknown"]
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    text = (
        f"{player.upper()}: "
        f"{stable_state.upper()} | "
        f"raw={prediction['label']} "
        f"{prediction['confidence']:.0%}"
    )

    text_y = min(
        frame.shape[0] - 10,
        y2 + 25
    )

    cv2.putText(
        frame,
        text,
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        4
    )

    cv2.putText(
        frame,
        text,
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2
    )


# --------------------------------------------------
# Fonte de video
# --------------------------------------------------

def video_frames(path):

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        raise RuntimeError(
            f"Nao foi possivel abrir: {path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    index = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            yield (
                index,
                index / fps,
                frame,
                fps
            )

            index += 1

    finally:

        cap.release()


# --------------------------------------------------
# Captura de tela
# --------------------------------------------------

def screen_frames(args):

    import mss

    with mss.mss() as sct:

        if args.region:

            left, top, width, height = (
                args.region
            )

            monitor = {
                "left": left,
                "top": top,
                "width": width,
                "height": height
            }

        else:

            monitor = sct.monitors[
                args.monitor
            ]

        start = time.perf_counter()
        index = 0

        while True:

            image = np.asarray(
                sct.grab(monitor)
            )

            frame = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2BGR
            )

            timestamp = (
                time.perf_counter() - start
            )

            yield (
                index,
                timestamp,
                frame,
                float(args.target_fps)
            )

            index += 1


# --------------------------------------------------
# Colunas do CSV
# --------------------------------------------------

def csv_columns():

    columns = [
        "frame",
        "timestamp_s",
        "inference_ms",
        "processing_ms"
    ]

    for player in ["p1", "p2"]:

        columns.extend([
            f"{player}_raw",
            f"{player}_state",
            f"{player}_confidence"
        ])

        for label in CLASSES:

            columns.append(
                f"{player}_prob_{label}"
            )

    return columns


# --------------------------------------------------
# Programa principal
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True
    )

    parser.add_argument(
        "--config",
        default="config/tracking.json"
    )

    parser.add_argument(
        "--mode",
        choices=["video", "realtime", "screen"],
        default="video"
    )

    parser.add_argument("--video")

    parser.add_argument(
        "--device",
        default="0"
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=1
    )

    parser.add_argument(
        "--target-fps",
        type=float,
        default=60
    )

    parser.add_argument(
        "--monitor",
        type=int,
        default=1
    )

    parser.add_argument(
        "--region",
        type=int,
        nargs=4,
        metavar=("LEFT", "TOP", "WIDTH", "HEIGHT")
    )

    parser.add_argument(
        "--output",
        default="output/tracking"
    )

    parser.add_argument(
        "--save-video",
        action="store_true"
    )

    parser.add_argument(
        "--no-display",
        action="store_true"
    )

    parser.add_argument(
        "--no-smoothing",
        action="store_true"
    )

    args = parser.parse_args()

    if args.stride < 1:
        parser.error("stride deve ser >= 1")

    if args.target_fps <= 0:
        parser.error("target-fps deve ser positivo")

    if args.mode != "screen" and not args.video:
        parser.error("--video obrigatorio")

    if args.mode == "screen" and args.save_video:
        parser.error(
            "Gravacao de video disponivel "
            "apenas para fontes gravadas."
        )

    config = json.loads(
        Path(args.config).read_text(
            encoding="utf-8"
        )
    )

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    preprocessing = config["preprocessing"]

    size = preprocessing["size"]

    filters = {
        player: TemporalFilter(
            config["temporal"]
        )
        for player in ["p1", "p2"]
    }

    model = YOLO(args.model)

    if set(model.names.values()) != set(CLASSES):
        raise RuntimeError(
            "Classes do modelo incompatíveis."
        )

    print("Modelo:", args.model)
    print("Classes:", model.names)
    print("Modo:", args.mode)
    print("Device:", args.device)

    # Warm-up com batch de duas imagens.
    dummy = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    for _ in range(3):

        model.predict(
            [dummy, dummy],
            imgsz=size,
            device=args.device,
            verbose=False
        )

    if args.mode == "screen":

        source = screen_frames(args)

    else:

        source = video_frames(args.video)

    writer = None

    inference_times = []
    processing_times = []

    processed = 0
    last_timestamp = 0.0

    wall_start = time.perf_counter()

    csv_path = output / "health_states.csv"

    try:

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            csv_writer = csv.DictWriter(
                file,
                fieldnames=csv_columns()
            )

            csv_writer.writeheader()

            for (
                frame_index,
                timestamp,
                frame,
                source_fps
            ) in source:

                if frame_index % args.stride != 0:
                    continue

                frame_start = time.perf_counter()

                inputs = []
                boxes = {}

                # Recortar e preparar P1 e P2.
                for player in ["p1", "p2"]:

                    crop, box = crop_roi(
                        frame,
                        config["roi"][player]
                    )

                    image = prepare_image(
                        crop,
                        preprocessing
                    )

                    inputs.append(image)
                    boxes[player] = box

                # Inferencia em batch.
                use_cuda = (
                    args.device != "cpu"
                    and torch.cuda.is_available()
                )

                if use_cuda:
                    torch.cuda.synchronize()

                inference_start = (
                    time.perf_counter()
                )

                results = model.predict(
                    inputs,
                    imgsz=size,
                    device=args.device,
                    verbose=False
                )

                if use_cuda:
                    torch.cuda.synchronize()

                inference_ms = (
                    time.perf_counter()
                    - inference_start
                ) * 1000

                record = {
                    "frame": frame_index,
                    "timestamp_s": round(
                        timestamp, 6
                    ),
                    "inference_ms": round(
                        inference_ms, 4
                    )
                }

                # Interpretar e suavizar.
                for player, result in zip(
                    ["p1", "p2"],
                    results
                ):

                    prediction = parse_result(
                        result
                    )

                    raw = prediction["label"]

                    confidence = prediction[
                        "confidence"
                    ]

                    if args.no_smoothing:

                        state = raw

                    else:
                        
                        state = filters[player].update(
                            raw,
                            confidence,
                            timestamp
                        )

                    record[f"{player}_raw"] = raw

                    record[f"{player}_state"] = (
                        state
                    )

                    record[
                        f"{player}_confidence"
                    ] = confidence

                    for label in CLASSES:

                        record[
                            f"{player}_prob_{label}"
                        ] = prediction[
                            "probabilities"
                        ].get(label, 0.0)

                    if (
                        not args.no_display
                        or args.save_video
                    ):

                        draw_player(
                            frame,
                            player,
                            boxes[player],
                            prediction,
                            state
                        )

                processed += 1

                last_timestamp = timestamp

                inference_times.append(
                    inference_ms
                )

                # Exportar video anotado.
                if args.save_video:

                    if writer is None:

                        height, width = (
                            frame.shape[:2]
                        )

                        writer = cv2.VideoWriter(
                            str(
                                output
                                / "annotated.mp4"
                            ),
                            cv2.VideoWriter_fourcc(
                                *"mp4v"
                            ),
                            source_fps / args.stride,
                            (width, height)
                        )

                        if not writer.isOpened():
                            raise RuntimeError(
                                "Falha ao criar video."
                            )

                    writer.write(frame)

                # Mostrar preview.
                key = -1

                if not args.no_display:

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

                    cv2.imshow(
                        "GGST Health Tracking",
                        preview
                    )

                    key = cv2.waitKey(1) & 0xFF

                processing_ms = (
                    time.perf_counter()
                    - frame_start
                ) * 1000

                processing_times.append(
                    processing_ms
                )

                record["processing_ms"] = round(
                    processing_ms, 4
                )

                csv_writer.writerow(record)

                if processed % 60 == 0:

                    file.flush()

                    mean_ms = np.mean(
                        processing_times[-60:]
                    )

                    elapsed = (
                        time.perf_counter()
                        - wall_start
                    )

                    print(
                        f"Frame={frame_index} | "
                        f"P1={record['p1_state']} | "
                        f"P2={record['p2_state']} | "
                        f"Processamento={mean_ms:.2f}ms | "
                        f"FPS={processed/elapsed:.1f}"
                    )

                # Q encerra.
                if key == ord("q"):
                    break

                # R reinicia filtros temporais.
                if key == ord("r"):

                    for temporal_filter in (
                        filters.values()
                    ):
                        temporal_filter.reset()

                # Respeitar ritmo do video.
                if args.mode == "realtime":

                    deadline = (
                        wall_start
                        + timestamp
                        + args.stride / source_fps
                    )

                    delay = (
                        deadline
                        - time.perf_counter()
                    )

                    if delay > 0:
                        time.sleep(delay)

                # Limitar captura de tela.
                elif args.mode == "screen":

                    elapsed = (
                        time.perf_counter()
                        - frame_start
                    )

                    delay = (
                        1 / args.target_fps
                        - elapsed
                    )

                    if delay > 0:
                        time.sleep(delay)

    except KeyboardInterrupt:

        print("\nCaptura interrompida.")

    finally:

        source.close()

        if writer is not None:
            writer.release()

        cv2.destroyAllWindows()

    wall_seconds = (
        time.perf_counter() - wall_start
    )

    report = {
        "model": args.model,
        "mode": args.mode,
        "stride": args.stride,
        "processed_frames": processed,
        "last_timestamp_s": last_timestamp,
        "wall_seconds": wall_seconds,
        "effective_fps": (
            processed / wall_seconds
            if wall_seconds > 0
            else 0
        ),
        "mean_batch_inference_ms": (
            float(np.mean(inference_times))
            if inference_times
            else None
        ),
        "mean_processing_ms": (
            float(np.mean(processing_times))
            if processing_times
            else None
        ),
        "p95_processing_ms": (
            float(
                np.percentile(
                    processing_times, 95
                )
            )
            if processing_times
            else None
        ),
        "smoothing": not args.no_smoothing,
        "config": config
    }

    report_path = (
        output / "tracking_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nCAPTURA CONCLUIDA")

    print(
        json.dumps(report, indent=4)
    )

    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
