
import argparse
import json
from pathlib import Path

import torch

from torchvision import transforms
from ultralytics import YOLO
from ultralytics.models.yolo.classify import (
    ClassificationTrainer
)


CLASSES = {
    "full",
    "medium",
    "low",
    "empty"
}


# --------------------------------------------------
# Transformacoes personalizadas
# --------------------------------------------------

def build_transforms(image_size):

    return transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=(
                transforms.InterpolationMode.BILINEAR
            ),
            antialias=True
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0)
        )
    ])


# --------------------------------------------------
# Trainer personalizado
# --------------------------------------------------

class HealthBarTrainer(ClassificationTrainer):

    def build_dataset(
        self,
        img_path,
        mode="train",
        batch=None
    ):

        dataset = super().build_dataset(
            img_path,
            mode,
            batch
        )

        # Substitui as transformacoes padrao.
        # Nao utiliza recortes aleatorios,
        # espelhamento ou alteracoes de cor.
        dataset.torch_transforms = build_transforms(
            self.args.imgsz
        )

        print(
            f"\nTransformacoes personalizadas: {mode}"
        )

        print(dataset.torch_transforms)

        return dataset


# --------------------------------------------------
# Validacao do dataset
# --------------------------------------------------

def validate_dataset(dataset_path):

    if not dataset_path.is_dir():
        raise FileNotFoundError(dataset_path)

    for split in ["train", "val", "test"]:

        split_path = dataset_path / split

        if not split_path.is_dir():
            raise FileNotFoundError(split_path)

        print(f"\nConjunto: {split}")

        for label in sorted(CLASSES):

            class_path = split_path / label

            if not class_path.is_dir():
                raise FileNotFoundError(class_path)

            images = [
                path
                for path in class_path.iterdir()
                if path.suffix.lower() in {
                    ".png", ".jpg", ".jpeg"
                }
            ]

            print(
                f"  {label:10}: {len(images)}"
            )

            if not images:

                if split == "train":
                    raise RuntimeError(
                        f"Classe {label} vazia no treino."
                    )

                print(
                    f"  [AVISO] Classe vazia: {label}"
                )


# --------------------------------------------------
# Selecionar dispositivo
# --------------------------------------------------

def resolve_device(device):

    if device != "auto":
        return device

    if torch.cuda.is_available():
        return "0"

    return "cpu"


# --------------------------------------------------
# Programa principal
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/classifier_pilot")
    )

    parser.add_argument(
        "--model",
        default="yolo11n-cls.pt"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=16
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=224
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--device",
        default="auto"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--name",
        default="pilot_letterbox"
    )

    args = parser.parse_args()

    device = resolve_device(args.device)

    dataset_path = args.data.resolve()

    print("=" * 60)
    print("GGST - HEALTH BAR CLASSIFIER")
    print("=" * 60)

    print(f"Dataset: {dataset_path}")
    print(f"Modelo: {args.model}")
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch: {args.batch}")
    print(f"Image size: {args.imgsz}")
    print(f"Learning rate: {args.lr}")

    if device != "cpu":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA nao esta disponivel."
            )

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    validate_dataset(dataset_path)

    # Carregar pesos pre-treinados
    model = YOLO(args.model)

    # Iniciar treinamento
    results = model.train(

        trainer=HealthBarTrainer,

        data=str(dataset_path),

        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,

        device=device,
        workers=args.workers,

        optimizer="AdamW",
        lr0=args.lr,
        lrf=0.01,

        patience=args.patience,

        pretrained=True,

        seed=args.seed,
        deterministic=True,

        amp=(device != "cpu"),

        # Augmentations desativadas
        fliplr=0.0,
        flipud=0.0,

        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,

        auto_augment=None,
        erasing=0.0,

        # Configuracoes de saida
        project="runs/health_bar",
        name=args.name,

        exist_ok=False,

        save=True,
        plots=True,
        verbose=True
    )

    save_dir = Path(model.trainer.save_dir)

    configuration = {
        "dataset": str(dataset_path),
        "model": args.model,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "learning_rate": args.lr,
        "seed": args.seed,
        "device": device,
        "custom_transforms": True
    }

    with (
        save_dir / "experiment_config.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUIDO")
    print("=" * 60)

    print(f"Resultados: {save_dir}")

    print(
        "Melhor checkpoint:",
        save_dir / "weights" / "best.pt"
    )

    print(
        "Ultimo checkpoint:",
        save_dir / "weights" / "last.pt"
    )

    print("Classes:", model.names)


if __name__ == "__main__":
    main()
