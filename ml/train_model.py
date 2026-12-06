"""Training script for CivicLens MobileNetV2 civic issue classifier.

Expected dataset structure:
    ml/dataset/
        Pothole/
        Garbage/
        Water leakage/
        Broken streetlight/
        Other/

Usage:
    python ml/train_model.py --epochs 10 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_DATASET_DIR = BASE_DIR / "ml" / "dataset"
DEFAULT_OUTPUT_DIR = BASE_DIR / "ml" / "saved_models"
MODEL_FILENAME = "civiclens_mobilenetv2.pt"
CLASS_INDEX_FILENAME = "class_indices.json"
METRICS_FILENAME = "training_summary.json"


def build_transforms(image_size: int = 224):
    """Create consistent preprocessing and augmentation transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, val_tf


def train(
    dataset_dir: Path,
    output_dir: Path,
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    val_split: float = 0.2,
    use_pretrained: bool = True,
) -> dict:
    """Fine-tune MobileNetV2 on the labelled civic issue dataset."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    train_tf, val_tf = build_transforms()
    full_dataset = datasets.ImageFolder(root=str(dataset_dir), transform=train_tf)
    if len(full_dataset) < 10:
        raise ValueError(
            f"Found only {len(full_dataset)} images in {dataset_dir}. "
            "Provide at least 10 labelled images across >= 2 classes to train."
        )

    num_classes = len(full_dataset.classes)
    val_size = max(1, int(len(full_dataset) * val_split))
    train_size = len(full_dataset) - val_size
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(
        full_dataset, [train_size, val_size], generator=generator
    )

    # Ensure validation subset uses deterministic evaluation transforms
    val_dataset_clean = datasets.ImageFolder(root=str(dataset_dir), transform=val_tf)
    val_subset.dataset = val_dataset_clean

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.MobileNet_V2_Weights.DEFAULT if use_pretrained else None
    model = models.mobilenet_v2(weights=weights)

    # Freeze feature extractor initially for stable transfer learning on small datasets
    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=learning_rate)

    best_val_acc = 0.0
    history = []
    output_dir.mkdir(parents=True, exist_ok=True)
    model_out = output_dir / MODEL_FILENAME

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        train_loss = running_loss / max(1, total_train)
        train_acc = correct_train / max(1, total_train)

        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        val_acc = correct_val / max(1, total_val)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )
        print(
            f"Epoch {epoch}/{epochs} | loss={train_loss:.4f} "
            f"| train_acc={train_acc:.4f} | val_acc={val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_out)

    idx_to_class = {str(idx): name for name, idx in full_dataset.class_to_idx.items()}
    with (output_dir / CLASS_INDEX_FILENAME).open("w", encoding="utf-8") as fh:
        json.dump(idx_to_class, fh, indent=2)

    summary = {
        "architecture": "MobileNetV2",
        "pretrained_backbone": use_pretrained,
        "dataset_dir": str(dataset_dir),
        "total_images": len(full_dataset),
        "train_images": train_size,
        "val_images": val_size,
        "classes": full_dataset.classes,
        "best_val_accuracy": round(best_val_acc, 4),
        "epochs": history,
    }
    with (output_dir / METRICS_FILENAME).open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Saved trained model to {model_out}")
    print(f"Saved class index mapping to {output_dir / CLASS_INDEX_FILENAME}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CivicLens MobileNetV2 model")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    train(
        dataset_dir=args.dataset,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
