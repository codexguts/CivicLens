"""Evaluation script for CivicLens MobileNetV2 classifier.

Computes overall accuracy, per-class precision/recall/F1, and confusion matrix
using scikit-learn on a labelled validation/test folder.

Usage:
    python ml/evaluate_model.py --dataset ml/dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_DATASET_DIR = BASE_DIR / "ml" / "dataset"
DEFAULT_MODEL_DIR = BASE_DIR / "ml" / "saved_models"


def evaluate(dataset_dir: Path, model_dir: Path) -> dict:
    """Evaluate saved MobileNetV2 model against a labelled image folder."""
    model_path = model_dir / "civiclens_mobilenetv2.pt"
    class_index_path = model_dir / "class_indices.json"

    if not model_path.exists() or not class_index_path.exists():
        raise FileNotFoundError(
            "Trained model or class_indices.json not found. Run ml/train_model.py first."
        )
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Evaluation dataset directory not found: {dataset_dir}")

    with class_index_path.open("r", encoding="utf-8") as fh:
        idx_to_class = {int(k): v for k, v in json.load(fh).items()}

    class_names = [idx_to_class[i] for i in sorted(idx_to_class.keys())]

    tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.ImageFolder(root=str(dataset_dir), transform=tf)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    y_true = []
    y_pred = []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.numpy().tolist())

    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )

    print(f"Overall Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", report_text)
    print("Confusion Matrix (rows=true, cols=pred):")
    print("Classes:", class_names)
    print(np.array2string(cm))

    results = {
        "accuracy": round(acc, 4),
        "classes": class_names,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }
    eval_out = model_dir / "evaluation_report.json"
    with eval_out.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved evaluation report to {eval_out}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CivicLens MobileNetV2 model")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    evaluate(args.dataset, args.model_dir)


if __name__ == "__main__":
    main()
