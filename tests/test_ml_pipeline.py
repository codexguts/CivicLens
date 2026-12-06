"""Smoke tests for ml/train_model.py and ml/evaluate_model.py pipelines."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from ml.evaluate_model import evaluate
from ml.train_model import train


def test_ml_train_and_evaluate_pipeline(tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    model_dir = tmp_path / "saved_models"

    classes = {
        "Pothole": (60, 60, 60),
        "Garbage": (34, 139, 34),
        "Water leakage": (30, 144, 255),
    }

    for cls_name, rgb in classes.items():
        cls_folder = dataset_dir / cls_name
        cls_folder.mkdir(parents=True, exist_ok=True)
        for idx in range(4):
            img = Image.new("RGB", (128, 128), color=rgb)
            img.save(cls_folder / f"img_{idx}.png")

    summary = train(
        dataset_dir=dataset_dir,
        output_dir=model_dir,
        epochs=1,
        batch_size=4,
        val_split=0.25,
        use_pretrained=False,
    )
    assert (model_dir / "civiclens_mobilenetv2.pt").exists()
    assert (model_dir / "class_indices.json").exists()
    assert summary["architecture"] == "MobileNetV2"

    eval_res = evaluate(dataset_dir=dataset_dir, model_dir=model_dir)
    assert "confusion_matrix" in eval_res
    assert len(eval_res["confusion_matrix"]) == 3
    assert (model_dir / "evaluation_report.json").exists()
