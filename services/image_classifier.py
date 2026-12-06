"""AI Image Classification Service for CivicLens.

Uses a fine-tuned MobileNetV2 model (PyTorch / torchvision) when trained model
artifacts exist on disk. When no trained model is available, it exposes an
explicit, transparent manual-selection fallback without fabricating predictions
or accuracy metrics.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Canonical short labels matching dataset directory names
DEFAULT_CLASS_LABELS = [
    "Broken streetlight",
    "Garbage",
    "Other",
    "Pothole",
    "Water leakage",
]

LABEL_TO_CATEGORY = {
    "Pothole": "Pothole / Road Damage",
    "Garbage": "Garbage / Waste Accumulation",
    "Water leakage": "Water Leakage",
    "Broken streetlight": "Broken Streetlight",
    "Other": "Other Infrastructure Problems",
}


@dataclass
class ClassificationResult:
    """Structured prediction payload returned to Flask routes and APIs."""

    status: str  # "predicted" | "uncertain" | "fallback_manual" | "error"
    is_model_available: bool
    predicted_label: Optional[str] = None
    predicted_category: Optional[str] = None
    confidence: Optional[float] = None
    confidence_pct: Optional[int] = None
    message: str = ""
    top_predictions: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "is_model_available": self.is_model_available,
            "predicted_label": self.predicted_label,
            "predicted_category": self.predicted_category,
            "confidence": self.confidence,
            "confidence_pct": self.confidence_pct,
            "message": self.message,
            "top_predictions": self.top_predictions,
        }


class CivicImageClassifier:
    """Encapsulates MobileNetV2 loading, preprocessing, and inference."""

    def __init__(
        self,
        model_path: str | Path,
        class_index_path: str | Path,
        confidence_threshold: float = 0.60,
        image_size: tuple[int, int] = (224, 224),
        label_to_category: Optional[Dict[str, str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_index_path = Path(class_index_path)
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.label_to_category = label_to_category or dict(LABEL_TO_CATEGORY)
        self._normalized_label_map = {
            k.strip().lower().replace("_", " "): v
            for k, v in self.label_to_category.items()
        }

        self._model = None
        self._torch = None
        self._transform = None
        self._idx_to_label: Dict[int, str] = {}
        self._load_error: Optional[str] = None
        self._loaded = False

        self._try_load_model()

    @property
    def is_model_available(self) -> bool:
        return self._loaded and self._model is not None

    @property
    def status_summary(self) -> dict:
        return {
            "model_loaded": self.is_model_available,
            "model_path": str(self.model_path),
            "confidence_threshold": self.confidence_threshold,
            "load_error": self._load_error,
            "classes": list(self._idx_to_label.values()) if self._idx_to_label else DEFAULT_CLASS_LABELS,
        }

    def _try_load_model(self) -> None:
        """Attempt to load trained MobileNetV2 weights and class index mapping."""
        if not self.model_path.exists() or not self.class_index_path.exists():
            self._load_error = (
                "Trained model artifacts not found. Run ml/train_model.py after "
                "preparing ml/dataset/ to enable live MobileNetV2 predictions."
            )
            self._loaded = False
            return

        try:
            import torch
            import torch.nn as nn
            from torchvision import models, transforms

            with self.class_index_path.open("r", encoding="utf-8") as fh:
                raw_mapping = json.load(fh)

            # Support both {"0": "Pothole", ...} and {"Pothole": 0, ...}
            if all(str(k).isdigit() for k in raw_mapping.keys()):
                self._idx_to_label = {int(k): str(v) for k, v in raw_mapping.items()}
            else:
                self._idx_to_label = {int(v): str(k) for k, v in raw_mapping.items()}

            num_classes = len(self._idx_to_label)
            if num_classes < 2:
                raise ValueError("Class mapping must contain at least 2 classes.")

            model = models.mobilenet_v2(weights=None)
            model.classifier[1] = nn.Linear(model.last_channel, num_classes)

            state = torch.load(self.model_path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state)
            model.eval()

            self._torch = torch
            self._model = model
            self._transform = transforms.Compose(
                [
                    transforms.Resize(self.image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
            self._loaded = True
            self._load_error = None
            logger.info("Loaded CivicLens MobileNetV2 model from %s", self.model_path)
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.warning("Failed to load MobileNetV2 model: %s", exc)
            self._model = None
            self._loaded = False
            self._load_error = f"Model load error: {exc}"

    def preprocess_image(self, image_path: str | Path) -> Image.Image:
        """Open, validate, and convert an uploaded image to RGB."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            return img.convert("RGB").resize(self.image_size)

    def predict(self, image_path: str | Path) -> ClassificationResult:
        """Predict the civic issue category for an uploaded image.

        Always validates image readability first. If no trained model is
        available, returns a clear fallback_manual result rather than guessing.
        """
        try:
            rgb_image = self.preprocess_image(image_path)
        except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
            return ClassificationResult(
                status="error",
                is_model_available=self.is_model_available,
                message=f"Could not process uploaded image: {exc}",
            )

        if not self.is_model_available:
            return ClassificationResult(
                status="fallback_manual",
                is_model_available=False,
                predicted_label=None,
                predicted_category=None,
                confidence=None,
                confidence_pct=None,
                message=(
                    "AI classifier is in manual fallback mode because no trained "
                    "MobileNetV2 model is installed yet. Please select the issue "
                    "category manually."
                ),
            )

        torch = self._torch
        tensor = self._transform(rgb_image).unsqueeze(0)

        with torch.no_grad():
            logits = self._model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0)

        probs_list = probabilities.tolist()
        ranked = sorted(
            [
                {
                    "label": self._idx_to_label[idx],
                    "category": self._normalized_label_map.get(
                        self._idx_to_label[idx].strip().lower().replace("_", " "),
                        "Other Infrastructure Problems",
                    ),
                    "confidence": round(float(prob), 4),
                    "confidence_pct": int(round(float(prob) * 100)),
                }
                for idx, prob in enumerate(probs_list)
            ],
            key=lambda item: item["confidence"],
            reverse=True,
        )

        best = ranked[0]
        best_conf = float(best["confidence"])
        best_pct = int(best["confidence_pct"])
        best_label = str(best["label"])
        best_category = str(best["category"])

        if best_conf < self.confidence_threshold:
            return ClassificationResult(
                status="uncertain",
                is_model_available=True,
                predicted_label=best_label,
                predicted_category=best_category,
                confidence=best_conf,
                confidence_pct=best_pct,
                message=(
                    f"AI Analysis uncertain: Low confidence ({best_pct}%) for "
                    f"{best_label}. Please confirm or select the correct category."
                ),
                top_predictions=ranked[:3],
            )

        return ClassificationResult(
            status="predicted",
            is_model_available=True,
            predicted_label=best_label,
            predicted_category=best_category,
            confidence=best_conf,
            confidence_pct=best_pct,
            message=f"AI Analysis: {best_label} detected",
            top_predictions=ranked[:3],
        )


def create_classifier_from_config(app_config: dict) -> CivicImageClassifier:
    """Factory helper to instantiate the classifier from Flask config."""
    model_path = app_config.get("PYTORCH_MODEL_PATH") or app_config.get("MODEL_PATH")
    return CivicImageClassifier(
        model_path=model_path,
        class_index_path=app_config["CLASS_INDEX_PATH"],
        confidence_threshold=float(app_config.get("AI_CONFIDENCE_THRESHOLD", 0.60)),
        image_size=tuple(app_config.get("IMAGE_SIZE", (224, 224))),
        label_to_category=app_config.get("AI_LABEL_TO_CATEGORY", LABEL_TO_CATEGORY),
    )
