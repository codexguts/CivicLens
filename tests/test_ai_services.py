"""Dedicated unit tests for CivicLens AI/ML and decision-support services."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from ml.train_model import train
from services.duplicate_detector import (
    compute_tfidf_cosine_similarities,
    find_potential_duplicates,
    haversine_distance_meters,
)
from services.image_classifier import CivicImageClassifier
from services.priority_engine import (
    compute_priority_recommendation,
    refresh_report_priority,
)


def _fake_report(
    report_id: int,
    complaint_id: str,
    title: str,
    description: str,
    category: str,
    lat: float,
    lng: float,
    status: str = "Pending",
    support_count: int = 0,
):
    return SimpleNamespace(
        id=report_id,
        complaint_id=complaint_id,
        title=title,
        description=description,
        category=category,
        latitude=lat,
        longitude=lng,
        status=status,
        location_text="Test Area",
        support_count=support_count,
        created_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )


def test_trained_model_produces_real_predictions_and_confidence(tmp_path: Path):
    """Verify CivicImageClassifier loads real trained MobileNetV2 weights and returns real scores."""
    dataset_dir = tmp_path / "dataset"
    model_dir = tmp_path / "saved_models"

    # Build two visually distinct classes so MobileNetV2 learns real separation
    classes = {
        "Pothole": (20, 20, 20),
        "Water leakage": (20, 140, 240),
    }
    for cls_name, rgb in classes.items():
        folder = dataset_dir / cls_name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            Image.new("RGB", (128, 128), color=rgb).save(folder / f"{i}.png")

    train(
        dataset_dir=dataset_dir,
        output_dir=model_dir,
        epochs=6,
        batch_size=4,
        learning_rate=5e-3,
        val_split=0.2,
        use_pretrained=False,
    )

    clf = CivicImageClassifier(
        model_path=model_dir / "civiclens_mobilenetv2.pt",
        class_index_path=model_dir / "class_indices.json",
        confidence_threshold=0.55,
    )
    assert clf.is_model_available is True

    test_img = tmp_path / "probe_water.png"
    Image.new("RGB", (224, 224), color=(20, 140, 240)).save(test_img)

    result = clf.predict(test_img)
    assert result.is_model_available is True
    assert result.status in {"predicted", "uncertain"}
    assert result.confidence is not None
    assert 0.0 <= result.confidence <= 1.0
    assert result.confidence_pct == int(round(result.confidence * 100))
    assert len(result.top_predictions) == 2


def test_duplicate_detection_with_different_descriptions_and_nearby_coords():
    """Verify paraphrased nearby reports match while unrelated or distant reports do not."""
    existing = [
        _fake_report(
            report_id=1,
            complaint_id="CL-2026-0001",
            title="Large damaged road near the college entrance.",
            description="Deep road damage outside the college gate slowing traffic.",
            category="Pothole / Road Damage",
            lat=12.97160,
            lng=77.59460,
            status="Pending",
            support_count=2,
        ),
        _fake_report(
            report_id=2,
            complaint_id="CL-2026-0002",
            title="Faded zebra crossing paint near bakery",
            description="Pedestrian stripes need repainting at bakery junction.",
            category="Pothole / Road Damage",
            lat=12.97165,
            lng=77.59465,
            status="Pending",
        ),
        _fake_report(
            report_id=3,
            complaint_id="CL-2026-0003",
            title="Pothole near the main college gate.",
            description="Deep pothole near main college gate.",
            category="Pothole / Road Damage",
            lat=12.99000,  # ~2 km away
            lng=77.61000,
            status="Pending",
        ),
    ]

    # ~45m away from report 1 with different wording
    matches = find_potential_duplicates(
        title="Pothole near the main college gate.",
        description="Road crater right outside main college gate.",
        category="Pothole / Road Damage",
        latitude=12.97195,
        longitude=77.59480,
        existing_reports=existing,
        max_distance_meters=250.0,
        min_text_similarity=0.25,
        min_combined_score=0.45,
    )

    matched_ids = [m["complaint_id"] for m in matches]
    assert "CL-2026-0001" in matched_ids
    assert "CL-2026-0002" not in matched_ids  # Unrelated description even though nearby
    assert "CL-2026-0003" not in matched_ids  # Too far (>250 m)

    match = matches[0]
    assert 0 < match["distance_meters"] < 100
    assert 0 < match["similarity_pct"] <= 100
    assert 45 <= match["combined_pct"] <= 100
    assert match["status"] == "Pending"


def test_haversine_and_tfidf_similarity_bounds():
    dist = haversine_distance_meters(12.9716, 77.5946, 12.9716, 77.5946)
    assert dist == 0.0

    sims = compute_tfidf_cosine_similarities(
        "Overflowing trash bin outside market",
        [
            "Overflowing trash bin outside market",
            "Garbage piling up near market entrance",
            "Broken street lamp on east avenue",
        ],
    )
    assert sims[0] == 1.0
    assert sims[1] > sims[2]


def test_priority_recommendation_heuristic_and_override():
    now = datetime(2026, 11, 26, 12, 0, 0)

    low_rec = compute_priority_recommendation(
        category="Other Infrastructure Problems",
        support_count=0,
        created_at=now,
        admin_severity="low",
        now=now,
    )
    assert low_rec["priority"] == "Low"
    assert "Low Priority" in low_rec["summary"]

    high_rec = compute_priority_recommendation(
        category="Water Leakage",
        support_count=5,
        created_at=now - timedelta(days=5),
        admin_severity="high",
        now=now,
    )
    assert high_rec["priority"] == "High"
    assert high_rec["score"] >= 60
    assert "5 community supports" in high_rec["summary"]

    # Overridden report must not be overwritten by refresh_report_priority
    overridden_report = SimpleNamespace(
        category="Water Leakage",
        support_count=10,
        created_at=now - timedelta(days=10),
        admin_severity="high",
        priority="Low",
        priority_reason="Manual admin override",
        priority_overridden=True,
    )
    refresh_report_priority(overridden_report)
    assert overridden_report.priority == "Low"
    assert overridden_report.priority_reason == "Manual admin override"
