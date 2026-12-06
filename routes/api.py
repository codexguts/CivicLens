"""JSON API endpoints for interactive maps, AI image analysis, duplicates, and analytics."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request
from flask_login import current_user, login_required
from PIL import Image, UnidentifiedImageError

from models import Report
from services.analytics import compute_platform_analytics
from services.chatbot_assistant import generate_assistant_reply
from services.duplicate_detector import find_potential_duplicates

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.route("/reports/map", methods=["GET"])
def map_reports():
    """Return non-private civic report markers filtered by category, status, and priority."""
    category = (request.args.get("category") or "").strip()
    status = (request.args.get("status") or "").strip()
    priority = (request.args.get("priority") or "").strip()
    search = (request.args.get("q") or "").strip()
    include_rejected = (
        request.args.get("include_rejected") == "1"
        and current_user.is_authenticated
        and current_user.is_admin
    )

    query = Report.query
    if not include_rejected:
        query = query.filter(Report.status != "Rejected")

    if category in current_app.config["ISSUE_CATEGORIES"]:
        query = query.filter(Report.category == category)
    if status in current_app.config["REPORT_STATUSES"]:
        query = query.filter(Report.status == status)
    if priority in {"High", "Medium", "Low"}:
        query = query.filter(Report.priority == priority)
    if search:
        like_term = f"%{search}%"
        from models import db
        query = query.filter(
            db.or_(
                Report.title.ilike(like_term),
                Report.description.ilike(like_term),
                Report.location_text.ilike(like_term),
                Report.complaint_id.ilike(like_term),
            )
        )

    reports = query.order_by(Report.created_at.desc()).all()
    return jsonify({"count": len(reports), "reports": [r.to_map_dict() for r in reports]})


@api_bp.route("/classify-image", methods=["POST"])
@login_required
def classify_image():
    """Run AI image classification on a candidate upload for instant UI feedback."""
    uploaded = request.files.get("image")
    if not uploaded or not uploaded.filename:
        return jsonify({"status": "error", "message": "No image provided."}), 400

    ext = Path(uploaded.filename).suffix.lower().lstrip(".")
    if ext not in current_app.config["ALLOWED_EXTENSIONS"]:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Unsupported format. Allowed formats: JPG, JPEG, PNG.",
                }
            ),
            400,
        )

    uploaded.stream.seek(0, 2)
    size_bytes = uploaded.stream.tell()
    uploaded.stream.seek(0)
    if size_bytes <= 0 or size_bytes > current_app.config["MAX_CONTENT_LENGTH"]:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Image must be non-empty and under 5 MB.",
                }
            ),
            400,
        )

    try:
        with Image.open(uploaded.stream) as img:
            img.verify()
    except (UnidentifiedImageError, OSError):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Uploaded file is not a valid image.",
                }
            ),
            400,
        )
    finally:
        uploaded.stream.seek(0)

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=f".{ext}")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        uploaded.save(tmp_path)
        classifier = current_app.extensions["image_classifier"]
        result = classifier.predict(tmp_path)
        return jsonify(result.to_dict())
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@api_bp.route("/check-duplicates", methods=["POST"])
@login_required
def check_duplicates():
    """Evaluate potential duplicate reports before final submission."""
    payload = request.get_json(silent=True) or {}
    title = (payload.get("title") or "").strip()
    description = (payload.get("description") or "").strip()
    category = (payload.get("category") or "").strip()

    try:
        lat = float(payload.get("latitude"))
        lng = float(payload.get("longitude"))
    except (TypeError, ValueError):
        return jsonify({"matches": [], "message": "Valid coordinates required."}), 400

    existing_reports = Report.query.filter(Report.status != "Rejected").all()
    matches = find_potential_duplicates(
        title=title,
        description=description,
        category=category,
        latitude=lat,
        longitude=lng,
        existing_reports=existing_reports,
        max_distance_meters=current_app.config["DUPLICATE_MAX_DISTANCE_METERS"],
        min_text_similarity=current_app.config["DUPLICATE_MIN_TEXT_SIMILARITY"],
        min_combined_score=current_app.config["DUPLICATE_MIN_COMBINED_SCORE"],
    )
    return jsonify({"count": len(matches), "matches": matches})


@api_bp.route("/analytics", methods=["GET"])
def analytics_data():
    """Return live Chart.js-ready analytics computed from SQLite."""
    include_demo = request.args.get("include_demo", "1") != "0"
    return jsonify(compute_platform_analytics(include_demo=include_demo))


@api_bp.route("/chat", methods=["POST"])
def chat_assistant():
    """Handle local AI assistant queries grounded in live SQLite data and TF-IDF intents."""
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Please enter a message."}), 400
    if len(message) > 500:
        return jsonify({"error": "Message is too long (maximum 500 characters)."}), 400

    classifier = current_app.extensions.get("image_classifier")
    classifier_loaded = bool(classifier and classifier.is_model_available)
    result = generate_assistant_reply(
        message=message,
        user=current_user,
        classifier_loaded=classifier_loaded,
    )
    return jsonify(result)
