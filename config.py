"""Application configuration for CivicLens."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base configuration loaded from environment variables with safe defaults."""

    # Flask & Security
    SECRET_KEY = os.environ.get("SECRET_KEY") or os.urandom(32).hex()
    WTF_CSRF_ENABLED = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_HTTPONLY = True

    # Database
    INSTANCE_DIR = BASE_DIR / "instance"
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL",
        f"sqlite:///{(INSTANCE_DIR / 'civiclens.db').as_posix()}",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # File Uploads
    UPLOAD_FOLDER = str(BASE_DIR / "uploads")
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB max upload size
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

    # Canonical Civic Issue Categories (aligned across UI, DB, and AI classifier)
    ISSUE_CATEGORIES = [
        "Pothole / Road Damage",
        "Garbage / Waste Accumulation",
        "Water Leakage",
        "Broken Streetlight",
        "Other Infrastructure Problems",
    ]

    # Mapping between ML short labels and UI/DB canonical category names
    AI_LABEL_TO_CATEGORY = {
        "Pothole": "Pothole / Road Damage",
        "Garbage": "Garbage / Waste Accumulation",
        "Water leakage": "Water Leakage",
        "Broken streetlight": "Broken Streetlight",
        "Other": "Other Infrastructure Problems",
    }
    CATEGORY_TO_AI_LABEL = {v: k for k, v in AI_LABEL_TO_CATEGORY.items()}

    # Report Statuses (including TrustCheck verification lifecycle)
    REPORT_STATUSES = [
        "Pending",
        "Under Review",
        "In Progress",
        "Pending Verification",
        "Awaiting Citizen Confirmation",
        "Verification Failed",
        "Manual Review Required",
        "Reopened",
        "Resolved",
        "Rejected",
    ]

    # TrustCheck Gemini Vision Verification Settings
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
    GEMINI_VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-2.5-flash").strip()
    GEMINI_API_TIMEOUT_SECONDS = int(os.environ.get("GEMINI_API_TIMEOUT_SECONDS", "30"))

    # AI Image Classifier Settings
    MODEL_DIR = str(BASE_DIR / "ml" / "saved_models")
    MODEL_PATH = os.environ.get(
        "CIVICLENS_MODEL_PATH",
        str(BASE_DIR / "ml" / "saved_models" / "civiclens_mobilenetv2.keras"),
    )
    PYTORCH_MODEL_PATH = os.environ.get(
        "CIVICLENS_PT_MODEL_PATH",
        str(BASE_DIR / "ml" / "saved_models" / "civiclens_mobilenetv2.pt"),
    )
    CLASS_INDEX_PATH = str(BASE_DIR / "ml" / "saved_models" / "class_indices.json")
    AI_CONFIDENCE_THRESHOLD = float(os.environ.get("AI_CONFIDENCE_THRESHOLD", "0.60"))
    IMAGE_SIZE = (224, 224)

    # Duplicate Detection Thresholds (configurable)
    DUPLICATE_MAX_DISTANCE_METERS = float(
        os.environ.get("DUPLICATE_MAX_DISTANCE_METERS", "250.0")
    )
    DUPLICATE_MIN_TEXT_SIMILARITY = float(
        os.environ.get("DUPLICATE_MIN_TEXT_SIMILARITY", "0.25")
    )
    DUPLICATE_MIN_COMBINED_SCORE = float(
        os.environ.get("DUPLICATE_MIN_COMBINED_SCORE", "0.45")
    )

    # Priority Scoring Configuration (transparent heuristic weights)
    PRIORITY_CONFIG = {
        "category_weights": {
            "Water Leakage": 30,
            "Broken Streetlight": 25,
            "Pothole / Road Damage": 25,
            "Garbage / Waste Accumulation": 20,
            "Other Infrastructure Problems": 15,
        },
        "support_points_per_vote": 6,
        "support_max_points": 30,
        "age_points_per_day": 3,
        "age_max_points": 25,
        "severity_weights": {
            "low": 0,
            "medium": 10,
            "high": 25,
        },
        "high_threshold": 60,
        "medium_threshold": 35,
    }


class TestingConfig(Config):
    """Isolated configuration for automated pytest runs."""

    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    GEMINI_API_KEY = ""
