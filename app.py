"""CivicLens Flask Application Factory and CLI Entrypoint."""

from __future__ import annotations

import argparse
import getpass
import os
from datetime import timedelta
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for
from flask_login import logout_user
from flask_wtf.csrf import CSRFError, CSRFProtect

from sqlalchemy import text
from config import Config
from models import (
    DuplicateFlag,
    Notification,
    Report,
    ReportHistory,
    Support,
    User,
    VerificationAttempt,
    db,
    login_manager,
)
from models.user import utc_now
from routes.admin import admin_bp
from routes.api import api_bp
from routes.auth import auth_bp
from routes.citizen import citizen_bp
from services.image_classifier import create_classifier_from_config
from services.priority_engine import compute_priority_recommendation

csrf = CSRFProtect()


def create_app(config_object=Config) -> Flask:
    """Create and configure the CivicLens Flask application."""
    app = Flask(__name__)
    app.config.from_object(config_object)

    # Ensure required local directories exist
    Path(app.config["INSTANCE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["MODEL_DIR"]).mkdir(parents=True, exist_ok=True)

    # Initialize extensions
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    # Initialize AI image classifier once at startup (separate from route logic)
    app.extensions["image_classifier"] = create_classifier_from_config(app.config)

    # Register modular blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(citizen_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(api_bp)

    # Register friendly error handlers
    @app.errorhandler(403)
    def forbidden(_err):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(_err):
        return render_template("errors/404.html"), 404

    @app.errorhandler(413)
    def file_too_large(_err):
        return render_template("errors/413.html"), 413

    @app.errorhandler(CSRFError)
    def handle_csrf_error(err):
        if request.path == "/logout":
            logout_user()
            flash("You have been logged out securely.", "info")
            return redirect(url_for("citizen.index"))
        return render_template("errors/403.html"), 400

    with app.app_context():
        db.create_all()
        _ensure_trustcheck_schema()

    register_cli_commands(app)
    return app


def _ensure_trustcheck_schema() -> None:
    """Safely add TrustCheck columns to existing SQLite reports tables without data loss."""
    if db.engine.dialect.name != "sqlite":
        return
    cols = {
        row[1]
        for row in db.session.execute(text("PRAGMA table_info(reports)")).fetchall()
    }
    needed_columns = {
        "resolution_image_filename": "VARCHAR(255)",
        "resolution_description": "TEXT NOT NULL DEFAULT ''",
        "resolution_latitude": "FLOAT",
        "resolution_longitude": "FLOAT",
        "resolution_submitted_at": "DATETIME",
        "verification_status": "VARCHAR(30)",
        "verification_confidence": "FLOAT",
        "verification_result_json": "TEXT",
        "verified_at": "DATETIME",
        "citizen_confirmation_status": "VARCHAR(30)",
        "citizen_feedback": "TEXT NOT NULL DEFAULT ''",
        "citizen_confirmed_at": "DATETIME",
        "admin_reviewer_id": "INTEGER",
        "admin_review_decision": "VARCHAR(30)",
        "admin_review_notes": "TEXT NOT NULL DEFAULT ''",
        "admin_reviewed_at": "DATETIME",
    }
    added = False
    for col_name, col_def in needed_columns.items():
        if col_name not in cols:
            db.session.execute(
                text(f"ALTER TABLE reports ADD COLUMN {col_name} {col_def}")
            )
            added = True
    if added:
        db.session.commit()


def init_admin_account(
    name: str, email: str, password: str
) -> tuple[User, bool]:
    """Create or promote an administrator account safely without hardcoded passwords."""
    clean_email = email.strip().lower()
    user = User.query.filter_by(email=clean_email).first()
    if user:
        user.role = "admin"
        user.name = name.strip() or user.name
        user.set_password(password)
        db.session.commit()
        return user, False

    user = User(name=name.strip(), email=clean_email, role="admin")
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
    return user, True


def seed_demo_data() -> int:
    """Populate clearly labelled academic demo records for testing and viva demos."""
    if Report.query.filter_by(is_demo=True).count() > 0:
        return 0

    demo_citizen = User.query.filter_by(email="demo.citizen@civiclens.local").first()
    if demo_citizen is None:
        demo_citizen = User(
            name="Aarav Mehta (Demo Citizen)",
            email="demo.citizen@civiclens.local",
            role="citizen",
        )
        demo_citizen.set_password(os.environ.get("DEMO_USER_PASSWORD") or "DemoCitizen#2026")
        db.session.add(demo_citizen)
        db.session.flush()

    # Generate clean placeholder demo images via Pillow in uploads/
    from PIL import Image, ImageDraw

    upload_dir = Path(Config.UPLOAD_FOLDER)
    upload_dir.mkdir(parents=True, exist_ok=True)

    now = utc_now()
    samples = [
        {
            "complaint_id": "CL-DEMO-001",
            "title": "Deep pothole near main college gate",
            "description": "Large damaged road crater right outside the north college entrance causing two-wheeler skids during evening traffic.",
            "category": "Pothole / Road Damage",
            "location_text": "North College Gate, MG Road",
            "latitude": 12.9716,
            "longitude": 77.5946,
            "status": "Pending",
            "severity": "high",
            "age_days": 4,
            "color": (74, 85, 104),
            "label": "DEMO: POTHOLE",
        },
        {
            "complaint_id": "CL-DEMO-002",
            "title": "Overflowing garbage bin at Central Market",
            "description": "Waste accumulation spilling onto the pedestrian sidewalk near Central Market bus stop for the past three days.",
            "category": "Garbage / Waste Accumulation",
            "location_text": "Central Market Bus Stop",
            "latitude": 12.9752,
            "longitude": 77.6012,
            "status": "Under Review",
            "severity": "medium",
            "age_days": 3,
            "color": (56, 161, 105),
            "label": "DEMO: GARBAGE",
        },
        {
            "complaint_id": "CL-DEMO-003",
            "title": "Burst water pipeline leaking onto street",
            "description": "Continuous clean water leakage from underground supply valve flooding the junction near Library Circle.",
            "category": "Water Leakage",
            "location_text": "Library Circle Junction",
            "latitude": 12.9689,
            "longitude": 77.5892,
            "status": "In Progress",
            "severity": "high",
            "age_days": 6,
            "color": (49, 130, 206),
            "label": "DEMO: WATER LEAK",
        },
        {
            "complaint_id": "CL-DEMO-004",
            "title": "Non-functional streetlight on Hostel Lane",
            "description": "Three consecutive streetlamps are dark along Hostel Lane, creating visibility issues for pedestrians after dusk.",
            "category": "Broken Streetlight",
            "location_text": "Hostel Lane East",
            "latitude": 12.9781,
            "longitude": 77.5844,
            "status": "Resolved",
            "severity": "medium",
            "age_days": 9,
            "resolved_days_ago": 2,
            "color": (214, 158, 46),
            "label": "DEMO: STREETLIGHT",
        },
    ]

    created_count = 0
    for item in samples:
        filename = f"{item['complaint_id'].lower()}.png"
        img_path = upload_dir / filename
        img = Image.new("RGB", (640, 420), color=item["color"])
        draw = ImageDraw.Draw(img)
        draw.rectangle([24, 24, 616, 396], outline=(255, 255, 255), width=4)
        draw.text((48, 180), item["label"], fill=(255, 255, 255))
        draw.text((48, 220), item["location_text"], fill=(226, 232, 240))
        img.save(img_path)

        created_at = now - timedelta(days=item["age_days"])
        resolved_at = (
            now - timedelta(days=item["resolved_days_ago"])
            if item.get("resolved_days_ago") is not None
            else None
        )
        rec = compute_priority_recommendation(
            category=item["category"],
            support_count=0,
            created_at=created_at,
            admin_severity=item["severity"],
            config=Config.PRIORITY_CONFIG,
            now=now,
        )

        report = Report(
            complaint_id=item["complaint_id"],
            user_id=demo_citizen.id,
            title=item["title"],
            description=item["description"],
            category=item["category"],
            image_filename=filename,
            location_text=item["location_text"],
            latitude=item["latitude"],
            longitude=item["longitude"],
            status=item["status"],
            priority=rec["priority"],
            priority_reason=rec["summary"],
            admin_severity=item["severity"],
            ai_status="fallback_manual",
            is_demo=True,
            created_at=created_at,
            updated_at=resolved_at or created_at,
            resolved_at=resolved_at,
        )
        db.session.add(report)
        db.session.flush()

        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=None,
                old_status="New",
                new_status="Pending",
                notes="Academic demo seed report created.",
                changed_at=created_at,
            )
        )
        if item["status"] != "Pending":
            db.session.add(
                ReportHistory(
                    report_id=report.id,
                    admin_id=None,
                    old_status="Pending",
                    new_status=item["status"],
                    notes=f"Demo status set to {item['status']} for showcase.",
                    changed_at=resolved_at or now,
                )
            )
        created_count += 1

    db.session.commit()
    return created_count


def register_cli_commands(app: Flask) -> None:
    """Register Flask CLI commands for DB setup, admin creation, and demo seeding."""

    @app.cli.command("init-admin")
    def cli_init_admin():
        """Safely create or update an administrator using env vars or interactive prompt."""
        name = os.environ.get("ADMIN_NAME") or input("Admin Name [CivicLens Admin]: ").strip() or "CivicLens Admin"
        email = os.environ.get("ADMIN_EMAIL") or input("Admin Email: ").strip()
        password = os.environ.get("ADMIN_PASSWORD") or getpass.getpass("Admin Password (min 8 chars): ")

        if not email or "@" not in email:
            print("Error: Valid ADMIN_EMAIL is required.")
            return
        if len(password) < 8:
            print("Error: ADMIN_PASSWORD must be at least 8 characters.")
            return

        user, created = init_admin_account(name, email, password)
        verb = "Created" if created else "Updated"
        print(f"{verb} admin account: {user.email}")

    @app.cli.command("seed-demo")
    def cli_seed_demo():
        """Seed clearly labelled demo reports for academic evaluation."""
        count = seed_demo_data()
        if count:
            print(f"Seeded {count} clearly labelled demo reports.")
        else:
            print("Demo data already exists.")


app = create_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CivicLens web server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--seed-demo", action="store_true", help="Seed labelled demo reports and exit")
    parser.add_argument("--init-admin", action="store_true", help="Create or update admin from env/prompt and exit")
    args = parser.parse_args()

    if args.init_admin:
        with app.app_context():
            a_name = os.environ.get("ADMIN_NAME") or input("Admin Name [CivicLens Admin]: ").strip() or "CivicLens Admin"
            a_email = os.environ.get("ADMIN_EMAIL") or input("Admin Email: ").strip()
            a_pass = os.environ.get("ADMIN_PASSWORD") or getpass.getpass("Admin Password (min 8 chars): ")
            if not a_email or "@" not in a_email or len(a_pass) < 8:
                raise SystemExit("Valid ADMIN_EMAIL and ADMIN_PASSWORD (min 8 chars) are required.")
            user, created = init_admin_account(a_name, a_email, a_pass)
            print(f"{'Created' if created else 'Updated'} admin account: {user.email}")
    elif args.seed_demo:
        with app.app_context():
            inserted = seed_demo_data()
            print(f"Demo seed complete ({inserted} new demo reports).")
    else:
        app.run(host=args.host, port=args.port, debug=args.debug)
