"""Automated backend and integration tests for CivicLens."""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from app import create_app
from config import TestingConfig
from models import DuplicateFlag, Report, ReportHistory, User, db
from services.image_classifier import CivicImageClassifier
from tests.conftest import make_test_image_bytes


def login_as(client, email: str, password: str):
    return client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=False,
    )


def test_01_citizen_registration_and_login(client, app):
    resp = client.post(
        "/register",
        data={
            "name": "Priya Nair",
            "email": "priya@example.com",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Registration successful" in resp.data

    with app.app_context():
        user = User.query.filter_by(email="priya@example.com").first()
        assert user is not None
        assert user.role == "citizen"
        assert user.password_hash != "Password123"

    login_resp = login_as(client, "priya@example.com", "Password123")
    assert login_resp.status_code == 302
    assert "/dashboard" in login_resp.location


def test_02_invalid_login_credentials(client, citizen_user):
    resp = client.post(
        "/login",
        data={"email": citizen_user["email"], "password": "WrongPassword!"},
        follow_redirects=True,
    )
    assert resp.status_code == 401
    assert b"Invalid email address or password" in resp.data


def test_03_report_submission_with_valid_image(client, app, citizen_user):
    login_as(client, citizen_user["email"], citizen_user["password"])

    resp = client.post(
        "/report",
        data={
            "title": "Deep pothole outside main gate",
            "description": "Large pothole on the main road outside the college gate causing traffic hazards.",
            "category": "Pothole / Road Damage",
            "location_text": "Main College Gate",
            "latitude": "12.9716",
            "longitude": "77.5946",
            "image": (make_test_image_bytes("PNG"), "pothole.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Report submitted successfully" in resp.data

    with app.app_context():
        report = Report.query.first()
        assert report is not None
        assert report.complaint_id.startswith("CL-")
        assert report.status == "Pending"
        assert report.ai_status == "fallback_manual"
        assert (Path(app.config["UPLOAD_FOLDER"]) / report.image_filename).exists()


def test_04_report_submission_without_image(client, citizen_user):
    login_as(client, citizen_user["email"], citizen_user["password"])
    resp = client.post(
        "/report",
        data={
            "title": "Broken streetlight on 4th cross",
            "description": "Streetlight is completely dark near the intersection.",
            "category": "Broken Streetlight",
            "latitude": "12.9716",
            "longitude": "77.5946",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 400
    assert b"Please upload a photograph" in resp.data


def test_05_invalid_image_format_and_spoofed_bytes(client, citizen_user):
    login_as(client, citizen_user["email"], citizen_user["password"])

    # Invalid extension
    resp1 = client.post(
        "/report",
        data={
            "title": "Garbage pile near park",
            "description": "Overflowing waste bin at park corner.",
            "category": "Garbage / Waste Accumulation",
            "latitude": "12.9716",
            "longitude": "77.5946",
            "image": (io.BytesIO(b"not an image"), "notes.txt"),
        },
        content_type="multipart/form-data",
    )
    assert resp1.status_code == 400
    assert b"Unsupported image format" in resp1.data

    # Spoofed .png extension with invalid binary content
    resp2 = client.post(
        "/report",
        data={
            "title": "Garbage pile near park",
            "description": "Overflowing waste bin at park corner.",
            "category": "Garbage / Waste Accumulation",
            "latitude": "12.9716",
            "longitude": "77.5946",
            "image": (io.BytesIO(b"fake png payload"), "fake.png"),
        },
        content_type="multipart/form-data",
    )
    assert resp2.status_code == 400
    assert b"corrupted or not a valid image" in resp2.data


def test_06_missing_location_information(client, citizen_user):
    login_as(client, citizen_user["email"], citizen_user["password"])
    resp = client.post(
        "/report",
        data={
            "title": "Water leak near bus stand",
            "description": "Continuous pipe leakage on main street.",
            "category": "Water Leakage",
            "latitude": "",
            "longitude": "",
            "image": (make_test_image_bytes("JPEG"), "leak.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert b"select the issue location" in resp.data


def test_07_ai_classification_fallback_confident_and_uncertain(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(make_test_image_bytes("PNG").getvalue())

    # 1. Missing model -> transparent manual fallback
    fallback_clf = CivicImageClassifier(
        model_path=tmp_path / "does_not_exist.pt",
        class_index_path=tmp_path / "missing.json",
    )
    res_fallback = fallback_clf.predict(img_path)
    assert res_fallback.is_model_available is False
    assert res_fallback.status == "fallback_manual"
    assert res_fallback.predicted_category is None

    # 2. Trained MobileNetV2 weights -> real inference & uncertain threshold test
    classes = {"0": "Pothole", "1": "Garbage", "2": "Water leakage"}
    class_index_file = tmp_path / "class_indices.json"
    class_index_file.write_text(json.dumps(classes), encoding="utf-8")

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 3)
    with torch.no_grad():
        model.classifier[1].weight.zero_()
        model.classifier[1].bias.copy_(torch.tensor([4.0, 0.0, 0.0]))
    model_file = tmp_path / "test_mobilenet.pt"
    torch.save(model.state_dict(), model_file)

    confident_clf = CivicImageClassifier(
        model_path=model_file,
        class_index_path=class_index_file,
        confidence_threshold=0.60,
    )
    res_conf = confident_clf.predict(img_path)
    assert res_conf.is_model_available is True
    assert res_conf.status == "predicted"
    assert res_conf.predicted_label == "Pothole"
    assert res_conf.predicted_category == "Pothole / Road Damage"
    assert res_conf.confidence > 0.9

    # Force uncertain result via near-uniform logits
    with torch.no_grad():
        model.classifier[1].bias.copy_(torch.tensor([0.1, 0.0, 0.0]))
    torch.save(model.state_dict(), model_file)

    uncertain_clf = CivicImageClassifier(
        model_path=model_file,
        class_index_path=class_index_file,
        confidence_threshold=0.75,
    )
    res_unc = uncertain_clf.predict(img_path)
    assert res_unc.status == "uncertain"
    assert "uncertain" in res_unc.message.lower()


def test_08_duplicate_report_detection_and_override(
    client, app, citizen_user, second_citizen
):
    login_as(client, citizen_user["email"], citizen_user["password"])
    client.post(
        "/report",
        data={
            "title": "Pothole near the main college gate",
            "description": "Large damaged road pothole near the college entrance.",
            "category": "Pothole / Road Damage",
            "location_text": "Main College Gate",
            "latitude": "12.97160",
            "longitude": "77.59460",
            "image": (make_test_image_bytes("PNG"), "p1.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    client.get("/logout")
    login_as(client, second_citizen["email"], second_citizen["password"])

    # API duplicate check returns existing complaint details
    api_resp = client.post(
        "/api/check-duplicates",
        json={
            "title": "Large damaged road near college entrance",
            "description": "Big pothole right near the main college gate entrance.",
            "category": "Pothole / Road Damage",
            "latitude": 12.97180,
            "longitude": 77.59470,
        },
    )
    assert api_resp.status_code == 200
    payload = api_resp.get_json()
    assert payload["count"] >= 1
    assert payload["matches"][0]["distance_meters"] < 50
    assert payload["matches"][0]["similarity_pct"] > 0

    # Without override, form prompts citizen with duplicate matches instead of silently rejecting
    warn_resp = client.post(
        "/report",
        data={
            "title": "Large damaged road near college entrance",
            "description": "Big pothole right near the main college gate entrance.",
            "category": "Pothole / Road Damage",
            "location_text": "College Entrance",
            "latitude": "12.97180",
            "longitude": "77.59470",
            "image": (make_test_image_bytes("PNG"), "p2.png"),
        },
        content_type="multipart/form-data",
    )
    assert warn_resp.status_code == 200
    assert b"Potential Duplicate Report" in warn_resp.data

    # Confirming override submits report and records DuplicateFlag for admin review
    confirm_resp = client.post(
        "/report",
        data={
            "title": "Large damaged road near college entrance",
            "description": "Big pothole right near the main college gate entrance.",
            "category": "Pothole / Road Damage",
            "location_text": "College Entrance",
            "latitude": "12.97180",
            "longitude": "77.59470",
            "use_staged_upload": "1",
            "confirm_duplicate_override": "1",
        },
        follow_redirects=True,
    )
    assert confirm_resp.status_code == 200
    assert b"Report submitted successfully" in confirm_resp.data

    with app.app_context():
        assert Report.query.count() == 2
        assert DuplicateFlag.query.count() >= 1


def test_09_community_support_functionality(client, app, citizen_user, second_citizen):
    login_as(client, citizen_user["email"], citizen_user["password"])
    client.post(
        "/report",
        data={
            "title": "Leaking water main on MG Road",
            "description": "Heavy water leakage wasting clean water near MG Road.",
            "category": "Water Leakage",
            "latitude": "12.9716",
            "longitude": "77.5946",
            "image": (make_test_image_bytes("PNG"), "water.png"),
        },
        content_type="multipart/form-data",
    )

    with app.app_context():
        cid = Report.query.first().complaint_id

    # Second citizen supports once -> succeeds
    client.get("/logout")
    login_as(client, second_citizen["email"], second_citizen["password"])
    sup1 = client.post(
        f"/issues/{cid}/support",
        headers={"Accept": "application/json"},
    )
    assert sup1.status_code == 200
    assert sup1.get_json()["support_count"] == 1

    # Duplicate support by same user -> blocked (409)
    sup2 = client.post(
        f"/issues/{cid}/support",
        headers={"Accept": "application/json"},
    )
    assert sup2.status_code == 409
    assert sup2.get_json()["support_count"] == 1


def test_10_unauthorized_access_to_admin_pages(client, citizen_user):
    # Unauthenticated -> redirected to login
    anon_resp = client.get("/admin/dashboard")
    assert anon_resp.status_code == 302
    assert "/login" in anon_resp.location

    # Logged-in ordinary citizen -> 403 Forbidden
    login_as(client, citizen_user["email"], citizen_user["password"])
    cit_resp = client.get("/admin/dashboard")
    assert cit_resp.status_code == 403
    assert client.get("/admin/reports").status_code == 403
    assert client.get("/admin/map").status_code == 403


def test_11_admin_status_updates_and_audit_trail(client, app, citizen_user, admin_user):
    login_as(client, citizen_user["email"], citizen_user["password"])
    client.post(
        "/report",
        data={
            "title": "Streetlight outage near library",
            "description": "Two streetlights have been out for 4 days near library.",
            "category": "Broken Streetlight",
            "latitude": "12.9716",
            "longitude": "77.5946",
            "image": (make_test_image_bytes("PNG"), "light.png"),
        },
        content_type="multipart/form-data",
    )

    with app.app_context():
        cid = Report.query.first().complaint_id

    client.get("/logout")
    login_as(client, admin_user["email"], admin_user["password"])

    upd_resp = client.post(
        f"/admin/reports/{cid}/update",
        data={
            "status": "In Progress",
            "category": "Broken Streetlight",
            "admin_severity": "high",
            "priority_mode": "override",
            "priority": "High",
            "notes": "Dispatched electrical crew for fixture replacement.",
        },
        follow_redirects=True,
    )
    assert upd_resp.status_code == 200

    # TrustCheck rule: direct update to Resolved without after-repair photo evidence must be blocked
    blocked_resp = client.post(
        f"/admin/reports/{cid}/update",
        data={
            "status": "Resolved",
            "category": "Broken Streetlight",
            "admin_severity": "high",
            "notes": "Trying to bypass TrustCheck.",
        },
        follow_redirects=True,
    )
    assert blocked_resp.status_code == 200

    with app.app_context():
        report = Report.query.filter_by(complaint_id=cid).first()
        assert report.status == "In Progress"
        assert report.priority == "High"
        assert report.priority_overridden is True
        assert report.resolved_at is None

        latest_history = report.history.order_by(ReportHistory.changed_at.desc()).first()
        assert latest_history.new_status == "In Progress"
        assert latest_history.admin_id == admin_user["id"]
        assert "Dispatched electrical crew" in latest_history.notes


def test_12_analytics_and_map_api_use_actual_database(client, citizen_user, admin_user):
    # Empty state check
    empty_analytics = client.get("/api/analytics").get_json()
    assert empty_analytics["has_data"] is False
    assert empty_analytics["totals"]["total"] == 0

    login_as(client, citizen_user["email"], citizen_user["password"])
    client.post(
        "/report",
        data={
            "title": "Overflowing bin at bus stop",
            "description": "Garbage overflowing onto pavement near bus stop.",
            "category": "Garbage / Waste Accumulation",
            "location_text": "Central Bus Stop",
            "latitude": "12.9750",
            "longitude": "77.6010",
            "image": (make_test_image_bytes("PNG"), "bin.png"),
        },
        content_type="multipart/form-data",
    )

    analytics = client.get("/api/analytics").get_json()
    assert analytics["has_data"] is True
    assert analytics["totals"]["total"] == 1
    assert analytics["totals"]["pending"] == 1
    assert analytics["top_areas"]["labels"][0] == "Central Bus Stop"

    map_data = client.get("/api/reports/map").get_json()
    assert map_data["count"] == 1
    assert "email" not in map_data["reports"][0]


def test_13_responsive_viewport_meta_present(client):
    home = client.get("/")
    assert home.status_code == 200
    assert b'name="viewport"' in home.data
    assert b"Your City. Your Voice. A Smarter Tomorrow." in home.data
    assert b'id="themeToggleBtn"' in home.data
    assert b"civiclens-theme" in home.data


def test_14_database_persistence_across_restart(tmp_path: Path):
    db_file = tmp_path / "persistent.db"

    class PersistentTestConfig(TestingConfig):
        INSTANCE_DIR = tmp_path / "instance"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        MODEL_DIR = str(tmp_path / "saved_models")
        PYTORCH_MODEL_PATH = str(tmp_path / "saved_models" / "missing.pt")
        CLASS_INDEX_PATH = str(tmp_path / "saved_models" / "missing.json")
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{db_file.as_posix()}"

    # App lifecycle 1: create user and report
    app1 = create_app(PersistentTestConfig)
    client1 = app1.test_client()
    client1.post(
        "/register",
        data={
            "name": "Persistent User",
            "email": "persist@example.com",
            "password": "Password123",
            "confirm_password": "Password123",
        },
    )
    login_as(client1, "persist@example.com", "Password123")
    client1.post(
        "/report",
        data={
            "title": "Road cave-in near bridge",
            "description": "Asphalt collapsed near the east bridge approach.",
            "category": "Pothole / Road Damage",
            "latitude": "12.9716",
            "longitude": "77.5946",
            "image": (make_test_image_bytes("PNG"), "road.png"),
        },
        content_type="multipart/form-data",
    )
    with app1.app_context():
        db.engine.dispose()

    # App lifecycle 2: simulate server restart against same SQLite file
    app2 = create_app(PersistentTestConfig)
    with app2.app_context():
        persisted = Report.query.filter_by(title="Road cave-in near bridge").first()
        assert persisted is not None
        assert persisted.status == "Pending"
        db.engine.dispose()


def test_15_csrf_protection_and_api_classify_endpoint(tmp_path: Path):
    import re
    from config import Config

    class CsrfTestConfig(Config):
        TESTING = True
        WTF_CSRF_ENABLED = True
        INSTANCE_DIR = tmp_path / "instance"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        MODEL_DIR = str(tmp_path / "saved_models")
        PYTORCH_MODEL_PATH = str(tmp_path / "saved_models" / "missing.pt")
        CLASS_INDEX_PATH = str(tmp_path / "saved_models" / "missing.json")
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{(tmp_path / 'csrf.db').as_posix()}"

    csrf_app = create_app(CsrfTestConfig)
    c = csrf_app.test_client()

    with csrf_app.app_context():
        user = User(name="CSRF User", email="csrf@test.local", role="citizen")
        user.set_password("StrongPass123")
        db.session.add(user)
        db.session.commit()

    # POST without CSRF token must be rejected with 400
    no_csrf = c.post("/login", data={"email": "csrf@test.local", "password": "StrongPass123"})
    assert no_csrf.status_code == 400

    # Extract CSRF token from login form and log in
    login_page = c.get("/login")
    match = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', login_page.data.decode("utf-8"))
    assert match is not None
    token = match.group(1)

    ok_login = c.post(
        "/login",
        data={"csrf_token": token, "email": "csrf@test.local", "password": "StrongPass123"},
    )
    assert ok_login.status_code == 302

    # Fetch /report to grab fresh CSRF meta token for AJAX API calls
    report_page = c.get("/report")
    meta_match = re.search(r'<meta name="csrf-token" content="([^"]+)"', report_page.data.decode("utf-8"))
    assert meta_match is not None
    api_token = meta_match.group(1)

    clf_resp = c.post(
        "/api/classify-image",
        headers={"X-CSRFToken": api_token},
        data={"image": (make_test_image_bytes("PNG"), "test.png")},
        content_type="multipart/form-data",
    )
    assert clf_resp.status_code == 200
    assert clf_resp.get_json()["status"] == "fallback_manual"

    with csrf_app.app_context():
        db.engine.dispose()


def test_16_case_insensitive_ai_label_mapping(tmp_path: Path):
    img_path = tmp_path / "leak.png"
    img_path.write_bytes(make_test_image_bytes("PNG").getvalue())

    classes = {"0": "water_leakage", "1": "pothole"}
    class_index_file = tmp_path / "class_indices.json"
    class_index_file.write_text(json.dumps(classes), encoding="utf-8")

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    with torch.no_grad():
        model.classifier[1].weight.zero_()
        model.classifier[1].bias.copy_(torch.tensor([5.0, 0.0]))
    model_file = tmp_path / "model.pt"
    torch.save(model.state_dict(), model_file)

    clf = CivicImageClassifier(
        model_path=model_file,
        class_index_path=class_index_file,
        confidence_threshold=0.60,
    )
    res = clf.predict(img_path)
    assert res.status == "predicted"
    assert res.predicted_category == "Water Leakage"


def test_17_orphaned_staged_upload_cleanup(tmp_path: Path):
    import os
    import time
    from routes.utils import cleanup_orphaned_uploads

    up_dir = tmp_path / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    keep_file = up_dir / "active_report.png"
    old_orphan = up_dir / "abandoned_old.png"
    fresh_orphan = up_dir / "abandoned_fresh.png"
    gitkeep = up_dir / ".gitkeep"

    for f in (keep_file, old_orphan, fresh_orphan, gitkeep):
        f.write_bytes(b"data")

    past = time.time() - 10_000
    os.utime(keep_file, (past, past))
    os.utime(old_orphan, (past, past))

    removed = cleanup_orphaned_uploads(
        up_dir, referenced_filenames={"active_report.png"}, max_age_seconds=7200
    )
    assert removed == 1
    assert keep_file.exists()
    assert fresh_orphan.exists()
    assert gitkeep.exists()
    assert not old_orphan.exists()

