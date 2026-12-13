"""End-to-end automated tests for CivicLens TrustCheck verification workflow."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from models import Notification, Report, ReportHistory, VerificationAttempt
from services.trustcheck_verifier import (
    validate_and_normalize_ai_response,
    verify_resolution_with_gemini,
)
from tests.conftest import make_test_image_bytes


def _login(client, email: str, password: str):
    return client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def _create_pothole_report(client, app, citizen_user) -> str:
    _login(client, citizen_user["email"], citizen_user["password"])
    resp = client.post(
        "/report",
        data={
            "title": "Deep pothole outside main gate",
            "description": "Large damaged crater blocking bikes outside main gate.",
            "category": "Pothole / Road Damage",
            "location_text": "North Gate Road",
            "latitude": "12.9716",
            "longitude": "77.5946",
            "image": (make_test_image_bytes("PNG", color=(90, 90, 90)), "pothole_before.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    client.get("/logout")
    with app.app_context():
        return Report.query.order_by(Report.id.desc()).first().complaint_id


def test_trustcheck_ai_response_validation_and_guardrails(tmp_path: Path):
    # 1. Missing API key must never simulate verified
    img1 = tmp_path / "before.png"
    img2 = tmp_path / "after.png"
    img1.write_bytes(make_test_image_bytes("PNG").getvalue())
    img2.write_bytes(make_test_image_bytes("PNG").getvalue())

    res_missing = verify_resolution_with_gemini(
        original_image_path=img1,
        resolution_image_path=img2,
        issue_title="Pothole",
        issue_description="Crater on road",
        category="Pothole / Road Damage",
        location_text="MG Road",
        api_key="",
    )
    assert res_missing.verification_status == "uncertain"
    assert res_missing.error == "MISSING_API_KEY"

    # 2. Malformed JSON must safely fall back to uncertain
    res_bad = validate_and_normalize_ai_response("{broken json!!!")
    assert res_bad.verification_status == "uncertain"
    assert res_bad.error.startswith("MALFORMED_JSON")

    # 3. Guardrail: AI claims verified, but issue_resolved=False -> downgrade to not_verified
    contradictory = json.dumps(
        {
            "verification_status": "verified",
            "confidence": 0.95,
            "same_location": True,
            "issue_resolved": False,
            "visual_evidence": "Pothole is still visible.",
            "remaining_problems": ["Pothole still present"],
            "reason": "Defect remains.",
            "recommendation": "Reject",
        }
    )
    res_guard = validate_and_normalize_ai_response(contradictory)
    assert res_guard.verification_status == "not_verified"

    # 4. Guardrail: low confidence (< 0.55) verified claim -> downgrade to uncertain
    low_conf = json.dumps(
        {
            "verification_status": "verified",
            "confidence": 0.35,
            "same_location": True,
            "issue_resolved": True,
            "visual_evidence": "Blurry road photo.",
            "remaining_problems": [],
            "reason": "Hard to see clearly.",
            "recommendation": "Review",
        }
    )
    res_low = validate_and_normalize_ai_response(low_conf)
    assert res_low.verification_status == "uncertain"


def test_trustcheck_verified_and_citizen_confirm_end_to_end(
    client, app, citizen_user, second_citizen, admin_user
):
    cid = _create_pothole_report(client, app, citizen_user)

    # Admin uploads invalid file (spoofed text) -> rejected cleanly
    _login(client, admin_user["email"], admin_user["password"])
    bad_upload = client.post(
        f"/admin/reports/{cid}/trustcheck/submit",
        data={
            "resolution_image": (io.BytesIO(b"not an image"), "fake.png"),
            "resolution_description": "Resurfaced road",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert bad_upload.status_code == 200
    with app.app_context():
        assert Report.query.filter_by(complaint_id=cid).first().status == "Pending"

    # Mock Gemini Vision returning verified JSON envelope
    gemini_envelope = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "verification_status": "verified",
                                    "confidence": 0.92,
                                    "same_location": True,
                                    "issue_resolved": True,
                                    "visual_evidence": "The pothole has been filled and compacted.",
                                    "remaining_problems": [],
                                    "reason": "After-repair photo shows smooth asphalt at the reported gate.",
                                    "recommendation": "Proceed to citizen confirmation.",
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    app.config["GEMINI_API_KEY"] = "test-key"
    with patch("services.trustcheck_verifier._call_gemini_api", return_value=gemini_envelope):
        submit_resp = client.post(
            f"/admin/reports/{cid}/trustcheck/submit",
            data={
                "resolution_image": (make_test_image_bytes("JPEG", color=(40, 160, 90)), "after.jpg"),
                "resolution_description": "Patched pothole with hot-mix asphalt.",
                "resolution_latitude": "12.97165",
                "resolution_longitude": "77.59462",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert submit_resp.status_code == 200

    with app.app_context():
        report = Report.query.filter_by(complaint_id=cid).first()
        assert report.status == "Awaiting Citizen Confirmation"
        assert report.verification_status == "verified"
        assert report.verification_confidence == 0.92
        assert report.resolved_at is None
        assert report.resolution_image_filename is not None

        attempt = report.latest_verification
        assert attempt is not None
        assert attempt.attempt_number == 1
        assert attempt.ai_verification_status == "verified"

        note = Notification.query.filter_by(user_id=citizen_user["id"], report_id=report.id).first()
        assert note is not None

    # Duplicate submission while Awaiting Citizen Confirmation must be blocked
    dup_resp = client.post(
        f"/admin/reports/{cid}/trustcheck/submit",
        data={
            "resolution_image": (make_test_image_bytes("PNG"), "dup.png"),
            "resolution_description": "Duplicate attempt",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert dup_resp.status_code == 200
    with app.app_context():
        assert Report.query.filter_by(complaint_id=cid).first().verification_attempts.count() == 1

    # Different citizen must be blocked (403) from confirming someone else's report
    client.get("/logout")
    _login(client, second_citizen["email"], second_citizen["password"])
    unauth_confirm = client.post(
        f"/issues/{cid}/confirm-resolution",
        data={"decision": "confirm"},
    )
    assert unauth_confirm.status_code == 403

    # Original citizen confirms "Yes, Issue Resolved"
    client.get("/logout")
    _login(client, citizen_user["email"], citizen_user["password"])
    confirm_resp = client.post(
        f"/issues/{cid}/confirm-resolution",
        data={"decision": "confirm", "feedback": "Road is smooth now, thank you!"},
        follow_redirects=True,
    )
    assert confirm_resp.status_code == 200

    with app.app_context():
        report = Report.query.filter_by(complaint_id=cid).first()
        assert report.status == "Resolved"
        assert report.resolved_at is not None
        assert report.citizen_confirmation_status == "confirmed"
        assert report.latest_verification.citizen_decision == "confirmed"


def test_trustcheck_not_verified_retry_and_preserves_history(client, app, citizen_user, admin_user):
    cid = _create_pothole_report(client, app, citizen_user)
    _login(client, admin_user["email"], admin_user["password"])
    app.config["GEMINI_API_KEY"] = "test-key"

    not_verified_env = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "verification_status": "not_verified",
                                    "confidence": 0.88,
                                    "same_location": True,
                                    "issue_resolved": False,
                                    "visual_evidence": "Water-filled depression still visible.",
                                    "remaining_problems": ["Pothole rim still broken"],
                                    "reason": "The original pothole has not been adequately filled.",
                                    "recommendation": "Dispatch crew for proper resurfacing.",
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    with patch("services.trustcheck_verifier._call_gemini_api", return_value=not_verified_env):
        client.post(
            f"/admin/reports/{cid}/trustcheck/submit",
            data={
                "resolution_image": (make_test_image_bytes("PNG"), "attempt1.png"),
                "resolution_description": "Attempt 1 cold patch",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

    with app.app_context():
        report = Report.query.filter_by(complaint_id=cid).first()
        assert report.status == "Verification Failed"
        assert report.verification_status == "not_verified"
        assert report.verification_attempts.count() == 1

    # Admin uploads Attempt #2 after real repair -> verified
    verified_env = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "verification_status": "verified",
                                    "confidence": 0.94,
                                    "same_location": True,
                                    "issue_resolved": True,
                                    "visual_evidence": "Road fully paved.",
                                    "remaining_problems": [],
                                    "reason": "Repaired cleanly.",
                                    "recommendation": "Proceed to citizen confirmation.",
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    with patch("services.trustcheck_verifier._call_gemini_api", return_value=verified_env):
        client.post(
            f"/admin/reports/{cid}/trustcheck/submit",
            data={
                "resolution_image": (make_test_image_bytes("PNG"), "attempt2.png"),
                "resolution_description": "Attempt 2 full asphalt patch",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

    with app.app_context():
        report = Report.query.filter_by(complaint_id=cid).first()
        assert report.status == "Awaiting Citizen Confirmation"
        attempts = report.verification_attempts.order_by(VerificationAttempt.attempt_number.asc()).all()
        assert len(attempts) == 2
        assert attempts[0].ai_verification_status == "not_verified"
        assert attempts[1].ai_verification_status == "verified"


def test_trustcheck_uncertain_manual_review_and_citizen_reopen(
    client, app, citizen_user, admin_user
):
    cid = _create_pothole_report(client, app, citizen_user)
    _login(client, admin_user["email"], admin_user["password"])

    # No API key -> uncertain -> Manual Review Required
    app.config["GEMINI_API_KEY"] = ""
    client.post(
        f"/admin/reports/{cid}/trustcheck/submit",
        data={
            "resolution_image": (make_test_image_bytes("PNG"), "uncertain.png"),
            "resolution_description": "Repaired road surface",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    with app.app_context():
        report = Report.query.filter_by(complaint_id=cid).first()
        assert report.status == "Manual Review Required"

    # Manual review without reason must be blocked
    no_reason = client.post(
        f"/admin/reports/{cid}/trustcheck/review",
        data={"decision": "approve", "review_notes": "ok"},
        follow_redirects=True,
    )
    assert no_reason.status_code == 200
    with app.app_context():
        assert Report.query.filter_by(complaint_id=cid).first().status == "Manual Review Required"

    # Manual review with logged explanation approves to Awaiting Citizen Confirmation
    with_reason = client.post(
        f"/admin/reports/{cid}/trustcheck/review",
        data={
            "decision": "approve",
            "review_notes": "Inspected street photo and field log; asphalt repair confirmed.",
        },
        follow_redirects=True,
    )
    assert with_reason.status_code == 200
    with app.app_context():
        report = Report.query.filter_by(complaint_id=cid).first()
        assert report.status == "Awaiting Citizen Confirmation"
        assert report.admin_reviewer_id == admin_user["id"]
        assert report.admin_review_decision == "approved"
        assert report.latest_verification.admin_decision == "approved"

    # Citizen clicks "No, Issue Still Exists" with reason and optional photo
    client.get("/logout")
    _login(client, citizen_user["email"], citizen_user["password"])
    reopen_resp = client.post(
        f"/issues/{cid}/confirm-resolution",
        data={
            "decision": "reopen",
            "feedback": "Patch sank again after rain, pothole still exists.",
            "image": (make_test_image_bytes("PNG", color=(120, 40, 40)), "reopen.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert reopen_resp.status_code == 200

    with app.app_context():
        report = Report.query.filter_by(complaint_id=cid).first()
        assert report.status == "Reopened"
        assert report.citizen_confirmation_status == "reopened"
        assert report.resolved_at is None
        attempt = report.latest_verification
        assert attempt.citizen_decision == "reopened"
        assert attempt.citizen_reopen_image_filename is not None
        assert attempt.resolution_image_filename is not None  # preserved!

        admin_note = Notification.query.filter_by(
            user_id=admin_user["id"], report_id=report.id
        ).first()
        assert admin_note is not None

        # Verify citizen reopen photo and resolution photo are served securely
        resp_res = client.get(f"/uploads/{attempt.resolution_image_filename}")
        resp_reopen = client.get(f"/uploads/{attempt.citizen_reopen_image_filename}")
        assert resp_res.status_code == 200
        assert resp_reopen.status_code == 200


def test_trustcheck_admin_dashboard_rbac_and_detail_page(client, app, citizen_user, admin_user):
    cid = _create_pothole_report(client, app, citizen_user)

    # Citizen cannot access TrustCheck admin routes
    _login(client, citizen_user["email"], citizen_user["password"])
    assert client.get("/admin/trustcheck").status_code == 403
    assert client.get(f"/admin/trustcheck/{cid}").status_code == 403

    # Admin can inspect TrustCheck queue and detail page
    client.get("/logout")
    _login(client, admin_user["email"], admin_user["password"])
    assert client.get("/admin/trustcheck").status_code == 200
    detail = client.get(f"/admin/trustcheck/{cid}")
    assert detail.status_code == 200
    assert cid.encode() in detail.data
