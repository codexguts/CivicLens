"""Automated tests for the CivicLens local AI assistant chatbot."""

from __future__ import annotations

from models import Report, ReportHistory, db
from tests.test_civiclens import login_as


def test_chatbot_platform_stats_and_guidance(client):
    resp = client.post("/api/chat", json={"message": "Show me platform statistics"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert "Live SQLite Snapshot" in data["reply"]
    assert isinstance(data["links"], list)

    guide = client.post("/api/chat", json={"message": "My street has a burst water pipe leaking"})
    assert guide.status_code == 200
    assert "Water Leakage" in guide.get_json()["reply"]


def test_chatbot_complaint_lookup_and_rejected_privacy(client, app, citizen_user, admin_user):
    with app.app_context():
        rep_ok = Report(
            complaint_id="CL-20261206-AA11BB",
            user_id=citizen_user["id"],
            title="Pothole near Central Library",
            description="Deep pothole outside main library gate.",
            category="Pothole / Road Damage",
            image_filename="dummy.png",
            location_text="Central Library",
            latitude=12.9716,
            longitude=77.5946,
            status="In Progress",
            priority="High",
            priority_reason="High priority test",
        )
        rep_rej = Report(
            complaint_id="CL-20261206-CC22DD",
            user_id=citizen_user["id"],
            title="Rejected test report",
            description="Invalid submission rejected by admin.",
            category="Other Infrastructure Problems",
            image_filename="dummy2.png",
            location_text="Unknown",
            latitude=12.9716,
            longitude=77.5946,
            status="Rejected",
            priority="Low",
            priority_reason="Low",
        )
        db.session.add_all([rep_ok, rep_rej])
        db.session.flush()
        db.session.add(
            ReportHistory(
                report_id=rep_ok.id,
                admin_id=admin_user["id"],
                old_status="Pending",
                new_status="In Progress",
                notes="Road crew dispatched.",
            )
        )
        db.session.commit()

    # Public user can look up active complaint ID
    ok_resp = client.post("/api/chat", json={"message": "check CL-20261206-AA11BB"})
    assert ok_resp.status_code == 200
    ok_data = ok_resp.get_json()
    assert "Pothole near Central Library" in ok_data["reply"]
    assert "In Progress" in ok_data["reply"]
    assert "Road crew dispatched." in ok_data["reply"]

    # Public user cannot inspect Rejected complaint details via chatbot
    rej_resp = client.post("/api/chat", json={"message": "status of CL-20261206-CC22DD"})
    assert rej_resp.status_code == 200
    assert "not publicly visible" in rej_resp.get_json()["reply"]

    # Citizen personal reports lookup
    login_as(client, citizen_user["email"], citizen_user["password"])
    my_resp = client.post("/api/chat", json={"message": "show my reports"})
    assert my_resp.status_code == 200
    assert "2 report(s)" in my_resp.get_json()["reply"]

    # Citizen blocked from admin queue insight
    adm_blocked = client.post("/api/chat", json={"message": "admin pending queue duplicate flags"})
    assert adm_blocked.status_code == 200
    assert "restricted to administrator" in adm_blocked.get_json()["reply"]


def test_chatbot_validation_and_widget_present(client):
    empty_resp = client.post("/api/chat", json={"message": "   "})
    assert empty_resp.status_code == 400

    home = client.get("/")
    assert home.status_code == 200
    assert b'id="clChatToggle"' in home.data
    assert b'id="clChatWindow"' in home.data
