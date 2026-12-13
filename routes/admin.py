"""Administrator routes protected by strict role-based access control."""

from __future__ import annotations

import json
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user

from models import DuplicateFlag, Notification, Report, ReportHistory, VerificationAttempt, db
from models.user import utc_now
from routes.utils import validate_and_save_image
from services.analytics import compute_platform_analytics
from services.priority_engine import (
    compute_priority_recommendation,
    refresh_report_priority,
)
from services.trustcheck_verifier import verify_resolution_with_gemini

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.before_request
def enforce_admin_access():
    """Block unauthenticated users and ordinary citizens from all admin routes."""
    if not current_user.is_authenticated:
        return redirect(url_for("auth.login", next=request.url))
    if not current_user.is_admin:
        abort(403)


@admin_bp.route("/dashboard")
def dashboard():
    """Administrator overview dashboard with live stats, charts, and duplicates."""
    analytics = compute_platform_analytics(include_demo=True)
    recent_reports = Report.query.order_by(Report.created_at.desc()).limit(8).all()
    duplicate_flags = (
        DuplicateFlag.query.filter_by(status="flagged")
        .order_by(DuplicateFlag.created_at.desc())
        .limit(6)
        .all()
    )
    trustcheck_notifications = (
        Notification.query.filter_by(user_id=current_user.id)
        .order_by(Notification.created_at.desc())
        .limit(5)
        .all()
    )
    return render_template(
        "admin_dashboard.html",
        analytics=analytics,
        recent_reports=recent_reports,
        duplicate_flags=duplicate_flags,
        trustcheck_notifications=trustcheck_notifications,
    )


@admin_bp.route("/reports")
def reports_list():
    """Filterable administration view of all reported civic issues."""
    category = (request.args.get("category") or "").strip()
    status = (request.args.get("status") or "").strip()
    priority = (request.args.get("priority") or "").strip()
    duplicates_only = request.args.get("duplicates") == "1"
    search = (request.args.get("q") or "").strip()

    query = Report.query
    if category in current_app.config["ISSUE_CATEGORIES"]:
        query = query.filter(Report.category == category)
    if status in current_app.config["REPORT_STATUSES"]:
        query = query.filter(Report.status == status)
    if priority in {"High", "Medium", "Low"}:
        query = query.filter(Report.priority == priority)
    if duplicates_only:
        flagged_ids = db.session.query(DuplicateFlag.new_report_id).filter_by(
            status="flagged"
        )
        query = query.filter(Report.id.in_(flagged_ids))
    if search:
        like_term = f"%{search}%"
        query = query.filter(
            db.or_(
                Report.complaint_id.ilike(like_term),
                Report.title.ilike(like_term),
                Report.location_text.ilike(like_term),
            )
        )

    reports = query.order_by(Report.created_at.desc()).all()
    flagged_map = {
        flag.new_report_id
        for flag in DuplicateFlag.query.filter_by(status="flagged").all()
    }

    return render_template(
        "admin_reports.html",
        reports=reports,
        flagged_report_ids=flagged_map,
        categories=current_app.config["ISSUE_CATEGORIES"],
        statuses=current_app.config["REPORT_STATUSES"],
        selected_category=category,
        selected_status=status,
        selected_priority=priority,
        duplicates_only=duplicates_only,
        search_query=search,
    )


@admin_bp.route("/reports/<complaint_id>")
def report_detail(complaint_id: str):
    """Detailed admin review view for a single civic issue report."""
    report = Report.query.filter_by(complaint_id=complaint_id).first_or_404()
    history = report.history.order_by(ReportHistory.changed_at.desc()).all()
    duplicate_flags = report.duplicate_flags_as_new.all()
    matched_by = report.duplicate_flags_as_existing.all()
    verification_attempts = report.verification_attempts.order_by(
        VerificationAttempt.attempt_number.desc()
    ).all()

    priority_rec = compute_priority_recommendation(
        category=report.category,
        support_count=report.support_count,
        created_at=report.created_at,
        admin_severity=report.admin_severity,
        config=current_app.config["PRIORITY_CONFIG"],
    )

    editable_statuses = [
        s
        for s in current_app.config["REPORT_STATUSES"]
        if s not in {"Resolved", "Awaiting Citizen Confirmation", "Pending Verification"}
    ]

    return render_template(
        "admin_report_detail.html",
        report=report,
        history=history,
        duplicate_flags=duplicate_flags,
        matched_by=matched_by,
        verification_attempts=verification_attempts,
        priority_rec=priority_rec,
        categories=current_app.config["ISSUE_CATEGORIES"],
        statuses=editable_statuses,
    )


@admin_bp.route("/reports/<complaint_id>/update", methods=["POST"])
def update_report(complaint_id: str):
    """Update status, severity, category verification, priority, and resolution notes."""
    report = Report.query.filter_by(complaint_id=complaint_id).first_or_404()

    new_status = (request.form.get("status") or "").strip()
    new_category = (request.form.get("category") or report.category).strip()
    admin_severity = (request.form.get("admin_severity") or report.admin_severity).strip().lower()
    priority_mode = (request.form.get("priority_mode") or "auto").strip()
    override_priority = (request.form.get("priority") or report.priority).strip()
    notes = (request.form.get("notes") or "").strip()

    if new_status not in current_app.config["REPORT_STATUSES"]:
        flash("Invalid complaint status selected.", "danger")
        return redirect(url_for("admin.report_detail", complaint_id=complaint_id))

    if new_status == "Resolved" and report.status != "Resolved":
        flash(
            "Direct marking as 'Resolved' is blocked by TrustCheck. Upload an after-repair photograph via the TrustCheck Resolution Evidence panel.",
            "warning",
        )
        return redirect(url_for("admin.report_detail", complaint_id=complaint_id))

    if new_status in {"Awaiting Citizen Confirmation", "Pending Verification"} and report.status != new_status:
        flash(
            "Verification statuses are managed automatically by CivicLens TrustCheck after uploading evidence.",
            "warning",
        )
        return redirect(url_for("admin.report_detail", complaint_id=complaint_id))

    if new_category not in current_app.config["ISSUE_CATEGORIES"]:
        flash("Invalid category selected.", "danger")
        return redirect(url_for("admin.report_detail", complaint_id=complaint_id))

    if admin_severity not in {"low", "medium", "high"}:
        admin_severity = "medium"

    old_status = report.status
    report.status = new_status
    report.category = new_category
    report.admin_severity = admin_severity

    if new_status == "Resolved" and report.resolved_at is None:
        report.resolved_at = utc_now()
    elif new_status != "Resolved":
        report.resolved_at = None

    if priority_mode == "override" and override_priority in {"High", "Medium", "Low"}:
        report.priority_overridden = True
        report.priority = override_priority
        report.priority_reason = (
            f"Manually overridden to {override_priority} by administrator {current_user.name}."
        )
    else:
        report.priority_overridden = False
        refresh_report_priority(report, current_app.config["PRIORITY_CONFIG"])

    note_text = notes or f"Status updated from {old_status} to {new_status}."
    history_entry = ReportHistory(
        report_id=report.id,
        admin_id=current_user.id,
        old_status=old_status,
        new_status=new_status,
        notes=note_text,
    )
    db.session.add(history_entry)
    db.session.commit()

    flash(
        f"Updated {report.complaint_id} to '{new_status}' (Priority: {report.priority}).",
        "success",
    )
    return redirect(url_for("admin.report_detail", complaint_id=complaint_id))


@admin_bp.route("/duplicates/<int:flag_id>/resolve", methods=["POST"])
def resolve_duplicate_flag(flag_id: int):
    """Allow an administrator to confirm or dismiss a potential duplicate flag."""
    flag = db.session.get(DuplicateFlag, flag_id)
    if flag is None:
        abort(404)

    action = (request.form.get("action") or "").strip()
    if action == "dismiss":
        flag.status = "dismissed"
        flash("Duplicate flag dismissed.", "info")
    elif action == "confirm":
        flag.status = "confirmed"
        flash("Marked as confirmed duplicate reference.", "success")
    db.session.commit()
    return redirect(request.referrer or url_for("admin.dashboard"))


@admin_bp.route("/map")
def admin_map():
    """Full administrative interactive map with status, category, and priority filters."""
    return render_template(
        "admin_map.html",
        categories=current_app.config["ISSUE_CATEGORIES"],
        statuses=current_app.config["REPORT_STATUSES"],
    )


def _parse_optional_coord(raw_val: str | None) -> float | None:
    try:
        val = (raw_val or "").strip()
        if not val:
            return None
        return float(val)
    except ValueError:
        return None


@admin_bp.route("/trustcheck")
def trustcheck_dashboard():
    """Dedicated TrustCheck verification queue and analytics console."""
    filter_key = (request.args.get("filter") or "all").strip().lower()
    search = (request.args.get("q") or "").strip()

    analytics = compute_platform_analytics(include_demo=True)
    tc_counts = analytics["trustcheck"]

    trustcheck_statuses = [
        "Pending Verification",
        "Awaiting Citizen Confirmation",
        "Verification Failed",
        "Manual Review Required",
        "Reopened",
    ]
    query = Report.query

    if filter_key == "pending_verification":
        query = query.filter(Report.status == "Pending Verification")
    elif filter_key == "verified_by_ai":
        query = query.filter(Report.verification_status == "verified")
    elif filter_key == "verification_failed":
        query = query.filter(Report.status == "Verification Failed")
    elif filter_key == "manual_review_required":
        query = query.filter(Report.status == "Manual Review Required")
    elif filter_key == "awaiting_confirmation":
        query = query.filter(Report.status == "Awaiting Citizen Confirmation")
    elif filter_key == "reopened":
        query = query.filter(Report.status == "Reopened")
    else:
        query = query.filter(
            db.or_(
                Report.status.in_(trustcheck_statuses),
                Report.verification_status.isnot(None),
            )
        )

    if search:
        like_term = f"%{search}%"
        query = query.filter(
            db.or_(
                Report.complaint_id.ilike(like_term),
                Report.title.ilike(like_term),
                Report.location_text.ilike(like_term),
            )
        )

    reports = query.order_by(Report.updated_at.desc()).all()
    notifications = (
        Notification.query.filter_by(user_id=current_user.id)
        .order_by(Notification.created_at.desc())
        .limit(6)
        .all()
    )

    return render_template(
        "admin_trustcheck.html",
        reports=reports,
        tc_counts=tc_counts,
        selected_filter=filter_key,
        search_query=search,
        notifications=notifications,
    )


@admin_bp.route("/trustcheck/<complaint_id>")
def trustcheck_detail(complaint_id: str):
    """Dedicated TrustCheck verification detail & evidence comparison view."""
    report = Report.query.filter_by(complaint_id=complaint_id).first_or_404()
    attempts = report.verification_attempts.order_by(
        VerificationAttempt.attempt_number.desc()
    ).all()
    latest_attempt = attempts[0] if attempts else None
    history = report.history.order_by(ReportHistory.changed_at.desc()).all()

    return render_template(
        "admin_trustcheck_detail.html",
        report=report,
        attempts=attempts,
        latest_attempt=latest_attempt,
        history=history,
        gemini_configured=bool(current_app.config.get("GEMINI_API_KEY")),
    )


@admin_bp.route("/reports/<complaint_id>/trustcheck/submit", methods=["POST"])
def trustcheck_submit(complaint_id: str):
    """Upload resolution evidence, set Pending Verification, and run Gemini Vision verification."""
    report = Report.query.filter_by(complaint_id=complaint_id).first_or_404()

    if report.status in {"Pending Verification", "Awaiting Citizen Confirmation", "Resolved"}:
        flash(
            f"Verification submission blocked: {report.complaint_id} is currently '{report.status}'.",
            "warning",
        )
        return redirect(url_for("admin.trustcheck_detail", complaint_id=complaint_id))

    if report.status == "Rejected":
        flash("Rejected complaints cannot undergo resolution verification.", "danger")
        return redirect(url_for("admin.report_detail", complaint_id=complaint_id))

    res_file = request.files.get("resolution_image")
    saved_filename, img_err = validate_and_save_image(
        res_file, current_app.config["UPLOAD_FOLDER"]
    )
    if img_err or not saved_filename:
        flash(img_err or "Please upload a valid after-repair photograph (JPG or PNG).", "danger")
        return redirect(request.referrer or url_for("admin.trustcheck_detail", complaint_id=complaint_id))

    res_desc = (request.form.get("resolution_description") or "").strip()
    res_lat = _parse_optional_coord(request.form.get("resolution_latitude"))
    res_lng = _parse_optional_coord(request.form.get("resolution_longitude"))
    if res_lat is not None and not (-90.0 <= res_lat <= 90.0):
        res_lat = None
    if res_lng is not None and not (-180.0 <= res_lng <= 180.0):
        res_lng = None

    now = utc_now()
    old_status = report.status
    prev_attempt = report.latest_verification
    next_attempt_num = (prev_attempt.attempt_number + 1) if prev_attempt else 1

    attempt = VerificationAttempt(
        report_id=report.id,
        attempt_number=next_attempt_num,
        submitted_by_admin_id=current_user.id,
        resolution_image_filename=saved_filename,
        resolution_description=res_desc,
        resolution_latitude=res_lat,
        resolution_longitude=res_lng,
        submitted_at=now,
        ai_verification_status="pending",
    )
    report.status = "Pending Verification"
    report.resolved_at = None
    report.resolution_image_filename = saved_filename
    report.resolution_description = res_desc
    report.resolution_latitude = res_lat
    report.resolution_longitude = res_lng
    report.resolution_submitted_at = now
    report.verification_status = "pending"
    report.citizen_confirmation_status = None
    report.admin_review_decision = None
    report.admin_review_notes = ""

    db.session.add(attempt)
    db.session.add(
        ReportHistory(
            report_id=report.id,
            admin_id=current_user.id,
            old_status=old_status,
            new_status="Pending Verification",
            notes=f"TrustCheck evidence uploaded (Attempt #{next_attempt_num}). {res_desc}".strip(),
        )
    )
    db.session.commit()

    # Step 3: Run Gemini Vision API verification
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    result = verify_resolution_with_gemini(
        original_image_path=upload_dir / report.image_filename,
        resolution_image_path=upload_dir / saved_filename,
        issue_title=report.title,
        issue_description=report.description,
        category=report.category,
        location_text=report.location_text,
        resolution_description=res_desc,
        original_coords=(report.latitude, report.longitude),
        resolution_coords=(res_lat, res_lng),
        api_key=current_app.config.get("GEMINI_API_KEY", ""),
        model_name=current_app.config.get("GEMINI_VISION_MODEL", "gemini-2.5-flash"),
        timeout_seconds=int(current_app.config.get("GEMINI_API_TIMEOUT_SECONDS", 30)),
    )

    analyzed_at = utc_now()
    attempt.ai_verification_status = result.verification_status
    attempt.ai_confidence = result.confidence
    attempt.ai_same_location = result.same_location
    attempt.ai_issue_resolved = result.issue_resolved
    attempt.ai_visual_evidence = result.visual_evidence
    attempt.ai_remaining_problems = json.dumps(result.remaining_problems)
    attempt.ai_reason = result.reason
    attempt.ai_recommendation = result.recommendation
    attempt.ai_raw_response = result.raw_response[:4000] if result.raw_response else ""
    attempt.ai_model_name = result.model_name
    attempt.ai_error = result.error
    attempt.analyzed_at = analyzed_at

    report.verification_status = result.verification_status
    report.verification_confidence = result.confidence
    report.verification_result_json = json.dumps(result.to_dict())
    report.verified_at = analyzed_at

    if result.verification_status == "verified":
        report.status = "Awaiting Citizen Confirmation"
        report.citizen_confirmation_status = "pending"
        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=current_user.id,
                old_status="Pending Verification",
                new_status="Awaiting Citizen Confirmation",
                notes=(
                    f"TrustCheck AI verified repair ({int(round(result.confidence * 100))}% confidence): "
                    f"{result.reason}"
                ),
            )
        )
        db.session.add(
            Notification(
                user_id=report.user_id,
                report_id=report.id,
                title=f"Action Needed: Confirm Resolution for {report.complaint_id}",
                message=(
                    f"Repair evidence for \"{report.title}\" passed TrustCheck AI verification. "
                    "Please review the before-and-after photos and confirm if it is resolved."
                ),
                link_url=url_for("citizen.issue_details", complaint_id=report.complaint_id),
            )
        )
        flash_msg = (
            f"TrustCheck verified the repair ({int(round(result.confidence * 100))}% confidence). "
            "Moved to 'Awaiting Citizen Confirmation' and notified the reporting citizen."
        )
        flash_cat = "success"
    elif result.verification_status == "not_verified":
        report.status = "Verification Failed"
        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=current_user.id,
                old_status="Pending Verification",
                new_status="Verification Failed",
                notes=f"TrustCheck AI flagged Verification Failed: {result.reason}",
            )
        )
        flash_msg = (
            f"TrustCheck could not verify resolution ('Verification Failed'): {result.reason}"
        )
        flash_cat = "danger"
    else:
        report.status = "Manual Review Required"
        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=current_user.id,
                old_status="Pending Verification",
                new_status="Manual Review Required",
                notes=f"TrustCheck AI marked verification Uncertain: {result.reason}",
            )
        )
        flash_msg = (
            f"TrustCheck marked verification Uncertain — moved to 'Manual Review Required': {result.reason}"
        )
        flash_cat = "warning"

    db.session.commit()
    flash(flash_msg, flash_cat)
    return redirect(url_for("admin.trustcheck_detail", complaint_id=complaint_id))


@admin_bp.route("/reports/<complaint_id>/trustcheck/review", methods=["POST"])
def trustcheck_review(complaint_id: str):
    """Allow an authorized administrator to approve, reject, or request new evidence with a logged reason."""
    report = Report.query.filter_by(complaint_id=complaint_id).first_or_404()
    decision = (request.form.get("decision") or "").strip().lower()
    review_notes = (request.form.get("review_notes") or "").strip()

    if decision not in {"approve", "reject", "request_evidence"}:
        flash("Invalid manual review action.", "danger")
        return redirect(url_for("admin.trustcheck_detail", complaint_id=complaint_id))

    if len(review_notes) < 5:
        flash(
            "An explanation (at least 5 characters) is required for any TrustCheck manual review or override.",
            "danger",
        )
        return redirect(url_for("admin.trustcheck_detail", complaint_id=complaint_id))

    latest_attempt = report.latest_verification
    if latest_attempt is None:
        flash("No resolution evidence attempt exists to review. Upload resolution evidence first.", "warning")
        return redirect(url_for("admin.trustcheck_detail", complaint_id=complaint_id))

    now = utc_now()
    old_status = report.status

    report.admin_reviewer_id = current_user.id
    report.admin_review_notes = review_notes
    report.admin_reviewed_at = now
    latest_attempt.admin_reviewer_id = current_user.id
    latest_attempt.admin_override_notes = review_notes
    latest_attempt.admin_reviewed_at = now

    if decision == "approve":
        report.admin_review_decision = "approved"
        latest_attempt.admin_decision = "approved"
        report.status = "Awaiting Citizen Confirmation"
        report.citizen_confirmation_status = "pending"
        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=current_user.id,
                old_status=old_status,
                new_status="Awaiting Citizen Confirmation",
                notes=(
                    f"Manual TrustCheck approval by {current_user.name} "
                    f"(AI was '{latest_attempt.ai_verification_status}'): {review_notes}"
                ),
            )
        )
        db.session.add(
            Notification(
                user_id=report.user_id,
                report_id=report.id,
                title=f"Action Needed: Confirm Resolution for {report.complaint_id}",
                message=(
                    f"An administrator reviewed repair evidence for \"{report.title}\". "
                    "Please inspect the before-and-after photos and confirm whether it is resolved."
                ),
                link_url=url_for("citizen.issue_details", complaint_id=report.complaint_id),
            )
        )
        flash("Manual review approved. Report sent to Citizen Confirmation.", "success")
    elif decision == "reject":
        report.admin_review_decision = "rejected"
        latest_attempt.admin_decision = "rejected"
        report.status = "Verification Failed"
        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=current_user.id,
                old_status=old_status,
                new_status="Verification Failed",
                notes=f"Resolution evidence rejected by {current_user.name}: {review_notes}",
            )
        )
        flash("Resolution evidence rejected. Complaint remains open for further repair.", "danger")
    else:
        report.admin_review_decision = "requested_evidence"
        latest_attempt.admin_decision = "requested_evidence"
        report.status = "Verification Failed"
        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=current_user.id,
                old_status=old_status,
                new_status="Verification Failed",
                notes=f"Additional evidence requested by {current_user.name}: {review_notes}",
            )
        )
        flash("Requested additional resolution evidence. Complaint remains open.", "info")

    db.session.commit()
    return redirect(url_for("admin.trustcheck_detail", complaint_id=complaint_id))
