"""Citizen and public routes for CivicLens."""

from __future__ import annotations

from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from flask_login import current_user, login_required
from sqlalchemy.exc import IntegrityError

from models import (
    DuplicateFlag,
    Notification,
    Report,
    ReportHistory,
    Support,
    User,
    VerificationAttempt,
    db,
)
from models.user import utc_now
from routes.utils import cleanup_orphaned_uploads, validate_and_save_image
from services.analytics import compute_platform_analytics
from services.duplicate_detector import find_potential_duplicates
from services.priority_engine import (
    compute_priority_recommendation,
    refresh_report_priority,
)

citizen_bp = Blueprint("citizen", __name__)


def _parse_coordinates(lat_raw: str | None, lng_raw: str | None):
    """Parse and validate WGS84 latitude/longitude strings."""
    try:
        lat = float((lat_raw or "").strip())
        lng = float((lng_raw or "").strip())
    except ValueError:
        return None, None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None, None
    return lat, lng


@citizen_bp.route("/")
def index():
    """Public landing page with live DB stats, recent issues, and map preview."""
    analytics = compute_platform_analytics(include_demo=True)
    recent_reports = (
        Report.query.filter(Report.status != "Rejected")
        .order_by(Report.created_at.desc())
        .limit(6)
        .all()
    )
    return render_template(
        "index.html",
        analytics=analytics,
        recent_reports=recent_reports,
    )


@citizen_bp.route("/explore")
def explore():
    """Public issue explorer with interactive map and category/status filters."""
    category = (request.args.get("category") or "").strip()
    status = (request.args.get("status") or "").strip()
    search = (request.args.get("q") or "").strip()

    query = Report.query.filter(Report.status != "Rejected")
    if category in current_app.config["ISSUE_CATEGORIES"]:
        query = query.filter(Report.category == category)
    if status in current_app.config["REPORT_STATUSES"] and status != "Rejected":
        query = query.filter(Report.status == status)
    if search:
        like_term = f"%{search}%"
        query = query.filter(
            db.or_(
                Report.title.ilike(like_term),
                Report.description.ilike(like_term),
                Report.location_text.ilike(like_term),
                Report.complaint_id.ilike(like_term),
            )
        )

    reports = query.order_by(Report.created_at.desc()).limit(50).all()
    return render_template(
        "explore.html",
        reports=reports,
        categories=current_app.config["ISSUE_CATEGORIES"],
        statuses=[s for s in current_app.config["REPORT_STATUSES"] if s != "Rejected"],
        selected_category=category,
        selected_status=status,
        search_query=search,
    )


@citizen_bp.route("/dashboard")
@login_required
def dashboard():
    """Personalized citizen dashboard with personal stats, feedback, and nearby map."""
    if current_user.is_admin:
        return redirect(url_for("admin.dashboard"))

    my_reports = (
        Report.query.filter_by(user_id=current_user.id)
        .order_by(Report.created_at.desc())
        .all()
    )

    total_submitted = len(my_reports)
    in_progress_count = sum(
        1
        for r in my_reports
        if r.status
        in {
            "Pending",
            "Under Review",
            "In Progress",
            "Pending Verification",
            "Awaiting Citizen Confirmation",
            "Verification Failed",
            "Manual Review Required",
            "Reopened",
        }
    )
    resolved_count = sum(1 for r in my_reports if r.status == "Resolved")
    awaiting_confirmation_reports = [
        r for r in my_reports if r.status == "Awaiting Citizen Confirmation"
    ]
    notifications = (
        Notification.query.filter_by(user_id=current_user.id)
        .order_by(Notification.created_at.desc())
        .limit(6)
        .all()
    )

    # Recent status updates / admin feedback on the citizen's reports
    my_report_ids = [r.id for r in my_reports]
    recent_updates = []
    if my_report_ids:
        recent_updates = (
            ReportHistory.query.filter(ReportHistory.report_id.in_(my_report_ids))
            .order_by(ReportHistory.changed_at.desc())
            .limit(8)
            .all()
        )

    return render_template(
        "citizen_dashboard.html",
        my_reports=my_reports[:5],
        total_submitted=total_submitted,
        in_progress_count=in_progress_count,
        resolved_count=resolved_count,
        recent_updates=recent_updates,
        awaiting_confirmation_reports=awaiting_confirmation_reports,
        notifications=notifications,
    )


@citizen_bp.route("/report", methods=["GET", "POST"])
@login_required
def report_issue():
    """Submit a new civic issue report with AI classification and duplicate detection."""
    categories = current_app.config["ISSUE_CATEGORIES"]
    classifier = current_app.extensions["image_classifier"]

    form_data = {
        "title": "",
        "description": "",
        "category": "",
        "location_text": "",
        "latitude": "",
        "longitude": "",
    }
    duplicate_matches = []
    ai_result = None
    staged_filename = None

    if request.method == "GET":
        referenced = {row[0] for row in db.session.query(Report.image_filename).all()}
        referenced.update(
            row[0]
            for row in db.session.query(Report.resolution_image_filename).all()
            if row[0]
        )
        referenced.update(
            row[0]
            for row in db.session.query(VerificationAttempt.resolution_image_filename).all()
            if row[0]
        )
        referenced.update(
            row[0]
            for row in db.session.query(VerificationAttempt.citizen_reopen_image_filename).all()
            if row[0]
        )
        if session.get("staged_upload"):
            referenced.add(session["staged_upload"])
        cleanup_orphaned_uploads(current_app.config["UPLOAD_FOLDER"], referenced)

    if request.method == "POST":
        title = (request.form.get("title") or "").strip()
        description = (request.form.get("description") or "").strip()
        category = (request.form.get("category") or "").strip()
        location_text = (request.form.get("location_text") or "").strip()
        lat_raw = request.form.get("latitude")
        lng_raw = request.form.get("longitude")
        confirm_override = request.form.get("confirm_duplicate_override") == "1"

        form_data = {
            "title": title,
            "description": description,
            "category": category,
            "location_text": location_text,
            "latitude": (lat_raw or "").strip(),
            "longitude": (lng_raw or "").strip(),
        }

        errors = []
        if len(title) < 5 or len(title) > 160:
            errors.append("Issue title must be between 5 and 160 characters.")
        if len(description) < 10:
            errors.append("Please provide a detailed description (at least 10 characters).")
        if category not in categories:
            errors.append("Please select a valid issue category.")

        lat, lng = _parse_coordinates(lat_raw, lng_raw)
        if lat is None or lng is None:
            errors.append(
                "Please select the issue location on the map or use your current location."
            )

        uploaded_file = request.files.get("image")
        saved_filename = None
        if uploaded_file and uploaded_file.filename:
            saved_filename, img_error = validate_and_save_image(
                uploaded_file, current_app.config["UPLOAD_FOLDER"]
            )
            if img_error:
                errors.append(img_error)
            else:
                prev_staged = session.get("staged_upload")
                if prev_staged and prev_staged != saved_filename:
                    is_used = Report.query.filter_by(image_filename=prev_staged).first() is not None
                    if not is_used:
                        (Path(current_app.config["UPLOAD_FOLDER"]) / Path(prev_staged).name).unlink(missing_ok=True)
                session["staged_upload"] = saved_filename
                staged_filename = saved_filename
        elif request.form.get("use_staged_upload") == "1" and session.get("staged_upload"):
            candidate = Path(current_app.config["UPLOAD_FOLDER"]) / session["staged_upload"]
            if candidate.exists():
                saved_filename = session["staged_upload"]
                staged_filename = saved_filename
            else:
                errors.append("Please upload a photograph of the civic issue (JPG, JPEG, or PNG).")
        else:
            errors.append("Please upload a photograph of the civic issue (JPG, JPEG, or PNG).")

        if errors:
            for err in errors:
                flash(err, "danger")
            return (
                render_template(
                    "report_issue.html",
                    categories=categories,
                    form_data=form_data,
                    classifier_status=classifier.status_summary,
                    duplicate_matches=duplicate_matches,
                    ai_result=ai_result,
                    staged_filename=staged_filename,
                ),
                400,
            )

        # Run AI image classification (returns honest prediction or fallback_manual)
        image_path = Path(current_app.config["UPLOAD_FOLDER"]) / saved_filename
        ai_res = classifier.predict(image_path)
        ai_result = ai_res.to_dict()

        # Run duplicate detection against existing non-rejected reports
        existing_reports = Report.query.filter(Report.status != "Rejected").all()
        duplicate_matches = find_potential_duplicates(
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

        # Let citizen choose whether to support existing report or submit anyway
        if duplicate_matches and not confirm_override:
            flash(
                "Potential duplicate report(s) found nearby. Review the matches below to support an existing report or confirm submitting a new report.",
                "warning",
            )
            return render_template(
                "report_issue.html",
                categories=categories,
                form_data=form_data,
                classifier_status=classifier.status_summary,
                duplicate_matches=duplicate_matches,
                ai_result=ai_result,
                staged_filename=saved_filename,
            )

        complaint_id = Report.generate_complaint_id()
        while Report.query.filter_by(complaint_id=complaint_id).first() is not None:
            complaint_id = Report.generate_complaint_id()

        report = Report(
            complaint_id=complaint_id,
            user_id=current_user.id,
            title=title,
            description=description,
            category=category,
            image_filename=saved_filename,
            location_text=location_text or f"{lat:.5f}, {lng:.5f}",
            latitude=lat,
            longitude=lng,
            status="Pending",
            ai_predicted_category=ai_res.predicted_category,
            ai_confidence=ai_res.confidence,
            ai_status=ai_res.status,
        )
        db.session.add(report)
        db.session.flush()

        # Compute transparent initial priority recommendation
        rec = compute_priority_recommendation(
            category=report.category,
            support_count=0,
            created_at=report.created_at,
            admin_severity="medium",
            config=current_app.config["PRIORITY_CONFIG"],
        )
        report.priority = rec["priority"]
        report.priority_reason = rec["summary"]

        # Record initial audit trail
        history_entry = ReportHistory(
            report_id=report.id,
            admin_id=None,
            old_status="New",
            new_status="Pending",
            notes="Report submitted by citizen and queued for review.",
        )
        db.session.add(history_entry)

        # Log duplicate flags for admin inspection if citizen confirmed submitting anyway
        for match in duplicate_matches:
            flag = DuplicateFlag(
                new_report_id=report.id,
                existing_report_id=match["report_id"],
                similarity_score=match["similarity_score"],
                distance_meters=match["distance_meters"],
                combined_score=match["combined_score"],
                status="flagged",
            )
            db.session.add(flag)

        db.session.commit()
        session.pop("staged_upload", None)

        flash(
            f"Report submitted successfully! Complaint ID: {report.complaint_id}.",
            "success",
        )
        return redirect(url_for("citizen.issue_details", complaint_id=report.complaint_id))

    return render_template(
        "report_issue.html",
        categories=categories,
        form_data=form_data,
        classifier_status=classifier.status_summary,
        duplicate_matches=duplicate_matches,
        ai_result=ai_result,
        staged_filename=staged_filename,
    )


@citizen_bp.route("/my-reports")
@login_required
def my_reports():
    """List all reports submitted by the logged-in citizen."""
    reports = (
        Report.query.filter_by(user_id=current_user.id)
        .order_by(Report.created_at.desc())
        .all()
    )
    return render_template("my_reports.html", reports=reports)


@citizen_bp.route("/issues/<complaint_id>")
def issue_details(complaint_id: str):
    """Display full civic issue details, timeline, AI badge, and support button."""
    report = Report.query.filter_by(complaint_id=complaint_id).first_or_404()

    # Hide rejected reports from general public; allow author and admins
    if report.status == "Rejected":
        if not current_user.is_authenticated or (
            not current_user.is_admin and current_user.id != report.user_id
        ):
            abort(404)

    history = report.history.order_by(ReportHistory.changed_at.desc()).all()
    verification_attempts = report.verification_attempts.order_by(
        VerificationAttempt.attempt_number.desc()
    ).all()
    latest_attempt = verification_attempts[0] if verification_attempts else None
    can_confirm_resolution = bool(
        current_user.is_authenticated
        and (current_user.id == report.user_id or current_user.is_admin)
        and report.status == "Awaiting Citizen Confirmation"
    )
    user_supported = (
        report.is_supported_by(current_user.id)
        if current_user.is_authenticated
        else False
    )
    return render_template(
        "issue_details.html",
        report=report,
        history=history,
        verification_attempts=verification_attempts,
        latest_attempt=latest_attempt,
        can_confirm_resolution=can_confirm_resolution,
        user_supported=user_supported,
    )


@citizen_bp.route("/issues/<complaint_id>/confirm-resolution", methods=["POST"])
@login_required
def confirm_resolution(complaint_id: str):
    """Allow original citizen reporter (or authorized reviewer) to confirm or reopen a verified resolution."""
    report = Report.query.filter_by(complaint_id=complaint_id).first_or_404()

    if current_user.id != report.user_id and not current_user.is_admin:
        abort(403)

    if report.status != "Awaiting Citizen Confirmation":
        flash("This complaint is not currently awaiting citizen confirmation.", "warning")
        return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))

    decision = (request.form.get("decision") or "").strip().lower()
    feedback = (request.form.get("feedback") or "").strip()
    latest_attempt = report.latest_verification
    now = utc_now()
    old_status = report.status

    if decision == "confirm":
        report.status = "Resolved"
        report.resolved_at = now
        report.citizen_confirmation_status = "confirmed"
        report.citizen_confirmed_at = now
        report.citizen_feedback = feedback or "Confirmed resolved by citizen."
        if latest_attempt is not None:
            latest_attempt.citizen_decision = "confirmed"
            latest_attempt.citizen_feedback = report.citizen_feedback
            latest_attempt.citizen_responded_at = now

        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=current_user.id if current_user.is_admin else None,
                old_status=old_status,
                new_status="Resolved",
                notes=f"Resolution confirmed by {current_user.name}: {report.citizen_feedback}",
            )
        )
        Notification.query.filter_by(
            user_id=report.user_id, report_id=report.id, is_read=False
        ).update({"is_read": True})
        db.session.commit()
        flash("Thank you! This civic issue is now officially marked as Resolved.", "success")
        return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))

    if decision == "reopen":
        if len(feedback) < 5:
            flash("Please provide a short reason explaining why the issue still exists (at least 5 characters).", "danger")
            return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))

        reopen_img_filename = None
        uploaded_file = request.files.get("image")
        if uploaded_file and uploaded_file.filename:
            reopen_img_filename, img_err = validate_and_save_image(
                uploaded_file, current_app.config["UPLOAD_FOLDER"]
            )
            if img_err:
                flash(img_err, "danger")
                return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))

        report.status = "Reopened"
        report.resolved_at = None
        report.citizen_confirmation_status = "reopened"
        report.citizen_feedback = feedback
        report.citizen_confirmed_at = now
        if latest_attempt is not None:
            latest_attempt.citizen_decision = "reopened"
            latest_attempt.citizen_feedback = feedback
            latest_attempt.citizen_reopen_image_filename = reopen_img_filename
            latest_attempt.citizen_responded_at = now

        db.session.add(
            ReportHistory(
                report_id=report.id,
                admin_id=current_user.id if current_user.is_admin else None,
                old_status=old_status,
                new_status="Reopened",
                notes=f"Reopened by {current_user.name}: {feedback}",
            )
        )
        Notification.query.filter_by(
            user_id=report.user_id, report_id=report.id, is_read=False
        ).update({"is_read": True})

        for admin_user in User.query.filter_by(role="admin").all():
            db.session.add(
                Notification(
                    user_id=admin_user.id,
                    report_id=report.id,
                    title=f"Complaint Reopened: {report.complaint_id}",
                    message=f"{current_user.name} rejected the resolution: {feedback}",
                    link_url=url_for("admin.trustcheck_detail", complaint_id=report.complaint_id),
                )
            )

        db.session.commit()
        flash("Complaint reopened. Administrators have been notified to re-inspect and fix the issue.", "warning")
        return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))

    flash("Invalid confirmation choice.", "danger")
    return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))


@citizen_bp.route("/issues/<complaint_id>/support", methods=["POST"])
@login_required
def support_issue(complaint_id: str):
    """Record a single citizen support vote on an existing report."""
    report = Report.query.filter_by(complaint_id=complaint_id).first_or_404()
    wants_json = (
        request.is_json
        or "application/json" in (request.headers.get("Accept") or "")
        or request.headers.get("X-Requested-With") == "XMLHttpRequest"
    )

    if report.status == "Rejected":
        msg = "Rejected reports cannot receive community support."
        if wants_json:
            return jsonify({"ok": False, "message": msg}), 400
        flash(msg, "warning")
        return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))

    existing = Support.query.filter_by(
        report_id=report.id, user_id=current_user.id
    ).first()
    if existing:
        msg = "You have already supported this report."
        if wants_json:
            return (
                jsonify(
                    {
                        "ok": False,
                        "already_supported": True,
                        "support_count": report.support_count,
                        "message": msg,
                    }
                ),
                409,
            )
        flash(msg, "info")
        return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))

    support = Support(report_id=report.id, user_id=current_user.id)
    db.session.add(support)
    try:
        db.session.flush()
        refresh_report_priority(report, current_app.config["PRIORITY_CONFIG"])
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        msg = "You have already supported this report."
        if wants_json:
            return (
                jsonify(
                    {
                        "ok": False,
                        "already_supported": True,
                        "support_count": report.support_count,
                        "message": msg,
                    }
                ),
                409,
            )
        flash(msg, "info")
        return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))

    if wants_json:
        return jsonify(
            {
                "ok": True,
                "support_count": report.support_count,
                "priority": report.priority,
                "message": "Thank you for supporting this issue!",
            }
        )

    flash("Thank you! Your support has been recorded.", "success")
    return redirect(url_for("citizen.issue_details", complaint_id=complaint_id))


@citizen_bp.route("/uploads/<path:filename>")
def serve_upload(filename: str):
    """Serve uploaded report images safely without exposing arbitrary files."""
    clean_name = Path(filename).name
    if clean_name != filename:
        abort(404)

    # Allow staged preview for the active citizen session
    if session.get("staged_upload") == clean_name:
        return send_from_directory(current_app.config["UPLOAD_FOLDER"], clean_name)

    report = Report.query.filter_by(image_filename=clean_name).first()
    if report is None:
        report = Report.query.filter_by(resolution_image_filename=clean_name).first()
    if report is None:
        attempt = VerificationAttempt.query.filter(
            db.or_(
                VerificationAttempt.resolution_image_filename == clean_name,
                VerificationAttempt.citizen_reopen_image_filename == clean_name,
            )
        ).first()
        if attempt is not None:
            report = attempt.report
    if report is None:
        abort(404)

    if report.status == "Rejected":
        if not current_user.is_authenticated or (
            not current_user.is_admin and current_user.id != report.user_id
        ):
            abort(403)

    return send_from_directory(current_app.config["UPLOAD_FOLDER"], clean_name)
