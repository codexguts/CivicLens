"""Administrator routes protected by strict role-based access control."""

from __future__ import annotations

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

from models import DuplicateFlag, Report, ReportHistory, db
from models.user import utc_now
from services.analytics import compute_platform_analytics
from services.priority_engine import (
    compute_priority_recommendation,
    refresh_report_priority,
)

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
    return render_template(
        "admin_dashboard.html",
        analytics=analytics,
        recent_reports=recent_reports,
        duplicate_flags=duplicate_flags,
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

    priority_rec = compute_priority_recommendation(
        category=report.category,
        support_count=report.support_count,
        created_at=report.created_at,
        admin_severity=report.admin_severity,
        config=current_app.config["PRIORITY_CONFIG"],
    )

    return render_template(
        "admin_report_detail.html",
        report=report,
        history=history,
        duplicate_flags=duplicate_flags,
        matched_by=matched_by,
        priority_rec=priority_rec,
        categories=current_app.config["ISSUE_CATEGORIES"],
        statuses=current_app.config["REPORT_STATUSES"],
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
