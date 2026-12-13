"""Analytics aggregation service built directly from SQLite database records."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Dict, List

from config import Config
from models.report import DuplicateFlag, Report


def compute_platform_analytics(include_demo: bool = True) -> dict:
    """Compute real-time analytics directly from persisted Report records."""
    query = Report.query
    if not include_demo:
        query = query.filter_by(is_demo=False)

    reports: List[Report] = query.order_by(Report.created_at.asc()).all()
    total = len(reports)

    status_counts = Counter({status: 0 for status in Config.REPORT_STATUSES})
    category_counts = Counter({cat: 0 for cat in Config.ISSUE_CATEGORIES})
    priority_counts = Counter({"High": 0, "Medium": 0, "Low": 0})
    area_counts: Counter[str] = Counter()

    resolution_hours: List[float] = []
    real_count = 0
    demo_count = 0

    for report in reports:
        status_counts[report.status] += 1
        category_counts[report.category] += 1
        priority_counts[report.priority] += 1

        if report.is_demo:
            demo_count += 1
        else:
            real_count += 1

        area_label = (report.location_text or "").strip()
        if area_label:
            # Group by first segment if comma-separated address is given
            area_key = area_label.split(",")[0].strip()[:45]
        else:
            area_key = f"Grid ({report.latitude:.3f}, {report.longitude:.3f})"
        area_counts[area_key] += 1

        if report.status == "Resolved" and report.resolved_at and report.created_at:
            delta_hours = (report.resolved_at - report.created_at).total_seconds() / 3600.0
            if delta_hours >= 0:
                resolution_hours.append(delta_hours)

    avg_resolution_hours = (
        round(sum(resolution_hours) / len(resolution_hours), 1)
        if resolution_hours
        else None
    )
    resolved_count = status_counts["Resolved"]
    resolution_rate_pct = (
        round((resolved_count / total) * 100.0, 1) if total > 0 else 0.0
    )

    # Weekly trend for the last 8 weeks (ISO week buckets ending current week)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    current_monday = (now - timedelta(days=now.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    week_starts = [current_monday - timedelta(weeks=i) for i in range(7, -1, -1)]
    weekly_buckets: Dict[str, int] = {ws.strftime("%b %d"): 0 for ws in week_starts}
    weekly_resolved: Dict[str, int] = {ws.strftime("%b %d"): 0 for ws in week_starts}

    oldest_week = week_starts[0]
    for report in reports:
        if report.created_at >= oldest_week:
            r_monday = (report.created_at - timedelta(days=report.created_at.weekday())).strftime("%b %d")
            if r_monday in weekly_buckets:
                weekly_buckets[r_monday] += 1
        if report.resolved_at and report.resolved_at >= oldest_week:
            res_monday = (report.resolved_at - timedelta(days=report.resolved_at.weekday())).strftime("%b %d")
            if res_monday in weekly_resolved:
                weekly_resolved[res_monday] += 1

    top_areas = [
        {"area": area, "count": count}
        for area, count in area_counts.most_common(6)
    ]

    duplicate_flags_count = DuplicateFlag.query.filter_by(status="flagged").count()
    verified_by_ai_count = sum(
        1 for r in reports if (r.verification_status or "") == "verified"
    )

    return {
        "has_data": total > 0,
        "totals": {
            "total": total,
            "real_reports": real_count,
            "demo_reports": demo_count,
            "pending": status_counts["Pending"],
            "under_review": status_counts["Under Review"],
            "in_progress": status_counts["In Progress"],
            "pending_verification": status_counts["Pending Verification"],
            "awaiting_confirmation": status_counts["Awaiting Citizen Confirmation"],
            "verification_failed": status_counts["Verification Failed"],
            "manual_review_required": status_counts["Manual Review Required"],
            "reopened": status_counts["Reopened"],
            "resolved": resolved_count,
            "rejected": status_counts["Rejected"],
            "active": (
                status_counts["Pending"]
                + status_counts["Under Review"]
                + status_counts["In Progress"]
                + status_counts["Pending Verification"]
                + status_counts["Awaiting Citizen Confirmation"]
                + status_counts["Verification Failed"]
                + status_counts["Manual Review Required"]
                + status_counts["Reopened"]
            ),
            "resolution_rate_pct": resolution_rate_pct,
            "avg_resolution_hours": avg_resolution_hours,
            "potential_duplicates": duplicate_flags_count,
        },
        "trustcheck": {
            "pending_verification": status_counts["Pending Verification"],
            "verified_by_ai": verified_by_ai_count,
            "verification_failed": status_counts["Verification Failed"],
            "manual_review_required": status_counts["Manual Review Required"],
            "awaiting_confirmation": status_counts["Awaiting Citizen Confirmation"],
            "reopened": status_counts["Reopened"],
        },
        "by_category": {
            "labels": list(Config.ISSUE_CATEGORIES),
            "counts": [category_counts[c] for c in Config.ISSUE_CATEGORIES],
        },
        "by_status": {
            "labels": list(Config.REPORT_STATUSES),
            "counts": [status_counts[s] for s in Config.REPORT_STATUSES],
        },
        "by_priority": {
            "labels": ["High", "Medium", "Low"],
            "counts": [priority_counts["High"], priority_counts["Medium"], priority_counts["Low"]],
        },
        "weekly_trends": {
            "labels": list(weekly_buckets.keys()),
            "reported": list(weekly_buckets.values()),
            "resolved": list(weekly_resolved.values()),
        },
        "top_areas": {
            "labels": [item["area"] for item in top_areas],
            "counts": [item["count"] for item in top_areas],
            "items": top_areas,
        },
    }
