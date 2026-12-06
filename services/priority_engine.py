"""Transparent Heuristic Priority Recommendation Engine.

Note: This is an explicit, configurable rule-and-weight scoring heuristic
rather than a trained machine-learning model. Every score includes a
human-readable breakdown so administrators can inspect and override it.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List


DEFAULT_PRIORITY_CONFIG = {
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


def compute_priority_recommendation(
    category: str,
    support_count: int,
    created_at: datetime,
    admin_severity: str = "medium",
    config: Dict | None = None,
    now: datetime | None = None,
) -> dict:
    """Compute High/Medium/Low priority recommendation with transparent reasons."""
    cfg = config or DEFAULT_PRIORITY_CONFIG
    reference_now = now or datetime.now(timezone.utc).replace(tzinfo=None)

    cat_weight = int(cfg.get("category_weights", {}).get(category, 15))

    votes = max(0, int(support_count))
    per_vote = int(cfg.get("support_points_per_vote", 6))
    max_support_pts = int(cfg.get("support_max_points", 30))
    support_pts = min(max_support_pts, votes * per_vote)

    age_delta = reference_now - created_at
    age_days = max(0, age_delta.days)
    per_day = int(cfg.get("age_points_per_day", 3))
    max_age_pts = int(cfg.get("age_max_points", 25))
    age_pts = min(max_age_pts, age_days * per_day)

    sev_key = (admin_severity or "medium").lower()
    sev_pts = int(cfg.get("severity_weights", {}).get(sev_key, 10))

    total_score = cat_weight + support_pts + age_pts + sev_pts

    high_threshold = int(cfg.get("high_threshold", 60))
    medium_threshold = int(cfg.get("medium_threshold", 35))

    if total_score >= high_threshold:
        priority = "High"
    elif total_score >= medium_threshold:
        priority = "Medium"
    else:
        priority = "Low"

    reasons: List[str] = []
    reasons.append(f"{category} baseline weight (+{cat_weight} pts)")
    if votes > 0:
        reasons.append(f"{votes} community support{'s' if votes != 1 else ''} (+{support_pts} pts)")
    if age_days > 0:
        reasons.append(f"unresolved for {age_days} day{'s' if age_days != 1 else ''} (+{age_pts} pts)")
    if sev_pts > 0:
        reasons.append(f"{sev_key.title()} admin severity (+{sev_pts} pts)")

    summary = f"{priority} Priority (Score {total_score}/110): " + "; ".join(reasons) + "."

    return {
        "priority": priority,
        "score": total_score,
        "max_score": 110,
        "reasons": reasons,
        "summary": summary,
        "breakdown": {
            "category_points": cat_weight,
            "support_points": support_pts,
            "age_points": age_pts,
            "severity_points": sev_pts,
        },
    }


def refresh_report_priority(report, config: Dict | None = None) -> None:
    """Update a Report's recommended priority unless manually overridden by an admin."""
    if report.priority_overridden:
        return
    rec = compute_priority_recommendation(
        category=report.category,
        support_count=report.support_count,
        created_at=report.created_at,
        admin_severity=report.admin_severity,
        config=config,
    )
    report.priority = rec["priority"]
    report.priority_reason = rec["summary"]
