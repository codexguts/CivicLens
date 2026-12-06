"""Local AI Assistant Service for CivicLens.

Combines:
1. Regex entity extraction (e.g., complaint IDs like CL-20261129-4D7345 or CL-DEMO-001)
2. Scikit-learn TF-IDF cosine-similarity intent & category matching
3. Real-time SQLite database lookups (respecting role-based access control)

Runs 100% locally with zero paid APIs or external LLM dependencies.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models.report import DuplicateFlag, Report, ReportHistory
from services.analytics import compute_platform_analytics

COMPLAINT_ID_PATTERN = re.compile(r"\bCL-(?:DEMO-\d+|\d{8}-[A-Z0-9]{6})\b", re.IGNORECASE)

INTENT_CORPUS: Dict[str, List[str]] = {
    "greeting": [
        "hello hi hey good morning good evening help assistant",
        "who are you what can you do",
    ],
    "how_to_report": [
        "how do i report an issue submit complaint upload photo pin location",
        "steps to create a new civic report",
    ],
    "platform_stats": [
        "platform statistics how many reports total resolved pending active",
        "show summary counts analytics resolution rate hotspot",
    ],
    "my_reports": [
        "my reports my complaints how many did i submit check my status",
        "show my personal report history",
    ],
    "ai_classifier_info": [
        "how does ai image classification mobilenetv2 work confidence",
        "photo detection model accuracy",
    ],
    "duplicate_info": [
        "how does duplicate detection work haversine distance tfidf similarity",
        "why did it flag a duplicate report",
    ],
    "priority_info": [
        "how is priority calculated high medium low score heuristic",
        "why is my report high priority",
    ],
    "admin_queue": [
        "admin pending queue duplicate flags review",
        "how many pending reports need admin action",
    ],
    "suggest_pothole": [
        "pothole cracked road damaged asphalt street crater speed bump",
        "big hole on the road",
    ],
    "suggest_garbage": [
        "garbage overflowing dustbin trash waste pile litter",
        "uncollected rubbish smell",
    ],
    "suggest_water": [
        "water leakage burst pipe flooding drainage sewage leak",
        "broken water valve leaking on street",
    ],
    "suggest_streetlight": [
        "broken streetlight lamp post dark street light not working",
        "streetlamp flickering outage at night",
    ],
    "suggest_other": [
        "broken park bench damaged railing footpath sign public infrastructure",
        "other civic problem",
    ],
}

_INTENT_LABELS: List[str] = []
_INTENT_DOCS: List[str] = []
for _intent, _examples in INTENT_CORPUS.items():
    for _ex in _examples:
        _INTENT_LABELS.append(_intent)
        _INTENT_DOCS.append(_ex)

_VECTORIZER = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
_INTENT_MATRIX = _VECTORIZER.fit_transform(_INTENT_DOCS)


def _match_intent(message: str) -> tuple[str, float]:
    """Match a user message to the closest intent using TF-IDF cosine similarity."""
    query_vec = _VECTORIZER.transform([message.strip()])
    sims = cosine_similarity(query_vec, _INTENT_MATRIX).flatten()
    best_idx = int(sims.argmax())
    return _INTENT_LABELS[best_idx], float(sims[best_idx])


def _lookup_complaint(complaint_id: str, user) -> dict:
    """Look up a specific complaint by ID while enforcing rejected-report visibility."""
    report: Optional[Report] = Report.query.filter_by(complaint_id=complaint_id.upper()).first()
    if report is None:
        return {
            "reply": f"I could not find a report with ID {complaint_id.upper()}. Double-check the ID or browse all active reports on the Explore Map.",
            "links": [{"label": "Explore Issues", "url": "/explore"}],
            "suggestions": ["Platform stats", "How to report an issue?"],
        }

    is_admin = bool(user and getattr(user, "is_authenticated", False) and getattr(user, "is_admin", False))
    is_owner = bool(user and getattr(user, "is_authenticated", False) and user.id == report.user_id)

    if report.status == "Rejected" and not (is_admin or is_owner):
        return {
            "reply": f"Report {report.complaint_id} is not publicly visible.",
            "links": [{"label": "Explore Issues", "url": "/explore"}],
            "suggestions": ["Platform stats", "How to report an issue?"],
        }

    latest_history = report.history.order_by(ReportHistory.changed_at.desc()).first()
    latest_note = latest_history.notes if latest_history else "No notes recorded yet."
    detail_url = f"/admin/reports/{report.complaint_id}" if is_admin else f"/issues/{report.complaint_id}"

    reply = (
        f"{report.complaint_id} — \"{report.title}\" ({report.category})\n"
        f"Status: {report.status} | Supports: {report.support_count}\n"
        f"Location: {report.location_text}\n"
        f"Latest Update: {latest_note}"
    )
    return {
        "reply": reply,
        "links": [{"label": f"Open {report.complaint_id}", "url": detail_url}],
        "suggestions": ["Platform stats", "How to report an issue?"],
    }


def generate_assistant_reply(message: str, user=None, classifier_loaded: bool = False) -> dict:
    """Generate a structured, grounded CivicLens assistant response."""
    clean = (message or "").strip()
    if not clean:
        return {
            "reply": "Ask me to check a complaint ID (e.g., CL-DEMO-001), show live platform stats, or guide you on reporting an issue.",
            "links": [],
            "suggestions": ["Platform stats", "Check CL-DEMO-001", "How to report an issue?"],
        }

    # 1. Explicit complaint ID lookup
    id_match = COMPLAINT_ID_PATTERN.search(clean)
    if id_match:
        return _lookup_complaint(id_match.group(0), user)

    is_auth = bool(user and getattr(user, "is_authenticated", False))
    is_admin = bool(is_auth and getattr(user, "is_admin", False))

    intent, score = _match_intent(clean)
    if score < 0.10:
        intent = "fallback"

    if intent == "greeting":
        return {
            "reply": (
                "Hello! I'm the CivicLens AI Assistant. I can look up complaint IDs in SQLite, "
                "summarize live platform stats, recommend the right issue category, or explain our AI & duplicate detection."
            ),
            "links": [{"label": "Explore Map", "url": "/explore"}],
            "suggestions": ["Platform stats", "Check CL-DEMO-001", "How to report an issue?"],
        }

    if intent == "how_to_report":
        return {
            "reply": (
                "To report an issue: 1) Open Report Issue, 2) Upload a JPG/PNG photo (our MobileNetV2 classifier suggests a category), "
                "3) Pin the location on the map or use GPS, and 4) Review any nearby duplicate alerts before submitting."
            ),
            "links": [
                {"label": "Report an Issue", "url": "/report" if is_auth else "/login?next=/report"},
            ],
            "suggestions": ["How does AI classification work?", "How does duplicate detection work?"],
        }

    if intent == "platform_stats":
        stats = compute_platform_analytics(include_demo=True)
        t = stats["totals"]
        top_area = stats["top_areas"]["items"][0]["area"] if stats["top_areas"]["items"] else "N/A"
        reply = (
            f"Live SQLite Snapshot: {t['total']} total reports "
            f"({t['pending']} Pending, {t['under_review']} Under Review, {t['in_progress']} In Progress, {t['resolved']} Resolved). "
            f"Resolution rate: {t['resolution_rate_pct']}%. Top hotspot: {top_area}."
        )
        return {
            "reply": reply,
            "links": [{"label": "Explore Map", "url": "/explore"}],
            "suggestions": ["Check CL-DEMO-001", "My reports" if is_auth else "How to report an issue?"],
        }

    if intent == "my_reports":
        if not is_auth:
            return {
                "reply": "Please sign in to view your personal submitted reports and status updates.",
                "links": [{"label": "Sign In", "url": "/login"}],
                "suggestions": ["Platform stats", "How to report an issue?"],
            }
        mine = Report.query.filter_by(user_id=user.id).order_by(Report.created_at.desc()).all()
        if not mine:
            return {
                "reply": f"Hi {user.name}, you haven't submitted any civic reports yet.",
                "links": [{"label": "Submit First Report", "url": "/report"}],
                "suggestions": ["Platform stats", "How to report an issue?"],
            }
        resolved = sum(1 for r in mine if r.status == "Resolved")
        latest = mine[0]
        return {
            "reply": (
                f"Hi {user.name}, you have submitted {len(mine)} report(s) ({resolved} resolved). "
                f"Most recent: {latest.complaint_id} — \"{latest.title}\" [{latest.status}]."
            ),
            "links": [
                {"label": "My Reports", "url": "/my-reports"},
                {"label": f"Open {latest.complaint_id}", "url": f"/issues/{latest.complaint_id}"},
            ],
            "suggestions": ["Platform stats", "How to report an issue?"],
        }

    if intent == "admin_queue":
        if not is_admin:
            return {
                "reply": "Admin queue metrics are restricted to administrator accounts. You can still check public issues on the Explore Map.",
                "links": [{"label": "Explore Map", "url": "/explore"}],
                "suggestions": ["Platform stats", "How to report an issue?"],
            }
        pending_cnt = Report.query.filter_by(status="Pending").count()
        dup_cnt = DuplicateFlag.query.filter_by(status="flagged").count()
        return {
            "reply": f"Admin Queue: {pending_cnt} report(s) are Pending review and {dup_cnt} potential duplicate flag(s) await resolution.",
            "links": [
                {"label": "Pending Reports", "url": "/admin/reports?status=Pending"},
                {"label": "Duplicate Flags", "url": "/admin/reports?duplicates=1"},
            ],
            "suggestions": ["Platform stats", "Admin Dashboard"],
        }

    if intent == "ai_classifier_info":
        state_msg = (
            "The MobileNetV2 model is loaded and actively predicts categories with confidence scores."
            if classifier_loaded
            else "No trained MobileNetV2 weights are loaded, so manual category selection is active."
        )
        return {
            "reply": (
                f"CivicLens uses a fine-tuned MobileNetV2 image classifier. {state_msg} "
                "Predictions below the confidence threshold are flagged as uncertain so you can confirm or correct the category."
            ),
            "links": [{"label": "Try Report Form", "url": "/report" if is_auth else "/login?next=/report"}],
            "suggestions": ["How does duplicate detection work?", "How is priority calculated?"],
        }

    if intent == "duplicate_info":
        return {
            "reply": (
                "Duplicate detection combines 3 signals: category match, Haversine GPS distance (within 250 m), "
                "and word + character n-gram TF-IDF cosine similarity. If a match is found, you can support the existing report or submit anyway."
            ),
            "links": [{"label": "Explore Map", "url": "/explore"}],
            "suggestions": ["How is priority calculated?", "Platform stats"],
        }

    if intent == "priority_info":
        return {
            "reply": (
                "Priority (High / Medium / Low) is recommended by a transparent heuristic combining issue category weight, "
                "community support votes, unresolved age in days, and admin-assessed severity. Admins can override it anytime."
            ),
            "links": [{"label": "Explore Map", "url": "/explore"}],
            "suggestions": ["Platform stats", "Check CL-DEMO-001"],
        }

    category_suggestions = {
        "suggest_pothole": "Pothole / Road Damage",
        "suggest_garbage": "Garbage / Waste Accumulation",
        "suggest_water": "Water Leakage",
        "suggest_streetlight": "Broken Streetlight",
        "suggest_other": "Other Infrastructure Problems",
    }
    if intent in category_suggestions:
        cat = category_suggestions[intent]
        return {
            "reply": (
                f"That sounds like \"{cat}\". Upload a clear photo on the Report Issue page and pin the location on the map so we can check for nearby duplicates."
            ),
            "links": [{"label": "Report This Issue", "url": "/report" if is_auth else "/login?next=/report"}],
            "suggestions": ["Check CL-DEMO-001", "Platform stats"],
        }

    return {
        "reply": (
            "I can help you check a complaint ID (like CL-DEMO-001), view live platform statistics, "
            "suggest a category for your issue, or explain how CivicLens AI and duplicate detection work."
        ),
        "links": [{"label": "Explore Map", "url": "/explore"}],
        "suggestions": ["Platform stats", "Check CL-DEMO-001", "How to report an issue?"],
    }
