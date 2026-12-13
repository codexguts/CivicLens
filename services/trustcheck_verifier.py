"""CivicLens TrustCheck: Gemini Vision API integration and strict server-side verification parser."""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

ALLOWED_VERIFICATION_STATUSES = {"verified", "not_verified", "uncertain"}
GEMINI_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


@dataclass
class TrustCheckResult:
    """Validated structured result returned by the TrustCheck verification pipeline."""

    verification_status: str
    confidence: float
    same_location: bool | None
    issue_resolved: bool | None
    visual_evidence: str
    remaining_problems: list[str]
    reason: str
    recommendation: str
    model_name: str = ""
    raw_response: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verification_status": self.verification_status,
            "confidence": round(float(self.confidence), 4),
            "same_location": self.same_location,
            "issue_resolved": self.issue_resolved,
            "visual_evidence": self.visual_evidence,
            "remaining_problems": list(self.remaining_problems),
            "reason": self.reason,
            "recommendation": self.recommendation,
        }


def _uncertain_fallback(
    reason: str,
    recommendation: str = "Escalate for manual administrator review.",
    model_name: str = "",
    raw_response: str = "",
    error: str = "",
) -> TrustCheckResult:
    """Return a safe uncertain result whenever verification cannot be reliably completed."""
    return TrustCheckResult(
        verification_status="uncertain",
        confidence=0.0,
        same_location=None,
        issue_resolved=None,
        visual_evidence=reason,
        remaining_problems=[],
        reason=reason,
        recommendation=recommendation,
        model_name=model_name,
        raw_response=raw_response,
        error=error,
    )


def _encode_image_part(image_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read and base64-encode a validated image for Gemini Vision inline_data."""
    if not image_path.exists() or not image_path.is_file():
        return None, f"Image file not found: {image_path.name}"
    try:
        with Image.open(image_path) as img:
            fmt = (img.format or "").upper()
    except (UnidentifiedImageError, OSError):
        return None, f"Unreadable or invalid image file: {image_path.name}"

    if fmt == "PNG":
        mime_type = "image/png"
    elif fmt in {"JPEG", "JPG"}:
        mime_type = "image/jpeg"
    else:
        return None, f"Unsupported image format '{fmt}' for verification."

    raw_bytes = image_path.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return {"inline_data": {"mime_type": mime_type, "data": b64}}, None


def _extract_json_text(text: str) -> str:
    """Strip markdown fences or surrounding prose to locate a JSON object."""
    cleaned = (text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0).strip()
    return cleaned


def _parse_optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return None


def validate_and_normalize_ai_response(
    raw_text: str, model_name: str = ""
) -> TrustCheckResult:
    """Strictly parse and validate Gemini JSON output before any DB update."""
    json_candidate = _extract_json_text(raw_text)
    if not json_candidate:
        return _uncertain_fallback(
            reason="AI vision service returned an empty response. Escalated for manual review.",
            model_name=model_name,
            raw_response=raw_text,
            error="EMPTY_RESPONSE",
        )

    try:
        payload = json.loads(json_candidate)
    except (TypeError, ValueError) as exc:
        return _uncertain_fallback(
            reason="AI vision response was malformed JSON. Escalated for manual administrator review.",
            model_name=model_name,
            raw_response=raw_text,
            error=f"MALFORMED_JSON: {exc}",
        )

    if not isinstance(payload, dict):
        return _uncertain_fallback(
            reason="AI vision response had unexpected structure. Escalated for manual review.",
            model_name=model_name,
            raw_response=raw_text,
            error="INVALID_SCHEMA",
        )

    status = str(payload.get("verification_status") or "").strip().lower()
    if status not in ALLOWED_VERIFICATION_STATUSES:
        status = "uncertain"

    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    same_location = _parse_optional_bool(payload.get("same_location"))
    issue_resolved = _parse_optional_bool(payload.get("issue_resolved"))

    visual_evidence = str(payload.get("visual_evidence") or "").strip()
    reason = str(payload.get("reason") or "").strip()
    recommendation = str(payload.get("recommendation") or "").strip()

    raw_remaining = payload.get("remaining_problems")
    if isinstance(raw_remaining, list):
        remaining_problems = [
            str(item).strip() for item in raw_remaining if str(item).strip()
        ]
    elif isinstance(raw_remaining, str) and raw_remaining.strip():
        remaining_problems = [raw_remaining.strip()]
    else:
        remaining_problems = []

    # Server-side guardrails: never rely blindly on status or confidence score alone.
    if status == "verified":
        if issue_resolved is False:
            status = "not_verified"
            reason = (
                f"{reason} (Server guardrail: AI indicated the original issue is not resolved.)"
            ).strip()
            recommendation = "Keep complaint open and upload new repair evidence."
        elif same_location is False:
            status = "uncertain"
            reason = (
                f"{reason} (Server guardrail: images may not show the same location.)"
            ).strip()
            recommendation = "Manual administrator review required to verify location match."
        elif confidence < 0.55:
            status = "uncertain"
            reason = (
                f"{reason} (Server guardrail: verification confidence ({confidence:.2f}) is too low for automatic approval.)"
            ).strip()
            recommendation = "Manual administrator review required."

    if not reason:
        reason = visual_evidence or "Verification completed without a detailed summary."
    if not visual_evidence:
        visual_evidence = reason
    if not recommendation:
        if status == "verified":
            recommendation = "Proceed to citizen confirmation."
        elif status == "not_verified":
            recommendation = "Keep complaint open and require additional repair evidence."
        else:
            recommendation = "Manual administrator review required."

    return TrustCheckResult(
        verification_status=status,
        confidence=confidence,
        same_location=same_location,
        issue_resolved=issue_resolved,
        visual_evidence=visual_evidence,
        remaining_problems=remaining_problems,
        reason=reason,
        recommendation=recommendation,
        model_name=model_name,
        raw_response=raw_text,
    )


def build_verification_prompt(
    *,
    issue_title: str,
    issue_description: str,
    category: str,
    location_text: str,
    resolution_description: str = "",
    original_coords: tuple[float, float] | None = None,
    resolution_coords: tuple[float | None, float | None] | None = None,
) -> str:
    """Build the Gemini Vision prompt comparing before and after civic issue images."""
    loc_lines = [f"Reported Location: {location_text or 'Not specified'}"]
    if original_coords and original_coords[0] is not None and original_coords[1] is not None:
        loc_lines.append(
            f"Original GPS Coordinates: {original_coords[0]:.5f}, {original_coords[1]:.5f}"
        )
    if (
        resolution_coords
        and resolution_coords[0] is not None
        and resolution_coords[1] is not None
    ):
        loc_lines.append(
            f"Resolution Upload GPS Coordinates: {resolution_coords[0]:.5f}, {resolution_coords[1]:.5f}"
        )
    location_context = "\n".join(loc_lines)

    return (
        "You are CivicLens TrustCheck, an impartial civic infrastructure audit vision system.\n"
        "You are given TWO photographs in order:\n"
        "1. FIRST IMAGE: Original citizen-reported photograph of the civic issue.\n"
        "2. SECOND IMAGE: Administrator-uploaded after-repair resolution photograph.\n\n"
        f"Issue Title: {issue_title}\n"
        f"Issue Category: {category}\n"
        f"Original Issue Description: {issue_description}\n"
        f"Administrator Resolution Description: {resolution_description or 'None provided'}\n"
        f"{location_context}\n\n"
        "Carefully evaluate ALL five criteria:\n"
        "1. Whether both photographs appear to show the same physical location and problem context.\n"
        "2. Whether the originally reported issue is still visible in the second photograph.\n"
        "3. Whether the specific reported problem appears to have been genuinely repaired.\n"
        "4. Whether the after-repair image provides sufficient clear visual evidence.\n"
        "5. Whether the photographs are unrelated, staged, misleading, or inconclusive.\n\n"
        "CRITICAL RULES:\n"
        "- Do NOT simply judge whether the second image looks cleaner or better lit.\n"
        "- Specifically verify whether the originally reported defect has been resolved.\n"
        "- If you cannot reliably determine resolution or location continuity, classify verification_status as \"uncertain\".\n"
        "- Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "verification_status": "verified" | "not_verified" | "uncertain",\n'
        '  "confidence": 0.0,\n'
        '  "same_location": true | false,\n'
        '  "issue_resolved": true | false,\n'
        '  "visual_evidence": "Short factual comparison of what changed between before and after images.",\n'
        '  "remaining_problems": ["List any unresolved defects or empty array []"],\n'
        '  "reason": "Clear plain-language explanation of the decision.",\n'
        '  "recommendation": "Next workflow step."\n'
        "}"
    )


def _call_gemini_api(
    *,
    api_key: str,
    model_name: str,
    prompt_text: str,
    before_part: dict[str, Any],
    after_part: dict[str, Any],
    timeout_seconds: int = 30,
) -> dict[str, Any]:
    """Perform HTTP POST to the Gemini Vision generateContent endpoint."""
    url = GEMINI_ENDPOINT_TEMPLATE.format(model=model_name)
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt_text},
                    before_part,
                    after_part,
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    encoded = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def verify_resolution_with_gemini(
    *,
    original_image_path: Path,
    resolution_image_path: Path,
    issue_title: str,
    issue_description: str,
    category: str,
    location_text: str,
    resolution_description: str = "",
    original_coords: tuple[float, float] | None = None,
    resolution_coords: tuple[float | None, float | None] | None = None,
    api_key: str = "",
    model_name: str = "gemini-2.5-flash",
    timeout_seconds: int = 30,
) -> TrustCheckResult:
    """Analyze before-and-after images with Gemini Vision and validate the structured result."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return _uncertain_fallback(
            reason=(
                "Gemini Vision API key (GEMINI_API_KEY) is not configured. "
                "Automatic verification could not run; escalated for manual administrator review."
            ),
            recommendation="Configure GEMINI_API_KEY in .env or complete manual administrator review.",
            model_name=model_name,
            error="MISSING_API_KEY",
        )

    before_part, err1 = _encode_image_part(Path(original_image_path))
    if err1 or before_part is None:
        return _uncertain_fallback(
            reason=f"Original issue photograph unavailable for AI comparison ({err1}).",
            model_name=model_name,
            error="ORIGINAL_IMAGE_UNAVAILABLE",
        )

    after_part, err2 = _encode_image_part(Path(resolution_image_path))
    if err2 or after_part is None:
        return _uncertain_fallback(
            reason=f"Resolution photograph unavailable for AI comparison ({err2}).",
            model_name=model_name,
            error="RESOLUTION_IMAGE_UNAVAILABLE",
        )

    prompt_text = build_verification_prompt(
        issue_title=issue_title,
        issue_description=issue_description,
        category=category,
        location_text=location_text,
        resolution_description=resolution_description,
        original_coords=original_coords,
        resolution_coords=resolution_coords,
    )

    try:
        envelope = _call_gemini_api(
            api_key=clean_key,
            model_name=model_name,
            prompt_text=prompt_text,
            before_part=before_part,
            after_part=after_part,
            timeout_seconds=timeout_seconds,
        )
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
        except Exception:
            detail = ""
        if exc.code == 429:
            msg = "Gemini Vision API rate limit reached. Escalated for manual administrator review."
        elif exc.code in {401, 403}:
            msg = "Gemini Vision API rejected the configured credentials. Escalated for manual review."
        else:
            msg = f"Gemini Vision API returned HTTP {exc.code}. Escalated for manual review."
        return _uncertain_fallback(
            reason=msg,
            model_name=model_name,
            raw_response=detail,
            error=f"HTTP_{exc.code}",
        )
    except (urllib.error.URLError, TimeoutError) as exc:
        return _uncertain_fallback(
            reason="Network or timeout error while contacting Gemini Vision API. Escalated for manual review.",
            model_name=model_name,
            error=f"NETWORK_ERROR: {exc}",
        )
    except Exception as exc:
        return _uncertain_fallback(
            reason="Unexpected error during Gemini Vision analysis. Escalated for manual review.",
            model_name=model_name,
            error=f"UNEXPECTED_ERROR: {exc}",
        )

    # Extract candidate text from Gemini API response envelope
    try:
        candidates = envelope.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text_chunks = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and "text" in p]
        raw_text = "\n".join(text_chunks).strip()
    except (IndexError, AttributeError, TypeError):
        raw_text = ""

    if not raw_text:
        return _uncertain_fallback(
            reason="Gemini Vision response contained no text candidate (e.g., safety filter or empty output). Escalated for manual review.",
            model_name=model_name,
            raw_response=json.dumps(envelope)[:1000],
            error="NO_CANDIDATE_TEXT",
        )

    return validate_and_normalize_ai_response(raw_text, model_name=model_name)
