"""Duplicate Civic Issue Detection Service.

Combines:
1. Category comparison
2. Geographic proximity via the Haversine formula
3. Textual similarity via TF-IDF vectorization and cosine similarity
"""

from __future__ import annotations

import math
from typing import Iterable, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EARTH_RADIUS_METERS = 6_371_000.0


def haversine_distance_meters(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Calculate great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(d_lambda / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_METERS * c


def compute_tfidf_cosine_similarities(
    query_text: str, candidate_texts: List[str]
) -> List[float]:
    """Compute blended word + character n-gram TF-IDF cosine similarity.

    Blending word TF-IDF (captures shared keywords) with character n-gram TF-IDF
    (captures morphological variations such as 'gate'/'gates', 'crack'/'cracked')
    improves robustness on short, differently worded civic descriptions.
    """
    if not candidate_texts:
        return []

    clean_query = query_text.strip()
    clean_candidates = [t.strip() for t in candidate_texts]
    corpus = [clean_query] + clean_candidates
    if not clean_query or all(not text for text in clean_candidates):
        return [0.0] * len(candidate_texts)

    # Word-level TF-IDF similarity
    try:
        word_vec = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 1),
            min_df=1,
        )
        word_matrix = word_vec.fit_transform(corpus)
        word_sims = cosine_similarity(word_matrix[0:1], word_matrix[1:]).flatten()
    except ValueError:
        try:
            fallback_vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 1))
            word_matrix = fallback_vec.fit_transform(corpus)
            word_sims = cosine_similarity(word_matrix[0:1], word_matrix[1:]).flatten()
        except ValueError:
            word_sims = [0.0] * len(candidate_texts)

    # Character n-gram TF-IDF similarity
    try:
        char_vec = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
        )
        char_matrix = char_vec.fit_transform(corpus)
        char_sims = cosine_similarity(char_matrix[0:1], char_matrix[1:]).flatten()
    except ValueError:
        char_sims = [0.0] * len(candidate_texts)

    blended: List[float] = []
    for cand_text, w_sim, c_sim in zip(clean_candidates, word_sims, char_sims):
        if clean_query.lower() == cand_text.lower():
            blended.append(1.0)
        else:
            score = 0.65 * float(w_sim) + 0.35 * float(c_sim)
            blended.append(float(max(0.0, min(1.0, score))))
    return blended


def find_potential_duplicates(
    title: str,
    description: str,
    category: str,
    latitude: float,
    longitude: float,
    existing_reports: Iterable,
    max_distance_meters: float = 250.0,
    min_text_similarity: float = 0.25,
    min_combined_score: float = 0.45,
    exclude_report_id: int | None = None,
) -> List[dict]:
    """Identify existing non-rejected reports that may describe the same issue."""
    nearby_candidates = []
    for report in existing_reports:
        if exclude_report_id is not None and report.id == exclude_report_id:
            continue
        if report.status == "Rejected":
            continue

        dist = haversine_distance_meters(
            latitude, longitude, report.latitude, report.longitude
        )
        if dist <= max_distance_meters:
            nearby_candidates.append((report, dist))

    if not nearby_candidates:
        return []

    query_text = f"{title} {description}".strip()
    candidate_texts = [f"{r.title} {r.description}".strip() for r, _ in nearby_candidates]
    text_sims = compute_tfidf_cosine_similarities(query_text, candidate_texts)

    matches: List[dict] = []
    for (report, distance_m), text_sim in zip(nearby_candidates, text_sims):
        same_category = report.category == category
        category_signal = 1.0 if same_category else 0.15
        geo_signal = max(0.0, 1.0 - (distance_m / max(1.0, max_distance_meters)))

        combined_score = (
            0.45 * text_sim + 0.35 * geo_signal + 0.20 * category_signal
        )

        has_text_signal = text_sim >= 0.12 or distance_m <= 20.0
        is_match = has_text_signal and (
            (same_category and (text_sim >= min_text_similarity or combined_score >= min_combined_score))
            or (text_sim >= max(0.45, min_text_similarity) and combined_score >= min_combined_score)
        )
        if not is_match:
            continue

        matches.append(
            {
                "report_id": report.id,
                "complaint_id": report.complaint_id,
                "title": report.title,
                "description": report.description,
                "category": report.category,
                "status": report.status,
                "location_text": report.location_text,
                "support_count": report.support_count,
                "distance_meters": round(distance_m, 1),
                "similarity_score": round(text_sim, 4),
                "similarity_pct": int(round(text_sim * 100)),
                "combined_score": round(combined_score, 4),
                "combined_pct": int(round(combined_score * 100)),
                "created_at": report.created_at.strftime("%Y-%m-%d %H:%M"),
            }
        )

    matches.sort(key=lambda item: (item["combined_score"], -item["distance_meters"]), reverse=True)
    return matches
