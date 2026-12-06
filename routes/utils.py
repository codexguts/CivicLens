"""Shared route helpers: RBAC decorators, upload validation, and safe redirects."""

from __future__ import annotations

import time
import uuid
from functools import wraps
from pathlib import Path
from typing import Tuple
from urllib.parse import urljoin, urlparse

from flask import abort, current_app, request
from flask_login import current_user
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


def admin_required(view_func):
    """Ensure the current user is authenticated and holds the 'admin' role."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            abort(401)
        if not current_user.is_admin:
            abort(403)
        return view_func(*args, **kwargs)

    return wrapped


def is_safe_redirect_url(target: str | None) -> bool:
    """Validate that a post-login redirect stays within the current host."""
    if not target:
        return False
    ref_url = urlparse(request.host_url)
    test_url = urlparse(urljoin(request.host_url, target))
    return test_url.scheme in ("http", "https") and ref_url.netloc == test_url.netloc


def validate_and_save_image(
    file_storage: FileStorage | None,
    upload_folder: str | Path,
) -> Tuple[str | None, str | None]:
    """Validate extension, size, and image integrity, then save with a UUID filename.

    Returns:
        (saved_filename, error_message)
    """
    if not file_storage or not file_storage.filename:
        return None, "Please upload a photograph of the civic issue (JPG, JPEG, or PNG)."

    clean_name = secure_filename(file_storage.filename)
    if "." not in clean_name:
        return None, "Invalid image filename. Allowed formats: JPG, JPEG, PNG."

    ext = clean_name.rsplit(".", 1)[1].lower()
    allowed = current_app.config.get("ALLOWED_EXTENSIONS", {"jpg", "jpeg", "png"})
    if ext not in allowed:
        return None, "Unsupported image format. Please upload a JPG, JPEG, or PNG image."

    # Verify non-empty and within size limit
    file_storage.stream.seek(0, 2)
    size_bytes = file_storage.stream.tell()
    file_storage.stream.seek(0)

    max_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 5 * 1024 * 1024))
    if size_bytes <= 0:
        return None, "Uploaded image file is empty."
    if size_bytes > max_bytes:
        max_mb = round(max_bytes / (1024 * 1024), 1)
        return None, f"Image exceeds the maximum allowed size of {max_mb} MB."

    # Verify actual image bytes via Pillow
    try:
        with Image.open(file_storage.stream) as img:
            img.verify()
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as img:
            fmt = (img.format or "").upper()
            if fmt not in {"JPEG", "PNG"}:
                return None, "Uploaded file content is not a valid JPEG or PNG image."
    except (UnidentifiedImageError, OSError):
        return None, "The uploaded file is corrupted or not a valid image."
    finally:
        file_storage.stream.seek(0)

    dest_dir = Path(upload_folder)
    dest_dir.mkdir(parents=True, exist_ok=True)

    unique_filename = f"{uuid.uuid4().hex}.{ext}"
    dest_path = dest_dir / unique_filename
    file_storage.save(dest_path)
    return unique_filename, None


def cleanup_orphaned_uploads(
    upload_folder: str | Path,
    referenced_filenames: set[str],
    max_age_seconds: int = 7200,
) -> int:
    """Remove abandoned staged upload files older than max_age_seconds."""
    folder = Path(upload_folder)
    if not folder.exists():
        return 0

    now_ts = time.time()
    removed = 0
    for item in folder.iterdir():
        if not item.is_file() or item.name == ".gitkeep":
            continue
        if item.name in referenced_filenames:
            continue
        try:
            age = now_ts - item.stat().st_mtime
            if age >= max_age_seconds:
                item.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed
