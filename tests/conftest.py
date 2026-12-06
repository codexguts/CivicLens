"""Pytest fixtures for CivicLens automated tests."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from app import create_app, init_admin_account
from config import TestingConfig
from models import User, db


@pytest.fixture
def app(tmp_path: Path):
    """Create an isolated Flask app with temporary SQLite DB and uploads folder."""

    class LocalTestConfig(TestingConfig):
        INSTANCE_DIR = tmp_path / "instance"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        MODEL_DIR = str(tmp_path / "saved_models")
        PYTORCH_MODEL_PATH = str(tmp_path / "saved_models" / "missing_model.pt")
        MODEL_PATH = str(tmp_path / "saved_models" / "missing_model.keras")
        CLASS_INDEX_PATH = str(tmp_path / "saved_models" / "class_indices.json")
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"

    application = create_app(LocalTestConfig)
    with application.app_context():
        db.create_all()
        yield application
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def citizen_user(app):
    with app.app_context():
        user = User(name="Test Citizen", email="citizen@test.local", role="citizen")
        user.set_password("StrongPass123")
        db.session.add(user)
        db.session.commit()
        return {"id": user.id, "email": user.email, "password": "StrongPass123"}


@pytest.fixture
def second_citizen(app):
    with app.app_context():
        user = User(name="Second Citizen", email="citizen2@test.local", role="citizen")
        user.set_password("StrongPass123")
        db.session.add(user)
        db.session.commit()
        return {"id": user.id, "email": user.email, "password": "StrongPass123"}


@pytest.fixture
def admin_user(app):
    with app.app_context():
        user, _ = init_admin_account("Test Admin", "admin@test.local", "AdminPass123")
        return {"id": user.id, "email": user.email, "password": "AdminPass123"}


def make_test_image_bytes(fmt: str = "PNG", color=(30, 120, 200)) -> io.BytesIO:
    """Create a valid in-memory PNG or JPEG image stream."""
    buf = io.BytesIO()
    img = Image.new("RGB", (240, 240), color=color)
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf
