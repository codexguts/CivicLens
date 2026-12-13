"""Database initialization and model exports."""

from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()
login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "warning"

from models.user import User  # noqa: E402, F401
from models.report import (  # noqa: E402, F401
    DuplicateFlag,
    Notification,
    Report,
    ReportHistory,
    Support,
    VerificationAttempt,
)


@login_manager.user_loader
def load_user(user_id: str):
    """Load a user by primary key for Flask-Login sessions."""
    if not user_id:
        return None
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None
