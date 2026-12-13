"""User model with role-based access control and Werkzeug password hashing."""

from datetime import datetime, timezone
from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from models import db


def utc_now() -> datetime:
    """Return timezone-naive UTC datetime compatible with SQLite storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(UserMixin, db.Model):
    """Application user supporting 'citizen' and 'admin' roles."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(180), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="citizen", index=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    reports = db.relationship(
        "Report",
        foreign_keys="Report.user_id",
        back_populates="author",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )
    supports = db.relationship(
        "Support",
        back_populates="user",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )
    admin_actions = db.relationship(
        "ReportHistory",
        back_populates="admin",
        lazy="dynamic",
    )

    def set_password(self, raw_password: str) -> None:
        """Hash and store a user's password securely."""
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        """Verify a candidate password against the stored hash."""
        return check_password_hash(self.password_hash, raw_password)

    @property
    def is_admin(self) -> bool:
        """Return True when the user holds administrator privileges."""
        return self.role == "admin"

    def __repr__(self) -> str:
        return f"<User {self.id} {self.email} ({self.role})>"
