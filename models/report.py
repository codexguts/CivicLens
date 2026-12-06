"""Report, Support, ReportHistory, and DuplicateFlag SQLAlchemy models."""

import uuid
from models import db
from models.user import utc_now


class Report(db.Model):
    """Civic infrastructure issue reported by a citizen."""

    __tablename__ = "reports"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.String(32), unique=True, nullable=False, index=True)
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title = db.Column(db.String(160), nullable=False)
    description = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(80), nullable=False, index=True)
    image_filename = db.Column(db.String(255), nullable=False)
    location_text = db.Column(db.String(255), nullable=False, default="")
    latitude = db.Column(db.Float, nullable=False, index=True)
    longitude = db.Column(db.Float, nullable=False, index=True)

    status = db.Column(db.String(30), nullable=False, default="Pending", index=True)
    priority = db.Column(db.String(20), nullable=False, default="Medium", index=True)
    priority_reason = db.Column(db.Text, nullable=False, default="")
    priority_overridden = db.Column(db.Boolean, nullable=False, default=False)
    admin_severity = db.Column(db.String(20), nullable=False, default="medium")

    ai_predicted_category = db.Column(db.String(80), nullable=True)
    ai_confidence = db.Column(db.Float, nullable=True)
    ai_status = db.Column(db.String(30), nullable=False, default="fallback_manual")

    is_demo = db.Column(db.Boolean, nullable=False, default=False, index=True)
    resolved_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now, index=True)
    updated_at = db.Column(
        db.DateTime, nullable=False, default=utc_now, onupdate=utc_now
    )

    author = db.relationship("User", back_populates="reports")
    supports = db.relationship(
        "Support",
        back_populates="report",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )
    history = db.relationship(
        "ReportHistory",
        back_populates="report",
        order_by="ReportHistory.changed_at.desc()",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )
    duplicate_flags_as_new = db.relationship(
        "DuplicateFlag",
        foreign_keys="DuplicateFlag.new_report_id",
        back_populates="new_report",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )
    duplicate_flags_as_existing = db.relationship(
        "DuplicateFlag",
        foreign_keys="DuplicateFlag.existing_report_id",
        back_populates="existing_report",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )

    @property
    def support_count(self) -> int:
        """Return total number of unique citizen supports for this report."""
        return self.supports.count()

    def is_supported_by(self, user_id: int) -> bool:
        """Check whether the given user has already supported this report."""
        if not user_id:
            return False
        return (
            self.supports.filter_by(user_id=user_id).first() is not None
        )

    @staticmethod
    def generate_complaint_id() -> str:
        """Generate a unique human-readable complaint identifier."""
        stamp = utc_now().strftime("%Y%m%d")
        token = uuid.uuid4().hex[:6].upper()
        return f"CL-{stamp}-{token}"

    def to_map_dict(self) -> dict:
        """Serialize non-private report data for map markers and public APIs."""
        return {
            "id": self.id,
            "complaint_id": self.complaint_id,
            "title": self.title,
            "category": self.category,
            "location_text": self.location_text,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "status": self.status,
            "priority": self.priority,
            "support_count": self.support_count,
            "is_demo": self.is_demo,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M"),
        }

    def __repr__(self) -> str:
        return f"<Report {self.complaint_id} [{self.status}]>"


class Support(db.Model):
    """Citizen upvote/support on an existing civic issue report."""

    __tablename__ = "supports"
    __table_args__ = (
        db.UniqueConstraint("report_id", "user_id", name="uq_support_report_user"),
    )

    id = db.Column(db.Integer, primary_key=True)
    report_id = db.Column(
        db.Integer, db.ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    report = db.relationship("Report", back_populates="supports")
    user = db.relationship("User", back_populates="supports")


class ReportHistory(db.Model):
    """Audit trail of status changes and administrator resolution notes."""

    __tablename__ = "report_history"

    id = db.Column(db.Integer, primary_key=True)
    report_id = db.Column(
        db.Integer, db.ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    admin_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    old_status = db.Column(db.String(30), nullable=False)
    new_status = db.Column(db.String(30), nullable=False)
    notes = db.Column(db.Text, nullable=False, default="")
    changed_at = db.Column(db.DateTime, nullable=False, default=utc_now, index=True)

    report = db.relationship("Report", back_populates="history")
    admin = db.relationship("User", back_populates="admin_actions")


class DuplicateFlag(db.Model):
    """Stores potential duplicate matches detected between a new and existing report."""

    __tablename__ = "duplicate_flags"

    id = db.Column(db.Integer, primary_key=True)
    new_report_id = db.Column(
        db.Integer, db.ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    existing_report_id = db.Column(
        db.Integer, db.ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    similarity_score = db.Column(db.Float, nullable=False)
    distance_meters = db.Column(db.Float, nullable=False)
    combined_score = db.Column(db.Float, nullable=False, default=0.0)
    status = db.Column(db.String(20), nullable=False, default="flagged")
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    new_report = db.relationship(
        "Report",
        foreign_keys=[new_report_id],
        back_populates="duplicate_flags_as_new",
    )
    existing_report = db.relationship(
        "Report",
        foreign_keys=[existing_report_id],
        back_populates="duplicate_flags_as_existing",
    )
