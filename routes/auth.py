"""Authentication routes: registration, login, and logout."""

from __future__ import annotations

import re
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from models import User, db
from routes.utils import is_safe_redirect_url

auth_bp = Blueprint("auth", __name__)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Register a new citizen account."""
    if current_user.is_authenticated:
        return redirect(
            url_for("admin.dashboard" if current_user.is_admin else "citizen.dashboard")
        )

    form_data = {"name": "", "email": ""}
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""
        form_data = {"name": name, "email": email}

        errors = []
        if len(name) < 2 or len(name) > 120:
            errors.append("Full name must be between 2 and 120 characters.")
        if not EMAIL_REGEX.match(email):
            errors.append("Please enter a valid email address.")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters long.")
        if password != confirm_password:
            errors.append("Passwords do not match.")

        if not errors and User.query.filter_by(email=email).first():
            errors.append("An account with that email address already exists.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template("register.html", form_data=form_data), 400

        user = User(name=name, email=email, role="citizen")
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        flash("Registration successful! You can now log in to your CivicLens account.", "success")
        return redirect(url_for("auth.login"))

    return render_template("register.html", form_data=form_data)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate citizen or administrator accounts."""
    if current_user.is_authenticated:
        return redirect(
            url_for("admin.dashboard" if current_user.is_admin else "citizen.dashboard")
        )

    email_prefill = ""
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        remember = bool(request.form.get("remember"))
        email_prefill = email

        if not email or not password:
            flash("Please enter both your email address and password.", "danger")
            return render_template("login.html", email=email_prefill), 400

        user = User.query.filter_by(email=email).first()
        if user is None or not user.check_password(password):
            flash("Invalid email address or password. Please try again.", "danger")
            return render_template("login.html", email=email_prefill), 401

        login_user(user, remember=remember)
        flash(f"Welcome back, {user.name}!", "success")

        next_page = request.args.get("next") or request.form.get("next")
        if next_page and is_safe_redirect_url(next_page):
            return redirect(next_page)

        if user.is_admin:
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("citizen.dashboard"))

    return render_template("login.html", email=email_prefill)


@auth_bp.route("/logout", methods=["GET", "POST"])
def logout():
    """End the authenticated user session."""
    if current_user.is_authenticated:
        logout_user()
        flash("You have been logged out securely.", "info")
    return redirect(url_for("citizen.index"))
