"""
routes/auth.py
==============
PURPOSE: User authentication — register, login, logout.

SESSION STRATEGY:
  Flask's signed cookie session (flask.session) is used.
  The session stores only { user_id: int }.
  Every protected route calls get_current_user() to resolve the full user.

SECURITY:
  - Passwords hashed with Werkzeug's PBKDF2-SHA256 (256-bit salt).
  - Flask SECRET_KEY signs the session cookie — change it in production!
  - Input is stripped and validated before any DB operation.
"""

from flask import Blueprint, request, jsonify, session
from models.database import (
    create_user,
    get_user_by_login,
    get_user_by_id,
    verify_password,
)
from utils.helpers import success, error

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_current_user() -> dict | None:
    """Return the logged-in user dict, or None."""
    uid = session.get("user_id")
    return get_user_by_id(uid) if uid else None


def login_required(fn):
    """Decorator: returns 401 if the user is not logged in."""
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not get_current_user():
            return error("Authentication required.", 401)
        return fn(*args, **kwargs)
    return wrapper


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@auth_bp.route("/register", methods=["POST"])
def register():
    """
    POST /auth/register
    Body JSON: { username, email, password }
    Returns: 201 on success, 400/409 on error.

    Validation:
      - username: 3–30 alphanumeric chars
      - email: must contain @
      - password: min 6 chars
    """
    data     = request.get_json(silent=True) or {}
    username = data.get("username", "").strip()
    email    = data.get("email",    "").strip().lower()
    password = data.get("password", "")

    # ── Validation ────────────────────────────────────────────────────────
    if not username or len(username) < 3:
        return error("Username must be at least 3 characters.")
    if len(username) > 30:
        return error("Username must be 30 characters or fewer.")
    if not username.replace("_", "").replace("-", "").isalnum():
        return error("Username may only contain letters, numbers, _ and -.")
    if not email or "@" not in email:
        return error("A valid email address is required.")
    if len(password) < 6:
        return error("Password must be at least 6 characters.")

    # ── Create user ───────────────────────────────────────────────────────
    user = create_user(username, email, password)
    if not user:
        return error("Username or email already registered.", 409)

    # Auto-login after registration
    session.permanent = True
    session["user_id"] = user["id"]

    return success(
        {"user": {"id": user["id"], "username": user["username"]}},
        message="Account created successfully.",
        status=201,
    )


@auth_bp.route("/login", methods=["POST"])
def login():
    """
    POST /auth/login
    Body JSON: { login, password }   (login = username OR email)
    """
    data     = request.get_json(silent=True) or {}
    login_id = data.get("login",    "").strip()
    password = data.get("password", "")

    if not login_id or not password:
        return error("Login and password are required.")

    user = get_user_by_login(login_id)
    if not user or not verify_password(user, password):
        return error("Invalid username/email or password.", 401)

    session.permanent = True
    session["user_id"] = user["id"]

    return success(
        {"user": {"id": user["id"], "username": user["username"]}},
        message="Logged in successfully.",
    )


@auth_bp.route("/logout", methods=["POST", "GET"])
def logout():
    """POST /auth/logout — clear the session."""
    session.clear()
    return success(message="Logged out.")


@auth_bp.route("/me")
def me():
    """GET /auth/me — return current user info or 401."""
    user = get_current_user()
    if not user:
        return error("Not authenticated.", 401)
    return success({"user": {"id": user["id"], "username": user["username"]}})
