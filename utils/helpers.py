"""
utils/helpers.py
================
Shared utility functions used across the application:
  - Response formatting
  - Input validation
  - Pagination helpers
  - Star-rating conversion
"""

from flask import jsonify
import math


def success(data: dict = None, message: str = "ok", status: int = 200):
    """Standard JSON success response."""
    payload = {"status": "success", "message": message}
    if data is not None:
        payload.update(data)
    return jsonify(payload), status


def error(message: str, status: int = 400):
    """Standard JSON error response."""
    return jsonify({"status": "error", "message": message}), status


def paginate(items: list, page: int, per_page: int) -> dict:
    """Slice a list and return pagination metadata."""
    total  = len(items)
    pages  = math.ceil(total / per_page) if per_page else 1
    start  = (page - 1) * per_page
    end    = start + per_page
    return {
        "items":    items[start:end],
        "total":    total,
        "page":     page,
        "pages":    pages,
        "per_page": per_page,
        "has_next": page < pages,
        "has_prev": page > 1,
    }


def validate_rating(value) -> float | None:
    """Return a valid 0.5–5.0 rating or None."""
    try:
        r = float(value)
        if 0.5 <= r <= 5.0:
            return round(r * 2) / 2   # snap to nearest 0.5
    except (TypeError, ValueError):
        pass
    return None


def stars_str(rating: float) -> str:
    """Convert numeric rating to Unicode star string for display."""
    full  = int(rating)
    half  = 1 if (rating - full) >= 0.5 else 0
    empty = 5 - full - half
    return "★" * full + "⯨" * half + "☆" * empty
