from flask import Blueprint, request, jsonify
import logging

from services.customer_service import login_customer
from services.session_service import complete_paid_sessions, get_active_session

auth_api = Blueprint("auth_api", __name__)
_logger = logging.getLogger(__name__)
_state_mgr = None
_entry_face_mgr = None


def set_runtime_managers(state_mgr=None, entry_face_mgr=None):
    """Set runtime state and entry face manager references for auth lifecycle hooks."""
    global _state_mgr, _entry_face_mgr
    _state_mgr = state_mgr
    _entry_face_mgr = entry_face_mgr


@auth_api.route("/api/auth/login", methods=["POST"])
def login():
    """Authenticate customer credentials and return user details."""
    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "success": False,
            "message": "Request body is required"
        }), 400

    email = data.get("email")
    password = data.get("password")

    if not email:
        return jsonify({
            "success": False,
            "message": "Email is required"
        }), 400

    if not password:
        return jsonify({
            "success": False,
            "message": "Password is required"
        }), 400

    try:
        result = login_customer(email, password)

        if not result["success"]:
            return jsonify(result), 401

        customer_id = result.get("customer_id")
        if customer_id:
            try:
                completed = complete_paid_sessions(customer_id, state_mgr=_state_mgr)
                if completed and _entry_face_mgr is not None:
                    _entry_face_mgr.release_customer(customer_id)
            except Exception as sess_exc:
                _logger.warning(f"Post-login paid-session cleanup skipped: {sess_exc}")

        return jsonify(result), 200

    except Exception as e:
        _logger.error(f"Login error: {e}", exc_info=True)
        return jsonify({
            "success": False,
            "message": "Login failed"
        }), 500


@auth_api.route("/api/auth/logout", methods=["POST"])
def logout():
    """Finalize any lingering PAID session when a customer logs out."""
    data = request.get_json(silent=True) or {}
    customer_id = (data.get("customer_id") or "").strip()

    completed = 0
    if customer_id:
        try:
            completed = complete_paid_sessions(customer_id, state_mgr=_state_mgr)
            if _entry_face_mgr is not None and get_active_session(customer_id) is None:
                _entry_face_mgr.release_customer(customer_id)
        except Exception as e:
            _logger.error(f"Logout cleanup error for {customer_id}: {e}", exc_info=True)
            return jsonify({
                "success": False,
                "message": "Logout cleanup failed"
            }), 500

    return jsonify({
        "success": True,
        "completed_sessions": completed,
    }), 200
