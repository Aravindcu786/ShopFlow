"""Shopping session, cart, weight-event ingestion, and payment REST APIs."""

from decimal import Decimal
import hmac
from flask import Blueprint, request, jsonify, session as flask_session
import logging

import config
from services.session_service import (
    close_stale_empty_sessions,
    complete_session,
    get_active_session,
    get_customer_history,
    get_session_by_id,
    process_payment,
)
from services.cart_service import get_cart
from services.time_utils import format_epoch_ist
from services.weight_event_service import process_weight_event, validate_weight_event_payload

shopping_api = Blueprint("shopping_api", __name__)
_logger = logging.getLogger(__name__)
_state_mgr = None
_pose_mgr = None


def set_state_manager(state_mgr):
    """Set the global state manager reference for production shopping APIs."""
    global _state_mgr
    _state_mgr = state_mgr


def set_pose_manager(pose_mgr):
    """Set the global pose manager reference for overlay sync on weight events."""
    global _pose_mgr
    _pose_mgr = pose_mgr


def _build_cart_summary(cart_data):
    """Build consistent cart payload including optional tax fields."""
    item_count = int(cart_data.get("item_count", 0) or 0)
    summary = {
        "items": cart_data.get("items", []),
        "item_count": item_count,
        "subtotal": cart_data.get("subtotal", "0.00"),
        "total": cart_data.get("total", "0.00"),
        "currency": cart_data.get("currency", "INR"),
        "currency_symbol": cart_data.get("currency_symbol", config.CURRENCY_SYMBOL),
    }
    if "tax" in cart_data:
        summary["tax"] = cart_data["tax"]
    if "tax_rate" in cart_data:
        summary["tax_rate"] = cart_data["tax_rate"]
    return summary


def _serialize_session_with_cart(session, cart_data):
    """Build consistent session JSON payload with empty-cart payment guard."""
    item_count = int(cart_data.get("item_count", 0) or 0)
    total_val = Decimal(str(cart_data.get("total", "0.00")))
    has_billable_items = item_count > 0 and total_val > Decimal("0.00")
    requires_payment = bool(has_billable_items and session.payment_status != "PAID")

    session_dict = session.to_dict()
    session_dict["requires_payment"] = requires_payment
    session_dict["bill_generated"] = has_billable_items
    session_dict["pending_payment"] = (
        {
            "session_id": session.session_id,
            "item_count": item_count,
            "total": cart_data.get("total", "0.00"),
            "currency": cart_data.get("currency", "INR"),
            "currency_symbol": cart_data.get("currency_symbol", config.CURRENCY_SYMBOL),
            "status": "PENDING_PAYMENT",
        }
        if requires_payment
        else None
    )
    session_dict["cart"] = _build_cart_summary(cart_data)
    return session_dict, has_billable_items


def _is_sensor_authorized() -> bool:
    """Authorize weight-event ingestion via admin session or X-API-Key header."""
    if flask_session.get("admin_logged_in"):
        return True
    expected_key = config.SENSOR_API_KEY
    if expected_key:
        provided_key = request.headers.get("X-API-Key", "")
        return bool(provided_key) and hmac.compare_digest(provided_key, expected_key)
    return bool(config.DEV_MODE)


@shopping_api.route("/api/shopping/customer/<customer_id>/active-session", methods=["GET"])
def active_session(customer_id: str):
    """Return the active shopping session and cart summary for a customer."""
    if not customer_id:
        return jsonify({"success": False, "message": "Customer ID is required"}), 400

    try:
        session = get_active_session(customer_id.strip())

        if not session:
            return jsonify({
                "success": True,
                "active": False,
                "session": None,
            }), 200

        cart_data = get_cart(session.session_id)
        session_dict, has_billable_items = _serialize_session_with_cart(session, cart_data)

        if session.status == "PENDING_PAYMENT" and not has_billable_items:
            complete_session(session.session_id, payment_status="NO_PURCHASE")
            if _state_mgr and _state_mgr.get_session_for_customer(session.customer_id) == session.session_id:
                _state_mgr.remove_session(session.customer_id)
            return jsonify({
                "success": True,
                "active": False,
                "session": None,
                "server_time_ist": format_epoch_ist(),
            }), 200

        return jsonify({
            "success": True,
            "active": True,
            "session": session_dict,
            "server_time_ist": format_epoch_ist(),
        }), 200

    except Exception as e:
        _logger.error(f"Active session lookup error: {e}", exc_info=True)
        return jsonify({"success": False, "message": "Failed to get session"}), 500


@shopping_api.route("/api/shopping/session/<session_id>", methods=["GET"])
def session_detail(session_id: str):
    """Return full session state including cart."""
    if not session_id:
        return jsonify({"success": False, "message": "Session ID is required"}), 400

    try:
        session = get_session_by_id(session_id.strip())

        if not session:
            return jsonify({"success": False, "message": "Session not found"}), 404

        cart_data = get_cart(session.session_id)
        session_dict, has_billable_items = _serialize_session_with_cart(session, cart_data)
        if session.status == "PENDING_PAYMENT" and not has_billable_items:
            complete_session(session.session_id, payment_status="NO_PURCHASE")
            session_dict, _ = _serialize_session_with_cart(session, cart_data)

        return jsonify({"success": True, "session": session_dict, "server_time_ist": format_epoch_ist()}), 200

    except Exception as e:
        _logger.error(f"Session detail error: {e}", exc_info=True)
        return jsonify({"success": False, "message": "Failed to get session"}), 500


@shopping_api.route("/api/shopping/session/<session_id>/cart", methods=["GET"])
def session_cart(session_id: str):
    """Return cart contents for a session."""
    if not session_id:
        return jsonify({"success": False, "message": "Session ID is required"}), 400

    try:
        cart_data = get_cart(session_id.strip())

        if not cart_data.get("success"):
            return jsonify(cart_data), 404

        return jsonify(cart_data), 200

    except Exception as e:
        _logger.error(f"Cart lookup error: {e}", exc_info=True)
        return jsonify({"success": False, "message": "Failed to get cart"}), 500


@shopping_api.route("/api/shopping/session/<session_id>/payment", methods=["POST"])
def payment(session_id: str):
    """Process payment for a shopping session.

    Server-authoritative: the client cannot simply declare payment complete.
    """
    if not session_id:
        return jsonify({"success": False, "message": "Session ID is required"}), 400

    data = request.get_json(silent=True) or {}
    payment_method = data.get("payment_method", "APP")

    try:
        result = process_payment(session_id.strip(), payment_method, state_mgr=_state_mgr)

        if not result.get("success"):
            return jsonify(result), 400

        _logger.info(f"[API] PAYMENT/CHECKOUT PROCESSED: session={session_id} method={payment_method}")
        return jsonify(result), 200

    except Exception as e:
        _logger.error(f"Payment error: {e}", exc_info=True)
        return jsonify({"success": False, "message": "Payment processing failed"}), 500


@shopping_api.route("/api/shopping/customer/<customer_id>/history", methods=["GET"])
def customer_history(customer_id: str):
    """Return shopping history for a customer."""
    if not customer_id:
        return jsonify({"success": False, "message": "Customer ID is required"}), 400

    try:
        sessions = get_customer_history(customer_id.strip())
        history_list = []
        for s in sessions:
            cart_data = get_cart(s.session_id)
            s_dict = s.to_dict()
            s_dict["item_count"] = cart_data.get("item_count", 0)
            s_dict["total"] = cart_data.get("total", "0.00")
            s_dict["subtotal"] = cart_data.get("subtotal", "0.00")
            s_dict["items"] = cart_data.get("items", [])
            history_list.append(s_dict)

        return jsonify({
            "success": True,
            "customer_id": customer_id,
            "sessions": history_list,
            "count": len(history_list),
            "timezone": "Asia/Kolkata",
            "server_time_ist": format_epoch_ist(),
        }), 200

    except Exception as e:
        _logger.error(f"Shopping history error: {e}", exc_info=True)
        return jsonify({"success": False, "message": "Failed to get shopping history"}), 500


@shopping_api.route("/api/shopping/sessions/cleanup-stale", methods=["POST"])
def cleanup_stale_sessions():
    """Close stale empty ACTIVE/PENDING_PAYMENT sessions (admin or dev authorized)."""
    if not _is_sensor_authorized():
        return jsonify({"success": False, "message": "Unauthorized"}), 401
    data = request.get_json(silent=True) or {}
    max_age = data.get("max_age_seconds")
    try:
        max_age_val = float(max_age) if max_age is not None else None
        closed = close_stale_empty_sessions(max_age_seconds=max_age_val, state_mgr=_state_mgr)
        return jsonify({"success": True, "closed_sessions": closed}), 200
    except Exception as e:
        _logger.error(f"Stale session cleanup error: {e}", exc_info=True)
        return jsonify({"success": False, "message": "Failed to clean stale sessions"}), 500


@shopping_api.route("/api/shopping/weight-event", methods=["POST"])
def ingest_weight_event():
    """Production endpoint to ingest a shelf weight-change event.

    Authorized when logged in as admin, presenting a valid X-API-Key matching
    SENSOR_API_KEY, or running in DEV_MODE without a configured SENSOR_API_KEY.
    """
    if not _is_sensor_authorized():
        return jsonify({"success": False, "message": "Unauthorized"}), 401

    data = request.get_json(silent=True)
    is_valid, err_msg = validate_weight_event_payload(data)
    if not is_valid:
        return jsonify({"success": False, "message": err_msg}), 400

    try:
        result = process_weight_event(data, state_mgr=_state_mgr, pose_mgr=_pose_mgr)
        status_code = 200 if result.get("success") else 422
        return jsonify(result), status_code
    except Exception as e:
        _logger.error(f"Weight event ingestion error: {e}", exc_info=True)
        return jsonify({"success": False, "message": "Weight event processing failed"}), 500
