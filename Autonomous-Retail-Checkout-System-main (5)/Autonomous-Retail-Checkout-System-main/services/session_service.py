"""Shopping session management service."""

import logging
import uuid
from decimal import Decimal
from typing import Optional, Dict, Any

import config
from database.connection import db
from database.models import ShoppingSession
from services.cart_service import get_cart
from services.time_utils import utc_now_naive, to_ist_iso, format_ist

logger = logging.getLogger(__name__)


def generate_session_id() -> str:
    """Generate a unique session ID."""
    return f"SESS-{uuid.uuid4().hex[:12].upper()}"


def complete_paid_sessions(customer_id: str, state_mgr=None) -> int:
    """Finalize any lingering PAID sessions for a customer as COMPLETED.

    Used when a customer starts a new visit or logs out/in after already paying,
    preventing stale PAID sessions from shadowing new shopping sessions.
    Unpaid ACTIVE or PENDING_PAYMENT sessions are left untouched.
    """
    if not customer_id:
        return 0

    paid_sessions = ShoppingSession.query.filter_by(
        customer_id=customer_id, status="PAID"
    ).all()
    if not paid_sessions:
        return 0

    now = utc_now_naive()
    paid_ids = set()
    try:
        for sess in paid_sessions:
            sess.status = "COMPLETED"
            sess.exit_allowed = True
            sess.exit_detected_at = sess.exit_detected_at or now
            sess.completed_at = sess.completed_at or now
            sess.updated_at = now
            paid_ids.add(sess.session_id)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        logger.error(f"[SESSION] Error completing paid sessions for {customer_id}: {e}")
        return 0

    if state_mgr:
        current_sid = state_mgr.get_session_for_customer(customer_id)
        if current_sid in paid_ids:
            state_mgr.remove_session(customer_id)

    logger.info(
        f"[SESSION] Finalized {len(paid_ids)} lingering PAID session(s) for {customer_id}: {sorted(paid_ids)}"
    )
    return len(paid_ids)


def close_stale_empty_sessions(
    max_age_seconds: Optional[float] = None,
    state_mgr=None,
) -> int:
    """Close lingering empty ACTIVE or PENDING_PAYMENT sessions cleanly as NO_PURCHASE.

    Called on server startup (max_age_seconds=None) so empty sessions from prior runs
    never stay ACTIVE across restarts, and periodically/on-demand with an age threshold.
    """
    candidates = ShoppingSession.query.filter(
        ShoppingSession.status.in_(["ACTIVE", "PENDING_PAYMENT"])
    ).all()
    if not candidates:
        return 0

    now = utc_now_naive()
    closed_ids = []
    try:
        for sess in candidates:
            if max_age_seconds is not None and max_age_seconds > 0:
                ref_time = sess.updated_at or sess.started_at
                if ref_time is not None and (now - ref_time).total_seconds() < max_age_seconds:
                    continue
            is_empty, _, _ = _is_cart_empty(sess.session_id)
            if not is_empty:
                continue
            sess.status = "COMPLETED"
            sess.payment_status = "NO_PURCHASE"
            sess.exit_allowed = True
            sess.completed_at = sess.completed_at or now
            sess.updated_at = now
            closed_ids.append((sess.customer_id, sess.session_id))

        if closed_ids:
            db.session.commit()
    except Exception as e:
        db.session.rollback()
        logger.error(f"[SESSION] Error closing stale empty sessions: {e}")
        return 0

    if state_mgr:
        for cust_id, sid in closed_ids:
            if state_mgr.get_session_for_customer(cust_id) == sid:
                state_mgr.remove_session(cust_id)

    if closed_ids:
        logger.info(
            f"[SESSION] Closed {len(closed_ids)} stale empty session(s): "
            f"{[sid for _, sid in closed_ids]}"
        )
    return len(closed_ids)


def get_or_create_active_session(
    customer_id: str,
    camera1_track_id: Optional[int] = None,
    state_mgr=None,
) -> Dict[str, Any]:
    """Get existing active session or create a new one for the customer.

    Thread-safe: uses database uniqueness to prevent duplicates.
    If the customer already has a non-stale ACTIVE or non-empty PENDING_PAYMENT session, returns it.
    Otherwise closes any stale empty / lingering PAID sessions and creates a new ACTIVE session.
    """
    try:
        now = utc_now_naive()
        stale_timeout = float(getattr(config, "STALE_SESSION_TIMEOUT_SECONDS", 7200.0))

        existing = ShoppingSession.query.filter_by(
            customer_id=customer_id, status="ACTIVE"
        ).order_by(ShoppingSession.started_at.desc(), ShoppingSession.id.desc()).first()

        if existing:
            ref_time = existing.updated_at or existing.started_at
            age_s = (now - ref_time).total_seconds() if ref_time else 0.0
            is_empty, _, _ = _is_cart_empty(existing.session_id)
            if is_empty and age_s > stale_timeout:
                existing.status = "COMPLETED"
                existing.payment_status = "NO_PURCHASE"
                existing.exit_allowed = True
                existing.completed_at = existing.completed_at or now
                existing.updated_at = now
                db.session.commit()
                if state_mgr and state_mgr.get_session_for_customer(customer_id) == existing.session_id:
                    state_mgr.remove_session(customer_id)
                logger.info(
                    f"[SESSION] Closed stale empty ACTIVE session {existing.session_id} "
                    f"(age={age_s:.0f}s) before creating new session for {customer_id}"
                )
            else:
                if camera1_track_id is not None and existing.camera1_track_id != camera1_track_id:
                    existing.camera1_track_id = camera1_track_id
                    existing.updated_at = now
                    db.session.commit()
                return {"session": existing, "created": False}

        pending = ShoppingSession.query.filter_by(
            customer_id=customer_id, status="PENDING_PAYMENT"
        ).order_by(ShoppingSession.started_at.desc(), ShoppingSession.id.desc()).first()
        if pending:
            is_empty, _, _ = _is_cart_empty(pending.session_id)
            if is_empty:
                pending.status = "COMPLETED"
                pending.payment_status = "NO_PURCHASE"
                pending.exit_allowed = True
                pending.completed_at = pending.completed_at or now
                pending.updated_at = now
                db.session.commit()
                if state_mgr and state_mgr.get_session_for_customer(customer_id) == pending.session_id:
                    state_mgr.remove_session(customer_id)
                logger.info(
                    f"[SESSION] Closed stale ₹0 PENDING_PAYMENT session {pending.session_id} for {customer_id}"
                )
            else:
                return {"session": pending, "created": False}

        complete_paid_sessions(customer_id, state_mgr=state_mgr)

        session_id = generate_session_id()
        new_session = ShoppingSession(
            session_id=session_id,
            customer_id=customer_id,
            status="ACTIVE",
            camera1_track_id=camera1_track_id,
            payment_status="PENDING",
            exit_allowed=False,
        )
        db.session.add(new_session)
        db.session.commit()

        logger.info(f"[SESSION] SESSION CREATED: {session_id} for customer {customer_id}")
        return {"session": new_session, "created": True}

    except Exception as e:
        db.session.rollback()
        logger.error(f"[SESSION] Error creating session for {customer_id}: {e}")
        raise


def get_active_session(customer_id: str) -> Optional[ShoppingSession]:
    """Get the active, pending-payment, or awaiting-exit paid session for a customer.

    Prioritizes ACTIVE and PENDING_PAYMENT sessions over PAID sessions and
    orders newest-first so an older PAID session never shadows a new visit.
    Automatically closes stale ₹0 PENDING_PAYMENT or expired empty ACTIVE sessions.
    """
    now = utc_now_naive()
    stale_timeout = float(getattr(config, "STALE_SESSION_TIMEOUT_SECONDS", 7200.0))

    active_or_pending_list = ShoppingSession.query.filter(
        ShoppingSession.customer_id == customer_id,
        ShoppingSession.status.in_(["ACTIVE", "PENDING_PAYMENT"]),
    ).order_by(ShoppingSession.started_at.desc(), ShoppingSession.id.desc()).all()

    for sess in active_or_pending_list:
        is_empty, _, _ = _is_cart_empty(sess.session_id)
        if sess.status == "PENDING_PAYMENT" and is_empty:
            sess.status = "COMPLETED"
            sess.payment_status = "NO_PURCHASE"
            sess.exit_allowed = True
            sess.completed_at = sess.completed_at or now
            sess.updated_at = now
            db.session.commit()
            logger.info(f"[SESSION] Auto-closed empty PENDING_PAYMENT session {sess.session_id}")
            continue
        ref_time = sess.updated_at or sess.started_at
        age_s = (now - ref_time).total_seconds() if ref_time else 0.0
        if sess.status == "ACTIVE" and is_empty and age_s > stale_timeout:
            sess.status = "COMPLETED"
            sess.payment_status = "NO_PURCHASE"
            sess.exit_allowed = True
            sess.completed_at = sess.completed_at or now
            sess.updated_at = now
            db.session.commit()
            logger.info(f"[SESSION] Auto-closed stale empty ACTIVE session {sess.session_id} (age={age_s:.0f}s)")
            continue
        return sess

    return ShoppingSession.query.filter_by(
        customer_id=customer_id,
        status="PAID",
    ).order_by(ShoppingSession.started_at.desc(), ShoppingSession.id.desc()).first()


def get_session_by_id(session_id: str) -> Optional[ShoppingSession]:
    """Retrieve a session by its session_id."""
    return ShoppingSession.query.filter_by(session_id=session_id).first()


def get_customer_history(customer_id: str):
    """Retrieve all shopping sessions for a customer, newest first."""
    return ShoppingSession.query.filter_by(
        customer_id=customer_id
    ).order_by(ShoppingSession.started_at.desc()).all()


def _is_cart_empty(session_id: str) -> tuple[bool, int, Decimal]:
    """Return (is_empty, item_count, total_decimal) for a shopping session."""
    cart = get_cart(session_id)
    if not cart.get("success"):
        return True, 0, Decimal("0.00")
    item_count = int(cart.get("item_count", 0) or 0)
    try:
        total = Decimal(str(cart.get("total", "0.00")))
    except Exception:
        total = Decimal("0.00")
    return (item_count <= 0 or total <= Decimal("0.00")), item_count, total


def process_payment(session_id: str, payment_method: str = "APP", state_mgr=None) -> Dict[str, Any]:
    """Process payment for a shopping session. Server-authoritative with empty-cart guard."""
    session = get_session_by_id(session_id)
    if not session:
        return {"success": False, "message": "Session not found"}

    if session.status not in ("ACTIVE", "PENDING_PAYMENT"):
        return {"success": False, "message": f"Session is {session.status}, cannot process payment"}

    is_empty, item_count, total = _is_cart_empty(session_id)
    if is_empty:
        now = utc_now_naive()
        try:
            session.status = "COMPLETED"
            session.payment_status = "NO_PURCHASE"
            session.exit_allowed = True
            session.completed_at = session.completed_at or now
            session.updated_at = now
            db.session.commit()
            if state_mgr:
                state_mgr.remove_session(session.customer_id)
            logger.info(
                f"[SESSION] EMPTY CART GUARD: {session_id} closed cleanly without Payment Pending or ₹0 bill"
            )
            return {
                "success": True,
                "session_id": session_id,
                "status": "COMPLETED",
                "payment_status": "NO_PURCHASE",
                "exit_allowed": True,
                "bill_generated": False,
                "completed_at": to_ist_iso(session.completed_at),
                "completed_at_ist": format_ist(session.completed_at),
                "message": "Cart is empty — session closed with no payment required",
            }
        except Exception as e:
            db.session.rollback()
            logger.error(f"[SESSION] Empty-cart close error for {session_id}: {e}")
            return {"success": False, "message": "Failed to close empty session"}

    if session.payment_status == "PAID":
        return {"success": True, "session_id": session_id, "payment_status": "PAID",
                "exit_allowed": session.exit_allowed, "bill_generated": True, "message": "Already paid"}

    try:
        now = utc_now_naive()
        session.status = "PAID"
        session.payment_status = "PAID"
        session.exit_allowed = True
        session.updated_at = now
        db.session.commit()

        logger.info(f"[SESSION] PAYMENT SUCCESSFUL: {session_id} via {payment_method} (₹{total})")
        return {
            "success": True,
            "session_id": session_id,
            "payment_status": "PAID",
            "exit_allowed": True,
            "bill_generated": True,
            "item_count": item_count,
            "total": str(total),
            "updated_at": to_ist_iso(session.updated_at),
            "updated_at_ist": format_ist(session.updated_at),
        }
    except Exception as e:
        db.session.rollback()
        logger.error(f"[SESSION] Payment error for {session_id}: {e}")
        return {"success": False, "message": "Payment processing failed"}


def complete_session(session_id: str, payment_status: Optional[str] = None) -> Dict[str, Any]:
    """Mark a session as completed (customer has exited)."""
    session = get_session_by_id(session_id)
    if not session:
        return {"success": False, "message": "Session not found"}

    try:
        now = utc_now_naive()
        session.status = "COMPLETED"
        if payment_status is not None:
            session.payment_status = payment_status
        session.exit_allowed = True
        session.exit_detected_at = session.exit_detected_at or now
        session.completed_at = now
        session.updated_at = now
        db.session.commit()

        logger.info(f"[SESSION] SESSION COMPLETED: {session_id}")
        return {
            "success": True,
            "session_id": session_id,
            "status": "COMPLETED",
            "completed_at": to_ist_iso(session.completed_at),
            "completed_at_ist": format_ist(session.completed_at),
        }
    except Exception as e:
        db.session.rollback()
        logger.error(f"[SESSION] Complete error for {session_id}: {e}")
        return {"success": False, "message": "Failed to complete session"}


def handle_exit_detection(customer_id: str, state_mgr=None) -> Dict[str, Any]:
    """Handle exit detection for a verified customer.

    - Empty cart (item_count == 0 or total <= 0): skip Payment Pending / ₹0 bill,
      close session cleanly, and allow immediate exit.
    - Paid session: complete session and allow exit.
    - Unpaid non-empty cart: transition to PENDING_PAYMENT and block exit.
    """
    session = get_active_session(customer_id)
    if not session:
        logger.warning(f"[SESSION] EXIT ATTEMPT: No active session for {customer_id}")
        return {"exit_allowed": False, "reason": "no_active_session"}

    is_empty, item_count, total = _is_cart_empty(session.session_id)
    if is_empty and session.payment_status != "PAID":
        if state_mgr and hasattr(state_mgr, "evaluate_exit_cart_guard"):
            state_mgr.evaluate_exit_cart_guard(customer_id, item_count, float(total))
        result = complete_session(session.session_id, payment_status="NO_PURCHASE")
        if state_mgr:
            state_mgr.remove_session(customer_id)
        logger.info(
            f"[SESSION] EXIT ALLOWED (EMPTY CART): {customer_id} session {session.session_id} "
            "— skipped Payment Pending & ₹0 bill"
        )
        return {
            "exit_allowed": True,
            "session_id": session.session_id,
            "status": "COMPLETED",
            "payment_status": "NO_PURCHASE",
            "reason": "empty_cart_no_purchase",
            "bill_generated": False,
            "completed_at": result.get("completed_at"),
            "completed_at_ist": result.get("completed_at_ist"),
        }

    if session.payment_status == "PAID":
        result = complete_session(session.session_id)
        if state_mgr:
            state_mgr.remove_session(customer_id)
        logger.info(f"[SESSION] EXIT ALLOWED: {customer_id} session {session.session_id}")
        return {
            "exit_allowed": True,
            "session_id": session.session_id,
            "status": "COMPLETED",
            "payment_status": "PAID",
            "bill_generated": True,
            "completed_at": result.get("completed_at"),
            "completed_at_ist": result.get("completed_at_ist"),
        }

    now = utc_now_naive()
    session.status = "PENDING_PAYMENT"
    session.exit_detected_at = now
    session.updated_at = now
    db.session.commit()
    logger.warning(
        f"[SESSION] EXIT BLOCKED (PAYMENT PENDING): {customer_id} session {session.session_id} "
        f"— items={item_count}, total=₹{total}, payment_status={session.payment_status}"
    )
    return {
        "exit_allowed": False,
        "session_id": session.session_id,
        "status": "PENDING_PAYMENT",
        "payment_status": session.payment_status,
        "reason": "payment_required",
        "bill_generated": True,
        "item_count": item_count,
        "total": str(total),
        "exit_detected_at": to_ist_iso(session.exit_detected_at),
        "exit_detected_at_ist": format_ist(session.exit_detected_at),
    }
