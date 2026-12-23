"""Unit tests for shopping session re-entry, PAID session finalization, and logout/login cleanup."""

import unittest
import uuid
from unittest.mock import patch

from flask import Flask

from api.auth import auth_api, set_runtime_managers
from api.shopping import shopping_api, set_state_manager
from ai.entry_face_manager import EntryFaceManager, FaceMatchState, TrackProfile
from database.connection import db
from database.models import (
    Product,
    SensorProductMapping,
    ShoppingCartItem,
    ShoppingSession,
    WeightEvent,
)
from services.cart_service import add_item, remove_item
from services.product_service import seed_test_data
from services.session_service import (
    complete_paid_sessions,
    get_active_session,
    get_or_create_active_session,
    get_session_by_id,
    handle_exit_detection,
    process_payment,
)
from state_manager import GlobalStateManager


class SessionReentryTestCase(unittest.TestCase):
    """Verify PAID sessions never block subsequent shopping visits or logout/login flows."""

    @classmethod
    def setUpClass(cls):
        cls.app = Flask(__name__)
        cls.app.config["TESTING"] = True
        cls.app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        cls.app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
        db.init_app(cls.app)
        cls.app.register_blueprint(auth_api)
        cls.app.register_blueprint(shopping_api)

        with cls.app.app_context():
            for model in (
                ShoppingSession,
                Product,
                SensorProductMapping,
                ShoppingCartItem,
                WeightEvent,
            ):
                model.__table__.create(bind=db.engine, checkfirst=True)
            seed_test_data()

        cls.client = cls.app.test_client()

    def setUp(self):
        self.ctx = self.app.app_context()
        self.ctx.push()
        self.state_mgr = GlobalStateManager()
        self.entry_face_mgr = EntryFaceManager(state_mgr=self.state_mgr)
        set_state_manager(self.state_mgr)
        set_runtime_managers(state_mgr=self.state_mgr, entry_face_mgr=self.entry_face_mgr)

    def tearDown(self):
        db.session.rollback()
        set_runtime_managers(None, None)
        set_state_manager(None)
        self.ctx.pop()

    def test_reentry_completes_lingering_paid_session_and_prioritizes_new_active(self):
        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        s1 = get_or_create_active_session(cid, camera1_track_id=1, state_mgr=self.state_mgr)["session"]
        self.state_mgr.register_session(cid, s1.session_id, camera1_track_id=1)
        self.assertTrue(add_item(s1.session_id, "PRODUCT_001", quantity=1)["success"])

        pay_res = process_payment(s1.session_id, "APP", state_mgr=self.state_mgr)
        self.assertTrue(pay_res["success"])
        self.assertEqual(get_session_by_id(s1.session_id).status, "PAID")

        # Customer cannot mutate an already PAID session
        self.assertFalse(add_item(s1.session_id, "PRODUCT_001", quantity=1)["success"])
        self.assertFalse(remove_item(s1.session_id, "PRODUCT_001", quantity=1)["success"])

        # Customer re-enters store (new track) without having triggered Exit ROI
        s2_res = get_or_create_active_session(cid, camera1_track_id=2, state_mgr=self.state_mgr)
        self.assertTrue(s2_res["created"])
        s2 = s2_res["session"]
        self.assertNotEqual(s2.session_id, s1.session_id)
        self.assertEqual(s2.status, "ACTIVE")

        # Prior PAID session is now COMPLETED; active-session API returns the new ACTIVE session
        self.assertEqual(get_session_by_id(s1.session_id).status, "COMPLETED")
        self.assertEqual(get_active_session(cid).session_id, s2.session_id)

        resp = self.client.get(f"/api/shopping/customer/{cid}/active-session")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["active"])
        self.assertEqual(body["session"]["session_id"], s2.session_id)
        self.assertEqual(body["session"]["status"], "ACTIVE")
        self.assertFalse(body["session"]["exit_allowed"])

    def test_get_active_session_never_shadows_active_with_legacy_paid_row(self):
        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        paid_sess = ShoppingSession(
            session_id=f"SESS-OLD-{uuid.uuid4().hex[:6]}",
            customer_id=cid,
            status="PAID",
            payment_status="PAID",
            exit_allowed=True,
        )
        active_sess = ShoppingSession(
            session_id=f"SESS-NEW-{uuid.uuid4().hex[:6]}",
            customer_id=cid,
            status="ACTIVE",
            payment_status="PENDING",
            exit_allowed=False,
        )
        db.session.add(paid_sess)
        db.session.flush()
        db.session.add(active_sess)
        db.session.commit()

        resolved = get_active_session(cid)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.session_id, active_sess.session_id)

    def test_logout_completes_paid_session_and_releases_entry_track_but_preserves_unpaid(self):
        # 1. Paid customer logs out -> PAID session completes & EntryFaceManager track released
        cid_paid = f"CUST_{uuid.uuid4().hex[:6]}"
        s_paid = get_or_create_active_session(cid_paid, camera1_track_id=10, state_mgr=self.state_mgr)["session"]
        self.state_mgr.register_session(cid_paid, s_paid.session_id, camera1_track_id=10)
        add_item(s_paid.session_id, "PRODUCT_001", quantity=1)
        process_payment(s_paid.session_id, "APP", state_mgr=self.state_mgr)

        prof = TrackProfile(10)
        prof.state = FaceMatchState.ACCEPTED
        prof.customer_id = cid_paid
        self.entry_face_mgr._profiles[10] = prof

        resp = self.client.post("/api/auth/logout", json={"customer_id": cid_paid})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["completed_sessions"], 1)
        self.assertEqual(get_session_by_id(s_paid.session_id).status, "COMPLETED")
        self.assertIsNone(self.state_mgr.get_session_for_customer(cid_paid))
        self.assertNotIn(10, self.entry_face_mgr._profiles)

        resp_active = self.client.get(f"/api/shopping/customer/{cid_paid}/active-session")
        self.assertFalse(resp_active.get_json()["active"])

        # 2. Unpaid customer logs out -> ACTIVE session is NOT closed
        cid_unpaid = f"CUST_{uuid.uuid4().hex[:6]}"
        s_unpaid = get_or_create_active_session(cid_unpaid, camera1_track_id=20, state_mgr=self.state_mgr)["session"]
        self.state_mgr.register_session(cid_unpaid, s_unpaid.session_id, camera1_track_id=20)
        add_item(s_unpaid.session_id, "PRODUCT_001", quantity=1)

        resp2 = self.client.post("/api/auth/logout", json={"customer_id": cid_unpaid})
        self.assertEqual(resp2.status_code, 200)
        self.assertEqual(resp2.get_json()["completed_sessions"], 0)
        self.assertEqual(get_session_by_id(s_unpaid.session_id).status, "ACTIVE")
        self.assertEqual(self.state_mgr.get_session_for_customer(cid_unpaid), s_unpaid.session_id)

        # Unpaid customer still blocked at exit
        exit_res = handle_exit_detection(cid_unpaid, self.state_mgr)
        self.assertFalse(exit_res["exit_allowed"])

    def test_login_also_cleans_up_stale_paid_session(self):
        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        s1 = get_or_create_active_session(cid, camera1_track_id=30, state_mgr=self.state_mgr)["session"]
        self.state_mgr.register_session(cid, s1.session_id, camera1_track_id=30)
        add_item(s1.session_id, "PRODUCT_001", quantity=1)
        process_payment(s1.session_id, "APP", state_mgr=self.state_mgr)

        with patch("api.auth.login_customer") as mock_login:
            mock_login.return_value = {
                "success": True,
                "customer_id": cid,
                "first_name": "Test",
                "last_name": "User",
                "email": "test@example.com",
            }
            resp = self.client.post(
                "/api/auth/login",
                json={"email": "test@example.com", "password": "secret123"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.get_json()["success"])

        self.assertEqual(get_session_by_id(s1.session_id).status, "COMPLETED")
        self.assertIsNone(get_active_session(cid))

    def test_shelf_fusion_starts_new_session_if_previous_was_paid(self):
        from services.shelf_fusion_runtime import ShelfFusionRuntime

        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        s1 = get_or_create_active_session(cid, camera1_track_id=40, state_mgr=self.state_mgr)["session"]
        self.state_mgr.register_session(cid, s1.session_id, camera1_track_id=40)
        add_item(s1.session_id, "PRODUCT_001", quantity=1)
        process_payment(s1.session_id, "APP", state_mgr=self.state_mgr)

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            resolved_sid = runtime._resolve_modifiable_session_id(cid)
            self.assertIsNotNone(resolved_sid)
            self.assertNotEqual(resolved_sid, s1.session_id)
            self.assertEqual(get_session_by_id(s1.session_id).status, "COMPLETED")
            self.assertEqual(get_session_by_id(resolved_sid).status, "ACTIVE")
            self.assertEqual(self.state_mgr.get_session_for_customer(cid), resolved_sid)
        finally:
            runtime.stop()


if __name__ == "__main__":
    unittest.main()
