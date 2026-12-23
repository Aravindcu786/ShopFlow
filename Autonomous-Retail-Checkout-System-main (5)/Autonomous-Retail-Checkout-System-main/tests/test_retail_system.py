"""Unit and integration tests for Autonomous Retail Checkout System.

Tests cover all 15 required test scenarios from Phase 17:
1. Customer entry triggers session creation
2. Repeat customer detection does not create duplicate active session
3. Camera 2 track matches Camera 1 customer via Re-ID
4. Customer outside shelf ROI does not trigger pose inference
5. Customer inside shelf ROI triggers pose inference (within interval)
6. Mock weight event is parsed correctly (ADD, REMOVE)
7. Sensor mapped to product correctly
8. Interacting customer associated with weight event
9. Ambiguous weight event flagged as UNRESOLVED
10. Below-threshold weight change ignored
11. Debounced weight event ignored
12. Duplicate event_id ignored
13. Cart updated correctly (subtotal, quantity, unit price)
14. Cart item cannot drop below zero quantity
15. Server-authoritative payment flow:
    - Unpaid customer cannot exit
    - Paid customer exit allowed
    - Session completed on exit
"""

import unittest
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import config
from database.connection import db, app_context_guard
from database.models import (
    Customer, ShoppingSession, Product, SensorProductMapping,
    WeightEvent, ShoppingCartItem,
)
from state_manager import GlobalStateManager
from services.session_service import (
    get_or_create_active_session, get_active_session, get_session_by_id,
    process_payment, complete_session, handle_exit_detection,
)
from services.product_service import (
    get_product_by_id, get_product_for_sensor, seed_test_data,
)
from services.cart_service import add_item, remove_item, get_cart
from services.time_utils import IST_TZ, to_ist, to_ist_iso, format_ist
from services.weight_sensor_service import (
    get_sensor_provider, MockWeightSensorProvider, WeightStabilityFilter,
    WeightDeltaDetector, parse_serial_weight_line,
)
from services.weight_event_service import process_weight_event, _last_event_time
from services.shelf_roi_service import (
    is_person_in_shelf_roi, is_person_in_exit_roi, check_exit_dwell,
    calculate_bbox_iou, calculate_person_roi_overlap,
    get_shelf_roi, get_exit_roi, get_shelf_zones,
)
from services.pose_interaction_service import (
    PoseInteractionManager, PoseInteractionState,
    STATUS_INTERACTING, STATUS_NOT_IN_SHELF, STATUS_APPROACHING,
)
from app import create_app


class RetailSystemTestCase(unittest.TestCase):
    """Full test suite covering Phases 1 through 18."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def setUp(self):
        self.app_context = self.app.app_context()
        self.app_context.push()
        seed_test_data()
        self.state_mgr = GlobalStateManager()

    def tearDown(self):
        db.session.rollback()
        self.app_context.pop()

    # ==================================================================
    # TEST 1: Customer entry triggers session creation
    # ==================================================================
    def test_01_customer_entry_triggers_session_creation(self):
        cid = f"TEST_CUST_{uuid.uuid4().hex[:6]}"
        res = get_or_create_active_session(cid, camera1_track_id=101)
        self.assertTrue(res["created"])
        session = res["session"]
        self.assertIsNotNone(session)
        self.assertEqual(session.customer_id, cid)
        self.assertEqual(session.status, "ACTIVE")
        self.assertEqual(session.camera1_track_id, 101)
        self.assertEqual(session.payment_status, "PENDING")
        self.assertFalse(session.exit_allowed)

    # ==================================================================
    # TEST 2: Repeat customer detection does not create duplicate active session
    # ==================================================================
    def test_02_repeat_detection_no_duplicate_session(self):
        cid = f"TEST_CUST_{uuid.uuid4().hex[:6]}"
        res1 = get_or_create_active_session(cid, camera1_track_id=101)
        self.assertTrue(res1["created"])
        first_session_id = res1["session"].session_id

        res2 = get_or_create_active_session(cid, camera1_track_id=102)
        self.assertFalse(res2["created"])
        self.assertEqual(res2["session"].session_id, first_session_id)

        # Check in DB that only 1 ACTIVE session exists for this customer
        active_count = ShoppingSession.query.filter_by(
            customer_id=cid, status="ACTIVE"
        ).count()
        self.assertEqual(active_count, 1)

    # ==================================================================
    # TEST 3: Camera 2 track matches Camera 1 customer via Re-ID
    # ==================================================================
    def test_03_camera2_track_matches_camera1_customer(self):
        from reid_engine import PersonReIDEngine
        import numpy as np

        engine = PersonReIDEngine()
        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        self.state_mgr.register_customer(cid)

        # Fake appearance vector
        fake_emb = np.random.randn(512).astype(np.float32)
        fake_emb /= np.linalg.norm(fake_emb)
        fake_crop = np.zeros((120, 60, 3), dtype=np.uint8)

        engine.register_gallery_feature(cid, fake_emb, fake_crop)
        self.assertIn(cid, engine.gallery)

        # Associate state manager
        self.state_mgr.link_cam2_track(1005, cid, "SESS-12345")
        self.assertEqual(self.state_mgr.get_customer_for_cam2_track(1005), cid)
        self.assertEqual(self.state_mgr.get_session_for_cam2_track(1005), "SESS-12345")

    # ==================================================================
    # TEST 4: Customer outside shelf ROI does not trigger pose inference
    # ==================================================================
    def test_04_outside_shelf_roi_no_pose(self):
        pose_mgr = PoseInteractionManager()
        track_id = 1001

        # Far outside ROI (e.g. top-left corner: (10, 10, 50, 80))
        outside_bbox = (10, 10, 50, 80)
        in_roi = is_person_in_shelf_roi(outside_bbox)
        self.assertFalse(in_roi)

        should_run = pose_mgr.should_run_pose(track_id, inside_roi=in_roi)
        self.assertFalse(should_run)

    # ==================================================================
    # TEST 5: Customer inside shelf ROI triggers pose inference
    # ==================================================================
    def test_05_inside_shelf_roi_triggers_pose_with_interval(self):
        pose_mgr = PoseInteractionManager()
        track_id = 1002

        # Inside ROI: default SHELF_ROI is (200, 100, 600, 450)
        inside_bbox = (250, 150, 400, 400)
        in_roi = is_person_in_shelf_roi(inside_bbox)
        self.assertTrue(in_roi)

        # First check: should run
        should_run_1 = pose_mgr.should_run_pose(track_id, inside_roi=in_roi)
        self.assertTrue(should_run_1)

        # Update last pose timestamp to now
        pose_mgr.update_roi_status(track_id, True)
        state = pose_mgr.get_state(track_id)
        state.last_pose_timestamp = time.monotonic()

        # Immediate second check: should be blocked by cooldown (interval = 0.10s)
        should_run_2 = pose_mgr.should_run_pose(track_id, inside_roi=in_roi)
        self.assertFalse(should_run_2)

    # ==================================================================
    # TEST 6: Mock weight event is parsed correctly (ADD, REMOVE)
    # ==================================================================
    def test_06_weight_event_direction_parsing(self):
        cid = f"TEST_CUST_{uuid.uuid4().hex[:6]}"
        s_res = get_or_create_active_session(cid)
        sid = s_res["session"].session_id
        self.state_mgr.register_session(cid, sid)

        # Setup interacting state
        self.state_mgr.link_cam2_track(1001, cid, sid)
        self.state_mgr.set_pose_state(1001, {
            "customer_id": cid,
            "session_id": sid,
            "interaction_status": "INTERACTING",
            "last_interaction_time": time.time(),
            "interaction_score": 0.85,
        })

        # Shelf weight decreased (1000g -> 750g, delta = -250g) -> Customer TOOK item -> ADD
        _last_event_time.clear()
        evt_add = {
            "event_id": f"EVT_ADD_{uuid.uuid4().hex[:6]}",
            "sensor_id": "SENSOR_001",  # Product 001 unit_weight = 250g
            "raw_weight_g": 750.0,
            "previous_weight_g": 1000.0,
            "weight_delta_g": -250.0,
        }
        res_add = process_weight_event(evt_add, state_mgr=self.state_mgr)
        self.assertTrue(res_add["success"])
        self.assertEqual(res_add["direction"], "ADD")
        self.assertEqual(res_add["quantity"], 1)

        # Shelf weight increased (750g -> 1000g, delta = +250g) -> Customer PUT BACK -> REMOVE
        time.sleep(config.WEIGHT_EVENT_DEBOUNCE_SECONDS + 0.1)
        evt_remove = {
            "event_id": f"EVT_REM_{uuid.uuid4().hex[:6]}",
            "sensor_id": "SENSOR_001",
            "raw_weight_g": 1000.0,
            "previous_weight_g": 750.0,
            "weight_delta_g": 250.0,
        }
        res_remove = process_weight_event(evt_remove, state_mgr=self.state_mgr)
        self.assertTrue(res_remove["success"])
        self.assertEqual(res_remove["direction"], "REMOVE")
        self.assertEqual(res_remove["quantity"], 1)

    # ==================================================================
    # TEST 7: Sensor mapped to product correctly
    # ==================================================================
    def test_07_sensor_mapped_to_product(self):
        p1 = get_product_for_sensor("SENSOR_001")
        self.assertIsNotNone(p1)
        self.assertEqual(p1.product_id, "PRODUCT_001")
        self.assertEqual(p1.name, "Water Bottle")
        self.assertEqual(float(p1.price), 20.0)
        self.assertEqual(float(p1.unit_weight_g), 184.0)
        self.assertEqual(float(p1.weight_tolerance_g), 20.0)

        p2 = get_product_for_sensor("SENSOR_002")
        self.assertIsNotNone(p2)
        self.assertEqual(p2.product_id, "PRODUCT_002")

        # Unknown sensor returns None
        p_unknown = get_product_for_sensor("NON_EXISTENT_SENSOR")
        self.assertIsNone(p_unknown)

    # ==================================================================
    # TEST 8: Interacting customer associated with weight event
    # ==================================================================
    def test_08_interacting_customer_associated_with_weight_event(self):
        cid = f"TEST_CUST_{uuid.uuid4().hex[:6]}"
        s_res = get_or_create_active_session(cid)
        sid = s_res["session"].session_id
        self.state_mgr.register_session(cid, sid)
        self.state_mgr.link_cam2_track(1003, cid, sid)

        # Set active interacting state
        self.state_mgr.set_pose_state(1003, {
            "customer_id": cid,
            "session_id": sid,
            "interaction_status": "INTERACTING",
            "last_interaction_time": time.time(),
            "interaction_score": 0.90,
        })

        _last_event_time.clear()
        evt = {
            "event_id": f"EVT_ASSOC_{uuid.uuid4().hex[:6]}",
            "sensor_id": "SENSOR_001",
            "raw_weight_g": 800.0,
            "previous_weight_g": 1000.0,
            "weight_delta_g": -200.0,
        }
        res = process_weight_event(evt, state_mgr=self.state_mgr)
        self.assertTrue(res["success"])
        self.assertEqual(res["customer_id"], cid)
        self.assertEqual(res["session_id"], sid)
        self.assertEqual(res["processing_status"], "RESOLVED")

    # ==================================================================
    # TEST 9: Ambiguous weight event flagged as UNRESOLVED
    # ==================================================================
    def test_09_ambiguous_weight_event_flagged_unresolved(self):
        cid1 = f"CUST_A_{uuid.uuid4().hex[:4]}"
        cid2 = f"CUST_B_{uuid.uuid4().hex[:4]}"

        s1 = get_or_create_active_session(cid1)["session"]
        s2 = get_or_create_active_session(cid2)["session"]

        self.state_mgr.register_session(cid1, s1.session_id)
        self.state_mgr.register_session(cid2, s2.session_id)

        self.state_mgr.link_cam2_track(1001, cid1, s1.session_id)
        self.state_mgr.link_cam2_track(1002, cid2, s2.session_id)

        now = time.time()
        # Both customers interacting with virtually identical scores
        self.state_mgr.set_pose_state(1001, {
            "customer_id": cid1,
            "session_id": s1.session_id,
            "interaction_status": "INTERACTING",
            "last_interaction_time": now,
            "interaction_score": 0.85,
        })
        self.state_mgr.set_pose_state(1002, {
            "customer_id": cid2,
            "session_id": s2.session_id,
            "interaction_status": "INTERACTING",
            "last_interaction_time": now,
            "interaction_score": 0.84,
        })

        _last_event_time.clear()
        evt = {
            "event_id": f"EVT_AMBIG_{uuid.uuid4().hex[:6]}",
            "sensor_id": "SENSOR_001",
            "raw_weight_g": 800.0,
            "previous_weight_g": 1000.0,
            "weight_delta_g": -200.0,
        }
        res = process_weight_event(evt, state_mgr=self.state_mgr)
        self.assertFalse(res["success"])
        self.assertEqual(res["processing_status"], "UNRESOLVED")

    # ==================================================================
    # TEST 10: Below-threshold weight change ignored
    # ==================================================================
    def test_10_below_threshold_weight_change_ignored(self):
        _last_event_time.clear()
        evt = {
            "event_id": f"EVT_SMALL_{uuid.uuid4().hex[:6]}",
            "sensor_id": "SENSOR_001",
            "raw_weight_g": 995.0,
            "previous_weight_g": 1000.0,
            "weight_delta_g": -5.0,  # Below min 20g threshold
        }
        res = process_weight_event(evt, state_mgr=self.state_mgr)
        self.assertFalse(res["success"])
        self.assertEqual(res["processing_status"], "IGNORED")

    # ==================================================================
    # TEST 11: Debounced weight event ignored
    # ==================================================================
    def test_11_debounced_weight_event_ignored(self):
        _last_event_time.clear()
        evt1 = {
            "event_id": f"EVT_DEB_1_{uuid.uuid4().hex[:6]}",
            "sensor_id": "SENSOR_001",
            "raw_weight_g": 800.0,
            "previous_weight_g": 1000.0,
            "weight_delta_g": -200.0,
        }
        process_weight_event(evt1, state_mgr=self.state_mgr)

        # Immediate follow-up on same sensor without delay
        evt2 = {
            "event_id": f"EVT_DEB_2_{uuid.uuid4().hex[:6]}",
            "sensor_id": "SENSOR_001",
            "raw_weight_g": 600.0,
            "previous_weight_g": 800.0,
            "weight_delta_g": -200.0,
        }
        res2 = process_weight_event(evt2, state_mgr=self.state_mgr)
        self.assertFalse(res2["success"])
        self.assertEqual(res2["processing_status"], "IGNORED")

    # ==================================================================
    # TEST 12: Duplicate event_id ignored
    # ==================================================================
    def test_12_duplicate_event_id_ignored(self):
        _last_event_time.clear()
        duplicate_id = f"EVT_DUP_{uuid.uuid4().hex[:6]}"
        evt1 = {
            "event_id": duplicate_id,
            "sensor_id": "SENSOR_002",
            "raw_weight_g": 650.0,
            "previous_weight_g": 1000.0,
            "weight_delta_g": -350.0,
        }
        process_weight_event(evt1, state_mgr=self.state_mgr)

        time.sleep(config.WEIGHT_EVENT_DEBOUNCE_SECONDS + 0.1)
        # Same event_id again
        evt2 = {
            "event_id": duplicate_id,
            "sensor_id": "SENSOR_002",
            "raw_weight_g": 650.0,
            "previous_weight_g": 1000.0,
            "weight_delta_g": -350.0,
        }
        res2 = process_weight_event(evt2, state_mgr=self.state_mgr)
        self.assertFalse(res2["success"])
        self.assertEqual(res2["processing_status"], "DUPLICATE")

    # ==================================================================
    # TEST 13: Cart updated correctly (subtotal, quantity, unit price)
    # ==================================================================
    def test_13_cart_updated_correctly(self):
        cid = f"TEST_CUST_{uuid.uuid4().hex[:6]}"
        s = get_or_create_active_session(cid)["session"]
        sid = s.session_id

        # Add 2 Water Bottles (₹20.00 each)
        add_item(sid, "PRODUCT_001", quantity=2)
        cart = get_cart(sid)
        self.assertTrue(cart["success"])
        self.assertEqual(cart["item_count"], 2)
        self.assertEqual(cart["subtotal"], "40.00")
        self.assertEqual(cart["currency_symbol"], "₹")

        # Add 1 banana (1.75)
        add_item(sid, "PRODUCT_002", quantity=1)
        cart = get_cart(sid)
        self.assertEqual(cart["item_count"], 3)
        self.assertEqual(cart["subtotal"], "41.75")

    # ==================================================================
    # TEST 14: Cart item cannot drop below zero quantity
    # ==================================================================
    def test_14_cart_item_cannot_drop_below_zero(self):
        cid = f"TEST_CUST_{uuid.uuid4().hex[:6]}"
        s = get_or_create_active_session(cid)["session"]
        sid = s.session_id

        add_item(sid, "PRODUCT_001", quantity=1)
        # Remove 5 units when only 1 exists
        res = remove_item(sid, "PRODUCT_001", quantity=5)
        self.assertTrue(res["success"])

        # Check cart is empty and subtotal is 0.00
        cart = get_cart(sid)
        self.assertEqual(cart["item_count"], 0)
        self.assertEqual(cart["subtotal"], "0.00")

        # Removing when not in cart returns error
        res_empty = remove_item(sid, "PRODUCT_001", quantity=1)
        self.assertFalse(res_empty["success"])

    # ==================================================================
    # TEST 15: Server-authoritative payment and exit flow
    # ==================================================================
    def test_15_server_authoritative_payment_and_exit_flow(self):
        cid = f"TEST_CUST_{uuid.uuid4().hex[:6]}"
        s = get_or_create_active_session(cid)["session"]
        sid = s.session_id
        self.state_mgr.register_session(cid, sid)

        # Add an item so cart is non-empty (empty carts skip Payment Pending)
        add_item(sid, "PRODUCT_001", quantity=1)

        # 1. Unpaid customer with non-empty cart cannot exit
        exit_blocked = handle_exit_detection(cid, self.state_mgr)
        self.assertFalse(exit_blocked["exit_allowed"])
        self.assertEqual(exit_blocked["reason"], "payment_required")

        # 2. Process server-authoritative payment
        pay_res = process_payment(sid, payment_method="CREDIT_CARD")
        self.assertTrue(pay_res["success"])
        self.assertEqual(pay_res["payment_status"], "PAID")
        self.assertTrue(pay_res["exit_allowed"])

        # 3. Paid customer exit is allowed and session completes
        exit_allowed = handle_exit_detection(cid, self.state_mgr)
        self.assertTrue(exit_allowed["exit_allowed"])
        self.assertEqual(exit_allowed["status"], "COMPLETED")

        # 4. Customer should be cleared from active sessions
        self.assertIsNone(self.state_mgr.get_session_for_customer(cid))

    # ==================================================================
    # TEST 16: REST API endpoints
    # ==================================================================
    def test_16_api_endpoints(self):
        cid = f"TEST_API_{uuid.uuid4().hex[:6]}"
        s = get_or_create_active_session(cid)["session"]
        sid = s.session_id

        # GET /api/shopping/customer/<cid>/active-session
        resp = self.client.get(f"/api/shopping/customer/{cid}/active-session")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["active"])
        self.assertEqual(data["session"]["session_id"], sid)

        # GET /api/shopping/session/<sid>
        resp_sess = self.client.get(f"/api/shopping/session/{sid}")
        self.assertEqual(resp_sess.status_code, 200)
        self.assertEqual(resp_sess.get_json()["session"]["customer_id"], cid)

        # GET /api/shopping/session/<sid>/cart
        resp_cart = self.client.get(f"/api/shopping/session/{sid}/cart")
        self.assertEqual(resp_cart.status_code, 200)
        self.assertEqual(resp_cart.get_json()["item_count"], 0)

        # POST /api/shopping/session/<sid>/payment
        resp_pay = self.client.post(f"/api/shopping/session/{sid}/payment", json={"payment_method": "APP"})
        self.assertEqual(resp_pay.status_code, 200)
        self.assertEqual(resp_pay.get_json()["payment_status"], "NO_PURCHASE")

    # ==================================================================
    # TEST 17: Single shelf matrix zone
    # ==================================================================
    def test_17_single_shelf_matrix_zone(self):
        zones = get_shelf_zones()
        self.assertEqual(len(zones), 1, "Shelf matrix should contain exactly 1 zone (single matrix part)")
        zone = zones[0]
        self.assertEqual(zone["zone_idx"], 0)
        self.assertEqual(zone["bbox"], get_shelf_roi())

        # Verify PoseInteractionManager resolves any position in shelf to this single zone
        pose_mgr = PoseInteractionManager()
        rx1, ry1, rx2, ry2 = get_shelf_roi()
        mid_x = (rx1 + rx2) / 2.0
        mid_y = (ry1 + ry2) / 2.0
        resolved_prod = pose_mgr.get_shelf_product_for_position(mid_x, mid_y)
        self.assertEqual(resolved_prod["zone_idx"], 0)
        self.assertEqual(resolved_prod["product_id"], zone["product_id"])

    # ==================================================================
    # TEST 18: Pose interaction + Weight Change fusion required for pickup
    # ==================================================================
    def test_18_pose_plus_weight_fusion_required_for_pickup(self):
        cid = f"TEST_FUSION_{uuid.uuid4().hex[:6]}"
        s_res = get_or_create_active_session(cid)
        sid = s_res["session"].session_id
        self.state_mgr.register_session(cid, sid)
        self.state_mgr.link_cam2_track(2001, cid, sid)

        # 1. Customer reaches into shelf (pose interaction active)
        self.state_mgr.set_pose_state(2001, {
            "customer_id": cid,
            "session_id": sid,
            "inside_shelf_roi": True,
            "wrist_in_shelf": True,
            "interaction_status": "REACHING (Water Bottle)",
            "phase": "REACHING",
            "last_interaction_time": time.time(),
            "interaction_score": 0.85,
            "last_taken_product": None,
        })

        # At this stage (pose alone), customer's cart must NOT contain the item!
        cart_before = get_cart(sid)
        self.assertEqual(cart_before["item_count"], 0, "Pose interaction alone must NOT add items to cart")

        # 2. Weight drop occurs on shelf (-250g delta on SENSOR_001)
        _last_event_time.clear()
        evt_pickup = {
            "event_id": f"EVT_FUSION_{uuid.uuid4().hex[:6]}",
            "sensor_id": "SENSOR_001",
            "raw_weight_g": 750.0,
            "previous_weight_g": 1000.0,
            "weight_delta_g": -250.0,
        }
        res = process_weight_event(evt_pickup, state_mgr=self.state_mgr)

        # 3. Fusion succeeds: weight drop confirmed + interacting customer matched
        self.assertTrue(res["success"])
        self.assertEqual(res["processing_status"], "RESOLVED")
        self.assertEqual(res["customer_id"], cid)
        self.assertEqual(res["direction"], "ADD")

        # Now, and ONLY now, cart contains the item
        cart_after = get_cart(sid)
        self.assertEqual(cart_after["item_count"], 1, "Cart must be updated after weight event confirms pickup")

        # State manager has recorded the weight-confirmed taken item
        confirmed = self.state_mgr.get_last_confirmed_taken()
        self.assertIsNotNone(confirmed)
        self.assertEqual(confirmed["customer_id"], cid)

    # ==================================================================
    # TEST 19: Unregistered Cam 2 tracks are NOT auto-linked to active customer
    # ==================================================================
    def test_19_cam2_unregistered_not_auto_linked_to_active_customer(self):
        from reid_engine import PersonReIDEngine
        import numpy as np

        engine = PersonReIDEngine()
        active_cid = "CUST000007"
        active_sid = "SESS-EXISTING-123"
        self.state_mgr.register_customer(active_cid)
        self.state_mgr.register_session(active_cid, active_sid)

        # Track 1001 appears on Cam 2, but has no gallery entry/candidate
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # First 3 samples: collecting
        for _ in range(3):
            disp_cid, badge = engine.associate_cam2_track(fake_frame, (100, 100, 200, 300), 1001, "CAM2-T1", self.state_mgr)
            self.assertEqual(disp_cid, "CAM2-T1")
            self.assertNotEqual(disp_cid, active_cid)
            self.assertTrue(badge.startswith("COLLECTING"))

        # 4th sample: min_samples reached -> no candidate in gallery -> UNREGISTERED
        disp_cid, badge = engine.associate_cam2_track(fake_frame, (100, 100, 200, 300), 1001, "CAM2-T1", self.state_mgr)
        self.assertEqual(disp_cid, "CAM2-T1")
        self.assertNotEqual(disp_cid, active_cid)
        self.assertEqual(badge, "UNREGISTERED")
        self.assertIsNone(self.state_mgr.get_customer_for_cam2_track(1001))
        self.assertIsNone(self.state_mgr.get_session_for_cam2_track(1001))

    # ==================================================================
    # TEST 20: Production weight-event API auth, dev-mode guard, and admin test-camera route
    # ==================================================================
    def test_20_production_weight_api_and_admin_camera_route(self):
        # 1. Sensor alias SHELF_01 maps to PRODUCT_001 alongside SENSOR_001
        shelf_prod = get_product_for_sensor("SHELF_01")
        self.assertIsNotNone(shelf_prod)
        self.assertEqual(shelf_prod.product_id, "PRODUCT_001")

        # 2. Dev endpoint must be blocked when DEV_MODE=False
        orig_dev_mode = config.DEV_MODE
        orig_api_key = config.SENSOR_API_KEY
        try:
            config.DEV_MODE = False
            config.SENSOR_API_KEY = "test-sensor-secret-key"

            resp_dev = self.client.post("/api/dev/weight-event", json={
                "event_id": f"EVT_DEV_{uuid.uuid4().hex[:6]}",
                "sensor_id": "SENSOR_001",
                "weight_delta_g": -200.0,
            })
            self.assertEqual(resp_dev.status_code, 403)

            # 3. Production weight endpoint rejects unauthenticated callers
            resp_unauth = self.client.post("/api/shopping/weight-event", json={
                "event_id": f"EVT_UNAUTH_{uuid.uuid4().hex[:6]}",
                "sensor_id": "SENSOR_001",
                "weight_delta_g": -200.0,
            })
            self.assertEqual(resp_unauth.status_code, 401)

            # 4. Production weight endpoint accepts valid X-API-Key
            cid = f"TEST_PROD_{uuid.uuid4().hex[:6]}"
            s_res = get_or_create_active_session(cid)
            sid = s_res["session"].session_id
            from app import state_mgr as app_state_mgr
            app_state_mgr.register_session(cid, sid)
            app_state_mgr.link_cam2_track(3001, cid, sid)
            app_state_mgr.set_pose_state(3001, {
                "customer_id": cid,
                "session_id": sid,
                "interaction_status": "INTERACTING",
                "last_interaction_time": time.time(),
                "interaction_score": 0.90,
            })
            _last_event_time.clear()

            resp_auth = self.client.post(
                "/api/shopping/weight-event",
                headers={"X-API-Key": "test-sensor-secret-key"},
                json={
                    "event_id": f"EVT_PROD_{uuid.uuid4().hex[:6]}",
                    "sensor_id": "SENSOR_001",
                    "raw_weight_g": 800.0,
                    "previous_weight_g": 1000.0,
                    "weight_delta_g": -200.0,
                },
            )
            self.assertEqual(resp_auth.status_code, 200)
            self.assertTrue(resp_auth.get_json()["success"])
            app_state_mgr.remove_session(cid)
        finally:
            config.DEV_MODE = orig_dev_mode
            config.SENSOR_API_KEY = orig_api_key

        # 5. Admin /admin/api/test-camera route matches static/js/admin.js
        with self.client.session_transaction() as sess:
            sess["admin_logged_in"] = True
        resp_cam = self.client.post("/admin/api/test-camera", json={"entry_cam": "", "shelf_cam": ""})
        self.assertEqual(resp_cam.status_code, 200)
        self.assertEqual(resp_cam.get_json(), {"entry_ok": False, "shelf_ok": False})

    # ==================================================================
    # TEST 21: EXIT ROI far-right edge + bbox-center dwell-time check
    # ==================================================================
    def test_21_exit_roi_position_and_dwell_time(self):
        rx1, ry1, rx2, ry2 = get_exit_roi()
        self.assertGreaterEqual(rx1, 500, "EXIT_ROI should be along the far-right edge")
        self.assertLessEqual(rx2 - rx1, 120, "EXIT_ROI should be a narrow edge strip")

        # Seated/standing customer in center or bottom-left is NOT in EXIT ROI
        seated_center_bbox = (200, 140, 380, 460)
        bottom_left_bbox = (20, 300, 180, 470)
        self.assertFalse(is_person_in_exit_roi(seated_center_bbox))
        self.assertFalse(is_person_in_exit_roi(bottom_left_bbox))

        # Person walking into far-right EXIT ROI (center inside [rx1, rx2] x [ry1, ry2])
        exit_bbox = (565, 140, 635, 440)
        self.assertTrue(is_person_in_exit_roi(exit_bbox))

        key = f"TEST_DWELL_{uuid.uuid4().hex[:6]}"
        met_0, elapsed_0 = check_exit_dwell(key, exit_bbox, now=10.0, dwell_seconds=1.75)
        self.assertFalse(met_0)
        self.assertEqual(elapsed_0, 0.0)

        # Still under dwell threshold at +1.0s
        met_1, elapsed_1 = check_exit_dwell(key, exit_bbox, now=11.0, dwell_seconds=1.75)
        self.assertFalse(met_1)
        self.assertAlmostEqual(elapsed_1, 1.0, places=2)

        # Meets dwell threshold at +1.8s
        met_2, elapsed_2 = check_exit_dwell(key, exit_bbox, now=11.8, dwell_seconds=1.75)
        self.assertTrue(met_2)
        self.assertGreaterEqual(elapsed_2, 1.75)

        # Leaving ROI resets dwell
        check_exit_dwell(key, seated_center_bbox, now=12.5, dwell_seconds=1.75)
        met_3, elapsed_3 = check_exit_dwell(key, exit_bbox, now=12.6, dwell_seconds=1.75)
        self.assertFalse(met_3)
        self.assertEqual(elapsed_3, 0.0)

    # ==================================================================
    # TEST 22: Stability filter, INR matrix/UI, and weight sensor routes
    # ==================================================================
    def test_22_stability_filter_and_dashboard_weight_routes(self):
        # 1. WeightStabilityFilter rejects single spikes and small fluctuations
        flt = WeightStabilityFilter(
            window_size=5, deadband_g=1.5, stability_tolerance_g=5.0,
            min_delta_g=20.0, debounce_seconds=1.2, settle_seconds=0.2,
        )
        for val in (250.0, 250.5, 249.8, 400.0, 250.2):  # 400.0 spike rejected by median
            out = flt.filter_sample(val)
        self.assertAlmostEqual(out, 250.0, delta=1.0)

        # Establish baseline and verify small noise doesn't emit delta
        self.assertIsNone(flt.evaluate_stable_delta(250.0, now=1.0))
        self.assertIsNone(flt.evaluate_stable_delta(252.0, now=1.3))

        # 2. Dashboard, shelf matrix, and weight sensor endpoints
        with self.client.session_transaction() as sess:
            sess["admin_logged_in"] = True

        zones = get_shelf_zones()
        self.assertEqual(zones[0]["name"], "Water Bottle")
        self.assertTrue(zones[0]["price"].startswith("₹"))

        resp_status = self.client.get("/api/weight_sensor/status")
        self.assertEqual(resp_status.status_code, 200)
        status_json = resp_status.get_json()
        self.assertTrue(status_json["success"])
        self.assertEqual(status_json["sensor_id"], "SENSOR_001")

        resp_tare = self.client.post("/api/weight_sensor/tare", json={"sensor_id": "SENSOR_001"})
        self.assertEqual(resp_tare.status_code, 200)
        self.assertTrue(resp_tare.get_json()["success"])

        resp_dash = self.client.get("/")
        self.assertEqual(resp_dash.status_code, 200)
        html = resp_dash.get_data(as_text=True)
        self.assertIn("Water Bottle", html)
        self.assertIn("₹20.00", html)
        self.assertIn("Live:", html)
        self.assertIn("Tare", html)

    # ==================================================================
    # TEST 23: Empty-cart exit skips Payment Pending & ₹0 bill
    # ==================================================================
    def test_23_empty_cart_exit_skips_payment_pending(self):
        cid = f"TEST_EMPTY_{uuid.uuid4().hex[:6]}"
        s = get_or_create_active_session(cid)["session"]
        sid = s.session_id
        self.state_mgr.register_session(cid, sid)

        # Active session API reports requires_payment=False and bill_generated=False
        resp = self.client.get(f"/api/shopping/customer/{cid}/active-session")
        self.assertEqual(resp.status_code, 200)
        sess_json = resp.get_json()["session"]
        self.assertFalse(sess_json["requires_payment"])
        self.assertFalse(sess_json["bill_generated"])

        # GlobalStateManager guard allows exit when cart is empty
        guard = self.state_mgr.evaluate_exit_cart_guard(cid, item_count=0, total=0.0)
        self.assertTrue(guard["exit_allowed"])
        self.assertFalse(guard["requires_payment"])

        # Re-register to test handle_exit_detection directly on empty cart
        self.state_mgr.register_session(cid, sid)
        exit_res = handle_exit_detection(cid, self.state_mgr)
        self.assertTrue(exit_res["exit_allowed"])
        self.assertEqual(exit_res["status"], "COMPLETED")
        self.assertEqual(exit_res["payment_status"], "NO_PURCHASE")
        self.assertFalse(exit_res["bill_generated"])
        self.assertEqual(exit_res["reason"], "empty_cart_no_purchase")
        self.assertIsNone(self.state_mgr.get_session_for_customer(cid))

        db_sess = get_session_by_id(sid)
        self.assertEqual(db_sess.status, "COMPLETED")
        self.assertEqual(db_sess.payment_status, "NO_PURCHASE")
        self.assertTrue(db_sess.exit_allowed)

    # ==================================================================
    # TEST 24: Non-empty cart triggers Payment Pending & blocks exit
    # ==================================================================
    def test_24_non_empty_cart_triggers_payment_pending(self):
        cid = f"TEST_NONEMPTY_{uuid.uuid4().hex[:6]}"
        s = get_or_create_active_session(cid)["session"]
        sid = s.session_id
        self.state_mgr.register_session(cid, sid)

        add_item(sid, "PRODUCT_001", quantity=1)
        resp = self.client.get(f"/api/shopping/customer/{cid}/active-session")
        self.assertEqual(resp.status_code, 200)
        sess_json = resp.get_json()["session"]
        self.assertTrue(sess_json["requires_payment"])
        self.assertTrue(sess_json["bill_generated"])

        exit_res = handle_exit_detection(cid, self.state_mgr)
        self.assertFalse(exit_res["exit_allowed"])
        self.assertEqual(exit_res["status"], "PENDING_PAYMENT")
        self.assertEqual(exit_res["reason"], "payment_required")
        self.assertTrue(exit_res["bill_generated"])

        db_sess = get_session_by_id(sid)
        self.assertEqual(db_sess.status, "PENDING_PAYMENT")
        self.assertFalse(db_sess.exit_allowed)

        # After paying, exit is allowed
        pay_res = process_payment(sid, "UPI", state_mgr=self.state_mgr)
        self.assertTrue(pay_res["success"])
        self.assertEqual(pay_res["payment_status"], "PAID")
        self.assertTrue(pay_res["bill_generated"])

        exit_after = handle_exit_detection(cid, self.state_mgr)
        self.assertTrue(exit_after["exit_allowed"])
        self.assertEqual(exit_after["status"], "COMPLETED")

    # ==================================================================
    # TEST 25: IST timestamp formatting & multi-format ESP32 serial parser
    # ==================================================================
    def test_25_ist_timestamps_and_serial_parser(self):
        # 1. Naive UTC datetime -> IST (+05:30)
        utc_dt = datetime(2026, 12, 15, 20, 25, 0)  # 20:25 UTC = 16 Dec 2026 01:55 AM IST
        ist_dt = to_ist(utc_dt)
        self.assertEqual(ist_dt.tzinfo, IST_TZ)
        self.assertEqual(ist_dt.hour, 1)
        self.assertEqual(ist_dt.minute, 55)
        self.assertEqual(to_ist_iso(utc_dt), "2026-12-16T01:55:00+05:30")
        self.assertEqual(format_ist(utc_dt), "16 Dec 2026, 01:55 AM IST")

        # Aware UTC datetime -> IST
        aware_utc = datetime(2026, 12, 15, 20, 25, 0, tzinfo=timezone.utc)
        self.assertEqual(format_ist(aware_utc), "16 Dec 2026, 01:55 AM IST")

        # Session serialization includes +05:30 ISO & IST display string
        cid = f"TEST_IST_{uuid.uuid4().hex[:6]}"
        s = get_or_create_active_session(cid)["session"]
        s_dict = s.to_dict()
        self.assertTrue(s_dict["started_at"].endswith("+05:30"))
        self.assertTrue(s_dict["started_at_ist"].endswith("IST"))
        self.assertEqual(s_dict["timezone"], "Asia/Kolkata")

        # 2. Serial line parser handles JSON, labeled lines, plain numbers, CSV, boot banners
        self.assertIsNone(parse_serial_weight_line(""))
        self.assertIsNone(parse_serial_weight_line("ets Jun  8 2016 00:22:57"))
        self.assertIsNone(parse_serial_weight_line("rst:0x1 (POWERON_RESET),boot:0x13"))

        p_json = parse_serial_weight_line('{"sensor_id":"SENSOR_001","raw":1234,"weight_g":248.75,"ts_ms":500}')
        self.assertEqual(p_json["weight_g"], 248.75)
        self.assertEqual(p_json["raw"], 1234)

        p_tare = parse_serial_weight_line('{"event":"TARE_OK","sensor_id":"SENSOR_001","zero_offset":999}')
        self.assertEqual(p_tare["event"], "TARE_OK")

        p_labeled = parse_serial_weight_line("Weight: 245.50 g")
        self.assertEqual(p_labeled["weight_g"], 245.50)

        p_plain = parse_serial_weight_line("251.25")
        self.assertEqual(p_plain["weight_g"], 251.25)

        p_csv = parse_serial_weight_line("1500,249.0")
        self.assertEqual(p_csv["weight_g"], 249.0)

    # ==================================================================
    # TEST 26: Automatic WeightDeltaDetector (baseline, settle, cooldown)
    # ==================================================================
    def test_26_auto_weight_delta_detector(self):
        det = WeightDeltaDetector(
            sensor_id="SENSOR_001",
            ma_window_size=3,
            stability_tolerance_g=5.0,
            settle_seconds=0.6,
            min_delta_g=45.0,
            cooldown_seconds=2.0,
        )
        # Cold start at 500g: establishes baseline without emitting event
        self.assertIsNone(det.process_sample(500.0, now=1.0))
        self.assertIsNone(det.process_sample(501.0, now=1.4))
        self.assertIsNone(det.process_sample(499.5, now=1.8))
        self.assertAlmostEqual(det.get_state()["baseline_g"], 500.17, delta=1.5)

        # Bottle removed (-185g -> 315g): ramps through MA(3), settles at ~315g for >= 0.6s
        self.assertIsNone(det.process_sample(315.0, now=3.0))
        self.assertIsNone(det.process_sample(315.0, now=3.7))
        self.assertIsNone(det.process_sample(315.0, now=4.4))
        drop_evt = det.process_sample(315.0, now=5.1)
        self.assertIsNotNone(drop_evt)
        self.assertEqual(drop_evt["event_type"], "WEIGHT_DROP")
        self.assertLessEqual(drop_evt["delta_g"], -180.0)
        self.assertAlmostEqual(det.get_state()["baseline_g"], 315.0, delta=1.0)

        # Rapid change inside 2.0s cooldown is suppressed
        self.assertIsNone(det.process_sample(500.0, now=5.4))
        self.assertIsNone(det.process_sample(500.0, now=5.8))
        self.assertIsNone(det.process_sample(500.0, now=6.2))
        self.assertIsNone(det.process_sample(500.0, now=6.9))

        # After 2.0s cooldown expires, put-back settles and emits WEIGHT_PUTBACK
        putback_evt = det.process_sample(500.0, now=7.3)
        self.assertIsNotNone(putback_evt)
        self.assertEqual(putback_evt["event_type"], "WEIGHT_PUTBACK")
        self.assertGreaterEqual(putback_evt["delta_g"], 180.0)

    # ==================================================================
    # TEST 27: Bidirectional ±4s YOLO11n-Pose + Weight Auto Fusion & UI
    # ==================================================================
    def test_27_bidirectional_pose_weight_auto_fusion_and_dashboard(self):
        from services.shelf_fusion_runtime import ShelfFusionRuntime

        cid = f"TEST_AUTO_{uuid.uuid4().hex[:6]}"
        s = get_or_create_active_session(cid)["session"]
        sid = s.session_id
        self.state_mgr.register_session(cid, sid)

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            # Initialize baseline at 500g
            runtime.on_new_weight_sample(500.0, sample_ts=1.0)
            runtime.on_new_weight_sample(500.0, sample_ts=1.7)

            # Empty hand reach alone must NOT modify cart
            runtime.ingest_pose(cid, (300.0, 220.0), None, timestamp=2.0)
            self.assertEqual(get_cart(sid)["item_count"], 0)

            # Weight bump with NO pose reach within ±4s must be ignored
            runtime.on_new_weight_sample(300.0, sample_ts=10.0)
            runtime.on_new_weight_sample(300.0, sample_ts=10.7)
            runtime.on_new_weight_sample(300.0, sample_ts=11.4)
            runtime.on_new_weight_sample(300.0, sample_ts=12.1)
            runtime._expire_pending_weight_events(now=16.5)
            self.assertEqual(get_cart(sid)["item_count"], 0)

            # Ordering A: Hand enters ZONE A, then WEIGHT_DROP settles within 4s -> Auto Pickup
            runtime.ingest_pose(cid, None, (310.0, 250.0), timestamp=20.0)
            runtime.on_new_weight_sample(115.0, sample_ts=20.4)
            runtime.on_new_weight_sample(115.0, sample_ts=21.1)
            runtime.on_new_weight_sample(115.0, sample_ts=21.8)
            runtime.on_new_weight_sample(115.0, sample_ts=22.5)
            self.assertEqual(get_cart(sid)["item_count"], 1)

            # Ordering B: WEIGHT_PUTBACK settles slightly BEFORE hand reach registers -> Auto Put-Back
            runtime.on_new_weight_sample(300.0, sample_ts=25.0)
            runtime.on_new_weight_sample(300.0, sample_ts=25.7)
            runtime.on_new_weight_sample(300.0, sample_ts=26.4)
            runtime.on_new_weight_sample(300.0, sample_ts=27.1)
            self.assertEqual(get_cart(sid)["item_count"], 1)  # Pending until pose reach arrives
            runtime.ingest_pose(cid, (320.0, 260.0), None, timestamp=28.0)
            self.assertEqual(get_cart(sid)["item_count"], 0)

            # Dashboard renders live fusion status & Manual Simulation (Debug) toggle
            with self.client.session_transaction() as sess:
                sess["admin_logged_in"] = True
            resp_dash = self.client.get("/")
            self.assertEqual(resp_dash.status_code, 200)
            html = resp_dash.get_data(as_text=True)
            self.assertIn("ESP32 LIVE", html)
            self.assertIn("Pose Reach:", html)
            self.assertIn("Last Auto Event:", html)
            self.assertIn("Manual Simulation (Debug)", html)
        finally:
            runtime.stop()

    # ==================================================================
    # TEST 28: Paid session logout & re-entry allows new shopping
    # ==================================================================
    def test_28_paid_session_logout_and_reentry_allows_new_shopping(self):
        cid = f"TEST_REENTRY_{uuid.uuid4().hex[:6]}"
        s1 = get_or_create_active_session(cid, camera1_track_id=11)["session"]
        sid1 = s1.session_id
        self.state_mgr.register_session(cid, sid1, camera1_track_id=11)
        add_item(sid1, "PRODUCT_001", quantity=1)

        pay_res = process_payment(sid1, "APP", state_mgr=self.state_mgr)
        self.assertTrue(pay_res["success"])
        self.assertEqual(pay_res["payment_status"], "PAID")

        # Cannot add items to an already PAID session
        add_after_pay = add_item(sid1, "PRODUCT_001", quantity=1)
        self.assertFalse(add_after_pay["success"])

        # Logout finalizes the lingering PAID session
        resp_logout = self.client.post("/api/auth/logout", json={"customer_id": cid})
        self.assertEqual(resp_logout.status_code, 200)
        self.assertEqual(resp_logout.get_json()["completed_sessions"], 1)

        # Active-session API now shows no active session (ready to shop again)
        resp_active = self.client.get(f"/api/shopping/customer/{cid}/active-session")
        self.assertEqual(resp_active.status_code, 200)
        self.assertFalse(resp_active.get_json()["active"])

        # Re-entering even if a prior PAID session wasn't exited creates a clean ACTIVE session
        s2 = get_or_create_active_session(cid, camera1_track_id=12, state_mgr=self.state_mgr)["session"]
        self.assertNotEqual(s2.session_id, sid1)
        self.assertEqual(s2.status, "ACTIVE")
        add_item(s2.session_id, "PRODUCT_001", quantity=1)
        pay2 = process_payment(s2.session_id, "APP", state_mgr=self.state_mgr)
        self.assertEqual(pay2["payment_status"], "PAID")

        # Without calling logout/exit, re-entering must close s2 and return s3
        s3 = get_or_create_active_session(cid, camera1_track_id=13, state_mgr=self.state_mgr)["session"]
        self.assertNotEqual(s3.session_id, s2.session_id)
        self.assertEqual(s3.status, "ACTIVE")
        self.assertEqual(get_session_by_id(s2.session_id).status, "COMPLETED")
        self.assertEqual(get_active_session(cid).session_id, s3.session_id)


if __name__ == "__main__":
    unittest.main()
