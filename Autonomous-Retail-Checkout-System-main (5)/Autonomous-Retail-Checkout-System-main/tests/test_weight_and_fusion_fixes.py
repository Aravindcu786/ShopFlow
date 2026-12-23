"""Targeted verification tests for weight sensor reliability, strict hand+weight auto fusion, and API fixes."""

import time
import unittest
import uuid

from flask import Flask

import config
from api.shopping import shopping_api, set_state_manager, set_pose_manager
from database.connection import db
from database.models import (
    Product,
    SensorProductMapping,
    ShoppingCartItem,
    ShoppingSession,
    WeightEvent,
)
from services.cart_service import add_item, get_cart
from services.product_service import seed_test_data
from services.session_service import get_or_create_active_session
from services.shelf_fusion_runtime import ShelfFusionRuntime
from services.weight_event_service import process_weight_event, _last_event_time
from services.weight_sensor_service import parse_serial_weight_line
from state_manager import GlobalStateManager


class WeightAndFusionFixVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Flask(__name__)
        cls.app.config["TESTING"] = True
        cls.app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        cls.app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
        db.init_app(cls.app)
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
        set_state_manager(self.state_mgr)
        set_pose_manager(None)
        _last_event_time.clear()

    def tearDown(self):
        db.session.rollback()
        set_state_manager(None)
        set_pose_manager(None)
        self.ctx.pop()

    def test_serial_parser_health_events_and_nan_rejection(self):
        self.assertEqual(
            parse_serial_weight_line('{"event":"HX711_TIMEOUT","sensor_id":"SENSOR_001","consecutive":3}')["event"],
            "HX711_TIMEOUT",
        )
        self.assertEqual(
            parse_serial_weight_line('{"event":"HX711_FAULT","sensor_id":"SENSOR_001","consecutive":3}')["event"],
            "HX711_FAULT",
        )
        self.assertEqual(
            parse_serial_weight_line('{"event":"TARE_FAIL","reason":"HX711_NO_VALID_SAMPLES"}')["event"],
            "TARE_FAIL",
        )
        self.assertEqual(
            parse_serial_weight_line('{"event":"CALIB_FAIL","reason":"RAW_DELTA_TOO_SMALL"}')["event"],
            "CALIB_FAIL",
        )
        self.assertIsNone(parse_serial_weight_line('{"sensor_id":"SENSOR_001","raw":100,"weight_g":NaN}'))
        self.assertIsNone(parse_serial_weight_line('{"sensor_id":"SENSOR_001","raw":100,"weight_g":"inf"}'))

        telemetry = parse_serial_weight_line('{"sensor_id":"SENSOR_001","raw":177196,"weight_g":183.80,"valid":true,"ts_ms":12345}')
        self.assertEqual(telemetry["sensor_id"], "SENSOR_001")
        self.assertEqual(telemetry["raw"], 177196)
        self.assertAlmostEqual(telemetry["weight_g"], 183.80, places=2)

        tare_ok = parse_serial_weight_line('{"event":"TARE_OK","sensor_id":"SENSOR_001","zero_offset":100000,"scale_factor":420.000000,"ts_ms":12400}')
        self.assertEqual(tare_ok["event"], "TARE_OK")
        self.assertEqual(tare_ok["zero_offset"], 100000)

        calib_ok = parse_serial_weight_line('{"event":"CALIB_OK","sensor_id":"SENSOR_001","zero_offset":100000,"scale_factor":420.123456,"known_g":183.80}')
        self.assertEqual(calib_ok["event"], "CALIB_OK")
        self.assertAlmostEqual(calib_ok["scale_factor"], 420.123456, places=5)

    def test_weight_drop_without_hand_detection_never_adds_to_cart(self):
        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        # Single active customer session exists, but NO hand/pose interaction!
        self.state_mgr.register_session(cid, sid)

        res = process_weight_event(
            {
                "event_id": f"EVT_NOHAND_{uuid.uuid4().hex[:6]}",
                "sensor_id": "SENSOR_001",
                "previous_weight_g": 500.0,
                "raw_weight_g": 250.0,
                "weight_delta_g": -250.0,
            },
            state_mgr=self.state_mgr,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["processing_status"], "UNRESOLVED")
        self.assertEqual(res["association_method"], "NO_HAND_INTERACTION")
        self.assertEqual(get_cart(sid)["item_count"], 0)

    def test_stale_hand_interaction_rejected(self):
        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        self.state_mgr.register_session(cid, sid)
        self.state_mgr.link_cam2_track(4001, cid, sid)
        self.state_mgr.set_pose_state(
            4001,
            {
                "customer_id": cid,
                "session_id": sid,
                "wrist_in_shelf": True,
                "interaction_status": "REACHING (Water Bottle)",
                "last_interaction_time": time.time() - 30.0,  # Stale!
                "interaction_score": 0.9,
            },
        )
        res = process_weight_event(
            {
                "event_id": f"EVT_STALE_{uuid.uuid4().hex[:6]}",
                "sensor_id": "SENSOR_001",
                "previous_weight_g": 500.0,
                "raw_weight_g": 250.0,
                "weight_delta_g": -250.0,
            },
            state_mgr=self.state_mgr,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["association_method"], "STALE_HAND_INTERACTION")
        self.assertEqual(get_cart(sid)["item_count"], 0)

    def test_multi_item_putback_uses_weight_delta_quantity(self):
        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        self.state_mgr.register_session(cid, sid)
        add_item(sid, "PRODUCT_001", quantity=3)

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            runtime.on_new_weight_sample(184.0, sample_ts=1.0)
            runtime.on_new_weight_sample(184.0, sample_ts=1.8)
            runtime.ingest_pose(cid, (300.0, 220.0), None, timestamp=2.0)
            # Put back 2 bottles (+368g)
            runtime.on_new_weight_sample(552.0, sample_ts=2.4)
            runtime.on_new_weight_sample(552.0, sample_ts=3.1)
            runtime.on_new_weight_sample(552.0, sample_ts=3.8)
            runtime.on_new_weight_sample(552.0, sample_ts=4.5)
            self.assertEqual(get_cart(sid)["item_count"], 1)
            status = runtime.get_status()
            self.assertIn("delta_from_baseline_g", status["delta_detector"])
        finally:
            runtime.stop()

    def test_active_session_forwards_tax_fields(self):
        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        add_item(sid, "PRODUCT_001", quantity=1)

        orig_tax = config.TAX_RATE
        try:
            config.TAX_RATE = 0.05
            resp = self.client.get(f"/api/shopping/customer/{cid}/active-session")
            self.assertEqual(resp.status_code, 200)
            cart = resp.get_json()["session"]["cart"]
            self.assertEqual(cart["subtotal"], "20.00")
            self.assertEqual(cart["tax"], "1.00")
            self.assertEqual(cart["total"], "21.00")
            self.assertEqual(cart["tax_rate"], "0.05")
        finally:
            config.TAX_RATE = orig_tax

    def test_empty_active_and_zero_pending_payment_suppressed_and_cleaned(self):
        from datetime import datetime, timedelta, timezone
        from services.session_service import close_stale_empty_sessions, get_session_by_id

        # 1. Active empty session never emits pending_payment object
        cid = f"CUST_EMPTY_{uuid.uuid4().hex[:6]}"
        s_empty = get_or_create_active_session(cid)["session"]
        resp = self.client.get(f"/api/shopping/customer/{cid}/active-session")
        self.assertEqual(resp.status_code, 200)
        sess_json = resp.get_json()["session"]
        self.assertFalse(sess_json["requires_payment"])
        self.assertFalse(sess_json["bill_generated"])
        self.assertIsNone(sess_json["pending_payment"])

        # 2. Stale ₹0 PENDING_PAYMENT session auto-closes cleanly and active-session returns active=False
        cid_stale_pp = f"CUST_PP_{uuid.uuid4().hex[:6]}"
        s_pp = ShoppingSession(
            session_id=f"SESS-ZPP-{uuid.uuid4().hex[:6]}",
            customer_id=cid_stale_pp,
            status="PENDING_PAYMENT",
            payment_status="PENDING",
            exit_allowed=False,
        )
        db.session.add(s_pp)
        db.session.commit()

        resp_pp = self.client.get(f"/api/shopping/customer/{cid_stale_pp}/active-session")
        self.assertEqual(resp_pp.status_code, 200)
        self.assertFalse(resp_pp.get_json()["active"])
        self.assertIsNone(resp_pp.get_json()["session"])
        self.assertEqual(get_session_by_id(s_pp.session_id).status, "COMPLETED")
        self.assertEqual(get_session_by_id(s_pp.session_id).payment_status, "NO_PURCHASE")

        # 3. Stale empty ACTIVE session (>2h old) is closed while non-empty ACTIVE session is kept
        old_ts = (datetime.now(timezone.utc) - timedelta(hours=3)).replace(tzinfo=None)
        s_empty.started_at = old_ts
        s_empty.updated_at = old_ts
        cid_nonempty = f"CUST_NE_{uuid.uuid4().hex[:6]}"
        s_ne = get_or_create_active_session(cid_nonempty)["session"]
        add_item(s_ne.session_id, "PRODUCT_001", quantity=1)
        s_ne.started_at = old_ts
        s_ne.updated_at = old_ts
        db.session.commit()

        closed = close_stale_empty_sessions(max_age_seconds=3600.0, state_mgr=self.state_mgr)
        self.assertGreaterEqual(closed, 1)
        self.assertEqual(get_session_by_id(s_empty.session_id).status, "COMPLETED")
        self.assertEqual(get_session_by_id(s_ne.session_id).status, "ACTIVE")

        resp_ne = self.client.get(f"/api/shopping/customer/{cid_nonempty}/active-session")
        ne_json = resp_ne.get_json()["session"]
        self.assertTrue(ne_json["requires_payment"])
        self.assertIsNotNone(ne_json["pending_payment"])
        self.assertEqual(ne_json["pending_payment"]["item_count"], 1)

    def test_is_test_runner_process_ignores_transitive_unittest_in_app_main(self):
        import sys
        import types
        from unittest.mock import patch
        from services.weight_sensor_service import is_test_runner_process

        self.assertTrue(is_test_runner_process())
        fake_main = types.SimpleNamespace(__file__="app.py", __package__=None)
        with patch.dict(sys.modules, {"__main__": fake_main}), \
             patch.object(sys, "argv", ["app.py"]), \
             patch.dict("os.environ", {}, clear=False):
            # Temporarily ensure PYTEST_CURRENT_TEST / SHOPFLOW_TESTING aren't set
            import os
            removed_pytest = os.environ.pop("PYTEST_CURRENT_TEST", None)
            removed_sf = os.environ.pop("SHOPFLOW_TESTING", None)
            saved_pytest_mod = sys.modules.pop("pytest", None)
            saved_up_mod = sys.modules.pop("_pytest", None)
            try:
                self.assertFalse(is_test_runner_process())
            finally:
                if removed_pytest is not None:
                    os.environ["PYTEST_CURRENT_TEST"] = removed_pytest
                if removed_sf is not None:
                    os.environ["SHOPFLOW_TESTING"] = removed_sf
                if saved_pytest_mod is not None:
                    sys.modules["pytest"] = saved_pytest_mod
                if saved_up_mod is not None:
                    sys.modules["_pytest"] = saved_up_mod

    def test_suppress_duplicate_entry_boxes(self):
        from vision_pipeline import suppress_duplicate_entry_boxes

        entries = [
            {
                "tid": 1,
                "bbox": (105, 65, 310, 440),
                "disp_cid": "TRACK_1",
                "color": (255, 200, 0),
                "badge": "SCANNING",
                "is_verified": False,
            },
            {
                "tid": 211,
                "bbox": (115, 80, 290, 420),
                "disp_cid": "TRACK_211",
                "color": (255, 200, 0),
                "badge": "VERIFYING",
                "is_verified": False,
            },
            {
                "tid": 4,
                "bbox": (100, 60, 320, 450),
                "disp_cid": "CUST000007",
                "color": (0, 220, 0),
                "badge": "",
                "is_verified": True,
            },
            {
                "tid": 9,
                "bbox": (400, 70, 560, 430),
                "disp_cid": "TRACK_9",
                "color": (255, 200, 0),
                "badge": "SCANNING",
                "is_verified": False,
            },
        ]
        kept = suppress_duplicate_entry_boxes(entries)
        kept_ids = [e["disp_cid"] for e in kept]
        self.assertIn("CUST000007", kept_ids)
        self.assertIn("TRACK_9", kept_ids)
        self.assertNotIn("TRACK_1", kept_ids)
        self.assertNotIn("TRACK_211", kept_ids)

    def test_cam1_accept_does_not_block_cam2_reid_and_retires_stale_tracks(self):
        from unittest.mock import patch
        import numpy as np
        from ai.entry_face_manager import EntryFaceManager, TrackProfile
        from reid_engine import PersonReIDEngine

        reid = PersonReIDEngine()
        entry_mgr = EntryFaceManager(state_mgr=self.state_mgr, reid_engine=reid)

        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        self.state_mgr.register_customer(cid)
        self.state_mgr.register_session(cid, sid, camera1_track_id=1)

        fake_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        fake_frame[80:380, 120:280] = 240
        fake_frame[90:390, 340:500] = 240
        fake_crop = fake_frame[50:400, 100:300].copy()
        unit_emb = np.ones(512, dtype=np.float32)
        unit_emb /= np.linalg.norm(unit_emb)

        # Simulate EntryFaceManager accepting Cam1 track 1
        with entry_mgr._lock:
            entry_mgr._profiles[1] = TrackProfile(1)

        with patch("services.face_service.get_face_app") as mock_face_app, \
             patch("ai.entry_face_manager.process_entry_face_crop", return_value=(True, unit_emb, None, {})), \
             patch("ai.entry_face_manager.identify_customer_by_face_embedding", return_value={"customer_id": cid, "similarity": 0.90, "name": "Test"}), \
             patch.object(reid, "extract_embedding", return_value=unit_emb):
            mock_face_app.return_value.get.return_value = []
            entry_mgr._evaluate_face_job_impl(1, fake_frame, fake_crop, (100, 50, 300, 400))

        # Cam1 track ID must NOT pollute ReID's Cam2 track_to_cid map
        self.assertNotIn(1, reid.track_to_cid)

        # Cam2 track 1349 (T349) collects 4 samples and must match cid, NOT "ALREADY ASSIGNED"
        with patch.object(reid, "extract_embedding", return_value=unit_emb):
            for _ in range(3):
                d_cid, badge = reid.associate_cam2_track(
                    fake_frame, (100, 50, 300, 400), 1349, "CAM2-T349",
                    state_mgr=self.state_mgr, active_track_ids={1349},
                )
                self.assertTrue(badge.startswith("COLLECTING"))
            d_cid, badge = reid.associate_cam2_track(
                fake_frame, (100, 50, 300, 400), 1349, "CAM2-T349",
                state_mgr=self.state_mgr, active_track_ids={1349},
            )
        self.assertEqual(d_cid, cid)
        self.assertTrue(badge.startswith("MATCH"))

        # ByteTrack ID switch on Cam2 (1349 disappears, 1389 appears): must retire 1349 and assign 1389
        with patch.object(reid, "extract_embedding", return_value=unit_emb):
            for _ in range(4):
                d_cid, badge = reid.associate_cam2_track(
                    fake_frame, (110, 60, 310, 410), 1389, "CAM2-T389",
                    state_mgr=self.state_mgr, active_track_ids={1389},
                )
        self.assertEqual(d_cid, cid)
        self.assertTrue(badge.startswith("MATCH"))
        self.assertNotIn(1349, reid.track_to_cid)
        self.assertEqual(reid.track_to_cid.get(1389), cid)

        # Simultaneously visible second track (1390 alongside active 1389) still gets ALREADY ASSIGNED
        with patch.object(reid, "extract_embedding", return_value=unit_emb):
            for _ in range(4):
                d_cid2, badge2 = reid.associate_cam2_track(
                    fake_frame, (320, 60, 520, 410), 1390, "CAM2-T390",
                    state_mgr=self.state_mgr, active_track_ids={1389, 1390},
                )
        self.assertEqual(d_cid2, "CAM2-T390")
        self.assertEqual(badge2, "ALREADY ASSIGNED")

        # Pose reach + weight drop now updates the cart automatically
        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            runtime.on_new_weight_sample(184.0, sample_ts=1.0)
            runtime.on_new_weight_sample(184.0, sample_ts=1.8)
            runtime.ingest_pose(d_cid, None, (350.0, 220.0), timestamp=2.0)
            runtime.on_new_weight_sample(0.0, sample_ts=2.4)
            runtime.on_new_weight_sample(0.0, sample_ts=3.1)
            runtime.on_new_weight_sample(0.0, sample_ts=3.8)
            runtime.on_new_weight_sample(0.0, sample_ts=4.5)
            self.assertEqual(get_cart(sid)["item_count"], 1)
        finally:
            runtime.stop()

    def test_pose_grabbing_updates_interaction_time_and_deduplicates_tracks(self):
        from unittest.mock import MagicMock, patch
        import numpy as np
        from services.pose_interaction_service import PoseInteractionManager

        cid = f"CUST_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        self.state_mgr.register_session(cid, sid)
        self.state_mgr.link_cam2_track(1349, cid, sid)

        pose_mgr = PoseInteractionManager()
        kps = np.zeros((17, 3), dtype=np.float32)
        kps[6] = [100.0, 100.0, 0.9]   # right shoulder
        kps[8] = [160.0, 140.0, 0.9]   # right elbow
        kps[10] = [320.0, 220.0, 0.9]  # right wrist inside SHELF_ROI (200..600, 100..450)

        fake_result = MagicMock()
        fake_result.keypoints.data.shape = (1, 17, 3)
        fake_result.keypoints.data.__getitem__.return_value.cpu.return_value.numpy.return_value = kps
        fake_model = MagicMock(return_value=[fake_result])

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch.object(pose_mgr, "_get_model", return_value=fake_model):
            st, _ = pose_mgr.run_pose_inference(
                frame, (50, 50, 400, 440), 1349, customer_id=cid, session_id=sid
            )
        self.assertIsNotNone(st)
        self.assertTrue(st.interaction_status.startswith("REACHING"))
        self.assertGreater(st.last_interaction_time, 0.0)
        pose_mgr.sync_to_state_manager(1349, self.state_mgr)

        # Duplicate Cam2 track for the same customer must NOT cause AMBIGUOUS rejection
        self.state_mgr.link_cam2_track(1389, cid, sid)
        self.state_mgr.set_pose_state(
            1389,
            {
                "customer_id": cid,
                "session_id": sid,
                "wrist_in_shelf": True,
                "interaction_status": "GRABBING (Water Bottle)",
                "last_interaction_time": time.time(),
                "interaction_score": 0.92,
            },
        )

        res = process_weight_event(
            {
                "event_id": f"EVT_DEDUP_{uuid.uuid4().hex[:6]}",
                "sensor_id": "SENSOR_001",
                "previous_weight_g": 184.0,
                "raw_weight_g": 0.0,
                "weight_delta_g": -184.0,
            },
            state_mgr=self.state_mgr,
            pose_mgr=pose_mgr,
        )
        self.assertTrue(res["success"])
        self.assertEqual(res["customer_id"], cid)
        self.assertEqual(get_cart(sid)["item_count"], 1)

    def test_putback_with_proximity_or_missed_pose_removes_item_and_clears_taken_state(self):
        cid = f"CUST_PB_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        self.state_mgr.register_session(cid, sid)

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            # 1. Pick 1 Water Bottle (-184g) with wrist inside SHELF_ROI
            runtime.on_new_weight_sample(184.0, sample_ts=1.0)
            runtime.on_new_weight_sample(184.0, sample_ts=1.7)
            runtime.ingest_pose(cid, (300.0, 220.0), None, timestamp=2.0)
            runtime.on_new_weight_sample(0.0, sample_ts=2.4)
            runtime.on_new_weight_sample(0.0, sample_ts=3.1)
            runtime.on_new_weight_sample(0.0, sample_ts=3.8)
            runtime.on_new_weight_sample(0.0, sample_ts=4.5)
            self.assertEqual(get_cart(sid)["item_count"], 1)
            self.assertIsNotNone(self.state_mgr.get_last_confirmed_taken())

            # 2. Put back (+184g) with wrist in shelf proximity buffer (just outside strict ROI)
            runtime.ingest_pose(cid, (170.0, 220.0), None, timestamp=10.0)
            runtime.on_new_weight_sample(184.0, sample_ts=10.4)
            runtime.on_new_weight_sample(184.0, sample_ts=11.1)
            runtime.on_new_weight_sample(184.0, sample_ts=11.8)
            runtime.on_new_weight_sample(184.0, sample_ts=12.5)
            self.assertEqual(get_cart(sid)["item_count"], 0)
            self.assertIsNone(self.state_mgr.get_last_confirmed_taken())

            # 3. Pick again, then put back when pose/ReID was temporarily lost -> resolves on expiry for sole cart holder
            runtime.ingest_pose(cid, (300.0, 220.0), None, timestamp=20.0)
            runtime.on_new_weight_sample(0.0, sample_ts=20.4)
            runtime.on_new_weight_sample(0.0, sample_ts=21.1)
            runtime.on_new_weight_sample(0.0, sample_ts=21.8)
            runtime.on_new_weight_sample(0.0, sample_ts=22.5)
            self.assertEqual(get_cart(sid)["item_count"], 1)

            runtime.on_new_weight_sample(184.0, sample_ts=30.0)
            runtime.on_new_weight_sample(184.0, sample_ts=30.7)
            runtime.on_new_weight_sample(184.0, sample_ts=31.4)
            runtime.on_new_weight_sample(184.0, sample_ts=32.1)
            self.assertEqual(get_cart(sid)["item_count"], 1)  # Pending during fusion window
            runtime._expire_pending_weight_events(now=37.0)
            self.assertEqual(get_cart(sid)["item_count"], 0)
        finally:
            runtime.stop()

    def test_unmatched_putback_with_multiple_cart_holders_remains_ambiguous(self):
        cid1 = f"CUST_A_{uuid.uuid4().hex[:6]}"
        cid2 = f"CUST_B_{uuid.uuid4().hex[:6]}"
        sid1 = get_or_create_active_session(cid1)["session"].session_id
        sid2 = get_or_create_active_session(cid2)["session"].session_id
        self.state_mgr.register_session(cid1, sid1)
        self.state_mgr.register_session(cid2, sid2)
        add_item(sid1, "PRODUCT_001", quantity=1)
        add_item(sid2, "PRODUCT_001", quantity=1)

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            runtime.on_new_weight_sample(0.0, sample_ts=1.0)
            runtime.on_new_weight_sample(0.0, sample_ts=1.7)
            runtime.on_new_weight_sample(184.0, sample_ts=10.0)
            runtime.on_new_weight_sample(184.0, sample_ts=10.7)
            runtime.on_new_weight_sample(184.0, sample_ts=11.4)
            runtime.on_new_weight_sample(184.0, sample_ts=12.1)
            runtime._expire_pending_weight_events(now=17.0)
            self.assertEqual(get_cart(sid1)["item_count"], 1)
            self.assertEqual(get_cart(sid2)["item_count"], 1)
        finally:
            runtime.stop()

    def test_sole_active_customer_partial_arm_reid_matches_even_after_300s(self):
        from unittest.mock import patch
        import numpy as np
        from reid_engine import PersonReIDEngine

        reid = PersonReIDEngine()
        cid = f"CUST_ARM_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        self.state_mgr.register_customer(cid)
        self.state_mgr.register_session(cid, sid, camera1_track_id=1)

        # Gallery embedding from Camera 1 (upper body + face)
        gal_emb = np.zeros(512, dtype=np.float32)
        gal_emb[0] = 1.0
        gal_crop = np.full((240, 120, 3), 180, dtype=np.uint8)
        reid.register_gallery_feature(cid, gal_emb, gal_crop)
        # Simulate >5 minutes (400s) elapsed since initial Camera 1 verification
        reid.gallery[cid]["entered_at"] = time.time() - 400.0

        # Camera 2 arm-only crop gives ~0.62 appearance similarity and mismatched shape (~0.60 total score)
        arm_emb = np.zeros(512, dtype=np.float32)
        arm_emb[0] = 0.65
        arm_emb[1] = (1.0 - 0.65 ** 2) ** 0.5
        arm_frame = np.full((480, 640, 3), 90, dtype=np.uint8)

        with patch.object(reid, "extract_embedding", return_value=arm_emb):
            for _ in range(3):
                d_cid, badge = reid.associate_cam2_track(
                    arm_frame, (220, 150, 520, 310), 1101, "CAM2-T101",
                    state_mgr=self.state_mgr, active_track_ids={1101},
                )
                self.assertTrue(badge.startswith("COLLECTING"))
            d_cid, badge = reid.associate_cam2_track(
                arm_frame, (220, 150, 520, 310), 1101, "CAM2-T101",
                state_mgr=self.state_mgr, active_track_ids={1101},
            )
        self.assertEqual(d_cid, cid)
        self.assertTrue(badge.startswith("MATCH"))

        # Multi-customer scenario with partial/uncertain score must NOT auto-match
        cid2 = f"CUST_ARM2_{uuid.uuid4().hex[:6]}"
        self.state_mgr.register_customer(cid2)
        gal_emb2 = np.zeros(512, dtype=np.float32)
        gal_emb2[2] = 1.0
        reid.register_gallery_feature(cid2, gal_emb2, gal_crop)
        with patch.object(reid, "extract_embedding", return_value=arm_emb):
            for _ in range(4):
                d_cid_multi, badge_multi = reid.associate_cam2_track(
                    arm_frame, (220, 150, 520, 310), 1102, "CAM2-T102",
                    state_mgr=self.state_mgr, active_track_ids={1101, 1102},
                )
        self.assertEqual(d_cid_multi, "CAM2-T102")
        self.assertTrue(badge_multi.startswith("UNCERTAIN"))

    def test_soda_can_vision_plus_weight_disambiguation_on_sensor_001(self):
        from services.pose_interaction_service import PoseInteractionManager

        cid = f"CUST_CAN_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        self.state_mgr.register_session(cid, sid)

        pose_mgr = PoseInteractionManager()
        soda_obj = [{
            "bbox": (260, 180, 340, 300),
            "label": "Soda Can (Pepsi)",
            "raw_label": "Pepsi",
            "conf": 0.88,
            "product_id": "PRODUCT_005",
        }]
        resolved_pose_prod = pose_mgr.get_shelf_product_for_position(300.0, 240.0, soda_obj)
        self.assertEqual(resolved_pose_prod["product_id"], "PRODUCT_005")
        self.assertEqual(resolved_pose_prod["name"], "Soda Can")

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            # Scale starts with Soda Can (392g) + Water Bottle (184g) = 576g
            runtime.on_new_weight_sample(576.0, sample_ts=1.0)
            runtime.on_new_weight_sample(576.0, sample_ts=1.8)
            runtime.ingest_pose(
                cid, None, (300.0, 240.0), timestamp=2.0, detected_objects=soda_obj
            )
            # Pick Soda Can (-392g -> 184g remaining, within 385-400g range)
            runtime.on_new_weight_sample(184.0, sample_ts=2.4)
            runtime.on_new_weight_sample(184.0, sample_ts=3.1)
            runtime.on_new_weight_sample(184.0, sample_ts=3.8)
            runtime.on_new_weight_sample(184.0, sample_ts=4.5)

            cart = get_cart(sid)
            self.assertEqual(cart["item_count"], 1)
            self.assertEqual(cart["items"][0]["product_id"], "PRODUCT_005")
            self.assertEqual(cart["items"][0]["name"], "Soda Can")
            self.assertEqual(cart["total"], "120.00")

            # Now pick Water Bottle (-184g -> 0g remaining) with bottle detected
            bottle_obj = [{
                "bbox": (360, 180, 420, 310),
                "label": "bottle",
                "conf": 0.75,
            }]
            runtime.ingest_pose(
                cid, None, (380.0, 240.0), timestamp=8.0, detected_objects=bottle_obj
            )
            runtime.on_new_weight_sample(0.0, sample_ts=8.4)
            runtime.on_new_weight_sample(0.0, sample_ts=9.1)
            runtime.on_new_weight_sample(0.0, sample_ts=9.8)
            runtime.on_new_weight_sample(0.0, sample_ts=10.5)

            cart2 = get_cart(sid)
            self.assertEqual(cart2["item_count"], 2)
            self.assertEqual(cart2["total"], "140.00")
        finally:
            runtime.stop()

    def test_coco_cup_detection_maps_to_soda_can_and_zone_a(self):
        from unittest.mock import MagicMock, patch
        import numpy as np
        import vision_pipeline

        class _Scalar:
            def __init__(self, val):
                self._val = val

            def item(self):
                return self._val

        class _Xyxy:
            def __init__(self, coords):
                self._coords = coords

            def tolist(self):
                return list(self._coords)

        class _FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = _Scalar(cls_id)
                self.conf = _Scalar(conf)
                self.xyxy = [_Xyxy(xyxy)]
                self.id = None

        class _FakeResult:
            def __init__(self, boxes):
                self.boxes = boxes

        class _FakeCam2Model:
            names = {0: "person", 39: "bottle", 41: "cup"}

        detector = vision_pipeline.BatchedDetector.__new__(vision_pipeline.BatchedDetector)
        detector.state_mgr = self.state_mgr
        detector.entry_face_mgr = None
        detector.reid_engine = None
        detector.pose_mgr = MagicMock()
        detector.pose_mgr.get_all_display_info.return_value = {}
        detector.fusion_runtime = None
        detector._det_lock = __import__("threading").Lock()
        detector._state = {
            "cam1": {"boxes": [], "tracks": {}, "badge": "", "bcolor": (0, 0, 0)},
            "cam2": {"boxes": [], "tracks": {}, "badge": "", "bcolor": (0, 0, 0), "detected_objects": []},
        }

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_res = _FakeResult([_FakeBox(41, 0.31, (360, 160, 440, 360))])
        with patch.object(vision_pipeline, "_get_cam2_model", return_value=_FakeCam2Model()):
            detector._parse_and_draw(fake_res, frame, "SHELF CAM", cam_key="cam2", is_entry=False)

        dets = detector._state["cam2"]["detected_objects"]
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["product_id"], "PRODUCT_005")
        self.assertEqual(dets[0]["label"], "Soda Can (can)")

        matrix = detector.get_shelf_matrix_status()
        self.assertEqual(matrix["zones"][0]["product_id"], "PRODUCT_005")
        self.assertEqual(matrix["zones"][0]["name"], "Soda Can")

        # Duplicate overlapping COCO cup/bottle box is suppressed when drink_can already detected it
        extra = [{
            "bbox": (360, 160, 440, 360),
            "label": "Soda Can (coca350ml)",
            "raw_label": "coca350ml",
            "conf": 0.72,
            "product_id": "PRODUCT_005",
        }]
        with patch.object(vision_pipeline, "_get_cam2_model", return_value=_FakeCam2Model()):
            detector._parse_and_draw(fake_res, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=extra)
        dets2 = detector._state["cam2"]["detected_objects"]
        self.assertEqual(len(dets2), 1)
        self.assertEqual(dets2[0]["raw_label"], "coca350ml")

    def test_soda_can_holdover_clears_on_pickup_and_disambiguates_bottle_overlap(self):
        from unittest.mock import MagicMock, patch
        import numpy as np
        import vision_pipeline
        from services.product_service import resolve_product_for_sensor_and_vision

        class _Scalar:
            def __init__(self, val):
                self._val = val

            def item(self):
                return self._val

        class _Xyxy:
            def __init__(self, coords):
                self._coords = coords

            def tolist(self):
                return list(self._coords)

        class _FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = _Scalar(cls_id)
                self.conf = _Scalar(conf)
                self.xyxy = [_Xyxy(xyxy)]
                self.id = None

        class _FakeResult:
            def __init__(self, boxes):
                self.boxes = boxes

        class _FakeCam2Model:
            names = {0: "person", 39: "bottle", 41: "cup"}

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            detector = vision_pipeline.BatchedDetector.__new__(vision_pipeline.BatchedDetector)
            detector.state_mgr = self.state_mgr
            detector.entry_face_mgr = None
            detector.reid_engine = None
            detector.pose_mgr = MagicMock()
            detector.pose_mgr.get_all_display_info.return_value = {}
            detector.fusion_runtime = runtime
            detector._det_lock = __import__("threading").Lock()
            detector._state = {
                "cam1": {"boxes": [], "tracks": {}, "badge": "", "bcolor": (0, 0, 0)},
                "cam2": {"boxes": [], "tracks": {}, "badge": "", "bcolor": (0, 0, 0), "detected_objects": []},
            }

            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            soda_extra = [{
                "bbox": (340, 170, 420, 330),
                "label": "Soda Can (coca350ml)",
                "raw_label": "coca350ml",
                "conf": 0.24,
                "product_id": "PRODUCT_005",
            }]
            with patch.object(vision_pipeline, "_get_cam2_model", return_value=_FakeCam2Model()):
                detector._parse_and_draw(None, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=soda_extra)
                self.assertEqual(detector.get_shelf_matrix_status()["zones"][0]["product_id"], "PRODUCT_005")

                # Next frame: drink_can drops out and COCO misclassifies the overlapping box as bottle (39)
                bottle_res = _FakeResult([_FakeBox(39, 0.55, (345, 175, 418, 328))])
                detector._parse_and_draw(bottle_res, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=[])
                dets = detector._state["cam2"]["detected_objects"]
                self.assertEqual(len(dets), 1)
                self.assertEqual(dets[0]["product_id"], "PRODUCT_005")
                self.assertEqual(runtime._recent_vision_product["product_id"], "PRODUCT_005")

                # Once Soda Can pickup is confirmed, holdover clears immediately
                self.state_mgr.record_weight_confirmed_taken(
                    "CUST_TEST", {"product_id": "PRODUCT_005", "name": "Soda Can", "price": "₹120.00"}
                )
                detector._parse_and_draw(None, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=[])
                self.assertEqual(detector._state["cam2"]["detected_objects"], [])

            # Weight disambiguation when COCO mislabels a 392.5g Soda Can as generic 'bottle'
            prod_can = resolve_product_for_sensor_and_vision("SENSOR_001", weight_delta_g=-392.5, vision_label="bottle")
            self.assertEqual(prod_can.product_id, "PRODUCT_005")
            prod_bottles = resolve_product_for_sensor_and_vision("SENSOR_001", weight_delta_g=-368.0, vision_label="bottle")
            self.assertEqual(prod_bottles.product_id, "PRODUCT_001")
        finally:
            runtime.stop()

    def test_detect_drinks_in_roi_padded_crop_and_coco_fallback(self):
        from unittest.mock import patch
        import numpy as np
        import vision_pipeline

        class _Scalar:
            def __init__(self, val):
                self._val = val

            def item(self):
                return self._val

        class _Xyxy:
            def __init__(self, coords):
                self._coords = coords

            def tolist(self):
                return list(self._coords)

        class _FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = _Scalar(cls_id)
                self.conf = _Scalar(conf)
                self.xyxy = [_Xyxy(xyxy)]

        class _FakeRes:
            def __init__(self, boxes):
                self.boxes = boxes

        class _FakeDrinkModel:
            names = {4: "coca350ml"}

            def __init__(self, return_boxes):
                self.return_boxes = return_boxes
                self.last_shape = None

            def __call__(self, crop, **kwargs):
                self.last_shape = crop.shape[:2]
                return [_FakeRes(self.return_boxes)]

        class _FakeCocoModel:
            names = {41: "cup"}

            def predict(self, crop, **kwargs):
                return [_FakeRes([_FakeBox(41, 0.24, (20, 20, 80, 120))])]

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        empty_drink = _FakeDrinkModel([])
        with patch.object(vision_pipeline, "_get_drink_model", return_value=empty_drink), \
             patch.object(vision_pipeline, "_get_cam2_model", return_value=_FakeCocoModel()):
            # SHELF_ROI (200,100,600,450) padded by 40 -> (160,60,640,480) = 420x480
            dets = vision_pipeline._detect_drinks_in_roi(frame, allow_coco_fallback=True)

        self.assertEqual(empty_drink.last_shape, (420, 480))
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["product_id"], "PRODUCT_005")
        self.assertEqual(dets[0]["bbox"], (180, 80, 240, 180))

    def test_strong_water_bottle_overrides_weak_soda_can_false_positive(self):
        from unittest.mock import MagicMock, patch
        import numpy as np
        import vision_pipeline

        class _Scalar:
            def __init__(self, val):
                self._val = val

            def item(self):
                return self._val

        class _Xyxy:
            def __init__(self, coords):
                self._coords = coords

            def tolist(self):
                return list(self._coords)

        class _FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = _Scalar(cls_id)
                self.conf = _Scalar(conf)
                self.xyxy = [_Xyxy(xyxy)]
                self.id = None

        class _FakeResult:
            def __init__(self, boxes):
                self.boxes = boxes

        class _FakeCam2Model:
            names = {0: "person", 39: "bottle", 41: "cup"}

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            detector = vision_pipeline.BatchedDetector.__new__(vision_pipeline.BatchedDetector)
            detector.state_mgr = self.state_mgr
            detector.entry_face_mgr = None
            detector.reid_engine = None
            detector.pose_mgr = MagicMock()
            detector.pose_mgr.get_all_display_info.return_value = {}
            detector.fusion_runtime = runtime
            detector._det_lock = __import__("threading").Lock()
            detector._state = {
                "cam1": {"boxes": [], "tracks": {}, "badge": "", "bcolor": (0, 0, 0)},
                "cam2": {"boxes": [], "tracks": {}, "badge": "", "bcolor": (0, 0, 0), "detected_objects": []},
            }

            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            weak_soda_fp = [{
                "bbox": (300, 210, 370, 310),
                "label": "Soda Can (coca350ml)",
                "raw_label": "coca350ml",
                "conf": 0.29,
                "product_id": "PRODUCT_005",
            }]
            bottle_res = _FakeResult([_FakeBox(39, 0.85, (289, 197, 379, 449))])
            with patch.object(vision_pipeline, "_get_cam2_model", return_value=_FakeCam2Model()):
                # 1. Strong bottle (0.85) beats weak overlapping/nested drink_can false positive (0.29)
                detector._parse_and_draw(
                    bottle_res, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=weak_soda_fp
                )
                dets = detector._state["cam2"]["detected_objects"]
                self.assertEqual(len(dets), 1)
                self.assertEqual(dets[0]["product_id"], "PRODUCT_001")
                self.assertEqual(dets[0]["label"], "bottle")
                self.assertEqual(detector.get_shelf_matrix_status()["zones"][0]["product_id"], "PRODUCT_001")
                self.assertEqual(detector.get_shelf_matrix_status()["zones"][0]["name"], "Water Bottle")
                self.assertEqual(runtime._recent_vision_product["product_id"], "PRODUCT_001")

                # 2. Brief 1-frame bottle dropout with weak <0.40 drink_can flicker stays Water Bottle
                detector._parse_and_draw(
                    None, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=weak_soda_fp
                )
                dets2 = detector._state["cam2"]["detected_objects"]
                self.assertEqual(len(dets2), 1)
                self.assertEqual(dets2[0]["product_id"], "PRODUCT_001")
                self.assertEqual(detector.get_shelf_matrix_status()["zones"][0]["product_id"], "PRODUCT_001")

                # 3. Real Soda Can (>=0.40) immediately switches Zone A back to Soda Can
                real_soda = [{
                    "bbox": (300, 210, 370, 360),
                    "label": "Soda Can (coca350ml)",
                    "raw_label": "coca350ml",
                    "conf": 0.68,
                    "product_id": "PRODUCT_005",
                }]
                detector._parse_and_draw(
                    None, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=real_soda
                )
                self.assertEqual(detector.get_shelf_matrix_status()["zones"][0]["product_id"], "PRODUCT_005")
                self.assertEqual(runtime._recent_vision_product["product_id"], "PRODUCT_005")

                # 4. If a weak soda flicker (0.23) is cached first, a strong bottle (0.85) clears it
                now_ts = __import__("time").monotonic()
                detector._state["cam2"]["_soda_holdover_objs"] = [{
                    "bbox": (300, 210, 370, 360),
                    "label": "Soda Can (coca350ml)",
                    "raw_label": "coca350ml",
                    "conf": 0.23,
                    "product_id": "PRODUCT_005",
                }]
                detector._state["cam2"]["_soda_holdover_ts"] = now_ts
                runtime._recent_vision_product = {
                    "product_id": "PRODUCT_005",
                    "label": "coca350ml",
                    "conf": 0.23,
                    "timestamp": now_ts,
                }
                detector._parse_and_draw(
                    bottle_res, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=[]
                )
                self.assertEqual(detector.get_shelf_matrix_status()["zones"][0]["product_id"], "PRODUCT_001")
                self.assertEqual(runtime._recent_vision_product["product_id"], "PRODUCT_001")
        finally:
            runtime.stop()

    def test_roi_bottle_verification_and_hand_only_reach_updates_cart_and_keeps_boxes(self):
        from unittest.mock import MagicMock, patch
        import numpy as np
        import vision_pipeline

        class _Scalar:
            def __init__(self, val):
                self._val = val

            def item(self):
                return self._val

        class _Xyxy:
            def __init__(self, coords):
                self._coords = coords

            def tolist(self):
                return list(self._coords)

        class _FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = _Scalar(cls_id)
                self.conf = _Scalar(conf)
                self.xyxy = [_Xyxy(xyxy)]
                self.id = None

        class _FakeRes:
            def __init__(self, boxes):
                self.boxes = boxes

        class _FakeDrinkModel:
            names = {4: "coca350ml"}

            def __call__(self, crop, **kwargs):
                # Weak false positive on water bottle inside ROI crop
                return [_FakeRes([_FakeBox(4, 0.29, (140, 140, 220, 340))])]

        class _FakeCocoModel:
            names = {0: "person", 39: "bottle", 41: "cup"}

            def predict(self, crop, **kwargs):
                return [_FakeRes([_FakeBox(39, 0.88, (130, 130, 225, 380))])]

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch.object(vision_pipeline, "_get_drink_model", return_value=_FakeDrinkModel()), \
             patch.object(vision_pipeline, "_get_cam2_model", return_value=_FakeCocoModel()):
            roi_dets = vision_pipeline._detect_drinks_in_roi(frame, allow_coco_fallback=False)
        self.assertEqual(len(roi_dets), 1)
        self.assertEqual(roi_dets[0]["product_id"], "PRODUCT_001")
        self.assertEqual(roi_dets[0]["label"], "bottle")

        cid = f"CUST_HAND_{uuid.uuid4().hex[:6]}"
        sid = get_or_create_active_session(cid)["session"].session_id
        self.state_mgr.register_customer(cid)
        self.state_mgr.register_session(cid, sid, camera1_track_id=1)

        runtime = ShelfFusionRuntime(state_mgr=self.state_mgr, sensor_id="SENSOR_001")
        try:
            detector = vision_pipeline.BatchedDetector.__new__(vision_pipeline.BatchedDetector)
            detector.state_mgr = self.state_mgr
            detector.entry_face_mgr = None
            detector.reid_engine = None
            detector.pose_mgr = MagicMock()
            detector.pose_mgr.should_run_pose.return_value = False
            detector.pose_mgr.get_display_info.return_value = {"active_wrist": None}
            detector.fusion_runtime = runtime
            detector._det_lock = __import__("threading").Lock()
            detector._state = {
                "cam1": {"boxes": [], "tracks": {}, "badge": "", "bcolor": (0, 0, 0)},
                "cam2": {"boxes": [], "tracks": {}, "badge": "", "bcolor": (0, 0, 0), "detected_objects": []},
            }

            # Baseline scale weight with 1 Water Bottle (184g)
            t0 = time.monotonic()
            runtime.on_new_weight_sample(184.0, sample_ts=t0 - 1.5)
            runtime.on_new_weight_sample(184.0, sample_ts=t0 - 0.8)

            # Frame 1: Water bottle visible, stationary (no hand motion -> diff_mask zeros)
            fg_zero = np.zeros((240, 320), dtype=np.uint8)
            diff_zero = np.zeros((240, 320), dtype=np.uint8)
            bottle_res = _FakeRes([_FakeBox(39, 0.85, (289, 197, 379, 449))])
            with patch.object(vision_pipeline, "_get_cam2_model", return_value=_FakeCocoModel()):
                detector._parse_and_draw(
                    bottle_res, frame, "SHELF CAM", cam_key="cam2", is_entry=False,
                    extra_objects=[], fg_mask=fg_zero, diff_mask=diff_zero,
                )
            self.assertFalse(runtime.get_status()["pose_reach_active"])

            # Frame 2: Hand-only reach into SHELF_ROI (YOLO detects 0 person boxes AND hand occludes bottle)
            fg_hand = np.zeros((240, 320), dtype=np.uint8)
            diff_hand = np.zeros((240, 320), dtype=np.uint8)
            # Half-res SHELF_ROI is (100..300, 50..225); draw a moving hand+arm blob inside
            fg_hand[110:170, 140:210] = 255
            diff_hand[115:165, 145:205] = 255
            with patch.object(vision_pipeline, "_get_cam2_model", return_value=_FakeCocoModel()):
                detector._parse_and_draw(
                    None, frame, "SHELF CAM", cam_key="cam2", is_entry=False,
                    extra_objects=[], fg_mask=fg_hand, diff_mask=diff_hand,
                )

            # Both Water Bottle holdover box AND Hand Reach box remain visible!
            cam2_boxes = detector._state["cam2"]["boxes"]
            self.assertTrue(any(b.get("is_object") and b.get("product_id") == "PRODUCT_001" for b in cam2_boxes))
            self.assertTrue(any(b.get("track_id") == vision_pipeline.CAM2_HAND_TRACK_ID for b in cam2_boxes))
            self.assertTrue(runtime.get_status()["pose_reach_active"])

            # Pick up Water Bottle (-184g -> 0g): cart updates instead of Ignored bump!
            t_pick = time.monotonic()
            runtime.on_new_weight_sample(0.0, sample_ts=t_pick + 0.1)
            runtime.on_new_weight_sample(0.0, sample_ts=t_pick + 0.8)
            runtime.on_new_weight_sample(0.0, sample_ts=t_pick + 1.5)
            runtime.on_new_weight_sample(0.0, sample_ts=t_pick + 2.2)
            cart = get_cart(sid)
            self.assertEqual(cart["item_count"], 1)
            self.assertEqual(cart["items"][0]["product_id"], "PRODUCT_001")
        finally:
            runtime.stop()


if __name__ == "__main__":
    unittest.main()
