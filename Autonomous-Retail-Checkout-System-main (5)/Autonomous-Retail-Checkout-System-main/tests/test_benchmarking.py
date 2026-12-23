"""Unit and integration tests for benchmarking, Table I summary, VISION_ONLY_BASELINE,
FORCE_CPU_ONLY, and trial recording/replay (benchmarks/run_trials.py)."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest

import config
from benchmark_logger import BenchmarkLogger, STAGE_COLUMNS, summarize_csv
from benchmarks.run_trials import (
    compute_summary_metrics,
    format_summary_table,
    replay_session,
)
from benchmarks.summarize_table1 import format_table1
from services.shelf_fusion_runtime import ShelfFusionRuntime
from services.smart_shelf_fusion_engine import (
    ProductConfig,
    ShelfROI,
    SmartShelfFusionEngine,
    TransactionType,
)
from services.vision_only_baseline import VisionOnlyBaselineEngine
from state_manager import GlobalStateManager


class TestBenchmarkingSuite(unittest.TestCase):
    def test_benchmark_logger_and_summarize_table1(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "latency_log.csv")
            blog = BenchmarkLogger(log_path=csv_path, enabled=True, batch_size=1)
            for v in (10.0, 20.0, 30.0, 40.0):
                blog.log_stage("detection_tracking_ms", v, camera="cam2")
                blog.log_stage("pose_ms", v / 2.0, camera="cam2")
            blog.log_stage("face_id_ms", 120.0, camera="cam1", shopper_id="CUST001")
            blog.log_stage("reid_ms", 35.0, camera="cam2", shopper_id="CUST001")
            blog.log_transaction_commit(12.5, shopper_id="CUST001", transaction_type="PICK")
            blog.flush()

            self.assertTrue(os.path.exists(csv_path))
            summary = summarize_csv(csv_path)
            self.assertEqual(summary["detection_tracking_ms"]["count"], 4)
            self.assertAlmostEqual(summary["detection_tracking_ms"]["mean_ms"], 25.0, places=2)
            self.assertAlmostEqual(summary["pose_ms"]["mean_ms"], 12.5, places=2)
            self.assertEqual(summary["face_id_ms"]["count"], 1)
            self.assertEqual(summary["reid_ms"]["count"], 1)
            self.assertEqual(summary["fusion_commit_ms"]["count"], 1)
            self.assertAlmostEqual(summary["e2e_decision_ms"]["mean_ms"], 40.0 + 20.0 + 12.5, places=2)

            table = format_table1(summary)
            for col_label in ("Detection + Tracking", "Pose Estimation", "Face ID", "Person Re-ID", "Fusion + Cart Commit", "End-to-End Decision"):
                self.assertIn(col_label, table)

    def test_vision_only_baseline_object_presence_absence(self):
        roi = ShelfROI(100.0, 100.0, 400.0, 400.0)
        prod = ProductConfig("PRODUCT_001", "Water Bottle", unit_weight_g=250.0, price=20.0)
        eng = VisionOnlyBaselineEngine("SENSOR_001", roi, prod)

        two_bottles = [
            {"bbox": (150, 150, 190, 240), "label": "bottle", "conf": 0.9},
            {"bbox": (250, 150, 290, 240), "label": "bottle", "conf": 0.88},
        ]
        one_bottle = [
            {"bbox": (150, 150, 190, 240), "label": "bottle", "conf": 0.9},
        ]

        # 1. PICK: 2 bottles -> wrist enters -> 1 bottle on exit
        eng.process_pose_keypoints({"wrist_right": (50.0, 50.0, 0.9)}, "CUST_1", timestamp=1.0, detected_objects=two_bottles)
        eng.process_pose_keypoints({"wrist_right": (220.0, 220.0, 0.9)}, "CUST_1", timestamp=1.1, detected_objects=two_bottles)
        eng.process_pose_keypoints({"wrist_right": (50.0, 50.0, 0.9)}, "CUST_1", timestamp=1.4, detected_objects=one_bottle)
        evt_pick = eng.evaluate_fusion()
        self.assertIsNotNone(evt_pick)
        self.assertEqual(evt_pick["transaction_type"], TransactionType.PICK.value)
        self.assertEqual(evt_pick["quantity"], 1)

        # 2. PUT_BACK: 1 bottle -> wrist enters -> 2 bottles on exit
        eng.process_pose_keypoints({"wrist_right": (220.0, 220.0, 0.9)}, "CUST_1", timestamp=2.0, detected_objects=one_bottle)
        eng.process_pose_keypoints({"wrist_right": (50.0, 50.0, 0.9)}, "CUST_1", timestamp=2.3, detected_objects=two_bottles)
        evt_put = eng.evaluate_fusion()
        self.assertIsNotNone(evt_put)
        self.assertEqual(evt_put["transaction_type"], TransactionType.PUT_BACK.value)
        self.assertEqual(evt_put["quantity"], 1)

        # 3. BROWSE_DISCARD: 2 bottles -> wrist enters -> 2 bottles on exit
        eng.process_pose_keypoints({"wrist_right": (220.0, 220.0, 0.9)}, "CUST_1", timestamp=3.0, detected_objects=two_bottles)
        eng.process_pose_keypoints({"wrist_right": (50.0, 50.0, 0.9)}, "CUST_1", timestamp=3.3, detected_objects=two_bottles)
        evt_browse = eng.evaluate_fusion()
        self.assertIsNotNone(evt_browse)
        self.assertEqual(evt_browse["transaction_type"], TransactionType.BROWSE_DISCARD.value)

    def test_shelf_fusion_runtime_vision_only_disables_hx711(self):
        state_mgr = GlobalStateManager()
        rt = ShelfFusionRuntime(state_mgr=state_mgr, sensor_id="SENSOR_001", vision_only_baseline=True)
        try:
            self.assertIsInstance(rt.engine, VisionOnlyBaselineEngine)
            rt.start_hardware()
            self.assertIsNone(rt._provider)
            self.assertIsNone(rt._bridge)
            rt.on_new_weight_sample(750.0)
            status = rt.get_status()
            self.assertTrue(status["vision_only_baseline"])
            self.assertFalse(status["hardware_enabled"])
            self.assertEqual(status["connection_mode"], "VISION_ONLY_BASELINE")
        finally:
            rt.stop()

        rt_full = ShelfFusionRuntime(state_mgr=state_mgr, sensor_id="SENSOR_001", vision_only_baseline=False)
        try:
            self.assertIsInstance(rt_full.engine, SmartShelfFusionEngine)
            self.assertFalse(rt_full.vision_only_baseline)
        finally:
            rt_full.stop()

    def test_force_cpu_only_flag_and_reid_device(self):
        from reid_engine import PersonReIDEngine

        orig_flag = config.FORCE_CPU_ONLY
        try:
            config.FORCE_CPU_ONLY = True
            reid = PersonReIDEngine()
            self.assertEqual(reid.device.type, "cpu")
        finally:
            config.FORCE_CPU_ONLY = orig_flag

    def test_run_trials_replay_all_six_scenarios(self):
        with tempfile.TemporaryDirectory() as tmp:
            def _make_trial(tid: str, scenario: str, weights: list[tuple[float, float]], poses: list[dict], exp_cid: str = "CUST001"):
                tdir = os.path.join(tmp, tid)
                os.makedirs(tdir, exist_ok=True)
                with open(os.path.join(tdir, "trial_meta.json"), "w", encoding="utf-8") as f:
                    json.dump({
                        "trial_id": tid,
                        "scenario": scenario,
                        "expected_customer_id": exp_cid,
                        "predicted_customer_id": exp_cid,
                    }, f)
                with open(os.path.join(tdir, "weight_stream.csv"), "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["monotonic_s", "raw_weight_g"])
                    for ts, wg in weights:
                        w.writerow([ts, wg])
                with open(os.path.join(tdir, "pose_keypoints.csv"), "w", newline="", encoding="utf-8") as f:
                    dw = csv.DictWriter(f, fieldnames=["monotonic_s", "shopper_id", "left_x", "left_y", "right_x", "right_y", "confidence", "detected_objects_json"])
                    dw.writeheader()
                    dw.writerows(poses)

            def _stable(val: float, t0: float, n: int = 12, dt: float = 0.025):
                return [(round(t0 + i * dt, 4), val) for i in range(n)]

            two_objs = json.dumps([
                {"bbox": [250, 150, 290, 240], "label": "bottle", "conf": 0.9},
                {"bbox": [350, 150, 390, 240], "label": "bottle", "conf": 0.9},
            ])
            one_obj = json.dumps([
                {"bbox": [250, 150, 290, 240], "label": "bottle", "conf": 0.9},
            ])
            zero_objs = json.dumps([])

            # 1_single_pick (-250g)
            _make_trial(
                "T001_1_single_pick", "1_single_pick",
                _stable(1000.0, 1.0) + [(1.35, 1040.0)] + _stable(750.0, 1.45),
                [
                    {"monotonic_s": 1.32, "shopper_id": "CUST001", "right_x": 300, "right_y": 250, "confidence": 0.95, "detected_objects_json": two_objs},
                    {"monotonic_s": 1.42, "shopper_id": "CUST001", "right_x": 50, "right_y": 50, "confidence": 0.95, "detected_objects_json": one_obj},
                ],
            )
            # 2_multi_pick (-500g)
            _make_trial(
                "T002_2_multi_pick", "2_multi_pick",
                _stable(1000.0, 1.0) + [(1.35, 1050.0)] + _stable(500.0, 1.45),
                [
                    {"monotonic_s": 1.32, "shopper_id": "CUST001", "right_x": 300, "right_y": 250, "confidence": 0.95, "detected_objects_json": two_objs},
                    {"monotonic_s": 1.42, "shopper_id": "CUST001", "right_x": 50, "right_y": 50, "confidence": 0.95, "detected_objects_json": zero_objs},
                ],
            )
            # 3_put_back (+250g)
            _make_trial(
                "T003_3_put_back", "3_put_back",
                _stable(750.0, 1.0) + [(1.35, 790.0)] + _stable(1000.0, 1.45),
                [
                    {"monotonic_s": 1.32, "shopper_id": "CUST001", "right_x": 300, "right_y": 250, "confidence": 0.95, "detected_objects_json": one_obj},
                    {"monotonic_s": 1.42, "shopper_id": "CUST001", "right_x": 50, "right_y": 50, "confidence": 0.95, "detected_objects_json": two_objs},
                ],
            )
            # 4_browse (0g net)
            _make_trial(
                "T004_4_browse", "4_browse",
                _stable(1000.0, 1.0) + [(1.35, 1050.0)] + _stable(1000.0, 1.45),
                [
                    {"monotonic_s": 1.32, "shopper_id": "CUST001", "right_x": 300, "right_y": 250, "confidence": 0.95, "detected_objects_json": two_objs},
                    {"monotonic_s": 1.42, "shopper_id": "CUST001", "right_x": 50, "right_y": 50, "confidence": 0.95, "detected_objects_json": two_objs},
                ],
            )
            # 5_impact (no wrist)
            _make_trial(
                "T005_5_impact", "5_impact",
                _stable(1000.0, 1.0) + _stable(1260.0, 1.40),
                [],
            )
            # 6_expired (settled 2.5s after retraction > 1.8s coincidence_window_s)
            _make_trial(
                "T006_6_expired", "6_expired",
                _stable(1000.0, 1.0) + [(1.35, 1040.0)] + _stable(750.0, 4.0),
                [
                    {"monotonic_s": 1.32, "shopper_id": "CUST001", "right_x": 300, "right_y": 250, "confidence": 0.95, "detected_objects_json": two_objs},
                    {"monotonic_s": 1.40, "shopper_id": "CUST001", "right_x": 50, "right_y": 50, "confidence": 0.95, "detected_objects_json": one_obj},
                ],
            )

            fusion_csv = os.path.join(tmp, "fusion_replay.csv")
            fusion_rows = replay_session(tmp, vision_only=False, use_cached_pose=True, output_csv=fusion_csv)
            metrics = compute_summary_metrics(fusion_rows)
            self.assertEqual(metrics["pick_putback_accuracy_pct"], 100.0)
            self.assertEqual(metrics["false_positive_rejection_pct"], 100.0)
            self.assertEqual(metrics["reid_rank1_accuracy_pct"], 100.0)

            vis_csv = os.path.join(tmp, "vision_only_replay.csv")
            vis_rows = replay_session(tmp, vision_only=True, use_cached_pose=True, output_csv=vis_csv)
            vis_metrics = compute_summary_metrics(vis_rows)
            # In 6_expired, VisionOnlyBaseline cannot check weight timing so it commits PICK (false positive)
            self.assertEqual(vis_metrics["per_scenario"]["6_expired"], (0, 1))
            summary_text = format_summary_table(fusion_rows)
            self.assertIn("Pick/Put-back accuracy", summary_text)
            self.assertIn("False-positive rejection", summary_text)
            self.assertIn("Re-ID Rank-1 accuracy", summary_text)


if __name__ == "__main__":
    unittest.main()
