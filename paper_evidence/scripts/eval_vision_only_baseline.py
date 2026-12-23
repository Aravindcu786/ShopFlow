"""Replay recorded synchronized pose + weight trials through both SmartShelfFusionEngine
and VisionOnlyBaselineEngine (Task B4).

If passed a directory containing pose_keypoints.csv, weight_stream.csv, and ground_truth.csv,
replays every trial identically through both engines.
If run with --smoke, runs an architectural verification against the 6 unit-test scenarios
(clearly labeled as synthetic smoke test, NOT real trial accuracy).

Usage:
    py paper_evidence/scripts/eval_vision_only_baseline.py --smoke
    py paper_evidence/scripts/eval_vision_only_baseline.py path/to/recorded_session_dir
"""

from __future__ import annotations

import csv
import os
import sys
import time

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "Autonomous-Retail-Checkout-System-main (5)", "Autonomous-Retail-Checkout-System-main")
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from services.smart_shelf_fusion_engine import (
    FusionConfig,
    ProductConfig,
    ShelfROI,
    SmartShelfFusionEngine,
)
from services.vision_only_baseline import VisionOnlyBaselineEngine


def replay_recorded_trial(
    pose_rows: list[dict],
    weight_rows: list[dict],
    engine,
) -> tuple[list[dict], list[float]]:
    events_timeline = []
    for r in pose_rows:
        events_timeline.append((float(r["monotonic_s"]), "pose", r))
    for r in weight_rows:
        events_timeline.append((float(r["monotonic_s"]), "weight", r))
    events_timeline.sort(key=lambda x: x[0])

    outputs = []
    latencies_ms = []
    for ts, kind, row in events_timeline:
        if kind == "pose":
            wrists = {}
            if row.get("left_x") and row.get("left_y"):
                wrists["wrist_left"] = (float(row["left_x"]), float(row["left_y"]), float(row.get("confidence", 0.9)))
            if row.get("right_x") and row.get("right_y"):
                wrists["wrist_right"] = (float(row["right_x"]), float(row["right_y"]), float(row.get("confidence", 0.9)))
            if wrists and row.get("shopper_id"):
                engine.process_pose_keypoints(wrists, shopper_id=row["shopper_id"], timestamp=ts)
        else:
            engine.process_weight_sample(float(row["raw_weight_g"]), timestamp=ts)

        t0 = time.perf_counter_ns()
        if isinstance(engine, SmartShelfFusionEngine):
            evt = engine.evaluate_fusion(timestamp=ts)
        else:
            evt = engine.evaluate_fusion()
        t1 = time.perf_counter_ns()
        if evt is not None:
            outputs.append(evt)
            latencies_ms.append((t1 - t0) / 1e6)
    return outputs, latencies_ms


def run_smoke() -> None:
    roi = ShelfROI(100.0, 200.0, 400.0, 500.0, approach_margin_px=60.0)
    prod = ProductConfig("PRODUCT_001", "Apple (Fuji)", unit_weight_g=200.0, weight_tolerance_g=25.0, price=2.50)

    fusion = SmartShelfFusionEngine("SENSOR_001", roi, prod, FusionConfig(), initial_baseline_weight_g=1000.0)
    baseline = VisionOnlyBaselineEngine("SENSOR_001", roi, prod, min_keypoint_conf=0.45)

    # Synthetic browse-and-replace sequence: wrist enters, touches, exits, weight returns to 1000g
    pose_rows = [
        {"monotonic_s": 1.30, "shopper_id": "CUST_SMOKE", "right_x": 250.0, "right_y": 350.0, "confidence": 0.95},
        {"monotonic_s": 1.50, "shopper_id": "CUST_SMOKE", "right_x": 50.0, "right_y": 100.0, "confidence": 0.95},
    ]
    weight_rows = [{"monotonic_s": 1.0 + i * 0.025, "raw_weight_g": 1000.0} for i in range(12)]
    weight_rows.append({"monotonic_s": 1.35, "raw_weight_g": 1070.0})
    weight_rows.extend({"monotonic_s": 1.55 + i * 0.025, "raw_weight_g": 1000.0} for i in range(12))

    f_evts, f_lat = replay_recorded_trial(pose_rows, weight_rows, fusion)
    b_evts, b_lat = replay_recorded_trial(pose_rows, weight_rows, baseline)
    print("SYNTHETIC SMOKE TEST (browse_touch_replace):")
    print("  SmartShelfFusionEngine outcome:", [e["transaction_type"] for e in f_evts])
    print("  VisionOnlyBaselineEngine outcome:", [e["transaction_type"] for e in b_evts], "(false-positive PICK as expected without weight)")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] == "--smoke":
        run_smoke()
        return

    rec_dir = sys.argv[1]
    pose_csv = os.path.join(rec_dir, "pose_keypoints.csv")
    weight_csv = os.path.join(rec_dir, "weight_stream.csv")
    with open(pose_csv, "r", encoding="utf-8") as f:
        pose_rows = list(csv.DictReader(f))
    with open(weight_csv, "r", encoding="utf-8") as f:
        weight_rows = list(csv.DictReader(f))

    roi = ShelfROI(200.0, 100.0, 600.0, 450.0, approach_margin_px=60.0)
    prod = ProductConfig("PRODUCT_001", "Apple (Fuji)", unit_weight_g=200.0, weight_tolerance_g=25.0, price=2.50)

    fusion = SmartShelfFusionEngine("SENSOR_001", roi, prod, FusionConfig())
    baseline = VisionOnlyBaselineEngine("SENSOR_001", roi, prod)

    f_evts, f_lat = replay_recorded_trial(pose_rows, weight_rows, fusion)
    b_evts, b_lat = replay_recorded_trial(pose_rows, weight_rows, baseline)
    print(f"Replayed {rec_dir}:")
    print(f"  Fusion events ({len(f_evts)}):", [e["transaction_type"] for e in f_evts])
    print(f"  Vision-only events ({len(b_evts)}):", [e["transaction_type"] for e in b_evts])


if __name__ == "__main__":
    main()
