"""Trial recording, replay, and accuracy summary CLI for ShopFlow IEEE evaluation.

Supports:
  1. ``record``: Interactive terminal tagging of scenarios
     (``1_single_pick``, ``2_multi_pick``, ``3_put_back``, ``4_browse``,
     ``5_impact``, ``6_expired``), live fusion evaluation, and optional recording
     of Shelf View Cam frames + timestamped HX711 weight readings.
  2. ``replay``: Replays recorded trials identically through either full
     ShopFlow fusion (``VISION_ONLY_BASELINE=false``) or the vision-only
     baseline (``VISION_ONLY_BASELINE=true`` / ``--vision-only-baseline``).
  3. ``summarize``: Prints the final summary table from a recorded CSV.

Usage:
    python benchmarks/run_trials.py record --record-media
    python benchmarks/run_trials.py replay --input benchmarks/recordings/<session>
    VISION_ONLY_BASELINE=true python benchmarks/run_trials.py replay --input benchmarks/recordings/<session>
    python benchmarks/run_trials.py summarize --input benchmarks/trials_log.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2

_BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

import config  # noqa: E402
from services.smart_shelf_fusion_engine import (  # noqa: E402
    FusionConfig,
    ProductConfig,
    ShelfROI,
    SmartShelfFusionEngine,
)
from services.vision_only_baseline import VisionOnlyBaselineEngine  # noqa: E402


SCENARIO_SPECS: Dict[str, Dict[str, Any]] = {
    "1_single_pick": {
        "index": "1",
        "expected_outcome": "PICK",
        "kind": "commit",
        "min_qty": 1,
        "description": "Single item pick",
    },
    "2_multi_pick": {
        "index": "2",
        "expected_outcome": "PICK",
        "kind": "commit",
        "min_qty": 2,
        "description": "Multi-item pick (qty >= 2)",
    },
    "3_put_back": {
        "index": "3",
        "expected_outcome": "PUT_BACK",
        "kind": "commit",
        "min_qty": 1,
        "description": "Put-back to shelf",
    },
    "4_browse": {
        "index": "4",
        "expected_outcome": "BROWSE_DISCARD",
        "kind": "discard",
        "min_qty": 0,
        "description": "Touch/browse and replace",
    },
    "5_impact": {
        "index": "5",
        "expected_outcome": "ACCIDENTAL_IMPACT_DISCARD",
        "kind": "discard",
        "min_qty": 0,
        "description": "Accidental lean or bump",
    },
    "6_expired": {
        "index": "6",
        "expected_outcome": "UNRESOLVED_DISCARD",
        "kind": "discard",
        "min_qty": 0,
        "description": "Coincidence window expired",
    },
}

_INDEX_TO_SCENARIO = {spec["index"]: name for name, spec in SCENARIO_SPECS.items()}
COMMIT_OUTCOMES = {"PICK", "PUT_BACK"}

TRIAL_LOG_FIELDS = [
    "trial_id",
    "timestamp_iso",
    "scenario",
    "mode",
    "expected_outcome",
    "system_outcome",
    "committed",
    "quantity",
    "weight_delta_g",
    "correct",
    "expected_customer_id",
    "predicted_customer_id",
    "reid_correct",
    "e2e_decision_ms",
    "trial_dir",
]


def _default_roi() -> ShelfROI:
    rx1, ry1, rx2, ry2 = config.SHELF_ROI
    return ShelfROI(x_min=float(rx1), y_min=float(ry1), x_max=float(rx2), y_max=float(ry2))


def _default_product() -> ProductConfig:
    return ProductConfig(
        product_id="PRODUCT_001",
        name=config.PRODUCT_001_NAME,
        unit_weight_g=config.PRODUCT_001_UNIT_WEIGHT_G,
        weight_tolerance_g=config.PRODUCT_001_WEIGHT_TOLERANCE_G,
        price=config.PRODUCT_001_PRICE,
    )


def evaluate_trial_correctness(
    scenario: str,
    system_outcome: str,
    quantity: int,
) -> Tuple[bool, bool]:
    """Return (is_correct, committed) for a trial scenario and engine outcome."""
    spec = SCENARIO_SPECS[scenario]
    committed = system_outcome in COMMIT_OUTCOMES
    if spec["kind"] == "commit":
        ok = (
            committed
            and system_outcome == spec["expected_outcome"]
            and int(quantity) >= int(spec["min_qty"])
        )
        return ok, committed
    # Discard scenarios: correct iff the system rejected/discarded without committing
    return (not committed), committed


def compute_summary_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-scenario correct/total and aggregate Paper metrics."""
    by_scen: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        scen = str(r.get("scenario", "")).strip()
        if scen in SCENARIO_SPECS:
            by_scen[scen].append(r)

    per_scenario: Dict[str, Tuple[int, int]] = {}
    commit_correct = commit_total = 0
    discard_correct = discard_total = 0
    reid_correct = reid_total = 0

    for scen, spec in SCENARIO_SPECS.items():
        s_rows = by_scen.get(scen, [])
        n = len(s_rows)
        k = sum(1 for r in s_rows if str(r.get("correct")).lower() in ("true", "1", "yes"))
        per_scenario[scen] = (k, n)
        if spec["kind"] == "commit":
            commit_correct += k
            commit_total += n
        else:
            discard_correct += k
            discard_total += n

    for r in rows:
        exp_cid = str(r.get("expected_customer_id") or "").strip()
        if exp_cid:
            reid_total += 1
            pred_cid = str(r.get("predicted_customer_id") or "").strip()
            if pred_cid == exp_cid:
                reid_correct += 1

    pick_putback_acc = (100.0 * commit_correct / commit_total) if commit_total > 0 else None
    fp_rejection = (100.0 * discard_correct / discard_total) if discard_total > 0 else None
    reid_rank1 = (100.0 * reid_correct / reid_total) if reid_total > 0 else None

    return {
        "per_scenario": per_scenario,
        "commit_correct": commit_correct,
        "commit_total": commit_total,
        "pick_putback_accuracy_pct": pick_putback_acc,
        "discard_correct": discard_correct,
        "discard_total": discard_total,
        "false_positive_rejection_pct": fp_rejection,
        "reid_correct": reid_correct,
        "reid_total": reid_total,
        "reid_rank1_accuracy_pct": reid_rank1,
    }


def format_summary_table(rows: List[Dict[str, Any]], title: str = "ShopFlow Trial Summary") -> str:
    """Format per-scenario correct/total and aggregate accuracy metrics."""
    m = compute_summary_metrics(rows)
    header = f"{'Scenario':20s} | {'Expected':26s} | {'Correct/Total':>13s} | {'Accuracy':>9s}"
    sep = "-" * len(header)
    lines = ["", title, sep, header, sep]
    for scen, spec in SCENARIO_SPECS.items():
        k, n = m["per_scenario"][scen]
        acc_str = f"{(100.0 * k / n):6.2f}%" if n > 0 else "     N/A"
        lines.append(
            f"{scen:20s} | {spec['expected_outcome']:26s} | {f'{k}/{n}':>13s} | {acc_str:>9s}"
        )
    lines.append(sep)
    pp = m["pick_putback_accuracy_pct"]
    fp = m["false_positive_rejection_pct"]
    reid = m["reid_rank1_accuracy_pct"]
    lines.append(
        f"Pick/Put-back accuracy    : "
        + (f"{pp:.2f}% ({m['commit_correct']}/{m['commit_total']})" if pp is not None else "N/A (0/0)")
    )
    lines.append(
        f"False-positive rejection  : "
        + (f"{fp:.2f}% ({m['discard_correct']}/{m['discard_total']})" if fp is not None else "N/A (0/0)")
    )
    lines.append(
        f"Re-ID Rank-1 accuracy     : "
        + (f"{reid:.2f}% ({m['reid_correct']}/{m['reid_total']})" if reid is not None else "N/A (0/0)")
    )
    lines.append(sep)
    return "\n".join(lines)


def _write_trials_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRIAL_LOG_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in TRIAL_LOG_FIELDS})


def _load_trials_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _select_best_event(events: List[Dict[str, Any]], expected_kind: str) -> Optional[Dict[str, Any]]:
    """Choose the representative event from a trial's emitted fusion events."""
    if not events:
        return None
    committed = [e for e in events if e.get("transaction_type") in COMMIT_OUTCOMES]
    if committed:
        return committed[0]
    return events[-1]


def _build_engine(vision_only: bool, initial_weight_g: float = 0.0):
    roi = _default_roi()
    prod = _default_product()
    if vision_only:
        return VisionOnlyBaselineEngine(
            shelf_id=config.SHELF_SENSOR_ID,
            shelf_roi=roi,
            product_config=prod,
        )
    return SmartShelfFusionEngine(
        shelf_id=config.SHELF_SENSOR_ID,
        shelf_roi=roi,
        product_config=prod,
        config=FusionConfig(),
        initial_baseline_weight_g=initial_weight_g,
    )


def _run_yolo_pose_on_frame(
    frame,
    det_model,
    pose_mgr,
    shopper_id: str,
    device_extra: Dict[str, Any],
) -> Tuple[Dict[str, Tuple[float, float, float]], List[Dict[str, Any]], float]:
    """Run YOLO26n detection + YOLO11n-Pose on a single Shelf View Cam frame."""
    t0 = time.perf_counter()
    res = det_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0, 39, 41, 46, 47, 48],
        imgsz=256,
        conf=0.25,
        verbose=False,
        **device_extra,
    )
    detected_objects: List[Dict[str, Any]] = []
    person_bbox: Optional[Tuple[int, int, int, int]] = None
    best_area = -1

    r0 = res[0] if res else None
    if r0 is not None and r0.boxes is not None:
        for box in r0.boxes:
            cls_id = int(box.cls.item()) if hasattr(box, "cls") and box.cls is not None else 0
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            if cls_id != 0:
                label = det_model.names.get(cls_id, f"obj_{cls_id}")
                conf = float(box.conf.item()) if hasattr(box, "conf") and box.conf is not None else 0.0
                detected_objects.append({"bbox": (x1, y1, x2, y2), "label": label, "conf": conf})
            else:
                area = max(0, x2 - x1) * max(0, y2 - y1)
                if area > best_area:
                    best_area = area
                    person_bbox = (x1, y1, x2, y2)

    wrists: Dict[str, Tuple[float, float, float]] = {}
    if person_bbox is not None and pose_mgr is not None:
        state, _ = pose_mgr.run_pose_inference(
            frame,
            person_bbox,
            cam2_track_id=1001,
            customer_id=shopper_id,
            detected_objects=detected_objects,
        )
        if state is not None:
            if state.left_wrist is not None:
                wrists["wrist_left"] = (state.left_wrist[0], state.left_wrist[1], 0.9)
            if state.right_wrist is not None:
                wrists["wrist_right"] = (state.right_wrist[0], state.right_wrist[1], 0.9)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return wrists, detected_objects, elapsed_ms


def replay_trial_dir(
    trial_dir: str,
    *,
    vision_only: bool = False,
    use_cached_pose: bool = False,
    det_model=None,
    pose_mgr=None,
) -> Dict[str, Any]:
    """Replay a single recorded trial directory through Fusion or VisionOnlyBaseline."""
    meta_path = os.path.join(trial_dir, "trial_meta.json")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    scenario = meta["scenario"]
    trial_id = meta.get("trial_id") or os.path.basename(trial_dir)
    shopper_id = meta.get("expected_customer_id") or meta.get("shopper_id") or "CUST_TRIAL"

    weight_rows: List[Dict[str, str]] = []
    weight_csv = os.path.join(trial_dir, "weight_stream.csv")
    if os.path.exists(weight_csv):
        with open(weight_csv, "r", newline="", encoding="utf-8") as fh:
            weight_rows = list(csv.DictReader(fh))

    initial_w = float(weight_rows[0]["raw_weight_g"]) if weight_rows else 0.0
    engine = _build_engine(vision_only=vision_only, initial_weight_g=initial_w)

    timeline: List[Tuple[float, str, Dict[str, Any]]] = []
    if not vision_only:
        for row in weight_rows:
            ts = float(row.get("monotonic_s") or row.get("timestamp_s") or 0.0)
            timeline.append((ts, "weight", row))

    pose_csv = os.path.join(trial_dir, "pose_keypoints.csv")
    frames_csv = os.path.join(trial_dir, "frames_index.csv")
    if not use_cached_pose and os.path.exists(frames_csv) and det_model is not None:
        with open(frames_csv, "r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ts = float(row.get("monotonic_s") or row.get("timestamp_s") or 0.0)
                timeline.append((ts, "frame", row))
    elif os.path.exists(pose_csv):
        with open(pose_csv, "r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ts = float(row.get("monotonic_s") or row.get("timestamp_s") or 0.0)
                timeline.append((ts, "pose", row))

    timeline.sort(key=lambda item: item[0])

    device_extra = {"device": "cpu"} if getattr(config, "FORCE_CPU_ONLY", False) else {}
    emitted_events: List[Dict[str, Any]] = []
    last_vision_ms = 0.0

    for ts, kind, row in timeline:
        if kind == "weight":
            engine.process_weight_sample(float(row["raw_weight_g"]), timestamp=ts)
        elif kind == "frame":
            rel_path = row.get("rel_path", "")
            img_path = os.path.join(trial_dir, rel_path)
            frame = cv2.imread(img_path)
            if frame is not None:
                wrists, detected_objects, last_vision_ms = _run_yolo_pose_on_frame(
                    frame, det_model, pose_mgr, shopper_id=shopper_id, device_extra=device_extra
                )
                if isinstance(engine, VisionOnlyBaselineEngine):
                    engine.process_pose_keypoints(
                        wrists, shopper_id=shopper_id, timestamp=ts, detected_objects=detected_objects
                    )
                else:
                    engine.process_pose_keypoints(wrists, shopper_id=shopper_id, timestamp=ts)
        elif kind == "pose":
            wrists = {}
            if row.get("left_x") and row.get("left_y"):
                wrists["wrist_left"] = (
                    float(row["left_x"]),
                    float(row["left_y"]),
                    float(row.get("confidence") or 0.9),
                )
            if row.get("right_x") and row.get("right_y"):
                wrists["wrist_right"] = (
                    float(row["right_x"]),
                    float(row["right_y"]),
                    float(row.get("confidence") or 0.9),
                )
            detected_objects = None
            raw_objs = row.get("detected_objects_json")
            if raw_objs:
                try:
                    detected_objects = json.loads(raw_objs)
                except Exception:
                    detected_objects = None
            row_shopper = (row.get("shopper_id") or "").strip() or shopper_id
            if isinstance(engine, VisionOnlyBaselineEngine):
                engine.process_pose_keypoints(
                    wrists, shopper_id=row_shopper, timestamp=ts, detected_objects=detected_objects
                )
            else:
                engine.process_pose_keypoints(wrists, shopper_id=row_shopper, timestamp=ts)

        t_eval0 = time.perf_counter()
        evt = engine.evaluate_fusion(timestamp=ts)
        eval_ms = (time.perf_counter() - t_eval0) * 1000.0
        if evt is not None:
            evt["_eval_ms"] = eval_ms
            evt["_vision_ms"] = last_vision_ms
            emitted_events.append(evt)

    # Final flush check after timeline ends (handles RETRACTING timeout for 6_expired)
    if timeline:
        end_ts = timeline[-1][0] + 2.0
        t_eval0 = time.perf_counter()
        evt = engine.evaluate_fusion(timestamp=end_ts)
        eval_ms = (time.perf_counter() - t_eval0) * 1000.0
        if evt is not None:
            evt["_eval_ms"] = eval_ms
            evt["_vision_ms"] = last_vision_ms
            emitted_events.append(evt)

    spec = SCENARIO_SPECS[scenario]
    chosen = _select_best_event(emitted_events, spec["kind"])
    if chosen is not None:
        outcome = str(chosen.get("transaction_type", "NO_EVENT"))
        qty = int(chosen.get("quantity", 0) or 0)
        delta_g = float(chosen.get("weight_delta_g", 0.0) or 0.0)
        e2e_ms = float(chosen.get("_vision_ms", 0.0)) + float(chosen.get("_eval_ms", 0.0))
    else:
        outcome = "DISCARDED"
        qty = 0
        delta_g = 0.0
        e2e_ms = 0.0

    is_correct, committed = evaluate_trial_correctness(scenario, outcome, qty)
    exp_cid = str(meta.get("expected_customer_id") or "").strip()
    pred_cid = str(meta.get("predicted_customer_id") or "").strip()

    return {
        "trial_id": trial_id,
        "timestamp_iso": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "mode": "VISION_ONLY_BASELINE" if vision_only else "SHOPFLOW_FUSION",
        "expected_outcome": spec["expected_outcome"],
        "system_outcome": outcome,
        "committed": str(committed),
        "quantity": qty,
        "weight_delta_g": round(delta_g, 2),
        "correct": str(is_correct),
        "expected_customer_id": exp_cid,
        "predicted_customer_id": pred_cid,
        "reid_correct": str(bool(exp_cid and pred_cid == exp_cid)) if exp_cid else "",
        "e2e_decision_ms": round(e2e_ms, 3),
        "trial_dir": trial_dir,
    }


def replay_session(
    input_dir: str,
    *,
    vision_only: bool = False,
    use_cached_pose: bool = False,
    output_csv: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Replay all recorded trials in ``input_dir`` and print the summary table."""
    trial_dirs: List[str] = []
    if os.path.exists(os.path.join(input_dir, "trial_meta.json")):
        trial_dirs = [input_dir]
    else:
        for entry in sorted(os.listdir(input_dir)):
            cand = os.path.join(input_dir, entry)
            if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "trial_meta.json")):
                trial_dirs.append(cand)

    if not trial_dirs:
        print(f"No recorded trials (trial_meta.json) found under: {input_dir}")
        return []

    det_model = None
    pose_mgr = None
    if not use_cached_pose:
        has_frames = any(
            os.path.exists(os.path.join(td, "frames_index.csv")) for td in trial_dirs
        )
        if has_frames:
            from ultralytics import YOLO
            from services.pose_interaction_service import PoseInteractionManager

            det_weights = (
                "yolo26n_openvino_model"
                if os.path.exists("yolo26n_openvino_model")
                else "yolo26n.pt"
            )
            det_model = YOLO(det_weights, task="detect")
            pose_mgr = PoseInteractionManager()

    rows: List[Dict[str, Any]] = []
    for td in trial_dirs:
        res = replay_trial_dir(
            td,
            vision_only=vision_only,
            use_cached_pose=use_cached_pose,
            det_model=det_model,
            pose_mgr=pose_mgr,
        )
        rows.append(res)
        status = "COMMITTED" if res["committed"] == "True" else "DISCARDED"
        mark = "OK" if res["correct"] == "True" else "FAIL"
        print(
            f"[{mark}] {res['trial_id']} | {res['scenario']} -> {status}: "
            f"{res['system_outcome']} (qty={res['quantity']}, delta={res['weight_delta_g']}g)"
        )

    out_path = output_csv or os.path.join(
        _BACKEND_ROOT,
        "benchmarks",
        "trials_replay_vision_only.csv" if vision_only else "trials_replay_fusion.csv",
    )
    _write_trials_csv(out_path, rows)
    mode_label = "VISION_ONLY_BASELINE=true" if vision_only else "SHOPFLOW_FUSION (Full)"
    print(format_summary_table(rows, title=f"Replay Summary [{mode_label}]"))
    print(f"Saved replay CSV to: {os.path.abspath(out_path)}")
    return rows


def _prompt_scenario() -> Optional[str]:
    print("\nSelect trial scenario (or 'q' to finish):")
    for scen, spec in SCENARIO_SPECS.items():
        print(f"  [{spec['index']}] {scen:15s} - {spec['description']} (expected: {spec['expected_outcome']})")
    while True:
        choice = input("Scenario [1-6 or q]: ").strip()
        if choice.lower() in ("q", "quit", "exit"):
            return None
        if choice in _INDEX_TO_SCENARIO:
            return _INDEX_TO_SCENARIO[choice]
        if choice in SCENARIO_SPECS:
            return choice
        print("Invalid selection. Enter 1-6, full tag name, or 'q'.")


def run_record_session(args: argparse.Namespace) -> None:
    """Interactive terminal loop for tagging, running, and optionally recording trials."""
    vision_only = bool(args.vision_only_baseline or config.VISION_ONLY_BASELINE)
    session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.abspath(
        args.output_dir or os.path.join(_BACKEND_ROOT, "benchmarks", "recordings", f"session_{session_stamp}")
    )
    os.makedirs(session_dir, exist_ok=True)
    trials_csv_path = args.trials_csv or os.path.join(_BACKEND_ROOT, "benchmarks", "trials_log.csv")

    # Initialize optional camera, sensor, and models
    cam_src = args.shelf_cam or config.reload().get("shelf_camera", "")
    cap = None
    det_model = None
    pose_mgr = None
    if cam_src:
        from vision_pipeline import _open_cap
        from ultralytics import YOLO
        from services.pose_interaction_service import PoseInteractionManager

        cap = _open_cap(cam_src)
        if cap is not None and cap.isOpened():
            det_weights = (
                "yolo26n_openvino_model"
                if os.path.exists("yolo26n_openvino_model")
                else "yolo26n.pt"
            )
            det_model = YOLO(det_weights, task="detect")
            pose_mgr = PoseInteractionManager()
            print(f"[TRIALS] Shelf View Cam opened: {cam_src}")
        else:
            print(f"[TRIALS] Warning: Could not open Shelf View Cam '{cam_src}'.")
            cap = None
    else:
        print("[TRIALS] No Shelf View Cam configured; pass --shelf-cam or configure in /admin to capture frames.")

    provider = None
    if not vision_only:
        if args.simulate_sensor:
            from services.weight_sensor_service import MockWeightSensorProvider

            provider = MockWeightSensorProvider()
            provider.set_weight(config.SHELF_SENSOR_ID, 1000.0)
            print("[TRIALS] Using simulated weight provider.")
        else:
            from services.hardware_hx711_service import SerialHX711Provider

            provider = SerialHX711Provider(
                port=args.serial_port or config.ESP32_SERIAL_PORT,
                baudrate=config.HARDWARE_SERIAL_BAUDRATE,
                default_sensor_id=config.SHELF_SENSOR_ID,
            )
            print(f"[TRIALS] Connected HX711 serial provider on {args.serial_port or config.ESP32_SERIAL_PORT}.")
    else:
        print("[TRIALS] VISION_ONLY_BASELINE=true — HX711 weight stream disabled.")

    rows: List[Dict[str, Any]] = []
    trial_num = 0
    device_extra = {"device": "cpu"} if getattr(config, "FORCE_CPU_ONLY", False) else {}

    try:
        while True:
            scenario = _prompt_scenario()
            if scenario is None:
                break
            trial_num += 1
            trial_id = f"T{trial_num:03d}_{scenario}"
            exp_cid = input("Expected Customer ID for Re-ID (Enter to skip): ").strip()
            shopper_id = exp_cid or f"TRIAL_SHOPPER_{trial_num:03d}"

            trial_dir = os.path.join(session_dir, trial_id)
            frames_dir = os.path.join(trial_dir, "frames")
            if args.record_media:
                os.makedirs(frames_dir, exist_ok=True)

            initial_w = 0.0
            if provider is not None:
                w0 = provider.get_weight(config.SHELF_SENSOR_ID)
                initial_w = float(w0) if w0 is not None else 0.0
            engine = _build_engine(vision_only=vision_only, initial_weight_g=initial_w)

            stop_evt = threading.Event()
            captured_events: List[Dict[str, Any]] = []
            weight_samples: List[Tuple[float, float]] = []
            pose_samples: List[Dict[str, Any]] = []
            frame_records: List[Tuple[int, float, str]] = []
            last_vision_ms = 0.0

            def _trial_worker() -> None:
                nonlocal last_vision_ms
                frame_idx = 0
                while not stop_evt.is_set():
                    ts = time.monotonic()
                    if provider is not None and not vision_only:
                        wg = provider.get_weight(config.SHELF_SENSOR_ID)
                        if wg is not None:
                            w_val = float(wg)
                            engine.process_weight_sample(w_val, timestamp=ts)
                            weight_samples.append((ts, w_val))

                    if cap is not None and det_model is not None:
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            frame_idx += 1
                            wrists, detected_objects, last_vision_ms = _run_yolo_pose_on_frame(
                                frame, det_model, pose_mgr, shopper_id=shopper_id, device_extra=device_extra
                            )
                            if isinstance(engine, VisionOnlyBaselineEngine):
                                engine.process_pose_keypoints(
                                    wrists, shopper_id=shopper_id, timestamp=ts, detected_objects=detected_objects
                                )
                            else:
                                engine.process_pose_keypoints(wrists, shopper_id=shopper_id, timestamp=ts)

                            if args.record_media:
                                fname = f"shelf_{frame_idx:06d}.jpg"
                                cv2.imwrite(os.path.join(frames_dir, fname), frame)
                                frame_records.append((frame_idx, ts, os.path.join("frames", fname)))
                                lw = wrists.get("wrist_left")
                                rw = wrists.get("wrist_right")
                                pose_samples.append({
                                    "monotonic_s": f"{ts:.6f}",
                                    "shopper_id": shopper_id,
                                    "left_x": lw[0] if lw else "",
                                    "left_y": lw[1] if lw else "",
                                    "right_x": rw[0] if rw else "",
                                    "right_y": rw[1] if rw else "",
                                    "confidence": 0.9,
                                    "detected_objects_json": json.dumps(detected_objects),
                                })

                    t_eval0 = time.perf_counter()
                    evt = engine.evaluate_fusion(timestamp=ts)
                    eval_ms = (time.perf_counter() - t_eval0) * 1000.0
                    if evt is not None:
                        evt["_eval_ms"] = eval_ms
                        evt["_vision_ms"] = last_vision_ms
                        captured_events.append(evt)
                        print(
                            f"\n  [EVENT] {evt.get('transaction_type')} "
                            f"(qty={evt.get('quantity')}, delta={evt.get('weight_delta_g')}g)"
                        )
                    time.sleep(0.025)

            input(f"Press ENTER to START recording {trial_id} ...")
            worker = threading.Thread(target=_trial_worker, daemon=True)
            worker.start()
            input("Perform trial now, then press ENTER to STOP trial ...")
            stop_evt.set()
            worker.join(timeout=2.0)

            spec = SCENARIO_SPECS[scenario]
            chosen = _select_best_event(captured_events, spec["kind"])
            if chosen is not None:
                outcome = str(chosen.get("transaction_type", "DISCARDED"))
                qty = int(chosen.get("quantity", 0) or 0)
                delta_g = float(chosen.get("weight_delta_g", 0.0) or 0.0)
                e2e_ms = float(chosen.get("_vision_ms", 0.0)) + float(chosen.get("_eval_ms", 0.0))
            else:
                outcome = "DISCARDED"
                qty = 0
                delta_g = 0.0
                e2e_ms = 0.0

            pred_cid = ""
            if exp_cid:
                pred_cid = input(f"Observed Re-ID Customer ID (Enter if '{exp_cid}'): ").strip() or (
                    shopper_id if captured_events else ""
                )

            if args.record_media:
                os.makedirs(trial_dir, exist_ok=True)
                with open(os.path.join(trial_dir, "weight_stream.csv"), "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["monotonic_s", "raw_weight_g"])
                    for ts_val, wg_val in weight_samples:
                        w.writerow([f"{ts_val:.6f}", f"{wg_val:.4f}"])
                with open(os.path.join(trial_dir, "frames_index.csv"), "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["frame_idx", "monotonic_s", "rel_path"])
                    for fidx, ts_val, relp in frame_records:
                        w.writerow([fidx, f"{ts_val:.6f}", relp])
                with open(os.path.join(trial_dir, "pose_keypoints.csv"), "w", newline="", encoding="utf-8") as fh:
                    fieldnames = [
                        "monotonic_s", "shopper_id", "left_x", "left_y",
                        "right_x", "right_y", "confidence", "detected_objects_json",
                    ]
                    dw = csv.DictWriter(fh, fieldnames=fieldnames)
                    dw.writeheader()
                    dw.writerows(pose_samples)
                with open(os.path.join(trial_dir, "trial_meta.json"), "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "trial_id": trial_id,
                            "scenario": scenario,
                            "expected_outcome": spec["expected_outcome"],
                            "expected_customer_id": exp_cid,
                            "predicted_customer_id": pred_cid,
                            "shopper_id": shopper_id,
                            "system_outcome": outcome,
                        },
                        fh,
                        indent=2,
                    )

            is_correct, committed = evaluate_trial_correctness(scenario, outcome, qty)
            row = {
                "trial_id": trial_id,
                "timestamp_iso": datetime.now(timezone.utc).isoformat(),
                "scenario": scenario,
                "mode": "VISION_ONLY_BASELINE" if vision_only else "SHOPFLOW_FUSION",
                "expected_outcome": spec["expected_outcome"],
                "system_outcome": outcome,
                "committed": str(committed),
                "quantity": qty,
                "weight_delta_g": round(delta_g, 2),
                "correct": str(is_correct),
                "expected_customer_id": exp_cid,
                "predicted_customer_id": pred_cid,
                "reid_correct": str(bool(exp_cid and pred_cid == exp_cid)) if exp_cid else "",
                "e2e_decision_ms": round(e2e_ms, 3),
                "trial_dir": trial_dir if args.record_media else "",
            }
            rows.append(row)
            status_word = "COMMITTED" if committed else "DISCARDED"
            print(
                f"Logged {trial_id}: {status_word} ({outcome}, qty={qty}, delta={delta_g:+.1f}g) "
                f"-> {'CORRECT' if is_correct else 'INCORRECT'}"
            )
    finally:
        if cap is not None:
            cap.release()
        if provider is not None and hasattr(provider, "close"):
            provider.close()

    if rows:
        _write_trials_csv(trials_csv_path, rows)
        print(format_summary_table(rows, title="Recorded Trials Summary"))
        print(f"Saved trial log to: {os.path.abspath(trials_csv_path)}")
        if args.record_media:
            print(f"Saved replayable media session to: {session_dir}")
    else:
        print("No trials recorded.")


def main() -> None:
    parser = argparse.ArgumentParser(description="ShopFlow trial recording and replay tool.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("record", help="Tag and run live trials (optionally recording frames + weight)")
    p_rec.add_argument("--record-media", action="store_true", help="Save Shelf View Cam frames + weight CSV for replay")
    p_rec.add_argument("--shelf-cam", default="", help="Shelf View Cam index/URL/video path")
    p_rec.add_argument("--serial-port", default="", help="ESP32 serial port (default COM7)")
    p_rec.add_argument("--simulate-sensor", action="store_true", help="Use mock weight provider instead of serial")
    p_rec.add_argument("--output-dir", default="", help="Directory to store recorded trial media")
    p_rec.add_argument("--trials-csv", default="", help="Output summary CSV path")
    p_rec.add_argument("--vision-only-baseline", action="store_true", help="Run in VISION_ONLY_BASELINE mode")

    p_rep = sub.add_parser("replay", help="Replay recorded trials through ShopFlow or Vision-Only baseline")
    p_rep.add_argument("--input", required=True, help="Recorded session directory or single trial directory")
    p_rep.add_argument("--vision-only-baseline", action="store_true", help="Replay using VISION_ONLY_BASELINE=true")
    p_rep.add_argument("--use-cached-pose", action="store_true", help="Use recorded pose_keypoints.csv instead of re-running YOLO")
    p_rep.add_argument("--output-csv", default="", help="Output replay CSV path")

    p_sum = sub.add_parser("summarize", help="Print summary table from an existing trials CSV")
    p_sum.add_argument("--input", required=True, help="Path to trials CSV")

    args = parser.parse_args()

    if args.command == "record":
        run_record_session(args)
    elif args.command == "replay":
        vision_only = bool(args.vision_only_baseline or config.VISION_ONLY_BASELINE)
        replay_session(
            args.input,
            vision_only=vision_only,
            use_cached_pose=args.use_cached_pose,
            output_csv=args.output_csv or None,
        )
    elif args.command == "summarize":
        rows = _load_trials_csv(args.input)
        print(format_summary_table(rows, title=f"Trial Summary ({os.path.abspath(args.input)})"))


if __name__ == "__main__":
    main()
