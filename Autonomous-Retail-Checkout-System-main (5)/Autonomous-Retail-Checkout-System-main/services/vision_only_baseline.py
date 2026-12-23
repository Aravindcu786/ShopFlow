"""Vision-only baseline engine and synchronized video+weight trial recorder (Tasks B3/B4)."""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2

from services.smart_shelf_fusion_engine import (
    ProductConfig,
    ShelfROI,
    TransactionEvent,
    TransactionType,
)


class VisionOnlyBaselineEngine:
    """Baseline checkout engine that ignores weight data and commits from pose + YOLO objects.

    - Uses the identical ShelfROI (ZONE A), ProductConfig, and min_keypoint_conf.
    - Tracks per-shopper wrist ROI entry/exit and YOLO object presence/absence in ZONE A.
    - When YOLO detected_objects are provided:
        * Snapshot ZONE A object count at wrist entry.
        * On wrist exit after dwell >= min_dwell_s:
            - exit_count < entry_count -> PICK
            - exit_count > entry_count -> PUT_BACK
            - exit_count == entry_count -> BROWSE_DISCARD
    - When no object stream is supplied (legacy pose-only replay):
        * Falls back to committing PICK (quantity=1) on wrist ROI exit.
    """

    def __init__(
        self,
        shelf_id: str,
        shelf_roi: ShelfROI,
        product_config: ProductConfig,
        min_keypoint_conf: float = 0.45,
        min_dwell_s: float = 0.0,
    ):
        self.shelf_id = shelf_id
        self.shelf_roi = shelf_roi
        self.product = product_config
        self.min_keypoint_conf = min_keypoint_conf
        self.min_dwell_s = min_dwell_s

        self.active_shopper_id: Optional[str] = None
        self.baseline_weight_g: float = 0.0
        self.last_settled_entry_perf: Optional[float] = None

        self._in_roi: Dict[str, bool] = {}
        self._enter_ts: Dict[str, float] = {}
        self._entry_obj_count: Dict[str, int] = {}
        self._pending_events: List[TransactionEvent] = []
        self._event_counter: int = 0

        self._has_object_stream: bool = False
        self._current_roi_obj_count: int = 0
        self._recent_roi_counts: List[int] = []

    def _count_objects_in_roi(self, detected_objects: List[Dict[str, Any]]) -> int:
        count = 0
        margin = 15.0
        for obj in detected_objects:
            label = str(obj.get("label", "")).lower()
            if label == "person":
                continue
            bbox = obj.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            ocx = (float(bbox[0]) + float(bbox[2])) / 2.0
            ocy = (float(bbox[1]) + float(bbox[3])) / 2.0
            if (
                (self.shelf_roi.x_min - margin) <= ocx <= (self.shelf_roi.x_max + margin)
                and (self.shelf_roi.y_min - margin) <= ocy <= (self.shelf_roi.y_max + margin)
            ):
                count += 1
        return count

    def process_yolo_objects(
        self,
        detected_objects: Optional[List[Dict[str, Any]]],
        timestamp: Optional[float] = None,
    ) -> None:
        """Update ZONE A YOLO object presence count."""
        del timestamp
        if detected_objects is None:
            return
        self._has_object_stream = True
        cnt = self._count_objects_in_roi(detected_objects)
        self._current_roi_obj_count = cnt
        self._recent_roi_counts.append(cnt)
        if len(self._recent_roi_counts) > 5:
            self._recent_roi_counts.pop(0)

    def process_pose_keypoints(
        self,
        wrists_dict: Dict[str, Any],
        shopper_id: str,
        timestamp: Optional[float] = None,
        detected_objects: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        ts = timestamp if timestamp is not None else time.monotonic()
        if detected_objects is not None:
            self.process_yolo_objects(detected_objects, timestamp=ts)

        any_in_roi = False
        for _, raw_val in wrists_dict.items():
            if raw_val is None:
                continue
            if isinstance(raw_val, (list, tuple)) and len(raw_val) >= 3:
                x, y, conf = float(raw_val[0]), float(raw_val[1]), float(raw_val[2])
            elif hasattr(raw_val, "x") and hasattr(raw_val, "y"):
                x = float(raw_val.x)
                y = float(raw_val.y)
                conf = float(getattr(raw_val, "confidence", 1.0))
            else:
                continue
            if conf >= self.min_keypoint_conf and self.shelf_roi.contains_point(x, y):
                any_in_roi = True
                break

        was_in_roi = self._in_roi.get(shopper_id, False)
        self._in_roi[shopper_id] = any_in_roi
        if any_in_roi:
            self.active_shopper_id = shopper_id
        elif self.active_shopper_id == shopper_id:
            self.active_shopper_id = None

        if any_in_roi and not was_in_roi:
            self._enter_ts[shopper_id] = ts
            if self._has_object_stream:
                if self._recent_roi_counts:
                    sorted_counts = sorted(self._recent_roi_counts)
                    self._entry_obj_count[shopper_id] = sorted_counts[len(sorted_counts) // 2]
                else:
                    self._entry_obj_count[shopper_id] = self._current_roi_obj_count
        elif was_in_roi and not any_in_roi:
            enter_t = self._enter_ts.pop(shopper_id, ts)
            entry_count = self._entry_obj_count.pop(shopper_id, self._current_roi_obj_count)
            dwell = max(0.0, ts - enter_t)
            if dwell >= self.min_dwell_s:
                self._event_counter += 1
                self.last_settled_entry_perf = time.perf_counter()

                if self._has_object_stream:
                    exit_count = self._current_roi_obj_count
                    self._recent_roi_counts = [exit_count]
                    delta_objs = exit_count - entry_count
                    if delta_objs < 0:
                        txn_type = TransactionType.PICK
                        qty = abs(delta_objs)
                        conf = 0.70
                    elif delta_objs > 0:
                        txn_type = TransactionType.PUT_BACK
                        qty = delta_objs
                        conf = 0.70
                    else:
                        txn_type = TransactionType.BROWSE_DISCARD
                        qty = 0
                        conf = 0.60
                    details = {
                        "mode": "VISION_ONLY_BASELINE",
                        "dwell_s": round(dwell, 4),
                        "entry_obj_count": entry_count,
                        "exit_obj_count": exit_count,
                        "price": self.product.price,
                    }
                else:
                    txn_type = TransactionType.PICK
                    qty = 1
                    conf = 0.50
                    details = {
                        "mode": "VISION_ONLY_BASELINE",
                        "dwell_s": round(dwell, 4),
                        "price": self.product.price,
                    }

                evt = TransactionEvent(
                    event_id=f"VISONLY-{self.shelf_id}-{int(ts * 1000)}-{self._event_counter:04d}",
                    transaction_type=txn_type,
                    shopper_id=shopper_id,
                    product_id=self.product.product_id if qty > 0 else None,
                    product_name=self.product.name if qty > 0 else None,
                    quantity=qty,
                    weight_delta_g=0.0,
                    confidence=conf,
                    timestamp=ts,
                    details=details,
                )
                self._pending_events.append(evt)

    def process_weight_sample(self, raw_weight: float, timestamp: Optional[float] = None) -> None:
        """Intentionally ignored in vision-only baseline mode."""
        return None

    def evaluate_fusion(self, timestamp: Optional[float] = None) -> Optional[Dict[str, Any]]:
        del timestamp
        if self._pending_events:
            return self._pending_events.pop(0).to_dict()
        return None

    def tare(self, current_weight_g: Optional[float] = None) -> None:
        del current_weight_g
        self._in_roi.clear()
        self._enter_ts.clear()
        self._entry_obj_count.clear()
        self._pending_events.clear()

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "shelf_id": self.shelf_id,
            "mode": "VISION_ONLY_BASELINE",
            "fsm_state": "INSIDE_ROI" if self.active_shopper_id else "IDLE",
            "active_shopper_id": self.active_shopper_id,
            "zone_a_objects": self._current_roi_obj_count,
            "baseline_weight_g": 0.0,
        }


class TrialRecorder:
    """Records synchronized camera frames, pose wrist keypoints, and HX711 weight samples."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self._frames_dir = os.path.join(self.output_dir, "frames")
        os.makedirs(self._frames_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._frame_idx = 0
        self._pose_file = open(os.path.join(self.output_dir, "pose_keypoints.csv"), "w", newline="", encoding="utf-8")
        self._weight_file = open(os.path.join(self.output_dir, "weight_stream.csv"), "w", newline="", encoding="utf-8")
        self._frame_file = open(os.path.join(self.output_dir, "frames_index.csv"), "w", newline="", encoding="utf-8")

        self._pose_writer = csv.writer(self._pose_file)
        self._pose_writer.writerow(["timestamp_ns", "monotonic_s", "shopper_id", "left_x", "left_y", "right_x", "right_y", "confidence"])

        self._weight_writer = csv.writer(self._weight_file)
        self._weight_writer.writerow(["timestamp_ns", "monotonic_s", "sensor_id", "raw_weight_g"])

        self._frame_writer = csv.writer(self._frame_file)
        self._frame_writer.writerow(["frame_idx", "camera", "timestamp_ns", "monotonic_s", "rel_path"])

    def record_frame(self, camera: str, frame) -> None:
        if frame is None:
            return
        ts_ns = time.perf_counter_ns()
        mono_s = time.monotonic()
        with self._lock:
            self._frame_idx += 1
            fname = f"{camera}_{self._frame_idx:06d}.jpg"
            fpath = os.path.join(self._frames_dir, fname)
            cv2.imwrite(fpath, frame)
            self._frame_writer.writerow([self._frame_idx, camera, ts_ns, f"{mono_s:.6f}", os.path.join("frames", fname)])

    def record_pose(
        self,
        shopper_id: Optional[str],
        left_wrist: Optional[Tuple[float, float]],
        right_wrist: Optional[Tuple[float, float]],
        confidence: float = 0.9,
    ) -> None:
        ts_ns = time.perf_counter_ns()
        mono_s = time.monotonic()
        lx, ly = (left_wrist[0], left_wrist[1]) if left_wrist else ("", "")
        rx, ry = (right_wrist[0], right_wrist[1]) if right_wrist else ("", "")
        with self._lock:
            self._pose_writer.writerow([ts_ns, f"{mono_s:.6f}", shopper_id or "", lx, ly, rx, ry, confidence])

    def record_weight(self, sensor_id: str, raw_weight_g: float) -> None:
        ts_ns = time.perf_counter_ns()
        mono_s = time.monotonic()
        with self._lock:
            self._weight_writer.writerow([ts_ns, f"{mono_s:.6f}", sensor_id, f"{raw_weight_g:.4f}"])

    def write_metadata(self, metadata: Dict[str, Any]) -> None:
        with open(os.path.join(self.output_dir, "session_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def close(self) -> None:
        with self._lock:
            for fh in (self._pose_file, self._weight_file, self._frame_file):
                try:
                    fh.flush()
                    fh.close()
                except Exception:
                    pass
