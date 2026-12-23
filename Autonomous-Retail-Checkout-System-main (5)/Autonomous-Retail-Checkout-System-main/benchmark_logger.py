"""Lightweight, non-intrusive per-stage latency benchmarking module for ShopFlow.

Records per-stage timings using ``time.perf_counter()`` (in milliseconds) to
``benchmarks/latency_log.csv`` without altering runtime control flow:
  - detection_tracking_ms: YOLO26n detection + ByteTrack update per frame
  - pose_ms: YOLO11n-Pose inference per frame on the Shelf View Cam
  - face_id_ms: InsightFace ArcFace embedding + PostgreSQL pgvector lookup
  - reid_ms: OSNet + silhouette + temporal/route Re-ID scoring
  - fusion_commit_ms: From entering SETTLED_FUSION through quantization,
    PostgreSQL cart update, and MQTT/WebSocket broadcast
  - e2e_decision_ms: End-to-end decision latency for each committed transaction

Can also be executed directly (``python benchmark_logger.py --iters 50``) to run
a quick stage latency check against the loaded models and append to
``benchmarks/latency_log.csv``.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import math
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_PATH = os.path.join(_BASE_DIR, "benchmarks", "latency_log.csv")

STAGE_COLUMNS = (
    "detection_tracking_ms",
    "pose_ms",
    "face_id_ms",
    "reid_ms",
    "fusion_commit_ms",
    "e2e_decision_ms",
)

CSV_FIELDNAMES = [
    "timestamp_iso",
    "stage",
    "duration_ms",
    *STAGE_COLUMNS,
    "camera",
    "shopper_id",
    "transaction_type",
    "vision_only",
    "device",
    "notes",
]

_HIGH_FREQ_STAGES = {"detection_tracking_ms", "pose_ms"}


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


class BenchmarkLogger:
    """Thread-safe buffered CSV logger for ShopFlow stage and E2E latencies."""

    def __init__(
        self,
        log_path: Optional[str] = None,
        enabled: Optional[bool] = None,
        batch_size: int = 20,
        flush_interval_s: float = 1.0,
    ) -> None:
        self._lock = threading.Lock()
        self._log_path = os.path.abspath(
            log_path or os.getenv("BENCHMARK_LOG_PATH") or DEFAULT_LOG_PATH
        )
        self._enabled = (
            _env_bool("BENCHMARK_LOG_ENABLED", True)
            if enabled is None
            else bool(enabled)
        )
        self._batch_size = max(1, int(batch_size))
        self._flush_interval_s = max(0.1, float(flush_interval_s))
        self._pending_rows: List[Dict[str, str]] = []
        self._last_flush_ts: float = time.perf_counter()

        # Latest Shelf View Cam stage latencies (ms) for live async E2E decision sum
        self._latest_shelf_det_ms: Optional[float] = None
        self._latest_shelf_pose_ms: Optional[float] = None
        self._latest_any_det_ms: Optional[float] = None

    @property
    def log_path(self) -> str:
        with self._lock:
            return self._log_path

    def set_log_path(self, path: str) -> None:
        with self._lock:
            self._flush_locked()
            self._log_path = os.path.abspath(path)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    def _current_mode_flags(self) -> tuple[str, str]:
        vision_only = "true" if _env_bool("VISION_ONLY_BASELINE", False) else "false"
        device = "cpu" if _env_bool("FORCE_CPU_ONLY", False) else "auto"
        try:
            import config as cfg

            vision_only = "true" if getattr(cfg, "VISION_ONLY_BASELINE", False) else "false"
            device = "cpu" if getattr(cfg, "FORCE_CPU_ONLY", False) else "auto"
        except Exception:
            pass
        return vision_only, device

    def log_stage(
        self,
        stage: str,
        duration_ms: float,
        *,
        camera: str = "",
        shopper_id: str = "",
        transaction_type: str = "",
        notes: str = "",
    ) -> None:
        """Record a single stage measurement in milliseconds."""
        if not self._enabled or stage not in STAGE_COLUMNS:
            return
        try:
            ms = max(0.0, float(duration_ms))
            vision_only, device = self._current_mode_flags()
            row = {col: "" for col in CSV_FIELDNAMES}
            row["timestamp_iso"] = datetime.now(timezone.utc).isoformat()
            row["stage"] = stage
            row["duration_ms"] = f"{ms:.4f}"
            row[stage] = f"{ms:.4f}"
            row["camera"] = str(camera or "")
            row["shopper_id"] = str(shopper_id or "")
            row["transaction_type"] = str(transaction_type or "")
            row["vision_only"] = vision_only
            row["device"] = device
            row["notes"] = str(notes or "")

            with self._lock:
                if stage == "detection_tracking_ms":
                    self._latest_any_det_ms = ms
                    if camera in ("cam2", "shelf", "SHELF CAM", ""):
                        self._latest_shelf_det_ms = ms
                elif stage == "pose_ms":
                    self._latest_shelf_pose_ms = ms

                self._pending_rows.append(row)
                now = time.perf_counter()
                should_flush = (
                    stage not in _HIGH_FREQ_STAGES
                    or len(self._pending_rows) >= self._batch_size
                    or (now - self._last_flush_ts) >= self._flush_interval_s
                )
                if should_flush:
                    self._flush_locked()
        except Exception:
            pass

    def log_transaction_commit(
        self,
        fusion_commit_ms: float,
        e2e_decision_ms: Optional[float] = None,
        *,
        shopper_id: str = "",
        transaction_type: str = "",
        camera: str = "cam2",
        notes: str = "",
    ) -> None:
        """Record fusion_commit_ms and e2e_decision_ms for a committed transaction."""
        if not self._enabled:
            return
        try:
            fus_ms = max(0.0, float(fusion_commit_ms))
            vision_only, device = self._current_mode_flags()

            with self._lock:
                if e2e_decision_ms is None:
                    det_ms = (
                        self._latest_shelf_det_ms
                        if self._latest_shelf_det_ms is not None
                        else (self._latest_any_det_ms or 0.0)
                    )
                    pose_ms = self._latest_shelf_pose_ms or 0.0
                    e2e_ms = det_ms + pose_ms + fus_ms
                else:
                    e2e_ms = max(0.0, float(e2e_decision_ms))

                row = {col: "" for col in CSV_FIELDNAMES}
                row["timestamp_iso"] = datetime.now(timezone.utc).isoformat()
                row["stage"] = "transaction_commit"
                row["duration_ms"] = f"{e2e_ms:.4f}"
                row["fusion_commit_ms"] = f"{fus_ms:.4f}"
                row["e2e_decision_ms"] = f"{e2e_ms:.4f}"
                row["camera"] = str(camera or "")
                row["shopper_id"] = str(shopper_id or "")
                row["transaction_type"] = str(transaction_type or "")
                row["vision_only"] = vision_only
                row["device"] = device
                row["notes"] = str(notes or "")
                self._pending_rows.append(row)
                self._flush_locked()
        except Exception:
            pass

    @contextmanager
    def measure(
        self,
        stage: str,
        *,
        camera: str = "",
        shopper_id: str = "",
        transaction_type: str = "",
        notes: str = "",
    ) -> Iterator[None]:
        """Context manager timing a code block with time.perf_counter()."""
        if not self._enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.log_stage(
                stage,
                elapsed_ms,
                camera=camera,
                shopper_id=shopper_id,
                transaction_type=transaction_type,
                notes=notes,
            )

    def flush(self) -> None:
        """Flush buffered rows to disk."""
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._pending_rows:
            return
        rows = self._pending_rows
        self._pending_rows = []
        self._last_flush_ts = time.perf_counter()
        try:
            parent = os.path.dirname(self._log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            file_exists = (
                os.path.exists(self._log_path) and os.path.getsize(self._log_path) > 0
            )
            with open(self._log_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
                if not file_exists:
                    writer.writeheader()
                writer.writerows(rows)
        except Exception:
            pass

    def reset_log(self) -> None:
        """Clear pending buffer and remove existing latency CSV file."""
        with self._lock:
            self._pending_rows.clear()
            self._latest_shelf_det_ms = None
            self._latest_shelf_pose_ms = None
            self._latest_any_det_ms = None
            if os.path.exists(self._log_path):
                try:
                    os.remove(self._log_path)
                except OSError:
                    pass


_global_logger = BenchmarkLogger()
atexit.register(_global_logger.flush)


def get_benchmark_logger() -> BenchmarkLogger:
    """Return process-wide BenchmarkLogger singleton."""
    return _global_logger


def log_stage(stage: str, duration_ms: float, **meta: Any) -> None:
    _global_logger.log_stage(stage, duration_ms, **meta)


def log_transaction_commit(
    fusion_commit_ms: float,
    e2e_decision_ms: Optional[float] = None,
    **meta: Any,
) -> None:
    _global_logger.log_transaction_commit(
        fusion_commit_ms, e2e_decision_ms=e2e_decision_ms, **meta
    )


def measure(stage: str, **meta: Any):
    return _global_logger.measure(stage, **meta)


def flush() -> None:
    _global_logger.flush()


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def summarize_csv(csv_path: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """Compute count, mean, std, and p95 (ms) for each Table I stage from CSV."""
    path = os.path.abspath(csv_path or _global_logger.log_path)
    buckets: Dict[str, List[float]] = {col: [] for col in STAGE_COLUMNS}
    if os.path.exists(path):
        with open(path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                for col in STAGE_COLUMNS:
                    raw = (row.get(col) or "").strip()
                    if raw:
                        try:
                            buckets[col].append(float(raw))
                        except ValueError:
                            pass

    summary: Dict[str, Dict[str, float]] = {}
    for col in STAGE_COLUMNS:
        vals = sorted(buckets[col])
        n = len(vals)
        if n == 0:
            summary[col] = {"count": 0, "mean_ms": 0.0, "std_ms": 0.0, "p95_ms": 0.0}
            continue
        mean_v = sum(vals) / n
        if n >= 2:
            var_v = sum((v - mean_v) ** 2 for v in vals) / (n - 1)
            std_v = math.sqrt(max(0.0, var_v))
        else:
            std_v = 0.0
        summary[col] = {
            "count": n,
            "mean_ms": mean_v,
            "std_ms": std_v,
            "p95_ms": _percentile(vals, 95.0),
        }
    return summary


def run_latency_check(
    iters: int = 30,
    warmup: int = 5,
    reset: bool = False,
    output_path: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """Run a live model/pipeline latency check using actual backend modules."""
    import numpy as np
    import config as cfg
    from ultralytics import YOLO
    from reid_engine import PersonReIDEngine
    from services.smart_shelf_fusion_engine import (
        FSMState,
        FusionConfig,
        ProductConfig,
        ShelfROI,
        SmartShelfFusionEngine,
    )

    if output_path:
        _global_logger.set_log_path(output_path)
    if reset:
        _global_logger.reset_log()
    _global_logger.set_enabled(True)

    det_weights = (
        "yolo26n_openvino_model"
        if os.path.exists("yolo26n_openvino_model")
        else "yolo26n.pt"
    )
    det_model = YOLO(det_weights, task="detect")
    pose_model = YOLO(cfg.POSE_MODEL_WEIGHTS, task="pose")
    reid_engine = PersonReIDEngine()

    device_arg = "cpu" if getattr(cfg, "FORCE_CPU_ONLY", False) else None
    track_kwargs: Dict[str, Any] = {
        "persist": True,
        "tracker": "bytetrack.yaml",
        "classes": [0],
        "imgsz": 256,
        "conf": 0.25,
        "verbose": False,
    }
    pose_kwargs: Dict[str, Any] = {
        "conf": cfg.POSE_CONF,
        "imgsz": cfg.POSE_IMGSZ,
        "verbose": False,
    }
    if device_arg is not None:
        track_kwargs["device"] = device_arg
        pose_kwargs["device"] = device_arg

    rng = np.random.default_rng(42)
    frame = rng.integers(30, 220, size=(480, 640, 3), dtype=np.uint8)
    frame[80:420, 220:380] = (90, 120, 160)
    frame[90:150, 270:330] = (180, 160, 145)
    person_crop = frame[80:420, 220:380].copy()

    gal_emb = reid_engine.extract_embedding(person_crop)
    if gal_emb is None:
        gal_emb = np.ones(576, dtype=np.float32)
        gal_emb /= np.linalg.norm(gal_emb)
    reid_engine.register_gallery_feature("CUST_BENCH", gal_emb, person_crop)

    face_app = None
    rec_model = None
    aligned_face = frame[90:202, 244:356].copy()
    try:
        from services.face_service import get_face_app

        face_app = get_face_app()
        rec_model = face_app.models.get("recognition")
    except Exception as exc:
        print(f"[BENCH] InsightFace skipped: {exc}")

    # Optional DB context for pgvector + CartService
    flask_app = None
    bench_sid = None
    db_available = False
    try:
        from flask import Flask
        from database import init_db
        from database.connection import db
        from database.models import ShoppingSession
        from services.cart_service import remove_item
        from services.customer_service import identify_customer_by_face_embedding
        from services.edge_realtime_publisher import EdgeRealtimePublisher

        flask_app = Flask("bench_check")
        flask_app.config.from_object(cfg.Config)
        flask_app.config["TESTING"] = True
        init_db(flask_app)
        with flask_app.app_context():
            db.session.execute(db.text("SELECT 1"))
            db_available = True
            bench_sid = f"SESS-BENCH-{int(time.time())}"
            sess = ShoppingSession(
                session_id=bench_sid,
                customer_id="CUST_BENCH",
                status="ACTIVE",
                payment_status="PENDING",
                exit_allowed=False,
            )
            db.session.add(sess)
            db.session.commit()
    except Exception as exc:
        print(f"[BENCH] PostgreSQL/Cart DB unavailable ({exc}); fusion commit will run without DB.")
        db_available = False

    publisher = None
    if db_available:
        from services.edge_realtime_publisher import EdgeRealtimePublisher

        publisher = EdgeRealtimePublisher(
            mqtt_broker_host=cfg.MQTT_BROKER_HOST,
            mqtt_broker_port=cfg.MQTT_BROKER_PORT,
            enable_mqtt=cfg.ENABLE_MQTT,
        )

    roi = ShelfROI(200.0, 100.0, 600.0, 450.0, approach_margin_px=60.0)
    prod = ProductConfig(
        "PRODUCT_001",
        cfg.PRODUCT_001_NAME,
        unit_weight_g=cfg.PRODUCT_001_UNIT_WEIGHT_G,
        weight_tolerance_g=cfg.PRODUCT_001_WEIGHT_TOLERANCE_G,
        price=cfg.PRODUCT_001_PRICE,
    )
    fusion_engine = SmartShelfFusionEngine(
        cfg.SHELF_SENSOR_ID, roi, prod, config=FusionConfig(), initial_baseline_weight_g=1000.0
    )

    def _run_one(record: bool) -> None:
        t0 = time.perf_counter()
        det_model.track(frame, **track_kwargs)
        det_ms = (time.perf_counter() - t0) * 1000.0
        if record:
            _global_logger.log_stage("detection_tracking_ms", det_ms, camera="cam2")

        t0 = time.perf_counter()
        pose_model(person_crop, **pose_kwargs)
        pose_ms = (time.perf_counter() - t0) * 1000.0
        if record:
            _global_logger.log_stage("pose_ms", pose_ms, camera="cam2")

        if face_app is not None and rec_model is not None and db_available:
            from services.customer_service import identify_customer_by_face_embedding

            t0 = time.perf_counter()
            _ = face_app.get(frame)
            emb_raw = rec_model.get_feat(aligned_face)
            emb = np.array(emb_raw, dtype=np.float32).flatten()
            emb /= np.linalg.norm(emb) + 1e-6
            _ = identify_customer_by_face_embedding(emb)
            face_ms = (time.perf_counter() - t0) * 1000.0
            if record:
                _global_logger.log_stage("face_id_ms", face_ms, camera="cam1")

        # Force full Re-ID scoring by clearing cached match and priming min_samples - 1
        reid_engine.track_to_cid.pop(1001, None)
        reid_engine._samples.pop(1001, None)
        for _ in range(reid_engine.min_samples - 1):
            reid_engine._samples[1001]["appearance"].append(gal_emb)
            reid_engine._samples[1001]["shape"].append(
                reid_engine._extract_shape_feature(person_crop)
            )
        t0 = time.perf_counter()
        reid_engine.associate_cam2_track(
            frame, (220, 80, 380, 420), 1001, "CAM2-T1", state_mgr=None
        )
        reid_ms = (time.perf_counter() - t0) * 1000.0
        if record:
            _global_logger.log_stage("reid_ms", reid_ms, camera="cam2")

        # Drive fusion engine to SETTLED_FUSION
        fusion_engine.tare(1000.0)
        fusion_engine._last_commit_time = -1e9
        t_base = 10.0
        for k in range(10):
            fusion_engine.process_weight_sample(1000.0, timestamp=t_base + k * 0.025)
        fusion_engine.process_pose_keypoints(
            {"wrist_right": (300.0, 250.0, 0.95)}, shopper_id="CUST_BENCH", timestamp=10.30
        )
        fusion_engine.process_weight_sample(1040.0, timestamp=10.35)
        fusion_engine.process_pose_keypoints(
            {"wrist_right": (50.0, 50.0, 0.95)}, shopper_id="CUST_BENCH", timestamp=10.40
        )
        drop_w = 1000.0 - cfg.PRODUCT_001_UNIT_WEIGHT_G
        for k in range(10):
            fusion_engine.process_weight_sample(drop_w, timestamp=10.45 + k * 0.025)
        if fusion_engine.current_state == FSMState.SETTLED_FUSION:
            t_fus0 = time.perf_counter()
            evt = fusion_engine.evaluate_fusion()
            if evt and db_available and publisher is not None and bench_sid is not None:
                publisher.publish_transaction_event(
                    cfg.SHELF_SENSOR_ID, evt, session_id=bench_sid
                )
            fus_ms = (time.perf_counter() - t_fus0) * 1000.0
            if record:
                _global_logger.log_transaction_commit(
                    fus_ms,
                    e2e_decision_ms=det_ms + pose_ms + fus_ms,
                    shopper_id="CUST_BENCH",
                    transaction_type="PICK",
                    camera="cam2",
                )

    try:
        if db_available and flask_app is not None:
            with flask_app.app_context():
                from database.models import ShoppingCartItem, ShoppingSession
                from services.cart_service import remove_item
                from database.connection import db

                for i in range(warmup + iters):
                    _run_one(record=(i >= warmup))
                    if i % 2 == 1 and bench_sid:
                        remove_item(bench_sid, "PRODUCT_001", quantity=2, sensor_id=cfg.SHELF_SENSOR_ID)
                ShoppingCartItem.query.filter_by(session_id=bench_sid).delete()
                ShoppingSession.query.filter_by(session_id=bench_sid).delete()
                db.session.commit()
        else:
            for i in range(warmup + iters):
                _run_one(record=(i >= warmup))
    finally:
        if publisher is not None:
            publisher.close()
        _global_logger.flush()

    return summarize_csv(_global_logger.log_path)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run ShopFlow stage latency check.")
    parser.add_argument("--iters", type=int, default=30, help="Measured iterations (default: 30)")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5)")
    parser.add_argument("--reset", action="store_true", help="Clear existing latency_log.csv before run")
    parser.add_argument("--output", default=DEFAULT_LOG_PATH, help="Output CSV path")
    args = parser.parse_args()

    summary = run_latency_check(
        iters=args.iters, warmup=args.warmup, reset=args.reset, output_path=args.output
    )
    print(f"Saved raw latency log to: {os.path.abspath(args.output)}")
    for stage, stats in summary.items():
        print(
            f"  {stage:22s} n={stats['count']:4d}  "
            f"mean={stats['mean_ms']:7.2f} ms  std={stats['std_ms']:6.2f} ms  p95={stats['p95_ms']:7.2f} ms"
        )


if __name__ == "__main__":
    _main()
