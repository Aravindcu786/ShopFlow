"""Benchmark per-stage and end-to-end decision latency on CPU using time.perf_counter_ns() (Task B2).

Measures 200 decisions (after 20 warm-up iterations) across:
  - detection + tracking (YOLO26n + ByteTrack, imgsz=256)
  - pose (YOLO11n-Pose, imgsz=256)
  - face-ID (InsightFace buffalo_s detection + ArcFace recognition + pgvector SQL query)
  - re-ID (PersonReIDEngine appearance + 9-D Canny silhouette + composite scoring)
  - fusion (SmartShelfFusionEngine SETTLED_FUSION resolution)
  - cart commit (CartService Decimal ROUND_HALF_UP + PostgreSQL commit + EdgeRealtimePublisher)

Run from repo root or anywhere:
    py paper_evidence/scripts/benchmark_latency.py
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
import uuid
import numpy as np

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "Autonomous-Retail-Checkout-System-main (5)", "Autonomous-Retail-Checkout-System-main")
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from ultralytics import YOLO
import config
from database.connection import db
from database.models import ShoppingCartItem, ShoppingSession
from app import create_app
from reid_engine import PersonReIDEngine
from services.cart_service import add_item, remove_item
from services.customer_service import identify_customer_by_face_embedding
from services.edge_realtime_publisher import EdgeRealtimePublisher
from services.face_service import get_face_app
from services.smart_shelf_fusion_engine import (
    FSMState,
    FusionConfig,
    ProductConfig,
    ShelfROI,
    SmartShelfFusionEngine,
)

WARMUP_ITERS = 20
MEASURE_ITERS = 200
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def summarize(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    return {
        "n": len(s),
        "mean_ms": sum(s) / len(s),
        "p50_ms": percentile(s, 50.0),
        "p95_ms": percentile(s, 95.0),
        "p99_ms": percentile(s, 99.0),
        "min_ms": s[0],
        "max_ms": s[-1],
    }


def make_synthetic_frame() -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = rng.integers(30, 220, size=(480, 640, 3), dtype=np.uint8)
    # Draw person-like silhouette block so Canny and crops have edges
    frame[80:420, 220:380] = (90, 120, 160)
    frame[90:150, 270:330] = (180, 160, 145)
    return frame


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    det_weights = "yolo26n_openvino_model" if os.path.exists("yolo26n_openvino_model") else "yolo26n.pt"
    det_model = YOLO(det_weights, task="detect")
    pose_model = YOLO(config.POSE_MODEL_WEIGHTS, task="pose")
    face_app = get_face_app()
    rec_model = face_app.models.get("recognition")
    reid_engine = PersonReIDEngine()

    app = create_app()
    app.config["TESTING"] = True

    frame = make_synthetic_frame()
    person_crop = frame[80:420, 220:380].copy()
    aligned_face = frame[90:202, 244:356].copy()  # 112x112
    assert aligned_face.shape[:2] == (112, 112)

    # Register one candidate in Re-ID gallery
    gal_emb = reid_engine.extract_embedding(person_crop)
    if gal_emb is None:
        gal_emb = np.ones(576, dtype=np.float32)
        gal_emb /= np.linalg.norm(gal_emb)
    reid_engine.register_gallery_feature("CUST_BENCH", gal_emb, person_crop)

    roi = ShelfROI(200.0, 100.0, 600.0, 450.0, approach_margin_px=60.0)
    prod = ProductConfig("PRODUCT_001", "Apple (Fuji)", unit_weight_g=200.0, weight_tolerance_g=25.0, price=2.50)
    fcfg = FusionConfig()
    engine = SmartShelfFusionEngine("SENSOR_001", roi, prod, config=fcfg, initial_baseline_weight_g=1000.0)
    publisher = EdgeRealtimePublisher(enable_mqtt=config.ENABLE_MQTT)

    bench_cid = f"BENCH_{uuid.uuid4().hex[:8]}"
    bench_sid = f"SESS-BENCH-{uuid.uuid4().hex[:8].upper()}"

    rows: list[dict] = []

    with app.app_context():
        # Create dedicated benchmark session (cleaned up on exit)
        sess = ShoppingSession(
            session_id=bench_sid,
            customer_id=bench_cid,
            status="ACTIVE",
            payment_status="PENDING",
            exit_allowed=False,
        )
        db.session.add(sess)
        db.session.commit()

        try:
            total_iters = WARMUP_ITERS + MEASURE_ITERS
            for i in range(total_iters):
                # 1. Detection + tracking (YOLO26n + ByteTrack)
                t0 = time.perf_counter_ns()
                _ = det_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    imgsz=256,
                    conf=0.25,
                    verbose=False,
                )
                t1 = time.perf_counter_ns()
                det_track_ms = (t1 - t0) / 1e6

                # 2. Pose (YOLO11n-Pose)
                t0 = time.perf_counter_ns()
                _ = pose_model(
                    person_crop,
                    conf=config.POSE_CONF,
                    imgsz=config.POSE_IMGSZ,
                    verbose=False,
                )
                t1 = time.perf_counter_ns()
                pose_ms = (t1 - t0) / 1e6

                # 3. Face ID (InsightFace detector + ArcFace rec + pgvector query)
                t0 = time.perf_counter_ns()
                _ = face_app.get(frame)
                t_det_face = time.perf_counter_ns()
                emb_raw = rec_model.get_feat(aligned_face)
                emb = np.array(emb_raw, dtype=np.float32).flatten()
                emb /= np.linalg.norm(emb) + 1e-6
                t_rec_face = time.perf_counter_ns()
                _ = identify_customer_by_face_embedding(emb)
                t1 = time.perf_counter_ns()
                face_det_ms = (t_det_face - t0) / 1e6
                face_rec_ms = (t_rec_face - t_det_face) / 1e6
                face_pgvector_ms = (t1 - t_rec_face) / 1e6
                face_id_ms = (t1 - t0) / 1e6

                # 4. Re-ID (feature extraction + Canny silhouette + scoring)
                reid_engine.track_to_cid.pop(1001, None)
                reid_engine._samples.pop(1001, None)
                # Pre-fill 3 samples so the 4th triggers full composite scoring
                for _ in range(3):
                    reid_engine._samples[1001]["appearance"].append(gal_emb)
                    reid_engine._samples[1001]["shape"].append(reid_engine._extract_shape_feature(person_crop))
                t0 = time.perf_counter_ns()
                _ = reid_engine.associate_cam2_track(frame, (220, 80, 380, 420), 1001, "CAM2-T1", state_mgr=None)
                t1 = time.perf_counter_ns()
                reid_ms = (t1 - t0) / 1e6

                # 5. Fusion (SETTLED_FUSION -> decision)
                # Drive engine to settled state before timing the SETTLED_FUSION resolution step
                engine.tare(1000.0)
                t_base = 10.0
                for k in range(10):
                    engine.process_weight_sample(1000.0, timestamp=t_base + k * 0.025)
                engine.process_pose_keypoints({"wrist_right": (300.0, 250.0, 0.95)}, shopper_id=bench_cid, timestamp=10.30)
                engine.process_weight_sample(1040.0, timestamp=10.35)
                engine.process_pose_keypoints({"wrist_right": (50.0, 50.0, 0.95)}, shopper_id=bench_cid, timestamp=10.40)
                for k in range(10):
                    engine.process_weight_sample(800.0, timestamp=10.45 + k * 0.025)
                # Now engine is in SETTLED_FUSION
                assert engine.current_state == FSMState.SETTLED_FUSION, f"Unexpected state: {engine.current_state}"

                t_settled_start = time.perf_counter_ns()
                txn_event = engine.evaluate_fusion()
                t_fusion_end = time.perf_counter_ns()
                assert txn_event is not None and txn_event["transaction_type"] == "PICK"
                fusion_ms = (t_fusion_end - t_settled_start) / 1e6

                # 6. Cart commit (Decimal update + PostgreSQL commit + EdgeRealtimePublisher)
                t_cart_start = time.perf_counter_ns()
                publisher.publish_transaction_event("SENSOR_001", txn_event, session_id=bench_sid)
                t_cart_end = time.perf_counter_ns()
                cart_commit_ms = (t_cart_end - t_cart_start) / 1e6

                # Alternate removing item every iteration to keep cart clean
                if i % 2 == 1:
                    remove_item(bench_sid, "PRODUCT_001", quantity=2, sensor_id="SENSOR_001")

                e2e_settled_to_commit_ms = (t_cart_end - t_settled_start) / 1e6
                e2e_frame_to_commit_ms = det_track_ms + pose_ms + fusion_ms + cart_commit_ms

                if i >= WARMUP_ITERS:
                    rows.append({
                        "iter": i - WARMUP_ITERS + 1,
                        "det_track_ms": round(det_track_ms, 4),
                        "pose_ms": round(pose_ms, 4),
                        "face_det_ms": round(face_det_ms, 4),
                        "face_rec_ms": round(face_rec_ms, 4),
                        "face_pgvector_ms": round(face_pgvector_ms, 4),
                        "face_id_ms": round(face_id_ms, 4),
                        "reid_ms": round(reid_ms, 4),
                        "fusion_ms": round(fusion_ms, 4),
                        "cart_commit_ms": round(cart_commit_ms, 4),
                        "e2e_settled_to_commit_ms": round(e2e_settled_to_commit_ms, 4),
                        "e2e_frame_to_commit_ms": round(e2e_frame_to_commit_ms, 4),
                        "det_weights": det_weights,
                        "reid_backbone": "osnet_x0_25" if reid_engine.pool is None else "mobilenet_v3_small_fallback",
                        "mqtt_active": bool(publisher._mqtt_client and publisher._connected),
                    })
        finally:
            ShoppingCartItem.query.filter_by(session_id=bench_sid).delete()
            ShoppingSession.query.filter_by(session_id=bench_sid).delete()
            db.session.commit()
            publisher.close()

    raw_csv = os.path.join(OUT_DIR, "latency_raw.csv")
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics = [
        "det_track_ms",
        "pose_ms",
        "face_det_ms",
        "face_rec_ms",
        "face_pgvector_ms",
        "face_id_ms",
        "reid_ms",
        "fusion_ms",
        "cart_commit_ms",
        "e2e_settled_to_commit_ms",
        "e2e_frame_to_commit_ms",
    ]
    summary_rows = []
    print(f"=== CPU LATENCY BENCHMARK (n={len(rows)}, warmup={WARMUP_ITERS}) ===")
    print(f"det_weights={det_weights}, reid_backbone={rows[0]['reid_backbone']}, mqtt_active={rows[0]['mqtt_active']}")
    for m in metrics:
        st = summarize([r[m] for r in rows])
        st["stage"] = m
        summary_rows.append(st)
        print(
            f"  {m:26s} mean={st['mean_ms']:7.3f}  p50={st['p50_ms']:7.3f}  "
            f"p95={st['p95_ms']:7.3f}  p99={st['p99_ms']:7.3f} ms"
        )

    sum_csv = os.path.join(OUT_DIR, "latency_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "n", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "min_ms", "max_ms"])
        writer.writeheader()
        for r in summary_rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    print(f"Saved: {raw_csv}")
    print(f"Saved: {sum_csv}")


if __name__ == "__main__":
    main()
