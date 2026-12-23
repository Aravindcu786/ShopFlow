"""Runtime coordinator wiring SmartShelfFusionEngine, HX711 hardware, and EdgeRealtimePublisher."""

from __future__ import annotations

from collections import deque
import logging
import threading
import time
from typing import Any, Dict, Optional, Tuple

import config
from benchmark_logger import get_benchmark_logger
from database.connection import app_context_guard, db
from database.models import WeightEvent
from services.edge_realtime_publisher import EdgeRealtimePublisher
from services.hardware_hx711_service import SerialHX711Provider
from services.product_service import bottle_beats_soda, get_product_for_sensor
from services.sensor_stream_bridge import SensorStreamBridge
from services.smart_shelf_fusion_engine import (
    ProductConfig,
    ShelfROI,
    SmartShelfFusionEngine,
)
from services.vision_only_baseline import TrialRecorder, VisionOnlyBaselineEngine
from services.time_utils import format_epoch_ist
from services.weight_event_service import process_weight_event
from services.weight_sensor_service import (
    WeightDeltaDetector,
    get_sensor_provider,
    set_sensor_provider,
)

logger = logging.getLogger("ShelfFusionRuntime")


class ShelfFusionRuntime:
    """Bridges live pose keypoints, HX711 load-cell readings, and cart/MQTT publishing."""

    def __init__(
        self,
        state_mgr,
        pose_mgr=None,
        sensor_id: Optional[str] = None,
        vision_only_baseline: Optional[bool] = None,
        enable_recording: Optional[bool] = None,
        recording_dir: Optional[str] = None,
    ):
        self.state_mgr = state_mgr
        self.pose_mgr = pose_mgr
        self.sensor_id = sensor_id or config.SHELF_SENSOR_ID
        self.vision_only_baseline = (
            config.VISION_ONLY_BASELINE if vision_only_baseline is None else vision_only_baseline
        )
        self.enable_recording = (
            config.ENABLE_TRIAL_RECORDING if enable_recording is None else enable_recording
        )

        rx1, ry1, rx2, ry2 = config.SHELF_ROI
        self.shelf_roi = ShelfROI(x_min=rx1, y_min=ry1, x_max=rx2, y_max=ry2)
        self.product_config = ProductConfig(
            product_id="PRODUCT_001",
            name=config.PRODUCT_001_NAME,
            unit_weight_g=config.PRODUCT_001_UNIT_WEIGHT_G,
            weight_tolerance_g=config.PRODUCT_001_WEIGHT_TOLERANCE_G,
            price=config.PRODUCT_001_PRICE,
        )
        if self.vision_only_baseline:
            self.engine = VisionOnlyBaselineEngine(
                shelf_id=self.sensor_id,
                shelf_roi=self.shelf_roi,
                product_config=self.product_config,
            )
        else:
            self.engine = SmartShelfFusionEngine(
                shelf_id=self.sensor_id,
                shelf_roi=self.shelf_roi,
                product_config=self.product_config,
            )
        self.recorder: Optional[TrialRecorder] = None
        if self.enable_recording:
            rec_root = recording_dir or config.TRIAL_RECORDING_DIR
            sess_dir = f"{rec_root}/trial_{int(time.time())}"
            self.recorder = TrialRecorder(sess_dir)
            self.recorder.write_metadata({"sensor_id": self.sensor_id, "shelf_roi": config.SHELF_ROI})
        self.publisher = EdgeRealtimePublisher(
            mqtt_broker_host=config.MQTT_BROKER_HOST,
            mqtt_broker_port=config.MQTT_BROKER_PORT,
            enable_mqtt=config.ENABLE_MQTT,
            on_cart_update_callback=self._on_cart_update,
        )

        self._provider: Optional[SerialHX711Provider] = None
        self._bridge: Optional[SensorStreamBridge] = None
        self._eval_stop = threading.Event()
        self._eval_thread: Optional[threading.Thread] = None
        self._started = False
        self._lock = threading.Lock()

        self.delta_detector = WeightDeltaDetector(sensor_id=self.sensor_id)
        self.fusion_window_s: float = float(getattr(config, "FUSION_REACH_WINDOW_SECONDS", 4.0))
        self.vision_product_window_s: float = float(getattr(config, "VISION_PRODUCT_WINDOW_SECONDS", 6.0))
        self._reach_events: deque = deque(maxlen=200)
        self._proximity_events: deque = deque(maxlen=200)
        self._pending_weight_events: deque = deque(maxlen=50)
        self._last_pose_reach: Optional[Dict[str, Any]] = None
        self._recent_vision_product: Optional[Dict[str, Any]] = None
        self._last_auto_event: Optional[Dict[str, Any]] = None
        self._auto_event_seq: int = 0

    def sync_product_from_db(self) -> None:
        """Load mapped product specs from the database when available."""
        try:
            with app_context_guard():
                product = get_product_for_sensor(self.sensor_id)
                if product:
                    self.product_config = ProductConfig(
                        product_id=product.product_id,
                        name=product.name,
                        unit_weight_g=float(product.unit_weight_g),
                        weight_tolerance_g=float(
                            getattr(product, "weight_tolerance_g", None)
                            or config.PRODUCT_001_WEIGHT_TOLERANCE_G
                        ),
                        price=float(product.price),
                    )
                    self.engine.product = self.product_config
        except Exception as exc:
            logger.debug(f"[FUSION RUNTIME] Product lookup skipped: {exc}")

    def _record_vision_objects_locked(
        self, detected_objects: Optional[Any], ts: float
    ) -> None:
        """Remember the latest non-person product seen inside ZONE A (caller holds self._lock)."""
        if not detected_objects:
            return
        best = None
        best_score = -1.0
        drink_labels = getattr(config, "DRINK_DETECT_LABELS", ())
        margin = 20.0
        for obj in detected_objects:
            if not isinstance(obj, dict):
                continue
            label = str(obj.get("label", "") or "")
            raw_label = str(obj.get("raw_label", "") or "")
            low = f"{label} {raw_label}".lower()
            if "person" in low:
                continue
            bbox = obj.get("bbox")
            if bbox and len(bbox) >= 4:
                ocx = (float(bbox[0]) + float(bbox[2])) / 2.0
                ocy = (float(bbox[1]) + float(bbox[3])) / 2.0
                if not (
                    (self.shelf_roi.x_min - margin) <= ocx <= (self.shelf_roi.x_max + margin)
                    and (self.shelf_roi.y_min - margin) <= ocy <= (self.shelf_roi.y_max + margin)
                ):
                    continue
            pid = obj.get("product_id")
            if not pid:
                if any(lbl in low for lbl in drink_labels):
                    pid = "PRODUCT_005"
                elif "bottle" in low:
                    pid = "PRODUCT_001"
                else:
                    continue
            conf = float(obj.get("conf", 0.0) or 0.0)
            # Prefer Soda Can / drink detections over generic COCO bottle hits unless bottle strongly dominates
            rank_score = conf + (0.15 if pid == "PRODUCT_005" else 0.0)
            if rank_score > best_score:
                best_score = rank_score
                best = {
                    "product_id": pid,
                    "label": raw_label or label,
                    "conf": conf,
                    "timestamp": ts,
                }
        if best is not None:
            # Don't let a transient COCO 'bottle' hit overwrite a recent Soda Can detection during hand occlusion,
            # unless the bottle detection clearly beats the prior Soda Can confidence.
            prev = self._recent_vision_product
            if (
                best["product_id"] == "PRODUCT_001"
                and prev is not None
                and prev.get("product_id") == "PRODUCT_005"
                and 0.0 <= (ts - float(prev.get("timestamp", 0.0))) <= 2.0
                and not bottle_beats_soda(float(best.get("conf", 0.0)), float(prev.get("conf", 0.0)))
            ):
                return
            self._recent_vision_product = best

    def record_vision_objects(
        self, detected_objects: Optional[Any], timestamp: Optional[float] = None
    ) -> None:
        """Record latest Camera 2 Zone A objects even before a shopper track is verified."""
        if not detected_objects:
            return
        ts = time.monotonic() if timestamp is None else float(timestamp)
        with self._lock:
            self._record_vision_objects_locked(detected_objects, ts)

    def ingest_pose(
        self,
        shopper_id: Optional[str],
        left_wrist: Optional[Tuple[float, float]],
        right_wrist: Optional[Tuple[float, float]],
        confidence: float = 0.9,
        timestamp: Optional[float] = None,
        detected_objects: Optional[Any] = None,
        in_shelf: bool = False,
    ) -> None:
        """Forward Camera 2 verified shopper wrist keypoints to fusion window & engine."""
        if not shopper_id:
            return
        ts = time.monotonic() if timestamp is None else float(timestamp)
        wrists: Dict[str, Tuple[float, float, float]] = {}
        in_zone_sides = []
        in_prox_sides = []
        if left_wrist is not None:
            lx, ly = float(left_wrist[0]), float(left_wrist[1])
            wrists["wrist_left"] = (lx, ly, confidence)
            if self.shelf_roi.contains_point(lx, ly):
                in_zone_sides.append("left")
            elif self.shelf_roi.is_in_proximity(lx, ly):
                in_prox_sides.append("left")
        if right_wrist is not None:
            rx, ry = float(right_wrist[0]), float(right_wrist[1])
            wrists["wrist_right"] = (rx, ry, confidence)
            if self.shelf_roi.contains_point(rx, ry):
                in_zone_sides.append("right")
            elif self.shelf_roi.is_in_proximity(rx, ry):
                in_prox_sides.append("right")

        matched_weight_evt = None
        if not wrists:
            with self._lock:
                self._record_vision_objects_locked(detected_objects, ts)
                if self.vision_only_baseline and hasattr(self.engine, "process_yolo_objects"):
                    self.engine.process_yolo_objects(detected_objects, timestamp=ts)
                if self.engine.active_shopper_id == shopper_id:
                    self.engine.process_pose_keypoints({}, shopper_id=shopper_id, timestamp=ts)
                if in_shelf and not self.vision_only_baseline:
                    self._proximity_events.append({
                        "customer_id": shopper_id,
                        "zone_id": "ZONE A",
                        "timestamp": ts,
                    })
                    matched_weight_evt = self._pop_matching_pending_locked(ts, putback_only=True)
            if matched_weight_evt is not None:
                self._execute_auto_cart_action(matched_weight_evt, shopper_id)
            return

        with self._lock:
            self._record_vision_objects_locked(detected_objects, ts)
            if self.vision_only_baseline and isinstance(self.engine, VisionOnlyBaselineEngine):
                self.engine.process_pose_keypoints(
                    wrists,
                    shopper_id=shopper_id,
                    timestamp=ts,
                    detected_objects=detected_objects,
                )
                return

            self.engine.process_pose_keypoints(wrists, shopper_id=shopper_id, timestamp=ts)
            if in_zone_sides:
                reach_rec = {
                    "customer_id": shopper_id,
                    "zone_id": "ZONE A",
                    "timestamp": ts,
                    "wall_ts": time.time(),
                    "wrist": in_zone_sides[0],
                }
                self._reach_events.append(reach_rec)
                self._proximity_events.append(dict(reach_rec))
                self._last_pose_reach = dict(reach_rec)
                matched_weight_evt = self._pop_matching_pending_locked(ts, putback_only=False)
            elif in_prox_sides or in_shelf:
                self._proximity_events.append({
                    "customer_id": shopper_id,
                    "zone_id": "ZONE A",
                    "timestamp": ts,
                })
                matched_weight_evt = self._pop_matching_pending_locked(ts, putback_only=True)

        if self.recorder:
            self.recorder.record_pose(shopper_id, left_wrist, right_wrist, confidence)

        if matched_weight_evt is not None:
            self._execute_auto_cart_action(matched_weight_evt, shopper_id)

    def _pop_matching_pending_locked(self, ts: float, putback_only: bool = False) -> Optional[Dict[str, Any]]:
        """Pop the first pending weight event within fusion_window_s (caller holds self._lock)."""
        matched = None
        remaining = deque(maxlen=50)
        for w_evt in self._pending_weight_events:
            is_putback = w_evt.get("event_type") == "WEIGHT_PUTBACK"
            if (
                matched is None
                and (not putback_only or is_putback)
                and abs(ts - w_evt["monotonic_ts"]) <= self.fusion_window_s
            ):
                matched = w_evt
            else:
                remaining.append(w_evt)
        self._pending_weight_events = remaining
        return matched

    def on_new_weight_sample(self, raw_weight_g: float, sample_ts: Optional[float] = None) -> None:
        """Feed a new HX711 reading into the automatic weight-delta detector."""
        if self.vision_only_baseline:
            return
        ts = time.monotonic() if sample_ts is None else float(sample_ts)
        delta_evt = self.delta_detector.process_sample(raw_weight_g, now=ts)
        if delta_evt is not None:
            delta_evt.setdefault("settled_perf", time.perf_counter())
            self._handle_weight_delta_event(delta_evt)

    def start_hardware(self) -> None:
        """Start SerialHX711Provider, SensorStreamBridge, and fusion evaluator thread."""
        with self._lock:
            if self._started:
                return
            self._started = True

        self.sync_product_from_db()
        if not self.vision_only_baseline:
            existing_provider = get_sensor_provider()
            if isinstance(existing_provider, SerialHX711Provider):
                self._provider = existing_provider
            else:
                try:
                    self._provider = SerialHX711Provider(
                        port=config.ESP32_SERIAL_PORT,
                        baudrate=config.HARDWARE_SERIAL_BAUDRATE,
                        default_sensor_id=self.sensor_id,
                    )
                    set_sensor_provider(self._provider)
                except Exception as exc:
                    msg = (
                        f"[ESP32 SERIAL] STARTUP ERROR ({type(exc).__name__}: {exc}) on "
                        f"{config.ESP32_SERIAL_PORT}; keeping fallback provider."
                    )
                    print(msg, flush=True)
                    logger.error(msg)
                    self._provider = existing_provider

            self._bridge = SensorStreamBridge(
                engine=self.engine,
                provider=self._provider,
                sensor_id=self.sensor_id,
                poll_rate_hz=40.0,
                recorder=self.recorder,
                on_new_sample_callback=self.on_new_weight_sample,
            )
            self._bridge.start()
        else:
            logger.info(
                f"[FUSION RUNTIME] VISION_ONLY_BASELINE=true — HX711 weight stream disabled for {self.sensor_id}"
            )

        self._eval_stop.clear()
        self._eval_thread = threading.Thread(
            target=self._evaluation_loop,
            daemon=True,
            name="fusion-evaluator",
        )
        self._eval_thread.start()
        logger.info(
            f"[FUSION RUNTIME] Hardware stream + auto fusion evaluator started for {self.sensor_id}"
        )

    def _evaluation_loop(self) -> None:
        """Check settled weight deltas (or vision-only events) at ~25 Hz."""
        while not self._eval_stop.is_set():
            try:
                if self.vision_only_baseline:
                    with self._lock:
                        event = self.engine.evaluate_fusion()
                    if event is not None:
                        self._handle_fusion_event(event)
                else:
                    delta_evt = self.delta_detector.check_settled()
                    if delta_evt is not None:
                        delta_evt.setdefault("settled_perf", time.perf_counter())
                        self._handle_weight_delta_event(delta_evt)
                    self._expire_pending_weight_events()
            except Exception as exc:
                logger.error(f"[FUSION RUNTIME] Evaluation loop error: {exc}")
            time.sleep(0.04)

    def _expire_pending_weight_events(self, now: Optional[float] = None) -> None:
        """Discard pending weight deltas older than fusion_window_s with no pose interaction."""
        ts = time.monotonic() if now is None else float(now)
        expired = []
        with self._lock:
            kept = deque(maxlen=50)
            while self._pending_weight_events:
                w_evt = self._pending_weight_events.popleft()
                if (ts - w_evt["monotonic_ts"]) > self.fusion_window_s:
                    expired.append(w_evt)
                else:
                    kept.append(w_evt)
            self._pending_weight_events = kept

        for w_evt in expired:
            if w_evt.get("event_type") == "WEIGHT_PUTBACK":
                fallback_cust = self._resolve_unmatched_putback_customer(w_evt)
                if fallback_cust:
                    logger.info(
                        f"[AUTO FUSION] Resolved WEIGHT_PUTBACK ({w_evt['delta_g']:+.1f}g) "
                        f"to active cart holder {fallback_cust}"
                    )
                    self._execute_auto_cart_action(w_evt, fallback_cust)
                    continue
            delta_g = w_evt["delta_g"]
            logger.info(
                f"[AUTO FUSION] Ignored {w_evt['event_type']} ({delta_g:+.1f}g) — "
                f"no ZONE A pose reach within ±{self.fusion_window_s:.1f}s"
            )
            with self._lock:
                self._last_auto_event = {
                    "action": "IGNORED",
                    "summary": f"Ignored bump ({delta_g:+.0f}g, no pose reach)",
                    "delta_g": delta_g,
                    "timestamp_ist": format_epoch_ist(),
                }

    def _resolve_unmatched_putback_customer(self, w_evt: Dict[str, Any]) -> Optional[str]:
        """Safely attribute a settled WEIGHT_PUTBACK when pose reach was missed (e.g., occluded/ReID switch)."""
        if not self.state_mgr:
            return None
        delta_g = float(w_evt.get("delta_g", 0.0))
        if delta_g < self.delta_detector.min_delta_g:
            return None

        active_sessions = self.state_mgr.get_all_active_sessions()
        if not active_sessions:
            return None

        try:
            with app_context_guard():
                from database.models import ShoppingCartItem, ShoppingSession
                from services.product_service import resolve_product_for_sensor_and_vision

                with self._lock:
                    recent_vis = (
                        dict(self._recent_vision_product)
                        if self._recent_vision_product
                        and abs(float(w_evt.get("monotonic_ts", time.monotonic())) - float(self._recent_vision_product.get("timestamp", 0.0))) <= self.vision_product_window_s
                        else None
                    )
                product = resolve_product_for_sensor_and_vision(
                    self.sensor_id,
                    weight_delta_g=delta_g,
                    vision_label=recent_vis.get("label") if recent_vis else None,
                    candidate_product_id=recent_vis.get("product_id") if recent_vis else None,
                )
                product_id = product.product_id if product else self.product_config.product_id
                unit_wt = float(product.unit_weight_g) if product else float(self.product_config.unit_weight_g)
                tol = float(
                    getattr(product, "weight_tolerance_g", None) or self.product_config.weight_tolerance_g
                ) if product else float(self.product_config.weight_tolerance_g)

                if unit_wt > 0:
                    qty = max(1, round(delta_g / unit_wt))
                    if abs(delta_g - (qty * unit_wt)) > (qty * max(tol, 25.0)):
                        return None

                holders = []
                for cust_id, sid in active_sessions.items():
                    sess = ShoppingSession.query.filter_by(session_id=sid).first()
                    if not sess or sess.status not in ("ACTIVE", "PENDING_PAYMENT"):
                        continue
                    cart_item = ShoppingCartItem.query.filter_by(
                        session_id=sid, product_id=product_id
                    ).first()
                    if cart_item and cart_item.quantity > 0:
                        holders.append(cust_id)

                if len(holders) == 1:
                    return holders[0]
                if len(holders) > 1:
                    with self._lock:
                        last_reach = dict(self._last_pose_reach) if self._last_pose_reach else None
                    if last_reach and last_reach.get("customer_id") in holders:
                        if abs(float(w_evt.get("monotonic_ts", 0.0)) - float(last_reach.get("timestamp", 0.0))) <= 30.0:
                            return last_reach["customer_id"]
        except Exception as exc:
            logger.debug(f"[AUTO FUSION] Fallback put-back lookup skipped: {exc}")
        return None

    @staticmethod
    def _find_closest_reach_customer(
        events: deque, w_ts: float, max_window_s: float
    ) -> Optional[str]:
        """Return customer_id from the closest reach/proximity event within max_window_s."""
        while events and (w_ts - events[0]["timestamp"]) > (max_window_s * 2.5):
            events.popleft()
        matched_customer = None
        best_dt = float("inf")
        for reach in reversed(events):
            dt = abs(w_ts - reach["timestamp"])
            if dt <= max_window_s and dt < best_dt:
                best_dt = dt
                matched_customer = reach["customer_id"]
        return matched_customer

    def _handle_weight_delta_event(self, delta_evt: Dict[str, Any]) -> None:
        """Match a settled WEIGHT_DROP / WEIGHT_PUTBACK against ±4s ZONE A pose reach events."""
        w_ts = float(delta_evt["monotonic_ts"])
        matched_customer: Optional[str] = None

        with self._lock:
            matched_customer = self._find_closest_reach_customer(
                self._reach_events, w_ts, self.fusion_window_s
            )
            if matched_customer is None and delta_evt.get("event_type") == "WEIGHT_PUTBACK":
                matched_customer = self._find_closest_reach_customer(
                    self._proximity_events, w_ts, self.fusion_window_s
                )

            if matched_customer is None:
                self._pending_weight_events.append(delta_evt)
                logger.info(
                    f"[AUTO FUSION] Buffered {delta_evt['event_type']} ({delta_evt['delta_g']:+.1f}g) "
                    f"waiting up to {self.fusion_window_s:.1f}s for ZONE A pose reach"
                )
                return

        self._execute_auto_cart_action(delta_evt, matched_customer)

    def _resolve_modifiable_session_id(self, customer_id: str) -> Optional[str]:
        """Resolve an ACTIVE/PENDING_PAYMENT session ID for cart updates.

        If the customer's tracked session was already PAID, finalizes it and
        starts a fresh ACTIVE session so new picks are never appended to a paid bill.
        """
        session_id = self.state_mgr.get_session_for_customer(customer_id)
        try:
            with app_context_guard():
                from services.session_service import (
                    get_active_session,
                    get_or_create_active_session,
                    get_session_by_id,
                )

                if session_id:
                    sess = get_session_by_id(session_id)
                    if sess and sess.status in ("ACTIVE", "PENDING_PAYMENT"):
                        return session_id
                    if sess and sess.status == "PAID":
                        res = get_or_create_active_session(customer_id, state_mgr=self.state_mgr)
                        new_sess = res.get("session")
                        if new_sess:
                            self.state_mgr.register_session(customer_id, new_sess.session_id)
                            return new_sess.session_id
                    self.state_mgr.remove_session(customer_id)

                active_sess = get_active_session(customer_id)
                if active_sess:
                    if active_sess.status in ("ACTIVE", "PENDING_PAYMENT"):
                        self.state_mgr.register_session(customer_id, active_sess.session_id)
                        return active_sess.session_id
                    if active_sess.status == "PAID":
                        res = get_or_create_active_session(customer_id, state_mgr=self.state_mgr)
                        new_sess = res.get("session")
                        if new_sess:
                            self.state_mgr.register_session(customer_id, new_sess.session_id)
                            return new_sess.session_id
        except Exception as exc:
            logger.debug(f"[FUSION RUNTIME] Session resolution fallback failed: {exc}")
            return session_id
        return None

    def _execute_auto_cart_action(self, weight_evt: Dict[str, Any], customer_id: str) -> Dict[str, Any]:
        """Trigger the exact pickup / put-back cart handler for a fused weight + pose event."""
        if not customer_id or not self.state_mgr:
            return {"success": False, "message": "Missing customer or state manager"}

        _t_commit_start = float(weight_evt.get("settled_perf") or time.perf_counter())
        session_id = self._resolve_modifiable_session_id(customer_id)

        if not session_id:
            logger.warning(f"[AUTO FUSION] No active session for customer {customer_id}; ignoring weight delta")
            with self._lock:
                self._last_auto_event = {
                    "action": "SKIPPED",
                    "summary": f"No active session for {customer_id}",
                    "delta_g": weight_evt["delta_g"],
                    "timestamp_ist": format_epoch_ist(),
                }
            return {"success": False, "message": f"No active session for {customer_id}"}

        with self._lock:
            self._auto_event_seq += 1
            seq = self._auto_event_seq
            recent_vis = (
                dict(self._recent_vision_product)
                if self._recent_vision_product
                and abs(float(weight_evt.get("monotonic_ts", time.monotonic())) - float(self._recent_vision_product.get("timestamp", 0.0))) <= self.vision_product_window_s
                else None
            )

        evt_type = weight_evt["event_type"]
        delta_g = float(weight_evt["delta_g"])
        payload = {
            "event_id": f"AUTO_{evt_type}_{int(time.time() * 1000)}_{seq}",
            "sensor_id": self.sensor_id,
            "previous_weight_g": weight_evt["baseline_g"],
            "raw_weight_g": weight_evt["settled_weight_g"],
            "weight_delta_g": delta_g,
            "customer_id": customer_id,
            "session_id": session_id,
            "association_method": "YOLO11N_POSE_HX711_FUSION",
            "association_confidence": 0.96,
            "min_delta_override": self.delta_detector.min_delta_g,
            "skip_debounce": True,
        }
        if recent_vis is not None:
            payload["product_id_override"] = recent_vis["product_id"]
            payload["vision_label"] = recent_vis["label"]

        with app_context_guard():
            result = process_weight_event(payload, state_mgr=self.state_mgr, pose_mgr=self.pose_mgr)

        prod_name = result.get("product_name") or self.product_config.name
        if result.get("success"):
            verb = "Added" if result.get("direction") == "ADD" else "Removed"
            summary = f"{verb} {prod_name} ({delta_g:+.0f}g)"
            logger.info(f"[AUTO FUSION] COMMITTED: {summary} for {customer_id} (session={session_id})")
        else:
            summary = f"{evt_type} skipped ({result.get('message', 'ignored')})"
            logger.info(f"[AUTO FUSION] {summary} for {customer_id}")

        with self._lock:
            self.engine.baseline_weight_g = float(weight_evt.get("settled_weight_g", self.engine.baseline_weight_g))
            self._last_auto_event = {
                "action": result.get("direction", evt_type),
                "success": bool(result.get("success")),
                "customer_id": customer_id,
                "product_name": prod_name,
                "delta_g": round(delta_g, 1),
                "summary": summary,
                "timestamp_ist": format_epoch_ist(),
            }
        if result.get("success"):
            _fusion_commit_ms = (time.perf_counter() - _t_commit_start) * 1000.0
            _txn_label = "PICK" if result.get("direction") == "ADD" else "PUT_BACK"
            get_benchmark_logger().log_transaction_commit(
                _fusion_commit_ms,
                shopper_id=customer_id,
                transaction_type=_txn_label,
                camera="cam2",
            )
        return result

    def _handle_fusion_event(self, event: Dict[str, Any]) -> None:
        """Persist and publish committed PICK / PUT_BACK fusion transactions."""
        txn_type = event.get("transaction_type")
        if txn_type not in ("PICK", "PUT_BACK"):
            return

        shopper_id = event.get("shopper_id")
        if not shopper_id or not self.state_mgr:
            return

        _t_settled_start = float(getattr(self.engine, "last_settled_entry_perf", None) or time.perf_counter())
        session_id = self._resolve_modifiable_session_id(shopper_id)
        if not session_id:
            logger.warning(f"[FUSION RUNTIME] No active session for shopper {shopper_id}")
            return

        with app_context_guard():
            self.publisher.publish_transaction_event(
                shelf_id=self.sensor_id,
                transaction_event=event,
                session_id=session_id,
            )
            self._persist_weight_event(event, shopper_id, session_id)

        _fusion_commit_ms = (time.perf_counter() - _t_settled_start) * 1000.0
        get_benchmark_logger().log_transaction_commit(
            _fusion_commit_ms,
            shopper_id=shopper_id,
            transaction_type=txn_type,
            camera="cam2",
        )

    def _persist_weight_event(
        self,
        event: Dict[str, Any],
        shopper_id: str,
        session_id: str,
    ) -> None:
        """Record hardware fusion event in weight_events table."""
        try:
            delta_g = float(event.get("weight_delta_g", 0.0))
            baseline = float(self.engine.baseline_weight_g)
            direction = "ADD" if event.get("transaction_type") == "PICK" else "REMOVE"
            record = WeightEvent(
                event_id=event["event_id"],
                sensor_id=self.sensor_id,
                raw_weight_g=baseline,
                previous_weight_g=baseline - delta_g,
                weight_delta_g=delta_g,
                direction=direction,
                product_id=event.get("product_id"),
                customer_id=shopper_id,
                session_id=session_id,
                processing_status="RESOLVED",
                association_confidence=float(event.get("confidence", 0.0)),
                association_method="SMART_SHELF_FUSION_HX711",
            )
            db.session.add(record)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            logger.error(f"[FUSION RUNTIME] Failed to persist fusion event: {exc}")

    def _on_cart_update(self, payload: Dict[str, Any]) -> None:
        """Sync confirmed PICK / PUT_BACK events back to StateManager and PoseInteractionManager."""
        event = payload.get("event") or {}
        txn_type = event.get("transaction_type")
        if txn_type not in ("PICK", "PUT_BACK"):
            return
        customer_id = event.get("shopper_id")
        if not customer_id:
            return
        details = event.get("details") or {}
        price_val = float(details.get("price", self.product_config.price))
        product_dict = {
            "product_id": event.get("product_id"),
            "name": event.get("product_name") or self.product_config.name,
            "price": f"{config.CURRENCY_SYMBOL}{price_val:.2f}",
            "zone_idx": 0,
        }
        if txn_type == "PICK":
            if self.state_mgr and hasattr(self.state_mgr, "record_weight_confirmed_taken"):
                self.state_mgr.record_weight_confirmed_taken(customer_id, product_dict)
            if self.pose_mgr and hasattr(self.pose_mgr, "confirm_weight_taken"):
                self.pose_mgr.confirm_weight_taken(customer_id=customer_id, product=product_dict)
        elif txn_type == "PUT_BACK":
            if self.state_mgr and hasattr(self.state_mgr, "record_weight_confirmed_putback"):
                self.state_mgr.record_weight_confirmed_putback(customer_id, product_dict)
            if self.pose_mgr and hasattr(self.pose_mgr, "confirm_weight_putback"):
                self.pose_mgr.confirm_weight_putback(customer_id=customer_id, product=product_dict)

    def tare(self, sensor_id: Optional[str] = None) -> Dict[str, Any]:
        """Send TARE\\n command to connected ESP32 hardware (or tare simulation)."""
        sid = sensor_id or self.sensor_id
        provider = self._provider or get_sensor_provider()
        conn_info = provider.get_connection_info(sid)
        is_live_esp32 = bool(conn_info.get("connected"))
        ok = provider.tare(sid)
        if ok:
            with self._lock:
                self.engine.tare(0.0)
                self._reach_events.clear()
                self._proximity_events.clear()
                self._pending_weight_events.clear()
            self.delta_detector.reset(0.0)
        return {
            "success": ok,
            "sensor_id": sid,
            "sent_to_esp32": is_live_esp32 and ok,
            "mode": conn_info.get("mode", "SIMULATION"),
            "port": conn_info.get("port"),
            "live_weight_g": provider.get_weight(sid) if is_live_esp32 else None,
        }

    def get_status(self) -> Dict[str, Any]:
        """Return hardware connectivity, auto delta detector, and pose fusion status."""
        now_mono = time.monotonic()
        with self._lock:
            diagnostics = self.engine.get_diagnostics()
            last_reach = dict(self._last_pose_reach) if self._last_pose_reach else None
            last_auto = dict(self._last_auto_event) if self._last_auto_event else None
        reach_active = bool(last_reach and (now_mono - last_reach["timestamp"]) <= self.fusion_window_s)
        provider = self._provider or get_sensor_provider()
        conn_info = provider.get_connection_info(self.sensor_id) if not self.vision_only_baseline else {
            "connected": False,
            "mode": "VISION_ONLY_BASELINE",
            "port": None,
            "error": None,
        }
        is_live = bool(conn_info.get("connected"))
        live_weight_g = provider.get_weight(self.sensor_id) if is_live else None
        with self._lock:
            pending_count = len(self._pending_weight_events)
        return {
            "hardware_enabled": config.ENABLE_HARDWARE_WEIGHT_SENSOR and not self.vision_only_baseline,
            "vision_only_baseline": self.vision_only_baseline,
            "force_cpu_only": bool(getattr(config, "FORCE_CPU_ONLY", False)),
            "sensor_id": self.sensor_id,
            "sensor_available": is_live,
            "connection_mode": conn_info.get("mode", "SIMULATION"),
            "serial_port": conn_info.get("port"),
            "serial_error": conn_info.get("error"),
            "sensor_fault": conn_info.get("sensor_fault"),
            "raw_adc": conn_info.get("raw_adc"),
            "live_weight_g": round(live_weight_g, 1) if live_weight_g is not None else None,
            "pose_reach_active": reach_active,
            "pose_reach_customer": last_reach.get("customer_id") if reach_active else None,
            "pose_reach_zone": last_reach.get("zone_id") if reach_active else None,
            "pending_weight_events": pending_count,
            "last_auto_event": last_auto,
            "delta_detector": self.delta_detector.get_state(),
            "timestamp_ist": format_epoch_ist(),
            "timezone": "Asia/Kolkata",
            "fusion": diagnostics,
        }

    def stop(self) -> None:
        """Gracefully stop background hardware and publisher threads."""
        self._eval_stop.set()
        if self._eval_thread:
            self._eval_thread.join(timeout=1.0)
        if self._bridge:
            self._bridge.stop()
        if self._provider:
            self._provider.close()
        if self.recorder:
            self.recorder.close()
        self.publisher.close()
