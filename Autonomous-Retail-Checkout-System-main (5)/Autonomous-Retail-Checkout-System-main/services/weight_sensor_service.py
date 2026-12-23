"""Weight sensor abstraction layer, stability filtering, auto delta detector, and ESP32 serial provider.

Provides:
- WeightSensorProvider abstract interface
- WeightStabilityFilter for median smoothing, noise deadband, and event debounce
- WeightDeltaDetector for rolling baseline moving average + settled WEIGHT_DROP / WEIGHT_PUTBACK detection
- MockWeightSensorProvider for simulation/testing
- HX711WeightSensorProvider / Serial auto-wiring via config.ESP32_SERIAL_PORT (default COM7)
"""

import json
import logging
import math
import os
import re
import statistics
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Deque, Dict, Optional

import config

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

_LABELED_WEIGHT_RE = re.compile(
    r"(?:weight(?:_g)?|wt)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE
)
_PLAIN_NUMBER_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")
_BOOT_BANNER_PREFIXES = (
    "ets ",
    "rst:",
    "configsip:",
    "clk_drv:",
    "mode:",
    "load:",
    "entry ",
    "boot:",
)


def parse_serial_weight_line(
    raw_line: str,
    zero_offset: float = 0.0,
    scale_factor: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """Parse an incoming ESP32 serial line into a structured telemetry dict.

    Supports:
    - JSON lines from firmware_hx711_esp32.ino (telemetry, TARE_OK, CALIB_OK)
    - Labeled text lines such as 'Weight: 245.50 g' or 'weight_g=245.50'
    - CSV lines ('raw_adc,weight_g')
    - Plain numeric lines ('245.50', '-0.25')
    - Safely ignores blank lines and ESP32 bootloader banner lines.
    """
    if not raw_line:
        return None
    line = raw_line.strip()
    if not line:
        return None

    low = line.lower()
    if low.startswith(_BOOT_BANNER_PREFIXES):
        return None

    # 1. JSON telemetry or event packet
    if line.startswith("{") and line.endswith("}"):
        try:
            packet = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.debug(f"[SERIAL PARSE] Malformed JSON line ignored ({exc}): {line!r}")
            return None
        if not isinstance(packet, dict):
            return None
        evt = packet.get("event")
        if evt in ("TARE_OK", "TARE_FAIL", "CALIB_OK", "CALIB_FAIL", "HX711_TIMEOUT", "HX711_FAULT", "STATUS", "PONG"):
            return dict(packet)
        raw_val = int(packet.get("raw", 0)) if packet.get("raw") is not None else 0
        weight_g = packet.get("weight_g")
        if weight_g is not None:
            try:
                wf = float(weight_g)
                if not math.isfinite(wf):
                    return None
                return {
                    "sensor_id": packet.get("sensor_id"),
                    "raw": raw_val,
                    "weight_g": wf,
                }
            except (TypeError, ValueError):
                return None
        if "raw" in packet and abs(scale_factor) > 1e-6:
            wf = (raw_val - zero_offset) / scale_factor
            if not math.isfinite(wf):
                return None
            return {
                "sensor_id": packet.get("sensor_id"),
                "raw": raw_val,
                "weight_g": wf,
            }
        return None

    # 2. Labeled text line (e.g. 'Weight: 245.50 g')
    labeled_match = _LABELED_WEIGHT_RE.search(line)
    if labeled_match:
        return {"raw": 0, "weight_g": float(labeled_match.group(1))}

    # 3. CSV line ('raw,weight_g')
    if "," in line:
        parts = [p.strip() for p in line.split(",")]
        try:
            raw_val = int(float(parts[0]))
            if len(parts) > 1 and parts[1]:
                return {"raw": raw_val, "weight_g": float(parts[1])}
            if scale_factor != 0:
                return {"raw": raw_val, "weight_g": (raw_val - zero_offset) / scale_factor}
        except ValueError:
            return None

    # 4. Plain number ('245.50' or '-12.3')
    if _PLAIN_NUMBER_RE.match(line):
        return {"raw": 0, "weight_g": float(line)}

    return None


class WeightStabilityFilter:
    """Filters raw HX711 readings to suppress jitter and prevent duplicate events.

    1. Sample-level: rolling median filter + noise deadband suppresses ADC spikes
       and small ±1-2g fluctuations.
    2. Event-level: enforces settling tolerance, settle duration, minimum delta,
       and post-event debounce before emitting a pickup/put-back delta.
    """

    def __init__(
        self,
        window_size: Optional[int] = None,
        deadband_g: Optional[float] = None,
        stability_tolerance_g: Optional[float] = None,
        min_delta_g: Optional[float] = None,
        debounce_seconds: Optional[float] = None,
        settle_seconds: float = 0.25,
    ):
        self.window_size = max(1, int(window_size or config.WEIGHT_FILTER_WINDOW_SIZE))
        self.deadband_g = float(
            config.WEIGHT_NOISE_DEADBAND_GRAMS if deadband_g is None else deadband_g
        )
        self.stability_tolerance_g = float(
            config.WEIGHT_STABILITY_TOLERANCE_GRAMS
            if stability_tolerance_g is None
            else stability_tolerance_g
        )
        self.min_delta_g = float(
            config.WEIGHT_CHANGE_MIN_GRAMS if min_delta_g is None else min_delta_g
        )
        self.debounce_seconds = float(
            config.WEIGHT_EVENT_DEBOUNCE_SECONDS
            if debounce_seconds is None
            else debounce_seconds
        )
        self.settle_seconds = float(settle_seconds)

        self._samples: Deque[float] = deque(maxlen=self.window_size)
        self._last_output_g: Optional[float] = None
        self._baseline_g: Optional[float] = None
        self._settle_anchor_g: Optional[float] = None
        self._settle_start_ts: Optional[float] = None
        self._last_event_ts: float = 0.0
        self._lock = threading.Lock()

    def filter_sample(self, raw_weight_g: float) -> float:
        """Apply rolling median and deadband filtering to a raw weight sample."""
        with self._lock:
            self._samples.append(float(raw_weight_g))
            median_g = float(statistics.median(self._samples))
            if self._last_output_g is None or abs(median_g - self._last_output_g) >= self.deadband_g:
                self._last_output_g = round(median_g, 2)
            return self._last_output_g

    def evaluate_stable_delta(
        self, raw_weight_g: float, now: Optional[float] = None
    ) -> Optional[Dict[str, float]]:
        """Track weight settling and emit a debounced delta event when stable.

        Returns None while weight is still fluctuating, within noise tolerance,
        or within the post-event debounce window.
        """
        ts = time.monotonic() if now is None else now
        filtered_g = self.filter_sample(raw_weight_g)

        with self._lock:
            if self._baseline_g is None:
                self._baseline_g = filtered_g
                self._settle_anchor_g = filtered_g
                self._settle_start_ts = ts
                return None

            if (
                self._settle_anchor_g is None
                or abs(filtered_g - self._settle_anchor_g) > self.stability_tolerance_g
            ):
                self._settle_anchor_g = filtered_g
                self._settle_start_ts = ts
                return None

            if self._settle_start_ts is None or (ts - self._settle_start_ts) < self.settle_seconds:
                return None

            delta_g = round(filtered_g - self._baseline_g, 2)
            if abs(delta_g) < self.min_delta_g:
                return None

            if (ts - self._last_event_ts) < self.debounce_seconds:
                return None

            prev_g = self._baseline_g
            self._baseline_g = filtered_g
            self._last_event_ts = ts
            return {
                "previous_weight_g": round(prev_g, 2),
                "raw_weight_g": round(filtered_g, 2),
                "weight_delta_g": delta_g,
            }

    def reset(self, baseline_g: Optional[float] = None) -> None:
        """Clear filter buffers (e.g. after a hardware tare)."""
        with self._lock:
            self._samples.clear()
            self._last_output_g = round(baseline_g, 2) if baseline_g is not None else None
            self._baseline_g = self._last_output_g
            self._settle_anchor_g = self._last_output_g
            self._settle_start_ts = None


class WeightDeltaDetector:
    """Automatic rolling-baseline & settled weight-delta detector for SENSOR_001.

    1. Smooths incoming HX711 samples with a small moving average (`ma_window_size`).
    2. Tracks a rolling stable `baseline_g` while weight remains idle within `±stability_tolerance_g`.
    3. Waits for readings to stabilize within `±stability_tolerance_g` (default ±5.0 g)
       for `settle_seconds` (default 0.6 s) after a weight change.
    4. Emits `WEIGHT_DROP` (`delta_g <= -min_delta_g`) or `WEIGHT_PUTBACK`
       (`delta_g >= +min_delta_g`), updates `baseline_g = settled_weight`, and enforces
       a post-event cooldown (`cooldown_seconds`, default 2.0 s).
    """

    def __init__(
        self,
        sensor_id: Optional[str] = None,
        ma_window_size: Optional[int] = None,
        stability_tolerance_g: Optional[float] = None,
        settle_seconds: Optional[float] = None,
        min_delta_g: Optional[float] = None,
        cooldown_seconds: Optional[float] = None,
        min_settle_samples: int = 2,
    ):
        self.sensor_id = sensor_id or config.SHELF_SENSOR_ID
        self.ma_window_size = max(
            1, int(getattr(config, "WEIGHT_MA_WINDOW_SIZE", 3) if ma_window_size is None else ma_window_size)
        )
        self.stability_tolerance_g = float(
            config.WEIGHT_STABILITY_TOLERANCE_GRAMS
            if stability_tolerance_g is None
            else stability_tolerance_g
        )
        self.settle_seconds = float(
            getattr(config, "WEIGHT_SETTLE_SECONDS", 0.6) if settle_seconds is None else settle_seconds
        )
        self.min_delta_g = float(
            getattr(config, "MIN_DELTA_G", 45.0) if min_delta_g is None else min_delta_g
        )
        self.cooldown_seconds = float(
            getattr(config, "WEIGHT_DELTA_COOLDOWN_SECONDS", 2.0)
            if cooldown_seconds is None
            else cooldown_seconds
        )
        self.min_settle_samples = max(1, int(min_settle_samples))

        self._ma_samples: Deque[float] = deque(maxlen=self.ma_window_size)
        self._smoothed_g: Optional[float] = None
        self._baseline_g: Optional[float] = None
        self._settle_anchor_g: Optional[float] = None
        self._settle_start_ts: Optional[float] = None
        self._settle_sample_count: int = 0
        self._last_event_ts: float = -1e9
        self._last_event: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()

    def process_sample(
        self, raw_weight_g: float, now: Optional[float] = None
    ) -> Optional[Dict[str, Any]]:
        """Ingest one new HX711 reading and emit a weight-delta event if settled."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._ma_samples.append(float(raw_weight_g))
            smoothed_g = round(sum(self._ma_samples) / len(self._ma_samples), 2)
            self._smoothed_g = smoothed_g

            if (
                self._settle_anchor_g is None
                or abs(smoothed_g - self._settle_anchor_g) > self.stability_tolerance_g
            ):
                self._settle_anchor_g = smoothed_g
                self._settle_start_ts = ts
                self._settle_sample_count = 1
                return None

            self._settle_sample_count += 1
            return self._evaluate_locked(smoothed_g, ts)

    def check_settled(self, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Re-check settling timer at high frequency without duplicating MA samples."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._smoothed_g is None or self._settle_start_ts is None:
                return None
            return self._evaluate_locked(self._smoothed_g, ts)

    def _evaluate_locked(self, smoothed_g: float, ts: float) -> Optional[Dict[str, Any]]:
        if self._settle_start_ts is None or self._settle_sample_count < self.min_settle_samples:
            return None
        if (ts - self._settle_start_ts) < self.settle_seconds:
            return None

        # First stable reading after startup establishes baseline without firing an event
        if self._baseline_g is None:
            self._baseline_g = smoothed_g
            logger.info(f"[DELTA DETECTOR] Initialized {self.sensor_id} baseline_g={smoothed_g:.2f}g")
            return None

        delta_g = round(smoothed_g - self._baseline_g, 2)

        # Slow drift adaptation only while weight stays within stability tolerance of baseline
        if abs(delta_g) <= self.stability_tolerance_g:
            self._baseline_g = round(0.9 * self._baseline_g + 0.1 * smoothed_g, 2)
            return None

        if abs(delta_g) < self.min_delta_g:
            return None

        if (ts - self._last_event_ts) < self.cooldown_seconds:
            return None

        event_type = "WEIGHT_DROP" if delta_g <= -self.min_delta_g else "WEIGHT_PUTBACK"
        prev_baseline = self._baseline_g
        self._baseline_g = smoothed_g
        self._last_event_ts = ts
        self._settle_anchor_g = smoothed_g
        self._settle_start_ts = ts
        self._settle_sample_count = 1

        event = {
            "event_type": event_type,
            "sensor_id": self.sensor_id,
            "baseline_g": round(prev_baseline, 2),
            "settled_weight_g": round(smoothed_g, 2),
            "delta_g": delta_g,
            "timestamp": time.time(),
            "monotonic_ts": ts,
        }
        self._last_event = dict(event)
        logger.info(
            f"[DELTA DETECTOR] {event_type} on {self.sensor_id}: "
            f"delta={delta_g:+.2f}g (baseline {prev_baseline:.2f}g -> {smoothed_g:.2f}g)"
        )
        return event

    def reset(self, baseline_g: Optional[float] = None) -> None:
        """Reset moving average and settling state (e.g. after Tare)."""
        with self._lock:
            self._ma_samples.clear()
            if baseline_g is not None:
                val = round(float(baseline_g), 2)
                self._smoothed_g = val
                self._baseline_g = val
                self._settle_anchor_g = val
                self._settle_start_ts = time.monotonic()
                self._settle_sample_count = 1
            else:
                self._smoothed_g = None
                self._baseline_g = None
                self._settle_anchor_g = None
                self._settle_start_ts = None
                self._settle_sample_count = 0

    def get_state(self) -> Dict[str, Any]:
        """Return detector telemetry snapshot for dashboard diagnostics."""
        with self._lock:
            delta_now = (
                round(self._smoothed_g - self._baseline_g, 2)
                if self._smoothed_g is not None and self._baseline_g is not None
                else None
            )
            return {
                "sensor_id": self.sensor_id,
                "baseline_g": self._baseline_g,
                "smoothed_g": self._smoothed_g,
                "delta_from_baseline_g": delta_now,
                "min_delta_g": self.min_delta_g,
                "stability_tolerance_g": self.stability_tolerance_g,
                "settle_seconds": self.settle_seconds,
                "cooldown_seconds": self.cooldown_seconds,
                "last_event": dict(self._last_event) if self._last_event else None,
            }


class WeightSensorProvider(ABC):
    """Abstract base class for weight sensor hardware providers."""

    @abstractmethod
    def get_weight(self, sensor_id: str) -> Optional[float]:
        """Read current weight in grams from a sensor."""
        ...

    @abstractmethod
    def is_available(self, sensor_id: str) -> bool:
        """Check if a sensor is connected and operational."""
        ...

    @abstractmethod
    def calibrate(self, sensor_id: str, known_weight_g: float) -> bool:
        """Calibrate a sensor using a known reference weight."""
        ...

    def tare(self, sensor_id: Optional[str] = None) -> bool:
        """Tare/zero the weight sensor (optional hardware command)."""
        return False

    def get_connection_info(self, sensor_id: str) -> Dict[str, Any]:
        """Return connectivity metadata for dashboard status display."""
        available = self.is_available(sensor_id)
        return {
            "sensor_id": sensor_id,
            "connected": available,
            "mode": "ESP32 LIVE" if available else "SIMULATION",
            "port": None,
        }


class MockWeightSensorProvider(WeightSensorProvider):
    """Development/test weight sensor that stores programmatic weight values.

    This provider does NOT generate automatic weight changes.
    It only responds to explicitly set values from the dev/test API.
    """

    def __init__(self):
        self._weights: Dict[str, float] = {}
        self._lock = threading.Lock()

    def get_weight(self, sensor_id: str) -> Optional[float]:
        """Return the last programmatically set weight for this sensor."""
        with self._lock:
            return self._weights.get(sensor_id)

    def set_weight(self, sensor_id: str, weight_g: float):
        """Programmatically set weight (for dev/test use only)."""
        with self._lock:
            self._weights[sensor_id] = weight_g
            logger.info(f"[MOCK SENSOR] Set {sensor_id} = {weight_g}g")

    def is_available(self, sensor_id: str) -> bool:
        """Mock sensors are always available for simulation."""
        return True

    def calibrate(self, sensor_id: str, known_weight_g: float) -> bool:
        """Mock calibration always succeeds."""
        logger.info(f"[MOCK SENSOR] Calibrated {sensor_id} at {known_weight_g}g")
        return True

    def tare(self, sensor_id: Optional[str] = None) -> bool:
        """Reset simulated weight to 0.0g."""
        sid = sensor_id or config.SHELF_SENSOR_ID
        with self._lock:
            self._weights[sid] = 0.0
        logger.info(f"[MOCK SENSOR] Tared {sid} to 0.0g")
        return True

    def get_connection_info(self, sensor_id: str) -> Dict[str, Any]:
        return {
            "sensor_id": sensor_id,
            "connected": False,
            "mode": "SIMULATION",
            "port": None,
        }


def HX711WeightSensorProvider(
    port: Optional[str] = None,
    baudrate: Optional[int] = None,
    sensor_id: Optional[str] = None,
) -> WeightSensorProvider:
    """Create the live USB-Serial ESP32 HX711 weight sensor provider."""
    from services.hardware_hx711_service import SerialHX711Provider

    return SerialHX711Provider(
        port=port or config.ESP32_SERIAL_PORT,
        baudrate=baudrate or config.HARDWARE_SERIAL_BAUDRATE,
        default_sensor_id=sensor_id or config.SHELF_SENSOR_ID,
    )


# Module-level singleton
_provider: Optional[WeightSensorProvider] = None
_provider_lock = threading.Lock()


def is_test_runner_process(flask_app: Any = None) -> bool:
    """Return True only when running inside an automated test runner.

    Avoids false positives from transitive imports (e.g., numpy/scipy/torch
    importing `unittest` into sys.modules during normal Flask app startup).
    """
    if flask_app is not None and getattr(flask_app, "config", None) and flask_app.config.get("TESTING"):
        return True
    if os.environ.get("SHOPFLOW_TESTING") == "1" or os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    if "_pytest" in sys.modules or "pytest" in sys.modules:
        return True
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        if getattr(main_mod, "__package__", None) == "unittest":
            return True
        main_file = os.path.basename(getattr(main_mod, "__file__", "") or "").lower()
        if main_file.startswith("test_") or main_file.endswith("_test.py"):
            return True
    argv0 = os.path.basename(sys.argv[0] or "").lower() if sys.argv else ""
    if "pytest" in argv0:
        return True
    return False


def get_sensor_provider() -> WeightSensorProvider:
    """Return the active sensor provider singleton.

    Uses live ESP32 serial HX711 provider when ENABLE_HARDWARE_WEIGHT_SENSOR is enabled
    (outside unit test runs), printing explicit startup connection status/error.
    """
    global _provider
    with _provider_lock:
        if _provider is None:
            is_test = is_test_runner_process()
            if config.ENABLE_HARDWARE_WEIGHT_SENSOR and not is_test:
                try:
                    provider = HX711WeightSensorProvider()
                    _provider = provider
                    if hasattr(provider, "wait_for_startup"):
                        status = provider.wait_for_startup(timeout=6.5)
                        if status.get("connected"):
                            msg = (
                                f"[ESP32 SERIAL] CONNECTED on {status.get('port')} @ "
                                f"{config.HARDWARE_SERIAL_BAUDRATE} baud — Mode: ESP32 LIVE "
                                f"(sensor={config.SHELF_SENSOR_ID}, initial={status.get('weight_g')}g)"
                            )
                            print(msg, flush=True)
                            logger.info(msg)
                        else:
                            err = status.get("error") or "No telemetry received from ESP32"
                            msg = (
                                f"[ESP32 SERIAL] CONNECTION FAILED on {config.ESP32_SERIAL_PORT} @ "
                                f"{config.HARDWARE_SERIAL_BAUDRATE} baud: {err}. "
                                f"Dashboard in SIMULATION until ESP32 connects (retrying in background)."
                            )
                            print(msg, flush=True)
                            logger.error(msg)
                    else:
                        logger.info(
                            f"[SENSOR] Initialized ESP32 SerialHX711Provider "
                            f"(port={config.ESP32_SERIAL_PORT}, baud={config.HARDWARE_SERIAL_BAUDRATE}, "
                            f"sensor={config.SHELF_SENSOR_ID})"
                        )
                except Exception as exc:
                    msg = (
                        f"[ESP32 SERIAL] INITIALIZATION ERROR ({type(exc).__name__}: {exc}) on "
                        f"{config.ESP32_SERIAL_PORT}; falling back to MockWeightSensorProvider (SIMULATION)."
                    )
                    print(msg, flush=True)
                    logger.error(msg)
                    _provider = MockWeightSensorProvider()
            else:
                _provider = MockWeightSensorProvider()
                logger.info("[SENSOR] Using MockWeightSensorProvider (SIMULATION mode)")
        return _provider


def set_sensor_provider(provider: WeightSensorProvider):
    """Replace the active sensor provider (for hardware integration)."""
    global _provider
    with _provider_lock:
        _provider = provider
        logger.info(f"[SENSOR] Sensor provider set to {type(provider).__name__}")
