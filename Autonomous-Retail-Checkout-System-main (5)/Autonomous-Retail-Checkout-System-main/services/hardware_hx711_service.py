"""Production hardware drivers for HX711 load cell weight sensors.

Supports two physical deployment topologies:
1. SerialHX711Provider: Communicates via USB/UART with a microcontroller (ESP32/RP2040/Arduino)
   running the HX711 firmware. Ideal for PC, Industrial Edge Gateways, and NVIDIA Jetson.
2. DirectGPIOHX711Provider: Direct bit-banging of DOUT/SCK pins for Single Board Computers
   (Raspberry Pi, Jetson GPIO).
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import config
from services.weight_sensor_service import (
    WeightSensorProvider,
    WeightStabilityFilter,
    parse_serial_weight_line,
)

logger = logging.getLogger("HX711Hardware")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

CALIBRATION_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sensor_calibration.json")


# ============================================================================
# Calibration Storage Helpers
# ============================================================================

def load_calibration_params(sensor_id: str) -> Dict[str, float]:
    """Load calibration offset and scale factor from disk."""
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, "r") as f:
                data = json.load(f)
                return data.get(sensor_id, {"zero_offset": 0.0, "scale_factor": 1.0})
        except Exception as e:
            logger.warning(f"[CALIB] Failed to read {CALIBRATION_FILE}: {e}")
    return {"zero_offset": 0.0, "scale_factor": 1.0}


def save_calibration_params(sensor_id: str, zero_offset: float, scale_factor: float) -> bool:
    """Persist calibration parameters to disk."""
    data = {}
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}
    data[sensor_id] = {
        "zero_offset": round(zero_offset, 4),
        "scale_factor": round(scale_factor, 6),
        "updated_at": time.time(),
    }
    try:
        with open(CALIBRATION_FILE, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"[CALIB] Saved calibration for {sensor_id}: offset={zero_offset}, scale={scale_factor}")
        return True
    except Exception as e:
        logger.error(f"[CALIB] Failed to write {CALIBRATION_FILE}: {e}")
        return False


# ============================================================================
# Topology 1: Serial / USB Microcontroller Bridge
# ============================================================================

class SerialHX711Provider(WeightSensorProvider):
    """High-performance non-blocking USB/Serial driver for HX711 microcontrollers."""

    def __init__(
        self,
        port: str = "COM7",
        baudrate: int = 115200,
        default_sensor_id: str = "SENSOR_001",
        timeout: float = 1.0,
    ):
        self.port = port
        self.baudrate = baudrate
        self.sensor_id = default_sensor_id
        self.timeout = timeout

        # Calibration parameters
        calib = load_calibration_params(self.sensor_id)
        self._has_saved_calib: bool = (
            os.path.exists(CALIBRATION_FILE)
            and "scale_factor" in calib
            and abs(float(calib.get("scale_factor", 1.0))) > 1.01
        )
        self.zero_offset: float = float(calib.get("zero_offset", 0.0))
        self.scale_factor: float = float(calib.get("scale_factor", 1.0))
        self._saved_scale_factor: float = self.scale_factor

        # In-memory latest state
        self._current_weight_g: float = 0.0
        self._raw_weight_g: float = 0.0
        self._raw_adc: int = 0
        self._last_sample_time: float = 0.0
        self._sample_seq: int = 0
        self._is_connected: bool = False
        self._sensor_fault: Optional[str] = None
        self._active_port: Optional[str] = None
        self._last_error: Optional[str] = None
        self._lock = threading.Lock()
        self._serial_write_lock = threading.Lock()
        self._tare_ack_event = threading.Event()
        self._tare_ok: bool = False
        self._calib_ack_event = threading.Event()
        self._calib_ok: bool = False
        self._startup_event = threading.Event()
        self._stability_filter = WeightStabilityFilter(window_size=3, deadband_g=0.2)

        # Serial worker thread
        self._stop_event = threading.Event()
        self._serial_handle = None
        self._worker_thread: Optional[threading.Thread] = None

        self._start_worker()

    def _find_serial_port(self) -> Optional[str]:
        """Resolve configured ESP32 port (default COM7) with optional CP210x/CH340 fallback."""
        requested = (self.port or "COM7").strip()
        usb_keywords = (
            "cp210", "ch340", "ch341", "ftdi", "usb serial", "usb-serial",
            "uart", "esp32", "espressif", "silicon labs", "wch", "arduino", "usb jtag",
        )
        try:
            import serial.tools.list_ports  # type: ignore

            ports = list(serial.tools.list_ports.comports())
            available_devices = {p.device.upper(): p for p in ports}

            if requested.upper() != "AUTO":
                if requested.upper() in available_devices:
                    return available_devices[requested.upper()].device
                if not getattr(config, "ESP32_SERIAL_AUTO_FALLBACK", True):
                    logger.warning(
                        f"[SERIAL] Configured ESP32 port {requested} not found; auto-fallback disabled."
                    )
                    with self._lock:
                        self._last_error = f"{requested} not found"
                    return None
                logger.warning(
                    f"[SERIAL] Configured port {requested} not found; scanning for CP210x/CH340 fallback..."
                )

            for p in ports:
                desc = (p.description or "").lower()
                hwid = (p.hwid or "").lower()
                if "bluetooth" in desc or "communications port" in desc:
                    continue
                if any(x in desc or x in hwid for x in usb_keywords):
                    logger.info(
                        f"[SERIAL] Auto-detected load cell microcontroller on {p.device} ({p.description})"
                    )
                    return p.device

            for p in ports:
                desc = (p.description or "").lower()
                hwid = (p.hwid or "").lower()
                if "bluetooth" in desc or "communications port" in desc:
                    continue
                if "usb" in hwid or "usb" in desc:
                    logger.info(f"[SERIAL] Using USB serial port: {p.device} ({p.description})")
                    return p.device

            with self._lock:
                self._last_error = f"{requested} not found (no CP210x/CH340 USB-UART detected)"
            logger.warning(
                f"[SERIAL] {self._last_error}. Available ports: {[p.device for p in ports]}"
            )
            return None
        except ImportError:
            # Handled explicitly in _serial_reader_loop
            return requested if requested.upper() != "AUTO" else None
        except Exception as e:
            logger.warning(f"[SERIAL] Port discovery error: {e}")
            return requested if requested.upper() != "AUTO" else None

    def _start_worker(self) -> None:
        """Launch background reader thread."""
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._serial_reader_loop, daemon=True)
        self._worker_thread.start()

    def wait_for_startup(self, timeout: float = 6.5) -> Dict[str, Any]:
        """Wait for initial serial open + first live weight sample (or immediate failure)."""
        self._startup_event.wait(timeout=timeout)
        with self._lock:
            connected = self._is_connected and self._sample_seq > 0
            if not connected and not self._last_error and self._is_connected:
                self._last_error = (
                    f"Opened {self._active_port} @ {self.baudrate} baud, waiting for first weight reading"
                )
            return {
                "connected": connected,
                "port": self._active_port or self.port,
                "weight_g": self._current_weight_g if connected else None,
                "error": None if connected else self._last_error,
            }

    def _serial_reader_loop(self) -> None:
        """Continuously read, parse, and filter weight packets from serial port."""
        try:
            import serial  # type: ignore
        except ImportError:
            msg = "pyserial is not installed; install pyserial>=3.5 to enable COM7 ESP32 LIVE mode"
            logger.error(f"[SERIAL] {msg}. Staying in SIMULATION mode.")
            with self._lock:
                self._last_error = "pyserial missing"
            self._startup_event.set()
            return

        logged_live = False
        while not self._stop_event.is_set():
            target_port = self._find_serial_port()
            if not target_port:
                self._startup_event.set()
                time.sleep(2.0)
                continue

            try:
                logger.info(f"[SERIAL] Opening {target_port} at {self.baudrate} baud...")
                with serial.Serial(target_port, self.baudrate, timeout=self.timeout) as ser:
                    with self._lock:
                        self._serial_handle = ser
                        self._is_connected = True
                        self._sensor_fault = None
                        self._active_port = target_port
                        self._last_error = None
                    logged_live = False
                    # Flush startup boot messages
                    ser.reset_input_buffer()

                    # Sync saved calibration factor to ESP32 on connect if explicitly calibrated
                    if self._has_saved_calib and abs(self._saved_scale_factor) >= 0.01:
                        try:
                            with self._serial_write_lock:
                                ser.write(f"SETSCALE:{self._saved_scale_factor:.6f}\n".encode("ascii"))
                                ser.flush()
                            logger.info(
                                f"[SERIAL CALIB] Synced saved scale_factor={self._saved_scale_factor:.6f} to {target_port}"
                            )
                        except Exception as sync_exc:
                            logger.warning(f"[SERIAL CALIB] Failed to sync scale_factor: {sync_exc}")

                    while not self._stop_event.is_set():
                        raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
                        if not raw_line:
                            continue

                        parsed = parse_serial_weight_line(
                            raw_line,
                            zero_offset=self.zero_offset,
                            scale_factor=self.scale_factor,
                        )
                        if parsed is None:
                            continue

                        evt = parsed.get("event")
                        if evt == "TARE_OK":
                            if parsed.get("zero_offset") is not None:
                                self.zero_offset = float(parsed["zero_offset"])
                            if parsed.get("scale_factor") is not None:
                                sf = float(parsed["scale_factor"])
                                if self._has_saved_calib and abs(self._saved_scale_factor) >= 0.01:
                                    # Boot TARE_OK reports firmware default 420.0 before SETSCALE takes effect;
                                    # keep our saved calibration factor and re-sync if ESP32 still differs.
                                    self.scale_factor = self._saved_scale_factor
                                    if abs(sf - self._saved_scale_factor) > 0.05:
                                        try:
                                            with self._serial_write_lock:
                                                ser.write(f"SETSCALE:{self._saved_scale_factor:.6f}\n".encode("ascii"))
                                                ser.flush()
                                            logger.info(
                                                f"[SERIAL CALIB] Re-synced SETSCALE:{self._saved_scale_factor:.6f} "
                                                f"after boot TARE_OK (firmware had {sf:.2f})"
                                            )
                                        except Exception as resync_exc:
                                            logger.warning(f"[SERIAL CALIB] Post-tare SETSCALE failed: {resync_exc}")
                                elif abs(sf) >= 0.01:
                                    self.scale_factor = sf
                            # Discard any stale pre-tare packets sitting in the OS buffer
                            try:
                                ser.reset_input_buffer()
                            except Exception:
                                pass
                            self._stability_filter.reset(0.0)
                            with self._lock:
                                self._current_weight_g = 0.0
                                self._raw_weight_g = 0.0
                                self._sensor_fault = None
                                self._last_error = None
                                self._last_sample_time = time.monotonic()
                                self._sample_seq += 1
                                self._tare_ok = True
                            self._tare_ack_event.set()
                            self._startup_event.set()
                            logger.info(
                                f"[SERIAL TARE] ESP32 TARE_OK acknowledged on {target_port} "
                                f"(zero_offset={self.zero_offset})"
                            )
                            continue

                        if evt == "TARE_FAIL":
                            reason = parsed.get("reason", "unknown")
                            with self._lock:
                                self._tare_ok = False
                                self._sensor_fault = f"TARE_FAIL: {reason}"
                                self._last_error = self._sensor_fault
                            self._tare_ack_event.set()
                            logger.error(f"[SERIAL TARE] ESP32 TARE_FAIL on {target_port}: {reason}")
                            continue

                        if evt == "CALIB_OK":
                            if parsed.get("scale_factor") is not None:
                                sf = float(parsed["scale_factor"])
                                if abs(sf) >= 0.01:
                                    self.scale_factor = sf
                            if parsed.get("zero_offset") is not None:
                                self.zero_offset = float(parsed["zero_offset"])
                            with self._lock:
                                self._calib_ok = True
                                self._sensor_fault = None
                            self._calib_ack_event.set()
                            logger.info(
                                f"[SERIAL CALIB] ESP32 CALIB_OK acknowledged (scale_factor={self.scale_factor})"
                            )
                            continue

                        if evt == "CALIB_FAIL":
                            reason = parsed.get("reason", "unknown")
                            with self._lock:
                                self._calib_ok = False
                                self._last_error = f"CALIB_FAIL: {reason}"
                            self._calib_ack_event.set()
                            logger.error(f"[SERIAL CALIB] ESP32 CALIB_FAIL: {reason}")
                            continue

                        if evt in ("HX711_TIMEOUT", "HX711_FAULT"):
                            with self._lock:
                                self._sensor_fault = f"{evt} (consecutive={parsed.get('consecutive', '?')})"
                                self._last_error = self._sensor_fault
                            logger.warning(
                                f"[SERIAL HEALTH] {self._sensor_fault} on {target_port} — "
                                f"check HX711 DT/SCK wiring and power"
                            )
                            continue

                        if evt in ("STATUS", "PONG"):
                            continue

                        sample_weight_g = parsed.get("weight_g")
                        raw_val = int(parsed.get("raw", 0))
                        if sample_weight_g is not None and math.isfinite(float(sample_weight_g)):
                            filtered_weight_g = self._stability_filter.filter_sample(float(sample_weight_g))
                            with self._lock:
                                self._raw_adc = raw_val
                                self._raw_weight_g = float(sample_weight_g)
                                self._current_weight_g = filtered_weight_g
                                self._sensor_fault = None
                                self._last_error = None
                                self._last_sample_time = time.monotonic()
                                self._sample_seq += 1
                            self._startup_event.set()
                            if not logged_live:
                                logged_live = True
                                logger.info(
                                    f"[SERIAL] ESP32 LIVE connected on {target_port} @ {self.baudrate} baud "
                                    f"(sensor={self.sensor_id}, weight={filtered_weight_g:.1f}g)"
                                )

            except Exception as e:
                err_str = str(e)
                if "Access is denied" in err_str or "PermissionError" in err_str:
                    friendly_err = f"{target_port} busy (close Web Serial / Serial Monitor)"
                    logger.error(
                        f"[SERIAL] Port {target_port} busy / PermissionError ({err_str}) — "
                        f"staying in SIMULATION until released."
                    )
                elif "FileNotFoundError" in err_str or "cannot find the file" in err_str.lower():
                    friendly_err = f"{target_port} not found"
                    logger.error(
                        f"[SERIAL] Port {target_port} not found ({err_str}) — staying in SIMULATION."
                    )
                else:
                    friendly_err = f"{target_port}: {err_str}"
                    logger.warning(f"[SERIAL] Connection error on {target_port}: {e}. Retrying in 2s...")
                with self._lock:
                    self._is_connected = False
                    self._serial_handle = None
                    self._active_port = None
                    self._last_error = friendly_err
                self._startup_event.set()
                time.sleep(2.0)

    # --- WeightSensorProvider Interface ---

    def _matches_sensor(self, sensor_id: str) -> bool:
        return sensor_id in (self.sensor_id, "SENSOR_001", "SHELF_01")

    def get_weight(self, sensor_id: str) -> Optional[float]:
        """Return the latest filtered weight in grams."""
        if not self._matches_sensor(sensor_id):
            return None
        with self._lock:
            if not self._is_connected or self._sample_seq == 0 or (time.monotonic() - self._last_sample_time > 5.0):
                return None
            return self._current_weight_g

    def get_latest_sample(self, sensor_id: str) -> Tuple[Optional[float], int, float]:
        """Return (filtered_weight_g, sample_seq, sample_monotonic_ts) for delta detection."""
        if not self._matches_sensor(sensor_id):
            return None, 0, 0.0
        with self._lock:
            if (
                not self._is_connected
                or self._sensor_fault is not None
                or self._sample_seq == 0
                or (time.monotonic() - self._last_sample_time > 5.0)
            ):
                return None, self._sample_seq, self._last_sample_time
            return self._current_weight_g, self._sample_seq, self._last_sample_time

    def is_available(self, sensor_id: str) -> bool:
        """Return whether physical serial port is connected and streaming healthy samples."""
        if not self._matches_sensor(sensor_id):
            return False
        with self._lock:
            return (
                self._is_connected
                and self._sensor_fault is None
                and self._sample_seq > 0
                and (time.monotonic() - self._last_sample_time <= 5.0)
            )

    def get_connection_info(self, sensor_id: str) -> Dict[str, Any]:
        """Return live ESP32 serial connection status for dashboard display."""
        available = self.is_available(sensor_id)
        with self._lock:
            port = self._active_port
            err = self._sensor_fault if self._sensor_fault else (None if available else self._last_error)
            seq = self._sample_seq
            raw_adc = self._raw_adc
            raw_g = self._raw_weight_g
        return {
            "sensor_id": sensor_id,
            "connected": available,
            "mode": "ESP32 LIVE" if available else "SIMULATION",
            "port": port,
            "baudrate": self.baudrate,
            "sample_seq": seq,
            "raw_adc": raw_adc if available else None,
            "raw_weight_g": round(raw_g, 2) if available else None,
            "sensor_fault": self._sensor_fault,
            "error": err,
        }

    def tare(self, sensor_id: Optional[str] = None) -> bool:
        """Send TARE\\n command to ESP32 over serial and reset local stability filter."""
        with self._lock:
            connected = self._is_connected
            ser = self._serial_handle
            raw_adc = self._raw_adc

        if not connected or ser is None:
            logger.warning("[SERIAL TARE] Cannot tare: ESP32 sensor not connected.")
            return False

        self._tare_ack_event.clear()
        with self._lock:
            self._tare_ok = False
        try:
            with self._serial_write_lock:
                ser.write(b"TARE\n")
                ser.flush()
            logger.info(f"[SERIAL TARE] Sent TARE\\n command to ESP32 for {sensor_id or self.sensor_id}")
        except Exception as exc:
            logger.error(f"[SERIAL TARE] Failed to write TARE\\n to serial: {exc}")
            return False

        # Wait briefly for firmware TARE_OK / TARE_FAIL acknowledgement (20 HX711 samples)
        acked = self._tare_ack_event.wait(timeout=3.5)
        with self._lock:
            tare_ok = self._tare_ok
        if acked and not tare_ok:
            return False
        self._stability_filter.reset(0.0)
        with self._lock:
            self._current_weight_g = 0.0
            self._raw_weight_g = 0.0
            if not acked:
                self.zero_offset = float(raw_adc)
        save_calibration_params(sensor_id or self.sensor_id, self.zero_offset, self.scale_factor)
        return True

    def calibrate(self, sensor_id: str, known_weight_g: float) -> bool:
        """Two-point calibration synced to both ESP32 firmware and sensor_calibration.json."""
        if not math.isfinite(known_weight_g) or known_weight_g <= 0:
            logger.error("[CALIB] Known reference weight must be greater than 0g.")
            return False

        with self._lock:
            connected = self._is_connected
            ser = self._serial_handle
            raw_adc = self._raw_adc

        if not connected or ser is None:
            logger.error("[CALIB] Sensor not connected.")
            return False

        self._calib_ack_event.clear()
        with self._lock:
            self._calib_ok = False
        try:
            with self._serial_write_lock:
                ser.write(f"CALIB:{known_weight_g:.4f}\n".encode("ascii"))
                ser.flush()
            logger.info(f"[CALIB] Sent CALIB:{known_weight_g:.2f} to ESP32 for {sensor_id}")
        except Exception as exc:
            logger.error(f"[CALIB] Failed to send CALIB command: {exc}")
            return False

        acked = self._calib_ack_event.wait(timeout=4.0)
        with self._lock:
            calib_ok = self._calib_ok

        if acked:
            if not calib_ok:
                return False
            self._has_saved_calib = True
            save_calibration_params(sensor_id, self.zero_offset, self.scale_factor)
            return True

        # Fallback for legacy firmware without CALIB_OK ack
        raw_diff = raw_adc - self.zero_offset
        if abs(raw_diff) < 50:
            logger.error(f"[CALIB] Raw delta too small ({raw_diff}). Ensure weight is placed on shelf.")
            return False

        self.scale_factor = raw_diff / known_weight_g
        self._has_saved_calib = True
        save_calibration_params(sensor_id, self.zero_offset, self.scale_factor)
        logger.info(
            f"[CALIB] Calibrated {sensor_id}: scale_factor={self.scale_factor:.4f} "
            f"for known_weight={known_weight_g}g"
        )
        return True

    def close(self) -> None:
        """Stop worker thread and close serial handle."""
        self._stop_event.set()
        if self._worker_thread:
            self._worker_thread.join(timeout=1.0)
        logger.info("[SERIAL] Driver closed.")


# ============================================================================
# Topology 2: Direct SBC GPIO Bit-Banging Driver (Raspberry Pi / Jetson)
# ============================================================================

class DirectGPIOHX711Provider(WeightSensorProvider):
    """Direct GPIO bit-banging driver for Raspberry Pi / Jetson GPIO headers.

    Reads 24-bit two's complement data from HX711 DOUT pin clocked by PD_SCK.
    """

    def __init__(
        self,
        dout_pin: int = 5,
        sck_pin: int = 6,
        sensor_id: str = "SHELF_01",
        gain: int = 128,
    ):
        self.dout_pin = dout_pin
        self.sck_pin = sck_pin
        self.sensor_id = sensor_id
        self.gain = gain  # 128 (Channel A, 25 pulses), 64 (Channel A, 27 pulses), 32 (Channel B, 26 pulses)
        self.gain_pulses = 1 if gain == 128 else (2 if gain == 32 else 3)

        calib = load_calibration_params(self.sensor_id)
        self.zero_offset: float = calib.get("zero_offset", 0.0)
        self.scale_factor: float = calib.get("scale_factor", 1.0)

        self._gpio = None
        self._init_gpio()

    def _init_gpio(self) -> None:
        """Import and configure platform GPIO library."""
        try:
            import RPi.GPIO as GPIO  # type: ignore

            self._gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.dout_pin, GPIO.IN)
            GPIO.setup(self.sck_pin, GPIO.OUT)
            GPIO.output(self.sck_pin, False)
            logger.info(f"[GPIO] Initialized HX711 on DOUT={self.dout_pin}, SCK={self.sck_pin}")
        except ImportError:
            logger.warning("[GPIO] RPi.GPIO not installed. DirectGPIOHX711Provider operating in mock mode.")

    def _read_raw(self) -> Optional[int]:
        """Execute 24-clock cycle read sequence according to HX711 datasheet."""
        if not self._gpio:
            return None

        GPIO = self._gpio
        # Wait until DOUT goes LOW (data ready)
        start_t = time.monotonic()
        while GPIO.input(self.dout_pin) == 1:
            if time.monotonic() - start_t > 0.15:  # 150ms timeout
                return None
            time.sleep(0.0001)

        raw_count = 0
        # Clock in 24 bits (MSB first)
        for _ in range(24):
            GPIO.output(self.sck_pin, True)
            raw_count = (raw_count << 1) | GPIO.input(self.dout_pin)
            GPIO.output(self.sck_pin, False)

        # Additional pulses to set gain for next reading
        for _ in range(self.gain_pulses):
            GPIO.output(self.sck_pin, True)
            GPIO.output(self.sck_pin, False)

        # Convert 24-bit 2's complement to signed 32-bit integer
        if raw_count & 0x800000:
            raw_count -= 0x1000000

        return raw_count

    def get_weight(self, sensor_id: str) -> Optional[float]:
        if abs(self.scale_factor) < 1e-6:
            return None
        raw_val = self._read_raw()
        if raw_val is None:
            return None
        return (raw_val - self.zero_offset) / self.scale_factor

    def get_latest_sample(self, sensor_id: str) -> Tuple[Optional[float], int, float]:
        w = self.get_weight(sensor_id)
        if w is None:
            return None, 0, 0.0
        now_ts = time.monotonic()
        seq = getattr(self, "_sample_seq", 0) + 1
        self._sample_seq = seq
        return w, seq, now_ts

    def is_available(self, sensor_id: str) -> bool:
        return self._gpio is not None

    def tare(self, sensor_id: Optional[str] = None) -> bool:
        readings = [self._read_raw() for _ in range(10)]
        valid = [r for r in readings if r is not None]
        if not valid:
            return False
        self.zero_offset = sum(valid) / len(valid)
        save_calibration_params(sensor_id or self.sensor_id, self.zero_offset, self.scale_factor)
        return True

    def calibrate(self, sensor_id: str, known_weight_g: float) -> bool:
        readings = [self._read_raw() for _ in range(10)]
        valid = [r for r in readings if r is not None]
        if not valid:
            return False
        avg_raw = sum(valid) / len(valid)
        raw_diff = avg_raw - self.zero_offset
        self.scale_factor = raw_diff / known_weight_g
        save_calibration_params(sensor_id, self.zero_offset, self.scale_factor)
        return True
