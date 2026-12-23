"""Interactive CLI calibration utility for physical retail shelf load cells.

Performs a 2-point linear calibration (Zero Offset + Scale Factor) synced to
both the ESP32 HX711 firmware and sensor_calibration.json.
"""

import sys
import time
from services.hardware_hx711_service import (
    SerialHX711Provider,
    save_calibration_params,
)


def _collect_fresh_raw_samples(driver: SerialHX711Provider, count: int = 10, timeout_s: float = 12.0):
    """Collect `count` distinct raw ADC samples by waiting for `_sample_seq` updates."""
    samples = []
    last_seq = driver._sample_seq
    deadline = time.monotonic() + timeout_s
    while len(samples) < count and time.monotonic() < deadline:
        with driver._lock:
            seq = driver._sample_seq
            raw_adc = driver._raw_adc
        if seq != last_seq and raw_adc != 0:
            last_seq = seq
            samples.append(raw_adc)
        time.sleep(0.02)
    return samples


def run_calibration(sensor_id: str = "SENSOR_001", port: str = "AUTO"):
    print("=" * 65)
    print(f"   Smart Shelf Load Cell Calibration Utility: {sensor_id}")
    print("=" * 65)
    print(f"Connecting to hardware on port={port}...")

    driver = SerialHX711Provider(port=port, default_sensor_id=sensor_id)

    for _ in range(30):
        if driver.is_available(sensor_id):
            break
        time.sleep(0.25)
    if not driver.is_available(sensor_id):
        print(f"\n[!] Error: No healthy streaming sensor found on port {port}.")
        print("    Ensure the ESP32 / Arduino is plugged in via USB and baudrate is 115200.")
        driver.close()
        sys.exit(1)

    print("\n[+] Sensor connected successfully!")

    # Step 1: Tare (Zero Offset)
    print("\n--- STEP 1: ZERO TARE ---")
    print("Please ENSURE THE SHELF IS COMPLETELY EMPTY (no items, no hands).")
    input("Press ENTER when shelf is empty to capture zero baseline...")

    print("Sending TARE to ESP32 and collecting 10 fresh samples...")
    driver.tare(sensor_id)
    samples = _collect_fresh_raw_samples(driver, count=10)
    if not samples:
        print("\n[!] Error: Timed out waiting for fresh HX711 samples during tare.")
        driver.close()
        sys.exit(1)

    zero_offset = sum(samples) / len(samples)
    driver.zero_offset = zero_offset
    print(f"-> Captured Zero Offset = {zero_offset:.1f} ADC counts ({len(samples)} samples)")

    # Step 2: Reference Weight
    print("\n--- STEP 2: KNOWN WEIGHT CALIBRATION ---")
    while True:
        try:
            wt_input = input("Enter the exact weight of your calibration object in grams (e.g. 250): ").strip()
            known_weight_g = float(wt_input)
            if known_weight_g > 0:
                break
            print("Weight must be greater than 0.")
        except ValueError:
            print("Please enter a valid numeric value.")

    print(f"\nPlace the {known_weight_g}g reference weight in the center of the shelf.")
    input("Press ENTER once placed and vibrations have settled...")

    print("Calibrating ESP32 firmware and collecting 10 fresh samples...")
    loaded_samples = _collect_fresh_raw_samples(driver, count=10)
    if not loaded_samples:
        print("\n[!] Error: Timed out waiting for fresh HX711 samples under load.")
        driver.close()
        sys.exit(1)

    loaded_raw = sum(loaded_samples) / len(loaded_samples)
    raw_delta = loaded_raw - zero_offset

    if abs(raw_delta) < 50:
        print(f"\n[!] Warning: Raw delta is very small ({raw_delta:.1f}). Check wiring or load cell polarity.")
        driver.close()
        sys.exit(1)

    # Sync firmware directly if supported
    ok = driver.calibrate(sensor_id, known_weight_g)
    if ok:
        scale_factor = driver.scale_factor
    else:
        scale_factor = raw_delta / known_weight_g
        driver.scale_factor = scale_factor
        save_calibration_params(sensor_id, zero_offset, scale_factor)

    print(f"-> Loaded Raw Count: {loaded_raw:.1f}")
    print(f"-> Raw Delta:        {raw_delta:.1f}")
    print(f"-> Scale Factor:     {scale_factor:.4f} counts/gram")

    # Step 3: Verification
    print("\n--- STEP 3: LIVE VERIFICATION ---")
    print(f"Live readings for 5 seconds (Target: ~{known_weight_g:.1f}g):")
    for _ in range(10):
        time.sleep(0.5)
        if driver.is_available(sensor_id):
            measured_g = driver.get_weight(sensor_id)
            if measured_g is not None:
                err = measured_g - known_weight_g
                print(f"   Measured: {measured_g:7.2f}g | Error: {err:+6.2f}g")

    print("\n[+] Calibration successfully saved to sensor_calibration.json!")
    print("[+] To bake this into firmware_hx711_esp32.ino, update CALIBRATION_FACTOR to:")
    print(f"    #define CALIBRATION_FACTOR {scale_factor:.2f}f")
    driver.close()


if __name__ == "__main__":
    sensor_name = sys.argv[1] if len(sys.argv) > 1 else "SENSOR_001"
    port_arg = sys.argv[2] if len(sys.argv) > 2 else "AUTO"
    run_calibration(sensor_name, port_arg)
