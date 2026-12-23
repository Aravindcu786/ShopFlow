/*
  Autonomous Retail Smart Shelf - Production HX711 Firmware
  Target: ESP32 / Arduino / RP2040 / STM32

  Improvements:
  1. Interrupt-safe 24-bit HX711 bit-banging (prevents SCK > 60us power-down glitches on ESP32).
  2. Non-blocking loop() readiness check (no stall or "HX711 not ready!" spam).
  3. 5-sample sliding median filter streaming cleanly at ~10 Hz (fusion-ready).
  4. Never emits fake 0.00g on HX711 timeout or ADC rail saturation — emits HX711_TIMEOUT / HX711_FAULT.
  5. Non-blocking line-buffered serial command parser:
     - "TARE" / "t"        -> Quick 5-sample tare after readiness check, replies TARE_OK / TARE_FAIL
     - "CALIB:<grams>"     -> Two-point calibration with reference weight, applies scale & replies CALIB_OK / CALIB_FAIL
     - "SETSCALE:<factor>" -> Syncs host-saved calibration factor, replies CALIB_OK
     - "STATUS"            -> Reports current calibration & health as JSON
     - "PING"              -> Replies PONG for connection verification
*/

#include <Arduino.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

// Pin Definitions (Keep unchanged for physical ESP32 wiring)
#define HX711_DOUT_PIN  16  // Data Out pin (DT / RX2)
#define HX711_SCK_PIN   17  // Power Down and Serial Clock pin (SCK / TX2)

// Paste your known working calibration factor (counts per gram) below if needed
#define CALIBRATION_FACTOR 420.0f

// Calibration and Filtering Defaults
const char SENSOR_ID[] = "SENSOR_001";
const float ZERO_DEADBAND_G = 0.5f;         // Clamp |weight_g| < 0.5 g to 0.00 g
const float MIN_CALIB_RAW_DIFF = 50.0f;     // Minimum raw ADC delta required for calibration
const int MEDIAN_WINDOW = 5;
const int TARE_SAMPLES = 5;
const int CALIB_SAMPLES = 8;
const unsigned long READY_WAIT_TIMEOUT_MS = 1000;
const unsigned long SAMPLE_TIMEOUT_MS = 300;
const unsigned long HX711_STALL_TIMEOUT_MS = 1500;
const unsigned long EMIT_INTERVAL_MS = 85;  // ~10 Hz output at both 10 SPS and 80 SPS

// Active Calibration State
long zero_offset = 0;
float scale_factor = CALIBRATION_FACTOR;    // Active counts per gram (may be negative depending on wiring)
bool is_tared = false;

// Rolling Median Filter Buffer
long sample_buf[MEDIAN_WINDOW];
int buf_index = 0;
int buf_count = 0;

// Health & Timing Tracking
int consecutive_timeouts = 0;
unsigned long last_ready_ms = 0;
unsigned long last_emit_ms = 0;
unsigned long last_fault_emit_ms = 0;

// Non-blocking Serial Command Buffer
const size_t CMD_BUF_SIZE = 64;
char cmd_buf[CMD_BUF_SIZE];
size_t cmd_len = 0;

#if defined(ARDUINO_ARCH_ESP32)
portMUX_TYPE hx711_mux = portMUX_INITIALIZER_UNLOCKED;
#endif

// Non-blocking readiness check (DOUT LOW means HX711 conversion is ready).
inline bool hx711IsReady() {
  return digitalRead(HX711_DOUT_PIN) == LOW;
}

// Watchdog-safe wait for HX711 readiness with bounded timeout.
bool waitReadyTimeout(unsigned long timeout_ms) {
  unsigned long start = millis();
  while (!hx711IsReady()) {
    if (millis() - start >= timeout_ms) {
      return false;
    }
    yield();
    delay(1);
  }
  return true;
}

// Clock out 24-bit two's complement sample immediately (caller ensures hx711IsReady()).
bool clockHX711Raw(long &raw_out, bool &is_rail_fault) {
  is_rail_fault = false;
  unsigned long count = 0;

#if defined(ARDUINO_ARCH_ESP32)
  portENTER_CRITICAL(&hx711_mux);
#else
  noInterrupts();
#endif

  // Clock out 24 bits MSB first (Channel A, Gain 128 -> 25 total pulses)
  for (int i = 0; i < 24; i++) {
    digitalWrite(HX711_SCK_PIN, HIGH);
    delayMicroseconds(1);
    count = (count << 1) | (digitalRead(HX711_DOUT_PIN) ? 1UL : 0UL);
    digitalWrite(HX711_SCK_PIN, LOW);
    delayMicroseconds(1);
  }

  // 25th pulse selects Channel A, Gain 128 for next conversion
  digitalWrite(HX711_SCK_PIN, HIGH);
  delayMicroseconds(1);
  digitalWrite(HX711_SCK_PIN, LOW);
  delayMicroseconds(1);

#if defined(ARDUINO_ARCH_ESP32)
  portEXIT_CRITICAL(&hx711_mux);
#else
  interrupts();
#endif

  // Sign-extend 24-bit two's complement to 32-bit signed long
  if (count & 0x800000UL) {
    count |= 0xFF000000UL;
  }
  long val = (long)count;

  // Detect disconnected/shorted bridge saturation rails
  if (val == -8388608L || val == 8388607L || val == 0L) {
    is_rail_fault = true;
    return false;
  }

  raw_out = val;
  return true;
}

// Blocking helper used only during setup(), tare(), and calib().
bool readHX711Blocking(long &raw_out, bool &is_rail_fault, unsigned long timeout_ms = SAMPLE_TIMEOUT_MS) {
  is_rail_fault = false;
  if (!waitReadyTimeout(timeout_ms)) {
    return false;
  }
  return clockHX711Raw(raw_out, is_rail_fault);
}

void resetMedianBuffer(long fill_value) {
  for (int i = 0; i < MEDIAN_WINDOW; i++) {
    sample_buf[i] = fill_value;
  }
  buf_index = 0;
  buf_count = 1;
}

void pushMedianSample(long raw_sample) {
  sample_buf[buf_index] = raw_sample;
  buf_index = (buf_index + 1) % MEDIAN_WINDOW;
  if (buf_count < MEDIAN_WINDOW) {
    buf_count++;
  }
}

long computeMedian() {
  if (buf_count <= 0) {
    return zero_offset;
  }
  long tmp[MEDIAN_WINDOW];
  for (int i = 0; i < buf_count; i++) {
    tmp[i] = sample_buf[i];
  }
  // Insertion sort (fast for 5-sample window)
  for (int i = 1; i < buf_count; i++) {
    long key = tmp[i];
    int j = i - 1;
    while (j >= 0 && tmp[j] > key) {
      tmp[j + 1] = tmp[j];
      j--;
    }
    tmp[j + 1] = key;
  }
  return tmp[buf_count / 2];
}

// Collect multiple valid samples and return their trimmed average.
bool collectAveragedRaw(int target_samples, long &avg_out) {
  if (!waitReadyTimeout(READY_WAIT_TIMEOUT_MS)) {
    return false;
  }

  long readings[32];
  int max_samples = target_samples > 32 ? 32 : target_samples;
  int valid = 0;
  int attempts = 0;
  int max_attempts = max_samples * 2;

  while (valid < max_samples && attempts < max_attempts) {
    attempts++;
    long sample = 0;
    bool rail_fault = false;
    if (readHX711Blocking(sample, rail_fault, SAMPLE_TIMEOUT_MS)) {
      readings[valid++] = sample;
    }
    yield();
  }

  if (valid == 0) {
    return false;
  }

  // Sort to trim outliers
  for (int i = 1; i < valid; i++) {
    long key = readings[i];
    int j = i - 1;
    while (j >= 0 && readings[j] > key) {
      readings[j + 1] = readings[j];
      j--;
    }
    readings[j + 1] = key;
  }

  int start_idx = (valid >= 5) ? 1 : 0;
  int end_idx = (valid >= 5) ? (valid - 1) : valid;
  int64_t sum = 0;
  int count = 0;
  for (int i = start_idx; i < end_idx; i++) {
    sum += readings[i];
    count++;
  }

  avg_out = (count > 0) ? (long)(sum / count) : readings[valid / 2];
  return true;
}

float computeWeightGrams(long raw_val) {
  if (fabsf(scale_factor) < 0.0001f) {
    return 0.0f;
  }
  float weight_g = (float)(raw_val - zero_offset) / scale_factor;
  if (!isfinite(weight_g)) {
    return 0.0f;
  }
  if (weight_g > -ZERO_DEADBAND_G && weight_g < ZERO_DEADBAND_G) {
    weight_g = 0.0f;
  }
  return weight_g;
}

void emitStatus() {
  long raw_val = computeMedian();
  float weight_g = computeWeightGrams(raw_val);
  Serial.print("{\"event\":\"STATUS\",\"sensor_id\":\"");
  Serial.print(SENSOR_ID);
  Serial.print("\",\"tared\":");
  Serial.print(is_tared ? "true" : "false");
  Serial.print(",\"zero_offset\":");
  Serial.print(zero_offset);
  Serial.print(",\"scale_factor\":");
  Serial.print(scale_factor, 6);
  Serial.print(",\"raw\":");
  Serial.print(raw_val);
  Serial.print(",\"weight_g\":");
  Serial.print(weight_g, 2);
  Serial.print(",\"timeouts\":");
  Serial.print(consecutive_timeouts);
  Serial.print(",\"ts_ms\":");
  Serial.print(millis());
  Serial.println("}");
}

void performTare(int sample_count = TARE_SAMPLES) {
  long new_zero = 0;
  if (!collectAveragedRaw(sample_count, new_zero)) {
    Serial.print("{\"event\":\"TARE_FAIL\",\"sensor_id\":\"");
    Serial.print(SENSOR_ID);
    Serial.print("\",\"reason\":\"HX711_NO_VALID_SAMPLES\",\"ts_ms\":");
    Serial.print(millis());
    Serial.println("}");
    last_ready_ms = millis();
    return;
  }

  zero_offset = new_zero;
  is_tared = true;
  consecutive_timeouts = 0;
  resetMedianBuffer(zero_offset);
  last_ready_ms = millis();
  last_emit_ms = 0;

  Serial.print("{\"event\":\"TARE_OK\",\"sensor_id\":\"");
  Serial.print(SENSOR_ID);
  Serial.print("\",\"zero_offset\":");
  Serial.print(zero_offset);
  Serial.print(",\"scale_factor\":");
  Serial.print(scale_factor, 6);
  Serial.print(",\"ts_ms\":");
  Serial.print(millis());
  Serial.println("}");
}

void performCalib(float known_g) {
  if (!isfinite(known_g) || known_g <= 0.0f) {
    Serial.println("{\"event\":\"CALIB_FAIL\",\"reason\":\"INVALID_KNOWN_WEIGHT\"}");
    return;
  }

  long loaded_raw = 0;
  if (!collectAveragedRaw(CALIB_SAMPLES, loaded_raw)) {
    Serial.println("{\"event\":\"CALIB_FAIL\",\"reason\":\"HX711_NO_VALID_SAMPLES\"}");
    last_ready_ms = millis();
    return;
  }

  float raw_diff = (float)(loaded_raw - zero_offset);
  if (fabsf(raw_diff) < MIN_CALIB_RAW_DIFF) {
    Serial.print("{\"event\":\"CALIB_FAIL\",\"reason\":\"RAW_DELTA_TOO_SMALL\",\"raw_diff\":");
    Serial.print(raw_diff, 1);
    Serial.println("}");
    last_ready_ms = millis();
    return;
  }

  scale_factor = raw_diff / known_g;
  resetMedianBuffer(loaded_raw);
  consecutive_timeouts = 0;
  last_ready_ms = millis();
  last_emit_ms = 0;

  Serial.print("{\"event\":\"CALIB_OK\",\"sensor_id\":\"");
  Serial.print(SENSOR_ID);
  Serial.print("\",\"zero_offset\":");
  Serial.print(zero_offset);
  Serial.print(",\"scale_factor\":");
  Serial.print(scale_factor, 6);
  Serial.print(",\"known_g\":");
  Serial.print(known_g, 2);
  Serial.println("}");
}

void handleCommand(char *cmd) {
  // Trim leading and trailing whitespace
  while (*cmd == ' ' || *cmd == '\t') cmd++;
  size_t len = strlen(cmd);
  while (len > 0 && (cmd[len - 1] == ' ' || cmd[len - 1] == '\t' || cmd[len - 1] == '\r')) {
    cmd[--len] = '\0';
  }
  if (len == 0) return;

  if (strcasecmp(cmd, "TARE") == 0 || strcasecmp(cmd, "t") == 0) {
    performTare(TARE_SAMPLES);
  } else if (strncasecmp(cmd, "CALIB:", 6) == 0 || strncasecmp(cmd, "CALIB ", 6) == 0) {
    float known_g = (float)atof(cmd + 6);
    performCalib(known_g);
  } else if (strncasecmp(cmd, "SETSCALE:", 9) == 0) {
    float factor = (float)atof(cmd + 9);
    if (isfinite(factor) && fabsf(factor) >= 0.01f) {
      scale_factor = factor;
      Serial.print("{\"event\":\"CALIB_OK\",\"sensor_id\":\"");
      Serial.print(SENSOR_ID);
      Serial.print("\",\"scale_factor\":");
      Serial.print(scale_factor, 6);
      Serial.println("}");
    } else {
      Serial.println("{\"event\":\"CALIB_FAIL\",\"reason\":\"INVALID_SCALE_FACTOR\"}");
    }
  } else if (strcasecmp(cmd, "STATUS") == 0) {
    emitStatus();
  } else if (strcasecmp(cmd, "PING") == 0) {
    Serial.print("{\"event\":\"PONG\",\"sensor_id\":\"");
    Serial.print(SENSOR_ID);
    Serial.print("\",\"ts_ms\":");
    Serial.print(millis());
    Serial.println("}");
  }
}

void pollSerialCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      cmd_buf[cmd_len] = '\0';
      handleCommand(cmd_buf);
      cmd_len = 0;
    } else if (c != '\r') {
      if (cmd_len < CMD_BUF_SIZE - 1) {
        cmd_buf[cmd_len++] = c;
      } else {
        // Overflow guard: reset buffer
        cmd_len = 0;
      }
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(HX711_DOUT_PIN, INPUT);
  pinMode(HX711_SCK_PIN, OUTPUT);
  digitalWrite(HX711_SCK_PIN, LOW);

  // Brief power-down / wake pulse to guarantee clean HX711 startup state
  digitalWrite(HX711_SCK_PIN, HIGH);
  delayMicroseconds(100);
  digitalWrite(HX711_SCK_PIN, LOW);

  scale_factor = CALIBRATION_FACTOR;
  delay(400);

  // Discard first two settling conversions after wake
  long discard = 0;
  bool fault = false;
  readHX711Blocking(discard, fault, READY_WAIT_TIMEOUT_MS);
  readHX711Blocking(discard, fault, READY_WAIT_TIMEOUT_MS);

  // Automatic initial 5-sample tare on boot
  performTare(TARE_SAMPLES);
  last_ready_ms = millis();
}

void loop() {
  // 1. Poll incoming newline-terminated serial commands without blocking
  pollSerialCommands();

  unsigned long now_ms = millis();

  // 2. Non-blocking HX711 readiness check (no blocking wait, no "not ready" spam)
  if (!hx711IsReady()) {
    if (now_ms - last_ready_ms >= HX711_STALL_TIMEOUT_MS) {
      if (now_ms - last_fault_emit_ms >= 1000) {
        last_fault_emit_ms = now_ms;
        consecutive_timeouts++;
        Serial.print("{\"event\":\"HX711_TIMEOUT\",\"sensor_id\":\"");
        Serial.print(SENSOR_ID);
        Serial.print("\",\"consecutive\":");
        Serial.print(consecutive_timeouts);
        Serial.print(",\"ts_ms\":");
        Serial.print(now_ms);
        Serial.println("}");
      }
    }
    delay(10);
    return;
  }

  last_ready_ms = now_ms;

  // 3. Read one fresh 24-bit sample immediately (DOUT is already LOW)
  long raw_sample = 0;
  bool rail_fault = false;
  if (!clockHX711Raw(raw_sample, rail_fault)) {
    consecutive_timeouts++;
    if (consecutive_timeouts >= 3 && (now_ms - last_fault_emit_ms >= 1000)) {
      last_fault_emit_ms = now_ms;
      Serial.print("{\"event\":\"HX711_FAULT\",\"sensor_id\":\"");
      Serial.print(SENSOR_ID);
      Serial.print("\",\"consecutive\":");
      Serial.print(consecutive_timeouts);
      Serial.print(",\"ts_ms\":");
      Serial.print(now_ms);
      Serial.println("}");
    }
    delay(10);
    return;
  }

  consecutive_timeouts = 0;
  pushMedianSample(raw_sample);

  // 4. Emit rolling 5-sample median telemetry packet at ~10 Hz
  if (now_ms - last_emit_ms >= EMIT_INTERVAL_MS) {
    last_emit_ms = now_ms;

    long filtered_raw = computeMedian();
    float weight_g = computeWeightGrams(filtered_raw);

    Serial.print("{\"sensor_id\":\"");
    Serial.print(SENSOR_ID);
    Serial.print("\",\"raw\":");
    Serial.print(filtered_raw);
    Serial.print(",\"weight_g\":");
    Serial.print(weight_g, 2);
    Serial.print(",\"valid\":true,\"ts_ms\":");
    Serial.print(now_ms);
    Serial.println("}");
  }

  delay(10);
}
