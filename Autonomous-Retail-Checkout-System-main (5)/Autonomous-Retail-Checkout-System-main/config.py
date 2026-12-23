"""Configuration module — credentials from env, runtime settings from code,
camera sources persisted to .camera_settings file."""
import json
import os
import sys
try:
    from dotenv import load_dotenv
    _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    load_dotenv(_env_path)
except ImportError:
    pass


def _parse_bool_flag(env_name: str, cli_flags: tuple, default: bool = False) -> bool:
    """Resolve a boolean runtime flag from CLI args (highest priority) or env var."""
    for arg in sys.argv[1:]:
        low = arg.strip().lower()
        if low in cli_flags:
            return True
        for flag in cli_flags:
            if low.startswith(f"{flag}="):
                return low.split("=", 1)[1] in ("1", "true", "yes", "on")
    env_val = os.getenv(env_name)
    if env_val is not None:
        return env_val.strip().lower() in ("1", "true", "yes", "on")
    return default

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_SETTINGS_PATH = os.path.join(_BASE_DIR, ".camera_settings")

ENTRY_CAMERA_DEFAULT = ""
SHELF_CAMERA_DEFAULT = ""
HOST_IP_DEFAULT = "0.0.0.0"
HOST_PORT_DEFAULT = 5000

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", 5432))
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_DATABASE = os.getenv("POSTGRES_DATABASE", "shopflow")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")

FACE_MATCH_HIGH_THRESHOLD = float(os.getenv("FACE_MATCH_HIGH_THRESHOLD", 0.45))
FACE_MATCH_MEDIUM_THRESHOLD = float(os.getenv("FACE_MATCH_MEDIUM_THRESHOLD", 0.35))
FACE_MATCH_MAX_ATTEMPTS = int(os.getenv("FACE_MATCH_MAX_ATTEMPTS", 5))

FACE_QUALITY_MIN_SHARPNESS = 5.0
FACE_QUALITY_MIN_BRIGHTNESS = 30.0
FACE_QUALITY_MAX_BRIGHTNESS = 235.0
FACE_QUALITY_MIN_SIZE = 35
FACE_QUALITY_MAX_YAW = 40.0
FACE_QUALITY_MAX_PITCH = 35.0
FACE_QUALITY_MAX_ROLL = 35.0
FACE_DETECTION_CONF_MIN = 0.40

UNIFORM_BOX_COLOR = False

# === Shopping Session ===
SESSION_ID_PREFIX = "SESS"
STALE_SESSION_TIMEOUT_SECONDS = float(os.getenv("STALE_SESSION_TIMEOUT_SECONDS", 7200.0))  # 2 hours

# === Shelf Interaction ROI (Camera 2) ===
SHELF_ROI_X1 = int(os.getenv("SHELF_ROI_X1", 200))
SHELF_ROI_Y1 = int(os.getenv("SHELF_ROI_Y1", 100))
SHELF_ROI_X2 = int(os.getenv("SHELF_ROI_X2", 600))
SHELF_ROI_Y2 = int(os.getenv("SHELF_ROI_Y2", 450))
SHELF_ROI = (SHELF_ROI_X1, SHELF_ROI_Y1, SHELF_ROI_X2, SHELF_ROI_Y2)
SHELF_ROI_OVERLAP_THRESHOLD = float(os.getenv("SHELF_ROI_OVERLAP_THRESHOLD", 0.20))
SHELF_ROI_SHOW_OVERLAY = os.getenv("SHELF_ROI_SHOW_OVERLAY", "true").lower() in ("1", "true", "yes")

# === Exit ROI (Camera 1 - 640x480 frame) ===
# Narrow strip along the far-right edge to avoid false exit triggers from seated/standing customers
EXIT_ROI_X1 = int(os.getenv("EXIT_ROI_X1", 560))
EXIT_ROI_Y1 = int(os.getenv("EXIT_ROI_Y1", 100))
EXIT_ROI_X2 = int(os.getenv("EXIT_ROI_X2", 640))
EXIT_ROI_Y2 = int(os.getenv("EXIT_ROI_Y2", 480))
EXIT_ROI = (EXIT_ROI_X1, EXIT_ROI_Y1, EXIT_ROI_X2, EXIT_ROI_Y2)
EXIT_ROI_DWELL_SECONDS = float(os.getenv("EXIT_ROI_DWELL_SECONDS", 1.75))

# === YOLO11n-Pose ===
POSE_MODEL_WEIGHTS = os.getenv("POSE_MODEL_WEIGHTS", "yolo11n-pose.pt")
POSE_CONF = float(os.getenv("POSE_CONF", 0.3))
POSE_IMGSZ = int(os.getenv("POSE_IMGSZ", 256))
POSE_INFERENCE_INTERVAL = float(os.getenv("POSE_INFERENCE_INTERVAL", 0.10))

# === Currency & Zone A (SENSOR_001) Product Settings ===
CURRENCY_SYMBOL = os.getenv("CURRENCY_SYMBOL", "₹")
PRODUCT_001_SKU = os.getenv("PRODUCT_001_SKU", "SKU-WATER-01")
PRODUCT_001_NAME = os.getenv("PRODUCT_001_NAME", "Water Bottle")
PRODUCT_001_PRICE = float(os.getenv("PRODUCT_001_PRICE", 20.00))
# Plug in your exact measured Water Bottle weight (g) and allowed tolerance (±g) below or in .env
PRODUCT_001_UNIT_WEIGHT_G = float(os.getenv("PRODUCT_001_UNIT_WEIGHT_G", 184.0))
PRODUCT_001_WEIGHT_TOLERANCE_G = float(os.getenv("PRODUCT_001_WEIGHT_TOLERANCE_G", 20.0))

# === Zone A Second Product: Soda Can (Pepsi, Coke, etc.) ===
PRODUCT_005_SKU = os.getenv("PRODUCT_005_SKU", "SKU-SODA-01")
PRODUCT_005_NAME = os.getenv("PRODUCT_005_NAME", "Soda Can")
PRODUCT_005_PRICE = float(os.getenv("PRODUCT_005_PRICE", 120.00))
PRODUCT_005_UNIT_WEIGHT_G = float(os.getenv("PRODUCT_005_UNIT_WEIGHT_G", 392.5))
PRODUCT_005_WEIGHT_TOLERANCE_G = float(os.getenv("PRODUCT_005_WEIGHT_TOLERANCE_G", 25.0))

# === Drink/Can Vision Detector (trained on drink can) ===
DRINK_MODEL_WEIGHTS = os.getenv("DRINK_MODEL_WEIGHTS", "drink_can.pt")
DRINK_DETECT_CONF = float(os.getenv("DRINK_DETECT_CONF", 0.20))
DRINK_DETECT_ROI_PADDING = int(os.getenv("DRINK_DETECT_ROI_PADDING", 40))
SODA_DETECTION_HOLDOVER_SECONDS = float(os.getenv("SODA_DETECTION_HOLDOVER_SECONDS", 1.5))
BOTTLE_OVERRIDE_MIN_CONF = float(os.getenv("BOTTLE_OVERRIDE_MIN_CONF", 0.60))
BOTTLE_OVERRIDE_MARGIN = float(os.getenv("BOTTLE_OVERRIDE_MARGIN", 0.20))
BOTTLE_DETECTION_HOLDOVER_SECONDS = float(os.getenv("BOTTLE_DETECTION_HOLDOVER_SECONDS", 1.5))
DRINK_DETECT_LABELS = (
    "2pro240ml",
    "welch355ml",
    "apple250ml",
    "bongbong340ml",
    "coca350ml",
    "geto240ml",
    "orange250ml",
    "pine250ml",
    "sprite335ml",
    "coca",
    "sprite",
    "welch",
    "pepsi",
    "soda",
    "can",
    "cup",
)

# === Weight Sensor & Auto Delta Detector ===
MIN_DELTA_G = float(os.getenv("MIN_DELTA_G", 45.0))
WEIGHT_CHANGE_MIN_GRAMS = float(os.getenv("WEIGHT_CHANGE_MIN_GRAMS", 20.0))
WEIGHT_STABILITY_TOLERANCE_GRAMS = float(os.getenv("WEIGHT_STABILITY_TOLERANCE_GRAMS", 5.0))
WEIGHT_NOISE_DEADBAND_GRAMS = float(os.getenv("WEIGHT_NOISE_DEADBAND_GRAMS", 1.5))
WEIGHT_FILTER_WINDOW_SIZE = int(os.getenv("WEIGHT_FILTER_WINDOW_SIZE", 5))
WEIGHT_MA_WINDOW_SIZE = int(os.getenv("WEIGHT_MA_WINDOW_SIZE", 3))
WEIGHT_SETTLE_SECONDS = float(os.getenv("WEIGHT_SETTLE_SECONDS", 0.6))
WEIGHT_DELTA_COOLDOWN_SECONDS = float(os.getenv("WEIGHT_DELTA_COOLDOWN_SECONDS", 2.0))
FUSION_REACH_WINDOW_SECONDS = float(os.getenv("FUSION_REACH_WINDOW_SECONDS", 4.0))
WEIGHT_EVENT_ASSOCIATION_WINDOW_SECONDS = float(os.getenv("WEIGHT_EVENT_ASSOCIATION_WINDOW_SECONDS", 3.0))
WEIGHT_ASSOCIATION_MIN_CONFIDENCE = float(os.getenv("WEIGHT_ASSOCIATION_MIN_CONFIDENCE", 0.5))
WEIGHT_EVENT_DEBOUNCE_SECONDS = float(os.getenv("WEIGHT_EVENT_DEBOUNCE_SECONDS", 1.2))

# === Hardware Load Cell & Fusion Runtime ===
SHELF_SENSOR_ID = os.getenv("SHELF_SENSOR_ID", "SENSOR_001")
ENABLE_HARDWARE_WEIGHT_SENSOR = os.getenv("ENABLE_HARDWARE_WEIGHT_SENSOR", "true").lower() in ("1", "true", "yes")
# Set ESP32_SERIAL_PORT (or HARDWARE_SERIAL_PORT) to your COM port (default COM7), or "AUTO" for USB-UART discovery
ESP32_SERIAL_PORT = (os.getenv("ESP32_SERIAL_PORT") or os.getenv("HARDWARE_SERIAL_PORT") or "COM7").strip()
HARDWARE_SERIAL_PORT = ESP32_SERIAL_PORT
ESP32_SERIAL_AUTO_FALLBACK = os.getenv("ESP32_SERIAL_AUTO_FALLBACK", "true").lower() in ("1", "true", "yes")
HARDWARE_SERIAL_BAUDRATE = int(os.getenv("HARDWARE_SERIAL_BAUDRATE", 115200))
ENABLE_MQTT = os.getenv("ENABLE_MQTT", "false").lower() in ("1", "true", "yes")
MQTT_BROKER_HOST = os.getenv("MQTT_BROKER_HOST", "localhost")
MQTT_BROKER_PORT = int(os.getenv("MQTT_BROKER_PORT", 1883))
SENSOR_API_KEY = os.getenv("SENSOR_API_KEY", "").strip()
VISION_ONLY_BASELINE = _parse_bool_flag(
    "VISION_ONLY_BASELINE", ("--vision-only-baseline", "--vision-only"), default=False
)
FORCE_CPU_ONLY = _parse_bool_flag(
    "FORCE_CPU_ONLY", ("--force-cpu-only", "--force-cpu"), default=False
)
if FORCE_CPU_ONLY:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
ENABLE_TRIAL_RECORDING = os.getenv("ENABLE_TRIAL_RECORDING", "false").lower() in ("1", "true", "yes")
TRIAL_RECORDING_DIR = os.getenv("TRIAL_RECORDING_DIR", os.path.join(_BASE_DIR, "trial_recordings"))

# === Development Mode ===
DEV_MODE = os.getenv("DEV_MODE", "false").lower() in ("1", "true", "yes")

# === Tax ===
TAX_RATE = float(os.getenv("TAX_RATE", 0.0))


class Config:
    _env_secret = os.getenv("FLASK_SECRET_KEY", "").strip()
    if not _env_secret or _env_secret.startswith("replace-with"):
        import secrets as _secrets
        import warnings as _warnings
        SECRET_KEY = _secrets.token_hex(32)
        _warnings.warn(
            "FLASK_SECRET_KEY is not set or still uses a placeholder — using a random ephemeral key. "
            "Sessions will not survive restarts. Set FLASK_SECRET_KEY in .env for production.",
            stacklevel=1,
        )
    else:
        SECRET_KEY = _env_secret

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    DB_USER = POSTGRES_USER
    DB_PASSWORD = POSTGRES_PASSWORD
    DB_HOST = POSTGRES_HOST
    DB_PORT = POSTGRES_PORT
    DB_NAME = POSTGRES_DATABASE

    if POSTGRES_PASSWORD:
        SQLALCHEMY_DATABASE_URI = (
            f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DATABASE}"
        )
    else:
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(_BASE_DIR, 'retail_store.db')}"

    HOST = HOST_IP_DEFAULT
    PORT = HOST_PORT_DEFAULT
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")

    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() in ("1", "true", "yes")
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload limit


def _load_settings():
    if not os.path.exists(_SETTINGS_PATH):
        return {}
    try:
        with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_settings(data):
    with open(_SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def save_camera_config(entry_cam, shelf_cam):
    """Persist camera sources and reload active settings."""
    data = _load_settings()
    data["entry_camera"] = str(entry_cam).strip()
    data["shelf_camera"] = str(shelf_cam).strip()
    _save_settings(data)
    reload()


def reload():
    """Re-read persisted settings and update module-level variables."""
    global ENTRY_CAMERA_INDEX, SHELF_CAMERA_INDEX, HOST_IP, HOST_PORT
    data = _load_settings()
    ENTRY_CAMERA_INDEX = data.get("entry_camera", ENTRY_CAMERA_DEFAULT)
    SHELF_CAMERA_INDEX = data.get("shelf_camera", SHELF_CAMERA_DEFAULT)
    HOST_IP = data.get("host_ip", HOST_IP_DEFAULT)
    HOST_PORT = data.get("host_port", HOST_PORT_DEFAULT)
    return data


ENTRY_CAMERA_INDEX = ""
SHELF_CAMERA_INDEX = ""
HOST_IP = HOST_IP_DEFAULT
HOST_PORT = HOST_PORT_DEFAULT

reload()
