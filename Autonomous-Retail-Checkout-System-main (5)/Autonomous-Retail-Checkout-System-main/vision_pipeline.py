"""Dual-camera motion-gated detection and tracking pipeline."""

import os
import cv2
import time
import threading
from typing import Optional
import numpy as np
from ultralytics import YOLO
from urllib.parse import urlparse, urlunparse
from reid_engine import PersonReIDEngine
from ai.entry_face_manager import EntryFaceManager, get_customer_color
from services.shelf_roi_service import (
    is_person_in_shelf_roi,
    is_person_in_exit_roi,
    check_exit_dwell,
    get_shelf_roi,
    get_exit_roi,
)
from services.pose_interaction_service import PoseInteractionManager
from services.product_service import bottle_beats_soda
import config as app_config
from benchmark_logger import get_benchmark_logger


MODEL_WEIGHTS = "yolo26n_openvino_model"
if not os.path.exists(MODEL_WEIGHTS) and not os.path.isdir(MODEL_WEIGHTS):
    MODEL_WEIGHTS = "yolo26n.pt"

YOLO_IMGSZ = 256
YOLO_CONF = 0.25
MOTION_THRESH = 0.015
JPEG_QUALITY = 80
CAM2_TRACK_OFFSET = 1000
CAM2_HAND_TRACK_ID = 9999
SIMULTANEOUS_BOTTLE_MIN_CONF = 0.50

_PALETTE = [
    (255,  56,  56),
    ( 56, 255,  56),
    ( 56,  56, 255),
    (255, 200,  56),
    (200,  56, 255),
]


def _bbox_area(bbox: tuple) -> float:
    x1, y1, x2, y2 = bbox
    return float(max(0, x2 - x1) * max(0, y2 - y1))


def _bbox_intersection(b1: tuple, b2: tuple) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def _boxes_overlap(b1: tuple, b2: tuple, iou_thresh: float = 0.40, ioa_thresh: float = 0.55) -> bool:
    """Return True if two bboxes refer to the same physical object via IoU or containment."""
    a1 = _bbox_area(b1)
    a2 = _bbox_area(b2)
    if a1 <= 0 or a2 <= 0:
        return False
    inter = _bbox_intersection(b1, b2)
    if inter <= 0:
        return False
    union = a1 + a2 - inter
    return (union > 0 and (inter / union) >= iou_thresh) or (inter / min(a1, a2)) >= ioa_thresh


def _resolve_sole_active_customer(state_mgr) -> tuple[Optional[str], Optional[str]]:
    """Return (customer_id, session_id) only when exactly one verified shopper is active."""
    if not state_mgr:
        return None, None
    try:
        active_sessions = state_mgr.get_all_active_sessions() if hasattr(state_mgr, "get_all_active_sessions") else {}
        active_customers = state_mgr.get_active_customers() if hasattr(state_mgr, "get_active_customers") else []
        candidates = (
            [cid for cid in active_customers if cid in active_sessions]
            if active_customers
            else list(active_sessions.keys())
        )
        if len(candidates) == 1:
            cid = candidates[0]
            return cid, active_sessions.get(cid)
    except Exception:
        pass
    return None, None


def _detect_hand_reach_in_roi(
    frame: np.ndarray,
    fg_mask: Optional[np.ndarray],
    diff_mask: Optional[np.ndarray],
    shelf_roi: tuple,
) -> Optional[dict]:
    """Detect a moving hand/arm entering SHELF_ROI when YOLO misses full-body person boxes."""
    if frame is None or frame.size == 0 or fg_mask is None or diff_mask is None:
        return None
    mh, mw = fg_mask.shape[:2]
    fh, fw = frame.shape[:2]
    if mh <= 0 or mw <= 0 or fh <= 0 or fw <= 0:
        return None

    rx1, ry1, rx2, ry2 = map(int, shelf_roi)
    sx = mw / float(fw)
    sy = mh / float(fh)
    pad_m = 10
    mx1 = max(0, int(rx1 * sx) - pad_m)
    my1 = max(0, int(ry1 * sy) - pad_m)
    mx2 = min(mw, int(rx2 * sx) + pad_m)
    my2 = min(mh, int(ry2 * sy) + pad_m)
    if mx2 <= mx1 or my2 <= my1:
        return None

    fg_roi = fg_mask[my1:my2, mx1:mx2]
    diff_roi = diff_mask[my1:my2, mx1:mx2]
    if fg_roi.size == 0 or diff_roi.size == 0:
        return None

    kernel3 = np.ones((3, 3), np.uint8)
    kernel5 = np.ones((5, 5), np.uint8)
    fg_clean = cv2.morphologyEx(fg_roi, cv2.MORPH_OPEN, kernel3)
    diff_clean = cv2.morphologyEx(diff_roi, cv2.MORPH_OPEN, kernel3)
    diff_dil = cv2.dilate(diff_clean, kernel5, iterations=1)
    motion_mask = cv2.bitwise_and(fg_clean, diff_dil)
    motion_mask = cv2.dilate(motion_mask, kernel5, iterations=1)

    contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    roi_mask_area = max(1, (my2 - my1) * (mx2 - mx1))
    min_area = max(250.0, 0.015 * roi_mask_area)
    best_bbox = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area <= best_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        hx1 = max(0, int((mx1 + bx) / sx))
        hy1 = max(0, int((my1 + by) / sy))
        hx2 = min(fw, int((mx1 + bx + bw) / sx))
        hy2 = min(fh, int((my1 + by + bh) / sy))
        if hx2 < rx1 or hx1 > rx2 or hy2 < ry1 or hy1 > ry2:
            continue
        best_area = area
        best_bbox = (hx1, hy1, hx2, hy2)

    if best_bbox is None:
        return None

    hx1, hy1, hx2, hy2 = best_bbox
    cx = min(max((hx1 + hx2) / 2.0, float(rx1)), float(rx2))
    cy = min(max((hy1 + hy2) / 2.0, float(ry1)), float(ry2))
    return {"bbox": best_bbox, "point": (cx, cy)}


def suppress_duplicate_entry_boxes(entries: list) -> list:
    """Suppress unverified/split entry boxes overlapping a verified customer or larger track."""
    if len(entries) <= 1:
        return list(entries)

    def _badge_rank(badge: str) -> int:
        if badge == "VERIFYING":
            return 3
        if badge == "SCANNING":
            return 2
        if badge == "UNREGISTERED":
            return 1
        return 0

    ordered = sorted(
        entries,
        key=lambda e: (
            1 if e.get("is_verified") else 0,
            1 if e.get("tid") is not None else 0,
            _badge_rank(str(e.get("badge") or "")),
            _bbox_area(e["bbox"]),
        ),
        reverse=True,
    )

    kept = []
    for cand in ordered:
        cb = cand["bbox"]
        c_area = _bbox_area(cb)
        if c_area <= 0:
            continue
        suppressed = False
        for prev in kept:
            pb = prev["bbox"]
            inter = _bbox_intersection(cb, pb)
            if inter <= 0:
                continue
            p_area = _bbox_area(pb)
            union = c_area + p_area - inter
            iou = inter / union if union > 0 else 0.0
            ioa_cand = inter / c_area

            if prev.get("is_verified"):
                if not cand.get("is_verified") and (iou >= 0.30 or ioa_cand >= 0.50):
                    suppressed = True
                    break
                if cand.get("is_verified") and cand.get("disp_cid") == prev.get("disp_cid") and (iou >= 0.35 or ioa_cand >= 0.60):
                    suppressed = True
                    break
            elif not cand.get("is_verified") and (iou >= 0.50 or ioa_cand >= 0.65):
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


def _load_tracker_model(camera_name: str):
    """Load an independent YOLO detector and tracker instance per camera."""
    print(f"[VISION] Loading {camera_name} detector/tracker: {MODEL_WEIGHTS} ...")
    return YOLO(MODEL_WEIGHTS, task="detect")


_cam1_model = _load_tracker_model("CAM1")
_cam2_model = None
_cam2_model_lock = threading.Lock()
_drink_model = None
_drink_model_checked = False
_drink_model_lock = threading.Lock()


def _get_cam2_model():
    """Lazily initialize the Camera 2 tracker on first frame."""
    global _cam2_model
    with _cam2_model_lock:
        if _cam2_model is None:
            _cam2_model = _load_tracker_model("CAM2")
        return _cam2_model


def _get_drink_model():
    """Lazily load custom drink/can detector weights when available."""
    global _drink_model, _drink_model_checked
    with _drink_model_lock:
        if _drink_model is None and not _drink_model_checked:
            _drink_model_checked = True
            weights = str(getattr(app_config, "DRINK_MODEL_WEIGHTS", "drink_can.pt") or "").strip()
            if weights and not os.path.isabs(weights):
                weights = os.path.join(os.path.dirname(os.path.abspath(__file__)), weights)
            if weights and os.path.exists(weights):
                print(f"[VISION] Loading CAM2 drink/can detector: {weights} ...")
                _drink_model = YOLO(weights, task="detect")
        return _drink_model


def _detect_drinks_in_roi(
    frame: np.ndarray,
    extra_kwargs: Optional[dict] = None,
    allow_coco_fallback: bool = False,
) -> list:
    """Run trained drink/can detector inside padded Camera 2 SHELF_ROI and map boxes to full frame."""
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    rx1, ry1, rx2, ry2 = get_shelf_roi()
    pad = int(getattr(app_config, "DRINK_DETECT_ROI_PADDING", 40))
    cx1, cy1 = max(0, int(rx1) - pad), max(0, int(ry1) - pad)
    cx2, cy2 = min(w, int(rx2) + pad), min(h, int(ry2) + pad)
    if cx2 <= cx1 or cy2 <= cy1:
        return []
    roi_crop = frame[cy1:cy2, cx1:cx2]
    conf_th = float(getattr(app_config, "DRINK_DETECT_CONF", 0.20))
    kwargs = dict(extra_kwargs or {})

    out = []
    model = _get_drink_model()
    if model is not None:
        res = model(roi_crop, imgsz=YOLO_IMGSZ, conf=conf_th, verbose=False, **kwargs)
        if res and res[0].boxes is not None:
            for box in res[0].boxes:
                cls_id = int(box.cls.item()) if hasattr(box, "cls") and box.cls is not None else 0
                raw_name = model.names.get(cls_id, f"can_{cls_id}")
                conf = float(box.conf.item()) if hasattr(box, "conf") and box.conf is not None else 0.0
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                out.append({
                    "bbox": (bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1),
                    "label": f"{app_config.PRODUCT_005_NAME} ({raw_name})",
                    "raw_label": str(raw_name),
                    "conf": conf,
                    "product_id": "PRODUCT_005",
                })

    # Verify weak/medium drink_can hits (<0.55) against zoomed-in ROI COCO 'bottle' detection
    # to reject clear water bottles that drink_can.pt intermittently tags at ~0.23-0.35.
    if out and any(float(d.get("conf", 0.0)) < 0.55 for d in out):
        coco_model = _get_cam2_model()
        if coco_model is not None:
            res_bottle = coco_model.predict(
                roi_crop, imgsz=YOLO_IMGSZ, conf=0.25, classes=[39], verbose=False, **kwargs
            )
            roi_bottles = []
            if res_bottle and res_bottle[0].boxes is not None:
                for box in res_bottle[0].boxes:
                    b_conf = float(box.conf.item()) if hasattr(box, "conf") and box.conf is not None else 0.0
                    bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                    roi_bottles.append({
                        "bbox": (bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1),
                        "label": "bottle",
                        "raw_label": "bottle",
                        "conf": b_conf,
                        "product_id": "PRODUCT_001",
                    })
            if roi_bottles:
                filtered_out = []
                promoted_bottles = []
                for d in out:
                    d_conf = float(d.get("conf", 0.0))
                    overlaps = [b for b in roi_bottles if _boxes_overlap(d["bbox"], b["bbox"])]
                    if overlaps:
                        best_b = max(overlaps, key=lambda b: b["conf"])
                        if bottle_beats_soda(best_b["conf"], d_conf, min_conf=SIMULTANEOUS_BOTTLE_MIN_CONF):
                            promoted_bottles.append(best_b)
                            continue
                    filtered_out.append(d)
                out = filtered_out + promoted_bottles

    # Fallback on zoomed-in ROI crop for can brands outside drink_can.pt's 9 training classes
    if not out and allow_coco_fallback:
        coco_model = _get_cam2_model()
        if coco_model is not None:
            res_coco = coco_model.predict(
                roi_crop, imgsz=YOLO_IMGSZ, conf=min(conf_th, 0.20), classes=[41], verbose=False, **kwargs
            )
            if res_coco and res_coco[0].boxes is not None:
                for box in res_coco[0].boxes:
                    conf = float(box.conf.item()) if hasattr(box, "conf") and box.conf is not None else 0.0
                    bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                    out.append({
                        "bbox": (bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1),
                        "label": f"{app_config.PRODUCT_005_NAME} (can)",
                        "raw_label": "can",
                        "conf": conf,
                        "product_id": "PRODUCT_005",
                    })

    return out


def _normalize_source(source) -> str:
    """Normalize input camera index, video file path, or stream URL."""
    if source is None:
        return ""
    s = str(source).strip().strip('"').strip("'")
    if not s or "YOUR_PHONE_IP" in s:
        return ""
    if s.isdigit():
        return s
    if s.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.webm')):
        return s
    if not (s.startswith("http://") or s.startswith("https://") or s.startswith("rtsp://")):
        s = "http://" + s
    parsed = urlparse(s)
    if parsed.scheme in {"http", "https"}:
        path = parsed.path or ""
        if path in {"", "/"}:
            parsed = parsed._replace(path="/video")
            return urlunparse(parsed)
    return s


def _open_cap(source: str) -> "cv2.VideoCapture | None":
    """Open and configure VideoCapture for IP stream, video file, or webcam."""
    s = _normalize_source(source)
    if not s:
        return None

    is_video_file = s.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.webm'))
    is_ip = not s.isdigit() and not is_video_file

    if is_video_file:
        try:
            cap = cv2.VideoCapture(s)
        except Exception:
            return None
    elif is_ip:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "fflags;nobuffer"
            "|flags;low_delay"
            "|analyzeduration;0"
            "|probesize;32"
            "|rtsp_transport;tcp"
        )
        try:
            cap = cv2.VideoCapture(s, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap = cv2.VideoCapture(s)
        except Exception:
            try:
                cap = cv2.VideoCapture(s)
            except Exception:
                return None
    else:
        idx = int(s)
        cap = None
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]:
            try:
                if backend is not None:
                    c = cv2.VideoCapture(idx, backend)
                else:
                    c = cv2.VideoCapture(idx)
                if c and c.isOpened():
                    ret, test_frame = c.read()
                    if ret and test_frame is not None:
                        cap = c
                        break
                    else:
                        c.release()
            except Exception:
                continue

    if cap and cap.isOpened():
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not is_video_file:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        if is_ip:
            print(f"[CAM] Draining initial buffer for {s} ...")
            try:
                for _ in range(30):
                    cap.grab()
            except Exception:
                pass
            print("[CAM] Buffer drained. Stream is now live.")

    return cap


def _draw_boxes(frame: np.ndarray, boxes: list, cam_title: str = "CAMERA",
                state_mgr=None, entry_face_mgr=None) -> np.ndarray:
    """Draw bounding boxes, shelf zones, pose skeletons, and item-taken indicators."""
    annotated = frame.copy()

    # Draw shelf ROI overlay and product zones on Shelf Camera
    if cam_title == "SHELF CAM" and getattr(app_config, "SHELF_ROI_SHOW_OVERLAY", True):
        roi = get_shelf_roi()
        # Outer Shelf ROI rectangle and neat header tag
        cv2.rectangle(annotated, (roi[0], roi[1]), (roi[2], roi[3]), (0, 215, 255), 2)
        cv2.rectangle(annotated, (roi[0], max(0, roi[1] - 22)), (roi[0] + 96, roi[1]), (25, 30, 45), -1)
        cv2.putText(annotated, "SHELF ROI", (roi[0] + 8, roi[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 215, 255), 1, cv2.LINE_AA)

        # Draw shelf matrix zone (Single Zone)
        from services.shelf_roi_service import get_shelf_zones
        zones = get_shelf_zones()
        for z in zones:
            zx1, zy1, zx2, zy2 = z["bbox"]
            z_idx = z["zone_idx"]
            z_label = z.get("zone_id", f"Zone {chr(65 + z_idx)}").upper()

            # Highlight zone if any person's hand is currently in this zone
            is_active_zone = False
            for b in boxes:
                p_info = b.get("pose_info") or {}
                act_prod = p_info.get("active_product") or {}
                if act_prod.get("zone_idx") == z_idx and p_info.get("active_wrist"):
                    is_active_zone = True
                    break

            if is_active_zone:
                z_color = (0, 255, 120)
                z_thick = 2
            else:
                z_color = (180, 180, 50)
                z_thick = 1

            # Outer boundary of zone
            cv2.rectangle(annotated, (zx1, zy1), (zx2, zy2), z_color, z_thick)

            # Compact zone header at the top
            cv2.rectangle(annotated, (zx1, zy1), (zx2, zy1 + 22), (20, 25, 38), -1)
            cv2.rectangle(annotated, (zx1, zy1), (zx2, zy1 + 22), z_color, 1)

            # Centered zone label without text collisions
            tw = cv2.getTextSize(z_label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
            tx = zx1 + max(4, (zx2 - zx1 - tw) // 2)
            cv2.putText(annotated, z_label, (tx, zy1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, z_color, 1, cv2.LINE_AA)

            if is_active_zone:
                cv2.rectangle(annotated, (zx1 + 6, zy2 - 20), (zx2 - 6, zy2 - 4), (0, 180, 80), -1)
                cv2.putText(annotated, "ACTIVE", (zx1 + 14, zy2 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    # Draw exit ROI overlay on Entry Camera
    if cam_title == "ENTRY CAM" and getattr(app_config, "SHELF_ROI_SHOW_OVERLAY", True):
        roi = get_exit_roi()
        rx1, ry1, rx2, ry2 = roi
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
        label_x = max(4, min(rx1 + 5, max(4, annotated.shape[1] - 78)))
        label_y = max(18, ry1 + 18)
        cv2.putText(annotated, "EXIT ROI", (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 255), 1, cv2.LINE_AA)

    # Top banner for Shelf Camera when an item has been taken
    if cam_title == "SHELF CAM":
        recent_taken = None
        for b in boxes:
            p_info = b.get("pose_info") or {}
            if p_info.get("is_taken_recent") and p_info.get("last_taken"):
                recent_taken = p_info["last_taken"]
                break
        if not recent_taken and state_mgr and hasattr(state_mgr, "get_last_confirmed_taken"):
            confirmed = state_mgr.get_last_confirmed_taken()
            if confirmed:
                recent_taken = confirmed.get("product")
        if recent_taken:
            t_name = recent_taken.get("name", "Product")
            t_price = str(recent_taken.get("price", "0.00")).lstrip("$₹").strip()
            cv2.rectangle(annotated, (15, 10), (625, 48), (0, 160, 0), -1)
            cv2.rectangle(annotated, (15, 10), (625, 48), (255, 255, 255), 2)
            cv2.putText(annotated, f"ITEM TAKEN: {t_name} (Rs.{t_price}) - CART UPDATED (WEIGHT CONFIRMED)",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)

    for b in boxes:
        tid = b["track_id"]
        x1, y1, x2, y2 = b["bbox"]

        # Render standalone detected product objects
        if b.get("is_object"):
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(annotated, b.get("badge", "OBJECT"), (x1 + 4, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 200, 0), 1, cv2.LINE_AA)
            continue

        cid = b.get("cust_id")
        if not cid:
            if entry_face_mgr and cam_title != "SHELF CAM":
                cid, _, _ = entry_face_mgr.get_display_info(tid)
            elif state_mgr and tid in state_mgr.track_to_customer:
                cid = state_mgr.track_to_customer[tid]
            else:
                cid = None

        customer_id = str(cid or "")
        is_verified = bool(customer_id) and not customer_id.startswith(("TRACK_", "CAM2-", "YOLO", "UNREGISTERED"))
        badge_text = b.get("badge", "")

        # Always show bounding boxes for all active tracks on both cameras
        show_box = is_verified or (tid > 0)
        if not show_box:
            continue

        if not is_verified:
            if cam_title == "SHELF CAM":
                raw_id = tid - CAM2_TRACK_OFFSET if tid >= CAM2_TRACK_OFFSET else tid
                if badge_text == "UNREGISTERED" or not customer_id:
                    customer_id = "UNREGISTERED"
                else:
                    customer_id = f"CAM2-T{raw_id}"
            else:
                # ENTRY CAM: unverified persons do NOT show a customer ID
                if badge_text == "UNREGISTERED":
                    customer_id = "UNREGISTERED"
                    badge_text = ""
                elif not customer_id or customer_id.startswith("TRACK_"):
                    customer_id = f"TRACK_{tid}"

        colour = b.get("color") or get_customer_color(customer_id)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)

        # Draw pose skeleton and wrist interaction if available on shelf cam
        p_info = b.get("pose_info") or {}
        if p_info:
            ls, rs = p_info.get("left_shoulder"), p_info.get("right_shoulder")
            le, re = p_info.get("left_elbow"), p_info.get("right_elbow")
            lw, rw = p_info.get("left_wrist"), p_info.get("right_wrist")

            # Arm bones
            if ls and le:
                cv2.line(annotated, (int(ls[0]), int(ls[1])), (int(le[0]), int(le[1])), (0, 240, 255), 2)
            if le and lw:
                cv2.line(annotated, (int(le[0]), int(le[1])), (int(lw[0]), int(lw[1])), (0, 240, 255), 2)
            if rs and re:
                cv2.line(annotated, (int(rs[0]), int(rs[1])), (int(re[0]), int(re[1])), (0, 240, 255), 2)
            if re and rw:
                cv2.line(annotated, (int(re[0]), int(re[1])), (int(rw[0]), int(rw[1])), (0, 240, 255), 2)

            # Wrist interaction indicators (left = kp 9, right = kp 10)
            roi = get_shelf_roi()
            for side_tag, w in [("L", lw), ("R", rw)]:
                if w:
                    wx, wy = int(w[0]), int(w[1])
                    in_roi = (roi[0] <= wx <= roi[2]) and (roi[1] <= wy <= roi[3])
                    if in_roi:
                        cv2.circle(annotated, (wx, wy), 9, (0, 255, 0), -1)
                        cv2.circle(annotated, (wx, wy), 13, (0, 255, 120), 2)
                        cv2.putText(annotated, f"ZONE A REACH ({side_tag})", (wx + 12, wy),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 0), 1, cv2.LINE_AA)
                    else:
                        cv2.circle(annotated, (wx, wy), 5, (255, 200, 0), -1)
                        cv2.putText(annotated, f"{side_tag}-WRIST", (wx + 7, wy - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 200, 0), 1, cv2.LINE_AA)

        # Build display lines
        display_lines = [customer_id]
        if badge_text:
            for part in badge_text.split(" | "):
                part_s = part.strip()
                if part_s and part_s != customer_id:
                    display_lines.append(part_s)

        line_height = 16
        total_h = len(display_lines) * line_height + 8
        banner_top = max(0, y1 - total_h)
        banner_bottom = y1

        max_tw = 0
        for line in display_lines:
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            max_tw = max(max_tw, tw)
        banner_right = min(annotated.shape[1], x1 + max_tw + 16)

        cv2.rectangle(annotated, (x1, banner_top), (banner_right, banner_bottom), colour, -1)

        for i, line in enumerate(display_lines):
            text_y = banner_top + (i + 1) * line_height
            cv2.putText(annotated, str(line).replace("₹", "Rs."), (x1 + 4, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated


class CameraGrabber:
    """Background frame capture loop for a single camera source."""

    _SOURCE_TTL: float = 5.0

    def __init__(self, name: str, config_key: str, peer_grabber=None):
        self.name = name
        self.config_key = config_key
        self.peer_grabber = peer_grabber

        self._raw_lock = threading.Lock()
        self._raw_frame = None
        self._new_frame_evt = threading.Event()

        self._src_cache = ""
        self._src_cache_time = 0.0

        self._thread = threading.Thread(
            target=self._grab_loop, daemon=True, name=f"grab-{name}"
        )

    def start(self):
        """Start the background frame capture thread."""
        self._thread.start()
        print(f"[{self.name}] Grab thread started.")

    def get_frame(self):
        """Return the latest raw frame or shared peer frame."""
        with self._raw_lock:
            if self._raw_frame is not None:
                return self._raw_frame
        if self.peer_grabber is not None and self._get_source() == self.peer_grabber._get_source():
            return self.peer_grabber.get_frame()
        return None

    def _get_source(self) -> str:
        """Fetch camera source setting with TTL cache."""
        now = time.monotonic()
        if now - self._src_cache_time > self._SOURCE_TTL:
            try:
                import config
                self._src_cache = config.reload().get(self.config_key, "")
                self._src_cache_time = now
            except Exception:
                pass
        return self._src_cache

    def _grab_loop(self):
        """Continuously grab frames from camera source."""
        cap = None
        current_src = ""
        last_check = 0.0
        fail_count = 0

        while True:
            now = time.monotonic()

            if now - last_check > self._SOURCE_TTL:
                new_src = self._get_source()
                last_check = now
            else:
                new_src = current_src

            if self.peer_grabber is not None:
                peer_src = self.peer_grabber._get_source()
                if new_src and new_src == peer_src:
                    if cap is not None:
                        cap.release()
                        cap = None
                        current_src = ""
                    peer_frame = self.peer_grabber.get_frame()
                    if peer_frame is not None:
                        with self._raw_lock:
                            self._raw_frame = peer_frame.copy()
                        self._new_frame_evt.set()
                    time.sleep(0.02)
                    continue

            if new_src != current_src or cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = _open_cap(new_src)
                current_src = new_src
                fail_count = 0
                if cap is None or not cap.isOpened():
                    time.sleep(2.0)
                    continue
                print(f"[{self.name}] Camera opened: {new_src or '(none)'}")

            ret, frame = cap.read()
            if ret and frame is not None:
                fail_count = 0
                with self._raw_lock:
                    self._raw_frame = frame
                self._new_frame_evt.set()

                if current_src.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.webm')):
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    delay = 1.0 / fps if fps > 0 else 0.033
                    time.sleep(delay)
            else:
                fail_count += 1
                if cap and current_src.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.webm')):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.033)
                else:
                    if fail_count > 10:
                        if cap is not None:
                            cap.release()
                            cap = None
                        fail_count = 0
                        time.sleep(2.0)
                    else:
                        time.sleep(0.033)


class BatchedDetector:
    """Dual-camera detector running YOLO tracking and re-identification."""

    def __init__(self, grabber1: CameraGrabber, grabber2: CameraGrabber,
                 is_entry1: bool = True, state_mgr=None, fusion_runtime=None):
        self.grabber1 = grabber1
        self.grabber2 = grabber2
        self.is_entry1 = is_entry1
        self.state_mgr = state_mgr
        self.fusion_runtime = fusion_runtime

        self.bg_sub1 = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=24, detectShadows=False
        )
        self.bg_sub2 = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=24, detectShadows=False
        )
        self._prev_gray2 = None

        self._det_lock = threading.Lock()
        self._state = {
            "cam1": {"boxes": [], "tracks": {}, "badge": "STATIC | YOLO SKIPPED", "bcolor": (130, 130, 130)},
            "cam2": {"boxes": [], "tracks": {}, "badge": "STATIC | YOLO SKIPPED", "bcolor": (130, 130, 130)},
        }

        self.reid_engine = PersonReIDEngine(sim_threshold=0.75)
        self.entry_face_mgr = EntryFaceManager(state_mgr=self.state_mgr, reid_engine=self.reid_engine)
        self.pose_mgr = PoseInteractionManager()

        self._frame_lock = threading.Lock()
        self._ann_frame1 = self._make_standby_frame("Entry Camera", "Initializing...")
        self._ann_frame2 = self._make_standby_frame("Shelf Camera", "Initializing...")

        self._thread = threading.Thread(
            target=self._detect_loop, daemon=True, name="batched-detector"
        )

    def _make_standby_frame(self, cam_name: str, message: str) -> np.ndarray:
        """Create a stylized standby frame when a camera is offline or initializing."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (18, 24, 38)
        cv2.rectangle(img, (20, 20), (620, 460), (38, 50, 75), 2)
        cv2.circle(img, (45, 230), 6, (255, 120, 56), -1, cv2.LINE_AA)
        title = f"{cam_name}: {message}"
        cv2.putText(img, title, (62, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (241, 245, 249), 2, cv2.LINE_AA)
        cv2.putText(img, "Autonomous Retail Surveillance | Configure in Admin Panel (/admin)", (62, 270),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (148, 163, 184), 1, cv2.LINE_AA)
        return img

    def start(self):
        """Start background face manager and detection loop."""
        self.entry_face_mgr.start()
        self._thread.start()
        print("[BATCHED] Detector thread started — single model, motion-gated batch inference.")

    def get_jpeg1(self):
        return self._encode_jpeg(1)

    def get_jpeg2(self):
        return self._encode_jpeg(2)

    def get_tracks1(self) -> dict:
        with self._det_lock:
            return dict(self._state["cam1"]["tracks"])

    def get_tracks2(self) -> dict:
        with self._det_lock:
            return dict(self._state["cam2"]["tracks"])

    def get_shelf_matrix_status(self) -> dict:
        """Compute structured real-time shelf zone matrix state from active detections and pose."""
        from services.shelf_roi_service import get_shelf_zones, get_shelf_roi

        roi = get_shelf_roi()
        zones = get_shelf_zones()

        with self._det_lock:
            cam2_boxes = list(self._state["cam2"].get("boxes", []))
            detected_objs = list(self._state["cam2"].get("detected_objects", []))

        # Check interacting customers on cam2
        interacting_zones = {}
        recent_taken_zone = None

        for b in cam2_boxes:
            p_info = b.get("pose_info") or {}
            cid = b.get("cust_id", "")

            # Check active wrist location
            act_wrist = p_info.get("active_wrist")
            phase = p_info.get("phase", "IDLE")
            if act_wrist:
                wx, wy = act_wrist
                for z in zones:
                    zx1, zy1, zx2, zy2 = z["bbox"]
                    if zx1 <= wx <= zx2 and zy1 <= wy <= zy2:
                        interacting_zones[z["zone_idx"]] = {
                            "customer_id": cid,
                            "phase": phase,
                            "status": "GRABBING" if phase == "GRABBING" else "REACHING",
                            "wrist": [int(wx), int(wy)],
                        }

            # Check recently taken
            if p_info.get("is_taken_recent") and p_info.get("last_taken"):
                lt = p_info["last_taken"]
                recent_taken_zone = {
                    "zone_idx": lt.get("zone_idx", 0),
                    "product_name": lt.get("name"),
                    "price": lt.get("price"),
                    "customer_id": cid,
                }

        if not recent_taken_zone and self.state_mgr and hasattr(self.state_mgr, "get_last_confirmed_taken"):
            confirmed = self.state_mgr.get_last_confirmed_taken()
            if confirmed:
                prod = confirmed.get("product", {})
                recent_taken_zone = {
                    "zone_idx": prod.get("zone_idx", 0),
                    "product_name": prod.get("name"),
                    "price": prod.get("price"),
                    "customer_id": confirmed.get("customer_id"),
                }

        # Build zone status list
        zone_list = []
        for z in zones:
            z_idx = z["zone_idx"]
            zx1, zy1, zx2, zy2 = z["bbox"]

            # Match detected physical objects in this zone
            zone_detections = []
            for obj in detected_objs:
                bx1, by1, bx2, by2 = obj["bbox"]
                ocx = (bx1 + bx2) / 2.0
                ocy = (by1 + by2) / 2.0
                if (zx1 - 15 <= ocx <= zx2 + 15) and (zy1 - 15 <= ocy <= zy2 + 15):
                    zone_detections.append({
                        "label": obj["label"],
                        "confidence": round(float(obj["conf"]), 2),
                        "bbox": [bx1, by1, bx2, by2],
                        "product_id": obj.get("product_id"),
                    })

            # Determine active Zone A product display (Soda Can unless a high-confidence Water Bottle clearly beats it)
            zone_name = z["name"]
            zone_pid = z["product_id"]
            zone_price = z["price"]
            soda_dets = [d for d in zone_detections if d.get("product_id") == "PRODUCT_005"]
            bottle_dets = [d for d in zone_detections if d.get("product_id") == "PRODUCT_001"]
            top_soda_conf = max((float(d["confidence"]) for d in soda_dets), default=0.0)
            top_bottle_conf = max((float(d["confidence"]) for d in bottle_dets), default=0.0)
            if soda_dets and not bottle_beats_soda(top_bottle_conf, top_soda_conf):
                zone_name = app_config.PRODUCT_005_NAME
                zone_pid = "PRODUCT_005"
                zone_price = f"{app_config.CURRENCY_SYMBOL}{app_config.PRODUCT_005_PRICE:.2f}"
                # Put specific Soda Can detection first so dashboard shows it cleanly
                zone_detections.sort(key=lambda d: (1 if d.get("product_id") == "PRODUCT_005" else 0, d["confidence"]), reverse=True)
            elif bottle_dets:
                zone_detections.sort(key=lambda d: (1 if d.get("product_id") == "PRODUCT_001" else 0, d["confidence"]), reverse=True)

            # Determine occupancy & state
            inter_info = interacting_zones.get(z_idx)
            is_taken = (recent_taken_zone and recent_taken_zone.get("zone_idx") == z_idx)

            if is_taken:
                state = "TAKEN"
                state_badge = "ITEM TAKEN"
                if recent_taken_zone.get("product_name"):
                    zone_name = recent_taken_zone["product_name"]
                if recent_taken_zone.get("price"):
                    zone_price = recent_taken_zone["price"]
                status_detail = f"Picked by {recent_taken_zone.get('customer_id', 'Customer')}"
            elif inter_info:
                state = inter_info["status"]
                state_badge = inter_info["status"]
                status_detail = f"Customer {inter_info['customer_id']} ({inter_info['phase'].lower()})"
            elif zone_detections:
                state = "DETECTED"
                state_badge = "DETECTED"
                top_conf = max(d["confidence"] for d in zone_detections)
                status_detail = f"Vision match: {zone_detections[0]['label']} ({int(top_conf * 100)}%)"
            else:
                state = "AVAILABLE"
                state_badge = "IN STOCK"
                status_detail = "In Stock & Monitored"

            zone_list.append({
                "zone_id": z["zone_id"],
                "zone_letter": z.get("zone_letter", chr(65 + z_idx)),
                "zone_idx": z_idx,
                "name": zone_name,
                "product_id": zone_pid,
                "price": zone_price,
                "bbox": [zx1, zy1, zx2, zy2],
                "state": state,
                "state_badge": state_badge,
                "status_detail": status_detail,
                "detected_count": len(zone_detections),
                "detected_items": zone_detections,
                "customer": inter_info["customer_id"] if inter_info else None,
            })

        ts_now = time.time()
        from services.time_utils import format_epoch_ist

        return {
            "timestamp": ts_now,
            "timestamp_ist": format_epoch_ist(ts_now),
            "timezone": "Asia/Kolkata",
            "shelf_roi": list(roi),
            "frame_size": [640, 480],
            "zones": zone_list,
            "recent_taken": recent_taken_zone,
        }

    def _encode_jpeg(self, cam_id: int):
        """Encode current annotated camera frame to JPEG bytes."""
        with self._frame_lock:
            frame = self._ann_frame1 if cam_id == 1 else self._ann_frame2

        if frame is None:
            cam_title = "ENTRY CAM" if cam_id == 1 else "SHELF CAM"
            frame = self._make_standby_frame(cam_title, "Loading...")

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok or buf is None:
            cam_title = "ENTRY CAM" if cam_id == 1 else "SHELF CAM"
            fallback = self._make_standby_frame(cam_title, "Loading...")
            _, buf = cv2.imencode(".jpg", fallback, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return buf.tobytes() if buf is not None else b""

    def _motion_analysis(self, bg_sub, frame: np.ndarray, prev_gray: Optional[np.ndarray] = None):
        """Compute changed-pixel ratio, MOG2 mask, and frame-difference mask on 320x240 gray."""
        small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        fg_mask = bg_sub.apply(gray)
        diff_mask = None
        if prev_gray is not None and prev_gray.shape == gray.shape:
            diff = cv2.absdiff(prev_gray, gray)
            _, diff_mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        ratio = cv2.countNonZero(fg_mask) / (320.0 * 240.0)
        return ratio, fg_mask, diff_mask, gray

    def _motion_ratio(self, bg_sub, frame: np.ndarray) -> float:
        """Apply MOG2 on a downscaled gray frame and return changed-pixel ratio."""
        ratio, _, _, _ = self._motion_analysis(bg_sub, frame)
        return ratio

    def _detect_loop(self):
        """Main detection loop processing both camera feeds continuously."""
        cycle = 0
        while True:
            cycle += 1
            try:
                frame1 = self.grabber1.get_frame()
                frame2 = self.grabber2.get_frame()

                s1 = self.grabber1._get_source()
                s2 = self.grabber2._get_source()

                if frame2 is None and frame1 is not None:
                    if s1 == s2 or not s2:
                        frame2 = frame1.copy()
                elif frame1 is None and frame2 is not None:
                    if s1 == s2 or not s1:
                        frame1 = frame2.copy()

                ph1_used = (frame1 is None)
                ph2_used = (frame2 is None)

                if ph1_used:
                    src1 = s1 or "None"
                    frame1 = self._make_standby_frame("Entry Camera", f"Offline ({src1})")
                if ph2_used:
                    src2 = s2 or "None"
                    frame2 = self._make_standby_frame("Shelf Camera", f"Offline ({src2})")

                ratio1 = 0.0 if ph1_used else self._motion_ratio(self.bg_sub1, frame1)
                if ph2_used:
                    ratio2, fg_mask2, diff_mask2 = 0.0, None, None
                else:
                    ratio2, fg_mask2, diff_mask2, self._prev_gray2 = self._motion_analysis(
                        self.bg_sub2, frame2, getattr(self, "_prev_gray2", None)
                    )
                moving1 = ratio1 >= MOTION_THRESH
                moving2 = ratio2 >= MOTION_THRESH

                from services.latency_profiler import get_latency_profiler
                _prof = get_latency_profiler()
                _bench = get_benchmark_logger()
                _track_extra = {"device": "cpu"} if getattr(app_config, "FORCE_CPU_ONLY", False) else {}

                _t_det1_ns = time.perf_counter_ns()
                _t_det1_pc = time.perf_counter()
                res1 = _cam1_model.track(frame1, persist=True, tracker="bytetrack.yaml", classes=[0],
                                         imgsz=YOLO_IMGSZ, conf=YOLO_CONF, iou=0.45, verbose=False, **_track_extra) if not ph1_used else None
                if not ph1_used:
                    _prof.record_stage("det_track_cam1", time.perf_counter_ns() - _t_det1_ns)
                    _bench.log_stage("detection_tracking_ms", (time.perf_counter() - _t_det1_pc) * 1000.0, camera="cam1")

                _t_det2_ns = time.perf_counter_ns()
                _t_det2_pc = time.perf_counter()
                res2 = _get_cam2_model().track(frame2, persist=True, tracker="bytetrack.yaml", classes=[0, 39, 41, 46, 47, 48],
                                         imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False, **_track_extra) if not ph2_used else None
                drink_objs = _detect_drinks_in_roi(
                    frame2, _track_extra, allow_coco_fallback=(cycle % 3 == 0)
                ) if not ph2_used else []
                if not ph2_used:
                    _prof.record_stage("det_track_cam2", time.perf_counter_ns() - _t_det2_ns)
                    _bench.log_stage("detection_tracking_ms", (time.perf_counter() - _t_det2_pc) * 1000.0, camera="cam2")
                if self.fusion_runtime and getattr(self.fusion_runtime, "recorder", None):
                    if not ph1_used:
                        self.fusion_runtime.recorder.record_frame("cam1", frame1)
                    if not ph2_used:
                        self.fusion_runtime.recorder.record_frame("cam2", frame2)
                r1 = res1[0] if res1 else None
                r2 = res2[0] if res2 else None

                with self._det_lock:
                    self._state["cam1"].update({
                        "badge": "MOTION | DETECTING" if moving1 else "DETECTING",
                        "bcolor": (56, 255, 56) if moving1 else (130, 130, 130),
                    })
                    self._state["cam2"].update({
                        "badge": "MOTION | DETECTING" if moving2 else "DETECTING",
                        "bcolor": (56, 255, 56) if moving2 else (130, 130, 130),
                    })

                ann1 = self._parse_and_draw(r1, frame1, "ENTRY CAM",
                                             cam_key="cam1", is_entry=self.is_entry1) if not ph1_used else frame1
                ann2 = self._parse_and_draw(r2, frame2, "SHELF CAM",
                                             cam_key="cam2", is_entry=False, extra_objects=drink_objs,
                                             fg_mask=fg_mask2, diff_mask=diff_mask2) if not ph2_used else frame2

                with self._frame_lock:
                    self._ann_frame1 = ann1
                    self._ann_frame2 = ann2
                self.entry_face_mgr.clean_stale_tracks(max_age_seconds=5.0)
                self.reid_engine.clean_stale_tracks()
                self.pose_mgr.clean_stale()

            except Exception as e:
                print(f"[BATCHED] detect_loop error (thread kept alive): {e}")
                time.sleep(0.1)

    def _parse_and_draw(self, result, frame: np.ndarray, cam_title: str,
                        cam_key: str, is_entry: bool, extra_objects: Optional[list] = None,
                        fg_mask: Optional[np.ndarray] = None,
                        diff_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Parse tracker output, perform identification/re-ID, and render bounding boxes."""
        boxes_out = []
        tracks_out = {}
        detected_objects = []
        person_boxes = []

        def _record_box(bbox_tuple: tuple, lbl: str, raw_lbl: str, conf_val: float, pid: Optional[str]):
            ox1, oy1, ox2, oy2 = map(int, bbox_tuple)
            detected_objects.append({
                "bbox": (ox1, oy1, ox2, oy2),
                "label": lbl,
                "raw_label": raw_lbl,
                "conf": conf_val,
                "product_id": pid,
            })
            boxes_out.append({
                "track_id": -2,
                "bbox": (ox1, oy1, ox2, oy2),
                "pos": ((ox1 + ox2) / 2.0, (oy1 + oy2) / 2.0),
                "cust_id": lbl.upper(),
                "color": (255, 200, 0),
                "badge": f"{lbl} ({conf_val:.2f})",
                "is_object": True,
                "product_id": pid,
            })

        def _drop_overlapping_objects(target_pid: str, ref_bbox: tuple) -> None:
            nonlocal detected_objects, boxes_out
            detected_objects = [
                o for o in detected_objects
                if not (o.get("product_id") == target_pid and _boxes_overlap(o["bbox"], ref_bbox))
            ]
            boxes_out = [
                b for b in boxes_out
                if not (b.get("is_object") and b.get("product_id") == target_pid and _boxes_overlap(b["bbox"], ref_bbox))
            ]

        if not is_entry and extra_objects:
            for obj in extra_objects:
                _record_box(
                    obj["bbox"],
                    str(obj["label"]),
                    str(obj.get("raw_label", obj["label"])),
                    float(obj.get("conf", 0.0)),
                    obj.get("product_id"),
                )

        if result is not None and result.boxes is not None:
            drink_labels = getattr(app_config, "DRINK_DETECT_LABELS", ())
            for box in result.boxes:
                cls_id = int(box.cls.item()) if hasattr(box, "cls") and box.cls is not None else 0
                if not is_entry and cls_id != 0:
                    ox1, oy1, ox2, oy2 = map(int, box.xyxy[0].tolist())
                    coco_bbox = (ox1, oy1, ox2, oy2)
                    label = _get_cam2_model().names.get(cls_id, f"obj_{cls_id}")
                    conf = float(box.conf.item()) if hasattr(box, "conf") and box.conf is not None else 0.0
                    raw_label = str(label)
                    product_id = None
                    if cls_id == 41 or any(lbl in raw_label.lower() for lbl in drink_labels):
                        product_id = "PRODUCT_005"
                        raw_label = "can" if cls_id == 41 else raw_label
                        label = f"{app_config.PRODUCT_005_NAME} ({raw_label})"
                    elif cls_id == 39:
                        product_id = "PRODUCT_001"

                    # Arbitrate overlapping COCO bottle/cup boxes against custom drink_can detections
                    if product_id == "PRODUCT_005":
                        if any(
                            prev.get("product_id") == "PRODUCT_005" and _boxes_overlap(coco_bbox, prev["bbox"])
                            for prev in detected_objects
                        ):
                            continue
                        overlapping_bottles = [
                            prev for prev in detected_objects
                            if prev.get("product_id") == "PRODUCT_001" and _boxes_overlap(coco_bbox, prev["bbox"])
                        ]
                        if overlapping_bottles:
                            max_bottle_conf = max(float(p.get("conf", 0.0)) for p in overlapping_bottles)
                            if bottle_beats_soda(max_bottle_conf, conf, min_conf=SIMULTANEOUS_BOTTLE_MIN_CONF):
                                continue
                            _drop_overlapping_objects("PRODUCT_001", coco_bbox)
                    elif product_id == "PRODUCT_001":
                        overlapping_sodas = [
                            prev for prev in detected_objects
                            if prev.get("product_id") == "PRODUCT_005" and _boxes_overlap(coco_bbox, prev["bbox"])
                        ]
                        if overlapping_sodas:
                            max_soda_conf = max(float(p.get("conf", 0.0)) for p in overlapping_sodas)
                            if bottle_beats_soda(conf, max_soda_conf, min_conf=SIMULTANEOUS_BOTTLE_MIN_CONF):
                                # Strong COCO bottle beats weak drink_can false positive (e.g. clear water bottle)
                                _drop_overlapping_objects("PRODUCT_005", coco_bbox)
                            else:
                                continue
                        overlapping_same_bottle = [
                            prev for prev in detected_objects
                            if prev.get("product_id") == "PRODUCT_001" and _boxes_overlap(coco_bbox, prev["bbox"])
                        ]
                        if overlapping_same_bottle:
                            if max(float(p.get("conf", 0.0)) for p in overlapping_same_bottle) >= conf:
                                continue
                            _drop_overlapping_objects("PRODUCT_001", coco_bbox)

                    _record_box(coco_bbox, label, raw_label, conf, product_id)
                else:
                    person_boxes.append(box)

        if not is_entry:
            now_mono = time.monotonic()
            holdover_s = float(getattr(app_config, "SODA_DETECTION_HOLDOVER_SECONDS", 1.2))
            bottle_holdover_s = float(getattr(app_config, "BOTTLE_DETECTION_HOLDOVER_SECONDS", 0.8))
            with self._det_lock:
                cam2_state = self._state.setdefault("cam2", {})
                cached_soda = list(cam2_state.get("_soda_holdover_objs") or [])
                cached_ts = float(cam2_state.get("_soda_holdover_ts") or 0.0)
                cached_bottles = list(cam2_state.get("_bottle_holdover_objs") or [])
                cached_bottle_ts = float(cam2_state.get("_bottle_holdover_ts") or 0.0)

            # Invalidate holdovers immediately once the corresponding pickup is weight-confirmed
            if self.state_mgr and hasattr(self.state_mgr, "get_last_confirmed_taken"):
                confirmed = self.state_mgr.get_last_confirmed_taken()
                if confirmed:
                    confirmed_pid = (confirmed.get("product") or {}).get("product_id")
                    confirmed_ts = float(confirmed.get("timestamp", 0.0) or 0.0)
                    if confirmed_pid == "PRODUCT_005" and confirmed_ts >= cached_ts:
                        cached_soda = []
                        cached_ts = 0.0
                        with self._det_lock:
                            self._state["cam2"]["_soda_holdover_objs"] = []
                            self._state["cam2"]["_soda_holdover_ts"] = 0.0
                    elif confirmed_pid == "PRODUCT_001" and confirmed_ts >= cached_bottle_ts:
                        cached_bottles = []
                        cached_bottle_ts = 0.0
                        with self._det_lock:
                            self._state["cam2"]["_bottle_holdover_objs"] = []
                            self._state["cam2"]["_bottle_holdover_ts"] = 0.0

            cur_bottles = [o for o in detected_objects if o.get("product_id") == "PRODUCT_001"]
            cur_soda = [o for o in detected_objects if o.get("product_id") == "PRODUCT_005"]

            # If a recent high-confidence Water Bottle was seen and drops for a frame, don't let a weak (<0.40)
            # overlapping drink_can flicker flip it to Soda Can.
            if (
                not cur_bottles
                and cur_soda
                and cached_bottles
                and bottle_holdover_s > 0
                and (now_mono - cached_bottle_ts) <= bottle_holdover_s
            ):
                for s_obj in list(cur_soda):
                    s_conf = float(s_obj.get("conf", 0.0))
                    if s_conf >= 0.40:
                        continue
                    overlapping_cached_b = [
                        b for b in cached_bottles if _boxes_overlap(s_obj["bbox"], b["bbox"])
                    ]
                    if overlapping_cached_b:
                        max_cb_conf = max(float(b.get("conf", 0.0)) for b in overlapping_cached_b)
                        if bottle_beats_soda(max_cb_conf, s_conf):
                            _drop_overlapping_objects("PRODUCT_005", s_obj["bbox"])
                            for cb in overlapping_cached_b:
                                _record_box(
                                    cb["bbox"],
                                    str(cb["label"]),
                                    str(cb.get("raw_label", cb["label"])),
                                    float(cb.get("conf", 0.0)),
                                    "PRODUCT_001",
                                )
                            break
                cur_bottles = [o for o in detected_objects if o.get("product_id") == "PRODUCT_001"]
                cur_soda = [o for o in detected_objects if o.get("product_id") == "PRODUCT_005"]

            min_bottle_override = float(getattr(app_config, "BOTTLE_OVERRIDE_MIN_CONF", 0.60))
            if cached_bottles and (now_mono - cached_bottle_ts) > bottle_holdover_s:
                with self._det_lock:
                    self._state["cam2"]["_bottle_holdover_objs"] = []
                    self._state["cam2"]["_bottle_holdover_ts"] = 0.0

            # Clear stale weak soda holdover if a high-confidence Water Bottle clearly overrides it
            if not cur_soda and cached_soda and cur_bottles:
                for b_obj in cur_bottles:
                    overlapping_cached = [
                        s for s in cached_soda if _boxes_overlap(b_obj["bbox"], s["bbox"])
                    ]
                    if overlapping_cached:
                        max_cs_conf = max(float(s.get("conf", 0.0)) for s in overlapping_cached)
                        if bottle_beats_soda(float(b_obj.get("conf", 0.0)), max_cs_conf):
                            cached_soda = []
                            cached_ts = 0.0
                            with self._det_lock:
                                self._state["cam2"]["_soda_holdover_objs"] = []
                                self._state["cam2"]["_soda_holdover_ts"] = 0.0
                            break

            restored_bottle_from_holdover = False
            if cur_soda:
                with self._det_lock:
                    self._state["cam2"]["_soda_holdover_objs"] = [dict(o) for o in cur_soda]
                    self._state["cam2"]["_soda_holdover_ts"] = now_mono
                    if any(float(o.get("conf", 0.0)) >= 0.40 for o in cur_soda):
                        self._state["cam2"]["_bottle_holdover_objs"] = []
                        self._state["cam2"]["_bottle_holdover_ts"] = 0.0
            elif cached_soda and holdover_s > 0 and (now_mono - cached_ts) <= holdover_s and (not cached_bottles or cached_ts >= cached_bottle_ts):
                # Bridge brief detection dropouts / hand occlusion and suppress misclassified COCO bottle overlap
                for s_obj in cached_soda:
                    _drop_overlapping_objects("PRODUCT_001", s_obj["bbox"])
                    _record_box(
                        s_obj["bbox"],
                        str(s_obj["label"]),
                        str(s_obj.get("raw_label", s_obj["label"])),
                        float(s_obj.get("conf", 0.0)),
                        "PRODUCT_005",
                    )
            elif not cur_bottles and cached_bottles and bottle_holdover_s > 0 and (now_mono - cached_bottle_ts) <= bottle_holdover_s:
                # Bridge brief Water Bottle dropouts during hand reach/occlusion so bounding box does not vanish
                restored_bottle_from_holdover = True
                for b_obj in cached_bottles:
                    _record_box(
                        b_obj["bbox"],
                        str(b_obj["label"]),
                        str(b_obj.get("raw_label", b_obj["label"])),
                        float(b_obj.get("conf", 0.0)),
                        "PRODUCT_001",
                    )
            elif cached_soda and (now_mono - cached_ts) > holdover_s:
                with self._det_lock:
                    self._state["cam2"]["_soda_holdover_objs"] = []
                    self._state["cam2"]["_soda_holdover_ts"] = 0.0

            if not restored_bottle_from_holdover:
                surviving_strong_bottles = [
                    o for o in detected_objects
                    if o.get("product_id") == "PRODUCT_001" and float(o.get("conf", 0.0)) >= min_bottle_override
                ]
                if surviving_strong_bottles:
                    with self._det_lock:
                        self._state["cam2"]["_bottle_holdover_objs"] = [dict(o) for o in surviving_strong_bottles]
                        self._state["cam2"]["_bottle_holdover_ts"] = now_mono

            if self.fusion_runtime and hasattr(self.fusion_runtime, "record_vision_objects"):
                self.fusion_runtime.record_vision_objects(detected_objects, timestamp=now_mono)

            hand_reach = _detect_hand_reach_in_roi(frame, fg_mask, diff_mask, get_shelf_roi())
            with self._det_lock:
                cam2_state = self._state.setdefault("cam2", {})
                if hand_reach is not None:
                    cam2_state["_hand_reach_holdover"] = dict(hand_reach)
                    cam2_state["_hand_reach_ts"] = now_mono
                else:
                    cached_hand = cam2_state.get("_hand_reach_holdover")
                    cached_hand_ts = float(cam2_state.get("_hand_reach_ts") or 0.0)
                    if cached_hand is not None and (now_mono - cached_hand_ts) <= 0.5:
                        hand_reach = dict(cached_hand)
                    else:
                        cam2_state["_hand_reach_holdover"] = None
                        cam2_state["_hand_reach_ts"] = 0.0
        else:
            hand_reach = None

        if person_boxes:

            if is_entry:
                entry_candidates = []
                for box in person_boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    if box.id is None:
                        entry_candidates.append({
                            "tid": None,
                            "bbox": (x1, y1, x2, y2),
                            "disp_cid": "YOLO",
                            "color": (0, 215, 255),
                            "badge": "NO TRACK ID",
                            "is_verified": False,
                        })
                    else:
                        tid = int(box.id.item())
                        disp_cid, color, badge = self.entry_face_mgr.get_display_info(tid)
                        is_verified = bool(disp_cid) and not disp_cid.startswith(("TRACK_", "YOLO", "UNREGISTERED"))
                        entry_candidates.append({
                            "tid": tid,
                            "bbox": (x1, y1, x2, y2),
                            "disp_cid": disp_cid,
                            "color": color,
                            "badge": badge,
                            "is_verified": is_verified,
                        })

                for cand in suppress_duplicate_entry_boxes(entry_candidates):
                    tid = cand["tid"]
                    x1, y1, x2, y2 = cand["bbox"]
                    if tid is None:
                        boxes_out.append({
                            "track_id": -1,
                            "bbox": (x1, y1, x2, y2),
                            "pos": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                            "cust_id": "YOLO",
                            "color": (0, 215, 255),
                            "badge": "NO TRACK ID",
                        })
                        continue

                    self.entry_face_mgr.process_track_frame(frame, (x1, y1, x2, y2), tid)
                    disp_cid, color, badge = self.entry_face_mgr.get_display_info(tid)
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                    # Exit ROI detection (bbox center + dwell-time check)
                    if disp_cid and not disp_cid.startswith(("TRACK_", "YOLO")):
                        if not disp_cid.startswith("UNREGISTERED"):
                            self.reid_engine.touch_customer(disp_cid)
                            if self.state_mgr:
                                self.state_mgr.update_last_seen(customer_id=disp_cid)
                        dwell_met, dwell_s = check_exit_dwell(f"{tid}:{disp_cid}", (x1, y1, x2, y2))
                        if dwell_met:
                            try:
                                from services.session_service import handle_exit_detection
                                from database.connection import app_context_guard
                                with app_context_guard():
                                    exit_res = handle_exit_detection(disp_cid, self.state_mgr)
                                    if exit_res.get("exit_allowed"):
                                        badge = "EXIT ALLOWED"
                                    else:
                                        badge = "EXIT BLOCKED"
                            except Exception:
                                pass
                        elif dwell_s > 0.0:
                            req_s = getattr(app_config, "EXIT_ROI_DWELL_SECONDS", 1.75)
                            badge = f"EXITING ({dwell_s:.1f}/{req_s:.1f}s)"

                    tracks_out[tid] = (cx, cy)
                    boxes_out.append({
                        "track_id": tid,
                        "bbox": (x1, y1, x2, y2),
                        "pos": (cx, cy),
                        "cust_id": disp_cid,
                        "color": color,
                        "badge": badge,
                        "pose_info": None,
                    })
                person_boxes = []

            active_cam2_tids = (
                {
                    int(b.id.item()) + CAM2_TRACK_OFFSET
                    for b in person_boxes
                    if b.id is not None
                }
                if not is_entry
                else None
            )

            for box in person_boxes:
                if box.id is None:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    boxes_out.append({
                        "track_id": -1,
                        "bbox": (x1, y1, x2, y2),
                        "pos": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                        "cust_id": "YOLO",
                        "color": (0, 215, 255),
                        "badge": "NO TRACK ID",
                    })
                    continue
                raw_tid = int(box.id.item())
                tid = raw_tid if is_entry else raw_tid + CAM2_TRACK_OFFSET
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                pose_info = None

                if is_entry:
                    self.entry_face_mgr.process_track_frame(frame, (x1, y1, x2, y2), tid)
                    disp_cid, color, badge = self.entry_face_mgr.get_display_info(tid)

                    # Exit ROI detection (bbox center + dwell-time check)
                    if disp_cid and not disp_cid.startswith(("TRACK_", "YOLO")):
                        if not disp_cid.startswith("UNREGISTERED"):
                            self.reid_engine.touch_customer(disp_cid)
                            if self.state_mgr:
                                self.state_mgr.update_last_seen(customer_id=disp_cid)
                        dwell_met, dwell_s = check_exit_dwell(f"{tid}:{disp_cid}", (x1, y1, x2, y2))
                        if dwell_met:
                            try:
                                from services.session_service import handle_exit_detection
                                from database.connection import app_context_guard
                                with app_context_guard():
                                    exit_res = handle_exit_detection(disp_cid, self.state_mgr)
                                    if exit_res.get("exit_allowed"):
                                        badge = "EXIT ALLOWED"
                                    else:
                                        badge = "EXIT BLOCKED"
                            except Exception:
                                pass
                        elif dwell_s > 0.0:
                            req_s = getattr(app_config, "EXIT_ROI_DWELL_SECONDS", 1.75)
                            badge = f"EXITING ({dwell_s:.1f}/{req_s:.1f}s)"
                else:
                    disp_cid, badge = self.reid_engine.associate_cam2_track(
                        frame, (x1, y1, x2, y2), tid, f"CAM2-T{raw_tid}", self.state_mgr,
                        active_track_ids=active_cam2_tids,
                    )

                    # Link cam2 track to customer and session ONLY if Re-ID successfully matched a verified customer
                    is_verified_cust = bool(disp_cid) and not disp_cid.startswith(("CAM2-", "TRACK_", "YOLO", "UNREGISTERED"))
                    if is_verified_cust:
                        cust_id = disp_cid
                        sess_id = self.state_mgr.get_session_for_customer(cust_id) if self.state_mgr else None
                        if self.state_mgr and sess_id:
                            self.state_mgr.link_cam2_track(tid, cust_id, sess_id)
                    else:
                        cust_id = None
                        sess_id = None

                    color = get_customer_color(disp_cid)

                    # --- Shelf ROI and proximity check ---
                    from services.shelf_roi_service import is_person_near_shelf
                    in_shelf = is_person_in_shelf_roi((x1, y1, x2, y2), threshold=0.05) or is_person_near_shelf((x1, y1, x2, y2), margin=120)

                    # If Re-ID is still collecting or saw only a partial arm/sleeve crop, attribute to the sole
                    # active verified customer only when this track is actively reaching/near SHELF_ROI.
                    if not is_verified_cust and in_shelf and badge != "ALREADY ASSIGNED" and self.state_mgr:
                        sole_cid, sole_sid = _resolve_sole_active_customer(self.state_mgr)
                        if sole_cid and sole_sid:
                            cust_id = sole_cid
                            sess_id = sole_sid
                            disp_cid = sole_cid
                            is_verified_cust = True
                            badge = "ACTIVE SHOPPER"
                            color = get_customer_color(disp_cid)
                            self.state_mgr.link_cam2_track(tid, cust_id, sess_id)

                    # --- Pose inference & Shelf interaction detection ---
                    pose_info = self.pose_mgr.get_display_info(tid, self.state_mgr)
                    if in_shelf:
                        self.pose_mgr.update_roi_status(tid, True, cust_id, sess_id)
                        if self.pose_mgr.should_run_pose(tid, True):
                            state_res, _ = self.pose_mgr.run_pose_inference(
                                frame, (x1, y1, x2, y2), tid,
                                customer_id=cust_id, session_id=sess_id,
                                detected_objects=detected_objects,
                            )
                            # NOTE: Pose interaction tracks REACHING / GRABBING status and active product.
                            # Actual item pickup and cart addition strictly require weight change confirmation
                            # via process_weight_event().
                            if self.state_mgr:
                                self.pose_mgr.sync_to_state_manager(tid, self.state_mgr)
                        elif self.state_mgr and cust_id:
                            self.pose_mgr.sync_to_state_manager(tid, self.state_mgr)
                        pose_info = self.pose_mgr.get_display_info(tid, self.state_mgr)
                        pose_age = time.monotonic() - float(pose_info.get("last_pose_timestamp", 0.0) or 0.0)
                        lw_pt = pose_info.get("left_wrist")
                        rw_pt = pose_info.get("right_wrist")
                        if self.fusion_runtime and cust_id:
                            if pose_age < 0.5 and (lw_pt is not None or rw_pt is not None):
                                wrist_conf = max(
                                    float(pose_info.get("left_wrist_conf", 0.0) or 0.0),
                                    float(pose_info.get("right_wrist_conf", 0.0) or 0.0),
                                ) or 0.9
                                self.fusion_runtime.ingest_pose(
                                    cust_id,
                                    lw_pt,
                                    rw_pt,
                                    confidence=max(0.55, wrist_conf),
                                    detected_objects=detected_objects,
                                    in_shelf=True,
                                )
                            elif hand_reach is not None:
                                self.fusion_runtime.ingest_pose(
                                    cust_id,
                                    hand_reach["point"],
                                    None,
                                    confidence=0.85,
                                    detected_objects=detected_objects,
                                    in_shelf=True,
                                )
                            else:
                                self.fusion_runtime.ingest_pose(
                                    cust_id,
                                    None,
                                    None,
                                    detected_objects=detected_objects,
                                    in_shelf=True,
                                )
                    else:
                        self.pose_mgr.update_roi_status(tid, False, cust_id, sess_id)
                        if self.state_mgr:
                            self.pose_mgr.sync_to_state_manager(tid, self.state_mgr)
                        pose_info = self.pose_mgr.get_display_info(tid, self.state_mgr)
                        if self.fusion_runtime and cust_id:
                            self.fusion_runtime.ingest_pose(
                                cust_id, None, None, detected_objects=detected_objects
                            )

                    # Build enhanced badge
                    badge_parts = []
                    if is_verified_cust:
                        badge_parts.append(badge)
                    elif badge:
                        badge_parts.append(badge)

                    if pose_info.get("interaction_status"):
                        badge_parts.append(pose_info["interaction_status"])
                    elif in_shelf:
                        badge_parts.append("NEAR SHELF")

                    badge = " | ".join(badge_parts) if badge_parts else badge

                tracks_out[tid] = (cx, cy)
                boxes_out.append({
                    "track_id": tid,
                    "bbox": (x1, y1, x2, y2),
                    "pos": (cx, cy),
                    "cust_id": disp_cid,
                    "color": color,
                    "badge": badge,
                    "pose_info": pose_info if not is_entry else None,
                })
        elif not is_entry and hand_reach is not None:
            # Hand/arm-only reach into SHELF_ROI when YOLO misses a full-body person box
            sole_cid, sole_sid = _resolve_sole_active_customer(self.state_mgr)
            reach_pt = hand_reach["point"]
            reach_bbox = hand_reach["bbox"]
            hand_pose_info = None
            if self.pose_mgr is not None and frame is not None and frame.size > 0:
                if self.pose_mgr.should_run_pose(CAM2_HAND_TRACK_ID, True):
                    self.pose_mgr.run_pose_inference(
                        frame,
                        (0, 0, frame.shape[1], frame.shape[0]),
                        CAM2_HAND_TRACK_ID,
                        customer_id=sole_cid,
                        session_id=sole_sid,
                        detected_objects=detected_objects,
                    )
                hand_pose_info = self.pose_mgr.get_display_info(CAM2_HAND_TRACK_ID, self.state_mgr)
                if hand_pose_info and hand_pose_info.get("active_wrist"):
                    reach_pt = hand_pose_info["active_wrist"]

            if not hand_pose_info or not hand_pose_info.get("active_wrist"):
                hand_pose_info = {
                    "left_wrist": reach_pt,
                    "right_wrist": None,
                    "active_wrist": reach_pt,
                    "active_product": None,
                    "phase": "REACHING",
                    "interaction_status": "HAND REACH",
                }

            hx1, hy1, hx2, hy2 = reach_bbox
            tracks_out[CAM2_HAND_TRACK_ID] = reach_pt
            boxes_out.append({
                "track_id": CAM2_HAND_TRACK_ID,
                "bbox": (hx1, hy1, hx2, hy2),
                "pos": reach_pt,
                "cust_id": sole_cid or "HAND_REACH",
                "color": (0, 220, 120),
                "badge": "HAND REACH | ZONE A",
                "pose_info": hand_pose_info,
            })

            if sole_cid and sole_sid:
                if self.state_mgr:
                    self.state_mgr.link_cam2_track(CAM2_HAND_TRACK_ID, sole_cid, sole_sid)
                    self.state_mgr.set_pose_state(
                        CAM2_HAND_TRACK_ID,
                        {
                            "cam2_track_id": CAM2_HAND_TRACK_ID,
                            "customer_id": sole_cid,
                            "session_id": sole_sid,
                            "inside_shelf_roi": True,
                            "wrist_in_shelf": True,
                            "interaction_status": "REACHING (Zone A)",
                            "interaction_score": 0.90,
                            "last_interaction_time": time.time(),
                            "phase": "REACHING",
                        },
                    )
                if self.fusion_runtime:
                    self.fusion_runtime.ingest_pose(
                        sole_cid,
                        reach_pt,
                        None,
                        confidence=0.85,
                        detected_objects=detected_objects,
                        in_shelf=True,
                    )
        elif not is_entry and self.state_mgr:
            if self.state_mgr.get_customer_for_cam2_track(CAM2_HAND_TRACK_ID):
                self.state_mgr.unlink_cam2_track(CAM2_HAND_TRACK_ID)

        with self._det_lock:
            self._state[cam_key].update({
                "boxes": boxes_out,
                "tracks": tracks_out,
                "detected_objects": detected_objects if not is_entry else [],
            })

        return _draw_boxes(frame, boxes_out, cam_title, self.state_mgr, self.entry_face_mgr)


class VisionSystem:
    """Facade managing camera grabbers and batched detection pipeline."""

    def __init__(self, state_manager=None, fusion_runtime=None):
        self.state_mgr = state_manager

        self.grabber1 = CameraGrabber("Entry Camera", config_key="entry_camera")
        self.grabber2 = CameraGrabber("Shelf Camera", config_key="shelf_camera", peer_grabber=self.grabber1)

        self.detector = BatchedDetector(
            self.grabber1, self.grabber2,
            is_entry1=True,
            state_mgr=state_manager,
            fusion_runtime=fusion_runtime,
        )

        self.entry_stream = self
        self.shelf_stream = self

        self.grabber1.start()
        self.grabber2.start()
        self.detector.start()

        print("[VISION] Pipeline LIVE — single batched YOLO model, motion-gated per-cam.")

    def entry_get_jpeg(self):
        return self.detector.get_jpeg1()

    def shelf_get_jpeg(self):
        return self.detector.get_jpeg2()

    def get_jpeg(self, cam_id: int = 1):
        return self.detector.get_jpeg1() if cam_id == 1 else self.detector.get_jpeg2()

    def process_entry_camera(self, frame: np.ndarray) -> np.ndarray:
        """Synchronously process a single entry camera frame."""
        _track_extra = {"device": "cpu"} if getattr(app_config, "FORCE_CPU_ONLY", False) else {}
        _t0 = time.perf_counter()
        results = _cam1_model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=[0],
            imgsz=YOLO_IMGSZ, conf=YOLO_CONF, iou=0.45, verbose=False, **_track_extra,
        )
        get_benchmark_logger().log_stage(
            "detection_tracking_ms", (time.perf_counter() - _t0) * 1000.0, camera="cam1"
        )
        return self.detector._parse_and_draw(
            results[0] if results else None, frame, "ENTRY CAM", cam_key="cam1", is_entry=True
        )

    def process_shelf_camera(self, frame: np.ndarray) -> np.ndarray:
        """Synchronously process a single shelf camera frame."""
        _track_extra = {"device": "cpu"} if getattr(app_config, "FORCE_CPU_ONLY", False) else {}
        _t0 = time.perf_counter()
        results = _get_cam2_model().track(
            frame, persist=True, tracker="bytetrack.yaml", classes=[0, 39, 41, 46, 47, 48],
            imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False, **_track_extra,
        )
        drink_objs = _detect_drinks_in_roi(frame, _track_extra, allow_coco_fallback=True)
        get_benchmark_logger().log_stage(
            "detection_tracking_ms", (time.perf_counter() - _t0) * 1000.0, camera="cam2"
        )
        return self.detector._parse_and_draw(
            results[0] if results else None, frame, "SHELF CAM", cam_key="cam2", is_entry=False, extra_objects=drink_objs
        )

    def get_latest_shelf_tracks(self) -> dict:
        """Return the latest tracked customer positions on Camera 2."""
        return self.detector.get_tracks2()

    def get_shelf_matrix_status(self) -> dict:
        """Return structured real-time shelf zone matrix state."""
        return self.detector.get_shelf_matrix_status()

