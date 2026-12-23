"""Shelf interaction ROI geometry helpers."""

import logging
import threading
import time
from typing import Tuple, Optional, Dict

import config

logger = logging.getLogger(__name__)


def get_shelf_roi() -> Tuple[int, int, int, int]:
    """Return the configured shelf ROI as (x1, y1, x2, y2)."""
    return config.SHELF_ROI


def get_exit_roi() -> Tuple[int, int, int, int]:
    """Return the configured exit ROI as (x1, y1, x2, y2)."""
    return config.EXIT_ROI


def calculate_bbox_iou(bbox_a: Tuple[int, int, int, int],
                       bbox_b: Tuple[int, int, int, int]) -> float:
    """Calculate Intersection over Union between two bounding boxes.

    Each bbox is (x1, y1, x2, y2).
    """
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    intersection = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - intersection

    return intersection / max(1, union)


def calculate_person_roi_overlap(person_bbox: Tuple[int, int, int, int],
                                  roi_bbox: Tuple[int, int, int, int]) -> float:
    """Calculate intersection-over-person-area overlap.

    Better than IoU for shelf ROI because the ROI is typically much larger
    than a person bounding box, so IoU would always be small.

    Returns:
        Fraction of person_bbox area that overlaps with roi_bbox. Value in [0.0, 1.0].
    """
    px1, py1, px2, py2 = person_bbox
    rx1, ry1, rx2, ry2 = roi_bbox

    ix1 = max(px1, rx1)
    iy1 = max(py1, ry1)
    ix2 = min(px2, rx2)
    iy2 = min(py2, ry2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    intersection = (ix2 - ix1) * (iy2 - iy1)
    person_area = max(1, (px2 - px1) * (py2 - py1))

    return intersection / person_area


def is_person_in_shelf_roi(bbox: Tuple[int, int, int, int],
                            threshold: Optional[float] = None) -> bool:
    """Check if a person's bounding box overlaps sufficiently with shelf ROI."""
    if threshold is None:
        threshold = config.SHELF_ROI_OVERLAP_THRESHOLD
    roi = get_shelf_roi()
    overlap = calculate_person_roi_overlap(bbox, roi)
    return overlap >= threshold


def is_person_near_shelf(bbox: Tuple[int, int, int, int], margin: int = 80) -> bool:
    """Check if a person's bounding box is within proximity margin of shelf ROI."""
    px1, py1, px2, py2 = bbox
    rx1, ry1, rx2, ry2 = get_shelf_roi()

    expanded_roi = (rx1 - margin, ry1 - margin, rx2 + margin, ry2 + margin)
    ix1 = max(px1, expanded_roi[0])
    iy1 = max(py1, expanded_roi[1])
    ix2 = min(px2, expanded_roi[2])
    iy2 = min(py2, expanded_roi[3])

    return (ix2 > ix1) and (iy2 > iy1)


def get_shelf_zones() -> list:
    """Return single shelf zone matrix with zone identifier and product metadata."""
    rx1, ry1, rx2, ry2 = get_shelf_roi()

    meta = {
        "product_id": "PRODUCT_001",
        "name": config.PRODUCT_001_NAME,
        "price": f"{config.CURRENCY_SYMBOL}{config.PRODUCT_001_PRICE:.2f}",
        "price_val": config.PRODUCT_001_PRICE,
        "unit_weight_g": config.PRODUCT_001_UNIT_WEIGHT_G,
        "weight_tolerance_g": config.PRODUCT_001_WEIGHT_TOLERANCE_G,
        "coco": ["bottle"],
    }

    try:
        from database.models import Product
        from database.connection import app_context_guard
        with app_context_guard():
            p = Product.query.filter_by(product_id=meta["product_id"], active=True).first()
            if not p:
                p = Product.query.filter_by(active=True).first()
            if p:
                meta["name"] = p.name
                meta["price"] = f"{config.CURRENCY_SYMBOL}{float(p.price):.2f}"
                meta["price_val"] = float(p.price)
                meta["unit_weight_g"] = float(p.unit_weight_g)
                meta["weight_tolerance_g"] = float(
                    getattr(p, "weight_tolerance_g", None) or config.PRODUCT_001_WEIGHT_TOLERANCE_G
                )
                meta["product_id"] = p.product_id
    except Exception:
        pass

    return [{
        "zone_idx": 0,
        "zone_letter": "A",
        "zone_id": "Zone A",
        "bbox": (rx1, ry1, rx2, ry2),
        "product_id": meta["product_id"],
        "name": meta["name"],
        "price": meta["price"],
        "price_val": meta["price_val"],
        "unit_weight_g": meta["unit_weight_g"],
        "weight_tolerance_g": meta["weight_tolerance_g"],
        "coco": meta["coco"],
    }]


def is_person_in_exit_roi(bbox: Tuple[int, int, int, int],
                           threshold: Optional[float] = None) -> bool:
    """Check if a person's bounding-box center is inside the Exit ROI."""
    del threshold  # Kept for signature backward compatibility
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    rx1, ry1, rx2, ry2 = get_exit_roi()
    return (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)


class ExitDwellTracker:
    """Tracks continuous dwell duration inside EXIT_ROI per person track."""

    def __init__(self, grace_seconds: float = 0.35):
        self.grace_seconds = grace_seconds
        self._state: Dict[str, Dict[str, float]] = {}
        self._lock = threading.Lock()

    def check_dwell(
        self,
        track_key: str,
        bbox: Tuple[int, int, int, int],
        now: Optional[float] = None,
        dwell_seconds: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Update dwell state for a track and return (dwell_met, elapsed_seconds)."""
        ts = time.monotonic() if now is None else now
        required = float(
            config.EXIT_ROI_DWELL_SECONDS if dwell_seconds is None else dwell_seconds
        )
        in_roi = is_person_in_exit_roi(bbox)

        with self._lock:
            # Prune stale tracks older than 10 seconds
            stale = [k for k, v in self._state.items() if (ts - v["last_seen"]) > 10.0]
            for k in stale:
                self._state.pop(k, None)

            entry = self._state.get(track_key)
            if in_roi:
                if entry is None:
                    self._state[track_key] = {"enter_time": ts, "last_seen": ts}
                    return False, 0.0
                entry["last_seen"] = ts
                elapsed = max(0.0, ts - entry["enter_time"])
                return elapsed >= required, elapsed

            if entry is not None and (ts - entry["last_seen"]) > self.grace_seconds:
                self._state.pop(track_key, None)
            return False, 0.0

    def reset(self, track_key: Optional[str] = None) -> None:
        with self._lock:
            if track_key is None:
                self._state.clear()
            else:
                self._state.pop(track_key, None)


_exit_dwell_tracker = ExitDwellTracker()


def check_exit_dwell(
    track_key: str,
    bbox: Tuple[int, int, int, int],
    now: Optional[float] = None,
    dwell_seconds: Optional[float] = None,
) -> Tuple[bool, float]:
    """Check whether a person has dwelled inside EXIT_ROI long enough to trigger exit."""
    return _exit_dwell_tracker.check_dwell(
        track_key=track_key,
        bbox=bbox,
        now=now,
        dwell_seconds=dwell_seconds,
    )

