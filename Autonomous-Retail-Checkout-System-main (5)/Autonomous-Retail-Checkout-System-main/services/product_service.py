"""Product catalog and sensor-product mapping service."""

import logging
from typing import Optional, List, Dict

import config
from database.connection import db
from database.models import Product, SensorProductMapping

logger = logging.getLogger(__name__)


def get_product_by_id(product_id: str) -> Optional[Product]:
    """Retrieve a product by its product_id."""
    return Product.query.filter_by(product_id=product_id, active=True).first()


def get_product_for_sensor(sensor_id: str) -> Optional[Product]:
    """Look up the product mapped to a given sensor_id."""
    mapping = SensorProductMapping.query.filter_by(
        sensor_id=sensor_id, active=True
    ).first()
    if not mapping:
        logger.warning(f"[PRODUCT] No active mapping for sensor {sensor_id}")
        return None
    product = get_product_by_id(mapping.product_id)
    if product:
        logger.info(f"[PRODUCT] SENSOR MAPPED TO PRODUCT: {sensor_id} -> {product.product_id} ({product.name})")
    return product


def bottle_beats_soda(bottle_conf: float, soda_conf: float, min_conf: Optional[float] = None) -> bool:
    """Return True when a COCO 'bottle' hit is strong enough to override a weak Soda Can hit."""
    resolved_min = float(getattr(config, "BOTTLE_OVERRIDE_MIN_CONF", 0.60)) if min_conf is None else float(min_conf)
    margin = float(getattr(config, "BOTTLE_OVERRIDE_MARGIN", 0.20))
    return float(bottle_conf) >= resolved_min and float(bottle_conf) >= (float(soda_conf) + margin)


def _matches_weight_tolerance(abs_delta: float, product: Product) -> bool:
    """Return True if abs_delta matches an integer multiple of product.unit_weight_g."""
    unit_wt = float(getattr(product, "unit_weight_g", 0.0) or 0.0)
    if unit_wt <= 0:
        return False
    tol = float(getattr(product, "weight_tolerance_g", 20.0) or 20.0)
    qty = max(1, round(abs_delta / unit_wt))
    return abs(abs_delta - (qty * unit_wt)) <= (qty * max(tol, 20.0))


def resolve_product_for_sensor_and_vision(
    sensor_id: str,
    weight_delta_g: Optional[float] = None,
    vision_label: Optional[str] = None,
    candidate_product_id: Optional[str] = None,
) -> Optional[Product]:
    """Resolve the product for a sensor event using vision label + weight verification.

    Supports multiple products on Zone A (SENSOR_001 / SHELF_01):
    - PRODUCT_001 (Water Bottle, ~184g)
    - PRODUCT_005 (Soda Can, 385g-400g / ~392.5g)
    """
    default_prod = get_product_for_sensor(sensor_id)
    if sensor_id not in ("SENSOR_001", "SHELF_01"):
        return default_prod

    abs_delta = abs(float(weight_delta_g)) if weight_delta_g is not None else None
    soda_prod = get_product_by_id("PRODUCT_005")
    bottle_prod = default_prod or get_product_by_id("PRODUCT_001")

    # 1. Explicit product override from vision + pose fusion
    explicit_prod = None
    if candidate_product_id:
        explicit_prod = get_product_by_id(candidate_product_id)
    elif vision_label:
        low = str(vision_label).lower()
        if any(lbl in low for lbl in getattr(config, "DRINK_DETECT_LABELS", ())):
            explicit_prod = soda_prod
        elif "bottle" in low:
            explicit_prod = bottle_prod

    if explicit_prod is not None:
        # When COCO mislabels a ~392.5g Soda Can as generic 'bottle', 2x Water Bottle (368g) overlaps
        # within tolerance; prefer 1x Soda Can when weight matches Soda Can significantly more closely.
        if (
            explicit_prod.product_id == "PRODUCT_001"
            and candidate_product_id != "PRODUCT_005"
            and abs_delta is not None
            and soda_prod is not None
            and bottle_prod is not None
        ):
            bottle_wt = float(getattr(bottle_prod, "unit_weight_g", 0.0) or 0.0)
            soda_wt = float(getattr(soda_prod, "unit_weight_g", 0.0) or 0.0)
            soda_tol = float(getattr(soda_prod, "weight_tolerance_g", 25.0) or 25.0)
            if bottle_wt > 0 and soda_wt > 0:
                bottle_qty = max(1, round(abs_delta / bottle_wt))
                soda_res = abs(abs_delta - soda_wt)
                bottle_res = abs(abs_delta - (bottle_qty * bottle_wt))
                if bottle_qty >= 2 and soda_res <= max(soda_tol, 20.0) and (soda_res + 5.0) < bottle_res:
                    logger.info(
                        f"[PRODUCT] Weight {abs_delta:.1f}g matched 1x Soda Can ({soda_res:.1f}g err) "
                        f"over {bottle_qty}x Water Bottle ({bottle_res:.1f}g err)"
                    )
                    return soda_prod

        if abs_delta is None or _matches_weight_tolerance(abs_delta, explicit_prod):
            return explicit_prod
        # Vision label didn't match the actual weight change; check if the other Zone A SKU matches cleanly
        for alt in (soda_prod, bottle_prod):
            if alt is not None and alt.product_id != explicit_prod.product_id and _matches_weight_tolerance(abs_delta, alt):
                logger.info(
                    f"[PRODUCT] Weight {abs_delta:.1f}g matched {alt.product_id} ({alt.name}) "
                    f"over vision candidate {explicit_prod.product_id}"
                )
                return alt
        return explicit_prod

    # 2. No vision label available: check if weight uniquely matches Soda Can (385-400g range)
    if abs_delta is not None and soda_prod is not None:
        if _matches_weight_tolerance(abs_delta, soda_prod):
            if bottle_prod is None or not _matches_weight_tolerance(abs_delta, bottle_prod):
                return soda_prod
            # Compare per-unit residual when close to 2x Water Bottle vs 1x Soda Can
            soda_res = abs(abs_delta - float(soda_prod.unit_weight_g))
            bottle_qty = max(1, round(abs_delta / float(bottle_prod.unit_weight_g)))
            bottle_res = abs(abs_delta - (bottle_qty * float(bottle_prod.unit_weight_g)))
            if soda_res < bottle_res:
                return soda_prod

    return default_prod


def seed_test_data():
    """Seed development/test products and sensor mappings.

    Syncs ZONE A / PRODUCT_001 (Water Bottle) with config.py / .env values so
    any updated measured bottle weight, tolerance, or price takes effect on startup.
    """
    test_products = [
        {
            "product_id": "PRODUCT_001",
            "sku": config.PRODUCT_001_SKU,
            "name": config.PRODUCT_001_NAME,
            "price": config.PRODUCT_001_PRICE,
            "unit_weight_g": config.PRODUCT_001_UNIT_WEIGHT_G,
            "weight_tolerance_g": config.PRODUCT_001_WEIGHT_TOLERANCE_G,
        },
        {"product_id": "PRODUCT_002", "sku": "SKU-BANANA-01", "name": "Banana Bunch",
         "price": 1.75, "unit_weight_g": 350.0, "weight_tolerance_g": 20.0},
        {"product_id": "PRODUCT_003", "sku": "SKU-MILK-01", "name": "Milk 1L",
         "price": 3.99, "unit_weight_g": 1050.0, "weight_tolerance_g": 25.0},
        {"product_id": "PRODUCT_004", "sku": "SKU-BREAD-01", "name": "Whole Wheat Bread",
         "price": 4.25, "unit_weight_g": 500.0, "weight_tolerance_g": 20.0},
        {
            "product_id": "PRODUCT_005",
            "sku": config.PRODUCT_005_SKU,
            "name": config.PRODUCT_005_NAME,
            "price": config.PRODUCT_005_PRICE,
            "unit_weight_g": config.PRODUCT_005_UNIT_WEIGHT_G,
            "weight_tolerance_g": config.PRODUCT_005_WEIGHT_TOLERANCE_G,
        },
    ]

    test_mappings = [
        {"sensor_id": "SENSOR_001", "product_id": "PRODUCT_001"},
        {"sensor_id": "SHELF_01", "product_id": "PRODUCT_001"},
        {"sensor_id": "SENSOR_002", "product_id": "PRODUCT_002"},
        {"sensor_id": "SENSOR_003", "product_id": "PRODUCT_003"},
        {"sensor_id": "SENSOR_004", "product_id": "PRODUCT_004"},
    ]

    try:
        for p in test_products:
            existing = Product.query.filter_by(product_id=p["product_id"]).first()
            if not existing:
                db.session.add(Product(**p))
                logger.info(f"[PRODUCT] Seeded test product: {p['product_id']} ({p['name']})")
            elif p["product_id"] in ("PRODUCT_001", "PRODUCT_005"):
                existing.sku = p["sku"]
                existing.name = p["name"]
                existing.price = p["price"]
                existing.unit_weight_g = p["unit_weight_g"]
                existing.weight_tolerance_g = p["weight_tolerance_g"]
                logger.info(
                    f"[PRODUCT] Synced {p['product_id']}: {p['name']} "
                    f"(₹{p['price']:.2f}, {p['unit_weight_g']}g ±{p['weight_tolerance_g']}g)"
                )

        db.session.flush()

        for m in test_mappings:
            existing = SensorProductMapping.query.filter_by(sensor_id=m["sensor_id"]).first()
            if not existing:
                db.session.add(SensorProductMapping(**m))
                logger.info(f"[PRODUCT] Seeded sensor mapping: {m['sensor_id']} -> {m['product_id']}")

        db.session.commit()
        logger.info("[PRODUCT] Test data seeding complete.")
    except Exception as e:
        db.session.rollback()
        logger.error(f"[PRODUCT] Error seeding test data: {e}")


def list_products(active_only: bool = True) -> List[Dict]:
    """Return list of products."""
    query = Product.query
    if active_only:
        query = query.filter_by(active=True)
    return [p.to_dict() for p in query.all()]


def list_sensor_mappings() -> List[Dict]:
    """Return list of sensor-product mappings."""
    mappings = SensorProductMapping.query.filter_by(active=True).all()
    return [{"sensor_id": m.sensor_id, "product_id": m.product_id} for m in mappings]
