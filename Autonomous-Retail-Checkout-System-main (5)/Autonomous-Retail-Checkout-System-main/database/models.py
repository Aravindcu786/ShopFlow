from pgvector.sqlalchemy import Vector
from database.connection import db
from utils.time_utils import format_ist, to_ist_iso, utc_now_naive


class Customer(db.Model):
    """Customer database model for store visitors and registered shoppers."""
    __tablename__ = "customers"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    customer_id = db.Column(db.String(64), unique=True, nullable=True, index=True)
    customer_code = db.Column(db.String(64), unique=True, nullable=True, index=True)
    first_name = db.Column(db.String(128), nullable=True)
    last_name = db.Column(db.String(128), nullable=True)
    name = db.Column(db.String(128), nullable=True)
    email = db.Column(db.String(128), unique=True, nullable=True)
    password_hash = db.Column(db.String(256), nullable=True)
    phone = db.Column(db.String(32), nullable=True)
    face_encoding = db.Column(db.Text, nullable=True)
    face_enrolled = db.Column(db.Boolean, default=False, nullable=False)
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now_naive, nullable=False)
    updated_at = db.Column(
        db.DateTime, default=utc_now_naive, onupdate=utc_now_naive, nullable=False
    )

    embeddings = db.relationship("FaceEmbedding", backref="customer", uselist=False)

    def to_dict(self):
        """Serialize customer record to JSON-friendly dictionary (excludes sensitive fields)."""
        return {
            "id": self.id,
            "customer_id": self.customer_id or self.customer_code,
            "customer_code": self.customer_code or self.customer_id,
            "first_name": self.first_name,
            "last_name": self.last_name,
            "name": self.name or f"{self.first_name or ''} {self.last_name or ''}".strip(),
            "email": self.email,
            "phone": self.phone,
            "face_enrolled": self.face_enrolled,
            "is_active": self.is_active,
            "created_at": to_ist_iso(self.created_at),
            "updated_at": to_ist_iso(self.updated_at),
            "created_at_ist": format_ist(self.created_at),
            "updated_at_ist": format_ist(self.updated_at),
            "timezone": "Asia/Kolkata",
        }

    def __repr__(self):
        return f"<Customer {self.customer_id or self.customer_code} - {self.name or self.first_name}>"


class FaceEmbedding(db.Model):
    """Face embedding vectors stored via pgvector for cosine similarity matching."""
    __tablename__ = "face_embeddings"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    customer_id = db.Column(
        db.Integer, db.ForeignKey("customers.id"), unique=True, nullable=False, index=True
    )
    front_embedding = db.Column(Vector(512), nullable=False)
    left_embedding = db.Column(Vector(512), nullable=True)
    right_embedding = db.Column(Vector(512), nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now_naive, nullable=False)

    def __repr__(self):
        return f"<FaceEmbedding customer_id={self.customer_id}>"


# ====================================================================
# New models — Shopping, Products, Weight Events, Cart
# ====================================================================


class ShoppingSession(db.Model):
    """Persistent shopping session tracking a customer's store visit."""
    __tablename__ = "shopping_sessions"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    session_id = db.Column(db.String(64), unique=True, nullable=False, index=True)
    customer_id = db.Column(db.String(64), nullable=False, index=True)
    status = db.Column(db.String(32), nullable=False, default="ACTIVE")
    camera1_track_id = db.Column(db.Integer, nullable=True)
    started_at = db.Column(db.DateTime, default=utc_now_naive, nullable=False)
    updated_at = db.Column(db.DateTime, default=utc_now_naive, onupdate=utc_now_naive, nullable=False)
    exit_detected_at = db.Column(db.DateTime, nullable=True)
    payment_status = db.Column(db.String(32), nullable=False, default="PENDING")
    exit_allowed = db.Column(db.Boolean, default=False, nullable=False)
    completed_at = db.Column(db.DateTime, nullable=True)

    cart_items = db.relationship("ShoppingCartItem", backref="session", lazy="dynamic")
    weight_events = db.relationship("WeightEvent", backref="session", lazy="dynamic")

    # Valid statuses: ACTIVE, PENDING_PAYMENT, PAID, COMPLETED, CANCELLED

    def to_dict(self):
        """Serialize session to JSON-friendly dictionary with IST timestamps."""
        return {
            "session_id": self.session_id,
            "customer_id": self.customer_id,
            "status": self.status,
            "camera1_track_id": self.camera1_track_id,
            "started_at": to_ist_iso(self.started_at),
            "updated_at": to_ist_iso(self.updated_at),
            "exit_detected_at": to_ist_iso(self.exit_detected_at),
            "completed_at": to_ist_iso(self.completed_at),
            "started_at_ist": format_ist(self.started_at),
            "updated_at_ist": format_ist(self.updated_at),
            "exit_detected_at_ist": format_ist(self.exit_detected_at),
            "completed_at_ist": format_ist(self.completed_at),
            "timezone": "Asia/Kolkata",
            "payment_status": self.payment_status,
            "exit_allowed": self.exit_allowed,
        }


class Product(db.Model):
    """Store product catalog."""
    __tablename__ = "products"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    product_id = db.Column(db.String(64), unique=True, nullable=False, index=True)
    sku = db.Column(db.String(64), unique=True, nullable=True)
    name = db.Column(db.String(256), nullable=False)
    price = db.Column(db.Numeric(10, 2), nullable=False)
    unit_weight_g = db.Column(db.Float, nullable=False)
    weight_tolerance_g = db.Column(db.Float, default=20.0, nullable=False)
    active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now_naive, nullable=False)
    updated_at = db.Column(db.DateTime, default=utc_now_naive, onupdate=utc_now_naive, nullable=False)

    def to_dict(self):
        """Serialize product to JSON-friendly dictionary."""
        return {
            "product_id": self.product_id,
            "sku": self.sku,
            "name": self.name,
            "price": str(self.price),
            "unit_weight_g": self.unit_weight_g,
            "weight_tolerance_g": self.weight_tolerance_g,
            "active": self.active,
        }


class SensorProductMapping(db.Model):
    """Maps a physical weight sensor to a specific product."""
    __tablename__ = "sensor_product_mappings"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    sensor_id = db.Column(db.String(64), unique=True, nullable=False, index=True)
    product_id = db.Column(db.String(64), db.ForeignKey("products.product_id"), nullable=False)
    active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now_naive, nullable=False)

    product = db.relationship("Product", backref="sensor_mappings")


class WeightEvent(db.Model):
    """Records a weight change event from a shelf sensor."""
    __tablename__ = "weight_events"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    event_id = db.Column(db.String(128), unique=True, nullable=False, index=True)
    sensor_id = db.Column(db.String(64), nullable=False, index=True)
    raw_weight_g = db.Column(db.Float, nullable=False)
    previous_weight_g = db.Column(db.Float, nullable=False)
    weight_delta_g = db.Column(db.Float, nullable=False)
    direction = db.Column(db.String(16), nullable=False)  # ADD, REMOVE, UNKNOWN
    event_timestamp = db.Column(db.DateTime, default=utc_now_naive, nullable=False)
    product_id = db.Column(db.String(64), nullable=True)
    customer_id = db.Column(db.String(64), nullable=True)
    session_id = db.Column(db.String(64), db.ForeignKey("shopping_sessions.session_id"), nullable=True)
    camera2_track_id = db.Column(db.Integer, nullable=True)
    processing_status = db.Column(db.String(32), nullable=False, default="PENDING")
    association_confidence = db.Column(db.Float, nullable=True)
    association_method = db.Column(db.String(128), nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now_naive, nullable=False)

    # processing_status: PENDING, RESOLVED, UNRESOLVED, DUPLICATE, IGNORED

    def to_dict(self):
        """Serialize weight event to JSON-friendly dictionary with IST timestamps."""
        return {
            "event_id": self.event_id,
            "sensor_id": self.sensor_id,
            "raw_weight_g": self.raw_weight_g,
            "previous_weight_g": self.previous_weight_g,
            "weight_delta_g": self.weight_delta_g,
            "direction": self.direction,
            "event_timestamp": to_ist_iso(self.event_timestamp),
            "event_timestamp_ist": format_ist(self.event_timestamp),
            "timezone": "Asia/Kolkata",
            "product_id": self.product_id,
            "customer_id": self.customer_id,
            "session_id": self.session_id,
            "camera2_track_id": self.camera2_track_id,
            "processing_status": self.processing_status,
            "association_confidence": self.association_confidence,
            "association_method": self.association_method,
        }


class ShoppingCartItem(db.Model):
    """Individual item in a shopping session's cart."""
    __tablename__ = "shopping_cart_items"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    session_id = db.Column(db.String(64), db.ForeignKey("shopping_sessions.session_id"), nullable=False, index=True)
    product_id = db.Column(db.String(64), db.ForeignKey("products.product_id"), nullable=False)
    quantity = db.Column(db.Integer, nullable=False, default=0)
    unit_price = db.Column(db.Numeric(10, 2), nullable=False)
    subtotal = db.Column(db.Numeric(10, 2), nullable=False, default=0)
    last_sensor_id = db.Column(db.String(64), nullable=True)
    updated_at = db.Column(db.DateTime, default=utc_now_naive, onupdate=utc_now_naive, nullable=False)

    product = db.relationship("Product", backref="cart_items")

    __table_args__ = (
        db.UniqueConstraint('session_id', 'product_id', name='uq_session_product'),
    )

    def to_dict(self):
        """Serialize cart item to JSON-friendly dictionary."""
        return {
            "product_id": self.product_id,
            "name": self.product.name if self.product else self.product_id,
            "quantity": self.quantity,
            "unit_price": str(self.unit_price),
            "subtotal": str(self.subtotal),
            "last_sensor_id": self.last_sensor_id,
        }
