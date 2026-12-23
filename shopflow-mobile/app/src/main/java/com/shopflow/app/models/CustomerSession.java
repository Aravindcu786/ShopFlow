package com.shopflow.app.models;

import org.json.JSONObject;

import java.text.NumberFormat;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.TimeZone;

/**
 * Represents a customer's shopping session state as reported by the backend.
 */
public class CustomerSession {

    private final String sessionId;
    private final String customerId;
    private final String status;
    private final String paymentStatus;
    private final boolean exitAllowed;
    private final String startedAt;
    private final String updatedAt;
    private final String completedAt;
    private final String exitDetectedAt;
    private final int itemCount;
    private final double subtotal;
    private final double total;
    private final boolean requiresPayment;
    private final boolean billGenerated;
    private final ShoppingCart cart;

    public CustomerSession(String sessionId, String customerId, String status,
                           String paymentStatus, boolean exitAllowed, String startedAt,
                           String updatedAt, String completedAt, String exitDetectedAt,
                           int itemCount, double subtotal, double total, ShoppingCart cart) {
        this(sessionId, customerId, status, paymentStatus, exitAllowed, startedAt, updatedAt,
                completedAt, exitDetectedAt, itemCount, subtotal, total,
                itemCount > 0 && total > 0.0 && !"PAID".equalsIgnoreCase(paymentStatus) && !"PAID".equalsIgnoreCase(status),
                itemCount > 0 && total > 0.0,
                cart);
    }

    public CustomerSession(String sessionId, String customerId, String status,
                           String paymentStatus, boolean exitAllowed, String startedAt,
                           String updatedAt, String completedAt, String exitDetectedAt,
                           int itemCount, double subtotal, double total,
                           boolean requiresPayment, boolean billGenerated, ShoppingCart cart) {
        this.sessionId = sessionId != null ? sessionId : "";
        this.customerId = customerId != null ? customerId : "";
        this.status = status != null ? status : "INACTIVE";
        this.paymentStatus = paymentStatus != null ? paymentStatus : "PENDING";
        this.exitAllowed = exitAllowed;
        this.startedAt = startedAt != null ? startedAt : "";
        this.updatedAt = updatedAt != null ? updatedAt : "";
        this.completedAt = completedAt != null ? completedAt : "";
        this.exitDetectedAt = exitDetectedAt != null ? exitDetectedAt : "";
        this.itemCount = Math.max(0, itemCount);
        this.subtotal = Math.max(0.0, subtotal);
        this.total = Math.max(0.0, total);
        this.requiresPayment = requiresPayment && this.itemCount > 0 && this.total > 0.0;
        this.billGenerated = billGenerated && this.itemCount > 0 && this.total > 0.0;
        this.cart = cart != null ? cart : ShoppingCart.empty();
    }

    /**
     * Null-safe parser for backend session JSON.
     */
    public static CustomerSession fromJson(JSONObject json) {
        if (json == null) {
            return null;
        }

        String sessionId = optSafeString(json, "session_id", "");
        String customerId = optSafeString(json, "customer_id", "");
        String status = optSafeString(json, "status", "ACTIVE");
        String paymentStatus = optSafeString(json, "payment_status", "PENDING");
        boolean exitAllowed = json.optBoolean("exit_allowed", false);
        String startedAt = optSafeString(json, "started_at", "");
        String updatedAt = optSafeString(json, "updated_at", "");
        String completedAt = optSafeString(json, "completed_at", "");
        String exitDetectedAt = optSafeString(json, "exit_detected_at", "");

        ShoppingCart cart = null;
        if (json.has("cart")) {
            cart = ShoppingCart.fromJson(json.optJSONObject("cart"));
        }

        int itemCount = cart != null ? cart.getItemCount() : json.optInt("item_count", 0);

        double subtotal = 0.0;
        if (cart != null) {
            subtotal = cart.getSubtotal();
        } else {
            try {
                subtotal = Double.parseDouble(json.optString("subtotal", String.valueOf(json.optDouble("subtotal", 0.0))));
            } catch (Exception ignored) {
                subtotal = json.optDouble("subtotal", 0.0);
            }
        }

        double total = 0.0;
        if (cart != null) {
            total = cart.getTotal();
        } else {
            try {
                total = Double.parseDouble(json.optString("total", String.valueOf(json.optDouble("total", 0.0))));
            } catch (Exception ignored) {
                total = json.optDouble("total", subtotal);
            }
        }

        boolean hasItemsAndTotal = itemCount > 0 && total > 0.0;
        boolean defaultRequiresPayment = hasItemsAndTotal
                && !"PAID".equalsIgnoreCase(paymentStatus)
                && !"PAID".equalsIgnoreCase(status);
        boolean requiresPayment = json.has("requires_payment")
                ? json.optBoolean("requires_payment", defaultRequiresPayment)
                : defaultRequiresPayment;
        boolean billGenerated = json.has("bill_generated")
                ? json.optBoolean("bill_generated", hasItemsAndTotal)
                : hasItemsAndTotal;

        return new CustomerSession(
                sessionId, customerId, status, paymentStatus, exitAllowed,
                startedAt, updatedAt, completedAt, exitDetectedAt,
                itemCount, subtotal, total, requiresPayment, billGenerated, cart
        );
    }

    public String getSessionId() {
        return sessionId;
    }

    public String getCustomerId() {
        return customerId;
    }

    public String getStatus() {
        return status;
    }

    public String getPaymentStatus() {
        return paymentStatus;
    }

    public boolean isExitAllowed() {
        return exitAllowed;
    }

    public String getStartedAt() {
        return startedAt;
    }

    public String getUpdatedAt() {
        return updatedAt;
    }

    public String getCompletedAt() {
        return completedAt;
    }

    public String getExitDetectedAt() {
        return exitDetectedAt;
    }

    public int getItemCount() {
        return itemCount;
    }

    public double getSubtotal() {
        return subtotal;
    }

    public double getTotal() {
        return total;
    }

    public ShoppingCart getCart() {
        return cart;
    }

    public boolean isActive() {
        return "ACTIVE".equalsIgnoreCase(status)
                || "PENDING_PAYMENT".equalsIgnoreCase(status)
                || ("PAID".equalsIgnoreCase(status) && !isCompleted());
    }

    public boolean isPaid() {
        return "PAID".equalsIgnoreCase(paymentStatus) || "PAID".equalsIgnoreCase(status);
    }

    public boolean isPendingPayment() {
        if (isPaid() || itemCount <= 0 || total <= 0.0) {
            return false;
        }
        return requiresPayment;
    }

    public boolean isBillGenerated() {
        return billGenerated && itemCount > 0 && total > 0.0;
    }

    public boolean isCompleted() {
        return "COMPLETED".equalsIgnoreCase(status);
    }

    public String getFormattedTotal() {
        NumberFormat nf = NumberFormat.getCurrencyInstance(new Locale("en", "IN"));
        return nf.format(total);
    }

    public String getFormattedSubtotal() {
        NumberFormat nf = NumberFormat.getCurrencyInstance(new Locale("en", "IN"));
        return nf.format(subtotal);
    }

    /**
     * Formats ISO timestamp (with +05:30, Z, or UTC naive) to IST time (e.g. "04:40 PM").
     */
    public String getFormattedStartTime() {
        if (startedAt == null || startedAt.isEmpty()) {
            return "Just now";
        }
        Date parsed = parseIsoDate(startedAt);
        if (parsed != null) {
            SimpleDateFormat outFormat = new SimpleDateFormat("hh:mm a", Locale.US);
            outFormat.setTimeZone(TimeZone.getTimeZone("Asia/Kolkata"));
            return outFormat.format(parsed);
        }
        return startedAt;
    }

    private static String optSafeString(JSONObject json, String key, String fallback) {
        if (json == null || json.isNull(key)) {
            return fallback;
        }
        String value = json.optString(key, fallback);
        return (value == null || "null".equalsIgnoreCase(value.trim())) ? fallback : value;
    }

    private static String normalizeIsoFractionalSeconds(String iso) {
        int tIdx = iso.indexOf('T');
        int dotIdx = iso.indexOf('.', Math.max(0, tIdx));
        if (dotIdx < 0) {
            return iso;
        }
        int endFrac = dotIdx + 1;
        while (endFrac < iso.length() && Character.isDigit(iso.charAt(endFrac))) {
            endFrac++;
        }
        String frac = iso.substring(dotIdx + 1, endFrac);
        String millis = (frac + "000").substring(0, 3);
        return iso.substring(0, dotIdx + 1) + millis + iso.substring(endFrac);
    }

    private static Date parseIsoDate(String raw) {
        if (raw == null || raw.isEmpty()) return null;
        String clean = normalizeIsoFractionalSeconds(raw.trim().replace("Z", "+00:00"));
        String[] patterns = new String[] {
                "yyyy-MM-dd'T'HH:mm:ss.SSSXXX",
                "yyyy-MM-dd'T'HH:mm:ssXXX",
                "yyyy-MM-dd'T'HH:mm:ss.SSS",
                "yyyy-MM-dd'T'HH:mm:ss"
        };
        for (String p : patterns) {
            try {
                SimpleDateFormat fmt = new SimpleDateFormat(p, Locale.US);
                if (!p.endsWith("XXX")) {
                    fmt.setTimeZone(TimeZone.getTimeZone("UTC"));
                }
                Date d = fmt.parse(clean);
                if (d != null) return d;
            } catch (Exception ignored) {
            }
        }
        return null;
    }
}
