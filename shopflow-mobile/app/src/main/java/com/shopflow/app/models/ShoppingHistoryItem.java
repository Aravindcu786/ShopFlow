package com.shopflow.app.models;

import org.json.JSONArray;
import org.json.JSONObject;

import java.text.NumberFormat;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.TimeZone;

/**
 * Model representing an item in a customer's past shopping visit history.
 */
public class ShoppingHistoryItem {

    private final String sessionId;
    private final String customerId;
    private final String status;
    private final String paymentStatus;
    private final String startedAt;
    private final String completedAt;
    private final int itemCount;
    private final double total;
    private final double subtotal;
    private final List<CartItem> items;

    public ShoppingHistoryItem(String sessionId, String customerId, String status,
                               String paymentStatus, String startedAt, String completedAt,
                               int itemCount, double total, double subtotal, List<CartItem> items) {
        this.sessionId = sessionId != null ? sessionId : "";
        this.customerId = customerId != null ? customerId : "";
        this.status = status != null ? status : "";
        this.paymentStatus = paymentStatus != null ? paymentStatus : "";
        this.startedAt = startedAt != null ? startedAt : "";
        this.completedAt = completedAt != null ? completedAt : "";
        this.itemCount = Math.max(0, itemCount);
        this.total = Math.max(0.0, total);
        this.subtotal = Math.max(0.0, subtotal);
        this.items = items != null ? items : Collections.emptyList();
    }

    public static ShoppingHistoryItem fromJson(JSONObject json) {
        if (json == null) {
            return null;
        }

        String sessionId = optSafeString(json, "session_id", "");
        String customerId = optSafeString(json, "customer_id", "");
        String status = optSafeString(json, "status", "COMPLETED");
        String paymentStatus = optSafeString(json, "payment_status", "PAID");
        String startedAt = optSafeString(json, "started_at", "");
        String completedAt = optSafeString(json, "completed_at", "");

        int itemCount = json.optInt("item_count", 0);

        double total = 0.0;
        try {
            total = Double.parseDouble(json.optString("total", String.valueOf(json.optDouble("total", 0.0))));
        } catch (Exception ignored) {
            total = json.optDouble("total", 0.0);
        }

        double subtotal = 0.0;
        try {
            subtotal = Double.parseDouble(json.optString("subtotal", String.valueOf(json.optDouble("subtotal", 0.0))));
        } catch (Exception ignored) {
            subtotal = json.optDouble("subtotal", total);
        }

        List<CartItem> items = new ArrayList<>();
        JSONArray itemsArray = json.optJSONArray("items");
        if (itemsArray != null) {
            for (int i = 0; i < itemsArray.length(); i++) {
                JSONObject itemObj = itemsArray.optJSONObject(i);
                if (itemObj != null) {
                    items.add(CartItem.fromJson(itemObj));
                }
            }
        }

        if (itemCount == 0 && !items.isEmpty()) {
            for (CartItem it : items) {
                itemCount += it.getQuantity();
            }
        }

        return new ShoppingHistoryItem(
                sessionId, customerId, status, paymentStatus,
                startedAt, completedAt, itemCount, total, subtotal, items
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

    public String getStartedAt() {
        return startedAt;
    }

    public String getCompletedAt() {
        return completedAt;
    }

    public int getItemCount() {
        return itemCount;
    }

    public double getTotal() {
        return total;
    }

    public double getSubtotal() {
        return subtotal;
    }

    public List<CartItem> getItems() {
        return items;
    }

    public String getFormattedTotal() {
        NumberFormat nf = NumberFormat.getCurrencyInstance(new Locale("en", "IN"));
        return nf.format(total);
    }

    public String getFormattedDate() {
        String dateStr = !completedAt.isEmpty() ? completedAt : startedAt;
        if (dateStr == null || dateStr.isEmpty()) {
            return "Recent Visit";
        }
        String clean = normalizeIsoFractionalSeconds(dateStr.trim().replace("Z", "+00:00"));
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
                Date date = fmt.parse(clean);
                if (date != null) {
                    SimpleDateFormat outFormat = new SimpleDateFormat("dd MMM yyyy, hh:mm a", Locale.US);
                    outFormat.setTimeZone(TimeZone.getTimeZone("Asia/Kolkata"));
                    return outFormat.format(date);
                }
            } catch (Exception ignored) {
            }
        }
        return dateStr;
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

    private static String optSafeString(JSONObject json, String key, String fallback) {
        if (json == null || json.isNull(key)) {
            return fallback;
        }
        String value = json.optString(key, fallback);
        return (value == null || "null".equalsIgnoreCase(value.trim())) ? fallback : value;
    }

    public boolean isCompletedOrPaid() {
        return "COMPLETED".equalsIgnoreCase(status)
                || "PAID".equalsIgnoreCase(status)
                || "PAID".equalsIgnoreCase(paymentStatus);
    }

    public String getSummaryText() {
        if ("NO_PURCHASE".equalsIgnoreCase(paymentStatus) && itemCount == 0) {
            return "No purchase • Session #" + sessionId;
        }
        String itemUnit = itemCount == 1 ? "1 item" : itemCount + " items";
        return itemUnit + " purchased • Session #" + sessionId;
    }
}
