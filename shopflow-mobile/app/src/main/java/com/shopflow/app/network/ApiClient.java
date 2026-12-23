package com.shopflow.app.network;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import androidx.annotation.NonNull;

import com.shopflow.app.BuildConfig;
import com.shopflow.app.models.CustomerSession;
import com.shopflow.app.models.PaymentResult;
import com.shopflow.app.models.ShoppingCart;
import com.shopflow.app.models.ShoppingHistoryItem;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

import okhttp3.CacheControl;
import okhttp3.Call;
import okhttp3.Callback;
import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.RequestBody;
import okhttp3.Response;

/**
 * Centralized, reusable HTTP API client for ShopFlow backend communication.
 * Supports runtime-configurable server URLs (persisted outside user session prefs),
 * USB ADB-reverse loopback fallback (127.0.0.1:5000), and main-thread callback dispatch.
 */
public class ApiClient {

    private static final String TAG = "ApiClient";
    private static final String PREF_SERVER_CONFIG = "shopflow_server_config";
    private static final String KEY_CUSTOM_BASE_URL = "custom_base_url";
    private static final String USB_LOOPBACK_URL = "http://127.0.0.1:5000";
    private static final MediaType JSON_MEDIA_TYPE = MediaType.parse("application/json; charset=utf-8");

    private static volatile ApiClient instance;
    private final OkHttpClient client;
    private final OkHttpClient probeClient;
    private final Handler mainHandler;
    private volatile String configuredBaseUrl;
    private volatile String baseUrl;

    private ApiClient() {
        this.client = new OkHttpClient.Builder()
                .connectTimeout(5, TimeUnit.SECONDS)
                .readTimeout(15, TimeUnit.SECONDS)
                .writeTimeout(15, TimeUnit.SECONDS)
                .retryOnConnectionFailure(true)
                .cache(null)
                .build();
        this.probeClient = this.client.newBuilder()
                .connectTimeout(1500, TimeUnit.MILLISECONDS)
                .readTimeout(2000, TimeUnit.MILLISECONDS)
                .retryOnConnectionFailure(false)
                .build();
        this.mainHandler = new Handler(Looper.getMainLooper());

        String normalized = normalizeBaseUrl(BuildConfig.BASE_URL);
        this.configuredBaseUrl = normalized;
        this.baseUrl = normalized;
    }

    public static ApiClient getInstance() {
        if (instance == null) {
            synchronized (ApiClient.class) {
                if (instance == null) {
                    instance = new ApiClient();
                }
            }
        }
        return instance;
    }

    /**
     * Initializes the shared client with any user-configured server URL from preferences.
     */
    public static void init(Context context) {
        ApiClient apiClient = getInstance();
        if (context == null) return;
        SharedPreferences prefs = context.getApplicationContext()
                .getSharedPreferences(PREF_SERVER_CONFIG, Context.MODE_PRIVATE);
        String custom = prefs.getString(KEY_CUSTOM_BASE_URL, "");
        String resolved = (custom != null && !custom.trim().isEmpty())
                ? normalizeBaseUrl(custom)
                : normalizeBaseUrl(BuildConfig.BASE_URL);
        if (!resolved.isEmpty()) {
            apiClient.configuredBaseUrl = resolved;
            apiClient.baseUrl = resolved;
        }
    }

    public static String normalizeBaseUrl(String rawUrl) {
        if (rawUrl == null) return "";
        String url = rawUrl.trim();
        if (url.isEmpty()) return "";
        if (!url.startsWith("http://") && !url.startsWith("https://")) {
            url = "http://" + url;
        }
        while (url.endsWith("/")) {
            url = url.substring(0, url.length() - 1);
        }
        return url;
    }

    public String getBaseUrl() {
        return baseUrl;
    }

    public String getConfiguredBaseUrl() {
        return configuredBaseUrl;
    }

    public String getDefaultBaseUrl() {
        return normalizeBaseUrl(BuildConfig.BASE_URL);
    }

    public boolean hasCustomBaseUrl(Context context) {
        if (context == null) return false;
        SharedPreferences prefs = context.getApplicationContext()
                .getSharedPreferences(PREF_SERVER_CONFIG, Context.MODE_PRIVATE);
        String custom = prefs.getString(KEY_CUSTOM_BASE_URL, "");
        return custom != null && !custom.trim().isEmpty();
    }

    public void setCustomBaseUrl(Context context, String rawUrl) {
        String normalized = normalizeBaseUrl(rawUrl);
        if (normalized.isEmpty()) return;
        this.configuredBaseUrl = normalized;
        this.baseUrl = normalized;
        if (context != null) {
            context.getApplicationContext()
                    .getSharedPreferences(PREF_SERVER_CONFIG, Context.MODE_PRIVATE)
                    .edit()
                    .putString(KEY_CUSTOM_BASE_URL, normalized)
                    .apply();
        }
    }

    public void clearCustomBaseUrl(Context context) {
        String defUrl = getDefaultBaseUrl();
        this.configuredBaseUrl = defUrl;
        this.baseUrl = defUrl;
        if (context != null) {
            context.getApplicationContext()
                    .getSharedPreferences(PREF_SERVER_CONFIG, Context.MODE_PRIVATE)
                    .edit()
                    .remove(KEY_CUSTOM_BASE_URL)
                    .apply();
        }
    }

    public OkHttpClient getHttpClient() {
        return client;
    }

    /**
     * Checks reachability of a candidate ShopFlow backend URL via GET /api/health.
     */
    public void checkHealth(String candidateUrl, final ApiCallback<Boolean> callback) {
        String normalized = normalizeBaseUrl(candidateUrl);
        if (normalized.isEmpty()) {
            dispatchError(callback, "Invalid server URL", 400);
            return;
        }
        Request request = new Request.Builder()
                .url(normalized + "/api/health")
                .cacheControl(CacheControl.FORCE_NETWORK)
                .get()
                .tag("health-check")
                .build();

        probeClient.newCall(request).enqueue(new Callback() {
            @Override
            public void onFailure(@NonNull Call call, @NonNull IOException e) {
                if (call.isCanceled()) return;
                dispatchError(callback, "Unreachable: " + e.getMessage(), -1);
            }

            @Override
            public void onResponse(@NonNull Call call, @NonNull Response response) {
                try (Response res = response) {
                    if (call.isCanceled()) return;
                    if (res.isSuccessful()) {
                        dispatchSuccess(callback, true);
                    } else {
                        dispatchError(callback, "Server returned HTTP " + res.code(), res.code());
                    }
                }
            }
        });
    }

    private boolean isLoopbackUrl(String url) {
        return USB_LOOPBACK_URL.equalsIgnoreCase(url)
                || "http://localhost:5000".equalsIgnoreCase(url);
    }

    /**
     * When the active URL fails with a network IOException, probes the alternate transport
     * (USB ADB-reverse 127.0.0.1:5000 if currently on LAN, or configured LAN URL if on loopback)
     * and retries the request once if reachable.
     */
    private void tryFallbackTransportAndRetry(
            String failedUrl,
            Runnable onSwitchSuccessRetry,
            Runnable onFallbackUnavailable
    ) {
        final String fallbackUrl = !isLoopbackUrl(failedUrl)
                ? USB_LOOPBACK_URL
                : (!isLoopbackUrl(configuredBaseUrl) ? configuredBaseUrl : "");

        if (fallbackUrl.isEmpty() || fallbackUrl.equalsIgnoreCase(failedUrl)) {
            onFallbackUnavailable.run();
            return;
        }

        Request probeReq = new Request.Builder()
                .url(fallbackUrl + "/api/health")
                .cacheControl(CacheControl.FORCE_NETWORK)
                .get()
                .tag("health-probe")
                .build();

        probeClient.newCall(probeReq).enqueue(new Callback() {
            @Override
            public void onFailure(@NonNull Call call, @NonNull IOException e) {
                if (call.isCanceled()) return;
                onFallbackUnavailable.run();
            }

            @Override
            public void onResponse(@NonNull Call call, @NonNull Response response) {
                try (Response res = response) {
                    if (call.isCanceled()) return;
                    if (res.isSuccessful()) {
                        Log.i(TAG, "Switched active backend URL from " + failedUrl + " to " + fallbackUrl);
                        baseUrl = fallbackUrl;
                        onSwitchSuccessRetry.run();
                    } else {
                        onFallbackUnavailable.run();
                    }
                }
            }
        });
    }

    /**
     * Fetch active shopping session for the given customer.
     * GET /api/shopping/customer/<customer_id>/active-session
     */
    public void getActiveShoppingSession(String customerId, final ApiCallback<CustomerSession> callback) {
        getActiveShoppingSessionInternal(customerId, callback, true);
    }

    private void getActiveShoppingSessionInternal(
            String customerId,
            final ApiCallback<CustomerSession> callback,
            final boolean allowFallback
    ) {
        if (customerId == null || customerId.trim().isEmpty()) {
            dispatchError(callback, "Customer ID is required", 400);
            return;
        }

        final String requestBaseUrl = this.baseUrl;
        String encodedId = Uri.encode(customerId.trim());
        String url = requestBaseUrl + "/api/shopping/customer/" + encodedId + "/active-session";
        Request request = new Request.Builder()
                .url(url)
                .cacheControl(CacheControl.FORCE_NETWORK)
                .get()
                .tag("active-session")
                .build();

        client.newCall(request).enqueue(new Callback() {
            @Override
            public void onFailure(@NonNull Call call, @NonNull IOException e) {
                if (call.isCanceled()) {
                    return;
                }
                Log.w(TAG, "getActiveShoppingSession failed (" + requestBaseUrl + "): " + e.getMessage());
                if (allowFallback) {
                    tryFallbackTransportAndRetry(
                            requestBaseUrl,
                            () -> getActiveShoppingSessionInternal(customerId, callback, false),
                            () -> dispatchError(callback, "Unable to reach server: " + e.getMessage(), -1)
                    );
                } else {
                    dispatchError(callback, "Unable to reach server: " + e.getMessage(), -1);
                }
            }

            @Override
            public void onResponse(@NonNull Call call, @NonNull Response response) throws IOException {
                try (Response res = response) {
                    if (call.isCanceled()) {
                        return;
                    }
                    String responseBody = res.body() != null ? res.body().string() : "";
                    int code = res.code();

                    try {
                        JSONObject json = new JSONObject(responseBody);
                        boolean success = json.optBoolean("success", false);
                        boolean active = json.optBoolean("active", false);

                        if (res.isSuccessful() && success) {
                            if (!active || json.isNull("session")) {
                                dispatchSuccess(callback, null);
                            } else {
                                JSONObject sessionObj = json.optJSONObject("session");
                                CustomerSession session = CustomerSession.fromJson(sessionObj);
                                dispatchSuccess(callback, session);
                            }
                        } else {
                            String msg = json.optString("message", "Failed to retrieve active session");
                            dispatchError(callback, msg, code);
                        }
                    } catch (Exception e) {
                        Log.e(TAG, "getActiveShoppingSession parse error: " + e.getMessage());
                        dispatchError(callback, "Invalid server response", code);
                    }
                }
            }
        });
    }

    /**
     * Fetch full session state by session ID.
     * GET /api/shopping/session/<session_id>
     */
    public void getShoppingSession(String sessionId, final ApiCallback<CustomerSession> callback) {
        if (sessionId == null || sessionId.trim().isEmpty()) {
            dispatchError(callback, "Session ID is required", 400);
            return;
        }

        String encodedId = Uri.encode(sessionId.trim());
        String url = baseUrl + "/api/shopping/session/" + encodedId;
        Request request = new Request.Builder()
                .url(url)
                .cacheControl(CacheControl.FORCE_NETWORK)
                .get()
                .tag("session-detail")
                .build();

        client.newCall(request).enqueue(new Callback() {
            @Override
            public void onFailure(@NonNull Call call, @NonNull IOException e) {
                if (call.isCanceled()) {
                    return;
                }
                dispatchError(callback, "Unable to reach server: " + e.getMessage(), -1);
            }

            @Override
            public void onResponse(@NonNull Call call, @NonNull Response response) throws IOException {
                try (Response res = response) {
                    if (call.isCanceled()) {
                        return;
                    }
                    String responseBody = res.body() != null ? res.body().string() : "";
                    int code = res.code();

                    try {
                        JSONObject json = new JSONObject(responseBody);
                        boolean success = json.optBoolean("success", false);

                        if (res.isSuccessful() && success) {
                            JSONObject sessionObj = json.optJSONObject("session");
                            CustomerSession session = CustomerSession.fromJson(sessionObj);
                            dispatchSuccess(callback, session);
                        } else {
                            String msg = json.optString("message", "Failed to get session details");
                            dispatchError(callback, msg, code);
                        }
                    } catch (Exception e) {
                        dispatchError(callback, "Invalid server response", code);
                    }
                }
            }
        });
    }

    /**
     * Fetch shopping cart contents for a session.
     * GET /api/shopping/session/<session_id>/cart
     */
    public void getCart(String sessionId, final ApiCallback<ShoppingCart> callback) {
        if (sessionId == null || sessionId.trim().isEmpty()) {
            dispatchError(callback, "Session ID is required", 400);
            return;
        }

        String encodedId = Uri.encode(sessionId.trim());
        String url = baseUrl + "/api/shopping/session/" + encodedId + "/cart";
        Request request = new Request.Builder()
                .url(url)
                .cacheControl(CacheControl.FORCE_NETWORK)
                .get()
                .tag("session-cart")
                .build();

        client.newCall(request).enqueue(new Callback() {
            @Override
            public void onFailure(@NonNull Call call, @NonNull IOException e) {
                if (call.isCanceled()) {
                    return;
                }
                dispatchError(callback, "Unable to reach server: " + e.getMessage(), -1);
            }

            @Override
            public void onResponse(@NonNull Call call, @NonNull Response response) throws IOException {
                try (Response res = response) {
                    if (call.isCanceled()) {
                        return;
                    }
                    String responseBody = res.body() != null ? res.body().string() : "";
                    int code = res.code();

                    try {
                        JSONObject json = new JSONObject(responseBody);
                        boolean success = json.optBoolean("success", false);

                        if (res.isSuccessful() && success) {
                            ShoppingCart cart = ShoppingCart.fromJson(json);
                            dispatchSuccess(callback, cart);
                        } else {
                            String msg = json.optString("message", "Failed to get cart");
                            dispatchError(callback, msg, code);
                        }
                    } catch (Exception e) {
                        dispatchError(callback, "Invalid server response", code);
                    }
                }
            }
        });
    }

    /**
     * Process payment for an active shopping session.
     * POST /api/shopping/session/<session_id>/payment
     */
    public void payForSession(String sessionId, String paymentMethod, final ApiCallback<PaymentResult> callback) {
        if (sessionId == null || sessionId.trim().isEmpty()) {
            dispatchError(callback, "Session ID is required", 400);
            return;
        }

        try {
            JSONObject bodyJson = new JSONObject();
            bodyJson.put("payment_method", paymentMethod != null && !paymentMethod.isEmpty() ? paymentMethod : "APP");

            RequestBody body = RequestBody.create(bodyJson.toString(), JSON_MEDIA_TYPE);
            String encodedId = Uri.encode(sessionId.trim());
            String url = baseUrl + "/api/shopping/session/" + encodedId + "/payment";

            Request request = new Request.Builder()
                    .url(url)
                    .post(body)
                    .tag("session-payment")
                    .build();

            client.newCall(request).enqueue(new Callback() {
                @Override
                public void onFailure(@NonNull Call call, @NonNull IOException e) {
                    if (call.isCanceled()) {
                        return;
                    }
                    dispatchError(callback, "Payment request failed: " + e.getMessage(), -1);
                }

                @Override
                public void onResponse(@NonNull Call call, @NonNull Response response) throws IOException {
                    try (Response res = response) {
                        if (call.isCanceled()) {
                            return;
                        }
                        String responseBody = res.body() != null ? res.body().string() : "";
                        int code = res.code();

                        try {
                            JSONObject json = new JSONObject(responseBody);
                            PaymentResult result = PaymentResult.fromJson(json);

                            if (res.isSuccessful() && result.isSuccess()) {
                                dispatchSuccess(callback, result);
                            } else {
                                String msg = result.getMessage().isEmpty() ? "Payment declined by server" : result.getMessage();
                                dispatchError(callback, msg, code);
                            }
                        } catch (Exception e) {
                            dispatchError(callback, "Invalid payment response from server", code);
                        }
                    }
                }
            });

        } catch (Exception e) {
            dispatchError(callback, "Failed to build payment request: " + e.getMessage(), 400);
        }
    }

    /**
     * Fetch shopping history for a customer.
     * GET /api/shopping/customer/<customer_id>/history
     */
    public void getShoppingHistory(String customerId, final ApiCallback<List<ShoppingHistoryItem>> callback) {
        getShoppingHistoryInternal(customerId, callback, true);
    }

    private void getShoppingHistoryInternal(
            String customerId,
            final ApiCallback<List<ShoppingHistoryItem>> callback,
            final boolean allowFallback
    ) {
        if (customerId == null || customerId.trim().isEmpty()) {
            dispatchError(callback, "Customer ID is required", 400);
            return;
        }

        final String requestBaseUrl = this.baseUrl;
        String encodedId = Uri.encode(customerId.trim());
        String url = requestBaseUrl + "/api/shopping/customer/" + encodedId + "/history";
        Request request = new Request.Builder()
                .url(url)
                .cacheControl(CacheControl.FORCE_NETWORK)
                .get()
                .tag("customer-history")
                .build();

        client.newCall(request).enqueue(new Callback() {
            @Override
            public void onFailure(@NonNull Call call, @NonNull IOException e) {
                if (call.isCanceled()) {
                    return;
                }
                if (allowFallback) {
                    tryFallbackTransportAndRetry(
                            requestBaseUrl,
                            () -> getShoppingHistoryInternal(customerId, callback, false),
                            () -> dispatchError(callback, "Unable to reach server: " + e.getMessage(), -1)
                    );
                } else {
                    dispatchError(callback, "Unable to reach server: " + e.getMessage(), -1);
                }
            }

            @Override
            public void onResponse(@NonNull Call call, @NonNull Response response) throws IOException {
                try (Response res = response) {
                    if (call.isCanceled()) {
                        return;
                    }
                    String responseBody = res.body() != null ? res.body().string() : "";
                    int code = res.code();

                    try {
                        JSONObject json = new JSONObject(responseBody);
                        boolean success = json.optBoolean("success", false);

                        if (res.isSuccessful() && success) {
                            List<ShoppingHistoryItem> list = new ArrayList<>();
                            JSONArray sessionsArr = json.optJSONArray("sessions");
                            if (sessionsArr != null) {
                                for (int i = 0; i < sessionsArr.length(); i++) {
                                    JSONObject sObj = sessionsArr.optJSONObject(i);
                                    if (sObj != null) {
                                        ShoppingHistoryItem item = ShoppingHistoryItem.fromJson(sObj);
                                        if (item != null) {
                                            list.add(item);
                                        }
                                    }
                                }
                            }
                            dispatchSuccess(callback, list);
                        } else {
                            String msg = json.optString("message", "Failed to retrieve history");
                            dispatchError(callback, msg, code);
                        }
                    } catch (Exception e) {
                        dispatchError(callback, "Invalid history response", code);
                    }
                }
            }
        });
    }

    /**
     * Notify backend of customer logout so any completed/paid session is finalized.
     * POST /api/auth/logout
     */
    public void logoutCustomer(String customerId, final ApiCallback<Boolean> callback) {
        if (customerId == null || customerId.trim().isEmpty()) {
            dispatchSuccess(callback, true);
            return;
        }

        try {
            JSONObject bodyJson = new JSONObject();
            bodyJson.put("customer_id", customerId.trim());

            RequestBody body = RequestBody.create(bodyJson.toString(), JSON_MEDIA_TYPE);
            String url = baseUrl + "/api/auth/logout";

            Request request = new Request.Builder()
                    .url(url)
                    .post(body)
                    .tag("auth-logout")
                    .build();

            client.newCall(request).enqueue(new Callback() {
                @Override
                public void onFailure(@NonNull Call call, @NonNull IOException e) {
                    if (call.isCanceled()) {
                        return;
                    }
                    Log.w(TAG, "logoutCustomer failed: " + e.getMessage());
                    dispatchError(callback, "Logout sync failed: " + e.getMessage(), -1);
                }

                @Override
                public void onResponse(@NonNull Call call, @NonNull Response response) {
                    try (Response res = response) {
                        if (call.isCanceled()) {
                            return;
                        }
                        dispatchSuccess(callback, res.isSuccessful());
                    }
                }
            });
        } catch (Exception e) {
            dispatchError(callback, "Failed to build logout request: " + e.getMessage(), 400);
        }
    }

    /**
     * Cancel all calls tagged with the given tag.
     */
    public void cancelCallsWithTag(Object tag) {
        if (tag == null) return;
        for (Call call : client.dispatcher().queuedCalls()) {
            if (tag.equals(call.request().tag())) {
                call.cancel();
            }
        }
        for (Call call : client.dispatcher().runningCalls()) {
            if (tag.equals(call.request().tag())) {
                call.cancel();
            }
        }
    }

    private <T> void dispatchSuccess(final ApiCallback<T> callback, final T result) {
        if (callback == null) return;
        mainHandler.post(() -> callback.onSuccess(result));
    }

    private <T> void dispatchError(final ApiCallback<T> callback, final String message, final int statusCode) {
        if (callback == null) return;
        mainHandler.post(() -> callback.onError(message, statusCode));
    }
}
