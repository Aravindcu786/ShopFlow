package com.shopflow.app;

import android.content.Context;
import android.text.InputType;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.Toast;

import androidx.appcompat.app.AlertDialog;

import com.shopflow.app.network.ApiCallback;
import com.shopflow.app.network.ApiClient;

/**
 * Shared dialog helper to inspect, test, and update the backend server URL at runtime.
 */
public final class ServerUrlDialogHelper {

    private ServerUrlDialogHelper() {}

    public static void show(Context context, Runnable onUpdated) {
        ApiClient apiClient = ApiClient.getInstance();

        LinearLayout container = new LinearLayout(context);
        container.setOrientation(LinearLayout.VERTICAL);
        int padH = (int) (20 * context.getResources().getDisplayMetrics().density);
        int padV = (int) (8 * context.getResources().getDisplayMetrics().density);
        container.setPadding(padH, padV, padH, 0);

        EditText input = new EditText(context);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        input.setText(apiClient.getBaseUrl());
        input.setSelection(input.getText().length());
        input.setHint("http://192.168.1.73:5000");
        container.addView(input);

        new AlertDialog.Builder(context)
                .setTitle("Backend Server URL")
                .setMessage("Enter the ShopFlow Flask server URL.\n• Wi-Fi: http://<PC-IP>:5000\n• USB (adb reverse): http://127.0.0.1:5000\n• Default: " + apiClient.getDefaultBaseUrl())
                .setView(container)
                .setPositiveButton("Save & Test", (dialog, which) -> {
                    String entered = input.getText() != null ? input.getText().toString() : "";
                    String normalized = ApiClient.normalizeBaseUrl(entered);
                    if (normalized.isEmpty()) {
                        Toast.makeText(context, "Please enter a valid URL", Toast.LENGTH_SHORT).show();
                        return;
                    }
                    apiClient.setCustomBaseUrl(context, normalized);
                    if (onUpdated != null) {
                        onUpdated.run();
                    }
                    apiClient.checkHealth(normalized, new ApiCallback<Boolean>() {
                        @Override
                        public void onSuccess(Boolean ok) {
                            Toast.makeText(context, "Connected to " + normalized, Toast.LENGTH_SHORT).show();
                        }

                        @Override
                        public void onError(String errorMessage, int statusCode) {
                            Toast.makeText(context, "Saved URL, but server unreachable: " + errorMessage, Toast.LENGTH_LONG).show();
                        }
                    });
                })
                .setNeutralButton("Reset Default", (dialog, which) -> {
                    apiClient.clearCustomBaseUrl(context);
                    if (onUpdated != null) {
                        onUpdated.run();
                    }
                    Toast.makeText(context, "Reset to " + apiClient.getBaseUrl(), Toast.LENGTH_SHORT).show();
                })
                .setNegativeButton("Cancel", null)
                .show();
    }
}
