package com.shopflow.app.network;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

/**
 * Unit tests for ApiClient URL normalization.
 */
public class ApiClientTest {

    @Test
    public void testNormalizeBaseUrl() {
        assertEquals("http://192.168.1.73:5000", ApiClient.normalizeBaseUrl("http://192.168.1.73:5000/"));
        assertEquals("http://192.168.1.73:5000", ApiClient.normalizeBaseUrl("  192.168.1.73:5000///  "));
        assertEquals("https://shop.example.com", ApiClient.normalizeBaseUrl("https://shop.example.com/"));
        assertEquals("", ApiClient.normalizeBaseUrl("   "));
        assertEquals("", ApiClient.normalizeBaseUrl(null));
    }
}
