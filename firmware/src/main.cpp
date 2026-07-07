// ============================================================
//  NeuralEdge ESP32 — main.cpp
//  Boot: connect Wi-Fi, mount LittleFS, start HTTP server,
//        restore any previously uploaded model.
// ============================================================

#include <Arduino.h>
#include <WiFi.h>
#include <LittleFS.h>

#include "config.h"
#include "http_server.h"
#include "inference_engine.h"
#include "model_descriptor.h"

// -----------------------------------------------------------
// Wi-Fi connection helper
// -----------------------------------------------------------
static bool wifi_connect() {
    Serial.printf("[WiFi] Connecting to %s", WIFI_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED) {
        if (millis() - t0 > WIFI_TIMEOUT_MS) {
            Serial.println("\n[WiFi] Timeout — starting AP mode");
            WiFi.mode(WIFI_AP);
            WiFi.softAP(AP_SSID, AP_PASSWORD);
            Serial.printf("[WiFi] AP IP: %s\n",
                          WiFi.softAPIP().toString().c_str());
            return false;   // AP mode, no STA
        }
        delay(500);
        Serial.print(".");
    }
    Serial.printf("\n[WiFi] Connected — IP: %s\n",
                  WiFi.localIP().toString().c_str());
    return true;
}

// -----------------------------------------------------------
void setup() {
    Serial.begin(115200);
    delay(200);
    Serial.println("\n=== NeuralEdge ESP32 Firmware ===");

    // 1. File system
    if (!LittleFS.begin(true /*format on fail*/)) {
        Serial.println("[FS] FATAL: LittleFS mount failed");
        while (true) delay(1000);
    }
    Serial.println("[FS] LittleFS mounted");

    // 2. Wi-Fi (falls back to AP if credentials missing / timeout)
    wifi_connect();

    // 3. Inference engine — initialise all backends, then try to
    //    restore whatever was previously saved. The FPGA descriptor
    //    (DESCRIPTOR_PATH) takes priority; if absent we fall back to a
    //    saved .tflite model (only when the TFLite backend is compiled in).
    inference_engine_init();
    if (descriptor_exists()) {
        Serial.printf("[INF] Restoring FPGA descriptor from %s\n", DESCRIPTOR_PATH);
        if (inference_engine_load_descriptor()) {
            Serial.println("[INF] FPGA model ready");
        } else {
            Serial.println("[INF] Saved descriptor failed to load — awaiting upload");
        }
    } else if (LittleFS.exists(MODEL_PATH)) {
        Serial.printf("[INF] Restoring saved TFLite model from %s\n", MODEL_PATH);
        if (inference_engine_load(MODEL_PATH)) {
            Serial.println("[INF] Model ready");
        } else {
            Serial.println("[INF] Saved model failed to load — will await new upload");
        }
    } else {
        Serial.println("[INF] No saved model — awaiting upload");
    }

    // 4. HTTP server
    http_server_start();
    Serial.println("[HTTP] Server started");
    Serial.println("=================================");
}

void loop() {
    // HTTP server is handled via AsyncWebServer callbacks
    delay(10);
}
