#pragma once

// ============================================================
//  NeuralEdge ESP32 — config.h
//  Edit this file to match your environment.
// ============================================================

// --- Wi-Fi credentials ---
#define WIFI_SSID       "YOUR_SSID"
#define WIFI_PASSWORD   "YOUR_PASSWORD"
#define WIFI_TIMEOUT_MS 10000

// Fallback AP (when no STA connection)
#define AP_SSID         "NeuralEdge"
#define AP_PASSWORD     "neuralEdge123"

// --- Model storage ---
// Path inside LittleFS where the uploaded model is persisted
#define MODEL_PATH      "/model.tflite"

// Maximum .tflite file size accepted over OTA (bytes)
// Default: 512 KB — enough for most MLP / small CNN models
#define MODEL_MAX_BYTES (512 * 1024)

// --- TFLite Micro tensor arena ---
// Increase if you see "AllocateTensors failed" for large models.
// Rule of thumb: model_size * 3 is a safe starting point.
#define TENSOR_ARENA_SIZE (96 * 1024)   // 96 KB

// --- HTTP server ---
#define HTTP_PORT 80

// --- Serial baud rate ---
#define SERIAL_BAUD 115200
