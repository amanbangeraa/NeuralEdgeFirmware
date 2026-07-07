#pragma once

// ============================================================
//  NeuralEdge ESP32 — config.h
//  Edit this file to match your environment.
//
//  This firmware can run inference on one of two backends:
//    • FPGA  — offloads MLP inference to the Basys3 accelerator
//              over UART2 (default, recommended).
//    • TFLite — runs the model locally on the ESP32 using
//              TensorFlow Lite Micro (optional fallback).
//  Define ESP32_ENABLE_TFLITE below to compile the TFLite
//  backend in. The active backend is selected at runtime by
//  the model loaded (descriptor → FPGA, .tflite → TFLite).
// ============================================================

// --- Wi-Fi credentials ---
#define WIFI_SSID       "JustWhyy-Fi"
#define WIFI_PASSWORD   "3.1415926"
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

// ============================================================
//  Backend selection
// ============================================================
// Compile the TensorFlow Lite Micro backend in. When undefined,
// only the FPGA backend is available and the TFLite library is
// not referenced (smaller binary, no arena allocation).
// #define ESP32_ENABLE_TFLITE

// ============================================================
//  FPGA accelerator link (Basys3 over UART)
// ============================================================
// The FPGA runs a fixed-topology MLP baked into its bitstream.
// The ESP32 streams raw uint8 input bytes to the FPGA and reads
// back a single uint8 class index. See docs/FPGA_INTEGRATION.md.
//
// IMPORTANT: on ESP32-WROVER (PSRAM) boards, GPIO 16/17 are
// wired to the PSRAM and CANNOT be used for UART2. We use
// GPIO 25/26 which are safe on all ESP32 variants.
#define FPGA_UART_NUM      UART_NUM_2
#define FPGA_UART_TX_PIN   25      // ESP32 TX → FPGA RX
#define FPGA_UART_RX_PIN   26      // ESP32 RX ← FPGA TX
#define FPGA_UART_BAUD     115200
#define FPGA_UART_BUF_SIZE 1024

// Maximum input bytes the FPGA backend will accept in one shot.
// Thermal model = 1024 B (32×32), MNIST = 784 B (28×28).
#define FPGA_INPUT_MAX_BYTES 1024

// How long (ms) to wait for the FPGA to return a class byte.
// At 115200 baud, 1024 B input takes ~89 ms to transfer; the
// FPGA computes in <1 ms, so 500 ms is a generous timeout.
#define FPGA_RESPONSE_TIMEOUT_MS 500

// Handshake: on init, the ESP32 sends this byte and expects the
// FPGA to echo it back to confirm the link is alive. The default
// Basys3 firmware does not implement this yet — see the note in
// fpga_accel.cpp. Set to 0 to disable the handshake.
#define FPGA_HANDSHAKE_BYTE 0xA5

// ============================================================
//  Model descriptor (FPGA backend)
// ============================================================
// Path inside LittleFS where the FPGA model descriptor is stored.
#define DESCRIPTOR_PATH    "/model.json"

// Maximum number of class labels stored in a descriptor.
#define DESCRIPTOR_MAX_LABELS 16
// Maximum length of a single label string.
#define DESCRIPTOR_LABEL_LEN  24
// Maximum JSON size accepted on POST /upload for a descriptor.
#define DESCRIPTOR_MAX_BYTES  2048
