#pragma once
#include <stdint.h>
#include <stddef.h>

// ============================================================
//  NeuralEdge ESP32 — inference_engine.h
//  Backend-agnostic inference facade.
//
//  The ESP32 can run inference on one of two backends:
//    • FPGA   — offloads MLP inference to the Basys3 accelerator
//               over UART2. "Loading a model" = storing a JSON
//               descriptor (input size, quantization, labels).
//    • TFLite — runs a .tflite model locally via TensorFlow Lite
//               Micro. Only compiled in when ESP32_ENABLE_TFLITE
//               is defined in config.h.
//
//  The active backend is selected at runtime by what was loaded:
//    inference_engine_load_descriptor()  → FPGA backend
//    inference_engine_load(path)         → TFLite backend
//
//  http_server.cpp talks only to this facade; it never touches a
//  backend directly, so new backends (e.g. runtime-weight FPGA)
//  can be added without changing the HTTP layer.
// ============================================================

// Which backend is active (or none).
enum InferenceBackendId {
    BACKEND_NONE   = 0,
    BACKEND_FPGA   = 1,
    BACKEND_TFLITE = 2,
};

struct InferenceResult {
    bool     ok;            // false if engine not ready / error
    int      class_id;      // argmax of output tensor
    float    confidence;    // output[class_id] (0–1 for softmax models)
    float*   raw_outputs;   // pointer to output tensor data (FPGA: null)
    size_t   num_outputs;   // length of raw_outputs (FPGA: 0)
    uint32_t latency_us;    // wall-clock inference time
    char     error_msg[64]; // non-empty on failure
    char     label[24];     // human-readable class label (FPGA backend)
};

// Call once at boot to initialise all available backends.
void inference_engine_init();

// --- TFLite backend (only when ESP32_ENABLE_TFLITE is defined) ---
// Load a flatbuffer model from LittleFS path.
// Returns true on success; on failure the previous model (if any) is kept.
bool inference_engine_load(const char* path);

// --- FPGA backend ---
// Load a model descriptor from LittleFS (DESCRIPTOR_PATH).
// Returns true on success.
bool inference_engine_load_descriptor();

// Save a raw descriptor JSON blob to LittleFS and activate the FPGA
// backend. Used by POST /upload. Returns true on success.
bool inference_engine_save_descriptor(const char* json, size_t len);

// Run inference on raw byte input via the active backend.
//   • TFLite backend: input_data must match the model's input tensor
//     dtype and shape (float32 or int8).
//   • FPGA backend:   input_data is float32 (input_size values); the
//     backend quantizes each to uint8 per the descriptor before
//     streaming to the FPGA.
InferenceResult inference_engine_run(const uint8_t* input_data,
                                     size_t         input_len);

// Returns true if a model is loaded and ready on any backend.
bool inference_engine_ready();

// Returns the id of the active backend.
InferenceBackendId inference_engine_active_backend();

// Returns a human-readable name for the active backend ("fpga",
// "tflite", or "none").
const char* inference_engine_backend_name();

// Returns a human-readable description of the loaded model
// (input shape, output shape, dtype, param count / descriptor info)
const char* inference_engine_model_info();

// Returns true if the FPGA UART link is initialised.
bool inference_engine_fpga_link_ready();

// Free all backend resources (call before loading a new model).
void inference_engine_reset();
