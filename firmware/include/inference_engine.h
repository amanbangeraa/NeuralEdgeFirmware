#pragma once
#include <stdint.h>
#include <stddef.h>

// ============================================================
//  NeuralEdge ESP32 — inference_engine.h
//  Thin wrapper around TensorFlow Lite Micro.
//  Supports any MLP or CNN model that fits in the tensor arena.
// ============================================================

struct InferenceResult {
    bool     ok;            // false if engine not ready / error
    int      class_id;      // argmax of output tensor
    float    confidence;    // output[class_id] (0–1 for softmax models)
    float*   raw_outputs;   // pointer to output tensor data
    size_t   num_outputs;   // length of raw_outputs
    uint32_t latency_us;    // wall-clock inference time
    char     error_msg[64]; // non-empty on failure
};

// Call once at boot to allocate the tensor arena
void inference_engine_init();

// Load a flatbuffer model from LittleFS path.
// Returns true on success; on failure the previous model (if any) is kept.
bool inference_engine_load(const char* path);

// Run inference on raw byte input.
// input_data must match the model's input tensor dtype and shape.
InferenceResult inference_engine_run(const uint8_t* input_data,
                                     size_t         input_len);

// Returns true if a model is loaded and ready
bool inference_engine_ready();

// Returns a human-readable description of the loaded model
// (input shape, output shape, dtype, param count)
const char* inference_engine_model_info();

// Free all TFLite resources (call before loading a new model)
void inference_engine_reset();
