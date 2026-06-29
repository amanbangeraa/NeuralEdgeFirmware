// ============================================================
//  NeuralEdge ESP32 — inference_engine.cpp
//  TensorFlow Lite Micro runtime wrapper.
//
//  Supports:
//    - MLP (FullyConnected ops)
//    - CNN (Conv2D, DepthwiseConv2D, MaxPool2D, AveragePool2D)
//    - float32 and INT8 quantized models
// ============================================================

#include "inference_engine.h"
#include "config.h"

#include <Arduino.h>
#include <LittleFS.h>

// TFLite Micro headers (from arduino-esp32 or esp-tflite-micro library)
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// -----------------------------------------------------------
// Internal state
// -----------------------------------------------------------
namespace {

// Tensor arena — allocated once in PSRAM if available, else DRAM
alignas(16) static uint8_t s_tensor_arena[TENSOR_ARENA_SIZE];

// Model flatbuffer held in heap (loaded from LittleFS)
static uint8_t* s_model_buf   = nullptr;
static size_t   s_model_size  = 0;
static bool     s_model_ready = false;

static tflite::MicroErrorReporter  s_error_reporter;
static const tflite::Model*        s_model     = nullptr;
static tflite::MicroInterpreter*   s_interp    = nullptr;

// Op resolver — register every op type you need here.
// Using MicroMutableOpResolver lets you add only what's needed,
// saving ~50 KB compared to AllOpsResolver.
using Resolver = tflite::MicroMutableOpResolver<16>;
static Resolver s_resolver;

static char s_model_info[256] = "No model loaded";

// -----------------------------------------------------------
// Build a string describing the model's IO tensors
// -----------------------------------------------------------
static void build_model_info() {
    if (!s_interp) return;

    TfLiteTensor* in  = s_interp->input(0);
    TfLiteTensor* out = s_interp->output(0);

    // Flatten input shape
    char in_shape[64]  = "";
    char out_shape[64] = "";
    for (int i = 0; i < in->dims->size; i++) {
        char tmp[16];
        snprintf(tmp, sizeof(tmp), "%s%d",
                 (i ? "×" : ""), in->dims->data[i]);
        strncat(in_shape, tmp, sizeof(in_shape) - strlen(in_shape) - 1);
    }
    for (int i = 0; i < out->dims->size; i++) {
        char tmp[16];
        snprintf(tmp, sizeof(tmp), "%s%d",
                 (i ? "×" : ""), out->dims->data[i]);
        strncat(out_shape, tmp, sizeof(out_shape) - strlen(out_shape) - 1);
    }

    const char* dtype = (in->type == kTfLiteFloat32) ? "float32" : "int8";
    snprintf(s_model_info, sizeof(s_model_info),
             "input: [%s] output: [%s] dtype: %s size: %u B",
             in_shape, out_shape, dtype, (unsigned)s_model_size);
}

} // namespace

// -----------------------------------------------------------
void inference_engine_init() {
    // Register all ops we might need:
    // FullyConnected (MLP), Conv2D / DepthwiseConv2D / MaxPool (CNN)
    s_resolver.AddFullyConnected();
    s_resolver.AddConv2D();
    s_resolver.AddDepthwiseConv2D();
    s_resolver.AddMaxPool2D();
    s_resolver.AddAveragePool2D();
    s_resolver.AddReshape();
    s_resolver.AddSoftmax();
    s_resolver.AddRelu();
    s_resolver.AddRelu6();
    s_resolver.AddAdd();
    s_resolver.AddMul();
    s_resolver.AddPad();
    s_resolver.AddQuantize();
    s_resolver.AddDequantize();
    s_resolver.AddFlattened();
    s_resolver.AddLogistic();

    Serial.println("[INF] Op resolver initialised");
}

// -----------------------------------------------------------
bool inference_engine_load(const char* path) {
    inference_engine_reset();   // free any existing model

    File f = LittleFS.open(path, "r");
    if (!f) {
        Serial.printf("[INF] Cannot open %s\n", path);
        return false;
    }

    s_model_size = f.size();
    if (s_model_size == 0 || s_model_size > MODEL_MAX_BYTES) {
        Serial.printf("[INF] Model size %u invalid (max %u)\n",
                      (unsigned)s_model_size, MODEL_MAX_BYTES);
        f.close();
        return false;
    }

    // Allocate buffer — prefer PSRAM if the board has it
    s_model_buf = (uint8_t*)(ps_malloc ? ps_malloc(s_model_size)
                                       : malloc(s_model_size));
    if (!s_model_buf) {
        Serial.printf("[INF] OOM — cannot allocate %u B\n",
                      (unsigned)s_model_size);
        f.close();
        return false;
    }

    size_t read = f.read(s_model_buf, s_model_size);
    f.close();
    if (read != s_model_size) {
        Serial.println("[INF] Short read from file");
        free(s_model_buf);
        s_model_buf = nullptr;
        return false;
    }

    // Validate flatbuffer magic / schema
    s_model = tflite::GetModel(s_model_buf);
    if (s_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("[INF] Schema mismatch: got %u, need %u\n",
                      s_model->version(), TFLITE_SCHEMA_VERSION);
        free(s_model_buf);
        s_model_buf = nullptr;
        return false;
    }

    // Build interpreter
    s_interp = new tflite::MicroInterpreter(
        s_model, s_resolver,
        s_tensor_arena, TENSOR_ARENA_SIZE,
        &s_error_reporter);

    if (s_interp->AllocateTensors() != kTfLiteOk) {
        Serial.println("[INF] AllocateTensors failed — arena too small?");
        delete s_interp;
        s_interp = nullptr;
        free(s_model_buf);
        s_model_buf = nullptr;
        return false;
    }

    s_model_ready = true;
    build_model_info();
    Serial.printf("[INF] Loaded: %s\n", s_model_info);
    return true;
}

// -----------------------------------------------------------
InferenceResult inference_engine_run(const uint8_t* input_data,
                                     size_t         input_len) {
    InferenceResult res{};
    if (!s_model_ready || !s_interp) {
        snprintf(res.error_msg, sizeof(res.error_msg), "No model loaded");
        return res;
    }

    TfLiteTensor* input_tensor = s_interp->input(0);

    // Size check
    size_t expected = input_tensor->bytes;
    if (input_len != expected) {
        snprintf(res.error_msg, sizeof(res.error_msg),
                 "Input size mismatch: got %u expected %u",
                 (unsigned)input_len, (unsigned)expected);
        return res;
    }

    // Copy data into input tensor
    memcpy(input_tensor->data.raw, input_data, input_len);

    uint32_t t0 = micros();
    if (s_interp->Invoke() != kTfLiteOk) {
        snprintf(res.error_msg, sizeof(res.error_msg), "Invoke failed");
        return res;
    }
    res.latency_us = micros() - t0;

    TfLiteTensor* output_tensor = s_interp->output(0);
    size_t n = 1;
    for (int i = 0; i < output_tensor->dims->size; i++)
        n *= output_tensor->dims->data[i];

    // Convert to float for uniform handling (quantized or not)
    static float s_out_buf[1024];
    if (n > 1024) n = 1024;

    if (output_tensor->type == kTfLiteFloat32) {
        memcpy(s_out_buf, output_tensor->data.f, n * sizeof(float));
    } else if (output_tensor->type == kTfLiteInt8) {
        float scale = output_tensor->params.scale;
        int32_t zp  = output_tensor->params.zero_point;
        for (size_t i = 0; i < n; i++)
            s_out_buf[i] = (output_tensor->data.int8[i] - zp) * scale;
    } else {
        snprintf(res.error_msg, sizeof(res.error_msg),
                 "Unsupported output dtype %d", output_tensor->type);
        return res;
    }

    // Argmax
    int best = 0;
    for (size_t i = 1; i < n; i++)
        if (s_out_buf[i] > s_out_buf[best]) best = (int)i;

    res.ok          = true;
    res.class_id    = best;
    res.confidence  = s_out_buf[best];
    res.raw_outputs = s_out_buf;
    res.num_outputs = n;
    return res;
}

// -----------------------------------------------------------
bool inference_engine_ready() { return s_model_ready; }

// -----------------------------------------------------------
const char* inference_engine_model_info() { return s_model_info; }

// -----------------------------------------------------------
void inference_engine_reset() {
    s_model_ready = false;
    if (s_interp) { delete s_interp; s_interp = nullptr; }
    if (s_model_buf) { free(s_model_buf); s_model_buf = nullptr; }
    s_model = nullptr;
    snprintf(s_model_info, sizeof(s_model_info), "No model loaded");
}
