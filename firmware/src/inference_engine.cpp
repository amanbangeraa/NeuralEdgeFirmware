// ============================================================
//  NeuralEdge ESP32 — inference_engine.cpp
//  Backend-agnostic inference facade.
//
//  Routes inference to one of two backends selected at runtime:
//    • FPGA   — Basys3 MLP accelerator over UART2 (default)
//    • TFLite — TensorFlow Lite Micro (when ESP32_ENABLE_TFLITE)
//
//  The HTTP layer only ever calls the facade functions declared in
//  inference_engine.h; it never touches a backend directly. Adding
//  a new backend (e.g. runtime-weight FPGA) means implementing the
//  same load/run/ready/info/reset contract here, with no HTTP changes.
// ============================================================

#include "inference_engine.h"
#include "config.h"
#include "fpga_accel.h"
#include "model_descriptor.h"

#include <Arduino.h>
#include <LittleFS.h>

// ============================================================
//  Active-backend state (shared by both backends)
// ============================================================
namespace {
    InferenceBackendId s_active = BACKEND_NONE;
    char s_model_info[256] = "No model loaded";

    // ---- FPGA backend state ----
    ModelDescriptor s_descriptor;          // parsed descriptor
    bool            s_descriptor_ready = false;

    void build_fpga_info() {
        if (!s_descriptor_ready) {
            snprintf(s_model_info, sizeof(s_model_info), "No model loaded");
            return;
        }
        descriptor_info_string(&s_descriptor, s_model_info, sizeof(s_model_info));
    }
}

// ============================================================
//  TFLite Micro backend (compiled in only when requested)
// ============================================================
#ifdef ESP32_ENABLE_TFLITE

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite_backend {
    // Tensor arena — heap-allocated at init time (PSRAM if available).
    static uint8_t* s_tensor_arena = nullptr;

    // Model flatbuffer held in heap (loaded from LittleFS)
    static uint8_t* s_model_buf   = nullptr;
    static size_t   s_model_size  = 0;
    static bool     s_model_ready = false;

    static tflite::MicroErrorReporter  s_error_reporter;
    static const tflite::Model*        s_model     = nullptr;
    static tflite::MicroInterpreter*   s_interp    = nullptr;

    using Resolver = tflite::MicroMutableOpResolver<16>;
    static Resolver s_resolver;

    static char s_tflite_info[256] = "No model loaded";

    static void build_tflite_info() {
        if (!s_interp) { snprintf(s_tflite_info, sizeof(s_tflite_info),
                                  "No model loaded"); return; }
        TfLiteTensor* in  = s_interp->input(0);
        TfLiteTensor* out = s_interp->output(0);

        char in_shape[64]  = "";
        char out_shape[64] = "";
        for (int i = 0; i < in->dims->size; i++) {
            char tmp[16];
            snprintf(tmp, sizeof(tmp), "%s%d", (i ? "x" : ""), in->dims->data[i]);
            strncat(in_shape, tmp, sizeof(in_shape) - strlen(in_shape) - 1);
        }
        for (int i = 0; i < out->dims->size; i++) {
            char tmp[16];
            snprintf(tmp, sizeof(tmp), "%s%d", (i ? "x" : ""), out->dims->data[i]);
            strncat(out_shape, tmp, sizeof(out_shape) - strlen(out_shape) - 1);
        }
        const char* dtype = (in->type == kTfLiteFloat32) ? "float32" : "int8";
        snprintf(s_tflite_info, sizeof(s_tflite_info),
                 "input: [%s] output: [%s] dtype: %s size: %u B",
                 in_shape, out_shape, dtype, (unsigned)s_model_size);
    }

    void init() {
        if (!s_tensor_arena) {
            s_tensor_arena = static_cast<uint8_t*>(
                ps_malloc ? ps_malloc(TENSOR_ARENA_SIZE) : malloc(TENSOR_ARENA_SIZE));
            if (!s_tensor_arena) {
                Serial.printf("[TFLITE] OOM — cannot allocate %u B arena\n",
                              (unsigned)TENSOR_ARENA_SIZE);
                return;
            }
            memset(s_tensor_arena, 0, TENSOR_ARENA_SIZE);
        }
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
        s_resolver.AddLogistic();
        Serial.println("[TFLITE] Op resolver initialised");
    }

    bool load(const char* path) {
        reset();
        File f = LittleFS.open(path, "r");
        if (!f) { Serial.printf("[TFLITE] Cannot open %s\n", path); return false; }

        s_model_size = f.size();
        if (s_model_size == 0 || s_model_size > MODEL_MAX_BYTES) {
            Serial.printf("[TFLITE] size %u invalid (max %u)\n",
                          (unsigned)s_model_size, (unsigned)MODEL_MAX_BYTES);
            f.close(); return false;
        }
        s_model_buf = (uint8_t*)(ps_malloc ? ps_malloc(s_model_size)
                                           : malloc(s_model_size));
        if (!s_model_buf) { f.close(); return false; }

        size_t rd = f.read(s_model_buf, s_model_size);
        f.close();
        if (rd != s_model_size) { free(s_model_buf); s_model_buf=nullptr; return false; }

        s_model = tflite::GetModel(s_model_buf);
        if (s_model->version() != TFLITE_SCHEMA_VERSION) {
            Serial.printf("[TFLITE] schema mismatch\n");
            free(s_model_buf); s_model_buf=nullptr; return false;
        }
        s_interp = new tflite::MicroInterpreter(
            s_model, s_resolver, s_tensor_arena, TENSOR_ARENA_SIZE, &s_error_reporter);
        if (s_interp->AllocateTensors() != kTfLiteOk) {
            Serial.println("[TFLITE] AllocateTensors failed");
            delete s_interp; s_interp=nullptr; free(s_model_buf); s_model_buf=nullptr;
            return false;
        }
        s_model_ready = true;
        build_tflite_info();
        Serial.printf("[TFLITE] Loaded: %s\n", s_tflite_info);
        return true;
    }

    InferenceResult run(const uint8_t* input_data, size_t input_len) {
        InferenceResult res{};
        if (!s_model_ready || !s_interp) {
            snprintf(res.error_msg, sizeof(res.error_msg), "No TFLite model loaded");
            return res;
        }
        TfLiteTensor* input_tensor = s_interp->input(0);
        size_t expected = input_tensor->bytes;
        if (input_len != expected) {
            snprintf(res.error_msg, sizeof(res.error_msg),
                     "Input size mismatch: got %u expected %u",
                     (unsigned)input_len, (unsigned)expected);
            return res;
        }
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
        int best = 0;
        for (size_t i = 1; i < n; i++)
            if (s_out_buf[i] > s_out_buf[best]) best = (int)i;

        res.ok = true;
        res.class_id   = best;
        res.confidence = s_out_buf[best];
        res.raw_outputs = s_out_buf;
        res.num_outputs = n;
        return res;
    }

    bool ready() { return s_model_ready; }
    const char* info() { return s_tflite_info; }

    void reset() {
        s_model_ready = false;
        if (s_interp) { delete s_interp; s_interp = nullptr; }
        if (s_model_buf) { free(s_model_buf); s_model_buf = nullptr; }
        s_model = nullptr;
        snprintf(s_tflite_info, sizeof(s_tflite_info), "No model loaded");
    }
} // namespace tflite_backend
#endif // ESP32_ENABLE_TFLITE

// ============================================================
//  FPGA backend
// ============================================================
namespace fpga_backend {
    void init() {
        fpga_accel_init();
    }

    bool load_descriptor() {
        if (!descriptor_load(&s_descriptor)) {
            s_descriptor_ready = false;
            return false;
        }
        s_descriptor_ready = true;
        build_fpga_info();
        Serial.printf("[FPGA] descriptor loaded: %s\n", s_model_info);
        return true;
    }

    bool save_descriptor(const char* json, size_t len) {
        if (!descriptor_save_raw(json, len)) return false;
        return load_descriptor();
    }

    InferenceResult run(const uint8_t* input_data, size_t input_len) {
        InferenceResult res{};
        if (!s_descriptor_ready) {
            snprintf(res.error_msg, sizeof(res.error_msg), "No FPGA descriptor loaded");
            return res;
        }
        if (!fpga_accel_ready()) {
            snprintf(res.error_msg, sizeof(res.error_msg), "FPGA UART not initialised");
            return res;
        }

        // The HTTP layer sends float32 input (input_size values).
        // Quantize each to uint8 per the descriptor, then stream to FPGA.
        size_t n = s_descriptor.input_size;
        if (input_len != n * sizeof(float)) {
            snprintf(res.error_msg, sizeof(res.error_msg),
                     "Input size mismatch: got %u expected %u floats",
                     (unsigned)(input_len / sizeof(float)), (unsigned)n);
            return res;
        }

        const float* floats = (const float*)input_data;
        uint8_t* bytes = (uint8_t*)malloc(n);
        if (!bytes) {
            snprintf(res.error_msg, sizeof(res.error_msg), "OOM quantizing input");
            return res;
        }
        for (size_t i = 0; i < n; i++)
            bytes[i] = descriptor_quantize(&s_descriptor, floats[i]);

        // Flush any stray RX bytes so we read a fresh response.
        fpga_accel_flush_rx();

        uint32_t t0 = micros();
        bool sent = fpga_accel_send_input(bytes, n);
        free(bytes);
        if (!sent) {
            snprintf(res.error_msg, sizeof(res.error_msg), "FPGA send failed");
            return res;
        }

        uint8_t class_id = 0;
        if (!fpga_accel_read_class(&class_id, FPGA_RESPONSE_TIMEOUT_MS)) {
            snprintf(res.error_msg, sizeof(res.error_msg),
                     "FPGA no response (timeout %u ms)", FPGA_RESPONSE_TIMEOUT_MS);
            return res;
        }
        res.latency_us = micros() - t0;

        res.ok        = true;
        res.class_id  = class_id;
        // The FPGA returns only a 1-byte class index — no confidence or
        // raw output vector. Leave those empty for the FPGA backend.
        res.confidence  = 0.0f;
        res.raw_outputs = nullptr;
        res.num_outputs = 0;
        strncpy(res.label, descriptor_label(&s_descriptor, class_id),
                 sizeof(res.label) - 1);
        return res;
    }

    bool ready() { return s_descriptor_ready && fpga_accel_ready(); }
    const char* info() { return s_model_info; }

    void reset() {
        s_descriptor_ready = false;
        build_fpga_info();
    }
} // namespace fpga_backend

// ============================================================
//  Facade — called by http_server.cpp and main.cpp
// ============================================================
void inference_engine_init() {
    // FPGA backend is always available.
    fpga_backend::init();
#ifdef ESP32_ENABLE_TFLITE
    tflite_backend::init();
#endif
}

// ---- TFLite load ----
bool inference_engine_load(const char* path) {
#ifdef ESP32_ENABLE_TFLITE
    if (tflite_backend::load(path)) {
        // Switch active backend to TFLite; drop any FPGA descriptor.
        fpga_backend::reset();
        s_active = BACKEND_TFLITE;
        strncpy(s_model_info, tflite_backend::info(), sizeof(s_model_info) - 1);
        return true;
    }
    return false;
#else
    (void)path;
    Serial.println("[INF] TFLite backend not compiled in (ESP32_ENABLE_TFLITE undefined)");
    return false;
#endif
}

// ---- FPGA descriptor load ----
bool inference_engine_load_descriptor() {
    if (fpga_backend::load_descriptor()) {
#ifdef ESP32_ENABLE_TFLITE
        tflite_backend::reset();
#endif
        s_active = BACKEND_FPGA;
        strncpy(s_model_info, fpga_backend::info(), sizeof(s_model_info) - 1);
        return true;
    }
    return false;
}

bool inference_engine_save_descriptor(const char* json, size_t len) {
    if (fpga_backend::save_descriptor(json, len)) {
#ifdef ESP32_ENABLE_TFLITE
        tflite_backend::reset();
#endif
        s_active = BACKEND_FPGA;
        strncpy(s_model_info, fpga_backend::info(), sizeof(s_model_info) - 1);
        return true;
    }
    return false;
}

// ---- Run via active backend ----
InferenceResult inference_engine_run(const uint8_t* input_data,
                                      size_t         input_len) {
    switch (s_active) {
        case BACKEND_FPGA:   return fpga_backend::run(input_data, input_len);
#ifdef ESP32_ENABLE_TFLITE
        case BACKEND_TFLITE: return tflite_backend::run(input_data, input_len);
#endif
        default: {
            InferenceResult res{};
            snprintf(res.error_msg, sizeof(res.error_msg), "No model loaded");
            return res;
        }
    }
}

bool inference_engine_ready() {
    switch (s_active) {
        case BACKEND_FPGA:   return fpga_backend::ready();
#ifdef ESP32_ENABLE_TFLITE
        case BACKEND_TFLITE: return tflite_backend::ready();
#endif
        default: return false;
    }
}

InferenceBackendId inference_engine_active_backend() { return s_active; }

const char* inference_engine_backend_name() {
    switch (s_active) {
        case BACKEND_FPGA:   return "fpga";
        case BACKEND_TFLITE: return "tflite";
        default:             return "none";
    }
}

const char* inference_engine_model_info() { return s_model_info; }

bool inference_engine_fpga_link_ready() { return fpga_accel_ready(); }

void inference_engine_reset() {
    fpga_backend::reset();
#ifdef ESP32_ENABLE_TFLITE
    tflite_backend::reset();
#endif
    s_active = BACKEND_NONE;
    snprintf(s_model_info, sizeof(s_model_info), "No model loaded");
}
