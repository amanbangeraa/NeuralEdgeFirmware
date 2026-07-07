// ============================================================
//  NeuralEdge ESP32 — model_descriptor.cpp
//  Parse / persist the FPGA model descriptor JSON in LittleFS.
// ============================================================

#include "model_descriptor.h"
#include "config.h"

#include <Arduino.h>
#include <LittleFS.h>
#include <ArduinoJson.h>
#include <math.h>

// -----------------------------------------------------------
bool descriptor_parse_json(const char* json, size_t len,
                           ModelDescriptor* desc) {
    if (!desc) return false;
    memset(desc, 0, sizeof(*desc));
    desc->valid = false;

    if (!json || len == 0) {
        Serial.println("[DESC] empty JSON");
        return false;
    }

    StaticJsonDocument<DESCRIPTOR_MAX_BYTES> doc;
    DeserializationError err = deserializeJson(doc, json, len);
    if (err) {
        Serial.printf("[DESC] JSON parse error: %s\n", err.c_str());
        return false;
    }

    // backend field is informational; we only get here for the fpga path.
    const char* name = doc["name"] | "fpga-model";
    strncpy(desc->name, name, sizeof(desc->name) - 1);

    desc->input_size = doc["input_size"] | 0;
    if (desc->input_size == 0 ||
        desc->input_size > FPGA_INPUT_MAX_BYTES) {
        Serial.printf("[DESC] invalid input_size %u (max %u)\n",
                      desc->input_size, FPGA_INPUT_MAX_BYTES);
        return false;
    }

    desc->input_scale       = doc["input_scale"]       | 1.0f;
    desc->input_zero_point  = doc["input_zero_point"]  | 0;
    desc->num_classes       = doc["num_classes"]       | 0;
    if (desc->num_classes == 0 ||
        desc->num_classes > DESCRIPTOR_MAX_LABELS) {
        Serial.printf("[DESC] invalid num_classes %u (max %u)\n",
                      desc->num_classes, DESCRIPTOR_MAX_LABELS);
        return false;
    }

    JsonArray labels = doc["labels"].as<JsonArray>();
    uint16_t i = 0;
    for (JsonVariant v : labels) {
        if (i >= desc->num_classes) break;
        const char* s = v.as<const char*>();
        if (s) strncpy(desc->labels[i], s, DESCRIPTOR_LABEL_LEN - 1);
        i++;
    }
    // If fewer labels than classes were supplied, fill with "?".
    for (; i < desc->num_classes; i++) {
        strcpy(desc->labels[i], "?");
    }

    desc->valid = true;
    Serial.printf("[DESC] parsed '%s' | %u-in | %u-class\n",
                  desc->name, desc->input_size, desc->num_classes);
    return true;
}

// -----------------------------------------------------------
bool descriptor_load(ModelDescriptor* desc) {
    if (!desc) return false;
    memset(desc, 0, sizeof(*desc));
    desc->valid = false;

    if (!LittleFS.exists(DESCRIPTOR_PATH)) {
        return false;
    }

    File f = LittleFS.open(DESCRIPTOR_PATH, "r");
    if (!f) return false;

    size_t sz = f.size();
    if (sz == 0 || sz > DESCRIPTOR_MAX_BYTES) {
        Serial.printf("[DESC] descriptor file size %u invalid\n",
                      (unsigned)sz);
        f.close();
        return false;
    }

    char* buf = (char*)malloc(sz + 1);
    if (!buf) { f.close(); return false; }
    size_t rd = f.readBytes(buf, sz);
    f.close();
    buf[rd] = '\0';

    bool ok = descriptor_parse_json(buf, rd, desc);
    free(buf);
    return ok;
}

// -----------------------------------------------------------
bool descriptor_save_raw(const char* json, size_t len) {
    if (!json || len == 0 || len > DESCRIPTOR_MAX_BYTES) {
        Serial.printf("[DESC] refusing to save: len=%u\n", (unsigned)len);
        return false;
    }
    // Validate before persisting so we never store a bad descriptor.
    ModelDescriptor tmp;
    if (!descriptor_parse_json(json, len, &tmp)) {
        return false;
    }

    File f = LittleFS.open(DESCRIPTOR_PATH, "w");
    if (!f) {
        Serial.println("[DESC] cannot open descriptor for writing");
        return false;
    }
    size_t wr = f.write((const uint8_t*)json, len);
    f.close();
    if (wr != len) {
        Serial.println("[DESC] short write");
        return false;
    }
    Serial.printf("[DESC] saved descriptor (%u bytes)\n", (unsigned)wr);
    return true;
}

// -----------------------------------------------------------
bool descriptor_delete() {
    if (!LittleFS.exists(DESCRIPTOR_PATH)) return true;
    return LittleFS.remove(DESCRIPTOR_PATH);
}

// -----------------------------------------------------------
bool descriptor_exists() {
    return LittleFS.exists(DESCRIPTOR_PATH);
}

// -----------------------------------------------------------
void descriptor_info_string(const ModelDescriptor* desc,
                            char* out, size_t out_len) {
    if (!desc || !desc->valid) {
        snprintf(out, out_len, "No descriptor loaded");
        return;
    }
    snprintf(out, out_len, "%s | %u-in | %u-class | fpga",
             desc->name, desc->input_size, desc->num_classes);
}

// -----------------------------------------------------------
uint8_t descriptor_quantize(const ModelDescriptor* desc, float x) {
    if (!desc || desc->input_scale == 0.0f) {
        // No scale → assume already in [0,255] range.
        return (uint8_t)constrain((int)roundf(x), 0, 255);
    }
    // q = round(x / scale + zero_point)
    long q = lroundf(x / desc->input_scale + (float)desc->input_zero_point);
    if (q < 0)   q = 0;
    if (q > 255) q = 255;
    return (uint8_t)q;
}

// -----------------------------------------------------------
const char* descriptor_label(const ModelDescriptor* desc, int class_id) {
    if (!desc || !desc->valid) return "?";
    if (class_id < 0 || class_id >= desc->num_classes) return "?";
    return desc->labels[class_id];
}
