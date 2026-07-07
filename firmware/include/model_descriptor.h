#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "config.h"   // DESCRIPTOR_MAX_LABELS, DESCRIPTOR_LABEL_LEN, ...

// ============================================================
//  NeuralEdge ESP32 — model_descriptor.h
//
//  The FPGA backend cannot accept weights at runtime (they are
//  baked into the bitstream). "Loading a model" for the FPGA
//  backend therefore means storing a *descriptor*: the metadata
//  the ESP32 needs to quantize float32 input to the uint8 bytes
//  the FPGA expects, and to map the 1-byte class index back to a
//  human-readable label.
//
//  Descriptor JSON schema (stored at DESCRIPTOR_PATH in LittleFS):
//    {
//      "backend":     "fpga",
//      "name":        "thermal-human",
//      "input_size":  1024,
//      "input_scale": 0.00390625,   // float → uint8: q = round(x/scale + zp)
//      "input_zero_point": 0,
//      "num_classes": 2,
//      "labels":      ["no_human", "human"]
//    }
//
//  See docs/FPGA_INTEGRATION.md for the full contract.
// ============================================================

struct ModelDescriptor {
    char     name[32];                       // human-readable model name
    uint16_t input_size;                      // number of uint8 input bytes
    float    input_scale;                     // quantization scale
    int32_t  input_zero_point;                // quantization zero point
    uint16_t num_classes;                     // number of output classes
    char     labels[DESCRIPTOR_MAX_LABELS][DESCRIPTOR_LABEL_LEN];
    bool     valid;                           // true once parsed successfully
};

// Parse a JSON string into a descriptor. Returns true on success.
// On failure, desc->valid is false and an error is printed.
bool descriptor_parse_json(const char* json, size_t len,
                           ModelDescriptor* desc);

// Load the descriptor from LittleFS (DESCRIPTOR_PATH).
// Returns true and fills desc on success; false if no file / parse error.
bool descriptor_load(ModelDescriptor* desc);

// Save a raw JSON blob to LittleFS (DESCRIPTOR_PATH). Used by the
// /upload endpoint to persist the descriptor verbatim.
bool descriptor_save_raw(const char* json, size_t len);

// Remove the descriptor file from LittleFS.
bool descriptor_delete();

// Returns true if a descriptor file exists in LittleFS.
bool descriptor_exists();

// Build a short human-readable info string for /status, e.g.
//   "thermal-human | 1024-in | 2-class | fpga"
void descriptor_info_string(const ModelDescriptor* desc, char* out, size_t out_len);

// Quantize a float32 value to uint8 using the descriptor's scale/zp.
// Clamps to [0, 255].
uint8_t descriptor_quantize(const ModelDescriptor* desc, float x);

// Look up the label for a class index. Returns "?" if out of range.
const char* descriptor_label(const ModelDescriptor* desc, int class_id);
