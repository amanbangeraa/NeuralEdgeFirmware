# FPGA Integration Guide

This document captures the contract between the ESP32 firmware and the
[NeuralEdge](https://github.com/adithyarg/NeuralEdge.git) Basys3 FPGA MLP
accelerator. It is the reference for anyone extending the backend, adding a
new bitstream variant, or debugging the UART link.

---

## Table of contents

1. [Hardware link](#1-hardware-link)
2. [UART protocol](#2-uart-protocol)
3. [Model descriptor schema](#3-model-descriptor-schema)
4. [Backend abstraction contract](#4-backend-abstraction-contract)
5. [Inference data flow](#5-inference-data-flow)
6. [Configuration constants](#6-configuration-constants)
7. [Handshake & link liveness](#7-handshake--link-liveness)
8. [Limitations](#8-limitations)
9. [Extension points — Path 2 (runtime weights)](#9-extension-points--path-2-runtime-weights)
10. [Extension points — Path 3 (dual backend)](#10-extension-points--path-3-dual-backend)
11. [Debugging](#11-debugging)

---

## 1. Hardware link

The Basys3 (Xilinx Artix-7) FPGA accelerator communicates with the ESP32 over
a 3.3 V CMOS UART link. No level shifter is required — both sides are 3.3 V.

| ESP32 pin | Basys3 pin | Direction | Function |
|-----------|------------|-----------|----------|
| GPIO 25 (UART2 TX) | JA1 (UART RX) | ESP32 → FPGA | Input byte stream |
| GPIO 26 (UART2 RX) | JA2 (UART TX) | FPGA → ESP32 | Class index byte |
| GND | GND (J1) | — | Common reference |

> **Pin choice rationale:** UART2 is used (not UART0, which is the USB serial
> console, and not UART1, which is used by the flash controller on some ESP32
> variants). GPIO 25/26 are chosen because GPIO 16/17 — the "natural" UART2
> pins — are wired to the PSRAM chip on ESP32-WROVER boards and cannot be
> used. GPIO 25/26 are safe on all ESP32 variants. Change
> `FPGA_UART_TX_PIN` / `FPGA_UART_RX_PIN` in
> [`firmware/include/config.h`](../firmware/include/config.h:1) if you need
> different pins.

UART parameters: **8N1, 115200 baud** (8 data bits, no parity, 1 stop bit).

---

## 2. UART protocol

The protocol is deliberately minimal — no framing, no length prefix, no
checksum. The FPGA counts input bytes up to its fixed `input_size` (baked
into the bitstream), runs the MLP, and emits a single response byte.

```
  ESP32                                 Basys3 FPGA
  ─────                                 ───────────
    │                                        │
    │  uint8[0], uint8[1], ..., uint8[N-1]   │
    │ ─────────────────────────────────────► │   (N = input_size)
    │                                        │
    │                              ┌─────────┤
    │                              │ MLP     │  (<1 ms @ 100 MHz)
    │                              │ forward │
    │                              └─────────┤
    │                                        │
    │            uint8 class_id              │
    │ ◄───────────────────────────────────── │
    │                                        │
```

### Timing

At 115200 baud with 8N1 framing, each byte takes 10 bit-times = ~86.8 µs.
The effective throughput is ~11520 bytes/s.

| Input size | Transfer time | Example model |
|-----------|---------------|---------------|
| 784 B | ~68 ms | MNIST 28×28 |
| 1024 B | ~89 ms | Thermal 32×32 (max) |

The FPGA's MLP compute is sub-millisecond at 100 MHz, so **UART transfer time
dominates end-to-end latency**. The 1-byte response adds only ~0.09 ms.

### Byte order

Input bytes are sent in natural order: `uint8[0]` first, `uint8[N-1]` last.
There is no endianness concern because each value is a single byte. The
response is a single byte (class index 0–255).

---

## 3. Model descriptor schema

Because the FPGA's weights are baked into the bitstream at synthesis time
(via `$readmemh`), the ESP32 cannot "load weights" at runtime. Instead,
"loading a model" means storing a **descriptor JSON** that tells the ESP32:

- How many input bytes the FPGA expects (`input_size`)
- How to quantize float32 input to those uint8 bytes (`input_scale`,
  `input_zero_point`)
- How many classes the FPGA can return (`num_classes`)
- What to call each class (`labels`)

### Schema

```json
{
  "name":             "mnist-mlp",
  "input_size":       784,
  "input_scale":      0.003922,
  "input_zero_point": 0,
  "num_classes":      10,
  "labels":           ["0","1","2","3","4","5","6","7","8","9"]
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | no (default `"fpga-model"`) | Human-readable model name (max 31 chars) |
| `input_size` | int | **yes** | Number of uint8 input bytes (1–`FPGA_INPUT_MAX_BYTES`) |
| `input_scale` | float | no (default `1.0`) | Quantization scale; `q = round(x / scale + zero_point)` |
| `input_zero_point` | int | no (default `0`) | Quantization zero-point offset |
| `num_classes` | int | **yes** | Number of output classes (1–`DESCRIPTOR_MAX_LABELS`) |
| `labels` | array of strings | no (default `"0".."N-1"`) | Class labels (max `DESCRIPTOR_LABEL_LEN` chars each) |

### Quantization

The ESP32 quantizes each float32 input value to uint8 using:

```
q = round(x / input_scale + input_zero_point), clamped to [0, 255]
```

This mirrors the standard TFLite asymmetric quantization formula. Common
configurations:

| Input range | `input_scale` | `input_zero_point` | Resulting uint8 range |
|-------------|---------------|--------------------|-----------------------|
| `[0.0, 1.0]` (normalized) | `1/255 ≈ 0.003922` | `0` | `[0, 255]` |
| `[-1.0, 1.0]` | `1/127 ≈ 0.007874` | `128` | `[1, 255]` |
| `[0, 255]` (raw pixels) | `1.0` | `0` | `[0, 255]` (identity) |

The host tool's `quantize_input()` helper
([`host/host.py`](../host/host.py:1)) mirrors this exactly for verification.

### Persistence

The descriptor is stored verbatim at `DESCRIPTOR_PATH` (`/model.json`) in
LittleFS. It is validated (parsed) before saving — a malformed descriptor is
rejected and never persisted. On boot, [`main.cpp`](../firmware/src/main.cpp:1)
restores the descriptor automatically if it exists.

### Validation rules

Implemented in [`descriptor_parse_json()`](../firmware/src/model_descriptor.cpp:1):

- `input_size` must be > 0 and ≤ `FPGA_INPUT_MAX_BYTES` (1024)
- `num_classes` must be > 0 and ≤ `DESCRIPTOR_MAX_LABELS` (16)
- If fewer `labels` are supplied than `num_classes`, missing labels are
  filled with `"?"`
- Total JSON size must be ≤ `DESCRIPTOR_MAX_BYTES` (2048)

---

## 4. Backend abstraction contract

The inference engine is a **facade** that delegates to one of two backends.
The HTTP layer ([`http_server.cpp`](../firmware/src/http_server.cpp:1)) talks
only to the facade — it never imports a backend directly. This means new
backends can be added without touching the HTTP layer.

### Facade API

Defined in [`firmware/include/inference_engine.h`](../firmware/include/inference_engine.h:1):

```c
enum InferenceBackendId {
    BACKEND_NONE   = 0,
    BACKEND_FPGA   = 1,
    BACKEND_TFLITE = 2,
};

struct InferenceResult {
    bool     ok;            // false on error
    int      class_id;      // argmax / FPGA class byte
    float    confidence;    // output[class_id] (FPGA: undefined)
    float*   raw_outputs;   // output tensor (FPGA: null)
    size_t   num_outputs;   // length of raw_outputs (FPGA: 0)
    uint32_t latency_us;    // wall-clock inference time
    char     error_msg[64]; // non-empty on failure
    char     label[24];     // human-readable label (FPGA backend)
};

void              inference_engine_init();
bool              inference_engine_load(const char* path);          // TFLite
bool              inference_engine_load_descriptor();               // FPGA
bool              inference_engine_save_descriptor(const char* json, size_t len);
InferenceResult   inference_engine_run(const uint8_t* input_data, size_t input_len);
bool              inference_engine_ready();
InferenceBackendId inference_engine_active_backend();
const char*       inference_engine_backend_name();
const char*       inference_engine_model_info();
bool              inference_engine_fpga_link_ready();
void              inference_engine_reset();
```

### Backend selection

The active backend is determined at runtime by what was loaded:

| Call | Activates | When |
|------|-----------|------|
| `inference_engine_save_descriptor()` / `inference_engine_load_descriptor()` | `BACKEND_FPGA` | Descriptor JSON uploaded or restored at boot |
| `inference_engine_load(path)` | `BACKEND_TFLITE` | `.tflite` file uploaded (requires `ESP32_ENABLE_TFLITE`) |
| (nothing loaded) | `BACKEND_NONE` | No model — `/infer` returns 503 |

### Backend responsibilities

Each backend implements (in [`inference_engine.cpp`](../firmware/src/inference_engine.cpp:1)):

| Function | FPGA backend | TFLite backend |
|----------|-------------|----------------|
| `init()` | `fpga_accel_init()` | Allocate tensor arena |
| `load()` | `descriptor_load()` from LittleFS | `tflite::MicroInterpreter` setup |
| `run()` | Quantize → `fpga_accel_send_input()` → `fpga_accel_read_class()` → map label | Copy input → `Invoke()` → read output tensor |
| `ready()` | Descriptor valid + UART initialised | Interpreter allocated |
| `info()` | `"name \| N-in \| M-class \| fpga"` | Model shape/dtype/param count |
| `reset()` | Clear descriptor | Free interpreter + arena |

### `InferenceResult` field population

| Field | FPGA backend | TFLite backend |
|-------|-------------|----------------|
| `ok` | ✓ | ✓ |
| `class_id` | ✓ (FPGA response byte) | ✓ (argmax of output) |
| `confidence` | **unset** (no output vector) | ✓ (softmax output) |
| `raw_outputs` | **null** | ✓ (pointer to output tensor) |
| `num_outputs` | **0** | ✓ (output tensor size) |
| `latency_us` | ✓ (includes UART transfer + compute) | ✓ (interpreter invoke) |
| `label` | ✓ (from descriptor) | unset |
| `error_msg` | ✓ on failure | ✓ on failure |

The HTTP layer checks `num_outputs > 0` before including `confidence` /
`raw_outputs` in the JSON response, so the FPGA backend's empty fields are
simply omitted rather than serialized as null.

---

## 5. Inference data flow

```
POST /infer (float32 LE bytes)
       │
       ▼
http_server.cpp::handle_infer_body()
       │
       ▼
inference_engine_run(data, len)
       │
       ▼  (active backend = FPGA)
fpga_backend::run(data, len)
       │
       ├─ interpret data as float32[input_size]
       │
       ├─ for each value:
       │    q = round(x / input_scale + input_zero_point)
       │    clamp q to [0, 255]
       │    → uint8 buffer
       │
       ├─ fpga_accel_flush_rx()          // clear stray bytes
       ├─ fpga_accel_send_input(buf, N)  // stream N bytes over UART2
       ├─ fpga_accel_read_class(&cls, 500ms)  // wait for response byte
       │
       ├─ descriptor_label(&desc, cls)   // map class → label string
       │
       └─ return InferenceResult {
              ok = true,
              class_id = cls,
              label = "...",
              latency_us = elapsed,
              num_outputs = 0,   // no confidence/raw_outputs
            }
```

### Input byte-packing

The host always sends **float32 little-endian** bytes:
```python
buf = struct.pack(f"{N}f", *values)  # N float32 values = 4N bytes
```

The ESP32 interprets the body as `input_size` float32 values (so the body
must be exactly `input_size * 4` bytes). It quantizes each to uint8 internally
— the host never needs to pre-quantize. Use the host's `quantize_input()`
helper only if you want to preview/verify the exact uint8 bytes.

---

## 6. Configuration constants

All FPGA-related constants live in [`firmware/include/config.h`](../firmware/include/config.h:1):

| Constant | Default | Purpose |
|----------|---------|---------|
| `FPGA_UART_NUM` | `UART_NUM_2` | ESP-IDF UART peripheral |
| `FPGA_UART_TX_PIN` | `25` | ESP32 TX → FPGA RX |
| `FPGA_UART_RX_PIN` | `26` | ESP32 RX ← FPGA TX |
| `FPGA_UART_BAUD` | `115200` | Baud rate (must match FPGA) |
| `FPGA_UART_BUF_SIZE` | `1024` | ESP-IDF UART RX buffer size |
| `FPGA_INPUT_MAX_BYTES` | `1024` | Max `input_size` accepted by descriptor |
| `FPGA_RESPONSE_TIMEOUT_MS` | `500` | Max wait for class byte |
| `FPGA_HANDSHAKE_BYTE` | `0xA5` | Optional ping byte (see §7) |
| `DESCRIPTOR_PATH` | `"/model.json"` | LittleFS path for descriptor |
| `DESCRIPTOR_MAX_LABELS` | `16` | Max classes in a descriptor |
| `DESCRIPTOR_LABEL_LEN` | `24` | Max chars per label |
| `DESCRIPTOR_MAX_BYTES` | `2048` | Max descriptor JSON size |

---

## 7. Handshake & link liveness

[`fpga_accel_ping()`](../firmware/src/fpga_accel.cpp:1) sends
`FPGA_HANDSHAKE_BYTE` (0xA5) and waits for it to be echoed back. This is a
**liveness check**, not a synchronization step — the FPGA must be modified to
echo the byte for it to work.

**The stock Basys3 NeuralEdge firmware does NOT implement an echo**, so
`fpga_accel_ping()` returns `false` by default. The `fpga_link` field in
`/status` therefore reports the UART driver initialization state (true if
`uart_driver_install` succeeded), not an actual end-to-end link test.

### Enabling a real handshake

If you extend the FPGA firmware to echo `FPGA_HANDSHAKE_BYTE` on boot:

1. The FPGA's UART RX module checks for `0xA5` as the first byte after reset
   and echoes it back on TX.
2. Call `fpga_accel_ping()` after `fpga_accel_init()` in
   [`main.cpp`](../firmware/src/main.cpp:1).
3. `fpga_link` in `/status` will then reflect a true end-to-end link test.

Until then, `fpga_link = true` means "UART2 driver is installed and ready",
which is sufficient for the streaming protocol (the FPGA simply processes
whatever bytes arrive).

---

## 8. Limitations

1. **Fixed bitstream topology.** The FPGA's layer sizes, activation
   functions, and weight values are fixed at synthesis time via `$readmemh`.
   Changing the model requires re-synthesizing the bitstream. The ESP32
   descriptor only describes *how to talk to* the baked model.

2. **1-byte output.** The FPGA returns a single class index (0–255). No
   confidence scores, logits, or intermediate activations are available. The
   `InferenceResult.confidence` and `raw_outputs` fields are left empty.

3. **UART latency dominates.** At 115200 baud, input transfer takes
   `input_size / 11520` seconds (784 B → 68 ms, 1024 B → 89 ms). The FPGA
   compute itself is <1 ms. To reduce latency, increase `FPGA_UART_BAUD`
   (requires matching FPGA-side UART module changes).

4. **No streaming/batching.** Each `/infer` call is one complete forward
   pass. There is no pipelining of multiple inputs.

5. **Input size cap.** `FPGA_INPUT_MAX_BYTES` (1024) bounds the descriptor's
   `input_size`. Larger inputs require increasing this constant *and* the
   FPGA's input buffer.

6. **Single active backend.** Only one backend can be active at a time.
   Loading a descriptor deactivates TFLite (and vice versa). See Path 3
   below for dual-backend support.

---

## 9. Extension points — Path 2 (runtime weights)

**Goal:** allow the ESP32 to upload weights to the FPGA at boot, instead of
baking them into the bitstream.

This requires a new FPGA bitstream variant that:
- Accepts a weight blob over UART before accepting input
- Loads weights into BRAM/DRAM at runtime (instead of `$readmemh` at synthesis)
- Then operates in the normal input → class mode

### Firmware changes needed

The backend abstraction already separates `load` from `run`, so the HTTP
layer needs no changes. The work is in the FPGA backend:

1. **Extend the descriptor schema** with a `weights_size` field and a
   `runtime_weights: true` flag:
   ```json
   {
     "name": "mnist-mlp-rt",
     "input_size": 784,
     "num_classes": 10,
     "runtime_weights": true,
     "weights_size": 123456,
     "weights_format": "q4.12",
     "labels": [...]
   }
   ```

2. **Add a weight-upload endpoint** (e.g. `POST /upload-weights`) or extend
   `/upload` to accept a binary weight blob after the descriptor. The HTTP
   layer's body handler already supports raw binary bodies (see
   `handle_infer_body`).

3. **Add `fpga_accel_send_weights()`** to
   [`fpga_accel.h`](../firmware/include/fpga_accel.h:1):
   ```c
   bool fpga_accel_send_weights(const uint8_t* weights, size_t len);
   ```

4. **Extend `fpga_backend::load_descriptor()`** to check
   `runtime_weights` and, if true, require a weight upload before marking
   the backend ready.

5. **No changes to `fpga_backend::run()`** — once weights are loaded, the
   input → class protocol is identical.

### Why the abstraction makes this easy

The facade's `inference_engine_load_descriptor()` already returns `bool` and
sets the active backend. Adding a weight-loading step inside the FPGA backend
is invisible to the HTTP layer — `POST /infer` still calls
`inference_engine_run()`, which still routes to `fpga_backend::run()`.

---

## 10. Extension points — Path 3 (dual backend)

**Goal:** run TFLite Micro and the FPGA side-by-side, routing per-request
based on the descriptor's `backend` field.

### Current state

The `InferenceBackendId` enum already supports `BACKEND_FPGA` and
`BACKEND_TFLITE`, but only one is active at a time (the facade stores a
single `s_active` variable).

### Changes needed

1. **Replace the single `s_active` with a registry.** Instead of one active
   backend, keep both initialised and route per-request:
   ```c
   // In inference_engine.cpp:
   static InferenceBackendId s_preferred = BACKEND_FPGA;  // default
   ```

2. **Add a `backend` field to the descriptor** (already informational in the
   parser — just make it authoritative):
   ```json
   { "backend": "fpga", ... }
   ```

3. **Route in `inference_engine_run()`** based on the request or descriptor:
   ```c
   InferenceResult inference_engine_run(...) {
       if (s_preferred == BACKEND_FPGA && fpga_backend::ready())
           return fpga_backend::run(...);
       #ifdef ESP32_ENABLE_TFLITE
       if (tflite_backend::ready())
           return tflite_backend::run(...);
       #endif
       return { .ok = false, ... };
   }
   ```

4. **Both backends compiled in.** Define `ESP32_ENABLE_TFLITE` *and* keep the
   FPGA backend (always compiled). The TFLite arena (~96 KB) and FPGA driver
   coexist fine in the ESP32's memory map.

5. **Per-request routing** (optional): add a `?backend=fpga` query param to
   `POST /infer` to override the default. The HTTP layer already has access
   to `req->url()` for query parsing.

### Use case

Run a small TFLite model for quick prototyping, then switch to the FPGA for
production inference — without reflashing. Or use TFLite as a fallback when
the FPGA link is down (`fpga_link == false`).

---

## 11. Debugging

### Serial monitor

The firmware prints diagnostic messages to Serial (USB) at `SERIAL_BAUD`
(115200). Key log prefixes:

| Prefix | Source | Example |
|--------|--------|---------|
| `[FPGA]` | `fpga_accel.cpp` | `UART2 initialized @ 115200 baud (TX=25 RX=26)` |
| `[DESC]` | `model_descriptor.cpp` | `parsed 'mnist-mlp' \| 784-in \| 10-class` |
| `[INFER]` | `inference_engine.cpp` | `fpga run: cls=3 lat=71200us` |
| `[HTTP]` | `http_server.cpp` | `Upload start: model.json` |

### Common issues

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `/status` shows `fpga_link: down` | UART driver install failed | Check pin config; ensure GPIO 25/26 aren't used elsewhere |
| `/infer` returns 503 | No descriptor loaded | Run `host.py fpga-descriptor` |
| `/infer` returns `ok: false` with timeout error | FPGA not responding | Check wiring (TX↔RX crossover), baud rate, bitstream loaded |
| `/infer` returns wrong class | Quantization mismatch | Verify `input_scale`/`input_zero_point` match the FPGA's expected input range |
| Descriptor upload returns 422 | Invalid JSON schema | Check `input_size` > 0, `num_classes` > 0, JSON < 2048 bytes |

### Loopback test

To verify UART2 wiring without the FPGA, connect GPIO 25 (TX) to GPIO 26 (RX)
with a jumper wire. Then call `fpga_accel_send_input()` with known bytes and
`fpga_accel_read_class()` — you should read back the same bytes you sent
(loopback). This isolates ESP-side UART issues from FPGA-side issues.

### Verifying quantization

Use the host tool to preview the exact uint8 bytes the ESP32 will send:
```python
from host import quantize_input
bytes_out = quantize_input([0.0, 0.5, 1.0], scale=0.003922, zero_point=0)
print(list(bytes_out))  # [0, 128, 255]
```

Compare these against what the FPGA's testbench expects for the same input.
