# NeuralEdge ESP32 Firmware

Turn an ESP32 into a **Wi-Fi → FPGA bridge** for the [NeuralEdge](https://github.com/adithyarg/NeuralEdge.git)
hardware MLP accelerator (Basys3 / Xilinx Artix-7). The ESP32 receives input
over HTTP, quantizes it, streams it to the FPGA over UART, and returns the
predicted class — all while exposing a REST API and browser dashboard.

A pluggable backend abstraction also lets the ESP32 run TFLite Micro locally
(optional, behind a compile flag) for models that don't need the FPGA.

---

## Architecture overview

```
 User (PC / phone)
         │
         │  Wi-Fi HTTP
         ▼
 ┌──────────────────────────────────────────────────────┐
 │                    ESP32 Firmware                     │
 │                                                       │
 │  HTTP Server (AsyncWebServer)                        │
 │    POST /upload  ──►  Descriptor validator ──► LittleFS│
 │    POST /infer   ──►  Inference Engine (backend)      │
 │    GET  /status  ◄──  JSON state                      │
 │    GET  /        ──►  HTML dashboard                  │
 │                                                       │
 │  Inference Engine ──► active backend ──┐              │
 │     ├─ FPGA backend (default)          │              │
 │     │   quantize float32→uint8          │              │
 │     └─ TFLite backend (optional)        │              │
 │         (compile flag ESP32_ENABLE_TFLITE)             │
 └────────────────────────────────────────┼──────────────┘
                                          │ UART2 @ 115200 baud
                                          ▼
                          ┌───────────────────────────────┐
                          │   Basys3 FPGA Accelerator      │
                          │   (NeuralEdge bitstream)       │
                          │                                │
                          │   RX uint8[input_size] ──► MLP │
                          │   3-layer MLP (Q4.12 weights,  │
                          │   Q8.8 activations)             │
                          │   TX 1-byte class index ─────► │
                          └───────────────────────────────┘
```

**Key idea:** the FPGA's weights are baked into the bitstream at synthesis
time (via `$readmemh`) and cannot be changed at runtime. "Loading a model"
on the ESP32 therefore means uploading a small **descriptor JSON** that
carries input size, quantization parameters, and class labels — not the
weights themselves. The ESP32 uses the descriptor to quantize incoming
float32 input to the uint8 bytes the FPGA expects and to map the FPGA's
1-byte class index back to a human-readable label.

---

## Basys3 ↔ ESP32 wiring

The FPGA accelerator communicates over UART at 115200 baud. The ESP32 uses
**UART2** on GPIO 25/26 (GPIO 16/17 are unavailable on PSRAM boards like the
ESP32-WROVER, where they are wired to the PSRAM chip).

| ESP32 pin | FPGA (Basys3) pin | Function          | Level      |
|-----------|------------------|-------------------|------------|
| GPIO 25 (TX) | JA1 (UART RX)   | ESP32 → FPGA data | 3.3 V CMOS |
| GPIO 26 (RX) | JA2 (UART TX)   | FPGA → ESP32 data | 3.3 V CMOS |
| GND          | GND (J1)        | Common reference  | —          |

> **Level compatibility:** both the ESP32 and Basys3 (Artix-7) use 3.3 V
> CMOS logic, so no level shifter is required. Do **not** connect 5 V
> tolerant pins directly — confirm the Basys3 PMOD/JA bank is set to 3.3 V
> (LVCMOS33) in your constraints file.

UART settings (configured in [`config.h`](firmware/include/config.h:1)):
8 data bits, no parity, 1 stop bit (8N1), 115200 baud.

---

## Quick start

### 1. Prerequisites

**Firmware (PlatformIO)**
```
pip install platformio
```

**Host tools**
```
pip install requests torch torchvision onnx onnx2tf tensorflow
```

---

### 2. Configure Wi-Fi

Edit [`firmware/include/config.h`](firmware/include/config.h:1):
```c
#define WIFI_SSID     "your_network"
#define WIFI_PASSWORD "your_password"
```

If credentials are wrong or blank, the ESP32 starts a fallback AP:
- SSID: `NeuralEdge`
- Password: `neuralEdge123`
- IP: `192.168.4.1`

---

### 3. Flash the firmware

```bash
pio run --target upload
```

Open the Serial Monitor and note the IP address:
```
[WiFi] Connected — IP: 192.168.1.42
[FPGA] UART2 initialized @ 115200 baud (TX=25 RX=26)
[HTTP] Server started
```

---

### 4. Load a model (FPGA backend)

The FPGA backend is the default. To "load a model", upload a **descriptor
JSON** describing the model baked into your FPGA bitstream:

```bash
python host/host.py fpga-descriptor \
  --ip 192.168.1.42 \
  --name "mnist-mlp" \
  --input-size 784 \
  --input-scale 0.003922 \
  --input-zero-point 0 \
  --num-classes 10 \
  --labels 0,1,2,3,4,5,6,7,8,9
```

This builds and POSTs a descriptor JSON like:
```json
{
  "name": "mnist-mlp",
  "input_size": 784,
  "input_scale": 0.003922,
  "input_zero_point": 0,
  "num_classes": 10,
  "labels": ["0","1","2","3","4","5","6","7","8","9"]
}
```

The ESP32 validates the schema, persists it to LittleFS, and activates the
FPGA backend. The descriptor is restored automatically on reboot.

> **Quantization:** `input_scale` and `input_zero_point` define the mapping
> `q = round(x / scale + zero_point)` clamped to `[0, 255]`. Use
> `scale = 1/255 ≈ 0.003922` with `zero_point = 0` to map `[0,1]` floats to
> the full `[0,255]` uint8 range. Use `scale = 1.0` if your input is already
> in `[0,255]`.

---

### 5. Run inference

```bash
# 784 floats for a 28×28 MNIST image (example: all zeros)
python host/host.py infer \
  --ip 192.168.1.42 \
  --input "$(python -c "print(','.join(['0.0']*784))")"
```

The host always sends **float32 little-endian bytes**; the ESP32 quantizes
to uint8 internally per the descriptor. Response (FPGA backend):
```json
{
  "ok": true,
  "class_id": 0,
  "label": "0",
  "latency_us": 71200,
  "backend": "fpga"
}
```

Note the FPGA backend returns **only** `class_id`, `label`, and `latency_us`
— no confidence or raw output vector (the FPGA emits a single class byte).

---

### 6. Check status

```bash
python host/host.py status --ip 192.168.1.42
```
```
[status] Model ready : ✓ yes
[status] Backend     : fpga
[status] FPGA link   : ✓ up
[status] Model info  : mnist-mlp | 784-in | 10-class | fpga
[status] Free heap   : 215000 B
[status] Uptime      : 42 s
```

---

## REST API reference

| Method | Path      | Body                                  | Response |
|--------|-----------|---------------------------------------|----------|
| GET    | `/`       | —                                     | HTML dashboard |
| GET    | `/status` | —                                     | `{ok, model_ready, model_info, active_backend, fpga_link, free_heap, uptime_s}` |
| POST   | `/upload` | multipart `model` field (.tflite) **or** `application/json` descriptor | `{ok, message, backend, model_info, size_bytes}` |
| POST   | `/infer`  | raw float32 LE bytes                  | `{ok, class_id, label, latency_us, backend, confidence?, raw_outputs?}` |
| DELETE | `/model`  | —                                     | `{ok, message}` |

`POST /upload` routes by `Content-Type`:
- `application/json` → FPGA descriptor (validates + persists + activates FPGA backend)
- `multipart/form-data` → `.tflite` file (activates TFLite backend, requires `ESP32_ENABLE_TFLITE`)

`POST /infer` fields `confidence` and `raw_outputs` are only present when the
TFLite backend is active (it returns a full output vector). The FPGA backend
returns a bare class index, so those fields are omitted.

---

## Limitations (FPGA backend)

- **Fixed bitstream topology:** the FPGA's network architecture (layer sizes,
  activation functions, weight values) is fixed at synthesis time via
  `$readmemh`. You cannot change the model without re-synthesizing the
  bitstream. The ESP32 descriptor only describes *how to talk to* the baked
  model — it does not load weights.
- **1-byte output:** the FPGA returns a single class index byte (0–255). No
  confidence scores, logits, or intermediate activations are available.
- **UART latency dominates:** at 115200 baud (~11520 bytes/s with 8N1 framing),
  streaming `input_size` bytes takes roughly `input_size / 11520` seconds:
  - 784 bytes (MNIST 28×28): **~68 ms**
  - 1024 bytes (max): **~89 ms**
  
  This is the dominant end-to-end latency; the FPGA's MLP compute itself is
  sub-millisecond at 100 MHz. The 1-byte response adds only ~0.09 ms.
- **Input size cap:** `FPGA_INPUT_MAX_BYTES` (default 1024) bounds the
  descriptor's `input_size`. Increase it in [`config.h`](firmware/include/config.h:1)
  if your model needs more, but note the linear UART time cost.
- **No streaming/batching:** each `/infer` call is one complete forward pass.
  There is no pipelining of multiple inputs.

---

## Optional: TFLite Micro backend

The ESP32 can also run TFLite Micro locally (no FPGA needed). This backend is
**off by default** to keep the FPGA-only build lean. Enable it by uncommenting
the compile flag in [`platformio.ini`](platformio.ini:1):

```ini
build_flags =
    ...
    -DESP32_ENABLE_TFLITE
```

Then the standard train → export → upload → infer workflow works as before:

```bash
# Train & export a .tflite
python host/host.py train  --model mlp
python host/host.py export --model mlp --quantize

# Upload the .tflite (activates the TFLite backend)
python host/host.py upload --ip 192.168.1.42 --model-path model_mlp_int8.tflite

# Inference now returns confidence + raw_outputs
python host/host.py infer --ip 192.168.1.42 --input "0.1,0.5,..."
```

`--quantize` applies **dynamic-range quantization** (INT8 weights, float32
activations) via onnx2tf's native `-odrqt` flag, keeping float32 I/O so the
raw-byte input path works unchanged.

### Bringing your own TFLite model

Any `.tflite` flatbuffer that:
- Uses ops from this set: `FullyConnected`, `Conv2D`, `DepthwiseConv2D`,
  `MaxPool2D`, `AveragePool2D`, `Reshape`, `Softmax`, `Relu`, `Relu6`, `Add`,
  `Mul`, `Pad`, `Quantize`, `Dequantize`, `Logistic`
- Fits in `TENSOR_ARENA_SIZE` (default 96 KB)
- Is smaller than `MODEL_MAX_BYTES` (default 512 KB)

### Tuning for your TFLite model

| Parameter | Location | Default | When to change |
|-----------|----------|---------|----------------|
| `TENSOR_ARENA_SIZE` | [`config.h`](firmware/include/config.h:1) | 96 KB | Increase if `AllocateTensors` fails |
| `MODEL_MAX_BYTES`   | [`config.h`](firmware/include/config.h:1) | 512 KB | Increase for larger models |
| Op resolver ops | [`inference_engine.cpp`](firmware/src/inference_engine.cpp:1) | 16 ops | Add ops for custom layers |

---

## Roadmap

### Path 1 — Wi-Fi → UART bridge (current)
The ESP32 stores a descriptor and bridges float32 HTTP input to the FPGA's
uint8 UART interface. Weights stay baked in the bitstream. **This is what
ships today.**

### Path 2 — Runtime weight loading (planned)
A future FPGA bitstream variant could accept weights over UART at boot time
instead of baking them via `$readmemh`. The ESP32 would then upload a
weight blob (in addition to the descriptor) before inference. The backend
abstraction in [`inference_engine.h`](firmware/include/inference_engine.h:1)
already separates `load` from `run`, so adding a `fpga_backend::load_weights()`
step requires no HTTP-layer changes — only a new upload endpoint and a
descriptor field marking the bitstream as runtime-loadable.

### Path 3 — Dual backend (future)
Run TFLite Micro and the FPGA side-by-side, routing per-request based on the
descriptor's `backend` field. The `InferenceBackendId` enum and facade in
[`inference_engine.cpp`](firmware/src/inference_engine.cpp:1) already support
multiple backends; the HTTP layer is backend-agnostic.

See [`docs/FPGA_INTEGRATION.md`](docs/FPGA_INTEGRATION.md:1) for the full
backend contract and extension points.

---

## Project structure

```
NeuralEdge-ESP32/
├── firmware/
│   ├── include/
│   │   ├── config.h              # Wi-Fi, UART, descriptor, arena config
│   │   ├── fpga_accel.h          # FPGA UART2 driver API
│   │   ├── model_descriptor.h    # Descriptor schema + parse/persist API
│   │   ├── http_server.h
│   │   └── inference_engine.h    # Backend abstraction + InferenceResult
│   └── src/
│       ├── main.cpp              # Boot: WiFi + FS + HTTP + restore
│       ├── fpga_accel.cpp        # UART2 driver (ESP-IDF uart)
│       ├── model_descriptor.cpp  # JSON parse + LittleFS + quantize
│       ├── http_server.cpp       # REST endpoints + HTML dashboard
│       └── inference_engine.cpp  # FPGA + TFLite backend facade
├── host/
│   └── host.py                   # Train · Export · Upload · FPGA-descriptor · Infer · Status
├── docs/
│   └── FPGA_INTEGRATION.md       # Backend contract, schema, extension points
├── platformio.ini
└── README.md
```

---

## Hardware notes

- **ESP32 with PSRAM** (e.g. ESP32-WROVER): PSRAM is used to load large TFLite
  models, freeing DRAM for inference. Remove `-DBOARD_HAS_PSRAM` from
  [`platformio.ini`](platformio.ini:1) if your board lacks PSRAM. The FPGA
  backend does not require PSRAM.
- **UART2 pins:** GPIO 25/26 are chosen because GPIO 16/17 are wired to PSRAM
  on WROVER boards. Any other free GPIO pair works — update
  `FPGA_UART_TX_PIN` / `FPGA_UART_RX_PIN` in [`config.h`](firmware/include/config.h:1).
- **Flash size:** the `huge_app` partition scheme allocates ~3 MB to the app
  and ~1 MB to LittleFS. The descriptor is tiny (<2 KB); TFLite models up to
  ~512 KB fit comfortably.
- **Power:** ~80–120 mA during Wi-Fi + inference. A 5 V 500 mA supply is
  sufficient for the ESP32; the Basys3 is powered separately over USB.

---

## License

MIT — see original [NeuralEdge](https://github.com/adithyarg/NeuralEdge.git) repository.
