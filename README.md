# NeuralEdge ESP32 Firmware

Run any user-supplied TFLite model (MLP or CNN) on an ESP32, uploaded over Wi-Fi.

---

## Architecture overview

```
User (PC / phone)
        │
        │  Wi-Fi HTTP
        ▼
┌──────────────────────────────────────────────────┐
│                  ESP32 Firmware                  │
│                                                  │
│  HTTP Server (AsyncWebServer)                    │
│    POST /upload  ──►  Model validator            │
│                           │                      │
│                           ▼                      │
│                       LittleFS (/model.tflite)   │
│                           │                      │
│                           ▼                      │
│    POST /infer   ──►  TFLite Micro runtime       │
│                           │                      │
│                           ▼                      │
│    GET  /status  ◄──  JSON result                │
│    GET  /        ──►  HTML dashboard             │
└──────────────────────────────────────────────────┘
```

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

Edit `firmware/include/config.h`:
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
[HTTP] Server started
```

---

### 4. Train & export a model (demo with MNIST)

```bash
# Train
python host/host.py train --model mlp

# Export to float32 .tflite
python host/host.py export --model mlp

# Or INT8 quantized (smaller, ~4× faster on ESP32)
python host/host.py export --model mlp --quantize
```

For CNN:
```bash
python host/host.py train --model cnn
python host/host.py export --model cnn --quantize
```

---

### 5. Upload your model to the ESP32

```bash
python host/host.py upload --ip 192.168.1.42 --model-path model_mlp.tflite
```

Or drag-and-drop via the browser dashboard at `http://192.168.1.42/`.

---

### 6. Run inference

```bash
# 784 floats for a 28×28 MNIST image (example: all zeros)
python host/host.py infer \
  --ip 192.168.1.42 \
  --input "$(python -c "print(','.join(['0.0']*784))")" \
  --label-map mnist_labels.txt
```

Response:
```json
{
  "ok": true,
  "class_id": 0,
  "confidence": 0.9821,
  "latency_us": 4210,
  "raw_outputs": [0.982, 0.001, 0.003, ...]
}
```

---

## REST API reference

| Method | Path      | Body                            | Response                              |
|--------|-----------|---------------------------------|---------------------------------------|
| GET    | `/`       | —                               | HTML dashboard                        |
| GET    | `/status` | —                               | `{ok, model_ready, model_info, ...}`  |
| POST   | `/upload` | multipart `model` field (.tflite) | `{ok, message, model_info, size_bytes}` |
| POST   | `/infer`  | raw bytes (float32 or int8)     | `{ok, class_id, confidence, latency_us, raw_outputs}` |
| DELETE | `/model`  | —                               | `{ok, message}`                       |

---

## Bringing your own model

Any `.tflite` flatbuffer that:
- Uses ops from this set: `FullyConnected`, `Conv2D`, `DepthwiseConv2D`, `MaxPool2D`, `AveragePool2D`, `Reshape`, `Softmax`, `Relu`, `Relu6`, `Add`, `Mul`, `Pad`, `Quantize`, `Dequantize`, `Logistic`
- Has a total parameter count that fits in `TENSOR_ARENA_SIZE` (default 96 KB)
- Is smaller than `MODEL_MAX_BYTES` (default 512 KB)

### Converting from TensorFlow / Keras

```python
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_keras_model(model)
# Optional INT8 quantization:
# converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
open("my_model.tflite", "wb").write(tflite_model)
```

### Converting from PyTorch

Use `host/host.py export` (ONNX → onnx2tf → tflite pipeline built-in).

### Sending input data

Input must be raw bytes matching the model's input tensor:
- **float32**: `struct.pack(f"{n}f", *values)` — 4 bytes per value
- **int8**: `bytes([int(v) for v in values])` — 1 byte per value

---

## Tuning for your model

| Parameter | Location | Default | When to change |
|-----------|----------|---------|----------------|
| `TENSOR_ARENA_SIZE` | `config.h` | 96 KB | Increase if `AllocateTensors` fails |
| `MODEL_MAX_BYTES`   | `config.h` | 512 KB | Increase for larger models |
| Op resolver ops | `inference_engine.cpp` | 16 ops | Add ops for custom layers |

---

## Project structure

```
NeuralEdge-ESP32/
├── firmware/
│   ├── include/
│   │   ├── config.h              # Wi-Fi, arena size, paths
│   │   ├── http_server.h
│   │   └── inference_engine.h
│   └── src/
│       ├── main.cpp              # Boot: WiFi + FS + HTTP + model restore
│       ├── http_server.cpp       # 5 REST endpoints + HTML dashboard
│       └── inference_engine.cpp  # TFLite Micro wrapper
├── host/
│   └── host.py                   # Train · Export · Upload · Infer · Status
├── platformio.ini
└── README.md
```

---

## Hardware notes

- **ESP32 with PSRAM** (e.g. ESP32-WROVER): PSRAM is used to load large models, freeing DRAM for inference. Remove `-DBOARD_HAS_PSRAM` from `platformio.ini` if your board lacks PSRAM.
- **Flash size**: The `huge_app` partition scheme allocates ~3 MB to the app and ~1 MB to LittleFS. Sufficient for models up to ~512 KB.
- **Power**: ~80–120 mA during Wi-Fi + inference. A 5 V 500 mA supply is sufficient.

---

## License

MIT — see original NeuralEdge repository.
