#!/usr/bin/env python3
"""
NeuralEdge ESP32 — host.py
Complete host-side toolkit:
  • train a simple MLP or CNN on MNIST (demo)
  • quantize & export to .tflite
  • upload .tflite to ESP32 over Wi-Fi (TFLite backend)
  • build & upload an FPGA model descriptor JSON (FPGA backend)
  • run inference via HTTP
  • check device status

Two inference backends are supported (selected on the ESP32):
  • fpga   — ESP32 streams quantized uint8 input to the Basys3 FPGA
             accelerator over UART2 and reads back a 1-byte class index.
             "Loading a model" means uploading a descriptor JSON that
             carries input size, quantization params, and class labels.
             The model weights themselves are baked into the FPGA bitstream.
  • tflite — ESP32 runs TFLite Micro locally (requires -DESP32_ENABLE_TFLITE).

Usage:
  python host.py train     [--model mlp|cnn]
  python host.py export    [--model mlp|cnn] [--quantize]
  python host.py upload    --ip <ESP32_IP> [--model-path path/to/model.tflite]
  python host.py fpga-descriptor --ip <ESP32_IP> --input-size 784 --num-classes 10 [--labels 0,1,...,9]
  python host.py infer     --ip <ESP32_IP> --input "0.1,0.5,..." [--label-map labels.txt]
  python host.py status    --ip <ESP32_IP>

Inference byte-packing:
  POST /infer always accepts a raw float32 little-endian byte buffer
  (struct.pack(f"{N}f", *values)). The ESP32 quantizes to uint8 internally
  when the FPGA backend is active — the host never needs to pre-quantize.
  Use quantize_input() below to preview the uint8 bytes for verification.
"""

import argparse
import struct
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------
# Lazy imports so the script starts fast even without all deps
# ---------------------------------------------------------------
def _require(pkg, pip_name=None):
    import importlib
    try:
        return importlib.import_module(pkg)
    except ImportError:
        print(f"[error] Missing '{pip_name or pkg}'. Run: pip install {pip_name or pkg}")
        sys.exit(1)


# ---------------------------------------------------------------
# QUANTIZE HELPER  (matches firmware's descriptor_quantize())
#
# q = round(x / scale + zero_point), clamped to [0, 255]
#
# The ESP32 performs this quantization internally when the FPGA backend
# is active. This helper is provided so you can preview / verify the
# exact uint8 bytes that will be streamed to the FPGA over UART2.
# ---------------------------------------------------------------
def quantize_input(values, scale=1.0, zero_point=0):
    """Quantize an iterable of float32 values to a bytearray of uint8.

    Mirrors firmware/include/model_descriptor.cpp descriptor_quantize():
        q = round(x / scale + zero_point), clamped to [0, 255]
    """
    out = bytearray()
    for x in values:
        if scale == 0.0:
            q = round(x)
        else:
            q = round(x / scale + zero_point)
        out.append(max(0, min(255, int(q))))
    return out


# ---------------------------------------------------------------
# TRAIN
# ---------------------------------------------------------------
def cmd_train(args):
    torch = _require("torch")
    tv    = _require("torchvision")
    nn    = torch.nn
    F     = torch.nn.functional
    optim = _require("torch.optim")
    transforms = tv.transforms

    print(f"[train] Training {args.model} on MNIST …")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = tv.datasets.MNIST("./data", train=True,  download=True, transform=transform)
    test_ds  = tv.datasets.MNIST("./data", train=False, download=True, transform=transform)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=64,  shuffle=True)
    test_dl  = torch.utils.data.DataLoader(test_ds,  batch_size=256, shuffle=False)

    if args.model == "mlp":
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 64),  nn.ReLU(),
            nn.Linear(64, 10)
        )
    else:  # cnn
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*7*7, 64), nn.ReLU(),
            nn.Linear(64, 10)
        )

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(5):
        model.train()
        for x, y in train_dl:
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        # Quick accuracy
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_dl:
                correct += (model(x).argmax(1) == y).sum().item()
                total   += len(y)
        print(f"  Epoch {epoch+1}: acc={100*correct/total:.1f}%")

    save_path = f"model_{args.model}.pt"
    torch.save(model.state_dict(), save_path)
    print(f"[train] Saved weights → {save_path}")


# ---------------------------------------------------------------
# EXPORT  (PyTorch → ONNX → TFLite)
#
# Strategy:
#   1. PyTorch → ONNX  (opset 18, static batch=1, no dynamo issues)
#   2. onnx2tf → writes .tflite files directly into its output dir
#      - float32 tflite (always)
#      - dynamic-range quantized tflite (when --quantize, via -odrqt)
#
# Quantization is delegated to onnx2tf itself (its -odrqt flag),
# which produces dynamic-range quantization: INT8 weights with
# float32 activations. This keeps float32 I/O so the firmware's raw
# memcpy input path and the host's float32 infer command keep working
# unchanged. It also avoids tf.lite.TFLiteConverter, which (in TF 2.x)
# has no from_file() method and cannot quantize an existing .tflite.
#
# onnx2tf creates (under <out_dir>/):
#   model_<name>_float32.tflite
#   model_<name>_dynamic_range_quant.tflite   (only with --quantize)
# ---------------------------------------------------------------
def cmd_export(args):
    import torch
    import torch.nn as nn
    import subprocess
    import os
    import glob

    print(f"[export] Converting {args.model} to TFLite …")

    # ── Rebuild model ────────────────────────────────────────
    if args.model == "mlp":
        model = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)
        )
    else:
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
            nn.Linear(64, 10)
        )

    weight_file = f"model_{args.model}.pt"
    if not Path(weight_file).exists():
        print(f"[export] Run 'python host.py train --model {args.model}' first")
        sys.exit(1)
    model.load_state_dict(torch.load(weight_file, map_location="cpu",
                                     weights_only=True))
    model.eval()

    # ── Step 1: PyTorch → ONNX ──────────────────────────────
    # Use opset 18 (matches what new torch.onnx actually emits).
    # Use the legacy exporter (torch.onnx.export with dynamo=False)
    # to avoid the dynamic_axes/dynamic_shapes conflict.
    onnx_path = f"model_{args.model}.onnx"
    dummy = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model, dummy, onnx_path,
        opset_version=18,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,           # use legacy exporter — stable & well-tested
    )
    print(f"[export] ONNX saved → {onnx_path}")

    # ── Step 2: ONNX → .tflite (via onnx2tf) ────────────────
    # With --quantize, onnx2tf also emits a dynamic-range quantized
    # tflite (INT8 weights, float32 activations) via its -odrqt flag.
    out_dir = f"onnx2tf_out_{args.model}"
    cmd = [
        sys.executable, "-m", "onnx2tf",
        "-i", onnx_path,
        "-o", out_dir,
        "--non_verbose",
    ]
    if args.quantize:
        # Dynamic-range quantization (INT8 weights, float32 activations).
        # Keeps float32 I/O so the firmware's raw memcpy input path and the
        # host's float32 infer command keep working unchanged.
        cmd.append("-odrqt")
    print(f"[export] Running onnx2tf …")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("[export] onnx2tf stderr:\n", result.stderr[-2000:])
        sys.exit(1)

    # ── Select the .tflite file onnx2tf wrote ─────────────────
    # onnx2tf emits several variants; pick the one we actually want.
    if args.quantize:
        # Prefer the dynamic-range quantized model (INT8 weights, float32 IO)
        wanted = glob.glob(f"{out_dir}/**/*dynamic_range_quant*.tflite",
                            recursive=True)
        if not wanted:
            print(f"[export] onnx2tf did not write a dynamic-range quantized "
                  f"tflite under {out_dir}/")
            print(f"         Files found: "
                  f"{glob.glob(f'{out_dir}/**/*.tflite', recursive=True)}")
            sys.exit(1)
        onnx2tf_tflite = wanted[0]
        tflite_path = f"model_{args.model}_int8.tflite"
    else:
        # Plain float32 model (skip the float16 variant)
        float32_files = [
            f for f in glob.glob(f"{out_dir}/**/*.tflite", recursive=True)
            if "float16" not in f and "dynamic_range_quant" not in f
        ]
        if not float32_files:
            print(f"[export] No float32 .tflite found under {out_dir}/")
            print(f"         Files found: "
                  f"{glob.glob(f'{out_dir}/**/*.tflite', recursive=True)}")
            sys.exit(1)
        onnx2tf_tflite = float32_files[0]
        tflite_path = f"model_{args.model}.tflite"

    print(f"[export] onnx2tf wrote: {onnx2tf_tflite}")
    import shutil
    shutil.copy(onnx2tf_tflite, tflite_path)

    size_kb = Path(tflite_path).stat().st_size // 1024
    print(f"[export] ✓ TFLite saved → {tflite_path}  ({size_kb} KB)")
    if args.quantize:
        print("[export] Note: dynamic-range quantization applied "
              "(weights INT8, activations float32).")


# ---------------------------------------------------------------
# UPLOAD
# ---------------------------------------------------------------
def cmd_upload(args):
    import requests

    tflite = Path(args.model_path)
    if not tflite.exists():
        print(f"[upload] File not found: {tflite}")
        sys.exit(1)

    url = f"http://{args.ip}/upload"
    print(f"[upload] Sending {tflite.name} ({tflite.stat().st_size//1024} KB) → {url}")

    with open(tflite, "rb") as f:
        r = requests.post(url, files={"model": (tflite.name, f, "application/octet-stream")})

    print(f"[upload] HTTP {r.status_code}")
    try:
        data = r.json()
        if data.get("ok"):
            print(f"[upload] ✓ {data.get('message')}")
            print(f"[upload]   Model info: {data.get('model_info')}")
        else:
            print(f"[upload] ✗ {data.get('message')}")
    except Exception:
        print(r.text)


# ---------------------------------------------------------------
# FPGA DESCRIPTOR  (build + upload descriptor JSON)
#
# The FPGA accelerator's weights are baked into the bitstream at
# synthesis time (via $readmemh) and cannot be changed at runtime.
# "Loading a model" on the ESP32 therefore means uploading a small
# JSON descriptor that carries only metadata:
#
#   {
#     "name":             "mnist-mlp",
#     "input_size":       784,        # uint8 bytes the FPGA expects
#     "input_scale":      0.003922,   # q = round(x / scale + zero_point)
#     "input_zero_point": 0,
#     "num_classes":      10,
#     "labels":           ["0","1",...,"9"]
#   }
#
# The ESP32 uses this to quantize float32 /infer input to uint8 and to
# map the FPGA's 1-byte class index back to a human-readable label.
# ---------------------------------------------------------------
def cmd_fpga_descriptor(args):
    import json

    # ── Resolve labels ──────────────────────────────────────
    labels = []
    if args.labels:
        # If the argument is an existing file path, read one label per
        # line; otherwise treat it as a comma-separated list.
        if Path(args.labels).exists():
            labels = [l.strip() for l in Path(args.labels).read_text().splitlines()
                      if l.strip()]
        else:
            labels = [l.strip() for l in args.labels.split(",") if l.strip()]

    # Default to numeric labels "0".."N-1" if none were supplied.
    if not labels:
        labels = [str(i) for i in range(args.num_classes)]

    if len(labels) < args.num_classes:
        print(f"[fpga-descriptor] Warning: {len(labels)} labels for "
              f"{args.num_classes} classes — remaining will be '?'.")
    labels = labels[:args.num_classes]

    # ── Build descriptor JSON ───────────────────────────────
    descriptor = {
        "name":             args.name,
        "input_size":       args.input_size,
        "input_scale":      args.input_scale,
        "input_zero_point": args.input_zero_point,
        "num_classes":      args.num_classes,
        "labels":           labels,
    }
    json_str = json.dumps(descriptor, indent=2)

    if args.out:
        Path(args.out).write_text(json_str)
        print(f"[fpga-descriptor] Saved descriptor → {args.out}")

    print(f"[fpga-descriptor] Descriptor:\n{json_str}")

    # ── Upload to ESP32 (skipped if no --ip given) ─────────
    if not args.ip:
        if not args.out:
            print("[fpga-descriptor] No --ip and no --out: nothing to do.")
        return

    import requests
    url = f"http://{args.ip}/upload"
    print(f"[fpga-descriptor] Uploading → {url}")
    r = requests.post(url, data=json_str,
                      headers={"Content-Type": "application/json"})

    print(f"[fpga-descriptor] HTTP {r.status_code}")
    try:
        data = r.json()
        if data.get("ok"):
            print(f"[fpga-descriptor] ✓ {data.get('message')}")
            print(f"[fpga-descriptor]   Backend:    {data.get('backend')}")
            print(f"[fpga-descriptor]   Model info: {data.get('model_info')}")
        else:
            print(f"[fpga-descriptor] ✗ {data.get('message')}")
    except Exception:
        print(r.text)


# ---------------------------------------------------------------
# INFER
# ---------------------------------------------------------------
def cmd_infer(args):
    import requests
    import struct

    vals = [float(v.strip()) for v in args.input.split(",")]
    buf  = struct.pack(f"{len(vals)}f", *vals)   # float32 LE

    url = f"http://{args.ip}/infer"
    r   = requests.post(url, data=buf,
                        headers={"Content-Type": "application/octet-stream"})

    print(f"[infer] HTTP {r.status_code}")
    try:
        data = r.json()
        if data.get("ok"):
            cls     = data.get("class_id")
            backend = data.get("backend", "?")
            lat     = data.get("latency_us")
            # confidence / raw_outputs are None for the FPGA backend,
            # which returns only a 1-byte class index.
            conf    = data.get("confidence")
            raw     = data.get("raw_outputs")

            # Label: prefer --label-map if given, else use the firmware
            # response (populated from the descriptor for the FPGA backend).
            if args.label_map and Path(args.label_map).exists():
                labels = Path(args.label_map).read_text().splitlines()
                label = labels[cls] if cls < len(labels) else str(cls)
            else:
                label = data.get("label") or str(cls)

            print(f"[infer] Backend:    {backend}")
            print(f"[infer] Class:      {cls} ({label})")
            if conf is not None:
                print(f"[infer] Confidence: {conf:.4f}")
            else:
                print(f"[infer] Confidence: — (FPGA backend: class index only)")
            print(f"[infer] Latency:    {lat} µs  ({lat/1000:.2f} ms)")
            if raw is not None:
                print(f"[infer] Raw output: {raw}")
            else:
                print(f"[infer] Raw output: — (FPGA backend: no output vector)")
        else:
            print(f"[infer] Error: {data.get('message')}")
    except Exception:
        print(r.text)


# ---------------------------------------------------------------
# STATUS
# ---------------------------------------------------------------
def cmd_status(args):
    import requests
    url = f"http://{args.ip}/status"
    try:
        r = requests.get(url, timeout=5)
        data = r.json()
        ready     = data.get("model_ready", False)
        backend   = data.get("active_backend", "?")
        fpga_link = data.get("fpga_link", False)
        print(f"[status] Model ready : {'✓ yes' if ready else '✗ no'}")
        print(f"[status] Backend     : {backend}")
        if backend == "fpga":
            print(f"[status] FPGA link   : {'✓ up' if fpga_link else '✗ down'}")
        print(f"[status] Model info  : {data.get('model_info', '—')}")
        print(f"[status] Free heap   : {data.get('free_heap', '?')} B")
        print(f"[status] Uptime      : {data.get('uptime_s', '?')} s")
    except Exception as e:
        print(f"[status] Cannot reach {url}: {e}")


# ---------------------------------------------------------------
# CLI
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(prog="host.py",
                                     description="NeuralEdge ESP32 host tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # train
    p = sub.add_parser("train", help="Train MLP/CNN on MNIST")
    p.add_argument("--model", choices=["mlp", "cnn"], default="mlp")

    # export
    p = sub.add_parser("export", help="Export trained model to .tflite")
    p.add_argument("--model",    choices=["mlp", "cnn"], default="mlp")
    p.add_argument("--quantize", action="store_true", help="INT8 quantization")

    # upload
    p = sub.add_parser("upload", help="Upload .tflite to ESP32 (TFLite backend)")
    p.add_argument("--ip",         required=True,   help="ESP32 IP address")
    p.add_argument("--model-path", default="model_mlp.tflite",
                   dest="model_path", help="Path to .tflite file")

    # fpga-descriptor
    p = sub.add_parser("fpga-descriptor",
                       help="Build & upload an FPGA model descriptor JSON")
    p.add_argument("--ip", default=None, help="ESP32 IP address "
                   "(omit with --out to build JSON without a device)")
    p.add_argument("--name", default="fpga-model", help="Model name")
    p.add_argument("--input-size", type=int, required=True,
                   dest="input_size",
                   help="Number of uint8 input bytes the FPGA expects "
                        "(e.g. 784 for 28×28 MNIST)")
    p.add_argument("--input-scale", type=float, default=1.0,
                   dest="input_scale",
                   help="Quantization scale (q = round(x/scale + zero_point)). "
                        "Use 1/255≈0.003922 to map [0,1] floats → [0,255]. "
                        "Default 1.0 = input already in [0,255] range.")
    p.add_argument("--input-zero-point", type=int, default=0,
                   dest="input_zero_point",
                   help="Quantization zero-point offset (default 0)")
    p.add_argument("--num-classes", type=int, required=True,
                   dest="num_classes",
                   help="Number of output classes the FPGA can return")
    p.add_argument("--labels", default=None,
                   help="Class labels: comma-separated string OR path to a "
                        "text file (one label per line). Defaults to 0..N-1.")
    p.add_argument("--out", default=None,
                   help="Optional: also save the descriptor JSON to this file")

    # infer
    p = sub.add_parser("infer", help="Run inference on ESP32")
    p.add_argument("--ip",        required=True,  help="ESP32 IP address")
    p.add_argument("--input",     required=True,
                   help="Comma-separated float32 values (packed as "
                        "little-endian float32 bytes for POST /infer)")
    p.add_argument("--label-map", default=None,   dest="label_map",
                   help="Optional text file with one class label per line "
                        "(overrides the firmware-provided label)")

    # status
    p = sub.add_parser("status", help="Check ESP32 model status")
    p.add_argument("--ip", required=True, help="ESP32 IP address")

    args = parser.parse_args()
    dispatch = {
        "train":           cmd_train,
        "export":          cmd_export,
        "upload":          cmd_upload,
        "fpga-descriptor": cmd_fpga_descriptor,
        "infer":           cmd_infer,
        "status":          cmd_status,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()