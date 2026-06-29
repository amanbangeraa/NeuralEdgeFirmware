#!/usr/bin/env python3
"""
NeuralEdge ESP32 — host.py
Complete host-side toolkit:
  • train a simple MLP or CNN on MNIST (demo)
  • quantize & export to .tflite
  • upload to ESP32 over Wi-Fi
  • run inference via HTTP

Usage:
  python host.py train     [--model mlp|cnn]
  python host.py export    [--model mlp|cnn] [--quantize]
  python host.py upload    --ip <ESP32_IP> [--model path/to/model.tflite]
  python host.py infer     --ip <ESP32_IP> --input "0.1,0.5,..." [--label-map labels.txt]
  python host.py status    --ip <ESP32_IP>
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
# EXPORT  (PyTorch → TFLite via ONNX → tf → tflite)
# ---------------------------------------------------------------
def cmd_export(args):
    """
    Two-step pipeline:
      PyTorch → ONNX → TensorFlow SavedModel → .tflite
    Requires: torch, onnx, onnx-tf, tensorflow
    """
    import torch, torch.nn as nn

    print(f"[export] Converting {args.model} to TFLite …")

    # Rebuild model skeleton (weights loaded below)
    if args.model == "mlp":
        model = nn.Sequential(
            nn.Flatten(), nn.Linear(784,128), nn.ReLU(),
            nn.Linear(128,64), nn.ReLU(), nn.Linear(64,10)
        )
        dummy = torch.randn(1, 1, 28, 28)
    else:
        model = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32*7*7,64), nn.ReLU(), nn.Linear(64,10)
        )
        dummy = torch.randn(1, 1, 28, 28)

    weight_file = f"model_{args.model}.pt"
    if not Path(weight_file).exists():
        print(f"[export] Run 'python host.py train --model {args.model}' first")
        sys.exit(1)
    model.load_state_dict(torch.load(weight_file, map_location="cpu"))
    model.eval()

    # ── Step 1: PyTorch → ONNX ──────────────────────────────
    onnx_path = f"model_{args.model}.onnx"
    torch.onnx.export(model, dummy, onnx_path,
                      opset_version=13,
                      input_names=["input"],
                      output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}})
    print(f"[export] ONNX saved → {onnx_path}")

    # ── Step 2: ONNX → TF SavedModel ────────────────────────
    onnx2tf = _require("onnx2tf")
    import subprocess, os
    sm_path = f"savedmodel_{args.model}"
    subprocess.run([
        sys.executable, "-m", "onnx2tf",
        "-i", onnx_path,
        "-o", sm_path,
        "--non_verbose"
    ], check=True)
    print(f"[export] SavedModel → {sm_path}")

    # ── Step 3: TF SavedModel → .tflite ─────────────────────
    tf = _require("tensorflow")
    converter = tf.lite.TFLiteConverter.from_saved_model(sm_path)

    if args.quantize:
        import numpy as np
        print("[export] Applying INT8 post-training quantization …")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # Representative dataset (MNIST test images)
        tv = _require("torchvision")
        transforms = tv.transforms
        test_ds = tv.datasets.MNIST(
            "./data", train=False, download=True,
            transform=transforms.Compose([transforms.ToTensor()])
        )
        def rep_data():
            for i in range(min(100, len(test_ds))):
                x, _ = test_ds[i]
                yield [x.numpy()[None].astype("float32")]
        converter.representative_dataset = rep_data
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8
        ]
        converter.inference_input_type  = tf.int8
        converter.inference_output_type = tf.int8

    tflite_buf = converter.convert()
    tflite_path = f"model_{args.model}{'_int8' if args.quantize else ''}.tflite"
    Path(tflite_path).write_bytes(tflite_buf)
    print(f"[export] .tflite saved → {tflite_path} ({len(tflite_buf)//1024} KB)")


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
            cls = data.get("class_id")
            conf = data.get("confidence")
            lat  = data.get("latency_us")

            # Optional label map
            label = str(cls)
            if args.label_map and Path(args.label_map).exists():
                labels = Path(args.label_map).read_text().splitlines()
                label = labels[cls] if cls < len(labels) else str(cls)

            print(f"[infer] Class:      {cls} ({label})")
            print(f"[infer] Confidence: {conf:.4f}")
            print(f"[infer] Latency:    {lat} µs  ({lat/1000:.2f} ms)")
            print(f"[infer] Raw output: {data.get('raw_outputs')}")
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
        ready = data.get("model_ready", False)
        print(f"[status] Model ready : {'✓ yes' if ready else '✗ no'}")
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
    p = sub.add_parser("upload", help="Upload .tflite to ESP32")
    p.add_argument("--ip",         required=True,   help="ESP32 IP address")
    p.add_argument("--model-path", default="model_mlp.tflite",
                   dest="model_path", help="Path to .tflite file")

    # infer
    p = sub.add_parser("infer", help="Run inference on ESP32")
    p.add_argument("--ip",        required=True,  help="ESP32 IP address")
    p.add_argument("--input",     required=True,
                   help="Comma-separated float values")
    p.add_argument("--label-map", default=None,   dest="label_map",
                   help="Optional text file with one class label per line")

    # status
    p = sub.add_parser("status", help="Check ESP32 model status")
    p.add_argument("--ip", required=True, help="ESP32 IP address")

    args = parser.parse_args()
    dispatch = {
        "train":  cmd_train,
        "export": cmd_export,
        "upload": cmd_upload,
        "infer":  cmd_infer,
        "status": cmd_status,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
