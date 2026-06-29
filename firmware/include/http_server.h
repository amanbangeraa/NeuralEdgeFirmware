#pragma once

// ============================================================
//  NeuralEdge ESP32 — http_server.h
//
//  Endpoints:
//    POST /upload        — multipart upload of .tflite file
//    POST /infer         — run inference on raw binary body
//    GET  /status        — JSON health + model info
//    GET  /              — built-in HTML dashboard
//    DELETE /model       — wipe the stored model
// ============================================================

void http_server_start();
