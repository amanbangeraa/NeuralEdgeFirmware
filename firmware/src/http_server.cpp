// ============================================================
//  NeuralEdge ESP32 — http_server.cpp
//  AsyncWebServer with 5 REST endpoints + HTML dashboard.
// ============================================================

#include "http_server.h"
#include "config.h"
#include "inference_engine.h"
#include "model_descriptor.h"

#include <Arduino.h>
#include <LittleFS.h>
#include <ESPAsyncWebServer.h>   // me-no-dev/ESPAsyncWebServer
#include <ArduinoJson.h>         // bblanchon/ArduinoJson v7

static AsyncWebServer server(HTTP_PORT);

// -----------------------------------------------------------
// Embedded HTML dashboard (stored in flash via PROGMEM)
// -----------------------------------------------------------
static const char DASHBOARD_HTML[] PROGMEM = R"rawhtml(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuralEdge Dashboard</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #0f1117; color: #e2e8f0; padding: 24px; }
  h1  { font-size: 1.4rem; font-weight: 600; margin-bottom: 4px; color: #7dd3fc; }
  p.sub { font-size: .85rem; color: #64748b; margin-bottom: 24px; }
  .card { background: #1e2433; border: 1px solid #2d3748; border-radius: 10px;
          padding: 20px; margin-bottom: 16px; }
  .card h2 { font-size: .95rem; font-weight: 600; margin-bottom: 12px; color: #94a3b8; }
  button { background: #3b82f6; color: #fff; border: none; border-radius: 6px;
           padding: 8px 18px; cursor: pointer; font-size: .88rem; }
  button:hover { background: #2563eb; }
  button.danger { background: #ef4444; }
  button.danger:hover { background: #dc2626; }
  input[type=file] { color: #94a3b8; font-size: .88rem; }
  textarea { width: 100%; background: #111827; border: 1px solid #374151;
             border-radius: 6px; color: #86efac; font-family: monospace;
             font-size: .8rem; padding: 10px; resize: vertical; }
  #status-dot { display: inline-block; width: 10px; height: 10px;
                border-radius: 50%; margin-right: 6px; background: #64748b; }
  #status-dot.ready { background: #22c55e; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; }
</style>
</head>
<body>
<h1>⚡ NeuralEdge ESP32</h1>
<p class="sub">On-device ML inference firmware</p>

<div class="card">
  <h2>Model status</h2>
  <p><span id="status-dot"></span><span id="status-text">Checking…</span></p>
  <p id="model-info" style="margin-top:8px;font-size:.82rem;color:#64748b"></p>
</div>

<div class="card">
  <h2>Upload model</h2>
  <p style="font-size:.78rem;color:#64748b;margin-bottom:8px">
    FPGA backend: POST a descriptor JSON (application/json) to /upload.<br>
    TFLite backend: upload a .tflite file below.
  </p>
  <div class="row">
    <input type="file" id="model-file" accept=".tflite">
    <button onclick="uploadModel()">Upload .tflite</button>
  </div>
  <div id="upload-result" style="margin-top:10px;font-size:.82rem;color:#86efac"></div>
</div>

<div class="card">
  <h2>Run inference</h2>
  <p style="font-size:.82rem;color:#64748b;margin-bottom:8px">
    Paste comma-separated float values matching the model's input shape.
  </p>
  <textarea id="infer-input" rows="3"
    placeholder="e.g. 0.1, 0.5, 0.2, 0.8, ..."></textarea>
  <div class="row" style="margin-top:10px">
    <button onclick="runInference()">Infer</button>
    <button class="danger" onclick="deleteModel()">Delete model</button>
  </div>
  <textarea id="infer-output" rows="6" style="margin-top:12px"
    placeholder="Result will appear here…" readonly></textarea>
</div>

<script>
async function fetchStatus() {
  try {
    const r = await fetch('/status');
    const j = await r.json();
    const dot  = document.getElementById('status-dot');
    const txt  = document.getElementById('status-text');
    const info = document.getElementById('model-info');
    if (j.model_ready) {
      dot.className = 'ready';
      const backend = j.active_backend || '?';
      const fpga = (j.fpga_link === true) ? ' | FPGA link: up' : '';
      txt.textContent = 'Model ready (' + backend + ' backend)';
      info.textContent = j.model_info + fpga;
    } else {
      dot.className = '';
      txt.textContent = 'No model loaded';
      info.textContent = '';
    }
  } catch(e) { console.error(e); }
}

async function uploadModel() {
  const f = document.getElementById('model-file').files[0];
  if (!f) return alert('Select a .tflite file first');
  const fd = new FormData();
  fd.append('model', f, 'model.tflite');
  const el = document.getElementById('upload-result');
  el.textContent = 'Uploading…';
  try {
    const r  = await fetch('/upload', { method: 'POST', body: fd });
    const j  = await r.json();
    el.textContent = j.message;
    el.style.color = j.ok ? '#86efac' : '#f87171';
    fetchStatus();
  } catch(e) { el.textContent = e.toString(); }
}

async function runInference() {
  const raw = document.getElementById('infer-input').value.trim();
  const out = document.getElementById('infer-output');
  if (!raw) { out.value = 'Paste input values above.'; return; }
  const vals = raw.split(',').map(v => parseFloat(v.trim()));
  if (vals.some(isNaN)) { out.value = 'Invalid numbers in input.'; return; }
  const buf = new Float32Array(vals).buffer;
  out.value = 'Running…';
  try {
    const r = await fetch('/infer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: buf
    });
    const j = await r.json();
    out.value = JSON.stringify(j, null, 2);
  } catch(e) { out.value = e.toString(); }
}

async function deleteModel() {
  if (!confirm('Delete the stored model?')) return;
  const r = await fetch('/model', { method: 'DELETE' });
  const j = await r.json();
  document.getElementById('upload-result').textContent = j.message;
  fetchStatus();
}

fetchStatus();
setInterval(fetchStatus, 5000);
</script>
</body>
</html>
)rawhtml";

// -----------------------------------------------------------
// Helpers
// -----------------------------------------------------------
static void sendJson(AsyncWebServerRequest* req, int code,
                     const char* body) {
    req->send(code, "application/json", body);
}

// -----------------------------------------------------------
// GET /
// -----------------------------------------------------------
static void handle_root(AsyncWebServerRequest* req) {
    req->send_P(200, "text/html", DASHBOARD_HTML);
}

// -----------------------------------------------------------
// GET /status
// -----------------------------------------------------------
static void handle_status(AsyncWebServerRequest* req) {
    StaticJsonDocument<384> doc;
    doc["ok"]            = true;
    doc["model_ready"]   = inference_engine_ready();
    doc["model_info"]    = inference_engine_model_info();
    doc["active_backend"]= inference_engine_backend_name();
    doc["fpga_link"]     = inference_engine_fpga_link_ready();
    doc["free_heap"]     = (int)ESP.getFreeHeap();
    doc["uptime_s"]      = (int)(millis() / 1000);

    char buf[384];
    serializeJson(doc, buf);
    sendJson(req, 200, buf);
}

// -----------------------------------------------------------
// DELETE /model
// -----------------------------------------------------------
static void handle_delete_model(AsyncWebServerRequest* req) {
    inference_engine_reset();
    if (LittleFS.exists(MODEL_PATH)) LittleFS.remove(MODEL_PATH);
    descriptor_delete();
    sendJson(req, 200, R"({"ok":true,"message":"Model deleted"})");
}

// -----------------------------------------------------------
// POST /upload  — multipart .tflite upload
// -----------------------------------------------------------
// We write the incoming file directly to LittleFS then reload
// the inference engine from the saved file.

static File s_upload_file;
static bool s_upload_ok = false;

static void handle_upload_file(AsyncWebServerRequest* req,
                                const String& filename,
                                size_t index,
                                uint8_t* data,
                                size_t len,
                                bool final) {
    if (index == 0) {
        Serial.printf("[HTTP] Upload start: %s\n", filename.c_str());
        s_upload_ok = false;
        // Remove any existing model before writing
        if (LittleFS.exists(MODEL_PATH)) LittleFS.remove(MODEL_PATH);
        s_upload_file = LittleFS.open(MODEL_PATH, "w");
        if (!s_upload_file) {
            Serial.println("[HTTP] Cannot open file for writing");
            return;
        }
    }

    if (s_upload_file && len) {
        s_upload_file.write(data, len);
    }

    if (final) {
        size_t total = index + len;
        if (s_upload_file) s_upload_file.close();
        Serial.printf("[HTTP] Upload complete: %u bytes\n", (unsigned)total);

        if (total == 0 || total > MODEL_MAX_BYTES) {
            LittleFS.remove(MODEL_PATH);
            sendJson(req, 400,
                     R"({"ok":false,"message":"File size out of range"})");
            return;
        }

        if (inference_engine_load(MODEL_PATH)) {
            s_upload_ok = true;
            StaticJsonDocument<256> doc;
            doc["ok"]         = true;
            doc["message"]    = "Model loaded successfully";
            doc["model_info"] = inference_engine_model_info();
            doc["size_bytes"] = (int)total;
            char buf[256];
            serializeJson(doc, buf);
            sendJson(req, 200, buf);
        } else {
            LittleFS.remove(MODEL_PATH);
            sendJson(req, 422,
                     R"({"ok":false,"message":"Model validation failed — check TFLite schema and TENSOR_ARENA_SIZE"})");
        }
    }
}

// File-scope buffer for accumulating the descriptor JSON body across
// onRequestBody callbacks. Requests are processed sequentially on the
// async event loop, so a single static buffer is safe.
static char   g_descriptor_buf[DESCRIPTOR_MAX_BYTES + 1];
static size_t g_descriptor_len = 0;

static void handle_upload(AsyncWebServerRequest* req) {
    // JSON descriptor uploads: the body was accumulated by
    // handle_descriptor_body (onRequestBody callback). Process it here
    // and send the response. This is the correct ESPAsyncWebServer
    // pattern — the final handler must send the response.
    if (req->contentType().equalsIgnoreCase("application/json")) {
        // Null-terminate the accumulated body.
        g_descriptor_buf[g_descriptor_len] = '\0';

        if (g_descriptor_len == 0 ||
            g_descriptor_len > DESCRIPTOR_MAX_BYTES) {
            sendJson(req, 400,
                     R"({"ok":false,"message":"Descriptor size out of range"})");
            return;
        }

        bool ok = inference_engine_save_descriptor(g_descriptor_buf,
                                                    g_descriptor_len);
        if (ok) {
            StaticJsonDocument<256> doc;
            doc["ok"]         = true;
            doc["message"]    = "FPGA descriptor loaded";
            doc["backend"]    = "fpga";
            doc["model_info"] = inference_engine_model_info();
            char buf[256];
            serializeJson(doc, buf);
            sendJson(req, 200, buf);
        } else {
            sendJson(req, 422,
                     R"JSON({"ok":false,"message":"Invalid descriptor — check JSON schema (name, input_size, input_scale, input_zero_point, num_classes, labels)"})JSON");
        }
        return;
    }

    // Multipart .tflite uploads: response is sent inside the file
    // handler above. This callback is called after the file handler
    // completes; only send a fallback if we somehow missed it.
    if (!req->_tempFile)
        sendJson(req, 400, R"({"ok":false,"message":"No file received"})");
}

// -----------------------------------------------------------
// POST /infer  — raw binary body (float32)
//
// Both backends accept float32 input here:
//   • TFLite backend: passes the raw bytes straight to the model
//     (must match the model's input tensor dtype/shape).
//   • FPGA backend:   interprets the body as input_size float32
//     values, quantizes each to uint8 per the descriptor, and
//     streams them to the FPGA. The FPGA returns a 1-byte class
//     index only — no confidence or raw output vector.
//
// Same ESPAsyncWebServer lifecycle pattern as /upload: the body
// handler accumulates chunks; the final handler (handle_infer)
// runs inference and sends the response.
// -----------------------------------------------------------

// Max infer body: 1024 float32 values = 4096 bytes (covers MNIST 784
// and thermal 1024-input models). Sized to fit comfortably on the
// ESP32's heap-free static BSS.
#define INFER_BODY_MAX_BYTES 4096

static uint8_t g_infer_buf[INFER_BODY_MAX_BYTES];
static size_t  g_infer_len = 0;

// Body handler: accumulates chunks into g_infer_buf.
static void handle_infer_body(AsyncWebServerRequest* req,
                               uint8_t* data,
                               size_t len,
                               size_t index,
                               size_t total) {
    (void)req; (void)total;
    if (index == 0)
        g_infer_len = 0;
    if (g_infer_len + len > INFER_BODY_MAX_BYTES)
        return;  // too large; handle_infer will reject
    memcpy(g_infer_buf + g_infer_len, data, len);
    g_infer_len += len;
}

// Final handler: runs inference on the accumulated body and sends
// the response.
static void handle_infer(AsyncWebServerRequest* req) {
    if (g_infer_len == 0 || g_infer_len > INFER_BODY_MAX_BYTES) {
        sendJson(req, 400,
                 R"({"ok":false,"message":"Input size out of range"})");
        return;
    }

    if (!inference_engine_ready()) {
        sendJson(req, 503,
                 R"({"ok":false,"message":"No model loaded"})");
        return;
    }

    InferenceResult r = inference_engine_run(g_infer_buf, g_infer_len);

    StaticJsonDocument<512> doc;
    doc["ok"]         = r.ok;
    doc["latency_us"] = (int)r.latency_us;
    doc["backend"]    = inference_engine_backend_name();

    if (r.ok) {
        doc["class_id"]   = r.class_id;
        doc["label"]      = r.label;
        // confidence/raw_outputs are only populated by the TFLite
        // backend; the FPGA backend returns a bare class index.
        if (r.num_outputs > 0) {
            doc["confidence"] = r.confidence;
            JsonArray arr = doc.createNestedArray("raw_outputs");
            for (size_t i = 0; i < r.num_outputs && i < 64; i++)
                arr.add(r.raw_outputs[i]);
        }
    } else {
        doc["message"] = r.error_msg;
    }

    char buf[512];
    serializeJson(doc, buf);
    sendJson(req, r.ok ? 200 : 400, buf);
}

// -----------------------------------------------------------
// POST /upload  (descriptor JSON variant)
//
// When the request body is application/json, we treat it as an
// FPGA model descriptor: parse + persist it to LittleFS and
// activate the FPGA backend. This is the "load your model" path
// for the FPGA accelerator (weights stay baked in the bitstream;
// the descriptor only carries input/quantization/label metadata).
//
// IMPORTANT (ESPAsyncWebServer lifecycle): the response MUST be
// sent from the final handler (handle_upload), NOT from the
// onRequestBody callback. If onRequestBody sends a response, the
// final handler still runs afterward; if it returns without
// sending one, ESPAsyncWebServer emits "501 Handler did not
// handle the request", clobbering the earlier response. So we
// accumulate the body here and defer the response to handle_upload.
// -----------------------------------------------------------

// Called from onRequestBody for each chunk of a JSON descriptor upload.
// Accumulates into g_descriptor_buf; the response is sent later by
// handle_upload (the final handler).
static void handle_descriptor_body(AsyncWebServerRequest* req,
                                    uint8_t* data,
                                    size_t len,
                                    size_t index,
                                    size_t total) {
    (void)req; (void)total;
    // Reset accumulator on the first chunk of a new request.
    if (index == 0)
        g_descriptor_len = 0;

    // Bounds check: if the body exceeds our buffer, stop accumulating.
    // handle_upload will see g_descriptor_len != total and reject.
    if (g_descriptor_len + len > DESCRIPTOR_MAX_BYTES)
        return;

    memcpy(g_descriptor_buf + g_descriptor_len, data, len);
    g_descriptor_len += len;
}

// -----------------------------------------------------------
void http_server_start() {
    server.on("/",       HTTP_GET,    handle_root);
    server.on("/status", HTTP_GET,    handle_status);
    server.on("/model",  HTTP_DELETE, handle_delete_model);

    // Upload endpoint: pass the request handler, file (multipart) handler,
    // AND the body handler. The body handler fires for non-multipart
    // bodies (e.g. application/json descriptor uploads); the file handler
    // fires for multipart .tflite uploads. The request handler (final
    // handler) sends the response in both cases.
    server.on("/upload", HTTP_POST,
              handle_upload,            // final handler — sends response
              handle_upload_file,       // multipart upload handler
              handle_descriptor_body);   // raw body handler (JSON descriptor)

    // Inference endpoint: same pattern as /upload — register a final
    // handler (sends response) and a body handler (accumulates input).
    server.on("/infer", HTTP_POST,
              handle_infer,             // final handler — runs inference, sends response
              nullptr,                  // no multipart upload handler
              handle_infer_body);       // raw body handler (float32 input)

    // 404
    server.onNotFound([](AsyncWebServerRequest* req) {
        sendJson(req, 404, R"({"ok":false,"message":"Not found"})");
    });

    server.begin();
}
