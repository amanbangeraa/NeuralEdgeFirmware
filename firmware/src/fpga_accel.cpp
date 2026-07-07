// ============================================================
//  NeuralEdge ESP32 — fpga_accel.cpp
//  UART2 driver for the Basys3 FPGA MLP accelerator.
//
//  The FPGA expects raw uint8 input bytes and returns a single
//  uint8 class index. This driver is a thin wrapper around the
//  ESP-IDF UART driver; it owns a receive task buffer so that the
//  1-byte response can be read with a timeout without blocking
//  the HTTP server's async callbacks.
// ============================================================

#include "fpga_accel.h"
#include "config.h"

#include <Arduino.h>
#include "driver/uart.h"
#include "driver/gpio.h"

namespace {
    bool s_uart_ready = false;

    // Install the ESP-IDF UART driver on UART2 with a receive buffer
    // large enough to hold the longest possible input echo plus the
    // response byte. We use a dedicated RX buffer so bytes are not lost
    // between the send and the read.
    bool install_uart() {
        uart_config_t cfg = {};
        cfg.baud_rate  = FPGA_UART_BAUD;
        cfg.data_bits  = UART_DATA_8_BITS;
        cfg.parity     = UART_PARITY_DISABLE;
        cfg.stop_bits  = UART_STOP_BITS_1;
        cfg.flow_ctrl  = UART_HW_FLOWCTRL_DISABLE;
        cfg.source_clk = UART_SCLK_APB;

        esp_err_t err = uart_driver_install(
            FPGA_UART_NUM,
            FPGA_UART_BUF_SIZE * 2,   // RX buffer
            FPGA_UART_BUF_SIZE,       // TX buffer
            0,                        // no event queue needed
            nullptr, 0);
        if (err != ESP_OK) {
            Serial.printf("[FPGA] uart_driver_install failed: %s\n",
                          esp_err_to_name(err));
            return false;
        }

        err = uart_param_config(FPGA_UART_NUM, &cfg);
        if (err != ESP_OK) {
            Serial.printf("[FPGA] uart_param_config failed: %s\n",
                          esp_err_to_name(err));
            return false;
        }

        err = uart_set_pin(FPGA_UART_NUM,
                           FPGA_UART_TX_PIN,
                           FPGA_UART_RX_PIN,
                           UART_PIN_NO_CHANGE,   // RTS
                           UART_PIN_NO_CHANGE);  // CTS
        if (err != ESP_OK) {
            Serial.printf("[FPGA] uart_set_pin failed: %s\n",
                          esp_err_to_name(err));
            return false;
        }
        return true;
    }
} // namespace

// -----------------------------------------------------------
void fpga_accel_init() {
    if (s_uart_ready) return;

    Serial.printf("[FPGA] Init UART%d @ %u baud (TX=GPIO%d RX=GPIO%d)\n",
                  FPGA_UART_NUM, FPGA_UART_BAUD,
                  FPGA_UART_TX_PIN, FPGA_UART_RX_PIN);

    s_uart_ready = install_uart();
    if (s_uart_ready) {
        fpga_accel_flush_rx();
        Serial.println("[FPGA] UART ready");
    } else {
        Serial.println("[FPGA] UART init FAILED — FPGA backend unavailable");
    }
}

// -----------------------------------------------------------
bool fpga_accel_ready() { return s_uart_ready; }

// -----------------------------------------------------------
bool fpga_accel_send_input(const uint8_t* bytes, size_t len) {
    if (!s_uart_ready) return false;
    if (!bytes || len == 0) return false;

    // Write the whole vector in one call; uart_write_bytes blocks until
    // all bytes are pushed into the TX FIFO (it does not wait for them
    // to be physically transmitted on the wire).
    int written = uart_write_bytes(FPGA_UART_NUM,
                                   (const char*)bytes, len);
    if (written < 0 || (size_t)written != len) {
        Serial.printf("[FPGA] short write: %d/%u\n", written, (unsigned)len);
        return false;
    }

    // Wait until the TX FIFO has drained onto the wire so the FPGA
    // has actually received the full vector before we start reading.
    uart_wait_tx_done(FPGA_UART_NUM, pdMS_TO_TICKS(200));
    return true;
}

// -----------------------------------------------------------
bool fpga_accel_read_class(uint8_t* out_class, uint32_t timeout_ms) {
    if (!s_uart_ready || !out_class) return false;

    uint8_t b = 0;
    int n = uart_read_bytes(FPGA_UART_NUM, &b, 1,
                            pdMS_TO_TICKS(timeout_ms));
    if (n != 1) {
        Serial.printf("[FPGA] no response within %u ms\n", timeout_ms);
        return false;
    }
    *out_class = b;
    return true;
}

// -----------------------------------------------------------
void fpga_accel_flush_rx() {
    if (!s_uart_ready) return;
    uart_flush_input(FPGA_UART_NUM);
}

// -----------------------------------------------------------
bool fpga_accel_ping() {
#if FPGA_HANDSHAKE_BYTE == 0
    // Handshake disabled in config — assume the link is up.
    return s_uart_ready;
#else
    if (!s_uart_ready) return false;

    fpga_accel_flush_rx();
    uint8_t ping = FPGA_HANDSHAKE_BYTE;
    if (uart_write_bytes(FPGA_UART_NUM, (const char*)&ping, 1) != 1)
        return false;
    uart_wait_tx_done(FPGA_UART_NUM, pdMS_TO_TICKS(100));

    uint8_t echo = 0;
    int n = uart_read_bytes(FPGA_UART_NUM, &echo, 1, pdMS_TO_TICKS(200));
    if (n != 1 || echo != FPGA_HANDSHAKE_BYTE) {
        // The stock Basys3 firmware does not echo a handshake byte, so a
        // failure here is expected unless the FPGA side has been extended.
        // Callers should treat a false return as "handshake not supported"
        // rather than "link broken".
        return false;
    }
    return true;
#endif
}
