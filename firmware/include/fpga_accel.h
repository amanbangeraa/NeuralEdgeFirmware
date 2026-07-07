#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

// ============================================================
//  NeuralEdge ESP32 — fpga_accel.h
//  Low-level UART driver for the Basys3 FPGA MLP accelerator.
//
//  Protocol (matches the NeuralEdge FPGA firmware):
//    1. Host sends N raw uint8 input bytes (the pixel/feature
//       vector, already quantized to the model's input range).
//    2. FPGA runs the MLP (<1 ms compute).
//    3. FPGA returns a single uint8 class index.
//
//  No framing/length prefix is used — the FPGA counts bytes
//  up to its fixed input size. The ESP32 must send exactly the
//  number of bytes the active bitstream expects (recorded in
//  the model descriptor's input_size).
//
//  Weights are baked into the bitstream at synthesis time; this
//  driver only transports activations. See docs/FPGA_INTEGRATION.md.
// ============================================================

// Initialise UART2 with the pins/baud from config.h.
// Safe to call multiple times; no-op after the first success.
void fpga_accel_init();

// Returns true if UART2 was initialised successfully.
bool fpga_accel_ready();

// Send the input byte vector to the FPGA.
//   bytes : pointer to input_size uint8 values
//   len   : number of bytes to send (must match the bitstream)
// Returns true if all bytes were written to the UART FIFO.
bool fpga_accel_send_input(const uint8_t* bytes, size_t len);

// Read the 1-byte class index returned by the FPGA.
//   out_class   : receives the class index (0..255)
//   timeout_ms : max time to wait for a response byte
// Returns true if a byte was read before the timeout.
bool fpga_accel_read_class(uint8_t* out_class, uint32_t timeout_ms);

// Drain any stray bytes from the RX FIFO. Call before sending a
// new input vector so leftover data doesn't desync the stream.
void fpga_accel_flush_rx();

// Optional link liveness check. Sends FPGA_HANDSHAKE_BYTE and
// waits for it to be echoed back. The stock Basys3 firmware does
// NOT implement an echo, so this returns false by default unless
// the FPGA side is extended. See docs/FPGA_INTEGRATION.md §Handshake.
bool fpga_accel_ping();
