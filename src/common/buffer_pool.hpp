#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pylibjxl {

// Thread-local scratch buffer with high-watermark reclamation to avoid memory bloat.
// Default high watermark: 8 MB.
inline constexpr size_t k_default_buffer_watermark = size_t{8} * 1024 * 1024;

class ThreadLocalBuffer {
public:
  static std::vector<uint8_t> &acquire(size_t watermark = k_default_buffer_watermark) {
    thread_local std::vector<uint8_t> buffer;
    if (buffer.capacity() > watermark) {
      std::vector<uint8_t>().swap(buffer); // Release excess capacity back to OS
    }
    buffer.clear();
    return buffer;
  }
};

} // namespace pylibjxl
