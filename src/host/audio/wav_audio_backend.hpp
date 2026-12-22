#pragma once

// =============================================================================
// host/audio/wav_audio_backend.hpp — Cross-Platform RIFF/WAVE Capture Writer
// =============================================================================
//
// Pure C++20 WAV output helper owned by `HostAudioBackend` (single-threaded on
// the `IoEventLoop` thread after `Open()` during startup). Emits a 44-byte
// RIFF/WAVE header (PCM for S16/S32, IEEE float for FLOAT_LE), appends raw
// interleaved PCM periods, and patches header byte counts on `FlushHeader()` /
// `Close()`. Zero OS or third-party headers.
// =============================================================================

#include <cstdint>
#include <fstream>
#include <span>
#include <string>

#include "host/audio/audio_backend.hpp"

namespace prism {

// Streams interleaved linear PCM periods into a standard RIFF/WAVE file.
class WavAudioWriter {
 public:
  WavAudioWriter() = default;
  ~WavAudioWriter();

  WavAudioWriter(const WavAudioWriter&) = delete;
  WavAudioWriter& operator=(const WavAudioWriter&) = delete;

  // Opens (or truncates) `path` and writes an initial 44-byte RIFF/WAVE header
  // sized for zero payload bytes using `params`. Returns `false` on I/O error.
  bool Open(const std::string& path, const AudioStreamParams& params);

  // Appends interleaved PCM bytes and marks the header dirty for the next flush.
  void WritePcm(std::span<const uint8_t> pcm_bytes);

  // Rewrites the RIFF/data byte counts if dirty and flushes buffered output.
  void FlushHeader();

  // Flushes any dirty header bytes and closes the underlying file stream.
  void Close();

  bool IsOpen() const noexcept { return file_.is_open(); }

 private:
  std::ofstream file_;
  AudioStreamParams params_{};
  uint64_t data_bytes_ = 0ULL;
  bool header_dirty_ = false;
};

}  // namespace prism
