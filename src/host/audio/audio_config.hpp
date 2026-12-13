#pragma once

// =============================================================================
// host/audio/audio_config.hpp — Host Audio Backend CLI Option Parsing
// =============================================================================
//
// Parses and validates the `--audio <spec>` host audio backend selector used by
// `prism-rv`, `MachineConfig`, and `HostAudioBackend`:
//   - `none`       — No VirtIO-snd device mounted (headless default).
//   - `auto`       — Native macOS CoreAudio (`AudioToolbox`) on Apple hosts
//                    (gracefully falling back to paced `null` on headless hosts
//                    without an audio output device), or paced `null` on Linux.
//   - `coreaudio`  — Explicit macOS CoreAudio `AudioQueue` output (fails on
//                    non-Apple platforms or when AudioQueue creation fails).
//   - `null`       — Real-time `IoEventLoop`-paced silent sink (all platforms).
//   - `wav:<path>` — Real-time `IoEventLoop`-paced sink recording a standard
//                    44-byte RIFF/WAVE PCM/IEEE-float capture file to `<path>`.
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>

#include "core/status.hpp"

namespace prism {

// Host audio backend mode selected via `--audio`.
enum class AudioBackendKind : uint8_t {
  NONE,
  AUTO,
  COREAUDIO,
  NULL_SINK,
  WAV,
};

// Parsed host audio configuration passed into `HostAudioBackend::Create()`.
struct AudioConfig {
  AudioBackendKind kind = AudioBackendKind::NONE;
  std::string wav_path;
};

// Parses `--audio <none|auto|coreaudio|null|wav:<path>>`.
Result<AudioConfig> ParseAudioOption(std::string_view spec);

// Human-readable name for logging and diagnostics.
const char* AudioBackendKindName(AudioBackendKind kind) noexcept;

}  // namespace prism
