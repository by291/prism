// =============================================================================
// host/audio/audio_config.cpp — Host Audio Backend CLI Option Parsing Implementation
// =============================================================================

#include "host/audio/audio_config.hpp"

#include <string>

namespace prism {

Result<AudioConfig> ParseAudioOption(std::string_view spec) {
  if (spec.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "--audio value must not be empty");
  }

  AudioConfig cfg;

  if (spec == "none") {
    cfg.kind = AudioBackendKind::NONE;
    return cfg;
  }

  if (spec == "auto") {
    cfg.kind = AudioBackendKind::AUTO;
    return cfg;
  }

  if (spec == "coreaudio") {
    cfg.kind = AudioBackendKind::COREAUDIO;
    return cfg;
  }

  if (spec == "null") {
    cfg.kind = AudioBackendKind::NULL_SINK;
    return cfg;
  }

  constexpr std::string_view kWavPrefix = "wav:";
  if (spec.starts_with(kWavPrefix)) {
    const std::string_view path = spec.substr(kWavPrefix.size());
    if (path.empty()) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "--audio wav:<path> requires a non-empty file path");
    }
    cfg.kind = AudioBackendKind::WAV;
    cfg.wav_path = std::string(path);
    return cfg;
  }

  return Status::Error(ErrorCode::INVALID_ARGUMENT,
                       "Unknown --audio backend '" + std::string(spec) +
                           "' (expected 'none', 'auto', 'coreaudio', 'null', or 'wav:<path>')");
}

const char* AudioBackendKindName(AudioBackendKind kind) noexcept {
  switch (kind) {
    case AudioBackendKind::NONE:
      return "none";
    case AudioBackendKind::AUTO:
      return "auto";
    case AudioBackendKind::COREAUDIO:
      return "coreaudio";
    case AudioBackendKind::NULL_SINK:
      return "null";
    case AudioBackendKind::WAV:
      return "wav";
  }
  return "unknown";
}

}  // namespace prism
