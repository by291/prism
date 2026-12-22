// =============================================================================
// host/audio/wav_audio_backend.cpp — Cross-Platform RIFF/WAVE Capture Writer
// =============================================================================

#include "host/audio/wav_audio_backend.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace prism {
namespace {

// Encodes a standard 44-byte RIFF/WAVE header for linear PCM or IEEE float.
std::array<uint8_t, 44> BuildWavHeader(const AudioStreamParams& params, uint64_t data_bytes) {
  std::array<uint8_t, 44> hdr{};

  auto put_u16 = [&hdr](size_t off, uint16_t val) {
    hdr[off] = static_cast<uint8_t>(val & 0xFFU);
    hdr[off + 1U] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
  };
  auto put_u32 = [&hdr](size_t off, uint32_t val) {
    hdr[off] = static_cast<uint8_t>(val & 0xFFU);
    hdr[off + 1U] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
    hdr[off + 2U] = static_cast<uint8_t>((val >> 16U) & 0xFFU);
    hdr[off + 3U] = static_cast<uint8_t>((val >> 24U) & 0xFFU);
  };

  constexpr uint64_t kMaxWavDataBytes =
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 36ULL;
  const uint32_t clamped_data = static_cast<uint32_t>(std::min(data_bytes, kMaxWavDataBytes));
  const uint32_t riff_size = 36U + clamped_data;

  const uint16_t audio_format = (params.format == AudioSampleFormat::FLOAT_LE) ? 3U : 1U;
  const uint16_t channels = static_cast<uint16_t>(params.channels);
  const uint32_t sample_rate = params.sample_rate;
  const uint16_t bits_per_sample = static_cast<uint16_t>(params.BytesPerSample() * 8U);
  const uint16_t block_align = static_cast<uint16_t>(params.BytesPerFrame());
  const uint32_t byte_rate = params.BytesPerSecond();

  std::memcpy(hdr.data() + 0U, "RIFF", 4U);
  put_u32(4U, riff_size);
  std::memcpy(hdr.data() + 8U, "WAVE", 4U);
  std::memcpy(hdr.data() + 12U, "fmt ", 4U);
  put_u32(16U, 16U);
  put_u16(20U, audio_format);
  put_u16(22U, channels);
  put_u32(24U, sample_rate);
  put_u32(28U, byte_rate);
  put_u16(32U, block_align);
  put_u16(34U, bits_per_sample);
  std::memcpy(hdr.data() + 36U, "data", 4U);
  put_u32(40U, clamped_data);

  return hdr;
}

}  // namespace

WavAudioWriter::~WavAudioWriter() {
  Close();
}

bool WavAudioWriter::Open(const std::string& path, const AudioStreamParams& params) {
  if (file_.is_open()) {
    file_.close();
  }

  file_.open(path, std::ios::binary | std::ios::out | std::ios::trunc);
  if (!file_.is_open()) {
    return false;
  }

  const auto hdr = BuildWavHeader(params, 0ULL);
  file_.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  file_.flush();
  if (!file_.good()) {
    file_.close();
    data_bytes_ = 0ULL;
    header_dirty_ = false;
    return false;
  }

  params_ = params;
  data_bytes_ = 0ULL;
  header_dirty_ = false;
  return true;
}

void WavAudioWriter::WritePcm(std::span<const uint8_t> pcm_bytes) {
  if (!file_.is_open() || pcm_bytes.empty()) {
    return;
  }

  file_.write(reinterpret_cast<const char*>(pcm_bytes.data()),
              static_cast<std::streamsize>(pcm_bytes.size()));
  if (file_.good()) {
    data_bytes_ += static_cast<uint64_t>(pcm_bytes.size());
    header_dirty_ = true;
  }
}

void WavAudioWriter::FlushHeader() {
  if (!file_.is_open()) {
    return;
  }

  if (header_dirty_) {
    const auto hdr = BuildWavHeader(params_, data_bytes_);
    file_.seekp(0, std::ios::beg);
    file_.write(reinterpret_cast<const char*>(hdr.data()),
                static_cast<std::streamsize>(hdr.size()));
    file_.seekp(0, std::ios::end);
    header_dirty_ = false;
  }
  file_.flush();
}

void WavAudioWriter::Close() {
  if (!file_.is_open()) {
    return;
  }

  FlushHeader();
  file_.close();
  data_bytes_ = 0ULL;
  header_dirty_ = false;
}

}  // namespace prism
