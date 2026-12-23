// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Fuzzes JPEG transcoding (JxlEncoderAddJPEGFrame), including the
// band-streamed path: arbitrary bytes are offered as a JPEG frame with
// buffering enabled, the output is decoded, and when JPEG metadata is
// stored the reconstruction must reproduce the input bytes exactly.

#include <jxl/decode.h>
#include <jxl/encode.h>
#include <jxl/memory_manager.h>
#include <jxl/types.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tools/tracking_memory_manager.h"

namespace {

using jpegxl::tools::TrackingMemoryManager;

void CheckImpl(bool ok, const char* condition, const char* file, int line) {
  if (!ok) {
    fprintf(stderr, "Check(%s) failed at %s:%d\n", condition, file, line);
    __builtin_trap();
  }
}
#define Check(OK) CheckImpl((OK), #OK, __FILE__, __LINE__)

std::vector<uint8_t> Transcode(const uint8_t* data, size_t size,
                               bool store_metadata, int output_mode,
                               TrackingMemoryManager* tracking) {
  JxlEncoder* enc = JxlEncoderCreate(tracking->get());
  if (enc == nullptr) return {};
  struct EncoderDeleter {
    void operator()(JxlEncoder* e) const { JxlEncoderDestroy(e); }
  };
  std::unique_ptr<JxlEncoder, EncoderDeleter> enc_guard(enc);
  if (store_metadata) {
    if (JxlEncoderStoreJPEGMetadata(enc, JXL_TRUE) != JXL_ENC_SUCCESS) {
      return {};
    }
  }
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc, nullptr);
  if (frame_settings == nullptr) return {};
  if (JxlEncoderFrameSettingsSetOption(frame_settings,
                                       JXL_ENC_FRAME_SETTING_BUFFERING,
                                       2) != JXL_ENC_SUCCESS ||
      JxlEncoderFrameSettingsSetOption(frame_settings,
                                       JXL_ENC_FRAME_SETTING_OUTPUT_MODE,
                                       output_mode) != JXL_ENC_SUCCESS) {
    return {};
  }
  if (JxlEncoderAddJPEGFrame(frame_settings, data, size) != JXL_ENC_SUCCESS) {
    return {};
  }
  JxlEncoderCloseInput(enc);
  std::vector<uint8_t> out(65536);
  uint8_t* next_out = out.data();
  size_t avail_out = out.size();
  JxlEncoderStatus status = JXL_ENC_NEED_MORE_OUTPUT;
  while (status == JXL_ENC_NEED_MORE_OUTPUT) {
    status = JxlEncoderProcessOutput(enc, &next_out, &avail_out);
    if (avail_out == 0) {
      const size_t offset = next_out - out.data();
      out.resize(out.size() * 2);
      next_out = out.data() + offset;
      avail_out = out.size() - offset;
    }
  }
  if (status != JXL_ENC_SUCCESS) return {};
  out.resize(out.size() - avail_out);
  return out;
}

// Decodes the codestream; when jpeg_recon is non-null, also requests
// JPEG reconstruction into it. Returns false on decode failure.
bool Decode(const std::vector<uint8_t>& codestream, size_t jpeg_size_hint,
            std::vector<uint8_t>* jpeg_recon) {
  JxlDecoder* dec = JxlDecoderCreate(nullptr);
  if (dec == nullptr) return false;
  struct DecoderDeleter {
    void operator()(JxlDecoder* d) const { JxlDecoderDestroy(d); }
  };
  std::unique_ptr<JxlDecoder, DecoderDeleter> dec_guard(dec);
  JxlDecoderStatus status = JxlDecoderSubscribeEvents(
      dec, JXL_DEC_BASIC_INFO | JXL_DEC_FULL_IMAGE | JXL_DEC_JPEG_RECONSTRUCTION);
  if (status != JXL_DEC_SUCCESS) return false;
  JxlDecoderSetInput(dec, codestream.data(), codestream.size());
  JxlDecoderCloseInput(dec);
  JxlBasicInfo info;
  std::vector<uint8_t> pixels;
  std::vector<uint8_t> recon(jpeg_size_hint * 2 + 65536);
  bool jpeg_buffer_set = false;
  while (true) {
    status = JxlDecoderProcessInput(dec);
    if (status == JXL_DEC_ERROR) return false;
    if (status == JXL_DEC_SUCCESS) return true;
    if (status == JXL_DEC_BASIC_INFO) {
      if (JxlDecoderGetBasicInfo(dec, &info) != JXL_DEC_SUCCESS) return false;
    } else if (status == JXL_DEC_NEED_IMAGE_OUT_BUFFER) {
      size_t buffer_size = 0;
      JxlPixelFormat format{4, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
      if (JxlDecoderImageOutBufferSize(dec, &format, &buffer_size) !=
          JXL_DEC_SUCCESS) {
        return false;
      }
      pixels.resize(buffer_size);
      if (JxlDecoderSetImageOutBuffer(dec, &format, pixels.data(),
                                      pixels.size()) != JXL_DEC_SUCCESS) {
        return false;
      }
    } else if (status == JXL_DEC_JPEG_NEED_MORE_OUTPUT) {
      const size_t remaining = JxlDecoderReleaseJPEGBuffer(dec);
      const size_t written = recon.size() - remaining;
      recon.resize(recon.size() * 2);
      if (JxlDecoderSetJPEGBuffer(dec, recon.data() + written,
                                  recon.size() - written) != JXL_DEC_SUCCESS) {
        return false;
      }
    } else if (status == JXL_DEC_JPEG_RECONSTRUCTION) {
      if (jpeg_recon == nullptr) return false;
      if (JxlDecoderSetJPEGBuffer(dec, recon.data(), recon.size()) !=
          JXL_DEC_SUCCESS) {
        return false;
      }
      jpeg_buffer_set = true;
    } else if (status == JXL_DEC_FULL_IMAGE) {
      if (jpeg_recon != nullptr && jpeg_buffer_set) {
        const size_t remaining = JxlDecoderReleaseJPEGBuffer(dec);
        recon.resize(recon.size() - remaining);
        *jpeg_recon = recon;
        jpeg_buffer_set = false;
      }
    } else if (status == JXL_DEC_NEED_MORE_INPUT) {
      return false;
    }
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 4) return 0;
  TrackingMemoryManager tracking(/*cap=*/256 << 20);
  const bool store_metadata = (data[0] & 1) != 0;
  const int output_mode = static_cast<int>(data[1] % 3);
  const std::vector<uint8_t> codestream =
      Transcode(data, size, store_metadata, output_mode, &tracking);
  if (codestream.empty()) return 0;
  std::vector<uint8_t> recon;
  const bool decoded =
      Decode(codestream, size, store_metadata ? &recon : nullptr);
  Check(decoded);
  if (store_metadata) {
    // Lossless transcoding must reconstruct the input JPEG exactly.
    Check(recon.size() == size);
    Check(std::memcmp(recon.data(), data, size) == 0);
  }
  return 0;
}
