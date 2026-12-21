// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/cms.h>
#include <jxl/cms_interface.h>
#include <jxl/codestream_header.h>
#include <jxl/color_encoding.h>
#include <jxl/decode.h>
#include <jxl/decode_cxx.h>
#include <jxl/encode.h>
#include <jxl/encode_cxx.h>
#include <jxl/memory_manager.h>
#include <jxl/types.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <ostream>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lib/extras/dec/color_hints.h"
#include "lib/extras/dec/decode.h"
#include "lib/extras/dec/jxl.h"
#include "lib/extras/metrics.h"
#include "lib/extras/enc/jpg.h"
#include "lib/extras/packed_image.h"
#include "lib/jxl/base/byte_order.h"
#include "lib/jxl/base/c_callback_support.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/override.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/common.h"  // JXL_HIGH_PRECISION
#include "lib/jxl/enc_frame.h"
#include "lib/jxl/enc_params.h"
#include "lib/jxl/encode_internal.h"
#include "lib/jxl/jpeg/enc_jpeg_data_reader.h"
#include "lib/jxl/jpeg/jpeg_data.h"
#include "lib/jxl/modular/options.h"
#include "lib/jxl/test_image.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace {
bool SameDecodedPixels(const std::vector<uint8_t>& compressed0,
                       const std::vector<uint8_t>& compressed1) {
  jxl::extras::JXLDecompressParams dparams;
  dparams.accepted_formats = {
      {3, JXL_TYPE_UINT16, JXL_LITTLE_ENDIAN, 0},
      {4, JXL_TYPE_UINT16, JXL_LITTLE_ENDIAN, 0},
  };
  jxl::extras::PackedPixelFile ppf0;
  EXPECT_TRUE(DecodeImageJXL(compressed0.data(), compressed0.size(), dparams,
                             nullptr, &ppf0, nullptr));
  jxl::extras::PackedPixelFile ppf1;
  EXPECT_TRUE(DecodeImageJXL(compressed1.data(), compressed1.size(), dparams,
                             nullptr, &ppf1, nullptr));
  return jxl::test::SamePixels(ppf0, ppf1);
}
}  // namespace

TEST(EncodeTest, AddFrameAfterCloseInputTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());

  JxlEncoderCloseInput(enc.get());

  size_t xsize = 64;
  size_t ysize = 64;
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);

  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  basic_info.xsize = xsize;
  basic_info.ysize = ysize;
  basic_info.uses_original_profile = JXL_FALSE;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  JxlColorEncoding color_encoding;
  JXL_BOOL is_gray = TO_JXL_BOOL(pixel_format.num_channels < 3);
  JxlColorEncodingSetToSRGB(&color_encoding, is_gray);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  EXPECT_EQ(JXL_ENC_ERROR,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
}

TEST(EncodeTest, AddJPEGAfterCloseTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());

  JxlEncoderCloseInput(enc.get());

  const std::string jpeg_path = "jxl/flower/flower.png.im_q85_420.jpg";
  const std::vector<uint8_t> orig = jxl::test::ReadTestData(jpeg_path);

  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);

  EXPECT_EQ(JXL_ENC_ERROR,
            JxlEncoderAddJPEGFrame(frame_settings, orig.data(), orig.size()));
}

TEST(EncodeTest, AddFrameBeforeBasicInfoTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());

  size_t xsize = 64;
  size_t ysize = 64;
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);

  JxlColorEncoding color_encoding;
  JXL_BOOL is_gray = TO_JXL_BOOL(pixel_format.num_channels < 3);
  JxlColorEncodingSetToSRGB(&color_encoding, is_gray);
  EXPECT_EQ(JXL_ENC_ERROR,
            JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  EXPECT_EQ(JXL_ENC_ERROR,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
}

TEST(EncodeTest, DefaultAllocTest) {
  JxlEncoder* enc = JxlEncoderCreate(nullptr);
  EXPECT_NE(nullptr, enc);
  JxlEncoderDestroy(enc);
}

TEST(EncodeTest, CustomAllocTest) {
  struct CalledCounters {
    int allocs = 0;
    int frees = 0;
  } counters;

  JxlMemoryManager mm;
  mm.opaque = &counters;
  mm.alloc = [](void* opaque, size_t size) {
    reinterpret_cast<CalledCounters*>(opaque)->allocs++;
    return malloc(size);
  };
  mm.free = [](void* opaque, void* address) {
    reinterpret_cast<CalledCounters*>(opaque)->frees++;
    free(address);
  };

  {
    JxlEncoderPtr enc = JxlEncoderMake(&mm);
    EXPECT_NE(nullptr, enc.get());
    EXPECT_LE(1, counters.allocs);
    EXPECT_EQ(0, counters.frees);
  }
  EXPECT_LE(1, counters.frees);
}

TEST(EncodeTest, DefaultParallelRunnerTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetParallelRunner(enc.get(), nullptr, nullptr));
}

void VerifyFrameEncoding(size_t xsize, size_t ysize, JxlEncoder* enc,
                         const JxlEncoderFrameSettings* frame_settings,
                         size_t max_compressed_size,
                         bool lossy_use_original_profile) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);

  auto input_io = jxl::test::SomeTestImageToCodecInOut(pixels, 4, xsize, ysize);

  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  basic_info.xsize = xsize;
  basic_info.ysize = ysize;
  if (frame_settings->values.lossless || lossy_use_original_profile) {
    basic_info.uses_original_profile = JXL_TRUE;
  } else {
    basic_info.uses_original_profile = JXL_FALSE;
  }
  // 16-bit alpha means this requires level 10
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc, 10));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc, &basic_info));
  JxlColorEncoding color_encoding;
  JxlColorEncodingSetToSRGB(&color_encoding, JXL_TRUE);
  EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetColorEncoding(enc, &color_encoding));
  JxlColorEncodingSetToSRGB(&color_encoding, JXL_FALSE);
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetColorEncoding(enc, &color_encoding));
  pixel_format.num_channels = 1;
  EXPECT_EQ(JXL_ENC_ERROR,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
  pixel_format.num_channels = 4;
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
  JxlEncoderCloseInput(enc);

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());
  JxlEncoderStatus process_result = JXL_ENC_NEED_MORE_OUTPUT;
  while (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
    process_result = JxlEncoderProcessOutput(enc, &next_out, &avail_out);
    if (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
      size_t offset = next_out - compressed.data();
      compressed.resize(compressed.size() * 2);
      next_out = compressed.data() + offset;
      avail_out = compressed.size() - offset;
    }
  }
  compressed.resize(next_out - compressed.data());
  EXPECT_LE(compressed.size(), max_compressed_size);
  EXPECT_EQ(JXL_ENC_SUCCESS, process_result);

  auto decoded_io = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  jxl::extras::JXLDecompressParams dparams;
  EXPECT_TRUE(jxl::test::DecodeFile(
      dparams, jxl::Bytes(compressed.data(), compressed.size()),
      decoded_io.get()));

  static constexpr double kMaxButteraugli =
#if JXL_HIGH_PRECISION
      3.2;
#else
      8.7;
#endif
  EXPECT_LE(ComputeDistance2(input_io->Main(), decoded_io->Main(),
                             *JxlGetDefaultCms()),
            kMaxButteraugli);
}

void VerifyFrameEncoding(JxlEncoder* enc,
                         const JxlEncoderFrameSettings* frame_settings) {
  VerifyFrameEncoding(63, 129, enc, frame_settings, 27000,
                      /*lossy_use_original_profile=*/false);
}

TEST(EncodeTest, FrameEncodingTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  VerifyFrameEncoding(enc.get(), frame_settings);
}

TEST(EncodeTest, EncoderResetTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  VerifyFrameEncoding(50, 200, enc.get(), frame_settings, 4599, false);
  // Encoder should become reusable for a new image from scratch after using
  // reset.
  JxlEncoderReset(enc.get());
  frame_settings = JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  VerifyFrameEncoding(157, 77, enc.get(), frame_settings, 2300, false);
}

TEST(EncodeTest, CmsTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());
  bool cms_called = false;
  JxlCmsInterface cms = *JxlGetDefaultCms();
  struct InitData {
    void* original_init_data;
    jpegxl_cms_init_func original_init;
    bool* cms_called;
  };
  InitData init_data = {/*original_init_data=*/cms.init_data,
                        /*original_init=*/cms.init,
                        /*cms_called=*/&cms_called};
  cms.init_data = &init_data;
  cms.init = +[](void* raw_init_data, size_t num_threads,
                 size_t pixels_per_thread, const JxlColorProfile* input_profile,
                 const JxlColorProfile* output_profile,
                 float intensity_target) {
    const InitData* init_data = static_cast<const InitData*>(raw_init_data);
    *init_data->cms_called = true;
    return init_data->original_init(init_data->original_init_data, num_threads,
                                    pixels_per_thread, input_profile,
                                    output_profile, intensity_target);
  };
  JxlEncoderSetCms(enc.get(), cms);
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  JxlEncoderSetFrameLossless(frame_settings, JXL_FALSE);
  ASSERT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderFrameSettingsSetOption(frame_settings,
                                             JXL_ENC_FRAME_SETTING_EFFORT, 8));
  VerifyFrameEncoding(enc.get(), frame_settings);
  EXPECT_TRUE(cms_called);
}

TEST(EncodeTest, FrameSettingsTest) {
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_EFFORT, 5));
    VerifyFrameEncoding(enc.get(), frame_settings);
    EXPECT_EQ(jxl::SpeedTier::kHare, enc->last_used_cparams.speed_tier);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    const size_t nb_options = 23;
    const JxlEncoderFrameSettingId options[nb_options] = {
        JXL_ENC_FRAME_SETTING_EFFORT,
        JXL_ENC_FRAME_SETTING_BROTLI_EFFORT,
        JXL_ENC_FRAME_SETTING_DECODING_SPEED,
        JXL_ENC_FRAME_SETTING_RESAMPLING,
        JXL_ENC_FRAME_SETTING_EXTRA_CHANNEL_RESAMPLING,
        JXL_ENC_FRAME_SETTING_ALREADY_DOWNSAMPLED,
        JXL_ENC_FRAME_SETTING_EPF,
        JXL_ENC_FRAME_SETTING_GROUP_ORDER_CENTER_X,
        JXL_ENC_FRAME_SETTING_GROUP_ORDER_CENTER_Y,
        JXL_ENC_FRAME_SETTING_PROGRESSIVE_DC,
        JXL_ENC_FRAME_SETTING_PALETTE_COLORS,
        JXL_ENC_FRAME_SETTING_COLOR_TRANSFORM,
        JXL_ENC_FRAME_SETTING_MODULAR_COLOR_SPACE,
        JXL_ENC_FRAME_SETTING_MODULAR_GROUP_SIZE,
        JXL_ENC_FRAME_SETTING_MODULAR_PREDICTOR,
        JXL_ENC_FRAME_SETTING_MODULAR_NB_PREV_CHANNELS,
        JXL_ENC_FRAME_SETTING_JPEG_RECON_CFL,
        JXL_ENC_FRAME_INDEX_BOX,
        JXL_ENC_FRAME_SETTING_JPEG_COMPRESS_BOXES,
        JXL_ENC_FRAME_SETTING_BUFFERING,
        JXL_ENC_FRAME_SETTING_JPEG_KEEP_EXIF,
        JXL_ENC_FRAME_SETTING_JPEG_KEEP_XMP,
        JXL_ENC_FRAME_SETTING_JPEG_KEEP_JUMBF};
    const int too_low[nb_options] = {0,  -2, -2, 3,  -2, -2, -2, -2,
                                     -2, -2, -2, -2, -2, -2, -2, -2,
                                     -2, -1, -2, -2, -2, -2, -2};
    const int too_high[nb_options] = {11, 12, 5,     16, 6,  2, 4,  -3,
                                      -3, 3,  70914, 3,  42, 4, 16, 12,
                                      2,  2,  2,     4,  2,  2, 2};
    const int in_range[nb_options] = {5,  5, 3,  1,  1,  1,  3,  -1,
                                      0,  1, -1, -1, 3,  2,  15, -1,
                                      -1, 1, 0,  0,  -1, -1, -1};
    for (size_t i = 0; i < nb_options; i++) {
      // Lower than currently supported values
      EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderFrameSettingsSetOption(
                                   frame_settings, options[i], too_low[i]));
      // Higher than currently supported values
      EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderFrameSettingsSetOption(
                                   frame_settings, options[i], too_high[i]));
      // Using SetFloatOption on integer options
      EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderFrameSettingsSetFloatOption(
                                   frame_settings, options[i], 1.0f));
      // Within range of the currently supported values
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFrameSettingsSetOption(
                                     frame_settings, options[i], in_range[i]));
    }
    // Effort 11 should only work when expert options are allowed
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_EFFORT, 11));
    JxlEncoderAllowExpertOptions(enc.get());
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_EFFORT, 11));

    // Non-existing option
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_FILL_ENUM, 0));
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_FILL_ENUM, 0.f));

    // Float options
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_PHOTON_NOISE, -1.0f));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_PHOTON_NOISE, 100.0f));
    EXPECT_EQ(
        JXL_ENC_ERROR,
        JxlEncoderFrameSettingsSetFloatOption(
            frame_settings,
            JXL_ENC_FRAME_SETTING_MODULAR_MA_TREE_LEARNING_PERCENT, 101.0f));
    EXPECT_EQ(
        JXL_ENC_ERROR,
        JxlEncoderFrameSettingsSetFloatOption(
            frame_settings,
            JXL_ENC_FRAME_SETTING_MODULAR_MA_TREE_LEARNING_PERCENT, -2.0f));
    EXPECT_EQ(
        JXL_ENC_SUCCESS,
        JxlEncoderFrameSettingsSetFloatOption(
            frame_settings,
            JXL_ENC_FRAME_SETTING_MODULAR_MA_TREE_LEARNING_PERCENT, -1.0f));
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GLOBAL_PERCENT, 101.0f));
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GLOBAL_PERCENT, -2.0f));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GLOBAL_PERCENT, -1.0f));
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GROUP_PERCENT, 101.0f));
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GROUP_PERCENT, -2.0f));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GROUP_PERCENT, -1.0f));
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GROUP_PERCENT, 50.0f));
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_PHOTON_NOISE, 50.0f));

    VerifyFrameEncoding(63, 129, enc.get(), frame_settings, 3700, false);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetFrameLossless(frame_settings, JXL_TRUE));
    VerifyFrameEncoding(63, 129, enc.get(), frame_settings, 3600, false);
    EXPECT_EQ(true, enc->last_used_cparams.IsLossless());
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameDistance(frame_settings, 0.5));
    VerifyFrameEncoding(63, 129, enc.get(), frame_settings, 3200, false);
    EXPECT_EQ(0.5, enc->last_used_cparams.butteraugli_distance);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    // Disallowed negative distance
    EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetFrameDistance(frame_settings, -1));
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_DECODING_SPEED, 2));
    VerifyFrameEncoding(enc.get(), frame_settings);
    EXPECT_EQ(2u, enc->last_used_cparams.decoding_speed_tier);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_GROUP_ORDER, 100));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_GROUP_ORDER, 1));
    EXPECT_EQ(
        JXL_ENC_SUCCESS,
        JxlEncoderFrameSettingsSetOption(
            frame_settings, JXL_ENC_FRAME_SETTING_GROUP_ORDER_CENTER_X, 5));
    VerifyFrameEncoding(enc.get(), frame_settings);
    EXPECT_EQ(true, enc->last_used_cparams.centerfirst);
    EXPECT_EQ(5u, enc->last_used_cparams.center_x);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_RESPONSIVE, 0));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_PROGRESSIVE_AC, 1));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_QPROGRESSIVE_AC, -1));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_PROGRESSIVE_DC, 2));
    VerifyFrameEncoding(63, 129, enc.get(), frame_settings, 3430,
                        /*lossy_use_original_profile=*/false);
    EXPECT_EQ(false, enc->last_used_cparams.responsive);
    EXPECT_EQ(jxl::Override::kOn, enc->last_used_cparams.progressive_mode);
    EXPECT_EQ(2, enc->last_used_cparams.progressive_dc);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(
        JXL_ENC_SUCCESS,
        JxlEncoderFrameSettingsSetFloatOption(
            frame_settings, JXL_ENC_FRAME_SETTING_PHOTON_NOISE, 1777.777));
    VerifyFrameEncoding(enc.get(), frame_settings);
    EXPECT_NEAR(1777.777f, enc->last_used_cparams.photon_noise_iso, 1E-4);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GLOBAL_PERCENT, 55.0f));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetFloatOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GROUP_PERCENT, 25.0f));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_PALETTE_COLORS, 70000));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_LOSSY_PALETTE, 1));
    VerifyFrameEncoding(enc.get(), frame_settings);
    EXPECT_NEAR(55.0f,
                enc->last_used_cparams.channel_colors_pre_transform_percent,
                1E-6);
    EXPECT_NEAR(25.0f, enc->last_used_cparams.channel_colors_percent, 1E-6);
    EXPECT_EQ(70000, enc->last_used_cparams.palette_colors);
    EXPECT_EQ(true, enc->last_used_cparams.lossy_palette);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(
        JXL_ENC_SUCCESS,
        JxlEncoderFrameSettingsSetOption(
            frame_settings, JXL_ENC_FRAME_SETTING_MODULAR_COLOR_SPACE, 30));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_MODULAR_GROUP_SIZE, 2));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_MODULAR_PREDICTOR, 14));
    EXPECT_EQ(
        JXL_ENC_SUCCESS,
        JxlEncoderFrameSettingsSetFloatOption(
            frame_settings,
            JXL_ENC_FRAME_SETTING_MODULAR_MA_TREE_LEARNING_PERCENT, 77.0f));
    EXPECT_EQ(
        JXL_ENC_SUCCESS,
        JxlEncoderFrameSettingsSetOption(
            frame_settings, JXL_ENC_FRAME_SETTING_MODULAR_NB_PREV_CHANNELS, 7));
    VerifyFrameEncoding(enc.get(), frame_settings);
    EXPECT_EQ(30, enc->last_used_cparams.colorspace);
    EXPECT_EQ(2, enc->last_used_cparams.modular_group_size_shift);
    EXPECT_EQ(jxl::Predictor::Best, enc->last_used_cparams.options.predictor);
    EXPECT_NEAR(0.77f, enc->last_used_cparams.options.nb_repeats, 1E-6);
    EXPECT_EQ(7, enc->last_used_cparams.options.max_properties);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_JPEG_RECON_CFL, 0));
    VerifyFrameEncoding(enc.get(), frame_settings);
    EXPECT_EQ(false, enc->last_used_cparams.force_cfl_jpeg_recompression);
  }

  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_JPEG_RECON_CFL, 1));
    VerifyFrameEncoding(enc.get(), frame_settings);
    EXPECT_EQ(true, enc->last_used_cparams.force_cfl_jpeg_recompression);
  }
}

TEST(EncodeTest, LossyEncoderUseOriginalProfileTest) {
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    VerifyFrameEncoding(63, 129, enc.get(), frame_settings, 7897, true);
  }
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_PROGRESSIVE_DC, 2));
    VerifyFrameEncoding(63, 129, enc.get(), frame_settings, 8310, true);
  }
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    ASSERT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_EFFORT, 8));
    VerifyFrameEncoding(63, 129, enc.get(), frame_settings, 7228, true);
  }
}

namespace {
// Returns a copy of buf from offset to offset+size, or a new zeroed vector if
// the result would have been out of bounds taking integer overflow into
// account.
std::vector<uint8_t> SliceSpan(const jxl::Span<const uint8_t>& buf,
                               size_t offset, size_t size) {
  if (offset + size >= buf.size()) {
    return std::vector<uint8_t>(size, 0);
  }
  if (offset + size < offset) {
    return std::vector<uint8_t>(size, 0);
  }
  return std::vector<uint8_t>(buf.data() + offset, buf.data() + offset + size);
}

struct Box {
  // The type of the box.
  // If "uuid", use extended_type instead
  char type[4] = {0, 0, 0, 0};

  // The extended_type is only used when type == "uuid".
  // Extended types are not used in JXL. However, the box format itself
  // supports this so they are handled correctly.
  char extended_type[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  // Box data.
  jxl::Span<const uint8_t> data = jxl::Bytes(nullptr, 0);

  // If the size is not given, the datasize extends to the end of the file.
  // If this field is false, the size field is not encoded when the box is
  // serialized.
  bool data_size_given = true;

  // If successful, returns true and sets `in` to be the rest data (if any).
  // If `in` contains a box with a size larger than `in.size()`, will not
  // modify `in`, and will return true but the data `Span<uint8_t>` will
  // remain set to nullptr.
  // If unsuccessful, returns error and doesn't modify `in`.
  jxl::Status Decode(jxl::Span<const uint8_t>* in) {
    // Total box_size including this header itself.
    uint64_t box_size = LoadBE32(SliceSpan(*in, 0, 4).data());
    size_t pos = 4;

    memcpy(type, SliceSpan(*in, pos, 4).data(), 4);
    pos += 4;

    if (box_size == 1) {
      // If the size is 1, it indicates extended size read from 64-bit integer.
      box_size = LoadBE64(SliceSpan(*in, pos, 8).data());
      pos += 8;
    }

    if (!memcmp("uuid", type, 4)) {
      memcpy(extended_type, SliceSpan(*in, pos, 16).data(), 16);
      pos += 16;
    }

    // This is the end of the box header, the box data begins here. Handle
    // the data size now.
    const size_t header_size = pos;

    if (box_size != 0) {
      if (box_size < header_size) {
        return JXL_FAILURE("Invalid box size");
      }
      if (box_size > in->size()) {
        // The box is fine, but the input is too short.
        return true;
      }
      data_size_given = true;
      data = jxl::Bytes(in->data() + header_size, box_size - header_size);
    } else {
      data_size_given = false;
      data = jxl::Bytes(in->data() + header_size, in->size() - header_size);
    }

    *in = jxl::Bytes(in->data() + header_size + data.size(),
                     in->size() - header_size - data.size());
    return true;
  }
};

struct Container {
  std::vector<Box> boxes;

  // If successful, returns true and sets `in` to be the rest data (if any).
  // If unsuccessful, returns error and doesn't modify `in`.
  jxl::Status Decode(jxl::Span<const uint8_t>* in) {
    boxes.clear();

    Box signature_box;
    JXL_RETURN_IF_ERROR(signature_box.Decode(in));
    if (memcmp("JXL ", signature_box.type, 4) != 0) {
      return JXL_FAILURE("Invalid magic signature");
    }
    if (signature_box.data.size() != 4)
      return JXL_FAILURE("Invalid magic signature");
    if (signature_box.data[0] != 0xd || signature_box.data[1] != 0xa ||
        signature_box.data[2] != 0x87 || signature_box.data[3] != 0xa) {
      return JXL_FAILURE("Invalid magic signature");
    }

    Box ftyp_box;
    JXL_RETURN_IF_ERROR(ftyp_box.Decode(in));
    if (memcmp("ftyp", ftyp_box.type, 4) != 0) {
      return JXL_FAILURE("Invalid ftyp");
    }
    if (ftyp_box.data.size() != 12) return JXL_FAILURE("Invalid ftyp");
    const char* expected = "jxl \0\0\0\0jxl ";
    if (memcmp(expected, ftyp_box.data.data(), 12) != 0)
      return JXL_FAILURE("Invalid ftyp");

    while (!in->empty()) {
      Box box = {};
      JXL_RETURN_IF_ERROR(box.Decode(in));
      if (box.data.data() == nullptr) {
        // The decoding encountered a box, but not enough data yet.
        return true;
      }
      boxes.emplace_back(box);
    }

    return true;
  }
};

}  // namespace

TEST(EncodeTest, SingleFrameBoundedJXLCTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderUseContainer(enc.get(), true));
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);

  size_t xsize = 71;
  size_t ysize = 23;
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);

  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  basic_info.xsize = xsize;
  basic_info.ysize = ysize;
  basic_info.uses_original_profile = JXL_FALSE;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  JxlColorEncoding color_encoding;
  JxlColorEncodingSetToSRGB(&color_encoding,
                            /*is_gray=*/JXL_FALSE);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
  JxlEncoderCloseInput(enc.get());

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());
  JxlEncoderStatus process_result = JXL_ENC_NEED_MORE_OUTPUT;
  while (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
    process_result = JxlEncoderProcessOutput(enc.get(), &next_out, &avail_out);
    if (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
      size_t offset = next_out - compressed.data();
      compressed.resize(compressed.size() * 2);
      next_out = compressed.data() + offset;
      avail_out = compressed.size() - offset;
    }
  }
  compressed.resize(next_out - compressed.data());
  EXPECT_EQ(JXL_ENC_SUCCESS, process_result);

  Container container = {};
  jxl::Span<const uint8_t> encoded_span =
      jxl::Bytes(compressed.data(), compressed.size());
  EXPECT_TRUE(container.Decode(&encoded_span));
  EXPECT_EQ(0u, encoded_span.size());
  bool found_jxlc = false;
  bool found_jxlp = false;
  // The encoder is allowed to either emit a jxlc or one or more jxlp.
  for (const auto& box : container.boxes) {
    if (memcmp("jxlc", box.type, 4) == 0) {
      EXPECT_EQ(false, found_jxlc);  // Max 1 jxlc
      EXPECT_EQ(false, found_jxlp);  // Can't mix jxlc and jxlp
      found_jxlc = true;
    }
    if (memcmp("jxlp", box.type, 4) == 0) {
      EXPECT_EQ(false, found_jxlc);  // Can't mix jxlc and jxlp
      found_jxlp = true;
    }
    // The encoder shouldn't create an unbounded box in this case, with the
    // single frame it knows the full size in time, so can help make decoding
    // more efficient by giving the full box size of the final box.
    EXPECT_EQ(true, box.data_size_given);
  }
  EXPECT_EQ(true, found_jxlc || found_jxlp);
}

TEST(EncodeTest, CodestreamLevelTest) {
  size_t xsize = 64;
  size_t ysize = 64;
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);

  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  basic_info.xsize = xsize;
  basic_info.ysize = ysize;
  basic_info.uses_original_profile = JXL_FALSE;

  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);

  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  JxlColorEncoding color_encoding;
  JXL_BOOL is_gray = TO_JXL_BOOL(pixel_format.num_channels < 3);
  JxlColorEncodingSetToSRGB(&color_encoding, is_gray);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
  JxlEncoderCloseInput(enc.get());

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());
  JxlEncoderStatus process_result = JXL_ENC_NEED_MORE_OUTPUT;
  while (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
    process_result = JxlEncoderProcessOutput(enc.get(), &next_out, &avail_out);
    if (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
      size_t offset = next_out - compressed.data();
      compressed.resize(compressed.size() * 2);
      next_out = compressed.data() + offset;
      avail_out = compressed.size() - offset;
    }
  }
  compressed.resize(next_out - compressed.data());
  EXPECT_EQ(JXL_ENC_SUCCESS, process_result);

  Container container = {};
  jxl::Span<const uint8_t> encoded_span =
      jxl::Bytes(compressed.data(), compressed.size());
  EXPECT_TRUE(container.Decode(&encoded_span));
  EXPECT_EQ(0u, encoded_span.size());
  EXPECT_EQ(0, memcmp("jxll", container.boxes[0].type, 4));
}

TEST(EncodeTest, CodestreamLevelVerificationTest) {
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT8, JXL_BIG_ENDIAN, 0};

  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  basic_info.xsize = 64;
  basic_info.ysize = 64;
  basic_info.uses_original_profile = JXL_FALSE;

  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));

  EXPECT_EQ(5, JxlEncoderGetRequiredCodestreamLevel(enc.get()));

  // Set an image dimension that is too large for level 5, but fits in level 10

  basic_info.xsize = 1ull << 30ull;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 5));
  EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  EXPECT_EQ(10, JxlEncoderGetRequiredCodestreamLevel(enc.get()));

  // Set an image dimension that is too large even for level 10

  basic_info.xsize = 1ull << 31ull;
  EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
}

JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGReconstructionTest) {
  const std::string jpeg_path = "jxl/flower/flower.png.im_q85_420.jpg";
  const std::vector<uint8_t> orig = jxl::test::ReadTestData(jpeg_path);

  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);

  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderStoreJPEGMetadata(enc.get(), JXL_TRUE));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddJPEGFrame(frame_settings, orig.data(), orig.size()));
  JxlEncoderCloseInput(enc.get());

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());
  JxlEncoderStatus process_result = JXL_ENC_NEED_MORE_OUTPUT;
  while (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
    process_result = JxlEncoderProcessOutput(enc.get(), &next_out, &avail_out);
    if (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
      size_t offset = next_out - compressed.data();
      compressed.resize(compressed.size() * 2);
      next_out = compressed.data() + offset;
      avail_out = compressed.size() - offset;
    }
  }
  compressed.resize(next_out - compressed.data());
  EXPECT_EQ(JXL_ENC_SUCCESS, process_result);

  jxl::extras::JXLDecompressParams dparams;
  jxl::test::DefaultAcceptedFormats(dparams);
  std::vector<uint8_t> decoded_jpeg_bytes;
  jxl::extras::PackedPixelFile ppf;
  EXPECT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), dparams,
                             nullptr, &ppf, &decoded_jpeg_bytes));

  EXPECT_EQ(decoded_jpeg_bytes.size(), orig.size());
  EXPECT_EQ(0, memcmp(decoded_jpeg_bytes.data(), orig.data(), orig.size()));
}

JXL_TRANSCODE_JPEG_TEST(EncodeTest, ProgressiveJPEGReconstructionTest) {
  const std::string jpeg_path = "jxl/flower/flower.png.im_q85_420.jpg";
  const std::vector<uint8_t> orig = jxl::test::ReadTestData(jpeg_path);

  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);

  frame_settings->values.cparams.progressive_mode = jxl::Override::kOn;

  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderStoreJPEGMetadata(enc.get(), JXL_TRUE));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddJPEGFrame(frame_settings, orig.data(), orig.size()));
  JxlEncoderCloseInput(enc.get());

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());
  JxlEncoderStatus process_result = JXL_ENC_NEED_MORE_OUTPUT;
  while (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
    process_result = JxlEncoderProcessOutput(enc.get(), &next_out, &avail_out);
    if (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
      size_t offset = next_out - compressed.data();
      compressed.resize(compressed.size() * 2);
      next_out = compressed.data() + offset;
      avail_out = compressed.size() - offset;
    }
  }
  compressed.resize(next_out - compressed.data());
  EXPECT_EQ(JXL_ENC_SUCCESS, process_result);

  jxl::extras::JXLDecompressParams dparams;
  jxl::test::DefaultAcceptedFormats(dparams);
  std::vector<uint8_t> decoded_jpeg_bytes;
  jxl::extras::PackedPixelFile ppf;
  EXPECT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), dparams,
                             nullptr, &ppf, &decoded_jpeg_bytes));

  EXPECT_EQ(decoded_jpeg_bytes.size(), orig.size());
  EXPECT_EQ(0, memcmp(decoded_jpeg_bytes.data(), orig.data(), orig.size()));
}

static void ProcessEncoder(JxlEncoder* enc, std::vector<uint8_t>& compressed,
                           uint8_t*& next_out, size_t& avail_out) {
  JxlEncoderStatus process_result = JXL_ENC_NEED_MORE_OUTPUT;
  while (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
    process_result = JxlEncoderProcessOutput(enc, &next_out, &avail_out);
    if (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
      size_t offset = next_out - compressed.data();
      compressed.resize(compressed.size() * 2);
      next_out = compressed.data() + offset;
      avail_out = compressed.size() - offset;
    }
  }
  size_t offset = next_out - compressed.data();
  compressed.resize(next_out - compressed.data());
  next_out = compressed.data() + offset;
  avail_out = compressed.size() - offset;
  EXPECT_EQ(JXL_ENC_SUCCESS, process_result);
}

TEST(EncodeTest, BasicInfoTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());

  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  size_t xsize = 1;
  size_t ysize = 1;
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);
  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  basic_info.xsize = xsize;
  basic_info.ysize = ysize;
  basic_info.uses_original_profile = JXL_FALSE;
  basic_info.have_animation = 1;
  basic_info.intensity_target = 123.4;
  basic_info.min_nits = 5.0;
  basic_info.linear_below = 12.7;
  basic_info.orientation = JXL_ORIENT_ROTATE_90_CW;
  basic_info.intrinsic_xsize = 88;
  basic_info.intrinsic_ysize = 99;
  basic_info.animation.tps_numerator = 55;
  basic_info.animation.tps_denominator = 77;
  basic_info.animation.num_loops = 10;
  basic_info.animation.have_timecodes = JXL_TRUE;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  JxlColorEncoding color_encoding;
  JxlColorEncodingSetToSRGB(&color_encoding, /*is_gray=*/JXL_FALSE);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetColorEncoding(enc.get(), &color_encoding));

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
  JxlEncoderCloseFrames(enc.get());
  ProcessEncoder(enc.get(), compressed, next_out, avail_out);

  // Decode to verify the boxes, we don't decode to pixels, only the boxes.
  JxlDecoderPtr dec = JxlDecoderMake(nullptr);
  EXPECT_NE(nullptr, dec.get());
  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_BASIC_INFO));
  // Allow testing the orientation field, without this setting it will be
  // overridden to identity.
  JxlDecoderSetKeepOrientation(dec.get(), JXL_TRUE);
  JxlDecoderSetInput(dec.get(), compressed.data(), compressed.size());
  JxlDecoderCloseInput(dec.get());

  for (;;) {
    JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());
    if (status == JXL_DEC_ERROR) {
      FAIL();
    } else if (status == JXL_DEC_SUCCESS) {
      break;
    } else if (status == JXL_DEC_BASIC_INFO) {
      JxlBasicInfo basic_info2;
      EXPECT_EQ(JXL_DEC_SUCCESS,
                JxlDecoderGetBasicInfo(dec.get(), &basic_info2));
      EXPECT_EQ(basic_info.xsize, basic_info2.xsize);
      EXPECT_EQ(basic_info.ysize, basic_info2.ysize);
      EXPECT_EQ(basic_info.bits_per_sample, basic_info2.bits_per_sample);
      EXPECT_EQ(basic_info.exponent_bits_per_sample,
                basic_info2.exponent_bits_per_sample);
      EXPECT_NEAR(basic_info.intensity_target, basic_info2.intensity_target,
                  0.5);
      EXPECT_NEAR(basic_info.min_nits, basic_info2.min_nits, 0.5);
      EXPECT_NEAR(basic_info.linear_below, basic_info2.linear_below, 0.5);
      EXPECT_EQ(basic_info.relative_to_max_display,
                basic_info2.relative_to_max_display);
      EXPECT_EQ(basic_info.uses_original_profile,
                basic_info2.uses_original_profile);
      EXPECT_EQ(basic_info.orientation, basic_info2.orientation);
      EXPECT_EQ(basic_info.intrinsic_xsize, basic_info2.intrinsic_xsize);
      EXPECT_EQ(basic_info.intrinsic_ysize, basic_info2.intrinsic_ysize);
      EXPECT_EQ(basic_info.num_color_channels, basic_info2.num_color_channels);
      // TODO(lode): also test num_extra_channels, but currently there may be a
      // mismatch between 0 and 1 if there is alpha, until encoder support for
      // extra channels is fully implemented.
      EXPECT_EQ(basic_info.alpha_bits, basic_info2.alpha_bits);
      EXPECT_EQ(basic_info.alpha_exponent_bits,
                basic_info2.alpha_exponent_bits);
      EXPECT_EQ(basic_info.alpha_premultiplied,
                basic_info2.alpha_premultiplied);

      EXPECT_EQ(basic_info.have_preview, basic_info2.have_preview);
      if (basic_info.have_preview) {
        EXPECT_EQ(basic_info.preview.xsize, basic_info2.preview.xsize);
        EXPECT_EQ(basic_info.preview.ysize, basic_info2.preview.ysize);
      }

      EXPECT_EQ(basic_info.have_animation, basic_info2.have_animation);
      if (basic_info.have_animation) {
        EXPECT_EQ(basic_info.animation.tps_numerator,
                  basic_info2.animation.tps_numerator);
        EXPECT_EQ(basic_info.animation.tps_denominator,
                  basic_info2.animation.tps_denominator);
        EXPECT_EQ(basic_info.animation.num_loops,
                  basic_info2.animation.num_loops);
        EXPECT_EQ(basic_info.animation.have_timecodes,
                  basic_info2.animation.have_timecodes);
      }
    } else {
      FAIL();  // unexpected status
    }
  }
}

TEST(EncodeTest, AnimationHeaderTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());

  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  size_t xsize = 1;
  size_t ysize = 1;
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);
  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  basic_info.xsize = xsize;
  basic_info.ysize = ysize;
  basic_info.have_animation = JXL_TRUE;
  basic_info.animation.tps_numerator = 1000;
  basic_info.animation.tps_denominator = 1;
  basic_info.animation.have_timecodes = JXL_TRUE;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  JxlColorEncoding color_encoding;
  JxlColorEncodingSetToSRGB(&color_encoding, /*is_gray=*/JXL_FALSE);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetColorEncoding(enc.get(), &color_encoding));

  std::string frame_name = "test frame";
  JxlFrameHeader header;
  JxlEncoderInitFrameHeader(&header);
  header.duration = 50;
  header.timecode = 800;
  header.layer_info.blend_info.blendmode = JXL_BLEND_BLEND;
  header.layer_info.blend_info.source = 2;
  header.layer_info.blend_info.clamp = 1;
  JxlBlendInfo extra_channel_blend_info;
  JxlEncoderInitBlendInfo(&extra_channel_blend_info);
  extra_channel_blend_info.blendmode = JXL_BLEND_MULADD;
  JxlEncoderSetFrameHeader(frame_settings, &header);
  JxlEncoderSetExtraChannelBlendInfo(frame_settings, 0,
                                     &extra_channel_blend_info);
  JxlEncoderSetFrameName(frame_settings, frame_name.c_str());

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
  JxlEncoderCloseFrames(enc.get());
  ProcessEncoder(enc.get(), compressed, next_out, avail_out);

  // Decode to verify the boxes, we don't decode to pixels, only the boxes.
  JxlDecoderPtr dec = JxlDecoderMake(nullptr);
  EXPECT_NE(nullptr, dec.get());

  // To test the blend_info fields, coalescing must be set to false in the
  // decoder.
  EXPECT_EQ(JXL_DEC_SUCCESS, JxlDecoderSetCoalescing(dec.get(), JXL_FALSE));
  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_FRAME));
  JxlDecoderSetInput(dec.get(), compressed.data(), compressed.size());
  JxlDecoderCloseInput(dec.get());

  bool seen_frame = false;

  for (;;) {
    JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());
    if (status == JXL_DEC_ERROR) {
      FAIL();
    } else if (status == JXL_DEC_SUCCESS) {
      break;
    } else if (status == JXL_DEC_FRAME) {
      seen_frame = true;
      JxlFrameHeader header2;
      EXPECT_EQ(JXL_DEC_SUCCESS, JxlDecoderGetFrameHeader(dec.get(), &header2));
      EXPECT_EQ(header.duration, header2.duration);
      EXPECT_EQ(header.timecode, header2.timecode);
      EXPECT_EQ(header.layer_info.blend_info.blendmode,
                header2.layer_info.blend_info.blendmode);
      EXPECT_EQ(header.layer_info.blend_info.clamp,
                header2.layer_info.blend_info.clamp);
      EXPECT_EQ(header.layer_info.blend_info.source,
                header2.layer_info.blend_info.source);
      EXPECT_EQ(frame_name.size(), header2.name_length);
      JxlBlendInfo extra_channel_blend_info2;
      JxlDecoderGetExtraChannelBlendInfo(dec.get(), 0,
                                         &extra_channel_blend_info2);
      EXPECT_EQ(extra_channel_blend_info.blendmode,
                extra_channel_blend_info2.blendmode);
      if (header2.name_length > 0) {
        std::string frame_name2(header2.name_length + 1, '\0');
        EXPECT_EQ(JXL_DEC_SUCCESS,
                  JxlDecoderGetFrameName(dec.get(), &frame_name2.front(),
                                         frame_name2.size()));
        frame_name2.resize(header2.name_length);
        EXPECT_EQ(frame_name, frame_name2);
      }
    } else {
      FAIL();  // unexpected status
    }
  }

  EXPECT_EQ(true, seen_frame);
}
TEST(EncodeTest, CroppedFrameTest) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());

  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  size_t xsize = 300;
  size_t ysize = 300;
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);
  std::vector<uint8_t> pixels2(pixels.size());
  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  // Encoding a 300x300 frame in an image that is only 100x100
  basic_info.xsize = 100;
  basic_info.ysize = 100;
  basic_info.uses_original_profile = JXL_TRUE;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  JxlColorEncoding color_encoding;
  JxlColorEncodingSetToSRGB(&color_encoding, /*is_gray=*/JXL_FALSE);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetColorEncoding(enc.get(), &color_encoding));

  JxlFrameHeader header;
  JxlEncoderInitFrameHeader(&header);
  header.layer_info.have_crop = JXL_TRUE;
  header.layer_info.xsize = xsize;
  header.layer_info.ysize = ysize;
  header.layer_info.crop_x0 = -50;
  header.layer_info.crop_y0 = -250;
  JxlEncoderSetFrameLossless(frame_settings, JXL_TRUE);
  JxlEncoderSetFrameHeader(frame_settings, &header);
  JxlEncoderFrameSettingsSetOption(frame_settings, JXL_ENC_FRAME_SETTING_EFFORT,
                                   1);

  std::vector<uint8_t> compressed = std::vector<uint8_t>(100);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
  JxlEncoderCloseFrames(enc.get());
  ProcessEncoder(enc.get(), compressed, next_out, avail_out);

  JxlDecoderPtr dec = JxlDecoderMake(nullptr);
  EXPECT_NE(nullptr, dec.get());
  // Non-coalesced decoding so we can get the full uncropped frame
  EXPECT_EQ(JXL_DEC_SUCCESS, JxlDecoderSetCoalescing(dec.get(), JXL_FALSE));
  EXPECT_EQ(
      JXL_DEC_SUCCESS,
      JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_FRAME | JXL_DEC_FULL_IMAGE));
  JxlDecoderSetInput(dec.get(), compressed.data(), compressed.size());
  JxlDecoderCloseInput(dec.get());

  bool seen_frame = false;
  bool checked_frame = false;
  for (;;) {
    JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());
    if (status == JXL_DEC_ERROR) {
      FAIL();
    } else if (status == JXL_DEC_SUCCESS) {
      break;
    } else if (status == JXL_DEC_FRAME) {
      seen_frame = true;
      JxlFrameHeader header2;
      EXPECT_EQ(JXL_DEC_SUCCESS, JxlDecoderGetFrameHeader(dec.get(), &header2));
      EXPECT_EQ(header.layer_info.xsize, header2.layer_info.xsize);
      EXPECT_EQ(header.layer_info.ysize, header2.layer_info.ysize);
      EXPECT_EQ(header.layer_info.crop_x0, header2.layer_info.crop_x0);
      EXPECT_EQ(header.layer_info.crop_y0, header2.layer_info.crop_y0);
    } else if (status == JXL_DEC_NEED_IMAGE_OUT_BUFFER) {
      EXPECT_EQ(JXL_DEC_SUCCESS,
                JxlDecoderSetImageOutBuffer(dec.get(), &pixel_format,
                                            pixels2.data(), pixels2.size()));
    } else if (status == JXL_DEC_FULL_IMAGE) {
      EXPECT_EQ(0, memcmp(pixels.data(), pixels2.data(), pixels.size()));
      checked_frame = true;
    } else {
      FAIL();  // unexpected status
    }
  }
  EXPECT_EQ(true, checked_frame);
  EXPECT_EQ(true, seen_frame);
}

struct EncodeBoxTest : public testing::TestWithParam<std::tuple<bool, size_t>> {
};

JXL_BOXES_TEST_P(EncodeBoxTest, BoxTest) {
  // Test with uncompressed boxes and with brob boxes
  bool compress_box = std::get<0>(GetParam());
  size_t xml_box_size = std::get<1>(GetParam());
  // TODO(firsching): use xml_box_size
  (void)xml_box_size;
  // Tests adding two metadata boxes with the encoder: an exif box before the
  // image frame, and an xml box after the image frame. Then verifies the
  // decoder can decode them, they are in the expected place, and have the
  // correct content after decoding.
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  EXPECT_NE(nullptr, enc.get());

  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderUseBoxes(enc.get()));

  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  ASSERT_NE(nullptr, frame_settings);
  size_t xsize = 50;
  size_t ysize = 17;
  JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 4, 0);
  JxlBasicInfo basic_info;
  jxl::test::JxlBasicInfoSetFromPixelFormat(&basic_info, &pixel_format);
  basic_info.xsize = xsize;
  basic_info.ysize = ysize;
  basic_info.uses_original_profile = JXL_FALSE;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  JxlColorEncoding color_encoding;
  JxlColorEncodingSetToSRGB(&color_encoding,
                            /*is_gray=*/JXL_FALSE);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetColorEncoding(enc.get(), &color_encoding));

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size() - (next_out - compressed.data());

  // Add an early metadata box. Also add a valid 4-byte TIFF offset header
  // before the fake exif data of these box contents.
  constexpr const char* exif_test_string = "\0\0\0\0exif test data";
  const uint8_t* exif_data = reinterpret_cast<const uint8_t*>(exif_test_string);
  // Skip the 4 zeroes for strlen
  const size_t exif_size = 4 + strlen(exif_test_string + 4);
  JxlEncoderAddBox(enc.get(), "Exif", exif_data, exif_size,
                   TO_JXL_BOOL(compress_box));

  // Write to output
  ProcessEncoder(enc.get(), compressed, next_out, avail_out);

  // Add image frame
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                    pixels.data(), pixels.size()));
  // Indicate this is the last frame
  JxlEncoderCloseFrames(enc.get());

  // Write to output
  ProcessEncoder(enc.get(), compressed, next_out, avail_out);

  // Add a late metadata box
  constexpr const char* xml_test_string = "<some random xml data>";
  const uint8_t* xml_data = reinterpret_cast<const uint8_t*>(xml_test_string);
  size_t xml_size = strlen(xml_test_string);
  JxlEncoderAddBox(enc.get(), "XML ", xml_data, xml_size,
                   TO_JXL_BOOL(compress_box));

  // Indicate this is the last box
  JxlEncoderCloseBoxes(enc.get());

  // Write to output
  ProcessEncoder(enc.get(), compressed, next_out, avail_out);

  // Decode to verify the boxes, we don't decode to pixels, only the boxes.
  JxlDecoderPtr dec = JxlDecoderMake(nullptr);
  EXPECT_NE(nullptr, dec.get());

  if (compress_box) {
    EXPECT_EQ(JXL_DEC_SUCCESS,
              JxlDecoderSetDecompressBoxes(dec.get(), JXL_TRUE));
  }

  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_FRAME | JXL_DEC_BOX));

  JxlDecoderSetInput(dec.get(), compressed.data(), compressed.size());
  JxlDecoderCloseInput(dec.get());

  std::vector<uint8_t> dec_exif_box(exif_size);
  std::vector<uint8_t> dec_xml_box(xml_size);

  for (bool post_frame = false;;) {
    JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());
    if (status == JXL_DEC_ERROR) {
      FAIL();
    } else if (status == JXL_DEC_SUCCESS) {
      EXPECT_EQ(0u, JxlDecoderReleaseBoxBuffer(dec.get()));
      break;
    } else if (status == JXL_DEC_FRAME) {
      post_frame = true;
    } else if (status == JXL_DEC_BOX) {
      // Since we gave the exif/xml box output buffer of the exact known
      // correct size, 0 bytes should be released. Same when no buffer was
      // set.
      EXPECT_EQ(0u, JxlDecoderReleaseBoxBuffer(dec.get()));
      JxlBoxType type;
      EXPECT_EQ(JXL_DEC_SUCCESS, JxlDecoderGetBoxType(dec.get(), type, true));
      if (memcmp(type, "Exif", 4) == 0) {
        // This box should have been encoded before the image frame
        EXPECT_EQ(false, post_frame);
        JxlDecoderSetBoxBuffer(dec.get(), dec_exif_box.data(),
                               dec_exif_box.size());
      } else if (memcmp(type, "XML ", 4) == 0) {
        // This box should have been encoded after the image frame
        EXPECT_EQ(true, post_frame);
        JxlDecoderSetBoxBuffer(dec.get(), dec_xml_box.data(),
                               dec_xml_box.size());
      }
    } else {
      FAIL();  // unexpected status
    }
  }

  EXPECT_EQ(0, memcmp(exif_data, dec_exif_box.data(), exif_size));
  EXPECT_EQ(0, memcmp(xml_data, dec_xml_box.data(), xml_size));
}

std::string nameBoxTest(
    const ::testing::TestParamInfo<std::tuple<bool, size_t>>& info) {
  return (std::get<0>(info.param) ? "C" : "Unc") + std::string("ompressed") +
         "_BoxSize_" + std::to_string((std::get<1>(info.param)));
}

JXL_GTEST_INSTANTIATE_TEST_SUITE_P(
    EncodeBoxParamsTest, EncodeBoxTest,
    testing::Combine(testing::Values(false, true),
                     testing::Values(256,
                                     jxl::kLargeBoxContentSizeThreshold + 77)),
    nameBoxTest);

JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGFrameTest) {
  TEST_LIBJPEG_SUPPORT();
  for (int skip_basic_info = 0; skip_basic_info < 2; skip_basic_info++) {
    for (int skip_color_encoding = 0; skip_color_encoding < 2;
         skip_color_encoding++) {
      // cannot set color encoding if basic info is not set
      if (skip_basic_info && !skip_color_encoding) continue;
      const std::string jpeg_path = "jxl/flower/flower_cropped.jpg";
      const std::vector<uint8_t> orig = jxl::test::ReadTestData(jpeg_path);
      jxl::extras::PackedPixelFile orig_ppf;
      ASSERT_TRUE(
          DecodeBytes(jxl::Bytes(orig), jxl::extras::ColorHints(), &orig_ppf));

      JxlEncoderPtr enc = JxlEncoderMake(nullptr);
      JxlEncoderFrameSettings* frame_settings =
          JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
      ASSERT_NE(nullptr, frame_settings);
      JxlEncoderFrameSettingsSetOption(frame_settings,
                                       JXL_ENC_FRAME_SETTING_EFFORT, 1);
      if (!skip_basic_info) {
        JxlBasicInfo basic_info;
        JxlEncoderInitBasicInfo(&basic_info);
        basic_info.xsize = orig_ppf.xsize();
        basic_info.ysize = orig_ppf.ysize();
        basic_info.uses_original_profile = JXL_TRUE;
        EXPECT_EQ(JXL_ENC_SUCCESS,
                  JxlEncoderSetBasicInfo(enc.get(), &basic_info));
      }
      if (!skip_color_encoding) {
        JxlColorEncoding color_encoding;
        JxlColorEncodingSetToSRGB(&color_encoding, /*is_gray=*/JXL_FALSE);
        EXPECT_EQ(JXL_ENC_SUCCESS,
                  JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
      }
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderAddJPEGFrame(
                                     frame_settings, orig.data(), orig.size()));
      JxlEncoderCloseInput(enc.get());

      std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
      uint8_t* next_out = compressed.data();
      size_t avail_out = compressed.size() - (next_out - compressed.data());
      JxlEncoderStatus process_result = JXL_ENC_NEED_MORE_OUTPUT;
      while (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
        process_result =
            JxlEncoderProcessOutput(enc.get(), &next_out, &avail_out);
        if (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
          size_t offset = next_out - compressed.data();
          compressed.resize(compressed.size() * 2);
          next_out = compressed.data() + offset;
          avail_out = compressed.size() - offset;
        }
      }
      compressed.resize(next_out - compressed.data());
      EXPECT_EQ(JXL_ENC_SUCCESS, process_result);

      jxl::extras::PackedPixelFile decoded_ppf;
      EXPECT_TRUE(DecodeBytes(jxl::Bytes(compressed.data(), compressed.size()),
                              jxl::extras::ColorHints(), &decoded_ppf));

      EXPECT_LE(jxl::test::ComputeDistance2(orig_ppf, decoded_ppf), 3.5);
    }
  }
}

// The adapter that serves a frame given as a whole-image buffer must not hand
// out data from outside of that image, whatever rectangle it is asked for.
TEST(EncodeTest, ChunkedFrameAdapterRectBounds) {
  if (JXL_IS_DEBUG_BUILD) {
    GTEST_SKIP() << "Out-of-bounds requests abort in debug builds";
  }
  constexpr size_t kXSize = 5;
  constexpr size_t kYSize = 3;
  const JxlPixelFormat color_format = {3, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
  const JxlPixelFormat alpha_format = {1, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
  std::vector<uint8_t> color(kXSize * kYSize * 3);
  std::vector<uint8_t> alpha(kXSize * kYSize);
  jxl::JxlEncoderChunkedFrameAdapter adapter(kXSize, kYSize,
                                             /*num_extra_channels=*/1);
  ASSERT_TRUE(
      adapter.SetFromBuffer(0, color.data(), color.size(), color_format));
  ASSERT_TRUE(
      adapter.SetFromBuffer(1, alpha.data(), alpha.size(), alpha_format));
  JxlChunkedFrameInputSource input = adapter.GetInputSource();
  size_t row_offset;
  auto color_at = [&](size_t x, size_t y, size_t xs, size_t ys) {
    return input.get_color_channel_data_at(input.opaque, x, y, xs, ys,
                                           &row_offset);
  };
  auto extra_at = [&](size_t ec, size_t x, size_t y, size_t xs, size_t ys) {
    return input.get_extra_channel_data_at(input.opaque, ec, x, y, xs, ys,
                                           &row_offset);
  };

  EXPECT_EQ(color.data(), color_at(0, 0, kXSize, kYSize));
  EXPECT_EQ(kXSize * 3, row_offset);
  EXPECT_EQ(color.data() + (2 * kXSize + 4) * 3, color_at(4, 2, 1, 1));
  EXPECT_NE(nullptr, extra_at(0, 0, 0, kXSize, kYSize));

  EXPECT_EQ(nullptr, color_at(1, 0, kXSize, 1));
  EXPECT_EQ(nullptr, color_at(0, 1, 1, kYSize));
  EXPECT_EQ(nullptr, color_at(kXSize, 0, 1, 1));
  EXPECT_EQ(nullptr, color_at(0, kYSize, 1, 1));
  // Rectangles whose end does not fit in size_t.
  EXPECT_EQ(nullptr, color_at(2, 0, SIZE_MAX, 1));
  EXPECT_EQ(nullptr, color_at(0, 2, 1, SIZE_MAX));
  EXPECT_EQ(nullptr, extra_at(0, 0, 1, kXSize, kYSize));
  // There is only one extra channel.
  EXPECT_EQ(nullptr, extra_at(1, 0, 0, 1, 1));
}

namespace {
class JxlStreamingAdapter {
 public:
  JxlStreamingAdapter(JxlEncoder* encoder, bool return_large_buffers,
                      bool can_seek)
      : return_large_buffers_(return_large_buffers) {
    struct JxlEncoderOutputProcessor output_processor;
    output_processor.opaque = this;
    output_processor.get_buffer =
        METHOD_TO_C_CALLBACK(&JxlStreamingAdapter::GetBuffer);
    if (can_seek) {
      output_processor.seek = METHOD_TO_C_CALLBACK(&JxlStreamingAdapter::Seek);
    } else {
      output_processor.seek = nullptr;
    }
    output_processor.set_finalized_position =
        METHOD_TO_C_CALLBACK(&JxlStreamingAdapter::SetFinalizedPosition);
    output_processor.release_buffer =
        METHOD_TO_C_CALLBACK(&JxlStreamingAdapter::ReleaseBuffer);
    EXPECT_EQ(JxlEncoderSetOutputProcessor(encoder, output_processor),
              JXL_ENC_SUCCESS);
  }

  std::vector<uint8_t> output() && {
    output_.resize(position_);
    return std::move(output_);
  }

  void* GetBuffer(size_t* size) {
    if (!return_large_buffers_) {
      *size = 1;
    }
    if (position_ + *size > output_.size()) {
      output_.resize(position_ + *size, 0xDA);
    }
    if (return_large_buffers_) {
      *size = output_.size() - position_;
    }
    return output_.data() + position_;
  }

  void ReleaseBuffer(size_t written_bytes) {
    // TODO(veluca): check no more bytes were written.
    Seek(position_ + written_bytes);
  }

  void Seek(uint64_t position) {
    EXPECT_GE(position, finalized_position_);
    position_ = position;
  }

  void SetFinalizedPosition(uint64_t finalized_position) {
    EXPECT_GE(finalized_position, finalized_position_);
    finalized_position_ = finalized_position;
    EXPECT_GE(position_, finalized_position_);
  }

  void CheckFinalWatermarkPosition() const {
    EXPECT_EQ(finalized_position_, position_);
  }

 private:
  std::vector<uint8_t> output_;
  size_t position_ = 0;
  size_t finalized_position_ = 0;
  bool return_large_buffers_;
};

class JxlChunkedFrameInputSourceAdapter {
 private:
  static const void* GetDataAt(const jxl::extras::PackedImage& image,
                               size_t xpos, size_t ypos, size_t* row_offset) {
    JxlDataType data_type = image.format.data_type;
    size_t num_channels = image.format.num_channels;
    size_t bytes_per_pixel =
        num_channels * jxl::extras::PackedImage::BitsPerChannel(data_type) / 8;
    *row_offset = image.stride;
    return static_cast<uint8_t*>(image.pixels()) + bytes_per_pixel * xpos +
           ypos * image.stride;
  }

 public:
  // Constructor to wrap the image data or any other state
  explicit JxlChunkedFrameInputSourceAdapter(
      jxl::extras::PackedImage color_channel,
      jxl::extras::PackedImage extra_channel)
      : colorchannel_(std::move(color_channel)),
        extra_channel_(std::move(extra_channel)) {}
  ~JxlChunkedFrameInputSourceAdapter() { EXPECT_TRUE(active_buffers_.empty()); }

  void GetColorChannelsPixelFormat(JxlPixelFormat* pixel_format) {
    *pixel_format = colorchannel_.format;
  }

  const void* GetColorChannelDataAt(size_t xpos, size_t ypos, size_t xsize,
                                    size_t ysize, size_t* row_offset) {
    const void* p = GetDataAt(colorchannel_, xpos, ypos, row_offset);
    std::lock_guard<std::mutex> lock(mtx_);
    active_buffers_.insert(p);
    return p;
  }

  void GetExtraChannelPixelFormat(size_t ec_index,
                                  JxlPixelFormat* pixel_format) {
    // In this test, we we the same color channel data, so `ec_index` is never
    // used
    *pixel_format = extra_channel_.format;
  }

  const void* GetExtraChannelDataAt(size_t ec_index, size_t xpos, size_t ypos,
                                    size_t xsize, size_t ysize,
                                    size_t* row_offset) {
    // In this test, we we the same color channel data, so `ec_index` is never
    // used
    const void* p = GetDataAt(extra_channel_, xpos, ypos, row_offset);
    std::lock_guard<std::mutex> lock(mtx_);
    active_buffers_.insert(p);
    return p;
  }
  void ReleaseCurrentData(const void* buffer) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto iter = active_buffers_.find(buffer);
    if (iter != active_buffers_.end()) {
      active_buffers_.erase(iter);
    }
  }

  JxlChunkedFrameInputSource GetInputSource() {
    return JxlChunkedFrameInputSource{
        this,
        METHOD_TO_C_CALLBACK(
            &JxlChunkedFrameInputSourceAdapter::GetColorChannelsPixelFormat),
        METHOD_TO_C_CALLBACK(
            &JxlChunkedFrameInputSourceAdapter::GetColorChannelDataAt),
        METHOD_TO_C_CALLBACK(
            &JxlChunkedFrameInputSourceAdapter::GetExtraChannelPixelFormat),
        METHOD_TO_C_CALLBACK(
            &JxlChunkedFrameInputSourceAdapter::GetExtraChannelDataAt),
        METHOD_TO_C_CALLBACK(
            &JxlChunkedFrameInputSourceAdapter::ReleaseCurrentData)};
  }

 private:
  const jxl::extras::PackedImage colorchannel_;
  const jxl::extras::PackedImage extra_channel_;
  std::mutex mtx_;
  std::set<const void*> active_buffers_;
};

struct StreamingTestParam {
  size_t bitmask;
  int output_mode = 0;
  bool use_container() const { return static_cast<bool>(bitmask & 0x1); }
  bool return_large_buffers() const { return static_cast<bool>(bitmask & 0x2); }
  bool multiple_frames() const { return static_cast<bool>(bitmask & 0x4); }
  bool fast_lossless() const { return static_cast<bool>(bitmask & 0x8); }
  bool can_seek() const { return static_cast<bool>(bitmask & 0x10); }
  bool with_extra_channels() const { return static_cast<bool>(bitmask & 0x20); }
  bool color_includes_alpha() const {
    return static_cast<bool>(bitmask & 0x40);
  }
  bool onegroup() const { return static_cast<bool>(bitmask & 0x80); }

  bool is_lossless() const { return fast_lossless(); }

  static std::vector<StreamingTestParam> All() {
    std::vector<StreamingTestParam> params;
    params.reserve(768);
    for (size_t bitmask = 0; bitmask < 256; bitmask++) {
      for (int mode : {0, 1, 2}) {
        params.push_back(StreamingTestParam{bitmask, mode});
      }
    }
    return params;
  }
};

std::ostream& operator<<(std::ostream& out, StreamingTestParam p) {
  const char* mode_names[] = {"BufferOutput_", "StreamOutputSeekForTOC_",
                              "StreamOutputOOOjxlp_"};
  out << mode_names[p.output_mode];
  if (p.use_container()) {
    out << "WithContainer_";
  } else {
    out << "WithoutContainer_";
  }
  if (p.return_large_buffers()) {
    out << "WithLargeBuffers_";
  } else {
    out << "WithSmallBuffers_";
  }
  if (p.multiple_frames()) out << "WithMultipleFrames_";
  if (p.fast_lossless()) out << "FastLossless_";
  if (!p.can_seek()) {
    out << "CannotSeek_";
  } else {
    out << "CanSeek_";
  }
  if (p.with_extra_channels()) {
    out << "WithExtraChannels_";
  } else {
    out << "WithoutExtraChannels_";
  }
  if (p.color_includes_alpha()) {
    out << "ColorIncludesAlpha_";
  } else {
    out << "ColorWithoutAlpha_";
  }
  if (p.onegroup()) {
    out << "OneGroup_";
  } else {
    out << "MultiGroup_";
  }
  return out;
}

}  // namespace

class EncoderStreamingTest : public testing::TestWithParam<StreamingTestParam> {
 public:
  static void SetupImage(const StreamingTestParam& p, size_t xsize,
                         size_t ysize, size_t num_channels,
                         size_t bits_per_sample, jxl::test::TestImage& image) {
    ASSERT_TRUE(image.SetDimensions(xsize, ysize));
    image.SetDataType(JXL_TYPE_UINT8);
    ASSERT_TRUE(image.SetChannels(num_channels));
    image.SetAllBitDepths(bits_per_sample);
    if (p.onegroup()) {
      image.SetRowAlignment(128);
    }
    JXL_TEST_ASSIGN_OR_DIE(auto frame, image.AddFrame());
    frame.RandomFill();
  }
  static void SetUpBasicInfo(JxlBasicInfo& basic_info, size_t xsize,
                             size_t ysize, size_t number_extra_channels,
                             bool include_alpha, bool is_lossless) {
    basic_info.xsize = xsize;
    basic_info.ysize = ysize;
    basic_info.num_extra_channels =
        number_extra_channels + (include_alpha ? 1 : 0);
    basic_info.uses_original_profile = TO_JXL_BOOL(is_lossless);
  }

  static void SetupEncoder(JxlEncoderFrameSettings* frame_settings,
                           const StreamingTestParam& p,
                           const JxlBasicInfo& basic_info,
                           size_t number_extra_channels, bool streaming) {
    JxlEncoder* enc = frame_settings->enc;
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc, &basic_info));
    if (p.fast_lossless()) {
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderSetFrameLossless(frame_settings, JXL_TRUE));
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderFrameSettingsSetOption(
                    frame_settings, JXL_ENC_FRAME_SETTING_EFFORT, 1));
    }
    JxlColorEncoding color_encoding;
    JxlColorEncodingSetToSRGB(&color_encoding, /*is_gray=*/JXL_FALSE);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetColorEncoding(enc, &color_encoding));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(frame_settings,
                                               JXL_ENC_FRAME_SETTING_BUFFERING,
                                               streaming ? 2 : 0));
    EXPECT_EQ(
        JXL_ENC_SUCCESS,
        JxlEncoderFrameSettingsSetOption(
            frame_settings, JXL_ENC_FRAME_SETTING_OUTPUT_MODE, p.output_mode));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings,
                  JXL_ENC_FRAME_SETTING_USE_FULL_IMAGE_HEURISTICS, 0));
    if (p.use_container()) {
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc, 10));
    }
    for (size_t i = 0; i < number_extra_channels; i++) {
      JxlExtraChannelInfo channel_info;
      JxlExtraChannelType channel_type = JXL_CHANNEL_THERMAL;
      JxlEncoderInitExtraChannelInfo(channel_type, &channel_info);
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderSetExtraChannelInfo(enc, i, &channel_info));
    }
  }

  static void SetupInputNonStreaming(JxlEncoderFrameSettings* frame_settings,
                                     const StreamingTestParam& p,
                                     size_t number_extra_channels,
                                     const jxl::extras::PackedImage& frame,
                                     const jxl::extras::PackedImage& ec_frame) {
    size_t frame_count = static_cast<int>(p.multiple_frames()) + 1;
    for (size_t i = 0; i < frame_count; i++) {
      {
        // Copy pixel data here because it is only guaranteed to be available
        // during the call to JxlEncoderAddImageFrame().
        std::vector<uint8_t> pixels(frame.pixels_size);
        memcpy(pixels.data(), frame.pixels(), pixels.size());
        EXPECT_EQ(JXL_ENC_SUCCESS,
                  JxlEncoderAddImageFrame(frame_settings, &frame.format,
                                          pixels.data(), pixels.size()));
      }
      for (size_t ec = 0; ec < number_extra_channels; ec++) {
        // Copy pixel data here because it is only guaranteed to be available
        // during the call to JxlEncoderSetExtraChannelBuffer().
        std::vector<uint8_t> ec_pixels(ec_frame.pixels_size);
        memcpy(ec_pixels.data(), ec_frame.pixels(), ec_pixels.size());
        EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetExtraChannelBuffer(
                                       frame_settings, &ec_frame.format,
                                       ec_pixels.data(), ec_pixels.size(), ec));
      }
    }
    JxlEncoderCloseInput(frame_settings->enc);
  }

  static void SetupInputStreaming(JxlEncoderFrameSettings* frame_settings,
                                  const StreamingTestParam& p,
                                  size_t number_extra_channels,
                                  const jxl::extras::PackedImage& frame,
                                  const jxl::extras::PackedImage& ec_frame) {
    size_t frame_count = static_cast<int>(p.multiple_frames()) + 1;
    for (size_t i = 0; i < frame_count; i++) {
      // Create local copy of pixels and adapter because they are only
      // guaranteed to be available during the JxlEncoderAddChunkedFrame() call.
      JXL_TEST_ASSIGN_OR_DIE(jxl::extras::PackedImage frame_copy, frame.Copy());
      JXL_TEST_ASSIGN_OR_DIE(jxl::extras::PackedImage ec_frame_copy,
                             ec_frame.Copy());
      JxlChunkedFrameInputSourceAdapter chunked_frame_adapter(
          std::move(frame_copy), std::move(ec_frame_copy));
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderAddChunkedFrame(
                    // should only set `JXL_TRUE` in the lass pass of the loop
                    frame_settings, i + 1 == frame_count ? JXL_TRUE : JXL_FALSE,
                    chunked_frame_adapter.GetInputSource()));
    }
  }
};

TEST_P(EncoderStreamingTest, OutputCallback) {
  const StreamingTestParam p = GetParam();
  size_t xsize = p.onegroup() ? 17 : 257;
  size_t ysize = p.onegroup() ? 19 : 259;
  size_t number_extra_channels = p.with_extra_channels() ? 5 : 0;
  jxl::test::TestImage image;
  SetupImage(p, xsize, ysize, p.color_includes_alpha() ? 4 : 3,
             p.use_container() ? 16 : 8, image);
  jxl::test::TestImage ec_image;
  SetupImage(p, xsize, ysize, 1, 8, ec_image);
  const auto& frame = image.ppf().frames[0].color;
  const auto& ec_frame = ec_image.ppf().frames[0].color;
  JxlBasicInfo basic_info = image.ppf().info;
  SetUpBasicInfo(basic_info, xsize, ysize, number_extra_channels,
                 p.color_includes_alpha(), p.is_lossless());

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  // without streaming
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    SetupEncoder(frame_settings, p, basic_info, number_extra_channels, false);
    SetupInputNonStreaming(frame_settings, p, number_extra_channels, frame,
                           ec_frame);
    uint8_t* next_out = compressed.data();
    size_t avail_out = compressed.size();
    ProcessEncoder(enc.get(), compressed, next_out, avail_out);
  }

  std::vector<uint8_t> streaming_compressed;
  // with streaming
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    SetupEncoder(frame_settings, p, basic_info, number_extra_channels, true);
    SetupInputNonStreaming(frame_settings, p, number_extra_channels, frame,
                           ec_frame);
    JxlStreamingAdapter streaming_adapter(enc.get(), p.return_large_buffers(),
                                          p.can_seek());
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFlushInput(enc.get()));
    streaming_adapter.CheckFinalWatermarkPosition();
    streaming_compressed = std::move(streaming_adapter).output();
  }

  EXPECT_TRUE(SameDecodedPixels(compressed, streaming_compressed));
  EXPECT_LE(streaming_compressed.size(), compressed.size() + 1024);
}

TEST_P(EncoderStreamingTest, ChunkedFrame) {
  const StreamingTestParam p = GetParam();
  size_t xsize = p.onegroup() ? 17 : 257;
  size_t ysize = p.onegroup() ? 19 : 259;
  size_t number_extra_channels = p.with_extra_channels() ? 5 : 0;
  jxl::test::TestImage image;
  SetupImage(p, xsize, ysize, p.color_includes_alpha() ? 4 : 3,
             p.use_container() ? 16 : 8, image);
  jxl::test::TestImage ec_image;
  SetupImage(p, xsize, ysize, 1, 8, ec_image);
  const auto& frame = image.ppf().frames[0].color;
  const auto& ec_frame = ec_image.ppf().frames[0].color;
  JxlBasicInfo basic_info = image.ppf().info;
  SetUpBasicInfo(basic_info, xsize, ysize, number_extra_channels,
                 p.color_includes_alpha(), p.is_lossless());
  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  std::vector<uint8_t> streaming_compressed = std::vector<uint8_t>(64);

  // without streaming
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    SetupEncoder(frame_settings, p, basic_info, number_extra_channels, false);
    SetupInputNonStreaming(frame_settings, p, number_extra_channels, frame,
                           ec_frame);
    uint8_t* next_out = compressed.data();
    size_t avail_out = compressed.size();
    ProcessEncoder(enc.get(), compressed, next_out, avail_out);
  }

  // with streaming
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    SetupEncoder(frame_settings, p, basic_info, number_extra_channels, true);
    SetupInputStreaming(frame_settings, p, number_extra_channels, frame,
                        ec_frame);
    uint8_t* next_out = streaming_compressed.data();
    size_t avail_out = streaming_compressed.size();
    ProcessEncoder(enc.get(), streaming_compressed, next_out, avail_out);
  }

  EXPECT_TRUE(SameDecodedPixels(compressed, streaming_compressed));
  EXPECT_LE(streaming_compressed.size(), compressed.size() + 1024);
}

TEST_P(EncoderStreamingTest, ChunkedAndOutputCallback) {
  const StreamingTestParam p = GetParam();
  size_t xsize = p.onegroup() ? 17 : 257;
  size_t ysize = p.onegroup() ? 19 : 259;
  size_t number_extra_channels = p.with_extra_channels() ? 5 : 0;
  jxl::test::TestImage image;
  SetupImage(p, xsize, ysize, p.color_includes_alpha() ? 4 : 3,
             p.use_container() ? 16 : 8, image);
  jxl::test::TestImage ec_image;
  SetupImage(p, xsize, ysize, 1, 8, ec_image);
  const auto& frame = image.ppf().frames[0].color;
  const auto& ec_frame = ec_image.ppf().frames[0].color;
  JxlBasicInfo basic_info = image.ppf().info;
  SetUpBasicInfo(basic_info, xsize, ysize, number_extra_channels,
                 p.color_includes_alpha(), p.is_lossless());

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);

  // without streaming
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    SetupEncoder(frame_settings, p, basic_info, number_extra_channels, false);
    SetupInputNonStreaming(frame_settings, p, number_extra_channels, frame,
                           ec_frame);
    uint8_t* next_out = compressed.data();
    size_t avail_out = compressed.size();
    ProcessEncoder(enc.get(), compressed, next_out, avail_out);
  }

  std::vector<uint8_t> streaming_compressed;
  // with streaming
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    SetupEncoder(frame_settings, p, basic_info, number_extra_channels, true);
    JxlStreamingAdapter streaming_adapter =
        JxlStreamingAdapter(enc.get(), p.return_large_buffers(), p.can_seek());
    SetupInputStreaming(frame_settings, p, number_extra_channels, frame,
                        ec_frame);
    streaming_adapter.CheckFinalWatermarkPosition();
    streaming_compressed = std::move(streaming_adapter).output();
  }

  EXPECT_TRUE(SameDecodedPixels(compressed, streaming_compressed));
  EXPECT_LE(streaming_compressed.size(), compressed.size() + 1024);
}

JXL_GTEST_INSTANTIATE_TEST_SUITE_P(
    EncoderStreamingTest, EncoderStreamingTest,
    testing::ValuesIn(StreamingTestParam::All()));

TEST(EncoderTest, CMYK) {
  size_t xsize = 257;
  size_t ysize = 259;
  jxl::test::TestImage image;
  ASSERT_TRUE(image.SetDimensions(xsize, ysize));
  image.SetDataType(JXL_TYPE_UINT8);
  ASSERT_TRUE(image.SetChannels(3));
  image.SetAllBitDepths(8);
  JXL_TEST_ASSIGN_OR_DIE(auto frame0, image.AddFrame());
  frame0.RandomFill();
  jxl::test::TestImage ec_image;
  ec_image.SetDataType(JXL_TYPE_UINT8);
  ASSERT_TRUE(ec_image.SetDimensions(xsize, ysize));
  ASSERT_TRUE(ec_image.SetChannels(1));
  ec_image.SetAllBitDepths(8);
  JXL_TEST_ASSIGN_OR_DIE(auto frame1, ec_image.AddFrame());
  frame1.RandomFill();
  const auto& frame = image.ppf().frames[0].color;
  const auto& ec_frame = ec_image.ppf().frames[0].color;
  JxlBasicInfo basic_info = image.ppf().info;
  basic_info.xsize = xsize;
  basic_info.ysize = ysize;
  basic_info.num_extra_channels = 1;
  basic_info.uses_original_profile = JXL_TRUE;

  std::vector<uint8_t> compressed = std::vector<uint8_t>(64);
  JxlEncoderPtr enc_ptr = JxlEncoderMake(nullptr);
  JxlEncoder* enc = enc_ptr.get();
  ASSERT_NE(nullptr, enc);
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc, nullptr);
  ASSERT_NE(nullptr, frame_settings);

  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc, &basic_info));
  JxlExtraChannelInfo channel_info;
  JxlExtraChannelType channel_type = JXL_CHANNEL_BLACK;
  JxlEncoderInitExtraChannelInfo(channel_type, &channel_info);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetExtraChannelInfo(enc, 0, &channel_info));
  const std::vector<uint8_t> icc = jxl::test::ReadTestData(
      "external/Compact-ICC-Profiles/profiles/"
      "CGATS001Compat-v2-micro.icc");
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetICCProfile(enc, icc.data(), icc.size()));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(frame_settings, &frame.format,
                                    frame.pixels(), frame.pixels_size));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetExtraChannelBuffer(
                                 frame_settings, &ec_frame.format,
                                 ec_frame.pixels(), ec_frame.pixels_size, 0));
  JxlEncoderCloseInput(frame_settings->enc);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size();
  ProcessEncoder(enc, compressed, next_out, avail_out);

  jxl::extras::JXLDecompressParams dparams;
  dparams.accepted_formats = {
      {3, JXL_TYPE_UINT8, JXL_LITTLE_ENDIAN, 0},
  };
  jxl::extras::PackedPixelFile ppf;
  EXPECT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), dparams,
                             nullptr, &ppf, nullptr));
}

namespace {
std::vector<uint8_t> EncodeWithOutputMode(
    const jxl::extras::PackedPixelFile& ppf, int output_mode, int group_order) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  JxlEncoderFrameSettings* fs =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  JxlBasicInfo info;
  JxlEncoderInitBasicInfo(&info);
  info.xsize = ppf.info.xsize;
  info.ysize = ppf.info.ysize;
  info.bits_per_sample = ppf.info.bits_per_sample;
  info.num_color_channels = ppf.info.num_color_channels;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &info));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderSetColorEncoding(enc.get(), &ppf.color_encoding));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameDistance(fs, 2.0f));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFrameSettingsSetOption(
                                 fs, JXL_ENC_FRAME_SETTING_EFFORT, 3));
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFrameSettingsSetOption(
                                 fs, JXL_ENC_FRAME_SETTING_BUFFERING, 2));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderFrameSettingsSetOption(
                fs, JXL_ENC_FRAME_SETTING_OUTPUT_MODE, output_mode));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderFrameSettingsSetOption(
                fs, JXL_ENC_FRAME_SETTING_GROUP_ORDER, group_order));
  const jxl::extras::PackedImage& color = ppf.frames[0].color;
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(fs, &color.format, color.pixels(),
                                    color.pixels_size));
  JxlEncoderCloseInput(enc.get());
  JxlStreamingAdapter adapter(enc.get(), /*return_large_buffers=*/true,
                              /*can_seek=*/output_mode == 1);
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFlushInput(enc.get()));
  return std::move(adapter).output();
}
}  // namespace

// Verifies that output modes 0/1/2 × default/centerfirst group order all
// produce the same decoded pixels but different (small-overhead) bitstreams.
TEST(EncodeTest, OutputModeComparisonTest) {
  jxl::test::TestImage t;
  ASSERT_TRUE(
      t.DecodeFromBytes(jxl::test::ReadTestData("jxl/flower/flower.png")));
  const jxl::extras::PackedPixelFile& ppf_orig = t.ppf();

  const auto m0d = EncodeWithOutputMode(ppf_orig, 0, 0);
  const auto m0p = EncodeWithOutputMode(ppf_orig, 0, 1);
  const auto m1d = EncodeWithOutputMode(ppf_orig, 1, 0);
  const auto m1p = EncodeWithOutputMode(ppf_orig, 1, 1);
  const auto m2d = EncodeWithOutputMode(ppf_orig, 2, 0);
  const auto m2p = EncodeWithOutputMode(ppf_orig, 2, 1);

  // All 6 variants must decode to the same pixels.
  EXPECT_TRUE(SameDecodedPixels(m0d, m0p));
  EXPECT_TRUE(SameDecodedPixels(m0d, m1d));
  EXPECT_TRUE(SameDecodedPixels(m0d, m1p));
  EXPECT_TRUE(SameDecodedPixels(m0d, m2d));
  EXPECT_TRUE(SameDecodedPixels(m0d, m2p));

  // Butteraugli distance of decoded output vs original.
  {
    jxl::extras::JXLDecompressParams dparams;
    dparams.accepted_formats = {ppf_orig.frames[0].color.format};
    jxl::extras::PackedPixelFile ppf_decoded;
    ASSERT_TRUE(DecodeImageJXL(m0d.data(), m0d.size(), dparams, nullptr,
                               &ppf_decoded, nullptr));
    EXPECT_SLIGHTLY_BELOW(jxl::test::ButteraugliDistance(ppf_orig, ppf_decoded),
                          2.5f);
  }

  // Size observations (reference machine: m0d=284295, m0p=284335,
  //   m1d=m1p=284424, m2d=285059, m2p=285099).
  // Note: modes 0 and 1 produce naked codestreams; mode 2 always uses a
  // container (jxlp boxes), so its overhead is measured against mode 1.
  // - Mode 1 ignores the group_order setting (uses its own streaming
  //   permutation).
  EXPECT_EQ(m1d.size(), m1p.size());
  // - Centerfirst adds ~40 bytes (permutation encoding, 54 groups) for modes 0
  //   and 2.
  EXPECT_LT(m0d.size(), m0p.size());
  EXPECT_LT(m2d.size(), m2p.size());
  EXPECT_SLIGHTLY_BELOW(m0p.size() - m0d.size(), 50);
  EXPECT_SLIGHTLY_BELOW(m2p.size() - m2d.size(), 50);
  // - Mode 1 seek-streaming adds ~129 bytes over mode 0 (streaming permutation
  //   in the TOC).
  EXPECT_LT(m0d.size(), m1d.size());
  EXPECT_SLIGHTLY_BELOW(m1d.size() - m0d.size(), 160);
  // - Mode 2 uses a container (jxlp boxes + ftyp header), adding ~635 bytes
  //   over mode 1 (~0.22% of the ~285 kB file).
  EXPECT_LT(m1d.size(), m2d.size());
  EXPECT_SLIGHTLY_BELOW(m2d.size() - m1d.size(), 750);
}

namespace {

// How encoded bytes are collected from the encoder in the output-mode
// tests below.
enum class OutputSink {
  kProcessOutput,       // JxlEncoderProcessOutput with a doubling buffer
  kProcessOutputSmall,  // JxlEncoderProcessOutput with 32-byte chunks
  kAdapterSeekable,     // output processor, large buffers, seekable
  kAdapterTinyBuffers,  // output processor, 1-byte buffers, seekable
  kAdapterNonSeekable,  // output processor, large buffers, not seekable
};

struct TranscodeOptions {
  int output_mode = 0;
  int group_order = 0;
  int buffering = -1;
  int effort = -1;
  bool store_metadata = true;
  OutputSink sink = OutputSink::kProcessOutput;
  JxlMemoryManager* memory_manager = nullptr;
};

std::vector<uint8_t> CollectOutput(JxlEncoder* enc, OutputSink sink) {
  if (sink == OutputSink::kProcessOutput) {
    std::vector<uint8_t> compressed(64);
    uint8_t* next_out = compressed.data();
    size_t avail_out = compressed.size();
    ProcessEncoder(enc, compressed, next_out, avail_out);
    return compressed;
  }
  if (sink == OutputSink::kProcessOutputSmall) {
    std::vector<uint8_t> compressed;
    uint8_t buffer[32];
    JxlEncoderStatus status = JXL_ENC_NEED_MORE_OUTPUT;
    while (status == JXL_ENC_NEED_MORE_OUTPUT) {
      uint8_t* next_out = buffer;
      size_t avail_out = sizeof(buffer);
      status = JxlEncoderProcessOutput(enc, &next_out, &avail_out);
      compressed.insert(compressed.end(), buffer, next_out);
    }
    EXPECT_EQ(JXL_ENC_SUCCESS, status);
    return compressed;
  }
  const bool large_buffers = sink != OutputSink::kAdapterTinyBuffers;
  const bool can_seek = sink != OutputSink::kAdapterNonSeekable;
  JxlStreamingAdapter adapter(enc, large_buffers, can_seek);
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFlushInput(enc));
  adapter.CheckFinalWatermarkPosition();
  return std::move(adapter).output();
}

// Transcodes a single JPEG frame and returns the encoded bytes.
std::vector<uint8_t> TranscodeJPEG(const std::vector<uint8_t>& orig,
                                   const TranscodeOptions& options) {
  JxlEncoderPtr enc = JxlEncoderMake(options.memory_manager);
  EXPECT_NE(nullptr, enc.get());
  JxlEncoderFrameSettings* frame_settings =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  EXPECT_NE(nullptr, frame_settings);
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderFrameSettingsSetOption(
                frame_settings, JXL_ENC_FRAME_SETTING_OUTPUT_MODE,
                options.output_mode));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderFrameSettingsSetOption(
                frame_settings, JXL_ENC_FRAME_SETTING_GROUP_ORDER,
                options.group_order));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderFrameSettingsSetOption(
                frame_settings, JXL_ENC_FRAME_SETTING_BUFFERING,
                options.buffering));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderStoreJPEGMetadata(
                enc.get(), options.store_metadata ? JXL_TRUE : JXL_FALSE));
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddJPEGFrame(frame_settings, orig.data(), orig.size()));
  JxlEncoderCloseInput(enc.get());
  return CollectOutput(enc.get(), options.sink);
}

void ExpectJPEGReconstruction(const std::vector<uint8_t>& compressed,
                              const std::vector<uint8_t>& orig) {
  jxl::extras::JXLDecompressParams dparams;
  jxl::test::DefaultAcceptedFormats(dparams);
  std::vector<uint8_t> decoded_jpeg_bytes;
  jxl::extras::PackedPixelFile ppf;
  ASSERT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), dparams,
                             nullptr, &ppf, &decoded_jpeg_bytes));
  EXPECT_EQ(decoded_jpeg_bytes.size(), orig.size());
  EXPECT_EQ(0, memcmp(decoded_jpeg_bytes.data(), orig.data(), orig.size()));
}

struct BoxInfo {
  std::string type;
  size_t header_size = 0;
  size_t data_size = 0;
  const uint8_t* data = nullptr;
};

std::vector<BoxInfo> ParseBoxes(const std::vector<uint8_t>& bytes) {
  std::vector<BoxInfo> boxes;
  size_t pos = 0;
  while (pos + 8 <= bytes.size()) {
    uint64_t box_size = LoadBE32(bytes.data() + pos);
    size_t header_size = 8;
    if (box_size == 1) {
      box_size = LoadBE64(bytes.data() + pos + 8);
      header_size = 16;
    }
    if (box_size == 0) box_size = bytes.size() - pos;
    EXPECT_GE(box_size, header_size);
    EXPECT_LE(pos + box_size, bytes.size());
    if (box_size < header_size || pos + box_size > bytes.size()) break;
    BoxInfo box;
    box.type.assign(reinterpret_cast<const char*>(bytes.data() + pos + 4), 4);
    box.header_size = header_size;
    box.data_size = static_cast<size_t>(box_size) - header_size;
    box.data = bytes.data() + pos + header_size;
    boxes.push_back(box);
    pos += static_cast<size_t>(box_size);
  }
  EXPECT_EQ(pos, bytes.size());
  return boxes;
}

uint32_t FtypMinorVersion(const std::vector<uint8_t>& bytes) {
  for (const BoxInfo& box : ParseBoxes(bytes)) {
    if (box.type == "ftyp") {
      EXPECT_GE(box.data_size, 8u);
      return LoadBE32(box.data + 4);
    }
  }
  ADD_FAILURE() << "no ftyp box found";
  return 0;
}

// Concatenates jxlc/jxlp payloads in jxlp counter order, verifying that
// counters are sequential starting at 0 and that only the last jxlp box
// carries the last-box flag. Returns the codestream bytes.
std::vector<uint8_t> ReassembleCodestream(const std::vector<uint8_t>& bytes) {
  std::vector<std::vector<uint8_t>> by_counter;
  std::vector<bool> last_flags;
  for (const BoxInfo& box : ParseBoxes(bytes)) {
    if (box.type == "jxlc") {
      EXPECT_TRUE(by_counter.empty());
      by_counter.emplace_back(box.data, box.data + box.data_size);
      last_flags.push_back(true);
    } else if (box.type == "jxlp") {
      EXPECT_GE(box.data_size, 4u);
      uint32_t counter = LoadBE32(box.data);
      const bool is_last = (counter & 0x80000000u) != 0;
      counter &= 0x7FFFFFFFu;
      EXPECT_EQ(counter, by_counter.size());
      by_counter.emplace_back(box.data + 4, box.data + box.data_size);
      last_flags.push_back(is_last);
    }
  }
  EXPECT_FALSE(by_counter.empty());
  for (size_t i = 0; i < last_flags.size(); ++i) {
    EXPECT_EQ(last_flags[i], i + 1 == last_flags.size());
  }
  std::vector<uint8_t> codestream;
  for (const auto& part : by_counter) {
    codestream.insert(codestream.end(), part.begin(), part.end());
  }
  return codestream;
}

size_t CountJxlpBoxes(const std::vector<uint8_t>& bytes) {
  size_t count = 0;
  for (const BoxInfo& box : ParseBoxes(bytes)) {
    if (box.type == "jxlp") count++;
  }
  return count;
}

// Memory manager that tracks current and peak bytes in use, modeled on
// tools/tracking_memory_manager.
class ByteTrackingMemoryManager {
 public:
  ByteTrackingMemoryManager() {
    outer_.opaque = this;
    outer_.alloc = &Alloc;
    outer_.free = &Free;
  }
  JxlMemoryManager* get() { return &outer_; }
  size_t peak_bytes() const { return peak_bytes_; }
  size_t total_bytes_allocated() const { return total_bytes_allocated_; }

 private:
  static void* Alloc(void* opaque, size_t size) {
    auto* self = reinterpret_cast<ByteTrackingMemoryManager*>(opaque);
    void* result = malloc(size);
    if (result != nullptr) {
      std::lock_guard<std::mutex> guard(self->mutex_);
      self->allocations_[result] = size;
      self->bytes_in_use_ += size;
      self->total_bytes_allocated_ += size;
      self->peak_bytes_ = std::max(self->peak_bytes_, self->bytes_in_use_);
    }
    return result;
  }
  static void Free(void* opaque, void* address) {
    if (address == nullptr) return;
    auto* self = reinterpret_cast<ByteTrackingMemoryManager*>(opaque);
    {
      std::lock_guard<std::mutex> guard(self->mutex_);
      auto it = self->allocations_.find(address);
      if (it != self->allocations_.end()) {
        self->bytes_in_use_ -= it->second;
        self->allocations_.erase(it);
      }
    }
    free(address);
  }

  JxlMemoryManager outer_;
  std::mutex mutex_;
  std::unordered_map<void*, size_t> allocations_;
  size_t bytes_in_use_ = 0;
  size_t peak_bytes_ = 0;
  size_t total_bytes_allocated_ = 0;
};

// Output processor that starts failing (returns no buffer) once a byte
// budget is exhausted.
class FailingOutputProcessor {
 public:
  explicit FailingOutputProcessor(size_t byte_budget)
      : byte_budget_(byte_budget) {}

  void Install(JxlEncoder* enc) {
    JxlEncoderOutputProcessor processor;
    processor.opaque = this;
    processor.get_buffer =
        METHOD_TO_C_CALLBACK(&FailingOutputProcessor::GetBuffer);
    processor.release_buffer =
        METHOD_TO_C_CALLBACK(&FailingOutputProcessor::ReleaseBuffer);
    processor.seek = METHOD_TO_C_CALLBACK(&FailingOutputProcessor::Seek);
    processor.set_finalized_position =
        METHOD_TO_C_CALLBACK(&FailingOutputProcessor::SetFinalizedPosition);
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetOutputProcessor(enc, processor));
  }

  void* GetBuffer(size_t* size) {
    if (position_ >= byte_budget_) {
      *size = 0;
      return nullptr;
    }
    size_t chunk = std::min(*size, byte_budget_ - position_);
    if (position_ + chunk > output_.size()) {
      output_.resize(position_ + chunk);
    }
    *size = chunk;
    return output_.data() + position_;
  }
  void ReleaseBuffer(size_t written_bytes) { position_ += written_bytes; }
  void Seek(uint64_t position) { position_ = static_cast<size_t>(position); }
  void SetFinalizedPosition(uint64_t) {}

 private:
  size_t byte_budget_;
  size_t position_ = 0;
  std::vector<uint8_t> output_;
};

}  // namespace

// JPEG transcoding must reconstruct bit-exactly and decode to the same
// pixels in every output mode, through every output sink.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGOutputModeReconstructionTest) {
  const std::vector<std::string> jpeg_paths = {
      "jxl/flower/flower.png.im_q85_420.jpg",
      "jxl/flower/flower_cropped.jpg",
      "jxl/flower/flower.png.im_q85_444.jpg",
      "jxl/flower/flower.png.im_q85_420_progr.jpg",
      "jxl/jpeg_reconstruction/1x1_exif_xmp.jpg",
      "jxl/jpeg_reconstruction/bicycles_restarts.jpg",
      "jxl/jpeg_reconstruction/sideways_bench.jpg",
  };
  const std::vector<OutputSink> sinks = {
      OutputSink::kProcessOutput, OutputSink::kProcessOutputSmall,
      OutputSink::kAdapterSeekable, OutputSink::kAdapterTinyBuffers,
      OutputSink::kAdapterNonSeekable,
  };
  for (const std::string& jpeg_path : jpeg_paths) {
    const std::vector<uint8_t> orig = jxl::test::ReadTestData(jpeg_path);
    const std::vector<uint8_t> reference = TranscodeJPEG(orig, {});
    ExpectJPEGReconstruction(reference, orig);
    for (int output_mode : {0, 1, 2}) {
      std::vector<uint8_t> mode_reference;
      for (OutputSink sink : sinks) {
        TranscodeOptions options;
        options.output_mode = output_mode;
        options.sink = sink;
        const std::vector<uint8_t> compressed = TranscodeJPEG(orig, options);
        EXPECT_FALSE(compressed.empty());
        ExpectJPEGReconstruction(compressed, orig);
        EXPECT_TRUE(SameDecodedPixels(reference, compressed));
        if (mode_reference.empty()) {
          mode_reference = compressed;
        } else {
          // The sink must not change the produced bytes.
          EXPECT_EQ(compressed, mode_reference);
        }
      }
    }
  }
}

// For one-shot frames (including JPEG frames), output mode 1 writes the
// canonical header + TOC + sections sequence and therefore produces
// exactly the mode 0 bytes, honoring the group order permutation.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGOutputModeByteIdentityTest) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420.jpg");
  for (int group_order : {0, 1}) {
    TranscodeOptions options0;
    options0.buffering = 0;
    options0.group_order = group_order;
    TranscodeOptions options1 = options0;
    options1.output_mode = 1;
    TranscodeOptions options2 = options0;
    options2.output_mode = 2;
    const std::vector<uint8_t> m0 = TranscodeJPEG(orig, options0);
    const std::vector<uint8_t> m1 = TranscodeJPEG(orig, options1);
    const std::vector<uint8_t> m2 = TranscodeJPEG(orig, options2);
    EXPECT_EQ(m0, m1);
    // The mode 2 boxes reassemble to the mode 0 codestream.
    EXPECT_EQ(ReassembleCodestream(m2), ReassembleCodestream(m0));
    EXPECT_EQ(FtypMinorVersion(m2), 1u);
  }
  // Without stored JPEG metadata, mode 0 is a naked codestream and mode 2
  // reassembles to exactly those bytes.
  TranscodeOptions options0;
  options0.buffering = 0;
  options0.store_metadata = false;
  TranscodeOptions options2 = options0;
  options2.output_mode = 2;
  const std::vector<uint8_t> m0 = TranscodeJPEG(orig, options0);
  const std::vector<uint8_t> m2 = TranscodeJPEG(orig, options2);
  ASSERT_GE(m0.size(), 2u);
  EXPECT_EQ(m0[0], 0xFF);
  EXPECT_EQ(m0[1], 0x0A);
  EXPECT_EQ(ReassembleCodestream(m2), m0);
}

// Mode 2 writes the frame header, TOC, and each section as separate jxlp
// boxes (after the codestream header box), with jbrd before the frame
// boxes when JPEG metadata is stored.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGOutputMode2ContainerTest) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower_cropped.jpg");
  TranscodeOptions options;
  options.output_mode = 2;
  const std::vector<uint8_t> compressed = TranscodeJPEG(orig, options);
  ExpectJPEGReconstruction(compressed, orig);

  const std::vector<BoxInfo> boxes = ParseBoxes(compressed);
  ASSERT_GE(boxes.size(), 4u);
  EXPECT_EQ(boxes[0].type, "JXL ");
  EXPECT_EQ(boxes[1].type, "ftyp");
  EXPECT_EQ(FtypMinorVersion(compressed), 1u);
  // jbrd comes after the codestream header box and before the frame boxes.
  EXPECT_EQ(boxes[2].type, "jxlp");
  EXPECT_EQ(boxes[3].type, "jbrd");
  // 1040x1040: 25 groups in 1 DC group => 28 TOC sections; plus the
  // codestream header, frame header, and TOC boxes.
  EXPECT_EQ(CountJxlpBoxes(compressed), 31u);
  // Counters are sequential and the codestream reassembles (checked inside
  // ReassembleCodestream).
  EXPECT_FALSE(ReassembleCodestream(compressed).empty());

  // A 1x1 JPEG produces a single section.
  const std::vector<uint8_t> orig_1x1 =
      jxl::test::ReadTestData("jxl/jpeg_reconstruction/1x1_exif_xmp.jpg");
  const std::vector<uint8_t> compressed_1x1 = TranscodeJPEG(orig_1x1, options);
  ExpectJPEGReconstruction(compressed_1x1, orig_1x1);
  EXPECT_EQ(CountJxlpBoxes(compressed_1x1), 4u);
}

// Using output mode 2 for a later frame after a mode 0 frame wrote an ftyp
// version 0 container is an API usage error. (If both frames are queued
// before any output is written, the encoder picks ftyp version 1 upfront
// and mode 2 is accepted, so the first frame is flushed first.)
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGOutputMode2AfterV0Test) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower_cropped.jpg");
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  ASSERT_NE(nullptr, enc.get());
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderStoreJPEGMetadata(enc.get(), JXL_TRUE));
  JxlStreamingAdapter adapter(enc.get(), /*return_large_buffers=*/true,
                              /*can_seek=*/true);
  auto add_frame = [&](int output_mode, bool is_last) {
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_OUTPUT_MODE,
                  output_mode));
    JxlFrameHeader frame_header;
    JxlEncoderInitFrameHeader(&frame_header);
    frame_header.duration = 1;
    frame_header.is_last = is_last ? JXL_TRUE : JXL_FALSE;
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetFrameHeader(frame_settings, &frame_header));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderAddJPEGFrame(frame_settings, orig.data(), orig.size()));
  };
  add_frame(0, /*is_last=*/false);
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFlushInput(enc.get()));
  add_frame(2, /*is_last=*/true);
  JxlEncoderCloseInput(enc.get());
  EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderFlushInput(enc.get()));
}

// jxlp counters continue across frames, and multi-frame codestreams
// reassemble to the mode 0 codestream.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGMultiFrameOutputModeTest) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower_cropped.jpg");
  auto encode_two_frames = [&](int output_mode) {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderStoreJPEGMetadata(enc.get(), JXL_TRUE));
    for (int i = 0; i < 2; ++i) {
      JxlEncoderFrameSettings* frame_settings =
          JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
      EXPECT_NE(nullptr, frame_settings);
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderFrameSettingsSetOption(
                    frame_settings, JXL_ENC_FRAME_SETTING_OUTPUT_MODE,
                    output_mode));
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderFrameSettingsSetOption(
                    frame_settings, JXL_ENC_FRAME_SETTING_BUFFERING, 0));
      JxlFrameHeader frame_header;
      JxlEncoderInitFrameHeader(&frame_header);
      frame_header.duration = 100;
      frame_header.is_last = i == 1 ? JXL_TRUE : JXL_FALSE;
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderSetFrameHeader(frame_settings, &frame_header));
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderAddJPEGFrame(frame_settings,
                                                        orig.data(),
                                                        orig.size()));
    }
    JxlEncoderCloseInput(enc.get());
    return CollectOutput(enc.get(), OutputSink::kAdapterSeekable);
  };
  const std::vector<uint8_t> m0 = encode_two_frames(0);
  const std::vector<uint8_t> m2 = encode_two_frames(2);
  EXPECT_TRUE(SameDecodedPixels(m0, m2));
  EXPECT_EQ(ReassembleCodestream(m2), ReassembleCodestream(m0));
}

// A mid-output sink failure is reported as an encoder error.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGOutputProcessorFailureTest) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower_cropped.jpg");
  for (int output_mode : {0, 2}) {
    for (size_t budget : {0u, 1000u}) {
      JxlEncoderPtr enc = JxlEncoderMake(nullptr);
      ASSERT_NE(nullptr, enc.get());
      JxlEncoderFrameSettings* frame_settings =
          JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
      ASSERT_NE(nullptr, frame_settings);
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderFrameSettingsSetOption(
                    frame_settings, JXL_ENC_FRAME_SETTING_OUTPUT_MODE,
                    output_mode));
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderStoreJPEGMetadata(enc.get(), JXL_TRUE));
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderAddJPEGFrame(frame_settings,
                                                        orig.data(),
                                                        orig.size()));
      JxlEncoderCloseInput(enc.get());
      FailingOutputProcessor processor(budget);
      processor.Install(enc.get());
      EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderFlushInput(enc.get()));
    }
  }
}

// Section-streamed output eliminates the full-frame output copy: writing
// through a seekable output processor allocates at least half the
// compressed size fewer bytes in total than the buffered ProcessOutput
// path (which retains the output in internal buffers), and does not
// increase peak memory. (Peak memory itself is dominated by the encode
// working set for this image, so it is asserted as a no-regression bound
// rather than an improvement.)
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JPEGStreamingOutputMemoryTest) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_444.jpg");
  for (int output_mode : {0, 2}) {
    ByteTrackingMemoryManager mm_internal;
    TranscodeOptions options_internal;
    options_internal.output_mode = output_mode;
    options_internal.sink = OutputSink::kProcessOutput;
    options_internal.memory_manager = mm_internal.get();
    const std::vector<uint8_t> compressed_internal =
        TranscodeJPEG(orig, options_internal);

    ByteTrackingMemoryManager mm_external;
    TranscodeOptions options_external;
    options_external.output_mode = output_mode;
    options_external.sink = OutputSink::kAdapterSeekable;
    options_external.memory_manager = mm_external.get();
    const std::vector<uint8_t> compressed_external =
        TranscodeJPEG(orig, options_external);

    EXPECT_EQ(compressed_internal, compressed_external);
    EXPECT_LT(mm_external.total_bytes_allocated() +
                  compressed_external.size() / 2,
              mm_internal.total_bytes_allocated())
        << "mode " << output_mode << ": total_internal="
        << mm_internal.total_bytes_allocated()
        << " total_external=" << mm_external.total_bytes_allocated()
        << " compressed=" << compressed_external.size();
    EXPECT_LE(mm_external.peak_bytes(),
              mm_internal.peak_bytes() + compressed_external.size() / 8)
        << "mode " << output_mode
        << ": peak_internal=" << mm_internal.peak_bytes()
        << " peak_external=" << mm_external.peak_bytes();
  }
}

// The frame index box records codestream offsets; its contents must not
// depend on the output mode (jxlp box headers are excluded from the
// offsets).
TEST(EncodeTest, FrameIndexBoxOutputModeTest) {
  const size_t xsize = 257;
  const size_t ysize = 259;
  JxlPixelFormat pixel_format = {3, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  auto encode_animation = [&](int output_mode) {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderUseContainer(enc.get(), JXL_TRUE));
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
    JxlBasicInfo basic_info;
    JxlEncoderInitBasicInfo(&basic_info);
    basic_info.xsize = xsize;
    basic_info.ysize = ysize;
    basic_info.bits_per_sample = 16;
    basic_info.have_animation = JXL_TRUE;
    basic_info.animation.tps_numerator = 1;
    basic_info.animation.tps_denominator = 1;
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
    JxlColorEncoding color_encoding;
    JxlColorEncodingSetToSRGB(&color_encoding, JXL_FALSE);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
    for (int i = 0; i < 2; ++i) {
      std::vector<uint8_t> pixels =
          jxl::test::GetSomeTestImage(xsize, ysize, 3, i);
      JxlEncoderFrameSettings* frame_settings =
          JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
      EXPECT_NE(nullptr, frame_settings);
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderFrameSettingsSetOption(
                    frame_settings, JXL_ENC_FRAME_SETTING_BUFFERING, 0));
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderFrameSettingsSetOption(
                    frame_settings, JXL_ENC_FRAME_SETTING_OUTPUT_MODE,
                    output_mode));
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFrameSettingsSetOption(
                                     frame_settings, JXL_ENC_FRAME_INDEX_BOX,
                                     1));
      JxlFrameHeader frame_header;
      JxlEncoderInitFrameHeader(&frame_header);
      frame_header.duration = 1;
      frame_header.is_last = i == 1 ? JXL_TRUE : JXL_FALSE;
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderSetFrameHeader(frame_settings, &frame_header));
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                        pixels.data(), pixels.size()));
    }
    JxlEncoderCloseInput(enc.get());
    return CollectOutput(enc.get(), OutputSink::kProcessOutput);
  };
  const std::vector<uint8_t> m0 = encode_animation(0);
  const std::vector<uint8_t> m2 = encode_animation(2);
  EXPECT_TRUE(SameDecodedPixels(m0, m2));
  EXPECT_EQ(ReassembleCodestream(m2), ReassembleCodestream(m0));
  auto jxli_contents = [](const std::vector<uint8_t>& bytes) {
    for (const BoxInfo& box : ParseBoxes(bytes)) {
      if (box.type == "jxli") {
        return std::vector<uint8_t>(box.data, box.data + box.data_size);
      }
    }
    return std::vector<uint8_t>();
  };
  EXPECT_FALSE(jxli_contents(m0).empty());
  EXPECT_EQ(jxli_contents(m0), jxli_contents(m2));
}

// One-shot pixel frames get the same output-mode treatment as JPEG
// frames: mode 1 is byte-identical to mode 0, and mode 2 reassembles to
// the mode 0 codestream. With progressive DC, the DC special frame is
// written as its own jxlp box.
TEST(EncodeTest, OneShotPixelOutputModeTest) {
  const size_t xsize = 257;
  const size_t ysize = 259;
  JxlPixelFormat pixel_format = {3, JXL_TYPE_UINT16, JXL_BIG_ENDIAN, 0};
  std::vector<uint8_t> pixels = jxl::test::GetSomeTestImage(xsize, ysize, 3, 0);
  auto encode_pixels = [&](int output_mode, int progressive_dc) {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    EXPECT_NE(nullptr, enc.get());
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderUseContainer(enc.get(), JXL_TRUE));
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 10));
    JxlBasicInfo basic_info;
    JxlEncoderInitBasicInfo(&basic_info);
    basic_info.xsize = xsize;
    basic_info.ysize = ysize;
    basic_info.bits_per_sample = 16;
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
    JxlColorEncoding color_encoding;
    JxlColorEncodingSetToSRGB(&color_encoding, JXL_FALSE);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    EXPECT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetFrameDistance(frame_settings, 1.0f));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_EFFORT, 3));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_BUFFERING, 0));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_OUTPUT_MODE,
                  output_mode));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_PROGRESSIVE_DC,
                  progressive_dc));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderAddImageFrame(frame_settings, &pixel_format,
                                      pixels.data(), pixels.size()));
    JxlEncoderCloseInput(enc.get());
    return CollectOutput(enc.get(), OutputSink::kAdapterSeekable);
  };
  const std::vector<uint8_t> m0 = encode_pixels(0, 0);
  const std::vector<uint8_t> m1 = encode_pixels(1, 0);
  const std::vector<uint8_t> m2 = encode_pixels(2, 0);
  EXPECT_EQ(m0, m1);
  EXPECT_TRUE(SameDecodedPixels(m0, m2));
  EXPECT_EQ(ReassembleCodestream(m2), ReassembleCodestream(m0));

  const std::vector<uint8_t> m0_dc = encode_pixels(0, 1);
  const std::vector<uint8_t> m2_dc = encode_pixels(2, 1);
  EXPECT_TRUE(SameDecodedPixels(m0_dc, m2_dc));
  EXPECT_EQ(ReassembleCodestream(m2_dc), ReassembleCodestream(m0_dc));
  // The DC special frame adds exactly one jxlp box.
  EXPECT_EQ(CountJxlpBoxes(m2_dc), CountJxlpBoxes(m2) + 1);
}

// The two-phase parse (header phase + rest) must produce exactly the
// same JPEGData as the one-shot ReadJpeg(kReadAll).
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegTwoPhaseParseEquivalenceTest) {
  const char* fixtures[] = {
      "jxl/flower/flower.png.im_q85_420.jpg",
      "jxl/flower/flower.png.im_q85_420_progr.jpg",
      "jxl/flower/flower.png.im_q85_420_R13B.jpg",
      "jxl/flower/flower.png.im_q85_gray.jpg",
      "jxl/jpeg_reconstruction/1x1_exif_xmp.jpg",
      "jxl/jpeg_reconstruction/bicycles_restarts.jpg",
  };
  for (const char* fixture : fixtures) {
    const std::vector<uint8_t> orig = jxl::test::ReadTestData(fixture);
    jxl::jpeg::JPEGData jpg_full;
    ASSERT_TRUE(jxl::jpeg::ReadJpeg(orig.data(), orig.size(),
                                    jxl::jpeg::JpegReadMode::kReadAll,
                                    &jpg_full))
        << fixture;
    jxl::jpeg::JPEGData jpg_two_phase;
    jxl::jpeg::JpegParserState state;
    ASSERT_TRUE(jxl::jpeg::ReadJpegHeaderPhase(orig.data(), orig.size(),
                                               &state, &jpg_two_phase))
        << fixture;
    // Header phase must not have decoded any coefficients yet.
    for (const auto& c : jpg_two_phase.components) {
      EXPECT_TRUE(c.coeffs.empty()) << fixture;
    }
    ASSERT_TRUE(
        jxl::jpeg::ReadJpegRest(orig.data(), orig.size(), &state, &jpg_two_phase))
        << fixture;
    EXPECT_EQ(jpg_full.width, jpg_two_phase.width) << fixture;
    EXPECT_EQ(jpg_full.height, jpg_two_phase.height) << fixture;
    EXPECT_EQ(jpg_full.marker_order, jpg_two_phase.marker_order) << fixture;
    EXPECT_EQ(jpg_full.tail_data, jpg_two_phase.tail_data) << fixture;
    EXPECT_EQ(jpg_full.padding_bits, jpg_two_phase.padding_bits) << fixture;
    EXPECT_EQ(jpg_full.quant.size(), jpg_two_phase.quant.size()) << fixture;
    EXPECT_EQ(jpg_full.huffman_code.size(), jpg_two_phase.huffman_code.size())
        << fixture;
    ASSERT_EQ(jpg_full.components.size(), jpg_two_phase.components.size())
        << fixture;
    for (size_t i = 0; i < jpg_full.components.size(); ++i) {
      EXPECT_EQ(jpg_full.components[i].coeffs, jpg_two_phase.components[i].coeffs)
          << fixture;
      EXPECT_EQ(jpg_full.components[i].quant_idx,
                jpg_two_phase.components[i].quant_idx)
          << fixture;
    }
    ASSERT_EQ(jpg_full.scan_info.size(), jpg_two_phase.scan_info.size())
        << fixture;
    for (size_t i = 0; i < jpg_full.scan_info.size(); ++i) {
      EXPECT_EQ(jpg_full.scan_info[i].reset_points,
                jpg_two_phase.scan_info[i].reset_points)
          << fixture;
      EXPECT_EQ(jpg_full.scan_info[i].extra_zero_runs.size(),
                jpg_two_phase.scan_info[i].extra_zero_runs.size())
          << fixture;
    }
  }
}

JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegScanDecoderResumableTest) {
  // Decoding a scan one MCU row at a time (pausing mid-restart-interval
// where applicable) must produce the same coefficients and scan
// bookkeeping as the one-shot parse.
  struct TestBlockSink : public jxl::jpeg::JpegBlockSink {
    explicit TestBlockSink(jxl::jpeg::JPEGData* jpg) : jpg(jpg) {}
    jxl::jpeg::coeff_t* GetBlock(int comp_idx, int block_x,
                                 int block_y) override {
      auto& c = jpg->components[comp_idx];
      size_t block_idx = static_cast<size_t>(block_y) * c.width_in_blocks +
                         static_cast<size_t>(block_x);
      return &c.coeffs[block_idx * jxl::kDCTBlockSize];
    }
    jxl::jpeg::JPEGData* jpg;
  };

  const char* fixtures[] = {
      "jxl/flower/flower.png.im_q85_420.jpg",
      "jxl/flower/flower.png.im_q85_420_R13B.jpg",
      "jxl/flower/flower.png.im_q85_gray.jpg",
      "jxl/jpeg_reconstruction/bicycles_restarts.jpg",
  };
  for (const char* fixture : fixtures) {
    std::vector<uint8_t> data = jxl::test::ReadTestData(fixture);
    jxl::jpeg::JPEGData ref;
    ASSERT_TRUE(jxl::jpeg::ReadJpeg(data.data(), data.size(),
                                    jxl::jpeg::JpegReadMode::kReadAll, &ref))
        << fixture;
    ASSERT_EQ(ref.scan_info.size(), 1u) << fixture;

    for (int rows_per_call : {1, 3}) {
      jxl::jpeg::JPEGData jpg;
      jxl::jpeg::JpegParserState state;
      ASSERT_TRUE(jxl::jpeg::ReadJpegHeaderPhase(data.data(), data.size(),
                                                 &state, &jpg))
          << fixture;
      for (auto& c : jpg.components) {
        c.coeffs.resize(static_cast<size_t>(c.width_in_blocks) *
                        c.height_in_blocks * jxl::kDCTBlockSize);
      }
      jxl::jpeg::JpegScanDecoder decoder;
      ASSERT_TRUE(decoder.Init(data.data(), data.size(), state.pos,
                               state.dc_huff_lut, state.ac_huff_lut,
                               state.scan_progression, state.is_progressive,
                               &jpg))
          << fixture;
      EXPECT_GT(decoder.mcu_rows_total(), 1) << fixture;
      TestBlockSink sink(&jpg);
      while (!decoder.scan_complete()) {
        ASSERT_TRUE(decoder.DecodeMcuRows(rows_per_call, &sink)) << fixture;
      }
      size_t pos = 0;
      ASSERT_TRUE(decoder.Finish(&pos)) << fixture;
      EXPECT_LE(pos, data.size()) << fixture;

      ASSERT_EQ(jpg.components.size(), ref.components.size()) << fixture;
      for (size_t i = 0; i < jpg.components.size(); ++i) {
        EXPECT_EQ(jpg.components[i].coeffs, ref.components[i].coeffs)
            << fixture << " component " << i;
      }
      EXPECT_EQ(jpg.scan_info[0].reset_points, ref.scan_info[0].reset_points)
          << fixture;
      ASSERT_EQ(jpg.scan_info[0].extra_zero_runs.size(),
                ref.scan_info[0].extra_zero_runs.size())
          << fixture;
      for (size_t i = 0; i < jpg.scan_info[0].extra_zero_runs.size(); ++i) {
        EXPECT_EQ(jpg.scan_info[0].extra_zero_runs[i].block_idx,
                  ref.scan_info[0].extra_zero_runs[i].block_idx)
            << fixture;
        EXPECT_EQ(jpg.scan_info[0].extra_zero_runs[i].num_extra_zero_runs,
                  ref.scan_info[0].extra_zero_runs[i].num_extra_zero_runs)
            << fixture;
      }
      EXPECT_EQ(jpg.padding_bits, ref.padding_bits) << fixture;
      EXPECT_EQ(jpg.has_zero_padding_bit, ref.has_zero_padding_bit) << fixture;
    }
  }
}

JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegPrePassTest) {
  const std::vector<uint8_t> seq =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420.jpg");
  jxl::jpeg::JpegPrePass prepass;
  ASSERT_TRUE(jxl::jpeg::ScanJpegMarkers(seq.data(), seq.size(), &prepass));
  EXPECT_TRUE(prepass.complete);
  EXPECT_EQ(prepass.num_scans, 1);
  EXPECT_EQ(prepass.sof_marker, 0xc0);
  EXPECT_FALSE(prepass.markers_after_first_scan);

  const std::vector<uint8_t> progr =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420_progr.jpg");
  ASSERT_TRUE(jxl::jpeg::ScanJpegMarkers(progr.data(), progr.size(), &prepass));
  EXPECT_TRUE(prepass.complete);
  EXPECT_GT(prepass.num_scans, 1);
  EXPECT_EQ(prepass.sof_marker, 0xc2);
  EXPECT_TRUE(prepass.markers_after_first_scan);

  // Truncated stream: walk reports incomplete instead of failing.
  std::vector<uint8_t> truncated(seq.begin(), seq.begin() + seq.size() / 2);
  ASSERT_TRUE(
      jxl::jpeg::ScanJpegMarkers(truncated.data(), truncated.size(), &prepass));
  EXPECT_FALSE(prepass.complete);

  // Not a JPEG at all.
  const std::vector<uint8_t> garbage = {1, 2, 3, 4};
  EXPECT_FALSE(
      jxl::jpeg::ScanJpegMarkers(garbage.data(), garbage.size(), &prepass));
}

bool GateForJPEG(const std::vector<uint8_t>& jpeg, jxl::CompressParams cparams,
                 bool store_metadata, size_t num_extra_channels = 0) {
  jxl::jpeg::JpegPrePass prepass;
  EXPECT_TRUE(jxl::jpeg::ScanJpegMarkers(jpeg.data(), jpeg.size(), &prepass));
  jxl::jpeg::JPEGData jpeg_data;
  jxl::jpeg::JpegParserState state;
  EXPECT_TRUE(jxl::jpeg::ReadJpegHeaderPhase(jpeg.data(), jpeg.size(), &state,
                                             &jpeg_data));
  return jxl::CanStreamJpegFrame(cparams, jpeg_data.width, jpeg_data.height,
                                 jpeg_data, prepass, state.is_progressive,
                                 store_metadata, num_extra_channels);
}

JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegStreamingGateTest) {
  const std::vector<uint8_t> f420 =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420.jpg");
  const std::vector<uint8_t> progr =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420_progr.jpg");
  const std::vector<uint8_t> cropped =
      jxl::test::ReadTestData("jxl/flower/flower_cropped.jpg");
  const std::vector<uint8_t> cmyk =
      jxl::test::ReadTestData("jxl/flower/flower_small.cmyk.jpg");
  const std::vector<uint8_t> tiny =
      jxl::test::ReadTestData("jxl/jpeg_reconstruction/1x1_exif_xmp.jpg");

  jxl::CompressParams cparams;
  cparams.buffering = 2;
  cparams.output_mode = 0;
  EXPECT_TRUE(GateForJPEG(f420, cparams, /*store_metadata=*/false));
  EXPECT_TRUE(GateForJPEG(f420, cparams, /*store_metadata=*/true));
  EXPECT_TRUE(GateForJPEG(cropped, cparams, /*store_metadata=*/false));
  EXPECT_FALSE(GateForJPEG(progr, cparams, /*store_metadata=*/false));
  EXPECT_FALSE(GateForJPEG(cmyk, cparams, /*store_metadata=*/false));
  EXPECT_FALSE(GateForJPEG(tiny, cparams, /*store_metadata=*/false));
  EXPECT_FALSE(GateForJPEG(f420, cparams, /*store_metadata=*/false,
                           /*num_extra_channels=*/1));

  cparams.buffering = 0;
  EXPECT_FALSE(GateForJPEG(f420, cparams, /*store_metadata=*/false));

  // buffering=1 requires a dimension above 2048.
  cparams.buffering = 1;
  EXPECT_TRUE(GateForJPEG(f420, cparams, /*store_metadata=*/false));
  EXPECT_FALSE(GateForJPEG(cropped, cparams, /*store_metadata=*/false));

  // Stored metadata falls back for streamed output modes.
  cparams.buffering = 2;
  cparams.output_mode = 1;
  EXPECT_FALSE(GateForJPEG(f420, cparams, /*store_metadata=*/true));
  EXPECT_TRUE(GateForJPEG(f420, cparams, /*store_metadata=*/false));
  cparams.output_mode = 2;
  EXPECT_FALSE(GateForJPEG(f420, cparams, /*store_metadata=*/true));
  // buffering=3 resolves output mode -1 to 1.
  cparams.buffering = 3;
  cparams.output_mode = -1;
  EXPECT_FALSE(GateForJPEG(f420, cparams, /*store_metadata=*/true));

  // Scan-structure conditions, isolated by mutating the header parse.
  jxl::jpeg::JpegPrePass prepass;
  ASSERT_TRUE(jxl::jpeg::ScanJpegMarkers(f420.data(), f420.size(), &prepass));
  jxl::jpeg::JPEGData jpeg_data;
  jxl::jpeg::JpegParserState state;
  ASSERT_TRUE(jxl::jpeg::ReadJpegHeaderPhase(f420.data(), f420.size(), &state,
                                             &jpeg_data));
  cparams.buffering = 2;
  cparams.output_mode = 0;
  auto gate = [&]() {
    return jxl::CanStreamJpegFrame(cparams, jpeg_data.width, jpeg_data.height,
                                   jpeg_data, prepass, state.is_progressive,
                                   /*store_jpeg_metadata=*/false, 0);
  };
  EXPECT_TRUE(gate());
  jpeg_data.scan_info[0].num_components = 1;  // non-interleaved
  EXPECT_FALSE(gate());
  jpeg_data.scan_info[0].num_components = jpeg_data.components.size();
  jpeg_data.scan_info[0].Ss = 1;  // partial scan
  EXPECT_FALSE(gate());
}

// The gate decision is recorded but band streaming is not enabled yet, so
// buffering must not change output bytes or error timing.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegBufferingFallbackIdentityTest) {
  // Gate-rejected inputs must produce byte-identical output with and
  // without buffering: progressive (multi-scan) inputs in every output
  // mode, and a streamable shape with stored JPEG metadata in output
  // modes 1/2.
  const char* fixtures[] = {
      "jxl/flower/flower.png.im_q85_420_progr.jpg",
      "jxl/jpeg_reconstruction/1x1_exif_xmp.jpg",
  };
  for (const char* fixture : fixtures) {
    const std::vector<uint8_t> orig = jxl::test::ReadTestData(fixture);
    for (int output_mode : {0, 1, 2}) {
      TranscodeOptions options;
      options.output_mode = output_mode;
      options.buffering = 0;
      const std::vector<uint8_t> buffered = TranscodeJPEG(orig, options);
      options.buffering = 2;
      const std::vector<uint8_t> streamed = TranscodeJPEG(orig, options);
      EXPECT_EQ(buffered, streamed) << fixture << " mode " << output_mode;
      ExpectJPEGReconstruction(streamed, orig);
    }
  }
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420.jpg");
  for (int output_mode : {1, 2}) {
    TranscodeOptions options;
    options.output_mode = output_mode;
    options.buffering = 0;
    const std::vector<uint8_t> buffered = TranscodeJPEG(orig, options);
    options.buffering = 2;
    const std::vector<uint8_t> streamed = TranscodeJPEG(orig, options);
    EXPECT_EQ(buffered, streamed) << "metadata mode " << output_mode;
    ExpectJPEGReconstruction(streamed, orig);
  }
}

// Streamed transcoding of gate-eligible JPEGs: decoded pixels and JPEG
// reconstruction must match the one-shot transcode in every output mode.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegStreamingTranscodeTest) {
  const char* fixtures[] = {
      "jxl/flower/flower.png.im_q85_420.jpg",       // 2 DC groups
      "jxl/flower/flower_cropped.jpg",              // 1 DC group
      "jxl/flower/flower.png.im_q85_420_R13B.jpg",  // restart intervals
      "jxl/flower/flower.png.im_q85_gray.jpg",      // grayscale
      "jxl/flower/flower.png.im_q85_444.jpg",       // CfL path
      "jxl/flower/flower.png.im_q85_422.jpg",
  };
  for (const char* fixture : fixtures) {
    const std::vector<uint8_t> orig = jxl::test::ReadTestData(fixture);
    TranscodeOptions reference_options;
    reference_options.buffering = 0;
    const std::vector<uint8_t> reference =
        TranscodeJPEG(orig, reference_options);
    for (int output_mode : {0, 1, 2}) {
      TranscodeOptions options;
      options.output_mode = output_mode;
      options.buffering = 2;
      // Stored metadata only streams in output mode 0 (gate rule).
      options.store_metadata = (output_mode == 0);
      const std::vector<uint8_t> streamed = TranscodeJPEG(orig, options);
      EXPECT_TRUE(SameDecodedPixels(streamed, reference))
          << fixture << " mode " << output_mode;
      if (options.store_metadata) {
        ExpectJPEGReconstruction(streamed, orig);
      }
    }
  }
}

// With a single DC group, streamed transcoding runs one full-frame patch
// with the one-shot globals: the frame header must be identical, and
// decoded pixels and JPEG reconstruction must match the one-shot
// transcode exactly (which, reconstruction being an exact function of
// the decoded coefficients, proves coefficient equality). Section bytes
// themselves differ legitimately: streaming uses budgeted histogram
// encoding and local modular trees.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegStreamingSinglePatchTest) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower_cropped.jpg");
  auto jxlp_payloads = [](const std::vector<uint8_t>& bytes)
      -> std::vector<std::vector<uint8_t>> {
    std::vector<std::vector<uint8_t>> payloads;
    for (const BoxInfo& box : ParseBoxes(bytes)) {
      if (box.type != "jxlp") continue;
      uint32_t counter = LoadBE32(box.data) & 0x7FFFFFFFu;
      if (counter >= payloads.size()) payloads.resize(counter + 1);
      payloads[counter].assign(box.data + 4, box.data + box.data_size);
    }
    return payloads;
  };
  TranscodeOptions options;
  options.output_mode = 2;
  options.store_metadata = false;
  options.buffering = 0;
  const std::vector<uint8_t> one_shot_bytes = TranscodeJPEG(orig, options);
  options.buffering = 2;
  const std::vector<uint8_t> streamed_bytes = TranscodeJPEG(orig, options);
  const std::vector<std::vector<uint8_t>> one_shot =
      jxlp_payloads(one_shot_bytes);
  const std::vector<std::vector<uint8_t>> streamed =
      jxlp_payloads(streamed_bytes);
  ASSERT_EQ(streamed.size(), one_shot.size());
  ASSERT_GE(one_shot.size(), 2u);
  // Payload 1 is the frame header.
  EXPECT_EQ(streamed[1], one_shot[1]);
  EXPECT_TRUE(SameDecodedPixels(streamed_bytes, one_shot_bytes));

  TranscodeOptions recon_options;
  recon_options.buffering = 2;
  ExpectJPEGReconstruction(TranscodeJPEG(orig, recon_options), orig);
}

// Centerfirst group order with streamed transcoding over multiple DC
// groups.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegStreamingCenterfirstTest) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420.jpg");
  TranscodeOptions reference_options;
  reference_options.buffering = 0;
  reference_options.group_order = 1;
  const std::vector<uint8_t> reference = TranscodeJPEG(orig, reference_options);
  for (int output_mode : {0, 1, 2}) {
    TranscodeOptions options;
    options.output_mode = output_mode;
    options.group_order = 1;
    options.buffering = 2;
    options.store_metadata = (output_mode == 0);
    const std::vector<uint8_t> streamed = TranscodeJPEG(orig, options);
    EXPECT_TRUE(SameDecodedPixels(streamed, reference))
        << "mode " << output_mode;
    if (options.store_metadata) {
      ExpectJPEGReconstruction(streamed, orig);
    }
  }
}

// Band-streamed transcoding of a tall generated JPEG (six DC-group
// rows): decoded pixels and reconstruction match the one-shot
// transcode, and peak tracked memory stays well below the one-shot
// peak because whole-frame coefficients are never retained.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegBandStreamingMemoryTest) {
  const size_t xsize = 800;
  const size_t ysize = 12000;
  jxl::extras::PackedPixelFile ppf;
  ppf.info.xsize = xsize;
  ppf.info.ysize = ysize;
  ppf.info.num_color_channels = 3;
  ppf.info.bits_per_sample = 8;
  ppf.info.uses_original_profile = JXL_TRUE;
  JxlColorEncodingSetToSRGB(&ppf.color_encoding, JXL_FALSE);
  const JxlPixelFormat format{3, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
  JXL_TEST_ASSIGN_OR_DIE(jxl::extras::PackedFrame frame,
                         jxl::extras::PackedFrame::Create(xsize, ysize,
                                                          format));
  uint8_t* pixels = static_cast<uint8_t*>(frame.color.pixels());
  for (size_t y = 0; y < ysize; ++y) {
    for (size_t x = 0; x < xsize; ++x) {
      const uint8_t v = static_cast<uint8_t>((x * 3 + y * 5) % 251);
      uint8_t* p = pixels + (y * xsize + x) * 3;
      p[0] = v;
      p[1] = static_cast<uint8_t>((v * 2) % 256);
      p[2] = static_cast<uint8_t>(255 - v);
    }
  }
  ppf.frames.emplace_back(std::move(frame));
  auto jpeg_encoder = jxl::extras::GetJPEGEncoder();
  if (jpeg_encoder == nullptr) {
    GTEST_SKIP() << "JPEG encoder not available in this build";
  }
  jxl::extras::EncodedImage encoded;
  ASSERT_TRUE(jpeg_encoder->Encode(ppf, &encoded, nullptr));
  ASSERT_EQ(encoded.bitstreams.size(), 1u);
  const std::vector<uint8_t>& jpeg = encoded.bitstreams[0];

  auto encode_with_tracking = [&](int buffering, size_t* peak) {
    ByteTrackingMemoryManager tracking;
    TranscodeOptions options;
    options.buffering = buffering;
    options.output_mode = 1;
    options.store_metadata = false;
    options.sink = OutputSink::kAdapterSeekable;
    options.memory_manager = tracking.get();
    std::vector<uint8_t> out = TranscodeJPEG(jpeg, options);
    *peak = tracking.peak_bytes();
    return out;
  };
  size_t peak_oneshot = 0;
  size_t peak_streamed = 0;
  const std::vector<uint8_t> oneshot = encode_with_tracking(0, &peak_oneshot);
  const std::vector<uint8_t> streamed = encode_with_tracking(2, &peak_streamed);
  EXPECT_TRUE(SameDecodedPixels(streamed, oneshot));
  EXPECT_LT(peak_streamed, peak_oneshot / 2)
      << "streamed peak " << peak_streamed << " vs one-shot peak "
      << peak_oneshot;

  // Reconstruction through the deferred-jbrd path (mode 0, metadata).
  TranscodeOptions options;
  options.buffering = 2;
  ExpectJPEGReconstruction(TranscodeJPEG(jpeg, options), jpeg);
}

// With band-streamed transcoding, entropy-data errors surface at
// JxlEncoderProcessOutput instead of JxlEncoderAddJPEGFrame; the
// one-shot fallback keeps the Add-time error.

// Two-pass band-streamed transcoding matches the one-shot density:
// streamed output is within 0.2% of the one-shot size on the photo
// fixtures, with identical pixels and JPEG reconstruction. At slow
// effort tiers (LZ77 histograms) the single-pass streaming path is
// used instead and must still transcode correctly.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegTwoPassDensityParityTest) {
  const char* fixtures[] = {
      "jxl/flower/flower.png.im_q85_420.jpg",
      "jxl/flower/flower.png.im_q85_444.jpg",
      "jxl/flower/flower.png.im_q85_420_R13B.jpg",
      "jxl/flower/flower.png.im_q85_gray.jpg",
  };
  for (const char* fixture : fixtures) {
    const std::vector<uint8_t> orig = jxl::test::ReadTestData(fixture);
    TranscodeOptions opt_oneshot;
    opt_oneshot.buffering = 0;
    const std::vector<uint8_t> oneshot = TranscodeJPEG(orig, opt_oneshot);
    ASSERT_FALSE(oneshot.empty()) << fixture;
    TranscodeOptions opt_streamed;
    opt_streamed.buffering = 2;
    const std::vector<uint8_t> streamed = TranscodeJPEG(orig, opt_streamed);
    ASSERT_FALSE(streamed.empty()) << fixture;
    EXPECT_LE(streamed.size() * 1000, oneshot.size() * 1002) << fixture;
    EXPECT_TRUE(SameDecodedPixels(oneshot, streamed)) << fixture;
    ExpectJPEGReconstruction(streamed, orig);
    // Slow effort tier: two-pass is disabled (LZ77 histograms), the
    // single-pass streaming path still applies.
    TranscodeOptions opt_slow = opt_streamed;
    opt_slow.effort = 1;
    const std::vector<uint8_t> slow = TranscodeJPEG(orig, opt_slow);
    ASSERT_FALSE(slow.empty()) << fixture;
    EXPECT_TRUE(SameDecodedPixels(oneshot, slow)) << fixture;
    ExpectJPEGReconstruction(slow, orig);
  }
}

JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegBandErrorTimingTest) {
  std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420_R13B.jpg");
  // Corrupt the first restart marker's index (D0 -> D1). The marker
  // pre-pass still sees a structurally complete stream, so the
  // streaming gate approves it; the scan decoder rejects the restart
  // sequence when it reaches the marker.
  size_t rst_pos = orig.size();
  for (size_t i = 2; i + 1 < orig.size(); ++i) {
    if (orig[i] != 0xff) continue;
    const uint8_t marker = orig[i + 1];
    if (marker == 0x00 || marker == 0xff) continue;
    if (marker >= 0xd0 && marker <= 0xd7) {
      rst_pos = i;
      break;
    }
    if (marker == 0xda) {
      // Skip the SOS segment header; entropy data follows.
      const size_t seg_len =
          (static_cast<size_t>(orig[i + 2]) << 8) | orig[i + 3];
      i += 1 + seg_len;
      continue;
    }
    if (marker == 0xd9) break;
    const size_t seg_len =
        (static_cast<size_t>(orig[i + 2]) << 8) | orig[i + 3];
    i += 1 + seg_len;
  }
  ASSERT_LT(rst_pos, orig.size());
  ASSERT_EQ(orig[rst_pos + 1], 0xd0);
  orig[rst_pos + 1] = 0xd1;

  auto try_encode = [&](int buffering, bool* add_ok, bool* output_ok) {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_NE(nullptr, enc.get());
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderFrameSettingsSetOption(
                  frame_settings, JXL_ENC_FRAME_SETTING_BUFFERING, buffering));
    *add_ok = JxlEncoderAddJPEGFrame(frame_settings, orig.data(),
                                     orig.size()) == JXL_ENC_SUCCESS;
    *output_ok = false;
    if (!*add_ok) return;
    JxlEncoderCloseInput(enc.get());
    std::vector<uint8_t> out(65536);
    uint8_t* next_out = out.data();
    size_t avail_out = out.size();
    JxlEncoderStatus status = JXL_ENC_NEED_MORE_OUTPUT;
    while (status == JXL_ENC_NEED_MORE_OUTPUT) {
      status = JxlEncoderProcessOutput(enc.get(), &next_out, &avail_out);
      if (avail_out == 0) {
        const size_t offset = next_out - out.data();
        out.resize(out.size() * 2);
        next_out = out.data() + offset;
        avail_out = out.size() - offset;
      }
    }
    *output_ok = (status == JXL_ENC_SUCCESS);
  };

  bool add_ok = false;
  bool output_ok = false;
  try_encode(0, &add_ok, &output_ok);
  EXPECT_FALSE(add_ok);
  try_encode(2, &add_ok, &output_ok);
  EXPECT_TRUE(add_ok);
  EXPECT_FALSE(output_ok);
}

JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegAddErrorTimingTest) {
  const std::vector<uint8_t> orig =
      jxl::test::ReadTestData("jxl/flower/flower_cropped.jpg");
  // Truncated mid-scan and mid-header inputs must fail at AddJPEGFrame,
  // for gate-eligible shapes and fallback shapes alike.
  for (size_t cut : {orig.size() / 2, size_t{100}}) {
    for (int buffering : {0, 2}) {
      JxlEncoderPtr enc = JxlEncoderMake(nullptr);
      ASSERT_NE(nullptr, enc.get());
      JxlEncoderFrameSettings* frame_settings =
          JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
      ASSERT_NE(nullptr, frame_settings);
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderFrameSettingsSetOption(
                    frame_settings, JXL_ENC_FRAME_SETTING_BUFFERING, buffering));
      EXPECT_EQ(JXL_ENC_ERROR,
                JxlEncoderAddJPEGFrame(frame_settings, orig.data(), cut))
          << "cut=" << cut << " buffering=" << buffering;
    }
  }
}

// With two JPEG frames queued before any output is processed, the jbrd
// box must carry the first frame's reconstruction data (the decoder's
// JPEG reconstruction refers to the first frame), not the second's.
JXL_TRANSCODE_JPEG_TEST(EncodeTest, JpegMultiFrameMetadataTest) {
  const std::vector<uint8_t> orig1 =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_420.jpg");
  const std::vector<uint8_t> orig2 =
      jxl::test::ReadTestData("jxl/flower/flower.png.im_q85_444.jpg");
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  ASSERT_NE(nullptr, enc.get());
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderStoreJPEGMetadata(enc.get(), JXL_TRUE));
  JxlBasicInfo basic_info;
  JxlEncoderInitBasicInfo(&basic_info);
  basic_info.xsize = 2268;
  basic_info.ysize = 1512;
  basic_info.uses_original_profile = JXL_TRUE;
  basic_info.have_animation = JXL_TRUE;
  basic_info.animation.tps_numerator = 1;
  basic_info.animation.tps_denominator = 1;
  basic_info.animation.num_loops = 0;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
  const std::vector<uint8_t>* frames[] = {&orig1, &orig2};
  for (size_t i = 0; i < 2; ++i) {
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_NE(nullptr, frame_settings);
    JxlFrameHeader frame_header;
    JxlEncoderInitFrameHeader(&frame_header);
    frame_header.duration = 1;
    frame_header.is_last = (i == 1) ? JXL_TRUE : JXL_FALSE;
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetFrameHeader(frame_settings, &frame_header));
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderAddJPEGFrame(frame_settings, frames[i]->data(),
                                     frames[i]->size()));
  }
  JxlEncoderCloseInput(enc.get());
  const std::vector<uint8_t> compressed =
      CollectOutput(enc.get(), OutputSink::kAdapterSeekable);

  // Exactly one jbrd box.
  size_t num_jbrd = 0;
  for (const BoxInfo& box : ParseBoxes(compressed)) {
    if (box.type == "jbrd") num_jbrd++;
  }
  EXPECT_EQ(num_jbrd, 1u);

  // The first frame reconstructs to the first JPEG, and both frames
  // decode.
  jxl::extras::JXLDecompressParams dparams;
  jxl::test::DefaultAcceptedFormats(dparams);
  std::vector<uint8_t> decoded_jpeg_bytes;
  jxl::extras::PackedPixelFile ppf;
  ASSERT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), dparams,
                             nullptr, &ppf, &decoded_jpeg_bytes));
  EXPECT_EQ(decoded_jpeg_bytes, orig1);
  // Pixel decoding sees both frames.
  jxl::extras::PackedPixelFile ppf_pixels;
  ASSERT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), dparams,
                             nullptr, &ppf_pixels, nullptr));
  EXPECT_EQ(ppf_pixels.frames.size(), 2u);
}

TEST(EncodeTest, StripAlphaSetting) {
  auto encode_rgba = [](bool opaque, int strip_alpha, float distance,
                        bool animation = false, size_t num_frames = 1,
                        bool with_box = false) -> uint32_t {
    size_t xsize = 16;
    size_t ysize = 16;
    std::vector<uint8_t> pixels(xsize * ysize * 4);
    for (size_t y = 0; y < ysize; ++y) {
      for (size_t x = 0; x < xsize; ++x) {
        size_t idx = (y * xsize + x) * 4;
        pixels[idx + 0] = 120;
        pixels[idx + 1] = 130;
        pixels[idx + 2] = 140;
        pixels[idx + 3] = opaque ? 255 : (x == 0 && y == 0 ? 128 : 255);
      }
    }

    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    JxlEncoderFrameSettings* fs =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);

    JxlBasicInfo basic_info;
    JxlEncoderInitBasicInfo(&basic_info);
    basic_info.xsize = xsize;
    basic_info.ysize = ysize;
    basic_info.bits_per_sample = 8;
    basic_info.num_color_channels = 3;
    basic_info.num_extra_channels = 1;
    basic_info.alpha_bits = 8;
    if (animation) {
      basic_info.have_animation = JXL_TRUE;
    }
    if (distance == 0.0f) {
      basic_info.uses_original_profile = JXL_TRUE;
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameLossless(fs, JXL_TRUE));
    } else {
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameDistance(fs, distance));
    }
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));

    JxlColorEncoding color_encoding;
    JxlColorEncodingSetToSRGB(&color_encoding, /*is_gray=*/JXL_FALSE);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetColorEncoding(enc.get(), &color_encoding));

    JxlExtraChannelInfo extra_channel_info;
    JxlEncoderInitExtraChannelInfo(JXL_CHANNEL_ALPHA, &extra_channel_info);
    extra_channel_info.bits_per_sample = 8;
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetExtraChannelInfo(enc.get(), 0, &extra_channel_info));

    if (strip_alpha != -1) {
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderFrameSettingsSetOption(
                    fs, JXL_ENC_FRAME_SETTING_STRIP_ALPHA, strip_alpha));
    }

    if (with_box) {
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderUseBoxes(enc.get()));
      std::vector<uint8_t> exif_data = {1, 2, 3, 4};
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderAddBox(enc.get(), "Exif", exif_data.data(),
                                 exif_data.size(), JXL_FALSE));
      JxlEncoderCloseBoxes(enc.get());
    }

    JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
    for (size_t f = 0; f < num_frames; ++f) {
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderAddImageFrame(fs, &pixel_format, pixels.data(),
                                        pixels.size()));
    }
    JxlEncoderCloseFrames(enc.get());

    std::vector<uint8_t> compressed(64);
    uint8_t* next_out = compressed.data();
    size_t avail_out = compressed.size();
    ProcessEncoder(enc.get(), compressed, next_out, avail_out);

    // Decode to check basic info
    JxlDecoderPtr dec = JxlDecoderMake(nullptr);
    EXPECT_EQ(JXL_DEC_SUCCESS,
              JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_BASIC_INFO));
    JxlDecoderSetInput(dec.get(), compressed.data(), compressed.size());
    JxlDecoderCloseInput(dec.get());

    JxlBasicInfo decoded_info = {};
    for (;;) {
      JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());
      if (status == JXL_DEC_BASIC_INFO) {
        EXPECT_EQ(JXL_DEC_SUCCESS,
                  JxlDecoderGetBasicInfo(dec.get(), &decoded_info));
        break;
      }
      if (status == JXL_DEC_SUCCESS || status == JXL_DEC_ERROR) break;
    }
    return decoded_info.num_extra_channels;
  };

  // Opaque image.
  EXPECT_EQ(
      0u, encode_rgba(/*opaque=*/true, /*strip_alpha=*/-1, /*distance=*/1.0f));
  EXPECT_EQ(
      1u, encode_rgba(/*opaque=*/true, /*strip_alpha=*/-1, /*distance=*/0.0f));
  EXPECT_EQ(1u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/0, /*distance=*/1.0f));
  EXPECT_EQ(0u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/2, /*distance=*/0.0f));
  EXPECT_EQ(0u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/1, /*distance=*/0.0f));

  // Transparent image.
  EXPECT_EQ(
      1u, encode_rgba(/*opaque=*/false, /*strip_alpha=*/-1, /*distance=*/1.0f));
  EXPECT_EQ(
      1u, encode_rgba(/*opaque=*/false, /*strip_alpha=*/2, /*distance=*/1.0f));
  EXPECT_EQ(
      0u, encode_rgba(/*opaque=*/false, /*strip_alpha=*/1, /*distance=*/1.0f));

  // Metadata boxes preceding image frames.
  EXPECT_EQ(0u, encode_rgba(
                    /*opaque=*/true, /*strip_alpha=*/-1, /*distance=*/1.0f,
                    /*animation=*/false, /*num_frames=*/1, /*with_box=*/true));
  EXPECT_EQ(1u, encode_rgba(
                    /*opaque=*/true, /*strip_alpha=*/0, /*distance=*/1.0f,
                    /*animation=*/false, /*num_frames=*/1, /*with_box=*/true));

  // Animation and multi-frame images.
  EXPECT_EQ(1u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/-1, /*distance=*/1.0f,
                        /*animation=*/true));
  EXPECT_EQ(1u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/2, /*distance=*/1.0f,
                        /*animation=*/true));
  EXPECT_EQ(0u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/1, /*distance=*/1.0f,
                        /*animation=*/true));
  EXPECT_EQ(1u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/-1, /*distance=*/1.0f,
                        /*animation=*/false, /*num_frames=*/2));
  EXPECT_EQ(1u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/2, /*distance=*/1.0f,
                        /*animation=*/false, /*num_frames=*/2));
  EXPECT_EQ(0u,
            encode_rgba(/*opaque=*/true, /*strip_alpha=*/1, /*distance=*/1.0f,
                        /*animation=*/false, /*num_frames=*/2));

  // Interleaved RGBA passed without declaring extra channels in basic_info.
  {
    auto encode_undeclared = [](int strip_alpha) -> JxlEncoderStatus {
      std::vector<uint8_t> pixels(16 * 16 * 4, 255);
      JxlEncoderPtr enc = JxlEncoderMake(nullptr);
      JxlEncoderFrameSettings* fs =
          JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
      JxlBasicInfo basic_info;
      JxlEncoderInitBasicInfo(&basic_info);
      basic_info.xsize = 16;
      basic_info.ysize = 16;
      basic_info.num_color_channels = 3;
      basic_info.num_extra_channels = 0;
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderSetBasicInfo(enc.get(), &basic_info));
      JxlColorEncoding color_encoding;
      JxlColorEncodingSetToSRGB(&color_encoding, /*is_gray=*/JXL_FALSE);
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
      if (strip_alpha != -1) {
        EXPECT_EQ(JXL_ENC_SUCCESS,
                  JxlEncoderFrameSettingsSetOption(
                      fs, JXL_ENC_FRAME_SETTING_STRIP_ALPHA, strip_alpha));
      }
      JxlPixelFormat pixel_format = {4, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
      return JxlEncoderAddImageFrame(fs, &pixel_format, pixels.data(),
                                     pixels.size());
    };
    EXPECT_EQ(JXL_ENC_SUCCESS, encode_undeclared(1));
    EXPECT_EQ(JXL_ENC_ERROR, encode_undeclared(0));
    EXPECT_EQ(JXL_ENC_ERROR, encode_undeclared(2));
    EXPECT_EQ(JXL_ENC_ERROR, encode_undeclared(-1));
  }

  // Float32 alpha exactness test.
  {
    auto encode_float = [](float alpha_val, int strip_alpha) -> uint32_t {
      std::vector<float> pixels(16 * 16 * 4, 0.5f);
      for (size_t i = 3; i < pixels.size(); i += 4) pixels[i] = alpha_val;
      JxlEncoderPtr enc = JxlEncoderMake(nullptr);
      JxlEncoderFrameSettings* fs =
          JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
      JxlBasicInfo basic_info;
      JxlEncoderInitBasicInfo(&basic_info);
      basic_info.xsize = 16;
      basic_info.ysize = 16;
      basic_info.bits_per_sample = 32;
      basic_info.exponent_bits_per_sample = 8;
      basic_info.num_color_channels = 3;
      basic_info.num_extra_channels = 1;
      basic_info.alpha_bits = 32;
      basic_info.alpha_exponent_bits = 8;
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameDistance(fs, 1.0f));
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderSetBasicInfo(enc.get(), &basic_info));
      JxlColorEncoding color_encoding;
      JxlColorEncodingSetToSRGB(&color_encoding, /*is_gray=*/JXL_FALSE);
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderSetColorEncoding(enc.get(), &color_encoding));
      JxlExtraChannelInfo extra_channel_info;
      JxlEncoderInitExtraChannelInfo(JXL_CHANNEL_ALPHA, &extra_channel_info);
      extra_channel_info.bits_per_sample = 32;
      extra_channel_info.exponent_bits_per_sample = 8;
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetExtraChannelInfo(
                                     enc.get(), 0, &extra_channel_info));
      if (strip_alpha != -1) {
        EXPECT_EQ(JXL_ENC_SUCCESS,
                  JxlEncoderFrameSettingsSetOption(
                      fs, JXL_ENC_FRAME_SETTING_STRIP_ALPHA, strip_alpha));
      }
      JxlPixelFormat pixel_format = {4, JXL_TYPE_FLOAT, JXL_NATIVE_ENDIAN, 0};
      EXPECT_EQ(JXL_ENC_SUCCESS,
                JxlEncoderAddImageFrame(fs, &pixel_format, pixels.data(),
                                        pixels.size() * sizeof(float)));
      JxlEncoderCloseFrames(enc.get());
      std::vector<uint8_t> compressed(64);
      uint8_t* next_out = compressed.data();
      size_t avail_out = compressed.size();
      ProcessEncoder(enc.get(), compressed, next_out, avail_out);
      JxlDecoderPtr dec = JxlDecoderMake(nullptr);
      EXPECT_EQ(JXL_DEC_SUCCESS,
                JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_BASIC_INFO));
      JxlDecoderSetInput(dec.get(), compressed.data(), compressed.size());
      JxlDecoderCloseInput(dec.get());
      JxlBasicInfo decoded_info = {};
      for (;;) {
        JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());
        if (status == JXL_DEC_BASIC_INFO) {
          EXPECT_EQ(JXL_DEC_SUCCESS,
                    JxlDecoderGetBasicInfo(dec.get(), &decoded_info));
          break;
        }
        if (status == JXL_DEC_SUCCESS || status == JXL_DEC_ERROR) break;
      }
      return decoded_info.num_extra_channels;
    };
    EXPECT_EQ(0u, encode_float(1.0f, 2));
    EXPECT_EQ(1u, encode_float(0.999995f, 2));
  }
}

TEST(EncodeTest, RejectInvalidColorEncodingTest) {
  auto make_encoder = [](uint32_t num_color_channels) {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    JxlBasicInfo basic_info;
    JxlEncoderInitBasicInfo(&basic_info);
    basic_info.xsize = 4;
    basic_info.ysize = 4;
    basic_info.num_color_channels = num_color_channels;
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &basic_info));
    return enc;
  };

  JxlColorEncoding srgb;
  JxlColorEncodingSetToSRGB(&srgb, /*is_gray=*/JXL_FALSE);

  // Null pointer.
  {
    JxlEncoderPtr enc = make_encoder(3);
    EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetColorEncoding(enc.get(), nullptr));
    EXPECT_EQ(JXL_ENC_ERR_API_USAGE, JxlEncoderGetError(enc.get()));
    // Subsequent valid call must still succeed.
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetColorEncoding(enc.get(), &srgb));
  }

  // JXL_COLOR_SPACE_UNKNOWN without an ICC profile cannot be serialized.
  {
    JxlEncoderPtr enc = make_encoder(3);
    JxlColorEncoding ce = srgb;
    ce.color_space = JXL_COLOR_SPACE_UNKNOWN;
    EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetColorEncoding(enc.get(), &ce));
    EXPECT_EQ(JXL_ENC_ERR_API_USAGE, JxlEncoderGetError(enc.get()));
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetColorEncoding(enc.get(), &srgb));
  }

  // JXL_TRANSFER_FUNCTION_UNKNOWN without an ICC profile cannot be serialized.
  {
    JxlEncoderPtr enc = make_encoder(3);
    JxlColorEncoding ce = srgb;
    ce.transfer_function = JXL_TRANSFER_FUNCTION_UNKNOWN;
    EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetColorEncoding(enc.get(), &ce));
    EXPECT_EQ(JXL_ENC_ERR_API_USAGE, JxlEncoderGetError(enc.get()));
  }

  // NaN gamma.
  {
    JxlEncoderPtr enc = make_encoder(3);
    JxlColorEncoding ce = srgb;
    ce.transfer_function = JXL_TRANSFER_FUNCTION_GAMMA;
    ce.gamma = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetColorEncoding(enc.get(), &ce));
  }

  // XYB only supports perceptual rendering intent.
  for (JxlRenderingIntent intent :
       {JXL_RENDERING_INTENT_RELATIVE, JXL_RENDERING_INTENT_SATURATION,
        JXL_RENDERING_INTENT_ABSOLUTE}) {
    JxlEncoderPtr enc = make_encoder(3);
    JxlColorEncoding ce = srgb;
    ce.color_space = JXL_COLOR_SPACE_XYB;
    ce.rendering_intent = intent;
    EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetColorEncoding(enc.get(), &ce));
    EXPECT_EQ(JXL_ENC_ERR_API_USAGE, JxlEncoderGetError(enc.get()));
  }

  // XYB with perceptual intent must succeed (even when producing output).
  {
    JxlEncoderPtr enc = make_encoder(3);
    JxlColorEncoding ce = srgb;
    ce.color_space = JXL_COLOR_SPACE_XYB;
    ce.rendering_intent = JXL_RENDERING_INTENT_PERCEPTUAL;
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetColorEncoding(enc.get(), &ce));
    JxlEncoderFrameSettings* fs =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    JxlPixelFormat fmt = {3, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
    std::vector<uint8_t> pixels(4 * 4 * 3, 128);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderAddImageFrame(fs, &fmt, pixels.data(), pixels.size()));
    JxlEncoderCloseInput(enc.get());
    std::vector<uint8_t> out(64);
    uint8_t* next_out = out.data();
    size_t avail_out = out.size();
    ProcessEncoder(enc.get(), out, next_out, avail_out);
  }

  // Degenerate custom primaries (zero determinant -> cannot create ICC).
  {
    JxlEncoderPtr enc = make_encoder(3);
    JxlColorEncoding ce = srgb;
    ce.primaries = JXL_PRIMARIES_CUSTOM;
    ce.primaries_red_xy[0] = 0.5;
    ce.primaries_red_xy[1] = 0.5;
    ce.primaries_green_xy[0] = 0.5;
    ce.primaries_green_xy[1] = 0.5;
    ce.primaries_blue_xy[0] = 0.5;
    ce.primaries_blue_xy[1] = 0.5;
    EXPECT_EQ(JXL_ENC_ERROR, JxlEncoderSetColorEncoding(enc.get(), &ce));
  }
}

TEST(EncodeTest, LossyVarDCTExtremeFloat32Test) {
  constexpr size_t kSize = 32;
  const float kMax = std::numeric_limits<float>::max();
  const float kInf = std::numeric_limits<float>::infinity();
  const float kNan = std::numeric_limits<float>::quiet_NaN();
  const float kDenorm = std::numeric_limits<float>::denorm_min();

  auto try_encode = [&](JxlColorSpace cs, JxlTransferFunction tf,
                        const std::vector<float>& pixels, bool lossless,
                        int patches, int effort) -> JxlEncoderStatus {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    JxlBasicInfo info;
    JxlEncoderInitBasicInfo(&info);
    info.xsize = kSize;
    info.ysize = kSize;
    info.bits_per_sample = 32;
    info.exponent_bits_per_sample = 8;
    info.num_color_channels = (cs == JXL_COLOR_SPACE_GRAY) ? 1 : 3;
    info.uses_original_profile = TO_JXL_BOOL(lossless);
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &info));

    JxlColorEncoding ce = {};
    ce.color_space = cs;
    ce.white_point = JXL_WHITE_POINT_D65;
    ce.primaries = JXL_PRIMARIES_SRGB;
    ce.transfer_function = tf;
    ce.gamma = 0.45;
    ce.rendering_intent = JXL_RENDERING_INTENT_PERCEPTUAL;
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetColorEncoding(enc.get(), &ce));

    JxlEncoderFrameSettings* fs =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetFrameLossless(fs, TO_JXL_BOOL(lossless)));
    if (!lossless) {
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameDistance(fs, 1.0f));
    }
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFrameSettingsSetOption(
                                   fs, JXL_ENC_FRAME_SETTING_EFFORT, effort));
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFrameSettingsSetOption(
                                   fs, JXL_ENC_FRAME_SETTING_PATCHES, patches));
    JxlPixelFormat fmt = {info.num_color_channels, JXL_TYPE_FLOAT,
                          JXL_NATIVE_ENDIAN, 0};
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderAddImageFrame(fs, &fmt, pixels.data(),
                                      pixels.size() * sizeof(float)));
    JxlEncoderCloseInput(enc.get());
    std::vector<uint8_t> out(4096);
    for (;;) {
      uint8_t* next_out = out.data();
      size_t avail_out = out.size();
      JxlEncoderStatus st =
          JxlEncoderProcessOutput(enc.get(), &next_out, &avail_out);
      if (st != JXL_ENC_NEED_MORE_OUTPUT) return st;
    }
  };

  // Mixed extreme finite float32 patterns triggering nonlinear transfer
  // function overflow to Inf/NaN in ToXYB() and RatioOfDerivatives overflow.
  const float kPattern[] = {0.0f, -0.0f, kDenorm, -kDenorm, 0.5f, -0.5f,
                            1.0f, -1.0f, 1e15f,   -1e15f,   kMax, -kMax};
  constexpr size_t kPatternLen = sizeof(kPattern) / sizeof(kPattern[0]);
  std::vector<float> extreme_rgb(kSize * kSize * 3);
  for (size_t i = 0; i < extreme_rgb.size(); ++i) {
    extreme_rgb[i] = kPattern[i % kPatternLen];
  }
  for (JxlTransferFunction tf :
       {JXL_TRANSFER_FUNCTION_LINEAR, JXL_TRANSFER_FUNCTION_SRGB,
        JXL_TRANSFER_FUNCTION_PQ, JXL_TRANSFER_FUNCTION_HLG}) {
    EXPECT_EQ(JXL_ENC_ERROR,
              try_encode(JXL_COLOR_SPACE_RGB, tf, extreme_rgb,
                         /*lossless=*/false, /*patches=*/1, /*effort=*/7));
  }
  // 709, DCI, and GAMMA are linearized through the CMS backend: skcms overflows
  // +/-FLT_MAX to Inf/NaN (returning JXL_ENC_ERROR), whereas lcms2 clamps
  // out-of-range float inputs to finite values and succeeds cleanly.
  for (JxlTransferFunction tf :
       {JXL_TRANSFER_FUNCTION_709, JXL_TRANSFER_FUNCTION_DCI,
        JXL_TRANSFER_FUNCTION_GAMMA}) {
    const JxlEncoderStatus status =
        try_encode(JXL_COLOR_SPACE_RGB, tf, extreme_rgb,
                   /*lossless=*/false, /*patches=*/1, /*effort=*/7);
    EXPECT_TRUE(status == JXL_ENC_ERROR || status == JXL_ENC_SUCCESS)
        << "status=" << status << " tf=" << tf;
  }

  // Non-finite linear inputs (NaN / +/-Inf) fail cleanly in lossy VarDCT
  // across buffering/effort levels without UBSan crashes or debug aborts.
  std::vector<float> nonfinite_rgb(kSize * kSize * 3, 0.5f);
  nonfinite_rgb[0] = kNan;
  nonfinite_rgb[3] = kInf;
  nonfinite_rgb[6] = -kInf;
  for (int effort : {1, 3, 7}) {
    EXPECT_EQ(
        JXL_ENC_ERROR,
        try_encode(JXL_COLOR_SPACE_RGB, JXL_TRANSFER_FUNCTION_LINEAR,
                   nonfinite_rgb, /*lossless=*/false, /*patches=*/1, effort));
  }

  // Lossless modular must still accept positive extreme/non-finite float32
  // samples with patches enabled (exercises PatchColorspaceInfo::Quantize).
  std::vector<float> lossless_pos(kSize * kSize * 3, 0.5f);
  lossless_pos[0] = kNan;
  lossless_pos[3] = kInf;
  lossless_pos[6] = kMax;
  EXPECT_EQ(JXL_ENC_SUCCESS,
            try_encode(JXL_COLOR_SPACE_RGB, JXL_TRANSFER_FUNCTION_LINEAR,
                       lossless_pos, /*lossless=*/true, /*patches=*/1,
                       /*effort=*/7));
}
