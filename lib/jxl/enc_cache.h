// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#ifndef LIB_JXL_ENC_CACHE_H_
#define LIB_JXL_ENC_CACHE_H_

#include <jxl/cms_interface.h>
#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "lib/jxl/base/data_parallel.h"
#include "lib/jxl/base/rect.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/dct_util.h"
#include "lib/jxl/enc_ans.h"
#include "lib/jxl/enc_coeff_order.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/enc_params.h"
#include "lib/jxl/enc_progressive_split.h"
#include "lib/jxl/frame_header.h"
#include "lib/jxl/image.h"
#include "lib/jxl/passes_state.h"
#include "lib/jxl/quant_weights.h"

namespace jxl {

struct AuxOut;

// Frame-global JPEG transcoding state, computed once per frame (on the
// first patch in streaming mode) and reused by every patch conversion:
// quant table conversion, DC thresholds and the block context map (the
// latter two live in PassesSharedState::block_ctx_map).
struct JpegTranscodeGlobals {
  // Per-channel quant table ratios for chroma-from-luma, in JXL channel
  // order, transposed layout (kDCTBlockSize entries per channel).
  std::vector<int32_t> scaled_qtable;
  std::array<int32_t, 3> qt_dc = {};
  float dcquantization_r[3] = {};
  // JXL channel -> JPEG component index.
  std::array<int, 3> jpeg_c_map = {};
  bool dc_zero = false;
  bool use_cfl = false;
};

// Contains encoder state.
struct PassesEncoderState {
  explicit PassesEncoderState(JxlMemoryManager* memory_manager)
      : shared(memory_manager) {}

  PassesSharedState shared;

  bool streaming_mode = false;
  bool initialize_global_state = true;
  size_t dc_group_index = 0;

  // Band-streamed JPEG transcoding with two-pass density parity:
  // statistics sweeps precompute the DC thresholds, coefficient
  // orders, and AC entropy codes of the one-shot transcode.
  bool jpeg_two_pass = false;
  // Statistics sweep mode: 0 = encode, 1 = accumulate zero counts,
  // 2 = accumulate token histograms.
  int jpeg_stats_mode = 0;
  CoeffOrderZeroCounter* jpeg_zero_counter = nullptr;
  std::vector<Histogram>* jpeg_hist_builder = nullptr;
  std::vector<TokenValueStats>* jpeg_value_stats = nullptr;
  size_t* jpeg_total_tokens = nullptr;
  // Whole-image luma DC histogram (2048 entries), valid when
  // jpeg_dc_counts_valid.
  std::vector<uint32_t> jpeg_dc_counts;
  bool jpeg_dc_counts_valid = false;
  // Whole-frame chroma-from-luma tile maps cached across the
  // statistics/encode sweeps of band-streamed JPEG transcoding
  // (the CfL search is tile-local and deterministic, so recomputing
  // it per sweep is wasted work). Sized
  // jpeg_cfl_tiles_x * jpeg_cfl_tiles_y when populated.
  std::vector<int8_t> jpeg_cfl_ytox;
  std::vector<int8_t> jpeg_cfl_ytob;
  size_t jpeg_cfl_tiles_x = 0;
  size_t jpeg_cfl_tiles_y = 0;
  // Per-DC-group flags: the cached tiles for that group have been
  // computed (the cache is populated patch by patch during the
  // first sweep, so a group may only copy after its own store).
  std::vector<char> jpeg_cfl_done;
  // num_groups of the currently allocated coeffs ACImages, for
  // allocation reuse across patches/sweeps (0 = none allocated).
  size_t jpeg_coeffs_num_groups = 0;

  // Per-pass DCT coefficients for the image. One row per group.
  std::vector<std::unique_ptr<ACImage>> coeffs;

  // Raw data for special (reference+DC) frames.
  std::vector<std::unique_ptr<BitWriter>> special_frames;

  // For splitting into passes.
  ProgressiveSplitter progressive_splitter;

  CompressParams cparams;

  struct PassData {
    std::vector<std::vector<Token>> ac_tokens;
    std::vector<uint8_t> context_map;
    EntropyEncodingData codes;
  };

  std::vector<PassData> passes;
  std::vector<size_t> histogram_idx;

  // Block sizes seen so far.
  uint32_t used_acs = 0;
  // Coefficient orders that are non-default.
  std::vector<uint32_t> used_orders;

  // Multiplier to be applied to the quant matrices of the x channel.
  float x_qm_multiplier = 1.0f;
  float b_qm_multiplier = 1.0f;

  ImageF initial_quant_masking1x1;

  // JPEG transcoding globals; set on first use for JPEG frames.
  std::unique_ptr<JpegTranscodeGlobals> jpeg_globals;

  JxlMemoryManager* memory_manager() const { return shared.memory_manager; }
};

// Initialize per-frame information.
class ModularFrameEncoder;
Status InitializePassesEncoder(const FrameHeader& frame_header,
                               const Image3F& opsin, const Rect& rect,
                               const JxlCmsInterface& cms, ThreadPool* pool,
                               PassesEncoderState* passes_enc_state,
                               ModularFrameEncoder* modular_frame_encoder,
                               AuxOut* aux_out);

Status ComputeACMetadata(ThreadPool* pool, PassesEncoderState* enc_state,
                         ModularFrameEncoder* modular_frame_encoder);

}  // namespace jxl

#endif  // LIB_JXL_ENC_CACHE_H_
