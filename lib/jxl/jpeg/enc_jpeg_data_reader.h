// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Functions for reading a jpeg byte stream into a JPEGData object.

#ifndef LIB_JXL_JPEG_ENC_JPEG_DATA_READER_H_
#define LIB_JXL_JPEG_ENC_JPEG_DATA_READER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "lib/jxl/base/status.h"
#include "lib/jxl/jpeg/enc_jpeg_huffman_decode.h"
#include "lib/jxl/jpeg/jpeg_data.h"

namespace jxl {
namespace jpeg {

enum class JpegReadMode {
  kReadHeader,  // only basic headers
  kReadTables,  // headers and tables (quant, Huffman, ...)
  kReadAll,     // everything
};

// Parses the JPEG stream contained in data[*pos ... len) and fills in *jpg with
// the parsed information.
// If mode is kReadHeader, it fills in only the image dimensions in *jpg.
// Returns false if the data is not valid JPEG, or if it contains an unsupported
// JPEG feature.
Status ReadJpeg(const uint8_t* data, size_t len, JpegReadMode mode,
                JPEGData* jpg);

// Result of a structural marker walk over a JPEG stream (ScanJpegMarkers).
// The walk mirrors ReadJpeg's marker search exactly, but performs no
// semantic validation and never decodes entropy data, so it can run before
// any parse decision (e.g. the streaming gate in enc_frame.cc).
struct JpegPrePass {
  // True if the walk reached the EOI marker with every segment and scan
  // boundary consistent with the buffer bounds. Truncated or inconsistent
  // streams leave this false; such streams are left to ReadJpeg to reject
  // with its usual errors.
  bool complete = false;
  // Number of SOS markers found.
  int num_scans = 0;
  // First SOF marker byte (0xc0, 0xc1, 0xc2, ...), or 0 if none was found.
  int sof_marker = 0;
  // True if any marker other than EOI appears after the first scan's
  // entropy data (e.g. a second scan, or APP/DQT/DHT segments after the
  // scan). Header information for such streams is not fully known until
  // the whole file is parsed.
  bool markers_after_first_scan = false;
};

// Walks the markers of the JPEG stream in data[0..len) and fills *out.
// Returns false only if data does not start with an SOI marker; structural
// problems after that are reported through out->complete instead of an
// error, so callers can fall back to ReadJpeg for the authoritative error.
Status ScanJpegMarkers(const uint8_t* data, size_t len, JpegPrePass* out);

// Parser state carried between ReadJpegHeaderPhase and ReadJpegRest.
// Default-construct one per stream and pass it to both calls; do not
// inspect or modify the fields between the calls.
struct JpegParserState {
  bool started = false;
  size_t pos = 0;
  std::vector<HuffmanTableEntry> dc_huff_lut;
  std::vector<HuffmanTableEntry> ac_huff_lut;
  bool found_sof = false;
  bool found_sos = false;
  bool found_dri = false;
  bool is_progressive = false;
  uint16_t scan_progression[kMaxComponents][kDCTBlockSize] = {{0}};
};

// Parses markers through the first SOS header (tables, components, APP/COM
// segments, first scan_info) and stops with the parser positioned at the
// first scan's entropy data. On success, *jpg holds the header skeleton:
// dimensions, components, quant/Huffman tables, APP/COM data, marker order
// up to the SOS, and scan_info[0]; coefficients and scan-derived state are
// not filled. Fails with the same errors ReadJpeg would report for the
// header portion of the stream. ReadJpegRest must be called with the same
// state to complete the parse.
Status ReadJpegHeaderPhase(const uint8_t* data, size_t len,
                           JpegParserState* state, JPEGData* jpg);

// Completes a parse started by ReadJpegHeaderPhase: decodes the first
// scan, parses any remaining markers and scans, and runs the same
// supplemental checks as ReadJpeg with kReadAll. After a successful call,
// *jpg is identical to the result of ReadJpeg(kReadAll).
Status ReadJpegRest(const uint8_t* data, size_t len, JpegParserState* state,
                    JPEGData* jpg);

// Maps each component's quant_idx from quantization table id to the
// table's position in jpg->quant (the fixup FinishJpegParse performs at
// the end of a full parse). Band-streamed transcoding runs it right
// after the header phase so that header-class errors keep their
// Add-time timing; it must run exactly once per stream.
Status JpegFixupIndexes(JPEGData* jpg);

// Completes a parse whose first scan was decoded band by band with
// JpegScanDecoder (already finished): parses the remaining markers and
// runs the supplemental checks of FinishJpegParse, except the index
// fixup, which band-streamed transcoding performs earlier via
// JpegFixupIndexes. The stream must have a single scan (the band
// pipeline's gate guarantees this).
Status FinishJpegBandParse(const uint8_t* data, size_t len,
                           JpegParserState* state, JPEGData* jpg);

// Helper structure to read bits from the entropy coded data segment.
struct BitReaderState {
  BitReaderState(const uint8_t* data, const size_t len, size_t pos)
      : data_(data), len_(len) {
    Reset(pos);
  }

  void Reset(size_t pos) {
    pos_ = pos;
    val_ = 0;
    bits_left_ = 0;
    next_marker_pos_ = len_ - 2;
    FillBitWindow();
  }

  // Returns the next byte and skips the 0xff/0x00 escape sequences.
  uint8_t GetNextByte() {
    if (pos_ >= next_marker_pos_) {
      ++pos_;
      return 0;
    }
    uint8_t c = data_[pos_++];
    if (c == 0xff) {
      uint8_t escape = data_[pos_];
      if (escape == 0) {
        ++pos_;
      } else {
        // 0xff was followed by a non-zero byte, which means that we found the
        // start of the next marker segment.
        next_marker_pos_ = pos_ - 1;
      }
    }
    return c;
  }

  void FillBitWindow() {
    if (bits_left_ <= 16) {
      while (bits_left_ <= 56) {
        val_ <<= 8;
        val_ |= static_cast<uint64_t>(GetNextByte());
        bits_left_ += 8;
      }
    }
  }

  int ReadBits(int nbits) {
    FillBitWindow();
    uint64_t val = (val_ >> (bits_left_ - nbits)) & ((1ULL << nbits) - 1);
    bits_left_ -= nbits;
    return val;
  }

  // Sets *pos to the next stream position where parsing should continue.
  // Enqueue the padding bits seen (0 or 1).
  // Returns false if there is inconsistent or invalid padding or the stream
  // ended too early.
  bool FinishStream(JPEGData* jpg, size_t* pos) {
    int npadbits = bits_left_ & 7;
    if (npadbits > 0) {
      uint64_t padmask = (1ULL << npadbits) - 1;
      uint64_t padbits = (val_ >> (bits_left_ - npadbits)) & padmask;
      if (padbits != padmask) {
        jpg->has_zero_padding_bit = true;
      }
      for (int i = npadbits - 1; i >= 0; --i) {
        jpg->padding_bits.push_back((padbits >> i) & 1);
      }
    }
    // Give back some bytes that we did not use.
    int unused_bytes_left = bits_left_ >> 3;
    while (unused_bytes_left-- > 0) {
      --pos_;
      // If we give back a 0 byte, we need to check if it was a 0xff/0x00 escape
      // sequence, and if yes, we need to give back one more byte.
      if (pos_ < next_marker_pos_ && data_[pos_] == 0 &&
          data_[pos_ - 1] == 0xff) {
        --pos_;
      }
    }
    if (pos_ > next_marker_pos_) {
      // Data ran out before the scan was complete.
      return JXL_FAILURE("Unexpected end of scan.");
    }
    *pos = pos_;
    return true;
  }

  const uint8_t* data_;
  const size_t len_;
  size_t pos_;
  uint64_t val_;
  int bits_left_;
  size_t next_marker_pos_;
};

// Destination for blocks decoded by JpegScanDecoder.
class JpegBlockSink {
 public:
  virtual ~JpegBlockSink() = default;

  // Returns the destination for the kDCTBlockSize coefficients of block
  // (block_x, block_y) of component comp_idx, in raster block coordinates.
  // For first scans (Ah == 0) the returned block must be zero-initialized;
  // the decoder writes only the coefficients present in the stream. For
  // refinement scans (Ah > 0) it must hold the block's current
  // coefficients, which are refined in place.
  virtual coeff_t* GetBlock(int comp_idx, int block_x, int block_y) = 0;
};

// Resumable decoder for one JPEG scan's entropy data. Decodes MCU rows on
// demand into a JpegBlockSink; all scan state (bit reader, DC predictors,
// restart and end-of-block-run state, scan bookkeeping) persists between
// DecodeMcuRows calls, so decoding can pause at any MCU-row boundary,
// including in the middle of a restart interval. Restart points and extra
// zero runs are recorded in the scan's JPEGScanInfo exactly as in the
// one-shot scan decode.
class JpegScanDecoder {
 public:
  // Prepares decoding of the most recently parsed scan
  // (jpg->scan_info.back(), filled by the SOS parse) whose entropy data
  // starts at data[pos]. Validates the scan progression exactly like the
  // one-shot scan decode. The LUT vectors and *jpg must outlive the
  // decoder.
  Status Init(const uint8_t* data, size_t len, size_t pos,
              const std::vector<HuffmanTableEntry>& dc_huff_lut,
              const std::vector<HuffmanTableEntry>& ac_huff_lut,
              uint16_t scan_progression[kMaxComponents][kDCTBlockSize],
              bool is_progressive, JPEGData* jpg);

  // Decodes up to num_rows MCU rows (fewer at the end of the scan) into
  // sink. May be called repeatedly until scan_complete().
  Status DecodeMcuRows(int num_rows, JpegBlockSink* sink);

  // Finishes a completely decoded scan: end-of-block-run and padding
  // checks, and sets *pos to the next marker. Must only be called when
  // scan_complete(); the padding bookkeeping it performs is not valid at
  // a mid-scan pause.
  Status Finish(size_t* pos);

  bool scan_complete() const { return mcu_y_ >= mcu_rows_; }
  int mcu_rows_total() const { return mcu_rows_; }
  int mcu_row() const { return mcu_y_; }

 private:
  const uint8_t* data_ = nullptr;
  size_t len_ = 0;
  JPEGData* jpg_ = nullptr;
  size_t scan_info_idx_ = 0;
  const std::vector<HuffmanTableEntry>* dc_huff_lut_ = nullptr;
  const std::vector<HuffmanTableEntry>* ac_huff_lut_ = nullptr;
  std::unique_ptr<BitReaderState> br_;
  bool is_interleaved_ = false;
  int mcu_rows_ = 0;
  int mcus_per_row_ = 0;
  int mcu_y_ = 0;
  coeff_t last_dc_coeff_[kMaxComponents] = {0};
  int restarts_to_go_ = 0;
  int next_restart_marker_ = 0;
  int eobrun_ = -1;
  int block_scan_index_ = 0;
  int Al_ = 0;
  int Ah_ = 0;
  int Ss_ = 0;
  int Se_ = 63;
};

}  // namespace jpeg
}  // namespace jxl

#endif  // LIB_JXL_JPEG_ENC_JPEG_DATA_READER_H_
