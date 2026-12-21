// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Functions for reading a jpeg byte stream into a JPEGData object.

#ifndef LIB_JXL_JPEG_ENC_JPEG_DATA_READER_H_
#define LIB_JXL_JPEG_ENC_JPEG_DATA_READER_H_

#include <cstddef>
#include <cstdint>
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

}  // namespace jpeg
}  // namespace jxl

#endif  // LIB_JXL_JPEG_ENC_JPEG_DATA_READER_H_
