#pragma once
// Layout regions saved as images (hyperparse --extract, the server's extract=): which D-FINE classes,
// file names, and the PNG / base64 encoders.
//
// Groups: "images" = Picture (photos, charts, diagrams), Chemical Structure and Stamp, the regions
// hp has no text form for; "tables" = Table; "formulas" = Formula; "all" = the three groups. Any
// D-FINE class name works too ("code-block", "title", ...): its crop is saved, its text stays text.
// In the Markdown the image classes become ![...](file) links where they stand in the reading order
// (their inside text then leaves the prose); a table gets its ![table](file) link right before its
// parsed table; a formula keeps its LaTeX, its crop listed with the page's images.

#include <cstdint>
#include <string>

namespace hp {

using ExtractMask = uint32_t;  // bit i = D-FINE class i (kDfineLabels)

// Comma-separated groups or class names (case-insensitive; '-', '_' and spaces ignored);
// "" or "none" = nothing. Throws std::invalid_argument naming an unknown item.
ExtractMask parse_extract(const std::string &spec);
// The D-FINE classes the "images" group stands for: linked in the Markdown when extracted.
bool is_image_class(int cls);
// File-name slug of a class: "picture", "table", "formula", "chemical-structure", ...
std::string extract_kind(int cls);
// Packed BGR rows (`stride` bytes apart) -> PNG, 8-bit RGB.
std::string encode_png_bgr(const uint8_t *bgr, int w, int h, size_t stride);
std::string base64(const std::string &bytes);

}  // namespace hp
