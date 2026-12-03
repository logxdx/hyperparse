#pragma once
// Layout regions saved as images (hyperparse --extract, the server's extract=): which region roles
// (layout_class.h), file names, and the PNG / base64 encoders.
//
// Groups: "images" = pictures (photos, diagrams), charts (V4), chemical structures and stamps, the regions
// hp has no text form for; "tables" = tables; "formulas" = display formulas; "all" = the three groups. Any
// D-FINE class name, V4 class name or role name works too ("code-block", "title", "chart", ...): its crop is
// saved, its text stays text.
// In the Markdown the image classes become ![...](file) links where they stand in the reading order
// (their inside text then leaves the prose); a table gets its ![table](file) link right before its
// parsed table; a formula keeps its LaTeX, its crop listed with the page's images.

#include <cstdint>
#include <string>

#include "layout_class.h"

namespace hp {

using ExtractMask = uint32_t;  // bit i = Role i (layout_class.h)
inline ExtractMask role_bit(Role r) { return ExtractMask{1} << static_cast<int>(r); }

// Comma-separated groups or class names (case-insensitive; '-', '_' and spaces ignored);
// "" or "none" = nothing. Throws std::invalid_argument naming an unknown item.
ExtractMask parse_extract(const std::string &spec);
// The roles the "images" group stands for: linked in the Markdown when extracted.
inline bool is_image_class(Role r) { return is_image_role(r); }
// File-name slug of a role: "picture", "table", "formula", "chemical-structure", "code-block", "chart", ...
std::string extract_kind(Role r);
// Packed BGR rows (`stride` bytes apart) -> PNG, 8-bit RGB.
std::string encode_png_bgr(const uint8_t *bgr, int w, int h, size_t stride);
std::string base64(const std::string &bytes);

}  // namespace hp
