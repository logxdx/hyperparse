#include "extract.h"

#include <cctype>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <zlib.h>

#include "dfine_layout.h"

namespace hp {
namespace {

std::string squash(std::string_view s) {  // lower case, no '-', '_' or spaces
  std::string o;
  for (char c : s)
    if (c != '-' && c != '_' && c != ' ') o.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return o;
}

// A D-FINE class name, V4 class name or role name -> its role (-1: unknown).
int role_id(std::string_view name) {
  const std::string want = squash(name);
  for (size_t i = 0; i < kDfineLabels.size(); ++i)
    if (squash(kDfineLabels[i]) == want) return static_cast<int>(dfine_role(static_cast<int>(i)));
  for (size_t i = 0; i < kPPLabels.size(); ++i)
    if (squash(kPPLabels[i]) == want) return static_cast<int>(pp_role(static_cast<int>(i), 0.f, 1.f));
  for (size_t i = 0; i < kRoleNames.size(); ++i)
    if (squash(kRoleNames[i]) == want) return static_cast<int>(i);
  return -1;
}

ExtractMask bit(Role r) { return role_bit(r); }

void put32(std::string &s, uint32_t v) {
  for (int k = 3; k >= 0; --k) s.push_back(static_cast<char>((v >> (8 * k)) & 0xff));
}

void chunk(std::string &png, const char *type, const std::string &data) {
  put32(png, static_cast<uint32_t>(data.size()));
  const size_t at = png.size();
  png.append(type, 4);
  png += data;
  const uLong crc = crc32(0L, reinterpret_cast<const Bytef *>(png.data() + at), static_cast<uInt>(4 + data.size()));
  put32(png, static_cast<uint32_t>(crc));
}

}  // namespace

ExtractMask parse_extract(const std::string &spec) {
  const ExtractMask images = bit(Role::kPicture) | bit(Role::kChart) | bit(Role::kChem) | bit(Role::kStamp);
  ExtractMask m = 0;
  size_t p = 0;
  while (p <= spec.size()) {
    size_t q = spec.find(',', p);
    if (q == std::string::npos) q = spec.size();
    const std::string item = squash(std::string_view(spec).substr(p, q - p));
    p = q + 1;
    if (item.empty() || item == "none") continue;
    if (item == "images" || item == "image" || item == "pictures") m |= images;
    else if (item == "tables") m |= bit(Role::kTable);
    else if (item == "formulas") m |= bit(Role::kFormula);
    else if (item == "all") m |= images | bit(Role::kTable) | bit(Role::kFormula);
    else if (item == "code") m |= bit(Role::kCode);
    else if (const int c = role_id(item); c >= 0) m |= ExtractMask{1} << c;
    else
      throw std::invalid_argument("extract: unknown \"" + item +
                                  "\" (images, tables, formulas, all, or a layout class: picture, table, formula, "
                                  "chemical-structure, stamp, code-block, title, text, caption, footnote, "
                                  "page-header, page-footer; V4: chart, seal, doc-title, ...)");
  }
  return m;
}

std::string extract_kind(Role r) {
  if (r == Role::kCode) return "code-block";  // D-FINE's slug
  std::string s;
  for (char c : role_name(r)) s.push_back(c == '_' ? '-' : c);
  return s;
}

std::string encode_png_bgr(const uint8_t *bgr, int w, int h, size_t stride) {
  // Rows with filter "Up" (byte 2): photographs and flat document graphics both compress well.
  const size_t row = static_cast<size_t>(w) * 3;
  std::string raw;
  raw.resize((row + 1) * static_cast<size_t>(h));
  std::vector<uint8_t> prev(row, 0), cur(row);
  for (int y = 0; y < h; ++y) {
    const uint8_t *s = bgr + static_cast<size_t>(y) * stride;
    for (int x = 0; x < w; ++x) cur[3 * x] = s[3 * x + 2], cur[3 * x + 1] = s[3 * x + 1], cur[3 * x + 2] = s[3 * x];
    char *o = raw.data() + static_cast<size_t>(y) * (row + 1);
    o[0] = 2;
    for (size_t k = 0; k < row; ++k) o[1 + k] = static_cast<char>(cur[k] - prev[k]);
    prev.swap(cur);
  }
  uLongf zn = compressBound(static_cast<uLong>(raw.size()));
  std::string z(zn, '\0');
  if (compress2(reinterpret_cast<Bytef *>(z.data()), &zn, reinterpret_cast<const Bytef *>(raw.data()),
                static_cast<uLong>(raw.size()), 6) != Z_OK)
    throw std::runtime_error("PNG: zlib compress failed");
  z.resize(zn);
  std::string png("\x89PNG\r\n\x1a\n", 8);
  std::string ihdr;
  put32(ihdr, static_cast<uint32_t>(w));
  put32(ihdr, static_cast<uint32_t>(h));
  ihdr += std::string("\x08\x02\x00\x00\x00", 5);  // 8 bit, RGB, deflate, adaptive filters, no interlace
  chunk(png, "IHDR", ihdr);
  chunk(png, "IDAT", z);
  chunk(png, "IEND", "");
  return png;
}

std::string base64(const std::string &in) {
  static const char *t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string o;
  o.reserve((in.size() + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 2 < in.size(); i += 3) {
    const uint32_t v = (uint8_t(in[i]) << 16) | (uint8_t(in[i + 1]) << 8) | uint8_t(in[i + 2]);
    o += {t[v >> 18], t[(v >> 12) & 63], t[(v >> 6) & 63], t[v & 63]};
  }
  if (i < in.size()) {
    const uint32_t v = (uint8_t(in[i]) << 16) | (i + 1 < in.size() ? uint8_t(in[i + 1]) << 8 : 0);
    o += {t[v >> 18], t[(v >> 12) & 63], i + 1 < in.size() ? t[(v >> 6) & 63] : '=', '='};
  }
  return o;
}

}  // namespace hp
