#include "pdf_render.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <mutex>
#include <vector>

#include <fpdf_text.h>
#include <fpdfview.h>
#include <string>

#include "core/pdf/pdf_text_layer.h"
#include "core/pdf/text/pdf_text_internal.h"

namespace hp {

using hp::core::pdf::detail::pdfium_lock;

PdfRaster::PdfRaster(const uint8_t *data, size_t len) {
  hp::core::pdf::ensure_pdfium_initialized();
  if (len > static_cast<size_t>(INT_MAX)) return;
  std::lock_guard<std::mutex> g(pdfium_lock());
  doc_ = FPDF_LoadMemDocument(data, static_cast<int>(len), nullptr);
}

PdfRaster::~PdfRaster() {
  if (!doc_) return;
  std::lock_guard<std::mutex> g(pdfium_lock());
  FPDF_CloseDocument(static_cast<FPDF_DOCUMENT>(doc_));
}

int PdfRaster::page_count() const {
  if (!doc_) return 0;
  std::lock_guard<std::mutex> g(pdfium_lock());
  return FPDF_GetPageCount(static_cast<FPDF_DOCUMENT>(doc_));
}

void PdfRaster::page_size_pt(int i, float &w, float &h) const {
  std::lock_guard<std::mutex> g(pdfium_lock());
  FS_SIZEF sz{};
  FPDF_GetPageSizeByIndexF(static_cast<FPDF_DOCUMENT>(doc_), i, &sz);
  w = sz.width;
  h = sz.height;
}

void PdfRaster::page_size_px(int i, float dpi, int &w, int &h) const {
  float pw = 0, ph = 0;
  page_size_pt(i, pw, ph);
  w = std::max(1, static_cast<int>(std::lround(pw * dpi / 72.0)));
  h = std::max(1, static_cast<int>(std::lround(ph * dpi / 72.0)));
}

bool PdfRaster::render_bgr(int i, uint8_t *dst, int w, int h) const {
  std::lock_guard<std::mutex> g(pdfium_lock());
  FPDF_PAGE page = FPDF_LoadPage(static_cast<FPDF_DOCUMENT>(doc_), i);
  if (!page) return false;
  FPDF_BITMAP bmp = FPDFBitmap_CreateEx(w, h, FPDFBitmap_BGR, dst, w * 3);
  bool ok = bmp != nullptr;
  if (ok) {
    FPDFBitmap_FillRect(bmp, 0, 0, w, h, 0xFFFFFFFF);
    FPDF_RenderPageBitmap(bmp, page, 0, 0, w, h, 0, FPDF_ANNOT);
    FPDFBitmap_Destroy(bmp);
  }
  FPDF_ClosePage(page);
  return ok;
}

void warm_pdfium_fonts() {
  // One page drawing a word in a non-embedded, non-standard TrueType font: loading it goes through pdfium's
  // font mapper, which enumerates the system fonts once per process.
  const std::string content = "BT /F1 12 Tf 10 10 Td (warm) Tj ET";
  std::string pdf = "%PDF-1.4\n";
  std::string objs[] = {
      "<< /Type /Catalog /Pages 2 0 R >>",
      "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
      "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 40] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
      "<< /Type /Font /Subtype /TrueType /BaseFont /HpWarmSubstitute /FirstChar 32 /LastChar 126 >>",
      "<< /Length " + std::to_string(content.size()) + " >>\nstream\n" + content + "\nendstream",
  };
  std::vector<size_t> off;
  for (size_t i = 0; i < std::size(objs); ++i) {
    off.push_back(pdf.size());
    pdf += std::to_string(i + 1) + " 0 obj\n" + objs[i] + "\nendobj\n";
  }
  const size_t xref = pdf.size();
  pdf += "xref\n0 " + std::to_string(off.size() + 1) + "\n0000000000 65535 f \n";
  for (size_t o : off) {
    char b[24];
    std::snprintf(b, sizeof b, "%010zu 00000 n \n", o);
    pdf += b;
  }
  pdf += "trailer\n<< /Size " + std::to_string(off.size() + 1) + " /Root 1 0 R >>\nstartxref\n" + std::to_string(xref) +
         "\n%%EOF\n";
  PdfRaster r(reinterpret_cast<const uint8_t *>(pdf.data()), pdf.size());
  if (!r.ok()) return;
  std::lock_guard<std::mutex> g(pdfium_lock());
  FPDF_PAGE page = FPDF_LoadPage(static_cast<FPDF_DOCUMENT>(r.doc()), 0);
  if (!page) return;
  if (FPDF_TEXTPAGE tp = FPDFText_LoadPage(page)) FPDFText_ClosePage(tp);
  FPDF_ClosePage(page);
}

}  // namespace hp
