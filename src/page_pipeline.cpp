#include "page_pipeline.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include "assemble.h"
#include "crops.h"
#include "table_dump.h"
#include "multi_resize.h"
#include "ocr_stage.h"
#include "orient.h"
#include "pdf_render.h"
#include "tablenet/features.h"
#include "tablenet/page.h"
#include "tablenet/text.h"
#include "tablenet/units.h"
#include "core/common/cuda/cuda_check.h"
#include "core/common/cuda/cuda_ptr.h"

namespace hp {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

const char *status_text(int s) {
  switch (s) {
    case RenderPool::kRenderFailed: return "render failed";
    case RenderPool::kWorkerCrashed: return "page worker crashed";
    case RenderPool::kTimedOut: return "page timed out";
    default: return "ok";
  }
}

struct Doc;

// A page between the GPU thread and the formula and assembly threads.
struct PageWork {
  Doc *doc = nullptr;
  PageResult result;                          // filled progressively
  std::vector<PageLine> items;                // native + OCR items, before line merging
  std::vector<std::vector<uint8_t>> crop_px;  // display-formula crops (packed BGR), copied out of the slot
  std::vector<std::array<int, 3>> crop_meta;  // {layout index, w, h}
  std::vector<std::vector<uint8_t>> ext_px;   // extracted regions (ParseOptions::extract), packed BGR
  std::vector<std::array<int, 5>> ext_meta;   // {layout index, w, h, x0, y0}: the crop (padded box), page px
  // LayoutNet (tables on): the worker's text-layer units, and for pages with a Table region the
  // render in grey (copied out of the slot), for ruling lines and the image branch
  tn::PageUnits units;
  std::vector<uint8_t> grey;
  bool rot_dev = false;  // turned on the GPU (orient.h): the host slot is not; crops come from the device
  // A scan parsed upright (orient.h): how far its content was turned clockwise, and the page's size
  // as rendered; the assembled page's coordinates are mapped back to that frame.
  int rot = 0, w0 = 0, h0 = 0;
};

bool has_table_region(const std::vector<LayoutBox> &layout) {
  for (const auto &b : layout)
    if (b.role == Role::kTable) return true;
  return false;
}

// LayoutNet's input for one page, in points: the text layer's units, OCR lines as units, or both
// (partial pages: native units outside the OCR'd parts). As the reference, a page whose text is
// under 20 characters native, or 80%+ OCR, is an OCR page.
// HP_TABLE_DUMP (table_dump.h): the page's Table regions as the table step saw them, written at its end.
thread_local std::vector<nlohmann::json> t_dump_regions;

// One region's crop, deskew, ruling count and (when the detector ran) its boxes and grid; the crop and the
// binarized ink go to p<page>_r<index><tag>_crop.pgm / _ink.pgm.
nlohmann::json dump_cell_region(int page, int idx, const std::array<float, 4> &region, const CellCrop &cc,
                                const CellTable *ct, const CellOptions &co, const std::string &tag = "") {
  const std::string base = "p" + std::to_string(page + 1) + "_r" + std::to_string(idx) + tag;
  nlohmann::json j = {{"index", idx}, {"region", region}};
  j["crop"] = {{"ox", cc.ox}, {"oy", cc.oy}, {"w", cc.w}, {"h", cc.h}, {"pad", co.pad}, {"skew_deg", cc.skew_deg},
               {"m", cc.m}, {"v_rules", cc.v_rules}, {"h_rules", cc.h_rules}, {"rule_x", cc.rule_x},
               {"rule_y", cc.rule_y}, {"file", base + "_crop.pgm"}, {"ink_file", base + "_ink.pgm"},
               {"ink_w", cc.ink_w}, {"ink_h", cc.ink_h}};
  tdump::write_pgm(base + "_crop.pgm", cc.px.data(), cc.w, cc.h);
  if (!cc.ink.empty()) {
    std::vector<uint8_t> ink(cc.ink.size());
    for (size_t i = 0; i < ink.size(); ++i) ink[i] = cc.ink[i] ? 0 : 255;
    tdump::write_pgm(base + "_ink.pgm", ink.data(), cc.ink_w, cc.ink_h);
  }
  if (ct) {
    auto boxes = [](const std::vector<CellBox> &v) {
      nlohmann::json a = nlohmann::json::array();
      for (const CellBox &b : v) a.push_back({b.x0, b.y0, b.x1, b.y1, b.score});
      return a;
    };
    nlohmann::json cells = nlohmann::json::array();
    for (const tn::GridCell &c : ct->grid.cells)
      cells.push_back({{"r0", c.r0}, {"c0", c.c0}, {"r1", c.r1}, {"c1", c.c1}, {"text", c.text}, {"bx", c.bx}});
    j["cells"] = {{"candidates", boxes(ct->cand)}, {"kept", boxes(ct->kept)}, {"lx", ct->geom.lx}, {"ly", ct->geom.ly},
                  {"n_rows", ct->grid.n_rows}, {"n_cols", ct->grid.n_cols}, {"grid", cells}, {"filler", ct->filler},
                  {"leftover", ct->leftover}, {"ok", ct->ok}, {"score_min", co.score}, {"nms", co.nms},
                  {"max_filler", co.fallback_filler}, {"max_leftover", co.fallback_leftover}};
  }
  return j;
}

// A table grid with text in at least one cell (a grid of empty cells, from a region whose text the
// models did not get, would print as an empty table).
bool has_text(const tn::Grid &g) {
  return std::any_of(g.cells.begin(), g.cells.end(), [](const tn::GridCell &c) {
    return c.text.find_first_not_of(" \t\n") != std::string::npos;
  });
}

tn::PageInput table_input(PageWork &w) {
  const PageResult &r = w.result;
  const float k = r.dpi / 72.f;
  tn::PageInput in;
  in.w = r.width / k;
  in.h = r.height / k;
  std::vector<tn::Unit> ocr;
  size_t ocr_chars = 0;
  for (const PageLine &l : w.items) {
    if (!l.ocr || l.inline_ocr) continue;
    tn::Unit u = tn::ocr_unit(l.text, l.x0 / k, l.y0 / k, l.x1 / k, l.y1 / k);
    if (u.text.empty() || u.bx[2] <= u.bx[0] || u.bx[3] <= u.bx[1]) continue;
    ocr_chars += tn::char_count(u.text);
    ocr.push_back(std::move(u));
  }
  std::vector<tn::Unit> native;
  size_t native_chars = 0;
  // Text-layer units the page keeps: inside a text-layer line of the page and under no OCR line. Not
  // the route or the OCR regions: a full-OCR or OCR-region page can keep text-layer lines where OCR
  // read nothing, and leaving them out gave the table models no text there (an empty grid printed
  // before OrderNet's rebuilt table).
  for (tn::Unit &u : w.units.units) {
    const float cx = static_cast<float>((u.pbox[0] + u.pbox[2]) / 2) * k, cy = static_cast<float>((u.pbox[1] + u.pbox[3]) / 2) * k;
    bool covered = false, kept = false;
    for (const PageLine &l : w.items) {
      const bool in = cx >= l.x0 - 1 && cx <= l.x1 + 1 && cy >= l.y0 - 1 && cy <= l.y1 + 1;
      if (!in) continue;
      if (l.ocr) covered = true;
      else kept = true;
    }
    if (covered || !kept) continue;
    native_chars += tn::char_count(u.text);
    native.push_back(std::move(u));
  }
  in.ocr = native_chars < 20 || ocr_chars * 5 >= (ocr_chars + native_chars) * 4;
  in.units = in.ocr ? std::move(ocr) : std::move(native);
  if (!in.ocr) in.units.insert(in.units.end(), std::make_move_iterator(ocr.begin()), std::make_move_iterator(ocr.end()));
  in.grey = std::move(w.grey);
  in.px_w = r.width;
  in.px_h = r.height;
  in.px_per_pt = k;
  return in;
}

// Regions the formula model reads: display formulas, and (V4, HP_V4_INLINE != 0) inline formulas (assemble.cpp
// splices them into OCR'd lines, or into every line with HP_V4_INLINE=all).
bool is_formula_crop(const LayoutBox &b) {
  static const bool inline_on = !std::getenv("HP_V4_INLINE") || std::string(std::getenv("HP_V4_INLINE")) != "0";
  return b.role == Role::kFormula || (inline_on && b.role == Role::kInlineFormula);
}

// Copy every display-formula crop out of the page slot so the slot can be reused
// while the formulas wait for the formula thread.
void copy_formula_crops(const uint8_t *page, int w, int h, PageWork &pw) {
  const auto &boxes = pw.result.layout;
  for (size_t i = 0; i < boxes.size(); ++i) {
    const auto &b = boxes[i];
    if (!is_formula_crop(b)) continue;
    const int x0 = std::clamp(static_cast<int>(b.x0), 0, w - 1), y0 = std::clamp(static_cast<int>(b.y0), 0, h - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(b.x1)), x0 + 1, w);
    const int y1 = std::clamp(static_cast<int>(std::ceil(b.y1)), y0 + 1, h);
    const size_t row = static_cast<size_t>(x1 - x0) * 3;
    std::vector<uint8_t> px(row * (y1 - y0));
    for (int y = y0; y < y1; ++y)
      std::memcpy(px.data() + (y - y0) * row, page + (static_cast<size_t>(y) * w + x0) * 3, row);
    pw.crop_px.push_back(std::move(px));
    pw.crop_meta.push_back({static_cast<int>(i), x1 - x0, y1 - y0});
  }
}

// copy_formula_crops from the page on the GPU (a page turned there; its stream is idle here).
void copy_formula_crops_dev(const uint8_t *page_dev, int w, int h, PageWork &pw) {
  const auto &boxes = pw.result.layout;
  for (size_t i = 0; i < boxes.size(); ++i) {
    const auto &b = boxes[i];
    if (!is_formula_crop(b)) continue;
    const int x0 = std::clamp(static_cast<int>(b.x0), 0, w - 1), y0 = std::clamp(static_cast<int>(b.y0), 0, h - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(b.x1)), x0 + 1, w);
    const int y1 = std::clamp(static_cast<int>(std::ceil(b.y1)), y0 + 1, h);
    const size_t row = static_cast<size_t>(x1 - x0) * 3;
    std::vector<uint8_t> px(row * (y1 - y0));
    CUDA_CHECK(cudaMemcpy2D(px.data(), row, page_dev + (static_cast<size_t>(y0) * w + x0) * 3, static_cast<size_t>(w) * 3,
                            row, static_cast<size_t>(y1 - y0), cudaMemcpyDeviceToHost));
    pw.crop_px.push_back(std::move(px));
    pw.crop_meta.push_back({static_cast<int>(i), x1 - x0, y1 - y0});
  }
}

// The regions of `mask`'s classes, from the page in host memory or (`dev`) on the GPU, as
// copy_formula_crops: packed BGR, upright (the page as parsed).
void copy_extract_crops(const uint8_t *page, bool dev, int w, int h, ExtractMask mask, PageWork &pw) {
  const auto &boxes = pw.result.layout;
  for (size_t i = 0; i < boxes.size(); ++i) {
    const auto &b = boxes[i];
    // A V4 header / footer image (a logo) is cropped with the images when asked for; it stays furniture in the text.
    const bool logo = label_of(b) == "header_image" || label_of(b) == "footer_image";
    if (!(mask & role_bit(logo ? Role::kPicture : b.role)) || nested_image(boxes, i)) continue;  // a panel: the whole figure is cropped
    // The area the crop may take once the text is known (crops.h): a table's / figure's with the boxes its
    // caption and notes may be in; trimmed after assembly. Other classes: the box with its margin.
    const bool captioned = is_image_class(b.role) || b.role == Role::kTable;
    const Box4 c = captioned ? caption_search_box(boxes, i, w, h)
                             : margin_box(boxes, i, std::max(4.f, 0.01f * static_cast<float>(w)), w, h);
    const int x0 = std::clamp(static_cast<int>(c[0]), 0, w - 1), y0 = std::clamp(static_cast<int>(c[1]), 0, h - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(c[2])), x0 + 1, w);
    const int y1 = std::clamp(static_cast<int>(std::ceil(c[3])), y0 + 1, h);
    const size_t row = static_cast<size_t>(x1 - x0) * 3;
    std::vector<uint8_t> px(row * (y1 - y0));
    const uint8_t *src = page + (static_cast<size_t>(y0) * w + x0) * 3;
    if (dev)
      CUDA_CHECK(cudaMemcpy2D(px.data(), row, src, static_cast<size_t>(w) * 3, row, static_cast<size_t>(y1 - y0),
                              cudaMemcpyDeviceToHost));
    else
      for (int y = y0; y < y1; ++y) std::memcpy(px.data() + (y - y0) * row, src + static_cast<size_t>(y - y0) * w * 3, row);
    pw.ext_px.push_back(std::move(px));
    pw.ext_meta.push_back({static_cast<int>(i), x1 - x0, y1 - y0, x0, y0});
  }
}

// ── per-document state ──────────────────────────────────────────────────────

// One document in flight. It lives on its parse() caller's stack; the pipeline
// threads hold pointers to it until `unfinished` reaches zero.
struct Doc {
  // Fixed before the document is handed to the GPU thread.
  const PageSink *sink = nullptr;
  PageJobOptions job_opt;
  bool formulas = false, ordernet = false;
  TableModel table_model = TableModel::kAuto;  // ParseOptions::table_model
  ExtractMask extract = 0;          // ParseOptions::extract
  std::string extract_prefix;       // ParseOptions::extract_link_prefix
  RenderPool::DocRef ref;
  int n_pages = 0;

  // GPU thread only.
  int next_page = 0;    // next page to submit
  int outstanding = 0;  // submitted, Done not yet received
  int gpu_left = 0;     // pages the GPU thread has not yet handed on or dropped
  std::vector<char> received;
  ParseStats gpu;       // the GPU thread's share of the stats
  Clock::time_point t_gpu_done;

  // Formula and assembly threads: formulas, tables, reading order, assembly,
  // lines; and the sink, which never runs twice at once for one document.
  std::mutex asm_mu;
  ParseStats asm_stats;  // guarded by asm_mu

  // Shared.
  std::atomic<bool> failed{false};
  // Pages not yet delivered or dropped, plus one reference the GPU thread holds
  // while the document is on its list. Whoever takes it to zero completes the
  // document (Impl::finish_pages) and must not touch it afterwards.
  std::atomic<int> unfinished{0};
  std::exception_ptr error;  // first error; guarded by Impl::mu_
  bool done = false;         // guarded by Impl::mu_
  Clock::time_point t_done;  // guarded by Impl::mu_
};

}  // namespace

class PagePipeline::Impl {
 public:
  Impl(ModelSet &m, RenderPool &pool, int assembly_threads) : m_(m), pool_(pool) {
    wake_fd_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (wake_fd_ < 0) throw std::runtime_error("PagePipeline: eventfd failed");
    for (int s = pool_.documents() - 1; s >= 0; --s) free_doc_slots_.push_back(s);
    reset_slots();
    try {
      for (int i = 0; i < std::max(1, assembly_threads); ++i) assembly_.emplace_back([this] { assembly_loop(); });
      formula_ = std::thread([this] { formula_loop(); });
      gpu_ = std::thread([this] { gpu_loop(); });
    } catch (...) {
      stop_assembly();
      ::close(wake_fd_);
      throw;
    }
  }

  ~Impl() {
    {
      std::lock_guard l(mu_);
      stop_ = true;
    }
    wake();
    gpu_.join();
    stop_assembly();
    ::close(wake_fd_);
  }

  ParseStats parse(std::span<const uint8_t> pdf, const ParseOptions &opt, const PageSink &sink) {
    const auto t_start = Clock::now();
    Doc doc;
    {
      PdfRaster probe(pdf.data(), pdf.size());  // parent-side: page count, and reject unreadable PDFs early
      if (!probe.ok()) throw InvalidPdfError("not a readable PDF");
      doc.n_pages = probe.page_count();
    }
    const int n = doc.n_pages;
    if (opt.max_pages > 0 && n > opt.max_pages) throw PageLimitError(n, opt.max_pages);
    if (opt.on_start) opt.on_start(n);
    if (n == 0) return {};

    doc.sink = &sink;
    doc.job_opt.ocr_dpi = opt.ocr_dpi;
    doc.job_opt.force = opt.ocr == OcrMode::kAll ? 1 : opt.ocr == OcrMode::kNone ? 2 : 0;
    doc.job_opt.tables = opt.tables && m_.has_tables();
    doc.job_opt.tables_dpi = opt.tables_dpi;
    doc.table_model = opt.table_model;
    doc.formulas = opt.formulas && m_.has_formula();
    doc.ordernet = opt.ordernet && m_.has_ordernet();
    doc.extract = opt.extract;
    doc.extract_prefix = opt.extract_link_prefix;
    doc.job_opt.extract = opt.extract != 0;
    doc.received.assign(n, 0);
    doc.gpu_left = n;
    doc.unfinished.store(n + 1);

    const int slot = acquire_doc_slot();
    try {
      doc.ref = pool_.set_document(slot, pdf);
    } catch (...) {
      release_doc_slot(slot);
      throw;
    }
    const int64_t wait0 = render_wait_ns_.load(), busy0 = assembly_busy_ns_.load(), fbusy0 = formula_busy_ns_.load();
    {
      std::lock_guard l(mu_);
      incoming_.push_back(&doc);
    }
    wake();
    {
      std::unique_lock l(mu_);
      cv_.wait(l, [&] { return doc.done; });
    }
    pool_.release_document(slot);  // every job of the document is done: nobody reads its memfd any more
    release_doc_slot(slot);
    if (doc.error) std::rethrow_exception(doc.error);

    ParseStats s = doc.gpu;
    const ParseStats &a = doc.asm_stats;
    s.pages = n;
    s.formulas = a.formulas;
    s.formula_batches = a.formula_batches;
    s.formula_steps = a.formula_steps;
    s.formula_ms = a.formula_ms;
    s.assemble_ms = a.assemble_ms;
    s.table_pages = a.table_pages;
    s.model_tables = a.model_tables;
    s.cell_tables = a.cell_tables;
    s.table_ms = a.table_ms;
    s.order_pages = a.order_pages;
    s.order_ms = a.order_ms;
    s.lines = a.lines;
    // While this document was in flight (with documents overlapping, the GPU
    // thread's waits and the assembly threads' work also served the others).
    s.render_wait_ms = static_cast<double>(render_wait_ns_.load() - wait0) / 1e6;
    s.assembly_busy_ms = static_cast<double>(assembly_busy_ns_.load() - busy0) / 1e6;
    s.formula_busy_ms = static_cast<double>(formula_busy_ns_.load() - fbusy0) / 1e6;
    s.drain_ms = std::chrono::duration<double, std::milli>(doc.t_done - doc.t_gpu_done).count();
    s.wall_ms = ms_since(t_start);
    return s;
  }

 private:
  // Fairness between documents (submit_ready, start_next).
  static constexpr uint64_t kFairEvery = 3;

  struct Ready {
    Doc *doc;
    RenderPool::Done done;
  };

  struct LaneJob {
    bool busy = false;
    Doc *doc = nullptr;
    RenderPool::Done done{};
    PageText pt;
    Route rt;
    PageWork work;
    Clock::time_point t0;
    OcrJob ocr;
    bool det_pending = false;  // det queued, rec not yet
    bool rec_pending = false;  // rec queued, not yet collected
  };

  // ── shared ────────────────────────────────────────────────────────────────

  void wake() {
    const uint64_t one = 1;
    (void)!::write(wake_fd_, &one, sizeof one);
  }

  int acquire_doc_slot() {
    std::unique_lock l(mu_);
    cv_.wait(l, [&] { return !free_doc_slots_.empty(); });
    const int s = free_doc_slots_.back();
    free_doc_slots_.pop_back();
    return s;
  }

  void release_doc_slot(int s) {
    {
      std::lock_guard l(mu_);
      free_doc_slots_.push_back(s);
    }
    cv_.notify_all();
  }

  // Record the document's first error; it gets no more slots and its pages are
  // dropped instead of delivered.
  void fail(Doc &d, std::exception_ptr e) {
    {
      std::lock_guard l(mu_);
      if (!d.error) d.error = e;
    }
    d.failed.store(true);
    wake();
  }

  // `n` of the document's pages delivered or dropped (or the GPU thread let go).
  void finish_pages(Doc &d, int n) {
    if (n <= 0 || d.unfinished.fetch_sub(n, std::memory_order_acq_rel) != n) return;
    std::lock_guard l(mu_);
    d.done = true;
    d.t_done = Clock::now();
    cv_.notify_all();
  }

  // ── GPU thread ────────────────────────────────────────────────────────────

  void gpu_loop() {
    const int stall_ms = static_cast<int>((pool_.page_timeout() + std::chrono::seconds(30)).count());
    for (;;) {
      try {
        bool stop;
        {
          std::lock_guard l(mu_);
          for (Doc *d : incoming_)
            if (d->formulas) formula_upstream_ += d->n_pages;
          docs_.insert(docs_.end(), incoming_.begin(), incoming_.end());
          incoming_.clear();
          stop = stop_;
        }
        prune();
        if (stop && docs_.empty() && ready_.empty() && !lanes_busy()) return;
        submit_ready();
        // Next event. Rendered pages come first; with none, finish a lane rather
        // than leave its page waiting for the next render.
        int ev = poll_events(0);
        if (ev == 0 && ready_.empty()) {
          if (flush_one_lane()) continue;
          const bool rendering = outstanding_ > 0;
          const auto t = Clock::now();
          ev = poll_events(rendering ? stall_ms : -1);
          if (rendering) render_wait_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
          if (ev == 0) throw std::runtime_error("RenderPool: no page finished within the page timeout (pool stalled)");
        }
        if (ev & kWoken) {
          uint64_t v;
          (void)!::read(wake_fd_, &v, sizeof v);
        }
        if (ev & kDone) {
          do on_done(read_done());
          while (poll_events(0) & kDone);
        }
        if (!ready_.empty()) start_next();
      } catch (...) {
        fatal(std::current_exception());
      }
    }
  }

  static constexpr int kDone = 1, kWoken = 2;

  int poll_events(int timeout_ms) {
    pollfd p[2] = {{pool_dead_ ? -1 : pool_.done_fd(), POLLIN, 0}, {wake_fd_, POLLIN, 0}};
    for (;;) {
      const int r = ::poll(p, 2, timeout_ms);
      if (r < 0 && errno == EINTR) continue;
      if (r < 0) throw std::runtime_error("PagePipeline: poll failed");
      // POLLHUP/POLLERR on the result pipe also count: read_done() then reports the dead pool.
      return (p[0].revents ? kDone : 0) | (p[1].revents ? kWoken : 0);
    }
  }

  // A closed result pipe means the supervisor is gone: stop polling it (it would
  // stay readable forever); submitting then fails every new document at once.
  RenderPool::Done read_done() {
    try {
      return pool_.read_done();
    } catch (...) {
      pool_dead_ = true;
      throw;
    }
  }

  bool lanes_busy() const {
    return std::any_of(lanes_.begin(), lanes_.end(), [](const LaneJob &j) { return j.busy; });
  }

  // Finish the lane holding the older page, if any.
  bool flush_one_lane() {
    for (const int i : {next_lane_, next_lane_ ^ 1})
      if (lanes_[i].busy) {
        finish_lane(i);
        return true;
      }
    return false;
  }

  Doc *find(uint32_t gen) const {
    for (Doc *d : docs_)
      if (d->ref.gen == gen) return d;
    return nullptr;
  }

  // Drop documents that need nothing more from the GPU thread's list; for a
  // failed one, drop the pages it never submitted first.
  void prune() {
    for (size_t i = 0; i < docs_.size();) {
      Doc &d = *docs_[i];
      if (d.failed.load() && d.next_page < d.n_pages) {
        const int left = d.n_pages - d.next_page;
        d.next_page = d.n_pages;
        drop(d, left);
      }
      if (d.next_page == d.n_pages && d.outstanding == 0) {
        docs_.erase(docs_.begin() + static_cast<std::ptrdiff_t>(i));
        if (rr_ > i) --rr_;
        finish_pages(d, 1);  // the GPU thread's reference: `d` may be gone now
        continue;
      }
      ++i;
    }
    if (rr_ >= docs_.size()) rr_ = 0;
  }

  // Free slots go to the document with the fewest pages left to submit (ties:
  // the earliest), so a short document overtakes a long one; every
  // kFairEvery-th slot goes round-robin, so a long one still gets its share.
  void submit_ready() {
    while (!free_slots_.empty()) {
      Doc *pick = nullptr;
      const bool fair_turn = ++slot_turns_ % kFairEvery == 0;
      for (size_t k = 0; k < docs_.size(); ++k) {
        const size_t i = fair_turn ? (rr_ + k) % docs_.size() : k;
        Doc *d = docs_[i];
        if (d->next_page >= d->n_pages || d->failed.load()) continue;
        if (fair_turn) {
          pick = d;
          rr_ = (i + 1) % docs_.size();
          break;
        }
        if (!pick || d->n_pages - d->next_page < pick->n_pages - pick->next_page) pick = d;
      }
      if (!pick) return;
      pool_.submit(pick->next_page, free_slots_.back(), pick->ref, pick->job_opt);
      free_slots_.pop_back();
      ++pick->next_page;
      ++pick->outstanding;
      ++outstanding_;
    }
  }

  void reset_slots() {
    free_slots_.clear();
    for (int s = pool_.slots() - 1; s >= 0; --s) free_slots_.push_back(s);
  }

  // A page leaves the GPU thread: to the formula or assembly threads, or dropped.
  void left_gpu(Doc &d, int n) {
    d.gpu_left -= n;
    if (d.gpu_left == 0) d.t_gpu_done = Clock::now();
    if (d.formulas && formula_upstream_.fetch_sub(n) == n) {
      { std::lock_guard l(fmu_); }  // the formula thread is waiting, or will see 0
      fcv_.notify_all();
    }
  }
  // Pages with formula crops go through the formula thread first, the others
  // straight to the assembly threads.
  void hand_on(PageWork &&w) {
    Doc &d = *w.doc;
    left_gpu(d, 1);  // before the push: an assembly thread may complete `d` at once
    if (!w.crop_px.empty()) {
      try {
        std::lock_guard l(fmu_);
        if (fq_.empty()) fq_since_ = Clock::now();
        fq_crops_ += w.crop_px.size();
        fq_.push_back(std::move(w));
      } catch (...) {
        fail(d, std::current_exception());
        finish_pages(d, 1);
        return;
      }
      fcv_.notify_one();
      return;
    }
    to_assembly(std::move(w));
  }

  void to_assembly(PageWork &&w) {
    Doc &d = *w.doc;
    try {
      std::lock_guard l(amu_);
      aq_.push_back(std::move(w));
    } catch (...) {
      fail(d, std::current_exception());
      finish_pages(d, 1);
      return;
    }
    acv_.notify_one();
  }
  void drop(Doc &d, int n) {
    left_gpu(d, n);
    finish_pages(d, n);
  }

  void on_done(const RenderPool::Done &r) {
    // Ignore duplicates and stale results. The supervisor may report a crashed
    // worker's page that was in fact delivered, and a finished document's late
    // duplicates carry a generation no longer on the list.
    Doc *d = find(r.gen);
    if (!d || r.page < 0 || r.page >= d->n_pages || d->received[r.page]) return;
    d->received[r.page] = 1;
    --d->outstanding;
    --outstanding_;
    if (d->failed.load()) {
      free_slots_.push_back(r.slot);
      drop(*d, 1);
      return;
    }
    if (r.status != RenderPool::kOk) {
      ++d->gpu.failed;
      free_slots_.push_back(r.slot);
      PageWork w;
      w.doc = d;
      w.result.page = r.page;
      w.result.error = status_text(r.status);
      hand_on(std::move(w));
      return;
    }
    ready_.push_back({d, r});
  }

  // Start one rendered page on the GPU: the one whose document has the fewest
  // pages left on the GPU thread (ties: the earliest), except that every
  // kFairEvery-th page is the earliest, so a long document keeps a share of the
  // GPU under a stream of short ones.
  void start_next() {
    std::erase_if(ready_, [&](const Ready &r) {  // failed documents' pages: dropped, not parsed
      if (!r.doc->failed.load()) return false;
      free_slots_.push_back(r.done.slot);
      drop(*r.doc, 1);
      return true;
    });
    if (ready_.empty()) return;
    size_t pick = 0;
    if (++gpu_turns_ % kFairEvery != 0)
      for (size_t i = 1; i < ready_.size(); ++i)
        if (ready_[i].doc->gpu_left < ready_[pick].doc->gpu_left) pick = i;
    const int li = next_lane_;
    if (lanes_[li].busy) finish_lane(li);
    LaneJob &job = lanes_[li];
    job = LaneJob{};
    job.busy = true;  // from here on, fatal() or page_error() accounts for the page
    job.doc = ready_[pick].doc;
    job.done = ready_[pick].done;
    job.t0 = Clock::now();
    ready_.erase(ready_.begin() + static_cast<std::ptrdiff_t>(pick));
    submit_ready();  // the slot just freed goes back to the workers before this page's OCR
    try {
      start(li);
    } catch (...) {
      page_error(li, std::current_exception());
    }
    if (LaneJob &prev = lanes_[li ^ 1]; prev.busy && prev.rec_pending) {
      try {
        complete_ocr(prev);
      } catch (...) {
        page_error(li ^ 1, std::current_exception());
      }
    }
    if (job.busy && job.det_pending) {
      try {
        queue_rec(job);
      } catch (...) {
        page_error(li, std::current_exception());
      }
    }
    next_lane_ ^= 1;
  }

  void finish_lane(int li) {
    try {
      finish(li);
    } catch (...) {
      page_error(li, std::current_exception());
    }
  }

  // A GPU stage threw for the lane's page: fail its document only. The lane may
  // still be reading the slot, so quiesce the GPU before freeing it.
  void page_error(int li, std::exception_ptr e) {
    LaneJob &job = lanes_[li];
    try {
      m_.synchronize();
    } catch (...) {
    }
    Doc &d = *job.doc;
    fail(d, e);
    if (!job.busy) return;  // the page already went on (finish() failed after handing it over)
    job.busy = job.det_pending = job.rec_pending = false;
    free_slots_.push_back(job.done.slot);
    drop(d, 1);
  }

  // The pool is broken (dead or stalled) or the GPU thread failed outside any
  // one page: fail every document in flight and start over with an empty ring.
  void fatal(std::exception_ptr e) noexcept {
    try {
      m_.synchronize();
    } catch (...) {
    }
    for (const Ready &r : ready_) {
      fail(*r.doc, e);
      drop(*r.doc, 1);
    }
    ready_.clear();
    for (LaneJob &job : lanes_) {
      if (!job.busy) continue;
      job.busy = job.det_pending = job.rec_pending = false;
      fail(*job.doc, e);
      drop(*job.doc, 1);
    }
    for (Doc *dp : docs_) {
      Doc &d = *dp;
      fail(d, e);
      drop(d, d.n_pages - d.next_page + d.outstanding);
      d.next_page = d.n_pages;
      d.outstanding = 0;
      finish_pages(d, 1);
    }
    docs_.clear();
    rr_ = 0;
    outstanding_ = 0;
    reset_slots();
  }

  // Upload, resize, layout, and the OCR det launch. Layout stays in flight on the
  // lane stream, det on the OCR stream.
  //
  // OCR is pipelined across pages (ocr_stage.h): start_next() queues page i's det
  // here, then collects page i-1's rec (decoding it on the host while page i's
  // det runs), then queues page i's rec. The OCR stream so always holds the next
  // piece of work, and page i+1's upload, resize and layout run beside page i's
  // rec. Det and rec each have one set of buffers, which this order respects:
  // page i's det is collected before page i+1's resize writes the det input, and
  // page i-1's rec is collected before page i's rec is queued. The pages may
  // belong to different documents.
  void start(int lane_index) {
    LaneJob &job = lanes_[lane_index];
    LayoutLane &lane = m_.lane(lane_index);
    Doc &doc = *job.doc;
    ParseStats &st = doc.gpu;
    const RenderPool::Done &d = job.done;
    const uint32_t text_len = d.units_off ? d.units_off : d.meta_len;
    if (!deserialize(pool_.meta(d.slot), text_len, job.pt, job.rt)) throw std::runtime_error("corrupt page metadata");
    if (d.units_off &&
        !tn::deserialize(pool_.meta(d.slot) + d.units_off, d.meta_len - d.units_off, job.work.units))
      throw std::runtime_error("corrupt page units");
    ++st.routes[job.rt.kind];
    st.text_ms += d.text_ms;
    st.render_ms += d.render_ms;

    // A scan turned sideways or upside down (orient.h) is turned upright in the slot before anything
    // reads it; an assembly thread maps the page's coordinates back. Only pages read wholly from
    // pixels: no text-layer item or box (page coordinates of the unturned page) takes part.
    job.work.w0 = d.w, job.work.h0 = d.h;
    // The page goes to the GPU first: orientation and rotation work on the device copy (the host
    // slot stays as rendered, so a turned page's formula crops come from the device, finish()).
    uint8_t *page = lane.page_buffer(static_cast<size_t>(d.w) * d.h * 3);
    CUDA_CHECK(cudaMemcpyAsync(page, pool_.pixels(d.slot), static_cast<size_t>(d.w) * d.h * 3, cudaMemcpyHostToDevice,
                               lane.stream));
    // A page whose text layer ran sideways or upside down was rendered upright by its worker
    // (upright_turn, text_layer.h): map back to the page as displayed, whose size is the turned one's.
    if (d.turn) {
      job.work.rot = d.turn;
      if (d.turn != 180) std::swap(job.work.w0, job.work.h0);
    } else if (m_.has_orient() && job.rt.kind == kFullOcr && job.rt.rec_boxes.empty() &&
        std::none_of(job.pt.items.begin(), job.pt.items.end(), [](const TextItem &it) { return !it.dropped; })) {
      // On the lane stream: the OCR stream may still hold the previous page's rec.
      const OrientResult o = m_.orient().classify(page, d.w, d.h, lane.stream);
      if (o.degrees_cw != 0 && o.conf >= kOrientMinConf) {
        lane.rotate_page(d.w, d.h, o.degrees_cw);
        page = lane.page.get();
        if (o.degrees_cw != 180) std::swap(job.done.w, job.done.h);
        job.work.rot = o.degrees_cw;
        job.work.rot_dev = true;
      }
    }
    const int W = job.done.w, H = job.done.h;
    const PageGeometry g{W, H, d.dpi};
    const OcrPlan plan = plan_ocr(m_, job.rt, g, true);
    ResizeTable table;
    table.add(lane.layout_spec(W, H));
    if (plan.need_det && !plan.region_det) table.add(m_.det().resize_spec(W, H));
    launch_multi_resize(page, static_cast<size_t>(W) * 3, W, H, table, lane.stream);
    CUDA_CHECK(cudaEventRecord(lane.resized, lane.stream));
    lane.layout_enqueue(lane.stream);

    PageResult &r = job.work.result;
    r.page = d.page;
    r.width = W;
    r.height = H;
    r.dpi = d.dpi;
    r.route = job.rt.kind;
    r.route_reasons = job.rt.reasons;
    r.ms.text = d.text_ms;
    r.ms.render = d.render_ms;
    const float k = g.px_per_pt();
    for (const auto &q : job.rt.regions) r.ocr_regions.push_back({q.x0 * k, q.y0 * k, q.x1 * k, q.y1 * k});
    for (const auto &it : job.pt.items)
      if (!it.dropped) {
        job.work.items.push_back({it.text, it.box.x0 * k, it.box.y0 * k, it.box.x1 * k, it.box.y1 * k, 1.f, false});
        if (it.style) job.work.items.back().styles.push_back({0, static_cast<uint32_t>(it.text.size()), it.style});
      }

    if (!plan.ocr) return;
    job.ocr.plan = plan;
    job.ocr.g = g;
    launch_det(m_, lane, job.ocr);
    job.det_pending = true;
  }

  // Wait for the page's det, filter the boxes, queue its rec.
  void queue_rec(LaneJob &job) {
    launch_rec(m_, job.ocr, job.pt, job.rt);
    job.det_pending = false;
    job.rec_pending = true;
  }

  // Wait for the page's rec and add its OCR lines to the page.
  void complete_ocr(LaneJob &job) {
    ParseStats &st = job.doc->gpu;
    const bool region_det = job.ocr.plan.region_det;
    OcrPageResult ocr = finish_ocr(m_, job.ocr);
    job.rec_pending = false;
    st.ocr_ms += ocr.det_ms + ocr.rec_ms;
    st.det_ms += ocr.det_ms;
    st.rec_ms += ocr.rec_ms;
    st.det_boxes += ocr.det_boxes;
    st.rec_boxes += ocr.rec_boxes;
    st.direct_rec_boxes += ocr.direct_rec_boxes;
    st.script_lines += ocr.script_lines;
    st.script_reads += ocr.script_reads;
    st.script_replaced += ocr.script_replaced;
    st.stray_cjk_lines += ocr.stray_cjk_lines;
    st.small_print_pages += ocr.small_print;
    st.script_ms += ocr.script_ms;
    if (region_det) {
      ++st.region_det_pages;
      st.region_det_canvas_px += ocr.canvas_px;
    }
    PageResult &r = job.work.result;
    r.det_boxes = ocr.det_boxes;
    r.rec_boxes = ocr.rec_boxes;
    r.region_det = region_det;
    // Debug: every OCR line as recognised (before line merging), one per row:
    // page, box (page px), confidence, text. For A/B checks of the OCR stage.
    static FILE *const dump = [] {
      const char *p = std::getenv("HP_DUMP_OCR");
      return p ? std::fopen(p, "w") : nullptr;
    }();
    if (dump)
      for (const PageLine &l : ocr.lines)
        std::fprintf(dump, "%d\t%.0f\t%.0f\t%.0f\t%.0f\t%.3f\t%s\n", r.page, l.x0, l.y0, l.x1, l.y1, l.conf,
                     l.text.c_str());
    for (auto &l : ocr.lines) job.work.items.push_back(std::move(l));
  }

  // Wait for the lane's layout, take what assembly needs out of the
  // slot, free the slot, hand the page on.
  void finish(int lane_index) {
    LaneJob &job = lanes_[lane_index];
    LayoutLane &lane = m_.lane(lane_index);
    Doc &doc = *job.doc;
    // start_next() has always queued this page's rec by now; kept for safety
    // (the other lane's rec first: rec has one set of buffers).
    if (job.det_pending) {
      if (LaneJob &other = lanes_[lane_index ^ 1]; other.rec_pending) complete_ocr(other);
      queue_rec(job);
    }
    if (job.rec_pending) complete_ocr(job);
    const auto t_wait = Clock::now();
    lane.stream.sync();
    doc.gpu.layout_wait_ms += ms_since(t_wait);
    PageWork &w = job.work;
    w.doc = &doc;
    w.result.layout = lane.layout_collect();
    w.result.ok = true;
    const bool live = !doc.failed.load();
    if (live && doc.formulas) {
      if (w.rot_dev) copy_formula_crops_dev(lane.page.get(), job.done.w, job.done.h, w);
      else copy_formula_crops(pool_.pixels(job.done.slot), job.done.w, job.done.h, w);
    }
    if (live && doc.extract)
      copy_extract_crops(w.rot_dev ? lane.page.get() : pool_.pixels(job.done.slot), w.rot_dev, job.done.w, job.done.h,
                         doc.extract, w);
    if (live && doc.job_opt.tables && has_table_region(w.result.layout)) w.grey = grey_page(lane_index, job.done.w, job.done.h);
    w.result.ms.gpu = ms_since(job.t0);
    job.busy = false;
    free_slots_.push_back(job.done.slot);
    if (live) hand_on(std::move(w));
    else drop(doc, 1);
  }

  // ── formula thread ────────────────────────────────────────────────────────
  // Drains every page queued so far and decodes all of their formula crops in
  // one run (cohorts fill the decoder's batch), attaches the LaTeX, and passes
  // the pages on to the assembly threads. On its own thread so that a formula
  // cohort holds up only the pages that have formulas. (A second decoder on a
  // thread of its own gained 3%: one decoder already keeps the GPU busy.)

  void formula_loop() {
    for (;;) {
      std::vector<PageWork> batch;
      {
        // Gather a full cohort while more formula pages are on their way: the
        // decoder's cost is per step of a whole batch, so a run of a few crops
        // costs nearly what a full one does.
        std::unique_lock l(fmu_);
        for (;;) {
          if (fq_.empty()) {
            if (fstop_) return;
            fcv_.wait(l);
            continue;
          }
          const auto deadline = fq_since_ + kFormulaGather;
          if (fstop_ || fq_crops_ >= static_cast<size_t>(FormulaRecognizer::kCohort) || formula_upstream_.load() == 0 ||
              Clock::now() >= deadline)
            break;
          fcv_.wait_until(l, deadline);
        }
        while (!fq_.empty()) {
          batch.push_back(std::move(fq_.front()));
          fq_.pop_front();
        }
        fq_crops_ = 0;
      }
      const auto t0 = Clock::now();
      decode_formulas(batch);
      formula_busy_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
      for (PageWork &w : batch) to_assembly(std::move(w));
    }
  }

  // Never throws. If the run fails, so does every document in the batch.
  void decode_formulas(std::vector<PageWork> &batch) {
    try {
      std::vector<FormulaCrop> crops;
      std::vector<std::pair<Doc *, int>> doc_crops;  // crops per live document
      std::vector<char> in_run(batch.size(), 0);
      for (size_t i = 0; i < batch.size(); ++i) {
        PageWork &w = batch[i];
        if (w.doc->failed.load()) continue;  // dropped by an assembly thread
        in_run[i] = 1;
        for (size_t k = 0; k < w.crop_px.size(); ++k)
          crops.push_back({w.crop_px[k].data(), static_cast<size_t>(w.crop_meta[k][1]) * 3, w.crop_meta[k][1],
                           w.crop_meta[k][2]});
        auto it = std::find_if(doc_crops.begin(), doc_crops.end(), [&](const auto &dc) { return dc.first == w.doc; });
        if (it == doc_crops.end()) doc_crops.push_back({w.doc, 0}), it = doc_crops.end() - 1;
        it->second += static_cast<int>(w.crop_px.size());
      }
      if (crops.empty()) return;
      FormulaRecognizer &f = m_.formula();
      const int steps0 = f.steps_run;
      const auto t = Clock::now();
      const std::vector<std::string> latex = f.run(crops, m_.formula_stream());
      const double ms = ms_since(t);
      const int steps = f.steps_run - steps0;
      size_t c = 0;
      for (size_t i = 0; i < batch.size(); ++i) {
        PageWork &w = batch[i];
        if (!in_run[i]) continue;
        for (size_t k = 0; k < w.crop_px.size(); ++k, ++c) w.result.formulas.push_back({w.crop_meta[k][0], latex[c], 1.f});
        w.crop_px.clear();  // the crops are done with
      }
      // A shared run serves each of its documents in full.
      for (auto &[d, n] : doc_crops) {
        std::lock_guard l(d->asm_mu);
        d->asm_stats.formulas += n;
        d->asm_stats.formula_ms += ms;
        ++d->asm_stats.formula_batches;
        d->asm_stats.formula_steps += steps;
      }
    } catch (...) {
      for (PageWork &w : batch) fail(*w.doc, std::current_exception());  // every page here has crops
    }
  }

  // The lane's page in grey, for LayoutNet (rules and image branch). Converted on
  // the GPU from the page already there: on the host (tn::grey_from_bgr, same
  // weights) it took 2-3 ms of the GPU thread's time per table page.
  std::vector<uint8_t> grey_page(int lane_index, int w, int h) {
    LayoutLane &lane = m_.lane(lane_index);
    const size_t n = static_cast<size_t>(w) * h;
    hp::core::CudaPtr<uint8_t> &d = grey_dev_[lane_index];
    if (grey_cap_[lane_index] < n) d.reset(grey_cap_[lane_index] = n);
    launch_bgr_to_grey(lane.page.get(), static_cast<size_t>(w) * 3, w, h, d.get(), lane.stream);
    std::vector<uint8_t> g(n);
    CUDA_CHECK(cudaMemcpyAsync(g.data(), d.get(), n, cudaMemcpyDeviceToHost, lane.stream));
    lane.stream.sync();
    return g;
  }

  // ── assembly threads ──────────────────────────────────────────────────────
  // Each takes the next page: LayoutNet on its Table regions, reading order and
  // Markdown (OrderNet), then the document's sink. The CPU work runs in
  // parallel; LayoutNet and OrderNet calls take turns on their one context.

  void stop_assembly() {
    {
      std::lock_guard l(fmu_);
      fstop_ = true;
    }
    fcv_.notify_all();
    if (formula_.joinable()) formula_.join();  // first: it feeds the assembly queue
    {
      std::lock_guard l(amu_);
      astop_ = true;
    }
    acv_.notify_all();
    for (std::thread &t : assembly_)
      if (t.joinable()) t.join();
  }

  void assembly_loop() {
    for (;;) {
      std::optional<PageWork> w;
      {
        std::unique_lock l(amu_);
        acv_.wait(l, [&] { return !aq_.empty() || astop_; });
        if (aq_.empty()) return;
        w.emplace(std::move(aq_.front()));
        aq_.pop_front();
      }
      const auto t0 = Clock::now();
      Doc &d = *w->doc;
      if (!d.failed.load()) {
        try {
          deliver(*w, d);
        } catch (...) {
          fail(d, std::current_exception());
        }
      }
      w.reset();
      assembly_busy_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
      finish_pages(d, 1);  // `d` may be gone now
    }
  }

  void deliver(PageWork &w, Doc &d) {
    ParseStats st;  // this page's share, added under the document's lock
    PageResult &r = w.result;
    if (r.ok) {
      std::vector<ModelTable> model_tables;
      if (!w.grey.empty()) {
        const auto tt = Clock::now();
        const float k = r.dpi / 72.f;
        const tn::PageInput in = table_input(w);
        tdump::set_page(r.page);
        // Cell detector per Table region (table_cells.h); LayoutNet for the regions it leaves (no
        // interior vertical rules, grid mostly filler, text outside its cells) or for every region
        // when it is not loaded / not chosen.
        const bool cells = m_.has_cells() && d.table_model != TableModel::kLayoutNet;
        std::vector<std::array<float, 4>> ln_regions;  // regions LayoutNet decides (cells mode)
        std::vector<CellCrop> ln_crop;                 // their crops, and cell tables if already built:
        std::vector<CellTable> ln_spare;               // for when LayoutNet finds no table there
        bool run_ln = !cells;
        CellOptions co;
        if (d.table_model == TableModel::kCells) co.fallback_filler = co.fallback_leftover = 2.f, co.min_v_rules = 0;
        std::vector<CellText> texts;
        if (cells) {
          texts.reserve(in.units.size());
          // Words, not units: a text-layer unit can run across neighbouring cells ("12.3 45.6" as one
          // span), and placing it by its centre would put both values in one cell.
          for (const tn::Unit &u : in.units) {
            if (u.q == 0 && u.words.size() > 1) {
              for (const tn::Word &wd : u.words)
                texts.push_back({static_cast<float>(wd.x0) * k, static_cast<float>(u.pbox[1]) * k,
                                 static_cast<float>(wd.x1) * k, static_cast<float>(u.pbox[3]) * k, wd.text});
            } else {
              texts.push_back({static_cast<float>(u.pbox[0]) * k, static_cast<float>(u.pbox[1]) * k,
                               static_cast<float>(u.pbox[2]) * k, static_cast<float>(u.pbox[3]) * k, u.text});
            }
          }
          for (const LayoutBox &b : r.layout) {
            if (b.role != Role::kTable) continue;
            // Crop, deskew and count the rules first (CPU, cheap): a table without interior vertical
            // rules goes to LayoutNet without running the detector at all.
            CellCrop cc = prepare_crop(in.grey.data(), in.px_w, in.px_h, {b.x0, b.y0, b.x1, b.y1}, co);
            CellTable ct;
            const bool gated = cc.v_rules >= co.min_v_rules;
            if (gated) ct = cell_table(m_.cells(), cc, texts, k, co, m_.table_stream());
            if (tdump::enabled()) {
              const bool accept = gated && ct.ok && has_text(ct.grid) && ct.filler <= co.fallback_filler &&
                                  ct.leftover <= co.fallback_leftover;
              const char *why = !gated ? "no interior vertical rule: LayoutNet"
                                : !ct.ok ? "detector found no grid: LayoutNet"
                                : !has_text(ct.grid) ? "no text in its cells: LayoutNet"
                                : ct.filler > co.fallback_filler ? "grid mostly filler: LayoutNet"
                                : ct.leftover > co.fallback_leftover ? "text outside its cells: LayoutNet"
                                : "cell detector's table taken";
              t_dump_regions.push_back(dump_cell_region(r.page, static_cast<int>(t_dump_regions.size()),
                                                        {b.x0, b.y0, b.x1, b.y1}, cc, gated ? &ct : nullptr, co));
              t_dump_regions.back()["gate"] = {{"v_rules", cc.v_rules}, {"min_v_rules", co.min_v_rules}, {"passed", gated}};
              t_dump_regions.back()["decision"] = why;
              t_dump_regions.back()["cells_accepted"] = accept;
            }
            if (std::getenv("HP_CELLS_DEBUG"))
              std::fprintf(stderr, "table_cells: page %d region %.0f,%.0f,%.0f,%.0f rules v%d h%d cells %d filler %.2f leftover %.2f\n",
                           r.page + 1, b.x0, b.y0, b.x1, b.y1, cc.v_rules, cc.h_rules, ct.detected, ct.filler, ct.leftover);
            if (gated && ct.ok && has_text(ct.grid) && ct.filler <= co.fallback_filler && ct.leftover <= co.fallback_leftover) {
              model_tables.push_back({ct.box[0], ct.box[1], ct.box[2], ct.box[3], std::move(ct.grid), k});
              ++st.cell_tables;
            } else if (co.fallback_filler <= 1.f || co.fallback_leftover <= 1.f || co.min_v_rules > 0) {
              ln_regions.push_back({b.x0, b.y0, b.x1, b.y1});
              ln_crop.push_back(gated ? CellCrop{} : std::move(cc));
              ln_spare.push_back(std::move(ct));
              run_ln = true;
            }
          }
        }
        std::vector<char> ln_hit(ln_regions.size(), 0);
        if (run_ln && m_.has_tables())
          for (tn::Table &t : tn::run_page(m_.tablenet(), in, m_.table_stream())) {
            const float x0 = static_cast<float>(t.bbox[0]) * k, y0 = static_cast<float>(t.bbox[1]) * k;
            const float x1 = static_cast<float>(t.bbox[2]) * k, y1 = static_cast<float>(t.bbox[3]) * k;
            if (cells) {  // only a table on a region the cell detector left (assemble_page's rule:
                          // overlap >= half the smaller box; one LayoutNet table may cover two regions)
              bool on_region = false;
              for (size_t g = 0; g < ln_regions.size(); ++g) {
                const auto &q = ln_regions[g];
                const float ix = std::min(x1, q[2]) - std::max(x0, q[0]), iy = std::min(y1, q[3]) - std::max(y0, q[1]);
                if (ix <= 0 || iy <= 0) continue;
                const float small = std::min((x1 - x0) * (y1 - y0), (q[2] - q[0]) * (q[3] - q[1]));
                if (ix * iy >= 0.5f * std::max(small, 1.f)) ln_hit[g] = 1, on_region = true;
              }
              if (!on_region) continue;
            }
            if (!has_text(t.grid)) continue;
            model_tables.push_back({x0, y0, x1, y1, std::move(t.grid), k});
          }
        // A region LayoutNet returned no table for gets the cell table (better than the span-geometry
        // grid), built now if the ruling gate skipped the detector.
        if (tdump::enabled())  // which LayoutNet regions got a LayoutNet table
          for (auto &jr : t_dump_regions)
            if (!jr["cells_accepted"].get<bool>())
              for (size_t g = 0; g < ln_regions.size(); ++g)
                if (jr["region"] == nlohmann::json(ln_regions[g])) jr["layoutnet_table"] = static_cast<bool>(ln_hit[g]);
        for (size_t g = 0; g < ln_regions.size(); ++g) {
          if (ln_hit[g]) continue;
          if (!ln_spare[g].ok && !ln_crop[g].px.empty()) {
            const CellCrop crop_copy = tdump::enabled() ? ln_crop[g] : CellCrop{};
            ln_spare[g] = cell_table(m_.cells(), ln_crop[g], texts, k, co, m_.table_stream());
            if (tdump::enabled())
              for (auto &jr : t_dump_regions)
                if (jr["region"] == nlohmann::json(ln_regions[g])) {
                  nlohmann::json sp = dump_cell_region(r.page, jr["index"].get<int>(), ln_regions[g], crop_copy, &ln_spare[g], co, "spare");
                  jr["spare_cells"] = sp["cells"];
                }
          }
          if (tdump::enabled())
            for (auto &jr : t_dump_regions)
              if (jr["region"] == nlohmann::json(ln_regions[g]))
                jr["fallback"] = ln_spare[g].ok && has_text(ln_spare[g].grid) ? "LayoutNet gave none: cell detector's table"
                                                                               : "LayoutNet gave none, no cell table: text-geometry grid";
          if (ln_spare[g].ok && has_text(ln_spare[g].grid)) {
            CellTable &ct = ln_spare[g];
            model_tables.push_back({ct.box[0], ct.box[1], ct.box[2], ct.box[3], std::move(ct.grid), k});
            ++st.cell_tables;
          }
        }
        st.table_ms += ms_since(tt);
        ++st.table_pages;
        st.model_tables += static_cast<int>(model_tables.size());
        if (tdump::enabled() && !t_dump_regions.empty()) {
          nlohmann::json j = {{"page", r.page + 1}, {"dpi", r.dpi}, {"w", r.width}, {"h", r.height}, {"route", r.route},
                              {"regions", t_dump_regions}};
          tdump::write_json("p" + std::to_string(r.page + 1) + "_tables.json", j);
        }
        t_dump_regions.clear();
      }
      // Extracted regions: PNG per crop, named p<page>-<kind>-<n>.png; the image classes become
      // Markdown links where they stand.
      std::vector<ImageLink> links;
      std::vector<size_t> ext_of;  // r.images[j] -> its pixels in w.ext_px (encoded after assembly)
      if (!w.ext_px.empty()) {
        std::vector<int> n_kind(kRoles, 0);
        std::vector<size_t> by_pos(w.ext_px.size());  // numbered top to bottom, then left to right
        for (size_t k = 0; k < by_pos.size(); ++k) by_pos[k] = k;
        std::stable_sort(by_pos.begin(), by_pos.end(), [&](size_t a, size_t b) {
          const LayoutBox &p = r.layout[w.ext_meta[a][0]], &q = r.layout[w.ext_meta[b][0]];
          return p.y0 != q.y0 ? p.y0 < q.y0 : p.x0 < q.x0;
        });
        for (const size_t k : by_pos) {
          const int li = w.ext_meta[k][0];
          const LayoutBox &b = r.layout[li];
          const bool logo = label_of(b) == "header_image" || label_of(b) == "footer_image";
          ExtractedImage im{li, logo ? Role::kPicture : b.role, 0, 0, 0, 0, 0, 0, {}, {}};
          im.name = "p" + std::to_string(r.page + 1) + "-" + extract_kind(im.role) + "-" +
                    std::to_string(++n_kind[static_cast<size_t>(im.role)]) + ".png";
          if (is_image_class(b.role) || b.role == Role::kTable)
            links.push_back({li, d.extract_prefix + im.name, extract_kind(b.role)});
          r.images.push_back(std::move(im));
          ext_of.push_back(k);
        }
      }
      const auto t = Clock::now();
      AssembledPage page = assemble_page(r.page, r.width, r.height, r.layout, w.items, merge_into_lines(w.items, &r.layout),
                                         r.formulas, model_tables, d.ordernet ? &m_.ordernet() : nullptr,
                                         m_.order_stream(), links, m_.config().layout == "v4");
      const double ams = ms_since(t);
      st.assemble_ms += ams;
      if (page.ordered_by_model) ++st.order_pages, st.order_ms += ams;
      r.markdown = std::move(page.markdown);
      r.tables = std::move(page.tables);
      r.reading_order = std::move(page.order);
      r.lines = std::move(page.lines);
      st.lines += static_cast<int>(r.lines.size());
      // Captions and notes of the tables and figures (crops.h), from the layout and the page's lines.
      {
        std::vector<std::string> box_text(r.layout.size());
        std::vector<std::vector<std::pair<float, int>>> in_box(r.layout.size());
        for (size_t j = 0; j < r.lines.size(); ++j) {
          const PageLine &l = r.lines[j];
          const float cx = 0.5f * (l.x0 + l.x1), cy = 0.5f * (l.y0 + l.y1);
          for (size_t k = 0; k < r.layout.size(); ++k) {
            const LayoutBox &b = r.layout[k];
            if (b.contains(cx, cy)) in_box[k].push_back({l.y0 * 4096.f + l.x0, static_cast<int>(j)});
          }
        }
        for (size_t k = 0; k < r.layout.size(); ++k) {
          std::ranges::sort(in_box[k]);
          for (const auto &[key, j] : in_box[k]) box_text[k] += (box_text[k].empty() ? "" : " ") + r.lines[j].text;
        }
        for (size_t k = 0; k < r.layout.size(); ++k)
          if ((is_image_class(r.layout[k].role) && !nested_image(r.layout, k)) || r.layout[k].role == Role::kTable) {
            ElementLinks el = link_captions(r.layout, k, box_text, r.width, r.height);
            if (!el.captions.empty() || !el.notes.empty()) r.element_links.push_back(std::move(el));
          }
        // Each region's place in the reading order: its first line's; a region without lines (a picture) goes
        // before the first line below it that it overlaps horizontally (else after everything); a region
        // holding another comes first.
        std::vector<int> rank(r.lines.size(), std::numeric_limits<int>::max());
        for (size_t p = 0; p < r.reading_order.size(); ++p)
          if (r.reading_order[p] >= 0 && r.reading_order[p] < static_cast<int>(rank.size())) rank[r.reading_order[p]] = static_cast<int>(p);
        std::vector<double> key(r.layout.size(), std::numeric_limits<double>::infinity());
        for (size_t k = 0; k < r.layout.size(); ++k)
          for (const auto &[y, j] : in_box[k])
            if (rank[j] != std::numeric_limits<int>::max()) key[k] = std::min(key[k], static_cast<double>(rank[j]));
        for (size_t k = 0; k < r.layout.size(); ++k) {
          if (key[k] != std::numeric_limits<double>::infinity()) continue;
          const LayoutBox &b = r.layout[k];
          double best = static_cast<double>(r.reading_order.size()) + 0.5;
          for (size_t j = 0; j < r.lines.size(); ++j) {
            const PageLine &l = r.lines[j];
            if (rank[j] == std::numeric_limits<int>::max() || 0.5f * (l.y0 + l.y1) <= b.y1 || std::min(l.x1, b.x1) <= std::max(l.x0, b.x0)) continue;
            best = std::min(best, rank[j] - 0.5);
          }
          key[k] = best;
        }
        std::vector<int> idx(r.layout.size());
        for (size_t k = 0; k < idx.size(); ++k) idx[k] = static_cast<int>(k);
        auto area_of = [&](int k) { return (r.layout[k].x1 - r.layout[k].x0) * (r.layout[k].y1 - r.layout[k].y0); };
        std::ranges::stable_sort(idx, [&](int a, int b) {
          if (key[a] != key[b]) return key[a] < key[b];
          if (r.layout[a].y0 != r.layout[b].y0) return r.layout[a].y0 < r.layout[b].y0;
          return area_of(a) > area_of(b);
        });
        r.element_order.assign(r.layout.size(), 0);
        for (size_t p = 0; p < idx.size(); ++p) r.element_order[idx[p]] = static_cast<int>(p);
        r.box_text = std::move(box_text);
      }
      // Crops: the element with its margin (and its caption / notes), cut from the copied area and encoded.
      for (size_t j = 0; j < r.images.size(); ++j) {
        ExtractedImage &im = r.images[j];
        const auto [li, cw, ch, cx0, cy0] = w.ext_meta[ext_of[j]];
        Box4 c = margin_box(r.layout, static_cast<size_t>(li), std::max(4.f, 0.01f * static_cast<float>(r.width)), r.width, r.height);
        for (const ElementLinks &el : r.element_links) {
          if (el.element != li) continue;
          for (const std::vector<int> *v : {&el.captions, &el.notes})
            for (int q : *v) {
              const LayoutBox &o = r.layout[q];
              c = {std::min(c[0], o.x0 - 4), std::min(c[1], o.y0 - 4), std::max(c[2], o.x1 + 4), std::max(c[3], o.y1 + 4)};
            }
        }
        // Within the copied area (caption_search_box), in its pixel grid.
        const int x0 = std::clamp(static_cast<int>(c[0]), cx0, cx0 + cw - 1), y0 = std::clamp(static_cast<int>(c[1]), cy0, cy0 + ch - 1);
        const int x1 = std::clamp(static_cast<int>(std::ceil(c[2])), x0 + 1, cx0 + cw);
        const int y1 = std::clamp(static_cast<int>(std::ceil(c[3])), y0 + 1, cy0 + ch);
        const uint8_t *src = w.ext_px[ext_of[j]].data() + (static_cast<size_t>(y0 - cy0) * cw + (x0 - cx0)) * 3;
        im.x0 = static_cast<float>(x0), im.y0 = static_cast<float>(y0), im.x1 = static_cast<float>(x1), im.y1 = static_cast<float>(y1);
        im.w = x1 - x0, im.h = y1 - y0;
        const LayoutBox &eb = r.layout[static_cast<size_t>(li)];
        if (eb.shaped) {
          // PP-DocLayoutV3 outline: what lies in the element's box but outside its outline (and outside its captions
          // and notes) is some other content; it is painted white so the crop shows the element alone.
          std::vector<const LayoutBox *> keep;
          for (const ElementLinks &el : r.element_links)
            if (el.element == li)
              for (const std::vector<int> *v : {&el.captions, &el.notes})
                for (int q : *v) keep.push_back(&r.layout[static_cast<size_t>(q)]);
          std::vector<uint8_t> px(static_cast<size_t>(im.w) * im.h * 3);
          for (int y = 0; y < im.h; ++y) std::memcpy(&px[static_cast<size_t>(y) * im.w * 3], src + static_cast<size_t>(y) * cw * 3, static_cast<size_t>(im.w) * 3);
          for (int y = 0; y < im.h; ++y)
            for (int x = 0; x < im.w; ++x) {
              const float fx = x0 + x + 0.5f, fy = y0 + y + 0.5f;
              if (fx < eb.x0 || fx > eb.x1 || fy < eb.y0 || fy > eb.y1 || eb.contains(fx, fy)) continue;
              if (std::any_of(keep.begin(), keep.end(), [&](const LayoutBox *k) { return fx >= k->x0 && fx <= k->x1 && fy >= k->y0 && fy <= k->y1; })) continue;
              std::memset(&px[(static_cast<size_t>(y) * im.w + x) * 3], 255, 3);
            }
          im.png = encode_png_bgr(px.data(), im.w, im.h, static_cast<size_t>(im.w) * 3);
        } else {
          im.png = encode_png_bgr(src, im.w, im.h, static_cast<size_t>(cw) * 3);
        }
      }
      w.ext_px.clear();
      if (w.rot) {
        const float W0 = static_cast<float>(w.w0), H0 = static_cast<float>(w.h0);
        for (LayoutBox &b : r.layout) {
          box_to_original(b.x0, b.y0, b.x1, b.y1, w.rot, W0, H0);
          for (auto &v : b.poly) {  // each outline vertex as a point
            float px0 = v[0], py0 = v[1], px1 = v[0], py1 = v[1];
            box_to_original(px0, py0, px1, py1, w.rot, W0, H0);
            v = {px0, py0};
          }
        }
        for (PageLine &l : r.lines) box_to_original(l.x0, l.y0, l.x1, l.y1, w.rot, W0, H0);
        for (RectF &q : r.ocr_regions) box_to_original(q.x0, q.y0, q.x1, q.y1, w.rot, W0, H0);
        for (ExtractedImage &q : r.images) box_to_original(q.x0, q.y0, q.x1, q.y1, w.rot, W0, H0);
        r.width = w.w0, r.height = w.h0, r.rotation = w.rot;
      }
    }
    std::lock_guard l(d.asm_mu);
    ParseStats &a = d.asm_stats;
    a.table_ms += st.table_ms;
    a.table_pages += st.table_pages;
    a.model_tables += st.model_tables;
    a.cell_tables += st.cell_tables;
    a.assemble_ms += st.assemble_ms;
    a.order_pages += st.order_pages;
    a.order_ms += st.order_ms;
    a.lines += st.lines;
    if (d.failed.load()) return;  // another page's sink failed meanwhile
    (*d.sink)(std::move(r));
  }

  ModelSet &m_;
  RenderPool &pool_;
  int wake_fd_ = -1;  // eventfd: new document, failed document, or stop

  // Guarded by mu_: document hand-over, completion, errors, document slots.
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<Doc *> incoming_;
  std::vector<int> free_doc_slots_;
  bool stop_ = false;

  // While-in-flight totals for ParseStats::render_wait_ms / assembly_busy_ms /
  // formula_busy_ms.
  std::atomic<int64_t> render_wait_ns_{0}, assembly_busy_ns_{0}, formula_busy_ns_{0};

  // GPU thread only.
  std::vector<Doc *> docs_;  // documents that may still get or return page jobs
  size_t rr_ = 0;            // round-robin position in docs_
  std::vector<int> free_slots_;
  int outstanding_ = 0;      // page jobs submitted, Done not yet received
  bool pool_dead_ = false;
  std::array<LaneJob, ModelSet::kLanes> lanes_;
  int next_lane_ = 0;
  std::array<hp::core::CudaPtr<uint8_t>, ModelSet::kLanes> grey_dev_;  // grey_page()
  std::array<size_t, ModelSet::kLanes> grey_cap_{};
  std::vector<Ready> ready_;  // rendered pages waiting for the GPU (start_next)
  uint64_t slot_turns_ = 0, gpu_turns_ = 0;

  // Formula queue.
  static constexpr auto kFormulaGather = std::chrono::milliseconds(100);  // longest wait for a fuller cohort
  std::mutex fmu_;
  std::condition_variable fcv_;
  std::deque<PageWork> fq_;
  size_t fq_crops_ = 0;         // crops queued
  Clock::time_point fq_since_;  // the oldest queued page's arrival
  bool fstop_ = false;
  // Pages of documents with formulas that have not left the GPU thread yet.
  std::atomic<int> formula_upstream_{0};

  // Assembly queue.
  std::mutex amu_;
  std::condition_variable acv_;
  std::deque<PageWork> aq_;
  bool astop_ = false;

  std::vector<std::thread> assembly_;
  std::thread formula_, gpu_;
};

PagePipeline::PagePipeline(ModelSet &models, RenderPool &pool, int assembly_threads)
    : impl_(std::make_unique<Impl>(models, pool, assembly_threads)) {}
PagePipeline::~PagePipeline() = default;

ParseStats PagePipeline::parse(std::span<const uint8_t> pdf, const ParseOptions &opt, const PageSink &sink) {
  return impl_->parse(pdf, opt, sink);
}

}  // namespace hp
