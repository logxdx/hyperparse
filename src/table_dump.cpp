#include "table_dump.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace hp::tdump {
namespace {

const std::string &root() {
  static const std::string d = [] {
    const char *v = std::getenv("HP_TABLE_DUMP");
    std::string s = v ? v : "";
    if (!s.empty()) std::filesystem::create_directories(s);
    return s;
  }();
  return d;
}

thread_local int t_page = -1;

}  // namespace

bool enabled() { return !root().empty(); }
void set_page(int p) { t_page = p; }
int page() { return t_page; }

void write_json(const std::string &name, const nlohmann::json &j) {
  if (!enabled()) return;
  std::ofstream(root() + "/" + name) << j.dump(1);
}

void write_pgm(const std::string &name, const uint8_t *px, int w, int h) {
  if (!enabled() || w <= 0 || h <= 0) return;
  std::ofstream f(root() + "/" + name, std::ios::binary);
  f << "P5\n" << w << " " << h << "\n255\n";
  f.write(reinterpret_cast<const char *>(px), static_cast<std::streamsize>(w) * h);
}

}  // namespace hp::tdump
