#pragma once
// Table pipeline intermediates for inspection (HP_TABLE_DUMP=<dir>): per Table region the crop, deskew and ruling
// count, the cell detector's boxes and grid, LayoutNet's units, probabilities and decoded tables, and which branch
// gave the final table. Off (no work at all) when the variable is unset. Files: p<page>_*.json / .pgm.

#include <cstdint>
#include <string>

#include <nlohmann/json.hpp>

namespace hp::tdump {

bool enabled();
// The page the calling thread is assembling (file names).
void set_page(int page);
int page();
void write_json(const std::string &name, const nlohmann::json &j);
void write_pgm(const std::string &name, const uint8_t *px, int w, int h);

}  // namespace hp::tdump
