# Usage

- [Command line](#command-line)
- [Layout pipelines](#layout-pipelines)
- [Table-cell detector](#table-cell-detector)
- [Script router](#script-router)
- [Extracting images and tables](#extracting-images-and-tables)
- [HTTP server and web interface](#http-server-and-web-interface)
- [CPU build](#cpu-build)

## Command line

```sh
hyperparse <in.pdf> [options]
```

With neither `--md` nor `--json`, the Markdown goes to standard output, and progress and the
summary go to stderr, so `hyperparse doc.pdf | less` or `hyperparse doc.pdf 2>/dev/null > doc.md`
work as they read. `-` as `FILE` means standard output:

```sh
hyperparse doc.pdf                           # Markdown to the terminal
hyperparse doc.pdf --json - | jq .           # JSON lines to the terminal, a page at a time
hyperparse doc.pdf --md doc.md --json -      # Markdown to a file, JSON to the terminal
```

| Option | Description |
|---|---|
| `--md FILE` | Write the whole document as Markdown (default: standard output). |
| `--json FILE` | Write one JSON object per page (regions, lines, formulas, tables, reading order). `--json -` alone prints the JSON instead of the Markdown. |
| `--ocr auto\|all\|none` | `auto` keeps a usable text layer and runs OCR on the rest (default). `all` runs OCR on every page. `none` uses only the text layer and the layout. |
| `--dpi N` | Render resolution for pages that need OCR (default 150). |
| `--extract LIST` | Save regions as PNG files. See below. |
| `--extract-dir DIR` | Folder for the saved images (default `<name>_images/` next to the Markdown file, or in the current folder when the Markdown goes to standard output). |
| `--det-model`, `--rec-model`, `--ocr-model` | OCR model size for detection, recognition, or both: `tiny` (default), `small` or `medium`. `--rec-model nano` reads Latin lines with OCRia-nano-1's recognizer (INT8) and leaves other scripts to PP-OCRv6 tiny: IDL scans word F1 0.892 -> 0.915, slightly lower on old math scans and rotated pages. |
| `--no-formula` | Skip formula recognition. |
| `--no-tables` | Load no table model (neither LayoutNet nor the table-cell detector) and build tables from text positions. |
| `--table-model auto\|cells\|layoutnet` | Which model gives table structure. `auto` (default) uses the table-cell detector for ruled tables when it is installed and LayoutNet for the rest; `cells` uses the detector for every table; `layoutnet` never uses it. Server: `table_model=` per request, `--table-model` for the default. |
| `--layout-model dfine\|v4` | The layout pipeline: `dfine` (default), D-FINE layout with OrderNet reading order, or `v4`, PP-DocLayoutV4 with its own reading order. See [Layout pipelines](#layout-pipelines). Server: the same flag. |
| `--no-ordernet` | D-FINE pipeline: use XY-cut reading order instead of the OrderNet model. No effect with `v4`. |
| `--no-scripts` | Keep PP-OCRv6's reading of every OCR line instead of re-reading lines in other scripts with Indra OCR (the [script router](#script-router)). Server: the same flag. |
| `--small-text-model M` / `--small-text-det M` / `--small-text-pt N` | Off by default (`none`). With a tier, pages of small print (most detected lines at most N pt high, 10.5) are detected again and read by the M tier; `--small-text-det none` re-reads the default detector's lines instead. olmOCR long_tiny_text 80.3 -> 84.2, multi_column 77.0 -> 78.1 with the small tier, but scans slow from 44 to 18 pages per second with `medium`, and it takes ~0.75 GB more GPU memory (`--gpu-memory auto` leaves it out unless 1 GiB stays free beyond the estimate). Server: the same flags. |
| `--gpu-memory auto\|full` | `auto` (default): if the GPU has too little free memory at load, leave out the small-print tier, then the formula model, then the table models. `full` loads everything. |
| `--models DIR` | Use model files from a local folder instead of Hugging Face. |
| `--prepare-models` | Download the models, build the engines and exit. It prepares the models the other options ask for, so run it once more with `--layout-model v4` for the V4 pipeline. |

Run `hyperparse --help` for the full list, including worker counts and model choices.

## Layout pipelines

`--layout-model` chooses between two layout pipelines. Text-layer routing, OCR, the script router,
page orientation, formulas, tables and image extraction are the same in both. The layout model,
the reading order and the way regions become Markdown differ.

| | `dfine` (default) | `v4` |
|---|---|---|
| Layout model | D-FINE from SoMark OXR-1.0: 19.3 million parameters, 960 x 960 letterboxed input | PP-DocLayoutV4: 34.3 million parameters, 800 x 800 stretched input (resized on the GPU with OpenCV's bicubic filter) |
| Region classes | 12: text, title, caption, footnote, formula, table, picture, code, stamp, chemical structure, page header, page footer | 25: text, paragraph title, document title, abstract, algorithm, aside text, chart, table of contents, display formula, inline formula, formula number, figure title, footnote, image footnote, header, footer, header image, footer image, image, page number, reference, reference entry, seal, table, vertical text |
| Region shape | A box | A box and its four corners; for tilted regions the corners decide which lines belong to the region |
| Reading order | OrderNet orders the text lines and groups them into paragraphs, headings and lists | The model's reading-order heads order the regions; lines keep their order inside a region |
| Markdown | Headings, paragraphs and lists from OrderNet's blocks | Headings from title regions, plus bold, larger or all-capital lines in text regions; heading levels from font size and section numbering; lists from bullets and numbers; table-of-contents rows; asides as quotes; references as a list; each display formula on one line with its number; inline formulas in OCR'd text read by the formula model |
| Figures | Each picture region | Panels that touch, or rows and columns of similar panels, together with their short labels, become one figure, saved as one image with `--extract images`; header and footer logos are saved too |
| GPU memory | Layout 454 MB, OrderNet 92 MB | Layout 434 MB |

Both pipelines mark page headers, footers and page numbers as page furniture; `v4` also treats text
standing in a side margin, such as arXiv's identifier stamp, as furniture. In the JSON, every region has `cls` (the layout model's own class), `pp` (its
PP-DocLayout name) and `role` (what hyperparse does with it); with `v4` it also has `order`
(its reading-order rank) and `poly` (its four corners). hyperparse's V4 matches the reference
implementation in Transformers: on 1,651 OmniDocBench pages, 96.7% of the reference's regions
are found with the same class at IoU >= 0.7, and their reading order agrees with Kendall tau
0.9955.

`HP_V4_INLINE` controls inline formulas with `v4`: `ocr` (default) puts the formula model's LaTeX
only into OCR'd lines, because a text layer already holds the math as text; `all` puts it into
every line; `0` turns it off.

Which to use, from reading both outputs on born-digital, scanned and mixed documents: `v4` keeps
document titles that `dfine` misses and gives better heading levels, lists and tables of contents,
and it saves multi-panel figures whole. `dfine` finds page headers and footers more reliably and
did better on a scanned title page; `v4` missed a cover photo and a logo that `dfine` found. With
`v4`, a short bold line such as a signature name can become a heading.

## Table-cell detector

A YOLOv8 table-cell detector (640 x 640, from a phone OCR stack; `table_cells_fp16.onnx` in the
models repo) reads ruled tables better than LayoutNet. Each Table
region is cropped, deskewed and letterboxed, its cells are detected and clustered into rows and
columns, and the page's words fill them. In `auto` mode a table without interior vertical rules, or
one whose cells the detector mostly missed, keeps LayoutNet's structure. With a models snapshot from
before the detector was added (offline), every table is LayoutNet's.

| Benchmark | LayoutNet | `auto` |
|---|---|---|
| OmniDocBench, 597 tables (TEDS) | 0.643 | **0.730** |
| 270 synthetic tables: clean, text layer, scan (TEDS) | 0.830, 0.817, 0.583 | **0.845, 0.831, 0.598** |
| olmOCR-bench table tests | 75.3 | **76.4** |
| OmniParseBench (tables_derived) | 76.0 (76.8) | 76.1 (76.9) |

## Script router

PP-OCRv6's dictionaries cover Latin, Chinese, Japanese and a little Greek, so OCR lines in other scripts used to come out
as Latin-looking or Chinese noise. The script router reads them again with [Indra OCR 1.2](https://huggingface.co/datalab-to/indra-ocr)'s
recognizers (`indra/` in the models repo, TensorRT, about 26 MB of weights):

1. every OCR line is cropped on the GPU as Indra's ink map, and Indra's script classifier sorts the lines into four
   groups: base (Latin, Greek, Cyrillic, Devanagari, Bengali), CJK (with Hangul), right-to-left (Arabic, Hebrew, ...)
   and world (the other Indic scripts, Thai, Lao, Khmer, Myanmar, Armenian, Georgian, Ethiopic, ...);
2. the group's recognizer reads CJK, right-to-left and world lines, and Indra's base recognizer reads the base lines
   PP-OCRv6 is unsure of. Each recognizer reads a page's 8 widest candidates first and the rest only if one of them is
   in another script, so a Latin page costs at most a few reads;
3. a reading replaces PP-OCRv6's only when its script is one PP-OCRv6 does not read (not Latin, Han, kana or digits
   and punctuation) and has at least two letters of it. Right-to-left readings are put in logical order.

hp's own text detector is kept: it finds the lines of every script; only the recognition was missing. `--no-scripts`
turns the router off. Small OCR tier, same server and settings:

| Benchmark | Without | With the router |
|---|---|---|
| OmniParseBench | 77.1 | **78.2** |
| — multilingual PDFs (`multiling_finepdfs`) | 62.7 | **78.6** |
| — degraded copies (`synth_copies`) | 67.7 | **75.7** |
| — real-document photos (`realdoc_pages`) | 74.2 | **77.5** |
| ParseBench-2 | 61.4 | **61.7** |
| ParseBench-1 | 56.1 | **56.2** |
| olmOCR-bench | 65.9 | 65.9 |

It costs about 9% of throughput on mixed documents, 16% on all-OCR scans and nothing measurable on born-digital papers
(merged300 84 → 77 pages/s, scans100 43 → 36, arxiv100 24.5 → 24.4), and about 400 MB more GPU memory at the peak.
OCRia-nano-1's script router and recognizers (the same design) were compared on the same pages and line crops and
read worse: OmniParseBench 77.3 instead of 77.8 on hp's lines, and a mean character error rate of 0.083 instead of
0.056 over 20 non-Latin scripts.

## Extracting images and tables

`--extract` takes a comma-separated list of groups or layout classes:

| Value | Saves | In the Markdown |
|---|---|---|
| `images` | Pictures (photos, charts, diagrams), chemical structures and stamps; with `v4`, also header and footer logos, and multi-panel figures as one image | `![picture](doc_images/p3-picture-1.png)` at the picture's place in the reading order. Text inside the picture is left out of the surrounding prose. |
| `tables` | Tables | `![table](doc_images/p5-table-1.png)` directly before the parsed HTML table. |
| `formulas` | Display formulas | The LaTeX stays as it is. The image is saved but not linked. |
| `all` | All three groups | As above. |
| A class name, such as `code-block`, `title` or, with `v4`, `seal` | That layout class | The text stays as text. The image is saved but not linked. |

Example:

```sh
hyperparse report.pdf --md out/report.md --extract images,tables
```

This writes `out/report.md` and the images to `out/report_images/`, named by page, type and
position, for example `p3-picture-1.png`. The links in the Markdown are relative to the Markdown
file, so the two can be moved together. Images are cropped from the page as rendered (150 DPI by
default) and are always upright. Without `--extract`, no images are saved and the output is the
same as before.

## HTTP server and web interface

```sh
hyperparse_server --port 8080
```

| Endpoint | Description |
|---|---|
| `POST /parse` | Parse a PDF and return JSON for all pages, or Markdown with `format=markdown`. |
| `POST /parse/stream` | Parse a PDF and stream each page as a JSON line as soon as it is ready. |
| `GET /models`, `POST /models/config` | Show the loaded models, or switch the OCR model sizes on a running server. |
| `GET /health`, `GET /metrics` | Health checks and Prometheus metrics. |
| `GET /logs`, `PUT /logs/level` | The server's most recent 5,000 log lines as JSON, and its log level, changeable while it runs. |
| `GET /docs` | Full API documentation. |

The PDF can be sent as the raw request body, as a multipart form field named `file`, or as base64
in JSON. Parsing options are query parameters: `ocr`, `dpi`, `formulas`, `tables`, `table_model`,
`order`, `markdown`, `format` and `extract`. The layout pipeline is chosen for the whole server
with `--layout-model`. With `extract`, each page's JSON lists its images with their
PNG data in base64. With `format=markdown`, the images are embedded in the Markdown as data URIs.

Open the server in a browser (`/` or `/ui`) to use the web interface. You can drop in a PDF and
see it next to the parsed result, with both panes scrolling together page by page. The interface
shows the rendered Markdown, the raw Markdown, the JSON and any extracted images, and you can copy
or download each of them. It also lets you switch the OCR model sizes on the running server. The
Logs view follows the server's log as it is written: filter it by level, component or text, open a
line to see all its fields, change the server's log level, or download the lines.

## Logging

Every program writes one line per event to standard error, at one of five levels:

| Level | What it is for |
|---|---|
| `debug` | Details for diagnosing a problem: stage timings, TensorRT's notes, per-model GPU memory |
| `info` | What a run did: models loaded, a summary per document (the default level) |
| `warning` | Something was off but the run went on: a model left out for lack of GPU memory, a refused request |
| `error` | An operation failed: a page, a request, an engine that would not load |
| `critical` | The process cannot go on, for example a CUDA fault that leaves the GPU unusable |

```
2026-12-14 03:41:55.820 INFO     engine  models loaded  ms=2152 gpu="NVIDIA GeForce RTX 4050 Laptop GPU" models=full
2026-12-14 03:41:55.823 WARNING  server  request refused  method=POST path=/parse status=400 code=INVALID_PDF
```

Choose the level with `--log-level debug|info|warning|error|critical|off` (or `-v` for debug and
`-q` for warning), or with the `HP_LOG_LEVEL` environment variable. `--log-format json` (or
`HP_LOG_FORMAT=json`) writes one JSON object per line instead, for log collectors. Lines are
coloured when standard error is a terminal; `NO_COLOR=1` turns that off. TensorRT's very verbose
build messages appear only with `HP_TRT_VERBOSE=1`, at debug level.

## CPU build

For born-digital PDFs on a machine without an NVIDIA GPU, there is a CPU build: one binary,
`hyperparse_cpu`, that reads the PDF's text layer and writes Markdown. It needs only a C++20
compiler (tested with GCC 16), CMake 3.24+ and Ninja; no CUDA, no TensorRT and no models.

```sh
cmake -S . -B build-cpu -G Ninja -DHP_CPU_ONLY=ON   # downloads PDFium and the JSON header into build-cpu/_deps
ninja -C build-cpu
cmake --install build-cpu                          # dist/bin/hyperparse_cpu + dist/lib/libpdfium.so, linked into ~/.local/bin

hyperparse_cpu doc.pdf --md doc.md                 # or without --md: Markdown to standard output
hyperparse_cpu paper.pdf --pages 3-5               # pages 3 to 5 only
```

It runs the same code as the GPU build for everything that needs no model: the text layer with its
inline styles, math as LaTeX (see Formulas in the [feature table](design.md#features)), lines and paragraphs,
headings, XY-cut reading order and the document pass (running headers and footers left out,
paragraphs joined across pages). It takes about 4 ms per page on one laptop CPU core (68 arXiv
papers, 1,936 pages, in 8 seconds).

What it leaves out is everything the GPU build reads from pixels or a layout model:

- Pages without a usable text layer (scans, broken fonts) are skipped. Pages where only some parts
  need OCR (text inside images, unreadable glyphs) keep their readable text. The Markdown marks both
  with an HTML comment such as `<!-- needs OCR (scanned): not read by the CPU build -->`.
- A scan that carries its own hidden OCR text is read from that text, and marked as such.
- There are no layout regions: no tables as tables, no figure or formula crops, no captions or
  footnote placement, and display formulas are read from their glyphs rather than by the formula
  model, so tall structures such as stacked limits come out in pieces.

`-DHP_LINK_DIR=<dir>` links the binary somewhere else, and an empty value means no link, as for the
GPU build.
