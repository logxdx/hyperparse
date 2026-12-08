# hyperparse

hyperparse is a PDF parser that runs on an NVIDIA GPU. It turns a PDF into layout regions, text
lines, tables, LaTeX formulas and Markdown, and it can save pictures and tables as images. It is
written in C++ and CUDA, runs every model through TensorRT, and parses 26 to 95 pages per second
on a 6 GB laptop GPU: formula-heavy papers at the low end, born-digital documents at the high end.
It has two layout pipelines: D-FINE with OrderNet reading order (the default) and PP-DocLayoutV4
with its own reading order (`--layout-model v4`).

## Contents

- [Why hyperparse](#why-hyperparse)
- [Features](#features)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Performance](#performance)
- [Accuracy](#accuracy)
- [Design](#design)
- [Repository layout](#repository-layout)
- [Acknowledgements and licenses](#acknowledgements-and-licenses)

## Why hyperparse

Hosted document-parsing services are expensive at volume, and most open-source pipelines expect a
large GPU and a Python runtime. hyperparse is built to do the same job on a single consumer GPU:

- It uses the PDF's own text wherever that text is usable, and runs OCR only on the pages or
  regions that need it.
- Every model runs as a TensorRT engine built for your exact GPU.
- There is no Python on the processing path.

## Features

| Area | What it does |
|---|---|
| Layout | Two pipelines (see [Layout pipelines](#layout-pipelines)). D-FINE, the default, finds 12 region types: text, title, table, picture, formula, caption, code, stamp, chemical structure, footnote, page header and page footer. PP-DocLayoutV4 finds 25, adding document titles, abstracts, asides, references, tables of contents, charts, inline formulas, seals and header and footer logos. |
| Text | Keeps the PDF's text layer where it is usable and runs OCR elsewhere, per page or per region. Scans that are sideways or upside down are turned upright first, and so are pages whose text runs sideways, such as a landscape table on a portrait page. |
| OCR models | PP-OCRv6 in three sizes (tiny, small, medium), chosen separately for text detection and recognition. Tiny is the default. |
| Scripts | Lines in scripts PP-OCRv6 does not read (Cyrillic, Greek, Arabic, Hebrew, Indic scripts, Thai, Lao, Khmer, Hangul, Armenian, Georgian, Ethiopic, ...) are read again by Indra OCR's recognizers (see [Script router](#script-router)). |
| Reading order | D-FINE pipeline: OrderNet orders the lines on each page and groups them into paragraphs, headings and lists, with XY-cut as a fallback. V4 pipeline: the layout model's own reading-order heads order the regions. |
| Tables | LayoutNet recovers rows, columns, spanning cells and header rows, written as HTML inside the Markdown and cleaned up the way LiteParse does. Ruled tables take their structure from a table-cell detector instead (see [Table-cell detector](#table-cell-detector)). Without LayoutNet, tables are built from the text positions. |
| Formulas | Display formulas become LaTeX. Inline math is read from the PDF's glyphs as LaTeX, no model needed: PDFs made with pdfLaTeX (Computer Modern, Latin Modern, tx/px, AMS, Euler, mathptmx, mathpazo fonts), XeLaTeX and LuaLaTeX (unicode-math), Typst and Word (OpenType math fonts such as Cambria Math). |
| Styles | Bold, italic, code, strikethrough, underline, superscripts and subscripts from the text layer are kept as Markdown. |
| Images | Pictures, charts, chemical structures, stamps, tables and formulas can be saved as PNG files and linked from the Markdown. See [Extracting images and tables](#extracting-images-and-tables). |
| Output | Markdown for each page and for the whole document, and JSON with every region, line and table. |
| Interfaces | A command-line tool, an HTTP server with a job queue and streaming results, and a web interface. |

## Quick start

Requirements: Linux, an NVIDIA GPU from the Turing generation or newer, CUDA 13 and TensorRT 11.
[BUILDING.md](BUILDING.md) covers the TensorRT options and every path setting.

```sh
uv sync --project trt-env        # TensorRT 11.5 libraries (or use a system install)
cmake -S . -B build -G Ninja     # the first run downloads PDFium, Drogon and headers into build/_deps
ninja -C build
cmake --install build            # installs to dist/ and links the binaries into ~/.local/bin

hyperparse --prepare-models      # first run only: downloads the models and builds the engines (about 12 minutes)
hyperparse --prepare-models --layout-model v4   # optional: the V4 pipeline's layout engine
hyperparse doc.pdf --md doc.md
hyperparse_server --port 8080    # then open http://localhost:8080 (API documentation at /docs)
```

The models are hosted on Hugging Face at
[`logxdx/hyperparse-models`](https://huggingface.co/logxdx/hyperparse-models). hyperparse
downloads only the files listed in the repository's `manifest.json` and checks each one against
its SHA-256 hash.

### CPU build (no GPU)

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
inline styles, math as LaTeX (see Formulas under [Features](#features)), lines and paragraphs,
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

## Usage

### Command line

```sh
hyperparse <in.pdf> [options]
```

| Option | Description |
|---|---|
| `--md FILE` | Write the whole document as Markdown. |
| `--out FILE` | Write one JSON object per page (regions, lines, formulas, tables, reading order). |
| `--ocr auto\|all\|none` | `auto` keeps a usable text layer and runs OCR on the rest (default). `all` runs OCR on every page. `none` uses only the text layer and the layout. |
| `--dpi N` | Render resolution for pages that need OCR (default 150). |
| `--extract LIST` | Save regions as PNG files. See below. |
| `--extract-dir DIR` | Folder for the saved images (default `<name>_images/` next to the Markdown file). |
| `--det-model`, `--rec-model`, `--ocr-model` | OCR model size for detection, recognition, or both: `tiny` (default), `small` or `medium`. |
| `--no-formula` | Skip formula recognition. |
| `--no-tables` | Load no table model (neither LayoutNet nor the table-cell detector) and build tables from text positions. |
| `--table-model auto\|cells\|layoutnet` | Which model gives table structure. `auto` (default) uses the table-cell detector for ruled tables when it is installed and LayoutNet for the rest; `cells` uses the detector for every table; `layoutnet` never uses it. Server: `table_model=` per request, `--table-model` for the default. |
| `--layout-model dfine\|v4` | The layout pipeline: `dfine` (default), D-FINE layout with OrderNet reading order, or `v4`, PP-DocLayoutV4 with its own reading order. See [Layout pipelines](#layout-pipelines). Server: the same flag. |
| `--no-ordernet` | D-FINE pipeline: use XY-cut reading order instead of the OrderNet model. No effect with `v4`. |
| `--no-scripts` | Keep PP-OCRv6's reading of every OCR line instead of re-reading lines in other scripts with Indra OCR (the [script router](#script-router)). Server: the same flag. |
| `--small-text-model M` / `--small-text-pt N` | Pages of small print (most detected lines at most N pt high, 10.5) are detected again and read by the M tier (medium by default; `none` turns it off). olmOCR long_tiny_text 80.3 -> 84.2, multi_column 77.0 -> 78.1 with the small tier; about 85 ms more per small-print page and ~0.75 GB more GPU memory (a smaller recognizer plan, 8 x 2048; `--gpu-memory auto` leaves it out unless 1 GiB stays free beyond the estimate). Server: the same flags. |
| `--gpu-memory auto\|full` | `auto` (default): if the GPU has too little free memory at load, leave out the small-print tier, then the formula model, then the table models. `full` loads everything. |
| `--models DIR` | Use model files from a local folder instead of Hugging Face. |
| `--prepare-models` | Download the models, build the engines and exit. It prepares the models the other options ask for, so run it once more with `--layout-model v4` for the V4 pipeline. |

Run `hyperparse --help` for the full list, including worker counts and model choices.

### Layout pipelines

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

### Table-cell detector

A YOLOv8 table-cell detector (640 x 640, from a phone OCR stack; `table_cells_fp16.onnx` in the
models repo, testing only, no licence granted) reads ruled tables better than LayoutNet. Each Table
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

### Script router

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

### Extracting images and tables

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

### HTTP server and web interface

```sh
hyperparse_server --port 8080
```

| Endpoint | Description |
|---|---|
| `POST /parse` | Parse a PDF and return JSON for all pages, or Markdown with `format=markdown`. |
| `POST /parse/stream` | Parse a PDF and stream each page as a JSON line as soon as it is ready. |
| `GET /models`, `POST /models/config` | Show the loaded models, or switch the OCR model sizes on a running server. |
| `GET /health`, `GET /metrics` | Health checks and Prometheus metrics. |
| `GET /docs` | Full API documentation. |

The PDF can be sent as the raw request body, as a multipart form field named `file`, or as base64
in JSON. Parsing options are query parameters: `ocr`, `dpi`, `formulas`, `tables`, `table_model`,
`order`, `markdown`, `format` and `extract`. The layout pipeline is chosen for the whole server
with `--layout-model`. With `extract`, each page's JSON lists its images with their
PNG data in base64. With `format=markdown`, the images are embedded in the Markdown as data URIs.

Open the server in a browser (`/` or `/ui`) to use the web interface. You can drop in a PDF and
see it next to the parsed result, with both panes scrolling together page by page. The interface
shows the rendered Markdown, the raw Markdown, the JSON and any extracted images, and you can copy
or download each of them. It also lets you switch the OCR model sizes on the running server.

## Performance

All measurements were taken on an RTX 4050 Laptop GPU (6 GB) with TensorRT 11.5, 8 page workers
and the default PP-OCRv6 tiny models, in November 2026, with the default `dfine` layout pipeline.

### Throughput

| Workload | Pages | Pages per second |
|---|---|---|
| Server, 300 one-page documents, 8 requests at a time | 300 | 94 |
| Mixed documents in one PDF (ParseBench-1 sample, born-digital and scanned) | 302 | 95 |
| Mixed documents (`mix100`) | 100 | 34 |
| Scanned pages, all OCR | 98 | 45 |
| arXiv papers, formula-heavy | 100 | 26 |

With all models loaded, hyperparse uses about 2.2 GB of GPU memory at its peak, so it fits on
4 GB cards. On a GPU with less free memory, it leaves out the formula model and then the table
model instead of failing, and reports this (`--gpu-memory full` loads everything regardless).
The server can unload the models after an idle period (`--idle-unload`) and reloads them on the
next request in about 0.6 seconds.

### Cost of image extraction

Image extraction has no measurable effect on throughput. Each figure is the mean of three
alternating runs, with the images written to disk:

| Workload | No extraction | `--extract images,tables` | `--extract all` | Files written with `all` |
|---|---|---|---|---|
| Mixed documents (`mix100`) | 34.1 | 34.0 | 34.0 | 196 (13 MB) |
| Scanned pages | 44.9 | 44.3 | 45.6 | 20 (6 MB) |
| arXiv papers | 26.1 | 25.9 | 25.7 | 355 (6 MB) |
| ParseBench-1 sample | 96.0 | 93.2 | 97.0 | 641 (44 MB) |

The differences are within the normal variation between identical runs (about 3 percent).
Images are cropped while the page is already in memory, and PNG encoding runs on the assembly
threads, so the GPU path does not slow down.

### Improvements over time

| Workload | Before optimization | First pass | Current |
|---|---|---|---|
| Server, 300 one-page documents, 8 requests at a time | 20.0 | 64 | **94** |
| ParseBench-1 sample, one PDF | 44.2 | 64 | **95** |
| Scanned pages | 16.4 | 24 | **45** |
| arXiv papers | 10.3 | 24.5 | **26** |

The first pass:

- Text detection post-processing now uses warp-level atomics, which cut it from 5.7 ms to 0.25 ms
  per page. Detection and recognition overlap across pages.
- The server runs all documents through one long-lived pipeline, so they overlap.
- The formula decoder runs at a fixed batch size of 8, sorts formulas by expected length,
  compacts finished rows, checks for the end of a formula without stalling the GPU, and passes
  only the used part of its key-value cache.
- Text recognition produces raw scores and picks the best character with a fused FP16 kernel.
- The layout model runs with an all-FP16 backbone, which cut it from 12.0 ms to 6.4 ms per page.
- Formulas run on their own thread, pages are assembled on 3 threads, and page work runs on
  high-priority GPU streams. On mixed server loads, the slowest 1 percent of requests went from
  13 to 15 seconds down to 0.5 to 0.7 seconds.

The second pass:

- The tiny OCR models are the default and run in FP16. OCR per scanned page went from about 24 ms
  to about 17 ms, and the OCR models use about 0.8 GB less GPU memory than the small ones.
- The formula decoder passes its cache and scores in FP16 instead of FP32, with identical results.
  arXiv papers went from 24.5 to 26.4 pages per second.
- Page orientation, page rotation and the table model's inputs are now prepared on the GPU. For
  example, the table model's pair features for 1,200 text units went from 134 ms on the CPU to
  0.4 ms on the GPU. The reading-order model runs on its own GPU stream and plans each page once.
  All outputs are unchanged (`tests/step34_bench.cu` times each change).

The GPU is 95 to 100 percent busy during a parse.

### Time per stage

The stages overlap: page workers, the GPU thread and the assembly threads run at the same time.

| Stage | Where it runs | Time |
|---|---|---|
| Text layer and routing | Page workers | 0.5 to 8 ms per page |
| Rendering | Page workers | 14 to 30 ms per page (80 to 90 ms for images around 2,000 pixels wide) |
| Layout (D-FINE) | GPU | about 6.5 ms per page |
| OCR, tiny models | GPU | about 17 ms per scanned page (detection 8.5 ms, recognition 8.8 ms) |
| Formulas | Formula thread | batches of up to 8, across pages |
| Tables (LayoutNet) | Assembly threads | 8 to 24 ms per page with a table |
| Reading order and Markdown (OrderNet) | Assembly threads | 0.9 to 3.2 ms per page |

Loading the models from the engine cache takes 1.0 to 1.1 seconds, plus 0.2 seconds of warm-up. The command line skips the warm-up unless given `--warmup` (the first pages pay it instead, about
0.5 s less per run); the server warms up before it listens unless given `--no-warmup`.

## Accuracy

### Document-parsing benchmarks

These are the five public benchmarks from LlamaIndex's
[OCRia-nano-1 report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf), each scored with
its official scorer on the full set at 250 DPI. hyperparse was run with the small OCR models
(`--ocr-model small`). The other columns are the report's figures for CPU-based parsers on 16
vCPUs. Running LiteParse with OCRia-nano-1 through the same harnesses reproduced the report's
numbers (ParseBench-1 52.7, OmniParseBench 74.8, ParseBench-2 59.3).

| Benchmark | hyperparse | LiteParse + OCRia-nano-1 | Indra 1.1.2 | Marker (fast) | LiteParse (Tesseract) |
|---|---|---|---|---|---|
| [ParseBench-2](https://huggingface.co/datasets/llamaindex/ParseBench-2) (4,317 pages) | **61.8** | 59.2 | 55.1 | 52.5 | 48.7 |
| [OmniParseBench](https://github.com/datalab-to/omni_parse_bench) v1.7 (2,937 pages) | **76.8** | 74.8 | 70.9 | 69.8 | 42.3 |
| [ParseBench-1](https://huggingface.co/datasets/llamaindex/ParseBench) (2,079 documents) | **56.5** | 52.7 | 42.6 | 40.4 | 40.5 |
| [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) (1,403 PDFs) | **65.9** | 60.9 | 60.8 | 60.8 | 45.7 |
| [BHL IMPACT](https://huggingface.co/datasets/finebooks/bhl-impact-gt) character error rate, lower is better (2,165 pages) | 0.050 | **0.048** | 0.062 | 0.067 | 0.275 |

With the default tiny OCR models the scores are slightly lower: OmniParseBench 76.0 and
olmOCR-bench 64.0, both still ahead of the CPU parsers, and a BHL character error rate of 0.056.
See [OCR model tiers](#ocr-model-tiers).

ParseBench and OmniParseBench include running page headers and footers in their reference text,
so for those two benchmarks hyperparse keeps them in the Markdown. olmOCR-bench and BHL leave
them out, as hyperparse does by default.

Breakdown by area:

- ParseBench-2: text 70.7, formatting 81.3, tables 61.0, charts 4.9, layout 82.4, forms 70.4
  (LiteParse with OCRia-nano-1: 68.5, 82.2, 59.5, 3.1, 72.4, 69.8).
- OmniParseBench: text 65.1, tables 73.4, layout 92.1.
- olmOCR-bench: arXiv math 61.9, multi-column 75.9, tables 75.5, headers and footers 94.6, long
  tiny text 81.2, old scans 26.2, old scans with math 17.9.

hyperparse has no chart model, so charts are kept as pictures, and its OCR is weakest on
handwriting and historical print. GPU and cloud parsers built on vision-language models score 79
to 87 on ParseBench-2 (OCRia-1, Reducto, Datalab, Chandra 2), at a much higher cost per page.

Changes that moved these scores, compared with the previous build (ParseBench-2, ParseBench-1,
OmniParseBench and olmOCR-bench were 59.5, 51.9, 70.9 and 60.1):

- Duplicate layout boxes are dropped. A duplicated table box used to write its table twice.
- Scans are turned upright, which raised OmniParseBench's rotated-page score from 61 to 78.5.
- Inline styles raised ParseBench formatting from 75.3 to 81.2 (ParseBench-2) and from 36.6 to 53.5
  (ParseBench-1).
- TeX math read from the PDF's glyphs raised olmOCR-bench arXiv math from 18 to 62.
- Table clean-up and header bands raised ParseBench tables from 57.2 to 60.9 and from 63.2 to 68.9.
- OCR lines are merged only within one layout region, which lowered the BHL error rate from 0.085
  to 0.050 and raised olmOCR-bench from 65.0 to 65.9.
- Pages whose text runs sideways are now parsed upright, which raised OmniParseBench's rotation
  score from 74.8 to 82.2 with the tiny models.

### Component evaluations

"Before" is hyperparse with XY-cut reading order and tables built from text positions
(`--no-ordernet --no-tables`).

**[olmOCR-bench](https://github.com/allenai/olmocr)**, a stratified subset of 140 pages (835
tests), scored with its own scorer:

| Category | Before | hyperparse | | Reference system | Score |
|---|---|---|---|---|---|
| **Overall** | 49.9 | **55.6** | | OXR-1.0 (4B vision-language model, 0.05 pages/s) | 86.1 |
| Order | 43.5 | **55.7** | | Indra OCR 1.1.2 (CPU) | 46.9 |
| Multi-column | 61.3 | **77.3** | | LiteParse + OCRia-nano-1 (CPU) | 49.8 |
| Tables | 53.4 | **72.8** | | | |
| Headers and footers removed | 91.1 | **94.6** | | | |
| Long tiny text | **79.3** | 75.0 | | | |
| Old scans | 25.5 | **30.0** | | | |
| arXiv math, old scans with math | 19.8, 18.9 | 20.7, 18.9 | | | |

**[OmniDocBench](https://github.com/opendatalab/OmniDocBench)**, a subset of 100 pages (45 Chinese,
44 English, 11 mixed or other) and 100 additional table pages (135 tables):

| Metric | Before | hyperparse |
|---|---|---|
| Reading order, Kendall tau over text blocks | 0.876 | **0.943** |
| Page text edit distance (lower is better) | 0.450 | **0.402** |
| Table TEDS and TEDS-structure (135 tables) | 0.480 and 0.592 | **0.658 and 0.764** |
| Text F1 (bag of words, Chinese characters counted as words) | 0.933 | 0.933 |
| Layout recall, precision at IoU 0.5 and class accuracy (D-FINE) | 0.920, 0.947 and 0.966 | unchanged |

**IDL scans**, 751 pages: word F1 of 0.894 against AWS Textract (precision 0.887, recall 0.902).

**Display formulas**, 300 from OmniDocBench, rendered with KaTeX and compared the way olmOCR-bench
does: PP-FormulaNet-S matches 45.0 percent (48.1 percent on English pages, 33.3 percent on Chinese
pages), with a LaTeX edit distance of 0.239.

How the alternatives compared for each stage, on the same pages:

| Stage | Chosen | Alternatives |
|---|---|---|
| Layout (recall, class accuracy) | D-FINE 0.920, 0.966 | Indra 0.561, 0.805; LayoutNet blocks 0.481, 0.762 |
| OCR (IDL word F1, OmniDocBench text F1) | PP-OCRv6 0.899, 0.933 | Indra 0.885, 0.918; OCRia-nano-1 0.879, 0.894 |
| Tables (TEDS) | LayoutNet 0.658 | Text-position grid 0.480; Indra table heads 0.509 |
| Reading order (Kendall tau) | OrderNet 0.943 | XY-cut 0.876 |
| Formulas (render match) | PP-FormulaNet-S 45.0 percent | Indra math models 13.7 to 16.3 percent |

### OCR model tiers

PP-OCRv6 comes in three sizes. hyperparse runs each one as an FP16 TensorRT engine, with text
detection at up to 1,600 pixels. Each row below changes one component and keeps the other at
small. IDL is 751 scanned pages (word F1 measures recognition), and BHL measures the character
error rate on 19th-century scans.

| Configuration | IDL word F1 | BHL error rate | OmniParseBench | olmOCR-bench |
|---|---|---|---|---|
| Detector: tiny, small, medium | 0.889, 0.895, 0.896 | 0.050, 0.048, 0.050 | 76.9, 77.0, 77.0 | 65.8, 65.9, 66.6 |
| Recognizer: tiny, small, medium | 0.859, 0.895, 0.905 | 0.054, 0.048, 0.048 | 75.9, 77.0, n/a | 64.5, 65.9, n/a |
| Both tiny (default) | 0.854 | 0.056 | 75.9 | 64.0 |

| Size | Scanned pages per second | Detector GPU memory | Recognizer GPU memory |
|---|---|---|---|
| Tiny (default) | 45 | 196 MiB | 340 MiB |
| Small | 20 | 312 MiB | 1,042 MiB |
| Medium | 7 | 534 MiB | 1,230 MiB |

Tiny is the default because OCR is the slowest stage on scans, and the tiny recognizer costs about
one point on OmniParseBench. The small recognizer is the better choice when text accuracy matters
most (`--rec-model small`), and the medium models help mainly with difficult print. All three
sizes run in FP16, converted from PaddleOCR's FP32 models with NVIDIA ModelOpt. The FP16 models
score the same as the FP32 ones and run 1.4 to 2 times faster.

## Design

### Pipeline

```
 PDF bytes
    |
    v
 Page workers: separate processes running PDFium                         CPU
   text layer and glyph recovery, then each page is routed: native, partial OCR or full OCR
   only pages that need pixels are rendered, into a shared-memory ring of page slots
    |
    v
 GPU pipeline: TensorRT FP16 engines on CUDA streams                       GPU
   D-FINE layout (two lanes), or PP-DocLayoutV4 layout and reading order (--layout-model v4)
   PP-OCRv6 text detection and recognition
   PP-FormulaNet-S formulas
    |
    v
 Assembly threads: LayoutNet tables, reading order and blocks (OrderNet, or V4's
   order), image crops, Markdown
    |
    v
 Per-page results, delivered as each page finishes
   hyperparse:          JSON lines, Markdown and image files
   hyperparse_server:   JSON, Markdown or a stream of JSON lines over HTTP
```

- **Page workers are processes, not threads.** PDFium is not thread-safe, and separate processes
  also contain crashes. A watchdog stops pages that hang, and a failed page does not stop the rest
  of the document.
- **Documents overlap.** Concurrent server requests share one pipeline. One document can render
  while another runs on the GPU and a third is assembled, and short documents finish ahead of long
  ones. An error affects only its own document.
- **Models load on first use and can unload when idle,** which frees the GPU between bursts of
  work.
- **Model preparation runs in a child process.** It downloads the models, checks their hashes and
  builds the engines, so the main process does not touch CUDA until its page workers have started.

### Technology choices

| Choice | Reason |
|---|---|
| **C++ and CUDA throughout** | No Python on the processing path. Resizing, crop batching and preprocessing run as CUDA kernels, and text recognition replays CUDA graphs. |
| **TensorRT** | The fastest inference on NVIDIA GPUs. Engines are built on your machine for your GPU, from ONNX models on Hugging Face. |
| **Text layer first** | Most born-digital PDFs already contain correct text. Routing each page to native text, partial OCR or full OCR skips OCR wherever it is not needed, which is the largest single speed-up. Routing and glyph recovery are ported from [LiteParse](https://github.com/run-llama/liteparse). |
| **PDFium** ([run-llama's fork](https://github.com/run-llama/pdfium-binaries)) | Reliable rendering and text extraction, including the per-glyph font data that glyph recovery needs. |
| **D-FINE** (from [SoMark OXR-1.0](https://github.com/SoMarkAI)) | An accurate real-time layout detector: about 6.5 ms per page at 960 x 960 pixels with an FP16 backbone. |
| **PP-OCRv6 and PP-FormulaNet-S** ([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)) | Small, fast OCR and formula models that fit next to the layout model in 6 GB. The OCR model size can be chosen for each run. |
| **OrderNet** (from [Indra OCR](https://huggingface.co/datalab-to/indra-ocr)) | A reading-order model with 0.73 million parameters that works on text lines: it predicts their order, block types and which lines belong together. It runs in about 0.4 ms for 256 lines. Compared with XY-cut, it raises olmOCR-bench from 52.3 to 55.6 (order tests from 43.5 to 55.7, multi-column from 60 to 77, tables from 68 to 72.8) and OmniDocBench reading order from 0.87 to 0.94. Its decoding and Markdown are ported from indra_ocr and checked against it (`tests/ordernet_parity_test.cpp`). |
| **LayoutNet** (from [OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)) | A table-structure model with 4.3 million parameters that works on text units and the page image. It runs on pages where the layout model finds a table. Compared with grids built from text positions, it raises OmniDocBench TEDS from 0.480 to 0.643 (135 tables) and olmOCR-bench table tests from 53.4 to 68.0, at about 25 ms per table page. Its features and decoder are ported from LiteParse and checked against it page by page (`tests/tablenet_parity.cpp`). |
| **[Drogon](https://github.com/drogonframework/drogon)** | A fast asynchronous C++ HTTP server. |

The table and reading-order models run in FP16, which matches FP32 on every benchmark (INT8 was
tried and dropped: LayoutNet got slower and lost 1.4 TEDS points; see `tools/quant`). Network
times in TensorRT for one page, including copies to and from the GPU, in ms at 64, 256 and 1,024
lines or text units:

| Model | FP32 | FP16 (used) |
|---|---|---|
| OrderNet | 0.36, 0.50, 3.90 | 0.30, 0.40, 2.40 |
| LayoutNet | 1.27, 1.70, 9.50 | 0.81, 1.18, 6.56 |

## Repository layout

```
src/          the engine: page pipeline, models, text layer, tables, image extraction, model store;
              hyperparse_cpu.cpp is the CPU build's command-line tool
src/core/     building blocks: TensorRT wrapper, OCR kernels and recognition, reading order,
              PDF text layer, Markdown export
server/       hyperparse_server: HTTP routes, job queue, metrics, API documentation, web interface
tools/        build and evaluation scripts
tests/        engine and HTTP end-to-end tests, benchmarks
trt-env/      optional pip-based TensorRT for building
```

## Acknowledgements and licenses

hyperparse builds on [LiteParse](https://github.com/run-llama/liteparse), SoMark OXR, PaddleOCR,
Indra OCR, OCRia-nano-1, PDFium and Drogon. Code under other licenses keeps its license (see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), and each model keeps its own license, listed
with it on Hugging Face. The LayoutNet model (`tablenet.onnx`) is OCRia-nano-1's, mirrored
unmodified with its license.
