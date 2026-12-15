# hyperparse

A fast PDF parser for one consumer NVIDIA GPU: layout, text, tables and LaTeX formulas out as
Markdown and JSON, at 26 to 95 pages per second on a 6 GB laptop GPU.

![A section of an arXiv paper next to hyperparse's Markdown for it, rendered](docs/assets/hero.png)

## Features

- **Fast on small GPUs**: C++ and CUDA throughout, every model a TensorRT engine built for your
  GPU, no Python on the processing path. Peaks under 3 GB of GPU memory.
- **Text layer first**: keeps the PDF's own text where it is usable and runs OCR only on the pages
  or regions that need it. Sideways and upside-down scans are turned upright.
- **Layout, reading order and tables**: D-FINE layout (12 region types), OrderNet reading order
  with headings, paragraphs and lists, and LayoutNet tables as HTML. Or PP-DocLayoutV4 with 25
  region types and its own reading order (`--layout-model v4`).
- **Math as LaTeX**: display formulas through PP-FormulaNet, inline math read straight from the
  PDF's glyphs (pdfLaTeX, XeLaTeX, LuaLaTeX, Typst, Word).
- **Multilingual OCR**: PP-OCRv6, with Indra OCR's recognizers for Cyrillic, Greek, Arabic,
  Hebrew, Indic, Thai, Hangul and other scripts.
- **CLI, HTTP server and web interface**: Markdown and JSON per page or per document, streaming
  results, and pictures, tables and formulas saved as PNG.

## Quick start

Needs Linux, an NVIDIA GPU from Turing on, CUDA 13 and TensorRT 11 ([BUILDING.md](BUILDING.md)).

```sh
uv sync --project trt-env        # TensorRT 11.5 libraries (or use a system install)
cmake -S . -B build -G Ninja     # downloads PDFium, Drogon and headers into build/_deps
ninja -C build
cmake --install build            # installs to dist/, links the binaries into ~/.local/bin

hyperparse --prepare-models      # first run only: fetch the models, build the engines (~12 min)
hyperparse doc.pdf               # Markdown to the terminal; --md doc.md for a file, --json - for JSON
hyperparse_server --port 8080    # web interface at http://localhost:8080, API docs at /docs
```

Models come from [`logxdx/hyperparse-models`](https://huggingface.co/logxdx/hyperparse-models),
checked against the SHA-256 hashes in its manifest. No GPU? `cmake -DHP_CPU_ONLY=ON` builds
`hyperparse_cpu`, which turns born-digital PDFs into Markdown at about 4 ms per page
([CPU build](docs/usage.md#cpu-build)).

## Benchmarks

Full sets, official scorers, hyperparse with `--ocr-model small`. The other columns are the
CPU parsers from LlamaIndex's
[OCRia-nano-1 report](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf).

| Benchmark | hyperparse | LiteParse + OCRia-nano-1 | Indra 1.1.2 | Marker (fast) |
|---|---|---|---|---|
| ParseBench-2 | **61.8** | 59.2 | 55.1 | 52.5 |
| OmniParseBench | **76.8** | 74.8 | 70.9 | 69.8 |
| ParseBench-1 | **56.5** | 52.7 | 42.6 | 40.4 |
| olmOCR-bench | **65.9** | 60.9 | 60.8 | 60.8 |

| Workload, RTX 4050 Laptop (6 GB) | Pages per second |
|---|---|
| Server, 300 one-page documents | 94 |
| Scanned pages, all OCR | 45 |
| arXiv papers, formula-heavy | 26 |

LayoutNet v1.5, the default table model since these runs, adds about a point on ParseBench-2 and
OmniDocBench and costs about 7% on born-digital pages. [Accuracy](docs/accuracy.md) and
[Performance](docs/performance.md) have the details.

## Documentation

- [Usage](docs/usage.md): every option, the two layout pipelines, the script router, image
  extraction, the HTTP server and the CPU build
- [Accuracy](docs/accuracy.md): benchmarks, component evaluations and OCR model tiers
- [Performance](docs/performance.md): throughput, time per stage and what made it fast
- [Design](docs/design.md): full feature list, pipeline, technology choices and repository layout
- [Building](BUILDING.md): TensorRT options and path settings

## Acknowledgements

Built on [LiteParse](https://github.com/run-llama/liteparse), SoMark OXR, PaddleOCR, Indra OCR,
OCRia-nano-1, PDFium and Drogon ([third-party notices](THIRD_PARTY_NOTICES.md)).
