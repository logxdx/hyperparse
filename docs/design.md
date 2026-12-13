# Design

- [Features](#features)
- [Pipeline](#pipeline)
- [Technology choices](#technology-choices)
- [Repository layout](#repository-layout)

## Features

| Area | What it does |
|---|---|
| Layout | Two pipelines (see [Layout pipelines](usage.md#layout-pipelines)). D-FINE, the default, finds 12 region types: text, title, table, picture, formula, caption, code, stamp, chemical structure, footnote, page header and page footer. PP-DocLayoutV4 finds 25, adding document titles, abstracts, asides, references, tables of contents, charts, inline formulas, seals and header and footer logos. |
| Text | Keeps the PDF's text layer where it is usable and runs OCR elsewhere, per page or per region. Scans that are sideways or upside down are turned upright first, and so are pages whose text runs sideways, such as a landscape table on a portrait page. |
| OCR models | PP-OCRv6 in three sizes (tiny, small, medium), chosen separately for text detection and recognition. Tiny is the default. OCRia-nano-1's Latin recognizer is an opt-in alternative (`--rec-model nano`). |
| Scripts | Lines in scripts PP-OCRv6 does not read (Cyrillic, Greek, Arabic, Hebrew, Indic scripts, Thai, Lao, Khmer, Hangul, Armenian, Georgian, Ethiopic, ...) are read again by Indra OCR's recognizers (see [Script router](usage.md#script-router)). |
| Reading order | D-FINE pipeline: OrderNet orders the lines on each page and groups them into paragraphs, headings and lists, with XY-cut as a fallback. V4 pipeline: the layout model's own reading-order heads order the regions. |
| Tables | LayoutNet v1.5 recovers rows, columns, spanning cells and header rows, written as HTML inside the Markdown and cleaned up the way LiteParse does. Ruled tables take their structure from a table-cell detector instead (see [Table-cell detector](usage.md#table-cell-detector)). Without LayoutNet, tables are built from the text positions. |
| Formulas | Display formulas become LaTeX. Inline math is read from the PDF's glyphs as LaTeX, no model needed: PDFs made with pdfLaTeX (Computer Modern, Latin Modern, tx/px, AMS, Euler, mathptmx, mathpazo fonts), XeLaTeX and LuaLaTeX (unicode-math), Typst and Word (OpenType math fonts such as Cambria Math). |
| Styles | Bold, italic, code, strikethrough, underline, superscripts and subscripts from the text layer are kept as Markdown. |
| Images | Pictures, charts, chemical structures, stamps, tables and formulas can be saved as PNG files and linked from the Markdown. See [Extracting images and tables](usage.md#extracting-images-and-tables). |
| Output | Markdown for each page and for the whole document, and JSON with every region, line and table. |
| Interfaces | A command-line tool, an HTTP server with a job queue and streaming results, and a web interface. |

## Pipeline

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

## Technology choices

| Choice | Reason |
|---|---|
| **C++ and CUDA throughout** | No Python on the processing path. Resizing, crop batching and preprocessing run as CUDA kernels, and text recognition replays CUDA graphs. |
| **TensorRT** | The fastest inference on NVIDIA GPUs. Engines are built on your machine for your GPU, from ONNX models on Hugging Face. |
| **Text layer first** | Most born-digital PDFs already contain correct text. Routing each page to native text, partial OCR or full OCR skips OCR wherever it is not needed, which is the largest single speed-up. Routing and glyph recovery are ported from [LiteParse](https://github.com/run-llama/liteparse). |
| **PDFium** ([run-llama's fork](https://github.com/run-llama/pdfium-binaries)) | Reliable rendering and text extraction, including the per-glyph font data that glyph recovery needs. |
| **D-FINE** (from [SoMark OXR-1.0](https://github.com/SoMarkAI)) | An accurate real-time layout detector: about 6.5 ms per page at 960 x 960 pixels with an FP16 backbone. |
| **PP-OCRv6 and PP-FormulaNet-S** ([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)) | Small, fast OCR and formula models that fit next to the layout model in 6 GB. The OCR model size can be chosen for each run. |
| **OrderNet** (from [Indra OCR](https://huggingface.co/datalab-to/indra-ocr)) | A reading-order model with 0.73 million parameters that works on text lines: it predicts their order, block types and which lines belong together. It runs in about 0.4 ms for 256 lines. Compared with XY-cut, it raises olmOCR-bench from 52.3 to 55.6 (order tests from 43.5 to 55.7, multi-column from 60 to 77, tables from 68 to 72.8) and OmniDocBench reading order from 0.87 to 0.94. Its decoding and Markdown are ported from indra_ocr and checked against it (`tests/ordernet_parity_test.cpp`). |
| **LayoutNet** (from [OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)) | A table-structure model with 4.3 million parameters that works on text units and the page image. It runs on pages where the layout model finds a table. Compared with grids built from text positions, it raises OmniDocBench TEDS from 0.480 to 0.643 (135 tables) and olmOCR-bench table tests from 53.4 to 68.0, at about 25 ms per table page. Its features and decoder are ported from LiteParse and checked against it page by page (`tests/tablenet_parity.cpp`). Version 1.5 (the default since December 2026, `tablenet15_fp16.onnx`) reads the page image on a 768-pixel canvas instead of 1,024 and scores higher on tables (see [Accuracy](accuracy.md)). |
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
