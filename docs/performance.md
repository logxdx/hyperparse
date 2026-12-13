# Performance

All measurements were taken on an RTX 4050 Laptop GPU (6 GB) with TensorRT 11.5, 8 page workers
and the default PP-OCRv6 tiny models, in November 2026, with the default `dfine` layout pipeline.
They predate LayoutNet v1.5 (the default since December 2026), which makes born-digital pages
about 7% slower and adds about 675 MiB to the peak GPU memory.

## Throughput

| Workload | Pages | Pages per second |
|---|---|---|
| Server, 300 one-page documents, 8 requests at a time | 300 | 94 |
| Mixed documents in one PDF (ParseBench-1 sample, born-digital and scanned) | 302 | 95 |
| Mixed documents (`mix100`) | 100 | 34 |
| Scanned pages, all OCR | 98 | 45 |
| arXiv papers, formula-heavy | 100 | 26 |

With all models loaded, hyperparse used about 2.2 GB of GPU memory at its peak with LayoutNet
v1.0.1, and about 2.9 GB with v1.5, so it fits on 4 GB cards. On a GPU with less free memory, it leaves out the formula model and then the table
model instead of failing, and reports this (`--gpu-memory full` loads everything regardless).
The server can unload the models after an idle period (`--idle-unload`) and reloads them on the
next request in about 0.6 seconds.

## Cost of image extraction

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

## Improvements over time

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

## Time per stage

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
