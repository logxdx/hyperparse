# Accuracy

## Document-parsing benchmarks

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

These full-set figures predate LayoutNet v1.5, the default table model since December 2026. On
the core subsets with the default settings, v1.5 moved ParseBench-2 from 63.3 to 64.3 (tables
69.0 to 72.9), OmniDocBench from 72.9 to 74.0 (table TEDS 65.0 to 67.7), OmniParseBench from
70.8 to 73.0 and olmOCR-bench (140 pages) from 66.8 to 66.7.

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

## Component evaluations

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

## OCR model tiers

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
