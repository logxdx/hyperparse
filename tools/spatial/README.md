# Spatial reading order (prototype)

Reading order and column structure from boxes alone, no model: text line boxes are placed on the page,
tables / pictures / display formulas are single opaque boxes, and the body is cut at gutters (empty vertical
strips) and grouped into bands of rows that share a gutter. Rules and their reasons are in `spatial.py`.

```
python3 viz.py page.json page.png out.png     # page.json: one object of `hyperparse --out`
```

`viz.py` colours each box by the column it was placed in, draws the gutters and numbers the reading order.

## Results (2026-12-15, hp main 564e6e0 line and layout boxes)

OmniDocBench, held-out half (825 pages; rules were chosen on the other half), against OrderNet's line order on
the same lines. Block order: GT blocks in the right order; line flow: share of consecutive lines that never
jump back to an earlier GT block.

| source | pages | block OrderNet | block spatial | flow OrderNet | flow spatial |
|---|---|---|---|---|---|
| all | 825 | 0.968 | 0.973 | 0.973 | 0.981 |
| newspaper | 80 | 0.914 | 0.946 | 0.954 | 0.988 |
| academic_literature | 101 | 0.976 | 0.977 | 0.979 | 0.987 |
| book | 138 | 0.972 | 0.987 | 0.977 | 0.982 |
| PPT2PDF | 118 | 0.981 | 0.986 | 0.983 | 0.990 |
| exam_paper | 101 | 0.978 | 0.974 | 0.974 | 0.978 |
| colorful_textbook | 88 | 0.975 | 0.970 | 0.961 | 0.976 |
| magazine | 77 | 0.954 | 0.951 | 0.978 | 0.973 |
| research_report | 64 | 0.979 | 0.978 | 0.969 | 0.978 |
| note | 56 | 0.984 | 0.986 | 0.979 | 0.985 |
| three_column pages | 28 | 0.932 | 0.980 | 0.969 | 0.994 |

Column label vs the page's OmniDocBench layout tag (held-out half): single 0.95, double 0.91, three 0.96,
mixed (full-width part + columns) 0.53; single vs multi-column 0.939.

olmOCR-bench multi_column (231 born-digital pages, text layer), both orders written by one plain renderer,
official scorer: OrderNet 89.1, spatial 88.8 (order tests 79.9 vs 79.4). hp's own Markdown scores 78.1 there.

Weak spots: magazines (sidebars and insets read before / after the main text by convention), vertical CJK
(historical documents: no right-to-left vertical columns), mixed-layout labels.
