"""Spatial reading order and column structure from boxes alone.

Text lines are placed on the page by their boxes; tables, pictures, display formulas and chemical
structures are single opaque boxes (the text lines inside them belong to them). Page headers and
footers are read first and last. The body is cut recursively:

  1. a gutter (an empty vertical strip as tall as the area) splits the area into columns, read left
     to right; two neighbouring sides that pair up row by row, one of them narrow (a form, a contents
     or index column with its page numbers), stay together and are read row by row;
  2. otherwise the area's rows are grouped into bands, top to bottom: consecutive rows that share a
     gutter (a run of columns) or that have none (full-width text, a title, a figure across the
     columns); each band is cut again;
     a pull quote or framed box across the gutter of a run of columns, with column text beside it on
     both sides, is lifted out (read after the columns) so the columns run through;
  3. a single band without a gutter is read row by row.

layout(page) returns the units, the cut tree and the reading order; columns(tree) the column count.
Page dicts are hyperparse --out JSON objects (w, h, lines[{bbox,text}], layout[{bbox,role}])."""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

OPAQUE = {"table", "picture", "formula", "chemical_structure", "chart", "seal"}
HEAD, FOOT = {"page_header"}, {"page_footer"}

# tuned on the OmniDocBench tune half (see the module's eval script); all in median line heights
GUTTER = 0.6       # narrowest gutter between columns
NARROW = 8.0       # a column narrower than this, paired row by row with its neighbour, is a table column
PAIRED = 0.6       # share of rows paired across a gutter that makes the two sides one table
SHRINK = 0.25      # boxes count this far inside their edges when looking for gaps (at most 15% of their size)


@dataclass
class Unit:
    box: tuple  # x0, y0, x1, y1
    kind: str   # line | head | foot | <opaque role>
    idx: int    # line index (kind line/head/foot) or layout index (opaque)
    lines: list = field(default_factory=list)  # line indices an opaque box holds


@dataclass
class Node:
    kind: str  # x (columns), y (bands), leaf
    units: list
    kids: list = field(default_factory=list)
    why: str = ""


def _centre_in(b, r, pad=0.0):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return r[0] - pad <= cx <= r[2] + pad and r[1] - pad <= cy <= r[3] + pad


def units_of(page):
    lines = [l for l in page["lines"] if l.get("text", "").strip()]
    keep = [i for i, l in enumerate(page["lines"]) if l.get("text", "").strip()]
    lay = page.get("layout", [])
    out, taken = [], set()
    for k, r in enumerate(lay):
        if r["role"] in OPAQUE:
            u = Unit(tuple(r["bbox"]), r["role"], k)
            for i in keep:
                if i not in taken and _centre_in(page["lines"][i]["bbox"], r["bbox"]):
                    u.lines.append(i)
                    taken.add(i)
            out.append(u)
    for i in keep:
        if i in taken:
            continue
        b = tuple(page["lines"][i]["bbox"])
        kind = "line"
        for r in lay:
            if r["role"] in HEAD | FOOT and _centre_in(b, r["bbox"]):
                kind = "head" if r["role"] in HEAD else "foot"
                break
        out.append(Unit(b, kind, i))
    del lines
    return out


def _gaps(iv, min_gap):
    """Gaps (a, b) between the union of intervals iv, at least min_gap wide."""
    iv = sorted(iv)
    out, end = [], None
    for a, b in iv:
        if end is not None and a - end >= min_gap:
            out.append((end, a))
        end = b if end is None else max(end, b)
    return out


class Cutter:
    def __init__(self, hm):
        self.hm = hm

    def span(self, u, axis):
        """A box's extent on one axis, a little inside its edges: layout boxes and OCR lines overlap their
        neighbours by a few pixels, which must not hide a gap."""
        a, b = (u.box[0], u.box[2]) if axis == 0 else (u.box[1], u.box[3])
        s = min(SHRINK * self.hm, 0.15 * (b - a))
        return a + s, b - s

    def x_gutters(self, us):
        return _gaps([self.span(u, 0) for u in us], GUTTER * self.hm)

    def y_gaps(self, us):
        return _gaps([self.span(u, 1) for u in us], 0.0)

    def split_x(self, us, gutters):
        cuts = [(a + b) / 2 for a, b in gutters]
        cols = [[] for _ in range(len(cuts) + 1)]
        for u in us:
            c = sum((u.box[0] + u.box[2]) / 2 > x for x in cuts)
            cols[c].append(u)
        return [c for c in cols if c]

    def table_pair(self, a, b):
        """Two neighbouring sides that pair up row by row, one of them narrow: cells of one table or form row
        (an entry and its page number), not two columns."""
        hm = self.hm
        if min(len(a), len(b)) < 2 or any(u.kind != "line" for u in a + b):
            return False  # a lone box, a picture beside its caption: not table cells
        wa = max(u.box[2] for u in a) - min(u.box[0] for u in a)
        wb = max(u.box[2] for u in b) - min(u.box[0] for u in b)
        if min(wa, wb) >= NARROW * hm:
            return False
        small, big = (a, b) if len(a) <= len(b) else (b, a)
        cy = [(u.box[1] + u.box[3]) / 2 for u in big]
        paired = sum(any(abs((u.box[1] + u.box[3]) / 2 - y) < 0.4 * hm for y in cy) for u in small)
        return paired >= PAIRED * len(small)

    def columns_of(self, us, gutters):
        """The sides between gutters, with table-like neighbours joined back together."""
        cols = self.split_x(us, gutters)
        i = 0
        while i + 1 < len(cols):
            if self.table_pair(cols[i], cols[i + 1]):
                cols[i:i + 2] = [cols[i] + cols[i + 1]]
            else:
                i += 1
        return cols

    def lift_insets(self, bands):
        """A pull quote or framed box set across the gutter of a run of columns, with column text beside it on
        both sides: the bands above and below share that gutter, so they are one run of columns; the boxes
        across the gutter are lifted out and read after the columns. Returns [(band, lifted boxes)]."""
        out = [[list(b), []] for b in bands]
        i = 1
        while i + 1 < len(out):
            (a, la), (s, ls), (b, lb) = out[i - 1], out[i], out[i + 1]
            ga, gb = self.x_gutters(a), self.x_gutters(b)
            shared = [g for g in ga if any(_meet(g, h) for h in gb)]
            done = False
            for g in shared:
                lo, hi = g
                cross = [u for u in s if self.span(u, 0)[0] < lo and self.span(u, 0)[1] > hi]
                rest = [u for u in s if u not in cross]
                left = [u for u in rest if self.span(u, 0)[1] <= lo]
                right = [u for u in rest if self.span(u, 0)[0] >= hi]
                if not cross or len(cross) > 6 or not left or not right or len(left) + len(right) != len(rest):
                    continue
                if not any(_meet(g, h) for h in self.x_gutters(a + rest + b)):
                    continue
                out[i - 1:i + 2] = [[a + rest + b, la + cross + ls + lb]]
                done = True
                break
            if not done:
                i += 1
        return [(b, l) for b, l in out]

    def lone_box(self, us, cols):
        """A side holding one small box (a title off to one side, an icon) is not a column: when the area has
        more than one row, every side needs two boxes, or one at least half the area's height (a picture
        beside the text)."""
        if not self.y_gaps(us):
            return False
        top, bot = min(u.box[1] for u in us), max(u.box[3] for u in us)
        return any(len(c) == 1 and c[0].box[3] - c[0].box[1] < 0.5 * (bot - top) for c in cols)

    def cut(self, us, depth=0):
        if len(us) <= 1 or depth > 60:
            return Node("leaf", us)
        g = self.x_gutters(us)
        if g:
            cols = self.columns_of(us, g)
            if len(cols) > 1 and not self.lone_box(us, cols):
                return Node("x", us, [self.cut(c, depth + 1) for c in cols], "gutter")
        # bands: consecutive rows that share a gutter (a run of columns) or that have none (full-width text)
        yg = self.y_gaps(us)
        if not yg:
            return Node("leaf", us)
        bands = self.bands(self._split_y(us, yg))
        if len(bands) > 1:
            kids = []
            for b, lifted in self.lift_insets(bands):
                kids.append(self.cut(b, depth + 1))
                if lifted:
                    kids.append(self.cut(lifted, depth + 1))
            return Node("y", us, kids, "bands")
        return Node("y", us, [Node("leaf", r) for r in self._split_y(us, yg)], "rows")

    def bands(self, rows):
        """Group rows top to bottom. A row joins the band above when their gutters agree: every gutter of the
        band survives with the row added, and a gutter of the row (if it has any) lines up with one of them (so full-width
        text stays with full-width text, a run of columns with its own columns). Two boxes side by side in x but
        on different rows do not make a gutter band of their own. A one-box row between a full-width band and a
        column band goes to the column band when it fits beside a gutter there."""
        meet = lambda g, gs: any(min(g[1], h[1]) > max(g[0], h[0]) for h in gs)
        out = []
        for r in rows:
            if out:
                b = out[-1]
                gb, gr, gbr = self.x_gutters(b), self.x_gutters(r), self.x_gutters(b + r)
                agree = all(meet(g, gbr) for g in gb) and (not gr or any(meet(g, gbr) for g in gr))
                if agree and not (not gb and not gr and gbr):
                    b.extend(r)
                    continue
            out.append(list(r))
        # one-box bands are usually the first or last line of a column whose neighbour starts lower
        merged = []
        for i, b in enumerate(out):
            nxt = out[i + 1] if i + 1 < len(out) else None
            if len(b) == 1 and nxt is not None and len(nxt) > 2 and self.x_gutters(nxt) and self.x_gutters(nxt + b):
                nxt[:0] = b
                continue
            if len(b) == 1 and merged and len(merged[-1]) > 2 and self.x_gutters(merged[-1]) and self.x_gutters(merged[-1] + b):
                merged[-1].extend(b)
                continue
            merged.append(b)
        return merged

    def _split_y(self, us, yg):
        cuts = [(a + b) / 2 for a, b in yg]
        bands = [[] for _ in range(len(cuts) + 1)]
        for u in us:
            bands[sum((u.box[1] + u.box[3]) / 2 > y for y in cuts)].append(u)
        return [b for b in bands if b]


def reading_rows(units):
    """Boxes that overlap vertically (by half the shorter one) form a row, read left to right; rows top to bottom."""
    rows = []
    for u in sorted(units, key=lambda u: (u.box[1] + u.box[3]) / 2):
        if rows:
            r = rows[-1]
            y0, y1 = min(v.box[1] for v in r), max(v.box[3] for v in r)
            if min(y1, u.box[3]) - max(y0, u.box[1]) >= 0.5 * min(y1 - y0, u.box[3] - u.box[1]):
                r.append(u)
                continue
        rows.append([u])
    return [u for r in rows for u in sorted(r, key=lambda u: u.box[0])]


def _meet(g, h):
    return min(g[1], h[1]) > max(g[0], h[0])


def flatten(node):
    if node.kind == "leaf":
        return reading_rows(node.units)
    return [u for k in node.kids for u in flatten(k)]


def layout(page):
    us = units_of(page)
    hs = [u.box[3] - u.box[1] for u in us if u.kind == "line"]
    hm = statistics.median(hs) if hs else 12.0
    body = [u for u in us if u.kind not in ("head", "foot")]
    tree = Cutter(hm).cut(body)
    order = (reading_rows([u for u in us if u.kind == "head"]) + flatten(tree) +
             reading_rows([u for u in us if u.kind == "foot"]))
    return us, tree, order, hm


def _text_lines(units):
    return [u for u in units if u.kind == "line"]


def columns(tree, hm, page_w):
    """Column structure: (most text columns side by side, the boxes outside every column set)."""
    best = 1
    in_cols = set()

    def walk(n):
        nonlocal best
        if n.kind == "x":
            textcols = [k for k in n.kids if len(_text_lines(k.units)) >= 3]
            if len(textcols) >= 2:
                best = max(best, len(textcols))
                for k in n.kids:
                    in_cols.update(id(u) for u in k.units)
        for k in n.kids:
            walk(k)

    walk(tree)
    outside = [u for u in tree.units if id(u) not in in_cols]
    return best, outside


def label(tree, hm, page_w):
    """single_column / double_column / three_column / 1andmore_column (OmniDocBench's page layout tags)."""
    n, outside = columns(tree, hm, page_w)
    if n <= 1:
        return "single_column"
    body = _text_lines(tree.units)
    width = (max(u.box[2] for u in body) - min(u.box[0] for u in body)) if body else page_w
    full = [u for u in outside if u.box[2] - u.box[0] >= 0.6 * width]
    # a full-width part next to the columns: two or more full-width text lines, or a full-width figure / table
    if sum(u.kind == "line" for u in full) >= 2 or any(u.kind != "line" for u in full):
        return "1andmore_column"
    return {2: "double_column", 3: "three_column"}.get(n, "three_column")
