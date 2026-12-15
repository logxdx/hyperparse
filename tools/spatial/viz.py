"""Draw spatial.py's result on a page image: every box coloured by the column it was placed in (grey: full-width
text, outlined dark: tables / pictures / formulas, blue dashed: header / footer), the gutters it cut at, and the
reading order as a numbered path.

usage: viz.py page.json page.png out.png [label]   (page.json: one hyperparse --out object)"""
import json
import sys

from PIL import Image, ImageDraw, ImageFont

import spatial

COLS = [(230, 25, 75), (60, 140, 60), (0, 110, 220), (245, 130, 48), (145, 30, 180), (0, 150, 150), (200, 160, 0),
        (128, 0, 0), (0, 0, 128), (170, 110, 40)]


def draw(page, img, title=""):
    us, tree, order, hm = spatial.layout(page)
    sx, sy = img.width / page["w"], img.height / page["h"]
    S = lambda b: (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)
    img = img.convert("RGB")
    dr = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(12, int(img.height / 110)))
    except OSError:
        font = ImageFont.load_default()
    col = {}
    n_col = [0]

    def walk(node, c):
        if node.kind == "x":
            xs = [min(u.box[0] for u in k.units) for k in node.kids]
            y0, y1 = min(u.box[1] for u in node.units), max(u.box[3] for u in node.units)
            for k_prev, k in zip(node.kids, node.kids[1:]):  # the gutter
                gx = (max(u.box[2] for u in k_prev.units) + min(u.box[0] for u in k.units)) / 2
                dr.line((gx * sx, y0 * sy, gx * sx, y1 * sy), fill=(0, 0, 0, 160), width=3)
            del xs
            for k in node.kids:
                n_col[0] += 1
                walk(k, n_col[0])
        else:
            for k in node.kids:
                walk(k, c)
            if node.kind == "leaf":
                for u in node.units:
                    col[id(u)] = c

    walk(tree, 0)
    for u in us:
        b = S(u.box)
        if u.kind in ("head", "foot"):
            dr.rectangle(b, outline=(30, 90, 200, 255), width=2)
        elif u.kind != "line":
            dr.rectangle(b, outline=(40, 40, 40, 255), fill=(40, 40, 40, 30), width=4)
        else:
            c = col.get(id(u), 0)
            rgb = (120, 120, 120) if c == 0 else COLS[(c - 1) % len(COLS)]
            dr.rectangle(b, outline=rgb + (255,), fill=rgb + (55,), width=2)
    pts = [((S(u.box)[0] + S(u.box)[2]) / 2, (S(u.box)[1] + S(u.box)[3]) / 2) for u in order]
    if len(pts) > 1:
        dr.line(pts, fill=(0, 0, 0, 110), width=2)
    for i, (x, y) in enumerate(pts):
        dr.text((x, y), str(i + 1), fill=(0, 0, 0, 255), font=font, anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255))
    n, _ = spatial.columns(tree, hm, page["w"])
    head = f"{title}  predicted: {spatial.label(tree, hm, page['w'])} ({n} col)"
    dr.rectangle((0, 0, img.width, font.size * 2), fill=(255, 255, 255, 230))
    dr.text((8, font.size // 2), head, fill=(0, 0, 0), font=font)
    return img


if __name__ == "__main__":
    page = json.load(open(sys.argv[1]))
    draw(page, Image.open(sys.argv[2]), sys.argv[4] if len(sys.argv) > 4 else "").save(sys.argv[3])
