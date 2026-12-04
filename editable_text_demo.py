#!/usr/bin/env python3
"""
editable_text_demo.py - proof of concept: turn chosen text layers into REAL editable HTML text.

    python editable_text_demo.py LAYER_DIR OUT_DIR

LAYER_DIR is one poster folder made by batch_html.py (has manifest.json + elements/).
The text strings are supplied by hand in TEXT below (no OCR installed); a real pipeline would get them
from an OCR step. For each text line this script
  1. removes the old text pixels from the layers underneath (background holes are filled with the
     background colour; light text inside the blue highlight boxes is repainted box-blue),
  2. drops the text layers it replaces,
  3. writes OUT_DIR/index.html where the text is a contenteditable <div> over the cleaned layers.
Click any text in the page and type. Fonts auto-fit to the original line width on load.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# text, x, y, w, h (original line box), colour, weight, replace-layer-ids (text fragments to drop)
# kind: "flat" = on the grey background, "box:<layer id>" = white text inside a blue box layer
TEXT = [
    dict(text="Budgeting", box=2, band=0, x=608, w=266, colour="#FFFFFF", weight=800),
    dict(text="serves", box=2, band=1, x=608, w=163, colour="#FFFFFF", weight=800),
    dict(text="as your", flat=(790, 468, 144, 35), colour="#030303", weight=300, drop=[72]),
    dict(text="guiding compass", flat=(608, 511, 336, 46), colour="#010101", weight=300, drop=[84]),
    dict(text="on the path to", flat=(608, 564, 276, 44), colour="#020202", weight=300, drop=[99]),
    dict(text="Financial Goals.", box=5, band="all", colour="#FFFFFF", weight=800),
    dict(text="Mutual Fund investments are subject to market risks, read all scheme related documents carefully.",
         flat=(17, 1055, 1046, 22), colour="#252A30", weight=500, footer=True),
]


def light_bands(layer):
    """bounding boxes (x,y,w,h in layer coords) of row-bands of white text pixels inside a box layer.
    Edge rows/cols are ignored (they pick up the grey page showing past the box edge)."""
    a = layer[..., 3] > 200
    light = a & (layer[..., :3].min(-1) > 225)
    light[:4] = light[-4:] = False
    light[:, :4] = light[:, -4:] = False
    rows = np.where(light.sum(1) >= 6)[0]
    bands, start = [], None
    for r in rows:
        if start is None:
            start = prev = r
        elif r - prev > 2:
            bands.append((start, prev)); start = r
        prev = r
    if start is not None:
        bands.append((start, prev))
    out = []
    for y0, y1 in bands:
        if y1 - y0 < 10:       # slivers (edge noise), not text
            continue
        cols = np.where(light[y0:y1 + 1].sum(0) >= 8)[0]
        out.append((int(cols.min()), int(y0), int(cols.max() - cols.min() + 1), int(y1 - y0 + 1)))
    return out, light


def line_boxes(layer_dir, mf):
    """x/y/w/h of each TEXT line (original poster coordinates), in TEXT order."""
    layer_dir = Path(layer_dir)
    by_id = {e["id"]: e for e in mf["elements"]}
    cache, items = {}, []
    for t in TEXT:
        if "box" in t:
            e = by_id[t["box"]]
            if t["box"] not in cache:
                cache[t["box"]] = light_bands(np.array(Image.open(layer_dir / e["file"]).convert("RGBA")))[0]
            bands = cache[t["box"]]
            if t["band"] == "all":
                y0 = min(b[1] for b in bands); y1 = max(b[1] + b[3] for b in bands)
                x0 = min(b[0] for b in bands); x1 = max(b[0] + b[2] for b in bands)
                bx, by, bw, bh = x0, y0, x1 - x0, y1 - y0
            else:
                bx, by, bw, bh = bands[t["band"]]
            items.append({**dict(x=e["bbox"][0] + bx, w=bw, y=e["bbox"][1] + by, h=bh), **t})
        else:
            x, y, w, h = t["flat"]
            items.append({**dict(x=x, y=y, w=w, h=h), **{k: v for k, v in t.items() if k != "flat"}})
    return items


def main(layer_dir, out_dir):
    layer_dir, out_dir = Path(layer_dir), Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(layer_dir, out_dir)
    mf = json.loads((out_dir / "manifest.json").read_text())
    by_id = {e["id"]: e for e in mf["elements"]}
    drop = set()

    # footer: every text fragment on the bottom strip is replaced by one editable line
    footer_ids = [e["id"] for e in mf["elements"] if e["kind"] == "text" and e["bbox"][1] >= 1050]
    drop.update(footer_ids)

    # collect line boxes for box-text, and clean the box layers
    items = []
    box_cache = {}
    for t in TEXT:
        if "box" in t:
            e = by_id[t["box"]]
            if t["box"] not in box_cache:
                lay = np.array(Image.open(out_dir / e["file"]).convert("RGBA"))
                bands, light = light_bands(lay)
                box_cache[t["box"]] = (lay, bands, light)
            lay, bands, light = box_cache[t["box"]]
            if t["band"] == "all":      # single-line box: union of every band
                y0 = min(b[1] for b in bands); y1 = max(b[1] + b[3] for b in bands)
                x0 = min(b[0] for b in bands); x1 = max(b[0] + b[2] for b in bands)
                bx, by, bw, bh = x0, y0, x1 - x0, y1 - y0
            else:
                bx, by, bw, bh = bands[t["band"]]
            items.append(dict(dict(x=e["bbox"][0] + bx, w=bw), y=e["bbox"][1] + by, h=bh, **{k: v for k, v in t.items()}))
        else:
            x, y, w, h = t["flat"]
            items.append(dict(t, x=x, y=y, w=w, h=h))
            drop.update(t.get("drop", []))

    # cover the old text with flat patches (a patch hides anti-aliased fringe pixels that live in
    # neighbouring layers, which a per-pixel repaint misses). Colour = most common opaque colour of the
    # layer underneath (box) or the background layer (flat text).
    from collections import Counter

    def mode_colour(lay):
        px = lay[lay[..., 3] > 0][:, :3]
        c = Counter(map(tuple, px.tolist())).most_common(1)[0][0]
        return "#%02x%02x%02x" % tuple(int(v) for v in c)

    bg_lay = np.array(Image.open(out_dir / by_id[0]["file"]).convert("RGBA"))
    flat_col = mode_colour(bg_lay)
    box_col = {bid: mode_colour(v[0]) for bid, v in box_cache.items()}
    # fill transparent holes in the background layer too
    c = [int(flat_col[i:i + 2], 16) for i in (1, 3, 5)]
    bg_lay[bg_lay[..., 3] == 0] = [*c, 255]
    Image.fromarray(bg_lay, "RGBA").save(out_dir / by_id[0]["file"])
    patches = []
    for i in items:
        pad = 4
        patches.append((i["x"] - pad, i["y"] - pad, i["w"] + 2 * pad, i["h"] + 2 * pad,
                        box_col[i["box"]] if "box" in i else flat_col))
    print("items:", [(i["text"][:12], i["x"], i["y"], i["w"], i["h"]) for i in items])

    keep = [e for e in mf["elements"] if e["id"] not in drop]
    W, H = mf["canvas"]["width"], mf["canvas"]["height"]
    imgs = "\n".join(
        f'<img src="{e["file"]}" alt="" data-id="{e["id"]}" data-kind="{e["kind"]}" '
        f'style="left:{e["bbox"][0]}px;top:{e["bbox"][1]}px;width:{e["bbox"][2]}px;'
        f'height:{e["bbox"][3]}px;z-index:{e["z"]}">' for e in sorted(keep, key=lambda e: (e["z"], e["id"])))
    patch_html = "\n".join(
        f'<div class="p" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:{c}"></div>'
        for x, y, w, h, c in patches)
    texts = "\n".join(
        f'<div class="t" contenteditable="true" spellcheck="false" data-w="{i["w"]}" data-h="{i["h"]}" '
        f'style="left:{i["x"]}px;top:{i["y"]}px;height:{i["h"]}px;color:{i["colour"]};'
        f'font-weight:{i["weight"]}">{i["text"]}</div>' for i in items)
    (out_dir / "index.html").write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Editable text test</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Mulish:wght@300;500;800&display=swap">
<style>
body{{margin:0;background:#d1d5db;font-family:Mulish,system-ui,sans-serif}}
.bar{{background:#111;color:#fff;padding:10px 16px;font:14px system-ui}}
.wrap{{display:flex;justify-content:center;padding:20px}}
.stage{{position:relative;width:{W}px;height:{H}px;flex:none;background:#ececec;transform-origin:top center}}
.stage img{{position:absolute;display:block;max-width:none}}
.p{{position:absolute;z-index:40}}
.t{{position:absolute;z-index:50;white-space:nowrap;line-height:1;outline:none;cursor:text;
   font-family:Mulish,sans-serif}}
.t:hover{{outline:1px dashed #ef4444}} .t:focus{{outline:2px solid #3b82f6}}
</style></head><body>
<div class="bar"><b>Editable text test</b> &mdash; click any text on the poster (headline, "as your&hellip;", footer) and type.</div>
<div class="wrap"><div class="stage" id="stage">
{imgs}
{patch_html}
{texts}
</div></div>
<script>
// fit each line's font-size so its width matches the original line width
function fit(){{
  document.querySelectorAll('.t').forEach(el=>{{
    const target=+el.dataset.w; let fs=+el.dataset.h*1.3; el.style.fontSize=fs+'px';
    const w=el.scrollWidth; fs=fs*target/w; el.style.fontSize=fs+'px';
    // vertically centre cap-height inside the original box
  }});
}}
(document.fonts?document.fonts.ready:Promise.resolve()).then(fit);
function scale(){{const s=Math.min(1,(innerWidth-40)/{W});const st=document.getElementById('stage');
 st.style.transform='scale('+s+')';st.parentElement.style.height=({H}*s+40)+'px';}}
addEventListener('resize',scale);scale();
</script></body></html>""")
    print(f"{len(keep)} layers + {len(items)} editable text lines -> {out_dir}/index.html")


if __name__ == "__main__":
    main(*sys.argv[1:3])
