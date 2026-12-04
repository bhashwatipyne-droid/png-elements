#!/usr/bin/env python3
"""
fabric_export.py - export a poster's layers as fabric.js 6 canvas JSON (the TheFinPedia editor format).

    python fabric_export.py LAYER_DIR OUT_DIR

LAYER_DIR: one poster folder from batch_html.py (manifest.json + elements/).
OUT_DIR gets:
    template.json   {"version": "6.9.1", "width", "height", "backgroundColor", "objects": [...]}
                    load with canvas.loadFromJSON(template)  (run it through sanitizeCanvasJson first)
    compass.png     the photo layer (also embedded in template.json as a data URL so it loads stand-alone;
                    swap the src for a hosted URL in production)
    preview.html    loads template.json into a real fabric 6 canvas so you can click/drag/edit

Native objects (editable in the editor):  background Rect, mint Circle, blue highlight Rects,
                                          Textbox for every text line.
Image object (replace / move / resize):   the photo layer.

Text strings, font and size come from editable_text_demo.TEXT (no OCR installed) - same hand-typed
input as the HTML demo. Font is a guess (Mulish); set FONT to the brand font.
"""
import base64
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from editable_text_demo import TEXT, light_bands

FONT = "Mulish"
# font sizes measured from the HTML demo's width-fit, keyed by text
SIZES = {"Budgeting": 54.7, "serves": 52.7, "as your": 43.1, "guiding compass": 43.5,
         "on the path to": 43.5, "Financial Goals.": 52.8}
FOOTER_SIZE = 23.1


def mode_hex(arr):
    c = Counter(map(tuple, arr.reshape(-1, 3).tolist())).most_common(1)[0][0]
    return "#%02x%02x%02x" % tuple(c)


def box_rects(layer):
    """rectangles of the solid blue box(es) inside a box layer, in layer coords"""
    a = layer[..., 3] > 128
    lightpx = layer[..., :3].min(-1) > 225
    solid = a & ~lightpx
    rows = np.where(solid.sum(1) >= 20)[0]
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
        cols = np.where(solid[y0:y1 + 1].sum(0) >= 3)[0]
        out.append((int(cols.min()), int(y0), int(cols.max() - cols.min() + 1), int(y1 - y0 + 1)))
    return out


def base(type_, **kw):
    o = dict(type=type_, version="6.9.1", originX="left", originY="top", angle=0, scaleX=1, scaleY=1,
             flipX=False, flipY=False, opacity=1, visible=True, stroke=None, strokeWidth=0)
    o.update(kw)
    return o


def main(layer_dir, out_dir):
    layer_dir, out_dir = Path(layer_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mf = json.loads((layer_dir / "manifest.json").read_text())
    W, H = mf["canvas"]["width"], mf["canvas"]["height"]
    els = {e["id"]: e for e in mf["elements"]}
    objects = []

    # background colour
    bg = np.array(Image.open(layer_dir / els[0]["file"]).convert("RGBA"))
    bg_hex = mode_hex(bg[bg[..., 3] > 0][:, :3])
    objects.append(base("Rect", left=0, top=0, width=W, height=H, fill=bg_hex, name="background",
                        selectable=False, evented=False, lockMovementX=True, lockMovementY=True))

    # flat design shapes -> native Circle (a solid disc partly hidden behind the photo)
    for e in mf["elements"]:
        if e["kind"] in ("tint", "shape") and not e["gradient"] and e["colour"] == "chromatic" \
                and e["pixels"] > 20000 and e["pixels"] / float(e["bbox"][2] * e["bbox"][3]) > 0.5:
            lay = np.array(Image.open(layer_dir / e["file"]).convert("RGBA"))
            x, y, w, h = e["bbox"]
            r = w / 2.0                       # bbox width = full diameter (visible left/right/top extremes)
            objects.append(base("Circle", left=x, top=y, radius=r, fill=mode_hex(lay[lay[..., 3] > 0][:, :3]),
                                name="circle"))

    # photo layer -> one Image object
    photo = max((e for e in mf["elements"] if e["kind"] == "picture" and e.get("merged_from")),
                key=lambda e: e["pixels"])
    px, py = photo["bbox"][:2]
    pimg = np.array(Image.open(layer_dir / photo["file"]).convert("RGBA"))
    ph, pw = pimg.shape[:2]
    # the background layer also holds non-background pixels inside the photo area (e.g. the dark icon
    # fills); fold those into the photo so they are not lost when the background becomes a flat Rect
    bgc = np.array([int(bg_hex[i:i + 2], 16) for i in (1, 3, 5)])
    crop = bg[py:py + ph, px:px + pw]
    extra = (pimg[..., 3] == 0) & (crop[..., 3] > 0) & (np.abs(crop[..., :3].astype(int) - bgc).sum(-1) > 12)
    pimg[extra] = crop[extra]
    Image.fromarray(pimg, "RGBA").save(out_dir / "compass.png")
    data_url = "data:image/png;base64," + base64.b64encode((out_dir / "compass.png").read_bytes()).decode()
    objects.append(base("Image", left=px, top=py, width=pw, height=ph, src=data_url, crossOrigin="anonymous",
                        cropX=0, cropY=0, fill="rgb(0,0,0)", name="photo"))

    # blue highlight boxes -> native Rects
    box_hex, boxes = {}, []
    for t in TEXT:
        if "box" in t and t["box"] not in box_hex:
            e = els[t["box"]]
            lay = np.array(Image.open(layer_dir / e["file"]).convert("RGBA"))
            box_hex[t["box"]] = mode_hex(lay[(lay[..., 3] > 200) & (lay[..., :3].min(-1) < 120)][:, :3])
            for bx, by, bw, bh in box_rects(lay):
                boxes.append(base("Rect", left=e["bbox"][0] + bx, top=e["bbox"][1] + by, width=bw, height=bh,
                                  fill=box_hex[t["box"]], name="highlight"))
    objects.extend(boxes)

    # text -> Textbox (reuse the HTML demo's line boxes)
    from editable_text_demo import line_boxes
    for t, i in zip(TEXT, line_boxes(layer_dir, mf)):
        fs = FOOTER_SIZE if t.get("footer") else SIZES[t["text"]]
        objects.append(base("Textbox", text=t["text"], left=i["x"], top=i["y"] + i["h"] / 2 - fs / 2,
                            width=i["w"] + 12, fontSize=fs, fontFamily=FONT, fontWeight=t["weight"],
                            fill=t["colour"], lineHeight=1, textAlign="left", editable=True,
                            splitByGrapheme=False, name="text"))

    tpl = dict(version="6.9.1", width=W, height=H, backgroundColor=bg_hex, objects=objects)
    (out_dir / "template.json").write_text(json.dumps(tpl))
    (out_dir / "preview.html").write_text(PREVIEW.format(W=W, H=H))
    print(f"{len(objects)} fabric objects -> {out_dir}/template.json "
          f"({', '.join(Counter(o['type'] for o in objects).keys())})")


PREVIEW = """<!doctype html><html><head><meta charset="utf-8"><title>Fabric template preview</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Mulish:wght@300;500;800&display=swap">
<script src="https://cdn.jsdelivr.net/npm/fabric@6.9.1/dist/index.min.js"></script>
<style>body{{margin:0;background:#d1d5db;font:14px system-ui}} .bar{{background:#111;color:#fff;padding:10px 16px}}
.w{{padding:16px;display:flex;justify-content:center}} canvas{{box-shadow:0 2px 12px #0004}}</style></head><body>
<div class="bar"><b>Fabric 6 template preview</b> - click any object: move, resize, recolour; double-click text to edit.
<span id="status"></span></div>
<div class="w"><canvas id="c" width="{W}" height="{H}"></canvas></div>
<script>
(async()=>{{
  await document.fonts.ready;
  const tpl=await (await fetch('template.json')).json();
  const canvas=new fabric.Canvas('c');
  window.canvas=canvas;
  await canvas.loadFromJSON(tpl);
  canvas.renderAll();
  const s=Math.min(1,(innerWidth-40)/{W});
  canvas.setDimensions({{width:{W}*s,height:{H}*s}},{{cssOnly:false}}); canvas.setZoom(s);
  document.getElementById('status').textContent=' - '+canvas.getObjects().length+' objects: '+
    canvas.getObjects().map(o=>o.type).join(', ');
}})().catch(e=>document.getElementById('status').textContent=' ERROR '+e);
</script></body></html>"""

if __name__ == "__main__":
    main(*sys.argv[1:3])
