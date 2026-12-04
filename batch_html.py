#!/usr/bin/env python3
"""
batch_html.py - run png_elements.split over a folder of PNGs and write layered HTML for each.

    pip install numpy scipy pillow
    python batch_html.py INPUT_DIR -o html_out/ [--workers 4] [--glyphs] [--skip-existing]
                         [--protect X,Y,W,H] [--recursive]

Output
    html_out/index.html                  gallery linking every poster
    html_out/<name>/index.html           layered page: one absolutely-positioned <img> per element,
                                         stacked by z, each with data-id/kind/category/recolour attributes
    html_out/<name>/elements/NNN_*.png   the layers (relative paths, so the folder is portable)
    html_out/<name>/manifest.json        same manifest the original script writes
    html_out/<name>/_recomposed.png, _debug.png
    html_out/report.json                 per-file status (ok / error) so failures don't stop the batch

Each page has a "show/hide by category" toolbar and an "outline layers" toggle for the developer.
"""
import argparse
import html
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from png_elements import split, compose

MIN_PHOTO_AREA = 50000      # a picture layer bigger than this (bbox px) seeds a photo region


def _overlap(b, r):
    x, y, w, h = b
    ix = max(0, min(x + w, r[2]) - max(x, r[0]))
    iy = max(0, min(y + h, r[3]) - max(y, r[1]))
    return ix * iy / float(w * h) if w * h else 0.0


def merge_photo_fragments(outdir: Path):
    """Fold the glyph/shape fragments a photo gets shredded into back into ONE picture layer.
    Seeds = large picture layers; region grows to absorb any non-background element that is
    mostly (>=50%) inside it. Flat solid discs (design shapes) are left alone."""
    mf = json.loads((outdir / "manifest.json").read_text())
    els = mf["elements"]
    seeds = [e for e in els if e["kind"] == "picture" and e["bbox"][2] * e["bbox"][3] >= MIN_PHOTO_AREA]
    if not seeds:
        return 0
    region = [min(e["bbox"][0] for e in seeds), min(e["bbox"][1] for e in seeds),
              max(e["bbox"][0] + e["bbox"][2] for e in seeds), max(e["bbox"][1] + e["bbox"][3] for e in seeds)]

    def solid_flat(e):      # a clean design shape, not photo debris
        return e["kind"] in ("shape", "tint") and not e["gradient"] and e["colour"] == "chromatic" \
            and e["pixels"] > 20000 and e["pixels"] / float(e["bbox"][2] * e["bbox"][3]) > 0.5

    members = {e["id"] for e in seeds}
    changed = True
    while changed:
        changed = False
        for e in els:
            if e["id"] in members or e["kind"] == "background" or solid_flat(e):
                continue
            if _overlap(e["bbox"], region) >= 0.5:
                members.add(e["id"]); changed = True
                x, y, w, h = e["bbox"]
                region = [min(region[0], x), min(region[1], y), max(region[2], x + w), max(region[3], y + h)]
    if len(members) < 2:
        return 0
    x0, y0, x1, y1 = region
    canvas = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    for e in els:
        if e["id"] in members:
            layer = np.array(Image.open(outdir / e["file"]).convert("RGBA"))
            x, y, w, h = e["bbox"]
            reg = canvas[y - y0:y - y0 + h, x - x0:x - x0 + w]
            m = layer[..., 3] > 0
            reg[m] = layer[m]
            (outdir / e["file"]).unlink()
    keep = min(members)
    fn = "elements/%03d_picture.png" % keep
    Image.fromarray(canvas, "RGBA").save(outdir / fn)
    first = next(e for e in els if e["id"] == keep)
    merged = dict(first, file=fn, kind="picture", category="pictures", colour="chromatic",
                  bbox=[x0, y0, x1 - x0, y1 - y0], pixels=int((canvas[..., 3] > 0).sum()),
                  glyphs=None, recolour=True, z=1, merged_from=len(members))
    mf["elements"] = [merged if e["id"] == keep else e for e in els if e["id"] == keep or e["id"] not in members]
    (outdir / "manifest.json").write_text(json.dumps(mf, indent=2))
    Image.fromarray(compose(outdir, mf), "RGBA").save(outdir / "_recomposed.png")
    return len(members)

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  body{{margin:0;background:#e5e7eb;font:14px system-ui,sans-serif;color:#111}}
  .bar{{position:sticky;top:0;z-index:99999;background:#111;color:#fff;padding:8px 14px;
       display:flex;flex-wrap:wrap;gap:14px;align-items:center}}
  .bar label{{cursor:pointer;white-space:nowrap}} .bar a{{color:#93c5fd}}
  .wrap{{padding:20px;display:flex;justify-content:center}}
  .stage{{position:relative;width:{w}px;height:{h}px;background:#fff;flex:none;
         transform-origin:top center}}
  .stage img{{position:absolute;display:block;max-width:none}}
  .outline .stage img{{outline:1px solid rgba(239,68,68,.8)}}
  [hidden]{{display:none!important}}
</style></head><body>
<div class="bar">
  <a href="../index.html">&larr; all</a><strong>{title}</strong>
  <span>{n} layers &middot; {w}&times;{h}</span>
  {toggles}
  <label><input type="checkbox" id="outline"> outline layers</label>
  <label><input type="checkbox" id="fit" checked> fit to width</label>
</div>
<div class="wrap"><div class="stage" id="stage">
{imgs}
</div></div>
<script>
const stage=document.getElementById('stage');
document.querySelectorAll('[data-cat]').forEach(cb=>cb.onchange=()=>
  stage.querySelectorAll('img[data-category="'+cb.dataset.cat+'"]').forEach(i=>i.hidden=!cb.checked));
document.getElementById('outline').onchange=e=>document.body.classList.toggle('outline',e.target.checked);
const fit=document.getElementById('fit');
function resize(){{
  const s=fit.checked?Math.min(1,(innerWidth-40)/{w}):1;
  stage.style.transform='scale('+s+')';
  stage.parentElement.style.height=({h}*s+40)+'px';
}}
fit.onchange=resize; addEventListener('resize',resize); resize();
</script></body></html>
"""


def write_page(outdir: Path, name: str):
    mf = json.loads((outdir / "manifest.json").read_text())
    W, H = mf["canvas"]["width"], mf["canvas"]["height"]
    els = sorted(mf["elements"], key=lambda e: (e["z"], e["id"]))
    imgs, cats = [], []
    for e in els:
        x, y, w, h = e["bbox"]
        if e["category"] not in cats:
            cats.append(e["category"])
        imgs.append(
            f'<img src="{html.escape(e["file"])}" alt="" data-id="{e["id"]}" data-kind="{e["kind"]}" '
            f'data-category="{e["category"]}" data-recolour="{str(e["recolour"]).lower()}" '
            f'data-colour="{e["median_hex"]}" '
            f'style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;z-index:{e["z"]}">')
    toggles = "".join(
        f'<label><input type="checkbox" data-cat="{c}" checked> {c}</label>' for c in cats)
    (outdir / "index.html").write_text(PAGE.format(
        title=html.escape(name), w=W, h=H, n=len(els), toggles=toggles, imgs="\n".join(imgs)))
    return len(els), W, H


def process(png: str, out_root: str, glyphs: bool, protect, skip_existing: bool, merge: bool = True):
    png, out_root = Path(png), Path(out_root)
    name = png.stem
    outdir = out_root / name
    try:
        if skip_existing and (outdir / "index.html").exists():
            mf = json.loads((outdir / "manifest.json").read_text())
            return dict(name=name, status="skipped", layers=len(mf["elements"]))
        split(str(png), outdir, glyphs=glyphs, protect=protect, log=lambda *a, **k: None)
        merged = merge_photo_fragments(outdir) if merge else 0
        n, W, H = write_page(outdir, name)
        return dict(name=name, status="ok", layers=n, width=W, height=H, merged_fragments=merged)
    except Exception as ex:   # keep going; one bad PNG must not kill a 450-file run
        return dict(name=name, status="error", error=f"{type(ex).__name__}: {ex}",
                    trace=traceback.format_exc(limit=3))


def write_index(out_root: Path, results):
    rows = []
    for r in sorted(results, key=lambda r: r["name"]):
        n = html.escape(r["name"])
        if r["status"] == "error":
            rows.append(f'<div class="c err"><b>{n}</b><br>{html.escape(r["error"])}</div>')
        else:
            q = n.replace('"', "&quot;")
            rows.append(f'<a class="c" href="{q}/index.html"><img loading="lazy" src="{q}/_recomposed.png">'
                        f'<span>{n}<small>{r["layers"]} layers</small></span></a>')
    (out_root / "index.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>Layered posters</title><style>
body{{margin:0;padding:20px;background:#f3f4f6;font:14px system-ui,sans-serif}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}}
.c{{background:#fff;border-radius:8px;overflow:hidden;text-decoration:none;color:#111;box-shadow:0 1px 3px #0002}}
.c img{{width:100%;aspect-ratio:1;object-fit:contain;background:#eee;display:block}}
.c span{{display:block;padding:8px 10px}} small{{display:block;color:#6b7280}} .err{{padding:10px;color:#b91c1c}}
input{{padding:8px;width:280px;margin-bottom:14px}}
</style></head><body><h2>Layered posters ({len(results)})</h2>
<input id="q" placeholder="filter by name…"><div class="g" id="g">{''.join(rows)}</div>
<script>q.oninput=()=>[...g.children].forEach(c=>c.hidden=!c.textContent.toLowerCase().includes(q.value.toLowerCase()))</script>
</body></html>""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir")
    ap.add_argument("-o", "--output", default="html_out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--glyphs", action="store_true")
    ap.add_argument("--protect", action="append", metavar="X,Y,W,H")
    ap.add_argument("--skip-existing", action="store_true", help="resume an interrupted run")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--no-merge", action="store_true", help="keep photo fragments as separate layers")
    a = ap.parse_args()

    src = Path(a.input_dir)
    pat = "**/*" if a.recursive else "*"
    pngs = sorted(p for p in src.glob(pat) if p.suffix.lower() == ".png" and p.is_file())
    if not pngs:
        sys.exit(f"no PNGs found in {src}")
    out_root = Path(a.output)
    out_root.mkdir(parents=True, exist_ok=True)
    prot = [tuple(int(v) for v in p.split(",")) for p in (a.protect or [])]

    # names must be unique since each PNG gets its own folder
    seen = {}
    for p in pngs:
        seen.setdefault(p.stem, []).append(p)
    dups = {k: v for k, v in seen.items() if len(v) > 1}
    if dups:
        sys.exit("duplicate file names (would overwrite each other): " + ", ".join(sorted(dups)))

    print(f"{len(pngs)} PNGs -> {out_root}/ with {a.workers} workers")
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process, str(p), str(out_root), a.glyphs, prot, a.skip_existing, not a.no_merge) for p in pngs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            print(f"[{i}/{len(pngs)}] {r['name']}: {r['status']}"
                  + (f" ({r['layers']} layers)" if "layers" in r else f" - {r.get('error')}"), flush=True)

    write_index(out_root, results)
    (out_root / "report.json").write_text(json.dumps(sorted(results, key=lambda r: r["name"]), indent=2))
    bad = [r for r in results if r["status"] == "error"]
    print(f"done: {len(results) - len(bad)} ok, {len(bad)} failed. Open {out_root}/index.html")
    if bad:
        print("failed:", ", ".join(r["name"] for r in bad))


if __name__ == "__main__":
    main()
