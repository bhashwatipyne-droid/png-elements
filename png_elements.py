#!/usr/bin/env python3
"""
png_elements.py - split a flat PNG into the most granular recolourable elements.

    pip install numpy scipy pillow

    # 1. split
    python png_elements.py split poster.png -o out/ [--protect X,Y,W,H] [--glyphs]

    # 2. apply a brand kit to the layers (same maths you port to the editor)
    python png_elements.py recolour out/ --primary "#1D4ED8" --secondary "#93C5FD" --text "#0F172A" -o recoloured.png

    Brand kit rules: the darker of primary/secondary becomes the main (dark) end of the ramp, the
    lighter the accent end, with a minimum lightness gap; --text recolours dark body text, keeping
    anti-aliasing and the tone hierarchy; text that would be unreadable on its recoloured
    surroundings (WCAG 3:1 large / 4.5:1 small) is nudged, or switched to the text colour/black/white.

What `split` writes into out/
    elements/NNN_<kind>.png   cropped RGBA layer per element (pixels are an exact
                              PARTITION of the source: layers re-composite to the
                              original byte for byte, nothing overlaps, nothing is lost)
    manifest.json             canvas size, detected main/accent source colours, and per
                              element: kind, recolour category, bbox, median colour, ...
    _recomposed.png           all layers stacked (should equal the input)
    _debug.png                every element in its own random colour

Element kinds
    background | picture | tint (soft pale blob, e.g. a map) | shape (incl. gradient strips)
    rule (thin line) | text (glyphs grouped into a line, or single glyphs with --glyphs)

Recolour categories (match the checkboxes in the editor)
    background | pictures | shapes | coloured_text | dark_text | white_text (never recoloured)

Why recolouring is "graceful"
    Nothing is replaced by a flat colour. Each pixel is mapped along a lightness ramp:
    source ramp (main_src -> accent_src) becomes target ramp (main_dst -> accent_dst) in
    CIE Lab, and the amount applied is proportional to how chromatic the pixel was.
    So gradients stay gradients, anti-aliased edges stay smooth, pale tints stay pale,
    and neutral pixels (white, black, greys of a B&W photo) are untouched automatically.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# --------------------------------------------------------------------------- colour

_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_MI = np.linalg.inv(_M)
_WP = np.array([0.95047, 1.0, 1.08883])


def srgb_to_lab(rgb):
    """rgb float 0..1 (...,3) -> Lab (...,3)"""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = (c @ _M.T) / _WP
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_srgb(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * _WP
    lin = np.clip(xyz @ _MI.T, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def hex_to_lab(h):
    h = h.lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    return srgb_to_lab(rgb)


def lab_to_hex(lab):
    rgb = np.clip(lab_to_srgb(np.asarray(lab, float)) * 255 + 0.5, 0, 255).astype(int)
    return "#%02X%02X%02X" % tuple(rgb)


# --------------------------------------------------------------------------- recolour maths

def is_mono(src_main, src_acc):
    """True when the design uses ONE brand colour (no dark-to-light range to map)."""
    return abs(src_main[0] - src_acc[0]) < 10 and np.hypot(*(src_main[1:] - src_acc[1:])) < 15


def recolour_lab(lab, src_main, src_acc, dst_main, dst_acc, mono=False):
    """The graceful recolour. lab (...,3) float. Returns new Lab. Port this to the editor.
    mono=True: the source has a single colour -> it simply becomes dst_main, shading preserved."""
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    Lm, La = src_main[0], src_acc[0]
    span = La - Lm if abs(La - Lm) > 4 else (4.0 if La >= Lm else -4.0)
    t = np.clip((L - Lm) / span, -0.3, 1.3)       # position on the lightness ramp
    if mono:
        t = np.zeros_like(L)
    tc = np.clip(t, 0, 1)
    src_ab = src_main[1:] + (src_acc[1:] - src_main[1:]) * tc[..., None]
    src_c = np.hypot(src_ab[..., 0], src_ab[..., 1])
    # how "coloured, and coloured like the source ramp" is this pixel? (dead zone kills noise,
    # hue gate leaves unrelated colours - skin tones, sepia photo, other brand hues - alone)
    dh = np.abs(np.angle(np.exp(1j * (np.arctan2(lab[..., 2], lab[..., 1])
                                      - np.arctan2(src_ab[..., 1], src_ab[..., 0])))))
    w_hue = np.clip((np.radians(80) - dh) / np.radians(40), 0, 1)
    s = np.clip((C - 3.0) / np.maximum(src_c - 3.0, 1.0), 0, 1) * w_hue
    dst_ab = dst_main[1:] + (dst_acc[1:] - dst_main[1:]) * tc[..., None]   # no chroma extrapolation
    dst_L = dst_main[0] + (dst_acc[0] - dst_main[0]) * t                   # lightness may extend a bit
    if mono:                                                                # keep shading, shift tone
        dst_L = L + (dst_main[0] - Lm)
    out = np.empty_like(lab)
    out[..., 0] = L + (dst_L - L) * s
    # in-hue pixels take the new colour; off-hue pixels (coins, skin, other brand hues) keep their own
    out[..., 1] = dst_ab[..., 0] * s + lab[..., 1] * (1 - w_hue)
    out[..., 2] = dst_ab[..., 1] * s + lab[..., 2] * (1 - w_hue)
    return out


def recolour_rgba(rgba, src_main, src_acc, dst_main, dst_acc, tint_dark=False, mono=False):
    rgb = rgba[..., :3].astype(np.float64) / 255
    lab = srgb_to_lab(rgb)
    out = recolour_lab(lab, src_main, src_acc, dst_main, dst_acc, mono)
    if tint_dark:  # near-black text picks up a whisper of the main hue
        hue = np.arctan2(dst_main[2], dst_main[1])
        ink = (np.hypot(lab[..., 1], lab[..., 2]) < 6) & (lab[..., 0] < 45)
        out[..., 1] = np.where(ink, 7 * np.cos(hue), out[..., 1])
        out[..., 2] = np.where(ink, 7 * np.sin(hue), out[..., 2])
    res = rgba.copy()
    res[..., :3] = np.clip(lab_to_srgb(out) * 255 + 0.5, 0, 255).astype(np.uint8)
    return res


# --------------------------------------------------------------------------- helpers

PIC = 99


def local_entropy(L, flat, size, bins=12):
    """Tonal variety of the *flat* (non-edge) pixels in each window. Graphics (text, shapes,
    gradient strips) have 1-3 tones there -> low; photographs have many -> high."""
    q = np.clip((L / 100 * bins).astype(int), 0, bins - 1)
    cov = ndi.uniform_filter(flat.astype(np.float32), size)
    ent = np.zeros(L.shape, np.float32)
    for k in range(bins):
        p = ndi.uniform_filter((flat & (q == k)).astype(np.float32), size) / np.maximum(cov, 1e-3)
        ent -= np.where(p > 1e-6, p * np.log(p + 1e-12), 0)
    ent[cov < 0.08] = 0
    return ndi.gaussian_filter(ent, size / 4)


def gated_components(cls, lab, valid, dE):
    """Connected components of equal `cls`, but a link is cut where neighbouring pixels differ
    by more than dE in Lab -> smooth gradients stay one piece, hard edges split pieces."""
    h, w = cls.shape
    idx = np.arange(h * w).reshape(h, w)
    rows, cols = [], []
    for sy, sx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ys0, ys1 = 0, h - sy
        if sx >= 0:
            xs0, xs1, xt0, xt1 = 0, w - sx, sx, w
        else:
            xs0, xs1, xt0, xt1 = -sx, w, 0, w + sx
        a = (slice(ys0, ys1), slice(xs0, xs1))
        b = (slice(sy, h), slice(xt0, xt1))
        ok = valid[a] & valid[b] & (cls[a] == cls[b])
        d = np.linalg.norm(lab[a] - lab[b], axis=-1)
        ok &= (d < dE) | (cls[a] == PIC)
        rows.append(idx[a][ok])
        cols.append(idx[b][ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    m = coo_matrix((np.ones(len(r), np.uint8), (r, c)), shape=(h * w, h * w))
    _, comp = connected_components(m, directed=False)
    comp = comp.reshape(h, w).astype(np.int64)
    comp[~valid] = -1
    return comp


def hue_buckets(lab, mask, max_hues, min_share=0.04):
    """Peaks of the chroma-weighted hue histogram -> list of hue centres (radians)."""
    a, b = lab[..., 1][mask], lab[..., 2][mask]
    if a.size == 0:
        return []
    ang = np.arctan2(b, a)
    wgt = np.hypot(a, b)
    hist, edges = np.histogram(ang, bins=36, range=(-np.pi, np.pi), weights=wgt)
    hist = ndi.gaussian_filter1d(hist, 1.0, mode="wrap")
    centres = (edges[:-1] + edges[1:]) / 2
    peaks = [i for i in range(36)
             if hist[i] >= hist[i - 1] and hist[i] > hist[(i + 1) % 36] and hist[i] > min_share * hist.sum()]
    peaks.sort(key=lambda i: -hist[i])
    chosen = []
    for i in peaks:
        if all(abs(np.angle(np.exp(1j * (centres[i] - centres[j])))) > np.radians(35) for j in chosen):
            chosen.append(i)
        if len(chosen) >= max_hues:
            break
    return [centres[i] for i in chosen]


# --------------------------------------------------------------------------- split

def split(path, outdir, chroma=5.0, pic_entropy=0.85, flat_grad=2.5, dE=7.0, min_area=6,
          max_hues=3, glyphs=False, protect=(), main_src=None, accent_src=None, log=print):
    outdir = Path(outdir)
    (outdir / "elements").mkdir(parents=True, exist_ok=True)
    for old in (outdir / "elements").glob("*.png"):
        old.unlink()

    img = Image.open(path).convert("RGBA")
    arr = np.array(img)
    H, W = arr.shape[:2]
    valid = arr[..., 3] > 0
    # analyse over white so transparent / semi-transparent pixels behave
    a = arr[..., 3:4] / 255.0
    flat_rgb = (arr[..., :3] * a + 255 * (1 - a)) / 255.0
    lab = srgb_to_lab(flat_rgb)
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    grad = ndi.gaussian_gradient_magnitude(L, 1.0)
    mind = min(H, W)
    canvas_area = H * W

    # ---- 1. pictures: regions with rich tonal variety (text/shapes are tonally simple)
    block = max(15, mind // 38)
    ent = local_entropy(L, grad < flat_grad, block)
    pic = ent > pic_entropy
    pic = ndi.binary_closing(pic, iterations=block // 2) if pic.any() else pic
    pic = ndi.binary_fill_holes(pic)
    pl, pn = ndi.label(pic)
    for i in range(1, pn + 1):
        if (pl == i).sum() < 0.012 * canvas_area:
            pic[pl == i] = False
    pic &= valid

    # ---- 2. colour class per pixel (outside pictures)
    hues = hue_buckets(lab, (C >= chroma) & ~pic & valid, max_hues)
    cls = np.full((H, W), -1, np.int16)
    cls[(C < chroma) & (L >= 80)] = 0                   # paper / white
    cls[(C < chroma) & (L <= 45)] = 1                   # ink / black
    chrom = C >= chroma
    if hues:
        ang = np.arctan2(lab[..., 2], lab[..., 1])
        d = np.stack([np.abs(np.angle(np.exp(1j * (ang - h)))) for h in hues])
        cls[chrom] = (2 + d.argmin(0))[chrom]
    cls[pic] = PIC

    # ---- 3. confident cores: flat areas, joined only through smooth transitions
    core = (cls >= 0) & valid & ((grad < flat_grad) | pic)
    comp = gated_components(cls, lab, core, dE)
    labels = np.full((H, W), -1, np.int64)
    ids, counts = np.unique(comp[comp >= 0], return_counts=True)
    keep = ids[counts >= min_area]
    remap = {int(c): i for i, c in enumerate(keep)}
    lut = np.full(comp.max() + 2, -1, np.int64)
    for c, i in remap.items():
        lut[c] = i
    labels[comp >= 0] = lut[comp[comp >= 0]]
    n_core = len(keep)
    corecls = np.full((H, W), -1, np.int16)
    corecls[labels >= 0] = cls[labels >= 0]

    # ---- 4. rescue thin features (body text, 1-2px strokes) that have no flat core
    classes = [int(c) for c in np.unique(corecls[corecls >= 0])]
    unl = (labels < 0) & valid
    if classes and unl.any():
        D = np.empty((len(classes), H, W), np.float32)
        IDX = []
        for k, c in enumerate(classes):
            dk, ik = ndi.distance_transform_edt(corecls != c, return_indices=True)
            D[k] = dk
            IDX.append(ik)
        order = np.argsort(D, axis=0)
        d1 = np.take_along_axis(D, order[:1], 0)[0]
        d2 = np.take_along_axis(D, order[1:2], 0)[0] if len(classes) > 1 else np.full((H, W), 1e9, np.float32)
        ref = np.zeros_like(lab)
        for k in range(len(classes)):
            m = unl & (order[0] == k)
            iy, ix = IDX[k][0][m], IDX[k][1][m]
            ref[m] = lab[iy, ix]
        # thin features sit in a single-class neighbourhood; wide blurry edges have two classes nearby
        isolated = unl & (d2 > 6.0) & (np.linalg.norm(lab - ref, axis=-1) > 18)
        sl, sn = ndi.label(isolated, structure=np.ones((3, 3)))
        sizes = ndi.sum(isolated, sl, range(1, sn + 1))
        for i, s in enumerate(sizes, 1):
            if s >= 3:
                labels[sl == i] = n_core
                n_core += 1

    # ---- 5. everything left (anti-aliased fringes) -> nearest element, favouring foreground
    unl = (labels < 0) & valid
    if unl.any() and (labels >= 0).any():
        # which labels are "background-like": paper/chroma regions touching the border and big
        bg_ids = set()
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        for i in border:
            if i >= 0 and (labels == i).sum() > 0.2 * canvas_area:
                bg_ids.add(int(i))
        fg = (labels >= 0) & ~np.isin(labels, list(bg_ids))
        bgm = np.isin(labels, list(bg_ids))
        if fg.any() and bgm.any():
            # an edge pixel belongs to the shape/letter if it is at least ~20% "ink" on the way from
            # the surrounding background colour to the shape colour (partial coverage), else to the bg
            dfg, ifg = ndi.distance_transform_edt(~fg, return_indices=True)
            _, ibg = ndi.distance_transform_edt(~bgm, return_indices=True)
            ys, xs = np.where(unl & (dfg <= 4.0))
            fgc = lab[ifg[0][ys, xs], ifg[1][ys, xs]]
            bgc = lab[ibg[0][ys, xs], ibg[1][ys, xs]]
            v = fgc - bgc
            den = (v ** 2).sum(1)
            cov = ((lab[ys, xs] - bgc) * v).sum(1) / np.maximum(den, 1e-3)
            take = (den > 4.0) & (cov > 0.2)
            labels[ys[take], xs[take]] = labels[ifg[0][ys[take], xs[take]], ifg[1][ys[take], xs[take]]]
        elif fg.any():
            dfg, ifg = ndi.distance_transform_edt(~fg, return_indices=True)
            near = unl & (dfg <= 2.0)
            labels[near] = labels[ifg[0][near], ifg[1][near]]
        unl = (labels < 0) & valid
        if unl.any():
            _, iall = ndi.distance_transform_edt(labels < 0, return_indices=True)
            labels[unl] = labels[iall[0][unl], iall[1][unl]]

    # ---- 5b. pieces that sit inside a photo (white shirt, bright sky...) belong to the photo
    n = labels.max() + 1
    for i, sl in enumerate(ndi.find_objects(labels + 1, n)):
        if sl is None:
            continue
        sl2 = tuple(slice(max(s.start - 4, 0), min(s.stop + 4, dim)) for s, dim in zip(sl, (H, W)))
        m2 = labels[sl2] == i
        area = m2.sum()
        if pic[sl2][m2].mean() > 0.5 or area < 0.005 * canvas_area:
            continue
        ring = ndi.binary_dilation(m2, iterations=3) & ~m2
        if ring.sum() and pic[sl2][ring].mean() > 0.5:
            host = np.bincount(labels[sl2][ring & pic[sl2]]).argmax()
            labels[sl2][m2] = host
            pic[sl2][m2] = True

    # ---- 6. describe every element
    objs = ndi.find_objects(labels + 1, n)
    elems = []
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        m = labels[sl] == i
        ys, xs = sl
        area = int(m.sum())
        bh, bw = ys.stop - ys.start, xs.stop - xs.start
        pix = lab[sl][m]
        med = np.median(pix, 0)
        is_pic = bool((pic[sl] & m).sum() > 0.5 * area)
        elems.append(dict(id=i, sl=sl, y=ys.start, x=xs.start, w=bw, h=bh, area=area, fill=area / (bw * bh),
                          med=med, Lstd=float(pix[:, 0].std()), pic=is_pic,
                          border=int(ys.start == 0) + int(xs.start == 0) + int(ys.stop == H) + int(xs.stop == W)))
    minu = mind
    for e in elems:
        Lm, Cm = e["med"][0], float(np.hypot(*e["med"][1:]))
        e["colour"] = "chromatic" if Cm >= chroma else ("paper" if Lm >= 70 else "ink")
        thin = (min(e["w"], e["h"]) <= max(4, 0.012 * minu) and max(e["w"], e["h"]) >= 6 * min(e["w"], e["h"])
                and max(e["w"], e["h"]) >= 0.08 * minu)
        if e["pic"]:
            e["kind"] = "picture"
        elif e["border"] >= 2 and e["area"] > 0.2 * canvas_area:
            e["kind"] = "background"
        elif e["colour"] == "chromatic" and Lm >= 80 and e["fill"] < 0.7 and e["area"] > 0.008 * canvas_area:
            e["kind"] = "tint"
        elif thin and e["area"] > 8 * min(e["w"], e["h"]):
            e["kind"] = "rule"
        elif e["fill"] >= 0.55 and min(e["w"], e["h"]) > 0.025 * minu and e["area"] > 0.003 * canvas_area:
            e["kind"] = "shape"
        elif e["area"] > 0.02 * canvas_area or e["h"] > 0.1 * minu:
            e["kind"] = "shape"        # too tall to be a letter: flat patches of an illustration/portrait
        else:
            e["kind"] = "glyph"

    # ---- 6b. who touches whom (needed to glue letter fragments and find letter counters)
    pairs = []
    for p_, q_ in ((labels[:, :-1], labels[:, 1:]), (labels[:-1], labels[1:]),
                   (labels[:-1, :-1], labels[1:, 1:]), (labels[:-1, 1:], labels[1:, :-1])):
        m = (p_ != q_) & (p_ >= 0) & (q_ >= 0)
        pairs.append(np.stack([p_[m], q_[m]], 1))
    pairs = np.sort(np.concatenate(pairs), axis=1)
    adj = {}
    if len(pairs):
        uq, cnt = np.unique(pairs, axis=0, return_counts=True)
        for (p_, q_), c in zip(uq, cnt):
            adj.setdefault(int(p_), {})[int(q_)] = int(c)
            adj.setdefault(int(q_), {})[int(p_)] = int(c)
    by_id = {e["id"]: e for e in elems}
    # a glyph's colour = its pixels that differ most from what surrounds it (thin strokes are mostly
    # anti-aliased fringe, so the plain median would read as "light")
    for e in elems:
        if e["kind"] != "glyph" or e["id"] not in adj:
            continue
        nb = adj[e["id"]]
        ref = by_id[max(nb, key=nb.get)]["med"]
        pix = lab[e["sl"]][labels[e["sl"]] == e["id"]]
        d = np.linalg.norm(pix - ref, axis=1)
        e["med"] = np.median(pix[d >= np.percentile(d, 65)], 0)
        Lm, Cm = e["med"][0], float(np.hypot(*e["med"][1:]))
        e["colour"] = "chromatic" if Cm >= chroma else ("paper" if Lm >= 70 else "ink")
    # letter counters (the hole in o, e, a, B...) are background showing through, not white text
    for e in elems:     # specks hugging a photo are part of the photo
        if e["kind"] == "glyph" and e["id"] in adj and e["area"] < 0.005 * canvas_area:
            nb = adj[e["id"]]
            pc = {k: c for k, c in nb.items() if by_id[k]["kind"] == "picture"}
            if pc and sum(pc.values()) >= 0.6 * sum(nb.values()):
                labels[labels == e["id"]] = max(pc, key=pc.get)
                e["kind"] = "dead"
    bg_el = max((e for e in elems if e["kind"] == "background"), key=lambda e: e["area"], default=None)
    if bg_el is not None:
        for e in elems:
            if e["kind"] == "glyph" and (e["colour"] == "paper" or e["med"][0] >= 75) and e["id"] in adj \
                    and e["area"] < 0.01 * canvas_area:
                nb = adj[e["id"]]
                total = sum(nb.values())
                solid = sum(c for k, c in nb.items() if by_id[k]["kind"] in ("shape", "picture", "tint", "rule"))
                # white pieces touching only letters/background are gaps; touching a shape = real white text
                if solid < 0.3 * total:
                    labels[labels == e["id"]] = bg_el["id"]
                    e["kind"] = "dead"
    elems = [e for e in elems if e["kind"] != "dead"]

    # ---- 7. group glyphs into text lines
    gl = [e for e in elems if e["kind"] == "glyph"]
    parent = list(range(len(gl)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if True:
        for i in range(len(gl)):
            for j in range(i + 1, len(gl)):
                p, q = gl[i], gl[j]
                if p["colour"] != q["colour"] or np.linalg.norm(p["med"] - q["med"]) > 30:
                    continue
                if q["id"] in adj.get(p["id"], {}):          # touching fragments of one letter/word
                    parent[find(i)] = find(j)
                    continue
                if glyphs:
                    continue
                hmax, hmin = max(p["h"], q["h"]), min(p["h"], q["h"])
                vo = min(p["y"] + p["h"], q["y"] + q["h"]) - max(p["y"], q["y"])
                hgap = max(p["x"], q["x"]) - min(p["x"] + p["w"], q["x"] + q["w"])
                same_line = vo > 0.5 * hmin and hgap < 0.9 * hmax
                vgap = max(p["y"], q["y"]) - min(p["y"] + p["h"], q["y"] + q["h"])
                hov = min(p["x"] + p["w"], q["x"] + q["w"]) - max(p["x"], q["x"])
                small = min(p["area"], q["area"]) < 0.2 * max(p["area"], q["area"])
                diacritic = small and hov > 0 and vgap < 0.5 * hmax
                if same_line or diacritic:
                    parent[find(i)] = find(j)
        groups = {}
        for i, e in enumerate(gl):
            groups.setdefault(find(i), []).append(e["id"])
        if not glyphs:
            groups = merge_inside(groups, by_id)

    # relabel: merge each text group into one label
    kind_of = {e["id"]: e for e in elems}
    final = []
    for e in elems:
        if e["kind"] != "glyph":
            final.append(([e["id"]], "background" if e["kind"] == "background" else e["kind"], e))
    for members in groups.values():
        e0 = kind_of[members[0]]
        lone_blob = len(members) == 1 and min(e0["w"], e0["h"]) > 0.04 * minu and not glyphs
        final.append((members, "shape" if lone_blob else "text", e0))

    # ---- 8. recolour category + palette
    chrom_px = (C >= 15) & ~pic & valid
    if not chrom_px.any():
        chrom_px = (C >= 10) & valid
    if main_src and accent_src:
        msrc, asrc = hex_to_lab(main_src), hex_to_lab(accent_src)
    elif chrom_px.any():
        Lc = L[chrom_px]
        lo, hi = np.percentile(Lc, 20), np.percentile(Lc, 80)
        msrc = np.median(lab[chrom_px & (L <= lo)], 0)
        asrc = np.median(lab[chrom_px & (L >= hi)], 0)
    else:
        msrc = asrc = np.array([50.0, 0, 0])

    order_z = {"background": 0, "picture": 1, "tint": 2, "shape": 3, "rule": 4, "text": 5}
    final.sort(key=lambda t: (order_z[t[1]], kind_of[t[0][0]]["y"], kind_of[t[0][0]]["x"]))
    manifest_el = []
    out_labels = np.full((H, W), -1, np.int64)
    for k, (members, kind, e0) in enumerate(final):
        m = np.isin(labels, members)
        out_labels[m] = k
        ys, xs = np.where(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        med = np.median(lab[m], 0)
        if kind == "text":     # stroke colour, not the anti-aliased fringe that dominates thin text
            med = max((kind_of[i] for i in members), key=lambda e: e["area"])["med"]
        colour = ("chromatic" if np.hypot(*med[1:]) >= chroma else ("paper" if med[0] >= 70 else "ink"))
        if kind == "text" and (x1 - x0) * (y1 - y0) > 0.03 * canvas_area \
                and m.sum() < 0.25 * (x1 - x0) * (y1 - y0):
            kind = "tint"      # big, sparse debris (photo fade-outs) is not a line of text
        if kind == "text":
            cat = {"chromatic": "coloured_text", "ink": "dark_text", "paper": "white_text"}[colour]
        else:
            cat = {"background": "background", "picture": "pictures"}.get(kind, "shapes")
        layer = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
        mm = m[y0:y1, x0:x1]
        layer[mm] = arr[y0:y1, x0:x1][mm]
        fn = "elements/%03d_%s.png" % (k, kind)
        Image.fromarray(layer, "RGBA").save(outdir / fn)
        prot = any(_inside((x0, y0, x1 - x0, y1 - y0), p) for p in protect)
        manifest_el.append(dict(
            id=k, file=fn, kind=kind, category=cat, colour=colour,
            bbox=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)], pixels=int(m.sum()),
            median_hex=lab_to_hex(med), gradient=bool(kind in ("shape", "background", "tint") and
                                                      lab[m][:, 0].std() > 8 and colour == "chromatic"),
            glyphs=len(members) if kind == "text" else None,
            recolour=(not prot) and cat != "white_text", protected=prot, z=order_z[kind]))

    manifest = dict(
        source=str(path), canvas=dict(width=W, height=H),
        source_ramp=dict(main=lab_to_hex(msrc), accent=lab_to_hex(asrc),
                         main_lab=[float(v) for v in msrc], accent_lab=[float(v) for v in asrc]),
        hues_detected=len(hues), elements=manifest_el)
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # ---- verification + previews
    rec = compose(outdir, manifest)
    exact = bool(np.array_equal(rec[valid], arr[valid]))
    Image.fromarray(rec, "RGBA").save(outdir / "_recomposed.png")
    rng = np.random.default_rng(3)
    dbg = np.zeros((H, W, 3), np.uint8)
    for k in range(len(final)):
        dbg[out_labels == k] = rng.integers(40, 235, 3)
    Image.fromarray(dbg).save(outdir / "_debug.png")

    kinds = {}
    for e in manifest_el:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    log(f"{len(manifest_el)} elements: " + ", ".join(f"{v} {k}" for k, v in kinds.items()))
    log(f"source ramp  main {manifest['source_ramp']['main']}  accent {manifest['source_ramp']['accent']}")
    log(f"lossless recomposition: {exact}")
    return manifest


def merge_inside(groups, by_id):
    """Fold small glyph groups (i-dots, full stops, stray fringe bits) into the bigger group of the
    same colour class whose bounding box contains them - they belong to that text line."""
    G = []
    for members in groups.values():
        es = [by_id[i] for i in members]
        big = max(es, key=lambda e: e["area"])
        G.append(dict(ids=list(members), x0=min(e["x"] for e in es), y0=min(e["y"] for e in es),
                      x1=max(e["x"] + e["w"] for e in es), y1=max(e["y"] + e["h"] for e in es),
                      area=sum(e["area"] for e in es), colour=big["colour"]))
    changed = True
    while changed:
        changed = False
        G.sort(key=lambda g: -g["area"])
        for a in range(len(G)):
            for b in range(len(G) - 1, a, -1):
                A, B = G[a], G[b]
                cx, cy = (B["x0"] + B["x1"]) / 2, (B["y0"] + B["y1"]) / 2
                if (A["colour"] == B["colour"] and B["area"] < 0.5 * A["area"]
                        and A["x0"] - 3 <= cx <= A["x1"] + 3 and A["y0"] - 3 <= cy <= A["y1"] + 3):
                    A["ids"] += B["ids"]
                    A["x0"], A["y0"] = min(A["x0"], B["x0"]), min(A["y0"], B["y0"])
                    A["x1"], A["y1"] = max(A["x1"], B["x1"]), max(A["y1"], B["y1"])
                    A["area"] += B["area"]
                    del G[b]
                    changed = True
                    break
            if changed:
                break
    return {i: g["ids"] for i, g in enumerate(G)}


def _inside(b, p):
    x, y, w, h = b
    px, py, pw, ph = p
    ix = max(0, min(x + w, px + pw) - max(x, px))
    iy = max(0, min(y + h, py + ph) - max(y, py))
    return ix * iy >= 0.6 * w * h


def compose(outdir, manifest, transform=None):
    outdir = Path(outdir)
    W, H = manifest["canvas"]["width"], manifest["canvas"]["height"]
    canvas = np.zeros((H, W, 4), np.uint8)
    for e in manifest["elements"]:
        layer = np.array(Image.open(outdir / e["file"]).convert("RGBA"))
        if transform:
            layer = transform(e, layer)
        x, y, w, h = e["bbox"]
        region = canvas[y:y + h, x:x + w]
        m = layer[..., 3] > 0
        region[m] = layer[m]
    return canvas


# --------------------------------------------------------------------------- recolour CLI

def _lum(rgb):
    c = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def contrast(a, b):
    """WCAG contrast ratio between two sRGB colours (floats 0..1)."""
    la, lb = float(_lum(np.asarray(a))), float(_lum(np.asarray(b)))
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def fix_contrast(colour, ring, thr, prefer=()):
    """Return `colour` if it is readable on `ring`, else the nearest readable version
    (same hue, lightness pushed away from the background), else a preferred/black/white fallback."""
    if contrast(colour, ring) >= thr:
        return colour
    for p in prefer:
        if p is not None and contrast(p, ring) >= thr:
            return p
    lab = srgb_to_lab(colour)
    sign = -1 if srgb_to_lab(ring)[0] >= 50 else 1
    for step in range(1, 34):
        cand = lab_to_srgb(np.array([np.clip(lab[0] + sign * 3 * step, 0, 100), lab[1], lab[2]]))
        cand = np.clip(cand, 0, 1)
        if contrast(cand, ring) >= thr:
            return cand
    return max((np.zeros(3), np.ones(3)), key=lambda c: contrast(c, ring))


def brand_ramp(primary, secondary, min_gap=25.0):
    """Darker brand colour -> main end of the ramp, lighter -> accent end (so headlines stay
    dark-on-light), with a minimum lightness gap so gradients never collapse to a flat colour."""
    p, s = hex_to_lab(primary), hex_to_lab(secondary)
    main, acc = (p, s) if p[0] <= s[0] else (s, p)
    main, acc = main.copy(), acc.copy()
    gap = acc[0] - main[0]
    if gap < min_gap:
        need = min_gap - gap
        if acc[0] + need <= 96:
            acc[0] += need
        else:
            acc[0] = 96.0
            main[0] = max(5.0, acc[0] - min_gap)
    return main, acc


def _pad_slice(bbox, H, W, pad=6):
    x, y, w, h = bbox
    return slice(max(y - pad, 0), min(y + h + pad, H)), slice(max(x - pad, 0), min(x + w + pad, W))


def text_pass(outdir, mf, canvas_new, canvas_old, on, text_rgb, log=print):
    """Second pass over text elements: apply the brand TEXT colour to dark text (keeping the
    anti-aliasing and the tone hierarchy), and make sure no text ends up unreadable on its
    recoloured surroundings (coloured text, and white text on a strip that turned pale)."""
    H, W = canvas_new.shape[:2]
    fixed = 0
    pics = [p["bbox"] for p in mf["elements"] if p["kind"] == "picture"]

    def inside_picture(b):
        x, y, w, h = b
        return any(max(0, min(x + w, px + pw) - max(x, px)) * max(0, min(y + h, py + ph) - max(y, py))
                   >= 0.8 * w * h for px, py, pw, ph in pics)

    for e in mf["elements"]:
        cat = e["category"]
        if e["protected"] or cat not in ("coloured_text", "dark_text", "white_text"):
            continue
        if (e["glyphs"] or 0) < 3 and inside_picture(e["bbox"]):
            continue        # a lone patch inside a photo/portrait is picture, not text
        if cat == "coloured_text" and not on["coloured_text"]:
            continue
        if cat == "dark_text" and text_rgb is None:
            continue
        bw, bh = e["bbox"][2], e["bbox"][3]
        if cat == "dark_text" and bw < 2.0 * bh:
            continue        # not line-shaped: illustration outline fragments stay as drawn
        layer = np.array(Image.open(Path(outdir) / e["file"]).convert("RGBA"))
        ys, xs = _pad_slice(e["bbox"], H, W)
        x, y, w, h = e["bbox"]
        m = np.zeros((ys.stop - ys.start, xs.stop - xs.start), bool)
        m[y - ys.start:y - ys.start + h, x - xs.start:x - xs.start + w] = layer[..., 3] > 0
        ring = ndi.binary_dilation(m, iterations=4) & ~m & (canvas_new[ys, xs, 3] > 0)
        if ring.sum() < 10 or m.sum() < 6:
            continue
        old = canvas_old[ys, xs, :3] / 255.0
        new = canvas_new[ys, xs, :3] / 255.0
        ring_old, ring_new = np.median(old[ring], 0), np.median(new[ring], 0)
        px_old = old[m]
        d = np.linalg.norm(px_old - ring_old, axis=1)
        far = d >= np.percentile(d, 65)
        core_old = np.median(px_old[far], 0)
        core_cur = np.median(new[m][far], 0)
        thr = 3.0 if h >= 36 else 4.5
        target = core_cur
        if cat == "dark_text" and text_rgb is not None:
            Lr, Lc = srgb_to_lab(ring_old)[0], srgb_to_lab(core_old)[0]
            k = np.clip((Lr - Lc) / max(Lr - 12, 1), 0, 1)       # grey body copy stays a lighter tone
            target = ring_new + (text_rgb - ring_new) * k
        if cat == "white_text":
            target = core_old
        before = target
        target = fix_contrast(target, ring_new, thr, prefer=[text_rgb] if cat == "white_text" else [])
        changed = not np.allclose(target, before, atol=0.01)
        if not changed and not (cat == "dark_text" and text_rgb is not None):
            continue
        den = float(np.sum((core_old - ring_old) ** 2))
        if den < 0.02:
            continue
        cov = np.clip(((px_old - ring_old) @ (core_old - ring_old)) / den, 0, 1)
        out = ring_new + (target - ring_new) * cov[:, None]
        sub = canvas_new[ys, xs]
        sub[m, :3] = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
        fixed += changed
    return fixed


def cmd_recolour(a):
    outdir = Path(a.folder)
    mf = json.loads((outdir / "manifest.json").read_text())
    sr = mf["source_ramp"]
    msrc = np.array(sr["main_lab"])
    asrc = np.array(sr["accent_lab"])
    primary, secondary = a.primary or a.main, a.secondary or a.accent
    if not (primary and secondary):
        sys.exit("give --primary and --secondary (brand kit colours)")
    mono = bool(is_mono(msrc, asrc))
    if mono:    # design uses a single colour -> that colour simply becomes the brand primary
        mdst = adst = hex_to_lab(primary)
    else:
        mdst, adst = brand_ramp(primary, secondary)
    text_rgb = hex_to_rgb(a.text) if a.text else None
    on = {"background": not a.no_background, "pictures": not a.no_pictures, "shapes": not a.no_shapes,
          "coloured_text": not a.no_text, "dark_text": False, "white_text": False}

    def tf(e, layer):
        if not e["recolour"] or not on[e["category"]]:
            return layer
        return recolour_rgba(layer, msrc, asrc, mdst, adst, mono=mono)

    canvas_old = compose(outdir, mf)
    canvas_new = compose(outdir, mf, tf)
    fixed = text_pass(outdir, mf, canvas_new, canvas_old, on, text_rgb)
    Image.fromarray(canvas_new, "RGBA").save(a.output)
    print(f"ramp: {lab_to_hex(mdst)} (main) -> {lab_to_hex(adst)} (accent)"
          + (f", text {a.text}" if a.text else "") + f"; {fixed} text element(s) adjusted for contrast")
    print("wrote", a.output)


def cmd_split(a):
    prot = [tuple(int(v) for v in p.split(",")) for p in (a.protect or [])]
    split(a.image, a.output, chroma=a.chroma, pic_entropy=a.picture_entropy, glyphs=a.glyphs,
          protect=prot, main_src=a.main_src, accent_src=a.accent_src, max_hues=a.max_hues)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="split a PNG into element layers")
    s.add_argument("image")
    s.add_argument("-o", "--output", default="elements_out")
    s.add_argument("--protect", action="append", metavar="X,Y,W,H",
                   help="region (e.g. logo placeholder) whose elements are never recoloured; repeatable")
    s.add_argument("--glyphs", action="store_true", help="keep every letter separate instead of grouping into lines")
    s.add_argument("--chroma", type=float, default=5.0, help="Lab chroma above which a pixel counts as coloured")
    s.add_argument("--picture-entropy", type=float, default=0.85, help="lower = more regions treated as photos")
    s.add_argument("--max-hues", type=int, default=3)
    s.add_argument("--main-src", help="force source main colour, e.g. #166534")
    s.add_argument("--accent-src", help="force source accent colour, e.g. #86EFAC")
    s.set_defaults(fn=cmd_split)
    r = sub.add_parser("recolour", help="apply a recolour to a split folder (to test)")
    r.add_argument("folder")
    r.add_argument("--primary", help="brand primary colour, e.g. #1D4ED8")
    r.add_argument("--secondary", help="brand secondary colour, e.g. #93C5FD")
    r.add_argument("--text", help="brand text colour; applied to dark body text (tone hierarchy kept)")
    r.add_argument("--main", help="alias of --primary")
    r.add_argument("--accent", help="alias of --secondary")
    r.add_argument("-o", "--output", default="recoloured.png")
    r.add_argument("--no-background", action="store_true")
    r.add_argument("--no-pictures", action="store_true")
    r.add_argument("--no-shapes", action="store_true")
    r.add_argument("--no-text", action="store_true", help="skip coloured text")
    r.set_defaults(fn=cmd_recolour)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
