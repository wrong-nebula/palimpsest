"""Generate 100 diverse candidate ⛩ (Torii) patches across 1889 Meiji, 1916 Taisho, and 1938 WW2 maps for human Yes/No active learning."""
from __future__ import annotations

import base64
import io
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.signal import fftconvolve

SQ_6676 = [-55200.0, -141000.0, -45200.0, -131000.0]


def lonlat_to_tile_px(lon: float, lat: float, z: int) -> tuple[int, int, float, float]:
    n = float(1 << z)
    x_f = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    y_f = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    tx, ty = int(math.floor(x_f)), int(math.floor(y_f))
    return tx, ty, (x_f - tx) * 256.0, (y_f - ty) * 256.0


def tile_px_to_lonlat(tx: int, ty: int, px: float, py: float, z: int) -> tuple[float, float]:
    n = float(1 << z)
    lon = (tx + px / 256.0) / n * 360.0 - 180.0
    lat_r = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + py / 256.0) / n)))
    return lon, math.degrees(lat_r)


def fetch_mosaic(url_fn, z: int, tx0: int, ty0: int, tx1: int, ty1: int) -> np.ndarray:
    W = (tx1 - tx0 + 1) * 256
    H = (ty1 - ty0 + 1) * 256
    mosaic = np.full((H, W, 3), 245, dtype=np.uint8)
    jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

    def _one(arg):
        tx, ty = arg
        url = url_fn(z, tx, ty)
        for _ in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    im = Image.open(io.BytesIO(r.read())).convert("RGB")
                return tx, ty, np.asarray(im, dtype=np.uint8)
            except Exception:
                pass
        return tx, ty, None

    with ThreadPoolExecutor(max_workers=16) as ex:
        for tx, ty, arr in ex.map(_one, jobs):
            if arr is not None:
                y0 = (ty - ty0) * 256
                x0 = (tx - tx0) * 256
                mosaic[y0 : y0 + 256, x0 : x0 + 256] = arr[:, :, :3]
    return mosaic


def compute_black_ink(mosaic_rgb: np.ndarray) -> np.ndarray:
    rgb = mosaic_rgb.astype(np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    bg = gaussian_filter(lum, sigma=12.0)
    contrast = np.clip(bg - lum, 0.0, 1.0)
    # Strongly reject brown contour ink (R > B) and blue water ink (B > R)
    chroma = np.maximum(np.abs(rgb[..., 0] - rgb[..., 2]), np.abs(rgb[..., 0] - rgb[..., 1]))
    ink = np.clip(contrast - 1.15 * np.clip(chroma - 0.08, 0.0, 0.6), 0.0, 1.0)
    return ink.astype(np.float32)


def make_multiscale_torii_kernels() -> list[tuple[int, np.ndarray]]:
    """Build exact measured Zoom-16 ⛩ templates (11–17 px W x 10–15 px H) with empty-doorway & open-bottom penalties."""
    kernels = []
    for sym_w, sym_h in ((11, 10), (13, 12), (15, 13), (17, 15)):
        ps = 24
        t = np.zeros((ps, ps), dtype=np.float32)
        c = ps // 2
        hw = sym_w // 2
        leg_dx = max(3, int(round(sym_w * 0.29)))
        y_top = c - sym_h // 2
        y_nuki = y_top + 3
        y_bot = y_top + sym_h
        # Kasagi (top overhanging horizontal bar)
        t[y_top : y_top + 2, c - hw : c + hw + 1] = 1.15
        # Nuki (second horizontal bar)
        t[y_nuki : y_nuki + 2, c - hw + 1 : c + hw] = 0.90
        # Two outer vertical pillars (hashira)
        t[y_top + 1 : y_bot, c - leg_dx - 1 : c - leg_dx + 1] = 1.0
        t[y_top + 1 : y_bot, c + leg_dx - 1 : c + leg_dx + 1] = 1.0
        t = gaussian_filter(t, 0.55)
        # Penalize ink inside the doorway (kills 文 X-cross, 8, and solid ■ buildings!)
        if (c + leg_dx - 1) > (c - leg_dx + 1) and y_bot > (y_nuki + 2):
            t[y_nuki + 2 : y_bot, c - leg_dx + 1 : c + leg_dx - 1] -= 0.85
        # Penalize closed bottom baseline (kills rice-paddy ticks ╨ and circles ○/8/0!)
        t[y_bot : min(ps - 1, y_bot + 3), c - leg_dx : c + leg_dx + 1] -= 0.70
        # Penalize ink directly above kasagi (kills tall vertical roads/kanji stems!)
        t[max(1, y_top - 3) : y_top, c - hw + 2 : c + hw - 1] -= 0.55
        t = (t - t.mean()) / (t.std() + 1e-6)
        kernels.append((ps, t))
    return kernels


def score_patch_multiscale(ink: np.ndarray, x: int, y: int, kernels: list[tuple[int, np.ndarray]]) -> tuple[float, int]:
    H, W = ink.shape
    best_s, best_ps = -1.0, 20
    for ps, tmpl in kernels:
        h = ps // 2
        if y < h + 2 or y >= H - h - 2 or x < h + 2 or x >= W - h - 2:
            continue
        crop = ink[y - h : y + h, x - h : x + h]
        if float(crop.max()) < 0.20:
            continue
        # Reject solid dark blocks (hatched buildings) and empty patches
        fill_frac = float((crop > 0.22).mean())
        if fill_frac < 0.06 or fill_frac > 0.52:
            continue
        p = crop - crop.mean()
        ncc = float(np.sum(p * tmpl) / (math.sqrt(float(np.sum(p * p)) * float(np.sum(tmpl * tmpl))) + 1e-6))
        if ncc > best_s:
            best_s = ncc
            best_ps = ps
    return best_s, best_ps


def png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    cat = json.loads(Path("modern_gsi_osm_catalog.json").read_text())
    to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)
    to_6676 = Transformer.from_crs(4326, 6676, always_xy=True)

    z = 16
    lon0, lat0 = to_wgs.transform(SQ_6676[0], SQ_6676[1])
    lon1, lat1 = to_wgs.transform(SQ_6676[2], SQ_6676[3])
    tx0, ty1, _, _ = lonlat_to_tile_px(lon0, lat0, z)
    tx1, ty0, _, _ = lonlat_to_tile_px(lon1, lat1, z)

    def xy6676_to_px(x6: float, y6: float) -> tuple[int, int]:
        lo, la = to_wgs.transform(x6, y6)
        tx, ty, px, py = lonlat_to_tile_px(lo, la, z)
        return int(round((tx - tx0) * 256 + px)), int(round((ty - ty0) * 256 + py))

    def px_to_xy6676(px_m: float, py_m: float) -> tuple[float, float, float, float]:
        tx = tx0 + int(px_m // 256)
        ty = ty0 + int(py_m // 256)
        lo, la = tile_px_to_lonlat(tx, ty, px_m % 256, py_m % 256, z)
        x6, y6 = to_6676.transform(lo, la)
        return x6, y6, lo, la

    shrines_in = [s for s in cat["shrines"] if s["in_100km2"]]
    shrine_pts = [(s, *xy6676_to_px(s["x"], s["y"])) for s in shrines_in]

    epochs = [
        ("01", "1938–50 WWII (1:50k)"),
        ("00", "1916–18 Taishō (1:50k)"),
        ("2man", "1889–90 Meiji (1:20k)"),
    ]
    mosaics = {}
    inks = {}
    for ep_code, ep_label in epochs:
        print(f"Fetching {ep_code} ({ep_label})...", flush=True)
        mos = fetch_mosaic(
            lambda zz, x, y, c=ep_code: f"https://ktgis.net/kjmapw/kjtilemap/hamamatsu/{c}/{zz}/{x}/{(1 << zz) - y - 1}.png",
            z, tx0, ty0, tx1, ty1,
        )
        mosaics[ep_code] = mos
        inks[ep_code] = compute_black_ink(mos)

    print("Fetching modern GSI std mosaic...", flush=True)
    mod_std = fetch_mosaic(
        lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{zz}/{x}/{y}.png",
        z, tx0, ty0, tx1, ty1,
    )

    kernels = make_multiscale_torii_kernels()

    # Precompute fast FFT zero-mean NCC maps across all 3 epochs (<3s total!)
    pool_near = []
    pool_wild = []
    for ep_code, ep_label in epochs:
        ink = inks[ep_code]
        H, W = ink.shape
        mean_map = uniform_filter(ink, size=24)
        sq_map = uniform_filter(ink * ink, size=24)
        std_map = np.sqrt(np.maximum(sq_map - mean_map * mean_map, 1e-6)) * 24.0
        best_ncc = np.full((H, W), -1.0, dtype=np.float32)
        for ps, tmpl in kernels:
            num = fftconvolve(ink, tmpl[::-1, ::-1], mode="same")
            ncc_map = num / (std_map * math.sqrt(float(np.sum(tmpl * tmpl))) + 1e-5)
            best_ncc = np.maximum(best_ncc, ncc_map.astype(np.float32))

        # Pool A: Best match within 38 px (~74 m, measured cartographic displacement!) of extant shrines
        for s_rec, sx, sy in shrine_pts:
            r0, r1 = max(24, sy - 38), min(H - 24, sy + 38)
            c0, c1 = max(24, sx - 38), min(W - 24, sx + 38)
            if r1 <= r0 or c1 <= c0:
                continue
            sub = best_ncc[r0:r1, c0:c1]
            idx_max = int(np.argmax(sub))
            dy, dx = divmod(idx_max, sub.shape[1])
            px, py = c0 + dx, r0 + dy
            sc, bps = score_patch_multiscale(ink, px, py, kernels)
            if sc >= 0.34:
                pool_near.append({
                    "bucket": "near_known_shrine",
                    "epoch": ep_code,
                    "epoch_label": ep_label,
                    "px": px,
                    "py": py,
                    "scale_px": bps,
                    "raw_score": round(sc, 4),
                    "hint_name": s_rec.get("name", ""),
                })

        # Pool B: Wild candidates > 70 px (~135 m) from ALL modern shrines across the 100 km^2 mosaic
        peaks = (best_ncc == maximum_filter(best_ncc, size=15)) & (best_ncc >= 0.34) & (ink >= 0.16)
        peaks[:30, :] = False; peaks[H - 30 :, :] = False
        peaks[:, :30] = False; peaks[:, W - 30 :] = False
        ys, xs = np.where(peaks)
        print(f"Scoring {len(xs)} FFT-filtered wild peaks in {ep_code}...", flush=True)
        ep_cands = []
        for py, px in zip(ys.tolist(), xs.tolist()):
            if any((px - sx) ** 2 + (py - sy) ** 2 <= 70 ** 2 for _, sx, sy in shrine_pts):
                continue
            sc, bps = score_patch_multiscale(ink, px, py, kernels)
            if sc >= 0.36:
                ep_cands.append({
                    "bucket": "unmapped_wild_candidate",
                    "epoch": ep_code,
                    "epoch_label": ep_label,
                    "px": px,
                    "py": py,
                    "scale_px": bps,
                    "raw_score": round(sc, 4),
                    "hint_name": "",
                })
        ep_cands.sort(key=lambda d: -d["raw_score"])
        kept_ep = []
        for c in ep_cands:
            if any(math.hypot(c["px"] - k["px"], c["py"] - k["py"]) < 32 for k in kept_ep):
                continue
            kept_ep.append(c)
            if len(kept_ep) >= 25:
                break
        pool_wild.extend(kept_ep)

    # Deduplicate near-shrine pool across nearby pixels / pick diverse top 48 across all 3 epochs
    pool_near.sort(key=lambda d: -d["raw_score"])
    selected_near = []
    for cand in pool_near:
        if any(cand["epoch"] == k["epoch"] and math.hypot(cand["px"] - k["px"], cand["py"] - k["py"]) < 28 for k in selected_near):
            continue
        if sum(1 for k in selected_near if math.hypot(cand["px"] - k["px"], cand["py"] - k["py"]) < 24) >= 2:
            continue
        selected_near.append(cand)
        if len(selected_near) >= 48:
            break

    pool_wild.sort(key=lambda d: -d["raw_score"])
    selected_wild = []
    for cand in pool_wild:
        if sum(1 for k in selected_wild if math.hypot(cand["px"] - k["px"], cand["py"] - k["py"]) < 24) >= 1:
            continue
        selected_wild.append(cand)
        if len(selected_wild) >= (100 - len(selected_near)):
            break

    all_100 = selected_near + selected_wild
    # Deterministic shuffle so known-near and wild-unmapped are interleaved cleanly (blind to bucket!)
    rng = np.random.default_rng(20261125)
    order = rng.permutation(len(all_100)).tolist()
    all_100 = [all_100[i] for i in order]

    cards = []
    for idx, c in enumerate(all_100, start=1):
        mos = mosaics[c["epoch"]]
        H, W, _ = mos.shape
        px, py = c["px"], c["py"]
        x6, y6, lo, la = px_to_xy6676(px, py)

        # 1. Crisp close-up glyph crop (44x44 -> upscaled 3x nearest-neighbor to 132x132 with subtle corner ticks ONLY)
        g_half = 22
        glyph_rgb = mos[max(0, py - g_half) : min(H, py + g_half), max(0, px - g_half) : min(W, px + g_half)]
        im_glyph = Image.fromarray(glyph_rgb).resize((132, 132), Image.Resampling.NEAREST)
        dg = ImageDraw.Draw(im_glyph)
        # Tiny corner ticks outside center so symbol is 100% unobstructed
        dg.line((66, 0, 66, 12), fill=(235, 45, 45), width=2)
        dg.line((66, 120, 66, 132), fill=(235, 45, 45), width=2)
        dg.line((0, 66, 12, 66), fill=(235, 45, 45), width=2)
        dg.line((120, 66, 132, 66), fill=(235, 45, 45), width=2)

        # 2. Wider historical map context (136x136 px) with non-occluding outer ring (r=22 px)
        c_half = 68
        ctx_rgb = mos[max(0, py - c_half) : min(H, py + c_half), max(0, px - c_half) : min(W, px + c_half)]
        im_ctx = Image.fromarray(ctx_rgb)
        dc = ImageDraw.Draw(im_ctx)
        dc.ellipse((c_half - 22, c_half - 22, c_half + 22, c_half + 22), outline=(235, 40, 40), width=2)

        # 3. Modern GSI std context (136x136 px)
        mod_rgb = mod_std[max(0, py - c_half) : min(H, py + c_half), max(0, px - c_half) : min(W, px + c_half)]
        im_mod = Image.fromarray(mod_rgb)
        dm = ImageDraw.Draw(im_mod)
        dm.ellipse((c_half - 22, c_half - 22, c_half + 22, c_half + 22), outline=(30, 120, 240), width=2)

        cards.append({
            "id": idx,
            "code": f"T{idx:03d}",
            "epoch": c["epoch"],
            "epoch_label": c["epoch_label"],
            "bucket": c["bucket"],
            "px": px,
            "py": py,
            "scale_px": c["scale_px"],
            "raw_score": c["raw_score"],
            "x_6676": round(x6, 1),
            "y_6676": round(y6, 1),
            "lon": round(lo, 6),
            "lat": round(la, 6),
            "glyph_b64": png_b64(im_glyph),
            "ctx_b64": png_b64(im_ctx),
            "mod_b64": png_b64(im_mod),
        })

    out_json = {"count": len(cards), "zoom": z, "tx0": tx0, "ty0": ty0, "tx1": tx1, "ty1": ty1, "candidates": cards}
    Path("torii_100_candidates.json").write_text(json.dumps(out_json, ensure_ascii=False))
    print(f"Saved torii_100_candidates.json ({len(cards)} candidates, near={len(selected_near)}, wild={len(selected_wild)})!", flush=True)


if __name__ == "__main__":
    main()
