"""Colab worker: Generate Round-3 Multi-Symbol & Multi-Region Active-Learning Batch (`V301`..`V520`, 220 fresh items) in ~15s!

Uses ALL 237 Round-1 + Round-2 human ground-truth votes (`61` ⛩, `30` 卍, `13` 文, `133` N) directly from embedded `ctx_b64` crops
(zero redundant R1 tile downloads!), scans 8 diverse Japanese historical regions, and fetches modern GSI 2026 + Aerial Ortho crops
ONLY for the 220 selected candidates across 24 threads!
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import requests
from scipy.ndimage import maximum_filter, sobel

from colab_make_round2_multiregion import fft_ncc_20, make_extra_symbol_templates
from colab_make_torii_100 import compute_black_ink, fetch_mosaic, lonlat_to_tile_px, make_multiscale_torii_kernels, tile_px_to_lonlat
from colab_train_from_votes import extract_torii_features, norm_patch, parse_vote_string
from colab_train_round2_multisymbol import extract_generic_glyph_features, fit_3model_ensemble, parse_r2_votes, passes_strict_torii_anatomy


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


_TILE_MEM: dict[str, np.ndarray] = {}


def fetch_single_tile(url: str) -> np.ndarray:
    if url in _TILE_MEM:
        return _TILE_MEM[url]
    try:
        r = requests.get(url, headers={"User-Agent": "PalimpsestResearch/1.0"}, timeout=(4, 9))
        if r.status_code == 200 and r.content:
            arr = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
            _TILE_MEM[url] = arr
            return arr
    except Exception:
        pass
    blank = np.full((256, 256, 3), 242, dtype=np.uint8)
    _TILE_MEM[url] = blank
    return blank


def crop_modern_pair(lon: float, lat: float, half_px: int = 68) -> tuple[str, str]:
    tx, ty, px, py = lonlat_to_tile_px(lon, lat, 16)
    cx, cy = 256 + int(round(px)), 256 + int(round(py))
    c_std = np.full((768, 768, 3), 242, dtype=np.uint8)
    c_ort = np.full((768, 768, 3), 242, dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            xx, yy = tx + dx, ty + dy
            c_std[(dy + 1) * 256 : (dy + 2) * 256, (dx + 1) * 256 : (dx + 2) * 256] = fetch_single_tile(
                f"https://cyberjapandata.gsi.go.jp/xyz/std/16/{xx}/{yy}.png"
            )
            c_ort[(dy + 1) * 256 : (dy + 2) * 256, (dx + 1) * 256 : (dx + 2) * 256] = fetch_single_tile(
                f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/16/{xx}/{yy}.jpg"
            )
    im_mod = Image.fromarray(c_std[cy - half_px : cy + half_px, cx - half_px : cx + half_px])
    ImageDraw.Draw(im_mod).ellipse((half_px - 22, half_px - 22, half_px + 22, half_px + 22), outline=(30, 120, 240), width=2)

    im_ort = Image.fromarray(c_ort[cy - half_px : cy + half_px, cx - half_px : cx + half_px])
    ImageDraw.Draw(im_ort).ellipse((half_px - 22, half_px - 22, half_px + 22, half_px + 22), outline=(52, 211, 153), width=2)
    obuf = io.BytesIO()
    im_ort.save(obuf, format="JPEG", quality=78, optimize=True)
    return png_b64(im_mod), "data:image/jpeg;base64," + base64.b64encode(obuf.getvalue()).decode("ascii")


def make_hist_crops(c_meta: dict, mos: np.ndarray) -> dict:
    H, W, _ = mos.shape
    px, py = c_meta["px"], c_meta["py"]
    g_half = 22
    glyph_rgb = mos[max(0, py - g_half) : min(H, py + g_half), max(0, px - g_half) : min(W, px + g_half)]
    im_glyph = Image.fromarray(glyph_rgb).resize((132, 132), Image.Resampling.NEAREST)
    dg = ImageDraw.Draw(im_glyph)
    for seg in ((66, 0, 66, 12), (66, 120, 66, 132), (0, 66, 12, 66), (120, 66, 132, 66)):
        dg.line(seg, fill=(235, 45, 45), width=2)

    c_half = 68
    ctx_rgb = mos[max(0, py - c_half) : min(H, py + c_half), max(0, px - c_half) : min(W, px + c_half)]
    im_ctx = Image.fromarray(ctx_rgb)
    ImageDraw.Draw(im_ctx).ellipse((c_half - 22, c_half - 22, c_half + 22, c_half + 22), outline=(235, 40, 40), width=2)

    out = dict(c_meta)
    out["glyph_b64"] = png_b64(im_glyph)
    out["ctx_b64"] = png_b64(im_ctx)
    return out


def decode_ctx_card(b64_uri: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray]:
    raw = base64.b64decode(b64_uri.split(",", 1)[1])
    im = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    ink = compute_black_ink(im)
    gx, gy = sobel(ink, axis=1), sobel(ink, axis=0)
    ch, cw = ink.shape[0] // 2, ink.shape[1] // 2
    p20 = norm_patch(ink[ch - 10 : ch + 10, cw - 10 : cw + 10])
    return im, ink, gx, gy, cw, ch, p20


def main() -> None:
    print("Loading R1 (100) + R2 (140) human ground-truth crops from memory...", flush=True)
    r1_votes = parse_vote_string(Path("torii_votes_input.txt").read_text())
    r1_cands = json.loads(Path("torii_100_candidates.json").read_text())["candidates"]
    r2_votes = parse_r2_votes(Path("symbol_r2_votes_input.txt").read_text())
    r2_cands = json.loads(Path("symbol_r2_candidates.json").read_text())["candidates"]

    already_voted_ll = [(float(c["lat"]), float(c["lon"])) for c in r1_cands] + [(float(c["lat"]), float(c["lon"])) for c in r2_cands]

    synth_kernels = make_multiscale_torii_kernels()
    extra_tmpls = make_extra_symbol_templates()

    yes_2man_24, yes_50k_24, no_all_24 = [], [], []
    yes_2man_20, yes_50k_20, no_all_20 = [], [], []
    stamps_M_pos, stamps_M_neg = [], []
    stamps_B_pos, stamps_B_neg = [], []
    r1_dec, r2_dec = [], []

    for c in r1_cands:
        v = r1_votes.get(c["code"])
        if v not in ("Y", "N"):
            continue
        im, ink, gx, gy, cw, ch, p20 = decode_ctx_card(c["ctx_b64"])
        p24 = norm_patch(ink[ch - 12 : ch + 12, cw - 12 : cw + 12])
        r1_dec.append((c, v, im, ink, gx, gy, cw, ch))
        if v == "Y":
            (yes_2man_24 if c["epoch"] == "2man" else yes_50k_24).append(p24)
            (yes_2man_20 if c["epoch"] == "2man" else yes_50k_20).append(p20)
        else:
            no_all_24.append(p24)
            no_all_20.append(p20)
        stamps_M_neg.append(p20)
        stamps_B_neg.append(p20)

    for rc in r2_cands:
        v = r2_votes.get(rc["code"])
        if not v or v == "U":
            continue
        im, ink, gx, gy, cw, ch, p20 = decode_ctx_card(rc["ctx_b64"])
        p24 = norm_patch(ink[ch - 12 : ch + 12, cw - 12 : cw + 12])
        r2_dec.append((rc, v, im, ink, gx, gy, cw, ch))
        if v == "T":
            (yes_2man_24 if rc["epoch"] == "2man" else yes_50k_24).append(p24)
            (yes_2man_20 if rc["epoch"] == "2man" else yes_50k_20).append(p20)
        else:
            no_all_24.append(p24)
            no_all_20.append(p20)
        (stamps_M_pos if v == "M" else stamps_M_neg).append(p20)
        (stamps_B_pos if v == "B" else stamps_B_neg).append(p20)

    emp_2m = norm_patch(np.mean(yes_2man_24, axis=0))
    emp_50 = norm_patch(np.mean(yes_50k_24, axis=0))
    no_mean = np.mean(no_all_24, axis=0)
    bank = {
        "yes_2man": np.asarray(yes_2man_20, dtype=np.float32),
        "yes_50k": np.asarray(yes_50k_20, dtype=np.float32),
        "no_all": np.asarray(no_all_20, dtype=np.float32),
        "emp_2man": emp_2m,
        "emp_50k": emp_50,
        "fisher_2man": norm_patch(emp_2m - 0.65 * norm_patch(no_mean)),
        "fisher_50k": norm_patch(emp_50 - 0.65 * norm_patch(no_mean)),
    }
    bank_M_pos, bank_M_neg = np.asarray(stamps_M_pos, np.float32), np.asarray(stamps_M_neg, np.float32)
    bank_B_pos, bank_B_neg = np.asarray(stamps_B_pos, np.float32), np.asarray(stamps_B_neg, np.float32)

    X_tb, y_tb, X_ta, y_ta = [], [], [], []
    for c, v, im, ink, gx, gy, cw, ch in r1_dec:
        lbl = 1 if v == "Y" else 0
        X_tb.append(extract_torii_features(c["epoch"], ink, im, gx, gy, cw, ch, synth_kernels, bank, exclude_self_px=(cw, ch)))
        y_tb.append(lbl)
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lbl == 1 else ((0, 0),)):
            X_ta.append(extract_torii_features(c["epoch"], ink, im, gx, gy, cw + dx, ch + dy, synth_kernels, bank, exclude_self_px=(cw, ch)))
            y_ta.append(lbl)
    for rc, v, im, ink, gx, gy, cw, ch in r2_dec:
        lbl = 1 if v == "T" else 0
        X_tb.append(extract_torii_features(rc["epoch"], ink, im, gx, gy, cw, ch, synth_kernels, bank, exclude_self_px=(cw, ch)))
        y_tb.append(lbl)
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lbl == 1 else ((0, 0),)):
            X_ta.append(extract_torii_features(rc["epoch"], ink, im, gx, gy, cw + dx, ch + dy, synth_kernels, bank, exclude_self_px=(cw, ch)))
            y_ta.append(lbl)
    pred_torii, _ = fit_3model_ensemble(np.asarray(X_tb, np.float32), np.asarray(y_tb, np.int32), np.asarray(X_ta, np.float32), np.asarray(y_ta, np.int32), "R3-TORII")

    manji_tmpl = extra_tmpls["manji"]
    manji_mir = manji_tmpl[:, ::-1]
    bun_tmpl = extra_tmpls["bun"]
    mine_tmpl = extra_tmpls["mine"]

    X_mb, y_mb, X_ma, y_ma = [], [], [], []
    X_bb, y_bb, X_ba, y_ba = [], [], [], []
    for rc, v, im, ink, _, _, cw, ch in r2_dec:
        lm, lb = (1 if v == "M" else 0), (1 if v == "B" else 0)
        X_mb.append(extract_generic_glyph_features(ink, im, cw, ch, manji_tmpl, manji_mir, bank_M_pos, bank_M_neg, mask_self=True))
        y_mb.append(lm)
        X_bb.append(extract_generic_glyph_features(ink, im, cw, ch, bun_tmpl, manji_tmpl, bank_B_pos, bank_B_neg, mask_self=True))
        y_bb.append(lb)
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lm == 1 else ((0, 0),)):
            X_ma.append(extract_generic_glyph_features(ink, im, cw + dx, ch + dy, manji_tmpl, manji_mir, bank_M_pos, bank_M_neg, mask_self=True))
            y_ma.append(lm)
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lb == 1 else ((0, 0),)):
            X_ba.append(extract_generic_glyph_features(ink, im, cw + dx, ch + dy, bun_tmpl, manji_tmpl, bank_B_pos, bank_B_neg, mask_self=True))
            y_ba.append(lb)
    pred_manji, _ = fit_3model_ensemble(np.asarray(X_mb, np.float32), np.asarray(y_mb, np.int32), np.asarray(X_ma, np.float32), np.asarray(y_ma, np.int32), "R3-MANJI")
    pred_bun, _ = fit_3model_ensemble(np.asarray(X_bb, np.float32), np.asarray(y_bb, np.int32), np.asarray(X_ba, np.float32), np.asarray(y_ba, np.int32), "R3-BUN")

    mod_sacred_ll, mod_schools_ll = [], []
    cat = json.loads(Path("modern_gsi_osm_catalog.json").read_text())
    from pyproj import Transformer
    to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)
    for s in cat.get("shrines", []) + cat.get("temples", []):
        lo, la = to_wgs.transform(s["x"], s["y"])
        mod_sacred_ll.append((la, lo))
    for sc in cat.get("schools", []):
        lo, la = to_wgs.transform(sc["x"], sc["y"])
        mod_schools_ll.append((la, lo))

    windows = [
        {"folder": "hamamatsu", "short": "Shizuoka-100km2", "label": "Shizuoka 100km2 LiDAR Square", "epochs": [("2man", "1889 Meiji"), ("00", "1916 Taisho"), ("01", "1938 WW2")], "lat_c": 34.77, "lon_c": 137.95, "half_tiles": 4},
        {"folder": "hamamatsu", "short": "Shizuoka-Haruno", "label": "Shizuoka Mori/Haruno Mtns", "epochs": [("00", "1916 Taisho"), ("01", "1938 WW2")], "lat_c": 34.84, "lon_c": 137.94, "half_tiles": 3},
        {"folder": "ina", "short": "Nagano-Ina", "label": "Nagano Ina Valley & Foothills", "epochs": [("00", "1910 Meiji/Taisho"), ("01", "1930 Showa")], "lat_c": 35.67, "lon_c": 137.93, "half_tiles": 3},
        {"folder": "omi", "short": "Shiga-Omi", "label": "Shiga Taga / Hikone Foothills", "epochs": [("2man", "1892 Meiji 1:20k"), ("01", "1932 Showa")], "lat_c": 35.24, "lon_c": 136.28, "half_tiles": 3},
        {"folder": "omuta", "short": "Miike-Coal", "label": "Omuta / Miike Coal Basin (三池炭田)", "epochs": [("00", "1900 Meiji"), ("01", "1931 Showa")], "lat_c": 33.02, "lon_c": 130.46, "half_tiles": 3},
        {"folder": "toyo", "short": "Besshi-Mine", "label": "Niihama / Besshi Copper Mtns (別子銅山)", "epochs": [("00", "1902 Meiji"), ("01", "1935 Showa")], "lat_c": 33.91, "lon_c": 133.29, "half_tiles": 3},
        {"folder": "tokyo50", "short": "Hanno-Chichibu", "label": "Saitama Hanno / Koma Foothills", "epochs": [("00", "1921 Taisho"), ("01", "1944 WW2")], "lat_c": 35.88, "lon_c": 139.29, "half_tiles": 3},
        {"folder": "keihansin", "short": "Nara-Ikoma", "label": "Nara / Ikoma Ancient Hills", "epochs": [("2man", "1889 Meiji 1:20k"), ("01", "1937 Showa")], "lat_c": 34.69, "lon_c": 135.75, "half_tiles": 3},
    ]

    z = 16
    pools = {"torii": [], "manji": [], "bun": [], "mine": []}
    seen_ll = list(already_voted_ll)

    def is_fresh(la: float, lo: float, min_dist_m: float = 70.0) -> bool:
        return all(haversine_m(la, lo, sla, slo) > min_dist_m for sla, slo in seen_ll)

    for win in windows:
        tx_c, ty_c, *_ = lonlat_to_tile_px(win["lon_c"], win["lat_c"], z)
        ht = win["half_tiles"]
        tx0, tx1, ty0, ty1 = tx_c - ht, tx_c + ht, ty_c - ht, ty_c + ht
        print(f"Scanning {win['label']} ({tx1-tx0+1}x{ty1-ty0+1} tiles)...", flush=True)

        for ep_code, ep_lbl in win["epochs"]:
            mos = fetch_mosaic(
                lambda zz, x, y, fd=win["folder"], c=ep_code: f"https://ktgis.net/kjmapw/kjtilemap/{fd}/{c}/{zz}/{x}/{(1 << zz) - y - 1}.png",
                z, tx0, ty0, tx1, ty1,
            )
            if float((mos > 242).mean()) > 0.91:
                continue
            ink = compute_black_ink(mos)
            gx, gy = sobel(ink, axis=1), sobel(ink, axis=0)
            H, W = ink.shape

            def px_to_ll(px_m: int, py_m: int) -> tuple[float, float]:
                lo, la = tile_px_to_lonlat(tx0, ty0, px_m, py_m, z)
                return la, lo

            # 1. TORII (⛩)
            emp_k = bank["emp_2man"][2:22, 2:22] if ep_code == "2man" else bank["emp_50k"][2:22, 2:22]
            ncc_t = np.maximum(fft_ncc_20(ink, emp_k), fft_ncc_20(ink, bank["fisher_50k"][2:22, 2:22]))
            pk_t = (ncc_t == maximum_filter(ncc_t, size=16)) & (ncc_t >= 0.30) & (ink >= 0.14)
            pk_t[:72, :] = False; pk_t[H - 72 :, :] = False; pk_t[:, :72] = False; pk_t[:, W - 72 :] = False
            tys, txs = np.where(pk_t)
            anat_xy = [(int(x), int(y)) for y, x in zip(tys.tolist(), txs.tolist()) if passes_strict_torii_anatomy(ink, mos, int(x), int(y))[0]]
            if anat_xy:
                ft_t = np.asarray([extract_torii_features(ep_code, ink, mos, gx, gy, x, y, synth_kernels, bank) for x, y in anat_xy], np.float32)
                pr_t = pred_torii(ft_t)
                for idx in np.argsort(-pr_t)[:35]:
                    pr = float(pr_t[idx])
                    if pr < 0.34:
                        break
                    x, y = anat_xy[int(idx)]
                    la, lo = px_to_ll(x, y)
                    if not is_fresh(la, lo):
                        continue
                    is_van = win["folder"] == "hamamatsu" and all(haversine_m(la, lo, mla, mlo) > 160.0 for mla, mlo in mod_sacred_ll)
                    bucket = "Vanished-Shizuoka" if is_van else ("Uncertainty-Boundary" if pr < 0.62 else "High-Conf-MultiReg")
                    seen_ll.append((la, lo))
                    pools["torii"].append((pr + (0.35 if is_van else 0.0), make_hist_crops({
                        "target_kind": "torii", "region_folder": win["folder"], "region_short": win["short"],
                        "region_label": win["label"], "epoch": ep_code, "epoch_label": ep_lbl,
                        "px": x, "py": y, "lon": round(lo, 6), "lat": round(la, 6),
                        "score": round(pr, 4), "bucket_note": bucket,
                    }, mos)))

            # 2. MANJI (卍)
            ncc_m = np.maximum(fft_ncc_20(ink, manji_tmpl), fft_ncc_20(ink, manji_mir))
            for st in bank_M_pos[:5]:
                ncc_m = np.maximum(ncc_m, fft_ncc_20(ink, st))
            pk_m = (ncc_m == maximum_filter(ncc_m, size=18)) & (ncc_m >= 0.42) & (ink >= 0.16)
            pk_m[:72, :] = False; pk_m[H - 72 :, :] = False; pk_m[:, :72] = False; pk_m[:, W - 72 :] = False
            mys, mxs = np.where(pk_m)
            if len(mxs) > 0:
                order_m = np.argsort(-ncc_m[mys, mxs])[:75]
                xy_m = [(int(mxs[i]), int(mys[i])) for i in order_m]
                ft_m = np.asarray([extract_generic_glyph_features(ink, mos, x, y, manji_tmpl, manji_mir, bank_M_pos, bank_M_neg) for x, y in xy_m], np.float32)
                pr_m = pred_manji(ft_m)
                for idx in np.argsort(-pr_m)[:25]:
                    pr = float(pr_m[idx])
                    if pr < 0.42:
                        break
                    x, y = xy_m[int(idx)]
                    la, lo = px_to_ll(x, y)
                    if not is_fresh(la, lo):
                        continue
                    is_van = win["folder"] == "hamamatsu" and all(haversine_m(la, lo, mla, mlo) > 160.0 for mla, mlo in mod_sacred_ll)
                    bucket = "Vanished-Temple" if is_van else ("Active-Boundary" if pr < 0.68 else "High-Conf-Temple")
                    seen_ll.append((la, lo))
                    pools["manji"].append((pr + (0.30 if is_van else 0.0), make_hist_crops({
                        "target_kind": "manji", "region_folder": win["folder"], "region_short": win["short"],
                        "region_label": win["label"], "epoch": ep_code, "epoch_label": ep_lbl,
                        "px": x, "py": y, "lon": round(lo, 6), "lat": round(la, 6),
                        "score": round(pr, 4), "bucket_note": bucket,
                    }, mos)))

            # 3. SCHOOL (文)
            ncc_b = fft_ncc_20(ink, bun_tmpl)
            for st in bank_B_pos[:5]:
                ncc_b = np.maximum(ncc_b, fft_ncc_20(ink, st))
            pk_b = (ncc_b == maximum_filter(ncc_b, size=18)) & (ncc_b >= 0.40) & (ink >= 0.16)
            pk_b[:72, :] = False; pk_b[H - 72 :, :] = False; pk_b[:, :72] = False; pk_b[:, W - 72 :] = False
            bys, bxs = np.where(pk_b)
            if len(bxs) > 0:
                order_b = np.argsort(-ncc_b[bys, bxs])[:75]
                xy_b = [(int(bxs[i]), int(bys[i])) for i in order_b]
                ft_b = np.asarray([extract_generic_glyph_features(ink, mos, x, y, bun_tmpl, manji_tmpl, bank_B_pos, bank_B_neg) for x, y in xy_b], np.float32)
                pr_b = pred_bun(ft_b)
                for idx in np.argsort(-pr_b)[:25]:
                    pr = float(pr_b[idx])
                    if pr < 0.36:
                        break
                    x, y = xy_b[int(idx)]
                    la, lo = px_to_ll(x, y)
                    if not is_fresh(la, lo):
                        continue
                    is_van = win["folder"] == "hamamatsu" and all(haversine_m(la, lo, mla, mlo) > 185.0 for mla, mlo in mod_schools_ll)
                    bucket = "Closed-School(廃校)" if is_van else ("Active-Boundary" if pr < 0.65 else "High-Conf-School")
                    seen_ll.append((la, lo))
                    pools["bun"].append((pr + (0.30 if is_van else 0.0), make_hist_crops({
                        "target_kind": "bun", "region_folder": win["folder"], "region_short": win["short"],
                        "region_label": win["label"], "epoch": ep_code, "epoch_label": ep_lbl,
                        "px": x, "py": y, "lon": round(lo, 6), "lat": round(la, 6),
                        "score": round(pr, 4), "bucket_note": bucket,
                    }, mos)))

            # 4. MINE / QUARRY (⛏)
            if win["folder"] in ("omuta", "toyo", "hamamatsu", "tokyo50", "ina"):
                ncc_k = fft_ncc_20(ink, mine_tmpl)
                pk_k = (ncc_k == maximum_filter(ncc_k, size=20)) & (ncc_k >= 0.36) & (ink >= 0.16)
                pk_k[:72, :] = False; pk_k[H - 72 :, :] = False; pk_k[:, :72] = False; pk_k[:, W - 72 :] = False
                kys, kxs = np.where(pk_k)
                for idx in np.argsort(-ncc_k[kys, kxs])[:15]:
                    x, y = int(kxs[idx]), int(kys[idx])
                    sc = float(ncc_k[y, x])
                    ring = float(np.concatenate([ink[y - 11 : y - 9, x - 11 : x + 11].ravel(), ink[y + 9 : y + 11, x - 11 : x + 11].ravel()]).mean())
                    if ring > 0.24:
                        continue
                    la, lo = px_to_ll(x, y)
                    if not is_fresh(la, lo):
                        continue
                    bonus = 0.15 if win["folder"] in ("omuta", "toyo") else 0.0
                    seen_ll.append((la, lo))
                    pools["mine"].append((sc + bonus, make_hist_crops({
                        "target_kind": "mine", "region_folder": win["folder"], "region_short": win["short"],
                        "region_label": win["label"], "epoch": ep_code, "epoch_label": ep_lbl,
                        "px": x, "py": y, "lon": round(lo, 6), "lat": round(la, 6),
                        "score": round(sc, 4), "bucket_note": "Mine-Candidate(⛏)",
                    }, mos)))

    quotas = {"torii": 75, "manji": 55, "bun": 55, "mine": 35}
    selected = []
    for k, q in quotas.items():
        arr = sorted(pools[k], key=lambda t: -t[0])
        by_reg: dict[str, list[dict]] = {}
        for _, card in arr:
            by_reg.setdefault(card["region_short"], []).append(card)
        picked_k = []
        round_idx = 0
        while len(picked_k) < q:
            added_any = False
            for r_short in list(by_reg.keys()):
                if round_idx < len(by_reg[r_short]) and len(picked_k) < q:
                    picked_k.append(by_reg[r_short][round_idx])
                    added_any = True
            if not added_any:
                break
            round_idx += 1
        selected.extend(picked_k)

    print(f"Fetching modern GSI + Ortho crops for {len(selected)} selected R3 candidates across 24 threads...", flush=True)

    def attach_mod(i_card: tuple[int, dict]) -> dict:
        i, c = i_card
        c["code"] = f"V{301 + i:03d}"
        mb, ob = crop_modern_pair(c["lon"], c["lat"])
        c["mod_b64"] = mb
        c["ort_b64"] = ob
        return c

    with ThreadPoolExecutor(max_workers=24) as ex:
        selected = list(ex.map(attach_mod, enumerate(selected)))

    out_obj = {"round": "R3", "count": len(selected), "candidates": selected}
    Path("symbol_r3_candidates.json").write_text(json.dumps(out_obj, ensure_ascii=False))
    counts = {k: sum(1 for c in selected if c["target_kind"] == k) for k in quotas}
    print(f"ROUND3_DONE: generated {len(selected)} fresh candidates -> {counts}", flush=True)


if __name__ == "__main__":
    main()
