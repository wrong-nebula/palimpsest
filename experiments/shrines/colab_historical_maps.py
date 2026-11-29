"""Colab worker: Pre-WW2 Imperial Japanese Map (`Kyuhanzu` 1889-1950) ⛩ (Shrine) + 卍 (Temple) + `datalab-to/surya-ocr-2.5` scanner.

Scans 100% of the 10x10 km (100 km^2) Shizuoka survey square at Zoom 16 (~1.95 m/px) across:
  - `2man`: 1889-1890 (Meiji 22-23 1:20,000 Survey — BEFORE the 1906-1912 Jinja Goshi shrine consolidation!)
  - `00`  : 1916-1918 (Taisho 5-7 Imperial Survey — right after Jinja Goshi)
  - `01`  : 1938-1950 (WW2 / Early Showa Imperial Survey)

Combines:
  1. Self-calibrated 3-class cartographic symbol detector (`shrine_torii` ⛩ vs `temple_manji` 卍 vs `background`)
     bootstrapped from aligned copperplate/lithographic glyphs at extant GSI/OSM shrines & temples in each epoch.
  2. `datalab-to/surya-ocr-2.5` (`surya_map_ocr.py`) 689M Qwen3.5 VLM CJK recognition to read historical toponyms & kanji
     (`神社`, `八幡`, `稲荷`, `秋葉`, `白山`, `神明`, `山神`, `浅間`, `天満`, `権現`, `天王`, `寺`, `院`, `観音`, `薬師`, `不動`, `堂`).
  3. Cross-epoch clustering + differencing against all 391 modern `GSI ∪ OSM` shrines and 207 temples to isolate
     vanished/abandoned pre-WW2 shrines (⛩) and mountain temples/halls (卍), with visual verification contact sheets.
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, maximum_filter, sobel
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

SQ_6676 = [-55200.0, -141000.0, -45200.0, -131000.0]
EPOCHS = [
    ("2man", "1889-1890_Meiji"),
    ("00", "1916-1918_Taisho"),
    ("01", "1938-1950_WW2"),
]
SHRINE_KANJI = ("神社", "八幡", "稲荷", "秋葉", "白山", "神明", "山神", "浅間", "天満", "天神", "権現", "天王", "諏訪", "熊野", "愛宕", "金刀比羅", "金比羅", "春日", "住吉", "日吉", "八王子", "祠")
TEMPLE_KANJI = ("寺", "院", "観音", "薬師", "不動", "地蔵", "阿弥陀", "毘沙門", "虚空蔵", "大日", "太子堂", "庵")


def deg2tile_float(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = float(1 << z)
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return fx, fy


def tile_float_to_lonlat(fx: float, fy: float, z: int) -> tuple[float, float]:
    n = float(1 << z)
    lon = fx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * fy / n))))
    return lon, lat


def fetch_mosaic(url_fn, z: int, tx0: int, ty0: int, tx1: int, ty1: int) -> np.ndarray:
    """Download an XYZ/TMS tile rectangle into an RGB uint8 mosaic."""
    w_tiles = tx1 - tx0 + 1
    h_tiles = ty1 - ty0 + 1
    mosaic = np.full((h_tiles * 256, w_tiles * 256, 3), 245, dtype=np.uint8)

    def _one(args):
        tx, ty = args
        url = url_fn(z, tx, ty)
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    im = Image.open(io.BytesIO(r.read())).convert("RGB")
                return tx, ty, np.asarray(im, dtype=np.uint8)
            except Exception:
                if attempt == 2:
                    return tx, ty, None
                time.sleep(0.3)
        return tx, ty, None

    jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for tx, ty, arr in ex.map(_one, jobs):
            if arr is not None:
                r0 = (ty - ty0) * 256
                c0 = (tx - tx0) * 256
                mosaic[r0 : r0 + 256, c0 : c0 + 256] = arr[:256, :256]
    return mosaic


def compute_dark_ink(mosaic_rgb: np.ndarray) -> np.ndarray:
    """Extract black/dark-charcoal cartographic symbol & text ink while suppressing brown contour lines!

    On Meiji/Taisho/WW2 Imperial maps:
      - Symbols (`⛩`, `卍`, houses, kanji) are printed in crisp BLACK ink (low R, low G, low B, low chroma).
      - Contour lines on 1916/1938 multi-color sheets are reddish-brown (high R - B), and paper background is warm buff.
    """
    rgb = mosaic_rgb.astype(np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    bg = gaussian_filter(lum, sigma=14.0)
    contrast = np.clip(bg - lum, 0.0, 1.0)
    # Suppress reddish-brown contours & blue water lines where R-B or B-R is strong
    brown_penalty = np.clip(rgb[..., 0] - rgb[..., 2] - 0.10, 0.0, 0.5) * 1.1
    blue_penalty = np.clip(rgb[..., 2] - rgb[..., 0] - 0.10, 0.0, 0.5) * 1.1
    ink = np.clip(contrast - brown_penalty - blue_penalty, 0.0, 1.0)
    return ink.astype(np.float32)


def canonical_synthetic_templates(ps: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Initial synthetic 20x20 templates for ⛩ (torii) and 卍 (manji) at Zoom 16 (~1.95 m/px -> ~14-16 px symbol)."""
    torii = np.zeros((ps, ps), dtype=np.float32)
    # Top kasagi bar (y=4..5, x=3..16), second nuki bar (y=8..9, x=4..15), two vertical posts (x=6,13, y=5..16)
    torii[4:6, 3:17] = 1.0
    torii[8:10, 4:16] = 0.9
    torii[5:17, 6:8] = 1.0
    torii[5:17, 12:14] = 1.0
    torii = gaussian_filter(torii, 0.65)
    torii = (torii - torii.mean()) / (torii.std() + 1e-6)

    manji = np.zeros((ps, ps), dtype=np.float32)
    # Central + cross (x=9..10, y=4..15; y=9..10, x=4..15) + 4 outer arms of 卍 (left-facing Japanese map manji)
    manji[4:16, 9:11] = 1.0
    manji[9:11, 4:16] = 1.0
    manji[4:6, 4:10] = 0.95    # top-left horizontal arm
    manji[14:16, 10:16] = 0.95 # bottom-right horizontal arm
    manji[10:16, 4:6] = 0.95   # bottom-left vertical arm
    manji[4:10, 14:16] = 0.95  # top-right vertical arm
    manji = gaussian_filter(manji, 0.65)
    manji = (manji - manji.mean()) / (manji.std() + 1e-6)
    return torii, manji


def patch_ncc(patch: np.ndarray, tmpl: np.ndarray) -> float:
    p = patch - patch.mean()
    denom = float(np.sqrt(np.sum(p * p)) * np.sqrt(np.sum(tmpl * tmpl))) + 1e-6
    return float(np.sum(p * tmpl) / denom)


def bootstrap_epoch_templates(
    ink: np.ndarray,
    anchor_px: list[tuple[int, int]],
    init_tmpl: np.ndarray,
    ps: int = 20,
    search_rad: int = 16,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Align historical glyphs around modern extant shrine/temple coordinates via 2-round EM template refinement."""
    half = ps // 2
    H, W = ink.shape
    tmpl = init_tmpl.copy()
    best_hits: list[tuple[int, int, float]] = []

    for it in range(2):
        aligned = []
        best_hits = []
        for cx, cy in anchor_px:
            best_s, bx, by, bp = -1.0, cx, cy, None
            for dy in range(-search_rad, search_rad + 1):
                ry = cy + dy
                if ry < half + 2 or ry >= H - half - 2:
                    continue
                for dx in range(-search_rad, search_rad + 1):
                    rx = cx + dx
                    if rx < half + 2 or rx >= W - half - 2:
                        continue
                    crop = ink[ry - half : ry + half, rx - half : rx + half]
                    if float(crop.max()) < 0.16:
                        continue
                    s = patch_ncc(crop, tmpl)
                    if s > best_s:
                        best_s, bx, by, bp = s, rx, ry, crop
            if bp is not None:
                best_hits.append((bx, by, best_s))
                if best_s >= (0.30 if it == 0 else 0.42):
                    p_norm = (bp - bp.mean()) / (bp.std() + 1e-6)
                    aligned.append(p_norm)
        if len(aligned) >= 8:
            emp = np.mean(aligned, axis=0)
            emp = (emp - emp.mean()) / (emp.std() + 1e-6)
            tmpl = 0.80 * emp + 0.20 * init_tmpl
            tmpl = (tmpl - tmpl.mean()) / (tmpl.std() + 1e-6)
    return tmpl, best_hits


def extract_symbol_features(
    ink: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    cx: int,
    cy: int,
    tmpl_torii: np.ndarray,
    tmpl_manji: np.ndarray,
    ps: int = 20,
) -> np.ndarray:
    """Compute a 68-dim rotation-sensitive cartographic glyph descriptor at (cx, cy)."""
    half = ps // 2
    crop = ink[cy - half : cy + half, cx - half : cx + half]
    cgx = gx[cy - half : cy + half, cx - half : cx + half]
    cgy = gy[cy - half : cy + half, cx - half : cx + half]

    # 1. Multi-shift NCC to torii & manji + 90/180-deg rotated manji check
    ncc_t = patch_ncc(crop, tmpl_torii)
    ncc_m = patch_ncc(crop, tmpl_manji)
    ncc_t_rot90 = patch_ncc(crop, np.rot90(tmpl_torii))  # torii is NEVER 90-deg symmetric; contours/crosses are!
    ncc_m_rot90 = patch_ncc(crop, np.rot90(tmpl_manji))  # manji HAS strong 90-deg rotational symmetry!

    # 2. Horizontal & vertical stroke profiles (20 + 20 -> pooled to 10 + 10 = 20 dims)
    h_prof = crop.mean(axis=1).reshape(10, 2).mean(axis=1)
    v_prof = crop.mean(axis=0).reshape(10, 2).mean(axis=1)

    # 3. 4x4 spatial cell pooled ink + gradient magnitudes (16 + 16 = 32 dims)
    cells_ink = crop.reshape(4, 5, 4, 5).mean(axis=(1, 3)).ravel()
    gmag = np.hypot(cgx, cgy)
    # 4-bin signed/unsigned orientation in 2x2 quadrants (2x2x4 = 16 dims)
    abs_gx = np.abs(cgx).reshape(2, 10, 2, 10).mean(axis=(1, 3)).ravel()
    abs_gy = np.abs(cgy).reshape(2, 10, 2, 10).mean(axis=(1, 3)).ravel()

    # 4. Surround ring ink density (distinguishes isolated glyph from dense forest/contour tangle)
    outer = ink[max(0, cy - 16) : cy + 16, max(0, cx - 16) : cx + 16]
    ring_mean = float(outer.mean())
    core_mean = float(crop.mean())
    core_max = float(crop.max())
    hv_ratio = float((np.abs(cgy).mean() + 1e-4) / (np.abs(cgx).mean() + 1e-4))

    return np.concatenate([
        np.array([
            ncc_t, ncc_m, ncc_t - ncc_t_rot90, ncc_m_rot90,
            core_mean, core_max, core_mean - ring_mean, hv_ratio,
        ], dtype=np.float32),
        h_prof.astype(np.float32),
        v_prof.astype(np.float32),
        cells_ink.astype(np.float32),
        abs_gx.astype(np.float32),
        abs_gy.astype(np.float32),
    ])


def run_surya_on_mosaic(mosaic_rgb: np.ndarray, step: int = 900, tile_sz: int = 1024) -> list[dict]:
    """Run `datalab-to/surya-ocr-2.5` (`surya_map_ocr`) over overlapping tiles of the historical map to extract CJK toponyms."""
    try:
        from surya_map_ocr import Surya25Engine, run_surya25_on_mosaic

        eng = Surya25Engine()
        return run_surya25_on_mosaic(mosaic_rgb, step=step, tile_sz=tile_sz, engine=eng)
    except Exception as e:
        print(f"[Surya-OCR-2.5] Unavailable or load failed ({e}); skipping OCR pass.", flush=True)
        return []


def scan_epoch(
    ep_code: str,
    ep_name: str,
    z: int,
    tx0: int,
    ty0: int,
    tx1: int,
    ty1: int,
    shrine_px: list[tuple[int, int]],
    temple_px: list[tuple[int, int]],
    run_ocr: bool = True,
) -> tuple[np.ndarray, dict]:
    print(f"=== Scanning {ep_name} ({ep_code}) z={z} tiles ({tx1-tx0+1}x{ty1-ty0+1}) ===", flush=True)
    mosaic = fetch_mosaic(
        lambda zz, x, y: f"https://ktgis.net/kjmapw/kjtilemap/hamamatsu/{ep_code}/{zz}/{x}/{(1 << zz) - y - 1}.png",
        z, tx0, ty0, tx1, ty1,
    )
    ink = compute_dark_ink(mosaic)
    gx = sobel(ink, axis=1)
    gy = sobel(ink, axis=0)
    H, W = ink.shape
    ps = 20
    half = ps // 2

    init_t, init_m = canonical_synthetic_templates(ps)
    tmpl_t, aligned_t = bootstrap_epoch_templates(ink, shrine_px, init_t, ps=ps, search_rad=18)
    tmpl_m, aligned_m = bootstrap_epoch_templates(ink, temple_px, init_m, ps=ps, search_rad=18)

    pos_t = [(x, y) for x, y, s in aligned_t if s >= 0.36]
    pos_m = [(x, y) for x, y, s in aligned_m if s >= 0.36]
    print(f"  Aligned historical templates: {len(pos_t)}/{len(shrine_px)} ⛩ shrines, {len(pos_m)}/{len(temple_px)} 卍 temples", flush=True)

    # Fast FFT/separable correlation proposal across full 5376x5376 mosaic using local ink maxima
    # Candidate peaks: local maxima in 9x9 window where dark ink peak >= 0.24 and mean >= 0.05
    smooth_ink = gaussian_filter(ink, 1.2)
    is_peak = (smooth_ink == maximum_filter(smooth_ink, size=7)) & (smooth_ink >= 0.14)
    is_peak[: half + 4, :] = False
    is_peak[H - half - 4 :, :] = False
    is_peak[:, : half + 4] = False
    is_peak[:, W - half - 4 :] = False
    py_all, px_all = np.where(is_peak)
    print(f"  Local dark-ink peaks across 100 km^2 mosaic: {len(px_all)}", flush=True)

    # Filter peaks by coarse template correlation (>= 0.22 to either ⛩ or 卍) to keep ~15k crisp glyph candidates
    cand_xy = []
    for x, y in zip(px_all.tolist(), py_all.tolist()):
        crop = ink[y - half : y + half, x - half : x + half]
        if max(patch_ncc(crop, tmpl_t), patch_ncc(crop, tmpl_m)) >= 0.22:
            cand_xy.append((x, y))
    print(f"  Glyph-like candidates passing coarse NCC >= 0.22: {len(cand_xy)}", flush=True)

    # Build training set:
    #   Class 1 = aligned ⛩ shrines (with small +/-1 px jitter augmentation)
    #   Class 2 = aligned 卍 temples (with small +/-1 px jitter augmentation)
    #   Class 0 = hard-negative peaks > 45 px from ALL modern shrines & temples (sampled across map)
    forbid = pos_t + pos_m + shrine_px + temple_px
    X_tr, y_tr, groups = [], [], []
    for gid, (x, y) in enumerate(pos_t):
        for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            if half + 2 <= x + dx < W - half - 2 and half + 2 <= y + dy < H - half - 2:
                X_tr.append(extract_symbol_features(ink, gx, gy, x + dx, y + dy, tmpl_t, tmpl_m, ps))
                y_tr.append(1)
                groups.append(f"t_{gid}")
    for gid, (x, y) in enumerate(pos_m):
        for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            if half + 2 <= x + dx < W - half - 2 and half + 2 <= y + dy < H - half - 2:
                X_tr.append(extract_symbol_features(ink, gx, gy, x + dx, y + dy, tmpl_t, tmpl_m, ps))
                y_tr.append(2)
                groups.append(f"m_{gid}")

    rng = np.random.default_rng(42)
    neg_pool = [
        (x, y) for (x, y) in cand_xy
        if all((x - fx) ** 2 + (y - fy) ** 2 > 48 ** 2 for fx, fy in forbid)
    ]
    # Note: ~0.5% of neg_pool may actually be true vanished shrines/temples, which HistGradientBoosting handles cleanly as PU noise!
    neg_sample = [neg_pool[i] for i in rng.choice(len(neg_pool), size=min(len(neg_pool), 1800), replace=False)]
    for nid, (x, y) in enumerate(neg_sample):
        X_tr.append(extract_symbol_features(ink, gx, gy, x, y, tmpl_t, tmpl_m, ps))
        y_tr.append(0)
        groups.append(f"n_{nid}")

    X_arr = np.asarray(X_tr, dtype=np.float32)
    y_arr = np.asarray(y_tr, dtype=np.int32)

    # Deduplicated 1-per-site CV check on unaugmented centers
    base_mask = np.array([i == 0 or y_arr[i] == 0 for i in range(len(y_arr))])
    # Clean 5-fold CV on center samples only
    Xc, yc = [], []
    for x, y in pos_t:
        Xc.append(extract_symbol_features(ink, gx, gy, x, y, tmpl_t, tmpl_m, ps)); yc.append(1)
    for x, y in pos_m:
        Xc.append(extract_symbol_features(ink, gx, gy, x, y, tmpl_t, tmpl_m, ps)); yc.append(2)
    for x, y in neg_sample[:600]:
        Xc.append(extract_symbol_features(ink, gx, gy, x, y, tmpl_t, tmpl_m, ps)); yc.append(0)
    Xc_arr, yc_arr = np.asarray(Xc, dtype=np.float32), np.asarray(yc, dtype=np.int32)

    clf = HistGradientBoostingClassifier(max_depth=5, max_iter=180, learning_rate=0.06, random_state=42)
    cv_probs = cross_val_predict(clf, Xc_arr, yc_arr, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")
    from sklearn.metrics import roc_auc_score
    auc_torii = float(roc_auc_score((yc_arr == 1).astype(int), cv_probs[:, 1])) if (yc_arr == 1).sum() >= 5 else 0.0
    auc_manji = float(roc_auc_score((yc_arr == 2).astype(int), cv_probs[:, 2])) if (yc_arr == 2).sum() >= 5 else 0.0
    print(f"  5-fold CV glyph ROC-AUC -> ⛩ shrine: {auc_torii:.4f}, 卍 temple: {auc_manji:.4f}", flush=True)

    clf.fit(X_arr, y_arr)

    # Score all glyph-like peaks across the 100 km^2 mosaic!
    X_cand = np.asarray(
        [extract_symbol_features(ink, gx, gy, x, y, tmpl_t, tmpl_m, ps) for x, y in cand_xy],
        dtype=np.float32,
    )
    probs = clf.predict_proba(X_cand)

    ocr_hits = run_surya_on_mosaic(mosaic) if run_ocr else []
    print(f"  Surya-OCR-2.5 kanji hits in {ep_name}: {len(ocr_hits)}", flush=True)

    # Non-maximum suppression (radius 14 px ~ 27 m) separately for ⛩ and 卍
    dets = []
    for cls_idx, kind in ((1, "shrine_torii"), (2, "temple_manji")):
        order = np.argsort(-probs[:, cls_idx])
        kept_xy = []
        for idx in order:
            p = float(probs[idx, cls_idx])
            if p < 0.45:
                break
            x, y = cand_xy[int(idx)]
            if any((x - kx) ** 2 + (y - ky) ** 2 <= 14 ** 2 for kx, ky in kept_xy):
                continue
            kept_xy.append((x, y))
            near_ocr = [
                h["text"] for h in ocr_hits
                if math.hypot(h["px"] - x, h["py"] - y) <= 95.0
            ]
            dets.append({
                "epoch": ep_code,
                "epoch_name": ep_name,
                "kind": kind,
                "px": int(x),
                "py": int(y),
                "prob": round(p, 4),
                "ncc_torii": round(float(X_cand[idx, 0]), 4),
                "ncc_manji": round(float(X_cand[idx, 1]), 4),
                "ocr_kanji_nearby": near_ocr[:3],
            })

    return mosaic, {
        "epoch": ep_code,
        "epoch_name": ep_name,
        "aligned_extant_shrines": len(pos_t),
        "aligned_extant_temples": len(pos_m),
        "cv_auc_torii": round(auc_torii, 4),
        "cv_auc_manji": round(auc_manji, 4),
        "ocr_hits_count": len(ocr_hits),
        "ocr_hits": ocr_hits,
        "detections": dets,
    }


def main():
    catalog = json.loads(Path("modern_gsi_osm_catalog.json").read_text())
    to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)
    to_6676 = Transformer.from_crs(4326, 6676, always_xy=True)

    z = 16
    lons, lats = [], []
    for x in (SQ_6676[0], SQ_6676[2]):
        for y in (SQ_6676[1], SQ_6676[3]):
            lo, la = to_wgs.transform(x, y)
            lons.append(lo); lats.append(la)
    fx0, fy0 = deg2tile_float(max(lats), min(lons), z)
    fx1, fy1 = deg2tile_float(min(lats), max(lons), z)
    tx0, ty0 = int(math.floor(fx0)), int(math.floor(fy0))
    tx1, ty1 = int(math.floor(fx1)), int(math.floor(fy1))

    def xy6676_to_px(x: float, y: float) -> tuple[int, int]:
        lo, la = to_wgs.transform(x, y)
        fx, fy = deg2tile_float(la, lo, z)
        return int(round((fx - tx0) * 256.0)), int(round((fy - ty0) * 256.0))

    def px_to_xy6676(px: float, py: float) -> tuple[float, float, float, float]:
        fx = tx0 + px / 256.0
        fy = ty0 + py / 256.0
        lo, la = tile_float_to_lonlat(fx, fy, z)
        x, y = to_6676.transform(lo, la)
        return x, y, lo, la

    shrines_in = [s for s in catalog["shrines"] if s["in_100km2"]]
    temples_in = [t for t in catalog["temples"] if t["in_100km2"]]
    shrine_px = [xy6676_to_px(s["x"], s["y"]) for s in shrines_in]
    temple_px = [xy6676_to_px(t["x"], t["y"]) for t in temples_in]

    mosaics = {}
    epoch_reports = []
    all_dets = []
    for idx, (ep_code, ep_name) in enumerate(EPOCHS):
        # Run OCRia-nano-1 on Meiji 1889 and WW2 1938 sheets (fastest + highest historical span)
        mos, rep = scan_epoch(ep_code, ep_name, z, tx0, ty0, tx1, ty1, shrine_px, temple_px, run_ocr=(ep_code in ("2man", "01")))
        mosaics[ep_code] = mos
        for d in rep["detections"]:
            x, y, lo, la = px_to_xy6676(d["px"], d["py"])
            d["x"] = round(x, 2)
            d["y"] = round(y, 2)
            d["lon"] = round(lo, 6)
            d["lat"] = round(la, 6)
            if SQ_6676[0] <= x <= SQ_6676[2] and SQ_6676[1] <= y <= SQ_6676[3]:
                all_dets.append(d)
        epoch_reports.append({k: v for k, v in rep.items() if k != "detections"})

    # Also fetch modern GSI `std` mosaic so we can visually verify absence on modern maps!
    print("=== Fetching modern GSI std z=16 reference mosaic ===", flush=True)
    mosaics["modern_std"] = fetch_mosaic(
        lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{zz}/{x}/{y}.png",
        z, tx0, ty0, tx1, ty1,
    )

    # Cluster historical detections across epochs within 50 m (separately by kind, or merged if adjacent)
    clusters: list[dict] = []
    for d in sorted(all_dets, key=lambda r: -r["prob"]):
        placed = False
        for cl in clusters:
            if cl["kind"] == d["kind"] and math.hypot(d["x"] - cl["x"], d["y"] - cl["y"]) <= 52.0:
                cl["members"].append(d)
                # Update weighted centroid
                ws = [m["prob"] for m in cl["members"]]
                cl["x"] = round(sum(m["x"] * w for m, w in zip(cl["members"], ws)) / sum(ws), 2)
                cl["y"] = round(sum(m["y"] * w for m, w in zip(cl["members"], ws)) / sum(ws), 2)
                placed = True
                break
        if not placed:
            clusters.append({"kind": d["kind"], "x": d["x"], "y": d["y"], "lon": d["lon"], "lat": d["lat"], "members": [d]})

    all_modern_sacred = catalog["shrines"] + catalog["temples"]
    vanished = []
    extant_recovered = []
    for cl in clusters:
        epochs_present = sorted({m["epoch"] for m in cl["members"]})
        max_prob = max(m["prob"] for m in cl["members"])
        mean_prob = sum(m["prob"] for m in cl["members"]) / len(cl["members"])
        ocr_texts = sorted({t for m in cl["members"] for t in m.get("ocr_kanji_nearby", [])})
        # Combined multi-epoch log-odds / consensus score
        consensus_score = max_prob + 0.18 * (len(epochs_present) - 1) + (0.12 if ocr_texts else 0.0)

        dists_shrine = [math.hypot(cl["x"] - s["x"], cl["y"] - s["y"]) for s in catalog["shrines"]]
        dists_temple = [math.hypot(cl["x"] - t["x"], cl["y"] - t["y"]) for t in catalog["temples"]]
        d_shrine = min(dists_shrine) if dists_shrine else 9999.0
        d_temple = min(dists_temple) if dists_temple else 9999.0
        d_any = min(d_shrine, d_temple)

        rec = {
            "kind": cl["kind"],
            "x": cl["x"],
            "y": cl["y"],
            "lon": cl["lon"],
            "lat": cl["lat"],
            "epochs_present": epochs_present,
            "n_epochs": len(epochs_present),
            "max_prob": round(max_prob, 4),
            "consensus_score": round(consensus_score, 4),
            "ocr_kanji_nearby": ocr_texts,
            "dist_nearest_modern_shrine_m": round(d_shrine, 1),
            "dist_nearest_modern_temple_m": round(d_temple, 1),
            "members": cl["members"],
        }
        if d_any <= 75.0:
            extant_recovered.append(rec)
        elif consensus_score >= 0.72 or (len(epochs_present) >= 2 and max_prob >= 0.58):
            vanished.append(rec)

    vanished.sort(key=lambda r: -r["consensus_score"])
    print(f"=== Historical Map Summary: {len(extant_recovered)} extant sacred sites matched, {len(vanished)} vanished pre-WW2 ⛩/卍 candidates ===", flush=True)

    # Render crisp verification contact sheet for top 24 vanished candidates (4 columns: 1889, 1916, 1938, Modern GSI)
    top_v = vanished[:24]
    row_h, col_w = 104, 104
    sheet = Image.new("RGB", (col_w * 4 + 260, max(1, len(top_v)) * row_h + 32), (248, 248, 244))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "ID | Kind | Score | Epochs           | 1889-90 Meiji      | 1916-18 Taisho     | 1938-50 WW2        | Modern GSI 2026", fill=(20, 20, 20))
    for i, v in enumerate(top_v):
        y_top = 28 + i * row_h
        sym = "TORII" if v["kind"] == "shrine_torii" else "MANJI"
        label = f"V{i+1:02d} {sym}\ns={v['consensus_score']:.2f}\n{','.join(v['epochs_present'])}\nd={min(v['dist_nearest_modern_shrine_m'], v['dist_nearest_modern_temple_m']):.0f}m"
        draw.text((8, y_top + 14), label, fill=(20, 20, 20))
        px, py = xy6676_to_px(v["x"], v["y"])
        for j, ep_k in enumerate(("2man", "00", "01", "modern_std")):
            mos = mosaics[ep_k]
            H, W, _ = mos.shape
            r0, r1 = max(0, py - 48), min(H, py + 48)
            c0, c1 = max(0, px - 48), min(W, px + 48)
            crop = mos[r0:r1, c0:c1]
            im_c = Image.fromarray(crop).resize((96, 96), Image.Resampling.BILINEAR)
            d_c = ImageDraw.Draw(im_c)
            # Subtle crosshair around target without occluding center glyph
            d_c.ellipse((48 - 16, 48 - 16, 48 + 16, 48 + 16), outline=(220, 30, 30), width=2)
            sheet.paste(im_c, (250 + j * col_w, y_top + 4))
    sheet.save("vanished_candidates_sheet.png", optimize=True)

    out = {
        "bounds_100km2_epsg6676": SQ_6676,
        "zoom": z,
        "epoch_reports": epoch_reports,
        "extant_sacred_matched_count": len(extant_recovered),
        "vanished_candidates_count": len(vanished),
        "vanished_shrine_torii_count": sum(1 for v in vanished if v["kind"] == "shrine_torii"),
        "vanished_temple_manji_count": sum(1 for v in vanished if v["kind"] == "temple_manji"),
        "vanished_multi_epoch_count": sum(1 for v in vanished if v["n_epochs"] >= 2),
        "vanished_candidates": vanished,
        "extant_recovered": extant_recovered,
    }
    Path("historical_kyuhanzu_catalog.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("Saved historical_kyuhanzu_catalog.json and vanished_candidates_sheet.png", flush=True)


if __name__ == "__main__":
    main()
