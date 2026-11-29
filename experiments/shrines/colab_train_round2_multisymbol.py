"""Multi-Symbol & Multi-Region Historical Map Detector (⛩ Shrine, 卍 Temple, 文 Pre-war School / 廃校)
trained jointly on Round-1 (100 patches) + Round-2 (140 multi-region patches across Shizuoka, Kyoto, Tokyo Ome).

Combines:
  1. Human-supervised copperplate stamp banks (`T`=⛩, `M`=卍, `B`=文, `N`=Stage-1/Stage-2 hard negatives)
     with leave-one-out self-masking (`sim > 0.985` masked during 5-fold StratifiedKFold CV).
  2. Strict empty-doorway & continuous-bridge anatomical gate for ⛩ (`passes_strict_torii_anatomy`).
  3. Supervised ensembles (`ExtraTrees + HistGBDT + Logistic`) for all 3 Imperial map symbols (`⛩`, `卍`, `文`).
  4. `LiteParse` (`ocria-nano`) ONNX CJK reader on 3x upscaled map ink around top vanished discoveries.
"""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.ndimage import maximum_filter, sobel, uniform_filter
from scipy.signal import fftconvolve
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from colab_make_round2_multiregion import fft_ncc_20, make_extra_symbol_templates
from colab_make_torii_100 import (
    SQ_6676,
    compute_black_ink,
    fetch_mosaic,
    lonlat_to_tile_px,
    make_multiscale_torii_kernels,
    tile_px_to_lonlat,
)
from colab_train_from_votes import (
    build_human_stamp_bank,
    extract_torii_features,
    norm_patch,
    parse_vote_string,
)


def parse_r2_votes(text: str) -> dict[str, str]:
    """Parse `SYM_R2_V1:UTT...` or JSON dict -> {code: 'T'|'M'|'B'|'K'|'N'}."""
    s = text.strip()
    if "SYM_R2_V1:" in s:
        body = s.split("SYM_R2_V1:", 1)[1].strip().split()[0]
        return {f"R{i+1:03d}": ch for i, ch in enumerate(body) if ch in ("T", "M", "B", "K", "N")}
    obj = json.loads(s)
    vmap = obj.get("votes", obj)
    return {k: v for k, v in vmap.items() if v in ("T", "M", "B", "K", "N")}


def passes_strict_torii_anatomy(ink: np.ndarray, rgb: np.ndarray, x: int, y: int) -> tuple[bool, dict]:
    """Hard structural & topological gate separating genuine ⛩ from Kanji (`平`/`橋`/`領`/`里`/`福`), bridges, and contours."""
    c24 = ink[y - 12 : y + 12, x - 12 : x + 12]
    if c24.shape != (24, 24):
        return False, {}

    c_rgb = rgb[y - 8 : y + 8, x - 8 : x + 8].astype(np.float32) / 255.0
    brown = float(np.mean(np.maximum(c_rgb[..., 0] - c_rgb[..., 2], 0.0)))
    if brown > 0.105:
        return False, {"reason": "brown_contour"}

    best_anat = -99.0
    best_stats = {}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cr = ink[y + dy - 12 : y + dy + 12, x + dx - 12 : x + dx + 12]
            kasagi = float(cr[5:8, 5:19].mean())
            kasagi_cont = float(np.percentile(cr[5:8, 7:17].max(axis=0), 20))
            kasagi_ends = float(0.5 * (cr[5:8, 5:8].mean() + cr[5:8, 16:19].mean()))
            nuki = float(cr[8:11, 7:17].mean())
            l_leg = float(cr[9:18, 6:10].max(axis=1).mean())
            r_leg = float(cr[9:18, 14:18].max(axis=1).mean())
            doorway = float(cr[12:19, 10:14].mean())
            center_stem = float(cr[12:19, 11:13].mean())
            bot_open = float(cr[19:23, 8:16].mean())
            top_open = float(cr[1:4, 8:16].mean())
            lr_asym = float(np.mean(np.abs(cr[5:18, 5:12] - cr[5:18, 12:19][:, ::-1])))
            side_bleed = float(0.5 * (cr[7:17, 0:3].mean() + cr[7:17, 21:24].mean()))
            core_ink_px = int((cr[5:19, 5:19] > 0.24).sum())

            sc = (
                1.1 * kasagi + 0.6 * kasagi_cont + 0.8 * min(l_leg, r_leg)
                - 1.5 * doorway - 1.2 * center_stem - 1.1 * bot_open - 0.9 * top_open - 0.8 * lr_asym
            )
            if sc > best_anat:
                best_anat = sc
                best_stats = {
                    "kasagi": kasagi,
                    "kasagi_cont": kasagi_cont,
                    "kasagi_ends": kasagi_ends,
                    "nuki": nuki,
                    "l_leg": l_leg,
                    "r_leg": r_leg,
                    "doorway": doorway,
                    "center_stem": center_stem,
                    "bot_open": bot_open,
                    "top_open": top_open,
                    "lr_asym": lr_asym,
                    "side_bleed": side_bleed,
                    "core_ink_px": core_ink_px,
                    "anat_score": sc,
                }

    s = best_stats
    # Continuous horizontal kasagi + nuki + balanced symmetric pillars veto digits ("7.91") and canal/stream ticks!
    if s["kasagi"] < 0.21 or s["kasagi_cont"] < 0.19 or s["nuki"] < 0.16 or s["core_ink_px"] < 24 or s["core_ink_px"] > 130:
        return False, {"reason": "weak_or_gapped_kasagi_nuki", **s}
    if min(s["l_leg"], s["r_leg"]) < 0.25 or abs(s["l_leg"] - s["r_leg"]) > 0.24 or s["lr_asym"] > 0.28:
        return False, {"reason": "asymmetric_or_missing_pillar", **s}
    min_leg = min(s["l_leg"], s["r_leg"])
    if s["center_stem"] > 0.72 * min_leg:
        return False, {"reason": "filled_center_spine_kanji", **s}
    if s["bot_open"] > 0.30 or (s["top_open"] > 0.28 and s["bot_open"] > 0.22) or s["side_bleed"] > 0.28:
        return False, {"reason": "through_going_bridge_or_canal_ticks", **s}

    return True, s


def extract_generic_glyph_features(
    ink: np.ndarray,
    rgb: np.ndarray,
    x: int,
    y: int,
    tmpl_main: np.ndarray,
    tmpl_alt: np.ndarray,
    pos_bank: np.ndarray,
    neg_bank: np.ndarray,
    mask_self: bool = False,
) -> np.ndarray:
    """54-dim feature vector for supervised `卍` (Manji) and `文` (School) symbol classification."""
    c20 = ink[y - 10 : y + 10, x - 10 : x + 10]
    c24 = ink[y - 12 : y + 12, x - 12 : x + 12]
    c_rgb = rgb[y - 8 : y + 8, x - 8 : x + 8].astype(np.float32) / 255.0

    best_main, best_alt = -1.0, -1.0
    best_pos, top3_pos, best_neg = -1.0, -1.0, -1.0
    t_main_n = math.sqrt(float(np.sum(tmpl_main * tmpl_main))) + 1e-6
    t_alt_n = math.sqrt(float(np.sum(tmpl_alt * tmpl_alt))) + 1e-6

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            p20 = norm_patch(ink[y + dy - 10 : y + dy + 10, x + dx - 10 : x + dx + 10])
            best_main = max(best_main, float(np.sum(p20 * tmpl_main) / t_main_n))
            best_alt = max(best_alt, float(np.sum(p20 * tmpl_alt) / t_alt_n))
            if len(pos_bank) > 0:
                sp = np.tensordot(pos_bank, p20, axes=([1, 2], [0, 1]))
                if mask_self:
                    sp = np.where(sp > 0.92, -1.0, sp)
                sp_s = np.sort(sp)
                best_pos = max(best_pos, float(sp_s[-1]))
                top3_pos = max(top3_pos, float(np.mean(sp_s[-min(3, len(sp_s)) :])))
            if len(neg_bank) > 0:
                sn = np.tensordot(neg_bank, p20, axes=([1, 2], [0, 1]))
                if mask_self:
                    sn = np.where(sn > 0.92, -1.0, sn)
                best_neg = max(best_neg, float(np.max(sn)))

    # Structural stroke geometry inside 20x20:
    # - Chiral 卍 has strong center cross (9:11, 4:16 & 4:16, 9:11) + chiral hooks, vs mirror difference `best_main - best_alt`
    # - School 文 has top lid (3:6, 9:11), horizontal bar (5:8, 4:16), X-cross center (8:15, 7:13), open bottom center (15:18, 8:12)
    h_cross = float(c20[9:11, 4:16].mean())
    v_cross = float(c20[4:16, 9:11].mean())
    top_bar = float(c20[5:8, 4:16].mean())
    top_dot = float(c20[2:5, 8:12].mean())
    x_mid = float(c20[8:15, 7:13].mean())
    bot_mid = float(c20[15:19, 8:12].mean())
    bot_wings = float(0.5 * (c20[14:18, 3:7].mean() + c20[14:18, 13:17].mean()))
    halo = float(np.concatenate([c24[0:2, :].ravel(), c24[22:24, :].ravel(), c24[:, 0:2].ravel(), c24[:, 22:24].ravel()]).mean())
    brown = float(np.mean(np.maximum(c_rgb[..., 0] - c_rgb[..., 2], 0.0)))
    fill = float((c20 > 0.24).mean())
    lr_sym = float(-np.mean(np.abs(c20 - c20[:, ::-1])))
    rot180_sym = float(-np.mean(np.abs(c20 - c20[::-1, ::-1])))

    cells = c20.reshape(5, 4, 5, 4).mean(axis=(1, 3)).ravel()
    scalars = np.array([
        best_main, best_alt, best_main - best_alt,
        best_pos, top3_pos, best_neg, best_pos - best_neg, top3_pos - best_neg,
        h_cross, v_cross, top_bar, top_dot, x_mid, bot_mid, bot_wings,
        bot_wings - bot_mid, halo, brown, fill, lr_sym, rot180_sym,
    ], dtype=np.float32)
    return np.concatenate([scalars, cells.astype(np.float32)])


def fit_3model_ensemble(Xb: np.ndarray, yb: np.ndarray, Xa: np.ndarray, ya: np.ndarray, label_name: str):
    et = ExtraTreesClassifier(n_estimators=500, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42)
    gb = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, min_samples_leaf=4, random_state=42)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.45, class_weight="balanced", max_iter=500))

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    p_cv = (
        0.45 * cross_val_predict(et, Xb, yb, cv=cv, method="predict_proba")[:, 1]
        + 0.35 * cross_val_predict(gb, Xb, yb, cv=cv, method="predict_proba")[:, 1]
        + 0.20 * cross_val_predict(lr, Xb, yb, cv=cv, method="predict_proba")[:, 1]
    )
    roc = float(roc_auc_score(yb, p_cv))
    pr = float(average_precision_score(yb, p_cv))
    print(f"  [CV-5 {label_name}] n={len(yb)} (pos={int(yb.sum())}, neg={int((yb==0).sum())}) -> ROC-AUC={roc:.4f}, PR-AUC={pr:.4f}", flush=True)
    et.fit(Xa, ya)
    gb.fit(Xa, ya)
    lr.fit(Xa, ya)

    def predict_p(X: np.ndarray) -> np.ndarray:
        return 0.45 * et.predict_proba(X)[:, 1] + 0.35 * gb.predict_proba(X)[:, 1] + 0.20 * lr.predict_proba(X)[:, 1]

    return predict_p, {"n": int(len(yb)), "pos": int(yb.sum()), "neg": int((yb == 0).sum()), "roc_auc": round(roc, 4), "pr_auc": round(pr, 4)}


_Z16_TILE_CACHE: dict[tuple[str, int, int], np.ndarray] = {}
_GSI_BLDG_CACHE: dict[tuple[int, int], list[tuple[float, float]]] = {}


def _fetch_tile_rgb(url: str) -> np.ndarray:
    import requests
    try:
        r = requests.get(url, headers={"User-Agent": "PalimpsestResearch/1.0"}, timeout=(5, 12))
        if r.status_code == 200 and r.content:
            return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
    except Exception:
        pass
    return np.full((256, 256, 3), 242, dtype=np.uint8)


def fetch_z16_crop(layer_key: str, lon: float, lat: float, half_px: int = 64) -> np.ndarray:
    """Fetch native z=16 (1.99 m/px = 4x pixels over z=15!) crop for Konjakumap or GSI historical/modern tiles."""
    tx, ty, px, py = lonlat_to_tile_px(lon, lat, 16)
    canvas = np.full((256 * 3, 256 * 3, 3), 242, dtype=np.uint8)
    for dy_t in (-1, 0, 1):
        for dx_t in (-1, 0, 1):
            xx, yy = tx + dx_t, ty + dy_t
            ck = (layer_key, xx, yy)
            if ck not in _Z16_TILE_CACHE:
                if layer_key in ("2man", "00", "01", "02"):
                    url = f"https://ktgis.net/kjmapw/kjtilemap/hamamatsu/{layer_key}/16/{xx}/{(1 << 16) - yy - 1}.png"
                elif layer_key == "ort_old10":
                    url = f"https://cyberjapandata.gsi.go.jp/xyz/ort_old10/16/{xx}/{yy}.png"
                elif layer_key == "std":
                    url = f"https://cyberjapandata.gsi.go.jp/xyz/std/16/{xx}/{yy}.png"
                else:
                    url = f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/16/{xx}/{yy}.jpg"
                _Z16_TILE_CACHE[ck] = _fetch_tile_rgb(url)
            canvas[(dy_t + 1) * 256 : (dy_t + 2) * 256, (dx_t + 1) * 256 : (dx_t + 2) * 256] = _Z16_TILE_CACHE[ck]
    cx, cy = 256 + int(round(px)), 256 + int(round(py))
    return canvas[cy - half_px : cy + half_px, cx - half_px : cx + half_px].copy()


def nearest_gsi_bldg_m(lon: float, lat: float) -> float:
    """Distance (m) to nearest GSI 1:2,500 roofed building footprint (`experimental_bvmap` z=16 `building`)."""
    import requests
    from harvest_gsi_osm import parse_mvt, tile_pt_to_lonlat

    tx, ty, _, _ = lonlat_to_tile_px(lon, lat, 16)
    ck = (tx, ty)
    if ck not in _GSI_BLDG_CACHE:
        pts: list[tuple[float, float]] = []
        try:
            r = requests.get(
                f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/16/{tx}/{ty}.pbf",
                headers={"User-Agent": "PalimpsestResearch/1.0"},
                timeout=(5, 12),
            )
            if r.status_code == 200 and r.content:
                for f in parse_mvt(r.content, {"building"}).get("building", []):
                    for fx, fy in f["pts"]:
                        pts.append(tile_pt_to_lonlat(16, tx, ty, fx, fy))
        except Exception:
            pass
        _GSI_BLDG_CACHE[ck] = pts
    pts = _GSI_BLDG_CACHE[ck]
    if not pts:
        return 999.0
    return round(min(math.hypot((la - lat) * 111000.0, (lo - lon) * 91000.0) for lo, la in pts), 1)


def run_ocria_on_candidates(candidates: list[dict]) -> None:
    """Run LiteParse `ocria-nano` ONNX at native z=16 (1.99 m/px = 4x pixels!) to read historical Kanji & veto spot-elevation digits."""
    import re
    model_dir = Path("/root/.cache/liteparse/models/ocria-nano")
    if not model_dir.exists() or not candidates:
        return
    try:
        from liteparse import LiteParse
        lp = LiteParse()
    except Exception as exc:
        print(f"  [info] LiteParse unavailable ({exc}), skipping OCRia pass", flush=True)
        return

    tmp_path = Path("/tmp/ocria_crop.png")
    for idx_c, c in enumerate(candidates):
        ep = c["members"][0]["epoch"] if "members" in c else c["epoch"]
        z16_rgb = fetch_z16_crop(ep, c["lon"], c["lat"], half_px=72)
        ink16 = compute_black_ink(z16_rgb)
        H16, W16 = ink16.shape
        ch, cw = H16 // 2, W16 // 2
        # 1. Center 38x38 z=16 box (~75x75 m): check if single-epoch wild TORII is spot-elevation digits ("7.91")!
        if c.get("kind") == "shrine_torii" and not c.get("human_verified"):
            ctr = ink16[ch - 19 : ch + 19, cw - 19 : cw + 19]
            bw_ctr = np.clip(255.0 - ctr * 280.0, 0, 255).astype(np.uint8)
            Image.fromarray(bw_ctr).convert("RGB").resize((96, 96), Image.Resampling.BICUBIC).save(tmp_path)
            try:
                ctr_txt = (getattr(lp.parse(str(tmp_path)), "text", "") or "").strip()
                c["ocr_center_raw"] = ctr_txt.replace("\n", " ")[:24]
                if re.search(r"\d{2,}|\d+\.\d+", ctr_txt) and not re.search(r"[神社寺観音院堂山宮八幡稲荷]", ctr_txt):
                    c["is_elevation_digits"] = True
                    continue
            except Exception:
                pass

        # 2. Context z=16 crop (~285x285 m at 1.99 m/px): read nearby historical Kanji labels on top candidates!
        if idx_c < 26:
            bw_full = np.clip(255.0 - ink16 * 280.0, 0, 255).astype(np.uint8)
            Image.fromarray(bw_full).convert("RGB").resize((int(W16 * 1.6), int(H16 * 1.6)), Image.Resampling.BICUBIC).save(tmp_path)
            try:
                txt = (getattr(lp.parse(str(tmp_path)), "text", "") or "").strip()
                lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not re.fullmatch(r"[\d\W_]+", ln.strip())]
                c["ocr_kanji_nearby"] = lines[:5]
            except Exception:
                c["ocr_kanji_nearby"] = []


def render_multisymbol_sheet(items: list[dict], out_path: str) -> None:
    """Render native z=16 (1.99 m/px) 6-column historical + aerial + modern GSI verification sheet with clean ASCII labels."""
    col_w, row_h, gutter = 108, 108, 252
    hdrs = ["1889 Meiji z16", "1916 Taisho z16", "1938 WW2 z16", "1961-69 Air", "Modern GSI", "Modern Sat/Air"]
    sheet = Image.new("RGB", (gutter + col_w * len(hdrs) + 12, max(1, len(items)) * row_h + 34), (248, 248, 244))
    dr = ImageDraw.Draw(sheet)
    dr.text((8, 10), "ID / Class / Condition / Coords", fill=(20, 20, 20))
    for j, hdr in enumerate(hdrs):
        dr.text((gutter + j * col_w + 4, 10), hdr, fill=(20, 20, 20))

    # Pure ASCII tags avoid PIL bitmap-font tofu boxes (`▯`) for ⛩/卍/文!
    tag_map = {"shrine_torii": "TORII", "temple_manji": "MANJI", "school_bun": "SCHOOL"}
    for i, v in enumerate(items):
        y0 = 30 + i * row_h
        tag = tag_map.get(v["kind"], v["kind"].upper())
        human_tag = f" [{v['human_code']}]" if v.get("human_code") else (" [HUM]" if v.get("human_verified") else "")
        d_min = min(v.get("dist_nearest_modern_shrine_m", 9999.0), v.get("dist_nearest_modern_temple_m", 9999.0))
        db = v.get("dist_gsi_bldg_m", 999.0)
        cond_lbl = f"NO-BLDG({db:.0f}m)" if db > 25.0 else f"BLDG({db:.0f}m)"
        dr.text(
            (8, y0 + 8),
            f"V{i+1:02d} {tag}{human_tag}\ns={v['consensus_score']:.2f} ep={','.join(v['epochs_present'])}\n{cond_lbl} mod={d_min:.0f}m\n{v['lat']:.5f},{v['lon']:.5f}",
            fill=(15, 75, 35) if db > 25.0 else (75, 45, 15),
        )
        for j, lkey in enumerate(["2man", "00", "01", "ort_old10", "std", "ort"]):
            crop = fetch_z16_crop(lkey, v["lon"], v["lat"], half_px=50)
            im = Image.fromarray(crop).resize((100, 100), Image.Resampling.BILINEAR)
            dc = ImageDraw.Draw(im)
            dc.ellipse((50 - 16, 50 - 16, 50 + 16, 50 + 16), outline=(235, 35, 35), width=2)
            sheet.paste(im, (gutter + j * col_w + 4, y0 + 4))
    sheet.save(out_path, optimize=True)


def main() -> None:
    r1_votes = parse_vote_string(Path("torii_votes_input.txt").read_text())
    r1_cands = json.loads(Path("torii_100_candidates.json").read_text())
    cat = json.loads(Path("modern_gsi_osm_catalog.json").read_text())

    has_r2 = Path("symbol_r2_votes_input.txt").exists() and Path("symbol_r2_candidates.json").exists()
    r2_votes = parse_r2_votes(Path("symbol_r2_votes_input.txt").read_text()) if has_r2 else {}
    r2_cands = json.loads(Path("symbol_r2_candidates.json").read_text())["candidates"] if has_r2 else []

    to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)
    to_6676 = Transformer.from_crs(4326, 6676, always_xy=True)
    z = r1_cands["zoom"]
    tx0, ty0, tx1, ty1 = r1_cands["tx0"], r1_cands["ty0"], r1_cands["tx1"], r1_cands["ty1"]

    def xy6676_to_px(x6: float, y6: float) -> tuple[int, int]:
        lo, la = to_wgs.transform(x6, y6)
        tx, ty, px, py = lonlat_to_tile_px(lo, la, z)
        return int(round((tx - tx0) * 256 + px)), int(round((ty - ty0) * 256 + py))

    def px_to_xy6676(px_m: float, py_m: float):
        tx = tx0 + int(px_m // 256)
        ty = ty0 + int(py_m // 256)
        lo, la = tile_px_to_lonlat(tx, ty, px_m % 256, py_m % 256, z)
        x6, y6 = to_6676.transform(lo, la)
        return x6, y6, lo, la

    epochs = [("2man", "1889-1890 Meiji"), ("00", "1916-1918 Taisho"), ("01", "1938-1950 WW2")]
    mosaics, inks, gxs, gys = {}, {}, {}, {}
    for ep_code, ep_name in epochs:
        print(f"Fetching {ep_name} ({ep_code})...", flush=True)
        mos = fetch_mosaic(
            lambda zz, x, y, c=ep_code: f"https://ktgis.net/kjmapw/kjtilemap/hamamatsu/{c}/{zz}/{x}/{(1 << zz) - y - 1}.png",
            z, tx0, ty0, tx1, ty1,
        )
        ink = compute_black_ink(mos)
        mosaics[ep_code], inks[ep_code] = mos, ink
        gxs[ep_code], gys[ep_code] = sobel(ink, axis=1), sobel(ink, axis=0)

    mod_std = fetch_mosaic(lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{zz}/{x}/{y}.png", z, tx0, ty0, tx1, ty1)
    mod_ort = fetch_mosaic(lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{zz}/{x}/{y}.jpg", z, tx0, ty0, tx1, ty1)
    mod_ink = compute_black_ink(mod_std)

    synth_kernels = make_multiscale_torii_kernels()
    extra_tmpls = make_extra_symbol_templates()
    bank = build_human_stamp_bank(r1_cands, r1_votes, inks)

    # Decode Round-2 multi-region crops & expand human stamp banks for ⛩ (`T`), 卍 (`M`), and 文 (`B`)!
    r2_decoded = []
    r2_counts = {"T": 0, "M": 0, "B": 0, "N": 0}
    stamps_M_pos, stamps_M_neg = [], []
    stamps_B_pos, stamps_B_neg = [], []
    r2_torii_2m, r2_torii_50, r2_torii_no = [], [], []

    # Include Round-1 patches as non-M / non-B background stamps too
    for c in r1_cands["candidates"]:
        v = r1_votes.get(c["code"])
        if v in ("Y", "N"):
            ep, px, py = c["epoch"], int(c["px"]), int(c["py"])
            p20 = norm_patch(inks[ep][py - 10 : py + 10, px - 10 : px + 10])
            stamps_M_neg.append(p20)
            stamps_B_neg.append(p20)

    human_wild_torii_xy = []
    human_wild_manji_xy = []
    human_wild_bun_xy = []
    human_no_by_kind = {"torii": [], "manji": [], "bun": []}

    for c in r1_cands["candidates"]:
        v = r1_votes.get(c["code"])
        if v == "Y" and c["bucket"] == "unmapped_wild_candidate":
            human_wild_torii_xy.append((c["x_6676"], c["y_6676"], c["code"], c["epoch"]))
        elif v == "N":
            human_no_by_kind["torii"].append((c["lat"], c["lon"], c["epoch"]))

    if has_r2 and r2_votes:
        for rc in r2_cands:
            v = r2_votes.get(rc["code"])
            if not v:
                continue
            r2_counts[v] = r2_counts.get(v, 0) + 1
            raw_ctx = base64.b64decode(rc["ctx_b64"].split(",", 1)[1])
            ctx_im = np.asarray(Image.open(io.BytesIO(raw_ctx)).convert("RGB"))
            ctx_ink = compute_black_ink(ctx_im)
            cgx, cgy = sobel(ctx_ink, axis=1), sobel(ctx_ink, axis=0)
            ch, cw = ctx_ink.shape[0] // 2, ctx_ink.shape[1] // 2
            p20 = norm_patch(ctx_ink[ch - 10 : ch + 10, cw - 10 : cw + 10])
            r2_decoded.append((rc, v, ctx_im, ctx_ink, cgx, cgy, cw, ch, p20))

            if v == "T":
                (r2_torii_2m if rc["epoch"] == "2man" else r2_torii_50).append(p20)
            else:
                r2_torii_no.append(p20)

            (stamps_M_pos if v == "M" else stamps_M_neg).append(p20)
            (stamps_B_pos if v == "B" else stamps_B_neg).append(p20)

            if v == "N":
                tk = rc.get("target_kind", "torii")
                if tk in human_no_by_kind:
                    human_no_by_kind[tk].append((rc["lat"], rc["lon"], rc["epoch"]))

            if rc.get("region_folder") == "hamamatsu" and v in ("T", "M", "B"):
                x6, y6 = to_6676.transform(rc["lon"], rc["lat"])
                d_s = min((math.hypot(x6 - s["x"], y6 - s["y"]) for s in cat["shrines"]), default=9999.0)
                d_t = min((math.hypot(x6 - t["x"], y6 - t["y"]) for t in cat["temples"]), default=9999.0)
                if v == "T" and min(d_s, d_t) >= 145.0:
                    human_wild_torii_xy.append((x6, y6, rc["code"], rc["epoch"]))
                elif v == "M" and min(d_s, d_t) >= 145.0:
                    human_wild_manji_xy.append((x6, y6, rc["code"], rc["epoch"]))
                elif v == "B":
                    human_wild_bun_xy.append((x6, y6, rc["code"], rc["epoch"]))

        if r2_torii_2m:
            bank["yes_2man"] = np.concatenate([bank["yes_2man"], np.asarray(r2_torii_2m, dtype=np.float32)], axis=0)
        if r2_torii_50:
            bank["yes_50k"] = np.concatenate([bank["yes_50k"], np.asarray(r2_torii_50, dtype=np.float32)], axis=0)
        if r2_torii_no:
            bank["no_all"] = np.concatenate([bank["no_all"], np.asarray(r2_torii_no, dtype=np.float32)], axis=0)
        print(f"Loaded Round-2 multi-region human votes: {r2_counts}", flush=True)

    bank_M_pos = np.asarray(stamps_M_pos, dtype=np.float32)
    bank_M_neg = np.asarray(stamps_M_neg, dtype=np.float32)
    bank_B_pos = np.asarray(stamps_B_pos, dtype=np.float32)
    bank_B_neg = np.asarray(stamps_B_neg, dtype=np.float32)

    # =========================================================================
    # 1. TRAIN SUPERVISED ⛩ (TORII) ENSEMBLE ON ALL 237 R1 + R2 HUMAN PATCHES
    # =========================================================================
    X_t_base, y_t_base, X_t_aug, y_t_aug = [], [], [], []
    for c in r1_cands["candidates"]:
        v = r1_votes.get(c["code"])
        if v not in ("Y", "N"):
            continue
        ep, px, py = c["epoch"], int(c["px"]), int(c["py"])
        lbl = 1 if v == "Y" else 0
        X_t_base.append(extract_torii_features(ep, inks[ep], mosaics[ep], gxs[ep], gys[ep], px, py, synth_kernels, bank, exclude_self_px=(px, py)))
        y_t_base.append(lbl)
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lbl == 1 else ((0, 0), (-1, 0), (1, 0))):
            X_t_aug.append(extract_torii_features(ep, inks[ep], mosaics[ep], gxs[ep], gys[ep], px + dx, py + dy, synth_kernels, bank, exclude_self_px=(px, py)))
            y_t_aug.append(lbl)

    for rc, v, ctx_im, ctx_ink, cgx, cgy, cw, ch, _ in r2_decoded:
        lbl = 1 if v == "T" else 0
        X_t_base.append(extract_torii_features(rc["epoch"], ctx_ink, ctx_im, cgx, cgy, cw, ch, synth_kernels, bank, exclude_self_px=(cw, ch)))
        y_t_base.append(lbl)
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lbl == 1 else ((0, 0),)):
            X_t_aug.append(extract_torii_features(rc["epoch"], ctx_ink, ctx_im, cgx, cgy, cw + dx, ch + dy, synth_kernels, bank, exclude_self_px=(cw, ch)))
            y_t_aug.append(lbl)

    shrine_pts = [(s, *xy6676_to_px(s["x"], s["y"])) for s in cat["shrines"] if s["in_100km2"]]
    temple_pts = [(t, *xy6676_to_px(t["x"], t["y"])) for t in cat["temples"] if t["in_100km2"]]
    rng = np.random.default_rng(42)
    for ep_code, _ in epochs:
        ink = inks[ep_code]
        H, W = ink.shape
        ncc_f = fft_ncc_20(ink, (bank["emp_2man"] if ep_code == "2man" else bank["emp_50k"])[2:22, 2:22])
        pk = (ncc_f == maximum_filter(ncc_f, size=15)) & (ncc_f >= 0.30)
        pk[:30, :] = False; pk[H - 30 :, :] = False; pk[:, :30] = False; pk[:, W - 30 :] = False
        pys, pxs = np.where(pk)
        added_hard = 0
        for ii in rng.permutation(len(pxs)):
            x, y = int(pxs[ii]), int(pys[ii])
            if any((x - sx) ** 2 + (y - sy) ** 2 < 55 ** 2 for _, sx, sy in shrine_pts):
                continue
            ok_anat, _ = passes_strict_torii_anatomy(ink, mosaics[ep_code], x, y)
            if not ok_anat:
                X_t_aug.append(extract_torii_features(ep_code, ink, mosaics[ep_code], gxs[ep_code], gys[ep_code], x, y, synth_kernels, bank))
                y_t_aug.append(0)
                added_hard += 1
                if added_hard >= 90:
                    break

    predict_torii, cv_torii = fit_3model_ensemble(
        np.asarray(X_t_base, dtype=np.float32), np.asarray(y_t_base, dtype=np.int32),
        np.asarray(X_t_aug, dtype=np.float32), np.asarray(y_t_aug, dtype=np.int32),
        "TORII (⛩)",
    )

    # =========================================================================
    # 2. TRAIN SUPERVISED 卍 (MANJI) & 文 (SCHOOL) ENSEMBLES ON MULTI-REGION R2
    # =========================================================================
    manji_tmpl = extra_tmpls["manji"]
    manji_mir = manji_tmpl[:, ::-1]
    bun_tmpl = extra_tmpls["bun"]

    X_m_base, y_m_base, X_m_aug, y_m_aug = [], [], [], []
    X_b_base, y_b_base, X_b_aug, y_b_aug = [], [], [], []
    for rc, v, ctx_im, ctx_ink, _, _, cw, ch, _ in r2_decoded:
        lbl_m = 1 if v == "M" else 0
        lbl_b = 1 if v == "B" else 0
        X_m_base.append(extract_generic_glyph_features(ctx_ink, ctx_im, cw, ch, manji_tmpl, manji_mir, bank_M_pos, bank_M_neg, mask_self=True))
        y_m_base.append(lbl_m)
        X_b_base.append(extract_generic_glyph_features(ctx_ink, ctx_im, cw, ch, bun_tmpl, manji_tmpl, bank_B_pos, bank_B_neg, mask_self=True))
        y_b_base.append(lbl_b)
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lbl_m == 1 else ((0, 0),)):
            X_m_aug.append(extract_generic_glyph_features(ctx_ink, ctx_im, cw + dx, ch + dy, manji_tmpl, manji_mir, bank_M_pos, bank_M_neg, mask_self=True))
            y_m_aug.append(lbl_m)
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lbl_b == 1 else ((0, 0),)):
            X_b_aug.append(extract_generic_glyph_features(ctx_ink, ctx_im, cw + dx, ch + dy, bun_tmpl, manji_tmpl, bank_B_pos, bank_B_neg, mask_self=True))
            y_b_aug.append(lbl_b)

    predict_manji, cv_manji = fit_3model_ensemble(
        np.asarray(X_m_base, dtype=np.float32), np.asarray(y_m_base, dtype=np.int32),
        np.asarray(X_m_aug, dtype=np.float32), np.asarray(y_m_aug, dtype=np.int32),
        "MANJI (卍)",
    )
    predict_bun, cv_bun = fit_3model_ensemble(
        np.asarray(X_b_base, dtype=np.float32), np.asarray(y_b_base, dtype=np.int32),
        np.asarray(X_b_aug, dtype=np.float32), np.asarray(y_b_aug, dtype=np.int32),
        "SCHOOL (文)",
    )

    # =========================================================================
    # 3. SCAN 100 KM^2 SHIZUOKA MOSAIC ACROSS 1889 / 1916 / 1938 FOR ⛩, 卍, 文
    # =========================================================================
    all_torii_dets = []
    k_off = len(synth_kernels)
    for ep_code, _ in epochs:
        ink = inks[ep_code]
        H, W = ink.shape
        mean_map = uniform_filter(ink, size=24)
        sq_map = uniform_filter(ink * ink, size=24)
        std_map = np.sqrt(np.maximum(sq_map - mean_map * mean_map, 1e-6)) * 24.0
        prop_kernels = [t for _, t in synth_kernels] + [
            bank["emp_2man"] if ep_code == "2man" else bank["emp_50k"],
            bank["fisher_2man"] if ep_code == "2man" else bank["fisher_50k"],
        ]
        best_ncc = np.full((H, W), -1.0, dtype=np.float32)
        for tmpl in prop_kernels:
            num = fftconvolve(ink, tmpl[::-1, ::-1], mode="same")
            best_ncc = np.maximum(best_ncc, (num / (std_map * math.sqrt(float(np.sum(tmpl * tmpl))) + 1e-5)).astype(np.float32))
        peaks = (best_ncc == maximum_filter(best_ncc, size=13)) & (best_ncc >= 0.30) & (ink >= 0.15)
        peaks[:26, :] = False; peaks[H - 26 :, :] = False; peaks[:, :26] = False; peaks[:, W - 26 :] = False
        ys, xs = np.where(peaks)

        anat_xy = [
            (x, y) for y, x in zip(ys.tolist(), xs.tolist())
            if passes_strict_torii_anatomy(ink, mosaics[ep_code], x, y)[0]
        ]
        print(f"Epoch {ep_code}: {len(anat_xy)}/{len(xs)} proposals passed strict empty-doorway & bridge-veto anatomy!", flush=True)
        if not anat_xy:
            continue

        feats = np.asarray(
            [extract_torii_features(ep_code, ink, mosaics[ep_code], gxs[ep_code], gys[ep_code], x, y, synth_kernels, bank) for x, y in anat_xy],
            dtype=np.float32,
        )
        probs = predict_torii(feats)
        kept_xy = []
        for idx in np.argsort(-probs):
            pr = float(probs[idx])
            if pr < 0.54:
                break
            x, y = anat_xy[int(idx)]
            best_yes_same = float(feats[idx, k_off + 5])
            best_no = float(feats[idx, k_off + 8])
            if best_yes_same < 0.50 or (best_yes_same - best_no) < -0.02:
                continue
            if any((x - kx) ** 2 + (y - ky) ** 2 <= 16 ** 2 for kx, ky in kept_xy):
                continue
            x6, y6, lo, la = px_to_xy6676(x, y)
            if any(ep == ep_code and math.hypot(la - nla, lo - nlo) < 0.0005 for nla, nlo, ep in human_no_by_kind["torii"]):
                continue
            kept_xy.append((x, y))
            if SQ_6676[0] <= x6 <= SQ_6676[2] and SQ_6676[1] <= y6 <= SQ_6676[3]:
                all_torii_dets.append({
                    "kind": "shrine_torii",
                    "epoch": ep_code,
                    "px": int(x), "py": int(y),
                    "x": round(x6, 1), "y": round(y6, 1),
                    "lon": round(lo, 6), "lat": round(la, 6),
                    "prob": round(pr, 4),
                    "stamp_sim_yes": round(best_yes_same, 4),
                })

    # Ensure human-confirmed wild vanished Shizuoka ⛩ votes inside 100 km^2 (T069, T092, etc.) are explicitly anchored!
    for hx, hy, hcode, hep in human_wild_torii_xy:
        if SQ_6676[0] <= hx <= SQ_6676[2] and SQ_6676[1] <= hy <= SQ_6676[3]:
            hpx, hpy = xy6676_to_px(hx, hy)
            lo, la = to_wgs.transform(hx, hy)
            if not any(d["epoch"] == hep and math.hypot(d["x"] - hx, d["y"] - hy) <= 35.0 for d in all_torii_dets):
                all_torii_dets.append({
                    "kind": "shrine_torii",
                    "epoch": hep,
                    "px": hpx, "py": hpy,
                    "x": round(hx, 1), "y": round(hy, 1),
                    "lon": round(lo, 6), "lat": round(la, 6),
                    "prob": 0.96,
                    "stamp_sim_yes": 0.99,
                })

    def cluster_detections(dets: list[dict], kind_str: str, radius_m: float = 48.0) -> list[dict]:
        dets.sort(key=lambda d: -d["prob"])
        clusters = []
        for d in dets:
            hit = next((cl for cl in clusters if math.hypot(d["x"] - cl["x"], d["y"] - cl["y"]) <= radius_m), None)
            if hit is None:
                clusters.append({"kind": kind_str, "x": d["x"], "y": d["y"], "lon": d["lon"], "lat": d["lat"], "px": d["px"], "py": d["py"], "members": [d]})
            elif all(m["epoch"] != d["epoch"] for m in hit["members"]):
                hit["members"].append(d)
        return clusters

    named_precincts = [
        p for p in (cat.get("shrines", []) + cat.get("temples", []))
        if p.get("ftCode") in ("label_661", "label_662", "precinct_4104") or (p.get("source", "").startswith("gsi_label_"))
    ]
    mod_schools = cat.get("schools", [])

    def is_modern_extant(x6: float, y6: float, check_school: bool = False) -> tuple[bool, float, float, float]:
        d_s = min((math.hypot(x6 - s["x"], y6 - s["y"]) for s in cat["shrines"]), default=9999.0)
        d_t = min((math.hypot(x6 - t["x"], cl_y - t["y"]) for t in []) if False else (math.hypot(x6 - t["x"], y6 - t["y"]) for t in cat["temples"]), default=9999.0)
        d_sc = min((math.hypot(x6 - sc["x"], y6 - sc["y"]) for sc in mod_schools), default=9999.0)
        d_named = min((math.hypot(x6 - np_["x"], y6 - np_["y"]) for np_ in named_precincts), default=9999.0)
        ext = (min(d_s, d_t) <= 155.0) or (d_named <= 320.0) or (check_school and d_sc <= 185.0)
        return ext, d_s, d_t, d_sc

    # Re-filter human_wild lists using the upgraded modern catalog (removes extant 油山寺 R110 & R114!)
    human_wild_torii_xy = [(hx, hy, hc, hep) for hx, hy, hc, hep in human_wild_torii_xy if not is_modern_extant(hx, hy)[0]]
    human_wild_manji_xy = [(hx, hy, hc, hep) for hx, hy, hc, hep in human_wild_manji_xy if not is_modern_extant(hx, hy)[0]]
    human_wild_bun_xy = [(hx, hy, hc, hep) for hx, hy, hc, hep in human_wild_bun_xy if not is_modern_extant(hx, hy, True)[0]]

    vanished_torii, extant_torii = [], []
    for cl in cluster_detections(all_torii_dets, "shrine_torii", 48.0):
        eps = sorted({m["epoch"] for m in cl["members"]})
        mp = max(m["prob"] for m in cl["members"])
        max_sim = max(m["stamp_sim_yes"] for m in cl["members"])
        human_match = next((code for hx, hy, code, _ in human_wild_torii_xy if math.hypot(cl["x"] - hx, cl["y"] - hy) <= 38.0), None)
        cs = mp + 0.22 * (len(eps) - 1) + 0.15 * max_sim + (0.28 if human_match else 0.0)
        ext, d_s, d_t, d_sc = is_modern_extant(cl["x"], cl["y"])
        rec = {
            "kind": "shrine_torii",
            "x": cl["x"], "y": cl["y"], "lon": cl["lon"], "lat": cl["lat"],
            "px": cl["px"], "py": cl["py"],
            "epochs_present": eps, "n_epochs": len(eps),
            "max_prob": round(mp, 4), "max_stamp_sim": round(max_sim, 4),
            "consensus_score": round(cs, 4),
            "human_verified": bool(human_match),
            "human_code": human_match,
            "dist_nearest_modern_shrine_m": round(d_s, 1),
            "dist_nearest_modern_temple_m": round(d_t, 1),
            "dist_nearest_modern_school_m": round(d_sc, 1),
            "members": cl["members"],
        }
        if ext:
            extant_torii.append(rec)
        elif human_match or (len(eps) >= 2 and max_sim >= 0.58) or (mp >= 0.78 and max_sim >= 0.65):
            vanished_torii.append(rec)

    # Scan Supervised `卍` (Temple) across 100 km^2
    all_manji_dets = []
    for ep_code, _ in epochs:
        ink, rgb = inks[ep_code], mosaics[ep_code]
        H, W = ink.shape
        ncc_m = fft_ncc_20(ink, manji_tmpl)
        ncc_mir = fft_ncc_20(ink, manji_mir)
        pk = (ncc_m == maximum_filter(ncc_m, size=15)) & (ncc_m >= 0.44) & ((ncc_m - ncc_mir) >= 0.07)
        pk[:26, :] = False; pk[H - 26 :, :] = False; pk[:, :26] = False; pk[:, W - 26 :] = False
        pys, pxs = np.where(pk)
        cand_xy = []
        for y, x in zip(pys.tolist(), pxs.tolist()):
            c_rgb = rgb[y - 8 : y + 8, x - 8 : x + 8].astype(np.float32) / 255.0
            if float(np.mean(np.maximum(c_rgb[..., 0] - c_rgb[..., 2], 0.0))) > 0.105:
                continue
            fill = float((ink[y - 8 : y + 8, x - 8 : x + 8] > 0.24).mean())
            if 0.12 <= fill <= 0.55:
                cand_xy.append((x, y))
        if not cand_xy:
            continue
        feats_m = np.asarray(
            [extract_generic_glyph_features(ink, rgb, x, y, manji_tmpl, manji_mir, bank_M_pos, bank_M_neg) for x, y in cand_xy],
            dtype=np.float32,
        )
        probs_m = predict_manji(feats_m)
        for idx in np.argsort(-probs_m):
            pr = float(probs_m[idx])
            if pr < 0.65:
                break
            x, y = cand_xy[int(idx)]
            sim_m = float(feats_m[idx, 3])
            sim_neg = float(feats_m[idx, 5])
            if sim_m < 0.54 or (sim_m - sim_neg) < -0.02:
                continue
            x6, y6, lo, la = px_to_xy6676(x, y)
            if any(ep == ep_code and math.hypot(la - nla, lo - nlo) < 0.0005 for nla, nlo, ep in human_no_by_kind["manji"]):
                continue
            if SQ_6676[0] <= x6 <= SQ_6676[2] and SQ_6676[1] <= y6 <= SQ_6676[3]:
                all_manji_dets.append({
                    "kind": "temple_manji",
                    "epoch": ep_code,
                    "px": int(x), "py": int(y),
                    "x": round(x6, 1), "y": round(y6, 1),
                    "lon": round(lo, 6), "lat": round(la, 6),
                    "prob": round(pr, 4),
                    "stamp_sim_yes": round(sim_m, 4),
                })

    vanished_manji, extant_manji = [], []
    for cl in cluster_detections(all_manji_dets, "temple_manji", 46.0):
        eps = sorted({m["epoch"] for m in cl["members"]})
        mp = max(m["prob"] for m in cl["members"])
        max_sim = max(m["stamp_sim_yes"] for m in cl["members"])
        human_match = next((code for hx, hy, code, _ in human_wild_manji_xy if math.hypot(cl["x"] - hx, cl["y"] - hy) <= 38.0), None)
        cs = mp + 0.20 * (len(eps) - 1) + 0.12 * max_sim + (0.28 if human_match else 0.0)
        ext, d_s, d_t, d_sc = is_modern_extant(cl["x"], cl["y"])
        rec = {
            "kind": "temple_manji",
            "x": cl["x"], "y": cl["y"], "lon": cl["lon"], "lat": cl["lat"],
            "px": cl["px"], "py": cl["py"],
            "epochs_present": eps, "n_epochs": len(eps),
            "max_prob": round(mp, 4), "max_stamp_sim": round(max_sim, 4),
            "consensus_score": round(cs, 4),
            "human_verified": bool(human_match),
            "human_code": human_match,
            "dist_nearest_modern_shrine_m": round(d_s, 1),
            "dist_nearest_modern_temple_m": round(d_t, 1),
            "dist_nearest_modern_school_m": round(d_sc, 1),
            "members": cl["members"],
        }
        if ext:
            extant_manji.append(rec)
        elif human_match or len(eps) >= 2 or (mp >= 0.84 and max_sim >= 0.66):
            vanished_manji.append(rec)

    # Scan Supervised `文` (Pre-war School / 廃校) across 100 km^2 AND verify against modern GSI `mod_std` + `cat["schools"]`!
    mod_bun_ncc = fft_ncc_20(mod_ink, bun_tmpl)
    all_bun_dets = []
    for ep_code, _ in epochs:
        ink, rgb = inks[ep_code], mosaics[ep_code]
        H, W = ink.shape
        ncc_b = fft_ncc_20(ink, bun_tmpl)
        pk = (ncc_b == maximum_filter(ncc_b, size=17)) & (ncc_b >= 0.41) & (ink >= 0.18)
        pk[:26, :] = False; pk[H - 26 :, :] = False; pk[:, :26] = False; pk[:, W - 26 :] = False
        pys, pxs = np.where(pk)
        cand_xy = []
        for y, x in zip(pys.tolist(), pxs.tolist()):
            c_rgb = rgb[y - 8 : y + 8, x - 8 : x + 8].astype(np.float32) / 255.0
            if float(np.mean(np.maximum(c_rgb[..., 0] - c_rgb[..., 2], 0.0))) > 0.105:
                continue
            sub16 = ink[y - 8 : y + 8, x - 8 : x + 8] > 0.24
            if int(sub16.sum()) < 26 or int(sub16.sum()) > 110:
                continue
            ry_i, rx_i = np.where(sub16)
            if (ry_i.max() - ry_i.min()) >= 8 and (rx_i.max() - rx_i.min()) >= 8:
                cand_xy.append((x, y))
        if not cand_xy:
            continue
        feats_b = np.asarray(
            [extract_generic_glyph_features(ink, rgb, x, y, bun_tmpl, manji_tmpl, bank_B_pos, bank_B_neg) for x, y in cand_xy],
            dtype=np.float32,
        )
        probs_b = predict_bun(feats_b)
        for idx in np.argsort(-probs_b):
            pr = float(probs_b[idx])
            if pr < 0.65:
                break
            x, y = cand_xy[int(idx)]
            sim_b = float(feats_b[idx, 3])
            sim_neg = float(feats_b[idx, 5])
            if sim_b < 0.54 or (sim_b - sim_neg) < -0.01:
                continue
            x6, y6, lo, la = px_to_xy6676(x, y)
            if any(ep == ep_code and math.hypot(la - nla, lo - nlo) < 0.0005 for nla, nlo, ep in human_no_by_kind["bun"]):
                continue
            if SQ_6676[0] <= x6 <= SQ_6676[2] and SQ_6676[1] <= y6 <= SQ_6676[3]:
                all_bun_dets.append({
                    "kind": "school_bun",
                    "epoch": ep_code,
                    "px": int(x), "py": int(y),
                    "x": round(x6, 1), "y": round(y6, 1),
                    "lon": round(lo, 6), "lat": round(la, 6),
                    "prob": round(pr, 4),
                    "stamp_sim_yes": round(sim_b, 4),
                })

    vanished_bun, extant_bun = [], []
    Hm, Wm = mod_bun_ncc.shape
    for cl in cluster_detections(all_bun_dets, "school_bun", 55.0):
        eps = sorted({m["epoch"] for m in cl["members"]})
        mp = max(m["prob"] for m in cl["members"])
        max_sim = max(m["stamp_sim_yes"] for m in cl["members"])
        human_match = next((code for hx, hy, code, _ in human_wild_bun_xy if math.hypot(cl["x"] - hx, cl["y"] - hy) <= 45.0), None)
        px_c, py_c = int(cl["px"]), int(cl["py"])
        mod_max_ncc = float(mod_bun_ncc[max(0, py_c - 42) : min(Hm, py_c + 42), max(0, px_c - 42) : min(Wm, px_c + 42)].max())
        cs = mp + 0.20 * (len(eps) - 1) + 0.12 * max_sim + (0.28 if human_match else 0.0)
        ext, d_s, d_t, d_sc = is_modern_extant(cl["x"], cl["y"], check_school=True)
        rec = {
            "kind": "school_bun",
            "x": cl["x"], "y": cl["y"], "lon": cl["lon"], "lat": cl["lat"],
            "px": px_c, "py": py_c,
            "epochs_present": eps, "n_epochs": len(eps),
            "max_prob": round(mp, 4), "max_stamp_sim": round(max_sim, 4),
            "consensus_score": round(cs, 4),
            "modern_bun_ncc_180m": round(mod_max_ncc, 4),
            "human_verified": bool(human_match),
            "human_code": human_match,
            "dist_nearest_modern_shrine_m": round(d_s, 1),
            "dist_nearest_modern_temple_m": round(d_t, 1),
            "dist_nearest_modern_school_m": round(d_sc, 1),
            "members": cl["members"],
        }
        if mod_max_ncc >= 0.44 or ext:
            extant_bun.append(rec)
        elif human_match or len(eps) >= 2 or (mp >= 0.78 and max_sim >= 0.60):
            vanished_bun.append(rec)

    # Attach GSI 1:2,500 roofed building proximity (`dist_gsi_bldg_m`) + z=16 OCRia Kanji & spot-elevation digit veto!
    for vlist in (vanished_torii, vanished_manji, vanished_bun):
        for r in vlist:
            db = nearest_gsi_bldg_m(r["lon"], r["lat"])
            r["dist_gsi_bldg_m"] = db
            r["site_condition"] = "forest_or_rural_ruin" if db > 25.0 else "building_on_site"

    run_ocria_on_candidates(vanished_torii + vanished_manji[:24] + vanished_bun[:16])
    # Drop any wild TORII candidate that OCRia-nano identified as spot-elevation digits ("7.91", "910") unless human-verified!
    vanished_torii = [r for r in vanished_torii if r.get("human_verified") or not r.get("is_elevation_digits")]

    def ruin_sort_key(r: dict):
        # Prioritize: (1) untouched bare-earth/forest ruins (no GSI 1:2,500 building within 25 m) OR human-verified,
        # (2) multi-epoch persistence, (3) consensus score!
        no_bldg = 1 if r.get("dist_gsi_bldg_m", 0.0) > 25.0 else 0
        return (-no_bldg, -int(r.get("human_verified", False)), -r["n_epochs"], -r["consensus_score"])

    vanished_torii.sort(key=ruin_sort_key)
    vanished_manji.sort(key=ruin_sort_key)
    vanished_bun.sort(key=ruin_sort_key)

    combined_vanished = sorted(vanished_torii + vanished_manji + vanished_bun, key=ruin_sort_key)
    extant_all = extant_torii + extant_manji + extant_bun
    no_bldg_ruins = [r for r in combined_vanished if r.get("dist_gsi_bldg_m", 0.0) > 25.0]

    print(
        f"=== ROUND-2 MULTI-SYMBOL + NATIVE Z=16 VERIFIED SUMMARY ===\n"
        f"  Extant matched: {len(extant_all)} ({len(extant_torii)} ⛩ shrines, {len(extant_manji)} 卍 temples, {len(extant_bun)} 文 schools)\n"
        f"  Vanished from modern 1:25k maps: {len(combined_vanished)} "
        f"({len(vanished_torii)} ⛩, {len(vanished_manji)} 卍, {len(vanished_bun)} 文)\n"
        f"  -> Pure bare-earth / forest / rural ruins (>25m from any 1:2,500 building): {len(no_bldg_ruins)}",
        flush=True,
    )

    render_multisymbol_sheet(vanished_torii[:12], "vanished_torii_supervised_sheet.png")
    render_multisymbol_sheet(
        vanished_torii[:6] + vanished_manji[:10] + vanished_bun[:6],
        "vanished_candidates_sheet.png",
    )

    out = {
        "method": "round2_human_active_learning_multisymbol_multiregion_plus_ocria_cjk",
        "human_votes_round1": len(r1_votes),
        "human_votes_round2": r2_counts,
        "total_human_labeled_patches": int(cv_torii["n"]),
        "cv5_by_symbol": {
            "shrine_torii": cv_torii,
            "temple_manji": cv_manji,
            "school_bun": cv_bun,
        },
        "extant_recovered_count": len(extant_all),
        "extant_torii_count": len(extant_torii),
        "extant_manji_count": len(extant_manji),
        "extant_bun_count": len(extant_bun),
        "vanished_total_count": len(combined_vanished),
        "vanished_torii_count": len(vanished_torii),
        "vanished_manji_count": len(vanished_manji),
        "vanished_bun_count": len(vanished_bun),
        "extant_recovered": extant_all,
        "vanished_candidates": combined_vanished,
    }
    Path("historical_kyuhanzu_catalog.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("Saved Round-2 supervised historical_kyuhanzu_catalog.json & multi-symbol verification sheets!", flush=True)


if __name__ == "__main__":
    main()
