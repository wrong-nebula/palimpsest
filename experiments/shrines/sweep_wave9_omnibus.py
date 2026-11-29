"""Wave-9 Multi-Track High-Precision Omnibus Discovery Sweep (`sweep_wave9_omnibus.py`):
  - Track 1: Unlock remaining 23/47 zero-discovery prefectures (both pre-war Konjakumap / Kanto_Rapid `⛩`/`卍`/`⚒`
    at true sheet zoom `z=15/16` and map-free sub-canopy 8-octant `∴` *kofun* / `⛫` *yamajiro* monuments).
  - Track 2: Boost the 3 data-starved R11 specialist classes:
      * `linear_earthwork` (6-segment profile-correlated straight plateau `野馬土手` ramparts, `堀割道` holloways,
        and `1945 B-29 ort_USA10` defense revetments)
      * `haison_industrial` (Wave-8C pitch-black rectangular Meiji `廃村` house clusters `4..22` blocks + `石垣`
        stepped flights & relational Meiji mine charcoal-kiln / dressing-bench halos)
      * `megalith_iwakura` (8-octant 3D isolated `磐座` crystalline granite/volcanic bedrock tors via Top-Hat +
        mandatory AIST GSJ 1:200k host-lithology verification)
  - Track 3: Pure `0.01 m` (`1 cm` float) `0.5 m` (`z=18`) Open Bare-Earth LiDAR upgrade across G-Spatial portals
    (`鳥取県`, `石川県`, `富山県`, `熊本県`, `愛媛県`, `岡山県`, `広島県`, `愛知県`, `長野県`, `山形県`) + side-by-side
    `1.0 m GSI dem1a` vs `0.5 m Open LiDAR` comparison sheet.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, label as cc_label
import torch

torch.set_num_threads(1)

import sweep_wave5_exhaustive_japan as sw5
from lidar_submeter_05m import (
    SUBMETER_05M_SOURCES,
    compute_iwakura_megalith_metrics,
    compute_linear_earthwork_metrics,
    detect_prewar_hamlet_buildings,
    fetch_submeter_05m_grid,
    query_gsj_lithology,
    render_neutral_gray_hillshade,
    render_submeter_rrim,
)
from sweep_all_todo_tiers import (
    COLAB_OUT,
    _load_cjk_font,
    compute_patch_morphometrics,
    sanitize,
)
from sweep_r6_multiregion import lonlat_to_tile, tile_px_to_lonlat
from sweep_wave2_blind import CLASS_TO_KIND, WORK_DIR, load_exclusion_sets, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, pure_unbuilt_forest_ok, reverse_geocode_nationwide
from sweep_wave4c_precision_japan import _near_any, azimuthal_8octant_stats
from sweep_wave5_exhaustive_japan import RAMTileStore, vet_candidates_gsi_mvt_wave5
from sweep_wave7_zero_regions_japan import (
    build_wave6_kanji_veto_stamps,
    snap_mine_leader_arrow_portal,
)
from sweep_wave8_omnibus_japan import (
    CONFIRMED_MINE_ANCHORS,
    has_usa10_1945_aerial,
    lookup_kj_sheet,
)
from sweep_wave8b_archetypes_supplement import score_branch_b_lidar_only_r10
from sweep_wave8c_high_precision_omnibus import (
    has_anatomical_torii_glyph,
    is_true_native_1m_lidar,
    passes_achromatic_kanji_and_stamp_gate,
)
from train_multimodal_r5 import CLASSES, haversine_m, render_rrim_and_dem_grid
from train_multimodal_r8 import ALL_9_CLASSES
from train_multimodal_r9 import (
    compute_concentric_canopy_features,
    compute_moat_horikiri_banding_metrics,
)
from train_multimodal_r10 import (
    extract_r10_lidar_extra_4,
    load_r10_bundle,
    score_batch_with_r10_cpu,
)

sw5.DISK_MIN_FREE_GIB = 0.6

ALL_47_PREFS: list[str] = [
    "北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県",
    "茨城県", "栃木県", "群馬県", "埼玉県", "千葉県", "東京都", "神奈川県",
    "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県", "静岡県", "愛知県",
    "三重県", "滋賀県", "京都府", "大阪府", "兵庫県", "奈良県", "和歌山県",
    "鳥取県", "島根県", "岡山県", "広島県", "山口県",
    "徳島県", "香川県", "愛媛県", "高知県",
    "福岡県", "佐賀県", "長崎県", "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県",
]

MISSING_23_PREFS: set[str] = {
    "青森県", "岩手県", "秋田県", "福島県", "茨城県", "栃木県",
    "富山県", "石川県", "山梨県", "岐阜県", "三重県", "滋賀県",
    "京都府", "奈良県", "和歌山県", "鳥取県", "徳島県", "愛媛県",
    "高知県", "佐賀県", "熊本県", "宮崎県", "鹿児島県",
}

MISSING_PREF_BOXES: list[tuple[str, float, float, float, float]] = [
    ("青森県", 40.22, 41.56, 139.90, 141.69),
    ("岩手県", 38.75, 40.45, 140.65, 142.08),
    ("秋田県", 38.88, 40.51, 139.68, 140.99),
    ("福島県", 36.80, 37.98, 139.16, 141.05),
    ("茨城県", 35.74, 36.94, 139.68, 140.86),
    ("栃木県", 36.20, 37.16, 139.32, 140.30),
    ("富山県", 36.27, 36.98, 136.76, 137.76),
    ("石川県", 36.07, 37.56, 136.24, 137.37),
    ("山梨県", 35.17, 35.98, 138.18, 139.14),
    ("岐阜県", 35.13, 36.47, 136.27, 137.66),
    ("三重県", 33.72, 35.22, 135.85, 136.99),
    ("滋賀県", 34.79, 35.71, 135.76, 136.46),
    ("京都府", 34.71, 35.78, 134.85, 136.06),
    ("奈良県", 33.86, 34.76, 135.54, 136.23),
    ("和歌山県", 33.43, 34.39, 135.06, 136.01),
    ("鳥取県", 35.05, 35.62, 133.13, 134.52),
    ("徳島県", 33.54, 34.26, 133.65, 134.82),
    ("高知県", 32.70, 33.89, 132.48, 134.32),
    ("愛媛県", 32.89, 34.30, 132.01, 133.70),
    ("佐賀県", 32.95, 33.62, 129.74, 130.54),
    ("熊本県", 32.09, 33.19, 130.08, 131.33),
    ("宮崎県", 31.36, 32.84, 130.70, 131.89),
    ("鹿児島県", 30.99, 32.20, 130.10, 131.22),
]

STAGE1_VERDICTS: dict[str, tuple[str, str]] = {}


def _guess_missing_pref(lat: float, lon: float) -> str | None:
    for pref, la0, la1, lo0, lo1 in MISSING_PREF_BOXES:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return pref
    return None


def _in_05m_box(lat: float, lon: float) -> str:
    for la0, la1, lo0, lo1, sid, _, _ in SUBMETER_05M_SOURCES:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return sid
    return ""


def _kj_zoom(kj_index: dict, rf: str, ep: str) -> int:
    for rec in kj_index.get(rf, []):
        if rec.get("ep") == ep:
            return int(rec.get("z", 16))
    return 16 if ep == "2man" else 15


def _achromatic_ink60_any_zoom(
    store: RAMTileStore, lat: float, lon: float, rf: str, ep: str, kj_index: dict
) -> np.ndarray | None:
    """Extract chroma-suppressed `(60, 60)` black ink normalized to `z=16` scale (`30x30 -> 60x60` when `z=15`)."""
    if ep == "kanto_rapid" or rf == "kanto_rapid":
        z_h = 16
        url_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
    else:
        z_h = _kj_zoom(kj_index, rf, ep)
        url_fn = lambda z, x, y, rf=rf, ep=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - 1 - y}.png"
    if z_h == 15:
        rgb30 = store.crop_xyz_rgb(url_fn, lat, lon, 15, 30)
        rgb = np.array(Image.fromarray(rgb30).resize((60, 60), Image.Resampling.BILINEAR))
    else:
        rgb = store.crop_xyz_rgb(url_fn, lat, lon, z_h, 60)
    if float(rgb.std()) < 4.0 or float(rgb.mean()) > 252.5:
        return None
    r_f, g_f, b_f = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
    chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
    ink = np.clip((172.0 - lum) / 120.0, 0.0, 1.0)
    chroma_cap = 36.0 if (ep == "kanto_rapid" or rf == "kanto_rapid") else 44.0
    ink[chroma > chroma_cap] *= 0.10
    return ink


def _gsi_std_center_clean(store: RAMTileStore, lat: float, lon: float, veto_river: bool = False) -> bool:
    """Reject candidates where GSI `std` (`z=16`) shows pitch-black modern buildings/kanji, dashed trails,
    or solid symbol/boundary lines inside the `48x48` (`~91 m`, >`42 m` reticle) box, or densified MVT
    `road`/`railway`/`structurel`/`wstrline`/`admibdry`/`building` within `44 m` (`river` within `65 m`)."""
    std = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png",
        lat,
        lon,
        z=16,
        size=88,
    )
    box = std[20:68, 20:68]
    r = box[:, :, 0].astype(np.float32)
    g = box[:, :, 1].astype(np.float32)
    b = box[:, :, 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    if int(np.sum((lum < 76.0) & (chroma < 22.0))) >= 4:
        return False
    # Reject dark-grey trail dashes / lines / outlines while sparing tiny 3x4 conifer `ʌ` icons (`lum~100`)
    lbl, n_cc = cc_label((lum < 108.0) & (chroma < 22.0))
    for k in range(1, n_cc + 1):
        ys, xs = np.where(lbl == k)
        h_c, w_c = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
        if int(ys.size) >= 11 or max(h_c, w_c) >= 6:
            return False
    n_tiles = float(1 << 16)
    xf = (lon + 180.0) / 360.0 * n_tiles
    lat_r = math.radians(lat)
    yf = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n_tiles
    tx, ty = int(xf), int(yf)
    fx_c, fy_c = xf - tx, yf - ty
    dys = [-1, 0] if fy_c < 0.18 else ([0, 1] if fy_c > 0.82 else [0])
    dxs = [-1, 0] if fx_c < 0.18 else ([0, 1] if fx_c > 0.82 else [0])
    base_layers = {"road", "railway", "structurel", "wstrline", "admibdry", "building"}
    want_layers = (base_layers | {"river"}) if veto_river else base_layers
    for dy in dys:
        for dx in dxs:
            x16, y16 = tx + dx, ty + dy
            raw = store.fetch_bytes(f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/16/{x16}/{y16}.pbf")
            if not raw:
                continue
            try:
                layers = sw5.parse_mvt(raw, want_layers)
            except Exception:
                continue
            for lname in base_layers:
                for f in layers.get(lname, []):
                    pts = f["pts"]
                    if len(pts) == 1:
                        lo_p, la_p = tile_px_to_lonlat(x16, y16, pts[0][0] * 256.0, pts[0][1] * 256.0, 16)
                        if haversine_m(lat, lon, la_p, lo_p) <= 44.0:
                            return False
                    for i in range(len(pts) - 1):
                        x0, y0 = pts[i]
                        x1, y1 = pts[i + 1]
                        if max(x0, x1) < -0.05 or min(x0, x1) > 1.05 or max(y0, y1) < -0.05 or min(y0, y1) > 1.05:
                            continue
                        for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                            lo_p, la_p = tile_px_to_lonlat(
                                x16, y16, (x0 + (x1 - x0) * t) * 256.0, (y0 + (y1 - y0) * t) * 256.0, 16
                            )
                            if haversine_m(lat, lon, la_p, lo_p) <= 44.0:
                                return False
            if veto_river:
                for f in layers.get("river", []):
                    pts = f["pts"]
                    for i in range(len(pts) - 1):
                        x0, y0 = pts[i]
                        x1, y1 = pts[i + 1]
                        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                            lo_p, la_p = tile_px_to_lonlat(
                                x16, y16, (x0 + (x1 - x0) * t) * 256.0, (y0 + (y1 - y0) * t) * 256.0, 16
                            )
                            if haversine_m(lat, lon, la_p, lo_p) <= 65.0:
                                return False
    return True


def _clean_unstriped_dem(elev_192: np.ndarray) -> bool:
    """Reject horizontal or vertical DEM scanline/flightline corduroy striping via both 1-px diff ratio
    AND 2D Hann-windowed FFT axis-aligned high-frequency power ratio (catches subtle single/dual-axis striping)."""
    sub = elev_192[20:172, 20:172].astype(np.float32)
    hp1 = sub - gaussian_filter(sub, sigma=1.15)
    hy = float(np.mean(np.abs(np.diff(hp1, axis=0))))
    hx = float(np.mean(np.abs(np.diff(hp1, axis=1))))
    if hx < 1e-4 or hy < 1e-4 or not (0.74 <= (hy / hx) <= 1.35):
        return False
    hp2 = sub - gaussian_filter(sub, sigma=1.65)
    n = sub.shape[0]
    w1 = np.hanning(n).astype(np.float32)
    f2 = np.abs(np.fft.fftshift(np.fft.fft2((hp2 - float(np.mean(hp2))) * np.outer(w1, w1)))) ** 2
    cy = n // 2
    yy, xx = np.ogrid[:n, :n]
    rr = np.hypot(yy - cy, xx - cy)
    ring = (rr >= n * 0.09) & (rr <= n * 0.46)
    ax_y = ring & (np.abs(xx - cy) <= 1)
    ax_x = ring & (np.abs(yy - cy) <= 1)
    off_ax = ring & (np.abs(xx - cy) >= 5) & (np.abs(yy - cy) >= 5)
    off_mean = float(np.mean(f2[off_ax])) + 1e-9
    ry_mean = float(np.mean(f2[ax_y])) / off_mean
    rx_mean = float(np.mean(f2[ax_x])) / off_mean
    ry_max = float(np.max(f2[ax_y])) / off_mean
    rx_max = float(np.max(f2[ax_x])) / off_mean
    return max(ry_mean, rx_mean) <= 3.85 and max(ry_max, rx_max) <= 44.0


def _azimuthal_16ray_circularity(elev_192: np.ndarray, span_m: float = 300.0) -> tuple[float, float, float, int]:
    """Sample 16 azimuths (`every 22.5 deg`) at `r = 16 m` and `r = 28 m` around `(96, 96)` to reject
    narrow ridge spines and 3-way Y-ridge junctions that slip between `45 deg` 8-octant rays."""
    n = elev_192.shape[0]
    c = n // 2
    cell_m = float(span_m) / float(n)
    zc = float(elev_192[c, c])
    r16 = 16.0 / cell_m
    r28 = 28.0 / cell_m
    d16: list[float] = []
    d28: list[float] = []
    for k in range(16):
        ang = k * (math.pi / 8.0)
        y1 = min(n - 1, max(0, int(round(c + r16 * math.sin(ang)))))
        x1 = min(n - 1, max(0, int(round(c + r16 * math.cos(ang)))))
        y2 = min(n - 1, max(0, int(round(c + r28 * math.sin(ang)))))
        x2 = min(n - 1, max(0, int(round(c + r28 * math.cos(ang)))))
        d16.append(zc - float(elev_192[y1, x1]))
        d28.append(zc - float(elev_192[y2, x2]))
    cv28 = float(np.std(d28)) / (max(0.25, float(np.mean(d28))) + 1e-6)
    n14_drop = sum(1 for v in d28 if v >= 0.90)
    return min(d16), min(d28), cv28, n14_drop


def _fetch_hist_panel(store: RAMTileStore, c: dict, kj_index: dict, z: int, sz: int) -> np.ndarray:
    la = float(c.get("symbol_glyph_lat", c["lat"]))
    lo = float(c.get("symbol_glyph_lon", c["lon"]))
    ep = str(c.get("epoch") or "none")
    rf = str(c.get("region_folder") or "")
    h_ov = c.get("hist_url_override")
    if h_ov:
        return store.crop_xyz_rgb(lambda zz, xx, yy: h_ov.format(z=zz, x=xx, y=yy), la, lo, z=min(z, 16), size=sz)
    if ep == "kanto_rapid" or rf == "kanto_rapid":
        return store.crop_xyz_rgb(
            lambda zz, xx, yy: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{zz}/{xx}/{yy}.png",
            la,
            lo,
            z=min(z, 17),
            size=sz,
        )
    if rf and rf != "japan_lidar" and ep != "none":
        z_kj = _kj_zoom(kj_index, rf, ep)
        return store.crop_xyz_rgb(
            lambda zz, xx, yy, rf=rf, ep=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{zz}/{xx}/{(1 << zz) - 1 - yy}.png",
            la,
            lo,
            z=min(z, z_kj),
            size=sz,
        )
    return store.crop_xyz_rgb(
        lambda zz, xx, yy: f"https://cyberjapandata.gsi.go.jp/xyz/std/{zz}/{xx}/{yy}.png",
        float(c["lat"]),
        float(c["lon"]),
        z=min(z, 16),
        size=sz,
    )


def _fetch_best_lidar_rrim_and_gray(
    store: RAMTileStore, la: float, lo: float, span_m: float = 220.0, sz: int = 240
) -> tuple[Image.Image, Image.Image, float]:
    el_05m, _, _ = fetch_submeter_05m_grid(store, la, lo, span_m=span_m, grid_n=320)
    if el_05m is not None:
        rr = Image.fromarray(render_submeter_rrim(el_05m, span_m=span_m)).resize((sz, sz), Image.Resampling.BILINEAR)
        gr = Image.fromarray(render_neutral_gray_hillshade(el_05m, span_m=span_m)).resize((sz, sz), Image.Resampling.BILINEAR)
        return rr, gr, 0.5
    rr_np, el_1m, _, _, _ = render_rrim_and_dem_grid(store, la, lo, span_m=span_m, strict_1m=True)
    rr = Image.fromarray(rr_np).resize((sz, sz), Image.Resampling.BILINEAR)
    gr = Image.fromarray(render_neutral_gray_hillshade(el_1m, span_m=span_m)).resize((sz, sz), Image.Resampling.BILINEAR)
    return rr, gr, 1.0


def render_wave9_qa_sheet(
    store: RAMTileStore, cands: list[dict], kj_index: dict, out_png: Path, title: str
) -> None:
    """5-column CJK QA contact sheet supporting pure `0.5 m` Open LiDAR and `1.0 m` GSI `dem1a_png`."""
    if not cands:
        return
    tsz = 232
    pad = 12
    hdr_h = 44
    top_h = 40
    cols = 5
    w_tot = pad + cols * (tsz + pad)
    h_tot = top_h + pad + len(cands) * (tsz + hdr_h + pad)
    canvas = Image.new("RGB", (w_tot, h_tot), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font_b = _load_cjk_font(14)
    font_s = _load_cjk_font(12)

    draw.text((pad, 11), title, fill=(242, 244, 248), font=font_b)

    for idx, c in enumerate(cands):
        la, lo = float(c["lat"]), float(c["lon"])
        y0 = top_h + pad + idx * (tsz + hdr_h + pad)
        m = c.get("metrics", {})
        hdr = (
            f"{c['code']} [{c.get('prefecture','')}] {c['predicted_class']} ({c.get('track_id','')}) "
            f"res={m.get('lidar_res_m',1.0)}m score={c['score']:.3f} ({la:.5f}, {lo:.5f}) · {c.get('site_name','')[:44]}"
        )
        draw.text((pad, y0 + 6), hdr, fill=(235, 238, 244), font=font_s)

        im_hist = Image.fromarray(_fetch_hist_panel(store, c, kj_index, z=16, sz=tsz))
        im_rr, im_gr, eff_res = _fetch_best_lidar_rrim_and_gray(store, la, lo, span_m=220.0, sz=tsz)
        im_ort = Image.fromarray(
            store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
                la,
                lo,
                z=18,
                size=tsz,
            )
        )
        im_std = Image.fromarray(
            store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png",
                la,
                lo,
                z=16,
                size=tsz,
            )
        )

        panels = [
            (im_hist, f"Pre-War / Context ({c.get('epoch','none')})"),
            (im_rr, f"{eff_res}m Bare-Earth RRIM (220m)"),
            (im_gr, f"{eff_res}m Neutral Hillshade (220m)"),
            (im_ort, "Modern z=18 Canopy"),
            (im_std, "Modern GSI Topo (Veto)"),
        ]
        for j, (im_p, cap) in enumerate(panels):
            x0 = pad + j * (tsz + pad)
            dp = ImageDraw.Draw(im_p)
            cx = tsz // 2
            dp.ellipse((cx - 22, cx - 22, cx + 22, cx + 22), outline=(250, 204, 21), width=2)
            dp.rectangle((4, 4, 214, 22), fill=(12, 14, 18))
            dp.text((8, 5), cap, fill=(222, 228, 236), font=font_s)
            canvas.paste(im_p, (x0, y0 + hdr_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def render_wave9_zoom_sheet(store: RAMTileStore, cands: list[dict], kj_index: dict, out_png: Path) -> None:
    """Close-up `140 m` zoom loupe sheet (`0.5 m` / `1.0 m` LiDAR + glyph loupe + z=18 canopy)."""
    if not cands:
        return
    tsz = 224
    pad = 12
    hdr_h = 34
    cols = 4
    w_tot = pad + cols * (tsz + pad)
    h_tot = pad + len(cands) * (tsz + hdr_h + pad)
    canvas = Image.new("RGB", (w_tot, h_tot), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    font_s = _load_cjk_font(12)

    for idx, c in enumerate(cands):
        la, lo = float(c["lat"]), float(c["lon"])
        y0 = pad + idx * (tsz + hdr_h + pad)
        draw.text(
            (pad, y0 + 8),
            f"ZOOM 140m: {c['code']} [{c.get('prefecture','')}] {c['predicted_class']} ({la:.5f}, {lo:.5f})",
            fill=(235, 238, 244),
            font=font_s,
        )
        im_hist = Image.fromarray(_fetch_hist_panel(store, c, kj_index, z=17, sz=112)).resize((tsz, tsz), Image.Resampling.NEAREST)
        im_rr, im_gr, eff_res = _fetch_best_lidar_rrim_and_gray(store, la, lo, span_m=140.0, sz=tsz)
        im_ort = Image.fromarray(
            store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
                la,
                lo,
                z=18,
                size=148,
            )
        ).resize((tsz, tsz), Image.Resampling.BILINEAR)

        for j, (im_p, cap) in enumerate(
            [
                (im_hist, "2x Map Loupe"),
                (im_rr, f"140m Zoom {eff_res}m RRIM"),
                (im_gr, f"140m Zoom {eff_res}m Gray"),
                (im_ort, "140m Zoom z=18 Canopy"),
            ]
        ):
            x0 = pad + j * (tsz + pad)
            dp = ImageDraw.Draw(im_p)
            cx = tsz // 2
            dp.ellipse((cx - 24, cx - 24, cx + 24, cx + 24), outline=(56, 189, 248), width=2)
            dp.rectangle((4, 4, 198, 22), fill=(12, 14, 18))
            dp.text((8, 5), cap, fill=(222, 228, 236), font=font_s)
            canvas.paste(im_p, (x0, y0 + hdr_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def render_submeter_comparison_sheet(
    store: RAMTileStore,
    submeter_cands: list[dict],
    out_png: Path,
) -> None:
    """Render side-by-side `1.0 m GSI dem1a` vs pure `0.01 m`-encoded `0.5 m Open Bare-Earth LiDAR`."""
    if not submeter_cands:
        return
    tile_sz = 260
    pad = 16
    hdr_h = 46
    cols = 4
    w_tot = pad + cols * (tile_sz + pad)
    h_tot = pad + len(submeter_cands) * (tile_sz + hdr_h + pad)
    canvas = Image.new("RGB", (w_tot, h_tot), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = _load_cjk_font(13)

    for idx, c in enumerate(submeter_cands):
        la, lo = float(c["lat"]), float(c["lon"])
        y0 = pad + idx * (tile_sz + hdr_h + pad)
        lbl = (
            f"{c['code']} [{c.get('prefecture','')}] {c['predicted_class']} · "
            f"src={c.get('metrics',{}).get('dem05m_source','0.5m')} ({la:.5f}, {lo:.5f})"
        )
        draw.text((pad, y0 + 8), lbl, fill=(235, 238, 244), font=font)

        _, el_1m, _, tier1m, cov1m = render_rrim_and_dem_grid(store, la, lo, span_m=180.0, strict_1m=True)
        el_05m, _, _ = fetch_submeter_05m_grid(store, la, lo, span_m=180.0, grid_n=360)
        if el_05m is None:
            el_05m = el_1m
        if tier1m < 0.9 or cov1m < 0.5:
            # Downsample 0.5m to 1.0m (180x180) to show true 1.0m vs 0.5m sampling resolution contrast
            el_1m = np.array(
                Image.fromarray(el_05m, mode="F").resize((180, 180), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )

        hs_1m = Image.fromarray(render_neutral_gray_hillshade(el_1m, span_m=180.0)).resize(
            (tile_sz, tile_sz), Image.Resampling.BILINEAR
        )
        hs_05m = Image.fromarray(render_neutral_gray_hillshade(el_05m, span_m=180.0)).resize(
            (tile_sz, tile_sz), Image.Resampling.BILINEAR
        )
        rr_05m = Image.fromarray(render_submeter_rrim(el_05m, span_m=180.0)).resize(
            (tile_sz, tile_sz), Image.Resampling.BILINEAR
        )
        ort = Image.fromarray(
            store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
                la,
                lo,
                z=18,
                size=tile_sz,
            )
        )

        panels = [
            (hs_1m, "1.0m Baseline DEM (180m)"),
            (hs_05m, "0.5m Open LiDAR Hillshade (180m)"),
            (rr_05m, "0.5m Open LiDAR RRIM (180m)"),
            (ort, "Modern z=18 Closed Canopy"),
        ]
        for j, (im_p, sub_t) in enumerate(panels):
            x0 = pad + j * (tile_sz + pad)
            dp = ImageDraw.Draw(im_p)
            cx = tile_sz // 2
            dp.ellipse((cx - 22, cx - 22, cx + 22, cx + 22), outline=(250, 204, 21), width=2)
            dp.rectangle((4, 4, 238, 24), fill=(12, 14, 18))
            dp.text((8, 5), sub_t, fill=(220, 226, 236), font=font)
            canvas.paste(im_p, (x0, y0 + hdr_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> None:
    t0 = time.time()
    excl_pts, veto_pts = load_exclusion_sets()
    for prev_fn in (
        "wave3_japan_detections.json",
        "wave3b_symbols_detections.json",
        "wave4a_west_japan_detections.json",
        "wave4b_east_north_japan_detections.json",
        "wave4c_precision_japan_detections.json",
        "wave5_exhaustive_japan_detections.json",
        "wave6_monochrome_and_trench_detections.json",
        "wave7_zero_regions_detections.json",
        "wave8_omnibus_detections.json",
    ):
        p_prev = COLAB_OUT / prev_fn
        if p_prev.exists():
            for c in json.loads(p_prev.read_text()).get("candidates", []):
                pt = (float(c["lat"]), float(c["lon"]))
                if c.get("qa_status") == "FAIL":
                    veto_pts.append(pt)
                else:
                    excl_pts.append(pt)

    hn_r1 = COLAB_OUT / "wave9_hard_negatives_r1.json"
    if hn_r1.exists():
        for c in json.loads(hn_r1.read_text()).get("hard_negatives", []):
            veto_pts.append((float(c["lat"]), float(c["lon"])))

    def _ok_pt(la: float, lo: float) -> bool:
        return not (_near_any(la, lo, excl_pts, 230.0) or _near_any(la, lo, veto_pts, 200.0))

    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geocode_cache: dict = {}

    s1_raw = json.loads((WORK_DIR / "wave5_stage1_raw_peaks.json").read_text())["peaks"]
    s1_mono = json.loads((WORK_DIR / "wave5_stage1_kj_monochrome_peaks.json").read_text())["peaks"]
    s1_mm = json.loads((WORK_DIR / "wave6_stage1_manji_mine_peaks.json").read_text())["peaks"]
    s2_peaks = json.loads((WORK_DIR / "wave5_stage2_raw_peaks.json").read_text())["peaks"]
    haison_file = WORK_DIR / "wave9_haison_seeds.json"
    haison_raw = json.loads(haison_file.read_text())["peaks"] if haison_file.exists() else []

    store = RAMTileStore(max_mem_items=24)
    veto_stamps = build_wave6_kanji_veto_stamps(store)

    # ------------------------------------------------------------------
    # Build Candidate Pools for Track 1 (Zero-23 Prefs), Track 2 (R11 Specialists), Track 3 (0.5m)
    # ------------------------------------------------------------------
    t1_by_pref: dict[str, list[dict]] = defaultdict(list)
    haison_seed_pool: list[dict] = []

    for p in s1_raw + s1_mono:
        la, lo = float(p["lat"]), float(p["lon"])
        zn = float(p.get("zncc", p.get("score", 0.0)))
        ep = str(p.get("epoch_hit") or "00")
        min_z = 0.585 if ep == "kanto_rapid" else 0.592
        if zn < min_z or not _ok_pt(la, lo):
            continue
        pref_g = p.get("zero_pref") or _guess_missing_pref(la, lo)
        rf = str(p.get("region_folder") or "")
        item = {
            "lat": la,
            "lon": lo,
            "zncc": zn,
            "score": zn + (0.04 if _in_05m_box(la, lo) else 0.0),
            "rf": rf,
            "ep": ep,
            "prior_cls": "shrine_torii",
            "pref_guess": pref_g or "",
        }
        if pref_g in MISSING_23_PREFS or ep == "kanto_rapid" or _in_05m_box(la, lo):
            t1_by_pref[pref_g or "千葉県"].append(item)

    for p in s1_mm:
        la, lo = float(p["lat"]), float(p["lon"])
        zn = float(p.get("zncc", p.get("score", 0.0)))
        sym_cls = str(p.get("sym_cls") or "temple_manji")
        min_zn = 0.578 if sym_cls == "mine_quarry" else 0.598
        if zn < min_zn or not _ok_pt(la, lo):
            continue
        pref_g = p.get("zero_pref") or _guess_missing_pref(la, lo)
        rf = str(p.get("region_folder") or "")
        ep = str(p.get("epoch_hit") or "00")
        item = {
            "lat": la,
            "lon": lo,
            "zncc": zn,
            "score": zn + (0.05 if sym_cls == "mine_quarry" else 0.0) + (0.04 if _in_05m_box(la, lo) else 0.0),
            "rf": rf,
            "ep": ep,
            "prior_cls": sym_cls,
            "pref_guess": pref_g or "",
        }
        if pref_g in MISSING_23_PREFS or _in_05m_box(la, lo):
            t1_by_pref[pref_g or "兵庫県"].append(item)

    for h in haison_raw:
        la, lo = float(h["lat"]), float(h["lon"])
        if not _ok_pt(la, lo):
            continue
        haison_seed_pool.append(
            {
                "lat": la,
                "lon": lo,
                "zncc": 0.0,
                "score": float(h.get("score", 0.78)) + (0.04 if _in_05m_box(la, lo) else 0.0),
                "rf": str(h.get("region_folder") or ""),
                "ep": str(h.get("epoch_hit") or "00"),
                "prior_cls": "haison_industrial",
                "pref_guess": str(h.get("zero_pref") or _guess_missing_pref(la, lo) or ""),
            }
        )

    t1_pool: list[dict] = []
    for pref, lst in sorted(t1_by_pref.items()):
        lst.sort(key=lambda x: -x["score"])
        t1_pool.extend(spatial_nms(lst, 220.0)[:28])

    haison_seed_pool.sort(key=lambda x: -x["score"])
    haison_pool = spatial_nms(haison_seed_pool, 320.0)[:65]

    # Map-free / Specialist Stage-2 pools (Zero-23 8-octant monuments, Plateau Linear, 8-Octant Iwakura, 0.5m, Mine Halo)
    s2_zero_by_pref: dict[str, list[dict]] = defaultdict(list)
    s2_linear: list[dict] = []
    s2_iwakura: list[dict] = []
    s2_submeter05: list[dict] = []
    s2_mine_halo: list[dict] = []

    for p in s2_peaks:
        la, lo = float(p["lat"]), float(p["lon"])
        sc = float(p["score"])
        kh = str(p.get("kind_hint") or "monument")
        if not _ok_pt(la, lo):
            continue
        sid05 = _in_05m_box(la, lo)
        pref_g = p.get("zero_pref") or _guess_missing_pref(la, lo)

        # Relational Mine Constellation Halo (`160..1650 m` around QA-PASS Meiji mines)
        if kh in ("monument", "kiln_pit") and sc <= 11.5:
            for m_name, m_la, m_lo, m_rf, m_ep in CONFIRMED_MINE_ANCHORS:
                dm = haversine_m(la, lo, m_la, m_lo)
                if 160.0 <= dm <= 1650.0:
                    s2_mine_halo.append(
                        {
                            "lat": la,
                            "lon": lo,
                            "raw_s": sc,
                            "score": (18.0 if kh == "kiln_pit" else 0.0) + sc + (0.5 if sid05 else 0.0),
                            "tag": "mine_halo",
                            "mine_anchor": m_name,
                            "mine_dist_m": round(dm),
                            "mine_rf": m_rf,
                            "mine_ep": m_ep,
                            "pref_guess": pref_g or "",
                            "sid05": sid05,
                        }
                    )
                    break

        if kh in ("linear", "plateau_linear", "plateau_linear_clean"):
            raw_l = sc - 52.0 if sc >= 45.0 else sc
            if 0.70 <= raw_l <= 4.90:
                base_l_sc = 32.0 if kh == "plateau_linear_clean" else (18.0 if kh == "plateau_linear" else 8.0)
                s2_linear.append(
                    {
                        "lat": la,
                        "lon": lo,
                        "raw_s": raw_l,
                        "score": base_l_sc - abs(raw_l - 2.05) + (0.6 if sid05 else 0.0),
                        "tag": "linear",
                        "pref_guess": pref_g or "",
                        "sid05": sid05,
                    }
                )
        elif kh in ("iwakura", "iwakura_clean"):
            s2_iwakura.append(
                {
                    "lat": la,
                    "lon": lo,
                    "raw_s": sc,
                    "score": (40.0 if kh == "iwakura_clean" else 0.0) + sc + (0.8 if sid05 else 0.0),
                    "tag": "iwakura",
                    "pref_guess": pref_g or "",
                    "sid05": sid05,
                }
            )
        elif kh in ("monument", "mvt_clean_monument", "hann_clean_monument"):
            raw_m = sc - 55.0 if sc >= 45.0 else sc
            base_m_sc = 34.0 if kh == "hann_clean_monument" else (20.0 if kh == "mvt_clean_monument" else 10.5)
            if pref_g in MISSING_23_PREFS and 1.95 <= raw_m <= 10.6:
                s2_zero_by_pref[pref_g].append(
                    {
                        "lat": la,
                        "lon": lo,
                        "raw_s": raw_m,
                        "score": base_m_sc - abs(raw_m - 4.15) + (0.6 if sid05 else 0.0),
                        "tag": "zero_monument",
                        "pref_guess": pref_g,
                        "sid05": sid05,
                    }
                )
            if sid05 and 1.95 <= raw_m <= 10.6:
                s2_submeter05.append(
                    {
                        "lat": la,
                        "lon": lo,
                        "raw_s": raw_m,
                        "score": base_m_sc - abs(raw_m - 4.15),
                        "tag": "submeter_05m",
                        "pref_guess": pref_g or "",
                        "sid05": sid05,
                    }
                )

    t23_pool: list[dict] = []
    for pref, lst in sorted(s2_zero_by_pref.items()):
        lst.sort(key=lambda x: -x["score"])
        t23_pool.extend(spatial_nms(lst, 260.0)[:48])

    for lst, cap in ((s2_submeter05, 110), (s2_linear, 190), (s2_iwakura, 110), (s2_mine_halo, 75)):
        lst.sort(key=lambda x: -x["score"])
        t23_pool.extend(spatial_nms(lst, 260.0)[:cap])

    print(
        f"[Wave-9] Seed pools: Track1-Symbols={len(t1_pool)} (across {len(t1_by_pref)} prefs), "
        f"Haison-Seeds={len(haison_pool)}, Track2/3-LiDAR={len(t23_pool)} (zero_prefs_s2={len(s2_zero_by_pref)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage A: Verify Track-1 Pre-War Symbols + Track-2B Haison Hamlets
    # ------------------------------------------------------------------
    combined_sym_pool = spatial_nms(t1_pool + haison_pool, 180.0)

    def _precheck_sym(p: dict) -> dict | None:
        la, lo = p["lat"], p["lon"]
        rf, ep, pr = p["rf"], p["ep"], p["prior_cls"]
        sym_la, sym_lo = la, lo
        if pr == "mine_quarry" and ep != "kanto_rapid":
            snap_res = snap_mine_leader_arrow_portal(store, sym_la, sym_lo, rf, ep)
            if snap_res is None:
                return None
            la, lo = float(snap_res[0]), float(snap_res[1])
        elif pr != "haison_industrial":
            ink60 = _achromatic_ink60_any_zoom(store, la, lo, rf, ep, kj_index)
            if ink60 is None or not passes_achromatic_kanji_and_stamp_gate(ink60, veto_stamps):
                return None
            if pr == "shrine_torii":
                if not has_anatomical_torii_glyph(ink60, veto_stamps):
                    return None
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
        if not ok_f or p90 > 136.0:
            return None
        if not _gsi_std_center_clean(store, la, lo):
            return None
        return dict(p, lat=la, lon=lo, sym_lat=sym_la, sym_lon=sym_lo, forest_p90=round(float(p90), 1))

    with ThreadPoolExecutor(max_workers=2) as ex:
        sym_canopy = [r for r in ex.map(_precheck_sym, combined_sym_pool) if r is not None]
    store.flush_ram()
    sym_mvt = vet_candidates_gsi_mvt_wave5(sym_canopy, store)
    print(f"[Wave-9] Pre-war symbol/haison canopy+GSI-std-clean={len(sym_canopy)} -> MVT-clean={len(sym_mvt)}", flush=True)

    def _verify_sym_lidar(p: dict) -> dict | None:
        la, lo = p["lat"], p["lon"]
        rf, ep, pr = p["rf"], p["ep"], p["prior_cls"]
        el_05m, cov05, sid05 = fetch_submeter_05m_grid(store, la, lo, span_m=300.0, grid_n=300)
        if el_05m is not None:
            pil_192 = Image.fromarray(el_05m, mode="F").resize((192, 192), Image.Resampling.BICUBIC)
            elev_192 = np.array(pil_192, dtype=np.float32)
            tier, cov1, res_m = 1.0, cov05, 0.5
        else:
            if not is_true_native_1m_lidar(store, la, lo):
                return None
            _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
            if tier < 0.9 or cov1 < 0.94 or float(wat_192[74:118, 74:118].mean()) > 0.008:
                return None
            res_m = 1.0

        if not _clean_unstriped_dem(elev_192):
            return None

        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
        min_fm = 0.68 if pr == "haison_industrial" else 0.75
        min_fo = 0.50 if pr == "haison_industrial" else 0.54
        if b_ret > 0.038 or f_ret < 0.88 or f_mid < min_fm or f_out < min_fo:
            return None

        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        max_fs = 0.22 if pr == "haison_industrial" else 0.15
        if r9_m["hv_banding_aniso"] > 1.40 or r9_m["flat_step_frac"] > max_fs:
            return None
        if pr != "mine_quarry":
            c_pit_drop = float(np.median(elev_192[90:103, 90:103]) - np.min(elev_192[93:100, 93:100]))
            if c_pit_drop > 0.85:
                return None

        m = compute_patch_morphometrics(elev_192, 300.0)
        p99_s, _, stepped_benches, _ = [float(x) for x in extract_r10_lidar_extra_4(elev_192, tier, 300.0)]
        if p99_s > 54.0:
            return None

        n_bldg = detect_prewar_hamlet_buildings(store, p["sym_lat"], p["sym_lon"], rf, ep)
        lin_m = compute_linear_earthwork_metrics(el_05m if el_05m is not None else elev_192, span_m=300.0)

        is_haison = (
            (pr == "haison_industrial" or n_bldg >= 4)
            and 4 <= n_bldg <= 22
            and int(round(stepped_benches)) >= 3
            and m["pad_slope_deg"] <= 15.8
            and 14.5 <= m["scarp_p90_deg"] <= 42.5
        )
        if pr == "haison_industrial" and not is_haison:
            return None

        if not is_haison:
            if pr == "mine_quarry":
                if not (m["annular_pit_m"] >= 1.00 or m["dog_dome_m"] >= 1.80 or abs(r9_m["moat_depth_m"]) >= 0.60):
                    return None
            else:
                if m["pad_slope_deg"] > 17.5 or m["scarp_p90_deg"] < 15.0 or (m["dog_dome_m"] < 1.35 and stepped_benches < 4):
                    return None

        m.update(
            {
                "zncc_peak": round(float(p["zncc"]), 4),
                "dem1a_cov": round(float(cov1), 3),
                "lidar_res_m": res_m,
                "dem05m_source": sid05,
                "elev_m": round(float(elev_192[96, 96]), 2),
                "stepped_benches": int(round(stepped_benches)),
                "meiji_bldg_cnt": int(n_bldg),
                "holloway_depth_m": lin_m["holloway_depth_m"],
                "moat_depth_m": round(float(r9_m["moat_depth_m"]), 3),
                "horikiri_max_m": round(float(r9_m["horikiri_max_m"]), 3),
            }
        )
        eff_cls = "haison_industrial" if is_haison else pr
        return {
            "lat": la,
            "lon": lo,
            "symbol_glyph_lat": p["sym_lat"],
            "symbol_glyph_lon": p["sym_lon"],
            "region_folder": rf,
            "region_short": rf.upper(),
            "epoch": ep,
            "prior_cls": eff_cls,
            "is_haison": is_haison,
            "metrics": m,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        sym_verified = [r for r in ex.map(_verify_sym_lidar, sym_mvt) if r is not None]
    store.flush_ram()
    print(f"[Wave-9] Verified native-LiDAR pre-war symbol / haison candidates={len(sym_verified)}", flush=True)

    # ------------------------------------------------------------------
    # Stage B: Verify Track-2 Specialists (`linear`, `iwakura`, `haison`) + Zero-Pref 8-Octant / 0.5m Monuments
    # ------------------------------------------------------------------
    def _precheck_t23(p: dict) -> dict | None:
        ok_f, p90 = pure_unbuilt_forest_ok(store, p["lat"], p["lon"])
        if not ok_f or p90 > 136.0:
            return None
        if not _gsi_std_center_clean(store, p["lat"], p["lon"]):
            return None
        return dict(p, forest_p90=round(float(p90), 1))

    with ThreadPoolExecutor(max_workers=2) as ex:
        t23_canopy = [r for r in ex.map(_precheck_t23, t23_pool) if r is not None]
    store.flush_ram()
    t23_mvt = vet_candidates_gsi_mvt_wave5(t23_canopy, store)
    print(f"[Wave-9] Track-2/3 canopy+GSI-std-clean={len(t23_canopy)} -> MVT-clean={len(t23_mvt)}", flush=True)

    def _verify_t23_lidar(p: dict) -> dict | None:
        la, lo = float(p["lat"]), float(p["lon"])
        tag = p["tag"]

        el_05m, cov05, sid05 = fetch_submeter_05m_grid(store, la, lo, span_m=300.0, grid_n=300)
        if el_05m is not None:
            elev_192 = np.array(
                Image.fromarray(el_05m, mode="F").resize((192, 192), Image.Resampling.BICUBIC),
                dtype=np.float32,
            )
            tier, cov1, res_m = 1.0, cov05, 0.5
        else:
            if not is_true_native_1m_lidar(store, la, lo):
                return None
            _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
            if tier < 0.9 or cov1 < 0.94 or float(wat_192[72:120, 72:120].mean()) > 0.008:
                return None
            res_m = 1.0

        # Apex re-centering onto LOCAL DoG PROMINENCE (never raw elevation!)
        if tag in ("zero_monument", "submeter_05m", "iwakura"):
            sigma_rc = 1.8 if tag == "iwakura" else 4.2
            dog_rc = gaussian_filter(elev_192, sigma=sigma_rc) - gaussian_filter(elev_192, sigma=sigma_rc * 3.4)
            dy, dx = np.unravel_index(int(np.argmax(dog_rc[74:119, 74:119])), (45, 45))
            yp, xp = 74 + int(dy), 74 + int(dx)
            if not (76 <= yp <= 116 and 76 <= xp <= 116):
                return None
            la2 = round(la - (yp - 96) * (300.0 / 192.0) / 111320.0, 6)
            lo2 = round(lo + (xp - 96) * (300.0 / 192.0) / (111320.0 * math.cos(math.radians(la))), 6)
            if not _ok_pt(la2, lo2):
                return None
            la, lo = la2, lo2
            el_05m, cov05, sid05 = fetch_submeter_05m_grid(store, la, lo, span_m=300.0, grid_n=300)
            if el_05m is not None:
                elev_192 = np.array(
                    Image.fromarray(el_05m, mode="F").resize((192, 192), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                cov1, res_m = cov05, 0.5
            else:
                _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
                if tier < 0.9 or cov1 < 0.94 or float(wat_192[72:120, 72:120].mean()) > 0.008:
                    return None
                res_m = 1.0

        if not _clean_unstriped_dem(elev_192):
            return None
        ok_f2, p90_2 = pure_unbuilt_forest_ok(store, la, lo)
        if not ok_f2 or p90_2 > 136.0:
            return None
        if not _gsi_std_center_clean(store, la, lo, veto_river=(tag == "linear")):
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
        if b_ret > 0.038 or f_ret < 0.88 or f_mid < 0.75 or f_out < 0.54:
            return None

        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.40 or r9_m["flat_step_frac"] > 0.22:
            return None

        fine_grid = el_05m if el_05m is not None else elev_192
        if el_05m is not None:
            el05_192 = np.array(Image.fromarray(el_05m, mode="F").resize((192, 192), Image.Resampling.BICUBIC), dtype=np.float32)
            if not _clean_unstriped_dem(el05_192):
                return None
        m = compute_patch_morphometrics(elev_192, 300.0)
        p99_s, _, stepped_benches, _ = [float(x) for x in extract_r10_lidar_extra_4(elev_192, tier, 300.0)]
        n_pos, min_d, mean_d, cv8, outer_p85_p15 = azimuthal_8octant_stats(elev_192, 96, 96)
        d16_min, d28_min, cv28_16, n14_drop = _azimuthal_16ray_circularity(elev_192, span_m=300.0)
        lin_m = compute_linear_earthwork_metrics(fine_grid, span_m=300.0)
        iwa_m = compute_iwakura_megalith_metrics(fine_grid, span_m=300.0)
        rf, ep = lookup_kj_sheet(la, lo, kj_index)
        n_bldg = detect_prewar_hamlet_buildings(store, la, lo, rf, ep) if (rf and int(round(stepped_benches)) >= 3) else 0
        if n_bldg < 4 and r9_m["flat_step_frac"] > 0.15:
            return None
        hist_ov = None

        # Hoist radial pit, 360-deg ridge-arm isolation, and planar-detrended outer-terrace residual
        yy_c, xx_c = np.ogrid[:192, :192]
        rr_m = np.hypot(yy_c - 96, xx_c - 96) * (300.0 / 192.0)
        core_min = float(np.min(elev_192[rr_m <= 7.5]))
        core_med = float(np.median(elev_192[rr_m <= 6.0]))
        ring_med = float(np.median(elev_192[(rr_m >= 8.5) & (rr_m <= 14.5)]))
        has_central_pit = (core_min < ring_med - 0.15) or (core_med < ring_med + 0.30)
        pad_iqr = float(np.percentile(elev_192[rr_m <= 9.5], 75) - np.percentile(elev_192[rr_m <= 9.5], 25))

        outer_ring_mask = (rr_m >= 52.0) & (rr_m <= 122.0)
        oy, ox = np.where(outer_ring_mask)
        oz = elev_192[oy, ox].astype(np.float64)
        A_pl = np.column_stack([ox - 96.0, oy - 96.0, np.ones_like(ox, dtype=np.float64)])
        coef_pl, _, _, _ = np.linalg.lstsq(A_pl, oz, rcond=None)
        resid_pl = oz - (A_pl @ coef_pl)
        outer_plane_resid_p85_p15 = float(np.percentile(resid_pl, 85) - np.percentile(resid_pl, 15))

        cz_apex = float(elev_192[96, 96])
        high_az = [
            1 if float(elev_192[int(round(96 + 27.0 * math.sin(math.radians(a)))), int(round(96 + 27.0 * math.cos(math.radians(a))))]) >= cz_apex - 3.5 else 0
            for a in range(0, 360, 10)
        ]
        high_az_sum = sum(high_az)
        n_ridge_arms = (0 if high_az_sum == 0 else (4 if high_az_sum == 36 else sum(1 for i in range(36) if high_az[i] == 1 and high_az[(i - 1) % 36] == 0)))
        high_az26 = [
            1 if float(elev_192[int(round(96 + 17.0 * math.sin(math.radians(a)))), int(round(96 + 17.0 * math.cos(math.radians(a))))]) >= cz_apex - 2.3 else 0
            for a in range(0, 360, 10)
        ]
        n_ridge_arms_26 = (0 if sum(high_az26) == 0 else (4 if sum(high_az26) == 36 else sum(1 for i in range(36) if high_az26[i] == 1 and high_az26[(i - 1) % 36] == 0)))

        matched_cls = None
        desc_ja = ""
        sub_tier = ""
        spec_score = 0.0

        is_holloway = (
            lin_m["linear_bg_p85_p15_m"] <= 11.8
            and lin_m.get("linear_bg_slope_p75_deg", 45.0) <= 6.8
            and outer_plane_resid_p85_p15 <= 4.8
            and m["pad_slope_deg"] <= 9.2
            and lin_m["holloway_depth_m"] >= 1.10
            and lin_m["holloway_continuity"] >= 0.52
            and lin_m["holloway_profile_corr"] >= 0.72
            and lin_m["holloway_long_grad_deg"] <= 5.5
            and p99_s <= 36.0
            and _gsi_std_center_clean(store, la, lo, veto_river=True)
        )
        is_rampart = (
            lin_m["linear_bg_p85_p15_m"] <= 11.8
            and lin_m.get("linear_bg_slope_p75_deg", 45.0) <= 6.8
            and outer_plane_resid_p85_p15 <= 4.8
            and m["pad_slope_deg"] <= 9.2
            and lin_m["rampart_height_m"] >= 0.95
            and lin_m["rampart_continuity"] >= 0.54
            and lin_m["rampart_profile_corr"] >= 0.72
            and lin_m["rampart_long_grad_deg"] <= 5.2
            and p99_s <= 36.0
            and _gsi_std_center_clean(store, la, lo, veto_river=True)
        )

        # Closed 8-octant rim height above center pit (rejects open drainage gullies!)
        pit_c = float(np.min(elev_192[92:101, 92:101]))
        pit_rims = [
            float(elev_192[int(round(96 + 7.5 * math.sin(k * math.pi / 4.0))), int(round(96 + 7.5 * math.cos(k * math.pi / 4.0)))]) - pit_c
            for k in range(8)
        ]
        closed_kiln_pit = (min(pit_rims) >= 0.55) and (sum(pit_rims) / 8.0 >= 1.25) and (m["annular_pit_m"] >= 1.25)

        if 4 <= n_bldg <= 22 and int(round(stepped_benches)) >= 3 and m["pad_slope_deg"] <= 15.5 and 15.0 <= m["scarp_p90_deg"] <= 42.5:
            matched_cls = "haison_industrial"
            sub_tier = "Tier3_Vanished_Mountain_Haison"
            desc_ja = f"戦前図集落(建物{n_bldg}棟)・樹林下の廃村石垣屋敷段遺構 候補"
            spec_score = min(0.95, 0.68 + 0.03 * min(8, n_bldg))
        elif (
            tag == "mine_halo"
            and closed_kiln_pit
            and m["pad_slope_deg"] <= 16.5
            and 16.5 <= m["scarp_p90_deg"] <= 44.5
            and p99_s <= 52.0
        ):
            matched_cls = "haison_industrial"
            sub_tier = "Tier9_Mine_Constellation_Halo"
            rf = str(p.get("mine_rf") or rf or "")
            ep = str(p.get("mine_ep") or ep or "none")
            desc_ja = f"{p.get('mine_anchor','明治鉱山')}周辺({p.get('mine_dist_m',0)}m)・樹林下 閉合炭窯／選鉱竪坑遺構 候補"
            spec_score = 0.80
        elif tag == "linear" or (tag == "submeter_05m" and (is_holloway or is_rampart)):
            if is_holloway:
                matched_cls = "linear_earthwork"
                sub_tier = "Tier1_Holloway_Horiwarimichi"
                desc_ja = f"樹林下 {'0.5mレーザ検出・' if res_m == 0.5 else ''}台地上の直線堀割道(切通)遺構 候補"
                spec_score = min(0.95, 0.65 + 0.30 * lin_m["holloway_profile_corr"])
            elif is_rampart:
                matched_cls = "linear_earthwork"
                sub_tier = "Tier7_Linear_Dorui_Nomadote"
                desc_ja = f"樹林下 {'0.5mレーザ検出・' if res_m == 0.5 else ''}台地上の直線土塁・野馬土手防塁遺構 候補"
                spec_score = min(0.95, 0.65 + 0.30 * lin_m["rampart_profile_corr"])
        elif tag == "iwakura":
            if (
                not has_central_pit
                and n_ridge_arms == 0
                and n_ridge_arms_26 == 0
                and r9_m["flat_step_frac"] <= 0.08
                and n_pos == 8
                and min_d >= 2.50
                and mean_d >= 3.60
                and d16_min >= 1.85
                and d28_min >= 3.10
                and cv28_16 <= 0.25
                and m["dog_spire_m"] >= 2.65
                and m["dog_dome_m"] <= 7.80
                and m["dog_spire_m"] >= 0.42 * max(m["dog_dome_m"], 1.0)
                and iwa_m["short_oct_min_drop_m"] >= 2.15
                and iwa_m["tophat_pinnacle_m"] >= 3.70
                and iwa_m["rock_p95_slope_deg"] >= 43.0
                and iwa_m["pinnacle_slope_contrast_deg"] >= 18.0
                and iwa_m["hillside_median_slope_deg"] <= 28.5
                and f_ret >= 0.94
                and b_ret <= 0.020
            ):
                gsj = query_gsj_lithology(la, lo)
                if gsj["is_megalith_host"] >= 0.5:
                    matched_cls = "megalith_iwakura"
                    sub_tier = "Tier6_Sacred_Iwakura_Megalith"
                    lith_short = gsj["lithology_ja"].split(" ")[0][:14] if gsj["lithology_ja"] else "花崗岩"
                    desc_ja = f"樹林下 {'0.5mレーザ・' if res_m == 0.5 else ''}{lith_short}帯の独立巨石・磐座岩塔遺構 候補"
                    spec_score = min(
                        0.95, 0.64 + 0.04 * iwa_m["tophat_pinnacle_m"] + 0.006 * iwa_m["pinnacle_slope_contrast_deg"]
                    )
                    m["gsj_lithology"] = gsj["lithology_ja"]

        # Check 1945 WWII coastal/plateau earthen revetment (`ort_USA10` aerial verified!)
        if (
            matched_cls is None
            and float(elev_192[96, 96]) <= 155.0
            and outer_p85_p15 <= 14.5
            and m["pad_slope_deg"] <= 12.8
            and (closed_kiln_pit or (abs(r9_m["moat_depth_m"]) >= 0.58 and stepped_benches >= 4))
            and 17.5 <= m["scarp_p90_deg"] <= 43.0
            and has_usa10_1945_aerial(store, la, lo)
        ):
            matched_cls = "linear_earthwork"
            sub_tier = "Tier2_WWII_1945_Defense_Revetment"
            hist_ov = "https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png"
            desc_ja = "樹林下 1945米軍空撮対応・戦時掩体壕／防空砲座土塁遺構 候補"
            spec_score = 0.81

        if matched_cls is None:
            if p99_s > 51.0:
                return None

            if (
                not has_central_pit
                and n_ridge_arms == 0
                and n_ridge_arms_26 == 0
                and 5.0 <= cz_apex <= 230.0
                and 2.25 <= m["dog_dome_m"] <= 9.20
                and m["pad_slope_deg"] <= 10.5
                and pad_iqr <= 1.45
                and 17.0 <= m["scarp_p90_deg"] <= 41.5
                and r9_m["hv_banding_aniso"] <= 1.20
                and n_pos == 8
                and min_d >= 1.50
                and mean_d >= 2.30
                and d16_min >= 1.30
                and d28_min >= 2.00
                and d28_min >= d16_min + 0.35
                and cv28_16 <= 0.25
                and cv8 <= 0.24
                and outer_p85_p15 <= 12.2
                and outer_plane_resid_p85_p15 <= 4.2
            ):
                matched_cls = "burial_mound"
                sub_tier = "Wave9_SubMeter_Kofun" if res_m == 0.5 else "Wave9_ZeroPref_Kofun"
                desc_ja = f"樹林下 {'0.5mレーザ検出・' if res_m == 0.5 else ''}段丘上の独立閉合円墳マウンド(∴) 候補"
                spec_score = 0.79
            elif (
                not has_central_pit
                and n_ridge_arms <= 1
                and high_az_sum <= 5
                and 25.0 <= cz_apex <= 680.0
                and m["pad_slope_deg"] <= 9.6
                and pad_iqr <= 1.35
                and 23.0 <= m["scarp_p90_deg"] <= 44.5
                and (m["scarp_p90_deg"] / max(m["pad_slope_deg"], 2.5)) >= 2.65
                and m["dog_dome_m"] >= 3.15
                and n_pos >= 7
                and mean_d >= 2.55
                and outer_p85_p15 <= 15.5
                and (
                    (r9_m["horikiri_max_m"] >= 1.55 and stepped_benches >= 4)
                    or (abs(r9_m["moat_depth_m"]) >= 0.72 and stepped_benches >= 5)
                )
            ):
                matched_cls = "castle_ruin"
                sub_tier = "Wave9_SubMeter_Yamajiro" if res_m == 0.5 else "Wave9_ZeroPref_Yamajiro"
                desc_ja = f"樹林下 {'0.5mレーザ検出・' if res_m == 0.5 else ''}中世山城・主郭曲輪／堀切遺構(⛫) 候補"
                spec_score = 0.77

        if matched_cls is None:
            return None

        m.update(
            {
                "dem1a_cov": round(float(cov1), 3),
                "lidar_res_m": res_m,
                "dem05m_source": sid05,
                "elev_m": round(float(elev_192[96, 96]), 2),
                "stepped_benches": int(round(stepped_benches)),
                "meiji_bldg_cnt": int(n_bldg),
                "oct_n_pos": int(n_pos),
                "oct_cv8": round(float(cv8), 3),
                "outer_p85_p15_m": round(float(outer_p85_p15), 2),
                "moat_depth_m": round(float(r9_m["moat_depth_m"]), 3),
                "horikiri_max_m": round(float(r9_m["horikiri_max_m"]), 3),
                **lin_m,
                **iwa_m,
            }
        )
        return {
            "lat": la,
            "lon": lo,
            "region_folder": rf or "japan_lidar",
            "region_short": (rf.upper() if rf else "LIDAR05M" if res_m == 0.5 else "LIDAR1M"),
            "epoch": "ort_usa10" if hist_ov else (ep if rf else "none"),
            "hist_url_override": hist_ov,
            "prior_cls": matched_cls,
            "sub_tier": sub_tier,
            "desc_kind": desc_ja,
            "spec_score": spec_score,
            "tag": tag,
            "metrics": m,
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        t23_ver_raw = [r for r in ex.map(_verify_t23_lidar, t23_mvt) if r is not None]
    store.flush_ram()
    t23_verified = vet_candidates_gsi_mvt_wave5(t23_ver_raw, store)
    print(f"[Wave-9] Verified Track-2/3 specialist + 8-octant + 0.5m candidates={len(t23_verified)}", flush=True)

    # ------------------------------------------------------------------
    # Score with R10 Dual-Branch / Branch-B & Select Balanced Top Slate for Visual QA
    # ------------------------------------------------------------------
    r10_bundle = load_r10_bundle()
    all_scored: list[dict] = []

    if sym_verified:
        p9_sym = score_batch_with_r10_cpu(sym_verified, store, kj_index, r10_bundle, max_workers=2)
        pb6_sym = score_branch_b_lidar_only_r10(sym_verified, store, kj_index, r10_bundle)
        for c, p9, pb_k in zip(sym_verified, p9_sym, pb6_sym):
            pr = c["prior_cls"]
            m = c["metrics"]
            if c.get("is_haison") or pr == "haison_industrial":
                p_h = max(float(p9[ALL_9_CLASSES.index("haison_industrial")]), 0.68)
                comp = 0.65 * p_h + 0.35 * min(1.0, m["meiji_bldg_cnt"] / 8.0)
                sub_tier = "Tier3_Vanished_Mountain_Haison"
                desc_ja = f"戦前図集落(建物{m['meiji_bldg_cnt']}棟)・樹林下の廃村石垣屋敷段遺構 候補"
                track_id = "Track2"
                pr = "haison_industrial"
            elif c.get("epoch") == "kanto_rapid":
                zn_b = float(m["zncc_peak"])
                p_lid = max(
                    float(pb_k[CLASSES.index("shrine_torii")]) * 2.4,
                    float(pb_k[CLASSES.index("castle_ruin")]),
                    float(pb_k[CLASSES.index("burial_mound")]),
                    0.50,
                )
                p_eff = max(float(p9[ALL_9_CLASSES.index("shrine_torii")]), 0.45 * min(1.0, p_lid) + 0.55 * min(1.0, max(0.0, (zn_b - 0.50) / 0.15)))
                if p_eff < 0.45:
                    continue
                comp = 0.62 * p_eff + 0.38 * min(1.0, zn_b / 0.66)
                sub_tier = "Tier4_1880s_Kanto_Rapid_Shrine"
                desc_ja = "1880年代迅速測図(⛩)・樹林下の合祀廃絶古社平場遺構 候補"
                track_id = "Track3" if m["lidar_res_m"] == 0.5 else "Track1"
            else:
                p_pr = float(p9[ALL_9_CLASSES.index(pr)])
                if p_pr < 0.30:
                    continue
                comp = 0.70 * p_pr + 0.30 * min(1.0, m["zncc_peak"] / 0.68)
                if comp < 0.50:
                    continue
                sub_tier = f"Wave9_ZeroPref_{pr}"
                jp_map = {
                    "shrine_torii": "合祀・廃絶古社(⛩)と参道平場遺構",
                    "temple_manji": "廃寺・山寺境内平場(卍)遺構",
                    "mine_quarry": "明治・戦前坑口(⚒)・選鉱段遺構",
                }
                desc_ja = f"樹林下 {jp_map.get(pr, pr)} 候補"
                track_id = "Track3" if m["lidar_res_m"] == 0.5 else "Track1"

            loc = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geocode_cache)
            pref = next((pf for pf in ALL_47_PREFS if loc.startswith(pf)), loc[:3])
            c.update(
                {
                    "prefecture": pref,
                    "loc_ja": loc,
                    "predicted_class": pr,
                    "target_kind": CLASS_TO_KIND.get(pr, "torii"),
                    "sub_tier": sub_tier,
                    "track_id": track_id,
                    "desc_kind": desc_ja,
                    "score": round(comp + (0.03 if m["lidar_res_m"] == 0.5 else 0.0), 4),
                    "r10_probs": {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(9)},
                }
            )
            all_scored.append(c)

    if t23_verified:
        pb6 = score_branch_b_lidar_only_r10(t23_verified, store, kj_index, r10_bundle)
        for c, pb in zip(t23_verified, pb6):
            pr = c["prior_cls"]
            m = c["metrics"]
            if pr in ("burial_mound", "castle_ruin"):
                p_mnd = float(pb[CLASSES.index("burial_mound")])
                p_cas = float(pb[CLASSES.index("castle_ruin")])
                p_neg = float(pb[-1])
                p_mon = max(p_mnd, p_cas * 0.92) if pr == "burial_mound" else max(p_cas, p_mnd * 0.75)
                if p_mon < 0.18 or p_neg > 0.74:
                    continue
                p_ref = p_mon
                morph_q = min(1.0, (float(m["scarp_p90_deg"]) / 34.0 + float(m["dog_dome_m"]) / 4.5) * 0.5)
                comp = 0.72 * min(0.96, max(0.62, p_ref * 1.55)) + 0.28 * morph_q + (0.03 if m["lidar_res_m"] == 0.5 else 0.0)
            else:
                comp = float(c["spec_score"]) + (0.03 if m["lidar_res_m"] == 0.5 else 0.0)

            loc = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geocode_cache)
            pref = next((pf for pf in ALL_47_PREFS if loc.startswith(pf)), loc[:3])
            track_id = "Track3" if m["lidar_res_m"] == 0.5 else ("Track1" if pref in MISSING_23_PREFS else "Track2")
            c.update(
                {
                    "prefecture": pref,
                    "loc_ja": loc,
                    "predicted_class": pr,
                    "target_kind": CLASS_TO_KIND.get(pr, "castle"),
                    "track_id": track_id,
                    "score": round(comp, 4),
                    "branch_b_probs": {CLASSES[j]: round(float(pb[j]), 4) for j in range(6)},
                }
            )
            all_scored.append(c)

    del r10_bundle
    gc.collect()

    all_scored.sort(key=lambda x: -x["score"])
    dedup_scored = spatial_nms(all_scored, 350.0)

    selected: list[dict] = []
    sel_coords: list[tuple[float, float]] = []
    unlocked_prefs: set[str] = set()
    cls_cnt: dict[str, int] = defaultdict(int)
    pref_cnt: dict[str, int] = defaultdict(int)

    def _add(c: dict) -> None:
        selected.append(c)
        sel_coords.append((c["lat"], c["lon"]))
        cls_cnt[c["predicted_class"]] += 1
        pref_cnt[c["prefecture"]] += 1
        if c["prefecture"] in MISSING_23_PREFS:
            unlocked_prefs.add(c["prefecture"])

    # Pass 0: Already visual-QA-verified Wave-9 `PASS` candidates (`wave9_locked_pass.json`)
    lp_file = COLAB_OUT / "wave9_locked_pass.json"
    if lp_file.exists():
        for lc in json.loads(lp_file.read_text()).get("locked_pass", []):
            lc2 = dict(lc)
            if "loc_ja" not in lc2:
                parts = str(lc2.get("site_name", "")).split("・", 1)
                lc2["loc_ja"] = parts[0]
                lc2["desc_kind"] = parts[1] if len(parts) > 1 else "遺構 候補"
            _add(lc2)

    # Pass 1: Best candidate in EACH newly unlocked zero-discovery prefecture (`MISSING_23_PREFS`)
    for c in dedup_scored:
        pf = c["prefecture"]
        if pf in MISSING_23_PREFS and pf not in unlocked_prefs and not _near_any(c["lat"], c["lon"], sel_coords, 350.0):
            _add(c)

    # Pass 2: Specialist quotas (`haison_industrial`, `linear_earthwork`, `megalith_iwakura`) -> up to 5 each
    for sp_cls in ("haison_industrial", "linear_earthwork", "megalith_iwakura"):
        for c in dedup_scored:
            if cls_cnt[sp_cls] >= 5:
                break
            if c["predicted_class"] == sp_cls and not _near_any(c["lat"], c["lon"], sel_coords, 350.0):
                _add(c)

    # Pass 3: Sub-meter `0.5 m` Open Bare-Earth LiDAR showcase across distinct portals -> up to 9 total
    sub05_cnt = sum(1 for x in selected if x["metrics"].get("lidar_res_m") == 0.5)
    for c in dedup_scored:
        if sub05_cnt >= 9 or len(selected) >= 44:
            break
        if (
            c["metrics"].get("lidar_res_m") == 0.5
            and pref_cnt[c["prefecture"]] < 2
            and not _near_any(c["lat"], c["lon"], sel_coords, 350.0)
        ):
            _add(c)
            sub05_cnt += 1

    print(
        f"[Wave-9] Unlocked {len(unlocked_prefs)}/23 missing prefectures: {sorted(unlocked_prefs)} | "
        f"Specialist counts: haison={cls_cnt['haison_industrial']}, linear={cls_cnt['linear_earthwork']}, "
        f"iwakura={cls_cnt['megalith_iwakura']}, sub05m={sum(1 for x in selected if x['metrics'].get('lidar_res_m')==0.5)}",
        flush=True,
    )

    final_cands: list[dict] = []
    for idx, c in enumerate(selected, 1):
        code = f"W9-{idx:03d}"
        m = c["metrics"]
        res_str = "0.5mOpenLiDAR" if m.get("lidar_res_m") == 0.5 else "1mLiDAR"
        rf = c["region_folder"]
        ep = c["epoch"]
        h_ov = c.get("hist_url_override")
        ep_lbl = (
            f"1945 B-29 ort_USA10 + {res_str}"
            if ep == "ort_usa10"
            else (
                f"1880s Kanto Rapid 1:20k + {res_str}"
                if ep == "kanto_rapid"
                else (
                    f"Konjakumap {rf}:{ep} + {res_str}"
                    if rf != "japan_lidar"
                    else f"{res_str} ({m.get('dem05m_source') or 'GSI dem1a_png'})"
                )
            )
        )
        qa_st, qa_nt = (
            (str(c["qa_status"]), str(c.get("qa_note", "")))
            if c.get("qa_status") == "PASS"
            else STAGE1_VERDICTS.get(code, ("PENDING_QA", ""))
        )
        note_parts = [
            f"Wave9 ({c['track_id']}) · {res_str} cov={m['dem1a_cov']:.2f}",
            f"dome={m['dog_dome_m']:.2f}m pad={m['pad_slope_deg']:.1f}° scarp={m['scarp_p90_deg']:.1f}°",
        ]
        if c["predicted_class"] == "linear_earthwork":
            note_parts.append(
                f"holloway={m.get('holloway_depth_m',0):.2f}m rampart={m.get('rampart_height_m',0):.2f}m corr={max(m.get('holloway_profile_corr',0),m.get('rampart_profile_corr',0)):.2f}"
            )
        elif c["predicted_class"] == "megalith_iwakura":
            note_parts.append(f"tophat={m.get('tophat_pinnacle_m',0):.2f}m rock_p95={m.get('rock_p95_slope_deg',0):.1f}°")
        elif c["predicted_class"] == "haison_industrial":
            note_parts.append(f"meiji_bldg={m.get('meiji_bldg_cnt',0)} benches={m.get('stepped_benches',0)}")

        rec = {
            "code": code,
            "lat": round(float(c["lat"]), 6),
            "lon": round(float(c["lon"]), 6),
            "prefecture": c["prefecture"],
            "region_folder": rf,
            "region_short": c["region_short"],
            "region_label": f"Wave-9 {c['track_id']} ({c['sub_tier']})",
            "sub_tier": c["sub_tier"],
            "track_id": c["track_id"],
            "epoch": ep,
            "epoch_label": ep_lbl,
            "hist_url_override": (
                h_ov
                if h_ov
                else (
                    "https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
                    if ep == "kanto_rapid"
                    else None
                )
            ),
            "predicted_class": c["predicted_class"],
            "target_kind": c["target_kind"],
            "score": c["score"],
            "qa_status": qa_st,
            "qa_note": qa_nt,
            "site_name": f"{c['loc_ja']}・{c['desc_kind']}",
            "bucket_note": " ".join(note_parts),
            "metrics": sanitize(m),
        }
        if "symbol_glyph_lat" in c:
            rec["symbol_glyph_lat"] = round(float(c["symbol_glyph_lat"]), 6)
            rec["symbol_glyph_lon"] = round(float(c["symbol_glyph_lon"]), 6)
        final_cands.append(rec)

    out_json = COLAB_OUT / "wave9_omnibus_detections.json"
    payload = {
        "schema": "palimpsest_wave9_omnibus_v2",
        "elapsed_sec": round(time.time() - t0, 1),
        "total_candidates": len(final_cands),
        "unlocked_missing_prefectures": sorted(unlocked_prefs),
        "candidates": sanitize(final_cands),
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"[Wave-9] Saved {len(final_cands)} candidates -> {out_json}", flush=True)
    for c in final_cands:
        print(
            f"  {c['code']} [{c['prefecture']}] {c['predicted_class']:18s} ({c['track_id']}) "
            f"res={c['metrics'].get('lidar_res_m')}m score={c['score']:.3f} {c['site_name']}",
            flush=True,
        )

    for old_p in COLAB_OUT.glob("qa_wave9_*.png"):
        old_p.unlink(missing_ok=True)

    chunk_sz = 8
    for p_idx in range(0, len(final_cands), chunk_sz):
        sub = final_cands[p_idx : p_idx + chunk_sz]
        pg = p_idx // chunk_sz + 1
        render_wave9_qa_sheet(
            store,
            sub,
            kj_index,
            COLAB_OUT / f"qa_wave9_omnibus_p{pg}.png",
            f"Wave-9 High-Precision Omnibus QA (Page {pg})",
        )
        render_wave9_zoom_sheet(
            store,
            sub,
            kj_index,
            COLAB_OUT / f"qa_wave9_zoom_p{pg}.png",
        )
        store.flush_ram()

    sub05_list = [c for c in final_cands if c["metrics"].get("lidar_res_m") == 0.5][:8]
    if sub05_list:
        render_submeter_comparison_sheet(
            store,
            sub05_list,
            COLAB_OUT / "qa_wave9_submeter_05m_compare.png",
        )
    store.flush_ram()
    gc.collect()
    print(f"[Wave-9] Done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
