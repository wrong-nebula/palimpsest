"""Generate minimal, ultra-visual Japanese X (Twitter) 16:9 Discovery Cards (2400x1350).

97% pure imagery:
  - Left 66%: Full-bleed 1m Bare-Earth LiDAR Eduard Imhof sculptural relief + 0.5m/2.5m
    anti-aliased contours, frameless Japan archipelago silhouette locator, frameless
    elevation cross-section sparkline, and whisper-minimal Japanese Mincho title.
  - Top-Right 34%: High-resolution z=18 present forest canopy orthophoto.
  - Bottom-Right 34%: Meiji / Taishō / Pre-war Imperial Land Survey map (+ unobstructed
    circular 2.4x symbol loupe for vanished ⛩ / 卍 / ⚒ sites).
Uses `RAMTileStore` (0 bytes of persistent tile cache on disk).
"""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom

from lidar_submeter_05m import fetch_submeter_05m_grid
from sweep_all_todo_tiers import compute_patch_morphometrics
from sweep_wave4c_precision_japan import azimuthal_8octant_stats
import sweep_wave5_exhaustive_japan as sw5
from sweep_wave5_exhaustive_japan import RAMTileStore
from train_multimodal_r5 import render_rrim_and_dem_grid

sw5.DISK_MIN_FREE_GIB = 0.6

ROOT = Path(__file__).resolve().parents[2]
CARDS_OUT = ROOT / "viewer" / "public" / "cards"
WORK_HTML = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work/x_cards_build")

CLASS_META = {
    "burial_mound": {
        "badge_ja": "古墳マウンド",
        "accent": "#4AD2B8",
        "accent_rgb": (74, 210, 184),
        "archive_mode": "unrecorded",
    },
    "castle_ruin": {
        "badge_ja": "山城・主郭遺構",
        "accent": "#F0904E",
        "accent_rgb": (240, 144, 78),
        "archive_mode": "unrecorded",
    },
    "shrine_torii": {
        "badge_ja": "消滅社祠",
        "accent": "#EC604D",
        "accent_rgb": (236, 96, 77),
        "archive_mode": "symbol",
    },
    "temple_manji": {
        "badge_ja": "消滅山寺",
        "accent": "#E6B450",
        "accent_rgb": (230, 180, 80),
        "archive_mode": "symbol",
    },
    "mine_quarry": {
        "badge_ja": "戦前坑口",
        "accent": "#D99A5E",
        "accent_rgb": (217, 154, 94),
        "archive_mode": "symbol",
    },
    "school_bun": {
        "badge_ja": "消滅分校・集落",
        "accent": "#8FB8E8",
        "accent_rgb": (143, 184, 232),
        "archive_mode": "symbol",
    },
    "haison_industrial": {
        "badge_ja": "消滅集落・産業遺構",
        "accent": "#C9A26B",
        "accent_rgb": (201, 162, 107),
        "archive_mode": "unrecorded",
    },
    "linear_earthwork": {
        "badge_ja": "壕・防衛土塁遺構",
        "accent": "#6EC6A7",
        "accent_rgb": (110, 198, 167),
        "archive_mode": "unrecorded",
    },
    "megalith_iwakura": {
        "badge_ja": "磐座・巨石遺構",
        "accent": "#B49CE6",
        "accent_rgb": (180, 156, 230),
        "archive_mode": "unrecorded",
    },
}

TOP20_SPECS = [
    {"rank": 1,  "code": "MM6-040", "place_ja": "福岡県宮若市",         "title_ja": "旧室木炭鉱・樹林下の戦前坑口遺構",   "era_ja": "昭和戦前図 · 坑口記号"},
    {"rank": 2,  "code": "W2-029",  "place_ja": "福岡県糟屋郡篠栗町篠栗", "title_ja": "樹林下に眠る山城主郭・切岸遺構",     "era_ja": "昭和戦前図 · 未記載"},
    {"rank": 3,  "code": "W2-030",  "place_ja": "福岡県糟屋郡篠栗町高田", "title_ja": "樹林下の独立丘陵・閉合円墳候補",     "era_ja": "昭和戦前図 · 未記載"},
    {"rank": 4,  "code": "W3-025",  "place_ja": "山形県山形市柏倉",     "title_ja": "明治地形図の消滅山寺と平場切岸",     "era_ja": "明治地形図 · 寺院記号"},
    {"rank": 5,  "code": "W3-003",  "place_ja": "山形県山形市村木沢",   "title_ja": "樹林下の平頂山城・主郭曲輪遺構",     "era_ja": "明治地形図 · 未記載"},
    {"rank": 6,  "code": "W3-026",  "place_ja": "長崎県北松浦郡佐々町", "title_ja": "志方免・明治地形図の消滅炭坑口",     "era_ja": "明治地形図 · 坑口記号"},
    {"rank": 7,  "code": "W4-006",  "place_ja": "福井県越前市国兼町",   "title_ja": "明治期消滅社祠と樹林下の方形土壇",   "era_ja": "明治・大正図 · 鳥居記号"},
    {"rank": 8,  "code": "W4-041",  "place_ja": "千葉県市原市安須",     "title_ja": "樹林下に残る周溝付円墳マウンド",     "era_ja": "明治迅速測図 · 未記載"},
    {"rank": 9,  "code": "W4-007",  "place_ja": "大分県大分市志生木",   "title_ja": "大正期消滅社祠と尾根上の段状土壇",   "era_ja": "大正地形図 · 鳥居記号"},
    {"rank": 10, "code": "W4-061",  "place_ja": "島根県出雲市大津町",   "title_ja": "大正四年図の消滅社祠と尾根端土壇",   "era_ja": "大正地形図 · 鳥居記号"},
    {"rank": 11, "code": "W3-029",  "place_ja": "山形県山形市風間",     "title_ja": "神社合祀で消えた古社の樹林下土壇",   "era_ja": "明治地形図 · 鳥居記号"},
    {"rank": 12, "code": "W3-030",  "place_ja": "長崎県佐世保市柚木元町", "title_ja": "北松炭田・樹林下の戦前坑口切土",   "era_ja": "大正・戦前図 · 坑口記号"},
    {"rank": 13, "code": "W2-002",  "place_ja": "福岡県鞍手郡鞍手町古門", "title_ja": "竹林・樹林下の独立丘陵円墳候補",   "era_ja": "昭和戦前図 · 未記載"},
    {"rank": 14, "code": "W2-003",  "place_ja": "福岡県宮若市倉久",     "title_ja": "樹林下の尾根頂・円錐古墳マウンド",   "era_ja": "昭和戦前図 · 未記載"},
    {"rank": 15, "code": "W3-007",  "place_ja": "岡山県岡山市東区沼",   "title_ja": "吉備回廊・樹林下の大型閉合円墳候補", "era_ja": "明治地形図 · 未記載"},
    {"rank": 16, "code": "W3-009",  "place_ja": "長崎県北松浦郡佐々町", "title_ja": "鴨川免・樹林下の閉合円墳マウンド",   "era_ja": "明治地形図 · 未記載"},
    {"rank": 17, "code": "W3-032",  "place_ja": "長野県松本市岡田伊深", "title_ja": "標高七七八米・大正図の消滅山社遺構", "era_ja": "大正地形図 · 鳥居記号"},
    {"rank": 18, "code": "W3-033",  "place_ja": "宮城県黒川郡大和町鶴巣", "title_ja": "杉林下に残る大正期消滅古社の切岸", "era_ja": "大正地形図 · 鳥居記号"},
    {"rank": 19, "code": "W2-004",  "place_ja": "福岡県鞍手郡鞍手町中山", "title_ja": "中山丘陵・樹林下の双子円墳候補（南）", "era_ja": "昭和戦前図 · 未記載"},
    {"rank": 20, "code": "W2-006",  "place_ja": "福岡県鞍手郡鞍手町中山", "title_ja": "中山丘陵・樹林下の双子円墳候補（北）", "era_ja": "昭和戦前図 · 未記載"},
    {"rank": 21, "code": "W5-001",  "place_ja": "福岡県北九州市八幡東区大字田代", "title_ja": "樹林下・尾根端の明治期消滅社祠土壇", "era_ja": "明治・大正図 · 鳥居記号"},
    {"rank": 22, "code": "W5-003",  "place_ja": "宮城県黒川郡大和町小野", "title_ja": "樹林下・方形切土壇の明治期消滅社祠", "era_ja": "明治・大正図 · 鳥居記号"},
    {"rank": 23, "code": "W5-004",  "place_ja": "宮城県黒川郡大和町宮床", "title_ja": "樹林下・多段山頂平場の消滅社祠遺構", "era_ja": "明治・大正図 · 鳥居記号"},
    {"rank": 24, "code": "W5-006",  "place_ja": "香川県仲多度郡まんのう町吉野", "title_ja": "樹林下・楕円形山頂土壇の消滅社祠", "era_ja": "明治・大正図 · 鳥居記号"},
    {"rank": 25, "code": "W6-001",  "place_ja": "広島県広島市安佐北区深川町", "title_ja": "明治図矢印が示す樹林下の廃坑口遺構", "era_ja": "明治・大正図 · 坑口記号", "sym_lat": 34.49, "sym_lon": 132.53, "loupe_r": 38},
    {"rank": 26, "code": "W6-002",  "place_ja": "長崎県佐世保市横尾町", "title_ja": "北松炭田・樹林下の明治期坑口切岸遺構", "era_ja": "明治・大正図 · 坑口記号"},
    {"rank": 27, "code": "W6-003",  "place_ja": "兵庫県三木市別所町正法寺", "title_ja": "正法寺・明治期消滅山寺の方形平場", "era_ja": "明治・大正図 · 寺院記号"},
    {"rank": 28, "code": "W7-001",  "place_ja": "岡山県小田郡矢掛町横谷", "title_ja": "彌高銅山・樹林下に眠る明治銅山坑口", "era_ja": "明治・大正図 · 坑口記号", "sym_lat": 34.59, "sym_lon": 133.63, "loupe_r": 40},
    {"rank": 29, "code": "W7-002",  "place_ja": "東京都八王子市長房町", "title_ja": "八王子・樹林下に残る消滅山寺平場", "era_ja": "明治・大正図 · 寺院記号", "sym_lat": 35.65, "sym_lon": 139.28},
    {"rank": 30, "code": "W8-001",  "place_ja": "新潟県五泉市山崎", "title_ja": "五泉丘陵・樹林下の消滅古社と尾根土壇", "era_ja": "明治・大正図 · 鳥居記号"},
    {"rank": 31, "code": "W8-017",  "place_ja": "山口県山陽小野田市大字高畑", "title_ja": "高畑・樹林下に残る双子陥没坑口遺構", "era_ja": "明治地形図 · 坑口記号"},
    {"rank": 32, "code": "W8-018",  "place_ja": "山口県山陽小野田市大字有帆", "title_ja": "有帆炭田・樹林下の戦前炭坑切土遺構", "era_ja": "明治・大正図 · 坑口記号"},
    {"rank": 33, "code": "W8-019",  "place_ja": "香川県高松市西植田町", "title_ja": "讃岐段丘・樹林下の独立閉合円墳候補", "era_ja": "国土地理院地図 · 未記載"},
]


def _data_uri(arr: np.ndarray, mode: str = "RGB", jpeg_q: int | None = None) -> str:
    im = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    if jpeg_q is not None and mode == "RGB":
        im.save(buf, format="JPEG", quality=jpeg_q, subsampling=0, optimize=True)
        mime = "image/jpeg"
    else:
        im.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_imhof_lidar_rect(elev_sq: np.ndarray, span_m: float, out_w: int = 1568, out_h: int = 1302) -> np.ndarray:
    """Render rectangular full-bleed neutral-gray sculptural relief + whisper-soft AA contours."""
    fin = np.isfinite(elev_sq)
    if fin.any() and (~fin).any():
        # Seed DEM nodata / pond masks from nearest valid 1m shoreline elevation (never median hill height!)
        # followed by harmonic relaxation + boundary feather so water masks never create 90-deg pixel stairs.
        _, (iy, ix) = distance_transform_edt(~fin, return_indices=True)
        el0 = elev_sq[iy, ix].astype(np.float32)
        miss = ~fin
        for _ in range(36):
            sm = gaussian_filter(el0, sigma=2.2)
            el0[miss] = sm[miss]
        # Feather 2px across shoreline to erase discrete 1m grid boundary steps
        b_dist = distance_transform_edt(fin)
        feather = np.clip((2.4 - b_dist) / 2.4, 0.0, 1.0).astype(np.float32)
        el0 = el0 * (1.0 - feather) + gaussian_filter(el0, sigma=1.6) * feather
    else:
        el0 = np.where(fin, elev_sq, 0.0).astype(np.float32)

    el_base = gaussian_filter(el0, sigma=0.58)
    scale = out_w / float(el_base.shape[1])
    el_full = zoom(el_base, scale, order=3).astype(np.float32)
    # Center-crop vertical height to exact hero aspect ratio (784:651)
    y0 = max(0, (el_full.shape[0] - out_h) // 2)
    el = el_full[y0 : y0 + out_h, :out_w]
    px_m = span_m / float(out_w)

    el_shade = gaussian_filter(el, sigma=1.45)
    gy, gx = np.gradient(el_shade, px_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    def _hs(az_deg: float, alt_deg: float, z_exag: float = 1.60) -> np.ndarray:
        az, alt = math.radians(az_deg), math.radians(alt_deg)
        lx, ly, lz = math.sin(az) * math.cos(alt), -math.cos(az) * math.cos(alt), math.sin(alt)
        nx, ny = -gx * z_exag, -gy * z_exag
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        return np.clip((nx * lx + ny * ly + lz) * inv, 0.0, 1.0)

    # Multi-azimuth studio plaster/stone lighting (NW primary + WNW graze + overhead ambient)
    illum = (
        0.54 * _hs(315.0, 40.0, 1.68)
        + 0.24 * _hs(275.0, 28.0, 1.52)
        + 0.22 * _hs(25.0, 56.0, 1.15)
    )
    se_fill = _hs(135.0, 36.0, 1.10)

    tpi_fine = el_shade - gaussian_filter(el_shade, sigma=5.2 / px_m)
    tpi_broad = el_shade - gaussian_filter(el_shade, sigma=19.0 / px_m)
    conv = np.tanh(0.42 * tpi_fine + 0.16 * tpi_broad)

    p05, p96 = np.percentile(el_shade, [5, 96])
    hypso = np.clip((el_shade - p05) / max(float(p96 - p05), 2.5), 0.0, 1.0)
    ao_slope = np.clip((slope_deg - 8.0) / 34.0, 0.0, 1.0)

    # Neutral museum-graphite / limestone monochrome palette
    deep_hollow = np.array([22.0, 24.0, 27.0], dtype=np.float32)
    low_gray = np.array([76.0, 79.0, 84.0], dtype=np.float32)
    high_stone = np.array([152.0, 155.0, 159.0], dtype=np.float32)
    crown_light = np.array([222.0, 224.0, 227.0], dtype=np.float32)
    steep_stone = np.array([62.0, 65.0, 70.0], dtype=np.float32)

    base = low_gray[None, None, :] * (1.0 - 0.58 * hypso[:, :, None]) + high_stone[None, None, :] * (0.58 * hypso[:, :, None])
    base = base * (1.0 - 0.26 * ao_slope[:, :, None]) + steep_stone[None, None, :] * (0.26 * ao_slope[:, :, None])

    pos_c = np.clip(conv, 0.0, 1.0)[:, :, None]
    neg_c = np.clip(-conv, 0.0, 1.0)[:, :, None]
    base = base * (1.0 - 0.40 * pos_c) + crown_light[None, None, :] * (0.40 * pos_c)
    base = base * (1.0 - 0.46 * neg_c) + deep_hollow[None, None, :] * (0.46 * neg_c)

    shade_gain = 0.30 + 1.06 * (illum ** 0.92)
    rgb = base * shade_gain[:, :, None] + np.array([24.0, 26.0, 30.0])[None, None, :] * (
        0.24 * se_fill[:, :, None] * (1.0 - illum[:, :, None])
    )

    # Whisper-soft contours on gently smoothed surface
    el_cnt = gaussian_filter(el, sigma=2.1)
    cy, cx = np.gradient(el_cnt, 1.0)
    grad_px = np.maximum(np.hypot(cx, cy), 1e-4)

    def _contour(interval_m: float, hw_px: float) -> np.ndarray:
        sc = el_cnt / interval_m
        dist_px = (np.abs(sc - np.round(sc)) * interval_m) / grad_px
        fade = np.clip((slope_deg - 1.4) / 3.2, 0.10, 1.0)
        raw = np.clip(1.0 - dist_px / hw_px, 0.0, 1.0)
        return (raw * raw * (3.0 - 2.0 * raw)) * fade

    a_min = _contour(0.5, 0.88) * 0.065
    a_maj = _contour(2.5, 1.15) * 0.165
    cnt_col = np.array([232.0, 234.0, 236.0], dtype=np.float32)
    rgb = rgb * (1.0 - a_min[:, :, None]) + cnt_col[None, None, :] * a_min[:, :, None]
    rgb = rgb * (1.0 - a_maj[:, :, None]) + cnt_col[None, None, :] * a_maj[:, :, None]

    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    rr = np.hypot((xx - out_w * 0.5) / (out_w * 0.5), (yy - out_h * 0.46) / (out_h * 0.5))
    vig = 1.0 - 0.20 * np.clip((rr - 0.74) / 0.65, 0.0, 1.0) ** 1.5
    return np.clip(rgb * vig[:, :, None], 0.0, 255.0).astype(np.uint8)


def build_japan_locator_rgba(store: RAMTileStore) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build crisp Japan-only archipelago silhouette (excluding Korea/continent) from GSI `dem_png@z5`."""
    z = 5
    x0, x1, y0, y1 = 27, 29, 11, 13
    mos = np.full(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.nan, dtype=np.float32)
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            # `dem_png` covers Japanese territory only; fallback to `demgm_png` only if missing
            el = store.fetch_dem_tile("dem_png", z, tx, ty)
            if el is None:
                el = store.fetch_dem_tile("demgm_png", z, tx, ty)
            if el is not None:
                mos[(ty - y0) * 256 : (ty - y0 + 1) * 256, (tx - x0) * 256 : (tx - x0 + 1) * 256] = el

    # Deterministic maritime strait mask to exclude continental Korea, Primorsky, Sakhalin & Kunashir/continent if fallback hit
    H, W = mos.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    n = 32.0
    lon_g = ((x0 * 256.0 + xx) / (n * 256.0)) * 360.0 - 180.0
    lat_g = np.degrees(np.arctan(np.sinh(math.pi * (1.0 - 2.0 * (y0 * 256.0 + yy) / (n * 256.0)))))
    korea_primorsky = (
        ((lat_g > 34.78) & (lon_g < 129.55))
        | ((lat_g > 35.85) & (lon_g < 131.8))
        | ((lat_g > 39.50) & (lon_g < 139.25))
        | (lat_g > 45.60)
    )

    land = (np.isfinite(mos) & (mos > 0.0) & (~korea_primorsky)).astype(np.float32)
    cy0, cy1, cx0, cx1 = 78, 632, 84, 668
    land_c = zoom(land[cy0:cy1, cx0:cx1], 2.0, order=1)
    land_s = gaussian_filter(land_c, sigma=0.85)
    gy, gx = np.gradient(land_s)
    coast = np.clip(np.hypot(gx, gy) * 3.0, 0.0, 1.0)

    rgba = np.zeros((land_s.shape[0], land_s.shape[1], 4), dtype=np.uint8)
    fill_a = np.clip((land_s - 0.22) / 0.45, 0.0, 1.0)
    alpha = np.clip(np.maximum(fill_a * 0.78, coast * 0.96), 0.0, 1.0)
    rgb = (
        np.array([210.0, 212.0, 216.0])[None, None, :] * (1.0 - coast[:, :, None])
        + np.array([246.0, 247.0, 249.0])[None, None, :] * coast[:, :, None]
    )
    rgba[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return rgba, (x0 * 256 + cx0, y0 * 256 + cy0, cx1 - cx0, cy1 - cy0)


def latlon_to_locator_pct(lat: float, lon: float, crop_box: tuple[int, int, int, int]) -> tuple[float, float]:
    n = 32.0  # 2**5
    px = (lon + 180.0) / 360.0 * n * 256.0
    lat_r = math.radians(lat)
    py = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n * 256.0
    ox, oy, cw, ch = crop_box
    return float(np.clip(100.0 * (px - ox) / cw, 4.0, 96.0)), float(np.clip(100.0 * (py - oy) / ch, 4.0, 96.0))


def build_spark_svg(we_rel: np.ndarray, accent: str) -> str:
    """Frameless, ultra-minimal sculptural cross-section silhouette line."""
    W, H = 136.0, 30.0
    vmin = float(np.min(we_rel)) - 0.3
    vmax = max(float(np.max(we_rel)) + 0.4, vmin + 2.5)
    pts = [
        (3.0 + (i / (len(we_rel) - 1)) * (W - 6.0), H - 3.0 - ((float(v) - vmin) / (vmax - vmin)) * (H - 7.0))
        for i, v in enumerate(we_rel)
    ]
    d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = d + f" L {pts[-1][0]:.1f},{H - 1.0:.1f} L {pts[0][0]:.1f},{H - 1.0:.1f} Z"
    cx, cy = pts[len(pts) // 2]
    return f"""<svg viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" height="{H:.0f}" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{accent}" stop-opacity="0.34"/>
          <stop offset="100%" stop-color="{accent}" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <path d="{area}" fill="url(#sg)"/>
      <path d="{d}" fill="none" stroke="{accent}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="#0B0D10" stroke="{accent}" stroke-width="1.7"/>
    </svg>"""


def build_card_html(card: dict, locator_uri: str) -> str:
    accent = card["accent"]
    ar, ag, ab = card["accent_rgb"]
    loupe_html = ""
    if card.get("loupe_uri"):
        loupe_html = f"""
        <div class="loupe">
          <img src="{card['loupe_uri']}" alt=""/>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Shippori+Mincho:wght@600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px;
    height: 675px;
    overflow: hidden;
    background: #080A0D;
    color: #F5F0E6;
    font-family: 'Hiragino Sans', 'YuGothic', sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .frame {{
    width: 1200px;
    height: 675px;
    padding: 12px;
    display: grid;
    grid-template-columns: 784px 382px;
    gap: 10px;
    background: #080A0D;
  }}
  /* Left 66%: Full-Bleed Sculptural Bare-Earth LiDAR */
  .hero {{
    position: relative;
    width: 784px;
    height: 651px;
    border-radius: 7px;
    overflow: hidden;
    border: 1px solid rgba(245, 240, 230, 0.14);
    background: #10151E;
  }}
  .hero img.dem {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .hero-shade {{
    position: absolute;
    inset: 0;
    background:
      linear-gradient(to bottom, rgba(8,10,13,0.42) 0%, transparent 16%, transparent 68%, rgba(8,10,13,0.90) 100%);
    pointer-events: none;
  }}
  .micro-pill {{
    position: absolute;
    top: 14px;
    left: 14px;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 10px;
    border-radius: 999px;
    background: rgba(9, 12, 16, 0.68);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(245, 240, 230, 0.16);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #EDE6D8;
    white-space: nowrap;
  }}
  .micro-pill .dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: {accent};
    box-shadow: 0 0 8px {accent};
  }}
  /* Frameless floating Japan silhouette top-right of LiDAR */
  .jp-map {{
    position: absolute;
    top: 12px;
    right: 14px;
    width: 76px;
    height: 68px;
    border-radius: 6px;
    background: rgba(9, 12, 16, 0.58);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(245, 240, 230, 0.14);
    padding: 4px;
  }}
  .jp-inner {{
    position: relative;
    width: 100%;
    height: 100%;
  }}
  .jp-inner img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }}
  .jp-pin {{
    position: absolute;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {accent};
    border: 1.5px solid #080A0D;
    box-shadow: 0 0 0 3px rgba({ar},{ag},{ab}, 0.38), 0 0 10px {accent};
    transform: translate(-50%, -50%);
  }}
  .reticle {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }}
  /* Whisper-minimal bottom overlay */
  .caption-bar {{
    position: absolute;
    left: 20px;
    right: 20px;
    bottom: 16px;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
  }}
  .cap-left {{
    min-width: 0;
  }}
  .tag-line {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 5px;
    white-space: nowrap;
  }}
  .id-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: {accent};
  }}
  .cls-tag {{
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 3px;
    background: rgba({ar},{ag},{ab}, 0.16);
    border: 1px solid rgba({ar},{ag},{ab}, 0.48);
    color: #F7F2E8;
  }}
  .place-tag {{
    font-size: 12px;
    color: #CFC7B8;
    letter-spacing: 0.03em;
  }}
  .title-ja {{
    font-family: 'Shippori Mincho', 'Hiragino Mincho ProN', serif;
    font-weight: 700;
    font-size: 26px;
    line-height: 1.18;
    letter-spacing: 0.02em;
    color: #FAF6EE;
    text-shadow: 0 2px 14px rgba(0, 0, 0, 0.75);
    white-space: nowrap;
  }}
  .cap-right {{
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 4px;
    flex-shrink: 0;
    white-space: nowrap;
  }}
  .spark-row {{
    display: flex;
    align-items: center;
    gap: 9px;
  }}
  .relief-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    color: #F5F0E6;
  }}
  .relief-num small {{
    font-family: 'Hiragino Sans', sans-serif;
    font-size: 10px;
    font-weight: 500;
    color: #B8B0A2;
    margin-right: 3px;
  }}
  .meta-mono {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: #ABA395;
  }}
  .scale-inline {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .scale-line {{
    width: 45px; /* ~25m visual cue */
    height: 3px;
    background: #E6DEC8;
    border-radius: 1px;
  }}

  /* Right 34%: Clean Stacked Visual Duo */
  .stack {{
    display: grid;
    grid-template-rows: 1fr 1fr;
    gap: 10px;
    height: 651px;
  }}
  .pane {{
    position: relative;
    border-radius: 7px;
    overflow: hidden;
    border: 1px solid rgba(245, 240, 230, 0.14);
    background: #12161D;
  }}
  .pane img.bg {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .pane-pill {{
    position: absolute;
    top: 12px;
    left: 12px;
    padding: 4px 9px;
    border-radius: 999px;
    background: rgba(9, 12, 16, 0.72);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(245, 240, 230, 0.16);
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.05em;
    color: #EDE6D8;
    white-space: nowrap;
  }}
  .loupe {{
    position: absolute;
    right: 12px;
    bottom: 12px;
    width: 78px;
    height: 78px;
    border-radius: 50%;
    overflow: hidden;
    border: 2px solid {accent};
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.68);
    background: #EAE2D3;
  }}
  .loupe img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
</style>
</head>
<body>
  <div class="frame">
    <div class="hero">
      <img class="dem" src="{card['lidar_uri']}" alt=""/>
      <div class="hero-shade"></div>

      <div class="micro-pill"><span class="dot"></span>1m 航空レーザ裸地陰影</div>

      <div class="jp-map">
        <div class="jp-inner">
          <img src="{locator_uri}" alt=""/>
          <span class="jp-pin" style="left:{card['pin_x']:.1f}%; top:{card['pin_y']:.1f}%"></span>
        </div>
      </div>

      <svg class="reticle" viewBox="0 0 784 651" xmlns="http://www.w3.org/2000/svg">
        <circle cx="392" cy="306" r="64" fill="none" stroke="{accent}" stroke-width="1.3" stroke-dasharray="14,9" stroke-opacity="0.86"/>
        <line x1="392" y1="228" x2="392" y2="250" stroke="{accent}" stroke-width="1.3" stroke-opacity="0.9"/>
        <line x1="392" y1="362" x2="392" y2="384" stroke="{accent}" stroke-width="1.3" stroke-opacity="0.9"/>
        <line x1="314" y1="306" x2="336" y2="306" stroke="{accent}" stroke-width="1.3" stroke-opacity="0.9"/>
        <line x1="448" y1="306" x2="470" y2="306" stroke="{accent}" stroke-width="1.3" stroke-opacity="0.9"/>
      </svg>

      <div class="caption-bar">
        <div class="cap-left">
          <div class="tag-line">
            <span class="id-tag">{card['code']}</span>
            <span class="cls-tag">{card['badge_ja']}</span>
            <span class="place-tag">{card['place_ja']}</span>
          </div>
          <h1 class="title-ja">{card['title_ja']}</h1>
        </div>
        <div class="cap-right">
          <div class="spark-row">
            {card['spark_svg']}
            <span class="relief-num"><small>{card['relief_lbl_ja']}</small>{card['relief_val']}</span>
          </div>
          <div class="meta-mono">
            <span class="scale-inline"><i class="scale-line"></i>50m</span>
            <span>{card['lat']:.4f}°N {card['lon']:.4f}°E</span>
          </div>
        </div>
      </div>
    </div>

    <div class="stack">
      <div class="pane">
        <img class="bg" src="{card['ortho_uri']}" alt=""/>
        <div class="pane-pill">現在 · 樹林冠</div>
        <svg class="reticle" viewBox="0 0 382 320.5">
          <circle cx="191" cy="160.25" r="34" fill="none" stroke="{accent}" stroke-width="1.4" stroke-dasharray="6,5" stroke-opacity="0.9"/>
        </svg>
      </div>
      <div class="pane">
        <img class="bg" src="{card['hist_uri']}" alt=""/>
        <div class="pane-pill">{card['era_ja']}</div>
        <svg class="reticle" viewBox="0 0 382 320.5">
          <circle cx="191" cy="160.25" r="32" fill="none" stroke="#D94234" stroke-width="1.4" stroke-dasharray="6,5" stroke-opacity="0.9"/>
        </svg>
        {loupe_html}
      </div>
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    only_codes = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    CARDS_OUT.mkdir(parents=True, exist_ok=True)
    WORK_HTML.mkdir(parents=True, exist_ok=True)

    store = RAMTileStore(max_mem_items=48)
    r6_map = {
        c["code"]: c
        for c in json.loads((ROOT / "viewer/public/data/symbol_r6_candidates.json").read_text()).get("candidates", [])
        if c.get("code")
    }

    locator_rgba, crop_box = build_japan_locator_rgba(store)
    locator_uri = _data_uri(locator_rgba, mode="RGBA")

    manifest_out = []
    for spec in TOP20_SPECS:
        code = spec["code"]
        if only_codes and code not in only_codes:
            continue
        c = r6_map[code]
        la, lo = float(c["lat"]), float(c["lon"])
        cls = c["predicted_class"]
        cm = CLASS_META[cls]

        # Shift center slightly south by 7m so optical center of monument sits at y=306/651 (above bottom caption fade)
        la_view = la - (7.0 / 111320.0)
        span_m = 210.0
        elev_210, _, _ = fetch_submeter_05m_grid(store, la_view, lo, span_m=span_m, grid_n=420)
        if elev_210 is None or not np.isfinite(elev_210).any():
            elev_210 = store.crop_dem_elev("dem1a_png", 17, la_view, lo, span_m=span_m)
        if elev_210 is None or not np.isfinite(elev_210).any():
            _, elev_210, _, _, _ = render_rrim_and_dem_grid(store, la_view, lo, span_m=span_m, strict_1m=True)

        lidar_rgb = render_imhof_lidar_rect(elev_210, span_m=span_m, out_w=1568, out_h=1302)

        # True W->E cross-section centered on exact monument coordinate (la, lo)
        elev_c, _, _ = fetch_submeter_05m_grid(store, la, lo, span_m=180.0, grid_n=360)
        if elev_c is None or not np.isfinite(elev_c).any():
            elev_c = store.crop_dem_elev("dem1a_png", 17, la, lo, span_m=180.0)
        if elev_c is None or not np.isfinite(elev_c).any():
            _, elev_c, _, _, _ = render_rrim_and_dem_grid(store, la, lo, span_m=180.0, strict_1m=True)
        Hc, Wc = elev_c.shape
        px_mc = 180.0 / float(Hc)
        rad6 = max(2, int(round(6.0 / px_mc)))
        cy0, cx0 = Hc // 2, Wc // 2
        fin_c = np.where(np.isfinite(elev_c), elev_c, float(np.nanmedian(elev_c)))
        if cls in ("burial_mound", "castle_ruin", "megalith_iwakura"):
            sub = fin_c[cy0 - rad6 : cy0 + rad6 + 1, cx0 - rad6 : cx0 + rad6 + 1]
            dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
            ypk, xpk = cy0 - rad6 + int(dy), cx0 - rad6 + int(dx)
        else:
            ypk, xpk = cy0, cx0

        offs_px = np.linspace(-70.0, 70.0, 121) / px_mc
        xs_we = np.clip(np.round(xpk + offs_px).astype(int), 0, Wc - 1)
        we_abs = gaussian_filter(fin_c[ypk, xs_we].astype(np.float32), sigma=1.0)
        ref_base = float(np.percentile(np.concatenate([we_abs[:22], we_abs[-22:]]), 30))
        we_rel = we_abs - ref_base

        el300_05, _, _ = fetch_submeter_05m_grid(store, la, lo, span_m=300.0, grid_n=192)
        if el300_05 is not None and np.isfinite(el300_05).any():
            elev_300 = el300_05
        else:
            _, elev_300, _, _, _ = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        m = compute_patch_morphometrics(elev_300, 300.0)
        _, _, mean_d, _, _ = azimuthal_8octant_stats(elev_300, 96, 96)
        dome_v = float(m["dog_dome_m"])
        if dome_v >= 1.2:
            relief_lbl_ja, relief_val = "比高", f"+{dome_v:.1f}m"
        elif mean_d >= 1.5:
            relief_lbl_ja, relief_val = "比高", f"+{mean_d:.1f}m"
        else:
            cut_v = float(np.percentile(we_abs[40:81], 90) - np.percentile(we_abs[40:81], 10))
            relief_lbl_ja, relief_val = "切岸段差", f"{cut_v:.1f}m"

        # Present canopy ortho (382:320.5 aspect)
        ortho_sq = store.crop_xyz_rgb(
            lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
            la,
            lo,
            18,
            520,
        )
        if float(ortho_sq.std()) < 4.0:
            ortho_sq = store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
                la,
                lo,
                17,
                420,
            )
        oh, ow = ortho_sq.shape[:2]
        ch = int(round(ow * (320.5 / 382.0)))
        y0o = (oh - ch) // 2
        ortho_im = Image.fromarray(ortho_sq[y0o : y0o + ch, :]).resize((764, 641), Image.Resampling.LANCZOS)
        ortho_im = ImageEnhance.Contrast(ortho_im).enhance(1.08)
        ortho_im = ImageEnhance.Color(ortho_im).enhance(1.06)

        # Historical map or 1945 B-29 aerial / GSI modern absence map (382:320.5 aspect)
        rf, ep = c.get("region_folder", ""), c.get("epoch", "")
        h_ov = spec.get("hist_url_override") or c.get("hist_url_override")
        if ep == "kanto_rapid" or (h_ov and "Kanto_Rapid" in h_ov):
            h_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            z_h, crop_h = 16, 240
        elif h_ov:
            h_fn = lambda z, x, y, tpl=h_ov: tpl.format(z=z, x=x, y=y)
            z_h, crop_h = (17, 360) if ("ort_USA10" in h_ov or "gazo1" in h_ov) else (16, 240)
        elif rf and ep and ep != "none":
            z_h = 16 if ep in ("2man", "00") else 15
            crop_h = 230 if z_h == 16 else 150
            h_fn = lambda z, x, y, rf=rf, ep=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"
        else:
            h_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png"
            z_h, crop_h = 16, 240
        hist_sq = store.crop_xyz_rgb(h_fn, la, lo, z_h, crop_h)
        if float(hist_sq.std()) < 3.5:
            # Rural mountain site outside historical sheet: show GSI modern map absence cleanly
            h_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png"
            z_h, crop_h = 16, 240
            hist_sq = store.crop_xyz_rgb(h_fn, la, lo, z_h, crop_h)
        hh, hw = hist_sq.shape[:2]
        ch_h = int(round(hw * (320.5 / 382.0)))
        y0h = (hh - ch_h) // 2
        hist_im = Image.fromarray(hist_sq[y0h : y0h + ch_h, :]).resize((764, 641), Image.Resampling.LANCZOS)
        hist_im = hist_im.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=3))

        loupe_uri = None
        arch_mode = spec.get("archive_mode", cm["archive_mode"])
        if arch_mode == "symbol":
            r_lp = int(spec.get("loupe_r", 26 if z_h == 16 else 17))
            sym_la = float(spec.get("sym_lat", la))
            sym_lo = float(spec.get("sym_lon", lo))
            sym_sq = store.crop_xyz_rgb(h_fn, sym_la, sym_lo, z_h, crop_h) if ("sym_lat" in spec) else hist_sq
            cyh, cxh = sym_sq.shape[0] // 2, sym_sq.shape[1] // 2
            lp = Image.fromarray(sym_sq[cyh - r_lp : cyh + r_lp, cxh - r_lp : cxh + r_lp]).resize(
                (160, 160), Image.Resampling.LANCZOS
            )
            lp = ImageEnhance.Contrast(lp).enhance(1.16)
            loupe_uri = _data_uri(np.asarray(lp), jpeg_q=95)

        pin_x, pin_y = latlon_to_locator_pct(la, lo, crop_box)
        slug = f"{spec['rank']:02d}_{code}"

        card_rec = {
            **spec,
            "slug": slug,
            "lat": la,
            "lon": lo,
            "badge_ja": spec.get("badge_ja", cm["badge_ja"]),
            "accent": cm["accent"],
            "accent_rgb": cm["accent_rgb"],
            "lidar_uri": _data_uri(lidar_rgb, jpeg_q=95),
            "ortho_uri": _data_uri(np.asarray(ortho_im), jpeg_q=94),
            "hist_uri": _data_uri(np.asarray(hist_im), jpeg_q=95),
            "loupe_uri": loupe_uri,
            "spark_svg": build_spark_svg(we_rel, cm["accent"]),
            "relief_lbl_ja": relief_lbl_ja,
            "relief_val": relief_val,
            "pin_x": pin_x,
            "pin_y": pin_y,
        }

        (WORK_HTML / f"{slug}.html").write_text(build_card_html(card_rec, locator_uri), encoding="utf-8")
        manifest_out.append(
            {
                "rank": spec["rank"],
                "code": code,
                "slug": slug,
                "place_ja": spec["place_ja"],
                "title_ja": spec["title_ja"],
                "era_ja": spec["era_ja"],
                "badge_ja": spec.get("badge_ja", cm["badge_ja"]),
                "accent": cm["accent"],
                "score": round(float(c["score"]), 4),
                "lat": la,
                "lon": lo,
                "relief_lbl_ja": relief_lbl_ja,
                "relief_val": relief_val,
                "scarp_deg": round(float(m["scarp_p90_deg"]), 1),
                "image": f"./cards/{slug}.png",
                "atlas_url": f"./shrine_atlas.html#17/{la:.6f}/{lo:.6f}/{code}",
            }
        )
        store.flush_ram()
        print(f"[JP Card] #{spec['rank']:02d} {code:8s} {spec['place_ja']} · {spec['title_ja']}", flush=True)

    if only_codes is None:
        (CARDS_OUT / "manifest.json").write_text(
            json.dumps({"count": len(manifest_out), "cards": manifest_out}, ensure_ascii=False, indent=2)
        )
    elif manifest_out:
        mpath = CARDS_OUT / "manifest.json"
        existing = json.loads(mpath.read_text()).get("cards", []) if mpath.exists() else []
        by_code = {item["code"]: item for item in existing}
        for item in manifest_out:
            by_code[item["code"]] = item
        merged = sorted(by_code.values(), key=lambda x: int(x["rank"]))
        mpath.write_text(json.dumps({"count": len(merged), "cards": merged}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
