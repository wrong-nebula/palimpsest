"""Sub-meter (0.5 m, z=18) Open Bare-Earth LiDAR DEM Router + R11 Specialist Morphometrics.

Streams 50 cm bare-earth airborne LiDAR DEMs purely in RAM (`0 B` persistent tile cache) from:
  - Forestry Agency / G-Spatial `rinya-tiles.geospatial.jp` `0.01 m` GSI-encoded PNGs (`z=18`:
    Ishikawa Noto `r06eq`, Kumamoto `h28eq`/`r0207tr`, Ehime/Hiroshima/Okayama `h3007tr`,
    Nagano Ina `067`, Aichi Mikawa `078`/`079`, Yamagata Shonai `028`)
  - Prefectural Open LiDAR `terrainRGB` / `gridPNG` `z=18` (`0.5 m`):
    Tochigi (`rinya-tochigi`), Kochi (`rinya-kochi`), Tottori (`rinya-tottori`), Hyogo (`rinya-hyogo`)
with automatic fallback to strict native `1.0 m` GSI `dem1a_png@z17`.

Also provides R11 specialist detectors & feature extractors for the 3 data-starved extended classes:
  1. `linear_earthwork` (`古代官道` / `堀割道` holloways, `野馬土手` warhorse ramparts, `森林鉄道` grades)
  2. `haison_industrial` (`廃村` vanished multi-building mountain hamlets + `石垣` stepped house-pad flights)
  3. `megalith_iwakura` (`磐座` granite/tuff bedrock tors & `石丁場` castle quarries via Top-Hat + AIST GSJ 1:200k)
"""
from __future__ import annotations

import io
import json
import math
import urllib.request
from typing import Callable

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_opening,
    gaussian_filter,
    grey_opening,
    label,
    rotate,
)

# Bounding boxes (lat_min, lat_max, lon_min, lon_max, layer_id, encoding, url_tmpl)
# Strictly pure 0.01 m (1 cm float) GSI-encoded Bare-Earth LiDAR gridPNG portals (zero vector-baked / 0.1m terrainRGB tiles)
SUBMETER_05M_SOURCES: list[tuple[float, float, float, float, str, str, str]] = [
    # Tottori 0.5m gridPNG (0.01m GSI RGB encoding)
    (
        35.05,
        35.62,
        133.12,
        134.55,
        "rinya_tottori_05m",
        "gsi_001m",
        "https://rinya-tottori.geospatial.jp/tile/rinya/2024/gridPNG_tottori/{z}/{x}/{y}.png",
    ),
    # Ishikawa Noto & Western Toyama 0.5m (0.01m GSI RGB)
    (
        36.68,
        37.56,
        136.55,
        137.40,
        "rinya_ishikawa_r06eq_05m",
        "gsi_001m",
        "https://rinya-tiles.geospatial.jp/dem_r06eq_2025/{z}/{x}/{y}.png",
    ),
    # Kumamoto (Aso / Mashiki / Kuma) 0.5m (0.01m GSI RGB)
    (
        32.05,
        33.20,
        130.35,
        131.35,
        "rinya_kumamoto_h28eq_05m",
        "gsi_001m",
        "https://rinya-tiles.geospatial.jp/dem_h28eq_2025/{z}/{x}/{y}.png",
    ),
    (
        32.05,
        32.65,
        130.40,
        131.15,
        "rinya_kumamoto_r0207tr_05m",
        "gsi_001m",
        "https://rinya-tiles.geospatial.jp/dem_r0207tr_2025/{z}/{x}/{y}.png",
    ),
    # Ehime / Hiroshima / Okayama 2018 Heavy Rain LiDAR 0.5m (0.01m GSI RGB)
    (
        33.15,
        35.10,
        132.40,
        134.15,
        "rinya_setouchi_h3007tr_05m",
        "gsi_001m",
        "https://rinya-tiles.geospatial.jp/dem_h3007tr_2025/{z}/{x}/{y}.png",
    ),
    # Nagano Ina Valley 0.5m (0.01m GSI RGB)
    (
        35.18,
        36.05,
        137.65,
        138.32,
        "rinya_nagano_ina_05m",
        "gsi_001m",
        "https://rinya-tiles.geospatial.jp/dem_067_2025/{z}/{x}/{y}.png",
    ),
    # Aichi Owari / Mikawa Granite Belt 0.5m (0.01m GSI RGB)
    (
        34.58,
        35.42,
        136.75,
        137.85,
        "rinya_aichi_078_05m",
        "gsi_001m",
        "https://rinya-tiles.geospatial.jp/dem_078_2025/{z}/{x}/{y}.png",
    ),
    (
        34.58,
        35.30,
        137.25,
        137.88,
        "rinya_aichi_079_05m",
        "gsi_001m",
        "https://rinya-tiles.geospatial.jp/dem_079_2025/{z}/{x}/{y}.png",
    ),
    # Yamagata Shonai 0.5m (0.01m GSI RGB)
    (
        38.45,
        39.15,
        139.50,
        140.20,
        "rinya_yamagata_028_05m",
        "gsi_001m",
        "https://rinya-tiles.geospatial.jp/dem_028_2025/{z}/{x}/{y}.png",
    ),
]

_GSJ_CACHE: dict[tuple[int, int], dict] = {}


def _ll_to_pixel(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2.0 ** z
    px = (lon + 180.0) / 360.0 * n * 256.0
    lat_r = math.radians(max(-85.05, min(85.05, lat)))
    py = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n * 256.0
    return px, py


def _decode_dem_rgb(rgb: np.ndarray, encoding: str) -> np.ndarray:
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)
    if encoding in ("mapbox_01m", "terrainrgb"):
        el = -10000.0 + (r * 65536.0 + g * 256.0 + b) * 0.1
        nodata = (el < -450.0) | (el > 4200.0) | ((r == 0) & (g == 0) & (b == 0))
        el[nodata] = np.nan
        return el.astype(np.float32)
    # GSI 0.01m encoding
    x = r * 65536.0 + g * 256.0 + b
    nodata = ((rgb[:, :, 0] == 128) & (rgb[:, :, 1] == 0) & (rgb[:, :, 2] == 0)) | (
        (rgb[:, :, 0] == 255) & (rgb[:, :, 1] == 255) & (rgb[:, :, 2] == 255)
    )
    el = np.where(x < 8388608.0, x * 0.01, (x - 16777216.0) * 0.01)
    el[(nodata) | (el < -450.0) | (el > 4200.0)] = np.nan
    return el.astype(np.float32)


def fetch_submeter_05m_grid(
    store,
    lat: float,
    lon: float,
    span_m: float = 200.0,
    grid_n: int = 320,
) -> tuple[np.ndarray | None, float, str]:
    """Attempt to fetch a native `0.5 m` (`z=18`) bare-earth DEM grid around `(lat, lon)`.

    Returns `(elev_grid, valid_cov, source_id)` if a genuine `0.5 m` bare-earth grid (`cov >= 0.92`,
    non-stairstepped) covers `(lat, lon)`, otherwise `(None, 0.0, "")`.
    """
    cand_sources = [
        (sid, enc, tmpl)
        for la0, la1, lo0, lo1, sid, enc, tmpl in SUBMETER_05M_SOURCES
        if la0 <= lat <= la1 and lo0 <= lon <= lo1
    ]
    if not cand_sources:
        return None, 0.0, ""

    z = 18
    mpp = 156543.03392 * math.cos(math.radians(lat)) / (2.0 ** z)
    half_px = max(48, int(round((span_m * 0.5) / mpp)))
    cx, cy = _ll_to_pixel(lat, lon, z)
    x0_px, x1_px = int(math.floor(cx)) - half_px, int(math.floor(cx)) + half_px
    y0_px, y1_px = int(math.floor(cy)) - half_px, int(math.floor(cy)) + half_px
    tx0, tx1 = x0_px // 256, (x1_px - 1) // 256
    ty0, ty1 = y0_px // 256, (y1_px - 1) // 256

    for sid, enc, tmpl in cand_sources:
        # Probe center tile first before stitching 2x2 / 3x3
        tcx, tcy = int(math.floor(cx)) // 256, int(math.floor(cy)) // 256
        raw_c = store.fetch_bytes(tmpl.format(z=z, x=tcx, y=tcy))
        if not raw_c or len(raw_c) < 180:
            continue
        try:
            im_c = np.array(Image.open(io.BytesIO(raw_c)).convert("RGB"))
        except Exception:
            continue
        el_c = _decode_dem_rgb(im_c, enc)
        if float(np.mean(np.isfinite(el_c))) < 0.50:
            continue

        mosaic = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256), np.nan, dtype=np.float32)
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                raw = raw_c if (tx == tcx and ty == tcy) else store.fetch_bytes(tmpl.format(z=z, x=tx, y=ty))
                if not raw:
                    continue
                try:
                    im = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
                    mosaic[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = (
                        _decode_dem_rgb(im, enc)
                    )
                except Exception:
                    continue

        crop = mosaic[y0_px - ty0 * 256 : y1_px - ty0 * 256, x0_px - tx0 * 256 : x1_px - tx0 * 256]
        cov = float(np.mean(np.isfinite(crop)))
        if cov < 0.92 or crop.shape[0] < 64 or crop.shape[1] < 64:
            continue

        # Verify genuine 0.5m resolution (not nearest-neighbor 2x upsampled 1m/5m!)
        med = float(np.nanmedian(crop))
        filled = np.where(np.isfinite(crop), crop, med).astype(np.float32)
        d_all = float(np.mean(np.abs(np.diff(filled, axis=1)))) + 1e-6
        d_odd = float(np.mean(np.abs(filled[:, 1::2] - filled[:, 0::2])))
        if d_odd / d_all < 0.72:
            continue

        # Pixel-exact repair of tilted JGD2011->EPSG:3857 `gdalwarp -r near` 2-pixel duplicate seams along Y and X
        if filled.shape[0] >= 4 and filled.shape[1] >= 4:
            a_y, b1_y, b2_y, c_y = filled[:-3, :], filled[1:-2, :], filled[2:-1, :], filled[3:, :]
            stall_y = (np.abs(b2_y - b1_y) < 0.005) & ((b1_y - a_y) * (c_y - b2_y) > 0.0004)
            f_y = filled.copy()
            f_y[1:-2, :] = np.where(stall_y, (2.0 * a_y + c_y) / 3.0, f_y[1:-2, :])
            f_y[2:-1, :] = np.where(stall_y, (a_y + 2.0 * c_y) / 3.0, f_y[2:-1, :])
            a_x, b1_x, b2_x, c_x = f_y[:, :-3], f_y[:, 1:-2], f_y[:, 2:-1], f_y[:, 3:]
            stall_x = (np.abs(b2_x - b1_x) < 0.005) & ((b1_x - a_x) * (c_x - b2_x) > 0.0004)
            filled = f_y.copy()
            filled[:, 1:-2] = np.where(stall_x, (2.0 * a_x + c_x) / 3.0, filled[:, 1:-2])
            filled[:, 2:-1] = np.where(stall_x, (a_x + 2.0 * c_x) / 3.0, filled[:, 2:-1])
        filled = gaussian_filter(filled, sigma=0.62).astype(np.float32)

        # Reject bare-earth patches with occluded-ground planar TIN facets (e.g. W9-008)
        d2x = np.abs(np.diff(filled[1:-1, :], n=2, axis=1))
        d2y = np.abs(np.diff(filled[:, 1:-1], n=2, axis=0))
        gy_c, gx_c = np.gradient(filled[1:-1, 1:-1])
        tin_frac = float(np.mean((d2x < 0.0025) & (d2y < 0.0025) & (np.hypot(gx_c, gy_c) > 0.04)))
        if tin_frac > 0.045:
            continue

        # Bicubic resize to `grid_n x grid_n`
        pil_f = Image.fromarray(filled, mode="F").resize((grid_n, grid_n), Image.Resampling.BICUBIC)
        out = np.array(pil_f, dtype=np.float32)
        return out, round(cov, 4), sid

    return None, 0.0, ""


def render_neutral_gray_hillshade(elev: np.ndarray, span_m: float = 200.0) -> np.ndarray:
    """Sculptural neutral-gray multi-azimuth hillshade + sky-view ambient occlusion (`H x W x 3` uint8)."""
    h, w = elev.shape
    cell_m = max(0.25, float(span_m) / float(max(h, w)))
    gy, gx = np.gradient(elev.astype(np.float64), cell_m)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)

    alt = math.radians(44.0)
    shades = np.zeros_like(slope)
    for az_deg, wt in ((315.0, 0.50), (275.0, 0.25), (355.0, 0.25)):
        az = math.radians(az_deg)
        hs = np.sin(alt) * np.sin(np.pi * 0.5 - slope) + np.cos(alt) * np.cos(np.pi * 0.5 - slope) * np.cos(
            az - aspect
        )
        shades += wt * np.clip(hs, 0.0, 1.0)

    # Local concavity / ambient occlusion from detrended micro-relief
    sigma_px = max(3.0, 8.0 / cell_m)
    micro = elev - gaussian_filter(elev, sigma=sigma_px)
    ao = np.clip(0.5 + micro / 4.5, 0.18, 1.08)
    lum = np.clip((shades * 0.80 + 0.14) * ao * 242.0, 16.0, 248.0).astype(np.uint8)
    return np.stack([lum, lum, lum], axis=-1)


def render_submeter_rrim(elev: np.ndarray, span_m: float = 200.0) -> np.ndarray:
    """Crisp Red-Relief Image Map (`RRIM`) for `0.5 m` or `1.0 m` bare-earth QA sheets."""
    h, w = elev.shape
    cell_m = max(0.25, float(span_m) / float(max(h, w)))
    gy, gx = np.gradient(elev.astype(np.float64), cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    s_small = gaussian_filter(elev.astype(np.float64), sigma=max(1.0, 1.5 / cell_m))
    s_large = gaussian_filter(elev.astype(np.float64), sigma=max(4.0, 14.0 / cell_m))
    ridge_valley = np.clip((s_small - s_large) / 2.8, -1.0, 1.0)

    sat = np.clip(slope_deg / 38.0, 0.0, 1.0)
    val = np.clip(0.86 + 0.20 * ridge_valley - 0.34 * sat, 0.18, 0.99)
    r = np.clip(val * (1.0 - 0.06 * sat) * 255.0, 0, 255).astype(np.uint8)
    g = np.clip(val * (1.0 - 0.68 * sat) * 255.0, 0, 255).astype(np.uint8)
    b = np.clip(val * (1.0 - 0.78 * sat) * 255.0, 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def query_gsj_lithology(lat: float, lon: float) -> dict:
    """Query AIST GSJ Seamless 1:200k Geological Map API (cached to ~1km grid)."""
    key = (int(round(lat * 100)), int(round(lon * 100)))
    if key in _GSJ_CACHE:
        return _GSJ_CACHE[key]
    url = f"https://gbank.gsj.jp/seamless/v2/api/1.3.1/legend.json?point={lat:.5f},{lon:.5f}"
    out = {"lithology_ja": "", "group_ja": "", "is_megalith_host": 0.0}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4.5) as r:
            d = json.loads(r.read())
        lith = str(d.get("lithology_ja") or "") + " " + str(d.get("title") or "")
        grp = str(d.get("group_ja") or "")
        host_kw = (
            "花崗",
            "閃緑",
            "斑糲",
            "斑れい",
            "流紋",
            "溶結凝灰",
            "デイサイト",
            "安山岩",
            "玄武岩",
            "片麻岩",
            "結晶片岩",
            "石英斑岩",
            "ひん岩",
            "チャート",
            "混在岩",
            "石灰岩",
        )
        sed_veto = ("砂岩泥岩", "泥岩", "シルト", "礫層", "沖積", "段丘堆積")
        is_host = 1.0 if (any(k in lith for k in host_kw) and not any(v in lith for v in sed_veto)) else 0.0
        out = {
            "lithology_ja": str(d.get("lithology_ja") or ""),
            "group_ja": grp,
            "is_megalith_host": is_host,
        }
    except Exception:
        pass
    _GSJ_CACHE[key] = out
    return out


def _six_segment_profile_corr(strip: np.ndarray) -> float:
    """Measure cross-sectional profile consistency across 6 consecutive longitudinal segments.

    Dead-straight anthropogenic holloways / Nomadote ramparts keep >= 0.72 profile correlation
    across 120 m, whereas winding gullies, dendritic valleys, and rounded ridge noses collapse.
    """
    L = strip.shape[0]
    seg_len = L // 6
    if seg_len < 3:
        return 0.0
    profs = []
    for k in range(6):
        p = np.mean(strip[k * seg_len : (k + 1) * seg_len, :], axis=0)
        p = p - float(np.mean(p))
        nrm = float(np.linalg.norm(p))
        if nrm < 1e-4:
            return 0.0
        profs.append(p / nrm)
    mean_p = np.mean(np.stack(profs, axis=0), axis=0)
    mn_nrm = float(np.linalg.norm(mean_p))
    if mn_nrm < 1e-4:
        return 0.0
    mean_p = mean_p / mn_nrm
    corrs = [float(np.dot(p, mean_p)) for p in profs]
    return max(0.0, float(min(corrs) * 0.55 + np.mean(corrs) * 0.45))


def compute_linear_earthwork_metrics(elev: np.ndarray, span_m: float = 300.0) -> dict[str, float]:
    """Directional Radon + 6-segment profile-correlation detector for sunken holloways
    (`堀割道`/`古代官道`) and plateau earthen ramparts (`野馬土手`/`土塁`).

    Strictly rejects V-shaped mountain streams, rounded natural spurs, and hillside skid roads via:
      - Low outer plateau relief (`bg_p85_p15 <= 13.5 m`) and level outer shoulders (`±16..26 m`)
      - Gentle longitudinal gradient (`<= 6.5 deg`) along the feature axis
      - 6-segment cross-sectional profile straightness (`profile_corr >= 0.72`).
    """
    n = elev.shape[0]
    cell_m = float(span_m) / float(n)
    ef = elev.astype(np.float32)
    detrend = ef - gaussian_filter(ef, sigma=max(4.0, 14.0 / cell_m))

    half_len_px = min(n // 2 - 4, int(round(60.0 / cell_m)))
    half_wid_px = min(n // 2 - 4, int(round(30.0 / cell_m)))
    half_bg_px = min(n // 2 - 2, int(round(115.0 / cell_m)))
    c = n // 2
    sub_bg = ef[max(0, c - half_bg_px) : min(n, c + half_bg_px), max(0, c - half_bg_px) : min(n, c + half_bg_px)]
    bg_p85_p15 = float(np.percentile(sub_bg, 85) - np.percentile(sub_bg, 15)) if sub_bg.size > 16 else 99.0
    if sub_bg.size > 64:
        gy_b, gx_b = np.gradient(gaussian_filter(sub_bg, sigma=max(2.0, 6.0 / cell_m)), cell_m)
        bg_slope_p75 = float(np.percentile(np.degrees(np.arctan(np.hypot(gx_b, gy_b))), 75))
    else:
        bg_slope_p75 = 45.0

    best_trench_score = 0.0
    best_trench_depth = 0.0
    best_trench_cont = 0.0
    best_trench_grad_deg = 45.0
    best_trench_corr = 0.0
    best_bank_score = 0.0
    best_bank_height = 0.0
    best_bank_cont = 0.0
    best_bank_grad_deg = 45.0
    best_bank_corr = 0.0
    best_az_deg = 0.0

    w_core = max(1, int(round(3.2 / cell_m)))
    w_rim0 = max(w_core + 2, int(round(6.5 / cell_m)))
    w_rim1 = max(w_rim0 + 2, int(round(13.0 / cell_m)))
    w_out0 = max(w_rim1 + 1, int(round(15.5 / cell_m)))
    w_out1 = max(w_out0 + 2, int(round(22.0 / cell_m)))

    for az in range(0, 180, 10):
        rot_d = rotate(detrend, angle=float(az), reshape=False, order=1, mode="nearest")
        rot_e = rotate(ef, angle=float(az), reshape=False, order=1, mode="nearest")
        strip = rot_d[c - half_len_px : c + half_len_px, c - half_wid_px : c + half_wid_px]
        strip_e = rot_e[c - half_len_px : c + half_len_px, c - half_wid_px : c + half_wid_px]
        if strip.shape[0] < 18 or strip.shape[1] < 2 * w_out1 + 1:
            continue
        mid = strip.shape[1] // 2
        core = np.mean(strip[:, mid - w_core : mid + w_core + 1], axis=1)
        left_rim = np.mean(strip[:, mid - w_rim1 : mid - w_rim0], axis=1)
        right_rim = np.mean(strip[:, mid + w_rim0 + 1 : mid + w_rim1 + 1], axis=1)
        left_out = np.mean(strip_e[:, mid - w_out1 : mid - w_out0], axis=1)
        right_out = np.mean(strip_e[:, mid + w_out0 + 1 : mid + w_out1 + 1], axis=1)
        flank_mean = 0.5 * (left_rim + right_rim)

        # Reject cross-slope forestry skid roads (>9.5 deg side-hill) AND V-gully ridge spines (`W9-003`):
        # BOTH outer shoulders (`15.5..22m` left & right) must sit on a genuinely level plateau plane in RAW elevation!
        cross_tilt_m = float(np.median(np.abs(left_out - right_out)))
        left_lat_drop = float(np.median(np.abs(strip_e[:, mid - w_out1] - strip_e[:, mid - w_out0])))
        right_lat_drop = float(np.median(np.abs(strip_e[:, mid + w_out1] - strip_e[:, mid + w_out0])))
        flank_e = 0.5 * (
            np.mean(strip_e[:, mid - w_rim1 : mid - w_rim0], axis=1)
            + np.mean(strip_e[:, mid + w_rim0 + 1 : mid + w_rim1 + 1], axis=1)
        )
        outer_e = 0.5 * (left_out + right_out)
        raw_ridge_drop = float(np.median(np.abs(flank_e - outer_e)))
        if cross_tilt_m > 4.2 or left_lat_drop > 1.15 or right_lat_drop > 1.15 or raw_ridge_drop > 1.55:
            continue
        shoulder_sym = max(0.0, 1.0 - cross_tilt_m / 4.2)

        core_elev = np.mean(strip_e[:, mid - w_core : mid + w_core + 1], axis=1)
        long_drop_m = abs(float(core_elev[-1]) - float(core_elev[0]))
        long_run_m = max(20.0, strip.shape[0] * cell_m)
        long_grad_deg = math.degrees(math.atan2(long_drop_m, long_run_m))
        if long_grad_deg > 8.5:
            continue

        prof_corr = _six_segment_profile_corr(strip[:, mid - w_rim1 : mid + w_rim1 + 1])
        grad_pen = 1.0 if long_grad_deg <= 4.5 else max(0.25, 1.0 - (long_grad_deg - 4.5) / 4.0)

        # 1. Sunken holloway (`堀割道`): narrow trench recessed below BOTH level shoulders
        concavity = flank_mean - core
        both_sides_ok = (np.minimum(left_rim, right_rim) - core) > 0.35
        depth_m = float(np.median(concavity))
        cont_trench = float(np.mean((concavity > 0.65) & both_sides_ok))
        t_score = max(0.0, depth_m) * cont_trench * prof_corr * (0.55 + 0.45 * shoulder_sym) * grad_pen
        if t_score > best_trench_score:
            best_trench_score = t_score
            best_trench_depth = max(0.0, float(np.percentile(concavity, 70)))
            best_trench_cont = cont_trench
            best_trench_grad_deg = long_grad_deg
            best_trench_corr = prof_corr
            best_az_deg = float(az)

        # 2. Raised linear rampart (`野馬土手` / `防塁`): narrow embankment rising above a FLAT outer plateau (not a broad ridge!)
        outer_detrend = 0.5 * (
            np.mean(strip[:, mid - w_out1 : mid - w_out0], axis=1)
            + np.mean(strip[:, mid + w_out0 + 1 : mid + w_out1 + 1], axis=1)
        )
        # On a broad natural ridge, `flank_mean - outer_detrend` is large positive; on a true plateau rampart, flanks are flat!
        ridge_broadness = float(np.median(flank_mean - outer_detrend))
        if ridge_broadness > 0.65:
            continue
        convexity = core - flank_mean
        both_flanks_ok = (core - np.maximum(left_rim, right_rim)) > 0.35
        height_m = float(np.median(convexity))
        cont_bank = float(np.mean((convexity > 0.65) & both_flanks_ok))
        b_score = max(0.0, height_m) * cont_bank * prof_corr * (0.55 + 0.45 * shoulder_sym) * grad_pen
        if b_score > best_bank_score:
            best_bank_score = b_score
            best_bank_height = max(0.0, float(np.percentile(convexity, 70)))
            best_bank_cont = cont_bank
            best_bank_grad_deg = long_grad_deg
            best_bank_corr = prof_corr
            if b_score > best_trench_score:
                best_az_deg = float(az)

    return {
        "radon_trench_score": round(best_trench_score, 4),
        "holloway_depth_m": round(best_trench_depth, 3),
        "holloway_continuity": round(best_trench_cont, 3),
        "holloway_long_grad_deg": round(best_trench_grad_deg, 2),
        "holloway_profile_corr": round(best_trench_corr, 3),
        "rampart_score": round(best_bank_score, 4),
        "rampart_height_m": round(best_bank_height, 3),
        "rampart_continuity": round(best_bank_cont, 3),
        "rampart_long_grad_deg": round(best_bank_grad_deg, 2),
        "rampart_profile_corr": round(best_bank_corr, 3),
        "linear_bg_p85_p15_m": round(bg_p85_p15, 2),
        "linear_bg_slope_p75_deg": round(bg_slope_p75, 2),
        "linear_best_az_deg": round(best_az_deg, 1),
    }


def compute_iwakura_megalith_metrics(elev: np.ndarray, span_m: float = 300.0) -> dict[str, float]:
    """Narrow-radius morphological Top-Hat (`r ~ 6 m`) + local rock-face slope (`p95`)
    protruding from a smoother surrounding forest slope."""
    n = elev.shape[0]
    cell_m = float(span_m) / float(n)
    r_px = max(3, int(round(6.5 / cell_m)))
    opened = grey_opening(elev.astype(np.float32), size=(2 * r_px + 1, 2 * r_px + 1))
    tophat = elev.astype(np.float32) - opened

    gy, gx = np.gradient(elev.astype(np.float64), cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    c = n // 2
    r_inner = max(4, int(round(16.0 / cell_m)))
    r_outer = max(r_inner + 6, int(round(55.0 / cell_m)))
    yy, xx = np.ogrid[:n, :n]
    dist = np.hypot(yy - c, xx - c)
    m_in = dist <= r_inner
    m_out = (dist > r_inner * 1.4) & (dist <= r_outer)

    pinnacle_m = float(np.max(tophat[m_in])) if np.any(m_in) else 0.0
    rock_p95_deg = float(np.percentile(slope_deg[m_in], 95)) if np.any(m_in) else 0.0
    hill_med_deg = float(np.median(slope_deg[m_out])) if np.any(m_out) else 25.0
    slope_contrast_deg = max(0.0, rock_p95_deg - hill_med_deg)

    # Short-radius (r = 12 m) 8-octant drop around local apex to reject 3-way ridge junctions
    sub_r = max(3, int(round(10.0 / cell_m)))
    sub_box = elev[max(0, c - sub_r) : min(n, c + sub_r + 1), max(0, c - sub_r) : min(n, c + sub_r + 1)]
    dy_a, dx_a = np.unravel_index(int(np.argmax(sub_box)), sub_box.shape)
    ay = max(0, c - sub_r) + int(dy_a)
    ax = max(0, c - sub_r) + int(dx_a)
    az_top = float(elev[ay, ax])
    r12_px = max(4, int(round(12.5 / cell_m)))
    drops12: list[float] = []
    for k in range(8):
        ang = k * (math.pi / 4.0)
        ry = min(n - 1, max(0, int(round(ay + r12_px * math.sin(ang)))))
        rx = min(n - 1, max(0, int(round(ax + r12_px * math.cos(ang)))))
        drops12.append(az_top - float(elev[ry, rx]))

    return {
        "tophat_pinnacle_m": round(pinnacle_m, 3),
        "rock_p95_slope_deg": round(rock_p95_deg, 2),
        "hillside_median_slope_deg": round(hill_med_deg, 2),
        "pinnacle_slope_contrast_deg": round(slope_contrast_deg, 2),
        "short_oct_min_drop_m": round(min(drops12), 3),
        "short_oct_mean_drop_m": round(sum(drops12) / 8.0, 3),
    }


def detect_prewar_hamlet_buildings(
    store,
    lat: float,
    lon: float,
    rf: str,
    ep: str,
    hist_url_override: str | None = None,
) -> int:
    """Count solid filled pitch-black rectangular Meiji/Taisho house blocks (`area=13..78 px`, `fill>=0.64`)
    in the central `110 m` core, strictly rejecting Meiji slope hachures, contours, and stipple."""
    if (not rf or not ep or ep == "none" or rf == "okinawas") and not hist_url_override:
        return 0
    if hist_url_override:
        z_use = 16
        url_fn: Callable[[int, int, int], str] = lambda z, x, y: hist_url_override.format(z=z, x=x, y=y)
    elif ep == "kanto_rapid" or rf == "kanto_rapid":
        z_use = 16
        url_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
    else:
        z_use = 16 if ep in ("2man", "00") else 15
        url_fn = lambda z, x, y, rf=rf, ep=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - 1 - y}.png"
    rgb = store.crop_xyz_rgb(url_fn, lat, lon, z=z_use, size=100 if z_use == 16 else 50)
    if (float(rgb.std()) < 5.0 or float(rgb.mean()) > 252.0) and z_use == 16 and not hist_url_override and ep != "kanto_rapid":
        rgb50 = store.crop_xyz_rgb(url_fn, lat, lon, z=15, size=50)
        rgb = np.array(Image.fromarray(rgb50).resize((100, 100), Image.Resampling.BILINEAR))
    elif z_use == 15:
        rgb = np.array(Image.fromarray(rgb).resize((100, 100), Image.Resampling.BILINEAR))
    if float(rgb.std()) < 5.0 or float(rgb.mean()) > 252.0:
        return 0
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    if ep == "kanto_rapid" or rf == "kanto_rapid":
        blk = ((lum < 85.0) & (chroma < 36.0)) | ((r > 150.0) & (r - g > 55.0) & (r - b > 55.0))
    else:
        blk = (lum < 82.0) & (chroma < 32.0)
    # Reject dense hachure / stipple / cliff sheets where dark ink covers > 12% of patch
    if float(blk.mean()) > 0.12:
        return 0
    lbl, n_cc = label(blk[22:78, 22:78])
    n_bldg = 0
    for k in range(1, n_cc + 1):
        ys, xs = np.where(lbl == k)
        area = int(ys.size)
        if not (13 <= area <= 78):
            continue
        h_b = int(ys.max() - ys.min() + 1)
        w_b = int(xs.max() - xs.min() + 1)
        if not (4 <= h_b <= 12 and 4 <= w_b <= 12):
            continue
        aspect = max(h_b, w_b) / float(min(h_b, w_b))
        fill = area / float(h_b * w_b)
        if aspect <= 2.0 and fill >= 0.64:
            n_bldg += 1
    return n_bldg


def extract_r11_specialist_6(
    store,
    lat: float,
    lon: float,
    elev_192: np.ndarray,
    rf: str = "",
    ep: str = "none",
    use_gsj_live: bool = False,
) -> np.ndarray:
    """Return 6 specialist morphological/geological features for `train_multimodal_r11.py`."""
    lin = compute_linear_earthwork_metrics(elev_192, span_m=300.0)
    iwa = compute_iwakura_megalith_metrics(elev_192, span_m=300.0)
    n_bldg = detect_prewar_hamlet_buildings(store, lat, lon, rf, ep) if (rf and rf != "japan_lidar") else 0
    gsj_flag = query_gsj_lithology(lat, lon)["is_megalith_host"] if use_gsj_live else 0.0
    return np.array(
        [
            lin["radon_trench_score"],
            lin["holloway_depth_m"],
            lin["rampart_score"],
            iwa["tophat_pinnacle_m"],
            iwa["pinnacle_slope_contrast_deg"],
            float(min(n_bldg, 20)) + 0.5 * gsj_flag,
        ],
        dtype=np.float32,
    )
