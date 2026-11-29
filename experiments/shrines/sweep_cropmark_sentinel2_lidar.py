"""Track B: Upland Pasture & Dry-Field Sentinel-2 Drought Parch + 1 m LiDAR Discovery Sweep.

Implements within-parcel normalized Sentinel-2 L2A drought parch detection paired with strict
1 m `dem1a_png@z17` Bare-Earth LiDAR Local Relief (`±0.35 m`) and an explicit Anti-Palaeochannel
Geomorphological Veto across three unirrigated upland basins in Japan:
  1. `tokachi_obihiro` (Hokkaidō — Tokachi/Satsunai volcanic-ash river terraces)
  2. `iwate_takizawa`  (Iwate / Tōhoku — Iwate-san piedmont pasture & volcanic fan)
  3. `kumamoto_kikuchi` (Kumamoto / Kyūshū — Kikuchi–Kōshi diluvial upland dry-field tableland)

Anti-Palaeochannel & Infrastructure Vetoes:
  - Within-parcel normalization (`Z_parch` via parcel median & MAD, 10 m boundary erosion) so inter-field
    crop/harvest differences vanish.
  - GSI `swale@z16` (`明治期の低湿地`) palaeochannel/wetland veto + GSI `experimental_bvmap@z16` river,
    waterarea, building, railway, road, and mapped-site vetoes.
  - 1 m LiDAR (`dem1a_png@z17`) co-verification: requires >=95% 1 m coverage, gentle upland terrace slope
    (`<= 7.0°`), closed geometric planform (annular ring-ditch/mound or compact orthogonal enclosure
    rather than an open-ended valley meander), and spatial coupling between `|Z_parch|` and `1 m` LRM.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")

from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter, label, maximum_filter, sobel

from sweep_all_todo_tiers import COLAB_OUT, sanitize
from sweep_r6_multiregion import lonlat_to_tile, parse_mvt, tile_px_to_lonlat
from sweep_wave2_blind import WORK_DIR, load_exclusion_sets, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, reverse_geocode_nationwide
from sync_human_votes import haversine_m
from train_multimodal_r5 import TileStore

CROPMARK_CACHE = WORK_DIR / "cropmark_tile_cache"

BASIN_SPECS = [
    {
        "key": "tokachi_obihiro",
        "label": "Hokkaidō · Tokachi–Obihiro Upland Terrace",
        "bbox": (143.115, 42.91, 143.25, 42.975),  # (lon0, lat0, lon1, lat1)
        "green_id": "S2B_54TXN_20240612_0_L2A",
        "green_date": "12 Jun 2024",
        "drought_id": "S2A_54TXN_20240717_0_L2A",
        "drought_date": "17 Jul 2024",
    },
    {
        "key": "iwate_takizawa",
        "label": "Tōhoku · Iwate–Takizawa Piedmont Pasture",
        "bbox": (141.035, 39.73, 141.16, 39.805),
        "green_id": "S2A_54TVK_20250528_0_L2A",
        "green_date": "28 May 2025",
        "drought_id": "S2C_54TVK_20250725_0_L2A",
        "drought_date": "25 Jul 2025",
    },
    {
        "key": "kumamoto_kikuchi",
        "label": "Kyūshū · Kikuchi–Utena Diluvial Tableland",
        "bbox": (130.755, 32.89, 130.91, 32.985),
        "green_id": "S2C_52SFB_20250604_0_L2A",
        "green_date": "4 Jun 2025",
        "drought_id": "S2B_52SFB_20250729_0_L2A",
        "drought_date": "29 Jul 2025",
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def fetch_s2_scene_window(item_id: str, bbox_wgs84: tuple[float, float, float, float]) -> dict:
    s2_cache_dir = WORK_DIR / "s2_cog_cache"
    s2_cache_dir.mkdir(parents=True, exist_ok=True)
    btag = "_".join(f"{v:.3f}" for v in bbox_wgs84)
    cpath = s2_cache_dir / f"{item_id}_{btag}.npz"
    if cpath.exists():
        z = np.load(cpath)
        from affine import Affine

        t = Affine(*[float(x) for x in z["transform"]])
        return {
            "bands": {k: z[k] for k in ("blue", "green", "red", "nir")},
            "scl": z["scl"],
            "crs": str(z["crs"]),
            "transform": t,
            "height": int(z["scl"].shape[0]),
            "width": int(z["scl"].shape[1]),
        }

    url = f"https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/{item_id}"
    item = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
    boa_applied = bool(item["properties"].get("earthsearch:boa_offset_applied", False))
    from affine import Affine
    from rasterio.warp import reproject

    with rasterio.open(item["assets"]["red"]["href"]) as src_r:
        crs = src_r.crs
        xb0, yb0, xb1, yb1 = transform_bounds("EPSG:4326", crs, *bbox_wgs84)
        # Snap to exact 10 m UTM grid so any two dates over the same bbox share identical (height, width) & transform!
        x_min = math.floor(xb0 / 10.0) * 10.0
        y_max = math.ceil(yb1 / 10.0) * 10.0
        width = int(round((math.ceil(xb1 / 10.0) * 10.0 - x_min) / 10.0))
        height = int(round((y_max - math.floor(yb0 / 10.0) * 10.0) / 10.0))
        dst_transform = Affine(10.0, 0.0, x_min, 0.0, -10.0, y_max)

    bands: dict[str, np.ndarray] = {}
    for bname in ("blue", "green", "red", "nir"):
        bmeta = item["assets"][bname].get("raster:bands", [{}])[0]
        scale = float(bmeta.get("scale", 0.0001))
        offset = 0.0 if boa_applied else float(bmeta.get("offset", 0.0))
        with rasterio.open(item["assets"][bname]["href"]) as src:
            dst = np.zeros((height, width), dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=crs,
                resampling=Resampling.bilinear,
            )
            bands[bname] = np.clip(dst * scale + offset, 0.0001, 1.5)

    with rasterio.open(item["assets"]["scl"]["href"]) as src_scl:
        scl = np.zeros((height, width), dtype=np.uint8)
        reproject(
            source=rasterio.band(src_scl, 1),
            destination=scl,
            src_transform=src_scl.transform,
            src_crs=src_scl.crs,
            dst_transform=dst_transform,
            dst_crs=crs,
            resampling=Resampling.nearest,
        )

    np.savez_compressed(
        cpath,
        blue=bands["blue"],
        green=bands["green"],
        red=bands["red"],
        nir=bands["nir"],
        scl=scl,
        crs=str(crs),
        transform=np.array(list(dst_transform)[:6], dtype=np.float64),
    )
    return {"bands": bands, "scl": scl, "crs": str(crs), "transform": dst_transform, "height": height, "width": width}


def compute_within_parcel_parch(green_s2: dict, drought_s2: dict) -> dict:
    h = min(green_s2["height"], drought_s2["height"])
    w = min(green_s2["width"], drought_s2["width"])
    gb = {k: v[:h, :w] for k, v in green_s2["bands"].items()}
    db = {k: v[:h, :w] for k, v in drought_s2["bands"].items()}
    scl_g = green_s2["scl"][:h, :w]
    scl_d = drought_s2["scl"][:h, :w]

    ndvi_g = (gb["nir"] - gb["red"]) / (gb["nir"] + gb["red"] + 1e-5)
    ndvi_d = (db["nir"] - db["red"]) / (db["nir"] + db["red"] + 1e-5)
    ndwi_g = (gb["green"] - gb["nir"]) / (gb["green"] + gb["nir"] + 1e-5)

    vis_g = (gb["red"] + gb["green"] + gb["blue"]) / 3.0
    vis_d = (db["red"] + db["green"] + db["blue"]) / 3.0

    # Cloud/shadow/water/saturated exclusion on both dates (SCL 4=veg, 5=bare/dry crop)
    clean_atm = np.isin(scl_g, [4, 5]) & np.isin(scl_d, [4, 5]) & (vis_d < 0.24) & (vis_g < 0.22)
    # Vegetated grass / dryland crop in early summer, not dark evergreen timber, not flooded rice paddy, not bare harvested dirt
    not_forest = ~((ndvi_g > 0.855) & (vis_g < 0.038))
    not_paddy = ndwi_g < -0.22
    still_crop_cover = (ndvi_g >= 0.48) & (ndvi_d >= 0.24)
    field_mask = clean_atm & not_forest & not_paddy & still_crop_cover

    # Break parcels ONLY across green-baseline structural boundaries (roads, hedgerows, shelterbelts, crop borders)
    # Normalize 3x3 Sobel by 8.0 so thresholds are true per-10m-pixel reflectance/NDVI steps, never punching holes at interior drought cropmarks!
    grad_g = np.hypot(sobel(ndvi_g, axis=0), sobel(ndvi_g, axis=1)) / 8.0
    grad_vg = np.hypot(sobel(vis_g, axis=0), sobel(vis_g, axis=1)) / 8.0
    edge_wall = (grad_g > 0.075) | (grad_vg > 0.024)
    parcel_seed = field_mask & (~edge_wall)

    lbl, n_lbl = label(parcel_seed)
    # Parch index: loss of NDVI + yellowing shift (Red/Green ratio increase)
    rg_shift = (db["red"] / (db["green"] + 1e-4)) - (gb["red"] / (gb["green"] + 1e-4))
    raw_parch = (ndvi_g - ndvi_d) + 0.35 * rg_shift

    z_parch = np.full((h, w), np.nan, dtype=np.float32)
    valid_parcel = np.zeros((h, w), dtype=bool)

    if n_lbl > 0:
        counts = np.bincount(lbl.ravel())
        # Keep coherent agricultural parcels: >= 0.6 ha (60 px) to 50 ha (5000 px)
        good_ids = np.where((counts >= 60) & (counts <= 5000))[0]
        good_ids = good_ids[good_ids > 0]
        for pid in good_ids:
            pmask = binary_fill_holes(lbl == pid) & clean_atm & not_forest
            # Erode 3 pixels (30 m) inward from OUTER parcel perimeter to eliminate tractor headlands, ditches & hedge shadows
            inner = binary_erosion(pmask, iterations=3)
            if int(inner.sum()) < 25:
                continue
            vals = raw_parch[inner]
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            # Also reject whole-field harvest/ploughing jumps where intra-parcel variance is chaotic
            if mad > 0.14:
                continue
            denom = max(1.4826 * mad, 0.018)
            z_parch[inner] = np.clip((raw_parch[inner] - med) / denom, -4.5, 4.5)
            valid_parcel[inner] = True

    return {
        "gb": gb,
        "db": db,
        "ndvi_g": ndvi_g,
        "ndvi_d": ndvi_d,
        "z_parch": z_parch,
        "valid_parcel": valid_parcel,
        "parcel_labels": lbl,
        "crs": green_s2["crs"],
        "transform": green_s2["transform"],
        "height": h,
        "width": w,
    }


def _s2_rgb_u8(bands: dict[str, np.ndarray], y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    r = bands["red"][y0:y1, x0:x1]
    g = bands["green"][y0:y1, x0:x1]
    b = bands["blue"][y0:y1, x0:x1]
    rgb = np.stack([r, g, b], axis=-1)
    # Clean true-color stretch (0.012 -> 0.165 reflectance with gamma 0.85)
    norm = np.clip((rgb - 0.012) / 0.155, 0.0, 1.0) ** 0.82
    return (norm * 255.0).astype(np.uint8)


def _parch_rgb_u8(z_patch: np.ndarray, valid_patch: np.ndarray, lbl_patch: np.ndarray) -> np.ndarray:
    h, w = z_patch.shape
    # Masked non-target background in calm warm stone grey (#d6d4ce)
    out = np.full((h, w, 3), [214, 212, 206], dtype=np.uint8)
    # Subtle neutral field interior base (#eceae3)
    out[valid_patch] = [236, 234, 227]

    z = np.nan_to_num(z_patch, nan=0.0)
    t_pos = np.clip(z / 3.0, 0.0, 1.0)
    t_neg = np.clip(-z / 3.0, 0.0, 1.0)

    # Diverging physical palette: Blue (#2166ac, greener/moister) <-> Neutral (#f4f2ec) <-> Orange-Rust (#d95f0e, parched)
    base = np.array([244.0, 242.0, 236.0])
    pos_c = np.array([217.0, 88.0, 18.0])
    neg_c = np.array([33.0, 102.0, 172.0])

    col = np.where(
        (z >= 0.0)[..., None],
        base + t_pos[..., None] * (pos_c - base),
        base + t_neg[..., None] * (neg_c - base),
    )
    m = valid_patch & np.isfinite(z_patch)
    out[m] = np.clip(col[m], 0, 255).astype(np.uint8)

    # Subtle parcel boundary hairline
    bdy = (lbl_patch != np.roll(lbl_patch, 1, axis=0)) | (lbl_patch != np.roll(lbl_patch, 1, axis=1))
    out[bdy & (~valid_patch)] = [194, 191, 184]
    return out


def swale_wetland_fraction(store: TileStore, lat: float, lon: float, size_px: int = 48) -> float:
    """Check GSI `swale@z16` (`明治期の低湿地`) for former river channels / wetlands / floodplains."""
    tx, ty = lonlat_to_tile(lat, lon, 16)
    url = f"https://cyberjapandata.gsi.go.jp/xyz/swale/16/{tx}/{ty}.png"
    raw = store.fetch_bytes(url, timeout=4.5)
    if raw is None:
        return 0.0
    try:
        rgba = np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"))
        n = 2.0**16
        fx = (lon + 180.0) / 360.0 * n * 256.0 - tx * 256.0
        lr = math.radians(lat)
        fy = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n * 256.0 - ty * 256.0
        cx, cy = int(round(fx)), int(round(fy))
        r = size_px // 2
        patch = rgba[max(0, cy - r) : min(256, cy + r), max(0, cx - r) : min(256, cx + r)]
        if patch.size == 0:
            return 0.0
        p = patch.astype(np.int32)
        # Veto Meiji former river channels / wetlands / swamps (cyan/blue/green tint in GSI swale@z16)
        is_channel = (p[..., 3] > 90) & ((p[..., 2] > p[..., 0] - 25) | (p[..., 0] < 215))
        return float(is_channel.mean())
    except Exception:
        return 0.0


def evaluate_lidar_240m(store: TileStore, lat: float, lon: float) -> dict | None:
    """Extract 240 m x 240 m `dem1a_png@z17` (`1 m` bare-earth LiDAR) and test anti-palaeochannel geometry."""
    elev_raw = store.crop_dem_elev("dem1a_png", 17, lat, lon, 240.0)
    if elev_raw is None:
        return None
    cov1 = float(np.isfinite(elev_raw).mean())
    if cov1 < 0.95:
        return None

    # Standardize to 240 x 240 (1.0 m / px)
    pil_e = Image.fromarray(np.where(np.isfinite(elev_raw), elev_raw, float(np.nanmedian(elev_raw))).astype(np.float32))
    elev = np.asarray(pil_e.resize((240, 240), Image.Resampling.BILINEAR), dtype=np.float32)

    smooth_1m = gaussian_filter(elev, sigma=1.2)
    gy, gx = np.gradient(smooth_1m, 1.0)
    grad_m = np.hypot(gx, gy)
    slope_deg = np.degrees(np.arctan(grad_m))
    med_slope = float(np.median(slope_deg[70:170, 70:170]))
    p90_slope = float(np.percentile(slope_deg[70:170, 70:170], 90))
    # Strict flat upland pasture/crop slope (`<= 2.5°` median, `<= 5.5°` p90) — eliminates gullies, valley scarps & slope hollows
    if med_slope > 2.5 or p90_slope > 5.5:
        return None

    yy, xx = np.mgrid[:240, :240].astype(np.float32)
    # Fit 1st-order plane to outer parcel skirt (R = 34..52 m) so gentle pasture tilt is removed while step-terraces, ditches & palaeochannels are rejected!
    skirt0 = (np.hypot(yy - 120.0, xx - 120.0) >= 34.0) & (np.hypot(yy - 120.0, xx - 120.0) <= 52.0)
    A_mat = np.column_stack([xx[skirt0] - 120.0, yy[skirt0] - 120.0, np.ones(int(skirt0.sum()), dtype=np.float32)])
    coef, _, _, _ = np.linalg.lstsq(A_mat, smooth_1m[skirt0], rcond=None)
    if math.degrees(math.atan(math.hypot(float(coef[0]), float(coef[1])))) > 2.6:
        return None
    lrm = smooth_1m - (coef[0] * (xx - 120.0) + coef[1] * (yy - 120.0) + coef[2])
    grad_lrm = np.hypot(*np.gradient(lrm, 1.0))

    ang0 = (np.degrees(np.arctan2(yy - 120.0, xx - 120.0)) + 360.0) % 360.0
    skirt_octs = [float(np.median(lrm[skirt0 & (ang0 >= k * 45.0) & (ang0 < (k + 1) * 45.0)])) for k in range(8)]
    if (
        (max(skirt_octs) - min(skirt_octs)) > 0.24
        or float(np.percentile(np.abs(lrm[skirt0]), 90)) > 0.20
        or float(np.mean(grad_lrm[skirt0] > 0.045)) > 0.025
    ):
        return None

    # Search +-10 m sub-Sentinel-pixel offset for TRUE closed annular moat, circular mound, OR circular pit-dwelling enclosure
    best_ring = -1.0
    best_r = 20
    best_oct = 0
    best_dz_cm = 0.0
    for dy in (-10.0, 0.0, 10.0):
        for dx in (-10.0, 0.0, 10.0):
            cy, cx = 120.0 + dy, 120.0 + dx
            rr = np.hypot(yy - cy, xx - cx)
            ang = (np.degrees(np.arctan2(yy - cy, xx - cx)) + 360.0) % 360.0
            for rad in (12, 17, 23, 29):
                core_med = float(np.median(lrm[rr <= max(5.0, rad - 5.0)]))
                moat_msk = (rr >= rad - 3.5) & (rr <= rad + 4.5)
                outer_msk = (rr >= rad + 8.0) & (rr <= rad + 17.0)
                moat_octs = [float(np.median(lrm[moat_msk & (ang >= k * 45.0) & (ang < (k + 1) * 45.0)])) for k in range(8)]
                outer_octs = [float(np.median(lrm[outer_msk & (ang >= k * 45.0) & (ang < (k + 1) * 45.0)])) for k in range(8)]

                # 1) Closed annular trough (`core > moat` AND `outer > moat` in >=6/8 octants)
                trough_oct = sum(1 for k in range(8) if (core_med - moat_octs[k] >= 0.038) and (outer_octs[k] - moat_octs[k] >= 0.032))
                # 2) Subdued circular mound (`core > outer` in >=7/8 octants with round aspect)
                drops_all = [core_med - outer_octs[k] for k in range(8)]
                dome_oct = sum(1 for d in drops_all if d >= 0.065)
                dome_round = (dome_oct >= 7) and (sorted(drops_all)[1] / max(max(drops_all), 1e-4) >= 0.38)
                # 3) Sunken circular pit-dwelling / ring-enclosure hollow (`outer > core` in >=7/8 octants with round aspect)
                rises_all = [outer_octs[k] - core_med for k in range(8)]
                pit_oct = sum(1 for d in rises_all if d >= 0.065)
                pit_round = (pit_oct >= 7) and (sorted(rises_all)[1] / max(max(rises_all), 1e-4) >= 0.38)

                if trough_oct >= 6:
                    dz_cm = (0.55 * (core_med - float(np.median(moat_octs))) + 0.45 * (float(np.median(outer_octs)) - float(np.median(moat_octs)))) * 100.0
                    sc = dz_cm * (trough_oct / 8.0)
                    if sc > best_ring:
                        best_ring, best_r, best_oct, best_dz_cm = sc, rad, trough_oct, dz_cm
                elif dome_round:
                    dz_cm = float(np.median(drops_all)) * 100.0
                    sc = dz_cm * (dome_oct / 8.0)
                    if sc > best_ring:
                        best_ring, best_r, best_oct, best_dz_cm = sc, rad, dome_oct, dz_cm
                elif pit_round:
                    dz_cm = float(np.median(rises_all)) * 100.0
                    sc = dz_cm * (pit_oct / 8.0)
                    if sc > best_ring:
                        best_ring, best_r, best_oct, best_dz_cm = sc, rad, pit_oct, dz_cm

    # Ploughed earthwork band: 6.5 cm to 65 cm without scarp saturation
    if best_oct < 6 or best_dz_cm < 6.5 or best_dz_cm > 65.0:
        return None

    # Render clean greyscale LRM (`light is raised, dark is sunken`, clipped to +-0.35 m)
    lrm_u8 = np.clip((lrm / 0.35) * 0.5 + 0.5, 0.0, 1.0)
    lrm_rgb = np.repeat((lrm_u8 * 255.0).astype(np.uint8)[..., None], 3, axis=2)

    return {
        "cov1": round(cov1, 4),
        "elev_m": round(float(np.median(elev[108:132, 108:132])), 1),
        "med_slope_deg": round(med_slope, 2),
        "ring_radius_m": int(best_r),
        "octants_closed": int(best_oct),
        "moat_dz_cm": round(best_dz_cm, 1),
        "lrm_rgb": lrm_rgb,
    }


def vet_gsi_mvt_anti_fluvial_and_infra(cands: list[dict]) -> list[dict]:
    """Veto candidates near rivers, waterbodies, buildings, paved roads, railways, or mapped sites."""
    if not cands:
        return []
    z = 16
    tile_set: set[tuple[int, int]] = set()
    for c in cands:
        tx, ty = lonlat_to_tile(c["lat"], c["lon"], z)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                tile_set.add((tx + dx, ty + dy))

    rivers: list[tuple[float, float, float]] = []
    buildings: list[tuple[float, float]] = []
    roads: list[tuple[float, float, float]] = []
    mapped_sites: list[tuple[float, float]] = []

    def _fetch(xy: tuple[int, int]):
        tx, ty = xy
        url = f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/{z}/{tx}/{ty}.pbf"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestCropmark/1.0"})
            with urllib.request.urlopen(req, timeout=7) as r:
                if r.status == 200:
                    return tx, ty, parse_mvt(r.read(), {"river", "waterarea", "building", "road", "railway", "symbol", "label"})
        except Exception:
            pass
        return tx, ty, {}

    with ThreadPoolExecutor(max_workers=20) as ex:
        for tx, ty, lyrs in ex.map(_fetch, sorted(tile_set)):
            for f in lyrs.get("waterarea", []):
                for fx, fy in f.get("pts", [])[::2]:
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    rivers.append((lat, lon, 75.0))
            for f in lyrs.get("river", []):
                ft = f.get("props", {}).get("ftCode", 0)
                rad_r = 12.0 if ft == 5301 else 80.0
                for fx, fy in f.get("pts", [])[::2]:
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    rivers.append((lat, lon, rad_r))
            for f in lyrs.get("building", []):
                pts = f.get("pts", [])
                if pts:
                    fx = sum(p[0] for p in pts) / len(pts)
                    fy = sum(p[1] for p in pts) / len(pts)
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    buildings.append((lat, lon))
            for f in lyrs.get("railway", []):
                pts = f.get("pts", [])
                for fx, fy in pts[:: max(1, len(pts) // 8)]:
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    roads.append((lat, lon, 40.0))
            for f in lyrs.get("road", []):
                props = f.get("props", {})
                rd_ctg = props.get("rdCtg", 2)
                rnk_w = props.get("rnkWidth", 0)
                if rd_ctg in (0, 1) or rnk_w >= 2 or props.get("motorway") == 1:
                    thr_r = 34.0
                elif rnk_w == 1:
                    thr_r = 16.0
                else:
                    thr_r = 10.0
                pts = f.get("pts", [])
                for fx, fy in pts[:: max(1, len(pts) // 8)]:
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    roads.append((lat, lon, thr_r))
            for f in lyrs.get("symbol", []):
                ft = f.get("props", {}).get("ftCode", 0)
                if ft in (3231, 3232, 3241, 3242, 3243, 3244, 6331, 4103, 8103, 8105, 4201):
                    fx, fy = f["pts"][0]
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    mapped_sites.append((lat, lon))
            for f in lyrs.get("label", []):
                knj = str(f.get("props", {}).get("knj", ""))
                if any(w in knj for w in ("古墳", "遺跡", "城跡", "館跡", "神社", "寺", "チャシ", "ゴルフ", "採石", "工場", "変電")):
                    fx, fy = f["pts"][0]
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    mapped_sites.append((lat, lon))

    kept = []
    for c in cands:
        la, lo = c["lat"], c["lon"]
        if any(haversine_m(la, lo, rla, rlo) < rthr for rla, rlo, rthr in rivers):
            continue
        nat_riv = min((haversine_m(la, lo, rla, rlo) for rla, rlo, rthr in rivers if rthr >= 50.0), default=999.0)
        if any(haversine_m(la, lo, bla, blo) < 30.0 for bla, blo in buildings):
            continue
        if any(haversine_m(la, lo, rla, rlo) < thr for rla, rlo, thr in roads):
            continue
        if any(haversine_m(la, lo, mla, mlo) < 120.0 for mla, mlo in mapped_sites):
            continue
        c["river_dist_m"] = round(nat_riv, 1)
        kept.append(c)
    return kept


def _draw_open_reticle(im: Image.Image, box_half_px: int, color=(234, 179, 8)) -> Image.Image:
    out = im.copy()
    d = ImageDraw.Draw(out)
    cx, cy = out.width // 2, out.height // 2
    d.rectangle([cx - box_half_px, cy - box_half_px, cx + box_half_px, cy + box_half_px], outline=color, width=2)
    return out


def render_4panel_cropmark_sheet(cands: list[dict], out_path: Path) -> None:
    if not cands:
        return
    panel_px = 256
    gap = 16
    left_pad = 24
    row_h = panel_px + 86
    header_h = 56
    w_tot = left_pad * 2 + panel_px * 4 + gap * 3 + 36
    h_tot = header_h + row_h * len(cands) + 18

    canvas = Image.new("RGB", (w_tot, h_tot), (250, 249, 245))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(16, bold=True)
    f_title = _load_font(13, bold=True)
    f_sub = _load_font(10, bold=False)

    draw.text(
        (left_pad, 18),
        "Track B · Within-Parcel Sentinel-2 Drought Parch (640 m) + 1 m LiDAR (240 m) · Anti-Palaeochannel Vetted",
        fill=(28, 27, 24),
        font=f_hdr,
    )

    for idx, c in enumerate(cands):
        y_top = header_h + idx * row_h
        meta_line = (
            f"{c['code']} · {c['address']} ({c['lat']:.5f}, {c['lon']:.5f}) · "
            f"parch Z={c['peak_z_parch']:+.2f} · R={c['ring_radius_m']}m ({c['octants_closed']}/8 oct, Δz={c['moat_dz_cm']:.1f}cm) · "
            f"slope={c['med_slope_deg']:.1f}° · riv={c['river_dist_m']:.0f}m"
        )
        draw.text((left_pad, y_top), meta_line, fill=(35, 34, 30), font=f_title)

        panels = [
            (
                c["_im_green"],
                "Green",
                f"{c['green_date']} · 640 m across",
                14,
            ),
            (
                c["_im_drought"],
                "Drought",
                f"{c['drought_date']} · 640 m across",
                14,
            ),
            (
                c["_im_parch"],
                "Parch anomaly",
                "orange parched more, blue stayed greener",
                14,
            ),
            (
                c["_im_lidar"],
                "1 m LiDAR (±0.35 m)",
                "240 m · light raised, dark sunken",
                36,
            ),
        ]

        for j, (arr, p_title, p_sub, ret_r) in enumerate(panels):
            x0 = left_pad + j * (panel_px + gap)
            y_img = y_top + 24
            im = Image.fromarray(arr).resize((panel_px, panel_px), Image.Resampling.NEAREST if j < 3 else Image.Resampling.BILINEAR)
            im = _draw_open_reticle(im, ret_r)
            canvas.paste(im, (x0, y_img))
            draw.rectangle([x0, y_img, x0 + panel_px - 1, y_img + panel_px - 1], outline=(210, 208, 200), width=1)
            draw.text((x0, y_img + panel_px + 5), p_title, fill=(24, 24, 22), font=f_title)
            draw.text((x0, y_img + panel_px + 23), p_sub, fill=(108, 105, 98), font=f_sub)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    t0 = time.time()
    store = TileStore(CROPMARK_CACHE)
    known_pts, veto_pts = load_exclusion_sets()
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    all_survivors: list[dict] = []

    for spec in BASIN_SPECS:
        bkey = spec["key"]
        print(f"[Track-B S2+LiDAR] Fetching Sentinel-2 COGs for {bkey}...", flush=True)
        g_s2 = fetch_s2_scene_window(spec["green_id"], spec["bbox"])
        d_s2 = fetch_s2_scene_window(spec["drought_id"], spec["bbox"])
        parch_res = compute_within_parcel_parch(g_s2, d_s2)

        z_map = parch_res["z_parch"]
        v_map = parch_res["valid_parcel"]
        h, w = parch_res["height"], parch_res["width"]
        abs_z = np.where(v_map & np.isfinite(z_map), np.abs(z_map), 0.0)
        # Smooth slightly (sigma=0.8 px = 8 m) to favor multi-pixel ring/platform marks over single-pixel sensor noise
        abs_smooth = gaussian_filter(abs_z, sigma=0.8)
        local_max = (abs_smooth == maximum_filter(abs_smooth, size=7)) & (abs_smooth >= 1.65) & v_map

        ys, xs = np.where(local_max)
        # Keep 36 px (360 m) margin inside scene window so 640 m (64 px) context crop is full
        in_bounds = (ys >= 34) & (ys < h - 34) & (xs >= 34) & (xs < w - 34)
        ys, xs = ys[in_bounds], xs[in_bounds]
        order = np.argsort(-abs_smooth[ys, xs])[:180]
        ys, xs = ys[order], xs[order]

        # Convert pixel centers to WGS84
        tfm = parch_res["transform"]
        xs_utm = [tfm.c + (int(x) + 0.5) * tfm.a for x in xs]
        ys_utm = [tfm.f + (int(y) + 0.5) * tfm.e for y in ys]
        lons, lats = transform(parch_res["crs"], "EPSG:4326", xs_utm, ys_utm) if len(xs) else ([], [])

        basin_raw: list[dict] = []
        for idx_p, (py, px, lat, lon) in enumerate(zip(ys, xs, lats, lons)):
            lat, lon = float(lat), float(lon)
            if any(haversine_m(lat, lon, kla, klo) <= 110.0 for kla, klo in known_pts):
                continue
            if any(haversine_m(lat, lon, vla, vlo) <= 80.0 for vla, vlo in veto_pts):
                continue
            # Check modern orthophoto to exclude greenhouses / plastic mulch / solar arrays / roofs
            ort = store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
                lat,
                lon,
                z=17,
                size=96,
            )
            cbox = ort[28:68, 28:68].astype(np.float32)
            # Plastic mulch / greenhouse / roof glare & dark forest/pond canopy veto
            glare = float(np.mean((cbox[..., 0] > 190.0) & (cbox[..., 2] > 184.0) & ((cbox[..., 0] - cbox[..., 2]) < 18.0)))
            dark_canopy = float(np.mean(cbox.mean(axis=2) < 58.0))
            if glare > 0.02 or dark_canopy > 0.08:
                continue

            # GSI Meiji swale / floodplain veto
            if swale_wetland_fraction(store, lat, lon, size_px=44) > 0.02:
                continue

            lid = evaluate_lidar_240m(store, lat, lon)
            if lid is None:
                continue

            # Extract 64x64 (640 m across) Sentinel-2 crops
            y0, y1, x0, x1 = int(py) - 32, int(py) + 32, int(px) - 32, int(px) + 32
            im_g = _s2_rgb_u8(parch_res["gb"], y0, y1, x0, x1)
            im_d = _s2_rgb_u8(parch_res["db"], y0, y1, x0, x1)
            im_p = _parch_rgb_u8(
                parch_res["z_parch"][y0:y1, x0:x1],
                parch_res["valid_parcel"][y0:y1, x0:x1],
                parch_res["parcel_labels"][y0:y1, x0:x1],
            )
            z_val = float(z_map[int(py), int(px)])
            coupled_score = float(abs_smooth[int(py), int(px)]) * 0.45 + (lid["moat_dz_cm"] / 25.0) * 0.55

            basin_raw.append(
                {
                    "basin_key": bkey,
                    "basin_label": spec["label"],
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "green_date": spec["green_date"],
                    "drought_date": spec["drought_date"],
                    "peak_z_parch": round(z_val, 3),
                    "score": round(coupled_score, 4),
                    **{k: v for k, v in lid.items() if k != "lrm_rgb"},
                    "_im_green": im_g,
                    "_im_drought": im_d,
                    "_im_parch": im_p,
                    "_im_lidar": lid["lrm_rgb"],
                }
            )

        vetted = vet_gsi_mvt_anti_fluvial_and_infra(basin_raw)
        dedup = spatial_nms(vetted, 280.0)[:5]
        print(
            f"  [{bkey:18s}] S2 peaks={len(ys):3d} -> 1m-LiDAR+Swale={len(basin_raw):2d} -> Anti-Fluvial MVT={len(dedup):2d}",
            flush=True,
        )
        all_survivors.extend(dedup)

    all_survivors.sort(key=lambda d: float(d["score"]), reverse=True)
    for idx, c in enumerate(all_survivors, start=1):
        c["code"] = f"CM-B{idx:02d}"
        c["address"] = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)

    qa_png = COLAB_OUT / "cropmark_s2_lidar_qa.png"
    render_4panel_cropmark_sheet(all_survivors, qa_png)

    clean_json = [
        {k: v for k, v in c.items() if not k.startswith("_")}
        for c in all_survivors
    ]
    out_json = COLAB_OUT / "cropmark_s2_lidar_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "track": "Track_B_Sentinel2_WithinParcel_Parch_Plus_1m_LiDAR",
                    "elapsed_s": round(time.time() - t0, 1),
                    "count": len(clean_json),
                    "candidates": clean_json,
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    print(f"[Track-B Done] Saved {len(clean_json)} candidates -> {out_json} & {qa_png} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
