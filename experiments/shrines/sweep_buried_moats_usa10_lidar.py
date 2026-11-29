"""Track A: Ploughed-Out Lowland/Terrace Moats (`周濠`) & Buried Compounds via 1947 US Army Aerials + 1 m LiDAR.

Targets leveled Kofun ring-moats (`埋没古墳周濠`), square moated compounds (`方形周溝` / `館跡`), and ancient
terrace enclosures under open agricultural fields (`畑` / `水田` / turf) by fusing:
  1. High-resolution historical aerial photography (`ort_USA10@z16` 1945–50 US Army monochrome soil/cropmark
     aerials, falling back to `gazo1@z16` 1974–78 pre-suburbanization aerials where USA10 is absent)
  2. Parcel-detrended `1 m` `dem1a_png@z17` Bare-Earth LiDAR Micro-Relief (`±0.25 m` LRM)
  3. Explicit GSI `swale@z16` (`明治期の低湿地` palaeochannel/former-river) + GSI `experimental_bvmap@z16`
     active stream, building, road, and mapped-monument vetoes.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter, label, maximum_filter, uniform_filter

from sweep_all_todo_tiers import COLAB_OUT, sanitize
from sweep_cropmark_sentinel2_lidar import CROPMARK_CACHE, _draw_open_reticle, _load_font
from sweep_r6_multiregion import lonlat_to_tile, parse_mvt, tile_px_to_lonlat
from sweep_wave2_blind import load_exclusion_sets, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, reverse_geocode_nationwide
from sync_human_votes import haversine_m
from train_multimodal_r5 import TileStore

TERRACE_SPECS = [
    {
        "key": "okayama_kibi_soja",
        "label": "Ancient Kibi · Sōja & Bitchū-Kokubunji Plain",
        "bbox": (34.662, 34.69, 133.76, 133.816),  # (lat0, lat1, lon0, lon1)
        "has_usa10": True,
        "hist_label": "1947 US Army Aerial (ort_USA10)",
    },
    {
        "key": "nara_kawai_umami",
        "label": "Yamato Basin · Umami–Kōryō Kofun Terrace",
        "bbox": (34.544, 34.58, 135.72, 135.764),
        "has_usa10": True,
        "hist_label": "1948 US Army Aerial (ort_USA10)",
    },
    {
        "key": "kyoto_nagaokakyo_otokuni",
        "label": "Nagaokakyō · Otokuni Capital & Kofun Terrace",
        "bbox": (34.924, 34.95, 135.69, 135.720),
        "has_usa10": True,
        "hist_label": "1947 US Army Aerial (ort_USA10)",
    },
    {
        "key": "gunma_kamitsukeno_hodota",
        "label": "Kamitsukeno · Hodota–Sōja Kofun Tableland",
        "bbox": (36.368, 36.40, 138.96, 139.032),
        "has_usa10": False,
        "hist_label": "1975 National Aerial (gazo1)",
    },
    {
        "key": "kumamoto_kikuchi_utena",
        "label": "Higo · Kikuchi–Utena Dry-Crop Kofun Plateau",
        "bbox": (32.948, 32.98, 130.76, 130.822),
        "has_usa10": False,
        "hist_label": "1975 National Aerial (gazo1)",
    },
]


def swale_palaeochannel_frac(store: TileStore, lat: float, lon: float, size_px: int = 56) -> float:
    """Detect Meiji former river channels / wetlands (`旧河道・湿地` painted blue/cyan/green in `swale@z16`)."""
    tx, ty = lonlat_to_tile(lat, lon, 16)
    url = f"https://cyberjapandata.gsi.go.jp/xyz/swale/16/{tx}/{ty}.png"
    raw = store.fetch_bytes(url, timeout=4.5)
    if raw is None:
        return 0.0
    try:
        rgba = np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"), dtype=np.int32)
        n = 2.0**16
        fx = (lon + 180.0) / 360.0 * n * 256.0 - tx * 256.0
        lr = math.radians(lat)
        fy = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n * 256.0 - ty * 256.0
        cx, cy = int(round(fx)), int(round(fy))
        r = size_px // 2
        p = rgba[max(0, cy - r) : min(256, cy + r), max(0, cx - r) : min(256, cx + r)]
        if p.size == 0:
            return 0.0
        # Dry terrace is alpha==0; standard paddy plain is pale yellow [251,247,176];
        # Palaeochannels / Meiji rivers / swamps have cyan/blue/green tint (B > R - 25 or R < 215) with alpha > 90
        is_channel = (p[..., 3] > 90) & ((p[..., 2] > p[..., 0] - 25) | (p[..., 0] < 215))
        return float(is_channel.mean())
    except Exception:
        return 0.0


def build_annular_kernel(r_inner: float, r_moat: float, size: int = 81) -> np.ndarray:
    c = size // 2
    yy, xx = np.ogrid[:size, :size]
    rr = np.hypot(yy - c, xx - c)
    k = np.zeros((size, size), dtype=np.float32)
    k[rr <= r_inner] = 1.0
    k[(rr >= r_inner + 2.0) & (rr <= r_moat)] = -1.0
    k[(rr >= r_moat + 3.0) & (rr <= r_moat + 10.0)] = 0.45
    k -= k.mean()
    norm = float(np.linalg.norm(k))
    return k / (norm + 1e-6)


def scan_terrace_1m_moat_candidates(store: TileStore, spec: dict) -> list[dict]:
    """Mosaic `dem1a_png@z17` over the terrace/plain, detrend at parcel scale, and locate closed moated platforms."""
    la0, la1, lo0, lo1 = spec["bbox"]
    z = 17
    tx0, ty1 = lonlat_to_tile(la0, lo0, z)
    tx1, ty0 = lonlat_to_tile(la1, lo1, z)
    h_px = (ty1 - ty0 + 1) * 256
    w_px = (tx1 - tx0 + 1) * 256

    jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    mos = np.full((h_px, w_px), np.nan, dtype=np.float32)

    def _fetch_d(xy):
        tx, ty = xy
        return tx, ty, store.fetch_dem_tile("dem1a_png", z, tx, ty)

    with ThreadPoolExecutor(max_workers=20) as ex:
        for tx, ty, arr in ex.map(_fetch_d, jobs):
            if arr is not None:
                mos[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = arr

    valid = np.isfinite(mos)
    if float(valid.mean()) < 0.35:
        return []

    lr = math.radians(0.5 * (la0 + la1))
    mpp = 156543.03 * math.cos(lr) / (2.0**z)  # ~0.95–1.00 m/px at z=17

    fill_val = float(np.nanmedian(mos))
    dem_f = np.where(valid, mos, fill_val)
    smooth = gaussian_filter(dem_f, sigma=1.3)
    gy, gx = np.gradient(smooth, mpp)
    grad_m = np.hypot(gx, gy)
    slope_deg = np.degrees(np.arctan(grad_m))

    # Local Relief Model: subtract 22 m local terrace trend
    lrm = np.clip(smooth - gaussian_filter(smooth, sigma=22.0 / mpp), -1.2, 1.2)
    # Stride-2 ZNCC (zero-mean normalized cross-correlation) across classic Kofun/compound moat scales!
    # Dividing by 49x49 local L2 norm prevents 1m terrace steps from crowding out radially symmetric 8-60cm field moats.
    lrm_s2 = lrm[::2, ::2]
    from scipy.signal import fftconvolve

    loc_mean = uniform_filter(lrm_s2, size=49)
    loc_var = np.maximum(uniform_filter((lrm_s2 - loc_mean) ** 2, size=49), 1e-6)
    loc_std = np.sqrt(loc_var)
    loc_norm = loc_std * 49.0

    resp_max = np.zeros_like(lrm_s2, dtype=np.float32)
    for r_in, r_mo in ((7.0, 15.0), (11.0, 23.0), (15.0, 31.0)):
        kern = build_annular_kernel(r_in / (2.0 * mpp), r_mo / (2.0 * mpp), size=49)
        zncc = fftconvolve(lrm_s2, kern[::-1, ::-1], mode="same") / (loc_norm + 1e-4)
        resp_max = np.maximum(resp_max, zncc)

    fv_s2 = valid[::2, ::2] & (slope_deg[::2, ::2] <= 3.0) & (loc_std >= 0.025) & (loc_std <= 0.45)
    peaks = (resp_max == maximum_filter(resp_max, size=13)) & fv_s2 & (resp_max >= 0.30)
    ys2, xs2 = np.where(peaks)
    in_b = (ys2 >= 35) & (ys2 < lrm_s2.shape[0] - 35) & (xs2 >= 35) & (xs2 < lrm_s2.shape[1] - 35)
    ys2, xs2 = ys2[in_b], xs2[in_b]
    order = np.argsort(-resp_max[ys2, xs2])[:350]
    ys2, xs2 = ys2[order], xs2[order]

    yy, xx = np.mgrid[:240, :240].astype(np.float32)
    rr = np.hypot(yy - 120.0, xx - 120.0)
    ang = (np.degrees(np.arctan2(yy - 120.0, xx - 120.0)) + 360.0) % 360.0

    raw_cands: list[dict] = []
    for y2, x2 in zip(ys2, xs2):
        py, px = int(y2) * 2, int(x2) * 2
        tx = tx0 + px // 256
        ty = ty0 + py // 256
        lx, ly = px % 256, py % 256
        lon, lat = tile_px_to_lonlat(tx, ty, float(lx), float(ly), z)

        # Extract 240 m x 240 m raw smoothed DEM & slope window
        half = int(round(120.0 / mpp))
        if py - half < 0 or py + half > h_px or px - half < 0 or px + half > w_px:
            continue
        if float(valid[py - half : py + half, px - half : px + half].mean()) < 0.98:
            continue
        sl_win = slope_deg[py - half : py + half, px - half : px + half]
        if float(np.median(sl_win[half // 2 : half * 3 // 2, half // 2 : half * 3 // 2])) > 2.4 or float(np.percentile(sl_win[half // 2 : half * 3 // 2, half // 2 : half * 3 // 2], 90)) > 6.5:
            continue

        elev_win = np.asarray(
            Image.fromarray(smooth[py - half : py + half, px - half : px + half]).resize((240, 240), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

        # Fit a 1st-order plane to the outer parcel skirt (R = 32..48 m, inside a single 109 m Jori parcel) to reject `圃場整備` paddy step-terraces!
        skirt_ring = (rr >= 32.0) & (rr <= 48.0)
        A_mat = np.column_stack([xx[skirt_ring] - 120.0, yy[skirt_ring] - 120.0, np.ones(int(skirt_ring.sum()), dtype=np.float32)])
        coef, _, _, _ = np.linalg.lstsq(A_mat, elev_win[skirt_ring], rcond=None)
        if math.degrees(math.atan(math.hypot(float(coef[0]), float(coef[1])))) > 2.8:
            continue
        plane = coef[0] * (xx - 120.0) + coef[1] * (yy - 120.0) + coef[2]
        lrm_win = elev_win - plane
        grad_lrm = np.hypot(*np.gradient(lrm_win, 1.0))

        # Single-parcel flatness & ditch-free skirt test: reject any bund/road/terrace wall crossing R=32..48 m!
        skirt_octs = [float(np.median(lrm_win[skirt_ring & (ang >= k * 45.0) & (ang < (k + 1) * 45.0)])) for k in range(8)]
        if (
            (max(skirt_octs) - min(skirt_octs)) > 0.22
            or float(np.percentile(np.abs(lrm_win[skirt_ring]), 90)) > 0.20
            or float(np.mean(grad_lrm[skirt_ring] > 0.048)) > 0.025
        ):
            continue

        # Require TRUE closed sunken annular trough (`周濠`), rejecting whole-parcel raised pads (`島畑`)!
        best_dz = 0.0
        best_oct = 0
        best_rad = 18
        for rad in (11, 15, 20, 25):
            core_med = float(np.median(lrm_win[rr <= max(4.5, rad - 4.5)]))
            moat_msk = (rr >= rad - 3.0) & (rr <= rad + 4.0)
            outer_msk = (rr >= rad + 7.0) & (rr <= rad + 15.0)
            moat_octs = [float(np.median(lrm_win[moat_msk & (ang >= k * 45.0) & (ang < (k + 1) * 45.0)])) for k in range(8)]
            outer_octs = [float(np.median(lrm_win[outer_msk & (ang >= k * 45.0) & (ang < (k + 1) * 45.0)])) for k in range(8)]

            trough_oct = sum(1 for k in range(8) if (core_med - moat_octs[k] >= 0.038) and (outer_octs[k] - moat_octs[k] >= 0.032))
            moat_med = float(np.median(moat_octs))
            outer_med = float(np.median(outer_octs))
            if trough_oct >= 6 and core_med >= -0.04:
                dz_cm = (0.55 * (core_med - moat_med) + 0.45 * (outer_med - moat_med)) * 100.0
                if dz_cm > best_dz:
                    best_dz, best_oct, best_rad = dz_cm, trough_oct, rad

        if best_oct < 6 or best_dz < 7.5 or best_dz > 85.0:
            continue

        # Anti-palaeochannel check on GSI `swale@z16`
        if swale_palaeochannel_frac(store, lat, lon, size_px=52) > 0.01:
            continue

        # Check modern orthophoto: open cultivated field (reject neutral-white greenhouse/roof glare, dark forest canopy, or ponds)
        ort = store.crop_xyz_rgb(
            lambda zz, xx_t, yy_t: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{zz}/{xx_t}/{yy_t}.jpg",
            lat,
            lon,
            z=17,
            size=200,
        )
        cbox = ort[68:132, 68:132].astype(np.float32)
        glare = float(np.mean((cbox[..., 0] > 192.0) & (cbox[..., 2] > 186.0) & ((cbox[..., 0] - cbox[..., 2]) < 18.0)))
        dark_tree_or_pond = float(np.mean(cbox.mean(axis=2) < 56.0))
        if glare > 0.02 or dark_tree_or_pond > 0.12:
            continue

        # Fetch historical 1947 US Army aerial (`ort_USA10@z16`) or 1975 aerial (`gazo1@z16`)
        if spec["has_usa10"]:
            hist = store.crop_xyz_rgb(
                lambda zz, xx_t, yy_t: f"https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{zz}/{xx_t}/{yy_t}.png",
                lat,
                lon,
                z=16,
                size=112,
            )
            # Fallback to gazo1 if edge tile missing
            if float((hist == 242).all(axis=2).mean()) > 0.25:
                hist = store.crop_xyz_rgb(
                    lambda zz, xx_t, yy_t: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{zz}/{xx_t}/{yy_t}.jpg",
                    lat,
                    lon,
                    z=16,
                    size=112,
                )
        else:
            hist = store.crop_xyz_rgb(
                lambda zz, xx_t, yy_t: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{zz}/{xx_t}/{yy_t}.jpg",
                lat,
                lon,
                z=16,
                size=112,
            )

        # Compute within-field historical soil/crop moisture anomaly on the 240 m window (resized to 240x240)
        hist_240 = np.asarray(Image.fromarray(hist).resize((240, 240), Image.Resampling.BILINEAR), dtype=np.float32)
        ort_240 = np.asarray(Image.fromarray(ort).resize((240, 240), Image.Resampling.BILINEAR), dtype=np.float32)
        lum_h = 0.299 * hist_240[..., 0] + 0.587 * hist_240[..., 1] + 0.114 * hist_240[..., 2]
        # High-pass within-parcel soil-mark residual (subtract 26m field background)
        soil_res = lum_h - gaussian_filter(lum_h, sigma=26.0)
        mad_s = max(float(np.median(np.abs(soil_res[60:180, 60:180]))), 3.5)
        soil_z = np.clip(soil_res / (1.4826 * mad_s), -3.2, 3.2)

        # Measure annular soil-mark contrast between inner platform and moat ring on historical aerial!
        moat_ring = (rr >= best_rad - 3.5) & (rr <= best_rad + 5.5)
        core_disk = rr <= max(6.0, best_rad - 5.5)
        hist_ring_z = float(np.median(soil_z[core_disk]) - np.median(soil_z[moat_ring]))
        if abs(hist_ring_z) < 0.14:
            continue

        # Render diverging soil/moisture anomaly panel (orange = drier/lighter inner soil, blue = moister/darker moat infill)
        anom_rgb = np.full((240, 240, 3), [244, 242, 236], dtype=np.uint8)
        tp = np.clip(soil_z / 2.6, 0.0, 1.0)[..., None]
        tn = np.clip(-soil_z / 2.6, 0.0, 1.0)[..., None]
        base = np.array([244.0, 242.0, 236.0])
        pos_c = np.array([217.0, 88.0, 18.0])
        neg_c = np.array([33.0, 102.0, 172.0])
        col = np.where((soil_z >= 0.0)[..., None], base + tp * (pos_c - base), base + tn * (neg_c - base))
        anom_rgb = np.clip(col, 0, 255).astype(np.uint8)

        lrm_u8 = np.clip((lrm_win / 0.25) * 0.5 + 0.5, 0.0, 1.0)
        lrm_rgb = np.repeat((lrm_u8 * 255.0).astype(np.uint8)[..., None], 3, axis=2)

        score = (best_dz / 20.0) * (best_oct / 8.0) + 0.65 * abs(hist_ring_z)
        raw_cands.append(
            {
                "terrace_key": spec["key"],
                "terrace_label": spec["label"],
                "hist_label": spec["hist_label"],
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "elev_m": round(float(mos[py, px]), 1),
                "med_slope_deg": round(float(np.median(sl_win)), 2),
                "ring_radius_m": int(best_rad),
                "octants_closed": int(best_oct),
                "moat_dz_cm": round(best_dz, 1),
                "hist_ring_z": round(hist_ring_z, 3),
                "score": round(score, 4),
                "_im_hist": hist_240.astype(np.uint8),
                "_im_ort": ort_240.astype(np.uint8),
                "_im_anom": anom_rgb,
                "_im_lidar": lrm_rgb,
            }
        )

    return raw_cands


def split_blind_vs_mapped_mvt(cands: list[dict], known_pts: list, veto_pts: list) -> tuple[list[dict], list[dict]]:
    """Reject modern buildings/roads/rivers; separate genuine unmapped blind moats from known Kofun benchmarks."""
    if not cands:
        return [], []
    z = 16
    tile_set: set[tuple[int, int]] = set()
    for c in cands:
        tx, ty = lonlat_to_tile(c["lat"], c["lon"], z)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                tile_set.add((tx + dx, ty + dy))

    rivers: list[tuple[float, float]] = []
    buildings: list[tuple[float, float]] = []
    roads: list[tuple[float, float, float]] = []
    mapped_monuments: list[tuple[float, float, str]] = []

    def _fetch(xy):
        tx, ty = xy
        url = f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/{z}/{tx}/{ty}.pbf"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestMoat/1.0"})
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
                    rivers.append((lat, lon, 60.0))
            for f in lyrs.get("river", []):
                ft = f.get("props", {}).get("ftCode", 0)
                # 5301 = 1m agricultural irrigation ditch along Jori parcel border; others = natural stream centerline
                rad_r = 11.0 if ft == 5301 else 65.0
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
                    roads.append((lat, lon, 38.0))
            for f in lyrs.get("road", []):
                props = f.get("props", {})
                rd_ctg = props.get("rdCtg", 2)
                rnk_w = props.get("rnkWidth", 0)
                if rd_ctg in (0, 1) or rnk_w >= 2 or props.get("motorway") == 1:
                    thr_r = 32.0
                elif rnk_w == 1:
                    thr_r = 15.0
                else:
                    thr_r = 9.0
                pts = f.get("pts", [])
                for fx, fy in pts[:: max(1, len(pts) // 8)]:
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    roads.append((lat, lon, thr_r))
            for f in lyrs.get("symbol", []):
                ft = f.get("props", {}).get("ftCode", 0)
                if ft in (3231, 3232, 3241, 3242, 3243, 3244, 8103):
                    fx, fy = f["pts"][0]
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    mapped_monuments.append((lat, lon, f"symbol:{ft}"))
                elif ft in (6331, 4103, 8105, 4201):
                    fx, fy = f["pts"][0]
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    buildings.append((lat, lon))
            for f in lyrs.get("label", []):
                knj = str(f.get("props", {}).get("knj", ""))
                if any(w in knj for w in ("古墳", "遺跡", "城跡", "館跡", "神社", "八幡", "天満", "稲荷", "寺", "国分", "国府", "陵", "塚")):
                    fx, fy = f["pts"][0]
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    mapped_monuments.append((lat, lon, knj))
                elif any(w in knj for w in ("ゴルフ", "採石", "工場", "変電", "浄水", "学校", "病院")):
                    fx, fy = f["pts"][0]
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    buildings.append((lat, lon))

    blind: list[dict] = []
    bench: list[dict] = []
    for c in cands:
        la, lo = c["lat"], c["lon"]
        if any(haversine_m(la, lo, vla, vlo) <= 75.0 for vla, vlo in veto_pts):
            continue
        if any(haversine_m(la, lo, rla, rlo) < rthr for rla, rlo, rthr in rivers):
            continue
        nat_riv = min((haversine_m(la, lo, rla, rlo) for rla, rlo, rthr in rivers if rthr >= 50.0), default=999.0)
        if any(haversine_m(la, lo, bla, blo) < 26.0 for bla, blo in buildings):
            continue
        if any(haversine_m(la, lo, rla, rlo) < thr for rla, rlo, thr in roads):
            continue
        c["river_dist_m"] = round(nat_riv, 1)

        near_mon = [nm for mla, mlo, nm in mapped_monuments if haversine_m(la, lo, mla, mlo) <= 120.0]
        in_known = any(haversine_m(la, lo, kla, klo) <= 110.0 for kla, klo in known_pts)
        if near_mon or in_known:
            c["known_label"] = near_mon[0] if near_mon else "catalog_site"
            bench.append(c)
        else:
            blind.append(c)
    return blind, bench


def render_4panel_moat_sheet(cands: list[dict], out_path: Path) -> None:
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
        "Track A · Lowland/Terrace Buried Moats (周濠) · 1947/1975 Aerial + Soil Anomaly + 1 m LiDAR (±0.25 m)",
        fill=(28, 27, 24),
        font=f_hdr,
    )

    for idx, c in enumerate(cands):
        y_top = header_h + idx * row_h
        tag = f"[BENCH: {c['known_label']}] " if c.get("known_label") else "[BLIND] "
        meta_line = (
            f"{c['code']} {tag}· {c['address']} ({c['lat']:.5f}, {c['lon']:.5f}) · "
            f"R={c['ring_radius_m']}m ({c['octants_closed']}/8 oct, Δz={c['moat_dz_cm']:.1f}cm) · "
            f"soil ΔZ={c['hist_ring_z']:+.2f} · riv={c['river_dist_m']:.0f}m"
        )
        draw.text((left_pad, y_top), meta_line, fill=(35, 34, 30), font=f_title)

        ret_px = max(24, int(round((c["ring_radius_m"] + 10) * (256.0 / 240.0))))
        panels = [
            (c["_im_hist"], "Historical Aerial", f"{c['hist_label']} · 240 m", ret_px),
            (c["_im_ort"], "Modern Field", "GSI seamlessphoto · 240 m", ret_px),
            (c["_im_anom"], "Soil / Crop Mark", "orange drier core, blue moister moat", ret_px),
            (c["_im_lidar"], "1 m LiDAR (±0.25 m)", "240 m · light raised, dark sunken", ret_px),
        ]

        for j, (arr, p_title, p_sub, r_box) in enumerate(panels):
            x0 = left_pad + j * (panel_px + gap)
            y_img = y_top + 24
            im = Image.fromarray(arr).resize((panel_px, panel_px), Image.Resampling.BILINEAR)
            im = _draw_open_reticle(im, r_box)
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

    all_blind: list[dict] = []
    all_bench: list[dict] = []

    for spec in TERRACE_SPECS:
        tkey = spec["key"]
        raw = scan_terrace_1m_moat_candidates(store, spec)
        blind, bench = split_blind_vs_mapped_mvt(raw, known_pts, veto_pts)
        blind_nms = spatial_nms(blind, 200.0)[:4]
        bench_nms = spatial_nms(bench, 200.0)[:2]
        print(
            f"  [{tkey:26s}] raw_1m_rings={len(raw):3d} -> blind={len(blind_nms):2d} | known_kofun_bench={len(bench_nms):2d}",
            flush=True,
        )
        all_blind.extend(blind_nms)
        all_bench.extend(bench_nms)

    all_blind.sort(key=lambda d: float(d["score"]), reverse=True)
    all_bench.sort(key=lambda d: float(d["score"]), reverse=True)

    for idx, c in enumerate(all_blind, start=1):
        c["code"] = f"CM-A{idx:02d}"
        c["address"] = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
    for idx, c in enumerate(all_bench[:3], start=1):
        c["code"] = f"BENCH-{idx:02d}"
        c["address"] = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)

    sheet_rows = all_blind[:12] + all_bench[:2]
    qa_png = COLAB_OUT / "buried_moats_usa10_qa.png"
    render_4panel_moat_sheet(sheet_rows, qa_png)

    out_json = COLAB_OUT / "buried_moats_usa10_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "track": "Track_A_USA10_Historical_Aerial_Plus_1m_LiDAR_Buried_Moats",
                    "elapsed_s": round(time.time() - t0, 1),
                    "blind_count": len(all_blind),
                    "benchmark_count": len(all_bench),
                    "candidates": [{k: v for k, v in c.items() if not k.startswith("_")} for c in all_blind],
                    "benchmark_known_hits": [{k: v for k, v in c.items() if not k.startswith("_")} for c in all_bench[:5]],
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    print(
        f"[Track-A Done] Saved {len(all_blind)} blind + {len(all_bench)} benchmark -> {out_json} & {qa_png} ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
