"""Multi-Region Wide-Area R6 Discovery Sweep (`sweep_r6_multiregion.py`).

Executes the Round-6 Hardened 6-Class Dual-Branch Multimodal Detector across two high-value
archaeological & industrial corridors (~408 km² combined):
  1. `hamamatsu_north` (~200 km², WGS84 `[34.8190, 34.8920, 137.6550, 137.9250]`):
     North Totomi Sengoku `山城` borderlands (Iinoya / Kiga / Inasa / Futamata / Tenryu / Mori-Inui),
     covering `2man` (1889 Meiji), `00` (1916 Taisho), `01` (1938 Early Showa) `kjmapw@z16` +
     strict `1 m` `dem1a_png@z17` Bare-Earth Airborne LiDAR.
  2. `fukuoka_chikuho` (~208 km², WGS84 `[33.7560, 33.8780, 130.6300, 130.7950]`):
     Chikuho–Onga Pre-War Coal Basin (Koyanose / Nakama / Katsuki / Orio / Yahata-West),
     covering `00` (1925 Taisho) & `01` (1937 Early Showa) `kjmapw@z16` + strict `1 m` `dem1a_png@z17`
     Bare-Earth LiDAR where vanished `⚒` collieries, colliery `⛩` shrines & `文` schools, Onga-basin
     `∴` Kofun tumuli, and `⛫` Sengoku mountain castles (`花尾城`/`猫城`/`茶臼山` ridges) cluster.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import pickle
import struct
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.signal import fftconvolve
import torch

from train_multimodal_r5 import (
    CLASSES,
    CLASS_ICONS,
    CLASS_TO_IDX,
    SYNTH_TMPLS,
    TileStore,
    compute_black_ink_patch,
    compute_stamp_bank_features,
    extract_base_map_features,
    extract_lidar_morphology_features,
    haversine_m,
    render_rrim_and_dem_grid,
    sanitize_json,
)
from train_multimodal_r6 import (
    BASE_MAP_DIM_R6,
    CONCENTRIC_VIS_DIM,
    LIDAR_MORPH_DIM_R6,
    DualBranchR6Net,
    R6Dataset,
    extract_concentric_resnet18_features,
    extract_r6_extra_lidar_features,
    extract_r6_extra_map_features,
    select_accel_device,
)

CORRIDORS = [
    {
        "id": "hamamatsu_north",
        "title": "North Totomi Sengoku Yamajiro & Tenryu Corridor (Inasa-Futamata-Mori)",
        "region_folder": "hamamatsu",
        "epochs": ["2man", "00", "01"],
        "bounds_wgs84": [34.8190, 34.8920, 137.6550, 137.9250],  # [lat_min, lat_max, lon_min, lon_max]
    },
    {
        "id": "fukuoka_chikuho",
        "title": "Fukuoka Chikuho-Onga Pre-War Coalfield & Kofun/Yamajiro Corridor",
        "region_folder": "fukuoka",
        "epochs": ["00", "01"],
        "bounds_wgs84": [33.7560, 33.8780, 130.6300, 130.7950],
    },
]

# Extant monumental complexes, modern concrete tenshu platforms, and cable-car summit parks to exclude
KNOWN_EXTANT_COMPLEXES = [
    (34.8602, 137.8135, 220.0),  # 二俣城 (modern concrete tenshu platform park)
    (34.8552, 137.8152, 200.0),  # 鳥羽山公園 (modern park / observation plaza)
    (34.8300, 137.6695, 260.0),  # 龍潭寺 / 井伊谷宮 extant monumental precinct
    (34.8505, 137.9165, 280.0),  # 小國神社 extant monumental precinct
    (34.8415, 137.8785, 220.0),  # 大洞院 (Mori extant temple complex)
    (33.8965, 130.8050, 260.0),  # 高塔山公園 (modern park / concrete佛舎利塔)
    (33.8465, 130.7965, 280.0),  # 皿倉山山頂 (cable-car station & radio towers)
]


def lonlat_to_tile(lat: float, lon: float, z: int) -> tuple[int, int]:
    n = 1 << z
    tx = int((lon + 180.0) / 360.0 * n)
    lr = math.radians(lat)
    ty = int((1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n)
    return tx, ty


def tile_px_to_lonlat(tx: int, ty: int, px: float, py: float, z: int) -> tuple[float, float]:
    n = float(1 << z)
    lon = (tx + px / 256.0) / n * 360.0 - 180.0
    lat_r = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + py / 256.0) / n)))
    return lon, math.degrees(lat_r)


def fast_zncc_20(ink: np.ndarray, tmpl20: np.ndarray) -> np.ndarray:
    t = tmpl20.astype(np.float32)
    t = t - float(t.mean())
    t = t / (math.sqrt(float(np.sum(t * t))) + 1e-6)
    num = fftconvolve(ink, t[::-1, ::-1], mode="same")
    mean_i = uniform_filter(ink, size=20, mode="nearest")
    mean_i2 = uniform_filter(ink * ink, size=20, mode="nearest")
    var_i = np.maximum(mean_i2 - mean_i * mean_i, 0.0)
    denom = np.sqrt(var_i * 400.0) + 0.35
    return (num / denom).astype(np.float32)


# ---------------------------------------------------------------------------
# Lightweight Pure-Python GSI `experimental_bvmap` MVT Harvester (Zero-Deps)
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _iter_fields(buf: bytes):
    pos, end = 0, len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn, wire = tag >> 3, tag & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
        elif wire == 1:
            val = buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            val = buf[pos : pos + ln]
            pos += ln
        elif wire == 5:
            val = buf[pos : pos + 4]
            pos += 4
        else:
            break
        yield fn, wire, val


def _parse_val(buf: bytes):
    for fn, _, v in _iter_fields(buf):
        if fn == 1:
            return v.decode("utf-8", "replace")
        if fn == 2:
            return struct.unpack("<f", v)[0]
        if fn == 3:
            return struct.unpack("<d", v)[0]
        if fn in (4, 5):
            return v
        if fn == 6:
            return (v >> 1) ^ -(v & 1)
        if fn == 7:
            return bool(v)
    return None


def parse_mvt(data: bytes, keep_layers: set[str]) -> dict[str, list[dict]]:
    layers: dict[str, list[dict]] = {}
    for fn, _, lbuf in _iter_fields(data):
        if fn != 3:
            continue
        name, extent, keys, vals, raw_feats = "", 4096, [], [], []
        for lfn, _, lv in _iter_fields(lbuf):
            if lfn == 1:
                name = lv.decode("utf-8", "replace")
            elif lfn == 2:
                raw_feats.append(lv)
            elif lfn == 3:
                keys.append(lv.decode("utf-8", "replace"))
            elif lfn == 4:
                vals.append(_parse_val(lv))
            elif lfn == 5:
                extent = lv
        if name not in keep_layers:
            continue
        feats = []
        for fbuf in raw_feats:
            tags, geom = [], []
            for ffn, _, fv in _iter_fields(fbuf):
                if ffn == 2:
                    p = 0
                    while p < len(fv):
                        tv, p = _read_varint(fv, p)
                        tags.append(tv)
                elif ffn == 4:
                    p = 0
                    while p < len(fv):
                        gv, p = _read_varint(fv, p)
                        geom.append(gv)
            props = {keys[tags[i]]: vals[tags[i + 1]] for i in range(0, len(tags) - 1, 2) if tags[i] < len(keys) and tags[i + 1] < len(vals)}
            pts = []
            p, cx, cy = 0, 0, 0
            while p < len(geom):
                cmd_len = geom[p]
                p += 1
                cmd, cnt = cmd_len & 7, cmd_len >> 3
                if cmd in (1, 2):
                    for _ in range(cnt):
                        if p + 1 >= len(geom):
                            break
                        dx = (geom[p] >> 1) ^ -(geom[p] & 1)
                        dy = (geom[p + 1] >> 1) ^ -(geom[p + 1] & 1)
                        p += 2
                        cx += dx
                        cy += dy
                        pts.append((cx / extent, cy / extent))
            if pts:
                feats.append({"props": props, "pts": pts})
        layers[name] = feats
    return layers


def harvest_corridor_modern_gsi(bounds_wgs84: list[float], cache_dir: Path) -> dict[str, list[tuple[float, float]]]:
    """Harvest extant modern GSI shrines, temples, schools, towers, tea/orchards, golf & quarries (+1.5 km buffer)."""
    la0, la1, lo0, lo1 = bounds_wgs84
    buf_deg = 0.016
    z = 16
    tx0, ty1 = lonlat_to_tile(la0 - buf_deg, lo0 - buf_deg, z)
    tx1, ty0 = lonlat_to_tile(la1 + buf_deg, lo1 + buf_deg, z)
    pbf_dir = cache_dir / "bvmap_pbf"
    pbf_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    out: dict[str, list[tuple[float, float]]] = {
        "shrine_torii": [],
        "temple_manji": [],
        "school_bun": [],
        "towers": [],
        "tea_orchard": [],
        "golf_quarry": [],
    }

    def _fetch_pbf(xy):
        tx, ty = xy
        url = f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/{z}/{tx}/{ty}.pbf"
        h = hashlib.sha1(url.encode("utf-8")).hexdigest()
        fp = pbf_dir / f"{h}.pbf"
        miss = pbf_dir / f"{h}.404"
        raw = None
        if fp.exists():
            raw = fp.read_bytes()
        elif not miss.exists():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestR6/1.0"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    if r.status == 200:
                        raw = r.read()
                        fp.write_bytes(raw)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    miss.write_bytes(b"")
            except Exception:
                pass
        if not raw:
            return tx, ty, {}
        try:
            return tx, ty, parse_mvt(raw, {"symbol", "label", "structurel"})
        except Exception:
            return tx, ty, {}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=28) as ex:
        for tx, ty, layers in ex.map(_fetch_pbf, jobs):
            for f in layers.get("symbol", []):
                fx, fy = f["pts"][0]
                if not (-0.02 <= fx <= 1.02 and -0.02 <= fy <= 1.02):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ft = f["props"].get("ftCode")
                if ft == 3231:
                    out["shrine_torii"].append((lat, lon))
                elif ft == 3232:
                    out["temple_manji"].append((lat, lon))
                elif ft in (3241, 3242, 3243, 3244):
                    out["school_bun"].append((lat, lon))
                elif ft in (8105, 4201):
                    out["towers"].append((lat, lon))
                elif ft in (6313, 6314):
                    out["tea_orchard"].append((lat, lon))
                elif ft in (6331, 4103):
                    out["golf_quarry"].append((lat, lon))

            for f in layers.get("label", []):
                fx, fy = f["pts"][0]
                if not (-0.05 <= fx <= 1.05 and -0.05 <= fy <= 1.05):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ctg = f["props"].get("annoCtg")
                knj = str(f["props"].get("knj", ""))
                if ctg == 661 or any(w in knj for w in ("神社", "神宮", "八幡宮", "天満宮", "稲荷")):
                    out["shrine_torii"].append((lat, lon))
                elif ctg == 662 or any(w in knj for w in ("寺", "観音", "薬師", "不動", "大師")):
                    out["temple_manji"].append((lat, lon))
                elif ctg == 885 or any(w in knj for w in ("小学校", "中学校", "高校", "高等学校", "大学", "学園")):
                    out["school_bun"].append((lat, lon))
                if any(w in knj for w in ("ゴルフ", "カントリー", "採石", "鉱山", "変電所", "浄水場")):
                    out["golf_quarry"].append((lat, lon))

            for f in layers.get("structurel", []):
                if f["props"].get("ftCode") == 4201:
                    fx = sum(p[0] for p in f["pts"]) / len(f["pts"])
                    fy = sum(p[1] for p in f["pts"]) / len(f["pts"])
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    out["towers"].append((lat, lon))

    print(
        f"  [GSI MVT] Harvested {len(jobs)} z=16 vector tiles in {time.time() - t0:.1f}s -> "
        f"shrines={len(out['shrine_torii'])}, temples={len(out['temple_manji'])}, schools={len(out['school_bun'])}, "
        f"tea/orchard={len(out['tea_orchard'])}, towers={len(out['towers'])}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage-1 Historical Copperplate Map Scanner + Strict 1m LiDAR Scanner
# ---------------------------------------------------------------------------
def scan_corridor_historical_maps(
    corridor: dict,
    store: TileStore,
    model_bundle: dict,
) -> list[dict]:
    rf = corridor["region_folder"]
    la0, la1, lo0, lo1 = corridor["bounds_wgs84"]
    z = 16
    tx0, ty1 = lonlat_to_tile(la0, lo0, z)
    tx1, ty0 = lonlat_to_tile(la1, lo1, z)
    h_px = (ty1 - ty0 + 1) * 256
    w_px = (tx1 - tx0 + 1) * 256

    scan_banks: dict[str, list[np.ndarray]] = {
        "shrine_torii": list(SYNTH_TMPLS["torii"]),
        "temple_manji": list(SYNTH_TMPLS["manji"]) + list(SYNTH_TMPLS["manji_mirror"]),
        "school_bun": list(SYNTH_TMPLS["bun"]),
        "mine_quarry": list(SYNTH_TMPLS["mine"]),
    }
    med0 = model_bundle["folds"][0].get("medoids", {})
    for cls_k, arr in med0.items():
        if cls_k in scan_banks:
            for j in range(len(arr)):
                scan_banks[cls_k].append(arr[j])

    raw_peaks = []
    for ep in corridor["epochs"]:
        t0 = time.time()
        mos = np.full((h_px, w_px, 3), 242, dtype=np.uint8)
        valid_tile_mask = np.zeros((h_px, w_px), dtype=bool)
        jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

        def _fetch_t(xy):
            tx, ty = xy
            url = f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{tx}/{(1 << z) - ty - 1}.png"
            arr, ok = store.fetch_rgb_tile(url)
            return tx, ty, arr, ok

        ok_tiles = 0
        with ThreadPoolExecutor(max_workers=28) as ex:
            for tx, ty, arr, ok in ex.map(_fetch_t, jobs):
                if ok and float(arr.std()) > 4.0:
                    ok_tiles += 1
                    ys0, ys1 = (ty - ty0) * 256, (ty - ty0 + 1) * 256
                    xs0, xs1 = (tx - tx0) * 256, (tx - tx0 + 1) * 256
                    mos[ys0:ys1, xs0:xs1] = arr
                    valid_tile_mask[ys0:ys1, xs0:xs1] = True

        ink = compute_black_ink_patch(mos)
        # Pre-filter road X-crossings & dense kanji text strings for `mine_quarry`!
        for cls_k, tmpls in scan_banks.items():
            best_resp = np.full((h_px, w_px), -1.0, dtype=np.float32)
            for tk in tmpls:
                best_resp = np.maximum(best_resp, fast_zncc_20(ink, tk))
            mx = maximum_filter(best_resp, size=15)
            mask = (best_resp == mx) & (best_resp >= 0.39) & valid_tile_mask
            ys, xs = np.where(mask)
            scores = best_resp[ys, xs]
            order = np.argsort(-scores)[:450]
            kept_cls = 0
            for idx_p in order:
                py, px = int(ys[idx_p]), int(xs[idx_p])
                if py < 36 or py >= h_px - 36 or px < 36 or px >= w_px - 36:
                    continue
                lon, lat = tile_px_to_lonlat(tx0, ty0, float(px), float(py), z)
                if not (la0 <= lat <= la1 and lo0 <= lon <= lo1):
                    continue
                # Fast Stage-1 road-X & kanji-band pre-filter for `mine_quarry` so true `⚒` symbols surface!
                if cls_k == "mine_quarry":
                    diag_out = float(
                        np.mean(
                            [
                                ink[py - r, px - r] + ink[py - r, px + r] + ink[py + r, px - r] + ink[py + r, px + r]
                                for r in range(11, 18)
                            ]
                        )
                        / 4.0
                    )
                    if diag_out > 0.24:
                        continue
                raw_peaks.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "epoch": ep,
                        "hint_class": cls_k,
                        "ncc": float(scores[idx_p]),
                    }
                )
                kept_cls += 1
                if kept_cls >= 260:
                    break
        print(
            f"  [MapScan {corridor['id']}] epoch={ep} scanned {ok_tiles}/{len(jobs)} valid z=16 tiles in {time.time() - t0:.1f}s",
            flush=True,
        )

    raw_peaks.sort(key=lambda d: d["ncc"], reverse=True)
    clusters: list[dict] = []
    for p in raw_peaks:
        la, lo = p["lat"], p["lon"]
        matched = None
        for cl in clusters:
            if abs(la - cl["lat"]) < 0.00032 and abs(lo - cl["lon"]) < 0.00038:
                if haversine_m(la, lo, cl["lat"], cl["lon"]) <= 28.0:
                    matched = cl
                    break
        if matched is None:
            clusters.append(
                {
                    "corridor_id": corridor["id"],
                    "lat": la,
                    "lon": lo,
                    "region_folder": rf,
                    "primary_epoch": p["epoch"],
                    "epochs_present": [p["epoch"]],
                    "hint_class": p["hint_class"],
                    "max_ncc": p["ncc"],
                    "proposal_source": "map_kjmapw_z16",
                }
            )
        else:
            if p["epoch"] not in matched["epochs_present"]:
                matched["epochs_present"].append(p["epoch"])

    # Balanced per-class Stage-2 quota (up to 240 per symbol class -> max 960 per corridor)
    kept: list[dict] = []
    for cls_k in ("shrine_torii", "temple_manji", "school_bun", "mine_quarry"):
        sub = [c for c in clusters if c["hint_class"] == cls_k]
        sub.sort(key=lambda c: (len(c["epochs_present"]) >= 2, c["max_ncc"]), reverse=True)
        kept.extend(sub[:240])
    print(f"  [MapScan {corridor['id']}] Clustered {len(clusters)} -> queued {len(kept)} balanced symbol proposals", flush=True)
    return kept


def scan_corridor_1m_lidar(corridor: dict, store: TileStore) -> list[dict]:
    """Scan strict `1 m` `dem1a_png@z17` Bare-Earth LiDAR with Stage-1 8-sector closed-contour isolation!"""
    t0 = time.time()
    la0, la1, lo0, lo1 = corridor["bounds_wgs84"]
    rf = corridor["region_folder"]
    z = 17
    tx0, ty1 = lonlat_to_tile(la0, lo0, z)
    tx1, ty0 = lonlat_to_tile(la1, lo1, z)
    ntx, nty = tx1 - tx0 + 1, ty1 - ty0 + 1
    step_px = 4
    ts = 256 // step_px  # 64
    H, W = nty * ts, ntx * ts
    dem = np.full((H, W), np.nan, dtype=np.float32)

    jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

    def _fetch_d(xy):
        tx, ty = xy
        arr = store.fetch_dem_tile("dem1a_png", z, tx, ty)
        if arr is None:
            return tx, ty, None
        sub = np.nanmean(arr.reshape(ts, step_px, ts, step_px), axis=(1, 3))
        return tx, ty, sub

    valid_tiles = 0
    with ThreadPoolExecutor(max_workers=32) as ex:
        for tx, ty, sub in ex.map(_fetch_d, jobs):
            if sub is not None:
                valid_tiles += 1
                dem[(ty - ty0) * ts : (ty - ty0 + 1) * ts, (tx - tx0) * ts : (tx - tx0 + 1) * ts] = sub

    cov = float(np.isfinite(dem).mean())
    print(
        f"  [LiDARScan {corridor['id']}] Stitched {valid_tiles}/{len(jobs)} strict z=17 1m dem1a tiles in {time.time() - t0:.1f}s (cov={cov*100:.1f}%)",
        flush=True,
    )
    if valid_tiles == 0:
        return []

    mid_lat = 0.5 * (la0 + la1)
    cell_m = (156543.03 * math.cos(math.radians(mid_lat)) / (1 << z)) * step_px
    valid_mask = np.isfinite(dem)
    dem_f = np.where(valid_mask, dem, float(np.nanmedian(dem))).astype(np.float32)
    valid_local = uniform_filter(valid_mask.astype(np.float32), size=45) > 0.92

    gy, gx = np.gradient(gaussian_filter(dem_f, 0.7), cell_m, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    z_r3 = uniform_filter(dem_f, size=5)
    z_r9 = uniform_filter(dem_f, size=17)
    z_r20 = uniform_filter(dem_f, size=39)
    z_r34 = uniform_filter(dem_f, size=67)
    z2_r34 = uniform_filter(dem_f * dem_f, size=67)
    std_outer = np.sqrt(np.maximum(z2_r34 - z_r34 * z_r34, 0.0))

    # 8-direction Stage-1 closed-contour drop at r ~ 55 m (14 px) so attached ridge noses are rejected immediately!
    r_iso = max(8, int(round(55.0 / cell_m)))
    min_dir_drop = np.full_like(dem_f, 1e9)
    dirs8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for dy, dx in dirs8:
        ry = int(round(dy * r_iso / math.hypot(dy, dx)))
        rx = int(round(dx * r_iso / math.hypot(dy, dx)))
        shifted = np.roll(np.roll(z_r3, -ry, axis=0), -rx, axis=1)
        min_dir_drop = np.minimum(min_dir_drop, z_r3 - shifted)

    prom_33 = z_r3 - z_r9
    prom_130 = z_r3 - z_r34
    bg_slope = uniform_filter(slope_deg, size=55)
    scarp_ring = maximum_filter(slope_deg, size=13)

    kofun_score = (
        valid_local
        * (min_dir_drop >= 1.1)
        * (prom_130 >= 2.8)
        * (prom_33 >= 1.4)
        * (bg_slope <= 11.0)
        * (std_outer <= 8.5)
        * (prom_33 + 0.55 * prom_130 + 0.80 * min_dir_drop - 0.35 * bg_slope)
    ).astype(np.float32)

    # Yamajiro (`⛫`): compact flat bailey + steep `切岸` wrap + `堀切` ridge-cut saddles, NOT broad flat plateau!
    sm = gaussian_filter(dem_f, sigma=1.4)
    zy, zx = np.gradient(sm, cell_m, cell_m)
    zyy, zyx = np.gradient(zy, cell_m, cell_m)
    zxy, zxx = np.gradient(zx, cell_m, cell_m)
    tr = zxx + zyy
    det = zxx * zyy - zxy * zyx
    disc = np.sqrt(np.maximum(0.25 * tr * tr - det, 0.0))
    k1, k2 = 0.5 * tr + disc, 0.5 * tr - disc
    horikiri_density_80m = uniform_filter((np.maximum(-k1 * k2, 0.0) > 0.00014).astype(np.float32), size=39) * 100.0

    pad_slope = uniform_filter(slope_deg, size=7)
    prom_76 = z_r3 - z_r20
    # Reject broad agricultural plateaus where z_r20 is nearly equal to z_r3!
    castle_score = (
        valid_local
        * (prom_76 >= 8.5)
        * (pad_slope <= 12.8)
        * (scarp_ring >= 29.0)
        * (0.50 * prom_76 + 0.38 * (scarp_ring - pad_slope) + 2.5 * horikiri_density_80m)
    ).astype(np.float32)

    proposals = []
    for kind, smap, top_k, nms_px in [
        ("burial_mound", kofun_score, 220, 31),
        ("castle_ruin", castle_score, 240, 35),
    ]:
        mx = maximum_filter(smap, size=nms_px)
        ys, xs = np.where((smap == mx) & (smap > 0.5))
        vals = smap[ys, xs]
        for idx_p in np.argsort(-vals)[:top_k]:
            py, px = int(ys[idx_p]), int(xs[idx_p])
            if py < 24 or py >= H - 24 or px < 24 or px >= W - 24:
                continue
            lon, lat = tile_px_to_lonlat(tx0, ty0, float(px * step_px + 2), float(py * step_px + 2), z)
            if not (la0 <= lat <= la1 and lo0 <= lon <= lo1):
                continue
            proposals.append(
                {
                    "corridor_id": corridor["id"],
                    "lat": lat,
                    "lon": lon,
                    "region_folder": rf,
                    "primary_epoch": "00",
                    "epochs_present": ["dem1a_z17"],
                    "hint_class": kind,
                    "lidar_stage1_score": float(vals[idx_p]),
                    "proposal_source": "lidar_1m",
                }
            )
    print(f"  [LiDARScan {corridor['id']}] Queued {len(proposals)} strict 1m LiDAR proposals (`⛫` + `∴`)", flush=True)
    return proposals


def ensemble_predict_r6(
    candidates: list[dict],
    store: TileStore,
    model_bundle: dict,
    device: torch.device,
    strict_1m_for_terrain: bool = True,
) -> list[dict]:
    if not candidates:
        return []
    n = len(candidates)
    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    std_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    base_map_f = np.zeros((n, BASE_MAP_DIM_R6), dtype=np.float32)
    jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
    lidar_f = np.zeros((n, LIDAR_MORPH_DIM_R6), dtype=np.float32)

    def _extract_one(idx_c: tuple[int, dict]):
        i, c = idx_c
        rf = c["region_folder"]
        ep = c["primary_epoch"]
        lat, lon = float(c["lat"]), float(c["lon"])

        def kj_url(z: int, x: int, y: int) -> str:
            return f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"

        glyph_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=64)
        ctx_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=224)
        mod_std_rgb = store.crop_xyz_rgb(
            lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, z=16, size=224
        )
        ink64 = compute_black_ink_patch(glyph_rgb)
        g4 = np.concatenate([glyph_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, ink64[None, :, :]], axis=0)
        bm38, jp = extract_base_map_features(glyph_rgb, ink64, ctx_rgb)
        bm_extra8 = extract_r6_extra_map_features(glyph_rgb, ink64, mod_std_rgb)
        bm46 = np.concatenate([bm38, bm_extra8], axis=0)

        strict_flag = strict_1m_for_terrain and (c.get("proposal_source") == "lidar_1m")
        rr_rgb, elev_192, wat_192, dem_tier, dem1a_cov = render_rrim_and_dem_grid(
            store, lat, lon, span_m=300.0, strict_1m=strict_flag
        )
        lf43 = extract_lidar_morphology_features(elev_192, wat_192, dem_tier, dem1a_cov, span_m=300.0)
        lf_extra10 = extract_r6_extra_lidar_features(elev_192, dem_tier, span_m=300.0)
        lf53 = np.concatenate([lf43, lf_extra10], axis=0)
        return i, g4, ctx_rgb, mod_std_rgb, rr_rgb, bm46, jp, lf53

    with ThreadPoolExecutor(max_workers=28) as ex:
        for i, g4, cx_u, st_u, rr_u, bmf, jp, lf in ex.map(_extract_one, enumerate(candidates)):
            glyph_4ch[i] = g4
            ctx_u8[i] = cx_u
            std_u8[i] = st_u
            rrim_u8[i] = rr_u
            base_map_f[i] = bmf
            jit_patches[i] = jp
            lidar_f[i] = lf

    v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)
    lidar_clean = np.nan_to_num(lidar_f, nan=0.0, posinf=0.0, neginf=0.0)

    folds = model_bundle["folds"]
    meta_weights = model_bundle["meta_weights"]

    nn_sum = np.zeros((n, 6), dtype=np.float32)
    lm_sum = np.zeros((n, 6), dtype=np.float32)
    ll_sum = np.zeros((n, 6), dtype=np.float32)
    tm_sum = np.zeros((n, 6), dtype=np.float32)
    tl_sum = np.zeros((n, 6), dtype=np.float32)
    tj_sum = np.zeros((n, 6), dtype=np.float32)
    ba_sum = np.zeros((n, 6), dtype=np.float32)
    bb_sum = np.zeros((n, 6), dtype=np.float32)
    gate_sum = np.zeros((n, 6), dtype=np.float32)

    for fb in folds:
        sb = compute_stamp_bank_features(jit_patches, fb["pos_banks"], fb["neg_bank"])
        f_map_raw = np.nan_to_num(np.concatenate([base_map_f, sb], axis=1), nan=0.0, posinf=0.0, neginf=0.0)
        f_map_sc = np.clip((f_map_raw - fb["sc_map_mean"]) / np.maximum(fb["sc_map_scale"], 1e-6), -6.0, 6.0).astype(np.float32)
        f_lid_sc = np.clip((lidar_clean - fb["sc_lid_mean"]) / np.maximum(fb["sc_lid_scale"], 1e-6), -6.0, 6.0).astype(np.float32)

        net = DualBranchR6Net(f_map_sc.shape[1], f_lid_sc.shape[1], CONCENTRIC_VIS_DIM, n_classes=6).to(device)
        net.load_state_dict(fb["state_dict"])
        net.eval()

        ds_inf = R6Dataset(glyph_4ch, v_ctx, f_map_sc, v_rrim, f_lid_sc, augment=False)
        dl_inf = torch.utils.data.DataLoader(ds_inf, batch_size=64, shuffle=False)
        p_nn, p_lm, p_ll, p_gt = [], [], [], []
        with torch.no_grad():
            for batch in dl_inf:
                out = net(
                    batch["x_glyph"].to(device),
                    batch["v_ctx"].to(device),
                    batch["f_map"].to(device),
                    batch["v_rrim"].to(device),
                    batch["f_lidar"].to(device),
                )
                p_nn.append(torch.sigmoid(out["logits_fused"]).cpu().numpy())
                p_lm.append(torch.sigmoid(out["logits_map"]).cpu().numpy())
                p_ll.append(torch.sigmoid(out["logits_lidar"]).cpu().numpy())
                p_gt.append(out["gate_map_weight"].cpu().numpy())
        nn_fold = np.concatenate(p_nn, axis=0)
        lm_fold = np.concatenate(p_lm, axis=0)
        ll_fold = np.concatenate(p_ll, axis=0)
        gt_fold = np.concatenate(p_gt, axis=0)

        X_joint = np.concatenate([f_map_raw, lidar_clean], axis=1)
        tab_j = np.zeros((n, 6), dtype=np.float32)
        tab_m = np.zeros((n, 6), dtype=np.float32)
        tab_l = np.zeros((n, 6), dtype=np.float32)
        for c_i in range(6):
            hj, ej = fb["joint_tab_models"][c_i]
            hm, em = fb["map_tab_models"][c_i]
            hl, el = fb["lid_tab_models"][c_i]
            if hj is not None:
                tab_j[:, c_i] = 0.52 * hj.predict_proba(X_joint)[:, 1] + 0.48 * ej.predict_proba(X_joint)[:, 1]
            if hm is not None:
                tab_m[:, c_i] = 0.52 * hm.predict_proba(f_map_raw)[:, 1] + 0.48 * em.predict_proba(f_map_raw)[:, 1]
            if hl is not None:
                tab_l[:, c_i] = 0.52 * hl.predict_proba(lidar_clean)[:, 1] + 0.48 * el.predict_proba(lidar_clean)[:, 1]

        nn_sum += nn_fold / len(folds)
        lm_sum += lm_fold / len(folds)
        ll_sum += ll_fold / len(folds)
        tm_sum += tab_m / len(folds)
        tl_sum += tab_l / len(folds)
        tj_sum += tab_j / len(folds)
        ba_sum += (0.50 * lm_fold + 0.50 * tab_m) / len(folds)
        bb_sum += (0.50 * ll_fold + 0.50 * tab_l) / len(folds)
        gate_sum += gt_fold / len(folds)

    final_probs = np.zeros((n, 6), dtype=np.float32)
    for c_i, cls_name in enumerate(CLASSES):
        mw = meta_weights[cls_name]
        w = np.array(mw["weights"], dtype=np.float32)
        comp = np.column_stack([nn_sum[:, c_i], lm_sum[:, c_i], ll_sum[:, c_i], tm_sum[:, c_i], tl_sum[:, c_i], tj_sum[:, c_i]])
        final_probs[:, c_i] = np.clip(comp @ w, 0.0, 1.0)

    for i, c in enumerate(candidates):
        c["probs"] = {cls_name: round(float(final_probs[i, ci]), 4) for ci, cls_name in enumerate(CLASSES)}
        c["branch_a_probs"] = {cls_name: round(float(ba_sum[i, ci]), 4) for ci, cls_name in enumerate(CLASSES)}
        c["branch_b_probs"] = {cls_name: round(float(bb_sum[i, ci]), 4) for ci, cls_name in enumerate(CLASSES)}
        c["gate_map_weights"] = {cls_name: round(float(gate_sum[i, ci]), 4) for ci, cls_name in enumerate(CLASSES)}
        c["dem_tier"] = float(lidar_f[i, 0])
        c["dem1a_cov"] = round(float(lidar_f[i, 1]), 4)
        c["map_r6_veto_metrics"] = {
            "diag_outer_cont": round(float(base_map_f[i, 38]), 3),
            "pick_term_contrast": round(float(base_map_f[i, 39]), 3),
            "kanji_crowding": round(float(base_map_f[i, 42]), 3),
        }
        c["lidar_metrics"] = {
            "prom_20_40_m": round(float(lidar_f[i, 3]), 2),
            "prom_40_70_m": round(float(lidar_f[i, 4]), 2),
            "th_100_150_m": round(float(lidar_f[i, 6]), 2),
            "outer_iqr_100_150_m": round(float(lidar_f[i, 11]), 2),
            "pad_slope_deg": round(float(lidar_f[i, 16]), 2),
            "scarp_p90_deg": round(float(lidar_f[i, 18]), 2),
            "horikiri_p98": round(float(lidar_f[i, 38]), 3),
            "min_8sector_drop_65m": round(float(lidar_f[i, 44]), 2),
            "max_8sector_rise_65m": round(float(lidar_f[i, 45]), 2),
            "closed_contour_frac_65m": round(float(lidar_f[i, 47]), 2),
            "kirigishi_wrap_frac": round(float(lidar_f[i, 48]), 2),
            "plateau_width_frac": round(float(lidar_f[i, 49]), 2),
        }
        # Estimate distance to modern GSI std@z16 building roof fill
        sc96 = std_u8[i, 64:160, 64:160]
        r_b, g_b, b_b = sc96[..., 0].astype(int), sc96[..., 1].astype(int), sc96[..., 2].astype(int)
        b_mask = (r_b >= 235) & (g_b >= 190) & (g_b <= 228) & (b_b >= 170) & (b_b <= 212) & ((r_b - b_b) >= 28)
        ys_b, xs_b = np.where(b_mask)
        mpp = 156543.03 * math.cos(math.radians(float(c["lat"]))) / (1 << 16)
        c["dist_gsi_bldg_m"] = round(min(99.0, float(np.min(np.hypot(ys_b - 48.0, xs_b - 48.0))) * mpp), 1) if len(ys_b) else 99.0
        c["_ctx_u8"] = ctx_u8[i]
        c["_std_u8"] = std_u8[i]
        c["_rrim_u8"] = rrim_u8[i]
    return candidates


def render_4panel_sheets_paged(items: list[dict], store: TileStore, out_dir: Path, prefix: str, title: str, page_size: int = 14) -> list[str]:
    saved = []
    for p_idx in range(0, len(items), page_size):
        chunk = items[p_idx : p_idx + page_size]
        panel_s = 168
        pad = 8
        hdr_h = 34
        row_h = panel_s + 28
        W = pad + 4 * (panel_s + pad)
        H = hdr_h + len(chunk) * row_h + pad
        canvas = Image.new("RGB", (W, H), (14, 19, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), f"{title} (Page {p_idx // page_size + 1})", fill=(110, 231, 183))

        for r_i, it in enumerate(chunk):
            y0 = hdr_h + r_i * row_h
            lat, lon = float(it["lat"]), float(it["lon"])
            cls_k = it["predicted_class"]
            lbl = (
                f"{it['discovery_id']} {CLASS_ICONS[cls_k]} {cls_k} p={it['score']:.3f} "
                f"(map={it['branch_a_prob']:.2f}, lid={it['branch_b_prob']:.2f}) "
                f"({lat:.5f}, {lon:.5f}) [{it['corridor_id']}]"
            )
            draw.text((12, y0), lbl, fill=(230, 237, 246))
            ort_rgb = store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", lat, lon, 16, 224
            )
            panels = [it["_ctx_u8"], it["_std_u8"], it["_rrim_u8"], ort_rgb]
            p_names = [f"1. kjmapw ({it['primary_epoch']})", "2. Modern GSI z16", "3. 1m LiDAR RRIM", "4. Modern Ortho"]
            for c_i, (arr, pn) in enumerate(zip(panels, p_names)):
                x0 = pad + c_i * (panel_s + pad)
                im = Image.fromarray(arr).resize((panel_s, panel_s), Image.Resampling.BILINEAR)
                d_im = ImageDraw.Draw(im)
                c = panel_s // 2
                d_im.rectangle([c - 18, c - 18, c + 18, c + 18], outline=(244, 63, 94), width=2)
                d_im.rectangle([0, 0, panel_s - 1, 15], fill=(11, 15, 22))
                d_im.text((4, 2), pn, fill=(200, 214, 229))
                canvas.paste(im, (x0, y0 + 18))

        out_path = out_dir / f"{prefix}_p{p_idx // page_size + 1}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="PNG", optimize=True)
        saved.append(out_path.name)
    return saved


def run_multiregion_r6_sweep(work_dir: Path) -> dict:
    device = select_accel_device()
    print(f"[Sweep R6] Device: {device}", flush=True)
    store = TileStore(work_dir / "tile_cache")
    with (work_dir / "multimodal_r6_models.pkl").open("rb") as f:
        model_bundle = pickle.load(f)

    ds = json.loads((work_dir / "confirmed_human_dataset.json").read_text())
    bank_r6 = json.loads((work_dir / "r6_augmented_training_bank.json").read_text())
    wk_path = work_dir / "wikidata_jp_heritage.json"
    wk_cat = json.loads(wk_path.read_text()) if wk_path.exists() else {"castles": [], "kofun": [], "mines": []}

    confirmed_pos = ds["confirmed_sites"] + bank_r6["verified_yamajiro_exemplars"]
    veto_negs = ds["rejected_sites"] + bank_r6["wide_area_hard_negatives"]

    all_novel: list[dict] = []
    corridor_summaries = []

    min_prob_by_cls = {
        "shrine_torii": 0.62,
        "temple_manji": 0.62,
        "school_bun": 0.62,
        "mine_quarry": 0.64,
        "castle_ruin": 0.46,
        "burial_mound": 0.54,
    }

    for corridor in CORRIDORS:
        cid = corridor["id"]
        print(f"\n=== [Corridor {cid}] {corridor['title']} ===", flush=True)
        mod_pts = harvest_corridor_modern_gsi(corridor["bounds_wgs84"], work_dir / "tile_cache")
        map_props = scan_corridor_historical_maps(corridor, store, model_bundle)
        lid_props = scan_corridor_1m_lidar(corridor, store)

        scored_map = ensemble_predict_r6(map_props, store, model_bundle, device, strict_1m_for_terrain=False)
        scored_lid = ensemble_predict_r6(lid_props, store, model_bundle, device, strict_1m_for_terrain=True)

        corridor_novel = []
        corridor_known = 0

        def min_dist(la: float, lo: float, pts: list[tuple[float, float]]) -> float:
            best = 9999.0
            for pla, plo in pts:
                if abs(la - pla) < 0.004 and abs(lo - plo) < 0.005:
                    d = haversine_m(la, lo, pla, plo)
                    if d < best:
                        best = d
            return best

        for c in scored_map + scored_lid:
            la, lo = float(c["lat"]), float(c["lon"])

            # 1. Enforce Human N-vote + R6 wide-area hard-negative veto within 50 m
            if any(
                abs(la - float(n["lat"])) < 0.0006 and abs(lo - float(n["lon"])) < 0.0007
                and haversine_m(la, lo, float(n["lat"]), float(n["lon"])) <= 50.0
                for n in veto_negs
            ):
                continue

            # 2. Reject unloaded/blank map tiles
            if float((c["_ctx_u8"] == 242).all(axis=-1).mean()) > 0.08:
                continue

            # 3. Class selection & strict R6 physical morphology / stroke-termination gates
            if c["proposal_source"] == "lidar_1m":
                if c["dem_tier"] < 0.99 or c["dem1a_cov"] < 0.88:
                    continue
                pred_cls = c.get("hint_class") if c.get("hint_class") in ("castle_ruin", "burial_mound") else (
                    "castle_ruin" if c["branch_b_probs"]["castle_ruin"] >= c["branch_b_probs"]["burial_mound"] else "burial_mound"
                )
                score = c["probs"][pred_cls]
                lm = c["lidar_metrics"]

                # Veto active golf courses / quarries (`<= 190 m`) and tea/orchard plantations!
                if min_dist(la, lo, mod_pts["golf_quarry"]) <= 190.0:
                    continue
                tea_nearby = sum(
                    1 for tla, tlo in mod_pts["tea_orchard"]
                    if abs(la - tla) < 0.0015 and abs(lo - tlo) < 0.0018 and haversine_m(la, lo, tla, tlo) <= 115.0
                )
                if tea_nearby >= 2 and lm["plateau_width_frac"] > 0.30:
                    continue

                if pred_cls == "burial_mound":
                    if c["branch_b_probs"]["burial_mound"] < 0.48:
                        continue
                    # Strict R6 360-deg closed-contour basal isolation gate!
                    if not (
                        lm["th_100_150_m"] >= 3.0
                        and lm["outer_iqr_100_150_m"] <= 7.8
                        and lm["prom_20_40_m"] >= 1.4
                        and lm["closed_contour_frac_65m"] >= 0.75
                        and lm["max_8sector_rise_65m"] <= 1.4
                    ):
                        continue
                else:
                    if c["branch_b_probs"]["castle_ruin"] < 0.42:
                        continue
                    # Strict R6 Yamajiro fortification gate (compact kuruwa + kirigishi wrap, no wide plateau)!
                    if not (
                        lm["scarp_p90_deg"] >= 29.0
                        and lm["pad_slope_deg"] <= 13.0
                        and lm["prom_40_70_m"] >= 7.5
                        and lm["kirigishi_wrap_frac"] >= 0.50
                        and lm["plateau_width_frac"] <= 0.40
                    ):
                        continue
            else:
                sym_order = ["shrine_torii", "temple_manji", "school_bun", "mine_quarry"]
                pred_cls = max(sym_order, key=lambda k: c["probs"][k])
                score = c["probs"][pred_cls]
                if c["branch_a_probs"][pred_cls] < 0.55:
                    continue
                # Extra R6 mine_quarry guard against road X-crossings & active modern quarries
                if pred_cls == "mine_quarry":
                    mv = c["map_r6_veto_metrics"]
                    if mv["diag_outer_cont"] > 0.22 or mv["pick_term_contrast"] < -0.02:
                        continue
                    if min_dist(la, lo, mod_pts["golf_quarry"]) <= 180.0:
                        continue

            if score < min_prob_by_cls[pred_cls]:
                continue

            # 4. Modern high-voltage towers & extant complexes exclusion
            if min_dist(la, lo, mod_pts["towers"]) <= 45.0 and pred_cls in ("mine_quarry", "school_bun", "shrine_torii"):
                continue
            if any(haversine_m(la, lo, cla, clo) <= rad for cla, clo, rad in KNOWN_EXTANT_COMPLEXES):
                continue

            d_shr = min_dist(la, lo, mod_pts["shrine_torii"])
            d_tmp = min_dist(la, lo, mod_pts["temple_manji"])
            d_sch = min_dist(la, lo, mod_pts["school_bun"])

            if pred_cls in ("shrine_torii", "temple_manji") and min(d_shr, d_tmp) <= 185.0:
                corridor_known += 1
                continue
            if pred_cls == "school_bun" and d_sch <= 220.0:
                corridor_known += 1
                continue

            if any(
                abs(la - float(p["lat"])) < 0.0008 and abs(lo - float(p["lon"])) < 0.0009
                and haversine_m(la, lo, float(p["lat"]), float(p["lon"])) <= 65.0
                for p in confirmed_pos
            ):
                corridor_known += 1
                continue

            if c["proposal_source"] == "lidar_1m" and c["dist_gsi_bldg_m"] < 18.0:
                continue

            wk_match = None
            for wk_list in wk_cat.values():
                for w_it in wk_list:
                    if abs(la - float(w_it["lat"])) < 0.002 and abs(lo - float(w_it["lon"])) < 0.002:
                        if haversine_m(la, lo, float(w_it["lat"]), float(w_it["lon"])) <= 160.0:
                            wk_match = w_it.get("name")
                            break

            secondary = [k for k in CLASSES if k != pred_cls and c["probs"][k] >= 0.58]
            corridor_novel.append(
                {
                    "corridor_id": cid,
                    "region_folder": corridor["region_folder"],
                    "predicted_class": pred_cls,
                    "secondary_classes": secondary,
                    "score": round(score, 4),
                    "branch_a_prob": c["branch_a_probs"][pred_cls],
                    "branch_b_prob": c["branch_b_probs"][pred_cls],
                    "gate_map_weight": c["gate_map_weights"][pred_cls],
                    "lat": round(la, 6),
                    "lon": round(lo, 6),
                    "proposal_source": c["proposal_source"],
                    "primary_epoch": c["primary_epoch"],
                    "epochs_present": c["epochs_present"],
                    "dist_nearest_modern_shrine_m": round(d_shr, 1),
                    "dist_nearest_modern_temple_m": round(d_tmp, 1),
                    "dist_nearest_modern_school_m": round(d_sch, 1),
                    "dist_gsi_bldg_m": c["dist_gsi_bldg_m"],
                    "dem1a_cov": c["dem1a_cov"],
                    "map_r6_veto_metrics": c["map_r6_veto_metrics"],
                    "lidar_metrics": c["lidar_metrics"],
                    "wikidata_name": wk_match,
                    "_ctx_u8": c["_ctx_u8"],
                    "_std_u8": c["_std_u8"],
                    "_rrim_u8": c["_rrim_u8"],
                }
            )

        # 80 m spatial NMS keeping multi-epoch consensus & highest probability, capped cleanly per class per corridor
        corridor_novel.sort(key=lambda d: (len(d["epochs_present"]) >= 2, d["score"]), reverse=True)
        dedup_corr: list[dict] = []
        cls_cap_corr = Counter()
        for cand in corridor_novel:
            if any(haversine_m(cand["lat"], cand["lon"], kept["lat"], kept["lon"]) <= 80.0 for kept in dedup_corr):
                continue
            if cls_cap_corr[cand["predicted_class"]] >= 12:
                continue
            cls_cap_corr[cand["predicted_class"]] += 1
            dedup_corr.append(cand)

        print(f"  [Corridor {cid}] Retained {len(dedup_corr)} top vanished/ruin candidates: {dict(cls_cap_corr)} (extant/known filtered={corridor_known})", flush=True)
        all_novel.extend(dedup_corr)
        corridor_summaries.append(
            {
                "corridor_id": cid,
                "title": corridor["title"],
                "region_folder": corridor["region_folder"],
                "bounds_wgs84": corridor["bounds_wgs84"],
                "map_proposals_evaluated": len(scored_map),
                "lidar_1m_proposals_evaluated": len(scored_lid),
                "known_or_extant_filtered": corridor_known,
                "novel_candidates_surfaced": len(dedup_corr),
                "novel_by_class": dict(cls_cap_corr),
            }
        )

    for idx_d, d in enumerate(all_novel, 1):
        d["discovery_id"] = f"MM6-{idx_d:03d}"

    sheets_dir = work_dir / "qa_sheets_r6"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    sheet_files = []
    for corridor in CORRIDORS:
        cid = corridor["id"]
        sub_c = [d for d in all_novel if d["corridor_id"] == cid]
        sheet_files.extend(
            render_4panel_sheets_paged(sub_c, store, sheets_dir, f"qa_r6_{cid}", f"R6 {cid} Novel Discoveries", page_size=14)
        )

    clean_export = [{k: v for k, v in d.items() if not k.startswith("_")} for d in all_novel]
    out_json = sanitize_json(
        {
            "schema": "palimpsest_multiregion_r6_sweep_v1",
            "corridors": corridor_summaries,
            "total_novel_candidates": len(clean_export),
            "novel_counts_by_class": dict(Counter(d["predicted_class"] for d in clean_export)),
            "qa_sheet_files": sheet_files,
            "discoveries": clean_export,
        }
    )
    out_file = work_dir / "multimodal_r6_multiregion_discoveries.json"
    out_file.write_text(json.dumps(out_json, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"\n[Saved R6 Multi-Region Sweep] {out_file} ({len(clean_export)} candidates across {len(sheet_files)} QA sheets)", flush=True)
    return out_json


if __name__ == "__main__":
    wdir = Path(os.environ.get("PALIM_WORKDIR", "/content/palim_r6"))
    run_multiregion_r6_sweep(wdir)
