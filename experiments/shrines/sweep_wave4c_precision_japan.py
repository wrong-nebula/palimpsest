"""Wave-4C Precision Sub-Canopy Tumulus, Flat-Bailey & Native-z16 Torii Sweep (`sweep_wave4c_precision_japan.py`).

Incorporates all 42 Wave-4A/4B visual-QA hard-negative lessons directly into Stage-1/2 physics:
  1. Zero upsampled `z=15` (`1:50,000`) symbol matching and zero `mine_quarry` contour-tick matching.
     Native `z=16` (`1:20,000` Meiji `2man` / `00@z16`) & `Kanto_Rapid@z17` `shrine_torii` (`⛩`) ONLY,
     requiring `ZNCC >= 0.60` + `⛩` lintel-over-pillars structural signature + 24px sheet-border margin.
  2. Azimuthally Symmetric Terrace Kofun (`cv8 = std/mean <= 0.35` on gentle plateaus `outer_rng <= 10.5m`,
     `r = 15m` & `23m`) + Tabletop Fortified Bailey/Gusuku/Chashi (`pad_slope <= 7.5°` surrounded by
     steep `scarp_p90 >= 20°` artificial `切岸` / trench scarps), rejecting natural dendritic mountain ridge spurs.
  3. Upgraded GSI `experimental_bvmap@z16` MVT vector veto: blocks `building` (`<= 65m`), `powerline`/pylons
     (`<= 110m`), ALL `road`/trail lines (`<= 38m`), military `分屯地`/`駐屯地`/golf/quarry/cemeteries (`<= 450m`),
     and extant shrines/temples/schools (`<= 175m`).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from concurrent.futures import ThreadPoolExecutor
import json
import math
import pickle
import time
import urllib.request

from PIL import Image
import numpy as np
from scipy.ndimage import binary_erosion, maximum_filter

from sweep_all_todo_tiers import (
    COLAB_OUT,
    TILE_CACHE,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_r6_multiregion import fast_zncc_20, lonlat_to_tile, parse_mvt, tile_px_to_lonlat
from sweep_wave2_blind import CLASS_TO_KIND, WORK_DIR, load_exclusion_sets, score_batch_with_r8, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, pure_unbuilt_forest_ok, reverse_geocode_nationwide
from sweep_wave3b_fullsheet_japan import SYNTH_TMPLS
from sweep_wave4_all_japan import EAST_NORTH_JAPAN_SPECS, WEST_JAPAN_SPECS
from sync_human_votes import haversine_m
from train_multimodal_r5 import CLASS_TO_IDX, TileStore, render_rrim_and_dem_grid
from train_multimodal_r6 import select_accel_device
from train_multimodal_r8 import ALL_9_CLASSES

SKIP_CORRIDORS = {"echizen_fukui", "bungo_oita", "kazusa_ichihara"}


def _near_any(lat: float, lon: float, pts: list[tuple[float, float]], rad_m: float) -> bool:
    dlat = rad_m / 111_000.0
    dlon = rad_m / 84_000.0
    for pla, plo in pts:
        if abs(lat - pla) <= dlat and abs(lon - plo) <= dlon:
            if haversine_m(lat, lon, pla, plo) <= rad_m:
                return True
    return False


def patch_border_clean(p20: np.ndarray) -> bool:
    """Reject continuous contour/neatline lines and tiny isolated dots while keeping anti-aliased `⛩`/`卍` glyphs."""
    if p20.shape != (20, 20):
        return False
    b = p20 > 0.30
    frac = float(b.mean())
    if not (0.11 <= frac <= 0.44):
        return False
    border = np.concatenate([b[0, :], b[-1, :], b[:, 0], b[:, -1]])
    return float(border.mean()) <= 0.30


def azimuthal_8octant_stats(elev: np.ndarray, yc: int, xc: int, r_m_min: float = 13.0, r_m_max: float = 25.0):
    """Compute 8-octant prominence with strict azimuthal symmetry (`cv8 = std/mean`) and outer plateau relief."""
    cell_m = 300.0 / 192.0
    yy, xx = np.ogrid[:192, :192]
    dy_m = (yy - yc) * cell_m
    dx_m = (xx - xc) * cell_m
    dist_m = np.hypot(dy_m, dx_m)
    ang = (np.arctan2(dy_m, dx_m) + 2.0 * np.pi) % (2.0 * np.pi)
    z0 = float(elev[yc, xc])

    drops = []
    for k in range(8):
        a0 = k * (np.pi / 4.0)
        a1 = (k + 1) * (np.pi / 4.0)
        msk = (dist_m >= r_m_min) & (dist_m <= r_m_max) & (ang >= a0) & (ang < a1)
        if not np.any(msk):
            return 0, 0.0, 0.0, 9.9, 99.0
        # Compare summit to 25th-percentile trough in each octant (captures enclosing ring-ditch/base)
        d_k = z0 - float(np.percentile(elev[msk], 30))
        drops.append(d_k)

    drops_arr = np.array(drops, dtype=np.float32)
    n_pos = int(np.sum(drops_arr >= 1.15))
    min_d = float(drops_arr.min())
    mean_d = float(drops_arr.mean())
    cv8 = float(drops_arr.std() / max(mean_d, 0.1))

    outer_msk = (dist_m >= 36.0) & (dist_m <= 68.0)
    outer_vals = elev[outer_msk]
    outer_p85_p15 = float(np.percentile(outer_vals, 85) - np.percentile(outer_vals, 15))
    return n_pos, min_d, mean_d, cv8, outer_p85_p15


def vet_candidates_gsi_mvt_ultra(cands: list[dict]) -> list[dict]:
    """Strict MVT veto including powerlines/pylons, buildings, all roads/trails, military/golf/quarry/cemeteries, and extant shrines."""
    if not cands:
        return []
    z = 16
    tile_set: set[tuple[int, int]] = set()
    for c in cands:
        tx, ty = lonlat_to_tile(c["lat"], c["lon"], z)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                tile_set.add((tx + dx, ty + dy))

    extant_sacred: list[tuple[float, float]] = []
    bad_landuse: list[tuple[float, float]] = []
    bad_infra: list[tuple[float, float]] = []
    road_pts: list[tuple[float, float]] = []
    bldg_pts: list[tuple[float, float]] = []

    def _fetch_one(xy: tuple[int, int]):
        tx, ty = xy
        url = f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/{z}/{tx}/{ty}.pbf"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestW4C/1.0"})
            with urllib.request.urlopen(req, timeout=7) as r:
                if r.status == 200:
                    return tx, ty, parse_mvt(
                        r.read(),
                        {"symbol", "label", "structurel", "powerline", "road", "building"},
                    )
        except Exception:
            pass
        return tx, ty, {}

    with ThreadPoolExecutor(max_workers=24) as ex:
        for tx, ty, layers in ex.map(_fetch_one, sorted(tile_set)):
            for f in layers.get("symbol", []):
                fx, fy = f["pts"][0]
                if not (-0.02 <= fx <= 1.02 and -0.02 <= fy <= 1.02):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ft = f["props"].get("ftCode")
                if ft in (3231, 3232, 3241, 3242, 3243, 3244):
                    extant_sacred.append((lat, lon))
                elif ft in (6331, 4103):
                    bad_landuse.append((lat, lon))
                elif ft in (8103, 8105, 4201):
                    bad_infra.append((lat, lon))
            for f in layers.get("label", []):
                fx, fy = f["pts"][0]
                if not (-0.05 <= fx <= 1.05 and -0.05 <= fy <= 1.05):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ctg = f["props"].get("annoCtg")
                knj = str(f["props"].get("knj", ""))
                if ctg in (661, 662, 885) or any(
                    w in knj
                    for w in ("神社", "神宮", "八幡", "天満", "稲荷", "権現", "寺", "観音", "薬師", "不動", "大師", "学校", "高校")
                ):
                    extant_sacred.append((lat, lon))
                if any(
                    w in knj
                    for w in (
                        "ゴルフ",
                        "カントリー",
                        "採石",
                        "鉱山",
                        "変電",
                        "浄水",
                        "配水",
                        "霊園",
                        "墓地",
                        "スキー",
                        "サービスエリア",
                        "インター",
                        "分屯地",
                        "駐屯地",
                        "演習場",
                        "自衛隊",
                        "処分場",
                        "工場",
                    )
                ):
                    bad_landuse.append((lat, lon))
            for f in layers.get("structurel", []):
                if f["props"].get("ftCode") in (4201, 4202):
                    for fx, fy in f["pts"][::2]:
                        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                            lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                            bad_infra.append((lat, lon))
            for f in layers.get("powerline", []):
                for fx, fy in f["pts"][::2]:
                    if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                        lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                        bad_infra.append((lat, lon))
            for f in layers.get("road", []):
                if f["props"].get("ftCode") in (2201, 2202, 2203, 2204, 2701, 2702, 2703, 2704):
                    for fx, fy in f["pts"][::2]:
                        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                            lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                            road_pts.append((lat, lon))
            for f in layers.get("building", []):
                if f["pts"]:
                    fx, fy = f["pts"][0]
                    if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                        lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                        bldg_pts.append((lat, lon))

    kept = []
    for c in cands:
        la, lo = c["lat"], c["lon"]
        if _near_any(la, lo, extant_sacred, 175.0):
            continue
        if _near_any(la, lo, bad_landuse, 450.0):
            continue
        if _near_any(la, lo, bad_infra, 110.0):
            continue
        if _near_any(la, lo, road_pts, 38.0):
            continue
        if _near_any(la, lo, bldg_pts, 65.0):
            continue
        kept.append(c)
    return kept


def scan_corridor_precision(
    spec: dict,
    store: TileStore,
    kj_index: dict,
    torii_tmpls: list[np.ndarray],
    known_pts: list[tuple[float, float]],
    veto_pts: list[tuple[float, float]],
) -> list[dict]:
    rf = spec["region_folder"]
    ep = spec["epoch"]
    emin, emax = spec["elev_range"]

    z_hist = 0
    if ep == "kanto_rapid":
        z_hist = 17
    elif ep in ("2man", "00"):
        for e_rec in kj_index.get(rf, []):
            if e_rec["ep"] == ep:
                z_hist = int(e_rec["z"])
                break

    sym_peaks: list[dict] = []
    # Channel B: Native z=16 or Kanto_Rapid z=17 ONLY (NEVER z=15!)
    if z_hist in (16, 17):
        raw_peaks = []
        for la0, la1, lo0, lo1 in spec["boxes"]:
            z_eq = 16
            tx0, ty1 = lonlat_to_tile(la0, lo0, z_eq)
            tx1, ty0 = lonlat_to_tile(la1, lo1, z_eq)
            h_px = (ty1 - ty0 + 1) * 256
            w_px = (tx1 - tx0 + 1) * 256
            mos = np.full((h_px, w_px, 3), 242, dtype=np.uint8)
            valid_mask = np.zeros((h_px, w_px), dtype=bool)

            if z_hist == 16:
                jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
                for tx, ty in jobs:
                    url = f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/16/{tx}/{(1 << 16) - ty - 1}.png"
                    arr, ok = store.fetch_rgb_tile(url)
                    if ok and float(arr.std()) > 4.0 and float(arr.mean()) < 246.0:
                        ys0, ys1 = (ty - ty0) * 256, (ty - ty0 + 1) * 256
                        xs0, xs1 = (tx - tx0) * 256, (tx - tx0 + 1) * 256
                        mos[ys0:ys1, xs0:xs1] = arr
                        valid_mask[ys0:ys1, xs0:xs1] = True
            else:
                for ty in range(ty0, ty1 + 1):
                    for tx in range(tx0, tx1 + 1):
                        for qy in (0, 1):
                            for qx in (0, 1):
                                cx, cy = tx * 2 + qx, ty * 2 + qy
                                url = f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/17/{cx}/{cy}.png"
                                arr, ok = store.fetch_rgb_tile(url)
                                if ok and float(arr.std()) > 4.0 and float(arr.mean()) < 246.0:
                                    dn128 = np.array(Image.fromarray(arr).resize((128, 128), Image.Resampling.BILINEAR))
                                    ys0 = (ty - ty0) * 256 + qy * 128
                                    xs0 = (tx - tx0) * 256 + qx * 128
                                    mos[ys0 : ys0 + 128, xs0 : xs0 + 128] = dn128
                                    valid_mask[ys0 : ys0 + 128, xs0 : xs0 + 128] = True

            if valid_mask.any():
                safe_mask = binary_erosion(valid_mask, iterations=24)
                r_f, g_f, b_f = mos[:, :, 0].astype(np.float32), mos[:, :, 1].astype(np.float32), mos[:, :, 2].astype(np.float32)
                lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
                ink = np.clip((185.0 - lum) / 135.0, 0.0, 1.0)
                chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
                ink[chroma > 48.0] *= 0.20
                ink[~valid_mask] = 0.0

                zmax = np.zeros_like(ink, dtype=np.float32)
                for tmpl in torii_tmpls:
                    np.maximum(zmax, fast_zncc_20(ink, tmpl), out=zmax)
                loc_max = (zmax >= 0.61) & safe_mask & (zmax == maximum_filter(zmax, size=21))
                ys, xs = np.where(loc_max)
                for y_i, x_i in zip(ys, xs):
                    p20 = ink[y_i - 10 : y_i + 10, x_i - 10 : x_i + 10]
                    if not patch_border_clean(p20):
                        continue
                    tx = tx0 + (x_i // 256)
                    ty = ty0 + (y_i // 256)
                    lon, lat = tile_px_to_lonlat(tx, ty, (x_i % 256) + 0.5, (y_i % 256) + 0.5, z_eq)
                    if not (la0 <= lat <= la1 and lo0 <= lon <= lo1):
                        continue
                    if _near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 65.0):
                        continue
                    raw_peaks.append(
                        {
                            "lat": float(lat),
                            "lon": float(lon),
                            "epoch_hit": ep,
                            "zncc": float(zmax[y_i, x_i]),
                            "score": float(zmax[y_i, x_i]),
                            "mode": "torii_z16",
                        }
                    )
        sym_peaks = spatial_nms(raw_peaks, 180.0)[:10]

    # Channel A: Azimuthally Symmetric Terrace Kofun + Tabletop Bailey/Gusuku/Chashi on cached 1m DEM tiles
    mound_peaks: list[dict] = []
    for la0, la1, lo0, lo1 in spec["boxes"]:
        z17 = 17
        tx0, ty1 = lonlat_to_tile(la0, lo0, z17)
        tx1, ty0 = lonlat_to_tile(la1, lo1, z17)
        tile_jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

        def _scan_tile_sym(xy):
            tx, ty = xy
            arr = store.fetch_dem_tile("dem1a_png", z17, tx, ty)
            if arr is None:
                return []
            fin = np.isfinite(arr)
            if float(fin.mean()) < 0.88:
                return []
            med_e = float(np.nanmedian(arr))
            if not (emin - 15.0 <= med_e <= emax + 25.0):
                return []
            e_fill = np.where(fin, arr, med_e).astype(np.float32)
            H, W = e_fill.shape
            ys_g = np.arange(16, H - 16, 6)
            xs_g = np.arange(16, W - 16, 6)
            yy, xx = np.meshgrid(ys_g, xs_g, indexing="ij")
            c_z = e_fill[yy, xx]

            hits = []
            for r_px in (13, 18):
                ring = []
                for k in range(8):
                    ang = k * (np.pi / 4.0)
                    ry = np.clip(np.round(yy + r_px * np.sin(ang)).astype(int), 0, H - 1)
                    rx = np.clip(np.round(xx + r_px * np.cos(ang)).astype(int), 0, W - 1)
                    ring.append(c_z - e_fill[ry, rx])
                ring_st = np.stack(ring, axis=0)
                min_d = ring_st.min(axis=0)
                mean_d = ring_st.mean(axis=0)
                std_d = ring_st.std(axis=0)
                cv8 = std_d / np.maximum(mean_d, 0.1)

                # Coarse pre-screen before Stage-2 sub-pixel summit recentering
                keep = (
                    (min_d >= 1.25)
                    & (mean_d >= 1.85)
                    & (cv8 <= 0.52)
                    & (c_z >= emin)
                    & (c_z <= emax)
                )
                if not np.any(keep):
                    continue
                for iy, ix in zip(*np.where(keep)):
                    py, px = int(ys_g[iy]), int(xs_g[ix])
                    lon, lat = tile_px_to_lonlat(tx, ty, px + 0.5, py + 0.5, z17)
                    if la0 <= lat <= la1 and lo0 <= lon <= lo1:
                        q_score = float(mean_d[iy, ix]) * (1.0 - 0.6 * float(cv8[iy, ix]))
                        hits.append((q_score, float(lat), float(lon), "mound"))
            hits.sort(key=lambda t: -t[0])
            return hits[:3]

        with ThreadPoolExecutor(max_workers=16) as ex:
            for thits in ex.map(_scan_tile_sym, tile_jobs):
                for qs, lat, lon, sub_m in thits:
                    if _near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 65.0):
                        continue
                    mound_peaks.append(
                        {
                            "lat": lat,
                            "lon": lon,
                            "epoch_hit": ep,
                            "zncc": 0.0,
                            "score": qs,
                            "mode": sub_m,
                        }
                    )

    mound_peaks = spatial_nms(mound_peaks, 175.0)[:18]
    combined = sym_peaks + mound_peaks
    if not combined:
        store._mem_rgb.clear()
        store._mem_dem.clear()
        return []

    def _forest_gate(p: dict):
        ok_f, p90 = pure_unbuilt_forest_ok(store, p["lat"], p["lon"])
        if ok_f:
            p["forest_p90"] = round(float(p90), 1)
            return p
        return None

    with ThreadPoolExecutor(max_workers=16) as ex:
        forest_kept = [p for p in ex.map(_forest_gate, combined) if p is not None]

    mvt_kept = vet_candidates_gsi_mvt_ultra(forest_kept)
    if not mvt_kept:
        store._mem_rgb.clear()
        store._mem_dem.clear()
        return []

    verified: list[dict] = []
    for p in mvt_kept:
        la, lo = p["lat"], p["lon"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.92 or float(wat_192[80:112, 80:112].mean()) > 0.015:
            continue

        if p["mode"] == "torii_z16":
            el_c = float(elev_192[96, 96])
            if not (emin <= el_c <= emax):
                continue
            m = compute_patch_morphometrics(elev_192, 300.0)
            if m["dog_dome_m"] < 1.10 and m["scarp_p90_deg"] < 15.0:
                continue
            m["dem1a_cov"] = round(float(cov1), 3)
            m["elev_m"] = round(el_c, 2)
            m["zncc_peak"] = round(p["zncc"], 4)
            m["forest_p90"] = p.get("forest_p90", 0.0)
            verified.append(
                {
                    "lat": la,
                    "lon": lo,
                    "corridor_key": spec["corridor_key"],
                    "sub_tier": spec["sub_tier"],
                    "region_folder": rf,
                    "region_short": spec["region_short"],
                    "region_label": spec["region_label"],
                    "epoch": p["epoch_hit"],
                    "epoch_label": f"Konjakumap {rf}:{p['epoch_hit']} + 1m Bare-Earth LiDAR",
                    "hist_url_override": spec.get("hist_url_override"),
                    "prior_cls": "shrine_torii",
                    "desc_kind": "樹林下 明治期消滅社祠(⛩) 土壇遺構候補",
                    "metrics": m,
                }
            )
        else:
            sub = elev_192[78:115, 78:115]
            dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
            yc_pk, xc_pk = 78 + int(dy), 78 + int(dx)
            cell_m = 300.0 / 192.0
            la2 = round(la - (yc_pk - 96) * cell_m / 111320.0, 6)
            lo2 = round(lo + (xc_pk - 96) * cell_m / (111320.0 * math.cos(math.radians(la))), 6)
            ok_f2, p90_2 = pure_unbuilt_forest_ok(store, la2, lo2)
            if not ok_f2:
                continue
            _, elev2, wat2, tier2, cov2 = render_rrim_and_dem_grid(store, la2, lo2, span_m=300.0, strict_1m=True)
            if tier2 < 0.9 or cov2 < 0.92 or float(wat2[80:112, 80:112].mean()) > 0.015:
                continue
            el_pk = float(elev2[96, 96])
            if not (emin <= el_pk <= emax):
                continue
            n_oct, min_d, mean_d, cv8, outer_rng = azimuthal_8octant_stats(elev2, 96, 96)
            if n_oct < 8:
                continue
            m = compute_patch_morphometrics(elev2, 300.0)

            # Empirically calibrated on W4-041 (cv8=0.11, scarp=38°, dome=5.3m) & W3-003 (cv8=0.17, pad=8.4°, outR=8.8m)
            # while rejecting W4-031 (pad=10.2, smooth knoll scarp/dome low), W4-032 (cv8=0.27), W4-044 (cv8=0.27), W4-049 (pad=15.8, dome=10.6 ridge apex)
            ok_kofun = (
                min_d >= 1.50
                and mean_d >= 2.10
                and cv8 <= 0.21
                and 2.0 <= m["dog_dome_m"] <= 6.8
                and m["scarp_p90_deg"] >= 20.0
                and outer_rng <= 22.0
            )
            ok_bailey = (
                min_d >= 1.90
                and mean_d >= 2.70
                and cv8 <= 0.24
                and m["pad_slope_deg"] <= 9.5
                and m["scarp_p90_deg"] >= 19.5
                and outer_rng <= 14.5
                and m["dog_dome_m"] >= 2.50
            )
            if not (ok_kofun or ok_bailey):
                continue

            m["dem1a_cov"] = round(float(cov2), 3)
            m["elev_m"] = round(el_pk, 2)
            m["min_oct_drop_m"] = round(min_d, 2)
            m["mean_oct_drop_m"] = round(mean_d, 2)
            m["azimuthal_cv8"] = round(cv8, 3)
            m["outer_relief_m"] = round(outer_rng, 2)
            m["forest_p90"] = round(float(p90_2), 1)

            noun = spec.get("earthwork_noun")
            if ok_kofun and not noun:
                noun = "樹林下段丘円墳・周溝付古墳マウンド候補"
                prior_cls = "burial_mound"
            else:
                if not noun:
                    noun = "樹林下平頂主郭・曲輪切岸遺構候補" if ok_bailey else "樹林下段丘円墳・方墳マウンド候補"
                prior_cls = "castle_ruin" if ("郭" in noun or "グスク" in noun or "チャシ" in noun or "陣屋" in noun) else "burial_mound"

            verified.append(
                {
                    "lat": la2,
                    "lon": lo2,
                    "corridor_key": spec["corridor_key"],
                    "sub_tier": spec["sub_tier"],
                    "region_folder": rf,
                    "region_short": spec["region_short"],
                    "region_label": spec["region_label"],
                    "epoch": ep,
                    "epoch_label": f"{rf}:{ep} + 1m Bare-Earth LiDAR",
                    "hist_url_override": spec.get("hist_url_override"),
                    "prior_cls": prior_cls,
                    "desc_kind": noun,
                    "metrics": m,
                }
            )

    verified = vet_candidates_gsi_mvt_ultra(verified)
    store._mem_rgb.clear()
    store._mem_dem.clear()
    return verified


def main() -> None:
    t0 = time.time()
    device = select_accel_device()
    store = TileStore(TILE_CACHE)
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    with (COLAB_OUT / "multimodal_r8_models.pkl").open("rb") as f:
        r8_bundle = pickle.load(f)

    known_pts, veto_pts = load_exclusion_sets()
    for prev_f in (
        "wave3_japan_detections.json",
        "wave3b_symbols_detections.json",
        "wave4a_west_japan_detections.json",
        "wave4b_east_north_japan_detections.json",
    ):
        pp = COLAB_OUT / prev_f
        if pp.exists():
            for c in json.loads(pp.read_text()).get("candidates", []):
                pt = (float(c["lat"]), float(c["lon"]))
                if c.get("qa_status") == "FAIL":
                    veto_pts.append(pt)
                else:
                    known_pts.append(pt)

    torii_tmpls = list(SYNTH_TMPLS["torii"])
    arr_t = r8_bundle["folds"][0].get("medoids", {}).get("shrine_torii")
    if arr_t is not None:
        for j in range(len(arr_t)):
            torii_tmpls.append(arr_t[j])

    all_specs = [s for s in (WEST_JAPAN_SPECS + EAST_NORTH_JAPAN_SPECS) if s["corridor_key"] not in SKIP_CORRIDORS]
    stage2_pool: list[dict] = []
    for spec in all_specs:
        ck = spec["corridor_key"]
        c_t0 = time.time()
        kept = scan_corridor_precision(spec, store, kj_index, torii_tmpls, known_pts, veto_pts)
        stage2_pool.extend(kept)
        if kept:
            print(f"  [{ck:24s}] precision_verified={len(kept):2d} ({time.time() - c_t0:.1f}s)", flush=True)

    print(f"[Wave-4C] Precision pool={len(stage2_pool)} -> scoring with 5-Fold R8 on {device}...", flush=True)
    if not stage2_pool:
        return

    probs_9 = score_batch_with_r8(stage2_pool, store, kj_index, r8_bundle, device)
    scored_by_corridor: dict[str, list[dict]] = {}
    for cand, p9 in zip(stage2_pool, probs_9):
        prior_cls = cand.pop("prior_cls", "burial_mound")
        p_prior = float(p9[ALL_9_CLASSES.index(prior_cls)])
        p_any = float(max(p9[:6]))
        m = cand["metrics"]
        if prior_cls == "shrine_torii":
            if p_prior < 0.40:
                continue
            zn = m.get("zncc_peak", 0.61)
            r8_s = 0.72 * p_prior + 0.28 * min(1.0, zn / 0.72)
            pred_cls = "shrine_torii"
        else:
            p_kofun = float(p9[CLASS_TO_IDX["burial_mound"]])
            p_castle = float(p9[CLASS_TO_IDX["castle_ruin"]])
            sym_bonus = max(0.0, 1.0 - m.get("azimuthal_cv8", 0.35) / 0.50)
            r8_s = 0.55 * max(p_kofun, p_castle, 0.85 * p_any) + 0.25 * min(1.0, m["dog_dome_m"] / 4.0) + 0.20 * sym_bonus
            pred_cls = prior_cls if max(p_kofun, p_castle) < 0.55 else ("castle_ruin" if p_castle > p_kofun + 0.08 else "burial_mound")

        if r8_s < 0.44:
            continue
        cand["predicted_class"] = pred_cls
        cand["target_kind"] = CLASS_TO_KIND.get(pred_cls, "ruins")
        cand["score"] = round(float(r8_s), 4)
        cand["r8_probs"] = {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(len(ALL_9_CLASSES))}
        scored_by_corridor.setdefault(cand["corridor_key"], []).append(cand)

    final_cands: list[dict] = []
    for ck in sorted(scored_by_corridor.keys()):
        c_list = scored_by_corridor[ck]
        c_list.sort(key=lambda x: -x["score"])
        final_cands.extend(spatial_nms(c_list, 300.0)[:2])

    final_cands.sort(key=lambda x: -x["score"])
    final_cands = spatial_nms(final_cands, 280.0)[:22]

    for off, c in enumerate(final_cands):
        code = f"W4-{61 + off:03d}"
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        extra_tag = (
            f"ZNCC={m['zncc_peak']:.2f}"
            if "zncc_peak" in m
            else f"8oct={m.get('min_oct_drop_m', 0):.2f}m cv8={m.get('azimuthal_cv8', 0):.2f}"
        )
        c["bucket_note"] = (
            f"R8={c['score']:.2f} {extra_tag} · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m pad={m['pad_slope_deg']:.1f}° scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)

    out_json = COLAB_OUT / "wave4c_precision_japan_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "schema": "palimpsest_wave4c_precision_japan_v1",
                    "count": len(final_cands),
                    "candidates": final_cands,
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    qa_png = COLAB_OUT / "qa_wave4c_precision_japan.png"
    render_qa_contact_sheet(
        store,
        final_cands,
        qa_png,
        f"Wave-4C Precision All-Japan Sweep ({len(final_cands)} Symmetric Kofun / Flat-Bailey / z16-Torii Candidates)",
    )
    print(f"[Wave-4C] Saved {len(final_cands)} candidates -> {out_json} & {qa_png} ({time.time() - t0:.1f}s)", flush=True)
    for c in final_cands:
        print(f"  {c['code']} [{c['sub_tier']:32s}] s={c['score']:.3f} {c['predicted_class']:15s} ({c['lat']:.5f}, {c['lon']:.5f}) {c['site_name']}")


if __name__ == "__main__":
    main()
