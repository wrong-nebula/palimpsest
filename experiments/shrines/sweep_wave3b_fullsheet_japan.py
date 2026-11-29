"""Wave-3B Nationwide Archipelago Sweep (`sweep_wave3b_fullsheet_japan.py`).

Expands Palimpsest across 21 regional corridors from Kagoshima (31.7° N) to Sapporo (43.0° N):
  - Full-sheet copperplate FFT `fast_zncc_20` vanished-symbol scan (`⛩`, `卍`, `⚒`) across all 10 Wave-3A
    corridors (`wakayama`, `omi`, `chukyo`, `okayama`, `matsuyama`, `kanazawa`, `yamagata`, `sendai`,
    `kumamoto`, `sasebo`) PLUS 11 newly opened corridors (`tsu`, `himeji`, `hiroshima`, `takamatsu`,
    `kochi`, `saga`, `kagoshima`, `matsumoto`, `aizu`, `morioka`, `sapporo`).
  - Dual-channel `8/8` closed-octant Kofun tumulus / Sengoku yamajiro bailey (`∴`/`⛫`) discovery across
    all 11 newly opened corridors (`min_drop >= 1.50 m`, `dog_dome_m >= 2.50 m`, `pad_slope_deg <= 16.5°`).
  - Pure-Python GSI `experimental_bvmap` MVT vector veto (`harvest_corridor_modern_gsi`) rejecting extant
    modern shrines/temples/schools (`<= 155 m`), golf courses & quarries (`<= 400 m`), and towers (`<= 95 m`),
    plus strict `1 m` `dem1a_png@z17` Bare-Earth LiDAR (`tier >= 0.9`, `cov1 >= 0.92`, zero `5 m` fallback).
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

import numpy as np
from scipy.ndimage import maximum_filter

from sweep_all_todo_tiers import (
    COLAB_OUT,
    TILE_CACHE,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_r6_multiregion import (
    fast_zncc_20,
    lonlat_to_tile,
    parse_mvt,
    tile_px_to_lonlat,
)
from sweep_wave2_blind import (
    CLASS_TO_KIND,
    WORK_DIR,
    load_exclusion_sets,
    score_batch_with_r8,
    spatial_nms,
)
from sweep_wave3_japan import (
    CORRIDOR_SPECS as W3A_CORRIDOR_SPECS,
    closed_8octant_prominence,
    load_gsi_muni_map,
    pure_unbuilt_forest_ok,
    reverse_geocode_nationwide,
)
from sync_human_votes import haversine_m
from train_multimodal_r5 import (
    CLASS_TO_IDX,
    SYNTH_TMPLS,
    TileStore,
    compute_black_ink_patch,
    render_rrim_and_dem_grid,
)
from train_multimodal_r6 import select_accel_device
from train_multimodal_r8 import ALL_9_CLASSES


NEW_ARCHIPELAGO_SPECS = [
    {
        "corridor_key": "ise_tsu",
        "sub_tier": "Wave3_Ise_JinjaGoshi",
        "region_folder": "tsu",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Mie-W3",
        "region_label": "Mie (Ise–Tsu) 1892 Meiji Jinja-Gōshi Epicenter + 1m-LiDAR Corridor",
        "elev_range": (20.0, 320.0),
        "boxes": [(34.695, 34.77, 136.43, 136.505)],
    },
    {
        "corridor_key": "harima_himeji",
        "sub_tier": "Wave3_Harima_KofunYamajiro",
        "region_folder": "himeji",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Hyogo-W3",
        "region_label": "Hyōgo (Harima Himeji–Kakogawa) Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (22.0, 330.0),
        "boxes": [(34.790, 34.88, 134.65, 134.890)],
    },
    {
        "corridor_key": "aki_hiroshima",
        "sub_tier": "Wave3_Aki_MoriYamajiro",
        "region_folder": "hiroshima",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Hiroshima-W3",
        "region_label": "Hiroshima (Aki–Hatsukaichi–Kure) 1894 Meiji + 1m-LiDAR Corridor",
        "elev_range": (28.0, 420.0),
        "boxes": [
            (34.345, 34.45, 132.28, 132.555),
            (34.235, 34.30, 132.54, 132.625),
        ],
    },
    {
        "corridor_key": "sanuki_takamatsu",
        "sub_tier": "Wave3_Sanuki_IwaseoKofun",
        "region_folder": "takamatsu",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Kagawa-W3",
        "region_label": "Shikoku (Kagawa Sanuki–Ayagawa) 1896 Meiji + 1m-LiDAR Corridor",
        "elev_range": (22.0, 360.0),
        "boxes": [(34.225, 34.35, 133.91, 134.085)],
    },
    {
        "corridor_key": "tosa_kochi",
        "sub_tier": "Wave3_Tosa_Chosokabe",
        "region_folder": "kochi",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Kochi-W3",
        "region_label": "Shikoku (Kōchi Tosa) 1906 Meiji + 1m-LiDAR Corridor",
        "elev_range": (20.0, 320.0),
        "boxes": [(33.540, 33.62, 133.47, 133.605)],
    },
    {
        "corridor_key": "hizen_saga",
        "sub_tier": "Wave3_Hizen_SeburiYoshinogari",
        "region_folder": "saga",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Saga-W3",
        "region_label": "Kyūshū (Saga Seburi–Kiyama Foothills) 1900 Meiji + 1m-LiDAR Corridor",
        "elev_range": (24.0, 360.0),
        "boxes": [(33.298, 33.38, 130.26, 130.515)],
    },
    {
        "corridor_key": "satsuma_kagoshima",
        "sub_tier": "Wave3_Satsuma_AiraHaibutsu",
        "region_folder": "kagoshima",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Kagoshima-W3",
        "region_label": "South Kyūshū (Kagoshima Aira–Kajiki) 1902 Meiji + 1m-LiDAR Corridor",
        "elev_range": (25.0, 360.0),
        "boxes": [(31.705, 31.79, 130.56, 130.675)],
    },
    {
        "corridor_key": "shinano_matsumoto",
        "sub_tier": "Wave3_Shinano_Matsumoto",
        "region_folder": "matsumoto",
        "epoch": "00",
        "alt_epoch": None,
        "region_short": "Nagano-W3",
        "region_label": "Central Alps (Nagano Matsumoto) 1910 Meiji + 1m-LiDAR Corridor",
        "elev_range": (590.0, 960.0),
        "boxes": [(36.205, 36.30, 137.97, 138.045)],
    },
    {
        "corridor_key": "aizu_wakamatsu",
        "sub_tier": "Wave3_Tohoku_Aizu",
        "region_folder": "aizu",
        "epoch": "00",
        "alt_epoch": None,
        "region_short": "Fukushima-W3",
        "region_label": "South Tōhoku (Fukushima Aizu-Wakamatsu) 1908 Meiji + 1m-LiDAR Corridor",
        "elev_range": (225.0, 520.0),
        "boxes": [(37.455, 37.53, 139.94, 140.015)],
    },
    {
        "corridor_key": "nanbu_morioka",
        "sub_tier": "Wave3_Tohoku_Morioka",
        "region_folder": "morioka",
        "epoch": "00",
        "alt_epoch": None,
        "region_short": "Iwate-W3",
        "region_label": "North Tōhoku (Iwate Morioka) 1911 Meiji + 1m-LiDAR Corridor",
        "elev_range": (135.0, 420.0),
        "boxes": [(39.685, 39.77, 141.09, 141.195)],
    },
    {
        "corridor_key": "hokkaido_sapporo",
        "sub_tier": "Wave3_Hokkaido_Sapporo",
        "region_folder": "sapporo",
        "epoch": "00",
        "alt_epoch": None,
        "region_short": "Hokkaido-W3",
        "region_label": "Hokkaidō (Sapporo Moiwa–Maruyama Foothills) 1916 Taishō + 1m-LiDAR Corridor",
        "elev_range": (45.0, 360.0),
        "boxes": [(43.005, 43.07, 141.25, 141.335)],
    },
]


def _near_any(lat: float, lon: float, pts: list[tuple[float, float]], rad_m: float) -> bool:
    d_lat = rad_m / 110000.0
    d_lon = rad_m / 84000.0
    for pla, plo in pts:
        if abs(lat - pla) <= d_lat and abs(lon - plo) <= d_lon:
            if haversine_m(lat, lon, pla, plo) <= rad_m:
                return True
    return False


def _vet_candidates_gsi_mvt_inmem(cands: list[dict]) -> list[dict]:
    """Fetch only the 3x3 z=16 GSI MVT tiles around surviving forest+1m-LiDAR candidates in memory."""
    if not cands:
        return []
    import urllib.request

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

    def _fetch_one(xy: tuple[int, int]):
        tx, ty = xy
        url = f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/{z}/{tx}/{ty}.pbf"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestW3/1.0"})
            with urllib.request.urlopen(req, timeout=7) as r:
                if r.status == 200:
                    return tx, ty, parse_mvt(r.read(), {"symbol", "label", "structurel"})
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
                elif ft in (8105, 4201, 6313, 6314):
                    bad_infra.append((lat, lon))
            for f in layers.get("label", []):
                fx, fy = f["pts"][0]
                if not (-0.05 <= fx <= 1.05 and -0.05 <= fy <= 1.05):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ctg = f["props"].get("annoCtg")
                knj = str(f["props"].get("knj", ""))
                if ctg in (661, 662, 885) or any(
                    w in knj for w in ("神社", "神宮", "八幡宮", "天満宮", "稲荷", "寺", "観音", "薬師", "不動", "大師", "小学校", "中学校", "高校")
                ):
                    extant_sacred.append((lat, lon))
                if any(w in knj for w in ("ゴルフ", "カントリー", "採石", "鉱山", "変電所", "浄水場")):
                    bad_landuse.append((lat, lon))
            for f in layers.get("structurel", []):
                if f["props"].get("ftCode") == 4201 and f["pts"]:
                    fx = sum(p[0] for p in f["pts"]) / len(f["pts"])
                    fy = sum(p[1] for p in f["pts"]) / len(f["pts"])
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    bad_infra.append((lat, lon))

    kept = []
    for c in cands:
        la, lo = c["lat"], c["lon"]
        if _near_any(la, lo, extant_sacred, 160.0):
            continue
        if _near_any(la, lo, bad_landuse, 420.0):
            continue
        if _near_any(la, lo, bad_infra, 95.0):
            continue
        kept.append(c)
    return kept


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
    w3a_path = COLAB_OUT / "wave3_japan_detections.json"
    if w3a_path.exists():
        for c in json.loads(w3a_path.read_text()).get("candidates", []):
            known_pts.append((float(c["lat"]), float(c["lon"])))

    scan_banks: dict[str, list[np.ndarray]] = {
        "shrine_torii": list(SYNTH_TMPLS["torii"]),
        "temple_manji": list(SYNTH_TMPLS["manji"]) + list(SYNTH_TMPLS["manji_mirror"]),
        "mine_quarry": list(SYNTH_TMPLS["mine"]),
    }
    med0 = r8_bundle["folds"][0].get("medoids", {})
    for cls_k in ("shrine_torii", "temple_manji", "mine_quarry"):
        arr = med0.get(cls_k)
        if arr is not None:
            for j in range(len(arr)):
                scan_banks[cls_k].append(arr[j])

    all_specs = [(s, False) for s in W3A_CORRIDOR_SPECS] + [(s, True) for s in NEW_ARCHIPELAGO_SPECS]
    stage2_pool: list[dict] = []
    ckpt_file = WORK_DIR / "wave3b_corridor_ckpt.json"
    ckpt_map: dict[str, list[dict]] = json.loads(ckpt_file.read_text()) if ckpt_file.exists() else {}

    def _sheet_boxes(rf_k: str, ep_k: str) -> list[tuple[float, float, float, float]]:
        for e in kj_index.get(rf_k, []):
            if e["ep"] == ep_k:
                return [(float(sh[1]), float(sh[2]), float(sh[3]), float(sh[4])) for sh in e.get("sheets", [])]
        return []

    def _tile_hits_sheets(tx: int, ty: int, z: int, sboxes: list[tuple[float, float, float, float]]) -> bool:
        if not sboxes:
            return True
        lo_w, la_n = tile_px_to_lonlat(tx, ty, 0.0, 0.0, z)
        lo_e, la_s = tile_px_to_lonlat(tx, ty, 256.0, 256.0, z)
        return any(not (la_n < s0 or la_s > s1 or lo_e < w0 or lo_w > w1) for s0, s1, w0, w1 in sboxes)

    for spec, scan_mounds_too in all_specs:
        ck = spec["corridor_key"]
        if ck in ckpt_map:
            stage2_pool.extend(ckpt_map[ck])
            print(f"  [{ck:20s}] loaded {len(ckpt_map[ck]):2d} cached stage-2 candidates", flush=True)
            continue
        rf = spec["region_folder"]
        emin, emax = spec["elev_range"]
        ep_pri = spec["epoch"]
        ep_alt = spec.get("alt_epoch")
        sb_pri = _sheet_boxes(rf, ep_pri)
        sb_alt = _sheet_boxes(rf, ep_alt) if ep_alt else []

        raw_peaks: list[dict] = []
        for la0, la1, lo0, lo1 in spec["boxes"]:
            z = 16
            tx0, ty1 = lonlat_to_tile(la0, lo0, z)
            tx1, ty0 = lonlat_to_tile(la1, lo1, z)
            h_px = (ty1 - ty0 + 1) * 256
            w_px = (tx1 - tx0 + 1) * 256
            all_xy = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
            pri_jobs = [xy for xy in all_xy if _tile_hits_sheets(xy[0], xy[1], z, sb_pri)]
            pri_set = set(pri_jobs)
            if ep_alt and ck == "kyushu_saga_sasebo":
                alt_jobs = [xy for xy in all_xy if _tile_hits_sheets(xy[0], xy[1], z, sb_alt)]
            elif ep_alt:
                alt_jobs = [xy for xy in all_xy if xy not in pri_set and _tile_hits_sheets(xy[0], xy[1], z, sb_alt)]
            else:
                alt_jobs = []

            for ep, jobs in ((ep_pri, pri_jobs), (ep_alt, alt_jobs)):
                if not ep or not jobs:
                    continue
                mos = np.full((h_px, w_px, 3), 242, dtype=np.uint8)
                valid_mask = np.zeros((h_px, w_px), dtype=bool)

                def _fetch_t(xy, rf=rf, ep=ep):
                    tx, ty = xy
                    url = f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{tx}/{(1 << z) - ty - 1}.png"
                    arr, ok = store.fetch_rgb_tile(url)
                    return tx, ty, arr, ok

                with ThreadPoolExecutor(max_workers=8) as ex:
                    for tx, ty, arr, ok in ex.map(_fetch_t, jobs):
                        if ok and float(arr.std()) > 4.0 and float(arr.mean()) < 248.0:
                            ys0, ys1 = (ty - ty0) * 256, (ty - ty0 + 1) * 256
                            xs0, xs1 = (tx - tx0) * 256, (tx - tx0 + 1) * 256
                            mos[ys0:ys1, xs0:xs1] = arr
                            valid_mask[ys0:ys1, xs0:xs1] = True

                if not valid_mask.any():
                    continue
                ink = compute_black_ink_patch(mos)
                for cls_k, tmpls in scan_banks.items():
                    best_resp = np.full((h_px, w_px), -1.0, dtype=np.float32)
                    for tk in tmpls:
                        best_resp = np.maximum(best_resp, fast_zncc_20(ink, tk))
                    mx = maximum_filter(best_resp, size=17)
                    mask = (best_resp == mx) & (best_resp >= 0.43) & valid_mask
                    ys, xs = np.where(mask)
                    scores = best_resp[ys, xs]
                    order = np.argsort(-scores)[:160]
                    for idx_p in order:
                        py, px = int(ys[idx_p]), int(xs[idx_p])
                        if py < 34 or py >= h_px - 34 or px < 34 or px >= w_px - 34:
                            continue
                        ctr_ink = float((ink[py - 8 : py + 8, px - 8 : px + 8] > 0.25).mean())
                        ring_ink = float((ink[py - 22 : py + 22, px - 22 : px + 22] > 0.25).mean())
                        if ctr_ink < 0.08 or ring_ink > 0.23 or (ctr_ink - 0.80 * ring_ink) < 0.036:
                            continue
                        lon, lat = tile_px_to_lonlat(tx0, ty0, float(px), float(py), z)
                        if not (la0 <= lat <= la1 and lo0 <= lon <= lo1):
                            continue
                        if _near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 65.0):
                            continue
                        raw_peaks.append(
                            {
                                "lat": round(float(lat), 6),
                                "lon": round(float(lon), 6),
                                "epoch": ep,
                                "score": float(scores[idx_p]),
                            }
                        )

        dedup_peaks = spatial_nms(raw_peaks, 165.0)[:90]

        def _vet_peak(pk: dict, spec=spec, rf=rf, emin=emin, emax=emax):
            la, lo = pk["lat"], pk["lon"]
            ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
            if not ok_f:
                return None
            _, elev, wat, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
            if tier < 0.9 or cov1 < 0.92 or float(wat[80:112, 80:112].mean()) > 0.015:
                return None
            el_c = float(elev[96, 96])
            if not (emin <= el_c <= emax):
                return None
            m = compute_patch_morphometrics(elev, 300.0)
            if m["scarp_p90_deg"] < 13.0 and m["dog_dome_m"] < 1.05:
                return None
            m["dem1a_cov"] = round(float(cov1), 3)
            m["elev_m"] = round(el_c, 2)
            m["zncc_peak"] = round(pk["score"], 4)
            m["forest_p90"] = round(p90, 1)
            return {
                "lat": la,
                "lon": lo,
                "corridor_key": spec["corridor_key"],
                "sub_tier": spec["sub_tier"],
                "region_folder": rf,
                "epoch": pk["epoch"],
                "region_short": spec["region_short"],
                "region_label": spec["region_label"],
                "hist_url_override": None,
                "cand_type": "vanished_sym",
                "metrics": m,
            }

        kept_syms = []
        with ThreadPoolExecutor(max_workers=20) as ex:
            for r in ex.map(_vet_peak, dedup_peaks):
                if r is not None:
                    kept_syms.append(r)

        kept_mounds = []
        if scan_mounds_too:
            grid_pts: list[tuple[float, float]] = []
            for la0, la1, lo0, lo1 in spec["boxes"]:
                d_la = 420.0 / 111320.0
                d_lo = 420.0 / (111320.0 * math.cos(math.radians(0.5 * (la0 + la1))))
                la = la0
                while la <= la1 + 1e-9:
                    lo = lo0
                    while lo <= lo1 + 1e-9:
                        if not _near_any(la, lo, known_pts, 95.0) and not _near_any(la, lo, veto_pts, 65.0):
                            grid_pts.append((round(la, 6), round(lo, 6)))
                        lo += d_lo
                    la += d_la

            def _screen_mound(pt: tuple[float, float], spec=spec, rf=rf, emin=emin, emax=emax):
                la, lo = pt
                ok_f0, _ = pure_unbuilt_forest_ok(store, la, lo)
                if not ok_f0:
                    return None
                _, elev, wat, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
                if tier < 0.9 or cov1 < 0.92 or float(wat[76:116, 76:116].mean()) > 0.015:
                    return None
                sub = elev[72:121, 72:121]
                dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
                yc_pk, xc_pk = 72 + int(dy), 72 + int(dx)
                el_pk = float(elev[yc_pk, xc_pk])
                if not (emin <= el_pk <= emax):
                    return None
                n_oct0, min_drop0, _ = closed_8octant_prominence(elev, yc_pk, xc_pk)
                if n_oct0 < 8 or min_drop0 < 1.45:
                    return None
                cell_m = 300.0 / 192.0
                la2 = round(la - (yc_pk - 96) * cell_m / 111320.0, 6)
                lo2 = round(lo + (xc_pk - 96) * cell_m / (111320.0 * math.cos(math.radians(la))), 6)
                ok_f2, p90_2 = pure_unbuilt_forest_ok(store, la2, lo2)
                if not ok_f2:
                    return None
                _, elev2, wat2, tier2, cov2 = render_rrim_and_dem_grid(store, la2, lo2, span_m=300.0, strict_1m=True)
                if tier2 < 0.9 or cov2 < 0.92 or float(wat2[80:112, 80:112].mean()) > 0.015:
                    return None
                n_oct, min_drop, _ = closed_8octant_prominence(elev2, 96, 96)
                if n_oct < 8 or min_drop < 1.55:
                    return None
                m = compute_patch_morphometrics(elev2, 300.0)
                # Reject sharp natural erosion spines (`pad_slope_deg > 16.5°`)
                if m["dog_dome_m"] < 2.55 or m["pad_slope_deg"] > 16.5:
                    return None
                m["dem1a_cov"] = round(float(cov2), 3)
                m["elev_m"] = round(float(elev2[96, 96]), 2)
                m["min_oct_drop_m"] = round(min_drop, 2)
                m["forest_p90"] = round(p90_2, 1)
                return {
                    "lat": la2,
                    "lon": lo2,
                    "corridor_key": spec["corridor_key"],
                    "sub_tier": spec["sub_tier"],
                    "region_folder": rf,
                    "epoch": spec["epoch"],
                    "region_short": spec["region_short"],
                    "region_label": spec["region_label"],
                    "hist_url_override": None,
                    "cand_type": "closed_mound",
                    "score": float(min_drop) + 0.35 * float(m["dog_dome_m"]),
                    "metrics": m,
                }

            raw_m = []
            with ThreadPoolExecutor(max_workers=20) as ex:
                for r in ex.map(_screen_mound, grid_pts):
                    if r is not None:
                        raw_m.append(r)
            kept_mounds = spatial_nms(raw_m, 220.0)[:12]

        kept_syms = _vet_candidates_gsi_mvt_inmem(kept_syms)
        kept_mounds = _vet_candidates_gsi_mvt_inmem(kept_mounds)
        print(
            f"  [{ck:20s}] syms={len(kept_syms):2d} (from {len(raw_peaks):4d} ZNCC) | 8/8 mounds={len(kept_mounds):2d}",
            flush=True,
        )
        stage2_pool.extend(kept_syms)
        stage2_pool.extend(kept_mounds)
        ckpt_map[ck] = sanitize(kept_syms + kept_mounds)
        ckpt_file.write_text(json.dumps(ckpt_map, ensure_ascii=False))
        store._mem_rgb.clear()
        store._mem_dem.clear()

    print(
        f"[Wave-3B Nationwide] Scoring {len(stage2_pool)} candidates across 21 corridors with 5-Fold R8 Ensemble on {device}...",
        flush=True,
    )
    probs_9 = score_batch_with_r8(stage2_pool, store, kj_index, r8_bundle, device=device)

    scored_by_corridor: dict[str, list[dict]] = {}
    for item, p9 in zip(stage2_pool, probs_9):
        m = item["metrics"]
        p_torii = float(p9[CLASS_TO_IDX["shrine_torii"]])
        p_manji = float(p9[CLASS_TO_IDX["temple_manji"]])
        p_mine = float(p9[CLASS_TO_IDX["mine_quarry"]])
        p_castle = float(p9[CLASS_TO_IDX["castle_ruin"]])
        p_mound = float(p9[CLASS_TO_IDX["burial_mound"]])
        ep_lbl = "明治地形図" if item["epoch"] == "2man" else "大正・昭和戦前図"

        if item["cand_type"] == "vanished_sym":
            best = max(
                (p_torii, "shrine_torii", f"{ep_lbl} 消滅古社・合祀廃社(⛩)遺構候補"),
                (p_manji, "temple_manji", f"{ep_lbl} 消滅山寺・堂宇(卍)遺構候補"),
                (p_mine, "mine_quarry", f"{ep_lbl} 樹林残存 戦前坑口(⚒)遺構候補"),
            )
            if best[0] < 0.42:
                continue
            pred_cls, desc_kind = best[1], best[2]
            sc = 0.82 * best[0] + 0.18 * min(1.0, m["scarp_p90_deg"] / 30.0)
        else:
            best_mc = max(p_mound, p_castle)
            if best_mc < 0.44:
                continue
            if p_castle >= p_mound and m["scarp_p90_deg"] >= 20.0:
                pred_cls = "castle_ruin"
                desc_kind = "樹林下 8方位閉合 山城主郭・土塁曲輪(⛫)候補"
            else:
                pred_cls = "burial_mound"
                desc_kind = "樹林下 8方位完全閉合 古墳円墳・塚マウンド(∴)候補"
            sc = (
                0.55 * best_mc
                + 0.25 * min(1.0, m.get("min_oct_drop_m", 1.6) / 3.5)
                + 0.20 * min(1.0, m["dog_dome_m"] / 5.0)
            )

        scored_by_corridor.setdefault(item["corridor_key"], []).append(
            {
                **item,
                "score": round(float(sc), 4),
                "predicted_class": pred_cls,
                "target_kind": CLASS_TO_KIND[pred_cls],
                "desc_kind": desc_kind,
                "r8_probs": {ALL_9_CLASSES[i]: round(float(p9[i]), 4) for i in range(9)},
            }
        )

    final_cands: list[dict] = []
    for spec, _ in all_specs:
        ck = spec["corridor_key"]
        c_list = scored_by_corridor.get(ck, [])
        if c_list:
            final_cands.extend(spatial_nms(c_list, 300.0)[:2])

    final_cands = spatial_nms(final_cands, 280.0)[:32]
    start_idx = 17
    for off, c in enumerate(final_cands):
        code = f"W3-{start_idx + off:03d}"
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        extra_tag = f"ZNCC={m['zncc_peak']:.2f}" if "zncc_peak" in m else f"8octDrop={m.get('min_oct_drop_m', 0):.2f}m"
        c["bucket_note"] = (
            f"R8={c['score']:.2f} {extra_tag} · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)

    out_json = COLAB_OUT / "wave3b_symbols_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "schema": "palimpsest_wave3b_archipelago_v1",
                    "count": len(final_cands),
                    "candidates": final_cands,
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )

    qa_paths = []
    for bi in range(0, len(final_cands), 12):
        batch = final_cands[bi : bi + 12]
        p_idx = bi // 12 + 1
        qa_png = COLAB_OUT / f"wave3b_symbols_qa_part{p_idx}.png"
        render_qa_contact_sheet(
            store,
            batch,
            qa_png,
            f"Wave-3B Archipelago Sweep (Part {p_idx}): [1. Meiji/Taishō Map | 2. Modern GSI | 3. 1m LiDAR RRIM | 4. Ortho]",
        )
        qa_paths.append(str(qa_png))

    print(
        f"[Wave-3B Complete] Saved {len(final_cands)} candidates across {len(scored_by_corridor)} corridors in {time.time() - t0:.1f}s -> {qa_paths}",
        flush=True,
    )


if __name__ == "__main__":
    main()
