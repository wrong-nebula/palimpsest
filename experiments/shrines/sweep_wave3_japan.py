"""Wave-3 Nationwide Archipelagic Blind R8 Discovery Sweep (`sweep_wave3_japan.py`).

Expands Palimpsest's sub-canopy discovery footprint across 8 newly opened regional corridors
spanning Tōhoku, Hokuriku, Chūkyō, Ōmi/Kansai, Wakayama (Kii), Ancient Kibi (Okayama),
Shikoku (Matsuyama), and Central/West Kyūshū (Kumamoto, Saga, Sasebo), combining:
  - Authentic Meiji 1:20,000 (`2man`, 1888–1909) & Taishō (`00`, 1914–1928) `z=16` surveys
  - Strict `1 m` Bare-Earth LiDAR Red-Relief (`dem1a_png@z17`, `tier >= 0.9`, `cov1 >= 0.92`, zero `5 m` fallback)
  - 5-Fold Round-8 (`R8`) 9-Class Modality-Aware Ensemble (`multimodal_r8_models.pkl`)

Enforces all hard invariants:
  - Never touches `confirmed_human_dataset.json` (100% human-voted).
  - Zero overlap (`> 95 m`) with existing catalog / human ground truth / R8 bank positives, and `<= 65 m` veto on negatives.
  - Strict unbuilt mature forest canopy (`seamlessphoto@z16` ExG + glare filter) and zero modern GSI `std@z16` symbols/buildings/roads.
  - `math.isfinite` + `allow_nan=False` JSON serialization.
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
from pathlib import Path
import pickle
import re
import time
import urllib.request

import numpy as np

from sweep_all_todo_tiers import (
    COLAB_OUT,
    TILE_CACHE,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_wave2_blind import (
    CLASS_TO_KIND,
    WORK_DIR,
    load_exclusion_sets,
    score_batch_with_r8,
    spatial_nms,
)
from sync_human_votes import haversine_m
from train_multimodal_r5 import CLASS_TO_IDX, TileStore, render_rrim_and_dem_grid
from train_multimodal_r6 import select_accel_device
from train_multimodal_r8 import ALL_9_CLASSES

YY192, XX192 = np.ogrid[:192, :192]

CORRIDOR_SPECS = [
    {
        "corridor_key": "wakayama_kii",
        "sub_tier": "Wave3_Wakayama_JinjaGoshi",
        "region_folder": "wakayama",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Wakayama-W3",
        "region_label": "Wakayama Negoro–Kokawa Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (25.0, 340.0),
        "boxes": [
            (34.235, 34.33, 135.31, 135.475),
        ],
    },
    {
        "corridor_key": "omi_biwa",
        "sub_tier": "Wave3_Omi_SengokuKofun",
        "region_folder": "omi",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Omi-W3",
        "region_label": "Shiga (Ōmi) Minakuchi–Hikone Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (95.0, 380.0),
        "boxes": [
            (34.960, 35.05, 136.12, 136.195),
            (35.205, 35.27, 136.22, 136.292),
        ],
    },
    {
        "corridor_key": "chukyo_mino_ise",
        "sub_tier": "Wave3_Chukyo_MinoYoro",
        "region_folder": "chukyo",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Chukyo-W3",
        "region_label": "Mino–Ise (Gifu Kinkazan & Yōrō–Inabe) Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (28.0, 340.0),
        "boxes": [
            (35.145, 35.28, 136.51, 136.582),
            (35.415, 35.47, 136.75, 136.835),
        ],
    },
    {
        "corridor_key": "okayama_kibi",
        "sub_tier": "Wave3_Okayama_AncientKibi",
        "region_folder": "okayama",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Okayama-W3",
        "region_label": "Okayama Ancient Kibi (吉備) Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (18.0, 290.0),
        "boxes": [
            (34.672, 34.73, 133.91, 134.082),
        ],
    },
    {
        "corridor_key": "shikoku_matsuyama",
        "sub_tier": "Wave3_Shikoku_IyoMatsuyama",
        "region_folder": "matsuyama",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Ehime-W3",
        "region_label": "Shikoku (Ehime) Iyo–Matsuyama Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (25.0, 320.0),
        "boxes": [
            (33.752, 33.86, 132.81, 132.960),
        ],
    },
    {
        "corridor_key": "hokuriku_kanazawa",
        "sub_tier": "Wave3_Hokuriku_Kaga",
        "region_folder": "kanazawa",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Ishikawa-W3",
        "region_label": "Hokuriku (Ishikawa) Kanazawa–Kurikara Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (22.0, 330.0),
        "boxes": [
            (36.495, 36.69, 136.66, 136.785),
        ],
    },
    {
        "corridor_key": "tohoku_dewa_mutsu",
        "sub_tier": "Wave3_Tohoku_Yamagata",
        "region_folder": "yamagata",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Yamagata-W3",
        "region_label": "Tōhoku (Yamagata) Yamadera–Yamanobe Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (45.0, 420.0),
        "boxes": [
            (38.220, 38.34, 140.24, 140.455),
        ],
    },
    {
        "corridor_key": "tohoku_sendai",
        "sub_tier": "Wave3_Tohoku_SendaiMatsushima",
        "region_folder": "sendai",
        "epoch": "00",
        "alt_epoch": None,
        "region_short": "Miyagi-W3",
        "region_label": "Tōhoku (Miyagi) Aobayama–Tomiya–Matsushima 1928 Taishō + 1m-LiDAR Corridor",
        "elev_range": (18.0, 260.0),
        "boxes": [
            (38.235, 38.28, 140.81, 140.868),
            (38.342, 38.41, 140.88, 141.075),
        ],
    },
    {
        "corridor_key": "kyushu_kumamoto",
        "sub_tier": "Wave3_Kyushu_HigoKumamoto",
        "region_folder": "kumamoto",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Kumamoto-W3",
        "region_label": "Central Kyūshū (Kumamoto) Kinpō–Ueki–Kiyama Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (25.0, 340.0),
        "boxes": [
            (32.798, 32.87, 130.62, 130.702),
            (32.868, 32.93, 130.68, 130.795),
            (32.740, 32.80, 130.76, 130.848),
        ],
    },
    {
        "corridor_key": "kyushu_saga_sasebo",
        "sub_tier": "Wave3_Kyushu_HizenHokusho",
        "region_folder": "sasebo",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Nagasaki-W3",
        "region_label": "West Kyūshū (Nagasaki Hokushō Coal Field) Meiji/Taishō + 1m-LiDAR Corridor",
        "elev_range": (30.0, 380.0),
        "boxes": [
            (33.195, 33.27, 129.62, 129.780),
        ],
    },
]


def load_gsi_muni_map() -> dict[str, str]:
    cache_file = WORK_DIR / "gsi_muni_map.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    muni_map: dict[str, str] = {}
    try:
        with urllib.request.urlopen("https://maps.gsi.go.jp/js/muni.js", timeout=8) as r:
            txt = r.read().decode("utf-8")
        for code_raw, payload in re.findall(r'GSI\.MUNI_ARRAY\["(\d+)"\]\s*=\s*\'([^\']+)\'', txt):
            parts = payload.split(",")
            if len(parts) >= 4:
                pref = parts[1].strip()
                city = parts[3].replace("　", "").strip()
                c5 = code_raw.zfill(5)
                muni_map[c5] = f"{pref}{city}"
                muni_map[code_raw] = f"{pref}{city}"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(muni_map, ensure_ascii=False))
    except Exception:
        pass
    return muni_map


def reverse_geocode_nationwide(lat: float, lon: float, muni_map: dict[str, str], cache: dict) -> str:
    key = (int(round(lat * 250)), int(round(lon * 250)))
    if key in cache:
        return cache[key]
    try:
        url = f"https://mreversegeocoder.gsi.go.jp/reverse-geocoder/LonLatToAddress?lat={lat:.6f}&lon={lon:.6f}"
        with urllib.request.urlopen(url, timeout=4) as r:
            res = json.loads(r.read().decode("utf-8")).get("results", {})
        muni = str(res.get("muniCd", "")).zfill(5)
        oaza = str(res.get("lv01Nm", "")).replace("−", "").strip()
        prefix = muni_map.get(muni) or muni_map.get(muni.lstrip("0"), "")
        out = f"{prefix}{oaza}".strip() or "山林遺構"
        cache[key] = out
        return out
    except Exception:
        return "山林遺構"


def closed_8octant_prominence(elev: np.ndarray, yc: int = 96, xc: int = 96) -> tuple[int, float, float]:
    rr = np.hypot(YY192 - yc, XX192 - xc) * (300.0 / 192.0)
    ang = (np.degrees(np.arctan2(YY192 - yc, XX192 - xc)) + 360.0) % 360.0
    zc = float(elev[max(0, yc - 2) : min(192, yc + 3), max(0, xc - 2) : min(192, xc + 3)].max())
    drops = []
    for k in range(8):
        msk = (rr >= 20.0) & (rr <= 48.0) & (ang >= k * 45.0) & (ang < (k + 1) * 45.0)
        drops.append(zc - float(np.median(elev[msk])))
    n_pos = sum(1 for d in drops if d >= 1.25)
    return n_pos, float(min(drops)), float(np.median(drops))


def pure_unbuilt_forest_ok(store: TileStore, lat: float, lon: float) -> tuple[bool, float]:
    ort = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
        lat,
        lon,
        z=16,
        size=64,
    )
    mod = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png",
        lat,
        lon,
        z=16,
        size=64,
    )
    box = ort[18:46, 18:46].astype(np.float32)
    gray = box.mean(axis=2)
    br = float(gray.mean())
    p90 = float(np.percentile(gray, 90))
    r_o, g_o, b_o = box[:, :, 0], box[:, :, 1], box[:, :, 2]
    exg = float(np.mean((2.0 * g_o - r_o - b_o) / (2.0 * g_o + r_o + b_o + 1.0)))
    manmade_glare = float(np.mean((r_o > 168.0) & (b_o > 154.0)))

    wr, wb = ort[10:54, 10:54, 0].astype(np.float32), ort[10:54, 10:54, 2].astype(np.float32)
    wide_glare = float(np.mean((wr > 176.0) & (wb > 164.0)))

    mb = mod[18:46, 18:46].astype(np.float32)
    r, g, b = mb[:, :, 0], mb[:, :, 1], mb[:, :, 2]
    blk_ink = float(np.mean((r < 85.0) & (g < 85.0) & (b < 85.0)))
    vivid_road = float(np.mean((r > 232.0) & (g < 192.0) & (b < 110.0)))
    pink_urban = float(np.mean((r > 235.0) & (g < 215.0) & (b > 210.0)))
    blue_water = float(np.mean((b > r + 22.0) & (b > 170.0)))

    veg_ok = (exg >= 0.010) or (lat >= 37.2 and exg >= -0.012 and br <= 118.0 and float(r_o.mean()) < 122.0)
    ok = (
        (22.0 <= br <= 132.0)
        and (p90 <= 146.0)
        and veg_ok
        and (manmade_glare <= 0.014)
        and (wide_glare <= 0.038)
        and (blk_ink <= 0.018)
        and (vivid_road <= 0.024)
        and (pink_urban <= 0.018)
        and (blue_water <= 0.015)
    )
    return ok, p90


def main() -> None:
    t0 = time.time()
    device = select_accel_device()
    TILE_CACHE.mkdir(parents=True, exist_ok=True)
    store = TileStore(TILE_CACHE)
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    with (COLAB_OUT / "multimodal_r8_models.pkl").open("rb") as f:
        r8_bundle = pickle.load(f)

    known_pts, veto_pts = load_exclusion_sets()

    tasks_by_corridor: list[tuple[dict, list[tuple[float, float]]]] = []
    total_nodes = 0
    for spec in CORRIDOR_SPECS:
        pts = []
        for la0, la1, lo0, lo1 in spec["boxes"]:
            for la in np.arange(la0, la1, 0.0052):
                for lo in np.arange(lo0, lo1, 0.0060):
                    pts.append((round(float(la), 6), round(float(lo), 6)))
        tasks_by_corridor.append((spec, pts))
        total_nodes += len(pts)

    print(f"[Wave-3 Nationwide] Screening {total_nodes} blind grid nodes across {len(CORRIDOR_SPECS)} corridors...", flush=True)

    def _make_screener(spec: dict):
        rf = spec["region_folder"]
        ep_main = spec["epoch"]
        ep_alt = spec.get("alt_epoch")
        ep_list = [ep_main] + ([ep_alt] if ep_alt else [])
        emin, emax = spec["elev_range"]

        def _kj_fn(ep_use: str):
            return lambda z, x, y, rf=rf, ep_use=ep_use: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep_use}/{z}/{x}/{(1 << z) - y - 1}.png"

        def _neutral_black_mask(rgb: np.ndarray) -> np.ndarray:
            r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
            return (r < 92.0) & (g < 92.0) & (b < 92.0) & (np.abs(r - b) < 26.0)

        def _screen_pt(pt: tuple[float, float]):
            la, lo = pt
            if any(haversine_m(la, lo, kla, klo) <= 95.0 for kla, klo in known_pts):
                return None
            if any(haversine_m(la, lo, vla, vlo) <= 65.0 for vla, vlo in veto_pts):
                return None

            ok_f0, p90_0 = pure_unbuilt_forest_ok(store, la, lo)
            if not ok_f0:
                return None

            kj_u_main = _kj_fn(ep_main)
            g64_main = store.crop_xyz_rgb(kj_u_main, la, lo, z=16, size=64).astype(np.float32)
            has_main_sheet = not (g64_main.mean() > 248.0 or g64_main.std() < 3.0)

            out_hits = []

            # Channel A: Vanished Meiji (`2man`) or Taishō (`00`) cartographic symbol (`⛩` / `卍` / `⚒`) under modern forest
            for ep_try in ep_list:
                kj_u = kj_u_main if ep_try == ep_main else _kj_fn(ep_try)
                g64 = g64_main if ep_try == ep_main else store.crop_xyz_rgb(kj_u, la, lo, z=16, size=64).astype(np.float32)
                if g64.mean() > 248.0 or g64.std() < 3.0:
                    continue
                ink_mask = _neutral_black_mask(g64[16:48, 16:48])
                ink_frac = float(ink_mask.mean())
                if 0.038 <= ink_frac <= 0.21:
                    ys, xs = np.where(ink_mask)
                    if len(ys) >= 13:
                        dy_px = float(np.median(ys)) - 16.0
                        dx_px = float(np.median(xs)) - 16.0
                        mpp = 156543.03 * math.cos(math.radians(la)) / (2 ** 16)
                        la_s = round(la - dy_px * mpp / 111320.0, 6)
                        lo_s = round(lo + dx_px * mpp / (111320.0 * math.cos(math.radians(la))), 6)
                        ok_fs, p90_s = pure_unbuilt_forest_ok(store, la_s, lo_s)
                        if ok_fs:
                            g_re = _neutral_black_mask(store.crop_xyz_rgb(kj_u, la_s, lo_s, z=16, size=64).astype(np.float32))
                            ctr_ink = float(g_re[24:40, 24:40].mean())
                            ring_ink = float(g_re[10:54, 10:54].mean())
                            compact = ctr_ink - 0.74 * ring_ink
                            if ctr_ink >= 0.088 and compact >= 0.038:
                                _, elev_s, wat_s, tier_s, cov_s = render_rrim_and_dem_grid(store, la_s, lo_s, span_m=300.0, strict_1m=True)
                                if tier_s >= 0.9 and cov_s >= 0.92 and float(wat_s[80:112, 80:112].mean()) <= 0.015:
                                    el_c = float(elev_s[96, 96])
                                    if emin <= el_c <= emax:
                                        m = compute_patch_morphometrics(elev_s, 300.0)
                                        if m["scarp_p90_deg"] >= 14.0 or m["dog_dome_m"] >= 1.15:
                                            m["dem1a_cov"] = round(float(cov_s), 3)
                                            m["elev_m"] = round(el_c, 2)
                                            m["glyph_compact"] = round(compact, 4)
                                            m["forest_p90"] = round(p90_s, 1)
                                            out_hits.append(
                                                {
                                                    "lat": la_s,
                                                    "lon": lo_s,
                                                    "corridor_key": spec["corridor_key"],
                                                    "sub_tier": spec["sub_tier"],
                                                    "region_folder": rf,
                                                    "epoch": ep_try,
                                                    "region_short": spec["region_short"],
                                                    "region_label": spec["region_label"],
                                                    "hist_url_override": None,
                                                    "cand_type": "vanished_sym",
                                                    "metrics": m,
                                                }
                                            )
                                            break

            if not has_main_sheet and not out_hits:
                kj_alt = _kj_fn(ep_alt) if ep_alt else None
                if kj_alt is None:
                    return None
                g64_alt = store.crop_xyz_rgb(kj_alt, la, lo, z=16, size=64).astype(np.float32)
                if g64_alt.mean() > 248.0 or g64_alt.std() < 3.0:
                    return None
                ep_mound = ep_alt
            else:
                ep_mound = ep_main if has_main_sheet else ep_alt

            # Channel B: Single-pass 8/8 closed-octant Kofun mound / Sengoku hillfort bailey (`min_drop >= 1.35 m`)
            _, elev, wat, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
            if tier >= 0.9 and cov1 >= 0.92 and float(wat[76:116, 76:116].mean()) <= 0.015:
                sub = elev[72:121, 72:121]
                dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
                yc_pk, xc_pk = 72 + int(dy), 72 + int(dx)
                el_pk = float(elev[yc_pk, xc_pk])
                if emin <= el_pk <= emax:
                    n_oct0, min_drop0, _ = closed_8octant_prominence(elev, yc_pk, xc_pk)
                    if n_oct0 == 8 and min_drop0 >= 1.30:
                        cell_m = 300.0 / 192.0
                        la2 = round(la - (yc_pk - 96) * cell_m / 111320.0, 6)
                        lo2 = round(lo + (xc_pk - 96) * cell_m / (111320.0 * math.cos(math.radians(la))), 6)
                        ok_f2, p90_2 = pure_unbuilt_forest_ok(store, la2, lo2)
                        if ok_f2:
                            _, elev2, wat2, tier2, cov2 = render_rrim_and_dem_grid(store, la2, lo2, span_m=300.0, strict_1m=True)
                            if tier2 >= 0.9 and cov2 >= 0.92 and float(wat2[80:112, 80:112].mean()) <= 0.015:
                                n_oct, min_drop, _ = closed_8octant_prominence(elev2, 96, 96)
                                if n_oct == 8 and min_drop >= 1.35:
                                    m = compute_patch_morphometrics(elev2, 300.0)
                                    if m["dog_dome_m"] >= 2.25:
                                        m["dem1a_cov"] = round(float(cov2), 3)
                                        m["elev_m"] = round(float(elev2[96, 96]), 2)
                                        m["min_oct_drop_m"] = round(min_drop, 2)
                                        m["forest_p90"] = round(p90_2, 1)
                                        out_hits.append(
                                            {
                                                "lat": la2,
                                                "lon": lo2,
                                                "corridor_key": spec["corridor_key"],
                                                "sub_tier": spec["sub_tier"],
                                                "region_folder": rf,
                                                "epoch": ep_mound,
                                                "region_short": spec["region_short"],
                                                "region_label": spec["region_label"],
                                                "hist_url_override": None,
                                                "cand_type": "closed_mound",
                                                "metrics": m,
                                            }
                                        )
            return out_hits if out_hits else None

        return _screen_pt

    raw_by_corridor: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=24) as ex:
        for spec, pts in tasks_by_corridor:
            ck = spec["corridor_key"]
            tc = time.time()
            hits_c: list[dict] = []
            for res in ex.map(_make_screener(spec), pts):
                if res:
                    hits_c.extend(res)
            raw_by_corridor[ck] = hits_c
            print(f"  -> scanned {ck:20s} ({len(pts):3d} pts) in {time.time() - tc:.1f}s : {len(hits_c)} raw hits", flush=True)

    pooled_for_r8: list[dict] = []
    for ck, hits in raw_by_corridor.items():
        syms = [h for h in hits if h["cand_type"] == "vanished_sym"]
        mnds = [h for h in hits if h["cand_type"] == "closed_mound"]
        syms.sort(key=lambda x: x["metrics"]["glyph_compact"], reverse=True)
        mnds.sort(key=lambda x: x["metrics"]["min_oct_drop_m"], reverse=True)
        top_s = spatial_nms([{"score": x["metrics"]["glyph_compact"], **x} for x in syms], 200.0)[:16]
        top_m = spatial_nms([{"score": x["metrics"]["min_oct_drop_m"], **x} for x in mnds], 240.0)[:16]
        print(f"  [{ck:20s}] raw syms={len(syms):3d} (nms={len(top_s):2d}) | raw 8/8 mounds={len(mnds):3d} (nms={len(top_m):2d})", flush=True)
        pooled_for_r8.extend(top_s + top_m)

    print(f"[Wave-3 Nationwide] Scoring {len(pooled_for_r8)} NMS-deduplicated candidates with 5-Fold R8 Ensemble on {device}...", flush=True)
    probs_9 = score_batch_with_r8(pooled_for_r8, store, kj_index, r8_bundle, device=device)

    scored_by_corridor: dict[str, list[dict]] = {}
    for item, p9 in zip(pooled_for_r8, probs_9):
        m = item["metrics"]
        p_torii = float(p9[CLASS_TO_IDX["shrine_torii"]])
        p_manji = float(p9[CLASS_TO_IDX["temple_manji"]])
        p_mine = float(p9[CLASS_TO_IDX["mine_quarry"]])
        p_mound = float(p9[CLASS_TO_IDX["burial_mound"]])
        p_castle = float(p9[CLASS_TO_IDX["castle_ruin"]])

        ep_lbl = "明治地形図" if item["epoch"] == "2man" else "大正地形図"
        if item["cand_type"] == "vanished_sym":
            best = max(
                (p_torii, "shrine_torii", f"{ep_lbl} 消滅古社・合祀廃社(⛩)候補"),
                (p_manji, "temple_manji", f"{ep_lbl} 消滅山寺・堂宇(卍)遺構候補"),
                (p_mine, "mine_quarry", f"{ep_lbl} 樹林残存 戦前坑口(⚒)遺構候補"),
            )
            if best[0] < 0.42:
                continue
            pred_cls, desc_kind = best[1], best[2]
            sc = 0.82 * best[0] + 0.18 * min(1.0, m["scarp_p90_deg"] / 30.0)
        else:
            best_mc = max(p_mound, p_castle)
            if best_mc < 0.42:
                continue
            if p_castle > p_mound * 1.05 or m["elev_m"] >= 145.0:
                pred_cls = "castle_ruin"
                desc_kind = "樹林下 8方位閉合 山城主郭・曲輪マウンド候補"
            else:
                pred_cls = "burial_mound"
                desc_kind = "樹林下 8方位完全閉合 古墳円丘マウンド候補"
            sc = 0.72 * best_mc + 0.28 * min(1.0, m["dog_dome_m"] / 5.0)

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
    for spec in CORRIDOR_SPECS:
        ck = spec["corridor_key"]
        c_list = scored_by_corridor.get(ck, [])
        if not c_list:
            continue
        syms_c = spatial_nms([x for x in c_list if x["cand_type"] == "vanished_sym"], 350.0)[:2]
        mnds_c = spatial_nms([x for x in c_list if x["cand_type"] == "closed_mound"], 350.0)[:2]
        picked = spatial_nms(syms_c + mnds_c, 320.0)[:4]
        final_cands.extend(picked)

    final_cands = spatial_nms(final_cands, 300.0)
    for idx, c in enumerate(final_cands, 1):
        code = f"W3-{idx:03d}"
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        c["bucket_note"] = (
            f"R8={c['score']:.2f} · 1mLiDAR cov={m['dem1a_cov']:.2f} dome={m['dog_dome_m']:.2f}m "
            f"prom={m['prominence_75m']:.1f}m scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)

    out_json = COLAB_OUT / "wave3_japan_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "schema": "palimpsest_wave3_nationwide_v1",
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
    chunk_sz = 12
    for bi in range(0, len(final_cands), chunk_sz):
        batch = final_cands[bi : bi + chunk_sz]
        p_idx = bi // chunk_sz + 1
        qa_png = COLAB_OUT / f"wave3_japan_qa_part{p_idx}.png"
        render_qa_contact_sheet(
            store,
            batch,
            qa_png,
            f"Wave-3 Nationwide Japan Blind R8 Sweep (Part {p_idx}): [1. Meiji/Taishō Map | 2. Modern GSI | 3. 1m LiDAR RRIM | 4. Modern Ortho]",
        )
        qa_paths.append(str(qa_png))

    print(
        f"[Wave-3 Complete] Saved {len(final_cands)} candidates across {len(scored_by_corridor)} corridors in {time.time() - t0:.1f}s -> {qa_paths}",
        flush=True,
    )


if __name__ == "__main__":
    main()
