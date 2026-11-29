"""Colab worker: Spatial out-of-sample 0.5 m LiDAR Shrine (⛩) & Mountain Temple (卍) Precinct Detector.

Strict leak-free protocol:
  1. TRAIN strictly on the OUTER 300 km^2 Shizuoka ring (outside [-55200, -141000, -45200, -131000]):
     - Positives: Sloped/forested extant shrines & mountain temples (`bg_slope_deg >= 5.5` or `chm_p95_20m >= 12m`),
       snapped within 22 m to the bare-earth platform pad.
     - Hard Negatives: Transmission/high towers (`4201`/`power=tower`), tea bench terraces (`6313`),
       graveyards (`6301`), castles/ruins (`6341`/`6342`), and natural sloped forest / ridge spurs sampled from
       the exact same outer-ring Virtual Shizuoka 0.5 m LiDAR tiles.
  2. EVALUATE 100% BLIND inside the 100 km^2 Shizuoka survey square:
     - Held-out extant sloped shrines & temples vs hard negatives inside the 100 km^2 square (ROC-AUC, PR-AUC, Recall@5%FPR).
     - Held-out vanished pre-WW2 `⛩` / `卍` sites from `historical_kyuhanzu_catalog.json` (1889 Meiji / 1916 Taisho / 1938 WW2)
       that disappeared from modern GSI & OSM maps — measuring blind LiDAR elevation confirmation of lost shrines!
     - Score unmapped `terrace` / `mound_pit` terrain leads from the 100 km^2 survey (`leads.geojson`) to surface
       completely unmapped overgrown shrine/temple precinct candidates, with a 0.5 m DTM/LRM/Slope/CHM contact sheet.
"""
from __future__ import annotations

import gc
import io
import json
import math
import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kokudo_tiles import tile_for_xy, tiles_for_box
from lidar_morphology import FEATURE_NAMES, extract_shrine_features_and_patch, snap_to_best_shrine_pad
from palimpsest.lidar import CSFParams, stream_study_zone

SQ_6676 = [-55200.0, -141000.0, -45200.0, -131000.0]
_LAZ_CACHE_DIR = Path("/tmp/palim_laz_cache")


def _fetch_single_tile(td: dict) -> tuple[str, list[Path]]:
    """Download & unzip one Kokudo S3 tile into `/tmp/palim_laz_cache` if not already cached (hard 15s socket timeout)."""
    import requests
    _LAZ_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    code = td["tile"]
    existing = sorted(_LAZ_CACHE_DIR.glob(f"{code}_*.*la*"))
    if existing:
        return code, existing
    url = td["url"]
    zpath = _LAZ_CACHE_DIR / f"{code}_{os.getpid()}.zip"
    ok = False
    for _ in range(2):
        try:
            with requests.get(url, headers={"User-Agent": "PalimpsestResearch/1.0"}, timeout=(6, 18), stream=True) as r:
                if r.status_code == 404:
                    break
                r.raise_for_status()
                with open(zpath, "wb") as out_f:
                    for chunk in r.iter_content(chunk_size=131072):
                        if chunk:
                            out_f.write(chunk)
            ok = True
            break
        except Exception:
            zpath.unlink(missing_ok=True)
    if not ok or not zpath.exists():
        return code, []
    found: list[Path] = []
    try:
        with zipfile.ZipFile(zpath) as zf:
            for m in zf.namelist():
                if m.lower().endswith((".las", ".laz")):
                    target = _LAZ_CACHE_DIR / f"{code}_{Path(m).name}"
                    if not target.exists():
                        with zf.open(m) as src_f, open(target, "wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                    found.append(target)
    except Exception:
        pass
    finally:
        zpath.unlink(missing_ok=True)
    return code, found


def _process_one_sub_group(args: tuple[str, list[dict], int, int]) -> tuple[list[dict], list[np.ndarray]]:
    """Worker function for ProcessPoolExecutor: run 0.5 m CSF + feature extraction on one tight site group."""
    tcode, sub, sample_bg_negatives, seed = args
    rng = np.random.default_rng(seed)
    xs = [g["x"] for g in sub]
    ys = [g["y"] for g in sub]
    # +/-60 m margin guarantees 60 - 22 (snap) = 38 m > 36 m (`half_win`), so zero snapped pads clip!
    bw = math.floor(min(xs) - 60.0)
    be = math.ceil(max(xs) + 60.0)
    bs = math.floor(min(ys) - 60.0)
    bn = math.ceil(max(ys) + 60.0)
    req_tiles = tiles_for_box(bw - 12.0, bs - 12.0, be + 12.0, bn + 12.0)

    out_meta: list[dict] = []
    out_patches: list[np.ndarray] = []
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        las_files: list[Path] = []
        for req_t in req_tiles:
            for p in sorted(_LAZ_CACHE_DIR.glob(f"{req_t['tile']}_*.*la*")):
                link = tdir / p.name
                if not link.exists():
                    os.symlink(p, link)
                las_files.append(link)
        if not las_files:
            return out_meta, out_patches
        try:
            (tdir / "study_zone.json").write_text(json.dumps({"bounds_epsg6676": [bw, bs, be, bn], "epsg": 6676}))
            grid = stream_study_zone(tdir, chunk_size_m=260.0, halo_m=14.0, dx=0.5, csf_params=CSFParams())
        except Exception as exc:
            print(f"  [warn] grid failed on {tcode}: {exc}", flush=True)
            return out_meta, out_patches

    ny, nx = grid.dtm.shape
    for item in sub:
        c0 = int(round((item["x"] - grid.x0) / grid.dx))
        r0 = int(round((item["y"] - grid.y0) / grid.dx))
        if not (40 <= r0 < ny - 40 and 40 <= c0 < nx - 40):
            continue
        if item.get("snap_pad", False):
            rr, cc = snap_to_best_shrine_pad(grid.dtm, grid.rho_gnd, r0, c0, dx=grid.dx, search_radius_m=22.0)
        else:
            rr, cc = r0, c0
        feats, patch = extract_shrine_features_and_patch(grid.dtm, grid.chm, grid.rho_gnd, rr, cc, dx=grid.dx, return_patch=True)
        if feats is None or patch is None:
            continue
        rec = dict(item)
        rec["snapped_x"] = round(float(grid.x0 + cc * grid.dx), 2)
        rec["snapped_y"] = round(float(grid.y0 + rr * grid.dx), 2)
        rec["snap_shift_m"] = round(math.hypot(rec["snapped_x"] - item["x"], rec["snapped_y"] - item["y"]), 1)
        rec["features"] = {k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, feats)}
        rec["feat_vec"] = feats.tolist()
        out_meta.append(rec)
        out_patches.append(patch)

    if sample_bg_negatives > 0 and ny > 160 and nx > 160:
        got = 0
        for _ in range(sample_bg_negatives * 12):
            rr = int(rng.integers(74, ny - 74))
            cc = int(rng.integers(74, nx - 74))
            px_x = grid.x0 + cc * grid.dx
            px_y = grid.y0 + rr * grid.dx
            if any(math.hypot(px_x - g["x"], px_y - g["y"]) < 58.0 for g in sub):
                continue
            feats, patch = extract_shrine_features_and_patch(grid.dtm, grid.chm, grid.rho_gnd, rr, cc, dx=grid.dx, return_patch=True)
            if feats is None or patch is None or feats[0] < 6.0:
                continue
            out_meta.append({
                "role": sub[0].get("split_bg_role", "neg_forest_slope"),
                "label": 0,
                "in_100km2": (SQ_6676[0] <= px_x <= SQ_6676[2]) and (SQ_6676[1] <= px_y <= SQ_6676[3]),
                "x": round(float(px_x), 2),
                "y": round(float(px_y), 2),
                "snapped_x": round(float(px_x), 2),
                "snapped_y": round(float(px_y), 2),
                "snap_shift_m": 0.0,
                "kokudo_tile": tcode,
                "features": {k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, feats)},
                "feat_vec": feats.tolist(),
            })
            out_patches.append(patch)
            got += 1
            if got >= sample_bg_negatives:
                break
    return out_meta, out_patches


def process_site_group(sites: list[dict], sample_bg_negatives: int = 0, rng=None) -> tuple[list[dict], list[np.ndarray]]:
    """Prefetch all unique Kokudo S3 tiles across 24 threads, then extract 0.5 m CSF DTM+CHM across 2 processes."""
    from concurrent.futures import ProcessPoolExecutor

    by_tile: dict[str, list[dict]] = defaultdict(list)
    for s in sites:
        by_tile[s["kokudo_tile"]].append(s)

    tasks: list[tuple[str, list[dict], int, int]] = []
    unique_tiles: dict[str, dict] = {}
    for idx, (tcode, group) in enumerate(sorted(by_tile.items())):
        xs = [g["x"] for g in group]
        ys = [g["y"] for g in group]
        sub_groups = [[g] for g in group] if ((max(xs) - min(xs)) > 120.0 or (max(ys) - min(ys)) > 120.0) else [group]
        for j, sub in enumerate(sub_groups):
            sxs = [g["x"] for g in sub]
            sys_ = [g["y"] for g in sub]
            bw, be = math.floor(min(sxs) - 60.0), math.ceil(max(sxs) + 60.0)
            bs, bn = math.floor(min(sys_) - 60.0), math.ceil(max(sys_) + 60.0)
            for td in tiles_for_box(bw - 12.0, bs - 12.0, be + 12.0, bn + 12.0):
                unique_tiles[td["tile"]] = td
            tasks.append((tcode, sub, sample_bg_negatives, 20261125 + idx * 17 + j))

    print(f"Prefetching {len(unique_tiles)} unique Kokudo S3 tiles across 24 threads into /tmp/palim_laz_cache...", flush=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(_fetch_single_tile, list(unique_tiles.values())))

    import pickle
    cache_file = Path("/tmp/palim_subgroup_cache.pkl")
    sg_cache: dict = {}
    if cache_file.exists():
        try:
            sg_cache = pickle.loads(cache_file.read_bytes())
        except Exception:
            sg_cache = {}

    def _task_key(t):
        tcode, sub, sbg, _ = t
        pts = tuple((round(g["x"], 1), round(g["y"], 1), bool(g.get("snap_pad")), int(g.get("label", 0))) for g in sub)
        return (tcode, pts, sbg)

    extracted_meta: list[dict] = []
    extracted_patches: list[np.ndarray] = []
    todo_tasks = []
    for t in tasks:
        tk = _task_key(t)
        if tk in sg_cache:
            c_meta, c_patches = sg_cache[tk]
            # Refresh metadata fields (e.g., updated site_condition / role / human_code) for primary items
            refreshed = []
            prim_iter = iter(t[1])
            for cm in c_meta:
                if cm.get("snap_shift_m", 0.0) >= 0.0 and cm.get("role", "").startswith(("pos_", "neg_power", "neg_tea", "neg_grave", "vanished_", "unmapped_")):
                    src_g = next(prim_iter, None)
                    if src_g is not None:
                        cm = {**src_g, **{k: cm[k] for k in ("snapped_x", "snapped_y", "snap_shift_m", "features", "feat_vec")}}
                refreshed.append(cm)
            extracted_meta.extend(refreshed)
            extracted_patches.extend(c_patches)
        else:
            todo_tasks.append(t)

    print(f"Subgroup cache hit {len(tasks) - len(todo_tasks)}/{len(tasks)}; running CSF on {len(todo_tasks)} new groups...", flush=True)
    if todo_tasks:
        with ProcessPoolExecutor(max_workers=2) as ex:
            for done_i, (t, (m_part, p_part)) in enumerate(zip(todo_tasks, ex.map(_process_one_sub_group, todo_tasks, chunksize=4)), start=1):
                sg_cache[_task_key(t)] = (m_part, p_part)
                extracted_meta.extend(m_part)
                extracted_patches.extend(p_part)
                if done_i % 30 == 0 or done_i == len(todo_tasks):
                    print(f"  Processed {done_i}/{len(todo_tasks)} new groups (total extracted={len(extracted_meta)})...", flush=True)
        try:
            cache_file.write_bytes(pickle.dumps(sg_cache))
        except Exception:
            pass

    return extracted_meta, extracted_patches


def patch_summary_descriptors(patches: list[np.ndarray]) -> np.ndarray:
    """Extract compact 20-dim multi-ring spatial descriptors from upslope-aligned 5x64x64 patches.

    Combines with the 30 physical features so our ensemble sees both explicit geometry AND 2D spatial template symmetry
    (left-right bilateral symmetry of a shrine precinct across the upslope axis u=0!).
    """
    rows = []
    yy, xx = np.mgrid[0:64, 0:64] - 31.5  # 1 m/px in 64x64 patch
    rr = np.hypot(xx, yy)
    core = rr <= 7.0
    mid = (rr > 7.0) & (rr <= 15.0)
    up_half = (yy > 2.0) & (yy <= 14.0) & (np.abs(xx) <= 9.0)
    dn_chute = (yy < -4.0) & (yy >= -22.0) & (np.abs(xx) <= 3.0)
    dn_flank = (yy < -4.0) & (yy >= -22.0) & (np.abs(xx) > 4.0) & (np.abs(xx) <= 11.0)

    for p in patches:
        p32 = p.astype(np.float32)
        res, lrm, slp, chm, rho = p32[0], p32[1], p32[2], p32[3], p32[4]
        # Bilateral left-right symmetry across u=0! Shrines/temples are symmetric left-to-right; random spurs/landings aren't!
        sym_res = float(-np.mean(np.abs(res - res[:, ::-1])[rr <= 16.0]))
        sym_slp = float(-np.mean(np.abs(slp - slp[:, ::-1])[rr <= 16.0]))
        chute_incision = float(np.mean(lrm[dn_flank]) - np.mean(lrm[dn_chute]))
        chute_slope_diff = float(np.mean(slp[dn_chute]) - np.mean(slp[core]))
        up_cut = float(-np.mean(res[up_half]))
        core_flat = float(np.mean(slp[core]))
        mid_slp = float(np.mean(slp[mid]))
        chm_core = float(np.mean(chm[core]))
        chm_mid = float(np.mean(chm[mid]))
        rows.append([
            sym_res, sym_slp, chute_incision, chute_slope_diff, up_cut,
            core_flat, mid_slp, mid_slp - core_flat, chm_core, chm_mid,
        ])
    return np.asarray(rows, dtype=np.float32)


def render_patch_card(patch: np.ndarray) -> Image.Image:
    """Render 3 side-by-side 96x96 panels from a 5x64x64 upslope-aligned patch:
    [DTM Cut/Fill Residual | Slope (bright=flat pad!) | Canopy Height CHM]."""
    p = patch.astype(np.float32)
    res, lrm, slp, chm = p[0], p[1], p[2], p[3]  # upslope (+v) is row increasing -> flip vertically so upslope is TOP!
    res, lrm, slp, chm = res[::-1], lrm[::-1], slp[::-1], chm[::-1]

    # Panel 1: Red-Blue cut/fill + LRM relief
    v1 = np.clip(0.5 + 0.22 * lrm, 0.0, 1.0)
    rgb1 = np.stack([
        np.clip(v1 * 235 + 35 * np.clip(res, 0, 2), 0, 255),
        np.clip(v1 * 235, 0, 255),
        np.clip(v1 * 235 + 35 * np.clip(-res, 0, 2), 0, 255),
    ], axis=-1).astype(np.uint8)

    # Panel 2: Inverted slope (bright gold/white = flat <6 deg terrace; dark = steep scarp!)
    flatness = np.clip(1.0 - slp, 0.0, 1.0)
    rgb2 = np.stack([
        np.clip(flatness * 255, 0, 255),
        np.clip((flatness ** 1.3) * 230, 0, 255),
        np.clip((flatness ** 2.0) * 160, 0, 255),
    ], axis=-1).astype(np.uint8)

    # Panel 3: CHM canopy height (dark = bare/open court, bright emerald = tall >25m sacred grove!)
    c_n = np.clip(chm / 1.1, 0.0, 1.0)
    rgb3 = np.stack([
        np.clip(20 + 90 * (c_n ** 1.6), 0, 255),
        np.clip(30 + 215 * c_n, 0, 255),
        np.clip(25 + 110 * (c_n ** 1.3), 0, 255),
    ], axis=-1).astype(np.uint8)

    strip = Image.new("RGB", (96 * 3 + 8, 96), (245, 245, 240))
    for j, arr in enumerate((rgb1, rgb2, rgb3)):
        im = Image.fromarray(arr).resize((96, 96), Image.Resampling.NEAREST)
        dc = ImageDraw.Draw(im)
        dc.ellipse((48 - 14, 48 - 14, 48 + 14, 48 + 14), outline=(240, 40, 40), width=1)
        strip.paste(im, (j * 100, 0))
    return strip


def main():
    rng = np.random.default_rng(20261125)
    catalog = json.loads(Path("modern_gsi_osm_catalog.json").read_text())

    # Assemble outer-ring (TRAIN) and inner-100km2 (TEST) labeled site lists
    sites_to_extract = []

    # 1. Extant Shrines (⛩) — sample up to 140 outer-ring + ALL 99 inner-100km2
    outer_shrines = [s for s in catalog["shrines"] if not s["in_100km2"]]
    inner_shrines = [s for s in catalog["shrines"] if s["in_100km2"]]
    rng.shuffle(outer_shrines)
    for s in outer_shrines[:135]:
        sites_to_extract.append({**s, "role": "pos_shrine", "label": 1, "snap_pad": True, "split_bg_role": "neg_forest_slope"})
    for s in inner_shrines:
        sites_to_extract.append({**s, "role": "pos_shrine", "label": 1, "snap_pad": True, "split_bg_role": "neg_forest_slope"})

    # 2. Extant Mountain/Hillslope Temples (卍) — up to 45 outer-ring + ALL 50 inner-100km2
    outer_temples = [t for t in catalog["temples"] if not t["in_100km2"]]
    inner_temples = [t for t in catalog["temples"] if t["in_100km2"]]
    rng.shuffle(outer_temples)
    for t in outer_temples[:45]:
        sites_to_extract.append({**t, "role": "pos_temple", "label": 1, "snap_pad": True})
    for t in inner_temples:
        sites_to_extract.append({**t, "role": "pos_temple", "label": 1, "snap_pad": True})

    # 3. Hard Negatives: Power/High Towers, Tea Terraces, Graveyards, Castles/Ruins (outer + inner)
    outer_towers = [t for t in catalog["towers"] if not t["in_100km2"]]
    inner_towers = [t for t in catalog["towers"] if t["in_100km2"]]
    rng.shuffle(outer_towers); rng.shuffle(inner_towers)
    for t in outer_towers[:45] + inner_towers[:55]:
        sites_to_extract.append({**t, "role": "neg_power_tower", "label": 0, "snap_pad": True})

    outer_tea = [t for t in catalog["tea_anchors"] if not t["in_100km2"]]
    inner_tea = [t for t in catalog["tea_anchors"] if t["in_100km2"]]
    rng.shuffle(outer_tea); rng.shuffle(inner_tea)
    for t in outer_tea[:65] + inner_tea[:55]:
        sites_to_extract.append({**t, "role": "neg_tea_terrace", "label": 0, "snap_pad": True})

    for g in catalog["graves"][:45]:
        sites_to_extract.append({**g, "role": "neg_graveyard", "label": 0, "snap_pad": True})

    # 4. Vanished Pre-WW2 ⛩ / 卍 / 文 candidates from `historical_kyuhanzu_catalog.json` (if present!)
    hist_path = Path("historical_kyuhanzu_catalog.json")
    if hist_path.exists():
        hcat = json.loads(hist_path.read_text())
        for idx, v in enumerate(hcat.get("vanished_candidates", [])[:60]):
            t_info = tile_for_xy(v["x"], v["y"])
            sites_to_extract.append({
                "id": f"vanished_{idx+1:02d}",
                "role": f"vanished_preww2_{v['kind']}",
                "kind": v["kind"],
                "label": -1,  # Blind evaluation target!
                "in_100km2": True,
                "x": v["x"], "y": v["y"], "lon": v["lon"], "lat": v["lat"],
                "epochs_present": v["epochs_present"],
                "consensus_score": v["consensus_score"],
                "human_code": v.get("human_code"),
                "dist_gsi_bldg_m": v.get("dist_gsi_bldg_m", 999.0),
                "site_condition": v.get("site_condition", "unknown"),
                "ocr_kanji_nearby": v.get("ocr_kanji_nearby", []),
                "kokudo_tile": t_info["tile"],
                "snap_pad": True,
            })

    # 5. Unmapped `terrace` and compact `mound_pit` terrain leads from our 100 km^2 LiDAR survey (`leads.geojson`)!
    leads_path = Path("leads.geojson")
    if leads_path.exists():
        gj = json.loads(leads_path.read_text())
        all_sacred = catalog["shrines"] + catalog["temples"]
        terrace_leads = []
        for feat in gj.get("features", []):
            p = feat["properties"]
            if p.get("morphology") in ("terrace", "mound_pit"):
                # Keep leads > 60 m from known modern shrines/temples
                if all(math.hypot(p["x"] - s["x"], p["y"] - s["y"]) > 60.0 for s in all_sacred):
                    terrace_leads.append(feat)
        # Prioritize all `terrace` leads + top `mound_pit` leads
        terrace_leads.sort(key=lambda f: (0 if f["properties"]["morphology"] == "terrace" else 1))
        for feat in terrace_leads[:140]:
            p = feat["properties"]
            lon, lat = feat["geometry"]["coordinates"]
            t_info = tile_for_xy(p["x"], p["y"])
            sites_to_extract.append({
                "id": p["id"],
                "role": f"unmapped_lidar_lead_{p['morphology']}",
                "label": -2,  # Discovery pool!
                "in_100km2": True,
                "x": p["x"], "y": p["y"], "lon": lon, "lat": lat,
                "kokudo_tile": t_info["tile"],
                "snap_pad": True,
            })

    print(f"Streaming 0.5 m Virtual Shizuoka LiDAR across {len(sites_to_extract)} target sites...", flush=True)
    meta_list, patch_list = process_site_group(sites_to_extract, sample_bg_negatives=1, rng=rng)
    print(f"Successfully extracted 0.5 m LiDAR morphology for {len(meta_list)} supported sites!", flush=True)

    X_phys = np.asarray([m["feat_vec"] for m in meta_list], dtype=np.float32)
    X_spat = patch_summary_descriptors(patch_list)
    X_all = np.hstack([X_phys, X_spat])
    all_feat_names = FEATURE_NAMES + [
        "sym_res", "sym_slp", "chute_incision", "chute_slope_diff", "up_cut",
        "core_flat", "mid_slp", "mid_minus_core_slp", "chm_core", "chm_mid",
    ]

    # Filter positives to SLOPED / FORESTED shrines & temples (`bg_slope_deg >= 5.5` OR `chm_p95_20m >= 14.0`)
    # so flat downtown valley shrines don't contaminate the hillslope earthwork signature!
    def is_hillslope_or_grove(m: dict) -> bool:
        f = m["features"]
        return f["bg_slope_deg"] >= 5.5 or f["chm_p95_20m"] >= 14.0

    train_idx = [
        i for i, m in enumerate(meta_list)
        if (not m["in_100km2"]) and m["label"] in (0, 1) and (m["label"] == 0 or is_hillslope_or_grove(m))
    ]
    test_idx = [
        i for i, m in enumerate(meta_list)
        if m["in_100km2"] and m["label"] in (0, 1) and (m["label"] == 0 or is_hillslope_or_grove(m))
    ]

    X_tr, y_tr = X_all[train_idx], np.asarray([meta_list[i]["label"] for i in train_idx], dtype=np.int32)
    X_te, y_te = X_all[test_idx], np.asarray([meta_list[i]["label"] for i in test_idx], dtype=np.int32)
    print(f"Spatial Split -> Outer-300km2 TRAIN: {len(train_idx)} (pos={int(y_tr.sum())}, neg={int((y_tr==0).sum())}) | "
          f"Inner-100km2 BLIND TEST: {len(test_idx)} (pos={int(y_te.sum())}, neg={int((y_te==0).sum())})", flush=True)

    # Calibrated 3-model morphological + spatial patch ensemble (GBDT + ExtraTrees + L2 Logistic)
    m_gb = HistGradientBoostingClassifier(max_depth=4, max_iter=160, learning_rate=0.05, min_samples_leaf=8, random_state=42)
    m_et = ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=4, class_weight="balanced", random_state=42)
    m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=500))

    m_gb.fit(X_tr, y_tr)
    m_et.fit(X_tr, y_tr)
    m_lr.fit(X_tr, y_tr)

    def predict_ens(X: np.ndarray) -> np.ndarray:
        return 0.45 * m_gb.predict_proba(X)[:, 1] + 0.35 * m_et.predict_proba(X)[:, 1] + 0.20 * m_lr.predict_proba(X)[:, 1]

    all_scores = predict_ens(X_all)
    for i, m in enumerate(meta_list):
        m["shrine_prob"] = round(float(all_scores[i]), 4)
        m.pop("feat_vec", None)

    te_scores = all_scores[test_idx]
    roc_auc = float(roc_auc_score(y_te, te_scores))
    pr_auc = float(average_precision_score(y_te, te_scores))
    neg_scores = te_scores[y_te == 0]
    thr_5pct_fpr = float(np.percentile(neg_scores, 95))
    thr_10pct_fpr = float(np.percentile(neg_scores, 90))
    recall_at_5fpr = float(np.mean(te_scores[y_te == 1] >= thr_5pct_fpr))
    recall_at_10fpr = float(np.mean(te_scores[y_te == 1] >= thr_10pct_fpr))

    # Per-hard-negative-class rejection rates at thr_10pct_fpr inside 100 km^2
    neg_breakdown = {}
    for role_name in ("neg_power_tower", "neg_tea_terrace", "neg_graveyard", "neg_forest_slope"):
        r_scores = [meta_list[i]["shrine_prob"] for i in test_idx if meta_list[i]["role"] == role_name]
        if r_scores:
            neg_breakdown[role_name] = {
                "count": len(r_scores),
                "mean_prob": round(float(np.mean(r_scores)), 4),
                "false_positive_rate_at_thr10": round(float(np.mean(np.array(r_scores) >= thr_10pct_fpr)), 4),
            }

    # Feature importances from ExtraTrees
    importances = sorted(
        zip(all_feat_names, m_et.feature_importances_.tolist()),
        key=lambda kv: -kv[1],
    )[:15]

    # Evaluate Blind Vanished Pre-WW2 ⛩ / 卍 sites!
    vanished_eval = [
        (i, meta_list[i]) for i in range(len(meta_list))
        if meta_list[i]["label"] == -1
    ]
    vanished_eval.sort(key=lambda t: -t[1]["shrine_prob"])
    vanished_above_thr10 = sum(1 for _, m in vanished_eval if m["shrine_prob"] >= thr_10pct_fpr)

    # Evaluate Unmapped 100 km^2 LiDAR Terrain Leads!
    lead_eval = [
        (i, meta_list[i]) for i in range(len(meta_list))
        if meta_list[i]["label"] == -2
    ]
    lead_eval.sort(key=lambda t: -t[1]["shrine_prob"])

    # Render 0.5 m LiDAR visual contact sheet:
    # Top 6 blind extant shrines + Top 8 vanished pre-WW2 sites with LiDAR pads + Top 8 unmapped LiDAR shrine discoveries!
    extant_tp = sorted([(i, meta_list[i]) for i in test_idx if meta_list[i]["label"] == 1], key=lambda t: -t[1]["shrine_prob"])[:6]
    showcase = (
        [("EXTANT_BLIND", i, m) for i, m in extant_tp]
        + [("VANISHED_PREWW2", i, m) for i, m in vanished_eval[:8]]
        + [("UNMAPPED_LEAD", i, m) for i, m in lead_eval[:8]]
    )
    row_h = 104
    sheet = Image.new("RGB", (290 + 308 + 208, 32 + max(1, len(showcase)) * row_h), (248, 248, 244))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "Category & Site                         | 0.5m Cut/Fill | Flatness     | Canopy CHM   | GSI Map / Ortho", fill=(20, 20, 20))

    from pyproj import Transformer
    to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)

    def _tiny_gsi(lat, lon, layer, z, ext):
        n = float(1 << z)
        fx = (lon + 180.0) / 360.0 * n
        fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
        tx, ty = int(fx), int(fy)
        px, py = int((fx - tx) * 256), int((fy - ty) * 256)
        try:
            url = f"https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{tx}/{ty}.{ext}"
            im = Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Palimpsest/1.0"}), timeout=6).read())).convert("RGB")
            return im.crop((max(0, px - 48), max(0, py - 48), min(256, px + 48), min(256, py + 48))).resize((96, 96))
        except Exception:
            return Image.new("RGB", (96, 96), (220, 220, 218))

    for r_idx, (cat_lbl, i_p, m) in enumerate(showcase):
        y_top = 28 + r_idx * row_h
        lo, la = to_wgs.transform(m["snapped_x"], m["snapped_y"])
        f = m["features"]
        raw_id = str(m.get("id") or m.get("human_code") or m["role"])
        ascii_id = "".join(ch if ord(ch) < 128 else "" for ch in raw_id).strip() or m["role"][:22]
        bldg_tag = f" bldg={m['dist_gsi_bldg_m']:.0f}m" if "dist_gsi_bldg_m" in m else ""
        txt = (
            f"[{cat_lbl}] p={m['shrine_prob']:.2f}{bldg_tag}\n"
            f"{ascii_id[:28]}\n"
            f"Slp:{f['bg_slope_deg']:.0f}->{f['pad_slope_deg']:.1f}deg Sando:{f['sando_chute_snr']:.1f}\n"
            f"Pad:{f['best_pad_w_m']:.0f}x{f['best_pad_d_m']:.0f}m CHM:{f['chm_p95_20m']:.0f}m\n"
            f"{la:.5f}, {lo:.5f}"
        )
        draw.text((8, y_top + 4), txt, fill=(20, 20, 20))
        strip = render_patch_card(patch_list[i_p])
        sheet.paste(strip, (288, y_top + 4))
        sheet.paste(_tiny_gsi(la, lo, "std", 16, "png"), (598, y_top + 4))
        sheet.paste(_tiny_gsi(la, lo, "seamlessphoto", 17, "jpg"), (698, y_top + 4))

    sheet.save("lidar_shrine_discoveries_sheet.png", optimize=True)

    summary = {
        "train_outer_ring_count": len(train_idx),
        "train_positives": int(y_tr.sum()),
        "train_negatives": int((y_tr == 0).sum()),
        "blind_test_100km2_count": len(test_idx),
        "blind_test_positives": int(y_te.sum()),
        "blind_test_negatives": int((y_te == 0).sum()),
        "blind_roc_auc": round(roc_auc, 4),
        "blind_pr_auc": round(pr_auc, 4),
        "threshold_5pct_fpr": round(thr_5pct_fpr, 4),
        "threshold_10pct_fpr": round(thr_10pct_fpr, 4),
        "recall_at_5pct_fpr": round(recall_at_5fpr, 4),
        "recall_at_10pct_fpr": round(recall_at_10fpr, 4),
        "hard_negative_breakdown_100km2": neg_breakdown,
        "top_15_features": [{"feature": k, "importance": round(v, 4)} for k, v in importances],
        "vanished_preww2_evaluated_count": len(vanished_eval),
        "vanished_preww2_lidar_confirmed_at_10fpr": vanished_above_thr10,
        "vanished_preww2_ranked": [m for _, m in vanished_eval[:25]],
        "top_unmapped_100km2_shrine_leads": [m for _, m in lead_eval[:25]],
    }
    Path("lidar_shrine_benchmark.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=== BLIND 100 km^2 LiDAR SHRINE BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("vanished_preww2_ranked", "top_unmapped_100km2_shrine_leads")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
