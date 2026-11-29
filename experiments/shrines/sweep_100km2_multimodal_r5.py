"""Wide-Area 100 km² Hamamatsu/Tenryu Multimodal Inference Sweep (`sweep_100km2_multimodal_r5.py`).

Executes a full-coverage Dual-Branch Multimodal sweep over the 100 km² Shizuoka benchmark square
(`EPSG:6676 [-55200, -141000, -45200, -131000]`, WGS84 `[34.72751, 34.81815, 137.89726, 138.00591]`):
  1. Stage-1 Historical Copperplate Proposal Scanner across all 3 pre-war `kjmapw` `hamamatsu` epochs
     (`2man` 1889 Meiji, `00` 1916 Taisho, `01` 1938 Early Showa; `441` native `z=16` tiles per epoch)
     using GPU/FFT normalized cross-correlation against both synthetic and learned human medoid stamps.
  2. Stage-1 Strict `1 m` `dem1a_png@z17` Bare-Earth LiDAR Terrain Scanner (`1,681` `z=17` tiles, ZERO
     `5 m` `dem5a` fallback) detecting unmapped `⛫` Sengoku mountain-castle baileys (`切岸` scarps +
     `堀切` ridge-cut saddles) and `∴` Kofun burial mounds (`r=100-150 m` outer-ring flatness gate).
  3. Stage-2 Full 5-Fold Ensemble Dual-Branch Multimodal Scoring (`DualBranchPalimpsestNet` +
     Modality-Gated Tabular Specialist + Meta-Calibrator) fusing 2D pre-war map & 1m Chiba Red-Relief.
  4. Vanished-Site Verification & Veto Gate: filters out extant modern GSI/OSM shrines/temples/schools,
     `KNOWN_EXTANT_COMPLEXES`, modern concrete buildings/parks, and enforces human `N`-vote vetoes (`<=50 m`),
     then renders 4-panel contact sheets for `visual-inspector` QA.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import pickle
import time

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter, zoom
from scipy.signal import fftconvolve
import torch

from train_multimodal_r5 import (
    CLASSES,
    CLASS_ICONS,
    CLASS_TO_IDX,
    DualBranchPalimpsestNet,
    MultimodalDataset,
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

SQ_6676 = [-55200.0, -141000.0, -45200.0, -131000.0]
KNOWN_EXTANT_COMPLEXES = [
    (34.7868, 137.9358, 280.0),  # 油山寺 (Yusan-ji, Fukuroi)
    (34.8505, 137.9165, 260.0),  # 小國神社 (Okuni-jinja)
    (34.7775, 137.9025, 240.0),  # 法多山 / 大洞院 environs
]


def tile_px_to_lonlat(tx: int, ty: int, px: float, py: float, z: int) -> tuple[float, float]:
    n = float(1 << z)
    lon = (tx + px / 256.0) / n * 360.0 - 180.0
    lat_r = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + py / 256.0) / n)))
    return lon, math.degrees(lat_r)


def lonlat_to_global_px(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = float(1 << z)
    gx = (lon + 180.0) / 360.0 * n * 256.0
    lr = math.radians(lat)
    gy = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n * 256.0
    return gx, gy


def fast_zncc_20(ink: np.ndarray, tmpl20: np.ndarray) -> np.ndarray:
    """Zero-mean unit-norm 20x20 normalized cross-correlation on continuous ink map."""
    t = tmpl20.astype(np.float32)
    t = t - float(t.mean())
    t_norm = math.sqrt(float(np.sum(t * t))) + 1e-6
    t = t / t_norm
    num = fftconvolve(ink, t[::-1, ::-1], mode="same")
    mean_i = uniform_filter(ink, size=20, mode="nearest")
    mean_i2 = uniform_filter(ink * ink, size=20, mode="nearest")
    var_i = np.maximum(mean_i2 - mean_i * mean_i, 0.0)
    denom = np.sqrt(var_i * 400.0) + 0.35  # 0.35 regularizer suppresses faint blank-paper noise
    return (num / denom).astype(np.float32)


def ensemble_predict_candidates(
    candidates: list[dict],
    store: TileStore,
    model_bundle: dict,
    device: torch.device,
    strict_1m_for_terrain: bool = True,
) -> list[dict]:
    """Run all 5 folds of DualBranchPalimpsestNet + Modality-Gated Tabular + Meta-Calibrator on candidates."""
    if not candidates:
        return []
    n = len(candidates)
    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    base_map_f = np.zeros((n, 38), dtype=np.float32)
    jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
    lidar_f = np.zeros((n, 43), dtype=np.float32)
    mod_std_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    mod_ort_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)

    def _extract_one(idx_c: tuple[int, dict]):
        i, c = idx_c
        rf = c.get("region_folder", "hamamatsu")
        ep = c.get("primary_epoch", "00")
        lat, lon = float(c["lat"]), float(c["lon"])

        def kj_url(z: int, x: int, y: int) -> str:
            return f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"

        glyph_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=64)
        ctx_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=224)
        ink64 = compute_black_ink_patch(glyph_rgb)
        g4 = np.concatenate([glyph_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, ink64[None, :, :]], axis=0)
        bmf, jp = extract_base_map_features(glyph_rgb, ink64, ctx_rgb)

        strict_flag = strict_1m_for_terrain and (c.get("proposal_source") == "lidar_1m")
        rr_rgb, elev_192, wat_192, dem_tier, dem1a_cov = render_rrim_and_dem_grid(
            store, lat, lon, span_m=300.0, strict_1m=strict_flag
        )
        lf = extract_lidar_morphology_features(elev_192, wat_192, dem_tier, dem1a_cov, span_m=300.0)
        return i, g4, ctx_rgb, rr_rgb, bmf, jp, lf

    with ThreadPoolExecutor(max_workers=24) as ex:
        for i, g4, cx_u, rr_u, bmf, jp, lf in ex.map(_extract_one, enumerate(candidates)):
            glyph_4ch[i] = g4
            ctx_u8[i] = cx_u
            rrim_u8[i] = rr_u
            base_map_f[i] = bmf
            jit_patches[i] = jp
            lidar_f[i] = lf

    folds = model_bundle["folds"]
    meta_weights = model_bundle["meta_weights"]

    nn_sum = np.zeros((n, 6), dtype=np.float32)
    tab_sum = np.zeros((n, 6), dtype=np.float32)
    ba_sum = np.zeros((n, 6), dtype=np.float32)
    bb_sum = np.zeros((n, 6), dtype=np.float32)
    gate_sum = np.zeros((n, 6), dtype=np.float32)

    cls_w_map = np.array([0.45, 0.50, 0.55, 0.50, 0.12, 0.12], dtype=np.float32)
    cls_w_lid = np.array([0.15, 0.10, 0.05, 0.10, 0.53, 0.53], dtype=np.float32)
    cls_w_jnt = 1.0 - cls_w_map - cls_w_lid

    for fb in folds:
        sb = compute_stamp_bank_features(jit_patches, fb["pos_banks"], fb["neg_bank"])
        f_map_raw = np.concatenate([base_map_f, sb], axis=1)
        f_map_sc = np.clip((f_map_raw - fb["sc_map_mean"]) / np.maximum(fb["sc_map_scale"], 1e-6), -6.0, 6.0).astype(np.float32)
        f_lid_sc = np.clip((lidar_f - fb["sc_lid_mean"]) / np.maximum(fb["sc_lid_scale"], 1e-6), -6.0, 6.0).astype(np.float32)

        net = DualBranchPalimpsestNet(f_map_sc.shape[1], f_lid_sc.shape[1], n_classes=6, mode="dual").to(device)
        net.load_state_dict(fb["state_dict"])
        net.eval()

        ds_inf = MultimodalDataset(glyph_4ch, ctx_u8, f_map_sc, rrim_u8, f_lid_sc, augment=False)
        dl_inf = torch.utils.data.DataLoader(ds_inf, batch_size=64, shuffle=False)
        p_nn, p_lm, p_ll, p_gt = [], [], [], []
        with torch.no_grad():
            for batch in dl_inf:
                out = net(
                    batch["x_glyph"].to(device),
                    batch["x_ctx"].to(device),
                    batch["f_map"].to(device),
                    batch["x_rrim"].to(device),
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

        X_joint = np.concatenate([f_map_raw, lidar_f], axis=1)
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
                tab_l[:, c_i] = 0.52 * hl.predict_proba(lidar_f)[:, 1] + 0.48 * el.predict_proba(lidar_f)[:, 1]

        nn_sum += nn_fold / len(folds)
        tab_sum += (cls_w_map[None, :] * tab_m + cls_w_lid[None, :] * tab_l + cls_w_jnt[None, :] * tab_j) / len(folds)
        ba_sum += (0.50 * lm_fold + 0.50 * tab_m) / len(folds)
        bb_sum += (0.50 * ll_fold + 0.50 * tab_l) / len(folds)
        gate_sum += gt_fold / len(folds)

    final_probs = np.zeros((n, 6), dtype=np.float32)
    for c_i, cls_name in enumerate(CLASSES):
        mw = meta_weights[cls_name]
        w = np.array(mw["coef"], dtype=np.float32)
        b = float(mw["intercept"])
        x_m = np.column_stack([nn_sum[:, c_i], tab_sum[:, c_i], ba_sum[:, c_i], bb_sum[:, c_i]])
        logits = x_m @ w + b
        final_probs[:, c_i] = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))

    for i, c in enumerate(candidates):
        c["probs"] = {cls_name: round(float(final_probs[i, ci]), 4) for ci, cls_name in enumerate(CLASSES)}
        c["branch_a_probs"] = {cls_name: round(float(ba_sum[i, ci]), 4) for ci, cls_name in enumerate(CLASSES)}
        c["branch_b_probs"] = {cls_name: round(float(bb_sum[i, ci]), 4) for ci, cls_name in enumerate(CLASSES)}
        c["gate_map_weights"] = {cls_name: round(float(gate_sum[i, ci]), 4) for ci, cls_name in enumerate(CLASSES)}
        c["dem_tier"] = float(lidar_f[i, 0])
        c["dem1a_cov"] = round(float(lidar_f[i, 1]), 4)
        c["lidar_metrics"] = {
            "prom_20_40_m": round(float(lidar_f[i, 3]), 2),
            "prom_40_70_m": round(float(lidar_f[i, 4]), 2),
            "th_100_150_m": round(float(lidar_f[i, 6]), 2),
            "outer_iqr_100_150_m": round(float(lidar_f[i, 11]), 2),
            "pad_slope_deg": round(float(lidar_f[i, 16]), 2),
            "scarp_p90_deg": round(float(lidar_f[i, 18]), 2),
            "horikiri_p98": round(float(lidar_f[i, 38]), 3),
        }
        c["_ctx_u8"] = ctx_u8[i]
        c["_rrim_u8"] = rrim_u8[i]
    return candidates


def scan_100km2_historical_maps(store: TileStore, model_bundle: dict, to_6676: Transformer) -> list[dict]:
    """Scan all 3 pre-war `kjmapw` epochs (`2man`, `00`, `01`) across the 21x21 z=16 tile grid (100 km²)."""
    z = 16
    tx0, tx1 = 57871, 57891
    ty0, ty1 = 25999, 26019
    h_px = (ty1 - ty0 + 1) * 256
    w_px = (tx1 - tx0 + 1) * 256

    # Collect synthetic + fold-0 empirical medoid templates for fast multi-symbol scanning
    scan_Banks: dict[str, list[np.ndarray]] = {
        "shrine_torii": list(SYNTH_TMPLS["torii"]),
        "temple_manji": list(SYNTH_TMPLS["manji"]) + list(SYNTH_TMPLS["manji_mirror"]),
        "school_bun": list(SYNTH_TMPLS["bun"]),
        "mine_quarry": list(SYNTH_TMPLS["mine"]),
    }
    med0 = model_bundle["folds"][0].get("medoids", {})
    for cls_k, arr in med0.items():
        if cls_k in scan_Banks:
            for j in range(len(arr)):
                scan_Banks[cls_k].append(arr[j])

    raw_peaks = []
    for ep in ("2man", "00", "01"):
        t0 = time.time()
        mos = np.full((h_px, w_px, 3), 242, dtype=np.uint8)
        jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

        def _fetch_t(xy):
            tx, ty = xy
            url = f"https://ktgis.net/kjmapw/kjtilemap/hamamatsu/{ep}/{z}/{tx}/{(1 << z) - ty - 1}.png"
            arr, ok = store.fetch_rgb_tile(url)
            return tx, ty, arr, ok

        with ThreadPoolExecutor(max_workers=28) as ex:
            for tx, ty, arr, ok in ex.map(_fetch_t, jobs):
                if ok:
                    mos[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = arr

        ink = compute_black_ink_patch(mos)
        for cls_k, tmpls in scan_Banks.items():
            best_resp = np.full((h_px, w_px), -1.0, dtype=np.float32)
            for tk in tmpls:
                r_map = fast_zncc_20(ink, tk)
                best_resp = np.maximum(best_resp, r_map)
            mx = maximum_filter(best_resp, size=15)
            # Keep top ~320 peaks per class per epoch inside 100 km²
            mask = (best_resp == mx) & (best_resp >= 0.40)
            ys, xs = np.where(mask)
            scores = best_resp[ys, xs]
            order = np.argsort(-scores)[:320]
            for idx_p in order:
                py, px = int(ys[idx_p]), int(xs[idx_p])
                if py < 32 or py >= h_px - 32 or px < 32 or px >= w_px - 32:
                    continue
                lon, lat = tile_px_to_lonlat(tx0, ty0, float(px), float(py), z)
                x6, y6 = to_6676.transform(lon, lat)
                if not (SQ_6676[0] <= x6 <= SQ_6676[2] and SQ_6676[1] <= y6 <= SQ_6676[3]):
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
        print(f"  [MapScan] epoch={ep} scanned 441 z=16 tiles in {time.time() - t0:.1f}s (peaks={len(raw_peaks)})", flush=True)

    # Cluster peaks within 28 m across epochs & symbol hints -> multi-epoch consensus proposals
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
                    "lat": la,
                    "lon": lo,
                    "region_folder": "hamamatsu",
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

    # Prioritize multi-epoch consensus + top single-epoch detections (up to 900 candidates for GPU batch scoring)
    clusters.sort(key=lambda c: (len(c["epochs_present"]) >= 2, c["max_ncc"]), reverse=True)
    kept = clusters[:900]
    print(f"  [MapScan] Clustered into {len(clusters)} unique sites -> evaluating top {len(kept)} via Dual-Branch GPU ensemble", flush=True)
    return kept


def scan_100km2_1m_lidar_terrain(store: TileStore, to_6676: Transformer) -> list[dict]:
    """Scan strict `1 m` `dem1a_png@z17` Bare-Earth LiDAR across the entire 100 km² square for `⛫` & `∴`."""
    t0 = time.time()
    z = 17
    tx0, tx1 = 115742, 115782
    ty0, ty1 = 51998, 52038
    ntx = tx1 - tx0 + 1  # 41
    nty = ty1 - ty0 + 1  # 41
    # Downsample each 256x256 z17 tile (~0.98m/px) by 4x -> 64x64 (~3.93m/px) seamless 2624x2624 DEM!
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
        # Block-reduce 4x4 via slicing
        sub = np.nanmean(arr.reshape(ts, step_px, ts, step_px), axis=(1, 3))
        return tx, ty, sub

    valid_tiles = 0
    with ThreadPoolExecutor(max_workers=32) as ex:
        for tx, ty, sub in ex.map(_fetch_d, jobs):
            if sub is not None:
                valid_tiles += 1
                dem[(ty - ty0) * ts : (ty - ty0 + 1) * ts, (tx - tx0) * ts : (tx - tx0 + 1) * ts] = sub

    cov = float(np.isfinite(dem).mean())
    print(f"  [LiDARScan] Stitched {valid_tiles}/{len(jobs)} strict z=17 1m dem1a tiles in {time.time() - t0:.1f}s (coverage={cov*100:.1f}%)", flush=True)

    # Cell resolution in meters at lat ~34.772°
    cell_m = (156543.03 * math.cos(math.radians(34.772)) / (1 << z)) * step_px  # ~3.927 m/px
    valid_mask = np.isfinite(dem)
    # Fill tiny interior water voids locally ONLY for derivative stability while masking invalid tiles
    dem_f = np.where(valid_mask, dem, np.nanmedian(dem) if valid_mask.any() else 0.0).astype(np.float32)
    valid_local = uniform_filter(valid_mask.astype(np.float32), size=45) > 0.92

    gy, gx = np.gradient(gaussian_filter(dem_f, 0.7), cell_m, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Multi-scale radial means & prominence
    z_r3 = uniform_filter(dem_f, size=5)    # ~10 m radius
    z_r9 = uniform_filter(dem_f, size=17)   # ~33 m radius
    z_r20 = uniform_filter(dem_f, size=39)  # ~76 m radius
    z_r34 = uniform_filter(dem_f, size=67)  # ~131 m radius

    # Outer ring flatness proxy (std in 130m window minus local mound)
    z2_r34 = uniform_filter(dem_f * dem_f, size=67)
    std_outer = np.sqrt(np.maximum(z2_r34 - z_r34 * z_r34, 0.0))

    # 1. Kofun (`∴`) candidate score: sharp local mound above flat plain/terrace (`prom_130 >= 3.0m`, low background slope)
    prom_33 = z_r3 - z_r9
    prom_130 = z_r3 - z_r34
    bg_slope = uniform_filter(slope_deg, size=55)
    scarp_ring = maximum_filter(slope_deg, size=13)
    kofun_score = (
        valid_local
        * (prom_130 >= 2.8)
        * (prom_33 >= 1.4)
        * (bg_slope <= 11.5)
        * (std_outer <= 9.5)
        * (prom_33 + 0.55 * prom_130 + 0.12 * scarp_ring - 0.35 * bg_slope)
    ).astype(np.float32)

    # 2. Sengoku Mountain Castle (`⛫`) candidate score: flat hilltop/ridge bailey + steep `切岸` scarp + `堀切` ridge-cut saddles!
    sm = gaussian_filter(dem_f, sigma=1.4)
    zy, zx = np.gradient(sm, cell_m, cell_m)
    zyy, zyx = np.gradient(zy, cell_m, cell_m)
    zxy, zxx = np.gradient(zx, cell_m, cell_m)
    tr = zxx + zyy
    det = zxx * zyy - zxy * zyx
    disc = np.sqrt(np.maximum(0.25 * tr * tr - det, 0.0))
    k1 = 0.5 * tr + disc
    k2 = 0.5 * tr - disc
    horikiri_saddle = (np.maximum(-k1 * k2, 0.0) > 0.00014).astype(np.float32)
    horikiri_density_80m = uniform_filter(horikiri_saddle, size=39) * 100.0

    pad_slope = uniform_filter(slope_deg, size=7)
    prom_76 = z_r3 - z_r20
    castle_score = (
        valid_local
        * (prom_76 >= 6.5)
        * (pad_slope <= 13.5)
        * (scarp_ring >= 27.0)
        * (0.45 * prom_76 + 0.35 * (scarp_ring - pad_slope) + 2.4 * horikiri_density_80m)
    ).astype(np.float32)

    proposals = []
    for kind, smap, top_k, nms_px in [
        ("burial_mound", kofun_score, 220, 31),
        ("castle_ruin", castle_score, 220, 35),
    ]:
        mx = maximum_filter(smap, size=nms_px)
        ys, xs = np.where((smap == mx) & (smap > 0.5))
        vals = smap[ys, xs]
        for idx_p in np.argsort(-vals)[:top_k]:
            py, px = int(ys[idx_p]), int(xs[idx_p])
            lon, lat = tile_px_to_lonlat(tx0, ty0, float(px * step_px + 2), float(py * step_px + 2), z)
            x6, y6 = to_6676.transform(lon, lat)
            if not (SQ_6676[0] <= x6 <= SQ_6676[2] and SQ_6676[1] <= y6 <= SQ_6676[3]):
                continue
            proposals.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "region_folder": "hamamatsu",
                    "primary_epoch": "00",
                    "epochs_present": ["dem1a_z17"],
                    "hint_class": kind,
                    "lidar_stage1_score": float(vals[idx_p]),
                    "proposal_source": "lidar_1m",
                }
            )
    print(f"  [LiDARScan] Extracted {len(proposals)} strict 1m LiDAR terrain proposals (`⛫` + `∴`)", flush=True)
    return proposals


def estimate_dist_modern_bldg_m(store: TileStore, lat: float, lon: float) -> float:
    """Estimate distance to nearest modern GSI z=16 building/roof footprint via `std` map dark-gray/orange roof ink."""
    # Also check `experimental_bvmap` viakokudo if available, or fast high-precision GSI `std@z16` building outline check:
    # Let's parse GSI vector tile `experimental_bvmap` z=16 `bldg` MVT if possible, with clean fallback!
    n = 1 << 16
    tx = int((lon + 180.0) / 360.0 * n)
    lr = math.radians(lat)
    ty = int((1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n)
    url = f"https://cyberjapandata.gsi.go.jp/xyz/std/16/{tx}/{ty}.png"
    # Crop 96x96 around target (~180m)
    std_crop = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, 16, 96)
    # On GSI std z=16, building footprints have distinct orange-pink fill (R>235, 195<G<228, 175<B<215) or dark building outlines
    r, g, b = std_crop[..., 0].astype(int), std_crop[..., 1].astype(int), std_crop[..., 2].astype(int)
    bldg_fill = (r >= 235) & (g >= 190) & (g <= 228) & (b >= 170) & (b <= 212) & ((r - b) >= 28)
    ys, xs = np.where(bldg_fill)
    if len(ys) == 0:
        return 99.0
    mpp = 156543.03 * math.cos(lr) / (1 << 16)
    d_px = float(np.min(np.hypot(ys - 48.0, xs - 48.0)))
    return round(min(99.0, d_px * mpp), 1)


def render_4panel_contact_sheet(items: list[dict], store: TileStore, out_path: Path, title: str) -> None:
    """Render 4-column verification contact sheet (`kjmapw` · `GSI std` · `1m LiDAR RRIM` · `Ortho`) for `visual-inspector`."""
    if not items:
        return
    panel_s = 168
    pad = 8
    hdr_h = 34
    row_h = panel_s + 28
    cols = 4
    W = pad + cols * (panel_s + pad)
    H = hdr_h + len(items) * row_h + pad
    canvas = Image.new("RGB", (W, H), (14, 19, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill=(110, 231, 183))

    for r_i, it in enumerate(items):
        y0 = hdr_h + r_i * row_h
        lat, lon = float(it["lat"]), float(it["lon"])
        cls_k = it["predicted_class"]
        lbl = (
            f"#{r_i+1} {CLASS_ICONS[cls_k]} {cls_k} p={it['score']:.3f} "
            f"(map={it['branch_a_prob']:.2f}, lid={it['branch_b_prob']:.2f}) "
            f"({lat:.5f}, {lon:.5f}) ep={','.join(it['epochs_present'])}"
        )
        draw.text((12, y0), lbl, fill=(230, 237, 246))

        std_rgb = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, 16, 224)
        ort_rgb = store.crop_xyz_rgb(
            lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", lat, lon, 16, 224
        )
        panels = [it["_ctx_u8"], std_rgb, it["_rrim_u8"], ort_rgb]
        p_names = [f"1. kjmapw ({it['primary_epoch']})", "2. Modern GSI z16", "3. 1m LiDAR RRIM", "4. Modern Ortho"]
        for c_i, (arr, pn) in enumerate(zip(panels, p_names)):
            x0 = pad + c_i * (panel_s + pad)
            im = Image.fromarray(arr).resize((panel_s, panel_s), Image.Resampling.BILINEAR)
            d_im = ImageDraw.Draw(im)
            c = panel_s // 2
            # Subtle corner reticle that never occludes center symbol/mound!
            d_im.rectangle([c - 18, c - 18, c + 18, c + 18], outline=(244, 63, 94), width=2)
            d_im.rectangle([0, 0, panel_s - 1, 15], fill=(11, 15, 22))
            d_im.text((4, 2), pn, fill=(200, 214, 229))
            canvas.paste(im, (x0, y0 + 18))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)


def run_100km2_sweep(work_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = TileStore(work_dir / "tile_cache")
    with (work_dir / "multimodal_r5_models.pkl").open("rb") as f:
        model_bundle = pickle.load(f)

    ds = json.loads((work_dir / "confirmed_human_dataset.json").read_text())
    mod_cat = json.loads((work_dir / "modern_gsi_osm_catalog.json").read_text())
    wk_path = work_dir / "wikidata_jp_heritage.json"
    wk_cat = json.loads(wk_path.read_text()) if wk_path.exists() else {"castles": [], "kofun": [], "mines": []}

    to_6676 = Transformer.from_crs(4326, 6676, always_xy=True)
    to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)

    # Modern reference catalogs in WGS84
    mod_pts: dict[str, list[tuple[float, float]]] = {"shrine_torii": [], "temple_manji": [], "school_bun": [], "ruins": [], "towers": [], "graves": []}
    for k_src, k_dst in [
        ("shrines", "shrine_torii"),
        ("temples", "temple_manji"),
        ("schools", "school_bun"),
        ("ruins", "ruins"),
        ("towers", "towers"),
        ("graves", "graves"),
    ]:
        for s in mod_cat.get(k_src, []):
            lo, la = (s["lon"], s["lat"]) if "lat" in s else to_wgs.transform(s["x"], s["y"])
            mod_pts[k_dst].append((float(la), float(lo)))

    confirmed_pos = ds["confirmed_sites"]
    rejected_neg = ds["rejected_sites"]

    # Stage 1A + Stage 1B
    map_props = scan_100km2_historical_maps(store, model_bundle, to_6676)
    lid_props = scan_100km2_1m_lidar_terrain(store, to_6676)

    print("[Stage2] Scoring map proposals with 5-fold Dual-Branch Multimodal Detector...", flush=True)
    scored_map = ensemble_predict_candidates(map_props, store, model_bundle, device, strict_1m_for_terrain=False)
    print("[Stage2] Scoring strict 1m LiDAR proposals with 5-fold Dual-Branch Multimodal Detector...", flush=True)
    scored_lid = ensemble_predict_candidates(lid_props, store, model_bundle, device, strict_1m_for_terrain=True)

    all_scored = scored_map + scored_lid

    # Filter & rank novel vanished discoveries across all 6 classes
    novel_discoveries: list[dict] = []
    known_recovered: list[dict] = []

    min_prob_by_cls = {
        "shrine_torii": 0.72,
        "temple_manji": 0.72,
        "school_bun": 0.70,
        "mine_quarry": 0.72,
        "castle_ruin": 0.14,
        "burial_mound": 0.58,
    }

    for c in all_scored:
        la, lo = float(c["lat"]), float(c["lon"])

        # 1. Enforce Human `N`-vote veto within 50 m!
        if any(haversine_m(la, lo, float(n["lat"]), float(n["lon"])) <= 50.0 for n in rejected_neg):
            continue

        # 2. Pick primary predicted class
        if c["proposal_source"] == "lidar_1m":
            # Pure 1m LiDAR scanner only proposes castle_ruin or burial_mound and requires strict 1m dem1a!
            if c["dem_tier"] < 0.99 or c["dem1a_cov"] < 0.85:
                continue
            p_cas_b = c["branch_b_probs"]["castle_ruin"]
            p_kof_b = c["branch_b_probs"]["burial_mound"]
            # Use hint_class from specialized terrain scanner if strong, otherwise higher Branch B terrain probability
            pred_cls = c.get("hint_class") if c.get("hint_class") in ("castle_ruin", "burial_mound") else (
                "castle_ruin" if p_cas_b >= p_kof_b else "burial_mound"
            )
            score = c["probs"][pred_cls]
            lm = c["lidar_metrics"]
            # Enforce physical 1m LiDAR morphology sanity gates + Branch B probability gate!
            if pred_cls == "burial_mound":
                if c["branch_b_probs"]["burial_mound"] < 0.48:
                    continue
                if not (lm["th_100_150_m"] >= 3.0 and lm["outer_iqr_100_150_m"] <= 8.0 and lm["prom_20_40_m"] >= 1.3):
                    continue
            else:
                if c["branch_b_probs"]["castle_ruin"] < 0.45:
                    continue
                if not (lm["scarp_p90_deg"] >= 27.0 and lm["pad_slope_deg"] <= 14.0 and lm["prom_40_70_m"] >= 5.0):
                    continue
        else:
            # Map scanner proposal -> evaluate across 4 copperplate symbol classes (plus secondary terrain check)
            sym_Order = ["shrine_torii", "temple_manji", "school_bun", "mine_quarry"]
            pred_cls = max(sym_Order, key=lambda k: c["probs"][k])
            score = c["probs"][pred_cls]
            # Require strong Branch A copperplate glyph probability as well so terrain alone never hallucinates a map symbol
            if c["branch_a_probs"][pred_cls] < 0.55:
                continue

        if score < min_prob_by_cls[pred_cls]:
            continue

        # 3. Check distance to modern towers (high-voltage pylons mimic crossed strokes!)
        d_tower = min((haversine_m(la, lo, tla, tlo) for tla, tlo in mod_pts["towers"]), default=9999.0)
        if d_tower <= 45.0 and pred_cls in ("mine_quarry", "school_bun", "shrine_torii"):
            continue

        # 4. Check extant modern GSI/OSM status!
        d_shr = min((haversine_m(la, lo, mla, mlo) for mla, mlo in mod_pts["shrine_torii"]), default=9999.0)
        d_tmp = min((haversine_m(la, lo, mla, mlo) for mla, mlo in mod_pts["temple_manji"]), default=9999.0)
        d_sch = min((haversine_m(la, lo, mla, mlo) for mla, mlo in mod_pts["school_bun"]), default=9999.0)

        if pred_cls in ("shrine_torii", "temple_manji"):
            if any(haversine_m(la, lo, cla, clo) <= rad for cla, clo, rad in KNOWN_EXTANT_COMPLEXES):
                continue
            if min(d_shr, d_tmp) <= 185.0:
                known_recovered.append({"lat": la, "lon": lo, "class": pred_cls, "score": score, "reason": "extant_sacred"})
                continue
        elif pred_cls == "school_bun":
            if d_sch <= 220.0:
                known_recovered.append({"lat": la, "lon": lo, "class": pred_cls, "score": score, "reason": "extant_school"})
                continue

        # 5. Check if already in confirmed_human_dataset.json (`<= 60 m`)
        already_human = None
        for p in confirmed_pos:
            if haversine_m(la, lo, float(p["lat"]), float(p["lon"])) <= 60.0:
                already_human = p["id"]
                break
        if already_human is not None:
            known_recovered.append({"lat": la, "lon": lo, "class": pred_cls, "score": score, "reason": f"human_{already_human}"})
            continue

        dist_bldg = estimate_dist_modern_bldg_m(store, la, lo)
        # Reject modern concrete buildings/urban roofs sitting directly on pure LiDAR castle/mound proposals
        if c["proposal_source"] == "lidar_1m" and dist_bldg < 15.0:
            continue

        # Cross-check Wikidata heritage within 150m for optional historical name enrichment
        wk_match = None
        for wk_list in wk_cat.values():
            for w_it in wk_list:
                if abs(la - float(w_it["lat"])) < 0.002 and abs(lo - float(w_it["lon"])) < 0.002:
                    if haversine_m(la, lo, float(w_it["lat"]), float(w_it["lon"])) <= 150.0:
                        wk_match = w_it.get("name")
                        break

        secondary = [
            k for k in CLASSES if k != pred_cls and c["probs"][k] >= 0.58
        ]

        novel_discoveries.append(
            {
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
                "dist_gsi_bldg_m": dist_bldg,
                "dem1a_cov": c["dem1a_cov"],
                "lidar_metrics": c["lidar_metrics"],
                "wikidata_name": wk_match,
                "_ctx_u8": c["_ctx_u8"],
                "_rrim_u8": c["_rrim_u8"],
            }
        )

    # Spatial deduplication across all novel discoveries (`<= 75 m` NMS keeping highest score)
    novel_discoveries.sort(key=lambda d: (len(d["epochs_present"]) >= 2, d["score"]), reverse=True)
    dedup_novel: list[dict] = []
    for cand in novel_discoveries:
        if any(haversine_m(cand["lat"], cand["lon"], kept["lat"], kept["lon"]) <= 75.0 for kept in dedup_novel):
            continue
        dedup_novel.append(cand)

    counts_novel = Counter(d["predicted_class"] for d in dedup_novel)
    print(f"[Sweep] Discovered {len(dedup_novel)} unmapped/vanished sites in 100 km²: {dict(counts_novel)}", flush=True)
    print(f"[Sweep] Also recovered {len(known_recovered)} known/human-confirmed sites during blind scan!", flush=True)

    # Render contact sheets per class group for visual-inspector QA
    sheets_dir = work_dir / "qa_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    sym_top = [d for d in dedup_novel if d["predicted_class"] in ("shrine_torii", "temple_manji", "school_bun", "mine_quarry")][:16]
    ter_top = [d for d in dedup_novel if d["predicted_class"] in ("castle_ruin", "burial_mound")][:16]
    render_4panel_contact_sheet(sym_top, store, sheets_dir / "qa_novel_symbols_100km2.png", "100km2 Novel Vanished Map+LiDAR Symbols (⛩/卍/文/⚒)")
    render_4panel_contact_sheet(ter_top, store, sheets_dir / "qa_novel_terrain_100km2.png", "100km2 Novel 1m LiDAR Castles & Kofun (⛫/∴)")

    # Strip temporary numpy image arrays before JSON export
    clean_export = []
    for idx_d, d in enumerate(dedup_novel, 1):
        row = {k: v for k, v in d.items() if not k.startswith("_")}
        row["discovery_id"] = f"MM5-{idx_d:03d}"
        clean_export.append(row)

    out_json = sanitize_json(
        {
            "schema": "palimpsest_100km2_multimodal_r5_sweep_v1",
            "bounds_epsg6676": SQ_6676,
            "bounds_wgs84": [34.72751, 34.81815, 137.89726, 138.00591],
            "map_proposals_evaluated": len(scored_map),
            "lidar_1m_proposals_evaluated": len(scored_lid),
            "known_or_extant_sites_recovered_in_blind_scan": len(known_recovered),
            "novel_vanished_count": len(clean_export),
            "novel_counts_by_class": dict(counts_novel),
            "discoveries": clean_export,
        }
    )
    out_file = work_dir / "multimodal_r5_100km2_discoveries.json"
    out_file.write_text(json.dumps(out_json, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"[Saved] {out_file} and QA sheets in {sheets_dir}", flush=True)
    return out_json


if __name__ == "__main__":
    wdir = Path(os.environ.get("PALIM_WORKDIR", "/content/palim_r5"))
    run_100km2_sweep(wdir)
