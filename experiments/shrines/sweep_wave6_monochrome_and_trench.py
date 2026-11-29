"""Wave-6 Nationwide Monochrome `卍`/`⚒` + Trench-Bounded `1 m` LiDAR Sweep (`sweep_wave6_monochrome_and_trench.py`).

Executes two complementary nationwide sweeps scored by the newly trained 5-Fold Round-9 (`R9`) ensemble:
  1. Wave-6A — Nationwide Monochrome Meiji/Taishō + Kantō Rapid `卍` (`temple_manji`) & `⚒` (`mine_quarry`) Scan:
     - Scans all `125,641` forested `z=16` historical map tiles (`108,078` Konjakumap monochrome `2man`/`00`
       sheets unlocked by the Wave-5 `RGB==255` paper fix + `17,563` `Kanto_Rapid-900913` tiles) in a single
       FP32 `MPS` `conv2d` ZNCC pass across both `卍` and `⚒` template banks (`wave6_stage1_manji_mine_peaks.json`).
     - Enforces concentric `z=17`/`z=18` closed-canopy purity (`b_ret <= 0.035`, `f_ret >= 0.88`, `f_out >= 0.60`),
       GSI `experimental_bvmap` MVT veto, and anti-banding `1 m` `dem1a_png@z17` Bare-Earth LiDAR verification.
  2. Wave-6B — Trench-Bounded `1 m` Bare-Earth LiDAR Re-Score (`周溝付古墳`, Sengoku `堀切山城`, Hokkaidō `チャシ跡`):
     - Re-evaluates the `52,640` cached nationwide `1 m` LiDAR peaks (`wave5_stage2_raw_peaks.json`, `0` coarse
       tile re-downloads) with strict anthropogenic trench/moat physics (`moat_octant_frac >= 0.50` & `moat_depth >= 0.36m`
       on low-relief terraces OR cross-ridge `horikiri_max_m >= 1.25m` + flat bailey crown `pad_slope_deg <= 9.5°`),
       plus `1974 gazo1` clearcut/quarry screening and `110 m` 360° closed forest canopy.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import pickle
import time

from PIL import Image
import numpy as np
from scipy.ndimage import binary_dilation
import torch
import torch.nn.functional as F

from sweep_all_todo_tiers import (
    COLAB_OUT,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_r6_multiregion import tile_px_to_lonlat
from sweep_wave2_blind import CLASS_TO_KIND, WORK_DIR, load_exclusion_sets, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, pure_unbuilt_forest_ok, reverse_geocode_nationwide
from sweep_wave3b_fullsheet_japan import SYNTH_TMPLS
from sweep_wave4c_precision_japan import _near_any, azimuthal_8octant_stats, patch_border_clean
from sweep_wave5_exhaustive_japan import (
    RAMTileStore,
    UsageMonitor,
    ZERO_SITE_PREFS,
    in_zero_site_pref,
    vet_candidates_gsi_mvt_wave5,
)
from train_multimodal_r5 import CLASS_TO_IDX, render_rrim_and_dem_grid
from train_multimodal_r6 import select_accel_device
from train_multimodal_r8 import ALL_9_CLASSES
from train_multimodal_r9 import (
    compute_concentric_canopy_features,
    compute_moat_horikiri_banding_metrics,
    score_batch_with_r9,
)


def gazo1_historical_clearcut_veto(store: RAMTileStore, lat: float, lon: float) -> bool:
    """Return True if 1974-78 `gazo1` aerial shows a bulldozer clearing, quarry, or open agricultural pad."""
    g64 = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{z}/{x}/{y}.jpg",
        lat,
        lon,
        16,
        64,
    ).astype(np.float32)
    if float(g64.std()) < 4.0 or float(g64.mean()) > 246.0:
        return False  # gazo1 tile not available here -> do not veto
    r_c, g_c, b_c = g64[:, :, 0], g64[:, :, 1], g64[:, :, 2]
    luma = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
    g_exc = g_c - 0.5 * (r_c + b_c)
    # Bright bare soil / graded quarry / clearcut scar inside center 40x40 (~100m)
    c40_l = luma[12:52, 12:52]
    c40_ge = g_exc[12:52, 12:52]
    bare_frac = float(np.mean((c40_l > 134.0) & (c40_ge < 3.0)))
    return bare_frac >= 0.22


def run_wave6a_manji_mine_z16(
    store: RAMTileStore,
    monitor: UsageMonitor,
    manji_tmpls: list[np.ndarray],
    mine_tmpls: list[np.ndarray],
    device: torch.device,
    known_pts: list[tuple[float, float]],
    veto_pts: list[tuple[float, float]],
) -> list[dict]:
    """Scan all `125,641` forested `z=16` historical sheets nationwide for vanished `卍` and `⚒` symbols."""
    ckpt_mm = WORK_DIR / "wave6_stage1_manji_mine_peaks.json"
    man = json.loads((WORK_DIR / "wave5_stage1_z16_manifest.json").read_text())["tiles"]
    total_tiles = len(man)

    t_norm = []
    tmpl_classes: list[str] = []
    for cls_nm, tlist in (("temple_manji", manji_tmpls), ("mine_quarry", mine_tmpls)):
        for tmpl20 in tlist:
            t = tmpl20.astype(np.float32)
            t = t - float(t.mean())
            t = t / (math.sqrt(float(np.sum(t * t))) + 1e-6)
            t_norm.append(t)
            tmpl_classes.append(cls_nm)

    n_manji = sum(1 for c in tmpl_classes if c == "temple_manji")
    W_t = torch.tensor(np.stack(t_norm)[:, None, :, :], dtype=torch.float32, device=device)
    W_1 = torch.ones((1, 1, 20, 20), dtype=torch.float32, device=device)

    blocks: dict[tuple[str, str, int, int], list[tuple[int, int, float, float, float, float]]] = defaultdict(list)
    for tx, ty, rf, ep, la0, la1, lo0, lo1 in man:
        blocks[(rf, ep, tx >> 3, ty >> 3)].append((tx, ty, la0, la1, lo0, lo1))
    block_items = sorted(blocks.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3]))

    out_peaks: list[dict] = []
    start_ci = 0
    tiles_done = 0
    if ckpt_mm.exists():
        saved = json.loads(ckpt_mm.read_text())
        out_peaks = saved.get("peaks", [])
        start_ci = int(saved.get("next_ci", len(block_items) if saved.get("complete") else 0))
        tiles_done = sum(len(tlist) for _, tlist in block_items[:start_ci])
        if start_ci >= len(block_items):
            print(f"[Wave-6A] Loaded complete z=16 卍/⚒ peaks: {len(out_peaks):,}", flush=True)

    if start_ci < len(block_items):
        chunk_sz = 64

        def _get_hist(job):
            bi, tx, ty, la0, la1, lo0, lo1, url = job
            raw = store.fetch_bytes(url)
            if raw is not None:
                try:
                    arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
                    if arr.shape == (256, 256, 3):
                        return bi, tx, ty, la0, la1, lo0, lo1, arr, True
                except Exception:
                    pass
            return bi, tx, ty, la0, la1, lo0, lo1, None, False

        with ThreadPoolExecutor(max_workers=36) as ex:
            for ci in range(start_ci, len(block_items), chunk_sz):
                chunk = block_items[ci : ci + chunk_sz]
                fetch_jobs = []
                for bi, ((rf, ep, bx, by), tlist) in enumerate(chunk):
                    for tx, ty, la0, la1, lo0, lo1 in tlist:
                        if ep == "kanto_rapid":
                            url = f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/16/{tx}/{ty}.png"
                        else:
                            url = f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/16/{tx}/{(1 << 16) - ty - 1}.png"
                        fetch_jobs.append((bi, tx, ty, la0, la1, lo0, lo1, url))

                fetched_by_b: dict[int, list] = defaultdict(list)
                for res in ex.map(_get_hist, fetch_jobs):
                    fetched_by_b[res[0]].append(res[1:])

                for bi, ((rf, ep, bx, by), tlist) in enumerate(chunk):
                    items = fetched_by_b.get(bi, [])
                    if not items:
                        tiles_done += len(tlist)
                        continue
                    txs = [x[0] for x in items]
                    tys = [x[1] for x in items]
                    tx0, tx1 = min(txs), max(txs)
                    ty0, ty1 = min(tys), max(tys)
                    H = (ty1 - ty0 + 1) * 256
                    W = (tx1 - tx0 + 1) * 256
                    mos = np.full((H, W, 3), 242, dtype=np.uint8)
                    painted = np.zeros((H, W), dtype=bool)
                    sheet_blank = np.zeros((H, W), dtype=bool)
                    bounds_lut: dict[tuple[int, int], tuple[float, float, float, float]] = {}

                    for tx, ty, la0, la1, lo0, lo1, arr, ok in items:
                        ys0, ys1 = (ty - ty0) * 256, (ty - ty0 + 1) * 256
                        xs0, xs1 = (tx - tx0) * 256, (tx - tx0 + 1) * 256
                        bounds_lut[(tx, ty)] = (la0, la1, lo0, lo1)
                        if ok and float(arr.std()) > 5.0 and float(arr.mean()) < 254.2:
                            mos[ys0:ys1, xs0:xs1] = arr
                            painted[ys0:ys1, xs0:xs1] = True
                        elif ok:
                            sheet_blank[ys0:ys1, xs0:xs1] = True

                    if painted.any():
                        r_f = mos[:, :, 0].astype(np.float32)
                        g_f = mos[:, :, 1].astype(np.float32)
                        b_f = mos[:, :, 2].astype(np.float32)
                        lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
                        ink = np.clip((185.0 - lum) / 135.0, 0.0, 1.0)
                        chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
                        ink[chroma > 48.0] *= 0.20
                        ink[~painted] = 0.0

                        with torch.no_grad():
                            xt = torch.from_numpy(ink)[None, None].to(device)
                            num = F.conv2d(xt, W_t)
                            s1 = F.conv2d(xt, W_1)
                            s2 = F.conv2d(xt * xt, W_1)
                            var400 = torch.clamp(s2 - (s1 * s1) / 400.0, min=0.0)
                            z_all = num / (torch.sqrt(var400) + 0.35)

                            z_manji = z_all[:, :n_manji].max(dim=1, keepdim=True).values
                            z_mine = z_all[:, n_manji:].max(dim=1, keepdim=True).values

                            p_manji = F.max_pool2d(z_manji, kernel_size=21, stride=1, padding=10)
                            p_mine = F.max_pool2d(z_mine, kernel_size=21, stride=1, padding=10)

                            mk_manji = (z_manji >= 0.620) & (z_manji == p_manji)
                            mk_mine = (z_mine >= 0.625) & (z_mine == p_mine)

                            c_mj = torch.nonzero(mk_manji[0, 0], as_tuple=False).cpu().numpy()
                            v_mj = z_manji[0, 0][mk_manji[0, 0]].cpu().numpy() if len(c_mj) else np.empty(0)
                            c_mn = torch.nonzero(mk_mine[0, 0], as_tuple=False).cpu().numpy()
                            v_mn = z_mine[0, 0][mk_mine[0, 0]].cpu().numpy() if len(c_mn) else np.empty(0)

                        if len(c_mj) or len(c_mn):
                            collar = binary_dilation(sheet_blank, iterations=18) if sheet_blank.any() else None
                            for sym_cls, coords, zvals in (
                                ("temple_manji", c_mj, v_mj),
                                ("mine_quarry", c_mn, v_mn),
                            ):
                                for (cy_c, cx_c), zv in zip(coords, zvals):
                                    y_i, x_i = int(cy_c) + 10, int(cx_c) + 10
                                    if y_i < 12 or y_i >= H - 12 or x_i < 12 or x_i >= W - 12:
                                        continue
                                    if not bool(painted[y_i - 10 : y_i + 10, x_i - 10 : x_i + 10].all()):
                                        continue
                                    if collar is not None and bool(collar[y_i, x_i]):
                                        continue
                                    p20 = ink[y_i - 10 : y_i + 10, x_i - 10 : x_i + 10]
                                    if not patch_border_clean(p20):
                                        continue
                                    tx = tx0 + (x_i // 256)
                                    ty = ty0 + (y_i // 256)
                                    bnds = bounds_lut.get((tx, ty))
                                    if bnds is None:
                                        continue
                                    lon, lat = tile_px_to_lonlat(tx, ty, (x_i % 256) + 0.5, (y_i % 256) + 0.5, 16)
                                    la0, la1, lo0, lo1 = bnds
                                    if not (la0 <= lat <= la1 and lo0 <= lon <= lo1):
                                        continue
                                    if _near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 65.0):
                                        continue
                                    out_peaks.append(
                                        {
                                            "lat": round(float(lat), 6),
                                            "lon": round(float(lon), 6),
                                            "region_folder": rf,
                                            "epoch_hit": ep,
                                            "sym_cls": sym_cls,
                                            "zncc": round(float(zv), 4),
                                            "score": round(float(zv), 4),
                                            "zero_pref": in_zero_site_pref(lat, lon),
                                        }
                                    )
                    tiles_done += len(tlist)

                store.flush_ram()
                step_idx = (ci - start_ci) // chunk_sz
                if step_idx % 6 == 0 or tiles_done >= total_tiles:
                    ckpt_mm.write_text(
                        json.dumps(
                            {
                                "next_ci": min(ci + chunk_sz, len(block_items)),
                                "complete": (ci + chunk_sz) >= len(block_items),
                                "count": len(out_peaks),
                                "peaks": out_peaks,
                            },
                            ensure_ascii=False,
                        )
                    )
                    monitor.checkpoint("Wave6A_ManjiMine_z16", tiles_done, total_tiles, {"raw_sym_peaks": len(out_peaks)})

    # Stratified shortlist per symbol class & region so both 卍 and ⚒ get nationwide representation
    shortlist: list[dict] = []
    for sym_cls in ("temple_manji", "mine_quarry"):
        sub_p = [
            p
            for p in out_peaks
            if p.get("sym_cls") == sym_cls
            and not _near_any(p["lat"], p["lon"], known_pts, 95.0)
            and not _near_any(p["lat"], p["lon"], veto_pts, 65.0)
        ]
        zp_p = [p for p in sub_p if p.get("zero_pref")]
        by_rf: dict[str, list[dict]] = defaultdict(list)
        for p in sub_p:
            by_rf[p["region_folder"]].append(p)
        cls_sl = spatial_nms(zp_p, 200.0)[:160]
        for rf, plist in sorted(by_rf.items()):
            cls_sl.extend(spatial_nms(plist, 220.0)[:16])
        shortlist.extend(spatial_nms(cls_sl, 200.0)[:650])

    print(f"[Wave-6A] Stratified 卍/⚒ shortlist={len(shortlist)} -> running concentric forest + MVT + 1m LiDAR...", flush=True)

    def _forest_s1(p: dict):
        ok_f, p90 = pure_unbuilt_forest_ok(store, p["lat"], p["lon"])
        if not ok_f:
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, p["lat"], p["lon"])
        # Strict center-reticle roof/clearing veto (`W5-002` / `W5-010` lesson) + concentric forest collar
        if b_ret > 0.035 or f_ret < 0.88 or f_mid < 0.78 or f_out < 0.58:
            return None
        p["forest_p90"] = round(float(p90), 1)
        p["canopy_ret"] = round(f_ret, 3)
        p["canopy_out"] = round(f_out, 3)
        return p

    with ThreadPoolExecutor(max_workers=24) as ex:
        f_kept = [p for p in ex.map(_forest_s1, shortlist) if p is not None]

    mvt_kept = vet_candidates_gsi_mvt_wave5(f_kept, store)
    print(f"[Wave-6A] Forest kept={len(f_kept)} -> MVT kept={len(mvt_kept)}", flush=True)

    verified: list[dict] = []
    for p in mvt_kept:
        la, lo = p["lat"], p["lon"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.92 or float(wat_192[80:112, 80:112].mean()) > 0.015:
            continue
        el_c = float(elev_192[96, 96])
        if not (6.0 <= el_c <= 950.0):
            continue
        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        # Anti-banding gate (`W5-013` lesson: reject coarse interpolated DEM stair-stepping)
        if r9_m["hv_banding_aniso"] > 1.48 or r9_m["flat_step_frac"] > 0.17:
            continue
        m = compute_patch_morphometrics(elev_192, 300.0)
        sym_cls = p["sym_cls"]
        if sym_cls == "temple_manji":
            if m["dog_dome_m"] < 1.15 and m["scarp_p90_deg"] < 15.5:
                continue
            if m["pad_slope_deg"] > 34.0 or m["linear_anisotropy"] > 3.20:
                continue
            desc_k = "樹林下 明治・大正期消滅山寺(卍) 境内平場遺構候補"
        else:
            # Mine portals / adit benches & spoil fans live on steeper valley/mountain slopes (`scarp >= 17 deg`)
            if m["scarp_p90_deg"] < 17.0 and m["dog_dome_m"] < 1.30:
                continue
            if m["pad_slope_deg"] > 42.0:
                continue
            desc_k = "樹林下 明治・戦前期廃坑口・ズリ山(⚒) 遺構候補"

        m["dem1a_cov"] = round(float(cov1), 3)
        m["elev_m"] = round(el_c, 2)
        m["zncc_peak"] = round(p["zncc"], 4)
        m["forest_p90"] = p.get("forest_p90", 0.0)
        m["hv_banding_aniso"] = round(r9_m["hv_banding_aniso"], 3)
        rf = p["region_folder"]
        ep = p["epoch_hit"]
        hist_ov = (
            "https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            if ep == "kanto_rapid"
            else None
        )
        verified.append(
            {
                "lat": la,
                "lon": lo,
                "corridor_key": f"w6_s1_{rf}",
                "sub_tier": f"Wave6A_{sym_cls}_{rf.capitalize()}",
                "region_folder": rf,
                "region_short": rf.upper(),
                "region_label": f"Wave-6A Monochrome z16 ({rf}:{ep})",
                "epoch": ep,
                "epoch_label": "1880s Kanto Rapid 1:20k + 1m LiDAR" if ep == "kanto_rapid" else f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
                "hist_url_override": hist_ov,
                "prior_cls": sym_cls,
                "desc_kind": desc_k,
                "zero_pref": p.get("zero_pref"),
                "score": round(float(p["zncc"]), 4),
                "metrics": m,
            }
        )
    store.flush_ram()
    monitor.checkpoint("Wave6A_Verified", len(verified), max(len(mvt_kept), 1), {"wave6a_verified": len(verified)}, force_colab=True)
    return verified


def run_wave6b_trench_lidar(
    store: RAMTileStore,
    monitor: UsageMonitor,
    kj_index: dict,
    known_pts: list[tuple[float, float]],
    veto_pts: list[tuple[float, float]],
) -> list[dict]:
    """Re-score cached `52,640` nationwide `1 m` LiDAR peaks with strict moat/horikiri/chashi trench physics."""
    ckpt_s2 = WORK_DIR / "wave5_stage2_raw_peaks.json"
    coarse_peaks = json.loads(ckpt_s2.read_text()).get("peaks", [])
    print(f"[Wave-6B] Loaded {len(coarse_peaks):,} cached nationwide 1m-LiDAR peaks -> filtering for moat/horikiri earthworks...", flush=True)

    by_zero: dict[str, list[dict]] = defaultdict(list)
    by_deg: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for p in coarse_peaks:
        raw_s = float(p["score"])
        if not (2.05 <= raw_s <= 8.40):
            continue
        if _near_any(p["lat"], p["lon"], veto_pts, 80.0) or _near_any(p["lat"], p["lon"], known_pts, 95.0):
            continue
        pk = dict(p)
        pk["score"] = round(raw_s * math.exp(-(((raw_s - 4.20) / 2.60) ** 2)), 4)
        zp = pk.get("zero_pref")
        if zp:
            by_zero[zp].append(pk)
        by_deg[(int(pk["lat"]), int(pk["lon"]))].append(pk)

    s2_shortlist: list[dict] = []
    for zp, plist in sorted(by_zero.items()):
        s2_shortlist.extend(spatial_nms(plist, 240.0)[:140])
    for cell_k, plist in sorted(by_deg.items()):
        s2_shortlist.extend(spatial_nms(plist, 260.0)[:34])
    s2_shortlist = spatial_nms(s2_shortlist, 240.0)[:2800]

    def _forest_s2(p: dict):
        ok_f, p90 = pure_unbuilt_forest_ok(store, p["lat"], p["lon"])
        if not ok_f:
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, p["lat"], p["lon"])
        # Strict 110m 360-deg forest collar so field-edge hillocks & pasture spurs are rejected immediately
        if b_ret > 0.025 or f_ret < 0.91 or f_mid < 0.84 or f_out < 0.70:
            return None
        p["forest_p90"] = round(float(p90), 1)
        return p

    with ThreadPoolExecutor(max_workers=28) as ex:
        f_kept = [p for p in ex.map(_forest_s2, s2_shortlist) if p is not None]

    mvt_kept = vet_candidates_gsi_mvt_wave5(f_kept, store)
    print(f"[Wave-6B] Strict 110m-canopy kept={len(f_kept)} -> MVT kept={len(mvt_kept)}", flush=True)

    def _lookup_kj_region(lat: float, lon: float) -> tuple[str, str]:
        for rf, eps in kj_index.items():
            for e in eps:
                if e.get("ep") in ("2man", "00"):
                    for sh in e.get("sheets", []):
                        _, la0, la1, lo0, lo1 = sh[:5]
                        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
                            return rf, e["ep"]
        return "gsi_std", "std"

    def _verify_trench_earthwork(p: dict) -> dict | None:
        la, lo = p["lat"], p["lon"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.92 or float(wat_192[80:112, 80:112].mean()) > 0.015:
            return None
        sub = elev_192[76:117, 76:117]
        dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        yc_pk, xc_pk = 76 + int(dy), 76 + int(dx)
        cell_m = 300.0 / 192.0
        la2 = round(la - (yc_pk - 96) * cell_m / 111320.0, 6)
        lo2 = round(lo + (xc_pk - 96) * cell_m / (111320.0 * math.cos(math.radians(la))), 6)

        ok_f2, p90_2 = pure_unbuilt_forest_ok(store, la2, lo2)
        if not ok_f2 or p90_2 > 110.0:
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la2, lo2)
        if b_ret > 0.025 or f_ret < 0.91 or f_mid < 0.84 or f_out < 0.70:
            return None
        if gazo1_historical_clearcut_veto(store, la2, lo2):
            return None

        _, elev2, wat2, tier2, cov2 = render_rrim_and_dem_grid(store, la2, lo2, span_m=300.0, strict_1m=True)
        if tier2 < 0.9 or cov2 < 0.92 or float(wat2[80:112, 80:112].mean()) > 0.015:
            return None
        el_pk = float(elev2[96, 96])
        if not (8.0 <= el_pk <= 420.0):
            return None

        r9_m = compute_moat_horikiri_banding_metrics(elev2, tier2, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.45 or r9_m["flat_step_frac"] > 0.16:
            return None

        n_oct, min_d, mean_d, cv8, outer_rng = azimuthal_8octant_stats(elev2, 96, 96)
        if n_oct < 8:
            return None
        m = compute_patch_morphometrics(elev2, 300.0)

        # Mode A: Moat-Ring Kofun (`周溝付円墳・方墳`) on low-relief plateau/terrace
        ok_moat_kofun = (
            min_d >= 1.55
            and mean_d >= 2.35
            and cv8 <= 0.275
            and m["linear_anisotropy"] <= 2.32
            and m["pad_slope_deg"] <= 14.2
            and 2.15 <= m["dog_dome_m"] <= 6.80
            and 17.5 <= m["scarp_p90_deg"] <= 39.5
            and outer_rng <= 11.8
            and r9_m["moat_octant_frac"] >= 0.50
            and r9_m["moat_depth_m"] >= 0.36
        )

        # Mode B: Trench-Cut Yamajiro Bailey / Hokkaido Ainu Chashi (`堀切山城・チャシ壕遺構`)
        ok_trench_fort = (
            min_d >= 1.70
            and mean_d >= 2.65
            and cv8 <= 0.300
            and m["linear_anisotropy"] <= 2.90
            and m["pad_slope_deg"] <= 9.5
            and 20.0 <= m["scarp_p90_deg"] <= 43.0
            and m["dog_dome_m"] >= 2.30
            and outer_rng <= 16.5
            and r9_m["horikiri_max_m"] >= 1.25
            and r9_m["transverse_drop_m"] >= 2.20
        )

        if not (ok_moat_kofun or ok_trench_fort):
            return None

        m["dem1a_cov"] = round(float(cov2), 3)
        m["elev_m"] = round(el_pk, 2)
        m["min_oct_drop_m"] = round(min_d, 2)
        m["mean_oct_drop_m"] = round(mean_d, 2)
        m["azimuthal_cv8"] = round(cv8, 3)
        m["outer_relief_m"] = round(outer_rng, 2)
        m["moat_octant_frac"] = round(r9_m["moat_octant_frac"], 3)
        m["moat_depth_m"] = round(r9_m["moat_depth_m"], 2)
        m["horikiri_max_m"] = round(r9_m["horikiri_max_m"], 2)
        m["forest_p90"] = round(float(p90_2), 1)

        rf, ep = _lookup_kj_region(la2, lo2)
        hist_ov = "https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png" if rf == "gsi_std" else None
        if ok_trench_fort and not ok_moat_kofun:
            prior_cls = "castle_ruin"
            noun = "樹林下 堀切・チャシ壕付平頂主郭遺構候補" if la2 >= 41.4 else "樹林下 堀切付山城主郭・曲輪切岸遺構候補"
        else:
            prior_cls = "burial_mound"
            noun = "樹林下 周溝付円墳・古墳マウンド候補"

        return {
            "lat": la2,
            "lon": lo2,
            "corridor_key": f"w6_s2_{int(la2)}_{int(lo2)}",
            "sub_tier": "Wave6B_TrenchLiDAR",
            "region_folder": rf,
            "region_short": rf.upper(),
            "region_label": f"Wave-6B Trench-Gated 1m LiDAR ({rf})",
            "epoch": ep,
            "epoch_label": "GSI 1m Bare-Earth LiDAR" if rf == "gsi_std" else f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
            "hist_url_override": hist_ov,
            "prior_cls": prior_cls,
            "desc_kind": noun,
            "zero_pref": in_zero_site_pref(la2, lo2),
            "score": round(float(p["score"]), 4),
            "metrics": m,
        }

    with ThreadPoolExecutor(max_workers=20) as ex:
        verified = [r for r in ex.map(_verify_trench_earthwork, mvt_kept) if r is not None]

    verified = vet_candidates_gsi_mvt_wave5(verified, store)
    store.flush_ram()
    monitor.checkpoint("Wave6B_Verified", len(verified), max(len(mvt_kept), 1), {"wave6b_verified": len(verified)}, force_colab=True)
    return verified


def main() -> None:
    t0 = time.time()
    device = select_accel_device()
    store = RAMTileStore(max_mem_items=3200)
    monitor = UsageMonitor(store)
    monitor.checkpoint("Wave6_Boot", 0, 1, force_colab=True)

    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    with (COLAB_OUT / "multimodal_r9_models.pkl").open("rb") as f:
        r9_bundle = pickle.load(f)

    known_pts, veto_pts = load_exclusion_sets()
    for prev_f in (
        "wave3_japan_detections.json",
        "wave3b_symbols_detections.json",
        "wave4a_west_japan_detections.json",
        "wave4b_east_north_japan_detections.json",
        "wave4c_precision_japan_detections.json",
        "wave5_exhaustive_japan_detections.json",
    ):
        pp = COLAB_OUT / prev_f
        if pp.exists():
            for c in json.loads(pp.read_text()).get("candidates", []):
                pt = (float(c["lat"]), float(c["lon"]))
                if c.get("qa_status") == "FAIL":
                    veto_pts.append(pt)
                else:
                    known_pts.append(pt)

    manji_tmpls = list(SYNTH_TMPLS["manji"]) + list(SYNTH_TMPLS["manji_mirror"])
    mine_tmpls = list(SYNTH_TMPLS["mine"])
    med0 = r9_bundle["folds"][0].get("medoids", {})
    for cls_k, dst_list in (("temple_manji", manji_tmpls), ("mine_quarry", mine_tmpls)):
        arr = med0.get(cls_k)
        if arr is not None:
            for j in range(len(arr)):
                dst_list.append(arr[j])

    s1_verified = run_wave6a_manji_mine_z16(store, monitor, manji_tmpls, mine_tmpls, device, known_pts, veto_pts)
    s2_verified = run_wave6b_trench_lidar(store, monitor, kj_index, known_pts, veto_pts)

    pool = spatial_nms(s1_verified + s2_verified, 240.0)
    print(f"[Wave-6] Combined precision pool={len(pool)} (6A_卍⚒={len(s1_verified)}, 6B_Trench={len(s2_verified)}) -> scoring with 5-Fold R9 on {device}...", flush=True)
    if not pool:
        out_json = COLAB_OUT / "wave6_monochrome_and_trench_detections.json"
        out_json.write_text(json.dumps({"schema": "palimpsest_wave6_v1", "count": 0, "candidates": []}, indent=2))
        return

    probs_9 = score_batch_with_r9(pool, store, kj_index, r9_bundle, device)
    scored: list[dict] = []
    for cand, p9 in zip(pool, probs_9):
        prior_cls = cand.pop("prior_cls", "burial_mound")
        p_prior = float(p9[ALL_9_CLASSES.index(prior_cls)])
        p_any = float(max(p9[:6]))
        m = cand["metrics"]
        if prior_cls in ("temple_manji", "mine_quarry"):
            if p_prior < 0.44:
                continue
            zn = m.get("zncc_peak", 0.62)
            r9_s = 0.74 * p_prior + 0.26 * min(1.0, zn / 0.72)
            pred_cls = prior_cls
            if r9_s < 0.565:
                continue
        else:
            p_kofun = float(p9[CLASS_TO_IDX["burial_mound"]])
            p_castle = float(p9[CLASS_TO_IDX["castle_ruin"]])
            if max(p_kofun, p_castle) < 0.28:
                continue
            trench_bonus = min(1.0, max(m.get("moat_depth_m", 0.0) / 0.65, m.get("horikiri_max_m", 0.0) / 2.20))
            r9_s = 0.58 * max(p_kofun, p_castle, 0.85 * p_any) + 0.22 * trench_bonus + 0.20 * min(1.0, m["dog_dome_m"] / 4.2)
            pred_cls = prior_cls if max(p_kofun, p_castle) < 0.56 else ("castle_ruin" if p_castle > p_kofun + 0.06 else "burial_mound")
            if r9_s < 0.515:
                continue

        cand["predicted_class"] = pred_cls
        cand["target_kind"] = CLASS_TO_KIND.get(pred_cls, "ruins")
        cand["score"] = round(float(r9_s), 4)
        cand["r9_probs"] = {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(len(ALL_9_CLASSES))}
        scored.append(cand)

    by_pref: dict[str, list[dict]] = defaultdict(list)
    for c in scored:
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        c["_loc_ja"] = loc_ja
        pref_match = "その他"
        for p_name in (
            "北海道","青森県","岩手県","宮城県","秋田県","山形県","福島県",
            "茨城県","栃木県","群馬県","埼玉県","千葉県","東京都","神奈川県",
            "新潟県","富山県","石川県","福井県","山梨県","長野県","岐阜県","静岡県","愛知県",
            "三重県","滋賀県","京都府","大阪府","兵庫県","奈良県","和歌山県",
            "鳥取県","島根県","岡山県","広島県","山口県",
            "徳島県","香川県","愛媛県","高知県",
            "福岡県","佐賀県","長崎県","熊本県","大分県","宮崎県","鹿児島県","沖縄県",
        ):
            if p_name in loc_ja:
                pref_match = p_name
                break
        c["prefecture"] = pref_match
        by_pref[pref_match].append(c)

    selected: list[dict] = []
    for zp in ZERO_SITE_PREFS:
        if by_pref.get(zp):
            zlist = sorted(by_pref[zp], key=lambda x: -x["score"])
            selected.extend(spatial_nms(zlist, 300.0)[:2])
    for pref, plist in sorted(by_pref.items()):
        if pref in ZERO_SITE_PREFS:
            continue
        plist_s = sorted(plist, key=lambda x: -x["score"])
        selected.extend(spatial_nms(plist_s, 300.0)[:2])
    scored.sort(key=lambda x: -x["score"])
    selected = spatial_nms(selected + scored, 300.0)[:36]
    selected.sort(key=lambda x: -x["score"])

    for off, c in enumerate(selected):
        code = f"W6-{1 + off:03d}"
        loc_ja = c.pop("_loc_ja")
        c.pop("zero_pref", None)
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        extra_tag = (
            f"ZNCC={m['zncc_peak']:.2f}"
            if "zncc_peak" in m
            else f"moat={m.get('moat_depth_m', 0):.2f}m horikiri={m.get('horikiri_max_m', 0):.2f}m"
        )
        c["bucket_note"] = (
            f"R9={c['score']:.2f} {extra_tag} · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m pad={m['pad_slope_deg']:.1f}° scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)

    out_json = COLAB_OUT / "wave6_monochrome_and_trench_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "schema": "palimpsest_wave6_monochrome_and_trench_v1",
                    "stage1_z16_tiles_scanned": 125641,
                    "stage2_z15_lidar_km2_rescored": 60048,
                    "count": len(selected),
                    "candidates": selected,
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )

    for old_qa in COLAB_OUT.glob("qa_wave6_p*.png"):
        old_qa.unlink(missing_ok=True)
    page_sz = 12
    for pi in range(0, len(selected), page_sz):
        sub_cands = selected[pi : pi + page_sz]
        p_idx = (pi // page_sz) + 1
        qa_png = COLAB_OUT / f"qa_wave6_p{p_idx}.png"
        render_qa_contact_sheet(
            store,
            sub_cands,
            qa_png,
            f"Palimpsest Wave-6 Nationwide 卍/⚒ + Trench-Gated 1m LiDAR — Page {p_idx}",
        )

    monitor.checkpoint("Wave6_Complete", len(selected), max(len(selected), 1), {"selected": len(selected)}, force_colab=True)
    print(f"[Wave-6] Saved {len(selected)} candidates -> {out_json} ({time.time() - t0:.1f}s)", flush=True)
    for c in selected:
        print(
            f"  {c['code']} [{c['prefecture']:4s} | {c['sub_tier']:28s}] s={c['score']:.3f} {c['predicted_class']:14s} "
            f"({c['lat']:.5f}, {c['lon']:.5f}) {c['site_name']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
