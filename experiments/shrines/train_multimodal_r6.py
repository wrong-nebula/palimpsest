"""Round-6 Hardened 6-Class Dual-Branch Multimodal Detector (`train_multimodal_r6.py`).

Upgrades `train_multimodal_r5.py` with:
  1. Branch A Map Stroke-Termination & Kanji/Road-Crossing Veto Features (`+8` -> `46` base + `18` stamp = `64`-d):
     - Distinguishes genuine `⚒` mine picks (strokes terminate inside `r <= 9 px`) from road X-crossings
       (`diag_outer_continuation` in `r = 10..18 px`) and `夂`-radical place-name kanji (`久/努/各` inside
       horizontal/vertical kanji text bands with high internal stroke-transition crowding).
     - Adds periodic `∴` tea-stipple ring detection + modern GSI `std@z16` land-use context.
  2. Branch B `1 m` LiDAR Closed-Contour `360°` Basal Isolation & `山城` Fortification Features (`+10` -> `53`-d):
     - 8-sector azimuthal drop (`min_8sector_drop_35m`, `min_8sector_drop_65m`, `max_8sector_rise_65m`,
       `closed_contour_frac_65m`) cleanly separates true `360°` isolated `円墳`/`前方後円墳` tumuli from
       attached natural ridge noses/spurs.
     - `kirigishi_wrap_frac` + `plateau_width_frac` cleanly separates compact fortified Sengoku `山城`
       `曲輪` baileys from broad Makinohara-style upland tea-plantation plateaus.
  3. Clean Separation of Ground Truth vs Auxiliary R6 Training Bank:
     - Keeps `confirmed_human_dataset.json` (`724` human votes: `627` pos/neg) 100% pure & untouched.
     - Loads `r6_augmented_training_bank.json` (`40` QA-diagnosed `100 km²` wide-area hard negatives +
       `visual-inspector`-verified `1 m` Bare-Earth LiDAR Sengoku `山城` exemplars).
     - Evaluates 5-fold `100 m` spatially-grouped CV across:
       (a) Full R6 Expanded Dataset,
       (b) Strict Original `627` Human-Voted Benchmark (exact apple-to-apple vs R5), and
       (c) Out-of-fold rejection rate on the `40` wide-area `100 km²` false positives.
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
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

from train_multimodal_r5 import (
    CLASSES,
    CLASS_ICONS,
    CLASS_TO_IDX,
    GlyphMicroCNN,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SYNCRETIC_CASTLE_SHRINE_CODES,
    SYNTH_TMPLS,
    TileStore,
    build_fold_stamp_banks,
    build_spatial_clusters,
    compute_black_ink_patch,
    compute_metrics_table,
    compute_stamp_bank_features,
    extract_base_map_features,
    extract_lidar_morphology_features,
    masked_bce_loss,
    norm_patch20,
    render_rrim_and_dem_grid,
    sanitize_json,
    seed_everything,
)

BASE_MAP_DIM_R6 = 46   # 38 R5 + 8 stroke-termination / kanji-band / modern-landuse features
LIDAR_MORPH_DIM_R6 = 53  # 43 R5 + 10 8-sector closed-contour isolation & yamajiro defense features


def extract_r6_extra_map_features(glyph_rgb: np.ndarray, ink64: np.ndarray, mod_std_rgb: np.ndarray) -> np.ndarray:
    """Compute 8 targeted map veto features against `夂`-kanji, road X-crossings, and tea-stipple clutter."""
    cy, cx = 32, 32
    # 1-2: Outer diagonal continuation (r = 10..18 px) vs center pick strokes
    diag_out_pts = []
    for r in range(10, 19):
        diag_out_pts.extend(
            [
                ink64[cy - r, cx - r],
                ink64[cy - r, cx + r],
                ink64[cy + r, cx - r],
                ink64[cy + r, cx + r],
            ]
        )
    diag_outer_cont = float(np.mean(diag_out_pts))
    c20 = ink64[cy - 10 : cy + 10, cx - 10 : cx + 10]
    pick_core = float(0.5 * (c20[3:8, 3:8].mean() + c20[3:8, 12:17].mean()) + c20[8:15, 7:13].mean())
    pick_term_contrast = pick_core - 1.75 * diag_outer_cont

    # 3-4: Horizontal & vertical place-name kanji string bands outside the center 18x18 box
    center_18_sum = float(ink64[cy - 9 : cy + 9, cx - 9 : cx + 9].sum())
    h_band = float((ink64[cy - 8 : cy + 8, cx - 28 : cx + 28].sum() - center_18_sum) / max(1.0, 16 * 56 - 18 * 18))
    v_band = float((ink64[cy - 28 : cy + 28, cx - 8 : cx + 8].sum() - center_18_sum) / max(1.0, 56 * 16 - 18 * 18))

    # 5: Internal kanji stroke-crowding (binary ink transitions along rows+cols inside 18x18)
    b18 = (ink64[cy - 9 : cy + 9, cx - 9 : cx + 9] > 0.24).astype(np.float32)
    row_trans = float(np.abs(np.diff(b18, axis=1)).mean())
    col_trans = float(np.abs(np.diff(b18, axis=0)).mean())
    kanji_crowding = row_trans + col_trans

    # 6: Periodic tea-plantation 3-dot (`∴`) stipple score in surrounding ring (r = 16 px)
    tk_d3 = SYNTH_TMPLS["dots3"][0]
    tk_norm = math.sqrt(float(np.sum(tk_d3 * tk_d3))) + 1e-6
    ring_d3 = []
    for dy, dx in [(-16, 0), (16, 0), (0, -16), (0, 16), (-12, -12), (-12, 12), (12, -12), (12, 12)]:
        p20 = norm_patch20(ink64[cy + dy - 10 : cy + dy + 10, cx + dx - 10 : cx + dx + 10])
        ring_d3.append(float(np.sum(p20 * tk_d3) / tk_norm))
    tea_stipple_ring = float(np.mean(ring_d3))

    # 7-8: Modern GSI std@z16 land-use cues (buildings/roads at center, green orchard/tea/golf tint in context)
    mc = mod_std_rgb[96:128, 96:128].astype(np.float32)
    bldg_mask = (mc[..., 0] >= 235) & (mc[..., 1] >= 190) & (mc[..., 1] <= 228) & (mc[..., 2] >= 170) & ((mc[..., 0] - mc[..., 2]) >= 28)
    mod_bldg_frac = float(bldg_mask.mean())

    m_ring = mod_std_rgb[48:176, 48:176].astype(np.float32)
    # GSI std green vegetation/orchard/golf/tea symbol pixels have G noticeably above R & B
    green_tint = float(((m_ring[..., 1] - np.maximum(m_ring[..., 0], m_ring[..., 2])) >= 14.0).mean())

    return np.array(
        [
            diag_outer_cont,
            pick_term_contrast,
            h_band,
            v_band,
            kanji_crowding,
            tea_stipple_ring,
            mod_bldg_frac,
            green_tint,
        ],
        dtype=np.float32,
    )


def extract_r6_extra_lidar_features(elev_192: np.ndarray, dem_tier: float, span_m: float = 300.0) -> np.ndarray:
    """Compute 10 closed-contour `360°` basal isolation & `山城` kuruwa/kirigishi defensive features."""
    if dem_tier <= 0.0:
        return np.zeros(10, dtype=np.float32)

    h, w = elev_192.shape
    cell_m = span_m / float(h)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr_m = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) * cell_m
    theta = np.arctan2(yy - cy, xx - cx)  # [-pi, pi]

    gy, gx = np.gradient(gaussian_filter(elev_192, 0.8), cell_m, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    z_c_med = float(np.median(elev_192[rr_m <= 14.0]))
    z_p90_15 = float(np.percentile(elev_192[rr_m <= 15.0], 90))
    pad_sl_12 = float(np.median(slope_deg[rr_m <= 12.0]))

    z_40_70 = float(np.median(elev_192[(rr_m >= 40.0) & (rr_m < 70.0)]))
    prom_40_70 = z_p90_15 - z_40_70
    outer_vals = elev_192[(rr_m >= 100.0) & (rr_m < 148.0)]
    th_100_150 = z_p90_15 - float(np.median(outer_vals))
    q25, q75 = np.percentile(outer_vals, [25, 75])
    outer_iqr_100_150 = float(q75 - q25)

    # Partition azimuth into 8 45-degree sectors
    sec_idx = np.floor((theta + math.pi) / (math.pi / 4.0)).astype(int) % 8
    drops_35 = []
    drops_65 = []
    rises_65 = []
    kirigishi_sectors = 0

    for s in range(8):
        ms_35 = (sec_idx == s) & (rr_m >= 22.0) & (rr_m <= 45.0)
        ms_65 = (sec_idx == s) & (rr_m >= 40.0) & (rr_m <= 75.0)
        ms_sc = (sec_idx == s) & (rr_m >= 16.0) & (rr_m <= 48.0)
        if ms_35.any():
            drops_35.append(z_p90_15 - float(np.median(elev_192[ms_35])))
        if ms_65.any():
            drops_65.append(z_p90_15 - float(np.median(elev_192[ms_65])))
            rises_65.append(float(np.percentile(elev_192[ms_65], 85)) - z_p90_15)
        if ms_sc.any() and float(np.percentile(slope_deg[ms_sc], 85)) >= 27.0:
            kirigishi_sectors += 1

    min_drop_35 = float(min(drops_35)) if drops_35 else 0.0
    min_drop_65 = float(min(drops_65)) if drops_65 else 0.0
    max_rise_65 = float(max(rises_65)) if rises_65 else 0.0
    closed_frac_35 = float(sum(1 for d in drops_35 if d >= 1.0) / max(1, len(drops_35)))
    closed_frac_65 = float(sum(1 for d in drops_65 if d >= 1.8) / max(1, len(drops_65)))
    kirigishi_wrap = float(kirigishi_sectors / 8.0)

    # Broad agricultural/tea plateau detector: fraction of r=35..95m within +-2.5m of center elevation
    m_plat = (rr_m >= 35.0) & (rr_m <= 95.0)
    plateau_width_frac = float((np.abs(elev_192[m_plat] - z_c_med) <= 2.5).mean())

    # Concentric kuruwa step contrast (center bailey vs obi-kuruwa bench vs lower slope)
    z_bench = float(np.median(elev_192[(rr_m >= 20.0) & (rr_m <= 38.0)]))
    kuruwa_step = float(min(z_c_med - z_bench, z_bench - z_40_70))

    strict_kofun_iso = float(
        th_100_150 >= 3.0 and outer_iqr_100_150 <= 8.0 and closed_frac_65 >= 0.75 and max_rise_65 <= 1.2
    )
    strict_yamajiro_def = float(
        prom_40_70 >= 6.0 and pad_sl_12 <= 13.5 and kirigishi_wrap >= 0.50 and plateau_width_frac <= 0.42
    )

    return np.nan_to_num(
        np.array(
            [
                min_drop_35,
                min_drop_65,
                max_rise_65,
                closed_frac_35,
                closed_frac_65,
                kirigishi_wrap,
                plateau_width_frac,
                kuruwa_step,
                strict_kofun_iso,
                strict_yamajiro_def,
            ],
            dtype=np.float32,
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def extract_single_record_r6(rec: dict, store: TileStore, kj_index: dict, strict_1m: bool = False):
    rf = rec.get("region_folder", "hamamatsu")
    ep = rec.get("epoch") or rec.get("primary_epoch", "00")
    z_hist = 16
    for e in kj_index.get(rf, []):
        if e["ep"] == ep:
            z_hist = int(e["z"])
            break
    lat, lon = float(rec["lat"]), float(rec["lon"])

    def kj_url(z: int, x: int, y: int) -> str:
        return f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"

    if z_hist == 16:
        glyph_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=64)
        ctx_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=224)
    else:
        g32 = store.crop_xyz_rgb(kj_url, lat, lon, z=z_hist, size=32)
        glyph_rgb = zoom(g32, (2.0, 2.0, 1.0), order=1).clip(0, 255).astype(np.uint8)
        c112 = store.crop_xyz_rgb(kj_url, lat, lon, z=z_hist, size=112)
        ctx_rgb = zoom(c112, (2.0, 2.0, 1.0), order=1).clip(0, 255).astype(np.uint8)

    mod_std_rgb = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, z=16, size=224
    )

    ink64 = compute_black_ink_patch(glyph_rgb)
    glyph_4 = np.concatenate([glyph_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, ink64[None, :, :]], axis=0)
    bm38, jit_p = extract_base_map_features(glyph_rgb, ink64, ctx_rgb)
    bm_extra8 = extract_r6_extra_map_features(glyph_rgb, ink64, mod_std_rgb)
    base_map_46 = np.concatenate([bm38, bm_extra8], axis=0)

    rrim_rgb, elev_192, wat_192, dem_tier, dem1a_cov = render_rrim_and_dem_grid(
        store, lat, lon, span_m=300.0, strict_1m=strict_1m
    )
    lf43 = extract_lidar_morphology_features(elev_192, wat_192, dem_tier, dem1a_cov, span_m=300.0)
    lf_extra10 = extract_r6_extra_lidar_features(elev_192, dem_tier, span_m=300.0)
    lidar_53 = np.concatenate([lf43, lf_extra10], axis=0)
    return glyph_4, ctx_rgb, rrim_rgb, base_map_46, jit_p, lidar_53


def extract_r6_dataset(work_dir: Path, store: TileStore) -> dict:
    cache_npz = work_dir / "dataset_r6_multimodal_v1.npz"
    ds_human = json.loads((work_dir / "confirmed_human_dataset.json").read_text())
    bank_r6 = json.loads((work_dir / "r6_augmented_training_bank.json").read_text())
    kj_index = json.loads((work_dir / "kjmap_index.json").read_text())

    human_records = ds_human["confirmed_sites"] + ds_human["rejected_sites"]
    n_human = len(human_records)
    aux_negs = bank_r6["wide_area_hard_negatives"]
    aux_castles = bank_r6["verified_yamajiro_exemplars"]
    records = human_records + aux_negs + aux_castles
    n = len(records)

    print(
        f"[Dataset R6] Total={n} examples: {n_human} pure human ({len(ds_human['confirmed_sites'])} pos + "
        f"{len(ds_human['rejected_sites'])} neg) + {len(aux_negs)} wide-area MM5 hard negs + "
        f"{len(aux_castles)} QA-verified 1m-LiDAR Yamajiro exemplars",
        flush=True,
    )

    if cache_npz.exists():
        z = np.load(cache_npz, allow_pickle=False)
        if len(z["y"]) == n and z["base_map_f"].shape[1] == BASE_MAP_DIM_R6 and z["lidar_f"].shape[1] == LIDAR_MORPH_DIM_R6:
            print(f"[Dataset R6] Loaded cached tensors from {cache_npz}", flush=True)
            return {
                "records": records,
                "n_human": n_human,
                "n_aux_neg": len(aux_negs),
                "n_aux_castle": len(aux_castles),
                "glyph_4ch": z["glyph_4ch"],
                "ctx_u8": z["ctx_u8"],
                "rrim_u8": z["rrim_u8"],
                "base_map_f": z["base_map_f"],
                "jit_patches": z["jit_patches"],
                "lidar_f": z["lidar_f"],
                "y": z["y"],
                "m_fused": z["m_fused"],
                "m_map": z["m_map"],
                "m_lidar": z["m_lidar"],
            }

    t0 = time.time()
    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    base_map_f = np.zeros((n, BASE_MAP_DIM_R6), dtype=np.float32)
    jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
    lidar_f = np.zeros((n, LIDAR_MORPH_DIM_R6), dtype=np.float32)

    def _proc(idx_r):
        i, r = idx_r
        return i, *extract_single_record_r6(r, store, kj_index, strict_1m=False)

    with ThreadPoolExecutor(max_workers=28) as ex:
        for cnt, res in enumerate(ex.map(_proc, enumerate(records)), 1):
            i, g4, cx_u, rr_u, bmf, jp, lf = res
            glyph_4ch[i] = g4
            ctx_u8[i] = cx_u
            rrim_u8[i] = rr_u
            base_map_f[i] = bmf
            jit_patches[i] = jp
            lidar_f[i] = lf
            if cnt % 120 == 0 or cnt == n:
                print(f"  extracted {cnt}/{n} R6 multimodal samples ({time.time() - t0:.1f}s)", flush=True)

    y = np.zeros((n, 6), dtype=np.float32)
    m_fused = np.ones((n, 6), dtype=np.float32)
    m_map = np.ones((n, 6), dtype=np.float32)
    m_lidar = np.ones((n, 6), dtype=np.float32)

    for i, r in enumerate(records):
        ev_mod = r.get("evidence_modality", "")
        if r["is_positive"]:
            c_idx = CLASS_TO_IDX[r["confirmed_class"]]
            y[i, c_idx] = 1.0
            for sec in r.get("secondary_classes") or []:
                if sec in CLASS_TO_IDX:
                    y[i, CLASS_TO_IDX[sec]] = 1.0
            if r.get("code") in SYNCRETIC_CASTLE_SHRINE_CODES and r["confirmed_class"] == "shrine_torii":
                m_fused[i, CLASS_TO_IDX["castle_ruin"]] = 0.0
                m_lidar[i, CLASS_TO_IDX["castle_ruin"]] = 0.0
            ink_center = float(base_map_f[i, 34])
            if ev_mod == "lidar_relief" or (
                r["confirmed_class"] in ("castle_ruin", "burial_mound")
                and ev_mod != "map_symbol+lidar_relief"
                and ink_center < 0.032
            ):
                m_map[i, c_idx] = 0.0
            if r["confirmed_class"] == "school_bun":
                m_lidar[i, CLASS_TO_IDX["school_bun"]] = 0.20
        if lidar_f[i, 0] <= 0.0:
            m_lidar[i, :] = 0.0

    np.savez_compressed(
        cache_npz,
        glyph_4ch=glyph_4ch,
        ctx_u8=ctx_u8,
        rrim_u8=rrim_u8,
        base_map_f=base_map_f,
        jit_patches=jit_patches,
        lidar_f=lidar_f,
        y=y,
        m_fused=m_fused,
        m_map=m_map,
        m_lidar=m_lidar,
    )
    return {
        "records": records,
        "n_human": n_human,
        "n_aux_neg": len(aux_negs),
        "n_aux_castle": len(aux_castles),
        "glyph_4ch": glyph_4ch,
        "ctx_u8": ctx_u8,
        "rrim_u8": rrim_u8,
        "base_map_f": base_map_f,
        "jit_patches": jit_patches,
        "lidar_f": lidar_f,
        "y": y,
        "m_fused": m_fused,
        "m_map": m_map,
        "m_lidar": m_lidar,
    }


def select_accel_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


CONCENTRIC_VIS_DIM = 1536  # 256 (L3 core) + 256 (L3 ring) + 512 (L4 core) + 512 (L4 global)


def extract_concentric_resnet18_features(
    imgs_u8: np.ndarray,
    device: torch.device,
    flip_inv: bool = False,
) -> np.ndarray:
    """Extract 1536-d concentric spatial-pyramid embeddings from ImageNet ResNet18 in a single pass."""
    n = len(imgs_u8)
    if n == 0:
        return np.zeros((0, CONCENTRIC_VIS_DIM), dtype=np.float32)

    rn = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    stem_to_l3 = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool, rn.layer1, rn.layer2, rn.layer3)
    l4 = rn.layer4

    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device)[None, ...]
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device)[None, ...]

    def _encode_batch(x_t: torch.Tensor) -> torch.Tensor:
        h3 = stem_to_l3(x_t)  # (B, 256, 14, 14)
        h4 = l4(h3)           # (B, 512, 7, 7)
        c3_core = h3[:, :, 5:9, 5:9].mean(dim=(2, 3))
        c3_ring = (h3.sum(dim=(2, 3)) - h3[:, :, 4:10, 4:10].sum(dim=(2, 3))) / 160.0
        c4_core = h4[:, :, 2:5, 2:5].mean(dim=(2, 3))
        c4_glob = h4.mean(dim=(2, 3))
        return torch.cat([c3_core, c3_ring, c4_core, c4_glob], dim=1)

    out_chunks = []
    with torch.no_grad():
        for i in range(0, n, 64):
            arr = imgs_u8[i : i + 64].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            xt = (torch.from_numpy(arr).to(device) - mean_t) / std_t
            emb = _encode_batch(xt)
            if flip_inv:
                emb = 0.5 * (emb + _encode_batch(torch.flip(xt, dims=[3])))
            out_chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(out_chunks, axis=0)


class DualBranchR6Net(nn.Module):
    """Modality-Aware Dual-Branch R6 Network (`GlyphMicroCNN` + Concentric ResNet18 Pyramid + Tabular MLPs)."""

    def __init__(self, d_map_tab: int, d_lidar_tab: int, d_vis: int = CONCENTRIC_VIS_DIM, n_classes: int = 6):
        super().__init__()
        self.glyph_cnn = GlyphMicroCNN(128)
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(d_vis),
            nn.Dropout(0.25),
            nn.Linear(d_vis, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )
        self.map_tab_mlp = nn.Sequential(
            nn.Linear(d_map_tab, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.map_fuse = nn.Sequential(
            nn.Linear(128 + 192 + 128, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.head_map = nn.Linear(192, n_classes)

        self.rrim_proj = nn.Sequential(
            nn.LayerNorm(d_vis),
            nn.Dropout(0.25),
            nn.Linear(d_vis, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )
        self.lidar_tab_mlp = nn.Sequential(
            nn.Linear(d_lidar_tab, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.lidar_fuse = nn.Sequential(
            nn.Linear(192 + 128, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.head_lidar = nn.Linear(192, n_classes)

        self.gate_net = nn.Sequential(
            nn.Linear(192 * 3 + 2, 128),
            nn.GELU(),
            nn.Linear(128, n_classes),
            nn.Sigmoid(),
        )
        self.joint_mlp = nn.Sequential(
            nn.Linear(192 * 3, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, n_classes),
        )

    def forward(
        self,
        x_glyph: torch.Tensor,
        v_ctx: torch.Tensor,
        f_map: torch.Tensor,
        v_rrim: torch.Tensor,
        f_lidar: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        zm = self.map_fuse(torch.cat([self.glyph_cnn(x_glyph), self.ctx_proj(v_ctx), self.map_tab_mlp(f_map)], dim=1))
        zl = self.lidar_fuse(torch.cat([self.rrim_proj(v_rrim), self.lidar_tab_mlp(f_lidar)], dim=1))
        lm = self.head_map(zm)
        ll = self.head_lidar(zl)

        dem_info = f_lidar[:, :2]
        inter = zm * zl
        gate = self.gate_net(torch.cat([zm, zl, inter, dem_info], dim=1))
        lj = self.joint_mlp(torch.cat([zm, zl, inter], dim=1))
        logits_fused = 0.55 * lj + 0.45 * (gate * lm + (1.0 - gate) * ll)
        return {
            "logits_fused": logits_fused,
            "logits_map": lm,
            "logits_lidar": ll,
            "gate_map_weight": gate,
        }


class R6Dataset(Dataset):
    def __init__(
        self,
        glyph_4ch: np.ndarray,
        v_ctx: np.ndarray,
        f_map: np.ndarray,
        v_rrim: np.ndarray,
        f_lidar: np.ndarray,
        y: np.ndarray | None = None,
        m_fused: np.ndarray | None = None,
        m_map: np.ndarray | None = None,
        m_lidar: np.ndarray | None = None,
        augment: bool = False,
    ):
        self.glyph_4ch = glyph_4ch
        self.v_ctx = v_ctx
        self.f_map = f_map
        self.v_rrim = v_rrim
        self.f_lidar = f_lidar
        self.y = y
        self.m_fused = m_fused
        self.m_map = m_map
        self.m_lidar = m_lidar
        self.augment = augment

    def __len__(self) -> int:
        return len(self.glyph_4ch)

    def __getitem__(self, idx: int):
        g = self.glyph_4ch[idx].copy()
        vc = self.v_ctx[idx].copy()
        vr = self.v_rrim[idx].copy()
        if self.augment:
            dy = int(np.random.randint(-2, 3))
            dx = int(np.random.randint(-2, 3))
            g = np.roll(np.roll(g, dy, axis=1), dx, axis=2)
            scale_c = float(np.random.uniform(0.93, 1.07))
            g[:3] = np.clip(g[:3] * scale_c, 0.0, 1.0)
            vc = vc + np.random.normal(0.0, 0.02, size=vc.shape).astype(np.float32)
            vr = vr + np.random.normal(0.0, 0.02, size=vr.shape).astype(np.float32)

        item = {
            "x_glyph": torch.from_numpy(g),
            "v_ctx": torch.from_numpy(vc),
            "f_map": torch.from_numpy(self.f_map[idx]),
            "v_rrim": torch.from_numpy(vr),
            "f_lidar": torch.from_numpy(self.f_lidar[idx]),
        }
        if self.y is not None:
            item["y"] = torch.from_numpy(self.y[idx])
            item["m_fused"] = torch.from_numpy(self.m_fused[idx])
            item["m_map"] = torch.from_numpy(self.m_map[idx])
            item["m_lidar"] = torch.from_numpy(self.m_lidar[idx])
        return item


def fit_tabular_specialist_r6(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mask_tr: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
) -> tuple[list[tuple], np.ndarray]:
    """Pure-Cython GradientBoosting + ExtraTrees specialist (zero libomp contention on macOS/Linux)."""
    models_per_cls = []
    va_probs = np.zeros((len(X_va), 6), dtype=np.float32)
    for c in range(6):
        valid = mask_tr[:, c] > 0.25
        Xc = np.nan_to_num(X_tr[valid], nan=0.0, posinf=0.0, neginf=0.0)
        yc = (y_tr[valid, c] > 0.5).astype(int)
        if len(np.unique(yc)) < 2:
            models_per_cls.append((None, None))
            continue
        pos_rate = float(yc.mean())
        pos_w = float(np.clip((1.0 - pos_rate) / max(pos_rate, 1e-3), 1.0, 7.0))
        sw = np.where(yc == 1, pos_w, 1.0).astype(np.float32)
        gb = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.055,
            subsample=0.85,
            min_samples_leaf=6,
            random_state=seed + c,
        )
        et = ExtraTreesClassifier(
            n_estimators=280,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=seed + 100 + c,
        )
        gb.fit(Xc, yc, sample_weight=sw)
        et.fit(Xc, yc)
        Xva_clean = np.nan_to_num(X_va, nan=0.0, posinf=0.0, neginf=0.0)
        p_gb = gb.predict_proba(Xva_clean)[:, 1]
        p_et = et.predict_proba(Xva_clean)[:, 1]
        va_probs[:, c] = (0.52 * p_gb + 0.48 * p_et).astype(np.float32)
        models_per_cls.append((gb, et))
    return models_per_cls, va_probs


def train_dual_fold_r6(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    glyph_4ch: np.ndarray,
    v_ctx: np.ndarray,
    f_map_scaled: np.ndarray,
    v_rrim: np.ndarray,
    f_lidar_scaled: np.ndarray,
    y: np.ndarray,
    m_fused: np.ndarray,
    m_map: np.ndarray,
    m_lidar: np.ndarray,
    device: torch.device,
    epochs: int = 28,
) -> tuple[DualBranchR6Net, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train DualBranchR6Net jointly and return OOF fused, map-head, lidar-head, and gate probabilities."""
    ds_tr = R6Dataset(
        glyph_4ch[tr_idx],
        v_ctx[tr_idx],
        f_map_scaled[tr_idx],
        v_rrim[tr_idx],
        f_lidar_scaled[tr_idx],
        y[tr_idx],
        m_fused[tr_idx],
        m_map[tr_idx],
        m_lidar[tr_idx],
        augment=True,
    )
    ds_va = R6Dataset(
        glyph_4ch[va_idx],
        v_ctx[va_idx],
        f_map_scaled[va_idx],
        v_rrim[va_idx],
        f_lidar_scaled[va_idx],
        augment=False,
    )
    dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False)

    pos_cnt = np.maximum((y[tr_idx] * m_fused[tr_idx]).sum(axis=0), 1.0)
    neg_cnt = np.maximum(((1.0 - y[tr_idx]) * m_fused[tr_idx]).sum(axis=0), 1.0)
    pw = torch.tensor(np.clip(np.sqrt(neg_cnt / pos_cnt), 1.0, 5.5), dtype=torch.float32, device=device)

    model = DualBranchR6Net(f_map_scaled.shape[1], f_lidar_scaled.shape[1], CONCENTRIC_VIS_DIM, n_classes=6).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8.5e-4, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    for _ in range(epochs):
        model.train()
        for batch in dl_tr:
            xg = batch["x_glyph"].to(device)
            vc = batch["v_ctx"].to(device)
            fm = batch["f_map"].to(device)
            vr = batch["v_rrim"].to(device)
            fl = batch["f_lidar"].to(device)
            yt = batch["y"].to(device)
            mf = batch["m_fused"].to(device)
            mm = batch["m_map"].to(device)
            ml = batch["m_lidar"].to(device)

            opt.zero_grad(set_to_none=True)
            out = model(xg, vc, fm, vr, fl)
            loss = (
                masked_bce_loss(out["logits_fused"], yt, mf, pw)
                + 0.45 * masked_bce_loss(out["logits_map"], yt, mm, pw)
                + 0.45 * masked_bce_loss(out["logits_lidar"], yt, ml, pw)
            )
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    p_fus, p_map, p_lid, p_gt = [], [], [], []
    with torch.no_grad():
        for batch in dl_va:
            out = model(
                batch["x_glyph"].to(device),
                batch["v_ctx"].to(device),
                batch["f_map"].to(device),
                batch["v_rrim"].to(device),
                batch["f_lidar"].to(device),
            )
            p_fus.append(torch.sigmoid(out["logits_fused"]).cpu().numpy())
            p_map.append(torch.sigmoid(out["logits_map"]).cpu().numpy())
            p_lid.append(torch.sigmoid(out["logits_lidar"]).cpu().numpy())
            p_gt.append(out["gate_map_weight"].cpu().numpy())
    return (
        model,
        np.concatenate(p_fus, axis=0),
        np.concatenate(p_map, axis=0),
        np.concatenate(p_lid, axis=0),
        np.concatenate(p_gt, axis=0),
    )


def run_r6_training_and_evaluation(work_dir: Path) -> dict:
    seed_everything(42)
    device = select_accel_device()
    dev_label = torch.cuda.get_device_name(0) if device.type == "cuda" else ("Apple Silicon MPS" if device.type == "mps" else "CPU")
    print(f"[Train R6] Device: {device} ({dev_label})", flush=True)

    store = TileStore(work_dir / "tile_cache")
    data = extract_r6_dataset(work_dir, store)
    records = data["records"]
    n_human = data["n_human"]
    n_aux_neg = data["n_aux_neg"]
    n_aux_castle = data["n_aux_castle"]

    glyph_4ch = data["glyph_4ch"]
    ctx_u8 = data["ctx_u8"]
    rrim_u8 = data["rrim_u8"]
    base_map_f = data["base_map_f"]
    jit_patches = data["jit_patches"]
    lidar_f = data["lidar_f"]
    y = data["y"]
    m_fused = data["m_fused"]
    m_map = data["m_map"]
    m_lidar = data["m_lidar"]

    n = len(records)
    t_vis = time.time()
    v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)
    print(f"[VisPyramid R6] Extracted 1536-d concentric ResNet18 pyramids for {n} sites in {time.time() - t_vis:.1f}s", flush=True)

    groups = build_spatial_clusters(records, radius_m=100.0)
    strat_y = np.array(
        [CLASS_TO_IDX[r["confirmed_class"]] + 1 if r["is_positive"] else 0 for r in records],
        dtype=np.int64,
    )
    print(f"[CV R6] 100m spatial clusters: {len(np.unique(groups))} unique physical locations across {n} examples", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(np.zeros(n), strat_y, groups))

    oof_branch_a = np.zeros((n, 6), dtype=np.float32)
    oof_branch_b = np.zeros((n, 6), dtype=np.float32)
    oof_nn_dual = np.zeros((n, 6), dtype=np.float32)
    oof_nn_map_all = np.zeros((n, 6), dtype=np.float32)
    oof_nn_lid_all = np.zeros((n, 6), dtype=np.float32)
    oof_tab_map_all = np.zeros((n, 6), dtype=np.float32)
    oof_tab_lid_all = np.zeros((n, 6), dtype=np.float32)
    oof_tab_jnt_all = np.zeros((n, 6), dtype=np.float32)
    oof_gate_weights = np.zeros((n, 6), dtype=np.float32)

    fold_bundles = []
    # Convex modality-aware routing weights: [nn_fused, nn_map, nn_lid, tab_map, tab_lid, tab_joint]
    routing_matrix = np.array(
        [
            [0.35, 0.00, 0.00, 0.35, 0.00, 0.30],  # shrine_torii
            [0.35, 0.00, 0.00, 0.35, 0.00, 0.30],  # temple_manji
            [0.35, 0.00, 0.00, 0.35, 0.00, 0.30],  # school_bun
            [0.35, 0.00, 0.00, 0.35, 0.00, 0.30],  # mine_quarry
            [0.18, 0.00, 0.36, 0.00, 0.40, 0.06],  # castle_ruin (strictly zero 2D map specialist!)
            [0.18, 0.00, 0.36, 0.00, 0.40, 0.06],  # burial_mound (strictly zero 2D map specialist!)
        ],
        dtype=np.float32,
    )

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        t_f = time.time()
        pos_banks, neg_bank, medoids = build_fold_stamp_banks(tr_idx, records, jit_patches, m_map)
        sb_tr = compute_stamp_bank_features(jit_patches[tr_idx], pos_banks, neg_bank)
        sb_va = compute_stamp_bank_features(jit_patches[va_idx], pos_banks, neg_bank)

        f_map_tr_raw = np.concatenate([base_map_f[tr_idx], sb_tr], axis=1)
        f_map_va_raw = np.concatenate([base_map_f[va_idx], sb_va], axis=1)
        f_lid_tr_raw = lidar_f[tr_idx]
        f_lid_va_raw = lidar_f[va_idx]

        sc_map = StandardScaler().fit(f_map_tr_raw)
        sc_lid = StandardScaler().fit(f_lid_tr_raw)
        f_map_all = np.zeros((n, f_map_tr_raw.shape[1]), dtype=np.float32)
        f_lid_all = np.zeros((n, f_lid_tr_raw.shape[1]), dtype=np.float32)
        f_map_all[tr_idx] = np.clip(sc_map.transform(f_map_tr_raw), -6.0, 6.0)
        f_map_all[va_idx] = np.clip(sc_map.transform(f_map_va_raw), -6.0, 6.0)
        f_lid_all[tr_idx] = np.clip(sc_lid.transform(f_lid_tr_raw), -6.0, 6.0)
        f_lid_all[va_idx] = np.clip(sc_lid.transform(f_lid_va_raw), -6.0, 6.0)

        # Joint Dual-Branch Neural Net + Branch A / Branch B / Joint Modality-Gated Tabular Specialists
        net_dual, p_nn_dual, p_nn_map, p_nn_lid, p_gates = train_dual_fold_r6(
            tr_idx, va_idx, glyph_4ch, v_ctx, f_map_all, v_rrim, f_lid_all,
            y, m_fused, m_map, m_lidar, device=device, epochs=28,
        )
        oof_nn_dual[va_idx] = p_nn_dual
        oof_nn_map_all[va_idx] = p_nn_map
        oof_nn_lid_all[va_idx] = p_nn_lid
        oof_gate_weights[va_idx] = p_gates

        tab_map_models, p_tab_map = fit_tabular_specialist_r6(
            f_map_tr_raw, y[tr_idx], m_map[tr_idx], f_map_va_raw, seed=100 + fold_i
        )
        oof_tab_map_all[va_idx] = p_tab_map
        oof_branch_a[va_idx] = 0.50 * p_nn_map + 0.50 * p_tab_map

        tab_lid_models, p_tab_lid = fit_tabular_specialist_r6(
            f_lid_tr_raw, y[tr_idx], m_lidar[tr_idx], f_lid_va_raw, seed=200 + fold_i
        )
        oof_tab_lid_all[va_idx] = p_tab_lid
        oof_branch_b[va_idx] = 0.50 * p_nn_lid + 0.50 * p_tab_lid

        X_tr_joint = np.concatenate([f_map_tr_raw, f_lid_tr_raw], axis=1)
        X_va_joint = np.concatenate([f_map_va_raw, f_lid_va_raw], axis=1)
        joint_tab_models, p_tab_joint = fit_tabular_specialist_r6(
            X_tr_joint, y[tr_idx], m_fused[tr_idx], X_va_joint, seed=300 + fold_i
        )
        oof_tab_jnt_all[va_idx] = p_tab_joint

        fold_bundles.append(
            {
                "fold": fold_i,
                "state_dict": {k: v.cpu() for k, v in net_dual.state_dict().items()},
                "sc_map_mean": sc_map.mean_.astype(np.float32),
                "sc_map_scale": sc_map.scale_.astype(np.float32),
                "sc_lid_mean": sc_lid.mean_.astype(np.float32),
                "sc_lid_scale": sc_lid.scale_.astype(np.float32),
                "pos_banks": pos_banks,
                "neg_bank": neg_bank,
                "medoids": medoids,
                "map_tab_models": tab_map_models,
                "lid_tab_models": tab_lid_models,
                "joint_tab_models": joint_tab_models,
            }
        )
        print(f"  [Fold {fold_i + 1}/5] finished in {time.time() - t_f:.1f}s (val={len(va_idx)})", flush=True)

    # Convex Modality-Aware Routing (zero 2D map contamination on 3D LiDAR relief classes; uninflated [0,1] scale)
    oof_proposed = np.zeros((n, 6), dtype=np.float32)
    meta_weights = {}
    for c, cls_name in enumerate(CLASSES):
        w = routing_matrix[c]
        comp_stack = np.column_stack(
            [
                oof_nn_dual[:, c],
                oof_nn_map_all[:, c],
                oof_nn_lid_all[:, c],
                oof_tab_map_all[:, c],
                oof_tab_lid_all[:, c],
                oof_tab_jnt_all[:, c],
            ]
        )
        oof_proposed[:, c] = (comp_stack @ w).astype(np.float32)
        meta_weights[cls_name] = {
            "mode": "convex_modality_routing_v6",
            "components": ["nn_fused", "nn_map", "nn_lidar", "tab_map", "tab_lidar", "tab_joint"],
            "weights": [round(float(x), 4) for x in w],
        }

    # Evaluate (A) Full R6 Expanded Dataset, (B) Strict Original 627 Human Dataset, (C) 40 Wide-Area Hard Negatives
    metrics_r6_full = {
        "1_branch_a_map_only": compute_metrics_table(y, m_fused, oof_branch_a),
        "2_branch_b_1m_lidar_only": compute_metrics_table(y, m_fused, oof_branch_b),
        "3_dual_branch_neural_only": compute_metrics_table(y, m_fused, oof_nn_dual),
        "4_proposed_r6_modality_aware_dual_branch": compute_metrics_table(y, m_fused, oof_proposed),
    }
    metrics_strict_627_human = compute_metrics_table(y[:n_human], m_fused[:n_human], oof_proposed[:n_human])

    # Out-of-fold rejection rate on the 40 MM5 wide-area false positives!
    hn_slice = slice(n_human, n_human + n_aux_neg)
    hn_records = records[hn_slice]
    hn_oof = oof_proposed[hn_slice]
    hn_rejected_50 = 0
    hn_rejected_sweep = 0
    hn_by_fp_cls: dict[str, list[bool]] = {}
    sweep_thr_by_cls = {
        "shrine_torii": 0.62,
        "temple_manji": 0.62,
        "school_bun": 0.62,
        "mine_quarry": 0.64,
        "castle_ruin": 0.46,
        "burial_mound": 0.54,
    }
    for r_hn, p_row in zip(hn_records, hn_oof):
        fp_cls = r_hn.get("false_positive_class", "mine_quarry")
        c_i = CLASS_TO_IDX[fp_cls]
        sup_50 = float(p_row[c_i]) < 0.50
        sup_sw = float(p_row[c_i]) < sweep_thr_by_cls[fp_cls]
        if sup_50:
            hn_rejected_50 += 1
        if sup_sw:
            hn_rejected_sweep += 1
        hn_by_fp_cls.setdefault(fp_cls, []).append(sup_sw)

    report = sanitize_json(
        {
            "schema": "palimpsest_multimodal_r6_eval_v1",
            "dataset_summary": {
                "total_examples": n,
                "pure_human_examples": n_human,
                "wide_area_mm5_hard_negatives": n_aux_neg,
                "verified_1m_lidar_yamajiro_exemplars": n_aux_castle,
                "spatial_clusters_100m": int(len(np.unique(groups))),
                "positives_by_class": {c: int(y[:, i].sum()) for i, c in enumerate(CLASSES)},
            },
            "learned_modality_gate_map_weights_by_class": {
                c: round(float(oof_gate_weights[y[:, i] > 0.5, i].mean()), 4) for i, c in enumerate(CLASSES)
            },
            "ablation_5fold_spatial_cv_r6_expanded": metrics_r6_full,
            "strict_627_human_benchmark_oof": metrics_strict_627_human,
            "wide_area_40_mm5_fp_suppression_oof": {
                "suppressed_at_sweep_threshold": hn_rejected_sweep,
                "suppressed_at_p50": hn_rejected_50,
                "total_wide_area_fps": n_aux_neg,
                "suppression_rate_sweep_threshold": round(hn_rejected_sweep / max(1, n_aux_neg), 4),
                "suppression_rate_p50": round(hn_rejected_50 / max(1, n_aux_neg), 4),
                "by_original_fp_class": {
                    k: f"{sum(v)}/{len(v)}" for k, v in hn_by_fp_cls.items()
                },
            },
            "meta_calibrator_weights": meta_weights,
        }
    )

    rep_path = work_dir / "multimodal_r6_eval_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    mdl_path = work_dir / "multimodal_r6_models.pkl"
    with mdl_path.open("wb") as f:
        pickle.dump(
            {
                "classes": CLASSES,
                "base_map_dim": BASE_MAP_DIM_R6,
                "lidar_morph_dim": LIDAR_MORPH_DIM_R6,
                "folds": fold_bundles,
                "meta_weights": meta_weights,
                "eval_summary": report["ablation_5fold_spatial_cv_r6_expanded"]["4_proposed_r6_modality_aware_dual_branch"],
            },
            f,
        )
    print(f"[Saved R6] {rep_path} and {mdl_path}", flush=True)
    return report


if __name__ == "__main__":
    wdir = Path(os.environ.get("PALIM_WORKDIR", "/content/palim_r6"))
    run_r6_training_and_evaluation(wdir)
