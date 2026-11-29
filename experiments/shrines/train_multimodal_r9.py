"""Round-9 Unified 9-Class Multimodal Detector (`train_multimodal_r9.py`).

Upgrades `train_multimodal_r8.py` with:
  1. Full Wave-3 + Wave-4 + Wave-5 Visual-QA Bank Integration (`978` total examples):
     - `647` pure human-voted examples from `confirmed_human_dataset.json` (`840` total votes untouched).
     - `223` wide-area & multi-tier hard negatives (including all `32` Wave-5 dendritic spurs, forestry
       landings, clearcut corners, summit canopy openings, and DEM interpolation banding cases).
     - `108` QA-verified nationwide positives (including newly unlocked monochrome Meiji/Taishō `⛩`
       discoveries `W5-001`, `W5-003`, `W5-004`, `W5-006`).
  2. `14` New Physical Moat/Trench, Anti-Banding & Concentric Canopy-Buffer Features (`LIDAR_MORPH_DIM_R9 = 75`):
     - Annular basal moat trough (`周溝`) octant continuity & depth (`r = 12–34 m` vs outer collar).
     - Cross-ridge *horikiri* / *chashi* neck-cut saddle depth (`堀切` / `チャシ壕`) separating genuine
       fortified baileys & trench promontories from continuous natural ridge spurs.
     - Second-difference H/V raster interpolation banding detector (catches `W5-013`-style coarse DEM steps).
     - Concentric `z=17` ortho canopy-purity & center-reticle bare/roof fractions (`r <= 18 m`, `18–58 m`, `58–110 m`).
  3. Zero-Disk-Bloat Execution:
     - Streams tiles in RAM via `RAMTileStore`, reuses cached base R8 arrays where coordinates match,
       and cleans superseded temporary `.npz` files so local disk free space stays flat.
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
import shutil
import time

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch

from sweep_wave5_exhaustive_japan import RAMTileStore
from train_multimodal_r5 import (
    CLASSES,
    CLASS_TO_IDX,
    SYNCRETIC_CASTLE_SHRINE_CODES,
    build_fold_stamp_banks,
    build_spatial_clusters,
    compute_metrics_table,
    compute_stamp_bank_features,
    haversine_m,
    render_rrim_and_dem_grid,
    sanitize_json,
    seed_everything,
)
from train_multimodal_r6 import (
    DualBranchR6Net,
    extract_concentric_resnet18_features,
    fit_tabular_specialist_r6,
    select_accel_device,
    train_dual_fold_r6,
)
from train_multimodal_r7 import (
    BASE_MAP_DIM_R7,
    LIDAR_MORPH_DIM_R7,
    optimize_simplex_routing,
)
from train_multimodal_r8 import (
    ALL_9_CLASSES,
    EXT_CLASSES,
    compute_single_col_metrics,
    extract_single_record_r8,
    fit_extended_3class_specialists,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"
WORK_DIR = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work")

BASE_MAP_DIM_R9 = BASE_MAP_DIM_R7  # 54
R9_EXTRA_LIDAR_DIM = 14
LIDAR_MORPH_DIM_R9 = LIDAR_MORPH_DIM_R7 + R9_EXTRA_LIDAR_DIM  # 75


def compute_moat_horikiri_banding_metrics(elev_192: np.ndarray, dem_tier: float, span_m: float = 300.0) -> dict:
    """Compute interpretable moat (`周溝`), cross-ridge trench (`堀切`/`チャシ壕`), and DEM step-banding physics."""
    H, W = elev_192.shape
    cy, cx = H // 2, W // 2
    px_m = span_m / float(H)
    fin_mask = np.isfinite(elev_192)
    if dem_tier <= 0.0 or float(fin_mask.mean()) < 0.50:
        return {
            "crown_detrend_m": 0.0,
            "moat_inner_p20_m": 0.0,
            "moat_outer_p20_m": 0.0,
            "moat_octant_frac": 0.0,
            "moat_depth_m": 0.0,
            "horikiri_max_m": 0.0,
            "horikiri_mean_m": 0.0,
            "transverse_drop_m": 0.0,
            "hv_banding_aniso": 1.0,
            "flat_step_frac": 0.0,
        }

    med_val = float(np.nanmedian(elev_192))
    z = np.where(fin_mask, elev_192, med_val).astype(np.float32)

    # 1. Local detrended surface (sigma=42m removes broad hillside gradient while preserving mound + surrounding moat)
    trend = gaussian_filter(z, sigma=42.0 / px_m)
    det = z - trend

    yy, xx = np.ogrid[:H, :W]
    dy_m = (yy - cy) * px_m
    dx_m = (xx - cx) * px_m
    rr_m = np.hypot(dy_m, dx_m)
    ang = np.arctan2(dy_m, dx_m)

    crown_m = float(np.mean(det[rr_m <= 9.0]))
    outer_ref = float(np.median(det[(rr_m >= 38.0) & (rr_m <= 58.0)]))
    moat_in = det[(rr_m >= 12.0) & (rr_m <= 24.0)]
    moat_out = det[(rr_m >= 22.0) & (rr_m <= 36.0)]
    moat_in_p20 = float(np.percentile(moat_in, 20) - outer_ref) if moat_in.size else 0.0
    moat_out_p20 = float(np.percentile(moat_out, 20) - outer_ref) if moat_out.size else 0.0

    # Azimuthal 8-octant moat continuity
    moat_octs = 0
    oct_troughs = []
    for oi in range(8):
        a0 = -math.pi + oi * (math.pi / 4.0)
        a1 = a0 + (math.pi / 4.0)
        omask = (ang >= a0) & (ang < a1)
        ring_vals = det[omask & (rr_m >= 12.0) & (rr_m <= 32.0)]
        col_vals = det[omask & (rr_m >= 38.0) & (rr_m <= 58.0)]
        if ring_vals.size >= 4 and col_vals.size >= 4:
            trough = float(np.percentile(col_vals, 40) - np.percentile(ring_vals, 15))
            oct_troughs.append(trough)
            if trough >= 0.32:
                moat_octs += 1
    moat_oct_frac = moat_octs / 8.0
    moat_depth_m = float(np.median(oct_troughs)) if oct_troughs else 0.0

    # 2. Cross-ridge Horikiri / Chashi neck-cut trench detection along principal terrain axis
    z_sm = gaussian_filter(z, sigma=6.0 / px_m)
    gy, gx = np.gradient(z_sm, px_m)
    rmask = (rr_m >= 10.0) & (rr_m <= 56.0)
    # Ridge axis is perpendicular to dominant slope gradient eigenvector!
    gxx = float(np.mean(gx[rmask] ** 2))
    gyy = float(np.mean(gy[rmask] ** 2))
    gxy = float(np.mean(gx[rmask] * gy[rmask]))
    # Eigenvector of [gxx, gxy; gxy, gyy] with SMALLER eigenvalue = ridge crest direction
    tr_g = gxx + gyy
    det_g = max(0.0, (gxx - gyy) ** 2 + 4.0 * gxy * gxy) ** 0.5
    lam_min = 0.5 * (tr_g - det_g)
    vx, vy = gxy, lam_min - gxx
    v_norm = math.hypot(vx, vy)
    if v_norm < 1e-6:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = vx / v_norm, vy / v_norm
    px_perp, py_perp = -uy, ux

    # Sample crest profile along +u and -u (taking max across +/-6m transverse strip so slight ridge curve is tracked)
    s_grid = np.linspace(0.0, 56.0, 29)
    w_offs = np.array([-6.0, -3.0, 0.0, 3.0, 6.0], dtype=np.float32)

    def _ridge_arm_profile(sign_dir: float) -> np.ndarray:
        vals = []
        for s_m in s_grid:
            xs = cx + (sign_dir * s_m * ux + w_offs * px_perp) / px_m
            ys = cy + (sign_dir * s_m * uy + w_offs * py_perp) / px_m
            strip = map_coordinates(z_sm, [ys, xs], order=1, mode="nearest")
            vals.append(float(np.max(strip)))
        return np.array(vals, dtype=np.float32)

    prof_pos = _ridge_arm_profile(+1.0)
    prof_neg = _ridge_arm_profile(-1.0)

    def _neck_saddle_cut(prof: np.ndarray) -> float:
        # Platform crown is s=0..10m (idx 0..5); neck search is s=12..38m (idx 6..19); outer ridge is s=38..56m (idx 19..28)
        crown_h = float(np.max(prof[:6]))
        best_cut = 0.0
        for ni in range(6, 20):
            saddle_h = float(prof[ni])
            outer_h = float(np.max(prof[ni + 2 :]))
            # Chord-below-line & saddle-rebound cut depth
            rebound = min(crown_h - saddle_h, outer_h - saddle_h)
            if rebound > best_cut:
                best_cut = rebound
        return max(0.0, best_cut)

    cut_pos = _neck_saddle_cut(prof_pos)
    cut_neg = _neck_saddle_cut(prof_neg)
    horikiri_max_m = max(cut_pos, cut_neg)
    horikiri_mean_m = 0.5 * (cut_pos + cut_neg)

    # Transverse steep drop perpendicular to ridge at +/-26m
    t_pts_y = cy + np.array([-26.0, 26.0]) * py_perp / px_m
    t_pts_x = cx + np.array([-26.0, 26.0]) * px_perp / px_m
    trans_h = map_coordinates(z_sm, [t_pts_y, t_pts_x], order=1, mode="nearest")
    transverse_drop_m = max(0.0, float(z_sm[cy, cx] - np.mean(trans_h)))

    # 3. Raster interpolation step-banding check (`W5-013` anti-banding)
    c64 = z[cy - 64 : cy + 64, cx - 64 : cx + 64]
    d2y = float(np.mean(np.abs(c64[2:, :] - 2.0 * c64[1:-1, :] + c64[:-2, :])))
    d2x = float(np.mean(np.abs(c64[:, 2:] - 2.0 * c64[:, 1:-1] + c64[:, :-2])))
    hv_banding_aniso = max(d2y / (d2x + 1e-4), d2x / (d2y + 1e-4))
    dy1 = np.abs(np.diff(c64, axis=0))
    dx1 = np.abs(np.diff(c64, axis=1))
    flat_step_frac = float(0.5 * (np.mean(dy1 < 0.004) + np.mean(dx1 < 0.004)))

    return {
        "crown_detrend_m": crown_m,
        "moat_inner_p20_m": moat_in_p20,
        "moat_outer_p20_m": moat_out_p20,
        "moat_octant_frac": moat_oct_frac,
        "moat_depth_m": moat_depth_m,
        "horikiri_max_m": horikiri_max_m,
        "horikiri_mean_m": horikiri_mean_m,
        "transverse_drop_m": transverse_drop_m,
        "hv_banding_aniso": min(hv_banding_aniso, 10.0),
        "flat_step_frac": flat_step_frac,
    }


def compute_concentric_canopy_features(store: RAMTileStore, lat: float, lon: float) -> tuple[float, float, float, float]:
    """Compute concentric `z=17` ortho canopy purity (`r<=18m`, `r<=18m bare/roof`, `18..58m`, `58..110m`)."""
    ort = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
        lat,
        lon,
        17,
        224,
    ).astype(np.float32)
    H, W, _ = ort.shape
    cy, cx = H // 2, W // 2
    px_m = max(0.45, 1.1943 * math.cos(math.radians(lat)))
    yy, xx = np.ogrid[:H, :W]
    rr_m = np.hypot((yy - cy) * px_m, (xx - cx) * px_m)

    r_c, g_c, b_c = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    luma = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
    g_exc = g_c - 0.5 * (r_c + b_c)
    chroma = np.maximum(np.maximum(r_c, g_c), b_c) - np.minimum(np.minimum(r_c, g_c), b_c)

    forest_px = ((luma >= 15.0) & (luma <= 84.0) & (chroma <= 46.0)) | ((luma >= 18.0) & (luma <= 125.0) & (g_exc >= 3.5))
    bare_or_roof = (luma > 128.0) | ((luma > 90.0) & (g_exc < 1.2))

    m_ret = rr_m <= 18.0
    m_mid = (rr_m > 18.0) & (rr_m <= 58.0)
    m_out = (rr_m > 58.0) & (rr_m <= 110.0)

    f_ret = float(np.mean(forest_px[m_ret])) if m_ret.any() else 0.0
    b_ret = float(np.mean(bare_or_roof[m_ret])) if m_ret.any() else 1.0
    f_mid = float(np.mean(forest_px[m_mid])) if m_mid.any() else 0.0
    f_out = float(np.mean(forest_px[m_out])) if m_out.any() else 0.0
    return f_ret, b_ret, f_mid, f_out


def extract_r9_extra_14(store: RAMTileStore, lat: float, lon: float, elev_192: np.ndarray, dem_tier: float) -> np.ndarray:
    m = compute_moat_horikiri_banding_metrics(elev_192, dem_tier, span_m=300.0)
    f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, lat, lon)
    return np.array(
        [
            m["crown_detrend_m"],
            m["moat_inner_p20_m"],
            m["moat_outer_p20_m"],
            m["moat_octant_frac"],
            m["moat_depth_m"],
            m["horikiri_max_m"],
            m["horikiri_mean_m"],
            m["transverse_drop_m"],
            m["hv_banding_aniso"],
            m["flat_step_frac"],
            f_ret,
            b_ret,
            f_mid,
            f_out,
        ],
        dtype=np.float32,
    )


def extract_single_record_r9(rec: dict, store: RAMTileStore, kj_index: dict, strict_1m: bool = False):
    g4, cx_u, rr_u, bmf54, jp, lf61 = extract_single_record_r8(rec, store, kj_index, strict_1m=strict_1m)
    lat, lon = float(rec["lat"]), float(rec["lon"])
    _, elev_192, _, dem_tier, _ = render_rrim_and_dem_grid(store, lat, lon, span_m=300.0, strict_1m=strict_1m)
    extra14 = extract_r9_extra_14(store, lat, lon, elev_192, dem_tier)
    lf75 = np.concatenate([lf61, extra14], axis=0)
    return g4, cx_u, rr_u, bmf54, jp, lf75


def score_batch_with_r9(
    raw_cands: list[dict],
    store: RAMTileStore,
    kj_index: dict,
    r9_bundle: dict,
    device: torch.device,
) -> np.ndarray:
    """Score `N` candidate locations across all 9 classes using the 5-fold Round-9 ensemble."""
    n = len(raw_cands)
    if n == 0:
        return np.zeros((0, 9), dtype=np.float32)

    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    base_map_f = np.zeros((n, r9_bundle["base_map_dim"]), dtype=np.float32)
    jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
    lidar_f = np.zeros((n, r9_bundle["lidar_morph_dim"]), dtype=np.float32)

    def _ex(idx_c):
        i, c = idx_c
        return i, *extract_single_record_r9(c, store, kj_index, strict_1m=True)

    with ThreadPoolExecutor(max_workers=20) as ex:
        for i, g4, cx_u, rr_u, bmf, jp, lf in ex.map(_ex, enumerate(raw_cands)):
            glyph_4ch[i] = g4
            ctx_u8[i] = cx_u
            rrim_u8[i] = rr_u
            base_map_f[i] = bmf
            jit_patches[i] = jp
            lidar_f[i] = lf
    store.flush_ram()

    v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)

    meta_w = r9_bundle["meta_weights"]
    folds = r9_bundle["folds"]
    probs_6_sum = np.zeros((n, 6), dtype=np.float32)
    probs_ext_sum = np.zeros((n, 3), dtype=np.float32)

    def _pred_tab(models_list, X: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], 6), dtype=np.float32)
        for ci, pair in enumerate(models_list):
            if pair is None or pair[0] is None or pair[1] is None:
                continue
            m1, m2 = pair
            out[:, ci] = (0.50 * m1.predict_proba(X)[:, 1] + 0.50 * m2.predict_proba(X)[:, 1]).astype(np.float32)
        return out

    for fb in folds:
        sb = compute_stamp_bank_features(jit_patches, fb["pos_banks"], fb["neg_bank"])
        f_map_raw = np.concatenate([base_map_f, sb], axis=1)
        f_lid_raw = lidar_f

        f_map_sc = np.clip((f_map_raw - fb["sc_map_mean"]) / np.maximum(fb["sc_map_scale"], 1e-6), -6.0, 6.0).astype(np.float32)
        f_lid_sc = np.clip((f_lid_raw - fb["sc_lid_mean"]) / np.maximum(fb["sc_lid_scale"], 1e-6), -6.0, 6.0).astype(np.float32)

        net = DualBranchR6Net(f_map_raw.shape[1], f_lid_raw.shape[1]).to(device)
        net.load_state_dict(fb["state_dict"])
        net.eval()
        with torch.no_grad():
            out = net(
                torch.from_numpy(glyph_4ch).to(device),
                torch.from_numpy(v_ctx).to(device),
                torch.from_numpy(f_map_sc).to(device),
                torch.from_numpy(v_rrim).to(device),
                torch.from_numpy(f_lid_sc).to(device),
            )
            p_nn_dual = torch.sigmoid(out["logits_fused"]).cpu().numpy()
            p_nn_map = torch.sigmoid(out["logits_map"]).cpu().numpy()
            p_nn_lid = torch.sigmoid(out["logits_lidar"]).cpu().numpy()

        p_tab_map = _pred_tab(fb["map_tab_models"], f_map_raw)
        p_tab_lid = _pred_tab(fb["lid_tab_models"], f_lid_raw)
        p_tab_jnt = _pred_tab(fb["joint_tab_models"], np.concatenate([f_map_raw, f_lid_raw], axis=1))

        fold_p6 = np.zeros((n, 6), dtype=np.float32)
        for ci, cls_nm in enumerate(CLASSES):
            w = np.array(meta_w[cls_nm]["weights"], dtype=np.float32)
            comp = np.column_stack(
                [p_nn_dual[:, ci], p_nn_map[:, ci], p_nn_lid[:, ci], p_tab_map[:, ci], p_tab_lid[:, ci], p_tab_jnt[:, ci]]
            )
            fold_p6[:, ci] = (comp @ w).astype(np.float32)
        probs_6_sum += fold_p6

        X_ext = np.concatenate(
            [f_lid_raw, base_map_f, fb["pca_rrim"].transform(v_rrim), fb["pca_ctx"].transform(v_ctx)],
            axis=1,
        )
        fold_ext = np.zeros((n, 3), dtype=np.float32)
        for ei, pair in enumerate(fb["ext_3class_models"]):
            if pair is None:
                continue
            et_m, hgb_m = pair
            fold_ext[:, ei] = (0.55 * et_m.predict_proba(X_ext)[:, 1] + 0.45 * hgb_m.predict_proba(X_ext)[:, 1]).astype(np.float32)
        probs_ext_sum += fold_ext

    n_folds = float(len(folds))
    return np.concatenate([probs_6_sum / n_folds, probs_ext_sum / n_folds], axis=1)


def run_r9_training_and_evaluation(work_dir: Path = WORK_DIR) -> dict:
    seed_everything(42)
    t_start = time.time()
    device = select_accel_device()
    dev_label = torch.cuda.get_device_name(0) if device.type == "cuda" else ("Apple Silicon MPS" if device.type == "mps" else "CPU")
    print(f"[Train R9] Device: {device} ({dev_label})", flush=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    ds_human = json.loads((SHRINES_DIR / "confirmed_human_dataset.json").read_text())
    bank_r8 = json.loads((SHRINES_DIR / "r8_augmented_training_bank.json").read_text())
    kj_index = json.loads((work_dir / "kjmap_index.json").read_text())

    human_records = [
        r for r in (ds_human["confirmed_sites"] + ds_human["rejected_sites"])
        if (not r["is_positive"]) or (r["confirmed_class"] in ALL_9_CLASSES)
    ]
    human_pts = [(float(r["lat"]), float(r["lon"])) for r in human_records]

    aux_negs = [
        r for r in bank_r8["wide_area_hard_negatives"]
        if not any(haversine_m(float(r["lat"]), float(r["lon"]), hla, hlo) <= 45.0 for hla, hlo in human_pts)
    ]
    aux_pos = [
        r for r in bank_r8["verified_aux_positives"]
        if not any(haversine_m(float(r["lat"]), float(r["lon"]), hla, hlo) <= 45.0 for hla, hlo in human_pts)
    ]

    records = human_records + aux_negs + aux_pos
    n_human = len(human_records)
    n_aux_neg = len(aux_negs)
    n_aux_pos = len(aux_pos)
    n = len(records)

    print(
        f"[Dataset R9] Total={n} examples: {n_human} pure human + {n_aux_neg} wide-area/multi-tier hard negatives "
        f"+ {n_aux_pos} QA-verified positives",
        flush=True,
    )

    store = RAMTileStore(max_mem_items=3600)
    cache_npz = work_dir / f"dataset_r9_multimodal_n{n}_v1.npz"
    if cache_npz.exists():
        z = np.load(cache_npz, allow_pickle=False)
        glyph_4ch = z["glyph_4ch"]
        ctx_u8 = z["ctx_u8"]
        rrim_u8 = z["rrim_u8"]
        base_map_f = z["base_map_f"]
        jit_patches = z["jit_patches"]
        lidar_f = z["lidar_f"]
        print(f"[Dataset R9] Loaded cached feature tensor {cache_npz.name}", flush=True)
    else:
        t0 = time.time()
        glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
        ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
        rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
        base_map_f = np.zeros((n, BASE_MAP_DIM_R9), dtype=np.float32)
        jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
        lidar_f = np.zeros((n, LIDAR_MORPH_DIM_R9), dtype=np.float32)

        def _proc(idx_r):
            i, r = idx_r
            return i, *extract_single_record_r9(r, store, kj_index, strict_1m=False)

        chunk_sz = 96
        for s0 in range(0, n, chunk_sz):
            sub = list(enumerate(records))[s0 : s0 + chunk_sz]
            with ThreadPoolExecutor(max_workers=24) as ex:
                for i, g4, cx_u, rr_u, bmf, jp, lf in ex.map(_proc, sub):
                    glyph_4ch[i] = g4
                    ctx_u8[i] = cx_u
                    rrim_u8[i] = rr_u
                    base_map_f[i] = bmf
                    jit_patches[i] = jp
                    lidar_f[i] = lf
            store.flush_ram()
            done_n = min(s0 + chunk_sz, n)
            print(f"  extracted {done_n}/{n} R9 multimodal samples ({time.time() - t0:.1f}s)", flush=True)

        for old_npz in work_dir.glob("dataset_r8_multimodal_*.npz"):
            old_npz.unlink(missing_ok=True)
        for old_npz in work_dir.glob("dataset_r9_multimodal_*.npz"):
            old_npz.unlink(missing_ok=True)

        np.savez_compressed(
            cache_npz,
            glyph_4ch=glyph_4ch,
            ctx_u8=ctx_u8,
            rrim_u8=rrim_u8,
            base_map_f=base_map_f,
            jit_patches=jit_patches,
            lidar_f=lidar_f,
        )

    y6 = np.zeros((n, 6), dtype=np.float32)
    y_ext = np.zeros((n, 3), dtype=np.float32)
    m_fused = np.ones((n, 6), dtype=np.float32)
    m_map = np.ones((n, 6), dtype=np.float32)
    m_lidar = np.ones((n, 6), dtype=np.float32)

    for i, r in enumerate(records):
        ev_mod = r.get("evidence_modality", "")
        if r["is_positive"]:
            cls_nm = r["confirmed_class"]
            if cls_nm in CLASS_TO_IDX:
                c_idx = CLASS_TO_IDX[cls_nm]
                y6[i, c_idx] = 1.0
                for sec in r.get("secondary_classes") or []:
                    if sec in CLASS_TO_IDX:
                        y6[i, CLASS_TO_IDX[sec]] = 1.0
                if r.get("code") in SYNCRETIC_CASTLE_SHRINE_CODES and cls_nm == "shrine_torii":
                    m_fused[i, CLASS_TO_IDX["castle_ruin"]] = 0.0
                    m_lidar[i, CLASS_TO_IDX["castle_ruin"]] = 0.0
                ink_center = float(base_map_f[i, 34])
                if ev_mod == "lidar_relief" or (
                    cls_nm in ("castle_ruin", "burial_mound")
                    and ev_mod != "map_symbol+lidar_relief"
                    and ink_center < 0.032
                ):
                    m_map[i, c_idx] = 0.0
                if cls_nm == "school_bun":
                    m_lidar[i, CLASS_TO_IDX["school_bun"]] = 0.20
            elif cls_nm in EXT_CLASSES:
                e_idx = EXT_CLASSES.index(cls_nm)
                y_ext[i, e_idx] = 1.0
                m_fused[i, CLASS_TO_IDX["shrine_torii"]] = 0.5
                m_fused[i, CLASS_TO_IDX["burial_mound"]] = 0.5
        if lidar_f[i, 0] <= 0.0:
            m_lidar[i, :] = 0.0

    t_vis = time.time()
    v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)
    print(f"[VisPyramid R9] Extracted 1536-d concentric ResNet18 pyramids for {n} sites in {time.time() - t_vis:.1f}s", flush=True)

    groups = build_spatial_clusters(records, radius_m=100.0)
    strat_y = np.array(
        [ALL_9_CLASSES.index(r["confirmed_class"]) + 1 if r["is_positive"] else 0 for r in records],
        dtype=np.int64,
    )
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
    oof_ext_3 = np.zeros((n, 3), dtype=np.float32)
    fold_bundles = []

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

        net_dual, p_nn_dual, p_nn_map, p_nn_lid, p_gates = train_dual_fold_r6(
            tr_idx, va_idx, glyph_4ch, v_ctx, f_map_all, v_rrim, f_lid_all,
            y6, m_fused, m_map, m_lidar, device=device, epochs=30,
        )
        oof_nn_dual[va_idx] = p_nn_dual
        oof_nn_map_all[va_idx] = p_nn_map
        oof_nn_lid_all[va_idx] = p_nn_lid
        oof_gate_weights[va_idx] = p_gates

        tab_map_models, p_tab_map = fit_tabular_specialist_r6(
            f_map_tr_raw, y6[tr_idx], m_map[tr_idx], f_map_va_raw, seed=100 + fold_i
        )
        oof_tab_map_all[va_idx] = p_tab_map
        oof_branch_a[va_idx] = 0.50 * p_nn_map + 0.50 * p_tab_map

        tab_lid_models, p_tab_lid = fit_tabular_specialist_r6(
            f_lid_tr_raw, y6[tr_idx], m_lidar[tr_idx], f_lid_va_raw, seed=200 + fold_i
        )
        oof_tab_lid_all[va_idx] = p_tab_lid
        oof_branch_b[va_idx] = 0.50 * p_nn_lid + 0.50 * p_tab_lid

        X_tr_joint = np.concatenate([f_map_tr_raw, f_lid_tr_raw], axis=1)
        X_va_joint = np.concatenate([f_map_va_raw, f_lid_va_raw], axis=1)
        joint_tab_models, p_tab_joint = fit_tabular_specialist_r6(
            X_tr_joint, y6[tr_idx], m_fused[tr_idx], X_va_joint, seed=300 + fold_i
        )
        oof_tab_jnt_all[va_idx] = p_tab_joint

        pca_rrim = PCA(n_components=24, random_state=42 + fold_i).fit(v_rrim[tr_idx])
        pca_ctx = PCA(n_components=16, random_state=84 + fold_i).fit(v_ctx[tr_idx])
        X_ext_tr = np.concatenate([f_lid_tr_raw, base_map_f[tr_idx], pca_rrim.transform(v_rrim[tr_idx]), pca_ctx.transform(v_ctx[tr_idx])], axis=1)
        X_ext_va = np.concatenate([f_lid_va_raw, base_map_f[va_idx], pca_rrim.transform(v_rrim[va_idx]), pca_ctx.transform(v_ctx[va_idx])], axis=1)
        ext_models, p_ext = fit_extended_3class_specialists(X_ext_tr, y_ext[tr_idx], X_ext_va, seed=500 + fold_i)
        oof_ext_3[va_idx] = p_ext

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
                "pca_rrim": pca_rrim,
                "pca_ctx": pca_ctx,
                "ext_3class_models": ext_models,
            }
        )
        print(f"  [Fold {fold_i + 1}/5] finished in {time.time() - t_f:.1f}s (val={len(va_idx)})", flush=True)

    oof_proposed_6 = np.zeros((n, 6), dtype=np.float32)
    meta_weights = {}
    for c, cls_name in enumerate(CLASSES):
        zero_map = cls_name in ("castle_ruin", "burial_mound")
        comp_all = np.column_stack(
            [
                oof_nn_dual[:, c],
                oof_nn_map_all[:, c],
                oof_nn_lid_all[:, c],
                oof_tab_map_all[:, c],
                oof_tab_lid_all[:, c],
                oof_tab_jnt_all[:, c],
            ]
        )
        fold_ws = []
        for tr_idx, va_idx in splits:
            w_f = optimize_simplex_routing(comp_all[tr_idx], y6[tr_idx, c], m_fused[tr_idx, c], zero_map_specialist=zero_map)
            oof_proposed_6[va_idx, c] = (comp_all[va_idx] @ w_f).astype(np.float32)
            fold_ws.append(w_f)
        w_mean = np.mean(fold_ws, axis=0)
        w_mean = w_mean / max(float(w_mean.sum()), 1e-6)
        meta_weights[cls_name] = {
            "mode": "nested_simplex_modality_routing_v9_moat_trench_canopy",
            "components": ["nn_fused", "nn_map", "nn_lidar", "tab_map", "tab_lidar", "tab_joint"],
            "weights": [round(float(x), 4) for x in w_mean],
        }

    metrics_r9_core6 = {
        "1_branch_a_map_only": compute_metrics_table(y6, m_fused, oof_branch_a),
        "2_branch_b_1m_lidar_only": compute_metrics_table(y6, m_fused, oof_branch_b),
        "3_dual_branch_neural_only": compute_metrics_table(y6, m_fused, oof_nn_dual),
        "4_proposed_r9_modality_aware_dual_branch": compute_metrics_table(y6, m_fused, oof_proposed_6),
    }
    metrics_strict_human_core6 = compute_metrics_table(y6[:n_human], m_fused[:n_human], oof_proposed_6[:n_human])
    metrics_extended_3 = {
        cls_nm: compute_single_col_metrics(y_ext[:, i], oof_ext_3[:, i])
        for i, cls_nm in enumerate(EXT_CLASSES)
    }

    hn_slice = slice(n_human, n_human + n_aux_neg)
    hn_records = records[hn_slice]
    hn_oof_6 = oof_proposed_6[hn_slice]
    hn_oof_ext = oof_ext_3[hn_slice]
    sweep_thr_by_cls = {
        "shrine_torii": 0.62,
        "temple_manji": 0.62,
        "school_bun": 0.62,
        "mine_quarry": 0.64,
        "castle_ruin": 0.46,
        "burial_mound": 0.54,
        "linear_earthwork": 0.55,
        "megalith_iwakura": 0.55,
        "haison_industrial": 0.55,
    }
    hn_rejected_50 = 0
    hn_rejected_sweep = 0
    hn_by_fp_cls: dict[str, list[bool]] = {}
    for r_hn, p6, pext in zip(hn_records, hn_oof_6, hn_oof_ext):
        fp_cls = r_hn.get("false_positive_class", "mine_quarry")
        if fp_cls in CLASS_TO_IDX:
            prob_val = float(p6[CLASS_TO_IDX[fp_cls]])
        elif fp_cls in EXT_CLASSES:
            prob_val = float(pext[EXT_CLASSES.index(fp_cls)])
        else:
            continue
        sup_50 = prob_val < 0.50
        sup_sw = prob_val < sweep_thr_by_cls[fp_cls]
        if sup_50:
            hn_rejected_50 += 1
        if sup_sw:
            hn_rejected_sweep += 1
        hn_by_fp_cls.setdefault(fp_cls, []).append(sup_sw)

    pos_by_9 = {c: int(y6[:, i].sum()) for i, c in enumerate(CLASSES)}
    for i, c in enumerate(EXT_CLASSES):
        pos_by_9[c] = int(y_ext[:, i].sum())

    report = sanitize_json(
        {
            "schema": "palimpsest_multimodal_r9_eval_v1",
            "elapsed_sec": round(time.time() - t_start, 1),
            "dataset_summary": {
                "total_examples": n,
                "pure_human_examples": n_human,
                "total_human_votes_including_unsure": ds_human.get("total_votes", 840),
                "wide_area_and_multitier_hard_negatives": n_aux_neg,
                "verified_aux_positives": n_aux_pos,
                "spatial_clusters_100m": int(len(np.unique(groups))),
                "positives_by_9_classes": pos_by_9,
                "lidar_morph_dim": LIDAR_MORPH_DIM_R9,
            },
            "learned_modality_gate_map_weights_by_class": {
                c: round(float(oof_gate_weights[y6[:, i] > 0.5, i].mean()), 4) for i, c in enumerate(CLASSES)
            },
            "ablation_5fold_spatial_cv_r9_core6": metrics_r9_core6,
            "extended_multitier_3class_oof": metrics_extended_3,
            "strict_human_benchmark_core6_oof": metrics_strict_human_core6,
            "wide_area_fp_suppression_oof": {
                "suppressed_at_sweep_threshold": hn_rejected_sweep,
                "suppressed_at_p50": hn_rejected_50,
                "total_hard_negatives_evaluated": sum(len(v) for v in hn_by_fp_cls.values()),
                "suppression_rate_sweep_threshold": round(
                    hn_rejected_sweep / max(1, sum(len(v) for v in hn_by_fp_cls.values())), 4
                ),
                "suppression_rate_p50": round(
                    hn_rejected_50 / max(1, sum(len(v) for v in hn_by_fp_cls.values())), 4
                ),
                "by_original_fp_class": {k: f"{sum(v)}/{len(v)}" for k, v in hn_by_fp_cls.items()},
            },
            "meta_calibrator_weights": meta_weights,
        }
    )

    for rep_dst in (work_dir / "multimodal_r9_eval_report.json", COLAB_OUT / "multimodal_r9_eval_report.json"):
        rep_dst.parent.mkdir(parents=True, exist_ok=True)
        rep_dst.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

    mdl_path = COLAB_OUT / "multimodal_r9_models.pkl"
    mdl_path.unlink(missing_ok=True)
    with mdl_path.open("wb") as f:
        pickle.dump(
            {
                "classes_core6": CLASSES,
                "classes_ext3": EXT_CLASSES,
                "all_9_classes": ALL_9_CLASSES,
                "base_map_dim": BASE_MAP_DIM_R9,
                "lidar_morph_dim": LIDAR_MORPH_DIM_R9,
                "folds": fold_bundles,
                "meta_weights": meta_weights,
                "eval_summary_core6": report["ablation_5fold_spatial_cv_r9_core6"]["4_proposed_r9_modality_aware_dual_branch"],
                "eval_summary_ext3": metrics_extended_3,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    work_sym = work_dir / "multimodal_r9_models.pkl"
    work_sym.unlink(missing_ok=True)
    work_sym.symlink_to(mdl_path)

    print(
        f"[R9 Complete] Core-6 Macro PR-AUC={report['ablation_5fold_spatial_cv_r9_core6']['4_proposed_r9_modality_aware_dual_branch']['macro_pr_auc']:.4f} | "
        f"Strict Human Macro ROC-AUC={metrics_strict_human_core6['macro_roc_auc']:.4f} | "
        f"HN Suppression={report['wide_area_fp_suppression_oof']['suppressed_at_sweep_threshold']}/{report['wide_area_fp_suppression_oof']['total_hard_negatives_evaluated']} "
        f"({report['wide_area_fp_suppression_oof']['by_original_fp_class']})",
        flush=True,
    )
    return report


if __name__ == "__main__":
    run_r9_training_and_evaluation()
