"""Round-10 Unified 9-Class Multimodal Detector (`train_multimodal_r10.py`).

Upgrades `train_multimodal_r9.py` with:
  1. Full Wave-3..Wave-7 Visual-QA Bank Integration (`1,001` total examples):
     - `647` pure human-voted examples from `confirmed_human_dataset.json` (`840` total votes untouched).
     - `241` wide-area & multi-tier hard negatives (including Wave-5 dendritic spurs/banding,
       all `17` Wave-6 kanji `路`/`又` + clearing FPs, and Wave-7 `W7-003` `60.3°` sandstone cliff crag).
     - `113` QA-verified nationwide positives (including decoupled `⚒↓` leader-arrow mine portals
       `W6-001` & `W7-001` Yataka Copper Mine, and `W7-002` Hachioji `tokyo50` mountain temple).
  2. Decoupled Multimodal Coordinate Alignment (`symbol_glyph_lat`/`lon` vs physical `lat`/`lon`):
     - Extracts Historical Map Branch A at `(symbol_glyph_lat, symbol_glyph_lon)` and `1 m` Bare-Earth
       LiDAR + `z=17` Canopy Branch B at `(lat, lon)`.
  3. `8` New R10 Physics & Cartographic Veto Features (`BASE_MAP_DIM_R10 = 58`, `LIDAR_MORPH_DIM_R10 = 79`):
     - Map Branch (`+4`): vertical/horizontal kanji text-column ink density (`v_col_ink`, `h_row_ink`,
       `kanji_col_aniso`) + max ZNCC against Wave-6 kanji `路`/`又` false-positive medoid stamps.
     - LiDAR Branch (`+4`): `scarp_p99_deg` & `cliff_crag_excess` (`>45°` natural cliff-wall discriminator),
       `stepped_bench_count` (*yamajiro* *kuruwa* & vanished *haison* house-pad flights), and
       `horseshoe_open_ratio` (Ainu *Chashi* semicircular trenches `壕` & WWII *entaigō* revetments).
  4. Hardware-Gentle & Compressed Disk Footprint:
     - Runs strictly on CPU (`OMP_NUM_THREADS=1`, `2` PyTorch threads, `0` Metal/MPS wired RAM,
       `max_workers=6`, `RAMTileStore(max_mem_items=160)`), writes gzip-compressed
       `multimodal_r10_models.pkl.gz`, and unlinks temporary `.npz` extraction caches immediately.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

from concurrent.futures import ThreadPoolExecutor
import gc
import gzip
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch

torch.set_num_threads(2)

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
    train_dual_fold_r6,
)
from train_multimodal_r7 import (
    BASE_MAP_DIM_R7,
    optimize_simplex_routing,
)
from train_multimodal_r8 import (
    ALL_9_CLASSES,
    EXT_CLASSES,
    compute_single_col_metrics,
    extract_single_record_r8,
    fit_extended_3class_specialists,
)
from train_multimodal_r9 import (
    LIDAR_MORPH_DIM_R9,
    extract_r9_extra_14,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"
WORK_DIR = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work")

R10_EXTRA_MAP_DIM = 4
BASE_MAP_DIM_R10 = BASE_MAP_DIM_R7 + R10_EXTRA_MAP_DIM  # 58
R10_EXTRA_LIDAR_DIM = 4
LIDAR_MORPH_DIM_R10 = LIDAR_MORPH_DIM_R9 + R10_EXTRA_LIDAR_DIM  # 79


def build_or_sync_r10_bank() -> Path:
    """Create `r10_augmented_training_bank.json` with decoupled `symbol_glyph_lat`/`lon` preserved."""
    r9_path = SHRINES_DIR / "r9_augmented_training_bank.json"
    r10_path = SHRINES_DIR / "r10_augmented_training_bank.json"
    bank = json.loads(r9_path.read_text())

    # Ensure decoupled physical LiDAR coordinates + historical glyph coordinates on offset discoveries
    decoupled_fixes = {
        "W6-001": (34.49, 132.53, 34.49, 132.53),
        "W7-001": (34.59, 133.63, 34.59, 133.63),
        "W7-002": (35.65, 139.28, 35.65, 139.28),
    }
    for p in bank["verified_aux_positives"]:
        cd = p.get("code", "")
        if cd in decoupled_fixes:
            la, lo, sla, slo = decoupled_fixes[cd]
            p["lat"] = la
            p["lon"] = lo
            p["symbol_glyph_lat"] = sla
            p["symbol_glyph_lon"] = slo

    bank["schema"] = "palimpsest_r10_augmented_training_bank_v1"
    r10_path.write_text(json.dumps(bank, ensure_ascii=False, indent=2))
    return r10_path


def _hist_url_fn(rf: str, ep: str):
    if ep == "kanto_rapid" or rf == "kanto_rapid":
        return lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
    return lambda z, x, y: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"


def _ink_patch_60(store: RAMTileStore, lat: float, lon: float, rf: str, ep: str) -> np.ndarray | None:
    if not rf or not ep or ep == "none":
        return None
    arr = store.crop_xyz_rgb(_hist_url_fn(rf, ep), lat, lon, 16, 60).astype(np.float32)
    if float(arr.std()) < 4.5 or float(arr.mean()) > 253.5:
        return None
    r_f, g_f, b_f = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
    ink = np.clip((185.0 - lum) / 135.0, 0.0, 1.0)
    if ep != "kanto_rapid":
        chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
        ink[chroma > 48.0] *= 0.20
    return ink


def build_kanji_veto_stamps(store: RAMTileStore) -> list[np.ndarray]:
    """Load Wave-6 QA-FAIL kanji `路`/`又` & contour-X patches as zero-mean unit-norm 20x20 stamps."""
    stamps: list[np.ndarray] = []
    w6_p = COLAB_OUT / "wave6_monochrome_and_trench_detections.json"
    if not w6_p.exists():
        return stamps
    for c in json.loads(w6_p.read_text()).get("candidates", []):
        if c.get("qa_status") != "FAIL":
            continue
        la = float(c.get("symbol_glyph_lat", c["lat"]))
        lo = float(c.get("symbol_glyph_lon", c["lon"]))
        ink60 = _ink_patch_60(store, la, lo, c.get("region_folder", ""), c.get("epoch", ""))
        if ink60 is None:
            continue
        p20 = ink60[20:40, 20:40].copy()
        p20 = p20 - float(p20.mean())
        nrm = math.sqrt(float(np.sum(p20 * p20))) + 1e-6
        if nrm > 0.2:
            stamps.append((p20 / nrm).astype(np.float32))
    store.flush_ram()
    return stamps


def extract_r10_map_extra_4(
    store: RAMTileStore,
    sym_lat: float,
    sym_lon: float,
    rf: str,
    ep: str,
    kanji_stamps: list[np.ndarray],
) -> np.ndarray:
    """Compute vertical/horizontal kanji text-column ink continuity + Wave-6 kanji stamp ZNCC."""
    ink60 = _ink_patch_60(store, sym_lat, sym_lon, rf, ep)
    if ink60 is None:
        return np.zeros(4, dtype=np.float32)

    n_box = ink60[2:19, 21:39]
    s_box = ink60[41:58, 21:39]
    w_box = ink60[21:39, 2:19]
    e_box = ink60[21:39, 41:58]
    v_col = 0.5 * (float(np.mean(n_box > 0.42)) + float(np.mean(s_box > 0.42)))
    h_row = 0.5 * (float(np.mean(w_box > 0.42)) + float(np.mean(e_box > 0.42)))
    # High min(N, S) or min(W, E) indicates glyph is sandwiched inside a multi-kanji word
    v_sand = min(float(np.mean(n_box > 0.42)), float(np.mean(s_box > 0.42)))
    h_sand = min(float(np.mean(w_box > 0.42)), float(np.mean(e_box > 0.42)))
    kanji_sand_score = max(v_sand, h_sand)

    c20 = ink60[20:40, 20:40]
    cn = c20 - float(c20.mean())
    cn_norm = cn / (math.sqrt(float(np.sum(cn * cn))) + 1e-6)
    max_kj_z = 0.0
    for vs in kanji_stamps:
        z = float(np.sum(cn_norm * vs))
        if z > max_kj_z:
            max_kj_z = z

    return np.array([v_col, h_row, kanji_sand_score, max_kj_z], dtype=np.float32)


def extract_r10_lidar_extra_4(elev_192: np.ndarray, dem_tier: float, span_m: float = 300.0) -> np.ndarray:
    """Compute cliff-crag veto (`>45°`), stepped terrace bench count, and horseshoe rim opening."""
    H, W = elev_192.shape
    fin = np.isfinite(elev_192)
    if dem_tier <= 0.0 or float(fin.mean()) < 0.50:
        return np.zeros(4, dtype=np.float32)

    px_m = span_m / float(H)
    med = float(np.nanmedian(elev_192))
    z = np.where(fin, elev_192, med).astype(np.float32)
    zs = gaussian_filter(z, sigma=1.1)
    gy, gx = np.gradient(zs, px_m)
    slp = np.degrees(np.arctan(np.hypot(gx, gy)))

    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    dy_m = (yy - cy) * px_m
    dx_m = (xx - cx) * px_m
    rr_m = np.hypot(dy_m, dx_m)
    ang = np.arctan2(dy_m, dx_m)

    inner_slp = slp[rr_m <= 42.0]
    p90_s = float(np.percentile(inner_slp, 90)) if inner_slp.size else 0.0
    p99_s = float(np.percentile(inner_slp, 99)) if inner_slp.size else 0.0
    cliff_excess = max(0.0, p90_s - 45.0)

    # Stepped bench count: count distinct flat-ish (<14.5 deg) elevation clusters separated by >=1.4m within r<=72m
    flat_mask = (rr_m <= 72.0) & (slp <= 14.5)
    stepped_benches = 0.0
    if int(flat_mask.sum()) >= 36:
        z_flat = np.sort(zs[flat_mask])
        qs = np.percentile(z_flat, np.linspace(8, 92, 12))
        distinct_lvls = [float(qs[0])]
        for qv in qs[1:]:
            if float(qv) - distinct_lvls[-1] >= 1.45:
                distinct_lvls.append(float(qv))
        stepped_benches = float(len(distinct_lvls))

    # Horseshoe / penannular rim opening ratio (Ainu Chashi arc-trench, WWII entaigo revetment, open adit portal)
    det = zs - gaussian_filter(zs, sigma=32.0 / px_m)
    oct_rims = []
    for oi in range(8):
        a0 = -math.pi + oi * (math.pi / 4.0)
        a1 = a0 + (math.pi / 4.0)
        ring = det[(ang >= a0) & (ang < a1) & (rr_m >= 10.0) & (rr_m <= 28.0)]
        if ring.size >= 4:
            oct_rims.append(float(np.percentile(ring, 75)))
    if len(oct_rims) >= 6:
        oct_arr = np.sort(np.array(oct_rims, dtype=np.float32))
        horseshoe_open = float(np.mean(oct_arr[-5:]) - oct_arr[0])
    else:
        horseshoe_open = 0.0

    return np.array([p99_s, cliff_excess, stepped_benches, horseshoe_open], dtype=np.float32)


def extract_single_record_r10(
    rec: dict,
    store: RAMTileStore,
    kj_index: dict,
    kanji_stamps: list[np.ndarray],
    strict_1m: bool = False,
):
    """Extract 58-d Map Branch (at `symbol_glyph_lat`/`lon`) + 79-d LiDAR Branch (at `lat`/`lon`)."""
    lat, lon = float(rec["lat"]), float(rec["lon"])
    sym_lat = float(rec.get("symbol_glyph_lat", lat))
    sym_lon = float(rec.get("symbol_glyph_lon", lon))
    has_offset = haversine_m(lat, lon, sym_lat, sym_lon) > 4.0

    if has_offset:
        r_map = dict(rec)
        r_map["lat"] = sym_lat
        r_map["lon"] = sym_lon
        g4, cx_u, _, bmf54, jp, _ = extract_single_record_r8(r_map, store, kj_index, strict_1m=False)
        _, _, rr_u, _, _, lf61 = extract_single_record_r8(rec, store, kj_index, strict_1m=strict_1m)
    else:
        g4, cx_u, rr_u, bmf54, jp, lf61 = extract_single_record_r8(rec, store, kj_index, strict_1m=strict_1m)

    rf = str(rec.get("region_folder") or "")
    ep = str(rec.get("epoch") or "")
    map_ex4 = extract_r10_map_extra_4(store, sym_lat, sym_lon, rf, ep, kanji_stamps)
    bmf58 = np.concatenate([bmf54, map_ex4], axis=0)

    _, elev_192, _, dem_tier, _ = render_rrim_and_dem_grid(store, lat, lon, span_m=300.0, strict_1m=strict_1m)
    r9_ex14 = extract_r9_extra_14(store, lat, lon, elev_192, dem_tier)
    r10_ex4 = extract_r10_lidar_extra_4(elev_192, dem_tier, span_m=300.0)
    lf79 = np.concatenate([lf61, r9_ex14, r10_ex4], axis=0)
    return g4, cx_u, rr_u, bmf58, jp, lf79


def load_r10_bundle(path: Path | None = None) -> dict:
    p = path or (COLAB_OUT / "multimodal_r10_models.pkl.gz")
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


def score_batch_with_r10_cpu(
    raw_cands: list[dict],
    store: RAMTileStore,
    kj_index: dict,
    r10_bundle: dict,
    max_workers: int = 6,
) -> np.ndarray:
    """Gentle CPU-only 5-fold Round-10 scoring across all 9 classes (with decoupled glyph support)."""
    n = len(raw_cands)
    if n == 0:
        return np.zeros((0, 9), dtype=np.float32)

    device = torch.device("cpu")
    kanji_stamps = r10_bundle.get("kanji_veto_stamps", [])

    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    base_map_f = np.zeros((n, r10_bundle["base_map_dim"]), dtype=np.float32)
    jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
    lidar_f = np.zeros((n, r10_bundle["lidar_morph_dim"]), dtype=np.float32)

    def _ex(idx_c):
        i, c = idx_c
        return i, *extract_single_record_r10(c, store, kj_index, kanji_stamps, strict_1m=True)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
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
    del ctx_u8, rrim_u8
    gc.collect()

    meta_w = r10_bundle["meta_weights"]
    folds = r10_bundle["folds"]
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
                torch.from_numpy(glyph_4ch),
                torch.from_numpy(v_ctx),
                torch.from_numpy(f_map_sc),
                torch.from_numpy(v_rrim),
                torch.from_numpy(f_lid_sc),
            )
            p_nn_dual = torch.sigmoid(out["logits_fused"]).numpy()
            p_nn_map = torch.sigmoid(out["logits_map"]).numpy()
            p_nn_lid = torch.sigmoid(out["logits_lidar"]).numpy()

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
            if pair is not None and pair[0] is not None and pair[1] is not None:
                fold_ext[:, ei] = (0.55 * pair[0].predict_proba(X_ext)[:, 1] + 0.45 * pair[1].predict_proba(X_ext)[:, 1]).astype(np.float32)
        probs_ext_sum += fold_ext
        del net
        gc.collect()

    n_f = float(len(folds))
    return np.concatenate([probs_6_sum / n_f, probs_ext_sum / n_f], axis=1).astype(np.float32)


def main() -> None:
    t_start = time.time()
    seed_everything(42)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    COLAB_OUT.mkdir(parents=True, exist_ok=True)

    # Strictly CPU to prevent Metal/MPS wired memory pressure
    device = torch.device("cpu")
    print(f"[Device R10] Using gentle CPU-only mode (2 threads, 0 MB Metal wired)", flush=True)

    r10_bank_path = build_or_sync_r10_bank()
    ds_human = json.loads((SHRINES_DIR / "confirmed_human_dataset.json").read_text())
    bank_r10 = json.loads(r10_bank_path.read_text())
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())

    human_records = ds_human["confirmed_sites"] + ds_human["rejected_sites"]
    human_pts = [(float(r["lat"]), float(r["lon"])) for r in human_records]

    aux_negs = [
        r for r in bank_r10["wide_area_hard_negatives"]
        if not any(haversine_m(float(r["lat"]), float(r["lon"]), hla, hlo) <= 45.0 for hla, hlo in human_pts)
    ]
    aux_pos = [
        r for r in bank_r10["verified_aux_positives"]
        if not any(haversine_m(float(r["lat"]), float(r["lon"]), hla, hlo) <= 45.0 for hla, hlo in human_pts)
    ]

    records = human_records + aux_negs + aux_pos
    n_human = len(human_records)
    n_aux_neg = len(aux_negs)
    n_aux_pos = len(aux_pos)
    n = len(records)

    print(
        f"[Dataset R10] Total={n} examples: {n_human} pure human + {n_aux_neg} hard negatives + {n_aux_pos} QA-verified positives",
        flush=True,
    )

    store = RAMTileStore(max_mem_items=160)
    kanji_stamps = build_kanji_veto_stamps(store)
    print(f"[Dataset R10] Built {len(kanji_stamps)} Wave-6 kanji veto medoid stamps", flush=True)

    tmp_npz = WORK_DIR / "tmp_r10_postvis.npz"
    if tmp_npz.exists():
        z = np.load(tmp_npz)
        glyph_4ch = z["glyph_4ch"]
        v_ctx = z["v_ctx"]
        v_rrim = z["v_rrim"]
        base_map_f = z["base_map_f"]
        jit_patches = z["jit_patches"]
        lidar_f = z["lidar_f"]
        print(f"[Cache R10] Loaded post-ResNet18 features for {n} sites from {tmp_npz.name}", flush=True)
    else:
        t0 = time.time()
        glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
        ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
        rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
        base_map_f = np.zeros((n, BASE_MAP_DIM_R10), dtype=np.float32)
        jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
        lidar_f = np.zeros((n, LIDAR_MORPH_DIM_R10), dtype=np.float32)

        def _proc(idx_r):
            i, r = idx_r
            return i, *extract_single_record_r10(r, store, kj_index, kanji_stamps, strict_1m=False)

        chunk_sz = 96
        for s0 in range(0, n, chunk_sz):
            sub = list(enumerate(records))[s0 : s0 + chunk_sz]
            with ThreadPoolExecutor(max_workers=6) as ex:
                for i, g4, cx_u, rr_u, bmf, jp, lf in ex.map(_proc, sub):
                    glyph_4ch[i] = g4
                    ctx_u8[i] = cx_u
                    rrim_u8[i] = rr_u
                    base_map_f[i] = bmf
                    jit_patches[i] = jp
                    lidar_f[i] = lf
            store.flush_ram()
            gc.collect()
            done_n = min(s0 + chunk_sz, n)
            if done_n % 192 == 0 or done_n == n:
                print(f"  extracted {done_n}/{n} R10 multimodal samples ({time.time() - t0:.1f}s)", flush=True)

        t_vis = time.time()
        v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
        v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)
        del ctx_u8, rrim_u8
        gc.collect()
        print(f"[VisPyramid R10] Extracted 1536-d concentric ResNet18 pyramids for {n} sites in {time.time() - t_vis:.1f}s", flush=True)
        np.savez_compressed(
            tmp_npz,
            glyph_4ch=glyph_4ch,
            v_ctx=v_ctx,
            v_rrim=v_rrim,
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
        del net_dual
        gc.collect()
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
            "mode": "nested_simplex_modality_routing_v10_decoupled_kanji_cliff_chashi",
            "components": ["nn_fused", "nn_map", "nn_lidar", "tab_map", "tab_lidar", "tab_joint"],
            "weights": [round(float(x), 4) for x in w_mean],
        }

    metrics_r10_core6 = {
        "1_branch_a_map_only": compute_metrics_table(y6, m_fused, oof_branch_a),
        "2_branch_b_1m_lidar_only": compute_metrics_table(y6, m_fused, oof_branch_b),
        "3_dual_branch_neural_only": compute_metrics_table(y6, m_fused, oof_nn_dual),
        "4_proposed_r10_modality_aware_dual_branch": compute_metrics_table(y6, m_fused, oof_proposed_6),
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
        if prob_val < 0.50:
            hn_rejected_50 += 1
        sup_sw = prob_val < sweep_thr_by_cls[fp_cls]
        if sup_sw:
            hn_rejected_sweep += 1
        hn_by_fp_cls.setdefault(fp_cls, []).append(sup_sw)

    tot_hn_eval = max(1, sum(len(v) for v in hn_by_fp_cls.values()))
    pos_by_9 = {c: int(y6[:, i].sum()) for i, c in enumerate(CLASSES)}
    for i, c in enumerate(EXT_CLASSES):
        pos_by_9[c] = int(y_ext[:, i].sum())

    report = sanitize_json(
        {
            "schema": "palimpsest_multimodal_r10_eval_v1",
            "elapsed_sec": round(time.time() - t_start, 1),
            "dataset_summary": {
                "total_examples": n,
                "pure_human_examples": n_human,
                "total_human_votes_including_unsure": ds_human.get("total_votes", 840),
                "wide_area_and_multitier_hard_negatives": n_aux_neg,
                "verified_aux_positives": n_aux_pos,
                "spatial_clusters_100m": int(len(np.unique(groups))),
                "positives_by_9_classes": pos_by_9,
                "base_map_dim": BASE_MAP_DIM_R10,
                "lidar_morph_dim": LIDAR_MORPH_DIM_R10,
            },
            "learned_modality_gate_map_weights_by_class": {
                c: round(float(oof_gate_weights[y6[:, i] > 0.5, i].mean()), 4) for i, c in enumerate(CLASSES)
            },
            "ablation_5fold_spatial_cv_r10_core6": metrics_r10_core6,
            "extended_multitier_3class_oof": metrics_extended_3,
            "strict_human_benchmark_core6_oof": metrics_strict_human_core6,
            "wide_area_fp_suppression_oof": {
                "suppressed_at_sweep_threshold": hn_rejected_sweep,
                "suppressed_at_p50": hn_rejected_50,
                "total_hard_negatives_evaluated": tot_hn_eval,
                "suppression_rate_sweep_threshold": round(hn_rejected_sweep / tot_hn_eval, 4),
                "suppression_rate_p50": round(hn_rejected_50 / tot_hn_eval, 4),
                "by_false_positive_class": {
                    k: {"suppressed": int(sum(v)), "total": len(v), "rate": round(sum(v) / max(1, len(v)), 4)}
                    for k, v in sorted(hn_by_fp_cls.items())
                },
            },
            "meta_weights": meta_weights,
        }
    )

    rep_out = COLAB_OUT / "multimodal_r10_eval_report.json"
    rep_out.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    bundle = {
        "schema": "palimpsest_multimodal_r10_bundle_v1",
        "classes": ALL_9_CLASSES,
        "core_classes": CLASSES,
        "ext_classes": EXT_CLASSES,
        "base_map_dim": BASE_MAP_DIM_R10,
        "lidar_morph_dim": LIDAR_MORPH_DIM_R10,
        "kanji_veto_stamps": kanji_stamps,
        "meta_weights": meta_weights,
        "folds": fold_bundles,
    }
    mdl_out = COLAB_OUT / "multimodal_r10_models.pkl.gz"
    with gzip.open(mdl_out, "wb", compresslevel=5) as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_npz.unlink(missing_ok=True)

    sz_mb = mdl_out.stat().st_size / 1048576.0
    m_prop = metrics_r10_core6["4_proposed_r10_modality_aware_dual_branch"]
    print(
        f"[R10 Complete] Saved {mdl_out.name} ({sz_mb:.1f} MB) in {time.time() - t_start:.1f}s | "
        f"Macro PR-AUC={m_prop['macro_pr_auc']:.4f} | Macro ROC-AUC={m_prop['macro_roc_auc']:.4f} | "
        f"FP-Suppression={hn_rejected_sweep}/{tot_hn_eval} ({100.0 * hn_rejected_sweep / tot_hn_eval:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
