"""Round-11 Unified 9-Class Multimodal + Sub-Meter (0.5 m) Specialist Detector (`train_multimodal_r11.py`).

Upgrades `train_multimodal_r10.py` with:
  1. `r11_augmented_training_bank.json`:
     - Keeps `confirmed_human_dataset.json` (`863` pure human votes) 100% untouched.
     - Integrates all visually-QA-verified Multi-Tier (`TD*`) & Wave-2..Wave-9 positives (`PASS`)
       plus wide-area & Wave-8/Wave-9 visual-QA `FAIL` hard negatives (`>= 45 m` away from human votes).
  2. Sub-Meter (`0.5 m`, `z=18`) Open Bare-Earth LiDAR Upgrade (`fetch_submeter_05m_grid`) with
     seamless fallback to `1.0 m` GSI `dem1a_png@z17`.
  3. `6` New R11 Specialist Physics & Geological Features (`LIDAR_MORPH_DIM_R11 = 85`):
     - `radon_trench_score`, `holloway_depth_m`, `rampart_score` (sunken holloways `堀割道` & linear ramparts `野馬土手`)
     - `tophat_pinnacle_m`, `pinnacle_slope_contrast_deg` (narrow-radius Top-Hat rock tors `磐座` / `石丁場`)
     - `meiji_bldg_gsj` (pre-war multi-building roof block count `廃村` + AIST GSJ 1:200k igneous/chert host-rock prior)
  4. Out-of-Fold Top-K Fisher/Variance Specialist Routing for the 3 data-starved extended classes
     (`linear_earthwork`, `megalith_iwakura`, `haison_industrial`), preventing `180+`-dim feature dilution.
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
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch

torch.set_num_threads(1)

from lidar_submeter_05m import (
    compute_iwakura_megalith_metrics,
    compute_linear_earthwork_metrics,
    detect_prewar_hamlet_buildings,
    fetch_submeter_05m_grid,
    query_gsj_lithology,
    render_submeter_rrim,
)
import sweep_wave5_exhaustive_japan as sw5
from sweep_wave5_exhaustive_japan import RAMTileStore

sw5.DISK_MIN_FREE_GIB = 0.6
from train_multimodal_r5 import (
    CLASSES,
    CLASS_TO_IDX,
    SYNCRETIC_CASTLE_SHRINE_CODES,
    build_fold_stamp_banks,
    build_spatial_clusters,
    compute_metrics_table,
    compute_stamp_bank_features,
    extract_lidar_morphology_features,
    haversine_m,
    render_rrim_and_dem_grid,
    sanitize_json,
    seed_everything,
)
from train_multimodal_r6 import (
    DualBranchR6Net,
    extract_concentric_resnet18_features,
    extract_r6_extra_lidar_features,
    fit_tabular_specialist_r6,
    train_dual_fold_r6,
)
from train_multimodal_r7 import (
    extract_r7_extra_lidar_features,
    optimize_simplex_routing,
)
from train_multimodal_r8 import (
    ALL_9_CLASSES,
    EXT_CLASSES,
    compute_single_col_metrics,
    extract_single_record_r8,
)
from train_multimodal_r9 import extract_r9_extra_14
from train_multimodal_r10 import (
    BASE_MAP_DIM_R10,
    LIDAR_MORPH_DIM_R10,
    build_kanji_veto_stamps,
    extract_r10_lidar_extra_4,
    extract_r10_map_extra_4,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"
WORK_DIR = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work")

R11_EXTRA_SPEC_DIM = 6
LIDAR_MORPH_DIM_R11 = LIDAR_MORPH_DIM_R10 + R11_EXTRA_SPEC_DIM  # 85


def build_or_sync_r11_bank() -> Path:
    """Build `r11_augmented_training_bank.json` from `r10_augmented_training_bank.json` + all QA-audited sweeps."""
    r10_path = SHRINES_DIR / "r10_augmented_training_bank.json"
    r11_path = SHRINES_DIR / "r11_augmented_training_bank.json"
    bank = json.loads(r10_path.read_text())

    aux_pos: list[dict] = list(bank["verified_aux_positives"])
    hard_negs: list[dict] = list(bank["wide_area_hard_negatives"])

    all_pts = [(float(r["lat"]), float(r["lon"])) for r in aux_pos + hard_negs]

    sweep_files = [
        "tier1_2_detections.json",
        "tier3_4_8_detections.json",
        "tier5_6_7_9_detections.json",
        "wave7_zero_regions_detections.json",
        "wave8_omnibus_detections.json",
        "wave9_hard_negatives_r1.json",
        "wave9_omnibus_detections.json",
    ]
    for fn in sweep_files:
        p = COLAB_OUT / fn
        if not p.exists():
            continue
        raw_d = json.loads(p.read_text())
        for c in raw_d.get("candidates", raw_d.get("hard_negatives", [])):
            qa = c.get("qa_status", "")
            if qa not in ("PASS", "FAIL"):
                continue
            la, lo = float(c["lat"]), float(c["lon"])
            if any(haversine_m(la, lo, pla, plo) <= 45.0 for pla, plo in all_pts):
                continue
            cls_nm = c.get("predicted_class", "burial_mound")
            if cls_nm not in ALL_9_CLASSES:
                continue
            rf = str(c.get("region_folder") or "")
            ep = str(c.get("epoch") or "none")
            has_map = rf not in ("", "japan_lidar") and ep not in ("", "none", "1m_lidar")
            rec_base = {
                "id": f"R11-{c['code']}",
                "code": c["code"],
                "lat": la,
                "lon": lo,
                "region_folder": rf if has_map else "",
                "epoch": ep if has_map else "none",
                "site_name": c.get("site_name", c["code"]),
                "qa_note": c.get("qa_note", ""),
            }
            if "symbol_glyph_lat" in c:
                rec_base["symbol_glyph_lat"] = float(c["symbol_glyph_lat"])
                rec_base["symbol_glyph_lon"] = float(c["symbol_glyph_lon"])
            if qa == "PASS":
                rec_pos = {
                    **rec_base,
                    "is_positive": True,
                    "confirmed_class": cls_nm,
                    "confirmed_label": cls_nm,
                    "secondary_classes": [],
                    "evidence_modality": "map_symbol+lidar_relief" if has_map else "lidar_relief",
                }
                aux_pos.append(rec_pos)
                all_pts.append((la, lo))
            elif qa == "FAIL":
                rec_neg = {
                    **rec_base,
                    "is_positive": False,
                    "confirmed_class": "negative",
                    "confirmed_label": "Hard Negative (QA-FAIL)",
                    "false_positive_class": cls_nm,
                    "evidence_modality": "hard_negative",
                }
                hard_negs.append(rec_neg)
                all_pts.append((la, lo))

    out = {
        "schema": "palimpsest_r11_augmented_training_bank_v1",
        "note": "Strictly separated from pure human votes in confirmed_human_dataset.json.",
        "verified_aux_positives": aux_pos,
        "wide_area_hard_negatives": hard_negs,
    }
    r11_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    return r11_path


def extract_single_record_r11(
    rec: dict,
    store: RAMTileStore,
    kj_index: dict,
    kanji_stamps: list[np.ndarray],
    strict_1m: bool = False,
    use_submeter_05m: bool = True,
):
    """Extract 58-d Map Branch + 85-d LiDAR/Specialist Branch (upgrading onto `0.5 m` DEM when available)."""
    lat, lon = float(rec["lat"]), float(rec["lon"])
    sym_lat = float(rec.get("symbol_glyph_lat", lat))
    sym_lon = float(rec.get("symbol_glyph_lon", lon))
    has_offset = haversine_m(lat, lon, sym_lat, sym_lon) > 4.0

    if has_offset:
        r_map = dict(rec, lat=sym_lat, lon=sym_lon)
        g4, cx_u, _, bmf54, jp, _ = extract_single_record_r8(r_map, store, kj_index, strict_1m=False)
        _, _, rr_u, _, _, lf61 = extract_single_record_r8(rec, store, kj_index, strict_1m=strict_1m)
    else:
        g4, cx_u, rr_u, bmf54, jp, lf61 = extract_single_record_r8(rec, store, kj_index, strict_1m=strict_1m)

    rf = str(rec.get("region_folder") or "")
    ep = str(rec.get("epoch") or "")
    map_ex4 = extract_r10_map_extra_4(store, sym_lat, sym_lon, rf, ep, kanji_stamps)
    bmf58 = np.concatenate([bmf54, map_ex4], axis=0)

    # Upgrade to native 0.5m Open LiDAR where available
    el_05m = None
    if use_submeter_05m:
        el_05m, cov05, _ = fetch_submeter_05m_grid(store, lat, lon, span_m=300.0, grid_n=384)

    _, elev_192, wat_192, dem_tier, dem1a_cov = render_rrim_and_dem_grid(
        store, lat, lon, span_m=300.0, strict_1m=strict_1m
    )
    if el_05m is not None:
        elev_192 = np.array(
            Image.fromarray(el_05m, mode="F").resize((192, 192), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        dem_tier = 1.0
        dem1a_cov = max(float(dem1a_cov), float(cov05))
        rr_u = np.array(
            Image.fromarray(render_submeter_rrim(el_05m, span_m=300.0)).resize((224, 224), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        lf43 = extract_lidar_morphology_features(elev_192, wat_192, dem_tier, dem1a_cov, span_m=300.0)
        lf_r6 = extract_r6_extra_lidar_features(elev_192, dem_tier, span_m=300.0)
        lf_r7 = extract_r7_extra_lidar_features(elev_192, dem_tier, span_m=300.0)
        lf61 = np.concatenate([lf43, lf_r6, lf_r7], axis=0)

    r9_ex14 = extract_r9_extra_14(store, lat, lon, elev_192, dem_tier)
    r10_ex4 = extract_r10_lidar_extra_4(elev_192, dem_tier, span_m=300.0)

    fine_dem = el_05m if el_05m is not None else elev_192
    if dem_tier > 0.0 and float(np.isfinite(fine_dem).mean()) >= 0.50:
        med = float(np.nanmedian(fine_dem))
        fine_filled = np.where(np.isfinite(fine_dem), fine_dem, med).astype(np.float32)
        lin_m = compute_linear_earthwork_metrics(fine_filled, span_m=300.0)
        iwa_m = compute_iwakura_megalith_metrics(fine_filled, span_m=300.0)
    else:
        lin_m = {"radon_trench_score": 0.0, "holloway_depth_m": 0.0, "rampart_score": 0.0}
        iwa_m = {"tophat_pinnacle_m": 0.0, "pinnacle_slope_contrast_deg": 0.0}

    n_bldg = (
        detect_prewar_hamlet_buildings(store, sym_lat, sym_lon, rf, ep)
        if (rf and rf not in ("japan_lidar", "kanto_rapid") and ep not in ("", "none", "gazo1", "ort_usa10"))
        else 0
    )
    # Query AIST GSJ lithology only when rock pinnacle contrast is prominent (keeps API calls < 60 total)
    gsj_host = 0.0
    if iwa_m["tophat_pinnacle_m"] >= 2.6 and iwa_m["pinnacle_slope_contrast_deg"] >= 10.0:
        gsj_host = float(query_gsj_lithology(lat, lon)["is_megalith_host"])

    r11_spec6 = np.array(
        [
            lin_m["radon_trench_score"],
            lin_m["holloway_depth_m"],
            lin_m["rampart_score"],
            iwa_m["tophat_pinnacle_m"],
            iwa_m["pinnacle_slope_contrast_deg"],
            float(min(n_bldg, 20)) + 0.75 * gsj_host,
        ],
        dtype=np.float32,
    )
    lf85 = np.concatenate([lf61, r9_ex14, r10_ex4, r11_spec6], axis=0)
    return g4, cx_u, rr_u, bmf58, jp, lf85


def fit_r11_specialist_3class(
    X_tr: np.ndarray,
    y_ext_tr: np.ndarray,
    X_va: np.ndarray,
    seed: int,
    top_k: int = 28,
) -> tuple[list, np.ndarray]:
    """Out-of-fold Fisher/standardized-effect top-K feature selection + calibrated 3-model ensemble
    tailored for rare (`6–15` positive) specialist archaeological classes."""
    models = []
    preds = np.zeros((X_va.shape[0], len(EXT_CLASSES)), dtype=np.float32)

    X_tr_clean = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_va_clean = np.nan_to_num(X_va, nan=0.0, posinf=0.0, neginf=0.0)

    # Always preserve the 6 dedicated R11 specialist physics features (indices 79..84 of f_lid_raw)
    must_keep = [79, 80, 81, 82, 83, 84]

    for c_i in range(len(EXT_CLASSES)):
        yt = (y_ext_tr[:, c_i] > 0.5).astype(int)
        if yt.sum() < 2:
            models.append(None)
            continue

        pos_m = yt == 1
        neg_m = ~pos_m
        mu_p = X_tr_clean[pos_m].mean(axis=0)
        mu_n = X_tr_clean[neg_m].mean(axis=0)
        sd = X_tr_clean.std(axis=0) + 1e-5
        fisher = np.abs(mu_p - mu_n) / sd
        ranked = [int(j) for j in np.argsort(-fisher)]
        sel_cols = list(dict.fromkeys([j for j in must_keep if j < X_tr_clean.shape[1]] + ranked))[:top_k]
        sel_arr = np.array(sel_cols, dtype=np.int64)

        Xtr_s = X_tr_clean[:, sel_arr]
        Xva_s = X_va_clean[:, sel_arr]
        sc = StandardScaler().fit(Xtr_s)
        Xtr_sc = np.clip(sc.transform(Xtr_s), -5.0, 5.0)
        Xva_sc = np.clip(sc.transform(Xva_s), -5.0, 5.0)

        lr = LogisticRegression(
            C=0.20,
            class_weight="balanced",
            max_iter=400,
            random_state=seed + c_i * 11,
        ).fit(Xtr_sc, yt)

        et = ExtraTreesClassifier(
            n_estimators=260,
            max_depth=8,
            min_samples_leaf=2,
            max_features=0.50,
            class_weight="balanced_subsample",
            random_state=seed + c_i * 17,
            n_jobs=1,
        ).fit(Xtr_s, yt)

        hgb = HistGradientBoostingClassifier(
            max_iter=110,
            max_depth=3,
            learning_rate=0.045,
            min_samples_leaf=4,
            l2_regularization=2.0,
            class_weight="balanced",
            random_state=seed + c_i * 23,
        ).fit(Xtr_s, yt)

        p_lr = lr.predict_proba(Xva_sc)[:, 1]
        p_et = et.predict_proba(Xva_s)[:, 1]
        p_hg = hgb.predict_proba(Xva_s)[:, 1]
        preds[:, c_i] = (0.35 * p_lr + 0.40 * p_et + 0.25 * p_hg).astype(np.float32)
        models.append(
            {
                "sel_cols": sel_arr,
                "sc_mean": sc.mean_.astype(np.float32),
                "sc_scale": sc.scale_.astype(np.float32),
                "lr": lr,
                "et": et,
                "hgb": hgb,
            }
        )
    return models, preds


def predict_r11_specialist_3class(models_list: list, X: np.ndarray) -> np.ndarray:
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros((X_clean.shape[0], len(EXT_CLASSES)), dtype=np.float32)
    for ei, spec in enumerate(models_list):
        if not spec:
            continue
        Xs = X_clean[:, spec["sel_cols"]]
        Xsc = np.clip((Xs - spec["sc_mean"]) / np.maximum(spec["sc_scale"], 1e-6), -5.0, 5.0)
        p_lr = spec["lr"].predict_proba(Xsc)[:, 1]
        p_et = spec["et"].predict_proba(Xs)[:, 1]
        p_hg = spec["hgb"].predict_proba(Xs)[:, 1]
        out[:, ei] = (0.35 * p_lr + 0.40 * p_et + 0.25 * p_hg).astype(np.float32)
    return out


def main() -> None:
    t_start = time.time()
    seed_everything(42)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    COLAB_OUT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    print("[Device R11] Gentle CPU-only mode (2 threads, 0 MB Metal wired)", flush=True)

    r11_bank_path = build_or_sync_r11_bank()
    ds_human = json.loads((SHRINES_DIR / "confirmed_human_dataset.json").read_text())
    bank_r11 = json.loads(r11_bank_path.read_text())
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())

    human_records = ds_human["confirmed_sites"] + ds_human["rejected_sites"]
    human_pts = [(float(r["lat"]), float(r["lon"])) for r in human_records]

    aux_negs = [
        r
        for r in bank_r11["wide_area_hard_negatives"]
        if not any(haversine_m(float(r["lat"]), float(r["lon"]), hla, hlo) <= 45.0 for hla, hlo in human_pts)
    ]
    aux_pos = [
        r
        for r in bank_r11["verified_aux_positives"]
        if not any(haversine_m(float(r["lat"]), float(r["lon"]), hla, hlo) <= 45.0 for hla, hlo in human_pts)
    ]

    records = human_records + aux_negs + aux_pos
    n_human = len(human_records)
    n_aux_neg = len(aux_negs)
    n_aux_pos = len(aux_pos)
    n = len(records)

    print(
        f"[Dataset R11] Total={n} examples: {n_human} pure human + {n_aux_neg} hard negatives + {n_aux_pos} QA-verified positives",
        flush=True,
    )

    store = RAMTileStore(max_mem_items=24)
    kanji_stamps = build_kanji_veto_stamps(store)

    t0 = time.time()
    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    base_map_f = np.zeros((n, BASE_MAP_DIM_R10), dtype=np.float32)
    jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
    lidar_f = np.zeros((n, LIDAR_MORPH_DIM_R11), dtype=np.float32)

    def _proc(idx_r):
        i, r = idx_r
        return i, *extract_single_record_r11(r, store, kj_index, kanji_stamps, strict_1m=False, use_submeter_05m=True)

    chunk_sz = 80
    for s0 in range(0, n, chunk_sz):
        sub = list(enumerate(records))[s0 : s0 + chunk_sz]
        with ThreadPoolExecutor(max_workers=2) as ex:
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
        if done_n % 240 == 0 or done_n == n:
            print(f"  extracted {done_n}/{n} R11 multimodal samples ({time.time() - t0:.1f}s)", flush=True)

    t_vis = time.time()
    v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)
    del ctx_u8, rrim_u8
    gc.collect()
    print(f"[VisPyramid R11] Extracted 1536-d ResNet18 pyramids in {time.time() - t_vis:.1f}s", flush=True)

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

        net_dual, p_nn_dual, p_nn_map, p_nn_lid, _ = train_dual_fold_r6(
            tr_idx,
            va_idx,
            glyph_4ch,
            v_ctx,
            f_map_all,
            v_rrim,
            f_lid_all,
            y6,
            m_fused,
            m_map,
            m_lidar,
            device=device,
            epochs=30,
        )
        oof_nn_dual[va_idx] = p_nn_dual
        oof_nn_map_all[va_idx] = p_nn_map
        oof_nn_lid_all[va_idx] = p_nn_lid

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

        pca_rrim = PCA(n_components=16, random_state=42 + fold_i).fit(v_rrim[tr_idx])
        pca_ctx = PCA(n_components=12, random_state=84 + fold_i).fit(v_ctx[tr_idx])
        X_ext_tr = np.concatenate(
            [f_lid_tr_raw, base_map_f[tr_idx], pca_rrim.transform(v_rrim[tr_idx]), pca_ctx.transform(v_ctx[tr_idx])],
            axis=1,
        )
        X_ext_va = np.concatenate(
            [f_lid_va_raw, base_map_f[va_idx], pca_rrim.transform(v_rrim[va_idx]), pca_ctx.transform(v_ctx[va_idx])],
            axis=1,
        )
        ext_models, p_ext = fit_r11_specialist_3class(X_ext_tr, y_ext[tr_idx], X_ext_va, seed=500 + fold_i, top_k=28)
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
            w_f = optimize_simplex_routing(
                comp_all[tr_idx], y6[tr_idx, c], m_fused[tr_idx, c], zero_map_specialist=zero_map
            )
            oof_proposed_6[va_idx, c] = (comp_all[va_idx] @ w_f).astype(np.float32)
            fold_ws.append(w_f)
        w_mean = np.mean(fold_ws, axis=0)
        w_mean = w_mean / max(float(w_mean.sum()), 1e-6)
        meta_weights[cls_name] = {
            "mode": "nested_simplex_modality_routing_v11_submeter_05m_specialists",
            "components": ["nn_fused", "nn_map", "nn_lidar", "tab_map", "tab_lidar", "tab_joint"],
            "weights": [round(float(x), 4) for x in w_mean],
        }

    metrics_r11_core6 = {
        "1_branch_a_map_only": compute_metrics_table(y6, m_fused, oof_branch_a),
        "2_branch_b_1m_lidar_only": compute_metrics_table(y6, m_fused, oof_branch_b),
        "3_dual_branch_neural_only": compute_metrics_table(y6, m_fused, oof_nn_dual),
        "4_proposed_r11_modality_aware_dual_branch": compute_metrics_table(y6, m_fused, oof_proposed_6),
    }
    metrics_strict_human_core6 = compute_metrics_table(y6[:n_human], m_fused[:n_human], oof_proposed_6[:n_human])
    metrics_extended_3 = {
        cls_nm: compute_single_col_metrics(y_ext[:, i], oof_ext_3[:, i]) for i, cls_nm in enumerate(EXT_CLASSES)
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
            "schema": "palimpsest_multimodal_r11_eval_v1",
            "elapsed_sec": round(time.time() - t_start, 1),
            "dataset_summary": {
                "total_examples": int(n),
                "pure_human_examples": int(n_human),
                "total_human_votes_including_unsure": int(ds_human.get("total_votes", 863)),
                "wide_area_and_multitier_hard_negatives": int(n_aux_neg),
                "verified_aux_positives": int(n_aux_pos),
                "spatial_clusters_100m": int(len(set(groups.tolist()))),
                "base_map_dim": int(BASE_MAP_DIM_R10),
                "lidar_morph_dim": int(LIDAR_MORPH_DIM_R11),
                "positives_by_9_classes": pos_by_9,
            },
            "ablation_5fold_spatial_cv_r11_core6": metrics_r11_core6,
            "strict_human_benchmark_core6_oof": metrics_strict_human_core6,
            "extended_multitier_3class_oof": metrics_extended_3,
            "wide_area_fp_suppression_oof": {
                "total_hard_negatives_evaluated": int(tot_hn_eval),
                "suppressed_at_p50": int(hn_rejected_50),
                "suppression_rate_p50": round(hn_rejected_50 / float(tot_hn_eval), 4),
                "suppressed_at_sweep_threshold": int(hn_rejected_sweep),
                "suppression_rate_sweep_threshold": round(hn_rejected_sweep / float(tot_hn_eval), 4),
                "by_false_positive_class": {
                    k: {"suppressed": int(sum(v)), "total": len(v), "rate": round(sum(v) / len(v), 4)}
                    for k, v in sorted(hn_by_fp_cls.items())
                },
            },
            "modality_routing_weights": meta_weights,
        }
    )

    rep_path = COLAB_OUT / "multimodal_r11_eval_report.json"
    rep_txt = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    rep_path.write_text(rep_txt)
    (COLAB_OUT / "r11_DualBranch_9cls_metrics.json").write_text(rep_txt)

    model_path = COLAB_OUT / "multimodal_r11_models.pkl.gz"
    with gzip.open(model_path, "wb", compresslevel=5) as f:
        pickle.dump(
            {
                "schema": "palimpsest_multimodal_r11_bundle_v1",
                "classes_core6": list(CLASSES),
                "classes_ext3": list(EXT_CLASSES),
                "classes_all9": list(ALL_9_CLASSES),
                "base_map_dim": BASE_MAP_DIM_R10,
                "lidar_morph_dim": LIDAR_MORPH_DIM_R11,
                "kanji_veto_stamps": kanji_stamps,
                "meta_weights": meta_weights,
                "folds": fold_bundles,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    prop = metrics_r11_core6["4_proposed_r11_modality_aware_dual_branch"]
    print(
        f"[R11 Complete] Core-6 Macro ROC-AUC={prop['macro_roc_auc']:.4f} PR-AUC={prop['macro_pr_auc']:.4f} "
        f"Best-F1={prop['macro_best_f1']:.4f} | Strict Human ROC-AUC={metrics_strict_human_core6['macro_roc_auc']:.4f}",
        flush=True,
    )
    for k_ext, v_ext in metrics_extended_3.items():
        print(
            f"  [Specialist {k_ext:18s}] pos={v_ext['positives']:2d} ROC-AUC={v_ext['roc_auc']:.4f} "
            f"PR-AUC={v_ext['pr_auc']:.4f} Best-F1={v_ext['best_f1']:.4f}",
            flush=True,
        )
    print(
        f"  [Hard-Negative Suppression] {hn_rejected_sweep}/{tot_hn_eval} ({100.0 * hn_rejected_sweep / tot_hn_eval:.1f}%) "
        f"saved -> {rep_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
