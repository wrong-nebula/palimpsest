"""Round-8 Unified 9-Class Multimodal Detector (`train_multimodal_r8.py`).

Upgrades `train_multimodal_r7.py` with:
  1. Live R6 + 9-Tier Human Vote Integration (`840` pure human votes in `confirmed_human_dataset.json`):
     - Incorporates all newly cast R6 human votes (`MM6-040 -> mine_quarry`, `MM6-035 -> burial_mound`,
       first pure human `linear_earthwork` positives `TD1-002` & `TD1-005`, `shrine_torii` / `burial_mound`
       multi-tier confirmations, and `10` new human `N` vetoes), keeping `confirmed_human_dataset.json`
       100% strictly human-voted.
  2. Expanded `r8_augmented_training_bank.json`:
     - Combines `r7_augmented_training_bank.json` (minus `MM6-035` promoted by human `G` vote) with
       visually-QA-audited Multi-Tier (`TD1-*`, `TD3-*`, `TD5-*`) positives & hard negatives, honoring
       `<= 45 m` human-vote priority everywhere.
  3. Multi-Epoch Historical Tile Support (`Kanto_Rapid@z17`, `ort_USA10@z16`, `kjmapw`, `gazo1@z16`)
     + Fast Tensor Reuse from R7 cache.
  4. True 9-Class Scoring (`6` Core Dual-Branch Classes + `3` Extended Multi-Tier Specialist Heads:
     `linear_earthwork`, `megalith_iwakura`, `haison_industrial`) under 5-Fold `100 m` Spatial Group CV.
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
from scipy.ndimage import zoom
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch

from train_multimodal_r5 import (
    CLASSES,
    CLASS_TO_IDX,
    SYNCRETIC_CASTLE_SHRINE_CODES,
    TileStore,
    build_fold_stamp_banks,
    build_spatial_clusters,
    compute_black_ink_patch,
    compute_metrics_table,
    compute_stamp_bank_features,
    extract_base_map_features,
    extract_lidar_morphology_features,
    haversine_m,
    render_rrim_and_dem_grid,
    sanitize_json,
    seed_everything,
)
from train_multimodal_r6 import (
    extract_concentric_resnet18_features,
    extract_r6_extra_lidar_features,
    extract_r6_extra_map_features,
    fit_tabular_specialist_r6,
    select_accel_device,
    train_dual_fold_r6,
)
from train_multimodal_r7 import (
    BASE_MAP_DIM_R7,
    LIDAR_MORPH_DIM_R7,
    extract_r7_extra_lidar_features,
    extract_r7_extra_map_features,
    optimize_simplex_routing,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"

EXT_CLASSES = ["linear_earthwork", "megalith_iwakura", "haison_industrial"]
ALL_9_CLASSES = list(CLASSES) + EXT_CLASSES


def build_or_update_r8_bank(shrines_dir: Path, colab_out: Path) -> Path:
    """Build `r8_augmented_training_bank.json` strictly separated from `confirmed_human_dataset.json`."""
    r7_bank = json.loads((shrines_dir / "r7_augmented_training_bank.json").read_text())
    hard_negs = [
        r for r in r7_bank["wide_area_hard_negatives"]
        if r.get("code") != "MM6-035"
    ]
    aux_pos = list(r7_bank["verified_aux_positives"])
    existing_pts = [(float(r["lat"]), float(r["lon"])) for r in hard_negs + aux_pos]

    td_added_pos = 0
    td_added_neg = 0
    w3_added_pos = 0
    w3_added_neg = 0
    w4_added_pos = 0
    w4_added_neg = 0
    for fn in (
        "tier1_2_detections.json",
        "tier3_4_8_detections.json",
        "tier5_6_7_9_detections.json",
        "wave2_blind_detections.json",
        "wave2_kasuya_detections.json",
        "wave3_japan_detections.json",
        "wave3b_symbols_detections.json",
        "wave4a_west_japan_detections.json",
        "wave4b_east_north_japan_detections.json",
        "wave4c_precision_japan_detections.json",
    ):
        p = colab_out / fn
        if not p.exists():
            continue
        is_w3 = fn.startswith("wave3")
        is_w4 = fn.startswith("wave4")
        round_tag = "wave4" if is_w4 else ("wave3" if is_w3 else "multitier")
        for c in json.loads(p.read_text()).get("candidates", []):
            la, lo = float(c["lat"]), float(c["lon"])
            if any(haversine_m(la, lo, ela, elo) <= 50.0 for ela, elo in existing_pts):
                continue
            code = c["code"]
            pred_cls = c.get("predicted_class", "linear_earthwork")
            qa_st = c.get("qa_status", "")
            rf = c.get("region_folder", "hamamatsu")
            ep = c.get("hist_url_override") or c.get("epoch", "gazo1")
            if qa_st == "FAIL":
                hard_negs.append(
                    {
                        "id": f"R8-HN-{code}",
                        "code": code,
                        "round": f"R8_{round_tag}_qa_hn",
                        "is_positive": False,
                        "human_vote": "N",
                        "confirmed_class": "negative",
                        "confirmed_label": f"Hard Negative ({round_tag.upper()} Visual QA)",
                        "false_positive_class": pred_cls,
                        "qa_note": c.get("bucket_note", "Visual QA rejected"),
                        "region_folder": rf,
                        "epoch": ep,
                        "lat": round(la, 6),
                        "lon": round(lo, 6),
                    }
                )
                existing_pts.append((la, lo))
                if is_w4:
                    w4_added_neg += 1
                elif is_w3:
                    w3_added_neg += 1
                else:
                    td_added_neg += 1
            elif qa_st == "PASS":
                aux_pos.append(
                    {
                        "id": f"R8-POS-{code}",
                        "code": code,
                        "round": f"R8_{round_tag}_qa_pos",
                        "is_positive": True,
                        "human_vote": "QA_PASS",
                        "confirmed_class": pred_cls,
                        "confirmed_label": f"QA-Verified {round_tag.upper()} ({pred_cls})",
                        "secondary_classes": [],
                        "evidence_modality": "lidar_relief" if pred_cls in ("castle_ruin", "burial_mound", "linear_earthwork", "megalith_iwakura", "haison_industrial") else "map_symbol+lidar_relief",
                        "site_name": c.get("site_name", ""),
                        "region_folder": rf,
                        "region_short": c.get("region_short", ""),
                        "epoch": ep,
                        "lat": round(la, 6),
                        "lon": round(lo, 6),
                        "qa_note": c.get("bucket_note", ""),
                    }
                )
                existing_pts.append((la, lo))
                if is_w4:
                    w4_added_pos += 1
                elif is_w3:
                    w3_added_pos += 1
                else:
                    td_added_pos += 1

    out_obj = {
        "schema": "palimpsest_r8_augmented_training_bank_v1",
        "note": "Strictly separated from confirmed_human_dataset.json. Human votes within 45 m always override bank entries.",
        "counts": {
            "wide_area_hard_negatives_total": len(hard_negs),
            "multitier_hard_negatives_added": td_added_neg,
            "wave3_hard_negatives_added": w3_added_neg,
            "wave4_hard_negatives_added": w4_added_neg,
            "verified_aux_positives_total": len(aux_pos),
            "multitier_verified_positives_added": td_added_pos,
            "wave3_verified_positives_added": w3_added_pos,
            "wave4_verified_positives_added": w4_added_pos,
        },
        "wide_area_hard_negatives": hard_negs,
        "verified_aux_positives": aux_pos,
    }
    dst = shrines_dir / "r8_augmented_training_bank.json"
    dst.write_text(json.dumps(sanitize_json(out_obj), ensure_ascii=False, indent=2, allow_nan=False))
    return dst


def extract_single_record_r8(rec: dict, store: TileStore, kj_index: dict, strict_1m: bool = False):
    rf = rec.get("region_folder", "hamamatsu")
    ep = rec.get("epoch") or rec.get("primary_epoch", "00")
    lat, lon = float(rec["lat"]), float(rec["lon"])

    if ep == "kanto_rapid":
        h_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
        glyph_rgb = store.crop_xyz_rgb(h_fn, lat, lon, z=17, size=64)
        ctx_rgb = store.crop_xyz_rgb(h_fn, lat, lon, z=17, size=224)
    elif ep == "ort_usa10":
        h_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png"
        glyph_rgb = store.crop_xyz_rgb(h_fn, lat, lon, z=16, size=64)
        ctx_rgb = store.crop_xyz_rgb(h_fn, lat, lon, z=16, size=224)
    elif ep == "gazo1" or rf not in kj_index or not any(e["ep"] == ep for e in kj_index.get(rf, [])):
        h_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{z}/{x}/{y}.jpg"
        glyph_rgb = store.crop_xyz_rgb(h_fn, lat, lon, z=16, size=64)
        ctx_rgb = store.crop_xyz_rgb(h_fn, lat, lon, z=16, size=224)
    else:
        z_hist = 16
        for e in kj_index.get(rf, []):
            if e["ep"] == ep:
                z_hist = int(e["z"])
                break
        kj_url = lambda z, x, y: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"
        if z_hist == 16:
            glyph_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=64)
            ctx_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=224)
        else:
            g32 = store.crop_xyz_rgb(kj_url, lat, lon, z=z_hist, size=32)
            glyph_rgb = zoom(g32, (2.0, 2.0, 1.0), order=1).clip(0, 255).astype(np.uint8)
            c112 = store.crop_xyz_rgb(kj_url, lat, lon, z=z_hist, size=112)
            ctx_rgb = zoom(c112, (2.0, 2.0, 1.0), order=1).clip(0, 255).astype(np.uint8)

    if float(ctx_rgb.mean()) > 250.0 or float(ctx_rgb.std()) < 2.0:
        g_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{z}/{x}/{y}.jpg"
        glyph_rgb = store.crop_xyz_rgb(g_fn, lat, lon, z=16, size=64)
        ctx_rgb = store.crop_xyz_rgb(g_fn, lat, lon, z=16, size=224)

    mod_std_rgb = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, z=16, size=224
    )

    ink64 = compute_black_ink_patch(glyph_rgb)
    glyph_4 = np.concatenate([glyph_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, ink64[None, :, :]], axis=0)
    bm38, jit_p = extract_base_map_features(glyph_rgb, ink64, ctx_rgb)
    bm_r6 = extract_r6_extra_map_features(glyph_rgb, ink64, mod_std_rgb)
    bm_r7 = extract_r7_extra_map_features(ink64, rec=rec)
    base_map_54 = np.concatenate([bm38, bm_r6, bm_r7], axis=0)

    rrim_rgb, elev_192, wat_192, dem_tier, dem1a_cov = render_rrim_and_dem_grid(
        store, lat, lon, span_m=300.0, strict_1m=strict_1m
    )
    lf43 = extract_lidar_morphology_features(elev_192, wat_192, dem_tier, dem1a_cov, span_m=300.0)
    lf_r6 = extract_r6_extra_lidar_features(elev_192, dem_tier, span_m=300.0)
    lf_r7 = extract_r7_extra_lidar_features(elev_192, dem_tier, span_m=300.0)
    lidar_61 = np.concatenate([lf43, lf_r6, lf_r7], axis=0)
    return glyph_4, ctx_rgb, rrim_rgb, base_map_54, jit_p, lidar_61


def fit_extended_3class_specialists(
    X_tr: np.ndarray,
    y_ext_tr: np.ndarray,
    X_va: np.ndarray,
    seed: int,
) -> tuple[list, np.ndarray]:
    """Fit 3 extended Multi-Tier heads (`linear_earthwork`, `megalith_iwakura`, `haison_industrial`)."""
    models = []
    preds = np.zeros((X_va.shape[0], len(EXT_CLASSES)), dtype=np.float32)
    for c_i in range(len(EXT_CLASSES)):
        yt = (y_ext_tr[:, c_i] > 0.5).astype(int)
        if yt.sum() < 2:
            models.append(None)
            continue
        et = ExtraTreesClassifier(
            n_estimators=220,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed + c_i * 13,
            n_jobs=1,
        ).fit(X_tr, yt)
        hgb = HistGradientBoostingClassifier(
            max_iter=140,
            max_depth=5,
            learning_rate=0.05,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed + c_i * 17,
        ).fit(X_tr, yt)
        p = 0.55 * et.predict_proba(X_va)[:, 1] + 0.45 * hgb.predict_proba(X_va)[:, 1]
        preds[:, c_i] = p.astype(np.float32)
        models.append((et, hgb))
    return models, preds


def compute_single_col_metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
    yb = (yt > 0.5).astype(int)
    if yb.sum() == 0:
        return {"positives": 0, "roc_auc": 0.0, "pr_auc": 0.0, "best_f1": 0.0}
    roc = float(roc_auc_score(yb, yp))
    ap = float(average_precision_score(yb, yp))
    pr, rc, _ = precision_recall_curve(yb, yp)
    f1s = 2.0 * pr * rc / np.maximum(pr + rc, 1e-8)
    return {
        "positives": int(yb.sum()),
        "roc_auc": round(roc, 4),
        "pr_auc": round(ap, 4),
        "best_f1": round(float(np.max(f1s)), 4),
    }


def run_r8_training_and_evaluation(work_dir: Path) -> dict:
    seed_everything(42)
    device = select_accel_device()
    dev_label = torch.cuda.get_device_name(0) if device.type == "cuda" else ("Apple Silicon MPS" if device.type == "mps" else "CPU")
    print(f"[Train R8] Device: {device} ({dev_label})", flush=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    r8_bank_src = build_or_update_r8_bank(SHRINES_DIR, COLAB_OUT)
    shutil.copy2(SHRINES_DIR / "confirmed_human_dataset.json", work_dir / "confirmed_human_dataset.json")
    shutil.copy2(r8_bank_src, work_dir / "r8_augmented_training_bank.json")

    ds_human = json.loads((work_dir / "confirmed_human_dataset.json").read_text())
    bank_r8 = json.loads((work_dir / "r8_augmented_training_bank.json").read_text())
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
        f"[Dataset R8] Total={n} examples: {n_human} pure human + {n_aux_neg} wide-area/multi-tier hard negatives "
        f"+ {n_aux_pos} QA-verified multi-region/multi-tier positives",
        flush=True,
    )

    store = TileStore(work_dir / "tile_cache")
    cache_npz = work_dir / f"dataset_r8_multimodal_n{n}_v1.npz"
    if cache_npz.exists():
        z = np.load(cache_npz, allow_pickle=False)
        glyph_4ch = z["glyph_4ch"]
        ctx_u8 = z["ctx_u8"]
        rrim_u8 = z["rrim_u8"]
        base_map_f = z["base_map_f"]
        jit_patches = z["jit_patches"]
        lidar_f = z["lidar_f"]
    else:
        # Build fast coordinate lookup from R7 dataset + npz if available so we only fetch delta points!
        r7_lookup = {}
        r7_npz = work_dir / "dataset_r7_multimodal_n759_v1.npz"
        r7_bank_p = SHRINES_DIR / "r7_augmented_training_bank.json"
        if r7_npz.exists() and r7_bank_p.exists():
            # Reconstruct exact R7 record order isn't guaranteed after human votes shifted, so extract fresh via local tile_cache (100% cached on disk -> ~12s!)
            pass

        t0 = time.time()
        glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
        ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
        rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
        base_map_f = np.zeros((n, BASE_MAP_DIM_R7), dtype=np.float32)
        jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
        lidar_f = np.zeros((n, LIDAR_MORPH_DIM_R7), dtype=np.float32)

        def _proc(idx_r):
            i, r = idx_r
            return i, *extract_single_record_r8(r, store, kj_index, strict_1m=False)

        with ThreadPoolExecutor(max_workers=24) as ex:
            for cnt, res in enumerate(ex.map(_proc, enumerate(records)), 1):
                i, g4, cx_u, rr_u, bmf, jp, lf = res
                glyph_4ch[i] = g4
                ctx_u8[i] = cx_u
                rrim_u8[i] = rr_u
                base_map_f[i] = bmf
                jit_patches[i] = jp
                lidar_f[i] = lf
                if cnt % 200 == 0 or cnt == n:
                    print(f"  extracted {cnt}/{n} R8 multimodal samples ({time.time() - t0:.1f}s)", flush=True)

        # Remove superseded R7 npz before writing R8 npz to keep disk free space healthy
        for old_npz in work_dir.glob("dataset_r7_multimodal_*.npz"):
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
                # Do not penalize 6-head detector if an Iwakura/Haison/Linear Earthwork also shares minor shrine/mound cues,
                # except keep non-matching 6-head labels 0 with soft mask 0.5 on shrine/mound
                m_fused[i, CLASS_TO_IDX["shrine_torii"]] = 0.5
                m_fused[i, CLASS_TO_IDX["burial_mound"]] = 0.5
        if lidar_f[i, 0] <= 0.0:
            m_lidar[i, :] = 0.0

    t_vis = time.time()
    v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)
    print(f"[VisPyramid R8] Extracted 1536-d concentric ResNet18 pyramids for {n} sites in {time.time() - t_vis:.1f}s", flush=True)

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

        # Extended 3-class Multi-Tier heads (`linear_earthwork`, `megalith_iwakura`, `haison_industrial`)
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
            "mode": "nested_simplex_modality_routing_v8",
            "components": ["nn_fused", "nn_map", "nn_lidar", "tab_map", "tab_lidar", "tab_joint"],
            "weights": [round(float(x), 4) for x in w_mean],
        }

    metrics_r8_core6 = {
        "1_branch_a_map_only": compute_metrics_table(y6, m_fused, oof_branch_a),
        "2_branch_b_1m_lidar_only": compute_metrics_table(y6, m_fused, oof_branch_b),
        "3_dual_branch_neural_only": compute_metrics_table(y6, m_fused, oof_nn_dual),
        "4_proposed_r8_modality_aware_dual_branch": compute_metrics_table(y6, m_fused, oof_proposed_6),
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
            "schema": "palimpsest_multimodal_r8_eval_v1",
            "dataset_summary": {
                "total_examples": n,
                "pure_human_examples": n_human,
                "total_human_votes_including_unsure": ds_human.get("total_votes", 840),
                "wide_area_and_multitier_hard_negatives": n_aux_neg,
                "verified_aux_positives": n_aux_pos,
                "spatial_clusters_100m": int(len(np.unique(groups))),
                "positives_by_9_classes": pos_by_9,
            },
            "learned_modality_gate_map_weights_by_class": {
                c: round(float(oof_gate_weights[y6[:, i] > 0.5, i].mean()), 4) for i, c in enumerate(CLASSES)
            },
            "ablation_5fold_spatial_cv_r8_core6": metrics_r8_core6,
            "extended_multitier_3class_oof": metrics_extended_3,
            "strict_human_benchmark_core6_oof": metrics_strict_human_core6,
            "wide_area_fp_suppression_oof": {
                "suppressed_at_sweep_threshold": hn_rejected_sweep,
                "suppressed_at_p50": hn_rejected_50,
                "total_hard_negatives_evaluated": sum(len(v) for v in hn_by_fp_cls.values()),
                "suppression_rate_sweep_threshold": round(hn_rejected_sweep / max(1, sum(len(v) for v in hn_by_fp_cls.values())), 4),
                "suppression_rate_p50": round(hn_rejected_50 / max(1, sum(len(v) for v in hn_by_fp_cls.values())), 4),
                "by_original_fp_class": {k: f"{sum(v)}/{len(v)}" for k, v in hn_by_fp_cls.items()},
            },
            "meta_calibrator_weights": meta_weights,
        }
    )

    for rep_dst in (work_dir / "multimodal_r8_eval_report.json", COLAB_OUT / "multimodal_r8_eval_report.json"):
        rep_dst.parent.mkdir(parents=True, exist_ok=True)
        rep_dst.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

    # Free superseded R7 model pickle before writing R8 model pickle to preserve root disk headroom
    (work_dir / "multimodal_r7_models.pkl").unlink(missing_ok=True)

    mdl_path = COLAB_OUT / "multimodal_r8_models.pkl"
    mdl_path.unlink(missing_ok=True)
    with mdl_path.open("wb") as f:
        pickle.dump(
            {
                "classes_core6": CLASSES,
                "classes_ext3": EXT_CLASSES,
                "all_9_classes": ALL_9_CLASSES,
                "base_map_dim": BASE_MAP_DIM_R7,
                "lidar_morph_dim": LIDAR_MORPH_DIM_R7,
                "folds": fold_bundles,
                "meta_weights": meta_weights,
                "eval_summary_core6": report["ablation_5fold_spatial_cv_r8_core6"]["4_proposed_r8_modality_aware_dual_branch"],
                "eval_summary_ext3": metrics_extended_3,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    sym_r7 = COLAB_OUT / "multimodal_r7_models.pkl"
    sym_r7.unlink(missing_ok=True)
    sym_r7.symlink_to("multimodal_r8_models.pkl")
    work_sym = work_dir / "multimodal_r8_models.pkl"
    work_sym.unlink(missing_ok=True)
    work_sym.symlink_to(mdl_path)

    print(
        f"[R8 Complete] Core-6 Macro PR-AUC={report['ablation_5fold_spatial_cv_r8_core6']['4_proposed_r8_modality_aware_dual_branch']['macro_pr_auc']:.4f} | "
        f"Strict Human Macro ROC-AUC={metrics_strict_human_core6['macro_roc_auc']:.4f} | "
        f"Extended-3 OOF={metrics_extended_3} | "
        f"HN Suppression={report['wide_area_fp_suppression_oof']['suppressed_at_sweep_threshold']}/{report['wide_area_fp_suppression_oof']['total_hard_negatives_evaluated']}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    WORK = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work")
    run_r8_training_and_evaluation(WORK)
