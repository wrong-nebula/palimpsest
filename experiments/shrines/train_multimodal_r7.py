"""Round-7 Hardened Dual-Branch Multimodal Detector (`train_multimodal_r7.py`).

Upgrades `train_multimodal_r6.py` with:
  1. Live Human-Vote Integration + Expanded R7 Hard-Negative & Multi-Region Bank (`759` examples):
     - Always reads the latest `experiments/shrines/confirmed_human_dataset.json` (`724+` pure human votes,
       never polluted by synthetic/QA labels; human votes override any overlapping bank sample within 45 m).
     - Builds `experiments/shrines/r7_augmented_training_bank.json` combining R6's `40` `100 km²` MM5 hard negatives,
       `25` verified `1 m` LiDAR `山城` exemplars, AND R6's `67` multi-region (`hamamatsu_north` + `fukuoka_chikuho`)
       visual-QA-audited candidates (`43` new hard negatives + `24` QA-verified discoveries).
  2. Branch A Kanji-Gate, `C_4` Rotational Symmetry, Halo Isolation & Surya OCR 2.5 Features (`+8` -> `54` base + `18` stamp = `72`-d):
     - Connected-component ink area & aspect ratio, `r = 11 px` white-halo spillover veto, `90°` rotational `卍` symmetry,
       `⛩` upper-lintel vs open-portal contrast, and `datalab-to/surya-ocr-2.5` center-kanji veto + sacred/mine lexicon priors.
  3. Branch B `1 m` LiDAR TPI Valley Veto, *Horikiri* Saddle-Cut, Multi-Scale DoG & Linear/Annular Earthwork Features (`+8` -> `61`-d):
     - Crushes valley-floor / river-confluence `⛫` false positives (`tpi_broad_140m`), measures transverse ridge `堀切`
       notches, and adds multi-scale Difference-of-Gaussians + 8-angle directional linear bank/trough & annular pit filters.
  4. Nested Simplex Modality-Aware Routing Optimization (strictly enforcing zero 2D map weight on 3D `⛫`/`∴` terrain classes).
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
from scipy.ndimage import gaussian_filter, label as cc_label, zoom
from sklearn.metrics import average_precision_score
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
    CONCENTRIC_VIS_DIM,
    DualBranchR6Net,
    extract_concentric_resnet18_features,
    extract_r6_extra_lidar_features,
    extract_r6_extra_map_features,
    fit_tabular_specialist_r6,
    select_accel_device,
    train_dual_fold_r6,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"

BASE_MAP_DIM_R7 = 54    # 46 R6 + 8 kanji-halo / C4-symmetry / Surya OCR 2.5 features
LIDAR_MORPH_DIM_R7 = 61  # 53 R6 + 8 TPI valley veto / horikiri / DoG / directional linear / annular features

SACRED_OR_MINE_KANJI = (
    "神社", "稲荷", "八幡", "天神", "天満", "白山", "熊野", "諏訪", "山神", "山の神", "権現", "浅間", "愛宕",
    "寺", "院", "観音", "薬師", "地蔵", "不動", "阿弥陀",
    "炭坑", "炭鉱", "鉱山", "銅山", "金山", "銀山", "坑",
    "城", "館", "古墳", "塚",
)


def build_or_update_r7_bank(shrines_dir: Path, colab_out: Path) -> Path:
    """Construct `r7_augmented_training_bank.json` strictly separated from `confirmed_human_dataset.json`."""
    r6_bank = json.loads((shrines_dir / "r6_augmented_training_bank.json").read_text())
    mm6_disc_path = colab_out / "multimodal_r6_multiregion_discoveries.json"
    surya_path = colab_out / "mm6_surya25_ocr.json"
    surya_map = json.loads(surya_path.read_text()) if surya_path.exists() else {}

    hard_negs = list(r6_bank["wide_area_hard_negatives"])
    aux_pos = list(r6_bank["verified_yamajiro_exemplars"])

    existing_pts = [(float(r["lat"]), float(r["lon"])) for r in hard_negs + aux_pos]

    mm6_added_neg = 0
    mm6_added_pos = 0
    if mm6_disc_path.exists():
        mm6_items = json.loads(mm6_disc_path.read_text()).get("discoveries", [])
        for d in mm6_items:
            la, lo = float(d["lat"]), float(d["lon"])
            if any(haversine_m(la, lo, ela, elo) <= 55.0 for ela, elo in existing_pts):
                continue
            did = d["discovery_id"]
            rf = d.get("region_folder", "hamamatsu")
            eps = [e.split(":")[-1] for e in d.get("epochs_present", []) if ":" in e and "dem1a" not in e]
            ep = eps[0] if eps else ("00" if rf == "fukuoka" else "2man")
            ocr_rec = surya_map.get(did, {})
            qa_st = d.get("visual_qa_status", "")
            pred_cls = d["predicted_class"]

            if qa_st == "FAIL":
                hard_negs.append(
                    {
                        "id": f"R7-HN-{did}",
                        "code": did,
                        "round": "R7_mm6_qa_hn",
                        "is_positive": False,
                        "human_vote": "N",
                        "confirmed_class": "negative",
                        "confirmed_label": "Hard Negative (R6 Multi-Region Visual QA)",
                        "false_positive_class": pred_cls,
                        "qa_note": d.get("visual_qa_note", "Visual QA rejected"),
                        "region_folder": rf,
                        "epoch": ep,
                        "lat": round(la, 6),
                        "lon": round(lo, 6),
                        "surya_cjk_tokens": ocr_rec.get("cjk_tokens", []),
                        "surya_center_cjk": ocr_rec.get("center_overlapping_cjk", []),
                    }
                )
                existing_pts.append((la, lo))
                mm6_added_neg += 1
            elif qa_st == "PASS" and pred_cls in CLASS_TO_IDX:
                ev_mod = "lidar_relief" if pred_cls in ("castle_ruin", "burial_mound") else "map_symbol"
                aux_pos.append(
                    {
                        "id": f"R7-POS-{did}",
                        "code": did,
                        "round": "R7_mm6_qa_pos",
                        "is_positive": True,
                        "confirmed_class": pred_cls,
                        "confirmed_label": f"QA-Verified {pred_cls} ({did})",
                        "evidence_modality": ev_mod,
                        "site_name": d.get("wikidata_name") or "",
                        "region_folder": rf,
                        "epoch": ep,
                        "lat": round(la, 6),
                        "lon": round(lo, 6),
                        "surya_cjk_tokens": ocr_rec.get("cjk_tokens", d.get("ocr_kanji_nearby", [])),
                        "surya_center_cjk": ocr_rec.get("center_overlapping_cjk", []),
                    }
                )
                existing_pts.append((la, lo))
                mm6_added_pos += 1

    out_bank = {
        "schema": "palimpsest_r7_augmented_training_bank_v1",
        "note": "Strictly separated from confirmed_human_dataset.json. Combines R6 bank + 67 visual-QA-verified R6 multi-region candidates + Surya OCR 2.5 metadata.",
        "wide_area_hard_negatives_count": len(hard_negs),
        "mm6_hard_negatives_added": mm6_added_neg,
        "verified_aux_positives_count": len(aux_pos),
        "mm6_positives_added": mm6_added_pos,
        "wide_area_hard_negatives": hard_negs,
        "verified_aux_positives": aux_pos,
    }
    out_path = shrines_dir / "r7_augmented_training_bank.json"
    out_path.write_text(json.dumps(sanitize_json(out_bank), ensure_ascii=False, indent=2, allow_nan=False))
    return out_path


def extract_r7_extra_map_features(ink64: np.ndarray, rec: dict | None = None) -> np.ndarray:
    """Compute 8 targeted kanji-halo, C4 symmetry, lintel-portal, and Surya OCR 2.5 features."""
    cy, cx = 32, 32
    sub32 = (ink64[cy - 16 : cy + 16, cx - 16 : cx + 16] > 0.24).astype(np.int32)
    lbl, n_cc = cc_label(sub32)
    center_lbls = set(np.unique(lbl[11:21, 11:21])) - {0}
    if center_lbls:
        cc_mask = np.isin(lbl, list(center_lbls))
        cc_area_frac = float(cc_mask.mean())
        ys, xs = np.where(cc_mask)
        bh = float(ys.max() - ys.min() + 1)
        bw = float(xs.max() - xs.min() + 1)
        cc_aspect_asym = abs(bh - bw) / max(bh, bw, 1.0)
    else:
        cc_area_frac = 0.0
        cc_aspect_asym = 0.0

    # White-halo spillover ring at r = 11 px (22x22 perimeter around center)
    ring22 = ink64[cy - 11 : cy + 11, cx - 11 : cx + 11]
    perim_vals = np.concatenate([ring22[0, :], ring22[-1, :], ring22[1:-1, 0], ring22[1:-1, -1]])
    border_spill_r11 = float((perim_vals > 0.22).mean())

    # 4-quadrant ink balance inside 18x18
    c18 = ink64[cy - 9 : cy + 9, cx - 9 : cx + 9]
    q_means = [
        float(c18[:9, :9].mean()),
        float(c18[:9, 9:].mean()),
        float(c18[9:, :9].mean()),
        float(c18[9:, 9:].mean()),
    ]
    quad_balance = float(min(q_means) / (max(q_means) + 1e-4))

    # Torii upper horizontal crossbar vs open lower central portal contrast
    torii_top_bar = float(ink64[cy - 7 : cy - 2, cx - 7 : cx + 7].mean())
    torii_mid_open = float(ink64[cy + 1 : cy + 7, cx - 3 : cx + 3].mean())
    torii_lintel_portal = torii_top_bar - 1.35 * torii_mid_open

    # 90-degree C4 rotational self-correlation inside 16x16 (peaks strongly on 卍!)
    c16 = ink64[cy - 8 : cy + 8, cx - 8 : cx + 8]
    c16_z = c16 - float(c16.mean())
    denom = float(np.sum(c16_z * c16_z)) + 1e-6
    rot90_corr = float(np.sum(c16_z * np.rot90(c16_z)) / denom)

    # Surya OCR 2.5 signals (0 when neutral / unavailable so spatial generalization stays unbiased)
    cjk_toks = (rec or {}).get("surya_cjk_tokens") or []
    center_cjk = (rec or {}).get("surya_center_cjk") or []
    joined_toks = " ".join(cjk_toks)
    has_lex = any(kw in joined_toks for kw in SACRED_OR_MINE_KANJI)
    surya_center_veto = 1.0 if (len(center_cjk) > 0 and not has_lex) else 0.0
    surya_lex_boost = 1.0 if has_lex else 0.0

    return np.array(
        [
            cc_area_frac,
            cc_aspect_asym,
            border_spill_r11,
            quad_balance,
            torii_lintel_portal,
            rot90_corr,
            surya_center_veto,
            surya_lex_boost,
        ],
        dtype=np.float32,
    )


def extract_r7_extra_lidar_features(elev_192: np.ndarray, dem_tier: float, span_m: float = 300.0) -> np.ndarray:
    """Compute 8 multi-scale geomorphology features: TPI valley veto, horikiri cut, DoG, linear & annular."""
    if dem_tier <= 0.0:
        return np.zeros(8, dtype=np.float32)

    h, w = elev_192.shape
    cell_m = span_m / float(h)  # ~1.5625 m/px
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr_m = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) * cell_m

    # 1. Broad Topographic Position Index (TPI 140m) — negative in valley bottoms, strongly positive on ridge peaks
    z_core = float(np.median(elev_192[rr_m <= 15.0]))
    z_ring140 = float(np.median(elev_192[(rr_m >= 105.0) & (rr_m <= 148.0)]))
    tpi_broad_140m = z_core - z_ring140

    # 2. Transverse ridge-axis Horikiri (堀切) saddle-notch detector across 4 ridge axes
    lrm = elev_192 - gaussian_filter(elev_192, sigma=14.0 / cell_m)
    best_notch = 0.0
    for ang in (0.0, math.pi * 0.25, math.pi * 0.5, math.pi * 0.75):
        ca, sa = math.cos(ang), math.sin(ang)
        notch_vals = []
        for dist_m in (-36.0, -26.0, 26.0, 36.0):
            py = int(round(cy + (dist_m / cell_m) * sa))
            px = int(round(cx + (dist_m / cell_m) * ca))
            if 4 <= py < h - 4 and 4 <= px < w - 4:
                notch_vals.append(-float(np.min(lrm[py - 2 : py + 3, px - 2 : px + 3])))
        if notch_vals:
            best_notch = max(best_notch, float(np.max(notch_vals)))

    # 3-4. Multi-scale Difference-of-Gaussians (Iwakura/Fujizuka spire vs Kofun/Bailey dome)
    g_fine = gaussian_filter(elev_192, sigma=1.8 / cell_m)
    g_mid = gaussian_filter(elev_192, sigma=6.2 / cell_m)
    g_coarse = gaussian_filter(elev_192, sigma=21.0 / cell_m)
    dog_iwakura = float(np.max((g_fine - g_mid)[cy - 4 : cy + 5, cx - 4 : cx + 5]))
    dog_kofun = float(np.max((g_mid - g_coarse)[cy - 5 : cy + 6, cx - 5 : cx + 6]))

    # 5-6. 8-angle directional Radon/line-integral LRM magnitude & anisotropy (ancient highways, nomadote, shishigaki)
    lrm_fine = elev_192 - gaussian_filter(elev_192, sigma=6.5 / cell_m)
    dir_scores = []
    steps = np.linspace(-38.0 / cell_m, 38.0 / cell_m, 33)
    for k_ang in range(8):
        ang = k_ang * (math.pi / 8.0)
        ca, sa = math.cos(ang), math.sin(ang)
        prof = []
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            ys = np.clip(np.round(cy + steps * sa + off * (-sa)).astype(int), 0, h - 1)
            xs = np.clip(np.round(cx + steps * ca + off * ca).astype(int), 0, w - 1)
            prof.append(abs(float(np.mean(lrm_fine[ys, xs]))))
        dir_scores.append(max(prof))
    gabor_linear_max = float(max(dir_scores))
    gabor_linear_aniso = float(gabor_linear_max / (np.mean(dir_scores) + 1e-4))

    # 7. Radial terrace step regularity (std of radial derivative across r = 10..65 m)
    rad_meds = [
        float(np.median(elev_192[(rr_m >= r0) & (rr_m < r0 + 6.0)]))
        for r0 in range(6, 66, 6)
    ]
    rad_diffs = np.diff(rad_meds)
    terrace_step_reg = float(np.max(np.abs(rad_diffs)) / (np.mean(np.abs(rad_diffs)) + 0.25))

    # 8. Annular parapet-minus-pit score (WWII gun pits, charcoal kilns, Jomon embanked rings)
    z_inner_pit = float(np.median(elev_192[rr_m <= 4.0]))
    z_rim_6_11 = float(np.percentile(elev_192[(rr_m >= 5.0) & (rr_m <= 11.5)], 80))
    annular_pit = z_rim_6_11 - z_inner_pit

    return np.nan_to_num(
        np.array(
            [
                tpi_broad_140m,
                best_notch,
                dog_iwakura,
                dog_kofun,
                gabor_linear_max,
                gabor_linear_aniso,
                terrace_step_reg,
                annular_pit,
            ],
            dtype=np.float32,
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def extract_single_record_r7(rec: dict, store: TileStore, kj_index: dict, strict_1m: bool = False):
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


def optimize_simplex_routing(
    oof_components: np.ndarray,
    y_col: np.ndarray,
    mask_col: np.ndarray,
    zero_map_specialist: bool = False,
) -> np.ndarray:
    """Grid-search convex simplex weights `[nn_fused, nn_map, nn_lid, tab_map, tab_lid, tab_joint]`."""
    valid = mask_col > 0.25
    yv = (y_col[valid] > 0.5).astype(int)
    Cv = oof_components[valid]
    if zero_map_specialist:
        # Strictly zero 2D map specialist weights (`nn_map=0`, `tab_map=0`) on 3D relief classes!
        candidates = [
            np.array([0.18, 0.0, 0.36, 0.0, 0.40, 0.06], dtype=np.float32),
            np.array([0.14, 0.0, 0.38, 0.0, 0.44, 0.04], dtype=np.float32),
            np.array([0.22, 0.0, 0.32, 0.0, 0.38, 0.08], dtype=np.float32),
            np.array([0.15, 0.0, 0.30, 0.0, 0.50, 0.05], dtype=np.float32),
            np.array([0.25, 0.0, 0.35, 0.0, 0.35, 0.05], dtype=np.float32),
        ]
    else:
        candidates = [
            np.array([0.35, 0.00, 0.00, 0.35, 0.00, 0.30], dtype=np.float32),
            np.array([0.30, 0.10, 0.00, 0.35, 0.00, 0.25], dtype=np.float32),
            np.array([0.28, 0.08, 0.00, 0.40, 0.00, 0.24], dtype=np.float32),
            np.array([0.32, 0.05, 0.00, 0.30, 0.05, 0.28], dtype=np.float32),
            np.array([0.40, 0.05, 0.00, 0.30, 0.00, 0.25], dtype=np.float32),
        ]
    best_w = candidates[0]
    best_ap = -1.0
    for w in candidates:
        ap = float(average_precision_score(yv, Cv @ w))
        if ap > best_ap:
            best_ap = ap
            best_w = w
    return best_w


def run_r7_training_and_evaluation(work_dir: Path) -> dict:
    seed_everything(42)
    device = select_accel_device()
    dev_label = torch.cuda.get_device_name(0) if device.type == "cuda" else ("Apple Silicon MPS" if device.type == "mps" else "CPU")
    print(f"[Train R7] Device: {device} ({dev_label})", flush=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    # Sync live human votes + updated R7 auxiliary bank into work_dir
    r7_bank_src = build_or_update_r7_bank(SHRINES_DIR, COLAB_OUT)
    shutil.copy2(SHRINES_DIR / "confirmed_human_dataset.json", work_dir / "confirmed_human_dataset.json")
    shutil.copy2(r7_bank_src, work_dir / "r7_augmented_training_bank.json")

    ds_human = json.loads((work_dir / "confirmed_human_dataset.json").read_text())
    bank_r7 = json.loads((work_dir / "r7_augmented_training_bank.json").read_text())
    kj_index = json.loads((work_dir / "kjmap_index.json").read_text())

    # Keep only 6 core classes in the 6-head DualBranch classifier (new Tier classes R/I/H stay cleanly routed if voted)
    human_records = [
        r for r in (ds_human["confirmed_sites"] + ds_human["rejected_sites"])
        if (not r["is_positive"]) or (r["confirmed_class"] in CLASS_TO_IDX)
    ]
    human_pts = [(float(r["lat"]), float(r["lon"])) for r in human_records]

    # Human votes ALWAYS override any overlapping bank sample within 45 m!
    aux_negs = [
        r for r in bank_r7["wide_area_hard_negatives"]
        if not any(haversine_m(float(r["lat"]), float(r["lon"]), hla, hlo) <= 45.0 for hla, hlo in human_pts)
    ]
    aux_pos = [
        r for r in bank_r7["verified_aux_positives"]
        if not any(haversine_m(float(r["lat"]), float(r["lon"]), hla, hlo) <= 45.0 for hla, hlo in human_pts)
    ]

    records = human_records + aux_negs + aux_pos
    n_human = len(human_records)
    n_aux_neg = len(aux_negs)
    n_aux_pos = len(aux_pos)
    n = len(records)

    print(
        f"[Dataset R7] Total={n} examples: {n_human} pure human + {n_aux_neg} wide-area hard negatives "
        f"(MM5+MM6 QA) + {n_aux_pos} QA-verified multi-region positives",
        flush=True,
    )

    store = TileStore(work_dir / "tile_cache")
    cache_npz = work_dir / f"dataset_r7_multimodal_n{n}_v1.npz"
    if cache_npz.exists():
        z = np.load(cache_npz, allow_pickle=False)
        glyph_4ch = z["glyph_4ch"]
        ctx_u8 = z["ctx_u8"]
        rrim_u8 = z["rrim_u8"]
        base_map_f = z["base_map_f"]
        jit_patches = z["jit_patches"]
        lidar_f = z["lidar_f"]
        y = z["y"]
        m_fused = z["m_fused"]
        m_map = z["m_map"]
        m_lidar = z["m_lidar"]
        print(f"[Dataset R7] Loaded cached tensors from {cache_npz}", flush=True)
    else:
        t0 = time.time()
        glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
        ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
        rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
        base_map_f = np.zeros((n, BASE_MAP_DIM_R7), dtype=np.float32)
        jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
        lidar_f = np.zeros((n, LIDAR_MORPH_DIM_R7), dtype=np.float32)

        def _proc(idx_r):
            i, r = idx_r
            return i, *extract_single_record_r7(r, store, kj_index, strict_1m=False)

        with ThreadPoolExecutor(max_workers=24) as ex:
            for cnt, res in enumerate(ex.map(_proc, enumerate(records)), 1):
                i, g4, cx_u, rr_u, bmf, jp, lf = res
                glyph_4ch[i] = g4
                ctx_u8[i] = cx_u
                rrim_u8[i] = rr_u
                base_map_f[i] = bmf
                jit_patches[i] = jp
                lidar_f[i] = lf
                if cnt % 150 == 0 or cnt == n:
                    print(f"  extracted {cnt}/{n} R7 multimodal samples ({time.time() - t0:.1f}s)", flush=True)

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

    t_vis = time.time()
    v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)
    print(f"[VisPyramid R7] Extracted 1536-d concentric ResNet18 pyramids for {n} sites in {time.time() - t_vis:.1f}s", flush=True)

    groups = build_spatial_clusters(records, radius_m=100.0)
    strat_y = np.array(
        [CLASS_TO_IDX[r["confirmed_class"]] + 1 if r["is_positive"] else 0 for r in records],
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
            y, m_fused, m_map, m_lidar, device=device, epochs=30,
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

    # Nested out-of-fold Simplex Routing per class (strict zero 2D map weight on castle_ruin & burial_mound)
    oof_proposed = np.zeros((n, 6), dtype=np.float32)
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
            w_f = optimize_simplex_routing(comp_all[tr_idx], y[tr_idx, c], m_fused[tr_idx, c], zero_map_specialist=zero_map)
            oof_proposed[va_idx, c] = (comp_all[va_idx] @ w_f).astype(np.float32)
            fold_ws.append(w_f)
        w_mean = np.mean(fold_ws, axis=0)
        w_mean = w_mean / max(float(w_mean.sum()), 1e-6)
        meta_weights[cls_name] = {
            "mode": "nested_simplex_modality_routing_v7",
            "components": ["nn_fused", "nn_map", "nn_lidar", "tab_map", "tab_lidar", "tab_joint"],
            "weights": [round(float(x), 4) for x in w_mean],
        }

    metrics_r7_full = {
        "1_branch_a_map_only": compute_metrics_table(y, m_fused, oof_branch_a),
        "2_branch_b_1m_lidar_only": compute_metrics_table(y, m_fused, oof_branch_b),
        "3_dual_branch_neural_only": compute_metrics_table(y, m_fused, oof_nn_dual),
        "4_proposed_r7_modality_aware_dual_branch": compute_metrics_table(y, m_fused, oof_proposed),
    }
    metrics_strict_human = compute_metrics_table(y[:n_human], m_fused[:n_human], oof_proposed[:n_human])

    hn_slice = slice(n_human, n_human + n_aux_neg)
    hn_records = records[hn_slice]
    hn_oof = oof_proposed[hn_slice]
    sweep_thr_by_cls = {
        "shrine_torii": 0.62,
        "temple_manji": 0.62,
        "school_bun": 0.62,
        "mine_quarry": 0.64,
        "castle_ruin": 0.46,
        "burial_mound": 0.54,
    }
    hn_rejected_50 = 0
    hn_rejected_sweep = 0
    hn_by_fp_cls: dict[str, list[bool]] = {}
    for r_hn, p_row in zip(hn_records, hn_oof):
        fp_cls = r_hn.get("false_positive_class", "mine_quarry")
        if fp_cls not in CLASS_TO_IDX:
            continue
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
            "schema": "palimpsest_multimodal_r7_eval_v1",
            "dataset_summary": {
                "total_examples": n,
                "pure_human_examples": n_human,
                "wide_area_hard_negatives_mm5_plus_mm6": n_aux_neg,
                "verified_aux_positives": n_aux_pos,
                "spatial_clusters_100m": int(len(np.unique(groups))),
                "positives_by_class": {c: int(y[:, i].sum()) for i, c in enumerate(CLASSES)},
            },
            "learned_modality_gate_map_weights_by_class": {
                c: round(float(oof_gate_weights[y[:, i] > 0.5, i].mean()), 4) for i, c in enumerate(CLASSES)
            },
            "ablation_5fold_spatial_cv_r7_expanded": metrics_r7_full,
            "strict_human_benchmark_oof": metrics_strict_human,
            "wide_area_fp_suppression_oof": {
                "suppressed_at_sweep_threshold": hn_rejected_sweep,
                "suppressed_at_p50": hn_rejected_50,
                "total_wide_area_fps": n_aux_neg,
                "suppression_rate_sweep_threshold": round(hn_rejected_sweep / max(1, n_aux_neg), 4),
                "suppression_rate_p50": round(hn_rejected_50 / max(1, n_aux_neg), 4),
                "by_original_fp_class": {k: f"{sum(v)}/{len(v)}" for k, v in hn_by_fp_cls.items()},
            },
            "meta_calibrator_weights": meta_weights,
        }
    )

    for rep_dst in (work_dir / "multimodal_r7_eval_report.json", COLAB_OUT / "multimodal_r7_eval_report.json"):
        rep_dst.parent.mkdir(parents=True, exist_ok=True)
        rep_dst.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

    mdl_path = work_dir / "multimodal_r7_models.pkl"
    with mdl_path.open("wb") as f:
        pickle.dump(
            {
                "classes": CLASSES,
                "base_map_dim": BASE_MAP_DIM_R7,
                "lidar_morph_dim": LIDAR_MORPH_DIM_R7,
                "folds": fold_bundles,
                "meta_weights": meta_weights,
                "eval_summary": report["ablation_5fold_spatial_cv_r7_expanded"]["4_proposed_r7_modality_aware_dual_branch"],
            },
            f,
        )
    dst_mdl = COLAB_OUT / "multimodal_r7_models.pkl"
    if dst_mdl.exists() or dst_mdl.is_symlink():
        dst_mdl.unlink()
    dst_mdl.symlink_to(mdl_path)
    prop = report["ablation_5fold_spatial_cv_r7_expanded"]["4_proposed_r7_modality_aware_dual_branch"]
    print(
        f"[Saved R7] Macro ROC-AUC={prop['macro_roc_auc']:.4f} | Macro PR-AUC={prop['macro_pr_auc']:.4f} | "
        f"Macro F1={prop['macro_best_f1']:.4f} | Hard-Neg Suppression={hn_rejected_sweep}/{n_aux_neg} "
        f"({hn_rejected_sweep / max(1, n_aux_neg) * 100:.1f}%)",
        flush=True,
    )
    return report


if __name__ == "__main__":
    wdir = Path(os.environ.get("PALIM_WORKDIR", "/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work"))
    run_r7_training_and_evaluation(wdir)
