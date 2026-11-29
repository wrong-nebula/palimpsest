"""Wave-2 Blind Wide-Area Multi-Corridor Discovery Sweep (`sweep_wave2_blind.py`).

Uses the trained Round-8 (`R8`) 9-Class Multimodal Ensemble (`multimodal_r8_models.pkl`) to scan
continuous tile grids (zero hand-picked anchor coordinates) across three blind corridors:

  1. Corridor W2-A (`Onga–Inunaki Chikuhō Basin`, Fukuoka — inspired by Cards #75 & #39):
     - Sub-canopy bamboo/forest-cloaked Kofun & floodplain hillock mounds (`∴`) in strict `1 m` `dem1a_png@z17`.
     - Forest-buffer pre-war `⚒` drift-mine adit portals (`kjmapw:01`/`00` + `1 m` LiDAR scarps) saved beside
       golf courses, fields, and valleys.
  2. Corridor W2-B (`1880–86 Kanto_Rapid@z17 Shimōsa Plateau`, Chiba — Tier 4 & Tier 1):
     - Pre-1906 *Jinja Gōshi* (`神社合祀`) abolished village shrines & *Kofun-jinja* micro-mounds (`⛩`/`∴`)
       visible on `1880s Kanto_Rapid@z17` inside surviving *chinju-no-mori* groves with `1 m` LiDAR relief.
     - Surviving coppice *Nomadote* (`小金牧・野馬土手`) shogunal warhorse banks (`═`) in `1 m` LiDAR + `Kanto_Rapid`.
  3. Corridor W2-C (`Paleo-Tega Bay +4 m Jōmon Bluff-Rim`, Chiba — Tier 5):
     - Forested Holocene marine-transgression (`縄文海進`) bluff-rim mounds & annular shell-midden rings
       overlooking Paleo-Tega Bay (`手賀沼南岸`) in strict `1 m` `dem1a_png@z17` + `1945 ort_USA10`.

Enforces:
  - Strict `1 m` `dem1a_png@z17` (`dem1a_cov >= 0.85`), zero `5 m` fallback.
  - Zero overlap (`> 90 m`) with all existing `historical_kyuhanzu_catalog.json` and `confirmed_human_dataset.json` positives.
  - Strict `<= 55 m` human `N`-vote veto.
  - `math.isfinite` + `allow_nan=False` JSON sanitization.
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
import time
import urllib.request

import numpy as np
from scipy.ndimage import maximum_filter
import torch

from sweep_all_todo_tiers import (
    COLAB_OUT,
    REPO_ROOT,
    TILE_CACHE,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sync_human_votes import haversine_m
from train_multimodal_r5 import (
    CLASSES,
    CLASS_TO_IDX,
    TileStore,
    compute_stamp_bank_features,
    render_rrim_and_dem_grid,
)
from train_multimodal_r6 import (
    DualBranchR6Net,
    extract_concentric_resnet18_features,
    select_accel_device,
)
from train_multimodal_r8 import (
    ALL_9_CLASSES,
    EXT_CLASSES,
    extract_single_record_r8,
)

SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
WORK_DIR = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work")

CLASS_TO_KIND = {
    "shrine_torii": "torii",
    "temple_manji": "manji",
    "school_bun": "bun",
    "mine_quarry": "mine",
    "castle_ruin": "castle",
    "burial_mound": "mound",
    "linear_earthwork": "linear",
    "megalith_iwakura": "iwakura",
    "haison_industrial": "haison",
}

MUNI_CACHE: dict[tuple[int, int], str] = {}


def reverse_geocode_ja(lat: float, lon: float) -> str:
    key = (int(round(lat * 200)), int(round(lon * 200)))
    if key in MUNI_CACHE:
        return MUNI_CACHE[key]
    try:
        url = f"https://mreversegeocoder.gsi.go.jp/reverse-geocoder/LonLatToAddress?lat={lat:.6f}&lon={lon:.6f}"
        with urllib.request.urlopen(url, timeout=4) as r:
            res = json.loads(r.read().decode("utf-8")).get("results", {})
        oaza = res.get("lv01Nm", "")
        muni = res.get("muniCd", "")
        muni_names = {
            "40215": "中間市",
            "40226": "宮若市",
            "40204": "直方市",
            "40205": "飯塚市",
            "40229": "嘉麻市",
            "40401": "小竹町",
            "40402": "鞍手町",
            "40421": "桂川町",
            "40382": "水巻町",
            "40383": "岡垣町",
            "40384": "遠賀町",
            "12217": "柏市",
            "12220": "流山市",
            "12207": "松戸市",
            "12222": "我孫子市",
            "12232": "白井市",
            "12231": "印西市",
            "12224": "鎌ケ谷市",
        }
        prefix = muni_names.get(str(muni), "")
        label = f"{prefix}{oaza}".strip() or "現地遺構"
        MUNI_CACHE[key] = label
        return label
    except Exception:
        return "現地遺構"


def load_exclusion_sets():
    cat = json.loads((REPO_ROOT / "viewer" / "dist" / "data" / "historical_kyuhanzu_catalog.json").read_text())
    ds = json.loads((SHRINES_DIR / "confirmed_human_dataset.json").read_text())
    bank = json.loads((SHRINES_DIR / "r8_augmented_training_bank.json").read_text())

    known_pts = [(float(v["lat"]), float(v["lon"])) for v in cat.get("vanished_candidates", [])]
    for r in ds.get("confirmed_sites", []):
        known_pts.append((float(r["lat"]), float(r["lon"])))
    for r in bank.get("verified_aux_positives", []):
        known_pts.append((float(r["lat"]), float(r["lon"])))

    veto_pts = [(float(r["lat"]), float(r["lon"])) for r in ds.get("rejected_sites", [])]
    for r in bank.get("wide_area_hard_negatives", []):
        veto_pts.append((float(r["lat"]), float(r["lon"])))
    return known_pts, veto_pts


def score_batch_with_r8(
    raw_cands: list[dict],
    store: TileStore,
    kj_index: dict,
    r8_bundle: dict,
    device: torch.device,
) -> np.ndarray:
    """Score `N` candidate locations across all 9 classes using the 5-fold Round-8 ensemble."""
    n = len(raw_cands)
    if n == 0:
        return np.zeros((0, 9), dtype=np.float32)

    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    base_map_f = np.zeros((n, r8_bundle["base_map_dim"]), dtype=np.float32)
    jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
    lidar_f = np.zeros((n, r8_bundle["lidar_morph_dim"]), dtype=np.float32)

    def _ex(idx_c):
        i, c = idx_c
        return i, *extract_single_record_r8(c, store, kj_index, strict_1m=True)

    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, g4, cx_u, rr_u, bmf, jp, lf in ex.map(_ex, enumerate(raw_cands)):
            glyph_4ch[i] = g4
            ctx_u8[i] = cx_u
            rrim_u8[i] = rr_u
            base_map_f[i] = bmf
            jit_patches[i] = jp
            lidar_f[i] = lf

    v_ctx = extract_concentric_resnet18_features(ctx_u8, device=device, flip_inv=False)
    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)

    meta_w = r8_bundle["meta_weights"]
    folds = r8_bundle["folds"]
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
            comp = np.column_stack([p_nn_dual[:, ci], p_nn_map[:, ci], p_nn_lid[:, ci], p_tab_map[:, ci], p_tab_lid[:, ci], p_tab_jnt[:, ci]])
            fold_p6[:, ci] = (comp @ w).astype(np.float32)
        probs_6_sum += fold_p6

        X_ext = np.concatenate([f_lid_raw, base_map_f, fb["pca_rrim"].transform(v_rrim), fb["pca_ctx"].transform(v_ctx)], axis=1)
        fold_ext = np.zeros((n, 3), dtype=np.float32)
        for ei, pair in enumerate(fb["ext_3class_models"]):
            if pair is None or pair[0] is None or pair[1] is None:
                continue
            et, hgb = pair
            fold_ext[:, ei] = (0.55 * et.predict_proba(X_ext)[:, 1] + 0.45 * hgb.predict_proba(X_ext)[:, 1]).astype(np.float32)
        probs_ext_sum += fold_ext

    probs_9 = np.concatenate([probs_6_sum / len(folds), probs_ext_sum / len(folds)], axis=1)
    return probs_9


def green_canopy_and_modern_clear(store: TileStore, lat: float, lon: float) -> tuple[bool, float, float]:
    """Verify vegetative/forest/bamboo canopy in `seamlessphoto` and lack of dense modern buildings in `std`."""
    ort = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", lat, lon, z=16, size=48)
    mod = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, z=16, size=48)
    core_o = ort[12:36, 12:36].astype(np.float32)
    r, g, b = core_o[:, :, 0].mean(), core_o[:, :, 1].mean(), core_o[:, :, 2].mean()
    brightness = (r + g + b) / 3.0
    green_excess = g - 0.5 * (r + b)
    # Reject water (dark blue/very dark) and bright concrete/roofs
    is_green = (green_excess > 1.2) and (20.0 < brightness < 146.0)
    # Check modern GSI std center for heavy urban dark ink or highway orange/pink fill
    core_m = mod[14:34, 14:34].astype(np.float32)
    pink_urban = float(np.mean((core_m[:, :, 0] > 235) & (core_m[:, :, 1] < 215) & (core_m[:, :, 2] > 210)))
    dark_bldg = float(np.mean((core_m[:, :, 0] < 95) & (core_m[:, :, 1] < 95) & (core_m[:, :, 2] < 95)))
    ok = is_green and (pink_urban < 0.35) and (dark_bldg < 0.22)
    return ok, float(green_excess), float(dark_bldg)


def scan_blind_corridor_points(
    store: TileStore,
    grid_pts: list[tuple[float, float]],
    known_pts: list[tuple[float, float]],
    veto_pts: list[tuple[float, float]],
    corridor_mode: str,
    region_folder: str,
    epoch: str,
    hist_override: str | None = None,
) -> list[dict]:
    """Two-stage blind grid scanner over `1 m` Bare-Earth LiDAR + historical map tiles."""
    prelim = []

    def _screen(pt: tuple[float, float]):
        la, lo = pt
        if any(haversine_m(la, lo, kla, klo) <= 95.0 for kla, klo in known_pts):
            return None
        if any(haversine_m(la, lo, vla, vlo) <= 58.0 for vla, vlo in veto_pts):
            return None

        canopy_ok, g_exc, mod_dark = green_canopy_and_modern_clear(store, la, lo)
        if not canopy_ok:
            return None

        _, elev, wat, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.88 or float(wat[88:104, 88:104].mean()) > 0.08:
            return None

        # Local peak/ridge lock within central +-24 m so reticle lands dead-center on the landform
        c0 = 96
        sub = elev[c0 - 14 : c0 + 15, c0 - 14 : c0 + 15]
        dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        cell_m = 300.0 / 192.0
        dlat = -(dy - 14) * cell_m / 111320.0
        dlon = (dx - 14) * cell_m / (111320.0 * math.cos(math.radians(la)))
        la2, lo2 = round(la + dlat, 6), round(lo + dlon, 6)

        if abs(dy - 14) > 2 or abs(dx - 14) > 2:
            if any(haversine_m(la2, lo2, kla, klo) <= 95.0 for kla, klo in known_pts):
                return None
            if any(haversine_m(la2, lo2, vla, vlo) <= 58.0 for vla, vlo in veto_pts):
                return None
            canopy_ok2, g_exc, mod_dark = green_canopy_and_modern_clear(store, la2, lo2)
            if not canopy_ok2:
                return None
            _, elev, wat, tier, cov1 = render_rrim_and_dem_grid(store, la2, lo2, span_m=300.0, strict_1m=True)
            if tier < 0.9 or cov1 < 0.88:
                return None

        m = compute_patch_morphometrics(elev, 300.0)
        m["dem1a_cov"] = round(float(cov1), 3)
        z_ctr = float(elev[96, 96])
        m["elev_m"] = round(z_ctr, 2)

        if corridor_mode == "chikuho_mound_and_mine":
            if g_exc < 3.2:
                return None
            # Check pre-war kjmapw:01 / 00 ink for vanished mine/shrine symbol OR pure 1m LiDAR isolated mound hillock
            kj_u = lambda z, x, y: f"https://ktgis.net/kjmapw/kjtilemap/fukuoka/{epoch}/{z}/{x}/{(1 << z) - y - 1}.png"
            g64 = store.crop_xyz_rgb(kj_u, la2, lo2, z=16, size=64).astype(np.float32)
            ink_ctr = float(np.mean(g64[20:44, 20:44].mean(axis=2) < 115.0))
            m["hist_ink_ctr"] = round(ink_ctr, 4)

            is_kofun_hillock = (11.0 <= z_ctr <= 74.0) and (m["dog_dome_m"] >= 2.25) and (m["prominence_75m"] >= 3.5) and (14.0 <= m["scarp_p90_deg"] <= 35.0)
            is_forest_mine = (z_ctr >= 24.0) and (0.045 <= ink_ctr <= 0.34) and (mod_dark < 0.08) and (m["scarp_p90_deg"] >= 16.5)
            if not (is_kofun_hillock or is_forest_mine):
                return None
            cand_type = "mine" if (is_forest_mine and not is_kofun_hillock) else "mound"

        elif corridor_mode == "kanto_rapid_shimosa":
            kr_u = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            kr64 = store.crop_xyz_rgb(kr_u, la2, lo2, z=17, size=64).astype(np.float32)
            if kr64.mean() > 248.0 or kr64.std() < 3.0:
                return None
            # Kanto_Rapid dark/vermilion symbol or embankment ink
            dark_ink = float(np.mean(kr64[18:46, 18:46].mean(axis=2) < 120.0))
            red_ink = float(np.mean((kr64[18:46, 18:46, 0] - kr64[18:46, 18:46, 2]) > 42.0))
            m["kr_dark_ink"] = round(dark_ink, 4)
            m["kr_red_ink"] = round(red_ink, 4)

            is_nomadote = (14.0 <= z_ctr <= 35.0) and (m["linear_bank_m"] >= 0.58) and (m["linear_anisotropy"] >= 2.02) and (dark_ink >= 0.03)
            is_goshi_mound = (12.0 <= z_ctr <= 36.0) and (m["dog_dome_m"] >= 0.95) and ((dark_ink >= 0.045) or (red_ink >= 0.035)) and (mod_dark < 0.07)
            if not (is_nomadote or is_goshi_mound):
                return None
            cand_type = "linear" if is_nomadote else "shrine_mound"

        elif corridor_mode == "jomon_paleotega":
            # Paleo-Tega Bay +5..+25m Holocene marine-transgression bluff rim
            if not (5.5 <= z_ctr <= 25.5):
                return None
            # Must sit near a genuine bluff drop (min elevation in 300m patch <= 7.5m = former Paleo-Tega bay floor!)
            if float(np.percentile(elev, 8)) > 8.2:
                return None
            if not ((m["dog_dome_m"] >= 1.25 and m["prominence_75m"] >= 2.2) or (m["annular_pit_m"] >= 0.48)):
                return None
            cand_type = "jomon_bluff"
        else:
            return None

        return {
            "lat": la2,
            "lon": lo2,
            "region_folder": region_folder,
            "epoch": epoch,
            "hist_url_override": hist_override,
            "cand_type": cand_type,
            "green_excess": round(g_exc, 2),
            "metrics": m,
        }

    with ThreadPoolExecutor(max_workers=20) as ex:
        for r in ex.map(_screen, grid_pts):
            if r is not None:
                prelim.append(r)
    return prelim


def spatial_nms(cands: list[dict], min_dist_m: float = 220.0) -> list[dict]:
    ranked = sorted(cands, key=lambda x: float(x["score"]), reverse=True)
    kept: list[dict] = []
    for c in ranked:
        if any(haversine_m(c["lat"], c["lon"], k["lat"], k["lon"]) < min_dist_m for k in kept):
            continue
        kept.append(c)
    return kept


def main() -> None:
    t0 = time.time()
    device = select_accel_device()
    store = TileStore(TILE_CACHE)
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    with (COLAB_OUT / "multimodal_r8_models.pkl").open("rb") as f:
        r8_bundle = pickle.load(f)

    known_pts, veto_pts = load_exclusion_sets()
    print(f"[Wave-2 Blind Sweep] Loaded R8 9-Class Ensemble | excluding {len(known_pts)} known sites & {len(veto_pts)} vetoes", flush=True)

    # 1. Corridor W2-A: Onga–Inunaki Chikuhō Blind Grid (~180m stride across Nakama, Miyawaka, Kurate)
    pts_a = [
        (round(la, 6), round(lo, 6))
        for la in np.arange(33.768, 33.828, 0.0022)
        for lo in np.arange(130.644, 130.718, 0.0026)
    ]
    print(f"[W2-A Chikuhō/Onga] Screening {len(pts_a)} blind grid cells...", flush=True)
    pre_a = scan_blind_corridor_points(store, pts_a, known_pts, veto_pts, "chikuho_mound_and_mine", "fukuoka", "01")
    print(f"  -> {len(pre_a)} bare-earth 1m LiDAR + canopy candidates passed Stage-1", flush=True)

    # 2. Corridor W2-B: 1880-86 Kanto_Rapid@z17 Shimōsa Plateau Blind Grid (Kashiwa / Nagareyama / Tega 1m-LiDAR zone)
    pts_b = [
        (round(la, 6), round(lo, 6))
        for la in np.arange(35.830, 35.882, 0.0022)
        for lo in np.arange(139.942, 140.026, 0.0026)
    ]
    print(f"[W2-B Kanto_Rapid@z17 Shimōsa] Screening {len(pts_b)} blind grid cells...", flush=True)
    pre_b = scan_blind_corridor_points(store, pts_b, known_pts, veto_pts, "kanto_rapid_shimosa", "chiba", "kanto_rapid", hist_override="kanto_rapid")
    print(f"  -> {len(pre_b)} Kanto_Rapid@z17 + 1m LiDAR candidates passed Stage-1", flush=True)

    # 3. Corridor W2-C: Paleo-Tega Bay (+4m Jōmon Transgression) Bluff-Rim Blind Grid (Kashiwa Washinoya - Abiko)
    pts_c = [
        (round(la, 6), round(lo, 6))
        for la in np.arange(35.842, 35.868, 0.0020)
        for lo in np.arange(140.006, 140.068, 0.0025)
    ]
    print(f"[W2-C Jōmon Paleo-Tega Bluff-Rim] Screening {len(pts_c)} blind grid cells...", flush=True)
    pre_c = scan_blind_corridor_points(store, pts_c, known_pts, veto_pts, "jomon_paleotega", "chiba", "ort_usa10", hist_override="ort_usa10")
    print(f"  -> {len(pre_c)} Jōmon bluff-rim 1m LiDAR candidates passed Stage-1", flush=True)

    all_pre = [("W2A", x) for x in pre_a] + [("W2B", x) for x in pre_b] + [("W2C", x) for x in pre_c]
    raw_dicts = [x for _, x in all_pre]
    probs_9 = score_batch_with_r8(raw_dicts, store, kj_index, r8_bundle, device=device)

    scored_a, scored_b, scored_c = [], [], []
    for (tag, item), p9 in zip(all_pre, probs_9):
        m = item["metrics"]
        p_torii = float(p9[CLASS_TO_IDX["shrine_torii"]])
        p_mine = float(p9[CLASS_TO_IDX["mine_quarry"]])
        p_castle = float(p9[CLASS_TO_IDX["castle_ruin"]])
        p_mound = float(p9[CLASS_TO_IDX["burial_mound"]])
        p_linear = float(p9[6 + EXT_CLASSES.index("linear_earthwork")])

        if tag == "W2A":
            if item["cand_type"] == "mine" and p_mine >= p_mound:
                pred_cls = "mine_quarry"
                sc = 0.72 * p_mine + 0.28 * min(1.0, m["scarp_p90_deg"] / 32.0)
                sub_tier = "Wave2_Chikuho_ForestMine"
                desc_kind = "戦前小炭坑・樹林残存坑口候補"
            else:
                pred_cls = "burial_mound"
                sc = 0.70 * max(p_mound, 0.65 * p_castle) + 0.30 * min(1.0, m["dog_dome_m"] / 5.0)
                sub_tier = "Wave2_Onga_SubCanopyMound"
                desc_kind = "竹林・樹林下 独立丘陵マウンド候補"
            scored_a.append((sc, pred_cls, sub_tier, desc_kind, item, p9))

        elif tag == "W2B":
            if item["cand_type"] == "linear":
                pred_cls = "linear_earthwork"
                sc = 0.55 * p_linear + 0.45 * min(1.0, (m["linear_bank_m"] / 1.1) * (m["linear_anisotropy"] / 2.6))
                sub_tier = "Wave2_KantoRapid_Nomadote"
                desc_kind = "明治迅速測図×1mLiDAR 雑木林残存土手遺構"
            else:
                pred_cls = "shrine_torii" if p_torii >= p_mound else "burial_mound"
                sc = 0.65 * max(p_torii, p_mound) + 0.35 * min(1.0, m["dog_dome_m"] / 2.5 + m.get("kr_red_ink", 0) * 3.0)
                sub_tier = "Wave2_KantoRapid_JinjaGoshi"
                desc_kind = "明治迅速測図 消滅祠・古墳神社候補"
            scored_b.append((sc, pred_cls, sub_tier, desc_kind, item, p9))

        elif tag == "W2C":
            pred_cls = "burial_mound"
            sc = 0.60 * max(p_mound, p_torii) + 0.40 * min(1.0, max(m["dog_dome_m"] / 3.0, m["annular_pit_m"] / 1.0))
            sub_tier = "Wave2_Jomon_PaleoTegaBluff"
            desc_kind = "古手賀湾(+4m縄文海進) 段丘縁マウンド・貝塚候補"
            scored_c.append((sc, pred_cls, sub_tier, desc_kind, item, p9))

    def _pack(entries, cap: int, reg_label: str, reg_short: str):
        tmp = []
        for sc, pred_cls, sub_tier, desc_kind, item, p9 in entries:
            tmp.append(
                {
                    "lat": item["lat"],
                    "lon": item["lon"],
                    "score": round(float(sc), 4),
                    "predicted_class": pred_cls,
                    "target_kind": CLASS_TO_KIND[pred_cls],
                    "sub_tier": sub_tier,
                    "desc_kind": desc_kind,
                    "region_folder": item["region_folder"],
                    "region_label": reg_label,
                    "region_short": reg_short,
                    "epoch": item["epoch"],
                    "hist_url_override": item["hist_url_override"],
                    "metrics": item["metrics"],
                    "r8_probs": {ALL_9_CLASSES[i]: round(float(p9[i]), 4) for i in range(9)},
                }
            )
        return spatial_nms(tmp, min_dist_m=240.0)[:cap]

    top_a = _pack(scored_a, 10, "Onga–Inunaki Chikuhō Basin (Fukuoka Blind Sweep)", "Chikuhō-W2")
    top_b = _pack(scored_b, 8, "1880s Kanto_Rapid Shimōsa Plateau (Chiba Blind Sweep)", "Shimōsa-W2")
    top_c = _pack(scored_c, 6, "Paleo-Tega Bay +4m Jōmon Bluff-Rim (Chiba Blind Sweep)", "PaleoTega-W2")

    final_cands = []
    for idx, c in enumerate(top_a + top_b + top_c, 1):
        code = f"W2-{idx:03d}"
        loc_ja = reverse_geocode_ja(c["lat"], c["lon"])
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        c["bucket_note"] = (
            f"R8={c['score']:.2f} · 1mLiDAR dome={m['dog_dome_m']:.2f}m bank={m['linear_bank_m']:.2f}m "
            f"prom={m['prominence_75m']:.1f}m scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)
        final_cands.append(c)

    out_json = COLAB_OUT / "wave2_blind_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize({"schema": "palimpsest_wave2_blind_v1", "count": len(final_cands), "candidates": final_cands}),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    qa_png = COLAB_OUT / "wave2_blind_qa_sheet.png"
    render_qa_contact_sheet(
        store,
        final_cands,
        qa_png,
        "Wave-2 Blind R8 Wide-Area Discoveries: Chikuhō Mounds/Mines, 1880s Kanto_Rapid Jinja-Goshi/Nomadote & Jōmon Paleo-Tega",
    )
    print(f"[Wave-2 Complete] Saved {len(final_cands)} blind R8 candidates + {qa_png.name} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
