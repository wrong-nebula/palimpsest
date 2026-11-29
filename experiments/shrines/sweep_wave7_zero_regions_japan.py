"""Wave-7 Zero-Discovery Regions + `1880s Kanto_Rapid` + `⚒↓` Leader-Arrow Sweep (`sweep_wave7_zero_regions_japan.py`).

Hardware-gentle (`CPU`-only inference, `max_workers=6`, `RAMTileStore(max_mem_items=128)`, explicit chunked GC)
nationwide archaeological discovery sweep targeting:
  1. The 26 Konjakumap regions across Japan that currently have ZERO published discoveries (`tokyo50`, `keihansin`,
     `okinawas`, `niigata`, `sapporo`, `kumamoto`, `chukyo`, `kanazawa`, `omi`, `saga`, `hirosaki`, `aizu`,
     `hakodate`, `morioka`, `wakayama`, `yamaguchi`, `nagasaki`, `kochi`, `tokushima`, `akita`, `tottori`,
     `matsuyama`, `asahikawa`, `aomori`, `kagoshima`, `tsu`) across `⛩` (`shrine_torii`), `卍` (`temple_manji`),
     and `⚒` (`mine_quarry`).
  2. Uninspected `1880–1886` `Kanto_Rapid` (`1:20,000`) pre-Jinja-Gōshi abolished village shrines (`⛩`) across Kantō.
  3. Automated `⚒↓` leader-arrow drift-mine portal snapping (`45–80 m` into closed forest onto `1 m` LiDAR adit
     cuts/pits while preserving `symbol_glyph_lat`/`symbol_glyph_lon` for Branch-A & X-card loupe framing).
  4. Kanji text-column & Wave-6 `路`/`又` hard-negative stamp veto (`W6-005`..`W6-014` lesson).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np
import torch

torch.set_num_threads(2)

from sweep_all_todo_tiers import (
    COLAB_OUT,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_wave2_blind import CLASS_TO_KIND, WORK_DIR, load_exclusion_sets, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, pure_unbuilt_forest_ok, reverse_geocode_nationwide
from sweep_wave4c_precision_japan import _near_any
from sweep_wave5_exhaustive_japan import (
    RAMTileStore,
    UsageMonitor,
    vet_candidates_gsi_mvt_wave5,
)
from train_multimodal_r5 import (
    compute_stamp_bank_features,
    render_rrim_and_dem_grid,
)
from train_multimodal_r6 import (
    DualBranchR6Net,
    extract_concentric_resnet18_features,
)
from train_multimodal_r8 import ALL_9_CLASSES, extract_single_record_r8
from train_multimodal_r9 import (
    compute_concentric_canopy_features,
    compute_moat_horikiri_banding_metrics,
    extract_r9_extra_14,
)

ZERO_DISCOVERY_REGIONS = {
    "tokyo50",
    "keihansin",
    "okinawas",
    "niigata",
    "sapporo",
    "kumamoto",
    "chukyo",
    "kanazawa",
    "omi",
    "saga",
    "hirosaki",
    "aizu",
    "hakodate",
    "morioka",
    "wakayama",
    "yamaguchi",
    "nagasaki",
    "kochi",
    "tokushima",
    "akita",
    "tottori",
    "matsuyama",
    "asahikawa",
    "aomori",
    "kagoshima",
    "tsu",
}

ALL_PREFS = (
    "北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県",
    "茨城県", "栃木県", "群馬県", "埼玉県", "千葉県", "東京都", "神奈川県",
    "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県", "静岡県", "愛知県",
    "三重県", "滋賀県", "京都府", "大阪府", "兵庫県", "奈良県", "和歌山県",
    "鳥取県", "島根県", "岡山県", "広島県", "山口県",
    "徳島県", "香川県", "愛媛県", "高知県",
    "福岡県", "佐賀県", "長崎県", "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県",
)


def _hist_url_fn(rf: str, ep: str):
    if ep == "kanto_rapid":
        return lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
    return lambda z, x, y: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"


def _ink_patch_60(store: RAMTileStore, lat: float, lon: float, rf: str, ep: str) -> np.ndarray | None:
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


def build_wave6_kanji_veto_stamps(store: RAMTileStore) -> list[np.ndarray]:
    """Load Wave-6 visual-QA FAIL patches (`W6-005`..`W6-014` kanji `路`/`又` + X-junctions) as normalized 20x20 stamps."""
    stamps: list[np.ndarray] = []
    w6_p = COLAB_OUT / "wave6_monochrome_and_trench_detections.json"
    if not w6_p.exists():
        return stamps
    for c in json.loads(w6_p.read_text()).get("candidates", []):
        if c.get("qa_status") != "FAIL":
            continue
        la = float(c.get("symbol_glyph_lat", c["lat"]))
        lo = float(c.get("symbol_glyph_lon", c["lon"]))
        ink60 = _ink_patch_60(store, la, lo, c["region_folder"], c["epoch"])
        if ink60 is None:
            continue
        p20 = ink60[20:40, 20:40].copy()
        p20 = p20 - float(p20.mean())
        nrm = math.sqrt(float(np.sum(p20 * p20))) + 1e-6
        if nrm > 0.2:
            stamps.append(p20 / nrm)
    store.flush_ram()
    return stamps


def passes_kanji_column_and_stamp_gate(
    store: RAMTileStore,
    lat: float,
    lon: float,
    rf: str,
    ep: str,
    veto_stamps: list[np.ndarray],
) -> bool:
    """Reject multi-character kanji strings (`大路`/`小又`) and Wave-6 kanji/X-junction stamps."""
    ink60 = _ink_patch_60(store, lat, lon, rf, ep)
    if ink60 is None:
        return False
    c20 = ink60[20:40, 20:40]
    if float(c20.max()) < 0.35:
        return False
    cn = c20 - float(c20.mean())
    cn_norm = cn / (math.sqrt(float(np.sum(cn * cn))) + 1e-6)
    for vs in veto_stamps:
        if float(np.sum(cn_norm * vs)) >= 0.735:
            return False

    # Check if center 20x20 sits sandwiched inside a vertical or horizontal kanji character run:
    # A 3-character vertical or horizontal label has dense crisp black ink in BOTH opposite neighbor boxes.
    n_box = ink60[1:19, 21:39]
    s_box = ink60[41:59, 21:39]
    w_box = ink60[21:39, 1:19]
    e_box = ink60[21:39, 41:59]

    def _looks_like_char(bx: np.ndarray) -> bool:
        frac = float(np.mean(bx > 0.42))
        p95 = float(np.percentile(bx, 95))
        return (0.17 <= frac <= 0.56) and (p95 >= 0.78)

    if (_looks_like_char(n_box) and _looks_like_char(s_box)) or (_looks_like_char(w_box) and _looks_like_char(e_box)):
        return False
    return True


def snap_mine_leader_arrow_portal(
    store: RAMTileStore,
    sym_lat: float,
    sym_lon: float,
    rf: str,
    ep: str,
) -> tuple[float, float, float, dict, float, float] | None:
    """Follow the cartographic `↓/↘/○` pointer bearing from `⚒` (`34–76 m`) onto an incised `1 m` LiDAR adit cut (`scarp <= 46°`)."""
    ink60 = _ink_patch_60(store, sym_lat, sym_lon, rf, ep)
    allowed_az = [0, 45, 90, 135, 180, 225, 270, 315]
    if ink60 is not None:
        yy, xx = np.ogrid[:60, :60]
        dy_px = (yy - 30).astype(np.float32)  # positive = South
        dx_px = (xx - 30).astype(np.float32)  # positive = East
        rr = np.sqrt(dy_px * dy_px + dx_px * dx_px)
        ring = (rr >= 10.5) & (rr <= 27.5)
        az_scores = []
        for az_deg in allowed_az:
            rad = math.radians(az_deg)
            # az_deg: 0=N(dy<0), 90=E(dx>0), 180=S(dy>0), 270=W(dx<0)
            ux, uy = math.sin(rad), -math.cos(rad)
            proj = (dx_px * ux + dy_px * uy) / np.maximum(rr, 1e-4)
            sec = ring & (proj >= 0.82)
            s_val = float(np.mean(ink60[sec] > 0.45)) if sec.any() else 0.0
            az_scores.append((s_val, az_deg))
        az_scores.sort(reverse=True)
        # Keep top-3 strongest ink-pointer bearings (+ neighbors) so random uphill slopes are ignored
        top_az = {az for _, az in az_scores[:3]}
        allowed_az = [az for az in allowed_az if any(min((az - t) % 360, (t - az) % 360) <= 45 for t in top_az)]

    best = None
    best_q = -1.0
    cos_la = math.cos(math.radians(sym_lat))
    for dist_m in (36.0, 56.0, 76.0):
        for az_deg in allowed_az:
            rad = math.radians(az_deg)
            d_north = dist_m * math.cos(rad)
            d_east = dist_m * math.sin(rad)
            la = round(sym_lat + d_north / 111320.0, 6)
            lo = round(sym_lon + d_east / (111320.0 * cos_la), 6)
            ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
            if not ok_f:
                continue
            f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
            if b_ret > 0.020 or f_ret < 0.94 or f_mid < 0.85 or f_out < 0.65:
                continue
            _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
            if tier < 0.9 or cov1 < 0.94 or float(wat_192[80:112, 80:112].mean()) > 0.012:
                continue
            el_c = float(elev_192[96, 96])
            if not (8.0 <= el_c <= 950.0):
                continue
            r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
            if r9_m["hv_banding_aniso"] > 1.42 or r9_m["flat_step_frac"] > 0.15:
                continue
            m = compute_patch_morphometrics(elev_192, 300.0)
            # Reject >46.5° natural sandstone/rock cliff crags (`W7-003` 60.3° crag lesson)
            if (
                m["annular_pit_m"] < 2.60
                or m["dog_dome_m"] < 1.90
                or m["scarp_p90_deg"] < 22.0
                or m["scarp_p90_deg"] > 46.5
                or m["pad_slope_deg"] > 36.5
            ):
                continue
            q = 0.50 * min(1.6, m["annular_pit_m"] / 3.4) + 0.35 * min(1.4, m["dog_dome_m"] / 3.0) + 0.15 * min(1.2, m["scarp_p90_deg"] / 30.0)
            if q > best_q:
                best_q = q
                m["dem1a_cov"] = round(float(cov1), 3)
                m["elev_m"] = round(el_c, 2)
                m["hv_banding_aniso"] = round(r9_m["hv_banding_aniso"], 3)
                best = (la, lo, float(p90), m, f_ret, f_out)
    return best


def score_batch_decoupled_r9_cpu(
    raw_cands: list[dict],
    store: RAMTileStore,
    kj_index: dict,
    r9_bundle: dict,
) -> np.ndarray:
    """CPU-only, low-RSS (`batch=16`, `workers=6`) 5-Fold R9 scorer supporting `symbol_glyph_lat`/`lon` decoupling."""
    device = torch.device("cpu")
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
        if "symbol_glyph_lat" in c and (
            abs(float(c["symbol_glyph_lat"]) - float(c["lat"])) > 1e-5
            or abs(float(c["symbol_glyph_lon"]) - float(c["lon"])) > 1e-5
        ):
            c_sym = dict(c)
            c_sym["lat"] = float(c["symbol_glyph_lat"])
            c_sym["lon"] = float(c["symbol_glyph_lon"])
            g4, cx_u, _, bmf54, jp, _ = extract_single_record_r8(c_sym, store, kj_index, strict_1m=True)
            _, _, rr_u, _, _, lf61 = extract_single_record_r8(c, store, kj_index, strict_1m=True)
        else:
            g4, cx_u, rr_u, bmf54, jp, lf61 = extract_single_record_r8(c, store, kj_index, strict_1m=True)
        lat, lon = float(c["lat"]), float(c["lon"])
        _, elev_192, _, dem_tier, _ = render_rrim_and_dem_grid(store, lat, lon, span_m=300.0, strict_1m=True)
        extra14 = extract_r9_extra_14(store, lat, lon, elev_192, dem_tier)
        lf75 = np.concatenate([lf61, extra14], axis=0)
        return i, g4, cx_u, rr_u, bmf54, jp, lf75

    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, g4, cx_u, rr_u, bmf, jp, lf in ex.map(_ex, enumerate(raw_cands)):
            glyph_4ch[i] = g4
            ctx_u8[i] = cx_u
            rrim_u8[i] = rr_u
            base_map_f[i] = bmf
            jit_patches[i] = jp
            lidar_f[i] = lf
            if (i + 1) % 24 == 0:
                store.flush_ram()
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

        p_fold6 = np.zeros((n, 6), dtype=np.float32)
        for c_i, cls_nm in enumerate(ALL_9_CLASSES[:6]):
            w = np.array(meta_w[cls_nm]["weights"], dtype=np.float32)
            comp = np.column_stack(
                [p_nn_dual[:, c_i], p_nn_map[:, c_i], p_nn_lid[:, c_i], p_tab_map[:, c_i], p_tab_lid[:, c_i], p_tab_jnt[:, c_i]]
            )
            p_fold6[:, c_i] = (comp @ w).astype(np.float32)
        probs_6_sum += p_fold6

        X_ext = np.concatenate(
            [f_lid_raw, base_map_f, fb["pca_rrim"].transform(v_rrim), fb["pca_ctx"].transform(v_ctx)],
            axis=1,
        )
        p_ext = np.zeros((n, 3), dtype=np.float32)
        for ei, pair in enumerate(fb.get("ext_3class_models", [None, None, None])):
            if pair is not None and pair[0] is not None and pair[1] is not None:
                p_ext[:, ei] = (0.55 * pair[0].predict_proba(X_ext)[:, 1] + 0.45 * pair[1].predict_proba(X_ext)[:, 1]).astype(np.float32)
        probs_ext_sum += p_ext
        del net

    gc.collect()
    return np.concatenate([probs_6_sum / len(folds), probs_ext_sum / len(folds)], axis=1)


def build_wave7_shortlist(known_pts: list[tuple[float, float]], veto_pts: list[tuple[float, float]]) -> list[dict]:
    """Pre-intersect with `wave5_stage2_z15_lidar_manifest.json` (`60,048` forested 1m-LiDAR cells) so 100% of quotas hit mountain forest."""
    z15_set = {
        (int(t[0]), int(t[1]))
        for t in json.loads((WORK_DIR / "wave5_stage2_z15_lidar_manifest.json").read_text())["tiles"]
    }

    def _in_z15_lidar_forest(lat: float, lon: float) -> bool:
        tx = int((lon + 180.0) / 360.0 * 32768.0)
        lat_r = math.radians(lat)
        ty = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * 32768.0)
        return (tx, ty) in z15_set

    torii_kj = json.loads((WORK_DIR / "wave5_stage1_kj_monochrome_peaks.json").read_text()).get("peaks", [])
    torii_kr = json.loads((WORK_DIR / "wave5_stage1_raw_peaks.json").read_text()).get("peaks", [])
    mm_all = json.loads((WORK_DIR / "wave6_stage1_manji_mine_peaks.json").read_text()).get("peaks", [])

    def _clean(plist: list[dict], default_cls: str | None = None) -> list[dict]:
        out = []
        for p in plist:
            la, lo = float(p["lat"]), float(p["lon"])
            if not _in_z15_lidar_forest(la, lo):
                continue
            if _near_any(la, lo, known_pts, 95.0) or _near_any(la, lo, veto_pts, 70.0):
                continue
            d = dict(p)
            if default_cls and "sym_cls" not in d:
                d["sym_cls"] = default_cls
            out.append(d)
        return out

    torii_kj = _clean(torii_kj, "shrine_torii")
    torii_kr = _clean(torii_kr, "shrine_torii")
    mm_all = _clean(mm_all)

    sl: list[dict] = []

    # 1. Forested + 1m-LiDAR `⛩` across the 26 zero-discovery Konjakumap regions
    by_rf_torii: dict[str, list[dict]] = defaultdict(list)
    for p in torii_kj:
        if p["region_folder"] in ZERO_DISCOVERY_REGIONS:
            by_rf_torii[p["region_folder"]].append(p)
    for rf, plist in sorted(by_rf_torii.items()):
        sl.extend(spatial_nms(plist, 210.0)[:45])

    # 2. Forested + 1m-LiDAR `卍` and `⚒` across zero-discovery regions + nationwide `⚒` drift mines
    by_rf_mm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in mm_all:
        by_rf_mm[(p["region_folder"], p["sym_cls"])].append(p)
    for (rf, sym_cls), plist in sorted(by_rf_mm.items()):
        nms_p = spatial_nms(plist, 210.0)
        if rf in ZERO_DISCOVERY_REGIONS:
            sl.extend(nms_p[:32])
        elif sym_cls == "mine_quarry":
            sl.extend([x for x in nms_p[:24] if float(x["zncc"]) >= 0.650])
        else:
            sl.extend([x for x in nms_p[:18] if float(x["zncc"]) >= 0.685])

    # 3. Forested + 1m-LiDAR `1880–1886 Kanto_Rapid` 1:20k abolished shrines (Gunma/Tochigi/Ibaraki/Saitama/Tokyo/Kanagawa)
    sl.extend(spatial_nms(torii_kr, 220.0)[:240])

    final_sl = spatial_nms(sl, 200.0)[:1900]
    return final_sl


def main() -> None:
    t0 = time.time()
    store = RAMTileStore(max_mem_items=128)
    monitor = UsageMonitor(store)
    monitor.checkpoint("Wave7_Boot", 0, 1, force_colab=True)

    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    known_pts, veto_pts = load_exclusion_sets()
    for prev_f in (
        "wave3_japan_detections.json",
        "wave3b_symbols_detections.json",
        "wave4a_west_japan_detections.json",
        "wave4b_east_north_japan_detections.json",
        "wave4c_precision_japan_detections.json",
        "wave5_exhaustive_japan_detections.json",
        "wave6_monochrome_and_trench_detections.json",
    ):
        pp = COLAB_OUT / prev_f
        if pp.exists():
            for c in json.loads(pp.read_text()).get("candidates", []):
                pts = [(float(c["lat"]), float(c["lon"]))]
                if "symbol_glyph_lat" in c:
                    pts.append((float(c["symbol_glyph_lat"]), float(c["symbol_glyph_lon"])))
                for pt in pts:
                    if c.get("qa_status") == "FAIL":
                        veto_pts.append(pt)
                    else:
                        known_pts.append(pt)

    r9_bank_p = Path("experiments/shrines/r9_augmented_training_bank.json")
    if r9_bank_p.exists():
        b9 = json.loads(r9_bank_p.read_text())
        for r in b9.get("verified_aux_positives", []):
            known_pts.append((float(r["lat"]), float(r["lon"])))
        for r in b9.get("wide_area_hard_negatives", []):
            veto_pts.append((float(r["lat"]), float(r["lon"])))

    veto_stamps = build_wave6_kanji_veto_stamps(store)
    shortlist = build_wave7_shortlist(known_pts, veto_pts)
    print(
        f"[Wave-7] Built shortlist={len(shortlist)} across 26 zero-discovery regions + Kanto_Rapid + ⚒ leader-arrows "
        f"(kanji veto stamps={len(veto_stamps)})",
        flush=True,
    )

    # Stream through gentle 160-item chunks (`max_workers=6`) to keep RAM/swap rock-steady
    f_kept: list[dict] = []
    mine_arrow_candidates: list[dict] = []

    def _screen_one(p: dict) -> tuple[str, dict] | None:
        sym_cls = p["sym_cls"]
        la, lo = float(p["lat"]), float(p["lon"])
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
        if ok_f:
            f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
            if b_ret <= 0.030 and f_ret >= 0.89 and f_mid >= 0.80 and f_out >= 0.60:
                if not passes_kanji_column_and_stamp_gate(store, la, lo, p["region_folder"], p["epoch_hit"], veto_stamps):
                    return None
                p2 = dict(p)
                p2["forest_p90"] = round(float(p90), 1)
                p2["canopy_ret"] = round(f_ret, 3)
                p2["canopy_out"] = round(f_out, 3)
                return ("direct", p2)
        # If `mine_quarry` (`⚒`) sits beside a valley stream/road (`f_out >= 0.45`), queue for `⚒↓` leader-arrow portal snap
        if sym_cls == "mine_quarry" and float(p["zncc"]) >= 0.665:
            _, _, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
            if max(f_mid, f_out) >= 0.48:
                if passes_kanji_column_and_stamp_gate(store, la, lo, p["region_folder"], p["epoch_hit"], veto_stamps):
                    return ("arrow_probe", dict(p))
        return None

    chunk_sz = 160
    with ThreadPoolExecutor(max_workers=6) as ex:
        for ci in range(0, len(shortlist), chunk_sz):
            sub = shortlist[ci : ci + chunk_sz]
            for res in ex.map(_screen_one, sub):
                if res is not None:
                    kind_tag, item = res
                    if kind_tag == "direct":
                        f_kept.append(item)
                    else:
                        mine_arrow_candidates.append(item)
            store.flush_ram()
            gc.collect()
            if (ci // chunk_sz) % 5 == 0 or (ci + chunk_sz) >= len(shortlist):
                monitor.checkpoint(
                    "Wave7_CanopyKanjiGate",
                    min(ci + chunk_sz, len(shortlist)),
                    len(shortlist),
                    {"direct_kept": len(f_kept), "mine_arrow_queue": len(mine_arrow_candidates)},
                )

    print(
        f"[Wave-7] Canopy+Kanji kept={len(f_kept)} direct + {len(mine_arrow_candidates)} ⚒ leader-arrow probes",
        flush=True,
    )

    mvt_kept = vet_candidates_gsi_mvt_wave5(f_kept, store)
    store.flush_ram()
    print(f"[Wave-7] Direct MVT kept={len(mvt_kept)}", flush=True)

    verified: list[dict] = []
    for p in mvt_kept:
        la, lo = float(p["lat"]), float(p["lon"])
        sym_cls = p["sym_cls"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.92 or float(wat_192[80:112, 80:112].mean()) > 0.015:
            continue
        el_c = float(elev_192[96, 96])
        if not (6.0 <= el_c <= 950.0):
            continue
        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.46 or r9_m["flat_step_frac"] > 0.16:
            continue
        m = compute_patch_morphometrics(elev_192, 300.0)

        # If `mine_quarry` (`⚒`) at glyph center is smooth slope, check if a `↓` leader-arrow portal cut sits 48-78m away!
        sym_glyph_la, sym_glyph_lo = la, lo
        if sym_cls == "mine_quarry" and (m["annular_pit_m"] < 2.20 and m["dog_dome_m"] < 1.85):
            snapped = snap_mine_leader_arrow_portal(store, la, lo, p["region_folder"], p["epoch_hit"])
            if snapped is not None:
                la_s, lo_s, p90_s, m_s, _, _ = snapped
                if len(vet_candidates_gsi_mvt_wave5([{"lat": la_s, "lon": lo_s}], store)) == 1:
                    la, lo = la_s, lo_s
                    m = m_s
                    p["forest_p90"] = round(p90_s, 1)

        if sym_cls == "shrine_torii":
            if m["dog_dome_m"] < 1.20 and m["scarp_p90_deg"] < 16.0:
                continue
            if m["pad_slope_deg"] > 35.0 or m["linear_anisotropy"] > 3.15:
                continue
            desc_k = "樹林下 明治・戦前期消滅社祠(⛩) 境内土壇遺構候補"
        elif sym_cls == "temple_manji":
            if m["dog_dome_m"] < 1.20 and m["scarp_p90_deg"] < 16.0:
                continue
            if m["pad_slope_deg"] > 34.0 or m["linear_anisotropy"] > 3.15:
                continue
            desc_k = "樹林下 明治・大正期消滅山寺(卍) 境内平場遺構候補"
        else:
            if m["scarp_p90_deg"] < 18.0 and m["dog_dome_m"] < 1.35:
                continue
            if m["pad_slope_deg"] > 41.0:
                continue
            desc_k = "樹林下 明治・戦前期廃坑口・切土遺構(⚒) 候補"

        m.setdefault("dem1a_cov", round(float(cov1), 3))
        m.setdefault("elev_m", round(el_c, 2))
        m["zncc_peak"] = round(float(p["zncc"]), 4)
        m["forest_p90"] = p.get("forest_p90", 0.0)
        m.setdefault("hv_banding_aniso", round(r9_m["hv_banding_aniso"], 3))
        rf = p["region_folder"]
        ep = p["epoch_hit"]
        hist_ov = (
            "https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            if ep == "kanto_rapid"
            else None
        )
        rec = {
            "lat": la,
            "lon": lo,
            "corridor_key": f"w7_{rf}",
            "sub_tier": f"Wave7_{sym_cls}_{rf.capitalize()}",
            "region_folder": rf,
            "region_short": rf.upper(),
            "region_label": f"Wave-7 Zero-Region Sweep ({rf}:{ep})",
            "epoch": ep,
            "epoch_label": "1880s Kanto Rapid 1:20k + 1m LiDAR" if ep == "kanto_rapid" else f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
            "hist_url_override": hist_ov,
            "prior_cls": sym_cls,
            "desc_kind": desc_k,
            "score": round(float(p["zncc"]), 4),
            "metrics": m,
        }
        if abs(la - sym_glyph_la) > 1e-5 or abs(lo - sym_glyph_lo) > 1e-5:
            rec["symbol_glyph_lat"] = sym_glyph_la
            rec["symbol_glyph_lon"] = sym_glyph_lo
        verified.append(rec)

    # Also evaluate top 40 `mine_arrow_candidates` whose `⚒` label sat near a valley stream/road
    mine_arrow_candidates.sort(key=lambda x: -float(x["zncc"]))
    for p in mine_arrow_candidates[:45]:
        sym_la, sym_lo = float(p["lat"]), float(p["lon"])
        snapped = snap_mine_leader_arrow_portal(store, sym_la, sym_lo, p["region_folder"], p["epoch_hit"])
        if snapped is None:
            continue
        la_s, lo_s, p90_s, m_s, _, _ = snapped
        if _near_any(la_s, lo_s, known_pts, 95.0) or _near_any(la_s, lo_s, veto_pts, 70.0):
            continue
        if len(vet_candidates_gsi_mvt_wave5([{"lat": la_s, "lon": lo_s}], store)) != 1:
            continue
        m_s["zncc_peak"] = round(float(p["zncc"]), 4)
        m_s["forest_p90"] = round(p90_s, 1)
        rf = p["region_folder"]
        ep = p["epoch_hit"]
        hist_ov = (
            "https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            if ep == "kanto_rapid"
            else None
        )
        verified.append(
            {
                "lat": la_s,
                "lon": lo_s,
                "symbol_glyph_lat": sym_la,
                "symbol_glyph_lon": sym_lo,
                "corridor_key": f"w7_arrow_{rf}",
                "sub_tier": f"Wave7_mine_arrow_{rf.capitalize()}",
                "region_folder": rf,
                "region_short": rf.upper(),
                "region_label": f"Wave-7 Leader-Arrow Portal ({rf}:{ep})",
                "epoch": ep,
                "epoch_label": "1880s Kanto Rapid 1:20k + 1m LiDAR" if ep == "kanto_rapid" else f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
                "hist_url_override": hist_ov,
                "prior_cls": "mine_quarry",
                "desc_kind": "樹林下 明治図矢印が示す廃坑口・切土遺構(⚒↓) 候補",
                "score": round(float(p["zncc"]), 4),
                "metrics": m_s,
            }
        )

    store.flush_ram()
    gc.collect()

    pool = spatial_nms(verified, 240.0)
    print(f"[Wave-7] 1m-LiDAR + MVT verified pool={len(pool)} -> loading R9 CPU scorer...", flush=True)
    if not pool:
        out_json = COLAB_OUT / "wave7_zero_regions_detections.json"
        out_json.write_text(json.dumps({"schema": "palimpsest_wave7_zero_regions_v1", "count": 0, "candidates": []}, indent=2))
        return

    with (COLAB_OUT / "multimodal_r9_models.pkl").open("rb") as f:
        r9_bundle = pickle.load(f)

    probs_9 = score_batch_decoupled_r9_cpu(pool, store, kj_index, r9_bundle)
    del r9_bundle
    gc.collect()

    scored: list[dict] = []
    for cand, p9 in zip(pool, probs_9):
        prior_cls = cand.pop("prior_cls", "shrine_torii")
        p_prior = float(p9[ALL_9_CLASSES.index(prior_cls)])
        m = cand["metrics"]
        if p_prior < 0.45:
            continue
        zn = float(m.get("zncc_peak", 0.62))
        r9_s = 0.75 * p_prior + 0.25 * min(1.0, zn / 0.72)
        if r9_s < 0.575:
            continue
        cand["predicted_class"] = prior_cls
        cand["target_kind"] = CLASS_TO_KIND.get(prior_cls, "ruins")
        cand["score"] = round(float(r9_s), 4)
        cand["r9_probs"] = {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(len(ALL_9_CLASSES))}
        scored.append(cand)

    by_pref: dict[str, list[dict]] = defaultdict(list)
    for c in scored:
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        c["_loc_ja"] = loc_ja
        pref_match = "その他"
        for p_name in ALL_PREFS:
            if p_name in loc_ja:
                pref_match = p_name
                break
        c["prefecture"] = pref_match
        by_pref[pref_match].append(c)

    # Prioritize new prefectures & zero-discovery regions first
    selected: list[dict] = []
    for pref, plist in sorted(by_pref.items()):
        plist_s = sorted(plist, key=lambda x: -x["score"])
        selected.extend(spatial_nms(plist_s, 300.0)[:3])
    scored.sort(key=lambda x: -x["score"])
    selected = spatial_nms(selected + scored, 300.0)[:24]
    selected.sort(key=lambda x: -x["score"])

    for off, c in enumerate(selected):
        code = f"W7-{1 + off:03d}"
        loc_ja = c.pop("_loc_ja")
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        c["bucket_note"] = (
            f"R9={c['score']:.2f} ZNCC={m['zncc_peak']:.2f} · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m pit={m['annular_pit_m']:.2f}m scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)

    out_json = COLAB_OUT / "wave7_zero_regions_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "schema": "palimpsest_wave7_zero_regions_v1",
                    "shortlist_evaluated": len(shortlist),
                    "verified_1m_lidar_pool": len(pool),
                    "count": len(selected),
                    "candidates": selected,
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )

    for old_qa in COLAB_OUT.glob("qa_wave7_p*.png"):
        old_qa.unlink(missing_ok=True)
    page_sz = 12
    for pi in range(0, len(selected), page_sz):
        sub_cands = selected[pi : pi + page_sz]
        p_idx = (pi // page_sz) + 1
        qa_png = COLAB_OUT / f"qa_wave7_p{p_idx}.png"
        render_qa_contact_sheet(
            store,
            sub_cands,
            qa_png,
            f"Palimpsest Wave-7 Zero-Discovery Regions + Kanto Rapid + Leader-Arrow QA (Page {p_idx})",
        )
        store.flush_ram()

    monitor.checkpoint("Wave7_Complete", len(selected), max(len(selected), 1), {"final_candidates": len(selected)}, force_colab=True)
    print(f"[Wave-7] Saved {len(selected)} candidates -> {out_json} in {time.time() - t0:.1f}s", flush=True)
    for c in selected:
        print(
            f"  {c['code']} s={c['score']:.4f} {c['predicted_class']:14s} {c['prefecture']:5s} "
            f"{c['region_folder']:10s} ({c['lat']:.6f},{c['lon']:.6f}) {c['site_name']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
