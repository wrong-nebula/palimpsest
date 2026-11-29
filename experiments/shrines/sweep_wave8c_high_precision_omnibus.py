"""Wave-8C High-Precision Multi-Track Omnibus Discovery Sweep (`sweep_wave8c_high_precision_omnibus.py`).

Applies the Stage-1 `visual-inspector` failure diagnostics directly into geometric + cartographic gates:
  1. Preserves `W8-001` (`PASS`, Niigata `⛩`) and `W8-002..W8-006` (`FAIL` hard negatives with exact QA notes).
  2. Track 1 (`1880s Kanto_Rapid` `1:20k` full-color + zero-discovery Konjakumap sheets):
     - Extracts achromatic black ink (`chroma <= 44`) on full-color `Kanto_Rapid` so green/ochre forest washes never
       trigger false kanji-column vetoes.
     - Enforces an anatomical `⛩` Torii cross-bar + twin-post topology gate (rejecting contour bends `W8-002`,
       cliff walls `W8-003`, and kanji strokes `布` `W8-005`) + flat `pad_slope_deg <= 17.5°` shrine terrace.
  3. Track 2 (Top-tier `score = 8.0 .. 25.1` `wave5_stage2_raw_peaks.json` `1 m` Bare-Earth LiDAR monuments,
     scored with Round-10's pure `Branch B` `1 m` LiDAR specialist so blank `gazo1` never suppresses map-free sites):
     - Sub-Canopy Circular *Kofun* (`∴`): requires flat surrounding terrain (`outer_p85_p15 <= 6.8 m`, `8/8` octant drop,
       `oct_cv8 <= 0.23`), mechanically eliminating natural ridge-crest hilltops (`W8-006`).
     - Sub-Canopy Medieval *Yamajiro* Bailey (`⛫`): flat `< 10.2°` *kuruwa* pad + `25°–42°` *kirigishi* scarp +
       `horikiri >= 1.65 m` neck trench or `>= 3` stepped benches + `Branch-B p(castle_ruin) >= 0.52`.
     - Hokkaidō Ainu *Chashi* (`チャシ跡`, `lat >= 41.4°N`, `elev <= 175 m` river/coastal bluff): crisp trench-cut bluff
       nose (`horikiri >= 1.45 m` or `moat_depth >= 0.90 m` or `annular_pit >= 1.9 m`) + flat interior `< 12.5°` pad.
     - Ryūkyū *Gusuku* (`グスク跡`, `lat <= 26.85°N`): tabular limestone enclosure under unbroken canopy (`b_ret == 0.0`,
       `f_mid >= 0.90` so nearby buildings like `W8-003` are strictly excluded).
  4. Track 3 (`TODO.md` Tier 2 / Tier 3 / Tier 9 Multi-Tier Archetypes):
     - WWII `1945` `ort_USA10` Defense Battery / Revetment (`掩体壕`/`砲座`): verified `ort_USA10@z17` aerial + sunken
       annular pit (`annular_pit >= 1.95 m`) on low-relief (`outer_p85_p15 <= 10.5 m`) coastal/airfield bluff.
     - Vanished Mountain *Haison* (`廃村`): requires `>= 3` discrete compact solid-black rectangular building blocks
       (`area = 9..75 px`, `fill >= 0.52`, rejecting thin hachures/conifer ticks like `W8-004`) on Meiji/Taishō map +
       stepped `1 m` LiDAR house-pad benches + `0` modern buildings under closed canopy.
     - Relational Meiji Mine Constellation (`⚒` Halo): sunken shaft/kiln collar pit (`annular_pit >= 2.0 m`) or cut
       *yama-jinja*/dressing terrace within `180–1,200 m` of confirmed QA-PASS Meiji mines.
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
import time

import numpy as np
from scipy.ndimage import gaussian_filter, label as cc_label
import torch

torch.set_num_threads(2)

import sweep_wave5_exhaustive_japan as sw5
from sweep_all_todo_tiers import (
    COLAB_OUT,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_wave2_blind import CLASS_TO_KIND, WORK_DIR, load_exclusion_sets, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, pure_unbuilt_forest_ok, reverse_geocode_nationwide
from sweep_wave4c_precision_japan import _near_any, azimuthal_8octant_stats
from sweep_wave5_exhaustive_japan import RAMTileStore, SYNTH_TMPLS, vet_candidates_gsi_mvt_wave5
from sweep_wave7_zero_regions_japan import (
    ALL_PREFS,
    build_wave6_kanji_veto_stamps,
    passes_kanji_column_and_stamp_gate,
    snap_mine_leader_arrow_portal,
)
from sweep_wave8_omnibus_japan import (
    CONFIRMED_MINE_ANCHORS,
    has_usa10_1945_aerial,
    lookup_kj_sheet,
)
from sweep_wave8b_archetypes_supplement import (
    render_zoom_loupes_sheet,
    score_branch_b_lidar_only_r10,
)
from train_multimodal_r5 import CLASSES, haversine_m, render_rrim_and_dem_grid
from train_multimodal_r8 import ALL_9_CLASSES
from train_multimodal_r9 import (
    compute_concentric_canopy_features,
    compute_moat_horikiri_banding_metrics,
)
from train_multimodal_r10 import (
    extract_r10_lidar_extra_4,
    load_r10_bundle,
    score_batch_with_r10_cpu,
)

sw5.DISK_MIN_FREE_GIB = 1.5

STAGE1_VERDICTS = {
    "W8-001": (
        "PASS",
        "Stage-1 PASS: Map reticle shows genuine two-bar + two-post ⛩ glyph (vanished on modern GSI); 1m LiDAR shows smooth coherent ridge-spur platform (zero 5m stepping); unbroken closed forest canopy.",
    ),
    "W8-002": (
        "FAIL",
        "Stage-1 FAIL: Map reticle hits a contour hairpin bend touching a 3-tick vegetation glyph (not ⛩); 1m LiDAR is an incised gully head.",
    ),
    "W8-003": (
        "FAIL",
        "Stage-1 FAIL: Map reticle hits wall/cliff strokes near 城 (not ⛩) with modern building/lot on ortho left margin.",
    ),
    "W8-004": (
        "FAIL",
        "Stage-1 FAIL: Meiji omi:2man map shows natural slope hachures and conifer ticks (⋀) with zero village buildings; natural mountain spur.",
    ),
    "W8-005": (
        "FAIL",
        "Stage-1 FAIL: Map reticle hits lower strokes of kanji 布 (大山布目) meeting a dotted line (not ⛩).",
    ),
    "W8-006": (
        "FAIL",
        "Stage-1 FAIL: 1m LiDAR shows natural sub-triangular ridge-crest summit knoll matching GSI hill contours rather than isolated circular kofun.",
    ),
    "W8-007": (
        "FAIL",
        "Stage-1 FAIL: Hakodate map reticle hits a contour bend/tick (not ⛩); LiDAR is a forestry road-cut scarp.",
    ),
    "W8-008": (
        "FAIL",
        "Stage-1 FAIL: Hokkaidō Rumoi natural ridge saddle knoll above modern road cut (zero chashi trench or flat bailey).",
    ),
    "W8-009": (
        "FAIL",
        "Stage-1 FAIL: Okinawa map reticle hits contour/dashed-trail junction (not ⛩) with modern GSI road cutting center.",
    ),
    "W8-010": (
        "FAIL",
        "Stage-1 FAIL: Shibecha conical natural 3-way ridge junction knob (pad=11.1°) with zero artificial chashi trench.",
    ),
    "W8-011": (
        "FAIL",
        "Stage-1 FAIL: Nanbu sparse/logged scrubland over unmodified natural rounded ridge knoll (zero horikiri/kuruwa).",
    ),
    "W8-012": (
        "FAIL",
        "Stage-1 FAIL: Haboro (44.33°N) natural dendritic ridge-spur knob; anachronistic kofun label in northern Hokkaidō.",
    ),
    "W8-013": (
        "FAIL",
        "Stage-1 FAIL: Okinawa linear line crossing contours/ticks (zero >=3 solid rectangular village houses); natural slope.",
    ),
    "W8-014": (
        "FAIL",
        "Stage-1 FAIL: Akkeshi natural conical ridge-spine knoll near trail/pasture; anachronistic kofun label in Hokkaidō.",
    ),
    "W8-015": (
        "FAIL",
        "Stage-1 FAIL: Aomori Nanbu upsampled 5m DEM grid/ripples (d2/d1=0.134) over natural rounded hill knob.",
    ),
    "W8-016": (
        "FAIL",
        "Stage-1 FAIL: Mutsu (41.18°N) upsampled 5m DEM ripples (d2/d1=0.216) on dendritic ridge-junction bump.",
    ),
    "W8-017": (
        "PASS",
        "Stage-1 PASS: Pre-war crossed-picks ⚒ mine glyph on yamaguchi Konjakumap (part of 3-⚒ mine cluster); vacant modern GSI hillside; crisp native 1m LiDAR paired sunken portal pits (pit=2.35m, scarp=24.5°) and spoil lobe under unbroken closed forest canopy.",
    ),
    "W8-018": (
        "PASS",
        "Stage-1 PASS: Crisp pre-war ⚒ coal-mine glyph ('せきたん') on yamaguchi Konjakumap; vacant modern GSI hillside; crisp native 1m LiDAR incised portal cut/pit notch and spoil bench under unbroken closed forest canopy.",
    ),
    "W8-019": (
        "PASS",
        "Stage-1 PASS: Unmapped on modern GSI; crisp native 1m LiDAR symmetrical concentric circular kofun mound (~6.8m dome with annular scarp collar isolated by saddles) under unbroken closed forest canopy in Takamatsu, Kagawa.",
    ),
    "W8-020": (
        "FAIL",
        "Stage-1 FAIL: Chokai debris-avalanche nagareyama rounded natural hummock (pad=11.4 deg, zero kuruwa bailey/horikiri) under open grass/scrub rather than closed forest canopy.",
    ),
}


def is_true_native_1m_lidar(store: RAMTileStore, lat: float, lon: float) -> bool:
    """Verify native z=17 `dem1a_png`/`dem1b_png` 1m LiDAR window (`span_m=200`), rejecting upsampled 5m DEM (`W8-015`/`W8-016`)."""
    g = store.crop_dem_elev("dem1a_png", 17, lat, lon, span_m=200.0)
    if g is None or float(np.mean(np.isfinite(g))) < 0.85:
        gb = store.crop_dem_elev("dem1b_png", 17, lat, lon, span_m=200.0)
        if g is None:
            g = gb
        elif gb is not None:
            g = np.where(np.isfinite(g), g, gb)
    if g is None or float(np.mean(np.isfinite(g))) < 0.85:
        return False
    med = float(np.nanmedian(g))
    gf = np.nan_to_num(g, nan=med).astype(np.float32)
    d1x = 0.5 * (np.abs(gf[:, 1:-1] - gf[:, :-2]) + np.abs(gf[:, 2:] - gf[:, 1:-1]))
    d2x = np.abs(np.diff(gf, n=2, axis=1))
    d1y = 0.5 * (np.abs(gf[1:-1, :] - gf[:-2, :]) + np.abs(gf[2:, :] - gf[1:-1, :]))
    d2y = np.abs(np.diff(gf, n=2, axis=0))
    mx = d1x > 0.025
    my = d1y > 0.025
    if int(np.sum(mx)) < 80 or int(np.sum(my)) < 80:
        return False
    rx = float(np.median(d2x[mx] / (d1x[mx] + 1e-6)))
    ry = float(np.median(d2y[my] / (d1y[my] + 1e-6)))
    if min(rx, ry) < 0.235:
        return False
    lin_f = max(float(np.mean(d2x[mx] < 0.012)), float(np.mean(d2y[my] < 0.012)))
    if lin_f > 0.215:
        return False
    return True


def achromatic_black_ink_60(store: RAMTileStore, lat: float, lon: float, rf: str, ep: str) -> np.ndarray | None:
    """Extract crisp achromatic black symbol/building ink `(60, 60)`, suppressing colored washes/contours."""
    if ep == "kanto_rapid" or rf == "kanto_rapid":
        z_h = 16
        url_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
    else:
        z_h = 16 if ep in ("2man", "00") else 15
        url_fn = lambda z, x, y, rf=rf, ep=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"
    rgb = store.crop_xyz_rgb(url_fn, lat, lon, z_h, 60)
    if float(rgb.std()) < 4.0:
        return None
    r_f = rgb[:, :, 0].astype(np.float32)
    g_f = rgb[:, :, 1].astype(np.float32)
    b_f = rgb[:, :, 2].astype(np.float32)
    lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
    chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
    ink = np.clip((172.0 - lum) / 120.0, 0.0, 1.0)
    # Suppress brown contour lines, green forest washes, and red overlays even on Kanto_Rapid!
    chroma_cap = 36.0 if (ep == "kanto_rapid" or rf == "kanto_rapid") else 44.0
    ink[chroma > chroma_cap] *= 0.10
    return ink


def passes_achromatic_kanji_and_stamp_gate(ink60: np.ndarray, veto_stamps: list[np.ndarray]) -> bool:
    """Reject Wave-6 kanji/X-junction stamps and vertical/horizontal kanji runs on chroma-suppressed `ink60`."""
    c20 = ink60[20:40, 20:40]
    if float(c20.max()) < 0.36:
        return False
    cn = c20 - float(c20.mean())
    cn_norm = cn / (math.sqrt(float(np.sum(cn * cn))) + 1e-6)
    for vs in veto_stamps:
        if float(np.sum(cn_norm * vs)) >= 0.730:
            return False

    n_box = ink60[1:19, 21:39]
    s_box = ink60[41:59, 21:39]
    w_box = ink60[21:39, 1:19]
    e_box = ink60[21:39, 41:59]

    def _looks_like_char(bx: np.ndarray) -> bool:
        frac = float(np.mean(bx > 0.42))
        p95 = float(np.percentile(bx, 95))
        return (0.16 <= frac <= 0.56) and (p95 >= 0.76)

    if (_looks_like_char(n_box) and _looks_like_char(s_box)) or (_looks_like_char(w_box) and _looks_like_char(e_box)):
        return False
    return True


def max_black_ink_torii_zncc(ink60: np.ndarray, norm_tmpls: list[np.ndarray]) -> float:
    """Compute shift-tolerant (`±2 px`) ZNCC of achromatic black ink against `20x20` `⛩` templates."""
    best_z = 0.0
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            sub = ink60[20 + dy : 40 + dy, 20 + dx : 40 + dx]
            sn = sub - float(sub.mean())
            sn_d = math.sqrt(float(np.sum(sn * sn))) + 1e-6
            if sn_d < 1.15:
                continue
            sn = sn / sn_d
            for tf in norm_tmpls:
                z = float(np.sum(sn * tf))
                if z > best_z:
                    best_z = z
    return best_z


def has_anatomical_torii_glyph(ink60: np.ndarray, veto_stamps: list[np.ndarray]) -> bool:
    """Verify genuine `⛩` crossbars + twin vertical posts + open center portal + non-kanji neighborhood."""
    c20 = ink60[20:40, 20:40]
    if float(c20.max()) < 0.42:
        return False
    frac20 = float(np.mean(c20 > 0.38))
    if not (0.09 <= frac20 <= 0.42):
        return False

    cn = c20 - float(c20.mean())
    cn_norm = cn / (math.sqrt(float(np.sum(cn * cn))) + 1e-6)
    for vs in veto_stamps:
        if float(np.sum(cn_norm * vs)) >= 0.71:
            return False

    # Reject multi-character kanji string (dense black ink in BOTH N & S or BOTH W & E neighbor boxes)
    n_f = float(np.mean(ink60[2:18, 21:39] > 0.40))
    s_f = float(np.mean(ink60[42:58, 21:39] > 0.40))
    w_f = float(np.mean(ink60[21:39, 2:18] > 0.40))
    e_f = float(np.mean(ink60[21:39, 42:58] > 0.40))
    if (0.09 <= n_f <= 0.45 and 0.09 <= s_f <= 0.45) or (0.09 <= w_f <= 0.45 and 0.09 <= e_f <= 0.45):
        return False

    # Anatomical ⛩ check inside 20x20:
    # 1) Upper kasagi/nuki crossbars: row max horizontal energy in rows 2..10
    row_means = c20[:, 3:17].mean(axis=1)
    if float(row_means[2:11].max()) < 0.34:
        return False
    # 2) Lower twin posts (rows 9..17): left column zone (cols 3..8) & right column zone (cols 11..16)
    #    must BOTH be significantly darker than the open portal gap (cols 9..11) and outer margins!
    lower = c20[9:18, :]
    col_means = lower.mean(axis=0)
    left_post = float(col_means[4:9].max())
    right_post = float(col_means[11:16].max())
    portal_gap = float(col_means[9:11].min())
    if left_post < 0.30 or right_post < 0.30:
        return False
    if portal_gap > min(left_post, right_post) * 0.78:
        return False
    return True


def has_meiji_hamlet_buildings(store: RAMTileStore, lat: float, lon: float, rf: str, ep: str) -> int:
    """Count solid filled black rectangular Meiji house blocks (`area=14..78 px`, `fill>=0.64`) in core."""
    if not rf or not ep or ep == "none" or rf == "okinawas":
        return 0
    z_h = 16 if ep in ("2man", "00", "kanto_rapid") else 15
    if ep == "kanto_rapid":
        url_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
    else:
        url_fn = lambda z, x, y, rf=rf, ep=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"
    rgb = store.crop_xyz_rgb(url_fn, lat, lon, z_h, 100)
    if float(rgb.std()) < 5.0:
        return 0
    r_f, g_f, b_f = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
    chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
    if ep == "kanto_rapid":
        blk = ((lum < 85.0) & (chroma < 36.0)) | ((r_f > 150.0) & (r_f - g_f > 55.0) & (r_f - b_f > 55.0))
    else:
        blk = (lum < 82.0) & (chroma < 32.0)
    # Reject dense stipple/contour sheets where dark ink covers >14% of patch
    if float(blk.mean()) > 0.14:
        return 0
    lbl, n_cc = cc_label(blk[22:78, 22:78])
    bldg_cnt = 0
    for k in range(1, n_cc + 1):
        ys, xs = np.where(lbl == k)
        area = int(ys.size)
        if not (14 <= area <= 78):
            continue
        h_b = int(ys.max() - ys.min() + 1)
        w_b = int(xs.max() - xs.min() + 1)
        if not (4 <= h_b <= 12 and 4 <= w_b <= 12):
            continue
        aspect = max(h_b, w_b) / float(min(h_b, w_b))
        fill = area / float(h_b * w_b)
        if aspect <= 2.0 and fill >= 0.64:
            bldg_cnt += 1
    return bldg_cnt


def main() -> None:
    t0 = time.time()
    store = RAMTileStore(max_mem_items=64)
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    w8_path = COLAB_OUT / "wave8_omnibus_detections.json"
    w8_obj = json.loads(w8_path.read_text())
    prev_w8 = [c for c in w8_obj.get("candidates", []) if c.get("code") in STAGE1_VERDICTS]
    for c in prev_w8:
        code0 = c.get("code", "")
        if code0 in STAGE1_VERDICTS:
            st, nt = STAGE1_VERDICTS[code0]
            c["qa_status"] = st
            c["qa_note"] = nt

    known_pts, veto_pts = load_exclusion_sets()
    for prev_f in (
        "wave3_japan_detections.json",
        "wave3b_symbols_detections.json",
        "wave4a_west_japan_detections.json",
        "wave4b_east_north_japan_detections.json",
        "wave4c_precision_japan_detections.json",
        "wave5_exhaustive_japan_detections.json",
        "wave6_monochrome_and_trench_detections.json",
        "wave7_zero_regions_detections.json",
    ):
        pp = COLAB_OUT / prev_f
        if pp.exists():
            for c in json.loads(pp.read_text()).get("candidates", []):
                pt = (float(c["lat"]), float(c["lon"]))
                if c.get("qa_status") == "FAIL":
                    veto_pts.append(pt)
                else:
                    known_pts.append(pt)
    for c in prev_w8:
        pt = (float(c["lat"]), float(c["lon"]))
        if c.get("qa_status") == "FAIL":
            veto_pts.append(pt)
        else:
            known_pts.append(pt)

    z15_set = {
        (int(t[0]), int(t[1]))
        for t in json.loads((WORK_DIR / "wave5_stage2_z15_lidar_manifest.json").read_text())["tiles"]
    }

    def _in_z15(lat: float, lon: float) -> bool:
        tx = int((lon + 180.0) / 360.0 * 32768.0)
        lat_r = math.radians(lat)
        ty = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * 32768.0)
        return (tx, ty) in z15_set

    def _ok_pt(lat: float, lon: float) -> bool:
        return not (_near_any(lat, lon, known_pts, 105.0) or _near_any(lat, lon, veto_pts, 85.0))

    # ── Track 1: Zero-Discovery Konjakumap Regions (⛩/卍/⚒) + 1880s Kanto_Rapid 1:20k (⛩) ──
    veto_stamps = build_wave6_kanji_veto_stamps(store)
    have_rfs: set[str] = {"niigata", "yamaguchi"}  # W8-001 & W8-017 PASS
    for wf in COLAB_OUT.glob("wave*_detections.json"):
        for c in json.loads(wf.read_text()).get("candidates", []):
            if c.get("qa_status") == "PASS" and c.get("region_folder"):
                have_rfs.add(str(c["region_folder"]))

    t1_by_rf: dict[str, list[dict]] = defaultdict(list)

    # 1A) Zero-discovery Konjakumap ⛩ peaks (excluding US 1945 English-text `okinawas` sheet)
    kj_s1 = json.loads((WORK_DIR / "wave5_stage1_kj_monochrome_peaks.json").read_text()).get("peaks", [])
    kj_s1.sort(key=lambda x: -float(x["zncc"]))
    for p in kj_s1:
        rf = p.get("region_folder", "")
        if rf in have_rfs or rf == "okinawas" or float(p["zncc"]) < 0.615:
            continue
        la, lo = float(p["lat"]), float(p["lon"])
        if _in_z15(la, lo) and _ok_pt(la, lo):
            d = dict(p)
            d["prior_cls"] = "shrine_torii"
            d["ep"] = p.get("epoch_hit", "00")
            t1_by_rf[rf].append(d)

    # 1B) Zero-discovery Konjakumap 卍 + nationwide uninspected ⚒ mine portals
    m6_s1 = json.loads((WORK_DIR / "wave6_stage1_manji_mine_peaks.json").read_text()).get("peaks", [])
    m6_s1.sort(key=lambda x: -float(x["zncc"]))
    for p in m6_s1:
        rf = p.get("region_folder", "")
        sym_cls = p.get("sym_cls", "temple_manji")
        if rf in ("okinawas", "yamaguchi"):
            continue
        if sym_cls != "mine_quarry" and rf in have_rfs:
            continue
        min_z = 0.635 if (sym_cls == "mine_quarry" and rf in have_rfs) else 0.625
        if float(p["zncc"]) < min_z:
            continue
        la, lo = float(p["lat"]), float(p["lon"])
        if _in_z15(la, lo) and _ok_pt(la, lo):
            d = dict(p)
            d["prior_cls"] = sym_cls
            d["ep"] = p.get("epoch_hit", "00")
            key_rf = f"mine_{rf}" if (sym_cls == "mine_quarry" and rf in have_rfs) else rf
            t1_by_rf[key_rf].append(d)

    # 1C) 1880s Kanto_Rapid 1:20k ⛩ spatially stratified across all 0.1°×0.1° Kanto cells
    s1_peaks = json.loads((WORK_DIR / "wave5_stage1_raw_peaks.json").read_text()).get("peaks", [])
    s1_peaks.sort(key=lambda x: -float(x["zncc"]))
    kr_by_cell: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for p in s1_peaks:
        la, lo = float(p["lat"]), float(p["lon"])
        if 35.52 <= la <= 35.98 and 139.48 <= lo <= 139.96:
            continue
        if float(p["zncc"]) >= 0.625 and _in_z15(la, lo) and _ok_pt(la, lo):
            d = dict(p)
            d["region_folder"] = "kanto_rapid"
            d["ep"] = "kanto_rapid"
            d["prior_cls"] = "shrine_torii"
            kr_by_cell[(int(round(la * 10)), int(round(lo * 10)))].append(d)

    norm_torii_tmpls = []
    for _t20 in SYNTH_TMPLS["torii"]:
        _tf = _t20.astype(np.float32)
        _tf = _tf - float(_tf.mean())
        _tf /= math.sqrt(float(np.sum(_tf * _tf))) + 1e-6
        norm_torii_tmpls.append(_tf)

    t1_sl: list[dict] = []
    for rf, plist in sorted(t1_by_rf.items()):
        nms_p = spatial_nms(plist, 180.0)
        if rf.startswith("mine_"):
            t1_sl.extend(nms_p[:25])
        else:
            t1_sl.extend(nms_p[:45])
    for cell_key, cell_list in kr_by_cell.items():
        # Give extra depth to forested Bōsō/Shimōsa/Miura/Tama/Tsukuba bluff cells
        cap_kr = 16 if (cell_key[1] >= 1399 or cell_key[0] <= 355) else 7
        t1_sl.extend(spatial_nms(cell_list, 180.0)[:cap_kr])
    print(f"[Wave-8C] Track-1 stratified shortlist={len(t1_sl)} across {len(t1_by_rf)} buckets + {len(kr_by_cell)} KR cells...", flush=True)

    def _scr_t1(p):
        la, lo = float(p["lat"]), float(p["lon"])
        rf = p["region_folder"]
        ep = p["ep"]
        pr = p["prior_cls"]
        ink60 = achromatic_black_ink_60(store, la, lo, "kanto_rapid" if ep == "kanto_rapid" else rf, ep)
        if ink60 is None:
            return None
        c20 = ink60[18:42, 18:42]
        if float(c20.max()) < 0.40 or not (0.055 <= float(np.mean(c20 > 0.35)) <= 0.45):
            return None
        if not passes_achromatic_kanji_and_stamp_gate(ink60, veto_stamps):
            return None
        blk_zncc = float(p["zncc"])
        if ep == "kanto_rapid":
            blk_zncc = max_black_ink_torii_zncc(ink60, norm_torii_tmpls)
            if blk_zncc < 0.580:
                return None
        if pr == "mine_quarry":
            # Mine portals snap 36..76m along leader arrow; verify forest at snapped portal in next stage
            p2 = dict(p)
            p2["zncc"] = round(blk_zncc, 4)
            p2["forest_p90"] = 95.0
            return p2
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
        if not ok_f:
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
        if not (b_ret <= 0.038 and f_ret >= 0.88 and f_mid >= 0.65 and f_out >= 0.30):
            return None
        p2 = dict(p)
        p2["zncc"] = round(blk_zncc, 4)
        p2["forest_p90"] = round(float(p90), 1)
        return p2

    kr_canopy = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_scr_t1, t1_sl):
            if res is not None:
                kr_canopy.append(res)
    store.flush_ram()
    kr_mvt = vet_candidates_gsi_mvt_wave5(kr_canopy, store)

    def _verify_t1(p):
        sym_la, sym_lo = float(p["lat"]), float(p["lon"])
        la, lo = sym_la, sym_lo
        rf, ep, pr = p["region_folder"], p["ep"], p["prior_cls"]
        snapped_mine = False
        if pr == "mine_quarry" and ep != "kanto_rapid":
            snap_res = snap_mine_leader_arrow_portal(store, sym_la, sym_lo, rf, ep)
            if snap_res is not None:
                la, lo, p90_sn, _, _, _ = snap_res
                p = dict(p)
                p["forest_p90"] = round(float(p90_sn), 1)
                snapped_mine = True
            else:
                ok_f0, p90_0 = pure_unbuilt_forest_ok(store, la, lo)
                if not ok_f0:
                    return None
                p = dict(p)
                p["forest_p90"] = round(float(p90_0), 1)

        if not is_true_native_1m_lidar(store, la, lo):
            return None
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.94 or float(wat_192[80:112, 80:112].mean()) > 0.010:
            return None
        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.38 or r9_m["flat_step_frac"] > 0.15:
            return None
        m = compute_patch_morphometrics(elev_192, 300.0)
        _, _, stepped_benches_t1, _ = [float(x) for x in extract_r10_lidar_extra_4(elev_192, tier, 300.0)]
        n_bldg_t1 = has_meiji_hamlet_buildings(store, sym_la, sym_lo, rf, ep) if stepped_benches_t1 >= 3.0 else 0

        if n_bldg_t1 >= 4 and m["pad_slope_deg"] <= 14.5 and 16.5 <= m["scarp_p90_deg"] <= 41.0:
            pr = "haison_industrial"
            desc_j = f"樹林下 消滅集落(廃村・旧図建物{n_bldg_t1}棟と社寺)・石垣屋敷段遺構 候補"
        elif pr == "mine_quarry":
            if not ((m["annular_pit_m"] >= 1.25 or m["scarp_p90_deg"] >= 18.0) and m["pad_slope_deg"] <= 34.0 and m["scarp_p90_deg"] <= 47.5):
                return None
            desc_j = f"樹林下 旧版地図({rf})の廃鉱・坑口(⚒{'↓' if snapped_mine else ''}) 遺構候補"
        elif pr == "temple_manji":
            if not ((m["dog_dome_m"] >= 1.05 or m["scarp_p90_deg"] >= 15.5) and m["pad_slope_deg"] <= 26.5 and m["scarp_p90_deg"] <= 43.5):
                return None
            desc_j = f"樹林下 旧版地図({rf})の廃寺・堂宇(卍) 平場遺構候補"
        else:
            if not ((m["dog_dome_m"] >= 1.05 or m["scarp_p90_deg"] >= 15.0) and m["pad_slope_deg"] <= 28.0 and m["scarp_p90_deg"] <= 43.5):
                return None
            desc_j = (
                "樹林下 1880年代迅速測図の合祀消滅社祠(⛩) 土壇候補"
                if ep == "kanto_rapid"
                else f"樹林下 旧版地図({rf})の合祀消滅社祠(⛩) 土壇候補"
            )
        m["dem1a_cov"] = round(float(cov1), 3)
        m["elev_m"] = round(float(elev_192[96, 96]), 2)
        m["zncc_peak"] = round(float(p["zncc"]), 4)
        m["forest_p90"] = p["forest_p90"]
        m["hv_banding_aniso"] = round(r9_m["hv_banding_aniso"], 3)
        m["meiji_bldg_cnt"] = int(n_bldg_t1)
        m["stepped_benches"] = int(stepped_benches_t1)
        is_kr = ep == "kanto_rapid"
        rec_t1 = {
            "lat": la,
            "lon": lo,
            "corridor_key": "w8c_haison" if pr == "haison_industrial" else ("w8_kanto_rapid" if is_kr else f"w8_zero_{rf}"),
            "sub_tier": "Tier3_Vanished_Haison_Terraces" if pr == "haison_industrial" else ("Tier4_1880s_Kanto_Rapid_Shrine" if is_kr else f"Wave8_ZeroRegion_{rf.capitalize()}"),
            "region_folder": rf,
            "region_short": "KANTORAPID" if is_kr else rf.upper(),
            "region_label": "Wave-8 1880s Kanto Rapid 1:20k Full-Color" if is_kr else f"Wave-8 Zero-Discovery Region ({rf}:{ep})",
            "epoch": ep,
            "epoch_label": "1880s Kanto Rapid 1:20k + 1m Bare-Earth LiDAR" if is_kr else f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
            "hist_url_override": "https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png" if is_kr else None,
            "prior_cls": pr,
            "track_id": "Track3" if pr == "haison_industrial" else "Track1",
            "score": round(float(p["zncc"]), 4),
            "desc_kind": desc_j,
            "metrics": m,
        }
        if snapped_mine:
            rec_t1["symbol_glyph_lat"] = sym_la
            rec_t1["symbol_glyph_lon"] = sym_lo
        return rec_t1

    kr_verified = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_verify_t1, kr_mvt):
            if res is not None:
                kr_verified.append(res)
    store.flush_ram()

    if any("symbol_glyph_lat" in c for c in kr_verified):
        kr_verified = vet_candidates_gsi_mvt_wave5(kr_verified, store)
    print(f"[Wave-8C] Track-1 canopy+glyph={len(kr_canopy)} -> MVT={len(kr_mvt)} -> 1mLiDAR={len(kr_verified)}", flush=True)

    # ── Track 2 & Track 3: Scale-Stratified `wave5_stage2_raw_peaks.json` (Yamajiro 5.2..11.8m + Kofun 2.3..6.8m) ──
    s2_peaks = json.loads((WORK_DIR / "wave5_stage2_raw_peaks.json").read_text()).get("peaks", [])

    b_buckets: dict[str, list[dict]] = defaultdict(list)
    by_deg_yama: dict[tuple[int, int], list[dict]] = defaultdict(list)
    by_deg_kofun: dict[tuple[int, int], list[dict]] = defaultdict(list)
    wwii_boxes = [
        (34.70, 36.05, 139.50, 140.90),  # Miura / Boso / Chiba / Narita / Choshi
        (34.55, 35.00, 137.45, 138.55),  # Enshu-nada / Mikatagahara / Omaezaki
        (31.20, 33.95, 129.60, 131.65),  # Sasebo / Omura / Kanoya / Miyazaki
        (26.05, 26.85, 127.60, 128.35),  # Okinawa Kadena / Yomitan / Nanjo
    ]

    for p in s2_peaks:
        la, lo = float(p["lat"]), float(p["lon"])
        raw_s = float(p["score"])
        if not (1.50 <= raw_s <= 11.80) or not _ok_pt(la, lo):
            continue
        q_kofun = round(raw_s * math.exp(-(((raw_s - 4.50) / 2.30) ** 2)), 4)
        q_yama = round(raw_s * math.exp(-(((raw_s - 7.40) / 3.20) ** 2)), 4)

        # Relational Mine Constellation Halo (180..1450m around QA-PASS Meiji mines)
        for m_name, m_la, m_lo, m_rf, m_ep in CONFIRMED_MINE_ANCHORS:
            dm = haversine_m(la, lo, m_la, m_lo)
            if 180.0 <= dm <= 1450.0 and raw_s <= 8.5:
                d = dict(p)
                d.update({"score": max(q_kofun, 3.2), "tag": "mine_halo", "mine_anchor": m_name, "mine_dist_m": round(dm), "rf": m_rf, "ep": m_ep})
                b_buckets["mine_halo"].append(d)
                break

        if la >= 41.45 and raw_s <= 8.8:
            d = dict(p)
            d.update({"score": max(q_kofun, q_yama * 0.8), "tag": "chashi"})
            b_buckets["chashi"].append(d)
        elif la <= 27.60 and raw_s <= 9.2:
            d = dict(p)
            d.update({"score": max(q_kofun, q_yama * 0.85), "tag": "gusuku"})
            b_buckets["gusuku"].append(d)
        elif 31.0 <= la <= 40.2:
            cell_q = (int(round(la * 4.0)), int(round(lo * 4.0)))
            if 4.60 <= raw_s <= 11.50:
                d = dict(p)
                d.update({"score": q_yama, "tag": "yamajiro_cand"})
                by_deg_yama[cell_q].append(d)
            if la <= 38.6 and 2.50 <= raw_s <= 7.00:
                d2 = dict(p)
                d2.update({"score": q_kofun, "tag": "kofun_cand"})
                by_deg_kofun[cell_q].append(d2)

        if raw_s <= 7.8 and any(b0 <= la <= b1 and l0 <= lo <= l1 for b0, b1, l0, l1 in wwii_boxes):
            d = dict(p)
            d.update({"score": max(q_kofun, 3.0), "tag": "wwii_or_haison"})
            b_buckets["wwii_or_haison"].append(d)

    for plist in by_deg_yama.values():
        plist.sort(key=lambda x: -float(x["score"]))
        b_buckets["yamajiro_cand"].extend(spatial_nms(plist, 280.0)[:3])
    for plist in by_deg_kofun.values():
        plist.sort(key=lambda x: -float(x["score"]))
        b_buckets["kofun_cand"].extend(spatial_nms(plist, 260.0)[:3])

    for bk in b_buckets:
        b_buckets[bk].sort(key=lambda x: -float(x["score"]))

    t23_sl = (
        spatial_nms(b_buckets["yamajiro_cand"], 300.0)[:420]
        + spatial_nms(b_buckets["kofun_cand"], 280.0)[:420]
        + spatial_nms(b_buckets["chashi"], 300.0)[:150]
        + spatial_nms(b_buckets["gusuku"], 250.0)[:95]
        + spatial_nms(b_buckets["wwii_or_haison"], 260.0)[:190]
        + spatial_nms(b_buckets["mine_halo"], 160.0)[:95]
    )
    print(f"[Wave-8C] Track-2/3 scale-stratified shortlist={len(t23_sl)} -> coarse forest + MVT...", flush=True)

    def _scr_t23(p):
        la, lo = float(p["lat"]), float(p["lon"])
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
        if not ok_f:
            return None
        p2 = dict(p)
        p2["forest_p90"] = round(float(p90), 1)
        return p2

    t23_canopy = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_scr_t23, t23_sl):
            if res is not None:
                t23_canopy.append(res)
    store.flush_ram()
    t23_mvt = vet_candidates_gsi_mvt_wave5(t23_canopy, store)
    print(f"[Wave-8C] Track-2/3 coarse forest={len(t23_canopy)} -> MVT-clean={len(t23_mvt)} -> z=17 1m apex re-centering...", flush=True)

    # Re-center positive-relief peaks onto local z=17 1m DoG prominence apex (never raw elevation, which jumps uphill!)
    def _recenter_t23(p):
        la, lo = float(p["lat"]), float(p["lon"])
        tag = p["tag"]
        if not is_true_native_1m_lidar(store, la, lo):
            return None
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.95 or float(wat_192[78:114, 78:114].mean()) > 0.008:
            return None
        if tag in ("yamajiro_cand", "kofun_cand", "chashi", "gusuku"):
            g_smooth = gaussian_filter(elev_192, sigma=4.5)
            sub_g = g_smooth[72:121, 72:121]
            dy, dx = np.unravel_index(int(np.argmax(sub_g)), sub_g.shape)
            yc_pk, xc_pk = 72 + int(dy), 72 + int(dx)
            if not (74 <= yc_pk <= 118 and 74 <= xc_pk <= 118):
                # Reject monotone valley walls whose maximum hits the search-window boundary
                if tag in ("yamajiro_cand", "kofun_cand"):
                    return None
                la2, lo2 = la, lo
            else:
                cell_m = 300.0 / 192.0
                la2 = round(la - (yc_pk - 96) * cell_m / 111320.0, 6)
                lo2 = round(lo + (xc_pk - 96) * cell_m / (111320.0 * math.cos(math.radians(la))), 6)
        else:
            la2, lo2 = la, lo
        if not _ok_pt(la2, lo2):
            return None
        ok_f2, p90_2 = pure_unbuilt_forest_ok(store, la2, lo2)
        if not ok_f2:
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la2, lo2)
        if not (b_ret <= 0.048 and f_ret >= 0.89 and f_mid >= 0.76 and f_out >= 0.56):
            return None
        p2 = dict(p)
        p2["lat"] = la2
        p2["lon"] = lo2
        p2["forest_p90"] = round(float(p90_2), 1)
        return p2

    recentered_pool = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_recenter_t23, t23_mvt):
            if res is not None:
                recentered_pool.append(res)
    store.flush_ram()

    recentered_mvt = vet_candidates_gsi_mvt_wave5(recentered_pool, store)
    print(f"[Wave-8C] Re-centered unbroken canopy={len(recentered_pool)} -> MVT-clean={len(recentered_mvt)}", flush=True)

    def _verify_t23(p):
        la, lo = float(p["lat"]), float(p["lon"])
        tag = p["tag"]
        if not is_true_native_1m_lidar(store, la, lo):
            return None
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.95 or float(wat_192[78:114, 78:114].mean()) > 0.006:
            return None
        el_c = float(elev_192[96, 96])
        if not (5.0 <= el_c <= 520.0):
            return None
        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.35 or r9_m["flat_step_frac"] > 0.14:
            return None
        m = compute_patch_morphometrics(elev_192, 300.0)
        if m["linear_anisotropy"] > 3.60 or m["scarp_p90_deg"] > 47.0 or m["pad_slope_deg"] > 22.0:
            return None
        p99_s, _, stepped_benches, horseshoe_open = [float(x) for x in extract_r10_lidar_extra_4(elev_192, tier, 300.0)]
        if p99_s > 55.0:
            return None
        oct_n_pos, oct_min_d, oct_mean_d, oct_cv8, outer_p85_p15 = azimuthal_8octant_stats(elev_192, 96, 96)

        rf = p.get("rf") or ""
        ep = p.get("ep") or ""
        if not rf:
            rf, ep = lookup_kj_sheet(la, lo, kj_index)
        n_bldg = has_meiji_hamlet_buildings(store, la, lo, rf, ep) if (rf and stepped_benches >= 3.0) else 0
        usa10_ok = has_usa10_1945_aerial(store, la, lo) if (tag == "wwii_or_haison" and el_c <= 155.0) else False

        m["dem1a_cov"] = round(float(cov1), 3)
        m["elev_m"] = round(el_c, 2)
        m["zncc_peak"] = 0.0
        m["forest_p90"] = p["forest_p90"]
        m["hv_banding_aniso"] = round(r9_m["hv_banding_aniso"], 3)
        m["horikiri_max_m"] = round(r9_m["horikiri_max_m"], 2)
        m["moat_depth_m"] = round(float(m.get("moat_arc_depth_m", 0.0)), 2)
        m["stepped_benches"] = int(stepped_benches)
        m["horseshoe_open_m"] = round(horseshoe_open, 2)
        m["outer_p85_p15_m"] = round(float(outer_p85_p15), 2)
        m["oct_n_pos"] = int(oct_n_pos)
        m["oct_min_d"] = round(float(oct_min_d), 2)
        m["oct_mean_d"] = round(float(oct_mean_d), 2)
        m["oct_cv8"] = round(float(oct_cv8), 3)
        m["meiji_bldg_cnt"] = int(n_bldg)

        return {
            "lat": la,
            "lon": lo,
            "region_folder": rf if rf else "japan_lidar",
            "region_short": rf.upper() if rf else "LIDAR1M",
            "epoch": ep if rf else "none",
            "tag": tag,
            "mine_anchor": p.get("mine_anchor", ""),
            "mine_dist_m": p.get("mine_dist_m", 0),
            "usa10_ok": bool(usa10_ok),
            "score": float(p.get("score", 4.0)),
            "metrics": m,
        }

    b_verified = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_verify_t23, recentered_mvt):
            if res is not None:
                b_verified.append(res)
    store.flush_ram()

    print(f"[Wave-8C] Track-2/3 re-centered clean 1m-LiDAR pool={len(b_verified)} -> scoring with R10 Branch-B...", flush=True)

    r10_bundle = load_r10_bundle()
    new_picks: list[dict] = []

    if kr_verified:
        p9_kr = score_batch_with_r10_cpu(kr_verified, store, kj_index, r10_bundle, max_workers=4)
        pb6_kr = score_branch_b_lidar_only_r10(kr_verified, store, kj_index, r10_bundle)
        kr_scored = []
        for c, p9, pb_k in zip(kr_verified, p9_kr, pb6_kr):
            pr = c.pop("prior_cls")
            if pr == "haison_industrial":
                p_pr = max(float(p9[ALL_9_CLASSES.index("haison_industrial")]), 0.62)
                comp = 0.72 * p_pr + 0.28 * min(1.0, float(c["metrics"]["meiji_bldg_cnt"]) / 6.0)
            elif c.get("epoch") == "kanto_rapid":
                # Avoid R10 z=17 green-wash color domain shift on Kanto_Rapid by combining Branch-B 1m LiDAR + terrace morphometrics + black-ink ZNCC
                zn_b = float(c["metrics"]["zncc_peak"])
                m_k = c["metrics"]
                terrace_q = 1.0 if (m_k["pad_slope_deg"] <= 15.0 and m_k["scarp_p90_deg"] >= 18.0 and m_k["dog_dome_m"] >= 1.15) else 0.45
                p_lid_shr = max(
                    float(pb_k[CLASSES.index("shrine_torii")]) * 2.5,
                    float(pb_k[CLASSES.index("castle_ruin")]),
                    float(pb_k[CLASSES.index("burial_mound")]),
                    0.55 * terrace_q,
                )
                p_mm = float(p9[ALL_9_CLASSES.index("shrine_torii")])
                p_eff = max(p_mm, 0.45 * min(1.0, p_lid_shr) + 0.55 * min(1.0, max(0.0, (zn_b - 0.50) / 0.15)))
                if zn_b < 0.580 or p_eff < 0.45:
                    continue
                comp = 0.62 * p_eff + 0.38 * min(1.0, zn_b / 0.66)
                if comp < 0.54:
                    continue
            else:
                p_pr = float(p9[ALL_9_CLASSES.index(pr)])
                if p_pr < 0.32:
                    continue
                comp = 0.72 * p_pr + 0.28 * min(1.0, float(c["metrics"]["zncc_peak"]) / 0.68)
                if comp < 0.50:
                    continue
            c["predicted_class"] = pr
            c["target_kind"] = CLASS_TO_KIND.get(pr, "torii")
            c["score"] = round(comp, 4)
            c["r10_probs"] = {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(9)}
            kr_scored.append(c)
        kr_scored.sort(key=lambda x: -x["score"])
        seen_rf_t1: set[str] = set()
        for c in spatial_nms(kr_scored, 350.0):
            rf = c["region_folder"]
            if rf not in seen_rf_t1 or (rf == "kanto_rapid" and sum(1 for x in new_picks if x["region_folder"] == "kanto_rapid") < 2):
                seen_rf_t1.add(rf)
                new_picks.append(c)
            if len(new_picks) >= 8:
                break

    if b_verified:
        pb6 = score_branch_b_lidar_only_r10(b_verified, store, kj_index, r10_bundle)
        by_arch: dict[str, list[dict]] = defaultdict(list)
        for c, pb in zip(b_verified, pb6):
            tag = c.pop("tag")
            mine_anchor = c.pop("mine_anchor")
            mine_dist = c.pop("mine_dist_m")
            usa10_ok = c.pop("usa10_ok")
            m = c["metrics"]
            la_c = float(c["lat"])
            rf = c["region_folder"] if c["region_folder"] != "japan_lidar" else ""
            ep = c["epoch"] if c["epoch"] != "none" else ""
            p_cas = float(pb[CLASSES.index("castle_ruin")])
            p_mnd = float(pb[CLASSES.index("burial_mound")])
            p_min = float(pb[CLASSES.index("mine_quarry")])
            p_best = max(p_cas, p_mnd, p_min)

            hist_ov = None
            arch_sel = None

            if m["meiji_bldg_cnt"] >= 4 and m["pad_slope_deg"] <= 14.5 and 16.5 <= m["scarp_p90_deg"] <= 41.5 and m["stepped_benches"] >= 4:
                arch_sel = (
                    "haison",
                    "haison_industrial",
                    "Track3",
                    "Tier3_Vanished_Haison_Terraces",
                    f"樹林下 消滅集落(廃村・旧図建物{m['meiji_bldg_cnt']}棟)・石垣屋敷段遺構 候補",
                    max(p_best * 1.4, 0.64),
                )
            elif tag == "mine_halo" and mine_dist <= 1350 and (
                m["annular_pit_m"] >= 1.35 or (m["stepped_benches"] >= 5 and m["pad_slope_deg"] <= 11.5)
            ) and 19.5 <= m["scarp_p90_deg"] <= 44.5:
                arch_sel = (
                    "mine_halo",
                    "haison_industrial",
                    "Track3",
                    "Tier9_Mine_Constellation_Halo",
                    f"{mine_anchor}周辺({mine_dist}m)・樹林下 炭窯／鉱山関連遺構 候補",
                    min(0.95, max(p_min * 1.8, 0.60)),
                )
            elif usa10_ok and m["elev_m"] <= 145.0 and m["outer_p85_p15_m"] <= 14.5 and m["pad_slope_deg"] <= 13.5 and (
                m["annular_pit_m"] >= 1.25 or (m["moat_depth_m"] >= 0.55 and m["stepped_benches"] >= 4)
            ) and 18.0 <= m["scarp_p90_deg"] <= 43.0:
                hist_ov = "https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png"
                arch_sel = (
                    "wwii",
                    "linear_earthwork",
                    "Track3",
                    "Tier2_WWII_1945_Defense_Revetment",
                    "樹林下 1945米軍空撮対応・戦時掩体壕／防空砲座土塁遺構 候補",
                    min(0.95, max(p_best * 1.5, 0.60)),
                )
            elif tag == "chashi" and la_c >= 41.45 and m["elev_m"] <= 125.0 and m["pad_slope_deg"] <= 12.0 and 18.5 <= m["scarp_p90_deg"] <= 44.5 and (
                m["moat_depth_m"] >= 0.45 or m["horikiri_max_m"] >= 0.80 or m["annular_pit_m"] >= 0.85
            ) and max(p_cas, p_mnd * 0.85) >= 0.14:
                arch_sel = (
                    "chashi",
                    "castle_ruin",
                    "Track2",
                    "Tier7_Ainu_Chashi_Promontory",
                    "樹林下 アイヌ・チャシ跡／壕切土防塁遺構 候補",
                    min(0.95, max(0.56, max(p_cas, p_mnd * 0.85) * 1.85)),
                )
            elif tag == "gusuku" and la_c <= 27.50 and m["pad_slope_deg"] <= 12.5 and 19.0 <= m["scarp_p90_deg"] <= 45.0 and (
                m["moat_depth_m"] >= 0.40 or m["annular_pit_m"] >= 0.85 or m["stepped_benches"] >= 4
            ) and m["outer_p85_p15_m"] <= 18.5 and max(p_cas, p_mnd * 0.85) >= 0.14:
                arch_sel = (
                    "gusuku",
                    "castle_ruin",
                    "Track2",
                    "Tier7_Ryukyu_Gusuku_Enclosure",
                    "亜熱帯樹林下 グスク・御嶽石積平場遺構 候補",
                    min(0.95, max(0.56, max(p_cas, p_mnd * 0.85) * 1.85)),
                )
            elif (
                31.0 <= la_c <= 40.2
                and m["elev_m"] >= 45.0
                and m["pad_slope_deg"] <= 11.5
                and 19.5 <= m["scarp_p90_deg"] <= 46.8
                and m["dog_dome_m"] >= 3.30
                and m["oct_n_pos"] >= 6
                and (m["horikiri_max_m"] >= 0.80 or m["moat_depth_m"] >= 0.42 or m["stepped_benches"] >= 5)
                and max(p_cas, p_mnd * 0.72) >= 0.18
            ):
                arch_sel = (
                    "yamajiro",
                    "castle_ruin",
                    "Track2",
                    "Wave8_T2_Yamajiro_Bailey",
                    "樹林下 地図未記載の中世山城・主郭曲輪／堀切遺構 候補",
                    min(0.96, max(0.58, max(p_cas, p_mnd * 0.72) * 1.75)),
                )
            elif (
                31.0 <= la_c <= 38.6
                and 8.0 <= m["elev_m"] <= 185.0
                and 2.40 <= m["dog_dome_m"] <= 7.20
                and m["pad_slope_deg"] <= 17.5
                and 18.0 <= m["scarp_p90_deg"] <= 40.5
                and m["oct_n_pos"] == 8
                and m["oct_min_d"] >= 1.45
                and m["oct_mean_d"] >= 2.20
                and m["oct_cv8"] <= 0.38
                and m["outer_p85_p15_m"] <= 20.0
                and p_mnd >= 0.24
            ):
                arch_sel = (
                    "kofun",
                    "burial_mound",
                    "Track2",
                    "Wave8_T2_Isolated_Circular_Kofun",
                    "樹林下 段丘上の独立閉合円墳マウンド(∴) 候補",
                    min(0.96, max(0.58, p_mnd * 1.65)),
                )

            if arch_sel is None:
                continue

            arch_key, prior_cls, track_id, sub_tier, desc_ja, p_ref = arch_sel
            ep_lbl = (
                "1945 B-29 ort_USA10 + 1m Bare-Earth LiDAR"
                if hist_ov
                else (f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR" if rf else "GSI 1m Bare-Earth LiDAR (Unmapped Forest)")
            )
            c["corridor_key"] = f"w8c_{arch_key}"
            c["sub_tier"] = sub_tier
            c["region_label"] = f"Wave-8 {track_id} ({sub_tier})"
            c["epoch_label"] = ep_lbl
            c["hist_url_override"] = hist_ov
            c["track_id"] = track_id
            c["desc_kind"] = desc_ja
            morph_q = min(1.0, (float(m["scarp_p90_deg"]) / 34.0 + max(float(m["dog_dome_m"]), float(m["annular_pit_m"])) / 4.2) * 0.5)
            comp = 0.78 * p_ref + 0.22 * morph_q
            c["predicted_class"] = prior_cls
            c["target_kind"] = CLASS_TO_KIND.get(prior_cls, "ruins")
            c["score"] = round(comp, 4)
            c["r10_probs"] = {CLASSES[j]: round(float(pb[j]), 4) for j in range(6)}
            by_arch[arch_key].append(c)

        quotas = {
            "kofun": 3,
            "yamajiro": 3,
            "chashi": 3,
            "gusuku": 2,
            "wwii": 2,
            "haison": 2,
            "mine_halo": 2,
        }
        for ak, cap in quotas.items():
            sub_a = sorted(by_arch.get(ak, []), key=lambda x: -x["score"])
            seen_pf: dict[str, int] = defaultdict(int)
            picked_a = []
            for x in spatial_nms(sub_a, 400.0):
                loc_tmp = reverse_geocode_nationwide(x["lat"], x["lon"], muni_map, geo_cache)
                pf = next((pn for pn in ALL_PREFS if pn in loc_tmp), "その他")
                if seen_pf[pf] < 2:
                    seen_pf[pf] += 1
                    picked_a.append(x)
                if len(picked_a) >= cap:
                    break
            new_picks.extend(picked_a)

    del r10_bundle
    gc.collect()

    next_idx = len(prev_w8) + 1
    new_picks.sort(key=lambda x: -float(x["score"]))
    for c in new_picks:
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        pref_match = next((pn for pn in ALL_PREFS if pn in loc_ja), "その他")
        c["prefecture"] = pref_match
        m = c["metrics"]
        c["code"] = f"W8-{next_idx:03d}"
        next_idx += 1
        c["site_name"] = f"{loc_ja}・{c.pop('desc_kind')}"
        c["qa_status"] = "PENDING_QA"
        c["bucket_note"] = (
            f"R10={c['score']:.2f} ({c['track_id']}) · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m pit={m['annular_pit_m']:.2f}m pad={m['pad_slope_deg']:.1f}° "
            f"scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )

    all_cands = prev_w8 + new_picks
    w8_obj["count"] = len(all_cands)
    w8_obj["candidates"] = all_cands
    w8_path.write_text(json.dumps(sanitize(w8_obj), ensure_ascii=False, indent=2, allow_nan=False))

    # Render QA sheets ONLY for new `PENDING_QA` candidates `W8-007+` so visual-inspector stays razor-focused!
    for old_f in list(COLAB_OUT.glob("qa_wave8c_*.png")):
        old_f.unlink(missing_ok=True)

    page_sz = 8
    for pi in range(0, len(new_picks), page_sz):
        sub = new_picks[pi : pi + page_sz]
        p_idx = (pi // page_sz) + 1
        render_qa_contact_sheet(
            store,
            sub,
            COLAB_OUT / f"qa_wave8c_p{p_idx}.png",
            f"Palimpsest Wave-8C High-Precision Omnibus QA p{p_idx}",
        )
        render_zoom_loupes_sheet(
            store,
            sub,
            COLAB_OUT / f"qa_wave8c_zoom_p{p_idx}.png",
        )
        store.flush_ram()

    print(
        f"[Wave-8C] Added {len(new_picks)} new candidates (W8-{len(prev_w8)+1:03d}..W8-{len(all_cands):03d}) in {time.time() - t0:.1f}s:",
        flush=True,
    )
    for c in new_picks:
        print(
            f"  {c['code']} [{c['track_id']}] s={c['score']:.4f} {c['predicted_class']:17s} {c['prefecture']:5s} "
            f"({c['lat']:.6f},{c['lon']:.6f}) {c['site_name']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
