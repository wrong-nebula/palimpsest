"""Wave-8B Targeted Archetype Supplement (`sweep_wave8b_archetypes_supplement.py`).

Completes any under-sampled archetypes in `wave8_omnibus_detections.json` by fixing the
map-free `gazo1` contamination on pure `1 m` LiDAR monuments (scoring map-free candidates
strictly via Round-10's pure `Branch B` `1 m` Bare-Earth LiDAR specialist `0.50 * nn_lidar + 0.50 * tab_lidar`)
and scanning the remaining uninspected `1880s Kanto_Rapid` (`1:20k` full-color) `⛩` slice:
  - Track 1B: `1880s Kanto_Rapid` (`1:20,000` full-color) pre-Jinja-Gōshi abolished village `⛩` shrines.
  - Track 2A: Hokkaidō & N. Tōhoku (`lat >= 40.3°N`) Ainu *Chashi* trench-cut promontories (`チャシ跡`).
  - Track 2B: Medieval *Yamajiro* mountain castle baileys (`⛫`, `raw_s = 7.21..14.0` skipped by Wave-5).
  - Track 3B: WWII `1945` `ort_USA10` B-29 aerial + `1 m` LiDAR defense revetments / flak pits (`掩体壕`/`砲座`).
  - Track 3C: Relational Meiji Mine Constellation Halo (`260–1,400 m` around confirmed QA-PASS Meiji mines).

Also renders a high-zoom 3-column (`4x Historical/1945 Map Loupe | 210m 1m-LiDAR Imhof RRIM | Modern z18 Canopy`)
inspection grid (`qa_wave8_zoom_loupes_p*.png`) alongside `qa_wave8_p*.png` for strict Stage-1 `visual-inspector` QA.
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
from PIL import Image, ImageDraw
import torch

torch.set_num_threads(2)

import sweep_wave5_exhaustive_japan as sw5
from render_x_cards import render_imhof_lidar_rect
from sweep_all_todo_tiers import (
    COLAB_OUT,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_wave2_blind import CLASS_TO_KIND, WORK_DIR, load_exclusion_sets, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, pure_unbuilt_forest_ok, reverse_geocode_nationwide
from sweep_wave4c_precision_japan import _near_any, azimuthal_8octant_stats
from sweep_wave5_exhaustive_japan import RAMTileStore, vet_candidates_gsi_mvt_wave5
from sweep_wave7_zero_regions_japan import (
    ALL_PREFS,
    build_wave6_kanji_veto_stamps,
    passes_kanji_column_and_stamp_gate,
)
from sweep_wave8_omnibus_japan import (
    CONFIRMED_MINE_ANCHORS,
    has_usa10_1945_aerial,
    lookup_kj_sheet,
)
from train_multimodal_r5 import CLASSES, extract_lidar_morphology_features, haversine_m, render_rrim_and_dem_grid
from train_multimodal_r6 import DualBranchR6Net, extract_concentric_resnet18_features, extract_r6_extra_lidar_features
from train_multimodal_r7 import extract_r7_extra_lidar_features
from train_multimodal_r8 import ALL_9_CLASSES
from train_multimodal_r9 import (
    compute_concentric_canopy_features,
    compute_moat_horikiri_banding_metrics,
    extract_r9_extra_14,
)
from train_multimodal_r10 import (
    extract_r10_lidar_extra_4,
    load_r10_bundle,
    score_batch_with_r10_cpu,
)

sw5.DISK_MIN_FREE_GIB = 3.5


def score_branch_b_lidar_only_r10(
    cands: list[dict],
    store: RAMTileStore,
    kj_index: dict,
    r10_bundle: dict,
) -> np.ndarray:
    """Return `(N, 6)` pure `Branch B` (`0.50 * nn_lidar + 0.50 * tab_lidar`) 1m-LiDAR probabilities."""
    n = len(cands)
    if n == 0:
        return np.zeros((0, 6), dtype=np.float32)
    device = torch.device("cpu")

    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    lidar_f = np.zeros((n, r10_bundle["lidar_morph_dim"]), dtype=np.float32)

    def _ex(idx_c):
        i, c = idx_c
        la, lo = float(c["lat"]), float(c["lon"])
        rr_u, elev_192, wat_192, dem_tier, dem1a_cov = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        lf43 = extract_lidar_morphology_features(elev_192, wat_192, dem_tier, dem1a_cov, span_m=300.0)
        lf_r6 = extract_r6_extra_lidar_features(elev_192, dem_tier, span_m=300.0)
        lf_r7 = extract_r7_extra_lidar_features(elev_192, dem_tier, span_m=300.0)
        r9_ex14 = extract_r9_extra_14(store, la, lo, elev_192, dem_tier)
        r10_ex4 = extract_r10_lidar_extra_4(elev_192, dem_tier, span_m=300.0)
        lf79 = np.concatenate([lf43, lf_r6, lf_r7, r9_ex14, r10_ex4], axis=0)
        return i, rr_u, lf79

    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, rr_u, lf in ex.map(_ex, enumerate(cands)):
            rrim_u8[i] = rr_u
            lidar_f[i] = lf
    store.flush_ram()

    v_rrim = extract_concentric_resnet18_features(rrim_u8, device=device, flip_inv=True)
    v_ctx_dummy = np.zeros_like(v_rrim)
    del rrim_u8
    gc.collect()

    probs_b = np.zeros((n, 6), dtype=np.float32)
    folds = r10_bundle["folds"]
    for fb in folds:
        d_map = int(fb["sc_map_mean"].shape[0])
        f_map_zero = np.zeros((n, d_map), dtype=np.float32)
        f_lid_sc = np.clip((lidar_f - fb["sc_lid_mean"]) / np.maximum(fb["sc_lid_scale"], 1e-6), -6.0, 6.0).astype(np.float32)

        net = DualBranchR6Net(d_map, lidar_f.shape[1]).to(device)
        net.load_state_dict(fb["state_dict"])
        net.eval()
        with torch.no_grad():
            out = net(
                torch.from_numpy(glyph_4ch),
                torch.from_numpy(v_ctx_dummy),
                torch.from_numpy(f_map_zero),
                torch.from_numpy(v_rrim),
                torch.from_numpy(f_lid_sc),
            )
            p_nn_lid = torch.sigmoid(out["logits_lidar"]).numpy()

        p_tab_lid = np.zeros((n, 6), dtype=np.float32)
        for ci, pair in enumerate(fb["lid_tab_models"]):
            if pair is not None and pair[0] is not None and pair[1] is not None:
                p_tab_lid[:, ci] = (0.50 * pair[0].predict_proba(lidar_f)[:, 1] + 0.50 * pair[1].predict_proba(lidar_f)[:, 1]).astype(np.float32)

        probs_b += 0.50 * p_nn_lid + 0.50 * p_tab_lid
        del net
        gc.collect()

    return (probs_b / float(len(folds))).astype(np.float32)


def render_zoom_loupes_sheet(store: RAMTileStore, cands: list[dict], out_png: Path) -> None:
    """Render high-zoom 3-panel (`Historical/1945 Glyph Loupe | 210m Neutral Gray 1m-LiDAR | Modern z18 Ortho`) strip."""
    row_h = 236
    col_w = 260
    W = col_w * 3 + 40
    H = row_h * len(cands) + 24
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    drw = ImageDraw.Draw(canvas)

    for idx, c in enumerate(cands):
        y0 = 12 + idx * row_h
        la, lo = float(c["lat"]), float(c["lon"])
        sym_la = float(c.get("symbol_glyph_lat", la))
        sym_lo = float(c.get("symbol_glyph_lon", lo))
        rf, ep = c.get("region_folder", ""), c.get("epoch", "")
        h_ov = c.get("hist_url_override")

        if ep == "kanto_rapid" or (h_ov and "Kanto_Rapid" in h_ov):
            h_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            zh, sz = 16, 88
        elif h_ov and "ort_USA10" in h_ov:
            h_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png"
            zh, sz = 17, 180
        elif rf and ep and ep != "none" and rf != "japan_lidar":
            zh = 16 if ep in ("2man", "00") else 15
            sz = 84 if zh == 16 else 52
            h_fn = lambda z, x, y, rf=rf, ep=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"
        else:
            h_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png"
            zh, sz = 16, 150

        h_arr = store.crop_xyz_rgb(h_fn, sym_la, sym_lo, zh, sz)
        h_im = Image.fromarray(h_arr).resize((244, 198), Image.Resampling.NEAREST if sz <= 90 else Image.Resampling.BICUBIC)
        d_h = ImageDraw.Draw(h_im)
        d_h.ellipse((122 - 22, 99 - 22, 122 + 22, 99 + 22), outline=(225, 55, 45), width=2)

        elev_210 = store.crop_dem_elev("dem1a_png", 17, la, lo, span_m=210.0)
        if elev_210 is None or not np.isfinite(elev_210).any():
            _, elev_210, _, _, _ = render_rrim_and_dem_grid(store, la, lo, span_m=210.0, strict_1m=True)
        lid_rgb = render_imhof_lidar_rect(elev_210, span_m=210.0, out_w=244, out_h=198)
        lid_im = Image.fromarray(lid_rgb)
        d_l = ImageDraw.Draw(lid_im)
        d_l.ellipse((122 - 24, 99 - 24, 122 + 24, 99 + 24), outline=(240, 144, 78), width=2)

        or_arr = store.crop_xyz_rgb(
            lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
            la,
            lo,
            18,
            260,
        )
        if float(or_arr.std()) < 4.0:
            or_arr = store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
                la,
                lo,
                17,
                220,
            )
        or_im = Image.fromarray(or_arr).resize((244, 198), Image.Resampling.BICUBIC)
        d_o = ImageDraw.Draw(or_im)
        d_o.ellipse((122 - 24, 99 - 24, 122 + 24, 99 + 24), outline=(90, 220, 165), width=2)

        canvas.paste(h_im, (14, y0 + 26))
        canvas.paste(lid_im, (14 + col_w, y0 + 26))
        canvas.paste(or_im, (14 + col_w * 2, y0 + 26))
        m = c["metrics"]
        hdr = (
            f"{c['code']} [{c['track_id']}] {c['predicted_class']} s={c['score']:.3f} ({la:.5f},{lo:.5f}) "
            f"dome={m.get('dog_dome_m',0):.2f}m pit={m.get('annular_pit_m',0):.2f}m pad={m.get('pad_slope_deg',0):.1f}deg scarp={m.get('scarp_p90_deg',0):.1f}deg"
        )
        drw.text((14, y0 + 5), hdr, fill=(235, 238, 245))

    canvas.save(out_png, format="PNG", optimize=True)


def main() -> None:
    t0 = time.time()
    store = RAMTileStore(max_mem_items=140)
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    w8_path = COLAB_OUT / "wave8_omnibus_detections.json"
    w8_obj = json.loads(w8_path.read_text())
    base_cands = w8_obj.get("candidates", [])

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
                pts = [(float(c["lat"]), float(c["lon"]))]
                if c.get("qa_status") == "FAIL":
                    veto_pts.extend(pts)
                else:
                    known_pts.extend(pts)
    for c in base_cands:
        known_pts.append((float(c["lat"]), float(c["lon"])))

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
        return not (_near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 75.0))

    # 1. Scan Kanto_Rapid 1880s 1:20k uninspected high-ZNCC peaks
    veto_stamps = build_wave6_kanji_veto_stamps(store)
    kr_peaks = json.loads((WORK_DIR / "wave5_stage1_raw_peaks.json").read_text()).get("peaks", [])
    kr_clean = []
    for p in kr_peaks:
        la, lo = float(p["lat"]), float(p["lon"])
        if float(p["zncc"]) >= 0.625 and _in_z15(la, lo) and _ok_pt(la, lo):
            d = dict(p)
            d["sym_cls"] = "shrine_torii"
            kr_clean.append(d)
    kr_sl = spatial_nms(kr_clean, 220.0)[80:440]

    kr_canopy = []
    def _scr_kr(p):
        la, lo = float(p["lat"]), float(p["lon"])
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
        if not ok_f:
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
        if b_ret <= 0.02 and f_ret >= 0.92 and f_mid >= 0.82 and f_out >= 0.60:
            if passes_kanji_column_and_stamp_gate(store, la, lo, "kanto_rapid", "kanto_rapid", veto_stamps):
                p2 = dict(p)
                p2["forest_p90"] = round(float(p90), 1)
                return p2
        return None

    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_scr_kr, kr_sl):
            if res is not None:
                kr_canopy.append(res)
    store.flush_ram()
    kr_mvt = vet_candidates_gsi_mvt_wave5(kr_canopy, store)

    kr_verified = []
    for p in kr_mvt:
        la, lo = float(p["lat"]), float(p["lon"])
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.95 or float(wat_192[80:112, 80:112].mean()) > 0.01:
            continue
        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.38 or r9_m["flat_step_frac"] > 0.15:
            continue
        m = compute_patch_morphometrics(elev_192, 300.0)
        if m["scarp_p90_deg"] > 44.0 or not (m["dog_dome_m"] >= 1.15 or (m["pad_slope_deg"] <= 22.0 and m["scarp_p90_deg"] >= 14.0)):
            continue
        m["dem1a_cov"] = round(float(cov1), 3)
        m["elev_m"] = round(float(elev_192[96, 96]), 2)
        m["zncc_peak"] = round(float(p["zncc"]), 4)
        m["forest_p90"] = p["forest_p90"]
        m["hv_banding_aniso"] = round(r9_m["hv_banding_aniso"], 3)
        kr_verified.append(
            {
                "lat": la,
                "lon": lo,
                "corridor_key": "w8_kanto_rapid",
                "sub_tier": "Tier4_1880s_Kanto_Rapid_Shrine",
                "region_folder": "kanto_rapid",
                "region_short": "KANTORAPID",
                "region_label": "Wave-8 1880s Kanto Rapid 1:20k Full-Color",
                "epoch": "kanto_rapid",
                "epoch_label": "1880s Kanto Rapid 1:20k + 1m Bare-Earth LiDAR",
                "hist_url_override": "https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png",
                "prior_cls": "shrine_torii",
                "track_id": "Track1",
                "score": round(float(p["zncc"]), 4),
                "desc_kind": "樹林下 1880年代迅速測図の合祀消滅社祠(⛩) 土壇候補",
                "metrics": m,
            }
        )

    # 2. Scan targeted Pure-LiDAR Branch-B Archetypes: Hokkaido Chashi + Medieval Yamajiro + WWII 1945 + Mine Halo
    s2_peaks = json.loads((WORK_DIR / "wave5_stage2_raw_peaks.json").read_text()).get("peaks", [])
    chashi_p, yama_p, wwii_p, mine_p = [], [], [], []
    wwii_boxes = [
        (34.60, 36.10, 139.45, 140.90),
        (34.55, 35.05, 137.45, 138.65),
        (31.15, 33.95, 129.55, 131.65),
        (26.05, 26.85, 127.60, 128.35),
    ]
    for p in s2_peaks:
        la, lo = float(p["lat"]), float(p["lon"])
        rs = float(p["score"])
        if not _ok_pt(la, lo):
            continue
        for m_name, m_la, m_lo, m_rf, m_ep in CONFIRMED_MINE_ANCHORS:
            dm = haversine_m(la, lo, m_la, m_lo)
            if 220.0 <= dm <= 1650.0 and 1.9 <= rs <= 12.5:
                d = dict(p)
                d.update({"tag": "mine_halo", "mine_anchor": m_name, "mine_dist_m": round(dm), "rf": m_rf, "ep": m_ep})
                mine_p.append(d)
                break
        if la >= 41.45 and 2.45 <= rs <= 5.85:
            d = dict(p)
            d["tag"] = "chashi"
            chashi_p.append(d)
        elif 7.22 <= rs <= 9.60 and 31.0 <= la <= 40.8:
            d = dict(p)
            d["tag"] = "yamajiro"
            yama_p.append(d)
        elif 2.35 <= rs <= 5.45 and any(b0 <= la <= b1 and l0 <= lo <= l1 for b0, b1, l0, l1 in wwii_boxes):
            d = dict(p)
            d["tag"] = "wwii"
            wwii_p.append(d)

    sub_pool = (
        spatial_nms(chashi_p, 250.0)[:200]
        + spatial_nms(yama_p, 280.0)[:220]
        + spatial_nms(wwii_p, 250.0)[:200]
        + spatial_nms(mine_p, 180.0)[:90]
    )

    def _scr_b(p):
        la, lo = float(p["lat"]), float(p["lon"])
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
        if not ok_f:
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
        if b_ret <= 0.016 and f_ret >= 0.94 and f_mid >= 0.85 and f_out >= 0.66:
            p2 = dict(p)
            p2["forest_p90"] = round(float(p90), 1)
            return p2
        return None

    b_canopy = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_scr_b, sub_pool):
            if res is not None:
                b_canopy.append(res)
    store.flush_ram()
    b_mvt = vet_candidates_gsi_mvt_wave5(b_canopy, store)

    b_verified = []
    for p in b_mvt:
        la, lo = float(p["lat"]), float(p["lon"])
        tag = p["tag"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.97 or float(wat_192[78:114, 78:114].mean()) > 0.008:
            continue
        el_c = float(elev_192[96, 96])
        if not (8.0 <= el_c <= 820.0):
            continue
        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.34 or r9_m["flat_step_frac"] > 0.13:
            continue
        m = compute_patch_morphometrics(elev_192, 300.0)
        if m["scarp_p90_deg"] > 44.5:
            continue
        p99_s, _, stepped_benches, horseshoe_open = [float(x) for x in extract_r10_lidar_extra_4(elev_192, tier, 300.0)]
        if p99_s > 52.5:
            continue
        oct_n_pos, _, _, _, _ = azimuthal_8octant_stats(elev_192, 96, 96)

        rf = p.get("rf") or ""
        ep = p.get("ep") or ""
        if not rf:
            rf, ep = lookup_kj_sheet(la, lo, kj_index)
        hist_ov = None

        if tag == "chashi":
            has_trench = (r9_m["horikiri_max_m"] >= 1.05 or r9_m["moat_depth_m"] >= 0.65 or m["annular_pit_m"] >= 1.25)
            if not (el_c <= 260.0 and has_trench and m["pad_slope_deg"] <= 15.5 and 16.5 <= m["scarp_p90_deg"] <= 43.0 and m["dog_dome_m"] >= 1.55):
                continue
            prior_cls = "castle_ruin"
            track_id = "Track2"
            sub_tier = "Tier7_Ainu_Chashi_Promontory"
            desc_ja = "樹林下 アイヌ・チャシ跡／壕切土防塁遺構 候補"
        elif tag == "yamajiro":
            if not (
                m["pad_slope_deg"] <= 13.5
                and 22.5 <= m["scarp_p90_deg"] <= 43.5
                and m["dog_dome_m"] >= 2.8
                and (r9_m["horikiri_max_m"] >= 1.20 or stepped_benches >= 2.0)
                and oct_n_pos >= 6
            ):
                continue
            prior_cls = "castle_ruin"
            track_id = "Track2"
            sub_tier = "Wave8_T2_Yamajiro_Bailey"
            desc_ja = "樹林下 地図未記載の中世山城・主郭曲輪／堀切遺構 候補"
        elif tag == "wwii":
            if not (
                el_c <= 195.0
                and horseshoe_open >= 0.70
                and (m["annular_pit_m"] >= 1.35 or r9_m["moat_depth_m"] >= 0.75)
                and 17.5 <= m["scarp_p90_deg"] <= 41.5
            ):
                continue
            if not has_usa10_1945_aerial(store, la, lo):
                continue
            hist_ov = "https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png"
            prior_cls = "linear_earthwork"
            track_id = "Track3"
            sub_tier = "Tier2_WWII_1945_Defense_Revetment"
            desc_ja = "樹林下 1945米軍空撮対応・戦時掩体壕／防空砲座土塁遺構 候補"
        elif tag == "mine_halo":
            if not ((m["annular_pit_m"] >= 1.50 or m["dog_dome_m"] >= 2.0) and m["scarp_p90_deg"] >= 18.5 and m["pad_slope_deg"] <= 20.0):
                continue
            prior_cls = "haison_industrial"
            track_id = "Track3"
            sub_tier = "Tier9_Mine_Constellation_Halo"
            desc_ja = f"{p['mine_anchor']}周辺({p['mine_dist_m']}m)・樹林下 炭窯／鉱山関連平場遺構 候補"
        else:
            continue

        m["dem1a_cov"] = round(float(cov1), 3)
        m["elev_m"] = round(el_c, 2)
        m["zncc_peak"] = 0.0
        m["forest_p90"] = p["forest_p90"]
        m["hv_banding_aniso"] = round(r9_m["hv_banding_aniso"], 3)
        m["horikiri_max_m"] = round(r9_m["horikiri_max_m"], 2)
        m["stepped_benches"] = int(stepped_benches)
        m["horseshoe_open_m"] = round(horseshoe_open, 2)
        ep_lbl = (
            "1945 B-29 ort_USA10 + 1m Bare-Earth LiDAR"
            if hist_ov
            else (f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR" if rf else "GSI 1m Bare-Earth LiDAR (Unmapped Forest)")
        )
        b_verified.append(
            {
                "lat": la,
                "lon": lo,
                "corridor_key": f"w8b_{tag}",
                "sub_tier": sub_tier,
                "region_folder": rf if rf else "japan_lidar",
                "region_short": rf.upper() if rf else "LIDAR1M",
                "region_label": f"Wave-8 {track_id} ({sub_tier})",
                "epoch": ep if rf else "none",
                "epoch_label": ep_lbl,
                "hist_url_override": hist_ov,
                "prior_cls": prior_cls,
                "tag": tag,
                "track_id": track_id,
                "score": float(p.get("score", 5.0)),
                "desc_kind": desc_ja,
                "metrics": m,
            }
        )

    print(f"[Wave-8B] Verified Kanto_Rapid={len(kr_verified)}, Pure-LiDAR/Archetype={len(b_verified)}", flush=True)

    r10_bundle = load_r10_bundle()
    new_picks: list[dict] = []

    if kr_verified:
        p9_kr = score_batch_with_r10_cpu(kr_verified, store, kj_index, r10_bundle, max_workers=6)
        kr_scored = []
        for c, p9 in zip(kr_verified, p9_kr):
            p_sh = float(p9[ALL_9_CLASSES.index("shrine_torii")])
            if p_sh < 0.28:
                continue
            comp = 0.72 * p_sh + 0.28 * min(1.0, float(c["metrics"]["zncc_peak"]) / 0.70)
            if comp < 0.45:
                continue
            c.pop("prior_cls", None)
            c["predicted_class"] = "shrine_torii"
            c["target_kind"] = "torii"
            c["score"] = round(comp, 4)
            c["r10_probs"] = {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(9)}
            kr_scored.append(c)
        kr_scored.sort(key=lambda x: -x["score"])
        new_picks.extend(spatial_nms(kr_scored, 300.0)[:2])

    if b_verified:
        pb6 = score_branch_b_lidar_only_r10(b_verified, store, kj_index, r10_bundle)
        by_tag: dict[str, list[dict]] = defaultdict(list)
        for c, pb in zip(b_verified, pb6):
            tag = c.pop("tag")
            prior_cls = c.pop("prior_cls")
            m = c["metrics"]
            p_cas = float(pb[CLASSES.index("castle_ruin")])
            p_mnd = float(pb[CLASSES.index("burial_mound")])
            p_min = float(pb[CLASSES.index("mine_quarry")])
            p_best_b = max(p_cas, p_mnd, p_min)
            if tag in ("chashi", "yamajiro") and p_cas < 0.34:
                continue
            if tag in ("wwii", "mine_halo") and p_best_b < 0.24:
                continue
            morph_q = min(1.0, (float(m["scarp_p90_deg"]) / 34.0 + max(float(m["dog_dome_m"]), float(m["annular_pit_m"])) / 3.8) * 0.5)
            p_ref = p_cas if tag in ("chashi", "yamajiro") else p_best_b
            comp = 0.68 * p_ref + 0.32 * morph_q
            c["predicted_class"] = prior_cls
            c["target_kind"] = CLASS_TO_KIND.get(prior_cls, "ruins")
            c["score"] = round(comp, 4)
            c["r10_probs"] = {CLASSES[j]: round(float(pb[j]), 4) for j in range(6)}
            by_tag[tag].append(c)

        for tg, cap in (("chashi", 2), ("yamajiro", 3), ("wwii", 2), ("mine_halo", 2)):
            sub_t = sorted(by_tag.get(tg, []), key=lambda x: -x["score"])
            new_picks.extend(spatial_nms(sub_t, 300.0)[:cap])

    del r10_bundle
    gc.collect()

    for c in new_picks:
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        pref_match = "その他"
        for p_name in ALL_PREFS:
            if p_name in loc_ja:
                pref_match = p_name
                break
        c["prefecture"] = pref_match
        m = c["metrics"]
        c["site_name"] = f"{loc_ja}・{c.pop('desc_kind')}"
        c["qa_status"] = "PENDING_QA"
        c["bucket_note"] = (
            f"R10={c['score']:.2f} ({c['track_id']}) · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m pit={m['annular_pit_m']:.2f}m pad={m['pad_slope_deg']:.1f}° "
            f"scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )

    merged = spatial_nms(base_cands + new_picks, 280.0)
    merged.sort(key=lambda x: -float(x["score"]))
    for i, c in enumerate(merged):
        c["code"] = f"W8-{i + 1:03d}"

    w8_obj["count"] = len(merged)
    w8_obj["candidates"] = merged
    w8_path.write_text(json.dumps(sanitize(w8_obj), ensure_ascii=False, indent=2, allow_nan=False))

    for old_f in list(COLAB_OUT.glob("qa_wave8_p*.png")) + list(COLAB_OUT.glob("qa_wave8_zoom_loupes_p*.png")):
        old_f.unlink(missing_ok=True)

    page_sz = 10
    for pi in range(0, len(merged), page_sz):
        sub = merged[pi : pi + page_sz]
        p_idx = (pi // page_sz) + 1
        render_qa_contact_sheet(
            store,
            sub,
            COLAB_OUT / f"qa_wave8_p{p_idx}.png",
            f"Palimpsest Wave-8 Omnibus (Tracks 1+2+3, R10) QA p{p_idx}",
        )
        render_zoom_loupes_sheet(
            store,
            sub,
            COLAB_OUT / f"qa_wave8_zoom_loupes_p{p_idx}.png",
        )
        store.flush_ram()

    print(f"[Wave-8 Merged] Total={len(merged)} candidates across Tracks 1+2+3 in {time.time() - t0:.1f}s:", flush=True)
    for c in merged:
        print(
            f"  {c['code']} [{c['track_id']}] s={c['score']:.4f} {c['predicted_class']:17s} {c['prefecture']:5s} "
            f"({c['lat']:.6f},{c['lon']:.6f}) {c['site_name']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
