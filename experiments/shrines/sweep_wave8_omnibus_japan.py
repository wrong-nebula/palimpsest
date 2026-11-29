"""Wave-8 Omnibus Discovery Sweep Across Tracks 1 + 2 + 3 Powered by Round-10 (`sweep_wave8_omnibus_japan.py`).

Hardware-gentle (`nice -n 10`, CPU-only PyTorch `2` threads, `0` Metal/MPS wired RAM, `max_workers=6`,
`RAMTileStore(max_mem_items=128)`, explicit chunked GC) nationwide sweep unifying:

  Track 1 — Remaining Zero-Discovery Konjakumap Prefectures + `1880–1886 Kanto_Rapid` (`1:20k` Full-Color):
    - Uninspected forested `1 m`-LiDAR slice across the 25 remaining zero-discovery Konjakumap regions
      (`niigata`, `keihansin`, `kumamoto`, `kanazawa`, `chukyo`, `hirosaki`, `sapporo`, `aizu`, `omi`,
       `morioka`, `akita`, `yamaguchi`, `wakayama`, `saga`, `hakodate`, `okinawas`, etc.) + `Kanto_Rapid`
      abolished village shrines (`⛩`) + directional `⚒↓` leader-arrow drift-mine portals.

  Track 2 — Map-Free Sub-Canopy `1 m` Bare-Earth LiDAR Monuments (`52,640` cached Stage-2 peaks):
    - 2A. Hokkaidō & N. Tōhoku (`lat >= 40.0°N`) Ainu *Chashi* trench-cut promontory forts (`チャシ跡`)
          & Late Jōmon *Shūteibo* rings (`周堤墓`).
    - 2B. Medieval Mountain Castles (`⛫` *Yamajiro*, `raw_s = 7.21..13.50` nationwide — skipped by Wave-5).
    - 2C. Unmapped Sub-Canopy *Kofun* Burial Mounds (`∴`, symmetric 8-octant earthen tumuli).
    - 2D. Ryūkyū *Gusuku* (`グスク跡`, `lat <= 27.0°N` subtropical forest enclosures).

  Track 3 — `TODO.md` Tiers 2, 3 & 9 Multi-Archetype Unlocks:
    - 3A. Vanished Mountain Ghost Hamlets (`廃村` / `消滅集落`, Tier 3): pre-war multi-structure/school (`文`)
          clusters with `0` modern buildings and stepped `1 m`-LiDAR stone house-pad / *tanada* flights.
    - 3B. WWII `1945` Homeland Defense Earthworks (`本土決戦陣地` / `掩体壕` / `高射砲陣地`, Tier 2):
          `1945–50` US B-29 `ort_USA10@z17` aerial coverage + sub-canopy horseshoe revetments / gun pits.
    - 3C. Relational Mine Constellation Halo (`⚒ Mine` -> `炭窯` Charcoal Halo / `山神社` / `軌道`, Tier 9):
          `280–1,250 m` forested `1 m`-LiDAR satellite earthworks around confirmed QA-PASS Meiji mines.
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
from sweep_wave5_exhaustive_japan import (
    RAMTileStore,
    UsageMonitor,
    vet_candidates_gsi_mvt_wave5,
)
from sweep_wave7_zero_regions_japan import (
    ALL_PREFS,
    build_wave6_kanji_veto_stamps,
    passes_kanji_column_and_stamp_gate,
    snap_mine_leader_arrow_portal,
)
from train_multimodal_r5 import haversine_m, render_rrim_and_dem_grid
from train_multimodal_r8 import ALL_9_CLASSES
from train_multimodal_r9 import (
    compute_concentric_canopy_features,
    compute_moat_horikiri_banding_metrics,
)
from train_multimodal_r10 import (
    _ink_patch_60,
    extract_r10_lidar_extra_4,
    load_r10_bundle,
    score_batch_with_r10_cpu,
)

# Guard against genuine disk exhaustion (<3.5 GiB) without false-aborting on transient macOS VM swap spikes
sw5.DISK_MIN_FREE_GIB = 3.5

REMAINING_ZERO_REGIONS = {
    "keihansin", "okinawas", "niigata", "sapporo", "kumamoto", "chukyo", "kanazawa",
    "omi", "saga", "hirosaki", "aizu", "hakodate", "morioka", "wakayama", "yamaguchi",
    "nagasaki", "kochi", "tokushima", "akita", "tottori", "matsuyama", "asahikawa", "aomori", "kagoshima", "tsu",
}

CONFIRMED_MINE_ANCHORS = [
    ("彌高銅山", 34.59, 133.63, "okayama", "2man"),
    ("深川銅山坑口", 34.49, 132.53, "hiroshima", "2man"),
    ("北松横尾炭坑", 33.21, 129.72, "sasebo", "2man"),
    ("旧室木炭鉱", 33.77, 130.65, "fukuoka", "01"),
    ("佐々志方炭坑", 33.26, 129.65, "sasebo", "2man"),
    ("柚木元町炭坑", 33.21, 129.77, "sasebo", "00"),
]


def lookup_kj_sheet(lat: float, lon: float, kj_index: dict) -> tuple[str, str]:
    """Return `(region_folder, epoch)` if `(lat, lon)` falls inside a Konjakumap `2man`/`00`/`01` sheet."""
    for rf, eps in kj_index.items():
        for e in eps:
            ep = e.get("ep", "")
            if ep in ("2man", "00", "01"):
                for sh in e.get("sheets", []):
                    _, la0, la1, lo0, lo1 = sh[:5]
                    if la0 <= lat <= la1 and lo0 <= lon <= lo1:
                        return rf, ep
    return "", "none"


def has_usa10_1945_aerial(store: RAMTileStore, lat: float, lon: float) -> bool:
    """Check whether GSI `1945–50` US Military B-29 `ort_USA10@z17` imagery covers `(lat, lon)`."""
    arr = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png",
        lat,
        lon,
        17,
        96,
    )
    return float(arr.std()) >= 8.5 and float(arr.mean()) < 248.0


def build_omnibus_shortlists(
    known_pts: list[tuple[float, float]],
    veto_pts: list[tuple[float, float]],
    kj_index: dict,
) -> tuple[list[dict], list[dict]]:
    """Build Track-1 symbol shortlist (`~1,250`) and Track-2+3 LiDAR/Archetype shortlist (`~1,250`)."""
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

    # --- TRACK 1: Remaining Zero-Discovery Regions + 1880s Kanto_Rapid + ⚒↓ Leader-Arrows ---
    torii_kj = json.loads((WORK_DIR / "wave5_stage1_kj_monochrome_peaks.json").read_text()).get("peaks", [])
    torii_kr = json.loads((WORK_DIR / "wave5_stage1_raw_peaks.json").read_text()).get("peaks", [])
    mm_all = json.loads((WORK_DIR / "wave6_stage1_manji_mine_peaks.json").read_text()).get("peaks", [])

    t1_list: list[dict] = []
    by_rf_torii: dict[str, list[dict]] = defaultdict(list)
    for p in torii_kj:
        la, lo = float(p["lat"]), float(p["lon"])
        if p["region_folder"] in REMAINING_ZERO_REGIONS and _in_z15(la, lo) and _ok_pt(la, lo):
            d = dict(p)
            d["sym_cls"] = "shrine_torii"
            by_rf_torii[p["region_folder"]].append(d)
    for rf, plist in sorted(by_rf_torii.items()):
        # Slice 45..130 (uninspected after Wave-7's [:45])
        t1_list.extend(spatial_nms(plist, 210.0)[42:125])

    by_rf_mm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in mm_all:
        la, lo = float(p["lat"]), float(p["lon"])
        if _in_z15(la, lo) and _ok_pt(la, lo):
            by_rf_mm[(p["region_folder"], p["sym_cls"])].append(dict(p))
    for (rf, sym_cls), plist in sorted(by_rf_mm.items()):
        nms_p = spatial_nms(plist, 210.0)
        if rf in REMAINING_ZERO_REGIONS:
            t1_list.extend(nms_p[30:90])
        elif sym_cls == "mine_quarry":
            t1_list.extend([x for x in nms_p[22:56] if float(x["zncc"]) >= 0.640])

    kr_clean = []
    for p in torii_kr:
        la, lo = float(p["lat"]), float(p["lon"])
        if _in_z15(la, lo) and _ok_pt(la, lo):
            d = dict(p)
            d["sym_cls"] = "shrine_torii"
            kr_clean.append(d)
    t1_list.extend(spatial_nms(kr_clean, 220.0)[235:520])
    t1_final = spatial_nms(t1_list, 200.0)[:1200]

    # --- TRACKS 2 + 3: Map-Free 1m-LiDAR Monuments + Vanished Haison + 1945 WWII + Mine Halo ---
    s2_peaks = json.loads((WORK_DIR / "wave5_stage2_raw_peaks.json").read_text()).get("peaks", [])

    chashi_pool: list[dict] = []
    yamajiro_pool: list[dict] = []
    kofun_zero_pool: list[dict] = []
    gusuku_pool: list[dict] = []
    wwii_coastal_pool: list[dict] = []
    haison_pool: list[dict] = []
    mine_halo_pool: list[dict] = []

    wwii_boxes = [
        (34.60, 36.10, 139.45, 140.90),  # Kanto / Boso / Miura / Sagami Bay
        (34.55, 35.05, 137.45, 138.65),  # Enshu-nada / Shizuoka
        (31.15, 33.95, 129.55, 131.65),  # Kyushu coastal / Sasebo / Ariake / Kagoshima
        (26.05, 26.85, 127.60, 128.35),  # Okinawa Battle earthworks
    ]

    for p in s2_peaks:
        la, lo = float(p["lat"]), float(p["lon"])
        raw_s = float(p["score"])
        if not _ok_pt(la, lo):
            continue

        # 3C. Relational Mine Constellation Halo (`280–1,350 m` around confirmed QA-PASS Meiji mines)
        near_mine = None
        for m_name, m_la, m_lo, m_rf, m_ep in CONFIRMED_MINE_ANCHORS:
            d_m = haversine_m(la, lo, m_la, m_lo)
            if 260.0 <= d_m <= 1450.0:
                near_mine = (m_name, round(d_m), m_rf, m_ep)
                break
        if near_mine is not None and 2.1 <= raw_s <= 12.5:
            pk = dict(p)
            pk["track_tag"] = "T3_mine_constellation"
            pk["mine_anchor"] = near_mine[0]
            pk["mine_dist_m"] = near_mine[1]
            pk["region_folder"] = near_mine[2]
            pk["epoch"] = near_mine[3]
            mine_halo_pool.append(pk)
            continue

        # 2A. Hokkaido & Northern Tohoku (`lat >= 40.0N`) -> Ainu Chashi & Shuteibo
        if la >= 40.0 and 2.3 <= raw_s <= 12.5:
            pk = dict(p)
            pk["track_tag"] = "T2_chashi_north"
            chashi_pool.append(pk)

        # 2D. Ryukyu Gusuku & Okinawa sub-canopy enclosures (`lat <= 27.0N`)
        elif la <= 27.0 and 3.0 <= raw_s <= 13.0:
            pk = dict(p)
            pk["track_tag"] = "T2_gusuku_ryukyu"
            gusuku_pool.append(pk)

        # 2B. Medieval Mountain Castles (`Yamajiro`, `7.21 <= raw_s <= 13.8` skipped by Wave-5!)
        if 7.21 <= raw_s <= 13.80 and 27.0 < la < 41.2:
            pk = dict(p)
            pk["track_tag"] = "T2_yamajiro_castle"
            yamajiro_pool.append(pk)

        # 2C. Unmapped Sub-Canopy Kofun in zero-discovery prefectures & terrace rims
        if 2.65 <= raw_s <= 6.45 and p.get("zero_pref"):
            pk = dict(p)
            pk["track_tag"] = "T2_kofun_tumulus"
            kofun_zero_pool.append(pk)

        # 3B. WWII 1945 Homeland Defense coastal/bluff belts
        if 2.40 <= raw_s <= 9.50 and any(b0 <= la <= b1 and l0 <= lo <= l1 for b0, b1, l0, l1 in wwii_boxes):
            pk = dict(p)
            pk["track_tag"] = "T3_wwii_1945"
            wwii_coastal_pool.append(pk)

        # 3A. Vanished Mountain Haison Ghost Hamlets (inside historical Konjakumap mountain sheets)
        if 3.20 <= raw_s <= 10.50:
            rf_h, ep_h = lookup_kj_sheet(la, lo, kj_index)
            if rf_h:
                pk = dict(p)
                pk["track_tag"] = "T3_haison_hamlet"
                pk["region_folder"] = rf_h
                pk["epoch"] = ep_h
                haison_pool.append(pk)

    #Also add explicit radial forested probes (`380m`, `620m`) around confirmed mines so every mine halo is sampled
    for m_name, m_la, m_lo, m_rf, m_ep in CONFIRMED_MINE_ANCHORS:
        cos_la = math.cos(math.radians(m_la))
        for dist_m in (360.0, 580.0):
            for az_deg in range(0, 360, 45):
                rad = math.radians(az_deg)
                la = round(m_la + (dist_m * math.cos(rad)) / 111320.0, 6)
                lo = round(m_lo + (dist_m * math.sin(rad)) / (111320.0 * cos_la), 6)
                if _ok_pt(la, lo):
                    mine_halo_pool.append(
                        {
                            "lat": la,
                            "lon": lo,
                            "score": 5.0,
                            "track_tag": "T3_mine_constellation",
                            "mine_anchor": m_name,
                            "mine_dist_m": int(dist_m),
                            "region_folder": m_rf,
                            "epoch": m_ep,
                        }
                    )

    def _strat_by_deg(plist: list[dict], per_deg: int, cap: int) -> list[dict]:
        by_d: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for x in plist:
            by_d[(int(x["lat"]), int(x["lon"]))].append(x)
        out = []
        for _, sub in sorted(by_d.items()):
            sub_s = sorted(sub, key=lambda d: -float(d["score"]))
            out.extend(spatial_nms(sub_s, 250.0)[:per_deg])
        out.sort(key=lambda d: -float(d["score"]))
        return spatial_nms(out, 250.0)[:cap]

    t23_list: list[dict] = []
    t23_list.extend(_strat_by_deg(chashi_pool, 28, 220))
    t23_list.extend(_strat_by_deg(gusuku_pool, 35, 70))
    t23_list.extend(_strat_by_deg(yamajiro_pool, 18, 340))
    t23_list.extend(_strat_by_deg(kofun_zero_pool, 20, 220))
    t23_list.extend(_strat_by_deg(wwii_coastal_pool, 22, 180))
    t23_list.extend(_strat_by_deg(haison_pool, 14, 180))
    t23_list.extend(spatial_nms(mine_halo_pool, 180.0)[:90])

    t23_final = spatial_nms(t23_list, 220.0)[:1250]
    return t1_final, t23_final


def main() -> None:
    t0 = time.time()
    store = RAMTileStore(max_mem_items=128)
    monitor = UsageMonitor(store)
    monitor.checkpoint("Wave8_Boot", 0, 1, force_colab=True)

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
        "wave7_zero_regions_detections.json",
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

    for bank_nm in ("r10_augmented_training_bank.json", "r9_augmented_training_bank.json"):
        bp = Path("experiments/shrines") / bank_nm
        if bp.exists():
            bobj = json.loads(bp.read_text())
            for r in bobj.get("verified_aux_positives", []):
                known_pts.append((float(r["lat"]), float(r["lon"])))
            for r in bobj.get("wide_area_hard_negatives", []):
                veto_pts.append((float(r["lat"]), float(r["lon"])))
            break

    veto_stamps = build_wave6_kanji_veto_stamps(store)
    t1_sl, t23_sl = build_omnibus_shortlists(known_pts, veto_pts, kj_index)
    print(
        f"[Wave-8] Built Track-1 symbol shortlist={len(t1_sl)} + Track-2/3 LiDAR/Archetype shortlist={len(t23_sl)}",
        flush=True,
    )

    verified: list[dict] = []
    mine_arrow_probes: list[dict] = []

    # =========================================================================
    # PART A: Screen Track-1 Historical Symbols (Zero-Regions + Kanto_Rapid + ⚒↓)
    # =========================================================================
    def _screen_t1(p: dict) -> tuple[str, dict] | None:
        sym_cls = p["sym_cls"]
        la, lo = float(p["lat"]), float(p["lon"])
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
        if ok_f:
            f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
            if b_ret <= 0.025 and f_ret >= 0.91 and f_mid >= 0.82 and f_out >= 0.60:
                if not passes_kanji_column_and_stamp_gate(store, la, lo, p["region_folder"], p["epoch_hit"], veto_stamps):
                    return None
                p2 = dict(p)
                p2["forest_p90"] = round(float(p90), 1)
                return ("direct", p2)
        if sym_cls == "mine_quarry" and float(p["zncc"]) >= 0.655:
            _, _, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
            if max(f_mid, f_out) >= 0.48:
                if passes_kanji_column_and_stamp_gate(store, la, lo, p["region_folder"], p["epoch_hit"], veto_stamps):
                    return ("arrow", dict(p))
        return None

    t1_direct: list[dict] = []
    chunk_sz = 160
    for i0 in range(0, len(t1_sl), chunk_sz):
        sub = t1_sl[i0 : i0 + chunk_sz]
        with ThreadPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_screen_t1, sub):
                if res is None:
                    continue
                if res[0] == "direct":
                    t1_direct.append(res[1])
                else:
                    mine_arrow_probes.append(res[1])
        store.flush_ram()
        gc.collect()
        done = min(i0 + chunk_sz, len(t1_sl))
        if done % 480 == 0 or done == len(t1_sl):
            monitor.checkpoint("Wave8_T1_CanopyKanji", done, len(t1_sl), {"t1_direct": len(t1_direct)})

    t1_mvt = vet_candidates_gsi_mvt_wave5(t1_direct, store)
    for p in t1_mvt:
        la, lo = float(p["lat"]), float(p["lon"])
        sym_la, sym_lo = la, lo
        sym_cls = p["sym_cls"]
        rf, ep = p["region_folder"], p["epoch_hit"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.94 or float(wat_192[80:112, 80:112].mean()) > 0.015:
            continue
        el_c = float(elev_192[96, 96])
        if not (6.0 <= el_c <= 950.0):
            continue
        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.42 or r9_m["flat_step_frac"] > 0.16:
            continue
        m = compute_patch_morphometrics(elev_192, 300.0)
        if m["scarp_p90_deg"] > 46.5:
            continue

        if sym_cls == "mine_quarry" and (m["annular_pit_m"] < 2.15 and m["dog_dome_m"] < 1.80):
            snapped = snap_mine_leader_arrow_portal(store, la, lo, rf, ep)
            if snapped is None:
                continue
            la, lo, p90_s, m, _, _ = snapped
            p["forest_p90"] = round(p90_s, 1)
            if len(vet_candidates_gsi_mvt_wave5([{"lat": la, "lon": lo}], store)) != 1:
                continue
        elif sym_cls == "mine_quarry":
            if m["scarp_p90_deg"] < 18.0 or (m["annular_pit_m"] < 1.60 and m["dog_dome_m"] < 1.50):
                continue
        else:
            has_terrace = (m["pad_slope_deg"] <= 24.5 and m["scarp_p90_deg"] >= 13.5)
            has_mound = (m["dog_dome_m"] >= 1.25 or m["prominence_75m"] >= 2.2)
            if not (has_terrace or has_mound):
                continue

        m["dem1a_cov"] = round(float(cov1), 3)
        m["elev_m"] = round(float(m.get("elev_m", el_c)), 2)
        m["zncc_peak"] = round(float(p["zncc"]), 4)
        m["forest_p90"] = p["forest_p90"]
        m["hv_banding_aniso"] = round(float(m.get("hv_banding_aniso", r9_m["hv_banding_aniso"])), 3)

        hist_ov = (
            "https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            if ep == "kanto_rapid"
            else None
        )
        desc_ja = {
            "shrine_torii": "樹林下 1880年代迅速測図の合祀消滅社祠(⛩) 土壇候補"
            if ep == "kanto_rapid"
            else "樹林下 明治・大正期消滅社祠(⛩) 土壇・切岸候補",
            "temple_manji": "樹林下 明治・大正期消滅山寺(卍) 境内平場遺構候補",
            "mine_quarry": "樹林下 明治・戦前廃坑口・露天掘切土遺構(⚒) 候補",
        }[sym_cls]
        rec = {
            "lat": la,
            "lon": lo,
            "corridor_key": f"w8_t1_{rf}",
            "sub_tier": f"Wave8_T1_{sym_cls}_{rf.capitalize()}",
            "region_folder": rf,
            "region_short": rf.upper(),
            "region_label": f"Wave-8 Zero-Region/Kanto Sweep ({rf}:{ep})",
            "epoch": ep,
            "epoch_label": "1880s Kanto Rapid 1:20k + 1m LiDAR" if ep == "kanto_rapid" else f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
            "hist_url_override": hist_ov,
            "prior_cls": sym_cls,
            "track_id": "Track1",
            "score": round(float(p["zncc"]), 4),
            "desc_kind": desc_ja,
            "metrics": m,
        }
        if abs(la - sym_la) > 1e-5 or abs(lo - sym_lo) > 1e-5:
            rec["symbol_glyph_lat"] = sym_la
            rec["symbol_glyph_lon"] = sym_lo
        verified.append(rec)

    mine_arrow_probes.sort(key=lambda x: -float(x["zncc"]))
    for p in mine_arrow_probes[:36]:
        sym_la, sym_lo = float(p["lat"]), float(p["lon"])
        rf, ep = p["region_folder"], p["epoch_hit"]
        snapped = snap_mine_leader_arrow_portal(store, sym_la, sym_lo, rf, ep)
        if snapped is None:
            continue
        la_s, lo_s, p90_s, m_s, _, _ = snapped
        if _near_any(la_s, lo_s, known_pts, 95.0) or _near_any(la_s, lo_s, veto_pts, 75.0):
            continue
        if len(vet_candidates_gsi_mvt_wave5([{"lat": la_s, "lon": lo_s}], store)) != 1:
            continue
        m_s["zncc_peak"] = round(float(p["zncc"]), 4)
        m_s["forest_p90"] = round(p90_s, 1)
        verified.append(
            {
                "lat": la_s,
                "lon": lo_s,
                "symbol_glyph_lat": sym_la,
                "symbol_glyph_lon": sym_lo,
                "corridor_key": f"w8_arrow_{rf}",
                "sub_tier": f"Wave8_T1_mine_arrow_{rf.capitalize()}",
                "region_folder": rf,
                "region_short": rf.upper(),
                "region_label": f"Wave-8 Leader-Arrow Portal ({rf}:{ep})",
                "epoch": ep,
                "epoch_label": f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
                "hist_url_override": None,
                "prior_cls": "mine_quarry",
                "track_id": "Track1",
                "score": round(float(p["zncc"]), 4),
                "desc_kind": "樹林下 明治図矢印が示す廃坑口・切土遺構(⚒↓) 候補",
                "metrics": m_s,
            }
        )

    store.flush_ram()
    gc.collect()
    print(f"[Wave-8] Track-1 verified pool={len(verified)} -> starting Track-2 + Track-3 screening...", flush=True)

    # =========================================================================
    # PART B: Screen Track-2 (Map-Free 1m LiDAR) + Track-3 (Haison / WWII / Mine Halo)
    # =========================================================================
    def _screen_t23_canopy(p: dict) -> dict | None:
        la, lo = float(p["lat"]), float(p["lon"])
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo)
        if not ok_f:
            return None
        f_ret, b_ret, f_mid, f_out = compute_concentric_canopy_features(store, la, lo)
        if b_ret > 0.018 or f_ret < 0.94 or f_mid < 0.85 or f_out < 0.66:
            return None
        p2 = dict(p)
        p2["forest_p90"] = round(float(p90), 1)
        return p2

    t23_canopy: list[dict] = []
    for i0 in range(0, len(t23_sl), chunk_sz):
        sub = t23_sl[i0 : i0 + chunk_sz]
        with ThreadPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_screen_t23_canopy, sub):
                if res is not None:
                    t23_canopy.append(res)
        store.flush_ram()
        gc.collect()
        done = min(i0 + chunk_sz, len(t23_sl))
        if done % 480 == 0 or done == len(t23_sl):
            monitor.checkpoint("Wave8_T23_CanopyGate", done, len(t23_sl), {"t23_canopy": len(t23_canopy)})

    t23_mvt = vet_candidates_gsi_mvt_wave5(t23_canopy, store)
    print(f"[Wave-8] Track-2/3 Canopy kept={len(t23_canopy)} -> MVT clean={len(t23_mvt)}", flush=True)

    for p in t23_mvt:
        la, lo = float(p["lat"]), float(p["lon"])
        tag = p["track_tag"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.96 or float(wat_192[78:114, 78:114].mean()) > 0.010:
            continue
        el_c = float(elev_192[96, 96])
        if not (8.0 <= el_c <= 880.0):
            continue
        r9_m = compute_moat_horikiri_banding_metrics(elev_192, tier, span_m=300.0)
        if r9_m["hv_banding_aniso"] > 1.36 or r9_m["flat_step_frac"] > 0.14:
            continue
        m = compute_patch_morphometrics(elev_192, 300.0)
        if m["scarp_p90_deg"] > 45.5:
            continue
        r10_ex4 = extract_r10_lidar_extra_4(elev_192, tier, span_m=300.0)
        p99_s, _, stepped_benches, horseshoe_open = [float(x) for x in r10_ex4]
        if p99_s > 54.0:
            continue
        oct_n_pos, _, _, oct_cv8, _ = azimuthal_8octant_stats(elev_192, 96, 96)

        rf = p.get("region_folder") or ""
        ep = p.get("epoch") or ""
        if not rf:
            rf, ep = lookup_kj_sheet(la, lo, kj_index)
        hist_ov = None
        prior_cls = "castle_ruin"
        desc_ja = ""
        track_id = "Track2"
        sub_tier = tag

        if tag == "T2_chashi_north":
            # Ainu Chashi trench-cut bluff / Shuteibo ring: requires horikiri/arc trench + flat interior
            has_trench = (r9_m["horikiri_max_m"] >= 1.35 or r9_m["moat_depth_m"] >= 0.80 or m["annular_pit_m"] >= 1.65)
            if not (has_trench and m["pad_slope_deg"] <= 15.0 and 18.0 <= m["scarp_p90_deg"] <= 44.0):
                continue
            prior_cls = "castle_ruin"
            sub_tier = "Tier7_Ainu_Chashi_Promontory"
            desc_ja = "樹林下 アイヌ・チャシ跡／周堤状壕切土遺構 候補"

        elif tag == "T2_gusuku_ryukyu":
            if not (m["pad_slope_deg"] <= 15.5 and 22.0 <= m["scarp_p90_deg"] <= 45.0 and m["dog_dome_m"] >= 2.2):
                continue
            prior_cls = "castle_ruin"
            sub_tier = "Tier7_Ryukyu_Gusuku"
            desc_ja = "亜熱帯樹林下 琉球グスク・石灰岩曲輪遺構 候補"

        elif tag == "T2_yamajiro_castle":
            # Medieval Yamajiro bailey: flat kuruwa top + crisp kirigishi scarp + neck trench or multi-terrace steps
            if not (
                m["pad_slope_deg"] <= 13.5
                and 22.5 <= m["scarp_p90_deg"] <= 44.5
                and m["dog_dome_m"] >= 2.5
                and (r9_m["horikiri_max_m"] >= 1.25 or stepped_benches >= 2.0)
                and oct_n_pos >= 6
            ):
                continue
            prior_cls = "castle_ruin"
            sub_tier = "Wave8_T2_Yamajiro_Bailey"
            desc_ja = "樹林下 地図未記載の中世山城・主郭曲輪／堀切遺構 候補"

        elif tag == "T2_kofun_tumulus":
            if not (
                1.95 <= m["dog_dome_m"] <= 6.50
                and m["pad_slope_deg"] <= 16.5
                and 15.0 <= m["scarp_p90_deg"] <= 38.5
                and oct_n_pos >= 7
                and oct_cv8 <= 0.34
            ):
                continue
            prior_cls = "burial_mound"
            sub_tier = "Wave8_T2_SubCanopy_Kofun"
            desc_ja = "樹林下 地図未記載の閉合円墳マウンド(∴) 候補"

        elif tag == "T3_haison_hamlet":
            # Vanished mountain hamlet: pre-war multi-structure map ink + >=2 stepped stone terrace benches + 0 modern bldgs
            if not rf or stepped_benches < 2.0 or not (16.5 <= m["scarp_p90_deg"] <= 42.0):
                continue
            ink60 = _ink_patch_60(store, la, lo, rf, ep)
            if ink60 is None or not (0.035 <= float(np.mean(ink60[8:52, 8:52] > 0.40)) <= 0.26):
                continue
            prior_cls = "haison_industrial"
            track_id = "Track3"
            sub_tier = "Tier3_Vanished_Haison_Terraces"
            desc_ja = "樹林下 消滅山村(廃村)・石垣屋敷段／棚田跡遺構 候補"

        elif tag == "T3_wwii_1945":
            # WWII 1945 Homeland Defense: 1945 B-29 ort_USA10 coverage + horseshoe revetment / circular gun pit
            if not (
                el_c <= 230.0
                and horseshoe_open >= 0.65
                and (m["annular_pit_m"] >= 1.25 or r9_m["moat_depth_m"] >= 0.70 or m["dog_dome_m"] >= 1.80)
                and 16.5 <= m["scarp_p90_deg"] <= 42.5
            ):
                continue
            if not has_usa10_1945_aerial(store, la, lo):
                continue
            hist_ov = "https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png"
            prior_cls = "linear_earthwork"
            track_id = "Track3"
            sub_tier = "Tier2_WWII_1945_Defense_Revetment"
            desc_ja = "樹林下 1945米軍空撮対応・戦時掩体壕／防空砲座土塁遺構 候補"

        elif tag == "T3_mine_constellation":
            # Relational Mine Halo: charcoal kiln pit cluster, contour tramway bench, or upper yama-jinja platform
            has_pit_or_bench = (
                (m["annular_pit_m"] >= 1.55 and m["scarp_p90_deg"] >= 18.5)
                or (stepped_benches >= 2.0 and m["pad_slope_deg"] <= 15.0 and m["scarp_p90_deg"] >= 19.5)
            )
            if not has_pit_or_bench:
                continue
            prior_cls = "haison_industrial"
            track_id = "Track3"
            sub_tier = "Tier9_Mine_Constellation_Halo"
            anchor_nm = p.get("mine_anchor", "明治鉱山")
            dist_m = p.get("mine_dist_m", 450)
            desc_ja = f"{anchor_nm}周辺({dist_m}m)・樹林下 炭窯群／鉱山関連平場遺構 候補"

        else:
            continue

        m["dem1a_cov"] = round(float(cov1), 3)
        m["elev_m"] = round(el_c, 2)
        m["zncc_peak"] = round(float(m.get("zncc_peak", 0.0)), 4)
        m["forest_p90"] = p["forest_p90"]
        m["hv_banding_aniso"] = round(r9_m["hv_banding_aniso"], 3)
        m["horikiri_max_m"] = round(r9_m["horikiri_max_m"], 2)
        m["stepped_benches"] = int(stepped_benches)
        m["horseshoe_open_m"] = round(horseshoe_open, 2)

        ep_lbl = (
            "1945 B-29 ort_USA10 + 1m Bare-Earth LiDAR"
            if hist_ov and "ort_USA10" in hist_ov
            else (f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR" if rf else "GSI 1m Bare-Earth LiDAR (Unmapped Forest)")
        )
        verified.append(
            {
                "lat": la,
                "lon": lo,
                "corridor_key": f"w8_{tag.lower()}",
                "sub_tier": sub_tier,
                "region_folder": rf if rf else "japan_lidar",
                "region_short": (rf.upper() if rf else "LIDAR1M"),
                "region_label": f"Wave-8 {track_id} ({sub_tier})",
                "epoch": ep if rf else "none",
                "epoch_label": ep_lbl,
                "hist_url_override": hist_ov,
                "prior_cls": prior_cls,
                "track_id": track_id,
                "score": round(float(p.get("score", 5.0)), 4),
                "desc_kind": desc_ja,
                "metrics": m,
            }
        )

    store.flush_ram()
    gc.collect()

    pool = spatial_nms(verified, 250.0)
    print(f"[Wave-8] Total 1m-LiDAR + MVT verified pool={len(pool)} -> scoring with Round-10 CPU ensemble...", flush=True)
    if not pool:
        out_json = COLAB_OUT / "wave8_omnibus_detections.json"
        out_json.write_text(json.dumps({"schema": "palimpsest_wave8_omnibus_v1", "count": 0, "candidates": []}, indent=2))
        return

    r10_bundle = load_r10_bundle()
    probs_9 = score_batch_with_r10_cpu(pool, store, kj_index, r10_bundle, max_workers=6)
    del r10_bundle
    gc.collect()

    scored: list[dict] = []
    for cand, p9 in zip(pool, probs_9):
        prior_cls = cand.pop("prior_cls")
        track_id = cand["track_id"]
        m = cand["metrics"]
        p_prior = float(p9[ALL_9_CLASSES.index(prior_cls)])

        if track_id == "Track1":
            if p_prior < 0.28:
                continue
            zn = float(m.get("zncc_peak", 0.62))
            comp_s = 0.72 * p_prior + 0.28 * min(1.0, zn / 0.70)
            if comp_s < 0.44:
                continue
        elif prior_cls in ("castle_ruin", "burial_mound"):
            thr = 0.24 if prior_cls == "castle_ruin" else 0.26
            if p_prior < thr:
                continue
            morph_bonus = min(1.0, (float(m["dog_dome_m"]) / 4.0 + float(m["scarp_p90_deg"]) / 35.0) * 0.5)
            comp_s = 0.72 * p_prior + 0.28 * morph_bonus
            if comp_s < 0.38:
                continue
        else:
            # Extended multi-tier archetypes (haison_industrial / linear_earthwork, 0.6% base rate in R10)
            p_relief = max(
                min(1.0, p_prior * 2.8),
                float(p9[ALL_9_CLASSES.index("castle_ruin")]),
                float(p9[ALL_9_CLASSES.index("mine_quarry")]),
                float(p9[ALL_9_CLASSES.index("burial_mound")]) * 0.85,
            )
            if p_relief < 0.20:
                continue
            morph_q = min(1.0, (float(m["scarp_p90_deg"]) / 33.0 + max(float(m["annular_pit_m"]), float(m["dog_dome_m"])) / 3.2) * 0.5)
            comp_s = 0.62 * p_relief + 0.38 * morph_q
            if comp_s < 0.36:
                continue

        cand["predicted_class"] = prior_cls
        cand["target_kind"] = CLASS_TO_KIND.get(prior_cls, "ruins")
        cand["score"] = round(float(comp_s), 4)
        cand["r10_probs"] = {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(len(ALL_9_CLASSES))}
        scored.append(cand)

    # Geocode & stratify across Track 1, Track 2, and Track 3 so all 3 user-requested tracks are represented!
    by_track: dict[str, list[dict]] = defaultdict(list)
    for c in scored:
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        c["_loc_ja"] = loc_ja
        pref_match = "その他"
        for p_name in ALL_PREFS:
            if p_name in loc_ja:
                pref_match = p_name
                break
        c["prefecture"] = pref_match
        by_track[c["track_id"]].append(c)

    selected: list[dict] = []
    quotas = {"Track1": 9, "Track2": 9, "Track3": 8}
    for tr_nm in ("Track1", "Track2", "Track3"):
        sub_tr = sorted(by_track.get(tr_nm, []), key=lambda x: -x["score"])
        # Diversify by prefecture inside each track first
        seen_pref: dict[str, int] = defaultdict(int)
        picks: list[dict] = []
        for x in spatial_nms(sub_tr, 300.0):
            if seen_pref[x["prefecture"]] < 2:
                picks.append(x)
                seen_pref[x["prefecture"]] += 1
            if len(picks) >= quotas[tr_nm]:
                break
        selected.extend(picks)

    scored.sort(key=lambda x: -x["score"])
    selected = spatial_nms(selected + scored, 300.0)[:24]
    selected.sort(key=lambda x: -x["score"])

    for off, c in enumerate(selected):
        code = f"W8-{1 + off:03d}"
        loc_ja = c.pop("_loc_ja")
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        c["bucket_note"] = (
            f"R10={c['score']:.2f} ({c['track_id']}) · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m pit={m['annular_pit_m']:.2f}m pad={m['pad_slope_deg']:.1f}° "
            f"scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)

    out_json = COLAB_OUT / "wave8_omnibus_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "schema": "palimpsest_wave8_omnibus_v1",
                    "track1_shortlist": len(t1_sl),
                    "track23_shortlist": len(t23_sl),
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

    for old_qa in COLAB_OUT.glob("qa_wave8_p*.png"):
        old_qa.unlink(missing_ok=True)
    page_sz = 12
    for pi in range(0, len(selected), page_sz):
        sub_cands = selected[pi : pi + page_sz]
        p_idx = (pi // page_sz) + 1
        qa_png = COLAB_OUT / f"qa_wave8_p{p_idx}.png"
        render_qa_contact_sheet(
            store,
            sub_cands,
            qa_png,
            f"Palimpsest Wave-8 Omnibus (Track1 ZeroRegions/Kanto + Track2 LiDAR + Track3 Archetypes) QA p{p_idx}",
        )
        store.flush_ram()

    monitor.checkpoint("Wave8_Complete", len(selected), max(len(selected), 1), {"final_candidates": len(selected)}, force_colab=True)
    print(f"[Wave-8] Saved {len(selected)} candidates -> {out_json} in {time.time() - t0:.1f}s", flush=True)
    for c in selected:
        print(
            f"  {c['code']} [{c['track_id']}] s={c['score']:.4f} {c['predicted_class']:17s} {c['prefecture']:5s} "
            f"({c['lat']:.6f},{c['lon']:.6f}) {c['site_name']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
