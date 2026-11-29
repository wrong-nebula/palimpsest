"""Build and maintain the authoritative Human-Confirmed Ground-Truth Dataset (`confirmed_human_dataset.json`).

Rule: Every human vote is 100% authoritative ground truth in the dataset:
  - R1 `Y` or R2/R3/Atlas `T` -> `shrine_torii` (Confirmed Shrine ⛩)
  - `M` -> `temple_manji` (Confirmed Temple 卍)
  - `B` -> `school_bun`   (Confirmed School 文)
  - `K` -> `mine_quarry`  (Confirmed Mine / Quarry ⚒)
  - `C` -> `castle_ruin`  (Confirmed Castle Ground ⛫)
  - `G` -> `burial_mound` (Confirmed Burial Mound / Kofun ∴)
  - `N` -> `negative`     (Confirmed False Positive / Non-Symbol — vetoes unconfirmed predictions within 45 m)
  - `U` -> `unsure`       (Skipped / Unsure)
"""
from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

VOTE_TO_CLASS = {
    "Y": ("shrine_torii", "Shrine (⛩)", True),
    "T": ("shrine_torii", "Shrine (⛩)", True),
    "M": ("temple_manji", "Temple (卍)", True),
    "B": ("school_bun", "School (文)", True),
    "K": ("mine_quarry", "Mine / Quarry (⚒)", True),
    "C": ("castle_ruin", "Castle / Fortification (⛫)", True),
    "G": ("burial_mound", "Mound / Kofun / Ring (∴)", True),
    "R": ("linear_earthwork", "Linear Road / Wall / Grade (═)", True),
    "I": ("megalith_iwakura", "Sacred Boulder / Iwakura / Quarry (🪨)", True),
    "H": ("haison_industrial", "Haison / Kiln / WWII / Coastal Relic (🏚)", True),
    "N": ("negative", "Rejected (Not Symbol / FP)", False),
    "U": ("unsure", "Unsure / Skipped", None),
}

# Sprawling extant multi-building complexes (e.g. 油山寺 Yusan-ji) whose sub-gates sit 180-260 m from main OSM pin
KNOWN_EXTANT_COMPLEXES = [
    (34.7868, 137.9358, 280.0),  # 油山寺 (Yusan-ji, Fukuroi)
    (34.8505, 137.9165, 260.0),  # 小國神社 (Okuni-jinja)
    (34.7775, 137.9025, 240.0),  # 法多山 / 大洞院 environs
]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def rebuild_confirmed_dataset(repo_root: Path) -> dict:
    shrines_dir = repo_root / "experiments" / "shrines"
    colab_out = shrines_dir / "colab_outputs"

    # Load modern Shizuoka catalog (400 km^2) to tag modern_status metadata without EVER altering human class!
    mod_pts = {"shrine_torii": [], "temple_manji": [], "school_bun": []}
    mod_cat_path = shrines_dir / "modern_gsi_osm_catalog.json"
    if mod_cat_path.exists():
        try:
            from pyproj import Transformer
            to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)
            cat = json.loads(mod_cat_path.read_text())
            for s in cat.get("shrines", []):
                lo, la = (s.get("lon"), s.get("lat")) if "lat" in s else to_wgs.transform(s["x"], s["y"])
                mod_pts["shrine_torii"].append((la, lo))
            for t in cat.get("temples", []):
                lo, la = (t.get("lon"), t.get("lat")) if "lat" in t else to_wgs.transform(t["x"], t["y"])
                mod_pts["temple_manji"].append((la, lo))
            for sc in cat.get("schools", []):
                lo, la = (sc.get("lon"), sc.get("lat")) if "lat" in sc else to_wgs.transform(sc["x"], sc["y"])
                mod_pts["school_bun"].append((la, lo))
        except Exception:
            pass

    def infer_modern_status(cls_id: str, lat: float, lon: float, reg_folder: str, bucket: str = "") -> str:
        if cls_id in ("shrine_torii", "temple_manji"):
            if any(haversine_m(lat, lon, cla, clo) <= rad for cla, clo, rad in KNOWN_EXTANT_COMPLEXES):
                return "extant_on_modern_map"
        if reg_folder == "hamamatsu" and mod_pts.get(cls_id):
            d_same = min((haversine_m(lat, lon, mla, mlo) for mla, mlo in mod_pts[cls_id]), default=99999.0)
            d_any_sacred = min(
                (haversine_m(lat, lon, mla, mlo) for k in ("shrine_torii", "temple_manji") for mla, mlo in mod_pts[k]),
                default=99999.0,
            )
            if cls_id == "school_bun":
                return "extant_on_modern_map" if d_same <= 200.0 else "vanished_from_modern_map"
            if min(d_same, d_any_sacred) <= 175.0:
                return "extant_on_modern_map"
            return "vanished_from_modern_map"
        if "near_known" in bucket:
            return "extant_on_modern_map"
        if "unmapped" in bucket or "Vanished" in bucket or cls_id in ("mine_quarry", "castle_ruin", "burial_mound"):
            return "vanished_from_modern_map" if reg_folder == "hamamatsu" else "confirmed_historical"
        return "confirmed_historical"

    records_by_id: dict[str, dict] = {}

    # 1. Round-1 votes (`T001`..`T100` in Shizuoka 100 km^2)
    r1_path = shrines_dir / "torii_100_human_votes.json"
    if r1_path.exists():
        r1 = json.loads(r1_path.read_text())
        for v in r1.get("votes", []):
            hv = v.get("vote", "")
            if hv not in VOTE_TO_CLASS:
                continue
            cls_id, cls_lbl, is_pos = VOTE_TO_CLASS[hv]
            cid = f"R1-{v['code']}"
            records_by_id[cid] = {
                "id": cid,
                "code": v["code"],
                "round": "R1",
                "human_vote": "T" if hv == "Y" else hv,
                "confirmed_class": cls_id,
                "confirmed_label": cls_lbl,
                "is_positive": is_pos,
                "proposed_kind": "torii",
                "region_folder": "hamamatsu",
                "region_short": "Shizuoka-100km2",
                "epoch": v.get("epoch", ""),
                "lat": round(float(v["lat"]), 6),
                "lon": round(float(v["lon"]), 6),
                "modern_status": infer_modern_status(cls_id, float(v["lat"]), float(v["lon"]), "hamamatsu", v.get("bucket", "")) if is_pos else "rejected",
            }

    # 2. Round-2 votes (`R001`..`R140` multi-symbol & multi-region)
    r2_path = shrines_dir / "symbol_r2_human_votes.json"
    if r2_path.exists():
        r2 = json.loads(r2_path.read_text())
        for v in r2.get("votes", []):
            hv = v.get("vote", "")
            if hv not in VOTE_TO_CLASS:
                continue
            cls_id, cls_lbl, is_pos = VOTE_TO_CLASS[hv]
            cid = f"R2-{v['code']}"
            rf = v.get("region_folder", "hamamatsu")
            records_by_id[cid] = {
                "id": cid,
                "code": v["code"],
                "round": "R2",
                "human_vote": hv,
                "confirmed_class": cls_id,
                "confirmed_label": cls_lbl,
                "is_positive": is_pos,
                "proposed_kind": v.get("target_kind", ""),
                "region_folder": rf,
                "region_short": v.get("region_short", rf),
                "epoch": v.get("epoch", ""),
                "lat": round(float(v["lat"]), 6),
                "lon": round(float(v["lon"]), 6),
                "modern_status": infer_modern_status(cls_id, float(v["lat"]), float(v["lon"]), rf, v.get("bucket_note", "")) if is_pos else "rejected",
            }

    # 3. Round-3 votes (`V301`..`V520` active-learning multi-symbol & multi-region)
    r3_votes_path = shrines_dir / "symbol_r3_human_votes.json"
    r3_cands_path = colab_out / "symbol_r3_candidates.json"
    if r3_votes_path.exists():
        r3_votes_map = json.loads(r3_votes_path.read_text()).get("votes_by_code", {})
        r3_meta_map = {}
        if r3_cands_path.exists():
            for c in json.loads(r3_cands_path.read_text()).get("candidates", []):
                r3_meta_map[c["code"]] = c
        for code, entry in r3_votes_map.items():
            hv = entry["vote"] if isinstance(entry, dict) else str(entry)
            if hv not in VOTE_TO_CLASS:
                continue
            c = r3_meta_map.get(code, entry if isinstance(entry, dict) else {})
            if "lat" not in c or "lon" not in c:
                continue
            cls_id, cls_lbl, is_pos = VOTE_TO_CLASS[hv]
            cid = f"R3-{code}"
            rf = c.get("region_folder", "hamamatsu")
            records_by_id[cid] = {
                "id": cid,
                "code": code,
                "round": "R3",
                "human_vote": hv,
                "confirmed_class": cls_id,
                "confirmed_label": cls_lbl,
                "is_positive": is_pos,
                "proposed_kind": c.get("target_kind", ""),
                "region_folder": rf,
                "region_short": c.get("region_short", rf),
                "epoch": c.get("epoch", ""),
                "lat": round(float(c["lat"]), 6),
                "lon": round(float(c["lon"]), 6),
                "modern_status": infer_modern_status(cls_id, float(c["lat"]), float(c["lon"]), rf, c.get("bucket_note", "")) if is_pos else "rejected",
            }

    # 3b. Round-4 votes (`M501`.. active-learning Mines + Castles + Burial Mounds)
    r4_votes_path = shrines_dir / "symbol_r4_human_votes.json"
    r4_cands_path = colab_out / "symbol_r4_candidates.json"
    if r4_votes_path.exists():
        r4_votes_map = json.loads(r4_votes_path.read_text()).get("votes_by_code", {})
        r4_meta_map = {}
        if r4_cands_path.exists():
            for c in json.loads(r4_cands_path.read_text()).get("candidates", []):
                r4_meta_map[c["code"]] = c
        for code, entry in r4_votes_map.items():
            hv = entry["vote"] if isinstance(entry, dict) else str(entry)
            if hv not in VOTE_TO_CLASS:
                continue
            c = r4_meta_map.get(code, entry if isinstance(entry, dict) else {})
            if "lat" not in c or "lon" not in c or c["lat"] is None or c["lon"] is None:
                continue
            cls_id, cls_lbl, is_pos = VOTE_TO_CLASS[hv]
            cid = f"R4-{code}"
            rf = c.get("region_folder", "hamamatsu")
            records_by_id[cid] = {
                "id": cid,
                "code": code,
                "round": "R4",
                "human_vote": hv,
                "confirmed_class": cls_id,
                "confirmed_label": cls_lbl,
                "is_positive": is_pos,
                "proposed_kind": c.get("target_kind", ""),
                "site_name": c.get("site_name", ""),
                "region_folder": rf,
                "region_short": c.get("region_short", rf),
                "epoch": c.get("epoch", ""),
                "lat": round(float(c["lat"]), 6),
                "lon": round(float(c["lon"]), 6),
                "modern_status": infer_modern_status(cls_id, float(c["lat"]), float(c["lon"]), rf, c.get("bucket_note", "")) if is_pos else "rejected",
            }

    # 3c. Round-5 votes (`C701`.. Class-Balancing Castles + Burial Mounds + Pre-War Schools)
    r5_votes_path = shrines_dir / "symbol_r5_human_votes.json"
    r5_cands_path = colab_out / "symbol_r5_candidates.json"
    if r5_votes_path.exists():
        r5_votes_map = json.loads(r5_votes_path.read_text()).get("votes_by_code", {})
        r5_meta_map = {}
        if r5_cands_path.exists():
            for c in json.loads(r5_cands_path.read_text()).get("candidates", []):
                r5_meta_map[c["code"]] = c
        for code, entry in r5_votes_map.items():
            hv = entry["vote"] if isinstance(entry, dict) else str(entry)
            if hv not in VOTE_TO_CLASS:
                continue
            c = r5_meta_map.get(code, entry if isinstance(entry, dict) else {})
            if "lat" not in c or "lon" not in c or c["lat"] is None or c["lon"] is None:
                continue
            cls_id, cls_lbl, is_pos = VOTE_TO_CLASS[hv]
            sec_cls = entry.get("secondary_classes") if isinstance(entry, dict) else None
            if sec_cls and "shrine_torii" in sec_cls and cls_id == "burial_mound":
                cls_lbl = "Burial Mound (∴) + Shrine (⛩)"
            cid = f"R5-{code}"
            rf = c.get("region_folder", "hamamatsu")
            rec = {
                "id": cid,
                "code": code,
                "round": "R5",
                "human_vote": hv,
                "confirmed_class": cls_id,
                "confirmed_label": cls_lbl,
                "is_positive": is_pos,
                "proposed_kind": c.get("target_kind", ""),
                "site_name": c.get("site_name", ""),
                "region_folder": rf,
                "region_short": c.get("region_short", rf),
                "epoch": c.get("epoch", ""),
                "lat": round(float(c["lat"]), 6),
                "lon": round(float(c["lon"]), 6),
                "modern_status": infer_modern_status(cls_id, float(c["lat"]), float(c["lon"]), rf, c.get("bucket_note", "")) if is_pos else "rejected",
            }
            if isinstance(entry, dict):
                if entry.get("evidence_modality"):
                    rec["evidence_modality"] = entry["evidence_modality"]
                if sec_cls:
                    rec["secondary_classes"] = sec_cls
                if entry.get("human_note"):
                    rec["human_note"] = entry["human_note"]
            records_by_id[cid] = rec

    # 3d. Round-6 & Multi-Tier Todo votes (`MM6-*`, `TD1-*`, `TD3-*`, `TD5-*`)
    r6_votes_path = shrines_dir / "symbol_r6_human_votes.json"
    r6_cands_path = colab_out / "symbol_r6_candidates.json"
    if r6_votes_path.exists():
        r6_votes_map = json.loads(r6_votes_path.read_text()).get("votes_by_code", {})
        r6_meta_map = {}
        if r6_cands_path.exists():
            for c in json.loads(r6_cands_path.read_text()).get("candidates", []):
                r6_meta_map[c["code"]] = c
        for code, entry in r6_votes_map.items():
            hv = entry["vote"] if isinstance(entry, dict) else str(entry)
            if hv not in VOTE_TO_CLASS:
                continue
            c = r6_meta_map.get(code, entry if isinstance(entry, dict) else {})
            if "lat" not in c or "lon" not in c or c["lat"] is None or c["lon"] is None:
                continue
            cls_id, cls_lbl, is_pos = VOTE_TO_CLASS[hv]
            cid = f"R6-{code}"
            rf = c.get("region_folder", "hamamatsu")
            rec = {
                "id": cid,
                "code": code,
                "round": "R6",
                "human_vote": hv,
                "confirmed_class": cls_id,
                "confirmed_label": cls_lbl,
                "is_positive": is_pos,
                "proposed_kind": c.get("target_kind", ""),
                "sub_tier": c.get("sub_tier", ""),
                "site_name": c.get("site_name", ""),
                "region_folder": rf,
                "region_short": c.get("region_short", rf),
                "epoch": c.get("epoch", ""),
                "lat": round(float(c["lat"]), 6),
                "lon": round(float(c["lon"]), 6),
                "modern_status": infer_modern_status(cls_id, float(c["lat"]), float(c["lon"]), rf, c.get("bucket_note", "")) if is_pos else "rejected",
            }
            if isinstance(entry, dict) and entry.get("evidence_modality"):
                rec["evidence_modality"] = entry["evidence_modality"]
            records_by_id[cid] = rec

    # 3e. Round-8 / Wave-2 Blind Wide-Area Discovery votes (`W2-*`)
    r8_votes_path = shrines_dir / "symbol_r8_human_votes.json"
    r8_cands_path = colab_out / "symbol_r8_candidates.json"
    if r8_votes_path.exists():
        r8_votes_map = json.loads(r8_votes_path.read_text()).get("votes_by_code", {})
        r8_meta_map = {}
        if r8_cands_path.exists():
            for c in json.loads(r8_cands_path.read_text()).get("candidates", []):
                r8_meta_map[c["code"]] = c
        for code, entry in r8_votes_map.items():
            hv = entry["vote"] if isinstance(entry, dict) else str(entry)
            if hv not in VOTE_TO_CLASS:
                continue
            c = r8_meta_map.get(code, entry if isinstance(entry, dict) else {})
            if "lat" not in c or "lon" not in c or c["lat"] is None or c["lon"] is None:
                continue
            cls_id, cls_lbl, is_pos = VOTE_TO_CLASS[hv]
            cid = f"R8-{code}"
            rf = c.get("region_folder", "fukuoka")
            rec = {
                "id": cid,
                "code": code,
                "round": "R8",
                "human_vote": hv,
                "confirmed_class": cls_id,
                "confirmed_label": cls_lbl,
                "is_positive": is_pos,
                "proposed_kind": c.get("target_kind", ""),
                "sub_tier": c.get("sub_tier", ""),
                "site_name": c.get("site_name", ""),
                "region_folder": rf,
                "region_short": c.get("region_short", rf),
                "epoch": c.get("epoch", ""),
                "lat": round(float(c["lat"]), 6),
                "lon": round(float(c["lon"]), 6),
                "modern_status": infer_modern_status(cls_id, float(c["lat"]), float(c["lon"]), rf, c.get("bucket_note", "")) if is_pos else "rejected",
            }
            if isinstance(entry, dict) and entry.get("evidence_modality"):
                rec["evidence_modality"] = entry["evidence_modality"]
            records_by_id[cid] = rec

    # 4. Direct Atlas UI confirmations (`atlas_manual_confirmations.json`)
    manual_path = shrines_dir / "atlas_manual_confirmations.json"
    if manual_path.exists():
        manual_map = json.loads(manual_path.read_text())
        for cid, entry in manual_map.items():
            hv = entry.get("vote", "")
            if hv not in VOTE_TO_CLASS:
                continue
            cls_id, cls_lbl, is_pos = VOTE_TO_CLASS[hv]
            rf = entry.get("region_folder", "hamamatsu")
            records_by_id[cid] = {
                "id": cid,
                "code": cid,
                "round": "ATLAS",
                "human_vote": hv,
                "confirmed_class": cls_id,
                "confirmed_label": cls_lbl,
                "is_positive": is_pos,
                "proposed_kind": entry.get("proposed_kind", ""),
                "region_folder": rf,
                "region_short": entry.get("region_short", "Atlas"),
                "epoch": entry.get("epoch", ""),
                "lat": round(float(entry["lat"]), 6),
                "lon": round(float(entry["lon"]), 6),
                "title_override": entry.get("title", ""),
                "modern_status": infer_modern_status(cls_id, float(entry["lat"]), float(entry["lon"]), rf) if is_pos else "rejected",
            }

    all_records = list(records_by_id.values())
    positives = [r for r in all_records if r["is_positive"] is True]
    negatives = [r for r in all_records if r["is_positive"] is False]
    unsures = [r for r in all_records if r["is_positive"] is None]

    cls_counts = Counter(r["confirmed_class"] for r in all_records)
    round_counts = Counter(r["round"] for r in all_records)

    dataset = {
        "schema": "palimpsest_confirmed_human_ground_truth_v1",
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_votes": len(all_records),
        "confirmed_positives_count": len(positives),
        "confirmed_negatives_count": len(negatives),
        "unsure_count": len(unsures),
        "counts_by_class": dict(cls_counts),
        "counts_by_round": dict(round_counts),
        "confirmed_sites": positives,
        "rejected_sites": negatives,
        "unsure_sites": unsures,
    }

    raw = json.dumps(dataset, ensure_ascii=False, indent=2)
    for dst in (
        shrines_dir / "confirmed_human_dataset.json",
        repo_root / "viewer" / "dist" / "data" / "confirmed_human_dataset.json",
        repo_root / "viewer" / "public" / "data" / "confirmed_human_dataset.json",
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(raw)

    # Also write compact R3 vote string if R3 candidates exist
    if r3_cands_path.exists():
        r3_cands = json.loads(r3_cands_path.read_text()).get("candidates", [])
        r3_vmap = {}
        if r3_votes_path.exists():
            r3_vmap = json.loads(r3_votes_path.read_text()).get("votes_by_code", {})
        chars = []
        for c in r3_cands:
            e = r3_vmap.get(c["code"])
            v = e["vote"] if isinstance(e, dict) else (str(e) if e else ".")
            chars.append(v)
        (shrines_dir / "symbol_r3_votes_input.txt").write_text(f"SYM_R3_V1:{''.join(chars)}\n")

    # Also write compact R4 vote string if R4 candidates exist
    if r4_cands_path.exists():
        r4_cands = json.loads(r4_cands_path.read_text()).get("candidates", [])
        r4_vmap = {}
        if r4_votes_path.exists():
            r4_vmap = json.loads(r4_votes_path.read_text()).get("votes_by_code", {})
        chars4 = []
        for c in r4_cands:
            e = r4_vmap.get(c["code"])
            v = e["vote"] if isinstance(e, dict) else (str(e) if e else ".")
            chars4.append(v)
        (shrines_dir / "symbol_r4_votes_input.txt").write_text(f"SYM_R4_V1:{''.join(chars4)}\n")

    # Also write compact R5 vote string if R5 candidates exist
    if r5_cands_path.exists():
        r5_cands = json.loads(r5_cands_path.read_text()).get("candidates", [])
        r5_vmap = {}
        if r5_votes_path.exists():
            r5_vmap = json.loads(r5_votes_path.read_text()).get("votes_by_code", {})
        chars5 = []
        for c in r5_cands:
            e = r5_vmap.get(c["code"])
            v = e["vote"] if isinstance(e, dict) else (str(e) if e else ".")
            chars5.append(v)
        (shrines_dir / "symbol_r5_votes_input.txt").write_text(f"SYM_R5_V1:{''.join(chars5)}\n")

    return dataset


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    ds = rebuild_confirmed_dataset(root)
    print(
        f"Synced authoritative human ground-truth dataset: total={ds['total_votes']} "
        f"| positives={ds['confirmed_positives_count']} | negatives={ds['confirmed_negatives_count']} "
        f"| by_class={ds['counts_by_class']}"
    )
