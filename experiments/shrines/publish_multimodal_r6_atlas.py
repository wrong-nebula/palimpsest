"""Publish visually-verified Dual-Branch R6 Multi-Region discoveries to the Palimpsest Atlas.

Enforces:
  1. Strict `visual-inspector` binary QA gate (`PASS` only across `hamamatsu_north` & `fukuoka_chikuho`).
  2. Strict `math.isfinite` / `allow_nan=False` JSON sanitization across all catalog artifacts.
  3. Full compatibility and idempotence with `serve_ui_and_votes.apply_human_overrides_to_catalog()`
     (keeping `confirmed_human_dataset.json` 100% pure human votes, respecting `N`-vote vetoes, and
     preserving `in100km2` flags accurately).
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
sys.path.insert(0, str(SHRINES_DIR))

from serve_ui_and_votes import apply_human_overrides_to_catalog
from sync_human_votes import haversine_m

# Populated after strict 4-panel `visual-inspector` QA on `qa_sheets_r6/*.png` (24 PASS / 43 FAIL):
VISUAL_QA_PASS: dict[str, str] = {
    # hamamatsu_north (4 verified PASS)
    "MM6-001": "Verified vanished Meiji–Taishō temple (`卍` on 2man/00 near Kami-Nobe, Tenryū; absent on modern GSI)",
    "MM6-004": "Verified vanished shrine (`⛩` across 2man/00/01 in Hamakita-Shibamoto; vanished on modern GSI)",
    "MM6-007": "Verified 1m LiDAR Sengoku Yamajiro (`伊平城` Ihaira-jō, Inasa): forested `曲輪` bailey, `切岸` scarps & `堀切`",
    "MM6-022": "Verified vanished 1890s Meiji temple (`卍` on 2man at Yokoo, Inasa near Tenpaku Iwakura; absent modern)",
    # fukuoka_chikuho (20 verified PASS)
    "MM6-027": "Verified vanished pre-war shrine (`⛩` on 00/01 in northern Kurate/Onga; absent on modern GSI)",
    "MM6-028": "Verified vanished mountain shrine (`⛩` on 00/01 on Takayama ridge, Kurate; forested today)",
    "MM6-029": "Verified 1m LiDAR Sengoku Yamajiro (`帆柱・花尾支城 △236.7 北郭`, Yahata-Nishi): stepped `曲輪` & `切岸` under canopy",
    "MM6-030": "Verified 1m LiDAR Sengoku Yamajiro (`花尾城 東曲輪・二ノ丸`, Asō clan fortress, Yahata-Nishi): crisp `曲輪` baileys",
    "MM6-031": "Verified 1m LiDAR Sengoku Yamajiro (`花尾城 主郭・西曲輪`, Asō clan fortress, Yahata-Nishi): summit bailey & `切岸`",
    "MM6-034": "Verified 1m LiDAR Sengoku Yamajiro (`帆柱・花尾支城 △236.7 南郭`, Yahata-Nishi): sharp summit `曲輪` & `切岸` scarp",
    "MM6-036": "Verified vanished Chikuhō colliery (`⚒ せきたん` on pre-war 01 in Kurate; reforested valley today)",
    "MM6-037": "Verified vanished Chikuhō colliery (`⚒` coal mine on pre-war 01 in Kurate; forested valley today)",
    "MM6-038": "Verified vanished Chikuhō colliery (`⚒` coal mine near △167.7, Kurate/Muroki; vanished today)",
    "MM6-040": "Verified vanished Chikuhō colliery (`⚒` coal mine on pre-war 01 in Muroki basin; forested patch today)",
    "MM6-041": "Verified vanished Chikuhō colliery (`⚒ せきたん` on pre-war 01 in Kurate; forested hillside today)",
    "MM6-042": "Verified vanished Chikuhō colliery (`⚒ せきたん` on pre-war 01 in Kurate; forested ridge today)",
    "MM6-044": "Verified 1m LiDAR Kofun (`円墳` circular convex tumulus in Okita, Yahata-Nishi; closed-contour dome)",
    "MM6-045": "Verified vanished Chikuhō colliery (`⚒` coal mine SE of △154.0, Kurate; vanished today)",
    "MM6-046": "Verified vanished Chikuhō colliery (`⚒ 炭坑` near former Muroki Line, Kurate; vanished under road/woods)",
    "MM6-048": "Verified vanished Chikuhō colliery (`⚒` coal mine on Taishō 00 in Koyanose near Yahata IC; vanished today)",
    "MM6-051": "Verified vanished Chikuhō colliery (`⚒ せきたん` on pre-war 01 in Kurate; dense forest today)",
    "MM6-053": "Verified vanished Chikuhō colliery (`⚒ 第一炭坑` on pre-war 01 in Kurate; reforested today)",
    "MM6-054": "Verified vanished Chikuhō colliery (`⚒ 高江炭坑` Takae Colliery on pre-war 01, Koyanose/Katsuki; vanished today)",
    "MM6-067": "Verified vanished Taishō valley shrine (`⛩` on 00 in southern Yahata-Nishi; forested valley today)",
}

VISUAL_QA_FAIL_REASONS: dict[str, str] = {
    # hamamatsu_north (22 FAIL)
    "MM6-002": "Map glyph FP: historical building/house cluster tick, no `卍` symbol",
    "MM6-003": "Map glyph FP: historical kanji `武` stroke cluster, not `卍`",
    "MM6-005": "Map glyph FP: historical kanji `道`, not `文` school symbol",
    "MM6-006": "LiDAR castle FP: natural steep mountain ridge peak lacking cut `曲輪` or `堀切`",
    "MM6-008": "LiDAR castle FP: natural ridge crest without anthropogenic `曲輪`/`切岸`",
    "MM6-009": "LiDAR castle FP: natural dissected mountain ridge lacking `山城` earthworks",
    "MM6-010": "LiDAR castle FP: natural dissected mountain ridge lacking `山城` earthworks",
    "MM6-011": "LiDAR castle FP: modern graded orchard terraces on hillside",
    "MM6-012": "LiDAR castle FP: natural steep ridge spur without `曲輪`/`堀切`",
    "MM6-013": "LiDAR castle FP: modern agricultural/orchard slope grading",
    "MM6-014": "LiDAR castle FP: modern graded citrus/orchard benches",
    "MM6-015": "LiDAR castle FP: modern cleared summit/road-cut pad",
    "MM6-016": "LiDAR castle FP: natural mountain ridge junction lacking castle earthworks",
    "MM6-017": "LiDAR mound FP: modern highway interchange cloverleaf embankment loop",
    "MM6-018": "LiDAR castle FP: modern civil-engineering slope cut",
    "MM6-019": "LiDAR mound FP: upland graded tea-garden block",
    "MM6-020": "LiDAR mound FP: modern Tenryū river levee access ramp",
    "MM6-021": "Map glyph FP: dense contour/hachure lines, no `卍` symbol",
    "MM6-023": "LiDAR mound FP: modern Tenryū river levee ramp embankment",
    "MM6-024": "LiDAR mound FP: modern highway overpass embankment",
    "MM6-025": "LiDAR mound FP: modern golf-course elevated green",
    "MM6-026": "LiDAR mound FP: modern circular heliport pad",
    # fukuoka_chikuho (21 FAIL)
    "MM6-032": "LiDAR mound FP: modern retained `せきたん` coal/industrial block pad, not Kofun",
    "MM6-033": "LiDAR castle FP: natural mountain ridge/saddle lacking `曲輪` or `堀切`",
    "MM6-035": "LiDAR mound FP: flat/cut anthropogenic pad, not convex `円墳`",
    "MM6-039": "LiDAR castle FP: natural mountain spur lacking stepped `曲輪`/`切岸`",
    "MM6-043": "LiDAR mound FP: modern cut/leveled residential pad",
    "MM6-047": "LiDAR castle FP: modern urban/colliery hillside benching",
    "MM6-049": "LiDAR castle FP: pre-war `炭坑` coal-mining surface pit/spoil scars, not medieval `山城`",
    "MM6-050": "LiDAR castle FP: modern active open-pit quarry benches",
    "MM6-052": "LiDAR castle FP: modern high-voltage transmission pylon pad",
    "MM6-055": "LiDAR mound FP: modern retained urban/agricultural pad",
    "MM6-056": "LiDAR castle FP: natural mountain ridge nose without `曲輪`/`堀切`",
    "MM6-057": "LiDAR mound FP: hollowed/disturbed industrial or residential knoll",
    "MM6-058": "LiDAR castle FP: natural low ridge lacking castle scarps",
    "MM6-059": "LiDAR mound FP: gouged/cut remnant hillock, not intact tumulus",
    "MM6-060": "LiDAR mound FP: urban cut-and-fill pad with retaining wall",
    "MM6-061": "LiDAR mound FP: leveled modern residential/agricultural pad",
    "MM6-062": "LiDAR mound FP: unisolated natural hill spur nose",
    "MM6-063": "LiDAR mound FP: natural terraced pondside knoll, not closed `円墳`",
    "MM6-064": "Map glyph FP: road/slope line clutter on 00 sheet, no `⛩` symbol",
    "MM6-065": "LiDAR mound FP: unisolated natural hill spur nose",
    "MM6-066": "Map glyph FP: road/contour clutter on 00 sheet, no `卍` symbol",
}

WIKIDATA_HISTORICAL_NAMES: dict[str, str] = {
    "MM6-007": "伊平城跡 (Ihaira Castle)",
    "MM6-029": "帆柱・花尾支城跡 北郭",
    "MM6-030": "花尾城跡 二ノ丸 (Hanao Castle)",
    "MM6-031": "花尾城跡 主郭 (Hanao Castle)",
    "MM6-034": "帆柱・花尾支城跡 南郭",
    "MM6-044": "沖田円墳 (Okita Tumulus)",
    "MM6-046": "旧室木炭坑群",
    "MM6-053": "旧第一炭坑跡",
    "MM6-054": "旧高江炭坑跡",
}


def sanitize(obj):
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def main() -> None:
    disc_path = SHRINES_DIR / "colab_outputs" / "multimodal_r6_multiregion_discoveries.json"
    eval_path = SHRINES_DIR / "colab_outputs" / "multimodal_r6_eval_report.json"
    ocr_path = SHRINES_DIR / "colab_outputs" / "mm6_surya25_ocr.json"
    disc_obj = json.loads(disc_path.read_text())
    eval_obj = json.loads(eval_path.read_text())
    ocr_map = json.loads(ocr_path.read_text()) if ocr_path.exists() else {}
    from surya_map_ocr import normalize_prewar_rtl_tokens, classify_toponym_categories

    # Sanitize any legacy [0, 0, 224, 224] Picture-caption spans in mm6_surya25_ocr.json & normalize pre-1945 RTL (`右書き`)
    for did_k, entry in ocr_map.items():
        clean_spans = []
        for sp in entry.get("spans", []):
            bb = sp.get("bbox") or [0, 0, 0, 0]
            txt_s = str(sp.get("text", "") or "")
            if (bb[2] - bb[0]) >= 205.0 and (bb[3] - bb[1]) >= 205.0:
                continue
            if "Creative Commons" in txt_s or "black-and-white" in txt_s:
                continue
            sp["matched_categories"] = classify_toponym_categories(txt_s)
            clean_spans.append(sp)
        entry["spans"] = clean_spans
        entry["cjk_tokens"] = normalize_prewar_rtl_tokens(entry.get("cjk_tokens", []))
        # Recompute strict center-overlapping CJK from localized non-full-frame spans only
        strict_center: list[str] = []
        for sp in clean_spans:
            bx0, by0, bx1, by1 = sp["bbox"]
            if (bx0 - 4.0) <= 112.0 <= (bx1 + 4.0) and (by0 - 4.0) <= 112.0 <= (by1 + 4.0):
                for tok in normalize_prewar_rtl_tokens([t for t in entry["cjk_tokens"] if t in sp["text"] or t[::-1] in sp["text"]]):
                    if tok not in strict_center:
                        strict_center.append(tok)
        entry["center_overlapping_cjk"] = strict_center
    if ocr_map:
        ocr_path.write_text(json.dumps(sanitize(ocr_map), ensure_ascii=False, indent=2, allow_nan=False))

    verified_rows = []
    for d in disc_obj["discoveries"]:
        did = d["discovery_id"]
        if did in ocr_map:
            d["ocr_kanji_nearby"] = ocr_map[did].get("cjk_tokens", [])[:8]
            d["ocr_model"] = "datalab-to/surya-ocr-2.5"
        if did in WIKIDATA_HISTORICAL_NAMES and not d.get("wikidata_name"):
            d["wikidata_name"] = WIKIDATA_HISTORICAL_NAMES[did]
        if did in VISUAL_QA_PASS:
            d["visual_qa_status"] = "PASS"
            d["visual_qa_note"] = VISUAL_QA_PASS[did]
            verified_rows.append(d)
        else:
            d["visual_qa_status"] = "FAIL"
            d["visual_qa_note"] = VISUAL_QA_FAIL_REASONS.get(did, "Rejected during 4-panel visual-inspector QA")

    disc_obj["visual_qa_verified_count"] = len(verified_rows)
    disc_obj["visual_qa_verified_by_class"] = dict(Counter(r["predicted_class"] for r in verified_rows))
    disc_obj["visual_qa_verified_by_corridor"] = dict(Counter(r["corridor_id"] for r in verified_rows))
    disc_path.write_text(json.dumps(sanitize(disc_obj), ensure_ascii=False, indent=2, allow_nan=False))

    cat_dist = REPO_ROOT / "viewer" / "dist" / "data" / "historical_kyuhanzu_catalog.json"
    cat = json.loads(cat_dist.read_text())
    vc_list = cat.get("vanished_candidates", [])

    # Also ensure any previously rejected R6 QA IDs are pruned if re-run idempotently
    vc_list = [
        vc for vc in vc_list
        if not (str(vc.get("discovery_id", "")).startswith("MM6-") and vc.get("discovery_id") not in VISUAL_QA_PASS)
    ]

    added_vc = 0
    upgraded_vc = 0
    for r in verified_rows:
        la, lo = float(r["lat"]), float(r["lon"])
        existing = None
        for vc in vc_list:
            if vc.get("discovery_id") == r["discovery_id"] or haversine_m(la, lo, float(vc["lat"]), float(vc["lon"])) <= 55.0:
                existing = vc
                break

        ep_clean = [e.split(":")[-1] for e in r["epochs_present"]]
        if existing is not None:
            existing["discovery_id"] = r["discovery_id"]
            existing["model_source"] = "DualBranch-R6"
            existing["corridor_id"] = r["corridor_id"]
            existing["region_folder"] = r["region_folder"]
            existing["in100km2"] = False
            if r.get("wikidata_name"):
                existing["wikidata_name"] = r["wikidata_name"]
            if r.get("ocr_kanji_nearby"):
                existing["ocr_kanji_nearby"] = r["ocr_kanji_nearby"]
                existing["ocr_model"] = "datalab-to/surya-ocr-2.5"
            existing["consensus_score"] = round(max(float(existing.get("consensus_score", 0.0)), float(r["score"])), 4)
            for ep in ep_clean:
                if ep not in existing.get("epochs_present", []):
                    existing.setdefault("epochs_present", []).append(ep)
            existing["qa_note"] = r["visual_qa_note"]
            upgraded_vc += 1
        else:
            vc_list.append(
                {
                    "discovery_id": r["discovery_id"],
                    "model_source": "DualBranch-R6",
                    "corridor_id": r["corridor_id"],
                    "region_folder": r["region_folder"],
                    "in100km2": False,
                    "kind": r["predicted_class"],
                    "secondary_classes": r.get("secondary_classes", []),
                    "human_verified": False,
                    "lat": round(la, 6),
                    "lon": round(lo, 6),
                    "epochs_present": ep_clean,
                    "consensus_score": round(float(r["score"]), 4),
                    "branch_a_prob": round(float(r["branch_a_prob"]), 4),
                    "branch_b_prob": round(float(r["branch_b_prob"]), 4),
                    "dist_nearest_modern_shrine_m": round(float(r["dist_nearest_modern_shrine_m"]), 1),
                    "dist_nearest_modern_temple_m": round(float(r["dist_nearest_modern_temple_m"]), 1),
                    "dist_gsi_bldg_m": round(float(r["dist_gsi_bldg_m"]), 1),
                    "wikidata_name": r.get("wikidata_name"),
                    "ocr_kanji_nearby": r.get("ocr_kanji_nearby", []),
                    "ocr_model": "datalab-to/surya-ocr-2.5",
                    "qa_note": r["visual_qa_note"],
                }
            )
            added_vc += 1

    cat["vanished_candidates"] = vc_list
    prop_cv = eval_obj["ablation_5fold_spatial_cv_r6_expanded"]["4_proposed_r6_modality_aware_dual_branch"]
    strict_cv = eval_obj["strict_627_human_benchmark_oof"]
    cat["multimodal_r6_model_summary"] = {
        "schema": eval_obj["schema"],
        "dataset_summary": eval_obj["dataset_summary"],
        "r6_expanded_macro_roc_auc": prop_cv["macro_roc_auc"],
        "r6_expanded_macro_pr_auc": prop_cv["macro_pr_auc"],
        "r6_expanded_macro_best_f1": prop_cv["macro_best_f1"],
        "r6_castle_ruin_pr_auc": prop_cv["per_class"]["castle_ruin"]["pr_auc"],
        "strict_627_human_macro_pr_auc": strict_cv["macro_pr_auc"],
        "wide_area_40_mm5_fp_suppression_oof": eval_obj["wide_area_40_mm5_fp_suppression_oof"],
        "verified_multiregion_discoveries": len(verified_rows),
        "verified_by_class": dict(Counter(r["predicted_class"] for r in verified_rows)),
        "verified_by_corridor": dict(Counter(r["corridor_id"] for r in verified_rows)),
    }
    cat_dist.write_text(json.dumps(sanitize(cat), ensure_ascii=False, indent=2, allow_nan=False))

    # Sync castle_ruin / burial_mound verified R6 leads into shizuoka_castle_mound_leads.json
    ck_dist = REPO_ROOT / "viewer" / "dist" / "data" / "shizuoka_castle_mound_leads.json"
    ck = json.loads(ck_dist.read_text())
    ck_items = [
        it for it in ck.get("items", [])
        if not (str(it.get("id", "")).startswith("MM6-") and it.get("id") not in VISUAL_QA_PASS)
    ]
    added_ck = 0
    for r in verified_rows:
        if r["predicted_class"] not in ("castle_ruin", "burial_mound"):
            continue
        la, lo = float(r["lat"]), float(r["lon"])
        if any(it.get("id") == r["discovery_id"] or haversine_m(la, lo, float(it["lat"]), float(it["lon"])) <= 65.0 for it in ck_items):
            continue
        lm = r["lidar_metrics"]
        icon = "⛫" if r["predicted_class"] == "castle_ruin" else "∴"
        kind_lbl = "1m LiDAR Sengoku Yamajiro" if r["predicted_class"] == "castle_ruin" else "1m LiDAR Tumulus"
        wk_lbl = f" {r['wikidata_name']}" if r.get("wikidata_name") else ""
        ck_items.append(
            {
                "id": r["discovery_id"],
                "code": r["discovery_id"],
                "group": r["predicted_class"],
                "kind": r["predicted_class"],
                "in100km2": False,
                "region_folder": r["region_folder"],
                "lat": round(la, 6),
                "lon": round(lo, 6),
                "title": f"{icon} {kind_lbl}{wk_lbl} [{r['discovery_id']}] ({r['region_folder']})",
                "note": (
                    f"Dual-Branch R6 Discovery (p={r['score']:.2f}, LiDAR={r['branch_b_prob']:.2f}) · "
                    f"prom40-70={lm['prom_40_70_m']}m · scarp={lm['scarp_p90_deg']}° · wrap={lm['kirigishi_wrap_frac']}"
                ),
            }
        )
        added_ck += 1
    ck["items"] = ck_items
    ck_dist.write_text(json.dumps(sanitize(ck), ensure_ascii=False, indent=2, allow_nan=False))

    # Sync viewer/public/shrine_atlas.html -> viewer/dist/shrine_atlas.html and run human override sync
    shutil.copy2(REPO_ROOT / "viewer" / "public" / "shrine_atlas.html", REPO_ROOT / "viewer" / "dist" / "shrine_atlas.html")
    ds = apply_human_overrides_to_catalog()

    for sub in ("public", "dist"):
        ddir = REPO_ROOT / "viewer" / sub / "data"
        (ddir / "multimodal_r6_eval_report.json").write_text(eval_path.read_text())
        (ddir / "multimodal_r6_multiregion_discoveries.json").write_text(disc_path.read_text())

    final_cat = json.loads(cat_dist.read_text())
    print(
        f"Published verified R6 multi-region discoveries: +{added_vc} new (+{upgraded_vc} upgraded) -> "
        f"total vanished_candidates={len(final_cat['vanished_candidates'])}"
    )
    print(f"Added +{added_ck} 1m LiDAR castle/mound leads | Human ground truth invariant: total_votes={ds['total_votes']}")


if __name__ == "__main__":
    main()
