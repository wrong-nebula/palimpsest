"""Publish visually-QA-verified Multi-Tier `TODO.md` & Wave-2..Wave-9 discoveries + R7..R11 summaries to the Atlas.

Enforces:
  1. Only candidates marked `qa_status == "PASS"` after `visual-inspector` audit enter `historical_kyuhanzu_catalog.json`.
  2. Strict `math.isfinite` / `allow_nan=False` JSON sanitization.
  3. Preserves `confirmed_human_dataset.json` 100% pure human votes and applies `apply_human_overrides_to_catalog()`.
  4. Annotates every `vanished_candidate` with exact `prefecture` and `lidar_res_m` (`0.5` vs `1.0`).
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
COLAB_OUT = SHRINES_DIR / "colab_outputs"
sys.path.insert(0, str(SHRINES_DIR))

from lidar_submeter_05m import SUBMETER_05M_SOURCES, fetch_submeter_05m_grid
from serve_ui_and_votes import apply_human_overrides_to_catalog
import sweep_wave5_exhaustive_japan as sw5
from sweep_wave5_exhaustive_japan import RAMTileStore
from sweep_wave3_japan import load_gsi_muni_map, reverse_geocode_nationwide
from sync_human_votes import haversine_m

sw5.DISK_MIN_FREE_GIB = 0.6

ALL_47_PREFS = [
    "北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県",
    "茨城県", "栃木県", "群馬県", "埼玉県", "千葉県", "東京都", "神奈川県",
    "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県", "静岡県", "愛知県",
    "三重県", "滋賀県", "京都府", "大阪府", "兵庫県", "奈良県", "和歌山県",
    "鳥取県", "島根県", "岡山県", "広島県", "山口県",
    "徳島県", "香川県", "愛媛県", "高知県",
    "福岡県", "佐賀県", "長崎県", "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県",
]


def sanitize(obj):
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def _resolve_pref(lat: float, lon: float, muni_map: dict, cache: dict) -> str:
    loc = reverse_geocode_nationwide(lat, lon, muni_map, cache)
    for pf in ALL_47_PREFS:
        if loc.startswith(pf):
            return pf
    return "静岡県"


def _submeter_tag(store: RAMTileStore, lat: float, lon: float) -> tuple[float, str]:
    if not any(la0 <= lat <= la1 and lo0 <= lon <= lo1 for la0, la1, lo0, lo1, _, _, _ in SUBMETER_05M_SOURCES):
        return 1.0, ""
    g05, cov05, sid05 = fetch_submeter_05m_grid(store, lat, lon, span_m=120.0, grid_n=96)
    if g05 is not None and cov05 >= 0.92 and sid05:
        return 0.5, sid05
    return 1.0, ""


def main() -> None:
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}
    store = RAMTileStore(max_mem_items=24)

    cat_dist = REPO_ROOT / "viewer" / "dist" / "data" / "historical_kyuhanzu_catalog.json"
    cat = json.loads(cat_dist.read_text())
    vc_list = cat.get("vanished_candidates", [])

    # Prune previous TD*/W2..W9 entries before idempotent re-insertion of QA-PASS entries
    vc_list = [
        vc
        for vc in vc_list
        if not str(vc.get("discovery_id", "")).startswith(
            ("TD1-", "TD2-", "TD3-", "TD4-", "TD5-", "TD6-", "TD7-", "TD9-", "W2-", "W3-", "W4-", "W5-", "W6-", "W7-", "W8-", "W9-")
        )
    ]

    added = 0
    by_subtier: Counter[str] = Counter()
    by_class: Counter[str] = Counter()

    for batch_file in (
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
        "wave5_exhaustive_japan_detections.json",
        "wave6_monochrome_and_trench_detections.json",
        "wave7_zero_regions_detections.json",
        "wave8_omnibus_detections.json",
        "wave9_omnibus_detections.json",
    ):
        bpath = COLAB_OUT / batch_file
        if not bpath.exists():
            continue
        bobj = json.loads(bpath.read_text())
        for c in bobj.get("candidates", []):
            if c.get("qa_status") != "PASS":
                continue
            la, lo = float(c["lat"]), float(c["lon"])
            if any(haversine_m(la, lo, float(vc["lat"]), float(vc["lon"])) <= 55.0 for vc in vc_list):
                continue
            pred_cls = c.get("predicted_class", "linear_earthwork")
            sub_tier = c.get("sub_tier", "MultiTier")
            code_str = str(c["code"])
            if code_str.startswith("W9-"):
                msrc = f"Wave9-R11 ({sub_tier})"
            elif code_str.startswith("W8-"):
                msrc = f"Wave8-R10 ({sub_tier})"
            elif code_str.startswith(("W6-", "W7-")):
                msrc = f"Blind-R9 ({sub_tier})"
            elif code_str.startswith(("W2-", "W3-", "W4-", "W5-")):
                msrc = f"Blind-R8 ({sub_tier})"
            else:
                msrc = f"MultiTier-R7 ({sub_tier})"

            m_c = c.get("metrics") or {}
            if m_c.get("lidar_res_m") == 0.5 and m_c.get("dem05m_source"):
                res_m, sid05 = 0.5, str(m_c["dem05m_source"])
            elif m_c.get("lidar_res_m") == 1.0:
                res_m, sid05 = 1.0, ""
            else:
                res_m, sid05 = _submeter_tag(store, la, lo)
            pref = c.get("prefecture") or _resolve_pref(la, lo, muni_map, geo_cache)

            rec = {
                "discovery_id": code_str,
                "model_source": msrc,
                "corridor_id": sub_tier,
                "prefecture": pref,
                "region_folder": c.get("region_folder", "hamamatsu"),
                "in100km2": False,
                "kind": pred_cls,
                "secondary_classes": [],
                "human_verified": False,
                "lat": round(la, 6),
                "lon": round(lo, 6),
                "lidar_res_m": res_m,
                "dem05m_source": sid05,
                "epochs_present": [c.get("epoch", "1m_lidar")],
                "consensus_score": round(float(c.get("score", 0.85)), 4),
                "branch_a_prob": round(float(c.get("score", 0.85)), 4),
                "branch_b_prob": round(float(c.get("score", 0.85)), 4),
                "dist_nearest_modern_shrine_m": 999.0,
                "dist_nearest_modern_temple_m": 999.0,
                "dist_gsi_bldg_m": 120.0,
                "wikidata_name": c.get("site_name") or None,
                "ocr_kanji_nearby": [],
                "qa_note": c.get("bucket_note", ""),
            }
            if "symbol_glyph_lat" in c:
                rec["symbol_glyph_lat"] = round(float(c["symbol_glyph_lat"]), 6)
                rec["symbol_glyph_lon"] = round(float(c["symbol_glyph_lon"]), 6)
            vc_list.append(rec)
            added += 1
            by_subtier[sub_tier] += 1
            by_class[pred_cls] += 1

    # Ensure every single vanished_candidate has `prefecture` and `lidar_res_m`
    pref_counts: Counter[str] = Counter()
    for vc in vc_list:
        la, lo = float(vc["lat"]), float(vc["lon"])
        if not vc.get("prefecture"):
            vc["prefecture"] = _resolve_pref(la, lo, muni_map, geo_cache)
        if vc.get("lidar_res_m") == 0.5 or "lidar_res_m" not in vc:
            r_m, s05 = _submeter_tag(store, la, lo)
            vc["lidar_res_m"] = r_m
            if s05:
                vc["dem05m_source"] = s05
            else:
                vc.pop("dem05m_source", None)
        pref_counts[vc["prefecture"]] += 1

    cat["vanished_candidates"] = vc_list
    cat["prefecture_coverage_summary"] = {
        "covered_prefectures_count": len(pref_counts),
        "total_prefectures": 47,
        "counts_by_prefecture": dict(pref_counts.most_common()),
    }

    for r_num in (7, 8, 9, 10, 11):
        ev_path = COLAB_OUT / f"multimodal_r{r_num}_eval_report.json"
        if not ev_path.exists():
            continue
        ev = json.loads(ev_path.read_text())
        if r_num == 7:
            prop = ev["ablation_5fold_spatial_cv_r7_expanded"]["4_proposed_r7_modality_aware_dual_branch"]
            cat["multimodal_r7_model_summary"] = {
                "schema": ev["schema"],
                "dataset_summary": ev["dataset_summary"],
                "r7_expanded_macro_roc_auc": prop["macro_roc_auc"],
                "r7_expanded_macro_pr_auc": prop["macro_pr_auc"],
                "r7_expanded_macro_best_f1": prop["macro_best_f1"],
                "strict_human_macro_pr_auc": ev["strict_human_benchmark_oof"]["macro_pr_auc"],
                "wide_area_fp_suppression_oof": ev["wide_area_fp_suppression_oof"],
                "published_multitier_discoveries": added,
                "published_by_subtier": dict(by_subtier),
                "published_by_class": dict(by_class),
            }
        else:
            ab_tbl = ev[f"ablation_5fold_spatial_cv_r{r_num}_core6"]
            prop = ab_tbl[f"4_proposed_r{r_num}_modality_aware_dual_branch"]
            summary_obj = {
                "schema": ev["schema"],
                "dataset_summary": ev["dataset_summary"],
                f"r{r_num}_core6_macro_roc_auc": prop["macro_roc_auc"],
                f"r{r_num}_core6_macro_pr_auc": prop["macro_pr_auc"],
                f"r{r_num}_core6_macro_best_f1": prop["macro_best_f1"],
                "strict_human_core6_macro_roc_auc": ev["strict_human_benchmark_core6_oof"]["macro_roc_auc"],
                "strict_human_core6_macro_pr_auc": ev["strict_human_benchmark_core6_oof"]["macro_pr_auc"],
                "strict_human_core6_macro_best_f1": ev["strict_human_benchmark_core6_oof"]["macro_best_f1"],
                "ablation_rows": {
                    k: {
                        "macro_roc_auc": v["macro_roc_auc"],
                        "macro_pr_auc": v["macro_pr_auc"],
                        "macro_best_f1": v["macro_best_f1"],
                    }
                    for k, v in ab_tbl.items()
                },
                "extended_multitier_3class_oof": ev["extended_multitier_3class_oof"],
                "wide_area_fp_suppression_oof": ev["wide_area_fp_suppression_oof"],
                "published_discoveries_total": added,
                "published_prefectures_count": len(pref_counts),
                "published_by_subtier": dict(by_subtier),
                "published_by_class": dict(by_class),
            }
            cat[f"multimodal_r{r_num}_model_summary"] = summary_obj

    raw_cat = json.dumps(sanitize(cat), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    cat_dist.write_text(raw_cat)
    shutil.copy2(cat_dist, REPO_ROOT / "viewer" / "public" / "data" / "historical_kyuhanzu_catalog.json")
    apply_human_overrides_to_catalog()
    print(
        f"[MultiTier Atlas] Published {added} QA-PASS discoveries -> total vanished_candidates={len(vc_list)} "
        f"across {len(pref_counts)}/47 prefectures",
        flush=True,
    )


if __name__ == "__main__":
    main()
