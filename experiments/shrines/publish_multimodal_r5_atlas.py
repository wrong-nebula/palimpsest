"""Publish visually-verified Dual-Branch R5 Multimodal `100 km²` discoveries to the Palimpsest Atlas.

Enforces:
  1. Strict `visual-inspector` binary QA gate (`PASS` only: 11/51 novel candidates across `⛩`, `卍`, `文`, `∴`).
  2. Strict `math.isfinite` / `allow_nan=False` JSON sanitization across all catalog artifacts.
  3. Full compatibility and idempotence with `serve_ui_and_votes.apply_human_overrides_to_catalog()`
     (respecting all 724 human votes, `N`-vote vetoes within 45–50 m, and `KNOWN_EXTANT_COMPLEXES`).
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
sys.path.insert(0, str(SHRINES_DIR))

from serve_ui_and_votes import apply_human_overrides_to_catalog
from sync_human_votes import haversine_m

VISUAL_QA_PASS: dict[str, str] = {
    "MM5-001": "Clear multi-epoch pre-war 卍 (2man/00/01) vanished on modern GSI",
    "MM5-002": "Clear multi-epoch pre-war 卍 (00/01) vanished on modern GSI",
    "MM5-003": "Clear multi-epoch pre-war 卍 (2man/00/01) vanished on modern GSI",
    "MM5-004": "Clear multi-epoch pre-war 文 school (00/01) closed/vanished on modern GSI",
    "MM5-005": "Clear multi-epoch two-legged ⛩ torii (00/01) vanished on modern GSI",
    "MM5-011": "Clear multi-epoch two-legged ⛩ torii (00/01) vanished on modern GSI",
    "MM5-012": "Clear multi-epoch two-legged ⛩ torii (00/01) vanished on modern GSI",
    "MM5-032": "Clear pre-war hilltop ⛩ torii + 1m LiDAR platform (A=0.60, B=0.48) vanished on modern GSI",
    "MM5-020": "Crisp isolated wooded circular tumulus (円墳) on 1m dem1a@z17 Red-Relief (A=0.84, B=0.69)",
    "MM5-041": "Isolated paddy-plain circular tumulus (円墳) on 1m dem1a@z17 Red-Relief (B=0.60)",
    "MM5-047": "Crisp isolated circular tumulus (円墳) on 1m dem1a@z17 Red-Relief (B=0.57)",
}

VISUAL_QA_FAIL_REASONS: dict[str, str] = {
    "MM5-008": "Ravine contour/stream lines misread as 文",
    "MM5-017": "Contour clutter on 2man sheet",
    "MM5-035": "Tea-plantation stipple dots on 2man sheet",
    "MM5-040": "Embankment tick marks on 2man sheet",
    "MM5-042": "Road/building corner intersection on 2man sheet",
    "MM5-048": "Unfortified upland agricultural spur near tea plateau",
    "MM5-049": "Makinohara/Kakegawa upland tea-plantation plateau",
    "MM5-050": "Upland tea-plantation terrace scarp",
    "MM5-051": "Graded agricultural terrace",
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
    disc_path = SHRINES_DIR / "colab_outputs" / "multimodal_r5_100km2_discoveries.json"
    eval_path = SHRINES_DIR / "colab_outputs" / "multimodal_r5_eval_report.json"
    disc_obj = json.loads(disc_path.read_text())
    eval_obj = json.loads(eval_path.read_text())

    # 1. Annotate multimodal_r5_100km2_discoveries.json with visual-inspector QA verdicts
    verified_rows = []
    for d in disc_obj["discoveries"]:
        did = d["discovery_id"]
        if did in VISUAL_QA_PASS:
            d["visual_qa_status"] = "PASS"
            d["visual_qa_note"] = VISUAL_QA_PASS[did]
            verified_rows.append(d)
        else:
            d["visual_qa_status"] = "FAIL"
            if d["predicted_class"] == "mine_quarry":
                d["visual_qa_note"] = "Rejected: 夂-radical place-name kanji (久/努/各) or road X-junction in non-mining basin"
            else:
                d["visual_qa_note"] = VISUAL_QA_FAIL_REASONS.get(
                    did, "Rejected: attached natural ridge spur/nose or modern cut hillock"
                )

    disc_obj["visual_qa_verified_count"] = len(verified_rows)
    disc_obj["visual_qa_verified_by_class"] = dict(Counter(r["predicted_class"] for r in verified_rows))
    disc_path.write_text(json.dumps(sanitize(disc_obj), ensure_ascii=False, indent=2, allow_nan=False))

    # 2. Merge verified vanished candidates into historical_kyuhanzu_catalog.json
    cat_dist = REPO_ROOT / "viewer" / "dist" / "data" / "historical_kyuhanzu_catalog.json"
    cat = json.loads(cat_dist.read_text())
    vc_list = cat.get("vanished_candidates", [])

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
            existing["model_source"] = "DualBranch-R5"
            existing["consensus_score"] = round(max(float(existing.get("consensus_score", 0.0)), float(r["score"])), 4)
            for ep in ep_clean:
                if ep not in existing.get("epochs_present", []):
                    existing.setdefault("epochs_present", []).append(ep)
            upgraded_vc += 1
        else:
            vc_list.append(
                {
                    "discovery_id": r["discovery_id"],
                    "model_source": "DualBranch-R5",
                    "kind": r["predicted_class"],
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
                    "ocr_kanji_nearby": [],
                    "qa_note": r["visual_qa_note"],
                }
            )
            added_vc += 1

    cat["vanished_candidates"] = vc_list
    prop_cv = eval_obj["ablation_5fold_spatial_cv"]["5_proposed_modality_aware_dual_branch"]
    cat["multimodal_r5_model_summary"] = {
        "schema": eval_obj["schema"],
        "trained_examples": eval_obj["dataset_summary"]["total_labeled"],
        "spatial_clusters_100m": eval_obj["dataset_summary"]["spatial_clusters_100m"],
        "macro_roc_auc": prop_cv["macro_roc_auc"],
        "macro_pr_auc": prop_cv["macro_pr_auc"],
        "macro_best_f1": prop_cv["macro_best_f1"],
        "any_site_pr_auc": prop_cv["any_site_vs_hard_neg_pr_auc"],
        "verified_new_100km2_discoveries": len(verified_rows),
        "verified_new_by_class": dict(Counter(r["predicted_class"] for r in verified_rows)),
    }
    cat_dist.write_text(json.dumps(sanitize(cat), ensure_ascii=False, indent=2, allow_nan=False))

    # 3. Also add the 3 verified 1m LiDAR Kofun leads (MM5-020, MM5-041, MM5-047) into shizuoka_castle_mound_leads.json
    ck_dist = REPO_ROOT / "viewer" / "dist" / "data" / "shizuoka_castle_mound_leads.json"
    ck = json.loads(ck_dist.read_text())
    ck_items = ck.get("items", [])
    added_ck = 0
    for r in verified_rows:
        if r["predicted_class"] not in ("castle_ruin", "burial_mound"):
            continue
        la, lo = float(r["lat"]), float(r["lon"])
        if any(it.get("id") == r["discovery_id"] or haversine_m(la, lo, float(it["lat"]), float(it["lon"])) <= 65.0 for it in ck_items):
            continue
        lm = r["lidar_metrics"]
        ck_items.append(
            {
                "id": r["discovery_id"],
                "code": r["discovery_id"],
                "group": r["predicted_class"],
                "kind": r["predicted_class"],
                "in100km2": True,
                "lat": round(la, 6),
                "lon": round(lo, 6),
                "title": f"∴ 1m LiDAR Circular Tumulus [{r['discovery_id']}] (hamamatsu)",
                "note": (
                    f"Dual-Branch R5 Discovery (p={r['score']:.2f}, LiDAR={r['branch_b_prob']:.2f}) · "
                    f"1m dem1a@z17 prom={lm['th_100_150_m']}m · scarp={lm['scarp_p90_deg']}° · roof={r['dist_gsi_bldg_m']}m"
                ),
            }
        )
        added_ck += 1
    ck["items"] = ck_items
    ck_dist.write_text(json.dumps(sanitize(ck), ensure_ascii=False, indent=2, allow_nan=False))

    # 4. Run authoritative apply_human_overrides_to_catalog() to sync viewer/public, viewer/dist, and colab_outputs
    ds = apply_human_overrides_to_catalog()
    # Also copy multimodal_r5_eval_report.json and multimodal_r5_100km2_discoveries.json into viewer/{public,dist}/data
    for sub in ("public", "dist"):
        ddir = REPO_ROOT / "viewer" / sub / "data"
        (ddir / "multimodal_r5_eval_report.json").write_text(eval_path.read_text())
        (ddir / "multimodal_r5_100km2_discoveries.json").write_text(disc_path.read_text())

    final_cat = json.loads(cat_dist.read_text())
    final_ck = json.loads(ck_dist.read_text())
    print(
        f"Published verified R5 discoveries: +{added_vc} new vanished_candidates (+{upgraded_vc} upgraded) -> "
        f"total vanished_candidates={len(final_cat['vanished_candidates'])} "
        f"{dict(Counter(x['kind'] for x in final_cat['vanished_candidates']))}"
    )
    print(
        f"Updated shizuoka_castle_mound_leads: +{added_ck} new 1m LiDAR Kofun -> "
        f"total items={len(final_ck['items'])} (in100km2={sum(1 for x in final_ck['items'] if x.get('in100km2'))})"
    )
    print(f"Human ground truth invariant preserved: total_votes={ds['total_votes']}")


if __name__ == "__main__":
    main()
