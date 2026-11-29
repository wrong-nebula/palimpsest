"""Append Wave-3 visual-QA PASS/FAIL entries into `r8_augmented_training_bank.json`.

Strictly preserves `confirmed_human_dataset.json` (zero edits to human-voted ground truth).
"""
from __future__ import annotations

import json
from pathlib import Path

from sync_human_votes import haversine_m


def main() -> None:
    shrines_dir = Path(__file__).resolve().parent
    colab_out = shrines_dir / "colab_outputs"
    bank_path = shrines_dir / "r8_augmented_training_bank.json"
    human_path = shrines_dir / "confirmed_human_dataset.json"

    human = json.loads(human_path.read_text())
    human_recs = human.get("confirmed_sites", []) + human.get("rejected_sites", []) + human.get("unsure_sites", [])
    human_pts = [(float(r["lat"]), float(r["lon"])) for r in human_recs]

    bank = json.loads(bank_path.read_text())
    hns = [x for x in bank["wide_area_hard_negatives"] if not str(x.get("code", "")).startswith("W3-")]
    pos = [x for x in bank["verified_aux_positives"] if not str(x.get("code", "")).startswith("W3-")]

    existing_pts = [(float(x["lat"]), float(x["lon"])) for x in hns + pos] + human_pts
    added_hn, added_pos = 0, 0

    for fname in ("wave3_japan_detections.json", "wave3b_symbols_detections.json"):
        fp = colab_out / fname
        if not fp.exists():
            continue
        obj = json.loads(fp.read_text())
        for c in obj.get("candidates", []):
            st = c.get("qa_status")
            if st not in ("PASS", "FAIL"):
                continue
            la, lo = float(c["lat"]), float(c["lon"])
            if any(haversine_m(la, lo, ela, elo) <= 45.0 for ela, elo in existing_pts):
                continue
            code = c["code"]
            pred_cls = c.get("predicted_class", "burial_mound")
            reason = c.get("qa_reason", "")
            note = f"[QA {st}] {reason} · {c.get('bucket_note', '')}".strip()
            if st == "FAIL":
                hns.append(
                    {
                        "id": f"R8-HN-{code}",
                        "code": code,
                        "round": "R8_wave3_qa_hn",
                        "is_positive": False,
                        "human_vote": "N",
                        "confirmed_class": "negative",
                        "confirmed_label": "Hard Negative (Wave-3 Nationwide Visual QA)",
                        "false_positive_class": pred_cls,
                        "qa_note": note,
                        "region_folder": c.get("region_folder", "japan"),
                        "epoch": c.get("epoch", "2man"),
                        "lat": round(la, 6),
                        "lon": round(lo, 6),
                    }
                )
                added_hn += 1
            else:
                modality = "historical_map" if c.get("cand_type") == "vanished_sym" else "lidar_relief"
                pos.append(
                    {
                        "id": f"R8-POS-{code}",
                        "code": code,
                        "round": "R8_wave3_qa_pos",
                        "is_positive": True,
                        "human_vote": "QA_PASS",
                        "confirmed_class": pred_cls,
                        "secondary_classes": [],
                        "confirmed_label": f"QA-Verified Wave-3 ({pred_cls})",
                        "evidence_modality": modality,
                        "qa_note": note,
                        "site_name": c.get("site_name", ""),
                        "region_folder": c.get("region_folder", "japan"),
                        "region_short": c.get("region_short", ""),
                        "epoch": c.get("epoch", "2man"),
                        "lat": round(la, 6),
                        "lon": round(lo, 6),
                    }
                )
                added_pos += 1
            existing_pts.append((la, lo))

    bank["wide_area_hard_negatives"] = hns
    bank["verified_aux_positives"] = pos
    bank["counts"]["wide_area_hard_negatives_total"] = len(hns)
    bank["counts"]["verified_aux_positives_total"] = len(pos)
    bank["counts"]["wave3_hard_negatives_added"] = added_hn
    bank["counts"]["wave3_verified_positives_added"] = added_pos
    bank_path.write_text(json.dumps(bank, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Updated r8_augmented_training_bank.json: +{added_pos} aux positives ({len(pos)} total), +{added_hn} hard negatives ({len(hns)} total)")


if __name__ == "__main__":
    main()
