"""Local UI & Real-Time Ground-Truth Vote Server (`127.0.0.1:4173`).

Serves `viewer/dist` AND persists every human classification vote immediately into:
  1. `experiments/shrines/symbol_r3_human_votes.json` (for Round-3 `V301`..`V520` cards)
  2. `experiments/shrines/atlas_manual_confirmations.json` (for any site confirmed/reclassified in `shrine_atlas.html`)
  3. `experiments/shrines/confirmed_human_dataset.json` + `viewer/{dist,public}/data/confirmed_human_dataset.json`
  4. Enforces human votes onto `historical_kyuhanzu_catalog.json` so human confirmations (`T`=Shrine, `M`=Temple,
     `B`=School, `K`=Mine, `C`=Ruin, `N`=Rejected) ALWAYS override model predictions!
"""
from __future__ import annotations

import json
import math
import mimetypes
import threading
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from sync_human_votes import VOTE_TO_CLASS, haversine_m, rebuild_confirmed_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
DIST_DIR = REPO_ROOT / "viewer" / "dist"
PUBLIC_DIR = REPO_ROOT / "viewer" / "public"
LOCK = threading.Lock()


def apply_human_overrides_to_catalog() -> dict:
    """Ensure every human vote in `confirmed_human_dataset.json` is enforced on `historical_kyuhanzu_catalog.json`."""
    ds = rebuild_confirmed_dataset(REPO_ROOT)
    cat_path = DIST_DIR / "data" / "historical_kyuhanzu_catalog.json"
    if not cat_path.exists():
        return ds

    cat = json.loads(cat_path.read_text())
    confirmed_pos = ds.get("confirmed_sites", [])
    rejected_neg = ds.get("rejected_sites", [])

    # 1. Remove any unconfirmed candidate within 45 m of a human `N` vote, and override class if within 55 m of a human positive!
    updated_vanished = []
    matched_pos_ids: set[str] = set()

    for c in cat.get("vanished_candidates", []):
        la, lo = float(c["lat"]), float(c["lon"])
        # Check if matches a positive human confirmation first (positive overrides any nearby negative!)
        best_pos = None
        best_d = 999999.0
        for p in confirmed_pos:
            if p.get("code") and c.get("human_code") == p.get("code"):
                best_pos = p
                best_d = 0.0
                break
            d = haversine_m(la, lo, float(p["lat"]), float(p["lon"]))
            if d <= 55.0 and d < best_d:
                best_pos = p
                best_d = d

        if best_pos is not None:
            matched_pos_ids.add(best_pos["id"])
            if best_pos.get("modern_status") == "extant_on_modern_map":
                continue
            c["kind"] = best_pos["confirmed_class"]
            c["human_verified"] = True
            c["human_code"] = best_pos["code"]
            c["human_confirmed_label"] = best_pos["confirmed_label"]
            c["consensus_score"] = max(float(c.get("consensus_score", 0.95)), 0.99)
            updated_vanished.append(c)
            continue

        # Also exclude sprawling extant temple/shrine complexes (e.g. 油山寺) from vanished_candidates
        if c.get("kind") in ("shrine_torii", "temple_manji", "torii", "manji"):
            from sync_human_votes import KNOWN_EXTANT_COMPLEXES
            if any(haversine_m(la, lo, cla, clo) <= rad for cla, clo, rad in KNOWN_EXTANT_COMPLEXES):
                continue

        # Otherwise, check if vetoed by a human `N` (Not a Symbol) vote within 45 m
        vetoed = any(haversine_m(la, lo, float(n["lat"]), float(n["lon"])) <= 45.0 for n in rejected_neg)
        if vetoed:
            continue
        updated_vanished.append(c)

    # 2. Inject any human-confirmed vanished Shizuoka site not yet listed in `vanished_candidates`!
    for p in confirmed_pos:
        if p["id"] in matched_pos_ids:
            continue
        if p.get("region_folder") == "hamamatsu" and p.get("modern_status") == "vanished_from_modern_map":
            updated_vanished.insert(
                0,
                {
                    "kind": p["confirmed_class"],
                    "human_verified": True,
                    "human_code": p["code"],
                    "human_confirmed_label": p["confirmed_label"],
                    "lat": p["lat"],
                    "lon": p["lon"],
                    "epochs_present": [p["epoch"]] if p.get("epoch") else ["hist"],
                    "consensus_score": 1.0,
                    "dist_nearest_modern_shrine_m": 500.0,
                    "dist_nearest_modern_temple_m": 500.0,
                    "dist_gsi_bldg_m": 99.0,
                    "ocr_kanji_nearby": [],
                },
            )

    # Put human-confirmed sites first, then sort by consensus_score descending
    updated_vanished.sort(key=lambda r: (1 if r.get("human_verified") else 0, float(r.get("consensus_score", 0.0))), reverse=True)
    cat["vanished_candidates"] = updated_vanished
    cat["human_ground_truth_summary"] = {
        "total_votes": ds["total_votes"],
        "confirmed_positives_count": ds["confirmed_positives_count"],
        "confirmed_negatives_count": ds["confirmed_negatives_count"],
        "counts_by_class": ds["counts_by_class"],
    }

    raw_cat = json.dumps(cat, ensure_ascii=False, indent=2)
    for dst in (
        DIST_DIR / "data" / "historical_kyuhanzu_catalog.json",
        PUBLIC_DIR / "data" / "historical_kyuhanzu_catalog.json",
        SHRINES_DIR / "colab_outputs" / "historical_kyuhanzu_catalog.json",
    ):
        if dst.parent.exists():
            dst.write_text(raw_cat)

    # 3. Also sync `shizuoka_castle_mound_leads.json` so human `N` votes prune false leads and `C`/`G` confirmations appear live in Atlas!
    ck_path = DIST_DIR / "data" / "shizuoka_castle_mound_leads.json"
    if ck_path.exists():
        ck = json.loads(ck_path.read_text())
        clean_ck = []
        matched_ck_ids: set[str] = set()
        for it in ck.get("items", []):
            ila, ilo = float(it["lat"]), float(it["lon"])
            best_p = None
            best_d = 999999.0
            for p in confirmed_pos:
                if p["confirmed_class"] not in ("castle_ruin", "burial_mound"):
                    continue
                d = haversine_m(ila, ilo, float(p["lat"]), float(p["lon"]))
                if d <= 65.0 and d < best_d:
                    best_p = p
                    best_d = d
            if best_p is not None:
                matched_ck_ids.add(best_p["id"])
                it["group"] = best_p["confirmed_class"]
                it["kind"] = best_p["confirmed_class"]
                it["code"] = best_p["code"]
                it.setdefault("id", best_p["code"])
                icon = "⛫" if best_p["confirmed_class"] == "castle_ruin" else "∴"
                nm = best_p.get("site_name") or it.get("site_name") or best_p["confirmed_label"]
                it.setdefault("title", f"{icon} {nm} ({best_p.get('region_short') or best_p.get('region_folder', '')})")
                it["human_verified"] = True
                it["human_vote"] = best_p["human_vote"]
                if best_p.get("site_name") and not it.get("site_name"):
                    it["site_name"] = best_p["site_name"]
                clean_ck.append(it)
                continue
            if any(haversine_m(ila, ilo, float(n["lat"]), float(n["lon"])) <= 50.0 for n in rejected_neg):
                continue
            if not it.get("group") and it.get("kind"):
                it["group"] = it["kind"]
            if not it.get("title"):
                icon = "⛫" if it.get("group") == "castle_ruin" else "∴"
                it["title"] = f"{icon} {it.get('site_name') or it.get('code', 'Site')} ({it.get('region_short') or it.get('region_folder', '')})"
            clean_ck.append(it)

        for p in confirmed_pos:
            if p["confirmed_class"] in ("castle_ruin", "burial_mound") and p["id"] not in matched_ck_ids:
                icon = "⛫" if p["confirmed_class"] == "castle_ruin" else "∴"
                nm = p.get("site_name") or p["confirmed_label"]
                reg_s = p.get("region_short") or p.get("region_folder", "hamamatsu")
                clean_ck.append(
                    {
                        "id": p["code"],
                        "code": p["code"],
                        "group": p["confirmed_class"],
                        "kind": p["confirmed_class"],
                        "in100km2": p.get("region_folder") == "hamamatsu",
                        "title": f"{icon} {nm} ({reg_s})",
                        "site_name": nm,
                        "lat": p["lat"],
                        "lon": p["lon"],
                        "region_folder": p.get("region_folder", "hamamatsu"),
                        "region_short": reg_s,
                        "epoch": p.get("epoch", "00"),
                        "score": 0.99,
                        "human_verified": True,
                        "human_vote": p["human_vote"],
                        "note": f"Human Confirmed {p['confirmed_label']} ({p['code']})",
                    }
                )
        raw_ck = json.dumps({"items": clean_ck}, ensure_ascii=False, indent=2)
        for dst in (
            DIST_DIR / "data" / "shizuoka_castle_mound_leads.json",
            PUBLIC_DIR / "data" / "shizuoka_castle_mound_leads.json",
            SHRINES_DIR / "colab_outputs" / "shizuoka_castle_mound_leads.json",
        ):
            if dst.parent.exists():
                dst.write_text(raw_ck)

    return ds


class PalimpsestUIHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIST_DIR), **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        pass

    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/dataset":
            with LOCK:
                ds_path = SHRINES_DIR / "confirmed_human_dataset.json"
                ds = json.loads(ds_path.read_text()) if ds_path.exists() else rebuild_confirmed_dataset(REPO_ROOT)
                r3_path = SHRINES_DIR / "symbol_r3_human_votes.json"
                r3_votes = json.loads(r3_path.read_text()).get("votes_by_code", {}) if r3_path.exists() else {}
                r4_path = SHRINES_DIR / "symbol_r4_human_votes.json"
                r4_votes = json.loads(r4_path.read_text()).get("votes_by_code", {}) if r4_path.exists() else {}
                r5_path = SHRINES_DIR / "symbol_r5_human_votes.json"
                r5_votes = json.loads(r5_path.read_text()).get("votes_by_code", {}) if r5_path.exists() else {}
                r6_path = SHRINES_DIR / "symbol_r6_human_votes.json"
                r6_votes = json.loads(r6_path.read_text()).get("votes_by_code", {}) if r6_path.exists() else {}
                r8_path = SHRINES_DIR / "symbol_r8_human_votes.json"
                r8_votes = json.loads(r8_path.read_text()).get("votes_by_code", {}) if r8_path.exists() else {}
                man_path = SHRINES_DIR / "atlas_manual_confirmations.json"
                manual = json.loads(man_path.read_text()) if man_path.exists() else {}
            self._send_json(
                {
                    "ok": True,
                    "summary": {
                        "total_votes": ds["total_votes"],
                        "confirmed_positives_count": ds["confirmed_positives_count"],
                        "confirmed_negatives_count": ds["confirmed_negatives_count"],
                        "unsure_count": ds["unsure_count"],
                        "counts_by_class": ds["counts_by_class"],
                        "counts_by_round": ds["counts_by_round"],
                    },
                    "r3_votes": r3_votes,
                    "r4_votes": r4_votes,
                    "r5_votes": r5_votes,
                    "r6_votes": r6_votes,
                    "r8_votes": r8_votes,
                    "atlas_confirmations": manual,
                }
            )
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/vote", "/api/vote_batch"):
            self._send_json({"ok": False, "error": "Unknown endpoint"}, status=404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        items = payload.get("votes", [payload]) if parsed.path == "/api/vote_batch" else [payload]

        with LOCK:
            r3_path = SHRINES_DIR / "symbol_r3_human_votes.json"
            r3_obj = json.loads(r3_path.read_text()) if r3_path.exists() else {"votes_by_code": {}}
            r3_map = r3_obj.setdefault("votes_by_code", {})

            r4_path = SHRINES_DIR / "symbol_r4_human_votes.json"
            r4_obj = json.loads(r4_path.read_text()) if r4_path.exists() else {"votes_by_code": {}}
            r4_map = r4_obj.setdefault("votes_by_code", {})

            r5_path = SHRINES_DIR / "symbol_r5_human_votes.json"
            r5_obj = json.loads(r5_path.read_text()) if r5_path.exists() else {"votes_by_code": {}}
            r5_map = r5_obj.setdefault("votes_by_code", {})

            r6_path = SHRINES_DIR / "symbol_r6_human_votes.json"
            r6_obj = json.loads(r6_path.read_text()) if r6_path.exists() else {"votes_by_code": {}}
            r6_map = r6_obj.setdefault("votes_by_code", {})

            r8_path = SHRINES_DIR / "symbol_r8_human_votes.json"
            r8_obj = json.loads(r8_path.read_text()) if r8_path.exists() else {"votes_by_code": {}}
            r8_map = r8_obj.setdefault("votes_by_code", {})

            man_path = SHRINES_DIR / "atlas_manual_confirmations.json"
            man_map = json.loads(man_path.read_text()) if man_path.exists() else {}

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            r6_prefixes = ("MM6-", "TD1-", "TD3-", "TD5-", "R6-")
            r8_prefixes = ("W2-", "R8-")
            for item in items:
                source = item.get("source", "r6")
                code = str(item.get("code") or item.get("id") or "").strip()
                vote = str(item.get("vote") or "").strip().upper()
                if not code:
                    continue
                if vote in ("", "CLEAR", "NONE", "."):
                    if source == "r8" or code.startswith(r8_prefixes):
                        r8_map.pop(code, None)
                    elif source == "r6" or code.startswith(r6_prefixes):
                        r6_map.pop(code, None)
                    elif source == "r5" or code.startswith("C"):
                        r5_map.pop(code, None)
                    elif source == "r4" or code.startswith("M"):
                        r4_map.pop(code, None)
                    elif source == "r3" or code.startswith("V"):
                        r3_map.pop(code, None)
                    else:
                        man_map.pop(code, None)
                    continue
                if vote not in VOTE_TO_CLASS:
                    continue

                if source == "r8" or code.startswith(r8_prefixes):
                    r8_map[code] = {
                        "vote": vote,
                        "lat": item.get("lat"),
                        "lon": item.get("lon"),
                        "target_kind": item.get("target_kind", ""),
                        "sub_tier": item.get("sub_tier", ""),
                        "site_name": item.get("site_name", ""),
                        "region_folder": item.get("region_folder", "fukuoka"),
                        "region_short": item.get("region_short", ""),
                        "epoch": item.get("epoch", ""),
                        "updated_utc": now_iso,
                    }
                elif source == "r6" or code.startswith(r6_prefixes):
                    r6_map[code] = {
                        "vote": vote,
                        "lat": item.get("lat"),
                        "lon": item.get("lon"),
                        "target_kind": item.get("target_kind", ""),
                        "sub_tier": item.get("sub_tier", ""),
                        "site_name": item.get("site_name", ""),
                        "region_folder": item.get("region_folder", "hamamatsu"),
                        "region_short": item.get("region_short", ""),
                        "epoch": item.get("epoch", ""),
                        "updated_utc": now_iso,
                    }
                elif source == "r5" or code.startswith("C"):
                    r5_map[code] = {
                        "vote": vote,
                        "lat": item.get("lat"),
                        "lon": item.get("lon"),
                        "target_kind": item.get("target_kind", ""),
                        "site_name": item.get("site_name", ""),
                        "region_folder": item.get("region_folder", "hamamatsu"),
                        "region_short": item.get("region_short", ""),
                        "epoch": item.get("epoch", ""),
                        "updated_utc": now_iso,
                    }
                elif source == "r4" or code.startswith("M"):
                    r4_map[code] = {
                        "vote": vote,
                        "lat": item.get("lat"),
                        "lon": item.get("lon"),
                        "target_kind": item.get("target_kind", ""),
                        "site_name": item.get("site_name", ""),
                        "region_folder": item.get("region_folder", "hamamatsu"),
                        "region_short": item.get("region_short", ""),
                        "epoch": item.get("epoch", ""),
                        "updated_utc": now_iso,
                    }
                elif source == "r3" or code.startswith("V"):
                    r3_map[code] = {
                        "vote": vote,
                        "lat": item.get("lat"),
                        "lon": item.get("lon"),
                        "target_kind": item.get("target_kind", ""),
                        "region_folder": item.get("region_folder", "hamamatsu"),
                        "region_short": item.get("region_short", ""),
                        "epoch": item.get("epoch", ""),
                        "updated_utc": now_iso,
                    }
                else:
                    man_map[code] = {
                        "vote": vote,
                        "lat": item.get("lat"),
                        "lon": item.get("lon"),
                        "proposed_kind": item.get("proposed_kind", ""),
                        "region_folder": item.get("region_folder", "hamamatsu"),
                        "region_short": item.get("region_short", "Atlas"),
                        "epoch": item.get("epoch", ""),
                        "title": item.get("title", ""),
                        "updated_utc": now_iso,
                    }

            r3_obj["updated_utc"] = now_iso
            r4_obj["updated_utc"] = now_iso
            r5_obj["updated_utc"] = now_iso
            r6_obj["updated_utc"] = now_iso
            r8_obj["updated_utc"] = now_iso
            r3_path.write_text(json.dumps(r3_obj, ensure_ascii=False, indent=2))
            r4_path.write_text(json.dumps(r4_obj, ensure_ascii=False, indent=2))
            r5_path.write_text(json.dumps(r5_obj, ensure_ascii=False, indent=2))
            r6_path.write_text(json.dumps(r6_obj, ensure_ascii=False, indent=2))
            r8_path.write_text(json.dumps(r8_obj, ensure_ascii=False, indent=2))
            man_path.write_text(json.dumps(man_map, ensure_ascii=False, indent=2))
            ds = apply_human_overrides_to_catalog()

        self._send_json(
            {
                "ok": True,
                "summary": {
                    "total_votes": ds["total_votes"],
                    "confirmed_positives_count": ds["confirmed_positives_count"],
                    "confirmed_negatives_count": ds["confirmed_negatives_count"],
                    "unsure_count": ds["unsure_count"],
                    "counts_by_class": ds["counts_by_class"],
                    "counts_by_round": ds["counts_by_round"],
                },
            }
        )


def main() -> None:
    mimetypes.add_type("application/wasm", ".wasm")
    with LOCK:
        apply_human_overrides_to_catalog()
    srv = ThreadingHTTPServer(("127.0.0.1", 4173), PalimpsestUIHandler)
    print("Serving Palimpsest UI + Real-Time Ground-Truth Vote API at http://127.0.0.1:4173", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
