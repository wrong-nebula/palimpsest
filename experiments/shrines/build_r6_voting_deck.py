"""Build & Sync the Round-6 + Multi-Tier Active-Learning Voting Deck (`symbol_labeler_r6.html`).

Exports 5-panel inspection crops (`glyph`, `ctx`, `mod`, `rel`, `ort`) into `viewer/{public,dist}/r6_crops/`
and builds `viewer/{public,dist}/data/symbol_r6_candidates.json` combining:
  1. All 67 `MM6-*` R6 Multi-Region candidates (`hamamatsu_north` + `fukuoka_chikuho`, both 24 QA-PASS and
     43 QA-FAIL hard negatives so human votes directly expand `confirmed_human_dataset.json` for R7+), and
  2. Any completed Multi-Tier `TODO.md` discovery batches (`tier1_2_detections.json`,
     `tier3_4_8_detections.json`, `tier5_6_7_9_detections.json`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image, ImageDraw
from lidar_submeter_05m import fetch_submeter_05m_grid, render_submeter_rrim
import sweep_wave5_exhaustive_japan as sw5
from sweep_wave5_exhaustive_japan import RAMTileStore
from train_multimodal_r5 import render_rrim_and_dem_grid

sw5.DISK_MIN_FREE_GIB = 0.6

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"
TILE_CACHE = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work/tile_cache")

CLASS_TO_SHORT_KIND = {
    "shrine_torii": "torii",
    "temple_manji": "manji",
    "school_bun": "bun",
    "mine_quarry": "mine",
    "castle_ruin": "castle",
    "burial_mound": "mound",
    "linear_earthwork": "linear",
    "megalith_iwakura": "iwakura",
    "haison_industrial": "haison",
}


def sanitize(obj):
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def _draw_reticle(im: Image.Image, r: int = 18) -> Image.Image:
    out = im.copy()
    d = ImageDraw.Draw(out)
    cx, cy = out.width // 2, out.height // 2
    d.rectangle([cx - r, cy - r, cx + r, cy + r], outline=(244, 63, 94), width=2)
    return out


_KJ_IDX_PATH = SHRINES_DIR / "kjmap_index.json"
if not _KJ_IDX_PATH.exists():
    _KJ_IDX_PATH = TILE_CACHE.parent / "kjmap_index.json"
_KJ_IDX = json.loads(_KJ_IDX_PATH.read_text()) if _KJ_IDX_PATH.exists() else {}


def render_5panel_crops(store: RAMTileStore, code: str, lat: float, lon: float, rf: str, ep: str, out_dirs: list[Path], hist_url_override: str | None = None) -> dict[str, str]:
    fnames = {
        "glyph_url": f"./r6_crops/{code}_glyph.png",
        "ctx_url": f"./r6_crops/{code}_ctx.png",
        "mod_url": f"./r6_crops/{code}_mod.png",
        "rel_url": f"./r6_crops/{code}_rel.png",
        "ort_url": f"./r6_crops/{code}_ort.png",
    }
    first_dir = out_dirs[0]
    if all((first_dir / f"{code}_{sfx}.png").exists() for sfx in ("glyph", "ctx", "mod", "rel", "ort")):
        for od in out_dirs[1:]:
            for sfx in ("glyph", "ctx", "mod", "rel", "ort"):
                src = first_dir / f"{code}_{sfx}.png"
                dst = od / f"{code}_{sfx}.png"
                if not dst.exists():
                    shutil.copy2(src, dst)
        return fnames

    if hist_url_override and "{z}" in str(hist_url_override):
        hist_fn = lambda z, x, y, u=str(hist_url_override): u.format(z=z, x=x, y=y)
        hist_z = 16
    elif hist_url_override == "kanto_rapid" or ep == "kanto_rapid":
        hist_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
        hist_z = 17
    elif hist_url_override == "ort_usa10" or ep == "ort_usa10":
        hist_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png"
        hist_z = 16
    elif ep in ("2man", "5man", "00", "01", "02") and rf and rf not in ("unknown", "japan_lidar"):
        hist_z = 16 if ep in ("2man", "00") else 15
        for e_rec in _KJ_IDX.get(rf, []):
            if e_rec.get("ep") == ep:
                hist_z = int(e_rec.get("z", hist_z))
                break
        hist_fn = lambda z, x, y, rf=rf, ep_use=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep_use}/{z}/{x}/{(1 << z) - y - 1}.png"
    else:
        hist_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{z}/{x}/{y}.jpg"
        hist_z = 16

    if hist_z == 15:
        g40 = store.crop_xyz_rgb(hist_fn, lat, lon, z=15, size=40)
        glyph_rgb = np.array(Image.fromarray(g40).resize((80, 80), Image.Resampling.BILINEAR))
        c112 = store.crop_xyz_rgb(hist_fn, lat, lon, z=15, size=112)
        ctx_rgb = np.array(Image.fromarray(c112).resize((224, 224), Image.Resampling.BILINEAR))
    else:
        glyph_rgb = store.crop_xyz_rgb(hist_fn, lat, lon, z=hist_z, size=80)
        ctx_rgb = store.crop_xyz_rgb(hist_fn, lat, lon, z=hist_z, size=224)
    if float(ctx_rgb.mean()) > 250.0 or float(ctx_rgb.std()) < 2.0:
        gazo_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{z}/{x}/{y}.jpg"
        glyph_rgb = store.crop_xyz_rgb(gazo_fn, lat, lon, z=16, size=80)
        ctx_rgb = store.crop_xyz_rgb(gazo_fn, lat, lon, z=16, size=224)
    mod_rgb = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, z=16, size=224)
    el_05m, _, _ = fetch_submeter_05m_grid(store, lat, lon, span_m=300.0, grid_n=320)
    if el_05m is not None:
        rr_rgb = render_submeter_rrim(el_05m, span_m=300.0)
    else:
        rr_rgb, _, _, _, _ = render_rrim_and_dem_grid(store, lat, lon, span_m=300.0, strict_1m=True)
    ort_rgb = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", lat, lon, z=16, size=224)

    im_glyph = Image.fromarray(glyph_rgb).resize((224, 224), Image.Resampling.NEAREST)
    im_ctx = _draw_reticle(Image.fromarray(ctx_rgb), r=20)
    im_mod = _draw_reticle(Image.fromarray(mod_rgb), r=20)
    im_rel = _draw_reticle(Image.fromarray(rr_rgb).resize((224, 224), Image.Resampling.BILINEAR), r=20)
    im_ort = _draw_reticle(Image.fromarray(ort_rgb), r=20)

    imgs = {"glyph": im_glyph, "ctx": im_ctx, "mod": im_mod, "rel": im_rel, "ort": im_ort}
    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        for sfx, im in imgs.items():
            im.save(od / f"{code}_{sfx}.png", format="PNG", optimize=True)

    return fnames


def main() -> None:
    store = RAMTileStore(max_mem_items=24)
    raw_crop_dirs = [
        REPO_ROOT / "viewer" / "public" / "r6_crops",
        REPO_ROOT / "viewer" / "dist" / "r6_crops",
    ]
    crop_dirs: list[Path] = []
    seen_real: set[Path] = set()
    for cd in raw_crop_dirs:
        cd.mkdir(parents=True, exist_ok=True)
        rc = cd.resolve()
        if rc not in seen_real:
            seen_real.add(rc)
            crop_dirs.append(cd)

    raw_items: list[dict] = []

    # 1. Load all 67 MM6-* candidates (PASS first so discoveries appear right away, followed by hard-negative FAILs for rapid N-voting!)
    disc_path = COLAB_OUT / "multimodal_r6_multiregion_discoveries.json"
    if disc_path.exists():
        disc_all = json.loads(disc_path.read_text()).get("discoveries", [])
        disc_sorted = sorted(
            disc_all,
            key=lambda d: (0 if d.get("visual_qa_status") == "PASS" else 1, -float(d.get("score", 0.0))),
        )
        for d in disc_sorted:
            code = d["discovery_id"]
            rf = d.get("region_folder", "hamamatsu")
            eps = [e.split(":")[-1] for e in d.get("epochs_present", []) if ":" in e and "dem1a" not in e]
            ep = eps[0] if eps else d.get("primary_epoch", "00")
            pred_cls = d["predicted_class"]
            tk = CLASS_TO_SHORT_KIND.get(pred_cls, "castle")
            ocr_str = " · OCR: " + "/".join(d.get("ocr_kanji_nearby", [])[:3]) if d.get("ocr_kanji_nearby") else ""
            qa_tag = f"[QA {d.get('visual_qa_status', 'PENDING')}] {d.get('visual_qa_note', '')}{ocr_str}"
            raw_items.append(
                {
                    "code": code,
                    "lat": float(d["lat"]),
                    "lon": float(d["lon"]),
                    "target_kind": tk,
                    "predicted_class": pred_cls,
                    "sub_tier": "R6_MultiRegion",
                    "site_name": d.get("wikidata_name") or "",
                    "region_folder": rf,
                    "region_short": "Chikuhō" if rf == "fukuoka" else "N-Tōtōmi",
                    "region_label": "Chikuhō Coal & Mountain Basin (Fukuoka)" if rf == "fukuoka" else "North Tōtōmi Borderlands (Shizuoka)",
                    "epoch": ep,
                    "epoch_label": f"kjmapw:{ep}",
                    "score": round(float(d.get("score", 0.0)), 4),
                    "qa_status": d.get("visual_qa_status", ""),
                    "bucket_note": qa_tag,
                    "hist_url_override": None,
                }
            )

    # 2. Merge any completed Multi-Tier `TODO.md` + Wave-2..Wave-7 R8/R9 Blind discovery batches (`W7-*`, `W6-*`, `W5-*`, `W4-*`, `W3-*`, `W2-*`, `TD1-*`, `TD3-*`, `TD5-*`)
    for extra_name in (
        "wave9_omnibus_detections.json",
        "wave8_omnibus_detections.json",
        "wave7_zero_regions_detections.json",
        "wave6_monochrome_and_trench_detections.json",
        "wave5_exhaustive_japan_detections.json",
        "wave4c_precision_japan_detections.json",
        "wave4b_east_north_japan_detections.json",
        "wave4a_west_japan_detections.json",
        "wave3b_symbols_detections.json",
        "wave3_japan_detections.json",
        "wave2_kasuya_detections.json",
        "wave2_blind_detections.json",
        "tier1_2_detections.json",
        "tier3_4_8_detections.json",
        "tier5_6_7_9_detections.json",
    ):
        epath = COLAB_OUT / extra_name
        if not epath.exists():
            continue
        edata = json.loads(epath.read_text())
        for c in edata.get("candidates", []):
            if str(c.get("code", "")).startswith(("W3-", "W4-", "W5-", "W6-", "W7-", "W8-", "W9-")) and c.get("qa_status") != "PASS":
                continue
            pred_cls = c.get("predicted_class", "linear_earthwork")
            raw_items.append(
                {
                    "code": c["code"],
                    "lat": float(c["lat"]),
                    "lon": float(c["lon"]),
                    "target_kind": c.get("target_kind") or CLASS_TO_SHORT_KIND.get(pred_cls, "linear"),
                    "predicted_class": pred_cls,
                    "sub_tier": c.get("sub_tier", extra_name.replace("_detections.json", "")),
                    "site_name": c.get("site_name", ""),
                    "region_folder": c.get("region_folder", "hamamatsu"),
                    "region_short": c.get("region_short", "TodoTier"),
                    "region_label": c.get("region_label", c.get("sub_tier", "Multi-Tier Discovery")),
                    "epoch": c.get("epoch", "hist"),
                    "epoch_label": c.get("epoch_label", "Historical / Multi-Modal"),
                    "score": round(float(c.get("score", 0.85)), 4),
                    "qa_status": c.get("qa_status", "NOVEL"),
                    "bucket_note": c.get("bucket_note", ""),
                    "hist_url_override": c.get("hist_url_override"),
                }
            )

    def _job(item: dict) -> dict:
        urls = render_5panel_crops(
            store,
            item["code"],
            item["lat"],
            item["lon"],
            item["region_folder"],
            item["epoch"],
            crop_dirs,
            hist_url_override=item.get("hist_url_override"),
        )
        out = dict(item)
        out.pop("hist_url_override", None)
        out.update(urls)
        return out

    with ThreadPoolExecutor(max_workers=2) as ex:
        built = list(ex.map(_job, raw_items))
    built.sort(
        key=lambda x: (
            0 if (str(x.get("code", "")).startswith(("W9-", "W8-", "W7-", "W6-", "W5-", "W4-")) and x.get("qa_status") == "PASS") else (
                1 if (str(x.get("code", "")).startswith("W3-") and x.get("qa_status") == "PASS") else (
                    2 if (str(x.get("code", "")).startswith("W2-") and x.get("qa_status") == "PASS") else 3
                )
            ),
            0 if x.get("qa_status") == "PASS" else 1,
            -float(x.get("score", 0.0)),
            str(x.get("code", "")),
        )
    )

    out_payload = sanitize(
        {
            "schema": "palimpsest_symbol_r6_candidates_v1",
            "count": len(built),
            "candidates": built,
        }
    )
    raw_js = json.dumps(out_payload, ensure_ascii=False, indent=2, allow_nan=False)
    for dst in (
        COLAB_OUT / "symbol_r6_candidates.json",
        REPO_ROOT / "viewer" / "public" / "data" / "symbol_r6_candidates.json",
        REPO_ROOT / "viewer" / "dist" / "data" / "symbol_r6_candidates.json",
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(raw_js)
    print(f"[R6 Deck] Built {len(built)} 5-panel candidate cards -> symbol_r6_candidates.json", flush=True)


if __name__ == "__main__":
    main()
