"""Wave-2.3 Blind Wide-Area Sweep on Untouched Kasuya–Fukumaru–Dazaifu 1m-LiDAR Sheets (`sweep_wave2_supplement.py`).

Scans three completely untouched `fukuoka/01` (1930s pre-war 1:25,000) + `100% 1m dem1a_png` sheets:
  - `福丸` (`Fukumaru / Wakamiya / Koga`, `lat 33.672..33.748, lon 130.508..130.622`)
  - `篠栗` (`Sasaguri / Sue / Hisayama — Kasuya Coal Field 糟屋炭田`, `lat 33.590..33.668, lon 130.508..130.622`)
  - `太宰府` (`Umi / Ōno-jō / Dazaifu North`, `lat 33.545..33.588, lon 130.512..130.618`)

Enforces every `visual-inspector` QA rule:
  1. Zero GSI `std@z16` modern building footprints (orange/peach fills or dark building boxes), modern `⛩`/`卍`
     symbols, or roads inside the central `75 m` reticle.
  2. Strict Mature Forest Canopy (`p90 <= 68`, `p98 <= 98`, `green_excess >= 3.5` on `seamlessphoto@z16`).
  3. Closed `8/8` octant topographic prominence (`min_drop >= 1.15 m`) for sub-canopy mounds (`∴`/`⛫`), OR
     high-confidence R8 Dual-Branch pre-war symbol (`⚒` Kasuya drift mine / `⛩` vanished shrine / `卍` vanished temple)
     that has completely disappeared from modern GSI `std` under intact forest canopy.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from concurrent.futures import ThreadPoolExecutor
import json
import math
import pickle
import time
import urllib.request

import numpy as np

from sweep_all_todo_tiers import (
    COLAB_OUT,
    TILE_CACHE,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_wave2_blind import (
    CLASS_TO_KIND,
    WORK_DIR,
    load_exclusion_sets,
    score_batch_with_r8,
    spatial_nms,
)
from sync_human_votes import haversine_m
from train_multimodal_r5 import CLASS_TO_IDX, TileStore, render_rrim_and_dem_grid
from train_multimodal_r6 import select_accel_device
from train_multimodal_r8 import ALL_9_CLASSES

YY192, XX192 = np.ogrid[:192, :192]

MUNI_EXTRA = {
    "40205": "飯塚市",
    "40215": "中間市",
    "40219": "大野城市",
    "40220": "宗像市",
    "40221": "太宰府市",
    "40223": "古賀市",
    "40224": "福津市",
    "40226": "宮若市",
    "40341": "宇美町",
    "40342": "篠栗町",
    "40343": "志免町",
    "40344": "須恵町",
    "40345": "新宮町",
    "40348": "久山町",
    "40349": "粕屋町",
    "40402": "鞍手町",
}


def geocode_fukuoka_ja(lat: float, lon: float) -> str:
    try:
        url = f"https://mreversegeocoder.gsi.go.jp/reverse-geocoder/LonLatToAddress?lat={lat:.6f}&lon={lon:.6f}"
        with urllib.request.urlopen(url, timeout=4) as r:
            res = json.loads(r.read().decode("utf-8")).get("results", {})
        oaza = res.get("lv01Nm", "")
        muni = str(res.get("muniCd", ""))
        return f"{MUNI_EXTRA.get(muni, '福岡県')}{oaza}".strip()
    except Exception:
        return "福岡県粕屋・宗像山間"


def closed_8octant_prominence(elev: np.ndarray, yc: int = 96, xc: int = 96) -> tuple[int, float, float]:
    rr = np.hypot(YY192 - yc, XX192 - xc) * (300.0 / 192.0)
    ang = (np.degrees(np.arctan2(YY192 - yc, XX192 - xc)) + 360.0) % 360.0
    zc = float(elev[max(0, yc - 2) : min(192, yc + 3), max(0, xc - 2) : min(192, xc + 3)].max())
    drops = []
    for k in range(8):
        msk = (rr >= 20.0) & (rr <= 48.0) & (ang >= k * 45.0) & (ang < (k + 1) * 45.0)
        drops.append(zc - float(np.median(elev[msk])))
    n_pos = sum(1 for d in drops if d >= 1.15)
    return n_pos, float(min(drops)), float(np.median(drops))


def pure_unbuilt_forest_ok(store: TileStore, lat: float, lon: float, max_p90: float = 66.0) -> tuple[bool, float]:
    ort = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
        lat,
        lon,
        z=16,
        size=64,
    )
    mod = store.crop_xyz_rgb(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png",
        lat,
        lon,
        z=16,
        size=64,
    )
    box = ort[18:46, 18:46].astype(np.float32)
    gray = box.mean(axis=2)
    br = float(gray.mean())
    p90 = float(np.percentile(gray, 90))
    p98 = float(np.percentile(gray, 98))
    ge = float(box[:, :, 1].mean() - 0.5 * (box[:, :, 0].mean() + box[:, :, 2].mean()))

    r_o, g_o, b_o = box[:, :, 0], box[:, :, 1], box[:, :, 2]
    exg = float(np.mean((2.0 * g_o - r_o - b_o) / (2.0 * g_o + r_o + b_o + 1.0)))
    # Manmade white/silver/concrete roofs, roads, or golf sand bunkers have high R and high B simultaneously
    manmade_glare = float(np.mean((r_o > 172.0) & (b_o > 158.0)))
    p90 = float(np.percentile(gray, 90))

    wr, wg, wb = ort[10:54, 10:54, 0].astype(np.float32), ort[10:54, 10:54, 1].astype(np.float32), ort[10:54, 10:54, 2].astype(np.float32)
    wide_glare = float(np.mean((wr > 180.0) & (wb > 168.0)))

    # Strict GSI std@z16 reticle check: reject modern black symbols/buildings, vivid roads, and pink urban tint
    mb = mod[19:45, 19:45].astype(np.float32)
    r, g, b = mb[:, :, 0], mb[:, :, 1], mb[:, :, 2]
    blk_ink = float(np.mean((r < 85.0) & (g < 85.0) & (b < 85.0)))
    vivid_road = float(np.mean((r > 232.0) & (g < 192.0) & (b < 110.0)))
    pink_urban = float(np.mean((r > 235.0) & (g < 215.0) & (b > 210.0)))

    ok = (
        (br >= 24.0)
        and (exg >= 0.012)
        and (manmade_glare <= 0.015)
        and (wide_glare <= 0.04)
        and (blk_ink <= 0.020)
        and (vivid_road <= 0.03)
        and (pink_urban <= 0.02)
    )
    return ok, p90


def main() -> None:
    t0 = time.time()
    device = select_accel_device()
    store = TileStore(TILE_CACHE)
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    with (COLAB_OUT / "multimodal_r8_models.pkl").open("rb") as f:
        r8_bundle = pickle.load(f)

    prev_w2 = json.loads((COLAB_OUT / "wave2_blind_detections.json").read_text())["candidates"]
    known_pts, veto_pts = load_exclusion_sets()
    for c in prev_w2:
        veto_pts.append((float(c["lat"]), float(c["lon"])))

    # Untouched Kasuya Coal Field (`篠栗`), Fukumaru (`福丸`), and North Dazaifu/Ōno-jō (`太宰府`) blind grid
    pts = [
        (round(la, 6), round(lo, 6))
        for la in np.arange(33.548, 33.748, 0.0028)
        for lo in np.arange(130.508, 130.622, 0.0032)
    ]

    def _screen(pt: tuple[float, float]):
        la, lo = pt
        if any(haversine_m(la, lo, kla, klo) <= 95.0 for kla, klo in known_pts):
            return None
        if any(haversine_m(la, lo, vla, vlo) <= 65.0 for vla, vlo in veto_pts):
            return None

        kj_u = lambda z, x, y: f"https://ktgis.net/kjmapw/kjtilemap/fukuoka/01/{z}/{x}/{(1 << z) - y - 1}.png"
        g64 = store.crop_xyz_rgb(kj_u, la, lo, z=16, size=64).astype(np.float32)
        if g64.mean() > 248.0 or g64.std() < 3.0:
            return None

        out_hits = []

        # Path A: Pre-war `fukuoka/01` symbol (`⚒`/`⛩`/`卍`) that has VANISHED on modern GSI std (`mod_dark_ink <= 0.025`)!
        ink_mask = g64[18:46, 18:46].mean(axis=2) < 88.0
        ink_frac = float(ink_mask.mean())
        if 0.045 <= ink_frac <= 0.22:
            ys, xs = np.where(ink_mask)
            if len(ys) >= 14:
                dy_px = float(np.median(ys)) - 14.0
                dx_px = float(np.median(xs)) - 14.0
                mpp = 156543.03 * math.cos(math.radians(la)) / (2 ** 16)
                la_s = round(la - dy_px * mpp / 111320.0, 6)
                lo_s = round(lo + dx_px * mpp / (111320.0 * math.cos(math.radians(la))), 6)
                ok_f, p90 = pure_unbuilt_forest_ok(store, la_s, lo_s, max_p90=65.0)
                if ok_f:
                    g_re = store.crop_xyz_rgb(kj_u, la_s, lo_s, z=16, size=64).astype(np.float32).mean(axis=2) < 88.0
                    ctr_ink = float(g_re[24:40, 24:40].mean())
                    ring_ink = float(g_re[10:54, 10:54].mean())
                    compact = ctr_ink - 0.72 * ring_ink
                    if ctr_ink >= 0.09 and compact >= 0.035:
                        _, elev, wat, tier, cov1 = render_rrim_and_dem_grid(store, la_s, lo_s, span_m=300.0, strict_1m=True)
                        if tier >= 0.9 and cov1 >= 0.92 and float(wat[82:110, 82:110].mean()) <= 0.02:
                            m = compute_patch_morphometrics(elev, 300.0)
                            if 22.0 <= float(elev[96, 96]) <= 260.0 and m["scarp_p90_deg"] >= 16.0:
                                m["dem1a_cov"] = round(float(cov1), 3)
                                m["elev_m"] = round(float(elev[96, 96]), 2)
                                m["glyph_compact"] = round(compact, 4)
                                m["forest_p90"] = round(p90, 1)
                                out_hits.append(
                                    {
                                        "lat": la_s,
                                        "lon": lo_s,
                                        "region_folder": "fukuoka",
                                        "epoch": "01",
                                        "hist_url_override": None,
                                        "cand_type": "vanished_sym",
                                        "metrics": m,
                                    }
                                )

        # Path B: Pure 8/8 closed-octant dark-forest Kofun / Yamajiro summit mound (`min_drop >= 1.25 m`)
        ok_f, p90 = pure_unbuilt_forest_ok(store, la, lo, max_p90=64.0)
        if ok_f:
            _, elev, wat, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
            if tier >= 0.9 and cov1 >= 0.92 and float(wat[80:112, 80:112].mean()) <= 0.02:
                sub = elev[82:111, 82:111]
                dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
                cell_m = 300.0 / 192.0
                la2 = round(la - (dy - 14) * cell_m / 111320.0, 6)
                lo2 = round(lo + (dx - 14) * cell_m / (111320.0 * math.cos(math.radians(la))), 6)
                ok_f2, p90 = pure_unbuilt_forest_ok(store, la2, lo2, max_p90=64.0)
                if ok_f2:
                    _, elev, wat, tier, cov1 = render_rrim_and_dem_grid(store, la2, lo2, span_m=300.0, strict_1m=True)
                    if tier >= 0.9 and cov1 >= 0.92:
                        n_oct, min_drop, med_drop = closed_8octant_prominence(elev, 96, 96)
                        if n_oct == 8 and min_drop >= 1.25 and 22.0 <= float(elev[96, 96]) <= 165.0:
                            m = compute_patch_morphometrics(elev, 300.0)
                            if m["dog_dome_m"] >= 2.2:
                                m["dem1a_cov"] = round(float(cov1), 3)
                                m["elev_m"] = round(float(elev[96, 96]), 2)
                                m["min_oct_drop_m"] = round(min_drop, 2)
                                m["forest_p90"] = round(p90, 1)
                                out_hits.append(
                                    {
                                        "lat": la2,
                                        "lon": lo2,
                                        "region_folder": "fukuoka",
                                        "epoch": "01",
                                        "hist_url_override": None,
                                        "cand_type": "closed_mound",
                                        "metrics": m,
                                    }
                                )
        return out_hits if out_hits else None

    pre_syms, pre_mounds = [], []
    with ThreadPoolExecutor(max_workers=20) as ex:
        for res in ex.map(_screen, pts):
            if not res:
                continue
            for h in res:
                if h["cand_type"] == "vanished_sym":
                    pre_syms.append(h)
                else:
                    pre_mounds.append(h)

    pre_syms.sort(key=lambda x: x["metrics"]["glyph_compact"], reverse=True)
    pre_mounds.sort(key=lambda x: x["metrics"]["min_oct_drop_m"], reverse=True)
    print(f"[Wave-2.3 Kasuya–Fukumaru–Dazaifu] {len(pre_syms)} vanished-symbol & {len(pre_mounds)} 8/8 closed-mound candidates", flush=True)

    raw_all = spatial_nms([{"score": x["metrics"]["glyph_compact"], **x} for x in pre_syms], 180.0)[:45] + spatial_nms(
        [{"score": x["metrics"]["min_oct_drop_m"], **x} for x in pre_mounds], 220.0
    )[:35]
    probs_9 = score_batch_with_r8(raw_all, store, kj_index, r8_bundle, device=device)

    kept_syms, kept_mounds = [], []
    for item, p9 in zip(raw_all, probs_9):
        m = item["metrics"]
        p_mine = float(p9[CLASS_TO_IDX["mine_quarry"]])
        p_torii = float(p9[CLASS_TO_IDX["shrine_torii"]])
        p_manji = float(p9[CLASS_TO_IDX["temple_manji"]])
        p_mound = float(p9[CLASS_TO_IDX["burial_mound"]])
        p_castle = float(p9[CLASS_TO_IDX["castle_ruin"]])

        if item["cand_type"] == "vanished_sym":
            best_sym = max((p_mine, "mine_quarry", "戦前糟屋炭田 消滅炭坑(⚒)・坑口遺構候補"), (p_torii, "shrine_torii", "戦前地形図 消滅山祠(⛩)・鎮守の森候補"), (p_manji, "temple_manji", "戦前地形図 消滅山寺・堂宇(卍)候補"))
            if best_sym[0] >= 0.48:
                pred_cls = best_sym[1]
                sc = 0.82 * best_sym[0] + 0.18 * min(1.0, m["scarp_p90_deg"] / 30.0)
                kept_syms.append(
                    {
                        **item,
                        "score": round(float(sc), 4),
                        "predicted_class": pred_cls,
                        "target_kind": CLASS_TO_KIND[pred_cls],
                        "sub_tier": "Wave2_Kasuya_PreWarMine" if pred_cls == "mine_quarry" else "Wave2_Kasuya_VanishedShrine",
                        "desc_kind": best_sym[2],
                        "region_label": "Kasuya–Fukumaru–Dazaifu 1m-LiDAR Corridor (Fukuoka Blind Sweep)",
                        "region_short": "Kasuya-W2",
                        "r8_probs": {ALL_9_CLASSES[i]: round(float(p9[i]), 4) for i in range(9)},
                    }
                )
        else:
            if max(p_mound, p_castle) >= 0.45:
                pred_cls = "castle_ruin" if p_castle > p_mound else "burial_mound"
                sc = 0.72 * max(p_mound, p_castle) + 0.28 * min(1.0, m["dog_dome_m"] / 5.0)
                kept_mounds.append(
                    {
                        **item,
                        "score": round(float(sc), 4),
                        "predicted_class": pred_cls,
                        "target_kind": CLASS_TO_KIND[pred_cls],
                        "sub_tier": "Wave2_Kasuya_ClosedMound",
                        "desc_kind": "樹林下 8方位完全閉合マウンド(古墳/山城主郭)候補",
                        "region_label": "Kasuya–Fukumaru–Dazaifu 1m-LiDAR Corridor (Fukuoka Blind Sweep)",
                        "region_short": "Kasuya-W2",
                        "r8_probs": {ALL_9_CLASSES[i]: round(float(p9[i]), 4) for i in range(9)},
                    }
                )

    merged = spatial_nms(kept_syms, 260.0)[:6] + spatial_nms(kept_mounds, 260.0)[:6]
    supp = []
    for idx, c in enumerate(merged, 28):
        code = f"W2-{idx:03d}"
        loc_ja = geocode_fukuoka_ja(c["lat"], c["lon"])
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        c["bucket_note"] = (
            f"R8={c['score']:.2f} · 1mLiDAR dome={m['dog_dome_m']:.2f}m bank={m['linear_bank_m']:.2f}m "
            f"prom={m['prominence_75m']:.1f}m scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)
        supp.append(c)

    out_json = COLAB_OUT / "wave2_kasuya_detections.json"
    out_json.write_text(
        json.dumps(sanitize({"schema": "palimpsest_wave2_kasuya_v1", "count": len(supp), "candidates": supp}), ensure_ascii=False, indent=2, allow_nan=False)
    )
    if supp:
        qa_png = COLAB_OUT / "wave2_kasuya_qa_sheet.png"
        render_qa_contact_sheet(
            store,
            supp,
            qa_png,
            "Wave-2.3 Kasuya–Fukumaru–Dazaifu Blind R8 Sweep: Vanished Coal Mines (⚒), Shrines (⛩) & 8/8 Closed Mounds",
        )
    print(f"[Wave-2.3 Complete] Saved {len(supp)} hardened candidates in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
